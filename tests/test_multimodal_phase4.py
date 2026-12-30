"""Phase 4 pytest coverage for Multimodal Qwen3-VL 3D M-RoPE, Coalesced UVA Focal Residual Gather, and 2-Pass FocalResidualStreamingVLM."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sm89_fp4kv import (
    HEAD_DIM,
    PAGE_SIZE,
    AllotropeMixedPrecisionKVCache,
    CoalescedHostFocalResidualStore,
    FocalResidualStreamingVLM,
    assert_allotrope_page_conservation,
    exact_bf16_attention_with_lse,
    patch_qwen3_vl_conv3d_fast,
    two_term_lse_merge_bf16,
)

requires_sm89 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="Requires NVIDIA Ada SM89+ GPU with native FP8 Tensor Cores",
)


class _MiniRMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(x.dtype) * self.weight


class _MiniMRoPE(nn.Module):
    def __init__(self, dim: int = HEAD_DIM) -> None:
        super().__init__()
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding

        cfg = Qwen3VLTextConfig(
            hidden_size=256,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=dim,
            rope_scaling={"rope_type": "default", "mrope_section": [24, 20, 20]},
        )
        self.inner = Qwen3VLTextRotaryEmbedding(cfg)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inner(x, position_ids)


class _MiniVLTextAttn(nn.Module):
    def __init__(self, hidden: int, num_q: int, num_kv: int) -> None:
        super().__init__()
        self.scaling = 1.0 / math.sqrt(HEAD_DIM)
        self.q_proj = nn.Linear(hidden, num_q * HEAD_DIM, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(hidden, num_kv * HEAD_DIM, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(hidden, num_kv * HEAD_DIM, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(num_q * HEAD_DIM, hidden, bias=False, dtype=torch.bfloat16)
        self.q_norm = _MiniRMSNorm(HEAD_DIM)
        self.k_norm = _MiniRMSNorm(HEAD_DIM)


class _MiniVLDecoderLayer(nn.Module):
    def __init__(self, hidden: int, num_q: int, num_kv: int) -> None:
        super().__init__()
        self.input_layernorm = _MiniRMSNorm(hidden)
        self.self_attn = _MiniVLTextAttn(hidden, num_q, num_kv)
        self.post_attention_layernorm = _MiniRMSNorm(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden * 2, bias=False, dtype=torch.bfloat16),
            nn.SiLU(),
            nn.Linear(hidden * 2, hidden, bias=False, dtype=torch.bfloat16),
        )


class _MiniQwen3VLForConditionalGeneration(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 256, layers: int = 2, num_q: int = 16, num_kv: int = 8) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.visual = nn.Module()
        self.model.visual.config = type("VCfg", (), {"spatial_merge_size": 2})()
        self.model.visual.patch_embed = nn.Module()
        self.model.visual.patch_embed.proj = nn.Conv3d(
            3, hidden, kernel_size=(2, 4, 4), stride=(2, 4, 4), bias=True, dtype=torch.bfloat16
        )

        lm = nn.Module()
        lm.embed_tokens = nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
        lm.rotary_emb = _MiniMRoPE(HEAD_DIM)
        lm.layers = nn.ModuleList([_MiniVLDecoderLayer(hidden, num_q, num_kv) for _ in range(layers)])
        lm.norm = _MiniRMSNorm(hidden)

        def _deepstack_process(
            hidden_states: torch.Tensor,
            visual_pos_masks: torch.Tensor,
            visual_embeds: torch.Tensor,
        ) -> torch.Tensor:
            out = hidden_states.clone()
            out[visual_pos_masks] = out[visual_pos_masks] + visual_embeds.to(out.dtype)
            return out

        lm._deepstack_process = _deepstack_process
        self.model.language_model = lm
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            lm.layers[0].self_attn.k_norm.weight[3] = 34.5
            lm.layers[1].self_attn.k_norm.weight[19] = 16.0
            self.lm_head.weight.mul_(10.0)


def test_patch_qwen3_vl_conv3d_fast_is_exact() -> None:
    torch.manual_seed(2026)
    m = _MiniQwen3VLForConditionalGeneration()
    patches = torch.randn((17, 3, 2, 4, 4), dtype=torch.bfloat16)
    conv_ref = m.model.visual.patch_embed.proj(patches).view(17, -1)

    patched = patch_qwen3_vl_conv3d_fast(m)
    assert patched is True
    lin_out = m.model.visual.patch_embed(patches)
    assert lin_out.shape == conv_ref.shape
    assert torch.allclose(lin_out.float(), conv_ref.float(), rtol=1e-2, atol=1e-2)


def test_two_term_lse_merge_bf16_handles_empty_and_matches_fp64_within_1_ulp() -> None:
    torch.manual_seed(99)
    o1 = torch.randn((5, 16, HEAD_DIM), dtype=torch.bfloat16)
    o2 = torch.randn((5, 16, HEAD_DIM), dtype=torch.bfloat16)
    l1 = torch.randn((5, 16), dtype=torch.float32) * 4.0
    l2 = torch.randn((5, 16), dtype=torch.float32) * 4.0

    got = two_term_lse_merge_bf16(o1, l1, o2, l2)
    m64 = torch.maximum(l1.double(), l2.double()).unsqueeze(-1)
    w1 = torch.exp(l1.double().unsqueeze(-1) - m64)
    w2 = torch.exp(l2.double().unsqueeze(-1) - m64)
    ref64 = ((o1.double() * w1 + o2.double() * w2) / (w1 + w2)).to(torch.bfloat16)

    u_got = got.view(torch.uint16).int()
    u_ref = ref64.view(torch.uint16).int()
    ord_got = torch.where((u_got & 0x8000) != 0, -(u_got & 0x7FFF), u_got)
    ord_ref = torch.where((u_ref & 0x8000) != 0, -(u_ref & 0x7FFF), u_ref)
    assert int((ord_got - ord_ref).abs().max().item()) <= 1

    # Verify -inf empty branch stability (0 NaNs!)
    neg_inf = torch.full_like(l1, -float("inf"))
    only_2 = two_term_lse_merge_bf16(o1, neg_inf, o2, l2)
    assert torch.isfinite(only_2).all()
    assert torch.equal(only_2, o2)
    both_empty = two_term_lse_merge_bf16(o1, neg_inf, o2, neg_inf)
    assert torch.isfinite(both_empty).all()
    assert float(both_empty.abs().max().item()) == 0.0


@requires_sm89
def test_coalesced_uva_focal_residual_gather_matches_ground_truth_bf16() -> None:
    torch.manual_seed(408)
    dev = torch.device("cuda:0")
    num_layers, num_q, num_kv = 2, 16, 8
    total_toks = 192  # 12 pages: 1 sink + 8 sealed body (pages 1..8) + 3 recent
    k_norms = [torch.ones(HEAD_DIM) * 1.6 for _ in range(num_layers)]
    k_norms[0][3] = 28.0

    cache = AllotropeMixedPrecisionKVCache(
        num_layers=num_layers,
        num_kv_heads=num_kv,
        num_q_heads=num_q,
        policy="dovetail_sm89",
        max_seq_len=512,
        k_norm_weights=k_norms,
        device=dev,
        shuffle_pages=True,
    )
    store = CoalescedHostFocalResidualStore(cache, mode="voronoi_8bpe", safety_reserve_gib=4.0)

    k_src = [(torch.randn((total_toks, num_kv, HEAD_DIM), device=dev) * k_norms[l].to(dev)).bfloat16() for l in range(num_layers)]
    v_src = [torch.randn((total_toks, num_kv, HEAD_DIM), dtype=torch.bfloat16, device=dev) for l in range(num_layers)]

    # Stream in 3 chunks of 64 tokens
    for step in range(3):
        s, e = step * 64, (step + 1) * 64
        for l_idx in range(num_layers):
            store.append_layer_kv(l_idx, k_src[l_idx][s:e], v_src[l_idx][s:e])
    store.sync_d2h()
    assert store.seq_len == total_toks
    assert store.num_sealed_body_pages == 8

    # Per-layer disjoint focal pages (Bug 2: Layer 0 promotes [2, 7, 4], Layer 1 promotes [8, 1, 5]!)
    per_layer_focal = [
        torch.tensor([2, 7, 4], dtype=torch.long, device=dev),
        torch.tensor([8, 1, 5], dtype=torch.long, device=dev),
    ]
    for l_idx in range(num_layers):
        out_k = torch.empty((3 * PAGE_SIZE, num_kv, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        out_v = torch.empty_like(out_k)
        pulled = store.promote_layer_focal_pages_uva(l_idx, per_layer_focal[l_idx], out_k, out_v)
        assert pulled == 3 * num_kv * 4096

        expected_k = torch.cat([k_src[l_idx][int(p) * 16 : (int(p) + 1) * 16] for p in per_layer_focal[l_idx]], dim=0)
        expected_v = torch.cat([v_src[l_idx][int(p) * 16 : (int(p) + 1) * 16] for p in per_layer_focal[l_idx]], dim=0)
        rel_err = (
            (out_k.float() - expected_k.float()).norm() + (out_v.float() - expected_v.float()).norm()
        ) / (expected_k.float().norm() + expected_v.float().norm())
        assert float(rel_err.item()) < 0.003, f"Layer {l_idx} UVA focal gather rel_err={rel_err.item()}"
    assert_allotrope_page_conservation(cache)


@requires_sm89
def test_focal_residual_streaming_vlm_2pass_turn_and_zero_decode_pcie() -> None:
    torch.manual_seed(409)
    dev = torch.device("cuda:0")
    vlm_model = _MiniQwen3VLForConditionalGeneration(vocab=96, hidden=256, layers=2, num_q=16, num_kv=8).to(dev).eval()
    engine = FocalResidualStreamingVLM(
        vlm_model,
        max_seq_len=512,
        focal_ratio=0.125,
        max_focal_pages_per_layer=8,
        max_turn_tokens=64,
        safety_reserve_gib=4.0,
        device=dev,
    )

    # Stream 4 synthetic video frames (each 4 prefix + 64 visual (1x16x16 merged by 2 -> 8x8=64) + 4 suffix = 72 tok -> 288 tok total)
    for _ in range(4):
        toks = torch.randint(0, 96, (1, 72), device=dev)
        embeds = vlm_model.model.language_model.embed_tokens(toks)
        vis_mask = torch.zeros((1, 72), dtype=torch.bool, device=dev)
        vis_mask[0, 4:68] = True
        deepstack = [torch.randn((64, 256), dtype=torch.bfloat16, device=dev) * 0.05]
        pos_3d = engine.build_frame_position_ids(4, (1, 16, 16), 4)
        logits_last = engine.ingest_multimodal_chunk(
            embeds, pos_3d, visual_pos_masks=vis_mask, deepstack_visual_embeds=deepstack, prefill_kernel="tile_q"
        )
        assert torch.isfinite(logits_last).all()

    assert engine.seq_len == 288
    assert engine.residual_store.num_sealed_body_pages == (288 // 16) - 1 - 3  # 18 - 4 = 14 sealed body pages

    # Run 2-Pass Per-Layer Focal Answer Turn (12 query tokens + 10 decoded tokens)
    q_ids = torch.randint(0, 96, (1, 12), device=dev)
    res_per_layer = engine.answer_query_2pass(
        q_ids, max_new_tokens=10, focal_budget_pages=3, routing_mode="per_layer", commit_turn_to_stream=False
    )
    assert len(res_per_layer.token_ids) == 10
    assert res_per_layer.promoted_pages_per_layer == 3
    assert res_per_layer.pcie_h2d_bytes_turn == 2 * 3 * 8 * 4096  # 2 layers * 3 pages * 8 kv_heads * 4096 B
    assert res_per_layer.pcie_bpe_per_decode_tok == 0.0
    assert res_per_layer.ttft_2pass_ms > 0.0
    assert engine.seq_len == 288  # non-committing query preserved exact stream length & page conservation!
    for layer in engine.cache.layers:
        assert all((v & (1 << 29)) == 0 for v in layer.vpt_tables[0])
    assert_allotrope_page_conservation(engine.cache)

    # Multi-turn commit check: commits ALL 12 query tokens + ALL 6 emitted tokens (including emitted[-1])!
    res_global = engine.answer_query_2pass(
        q_ids,
        max_new_tokens=6,
        focal_budget_pages=3,
        routing_mode="global_union",
        commit_turn_to_stream=True,
        use_cudagraph=True,
    )
    assert len(res_global.token_ids) == 6
    assert engine.seq_len == 288 + 12 + 6  # query (12) + all 6 emitted assistant tokens committed cleanly
    assert_allotrope_page_conservation(engine.cache)

    # Verify follow-up Turn 2 runs cleanly over the committed 306-token multi-turn stream
    q2_ids = torch.randint(0, 96, (1, 8), device=dev)
    res_turn2 = engine.answer_query_2pass(
        q2_ids, max_new_tokens=5, focal_budget_pages=3, routing_mode="per_layer", commit_turn_to_stream=False
    )
    assert len(res_turn2.token_ids) == 5
    assert engine.seq_len == 306
    assert_allotrope_page_conservation(engine.cache)


@requires_sm89
def test_focal_residual_streaming_vlm_cudagraph_matches_eager_token_for_token() -> None:
    """Verify real 28-layer-style CUDAGraph Two-Term LSE decode matches eager decode 100% token-for-token."""
    torch.manual_seed(412)
    dev = torch.device("cuda:0")
    vlm_model = _MiniQwen3VLForConditionalGeneration(vocab=96, hidden=256, layers=3, num_q=16, num_kv=8).to(dev).eval()
    engine = FocalResidualStreamingVLM(
        vlm_model,
        max_seq_len=512,
        focal_ratio=0.125,
        max_focal_pages_per_layer=8,
        max_turn_tokens=64,
        safety_reserve_gib=4.0,
        device=dev,
    )

    for _ in range(4):
        toks = torch.randint(0, 96, (1, 72), device=dev)
        embeds = vlm_model.model.language_model.embed_tokens(toks)
        pos_3d = engine.build_frame_position_ids(4, (1, 16, 16), 4)
        _ = engine.ingest_multimodal_chunk(embeds, pos_3d, prefill_kernel="tile_q")
    assert engine.seq_len == 288

    q_ids = torch.randint(0, 96, (1, 14), device=dev)
    res_eager = engine.answer_query_2pass(
        q_ids,
        max_new_tokens=12,
        focal_budget_pages=4,
        routing_mode="per_layer",
        commit_turn_to_stream=False,
        use_cudagraph=False,
    )
    res_cg = engine.answer_query_2pass(
        q_ids,
        max_new_tokens=12,
        focal_budget_pages=4,
        routing_mode="per_layer",
        commit_turn_to_stream=False,
        use_cudagraph=True,
    )
    assert len(res_cg.token_ids) == 12
    assert res_cg.token_ids == res_eager.token_ids, (
        f"CUDAGraph token_ids {res_cg.token_ids} != eager token_ids {res_eager.token_ids}"
    )

    # Poison unmasked tail slots (>= 4*16 + 14 + 12 = 90) with 1e4 spikes to prove dynamic _cg_cu_k_dyn masking
    engine.turn_bf16_k[:, 92:].fill_(1e4)
    engine.turn_bf16_v[:, 92:].fill_(-1e4)
    q_probe = torch.randn((1, 16, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    engine._cg_cu_k_dyn.zero_()
    engine._cg_cu_k_dyn[1].fill_(85)
    o_masked, lse_masked = engine._focal_ring_masked_decode_attn(0, q_probe, active_ring_cap=132)
    o_unpad, lse_unpad = exact_bf16_attention_with_lse(
        q_probe, engine.turn_bf16_k[0, :85], engine.turn_bf16_v[0, :85], engine.softmax_scale, causal=False
    )
    assert torch.allclose(o_masked.float(), o_unpad.float(), atol=5e-3, rtol=5e-3)
    assert torch.allclose(lse_masked, lse_unpad, atol=1e-5, rtol=1e-5)

    res_cg_poisoned = engine.answer_query_2pass(
        q_ids,
        max_new_tokens=12,
        focal_budget_pages=4,
        routing_mode="per_layer",
        commit_turn_to_stream=False,
        use_cudagraph=True,
    )
    assert res_cg_poisoned.token_ids == res_eager.token_ids

    # Also verify early-stopping (`stop_token_ids`) parity on CUDAGraph vs Eager
    stop_set = {res_eager.token_ids[6]}
    res_stop_eager = engine.answer_query_2pass(
        q_ids,
        max_new_tokens=12,
        focal_budget_pages=4,
        routing_mode="per_layer",
        stop_token_ids=stop_set,
        commit_turn_to_stream=False,
        use_cudagraph=False,
    )
    res_stop_cg = engine.answer_query_2pass(
        q_ids,
        max_new_tokens=12,
        focal_budget_pages=4,
        routing_mode="per_layer",
        stop_token_ids=stop_set,
        commit_turn_to_stream=False,
        use_cudagraph=True,
    )
    assert res_stop_cg.token_ids == res_stop_eager.token_ids
    assert_allotrope_page_conservation(engine.cache)
