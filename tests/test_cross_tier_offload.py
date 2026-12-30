"""Tests for Phase 2-3 Cross-Tier Compressed Swap, Dual-Mode Residual Bit-Planes, CUDAGraph Drafter, T>0 Rejection Sampling & B=4 Shared-Prefix LSE Verification."""

from __future__ import annotations

import ctypes
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sm89_fp4kv import (
    FP4_VLLM_BLOCK_HEAD_BYTES,
    HEAD_DIM,
    AdaptiveGammaController,
    AllotropeFullModelDraftGraph,
    AllotropeMixedPrecisionKVCache,
    AsyncCompressedPageSwapPool,
    DoubleBufferedHostKVVerifier,
    SealedResidualHostVerifier,
    assert_allotrope_page_conservation,
    check_dynamic_pinned_watermark,
    get_mem_available_bytes,
    rollback_allotrope_cache,
    run_cross_tier_lossless_decode,
    speculative_rejection_sample_round,
    vllm_swap_blocks_fenced,
)
from sm89_fp4kv.ctypes_lib import get_lib

requires_sm89 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="Requires NVIDIA Ada SM89+ GPU with native FP8 Tensor Cores",
)


def _mini_apply_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _rot_half(x: torch.Tensor) -> torch.Tensor:
        h = x.shape[-1] // 2
        return torch.cat([-x[..., h:], x[..., :h]], dim=-1)

    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    return (q * c + _rot_half(q) * s).to(q.dtype), (k * c + _rot_half(k) * s).to(k.dtype)


class _MiniRMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (xf * rms).to(x.dtype) * self.weight


class _MiniRotary(nn.Module):
    def __init__(self, dim: int = HEAD_DIM) -> None:
        super().__init__()
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.einsum("bt,d->btd", position_ids.float(), self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class _MiniQwen3Attn(nn.Module):
    def __init__(self, hidden: int, num_q: int, num_kv: int) -> None:
        super().__init__()
        self.scaling = 1.0 / math.sqrt(HEAD_DIM)
        self.q_proj = nn.Linear(hidden, num_q * HEAD_DIM, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(hidden, num_kv * HEAD_DIM, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(hidden, num_kv * HEAD_DIM, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(num_q * HEAD_DIM, hidden, bias=False, dtype=torch.bfloat16)
        self.q_norm = _MiniRMSNorm(HEAD_DIM)
        self.k_norm = _MiniRMSNorm(HEAD_DIM)


class _MiniDecoderLayer(nn.Module):
    def __init__(self, hidden: int, num_q: int, num_kv: int) -> None:
        super().__init__()
        self.input_layernorm = _MiniRMSNorm(hidden)
        self.self_attn = _MiniQwen3Attn(hidden, num_q, num_kv)
        self.post_attention_layernorm = _MiniRMSNorm(hidden)
        self.mlp = nn.Sequential(
            nn.Linear(hidden, hidden * 2, bias=False, dtype=torch.bfloat16),
            nn.SiLU(),
            nn.Linear(hidden * 2, hidden, bias=False, dtype=torch.bfloat16),
        )


class _MiniQwen3Base(nn.Module):
    def __init__(self, vocab: int, hidden: int, layers: int, num_q: int, num_kv: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
        self.rotary_emb = _MiniRotary(HEAD_DIM)
        self.layers = nn.ModuleList([_MiniDecoderLayer(hidden, num_q, num_kv) for _ in range(layers)])
        self.norm = _MiniRMSNorm(hidden)


class _MiniQwen3ForCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 256, layers: int = 2, num_q: int = 16, num_kv: int = 8) -> None:
        super().__init__()
        self.model = _MiniQwen3Base(vocab, hidden, layers, num_q, num_kv)
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=torch.bfloat16)
        # Inject realistic Qwen3 Layer-0 k_norm channel spike (24x) and non-degenerate logit scale
        with torch.no_grad():
            self.model.layers[0].self_attn.k_norm.weight[3] = 24.0
            self.model.layers[0].self_attn.k_norm.weight[67] = 18.0
            self.lm_head.weight.mul_(12.0)


def test_dynamic_pinned_watermark_contract() -> None:
    avail = get_mem_available_bytes()
    assert avail > 0
    ok_small, cap = check_dynamic_pinned_watermark(64 * 1024 * 1024, safety_reserve_gib=4.0)
    assert ok_small is True
    assert cap > 0
    ok_huge, _ = check_dynamic_pinned_watermark(avail + 1024**3, safety_reserve_gib=4.0)
    assert ok_huge is False


def test_adaptive_gamma_controller_throttles_and_scales() -> None:
    ctrl = AdaptiveGammaController(init_gamma=8, min_gamma=4, max_gamma=16, ewma_beta=0.5)
    assert ctrl.current_gamma() == 8
    for _ in range(4):
        ctrl.update(accepted_drafts=12, attempted_drafts=12)
    assert ctrl.current_gamma() == 16
    for _ in range(6):
        ctrl.update(accepted_drafts=1, attempted_drafts=16)
    assert ctrl.current_gamma() == 4


def test_stochastic_rejection_sampling_matches_exact_target_distribution() -> None:
    """Empirical Total Variation check proving T > 0 rejection sampling equals target p(x) even under strong draft bias."""
    gen = torch.Generator(device="cpu").manual_seed(20261230)
    # Heavily skewed/adversarial draft q vs target p across V = 6 vocabulary items
    q_single = torch.tensor([0.55, 0.25, 0.08, 0.06, 0.04, 0.02], dtype=torch.float32)
    p_single = torch.tensor([0.07, 0.13, 0.35, 0.22, 0.15, 0.08], dtype=torch.float32)
    target_probs = torch.stack([p_single, p_single], dim=0)  # gamma=1 + bonus

    counts = torch.zeros(6, dtype=torch.float64)
    trials = 6000
    for _ in range(trials):
        d_tok = int(torch.multinomial(q_single, num_samples=1, generator=gen).item())
        emitted, _, _ = speculative_rejection_sample_round(
            draft_tokens=[d_tok],
            draft_probs=q_single.unsqueeze(0),
            target_probs=target_probs,
            max_new_tokens=1,  # inspect exact first-position marginal
            generator=gen,
        )
        counts[emitted[0]] += 1.0

    emp_p = counts / trials
    tv_dist = 0.5 * float(torch.abs(emp_p - p_single.double()).sum().item())
    assert tv_dist < 0.025, f"Expected empirical TV < 0.025 vs target p, got {tv_dist:.4f} (emp={emp_p.tolist()})"


@requires_sm89
def test_async_compressed_page_swap_pool_bitwise_exact_under_compute_race() -> None:
    torch.manual_seed(2026)
    dev = torch.device("cuda:0")
    num_layers, num_q, num_kv = 4, 16, 8
    seq_len = 160

    src_cache = AllotropeMixedPrecisionKVCache(
        num_layers=num_layers,
        num_kv_heads=num_kv,
        num_q_heads=num_q,
        policy="dovetail_sm89",
        max_seq_len=512,
        batch_size=1,
        device=dev,
        shuffle_pages=True,
    )
    dst_cache = AllotropeMixedPrecisionKVCache(
        num_layers=num_layers,
        num_kv_heads=num_kv,
        num_q_heads=num_q,
        policy="dovetail_sm89",
        max_seq_len=512,
        batch_size=1,
        device=dev,
        shuffle_pages=True,
    )

    a = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
    for l_idx in range(num_layers):
        _ = torch.matmul(a, a)
        k = torch.randn((seq_len, num_kv, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        v = torch.randn((seq_len, num_kv, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        src_cache.append_layer_kv(l_idx, k, v, batch_idx=0)
        src_cache.layers[l_idx].sync_metadata_to_gpu()

    pool = AsyncCompressedPageSwapPool(device=dev, safety_reserve_gib=4.0)
    rec = pool.swap_out_async("req_prefix_160", src_cache, batch_idx=0)
    assert rec.total_pinned_bytes == 4 * (4 * 33_792 + 6 * 18_496)

    restored_len = pool.swap_in_pipelined("req_prefix_160", dst_cache, batch_idx=0)
    assert restored_len == seq_len

    q = torch.randn((1, num_q, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    for l_idx in range(num_layers):
        out_src = src_cache.decode_layer(l_idx, q)
        out_dst = dst_cache.decode_layer(l_idx, q)
        assert torch.equal(out_src, out_dst), f"Layer {l_idx} swap-in output mismatch!"

    pool.clear()
    assert pool.total_pinned_bytes == 0


@requires_sm89
def test_vllm_aosoa_2320_fenced_swap_blocks_and_aba_cookie_immunity() -> None:
    """Verify vLLM V1 2,320 B/page-head Block-Local AoSoA works with ops.swap_blocks & defeats stale-ring ABA."""
    torch.manual_seed(301)
    dev = torch.device("cuda:0")
    num_blocks = 24
    num_q, num_kv = 16, 8
    num_fp8_rings = 4
    seq_len = 83  # 6 blocks (1 Sink + 2 Body + 3 Recent)
    scale = 1.0 / math.sqrt(HEAD_DIM)

    row_bytes = num_kv * FP4_VLLM_BLOCK_HEAD_BYTES
    gpu_kv = torch.empty((num_blocks, row_bytes), dtype=torch.uint8, device=dev)
    cpu_kv = torch.empty((num_blocks, row_bytes), dtype=torch.uint8, pin_memory=True)

    num_fp8_pages = num_fp8_rings * 4
    num_ring_ph = num_fp8_pages * num_kv
    k8_d = torch.zeros((num_fp8_pages, num_kv, 2048), dtype=torch.uint8, device=dev)
    k8_s = torch.ones((num_fp8_pages, num_kv, 16), dtype=torch.float32, device=dev)
    v8_d = torch.zeros((num_fp8_pages, num_kv, 2048), dtype=torch.uint8, device=dev)
    v8_s = torch.ones((num_fp8_pages, num_kv, 16), dtype=torch.float32, device=dev)
    ring_owner = torch.full((num_ring_ph,), -1, dtype=torch.int32, device=dev)
    ring_cookie = torch.zeros((num_ring_ph,), dtype=torch.int32, device=dev)
    epoch_ctr = torch.zeros((1,), dtype=torch.int32, device=dev)

    k_true = torch.randn((seq_len, num_kv, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    v_true = torch.randn((seq_len, num_kv, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    q = torch.randn((1, num_q, HEAD_DIM), dtype=torch.bfloat16, device=dev)

    orig_blks = [2, 5, 8, 11, 14, 17]
    bt = torch.tensor([orig_blks], dtype=torch.int32, device=dev)
    slots = torch.tensor([orig_blks[t // 16] * 16 + (t % 16) for t in range(seq_len)], dtype=torch.int64, device=dev)
    qsl = torch.tensor([0, seq_len], dtype=torch.int32, device=dev)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=dev)

    lib = get_lib()
    stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
    rc = lib.sm89_vllm_reshape_and_cache_aosoa_bf16(
        ctypes.c_void_p(k_true.data_ptr()), int(k_true.stride(0)),
        ctypes.c_void_p(v_true.data_ptr()), int(v_true.stride(0)),
        ctypes.c_void_p(0),
        ctypes.c_void_p(slots.data_ptr()),
        ctypes.c_void_p(qsl.data_ptr()),
        ctypes.c_void_p(sl.data_ptr()),
        ctypes.c_void_p(bt.data_ptr()), int(bt.stride(0)), 1,
        ctypes.c_void_p(gpu_kv.data_ptr()),
        ctypes.c_void_p(k8_d.data_ptr()), ctypes.c_void_p(k8_s.data_ptr()),
        ctypes.c_void_p(v8_d.data_ptr()), ctypes.c_void_p(v8_s.data_ptr()),
        ctypes.c_void_p(ring_owner.data_ptr()),
        ctypes.c_void_p(ring_cookie.data_ptr()),
        ctypes.c_void_p(epoch_ctr.data_ptr()),
        seq_len, num_kv, num_fp8_rings, 1, 1, stream,
    )
    assert rc == 0

    # Swap blocks out to pinned CPU via vLLM's ops.swap_blocks (fenced on side D2H stream!)
    d2h_s = torch.cuda.Stream(device=dev)
    ev_out = vllm_swap_blocks_fenced(gpu_kv, cpu_kv, [(b, i) for i, b in enumerate(orig_blks)], copy_stream=d2h_s)
    ev_out.synchronize()

    # Overwrite exact same GPU block IDs with adversarial negated KV (polluting FP8 ring with same block IDs!)
    k_adv = (-6.0 * k_true + 2.5).contiguous()
    v_adv = (-8.0 * v_true - 3.0).contiguous()
    rc = lib.sm89_vllm_reshape_and_cache_aosoa_bf16(
        ctypes.c_void_p(k_adv.data_ptr()), int(k_adv.stride(0)),
        ctypes.c_void_p(v_adv.data_ptr()), int(v_adv.stride(0)),
        ctypes.c_void_p(0),
        ctypes.c_void_p(slots.data_ptr()),
        ctypes.c_void_p(qsl.data_ptr()),
        ctypes.c_void_p(sl.data_ptr()),
        ctypes.c_void_p(bt.data_ptr()), int(bt.stride(0)), 1,
        ctypes.c_void_p(gpu_kv.data_ptr()),
        ctypes.c_void_p(k8_d.data_ptr()), ctypes.c_void_p(k8_s.data_ptr()),
        ctypes.c_void_p(v8_d.data_ptr()), ctypes.c_void_p(v8_s.data_ptr()),
        ctypes.c_void_p(ring_owner.data_ptr()),
        ctypes.c_void_p(ring_cookie.data_ptr()),
        ctypes.c_void_p(epoch_ctr.data_ptr()),
        seq_len, num_kv, num_fp8_rings, 1, 1, stream,
    )
    assert rc == 0

    # Swap saved CPU blocks BACK into the exact same GPU block IDs (ABA test!)
    h2d_s = torch.cuda.Stream(device=dev)
    ev_in = vllm_swap_blocks_fenced(cpu_kv, gpu_kv, [(i, b) for i, b in enumerate(orig_blks)], copy_stream=h2d_s)
    torch.cuda.current_stream(dev).wait_event(ev_in)

    ws_o = torch.empty((1, num_q, 4, HEAD_DIM), dtype=torch.float32, device=dev)
    ws_ml = torch.empty((1, num_q, 4, 2), dtype=torch.float32, device=dev)
    out = torch.empty((1, num_q, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    rc = lib.sm89_vllm_paged_attention_aosoa_bf16(
        ctypes.c_void_p(q.data_ptr()), int(q.stride(0)),
        ctypes.c_void_p(0),
        ctypes.c_void_p(bt.data_ptr()), int(bt.stride(0)),
        ctypes.c_void_p(sl.data_ptr()),
        ctypes.c_void_p(0),
        ctypes.c_void_p(gpu_kv.data_ptr()),
        ctypes.c_void_p(k8_d.data_ptr()), ctypes.c_void_p(k8_s.data_ptr()),
        ctypes.c_void_p(v8_d.data_ptr()), ctypes.c_void_p(v8_s.data_ptr()),
        ctypes.c_void_p(ring_owner.data_ptr()),
        ctypes.c_void_p(ring_cookie.data_ptr()),
        ctypes.c_void_p(ws_o.data_ptr()), ctypes.c_void_p(ws_ml.data_ptr()),
        ctypes.c_void_p(out.data_ptr()), int(out.stride(0)),
        1, 1, num_q, num_kv, 4, num_fp8_rings, scale, 1, 1, stream,
    )
    assert rc == 0

    ref = F.scaled_dot_product_attention(
        q.unsqueeze(2),
        k_true.permute(1, 0, 2).unsqueeze(0),
        v_true.permute(1, 0, 2).unsqueeze(0),
        enable_gqa=True,
    ).squeeze(2)
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.990, f"Expected AoSoA swap + ABA cookie cosine > 0.990, got {cos:.6f}"


@requires_sm89
def test_sealed_residual_verifier_voronoi_and_bitexact_sentinel_chunk_invariance() -> None:
    """Verify 100% bitwise BF16 identity in bitexact_sentinel, 2.00x Voronoi accuracy, and chunk invariance."""
    torch.manual_seed(302)
    dev = torch.device("cuda:0")
    num_layers, num_q, num_kv = 2, 16, 8
    seq_len = 173  # 16 sink + 112 sealed body (7 pages) + 45 unsealed recent/tail!
    k_norm_w = [torch.ones(HEAD_DIM) * 1.5 for _ in range(num_layers)]
    k_norm_w[0][3] = 28.0

    k_all = [torch.randn((seq_len, num_kv, HEAD_DIM), dtype=torch.bfloat16, device=dev) for _ in range(num_layers)]
    v_all = [torch.randn((seq_len, num_kv, HEAD_DIM), dtype=torch.bfloat16, device=dev) for _ in range(num_layers)]
    k_all[0][:, :, 3] *= 18.0

    # 1. Bit-Exact Sentinel pushed incrementally in uneven chunks (19 tokens at a time)
    cache_be = AllotropeMixedPrecisionKVCache(
        num_layers, num_kv, num_q, "dovetail_sm89", max_seq_len=256, k_norm_weights=k_norm_w, device=dev, shuffle_pages=True
    )
    ver_be = SealedResidualHostVerifier(cache_be, mode="bitexact_sentinel", safety_reserve_gib=4.0)
    for off in range(0, seq_len, 19):
        end = min(seq_len, off + 19)
        ver_be.append_batch_kv_all_layers([k[off:end] for k in k_all], [v[off:end] for v in v_all])
    ver_be.d2h_stream.synchronize()

    assert ver_be.seq_len == seq_len
    assert ver_be.num_sealed_body_pages == 7
    assert 8.0 < ver_be.effective_bits_per_elem < 11.5

    for l_idx in range(num_layers):
        ver_be._enqueue_layer_h2d(l_idx, slot=0, wait_comp_slot=False)
        ver_be._assemble_prefix_kv_on_gpu(l_idx, slot=0, L=seq_len)
        rec_k = ver_be.gpu_staging_k[0][:seq_len]
        rec_v = ver_be.gpu_staging_v[0][:seq_len]
        assert torch.equal(rec_k.view(torch.int16), k_all[l_idx].view(torch.int16)), f"Layer {l_idx} K bit mismatch!"
        assert torch.equal(rec_v.view(torch.int16), v_all[l_idx].view(torch.int16)), f"Layer {l_idx} V bit mismatch!"
    assert_allotrope_page_conservation(cache_be)

    # 2. Voronoi 8.00-bpe (exact 2.00x) pushed in one shot vs uneven chunks
    cache_v1 = AllotropeMixedPrecisionKVCache(
        num_layers, num_kv, num_q, "dovetail_sm89", max_seq_len=256, k_norm_weights=k_norm_w, device=dev
    )
    ver_v1 = SealedResidualHostVerifier(cache_v1, mode="voronoi_8bpe", safety_reserve_gib=4.0)
    ver_v1.append_batch_kv_all_layers(k_all, v_all)
    ver_v1.d2h_stream.synchronize()

    cache_v2 = AllotropeMixedPrecisionKVCache(
        num_layers, num_kv, num_q, "dovetail_sm89", max_seq_len=256, k_norm_weights=k_norm_w, device=dev
    )
    ver_v2 = SealedResidualHostVerifier(cache_v2, mode="voronoi_8bpe", safety_reserve_gib=4.0)
    for off in range(0, seq_len, 13):
        end = min(seq_len, off + 13)
        ver_v2.append_batch_kv_all_layers([k[off:end] for k in k_all], [v[off:end] for v in v_all])
    ver_v2.d2h_stream.synchronize()

    assert ver_v1.effective_bits_per_elem == 8.0
    for l_idx in range(num_layers):
        assert torch.equal(ver_v1.host_voronoi_u8[l_idx][:7], ver_v2.host_voronoi_u8[l_idx][:7])
        ver_v1._enqueue_layer_h2d(l_idx, slot=0, wait_comp_slot=False)
        ver_v1._assemble_prefix_kv_on_gpu(l_idx, slot=0, L=seq_len)
        rk = ver_v1.gpu_staging_k[0][:seq_len].float()
        rv = ver_v1.gpu_staging_v[0][:seq_len].float()
        rel_l2 = ((rk - k_all[l_idx].float()).norm() + (rv - v_all[l_idx].float()).norm()) / (
            k_all[l_idx].float().norm() + v_all[l_idx].float().norm()
        )
        assert float(rel_l2.item()) < 0.002


@requires_sm89
def test_full_model_cudagraph_drafter_and_shared_prefix_b4_lse() -> None:
    """Verify AllotropeFullModelDraftGraph zero-sync drafting, exact lossless decode, and B=4 shared-prefix LSE."""
    torch.manual_seed(303)
    dev = torch.device("cuda:0")
    model = _MiniQwen3ForCausalLM(vocab=96, hidden=256, layers=2, num_q=16, num_kv=8).to(dev).eval()
    k_norms = [blk.self_attn.k_norm.weight.detach() for blk in model.model.layers]

    cache = AllotropeMixedPrecisionKVCache(
        num_layers=2,
        num_kv_heads=8,
        num_q_heads=16,
        policy="dovetail_sm89",
        max_seq_len=512,
        k_norm_weights=k_norms,
        device=dev,
        shuffle_pages=True,
    )
    ver_be = SealedResidualHostVerifier(cache, mode="bitexact_sentinel", max_verify_q=16, safety_reserve_gib=4.0)

    prompt = torch.randint(0, 96, (1, 133), device=dev)
    last_logits = ver_be.prefill_chunked(model, prompt[:, :-1], _mini_apply_rotary, chunk_size=48)
    assert ver_be.seq_len == 132
    assert cache.seq_len(0) == 132
    _ = last_logits

    # Capture 2-layer full-model CUDAGraph AFTER prefill (verifying scratch-page capture isolation!)
    draft_graph = AllotropeFullModelDraftGraph(model, cache, _mini_apply_rotary, max_gamma=8)
    assert cache.seq_len(0) == 132
    assert_allotrope_page_conservation(cache)

    # Verify Shared-Prefix B=4 Single-PCIe-Sweep Two-Term LSE matches 4 separate single-branch verifications!
    branches = torch.randint(0, 96, (4, 7), device=dev)
    ver_be.reset_stats()
    batched_logits = ver_be.verify_shared_prefix_branches(model, branches, _mini_apply_rotary)
    h2d_single_sweep = ver_be.total_h2d_bytes
    assert h2d_single_sweep > 0

    ver_be.reset_stats()
    for b in range(4):
        ref_b = ver_be.verify_forward_bf16(model, branches[b : b + 1], _mini_apply_rotary, commit_all=False)
        cos_b = F.cosine_similarity(batched_logits[b].float().flatten(), ref_b.float().flatten(), dim=0).item()
        assert cos_b > 0.99999, f"Branch {b} LSE cosine {cos_b} <= 0.99999"
    assert ver_be.total_h2d_bytes == 4 * h2d_single_sweep

    # Verify closed-loop lossless speculative decode (CUDAGraph draft + bitexact_sentinel verify)
    # matches exact 1-by-1 BF16 reference greedy generation token-for-token!
    first_tok = int(prompt[0, -1].item())
    spec_res = run_cross_tier_lossless_decode(
        model=model,
        first_token_id=first_tok,
        num_tokens_to_decode=20,
        allotrope_cache=cache,
        host_verifier=ver_be,
        apply_rotary_fn=_mini_apply_rotary,
        gamma=6,
        draft_graph=draft_graph,
    )

    # Ground-truth pure BF16 greedy reference from exact same prompt
    ref_cache = AllotropeMixedPrecisionKVCache(2, 8, 16, "dovetail_sm89", max_seq_len=512, k_norm_weights=k_norms, device=dev)
    ref_ver = SealedResidualHostVerifier(ref_cache, mode="bitexact_sentinel", max_verify_q=16, safety_reserve_gib=4.0)
    ref_ver.prefill_chunked(model, prompt[:, :-1], _mini_apply_rotary, chunk_size=48)
    ref_tokens = [first_tok]
    cur = first_tok
    for _ in range(20):
        lg = ref_ver.verify_forward_bf16(
            model, torch.tensor([[cur]], dtype=torch.long, device=dev), _mini_apply_rotary, commit_all=True
        )
        cur = int(lg[0].argmax(dim=-1).item())
        ref_tokens.append(cur)

    assert spec_res["token_ids"] == ref_tokens


@requires_sm89
def test_rollback_allotrope_cache_conserves_pages_across_demotions() -> None:
    torch.manual_seed(77)
    dev = torch.device("cuda:0")
    cache = AllotropeMixedPrecisionKVCache(
        num_layers=2,
        num_kv_heads=8,
        num_q_heads=16,
        policy="dovetail_sm89",
        max_seq_len=512,
        batch_size=1,
        device=dev,
        shuffle_pages=True,
    )
    k0 = torch.randn((96, 8, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    v0 = torch.randn((96, 8, HEAD_DIM), dtype=torch.bfloat16, device=dev)
    for l_idx in range(2):
        cache.append_layer_kv(l_idx, k0, v0, batch_idx=0)
    assert_allotrope_page_conservation(cache)

    for _ in range(5):
        kd = torch.randn((15, 8, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        vd = torch.randn((15, 8, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        for l_idx in range(2):
            cache.append_layer_kv(l_idx, kd, vd, batch_idx=0)
        assert cache.seq_len(0) == 111
        rollback_allotrope_cache(cache, 96, batch_idx=0)
        assert cache.seq_len(0) == 96
        assert_allotrope_page_conservation(cache)


@requires_sm89
def test_double_buffered_host_verifier_commit_and_h2d_bytes() -> None:
    dev = torch.device("cuda:0")
    verifier = DoubleBufferedHostKVVerifier(
        num_layers=2,
        num_q_heads=16,
        num_kv_heads=8,
        max_seq_len=128,
        device=dev,
        max_verify_q=16,
        safety_reserve_gib=4.0,
    )
    verifier.gpu_new_kv.normal_()
    verifier.commit_accepted_kv(12)
    verifier.d2h_stream.synchronize()
    assert verifier.seq_len == 12
    assert torch.allclose(verifier.host_kv[0][:12].to(dev), verifier.gpu_new_kv[0, :12])
