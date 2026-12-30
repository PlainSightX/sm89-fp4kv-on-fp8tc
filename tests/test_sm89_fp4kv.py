"""Unit, CUDA Graph, and vLLM V1 backend contract tests for sm89-fp4kv-on-fp8tc."""

from __future__ import annotations

import ctypes
import math
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from sm89_fp4kv import (
    FP4_VLLM_BLOCK_HEAD_BYTES,
    FP4_WIRE_BYTES_PER_PAGE_HEAD,
    FP8_WIRE_BYTES_PER_PAGE_HEAD,
    HEAD_DIM,
    PAGE_SIZE,
    VPT_FOCAL_SKIP_BIT,
    AllotropeMixedPrecisionKVCache,
    KVPolicyConfig,
    PagedMixedPrecisionKVLayer,
    compute_rope_commutative_k_smoother,
    extract_model_k_norm_weights,
    install_vllm_allotrope_backend,
    uninstall_vllm_allotrope_backend,
)
from sm89_fp4kv.ctypes_lib import ensure_shared_lib, get_lib
from sm89_fp4kv.vllm_backend import _slice_fp4_soa_views

REPO_ROOT = Path(__file__).resolve().parent.parent
requires_sm89 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="Requires NVIDIA Ada SM89+ GPU with native FP8 Tensor Cores",
)


def _has_vllm() -> bool:
    try:
        import vllm  # noqa: F401
        return True
    except Exception:
        return False


def test_rope_commutative_smoother_commutes_with_planar_rotation() -> None:
    torch.manual_seed(0)
    k_norm_w = torch.ones(HEAD_DIM) * 1.8
    k_norm_w[5] = 68.0
    k_norm_w[39] = 24.0

    # Default alpha matches KVPolicyConfig.smooth_alpha (0.85)
    pol = KVPolicyConfig.from_name("dovetail_sm89")
    q_def, k_def_inv = compute_rope_commutative_k_smoother(k_norm_w)
    q_pol, _ = compute_rope_commutative_k_smoother(k_norm_w, alpha=pol.smooth_alpha)
    assert torch.equal(q_def, q_pol)
    assert q_def.shape == (HEAD_DIM,)
    assert torch.allclose(q_def * k_def_inv, torch.ones(HEAD_DIM), atol=1e-6)
    assert torch.equal(q_def[:64], q_def[64:])

    # Verify exact algebraic invariance under half-rotated RoPE
    theta = torch.randn(64)
    cos = torch.cat([theta.cos(), theta.cos()])
    sin = torch.cat([theta.sin(), theta.sin()])

    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([-x[64:], x[:64]])

    def apply_rope(x: torch.Tensor) -> torch.Tensor:
        return x * cos + rotate_half(x) * sin

    q_pre = torch.randn(HEAD_DIM)
    k_pre = torch.randn(HEAD_DIM) * k_norm_w

    q_post = apply_rope(q_pre)
    k_post = apply_rope(k_pre)

    dot_orig = torch.dot(q_post, k_post)
    dot_smoothed = torch.dot(q_post * q_def, k_post * k_def_inv)
    assert torch.allclose(dot_orig, dot_smoothed, rtol=1e-5, atol=1e-4)
    assert torch.allclose(apply_rope(k_pre * k_def_inv), k_post * k_def_inv, rtol=1e-5, atol=1e-5)


def test_public_tree_hygiene_passes() -> None:
    res = subprocess.run(
        ["python3", str(REPO_ROOT / "tools" / "check_public_tree.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout


@requires_sm89
def test_cuda_shared_lib_builds_and_fp8_matches_sdpa() -> None:
    lib_path = ensure_shared_lib()
    assert lib_path.is_file()

    torch.manual_seed(7)
    seq_len = 277  # Non-multiple of 16 (18 pages; tail page has 5 tokens)
    num_q_heads = 16
    num_kv_heads = 8

    cache = AllotropeMixedPrecisionKVCache(
        num_layers=1,
        num_kv_heads=num_kv_heads,
        num_q_heads=num_q_heads,
        policy="fp8_e4m3",
        max_seq_len=512,
        shuffle_pages=True,
    )
    k = torch.randn((seq_len, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    v = torch.randn((seq_len, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    q = torch.randn((1, num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda")

    cache.append_layer_kv(0, k, v)
    got = cache.decode_layer(0, q)

    ref = F.scaled_dot_product_attention(
        q.unsqueeze(2),
        k.permute(1, 0, 2).unsqueeze(0),
        v.permute(1, 0, 2).unsqueeze(0),
        enable_gqa=True,
    ).squeeze(2)

    cos = F.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
    assert cos > 0.9985, f"Expected FP8 Tensor-Core cosine > 0.9985, got {cos}"


@requires_sm89
def test_dovetail_outperforms_naive_e2m1_under_qwen3_style_outliers() -> None:
    torch.manual_seed(123)
    seq_len = 320
    num_q_heads = 16
    num_kv_heads = 8

    k_norm_w = torch.ones(HEAD_DIM) * 1.9
    k_norm_w[3] = 65.0
    k_norm_w[41] = 28.0

    k = torch.randn((seq_len, num_kv_heads, HEAD_DIM), dtype=torch.float32, device="cuda") * k_norm_w.cuda()
    v = torch.randn((seq_len, num_kv_heads, HEAD_DIM), dtype=torch.float32, device="cuda")
    v[:, :, 17] *= 9.0
    k_bf16 = k.bfloat16()
    v_bf16 = v.bfloat16()
    q_bf16 = torch.randn((1, num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda")

    ref = F.scaled_dot_product_attention(
        q_bf16.unsqueeze(2),
        k_bf16.permute(1, 0, 2).unsqueeze(0),
        v_bf16.permute(1, 0, 2).unsqueeze(0),
        enable_gqa=True,
    ).squeeze(2)

    naive = AllotropeMixedPrecisionKVCache(
        1, num_kv_heads, num_q_heads, "naive_e2m1", max_seq_len=512, shuffle_pages=True
    )
    dovetail = AllotropeMixedPrecisionKVCache(
        1,
        num_kv_heads,
        num_q_heads,
        "dovetail_sm89",
        max_seq_len=512,
        k_norm_weights=[k_norm_w],
        shuffle_pages=True,
    )
    naive.append_layer_kv(0, k_bf16, v_bf16)
    dovetail.append_layer_kv(0, k_bf16, v_bf16)

    out_naive = naive.decode_layer(0, q_bf16)
    out_dovetail = dovetail.decode_layer(0, q_bf16)

    mse_naive = (out_naive.float() - ref.float()).square().mean().item()
    mse_dovetail = (out_dovetail.float() - ref.float()).square().mean().item()
    cos_naive = F.cosine_similarity(out_naive.float().flatten(), ref.float().flatten(), dim=0).item()
    cos_dovetail = F.cosine_similarity(out_dovetail.float().flatten(), ref.float().flatten(), dim=0).item()

    assert cos_dovetail > 0.990, f"Expected Dovetail cosine > 0.990, got {cos_dovetail}"
    assert cos_dovetail > cos_naive, f"Expected Dovetail cosine ({cos_dovetail}) > Naive ({cos_naive})"
    assert mse_dovetail < 0.65 * mse_naive, (
        f"Expected Dovetail MSE ({mse_dovetail:.6f}) < 0.65x Naive-E2M1 MSE ({mse_naive:.6f})"
    )


@requires_sm89
def test_streaming_decode_auto_demotes_recent_fp8_pages_to_fp4_body() -> None:
    torch.manual_seed(99)
    num_q_heads = 16
    num_kv_heads = 8
    layer = PagedMixedPrecisionKVLayer(
        num_kv_heads=num_kv_heads,
        num_q_heads=num_q_heads,
        policy=KVPolicyConfig.from_name("dovetail_sm89"),
        max_seq_len=256,
        shuffle_pages=True,
    )

    layer.append_kv(
        torch.randn((64, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda"),
        torch.randn((64, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda"),
    )
    assert layer.tier_page_counts(0) == (0, 4)

    for _ in range(50):
        layer.append_kv(
            torch.randn((1, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda"),
            torch.randn((1, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda"),
        )
    fp4_pages, fp8_pages = layer.tier_page_counts(0)
    assert (fp4_pages, fp8_pages) == (4, 4)
    expected_bytes = num_kv_heads * (4 * FP4_WIRE_BYTES_PER_PAGE_HEAD + 4 * FP8_WIRE_BYTES_PER_PAGE_HEAD)
    assert layer.active_kv_bytes(0) == expected_bytes

    ws_o = torch.empty((1, num_q_heads, 8, HEAD_DIM), dtype=torch.float32, device="cuda")
    ws_ml = torch.empty((1, num_q_heads, 8, 2), dtype=torch.float32, device="cuda")
    q = torch.randn((1, num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    out = layer.decode_attention(q, ws_o, ws_ml)
    assert torch.isfinite(out).all()

    chunked = PagedMixedPrecisionKVLayer(
        num_kv_heads=num_kv_heads,
        num_q_heads=num_q_heads,
        policy=KVPolicyConfig.from_name("dovetail_sm89"),
        max_seq_len=512,
        shuffle_pages=True,
    )
    for _ in range(4):
        chunked.append_kv(
            torch.randn((128, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda"),
            torch.randn((128, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda"),
        )
    assert chunked.tier_page_counts(0) == (28, 4)


@requires_sm89
def test_batched_variable_length_decode_and_cudagraph_in_place_streaming() -> None:
    torch.manual_seed(314)
    batch_size = 4
    num_layers = 3
    num_q_heads = 16
    num_kv_heads = 8
    init_lens = [71, 145, 223, 309]

    cache = AllotropeMixedPrecisionKVCache(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        num_q_heads=num_q_heads,
        policy="dovetail_sm89",
        max_seq_len=512,
        batch_size=batch_size,
        shuffle_pages=True,
    )

    k_hist: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    v_hist: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]

    for l_idx in range(num_layers):
        for b, sl in enumerate(init_lens):
            kb = torch.randn((sl, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
            vb = torch.randn((sl, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
            cache.append_layer_kv(l_idx, kb, vb, batch_idx=b)
            k_hist[l_idx].append(kb)
            v_hist[l_idx].append(vb)

    # Capture multi-layer CUDAGraph once before streaming decode steps
    runner = cache.capture_decode_graph(num_splits=4)

    q_init = torch.randn((batch_size, num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    graph_outs = [t.clone() for t in runner.replay(q_init)]
    for l_idx in range(num_layers):
        eager_out = cache.decode_layer(l_idx, q_init, num_splits=4)
        assert torch.equal(graph_outs[l_idx], eager_out)

    # Stream 20 batched decode steps (crossing 16-token boundaries & demoting FP8->FP4 pages!)
    # without recapturing the CUDA Graph
    for _ in range(20):
        for l_idx in range(num_layers):
            kn = torch.randn((batch_size, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
            vn = torch.randn((batch_size, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
            cache.append_layer_batch_kv(l_idx, kn, vn)
            for b in range(batch_size):
                k_hist[l_idx][b] = torch.cat([k_hist[l_idx][b], kn[b : b + 1]], dim=0)
                v_hist[l_idx][b] = torch.cat([v_hist[l_idx][b], vn[b : b + 1]], dim=0)

    q_after = torch.randn((batch_size, num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    graph_outs_after = [t.clone() for t in runner.replay(q_after)]

    for l_idx in range(num_layers):
        eager_after = cache.decode_layer(l_idx, q_after, num_splits=4)
        assert torch.equal(graph_outs_after[l_idx], eager_after)
        for b in range(batch_size):
            ref_b = F.scaled_dot_product_attention(
                q_after[b : b + 1].unsqueeze(2),
                k_hist[l_idx][b].permute(1, 0, 2).unsqueeze(0),
                v_hist[l_idx][b].permute(1, 0, 2).unsqueeze(0),
                enable_gqa=True,
            ).squeeze(2).squeeze(0)
            cos = F.cosine_similarity(
                graph_outs_after[l_idx][b].float().flatten(), ref_b.float().flatten(), dim=0
            ).item()
            assert cos > 0.990, f"Batch item {b} layer {l_idx} cosine {cos} <= 0.990"


@requires_sm89
def test_vllm_strided_ragged_chunked_prefill_and_spec_registration() -> None:
    torch.manual_seed(777)
    num_blocks = 32
    num_q_heads = 16
    num_kv_heads = 8
    num_fp8_rings = 4
    scale = 1.0 / math.sqrt(HEAD_DIM)

    # Simulate vLLM V1 unified uint8 KV tensor [num_blocks, num_kv_heads * 2312]
    kv_tensor = torch.zeros((num_blocks, num_kv_heads * FP4_WIRE_BYTES_PER_PAGE_HEAD), dtype=torch.uint8, device="cuda")
    k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps = _slice_fp4_soa_views(kv_tensor, num_kv_heads)

    num_fp8_pages = num_fp8_rings * 4
    k8_d = torch.zeros((num_fp8_pages, num_kv_heads, 2048), dtype=torch.uint8, device="cuda")
    k8_s = torch.ones((num_fp8_pages, num_kv_heads, PAGE_SIZE), dtype=torch.float32, device="cuda")
    v8_d = torch.zeros((num_fp8_pages, num_kv_heads, 2048), dtype=torch.uint8, device="cuda")
    v8_s = torch.ones((num_fp8_pages, num_kv_heads, PAGE_SIZE), dtype=torch.float32, device="cuda")
    ring_owner = torch.full((num_fp8_pages,), -1, dtype=torch.int32, device="cuda")

    # Simulate non-contiguous QKV-split tensors [T + 2_pad, q_dim + 2*kv_dim] just like vLLM Qwen3Attention!
    seq0_len = 85
    seq1_ctx = 64
    seq1_chunk = 23
    seq1_total = seq1_ctx + seq1_chunk

    # Step 1: Prefill seq0 (85 tok) + first chunk of seq1 (64 tok) + 2 padded CUDA-Graph dummy tokens (slot = -1)
    t_step1 = seq0_len + seq1_ctx
    qkv_step1 = torch.randn((t_step1 + 2, (num_q_heads + 2 * num_kv_heads) * HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    _, k_s1, v_s1 = qkv_step1.split([num_q_heads * HEAD_DIM, num_kv_heads * HEAD_DIM, num_kv_heads * HEAD_DIM], dim=-1)
    k_s1 = k_s1.view(-1, num_kv_heads, HEAD_DIM)
    v_s1 = v_s1.view(-1, num_kv_heads, HEAD_DIM)
    assert not k_s1.is_contiguous()  # Confirms strided QKV view!

    bt = torch.zeros((2, 8), dtype=torch.int32, device="cuda")
    bt[0, :6] = torch.tensor([3, 11, 7, 19, 2, 15], dtype=torch.int32)
    bt[1, :6] = torch.tensor([5, 21, 9, 14, 27, 12], dtype=torch.int32)

    slots1: list[int] = []
    for t in range(seq0_len):
        slots1.append(int(bt[0, t // 16].item()) * 16 + (t % 16))
    for t in range(seq1_ctx):
        slots1.append(int(bt[1, t // 16].item()) * 16 + (t % 16))
    slots1.extend([-1, -1])  # PAD_SLOT_ID
    slot_t1 = torch.tensor(slots1, dtype=torch.int64, device="cuda")
    qsl1 = torch.tensor([0, seq0_len, t_step1], dtype=torch.int32, device="cuda")
    sl1 = torch.tensor([seq0_len, seq1_ctx], dtype=torch.int32, device="cuda")

    lib = get_lib()
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    rc = lib.sm89_vllm_reshape_and_cache_bf16(
        ctypes.c_void_p(k_s1.data_ptr()), int(k_s1.stride(0)),
        ctypes.c_void_p(v_s1.data_ptr()), int(v_s1.stride(0)),
        ctypes.c_void_p(0),
        ctypes.c_void_p(slot_t1.data_ptr()),
        ctypes.c_void_p(qsl1.data_ptr()),
        ctypes.c_void_p(sl1.data_ptr()),
        ctypes.c_void_p(bt.data_ptr()), int(bt.stride(0)), 2,
        ctypes.c_void_p(k_fp4_d.data_ptr()), ctypes.c_void_p(k_fp4_ms.data_ptr()), ctypes.c_void_p(k_fp4_ps.data_ptr()),
        ctypes.c_void_p(v_fp4_d.data_ptr()), ctypes.c_void_p(v_fp4_ms.data_ptr()), ctypes.c_void_p(v_fp4_ps.data_ptr()),
        ctypes.c_void_p(k8_d.data_ptr()), ctypes.c_void_p(k8_s.data_ptr()),
        ctypes.c_void_p(v8_d.data_ptr()), ctypes.c_void_p(v8_s.data_ptr()),
        ctypes.c_void_p(ring_owner.data_ptr()),
        int(slot_t1.numel()), num_kv_heads, num_fp8_rings, 1, 1, stream,
    )
    assert rc == 0

    # Step 2: Mixed continuous-batching step!
    # Req 0 runs 1-token decode (seq_len 85 -> 86); Req 1 runs 23-token chunked prefill (seq_len 64 -> 87)!
    t_step2 = 1 + seq1_chunk
    qkv_step2 = torch.randn((t_step2, (num_q_heads + 2 * num_kv_heads) * HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    q_s2, k_s2, v_s2 = qkv_step2.split([num_q_heads * HEAD_DIM, num_kv_heads * HEAD_DIM, num_kv_heads * HEAD_DIM], dim=-1)
    q_s2 = q_s2.view(-1, num_q_heads, HEAD_DIM)
    k_s2 = k_s2.view(-1, num_kv_heads, HEAD_DIM)
    v_s2 = v_s2.view(-1, num_kv_heads, HEAD_DIM)

    slots2 = [int(bt[0, 85 // 16].item()) * 16 + (85 % 16)]
    for t in range(seq1_ctx, seq1_total):
        slots2.append(int(bt[1, t // 16].item()) * 16 + (t % 16))
    slot_t2 = torch.tensor(slots2, dtype=torch.int64, device="cuda")
    qsl2 = torch.tensor([0, 1, t_step2], dtype=torch.int32, device="cuda")
    sl2 = torch.tensor([seq0_len + 1, seq1_total], dtype=torch.int32, device="cuda")

    rc = lib.sm89_vllm_reshape_and_cache_bf16(
        ctypes.c_void_p(k_s2.data_ptr()), int(k_s2.stride(0)),
        ctypes.c_void_p(v_s2.data_ptr()), int(v_s2.stride(0)),
        ctypes.c_void_p(0),
        ctypes.c_void_p(slot_t2.data_ptr()),
        ctypes.c_void_p(qsl2.data_ptr()),
        ctypes.c_void_p(sl2.data_ptr()),
        ctypes.c_void_p(bt.data_ptr()), int(bt.stride(0)), 2,
        ctypes.c_void_p(k_fp4_d.data_ptr()), ctypes.c_void_p(k_fp4_ms.data_ptr()), ctypes.c_void_p(k_fp4_ps.data_ptr()),
        ctypes.c_void_p(v_fp4_d.data_ptr()), ctypes.c_void_p(v_fp4_ms.data_ptr()), ctypes.c_void_p(v_fp4_ps.data_ptr()),
        ctypes.c_void_p(k8_d.data_ptr()), ctypes.c_void_p(k8_s.data_ptr()),
        ctypes.c_void_p(v8_d.data_ptr()), ctypes.c_void_p(v8_s.data_ptr()),
        ctypes.c_void_p(ring_owner.data_ptr()),
        int(slot_t2.numel()), num_kv_heads, num_fp8_rings, 1, 1, stream,
    )
    assert rc == 0

    ws_o = torch.empty((t_step2, num_q_heads, 4, HEAD_DIM), dtype=torch.float32, device="cuda")
    ws_ml = torch.empty((t_step2, num_q_heads, 4, 2), dtype=torch.float32, device="cuda")
    out_s2 = torch.empty((t_step2, num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda")

    rc = lib.sm89_vllm_paged_attention_bf16(
        ctypes.c_void_p(q_s2.data_ptr()), int(q_s2.stride(0)),
        ctypes.c_void_p(0),
        ctypes.c_void_p(bt.data_ptr()), int(bt.stride(0)),
        ctypes.c_void_p(sl2.data_ptr()),
        ctypes.c_void_p(qsl2.data_ptr()),
        ctypes.c_void_p(k_fp4_d.data_ptr()), ctypes.c_void_p(k_fp4_ms.data_ptr()), ctypes.c_void_p(k_fp4_ps.data_ptr()),
        ctypes.c_void_p(v_fp4_d.data_ptr()), ctypes.c_void_p(v_fp4_ms.data_ptr()), ctypes.c_void_p(v_fp4_ps.data_ptr()),
        ctypes.c_void_p(k8_d.data_ptr()), ctypes.c_void_p(k8_s.data_ptr()),
        ctypes.c_void_p(v8_d.data_ptr()), ctypes.c_void_p(v8_s.data_ptr()),
        ctypes.c_void_p(ring_owner.data_ptr()),
        ctypes.c_void_p(ws_o.data_ptr()), ctypes.c_void_p(ws_ml.data_ptr()),
        ctypes.c_void_p(out_s2.data_ptr()), int(out_s2.stride(0)),
        t_step2, 2, num_q_heads, num_kv_heads, 4, num_fp8_rings, scale, 1, 1, stream,
    )
    assert rc == 0

    # Verify Req 0 decode token against exact SDPA
    k0_full = torch.cat([k_s1[:seq0_len], k_s2[:1]], dim=0)
    v0_full = torch.cat([v_s1[:seq0_len], v_s2[:1]], dim=0)
    ref0 = F.scaled_dot_product_attention(
        q_s2[:1].permute(1, 0, 2).unsqueeze(0),
        k0_full.permute(1, 0, 2).unsqueeze(0),
        v0_full.permute(1, 0, 2).unsqueeze(0),
        enable_gqa=True,
    ).squeeze(0).permute(1, 0, 2)
    cos0 = F.cosine_similarity(out_s2[:1].float().flatten(), ref0.float().flatten(), dim=0).item()
    assert cos0 > 0.992, f"Mixed batch decode req0 cosine {cos0} <= 0.992"

    # Verify Req 1 causal chunked-prefill tokens (attending over 64 cached + 23 new causal tokens!)
    k1_full = torch.cat([k_s1[seq0_len:t_step1], k_s2[1:]], dim=0)
    v1_full = torch.cat([v_s1[seq0_len:t_step1], v_s2[1:]], dim=0)
    for q_off in range(seq1_chunk):
        causal_len = seq1_ctx + q_off + 1
        ref1_tok = F.scaled_dot_product_attention(
            q_s2[1 + q_off : 2 + q_off].permute(1, 0, 2).unsqueeze(0),
            k1_full[:causal_len].permute(1, 0, 2).unsqueeze(0),
            v1_full[:causal_len].permute(1, 0, 2).unsqueeze(0),
            enable_gqa=True,
        ).squeeze(0).permute(1, 0, 2)
        cos1 = F.cosine_similarity(out_s2[1 + q_off : 2 + q_off].float().flatten(), ref1_tok.float().flatten(), dim=0).item()
        assert cos1 > 0.991, f"Chunked prefill token {q_off} cosine {cos1} <= 0.991"

    if _has_vllm():
        backend_cls = install_vllm_allotrope_backend(policy="dovetail_sm89", force_inprocess_v1=False)
        try:
            from sm89_fp4kv.vllm_backend import AllotropeFP4AttentionSpec
            spec = AllotropeFP4AttentionSpec(block_size=16, num_kv_heads=8, head_size=128, dtype=torch.uint8)
            bf16_block_bytes = 2 * 16 * 8 * 128 * 2
            assert spec.page_size_bytes == 8 * FP4_VLLM_BLOCK_HEAD_BYTES  # 18,560 B (145 * 16B AoSoA) vs 65,536 B
            assert round(bf16_block_bytes / spec.page_size_bytes, 2) == 3.53
            assert backend_cls.get_kv_cache_shape(100, 16, 8, 128) == (100, 18560)
            # CpuGpuOffloadingHandler (vllm/v1/kv_offload/worker/cpu_gpu.py) rank-probe compatibility
            assert backend_cls.get_kv_cache_shape(1, 16, 1, 256) == (1, FP4_VLLM_BLOCK_HEAD_BYTES)
        finally:
            uninstall_vllm_allotrope_backend()


@requires_sm89
def test_pd_wire_pack_and_disjoint_unpack_is_bitwise_exact() -> None:
    torch.manual_seed(2026)
    num_q_heads = 16
    num_kv_heads = 8
    seq_len = 165  # 11 pages (1 sink FP8 + 7 body FP4 + 3 recent FP8)

    prod = AllotropeMixedPrecisionKVCache(2, num_kv_heads, num_q_heads, "dovetail_sm89", 256, shuffle_pages=True)
    cons = AllotropeMixedPrecisionKVCache(2, num_kv_heads, num_q_heads, "dovetail_sm89", 256, shuffle_pages=True)
    cons.layers[0]._alloc_vpt_page(want_fp8=False)
    cons.layers[0]._alloc_vpt_page(want_fp8=True)

    for l_idx in range(2):
        prod.append_layer_kv(
            l_idx,
            torch.randn((seq_len, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda"),
            torch.randn((seq_len, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda"),
        )
        tf, offs, wire = prod.layers[l_idx].pack_pd_wire_gpu(0)
        pin_host = wire.cpu().pin_memory()
        cons.layers[l_idx].unpack_pd_wire_gpu(seq_len, tf, offs, pin_host.cuda(), 0)

    assert prod.layers[0].vpt_tables[0] != cons.layers[0].vpt_tables[0]
    q = torch.randn((1, num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda")
    for l_idx in range(2):
        assert torch.equal(prod.decode_layer(l_idx, q), cons.decode_layer(l_idx, q))


def test_qwen3_vl_interleaved_3d_mrope_commutation_and_k_norm_extraction() -> None:
    """Verify Qwen3-VL 3D interleaved M-RoPE [24, 20, 20] commutes with pair-RMS smoother to <1e-6."""
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLTextRotaryEmbedding,
        apply_rotary_pos_emb,
    )

    torch.manual_seed(401)
    cfg = Qwen3VLTextConfig(
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=HEAD_DIM,
        rope_scaling={"rope_type": "default", "mrope_section": [24, 20, 20]},
    )
    rotary = Qwen3VLTextRotaryEmbedding(cfg)

    k_norm_w = torch.ones(HEAD_DIM, dtype=torch.float32) * 1.6
    k_norm_w[3] = 42.0
    k_norm_w[29] = 19.5
    k_norm_w[91] = 27.0
    q_smooth, k_smooth_inv = compute_rope_commutative_k_smoother(k_norm_w)

    # Arbitrary 3D (T, H, W) video/image grid position IDs: shape (3, B=1, S=17)
    pos_3d = torch.stack(
        [
            torch.arange(0, 17, dtype=torch.long),
            (torch.arange(0, 17, dtype=torch.long) * 3) % 14,
            (torch.arange(0, 17, dtype=torch.long) * 5) % 14,
        ],
        dim=0,
    ).unsqueeze(1)
    q = torch.randn((1, 16, 17, HEAD_DIM), dtype=torch.float32)
    k = torch.randn((1, 8, 17, HEAD_DIM), dtype=torch.float32) * k_norm_w
    cos, sin = rotary(k.transpose(1, 2), pos_3d)

    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)
    _, k_pre_smooth_rot = apply_rotary_pos_emb(q, k * k_smooth_inv, cos, sin)
    k_post_rot_smooth = k_rot * k_smooth_inv
    max_comm_err = (k_pre_smooth_rot - k_post_rot_smooth).abs().max().item()
    assert max_comm_err < 1e-5, f"3D M-RoPE commutation error {max_comm_err} >= 1e-5"

    # Dot product invariance across all GQA pairs and 3D positions
    k_rep = k_rot.repeat_interleave(2, dim=1)
    k_sm_rep = k_post_rot_smooth.repeat_interleave(2, dim=1)
    dots_orig = (q_rot * k_rep).sum(dim=-1)
    dots_sm = ((q_rot * q_smooth) * k_sm_rep).sum(dim=-1)
    assert torch.allclose(dots_orig, dots_sm, rtol=1e-5, atol=1e-4)

    # Verify extract_model_k_norm_weights ignores non-128D ViT blocks and extracts language_model layers
    class _DummyViTBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = torch.nn.MultiheadAttention(embed_dim=1024, num_heads=16)  # head_dim = 64 != 128

    class _DummyLMDecoderLayer(torch.nn.Module):
        def __init__(self, spike: float) -> None:
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.k_norm = torch.nn.RMSNorm(HEAD_DIM)
            with torch.no_grad():
                self.self_attn.k_norm.weight[0] = spike

    dummy_vlm = torch.nn.Module()
    dummy_vlm.model = torch.nn.Module()
    dummy_vlm.model.visual = torch.nn.ModuleList([_DummyViTBlock(), _DummyViTBlock()])
    dummy_vlm.model.language_model = torch.nn.Module()
    dummy_vlm.model.language_model.layers = torch.nn.ModuleList([_DummyLMDecoderLayer(11.0), _DummyLMDecoderLayer(23.0)])

    extracted = extract_model_k_norm_weights(dummy_vlm)
    assert len(extracted) == 2
    assert float(extracted[0][0].item()) == 11.0
    assert float(extracted[1][0].item()) == 23.0


@requires_sm89
def test_phase4_tile_q_chunk_prefill_focal_skip_and_vllm_vit_isolation() -> None:
    """Verify Python Tile-Q chunk_prefill_layer, VPT_FOCAL_SKIP_BIT + Two-Term LSE, and vLLM ViT isolation."""
    torch.manual_seed(404)
    num_q_heads = 16
    num_kv_heads = 8
    ctx_len = 256
    q_len = 65  # Spans 3 Tile-Q tiles (32 + 32 + 1)
    total_len = ctx_len + q_len
    scale = 1.0 / math.sqrt(HEAD_DIM)

    k_norm_w = torch.ones(HEAD_DIM) * 1.5
    k_norm_w[3] = 20.0
    cache = AllotropeMixedPrecisionKVCache(
        num_layers=1,
        num_kv_heads=num_kv_heads,
        num_q_heads=num_q_heads,
        policy="dovetail_sm89",
        max_seq_len=512,
        k_norm_weights=[k_norm_w],
        shuffle_pages=True,
    )

    # Structured multi-cluster keys + Qwen3-style 20x channel-3 outlier + planted focal needle on page 5 (tokens 80..83)
    t_grid = torch.arange(total_len, device="cuda", dtype=torch.float32).unsqueeze(1)
    d_grid = torch.arange(HEAD_DIM, device="cuda", dtype=torch.float32).unsqueeze(0)
    base_signal = 0.6 * torch.cos(0.3 * (t_grid // 8) + 0.11 * d_grid).unsqueeze(1)
    k = ((0.55 * torch.randn((total_len, num_kv_heads, HEAD_DIM), dtype=torch.float32, device="cuda") + base_signal) * k_norm_w.cuda()).bfloat16()
    v = (0.55 * torch.randn((total_len, num_kv_heads, HEAD_DIM), dtype=torch.float32, device="cuda") + base_signal).bfloat16()
    q_grid = torch.arange(q_len, device="cuda", dtype=torch.float32).unsqueeze(1)
    q = (0.55 * torch.randn((q_len, num_q_heads, HEAD_DIM), dtype=torch.float32, device="cuda") + 0.6 * torch.cos(0.3 * (q_grid % 32) + 0.11 * d_grid).unsqueeze(1)).bfloat16()
    k[80:84] = (q[0, ::2].unsqueeze(0).float() * 2.5 * k_norm_w.cuda()).to(torch.bfloat16)

    cache.append_layer_kv(0, k, v)
    page_scores = torch.full((1, cache.layers[0].max_pages_per_seq), -float("inf"), dtype=torch.float32, device="cuda")
    out_tileq, lse_tileq = cache.chunk_prefill_layer(
        0, q, causal=True, return_lse=True, page_max_scores=page_scores
    )
    assert torch.isfinite(out_tileq).all()
    assert torch.isfinite(lse_tileq).all()
    assert int(page_scores[0, : (total_len + 15) // 16].argmax().item()) == 5

    # Last causal token (qi = q_len - 1) sees all `total_len` KV tokens and matches `decode_layer` (>0.9995,
    # differing only in cooperative page-level V*vms E4M3 pre-scaling vs decode_layer's per-group P*vms E4M3 rounding)
    out_dec_last = cache.decode_layer(0, q[-1:].contiguous())
    cos_vs_decode = F.cosine_similarity(out_tileq[-1:].float().flatten(), out_dec_last.float().flatten(), dim=0).item()
    assert cos_vs_decode > 0.9995, f"Expected Tile-Q last token to match decode_layer (>0.9995), got {cos_vs_decode}"

    # Exact causal BF16 reference
    ref_list = []
    for qi in range(q_len):
        clen = ctx_len + qi + 1
        rq = F.scaled_dot_product_attention(
            q[qi : qi + 1].permute(1, 0, 2).unsqueeze(0),
            k[:clen].permute(1, 0, 2).unsqueeze(0),
            v[:clen].permute(1, 0, 2).unsqueeze(0),
            scale=scale,
            enable_gqa=True,
        ).squeeze(0).permute(1, 0, 2)
        ref_list.append(rq)
    ref_out = torch.cat(ref_list, dim=0)
    cos_pure = F.cosine_similarity(out_tileq.float().flatten(), ref_out.float().flatten(), dim=0).item()
    assert cos_pure > 0.992, f"Expected Tile-Q cosine > 0.992, got {cos_pure}"

    # Promote focal page 5 via VPT_FOCAL_SKIP_BIT and merge via Two-Term LSE
    cache.layers[0].set_focal_skip_pages([5], batch_idx=0)
    assert (cache.layers[0].vpt_tables[0][5] & VPT_FOCAL_SKIP_BIT) != 0
    out_bg, lse_bg = cache.chunk_prefill_layer(0, q, causal=True, return_lse=True)

    # Exact BF16 attention on promoted page 5 (tokens 80..95, all < ctx_len=256 so unmasked for continuation chunk)
    qf = q.float().permute(1, 0, 2)  # [Hq, Q, D]
    kf = k[80:96].float().permute(1, 0, 2).repeat_interleave(2, dim=0)  # [Hq, 16, D]
    vf = v[80:96].float().permute(1, 0, 2).repeat_interleave(2, dim=0)
    scores_fc = torch.matmul(qf, kf.transpose(-1, -2)) * scale  # [Hq, Q, 16]
    lse_fc = torch.logsumexp(scores_fc, dim=-1).transpose(0, 1)  # [Q, Hq]
    probs_fc = torch.softmax(scores_fc, dim=-1)
    out_fc = torch.matmul(probs_fc, vf).permute(1, 0, 2)  # [Q, Hq, D]

    m = torch.maximum(lse_bg, lse_fc).unsqueeze(-1)
    w_bg = torch.exp(lse_bg.unsqueeze(-1) - m)
    w_fc = torch.exp(lse_fc.unsqueeze(-1) - m)
    merged = ((out_bg.float() * w_bg + out_fc * w_fc) / (w_bg + w_fc)).to(torch.bfloat16)
    cos_merged = F.cosine_similarity(merged.float().flatten(), ref_out.float().flatten(), dim=0).item()
    assert cos_merged > cos_pure and cos_merged > 0.995

    cache.clear_all_focal_skip_pages(batch_idx=0)
    assert (cache.layers[0].vpt_tables[0][5] & VPT_FOCAL_SKIP_BIT) == 0

    if _has_vllm():
        import os
        import vllm.attention.selector as vllm_selector
        import vllm.model_executor.models.vision as vllm_vision
        from vllm.attention.backends.abstract import AttentionType
        from vllm.attention.backends.registry import AttentionBackendEnum

        prev_env = os.environ.get("VLLM_ATTENTION_BACKEND")
        os.environ["VLLM_ATTENTION_BACKEND"] = "CUSTOM"
        backend_cls = install_vllm_allotrope_backend(policy="dovetail_sm89", force_inprocess_v1=False)
        try:
            # 128D decoder layers get AllotropeSM89AttentionBackend (CUSTOM)
            dec_b = vllm_selector.get_attn_backend(128, torch.bfloat16, "auto", 16, attn_type=AttentionType.DECODER)
            assert dec_b is backend_cls
            # 64D / 72D non-128D ViT encoder layers cleanly bypass CUSTOM without ValueError or RuntimeError!
            vit_b = vllm_selector.get_attn_backend(64, torch.bfloat16, None, 16, attn_type=AttentionType.ENCODER_ONLY)
            assert vit_b is not backend_cls
            vit_enum = vllm_vision.get_vit_attn_backend(head_size=72, dtype=torch.bfloat16)
            assert vit_enum != AttentionBackendEnum.CUSTOM
        finally:
            uninstall_vllm_allotrope_backend()
            if prev_env is None:
                os.environ.pop("VLLM_ATTENTION_BACKEND", None)
            else:
                os.environ["VLLM_ATTENTION_BACKEND"] = prev_env
