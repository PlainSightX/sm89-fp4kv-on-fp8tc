"""Unit and GPU contract tests for sm89-fp4kv-on-fp8tc."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from sm89_fp4kv import (
    FP4_WIRE_BYTES_PER_PAGE_HEAD,
    FP8_WIRE_BYTES_PER_PAGE_HEAD,
    HEAD_DIM,
    PAGE_SIZE,
    AllotropeMixedPrecisionKVCache,
    KVPolicyConfig,
    PagedMixedPrecisionKVLayer,
    compute_rope_commutative_k_smoother,
)
from sm89_fp4kv.ctypes_lib import ensure_shared_lib

REPO_ROOT = Path(__file__).resolve().parent.parent
requires_sm89 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
    reason="Requires NVIDIA Ada SM89+ GPU with native FP8 Tensor Cores",
)


def test_rope_commutative_smoother_commutes_with_planar_rotation() -> None:
    torch.manual_seed(0)
    k_norm_w = torch.ones(HEAD_DIM) * 1.8
    k_norm_w[5] = 68.0
    k_norm_w[39] = 24.0

    q_smooth, k_smooth_inv = compute_rope_commutative_k_smoother(k_norm_w, alpha=0.5)
    assert q_smooth.shape == (HEAD_DIM,)
    assert torch.allclose(q_smooth * k_smooth_inv, torch.ones(HEAD_DIM), atol=1e-6)
    # Pair symmetry: s[d] == s[d + 64] guarantees exact RoPE commutativity
    assert torch.equal(q_smooth[:64], q_smooth[64:])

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
    dot_smoothed = torch.dot(q_post * q_smooth, k_post * k_smooth_inv)
    assert torch.allclose(dot_orig, dot_smoothed, rtol=1e-5, atol=1e-4)
    # Pre-RoPE smoothing equals post-RoPE smoothing
    assert torch.allclose(apply_rope(k_pre * k_smooth_inv), k_post * k_smooth_inv, rtol=1e-5, atol=1e-5)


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

    # Inject Qwen3 Layer-0 style 34x k_norm channel gain + local recent-token spike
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

    # Prefill 64 tokens (4 pages: 1 sink FP8 + 3 recent FP8 -> 0 FP4 pages initially)
    layer.append_kv(
        torch.randn((64, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda"),
        torch.randn((64, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device="cuda"),
    )
    assert layer.tier_page_counts(0) == (0, 4)

    # Stream 50 single-token decode appends -> total 114 tokens = 8 pages:
    # Page 0 stays FP8 sink, Pages 5..7 (last 3 pages) stay FP8 recent, Pages 1..4 MUST be auto-demoted to FP4!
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


    # Also verify multi-chunk large prefill bursts recycle the bounded FP8 recent pool without exhaustion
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
def test_pd_wire_pack_and_disjoint_unpack_is_bitwise_exact() -> None:
    torch.manual_seed(2026)
    num_q_heads = 16
    num_kv_heads = 8
    seq_len = 165  # 11 pages (1 sink FP8 + 7 body FP4 + 3 recent FP8)

    prod = AllotropeMixedPrecisionKVCache(2, num_kv_heads, num_q_heads, "dovetail_sm89", 256, shuffle_pages=True)
    cons = AllotropeMixedPrecisionKVCache(2, num_kv_heads, num_q_heads, "dovetail_sm89", 256, shuffle_pages=True)
    # Pop one dummy page on consumer so physical page IDs are guaranteed disjoint from producer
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
