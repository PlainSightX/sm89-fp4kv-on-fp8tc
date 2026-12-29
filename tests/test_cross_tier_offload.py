"""Tests for Phase 2 Cross-Tier Compressed Page Swap Pool, Dynamic Watermark & Speculative Rollback."""

from __future__ import annotations

import pytest
import torch

from sm89_fp4kv import (
    HEAD_DIM,
    AdaptiveGammaController,
    AllotropeMixedPrecisionKVCache,
    AsyncCompressedPageSwapPool,
    DoubleBufferedHostKVVerifier,
    assert_allotrope_page_conservation,
    check_dynamic_pinned_watermark,
    get_mem_available_bytes,
    rollback_allotrope_cache,
)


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM89 GPU required")
def test_async_compressed_page_swap_pool_bitwise_exact_under_compute_race() -> None:
    torch.manual_seed(2026)
    dev = torch.device("cuda:0")
    num_layers, num_q, num_kv = 4, 16, 8
    seq_len = 160  # 10 pages -> exercises FP8 sink (1 page) + FP4 demoted body (6 pages) + FP8 recent (3 pages)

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

    # Queue heavy compute on default stream immediately before swap_out_async to exercise d2h_stream fence!
    a = torch.randn((1024, 1024), dtype=torch.bfloat16, device=dev)
    for l_idx in range(num_layers):
        _ = torch.matmul(a, a)
        k = torch.randn((seq_len, num_kv, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        v = torch.randn((seq_len, num_kv, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        src_cache.append_layer_kv(l_idx, k, v, batch_idx=0)
        src_cache.layers[l_idx].sync_metadata_to_gpu()

    pool = AsyncCompressedPageSwapPool(device=dev, safety_reserve_gib=4.0)
    rec = pool.swap_out_async("req_prefix_160", src_cache, batch_idx=0)
    # Exact analytical payload: 4 layers * (4 FP8 pages * 33,792 B + 6 FP4 pages * 18,496 B) = 984,576 B (vs 2,621,440 B BF16)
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM89 GPU required")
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

    # Simulate 5 speculative draft/rollback cycles crossing page boundaries (96 -> 111 -> rollback 96)
    for _ in range(5):
        kd = torch.randn((15, 8, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        vd = torch.randn((15, 8, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        for l_idx in range(2):
            cache.append_layer_kv(l_idx, kd, vd, batch_idx=0)
        assert cache.seq_len(0) == 111
        rollback_allotrope_cache(cache, 96, batch_idx=0)
        assert cache.seq_len(0) == 96
        assert_allotrope_page_conservation(cache)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SM89 GPU required")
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
