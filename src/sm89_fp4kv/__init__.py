"""Ada SM89 FP4-on-FP8-Tensor-Core mixed-precision paged KV cache, CUDA Graph runner, cross-tier offload & vLLM V1 backend."""

from .cache import (
    FP4_WIRE_BYTES_PER_PAGE_HEAD,
    FP8_WIRE_BYTES_PER_PAGE_HEAD,
    HEAD_DIM,
    PAGE_SIZE,
    VPT_PHYS_MASK,
    VPT_TIER_FP8_BIT,
    AllotropeDecodeGraphRunner,
    AllotropeMixedPrecisionKVCache,
    KVPolicyConfig,
    PagedMixedPrecisionKVLayer,
    compute_rope_commutative_k_smoother,
)
from .cross_tier import (
    AdaptiveGammaController,
    AsyncCompressedPageSwapPool,
    CompressedPrefixRecord,
    DoubleBufferedHostKVVerifier,
    assert_allotrope_page_conservation,
    check_dynamic_pinned_watermark,
    get_mem_available_bytes,
    rollback_allotrope_cache,
    run_cross_tier_lossless_decode,
)
from .vllm_backend import (
    install_vllm_allotrope_backend,
    register_vllm_plugin,
    uninstall_vllm_allotrope_backend,
)

__all__ = [
    "AdaptiveGammaController",
    "AllotropeDecodeGraphRunner",
    "AllotropeMixedPrecisionKVCache",
    "AsyncCompressedPageSwapPool",
    "CompressedPrefixRecord",
    "DoubleBufferedHostKVVerifier",
    "FP4_WIRE_BYTES_PER_PAGE_HEAD",
    "FP8_WIRE_BYTES_PER_PAGE_HEAD",
    "HEAD_DIM",
    "KVPolicyConfig",
    "PAGE_SIZE",
    "PagedMixedPrecisionKVLayer",
    "VPT_PHYS_MASK",
    "VPT_TIER_FP8_BIT",
    "assert_allotrope_page_conservation",
    "check_dynamic_pinned_watermark",
    "compute_rope_commutative_k_smoother",
    "get_mem_available_bytes",
    "install_vllm_allotrope_backend",
    "register_vllm_plugin",
    "rollback_allotrope_cache",
    "run_cross_tier_lossless_decode",
    "uninstall_vllm_allotrope_backend",
]
