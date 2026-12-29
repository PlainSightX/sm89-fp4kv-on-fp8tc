"""Ada SM89 FP4-on-FP8-Tensor-Core mixed-precision paged KV cache, CUDA Graph runner & vLLM V1 backend."""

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
from .vllm_backend import (
    install_vllm_allotrope_backend,
    register_vllm_plugin,
    uninstall_vllm_allotrope_backend,
)

__all__ = [
    "AllotropeDecodeGraphRunner",
    "AllotropeMixedPrecisionKVCache",
    "FP4_WIRE_BYTES_PER_PAGE_HEAD",
    "FP8_WIRE_BYTES_PER_PAGE_HEAD",
    "HEAD_DIM",
    "KVPolicyConfig",
    "PAGE_SIZE",
    "PagedMixedPrecisionKVLayer",
    "VPT_PHYS_MASK",
    "VPT_TIER_FP8_BIT",
    "compute_rope_commutative_k_smoother",
    "install_vllm_allotrope_backend",
    "register_vllm_plugin",
    "uninstall_vllm_allotrope_backend",
]
