"""Pluggable vLLM V1 (0.11+) Allotrope-SM89 FP4-on-FP8-Tensor-Core AttentionBackend.

Integrates directly with vLLM V1's AttentionBackendEnum.CUSTOM, unified_attention custom ops,
piecewise & full-decode CUDA Graphs, chunked prefill, CpuGpuOffloadingHandler / ops.swap_blocks,
and KVCacheSpec block capacity planning:
- Shrinks physical KV page footprint from 65,536 B/block (BF16, 16 tok x 8 KV x 128D) to
  18,560 B/block (2,320 B/page-head = 145 x 16B Block-Local AoSoA = 3.53x higher KV token capacity
  in vLLM's block allocator, with 16B alignment at all TP sizes and zero-pack per-block DMA swap).
- Embeds a monotonic 4B epoch cookie per (block_id, kv_head) so vLLM `ops.swap_blocks` /
  `CpuGpuOffloadingHandler` swaps never suffer stale GPU FP8 ring ABA aliasing.
- Auto-discovers sibling QK-Norm weights (e.g. Qwen3 `self_attn.k_norm.weight`) at model load
  time to configure zero-calibration RoPE-commutative channel smoothers (alpha = 0.85).
- Maintains a bounded per-layer GPU FP8 Sink + Recent-48 ring cache (allocated before vLLM's
  memory profiling pass so VRAM budgeting is 100% exact) alongside write-through FP4 body slabs.
"""

from __future__ import annotations

import ctypes
import gc
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from .cache import (
    FP4_MSCALE_BYTES,
    FP4_PACKED_BYTES,
    FP4_VLLM_BLOCK_HEAD_BYTES,
    FP4_WIRE_BYTES_PER_PAGE_HEAD,
    FP8_DATA_BYTES,
    HEAD_DIM,
    KVPolicyConfig,
    PAGE_SIZE,
    TILE_Q_COLS,
    PolicyName,
    compute_rope_commutative_k_smoother,
)
from .ctypes_lib import get_lib

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_ACTIVE_POLICY: KVPolicyConfig = KVPolicyConfig.from_name("dovetail_sm89")
_NUM_FP8_RINGS: int = 32  # 32 concurrent request rings * 4 pages (1 Sink + 3 Recent) = 128 FP8 pages/layer (~4.1 MiB/layer)
_ORIG_GET_KV_CACHE_SPEC: Any = None
_ORIG_SELECTOR_GET_ATTN_BACKEND: Any = None
_ORIG_LAYER_GET_ATTN_BACKEND: Any = None
_ORIG_GET_VIT_ATTN_BACKEND: Any = None
_INSTALLED: bool = False


class _SharedSplitKWorkspace:
    """Per-device reusable Split-K workspace shared across all decoder layers on a stream."""

    _buffers: ClassVar[dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]]] = {}

    @classmethod
    def ensure(
        cls,
        device: torch.device,
        min_tokens: int,
        num_q_heads: int,
        max_splits: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        key = (dev_idx, num_q_heads)
        cur = cls._buffers.get(key)
        if cur is not None and cur[0].shape[0] >= min_tokens and cur[0].shape[2] >= max_splits:
            return cur
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Split-K workspace capacity ({0 if cur is None else cur[0].shape[0]}) exceeded during CUDA Graph capture ({min_tokens})"
            )
        alloc_toks = max(512, min_tokens)
        alloc_splits = max(32, max_splits)
        ws_o = torch.empty((alloc_toks, num_q_heads, alloc_splits, HEAD_DIM), dtype=torch.float32, device=device)
        ws_ml = torch.empty((alloc_toks, num_q_heads, alloc_splits, 2), dtype=torch.float32, device=device)
        cls._buffers[key] = (ws_o, ws_ml)
        return ws_o, ws_ml


def _slice_fp4_soa_views(
    kv_cache: torch.Tensor,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy partition of vLLM's [num_blocks, num_kv_heads * 2312] uint8 KV tensor into SoA slabs."""
    raw = kv_cache.view(torch.uint8).view(-1)
    num_blocks = kv_cache.shape[0]
    ph = num_blocks * num_kv_heads

    b_data = ph * FP4_PACKED_BYTES   # ph * 1024 (16-byte aligned)
    b_ms = ph * FP4_MSCALE_BYTES     # ph * 128  (16-byte aligned)
    b_ps = ph * 4                    # ph * 4    (4-byte float aligned)

    off0 = 0
    off1 = off0 + b_data
    off2 = off1 + b_data
    off3 = off2 + b_ms
    off4 = off3 + b_ms
    off5 = off4 + b_ps
    off6 = off5 + b_ps

    k_fp4_data = raw[off0:off1]
    v_fp4_data = raw[off1:off2]
    k_fp4_mscale = raw[off2:off3]
    v_fp4_mscale = raw[off3:off4]
    k_fp4_pscale = raw[off4:off5].view(torch.float32)
    v_fp4_pscale = raw[off5:off6].view(torch.float32)
    return k_fp4_data, k_fp4_mscale, k_fp4_pscale, v_fp4_data, v_fp4_mscale, v_fp4_pscale


def vllm_swap_blocks_fenced(
    src_kv_cache: torch.Tensor,
    dst_kv_cache: torch.Tensor,
    src_to_dst: torch.Tensor | list[tuple[int, int]] | dict[int, int],
    copy_stream: torch.cuda.Stream | None = None,
) -> torch.cuda.Event:
    """Race-free per-block swap helper compatible with vLLM V1 `ops.swap_blocks` on 2,320 B AoSoA slabs.

    Explicitly fences `copy_stream` on the active compute stream before D2H/H2D DMA and records an
    event so callers (or `CpuGpuOffloadingHandler` wrappers) never read incomplete compute writes.
    """
    dev = src_kv_cache.device if src_kv_cache.is_cuda else dst_kv_cache.device
    comp_stream = torch.cuda.current_stream(dev)
    active_stream = copy_stream if copy_stream is not None else comp_stream

    if isinstance(src_to_dst, dict):
        pairs = list(src_to_dst.items())
        mapping_cpu = torch.tensor(pairs, dtype=torch.int64, device="cpu")
    elif isinstance(src_to_dst, list):
        mapping_cpu = torch.tensor(src_to_dst, dtype=torch.int64, device="cpu")
    else:
        mapping_cpu = src_to_dst.detach().to(device="cpu", dtype=torch.int64).contiguous()

    done_ev = torch.cuda.Event()
    if mapping_cpu.numel() == 0:
        done_ev.record(comp_stream)
        return done_ev

    try:
        from vllm import _custom_ops as vllm_ops
        has_swap_op = hasattr(vllm_ops, "swap_blocks")
    except Exception:
        vllm_ops = None
        has_swap_op = False

    with torch.cuda.stream(active_stream):
        if active_stream != comp_stream:
            active_stream.wait_stream(comp_stream)
        if has_swap_op and vllm_ops is not None:
            vllm_ops.swap_blocks(src_kv_cache, dst_kv_cache, mapping_cpu)
        else:
            for s_idx, d_idx in mapping_cpu.tolist():
                dst_kv_cache[d_idx].copy_(src_kv_cache[s_idx], non_blocking=True)
        if src_kv_cache.is_cuda and active_stream != comp_stream:
            src_kv_cache.record_stream(active_stream)
        if dst_kv_cache.is_cuda and active_stream != comp_stream:
            dst_kv_cache.record_stream(active_stream)
        done_ev.record(active_stream)
    return done_ev


def _build_vllm_classes() -> tuple[type, type, type, type]:
    """Lazily import vLLM V1 base classes so importing sm89_fp4kv does not require vLLM."""
    from vllm.attention.backends.abstract import (
        AttentionBackend,
        AttentionImpl,
        AttentionType,
    )
    from vllm.config.cache import CacheDType
    from vllm.v1.attention.backends.utils import (
        AttentionCGSupport,
        AttentionMetadataBuilder,
        CommonAttentionMetadata,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec, FullAttentionSpec

    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func
    except Exception:
        flash_attn_varlen_func = None

    @dataclass(frozen=True)
    class AllotropeFP4AttentionSpec(FullAttentionSpec):
        """FullAttentionSpec reporting exact 2,320 B/page-head (145 x 16B) Block-Local AoSoA byte size."""

        @property
        def page_size_bytes(self) -> int:
            if _ACTIVE_POLICY.all_fp8:
                return self.num_kv_heads * (2 * (FP8_DATA_BYTES + 64))
            return self.num_kv_heads * FP4_VLLM_BLOCK_HEAD_BYTES

    @dataclass
    class AllotropeSM89Metadata:
        num_actual_tokens: int
        num_reqs: int
        max_query_len: int
        max_seq_len: int
        query_start_loc: torch.Tensor
        seq_lens: torch.Tensor
        block_table: torch.Tensor
        slot_mapping: torch.Tensor
        paged_num_tokens: int
        paged_num_reqs: int
        paged_max_q: int
        is_paged_pure_decode: bool
        fresh_tok_start: int
        fresh_cu_seqlens: torch.Tensor | None
        fresh_max_q: int
        num_splits: int

    class AllotropeSM89MetadataBuilder(AttentionMetadataBuilder[AllotropeSM89Metadata]):
        _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

        def __init__(
            self,
            kv_cache_spec: AttentionSpec,
            layer_names: list[str],
            vllm_config: "VllmConfig",
            device: torch.device,
        ) -> None:
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)
            self.block_size = kv_cache_spec.block_size
            model_config = vllm_config.model_config
            self.num_heads_q = model_config.get_num_attention_heads(vllm_config.parallel_config)
            self.num_heads_kv = model_config.get_num_kv_heads(vllm_config.parallel_config)
            self.headdim = model_config.get_head_size()
            self.num_sms = (
                torch.cuda.get_device_properties(device).multi_processor_count
                if device.type == "cuda"
                else 58
            )
            max_seqs = max(64, vllm_config.scheduler_config.max_num_seqs)
            max_batched = max(max_seqs, getattr(vllm_config.scheduler_config, "max_num_batched_tokens", 2048))
            # Pre-allocate shared Split-K workspace prior to CUDA Graph capture
            _SharedSplitKWorkspace.ensure(device, max(max_seqs, min(max_batched, 2048)), self.num_heads_q, max_splits=32)

        def _choose_splits(self, num_q_toks: int, max_seq_len: int, for_cg: bool) -> int:
            ctas_per_split = max(1, num_q_toks * self.num_heads_kv)
            one_wave = max(1, (2 * self.num_sms) // ctas_per_split)
            if for_cg:
                return min(32, one_wave)
            max_pages = max(1, (max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE)
            two_wave = max(1, (4 * self.num_sms) // ctas_per_split)
            target = two_wave if max_pages >= 3072 else one_wave
            return max(1, min(32, max_pages, target))

        def _choose_tile_q_splits(self, active_q_tiles: int, max_seq_len: int) -> int:
            ctas_per_split = max(1, active_q_tiles * self.num_heads_kv)
            ctas_per_wave = 2 * self.num_sms
            max_pages = max(1, (max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE)
            if ctas_per_split >= ctas_per_wave:
                if ctas_per_split >= 4 * ctas_per_wave or max_pages < 512:
                    return 1
                split_cap = 8 if max_pages >= 4096 else 4
                max_cand = min(split_cap, 32, max(1, max_pages // 128))
                best_s = 1
                best_cost = math.ceil(ctas_per_split / ctas_per_wave)
                for s in range(2, max_cand + 1):
                    cost = math.ceil((ctas_per_split * s) / ctas_per_wave) / float(s) + 0.015 * (s - 1)
                    if cost < best_cost:
                        best_cost = cost
                        best_s = s
                return best_s
            one_wave = max(1, ctas_per_wave // ctas_per_split)
            two_wave = max(1, (2 * ctas_per_wave) // ctas_per_split)
            target = two_wave if max_pages >= 3072 else one_wave
            return max(1, min(32, max_pages, target))

        def build_for_cudagraph_capture(
            self, common_attn_metadata: CommonAttentionMetadata
        ) -> AllotropeSM89Metadata:
            meta = self._build_impl(common_attn_metadata, for_cg=True)
            meta.seq_lens.fill_(1)
            return meta

        def build(
            self,
            common_prefix_len: int,
            common_attn_metadata: CommonAttentionMetadata,
            fast_build: bool = False,
        ) -> AllotropeSM89Metadata:
            return self._build_impl(common_attn_metadata, for_cg=False)

        def _build_impl(
            self,
            cam: CommonAttentionMetadata,
            for_cg: bool,
        ) -> AllotropeSM89Metadata:
            num_actual = cam.num_actual_tokens
            num_reqs = cam.num_reqs
            max_q = cam.max_query_len
            max_s = cam.max_seq_len
            is_pure_decode = (max_q == 1) and (num_actual == num_reqs)
            gqa_ratio = max(1, self.num_heads_q // self.num_heads_kv)
            q_per_cta = max(1, TILE_Q_COLS // gqa_ratio)

            if for_cg or is_pure_decode or flash_attn_varlen_func is None or num_reqs <= 0:
                paged_max_q = 1 if (for_cg or is_pure_decode) else max_q
                if not for_cg and paged_max_q >= 4 and num_reqs > 0:
                    est_tiles = max(num_reqs, (num_actual + q_per_cta - 1) // q_per_cta)
                    num_splits = self._choose_tile_q_splits(est_tiles, max_s)
                else:
                    num_splits = self._choose_splits(num_actual, max_s, for_cg=for_cg)
                return AllotropeSM89Metadata(
                    num_actual_tokens=num_actual,
                    num_reqs=num_reqs,
                    max_query_len=max_q,
                    max_seq_len=max_s,
                    query_start_loc=cam.query_start_loc,
                    seq_lens=cam.seq_lens,
                    block_table=cam.block_table_tensor,
                    slot_mapping=cam.slot_mapping,
                    paged_num_tokens=num_actual,
                    paged_num_reqs=num_reqs,
                    paged_max_q=paged_max_q,
                    is_paged_pure_decode=is_pure_decode,
                    fresh_tok_start=num_actual,
                    fresh_cu_seqlens=None,
                    fresh_max_q=0,
                    num_splits=num_splits,
                )

            # Partition mixed continuous-batching steps into [0..k) cached/decode requests
            # and [k..num_reqs) uncached fresh-prefill tail requests
            nc_cpu = cam.num_computed_tokens_cpu[:num_reqs]
            qsl_cpu = cam.query_start_loc_cpu[: num_reqs + 1]
            k = num_reqs
            while k > 0 and int(nc_cpu[k - 1].item()) == 0:
                k -= 1

            paged_num_reqs = k
            paged_num_tokens = int(qsl_cpu[k].item())
            is_paged_pure_decode = (paged_num_tokens == paged_num_reqs)
            if paged_num_reqs > 0:
                q_lens_paged = qsl_cpu[1 : paged_num_reqs + 1] - qsl_cpu[0:paged_num_reqs]
                paged_max_q = int(q_lens_paged.max().item())
                paged_max_s = int(cam.seq_lens_cpu[:paged_num_reqs].max().item())
                if paged_max_q >= 4:
                    active_tiles = int(((q_lens_paged + q_per_cta - 1) // q_per_cta).sum().item())
                    num_splits = self._choose_tile_q_splits(active_tiles, paged_max_s)
                else:
                    num_splits = self._choose_splits(paged_num_tokens, paged_max_s, for_cg=False)
            else:
                paged_max_q = 0
                num_splits = 1

            if k < num_reqs:
                fresh_tok_start = paged_num_tokens
                q_lens_fresh = qsl_cpu[k + 1 : num_reqs + 1] - qsl_cpu[k:num_reqs]
                fresh_max_q = int(q_lens_fresh.max().item())
                if k == 0:
                    fresh_cu_seqlens = cam.query_start_loc[: num_reqs + 1]
                else:
                    fresh_cu_seqlens = (qsl_cpu[k : num_reqs + 1] - fresh_tok_start).to(
                        device=cam.query_start_loc.device, dtype=torch.int32
                    )
            else:
                fresh_tok_start = num_actual
                fresh_cu_seqlens = None
                fresh_max_q = 0

            return AllotropeSM89Metadata(
                num_actual_tokens=num_actual,
                num_reqs=num_reqs,
                max_query_len=max_q,
                max_seq_len=max_s,
                query_start_loc=cam.query_start_loc,
                seq_lens=cam.seq_lens,
                block_table=cam.block_table_tensor,
                slot_mapping=cam.slot_mapping,
                paged_num_tokens=paged_num_tokens,
                paged_num_reqs=paged_num_reqs,
                paged_max_q=paged_max_q,
                is_paged_pure_decode=is_paged_pure_decode,
                fresh_tok_start=fresh_tok_start,
                fresh_cu_seqlens=fresh_cu_seqlens,
                fresh_max_q=fresh_max_q,
                num_splits=num_splits,
            )

    class AllotropeSM89AttentionBackend(AttentionBackend):
        accept_output_buffer: bool = True
        supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
        supported_kernel_block_sizes: ClassVar[list[int]] = [PAGE_SIZE]
        supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "fp8", "fp8_e4m3"]

        @staticmethod
        def get_name() -> str:
            # Must match AttentionBackendEnum.CUSTOM for Attention.__init__ lookup
            return "CUSTOM"

        @staticmethod
        def get_impl_cls() -> type["AllotropeSM89AttentionImpl"]:
            return AllotropeSM89AttentionImpl

        @staticmethod
        def get_kv_cache_shape(
            num_blocks: int,
            block_size: int,
            num_kv_heads: int,
            head_size: int,
            cache_dtype_str: str = "auto",
        ) -> tuple[int, ...]:
            if block_size != PAGE_SIZE:
                raise ValueError(f"Allotrope-SM89 requires block_size={PAGE_SIZE}, got {block_size}")
            # Note: vLLM 0.11.2 CpuGpuOffloadingHandler probes get_kv_cache_shape(..., head_size=256)
            # to inspect tensor rank/layout; strict head_size == 128 validation lives in
            # supports_head_size() and AllotropeSM89AttentionImpl.__init__().
            scale_hd = max(1, head_size // HEAD_DIM) if (head_size % HEAD_DIM == 0) else 1
            if head_size != HEAD_DIM and head_size != 256:
                raise ValueError(f"Allotrope-SM89 requires head_size={HEAD_DIM}, got {head_size}")
            # Keep row_bytes proportional only for actual HEAD_DIM=128; for the 256 shape-rank probe
            # return (num_blocks, row_bytes) so CpuGpuOffloadingHandler detects unified block-major rank 2.
            _ = scale_hd
            row_bytes = (
                num_kv_heads * (2 * (FP8_DATA_BYTES + 64))
                if _ACTIVE_POLICY.all_fp8
                else num_kv_heads * FP4_VLLM_BLOCK_HEAD_BYTES
            )
            return (num_blocks, row_bytes)

        @staticmethod
        def use_cascade_attention(*args: Any, **kwargs: Any) -> bool:
            return False

        @staticmethod
        def get_builder_cls() -> type[AllotropeSM89MetadataBuilder]:
            return AllotropeSM89MetadataBuilder

        @classmethod
        def supports_head_size(cls, head_size: int) -> bool:
            return head_size == HEAD_DIM

        @classmethod
        def supports_compute_capability(cls, capability: Any) -> bool:
            major = getattr(capability, "major", capability[0] if isinstance(capability, tuple) else 0)
            minor = getattr(capability, "minor", capability[1] if isinstance(capability, tuple) else 0)
            return (major, minor) >= (8, 9)

    class AllotropeSM89AttentionImpl(AttentionImpl):
        def __init__(
            self,
            num_heads: int,
            head_size: int,
            scale: float,
            num_kv_heads: int,
            alibi_slopes: list[float] | None,
            sliding_window: int | None,
            kv_cache_dtype: str,
            logits_soft_cap: float | None = None,
            attn_type: str = AttentionType.DECODER,
            kv_sharing_target_layer_name: str | None = None,
            **kwargs: Any,
        ) -> None:
            if head_size != HEAD_DIM:
                raise ValueError(f"Allotrope-SM89 requires head_size={HEAD_DIM}, got {head_size}")
            if alibi_slopes is not None or sliding_window is not None or logits_soft_cap is not None:
                raise NotImplementedError("ALiBi, sliding_window, and logits_soft_cap are not supported in Phase 1")
            self.num_heads = num_heads
            self.head_size = head_size
            self.scale = float(scale)
            self.num_kv_heads = num_kv_heads
            self.kv_cache_dtype = kv_cache_dtype
            self.attn_type = attn_type
            self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

            self.policy = _ACTIVE_POLICY
            self.num_fp8_rings = (
                _NUM_FP8_RINGS
                if (not self.policy.all_fp8 and (self.policy.sink_fp8_pages + self.policy.recent_fp8_pages) > 0)
                else 0
            )
            self.q_smooth: torch.Tensor | None = None
            self.k_smooth_inv: torch.Tensor | None = None

            # Auxiliary GPU FP8 Sink + Recent-48 ring buffers (allocated in process_weights_after_loading
            # BEFORE vLLM's memory profiling run so available_memory accounts for them accurately)
            self.k_fp8_data: torch.Tensor | None = None
            self.k_fp8_scale: torch.Tensor | None = None
            self.v_fp8_data: torch.Tensor | None = None
            self.v_fp8_scale: torch.Tensor | None = None
            self.fp8_ring_owner: torch.Tensor | None = None
            self.fp8_ring_cookie: torch.Tensor | None = None
            self.ring_epoch_counter: torch.Tensor | None = None

        def supports_quant_query_input(self) -> bool:
            return False

        def _ensure_ring_buffers(self, device: torch.device) -> None:
            if self.num_fp8_rings <= 0 or self.fp8_ring_owner is not None:
                return
            num_fp8_pages = self.num_fp8_rings * 4
            num_ring_ph = num_fp8_pages * self.num_kv_heads
            self.k_fp8_data = torch.zeros((num_fp8_pages, self.num_kv_heads, FP8_DATA_BYTES), dtype=torch.uint8, device=device)
            self.k_fp8_scale = torch.ones((num_fp8_pages, self.num_kv_heads, PAGE_SIZE), dtype=torch.float32, device=device)
            self.v_fp8_data = torch.zeros((num_fp8_pages, self.num_kv_heads, FP8_DATA_BYTES), dtype=torch.uint8, device=device)
            self.v_fp8_scale = torch.ones((num_fp8_pages, self.num_kv_heads, PAGE_SIZE), dtype=torch.float32, device=device)
            self.fp8_ring_owner = torch.full((num_ring_ph,), -1, dtype=torch.int32, device=device)
            self.fp8_ring_cookie = torch.zeros((num_ring_ph,), dtype=torch.int32, device=device)
            self.ring_epoch_counter = torch.zeros((1,), dtype=torch.int32, device=device)

        def _discover_sibling_k_norm(self, layer: torch.nn.Module, device: torch.device) -> None:
            if not self.policy.use_k_smooth or self.q_smooth is not None:
                return
            for ref in gc.get_referrers(layer):
                if not isinstance(ref, dict):
                    continue
                if (ref.get("attn") is layer or ref.get("self_attn") is layer) and "k_norm" in ref:
                    kn_mod = ref["k_norm"]
                    w = getattr(kn_mod, "weight", None)
                    if isinstance(w, torch.Tensor) and w.numel() == HEAD_DIM:
                        qs, ksi = compute_rope_commutative_k_smoother(w, alpha=self.policy.smooth_alpha)
                        self.q_smooth = qs.to(device=device, dtype=torch.float32).contiguous()
                        self.k_smooth_inv = ksi.to(device=device, dtype=torch.float32).contiguous()
                        break

        def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
            dev = torch.device("cuda", torch.cuda.current_device())
            self._ensure_ring_buffers(dev)
            get_lib()  # Ensure shared library is loaded prior to graph capture

        def forward(
            self,
            layer: torch.nn.Module,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            kv_cache: torch.Tensor,
            attn_metadata: AllotropeSM89Metadata | None,
            output: torch.Tensor | None = None,
            output_scale: torch.Tensor | None = None,
            output_block_scale: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if output is None:
                output = torch.empty_like(query)
            if attn_metadata is None or kv_cache.numel() == 0:
                # vLLM V1 memory profiling pass
                self._discover_sibling_k_norm(layer, query.device)
                self._ensure_ring_buffers(query.device)
                return output.zero_()

            if self.policy.use_k_smooth and self.q_smooth is None and not torch.cuda.is_current_stream_capturing():
                self._discover_sibling_k_norm(layer, query.device)
            self._ensure_ring_buffers(query.device)

            kv_aosoa_ptr = ctypes.c_void_p(kv_cache.data_ptr())
            lib = get_lib()
            stream = ctypes.c_void_p(torch.cuda.current_stream(query.device).cuda_stream)

            qs_ptr = ctypes.c_void_p(self.q_smooth.data_ptr()) if self.q_smooth is not None else ctypes.c_void_p(0)
            ksi_ptr = ctypes.c_void_p(self.k_smooth_inv.data_ptr()) if self.k_smooth_inv is not None else ctypes.c_void_p(0)

            k8_d_ptr = ctypes.c_void_p(self.k_fp8_data.data_ptr()) if self.k_fp8_data is not None else ctypes.c_void_p(0)
            k8_s_ptr = ctypes.c_void_p(self.k_fp8_scale.data_ptr()) if self.k_fp8_scale is not None else ctypes.c_void_p(0)
            v8_d_ptr = ctypes.c_void_p(self.v_fp8_data.data_ptr()) if self.v_fp8_data is not None else ctypes.c_void_p(0)
            v8_s_ptr = ctypes.c_void_p(self.v_fp8_scale.data_ptr()) if self.v_fp8_scale is not None else ctypes.c_void_p(0)
            owner_ptr = (
                ctypes.c_void_p(self.fp8_ring_owner.data_ptr())
                if self.fp8_ring_owner is not None
                else ctypes.c_void_p(0)
            )
            cookie_ptr = (
                ctypes.c_void_p(self.fp8_ring_cookie.data_ptr())
                if self.fp8_ring_cookie is not None
                else ctypes.c_void_p(0)
            )
            epoch_ptr = (
                ctypes.c_void_p(self.ring_epoch_counter.data_ptr())
                if self.ring_epoch_counter is not None
                else ctypes.c_void_p(0)
            )

            num_slot_tokens = attn_metadata.slot_mapping.shape[0]
            bt_stride = int(attn_metadata.block_table.stride(0))

            # 1. Fused Ragged Strided Block-Local AoSoA reshape_and_cache (+ epoch-cookie Sink/Recent-48 FP8 ring)
            if self.kv_sharing_target_layer_name is None and key is not None and value is not None:
                rc = lib.sm89_vllm_reshape_and_cache_aosoa_bf16(
                    ctypes.c_void_p(key.data_ptr()),
                    int(key.stride(0)),
                    ctypes.c_void_p(value.data_ptr()),
                    int(value.stride(0)),
                    ksi_ptr,
                    ctypes.c_void_p(attn_metadata.slot_mapping.data_ptr()),
                    ctypes.c_void_p(attn_metadata.query_start_loc.data_ptr()),
                    ctypes.c_void_p(attn_metadata.seq_lens.data_ptr()),
                    ctypes.c_void_p(attn_metadata.block_table.data_ptr()),
                    bt_stride,
                    int(attn_metadata.num_reqs),
                    kv_aosoa_ptr,
                    k8_d_ptr,
                    k8_s_ptr,
                    v8_d_ptr,
                    v8_s_ptr,
                    owner_ptr,
                    cookie_ptr,
                    epoch_ptr,
                    int(num_slot_tokens),
                    int(self.num_kv_heads),
                    int(self.num_fp8_rings),
                    int(self.policy.apply_hadamard_k),
                    int(self.policy.apply_hadamard_v),
                    stream,
                )
                if rc != 0:
                    raise RuntimeError(f"sm89_vllm_reshape_and_cache_aosoa_bf16 failed with CUDA error {rc}")

            num_actual = attn_metadata.num_actual_tokens
            if num_actual <= 0:
                return output

            # 2a. Full-K32 4-Warp SM89 FP8 Tensor-Core Paged Attention on 2,320B Block-Local AoSoA slabs:
            #     - Pure decode / tiny chunks (Q < 4): CUDAGraph-friendly Split-K decode kernel
            #     - Continuation prefill chunks (num_computed_tokens > 0, Q >= 4, e.g. 512-tok streaming video frames):
            #       Phase 4 Tile-Q kernel packing 64 (query_tok, gqa_head) columns/CTA (16x-32x GDDR6 KV read reduction!)
            paged_toks = attn_metadata.paged_num_tokens
            if paged_toks > 0:
                use_tile_q = (not attn_metadata.is_paged_pure_decode) and (attn_metadata.paged_max_q >= 4)
                if use_tile_q and attn_metadata.num_splits == 1:
                    ws_o_ptr = ctypes.c_void_p(0)
                    ws_ml_ptr = ctypes.c_void_p(0)
                else:
                    ws_o, ws_ml = _SharedSplitKWorkspace.ensure(
                        query.device, paged_toks, self.num_heads, max_splits=attn_metadata.num_splits
                    )
                    ws_o_ptr = ctypes.c_void_p(ws_o.data_ptr())
                    ws_ml_ptr = ctypes.c_void_p(ws_ml.data_ptr())

                if use_tile_q:
                    rc = lib.sm89_vllm_paged_chunk_prefill_aosoa_bf16(
                        ctypes.c_void_p(query.data_ptr()),
                        int(query.stride(0)),
                        qs_ptr,
                        ctypes.c_void_p(attn_metadata.block_table.data_ptr()),
                        bt_stride,
                        ctypes.c_void_p(attn_metadata.seq_lens.data_ptr()),
                        ctypes.c_void_p(attn_metadata.query_start_loc.data_ptr()),
                        kv_aosoa_ptr,
                        k8_d_ptr,
                        k8_s_ptr,
                        v8_d_ptr,
                        v8_s_ptr,
                        owner_ptr,
                        cookie_ptr,
                        ws_o_ptr,
                        ws_ml_ptr,
                        ctypes.c_void_p(output.data_ptr()),
                        int(output.stride(0)),
                        int(paged_toks),
                        int(attn_metadata.paged_num_reqs),
                        int(attn_metadata.paged_max_q),
                        int(self.num_heads),
                        int(self.num_kv_heads),
                        int(attn_metadata.num_splits),
                        int(self.num_fp8_rings),
                        float(self.scale),
                        int(self.policy.apply_hadamard_k),
                        int(self.policy.apply_hadamard_v),
                        stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f"sm89_vllm_paged_chunk_prefill_aosoa_bf16 failed with CUDA error {rc}")
                else:
                    qsl_ptr = (
                        ctypes.c_void_p(0)
                        if attn_metadata.is_paged_pure_decode
                        else ctypes.c_void_p(attn_metadata.query_start_loc.data_ptr())
                    )
                    rc = lib.sm89_vllm_paged_attention_aosoa_bf16(
                        ctypes.c_void_p(query.data_ptr()),
                        int(query.stride(0)),
                        qs_ptr,
                        ctypes.c_void_p(attn_metadata.block_table.data_ptr()),
                        bt_stride,
                        ctypes.c_void_p(attn_metadata.seq_lens.data_ptr()),
                        qsl_ptr,
                        kv_aosoa_ptr,
                        k8_d_ptr,
                        k8_s_ptr,
                        v8_d_ptr,
                        v8_s_ptr,
                        owner_ptr,
                        cookie_ptr,
                        ws_o_ptr,
                        ws_ml_ptr,
                        ctypes.c_void_p(output.data_ptr()),
                        int(output.stride(0)),
                        int(paged_toks),
                        int(attn_metadata.paged_num_reqs),
                        int(self.num_heads),
                        int(self.num_kv_heads),
                        int(attn_metadata.num_splits),
                        int(self.num_fp8_rings),
                        float(self.scale),
                        int(self.policy.apply_hadamard_k),
                        int(self.policy.apply_hadamard_v),
                        stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f"sm89_vllm_paged_attention_aosoa_bf16 failed with CUDA error {rc}")

            # 2b. Uncached fresh-prefill tail [k..num_reqs) via FlashAttention-2 varlen BF16 Tensor Cores
            if attn_metadata.fresh_cu_seqlens is not None and flash_attn_varlen_func is not None:
                t0 = attn_metadata.fresh_tok_start
                fa_out = flash_attn_varlen_func(
                    q=query[t0:num_actual],
                    k=key[t0:num_actual],
                    v=value[t0:num_actual],
                    cu_seqlens_q=attn_metadata.fresh_cu_seqlens,
                    cu_seqlens_k=attn_metadata.fresh_cu_seqlens,
                    max_seqlen_q=attn_metadata.fresh_max_q,
                    max_seqlen_k=attn_metadata.fresh_max_q,
                    softmax_scale=self.scale,
                    causal=True,
                )
                output[t0:num_actual].copy_(fa_out)

            return output

    return (
        AllotropeFP4AttentionSpec,
        AllotropeSM89MetadataBuilder,
        AllotropeSM89AttentionBackend,
        AllotropeSM89AttentionImpl,
    )


_VLLM_CLASSES: tuple[type, type, type, type] | None = None


def get_vllm_backend_classes() -> tuple[type, type, type, type]:
    global _VLLM_CLASSES
    if _VLLM_CLASSES is None:
        _VLLM_CLASSES = _build_vllm_classes()
    return _VLLM_CLASSES


def __getattr__(name: str) -> Any:
    mapping = {
        "AllotropeFP4AttentionSpec": 0,
        "AllotropeSM89MetadataBuilder": 1,
        "AllotropeSM89AttentionBackend": 2,
        "AllotropeSM89AttentionImpl": 3,
    }
    if name in mapping:
        return get_vllm_backend_classes()[mapping[name]]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def install_vllm_allotrope_backend(
    policy: PolicyName | KVPolicyConfig = "dovetail_sm89",
    num_fp8_rings: int = 32,
    force_inprocess_v1: bool = True,
) -> type:
    """Register and activate Allotrope-SM89 as vLLM V1's CUSTOM AttentionBackend.

    When `force_inprocess_v1=True` (default for programmatic usage without pip entry-points),
    sets `VLLM_ENABLE_V1_MULTIPROCESSING=0` so spawned EngineCore workers inherit the
    in-memory registration cleanly without modifying the Python virtual environment.
    """
    global _ACTIVE_POLICY, _NUM_FP8_RINGS, _ORIG_GET_KV_CACHE_SPEC
    global _ORIG_SELECTOR_GET_ATTN_BACKEND, _ORIG_LAYER_GET_ATTN_BACKEND, _ORIG_GET_VIT_ATTN_BACKEND, _INSTALLED
    if num_fp8_rings > 0 and (num_fp8_rings & (num_fp8_rings - 1)) != 0:
        raise ValueError(f"num_fp8_rings must be 0 or a power of 2, got {num_fp8_rings}")

    _ACTIVE_POLICY = KVPolicyConfig.from_name(policy) if isinstance(policy, str) else policy
    _NUM_FP8_RINGS = num_fp8_rings

    if force_inprocess_v1:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    import vllm.attention.layer as vllm_attn_layer
    import vllm.attention.selector as vllm_selector
    from vllm.attention.backends.abstract import AttentionType
    from vllm.attention.backends.registry import AttentionBackendEnum, register_backend
    from vllm.attention.layer import Attention
    from vllm.attention.selector import (
        _cached_get_attn_backend,
        get_global_forced_attn_backend,
        global_force_attn_backend,
    )
    from vllm.platforms import current_platform
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, spec_manager_map

    spec_cls, _, backend_cls, _ = get_vllm_backend_classes()
    spec_manager_map[spec_cls] = FullAttentionManager

    register_backend(
        AttentionBackendEnum.CUSTOM,
        f"{__name__}.AllotropeSM89AttentionBackend",
    )
    _cached_get_attn_backend.cache_clear()
    global_force_attn_backend(AttentionBackendEnum.CUSTOM)

    if not _INSTALLED:
        _ORIG_GET_KV_CACHE_SPEC = Attention.get_kv_cache_spec
        _ORIG_SELECTOR_GET_ATTN_BACKEND = vllm_selector.get_attn_backend
        _ORIG_LAYER_GET_ATTN_BACKEND = getattr(vllm_attn_layer, "get_attn_backend", None)

        def _patched_get_kv_cache_spec(self: Attention, vllm_config: "VllmConfig") -> Any:
            if (
                self.attn_backend is backend_cls
                and self.sliding_window is None
                and self.head_size == HEAD_DIM
                and getattr(self, "attn_type", AttentionType.DECODER) == AttentionType.DECODER
            ):
                return spec_cls(
                    block_size=vllm_config.cache_config.block_size,
                    num_kv_heads=self.num_kv_heads,
                    head_size=self.head_size,
                    dtype=torch.uint8,
                )
            return _ORIG_GET_KV_CACHE_SPEC(self, vllm_config)

        def _multimodal_safe_get_attn_backend(
            head_size: int,
            dtype: torch.dtype,
            kv_cache_dtype: str | None,
            block_size: int | None,
            use_mla: bool = False,
            has_sink: bool = False,
            use_sparse: bool = False,
            attn_type: str | None = None,
        ) -> Any:
            eff_type = AttentionType.DECODER if attn_type is None else attn_type
            is_supported_decoder = (
                head_size == HEAD_DIM
                and dtype == torch.bfloat16
                and (block_size is None or block_size == PAGE_SIZE)
                and not use_mla
                and not has_sink
                and not use_sparse
                and eff_type == AttentionType.DECODER
            )
            if is_supported_decoder:
                return _ORIG_SELECTOR_GET_ATTN_BACKEND(
                    head_size,
                    dtype,
                    kv_cache_dtype,
                    block_size,
                    use_mla=use_mla,
                    has_sink=has_sink,
                    use_sparse=use_sparse,
                    attn_type=attn_type,
                )
            # Non-128D or non-cached encoder/ViT attention layer: bypass CUSTOM override cleanly
            prev_forced = get_global_forced_attn_backend()
            prev_env = os.environ.get("VLLM_ATTENTION_BACKEND")
            try:
                if prev_forced == AttentionBackendEnum.CUSTOM:
                    global_force_attn_backend(None)
                if prev_env == "CUSTOM":
                    os.environ.pop("VLLM_ATTENTION_BACKEND", None)
                return _ORIG_SELECTOR_GET_ATTN_BACKEND(
                    head_size,
                    dtype,
                    kv_cache_dtype,
                    block_size,
                    use_mla=use_mla,
                    has_sink=has_sink,
                    use_sparse=use_sparse,
                    attn_type=attn_type,
                )
            finally:
                if prev_env == "CUSTOM":
                    os.environ["VLLM_ATTENTION_BACKEND"] = prev_env
                if prev_forced == AttentionBackendEnum.CUSTOM:
                    global_force_attn_backend(AttentionBackendEnum.CUSTOM)

        Attention.get_kv_cache_spec = _patched_get_kv_cache_spec  # type: ignore[method-assign]
        vllm_selector.get_attn_backend = _multimodal_safe_get_attn_backend  # type: ignore[assignment]
        if _ORIG_LAYER_GET_ATTN_BACKEND is not None:
            vllm_attn_layer.get_attn_backend = _multimodal_safe_get_attn_backend  # type: ignore[assignment]

        try:
            import sys
            import vllm.model_executor.models.vision as vllm_vision

            _ORIG_GET_VIT_ATTN_BACKEND = vllm_vision.get_vit_attn_backend

            def _safe_get_vit_attn_backend(
                head_size: int,
                dtype: torch.dtype,
                *,
                attn_backend_override: AttentionBackendEnum | None = None,
            ) -> AttentionBackendEnum:
                if attn_backend_override == AttentionBackendEnum.CUSTOM:
                    attn_backend_override = None
                res = _ORIG_GET_VIT_ATTN_BACKEND(
                    head_size=head_size,
                    dtype=dtype,
                    attn_backend_override=attn_backend_override,
                )
                if res == AttentionBackendEnum.CUSTOM:
                    return current_platform.get_vit_attn_backend(head_size, dtype)
                return res

            vllm_vision.get_vit_attn_backend = _safe_get_vit_attn_backend  # type: ignore[assignment]
            vllm_attn_layer.get_vit_attn_backend = _safe_get_vit_attn_backend  # type: ignore[attr-defined]
            for mod_name in (
                "vllm.model_executor.models.qwen3_vl",
                "vllm.model_executor.models.qwen2_5_vl",
                "vllm.model_executor.models.qwen2_vl",
            ):
                mod = sys.modules.get(mod_name)
                if mod is not None and hasattr(mod, "get_vit_attn_backend"):
                    setattr(mod, "get_vit_attn_backend", _safe_get_vit_attn_backend)
        except Exception:
            _ORIG_GET_VIT_ATTN_BACKEND = None

        _INSTALLED = True

    return backend_cls


def uninstall_vllm_allotrope_backend() -> None:
    """Restore vLLM V1's default automatic attention backend selection and KVCacheSpec."""
    global _ORIG_GET_KV_CACHE_SPEC, _ORIG_SELECTOR_GET_ATTN_BACKEND
    global _ORIG_LAYER_GET_ATTN_BACKEND, _ORIG_GET_VIT_ATTN_BACKEND, _INSTALLED
    import sys
    import vllm.attention.layer as vllm_attn_layer
    import vllm.attention.selector as vllm_selector
    from vllm.attention.backends.registry import AttentionBackendEnum
    from vllm.attention.layer import Attention
    from vllm.attention.selector import _cached_get_attn_backend, global_force_attn_backend
    from vllm.v1.core.single_type_kv_cache_manager import spec_manager_map

    global_force_attn_backend(None)
    AttentionBackendEnum.CUSTOM.clear_override()
    _cached_get_attn_backend.cache_clear()
    if _VLLM_CLASSES is not None:
        spec_manager_map.pop(_VLLM_CLASSES[0], None)

    if _INSTALLED:
        if _ORIG_GET_KV_CACHE_SPEC is not None:
            Attention.get_kv_cache_spec = _ORIG_GET_KV_CACHE_SPEC  # type: ignore[method-assign]
            _ORIG_GET_KV_CACHE_SPEC = None
        if _ORIG_SELECTOR_GET_ATTN_BACKEND is not None:
            vllm_selector.get_attn_backend = _ORIG_SELECTOR_GET_ATTN_BACKEND  # type: ignore[assignment]
            _ORIG_SELECTOR_GET_ATTN_BACKEND = None
        if _ORIG_LAYER_GET_ATTN_BACKEND is not None:
            vllm_attn_layer.get_attn_backend = _ORIG_LAYER_GET_ATTN_BACKEND  # type: ignore[assignment]
            _ORIG_LAYER_GET_ATTN_BACKEND = None
        if _ORIG_GET_VIT_ATTN_BACKEND is not None:
            try:
                import vllm.model_executor.models.vision as vllm_vision

                vllm_vision.get_vit_attn_backend = _ORIG_GET_VIT_ATTN_BACKEND  # type: ignore[assignment]
                vllm_attn_layer.get_vit_attn_backend = _ORIG_GET_VIT_ATTN_BACKEND  # type: ignore[attr-defined]
                for mod_name in (
                    "vllm.model_executor.models.qwen3_vl",
                    "vllm.model_executor.models.qwen2_5_vl",
                    "vllm.model_executor.models.qwen2_vl",
                ):
                    mod = sys.modules.get(mod_name)
                    if mod is not None and hasattr(mod, "get_vit_attn_backend"):
                        setattr(mod, "get_vit_attn_backend", _ORIG_GET_VIT_ATTN_BACKEND)
            except Exception:
                pass
            _ORIG_GET_VIT_ATTN_BACKEND = None
        _INSTALLED = False


def register_vllm_plugin() -> None:
    """Entry-point hook for `[project.entry-points.\"vllm.general_plugins\"]`.

    Registers `AttentionBackendEnum.CUSTOM` in all vLLM processes without forcing it globally
    unless `VLLM_ATTENTION_BACKEND=CUSTOM` or `SM89_FP4KV_AUTO_ENABLE=1` is set.
    """
    try:
        from vllm.attention.backends.registry import AttentionBackendEnum, register_backend
    except Exception:
        return

    register_backend(
        AttentionBackendEnum.CUSTOM,
        f"{__name__}.AllotropeSM89AttentionBackend",
    )
    if os.environ.get("SM89_FP4KV_AUTO_ENABLE", "").strip() == "1" or (
        os.environ.get("VLLM_ATTENTION_BACKEND", "").strip() == "CUSTOM"
    ):
        pol_env = os.environ.get("SM89_FP4KV_POLICY", "dovetail_sm89").strip()
        install_vllm_allotrope_backend(policy=pol_env, force_inprocess_v1=False)  # type: ignore[arg-type]
