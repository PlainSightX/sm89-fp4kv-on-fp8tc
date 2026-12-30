"""Allotrope-style mixed-precision Virtual Page Table (VPT) KV cache, batched CUDA Graph runner & page DMA codec."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Literal

import torch

from .ctypes_lib import get_lib

VPT_TIER_FP8_BIT = 1 << 30
VPT_FOCAL_SKIP_BIT = 1 << 29
VPT_PHYS_MASK = (1 << 29) - 1

PAGE_SIZE = 16
HEAD_DIM = 128
TILE_Q_COLS = 64
FP4_PACKED_BYTES = 1024
FP4_MSCALE_BYTES = 128
FP4_WIRE_BYTES_PER_PAGE_HEAD = 2 * (FP4_PACKED_BYTES + FP4_MSCALE_BYTES + 4)  # 2312 B
FP4_VLLM_BLOCK_HEAD_BYTES = 2320  # 145 * 16B Block-Local AoSoA record (2312B + 4B cookie + 4B pad)
RESIDUAL_FIXED_BYTES_PER_PAGE_HEAD = 2 * PAGE_SIZE * HEAD_DIM  # 4096 B (8.00 bpe = 2.00x vs 8192 B BF16)
FP8_DATA_BYTES = 2048
FP8_WIRE_BYTES_PER_PAGE_HEAD = 2 * (FP8_DATA_BYTES + 64)  # 4224 B

PolicyName = Literal["fp8_e4m3", "naive_e2m1", "h32_e2m1", "dovetail_sm89"]


@dataclass(frozen=True)
class KVPolicyConfig:
    name: PolicyName
    all_fp8: bool
    apply_hadamard_k: bool
    apply_hadamard_v: bool
    use_k_smooth: bool
    sink_fp8_pages: int
    recent_fp8_pages: int
    smooth_alpha: float = 0.85

    @classmethod
    def from_name(cls, name: PolicyName) -> "KVPolicyConfig":
        if name == "fp8_e4m3":
            return cls(name, True, False, False, False, 0, 0)
        if name == "naive_e2m1":
            return cls(name, False, False, False, False, 0, 0)
        if name == "h32_e2m1":
            return cls(name, False, True, True, True, 0, 0)
        if name == "dovetail_sm89":
            # 1 Sink page (16 tok) + 3 Recent pages (48 tok) = 64 protected FP8 tokens
            return cls(name, False, True, True, True, 1, 3)
        raise ValueError(f"Unknown KV policy: {name!r}")


def compute_rope_commutative_k_smoother(
    k_norm_weight: torch.Tensor,
    alpha: float = 0.85,
    min_scale: float = 0.25,
    max_scale: float = 32.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Derive zero-calibration RoPE-commutative key/query channel smoothers from QK-Norm weights.

    For half-rotated RoPE pairs (d, d + 64), isotropic pair scaling gamma_d = gamma_{d+64}
    commutes exactly with the 2D planar rotation R(theta_d):
        R(theta_d) @ diag(s_d, s_d) == diag(s_d, s_d) @ R(theta_d).
    Using exponent alpha=0.85 shifts extreme k_norm channel outliers (up to 34.4x in
    Qwen3-1.7B Layer 0) from 4-bit K onto 8-bit E4M3 Q prior to H_32 Walsh-Hadamard mixing.
    """
    if k_norm_weight.numel() != HEAD_DIM:
        raise ValueError(f"Expected k_norm_weight of length {HEAD_DIM}, got {k_norm_weight.numel()}")
    w = k_norm_weight.detach().float()
    half = HEAD_DIM // 2
    pair_rms = torch.sqrt(0.5 * (w[:half].square() + w[half:].square()) + 1e-12)
    gamma = torch.cat([pair_rms, pair_rms], dim=0)
    med = torch.median(gamma).clamp_min(1e-6)
    q_smooth = (gamma / med).pow(alpha).clamp(min=min_scale, max=max_scale).contiguous()
    k_smooth_inv = (1.0 / q_smooth).contiguous()
    return q_smooth, k_smooth_inv


def extract_model_k_norm_weights(model: torch.nn.Module) -> list[torch.Tensor]:
    """Extract per-layer `head_dim == 128` decoder `k_norm.weight` tensors from text LLMs or multimodal VLMs.

    Supports both text-only `Qwen3ForCausalLM` (`model.model.layers`) and multimodal
    `Qwen3VLForConditionalGeneration` / `Qwen3VLModel` (`model.model.language_model.layers`),
    while safely ignoring non-cached vision-encoder ViT blocks (`head_dim != 128`).
    """
    inner = getattr(model, "model", model)
    lang_model = getattr(inner, "language_model", inner)
    layers = getattr(lang_model, "layers", None)
    if layers is None:
        raise ValueError(f"Could not locate decoder `.layers` on {type(model).__name__}")
    weights: list[torch.Tensor] = []
    for l_idx, decoder_layer in enumerate(layers):
        attn = getattr(decoder_layer, "self_attn", None) or getattr(decoder_layer, "attn", None)
        kn = getattr(attn, "k_norm", None) if attn is not None else None
        w = getattr(kn, "weight", None) if kn is not None else None
        if not isinstance(w, torch.Tensor) or w.numel() != HEAD_DIM:
            raise ValueError(
                f"Decoder layer {l_idx} on {type(model).__name__} lacks a {HEAD_DIM}-dim `k_norm.weight`"
            )
        weights.append(w.detach())
    return weights


@dataclass
class PDWireLayerPacket:
    vpt_tier_flags: list[bool]
    page_offsets: list[int]
    payload: torch.Tensor  # uint8 tensor (GPU or pinned CPU)


class PagedMixedPrecisionKVLayer:
    """Single-layer mixed-precision paged KV slab pool with tagged Virtual Page Table."""

    def __init__(
        self,
        num_kv_heads: int,
        num_q_heads: int,
        policy: KVPolicyConfig,
        max_seq_len: int,
        batch_size: int = 1,
        q_smooth: torch.Tensor | None = None,
        k_smooth_inv: torch.Tensor | None = None,
        device: torch.device | str = "cuda",
        shuffle_pages: bool = False,
        seed: int = 0,
    ) -> None:
        self.num_kv_heads = num_kv_heads
        self.num_q_heads = num_q_heads
        self.policy = policy
        self.batch_size = batch_size
        self.device = torch.device(device)
        self._num_sms = (
            torch.cuda.get_device_properties(self.device).multi_processor_count
            if self.device.type == "cuda"
            else 58
        )
        self.max_pages_per_seq = (max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE

        if policy.all_fp8:
            max_fp8_pages = batch_size * self.max_pages_per_seq + 4 * batch_size
            max_fp4_pages = 1
        else:
            protected = policy.sink_fp8_pages + policy.recent_fp8_pages + 4
            max_fp8_pages = max(1, batch_size * min(self.max_pages_per_seq + 4, protected))
            max_fp4_pages = max(1, batch_size * self.max_pages_per_seq + 4 * batch_size)

        self.max_fp4_pages = max_fp4_pages
        self.max_fp8_pages = max_fp8_pages

        # Separate compact FP4 and FP8 slab pools (zero cross-tier page-padding waste)
        self.k_fp4_data = torch.empty((max_fp4_pages, num_kv_heads, FP4_PACKED_BYTES), dtype=torch.uint8, device=self.device)
        self.k_fp4_mscale = torch.empty((max_fp4_pages, num_kv_heads, FP4_MSCALE_BYTES), dtype=torch.uint8, device=self.device)
        self.k_fp4_pscale = torch.ones((max_fp4_pages, num_kv_heads), dtype=torch.float32, device=self.device)
        self.v_fp4_data = torch.empty((max_fp4_pages, num_kv_heads, FP4_PACKED_BYTES), dtype=torch.uint8, device=self.device)
        self.v_fp4_mscale = torch.empty((max_fp4_pages, num_kv_heads, FP4_MSCALE_BYTES), dtype=torch.uint8, device=self.device)
        self.v_fp4_pscale = torch.ones((max_fp4_pages, num_kv_heads), dtype=torch.float32, device=self.device)

        self.k_fp8_data = torch.empty((max_fp8_pages, num_kv_heads, FP8_DATA_BYTES), dtype=torch.uint8, device=self.device)
        self.k_fp8_scale = torch.ones((max_fp8_pages, num_kv_heads, PAGE_SIZE), dtype=torch.float32, device=self.device)
        self.v_fp8_data = torch.empty((max_fp8_pages, num_kv_heads, FP8_DATA_BYTES), dtype=torch.uint8, device=self.device)
        self.v_fp8_scale = torch.ones((max_fp8_pages, num_kv_heads, PAGE_SIZE), dtype=torch.float32, device=self.device)

        if policy.use_k_smooth and q_smooth is not None and k_smooth_inv is not None:
            self.q_smooth = q_smooth.to(device=self.device, dtype=torch.float32).contiguous()
            self.k_smooth_inv = k_smooth_inv.to(device=self.device, dtype=torch.float32).contiguous()
        else:
            self.q_smooth = None
            self.k_smooth_inv = None

        # Persistent device metadata tensors (updated in-place via copy_ so CUDAGraph pointers stay valid)
        self._bt_gpu = torch.zeros((self.batch_size, self.max_pages_per_seq), dtype=torch.int32, device=self.device)
        self._seqlens_gpu = torch.zeros((self.batch_size,), dtype=torch.int32, device=self.device)
        self._bt_host = torch.zeros((self.batch_size, self.max_pages_per_seq), dtype=torch.int32)
        self._seqlens_host = torch.zeros((self.batch_size,), dtype=torch.int32)

        self._shuffle_pages = shuffle_pages
        self._seed = seed
        self.reset()

    def reset(self) -> None:
        if self._shuffle_pages:
            g = torch.Generator().manual_seed(self._seed)
            fp4_order = torch.randperm(self.max_fp4_pages, generator=g).tolist()
            fp8_order = torch.randperm(self.max_fp8_pages, generator=g).tolist()
        else:
            fp4_order = list(range(self.max_fp4_pages))
            fp8_order = list(range(self.max_fp8_pages))
        self._free_fp4: list[int] = list(reversed(fp4_order))
        self._free_fp8: list[int] = list(reversed(fp8_order))
        self.seq_lens: list[int] = [0] * self.batch_size
        self.vpt_tables: list[list[int]] = [[] for _ in range(self.batch_size)]
        self._bt_gpu.zero_()
        self._seqlens_gpu.zero_()
        self._bt_gpu_dirty = False

    def _alloc_vpt_page(self, want_fp8: bool) -> int:
        if want_fp8:
            if not self._free_fp8:
                raise RuntimeError("FP8 slab pool exhausted")
            return VPT_TIER_FP8_BIT | self._free_fp8.pop()
        if not self._free_fp4:
            raise RuntimeError("FP4 slab pool exhausted")
        return self._free_fp4.pop()

    def _free_vpt_page(self, vpt_entry: int) -> None:
        phys = vpt_entry & VPT_PHYS_MASK
        if vpt_entry & VPT_TIER_FP8_BIT:
            self._free_fp8.append(phys)
        else:
            self._free_fp4.append(phys)

    def _demote_pages_batch(self, pairs: list[tuple[int, int]]) -> None:
        """Demote a list of (batch_idx, logical_pg) FP8 pages into FP4 in a single kernel launch."""
        if not pairs:
            return
        src_list: list[int] = []
        dst_list: list[int] = []
        active_pairs: list[tuple[int, int, int, int]] = []
        for b_idx, l_pg in pairs:
            vpt_old = self.vpt_tables[b_idx][l_pg]
            if not (vpt_old & VPT_TIER_FP8_BIT):
                continue
            src_fp8 = vpt_old & VPT_PHYS_MASK
            dst_fp4 = self._alloc_vpt_page(want_fp8=False)
            src_list.append(src_fp8)
            dst_list.append(dst_fp4)
            active_pairs.append((b_idx, l_pg, src_fp8, dst_fp4))
        if not active_pairs:
            return

        src_t = torch.tensor(src_list, dtype=torch.int32, device=self.device)
        dst_t = torch.tensor(dst_list, dtype=torch.int32, device=self.device)
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = get_lib().sm89_demote_fp8_pages_to_fp4(
            ctypes.c_void_p(src_t.data_ptr()),
            ctypes.c_void_p(dst_t.data_ptr()),
            ctypes.c_void_p(self.k_fp8_data.data_ptr()),
            ctypes.c_void_p(self.k_fp8_scale.data_ptr()),
            ctypes.c_void_p(self.v_fp8_data.data_ptr()),
            ctypes.c_void_p(self.v_fp8_scale.data_ptr()),
            ctypes.c_void_p(self.k_fp4_data.data_ptr()),
            ctypes.c_void_p(self.k_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.k_fp4_pscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_data.data_ptr()),
            ctypes.c_void_p(self.v_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_pscale.data_ptr()),
            len(active_pairs),
            self.num_kv_heads,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"sm89_demote_fp8_pages_to_fp4 failed with CUDA error {rc}")
        for b_idx, l_pg, src_fp8, dst_fp4 in active_pairs:
            self._free_fp8.append(src_fp8)
            self.vpt_tables[b_idx][l_pg] = dst_fp4
        self._bt_gpu_dirty = True

    def _demote_page_in_place(self, batch_idx: int, logical_pg: int) -> None:
        self._demote_pages_batch([(batch_idx, logical_pg)])

    def _should_prefill_page_be_fp8(self, logical_pg: int, total_target_pages: int) -> bool:
        if self.policy.all_fp8:
            return True
        if logical_pg < self.policy.sink_fp8_pages:
            return True
        if self.policy.recent_fp8_pages > 0 and logical_pg >= total_target_pages - self.policy.recent_fp8_pages:
            return True
        return False

    def append_kv(self, k_bf16: torch.Tensor, v_bf16: torch.Tensor, batch_idx: int = 0) -> None:
        """Append [num_new_tokens, num_kv_heads, 128] BF16 K/V for request `batch_idx`."""
        if k_bf16.dtype != torch.bfloat16 or v_bf16.dtype != torch.bfloat16:
            raise TypeError("k_bf16 and v_bf16 must be torch.bfloat16")
        if k_bf16.ndim != 3 or k_bf16.shape[1:] != (self.num_kv_heads, HEAD_DIM):
            raise ValueError(f"Expected shape [T, {self.num_kv_heads}, {HEAD_DIM}], got {tuple(k_bf16.shape)}")

        k_c = k_bf16.contiguous()
        v_c = v_bf16.contiguous()
        num_new = k_c.shape[0]
        if num_new == 0:
            return

        cur_len = self.seq_lens[batch_idx]
        new_len = cur_len + num_new
        target_pages = (new_len + PAGE_SIZE - 1) // PAGE_SIZE
        table = self.vpt_tables[batch_idx]

        if not self.policy.all_fp8 and self.policy.recent_fp8_pages > 0:
            full_pages_before_new = cur_len // PAGE_SIZE
            recent_cutoff = target_pages - self.policy.recent_fp8_pages
            to_demote = [
                (batch_idx, pg_idx)
                for pg_idx in range(self.policy.sink_fp8_pages, min(full_pages_before_new, recent_cutoff))
                if table[pg_idx] & VPT_TIER_FP8_BIT
            ]
            self._demote_pages_batch(to_demote)

        while len(table) < target_pages:
            pg_idx = len(table)
            want_fp8 = self._should_prefill_page_be_fp8(pg_idx, target_pages)
            table.append(self._alloc_vpt_page(want_fp8))
            self._bt_gpu_dirty = True

        tok_positions = list(range(cur_len, new_len))
        tok_vpts = [table[pos // PAGE_SIZE] for pos in tok_positions]
        tok_slots = [pos % PAGE_SIZE for pos in tok_positions]

        lib = get_lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        ks_ptr = ctypes.c_void_p(self.k_smooth_inv.data_ptr()) if self.k_smooth_inv is not None else ctypes.c_void_p(0)

        aligned_start = (cur_len % PAGE_SIZE) == 0
        full_tok_count = (num_new // PAGE_SIZE) * PAGE_SIZE if aligned_start else 0

        if full_tok_count > 0:
            vpt_gpu = torch.tensor(tok_vpts[:full_tok_count], dtype=torch.int32, device=self.device)
            dummy_slots = torch.zeros((1,), dtype=torch.int32, device=self.device)
            rc = lib.sm89_write_kv_paged_bf16(
                ctypes.c_void_p(k_c.data_ptr()),
                ctypes.c_void_p(v_c.data_ptr()),
                ks_ptr,
                ctypes.c_void_p(vpt_gpu.data_ptr()),
                ctypes.c_void_p(dummy_slots.data_ptr()),
                ctypes.c_void_p(self.k_fp4_data.data_ptr()),
                ctypes.c_void_p(self.k_fp4_mscale.data_ptr()),
                ctypes.c_void_p(self.k_fp4_pscale.data_ptr()),
                ctypes.c_void_p(self.v_fp4_data.data_ptr()),
                ctypes.c_void_p(self.v_fp4_mscale.data_ptr()),
                ctypes.c_void_p(self.v_fp4_pscale.data_ptr()),
                ctypes.c_void_p(self.k_fp8_data.data_ptr()),
                ctypes.c_void_p(self.k_fp8_scale.data_ptr()),
                ctypes.c_void_p(self.v_fp8_data.data_ptr()),
                ctypes.c_void_p(self.v_fp8_scale.data_ptr()),
                full_tok_count,
                self.num_kv_heads,
                int(self.policy.apply_hadamard_k),
                int(self.policy.apply_hadamard_v),
                1,
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"sm89_write_kv_paged_bf16 (full_pages) failed with CUDA error {rc}")

        rem = num_new - full_tok_count
        if rem > 0:
            k_tail = k_c[full_tok_count:]
            v_tail = v_c[full_tok_count:]
            vpt_tail = torch.tensor(tok_vpts[full_tok_count:], dtype=torch.int32, device=self.device)
            slot_tail = torch.tensor(tok_slots[full_tok_count:], dtype=torch.int32, device=self.device)
            rc = lib.sm89_write_kv_paged_bf16(
                ctypes.c_void_p(k_tail.data_ptr()),
                ctypes.c_void_p(v_tail.data_ptr()),
                ks_ptr,
                ctypes.c_void_p(vpt_tail.data_ptr()),
                ctypes.c_void_p(slot_tail.data_ptr()),
                ctypes.c_void_p(self.k_fp4_data.data_ptr()),
                ctypes.c_void_p(self.k_fp4_mscale.data_ptr()),
                ctypes.c_void_p(self.k_fp4_pscale.data_ptr()),
                ctypes.c_void_p(self.v_fp4_data.data_ptr()),
                ctypes.c_void_p(self.v_fp4_mscale.data_ptr()),
                ctypes.c_void_p(self.v_fp4_pscale.data_ptr()),
                ctypes.c_void_p(self.k_fp8_data.data_ptr()),
                ctypes.c_void_p(self.k_fp8_scale.data_ptr()),
                ctypes.c_void_p(self.v_fp8_data.data_ptr()),
                ctypes.c_void_p(self.v_fp8_scale.data_ptr()),
                rem,
                self.num_kv_heads,
                int(self.policy.apply_hadamard_k),
                int(self.policy.apply_hadamard_v),
                0,
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"sm89_write_kv_paged_bf16 (grouped_pages) failed with CUDA error {rc}")

        self.seq_lens[batch_idx] = new_len
        if not self.policy.all_fp8 and self.policy.recent_fp8_pages > 0:
            full_pages_now = new_len // PAGE_SIZE
            recent_cutoff = target_pages - self.policy.recent_fp8_pages
            to_demote = [
                (batch_idx, pg_idx)
                for pg_idx in range(self.policy.sink_fp8_pages, min(full_pages_now, recent_cutoff))
                if table[pg_idx] & VPT_TIER_FP8_BIT
            ]
            self._demote_pages_batch(to_demote)

        self._bt_gpu_dirty = True

    def append_decode_step_batch(self, k_bf16: torch.Tensor, v_bf16: torch.Tensor) -> None:
        """Append 1 new decode token per batch sequence ([batch_size, num_kv_heads, 128]) in one fused GPU launch."""
        if k_bf16.dtype != torch.bfloat16 or v_bf16.dtype != torch.bfloat16:
            raise TypeError("k_bf16 and v_bf16 must be torch.bfloat16")
        if k_bf16.shape != (self.batch_size, self.num_kv_heads, HEAD_DIM):
            raise ValueError(
                f"Expected shape {(self.batch_size, self.num_kv_heads, HEAD_DIM)}, got {tuple(k_bf16.shape)}"
            )

        pre_demote: list[tuple[int, int]] = []
        for b in range(self.batch_size):
            cur_len = self.seq_lens[b]
            new_len = cur_len + 1
            target_pages = (new_len + PAGE_SIZE - 1) // PAGE_SIZE
            if not self.policy.all_fp8 and self.policy.recent_fp8_pages > 0:
                full_before = cur_len // PAGE_SIZE
                cutoff = target_pages - self.policy.recent_fp8_pages
                for pg_idx in range(self.policy.sink_fp8_pages, min(full_before, cutoff)):
                    if self.vpt_tables[b][pg_idx] & VPT_TIER_FP8_BIT:
                        pre_demote.append((b, pg_idx))
        self._demote_pages_batch(pre_demote)

        for b in range(self.batch_size):
            new_len = self.seq_lens[b] + 1
            target_pages = (new_len + PAGE_SIZE - 1) // PAGE_SIZE
            while len(self.vpt_tables[b]) < target_pages:
                pg_idx = len(self.vpt_tables[b])
                want_fp8 = self._should_prefill_page_be_fp8(pg_idx, target_pages)
                self.vpt_tables[b].append(self._alloc_vpt_page(want_fp8))
            self.seq_lens[b] = new_len

        self._bt_gpu_dirty = True
        bt_gpu, sl_gpu = self.sync_metadata_to_gpu()

        k_c = k_bf16 if k_bf16.is_contiguous() else k_bf16.contiguous()
        v_c = v_bf16 if v_bf16.is_contiguous() else v_bf16.contiguous()
        ks_ptr = ctypes.c_void_p(self.k_smooth_inv.data_ptr()) if self.k_smooth_inv is not None else ctypes.c_void_p(0)
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = get_lib().sm89_append_decode_kv_batch_bf16(
            ctypes.c_void_p(k_c.data_ptr()),
            ctypes.c_void_p(v_c.data_ptr()),
            ks_ptr,
            ctypes.c_void_p(bt_gpu.data_ptr()),
            ctypes.c_void_p(sl_gpu.data_ptr()),
            ctypes.c_void_p(self.k_fp4_data.data_ptr()),
            ctypes.c_void_p(self.k_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.k_fp4_pscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_data.data_ptr()),
            ctypes.c_void_p(self.v_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_pscale.data_ptr()),
            ctypes.c_void_p(self.k_fp8_data.data_ptr()),
            ctypes.c_void_p(self.k_fp8_scale.data_ptr()),
            ctypes.c_void_p(self.v_fp8_data.data_ptr()),
            ctypes.c_void_p(self.v_fp8_scale.data_ptr()),
            self.batch_size,
            self.num_kv_heads,
            self.max_pages_per_seq,
            int(self.policy.apply_hadamard_k),
            int(self.policy.apply_hadamard_v),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"sm89_append_decode_kv_batch_bf16 failed with CUDA error {rc}")

        post_demote: list[tuple[int, int]] = []
        if not self.policy.all_fp8 and self.policy.recent_fp8_pages > 0:
            for b in range(self.batch_size):
                new_len = self.seq_lens[b]
                target_pages = (new_len + PAGE_SIZE - 1) // PAGE_SIZE
                full_now = new_len // PAGE_SIZE
                cutoff = target_pages - self.policy.recent_fp8_pages
                for pg_idx in range(self.policy.sink_fp8_pages, min(full_now, cutoff)):
                    if self.vpt_tables[b][pg_idx] & VPT_TIER_FP8_BIT:
                        post_demote.append((b, pg_idx))
        if post_demote:
            self._demote_pages_batch(post_demote)
            self.sync_metadata_to_gpu()

    def sync_metadata_to_gpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Update persistent _bt_gpu and _seqlens_gpu IN-PLACE so captured CUDAGraph pointers remain valid."""
        if self._bt_gpu_dirty:
            self._bt_host.zero_()
            for b, tbl in enumerate(self.vpt_tables):
                if tbl:
                    self._bt_host[b, : len(tbl)] = torch.tensor(tbl, dtype=torch.int32)
                self._seqlens_host[b] = self.seq_lens[b]
            self._bt_gpu.copy_(self._bt_host, non_blocking=False)
            self._seqlens_gpu.copy_(self._seqlens_host, non_blocking=False)
            self._bt_gpu_dirty = False
        return self._bt_gpu, self._seqlens_gpu

    def prepare_for_drafting(self, max_draft_tokens: int, batch_idx: int = 0) -> None:
        """Pre-reserve temporary FP8 VPT pages for up to `max_draft_tokens` speculative steps without demoting."""
        if max_draft_tokens <= 0:
            self.sync_metadata_to_gpu()
            return
        if not self.policy.all_fp8 and self.policy.recent_fp8_pages < 1:
            raise ValueError("Zero-sync speculative drafting requires recent_fp8_pages >= 1 or all_fp8=True")
        cur_len = self.seq_lens[batch_idx]
        needed_pages = (cur_len + max_draft_tokens + PAGE_SIZE - 1) // PAGE_SIZE
        if needed_pages > self.max_pages_per_seq:
            raise ValueError(
                f"Draft horizon ({cur_len + max_draft_tokens} tok, {needed_pages} pages) exceeds max_pages_per_seq={self.max_pages_per_seq}"
            )
        tbl = self.vpt_tables[batch_idx]
        while len(tbl) < needed_pages:
            tbl.append(self._alloc_vpt_page(want_fp8=True))
            self._bt_gpu_dirty = True
        self.sync_metadata_to_gpu()

    def seal_full_fp4_pages_from_bf16(
        self,
        start_logical_pg: int,
        k_bf16: torch.Tensor,
        v_bf16: torch.Tensor,
        batch_idx: int = 0,
    ) -> torch.Tensor:
        """Directly quantize full 16-token BF16 body pages into immutable FP4 slabs (zero FP8->FP4 double quant)."""
        num_toks = int(k_bf16.shape[0])
        if num_toks <= 0 or (num_toks % PAGE_SIZE) != 0:
            raise ValueError(f"seal_full_fp4_pages_from_bf16 expects positive multiple of 16 tokens, got {num_toks}")
        num_pages = num_toks // PAGE_SIZE
        tbl = self.vpt_tables[batch_idx]
        phys_fp4_list: list[int] = []
        for i in range(num_pages):
            l_pg = start_logical_pg + i
            while len(tbl) <= l_pg:
                tbl.append(self._alloc_vpt_page(want_fp8=False))
            vpt_cur = tbl[l_pg]
            if vpt_cur & VPT_TIER_FP8_BIT:
                self._free_vpt_page(vpt_cur)
                vpt_cur = self._alloc_vpt_page(want_fp8=False)
                tbl[l_pg] = vpt_cur
            phys_fp4_list.append(vpt_cur & VPT_PHYS_MASK)

        phys_gpu = torch.tensor(phys_fp4_list, dtype=torch.int32, device=self.device)
        tok_vpt_gpu = phys_gpu.repeat_interleave(PAGE_SIZE)
        dummy_slots = torch.zeros((1,), dtype=torch.int32, device=self.device)
        k_c = k_bf16.contiguous()
        v_c = v_bf16.contiguous()
        ks_ptr = ctypes.c_void_p(self.k_smooth_inv.data_ptr()) if self.k_smooth_inv is not None else ctypes.c_void_p(0)
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = get_lib().sm89_write_kv_paged_bf16(
            ctypes.c_void_p(k_c.data_ptr()),
            ctypes.c_void_p(v_c.data_ptr()),
            ks_ptr,
            ctypes.c_void_p(tok_vpt_gpu.data_ptr()),
            ctypes.c_void_p(dummy_slots.data_ptr()),
            ctypes.c_void_p(self.k_fp4_data.data_ptr()),
            ctypes.c_void_p(self.k_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.k_fp4_pscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_data.data_ptr()),
            ctypes.c_void_p(self.v_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_pscale.data_ptr()),
            ctypes.c_void_p(self.k_fp8_data.data_ptr()),
            ctypes.c_void_p(self.k_fp8_scale.data_ptr()),
            ctypes.c_void_p(self.v_fp8_data.data_ptr()),
            ctypes.c_void_p(self.v_fp8_scale.data_ptr()),
            num_toks,
            self.num_kv_heads,
            int(self.policy.apply_hadamard_k),
            int(self.policy.apply_hadamard_v),
            1,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"sm89_write_kv_paged_bf16 (seal_full_fp4) failed with CUDA error {rc}")
        self._bt_gpu_dirty = True
        return phys_gpu

    def write_fp8_window_from_bf16(
        self,
        start_logical_pg: int,
        k_bf16: torch.Tensor,
        v_bf16: torch.Tensor,
        new_total_seq_len: int,
        batch_idx: int = 0,
    ) -> None:
        """Write Sink or Recent-48 BF16 tokens directly into FP8 VPT pages and update `seq_lens`."""
        num_toks = int(k_bf16.shape[0])
        target_total_pages = (new_total_seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        tbl = self.vpt_tables[batch_idx]
        while len(tbl) > target_total_pages:
            self._free_vpt_page(tbl.pop())
        while len(tbl) < target_total_pages:
            tbl.append(self._alloc_vpt_page(want_fp8=True))

        if num_toks > 0:
            num_win_pages = (num_toks + PAGE_SIZE - 1) // PAGE_SIZE
            for i in range(num_win_pages):
                l_pg = start_logical_pg + i
                if not (tbl[l_pg] & VPT_TIER_FP8_BIT):
                    self._free_vpt_page(tbl[l_pg])
                    tbl[l_pg] = self._alloc_vpt_page(want_fp8=True)

            tok_vpts = [tbl[start_logical_pg + (t // PAGE_SIZE)] for t in range(num_toks)]
            tok_slots = [t % PAGE_SIZE for t in range(num_toks)]
            vpt_gpu = torch.tensor(tok_vpts, dtype=torch.int32, device=self.device)
            slot_gpu = torch.tensor(tok_slots, dtype=torch.int32, device=self.device)
            k_c = k_bf16.contiguous()
            v_c = v_bf16.contiguous()
            ks_ptr = ctypes.c_void_p(self.k_smooth_inv.data_ptr()) if self.k_smooth_inv is not None else ctypes.c_void_p(0)
            stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            full_mode = 1 if (num_toks % PAGE_SIZE == 0) else 0
            rc = get_lib().sm89_write_kv_paged_bf16(
                ctypes.c_void_p(k_c.data_ptr()),
                ctypes.c_void_p(v_c.data_ptr()),
                ks_ptr,
                ctypes.c_void_p(vpt_gpu.data_ptr()),
                ctypes.c_void_p(slot_gpu.data_ptr()),
                ctypes.c_void_p(self.k_fp4_data.data_ptr()),
                ctypes.c_void_p(self.k_fp4_mscale.data_ptr()),
                ctypes.c_void_p(self.k_fp4_pscale.data_ptr()),
                ctypes.c_void_p(self.v_fp4_data.data_ptr()),
                ctypes.c_void_p(self.v_fp4_mscale.data_ptr()),
                ctypes.c_void_p(self.v_fp4_pscale.data_ptr()),
                ctypes.c_void_p(self.k_fp8_data.data_ptr()),
                ctypes.c_void_p(self.k_fp8_scale.data_ptr()),
                ctypes.c_void_p(self.v_fp8_data.data_ptr()),
                ctypes.c_void_p(self.v_fp8_scale.data_ptr()),
                num_toks,
                self.num_kv_heads,
                int(self.policy.apply_hadamard_k),
                int(self.policy.apply_hadamard_v),
                full_mode,
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"sm89_write_kv_paged_bf16 (fp8_window) failed with CUDA error {rc}")

        self.seq_lens[batch_idx] = new_total_seq_len
        self._bt_gpu_dirty = True

    def graph_append_and_decode(
        self,
        q_bf16: torch.Tensor,
        k_bf16: torch.Tensor,
        v_bf16: torch.Tensor,
        seq_lens_gpu: torch.Tensor,
        workspace_o: torch.Tensor,
        workspace_ml: torch.Tensor,
        num_splits: int,
        softmax_scale: float,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """100% device-driven single-token KV append + paged decode attention for CUDAGraph capture."""
        lib = get_lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        ks_ptr = ctypes.c_void_p(self.k_smooth_inv.data_ptr()) if self.k_smooth_inv is not None else ctypes.c_void_p(0)
        qs_ptr = ctypes.c_void_p(self.q_smooth.data_ptr()) if self.q_smooth is not None else ctypes.c_void_p(0)

        rc = lib.sm89_append_decode_kv_batch_bf16(
            ctypes.c_void_p(k_bf16.data_ptr()),
            ctypes.c_void_p(v_bf16.data_ptr()),
            ks_ptr,
            ctypes.c_void_p(self._bt_gpu.data_ptr()),
            ctypes.c_void_p(seq_lens_gpu.data_ptr()),
            ctypes.c_void_p(self.k_fp4_data.data_ptr()),
            ctypes.c_void_p(self.k_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.k_fp4_pscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_data.data_ptr()),
            ctypes.c_void_p(self.v_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_pscale.data_ptr()),
            ctypes.c_void_p(self.k_fp8_data.data_ptr()),
            ctypes.c_void_p(self.k_fp8_scale.data_ptr()),
            ctypes.c_void_p(self.v_fp8_data.data_ptr()),
            ctypes.c_void_p(self.v_fp8_scale.data_ptr()),
            self.batch_size,
            self.num_kv_heads,
            self.max_pages_per_seq,
            int(self.policy.apply_hadamard_k),
            int(self.policy.apply_hadamard_v),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"sm89_append_decode_kv_batch_bf16 (graph) failed with CUDA error {rc}")

        rc = lib.sm89_paged_decode_attention_bf16(
            ctypes.c_void_p(q_bf16.data_ptr()),
            qs_ptr,
            ctypes.c_void_p(self._bt_gpu.data_ptr()),
            ctypes.c_void_p(seq_lens_gpu.data_ptr()),
            ctypes.c_void_p(self.k_fp4_data.data_ptr()),
            ctypes.c_void_p(self.k_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.k_fp4_pscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_data.data_ptr()),
            ctypes.c_void_p(self.v_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_pscale.data_ptr()),
            ctypes.c_void_p(self.k_fp8_data.data_ptr()),
            ctypes.c_void_p(self.k_fp8_scale.data_ptr()),
            ctypes.c_void_p(self.v_fp8_data.data_ptr()),
            ctypes.c_void_p(self.v_fp8_scale.data_ptr()),
            ctypes.c_void_p(workspace_o.data_ptr()),
            ctypes.c_void_p(workspace_ml.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            self.batch_size,
            self.num_q_heads,
            self.num_kv_heads,
            self.max_pages_per_seq,
            int(num_splits),
            float(softmax_scale),
            int(self.policy.apply_hadamard_k),
            int(self.policy.apply_hadamard_v),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"sm89_paged_decode_attention_bf16 (graph) failed with CUDA error {rc}")
        return out

    def recommend_num_splits(self, max_pages_active: int, max_ws_splits: int) -> int:
        ctas_per_split = self.batch_size * self.num_kv_heads
        ctas_per_wave = 2 * self._num_sms  # 2 co-resident 4-warp CTAs per SM
        one_wave_splits = max(1, ctas_per_wave // ctas_per_split)
        two_wave_splits = max(1, (2 * ctas_per_wave) // ctas_per_split)
        if max_pages_active >= 3072 and two_wave_splits <= max_ws_splits:
            target = two_wave_splits
        elif max_pages_active <= 128:
            target = min(one_wave_splits, max(1, max_pages_active // 16))
        else:
            target = one_wave_splits
        return max(1, min(max_ws_splits, max_pages_active, target))

    def recommend_tile_q_splits(self, q_len: int, max_pages_active: int, max_ws_splits: int = 32) -> int:
        gqa_ratio = max(1, self.num_q_heads // self.num_kv_heads)
        q_per_cta = max(1, TILE_Q_COLS // gqa_ratio)
        q_tiles = max(1, (q_len + q_per_cta - 1) // q_per_cta)
        ctas_per_split = self.batch_size * q_tiles * self.num_kv_heads
        ctas_per_wave = 2 * self._num_sms
        if ctas_per_split >= ctas_per_wave:
            if ctas_per_split >= 4 * ctas_per_wave or max_pages_active < 512:
                return 1
            split_cap = 8 if max_pages_active >= 4096 else 4
            max_cand = min(split_cap, max_ws_splits, max(1, max_pages_active // 128))
            best_s = 1
            best_cost = math.ceil(ctas_per_split / ctas_per_wave)
            for s in range(2, max_cand + 1):
                cost = math.ceil((ctas_per_split * s) / ctas_per_wave) / float(s) + 0.015 * (s - 1)
                if cost < best_cost:
                    best_cost = cost
                    best_s = s
            return best_s
        one_wave_splits = max(1, ctas_per_wave // ctas_per_split)
        two_wave_splits = max(1, (2 * ctas_per_wave) // ctas_per_split)
        target = two_wave_splits if max_pages_active >= 3072 else one_wave_splits
        return max(1, min(max_ws_splits, max_pages_active, target))

    def set_focal_skip_pages(self, page_indices: list[int] | torch.Tensor, batch_idx: int = 0) -> None:
        """Tag promoted logical pages with `VPT_FOCAL_SKIP_BIT` in-place so background attention skips them."""
        tbl = self.vpt_tables[batch_idx]
        idxs = page_indices.tolist() if isinstance(page_indices, torch.Tensor) else list(page_indices)
        for l_pg in idxs:
            if 0 <= int(l_pg) < len(tbl):
                tbl[int(l_pg)] = int(tbl[int(l_pg)]) | VPT_FOCAL_SKIP_BIT
        self._bt_gpu_dirty = True

    def clear_focal_skip_pages(self, batch_idx: int = 0) -> None:
        """Clear `VPT_FOCAL_SKIP_BIT` across all logical pages of `batch_idx`."""
        tbl = self.vpt_tables[batch_idx]
        changed = False
        for i, v in enumerate(tbl):
            if v & VPT_FOCAL_SKIP_BIT:
                tbl[i] = v & ~VPT_FOCAL_SKIP_BIT
                changed = True
        if changed:
            self._bt_gpu_dirty = True

    def decode_attention(
        self,
        q_bf16: torch.Tensor,
        workspace_o: torch.Tensor,
        workspace_ml: torch.Tensor,
        num_splits: int | None = None,
        softmax_scale: float | None = None,
        out: torch.Tensor | None = None,
        lse_out: torch.Tensor | None = None,
        return_lse: bool = False,
        sync_metadata: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Execute SM89 FP8 Tensor-Core paged decode attention for query [batch, num_q_heads, 128]."""
        if q_bf16.dtype != torch.bfloat16 or q_bf16.shape != (self.batch_size, self.num_q_heads, HEAD_DIM):
            raise ValueError(
                f"Expected BF16 query of shape {(self.batch_size, self.num_q_heads, HEAD_DIM)}, "
                f"got {q_bf16.dtype} {tuple(q_bf16.shape)}"
            )
        if sync_metadata:
            bt_gpu, sl_gpu = self.sync_metadata_to_gpu()
        else:
            bt_gpu, sl_gpu = self._bt_gpu, self._seqlens_gpu

        max_ws_splits = workspace_o.shape[2]
        if num_splits is None:
            max_pages_active = max(1, max((sl + PAGE_SIZE - 1) // PAGE_SIZE for sl in self.seq_lens))
            num_splits = self.recommend_num_splits(max_pages_active, max_ws_splits)
        else:
            num_splits = max(1, min(num_splits, max_ws_splits))

        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(HEAD_DIM)

        q_c = q_bf16 if q_bf16.is_contiguous() else q_bf16.contiguous()
        if out is None:
            out = torch.empty_like(q_c)
        if return_lse and lse_out is None:
            lse_out = torch.empty((self.batch_size, self.num_q_heads), dtype=torch.float32, device=self.device)
        qs_ptr = ctypes.c_void_p(self.q_smooth.data_ptr()) if self.q_smooth is not None else ctypes.c_void_p(0)
        lse_ptr = ctypes.c_void_p(lse_out.data_ptr()) if lse_out is not None else ctypes.c_void_p(0)
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)

        rc = get_lib().sm89_paged_decode_attention_lse_bf16(
            ctypes.c_void_p(q_c.data_ptr()),
            qs_ptr,
            ctypes.c_void_p(bt_gpu.data_ptr()),
            ctypes.c_void_p(sl_gpu.data_ptr()),
            ctypes.c_void_p(self.k_fp4_data.data_ptr()),
            ctypes.c_void_p(self.k_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.k_fp4_pscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_data.data_ptr()),
            ctypes.c_void_p(self.v_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_pscale.data_ptr()),
            ctypes.c_void_p(self.k_fp8_data.data_ptr()),
            ctypes.c_void_p(self.k_fp8_scale.data_ptr()),
            ctypes.c_void_p(self.v_fp8_data.data_ptr()),
            ctypes.c_void_p(self.v_fp8_scale.data_ptr()),
            ctypes.c_void_p(workspace_o.data_ptr()),
            ctypes.c_void_p(workspace_ml.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            lse_ptr,
            self.batch_size,
            self.num_q_heads,
            self.num_kv_heads,
            self.max_pages_per_seq,
            num_splits,
            float(softmax_scale),
            int(self.policy.apply_hadamard_k),
            int(self.policy.apply_hadamard_v),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"sm89_paged_decode_attention_lse_bf16 failed with CUDA error {rc}")
        if return_lse:
            assert lse_out is not None
            return out, lse_out
        return out

    def chunk_prefill_attention(
        self,
        q_bf16: torch.Tensor,
        workspace_o: torch.Tensor | None = None,
        workspace_ml: torch.Tensor | None = None,
        num_splits: int | None = None,
        causal: bool = True,
        softmax_scale: float | None = None,
        out: torch.Tensor | None = None,
        lse_out: torch.Tensor | None = None,
        return_lse: bool = False,
        page_max_scores: torch.Tensor | None = None,
        sync_metadata: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Execute Phase 4 Tile-Q SM89 FP8 Tensor-Core paged chunked-prefill attention.

        Accepts `q_bf16` of shape `[batch_size, q_len, num_q_heads, 128]` (or `[q_len, num_q_heads, 128]`
        when `batch_size == 1`), reading each compressed 16-token KV page once per 16-32 query tokens.
        """
        squeeze_batch = False
        if q_bf16.ndim == 3 and self.batch_size == 1:
            q_in = q_bf16.unsqueeze(0)
            squeeze_batch = True
        elif q_bf16.ndim == 4:
            q_in = q_bf16
        else:
            raise ValueError(f"Expected 3D or 4D BF16 query tensor, got shape {tuple(q_bf16.shape)}")

        if q_in.dtype != torch.bfloat16 or q_in.shape[0] != self.batch_size or q_in.shape[2:] != (self.num_q_heads, HEAD_DIM):
            raise ValueError(
                f"Expected BF16 query of shape ({self.batch_size}, Q, {self.num_q_heads}, {HEAD_DIM}), "
                f"got {q_in.dtype} {tuple(q_in.shape)}"
            )
        q_len = int(q_in.shape[1])
        if sync_metadata:
            bt_gpu, sl_gpu = self.sync_metadata_to_gpu()
        else:
            bt_gpu, sl_gpu = self._bt_gpu, self._seqlens_gpu

        max_pages_active = max(1, max((sl + PAGE_SIZE - 1) // PAGE_SIZE for sl in self.seq_lens))
        max_ws_splits = int(workspace_o.shape[2]) if workspace_o is not None else 32
        if num_splits is None:
            num_splits = self.recommend_tile_q_splits(q_len, max_pages_active, max_ws_splits=max_ws_splits)
        else:
            num_splits = max(1, num_splits)

        if num_splits > 1:
            req_toks = self.batch_size * q_len
            if workspace_o is None or workspace_o.shape[0] < req_toks or workspace_o.shape[2] < num_splits:
                workspace_o = torch.empty(
                    (req_toks, self.num_q_heads, num_splits, HEAD_DIM), dtype=torch.float32, device=self.device
                )
                workspace_ml = torch.empty(
                    (req_toks, self.num_q_heads, num_splits, 2), dtype=torch.float32, device=self.device
                )
            assert workspace_ml is not None
            ws_o_ptr = ctypes.c_void_p(workspace_o.data_ptr())
            ws_ml_ptr = ctypes.c_void_p(workspace_ml.data_ptr())
        else:
            ws_o_ptr = ctypes.c_void_p(0)
            ws_ml_ptr = ctypes.c_void_p(0)

        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(HEAD_DIM)

        q_c = q_in if q_in.is_contiguous() else q_in.contiguous()
        if out is None:
            out_4d = torch.empty_like(q_c)
        else:
            out_4d = out.unsqueeze(0) if (squeeze_batch and out.ndim == 3) else out

        if return_lse and lse_out is None:
            lse_3d = torch.empty((self.batch_size, q_len, self.num_q_heads), dtype=torch.float32, device=self.device)
        elif lse_out is not None:
            lse_3d = lse_out.unsqueeze(0) if (squeeze_batch and lse_out.ndim == 2) else lse_out
        else:
            lse_3d = None

        if page_max_scores is not None:
            if page_max_scores.dtype != torch.float32 or page_max_scores.numel() < self.batch_size * self.max_pages_per_seq:
                raise ValueError(
                    f"page_max_scores must be float32 of size >= ({self.batch_size}, {self.max_pages_per_seq})"
                )
            ps_ptr = ctypes.c_void_p(page_max_scores.data_ptr())
        else:
            ps_ptr = ctypes.c_void_p(0)

        qs_ptr = ctypes.c_void_p(self.q_smooth.data_ptr()) if self.q_smooth is not None else ctypes.c_void_p(0)
        lse_ptr = ctypes.c_void_p(lse_3d.data_ptr()) if lse_3d is not None else ctypes.c_void_p(0)
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)

        rc = get_lib().sm89_paged_chunk_prefill_fp4_bf16(
            ctypes.c_void_p(q_c.data_ptr()),
            qs_ptr,
            ctypes.c_void_p(bt_gpu.data_ptr()),
            ctypes.c_void_p(sl_gpu.data_ptr()),
            ctypes.c_void_p(self.k_fp4_data.data_ptr()),
            ctypes.c_void_p(self.k_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.k_fp4_pscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_data.data_ptr()),
            ctypes.c_void_p(self.v_fp4_mscale.data_ptr()),
            ctypes.c_void_p(self.v_fp4_pscale.data_ptr()),
            ctypes.c_void_p(self.k_fp8_data.data_ptr()),
            ctypes.c_void_p(self.k_fp8_scale.data_ptr()),
            ctypes.c_void_p(self.v_fp8_data.data_ptr()),
            ctypes.c_void_p(self.v_fp8_scale.data_ptr()),
            ws_o_ptr,
            ws_ml_ptr,
            ctypes.c_void_p(out_4d.data_ptr()),
            lse_ptr,
            ps_ptr,
            self.batch_size,
            q_len,
            self.num_q_heads,
            self.num_kv_heads,
            self.max_pages_per_seq,
            int(num_splits),
            int(bool(causal)),
            float(softmax_scale),
            int(self.policy.apply_hadamard_k),
            int(self.policy.apply_hadamard_v),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"sm89_paged_chunk_prefill_fp4_bf16 failed with CUDA error {rc}")

        ret_out = out_4d.squeeze(0) if squeeze_batch else out_4d
        if return_lse:
            assert lse_3d is not None
            ret_lse = lse_3d.squeeze(0) if squeeze_batch else lse_3d
            return ret_out, ret_lse
        return ret_out

    def active_kv_bytes(self, batch_idx: int = 0) -> int:
        total = 0
        for vpt in self.vpt_tables[batch_idx]:
            if vpt & VPT_TIER_FP8_BIT:
                total += self.num_kv_heads * FP8_WIRE_BYTES_PER_PAGE_HEAD
            else:
                total += self.num_kv_heads * FP4_WIRE_BYTES_PER_PAGE_HEAD
        return total

    def total_batch_active_kv_bytes(self) -> int:
        return sum(self.active_kv_bytes(b) for b in range(self.batch_size))

    def tier_page_counts(self, batch_idx: int = 0) -> tuple[int, int]:
        fp4_n = sum(1 for v in self.vpt_tables[batch_idx] if not (v & VPT_TIER_FP8_BIT))
        fp8_n = sum(1 for v in self.vpt_tables[batch_idx] if (v & VPT_TIER_FP8_BIT))
        return fp4_n, fp8_n

    def pack_pd_wire_gpu(self, batch_idx: int = 0, out_buf: torch.Tensor | None = None) -> tuple[list[bool], list[int], torch.Tensor]:
        table = self.vpt_tables[batch_idx]
        num_pages = len(table)
        tier_flags: list[bool] = []
        offsets: list[int] = []
        cur_off = 0
        for vpt in table:
            is8 = bool(vpt & VPT_TIER_FP8_BIT)
            tier_flags.append(is8)
            offsets.append(cur_off)
            cur_off += self.num_kv_heads * (FP8_WIRE_BYTES_PER_PAGE_HEAD if is8 else FP4_WIRE_BYTES_PER_PAGE_HEAD)

        if out_buf is None:
            wire_gpu = torch.empty((cur_off,), dtype=torch.uint8, device=self.device)
        else:
            wire_gpu = out_buf[:cur_off]

        if num_pages > 0:
            src_vpt_gpu = torch.tensor(table, dtype=torch.int32, device=self.device)
            off_gpu = torch.tensor(offsets, dtype=torch.int64, device=self.device)
            stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            rc = get_lib().sm89_pd_pack_pages(
                ctypes.c_void_p(src_vpt_gpu.data_ptr()),
                ctypes.c_void_p(off_gpu.data_ptr()),
                ctypes.c_void_p(self.k_fp4_data.data_ptr()),
                ctypes.c_void_p(self.k_fp4_mscale.data_ptr()),
                ctypes.c_void_p(self.k_fp4_pscale.data_ptr()),
                ctypes.c_void_p(self.v_fp4_data.data_ptr()),
                ctypes.c_void_p(self.v_fp4_mscale.data_ptr()),
                ctypes.c_void_p(self.v_fp4_pscale.data_ptr()),
                ctypes.c_void_p(self.k_fp8_data.data_ptr()),
                ctypes.c_void_p(self.k_fp8_scale.data_ptr()),
                ctypes.c_void_p(self.v_fp8_data.data_ptr()),
                ctypes.c_void_p(self.v_fp8_scale.data_ptr()),
                ctypes.c_void_p(wire_gpu.data_ptr()),
                num_pages,
                self.num_kv_heads,
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"sm89_pd_pack_pages failed with CUDA error {rc}")
        return tier_flags, offsets, wire_gpu

    def unpack_pd_wire_gpu(
        self,
        seq_len: int,
        tier_flags: list[bool],
        offsets: list[int],
        wire_gpu: torch.Tensor,
        batch_idx: int = 0,
    ) -> None:
        for old_vpt in self.vpt_tables[batch_idx]:
            self._free_vpt_page(old_vpt)
        new_table = [self._alloc_vpt_page(is8) for is8 in tier_flags]
        self.vpt_tables[batch_idx] = new_table
        self.seq_lens[batch_idx] = seq_len
        self._bt_gpu_dirty = True

        num_pages = len(new_table)
        if num_pages > 0:
            dst_vpt_gpu = torch.tensor(new_table, dtype=torch.int32, device=self.device)
            off_gpu = torch.tensor(offsets, dtype=torch.int64, device=self.device)
            stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
            rc = get_lib().sm89_pd_unpack_pages(
                ctypes.c_void_p(wire_gpu.data_ptr()),
                ctypes.c_void_p(dst_vpt_gpu.data_ptr()),
                ctypes.c_void_p(off_gpu.data_ptr()),
                ctypes.c_void_p(self.k_fp4_data.data_ptr()),
                ctypes.c_void_p(self.k_fp4_mscale.data_ptr()),
                ctypes.c_void_p(self.k_fp4_pscale.data_ptr()),
                ctypes.c_void_p(self.v_fp4_data.data_ptr()),
                ctypes.c_void_p(self.v_fp4_mscale.data_ptr()),
                ctypes.c_void_p(self.v_fp4_pscale.data_ptr()),
                ctypes.c_void_p(self.k_fp8_data.data_ptr()),
                ctypes.c_void_p(self.k_fp8_scale.data_ptr()),
                ctypes.c_void_p(self.v_fp8_data.data_ptr()),
                ctypes.c_void_p(self.v_fp8_scale.data_ptr()),
                num_pages,
                self.num_kv_heads,
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"sm89_pd_unpack_pages failed with CUDA error {rc}")


class AllotropeDecodeGraphRunner:
    """Zero-launch-tax torch.cuda.CUDAGraph wrapper across all layers of AllotropeMixedPrecisionKVCache.

    Because PagedMixedPrecisionKVLayer updates `_bt_gpu` and `_seqlens_gpu` in-place via `.copy_()`,
    a single captured graph remains valid across arbitrary streaming decode steps and live FP8->FP4
    page demotions without graph recapture.
    """

    def __init__(
        self,
        cache: "AllotropeMixedPrecisionKVCache",
        num_splits: int | None = None,
        softmax_scale: float | None = None,
    ) -> None:
        self.cache = cache
        self.device = cache.device
        for layer in cache.layers:
            layer.sync_metadata_to_gpu()

        if num_splits is None:
            max_pages_active = max(1, max((sl + PAGE_SIZE - 1) // PAGE_SIZE for sl in cache.layers[0].seq_lens))
            self.num_splits = cache.layers[0].recommend_num_splits(max_pages_active, cache.max_splits)
        else:
            self.num_splits = max(1, min(num_splits, cache.max_splits))
        self.softmax_scale = softmax_scale if softmax_scale is not None else (1.0 / math.sqrt(HEAD_DIM))

        with torch.inference_mode(False), torch.no_grad():
            shape = (cache.batch_size, cache.num_q_heads, HEAD_DIM)
            self.static_q = torch.zeros(shape, dtype=torch.bfloat16, device=self.device)
            self.static_outs = [
                torch.empty(shape, dtype=torch.bfloat16, device=self.device)
                for _ in range(cache.num_layers)
            ]

            # Warmup on side stream before CUDAGraph capture (must run outside InferenceMode
            # so PyTorch's global CUDA RNG offset_extragraph_ tensor never becomes an InferenceTensor)
            capture_stream = torch.cuda.Stream(device=self.device)
            capture_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    for l_idx, layer in enumerate(cache.layers):
                        layer.decode_attention(
                            self.static_q,
                            cache.workspace_o,
                            cache.workspace_ml,
                            num_splits=self.num_splits,
                            softmax_scale=self.softmax_scale,
                            out=self.static_outs[l_idx],
                            sync_metadata=False,
                        )
            torch.cuda.current_stream(self.device).wait_stream(capture_stream)

            self._graph_pool = torch.cuda.graph_pool_handle()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, pool=self._graph_pool, stream=capture_stream):
                for l_idx, layer in enumerate(cache.layers):
                    layer.decode_attention(
                        self.static_q,
                        cache.workspace_o,
                        cache.workspace_ml,
                        num_splits=self.num_splits,
                        softmax_scale=self.softmax_scale,
                        out=self.static_outs[l_idx],
                        sync_metadata=False,
                    )
            torch.cuda.synchronize(self.device)

    def replay(self, q_bf16: torch.Tensor | None = None, sync_metadata: bool = True) -> list[torch.Tensor]:
        if sync_metadata:
            for layer in self.cache.layers:
                layer.sync_metadata_to_gpu()
        if q_bf16 is not None:
            self.static_q.copy_(q_bf16)
        self.graph.replay()
        return self.static_outs


class AllotropeMixedPrecisionKVCache:
    """Multi-layer Allotrope mixed-precision paged KV cache for 28-layer Qwen3 & GQA LLMs."""

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        num_q_heads: int,
        policy: PolicyName | KVPolicyConfig,
        max_seq_len: int,
        batch_size: int = 1,
        k_norm_weights: list[torch.Tensor] | None = None,
        max_splits: int = 64,
        device: torch.device | str = "cuda",
        shuffle_pages: bool = False,
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.num_q_heads = num_q_heads
        self.policy = KVPolicyConfig.from_name(policy) if isinstance(policy, str) else policy
        self.max_seq_len = max_seq_len
        self.batch_size = batch_size
        self.max_splits = max_splits
        self.device = torch.device(device)

        self.layers: list[PagedMixedPrecisionKVLayer] = []
        for layer_idx in range(num_layers):
            qs, ksi = (None, None)
            if k_norm_weights is not None and self.policy.use_k_smooth:
                qs, ksi = compute_rope_commutative_k_smoother(
                    k_norm_weights[layer_idx], alpha=self.policy.smooth_alpha
                )
            self.layers.append(
                PagedMixedPrecisionKVLayer(
                    num_kv_heads=num_kv_heads,
                    num_q_heads=num_q_heads,
                    policy=self.policy,
                    max_seq_len=max_seq_len,
                    batch_size=batch_size,
                    q_smooth=qs,
                    k_smooth_inv=ksi,
                    device=self.device,
                    shuffle_pages=shuffle_pages,
                    seed=1000 + layer_idx,
                )
            )

        self.workspace_o = torch.empty(
            (batch_size, num_q_heads, max_splits, HEAD_DIM), dtype=torch.float32, device=self.device
        )
        self.workspace_ml = torch.empty(
            (batch_size, num_q_heads, max_splits, 2), dtype=torch.float32, device=self.device
        )
        self._chunk_ws_o: torch.Tensor | None = None
        self._chunk_ws_ml: torch.Tensor | None = None

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()

    def seq_len(self, batch_idx: int = 0) -> int:
        return self.layers[0].seq_lens[batch_idx]

    def total_active_kv_bytes(self, batch_idx: int = 0) -> int:
        return sum(layer.active_kv_bytes(batch_idx) for layer in self.layers)

    def total_batch_active_kv_bytes(self) -> int:
        return sum(layer.total_batch_active_kv_bytes() for layer in self.layers)

    def append_layer_kv(self, layer_idx: int, k_bf16: torch.Tensor, v_bf16: torch.Tensor, batch_idx: int = 0) -> None:
        self.layers[layer_idx].append_kv(k_bf16, v_bf16, batch_idx=batch_idx)

    def append_layer_batch_kv(self, layer_idx: int, k_bf16: torch.Tensor, v_bf16: torch.Tensor) -> None:
        """Append [batch_size, T, num_kv_heads, 128] or [batch_size, num_kv_heads, 128] across all batch items."""
        layer = self.layers[layer_idx]
        if k_bf16.ndim == 3:
            layer.append_decode_step_batch(k_bf16, v_bf16)
        elif k_bf16.ndim == 4 and k_bf16.shape[1] == 1:
            layer.append_decode_step_batch(k_bf16[:, 0], v_bf16[:, 0])
        elif k_bf16.ndim == 4:
            if k_bf16.shape[0] != self.batch_size:
                raise ValueError(f"Expected batch dim {self.batch_size}, got {k_bf16.shape[0]}")
            for b in range(self.batch_size):
                layer.append_kv(k_bf16[b], v_bf16[b], batch_idx=b)
        else:
            raise ValueError(f"Expected 3D or 4D K/V tensor, got shape {tuple(k_bf16.shape)}")

    def decode_layer(
        self,
        layer_idx: int,
        q_bf16: torch.Tensor,
        num_splits: int | None = None,
        softmax_scale: float | None = None,
        out: torch.Tensor | None = None,
        lse_out: torch.Tensor | None = None,
        return_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.layers[layer_idx].decode_attention(
            q_bf16,
            workspace_o=self.workspace_o,
            workspace_ml=self.workspace_ml,
            num_splits=num_splits,
            softmax_scale=softmax_scale,
            out=out,
            lse_out=lse_out,
            return_lse=return_lse,
        )

    def _ensure_chunk_workspace(self, req_toks: int, req_splits: int) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._chunk_ws_o is None
            or self._chunk_ws_ml is None
            or self._chunk_ws_o.shape[0] < req_toks
            or self._chunk_ws_o.shape[2] < req_splits
        ):
            alloc_toks = max(128, req_toks)
            alloc_splits = max(16, req_splits)
            self._chunk_ws_o = torch.empty(
                (alloc_toks, self.num_q_heads, alloc_splits, HEAD_DIM), dtype=torch.float32, device=self.device
            )
            self._chunk_ws_ml = torch.empty(
                (alloc_toks, self.num_q_heads, alloc_splits, 2), dtype=torch.float32, device=self.device
            )
        return self._chunk_ws_o, self._chunk_ws_ml

    def chunk_prefill_layer(
        self,
        layer_idx: int,
        q_bf16: torch.Tensor,
        num_splits: int | None = None,
        causal: bool = True,
        softmax_scale: float | None = None,
        out: torch.Tensor | None = None,
        lse_out: torch.Tensor | None = None,
        return_lse: bool = False,
        page_max_scores: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        layer = self.layers[layer_idx]
        q_len = int(q_bf16.shape[0]) if (q_bf16.ndim == 3 and self.batch_size == 1) else int(q_bf16.shape[1])
        max_pages_active = max(1, max((sl + PAGE_SIZE - 1) // PAGE_SIZE for sl in layer.seq_lens))
        splits = (
            layer.recommend_tile_q_splits(q_len, max_pages_active, max_ws_splits=32)
            if num_splits is None
            else max(1, num_splits)
        )
        ws_o, ws_ml = (None, None)
        if splits > 1:
            ws_o, ws_ml = self._ensure_chunk_workspace(self.batch_size * q_len, splits)
        return layer.chunk_prefill_attention(
            q_bf16,
            workspace_o=ws_o,
            workspace_ml=ws_ml,
            num_splits=splits,
            causal=causal,
            softmax_scale=softmax_scale,
            out=out,
            lse_out=lse_out,
            return_lse=return_lse,
            page_max_scores=page_max_scores,
        )

    def clear_all_focal_skip_pages(self, batch_idx: int = 0) -> None:
        for layer in self.layers:
            layer.clear_focal_skip_pages(batch_idx=batch_idx)

    def capture_decode_graph(
        self,
        num_splits: int | None = None,
        softmax_scale: float | None = None,
    ) -> AllotropeDecodeGraphRunner:
        return AllotropeDecodeGraphRunner(self, num_splits=num_splits, softmax_scale=softmax_scale)

    def prepare_for_drafting(self, max_draft_tokens: int, batch_idx: int = 0) -> None:
        for layer in self.layers:
            layer.prepare_for_drafting(max_draft_tokens=max_draft_tokens, batch_idx=batch_idx)
