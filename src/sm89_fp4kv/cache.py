"""Allotrope-style mixed-precision Virtual Page Table (VPT) KV cache & PD wire codec."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Literal

import torch

from .ctypes_lib import get_lib

VPT_TIER_FP8_BIT = 1 << 30
VPT_PHYS_MASK = (1 << 30) - 1

PAGE_SIZE = 16
HEAD_DIM = 128
FP4_PACKED_BYTES = 1024
FP4_MSCALE_BYTES = 128
FP4_WIRE_BYTES_PER_PAGE_HEAD = 2 * (FP4_PACKED_BYTES + FP4_MSCALE_BYTES + 4)  # 2312 B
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
        self._num_sms = torch.cuda.get_device_properties(self.device).multi_processor_count if self.device.type == "cuda" else 58
        self.max_pages_per_seq = (max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE

        if policy.all_fp8:
            max_fp8_pages = batch_size * self.max_pages_per_seq + 4
            max_fp4_pages = 1
        else:
            protected = policy.sink_fp8_pages + policy.recent_fp8_pages + 2
            max_fp8_pages = max(1, batch_size * min(self.max_pages_per_seq, protected))
            max_fp4_pages = max(1, batch_size * self.max_pages_per_seq + 4)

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
        # Pop from end in O(1)
        self._free_fp4: list[int] = list(reversed(fp4_order))
        self._free_fp8: list[int] = list(reversed(fp8_order))
        self.seq_lens: list[int] = [0] * self.batch_size
        self.vpt_tables: list[list[int]] = [[] for _ in range(self.batch_size)]
        self._bt_gpu_dirty = True
        self._bt_gpu = torch.zeros((self.batch_size, self.max_pages_per_seq), dtype=torch.int32, device=self.device)
        self._seqlens_gpu = torch.zeros((self.batch_size,), dtype=torch.int32, device=self.device)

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

    def _demote_page_in_place(self, batch_idx: int, logical_pg: int) -> None:
        vpt_old = self.vpt_tables[batch_idx][logical_pg]
        if not (vpt_old & VPT_TIER_FP8_BIT):
            return
        src_fp8_phys = vpt_old & VPT_PHYS_MASK
        dst_fp4_phys = self._alloc_vpt_page(want_fp8=False)

        src_t = torch.tensor([src_fp8_phys], dtype=torch.int32, device=self.device)
        dst_t = torch.tensor([dst_fp4_phys], dtype=torch.int32, device=self.device)
        lib = get_lib()
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = lib.sm89_demote_fp8_pages_to_fp4(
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
            1,
            self.num_kv_heads,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"sm89_demote_fp8_pages_to_fp4 failed with CUDA error {rc}")
        self._free_fp8.append(src_fp8_phys)
        self.vpt_tables[batch_idx][logical_pg] = dst_fp4_phys
        self._bt_gpu_dirty = True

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

        # First demote any existing full non-sink FP8 pages that will fall outside the new recent window,
        # returning their FP8 physical slots to _free_fp8 before allocating new recent FP8 pages.
        if not self.policy.all_fp8 and self.policy.recent_fp8_pages > 0:
            full_pages_before_new = cur_len // PAGE_SIZE
            recent_cutoff = target_pages - self.policy.recent_fp8_pages
            for pg_idx in range(self.policy.sink_fp8_pages, min(full_pages_before_new, recent_cutoff)):
                if table[pg_idx] & VPT_TIER_FP8_BIT:
                    self._demote_page_in_place(batch_idx, pg_idx)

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

        # Fast full-page path for page-aligned prefix chunks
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
                raise RuntimeError(f"sm89_write_kv_paged_bf16 (tokens) failed with CUDA error {rc}")

        self.seq_lens[batch_idx] = new_len
        # If a newly completed recent page just pushed an older page out of the recent window, demote now
        if not self.policy.all_fp8 and self.policy.recent_fp8_pages > 0:
            full_pages_now = new_len // PAGE_SIZE
            recent_cutoff = target_pages - self.policy.recent_fp8_pages
            for pg_idx in range(self.policy.sink_fp8_pages, min(full_pages_now, recent_cutoff)):
                if table[pg_idx] & VPT_TIER_FP8_BIT:
                    self._demote_page_in_place(batch_idx, pg_idx)

        self._bt_gpu_dirty = True

    def sync_metadata_to_gpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._bt_gpu_dirty:
            bt_host = torch.zeros((self.batch_size, self.max_pages_per_seq), dtype=torch.int32)
            for b, tbl in enumerate(self.vpt_tables):
                if tbl:
                    bt_host[b, : len(tbl)] = torch.tensor(tbl, dtype=torch.int32)
            self._bt_gpu = bt_host.to(device=self.device, dtype=torch.int32)
            self._seqlens_gpu = torch.tensor(self.seq_lens, dtype=torch.int32, device=self.device)
            self._bt_gpu_dirty = False
        return self._bt_gpu, self._seqlens_gpu

    def recommend_num_splits(self, max_pages_active: int, max_ws_splits: int) -> int:
        ctas_per_split = self.batch_size * self.num_kv_heads
        ctas_per_wave = 2 * self._num_sms  # 2 co-resident 4-warp CTAs per SM
        one_wave_splits = max(1, ctas_per_wave // ctas_per_split)
        two_wave_splits = max(1, (2 * ctas_per_wave) // ctas_per_split)
        # Keep >= 8 2-page tiles (16 pages = 256 tokens) per split when possible, avoiding partial tail waves
        if max_pages_active >= 3072 and two_wave_splits <= max_ws_splits:
            target = two_wave_splits
        elif max_pages_active <= 128:
            target = min(one_wave_splits, max(1, max_pages_active // 16))
        else:
            target = one_wave_splits
        return max(1, min(max_ws_splits, max_pages_active, target))

    def decode_attention(
        self,
        q_bf16: torch.Tensor,
        workspace_o: torch.Tensor,
        workspace_ml: torch.Tensor,
        num_splits: int | None = None,
        softmax_scale: float | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Execute SM89 FP8 Tensor-Core paged decode attention for query [batch, num_q_heads, 128]."""
        if q_bf16.dtype != torch.bfloat16 or q_bf16.shape != (self.batch_size, self.num_q_heads, HEAD_DIM):
            raise ValueError(
                f"Expected BF16 query of shape {(self.batch_size, self.num_q_heads, HEAD_DIM)}, "
                f"got {q_bf16.dtype} {tuple(q_bf16.shape)}"
            )
        bt_gpu, sl_gpu = self.sync_metadata_to_gpu()
        max_pages_active = max(1, max((sl + PAGE_SIZE - 1) // PAGE_SIZE for sl in self.seq_lens))
        max_ws_splits = workspace_o.shape[2]
        if num_splits is None:
            num_splits = self.recommend_num_splits(max_pages_active, max_ws_splits)
        else:
            num_splits = max(1, min(num_splits, max_ws_splits))

        if softmax_scale is None:
            softmax_scale = 1.0 / math.sqrt(HEAD_DIM)

        q_c = q_bf16 if q_bf16.is_contiguous() else q_bf16.contiguous()
        if out is None:
            out = torch.empty_like(q_c)
        qs_ptr = ctypes.c_void_p(self.q_smooth.data_ptr()) if self.q_smooth is not None else ctypes.c_void_p(0)
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)

        rc = get_lib().sm89_paged_decode_attention_bf16(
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
            raise RuntimeError(f"sm89_paged_decode_attention_bf16 failed with CUDA error {rc}")
        return out

    def active_kv_bytes(self, batch_idx: int = 0) -> int:
        total = 0
        for vpt in self.vpt_tables[batch_idx]:
            if vpt & VPT_TIER_FP8_BIT:
                total += self.num_kv_heads * FP8_WIRE_BYTES_PER_PAGE_HEAD
            else:
                total += self.num_kv_heads * FP4_WIRE_BYTES_PER_PAGE_HEAD
        return total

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


class AllotropeMixedPrecisionKVCache:
    """Multi-layer Allotrope mixed-precision paged KV cache for 28-layer Qwen3-1.7B & GQA LLMs."""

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

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()

    def seq_len(self, batch_idx: int = 0) -> int:
        return self.layers[0].seq_lens[batch_idx]

    def total_active_kv_bytes(self, batch_idx: int = 0) -> int:
        return sum(layer.active_kv_bytes(batch_idx) for layer in self.layers)

    def append_layer_kv(self, layer_idx: int, k_bf16: torch.Tensor, v_bf16: torch.Tensor, batch_idx: int = 0) -> None:
        self.layers[layer_idx].append_kv(k_bf16, v_bf16, batch_idx=batch_idx)

    def decode_layer(
        self,
        layer_idx: int,
        q_bf16: torch.Tensor,
        num_splits: int | None = None,
        softmax_scale: float | None = None,
    ) -> torch.Tensor:
        return self.layers[layer_idx].decode_attention(
            q_bf16,
            workspace_o=self.workspace_o,
            workspace_ml=self.workspace_ml,
            num_splits=num_splits,
            softmax_scale=softmax_scale,
        )
