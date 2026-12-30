"""Phase 2-3 Cross-Tier Host-Pinned Offloading, Dual-Mode Residual Bit-Planes, Zero-Sync CUDAGraph Drafting & Lossless Self-Speculative Decoding.

Provides:
1. Dynamic `/proc/meminfo` (`MemAvailable`) unswappable pinned-memory watermark enforcement;
2. `AsyncCompressedPageSwapPool`: Race-free dual-stream (`d2h_stream` / `h2d_stream` event-fenced)
   host-pinned DRAM tier for `3.54x` compressed Allotrope-SM89 KV pages (`~47 GB/s` BF16-equiv over PCIe Gen4);
3. `AllotropeFullModelDraftGraph`: Zero-host-sync 28-layer `torch.cuda.CUDAGraph` self-drafter with
   scratch-page capture isolation and temporary FP8 draft page pre-reservation (`T = 0` greedy & `T > 0` stochastic);
4. `SealedResidualHostVerifier`: Sealed-page dual-mode host-pinned residual bit-plane verifier keeping
   `16 sink + <= 48 recent` tokens in GPU BF16 (`0` PCIe bytes) and streaming only immutable sealed body
   residuals across PCIe (`voronoi_8bpe` at `8.00 bpe = 2.00x`, unlocking `128K` on `12 GiB` VRAM, or
   `bitexact_sentinel` at `~9.82 bpe = 1.63x` with `100.00%` bitwise IEEE BF16 reconstruction);
5. `DoubleBufferedHostKVVerifier` + `AdaptiveGammaController` + `run_cross_tier_lossless_decode`
   (supporting both `T = 0` exact greedy and `T > 0` exact speculative rejection sampling) +
   `verify_shared_prefix_branches` (`B >= 2` single-PCIe-sweep two-term Log-Sum-Exp shared-prefix verification).
"""

from __future__ import annotations

import ctypes
import gc
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch.nn.attention.bias import causal_lower_right

from .cache import (
    HEAD_DIM,
    PAGE_SIZE,
    RESIDUAL_FIXED_BYTES_PER_PAGE_HEAD,
    AllotropeMixedPrecisionKVCache,
)
from .ctypes_lib import get_lib

try:
    from vllm.vllm_flash_attn import flash_attn_varlen_func as _vllm_fa_varlen
except Exception:
    _vllm_fa_varlen = None

ResidualMode = Literal["voronoi_8bpe", "bitexact_sentinel"]


def get_mem_available_bytes() -> int:
    """Read live Linux/WSL2 MemAvailable in bytes from `/proc/meminfo`."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 16 * (1024**3)
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 16 * (1024**3)


def check_dynamic_pinned_watermark(
    requested_bytes: int,
    safety_reserve_gib: float = 8.0,
    max_fraction: float = 0.5,
) -> tuple[bool, int]:
    """Validate an unswappable `pin_memory` allocation against live `MemAvailable`.

    Enforces `requested_bytes <= min(max_fraction * MemAvailable, MemAvailable - safety_reserve_gib)`.
    Returns `(allowed, cap_bytes)`.
    """
    avail = get_mem_available_bytes()
    reserve = int(safety_reserve_gib * (1024**3))
    cap = max(0, min(int(avail * max_fraction), avail - reserve))
    return requested_bytes <= cap, cap


def rollback_allotrope_cache(
    cache: AllotropeMixedPrecisionKVCache,
    target_len: int,
    batch_idx: int = 0,
) -> None:
    """Roll back `AllotropeMixedPrecisionKVCache` sequence length to `target_len` with zero slab leaks."""
    if target_len < 0:
        raise ValueError(f"target_len must be >= 0, got {target_len}")
    target_pages = (target_len + PAGE_SIZE - 1) // PAGE_SIZE
    for layer in cache.layers:
        tbl = layer.vpt_tables[batch_idx]
        while len(tbl) > target_pages:
            layer._free_vpt_page(tbl.pop())
        layer.seq_lens[batch_idx] = target_len
        layer._bt_gpu_dirty = True


def assert_allotrope_page_conservation(cache: AllotropeMixedPrecisionKVCache) -> None:
    """Verify exact FP4 and FP8 slab page conservation across all layers."""
    for l_idx, layer in enumerate(cache.layers):
        fp4_used = sum(sum(1 for v in tbl if not (v & (1 << 30))) for tbl in layer.vpt_tables)
        fp8_used = sum(sum(1 for v in tbl if (v & (1 << 30))) for tbl in layer.vpt_tables)
        if fp4_used + len(layer._free_fp4) != layer.max_fp4_pages:
            raise AssertionError(
                f"Layer {l_idx} FP4 slab leak: used={fp4_used} free={len(layer._free_fp4)} max={layer.max_fp4_pages}"
            )
        if fp8_used + len(layer._free_fp8) != layer.max_fp8_pages:
            raise AssertionError(
                f"Layer {l_idx} FP8 slab leak: used={fp8_used} free={len(layer._free_fp8)} max={layer.max_fp8_pages}"
            )


def _filter_logits_probs(
    logits: torch.Tensor,
    temperature: float,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Convert `[..., vocab]` logits into normalized float32 probabilities with optional nucleus `top_p`."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    scaled = logits.float() / float(temperature)
    probs = torch.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sorted_probs, dim=-1)
        mask = (cum - sorted_probs) > float(top_p)
        sorted_probs = sorted_probs.masked_fill(mask, 0.0)
        denom = sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        sorted_probs = sorted_probs / denom
        filtered = torch.zeros_like(probs)
        filtered.scatter_(-1, sorted_idx, sorted_probs)
        return filtered
    return probs


def _causal_varlen_or_sdpa(
    q_bhtd: torch.Tensor,
    k_thd: torch.Tensor,
    v_thd: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Compute `[1, H_q, Q, D]` causal attention over `[L + Q, H_kv, D]` K/V without large dense masks."""
    q_len = int(q_bhtd.shape[2])
    kv_len = int(k_thd.shape[0])
    if _vllm_fa_varlen is not None and q_bhtd.is_cuda:
        q_thd = q_bhtd[0].transpose(0, 1).contiguous()
        cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=q_bhtd.device)
        cu_k = torch.tensor([0, kv_len], dtype=torch.int32, device=q_bhtd.device)
        fa_out = _vllm_fa_varlen(
            q=q_thd,
            k=k_thd,
            v=v_thd,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            max_seqlen_q=q_len,
            max_seqlen_k=kv_len,
            softmax_scale=softmax_scale,
            causal=True,
        )
        return fa_out.transpose(0, 1).unsqueeze(0)

    kv_k = k_thd.unsqueeze(0).transpose(1, 2)
    kv_v = v_thd.unsqueeze(0).transpose(1, 2)
    if q_len == 1:
        return F.scaled_dot_product_attention(q_bhtd, kv_k, kv_v, scale=softmax_scale, enable_gqa=True)
    return F.scaled_dot_product_attention(
        q_bhtd,
        kv_k,
        kv_v,
        attn_mask=causal_lower_right(q_len, kv_len),
        scale=softmax_scale,
        enable_gqa=True,
    )


def two_term_shared_prefix_attention(
    q_branches: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    k_branches: torch.Tensor,
    v_branches: torch.Tensor,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Merge shared-prefix `[L, H_kv, D]` and per-branch `[B, Q, H_kv, D]` attention via exact 2-term LSE.

    Reads the shared prefix `k_prefix` / `v_prefix` ONCE across all `B` branches (zero prefix KV duplication
    and `1x` PCIe read instead of `Bx`) and fuses online softmax denominators in FP32 to `<= 1` BF16 ULP.
    Returns `[B, Q, H_q, D]` BF16 outputs.
    """
    bsz, q_len, h_q, dim = q_branches.shape
    h_kv = k_branches.shape[2]
    prefix_len = int(k_prefix.shape[0])
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(dim)

    if _vllm_fa_varlen is not None and q_branches.is_cuda:
        q_flat = q_branches.reshape(bsz * q_len, h_q, dim).contiguous()
        cu_br = torch.arange(0, (bsz + 1) * q_len, q_len, dtype=torch.int32, device=q_branches.device)
        out_br, lse_br = _vllm_fa_varlen(
            q=q_flat,
            k=k_branches.reshape(bsz * q_len, h_kv, dim).contiguous(),
            v=v_branches.reshape(bsz * q_len, h_kv, dim).contiguous(),
            cu_seqlens_q=cu_br,
            cu_seqlens_k=cu_br,
            max_seqlen_q=q_len,
            max_seqlen_k=q_len,
            softmax_scale=softmax_scale,
            causal=True,
            return_softmax_lse=True,
        )
        if prefix_len <= 0:
            return out_br.view(bsz, q_len, h_q, dim)

        cu_q1 = torch.tensor([0, bsz * q_len], dtype=torch.int32, device=q_branches.device)
        cu_k1 = torch.tensor([0, prefix_len], dtype=torch.int32, device=q_branches.device)
        out_pre, lse_pre = _vllm_fa_varlen(
            q=q_flat,
            k=k_prefix,
            v=v_prefix,
            cu_seqlens_q=cu_q1,
            cu_seqlens_k=cu_k1,
            max_seqlen_q=bsz * q_len,
            max_seqlen_k=prefix_len,
            softmax_scale=softmax_scale,
            causal=False,
            return_softmax_lse=True,
        )

        l1 = (
            lse_pre.transpose(0, 1).unsqueeze(-1).float()
            if lse_pre.shape == (h_q, bsz * q_len)
            else lse_pre.unsqueeze(-1).float()
        )
        l2 = (
            lse_br.transpose(0, 1).unsqueeze(-1).float()
            if lse_br.shape == (h_q, bsz * q_len)
            else lse_br.unsqueeze(-1).float()
        )
        m = torch.maximum(l1, l2)
        w1 = torch.exp(l1 - m)
        w2 = torch.exp(l2 - m)
        merged = ((out_pre.float() * w1 + out_br.float() * w2) / (w1 + w2)).to(q_branches.dtype)
        return merged.view(bsz, q_len, h_q, dim)

    # Pure-PyTorch exact fallback (when vllm_flash_attn is absent)
    outs: list[torch.Tensor] = []
    for b in range(bsz):
        k_cat = torch.cat([k_prefix, k_branches[b]], dim=0) if prefix_len > 0 else k_branches[b]
        v_cat = torch.cat([v_prefix, v_branches[b]], dim=0) if prefix_len > 0 else v_branches[b]
        qb = q_branches[b].transpose(0, 1).unsqueeze(0)
        ob = _causal_varlen_or_sdpa(qb, k_cat, v_cat, softmax_scale)
        outs.append(ob[0].transpose(0, 1))
    return torch.stack(outs, dim=0)


@dataclass
class CompressedPrefixRecord:
    """Host-pinned `3.54x` compressed multi-layer KV snapshot."""

    seq_len: int
    tier_flags_per_layer: list[list[bool]]
    byte_offsets_per_layer: list[list[int]]
    pinned_payloads: list[torch.Tensor]
    ready_event: torch.cuda.Event

    @property
    def total_pinned_bytes(self) -> int:
        return sum(int(t.numel() * t.element_size()) for t in self.pinned_payloads)


class AsyncCompressedPageSwapPool:
    """Event-synchronized async host-pinned tier for `3.54x` compressed Allotrope-SM89 pages.

    Eliminates the `d2h_stream` compute-write race on pinned host memory by recording a
    compute-stream fence event after GPU page packing before launching async D2H DMA, and
    fencing `compute_stream` on `h2d_stream` completion before unpacking into remapped GPU pages.
    """

    def __init__(
        self,
        device: torch.device | str = "cuda:0",
        safety_reserve_gib: float = 8.0,
    ) -> None:
        self.device = torch.device(device)
        self.safety_reserve_gib = safety_reserve_gib
        self.d2h_stream = torch.cuda.Stream(device=self.device)
        self.h2d_stream = torch.cuda.Stream(device=self.device)
        self._records: dict[str, CompressedPrefixRecord] = {}

    @property
    def total_pinned_bytes(self) -> int:
        return sum(r.total_pinned_bytes for r in self._records.values())

    def evict_host_key(self, key: str) -> None:
        rec = self._records.pop(key, None)
        if rec is not None:
            rec.ready_event.synchronize()
            del rec

    def clear(self) -> None:
        for k in list(self._records.keys()):
            self.evict_host_key(k)
        gc.collect()

    @torch.inference_mode()
    def swap_out_async(
        self,
        key: str,
        cache: AllotropeMixedPrecisionKVCache,
        batch_idx: int = 0,
    ) -> CompressedPrefixRecord:
        """Pack active compressed pages on GPU and stream asynchronously into host-pinned DRAM."""
        comp_stream = torch.cuda.current_stream(self.device)
        seq_len = cache.seq_len(batch_idx)
        packed_gpu: list[tuple[list[bool], list[int], torch.Tensor]] = []
        req_bytes = 0
        for layer in cache.layers:
            tf, offs, wire_gpu = layer.pack_pd_wire_gpu(batch_idx)
            req_bytes += int(wire_gpu.numel() * wire_gpu.element_size())
            packed_gpu.append((tf, offs, wire_gpu))

        ok, cap = check_dynamic_pinned_watermark(
            self.total_pinned_bytes + req_bytes,
            safety_reserve_gib=self.safety_reserve_gib,
        )
        if not ok:
            raise MemoryError(
                f"Compressed swap-out ({self.total_pinned_bytes + req_bytes} B) exceeds live dynamic pinned cap ({cap} B)"
            )

        pack_done = torch.cuda.Event()
        pack_done.record(comp_stream)

        tier_flags_all: list[list[bool]] = []
        offsets_all: list[list[int]] = []
        pinned_payloads: list[torch.Tensor] = []

        for tf, offs, wire_gpu in packed_gpu:
            tier_flags_all.append(tf)
            offsets_all.append(offs)
            host_buf = torch.empty(wire_gpu.shape, dtype=wire_gpu.dtype, pin_memory=True)
            pinned_payloads.append(host_buf)

        d2h_done = torch.cuda.Event()
        with torch.cuda.stream(self.d2h_stream):
            self.d2h_stream.wait_event(pack_done)
            for idx, (_, _, wire_gpu) in enumerate(packed_gpu):
                pinned_payloads[idx].copy_(wire_gpu, non_blocking=True)
                wire_gpu.record_stream(self.d2h_stream)
            d2h_done.record(self.d2h_stream)

        rec = CompressedPrefixRecord(
            seq_len=seq_len,
            tier_flags_per_layer=tier_flags_all,
            byte_offsets_per_layer=offsets_all,
            pinned_payloads=pinned_payloads,
            ready_event=d2h_done,
        )
        self._records[key] = rec
        return rec

    @torch.inference_mode()
    def swap_in_pipelined(
        self,
        key: str,
        cache: AllotropeMixedPrecisionKVCache,
        batch_idx: int = 0,
    ) -> int:
        """Double-buffered async H2D reload + GPU scatter unpack into fresh physical VPT pages."""
        if key not in self._records:
            raise KeyError(f"Unknown compressed prefix key: {key!r}")
        rec = self._records[key]
        comp_stream = torch.cuda.current_stream(self.device)
        num_layers = len(cache.layers)
        if len(rec.pinned_payloads) != num_layers:
            raise ValueError(f"Layer count mismatch: record={len(rec.pinned_payloads)} vs cache={num_layers}")

        max_wire = max((int(t.numel()) for t in rec.pinned_payloads), default=0)
        staging = [torch.empty((max_wire,), dtype=torch.uint8, device=self.device) for _ in range(2)]
        h2d_events = [torch.cuda.Event() for _ in range(num_layers)]
        unpack_events = [torch.cuda.Event() for _ in range(2)]

        with torch.cuda.stream(self.h2d_stream):
            self.h2d_stream.wait_event(rec.ready_event)
            n0 = int(rec.pinned_payloads[0].numel())
            if n0 > 0:
                staging[0][:n0].copy_(rec.pinned_payloads[0], non_blocking=True)
            h2d_events[0].record(self.h2d_stream)

        for l_idx in range(num_layers):
            slot = l_idx & 1
            nxt_slot = (l_idx + 1) & 1
            if l_idx + 1 < num_layers:
                n_next = int(rec.pinned_payloads[l_idx + 1].numel())
                with torch.cuda.stream(self.h2d_stream):
                    if l_idx + 1 >= 2:
                        self.h2d_stream.wait_event(unpack_events[nxt_slot])
                    if n_next > 0:
                        staging[nxt_slot][:n_next].copy_(rec.pinned_payloads[l_idx + 1], non_blocking=True)
                    h2d_events[l_idx + 1].record(self.h2d_stream)

            comp_stream.wait_event(h2d_events[l_idx])
            n_cur = int(rec.pinned_payloads[l_idx].numel())
            cache.layers[l_idx].unpack_pd_wire_gpu(
                rec.seq_len,
                rec.tier_flags_per_layer[l_idx],
                rec.byte_offsets_per_layer[l_idx],
                staging[slot][:n_cur],
                batch_idx=batch_idx,
            )
            cache.layers[l_idx].sync_metadata_to_gpu()
            unpack_events[slot].record(comp_stream)

        return rec.seq_len


class AdaptiveGammaController:
    """EWMA online draft-horizon controller preventing over-drafting when acceptance drops."""

    def __init__(
        self,
        init_gamma: int = 8,
        min_gamma: int = 4,
        max_gamma: int = 16,
        ewma_beta: float = 0.35,
    ) -> None:
        if not (1 <= min_gamma <= init_gamma <= max_gamma):
            raise ValueError("Require 1 <= min_gamma <= init_gamma <= max_gamma")
        self.gamma = init_gamma
        self.min_gamma = min_gamma
        self.max_gamma = max_gamma
        self.ewma_beta = ewma_beta
        self.alpha_ewma = 0.85

    def current_gamma(self) -> int:
        return self.gamma

    def update(self, accepted_drafts: int, attempted_drafts: int) -> int:
        if attempted_drafts <= 0:
            return self.gamma
        obs_alpha = accepted_drafts / float(attempted_drafts)
        self.alpha_ewma = (1.0 - self.ewma_beta) * self.alpha_ewma + self.ewma_beta * obs_alpha
        if self.alpha_ewma >= 0.88:
            target = self.max_gamma
        elif self.alpha_ewma >= 0.76:
            target = min(self.max_gamma, max(self.min_gamma, 12))
        elif self.alpha_ewma >= 0.60:
            target = min(self.max_gamma, max(self.min_gamma, 8))
        else:
            target = self.min_gamma
        self.gamma = target
        return self.gamma


class AllotropeFullModelDraftGraph:
    """Zero-Host-Sync 28-Layer Full-Model `CUDAGraph` Self-Drafter (`batch_size == 1`).

    Captures all decoder layers (RMSNorm, QKV/QK-Norm, RoPE, Allotrope KV append, Allotrope SM89
    FP8-TC 4-bit Split-K paged attention, O-proj, SwiGLU MLP, final norm, and LM head + argmax)
    into a single CUDA Graph. Isolates warmup/capture writes onto a temporary scratch FP8 page so
    committed KV pages are never mutated during capture, and chains `gamma` speculative steps
    on GPU with zero host-device synchronization inside the draft loop.
    """

    def __init__(
        self,
        model: Any,
        cache: AllotropeMixedPrecisionKVCache,
        apply_rotary_fn: Any,
        max_gamma: int = 16,
        num_splits: int | None = None,
    ) -> None:
        if cache.batch_size != 1:
            raise ValueError(f"AllotropeFullModelDraftGraph requires cache.batch_size == 1, got {cache.batch_size}")
        self.model = model
        self.cache = cache
        self.apply_rotary_fn = apply_rotary_fn
        self.max_gamma = max_gamma
        self.device = cache.device

        vocab_size = int(model.lm_head.out_features)
        self.vocab_size = vocab_size

        if num_splits is None:
            active_est = max(cache.seq_len(0) + max_gamma, cache.max_seq_len)
            max_pages_est = max(1, (active_est + PAGE_SIZE - 1) // PAGE_SIZE)
            self.num_splits = cache.layers[0].recommend_num_splits(max_pages_est, cache.max_splits)
        else:
            self.num_splits = max(1, min(num_splits, cache.max_splits))

        with torch.inference_mode(False), torch.no_grad():
            self.static_token_id = torch.zeros((1, 1), dtype=torch.long, device=self.device)
            self.static_pos_id = torch.zeros((1, 1), dtype=torch.long, device=self.device)
            self.static_seq_len = torch.zeros((1,), dtype=torch.int32, device=self.device)
            self.static_logits = torch.empty((1, vocab_size), dtype=torch.bfloat16, device=self.device)
            self.static_next_token = torch.zeros((1, 1), dtype=torch.long, device=self.device)
            self.static_attn_outs = [
                torch.empty((1, cache.num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device)
                for _ in range(cache.num_layers)
            ]
            self.draft_tokens_gpu = torch.zeros((max_gamma,), dtype=torch.long, device=self.device)
            self._draft_probs_gpu: torch.Tensor | None = None

            self._graph_pool = torch.cuda.graph_pool_handle()
            self.graph = torch.cuda.CUDAGraph()
            self._capture_with_scratch_isolation()

    @torch.no_grad()
    def _forward_one_step_for_graph(self) -> None:
        base = self.model.model
        self.static_pos_id.copy_(self.static_seq_len.to(torch.long).view(1, 1))
        self.static_seq_len.add_(1)

        hidden_states = base.embed_tokens(self.static_token_id)
        cos, sin = base.rotary_emb(hidden_states, self.static_pos_id)

        for layer_idx, decoder_layer in enumerate(base.layers):
            residual = hidden_states
            normed = decoder_layer.input_layernorm(hidden_states)
            attn = decoder_layer.self_attn
            q = attn.q_norm(attn.q_proj(normed).view(1, 1, self.cache.num_q_heads, HEAD_DIM)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(normed).view(1, 1, self.cache.num_kv_heads, HEAD_DIM)).transpose(1, 2)
            v = attn.v_proj(normed).view(1, 1, self.cache.num_kv_heads, HEAD_DIM).transpose(1, 2)
            q, k = self.apply_rotary_fn(q, k, cos, sin)

            q_step = q[:, :, 0, :].contiguous()
            k_step = k[0].transpose(0, 1).unsqueeze(0).contiguous()
            v_step = v[0].transpose(0, 1).unsqueeze(0).contiguous()

            kv_layer = self.cache.layers[layer_idx]
            kv_layer.graph_append_and_decode(
                q_bf16=q_step,
                k_bf16=k_step,
                v_bf16=v_step,
                seq_lens_gpu=self.static_seq_len,
                workspace_o=self.cache.workspace_o,
                workspace_ml=self.cache.workspace_ml,
                num_splits=self.num_splits,
                softmax_scale=float(attn.scaling),
                out=self.static_attn_outs[layer_idx],
            )
            hidden_states = residual + attn.o_proj(self.static_attn_outs[layer_idx].view(1, 1, -1))
            hidden_states = hidden_states + decoder_layer.mlp(decoder_layer.post_attention_layernorm(hidden_states))

        logits = self.model.lm_head(base.norm(hidden_states))[:, 0, :]
        self.static_logits.copy_(logits)
        torch.argmax(self.static_logits, dim=-1, keepdim=True, out=self.static_next_token)
        # Self-feed greedy prediction on GPU so multi-step T=0 replay needs zero inter-step host involvement
        self.static_token_id.copy_(self.static_next_token)

    @torch.no_grad()
    def _capture_with_scratch_isolation(self) -> None:
        saved_len = self.cache.seq_len(0)
        scratch_pg_idx = (saved_len + PAGE_SIZE - 1) // PAGE_SIZE
        if scratch_pg_idx >= self.cache.layers[0].max_pages_per_seq:
            raise ValueError(
                f"Need at least 1 spare page beyond saved_len={saved_len} to isolate CUDAGraph capture"
            )
        capture_base_len = scratch_pg_idx * PAGE_SIZE

        # Allocate 1 temporary scratch FP8 page per layer at `scratch_pg_idx`
        scratch_vpts: list[int] = []
        for layer in self.cache.layers:
            layer.sync_metadata_to_gpu()
            svpt = layer._alloc_vpt_page(want_fp8=True)
            scratch_vpts.append(svpt)
            layer._bt_gpu[0, scratch_pg_idx] = int(svpt)

        torch.cuda.synchronize(self.device)
        capture_stream = torch.cuda.Stream(device=self.device)
        capture_stream.wait_stream(torch.cuda.current_stream(self.device))

        with torch.cuda.stream(capture_stream):
            for _ in range(3):
                self.static_seq_len.fill_(capture_base_len)
                self.static_token_id.zero_()
                self._forward_one_step_for_graph()

        torch.cuda.current_stream(self.device).wait_stream(capture_stream)
        self.static_seq_len.fill_(capture_base_len)
        self.static_token_id.zero_()

        with torch.cuda.graph(self.graph, pool=self._graph_pool, stream=capture_stream):
            self._forward_one_step_for_graph()

        torch.cuda.synchronize(self.device)

        # Free temporary scratch FP8 pages and restore exact `_bt_gpu` metadata
        for layer, svpt in zip(self.cache.layers, scratch_vpts):
            layer._free_vpt_page(svpt)
            layer._bt_gpu_dirty = True
            layer.sync_metadata_to_gpu()

    @torch.inference_mode()
    def draft_greedy(
        self,
        first_token_id: int,
        gamma: int,
        stop_ids: set[int] | None = None,
    ) -> list[int]:
        """Run `gamma` 28-layer CUDAGraph draft steps back-to-back with zero inter-step host sync."""
        if gamma <= 0:
            return []
        if gamma > self.max_gamma:
            raise ValueError(f"gamma={gamma} exceeds max_gamma={self.max_gamma}")
        base_len = self.cache.seq_len(0)
        self.cache.prepare_for_drafting(max_draft_tokens=gamma, batch_idx=0)
        self.static_seq_len.fill_(base_len)
        self.static_token_id.fill_(int(first_token_id))

        for step in range(gamma):
            self.graph.replay()
            self.draft_tokens_gpu[step].copy_(self.static_next_token[0, 0])

        # Single D2H read after all `gamma` full-model graph replays complete
        raw_toks = [int(t) for t in self.draft_tokens_gpu[:gamma].tolist()]
        for layer in self.cache.layers:
            layer.seq_lens[0] = base_len + gamma
            layer._bt_gpu_dirty = True

        if stop_ids:
            trimmed: list[int] = []
            for tok in raw_toks:
                trimmed.append(tok)
                if tok in stop_ids:
                    break
            return trimmed
        return raw_toks

    @torch.inference_mode()
    def draft_stochastic(
        self,
        first_token_id: int,
        gamma: int,
        temperature: float,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        stop_ids: set[int] | None = None,
    ) -> tuple[list[int], torch.Tensor]:
        """Run `gamma` 28-layer CUDAGraph stochastic draft steps (`T > 0`) without inter-step host sync."""
        if gamma <= 0:
            empty_p = torch.empty((0, self.vocab_size), dtype=torch.float32, device=self.device)
            return [], empty_p
        if gamma > self.max_gamma:
            raise ValueError(f"gamma={gamma} exceeds max_gamma={self.max_gamma}")
        if self._draft_probs_gpu is None or self._draft_probs_gpu.shape[0] < self.max_gamma:
            self._draft_probs_gpu = torch.empty(
                (self.max_gamma, self.vocab_size), dtype=torch.float32, device=self.device
            )

        base_len = self.cache.seq_len(0)
        self.cache.prepare_for_drafting(max_draft_tokens=gamma, batch_idx=0)
        self.static_seq_len.fill_(base_len)
        self.static_token_id.fill_(int(first_token_id))

        for step in range(gamma):
            self.graph.replay()
            probs = _filter_logits_probs(self.static_logits, temperature=temperature, top_p=top_p)
            self._draft_probs_gpu[step].copy_(probs[0])
            sampled = torch.multinomial(probs, num_samples=1, generator=generator)  # [1, 1] on GPU
            self.draft_tokens_gpu[step].copy_(sampled[0, 0])
            self.static_token_id.copy_(sampled)

        raw_toks = [int(t) for t in self.draft_tokens_gpu[:gamma].tolist()]
        for layer in self.cache.layers:
            layer.seq_lens[0] = base_len + gamma
            layer._bt_gpu_dirty = True

        if stop_ids:
            trimmed: list[int] = []
            for tok in raw_toks:
                trimmed.append(tok)
                if tok in stop_ids:
                    break
            return trimmed, self._draft_probs_gpu[: len(trimmed)]
        return raw_toks, self._draft_probs_gpu[:gamma]


class DoubleBufferedHostKVVerifier:
    """Layer-pipelined 2-stream async Host-Pinned exact BF16 KV verifier over PCIe (`16.0 bpe`)."""

    def __init__(
        self,
        num_layers: int,
        num_q_heads: int,
        num_kv_heads: int,
        max_seq_len: int,
        device: torch.device | str = "cuda:0",
        max_verify_q: int = 20,
        safety_reserve_gib: float = 8.0,
    ) -> None:
        self.num_layers = num_layers
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.device = torch.device(device)
        self.max_verify_q = max_verify_q

        req_bytes = num_layers * max_seq_len * 2 * num_kv_heads * HEAD_DIM * 2
        ok, cap = check_dynamic_pinned_watermark(req_bytes, safety_reserve_gib=safety_reserve_gib)
        if not ok:
            raise MemoryError(
                f"Host-pinned BF16 verifier pool ({req_bytes / (1024**3):.2f} GiB) exceeds dynamic cap ({cap / (1024**3):.2f} GiB)"
            )

        self.host_kv = [
            torch.empty((max_seq_len, 2, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, pin_memory=True)
            for _ in range(num_layers)
        ]
        self.gpu_staging = [
            torch.empty((max_seq_len, 2, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device)
            for _ in range(2)
        ]
        self.gpu_new_kv = torch.empty(
            (num_layers, max_verify_q, 2, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device
        )
        self.h2d_stream = torch.cuda.Stream(device=self.device)
        self.d2h_stream = torch.cuda.Stream(device=self.device)
        self.h2d_events = [torch.cuda.Event() for _ in range(num_layers)]
        self.comp_events = [torch.cuda.Event() for _ in range(2)]
        self.d2h_done_event = torch.cuda.Event()
        self._d2h_inflight = False
        self.seq_len = 0
        self.total_h2d_bytes = 0
        self.total_d2h_bytes = 0

    def reset_stats(self) -> None:
        self.total_h2d_bytes = 0
        self.total_d2h_bytes = 0

    def reset(self) -> None:
        """Reset sequence length and DMA counters without reallocating pinned host buffers."""
        if self._d2h_inflight:
            self.d2h_stream.synchronize()
            self._d2h_inflight = False
        self.seq_len = 0
        self.reset_stats()

    @property
    def host_pinned_active_bytes(self) -> int:
        return self.num_layers * self.seq_len * 2 * self.num_kv_heads * HEAD_DIM * 2

    @property
    def effective_bits_per_elem(self) -> float:
        return 16.0

    @torch.inference_mode()
    def verify_forward_bf16(
        self,
        model: Any,
        token_ids: torch.Tensor,
        apply_rotary_fn: Any,
        commit_all: bool = False,
    ) -> torch.Tensor:
        """Stream exact BF16 KV across PCIe behind Q >= 1 projections/MLP and return [Q, vocab] logits."""
        comp_stream = torch.cuda.current_stream(self.device)
        if self._d2h_inflight:
            self.h2d_stream.wait_event(self.d2h_done_event)
            self._d2h_inflight = False

        L = self.seq_len
        Q = int(token_ids.shape[1])
        if Q > self.max_verify_q:
            raise ValueError(f"Q={Q} exceeds max_verify_q={self.max_verify_q}")
        base = model.model

        if L > 0:
            with torch.cuda.stream(self.h2d_stream):
                self.gpu_staging[0][:L].copy_(self.host_kv[0][:L], non_blocking=True)
                self.h2d_events[0].record(self.h2d_stream)
            self.total_h2d_bytes += L * 2 * self.num_kv_heads * HEAD_DIM * 2

        hidden_states = base.embed_tokens(token_ids)
        position_ids = torch.arange(L, L + Q, device=self.device, dtype=torch.long).unsqueeze(0)
        cos, sin = base.rotary_emb(hidden_states, position_ids)

        for l_idx, decoder_layer in enumerate(base.layers):
            slot = l_idx & 1
            nxt_slot = (l_idx + 1) & 1

            if l_idx + 1 < self.num_layers and L > 0:
                with torch.cuda.stream(self.h2d_stream):
                    if l_idx + 1 >= 2:
                        self.h2d_stream.wait_event(self.comp_events[nxt_slot])
                    self.gpu_staging[nxt_slot][:L].copy_(self.host_kv[l_idx + 1][:L], non_blocking=True)
                    self.h2d_events[l_idx + 1].record(self.h2d_stream)
                self.total_h2d_bytes += L * 2 * self.num_kv_heads * HEAD_DIM * 2

            residual = hidden_states
            normed = decoder_layer.input_layernorm(hidden_states)
            attn = decoder_layer.self_attn
            q = attn.q_norm(attn.q_proj(normed).view(1, Q, self.num_q_heads, HEAD_DIM)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(normed).view(1, Q, self.num_kv_heads, HEAD_DIM)).transpose(1, 2)
            v = attn.v_proj(normed).view(1, Q, self.num_kv_heads, HEAD_DIM).transpose(1, 2)
            q, k = apply_rotary_fn(q, k, cos, sin)

            new_kv = self.gpu_new_kv[l_idx, :Q]
            new_kv[:, 0].copy_(k[0].transpose(0, 1))
            new_kv[:, 1].copy_(v[0].transpose(0, 1))

            if L > 0:
                comp_stream.wait_event(self.h2d_events[l_idx])
            self.gpu_staging[slot][L : L + Q].copy_(new_kv)

            ao = _causal_varlen_or_sdpa(
                q,
                self.gpu_staging[slot][: L + Q, 0],
                self.gpu_staging[slot][: L + Q, 1],
                float(attn.scaling),
            )
            self.comp_events[slot].record(comp_stream)

            hidden_states = residual + attn.o_proj(ao.transpose(1, 2).reshape(1, Q, -1))
            hidden_states = hidden_states + decoder_layer.mlp(decoder_layer.post_attention_layernorm(hidden_states))

        logits = model.lm_head(base.norm(hidden_states))[0]
        if commit_all:
            self.commit_accepted_kv(Q)
        return logits

    @torch.inference_mode()
    def verify_shared_prefix_branches(
        self,
        model: Any,
        branch_token_ids: torch.Tensor,
        apply_rotary_fn: Any,
    ) -> torch.Tensor:
        """Verify `B` candidate branches `[B, Q]` against the shared prefix in ONE PCIe sweep (`[B, Q, vocab]`)."""
        comp_stream = torch.cuda.current_stream(self.device)
        if self._d2h_inflight:
            self.h2d_stream.wait_event(self.d2h_done_event)
            self._d2h_inflight = False

        L = self.seq_len
        bsz, Q = int(branch_token_ids.shape[0]), int(branch_token_ids.shape[1])
        base = model.model

        if L > 0:
            with torch.cuda.stream(self.h2d_stream):
                self.gpu_staging[0][:L].copy_(self.host_kv[0][:L], non_blocking=True)
                self.h2d_events[0].record(self.h2d_stream)
            self.total_h2d_bytes += L * 2 * self.num_kv_heads * HEAD_DIM * 2

        hidden_states = base.embed_tokens(branch_token_ids)
        position_ids = torch.arange(L, L + Q, device=self.device, dtype=torch.long).unsqueeze(0).expand(bsz, Q)
        cos, sin = base.rotary_emb(hidden_states, position_ids)

        for l_idx, decoder_layer in enumerate(base.layers):
            slot = l_idx & 1
            nxt_slot = (l_idx + 1) & 1

            if l_idx + 1 < self.num_layers and L > 0:
                with torch.cuda.stream(self.h2d_stream):
                    if l_idx + 1 >= 2:
                        self.h2d_stream.wait_event(self.comp_events[nxt_slot])
                    self.gpu_staging[nxt_slot][:L].copy_(self.host_kv[l_idx + 1][:L], non_blocking=True)
                    self.h2d_events[l_idx + 1].record(self.h2d_stream)
                self.total_h2d_bytes += L * 2 * self.num_kv_heads * HEAD_DIM * 2

            residual = hidden_states
            normed = decoder_layer.input_layernorm(hidden_states)
            attn = decoder_layer.self_attn
            q = attn.q_norm(attn.q_proj(normed).view(bsz, Q, self.num_q_heads, HEAD_DIM)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(normed).view(bsz, Q, self.num_kv_heads, HEAD_DIM)).transpose(1, 2)
            v = attn.v_proj(normed).view(bsz, Q, self.num_kv_heads, HEAD_DIM).transpose(1, 2)
            q, k = apply_rotary_fn(q, k, cos, sin)

            q_br = q.transpose(1, 2).contiguous()
            k_br = k.transpose(1, 2).contiguous()
            v_br = v.transpose(1, 2).contiguous()

            if L > 0:
                comp_stream.wait_event(self.h2d_events[l_idx])

            ao = two_term_shared_prefix_attention(
                q_branches=q_br,
                k_prefix=self.gpu_staging[slot][:L, 0],
                v_prefix=self.gpu_staging[slot][:L, 1],
                k_branches=k_br,
                v_branches=v_br,
                softmax_scale=float(attn.scaling),
            )
            self.comp_events[slot].record(comp_stream)

            hidden_states = residual + attn.o_proj(ao.reshape(bsz, Q, -1))
            hidden_states = hidden_states + decoder_layer.mlp(decoder_layer.post_attention_layernorm(hidden_states))

        return model.lm_head(base.norm(hidden_states))

    @torch.inference_mode()
    def commit_accepted_kv(
        self,
        num_accepted_kv: int,
        allotrope_cache: AllotropeMixedPrecisionKVCache | None = None,
    ) -> None:
        if num_accepted_kv <= 0:
            return
        if num_accepted_kv > self.max_verify_q:
            raise ValueError(f"num_accepted_kv={num_accepted_kv} exceeds max_verify_q={self.max_verify_q}")
        L = self.seq_len
        comp_stream = torch.cuda.current_stream(self.device)
        ready_ev = torch.cuda.Event()
        ready_ev.record(comp_stream)

        if allotrope_cache is not None:
            for l_idx in range(self.num_layers):
                allotrope_cache.append_layer_kv(
                    l_idx,
                    self.gpu_new_kv[l_idx, :num_accepted_kv, 0],
                    self.gpu_new_kv[l_idx, :num_accepted_kv, 1],
                    batch_idx=0,
                )

        with torch.cuda.stream(self.d2h_stream):
            self.d2h_stream.wait_event(ready_ev)
            for l_idx in range(self.num_layers):
                self.host_kv[l_idx][L : L + num_accepted_kv].copy_(
                    self.gpu_new_kv[l_idx, :num_accepted_kv], non_blocking=True
                )
            self.d2h_done_event.record(self.d2h_stream)
        self._d2h_inflight = True
        self.total_d2h_bytes += self.num_layers * num_accepted_kv * 2 * self.num_kv_heads * HEAD_DIM * 2
        self.seq_len = L + num_accepted_kv


class SealedResidualHostVerifier:
    """Phase 3.2 Dual-Mode Sealed-Page Host-Pinned Residual Bit-Plane Verifier (`voronoi_8bpe` & `bitexact_sentinel`).

    Architecture:
    - Keeps `16` Sink tokens + `<= 48` Recent/Tail tokens in exact GPU-resident BF16 (`~7 MiB` across 28 layers,
      requiring ZERO PCIe transfer during verification).
    - Seals full 16-token body pages once directly from exact BF16 (`0xFFFFu`) into `allotrope_cache` GPU FP4 slabs
      (eliminating `BF16 -> FP8 -> FP4` double quantization and partial-page dynamic rescale mismatch) +
      immutable Host-Pinned Residual slabs:
        * `mode="voronoi_8bpe"` (`8.00 bits/elem = 2.00x`, zero scale bytes): unlocks `128K` context on `12 GiB` VRAM
          with `7.00 GiB` host-pinned DRAM (`rel_L2 ~ 0.00017`, `~89%` `0-ULP` BF16).
        * `mode="bitexact_sentinel"` (`~9.82 bits/elem = 1.63x`, zero index bits): warp-ballot `-128` sentinel +
          packed `uint16_t` escapes yielding `100.00%` bitwise-identical IEEE BF16 reconstruction.
    """

    def __init__(
        self,
        allotrope_cache: AllotropeMixedPrecisionKVCache,
        mode: ResidualMode = "voronoi_8bpe",
        max_verify_q: int = 24,
        max_prefill_chunk: int = 8192,
        safety_reserve_gib: float = 8.0,
        max_escape_ratio: float = 0.24,
    ) -> None:
        if allotrope_cache.batch_size != 1:
            raise ValueError("SealedResidualHostVerifier currently targets single-sequence / shared-prefix batch_size=1")
        if allotrope_cache.policy.all_fp8 or allotrope_cache.policy.sink_fp8_pages != 1 or allotrope_cache.policy.recent_fp8_pages != 3:
            raise ValueError("SealedResidualHostVerifier requires dovetail_sm89 (1 sink page + 3 recent pages)")
        if mode not in ("voronoi_8bpe", "bitexact_sentinel"):
            raise ValueError(f"Unknown residual mode: {mode!r}")

        self.allotrope_cache = allotrope_cache
        self.mode: ResidualMode = mode
        self.num_layers = allotrope_cache.num_layers
        self.num_q_heads = allotrope_cache.num_q_heads
        self.num_kv_heads = allotrope_cache.num_kv_heads
        self.max_seq_len = allotrope_cache.max_seq_len
        self.device = allotrope_cache.device
        self.max_verify_q = max_verify_q
        self.max_prefill_chunk = max_prefill_chunk
        self.safety_reserve_gib = safety_reserve_gib

        self.max_total_pages = (self.max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        self.max_body_pages = max(1, self.max_total_pages)

        fixed_bytes_per_layer = self.max_body_pages * self.num_kv_heads * RESIDUAL_FIXED_BYTES_PER_PAGE_HEAD
        if mode == "voronoi_8bpe":
            req_pinned = self.num_layers * fixed_bytes_per_layer
        else:
            max_esc_per_layer = max(4096, int(self.max_body_pages * self.num_kv_heads * 4096 * max_escape_ratio))
            offs_bytes = (self.max_body_pages * self.num_kv_heads + 1) * 4
            req_pinned = self.num_layers * (fixed_bytes_per_layer + max_esc_per_layer * 2 + offs_bytes)

        ok, cap = check_dynamic_pinned_watermark(req_pinned, safety_reserve_gib=safety_reserve_gib)
        if not ok:
            raise MemoryError(
                f"Host-pinned residual pool ({req_pinned / (1024**3):.2f} GiB, mode={mode}) "
                f"exceeds live dynamic cap ({cap / (1024**3):.2f} GiB)"
            )

        # GPU-resident exact BF16 Sink (16 tok) + Recent (<= 48 tok) windows (~7 MiB across 28 layers -> 0 PCIe bytes!)
        self.gpu_sink_k = torch.zeros(
            (self.num_layers, PAGE_SIZE, self.num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device
        )
        self.gpu_sink_v = torch.zeros(
            (self.num_layers, PAGE_SIZE, self.num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device
        )
        self.gpu_recent_k = torch.zeros(
            (self.num_layers, 3 * PAGE_SIZE, self.num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device
        )
        self.gpu_recent_v = torch.zeros(
            (self.num_layers, 3 * PAGE_SIZE, self.num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device
        )

        # Double-buffered 2-layer GPU BF16 reconstruction staging + residual H2D staging
        max_stage_toks = self.max_seq_len + max(max_verify_q, min(max_prefill_chunk, self.max_seq_len))
        self.gpu_staging_k = [
            torch.empty((max_stage_toks, self.num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device)
            for _ in range(2)
        ]
        self.gpu_staging_v = [
            torch.empty((max_stage_toks, self.num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device)
            for _ in range(2)
        ]
        self.gpu_new_kv = torch.empty(
            (self.num_layers, max_verify_q, 2, self.num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=self.device
        )
        self._sealed_fp4_phys_gpu = torch.zeros(
            (self.num_layers, self.max_body_pages), dtype=torch.int32, device=self.device
        )

        if mode == "voronoi_8bpe":
            self.host_voronoi_u8: list[torch.Tensor] = [
                torch.empty(
                    (self.max_body_pages, self.num_kv_heads, RESIDUAL_FIXED_BYTES_PER_PAGE_HEAD),
                    dtype=torch.uint8,
                    pin_memory=True,
                )
                for _ in range(self.num_layers)
            ]
            self.gpu_res_u8 = [
                torch.empty(
                    (self.max_body_pages, self.num_kv_heads, RESIDUAL_FIXED_BYTES_PER_PAGE_HEAD),
                    dtype=torch.uint8,
                    device=self.device,
                )
                for _ in range(2)
            ]
            self.host_stream_i8: list[torch.Tensor] = []
            self.host_esc_offsets: list[torch.Tensor] = []
            self.host_escape_u16: list[torch.Tensor] = []
            self.gpu_res_i8: list[torch.Tensor] = []
            self.gpu_esc_offsets: list[torch.Tensor] = []
            self.gpu_esc_u16: list[torch.Tensor] = []
        else:
            max_esc_per_layer = max(4096, int(self.max_body_pages * self.num_kv_heads * 4096 * max_escape_ratio))
            self.host_voronoi_u8 = []
            self.gpu_res_u8 = []
            self.host_stream_i8 = [
                torch.empty(
                    (self.max_body_pages, self.num_kv_heads, RESIDUAL_FIXED_BYTES_PER_PAGE_HEAD),
                    dtype=torch.int8,
                    pin_memory=True,
                )
                for _ in range(self.num_layers)
            ]
            self.host_esc_offsets = [
                torch.zeros((self.max_body_pages * self.num_kv_heads + 1,), dtype=torch.int32, pin_memory=True)
                for _ in range(self.num_layers)
            ]
            self.host_escape_u16 = [
                torch.empty((max_esc_per_layer,), dtype=torch.int16, pin_memory=True)
                for _ in range(self.num_layers)
            ]
            self.gpu_res_i8 = [
                torch.empty(
                    (self.max_body_pages, self.num_kv_heads, RESIDUAL_FIXED_BYTES_PER_PAGE_HEAD),
                    dtype=torch.int8,
                    device=self.device,
                )
                for _ in range(2)
            ]
            self.gpu_esc_offsets = [
                torch.empty((self.max_body_pages * self.num_kv_heads + 1,), dtype=torch.int32, device=self.device)
                for _ in range(2)
            ]
            self.gpu_esc_u16 = [
                torch.empty((max_esc_per_layer,), dtype=torch.int16, device=self.device)
                for _ in range(2)
            ]

        self.h2d_stream = torch.cuda.Stream(device=self.device)
        self.d2h_stream = torch.cuda.Stream(device=self.device)
        self.h2d_events = [torch.cuda.Event() for _ in range(self.num_layers)]
        self.comp_events = [torch.cuda.Event() for _ in range(2)]
        self.d2h_done_event = torch.cuda.Event()
        self._d2h_inflight = False

        self.seq_len = 0
        self._num_sealed_pages = [0] * self.num_layers
        self._recent_lens = [0] * self.num_layers
        self._layer_total_escapes = [0] * self.num_layers
        self.total_h2d_bytes = 0
        self.total_d2h_bytes = 0

    def reset_stats(self) -> None:
        self.total_h2d_bytes = 0
        self.total_d2h_bytes = 0

    def reset(self) -> None:
        """Reset sequence state and Allotrope slabs without reallocating pinned host buffers."""
        if self._d2h_inflight:
            self.d2h_stream.synchronize()
            self._d2h_inflight = False
        self.allotrope_cache.reset()
        self.seq_len = 0
        self._num_sealed_pages = [0] * self.num_layers
        self._recent_lens = [0] * self.num_layers
        self._layer_total_escapes = [0] * self.num_layers
        for offs in self.host_esc_offsets:
            offs[0] = 0
        self.reset_stats()

    @property
    def num_sealed_body_pages(self) -> int:
        return self._num_sealed_pages[0] if self._num_sealed_pages else 0

    @property
    def host_pinned_active_bytes(self) -> int:
        n_pg = self.num_sealed_body_pages
        if n_pg <= 0:
            return 0
        fixed = self.num_layers * n_pg * self.num_kv_heads * RESIDUAL_FIXED_BYTES_PER_PAGE_HEAD
        if self.mode == "voronoi_8bpe":
            return fixed
        esc_bytes = sum(e * 2 for e in self._layer_total_escapes)
        offs_bytes = self.num_layers * (n_pg * self.num_kv_heads + 1) * 4
        return fixed + esc_bytes + offs_bytes

    @property
    def effective_bits_per_elem(self) -> float:
        n_pg = self.num_sealed_body_pages
        if n_pg <= 0:
            return 8.0 if self.mode == "voronoi_8bpe" else 9.82
        total_scalars = self.num_layers * n_pg * PAGE_SIZE * 2 * self.num_kv_heads * HEAD_DIM
        return (self.host_pinned_active_bytes * 8.0) / float(total_scalars)

    def _ensure_escape_capacity(self, l_idx: int, required_escapes: int) -> None:
        cur_host = self.host_escape_u16[l_idx]
        if required_escapes <= cur_host.numel():
            return
        new_cap = max(required_escapes, int(cur_host.numel() * 1.5))
        extra_bytes = (new_cap - cur_host.numel()) * 2
        ok, cap = check_dynamic_pinned_watermark(extra_bytes, safety_reserve_gib=self.safety_reserve_gib)
        if not ok:
            raise MemoryError(f"Escape slab growth ({extra_bytes} B) exceeds live pinned watermark ({cap} B)")
        if self._d2h_inflight:
            self.d2h_stream.synchronize()
            self._d2h_inflight = False
        grown_host = torch.empty((new_cap,), dtype=torch.int16, pin_memory=True)
        prev_n = self._layer_total_escapes[l_idx]
        if prev_n > 0:
            grown_host[:prev_n].copy_(cur_host[:prev_n])
        self.host_escape_u16[l_idx] = grown_host
        for s in range(2):
            if self.gpu_esc_u16[s].numel() < new_cap:
                self.gpu_esc_u16[s] = torch.empty((new_cap,), dtype=torch.int16, device=self.device)

    @torch.inference_mode()
    def _append_and_seal_layer(
        self,
        l_idx: int,
        L_before: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> int:
        """Append `[M, H_kv, 128]` exact BF16 K/V to layer `l_idx`, sealing any graduated 16-token body pages."""
        M = int(k_new.shape[0])
        if M <= 0:
            return 0
        L_new = L_before + M
        kv_layer = self.allotrope_cache.layers[l_idx]
        lib = get_lib()
        comp_stream = torch.cuda.current_stream(self.device)
        stream_ptr = ctypes.c_void_p(comp_stream.cuda_stream)

        # 1. Fill GPU-resident Sink page (tokens 0..15) if L_before < 16
        if L_before < PAGE_SIZE:
            take_sink = min(PAGE_SIZE - L_before, M)
            self.gpu_sink_k[l_idx, L_before : L_before + take_sink].copy_(k_new[:take_sink])
            self.gpu_sink_v[l_idx, L_before : L_before + take_sink].copy_(v_new[:take_sink])
            new_sink_len = min(PAGE_SIZE, L_new)
            kv_layer.write_fp8_window_from_bf16(
                start_logical_pg=0,
                k_bf16=self.gpu_sink_k[l_idx, :new_sink_len],
                v_bf16=self.gpu_sink_v[l_idx, :new_sink_len],
                new_total_seq_len=new_sink_len,
                batch_idx=0,
            )
            k_rem = k_new[take_sink:]
            v_rem = v_new[take_sink:]
        else:
            k_rem = k_new
            v_rem = v_new

        if int(k_rem.shape[0]) == 0:
            return 0

        # 2. Concatenate existing unsealed recent BF16 tail (<= 48 tok) with newly arrived tokens
        old_sealed = self._num_sealed_pages[l_idx]
        old_recent = self._recent_lens[l_idx]
        if old_recent > 0:
            u_k = torch.cat([self.gpu_recent_k[l_idx, :old_recent], k_rem], dim=0)
            u_v = torch.cat([self.gpu_recent_v[l_idx, :old_recent], v_rem], dim=0)
        else:
            u_k = k_rem.contiguous()
            u_v = v_rem.contiguous()

        new_total_pages = (L_new + PAGE_SIZE - 1) // PAGE_SIZE
        new_full_pages = L_new // PAGE_SIZE
        new_sealed_end_pg = max(1, min(new_full_pages, new_total_pages - 3))
        new_sealed = new_sealed_end_pg - 1
        pages_to_seal = new_sealed - old_sealed
        toks_to_seal = pages_to_seal * PAGE_SIZE
        d2h_bytes = 0

        # 3. Seal newly graduated full 16-token body pages once directly from BF16 -> GPU FP4 + Host Residual
        if pages_to_seal > 0:
            seal_k = u_k[:toks_to_seal].contiguous()
            seal_v = u_v[:toks_to_seal].contiguous()
            phys_fp4_gpu = kv_layer.seal_full_fp4_pages_from_bf16(
                start_logical_pg=1 + old_sealed,
                k_bf16=seal_k,
                v_bf16=seal_v,
                batch_idx=0,
            )
            self._sealed_fp4_phys_gpu[l_idx, old_sealed:new_sealed].copy_(phys_fp4_gpu)

            ks_ptr = (
                ctypes.c_void_p(kv_layer.k_smooth_inv.data_ptr())
                if kv_layer.k_smooth_inv is not None
                else ctypes.c_void_p(0)
            )
            qs_ptr = (
                ctypes.c_void_p(kv_layer.q_smooth.data_ptr())
                if kv_layer.q_smooth is not None
                else ctypes.c_void_p(0)
            )

            if self.mode == "voronoi_8bpe":
                tmp_u8 = torch.empty(
                    (pages_to_seal, self.num_kv_heads, RESIDUAL_FIXED_BYTES_PER_PAGE_HEAD),
                    dtype=torch.uint8,
                    device=self.device,
                )
                rc = lib.sm89_encode_voronoi_residual_pages(
                    ctypes.c_void_p(seal_k.data_ptr()),
                    ctypes.c_void_p(seal_v.data_ptr()),
                    ks_ptr,
                    ctypes.c_void_p(phys_fp4_gpu.data_ptr()),
                    ctypes.c_void_p(kv_layer.k_fp4_data.data_ptr()),
                    ctypes.c_void_p(kv_layer.k_fp4_mscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.k_fp4_pscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_data.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_mscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_pscale.data_ptr()),
                    ctypes.c_void_p(tmp_u8.data_ptr()),
                    pages_to_seal,
                    self.num_kv_heads,
                    int(kv_layer.policy.apply_hadamard_k),
                    int(kv_layer.policy.apply_hadamard_v),
                    stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"sm89_encode_voronoi_residual_pages failed with CUDA error {rc}")

                ev = torch.cuda.Event()
                ev.record(comp_stream)
                with torch.cuda.stream(self.d2h_stream):
                    self.d2h_stream.wait_event(ev)
                    self.host_voronoi_u8[l_idx][old_sealed:new_sealed].copy_(tmp_u8, non_blocking=True)
                    tmp_u8.record_stream(self.d2h_stream)
                d2h_bytes += int(tmp_u8.numel())
            else:
                batch_ph = pages_to_seal * self.num_kv_heads
                local_offs_gpu = torch.empty((batch_ph + 1,), dtype=torch.int32, device=self.device)
                rc = lib.sm89_count_bitexact_sentinel_escapes(
                    ctypes.c_void_p(seal_k.data_ptr()),
                    ctypes.c_void_p(seal_v.data_ptr()),
                    qs_ptr,
                    ctypes.c_void_p(phys_fp4_gpu.data_ptr()),
                    ctypes.c_void_p(kv_layer.k_fp4_data.data_ptr()),
                    ctypes.c_void_p(kv_layer.k_fp4_mscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.k_fp4_pscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_data.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_mscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_pscale.data_ptr()),
                    ctypes.c_void_p(local_offs_gpu.data_ptr()),
                    pages_to_seal,
                    self.num_kv_heads,
                    int(kv_layer.policy.apply_hadamard_k),
                    int(kv_layer.policy.apply_hadamard_v),
                    stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"sm89_count_bitexact_sentinel_escapes failed with CUDA error {rc}")

                batch_esc = int(local_offs_gpu[batch_ph].item())
                prev_esc = self._layer_total_escapes[l_idx]
                self._ensure_escape_capacity(l_idx, prev_esc + batch_esc)

                tmp_i8 = torch.empty(
                    (pages_to_seal, self.num_kv_heads, RESIDUAL_FIXED_BYTES_PER_PAGE_HEAD),
                    dtype=torch.int8,
                    device=self.device,
                )
                tmp_esc = torch.empty((max(1, batch_esc),), dtype=torch.int16, device=self.device)
                rc = lib.sm89_encode_bitexact_sentinel_pages(
                    ctypes.c_void_p(seal_k.data_ptr()),
                    ctypes.c_void_p(seal_v.data_ptr()),
                    qs_ptr,
                    ctypes.c_void_p(phys_fp4_gpu.data_ptr()),
                    ctypes.c_void_p(kv_layer.k_fp4_data.data_ptr()),
                    ctypes.c_void_p(kv_layer.k_fp4_mscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.k_fp4_pscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_data.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_mscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_pscale.data_ptr()),
                    ctypes.c_void_p(local_offs_gpu.data_ptr()),
                    ctypes.c_void_p(tmp_i8.data_ptr()),
                    ctypes.c_void_p(tmp_esc.data_ptr()),
                    pages_to_seal,
                    self.num_kv_heads,
                    int(kv_layer.policy.apply_hadamard_k),
                    int(kv_layer.policy.apply_hadamard_v),
                    stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"sm89_encode_bitexact_sentinel_pages failed with CUDA error {rc}")

                shifted_offs = local_offs_gpu[1:] + prev_esc
                ev = torch.cuda.Event()
                ev.record(comp_stream)
                ph_start = old_sealed * self.num_kv_heads
                ph_end = new_sealed * self.num_kv_heads
                with torch.cuda.stream(self.d2h_stream):
                    self.d2h_stream.wait_event(ev)
                    self.host_stream_i8[l_idx][old_sealed:new_sealed].copy_(tmp_i8, non_blocking=True)
                    self.host_esc_offsets[l_idx][ph_start + 1 : ph_end + 1].copy_(shifted_offs, non_blocking=True)
                    if batch_esc > 0:
                        self.host_escape_u16[l_idx][prev_esc : prev_esc + batch_esc].copy_(
                            tmp_esc[:batch_esc], non_blocking=True
                        )
                    tmp_i8.record_stream(self.d2h_stream)
                    shifted_offs.record_stream(self.d2h_stream)
                    tmp_esc.record_stream(self.d2h_stream)
                self._layer_total_escapes[l_idx] = prev_esc + batch_esc
                d2h_bytes += int(tmp_i8.numel()) + batch_ph * 4 + batch_esc * 2

            self._num_sealed_pages[l_idx] = new_sealed

        # 4. Update GPU-resident Recent BF16 window (<= 48 tok) and Allotrope's 3 FP8 recent pages
        rem_k = u_k[toks_to_seal:]
        rem_v = u_v[toks_to_seal:]
        new_recent = int(rem_k.shape[0])
        if new_recent > 3 * PAGE_SIZE:
            raise AssertionError(f"Recent window invariant violated: new_recent={new_recent} > 48")
        if new_recent > 0:
            self.gpu_recent_k[l_idx, :new_recent].copy_(rem_k)
            self.gpu_recent_v[l_idx, :new_recent].copy_(rem_v)
        kv_layer.write_fp8_window_from_bf16(
            start_logical_pg=1 + new_sealed,
            k_bf16=rem_k,
            v_bf16=rem_v,
            new_total_seq_len=L_new,
            batch_idx=0,
        )
        self._recent_lens[l_idx] = new_recent
        return d2h_bytes

    @torch.inference_mode()
    def append_batch_kv_all_layers(
        self,
        k_per_layer: list[torch.Tensor],
        v_per_layer: list[torch.Tensor],
    ) -> None:
        """Append `[M, H_kv, 128]` exact BF16 K/V across all layers (arbitrary M >= 1)."""
        if len(k_per_layer) != self.num_layers or len(v_per_layer) != self.num_layers:
            raise ValueError("k_per_layer / v_per_layer length mismatch")
        M = int(k_per_layer[0].shape[0])
        if M <= 0:
            return
        L_before = self.seq_len
        added_d2h = 0
        for l_idx in range(self.num_layers):
            added_d2h += self._append_and_seal_layer(l_idx, L_before, k_per_layer[l_idx], v_per_layer[l_idx])
        if added_d2h > 0:
            with torch.cuda.stream(self.d2h_stream):
                self.d2h_done_event.record(self.d2h_stream)
            self._d2h_inflight = True
            self.total_d2h_bytes += added_d2h
        self.seq_len = L_before + M

    def _enqueue_layer_h2d(self, l_idx: int, slot: int, wait_comp_slot: bool) -> int:
        n_pg = self._num_sealed_pages[l_idx]
        if n_pg <= 0:
            return 0
        with torch.cuda.stream(self.h2d_stream):
            if wait_comp_slot:
                self.h2d_stream.wait_event(self.comp_events[slot])
            if self.mode == "voronoi_8bpe":
                self.gpu_res_u8[slot][:n_pg].copy_(self.host_voronoi_u8[l_idx][:n_pg], non_blocking=True)
                n_bytes = n_pg * self.num_kv_heads * RESIDUAL_FIXED_BYTES_PER_PAGE_HEAD
            else:
                n_ph = n_pg * self.num_kv_heads
                n_esc = self._layer_total_escapes[l_idx]
                self.gpu_res_i8[slot][:n_pg].copy_(self.host_stream_i8[l_idx][:n_pg], non_blocking=True)
                self.gpu_esc_offsets[slot][: n_ph + 1].copy_(
                    self.host_esc_offsets[l_idx][: n_ph + 1], non_blocking=True
                )
                if n_esc > 0:
                    self.gpu_esc_u16[slot][:n_esc].copy_(self.host_escape_u16[l_idx][:n_esc], non_blocking=True)
                n_bytes = n_ph * RESIDUAL_FIXED_BYTES_PER_PAGE_HEAD + (n_ph + 1) * 4 + n_esc * 2
            self.h2d_events[l_idx].record(self.h2d_stream)
        return n_bytes

    def _assemble_prefix_kv_on_gpu(self, l_idx: int, slot: int, L: int) -> None:
        if L <= 0:
            return
        comp_stream = torch.cuda.current_stream(self.device)
        sk_buf = self.gpu_staging_k[slot]
        sv_buf = self.gpu_staging_v[slot]

        sink_len = min(L, PAGE_SIZE)
        sk_buf[:sink_len].copy_(self.gpu_sink_k[l_idx, :sink_len])
        sv_buf[:sink_len].copy_(self.gpu_sink_v[l_idx, :sink_len])

        n_pg = self._num_sealed_pages[l_idx]
        if n_pg > 0:
            comp_stream.wait_event(self.h2d_events[l_idx])
            kv_layer = self.allotrope_cache.layers[l_idx]
            lib = get_lib()
            stream_ptr = ctypes.c_void_p(comp_stream.cuda_stream)
            qs_ptr = (
                ctypes.c_void_p(kv_layer.q_smooth.data_ptr())
                if kv_layer.q_smooth is not None
                else ctypes.c_void_p(0)
            )
            body_end = PAGE_SIZE + n_pg * PAGE_SIZE
            k_body_out = sk_buf[PAGE_SIZE:body_end]
            v_body_out = sv_buf[PAGE_SIZE:body_end]
            phys_ptr = ctypes.c_void_p(self._sealed_fp4_phys_gpu[l_idx].data_ptr())

            if self.mode == "voronoi_8bpe":
                rc = lib.sm89_reconstruct_voronoi_residual_pages(
                    phys_ptr,
                    ctypes.c_void_p(kv_layer.k_fp4_data.data_ptr()),
                    ctypes.c_void_p(kv_layer.k_fp4_mscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.k_fp4_pscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_data.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_mscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_pscale.data_ptr()),
                    ctypes.c_void_p(self.gpu_res_u8[slot].data_ptr()),
                    qs_ptr,
                    ctypes.c_void_p(k_body_out.data_ptr()),
                    ctypes.c_void_p(v_body_out.data_ptr()),
                    n_pg,
                    self.num_kv_heads,
                    int(kv_layer.policy.apply_hadamard_k),
                    int(kv_layer.policy.apply_hadamard_v),
                    stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"sm89_reconstruct_voronoi_residual_pages failed with CUDA error {rc}")
            else:
                rc = lib.sm89_reconstruct_bitexact_sentinel_pages(
                    phys_ptr,
                    ctypes.c_void_p(kv_layer.k_fp4_data.data_ptr()),
                    ctypes.c_void_p(kv_layer.k_fp4_mscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.k_fp4_pscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_data.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_mscale.data_ptr()),
                    ctypes.c_void_p(kv_layer.v_fp4_pscale.data_ptr()),
                    ctypes.c_void_p(self.gpu_res_i8[slot].data_ptr()),
                    ctypes.c_void_p(self.gpu_esc_u16[slot].data_ptr()),
                    ctypes.c_void_p(self.gpu_esc_offsets[slot].data_ptr()),
                    qs_ptr,
                    ctypes.c_void_p(k_body_out.data_ptr()),
                    ctypes.c_void_p(v_body_out.data_ptr()),
                    n_pg,
                    self.num_kv_heads,
                    int(kv_layer.policy.apply_hadamard_k),
                    int(kv_layer.policy.apply_hadamard_v),
                    stream_ptr,
                )
                if rc != 0:
                    raise RuntimeError(f"sm89_reconstruct_bitexact_sentinel_pages failed with CUDA error {rc}")

        rec_len = self._recent_lens[l_idx]
        if rec_len > 0:
            rec_start = L - rec_len
            sk_buf[rec_start:L].copy_(self.gpu_recent_k[l_idx, :rec_len])
            sv_buf[rec_start:L].copy_(self.gpu_recent_v[l_idx, :rec_len])

    @torch.inference_mode()
    def prefill_layerwise_exact(
        self,
        model: Any,
        input_ids: torch.Tensor,
        apply_rotary_fn: Any,
        mlp_chunk_size: int = 4096,
    ) -> torch.Tensor:
        """Zero-H2D layer-by-layer exact BF16 causal prefill (`16K -> 128K` in `< 9 GiB` VRAM on `12 GiB` GPU).

        Propagates `[1, S, hidden]` layer-by-layer, reusing `self.gpu_staging_k[0]` / `self.gpu_staging_v[0]`
        for each layer's full `[S, H_kv, 128]` K/V, executing chunked causal FlashAttention + SwiGLU MLP, and
        sealing each layer's body pages once via async `d2h_stream` DMA (`0` PCIe H2D reads during prefill).
        Returns `[1, vocab]` logits for the final prefill token (`input_ids[:, -1]`).
        """
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"Expected input_ids of shape [1, S], got {tuple(input_ids.shape)}")
        seq_len = int(input_ids.shape[1])
        if seq_len <= 0 or seq_len > self.max_seq_len:
            raise ValueError(f"seq_len={seq_len} out of range (1..{self.max_seq_len})")

        self.reset()
        ids_gpu = input_ids.to(self.device)
        base = model.model

        hidden_states = base.embed_tokens(ids_gpu)
        position_ids = torch.arange(seq_len, device=self.device, dtype=torch.long).unsqueeze(0)
        cos, sin = base.rotary_emb(hidden_states, position_ids)
        del ids_gpu, position_ids

        sk = self.gpu_staging_k[0]
        sv = self.gpu_staging_v[0]
        added_d2h = 0

        for l_idx, decoder_layer in enumerate(base.layers):
            attn = decoder_layer.self_attn
            # 1. Populate full-layer K and V in `sk[:seq_len]` / `sv[:seq_len]` in `mlp_chunk_size` slices
            for s in range(0, seq_len, mlp_chunk_size):
                e = min(seq_len, s + mlp_chunk_size)
                c_len = e - s
                norm_sub = decoder_layer.input_layernorm(hidden_states[:, s:e, :])
                ks = attn.k_norm(attn.k_proj(norm_sub).view(1, c_len, self.num_kv_heads, HEAD_DIM)).transpose(1, 2)
                vs = attn.v_proj(norm_sub).view(1, c_len, self.num_kv_heads, HEAD_DIM).transpose(1, 2)
                # Dummy query slice for rotary helper compatibility
                _, ks = apply_rotary_fn(ks, ks, cos[:, s:e, :], sin[:, s:e, :])
                sk[s:e].copy_(ks[0].transpose(0, 1))
                sv[s:e].copy_(vs[0].transpose(0, 1))
                del norm_sub, ks, vs

            # 2. Chunked causal FlashAttention + O-proj + SwiGLU MLP updating `hidden_states` in-place
            for s in range(0, seq_len, mlp_chunk_size):
                e = min(seq_len, s + mlp_chunk_size)
                c_len = e - s
                sub_h = hidden_states[:, s:e, :]
                norm_sub = decoder_layer.input_layernorm(sub_h)
                qs = attn.q_norm(attn.q_proj(norm_sub).view(1, c_len, self.num_q_heads, HEAD_DIM)).transpose(1, 2)
                qs, _ = apply_rotary_fn(qs, qs[:, : self.num_kv_heads], cos[:, s:e, :], sin[:, s:e, :])
                ao = _causal_varlen_or_sdpa(qs, sk[:e], sv[:e], float(attn.scaling))
                attn_added = sub_h + attn.o_proj(ao.transpose(1, 2).reshape(1, c_len, -1))
                out_sub = attn_added + decoder_layer.mlp(decoder_layer.post_attention_layernorm(attn_added))
                hidden_states[:, s:e, :].copy_(out_sub)
                del norm_sub, qs, ao, attn_added, out_sub

            # 3. Seal layer `l_idx` directly from `sk[:seq_len]` / `sv[:seq_len]` into GPU FP4 + Host Residual
            added_d2h += self._append_and_seal_layer(l_idx, 0, sk[:seq_len], sv[:seq_len])

        if added_d2h > 0:
            with torch.cuda.stream(self.d2h_stream):
                self.d2h_done_event.record(self.d2h_stream)
            self.d2h_stream.synchronize()
            self._d2h_inflight = False
            self.total_d2h_bytes += added_d2h

        self.seq_len = seq_len
        last_logits = model.lm_head(base.norm(hidden_states[:, -1:, :]))[:, 0, :]
        return last_logits

    @torch.inference_mode()
    def prefill_chunked(
        self,
        model: Any,
        input_ids: torch.Tensor,
        apply_rotary_fn: Any,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        """Chunked causal prefill (`16K -> 128K`) streaming prior sealed residuals + sealing new pages per chunk.

        Returns `[1, vocab]` logits for the final prefill token (`input_ids[:, -1]`) without materializing
        full-sequence BF16 KV or full-sequence vocabulary logits in GPU VRAM.
        """
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"Expected input_ids of shape [1, S], got {tuple(input_ids.shape)}")
        total_toks = int(input_ids.shape[1])
        if total_toks <= 0:
            raise ValueError("input_ids must be non-empty")
        c_sz = min(chunk_size or self.max_prefill_chunk, self.max_prefill_chunk)
        comp_stream = torch.cuda.current_stream(self.device)
        base = model.model
        last_logits: torch.Tensor | None = None

        for c_off in range(0, total_toks, c_sz):
            if self._d2h_inflight:
                self.h2d_stream.wait_event(self.d2h_done_event)
                self._d2h_inflight = False

            chunk_ids = input_ids[:, c_off : min(total_toks, c_off + c_sz)].to(self.device)
            Q = int(chunk_ids.shape[1])
            L = self.seq_len

            if self._num_sealed_pages[0] > 0:
                self.total_h2d_bytes += self._enqueue_layer_h2d(0, slot=0, wait_comp_slot=False)

            hidden_states = base.embed_tokens(chunk_ids)
            position_ids = torch.arange(L, L + Q, device=self.device, dtype=torch.long).unsqueeze(0)
            cos, sin = base.rotary_emb(hidden_states, position_ids)

            added_d2h = 0
            for l_idx, decoder_layer in enumerate(base.layers):
                slot = l_idx & 1
                nxt_slot = (l_idx + 1) & 1

                if l_idx + 1 < self.num_layers and self._num_sealed_pages[l_idx + 1] > 0:
                    self.total_h2d_bytes += self._enqueue_layer_h2d(
                        l_idx + 1, slot=nxt_slot, wait_comp_slot=(l_idx + 1 >= 2)
                    )

                residual = hidden_states
                normed = decoder_layer.input_layernorm(hidden_states)
                attn = decoder_layer.self_attn
                q = attn.q_norm(attn.q_proj(normed).view(1, Q, self.num_q_heads, HEAD_DIM)).transpose(1, 2)
                k = attn.k_norm(attn.k_proj(normed).view(1, Q, self.num_kv_heads, HEAD_DIM)).transpose(1, 2)
                v = attn.v_proj(normed).view(1, Q, self.num_kv_heads, HEAD_DIM).transpose(1, 2)
                q, k = apply_rotary_fn(q, k, cos, sin)

                k_new = k[0].transpose(0, 1).contiguous()
                v_new = v[0].transpose(0, 1).contiguous()

                self._assemble_prefix_kv_on_gpu(l_idx, slot, L)
                self.gpu_staging_k[slot][L : L + Q].copy_(k_new)
                self.gpu_staging_v[slot][L : L + Q].copy_(v_new)

                ao = _causal_varlen_or_sdpa(
                    q,
                    self.gpu_staging_k[slot][: L + Q],
                    self.gpu_staging_v[slot][: L + Q],
                    float(attn.scaling),
                )
                added_d2h += self._append_and_seal_layer(l_idx, L, k_new, v_new)
                self.comp_events[slot].record(comp_stream)

                hidden_states = residual + attn.o_proj(ao.transpose(1, 2).reshape(1, Q, -1))
                hidden_states = hidden_states + decoder_layer.mlp(decoder_layer.post_attention_layernorm(hidden_states))

            if added_d2h > 0:
                with torch.cuda.stream(self.d2h_stream):
                    self.d2h_done_event.record(self.d2h_stream)
                self._d2h_inflight = True
                self.total_d2h_bytes += added_d2h
            self.seq_len = L + Q

            if c_off + Q >= total_toks:
                last_logits = model.lm_head(base.norm(hidden_states[:, -1:, :]))[:, 0, :]

        if self._d2h_inflight:
            self.d2h_stream.synchronize()
            self._d2h_inflight = False
        assert last_logits is not None
        return last_logits

    @torch.inference_mode()
    def verify_forward_bf16(
        self,
        model: Any,
        token_ids: torch.Tensor,
        apply_rotary_fn: Any,
        commit_all: bool = False,
    ) -> torch.Tensor:
        """Stream only sealed residual bit-planes across PCIe, reconstruct BF16 on GPU, and return `[Q, vocab]`."""
        comp_stream = torch.cuda.current_stream(self.device)
        if self._d2h_inflight:
            self.h2d_stream.wait_event(self.d2h_done_event)
            self._d2h_inflight = False

        L = self.seq_len
        Q = int(token_ids.shape[1])
        if Q > self.max_verify_q:
            raise ValueError(f"Q={Q} exceeds max_verify_q={self.max_verify_q}")
        base = model.model

        if self._num_sealed_pages[0] > 0:
            self.total_h2d_bytes += self._enqueue_layer_h2d(0, slot=0, wait_comp_slot=False)

        hidden_states = base.embed_tokens(token_ids)
        position_ids = torch.arange(L, L + Q, device=self.device, dtype=torch.long).unsqueeze(0)
        cos, sin = base.rotary_emb(hidden_states, position_ids)

        for l_idx, decoder_layer in enumerate(base.layers):
            slot = l_idx & 1
            nxt_slot = (l_idx + 1) & 1

            if l_idx + 1 < self.num_layers and self._num_sealed_pages[l_idx + 1] > 0:
                self.total_h2d_bytes += self._enqueue_layer_h2d(
                    l_idx + 1, slot=nxt_slot, wait_comp_slot=(l_idx + 1 >= 2)
                )

            residual = hidden_states
            normed = decoder_layer.input_layernorm(hidden_states)
            attn = decoder_layer.self_attn
            q = attn.q_norm(attn.q_proj(normed).view(1, Q, self.num_q_heads, HEAD_DIM)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(normed).view(1, Q, self.num_kv_heads, HEAD_DIM)).transpose(1, 2)
            v = attn.v_proj(normed).view(1, Q, self.num_kv_heads, HEAD_DIM).transpose(1, 2)
            q, k = apply_rotary_fn(q, k, cos, sin)

            k_new = k[0].transpose(0, 1)
            v_new = v[0].transpose(0, 1)
            self.gpu_new_kv[l_idx, :Q, 0].copy_(k_new)
            self.gpu_new_kv[l_idx, :Q, 1].copy_(v_new)

            self._assemble_prefix_kv_on_gpu(l_idx, slot, L)
            self.gpu_staging_k[slot][L : L + Q].copy_(self.gpu_new_kv[l_idx, :Q, 0])
            self.gpu_staging_v[slot][L : L + Q].copy_(self.gpu_new_kv[l_idx, :Q, 1])

            ao = _causal_varlen_or_sdpa(
                q,
                self.gpu_staging_k[slot][: L + Q],
                self.gpu_staging_v[slot][: L + Q],
                float(attn.scaling),
            )
            self.comp_events[slot].record(comp_stream)

            hidden_states = residual + attn.o_proj(ao.transpose(1, 2).reshape(1, Q, -1))
            hidden_states = hidden_states + decoder_layer.mlp(decoder_layer.post_attention_layernorm(hidden_states))

        logits = model.lm_head(base.norm(hidden_states))[0]
        if commit_all:
            self.commit_accepted_kv(Q)
        return logits

    @torch.inference_mode()
    def verify_shared_prefix_branches(
        self,
        model: Any,
        branch_token_ids: torch.Tensor,
        apply_rotary_fn: Any,
    ) -> torch.Tensor:
        """Verify `B` candidate branches `[B, Q]` against the shared prefix in ONE residual PCIe sweep (`[B, Q, vocab]`)."""
        comp_stream = torch.cuda.current_stream(self.device)
        if self._d2h_inflight:
            self.h2d_stream.wait_event(self.d2h_done_event)
            self._d2h_inflight = False

        L = self.seq_len
        bsz, Q = int(branch_token_ids.shape[0]), int(branch_token_ids.shape[1])
        base = model.model

        if self._num_sealed_pages[0] > 0:
            self.total_h2d_bytes += self._enqueue_layer_h2d(0, slot=0, wait_comp_slot=False)

        hidden_states = base.embed_tokens(branch_token_ids)
        position_ids = torch.arange(L, L + Q, device=self.device, dtype=torch.long).unsqueeze(0).expand(bsz, Q)
        cos, sin = base.rotary_emb(hidden_states, position_ids)

        for l_idx, decoder_layer in enumerate(base.layers):
            slot = l_idx & 1
            nxt_slot = (l_idx + 1) & 1

            if l_idx + 1 < self.num_layers and self._num_sealed_pages[l_idx + 1] > 0:
                self.total_h2d_bytes += self._enqueue_layer_h2d(
                    l_idx + 1, slot=nxt_slot, wait_comp_slot=(l_idx + 1 >= 2)
                )

            residual = hidden_states
            normed = decoder_layer.input_layernorm(hidden_states)
            attn = decoder_layer.self_attn
            q = attn.q_norm(attn.q_proj(normed).view(bsz, Q, self.num_q_heads, HEAD_DIM)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(normed).view(bsz, Q, self.num_kv_heads, HEAD_DIM)).transpose(1, 2)
            v = attn.v_proj(normed).view(bsz, Q, self.num_kv_heads, HEAD_DIM).transpose(1, 2)
            q, k = apply_rotary_fn(q, k, cos, sin)

            q_br = q.transpose(1, 2).contiguous()
            k_br = k.transpose(1, 2).contiguous()
            v_br = v.transpose(1, 2).contiguous()

            self._assemble_prefix_kv_on_gpu(l_idx, slot, L)
            ao = two_term_shared_prefix_attention(
                q_branches=q_br,
                k_prefix=self.gpu_staging_k[slot][:L],
                v_prefix=self.gpu_staging_v[slot][:L],
                k_branches=k_br,
                v_branches=v_br,
                softmax_scale=float(attn.scaling),
            )
            self.comp_events[slot].record(comp_stream)

            hidden_states = residual + attn.o_proj(ao.reshape(bsz, Q, -1))
            hidden_states = hidden_states + decoder_layer.mlp(decoder_layer.post_attention_layernorm(hidden_states))

        return model.lm_head(base.norm(hidden_states))

    @torch.inference_mode()
    def commit_accepted_kv(
        self,
        num_accepted_kv: int,
        allotrope_cache: AllotropeMixedPrecisionKVCache | None = None,
    ) -> None:
        if num_accepted_kv <= 0:
            return
        if num_accepted_kv > self.max_verify_q:
            raise ValueError(f"num_accepted_kv={num_accepted_kv} exceeds max_verify_q={self.max_verify_q}")
        if allotrope_cache is not None and allotrope_cache is not self.allotrope_cache:
            raise ValueError("SealedResidualHostVerifier is bound to its initialized allotrope_cache instance")
        k_list = [self.gpu_new_kv[l_idx, :num_accepted_kv, 0] for l_idx in range(self.num_layers)]
        v_list = [self.gpu_new_kv[l_idx, :num_accepted_kv, 1] for l_idx in range(self.num_layers)]
        self.append_batch_kv_all_layers(k_list, v_list)


def speculative_rejection_sample_round(
    draft_tokens: list[int],
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    max_new_tokens: int,
    stop_ids: set[int] | None = None,
    generator: torch.Generator | None = None,
) -> tuple[list[int], int, bool]:
    """Exact lossless speculative rejection sampling (`min(1, p(x)/q(x))` + residual `norm(max(0, p - q))`).

    Guarantees that every emitted token is distributed identically to `target_probs` (`TV == 0` analytically).
    Returns `(emitted_in_round, num_accepted_drafts, hit_stop)`.
    """
    if stop_ids is None:
        stop_ids = set()
    actual_g = len(draft_tokens)
    emitted_round: list[int] = []
    n_acc = 0
    hit_stop = False

    for i in range(actual_g):
        if len(emitted_round) >= max_new_tokens:
            hit_stop = True
            break
        x_i = int(draft_tokens[i])
        q_vec = draft_probs[i]
        p_vec = target_probs[i]
        q_x = float(q_vec[x_i].item())
        p_x = float(p_vec[x_i].item())
        accept_prob = min(1.0, p_x / max(q_x, 1e-12)) if q_x > 0.0 else 0.0
        u = float(torch.rand((1,), device=p_vec.device, generator=generator).item())

        if u < accept_prob:
            n_acc += 1
            emitted_round.append(x_i)
            if x_i in stop_ids or len(emitted_round) >= max_new_tokens:
                hit_stop = True
                break
        else:
            res = torch.clamp(p_vec - q_vec, min=0.0)
            z_res = float(res.sum().item())
            dist = (res / z_res) if z_res > 1e-12 else p_vec
            rep = int(torch.multinomial(dist, num_samples=1, generator=generator).item())
            emitted_round.append(rep)
            if rep in stop_ids or len(emitted_round) >= max_new_tokens:
                hit_stop = True
            break
    else:
        if not hit_stop and len(emitted_round) < max_new_tokens:
            bonus = int(torch.multinomial(target_probs[actual_g], num_samples=1, generator=generator).item())
            emitted_round.append(bonus)
            if bonus in stop_ids:
                hit_stop = True

    return emitted_round, n_acc, hit_stop


@torch.inference_mode()
def draft_step_allotrope_qwen3(
    model: Any,
    token_id: torch.Tensor,
    cache: AllotropeMixedPrecisionKVCache,
    apply_rotary_fn: Any,
) -> torch.Tensor:
    """Execute 1 eager in-VRAM Allotrope-SM89 4-bit Tensor-Core draft step."""
    base = model.model
    pos = cache.seq_len(0)
    hidden_states = base.embed_tokens(token_id)
    position_ids = torch.tensor([[pos]], device=token_id.device, dtype=torch.long)
    cos, sin = base.rotary_emb(hidden_states, position_ids)

    for layer_idx, decoder_layer in enumerate(base.layers):
        residual = hidden_states
        normed = decoder_layer.input_layernorm(hidden_states)
        attn = decoder_layer.self_attn
        q = attn.q_norm(attn.q_proj(normed).view(1, 1, cache.num_q_heads, HEAD_DIM)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(normed).view(1, 1, cache.num_kv_heads, HEAD_DIM)).transpose(1, 2)
        v = attn.v_proj(normed).view(1, 1, cache.num_kv_heads, HEAD_DIM).transpose(1, 2)
        q, k = apply_rotary_fn(q, k, cos, sin)

        cache.append_layer_kv(layer_idx, k[0].transpose(0, 1), v[0].transpose(0, 1), batch_idx=0)
        attn_out = cache.decode_layer(layer_idx, q[:, :, 0, :], softmax_scale=attn.scaling)
        hidden_states = residual + attn.o_proj(attn_out.view(1, 1, -1))
        hidden_states = hidden_states + decoder_layer.mlp(decoder_layer.post_attention_layernorm(hidden_states))

    return model.lm_head(base.norm(hidden_states))[:, 0, :]


@torch.inference_mode()
def run_cross_tier_lossless_decode(
    model: Any,
    first_token_id: int,
    num_tokens_to_decode: int,
    allotrope_cache: AllotropeMixedPrecisionKVCache,
    host_verifier: DoubleBufferedHostKVVerifier | SealedResidualHostVerifier,
    apply_rotary_fn: Any,
    gamma: int | AdaptiveGammaController = 12,
    stop_ids: set[int] | None = None,
    draft_graph: AllotropeFullModelDraftGraph | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
) -> dict[str, Any]:
    """Closed-loop Cross-Tier Lossless Self-Speculative Decoding (`T = 0` Greedy & `T > 0` Rejection Sampling)."""
    if stop_ids is None:
        stop_ids = set()
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}")

    dev = next(model.parameters()).device
    host_verifier.reset_stats()

    initial_seq_len = host_verifier.seq_len
    if allotrope_cache.seq_len(0) != initial_seq_len:
        raise AssertionError(
            f"Initial cache desync: allotrope={allotrope_cache.seq_len(0)} vs host={initial_seq_len}"
        )

    emitted: list[int] = [int(first_token_id)]
    cur_uncommitted = int(first_token_id)
    total_drafted = 0
    total_accepted_drafts = 0
    rounds = 0
    gamma_trace: list[int] = []

    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    while len(emitted) - 1 < num_tokens_to_decode:
        rem = num_tokens_to_decode - (len(emitted) - 1)
        g_req = gamma.current_gamma() if isinstance(gamma, AdaptiveGammaController) else int(gamma)
        g_cap = min(g_req, host_verifier.max_verify_q - 1)
        if draft_graph is not None:
            g_cap = min(g_cap, draft_graph.max_gamma)
        g_cur = min(g_cap, max(1, rem))
        gamma_trace.append(g_cur)

        base_len = host_verifier.seq_len
        if allotrope_cache.seq_len(0) != base_len:
            raise AssertionError(f"Cache desync: allotrope={allotrope_cache.seq_len(0)} vs host={base_len}")
        prev_emitted_len = len(emitted)

        draft_probs_gpu: torch.Tensor | None = None
        if temperature == 0.0:
            if draft_graph is not None:
                draft_toks = draft_graph.draft_greedy(cur_uncommitted, gamma=g_cur, stop_ids=stop_ids)
            else:
                allotrope_cache.prepare_for_drafting(max_draft_tokens=g_cur, batch_idx=0)
                draft_toks = []
                feed = cur_uncommitted
                for _ in range(g_cur):
                    d_logits = draft_step_allotrope_qwen3(
                        model,
                        torch.tensor([[feed]], dtype=torch.long, device=dev),
                        allotrope_cache,
                        apply_rotary_fn,
                    )
                    d_next = int(d_logits[0].argmax(dim=-1).item())
                    draft_toks.append(d_next)
                    feed = d_next
                    if d_next in stop_ids:
                        break
        else:
            if draft_graph is not None:
                draft_toks, draft_probs_gpu = draft_graph.draft_stochastic(
                    cur_uncommitted,
                    gamma=g_cur,
                    temperature=temperature,
                    top_p=top_p,
                    generator=generator,
                    stop_ids=stop_ids,
                )
            else:
                allotrope_cache.prepare_for_drafting(max_draft_tokens=g_cur, batch_idx=0)
                draft_toks = []
                prob_rows: list[torch.Tensor] = []
                feed = cur_uncommitted
                for _ in range(g_cur):
                    d_logits = draft_step_allotrope_qwen3(
                        model,
                        torch.tensor([[feed]], dtype=torch.long, device=dev),
                        allotrope_cache,
                        apply_rotary_fn,
                    )
                    p_row = _filter_logits_probs(d_logits, temperature=temperature, top_p=top_p)[0]
                    prob_rows.append(p_row)
                    d_next = int(torch.multinomial(p_row, num_samples=1, generator=generator).item())
                    draft_toks.append(d_next)
                    feed = d_next
                    if d_next in stop_ids:
                        break
                draft_probs_gpu = torch.stack(prob_rows, dim=0)

        actual_g = len(draft_toks)
        rollback_allotrope_cache(allotrope_cache, base_len, batch_idx=0)

        verify_seq = [cur_uncommitted] + draft_toks
        v_inp = torch.tensor([verify_seq], dtype=torch.long, device=dev)
        v_logits = host_verifier.verify_forward_bf16(model, v_inp, apply_rotary_fn, commit_all=False)

        if temperature == 0.0:
            target_preds = [int(v_logits[i].argmax(dim=-1).tolist()) for i in range(len(verify_seq))]
            n_acc = 0
            hit_stop = False
            for i in range(actual_g):
                t_tok = target_preds[i]
                if t_tok == draft_toks[i]:
                    n_acc += 1
                    emitted.append(t_tok)
                    if t_tok in stop_ids or (len(emitted) - 1) >= num_tokens_to_decode:
                        hit_stop = True
                        break
                else:
                    emitted.append(t_tok)
                    if t_tok in stop_ids or (len(emitted) - 1) >= num_tokens_to_decode:
                        hit_stop = True
                    break
            else:
                if not hit_stop and (len(emitted) - 1) < num_tokens_to_decode:
                    bonus = target_preds[actual_g]
                    emitted.append(bonus)
                    if bonus in stop_ids:
                        hit_stop = True
        else:
            assert draft_probs_gpu is not None
            target_probs = _filter_logits_probs(v_logits, temperature=temperature, top_p=top_p)
            round_emitted, n_acc, hit_stop = speculative_rejection_sample_round(
                draft_tokens=draft_toks,
                draft_probs=draft_probs_gpu,
                target_probs=target_probs,
                max_new_tokens=rem,
                stop_ids=stop_ids,
                generator=generator,
            )
            emitted.extend(round_emitted)

        num_to_commit = len(emitted) - prev_emitted_len
        host_verifier.commit_accepted_kv(num_to_commit, allotrope_cache=allotrope_cache)
        cur_uncommitted = emitted[-1]

        total_drafted += actual_g
        total_accepted_drafts += n_acc
        rounds += 1
        if isinstance(gamma, AdaptiveGammaController):
            gamma.update(n_acc, actual_g)
        if hit_stop:
            break

    if host_verifier._d2h_inflight:
        host_verifier.d2h_stream.synchronize()
        host_verifier._d2h_inflight = False
    torch.cuda.synchronize(dev)
    wall_s = time.perf_counter() - t0
    assert_allotrope_page_conservation(allotrope_cache)
    n_dec = len(emitted) - 1

    return {
        "token_ids": emitted,
        "decoded_tokens": n_dec,
        "rounds": rounds,
        "mean_tau": round(n_dec / max(1, rounds), 3),
        "draft_acceptance_rate": round(total_accepted_drafts / max(1, total_drafted), 4),
        "wall_s": round(wall_s, 4),
        "ms_per_token": round((wall_s * 1000.0) / max(1, n_dec), 3),
        "h2d_gib": round(host_verifier.total_h2d_bytes / (1024**3), 4),
        "host_pinned_gib": round(host_verifier.host_pinned_active_bytes / (1024**3), 4),
        "effective_host_bpe": round(host_verifier.effective_bits_per_elem, 3),
        "gamma_trace": gamma_trace,
    }
