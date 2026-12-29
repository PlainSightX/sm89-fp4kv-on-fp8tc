"""End-to-end Qwen3-1.7B 1,280-token quality gate, CUDA-Graph batched decode, vLLM V1 & page DMA benchmarks."""

from __future__ import annotations

import argparse
import gc
import importlib
import inspect
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .cache import (
    FP4_WIRE_BYTES_PER_PAGE_HEAD,
    HEAD_DIM,
    PAGE_SIZE,
    AllotropeMixedPrecisionKVCache,
    PolicyName,
)


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _cuda_median_ms(fn, warmup: int = 8, iters: int = 30) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        fn()
        end_ev.record()
        end_ev.synchronize()
        times.append(float(start_ev.elapsed_time(end_ev)))
    times.sort()
    mid = len(times) // 2
    med = times[mid] if len(times) % 2 == 1 else 0.5 * (times[mid - 1] + times[mid])
    return med, sum(times) / len(times)


# -----------------------------------------------------------------------------
# Suite 1: 28-Layer Paged Decode Scaling (2K..128K Eager vs CUDAGraph & Batch=1,4,8)
# -----------------------------------------------------------------------------
def _benchmark_bf16_sdpa_case(
    batch_size: int,
    seq_len: int,
    num_layers: int,
    num_q_heads: int,
    num_kv_heads: int,
    total_vram_gib: float,
    dev: torch.device,
) -> dict[str, Any]:
    _clear_cuda()
    bf16_bytes = batch_size * num_layers * 2 * seq_len * num_kv_heads * HEAD_DIM * 2
    bf16_gib = bf16_bytes / (1024**3)
    spilled = bf16_gib > total_vram_gib * 0.92
    try:
        k_layers = [
            torch.randn((batch_size, num_kv_heads, seq_len, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            for _ in range(num_layers)
        ]
        v_layers = [
            torch.randn((batch_size, num_kv_heads, seq_len, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            for _ in range(num_layers)
        ]
        q = torch.randn((batch_size, num_q_heads, 1, HEAD_DIM), dtype=torch.bfloat16, device=dev)

        def _run_eager() -> None:
            for l_idx in range(num_layers):
                F.scaled_dot_product_attention(q, k_layers[l_idx], v_layers[l_idx], enable_gqa=True)

        w_iters = (2, 5) if spilled else (6, 25)
        eager_med, eager_mean = _cuda_median_ms(_run_eager, warmup=w_iters[0], iters=w_iters[1])

        cg_med: float | None = None
        cg_mean: float | None = None
        if not spilled:
            outs = [torch.empty_like(q) for _ in range(num_layers)]
            s_cap = torch.cuda.Stream(device=dev)
            s_cap.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(s_cap):
                for _ in range(3):
                    for l_idx in range(num_layers):
                        outs[l_idx] = F.scaled_dot_product_attention(
                            q, k_layers[l_idx], v_layers[l_idx], enable_gqa=True
                        )
            torch.cuda.current_stream(dev).wait_stream(s_cap)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s_cap):
                for l_idx in range(num_layers):
                    outs[l_idx] = F.scaled_dot_product_attention(
                        q, k_layers[l_idx], v_layers[l_idx], enable_gqa=True
                    )
            torch.cuda.synchronize(dev)
            cg_med, cg_mean = _cuda_median_ms(g.replay, warmup=10, iters=30)
            del g, outs

        best_ms = cg_med if cg_med is not None else eager_med
        eff_gbps = (bf16_bytes / 1e9) / (best_ms / 1e3)
        attn_tok_s = batch_size / (best_ms / 1e3)
        del k_layers, v_layers, q
        _clear_cuda()
        return {
            "status": "pcie_spill_over_12gib" if spilled else "ok",
            "batch_size": batch_size,
            "kv_mib": round(bf16_bytes / (1024**2), 2),
            "kv_gib": round(bf16_gib, 3),
            "bytes_per_token": bf16_bytes // (batch_size * seq_len),
            "median_eager_ms": round(eager_med, 3),
            "mean_eager_ms": round(eager_mean, 3),
            "median_cudagraph_ms": round(cg_med, 3) if cg_med is not None else None,
            "mean_cudagraph_ms": round(cg_mean, 3) if cg_mean is not None else None,
            "median_28layer_ms": round(best_ms, 3),
            "per_layer_us": round(best_ms * 1000.0 / num_layers, 2),
            "attn_tok_per_s": round(attn_tok_s, 1),
            "effective_hbm_gbps": round(eff_gbps, 2),
        }
    except torch.cuda.OutOfMemoryError:
        _clear_cuda()
        k1 = torch.randn((batch_size, num_kv_heads, seq_len, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        v1 = torch.randn((batch_size, num_kv_heads, seq_len, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        q1 = torch.randn((batch_size, num_q_heads, 1, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        med1, _ = _cuda_median_ms(
            lambda: F.scaled_dot_product_attention(q1, k1, v1, enable_gqa=True),
            warmup=4,
            iters=15,
        )
        del k1, v1, q1
        _clear_cuda()
        return {
            "status": "oom_28layer_resident",
            "batch_size": batch_size,
            "kv_mib": round(bf16_bytes / (1024**2), 2),
            "kv_gib": round(bf16_gib, 3),
            "bytes_per_token": bf16_bytes // (batch_size * seq_len),
            "median_eager_ms": None,
            "median_cudagraph_ms": None,
            "median_28layer_ms": None,
            "extrapolated_1layer_x28_ms": round(med1 * num_layers, 3),
        }


def _benchmark_paged_policy_case(
    policy: PolicyName,
    batch_size: int,
    seq_len: int,
    num_layers: int,
    num_q_heads: int,
    num_kv_heads: int,
    dummy_knorm: list[torch.Tensor],
    bf16_ref: dict[str, Any],
    fp8_ref: dict[str, Any] | None,
    dev: torch.device,
) -> dict[str, Any]:
    _clear_cuda()
    try:
        cache = AllotropeMixedPrecisionKVCache(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            num_q_heads=num_q_heads,
            policy=policy,
            max_seq_len=seq_len,
            batch_size=batch_size,
            k_norm_weights=dummy_knorm,
            max_splits=32,
            device=dev,
            shuffle_pages=True,
        )
        chunk = 16384
        for l_idx in range(num_layers):
            for b_idx in range(batch_size):
                rem = seq_len
                while rem > 0:
                    step = min(chunk, rem)
                    kc = torch.randn((step, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=dev)
                    vc = torch.randn((step, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=dev)
                    cache.append_layer_kv(l_idx, kc, vc, batch_idx=b_idx)
                    del kc, vc
                    rem -= step
            cache.layers[l_idx].sync_metadata_to_gpu()

        q = torch.randn((batch_size, num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device=dev)

        def _run_eager() -> None:
            for l_idx in range(num_layers):
                cache.decode_layer(l_idx, q)

        eager_med, eager_mean = _cuda_median_ms(_run_eager, warmup=6, iters=20)

        runner = cache.capture_decode_graph()
        runner.static_q.copy_(q)
        cg_med, cg_mean = _cuda_median_ms(lambda: runner.graph.replay(), warmup=10, iters=30)

        kv_bytes = cache.total_batch_active_kv_bytes()
        fp4_pg, fp8_pg = cache.layers[0].tier_page_counts(0)
        phys_gbps = (kv_bytes / 1e9) / (cg_med / 1e3)
        bf16_eq_bytes = batch_size * num_layers * 2 * seq_len * num_kv_heads * HEAD_DIM * 2
        eq_gbps = (bf16_eq_bytes / 1e9) / (cg_med / 1e3)
        attn_tok_s = batch_size / (cg_med / 1e3)

        bf16_ms = (
            bf16_ref.get("median_cudagraph_ms")
            or bf16_ref.get("median_eager_ms")
            or bf16_ref.get("extrapolated_1layer_x28_ms")
        )
        fp8_ms = fp8_ref.get("median_cudagraph_ms") if fp8_ref is not None else None

        row: dict[str, Any] = {
            "status": "ok",
            "batch_size": batch_size,
            "num_splits": runner.num_splits,
            "kv_mib": round(kv_bytes / (1024**2), 2),
            "kv_gib": round(kv_bytes / (1024**3), 3),
            "bytes_per_token": round(kv_bytes / (batch_size * seq_len), 1),
            "compression_vs_bf16": round(bf16_eq_bytes / kv_bytes, 2),
            "fp4_pages_per_layer_seq": fp4_pg,
            "fp8_pages_per_layer_seq": fp8_pg,
            "median_eager_ms": round(eager_med, 3),
            "mean_eager_ms": round(eager_mean, 3),
            "median_cudagraph_ms": round(cg_med, 3),
            "mean_cudagraph_ms": round(cg_mean, 3),
            "median_28layer_ms": round(cg_med, 3),
            "cudagraph_speedup_over_eager": round(eager_med / cg_med, 2),
            "per_layer_us": round(cg_med * 1000.0 / num_layers, 2),
            "attn_tok_per_s": round(attn_tok_s, 1),
            "physical_hbm_gbps": round(phys_gbps, 2),
            "bf16_equiv_gbps": round(eq_gbps, 2),
            "speedup_vs_bf16": round(bf16_ms / cg_med, 2) if bf16_ms else None,
            "speedup_vs_fp8": round(fp8_ms / cg_med, 2) if fp8_ms else None,
        }
        del runner, cache, q
        _clear_cuda()
        return row
    except torch.cuda.OutOfMemoryError:
        _clear_cuda()
        return {"status": "oom_28layer_resident", "batch_size": batch_size}


def benchmark_decode_scaling(
    lengths: list[int] | None = None,
    batch_sizes: list[int] | None = None,
    batch_lengths: list[int] | None = None,
    num_layers: int = 28,
    num_q_heads: int = 16,
    num_kv_heads: int = 8,
    device: str = "cuda",
) -> dict[str, Any]:
    if lengths is None:
        lengths = [2048, 4096, 8192, 16384, 32768, 65536, 131072]
    if batch_sizes is None:
        batch_sizes = [1, 4, 8]
    if batch_lengths is None:
        batch_lengths = [2048, 4096, 8192, 16384]

    dev = torch.device(device)
    props = torch.cuda.get_device_properties(dev)
    total_vram_mib = round(props.total_memory / (1024 * 1024), 1)
    total_vram_gib = props.total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(dev)
    dummy_knorm = [torch.ones((HEAD_DIM,), dtype=torch.float32) for _ in range(num_layers)]

    results: dict[str, Any] = {
        "gpu_name": gpu_name,
        "multi_processor_count": props.multi_processor_count,
        "total_vram_mib": total_vram_mib,
        "num_layers": num_layers,
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": HEAD_DIM,
        "lengths": lengths,
        "modes": {},
        "batched_cudagraph_scaling": {
            "batch_sizes": batch_sizes,
            "lengths": batch_lengths,
            "modes": {},
        },
    }

    # Part A: Single-request 2K..128K sweep (Eager vs 28-layer CUDAGraph)
    bf16_rows: dict[str, Any] = {}
    for seq_len in lengths:
        bf16_rows[str(seq_len)] = _benchmark_bf16_sdpa_case(
            1, seq_len, num_layers, num_q_heads, num_kv_heads, total_vram_gib, dev
        )
    results["modes"]["bf16_sdpa"] = bf16_rows

    fp8_rows: dict[str, Any] = {}
    for seq_len in lengths:
        row = _benchmark_paged_policy_case(
            "fp8_e4m3",
            1,
            seq_len,
            num_layers,
            num_q_heads,
            num_kv_heads,
            dummy_knorm,
            bf16_rows[str(seq_len)],
            None,
            dev,
        )
        row["speedup_vs_fp8"] = 1.0
        fp8_rows[str(seq_len)] = row
    results["modes"]["fp8_e4m3"] = fp8_rows

    for pol in ("naive_e2m1", "dovetail_sm89"):
        pol_rows: dict[str, Any] = {}
        for seq_len in lengths:
            pol_rows[str(seq_len)] = _benchmark_paged_policy_case(
                pol,  # type: ignore[arg-type]
                1,
                seq_len,
                num_layers,
                num_q_heads,
                num_kv_heads,
                dummy_knorm,
                bf16_rows[str(seq_len)],
                fp8_rows[str(seq_len)],
                dev,
            )
        results["modes"][pol] = pol_rows

    # Part B: Continuous-batching scaling (batch = 1, 4, 8 across 2K..16K under 28-layer CUDAGraph)
    batch_modes: dict[str, dict[str, dict[str, Any]]] = {
        "bf16_sdpa": {},
        "fp8_e4m3": {},
        "dovetail_sm89": {},
    }
    for bsz in batch_sizes:
        b_key = f"batch_{bsz}"
        batch_modes["bf16_sdpa"][b_key] = {}
        batch_modes["fp8_e4m3"][b_key] = {}
        batch_modes["dovetail_sm89"][b_key] = {}
        for seq_len in batch_lengths:
            s_key = str(seq_len)
            if bsz == 1 and s_key in bf16_rows:
                batch_modes["bf16_sdpa"][b_key][s_key] = bf16_rows[s_key]
                batch_modes["fp8_e4m3"][b_key][s_key] = fp8_rows[s_key]
                batch_modes["dovetail_sm89"][b_key][s_key] = results["modes"]["dovetail_sm89"][s_key]
                continue

            bf_r = _benchmark_bf16_sdpa_case(
                bsz, seq_len, num_layers, num_q_heads, num_kv_heads, total_vram_gib, dev
            )
            batch_modes["bf16_sdpa"][b_key][s_key] = bf_r

            fp8_r = _benchmark_paged_policy_case(
                "fp8_e4m3",
                bsz,
                seq_len,
                num_layers,
                num_q_heads,
                num_kv_heads,
                dummy_knorm,
                bf_r,
                None,
                dev,
            )
            fp8_r["speedup_vs_fp8"] = 1.0
            batch_modes["fp8_e4m3"][b_key][s_key] = fp8_r

            dov_r = _benchmark_paged_policy_case(
                "dovetail_sm89",
                bsz,
                seq_len,
                num_layers,
                num_q_heads,
                num_kv_heads,
                dummy_knorm,
                bf_r,
                fp8_r,
                dev,
            )
            batch_modes["dovetail_sm89"][b_key][s_key] = dov_r

    results["batched_cudagraph_scaling"]["modes"] = batch_modes
    return results


# -----------------------------------------------------------------------------
# Suite 2: Live vLLM V1 (0.11+) End-to-End Multi-Request & KV Capacity Benchmark
# -----------------------------------------------------------------------------
def _build_5_disjoint_code_segments(min_chars_per_seg: int = 120000) -> list[tuple[str, str]]:
    """Assemble 5 strictly disjoint Python stdlib source corpora across distinct domains."""
    domain_specs: list[tuple[str, list[str]]] = [
        ("compiler_ast", ["ast", "symtable", "tokenize", "dis", "opcode", "py_compile", "tabnanny"]),
        ("numeric_algos", ["decimal", "fractions", "statistics", "random", "bisect", "heapq"]),
        (
            "async_concurrency",
            [
                "asyncio.events",
                "asyncio.tasks",
                "asyncio.queues",
                "concurrent.futures.thread",
                "threading",
                "queue",
            ],
        ),
        (
            "protocols_archive",
            ["tarfile", "zipfile", "configparser", "csv", "urllib.parse", "ipaddress", "email.message"],
        ),
        (
            "types_introspection",
            ["typing", "inspect", "collections", "dataclasses", "enum", "functools", "difflib"],
        ),
    ]
    segments: list[tuple[str, str]] = []
    for seg_name, mod_names in domain_specs:
        chunks: list[str] = []
        for m_name in mod_names:
            mod = importlib.import_module(m_name)
            chunks.append(f"# Domain={seg_name} Module={m_name}\n")
            chunks.append(inspect.getsource(mod))
        full_txt = "\n".join(chunks)
        while len(full_txt) < min_chars_per_seg:
            full_txt = full_txt + "\n" + full_txt
        segments.append((seg_name, full_txt))
    return segments


def _vllm_subprocess_worker(mode: str, model_dir: str) -> dict[str, Any]:
    """Isolated child-process benchmark for Vanilla BF16 vLLM V1 vs Allotrope-SM89 vLLM V1."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if mode == "allotrope_sm89":
        from .vllm_backend import install_vllm_allotrope_backend

        install_vllm_allotrope_backend(policy="dovetail_sm89", num_fp8_rings=32, force_inprocess_v1=True)

    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    llm = LLM(
        model=model_dir,
        dtype="bfloat16",
        gpu_memory_utilization=0.85,
        block_size=16,
        max_model_len=32768,
        max_num_seqs=16,
        max_num_batched_tokens=14336,
        enable_prefix_caching=False,
        seed=0,
    )

    vcfg = llm.llm_engine.vllm_config
    num_layers = int(vcfg.model_config.get_num_layers(vcfg.parallel_config))
    num_kv_heads = int(vcfg.model_config.get_num_kv_heads(vcfg.parallel_config))
    num_blocks = int(vcfg.cache_config.num_gpu_blocks)
    block_size = int(vcfg.cache_config.block_size)
    max_kv_tokens = num_blocks * block_size
    block_bytes_per_layer = (
        num_kv_heads * FP4_WIRE_BYTES_PER_PAGE_HEAD
        if mode == "allotrope_sm89"
        else 2 * block_size * num_kv_heads * HEAD_DIM * 2
    )
    kv_pool_gib = (num_blocks * num_layers * block_bytes_per_layer) / (1024**3)

    # Workload A: 8-request batched deterministic generation & decode throughput
    raw_prompts_8 = [
        "Write an iterative binary_search(arr, target) function in Python and state its time complexity.",
        "Compute (47 * 23) + (19 * 31) step by step and report the exact integer.",
        "Explain in three concise bullet points why 4-bit KV cache quantization lowers long-context decode latency.",
        "Give a short Python function merge_intervals(intervals) that merges overlapping [start, end] pairs.",
        "Compute 125 * 16 - 37 * 14 step by step and report the exact integer.",
        "Explain how a two-level virtual page table avoids padding 4-bit KV pages to 8-bit page width.",
        "Write a compact Python class RingBuffer with push and pop methods using a fixed list.",
        "Compute (84 * 15) + (63 * 12) step by step and report the exact integer.",
    ]
    chat_prompts_8 = [
        tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for p in raw_prompts_8
    ]

    # Fidelity capture (greedy 192 tokens so multi-step arithmetic completes)
    sp_fidelity = SamplingParams(temperature=0.0, max_tokens=192)
    fid_outs = llm.generate(chat_prompts_8, sp_fidelity, use_tqdm=False)
    fidelity_texts = [o.outputs[0].text.strip() for o in fid_outs]

    # Timed batched decode throughput (8 requests x 128 decode tokens = 1,024 generated tokens)
    sp_bench = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    _ = llm.generate(chat_prompts_8, sp_bench, use_tqdm=False)  # warmup
    torch.cuda.synchronize()
    wall_times: list[float] = []
    for _ in range(2):
        t0 = time.perf_counter()
        bench_outs = llm.generate(chat_prompts_8, sp_bench, use_tqdm=False)
        torch.cuda.synchronize()
        wall_times.append(time.perf_counter() - t0)
    wall_times.sort()
    gen_toks_total = sum(len(o.outputs[0].token_ids) for o in bench_outs)
    med_batch8_s = wall_times[0] if len(wall_times) == 1 else 0.5 * (wall_times[0] + wall_times[1])

    # Workload B: 12 GiB Long-Context Multi-Request Concurrency Stress
    # 6 concurrent ~14,336-token requests (+ 48 output tokens each = ~86,304 total KV tokens).
    # Exceeds Vanilla BF16's ~60K KV pool (forcing 2 serialized scheduler waves) while fitting
    # simultaneously inside Allotrope-SM89's ~214K KV pool in 1 wave!
    segments = _build_5_disjoint_code_segments(min_chars_per_seg=95000)
    long_prompts_ids: list[dict[str, list[int]]] = []
    expected_keys: list[str] = []
    target_long_len = 14336
    rng = random.Random(9001)
    for req_idx in range(6):
        seg_txt = segments[req_idx % len(segments)][1]
        filler = tok.encode(seg_txt, add_special_tokens=False)
        # Unique prefix header per request so blocks are genuinely independent
        uniq_hdr = tok.encode(f"# REQUEST_INSTANCE_ID={req_idx:04d} SEED={rng.randint(100000, 999999)}\n", add_special_tokens=False)
        secret = f"{rng.randint(0, 0xFFFF):04X}-{rng.randint(0, 0xFFFF):04X}-{rng.randint(0, 0xFFFF):04X}"
        expected_keys.append(secret)
        needle_str = f"\n>>> [ACTIVE_DEPLOYMENT_TOKEN req={req_idx}]: {secret} <<<\n"
        needle_ids = tok.encode(needle_str, add_special_tokens=False)

        marker = "__LONG_BODY_MARKER__"
        q_msg = (
            f"{marker}\n\n"
            f"What is the exact 14-character ACTIVE_DEPLOYMENT_TOKEN for req={req_idx}? "
            f"Reply with the 14-character token."
        )
        tpl = tok.apply_chat_template(
            [{"role": "user", "content": q_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        pre_s, post_s = tpl.split(marker)
        pre_ids = tok.encode(pre_s, add_special_tokens=False)
        post_ids = tok.encode(post_s, add_special_tokens=False)
        budget = target_long_len - len(pre_ids) - len(uniq_hdr) - len(needle_ids) - len(post_ids)
        while len(filler) < budget:
            filler = filler + filler
        body = filler[:budget]
        ins_pos = int(len(body) * (0.18 + 0.12 * req_idx))
        full_req_ids = pre_ids + uniq_hdr + body[:ins_pos] + needle_ids + body[ins_pos:] + post_ids
        long_prompts_ids.append({"prompt_token_ids": full_req_ids})

    sp_long = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    torch.cuda.synchronize()
    t_long0 = time.perf_counter()
    long_outs = llm.generate(long_prompts_ids, sp_long, use_tqdm=False)
    torch.cuda.synchronize()
    long_wall_s = time.perf_counter() - t_long0

    long_hits = 0
    long_samples: list[dict[str, Any]] = []
    total_prompt_toks = 0
    total_out_toks = 0
    for req_idx, (exp_k, o) in enumerate(zip(expected_keys, long_outs)):
        txt = o.outputs[0].text.strip()
        hit = exp_k in txt
        long_hits += int(hit)
        total_prompt_toks += len(o.prompt_token_ids)
        total_out_toks += len(o.outputs[0].token_ids)
        long_samples.append({"req": req_idx, "expected": exp_k, "hit": hit, "output": txt[:48]})

    total_active_kv_demand = total_prompt_toks + total_out_toks
    return {
        "vllm_version": vllm.__version__,
        "backend_mode": mode,
        "block_size": block_size,
        "block_bytes_per_layer": block_bytes_per_layer,
        "num_gpu_blocks": num_blocks,
        "max_kv_tokens": max_kv_tokens,
        "kv_pool_gib": round(kv_pool_gib, 3),
        "max_concurrent_16k_seqs": round(max_kv_tokens / 16384.0, 2),
        "max_concurrent_32k_seqs": round(max_kv_tokens / 32768.0, 2),
        "batch8_decode_128tok": {
            "num_requests": 8,
            "generated_tokens": gen_toks_total,
            "median_wall_s": round(med_batch8_s, 3),
            "output_tok_per_s": round(gen_toks_total / med_batch8_s, 1),
        },
        "concurrent_6x14k_stress": {
            "num_requests": 6,
            "prompt_tokens_per_req": target_long_len,
            "total_kv_token_demand": total_active_kv_demand,
            "fits_all_requests_simultaneously": max_kv_tokens >= total_active_kv_demand,
            "max_resident_concurrent_reqs": min(6, max_kv_tokens // (target_long_len + 128)),
            "wall_s": round(long_wall_s, 3),
            "total_processed_tok_per_s": round((total_prompt_toks + total_out_toks) / long_wall_s, 1),
            "needle_exact_hits": long_hits,
            "needle_total": 6,
            "samples": long_samples,
        },
        "_fidelity_texts": fidelity_texts,
    }


def benchmark_vllm_v1_integration(model_dir: str | Path) -> dict[str, Any]:
    """Run clean isolated subprocess benchmarks for Vanilla BF16 vs Allotrope-SM89 on vLLM V1."""
    _clear_cuda()
    repo_src = str(Path(__file__).resolve().parent.parent)
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_src}:{existing_pp}" if existing_pp else repo_src

    mode_outputs: dict[str, dict[str, Any]] = {}
    for mode in ("vanilla_bf16", "allotrope_sm89"):
        cmd = [
            sys.executable,
            "-m",
            "sm89_fp4kv.qwen3_eval",
            "--_vllm-worker",
            mode,
            "--_model",
            str(model_dir),
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"vLLM V1 subprocess ({mode}) failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )
        marker = "__VLLM_WORKER_JSON__:"
        json_line = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(marker):
                json_line = line[len(marker) :]
                break
        if json_line is None:
            raise RuntimeError(f"Missing JSON marker from vLLM subprocess ({mode}):\n{proc.stdout[-1500:]}")
        mode_outputs[mode] = json.loads(json_line)

    van = mode_outputs["vanilla_bf16"]
    allo = mode_outputs["allotrope_sm89"]
    van_texts: list[str] = van.pop("_fidelity_texts")
    allo_texts: list[str] = allo.pop("_fidelity_texts")

    # Compare greedy batch=8 answers & numeric milestones
    exact_str_matches = sum(1 for a, b in zip(van_texts, allo_texts) if a == b)
    # Check deterministic math prompts (indices 1, 4, 7: 1670, 1482, 2016)
    math_checks = [(1, "1670"), (4, "1482"), (7, "2016")]
    van_math_ok = sum(1 for idx, ans in math_checks if ans in van_texts[idx].replace(",", ""))
    allo_math_ok = sum(1 for idx, ans in math_checks if ans in allo_texts[idx].replace(",", ""))

    return {
        "engine": "vLLM V1",
        "vllm_version": allo["vllm_version"],
        "gpu_memory_utilization": 0.85,
        "max_model_len": 32768,
        "vanilla_bf16": van,
        "allotrope_sm89": allo,
        "comparison": {
            "kv_token_capacity_ratio": round(allo["max_kv_tokens"] / max(1, van["max_kv_tokens"]), 2),
            "extra_kv_tokens_unlocked": allo["max_kv_tokens"] - van["max_kv_tokens"],
            "batch8_decode_throughput_ratio": round(
                allo["batch8_decode_128tok"]["output_tok_per_s"]
                / max(1e-6, van["batch8_decode_128tok"]["output_tok_per_s"]),
                2,
            ),
            "concurrent_6x14k_speedup": round(
                van["concurrent_6x14k_stress"]["wall_s"]
                / max(1e-6, allo["concurrent_6x14k_stress"]["wall_s"]),
                2,
            ),
            "batch8_exact_greedy_string_matches": f"{exact_str_matches}/8",
            "vanilla_math_exact": f"{van_math_ok}/3",
            "allotrope_math_exact": f"{allo_math_ok}/3",
        },
    }


# -----------------------------------------------------------------------------
# Suite 3: Honest Compressed Page GPU Pack/Unpack & Pinned PCIe DMA Throughput
# -----------------------------------------------------------------------------
def benchmark_compressed_page_dma(
    lengths: list[int] | None = None,
    num_layers: int = 28,
    num_q_heads: int = 16,
    num_kv_heads: int = 8,
    device: str = "cuda",
) -> dict[str, Any]:
    """Measure GPU page pack/unpack kernel speed and pinned host PCIe D2H / H2D DMA throughput.

    Does not simulate single-host loopback TCP sockets; reports honest physical and BF16-equivalent
    PCIe DMA and GPU scatter/gather bandwidths with bitwise consumer decode verification.
    """
    if lengths is None:
        lengths = [4096, 16384, 32768]

    dev = torch.device(device)
    out: dict[str, Any] = {"lengths": lengths, "num_layers": num_layers, "modes": {}}

    # 1. Contiguous BF16 pinned D2H & H2D DMA baseline
    bf16_res: dict[str, Any] = {}
    for seq_len in lengths:
        _clear_cuda()
        nbytes = num_layers * 2 * seq_len * num_kv_heads * HEAD_DIM * 2
        src_gpu = torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device=dev)
        dst_gpu = torch.empty_like(src_gpu)
        pin_buf = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)

        d2h_med, _ = _cuda_median_ms(lambda: pin_buf.copy_(src_gpu, non_blocking=True), warmup=3, iters=10)
        h2d_med, _ = _cuda_median_ms(lambda: dst_gpu.copy_(pin_buf, non_blocking=True), warmup=3, iters=10)
        e2e_med, _ = _cuda_median_ms(
            lambda: (pin_buf.copy_(src_gpu, non_blocking=True), dst_gpu.copy_(pin_buf, non_blocking=True)),
            warmup=3,
            iters=10,
        )

        bf16_res[str(seq_len)] = {
            "payload_mib": round(nbytes / (1024**2), 2),
            "pinned_d2h_median_ms": round(d2h_med, 2),
            "pinned_d2h_gbps": round((nbytes / 1e9) / (d2h_med / 1e3), 2),
            "pinned_h2d_median_ms": round(h2d_med, 2),
            "pinned_h2d_gbps": round((nbytes / 1e9) / (h2d_med / 1e3), 2),
            "e2e_d2h_h2d_median_ms": round(e2e_med, 2),
        }
        del src_gpu, dst_gpu, pin_buf
        _clear_cuda()
    out["modes"]["bf16_raw"] = bf16_res

    # 2. Paged SM89 modes: fp8_e4m3 and dovetail_sm89 (GPU pack + pinned D2H + pinned H2D + disjoint-page GPU unpack)
    for pol in ("fp8_e4m3", "dovetail_sm89"):
        pol_res: dict[str, Any] = {}
        for seq_len in lengths:
            _clear_cuda()
            prod = AllotropeMixedPrecisionKVCache(
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                num_q_heads=num_q_heads,
                policy=pol,
                max_seq_len=seq_len,
                device=dev,
                shuffle_pages=True,
            )
            cons = AllotropeMixedPrecisionKVCache(
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                num_q_heads=num_q_heads,
                policy=pol,
                max_seq_len=seq_len,
                device=dev,
                shuffle_pages=True,
            )
            # Offset consumer's physical page order so producer & consumer have disjoint page IDs
            cons.layers[0]._alloc_vpt_page(want_fp8=True)
            if not prod.policy.all_fp8:
                cons.layers[0]._alloc_vpt_page(want_fp8=False)

            chunk = 4096
            for l_idx in range(num_layers):
                rem = seq_len
                while rem > 0:
                    step = min(chunk, rem)
                    kc = torch.randn((step, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=dev)
                    vc = torch.randn((step, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=dev)
                    prod.append_layer_kv(l_idx, kc, vc)
                    del kc, vc
                    rem -= step

            total_bytes = prod.total_active_kv_bytes(0)
            bf16_bytes = num_layers * 2 * seq_len * num_kv_heads * HEAD_DIM * 2
            per_layer_bytes = total_bytes // num_layers
            wire_gpu_prod = torch.empty((total_bytes,), dtype=torch.uint8, device=dev)
            wire_gpu_cons = torch.empty((total_bytes,), dtype=torch.uint8, device=dev)
            pin_buf = torch.empty((total_bytes,), dtype=torch.uint8, pin_memory=True)

            metas: list[tuple[list[bool], list[int]]] = []
            for l_idx in range(num_layers):
                sl = slice(l_idx * per_layer_bytes, (l_idx + 1) * per_layer_bytes)
                tf, offs, _ = prod.layers[l_idx].pack_pd_wire_gpu(0, out_buf=wire_gpu_prod[sl])
                metas.append((tf, offs))
            pin_buf.copy_(wire_gpu_prod, non_blocking=True)
            wire_gpu_cons.copy_(pin_buf, non_blocking=True)
            for l_idx in range(num_layers):
                sl = slice(l_idx * per_layer_bytes, (l_idx + 1) * per_layer_bytes)
                cons.layers[l_idx].unpack_pd_wire_gpu(seq_len, metas[l_idx][0], metas[l_idx][1], wire_gpu_cons[sl], 0)
            torch.cuda.synchronize()

            q_probe = torch.randn((1, num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            bitwise_ok = True
            for l_idx in range(num_layers):
                if not torch.equal(prod.decode_layer(l_idx, q_probe), cons.decode_layer(l_idx, q_probe)):
                    bitwise_ok = False
                    break

            def _pack_all() -> None:
                for l_idx in range(num_layers):
                    sl = slice(l_idx * per_layer_bytes, (l_idx + 1) * per_layer_bytes)
                    prod.layers[l_idx].pack_pd_wire_gpu(0, out_buf=wire_gpu_prod[sl])

            def _unpack_all() -> None:
                for l_idx in range(num_layers):
                    sl = slice(l_idx * per_layer_bytes, (l_idx + 1) * per_layer_bytes)
                    cons.layers[l_idx].unpack_pd_wire_gpu(
                        seq_len, metas[l_idx][0], metas[l_idx][1], wire_gpu_cons[sl], 0
                    )

            pack_med, _ = _cuda_median_ms(_pack_all, warmup=3, iters=10)
            d2h_med, _ = _cuda_median_ms(lambda: pin_buf.copy_(wire_gpu_prod, non_blocking=True), warmup=3, iters=10)
            h2d_med, _ = _cuda_median_ms(lambda: wire_gpu_cons.copy_(pin_buf, non_blocking=True), warmup=3, iters=10)
            unpack_med, _ = _cuda_median_ms(_unpack_all, warmup=3, iters=10)

            def _e2e_roundtrip() -> None:
                _pack_all()
                pin_buf.copy_(wire_gpu_prod, non_blocking=True)
                wire_gpu_cons.copy_(pin_buf, non_blocking=True)
                _unpack_all()

            e2e_med, _ = _cuda_median_ms(_e2e_roundtrip, warmup=3, iters=10)
            bf16_row = bf16_res[str(seq_len)]

            pol_res[str(seq_len)] = {
                "payload_mib": round(total_bytes / (1024**2), 2),
                "compression_vs_bf16": round(bf16_bytes / total_bytes, 2),
                "gpu_pack_median_ms": round(pack_med, 2),
                "gpu_pack_phys_gbps": round((total_bytes / 1e9) / (pack_med / 1e3), 2),
                "pinned_d2h_median_ms": round(d2h_med, 2),
                "pinned_d2h_phys_gbps": round((total_bytes / 1e9) / (d2h_med / 1e3), 2),
                "pinned_d2h_bf16_equiv_gbps": round((bf16_bytes / 1e9) / (d2h_med / 1e3), 2),
                "pinned_h2d_median_ms": round(h2d_med, 2),
                "pinned_h2d_phys_gbps": round((total_bytes / 1e9) / (h2d_med / 1e3), 2),
                "pinned_h2d_bf16_equiv_gbps": round((bf16_bytes / 1e9) / (h2d_med / 1e3), 2),
                "gpu_unpack_median_ms": round(unpack_med, 2),
                "gpu_unpack_phys_gbps": round((total_bytes / 1e9) / (unpack_med / 1e3), 2),
                "e2e_pack_d2h_h2d_unpack_median_ms": round(e2e_med, 2),
                "e2e_speedup_vs_bf16": round(bf16_row["e2e_d2h_h2d_median_ms"] / e2e_med, 2),
                "consumer_decode_bitwise_equal": bitwise_ok,
            }
            del prod, cons, wire_gpu_prod, wire_gpu_cons, pin_buf
            _clear_cuda()
        out["modes"][pol] = pol_res

    return out


# -----------------------------------------------------------------------------
# Suite 4: Thousand-Token Qwen3-1.7B Quality Gate (1,280-tok KL/PPL + Multi-Needle RULER + 12-Prob CoT)
# -----------------------------------------------------------------------------
@torch.inference_mode()
def _prefill_qwen3_into_paged_cache(
    model,
    input_ids: torch.Tensor,
    cache: AllotropeMixedPrecisionKVCache,
    batch_idx: int = 0,
    reset_cache: bool = True,
) -> torch.Tensor:
    """Run exact BF16 causal prefill on `input_ids` [1, L], writing post-RoPE KV into `batch_idx`."""
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    if reset_cache:
        cache.reset()
    base = model.model
    seq_len = input_ids.shape[1]
    hidden_states = base.embed_tokens(input_ids)
    position_ids = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0)
    cos, sin = base.rotary_emb(hidden_states, position_ids)

    for layer_idx, decoder_layer in enumerate(base.layers):
        residual = hidden_states
        normed = decoder_layer.input_layernorm(hidden_states)
        attn = decoder_layer.self_attn

        q = attn.q_norm(attn.q_proj(normed).view(1, seq_len, cache.num_q_heads, HEAD_DIM)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(normed).view(1, seq_len, cache.num_kv_heads, HEAD_DIM)).transpose(1, 2)
        v = attn.v_proj(normed).view(1, seq_len, cache.num_kv_heads, HEAD_DIM).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        cache.append_layer_kv(layer_idx, k[0].transpose(0, 1), v[0].transpose(0, 1), batch_idx=batch_idx)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        del q, k, v
        attn_out = attn_out.transpose(1, 2).reshape(1, seq_len, -1).contiguous()
        hidden_states = residual + attn.o_proj(attn_out)
        del attn_out

        residual = hidden_states
        hidden_states = residual + decoder_layer.mlp(decoder_layer.post_attention_layernorm(hidden_states))

    last_hidden = base.norm(hidden_states[:, -1:, :])
    logits = model.lm_head(last_hidden)[:, 0, :].float()
    return logits


@torch.inference_mode()
def _decode_one_step_qwen3_paged(
    model,
    token_ids: torch.Tensor,  # [B, 1]
    cache: AllotropeMixedPrecisionKVCache,
) -> torch.Tensor:
    """Run one batched decode step ([B, 1]) across all 28 Qwen3 layers via SM89 paged KV cache."""
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    bsz = token_ids.shape[0]
    base = model.model
    pos_list = [cache.seq_len(b) for b in range(bsz)]
    hidden_states = base.embed_tokens(token_ids)
    position_ids = torch.tensor(pos_list, device=token_ids.device, dtype=torch.long).unsqueeze(1)
    cos, sin = base.rotary_emb(hidden_states, position_ids)

    for layer_idx, decoder_layer in enumerate(base.layers):
        residual = hidden_states
        normed = decoder_layer.input_layernorm(hidden_states)
        attn = decoder_layer.self_attn

        q = attn.q_norm(attn.q_proj(normed).view(bsz, 1, cache.num_q_heads, HEAD_DIM)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(normed).view(bsz, 1, cache.num_kv_heads, HEAD_DIM)).transpose(1, 2)
        v = attn.v_proj(normed).view(bsz, 1, cache.num_kv_heads, HEAD_DIM).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if bsz == 1:
            cache.append_layer_kv(layer_idx, k[0].transpose(0, 1), v[0].transpose(0, 1), batch_idx=0)
        else:
            cache.append_layer_batch_kv(layer_idx, k[:, :, 0, :], v[:, :, 0, :])
        attn_out = cache.decode_layer(layer_idx, q[:, :, 0, :], softmax_scale=attn.scaling)
        hidden_states = residual + attn.o_proj(attn_out.view(bsz, 1, -1))

        residual = hidden_states
        hidden_states = residual + decoder_layer.mlp(decoder_layer.post_attention_layernorm(hidden_states))

    logits = model.lm_head(base.norm(hidden_states))[:, 0, :].float()
    return logits


@torch.inference_mode()
def _run_batched_greedy_generation_bf16(
    model,
    prompt_ids: torch.Tensor,  # [B, L] uniform exact length
    max_new_tokens: int,
    stop_ids: set[int],
) -> list[list[int]]:
    """Exact BF16 SDPA greedy generation sharing the identical layer/RoPE execution path."""
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    bsz, seq_len = prompt_ids.shape
    # Avoid 12 GiB VRAM PCIe thrashing when bsz * (seq_len + max_new_tokens) exceeds resident BF16 KV budget
    max_resident_toks = 24576
    if bsz > 1 and bsz * (seq_len + max_new_tokens) > max_resident_toks:
        sub_bsz = max(1, max_resident_toks // (seq_len + max_new_tokens))
        out_all: list[list[int]] = []
        for s in range(0, bsz, sub_bsz):
            out_all.extend(
                _run_batched_greedy_generation_bf16(
                    model, prompt_ids[s : s + sub_bsz], max_new_tokens=max_new_tokens, stop_ids=stop_ids
                )
            )
            _clear_cuda()
        return out_all

    dev = prompt_ids.device
    base = model.model
    num_layers = len(base.layers)
    num_q_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads

    k_cache = [
        torch.empty((bsz, num_kv_heads, seq_len + max_new_tokens, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        for _ in range(num_layers)
    ]
    v_cache = [
        torch.empty((bsz, num_kv_heads, seq_len + max_new_tokens, HEAD_DIM), dtype=torch.bfloat16, device=dev)
        for _ in range(num_layers)
    ]

    # Prefill one sequence at a time to keep peak activation memory < 5 GiB even at 16K
    first_toks: list[int] = []
    for b in range(bsz):
        inp_b = prompt_ids[b : b + 1]
        hs = base.embed_tokens(inp_b)
        pos = torch.arange(seq_len, device=dev, dtype=torch.long).unsqueeze(0)
        cos, sin = base.rotary_emb(hs, pos)
        for l_idx, decoder_layer in enumerate(base.layers):
            res = hs
            normed = decoder_layer.input_layernorm(hs)
            attn = decoder_layer.self_attn
            q = attn.q_norm(attn.q_proj(normed).view(1, seq_len, num_q_heads, HEAD_DIM)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(normed).view(1, seq_len, num_kv_heads, HEAD_DIM)).transpose(1, 2)
            v = attn.v_proj(normed).view(1, seq_len, num_kv_heads, HEAD_DIM).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k_cache[l_idx][b, :, :seq_len, :].copy_(k[0])
            v_cache[l_idx][b, :, :seq_len, :].copy_(v[0])
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            del q, k, v
            hs = res + attn.o_proj(ao.transpose(1, 2).reshape(1, seq_len, -1).contiguous())
            del ao
            hs = hs + decoder_layer.mlp(decoder_layer.post_attention_layernorm(hs))
        lg = model.lm_head(base.norm(hs[:, -1:, :]))[:, 0, :]
        first_toks.append(int(lg.argmax(dim=-1).item()))
        del hs

    gen: list[list[int]] = [[t] for t in first_toks]
    finished = [t in stop_ids for t in first_toks]
    cur_len = seq_len

    for _ in range(max_new_tokens - 1):
        if all(finished):
            break
        nxt = torch.tensor([[gen[b][-1]] for b in range(bsz)], dtype=torch.long, device=dev)
        hs = base.embed_tokens(nxt)
        pos = torch.full((bsz, 1), cur_len, device=dev, dtype=torch.long)
        cos, sin = base.rotary_emb(hs, pos)
        new_len = cur_len + 1
        for l_idx, decoder_layer in enumerate(base.layers):
            res = hs
            normed = decoder_layer.input_layernorm(hs)
            attn = decoder_layer.self_attn
            q = attn.q_norm(attn.q_proj(normed).view(bsz, 1, num_q_heads, HEAD_DIM)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(normed).view(bsz, 1, num_kv_heads, HEAD_DIM)).transpose(1, 2)
            v = attn.v_proj(normed).view(bsz, 1, num_kv_heads, HEAD_DIM).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k_cache[l_idx][:, :, cur_len:new_len, :].copy_(k)
            v_cache[l_idx][:, :, cur_len:new_len, :].copy_(v)
            ao = F.scaled_dot_product_attention(
                q, k_cache[l_idx][:, :, :new_len, :], v_cache[l_idx][:, :, :new_len, :], enable_gqa=True
            )
            hs = res + attn.o_proj(ao.transpose(1, 2).reshape(bsz, 1, -1))
            hs = hs + decoder_layer.mlp(decoder_layer.post_attention_layernorm(hs))
        lg = model.lm_head(base.norm(hs))[:, 0, :]
        toks = lg.argmax(dim=-1).tolist()
        cur_len = new_len
        for b, t in enumerate(toks):
            if not finished[b]:
                gen[b].append(int(t))
                if int(t) in stop_ids:
                    finished[b] = True

    del k_cache, v_cache
    return gen


@torch.inference_mode()
def _run_batched_greedy_generation_paged(
    model,
    prompt_ids: torch.Tensor,  # [B, L] uniform exact length
    policy: PolicyName,
    k_norm_weights: list[torch.Tensor],
    max_new_tokens: int,
    stop_ids: set[int],
) -> list[list[int]]:
    bsz, seq_len = prompt_ids.shape
    dev = prompt_ids.device
    cache = AllotropeMixedPrecisionKVCache(
        num_layers=model.config.num_hidden_layers,
        num_kv_heads=model.config.num_key_value_heads,
        num_q_heads=model.config.num_attention_heads,
        policy=policy,
        max_seq_len=seq_len + max_new_tokens + 32,
        batch_size=bsz,
        k_norm_weights=k_norm_weights,
        device=dev,
        shuffle_pages=True,
    )
    first_toks: list[int] = []
    for b in range(bsz):
        lg = _prefill_qwen3_into_paged_cache(
            model, prompt_ids[b : b + 1], cache, batch_idx=b, reset_cache=(b == 0)
        )
        first_toks.append(int(lg.argmax(dim=-1).item()))

    gen: list[list[int]] = [[t] for t in first_toks]
    finished = [t in stop_ids for t in first_toks]

    for _ in range(max_new_tokens - 1):
        if all(finished):
            break
        nxt = torch.tensor([[gen[b][-1]] for b in range(bsz)], dtype=torch.long, device=dev)
        lg = _decode_one_step_qwen3_paged(model, nxt, cache)
        toks = lg.argmax(dim=-1).tolist()
        for b, t in enumerate(toks):
            if not finished[b]:
                gen[b].append(int(t))
                if int(t) in stop_ids:
                    finished[b] = True

    del cache
    return gen


def _build_multi_needle_ruler_batch(
    tokenizer,
    segments: list[tuple[str, str]],
    target_tokens: int,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Construct 5 trials x 8 confusable shard records per context, querying 4 keys per trial (= 20 queries)."""
    shard_keys = [
        "AUTH-NODE-01",
        "AUTH-NODE-02",
        "CACHE-NODE-01",
        "CACHE-NODE-02",
        "LEDGER-NODE-01",
        "LEDGER-NODE-02",
        "ROUTER-NODE-01",
        "ROUTER-NODE-02",
    ]
    depths = [0.08, 0.19, 0.31, 0.43, 0.56, 0.68, 0.80, 0.91]
    query_subsets = [
        [0, 2, 5, 7],
        [1, 3, 4, 6],
        [0, 3, 5, 6],
        [1, 2, 4, 7],
        [0, 1, 6, 7],
    ]

    batch_rows: list[list[int]] = []
    trial_metas: list[dict[str, Any]] = []

    for trial_idx in range(5):
        rng = random.Random(202600 + target_tokens + trial_idx * 37)
        needles: list[tuple[str, str]] = []
        for sk in shard_keys:
            val = f"{rng.randint(0, 0xFFFF):04X}-{rng.randint(0, 0xFFFF):04X}-{rng.randint(0, 0xFFFF):04X}"
            needles.append((sk, val))

        q_idxs = query_subsets[trial_idx]
        q_keys_str = ", ".join(needles[i][0] for i in q_idxs)
        marker = "__RULER_HAYSTACK_SLOT__"
        user_msg = (
            f"{marker}\n\n"
            f"Based strictly on the CLUSTER_VAULT_RECORD entries above, retrieve the exact 14-character token "
            f"for each of these 4 shard keys in order: {q_keys_str}.\n"
            f"Format each line as `KEY: XXXX-YYYY-ZZZZ` with no extra explanation."
        )
        tpl = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        pre_s, post_s = tpl.split(marker)
        pre_ids = tokenizer.encode(pre_s, add_special_tokens=False)
        post_ids = tokenizer.encode(post_s, add_special_tokens=False)

        needle_toks = [
            tokenizer.encode(
                f"\n>>> [CLUSTER_VAULT_RECORD key={k_id}]: token={val} <<<\n", add_special_tokens=False
            )
            for k_id, val in needles
        ]
        budget = target_tokens - len(pre_ids) - len(post_ids) - sum(len(nt) for nt in needle_toks)
        seg_name, seg_txt = segments[trial_idx]
        filler_ids = tokenizer.encode(seg_txt, add_special_tokens=False)[64:]
        while len(filler_ids) < budget:
            filler_ids = filler_ids + filler_ids
        filler_ids = filler_ids[:budget]

        body_ids: list[int] = []
        prev = 0
        for nt, d in zip(needle_toks, depths):
            pos = int(budget * d)
            body_ids.extend(filler_ids[prev:pos])
            body_ids.extend(nt)
            prev = pos
        body_ids.extend(filler_ids[prev:])

        full_ids = pre_ids + body_ids + post_ids
        assert len(full_ids) == target_tokens, f"Expected {target_tokens}, got {len(full_ids)}"
        batch_rows.append(full_ids)
        trial_metas.append(
            {
                "trial": trial_idx,
                "haystack_domain": seg_name,
                "queried_keys": [needles[i][0] for i in q_idxs],
                "expected_values": [needles[i][1] for i in q_idxs],
            }
        )

    return torch.tensor(batch_rows, dtype=torch.long), trial_metas


def _build_12_reasoning_problems(
    tokenizer,
    segments: list[tuple[str, str]],
    target_tokens: int = 2048,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """12 deterministic multi-step state/arithmetic/code-tracing tasks after a 2,048-token code prefix."""
    specs: list[tuple[str, str, str]] = [
        (
            "reg_chain_1",
            "Start with x = 47. Step 1: x = x * 13 + 29. Step 2: x = x * 7 - 185. Step 3: x = x + 34 * 19. Compute x step by step.",
            str(((47 * 13 + 29) * 7 - 185) + 34 * 19),  # 4941
        ),
        (
            "reg_chain_2",
            "Start with a = 63 and b = 28. Step 1: a = a * 11 - b * 5. Step 2: b = a + 45 * 6. Step 3: c = a + b - 139. Compute c step by step.",
            str((63 * 11 - 28 * 5) + ((63 * 11 - 28 * 5) + 45 * 6) - 139),  # 1237
        ),
        (
            "reg_chain_3",
            "Start with n = 85. Step 1: n = n * 14 - 230. Step 2: n = n * 3 + 415. Step 3: n = n - 27 * 18. Compute n step by step.",
            str(((85 * 14 - 230) * 3 + 415) - 27 * 18),  # 2809
        ),
        (
            "reg_chain_4",
            "Start with p = 36, q = 19. Step 1: p = p * 15 + q * 8. Step 2: q = p - 245. Step 3: r = 2 * p + q. Compute r step by step.",
            str(2 * (36 * 15 + 19 * 8) + ((36 * 15 + 19 * 8) - 245)),  # 1831
        ),
        (
            "loop_trace_1",
            "Trace this Python snippet step by step: `s = 0\nfor k in [4, 7, 11, 15, 19]:\n    s = s + k * k - 3 * k`. What is the final value of `s`?",
            str(sum(k * k - 3 * k for k in [4, 7, 11, 15, 19])),  # 628
        ),
        (
            "loop_trace_2",
            "Trace this Python snippet step by step: `acc = 12\nfor v in [5, 8, 3, 9, 6]:\n    acc = acc * 2 - v + 4`. What is the final value of `acc`?",
            "345",  # (((((12*2-1)*2-4)*2+1)*2-5)*2-2) -> wait let's compute exact in Python!
        ),
        (
            "loop_trace_3",
            "Trace this Python snippet step by step: `x = 100\nfor i in range(1, 7):\n    x = x + i * 15 - (i % 2) * 9`. What is the final value of `x`?",
            str(100 + sum(i * 15 - (i % 2) * 9 for i in range(1, 7))),  # 388
        ),
        (
            "loop_trace_4",
            "Trace this Python snippet step by step: `vals = [14, 29, 41, 53, 68]\ntotal = sum((v - 10) * 4 for v in vals)`. What is `total`?",
            str(sum((v - 10) * 4 for v in [14, 29, 41, 53, 68])),  # 620
        ),
        (
            "ledger_1",
            "A GPU cluster pool starts with 2,400 KV blocks. Job A allocates 485 blocks, Job B allocates 730 blocks, Job C frees 215 blocks (returned to free pool), and Job D allocates 640 blocks. How many free blocks remain?",
            str(2400 - 485 - 730 + 215 - 640),  # 760
        ),
        (
            "ledger_2",
            "A paged cache stores 184 FP4 pages at 2,312 bytes each and 4 FP8 pages at 4,224 bytes each per head. For 1 head, how many total bytes are used?",
            str(184 * 2312 + 4 * 4224),  # 442304
        ),
        (
            "ledger_3",
            "A batch processes 8 sequences. Four sequences have 320 tokens each, three sequences have 512 tokens each, and one sequence has 784 tokens. If each page holds 16 tokens, how many total pages are allocated across all 8 sequences?",
            str((4 * 320 + 3 * 512 + 784) // 16),  # 225
        ),
        (
            "ledger_4",
            "A storage ring receives 9 bursts of 136 packets each, drops 18 packets per burst on the first 4 bursts, and drops 7 packets per burst on the remaining 5 bursts. How many valid packets remain?",
            str(9 * 136 - 4 * 18 - 5 * 7),  # 1117
        ),
    ]
    # Compute loop_trace_2 deterministically in Python so ground truth is 100% bug-free
    acc_val = 12
    for v_item in [5, 8, 3, 9, 6]:
        acc_val = acc_val * 2 - v_item + 4
    specs[5] = (specs[5][0], specs[5][1], str(acc_val))

    rows: list[list[int]] = []
    metas: list[dict[str, Any]] = []
    for idx, (p_id, question, expected) in enumerate(specs):
        marker = "__CODE_CONTEXT_PREFIX__"
        user_msg = (
            f"Background system code context (for long-context cache prefill):\n```python\n{marker}\n```\n\n"
            f"Solve the following problem carefully step by step. End your final line with `FINAL_ANSWER: <integer>` (digits only, no commas).\n"
            f"Problem: {question}"
        )
        tpl = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        pre_s, post_s = tpl.split(marker)
        pre_ids = tokenizer.encode(pre_s, add_special_tokens=False)
        post_ids = tokenizer.encode(post_s, add_special_tokens=False)
        budget = target_tokens - len(pre_ids) - len(post_ids)
        seg_txt = segments[idx % len(segments)][1]
        filler = tokenizer.encode(seg_txt, add_special_tokens=False)[64 + idx * 97 :]
        while len(filler) < budget:
            filler = filler + filler
        full_ids = pre_ids + filler[:budget] + post_ids
        assert len(full_ids) == target_tokens
        rows.append(full_ids)
        metas.append({"id": p_id, "expected": expected})

    return torch.tensor(rows, dtype=torch.long), metas


def _extract_final_int(text: str) -> str | None:
    cleaned = text.replace(",", "")
    m = re.findall(r"FINAL_ANSWER\s*:\s*(-?\d+)", cleaned)
    if m:
        return m[-1]
    boxed = re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", cleaned)
    if boxed:
        return boxed[-1]
    nums = re.findall(r"-?\d+", cleaned)
    return nums[-1] if nums else None


@torch.inference_mode()
def evaluate_qwen3_quality(
    model_dir: str | Path,
    kl_context_lengths: list[int] | None = None,
    continuation_tokens: int = 256,
    needle_lengths: list[int] | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if kl_context_lengths is None:
        kl_context_lengths = [2048, 4096, 8192]
    if needle_lengths is None:
        needle_lengths = [4096, 16384]

    dev = torch.device(device)
    _clear_cuda()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(dev)
    model.eval()

    stop_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        stop_ids.add(int(tokenizer.eos_token_id))
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    if isinstance(gen_eos, int):
        stop_ids.add(gen_eos)
    elif isinstance(gen_eos, list):
        stop_ids.update(int(x) for x in gen_eos)

    num_layers = model.config.num_hidden_layers
    num_q_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads
    k_norm_weights = [layer.self_attn.k_norm.weight.detach().cpu() for layer in model.model.layers]

    # 1. Five Disjoint Domain Segments x 256 Steps = 1,280 Predicted Tokens per (ctx_len, policy)
    segments = _build_5_disjoint_code_segments(min_chars_per_seg=120000)
    num_segments = len(segments)
    seg_token_pools = [
        (seg_name, tokenizer.encode(seg_txt, add_special_tokens=True)[64:])
        for seg_name, seg_txt in segments
    ]

    policies: list[PolicyName] = ["fp8_e4m3", "naive_e2m1", "h32_e2m1", "dovetail_sm89"]
    kl_results: dict[str, Any] = {}

    for ctx_len in kl_context_lengths:
        print(f"  [quality] 1,280-token teacher-forced KL/PPL at ctx_len={ctx_len}...", flush=True)
        total_seq = ctx_len + continuation_tokens
        batch_seqs = torch.tensor(
            [tok_pool[:total_seq] for _, tok_pool in seg_token_pools],
            dtype=torch.long,
            device=dev,
        )  # [5, ctx_len + 256]
        prompt_ids = batch_seqs[:, :ctx_len]
        cont_ids = batch_seqs[:, ctx_len:total_seq]

        # Compute exact BF16 teacher-forced reference logits [5, 256, vocab] stored on CPU FP32
        ref_logits_cpu: list[torch.Tensor] = []
        bf16_seg_nlls: list[float] = []
        for b in range(num_segments):
            ref_out = model(batch_seqs[b : b + 1], use_cache=False, logits_to_keep=continuation_tokens + 1)
            rl = ref_out.logits[0, :-1, :].float()
            rlp = F.log_softmax(rl, dim=-1)
            seg_nll = F.nll_loss(rlp, cont_ids[b]).item()
            bf16_seg_nlls.append(seg_nll)
            ref_logits_cpu.append(rl.cpu())
            del ref_out, rl, rlp
        _clear_cuda()

        bf16_mean_nll = sum(bf16_seg_nlls) / num_segments
        bf16_ppl = math.exp(bf16_mean_nll)
        len_row: dict[str, Any] = {
            "num_segments": num_segments,
            "continuation_tokens_per_segment": continuation_tokens,
            "total_evaluated_tokens": num_segments * continuation_tokens,
            "segment_domains": [s[0] for s in seg_token_pools],
            "bf16_reference": {
                "total_evaluated_tokens": num_segments * continuation_tokens,
                "continuation_ppl": round(bf16_ppl, 4),
                "continuation_nll": round(bf16_mean_nll, 5),
                "per_segment_ppl": {
                    seg_token_pools[b][0]: round(math.exp(bf16_seg_nlls[b]), 4) for b in range(num_segments)
                },
            },
        }

        for pol in policies:
            cache = AllotropeMixedPrecisionKVCache(
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                num_q_heads=num_q_heads,
                policy=pol,
                max_seq_len=total_seq + 32,
                batch_size=num_segments,
                k_norm_weights=k_norm_weights,
                device=dev,
                shuffle_pages=True,
            )
            first_lgs: list[torch.Tensor] = []
            for b in range(num_segments):
                lg_b = _prefill_qwen3_into_paged_cache(
                    model, prompt_ids[b : b + 1], cache, batch_idx=b, reset_cache=(b == 0)
                )
                first_lgs.append(lg_b[0].cpu())

            # Batched 255-step decode across all 5 segments simultaneously (live FP8->FP4 demotions!)
            step_lgs_cpu: list[torch.Tensor] = [torch.stack(first_lgs, dim=0)]  # list of [5, vocab]
            for step in range(continuation_tokens - 1):
                nxt_tok = cont_ids[:, step : step + 1]  # [5, 1]
                lg_batch = _decode_one_step_qwen3_paged(model, nxt_tok, cache)
                step_lgs_cpu.append(lg_batch.cpu())

            kv_mib_per_seq = round(cache.total_active_kv_bytes(0) / (1024**2), 2)
            del cache
            _clear_cuda()

            # Stack to [5, 256, vocab] and evaluate exact FP32 KL / Top-1 / Top-5 / NLL per segment on GPU
            cand_all_cpu = torch.stack(step_lgs_cpu, dim=1)  # [5, 256, vocab]
            del step_lgs_cpu

            all_kls: list[torch.Tensor] = []
            top1_hits = 0
            top5_hits = 0
            seg_nlls: list[float] = []
            per_seg_kl: dict[str, float] = {}
            per_seg_ppl: dict[str, float] = {}

            for b in range(num_segments):
                seg_name = seg_token_pools[b][0]
                rl_g = ref_logits_cpu[b].to(dev)
                cl_g = cand_all_cpu[b].to(dev)
                rlp = F.log_softmax(rl_g, dim=-1)
                rp = rlp.exp()
                clp = F.log_softmax(cl_g, dim=-1)

                kl_tok = (rp * (rlp - clp)).sum(dim=-1)  # [256]
                all_kls.append(kl_tok.cpu())
                per_seg_kl[seg_name] = round(kl_tok.mean().item(), 6)

                ref_t1 = rl_g.argmax(dim=-1)
                cand_t1 = cl_g.argmax(dim=-1)
                top1_hits += int((cand_t1 == ref_t1).sum().item())
                cand_t5 = cl_g.topk(5, dim=-1).indices
                top5_hits += int((cand_t5 == ref_t1.unsqueeze(-1)).any(dim=-1).sum().item())

                s_nll = F.nll_loss(clp, cont_ids[b]).item()
                seg_nlls.append(s_nll)
                per_seg_ppl[seg_name] = round(math.exp(min(20.0, s_nll)), 4)
                del rl_g, cl_g, rlp, rp, clp

            flat_kl = torch.cat(all_kls, dim=0)  # [1280]
            total_toks = num_segments * continuation_tokens
            cand_mean_nll = sum(seg_nlls) / num_segments
            cand_ppl = math.exp(min(20.0, cand_mean_nll))

            len_row[pol] = {
                "total_evaluated_tokens": total_toks,
                "mean_kl_nats": round(flat_kl.mean().item(), 6),
                "p95_kl_nats": round(torch.quantile(flat_kl, 0.95).item(), 6),
                "p99_kl_nats": round(torch.quantile(flat_kl, 0.99).item(), 6),
                "max_kl_nats": round(flat_kl.max().item(), 6),
                "top1_agreement": round(top1_hits / total_toks, 4),
                "top5_agreement": round(top5_hits / total_toks, 4),
                "continuation_nll": round(cand_mean_nll, 5),
                "continuation_ppl": round(cand_ppl, 4),
                "delta_ppl": round(cand_ppl - bf16_ppl, 4),
                "kv_mib_per_seq": kv_mib_per_seq,
                "per_segment_mean_kl": per_seg_kl,
                "per_segment_ppl": per_seg_ppl,
            }
            del cand_all_cpu, flat_kl
            _clear_cuda()

        del ref_logits_cpu
        _clear_cuda()
        kl_results[str(ctx_len)] = len_row

    # 2. Multi-Needle RULER-Style Key-Value Retrieval (8 confusable shards/ctx, 4 queried x 5 trials = 20 queries/length)
    needle_results: dict[str, Any] = {}
    all_eval_modes: list[str] = ["bf16_reference", "fp8_e4m3", "naive_e2m1", "h32_e2m1", "dovetail_sm89"]

    for n_len in needle_lengths:
        print(f"  [quality] 20-query Multi-Needle RULER retrieval at ctx_len={n_len}...", flush=True)
        p_batch_cpu, trial_metas = _build_multi_needle_ruler_batch(tokenizer, segments, n_len)
        p_batch = p_batch_cpu.to(dev)  # [5, n_len]
        n_row: dict[str, Any] = {
            "needles_embedded_per_context": 8,
            "queries_per_trial": 4,
            "num_trials": 5,
            "total_queries": 20,
            "modes": {},
        }
        bf16_trial_hits: list[list[bool]] = []
        bf16_trial_texts: list[str] = []

        for mode_name in all_eval_modes:
            _clear_cuda()
            if mode_name == "bf16_reference":
                gen_ids = _run_batched_greedy_generation_bf16(model, p_batch, max_new_tokens=128, stop_ids=stop_ids)
            else:
                gen_ids = _run_batched_greedy_generation_paged(
                    model, p_batch, mode_name, k_norm_weights, max_new_tokens=128, stop_ids=stop_ids  # type: ignore[arg-type]
                )

            exact_hits = 0
            agree_with_bf16 = 0
            trials_out: list[dict[str, Any]] = []
            for t_idx, (t_toks, meta) in enumerate(zip(gen_ids, trial_metas)):
                clean_toks = [tid for tid in t_toks if tid not in stop_ids]
                txt = tokenizer.decode(clean_toks, skip_special_tokens=True).strip()
                hit_flags = [exp_v in txt for exp_v in meta["expected_values"]]
                exact_hits += sum(int(h) for h in hit_flags)
                if mode_name == "bf16_reference":
                    bf16_trial_hits.append(hit_flags)
                    bf16_trial_texts.append(txt)
                    agree_with_bf16 += 4
                else:
                    agree_with_bf16 += sum(
                        int(h == bh) for h, bh in zip(hit_flags, bf16_trial_hits[t_idx])
                    )
                trials_out.append(
                    {
                        "trial": t_idx,
                        "domain": meta["haystack_domain"],
                        "hits_out_of_4": sum(int(h) for h in hit_flags),
                        "expected": meta["expected_values"],
                        "output_preview": txt[:140],
                    }
                )

            n_row["modes"][mode_name] = {
                "exact_hits": exact_hits,
                "total_queries": 20,
                "accuracy": round(exact_hits / 20.0, 4),
                "query_outcome_agreement_vs_bf16": round(agree_with_bf16 / 20.0, 4),
                "exact_full_response_matches_vs_bf16": sum(
                    1 for t_idx, tr in enumerate(trials_out) if (mode_name == "bf16_reference" or (tokenizer.decode([tid for tid in gen_ids[t_idx] if tid not in stop_ids], skip_special_tokens=True).strip() == bf16_trial_texts[t_idx]))
                ),
                "trials": trials_out,
            }
        del p_batch
        _clear_cuda()
        needle_results[str(n_len)] = n_row

    # 3. 12-Problem Long-Context Deterministic Multi-Step Reasoning Consistency (2,048-tok prefix + 224 greedy CoT steps)
    print("  [quality] 12-problem long-context multi-step reasoning consistency...", flush=True)
    prob_ids_cpu, prob_metas = _build_12_reasoning_problems(tokenizer, segments, target_tokens=2048)
    reasoning_modes: dict[str, Any] = {}
    bf16_prob_toks: list[list[int]] = []
    bf16_prob_preds: list[str | None] = []

    for mode_name in all_eval_modes:
        _clear_cuda()
        mode_gen_toks: list[list[int]] = []
        # Run 12 problems in 2 batches of 6
        for start in (0, 6):
            chunk_gpu = prob_ids_cpu[start : start + 6].to(dev)
            if mode_name == "bf16_reference":
                g_chunk = _run_batched_greedy_generation_bf16(
                    model, chunk_gpu, max_new_tokens=224, stop_ids=stop_ids
                )
            else:
                g_chunk = _run_batched_greedy_generation_paged(
                    model, chunk_gpu, mode_name, k_norm_weights, max_new_tokens=224, stop_ids=stop_ids  # type: ignore[arg-type]
                )
            mode_gen_toks.extend(g_chunk)
            del chunk_gpu
            _clear_cuda()

        correct = 0
        ans_agree_bf16 = 0
        tok_matches = 0
        tok_compared = 0
        total_gen_tokens = 0
        prob_records: list[dict[str, Any]] = []

        for p_idx, (g_toks, meta) in enumerate(zip(mode_gen_toks, prob_metas)):
            clean_toks = [tid for tid in g_toks if tid not in stop_ids]
            total_gen_tokens += len(clean_toks)
            txt = tokenizer.decode(clean_toks, skip_special_tokens=True).strip()
            pred = _extract_final_int(txt)
            is_ok = pred == meta["expected"]
            correct += int(is_ok)

            if mode_name == "bf16_reference":
                bf16_prob_toks.append(clean_toks)
                bf16_prob_preds.append(pred)
                ans_agree_bf16 += 1
                tok_matches += len(clean_toks)
                tok_compared += len(clean_toks)
            else:
                ref_t = bf16_prob_toks[p_idx]
                ans_agree_bf16 += int(pred == bf16_prob_preds[p_idx])
                cmp_len = max(len(ref_t), len(clean_toks), 1)
                min_len = min(len(ref_t), len(clean_toks))
                tok_matches += sum(1 for a, b in zip(ref_t[:min_len], clean_toks[:min_len]) if a == b)
                tok_compared += cmp_len

            prob_records.append(
                {
                    "id": meta["id"],
                    "expected": meta["expected"],
                    "predicted": pred,
                    "correct": is_ok,
                    "generated_tokens": len(clean_toks),
                }
            )

        reasoning_modes[mode_name] = {
            "exact_correct": correct,
            "total_problems": len(prob_metas),
            "accuracy": round(correct / len(prob_metas), 4),
            "final_answer_agreement_vs_bf16": round(ans_agree_bf16 / len(prob_metas), 4),
            "greedy_token_agreement_vs_bf16": round(tok_matches / max(1, tok_compared), 4),
            "total_generated_reasoning_tokens": total_gen_tokens,
            "problems": prob_records,
        }

    del model
    _clear_cuda()
    return {
        "model_architecture": "Qwen3ForCausalLM",
        "num_layers": num_layers,
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "num_segments": num_segments,
        "continuation_tokens_per_segment": continuation_tokens,
        "evaluated_tokens_per_context_length": num_segments * continuation_tokens,
        "teacher_forced_kl_and_ppl": kl_results,
        "multi_needle_ruler_retrieval": needle_results,
        "long_context_reasoning_consistency": {
            "prompt_context_tokens": 2048,
            "max_reasoning_tokens_per_problem": 224,
            "num_problems": len(prob_metas),
            "modes": reasoning_modes,
        },
    }


def _worker_cli() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--_vllm-worker", type=str, required=True)
    parser.add_argument("--_model", type=str, required=True)
    args = parser.parse_args()
    res = _vllm_subprocess_worker(args._vllm_worker, args._model)
    print("__VLLM_WORKER_JSON__:" + json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_worker_cli())
