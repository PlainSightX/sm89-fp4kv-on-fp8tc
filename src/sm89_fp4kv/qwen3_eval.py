"""End-to-end Qwen3-1.7B quality, 4K..128K decode latency, and PD wire-transfer benchmarks."""

from __future__ import annotations

import gc
import math
import socket
import threading
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .cache import (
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
# Suite 1: 28-Layer Paged Decode Latency & Effective HBM Bandwidth (4K .. 128K)
# -----------------------------------------------------------------------------
def benchmark_decode_scaling(
    lengths: list[int] | None = None,
    num_layers: int = 28,
    num_q_heads: int = 16,
    num_kv_heads: int = 8,
    device: str = "cuda",
) -> dict[str, Any]:
    if lengths is None:
        lengths = [4096, 8192, 16384, 32768, 65536, 131072]

    dev = torch.device(device)
    total_vram_mib = round(torch.cuda.get_device_properties(dev).total_memory / (1024 * 1024), 1)
    gpu_name = torch.cuda.get_device_name(dev)

    results: dict[str, Any] = {
        "gpu_name": gpu_name,
        "total_vram_mib": total_vram_mib,
        "num_layers": num_layers,
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": HEAD_DIM,
        "lengths": lengths,
        "modes": {},
    }

    # 1. BF16 PyTorch SDPA baseline across all 28 layers
    bf16_rows: dict[str, Any] = {}
    for seq_len in lengths:
        _clear_cuda()
        bf16_bytes = num_layers * 2 * seq_len * num_kv_heads * HEAD_DIM * 2
        bf16_gib = bf16_bytes / (1024**3)
        try:
            k_layers = [
                torch.randn((1, num_kv_heads, seq_len, HEAD_DIM), dtype=torch.bfloat16, device=dev)
                for _ in range(num_layers)
            ]
            v_layers = [
                torch.randn((1, num_kv_heads, seq_len, HEAD_DIM), dtype=torch.bfloat16, device=dev)
                for _ in range(num_layers)
            ]
            q = torch.randn((1, num_q_heads, 1, HEAD_DIM), dtype=torch.bfloat16, device=dev)

            def _run_bf16() -> None:
                for l_idx in range(num_layers):
                    F.scaled_dot_product_attention(
                        q, k_layers[l_idx], v_layers[l_idx], enable_gqa=True
                    )

            med_ms, mean_ms = _cuda_median_ms(_run_bf16, warmup=6, iters=20)
            eff_gbps = (bf16_bytes / 1e9) / (med_ms / 1e3)
            bf16_rows[str(seq_len)] = {
                "status": "ok",
                "kv_mib": round(bf16_bytes / (1024**2), 2),
                "kv_gib": round(bf16_gib, 3),
                "bytes_per_token": bf16_bytes // seq_len,
                "median_28layer_ms": round(med_ms, 3),
                "mean_28layer_ms": round(mean_ms, 3),
                "per_layer_us": round(med_ms * 1000.0 / num_layers, 2),
                "effective_hbm_gbps": round(eff_gbps, 2),
            }
            del k_layers, v_layers, q
        except torch.cuda.OutOfMemoryError:
            _clear_cuda()
            # Measure 1-layer * 28 extrapolated kernel time for reference while marking 28-layer resident OOM
            k1 = torch.randn((1, num_kv_heads, seq_len, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            v1 = torch.randn((1, num_kv_heads, seq_len, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            q1 = torch.randn((1, num_q_heads, 1, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            med1, _ = _cuda_median_ms(
                lambda: F.scaled_dot_product_attention(q1, k1, v1, enable_gqa=True),
                warmup=6,
                iters=20,
            )
            del k1, v1, q1
            bf16_rows[str(seq_len)] = {
                "status": "oom_28layer_resident",
                "kv_mib": round(bf16_bytes / (1024**2), 2),
                "kv_gib": round(bf16_gib, 3),
                "bytes_per_token": bf16_bytes // seq_len,
                "median_28layer_ms": None,
                "extrapolated_1layer_x28_ms": round(med1 * num_layers, 3),
            }
        _clear_cuda()
    results["modes"]["bf16_sdpa"] = bf16_rows

    # 2. SM89 FP8 Tensor-Core Paged Modes: fp8_e4m3, naive_e2m1, dovetail_sm89
    policies: list[PolicyName] = ["fp8_e4m3", "naive_e2m1", "dovetail_sm89"]
    dummy_knorm = [torch.ones((HEAD_DIM,), dtype=torch.float32) for _ in range(num_layers)]

    for pol in policies:
        pol_rows: dict[str, Any] = {}
        for seq_len in lengths:
            _clear_cuda()
            try:
                cache = AllotropeMixedPrecisionKVCache(
                    num_layers=num_layers,
                    num_kv_heads=num_kv_heads,
                    num_q_heads=num_q_heads,
                    policy=pol,
                    max_seq_len=seq_len,
                    batch_size=1,
                    k_norm_weights=dummy_knorm,
                    max_splits=64,
                    device=dev,
                    shuffle_pages=True,
                )
                chunk = 16384
                for l_idx in range(num_layers):
                    rem = seq_len
                    while rem > 0:
                        step = min(chunk, rem)
                        kc = torch.randn((step, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=dev)
                        vc = torch.randn((step, num_kv_heads, HEAD_DIM), dtype=torch.bfloat16, device=dev)
                        cache.append_layer_kv(l_idx, kc, vc)
                        del kc, vc
                        rem -= step
                    cache.layers[l_idx].sync_metadata_to_gpu()

                q = torch.randn((1, num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device=dev)

                def _run_paged() -> None:
                    for l_idx in range(num_layers):
                        cache.decode_layer(l_idx, q)

                med_ms, mean_ms = _cuda_median_ms(_run_paged, warmup=8, iters=25)
                kv_bytes = cache.total_active_kv_bytes(0)
                fp4_pg, fp8_pg = cache.layers[0].tier_page_counts(0)
                phys_gbps = (kv_bytes / 1e9) / (med_ms / 1e3)
                bf16_eq_bytes = num_layers * 2 * seq_len * num_kv_heads * HEAD_DIM * 2
                eq_gbps = (bf16_eq_bytes / 1e9) / (med_ms / 1e3)

                bf16_ref = bf16_rows[str(seq_len)]
                bf16_ms = bf16_ref.get("median_28layer_ms") or bf16_ref.get("extrapolated_1layer_x28_ms")
                speedup = round(bf16_ms / med_ms, 2) if bf16_ms else None

                pol_rows[str(seq_len)] = {
                    "status": "ok",
                    "kv_mib": round(kv_bytes / (1024**2), 2),
                    "kv_gib": round(kv_bytes / (1024**3), 3),
                    "bytes_per_token": round(kv_bytes / seq_len, 1),
                    "compression_vs_bf16": round(bf16_eq_bytes / kv_bytes, 2),
                    "fp4_pages_per_layer": fp4_pg,
                    "fp8_pages_per_layer": fp8_pg,
                    "median_28layer_ms": round(med_ms, 3),
                    "mean_28layer_ms": round(mean_ms, 3),
                    "per_layer_us": round(med_ms * 1000.0 / num_layers, 2),
                    "physical_hbm_gbps": round(phys_gbps, 2),
                    "bf16_equiv_gbps": round(eq_gbps, 2),
                    "speedup_vs_bf16": speedup,
                }
                del cache, q
            except torch.cuda.OutOfMemoryError:
                pol_rows[str(seq_len)] = {"status": "oom_28layer_resident"}
            _clear_cuda()
        results["modes"][pol] = pol_rows

    return results


# -----------------------------------------------------------------------------
# Suite 2: Real Qwen3-1.7B Teacher-Forced KL, Perplexity & Needle Retrieval
# -----------------------------------------------------------------------------
def _build_technical_corpus_text(min_chars: int = 90000) -> str:
    """Assemble a deterministic, non-repetitive real-world code & technical docstring corpus
    from Python's built-in standard library modules (zero external download, realistic entropy).
    """
    import argparse
    import ast
    import collections
    import difflib
    import functools
    import heapq
    import inspect
    import statistics

    modules = [ast, difflib, statistics, argparse, collections, functools, heapq]
    chunks: list[str] = []
    for mod in modules:
        chunks.append(f"# Module: {mod.__name__}\n")
        chunks.append(inspect.getsource(mod))
        if sum(len(c) for c in chunks) >= min_chars:
            break
    return "\n".join(chunks)[: max(min_chars, 90000)]


def _build_needle_prompt(tokenizer, target_tokens: int, depth_frac: float, passkey: str) -> list[int]:
    needle = (
        f"\n\n>>> CRITICAL VAULT RECORD: The 6-digit emergency override passkey is {passkey}. <<<\n\n"
    )
    question = (
        "\n\nBased on the CRITICAL VAULT RECORD above, what is the 6-digit emergency override passkey?\n"
        "The 6-digit emergency override passkey is "
    )

    needle_ids = tokenizer.encode(needle, add_special_tokens=False)
    q_ids = tokenizer.encode(question, add_special_tokens=False)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    budget = max(128, target_tokens - len(bos) - len(needle_ids) - len(q_ids))

    # Build varied, non-periodic telemetry/code background so 16K context avoids degenerate token loops
    haystack_text = _build_technical_corpus_text(min_chars=budget * 6)
    filler_ids = tokenizer.encode(haystack_text, add_special_tokens=False)
    while len(filler_ids) < budget:
        filler_ids = filler_ids + filler_ids
    filler_ids = filler_ids[:budget]

    split_pos = int(len(filler_ids) * max(0.02, min(0.96, depth_frac)))
    return bos + filler_ids[:split_pos] + needle_ids + filler_ids[split_pos:] + q_ids


@torch.inference_mode()
def _prefill_qwen3_into_paged_cache(
    model,
    input_ids: torch.Tensor,
    cache: AllotropeMixedPrecisionKVCache,
) -> torch.Tensor:
    """Run exact BF16 causal prefill on `input_ids` [1, L], writing each layer's post-RoPE KV
    directly into `cache` and discarding temporary BF16 KV tensors per layer (`O(1)` layer KV memory).
    Returns last-token logits [1, vocab_size] in FP32.
    """
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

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

        # Store post-RoPE [seq_len, num_kv_heads, 128] into compressed paged slabs
        cache.append_layer_kv(layer_idx, k[0].transpose(0, 1), v[0].transpose(0, 1))

        # Causal prefill attention via FlashAttention-2 SDPA, then free temporary BF16 q/k/v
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
    token_id: torch.Tensor,  # [1, 1]
    cache: AllotropeMixedPrecisionKVCache,
) -> torch.Tensor:
    """Run one decode step through all 28 Qwen3 layers using SM89 FP8 Tensor-Core paged KV cache."""
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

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
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Append new token KV (automatically demotes exiting Recent-FP8 pages -> FP4 body!)
        cache.append_layer_kv(layer_idx, k[0].transpose(0, 1), v[0].transpose(0, 1))
        attn_out = cache.decode_layer(layer_idx, q[:, :, 0, :], softmax_scale=attn.scaling)
        hidden_states = residual + attn.o_proj(attn_out.view(1, 1, -1))

        residual = hidden_states
        hidden_states = residual + decoder_layer.mlp(decoder_layer.post_attention_layernorm(hidden_states))

    logits = model.lm_head(base.norm(hidden_states))[:, 0, :].float()
    return logits


@torch.inference_mode()
def evaluate_qwen3_quality(
    model_dir: str | Path,
    kl_context_lengths: list[int] | None = None,
    continuation_tokens: int = 48,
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

    num_layers = model.config.num_hidden_layers
    num_q_heads = model.config.num_attention_heads
    num_kv_heads = model.config.num_key_value_heads
    k_norm_weights = [layer.self_attn.k_norm.weight.detach().cpu() for layer in model.model.layers]

    corpus = _build_technical_corpus_text()
    all_ids = tokenizer.encode(corpus, add_special_tokens=True)

    policies: list[PolicyName] = ["fp8_e4m3", "naive_e2m1", "h32_e2m1", "dovetail_sm89"]
    kl_results: dict[str, Any] = {}

    for ctx_len in kl_context_lengths:
        total_seq = ctx_len + continuation_tokens
        seq_ids = torch.tensor([all_ids[:total_seq]], dtype=torch.long, device=dev)
        prompt_ids = seq_ids[:, :ctx_len]
        cont_ids = seq_ids[:, ctx_len:total_seq]

        # Exact BF16 teacher-forced reference over the continuation window
        ref_out = model(seq_ids, use_cache=False, logits_to_keep=continuation_tokens + 1)
        # Logits at index 0 predict token ctx_len; index k predicts token ctx_len + k
        ref_logits = ref_out.logits[0, :-1, :].float()  # [continuation_tokens, vocab]
        ref_log_probs = F.log_softmax(ref_logits, dim=-1)
        ref_probs = ref_log_probs.exp()
        ref_top1 = ref_logits.argmax(dim=-1)
        target_toks = cont_ids[0]  # [continuation_tokens]
        bf16_nll = F.nll_loss(ref_log_probs, target_toks).item()
        del ref_out
        _clear_cuda()

        len_row: dict[str, Any] = {
            "bf16_reference": {
                "continuation_ppl": round(math.exp(bf16_nll), 4),
                "continuation_nll": round(bf16_nll, 5),
            }
        }

        for pol in policies:
            cache = AllotropeMixedPrecisionKVCache(
                num_layers=num_layers,
                num_kv_heads=num_kv_heads,
                num_q_heads=num_q_heads,
                policy=pol,
                max_seq_len=total_seq + 32,
                batch_size=1,
                k_norm_weights=k_norm_weights,
                device=dev,
                shuffle_pages=True,
            )
            first_logit = _prefill_qwen3_into_paged_cache(model, prompt_ids, cache)
            step_logits = [first_logit[0]]
            for step in range(continuation_tokens - 1):
                nxt_tok = cont_ids[:, step : step + 1]
                lg = _decode_one_step_qwen3_paged(model, nxt_tok, cache)
                step_logits.append(lg[0])

            cand_logits = torch.stack(step_logits, dim=0)  # [continuation_tokens, vocab]
            cand_log_probs = F.log_softmax(cand_logits, dim=-1)
            # KL(P_bf16 || P_cand) = sum P_bf16 * (log P_bf16 - log P_cand)
            kl_per_tok = (ref_probs * (ref_log_probs - cand_log_probs)).sum(dim=-1)
            mean_kl = kl_per_tok.mean().item()
            p95_kl = torch.quantile(kl_per_tok, 0.95).item()
            top1_agree = (cand_logits.argmax(dim=-1) == ref_top1).float().mean().item()
            cand_nll = F.nll_loss(cand_log_probs, target_toks).item()
            cand_ppl = math.exp(min(20.0, cand_nll))

            len_row[pol] = {
                "mean_kl_nats": round(mean_kl, 6),
                "p95_kl_nats": round(p95_kl, 6),
                "top1_agreement": round(top1_agree, 4),
                "continuation_ppl": round(cand_ppl, 4),
                "delta_ppl": round(cand_ppl - math.exp(bf16_nll), 4),
                "kv_mib": round(cache.total_active_kv_bytes(0) / (1024**2), 2),
            }
            del cache, cand_logits, cand_log_probs
            _clear_cuda()

        del ref_logits, ref_log_probs, ref_probs
        _clear_cuda()
        kl_results[str(ctx_len)] = len_row

    # Multi-depth Passkey / Needle-in-a-Haystack Retrieval
    depths = [0.10, 0.30, 0.50, 0.70, 0.90]
    passkeys = ["839417", "514926", "760283", "392851", "648195"]
    needle_results: dict[str, Any] = {}

    for n_len in needle_lengths:
        n_row: dict[str, Any] = {}
        prompts = [
            torch.tensor([_build_needle_prompt(tokenizer, n_len, d, pk)], dtype=torch.long, device=dev)
            for d, pk in zip(depths, passkeys)
        ]

        # Evaluate BF16 reference + compressed modes
        for mode_name in ["bf16_reference", "fp8_e4m3", "naive_e2m1", "dovetail_sm89"]:
            hits = 0
            samples: list[dict[str, Any]] = []
            for d, pk, p_ids in zip(depths, passkeys, prompts):
                if mode_name == "bf16_reference":
                    out = model(p_ids, use_cache=True, logits_to_keep=1)
                    past_kv = out.past_key_values
                    gen_toks = [int(out.logits[0, -1, :].argmax(dim=-1).item())]
                    del out
                    for _ in range(13):
                        if gen_toks[-1] == tokenizer.eos_token_id:
                            break
                        nxt = torch.tensor([[gen_toks[-1]]], dtype=torch.long, device=dev)
                        out = model(nxt, past_key_values=past_kv, use_cache=True, logits_to_keep=1)
                        past_kv = out.past_key_values
                        gen_toks.append(int(out.logits[0, -1, :].argmax(dim=-1).item()))
                        del out
                    del past_kv
                    gen_text = tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
                else:
                    cache = AllotropeMixedPrecisionKVCache(
                        num_layers=num_layers,
                        num_kv_heads=num_kv_heads,
                        num_q_heads=num_q_heads,
                        policy=mode_name,  # type: ignore[arg-type]
                        max_seq_len=p_ids.shape[1] + 32,
                        batch_size=1,
                        k_norm_weights=k_norm_weights,
                        device=dev,
                        shuffle_pages=True,
                    )
                    lg = _prefill_qwen3_into_paged_cache(model, p_ids, cache)
                    gen_toks = [int(lg.argmax(dim=-1).item())]
                    for _ in range(13):
                        if gen_toks[-1] == tokenizer.eos_token_id:
                            break
                        nxt = torch.tensor([[gen_toks[-1]]], dtype=torch.long, device=dev)
                        lg = _decode_one_step_qwen3_paged(model, nxt, cache)
                        gen_toks.append(int(lg.argmax(dim=-1).item()))
                    gen_text = tokenizer.decode(gen_toks, skip_special_tokens=True).strip()
                    del cache
                ok = pk in gen_text
                hits += int(ok)
                samples.append({"depth": d, "expected": pk, "output": gen_text[:32], "hit": ok})
                _clear_cuda()
            n_row[mode_name] = {
                "exact_hits": hits,
                "total": len(depths),
                "accuracy": round(hits / len(depths), 4),
                "trials": samples,
            }
        needle_results[str(n_len)] = n_row

    del model
    _clear_cuda()
    return {
        "model_architecture": "Qwen3ForCausalLM",
        "num_layers": num_layers,
        "num_q_heads": num_q_heads,
        "num_kv_heads": num_kv_heads,
        "continuation_tokens": continuation_tokens,
        "teacher_forced_kl_and_ppl": kl_results,
        "needle_passkey_retrieval": needle_results,
    }


# -----------------------------------------------------------------------------
# Suite 3: Prefill-to-Decode (PD) Disaggregation KV Wire-Transfer Benchmark
# -----------------------------------------------------------------------------
def _loopback_tcp_roundtrip(src_view: memoryview, dst_view: memoryview) -> None:
    total = len(src_view)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def _receiver() -> None:
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        recvd = 0
        while recvd < total:
            n = conn.recv_into(dst_view[recvd:], total - recvd)
            if n == 0:
                break
            recvd += n
        conn.close()
        srv.close()

    th = threading.Thread(target=_receiver, daemon=True)
    th.start()
    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cli.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    cli.connect(("127.0.0.1", port))
    cli.sendall(src_view)
    cli.close()
    th.join()


def benchmark_pd_wire_transfer(
    lengths: list[int] | None = None,
    num_layers: int = 28,
    num_q_heads: int = 16,
    num_kv_heads: int = 8,
    device: str = "cuda",
) -> dict[str, Any]:
    if lengths is None:
        lengths = [4096, 16384, 32768]

    dev = torch.device(device)
    out: dict[str, Any] = {"lengths": lengths, "modes": {}}

    # 1. BF16 PD transfer baseline (28 layers D2H pinned -> loopback TCP & pinned DMA -> H2D)
    bf16_res: dict[str, Any] = {}
    for seq_len in lengths:
        _clear_cuda()
        nbytes = num_layers * 2 * seq_len * num_kv_heads * HEAD_DIM * 2
        src_gpu = torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device=dev)
        dst_gpu = torch.empty_like(src_gpu)
        pin_src = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
        pin_dst = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)

        # Warmup
        pin_src.copy_(src_gpu, non_blocking=True)
        dst_gpu.copy_(pin_src, non_blocking=True)
        torch.cuda.synchronize()

        # Pinned PCIe D2H + H2D (intra-host / RDMA-equivalent PCIe traversal)
        pcie_times: list[float] = []
        for _ in range(8):
            t0 = time.perf_counter()
            pin_src.copy_(src_gpu, non_blocking=True)
            dst_gpu.copy_(pin_src, non_blocking=True)
            torch.cuda.synchronize()
            pcie_times.append((time.perf_counter() - t0) * 1000.0)
        pcie_times.sort()

        # Full D2H -> loopback TCP socket -> H2D
        tcp_times: list[float] = []
        src_mv = memoryview(pin_src.numpy())
        dst_mv = memoryview(pin_dst.numpy())
        for _ in range(5):
            t0 = time.perf_counter()
            pin_src.copy_(src_gpu, non_blocking=False)
            _loopback_tcp_roundtrip(src_mv, dst_mv)
            dst_gpu.copy_(pin_dst, non_blocking=False)
            torch.cuda.synchronize()
            tcp_times.append((time.perf_counter() - t0) * 1000.0)
        tcp_times.sort()

        bf16_res[str(seq_len)] = {
            "wire_mib": round(nbytes / (1024**2), 2),
            "pcie_d2h_h2d_median_ms": round(pcie_times[len(pcie_times) // 2], 2),
            "loopback_tcp_e2e_median_ms": round(tcp_times[len(tcp_times) // 2], 2),
        }
        del src_gpu, dst_gpu, pin_src, pin_dst
        _clear_cuda()
    out["modes"]["bf16_raw"] = bf16_res

    # 2. Paged SM89 modes: fp8_e4m3 and dovetail_sm89 (including pack + D2H + TCP/PCIe + H2D + disjoint-page unpack + bit-exact verify)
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
            per_layer_bytes = total_bytes // num_layers
            wire_gpu_prod = torch.empty((total_bytes,), dtype=torch.uint8, device=dev)
            wire_gpu_cons = torch.empty((total_bytes,), dtype=torch.uint8, device=dev)
            pin_src = torch.empty((total_bytes,), dtype=torch.uint8, pin_memory=True)
            pin_dst = torch.empty((total_bytes,), dtype=torch.uint8, pin_memory=True)

            # Warmup & capture metadata
            metas: list[tuple[list[bool], list[int]]] = []
            for l_idx in range(num_layers):
                sl = slice(l_idx * per_layer_bytes, (l_idx + 1) * per_layer_bytes)
                tf, offs, _ = prod.layers[l_idx].pack_pd_wire_gpu(0, out_buf=wire_gpu_prod[sl])
                metas.append((tf, offs))
            pin_src.copy_(wire_gpu_prod, non_blocking=True)
            wire_gpu_cons.copy_(pin_src, non_blocking=True)
            for l_idx in range(num_layers):
                sl = slice(l_idx * per_layer_bytes, (l_idx + 1) * per_layer_bytes)
                cons.layers[l_idx].unpack_pd_wire_gpu(seq_len, metas[l_idx][0], metas[l_idx][1], wire_gpu_cons[sl], 0)
            torch.cuda.synchronize()

            # Verify bitwise decode equivalence between Producer and Consumer on disjoint physical pages
            q_probe = torch.randn((1, num_q_heads, HEAD_DIM), dtype=torch.bfloat16, device=dev)
            bitwise_ok = True
            for l_idx in range(num_layers):
                o_p = prod.decode_layer(l_idx, q_probe)
                o_c = cons.decode_layer(l_idx, q_probe)
                if not torch.equal(o_p, o_c):
                    bitwise_ok = False
                    break

            pcie_times = []
            for _ in range(8):
                t0 = time.perf_counter()
                for l_idx in range(num_layers):
                    sl = slice(l_idx * per_layer_bytes, (l_idx + 1) * per_layer_bytes)
                    prod.layers[l_idx].pack_pd_wire_gpu(0, out_buf=wire_gpu_prod[sl])
                pin_src.copy_(wire_gpu_prod, non_blocking=True)
                wire_gpu_cons.copy_(pin_src, non_blocking=True)
                for l_idx in range(num_layers):
                    sl = slice(l_idx * per_layer_bytes, (l_idx + 1) * per_layer_bytes)
                    cons.layers[l_idx].unpack_pd_wire_gpu(seq_len, metas[l_idx][0], metas[l_idx][1], wire_gpu_cons[sl], 0)
                torch.cuda.synchronize()
                pcie_times.append((time.perf_counter() - t0) * 1000.0)
            pcie_times.sort()

            tcp_times = []
            src_mv = memoryview(pin_src.numpy())
            dst_mv = memoryview(pin_dst.numpy())
            for _ in range(5):
                t0 = time.perf_counter()
                for l_idx in range(num_layers):
                    sl = slice(l_idx * per_layer_bytes, (l_idx + 1) * per_layer_bytes)
                    prod.layers[l_idx].pack_pd_wire_gpu(0, out_buf=wire_gpu_prod[sl])
                pin_src.copy_(wire_gpu_prod, non_blocking=False)
                _loopback_tcp_roundtrip(src_mv, dst_mv)
                wire_gpu_cons.copy_(pin_dst, non_blocking=False)
                for l_idx in range(num_layers):
                    sl = slice(l_idx * per_layer_bytes, (l_idx + 1) * per_layer_bytes)
                    cons.layers[l_idx].unpack_pd_wire_gpu(seq_len, metas[l_idx][0], metas[l_idx][1], wire_gpu_cons[sl], 0)
                torch.cuda.synchronize()
                tcp_times.append((time.perf_counter() - t0) * 1000.0)
            tcp_times.sort()

            bf16_row = bf16_res[str(seq_len)]
            pcie_med = pcie_times[len(pcie_times) // 2]
            tcp_med = tcp_times[len(tcp_times) // 2]
            pol_res[str(seq_len)] = {
                "wire_mib": round(total_bytes / (1024**2), 2),
                "wire_reduction_vs_bf16": round(bf16_row["wire_mib"] / (total_bytes / (1024**2)), 2),
                "pcie_pack_d2h_h2d_unpack_median_ms": round(pcie_med, 2),
                "pcie_speedup_vs_bf16": round(bf16_row["pcie_d2h_h2d_median_ms"] / pcie_med, 2),
                "loopback_tcp_e2e_median_ms": round(tcp_med, 2),
                "tcp_speedup_vs_bf16": round(bf16_row["loopback_tcp_e2e_median_ms"] / tcp_med, 2),
                "consumer_decode_bitwise_equal": bitwise_ok,
            }
            del prod, cons, wire_gpu_prod, wire_gpu_cons, pin_src, pin_dst
            _clear_cuda()
        out["modes"][pol] = pol_res

    return out
