"""CLI entry point for sm89-fp4kv-on-fp8tc benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .qwen3_eval import (
    benchmark_compressed_page_dma,
    benchmark_decode_scaling,
    benchmark_vllm_v1_integration,
    evaluate_qwen3_quality,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Ada SM89 FP4-on-FP8-Tensor-Core KV cache, CUDA-Graph, vLLM V1 & Qwen3-1.7B benchmarks."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional local HuggingFace Qwen3 model directory for 1,280-token quality & vLLM V1 benchmarks.",
    )
    parser.add_argument(
        "--skip-decode-scaling",
        action="store_true",
        help="Skip 2K..128K 28-layer Eager/CUDA-Graph & batched decode scaling sweep.",
    )
    parser.add_argument(
        "--skip-page-dma",
        action="store_true",
        help="Skip compressed KV page GPU pack/unpack & pinned PCIe DMA throughput benchmark.",
    )
    parser.add_argument(
        "--skip-vllm",
        action="store_true",
        help="Skip vLLM V1 end-to-end integration & long-context concurrency benchmark.",
    )
    parser.add_argument(
        "--skip-quality",
        action="store_true",
        help="Skip Qwen3-1.7B 1,280-token KL/PPL, Multi-Needle RULER & reasoning evaluation.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Start from an empty JSON payload instead of merging into an existing output file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/sm89_rtx4080_qwen3_17b.json"),
        help="Output JSON path (stores sanitized metrics only, never raw local model paths).",
    )
    args = parser.parse_args()

    payload: dict[str, object] = {}
    if not args.fresh and args.output.is_file():
        try:
            payload = json.loads(args.output.read_text(encoding="utf-8"))
        except Exception:
            payload = {}
    # Always purge deprecated keys from earlier prototype runs
    payload.pop("decode_scaling_4k_to_128k", None)
    payload.pop("pd_wire_transfer", None)

    def _save() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if not args.skip_decode_scaling:
        print("[1/4] Running 28-layer 2K..128K Eager vs CUDAGraph & batch=1,4,8 decode sweep...", flush=True)
        payload["decode_scaling_2k_to_128k"] = benchmark_decode_scaling()
        _save()

    if not args.skip_page_dma:
        print("[2/4] Running 28-layer compressed page GPU pack/unpack & pinned PCIe DMA benchmark...", flush=True)
        payload["compressed_page_dma"] = benchmark_compressed_page_dma()
        _save()

    if args.model is not None and not args.skip_vllm:
        print("[3/4] Running live vLLM V1 Vanilla-BF16 vs Allotrope-SM89 capacity & batched generation...", flush=True)
        payload["vllm_v1_integration"] = benchmark_vllm_v1_integration(args.model)
        _save()

    if args.model is not None and not args.skip_quality:
        print("[4/4] Running Qwen3-1.7B 1,280-token KL/PPL, Multi-Needle RULER & 12-problem reasoning...", flush=True)
        payload["qwen3_end_to_end_quality"] = evaluate_qwen3_quality(args.model)
        _save()

    _save()
    print(f"[DONE] Saved sanitized results to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
