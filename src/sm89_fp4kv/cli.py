"""CLI entry point for sm89-fp4kv-on-fp8tc benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .qwen3_eval import (
    benchmark_decode_scaling,
    benchmark_pd_wire_transfer,
    evaluate_qwen3_quality,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Ada SM89 FP4-on-FP8-Tensor-Core KV cache & PD wire-transfer benchmarks."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional local HuggingFace Qwen3 model directory for end-to-end KL/PPL & passkey evaluation.",
    )
    parser.add_argument(
        "--skip-decode-scaling",
        action="store_true",
        help="Skip 4K..128K 28-layer decode latency & HBM bandwidth sweep.",
    )
    parser.add_argument(
        "--skip-pd-transfer",
        action="store_true",
        help="Skip Prefill-to-Decode wire-transfer benchmark.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/sm89_rtx4080_qwen3_17b.json"),
        help="Output JSON path (stores sanitized metrics only, never raw local model paths).",
    )
    args = parser.parse_args()

    payload: dict[str, object] = {}
    if args.output.is_file():
        try:
            payload = json.loads(args.output.read_text(encoding="utf-8"))
        except Exception:
            payload = {}

    def _save() -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if not args.skip_decode_scaling:
        print("[1/3] Running 28-layer 4K..128K paged decode latency & HBM scaling sweep...", flush=True)
        payload["decode_scaling_4k_to_128k"] = benchmark_decode_scaling()
        _save()

    if not args.skip_pd_transfer:
        print("[2/3] Running 28-layer Prefill-to-Decode (PD) wire-transfer benchmark...", flush=True)
        payload["pd_wire_transfer"] = benchmark_pd_wire_transfer()
        _save()

    if args.model is not None:
        print("[3/3] Running real Qwen3-1.7B teacher-forced KL/PPL & multi-depth passkey evaluation...", flush=True)
        payload["qwen3_end_to_end_quality"] = evaluate_qwen3_quality(args.model)
        _save()

    _save()
    print(f"[DONE] Saved sanitized results to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
