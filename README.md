# sm89-fp4kv-on-fp8tc

[中文说明 (README_ZH.md)](README_ZH.md)

Inference GPUs such as NVIDIA L20, L40S, RTX 4090/4080 (`Ada SM89`) and H20/H100 (`Hopper SM90`) provide native FP8 Tensor Cores, not Blackwell hardware FP4 Tensor Cores. This repository implements a 4-bit (`E2M1`) paged KV cache and Prefill-to-Decode (PD) wire-transfer codec that unpacks 4-bit KV pages in registers directly into `SM89` FP8 Tensor Cores, reducing KV memory and transfer payload by `3.54x` vs. BF16 (`1.83x` vs. FP8).

The design draws on two December 2026 serving papers: [Dovetail (`arXiv:2612.04377`)](https://arxiv.org/abs/2612.04377) for outlier-smoothed `FP4 -> FP8` Tensor-Core execution, and [Allotrope (`arXiv:2612.14202`)](https://arxiv.org/abs/2612.14202) for unpadded mixed-precision slab pools with live FP8-to-FP4 page demotion.

> Experimental prototype measured on a single `RTX 4080 Laptop GPU` (`12 GiB` GDDR6, `SM89`, WSL2, CUDA 12.8) with `Qwen3-1.7B` (`28` layers, `16Q / 8KV` GQA, `head_dim = 128`, `batch_size = 1`). At short contexts (`4K–8K`), Split-K launch overhead makes custom paged kernels `24%–29%` slower than PyTorch BF16 SDPA; bandwidth gains appear once KV reads dominate (`16K+`).

![Paged decode latency and effective bandwidth scaling on RTX 4080 SM89](assets/sm89_decode_scaling.svg)

---

## Main Results (`RTX 4080 Laptop 12 GiB` + `Qwen3-1.7B`)

### 1. 28-Layer Paged Decode Latency & Capacity Boundary (`batch_size = 1`)

Physical pages are randomly shuffled to reflect non-contiguous paged allocation. Values report median 28-layer decode latency (`ms`) and total 28-layer KV footprint:

| Context | BF16 SDPA (`112 KiB/tok`) | FP8-E4M3 (`57.8 KiB/tok`) | Dovetail-SM89 (`31.6 KiB/tok`) | Relative to BF16 (and In-VRAM FP8) |
|---:|---:|---:|---:|---|
| `4,096` | `1.8 ms` (`0.44 GiB`) | `2.0 ms` (`0.23 GiB`) | `2.4 ms` (`0.13 GiB`) | `0.76x` — slower (Split-K + reduce launch overhead) |
| `8,192` | `3.0 ms` (`0.88 GiB`) | `4.0 ms` (`0.45 GiB`) | `4.2 ms` (`0.25 GiB`) | `0.71x` — slower (still launch-bound at `255 MiB` KV) |
| `16,384` | `6.0 ms` (`1.75 GiB`) | `4.1 ms` (`0.90 GiB`) | `4.6 ms` (`0.50 GiB`) | `1.31x` vs. BF16 (`413 GB/s` BF16-equiv; `0.89x` vs. FP8) |
| `32,768` | `10.3 ms` (`3.50 GiB`) | `5.6 ms` (`1.80 GiB`) | `5.3 ms` (`0.99 GiB`) | `1.95x` vs. BF16 (`1.05x` vs. FP8, `-0.82 GiB` VRAM) |
| `65,536` | `19.6 ms` (`7.00 GiB`) | `11.5 ms` (`3.61 GiB`) | `9.5 ms` (`1.98 GiB`) | `2.06x` vs. BF16 (`791 GB/s` BF16-equiv; `1.21x` vs. FP8) |
| `131,072` | `288.5 ms`* (`14.00 GiB`) | `21.9 ms` (`7.22 GiB`) | `19.8 ms` (`3.95 GiB`) | `14.6x` vs. PCIe-spilled BF16 (`1.11x` vs. FP8, `-3.27 GiB` VRAM) |

*\*At `131,072` tokens, BF16 KV alone requires `14.00 GiB`, overflowing the `12.00 GiB` card into host shared memory over PCIe (`52 GB/s`). Against FP8—which still fits in VRAM at `7.22 GiB`—the gain at `128K` is `1.11x` lower decode latency while freeing `3.27 GiB` of VRAM for model weights and larger batches.*

### 2. `Qwen3-1.7B` Quality Ablation (48 Continuation Steps + Multi-Depth Passkey)

In `Qwen3-1.7B`, Layer-0 `self_attn.k_norm.weight` reaches `68.0` against a `1.98` channel median (`34.4x`). Naive 16-element `E2M1` quantization lets that single channel dictate the block scale and collapses smaller channels into the zero deadzone. Combining a RoPE-commutative pair-RMS smoother, an in-register $H_{32}$ Walsh-Hadamard rotation, and a 64-token FP8 window (`16` sink + `48` recent tokens, `+1.6 MiB` total across 28 layers) recovers calibration without offline dataset tuning:

| Context | Policy | 28-Layer KV | Mean KL vs. BF16 (nats) | Top-1 Match | Continuation PPL ($\Delta$ vs. BF16) |
|---:|---|---:|---:|---:|---:|
| `2,048` | FP8-E4M3 | `118 MiB` | `0.005` | `95.8%` | `1.38` (`+0.01`) |
| `2,048` | Naive-E2M1 (all-FP4) | `65 MiB` | `0.204` | `89.6%` | `1.78` (`+0.41`) |
| `2,048` | $H_{32}$ + Smoother (all-FP4) | `65 MiB` | `0.067` | `91.7%` | `1.52` (`+0.15`) |
| `2,048` | Dovetail-SM89 (FP4 + 64-tok FP8) | `66 MiB` | `0.011` | `97.9%` | `1.47` (`+0.10`) |
| `4,096` | FP8-E4M3 | `234 MiB` | `0.003` | `100.0%` | `14.23` (`+0.32`) |
| `4,096` | Naive-E2M1 (all-FP4) | `128 MiB` | `0.044` | `97.9%` | `16.34` (`+2.43`) |
| `4,096` | Dovetail-SM89 (FP4 + 64-tok FP8) | `130 MiB` | `0.006` | `100.0%` | `14.12` (`+0.21`) |
| `8,192` | FP8-E4M3 | `465 MiB` | `0.021` | `97.9%` | `1.60` (`+0.17`) |
| `8,192` | Naive-E2M1 (all-FP4) | `254 MiB` | `0.086` | `91.7%` | `1.76` (`+0.33`) |
| `8,192` | Dovetail-SM89 (FP4 + 64-tok FP8) | `256 MiB` | `0.032` | `95.8%` | `1.50` (`+0.06`) |

- **Passkey retrieval (`10%, 30%, 50%, 70%, 90%` depths)**: `5/5` exact 6-digit passkey recovery at both `4,096` and `16,384` tokens (`10/10` greedy continuation match with BF16).
- **Why the 64-token FP8 window is required**: On the high-entropy `4,096`-token prompt (`BF16 PPL = 13.91`), all-FP4 with $H_{32}$ alone still drifts on local tokens (`+4.14` $\Delta$PPL); keeping only the 16 sink and 48 most recent tokens in FP8 reduces $\Delta$PPL to `+0.21`.

### 3. Prefill-to-Decode (PD) KV Wire Transfer (28 Layers, Bitwise-Identical Consumer Decode)

End-to-end wall time including GPU page packing, pinned host `D2H`, transport (intra-host PCIe or loopback TCP), consumer `H2D`, and page unpacking into disjoint physical page IDs:

| Prefill Tokens | BF16 Payload | Dovetail-SM89 Payload | Intra-Host PCIe (`BF16 -> Dovetail`) | Loopback TCP (`BF16 -> Dovetail`) |
|---:|---:|---:|---:|---:|
| `4,096` | `448 MiB` | `128 MiB` (`3.50x` smaller) | `71.0 -> 26.7 ms` (`2.66x`) | `2.35 -> 0.64 s` (`3.67x`) |
| `16,384` | `1,792 MiB` | `507 MiB` (`3.53x` smaller) | `283.8 -> 95.9 ms` (`2.96x`) | `8.90 -> 2.60 s` (`3.43x`) |
| `32,768` | `3,584 MiB` | `1,013 MiB` (`3.54x` smaller) | `567.3 -> 185.6 ms` (`3.06x`) | `17.88 -> 4.70 s` (`3.80x`) |

---

## How It Works

```mermaid
flowchart LR
  K["Post-RoPE Q, K, V (BF16)"] --> S["RoPE-Commutative Pair-RMS Smoother"]
  S --> H["Warp-Shuffle Walsh-Hadamard H_32"]
  H --> VPT["Tagged Virtual Page Table (Bit 30 Tier Flag)"]
  VPT --> FP8["FP8 Slab Pool (16 Sink + 48 Recent, 4224 B/page-head)"]
  VPT --> FP4["FP4 Slab Pool (E2M1 + E4M3 Scale, 2312 B/page-head)"]
  FP8 -->|Live Page Demotion| FP4
  FP4 --> PRMT["1-Cycle PRMT E2M1x4 -> E4M3x4"]
  FP8 --> MMA["SM89 FP8 Tensor Core mma.sync (Both QK^T & PV)"]
  PRMT --> MMA
  MMA --> RED["Split-K LSE Reduce + Fused Inverse H_32"]
```

1. **RoPE-commutative `k_norm` smoother (`src/sm89_fp4kv/cache.py`)**: Half-rotated RoPE pairs $(d, d+64)$ share an isotropic scale $\gamma_d = \sqrt{\frac{1}{2}(w_d^2 + w_{d+64}^2)}$, which commutes with 2D RoPE rotation. Dividing $K$ by $s_d = (\gamma_d / \mathrm{median}(\gamma))^{0.85}$ and multiplying $Q$ by $s_d$ attenuates fixed `k_norm` outliers before 4-bit quantization without storing per-token extra metadata.
2. **Branchless `PRMT` unpack into `SM89` FP8 `mma.sync` (`csrc/sm89_fp4kv_kernels.cu`)**: All 8 unsigned `E2M1` magnitudes map to an 8-byte `E4M3` constant table (`0x3C383000u`, `0x4C484440u`), unpacked via one hardware `__byte_perm` (`PRMT`) instruction and bitwise sign insertion. Packing $K$ token-major and $V$ channel-major per 16-channel group absorbs $V$'s `E4M3` micro-scales into the softmax tiles so both $QK^T$ and $PV$ run on `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`.
3. **Unpadded mixed-precision slabs (`cache.py`)**: A tagged page table (`(is_fp8 << 30) | phys_page`) addresses separate `FP8` (`4,224 B/page-head`) and `FP4` (`2,312 B/page-head`) pools without padding 4-bit pages to 8-bit width. Crossing a 16-token boundary demotes exiting recent `FP8` pages into `FP4` on the GPU.

---

## Scope & Limitations

- **Short-context latency (`\le 8K` tokens)**: Two-stage Split-K launch + reduction plus in-register $H_{32}$ adds ~`0.6–1.2 ms` across 28 layers at `batch_size = 1`, making it slower than cuDNN/Flash BF16 SDPA below `~12K` tokens. Production integration should either dispatch to FP8/BF16 below `12K` or fuse small-context single-split decode into a CUDA Graph.
- **Single-sequence (`batch_size = 1`) decode kernel**: The current CUDA kernel benchmarks single-request long-context GQA decode and is not yet wired into vLLM V1's batched continuous-batching `AttentionBackend` or variable-length ragged prefill.
- **Prefill quantization cost**: Tables 1 and 3 isolate paged decode latency and post-prefill PD wire packing/transfer; initial prefill KV write/rotation overhead is tested for correctness in `tests/` rather than optimized as a fused prefill attention epilogue.
- **Single model & GPU**: Quality numbers are measured on `Qwen3-1.7B` over 5 Python stdlib modules (`48` continuation tokens each) and 10 passkey trials; broader evaluation across `7B–70B` models and multi-card RDMA NICs is not included here.

---

## Quick Start

```bash
# Build C++17 / CUDA SM89 library and run standalone CUDA unit tests (exhaustively checks all 65,536 PRMT states)
make all test ARCH=sm_89

# Run Python + GPU contract tests and public-tree hygiene check
pip install -e ".[dev]"
pytest -q
python3 tools/check_public_tree.py

# Reproduce 4K..128K decode scaling, PD transfer, and Qwen3-1.7B evaluation
sm89-fp4kv-bench --model /path/to/Qwen3-1.7B --output results/sm89_rtx4080_qwen3_17b.json
```

Raw measurements live in [`results/sm89_rtx4080_qwen3_17b.json`](results/sm89_rtx4080_qwen3_17b.json). Licensed under [MIT](LICENSE).
