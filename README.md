# sm89-fp4kv-on-fp8tc

[中文说明 (README_ZH.md)](README_ZH.md)

Widely deployed inference GPUs such as NVIDIA L20, L40S, RTX 4090/4080 (`Ada SM89`) and H20/H100 (`Hopper SM90`) ship with native FP8 Tensor Cores, not Blackwell hardware FP4 Tensor Cores. This repository implements **Allotrope-SM89**, a 4-bit (`E2M1`) mixed-precision paged KV cache engine and pluggable `vLLM V1` (`0.11+`) `AttentionBackend` that unpacks 4-bit KV pages in registers directly into 100% full-`K=32` `SM89` FP8 Tensor-Core `mma.sync` instructions, shrinking KV page footprint by `3.54x` vs. BF16 (`1.83x` vs. FP8) while reaching `350.3 GB/s` physical GDDR6 bandwidth (`1,240.7 GB/s` BF16-equivalent) on an `RTX 4080 Laptop 12 GiB` GPU.

The kernel and memory architecture build on two December 2026 serving designs—[Dovetail (`arXiv:2612.04377`)](https://arxiv.org/abs/2612.04377) for outlier-smoothed `FP4 -> FP8` Tensor-Core execution and [Allotrope (`arXiv:2612.14202`)](https://arxiv.org/abs/2612.14202) for unpadded dual-tier slab pools with live GPU `FP8 -> FP4` page demotion—extended here with 4-warp `cp.async` double buffering, zero-division `E4M3` micro-scale ratio LUTs, race-free page-grouped KV writers, `batch >= 1` 28-layer `torch.cuda.CUDAGraph` capture, `vLLM V1` block allocator integration, and **Phase 2 cross-tier host-pinned compressed page swapping + mathematically lossless self-speculative BF16 verification across PCIe**.

![28-layer paged decode latency and full-K32 Tensor-Core effective bandwidth on RTX 4080 SM89](assets/sm89_decode_scaling.svg)

---

## Main Results (`RTX 4080 Laptop 12 GiB SM89` + `Qwen3-1.7B`)

### 1. 28-Layer Paged Decode Latency, CUDA Graph Impact & Fair FP8 Comparison (`batch = 1`)

Physical pages are randomly shuffled (`shuffle_pages=True`). Both `FP8-E4M3` and `Allotrope-SM89` execute on the same 4-warp (`128`-thread) `cp.async` double-buffered full-`K=32` `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` engine (`0` zero-padded MMA operands, single-pass `cvt.rn.satfinite.e4m3x2.f32` $PV$ quantization, wave-aligned Split-K on 58 SMs), and all modes—including PyTorch `BF16 SDPA`—are measured both eagerly and inside a 28-layer `torch.cuda.CUDAGraph`:

| Context | BF16 SDPA CUDAGraph (`112 KiB/tok`) | Fair Full-K32 FP8 (`57.8 KiB/tok`) | Allotrope-SM89 Eager -> CUDAGraph (`31.6 KiB/tok`) | Effective Bandwidth & Win/Loss Boundary |
|---:|---:|---:|---:|---|
| `2,048` | `1.071 ms` (`0.22 GiB`) | `0.496 ms` (`0.11 GiB`) | `0.688 -> 0.521 ms` (`0.06 GiB`) | `2.05x` vs. BF16 (`1.32x` from CUDAGraph); `0.95x` vs. FP8 (`25 us` Hadamard/PRMT tax at `65 MiB` KV) |
| `4,096` | `1.391 ms` (`0.44 GiB`) | `0.816 ms` (`0.23 GiB`) | `0.849 -> 0.746 ms` (`0.13 GiB`) | `1.86x` vs. BF16; **`1.09x` vs. Fair FP8** (`629 GB/s` BF16-equiv — crossover point) |
| `8,192` | `2.477 ms` (`0.88 GiB`) | `1.393 ms` (`0.45 GiB`) | `1.186 -> 1.085 ms` (`0.25 GiB`) | `2.28x` vs. BF16; **`1.28x` vs. Fair FP8** (`866 GB/s` BF16-equiv) |
| `16,384` | `4.737 ms` (`1.75 GiB`) | `2.551 ms` (`0.90 GiB`) | `1.884 -> 1.812 ms` (`0.50 GiB`) | `2.61x` vs. BF16; **`1.41x` vs. Fair FP8** (`1,037 GB/s` BF16-equiv) |
| `32,768` | `9.293 ms` (`3.50 GiB`) | `4.902 ms` (`1.81 GiB`) | `3.315 -> 3.283 ms` (`0.99 GiB`) | `2.83x` vs. BF16; **`1.49x` vs. Fair FP8** (`323.6 GB/s` phys / `1,145 GB/s` BF16-equiv) |
| `65,536` | `19.479 ms` (`7.00 GiB`) | `9.786 ms` (`3.61 GiB`) | `6.239 -> 6.209 ms` (`1.98 GiB`) | `3.14x` vs. BF16; **`1.58x` vs. Fair FP8** (`341.9 GB/s` phys / `1,210 GB/s` BF16-equiv) |
| `131,072` | `268.600 ms`* (`14.00 GiB`) | `20.685 ms` (`7.22 GiB`) | `11.916 -> 12.116 ms` (`3.95 GiB`) | **`1.71x` vs. in-VRAM Fair FP8** (`350.3 GB/s` phys = `87%` of `404 GB/s` GDDR6 ceiling, `1,241 GB/s` BF16-equiv, `-3.27 GiB` VRAM); `22.2x` vs. PCIe-spilled BF16 |

*\*At `131,072` tokens (`batch = 1`) and at `16,384` tokens (`batch = 8`), BF16 KV alone requires `14.00 GiB`, overflowing the `12.00 GiB` card into host shared memory over PCIe (`53–56 GB/s`).*

### 2. Continuous-Batching Decode Scaling (`batch = 1, 4, 8`, 28-Layer CUDAGraph)

In-place device metadata updates (`_bt_gpu.copy_()`, `_seqlens_gpu.copy_()`) keep a single captured 28-layer `torch.cuda.CUDAGraph` valid across variable-length batched streaming decode and live `FP8 -> FP4` page demotions without graph recapture:

| Batch × Context | BF16 SDPA (`ms` / `tok/s`) | Fair Full-K32 FP8 (`ms` / `tok/s`) | Allotrope-SM89 (`ms` / `tok/s` / KV GiB) | Speedup vs. BF16 / vs. Fair FP8 |
|---|---:|---:|---:|---|
| `batch=4 × 2,048` | `2.525 ms` (`1,584 tok/s`) | `1.350 ms` (`2,963 tok/s`) | `1.096 ms` (`3,648 tok/s`, `0.25 GiB`) | `2.30x` vs. BF16 / `1.23x` vs. FP8 |
| `batch=4 × 4,096` | `4.766 ms` (`839 tok/s`) | `2.492 ms` (`1,605 tok/s`) | `1.833 ms` (`2,182 tok/s`, `0.50 GiB`) | `2.60x` vs. BF16 / `1.36x` vs. FP8 (`1,025 GB/s` eq) |
| `batch=4 × 8,192` | `9.369 ms` (`427 tok/s`) | `4.848 ms` (`825 tok/s`) | `3.452 ms` (`1,159 tok/s`, `0.99 GiB`) | `2.71x` vs. BF16 / `1.40x` vs. FP8 (`1,089 GB/s` eq) |
| `batch=4 × 16,384` | `18.972 ms` (`211 tok/s`) | `9.480 ms` (`422 tok/s`) | `6.597 ms` (`606 tok/s`, `1.98 GiB`) | `2.88x` vs. BF16 / `1.44x` vs. FP8 (`1,139 GB/s` eq) |
| `batch=8 × 2,048` | `4.749 ms` (`1,685 tok/s`) | `2.451 ms` (`3,263 tok/s`) | `2.159 ms` (`3,706 tok/s`, `0.51 GiB`) | `2.20x` vs. BF16 / `1.14x` vs. FP8 |
| `batch=8 × 8,192` | `19.028 ms` (`420 tok/s`) | `9.368 ms` (`854 tok/s`) | `8.117 ms` (`986 tok/s`, `1.99 GiB`) | `2.34x` vs. BF16 / `1.15x` vs. FP8 (`926 GB/s` eq) |
| `batch=8 × 16,384` | `281.635 ms`* (`28 tok/s`) | `19.765 ms` (`405 tok/s`) | `16.696 ms` (`479 tok/s`, `3.96 GiB`) | `16.87x` vs. spilled BF16 / `1.18x` vs. FP8 (`7.22 GiB`) |

### 3. Pluggable `vLLM V1` (`0.11.2`) End-to-End Serving & `12 GiB` Concurrency Boundary

`src/sm89_fp4kv/vllm_backend.py` plugs into `vLLM V1` via `AttentionBackendEnum.CUSTOM` and `AllotropeFP4AttentionSpec`, shrinking each 16-token KV block per layer from `65,536 B` (BF16) to `18,496 B` (`3.54x`), auto-discovering all 28 `Qwen3Attention.k_norm` weights for zero-calibration channel smoothing, and capturing full V1 piecewise + decode CUDA Graphs (`gpu_memory_utilization = 0.85`, `max_model_len = 32768`, isolated subprocesses):

| `vLLM 0.11.2` V1 Backend | Block Bytes / Layer | Allocated GPU Blocks | Total KV Capacity (Tokens) | Max Concurrent `16K` / `32K` Seqs | `batch=8` Short Decode (`1,024` tok) | `6 × 14,336`-tok Concurrent Stress (`86,784` KV Demand) |
|---|---:|---:|---:|---:|---:|---|
| Vanilla BF16 (FlashAttention) | `65,536 B` | `3,679` | `58,864` | `3.59` / `1.80` | `754.4 tok/s` | Cannot co-reside (`max 4` resident -> 2 waves, `13.74 s`, `6/6` needles) |
| **Allotrope-SM89 (`dovetail_sm89`)** | **`18,496 B`** | **`12,802`** | **`204,832` (`3.48x`)** | **`12.50` / `6.25`** | **`746.6 tok/s` (`0.99x`)** | **All `6` co-resident in 1 wave** (`42%` pool used, `15.03 s` incl. `86K`-tok prefill quant, `6/6` needles) |

*Net engine KV token capacity increases by `3.48x` (`+145,968` tokens) rather than `3.54x` because `AllotropeSM89AttentionImpl` pre-allocates 32 per-layer GPU FP8 Sink + Recent-48 ring slots (`~112 MiB` across 28 layers) prior to `vLLM`'s memory profiling pass.*

### 4. `Qwen3-1.7B` Thousand-Token Quality Gate (`3,840` KL/PPL Tokens/Policy + RULER + Multi-Step Reasoning)

#### 4a. Teacher-Forced KL & Perplexity (`5` Disjoint Python Stdlib Domains × `256` Steps = `1,280` Predicted Tokens / Length)

Evaluated across five non-overlapping standard-library domain corpora (`compiler_ast`, `numeric_algos`, `async_concurrency`, `protocols_archive`, `types_introspection`) with batched `256`-step teacher-forced decoding (`16` full `FP8 -> FP4` page demotions per sequence):

| Context (`1,280` tok/row) | Policy | KV / Seq | Mean KL vs. BF16 (nats) | P95 KL (nats) | Top-1 Match | Continuation PPL ($\Delta$ vs. BF16) |
|---:|---|---:|---:|---:|---:|---:|
| `2,048` (`BF16 PPL = 5.3616`) | FP8-E4M3 | `129.9 MiB` | `0.0085` | `0.0298` | `97.11%` | `5.3859` (`+0.0243`) |
| `2,048` | Naive-E2M1 (all-FP4) | `71.1 MiB` | `0.1189` | `0.5062` | `90.08%` | `6.1053` (`+0.7437`) |
| `2,048` | $H_{32}$ + Smoother (all-FP4) | `71.1 MiB` | `0.0980` | `0.4272` | `90.16%` | `5.7626` (`+0.4010`) |
| `2,048` | **Allotrope-SM89 (FP4 + 64-tok FP8)** | **`72.8 MiB`** | **`0.0215`** | **`0.0777`** | **`96.56%`** | **`5.3808` (`+0.0192`)** |
| `4,096` (`BF16 PPL = 3.9119`) | FP8-E4M3 | `245.4 MiB` | `0.0070` | `0.0322` | `97.42%` | `3.9057` (`-0.0063`) |
| `4,096` | Naive-E2M1 (all-FP4) | `134.3 MiB` | `0.1587` | `0.7090` | `89.69%` | `4.5592` (`+0.6473`) |
| `4,096` | $H_{32}$ + Smoother (all-FP4) | `134.3 MiB` | `0.1020` | `0.3986` | `91.56%` | `4.0706` (`+0.1586`) |
| `4,096` | **Allotrope-SM89 (FP4 + 64-tok FP8)** | **`136.0 MiB`** | **`0.0182`** | **`0.0743`** | **`96.09%`** | **`3.8830` (`-0.0289`)** |
| `8,192` (`BF16 PPL = 3.1586`) | FP8-E4M3 | `476.4 MiB` | `0.0081` | `0.0368` | `97.73%` | `3.1701` (`+0.0115`) |
| `8,192` | Naive-E2M1 (all-FP4) | `260.8 MiB` | `0.2569` | `1.2265` | `87.81%` | `3.6504` (`+0.4917`) |
| `8,192` | $H_{32}$ + Smoother (all-FP4) | `260.8 MiB` | `0.1267` | `0.4734` | `92.50%` | `3.3760` (`+0.2174`) |
| `8,192` | **Allotrope-SM89 (FP4 + 64-tok FP8)** | **`262.4 MiB`** | **`0.0223`** | **`0.1011`** | **`96.80%`** | **`3.1493` (`-0.0093`)** |

#### 4b. Multi-Needle RULER Retrieval (`8` Confusable Hex Shards/Context, `4` Queried × `5` Trials = `20` Queries/Length) & `12`-Problem Multi-Step CoT Reasoning

Unlike single-needle 6-digit passkeys where even uncalibrated `Naive-E2M1` scores `100%`, embedding 8 structurally similar `*-NODE-01/02` records with 14-character `XXXX-YYYY-ZZZZ` hex tokens per context and running `102–224` steps of autoregressive Chain-of-Thought reasoning exposes distinct failure modes across policies:

| Policy | RULER Multi-Needle `4,096` (`20` queries) | RULER Multi-Needle `16,384` (`20` queries) | `12`-Problem Long-Context CoT Accuracy | CoT Answer Match vs. BF16 | CoT Token-Level Match vs. BF16 (`~2,100` tok) |
|---|---:|---:|---:|---:|---:|
| BF16 Reference | `15/20` (`75.0%`) | `17/20` (`85.0%`) | `7/12` (`58.3%`) | `100.0%` | `100.0%` |
| FP8-E4M3 | `15/20` (`75.0%`) | `16/20` (`80.0%`) | `7/12` (`58.3%`) | `66.7%` | `56.0%` |
| Naive-E2M1 (all-FP4) | `12/20` (`60.0%`) | `10/20` (`50.0%`) | `5/12` (`41.7%`) | `66.7%` | `17.4%` |
| $H_{32}$ + Smoother (all-FP4) | `17/20` (`85.0%`) | `14/20` (`70.0%`) | `5/12` (`41.7%`) | `41.7%` | `24.0%` |
| **Allotrope-SM89 (FP4 + 64-tok FP8)** | **`13/20` (`65.0%`)** | **`15/20` (`75.0%`)** | **`7/12` (`58.3%`)** | **`75.0%`** | **`55.8%`** |

- **Where `Naive-E2M1` and all-FP4 `$H_{32}$` break**: At `16,384` tokens, `Naive-E2M1` drops from BF16's `17/20` (`85%`) to `10/20` (`50%`), corrupting hex digits (`31FE-0391-054E -> 31FE-0391-5D18`) and aliasing sibling shard keys. On `102–188`-token multi-step arithmetic/ledger CoT (where intermediate steps exceed 64 tokens and demote into FP4), all-FP4 `$H_{32}$` without the 64-token FP8 window loses carry digits on freshly generated CoT tokens (`5/12`, `24.0%` token match), whereas **Allotrope-SM89** matches `BF16` and `FP8-E4M3` (`7/12`, `55.8%` vs. `56.0%` token match, and `100%` token-identical across all 4 multi-step register chains).
- **Honest `4K` multi-needle variance**: At `4,096` tokens on a `1.7B` model, greedy multi-line formatting noise causes `Allotrope-SM89` to score `13/20` vs. `15/20` for `BF16`/`FP8` and `17/20` for `$H_{32}$` (`trial 3` drifted after line 1), while recovering at `16,384` tokens (`15/20` vs. `14/20` `$H_{32}$` and `10/20` `Naive-E2M1`). All raw trial outputs are preserved in [`results/sm89_rtx4080_qwen3_17b.json`](results/sm89_rtx4080_qwen3_17b.json).

### 5. Compressed KV Page GPU Pack/Unpack & Pinned PCIe Gen4 DMA Throughput (28 Layers)

Measured using GPU scatter/gather page packing (`sm89_pd_pack_pages` / `sm89_pd_unpack_pages`) and pinned host memory over PCIe Gen4 (`~13.3 GB/s` physical link), verifying bitwise-identical consumer decode outputs across disjoint physical page IDs:

| Context | BF16 Payload (`D2H+H2D`) | Allotrope-SM89 Payload | GPU Pack / Unpack (`GB/s`) | Pinned D2H / H2D (BF16-Equiv `GB/s`) | End-to-End Pack + D2H + H2D + Unpack |
|---:|---:|---:|---:|---:|---:|
| `4,096` | `448.0 MiB` (`70.72 ms`) | `128.1 MiB` (`3.50x`) | `2.80 ms` (`48.0`) / `3.25 ms` (`41.3`) | `46.1 GB/s` / `46.6 GB/s` | `26.86 ms` (`2.63x` vs. BF16, bitwise exact) |
| `16,384` | `1,792.0 MiB` (`283.52 ms`) | `507.4 MiB` (`3.53x`) | `5.98 ms` (`89.0`) / `8.05 ms` (`66.1`) | `46.7 GB/s` / `47.1 GB/s` | `95.58 ms` (`2.97x` vs. BF16, bitwise exact) |
| `32,768` | `3,584.0 MiB` (`566.81 ms`) | `1,013.1 MiB` (`3.54x`) | `9.76 ms` (`108.8`) / `13.75 ms` (`77.3`) | `46.6 GB/s` / `47.2 GB/s` | `185.47 ms` (`3.06x` vs. BF16, bitwise exact) |

### 6. Phase 2: Cross-Tier Host-Pinned Swap Pool & Lossless Self-Speculative BF16 Verification (`16K`–`64K`)

`src/sm89_fp4kv/cross_tier.py` extends `Allotrope-SM89` across the GPU–CPU PCIe boundary with two production primitives guarded by live `/proc/meminfo` (`MemAvailable`) dynamic pinned-memory watermarks:
1. **`AsyncCompressedPageSwapPool`**: Dual-stream (`d2h_stream` / `h2d_stream`) event-fenced host-pinned DRAM tier for `3.54x` compressed pages, recording a compute-stream fence event + `record_stream` lifetime lock after `sm89_pd_pack_pages` so asynchronous D2H eviction never races active GPU packing or allocator recycling.
2. **`DoubleBufferedHostKVVerifier` + `AdaptiveGammaController`**: Uses the in-VRAM `Allotrope-SM89` 4-bit Tensor-Core cache as a zero-extra-weight self-drafter ($\gamma$ steps) and verifies $Q = \gamma + 1$ tokens in a single double-buffered layer-pipelined pass over exact host-pinned BF16 KV (`13.12–13.28 GB/s` physical PCIe Gen4), turning lossy 4-bit in-VRAM KV into **100% target-verified lossless BF16 output** while beating both fair async double-buffered pinned BF16 and lossy async pinned FP8 streaming (`64` decoded tokens/run, `64K` evaluated with official Qwen3 `YaRN factor = 2.0`; raw metrics in [`results/sm89_phase2_cross_tier.json`](results/sm89_phase2_cross_tier.json)):

| Context (Offloaded BF16 KV) | Fair Async Pinned BF16 $Q=1$ | Fair Async Pinned FP8 $Q=1$ (Lossy) | Workload & Draft Horizon $\gamma$ | Mean Accepted $\mathbb{E}[\tau]$ | Lossless Spec Latency (`ms/tok`) | Speedup vs. Fair BF16 / vs. Lossy FP8 | Peak GPU VRAM |
|---|---:|---:|---|---:|---:|---:|---:|
| **`16,384`** (`1,792 MiB`) | `143.24 ms` (`13.12 GB/s`) | `73.50 ms` (`25.58 GB/s` eq) | Code ($\gamma=4$)<br>Hex Multi-Needle ($\gamma=16$)<br>Carry CoT ($\gamma=16$) | `4.27`<br>`12.80`<br>`12.80` | **`59.80 ms`**<br>**`41.97 ms`**<br>**`42.13 ms`** | **`2.40x`** / **`1.23x`**<br>**`3.41x`** / **`1.75x`**<br>**`3.40x`** / **`1.75x`** | `3,965.5 MiB` |
| **`32,768`** (`3,584 MiB`) | `284.07 ms` (`13.23 GB/s`) | `144.70 ms` (`25.98 GB/s` eq) | Code ($\gamma=16$)<br>Hex Multi-Needle ($\gamma=16$)<br>Carry CoT ($\gamma=16$) | `15.75`<br>`12.80`<br>`12.80` | **`53.92 ms`**<br>**`58.13 ms`**<br>**`55.88 ms`** | **`5.27x`** / **`2.68x`**<br>**`4.89x`** / **`2.49x`**<br>**`5.08x`** / **`2.59x`** | `4,582.6 MiB` |
| **`65,536`** (`7,168 MiB`, YaRN) | `566.04 ms` (`13.28 GB/s`) | `287.42 ms` (`26.15 GB/s` eq) | Code ($\gamma=4$ vs. fixed $\gamma=16$)<br>Hex Multi-Needle ($\gamma=12$)<br>Carry CoT ($\gamma=12$) | `2.56` (`2.91`)<br>`6.40`<br>`9.14` | **`282.28 ms`** (`380.89 ms`)<br>**`159.76 ms`**<br>**`110.27 ms`** | **`2.00x`** / **`1.02x`** (`0.76x` at $\gamma=16$)<br>**`3.54x`** / **`1.80x`**<br>**`5.13x`** / **`2.61x`** | `5,850.3 MiB`<br>*(vs. `10,976 MiB` in-VRAM BF16)* |

- **Exact cross-$\gamma$ consistency & over-drafting boundary**: Across all 9 `(length, workload)` pairs, $\gamma \in \{4, 8, 12, 16\}$ produce `100%` identical greedy token trajectories (`cross_gamma_100pct_identical = true`). On `64K` `YaRN`-extrapolated open-ended code continuation where $\mathbb{E}[\tau]$ drops to `2.56–2.91`, fixing $\gamma = 16$ wastes `12` in-VRAM draft steps per round (`380.89 ms/tok`, `0.76x` vs. lossy FP8), whereas `AdaptiveGammaController` throttles down to $\gamma = 4$ (`282.28 ms/tok`, `2.00x` vs. fair BF16 and `1.02x` vs. lossy FP8).

---

## Architecture & Kernel Mechanics

```mermaid
flowchart LR
  K["Post-RoPE Q, K, V (BF16)"] --> S["RoPE-Commutative Pair-RMS Smoother (alpha=0.85)"]
  S --> H["Warp-Shuffle Walsh-Hadamard H_32"]
  H --> VPT["Race-Free Page-Grouped Writer & Tagged VPT"]
  VPT --> FP8["FP8 Ring/Slab (16 Sink + 48 Recent, 4224 B/page-head)"]
  VPT --> FP4["FP4 Slab Pool (E2M1 + E4M3 Scale, 2312 B/page-head)"]
  FP8 -->|Live Batched Demotion| FP4
  FP4 --> LUT["1-Cycle PRMT + 384-Entry Exact Ratio LUT"]
  FP8 --> MMA["4-Warp cp.async Full-K32 SM89 mma.sync (QK^T & Dual-Page PV)"]
  LUT --> MMA
  MMA --> RED["Wave-Aligned Split-K LSE Reduce + Inverse H_32 (CUDAGraph / vLLM V1)"]
```

1. **100% Full-`K=32` 4-Warp `cp.async` Tensor-Core Decode (`csrc/sm89_fp4kv_kernels.cu`)**: Four warps (`128` threads) cooperatively prefetch compressed `K` and `V` pages via `cp.async.cg.shared.global` (`16 B` vectorized transactions), overlapping `K[step+1]` loads with `PV[step]` and `V[step]` loads with `QK^T + Softmax`. Adjacent 16-channel `E2M1` micro-groups are fused into full `K=32` `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` tiles via a 1-cycle `__byte_perm` (`PRMT`) and a zero-division 384-entry `E4M3` exponent/mantissa ratio table (`kExactRatioE2m1Lut[384]`), while $PV$ fuses pairs of 16-token pages into `32`-token full-`K=32` MMA tiles using hardware dual-FP8 `cvt.rn.satfinite.e4m3x2.f32`.
2. **Race-Free Page-Grouped & Strided Ragged KV Writers (`csrc/sm89_fp4kv_kernels.cu`)**: `write_kv_pages_grouped_kernel` and `vllm_reshape_and_cache_kernel` partition work by `(unique_touched_page, kv_head)` across 4 cooperative warps—eliminating cross-CTA `pscale` races, sanitizing dirty `0xFF` (`NaN`) unwritten tail slots on partial pages, dynamically rescaling existing partial-page nibbles when an incoming token spikes `pscale`, and accepting non-contiguous QKV-split views directly without `.contiguous()` copies.
3. **RoPE-Commutative Zero-Calibration Smoother (`src/sm89_fp4kv/cache.py`)**: Half-rotated RoPE pairs $(d, d+64)$ share an isotropic RMS scale $\gamma_d = \sqrt{\frac{1}{2}(w_d^2 + w_{d+64}^2)}$ derived directly from `self_attn.k_norm.weight` (`34.4x` Layer-0 outlier in `Qwen3-1.7B`), commuting algebraically with 2D RoPE planar rotation while shifting fixed channel outliers from 4-bit $K$ onto 8-bit $Q$ ($\alpha = 0.85$) prior to in-register $H_{32}$ rotation.

---

## Scope & Limitations (Phase 1 vs. Phase 2/3 Roadmap)

- **Sub-`3K` crossover vs. Fair FP8**: At `2,048` tokens (`batch = 1`, `64.9 MiB` KV), 28-layer CUDAGraph decode is `2.05x` faster than BF16 SDPA (`0.521` vs. `1.071 ms`), but `25 us` (`5%`) slower than Fair Full-K32 FP8 (`0.496 ms`) because `65 MiB` does not yet saturate GDDR6 bandwidth enough to amortize `PRMT` + $H_{32}$; `Allotrope-SM89` overtakes Fair FP8 from `4,096` tokens (`1.09x`) up to `131,072` tokens (`1.71x`).
- **Prefill quantization & large chunked-prefill slices**: `AllotropeSM89AttentionImpl` dispatches uncached fresh prefill (including mixed continuous-batching steps with a fresh-prefill tail) to `flash_attn_varlen_func` while writing compressed KV pages via `sm89_vllm_reshape_and_cache_bf16`. Continuation chunks with `num_computed_tokens > 0` currently execute on the single-query-per-CTA Split-K kernel rather than a `tile_Q = 64` Flash-Decoding/Prefill kernel; fusing $H_{32}$ + `E2M1` packing into a tiled prefill epilogue is deferred.
- **Bounded `num_fp8_rings` in `vLLM V1`**: The `vLLM V1` backend hashes active requests onto `num_fp8_rings` (default `32` rings = `128` FP8 pages/layer) alongside write-through FP4 slabs; if more than 32 concurrent active sequences collide on a ring slot, the evicted slot falls back cleanly to its write-through FP4 body page.
- **Phase 3 boundaries**: While **Phase 2** (`src/sm89_fp4kv/cross_tier.py`) implements live `MemAvailable`-guarded async host-pinned compressed page swapping and cross-tier lossless BF16 self-speculative verification, NVMe direct I/O tiers, L2 content-hash prefix deduplication across compressed slabs, sparse top-K page selection, and multi-node RDMA NIC transport (`Phase 3`) remain future work.

---

## Quick Start

```bash
# 1. Build C++17 / CUDA SM89 shared library and run 5/5 C++/CUDA unit tests
#    (exhaustive 65,536-state PRMT check + 0xFF NaN dirty-VRAM partial-page race/overflow test + vLLM C ABI test)
make all test ARCH=sm_89

# 2. Run Python + CUDAGraph + vLLM V1 contract tests and public-tree hygiene check
pip install -e ".[dev]"
pytest -q
python3 tools/check_public_tree.py

# 3. Use programmatically with vLLM V1 (0.11+)
python3 -c '
from sm89_fp4kv import install_vllm_allotrope_backend
from vllm import LLM, SamplingParams

install_vllm_allotrope_backend(policy="dovetail_sm89")
llm = LLM(model="/path/to/Qwen3-1.7B", dtype="bfloat16", block_size=16, max_model_len=32768)
print(llm.generate(["Explain virtual page tables in two sentences."], SamplingParams(temperature=0.0, max_tokens=64))[0].outputs[0].text)
'

# 4. Reproduce 2K..128K CUDAGraph scaling, batch=1,4,8 scaling, PCIe page DMA, vLLM V1 & 1,280-token Qwen3 benchmarks
sm89-fp4kv-bench --fresh --model /path/to/Qwen3-1.7B --output results/sm89_rtx4080_qwen3_17b.json
```

Raw sanitized measurements live in [`results/sm89_rtx4080_qwen3_17b.json`](results/sm89_rtx4080_qwen3_17b.json) and [`results/sm89_phase2_cross_tier.json`](results/sm89_phase2_cross_tier.json). Licensed under [MIT](LICENSE).
