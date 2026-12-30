# sm89-fp4kv-on-fp8tc

[中文说明 (README_ZH.md)](README_ZH.md)

Widely deployed inference GPUs such as NVIDIA L20, L40S, RTX 4090/4080 (`Ada SM89`) and H20/H100 (`Hopper SM90`) ship with native FP8 Tensor Cores, not Blackwell hardware FP4 Tensor Cores. This repository implements **Allotrope-SM89**, a 4-bit (`E2M1`) mixed-precision paged KV cache engine and pluggable `vLLM V1` (`0.11+`) `AttentionBackend` that unpacks 4-bit KV pages in registers directly into 100% full-`K=32` `SM89` FP8 Tensor-Core `mma.sync` instructions, shrinking KV page footprint by `3.54x` vs. BF16 (`1.83x` vs. FP8) while reaching `350.3 GB/s` physical GDDR6 bandwidth (`1,240.7 GB/s` BF16-equivalent) on an `RTX 4080 Laptop 12 GiB` GPU.

The kernel and memory architecture build on December 2026 serving and KV-offloading designs—[Dovetail (`arXiv:2612.04377`)](https://arxiv.org/abs/2612.04377) for outlier-smoothed `FP4 -> FP8` Tensor-Core execution, [Allotrope (`arXiv:2612.14202`)](https://arxiv.org/abs/2612.14202) for unpadded dual-tier slab pools with live GPU `FP8 -> FP4` page demotion, [SealKV (`arXiv:2612.02036`)](https://arxiv.org/abs/2612.02036) for immutable sealed-page quantization, and [PanoSpec (`arXiv:2612.42594`)](https://arxiv.org/abs/2612.42594) for using in-VRAM quantized draft KV as a side-information prior during cross-PCIe verification—extended here with 4-warp `cp.async` double buffering, zero-division `E4M3` micro-scale ratio LUTs, race-free page-grouped KV writers, `batch >= 1` 28-layer `torch.cuda.CUDAGraph` capture, `16 B`-aligned `2,320 B/page-head` `vLLM V1` AoSoA block integration with ABA-safe epoch cookies, **Phase 2–3 dual-mode sealed host-pinned residual bit-planes (`8.00 bpe` fixed-width Voronoi & `9.82 bpe` zero-index warp-ballot bit-exact BF16)**, and **Phase 4 multimodal streaming video VLM (`Qwen3-VL-2B`) support with `Tile-Q` (`64` query-head columns/CTA) chunked prefill (`10.55x–12.53x` attention kernel speedup) and 2-pass per-layer query-routed focal residual recall unlocking `128K`-token (`256`-frame) visual streams on a single `12 GiB` GPU**.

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

*Net engine KV token capacity increases by `3.48x` (`+145,968` tokens) rather than `3.54x` because `AllotropeSM89AttentionImpl` pre-allocates 32 per-layer GPU FP8 Sink + Recent-48 ring slots (`~112 MiB` across 28 layers) prior to `vLLM`'s memory profiling pass. In Phase 3, `vllm_backend.py` further upgrades the block layout from `2,312 B` SoA (`18,496 B/block`) to **`2,320 B/page-head` (`145 × 16 B = 18,560 B/block`, `3.53x`) Block-Local AoSoA** with a per-`(block_id, kv_head)` monotonic `uint32_t` `ring_cookie` and compute-stream-fenced `vllm_swap_blocks_fenced`, preserving `16 B` `cp.async` alignment at all tensor-parallel (`TP`) degrees while supporting zero-pack `ops.swap_blocks` without stale FP8 ring ABA aliasing.*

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

### 7. Phase 3: Dual-Mode Sealed Residual Bit-Planes, Zero-Sync 28-Layer `CUDAGraph` Self-Drafting & `128K` Single-GPU Unlock

Phase 2 still re-streams `16.0 bits/elem` full BF16 KV across PCIe during verification and runs its 28-layer self-drafter eagerly in Python. Concurrent work [PanoSpec (`arXiv:2612.42594`, Dec 2026)](https://arxiv.org/abs/2612.42594) independently formulated `Draft-as-Prior` speculative offloading—using the GPU-resident 4-bit draft cache as side information and inferring variable-width interval short codes to cut verification traffic (`1.37x–1.56x` throughput gain over speculative baselines). Phase 3 (`SealedResidualHostVerifier` + `AllotropeFullModelDraftGraph` in `src/sm89_fp4kv/cross_tier.py` and `csrc/sm89_fp4kv_kernels.cu`) targets `Ada SM89` (`12 GiB` VRAM, `13.2 GB/s` PCIe Gen4) with a fixed-stride hardware-aligned design:

1. **Zero-Host-Sync 28-Layer Full-Model `CUDAGraph` Self-Drafter (`AllotropeFullModelDraftGraph`)**: Captures all 28 `Qwen3-1.7B` decoder layers (RMSNorm, QKV/QK-Norm, RoPE, `sm89_append_decode_kv_batch_bf16`, Split-K FP8-TC 4-bit paged attention, SwiGLU MLP, LM head, and greedy self-feed) into one CUDA Graph using temporary scratch-page capture isolation and pre-reserved draft FP8 pages (no irreversible `FP8 -> FP4` demotion before target verification), cutting in-VRAM 4-bit draft step time by **`2.08x–2.28x`** (`28.43 -> 13.16 ms` at `16K`, `31.79 -> 15.06 ms` at `32K`, `39.72 -> 17.43 ms` at `64K`, `50.10 -> 24.05 ms` at `128K`).
2. **Sealed-Page Dual-Mode Host Residual Codecs (`1` warp per `(page, kv_head)`, `0` shared memory)**: Keeps `16` Sink + `<= 48` Recent tokens in exact GPU BF16 (`~7 MiB`, `0` PCIe bytes) and seals full 16-token body pages once directly from exact BF16 (`0` `BF16 -> FP8 -> FP4` double quantization, aligned with [SealKV (`arXiv:2612.02036`)](https://arxiv.org/abs/2612.02036)) into GPU FP4 slabs plus one of two host-pinned residual representations (audited across **`1,879,048,192` (`1.88B`)** real `32K` `Qwen3-1.7B` BF16 scalars in [`results/sm89_phase3_residual_spec.json`](results/sm89_phase3_residual_spec.json)):
   - **Mode B — `bitexact_sentinel` (`9.818 bpe = 1.630x` vs. BF16, vs. [LoomKV (`arXiv:2611.32954`)](https://arxiv.org/abs/2611.32954) `11.34 bpe` standalone lossless)**: Encodes signed IEEE BF16 ULP deltas in `int8` `[-127, +127]` with `-128` (`0x80`) as an in-band escape sentinel and warp `__ballot_sync` / `__popc` prefix offsets into a packed `uint16_t` escape slab (**`0` index bits**, `11.317%` escape rate), achieving **`1,879,048,192 / 1,879,048,192` (`100.0000%`, `0` bit mismatches)** bitwise-exact BF16 reconstruction at **`25.55 ms` / 28 layers (`146.78 GB/s` BF16-equiv)**.
   - **Mode A — `voronoi_8bpe` (`8.000 bpe = 2.000x` fixed `4,096 B/page-head`, `0` scale/offset bytes)**: Normalizes each Hadamard-rotated residual across its exact `E2M1 × (pscale · mscale)` Voronoi cell into a branchless `uint8` (`rel_L2 = 0.000173`, `89.24%` exact `0-ULP`, `96.22%` `<= 1-ULP`, `35.79 ms` / `104.80 GB/s` BF16-equiv), halving host-pinned DRAM to **`7.00 GiB` at `128K`**.

#### 7a. Empirical Amdahl's Law Speedup Decomposition (`32,768` Context, `code_continuation`, `64` Decoded Tokens)

To avoid conflating speculative PCIe amortization with residual coding gains, the total speedup over non-speculative `16.0 bpe` host-pinned BF16 streaming is decomposed step-by-step on the exact same `32K` prompt:

| Ablation Rung (`32,768` Tokens, `RTX 4080 Laptop 12 GiB`) | Host Payload (`bpe`) | Mean $\mathbb{E}[\tau]$ | End-to-End Latency (`ms/tok`) | Marginal Speedup over Previous Rung | Cumulative Speedup vs. Rung 0 |
|---|---:|---:|---:|---:|---:|
| **Rung 0**: Fair Async Double-Buffered Pinned BF16 ($Q=1$, no speculation) | `16.00` | `1.00` | `284.55 ms` (`13.21 GB/s`) | `1.00x` | `1.00x` |
| **Rung 1**: + Speculative PCIe Amortization (`Eager` 4-bit Draft + `16.00 bpe` BF16 Verify, $\gamma=12$) | `16.00` | `10.67` | `63.13 ms` | **`4.51x`** *(speculative amortization)* | `4.51x` |
| **Rung 2**: + Zero-Sync 28-Layer `CUDAGraph` Self-Drafter (`31.79 -> 15.06 ms/step`, $\gamma=12$) | `16.00` | `10.67` | `42.69 ms` | **`1.48x`** *(28-layer CUDAGraph draft)* | `6.67x` |
| **Rung 3a**: + `bitexact_sentinel` Residual + `64-tok` GPU BF16 Window ($\gamma=12$, 100% Bit-Exact) | `9.82` | `9.14` | **`37.03 ms`** | **`1.15x`** *(on Code; `1.25x–1.31x` on Hex/CoT)* | `7.69x` |
| **Rung 3b**: + `voronoi_8bpe` Fixed-Width Residual ($\gamma=12$, `65/65` token match vs. bit-exact) | `8.00` | `12.80` | **`25.85 ms`** | **`1.65x`** *(vs. Rung 2 `16.0 bpe`)* | `11.01x` |
| **Rung 3c**: + `voronoi_8bpe` Fixed-Width Residual (`AdaptiveGamma`, `65/65` token match) | `8.00` | `16.00` | **`23.53 ms`** | **`1.81x`** *(vs. Rung 2; `1.08x` of In-VRAM BF16 `21.69 ms`)* | `12.10x` |

*Note: Isolated from speculative amortization (`4.51x`) and 28-layer `CUDAGraph` drafting (`1.48x`), the residual bit-plane codecs contribute a **`1.15x–1.81x` marginal end-to-end speedup** over `16.0 bpe` `CUDAGraph` speculative verification—closely matching `PanoSpec`'s reported `1.37x–1.56x` (`37.5%–55.9%`) marginal gain.*

#### 7b. `16K`–`128K` End-to-End Matrix & Fair In-VRAM `28-Layer CUDAGraph` Comparison (`64` Decoded Tokens at `16K–64K`, `48` at `128K`)

| Context (`YaRN` at `64K/128K`) | In-VRAM BF16 `CUDAGraph` (`VRAM`) | Fair Pinned BF16 / FP8 $Q=1$ | Workload | `bitexact_sentinel` ($\gamma=12$, `~9.82 bpe`) | `voronoi_8bpe` ($\gamma=12$ / `Adaptive`, `8.00 bpe`) | Voronoi Match vs. Bit-Exact & Peak VRAM |
|---|---:|---:|---|---:|---:|---|
| **`16,384`** | `16.43 ms`<br>(`5,870 MiB`) | `143.34 ms` /<br>`74.63 ms` | Code<br>Hex Multi-Needle<br>Carry CoT | `28.14 ms` ($\tau=8.0$)<br>`23.98 ms` ($\tau=10.7$)<br>`19.98 ms` ($\tau=12.8$) | `23.78` / `28.40 ms`<br>`21.93` / `24.38 ms`<br>`18.57` / **`17.61 ms`** | `63/65` (`96.9%`)<br>`65/65` (`100%`)<br>`65/65` (`100%`), `4,085 MiB` |
| **`32,768`** | `21.69 ms`<br>(`8,369 MiB`) | `284.55 ms` /<br>`145.81 ms` | Code ($T=0.6$: `44.24 ms`)<br>Hex Multi-Needle<br>Carry CoT | `37.03 ms` ($\tau=9.1$)<br>`34.15 ms` ($\tau=10.7$)<br>`32.73 ms` ($\tau=10.7$) | `25.85` / **`23.53 ms`**<br>`29.38` / **`23.61 ms`**<br>`28.25` / **`26.14 ms`** | **`65/65` (`100%`)**<br>**`65/65` (`100%`)**<br>**`65/65` (`100%`)**, `4,792 MiB` |
| **`65,536`**<br>(`YaRN 2.0`) | `36.59 ms`<br>(`10,462 MiB`) | `566.56 ms` /<br>`289.49 ms` | Code *(open-ended)*<br>Hex Multi-Needle<br>Carry CoT | **`53.74 ms`** ($\tau=10.7$)<br>`45.28 ms` ($\tau=12.8$)<br>`45.03 ms` ($\tau=12.8$) | `60.07` / `64.32 ms`<br>**`39.93`** / `40.25 ms`<br>`40.60` / **`35.14 ms`** | `2/65` (`3.1%`, branches at tok 2)*<br>**`65/65` (`100%`)**<br>**`65/65` (`100%`)**, `6,164–6,278 MiB` |
| **`131,072`**<br>(`YaRN 4.0`) | **OOM**<br>(`17.6 GiB > 12 GiB`) | **Pinned Cap*** /<br>`577.00 ms` (`7.0 GiB`) | Code ($\gamma=16$ / `Adap`)<br>Hex Multi-Needle ($\gamma=12$ / `Adap`) | *(Exceeds single-run `8 GiB` reserve)* | **`74.74`** / `117.53 ms` (`4.9x–7.7x` vs. FP8)<br>**`107.33`** / `130.60 ms` (`4.4x–5.4x` vs. FP8) | Unlocks `128K` in **`7.00 GiB` pinned + `8,956 MiB` VRAM** |

*\*Honest `64K` & `128K` boundaries: (1) On `64K` `YaRN 2.0` open-ended `code_continuation`, top-1 and top-2 logits at step 2 differ by `~1` BF16 ULP, causing quasi-lossless `voronoi_8bpe` (`rel_L2 = 0.000173`) to branch onto an alternate continuation (`2/65` match, `60.07 ms/tok`), whereas `bitexact_sentinel` preserves `100%` bitwise BF16 identity and runs faster (`53.74 ms/tok`, `10.54x` vs. pinned BF16) due to higher $\mathbb{E}[\tau] = 10.67$. (2) At `131,072` tokens on `32 GiB` WSL2, `16.0 bpe` pinned BF16 requires `14.00 GiB` unswappable RAM (blocked by the live `MemAvailable - 8 GiB` watermark; analytical `13.28 GB/s` bound `1,132 ms/tok`), whereas `voronoi_8bpe` fits in `7.00 GiB` pinned RAM.*

#### 7c. Shared-Prefix `B=4` Two-Term LSE Verification & Honest Dual-Regime `Tool-Wait` Bandwidth Accounting (`32K`)

- **Single-PCIe-Sweep Shared-Prefix `B=4` Verification (`two_term_shared_prefix_attention`)**: On a `32,768`-token prefix with `B=4` candidate branches × `Q=13` tokens (`52` tokens total, targeting single-workstation Best-of-$N$ / local tree search), fusing one unmasked `52`-query `flash_attn_varlen_func(..., return_softmax_lse=True)` pass over streamed prefix residuals with causal branch-local attention cuts `4x` sequential verification from `594.4 -> 147.3 ms` (**`4.04x`**, `1.75 GiB` H2D) in `voronoi_8bpe` and `715.7 -> 176.0 ms` (**`4.07x`**, `2.14 GiB` H2D, `0` prefix KV duplication, `4.91 GiB` peak VRAM) in `bitexact_sentinel`.
- **Coding Agent `Tool-Wait` (`32K` Repo + `256`-tok `pytest` Output, `0.0%` 3-Turn Drift vs. `4,999 ms` Full Re-Prefill)**:
  - **Regime A — `FP4-Resident Tool-Wait` (Target Sweet Spot)**: Retains `4.52 bpe` (`1.01 GiB`) compressed draft slabs in GPU VRAM during `Tool-Wait` (`3.53x` higher paused-agent concurrency than BF16). On `256`-tok tool return, wake-up transfers **`0.00 bpe` FP4 swap-in** + **`1x` residual verification sweep (`8.00 / 9.80 bpe`)**, resuming in **`196.4–204.3 ms` TTFT** (`24.5x–25.5x` faster than re-prefill) followed by `29.7 ms/tok` bit-exact decoding.
  - **Regime B — `Cold-Evicted Tool-Wait` (Honest Scope Boundary)**: If `4.52 bpe` FP4 pages are also evicted from GPU VRAM during `Tool-Wait`, lossless suffix prefill must reload `4.52 bpe` FP4 (`86.2–87.0 ms`) **plus** stream `8.00 / 9.80 bpe` residuals = **`12.52–14.33 bpe` total cold-wake PCIe transfer** (`282.2–287.1 ms` TTFT). On `80 GiB` server GPUs where full BF16 fits in HBM after wake-up, standalone lossless swap-in ([LoomKV](https://arxiv.org/abs/2611.32954) `11.34 bpe`) transfers fewer wake-up bytes and runs subsequent decode entirely in HBM (`0` PCIe sweeps); accordingly, Phase 3 is designed specifically for **VRAM-oversubscribed single-GPU long context (`64K–128K` on `12–24 GiB` `SM89`)** and **Regime A FP4-resident multi-agent concurrency**.

### 8. Phase 4: Multimodal Streaming Video VLM (`Qwen3-VL-2B`), `Tile-Q` Chunked Prefill & 2-Pass Per-Layer Focal Residual Recall (`32K`–`128K`)

Recent streaming video and long-context VLM KV systems span fixed-budget token eviction ([InfiniPot-V (`arXiv:2506.15745`)](https://arxiv.org/abs/2506.15745), [StreamMem (`arXiv:2508.15717`)](https://arxiv.org/abs/2508.15717)), host-offloaded top-$k$ BF16 frame retrieval that omits non-retrieved background frames ([ReKV (`arXiv:2503.00540`)](https://arxiv.org/abs/2503.00540), [ShadowKV (`arXiv:2410.21465`)](https://arxiv.org/abs/2410.21465)), and December 2026 multimodal VLM KV designs—[BatonKV (`arXiv:2612.39449`)](https://arxiv.org/abs/2612.39449) for GQA KV-group allocation of full-FOV visual tokens vs. uniform spatial anchors in VRAM for unseen multi-turn queries, [Event-ReHead (`arXiv:2612.38729`)](https://arxiv.org/abs/2612.38729) for event-aware head retrieval with event-skeleton memory, and [CASK (`arXiv:2612.31482`)](https://arxiv.org/abs/2612.31482) for coverage-aware substitution selection in video KV compression—alongside [LoomKV (`arXiv:2611.32954`)](https://arxiv.org/abs/2611.32954) and [PanoSpec (`arXiv:2612.42594`)](https://arxiv.org/abs/2612.42594). Phase 4 (`src/sm89_fp4kv/multimodal.py`, `vllm_backend.py`, and `csrc/sm89_fp4kv_kernels.cu`) addresses two concrete bottlenecks when running `Qwen/Qwen3-VL-2B-Instruct` (`28` layers, `16` Q / `8` KV heads, `head_dim = 128`, 3D Interleaved M-RoPE `[24, 20, 20]`) on a `12 GiB` `Ada SM89` card:

1. **3D Interleaved M-RoPE Commutation & `vLLM V1` ViT Isolation**: `Qwen3-VL` applies 3D `[T, H, W]` interleaved frequencies using the same half-split `(d, d+64)` planar pairing (`d in 0..63`), so `compute_rope_commutative_k_smoother` commutes algebraically across all `(T, H, W)` axes (`max_rel_err = 8.19e-16` in FP64, `1.01e-6` in FP32) while taming extreme `Qwen3VLTextAttention.k_norm` channel outliers (`up to 5.00e6x` max/min at Layer 10). In `vllm_backend.py`, `install_vllm_allotrope_backend` isolates `CUSTOM` exclusively to `head_dim == 128` decoder layers while routing `head_dim == 64` ViT vision-encoder blocks transparently to native FlashAttention/SDPA.
2. **`Tile-Q` `SM89` `FP4 -> PRMT -> FP8-TC` Chunked-Prefill Kernel (`sm89_paged_chunk_prefill_fp4_bf16` & `vLLM` `2,320 B` AoSoA Variant)**: Resolves Phase 1–3's `M_q = 1` continuation-prefill bottleneck (which left 6 of `N = 8` Tensor-Core columns idle and re-read all historical KV pages `512` times per `512`-token video frame). `Tile-Q` packs `64` `(query_token, gqa_head)` columns (`32` query tokens × `2` GQA heads) per 4-warp CTA over a 3-stage `cp.async` ring (`kv_stages[3]`, `46,000 B` static smem, `206` regs, `0` spills), cooperatively unpacking `K` and pre-scaling `V` (`E2M1 × E4M3 -> E4M3`) once across 128 threads so $PV$ quantizes `P` once per 32 KV tokens instead of 8 times, cutting physical GDDR6 KV page reads by **`32.0x`** and shifting continuation prefill from GDDR6-bandwidth-bound into the Tensor-Core/SFU compute regime.
3. **2-Pass Per-Layer Query-Routed Focal Residual Promotion (`FocalResidualStreamingVLM`)**: Retains `100%` of the video stream in GPU VRAM at `4.52 bpe` (`Allotrope-SM89`) while sealing `8.00 bpe` Voronoi residuals in host-pinned DRAM. When a user query arrives (`Q` tokens), **Pass 1** runs `Tile-Q` over the 4-bit cache while fusing lock-free `atomic_max_f32` page-score scouting (`page_max_score_out`), a single coalesced UVA gather kernel (`sm89_reconstruct_voronoi_focal_pages`) promotes the **`Top-6.25%` per-layer focal pages** (`[28, K_focal]`, `0.50 bpe` once/turn) into a turn-persistent GPU BF16 focal ring and sets `kVptFocalSkipBit = (1u << 29)` in each layer's VPT, and **Pass 2 + all subsequent `CUDAGraph` decode tokens** merge `93.75%` 4-bit background (`lse_out`) with `6.25%` exact BF16 focal KV via FP32 Two-Term LSE (`<= 1` BF16 ULP, **`0.00 bpe/tok` PCIe during decode**).

#### 8a. Streaming Video Frame Ingestion (`512`-Tok `896×576` Frames) & `12 GiB` VRAM Crossover (`0.92` Cap = `11.03 GiB`)

| Context (`896×576` Frames, `504` ViT + `8` Header Tok/Frame) | `Exact In-VRAM BF16` (`16.00 bpe`, SDPA) | `Fair In-VRAM FP8` (`8.25 bpe`, `Tile-Q`) | `Allotrope-SM89` `M_q=1` Split-K (`4.52 bpe`) | `Allotrope-SM89` `Tile-Q` (`4.52 bpe`, `32x` KV Read Cut) | `Tile-Q` Speedup vs. `M_q=1` & Honest `FP8` Crossover |
|---|---:|---:|---:|---:|---|
| **`32,768`** (`64` frames) | `79.67 ms` attn<br>(`7.492 GiB` peak) | `102.02 ms` attn<br>(`5.916 GiB` peak) | `1,323.09 ms` attn<br>`1,415.39 ms` E2E (`0.71 FPS`) | **`125.43 ms`** attn (`4.34 TB/s` eq)<br>**`217.73 ms`** E2E (**`4.59 FPS`**, `5.085 GiB`) | **`10.55x`** attn / **`6.50x`** E2E (`2,351.6 tok/s`); `Fair FP8` fits & is `1.23x` faster on raw attn (`-0.83 GiB` VRAM saved by `4.52 bpe`) |
| **`65,536`** (`128` frames) | `183.70 ms` attn<br>(`10.992 GiB` peak) | `231.85 ms` attn<br>(`7.674 GiB` peak) | `3,297.79 ms` attn<br>`3,382.65 ms` E2E (`0.30 FPS`) | **`263.28 ms`** attn (`4.13 TB/s` eq)<br>**`348.14 ms`** E2E (**`2.87 FPS`**, `6.073 GiB`) | **`12.53x`** attn / **`9.72x`** E2E (`1,470.7 tok/s`); `BF16` hits `99.6%` of cap, `Fair FP8` fits up to `96K` (`9.524 GiB`) |
| **`131,072`** (`256` frames) | **OOM**<br>(`14.00 GiB` KV alone) | **OOM**<br>(`7.219 GiB` KV + `3.986 GiB` model) | `6,616.40 ms` attn<br>`6,699.50 ms` E2E (`0.15 FPS`) | **`530.52 ms`** attn (`4.10 TB/s` eq)<br>**`613.62 ms`** E2E (**`1.63 FPS`**, `8.049 GiB`) | **`12.47x`** attn / **`10.92x`** E2E (`834.4 tok/s`); **only resident policy at `128K` under `11.03 GiB` cap** |

#### 8b. 6-Arm `32K` (`64`-Frame) Real `Qwen3-VL-2B-Instruct` Visual Needle & Global Timeline Evaluation

Evaluated on a 64-frame `896×576` synthetic operations-dashboard stream (`32,768` tokens) across `20` fine-grained visual OCR needles (`8` 12-character `XXXX-YYYY-ZZZZ` hex digests, `6` RPC/TLS ports & PIDs, `6` dense table cells) and `12` global cross-frame timeline queries (event counts, region failover ordering, state transition frames; raw outputs in [`results/sm89_phase4_multimodal.json`](results/sm89_phase4_multimodal.json)):

| Arm (`32,768`-Token Visual Stream, `Qwen3-VL-2B-Instruct`) | GPU KV + Ring | Host DRAM / PCIe H2D per Turn | Visual Needles (`20` Exact / `12`-Char Hex Acc) | Global Timeline (`12` Queries) | Teacher-Forced Needle NLL / Mean KL vs. BF16 |
|---|---:|---:|---:|---:|---:|
| **1. Exact In-VRAM BF16** (`16.00 bpe`, ceiling; OOM at `128K`) | `3,584.0 MiB` | `0 MiB` / `0 MiB` | **`13/20` (`65.0%`)** / `90.62%` | **`4/12` (`33.3%`)** | `0.2650` / `0.0000` |
| **2. Fair In-VRAM FP8-E4M3** (`8.25 bpe`, unsmoothed; OOM at `128K`) | `1,848.0 MiB` | `0 MiB` / `0 MiB` | `10/20` (`50.0%`) / `81.25%` | `3/12` (`25.0%`) | `0.2635` / `0.0207` |
| **3. `InfiniPot-V` Eviction** (`TaR+VaN` `12.5%` = `4,096` tok retained) | `448.0 MiB` | `0 MiB` / `0 MiB` | `0/20` (`0.0%`) / `29.17%` | `2/12` (`16.7%`) | `2.0213` / `1.7239` |
| **4. `ReKV`-Style Top-6.25%-Only Host BF16** (`93.75%` background omitted) | `231.0 MiB` | `3,584.0 MiB` / `224.0 MiB` (`1.00 bpe`) | `5/20` (`25.0%`) / `30.21%` | `2/12` (`16.7%`) | `1.5429` / `1.2710` |
| **5. Pure In-VRAM Allotrope-SM89** (`4.52 bpe`, `0` PCIe, unlocks `128K`) | `1,013.1 MiB` | `0 MiB` / `0 MiB` | `9/20` (`45.0%`) / `75.00%` (`80.21%` stream)* | `2/12` (`16.7%`) | `0.4110` / `0.0870` |
| **6a. 2-Pass Focal Residual — Global-Union** (`Top-6.25%`, `0.50 bpe` turn) | `1,237.1 MiB` | `1,788.5 MiB` / `112.0 MiB` (`0.00`/tok) | **`11/20` (`55.0%`)** / `83.33%` | `2/12` (`16.7%`) | `0.3125` / `0.0487` |
| **6b. 2-Pass Focal Residual — Per-Layer Mean** (`[28, 128]`, `0.50 bpe` turn) | `1,237.1 MiB` | `1,788.5 MiB` / `112.0 MiB` (`0.00`/tok) | **`11/20` (`55.0%`)** / **`84.38%`** | `2/12` (`16.7%`) | **`0.3108`** / `0.0339` |
| **6c. 2-Pass Focal Residual — Per-Layer Max-Q/H** (`[28, 128]`, `0.50 bpe` turn) | `1,237.1 MiB` | `1,788.5 MiB` / `112.0 MiB` (`0.00`/tok) | **`11/20` (`55.0%`)** / `83.33%` | `2/12` (`16.7%`) | `0.3132` / **`0.0257`** |

- **Why both eviction (`InfiniPot-V`) and background-omitting retrieval (`ReKV`) collapse, and where Per-Layer routing matters**: Query-agnostic `12.5%` eviction drops historical OCR text before the user asks (`0/20`), while `ReKV` Top-`6.25%`-only BF16 retrieval omits the `93.75%` background context needed to calibrate attention sinks and frame headers (`5/20`, `KL = 1.2710`). Keeping `100%` of the timeline live in `4.52 bpe` VRAM while promoting `Top-6.25%` Voronoi residuals recovers **`11/20` (`55.0%`)** exact needles (`68.6%` of the NLL gap to BF16 and `1` more exact hit than unsmoothed `Fair FP8`). Across all 28 layers, **Per-Layer `[28, 128]` scouting** captures **`99.42%`** (`Mean`) / **`87.73%`** (`Max-Q/H`) of oracle BF16 top-page attention mass (`92.29%` page-set overlap, `51.13%–68.16%` target-frame coverage) vs. `90.63%` / `77.23%` (`66.00%` overlap, `14.11%–40.54%` coverage) for Global-Union, cutting KL by **`1.43x–1.89x`** (`0.0487 -> 0.0257`). *(Honest streaming-prefill variance: when inter-frame KV is also built via 4-bit `Tile-Q` rather than sealed from exact BF16 chunk activations, Pure 4-bit scores `9/20` (`80.21%` hex char), Global-Union scores `11/20` (`KL = 0.0681`), and Per-Layer scores `10/20` while still achieving lower NLL `0.3215` and KL `0.0579`.)*

#### 8c. Honest 2-Pass TTFT & 64-Token Turn Amdahl Decomposition (`Q = 64` Query + `64` Answer Tokens)

Query-routed focal residual recall is **not** zero-overhead at turn start: TTFT pays **Pass 1** (`28`-layer `Tile-Q` 4-bit scout) + **Coalesced UVA Focal Gather** (`0.50 bpe` once/turn) + **Pass 2** (`28`-layer Two-Term LSE prefill), after which the promoted focal pages stay resident in the turn BF16 ring for **`0.00 bpe/tok` `CUDAGraph` decode** (`FocalResidualStreamingVLM.answer_query_2pass(..., use_cudagraph=True)`, verified `64/64` greedy token-for-token parity against eager decode at `32K`, `64K`, and `128K`):

| Context (Promoted Focal Pages/Layer) | Honest 2-Pass TTFT Breakdown (`Pass 1 + UVA Gather + Pass 2`) | Zero-PCIe `CUDAGraph` Decode (`2-Term` vs. `Pure 4-bit`) | **Rung 0**: Full `8.00 bpe` Voronoi Spec Sweep ($\mathbb{E}[\tau]=10$) | **Rung 1**: + `Top-6.25%` Spatial Focal Filter | **Rung 2 (Phase 4)**: + Turn-Persistent Focal Ring `CUDAGraph` (`0.00 bpe/tok`) | Peak VRAM / Pinned Voronoi |
|---|---:|---:|---:|---:|---:|---:|
| **`32,768`** (`128` pg = `2,048` tok) | **`109.11 ms`**<br>(`44.11 + 26.45 + 38.55 ms`) | **`15.82 ms/tok`**<br>(vs. `15.21 ms` pure / `38.51 ms` eager) | `3,834.60 ms`<br>(`13,056.1 MiB` H2D) | `1,492.09 ms` (**`2.57x`**)<br>(`817.6 MiB` H2D) | **`1,105.69 ms`** (**`1.35x`** marg / **`3.47x`** cum)<br>(`112.0 MiB` H2D = **`116.6x` less PCIe**) | `5.266 GiB` /<br>`1.747 GiB` |
| **`65,536`** (`256` pg = `4,096` tok) | **`178.44 ms`**<br>(`73.06 + 48.88 + 56.51 ms`) | **`19.82 ms/tok`**<br>(vs. `19.28 ms` pure / `36.19 ms` eager) | `6,768.13 ms`<br>(`26,137.7 MiB` H2D) | `2,075.97 ms` (**`3.26x`**)<br>(`1,635.2 MiB` H2D) | **`1,427.37 ms`** (**`1.45x`** marg / **`4.74x`** cum)<br>(`224.0 MiB` H2D = **`116.7x` less PCIe**) | `6.481 GiB` /<br>`3.497 GiB` |
| **`131,072`** (`512` pg = `8,192` tok) | **`286.65 ms`**<br>(`112.16 + 83.88 + 90.60 ms`) | **`26.14 ms/tok`**<br>(vs. `24.54 ms` pure / `35.29 ms` eager) | `10,390.45 ms`<br>(`52,300.9 MiB` H2D) | `2,956.73 ms` (**`3.51x`**)<br>(`3,270.4 MiB` H2D) | **`1,933.46 ms`** (**`1.53x`** marg / **`5.37x`** cum)<br>(`448.0 MiB` H2D = **`116.7x` less PCIe**) | `8.910 GiB` /<br>`6.997 GiB` |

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

## Scope & Limitations (Phase 1–4 Roadmap)

- **Sub-`3K` crossover & `<= 96K` Fair FP8 trade-off**: At `2,048` tokens (`batch = 1`, `64.9 MiB` KV), 28-layer CUDAGraph decode is `2.05x` faster than BF16 SDPA (`0.521` vs. `1.071 ms`), but `25 us` (`5%`) slower than Fair Full-K32 FP8 (`0.496 ms`) because `65 MiB` does not yet saturate GDDR6 bandwidth enough to amortize `PRMT` + $H_{32}$; `Allotrope-SM89` overtakes Fair FP8 on single-token decode from `4,096` tokens (`1.09x`) up to `131,072` tokens (`1.71x`). On `512`-token `Tile-Q` chunked prefill (`Qwen3-VL-2B`), where `32x` KV read reuse shifts execution into the compute regime, `Fair In-VRAM FP8` fits up to `96K` (`9.524 GiB`) and runs `1.14x–1.23x` faster than `4.52 bpe` `Tile-Q` (`102.0 vs. 125.4 ms` at `32K`), before OOMing at `128K`.
- **Fresh-prefill epilogue vs. `Tile-Q` continuation chunks**: `AllotropeSM89AttentionImpl` dispatches uncached fresh prefill (including mixed continuous-batching steps with a fresh-prefill tail) to `flash_attn_varlen_func` while writing compressed KV pages via `sm89_vllm_reshape_and_cache_aosoa_bf16`, and routes cached continuation chunks (`num_computed_tokens > 0, Q >= 4`, e.g., `512`-token streaming video frames) to `sm89_vllm_paged_chunk_prefill_aosoa_bf16` (`Tile-Q`). Fusing $H_{32}$ + `E2M1` packing directly into the fresh FlashAttention prefill epilogue remains future work.
- **Bounded `num_fp8_rings` in `vLLM V1`**: The `vLLM V1` backend hashes active requests onto `num_fp8_rings` (default `32` rings = `128` FP8 pages/layer) alongside write-through FP4 slabs; if more than 32 concurrent active sequences collide on a ring slot, the evicted slot falls back cleanly to its write-through FP4 body page.
- **Hardware, model, and future-tier boundaries**: All benchmarks are measured on a single `Ada SM89` GPU (`RTX 4080 Laptop 12 GiB`, `13.2 GB/s` PCIe Gen4) with dense GQA `Qwen3-1.7B` and multimodal `Qwen3-VL-2B-Instruct` (`head_dim = 128`). Scaling residual escape rates and VLM global event-counting accuracy across `8B–72B` checkpoints, adapting to `Hopper SM90` (`WGMMA`/`TMA` + PCIe Gen5 `~55 GB/s`) or low-rank/sparse MLA/CSA2 KV architectures, and adding NVMe direct I/O tiers, L2 content-hash prefix deduplication, or multi-node RDMA NIC transport remain future work.

---

## Quick Start

```bash
# 1. Build C++17 / CUDA SM89 shared library and run 10/10 C++/CUDA unit tests
#    (exhaustive PRMT check + 0xFF NaN dirty-VRAM race test + 2320B AoSoA cookie test + dual residual codecs + subnormal rcp.ftz NaN guard + Phase 4 Tile-Q & Two-Term LSE)
make all test ARCH=sm_89

# 2. Run 24/24 Python + CUDAGraph + vLLM V1 + Phase 2/3 cross-tier + Phase 4 multimodal contract tests and public-tree hygiene check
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

Raw sanitized measurements live in [`results/sm89_rtx4080_qwen3_17b.json`](results/sm89_rtx4080_qwen3_17b.json), [`results/sm89_phase2_cross_tier.json`](results/sm89_phase2_cross_tier.json), [`results/sm89_phase3_residual_spec.json`](results/sm89_phase3_residual_spec.json), and [`results/sm89_phase4_multimodal.json`](results/sm89_phase4_multimodal.json). Licensed under [MIT](LICENSE).
