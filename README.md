# sm89-fp4kv-on-fp8tc

Fused 4-bit (`E2M1` / `FP4`) paged KV-cache runtime, Prefill-to-Decode (PD) wire-transfer codec, and **Ada `SM89` native FP8 Tensor-Core** Flash-Decoding kernel (`mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`), grounded in two December 2026 LLM-serving papers:

- **Dovetail** (*"Enabling FP4 KV Cache for Efficient LLM Serving on FP8-Capable GPUs"*, [`arXiv:2612.04377`](https://arxiv.org/abs/2612.04377)): representation–kernel–runtime co-design pairing outlier-smoothing transformations with fused `FP4 -> FP8` Tensor-Core execution;
- **Allotrope** (*"Unifying Mixed-Precision KV Cache Policies for LLM Serving"*, [`arXiv:2612.14202`](https://arxiv.org/abs/2612.14202)): decoupled format-specific slab pools addressed through a tagged Virtual Page Table (VPT) with zero cross-tier page-padding waste and live streaming page demotion.

---

## 1. Why FP4-on-FP8-Tensor-Core Matters on Ada `SM89` / Hopper `SM90`

Widely deployed inference GPUs such as **NVIDIA L20, L40S, RTX 4090 / 4080 (`Ada SM89`)** and **H20 / H100 (`Hopper SM90`)** expose **native FP8 (`E4M3` / `E5M2`) Tensor Cores**, not Blackwell (`SM100`/`SM120`) hardware `NVFP4` Tensor Cores. Naive 4-bit KV caches on `SM89` hit two bottlenecks:
1. **Dequantization ALU / bandwidth overhead**: unpacking 4-bit weights into FP16/BF16 in software or lookup tables stalls warp issue slots and forfeits `SM89` FP8 Tensor-Core throughput.
2. **Post-QK-Norm & RoPE outlier collapse**: in models such as `Qwen3-1.7B`, Layer-0 `self_attn.k_norm.weight` reaches **`68.0` vs. a `1.98` median (`34.4x` channel gain)**. Direct 16-channel `E2M1` quantization sets the micro-block scale from that single outlier channel and crushes off-diagonal semantic channels into the `[-0.25, +0.25]` `E2M1` zero deadzone (`mean KL = 0.2044 nats`, `P95 KL = 1.5700 nats` at `2K`).

### Architecture & Hardware Co-Design

```mermaid
flowchart LR
  K["Post-RoPE Q, K, V (BF16)"] --> S["RoPE-Commutative QK-Norm Smoother (alpha=0.85)"]
  S --> H["5-Stage Warp-Shuffle Walsh-Hadamard H_32"]
  H --> VPT["Allotrope Tagged VPT (Bit 30 Tier Flag)"]
  VPT --> FP8["FP8 Pool (Sink-16 + Recent-48 Window, 4224 B/page-head)"]
  VPT --> FP4["FP4 Pool (E2M1 + E4M3 Micro-Scale, 2312 B/page-head)"]
  FP8 -->|Streaming Demotion| FP4
  FP4 --> PRMT["1-Cycle PRMT (__byte_perm) E2M1x4 -> E4M3x4"]
  FP8 --> MMA["SM89 mma.sync.m16n8k32.f32.e4m3.e4m3.f32 (Both QK^T & PV)"]
  PRMT --> MMA
  MMA --> RED["Split-K LSE Reduce + Fused Inverse H_32 -> BF16 Out"]
```

1. **Zero-Calibration RoPE-Commutative `k_norm` Channel Smoother (`cache.py`)**:
   For half-rotated RoPE channel pairs $(d, d + 64)$, isotropic pair scaling $\gamma_d = \sqrt{\frac{1}{2}(w_d^2 + w_{d+64}^2)}$ satisfies $\gamma_d \equiv \gamma_{d+64}$ and commutes algebraically with planar RoPE rotation $R(\theta_d)$. Setting $s_d = (\gamma_d / \mathrm{median}(\gamma))^{0.85}$ whitens deterministic `k_norm` outliers on 4-bit $K$ (`S^{-1} K`) while absorbing $S Q$ into 8-bit `E4M3` queries at zero KV memory cost.
2. **In-Register Warp-Shuffle Fast Walsh-Hadamard Transform ($H_{32}$)**:
   Applies a 5-stage butterfly `__shfl_xor_sync` orthogonal $H_{32}$ transform ($H_{32}^T = H_{32}, H_{32}^2 = I_{32}$, zero shared-memory bank conflicts) to both $K$ and $V$ on write, and fuses the single output inverse $H_{32}$ transform directly into the Split-K log-sum-exp reduction epilogue (`paged_decode_reduce_kernel`).
3. **Single-Cycle `PRMT` Register Unpack (`E2M1x4 -> E4M3x4`) into `SM89` FP8 `mma.sync` for Both $Q K^T$ and $P V$**:
   - All 8 unsigned `E2M1` (`1s-2e-1m`, bias 1) magnitudes `{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}` map to the exact 8-byte `E4M3` (`1s-4e-3m`, bias 7) table `{0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C}`, packed in two 32-bit constants (`0x3C383000u`, `0x4C484440u`). One hardware `__byte_perm` (`PRMT`) instruction + 3 bitwise sign shifts unpacks 4 `E2M1` nibbles directly into a 32-bit `E4M3x4` Tensor-Core operand register with zero LUT loads and zero branches.
   - `K` pages are packed token-major (`[16 tokens, 64B]`) for $Q K^T$, whereas `V` pages are packed channel-major per 16-channel micro-group (`[8 groups, 16 channels, 8B]`) so $V$'s 16-element `E4M3` micro-scales $s^V_{t,g}$ absorb directly into the 16-token softmax weights $\tilde{P}^{(g)}_{q,t} = P_{q,t} s^V_{t,g}$, driving **both $Q K^T$ and $P V$ on `SM89` FP8 Tensor Cores**.
4. **Allotrope Tagged Virtual Page Table & Live Streaming Page Demotion**:
   Each VPT entry carries `(is_fp8 << 30) | phys_page_id`, indexing separate unpadded `FP4` (`2,312 B/page-head` = `31.61 KiB/tok` across 28 layers) and `FP8` (`4,224 B/page-head` = `57.75 KiB/tok`) slab pools. Page `0` (`16` sink tokens) and the latest `3` pages (`48` recent tokens) stay in `FP8`; as decode advances past a 16-token boundary, `sm89_demote_fp8_pages_to_fp4` demotes exiting `FP8` pages into `FP4` slabs in-place on the GPU.

---

## 2. Empirical Results (`RTX 4080 Laptop GPU` 12 GB `SM89` + `Qwen3-1.7B` 28L GQA)

### 2.1 28-Layer Paged Decode Latency, Effective HBM Bandwidth & `128K` Capacity Scaling

`Qwen3-1.7B` (`28` layers, `16` query heads, `8` KV heads, `head_dim=128`, `batch_size=1`, shuffled non-contiguous physical pages):

| Context Tokens | `BF16 SDPA` (`112.0 KiB/tok`) | `SM89-FP8-TC` (`57.8 KiB/tok`, `1.94x`) | `Naive-E2M1` (`31.6 KiB/tok`, `3.54x`) | `Dovetail-SM89` (`31.6 KiB/tok`, `3.54x`) | Speedup & BF16-Equiv BW (`Dovetail-SM89`) |
|---:|---:|---:|---:|---:|---|
| `4,096` | `1.780 ms` (`448 MiB`) | `2.043 ms` (`231 MiB`) | `2.132 ms` (`126.4 MiB`) | `2.355 ms` (`128.1 MiB`) | `0.76x` (`199.5 GB/s` launch-bound) |
| `8,192` | `2.963 ms` (`896 MiB`) | `4.027 ms` (`462 MiB`) | `3.956 ms` (`252.9 MiB`) | `4.180 ms` (`254.5 MiB`) | `0.71x` (`224.8 GB/s` launch-bound) |
| `16,384` | `5.950 ms` (`1,792 MiB`) | `4.070 ms` (`924 MiB`) | `4.619 ms` (`505.8 MiB`) | **`4.550 ms`** (`507.4 MiB`) | **`1.31x`** (`413.0 GB/s` > physical GDDR6) |
| `32,768` | `10.292 ms` (`3,584 MiB`) | `5.576 ms` (`1,848 MiB`) | `5.182 ms` (`1,011.5 MiB`) | **`5.286 ms`** (`1,013.1 MiB`) | **`1.95x`** (`711.0 GB/s` BF16-equiv) |
| `65,536` | `19.603 ms` (`7,168 MiB`) | `11.519 ms` (`3,696 MiB`) | `9.998 ms` (`2,023.0 MiB`) | **`9.498 ms`** (`2,024.6 MiB`) | **`2.06x`** (**`791.4 GB/s`** BF16-equiv vs `383.4 GB/s` BF16 ceiling) |
| **`131,072`** | `288.516 ms`* (`14,336 MiB` > `12 GB` HBM!) | `21.900 ms` (`7,392 MiB`) | `19.686 ms` (`4,046.0 MiB`) | **`19.804 ms`** (**`4,047.6 MiB`**) | **`14.57x` vs WDDM-spilled BF16** (`1.11x` faster & `-3.27 GiB` vs FP8) |

*\*At `131,072` tokens, `BF16` KV requires `14.00 GiB`, overflowing the `12.00 GiB` physical HBM into PCIe shared memory (`52.1 GB/s`), whereas `Dovetail-SM89` holds all 28 layers of `128K` KV inside **`3.953 GiB`**, leaving `> 4.5 GiB` HBM for `Qwen3-1.7B` weights and activations.*

### 2.2 End-to-End `Qwen3-1.7B` Quality Ablation (Teacher-Forced KL, Perplexity & Multi-Depth Needle Retrieval)

Evaluated over `48` teacher-forced continuation steps on real Python standard-library source modules (`ast`, `difflib`, `statistics`, `argparse`, `collections`) plus 5-depth (`10%, 30%, 50%, 70%, 90%`) 6-digit passkey retrieval at `4K` and `16K` tokens:

| Context | Policy | KV Footprint | Mean $\mathrm{KL}(P_{\text{BF16}} \parallel P)$ | P95 $\mathrm{KL}$ (nats) | Top-1 Token Match | Continuation PPL ($\Delta$ vs BF16) |
|---:|---|---:|---:|---:|---:|---:|
| `2,048` | `BF16 Reference` | `229.3 MiB` | `0` | `0` | `100.0%` | `1.3760` (`—`) |
| `2,048` | `SM89-FP8-TC` | `118.2 MiB` | `0.005458` | `0.024807` | `95.83%` | `1.3839` (`+0.0079`) |
| `2,048` | `Naive-E2M1` | `64.7 MiB` | `0.204397` | `1.569950` | `89.58%` | `1.7849` (`+0.4089`) |
| `2,048` | `H32 + Smoother (All-FP4)` | `64.7 MiB` | `0.066929` | `0.454524` | `91.67%` | `1.5231` (`+0.1471`) |
| `2,048` | **`Dovetail-SM89`** | **`66.3 MiB`** | **`0.010997` (`-18.6x`)** | **`0.038002` (`-41.3x`)** | **`97.92%`** | **`1.4729` (`+0.0969`)** |
| `4,096` | `BF16 Reference` | `453.3 MiB` | `0` | `0` | `100.0%` | `13.9065` (`—`) |
| `4,096` | `SM89-FP8-TC` | `233.7 MiB` | `0.003426` | `0.014645` | `100.0%` | `14.2260` (`+0.3195`) |
| `4,096` | `Naive-E2M1` | `127.9 MiB` | `0.044280` | `0.162724` | `97.92%` | `16.3408` (`+2.4343`) |
| `4,096` | `H32 + Smoother (All-FP4)` | `127.9 MiB` | `0.063946` | `0.306709` | `93.75%` | `18.0497` (`+4.1433`) |
| `4,096` | **`Dovetail-SM89`** | **`129.6 MiB`** | **`0.005807` (`-7.6x`)** | **`0.017870` (`-9.1x`)** | **`100.0%`** | **`14.1167` (`+0.2102`)** |
| `8,192` | `BF16 Reference` | `901.3 MiB` | `0` | `0` | `100.0%` | `1.4339` (`—`) |
| `8,192` | `SM89-FP8-TC` | `464.7 MiB` | `0.021030` | `0.064078` | `97.92%` | `1.6045` (`+0.1706`) |
| `8,192` | `Naive-E2M1` | `254.4 MiB` | `0.086286` | `0.303202` | `91.67%` | `1.7595` (`+0.3256`) |
| `8,192` | `H32 + Smoother (All-FP4)` | `254.4 MiB` | `0.050531` | `0.303908` | `93.75%` | `1.7045` (`+0.2705`) |
| `8,192` | **`Dovetail-SM89`** | **`256.0 MiB`** | **`0.032271` (`-2.7x`)** | **`0.072709` (`-4.2x`)** | **`95.83%`** | **`1.4983` (`+0.0643`)** |

- **Passkey / Needle-in-a-Haystack Retrieval (`10%, 30%, 50%, 70%, 90%` depths)**: `Dovetail-SM89` achieves **`5/5 (100%)` at `4,096` tokens** and **`5/5 (100%)` at `16,384` tokens** (`10/10` exact greedy continuation match against `BF16 Reference`).
- **Complementary Ablation Finding**: At high-entropy transition boundaries (`4,096` row, `PPL = 13.91`), all-FP4 quantization without a protected sink/recency window (`h32_e2m1`) degrades local token calibration (`+4.14` $\Delta$PPL), whereas adding Allotrope's `64`-token `FP8` Sink+Recent VPT window (`+1.63 MiB` total across 28 layers) drops $\Delta$PPL to **`+0.2102`** and restores **`100.0%` (`48/48`)** Top-1 agreement.

### 2.3 Prefill-to-Decode (PD) Disaggregation KV Wire-Transfer Speedup (`28` Layers)

Includes GPU `sm89_pd_pack_pages` $\to$ pinned host DMA (`D2H`) $\to$ transport (intra-host PCIe or loopback TCP socket) $\to$ consumer GPU DMA (`H2D`) $\to$ disjoint physical page `sm89_pd_unpack_pages`, verified for **100% bitwise-identical decode outputs** on the consumer:

| Prefill Tokens | `BF16 Raw` Wire Payload / PCIe / TCP | `SM89-FP8-TC` Wire Payload / PCIe / TCP | `Dovetail-SM89` Wire Payload / PCIe / TCP | `Dovetail-SM89` PD Speedup (`PCIe` / `TCP`) |
|---:|---|---|---|---:|
| `4,096` | `448.0 MiB` / `71.02 ms` / `2,347.7 ms` | `231.0 MiB` / `44.59 ms` / `1,098.5 ms` | **`128.07 MiB` (`3.50x` smaller)** / **`26.74 ms`** / **`639.2 ms`** | **`2.66x` / `3.67x`** (bitwise exact) |
| `16,384` | `1,792.0 MiB` / `283.76 ms` / `8,901.3 ms` | `924.0 MiB` / `165.10 ms` / `4,328.5 ms` | **`507.38 MiB` (`3.53x` smaller)** / **`95.94 ms`** / **`2,595.9 ms`** | **`2.96x` / `3.43x`** (bitwise exact) |
| `32,768` | `3,584.0 MiB` / `567.34 ms` / `17,879.7 ms` | `1,848.0 MiB` / `324.91 ms` / `8,735.4 ms` | **`1,013.13 MiB` (`3.54x` smaller)** / **`185.60 ms`** / **`4,701.7 ms`** | **`3.06x` / `3.80x`** (bitwise exact) |

---

## 3. Build, Test & Benchmark

```bash
# 1. Build C++17 / CUDA SM89 shared library and run standalone CUDA unit tests
make all test ARCH=sm_89

# 2. Run Python + GPU contract & public-hygiene pytest suite
pip install -e ".[dev]"
pytest -q
python3 tools/check_public_tree.py

# 3. Reproduce full 4K..128K decode scaling, PD wire-transfer, and Qwen3-1.7B evaluation
sm89-fp4kv-bench \
  --model /path/to/local/Qwen3-1.7B \
  --output results/sm89_rtx4080_qwen3_17b.json
```

### Repository Layout

- `include/sm89_fp4kv.hpp` & `csrc/sm89_fp4kv_kernels.cu`: `C++17`/CUDA PTX kernels (`PRMT` `E2M1x4 -> E4M3x4` unpack, `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` Split-K Flash-Decoding, 5-stage `__shfl_xor_sync` Walsh-Hadamard $H_{32}$, live `FP8 -> FP4` page demotion, and PD wire pack/unpack).
- `src/sm89_fp4kv/cache.py`: `AllotropeMixedPrecisionKVCache`, tagged Virtual Page Table slab allocator, and RoPE-commutative `k_norm` smoother.
- `src/sm89_fp4kv/qwen3_eval.py` & `src/sm89_fp4kv/cli.py`: 28-layer `4K..128K` decode scaling, PD wire-transfer benchmark, and `Qwen3-1.7B` teacher-forced KL / perplexity / needle retrieval harness.
- `tests/test_sm89_fp4kv_cuda.cu` & `tests/test_sm89_fp4kv.py`: Exhaustive `65,536`-state `PRMT` & $H_{32}$ verification, outlier ablation, live page-demotion, and PD wire bit-exactness tests.
- `results/sm89_rtx4080_qwen3_17b.json`: Sanitized raw measurements from an `RTX 4080 Laptop GPU` (`SM89`, 12 GB).

## License

[MIT](LICENSE)
