#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sm89_fp4kv {

// Virtual Page Table (VPT) tag bits (Allotrope-style separate format slab pools + Phase 4 Two-Term LSE skip):
// Bit 30 = 0 -> TIER_FP4_E2M1 physical page index in FP4 slab pool
// Bit 30 = 1 -> TIER_FP8_E4M3 physical page index in FP8 slab pool
// Bit 29 = 1 -> Promoted focal page (skipped in 4-bit background attention for exact Two-Term LSE merge)
constexpr uint32_t kVptTierFp8Bit   = (1u << 30);
constexpr uint32_t kVptFocalSkipBit = (1u << 29);
constexpr uint32_t kVptPhysMask     = (1u << 29) - 1u;

constexpr int kPageSize     = 16;   // 16 tokens per KV page (matches m16n8k32 M=16)
constexpr int kHeadDim      = 128;  // 8 micro-groups of 16 channels (4 K=32 pairs)
constexpr int kMicroGroup   = 16;
constexpr int kNumGroups    = kHeadDim / kMicroGroup;  // 8
constexpr int kNumPairs     = kHeadDim / 32;           // 4 full K=32 MMA pairs
constexpr int kMaxGqaRatio  = 8;    // up to 8 query heads per KV head per tile

// Exact byte footprints per (page=16 tokens, single KV head):
// FP4 E2M1 slab (K or V):
//   - packed nibbles: 16 * 64 = 1024 B
//   - E4M3 micro-scales (16 * 8): 128 B
//   - FP32 page super-scale: 4 B
//   Total per K or V page-head = 1156 B (2312 B for K+V = 144.5 B/tok/head)
constexpr int kFp4PackedBytesPerPageHead = 1024;
constexpr int kFp4MScaleBytesPerPageHead = 128;
constexpr int kFp4WireBytesPerPageHead   = 2 * (kFp4PackedBytesPerPageHead + kFp4MScaleBytesPerPageHead + 4);  // 2312 B

// vLLM V1 Block-Local AoSoA record per (block_id, kv_head):
//   [0..1024)    k_fp4_data   (1024 B, 16B-aligned)
//   [1024..2048) v_fp4_data   (1024 B, 16B-aligned)
//   [2048..2176) k_fp4_mscale (128 B,  16B-aligned)
//   [2176..2304) v_fp4_mscale (128 B,  16B-aligned)
//   [2304..2308) k_fp4_pscale (float32)
//   [2308..2312) v_fp4_pscale (float32)
//   [2312..2316) ring_cookie  (uint32_t monotonic epoch tag for ops.swap_blocks ABA immunity)
//   [2316..2320) pad0         (uint32_t zero pad -> 2320 B = 145 * 16B, 16B-aligned even at H_kv=1)
constexpr int kFp4VllmBlockHeadBytes     = 2320;

// Host-Pinned Residual Bit-Plane payload bytes per sealed 16-token (page, kv_head):
//   K residual [16 * 128] + V residual [16 * 128] = 4096 B/page-head (8.00 bpe = 2.00x vs 8192 B BF16)
constexpr int kResidualFixedBytesPerPageHead = 2 * kPageSize * kHeadDim;  // 4096 B

// FP8 E4M3 slab (K or V, protected Attention Sink + Recent-64 Window):
//   - E4M3 data: 16 * 128 = 2048 B
//   - FP32 per-token scale: 16 * 4 = 64 B
//   Total per K or V page-head = 2112 B (4224 B for K+V = 264.0 B/tok/head)
constexpr int kFp8DataBytesPerPageHead  = 2048;
constexpr int kFp8ScaleBytesPerPageHead = 64;
constexpr int kFp8WireBytesPerPageHead  = 2 * (kFp8DataBytesPerPageHead + kFp8ScaleBytesPerPageHead);  // 4224 B

}  // namespace sm89_fp4kv

extern "C" {

// Write BF16 K and V tokens [num_tokens, num_kv_heads, 128] into paged slabs.
// Race-free page-grouped execution: all tokens targeting the same physical VPT page
// in a launch are cooperatively reduced and quantized within a single multi-warp CTA,
// eliminating cross-CTA pscale races and sanitizing uninitialized tail slots.
int sm89_write_kv_paged_bf16(
    const void* k_bf16,               // [num_tokens, num_kv_heads, 128] __nv_bfloat16
    const void* v_bf16,               // [num_tokens, num_kv_heads, 128] __nv_bfloat16
    const float* k_smooth_inv,        // optional [128] float (1 / s_smooth per channel; nullptr => 1.0f)
    const uint32_t* token_vpt,        // [num_tokens] ((is_fp8 ? kVptTierFp8Bit : 0) | phys_page)
    const int32_t* token_slot_in_pg,  // [num_tokens] 0..15
    void* k_fp4_data,                 // [max_fp4_pages, num_kv_heads, 1024] uint8_t
    void* k_fp4_mscale,               // [max_fp4_pages, num_kv_heads, 128]  uint8_t (E4M3)
    float* k_fp4_pscale,              // [max_fp4_pages, num_kv_heads]       float
    void* v_fp4_data,                 // [max_fp4_pages, num_kv_heads, 1024] uint8_t (channel-major per group)
    void* v_fp4_mscale,               // [max_fp4_pages, num_kv_heads, 128]  uint8_t (E4M3, [8, 16])
    float* v_fp4_pscale,              // [max_fp4_pages, num_kv_heads]       float
    void* k_fp8_data,                 // [max_fp8_pages, num_kv_heads, 2048] uint8_t (E4M3)
    float* k_fp8_scale,               // [max_fp8_pages, num_kv_heads, 16]   float
    void* v_fp8_data,                 // [max_fp8_pages, num_kv_heads, 2048] uint8_t (E4M3, channel-major per group)
    float* v_fp8_scale,               // [max_fp8_pages, num_kv_heads, 16]   float
    int num_tokens,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    int full_pages_mode,
    cudaStream_t stream);

// Device-driven continuous-batching single-token decode KV append (100% CUDA-Graph capturable):
// Reads post-increment seq_lens[b] on device and writes token (seq_lens[b] - 1) into
// block_table_vpt[b, (seq_lens[b] - 1) / 16] at slot ((seq_lens[b] - 1) % 16).
int sm89_append_decode_kv_batch_bf16(
    const void* k_bf16,               // [batch_size, num_kv_heads, 128] __nv_bfloat16
    const void* v_bf16,               // [batch_size, num_kv_heads, 128] __nv_bfloat16
    const float* k_smooth_inv,        // optional [128] float
    const uint32_t* block_table_vpt,  // [batch_size, max_pages_per_seq]
    const int32_t* seq_lens,          // [batch_size] valid KV sequence length AFTER including this token
    void* k_fp4_data,
    void* k_fp4_mscale,
    float* k_fp4_pscale,
    void* v_fp4_data,
    void* v_fp4_mscale,
    float* v_fp4_pscale,
    void* k_fp8_data,
    float* k_fp8_scale,
    void* v_fp8_data,
    float* v_fp8_scale,
    int batch_size,
    int num_kv_heads,
    int max_pages_per_seq,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

// Demote full 16-token pages from the FP8 recent-window slab pool into the FP4 body slab pool
// in-place on GPU (preserving any prior Hadamard rotation without touching BF16 activations).
int sm89_demote_fp8_pages_to_fp4(
    const uint32_t* src_fp8_phys_pages,  // [num_demote_pages]
    const uint32_t* dst_fp4_phys_pages,  // [num_demote_pages]
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    void* k_fp4_data,
    void* k_fp4_mscale,
    float* k_fp4_pscale,
    void* v_fp4_data,
    void* v_fp4_mscale,
    float* v_fp4_pscale,
    int num_demote_pages,
    int num_kv_heads,
    cudaStream_t stream);

// Ada SM89 Full-K32 4-Warp FP8 Tensor-Core Paged Decode Attention (Split-K Flash-Decoding):
// Consumes mixed-precision Virtual Page Table (block_table[batch, max_pages_per_seq] of VPT entries),
// staging 128-bit coalesced cp.async tiles across 4 warps and driving 100% K=32 utilized
// mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 in both QK^T (32-ch dual micro-group)
// and PV (32-tok dual page). Fuses output normalization & inverse H_32 directly when num_splits == 1.
int sm89_paged_decode_attention_bf16(
    const void* q_bf16,               // [batch_size, num_q_heads, 128] __nv_bfloat16
    const float* q_smooth,            // optional [128] float (s_smooth per channel; nullptr => 1.0f)
    const uint32_t* block_table_vpt,  // [batch_size, max_pages_per_seq] VPT tagged page IDs
    const int32_t* seq_lens,          // [batch_size] valid KV sequence length per request
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    float* workspace_partial_o,       // [batch_size, num_q_heads, max_splits, 128] float
    float* workspace_partial_ml,      // [batch_size, num_q_heads, max_splits, 2]   float (m, l)
    void* out_bf16,                   // [batch_size, num_q_heads, 128] __nv_bfloat16
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int max_pages_per_seq,
    int num_splits,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

// vLLM V1 Ragged Strided reshape_and_cache + Tagged GPU FP8 Sink/Recent Window Ring:
// Writes strided BF16 K/V directly from vLLM's QKV buffer into compressed FP4 block slabs
// via int64 slot_mapping (skipping PAD_SLOT_ID < 0), while populating an invariant
// root-block-indexed FP8 ring cache for Sink (page 0) and Recent-3 (48-tok) pages.
int sm89_vllm_reshape_and_cache_bf16(
    const void* k_bf16,
    int64_t k_tok_stride,             // stride(0) of key in __nv_bfloat16 elements
    const void* v_bf16,
    int64_t v_tok_stride,             // stride(0) of value in __nv_bfloat16 elements
    const float* k_smooth_inv,        // optional [128] float
    const int64_t* slot_mapping,      // [num_tokens] vLLM slot_mapping (block_id * 16 + offset; <0 skipped)
    const int32_t* query_start_loc,   // optional [num_reqs + 1] (enables exact Sink/Recent FP8 ring tagging)
    const int32_t* seq_lens,          // optional [num_reqs]
    const int32_t* block_table,       // optional [num_reqs, block_table_stride]
    int block_table_stride,
    int num_reqs,
    void* k_fp4_data,
    void* k_fp4_mscale,
    float* k_fp4_pscale,
    void* v_fp4_data,
    void* v_fp4_mscale,
    float* v_fp4_pscale,
    void* k_fp8_data,
    float* k_fp8_scale,
    void* v_fp8_data,
    float* v_fp8_scale,
    int32_t* fp8_ring_owner,          // [num_fp8_rings * 4] tagged ((block_id << 5) | valid_toks), or nullptr
    int num_tokens,
    int num_kv_heads,
    int num_fp8_rings,                // power-of-2 number of 4-page (1 Sink + 3 Recent) FP8 rings, or 0
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

// vLLM V1 Ragged & Batched Paged Attention (supports both pure decode max_query_len==1 with CUDA Graphs
// and mixed continuous-batching decode + chunked/prefix-cached prefill via query_start_loc):
int sm89_vllm_paged_attention_bf16(
    const void* q_bf16,
    int64_t q_tok_stride,             // stride(0) of query in __nv_bfloat16 elements
    const float* q_smooth,            // optional [128] float
    const int32_t* block_table,       // [num_reqs, block_table_stride] physical block IDs
    int block_table_stride,
    const int32_t* seq_lens,          // [num_reqs]
    const int32_t* query_start_loc,   // [num_reqs + 1] (nullptr when num_query_tokens == num_reqs, 1 tok/req)
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    const int32_t* fp8_ring_owner,    // [num_fp8_rings * 4] or nullptr
    float* workspace_partial_o,       // [num_query_tokens, num_q_heads, num_splits, 128]
    float* workspace_partial_ml,      // [num_query_tokens, num_q_heads, num_splits, 2]
    void* out_bf16,
    int64_t out_tok_stride,           // stride(0) of output in __nv_bfloat16 elements
    int num_query_tokens,
    int num_reqs,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int num_fp8_rings,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

// Compressed KV Page Serialization & Pinned Host DMA Pack / Unpack Kernels:
int sm89_pd_pack_pages(
    const uint32_t* src_vpt_pages,    // [num_pages]
    const int64_t* page_wire_offsets, // [num_pages] byte offset per page in wire_buffer
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    uint8_t* wire_buffer,
    int num_pages,
    int num_kv_heads,
    cudaStream_t stream);

int sm89_pd_unpack_pages(
    const uint8_t* wire_buffer,
    const uint32_t* dst_vpt_pages,    // [num_pages]
    const int64_t* page_wire_offsets, // [num_pages]
    void* k_fp4_data,
    void* k_fp4_mscale,
    float* k_fp4_pscale,
    void* v_fp4_data,
    void* v_fp4_mscale,
    float* v_fp4_pscale,
    void* k_fp8_data,
    float* k_fp8_scale,
    void* v_fp8_data,
    float* v_fp8_scale,
    int num_pages,
    int num_kv_heads,
    cudaStream_t stream);

// Phase 3.1: vLLM V1 16B-Aligned Block-Local AoSoA (2320 B/page-head) reshape_and_cache & paged_attention.
// Preserves per-block contiguity so vLLM `ops.swap_blocks` / `CpuGpuOffloadingHandler` swaps blocks
// via direct zero-pack DMA, with self-verifying per-(block, kv_head) epoch cookies preventing stale FP8 ring hits.
int sm89_vllm_reshape_and_cache_aosoa_bf16(
    const void* k_bf16,
    int64_t k_tok_stride,
    const void* v_bf16,
    int64_t v_tok_stride,
    const float* k_smooth_inv,
    const int64_t* slot_mapping,
    const int32_t* query_start_loc,
    const int32_t* seq_lens,
    const int32_t* block_table,
    int block_table_stride,
    int num_reqs,
    void* kv_cache_aosoa,             // [num_blocks, num_kv_heads * 2320] uint8_t
    void* k_fp8_data,
    float* k_fp8_scale,
    void* v_fp8_data,
    float* v_fp8_scale,
    int32_t* fp8_ring_owner,          // [num_fp8_rings * 4 * num_kv_heads] or nullptr
    uint32_t* fp8_ring_cookie,        // [num_fp8_rings * 4 * num_kv_heads] or nullptr
    uint32_t* ring_epoch_counter,     // [1] device monotonic counter or nullptr
    int num_tokens,
    int num_kv_heads,
    int num_fp8_rings,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

int sm89_vllm_paged_attention_aosoa_bf16(
    const void* q_bf16,
    int64_t q_tok_stride,
    const float* q_smooth,
    const int32_t* block_table,
    int block_table_stride,
    const int32_t* seq_lens,
    const int32_t* query_start_loc,
    const void* kv_cache_aosoa,       // [num_blocks, num_kv_heads * 2320] uint8_t
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    const int32_t* fp8_ring_owner,    // [num_fp8_rings * 4 * num_kv_heads] or nullptr
    const uint32_t* fp8_ring_cookie,  // [num_fp8_rings * 4 * num_kv_heads] or nullptr
    float* workspace_partial_o,
    float* workspace_partial_ml,
    void* out_bf16,
    int64_t out_tok_stride,
    int num_query_tokens,
    int num_reqs,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int num_fp8_rings,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

// Phase 3.2 Mode A: Fixed-Width 8.00-bpe (2.00x) Zero-Scale-Byte Hadamard-Domain E2M1-Voronoi Residual Codec.
int sm89_encode_voronoi_residual_pages(
    const void* k_bf16,               // [num_pages * 16, num_kv_heads, 128] __nv_bfloat16
    const void* v_bf16,               // [num_pages * 16, num_kv_heads, 128] __nv_bfloat16
    const float* k_smooth_inv,        // optional [128] float (nullptr => 1.0f)
    const uint32_t* fp4_phys_pages,   // [num_pages] VPT or physical FP4 page IDs
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    uint8_t* residual_u8_out,         // [num_pages, num_kv_heads, 4096] uint8_t
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

int sm89_reconstruct_voronoi_residual_pages(
    const uint32_t* fp4_phys_pages,   // [num_pages] VPT or physical FP4 page IDs
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const uint8_t* residual_u8_in,    // [num_pages, num_kv_heads, 4096] uint8_t
    const float* q_smooth,            // optional [128] float (nullptr => 1.0f)
    void* k_bf16_out,                 // [num_pages * 16, num_kv_heads, 128] __nv_bfloat16
    void* v_bf16_out,                 // [num_pages * 16, num_kv_heads, 128] __nv_bfloat16
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

// Phase 3.2 Mode B: Zero-Index-Bit Warp-Ballot Sentinel (~9.82-bpe = 1.63x) 100% Bit-Exact IEEE BF16 Codec.
// Step 1: Count escapes (|delta_u16| > 127) per (page, kv_head) and compute exclusive scan in ph_esc_offsets[0..num_ph].
int sm89_count_bitexact_sentinel_escapes(
    const void* k_bf16,               // [num_pages * 16, num_kv_heads, 128] __nv_bfloat16
    const void* v_bf16,               // [num_pages * 16, num_kv_heads, 128] __nv_bfloat16
    const float* q_smooth,            // optional [128] float (nullptr => 1.0f)
    const uint32_t* fp4_phys_pages,   // [num_pages]
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    int32_t* ph_esc_offsets,          // [num_pages * num_kv_heads + 1] exclusive scan output
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

// Step 2: Encode int8 delta stream (-128 sentinel on escape) + packed uint16_t raw BF16 escapes.
int sm89_encode_bitexact_sentinel_pages(
    const void* k_bf16,               // [num_pages * 16, num_kv_heads, 128] __nv_bfloat16
    const void* v_bf16,               // [num_pages * 16, num_kv_heads, 128] __nv_bfloat16
    const float* q_smooth,            // optional [128] float (nullptr => 1.0f)
    const uint32_t* fp4_phys_pages,   // [num_pages]
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const int32_t* ph_esc_offsets,    // [num_pages * num_kv_heads + 1]
    int8_t* stream_i8_out,            // [num_pages, num_kv_heads, 4096] int8_t
    uint16_t* escape_u16_out,         // [total_escapes] uint16_t
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

// Step 3: Reconstruct 100.00% bitwise-identical IEEE BF16 K and V from GPU FP4 base + streamed residual.
int sm89_reconstruct_bitexact_sentinel_pages(
    const uint32_t* fp4_phys_pages,   // [num_pages]
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const int8_t* stream_i8_in,       // [num_pages, num_kv_heads, 4096] int8_t
    const uint16_t* escape_u16_in,    // [total_escapes] uint16_t
    const int32_t* ph_esc_offsets,    // [num_pages * num_kv_heads + 1]
    const float* q_smooth,            // optional [128] float (nullptr => 1.0f)
    void* k_bf16_out,                 // [num_pages * 16, num_kv_heads, 128] __nv_bfloat16
    void* v_bf16_out,                 // [num_pages * 16, num_kv_heads, 128] __nv_bfloat16
    int num_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

// Phase 4: Paged Decode Attention with optional natural-log LSE output (`lse_out` [batch_size, num_q_heads])
// and `kVptFocalSkipBit` masking for CUDAGraph-capturable Two-Term LSE focal residual decoding.
int sm89_paged_decode_attention_lse_bf16(
    const void* q_bf16,               // [batch_size, num_q_heads, 128] __nv_bfloat16
    const float* q_smooth,            // optional [128] float
    const uint32_t* block_table_vpt,  // [batch_size, max_pages_per_seq] VPT tagged page IDs
    const int32_t* seq_lens,          // [batch_size]
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    float* workspace_partial_o,       // [batch_size, num_q_heads, max_splits, 128] float
    float* workspace_partial_ml,      // [batch_size, num_q_heads, max_splits, 2]   float
    void* out_bf16,                   // [batch_size, num_q_heads, 128] __nv_bfloat16
    float* lse_out,                   // optional [batch_size, num_q_heads] float natural-log LSE (or nullptr)
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int max_pages_per_seq,
    int num_splits,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

// Phase 4: Ada SM89 Tile-Q Full-N8 Full-K32 4-Warp cp.async FP4->PRMT->FP8-TC Paged Chunked-Prefill Kernel:
// Packs 64 (query_token, gqa_head) columns per CTA (32 query tokens x 2 GQA heads = 8 full N=8 MMA tiles on Qwen3/Qwen3-VL,
// with arbitrary gqa_ratio in [1..64] and arbitrary tail Q), streaming each compressed 16-token KV page ONCE per 16-32 query tokens.
// Supports exact causal continuation masking, kVptFocalSkipBit, optional Two-Term LSE `lse_out`, and zero-extra-pass `page_max_score_out`.
int sm89_paged_chunk_prefill_fp4_bf16(
    const void* q_bf16,               // [batch_size, q_len, num_q_heads, 128] __nv_bfloat16
    const float* q_smooth,            // optional [128] float
    const uint32_t* block_table_vpt,  // [batch_size, max_pages_per_seq] VPT entries
    const int32_t* seq_lens,          // [batch_size] total KV length (including q_len when causal==1)
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    float* workspace_partial_o,       // optional [batch_size * q_len, num_q_heads, num_splits, 128] (used when num_splits > 1)
    float* workspace_partial_ml,      // optional [batch_size * q_len, num_q_heads, num_splits, 2]   (used when num_splits > 1)
    void* out_bf16,                   // [batch_size, q_len, num_q_heads, 128] __nv_bfloat16
    float* lse_out,                   // optional [batch_size, q_len, num_q_heads] float natural-log LSE (or nullptr)
    float* page_max_score_out,        // optional [batch_size, max_pages_per_seq] float pre-initialized to -INFINITY (or nullptr)
    int batch_size,
    int q_len,
    int num_q_heads,
    int num_kv_heads,
    int max_pages_per_seq,
    int num_splits,
    int causal,                       // 1 => causal continuation [seq_len - q_len .. seq_len - 1]; 0 => unmasked prefix [0 .. seq_len - 1]
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

// Phase 4: vLLM V1 Ragged Strided 2,320B Block-Local AoSoA Tile-Q Paged Chunked-Prefill Kernel:
// Accelerates vLLM V1 continuation prefill chunks (num_computed_tokens > 0, Q >= 4, e.g. 512-tok streaming video frames)
// with 16x-32x GDDR6 KV read reduction while honoring strided Q/Out views and Epoch-Cookie FP8 Sink/Recent-48 rings.
int sm89_vllm_paged_chunk_prefill_aosoa_bf16(
    const void* q_bf16,
    int64_t q_tok_stride,
    const float* q_smooth,
    const int32_t* block_table,
    int block_table_stride,
    const int32_t* seq_lens,
    const int32_t* query_start_loc,   // [num_reqs + 1]
    const void* kv_cache_aosoa,       // [num_blocks, num_kv_heads * 2320] uint8_t
    const void* k_fp8_data,
    const float* k_fp8_scale,
    const void* v_fp8_data,
    const float* v_fp8_scale,
    const int32_t* fp8_ring_owner,    // [num_fp8_rings * 4 * num_kv_heads] or nullptr
    const uint32_t* fp8_ring_cookie,  // [num_fp8_rings * 4 * num_kv_heads] or nullptr
    float* workspace_partial_o,       // optional [num_query_tokens, num_q_heads, num_splits, 128]
    float* workspace_partial_ml,      // optional [num_query_tokens, num_q_heads, num_splits, 2]
    void* out_bf16,
    int64_t out_tok_stride,
    int num_query_tokens,
    int num_reqs,
    int max_query_len,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    int num_fp8_rings,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

// Phase 4 (GO-FULL): Single-launch coalesced UVA pinned-host -> GPU BF16 focal residual gather & reconstruction.
// Eliminates 14,336-call cudaMemcpyAsync driver storms by streaming only the Top-K focal pages directly from
// UVA-mapped host-pinned `voronoi_8bpe` (or device) slabs and fusing FP4 base read + inverse H_32 + smoother in 1 launch/layer.
int sm89_reconstruct_voronoi_focal_pages(
    const uint32_t* focal_fp4_phys_pages,  // [num_focal_pages] GPU physical FP4 page IDs
    const int32_t* focal_residual_slots,   // [num_focal_pages] page index in residual_u8_pool
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const uint8_t* residual_u8_pool,       // [max_body_pages, num_kv_heads, 4096] UVA host-pinned or GPU uint8_t
    const float* q_smooth,                 // optional [128] float
    void* k_bf16_out,                      // [num_focal_pages * 16, num_kv_heads, 128] __nv_bfloat16
    void* v_bf16_out,                      // [num_focal_pages * 16, num_kv_heads, 128] __nv_bfloat16
    int num_focal_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

int sm89_reconstruct_bitexact_focal_pages(
    const uint32_t* focal_fp4_phys_pages,  // [num_focal_pages] GPU physical FP4 page IDs
    const int32_t* focal_residual_slots,   // [num_focal_pages] page index in stream_i8_pool
    const void* k_fp4_data,
    const void* k_fp4_mscale,
    const float* k_fp4_pscale,
    const void* v_fp4_data,
    const void* v_fp4_mscale,
    const float* v_fp4_pscale,
    const int8_t* stream_i8_pool,          // [max_body_pages, num_kv_heads, 4096] UVA host-pinned or GPU int8_t
    const uint16_t* escape_u16_pool,       // [total_escapes] UVA host-pinned or GPU uint16_t
    const int32_t* ph_esc_offsets_pool,    // [max_body_pages * num_kv_heads + 1] UVA host-pinned or GPU int32_t
    const float* q_smooth,                 // optional [128] float
    void* k_bf16_out,                      // [num_focal_pages * 16, num_kv_heads, 128] __nv_bfloat16
    void* v_bf16_out,                      // [num_focal_pages * 16, num_kv_heads, 128] __nv_bfloat16
    int num_focal_pages,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream);

}  // extern "C"
