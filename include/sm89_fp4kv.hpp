#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sm89_fp4kv {

// Virtual Page Table (VPT) tag bit (Allotrope-style separate format slab pools):
// Bit 30 = 0 -> TIER_FP4_E2M1 physical page index in FP4 slab pool
// Bit 30 = 1 -> TIER_FP8_E4M3 physical page index in FP8 slab pool
constexpr uint32_t kVptTierFp8Bit = (1u << 30);
constexpr uint32_t kVptPhysMask   = (1u << 30) - 1u;

constexpr int kPageSize     = 16;   // 16 tokens per KV page (matches m16n8k32 M=16)
constexpr int kHeadDim      = 128;  // 8 micro-groups of 16 channels
constexpr int kMicroGroup   = 16;
constexpr int kNumGroups    = kHeadDim / kMicroGroup;  // 8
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
// token_vpt_slots[num_tokens]: for each input token t, packs
//   bits [3:0]   = slot_in_page (0..15)
//   bits [31:4]  = vpt_entry ((tier_fp8 << 30) | phys_page_id) -> Wait: use two arrays
//                  token_vpt_entries[num_tokens] (uint32_t) and token_page_offsets[num_tokens] (int32_t)
//                  for clean 30-bit physical page addressing!
// If full_pages_mode == 1, num_tokens must be a multiple of 16 and consecutive 16 tokens
// map to one full page, computing optimal 16-token page super-scale across all 16 tokens.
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

// Ada SM89 FP8 Tensor-Core Paged Decode Attention (Split-K Flash-Decoding):
// Consumes mixed-precision Virtual Page Table (block_table[batch, max_pages_per_seq] of VPT entries),
// unpacking FP4 E2M1 nibbles via single-cycle PRMT (__byte_perm) directly into E4M3 registers for
// mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 alongside FP8 protected Sink/Recent pages.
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

// Prefill-to-Decode (PD) Disaggregation Wire Pack / Unpack Kernels:
// Packs a list of VPT pages into a contiguous byte stream using per-page byte offsets,
// and unpacks on the Decode worker into newly allocated disjoint physical VPT pages.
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

}  // extern "C"
