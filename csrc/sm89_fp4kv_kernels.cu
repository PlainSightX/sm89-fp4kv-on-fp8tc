#include "sm89_fp4kv.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace sm89_fp4kv {

// -----------------------------------------------------------------------------
// Device Primitives: E2M1 <-> E4M3 & Warp-Shuffle Walsh-Hadamard H_32
// -----------------------------------------------------------------------------

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    __nv_fp8_e4m3 v;
    *reinterpret_cast<uint8_t*>(&v) = raw;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint32_t pack4_e4m3(float v0, float v1, float v2, float v3) {
    const uint32_t b0 = f32_to_fp8_e4m3(v0);
    const uint32_t b1 = f32_to_fp8_e4m3(v1);
    const uint32_t b2 = f32_to_fp8_e4m3(v2);
    const uint32_t b3 = f32_to_fp8_e4m3(v3);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Branchless round-to-nearest-even float -> 4-bit E2M1 nibble:
// Magnitudes: {0: 0.0, 1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0, 5: 3.0, 6: 4.0, 7: 6.0}
__device__ __forceinline__ uint8_t quantize_e2m1_rne(float x) {
    const uint8_t sign = signbit(x) ? 0x8u : 0x0u;
    const float ax = fabsf(x);
    uint8_t mag = 0u;
    mag += (ax >  0.25f);
    mag += (ax >= 0.75f);
    mag += (ax >  1.25f);
    mag += (ax >= 1.75f);
    mag += (ax >  2.50f);
    mag += (ax >= 3.50f);
    mag += (ax >  5.00f);
    return (mag == 0u) ? 0u : static_cast<uint8_t>(sign | mag);
}

// Single-cycle PRMT (__byte_perm) register unpack of 4 packed E2M1 nibbles -> 4 E4M3 FP8 bytes
// inside one 32-bit register for direct consumption by SM89 mma.sync.m16n8k32.e4m3.
__device__ __forceinline__ uint32_t unpack_e2m1x4_to_e4m3x4(uint16_t packed4) {
    const uint32_t p = static_cast<uint32_t>(packed4);
    const uint32_t mag4 = __byte_perm(0x3C383000u, 0x4C484440u, p & 0x7777u);
    const uint32_t s = p & 0x8888u;
    const uint32_t sign4 = ((s & 0x0008u) << 4) |
                           ((s & 0x0080u) << 8) |
                           ((s & 0x0800u) << 12) |
                           ((s & 0x8000u) << 16);
    return mag4 | sign4;
}

// Normalized orthogonal 32-point Fast Walsh-Hadamard Transform (H_32^T = H_32, H_32^2 = I_32)
// executed purely in registers across 32 warp lanes in 5 butterfly __shfl_xor_sync stages.
__device__ __forceinline__ float hadamard32_lane(float x, int lane) {
    #pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float partner = __shfl_xor_sync(0xffffffffu, x, mask);
        x = (lane & mask) ? (partner - x) : (x + partner);
    }
    return x * 0.17677669529663687f;  // 1.0f / sqrt(32.0f)
}

// Ada SM89 native FP8 Tensor Core PTX instruction: D(16x8, f32) = A(16x32, e4m3) * B(32x8, e4m3) + C
__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f)
    );
#else
    // Portable fallback if compiled below SM89
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
    d0 = d1 = d2 = d3 = 0.0f;
#endif
}

__device__ __forceinline__ void atomic_set_nibble(uint8_t* byte_ptr, int is_high_nibble, uint8_t nib) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(byte_ptr);
    uint32_t* word_ptr = reinterpret_cast<uint32_t*>(addr & ~uintptr_t(3));
    const uint32_t shift = static_cast<uint32_t>(((addr & 3u) * 8u) + (is_high_nibble ? 4u : 0u));
    const uint32_t clear_mask = ~(0xFu << shift);
    const uint32_t val_bits = (static_cast<uint32_t>(nib & 0xFu) << shift);
    uint32_t old_w = *word_ptr;
    uint32_t assumed;
    do {
        assumed = old_w;
        const uint32_t next_w = (assumed & clear_mask) | val_bits;
        old_w = atomicCAS(word_ptr, assumed, next_w);
    } while (assumed != old_w);
}

// -----------------------------------------------------------------------------
// Kernel 1a: Full-Page Prefill KV Writer (16 contiguous tokens -> 1 VPT page)
// Grid: (num_full_pages, num_kv_heads), Block: 32 threads (1 warp)
// -----------------------------------------------------------------------------
__global__ void write_kv_full_pages_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ k_smooth_inv,
    const uint32_t* __restrict__ token_vpt,
    uint8_t* __restrict__ k_fp4_data,
    uint8_t* __restrict__ k_fp4_mscale,
    float* __restrict__ k_fp4_pscale,
    uint8_t* __restrict__ v_fp4_data,
    uint8_t* __restrict__ v_fp4_mscale,
    float* __restrict__ v_fp4_pscale,
    uint8_t* __restrict__ k_fp8_data,
    float* __restrict__ k_fp8_scale,
    uint8_t* __restrict__ v_fp8_data,
    float* __restrict__ v_fp8_scale,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int pg_batch_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int lane = threadIdx.x;

    const int base_tok = pg_batch_idx * kPageSize;
    const uint32_t vpt = token_vpt[base_tok];
    const bool is_fp8 = (vpt & kVptTierFp8Bit) != 0u;
    const uint32_t phys_pg = (vpt & kVptPhysMask);

    __shared__ float s_k[kPageSize][kHeadDim];
    __shared__ float s_v[kPageSize][kHeadDim];

    float k_page_max = 0.0f;
    float v_page_max = 0.0f;

    for (int t = 0; t < kPageSize; ++t) {
        const size_t base_off = (static_cast<size_t>(base_tok + t) * num_kv_heads + kv_head) * kHeadDim;
        float kv[4], vv[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            kv[b] = __bfloat162float(k_bf16[base_off + b * 32 + lane]);
            if (k_smooth_inv != nullptr) kv[b] *= k_smooth_inv[b * 32 + lane];
            vv[b] = __bfloat162float(v_bf16[base_off + b * 32 + lane]);
            if (apply_hadamard_k) kv[b] = hadamard32_lane(kv[b], lane);
            if (apply_hadamard_v) vv[b] = hadamard32_lane(vv[b], lane);
            s_k[t][b * 32 + lane] = kv[b];
            s_v[t][b * 32 + lane] = vv[b];
            k_page_max = fmaxf(k_page_max, fabsf(kv[b]));
            v_page_max = fmaxf(v_page_max, fabsf(vv[b]));
        }
    }
    __syncwarp();

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        k_page_max = fmaxf(k_page_max, __shfl_xor_sync(0xffffffffu, k_page_max, mask));
        v_page_max = fmaxf(v_page_max, __shfl_xor_sync(0xffffffffu, v_page_max, mask));
    }

    const size_t ph_idx = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    if (is_fp8) {
        uint8_t* kd_out = k_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        float* ks_out   = k_fp8_scale + ph_idx * kPageSize;
        uint8_t* vd_out = v_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        float* vs_out   = v_fp8_scale + ph_idx * kPageSize;

        for (int t = 0; t < kPageSize; ++t) {
            float km = 0.0f, vm = 0.0f;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                km = fmaxf(km, fabsf(s_k[t][b * 32 + lane]));
                vm = fmaxf(vm, fabsf(s_v[t][b * 32 + lane]));
            }
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1) {
                km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, mask));
                vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, mask));
            }
            const float k_sc = (km > 0.0f) ? (km / 448.0f) : 1.0f;
            const float v_sc = (vm > 0.0f) ? (vm / 448.0f) : 1.0f;
            const float inv_k = (km > 0.0f) ? (448.0f / km) : 0.0f;
            const float inv_v = (vm > 0.0f) ? (448.0f / vm) : 0.0f;
            if (lane == 0) {
                ks_out[t] = k_sc;
                vs_out[t] = v_sc;
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int d = b * 32 + lane;
                kd_out[t * kHeadDim + d] = f32_to_fp8_e4m3(s_k[t][d] * inv_k);
                const int g = d >> 4;
                const int c = d & 15;
                // V transposed per group: [8 groups, 16 channels, 16 tokens]
                vd_out[(g * 16 + c) * kPageSize + t] = f32_to_fp8_e4m3(s_v[t][d] * inv_v);
            }
        }
    } else {
        uint8_t* kd_out  = k_fp4_data   + ph_idx * kFp4PackedBytesPerPageHead;
        uint8_t* kms_out = k_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;
        uint8_t* vd_out  = v_fp4_data   + ph_idx * kFp4PackedBytesPerPageHead;
        uint8_t* vms_out = v_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;

        const float k_ps = (k_page_max > 0.0f) ? (k_page_max / (6.0f * 448.0f)) : 1.0f;
        const float v_ps = (v_page_max > 0.0f) ? (v_page_max / (6.0f * 448.0f)) : 1.0f;
        if (lane == 0) {
            k_fp4_pscale[ph_idx] = k_ps;
            v_fp4_pscale[ph_idx] = v_ps;
        }

        __shared__ uint8_t s_vnib[kPageSize][kHeadDim];

        // 32 lanes process 2 groups of 16 channels per step -> 4 steps for 8 groups
        for (int t = 0; t < kPageSize; ++t) {
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int sub_g = pair * 2 + (lane >> 4);  // 0..7
                const int ch_in_g = lane & 15;             // 0..15
                const int d = sub_g * 16 + ch_in_g;

                const float kval = s_k[t][d];
                const float vval = s_v[t][d];

                float kg_max = fabsf(kval);
                float vg_max = fabsf(vval);
                #pragma unroll
                for (int mask = 8; mask >= 1; mask >>= 1) {
                    kg_max = fmaxf(kg_max, __shfl_xor_sync(0xffffffffu, kg_max, mask));
                    vg_max = fmaxf(vg_max, __shfl_xor_sync(0xffffffffu, vg_max, mask));
                }

                const uint8_t kms_b = f32_to_fp8_e4m3((kg_max / 6.0f) / k_ps);
                const uint8_t vms_b = f32_to_fp8_e4m3((vg_max / 6.0f) / v_ps);
                if (ch_in_g == 0) {
                    kms_out[t * kNumGroups + sub_g] = kms_b;
                    // V micro-scales indexed [8 groups, 16 tokens] for coalesced PV preload
                    vms_out[sub_g * kPageSize + t]  = vms_b;
                }

                const float k_eff = k_ps * fp8_e4m3_to_f32(kms_b);
                const float v_eff = v_ps * fp8_e4m3_to_f32(vms_b);
                const uint8_t knib = (k_eff > 0.0f) ? quantize_e2m1_rne(kval / k_eff) : 0u;
                const uint8_t vnib = (v_eff > 0.0f) ? quantize_e2m1_rne(vval / v_eff) : 0u;

                s_vnib[t][d] = vnib;

                // Pack adjacent channel nibbles (2*i, 2*i+1) into K byte
                const uint8_t partner_knib = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, knib, 1));
                if ((ch_in_g & 1) == 0) {
                    kd_out[t * 64 + (d >> 1)] = static_cast<uint8_t>((knib & 0xFu) | ((partner_knib & 0xFu) << 4));
                }
            }
        }
        __syncwarp();

        // Pack V transposed: [8 groups, 16 channels, 8 packed_token_bytes]
        for (int idx = lane; idx < kFp4PackedBytesPerPageHead; idx += 32) {
            const int d_idx = idx >> 3;     // 0..127 (= g*16 + c)
            const int tb    = idx & 7;      // token pair 0..7 (tokens 2*tb, 2*tb+1)
            const uint8_t lo = s_vnib[2 * tb][d_idx] & 0xFu;
            const uint8_t hi = s_vnib[2 * tb + 1][d_idx] & 0xFu;
            vd_out[idx] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 1b: Token-Granular KV Writer (Arbitrary partial pages & single-token decode append)
// Grid: (num_tokens, num_kv_heads), Block: 32 threads (1 warp)
// -----------------------------------------------------------------------------
__global__ void write_kv_tokens_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ k_smooth_inv,
    const uint32_t* __restrict__ token_vpt,
    const int32_t* __restrict__ token_slot_in_pg,
    uint8_t* __restrict__ k_fp4_data,
    uint8_t* __restrict__ k_fp4_mscale,
    float* __restrict__ k_fp4_pscale,
    uint8_t* __restrict__ v_fp4_data,
    uint8_t* __restrict__ v_fp4_mscale,
    float* __restrict__ v_fp4_pscale,
    uint8_t* __restrict__ k_fp8_data,
    float* __restrict__ k_fp8_scale,
    uint8_t* __restrict__ v_fp8_data,
    float* __restrict__ v_fp8_scale,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v) {
    const int tok_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int lane = threadIdx.x;

    const uint32_t vpt = token_vpt[tok_idx];
    const bool is_fp8 = (vpt & kVptTierFp8Bit) != 0u;
    const uint32_t phys_pg = (vpt & kVptPhysMask);
    const int slot = token_slot_in_pg[tok_idx];

    const size_t base_off = (static_cast<size_t>(tok_idx) * num_kv_heads + kv_head) * kHeadDim;
    __shared__ float s_k[kHeadDim];
    __shared__ float s_v[kHeadDim];

    float km = 0.0f, vm = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float kv = __bfloat162float(k_bf16[base_off + b * 32 + lane]);
        if (k_smooth_inv != nullptr) kv *= k_smooth_inv[b * 32 + lane];
        float vv = __bfloat162float(v_bf16[base_off + b * 32 + lane]);
        if (apply_hadamard_k) kv = hadamard32_lane(kv, lane);
        if (apply_hadamard_v) vv = hadamard32_lane(vv, lane);
        s_k[b * 32 + lane] = kv;
        s_v[b * 32 + lane] = vv;
        km = fmaxf(km, fabsf(kv));
        vm = fmaxf(vm, fabsf(vv));
    }
    __syncwarp();

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, mask));
        vm = fmaxf(vm, __shfl_xor_sync(0xffffffffu, vm, mask));
    }

    const size_t ph_idx = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    if (is_fp8) {
        uint8_t* kd_out = k_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        float* ks_out   = k_fp8_scale + ph_idx * kPageSize;
        uint8_t* vd_out = v_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        float* vs_out   = v_fp8_scale + ph_idx * kPageSize;

        const float k_sc = (km > 0.0f) ? (km / 448.0f) : 1.0f;
        const float v_sc = (vm > 0.0f) ? (vm / 448.0f) : 1.0f;
        const float inv_k = (km > 0.0f) ? (448.0f / km) : 0.0f;
        const float inv_v = (vm > 0.0f) ? (448.0f / vm) : 0.0f;
        if (lane == 0) {
            ks_out[slot] = k_sc;
            vs_out[slot] = v_sc;
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            kd_out[slot * kHeadDim + d] = f32_to_fp8_e4m3(s_k[d] * inv_k);
            const int g = d >> 4;
            const int c = d & 15;
            vd_out[(g * 16 + c) * kPageSize + slot] = f32_to_fp8_e4m3(s_v[d] * inv_v);
        }
    } else {
        uint8_t* kd_out  = k_fp4_data   + ph_idx * kFp4PackedBytesPerPageHead;
        uint8_t* kms_out = k_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;
        uint8_t* vd_out  = v_fp4_data   + ph_idx * kFp4PackedBytesPerPageHead;
        uint8_t* vms_out = v_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;

        // If initializing slot 0 of a fresh FP4 page, set pscale with 7x headroom (64 vs 448)
        // for subsequent tokens 1..15 appended to this page.
        float k_ps, v_ps;
        if (slot == 0) {
            k_ps = (km > 0.0f) ? fmaxf(km / (6.0f * 64.0f), 1e-6f) : 1.0f;
            v_ps = (vm > 0.0f) ? fmaxf(vm / (6.0f * 64.0f), 1e-6f) : 1.0f;
            if (lane == 0) {
                k_fp4_pscale[ph_idx] = k_ps;
                v_fp4_pscale[ph_idx] = v_ps;
            }
        } else {
            k_ps = k_fp4_pscale[ph_idx];
            v_ps = v_fp4_pscale[ph_idx];
            if (k_ps <= 0.0f) k_ps = 1.0f;
            if (v_ps <= 0.0f) v_ps = 1.0f;
        }

        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int sub_g = pair * 2 + (lane >> 4);
            const int ch_in_g = lane & 15;
            const int d = sub_g * 16 + ch_in_g;

            const float kval = s_k[d];
            const float vval = s_v[d];
            float kg_max = fabsf(kval);
            float vg_max = fabsf(vval);
            #pragma unroll
            for (int mask = 8; mask >= 1; mask >>= 1) {
                kg_max = fmaxf(kg_max, __shfl_xor_sync(0xffffffffu, kg_max, mask));
                vg_max = fmaxf(vg_max, __shfl_xor_sync(0xffffffffu, vg_max, mask));
            }

            const uint8_t kms_b = f32_to_fp8_e4m3((kg_max / 6.0f) / k_ps);
            const uint8_t vms_b = f32_to_fp8_e4m3((vg_max / 6.0f) / v_ps);
            if (ch_in_g == 0) {
                kms_out[slot * kNumGroups + sub_g] = kms_b;
                vms_out[sub_g * kPageSize + slot]  = vms_b;
            }

            const float k_eff = k_ps * fp8_e4m3_to_f32(kms_b);
            const float v_eff = v_ps * fp8_e4m3_to_f32(vms_b);
            const uint8_t knib = (k_eff > 0.0f) ? quantize_e2m1_rne(kval / k_eff) : 0u;
            const uint8_t vnib = (v_eff > 0.0f) ? quantize_e2m1_rne(vval / v_eff) : 0u;

            const uint8_t partner_knib = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, knib, 1));
            if ((ch_in_g & 1) == 0) {
                kd_out[slot * 64 + (d >> 1)] = static_cast<uint8_t>((knib & 0xFu) | ((partner_knib & 0xFu) << 4));
            }

            // Race-free atomic nibble update into transposed V [8, 16, 8]
            atomic_set_nibble(&vd_out[d * 8 + (slot >> 1)], (slot & 1), vnib);
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: Live Streaming Allotrope FP8 -> FP4 Page Demotion Kernel
// Converts exiting Recent-Window FP8 pages into FP4 Body pages in-place on GPU.
// Grid: (num_demote_pages, num_kv_heads), Block: 32 threads
// -----------------------------------------------------------------------------
__global__ void demote_fp8_pages_to_fp4_kernel(
    const uint32_t* __restrict__ src_fp8_phys_pages,
    const uint32_t* __restrict__ dst_fp4_phys_pages,
    const uint8_t* __restrict__ k_fp8_data,
    const float* __restrict__ k_fp8_scale,
    const uint8_t* __restrict__ v_fp8_data,
    const float* __restrict__ v_fp8_scale,
    uint8_t* __restrict__ k_fp4_data,
    uint8_t* __restrict__ k_fp4_mscale,
    float* __restrict__ k_fp4_pscale,
    uint8_t* __restrict__ v_fp4_data,
    uint8_t* __restrict__ v_fp4_mscale,
    float* __restrict__ v_fp4_pscale,
    int num_kv_heads) {
    const int idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int lane = threadIdx.x;

    const size_t src_ph = static_cast<size_t>(src_fp8_phys_pages[idx]) * num_kv_heads + kv_head;
    const size_t dst_ph = static_cast<size_t>(dst_fp4_phys_pages[idx]) * num_kv_heads + kv_head;

    const uint8_t* kd_in = k_fp8_data + src_ph * kFp8DataBytesPerPageHead;
    const float*   ks_in = k_fp8_scale + src_ph * kPageSize;
    const uint8_t* vd_in = v_fp8_data + src_ph * kFp8DataBytesPerPageHead;
    const float*   vs_in = v_fp8_scale + src_ph * kPageSize;

    __shared__ float s_k[kPageSize][kHeadDim];
    __shared__ float s_v[kPageSize][kHeadDim];

    float k_page_max = 0.0f;
    float v_page_max = 0.0f;

    for (int t = 0; t < kPageSize; ++t) {
        const float ksc = ks_in[t];
        const float vsc = vs_in[t];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int d = b * 32 + lane;
            const int g = d >> 4;
            const int c = d & 15;
            const float kv = fp8_e4m3_to_f32(kd_in[t * kHeadDim + d]) * ksc;
            const float vv = fp8_e4m3_to_f32(vd_in[(g * 16 + c) * kPageSize + t]) * vsc;
            s_k[t][d] = kv;
            s_v[t][d] = vv;
            k_page_max = fmaxf(k_page_max, fabsf(kv));
            v_page_max = fmaxf(v_page_max, fabsf(vv));
        }
    }
    __syncwarp();

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        k_page_max = fmaxf(k_page_max, __shfl_xor_sync(0xffffffffu, k_page_max, mask));
        v_page_max = fmaxf(v_page_max, __shfl_xor_sync(0xffffffffu, v_page_max, mask));
    }

    uint8_t* kd_out  = k_fp4_data   + dst_ph * kFp4PackedBytesPerPageHead;
    uint8_t* kms_out = k_fp4_mscale + dst_ph * kFp4MScaleBytesPerPageHead;
    uint8_t* vd_out  = v_fp4_data   + dst_ph * kFp4PackedBytesPerPageHead;
    uint8_t* vms_out = v_fp4_mscale + dst_ph * kFp4MScaleBytesPerPageHead;

    const float k_ps = (k_page_max > 0.0f) ? (k_page_max / (6.0f * 448.0f)) : 1.0f;
    const float v_ps = (v_page_max > 0.0f) ? (v_page_max / (6.0f * 448.0f)) : 1.0f;
    if (lane == 0) {
        k_fp4_pscale[dst_ph] = k_ps;
        v_fp4_pscale[dst_ph] = v_ps;
    }

    __shared__ uint8_t s_vnib[kPageSize][kHeadDim];
    for (int t = 0; t < kPageSize; ++t) {
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int sub_g = pair * 2 + (lane >> 4);
            const int ch_in_g = lane & 15;
            const int d = sub_g * 16 + ch_in_g;

            const float kval = s_k[t][d];
            const float vval = s_v[t][d];
            float kg_max = fabsf(kval);
            float vg_max = fabsf(vval);
            #pragma unroll
            for (int mask = 8; mask >= 1; mask >>= 1) {
                kg_max = fmaxf(kg_max, __shfl_xor_sync(0xffffffffu, kg_max, mask));
                vg_max = fmaxf(vg_max, __shfl_xor_sync(0xffffffffu, vg_max, mask));
            }
            const uint8_t kms_b = f32_to_fp8_e4m3((kg_max / 6.0f) / k_ps);
            const uint8_t vms_b = f32_to_fp8_e4m3((vg_max / 6.0f) / v_ps);
            if (ch_in_g == 0) {
                kms_out[t * kNumGroups + sub_g] = kms_b;
                vms_out[sub_g * kPageSize + t]  = vms_b;
            }
            const float k_eff = k_ps * fp8_e4m3_to_f32(kms_b);
            const float v_eff = v_ps * fp8_e4m3_to_f32(vms_b);
            const uint8_t knib = (k_eff > 0.0f) ? quantize_e2m1_rne(kval / k_eff) : 0u;
            const uint8_t vnib = (v_eff > 0.0f) ? quantize_e2m1_rne(vval / v_eff) : 0u;
            s_vnib[t][d] = vnib;

            const uint8_t partner_knib = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, knib, 1));
            if ((ch_in_g & 1) == 0) {
                kd_out[t * 64 + (d >> 1)] = static_cast<uint8_t>((knib & 0xFu) | ((partner_knib & 0xFu) << 4));
            }
        }
    }
    __syncwarp();

    for (int i = lane; i < kFp4PackedBytesPerPageHead; i += 32) {
        const int d_idx = i >> 3;
        const int tb    = i & 7;
        vd_out[i] = static_cast<uint8_t>((s_vnib[2 * tb][d_idx] & 0xFu) | ((s_vnib[2 * tb + 1][d_idx] & 0xFu) << 4));
    }
}

// -----------------------------------------------------------------------------
// Kernel 3: Ada SM89 FP8 Tensor-Core Paged Decode Attention (Split-K Stage 1)
// Grid: (num_splits, num_kv_heads, batch_size), Block: 32 threads (1 warp)
// -----------------------------------------------------------------------------
__global__ void paged_decode_splitk_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const float* __restrict__ q_smooth,
    const uint32_t* __restrict__ block_table_vpt,
    const int32_t* __restrict__ seq_lens,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    const uint8_t* __restrict__ k_fp8_data,
    const float* __restrict__ k_fp8_scale,
    const uint8_t* __restrict__ v_fp8_data,
    const float* __restrict__ v_fp8_scale,
    float* __restrict__ partial_o,   // [batch_size, num_q_heads, num_splits, 128]
    float* __restrict__ partial_ml,  // [batch_size, num_q_heads, num_splits, 2]
    int num_q_heads,
    int num_kv_heads,
    int max_pages_per_seq,
    int num_splits,
    float softmax_scale,
    int apply_hadamard_k) {
    const int split_idx = blockIdx.x;
    const int kv_head   = blockIdx.y;
    const int batch_idx = blockIdx.z;
    const int lane      = threadIdx.x;
    const int gid       = lane >> 2;  // 0..7
    const int tid       = lane & 3;   // 0..3

    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int seq_len   = seq_lens[batch_idx];
    const int total_pages = (seq_len + kPageSize - 1) / kPageSize;

    const int pages_per_split = (total_pages + num_splits - 1) / num_splits;
    const int pg_start = split_idx * pages_per_split;
    const int pg_end   = (pg_start + pages_per_split < total_pages) ? (pg_start + pages_per_split) : total_pages;

    if (pg_start >= pg_end) {
        for (int ql = lane; ql < gqa_ratio; ql += 32) {
            const int qh = kv_head * gqa_ratio + ql;
            const size_t ml_off = ((static_cast<size_t>(batch_idx) * num_q_heads + qh) * num_splits + split_idx) * 2;
            partial_ml[ml_off + 0] = -INFINITY;
            partial_ml[ml_off + 1] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) uint8_t s_Q_fp8[kMaxGqaRatio][kHeadDim];
    __shared__ float s_Q_scale[kMaxGqaRatio][kNumGroups];
    __shared__ float s_P[kMaxGqaRatio][kPageSize];
    __shared__ float s_V_scale[kNumGroups][kPageSize];
    __shared__ float s_p_scale[kMaxGqaRatio];

    // Rotate Q by H_32 (if enabled), fold softmax_scale, and quantize Q per 16-channel group to E4M3
    for (int ql = 0; ql < kMaxGqaRatio; ++ql) {
        if (ql < gqa_ratio) {
            const int qh = kv_head * gqa_ratio + ql;
            const size_t q_off = (static_cast<size_t>(batch_idx) * num_q_heads + qh) * kHeadDim;
            float qv[4];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                qv[b] = __bfloat162float(q_bf16[q_off + b * 32 + lane]);
                if (q_smooth != nullptr) qv[b] *= q_smooth[b * 32 + lane];
                if (apply_hadamard_k) qv[b] = hadamard32_lane(qv[b], lane);
                qv[b] *= softmax_scale;
            }
            // Quantize each of the two 16-element groups inside each 32-element block b
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int g = b * 2 + (lane >> 4);
                const int ch = lane & 15;
                float gmax = fabsf(qv[b]);
                #pragma unroll
                for (int mask = 8; mask >= 1; mask >>= 1) {
                    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, mask));
                }
                const float qsc = (gmax > 0.0f) ? (gmax / 448.0f) : 1.0f;
                const float inv_qsc = (gmax > 0.0f) ? (448.0f / gmax) : 0.0f;
                if (ch == 0) {
                    s_Q_scale[ql][g] = qsc;
                }
                s_Q_fp8[ql][b * 32 + lane] = f32_to_fp8_e4m3(qv[b] * inv_qsc);
            }
        } else {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                s_Q_fp8[ql][b * 32 + lane] = 0u;
            }
            if (lane < kNumGroups) {
                s_Q_scale[ql][lane] = 0.0f;
            }
        }
    }
    __syncwarp();

    float m_run0 = -INFINITY;
    float m_run1 = -INFINITY;
    float l_run0 = 0.0f;
    float l_run1 = 0.0f;
    float acc_o[kNumGroups][4];
    #pragma unroll
    for (int g = 0; g < kNumGroups; ++g) {
        acc_o[g][0] = 0.0f;
        acc_o[g][1] = 0.0f;
        acc_o[g][2] = 0.0f;
        acc_o[g][3] = 0.0f;
    }

    const int q0 = tid * 2 + 0;
    const int q1 = tid * 2 + 1;

    for (int logical_pg = pg_start; logical_pg < pg_end; ++logical_pg) {
        const uint32_t vpt = block_table_vpt[static_cast<size_t>(batch_idx) * max_pages_per_seq + logical_pg];
        const bool is_fp8 = (vpt & kVptTierFp8Bit) != 0u;
        const uint32_t phys_pg = (vpt & kVptPhysMask);
        const size_t ph_idx = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

        const int page_tok_base = logical_pg * kPageSize;
        const int rem = seq_len - page_tok_base;
        const int valid_toks = (rem < kPageSize) ? ((rem > 0) ? rem : 0) : kPageSize;

        // 1. Q * K^T on SM89 FP8 Tensor Cores
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

        if (!is_fp8) {
            const float k_ps = k_fp4_pscale[ph_idx];
            const uint8_t* k_base   = k_fp4_data   + ph_idx * kFp4PackedBytesPerPageHead;
            const uint8_t* kms_base = k_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;

            #pragma unroll
            for (int g = 0; g < kNumGroups; ++g) {
                const uint16_t kp0 = (gid < valid_toks)
                    ? *reinterpret_cast<const uint16_t*>(k_base + gid * 64 + g * 8 + tid * 2)
                    : 0u;
                const uint16_t kp1 = (gid + 8 < valid_toks)
                    ? *reinterpret_cast<const uint16_t*>(k_base + (gid + 8) * 64 + g * 8 + tid * 2)
                    : 0u;
                const uint32_t a0 = unpack_e2m1x4_to_e4m3x4(kp0);
                const uint32_t a1 = unpack_e2m1x4_to_e4m3x4(kp1);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Q_fp8[gid][g * 16 + tid * 4]);

                float d0, d1, d2, d3;
                mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, 0u, 0u, b0, 0u);

                const float sk0 = (gid < valid_toks) ? (k_ps * fp8_e4m3_to_f32(kms_base[gid * 8 + g])) : 0.0f;
                const float sk1 = (gid + 8 < valid_toks) ? (k_ps * fp8_e4m3_to_f32(kms_base[(gid + 8) * 8 + g])) : 0.0f;
                const float sq0 = s_Q_scale[q0][g];
                const float sq1 = s_Q_scale[q1][g];

                s0 += d0 * (sk0 * sq0);
                s1 += d1 * (sk0 * sq1);
                s2 += d2 * (sk1 * sq0);
                s3 += d3 * (sk1 * sq1);
            }
        } else {
            const uint8_t* k8_base = k_fp8_data  + ph_idx * kFp8DataBytesPerPageHead;
            const float*  k8s_base = k_fp8_scale + ph_idx * kPageSize;
            const float sk0 = (gid < valid_toks) ? k8s_base[gid] : 0.0f;
            const float sk1 = (gid + 8 < valid_toks) ? k8s_base[gid + 8] : 0.0f;

            #pragma unroll
            for (int g = 0; g < kNumGroups; ++g) {
                const uint32_t a0 = (gid < valid_toks)
                    ? *reinterpret_cast<const uint32_t*>(k8_base + gid * kHeadDim + g * 16 + tid * 4)
                    : 0u;
                const uint32_t a1 = (gid + 8 < valid_toks)
                    ? *reinterpret_cast<const uint32_t*>(k8_base + (gid + 8) * kHeadDim + g * 16 + tid * 4)
                    : 0u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Q_fp8[gid][g * 16 + tid * 4]);

                float d0, d1, d2, d3;
                mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, 0u, 0u, b0, 0u);

                const float sq0 = s_Q_scale[q0][g];
                const float sq1 = s_Q_scale[q1][g];

                s0 += d0 * (sk0 * sq0);
                s1 += d1 * (sk0 * sq1);
                s2 += d2 * (sk1 * sq0);
                s3 += d3 * (sk1 * sq1);
            }
        }

        // 2. Online Softmax across 16 page tokens (3 warp shuffles xor 4, 8, 16)
        if (gid >= valid_toks) {
            s0 = -INFINITY;
            s1 = -INFINITY;
        }
        if (gid + 8 >= valid_toks) {
            s2 = -INFINITY;
            s3 = -INFINITY;
        }

        float mp0 = fmaxf(s0, s2);
        float mp1 = fmaxf(s1, s3);
        #pragma unroll
        for (int mask = 4; mask <= 16; mask <<= 1) {
            mp0 = fmaxf(mp0, __shfl_xor_sync(0xffffffffu, mp0, mask));
            mp1 = fmaxf(mp1, __shfl_xor_sync(0xffffffffu, mp1, mask));
        }

        const float m_new0 = fmaxf(m_run0, mp0);
        const float m_new1 = fmaxf(m_run1, mp1);
        const float alpha0 = (m_run0 == -INFINITY) ? 0.0f : expf(m_run0 - m_new0);
        const float alpha1 = (m_run1 == -INFINITY) ? 0.0f : expf(m_run1 - m_new1);

        l_run0 *= alpha0;
        l_run1 *= alpha1;
        #pragma unroll
        for (int g = 0; g < kNumGroups; ++g) {
            acc_o[g][0] *= alpha0;
            acc_o[g][2] *= alpha0;
            acc_o[g][1] *= alpha1;
            acc_o[g][3] *= alpha1;
        }

        const float p0 = (gid < valid_toks && m_new0 > -INFINITY) ? expf(s0 - m_new0) : 0.0f;
        const float p2 = (gid + 8 < valid_toks && m_new0 > -INFINITY) ? expf(s2 - m_new0) : 0.0f;
        const float p1 = (gid < valid_toks && m_new1 > -INFINITY) ? expf(s1 - m_new1) : 0.0f;
        const float p3 = (gid + 8 < valid_toks && m_new1 > -INFINITY) ? expf(s3 - m_new1) : 0.0f;

        float l_pg0 = p0 + p2;
        float l_pg1 = p1 + p3;
        #pragma unroll
        for (int mask = 4; mask <= 16; mask <<= 1) {
            l_pg0 += __shfl_xor_sync(0xffffffffu, l_pg0, mask);
            l_pg1 += __shfl_xor_sync(0xffffffffu, l_pg1, mask);
        }
        l_run0 += l_pg0;
        l_run1 += l_pg1;
        m_run0 = m_new0;
        m_run1 = m_new1;

        s_P[q0][gid]     = p0;
        s_P[q0][gid + 8] = p2;
        s_P[q1][gid]     = p1;
        s_P[q1][gid + 8] = p3;

        // Preload V micro-scales for all (group, token)
        if (!is_fp8) {
            const float v_ps = v_fp4_pscale[ph_idx];
            const uint8_t* vms_base = v_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int idx = b * 32 + lane;
                const int g_i = idx >> 4;
                const int t_i = idx & 15;
                s_V_scale[g_i][t_i] = (t_i < valid_toks) ? (v_ps * fp8_e4m3_to_f32(vms_base[idx])) : 0.0f;
            }
        } else {
            const float* v8s_base = v_fp8_scale + ph_idx * kPageSize;
            if (lane < kPageSize) {
                const float vs = (lane < valid_toks) ? v8s_base[lane] : 0.0f;
                #pragma unroll
                for (int g = 0; g < kNumGroups; ++g) {
                    s_V_scale[g][lane] = vs;
                }
            }
        }
        __syncwarp();

        // 3. P * V on SM89 FP8 Tensor Cores (scale-absorbed probabilities * channel-major V)
        uint32_t valid_byte_mask = 0xffffffffu;
        if (valid_toks < kPageSize) {
            valid_byte_mask = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (tid * 4 + i < valid_toks) {
                    valid_byte_mask |= (0xFFu << (i * 8));
                }
            }
        }

        if (!is_fp8) {
            const uint8_t* v_base = v_fp4_data + ph_idx * kFp4PackedBytesPerPageHead;
            #pragma unroll
            for (int g = 0; g < kNumGroups; ++g) {
                const float w0 = s_P[gid][tid * 4 + 0] * s_V_scale[g][tid * 4 + 0];
                const float w1 = s_P[gid][tid * 4 + 1] * s_V_scale[g][tid * 4 + 1];
                const float w2 = s_P[gid][tid * 4 + 2] * s_V_scale[g][tid * 4 + 2];
                const float w3 = s_P[gid][tid * 4 + 3] * s_V_scale[g][tid * 4 + 3];

                float rmax = fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3)));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));

                const float p_sc    = (rmax > 0.0f) ? (rmax / 448.0f) : 1.0f;
                const float inv_psc = (rmax > 0.0f) ? (448.0f / rmax) : 0.0f;
                const uint32_t b0 = pack4_e4m3(w0 * inv_psc, w1 * inv_psc, w2 * inv_psc, w3 * inv_psc);
                if (tid == 0) s_p_scale[gid] = p_sc;

                const uint16_t vp0 = *reinterpret_cast<const uint16_t*>(v_base + (g * 16 + gid) * 8 + tid * 2);
                const uint16_t vp1 = *reinterpret_cast<const uint16_t*>(v_base + (g * 16 + gid + 8) * 8 + tid * 2);
                const uint32_t a0 = unpack_e2m1x4_to_e4m3x4(vp0) & valid_byte_mask;
                const uint32_t a1 = unpack_e2m1x4_to_e4m3x4(vp1) & valid_byte_mask;
                __syncwarp();

                float d0, d1, d2, d3;
                mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, 0u, 0u, b0, 0u);

                const float ps0 = s_p_scale[q0];
                const float ps1 = s_p_scale[q1];
                acc_o[g][0] += d0 * ps0;
                acc_o[g][1] += d1 * ps1;
                acc_o[g][2] += d2 * ps0;
                acc_o[g][3] += d3 * ps1;
                __syncwarp();
            }
        } else {
            const uint8_t* v8_base = v_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
            #pragma unroll
            for (int g = 0; g < kNumGroups; ++g) {
                const float w0 = s_P[gid][tid * 4 + 0] * s_V_scale[g][tid * 4 + 0];
                const float w1 = s_P[gid][tid * 4 + 1] * s_V_scale[g][tid * 4 + 1];
                const float w2 = s_P[gid][tid * 4 + 2] * s_V_scale[g][tid * 4 + 2];
                const float w3 = s_P[gid][tid * 4 + 3] * s_V_scale[g][tid * 4 + 3];

                float rmax = fmaxf(fmaxf(fabsf(w0), fabsf(w1)), fmaxf(fabsf(w2), fabsf(w3)));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));

                const float p_sc    = (rmax > 0.0f) ? (rmax / 448.0f) : 1.0f;
                const float inv_psc = (rmax > 0.0f) ? (448.0f / rmax) : 0.0f;
                const uint32_t b0 = pack4_e4m3(w0 * inv_psc, w1 * inv_psc, w2 * inv_psc, w3 * inv_psc);
                if (tid == 0) s_p_scale[gid] = p_sc;

                const uint32_t a0 = (*reinterpret_cast<const uint32_t*>(v8_base + (g * 16 + gid) * kPageSize + tid * 4)) & valid_byte_mask;
                const uint32_t a1 = (*reinterpret_cast<const uint32_t*>(v8_base + (g * 16 + gid + 8) * kPageSize + tid * 4)) & valid_byte_mask;
                __syncwarp();

                float d0, d1, d2, d3;
                mma_m16n8k32_e4m3(d0, d1, d2, d3, a0, a1, 0u, 0u, b0, 0u);

                const float ps0 = s_p_scale[q0];
                const float ps1 = s_p_scale[q1];
                acc_o[g][0] += d0 * ps0;
                acc_o[g][1] += d1 * ps1;
                acc_o[g][2] += d2 * ps0;
                acc_o[g][3] += d3 * ps1;
                __syncwarp();
            }
        }
    }

    // Write unnormalized partial O and (m_run, l_run) for active query heads
    if (q0 < gqa_ratio) {
        const int qh0 = kv_head * gqa_ratio + q0;
        float* o0_out = partial_o + ((static_cast<size_t>(batch_idx) * num_q_heads + qh0) * num_splits + split_idx) * kHeadDim;
        #pragma unroll
        for (int g = 0; g < kNumGroups; ++g) {
            o0_out[g * 16 + gid]     = acc_o[g][0];
            o0_out[g * 16 + gid + 8] = acc_o[g][2];
        }
        if (gid == 0) {
            const size_t ml_off = ((static_cast<size_t>(batch_idx) * num_q_heads + qh0) * num_splits + split_idx) * 2;
            partial_ml[ml_off + 0] = m_run0;
            partial_ml[ml_off + 1] = l_run0;
        }
    }
    if (q1 < gqa_ratio) {
        const int qh1 = kv_head * gqa_ratio + q1;
        float* o1_out = partial_o + ((static_cast<size_t>(batch_idx) * num_q_heads + qh1) * num_splits + split_idx) * kHeadDim;
        #pragma unroll
        for (int g = 0; g < kNumGroups; ++g) {
            o1_out[g * 16 + gid]     = acc_o[g][1];
            o1_out[g * 16 + gid + 8] = acc_o[g][3];
        }
        if (gid == 0) {
            const size_t ml_off = ((static_cast<size_t>(batch_idx) * num_q_heads + qh1) * num_splits + split_idx) * 2;
            partial_ml[ml_off + 0] = m_run1;
            partial_ml[ml_off + 1] = l_run1;
        }
    }
}

// -----------------------------------------------------------------------------
// Kernel 4: Split-K Log-Sum-Exp Reduction + Fused Output Inverse Hadamard H_32
// Grid: (num_q_heads, batch_size), Block: 32 threads (1 warp)
// -----------------------------------------------------------------------------
__global__ void paged_decode_reduce_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_ml,
    __nv_bfloat16* __restrict__ out_bf16,
    int num_q_heads,
    int num_splits,
    int apply_hadamard_v) {
    const int qh        = blockIdx.x;
    const int batch_idx = blockIdx.y;
    const int lane      = threadIdx.x;

    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const size_t head_base = (static_cast<size_t>(batch_idx) * num_q_heads + qh) * num_splits;

    for (int s = 0; s < num_splits; ++s) {
        const float m_s = partial_ml[(head_base + s) * 2 + 0];
        const float l_s = partial_ml[(head_base + s) * 2 + 1];
        if (l_s <= 0.0f) continue;

        const float m_new = fmaxf(m_acc, m_s);
        const float scale_old = (m_acc == -INFINITY) ? 0.0f : expf(m_acc - m_new);
        const float scale_new = expf(m_s - m_new);

        l_acc = l_acc * scale_old + l_s * scale_new;
        const float* po = partial_o + (head_base + s) * kHeadDim;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            o_acc[b] = o_acc[b] * scale_old + po[b * 32 + lane] * scale_new;
        }
        m_acc = m_new;
    }

    const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
    __nv_bfloat16* dst = out_bf16 + (static_cast<size_t>(batch_idx) * num_q_heads + qh) * kHeadDim;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        float val = o_acc[b] * inv_l;
        if (apply_hadamard_v) {
            val = hadamard32_lane(val, lane);
        }
        dst[b * 32 + lane] = __float2bfloat16(val);
    }
}

// -----------------------------------------------------------------------------
// Kernel 5: PD Disaggregation Contiguous Wire Pack & Unpack Kernels
// Grid: (num_pages, num_kv_heads), Block: 128 threads
// -----------------------------------------------------------------------------
__global__ void pd_pack_pages_kernel(
    const uint32_t* __restrict__ src_vpt_pages,
    const int64_t* __restrict__ page_wire_offsets,
    const uint8_t* __restrict__ k_fp4_data,
    const uint8_t* __restrict__ k_fp4_mscale,
    const float* __restrict__ k_fp4_pscale,
    const uint8_t* __restrict__ v_fp4_data,
    const uint8_t* __restrict__ v_fp4_mscale,
    const float* __restrict__ v_fp4_pscale,
    const uint8_t* __restrict__ k_fp8_data,
    const float* __restrict__ k_fp8_scale,
    const uint8_t* __restrict__ v_fp8_data,
    const float* __restrict__ v_fp8_scale,
    uint8_t* __restrict__ wire_buffer,
    int num_kv_heads) {
    const int pg_i    = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid     = threadIdx.x;

    const uint32_t vpt = src_vpt_pages[pg_i];
    const bool is_fp8 = (vpt & kVptTierFp8Bit) != 0u;
    const uint32_t phys_pg = (vpt & kVptPhysMask);
    const size_t ph_idx = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    if (!is_fp8) {
        uint8_t* dst = wire_buffer + page_wire_offsets[pg_i] + static_cast<size_t>(kv_head) * kFp4WireBytesPerPageHead;
        const uint8_t* kd  = k_fp4_data   + ph_idx * kFp4PackedBytesPerPageHead;
        const uint8_t* kms = k_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;
        const uint8_t* vd  = v_fp4_data   + ph_idx * kFp4PackedBytesPerPageHead;
        const uint8_t* vms = v_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;

        for (int i = tid; i < kFp4PackedBytesPerPageHead; i += blockDim.x) {
            dst[i] = kd[i];
            dst[kFp4PackedBytesPerPageHead + i] = vd[i];
        }
        for (int i = tid; i < kFp4MScaleBytesPerPageHead; i += blockDim.x) {
            dst[2048 + i] = kms[i];
            dst[2048 + 128 + i] = vms[i];
        }
        if (tid == 0) {
            float* ps_dst = reinterpret_cast<float*>(dst + 2048 + 256);
            ps_dst[0] = k_fp4_pscale[ph_idx];
            ps_dst[1] = v_fp4_pscale[ph_idx];
        }
    } else {
        uint8_t* dst = wire_buffer + page_wire_offsets[pg_i] + static_cast<size_t>(kv_head) * kFp8WireBytesPerPageHead;
        const uint8_t* kd = k_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        const uint8_t* vd = v_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        const uint8_t* ks = reinterpret_cast<const uint8_t*>(k_fp8_scale + ph_idx * kPageSize);
        const uint8_t* vs = reinterpret_cast<const uint8_t*>(v_fp8_scale + ph_idx * kPageSize);

        for (int i = tid; i < kFp8DataBytesPerPageHead; i += blockDim.x) {
            dst[i] = kd[i];
            dst[kFp8DataBytesPerPageHead + i] = vd[i];
        }
        for (int i = tid; i < kFp8ScaleBytesPerPageHead; i += blockDim.x) {
            dst[4096 + i] = ks[i];
            dst[4096 + 64 + i] = vs[i];
        }
    }
}

__global__ void pd_unpack_pages_kernel(
    const uint8_t* __restrict__ wire_buffer,
    const uint32_t* __restrict__ dst_vpt_pages,
    const int64_t* __restrict__ page_wire_offsets,
    uint8_t* __restrict__ k_fp4_data,
    uint8_t* __restrict__ k_fp4_mscale,
    float* __restrict__ k_fp4_pscale,
    uint8_t* __restrict__ v_fp4_data,
    uint8_t* __restrict__ v_fp4_mscale,
    float* __restrict__ v_fp4_pscale,
    uint8_t* __restrict__ k_fp8_data,
    float* __restrict__ k_fp8_scale,
    uint8_t* __restrict__ v_fp8_data,
    float* __restrict__ v_fp8_scale,
    int num_kv_heads) {
    const int pg_i    = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid     = threadIdx.x;

    const uint32_t vpt = dst_vpt_pages[pg_i];
    const bool is_fp8 = (vpt & kVptTierFp8Bit) != 0u;
    const uint32_t phys_pg = (vpt & kVptPhysMask);
    const size_t ph_idx = static_cast<size_t>(phys_pg) * num_kv_heads + kv_head;

    if (!is_fp8) {
        const uint8_t* src = wire_buffer + page_wire_offsets[pg_i] + static_cast<size_t>(kv_head) * kFp4WireBytesPerPageHead;
        uint8_t* kd  = k_fp4_data   + ph_idx * kFp4PackedBytesPerPageHead;
        uint8_t* kms = k_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;
        uint8_t* vd  = v_fp4_data   + ph_idx * kFp4PackedBytesPerPageHead;
        uint8_t* vms = v_fp4_mscale + ph_idx * kFp4MScaleBytesPerPageHead;

        for (int i = tid; i < kFp4PackedBytesPerPageHead; i += blockDim.x) {
            kd[i] = src[i];
            vd[i] = src[kFp4PackedBytesPerPageHead + i];
        }
        for (int i = tid; i < kFp4MScaleBytesPerPageHead; i += blockDim.x) {
            kms[i] = src[2048 + i];
            vms[i] = src[2048 + 128 + i];
        }
        if (tid == 0) {
            const float* ps_src = reinterpret_cast<const float*>(src + 2048 + 256);
            k_fp4_pscale[ph_idx] = ps_src[0];
            v_fp4_pscale[ph_idx] = ps_src[1];
        }
    } else {
        const uint8_t* src = wire_buffer + page_wire_offsets[pg_i] + static_cast<size_t>(kv_head) * kFp8WireBytesPerPageHead;
        uint8_t* kd = k_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        uint8_t* vd = v_fp8_data + ph_idx * kFp8DataBytesPerPageHead;
        uint8_t* ks = reinterpret_cast<uint8_t*>(k_fp8_scale + ph_idx * kPageSize);
        uint8_t* vs = reinterpret_cast<uint8_t*>(v_fp8_scale + ph_idx * kPageSize);

        for (int i = tid; i < kFp8DataBytesPerPageHead; i += blockDim.x) {
            kd[i] = src[i];
            vd[i] = src[kFp8DataBytesPerPageHead + i];
        }
        for (int i = tid; i < kFp8ScaleBytesPerPageHead; i += blockDim.x) {
            ks[i] = src[4096 + i];
            vs[i] = src[4096 + 64 + i];
        }
    }
}

}  // namespace sm89_fp4kv

// -----------------------------------------------------------------------------
// C ABI Entry Points
// -----------------------------------------------------------------------------
extern "C" {

int sm89_write_kv_paged_bf16(
    const void* k_bf16,
    const void* v_bf16,
    const float* k_smooth_inv,
    const uint32_t* token_vpt,
    const int32_t* token_slot_in_pg,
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
    int num_tokens,
    int num_kv_heads,
    int apply_hadamard_k,
    int apply_hadamard_v,
    int full_pages_mode,
    cudaStream_t stream) {
    if (num_tokens <= 0 || num_kv_heads <= 0) return 0;

    if (full_pages_mode) {
        if ((num_tokens % sm89_fp4kv::kPageSize) != 0) return -1;
        const int num_full_pages = num_tokens / sm89_fp4kv::kPageSize;
        dim3 grid(num_full_pages, num_kv_heads);
        sm89_fp4kv::write_kv_full_pages_kernel<<<grid, 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<const __nv_bfloat16*>(v_bf16),
            k_smooth_inv,
            token_vpt,
            static_cast<uint8_t*>(k_fp4_data),
            static_cast<uint8_t*>(k_fp4_mscale),
            k_fp4_pscale,
            static_cast<uint8_t*>(v_fp4_data),
            static_cast<uint8_t*>(v_fp4_mscale),
            v_fp4_pscale,
            static_cast<uint8_t*>(k_fp8_data),
            k_fp8_scale,
            static_cast<uint8_t*>(v_fp8_data),
            v_fp8_scale,
            num_kv_heads,
            apply_hadamard_k,
            apply_hadamard_v);
    } else {
        dim3 grid(num_tokens, num_kv_heads);
        sm89_fp4kv::write_kv_tokens_kernel<<<grid, 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(k_bf16),
            static_cast<const __nv_bfloat16*>(v_bf16),
            k_smooth_inv,
            token_vpt,
            token_slot_in_pg,
            static_cast<uint8_t*>(k_fp4_data),
            static_cast<uint8_t*>(k_fp4_mscale),
            k_fp4_pscale,
            static_cast<uint8_t*>(v_fp4_data),
            static_cast<uint8_t*>(v_fp4_mscale),
            v_fp4_pscale,
            static_cast<uint8_t*>(k_fp8_data),
            k_fp8_scale,
            static_cast<uint8_t*>(v_fp8_data),
            v_fp8_scale,
            num_kv_heads,
            apply_hadamard_k,
            apply_hadamard_v);
    }
    return static_cast<int>(cudaGetLastError());
}

int sm89_demote_fp8_pages_to_fp4(
    const uint32_t* src_fp8_phys_pages,
    const uint32_t* dst_fp4_phys_pages,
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
    cudaStream_t stream) {
    if (num_demote_pages <= 0 || num_kv_heads <= 0) return 0;
    dim3 grid(num_demote_pages, num_kv_heads);
    sm89_fp4kv::demote_fp8_pages_to_fp4_kernel<<<grid, 32, 0, stream>>>(
        src_fp8_phys_pages,
        dst_fp4_phys_pages,
        static_cast<const uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<const uint8_t*>(v_fp8_data),
        v_fp8_scale,
        static_cast<uint8_t*>(k_fp4_data),
        static_cast<uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<uint8_t*>(v_fp4_data),
        static_cast<uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        num_kv_heads);
    return static_cast<int>(cudaGetLastError());
}

int sm89_paged_decode_attention_bf16(
    const void* q_bf16,
    const float* q_smooth,
    const uint32_t* block_table_vpt,
    const int32_t* seq_lens,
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
    float* workspace_partial_o,
    float* workspace_partial_ml,
    void* out_bf16,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int max_pages_per_seq,
    int num_splits,
    float softmax_scale,
    int apply_hadamard_k,
    int apply_hadamard_v,
    cudaStream_t stream) {
    if (batch_size <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || num_splits <= 0) return -1;
    const int gqa_ratio = num_q_heads / num_kv_heads;
    if (gqa_ratio <= 0 || gqa_ratio > sm89_fp4kv::kMaxGqaRatio || (num_q_heads % num_kv_heads) != 0) {
        return -2;
    }

    dim3 grid1(num_splits, num_kv_heads, batch_size);
    sm89_fp4kv::paged_decode_splitk_kernel<<<grid1, 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q_bf16),
        q_smooth,
        block_table_vpt,
        seq_lens,
        static_cast<const uint8_t*>(k_fp4_data),
        static_cast<const uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<const uint8_t*>(v_fp4_data),
        static_cast<const uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        static_cast<const uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<const uint8_t*>(v_fp8_data),
        v_fp8_scale,
        workspace_partial_o,
        workspace_partial_ml,
        num_q_heads,
        num_kv_heads,
        max_pages_per_seq,
        num_splits,
        softmax_scale,
        apply_hadamard_k);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    dim3 grid2(num_q_heads, batch_size);
    sm89_fp4kv::paged_decode_reduce_kernel<<<grid2, 32, 0, stream>>>(
        workspace_partial_o,
        workspace_partial_ml,
        static_cast<__nv_bfloat16*>(out_bf16),
        num_q_heads,
        num_splits,
        apply_hadamard_v);
    return static_cast<int>(cudaGetLastError());
}

int sm89_pd_pack_pages(
    const uint32_t* src_vpt_pages,
    const int64_t* page_wire_offsets,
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
    cudaStream_t stream) {
    if (num_pages <= 0 || num_kv_heads <= 0) return 0;
    dim3 grid(num_pages, num_kv_heads);
    sm89_fp4kv::pd_pack_pages_kernel<<<grid, 128, 0, stream>>>(
        src_vpt_pages,
        page_wire_offsets,
        static_cast<const uint8_t*>(k_fp4_data),
        static_cast<const uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<const uint8_t*>(v_fp4_data),
        static_cast<const uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        static_cast<const uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<const uint8_t*>(v_fp8_data),
        v_fp8_scale,
        wire_buffer,
        num_kv_heads);
    return static_cast<int>(cudaGetLastError());
}

int sm89_pd_unpack_pages(
    const uint8_t* wire_buffer,
    const uint32_t* dst_vpt_pages,
    const int64_t* page_wire_offsets,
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
    cudaStream_t stream) {
    if (num_pages <= 0 || num_kv_heads <= 0) return 0;
    dim3 grid(num_pages, num_kv_heads);
    sm89_fp4kv::pd_unpack_pages_kernel<<<grid, 128, 0, stream>>>(
        wire_buffer,
        dst_vpt_pages,
        page_wire_offsets,
        static_cast<uint8_t*>(k_fp4_data),
        static_cast<uint8_t*>(k_fp4_mscale),
        k_fp4_pscale,
        static_cast<uint8_t*>(v_fp4_data),
        static_cast<uint8_t*>(v_fp4_mscale),
        v_fp4_pscale,
        static_cast<uint8_t*>(k_fp8_data),
        k_fp8_scale,
        static_cast<uint8_t*>(v_fp8_data),
        v_fp8_scale,
        num_kv_heads);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
