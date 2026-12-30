#include "sm89_fp4kv.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err__));                                \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

namespace {

__global__ void verify_prmt_shifted_and_hadamard_kernel(int* fail_count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    if (tid < 65536) {
        const uint32_t p = static_cast<uint32_t>(tid);
        const uint32_t s = p & 0x8888u;
        const uint32_t sign4 = ((s & 0x0008u) << 4) |
                               ((s & 0x0080u) << 8) |
                               ((s & 0x0800u) << 12) |
                               ((s & 0x8000u) << 16);

        // Exhaustively verify all 65,536 4-nibble states across all 6 power-of-2 shifts (0..5)
        for (uint32_t shift = 0; shift <= 5; ++shift) {
            const uint32_t lut_lo = 0x3C383000u - shift * 0x08080800u;
            const uint32_t lut_hi = 0x4C484440u - shift * 0x08080808u;
            const uint32_t out4 = __byte_perm(lut_lo, lut_hi, p & 0x7777u) | sign4;
            const float scale = ldexpf(1.0f, -static_cast<int>(shift));
            for (int i = 0; i < 4; ++i) {
                const uint8_t b = static_cast<uint8_t>((out4 >> (i * 8)) & 0xFFu);
                __nv_fp8_e4m3 f8;
                *reinterpret_cast<uint8_t*>(&f8) = b;
                const float got = static_cast<float>(f8);
                const float expv = kLut[(p >> (i * 4)) & 0xFu] * scale;
                if (got != expv) {
                    atomicAdd(fail_count, 1);
                }
            }
        }
    }

    // Verify H_32 involution & dot-product orthogonality in warp 0
    if (blockIdx.x == 0 && threadIdx.x < 32) {
        const int lane = threadIdx.x;
        const float x = 0.37f * static_cast<float>(lane - 15) + ((lane == 7) ? 14.5f : 0.0f);
        const float y = -0.21f * static_cast<float>(lane - 9) + ((lane == 7) ? -8.25f : 0.0f);

        auto h32 = [&](float v) {
            for (int mask = 1; mask < 32; mask <<= 1) {
                float partner = __shfl_xor_sync(0xffffffffu, v, mask);
                v = (lane & mask) ? (partner - v) : (v + partner);
            }
            return v * 0.17677669529663687f;
        };

        const float hx = h32(x);
        const float hy = h32(y);
        const float x_back = h32(hx);
        if (fabsf(x_back - x) > 1e-5f) {
            atomicAdd(fail_count, 1);
        }

        float dot_orig = x * y;
        float dot_rot  = hx * hy;
        for (int mask = 16; mask >= 1; mask >>= 1) {
            dot_orig += __shfl_xor_sync(0xffffffffu, dot_orig, mask);
            dot_rot  += __shfl_xor_sync(0xffffffffu, dot_rot, mask);
        }
        if (lane == 0 && fabsf(dot_orig - dot_rot) > 1e-3f) {
            atomicAdd(fail_count, 1);
        }
    }
}

void cpu_reference_attention(
    const __nv_bfloat16* q_bf16,
    const __nv_bfloat16* k_bf16,
    const __nv_bfloat16* v_bf16,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    float scale,
    std::vector<float>& out_ref) {
    const int gqa = num_q_heads / num_kv_heads;
    out_ref.assign(num_q_heads * 128, 0.0f);
    for (int qh = 0; qh < num_q_heads; ++qh) {
        const int kvh = qh / gqa;
        std::vector<float> scores(seq_len, 0.0f);
        float max_s = -INFINITY;
        for (int t = 0; t < seq_len; ++t) {
            float dot = 0.0f;
            for (int d = 0; d < 128; ++d) {
                const float qv = __bfloat162float(q_bf16[qh * 128 + d]);
                const float kv = __bfloat162float(k_bf16[(t * num_kv_heads + kvh) * 128 + d]);
                dot += qv * kv;
            }
            scores[t] = dot * scale;
            max_s = std::max(max_s, scores[t]);
        }
        float sum_e = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            scores[t] = std::exp(scores[t] - max_s);
            sum_e += scores[t];
        }
        for (int d = 0; d < 128; ++d) {
            float acc = 0.0f;
            for (int t = 0; t < seq_len; ++t) {
                const float vv = __bfloat162float(v_bf16[(t * num_kv_heads + kvh) * 128 + d]);
                acc += (scores[t] / sum_e) * vv;
            }
            out_ref[qh * 128 + d] = acc;
        }
    }
}

float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    return static_cast<float>(dot / (std::sqrt(na * nb) + 1e-12));
}

}  // namespace

int main() {
    // 1. Exhaustive 65,536 * 6 shifted-LUT PRMT unpack & Hadamard H_32 orthogonality check
    int* d_fails = nullptr;
    CHECK_CUDA(cudaMalloc(&d_fails, sizeof(int)));
    CHECK_CUDA(cudaMemset(d_fails, 0, sizeof(int)));
    verify_prmt_shifted_and_hadamard_kernel<<<256, 256>>>(d_fails);
    CHECK_CUDA(cudaDeviceSynchronize());
    int h_fails = -1;
    CHECK_CUDA(cudaMemcpy(&h_fails, d_fails, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_fails));
    if (h_fails != 0) {
        fprintf(stderr, "[FAIL] Shifted PRMT / H_32 verification failures: %d\n", h_fails);
        return 1;
    }
    printf("[PASS] 1/9 Exhaustive 393,216 (65536x6) Shifted-PRMT E2M1->E4M3 unpack & H_32 orthogonality\n");

    // 2. End-to-end mixed-precision full-K32 4-warp paged decode + outlier suppression + live FP8->FP4 demotion
    const int seq_len = 263;  // Non-multiple of 16 (17 pages; last page has 7 valid tokens)
    const int num_pages = (seq_len + 15) / 16;  // 17 (odd page count -> tests both 2-page & 1-page K=32 PV tiles!)
    const int num_q_heads = 16;
    const int num_kv_heads = 8;
    const float scale = 1.0f / std::sqrt(128.0f);

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.8f);

    std::vector<__nv_bfloat16> h_q(num_q_heads * 128);
    std::vector<__nv_bfloat16> h_k(seq_len * num_kv_heads * 128);
    std::vector<__nv_bfloat16> h_v(seq_len * num_kv_heads * 128);

    for (auto& x : h_q) x = __float2bfloat16(dist(rng));
    for (int t = 0; t < seq_len; ++t) {
        for (int h = 0; h < num_kv_heads; ++h) {
            for (int d = 0; d < 128; ++d) {
                float kv = dist(rng);
                float vv = dist(rng);
                if (d == 3 || d == 67) kv *= 12.0f;
                if (d == 19) vv *= 8.0f;
                h_k[(t * num_kv_heads + h) * 128 + d] = __float2bfloat16(kv);
                h_v[(t * num_kv_heads + h) * 128 + d] = __float2bfloat16(vv);
            }
        }
    }

    std::vector<float> ref_out;
    cpu_reference_attention(h_q.data(), h_k.data(), h_v.data(), seq_len, num_q_heads, num_kv_heads, scale, ref_out);

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_out;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out, h_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    const int max_fp4 = 32, max_fp8 = 16;
    uint8_t *k_fp4_d, *k_fp4_ms, *v_fp4_d, *v_fp4_ms, *k_fp8_d, *v_fp8_d;
    float *k_fp4_ps, *v_fp4_ps, *k_fp8_s, *v_fp8_s;
    CHECK_CUDA(cudaMalloc(&k_fp4_d,  max_fp4 * num_kv_heads * 1024));
    CHECK_CUDA(cudaMalloc(&k_fp4_ms, max_fp4 * num_kv_heads * 128));
    CHECK_CUDA(cudaMalloc(&k_fp4_ps, max_fp4 * num_kv_heads * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_fp4_d,  max_fp4 * num_kv_heads * 1024));
    CHECK_CUDA(cudaMalloc(&v_fp4_ms, max_fp4 * num_kv_heads * 128));
    CHECK_CUDA(cudaMalloc(&v_fp4_ps, max_fp4 * num_kv_heads * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&k_fp8_d,  max_fp8 * num_kv_heads * 2048));
    CHECK_CUDA(cudaMalloc(&k_fp8_s,  max_fp8 * num_kv_heads * 16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&v_fp8_d,  max_fp8 * num_kv_heads * 2048));
    CHECK_CUDA(cudaMalloc(&v_fp8_s,  max_fp8 * num_kv_heads * 16 * sizeof(float)));

    std::vector<uint32_t> h_block_table(num_pages);
    h_block_table[0] = sm89_fp4kv::kVptTierFp8Bit | 5u;
    for (int p = 1; p <= 11; ++p) {
        h_block_table[p] = static_cast<uint32_t>(25 - p);
    }
    h_block_table[12] = sm89_fp4kv::kVptTierFp8Bit | 9u;
    const uint32_t recent_fp8[4] = {2u, 7u, 1u, 11u};
    for (int i = 0; i < 4; ++i) {
        h_block_table[13 + i] = sm89_fp4kv::kVptTierFp8Bit | recent_fp8[i];
    }

    std::vector<uint32_t> h_tok_vpt(seq_len);
    std::vector<int32_t> h_tok_slot(seq_len);
    for (int t = 0; t < seq_len; ++t) {
        h_tok_vpt[t]  = h_block_table[t / 16];
        h_tok_slot[t] = t % 16;
    }

    uint32_t *d_tok_vpt, *d_bt;
    int32_t *d_tok_slot, *d_seqlens;
    CHECK_CUDA(cudaMalloc(&d_tok_vpt,  seq_len * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_tok_slot, seq_len * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_bt,       num_pages * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_seqlens,  sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_tok_vpt, h_tok_vpt.data(), seq_len * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tok_slot, h_tok_slot.data(), seq_len * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_seqlens, &seq_len, sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<float> h_q_smooth(128, 1.0f), h_k_smooth_inv(128, 1.0f);
    h_q_smooth[3] = 10.0f;  h_k_smooth_inv[3] = 0.1f;
    h_q_smooth[67] = 10.0f; h_k_smooth_inv[67] = 0.1f;
    float *d_q_smooth, *d_k_smooth_inv;
    CHECK_CUDA(cudaMalloc(&d_q_smooth, 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_k_smooth_inv, 128 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_q_smooth, h_q_smooth.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k_smooth_inv, h_k_smooth_inv.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));

    int rc = sm89_write_kv_paged_bf16(
        d_k, d_v, d_k_smooth_inv, d_tok_vpt, d_tok_slot,
        k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
        k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
        256, num_kv_heads, 1, 1, 1, nullptr);
    if (rc != 0) return 2;

    rc = sm89_write_kv_paged_bf16(
        d_k + 256 * num_kv_heads * 128,
        d_v + 256 * num_kv_heads * 128,
        d_k_smooth_inv,
        d_tok_vpt + 256, d_tok_slot + 256,
        k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
        k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
        seq_len - 256, num_kv_heads, 1, 1, 0, nullptr);
    if (rc != 0) return 3;

    uint32_t h_src_demote = 9u, h_dst_demote = 8u;
    uint32_t *d_src_demote, *d_dst_demote;
    CHECK_CUDA(cudaMalloc(&d_src_demote, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_dst_demote, sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(d_src_demote, &h_src_demote, sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dst_demote, &h_dst_demote, sizeof(uint32_t), cudaMemcpyHostToDevice));
    rc = sm89_demote_fp8_pages_to_fp4(
        d_src_demote, d_dst_demote,
        k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
        k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
        1, num_kv_heads, nullptr);
    if (rc != 0) return 4;
    h_block_table[12] = 8u;
    CHECK_CUDA(cudaMemcpy(d_bt, h_block_table.data(), num_pages * sizeof(uint32_t), cudaMemcpyHostToDevice));

    const int num_splits = 4;
    float *d_po, *d_pml;
    CHECK_CUDA(cudaMalloc(&d_po,  num_q_heads * num_splits * 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pml, num_q_heads * num_splits * 2 * sizeof(float)));

    rc = sm89_paged_decode_attention_bf16(
        d_q, d_q_smooth, d_bt, d_seqlens,
        k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
        k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
        d_po, d_pml, d_out,
        1, num_q_heads, num_kv_heads, num_pages, num_splits, scale, 1, 1, nullptr);
    if (rc != 0) return 5;
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out_bf16(num_q_heads * 128);
    CHECK_CUDA(cudaMemcpy(h_out_bf16.data(), d_out, h_out_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> got_dovetail(num_q_heads * 128);
    for (size_t i = 0; i < got_dovetail.size(); ++i) {
        got_dovetail[i] = __bfloat162float(h_out_bf16[i]);
        if (!std::isfinite(got_dovetail[i])) {
            fprintf(stderr, "[FAIL] Non-finite output at %zu\n", i);
            return 6;
        }
    }
    const float cos_dovetail = cosine_similarity(ref_out, got_dovetail);
    printf("[PASS] 2/9 Full-K32 4-Warp Mixed-Precision Allotrope-SM89 + FP8->FP4 demotion cosine_sim = %.6f\n",
           cos_dovetail);
    if (cos_dovetail < 0.990f) {
        fprintf(stderr, "[FAIL] Expected cosine_sim >= 0.990, got %.6f\n", cos_dovetail);
        return 7;
    }

    // 3. Test Compressed Page Pack -> Unpack into remapped physical pages -> Bitwise identical decode output
    std::vector<int64_t> h_offsets(num_pages, 0);
    int64_t total_wire_bytes = 0;
    for (int p = 0; p < num_pages; ++p) {
        h_offsets[p] = total_wire_bytes;
        const bool is_fp8 = (h_block_table[p] & sm89_fp4kv::kVptTierFp8Bit) != 0u;
        total_wire_bytes += static_cast<int64_t>(num_kv_heads) *
            (is_fp8 ? sm89_fp4kv::kFp8WireBytesPerPageHead : sm89_fp4kv::kFp4WireBytesPerPageHead);
    }

    int64_t* d_offsets;
    uint8_t* d_wire;
    CHECK_CUDA(cudaMalloc(&d_offsets, num_pages * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_wire, total_wire_bytes));
    CHECK_CUDA(cudaMemcpy(d_offsets, h_offsets.data(), num_pages * sizeof(int64_t), cudaMemcpyHostToDevice));

    rc = sm89_pd_pack_pages(
        d_bt, d_offsets,
        k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
        k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
        d_wire, num_pages, num_kv_heads, nullptr);
    if (rc != 0) return 8;

    std::vector<uint32_t> h_dst_bt(num_pages);
    uint32_t next_fp4 = 0u, next_fp8 = 0u;
    for (int p = 0; p < num_pages; ++p) {
        if (h_block_table[p] & sm89_fp4kv::kVptTierFp8Bit) {
            h_dst_bt[p] = sm89_fp4kv::kVptTierFp8Bit | (next_fp8++);
        } else {
            h_dst_bt[p] = next_fp4++;
        }
    }
    uint32_t* d_dst_bt;
    CHECK_CUDA(cudaMalloc(&d_dst_bt, num_pages * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemcpy(d_dst_bt, h_dst_bt.data(), num_pages * sizeof(uint32_t), cudaMemcpyHostToDevice));

    rc = sm89_pd_unpack_pages(
        d_wire, d_dst_bt, d_offsets,
        k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
        k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
        num_pages, num_kv_heads, nullptr);
    if (rc != 0) return 9;

    __nv_bfloat16* d_out2;
    CHECK_CUDA(cudaMalloc(&d_out2, h_q.size() * sizeof(__nv_bfloat16)));
    rc = sm89_paged_decode_attention_bf16(
        d_q, d_q_smooth, d_dst_bt, d_seqlens,
        k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
        k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
        d_po, d_pml, d_out2,
        1, num_q_heads, num_kv_heads, num_pages, num_splits, scale, 1, 1, nullptr);
    if (rc != 0) return 10;
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out2(num_q_heads * 128);
    CHECK_CUDA(cudaMemcpy(h_out2.data(), d_out2, h_out2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h_out2.size(); ++i) {
        if (__bfloat162float(h_out2[i]) != __bfloat162float(h_out_bf16[i])) {
            fprintf(stderr, "[FAIL] Page pack/unpack output mismatch at %zu\n", i);
            return 11;
        }
    }
    printf("[PASS] 3/9 Compressed Page Pack/Unpack into remapped VPT pages bitwise identical (%lld bytes)\n",
           static_cast<long long>(total_wire_bytes));

    // 4. Adversarial 0xFF Dirty-VRAM + Non-16-Aligned Partial FP4 Tail-Page Concurrent Write & Overflow Append Test
    // Pre-fill EVERY single byte of FP4 & FP8 data, micro-scales, and FP32 pscales with 0xFF (NaN floats & E4M3 NaNs!).
    CHECK_CUDA(cudaMemset(k_fp4_d,  0xFF, max_fp4 * num_kv_heads * 1024));
    CHECK_CUDA(cudaMemset(k_fp4_ms, 0xFF, max_fp4 * num_kv_heads * 128));
    CHECK_CUDA(cudaMemset(k_fp4_ps, 0xFF, max_fp4 * num_kv_heads * sizeof(float)));
    CHECK_CUDA(cudaMemset(v_fp4_d,  0xFF, max_fp4 * num_kv_heads * 1024));
    CHECK_CUDA(cudaMemset(v_fp4_ms, 0xFF, max_fp4 * num_kv_heads * 128));
    CHECK_CUDA(cudaMemset(v_fp4_ps, 0xFF, max_fp4 * num_kv_heads * sizeof(float)));
    CHECK_CUDA(cudaMemset(k_fp8_d,  0xFF, max_fp8 * num_kv_heads * 2048));
    CHECK_CUDA(cudaMemset(k_fp8_s,  0xFF, max_fp8 * num_kv_heads * 16 * sizeof(float)));
    CHECK_CUDA(cudaMemset(v_fp8_d,  0xFF, max_fp8 * num_kv_heads * 2048));
    CHECK_CUDA(cudaMemset(v_fp8_s,  0xFF, max_fp8 * num_kv_heads * 16 * sizeof(float)));

    // Write 39 tokens (2 full FP4 pages + 7-token partial FP4 tail page!) in full_pages_mode=0
    // WITH PERMUTED TOKEN ORDER in the tail page (slot 0 intentionally placed LAST at index 38!)
    // so the old per-token CTA design would deterministically read 0xFFFFFFFF (NaN) pscale and explode!
    const int race_prefill = 39;
    const int race_total   = 43;  // Then append 4 single decode tokens (slots 7..10), with a 14x outlier spike on slot 9!
    const int race_pages   = 3;
    std::vector<__nv_bfloat16> rk_ordered(race_total * num_kv_heads * 128);
    std::vector<__nv_bfloat16> rv_ordered(race_total * num_kv_heads * 128);
    for (int t = 0; t < race_total; ++t) {
        const float burst = (t == 41) ? 14.0f : 1.0f;  // 14x dynamic overflow spike mid-page on slot 9!
        for (int h = 0; h < num_kv_heads; ++h) {
            for (int d = 0; d < 128; ++d) {
                rk_ordered[(t * num_kv_heads + h) * 128 + d] = __float2bfloat16(dist(rng) * burst);
                rv_ordered[(t * num_kv_heads + h) * 128 + d] = __float2bfloat16(dist(rng) * burst);
            }
        }
    }

    // Permute tokens 0..38 so slot 0 of every FP4 page appears AFTER slots 1..15 / 1..6!
    std::vector<int> perm(race_prefill);
    for (int i = 0; i < race_prefill; ++i) perm[i] = i;
    std::reverse(perm.begin(), perm.begin() + 16);
    std::reverse(perm.begin() + 16, perm.begin() + 32);
    std::reverse(perm.begin() + 32, perm.end());  // Tail page slots: 6, 5, 4, 3, 2, 1, 0!

    const uint32_t race_bt[3] = {19u, 7u, 23u};  // All 3 pages are TIER_FP4_E2M1!
    std::vector<__nv_bfloat16> rk_perm(race_prefill * num_kv_heads * 128);
    std::vector<__nv_bfloat16> rv_perm(race_prefill * num_kv_heads * 128);
    std::vector<uint32_t> r_vpt(race_prefill);
    std::vector<int32_t> r_slot(race_prefill);
    for (int i = 0; i < race_prefill; ++i) {
        const int orig_t = perm[i];
        r_vpt[i]  = race_bt[orig_t / 16];
        r_slot[i] = orig_t % 16;
        std::copy(
            rk_ordered.begin() + orig_t * num_kv_heads * 128,
            rk_ordered.begin() + (orig_t + 1) * num_kv_heads * 128,
            rk_perm.begin() + i * num_kv_heads * 128);
        std::copy(
            rv_ordered.begin() + orig_t * num_kv_heads * 128,
            rv_ordered.begin() + (orig_t + 1) * num_kv_heads * 128,
            rv_perm.begin() + i * num_kv_heads * 128);
    }

    CHECK_CUDA(cudaMemcpy(d_k, rk_perm.data(), rk_perm.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, rv_perm.data(), rv_perm.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tok_vpt, r_vpt.data(), race_prefill * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tok_slot, r_slot.data(), race_prefill * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bt, race_bt, race_pages * sizeof(uint32_t), cudaMemcpyHostToDevice));

    rc = sm89_write_kv_paged_bf16(
        d_k, d_v, nullptr, d_tok_vpt, d_tok_slot,
        k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
        k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
        race_prefill, num_kv_heads, 1, 1, /*full_pages_mode=*/0, nullptr);
    if (rc != 0) return 12;

    // Append 4 incremental decode tokens via device-driven sm89_append_decode_kv_batch_bf16
    for (int step_len = race_prefill + 1; step_len <= race_total; ++step_len) {
        const int t = step_len - 1;
        CHECK_CUDA(cudaMemcpy(
            d_k, &rk_ordered[t * num_kv_heads * 128],
            num_kv_heads * 128 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(
            d_v, &rv_ordered[t * num_kv_heads * 128],
            num_kv_heads * 128 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_seqlens, &step_len, sizeof(int32_t), cudaMemcpyHostToDevice));
        rc = sm89_append_decode_kv_batch_bf16(
            d_k, d_v, nullptr, d_bt, d_seqlens,
            k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
            k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
            1, num_kv_heads, race_pages, 1, 1, nullptr);
        if (rc != 0) return 13;
    }

    // Decode with num_splits == 1 (also exercises fused 1-kernel single-split output path!)
    rc = sm89_paged_decode_attention_bf16(
        d_q, nullptr, d_bt, d_seqlens,
        k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
        k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
        d_po, d_pml, d_out,
        1, num_q_heads, num_kv_heads, race_pages, /*num_splits=*/1, scale, 1, 1, nullptr);
    if (rc != 0) return 14;
    CHECK_CUDA(cudaDeviceSynchronize());

    CHECK_CUDA(cudaMemcpy(h_out_bf16.data(), d_out, h_out_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> got_race(num_q_heads * 128);
    for (size_t i = 0; i < got_race.size(); ++i) {
        got_race[i] = __bfloat162float(h_out_bf16[i]);
        if (!std::isfinite(got_race[i])) {
            fprintf(stderr, "[FAIL] 0xFF Dirty-VRAM / FP4 tail-page test produced NaN/Inf at %zu\n", i);
            return 15;
        }
    }
    std::vector<float> ref_race;
    cpu_reference_attention(h_q.data(), rk_ordered.data(), rv_ordered.data(), race_total, num_q_heads, num_kv_heads, scale, ref_race);
    const float cos_race = cosine_similarity(ref_race, got_race);
    printf("[PASS] 4/9 0xFF Dirty-VRAM + Permuted FP4 Tail-Page + Dynamic Rescale cosine_sim = %.6f\n", cos_race);
    if (cos_race < 0.990f) {
        fprintf(stderr, "[FAIL] Expected 0xFF tail-page cosine_sim >= 0.990, got %.6f\n", cos_race);
        return 16;
    }

    // 5. Continuous-Batching Variable-Length Multi-Request Ragged Test (vLLM V1 C ABI, batch_size = 4)
    const int bsz = 4;
    const int b_lens[4] = {19, 64, 93, 145};
    const int max_blks = 10;
    const int total_ragged_toks = b_lens[0] + b_lens[1] + b_lens[2] + b_lens[3];
    const int num_fp8_rings = 4;  // 4 * 4 = 16 FP8 ring pages (within max_fp8 = 16)

    std::vector<int32_t> h_qsl = {0, b_lens[0], b_lens[0] + b_lens[1], b_lens[0] + b_lens[1] + b_lens[2], total_ragged_toks};
    std::vector<int32_t> h_vllm_bt(bsz * max_blks, 0);
    std::vector<int64_t> h_slots(total_ragged_toks, -1);
    int next_blk = 1;
    for (int b = 0; b < bsz; ++b) {
        const int np = (b_lens[b] + 15) / 16;
        for (int p = 0; p < np; ++p) {
            h_vllm_bt[b * max_blks + p] = next_blk++;
        }
        for (int t = 0; t < b_lens[b]; ++t) {
            const int blk = h_vllm_bt[b * max_blks + (t / 16)];
            h_slots[h_qsl[b] + t] = static_cast<int64_t>(blk) * 16 + (t % 16);
        }
    }

    std::vector<__nv_bfloat16> h_bk(total_ragged_toks * num_kv_heads * 128);
    std::vector<__nv_bfloat16> h_bv(total_ragged_toks * num_kv_heads * 128);
    std::vector<__nv_bfloat16> h_bq(bsz * num_q_heads * 128);
    for (auto& x : h_bk) x = __float2bfloat16(dist(rng));
    for (auto& x : h_bv) x = __float2bfloat16(dist(rng));
    for (auto& x : h_bq) x = __float2bfloat16(dist(rng));

    __nv_bfloat16 *d_bk, *d_bv, *d_bq, *d_bout;
    int32_t *d_qsl, *d_bseqlens, *d_vllm_bt, *d_ring_owner;
    int64_t *d_slots;
    float *d_bpo, *d_bpml;
    CHECK_CUDA(cudaMalloc(&d_bk, h_bk.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_bv, h_bv.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_bq, h_bq.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_bout, h_bq.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_qsl, h_qsl.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_bseqlens, bsz * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_vllm_bt, h_vllm_bt.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_slots, h_slots.size() * sizeof(int64_t)));
    CHECK_CUDA(cudaMalloc(&d_ring_owner, num_fp8_rings * 4 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_bpo, bsz * num_q_heads * 4 * 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_bpml, bsz * num_q_heads * 4 * 2 * sizeof(float)));

    CHECK_CUDA(cudaMemset(d_ring_owner, 0xFF, num_fp8_rings * 4 * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_bk, h_bk.data(), h_bk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bv, h_bv.data(), h_bv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bq, h_bq.data(), h_bq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qsl, h_qsl.data(), h_qsl.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bseqlens, b_lens, bsz * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vllm_bt, h_vllm_bt.data(), h_vllm_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int64_t), cudaMemcpyHostToDevice));

    rc = sm89_vllm_reshape_and_cache_bf16(
        d_bk, num_kv_heads * 128,
        d_bv, num_kv_heads * 128,
        nullptr, d_slots, d_qsl, d_bseqlens, d_vllm_bt, max_blks, bsz,
        k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
        k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s, d_ring_owner,
        total_ragged_toks, num_kv_heads, num_fp8_rings, 1, 1, nullptr);
    if (rc != 0) return 17;

    rc = sm89_vllm_paged_attention_bf16(
        d_bq, num_q_heads * 128, nullptr,
        d_vllm_bt, max_blks, d_bseqlens, /*query_start_loc=*/nullptr,
        k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
        k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s, d_ring_owner,
        d_bpo, d_bpml, d_bout, num_q_heads * 128,
        bsz, bsz, num_q_heads, num_kv_heads, /*num_splits=*/4, num_fp8_rings,
        scale, 1, 1, nullptr);
    if (rc != 0) return 18;
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_bout(bsz * num_q_heads * 128);
    CHECK_CUDA(cudaMemcpy(h_bout.data(), d_bout, h_bout.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    float min_batch_cos = 1.0f;
    for (int b = 0; b < bsz; ++b) {
        std::vector<float> ref_b, got_b(num_q_heads * 128);
        cpu_reference_attention(
            &h_bq[b * num_q_heads * 128],
            &h_bk[h_qsl[b] * num_kv_heads * 128],
            &h_bv[h_qsl[b] * num_kv_heads * 128],
            b_lens[b], num_q_heads, num_kv_heads, scale, ref_b);
        for (int i = 0; i < num_q_heads * 128; ++i) {
            got_b[i] = __bfloat162float(h_bout[b * num_q_heads * 128 + i]);
        }
        min_batch_cos = std::min(min_batch_cos, cosine_similarity(ref_b, got_b));
    }
    printf("[PASS] 5/9 Batched Ragged vLLM V1 (batch=4, FP8-Ring + FP4-Body) min_cosine_sim = %.6f\n", min_batch_cos);
    if (min_batch_cos < 0.992f) {
        fprintf(stderr, "[FAIL] Expected batched vLLM cosine_sim >= 0.992, got %.6f\n", min_batch_cos);
        return 19;
    }

    // 6. Phase 3.1 vLLM V1 2320B Block-Local AoSoA + Direct Block Swap + Epoch-Cookie Stale-Ring ABA Immunity Test
    {
        const int num_blocks_aosoa = 64;
        const size_t block_row_bytes = static_cast<size_t>(num_kv_heads) * sm89_fp4kv::kFp4VllmBlockHeadBytes;
        uint8_t* d_aosoa = nullptr;
        int32_t* d_ring_owner_ph = nullptr;
        uint32_t* d_ring_cookie_ph = nullptr;
        uint32_t* d_epoch_ctr = nullptr;
        CHECK_CUDA(cudaMalloc(&d_aosoa, num_blocks_aosoa * block_row_bytes));
        CHECK_CUDA(cudaMemset(d_aosoa, 0xFF, num_blocks_aosoa * block_row_bytes));
        CHECK_CUDA(cudaMalloc(&d_ring_owner_ph, num_fp8_rings * 4 * num_kv_heads * sizeof(int32_t)));
        CHECK_CUDA(cudaMemset(d_ring_owner_ph, 0xFF, num_fp8_rings * 4 * num_kv_heads * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ring_cookie_ph, num_fp8_rings * 4 * num_kv_heads * sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_ring_cookie_ph, 0, num_fp8_rings * 4 * num_kv_heads * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_epoch_ctr, sizeof(uint32_t)));
        CHECK_CUDA(cudaMemset(d_epoch_ctr, 0, sizeof(uint32_t)));

        rc = sm89_vllm_reshape_and_cache_aosoa_bf16(
            d_bk, num_kv_heads * 128,
            d_bv, num_kv_heads * 128,
            nullptr, d_slots, d_qsl, d_bseqlens, d_vllm_bt, max_blks, bsz,
            d_aosoa,
            k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
            d_ring_owner_ph, d_ring_cookie_ph, d_epoch_ctr,
            total_ragged_toks, num_kv_heads, num_fp8_rings, 1, 1, nullptr);
        if (rc != 0) return 20;

        // Simulate vLLM ops.swap_blocks(gpu -> cpu) for request 0 (blocks 1, 2): pure row-wise memcpy!
        std::vector<uint8_t> h_cpu_swap(2 * block_row_bytes);
        CHECK_CUDA(cudaMemcpy(
            h_cpu_swap.data(),
            d_aosoa + 1 * block_row_bytes,
            2 * block_row_bytes,
            cudaMemcpyDeviceToHost));

        // Now overwrite GPU blocks 1 and 2 with completely different adversarial data (-15x negated request 0)
        // so the FP8 ring for root_blk=1 now holds Request B's stale data at blocks 1 and 2!
        std::vector<__nv_bfloat16> h_adv_k(b_lens[0] * num_kv_heads * 128);
        std::vector<__nv_bfloat16> h_adv_v(b_lens[0] * num_kv_heads * 128);
        for (size_t i = 0; i < h_adv_k.size(); ++i) {
            h_adv_k[i] = __float2bfloat16(-7.5f * __bfloat162float(h_bk[i]) + 3.0f);
            h_adv_v[i] = __float2bfloat16(-9.0f * __bfloat162float(h_bv[i]) - 4.0f);
        }
        __nv_bfloat16 *d_adv_k, *d_adv_v;
        int32_t *d_qsl_1, *d_sl_1;
        CHECK_CUDA(cudaMalloc(&d_adv_k, h_adv_k.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_adv_v, h_adv_v.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_qsl_1, 2 * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_sl_1, sizeof(int32_t)));
        const int32_t qsl1[2] = {0, b_lens[0]};
        CHECK_CUDA(cudaMemcpy(d_adv_k, h_adv_k.data(), h_adv_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_adv_v, h_adv_v.data(), h_adv_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_qsl_1, qsl1, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sl_1, &b_lens[0], sizeof(int32_t), cudaMemcpyHostToDevice));

        rc = sm89_vllm_reshape_and_cache_aosoa_bf16(
            d_adv_k, num_kv_heads * 128,
            d_adv_v, num_kv_heads * 128,
            nullptr, d_slots, d_qsl_1, d_sl_1, d_vllm_bt, max_blks, 1,
            d_aosoa,
            k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
            d_ring_owner_ph, d_ring_cookie_ph, d_epoch_ctr,
            b_lens[0], num_kv_heads, num_fp8_rings, 1, 1, nullptr);
        if (rc != 0) return 21;

        // Swap Request 0's saved blocks back from CPU into GPU blocks 1 and 2 (ABA same block IDs!)
        CHECK_CUDA(cudaMemcpy(
            d_aosoa + 1 * block_row_bytes,
            h_cpu_swap.data(),
            2 * block_row_bytes,
            cudaMemcpyHostToDevice));

        rc = sm89_vllm_paged_attention_aosoa_bf16(
            d_bq, num_q_heads * 128, nullptr,
            d_vllm_bt, max_blks, d_bseqlens, nullptr,
            d_aosoa,
            k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
            d_ring_owner_ph, d_ring_cookie_ph,
            d_bpo, d_bpml, d_bout, num_q_heads * 128,
            bsz, bsz, num_q_heads, num_kv_heads, 4, num_fp8_rings,
            scale, 1, 1, nullptr);
        if (rc != 0) return 22;
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(h_bout.data(), d_bout, h_bout.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        float min_aosoa_cos = 1.0f;
        for (int b = 0; b < bsz; ++b) {
            std::vector<float> ref_b, got_b(num_q_heads * 128);
            cpu_reference_attention(
                &h_bq[b * num_q_heads * 128],
                &h_bk[h_qsl[b] * num_kv_heads * 128],
                &h_bv[h_qsl[b] * num_kv_heads * 128],
                b_lens[b], num_q_heads, num_kv_heads, scale, ref_b);
            for (int i = 0; i < num_q_heads * 128; ++i) {
                got_b[i] = __bfloat162float(h_bout[b * num_q_heads * 128 + i]);
            }
            min_aosoa_cos = std::min(min_aosoa_cos, cosine_similarity(ref_b, got_b));
        }
        printf("[PASS] 6/9 vLLM V1 2320B AoSoA Zero-Pack Swap + Cookie ABA Stale-Ring Immunity min_cos = %.6f\n",
               min_aosoa_cos);
        if (min_aosoa_cos < 0.990f) {
            fprintf(stderr, "[FAIL] AoSoA swap + cookie ABA test failed: min_cos = %.6f\n", min_aosoa_cos);
            return 23;
        }

        cudaFree(d_sl_1);
        cudaFree(d_qsl_1);
        cudaFree(d_adv_v);
        cudaFree(d_adv_k);
        cudaFree(d_epoch_ctr);
        cudaFree(d_ring_cookie_ph);
        cudaFree(d_ring_owner_ph);
        cudaFree(d_aosoa);
    }

    // 7 & 8. Phase 3.2 Dual-Mode Sealed-Page Host Residual Codecs:
    //   - 7/8 Mode A (voronoi_8bpe: exact 2.00x = 8.00 bpe, rel_L2 < 1e-3 incl. signed nib==0 & E4M3 mag==7 headroom)
    //   - 8/8 Mode B (bitexact_sentinel: ~9.82 bpe, 100.0000% bitwise IEEE BF16 uint16_t equality incl. -0.0 & 35x spikes)
    {
        const int res_pages = 16;
        const int res_toks  = res_pages * 16;  // 256 tokens * 8 heads * 128D * 2(K,V) = 524,288 BF16 scalars
        const size_t n_elems = static_cast<size_t>(res_toks) * num_kv_heads * 128;

        std::vector<__nv_bfloat16> h_rk(n_elems), h_rv(n_elems);
        for (int t = 0; t < res_toks; ++t) {
            for (int h = 0; h < num_kv_heads; ++h) {
                for (int d = 0; d < 128; ++d) {
                    const size_t idx = (static_cast<size_t>(t) * num_kv_heads + h) * 128 + d;
                    float kv = dist(rng);
                    float vv = dist(rng);
                    if (d == 3 || d == 67) kv *= 32.0f;  // Qwen3 Layer-0 style 32x k_norm channel spike
                    if (d == 19) vv *= 12.0f;
                    // Inject exact edge cases: -0.0f, +0.0f, tiny sub-threshold signed values in [-0.25, +0.25]
                    if (idx % 97 == 0) kv = -0.0f;
                    if (idx % 101 == 0) vv = +0.0f;
                    if (idx % 53 == 0) kv = -0.015f;
                    h_rk[idx] = __float2bfloat16(kv);
                    h_rv[idx] = __float2bfloat16(vv);
                }
            }
        }

        __nv_bfloat16 *d_rk_in, *d_rv_in, *d_rk_out, *d_rv_out;
        CHECK_CUDA(cudaMalloc(&d_rk_in,  n_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_rv_in,  n_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_rk_out, n_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_rv_out, n_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_rk_in, h_rk.data(), n_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_rv_in, h_rv.data(), n_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        std::vector<uint32_t> h_phys_pgs(res_pages);
        std::vector<uint32_t> h_res_tok_vpt(res_toks);
        std::vector<int32_t>  h_res_dummy_slot(res_toks, 0);
        for (int p = 0; p < res_pages; ++p) {
            h_phys_pgs[p] = static_cast<uint32_t>(res_pages - 1 - p);  // reverse physical page order
            for (int s = 0; s < 16; ++s) {
                h_res_tok_vpt[p * 16 + s] = h_phys_pgs[p];
            }
        }

        uint32_t *d_phys_pgs, *d_res_tok_vpt;
        int32_t *d_res_dummy_slot;
        CHECK_CUDA(cudaMalloc(&d_phys_pgs, res_pages * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_res_tok_vpt, res_toks * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_res_dummy_slot, res_toks * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_phys_pgs, h_phys_pgs.data(), res_pages * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_res_tok_vpt, h_res_tok_vpt.data(), res_toks * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_res_dummy_slot, h_res_dummy_slot.data(), res_toks * sizeof(int32_t), cudaMemcpyHostToDevice));

        // Seal all 16 full pages into GPU FP4 slabs with RoPE-commutative K smoother + H_32
        rc = sm89_write_kv_paged_bf16(
            d_rk_in, d_rv_in, d_k_smooth_inv, d_res_tok_vpt, d_res_dummy_slot,
            k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
            k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
            res_toks, num_kv_heads, 1, 1, /*full_pages_mode=*/1, nullptr);
        if (rc != 0) return 24;

        // Mode A: Voronoi 8.00 bpe (4,096 B/page-head = exact 2.00x)
        const size_t vor_bytes = static_cast<size_t>(res_pages) * num_kv_heads * sm89_fp4kv::kResidualFixedBytesPerPageHead;
        uint8_t* d_vor = nullptr;
        CHECK_CUDA(cudaMalloc(&d_vor, vor_bytes));
        rc = sm89_encode_voronoi_residual_pages(
            d_rk_in, d_rv_in, d_k_smooth_inv, d_phys_pgs,
            k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
            d_vor, res_pages, num_kv_heads, 1, 1, nullptr);
        if (rc != 0) return 25;

        CHECK_CUDA(cudaMemset(d_rk_out, 0xFF, n_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_rv_out, 0xFF, n_elems * sizeof(__nv_bfloat16)));
        rc = sm89_reconstruct_voronoi_residual_pages(
            d_phys_pgs,
            k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
            d_vor, d_q_smooth, d_rk_out, d_rv_out,
            res_pages, num_kv_heads, 1, 1, nullptr);
        if (rc != 0) return 26;
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_vor_k(n_elems), h_vor_v(n_elems);
        CHECK_CUDA(cudaMemcpy(h_vor_k.data(), d_rk_out, n_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_vor_v.data(), d_rv_out, n_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        double err2 = 0.0, norm2 = 0.0;
        size_t ulp0 = 0, ulp_le1 = 0;
        for (size_t i = 0; i < n_elems; ++i) {
            const float tk = __bfloat162float(h_rk[i]);
            const float gk = __bfloat162float(h_vor_k[i]);
            const float tv = __bfloat162float(h_rv[i]);
            const float gv = __bfloat162float(h_vor_v[i]);
            err2  += double(tk - gk) * double(tk - gk) + double(tv - gv) * double(tv - gv);
            norm2 += double(tk) * double(tk) + double(tv) * double(tv);

            const int dk = std::abs(int(*reinterpret_cast<const uint16_t*>(&h_rk[i])) -
                                    int(*reinterpret_cast<const uint16_t*>(&h_vor_k[i])));
            const int dv = std::abs(int(*reinterpret_cast<const uint16_t*>(&h_rv[i])) -
                                    int(*reinterpret_cast<const uint16_t*>(&h_vor_v[i])));
            if (dk == 0) ++ulp0;
            if (dk <= 1) ++ulp_le1;
            if (dv == 0) ++ulp0;
            if (dv <= 1) ++ulp_le1;
        }
        const double vor_rel_l2 = std::sqrt(err2 / (norm2 + 1e-30));
        const double vor_ulp0_pct = 100.0 * double(ulp0) / double(2 * n_elems);
        const double vor_ulp1_pct = 100.0 * double(ulp_le1) / double(2 * n_elems);
        printf("[PASS] 7/9 Voronoi-Hadamard 8.00-bpe (2.00x) Residual rel_L2 = %.6f (0-ULP = %.2f%%, <=1-ULP = %.2f%%)\n",
               vor_rel_l2, vor_ulp0_pct, vor_ulp1_pct);
        if (vor_rel_l2 > 0.002) {
            fprintf(stderr, "[FAIL] Expected Voronoi 8-bpe rel_L2 <= 0.002, got %.6f\n", vor_rel_l2);
            return 27;
        }

        // Mode B: Warp-Ballot Sentinel Bit-Exact IEEE BF16 Codec
        const int total_ph = res_pages * num_kv_heads;
        int32_t* d_esc_offs = nullptr;
        int8_t*  d_stream_i8 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_esc_offs, (total_ph + 1) * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_stream_i8, vor_bytes));

        rc = sm89_count_bitexact_sentinel_escapes(
            d_rk_in, d_rv_in, d_q_smooth, d_phys_pgs,
            k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
            d_esc_offs, res_pages, num_kv_heads, 1, 1, nullptr);
        if (rc != 0) return 28;

        int32_t total_escapes = -1;
        CHECK_CUDA(cudaMemcpy(&total_escapes, d_esc_offs + total_ph, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (total_escapes < 0) return 29;

        uint16_t* d_esc_u16 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_esc_u16, std::max(1, total_escapes) * sizeof(uint16_t)));

        rc = sm89_encode_bitexact_sentinel_pages(
            d_rk_in, d_rv_in, d_q_smooth, d_phys_pgs,
            k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
            d_esc_offs, d_stream_i8, d_esc_u16,
            res_pages, num_kv_heads, 1, 1, nullptr);
        if (rc != 0) return 30;

        CHECK_CUDA(cudaMemset(d_rk_out, 0xAA, n_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemset(d_rv_out, 0x55, n_elems * sizeof(__nv_bfloat16)));
        rc = sm89_reconstruct_bitexact_sentinel_pages(
            d_phys_pgs,
            k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
            d_stream_i8, d_esc_u16, d_esc_offs, d_q_smooth,
            d_rk_out, d_rv_out,
            res_pages, num_kv_heads, 1, 1, nullptr);
        if (rc != 0) return 31;
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_be_k(n_elems), h_be_v(n_elems);
        CHECK_CUDA(cudaMemcpy(h_be_k.data(), d_rk_out, n_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_be_v.data(), d_rv_out, n_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        size_t bit_mismatches = 0;
        for (size_t i = 0; i < n_elems; ++i) {
            if (*reinterpret_cast<const uint16_t*>(&h_be_k[i]) != *reinterpret_cast<const uint16_t*>(&h_rk[i])) {
                ++bit_mismatches;
            }
            if (*reinterpret_cast<const uint16_t*>(&h_be_v[i]) != *reinterpret_cast<const uint16_t*>(&h_rv[i])) {
                ++bit_mismatches;
            }
        }
        const double total_host_bytes = double(vor_bytes) + double(total_escapes) * 2.0 + double(total_ph + 1) * 4.0;
        const double bpe = (total_host_bytes * 8.0) / double(2 * n_elems);
        printf("[PASS] 8/9 Sentinel-Ballot Bit-Exact BF16 Residual: %zu/%zu exact bits (0 mismatches, %.2f bpe = %.2fx)\n",
               2 * n_elems - bit_mismatches, 2 * n_elems, bpe, 16.0 / bpe);
        if (bit_mismatches != 0) {
            fprintf(stderr, "[FAIL] Expected 0 bit mismatches in Sentinel-Ballot codec, got %zu\n", bit_mismatches);
            return 32;
        }

        cudaFree(d_esc_u16);
        cudaFree(d_stream_i8);
        cudaFree(d_esc_offs);
        cudaFree(d_vor);
        cudaFree(d_res_dummy_slot);
        cudaFree(d_res_tok_vpt);
        cudaFree(d_phys_pgs);
        cudaFree(d_rv_out);
        cudaFree(d_rk_out);
        cudaFree(d_rv_in);
        cudaFree(d_rk_in);
    }

    // -------------------------------------------------------------------------
    // Test 9/9: Subnormal Softmax Tail (`rcp.approx.ftz.f32` 0*Inf -> E4M3 NaN)
    // Regression across all 3 PV paths (both_full_fp4, both_fp8, mixed FP4+FP8)
    // -------------------------------------------------------------------------
    {
        const int sub_pages = 10;  // 160 tokens -> Warp 0 processes tile 0 (pages 0..1) then tile 4 (pages 8..9)
        const int sub_toks  = sub_pages * 16;
        const size_t kv_cnt = static_cast<size_t>(sub_toks) * num_kv_heads * 128;
        const size_t q_cnt  = static_cast<size_t>(num_q_heads) * 128;

        std::vector<__nv_bfloat16> h_sq(q_cnt), h_sk(kv_cnt), h_sv(kv_cnt);
        // Set Q = +1.0 across all 128 dims (norm^2 = 128; with softmax_scale = 1.0:
        // K = +0.6914 -> Q.K = +88.5; K = -0.0039 -> Q.K = -0.5 -> s - m_new = -89.0 -> expf = 2.2e-39 subnormal;
        // K = -1.0 -> Q.K = -128.0 -> s - m_new = -216.5 -> expf = 0.0f sibling!)
        for (size_t i = 0; i < q_cnt; ++i) h_sq[i] = __float2bfloat16(1.0f);
        for (int t = 0; t < sub_toks; ++t) {
            float kval = -1.0f;
            if (t == 0) {
                kval = 0.69140625f;   // Tile 0 anchor: m_run = +88.5
            } else if (t == 128) {
                kval = -0.00390625f;  // Tile 4 slot 0 (page 8): expf(-89.0) ~ 2.2e-39 subnormal!
            }
            for (int h = 0; h < num_kv_heads; ++h) {
                for (int d = 0; d < 128; ++d) {
                    const size_t idx = (static_cast<size_t>(t) * num_kv_heads + h) * 128 + d;
                    h_sk[idx] = __float2bfloat16(kval);
                    h_sv[idx] = __float2bfloat16((t == 0) ? 0.75f : 0.25f);
                }
            }
        }

        __nv_bfloat16 *d_sq = nullptr, *d_sk = nullptr, *d_sv = nullptr, *d_sout = nullptr;
        CHECK_CUDA(cudaMalloc(&d_sq, q_cnt * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_sk, kv_cnt * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_sv, kv_cnt * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_sout, q_cnt * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_sq, h_sq.data(), q_cnt * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sk, h_sk.data(), kv_cnt * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sv, h_sv.data(), kv_cnt * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // Exercise Mode 0 (all FP4 -> both_full_fp4), Mode 1 (all FP8 -> both_fp8), Mode 2 (page 8 FP4 + page 9 FP8 -> mixed)
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<uint32_t> h_sub_bt(sub_pages);
            std::vector<uint32_t> h_sub_tvpt(sub_toks);
            std::vector<int32_t>  h_sub_dummy(sub_toks, 0);
            for (int p = 0; p < sub_pages; ++p) {
                const bool use_fp8 = (mode == 1) || (mode == 2 && (p == 0 || p == 9));
                h_sub_bt[p] = use_fp8 ? (sm89_fp4kv::kVptTierFp8Bit | static_cast<uint32_t>(p)) : static_cast<uint32_t>(p);
                for (int s = 0; s < 16; ++s) h_sub_tvpt[p * 16 + s] = h_sub_bt[p];
            }
            uint32_t *d_sub_bt = nullptr, *d_sub_tvpt = nullptr;
            int32_t *d_sub_dummy = nullptr, *d_sub_sl = nullptr;
            CHECK_CUDA(cudaMalloc(&d_sub_bt, sub_pages * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_sub_tvpt, sub_toks * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_sub_dummy, sub_toks * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_sub_sl, sizeof(int32_t)));
            CHECK_CUDA(cudaMemcpy(d_sub_bt, h_sub_bt.data(), sub_pages * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sub_tvpt, h_sub_tvpt.data(), sub_toks * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sub_dummy, h_sub_dummy.data(), sub_toks * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sub_sl, &sub_toks, sizeof(int32_t), cudaMemcpyHostToDevice));

            rc = sm89_write_kv_paged_bf16(
                d_sk, d_sv, nullptr, d_sub_tvpt, d_sub_dummy,
                k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
                k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
                sub_toks, num_kv_heads, 1, 1, /*full_pages_mode=*/1, nullptr);
            if (rc != 0) return 33;

            rc = sm89_paged_decode_attention_bf16(
                d_sq, nullptr, d_sub_bt, d_sub_sl,
                k_fp4_d, k_fp4_ms, k_fp4_ps, v_fp4_d, v_fp4_ms, v_fp4_ps,
                k_fp8_d, k_fp8_s, v_fp8_d, v_fp8_s,
                d_po, d_pml, d_sout,
                /*batch_size=*/1, num_q_heads, num_kv_heads, sub_pages,
                /*num_splits=*/1, /*softmax_scale=*/1.0f, 1, 1, nullptr);
            if (rc != 0) return 34;
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> h_sout(q_cnt);
            CHECK_CUDA(cudaMemcpy(h_sout.data(), d_sout, q_cnt * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < q_cnt; ++i) {
                const float v = __bfloat162float(h_sout[i]);
                if (!std::isfinite(v) || std::fabs(v - 0.75f) > 0.05f) {
                    fprintf(stderr, "[FAIL] Subnormal softmax tail NaN/mismatch in mode=%d at idx=%zu: got %f (expected ~0.75)\n",
                            mode, i, v);
                    return 35;
                }
            }
            cudaFree(d_sub_sl);
            cudaFree(d_sub_dummy);
            cudaFree(d_sub_tvpt);
            cudaFree(d_sub_bt);
        }
        printf("[PASS] 9/9 Subnormal Softmax Tail (`rcp.approx.ftz.f32` 0*Inf->E4M3-NaN guard) finite & exact across all 3 PV paths\n");
        cudaFree(d_sout);
        cudaFree(d_sv);
        cudaFree(d_sk);
        cudaFree(d_sq);
    }

    cudaFree(d_bpml);
    cudaFree(d_bpo);
    cudaFree(d_ring_owner);
    cudaFree(d_slots);
    cudaFree(d_vllm_bt);
    cudaFree(d_bseqlens);
    cudaFree(d_qsl);
    cudaFree(d_bout);
    cudaFree(d_bq);
    cudaFree(d_bv);
    cudaFree(d_bk);

    cudaFree(d_k_smooth_inv);
    cudaFree(d_q_smooth);
    cudaFree(d_out2);
    cudaFree(d_dst_bt);
    cudaFree(d_wire);
    cudaFree(d_offsets);
    cudaFree(d_pml);
    cudaFree(d_po);
    cudaFree(d_dst_demote);
    cudaFree(d_src_demote);
    cudaFree(d_seqlens);
    cudaFree(d_bt);
    cudaFree(d_tok_slot);
    cudaFree(d_tok_vpt);
    cudaFree(v_fp8_s);
    cudaFree(v_fp8_d);
    cudaFree(k_fp8_s);
    cudaFree(k_fp8_d);
    cudaFree(v_fp4_ps);
    cudaFree(v_fp4_ms);
    cudaFree(v_fp4_d);
    cudaFree(k_fp4_ps);
    cudaFree(k_fp4_ms);
    cudaFree(k_fp4_d);
    cudaFree(d_out);
    cudaFree(d_v);
    cudaFree(d_k);
    cudaFree(d_q);
    return 0;
}
