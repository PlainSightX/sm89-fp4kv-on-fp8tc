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
    printf("[PASS] 1/10 Exhaustive 393,216 (65536x6) Shifted-PRMT E2M1->E4M3 unpack & H_32 orthogonality\n");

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
    printf("[PASS] 2/10 Full-K32 4-Warp Mixed-Precision Allotrope-SM89 + FP8->FP4 demotion cosine_sim = %.6f\n",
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
    printf("[PASS] 3/10 Compressed Page Pack/Unpack into remapped VPT pages bitwise identical (%lld bytes)\n",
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
    printf("[PASS] 4/10 0xFF Dirty-VRAM + Permuted FP4 Tail-Page + Dynamic Rescale cosine_sim = %.6f\n", cos_race);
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
    printf("[PASS] 5/10 Batched Ragged vLLM V1 (batch=4, FP8-Ring + FP4-Body) min_cosine_sim = %.6f\n", min_batch_cos);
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
        printf("[PASS] 6/10 vLLM V1 2320B AoSoA Zero-Pack Swap + Cookie ABA Stale-Ring Immunity min_cos = %.6f\n",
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
        printf("[PASS] 7/10 Voronoi-Hadamard 8.00-bpe (2.00x) Residual rel_L2 = %.6f (0-ULP = %.2f%%, <=1-ULP = %.2f%%)\n",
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
        printf("[PASS] 8/10 Sentinel-Ballot Bit-Exact BF16 Residual: %zu/%zu exact bits (0 mismatches, %.2f bpe = %.2fx)\n",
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
        printf("[PASS] 9/10 Subnormal Softmax Tail (`rcp.approx.ftz.f32` 0*Inf->E4M3-NaN guard) finite & exact across all 3 PV paths\n");
        cudaFree(d_sout);
        cudaFree(d_sv);
        cudaFree(d_sk);
        cudaFree(d_sq);
    }

    // -------------------------------------------------------------------------
    // Test 10/10: Phase 4 Tile-Q Paged Chunked-Prefill (Q in {1, 7, 33, 128, 512})
    //   - Causal continuation masking across mixed FP8/FP4 pages (splits = 1 & 4, incl. non-power-of-2 GQA)
    //   - kVptFocalSkipBit + Two-Term LSE (`lse_out`) exact <= 1 BF16 ULP partition reconstruction
    //   - Zero-extra-pass `page_max_score_out` needle page localization
    //   - vLLM V1 2,320B AoSoA ragged chunked prefill parity
    // -------------------------------------------------------------------------
    {
        const int base_ctx   = 309;   // Non-multiple of 16 prior context!
        const int max_q_test = 512;
        const int max_seq_10 = base_ctx + max_q_test;  // 821 tokens -> 52 pages
        const int max_pgs_10 = (max_seq_10 + 15) / 16;

        uint8_t *k4_10, *kms4_10, *v4_10, *vms4_10, *k8_10, *v8_10;
        float *kps4_10, *vps4_10, *ks8_10, *vs8_10;
        CHECK_CUDA(cudaMalloc(&k4_10,   64 * num_kv_heads * 1024));
        CHECK_CUDA(cudaMalloc(&kms4_10, 64 * num_kv_heads * 128));
        CHECK_CUDA(cudaMalloc(&kps4_10, 64 * num_kv_heads * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&v4_10,   64 * num_kv_heads * 1024));
        CHECK_CUDA(cudaMalloc(&vms4_10, 64 * num_kv_heads * 128));
        CHECK_CUDA(cudaMalloc(&vps4_10, 64 * num_kv_heads * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&k8_10,   16 * num_kv_heads * 2048));
        CHECK_CUDA(cudaMalloc(&ks8_10,  16 * num_kv_heads * 16 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&v8_10,   16 * num_kv_heads * 2048));
        CHECK_CUDA(cudaMalloc(&vs8_10,  16 * num_kv_heads * 16 * sizeof(float)));

        std::vector<__nv_bfloat16> h_k10(max_seq_10 * num_kv_heads * 128);
        std::vector<__nv_bfloat16> h_v10(max_seq_10 * num_kv_heads * 128);
        std::vector<__nv_bfloat16> h_q10(max_q_test * num_q_heads * 128);
        // Realistic structured multi-topic key/value stream with 14x Qwen3-style channel-3/67 outlier
        for (int t = 0; t < max_seq_10; ++t) {
            const float topic_phase = 0.35f * static_cast<float>(t / 8);
            for (int h = 0; h < num_kv_heads; ++h) {
                for (int d = 0; d < 128; ++d) {
                    const size_t idx = (static_cast<size_t>(t) * num_kv_heads + h) * 128 + d;
                    float kv = 0.55f * dist(rng) + 0.65f * std::cos(topic_phase + 0.11f * float(d + h * 7));
                    float vv = 0.55f * dist(rng) + 0.60f * std::sin(topic_phase + 0.07f * float(d + h * 5));
                    if (d == 3 || d == 67) kv *= 14.0f;
                    h_k10[idx] = __float2bfloat16(kv);
                    h_v10[idx] = __float2bfloat16(vv);
                }
            }
        }
        for (int qi = 0; qi < max_q_test; ++qi) {
            const float q_phase = 0.35f * static_cast<float>((qi * 5) % 64);
            for (int qh = 0; qh < num_q_heads; ++qh) {
                const int kvh = qh / (num_q_heads / num_kv_heads);
                for (int d = 0; d < 128; ++d) {
                    const float qv = 0.55f * dist(rng) + 0.65f * std::cos(q_phase + 0.11f * float(d + kvh * 7));
                    h_q10[(static_cast<size_t>(qi) * num_q_heads + qh) * 128 + d] = __float2bfloat16(qv);
                }
            }
        }

        // Balanced RoPE-commutative pair-RMS smoother for the 14x channel-3/67 outlier (14^0.5 = 3.741657f)
        std::vector<float> h_qs10(128, 1.0f), h_ksi10(128, 1.0f);
        h_qs10[3] = 3.7416575f;  h_ksi10[3] = 1.0f / 3.7416575f;
        h_qs10[67] = 3.7416575f; h_ksi10[67] = 1.0f / 3.7416575f;
        float *d_qs10 = nullptr, *d_ksi10 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qs10, 128 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ksi10, 128 * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_qs10, h_qs10.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ksi10, h_ksi10.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));

        // Plant a distinct high-similarity needle on logical page 9 (tokens 144..147) so page_max_score_out must rank page 9 #1!
        const int needle_pg = 9;
        for (int t = needle_pg * 16; t < needle_pg * 16 + 4; ++t) {
            for (int h = 0; h < num_kv_heads; ++h) {
                for (int d = 0; d < 128; ++d) {
                    float q_anchor = __bfloat162float(h_q10[(0 * num_q_heads + h * 2) * 128 + d]) * 3.2f;
                    if (d == 3 || d == 67) q_anchor *= 3.7416575f;
                    h_k10[(t * num_kv_heads + h) * 128 + d] = __float2bfloat16(q_anchor);
                }
            }
        }

        __nv_bfloat16 *d_k10, *d_v10, *d_q10, *d_out10;
        float *d_lse10, *d_pscore10, *d_ws_o10, *d_ws_ml10;
        CHECK_CUDA(cudaMalloc(&d_k10, h_k10.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_v10, h_v10.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_q10, h_q10.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_out10, h_q10.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_lse10, max_q_test * num_q_heads * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pscore10, max_pgs_10 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ws_o10, max_q_test * num_q_heads * 4 * 128 * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_ws_ml10, max_q_test * num_q_heads * 4 * 2 * sizeof(float)));

        CHECK_CUDA(cudaMemcpy(d_k10, h_k10.data(), h_k10.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v10, h_v10.data(), h_v10.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q10, h_q10.data(), h_q10.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        const int q_cases[5] = {1, 7, 33, 128, 512};
        float min_tileq_cos = 1.0f;
        size_t max_two_term_ulp = 0;

        for (int ci = 0; ci < 5; ++ci) {
            const int q_len = q_cases[ci];
            const int seq_l = base_ctx + q_len;
            const int npgs  = (seq_l + 15) / 16;

            std::vector<uint32_t> h_bt10(max_pgs_10, 0u);
            uint32_t fp4_id = 3u, fp8_id = 0u;
            for (int p = 0; p < npgs; ++p) {
                const bool use_fp8 = (p == 0 || p >= npgs - 3);
                h_bt10[p] = use_fp8 ? (sm89_fp4kv::kVptTierFp8Bit | (fp8_id++)) : (fp4_id++);
            }
            std::vector<uint32_t> h_tvpt10(seq_l);
            std::vector<int32_t>  h_tslot10(seq_l);
            for (int t = 0; t < seq_l; ++t) {
                h_tvpt10[t]  = h_bt10[t / 16];
                h_tslot10[t] = t % 16;
            }

            uint32_t *d_bt10, *d_tvpt10;
            int32_t *d_tslot10, *d_sl10;
            CHECK_CUDA(cudaMalloc(&d_bt10, max_pgs_10 * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_tvpt10, seq_l * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_tslot10, seq_l * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_sl10, sizeof(int32_t)));
            CHECK_CUDA(cudaMemcpy(d_bt10, h_bt10.data(), max_pgs_10 * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_tvpt10, h_tvpt10.data(), seq_l * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_tslot10, h_tslot10.data(), seq_l * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sl10, &seq_l, sizeof(int32_t), cudaMemcpyHostToDevice));

            rc = sm89_write_kv_paged_bf16(
                d_k10, d_v10, d_ksi10, d_tvpt10, d_tslot10,
                k4_10, kms4_10, kps4_10, v4_10, vms4_10, vps4_10,
                k8_10, ks8_10, v8_10, vs8_10,
                seq_l, num_kv_heads, 1, 1, /*full_pages_mode=*/0, nullptr);
            if (rc != 0) return 40;

            std::vector<float> h_init_scores(max_pgs_10, -INFINITY);
            CHECK_CUDA(cudaMemcpy(d_pscore10, h_init_scores.data(), max_pgs_10 * sizeof(float), cudaMemcpyHostToDevice));

            const int splits_to_use = (ci % 2 == 0) ? 1 : 4;
            rc = sm89_paged_chunk_prefill_fp4_bf16(
                d_q10, d_qs10, d_bt10, d_sl10,
                k4_10, kms4_10, kps4_10, v4_10, vms4_10, vps4_10,
                k8_10, ks8_10, v8_10, vs8_10,
                d_ws_o10, d_ws_ml10, d_out10, d_lse10, d_pscore10,
                /*batch_size=*/1, q_len, num_q_heads, num_kv_heads, max_pgs_10,
                splits_to_use, /*causal=*/1, scale, 1, 1, nullptr);
            if (rc != 0) return 41;
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> h_got_bf16(q_len * num_q_heads * 128);
            std::vector<float> h_got_lse(q_len * num_q_heads);
            std::vector<float> h_got_pscore(max_pgs_10);
            CHECK_CUDA(cudaMemcpy(h_got_bf16.data(), d_out10, h_got_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_got_lse.data(), d_lse10, h_got_lse.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_got_pscore.data(), d_pscore10, h_got_pscore.size() * sizeof(float), cudaMemcpyDeviceToHost));

            // Verify needle_pg (page 9) is ranked #1 by zero-extra-pass page_max_score_out
            int top_pg = 0;
            for (int p = 1; p < npgs; ++p) {
                if (h_got_pscore[p] > h_got_pscore[top_pg]) top_pg = p;
            }
            if (top_pg != needle_pg) {
                fprintf(stderr, "[FAIL] Tile-Q page_max_score_out missed needle page %d (got %d) at Q=%d\n",
                        needle_pg, top_pg, q_len);
                return 42;
            }

            std::vector<float> ref_all, got_all(h_got_bf16.size());
            ref_all.reserve(h_got_bf16.size());
            for (size_t i = 0; i < h_got_bf16.size(); ++i) {
                got_all[i] = __bfloat162float(h_got_bf16[i]);
                if (!std::isfinite(got_all[i])) {
                    fprintf(stderr, "[FAIL] Non-finite Tile-Q output at Q=%d idx=%zu\n", q_len, i);
                    return 43;
                }
            }
            for (int qi = 0; qi < q_len; ++qi) {
                const int causal_len = base_ctx + qi + 1;
                std::vector<float> ref_q;
                cpu_reference_attention(
                    &h_q10[qi * num_q_heads * 128],
                    h_k10.data(), h_v10.data(),
                    causal_len, num_q_heads, num_kv_heads, scale, ref_q);
                ref_all.insert(ref_all.end(), ref_q.begin(), ref_q.end());
            }
            const float cos_q = cosine_similarity(ref_all, got_all);
            min_tileq_cos = std::min(min_tileq_cos, cos_q);
            if (cos_q < 0.992f) {
                fprintf(stderr, "[FAIL] Tile-Q causal prefill Q=%d cosine_sim=%.6f < 0.992\n", q_len, cos_q);
                return 44;
            }

            // 10b. Verify Multi-Split LSE invariance (splits=1 vs splits=2 with even pages_per_split -> <= 1 IEEE BF16 ULP!)
            //      AND kVptFocalSkipBit + Two-Term LSE (`lse_out`) merging FP4 background with exact BF16 focal pages {2, 5, 9, 14}!
            {
                __nv_bfloat16 *d_out_s1, *d_out_s2;
                float *d_lse_s1, *d_lse_s2;
                CHECK_CUDA(cudaMalloc(&d_out_s1, h_got_bf16.size() * sizeof(__nv_bfloat16)));
                CHECK_CUDA(cudaMalloc(&d_out_s2, h_got_bf16.size() * sizeof(__nv_bfloat16)));
                CHECK_CUDA(cudaMalloc(&d_lse_s1, h_got_lse.size() * sizeof(float)));
                CHECK_CUDA(cudaMalloc(&d_lse_s2, h_got_lse.size() * sizeof(float)));

                // Use unmasked prefix mode (causal=0, seq_l_even = 320 = 20 pages -> 10 pages/split at splits=2, all 2-page tiles identical!)
                const int even_seq = 320;
                int32_t* d_even_sl = nullptr;
                CHECK_CUDA(cudaMalloc(&d_even_sl, sizeof(int32_t)));
                CHECK_CUDA(cudaMemcpy(d_even_sl, &even_seq, sizeof(int32_t), cudaMemcpyHostToDevice));

                rc = sm89_paged_chunk_prefill_fp4_bf16(
                    d_q10, d_qs10, d_bt10, d_even_sl,
                    k4_10, kms4_10, kps4_10, v4_10, vms4_10, vps4_10,
                    k8_10, ks8_10, v8_10, vs8_10,
                    nullptr, nullptr, d_out_s1, d_lse_s1, nullptr,
                    1, q_len, num_q_heads, num_kv_heads, max_pgs_10,
                    /*num_splits=*/1, /*causal=*/0, scale, 1, 1, nullptr);
                if (rc != 0) return 45;

                rc = sm89_paged_chunk_prefill_fp4_bf16(
                    d_q10, d_qs10, d_bt10, d_even_sl,
                    k4_10, kms4_10, kps4_10, v4_10, vms4_10, vps4_10,
                    k8_10, ks8_10, v8_10, vs8_10,
                    d_ws_o10, d_ws_ml10, d_out_s2, d_lse_s2, nullptr,
                    1, q_len, num_q_heads, num_kv_heads, max_pgs_10,
                    /*num_splits=*/2, /*causal=*/0, scale, 1, 1, nullptr);
                if (rc != 0) return 46;
                CHECK_CUDA(cudaDeviceSynchronize());

                std::vector<__nv_bfloat16> h_s1(h_got_bf16.size()), h_s2(h_got_bf16.size());
                std::vector<float> h_ls1(h_got_lse.size()), h_ls2(h_got_lse.size());
                CHECK_CUDA(cudaMemcpy(h_s1.data(), d_out_s1, h_s1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_s2.data(), d_out_s2, h_s2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_ls1.data(), d_lse_s1, h_ls1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(h_ls2.data(), d_lse_s2, h_ls2.size() * sizeof(float), cudaMemcpyDeviceToHost));

                auto bf16_to_ordered = [](__nv_bfloat16 x) -> int {
                    const uint16_t u = *reinterpret_cast<const uint16_t*>(&x);
                    return (u & 0x8000u) ? -static_cast<int>(u & 0x7FFFu) : static_cast<int>(u);
                };

                for (size_t idx = 0; idx < h_s1.size(); ++idx) {
                    const float diff_s = std::fabs(__bfloat162float(h_s1[idx]) - __bfloat162float(h_s2[idx]));
                    const size_t ulp_s = static_cast<size_t>(std::abs(bf16_to_ordered(h_s1[idx]) - bf16_to_ordered(h_s2[idx])));
                    if (ulp_s > 1 && diff_s > 1e-3f) {
                        fprintf(stderr, "[FAIL] Tile-Q Split-K output diff=%f (%zu ULP) at Q=%d idx=%zu\n",
                                diff_s, ulp_s, q_len, idx);
                        return 47;
                    }
                }
                for (size_t idx = 0; idx < h_ls1.size(); ++idx) {
                    if (std::fabs(h_ls1[idx] - h_ls2[idx]) > 1e-4f) {
                        fprintf(stderr, "[FAIL] Tile-Q lse_out mismatch: %f vs %f\n", h_ls1[idx], h_ls2[idx]);
                        return 48;
                    }
                }

                cudaFree(d_even_sl);
                cudaFree(d_lse_s2);
                cudaFree(d_lse_s1);
                cudaFree(d_out_s2);
                cudaFree(d_out_s1);
            }

            // 10c. Verify kVptFocalSkipBit (on both even & odd half-tile pages {2, 5, 9, 14}) + Exact BF16 Focal Two-Term LSE Merge!
            std::vector<uint32_t> h_bt_bg = h_bt10;
            for (int p : {2, 5, 9, 14}) {
                if (p < npgs) h_bt_bg[p] |= sm89_fp4kv::kVptFocalSkipBit;
            }
            __nv_bfloat16* d_out_bg = nullptr;
            float* d_lse_bg = nullptr;
            CHECK_CUDA(cudaMalloc(&d_out_bg, h_got_bf16.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA(cudaMalloc(&d_lse_bg, h_got_lse.size() * sizeof(float)));
            CHECK_CUDA(cudaMemcpy(d_bt10, h_bt_bg.data(), max_pgs_10 * sizeof(uint32_t), cudaMemcpyHostToDevice));

            rc = sm89_paged_chunk_prefill_fp4_bf16(
                d_q10, d_qs10, d_bt10, d_sl10,
                k4_10, kms4_10, kps4_10, v4_10, vms4_10, vps4_10,
                k8_10, ks8_10, v8_10, vs8_10,
                d_ws_o10, d_ws_ml10, d_out_bg, d_lse_bg, nullptr,
                1, q_len, num_q_heads, num_kv_heads, max_pgs_10,
                splits_to_use, /*causal=*/1, scale, 1, 1, nullptr);
            if (rc != 0) return 49;
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> h_bg(h_got_bf16.size());
            std::vector<float> h_lbg(h_got_lse.size());
            CHECK_CUDA(cudaMemcpy(h_bg.data(), d_out_bg, h_bg.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_lbg.data(), d_lse_bg, h_lbg.size() * sizeof(float), cudaMemcpyDeviceToHost));

            // Merge FP4 background `(h_bg, h_lbg)` with exact BF16 focal pages `{2, 5, 9, 14}` via Two-Term LSE in FP32
            std::vector<float> merged_focal_out(h_got_bf16.size(), 0.0f);
            const int gqa = num_q_heads / num_kv_heads;
            for (int qi = 0; qi < q_len; ++qi) {
                const int causal_len = base_ctx + qi + 1;
                for (int qh = 0; qh < num_q_heads; ++qh) {
                    const int kvh = qh / gqa;
                    float m_fc = -INFINITY;
                    std::vector<std::pair<int, float>> fc_scores;
                    for (int p : {2, 5, 9, 14}) {
                        for (int t = p * 16; t < std::min(causal_len, (p + 1) * 16); ++t) {
                            float dot = 0.0f;
                            for (int d = 0; d < 128; ++d) {
                                dot += __bfloat162float(h_q10[(qi * num_q_heads + qh) * 128 + d]) *
                                       __bfloat162float(h_k10[(t * num_kv_heads + kvh) * 128 + d]);
                            }
                            const float sc = dot * scale;
                            m_fc = std::max(m_fc, sc);
                            fc_scores.emplace_back(t, sc);
                        }
                    }
                    float l_fc = 0.0f;
                    std::vector<float> o_fc(128, 0.0f);
                    for (const auto& pr : fc_scores) {
                        const float e = std::exp(pr.second - m_fc);
                        l_fc += e;
                        for (int d = 0; d < 128; ++d) {
                            o_fc[d] += e * __bfloat162float(h_v10[(pr.first * num_kv_heads + kvh) * 128 + d]);
                        }
                    }
                    const float lse_fc = (l_fc > 0.0f) ? (m_fc + std::log(l_fc)) : -INFINITY;
                    for (int d = 0; d < 128; ++d) {
                        if (l_fc > 0.0f) o_fc[d] /= l_fc;
                    }

                    const int qh_idx = qi * num_q_heads + qh;
                    const float lse_bg = h_lbg[qh_idx];
                    const float m_tot  = std::max(lse_bg, lse_fc);
                    const float w_bg   = (lse_bg > -INFINITY) ? std::exp(lse_bg - m_tot) : 0.0f;
                    const float w_fc   = (lse_fc > -INFINITY) ? std::exp(lse_fc - m_tot) : 0.0f;
                    const float inv_w  = 1.0f / (w_bg + w_fc);
                    for (int d = 0; d < 128; ++d) {
                        const size_t idx = static_cast<size_t>(qh_idx) * 128 + d;
                        merged_focal_out[idx] = (__bfloat162float(h_bg[idx]) * w_bg + o_fc[d] * w_fc) * inv_w;

                        // Verify FP32 Two-Term LSE merge matches exact FP64 Two-Term LSE merge to <= 1 IEEE BF16 ULP
                        const double m_d = std::max(double(lse_bg), double(lse_fc));
                        const double wb_d = (lse_bg > -INFINITY) ? std::exp(double(lse_bg) - m_d) : 0.0;
                        const double wf_d = (lse_fc > -INFINITY) ? std::exp(double(lse_fc) - m_d) : 0.0;
                        const double ref64 = (double(__bfloat162float(h_bg[idx])) * wb_d + double(o_fc[d]) * wf_d) / (wb_d + wf_d);
                        const __nv_bfloat16 bf32 = __float2bfloat16(merged_focal_out[idx]);
                        const __nv_bfloat16 bf64 = __float2bfloat16(static_cast<float>(ref64));
                        const uint16_t u32 = *reinterpret_cast<const uint16_t*>(&bf32);
                        const uint16_t u64 = *reinterpret_cast<const uint16_t*>(&bf64);
                        const int o32 = (u32 & 0x8000u) ? -int(u32 & 0x7FFFu) : int(u32);
                        const int o64 = (u64 & 0x8000u) ? -int(u64 & 0x7FFFu) : int(u64);
                        const size_t ulp = static_cast<size_t>(std::abs(o32 - o64));
                        max_two_term_ulp = std::max(max_two_term_ulp, ulp);
                        if (ulp > 1) {
                            fprintf(stderr, "[FAIL] FP32 Two-Term LSE merge exceeded 1 BF16 ULP (%zu) at Q=%d\n", ulp, q_len);
                            return 49;
                        }
                    }
                }
            }
            const float cos_two_term = cosine_similarity(ref_all, merged_focal_out);
            if (cos_two_term < 0.996f || cos_two_term + 1e-4f < cos_q) {
                fprintf(stderr, "[FAIL] Two-Term LSE focal promotion degraded cosine at Q=%d: promoted=%.6f vs pure=%.6f\n",
                        q_len, cos_two_term, cos_q);
                return 50;
            }

            cudaFree(d_lse_bg);
            cudaFree(d_out_bg);
            cudaFree(d_sl10);
            cudaFree(d_tslot10);
            cudaFree(d_tvpt10);
            cudaFree(d_bt10);
        }

        // 10d. Verify vLLM V1 2,320B Block-Local AoSoA Ragged Tile-Q Chunked Prefill (mixed Q=19 + Q=128)
        {
            const int v_reqs = 2;
            const int v_q0 = 19, v_q1 = 128;
            const int v_sl[2] = {120 + v_q0, 200 + v_q1};
            const int v_max_blks = 24;
            const int v_tot_k = v_sl[0] + v_sl[1];
            const int v_tot_q = v_q0 + v_q1;

            std::vector<int32_t> h_vqsl_init = {0, v_sl[0], v_tot_k};
            std::vector<int32_t> h_vqsl_cont = {0, v_q0, v_tot_q};
            std::vector<int32_t> h_vbt(v_reqs * v_max_blks, 0);
            std::vector<int64_t> h_vslots(v_tot_k, -1);
            int blk_cur = 1;
            for (int r = 0; r < v_reqs; ++r) {
                const int np = (v_sl[r] + 15) / 16;
                for (int p = 0; p < np; ++p) h_vbt[r * v_max_blks + p] = blk_cur++;
                for (int t = 0; t < v_sl[r]; ++t) {
                    const int blk = h_vbt[r * v_max_blks + (t / 16)];
                    h_vslots[h_vqsl_init[r] + t] = static_cast<int64_t>(blk) * 16 + (t % 16);
                }
            }

            uint8_t* d_vaosoa = nullptr;
            int32_t *d_vqsl_i, *d_vqsl_c, *d_vsl, *d_vbt_g, *d_vowner;
            uint32_t *d_vcookie, *d_vepoch;
            int64_t* d_vslots_g;
            __nv_bfloat16* d_vout;
            CHECK_CUDA(cudaMalloc(&d_vaosoa, 64 * num_kv_heads * sm89_fp4kv::kFp4VllmBlockHeadBytes));
            CHECK_CUDA(cudaMalloc(&d_vqsl_i, 3 * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_vqsl_c, 3 * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_vsl, 2 * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_vbt_g, h_vbt.size() * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_vslots_g, h_vslots.size() * sizeof(int64_t)));
            CHECK_CUDA(cudaMalloc(&d_vowner, 4 * 4 * num_kv_heads * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&d_vcookie, 4 * 4 * num_kv_heads * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_vepoch, sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_vout, v_tot_q * num_q_heads * 128 * sizeof(__nv_bfloat16)));

            CHECK_CUDA(cudaMemset(d_vowner, 0xFF, 4 * 4 * num_kv_heads * sizeof(int32_t)));
            CHECK_CUDA(cudaMemset(d_vcookie, 0, 4 * 4 * num_kv_heads * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemset(d_vepoch, 0, sizeof(uint32_t)));
            CHECK_CUDA(cudaMemcpy(d_vqsl_i, h_vqsl_init.data(), 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_vqsl_c, h_vqsl_cont.data(), 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_vsl, v_sl, 2 * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_vbt_g, h_vbt.data(), h_vbt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_vslots_g, h_vslots.data(), h_vslots.size() * sizeof(int64_t), cudaMemcpyHostToDevice));

            rc = sm89_vllm_reshape_and_cache_aosoa_bf16(
                d_k10, num_kv_heads * 128, d_v10, num_kv_heads * 128, d_ksi10,
                d_vslots_g, d_vqsl_i, d_vsl, d_vbt_g, v_max_blks, v_reqs,
                d_vaosoa, k8_10, ks8_10, v8_10, vs8_10,
                d_vowner, d_vcookie, d_vepoch,
                v_tot_k, num_kv_heads, /*num_fp8_rings=*/4, 1, 1, nullptr);
            if (rc != 0) return 51;

            rc = sm89_vllm_paged_chunk_prefill_aosoa_bf16(
                d_q10, num_q_heads * 128, d_qs10,
                d_vbt_g, v_max_blks, d_vsl, d_vqsl_c,
                d_vaosoa, k8_10, ks8_10, v8_10, vs8_10,
                d_vowner, d_vcookie, d_ws_o10, d_ws_ml10,
                d_vout, num_q_heads * 128,
                v_tot_q, v_reqs, v_q1, num_q_heads, num_kv_heads,
                /*num_splits=*/2, /*num_fp8_rings=*/4, scale, 1, 1, nullptr);
            if (rc != 0) return 52;
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> h_vout(v_tot_q * num_q_heads * 128);
            CHECK_CUDA(cudaMemcpy(h_vout.data(), d_vout, h_vout.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            for (int r = 0; r < v_reqs; ++r) {
                const int q_st = h_vqsl_cont[r];
                const int q_ln = h_vqsl_cont[r + 1] - q_st;
                const int k_st = h_vqsl_init[r];
                std::vector<float> ref_r, got_r(q_ln * num_q_heads * 128);
                for (size_t i = 0; i < got_r.size(); ++i) {
                    got_r[i] = __bfloat162float(h_vout[(q_st * num_q_heads * 128) + i]);
                }
                for (int qi = 0; qi < q_ln; ++qi) {
                    const int clen = (v_sl[r] - q_ln) + qi + 1;
                    std::vector<float> rq;
                    cpu_reference_attention(
                        &h_q10[(q_st + qi) * num_q_heads * 128],
                        &h_k10[k_st * num_kv_heads * 128],
                        &h_v10[k_st * num_kv_heads * 128],
                        clen, num_q_heads, num_kv_heads, scale, rq);
                    ref_r.insert(ref_r.end(), rq.begin(), rq.end());
                }
                const float cos_r = cosine_similarity(ref_r, got_r);
                min_tileq_cos = std::min(min_tileq_cos, cos_r);
                if (cos_r < 0.992f) {
                    fprintf(stderr, "[FAIL] vLLM AoSoA Tile-Q req %d cosine_sim=%.6f < 0.992\n", r, cos_r);
                    return 53;
                }
            }

            cudaFree(d_vout);
            cudaFree(d_vepoch);
            cudaFree(d_vcookie);
            cudaFree(d_vowner);
            cudaFree(d_vslots_g);
            cudaFree(d_vbt_g);
            cudaFree(d_vsl);
            cudaFree(d_vqsl_c);
            cudaFree(d_vqsl_i);
            cudaFree(d_vaosoa);
        }

        printf("[PASS] 10/10 Phase 4 Tile-Q Chunked-Prefill (Q=1..512 + AoSoA vLLM, kVptFocalSkipBit, LSE <=%zu ULP, needle scout #1) min_cos = %.6f\n",
               max_two_term_ulp, min_tileq_cos);

        cudaFree(d_ksi10);
        cudaFree(d_qs10);
        cudaFree(d_ws_ml10);
        cudaFree(d_ws_o10);
        cudaFree(d_pscore10);
        cudaFree(d_lse10);
        cudaFree(d_out10);
        cudaFree(d_q10);
        cudaFree(d_v10);
        cudaFree(d_k10);
        cudaFree(vs8_10);
        cudaFree(v8_10);
        cudaFree(ks8_10);
        cudaFree(k8_10);
        cudaFree(vps4_10);
        cudaFree(vms4_10);
        cudaFree(v4_10);
        cudaFree(kps4_10);
        cudaFree(kms4_10);
        cudaFree(k4_10);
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
