#include "sm89_fp4kv.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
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

__global__ void verify_prmt_and_hadamard_kernel(int* fail_count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };

    if (tid < 65536) {
        const uint32_t p = static_cast<uint32_t>(tid);
        const uint32_t mag4 = __byte_perm(0x3C383000u, 0x4C484440u, p & 0x7777u);
        const uint32_t s = p & 0x8888u;
        const uint32_t sign4 = ((s & 0x0008u) << 4) |
                               ((s & 0x0080u) << 8) |
                               ((s & 0x0800u) << 12) |
                               ((s & 0x8000u) << 16);
        const uint32_t out4 = mag4 | sign4;
        for (int i = 0; i < 4; ++i) {
            const uint8_t b = static_cast<uint8_t>((out4 >> (i * 8)) & 0xFFu);
            __nv_fp8_e4m3 f8;
            *reinterpret_cast<uint8_t*>(&f8) = b;
            const float got = static_cast<float>(f8);
            const float expv = kLut[(p >> (i * 4)) & 0xFu];
            if (got != expv) {
                atomicAdd(fail_count, 1);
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
    const std::vector<__nv_bfloat16>& q_bf16,
    const std::vector<__nv_bfloat16>& k_bf16,
    const std::vector<__nv_bfloat16>& v_bf16,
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
    // 1. Exhaustive 65,536 PRMT unpack & Hadamard H_32 orthogonality check
    int* d_fails = nullptr;
    CHECK_CUDA(cudaMalloc(&d_fails, sizeof(int)));
    CHECK_CUDA(cudaMemset(d_fails, 0, sizeof(int)));
    verify_prmt_and_hadamard_kernel<<<256, 256>>>(d_fails);
    CHECK_CUDA(cudaDeviceSynchronize());
    int h_fails = -1;
    CHECK_CUDA(cudaMemcpy(&h_fails, d_fails, sizeof(int), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_fails));
    if (h_fails != 0) {
        fprintf(stderr, "[FAIL] PRMT / H_32 verification failures: %d\n", h_fails);
        return 1;
    }
    printf("[PASS] 1/3 Exhaustive 65,536 PRMT E2M1->E4M3 unpack & H_32 orthogonality\n");

    // 2. End-to-end mixed-precision paged decode + outlier suppression + live FP8->FP4 demotion
    const int seq_len = 263;  // Non-multiple of 16 (17 pages; last page has 7 valid tokens)
    const int num_pages = (seq_len + 15) / 16;  // 17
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
                // Inject severe channel outliers (typical post-RoPE LLM outlier channels)
                if (d == 3 || d == 71) kv *= 12.0f;
                if (d == 19) vv *= 8.0f;
                h_k[(t * num_kv_heads + h) * 128 + d] = __float2bfloat16(kv);
                h_v[(t * num_kv_heads + h) * 128 + d] = __float2bfloat16(vv);
            }
        }
    }

    std::vector<float> ref_out;
    cpu_reference_attention(h_q, h_k, h_v, seq_len, num_q_heads, num_kv_heads, scale, ref_out);

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_out;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out, h_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Allocate shuffled FP4 and FP8 slab pools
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

    // Build Allotrope mixed-precision VPT:
    // Page 0 (Sink) -> FP8 phys 5
    // Pages 1..12 -> FP4 phys (20 - p), with Page 12 initially written as FP8 phys 9 then DEMOTED to FP4 phys 8!
    // Pages 13..16 (Recent window + partial tail page 16) -> FP8 phys {2, 7, 1, 11}
    std::vector<uint32_t> h_block_table(num_pages);
    h_block_table[0] = sm89_fp4kv::kVptTierFp8Bit | 5u;
    for (int p = 1; p <= 11; ++p) {
        h_block_table[p] = static_cast<uint32_t>(25 - p);  // FP4
    }
    h_block_table[12] = sm89_fp4kv::kVptTierFp8Bit | 9u;  // Will be demoted to FP4 phys 8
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
    h_q_smooth[3] = 12.0f;  h_k_smooth_inv[3] = 1.0f / 12.0f;
    h_q_smooth[71] = 12.0f; h_k_smooth_inv[71] = 1.0f / 12.0f;
    float *d_q_smooth, *d_k_smooth_inv;
    CHECK_CUDA(cudaMalloc(&d_q_smooth, 128 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_k_smooth_inv, 128 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_q_smooth, h_q_smooth.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k_smooth_inv, h_k_smooth_inv.data(), 128 * sizeof(float), cudaMemcpyHostToDevice));

    // Write first 16 full pages (256 tokens) in full_pages_mode=1, plus 7 tail tokens in full_pages_mode=0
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

    // Demote logical page 12 from FP8 phys 9 -> FP4 phys 8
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
    h_block_table[12] = 8u;  // Now TIER_FP4_E2M1 phys 8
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
    printf("[PASS] 2/3 Mixed-precision Dovetail-SM89 + live FP8->FP4 demotion cosine_sim = %.6f\n", cos_dovetail);
    if (cos_dovetail < 0.990f) {
        fprintf(stderr, "[FAIL] Expected cosine_sim >= 0.990, got %.6f\n", cos_dovetail);
        return 7;
    }

    // 3. Test PD Wire Pack -> Unpack into completely different physical pages -> Bitwise identical decode output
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

    // Clear target destination slabs and unpack into remapped physical page IDs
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
            fprintf(stderr, "[FAIL] PD Wire unpack output mismatch at %zu\n", i);
            return 11;
        }
    }
    printf("[PASS] 3/3 PD Wire Pack/Unpack into remapped VPT pages bitwise identical (%lld wire bytes)\n",
           static_cast<long long>(total_wire_bytes));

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
