// mp31_qsa_paged_decode.mu — Direct Paged Sparse GQA Decode (Split-KV + Combine) for MTT S5000 (MP31).
// Supports BF16 (KV_MODE=0), FP8 E4M3FN (KV_MODE=1), and FP8 E5M2 (KV_MODE=2) KV pools directly
// without intermediate KV gather/pack materialization.
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float neg_inf_f32() {
    return __uint_as_float(0xff800000u);
}

// Branchless bit-exact FP8 E4M3FN byte -> float32 (no scale; 0x7F/0xFF -> NaN).
__device__ __forceinline__ float e4m3fn_u8_to_f32(uint8_t u) {
    const uint32_t s = (static_cast<uint32_t>(u) & 0x80u) << 24;
    const uint32_t body = static_cast<uint32_t>(u) & 0x7Fu;
    if (body == 0u) return __uint_as_float(s);
    if (body == 0x7Fu) return __uint_as_float(0x7FC00000u);
    const uint32_t exp = body >> 3;
    const uint32_t mant = body & 0x7u;
    if (exp == 0u) {
        const float mag = static_cast<float>(mant) * __uint_as_float(0x3b000000u);  // 2^-9
        return s ? -mag : mag;
    }
    return __uint_as_float(s | ((exp + 120u) << 23) | (mant << 20));
}

// Branchless IEEE FP8 E5M2 byte -> float32 (no scale; exp=31 -> Inf/NaN).
__device__ __forceinline__ float e5m2_u8_to_f32(uint8_t u) {
    const uint32_t exp = (static_cast<uint32_t>(u) >> 2) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(u) & 0x3u;
    const uint32_t sign = (static_cast<uint32_t>(u) & 0x80u) << 24;
    if (exp == 0u) {
        const float mag = static_cast<float>(mant) * __uint_as_float(0x37800000u);  // 2^-16
        return sign ? -mag : mag;
    }
    const uint32_t f32_exp = (exp == 31u) ? 0xFFu : (exp + 112u);
    return __uint_as_float(sign | (f32_exp << 23) | (mant << 21));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __mt_bfloat16 bf = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&bf);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

template <int GROUP_SIZE, int HEAD_DIM, int WARPS_PER_CTA, int KV_MODE>
__global__ void mp31_qsa_split_kv_kernel(
    const uint16_t* __restrict__ q,          // [B, H_q, D] bf16
    const void* __restrict__ k_cache,        // [slots, H_kv, D] bf16 or u8
    const void* __restrict__ v_cache,        // [slots, H_kv, D] bf16 or u8
    const int32_t* __restrict__ req_to_token,// [max_reqs, max_ctx]
    const int32_t* __restrict__ req_indices, // [B]
    const int32_t* __restrict__ topk_indices,// [B, topk]
    const int32_t* __restrict__ seq_lens,    // [B]
    float* __restrict__ partial_o,           // [B, H_kv, num_splits, GROUP_SIZE, D]
    float* __restrict__ partial_lse,         // [B, H_kv, num_splits, GROUP_SIZE]
    int topk,
    int num_kv_heads,
    int num_splits,
    int64_t q_stride_m,
    int64_t q_stride_h,
    int64_t k_stride_s,
    int64_t k_stride_h,
    int64_t v_stride_s,
    int64_t v_stride_h,
    int64_t req_stride_0,
    int64_t idx_stride_0,
    float log2e_scale) {
    const int split_id = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int b = blockIdx.z;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    constexpr int D_PER_LANE = HEAD_DIM / 32;  // 8 elements per lane

    const int seq_len = seq_lens[b];
    const int req_idx = req_indices[b];

    const int cols_per_split = (topk + num_splits - 1) / num_splits;
    const int c_start = split_id * cols_per_split;
    const int c_end = min(topk, c_start + cols_per_split);

    const int64_t split_base =
        (((static_cast<int64_t>(b) * num_kv_heads + kv_head) * num_splits + split_id) * GROUP_SIZE);

    if (c_start >= c_end || seq_len <= 0 || req_idx < 0) {
        if (tid < GROUP_SIZE) {
            partial_lse[split_base + tid] = neg_inf_f32();
        }
        return;
    }

    // Bank-conflict-free Q in SMEM: sh_q[h][d][lane]
    __shared__ float sh_q[GROUP_SIZE][D_PER_LANE][32];
    const int q_head_base = kv_head * GROUP_SIZE;
    const uint16_t* q_b_base = q + static_cast<int64_t>(b) * q_stride_m;
    for (int idx = tid; idx < (GROUP_SIZE * HEAD_DIM) / D_PER_LANE; idx += WARPS_PER_CTA * 32) {
        const int h = idx >> 5;
        const int l = idx & 31;
        const uint4 qv4 = *reinterpret_cast<const uint4*>(
            q_b_base + static_cast<int64_t>(q_head_base + h) * q_stride_h + l * D_PER_LANE);
        const uint32_t raw[4] = {qv4.x, qv4.y, qv4.z, qv4.w};
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            const float f0 = __uint_as_float((raw[d] & 0xFFFFu) << 16);
            const float f1 = __uint_as_float(raw[d] & 0xFFFF0000u);
            sh_q[h][d * 2 + 0][l] = f0 * log2e_scale;
            sh_q[h][d * 2 + 1][l] = f1 * log2e_scale;
        }
    }
    __syncthreads();

    float acc[GROUP_SIZE][D_PER_LANE];
    float m_val[GROUP_SIZE];
    float l_val[GROUP_SIZE];
#pragma unroll
    for (int h = 0; h < GROUP_SIZE; ++h) {
        m_val[h] = neg_inf_f32();
        l_val[h] = 0.0f;
#pragma unroll
        for (int d = 0; d < D_PER_LANE; ++d) {
            acc[h][d] = 0.0f;
        }
    }

    const int32_t* req_row = req_to_token + static_cast<int64_t>(req_idx) * req_stride_0;
    const int32_t* idx_row = topk_indices + static_cast<int64_t>(b) * idx_stride_0;

    for (int chunk_base = c_start + warp_id * 32; chunk_base < c_end; chunk_base += WARPS_PER_CTA * 32) {
        const int col = chunk_base + lane_id;
        int32_t slot = -1;
        if (col < c_end) {
            const int32_t pos = __ldg(idx_row + col);
            if (pos >= 0 && pos < seq_len) {
                slot = __ldg(req_row + pos);
            }
        }
        uint32_t valid_mask = (slot >= 0) ? (1u << lane_id) : 0u;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            valid_mask |= __shfl_xor_sync(0xffffffffu, valid_mask, off);
        }
        if (valid_mask == 0u) continue;

        while (valid_mask != 0u) {
            int slots_batch[4];
            int count = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (valid_mask != 0u) {
                    const int src_lane = __ffs(valid_mask) - 1;
                    valid_mask &= (valid_mask - 1u);
                    slots_batch[u] = __shfl_sync(0xffffffffu, slot, src_lane);
                    count++;
                } else {
                    slots_batch[u] = -1;
                }
            }

            float k_reg_arr[4][D_PER_LANE];
            float v_reg_arr[4][D_PER_LANE];

            if constexpr (KV_MODE == 0) {
                const uint16_t* k_bf16 = static_cast<const uint16_t*>(k_cache);
                const uint16_t* v_bf16 = static_cast<const uint16_t*>(v_cache);
                uint4 kv_u4[4];
                uint4 vv_u4[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u < count) {
                        const int32_t tok_slot = slots_batch[u];
                        kv_u4[u] = __ldg(reinterpret_cast<const uint4*>(
                            k_bf16 + static_cast<int64_t>(tok_slot) * k_stride_s + static_cast<int64_t>(kv_head) * k_stride_h + lane_id * D_PER_LANE));
                        vv_u4[u] = __ldg(reinterpret_cast<const uint4*>(
                            v_bf16 + static_cast<int64_t>(tok_slot) * v_stride_s + static_cast<int64_t>(kv_head) * v_stride_h + lane_id * D_PER_LANE));
                    }
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u >= count) break;
                    const uint32_t kr[4] = {kv_u4[u].x, kv_u4[u].y, kv_u4[u].z, kv_u4[u].w};
                    const uint32_t vr[4] = {vv_u4[u].x, vv_u4[u].y, vv_u4[u].z, vv_u4[u].w};
#pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        k_reg_arr[u][d * 2 + 0] = __uint_as_float((kr[d] & 0xFFFFu) << 16);
                        k_reg_arr[u][d * 2 + 1] = __uint_as_float(kr[d] & 0xFFFF0000u);
                        v_reg_arr[u][d * 2 + 0] = __uint_as_float((vr[d] & 0xFFFFu) << 16);
                        v_reg_arr[u][d * 2 + 1] = __uint_as_float(vr[d] & 0xFFFF0000u);
                    }
                }
            } else {
                const uint8_t* k_u8 = static_cast<const uint8_t*>(k_cache);
                const uint8_t* v_u8 = static_cast<const uint8_t*>(v_cache);
                uint2 kv_u2[4];
                uint2 vv_u2[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u < count) {
                        const int32_t tok_slot = slots_batch[u];
                        kv_u2[u] = __ldg(reinterpret_cast<const uint2*>(
                            k_u8 + static_cast<int64_t>(tok_slot) * k_stride_s + static_cast<int64_t>(kv_head) * k_stride_h + lane_id * D_PER_LANE));
                        vv_u2[u] = __ldg(reinterpret_cast<const uint2*>(
                            v_u8 + static_cast<int64_t>(tok_slot) * v_stride_s + static_cast<int64_t>(kv_head) * v_stride_h + lane_id * D_PER_LANE));
                    }
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u >= count) break;
                    const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kv_u2[u]);
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vv_u2[u]);
#pragma unroll
                    for (int d = 0; d < D_PER_LANE; ++d) {
                        if constexpr (KV_MODE == 1) {
                            k_reg_arr[u][d] = e4m3fn_u8_to_f32(kb[d]);
                            v_reg_arr[u][d] = e4m3fn_u8_to_f32(vb[d]);
                        } else {
                            k_reg_arr[u][d] = e5m2_u8_to_f32(kb[d]);
                            v_reg_arr[u][d] = e5m2_u8_to_f32(vb[d]);
                        }
                    }
                }
            }

#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (u >= count) break;
#pragma unroll
                for (int h = 0; h < GROUP_SIZE; ++h) {
                    float dot = 0.0f;
#pragma unroll
                    for (int d = 0; d < D_PER_LANE; ++d) {
                        dot = fmaf(sh_q[h][d][lane_id], k_reg_arr[u][d], dot);
                    }
                    const float score = warp_reduce_sum(dot);
                    const float next_m = fmaxf(m_val[h], score);
                    const float alpha = (m_val[h] == neg_inf_f32()) ? 0.0f : exp2f(m_val[h] - next_m);
                    const float p = exp2f(score - next_m);
                    l_val[h] = l_val[h] * alpha + p;
                    m_val[h] = next_m;
#pragma unroll
                    for (int d = 0; d < D_PER_LANE; ++d) {
                        acc[h][d] = fmaf(p, v_reg_arr[u][d], acc[h][d] * alpha);
                    }
                }
            }
        }
    }

    __shared__ int sh_any_valid;
    if (tid == 0) sh_any_valid = 0;
    __syncthreads();
    if (lane_id == 0) {
        bool warp_valid = false;
#pragma unroll
        for (int h = 0; h < GROUP_SIZE; ++h) {
            if (m_val[h] > neg_inf_f32()) warp_valid = true;
        }
        if (warp_valid) atomicOr(&sh_any_valid, 1);
    }
    __syncthreads();
    if (sh_any_valid == 0) {
        if (tid < GROUP_SIZE) {
            partial_lse[split_base + tid] = neg_inf_f32();
        }
        return;
    }

    if constexpr (WARPS_PER_CTA == 1) {
#pragma unroll
        for (int h = 0; h < GROUP_SIZE; ++h) {
            const float inv_l = (l_val[h] > 0.0f) ? (1.0f / l_val[h]) : 0.0f;
            float* dst_o = partial_o + (split_base + h) * HEAD_DIM;
#pragma unroll
            for (int d = 0; d < D_PER_LANE; ++d) {
                dst_o[lane_id * D_PER_LANE + d] = acc[h][d] * inv_l;
            }
            if (lane_id == 0) {
                partial_lse[split_base + h] =
                    (l_val[h] > 0.0f && m_val[h] > neg_inf_f32()) ? (m_val[h] + log2f(l_val[h])) : neg_inf_f32();
            }
        }
        return;
    }

    __shared__ float sh_m[WARPS_PER_CTA];
    __shared__ float sh_l[WARPS_PER_CTA];
    __shared__ float sh_o[WARPS_PER_CTA][HEAD_DIM];

    for (int h = 0; h < GROUP_SIZE; ++h) {
        if (lane_id == 0) {
            sh_m[warp_id] = m_val[h];
            sh_l[warp_id] = l_val[h];
        }
#pragma unroll
        for (int d = 0; d < D_PER_LANE; ++d) {
            sh_o[warp_id][lane_id * D_PER_LANE + d] = acc[h][d];
        }
        __syncthreads();

        if (warp_id == 0) {
            float m_max = neg_inf_f32();
#pragma unroll
            for (int w = 0; w < WARPS_PER_CTA; ++w) {
                m_max = fmaxf(m_max, sh_m[w]);
            }
            float l_tot = 0.0f;
            float w_scale[WARPS_PER_CTA];
#pragma unroll
            for (int w = 0; w < WARPS_PER_CTA; ++w) {
                const float mw = sh_m[w];
                const float sc = (mw == neg_inf_f32() || m_max == neg_inf_f32()) ? 0.0f : exp2f(mw - m_max);
                w_scale[w] = sc;
                l_tot += sh_l[w] * sc;
            }
            const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            float* dst_o = partial_o + (split_base + h) * HEAD_DIM;
#pragma unroll
            for (int d = 0; d < D_PER_LANE; ++d) {
                const int dim = lane_id * D_PER_LANE + d;
                float sum_o = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS_PER_CTA; ++w) {
                    sum_o += sh_o[w][dim] * w_scale[w];
                }
                dst_o[dim] = sum_o * inv_l;
            }
            if (lane_id == 0) {
                partial_lse[split_base + h] = (l_tot > 0.0f) ? (m_max + log2f(l_tot)) : neg_inf_f32();
            }
        }
        __syncthreads();
    }
}

template <int HEAD_DIM>
__global__ void mp31_qsa_combine_kernel(
    const float* __restrict__ partial_o,    // [B, H_kv, num_splits, GROUP_SIZE, D]
    const float* __restrict__ partial_lse,  // [B, H_kv, num_splits, GROUP_SIZE]
    uint16_t* __restrict__ out,             // [B, H_q, D] bf16
    int num_kv_heads,
    int group_size,
    int num_splits,
    int num_q_heads) {
    const int row_head = blockIdx.x;
    const int b = row_head / num_q_heads;
    const int qh = row_head % num_q_heads;
    const int kvh = qh / group_size;
    const int h = qh % group_size;
    const int d = threadIdx.x;
    if (d >= HEAD_DIM) return;

    float m_max = neg_inf_f32();
    const int64_t bk_base = (static_cast<int64_t>(b) * num_kv_heads + kvh) * num_splits;
    for (int s = 0; s < num_splits; ++s) {
        const float lse = __ldg(partial_lse + (bk_base + s) * group_size + h);
        m_max = fmaxf(m_max, lse);
    }

    if (m_max == neg_inf_f32()) {
        out[(static_cast<int64_t>(b) * num_q_heads + qh) * HEAD_DIM + d] = 0u;
        return;
    }

    float l_tot = 0.0f;
    float o_acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float lse = __ldg(partial_lse + (bk_base + s) * group_size + h);
        if (lse > neg_inf_f32()) {
            const float w = exp2f(lse - m_max);
            l_tot += w;
            const int64_t o_idx = (((bk_base + s) * group_size + h) * HEAD_DIM) + d;
            o_acc = fmaf(w, __ldg(partial_o + o_idx), o_acc);
        }
    }

    const float val = (l_tot > 0.0f) ? (o_acc / l_tot) : 0.0f;
    out[(static_cast<int64_t>(b) * num_q_heads + qh) * HEAD_DIM + d] = f32_to_bf16_bits(val);
}

template <int KV_MODE>
void launch_mp31_qsa_split_kv(
    dim3 grid,
    int warps_per_cta,
    musaStream_t stream,
    const uint16_t* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* req_to_token,
    const int32_t* req_indices,
    const int32_t* topk_indices,
    const int32_t* seq_lens,
    float* partial_o,
    float* partial_lse,
    int topk,
    int num_kv_heads,
    int num_splits,
    int64_t q_stride_m,
    int64_t q_stride_h,
    int64_t k_stride_s,
    int64_t k_stride_h,
    int64_t v_stride_s,
    int64_t v_stride_h,
    int64_t req_stride_0,
    int64_t idx_stride_0,
    float log2e_scale) {
    if (warps_per_cta == 1) {
        mp31_qsa_split_kv_kernel<8, 256, 1, KV_MODE><<<grid, dim3(32, 1, 1), 0, stream>>>(
            q, k_cache, v_cache, req_to_token, req_indices, topk_indices, seq_lens,
            partial_o, partial_lse, topk, num_kv_heads, num_splits,
            q_stride_m, q_stride_h, k_stride_s, k_stride_h, v_stride_s, v_stride_h,
            req_stride_0, idx_stride_0, log2e_scale);
    } else if (warps_per_cta == 2) {
        mp31_qsa_split_kv_kernel<8, 256, 2, KV_MODE><<<grid, dim3(64, 1, 1), 0, stream>>>(
            q, k_cache, v_cache, req_to_token, req_indices, topk_indices, seq_lens,
            partial_o, partial_lse, topk, num_kv_heads, num_splits,
            q_stride_m, q_stride_h, k_stride_s, k_stride_h, v_stride_s, v_stride_h,
            req_stride_0, idx_stride_0, log2e_scale);
    } else {
        mp31_qsa_split_kv_kernel<8, 256, 4, KV_MODE><<<grid, dim3(128, 1, 1), 0, stream>>>(
            q, k_cache, v_cache, req_to_token, req_indices, topk_indices, seq_lens,
            partial_o, partial_lse, topk, num_kv_heads, num_splits,
            q_stride_m, q_stride_h, k_stride_s, k_stride_h, v_stride_s, v_stride_h,
            req_stride_0, idx_stride_0, log2e_scale);
    }
}

}  // namespace

extern "C" int mp31_qsa_paged_decode(
    uintptr_t stream_,
    uintptr_t q_ptr,
    uintptr_t k_ptr,
    uintptr_t v_ptr,
    uintptr_t req_to_token,
    uintptr_t req_indices,
    uintptr_t topk_indices,
    uintptr_t seq_lens,
    uintptr_t partial_o,
    uintptr_t partial_lse,
    uintptr_t out_ptr,
    int B,
    int num_q_heads,
    int num_kv_heads,
    int topk,
    int num_splits,
    int64_t q_stride_m,
    int64_t q_stride_h,
    int64_t k_stride_s,
    int64_t k_stride_h,
    int64_t v_stride_s,
    int64_t v_stride_h,
    int64_t req_stride_0,
    int64_t idx_stride_0,
    float sm_scale,
    int warps_per_cta,
    int kv_mode) {
    if (B <= 0 || num_kv_heads <= 0 || topk <= 0 || num_splits <= 0) return -1;
    if (num_q_heads != num_kv_heads * 8) return -2;
    if ((q_stride_m & 7) != 0 || (q_stride_h & 7) != 0) return -3;
    if ((k_stride_s & 7) != 0 || (k_stride_h & 7) != 0 || (v_stride_s & 7) != 0 || (v_stride_h & 7) != 0) return -4;
    if (kv_mode < 0 || kv_mode > 2) return -5;
    if (warps_per_cta != 1 && warps_per_cta != 2 && warps_per_cta != 4) return -6;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_);
    const uint16_t* qp = reinterpret_cast<const uint16_t*>(q_ptr);
    const void* kp = reinterpret_cast<const void*>(k_ptr);
    const void* vp = reinterpret_cast<const void*>(v_ptr);
    const int32_t* r2t = reinterpret_cast<const int32_t*>(req_to_token);
    const int32_t* ridx = reinterpret_cast<const int32_t*>(req_indices);
    const int32_t* tidx = reinterpret_cast<const int32_t*>(topk_indices);
    const int32_t* slen = reinterpret_cast<const int32_t*>(seq_lens);
    float* po = reinterpret_cast<float*>(partial_o);
    float* pl = reinterpret_cast<float*>(partial_lse);
    uint16_t* op = reinterpret_cast<uint16_t*>(out_ptr);

    const float log2e_scale = sm_scale * 1.4426950408889634f;
    const dim3 grid(num_splits, num_kv_heads, B);

    if (kv_mode == 0) {
        launch_mp31_qsa_split_kv<0>(
            grid, warps_per_cta, stream,
            qp, kp, vp, r2t, ridx, tidx, slen, po, pl,
            topk, num_kv_heads, num_splits,
            q_stride_m, q_stride_h, k_stride_s, k_stride_h, v_stride_s, v_stride_h,
            req_stride_0, idx_stride_0, log2e_scale);
    } else if (kv_mode == 1) {
        launch_mp31_qsa_split_kv<1>(
            grid, warps_per_cta, stream,
            qp, kp, vp, r2t, ridx, tidx, slen, po, pl,
            topk, num_kv_heads, num_splits,
            q_stride_m, q_stride_h, k_stride_s, k_stride_h, v_stride_s, v_stride_h,
            req_stride_0, idx_stride_0, log2e_scale);
    } else {
        launch_mp31_qsa_split_kv<2>(
            grid, warps_per_cta, stream,
            qp, kp, vp, r2t, ridx, tidx, slen, po, pl,
            topk, num_kv_heads, num_splits,
            q_stride_m, q_stride_h, k_stride_s, k_stride_h, v_stride_s, v_stride_h,
            req_stride_0, idx_stride_0, log2e_scale);
    }

    mp31_qsa_combine_kernel<256><<<dim3(B * num_q_heads, 1, 1), dim3(256, 1, 1), 0, stream>>>(
        po, pl, op, num_kv_heads, 8, num_splits, num_q_heads);
    return 0;
}
