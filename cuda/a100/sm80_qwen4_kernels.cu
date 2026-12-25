// SM80 (NVIDIA A100) CUDA kernels for Qwen4-35B-A3B fast single-stream decode:
// 1. Barrier-free HyperConnection mix (down proj + SiLU + up proj + sigmoid + gated mean)
//    supporting both BF16 weights and per-channel E4M3FN FP8 weights.
// 2. Direct Paged Sparse GQA Attention (Split-KV + Combine) eliminating physical KV packing copies.

#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

// IEEE FP8 E4M3FN (byte) -> float32 (exact for all finite E4M3FN values including subnormals).
__device__ __forceinline__ float e4m3fn_u8_to_f32(uint8_t u) {
    uint32_t exp = (u >> 3) & 0xFu;
    uint32_t mant = u & 0x7u;
    uint32_t sign = static_cast<uint32_t>(u & 0x80u) << 24;
    if (exp == 0u) {
        float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return (u & 0x80u) ? -mag : mag;
    }
    uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(bits);
}

// IEEE FP8 E5M2 (byte) -> float32.
__device__ __forceinline__ float e5m2_u8_to_f32(uint8_t u) {
    uint32_t exp = (u >> 2) & 0x1Fu;
    uint32_t mant = u & 0x3u;
    uint32_t sign = static_cast<uint32_t>(u & 0x80u) << 24;
    if (exp == 0u) {
        float mag = static_cast<float>(mant) * (1.0f / 65536.0f);
        return (u & 0x80u) ? -mag : mag;
    }
    uint32_t bits = sign | ((exp == 31u ? 0xFFu : (exp + 112u)) << 23) | (mant << 21);
    return __uint_as_float(bits);
}

// ---------------------------------------------------------------------------
// 1. Barrier-free SM80 HyperConnection Mix (BF16 or FP8 E4M3FN weights)
//    grid for down: (R, M) or (R / 2, M) -> 128 * M CTAs (saturates 108 SMs, 0 grid barriers)
// ---------------------------------------------------------------------------

template <int THREADS, int ROWS_PER_CTA, bool IS_FP8>
__global__ void sm80_hc_down_kernel(
    const __nv_bfloat16* __restrict__ x_norm,   // [M, K]
    const void* __restrict__ w_down,            // [R, K] bf16 or uint8(e4m3)
    const float* __restrict__ w_down_scale,     // [R] or nullptr
    float* __restrict__ t_raw,                  // [M, R]
    int M,
    int R,
    int K) {
    // 1 CTA computes ROWS_PER_CTA output rows of w_down for 1 token row m.
    const int r_base = blockIdx.x * ROWS_PER_CTA;
    const int m = blockIdx.y;
    if (m >= M || r_base >= R) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    constexpr int NUM_WARPS = THREADS >> 5;

    const __nv_bfloat16* x_row = x_norm + static_cast<int64_t>(m) * K;
    float acc[ROWS_PER_CTA];
#pragma unroll
    for (int i = 0; i < ROWS_PER_CTA; ++i) acc[i] = 0.0f;

    if constexpr (!IS_FP8) {
        // Vectorized 128-bit load: 8 BF16 elements per thread per step.
        const int vec_k = K >> 3;
        const float4* x_vec = reinterpret_cast<const float4*>(x_row);
        const auto* w_base = reinterpret_cast<const __nv_bfloat16*>(w_down);
        for (int idx = threadIdx.x; idx < vec_k; idx += THREADS) {
            float4 xv4 = x_vec[idx];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv4);
            float xf[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 p = __bfloat1622float2(x2[j]);
                xf[j * 2] = p.x;
                xf[j * 2 + 1] = p.y;
            }
#pragma unroll
            for (int ri = 0; ri < ROWS_PER_CTA; ++ri) {
                int r = r_base + ri;
                if (r < R) {
                    const float4* w_vec = reinterpret_cast<const float4*>(w_base + static_cast<int64_t>(r) * K);
                    float4 wv4 = w_vec[idx];
                    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv4);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wp = __bfloat1622float2(w2[j]);
                        acc[ri] = fmaf(xf[j * 2], wp.x, acc[ri]);
                        acc[ri] = fmaf(xf[j * 2 + 1], wp.y, acc[ri]);
                    }
                }
            }
        }
    } else {
        // 8 FP8 elements per thread per step -> matches 1 x_vec float4 load (8 BF16) + 1 w_vec uint2 load (8 uint8).
        const int vec_k = K >> 3;
        const float4* x_vec = reinterpret_cast<const float4*>(x_row);
        const uint8_t* w_base = reinterpret_cast<const uint8_t*>(w_down);
        for (int idx = threadIdx.x; idx < vec_k; idx += THREADS) {
            float4 xv4 = x_vec[idx];
            const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv4);
            float xf[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 p = __bfloat1622float2(x2[j]);
                xf[j * 2] = p.x;
                xf[j * 2 + 1] = p.y;
            }
#pragma unroll
            for (int ri = 0; ri < ROWS_PER_CTA; ++ri) {
                int r = r_base + ri;
                if (r < R) {
                    const uint2* w_vec = reinterpret_cast<const uint2*>(w_base + static_cast<int64_t>(r) * K);
                    uint2 wv2 = w_vec[idx];
                    uint32_t u0 = wv2.x;
                    uint32_t u1 = wv2.y;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float wf0 = e4m3fn_u8_to_f32(static_cast<uint8_t>((u0 >> (j * 8)) & 0xFFu));
                        float wf1 = e4m3fn_u8_to_f32(static_cast<uint8_t>((u1 >> (j * 8)) & 0xFFu));
                        acc[ri] = fmaf(xf[j], wf0, acc[ri]);
                        acc[ri] = fmaf(xf[j + 4], wf1, acc[ri]);
                    }
                }
            }
        }
    }

    __shared__ float sh_reduce[ROWS_PER_CTA][NUM_WARPS];
#pragma unroll
    for (int ri = 0; ri < ROWS_PER_CTA; ++ri) {
        float wsum = warp_reduce_sum(acc[ri]);
        if (lane_id == 0) sh_reduce[ri][warp_id] = wsum;
    }
    __syncthreads();

    if (warp_id == 0) {
#pragma unroll
        for (int ri = 0; ri < ROWS_PER_CTA; ++ri) {
            int r = r_base + ri;
            if (r < R) {
                float val = (lane_id < NUM_WARPS) ? sh_reduce[ri][lane_id] : 0.0f;
#pragma unroll
                for (int off = NUM_WARPS >> 1; off > 0; off >>= 1) {
                    val += __shfl_xor_sync(0xffffffffu, val, off);
                }
                if (lane_id == 0) {
                    if constexpr (IS_FP8) {
                        if (w_down_scale != nullptr) {
                            val *= w_down_scale[r];
                        }
                    }
                    t_raw[static_cast<int64_t>(m) * R + r] = val;
                }
            }
        }
    }
}

template <int BLOCK_J, int WARPS_PER_CTA, int MAX_R, bool IS_FP8>
__global__ void sm80_hc_up_combine_kernel(
    const __nv_bfloat16* __restrict__ x_norm,  // [M, HC, HS]
    const float* __restrict__ t_raw,           // [M, R]
    const void* __restrict__ w_up,             // [HC * HS, R] bf16 or uint8(e4m3)
    const float* __restrict__ w_up_scale,      // [HC * HS] or nullptr
    __nv_bfloat16* __restrict__ out,           // [M, HS]
    int M,
    int HC,
    int HS,
    int R,
    float inv_hc) {
    const int j_base = blockIdx.x * BLOCK_J;
    const int m = blockIdx.y;
    if (m >= M || j_base >= HS) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    constexpr int TOTAL_THREADS = WARPS_PER_CTA * 32;

    __shared__ __nv_bfloat16 sh_t[MAX_R];
    const float* t_row = t_raw + static_cast<int64_t>(m) * R;
    for (int r = tid; r < R; r += TOTAL_THREADS) {
        float a = t_row[r] * inv_hc;
        float t = a / (1.0f + __expf(-a));
        sh_t[r] = __float2bfloat16(t);
    }
    __syncthreads();

    // Preload sh_t for this lane across R. For R=256 and 32 threads: each lane handles 8 elements = 1 float4 of BF16!
    const int r_per_lane = R >> 5;  // R / 32
    float t_reg[8];
    const float4* sh_t_vec = reinterpret_cast<const float4*>(sh_t);
    if (r_per_lane == 8) {
        float4 tv = sh_t_vec[lane_id];
        const __nv_bfloat162* t2 = reinterpret_cast<const __nv_bfloat162*>(&tv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 p = __bfloat1622float2(t2[k]);
            t_reg[k * 2] = p.x;
            t_reg[k * 2 + 1] = p.y;
        }
    } else {
        for (int k = 0; k < r_per_lane; ++k) {
            t_reg[k] = __bfloat162float(sh_t[lane_id + k * 32]);
        }
    }

    const int64_t xm_base = static_cast<int64_t>(m) * HC * HS;
    for (int dj = warp_id; dj < BLOCK_J; dj += WARPS_PER_CTA) {
        const int j = j_base + dj;
        if (j >= HS) continue;

        float out_sum = 0.0f;
        for (int h = 0; h < HC; ++h) {
            const int row_idx = h * HS + j;
            float partial = 0.0f;
            if (r_per_lane == 8) {
                if constexpr (!IS_FP8) {
                    const float4* w_vec = reinterpret_cast<const float4*>(
                        reinterpret_cast<const __nv_bfloat16*>(w_up) + static_cast<int64_t>(row_idx) * R);
                    float4 wv4 = w_vec[lane_id];
                    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv4);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float2 wp = __bfloat1622float2(w2[k]);
                        partial = fmaf(t_reg[k * 2], wp.x, partial);
                        partial = fmaf(t_reg[k * 2 + 1], wp.y, partial);
                    }
                } else {
                    const uint2* w_vec = reinterpret_cast<const uint2*>(
                        reinterpret_cast<const uint8_t*>(w_up) + static_cast<int64_t>(row_idx) * R);
                    uint2 wv2 = w_vec[lane_id];
                    uint32_t u0 = wv2.x;
                    uint32_t u1 = wv2.y;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float wf0 = e4m3fn_u8_to_f32(static_cast<uint8_t>((u0 >> (k * 8)) & 0xFFu));
                        float wf1 = e4m3fn_u8_to_f32(static_cast<uint8_t>((u1 >> (k * 8)) & 0xFFu));
                        partial = fmaf(t_reg[k], wf0, partial);
                        partial = fmaf(t_reg[k + 4], wf1, partial);
                    }
                }
            } else {
                for (int k = 0; k < r_per_lane; ++k) {
                    int r = lane_id + k * 32;
                    float wf;
                    if constexpr (!IS_FP8) {
                        wf = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(w_up)[static_cast<int64_t>(row_idx) * R + r]);
                    } else {
                        wf = e4m3fn_u8_to_f32(reinterpret_cast<const uint8_t*>(w_up)[static_cast<int64_t>(row_idx) * R + r]);
                    }
                    partial = fmaf(t_reg[k], wf, partial);
                }
            }

            float dot = warp_reduce_sum(partial);
            if (lane_id == 0) {
                if constexpr (IS_FP8) {
                    if (w_up_scale != nullptr) {
                        dot *= w_up_scale[row_idx];
                    }
                }
                float gate = 1.0f / (1.0f + __expf(-dot));
                float xg = __bfloat162float(x_norm[xm_base + static_cast<int64_t>(h) * HS + j]);
                out_sum += gate * xg;
            }
        }
        if (lane_id == 0) {
            out[static_cast<int64_t>(m) * HS + j] = __float2bfloat16(out_sum * inv_hc);
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Direct Paged Sparse GQA Attention (Split-KV + Combine) for Qwen4 SM80
//    GROUP_SIZE = 8, HEAD_DIM = 256, BF16/FP8 KV, coalesced vector warp loads.
//    KV_MODE: 0 = BF16, 1 = FP8 E4M3FN, 2 = FP8 E5M2.
// ---------------------------------------------------------------------------

template <int GROUP_SIZE, int HEAD_DIM, int WARPS_PER_CTA, int KV_MODE = 0, bool DIRECT_SLOTS = false>
__global__ void sm80_qsa_split_kv_kernel(
    const __nv_bfloat16* __restrict__ q,          // [B, H_q, D]
    const void* __restrict__ k_cache,             // [slots, H_kv, D] bf16 or uint8
    const void* __restrict__ v_cache,             // [slots, H_kv, D] bf16 or uint8
    const int32_t* __restrict__ req_to_token,     // [max_reqs, max_ctx]
    const int32_t* __restrict__ req_indices,      // [B]
    const int32_t* __restrict__ topk_indices,     // [B, topk]
    const int32_t* __restrict__ seq_lens,         // [B]
    float* __restrict__ partial_o,                // [B, H_kv, num_splits, GROUP_SIZE, D]
    float* __restrict__ partial_lse,              // [B, H_kv, num_splits, GROUP_SIZE]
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

    constexpr int D_PER_LANE = HEAD_DIM / 32;  // 8 BF16 = 1 float4

    const int seq_len = seq_lens[b];
    const int req_idx = req_indices[b];

    const int cols_per_split = (topk + num_splits - 1) / num_splits;
    const int c_start = split_id * cols_per_split;
    const int c_end = min(topk, c_start + cols_per_split);

    const int64_t split_base =
        (((static_cast<int64_t>(b) * num_kv_heads + kv_head) * num_splits + split_id) * GROUP_SIZE);

    if (c_start >= c_end || seq_len <= 0) {
        if (tid < GROUP_SIZE) {
            partial_lse[split_base + tid] = -CUDART_INF_F;
        }
        return;
    }

    // Bank-conflict-free Q in SMEM: sh_q[h][d][lane] gives 32 distinct banks per warp!
    __shared__ float sh_q[GROUP_SIZE][D_PER_LANE][32];
    const int q_head_base = kv_head * GROUP_SIZE;
    const __nv_bfloat16* q_b_base = q + static_cast<int64_t>(b) * q_stride_m;
    for (int idx = tid; idx < (GROUP_SIZE * HEAD_DIM) / D_PER_LANE; idx += WARPS_PER_CTA * 32) {
        int h = idx >> 5;
        int l = idx & 31;
        const float4 qv4 = *reinterpret_cast<const float4*>(
            q_b_base + static_cast<int64_t>(q_head_base + h) * q_stride_h + l * D_PER_LANE);
        const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv4);
#pragma unroll
        for (int d = 0; d < D_PER_LANE / 2; ++d) {
            float2 p = __bfloat1622float2(q2[d]);
            sh_q[h][d * 2][l] = p.x * log2e_scale;
            sh_q[h][d * 2 + 1][l] = p.y * log2e_scale;
        }
    }
    __syncthreads();
    float acc[GROUP_SIZE][D_PER_LANE];
    float m_val[GROUP_SIZE];
    float l_val[GROUP_SIZE];
#pragma unroll
    for (int h = 0; h < GROUP_SIZE; ++h) {
        m_val[h] = -CUDART_INF_F;
        l_val[h] = 0.0f;
#pragma unroll
        for (int d = 0; d < D_PER_LANE; ++d) {
            acc[h][d] = 0.0f;
        }
    }

    const int32_t* req_row = DIRECT_SLOTS ? nullptr : (req_to_token + static_cast<int64_t>(req_idx) * req_stride_0);
    const int32_t* idx_row = topk_indices + static_cast<int64_t>(b) * idx_stride_0;

    __shared__ int32_t sh_slots[WARPS_PER_CTA][32];

    for (int chunk_base = c_start + warp_id * 32; chunk_base < c_end; chunk_base += WARPS_PER_CTA * 32) {
        int col = chunk_base + lane_id;
        int32_t slot = -1;
        if (col < c_end) {
            int32_t pos = idx_row[col];
            if constexpr (DIRECT_SLOTS) {
                if (pos >= 0) {
                    slot = pos;
                }
            } else {
                if (pos >= 0 && pos < seq_len) {
                    slot = req_row[pos];
                }
            }
        }
        sh_slots[warp_id][lane_id] = slot;
        unsigned valid_mask = __ballot_sync(0xffffffffu, slot >= 0);
        if (valid_mask == 0u) continue;
        __syncwarp();

        // Issue up to 4 K/V loads ahead to overlap global memory latency (4x MLP)!
        while (valid_mask != 0u) {
            int slots_batch[4];
            int count = 0;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (valid_mask != 0u) {
                    int t = __ffs(valid_mask) - 1;
                    valid_mask &= (valid_mask - 1u);
                    slots_batch[u] = sh_slots[warp_id][t];
                    count++;
                } else {
                    slots_batch[u] = -1;
                }
            }

            float k_reg_arr[4][D_PER_LANE];
            float v_reg_arr[4][D_PER_LANE];
            if constexpr (KV_MODE == 0) {
                const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache);
                const __nv_bfloat16* v_bf16 = static_cast<const __nv_bfloat16*>(v_cache);
                float4 kv_vec[4];
                float4 vv_vec[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u < count) {
                        int32_t tok_slot = slots_batch[u];
                        kv_vec[u] = *reinterpret_cast<const float4*>(
                            k_bf16 + static_cast<int64_t>(tok_slot) * k_stride_s + static_cast<int64_t>(kv_head) * k_stride_h + lane_id * D_PER_LANE);
                        vv_vec[u] = *reinterpret_cast<const float4*>(
                            v_bf16 + static_cast<int64_t>(tok_slot) * v_stride_s + static_cast<int64_t>(kv_head) * v_stride_h + lane_id * D_PER_LANE);
                    }
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u >= count) break;
                    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv_vec[u]);
                    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv_vec[u]);
#pragma unroll
                    for (int d = 0; d < D_PER_LANE / 2; ++d) {
                        float2 kp = __bfloat1622float2(k2[d]);
                        float2 vp = __bfloat1622float2(v2[d]);
                        k_reg_arr[u][d * 2] = kp.x;
                        k_reg_arr[u][d * 2 + 1] = kp.y;
                        v_reg_arr[u][d * 2] = vp.x;
                        v_reg_arr[u][d * 2 + 1] = vp.y;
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
                        int32_t tok_slot = slots_batch[u];
                        kv_u2[u] = *reinterpret_cast<const uint2*>(
                            k_u8 + static_cast<int64_t>(tok_slot) * k_stride_s + static_cast<int64_t>(kv_head) * k_stride_h + lane_id * D_PER_LANE);
                        vv_u2[u] = *reinterpret_cast<const uint2*>(
                            v_u8 + static_cast<int64_t>(tok_slot) * v_stride_s + static_cast<int64_t>(kv_head) * v_stride_h + lane_id * D_PER_LANE);
                    }
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    if (u >= count) break;
                    const uint8_t* k_bytes = reinterpret_cast<const uint8_t*>(&kv_u2[u]);
                    const uint8_t* v_bytes = reinterpret_cast<const uint8_t*>(&vv_u2[u]);
#pragma unroll
                    for (int d = 0; d < D_PER_LANE; ++d) {
                        if constexpr (KV_MODE == 1) {
                            k_reg_arr[u][d] = e4m3fn_u8_to_f32(k_bytes[d]);
                            v_reg_arr[u][d] = e4m3fn_u8_to_f32(v_bytes[d]);
                        } else {
                            k_reg_arr[u][d] = e5m2_u8_to_f32(k_bytes[d]);
                            v_reg_arr[u][d] = e5m2_u8_to_f32(v_bytes[d]);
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
                    float score = warp_reduce_sum(dot);
                    float next_m = fmaxf(m_val[h], score);
                    float alpha = (m_val[h] == -CUDART_INF_F) ? 0.0f : exp2f(m_val[h] - next_m);
                    float p = exp2f(score - next_m);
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

    // Fast skip for splits where no warp saw any valid token!
    __shared__ int sh_any_valid;
    if (tid == 0) sh_any_valid = 0;
    __syncthreads();
    if (lane_id == 0) {
        bool warp_valid = false;
#pragma unroll
        for (int h = 0; h < GROUP_SIZE; ++h) {
            if (m_val[h] > -CUDART_INF_F) warp_valid = true;
        }
        if (warp_valid) atomicOr(&sh_any_valid, 1);
    }
    __syncthreads();
    if (sh_any_valid == 0) {
        if (tid < GROUP_SIZE) {
            partial_lse[split_base + tid] = -CUDART_INF_F;
        }
        return;
    }

    if constexpr (WARPS_PER_CTA == 1) {
        // Direct register -> global store with ZERO SMEM reduction or extra __syncthreads()!
#pragma unroll
        for (int h = 0; h < GROUP_SIZE; ++h) {
            float inv_l = (l_val[h] > 0.0f) ? (1.0f / l_val[h]) : 0.0f;
            float* dst_o = partial_o + (split_base + h) * HEAD_DIM;
#pragma unroll
            for (int d = 0; d < D_PER_LANE; ++d) {
                dst_o[lane_id * D_PER_LANE + d] = acc[h][d] * inv_l;
            }
            if (lane_id == 0) {
                partial_lse[split_base + h] =
                    (l_val[h] > 0.0f && m_val[h] > -CUDART_INF_F) ? (m_val[h] + log2f(l_val[h])) : -CUDART_INF_F;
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
            float m_max = -CUDART_INF_F;
#pragma unroll
            for (int w = 0; w < WARPS_PER_CTA; ++w) {
                m_max = fmaxf(m_max, sh_m[w]);
            }
            float l_tot = 0.0f;
            float w_scale[WARPS_PER_CTA];
#pragma unroll
            for (int w = 0; w < WARPS_PER_CTA; ++w) {
                float mw = sh_m[w];
                float sc = (mw == -CUDART_INF_F || m_max == -CUDART_INF_F) ? 0.0f : exp2f(mw - m_max);
                w_scale[w] = sc;
                l_tot += sh_l[w] * sc;
            }
            float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            float* dst_o = partial_o + (split_base + h) * HEAD_DIM;
#pragma unroll
            for (int d = 0; d < D_PER_LANE; ++d) {
                int dim = lane_id * D_PER_LANE + d;
                float sum_o = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS_PER_CTA; ++w) {
                    sum_o += sh_o[w][dim] * w_scale[w];
                }
                dst_o[dim] = sum_o * inv_l;
            }
            if (lane_id == 0) {
                partial_lse[split_base + h] = (l_tot > 0.0f) ? (m_max + log2f(l_tot)) : -CUDART_INF_F;
            }
        }
        __syncthreads();
    }
}

template <int HEAD_DIM>
__global__ void sm80_qsa_combine_kernel(
    const float* __restrict__ partial_o,    // [B, H_kv, num_splits, GROUP_SIZE, D]
    const float* __restrict__ partial_lse,  // [B, H_kv, num_splits, GROUP_SIZE]
    __nv_bfloat16* __restrict__ out,        // [B, H_q, D]
    int num_kv_heads,
    int group_size,
    int num_splits,
    int num_q_heads) {
    // Grid: (B * num_q_heads) CTAs, 256 threads (1 thread per dim element)
    const int row_head = blockIdx.x;
    const int b = row_head / num_q_heads;
    const int qh = row_head % num_q_heads;
    const int kvh = qh / group_size;
    const int h = qh % group_size;
    const int d = threadIdx.x;
    if (d >= HEAD_DIM) return;

    float m_max = -CUDART_INF_F;
    const int64_t bk_base = (static_cast<int64_t>(b) * num_kv_heads + kvh) * num_splits;
    for (int s = 0; s < num_splits; ++s) {
        float lse = partial_lse[(bk_base + s) * group_size + h];
        m_max = fmaxf(m_max, lse);
    }

    if (m_max == -CUDART_INF_F) {
        out[(static_cast<int64_t>(b) * num_q_heads + qh) * HEAD_DIM + d] = __float2bfloat16(0.0f);
        return;
    }

    float w_sum = 0.0f;
    float o_acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        int64_t slot = (bk_base + s) * group_size + h;
        float lse = partial_lse[slot];
        if (lse > -CUDART_INF_F) {
            float w = exp2f(lse - m_max);
            w_sum += w;
            o_acc = fmaf(w, partial_o[slot * HEAD_DIM + d], o_acc);
        }
    }
    float out_val = (w_sum > 0.0f) ? (o_acc / w_sum) : 0.0f;
    out[(static_cast<int64_t>(b) * num_q_heads + qh) * HEAD_DIM + d] = __float2bfloat16(out_val);
}

}  // namespace

void sm80_hc_mix_bf16(
    torch::Tensor x_norm,
    torch::Tensor w_down,
    torch::Tensor w_up,
    torch::Tensor t_raw,
    torch::Tensor out,
    int64_t hc,
    int64_t hs) {
    const int M = static_cast<int>(x_norm.size(0));
    const int R = static_cast<int>(w_down.size(0));
    const int K = static_cast<int>(x_norm.size(1));
    if (M == 0) return;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_norm.device().index());
    constexpr int ROWS_PER_CTA = 2;
    dim3 grid_down((R + ROWS_PER_CTA - 1) / ROWS_PER_CTA, M);
    sm80_hc_down_kernel<256, ROWS_PER_CTA, false><<<grid_down, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_norm.data_ptr()),
        w_down.data_ptr(),
        nullptr,
        t_raw.data_ptr<float>(),
        M,
        R,
        K);

    constexpr int BLOCK_J = 16;
    dim3 grid_up((static_cast<int>(hs) + BLOCK_J - 1) / BLOCK_J, M);
    sm80_hc_up_combine_kernel<BLOCK_J, 4, 256, false><<<grid_up, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_norm.data_ptr()),
        t_raw.data_ptr<float>(),
        w_up.data_ptr(),
        nullptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M,
        static_cast<int>(hc),
        static_cast<int>(hs),
        R,
        1.0f / static_cast<float>(hc));
}

void sm80_hc_mix_fp8(
    torch::Tensor x_norm,
    torch::Tensor w_down_u8,
    torch::Tensor w_down_scale,
    torch::Tensor w_up_u8,
    torch::Tensor w_up_scale,
    torch::Tensor t_raw,
    torch::Tensor out,
    int64_t hc,
    int64_t hs) {
    const int M = static_cast<int>(x_norm.size(0));
    const int R = static_cast<int>(w_down_u8.size(0));
    const int K = static_cast<int>(x_norm.size(1));
    if (M == 0) return;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_norm.device().index());
    constexpr int ROWS_PER_CTA = 2;
    dim3 grid_down((R + ROWS_PER_CTA - 1) / ROWS_PER_CTA, M);
    sm80_hc_down_kernel<256, ROWS_PER_CTA, true><<<grid_down, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_norm.data_ptr()),
        w_down_u8.data_ptr(),
        w_down_scale.data_ptr<float>(),
        t_raw.data_ptr<float>(),
        M,
        R,
        K);

    constexpr int BLOCK_J = 16;
    dim3 grid_up((static_cast<int>(hs) + BLOCK_J - 1) / BLOCK_J, M);
    sm80_hc_up_combine_kernel<BLOCK_J, 4, 256, true><<<grid_up, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_norm.data_ptr()),
        t_raw.data_ptr<float>(),
        w_up_u8.data_ptr(),
        w_up_scale.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M,
        static_cast<int>(hc),
        static_cast<int>(hs),
        R,
        1.0f / static_cast<float>(hc));
}

template <int KV_MODE, bool DIRECT_SLOTS = false>
void launch_sm80_qsa_split_kv(
    dim3 grid,
    int warps_per_cta,
    cudaStream_t stream,
    const __nv_bfloat16* q,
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
        sm80_qsa_split_kv_kernel<8, 256, 1, KV_MODE, DIRECT_SLOTS><<<grid, 32, 0, stream>>>(
            q, k_cache, v_cache, req_to_token, req_indices, topk_indices, seq_lens,
            partial_o, partial_lse, topk, num_kv_heads, num_splits,
            q_stride_m, q_stride_h, k_stride_s, k_stride_h, v_stride_s, v_stride_h,
            req_stride_0, idx_stride_0, log2e_scale);
    } else if (warps_per_cta == 2) {
        sm80_qsa_split_kv_kernel<8, 256, 2, KV_MODE, DIRECT_SLOTS><<<grid, 64, 0, stream>>>(
            q, k_cache, v_cache, req_to_token, req_indices, topk_indices, seq_lens,
            partial_o, partial_lse, topk, num_kv_heads, num_splits,
            q_stride_m, q_stride_h, k_stride_s, k_stride_h, v_stride_s, v_stride_h,
            req_stride_0, idx_stride_0, log2e_scale);
    } else {
        sm80_qsa_split_kv_kernel<8, 256, 4, KV_MODE, DIRECT_SLOTS><<<grid, 128, 0, stream>>>(
            q, k_cache, v_cache, req_to_token, req_indices, topk_indices, seq_lens,
            partial_o, partial_lse, topk, num_kv_heads, num_splits,
            q_stride_m, q_stride_h, k_stride_s, k_stride_h, v_stride_s, v_stride_h,
            req_stride_0, idx_stride_0, log2e_scale);
    }
}

void sm80_qsa_paged_decode(
    torch::Tensor q,              // [B, 16, 256] bf16
    torch::Tensor k_cache,        // [slots, 2, 256] bf16 or uint8(fp8)
    torch::Tensor v_cache,        // [slots, 2, 256] bf16 or uint8(fp8)
    torch::Tensor req_to_token,   // [max_reqs, max_ctx] int32
    torch::Tensor req_indices,    // [B] int32
    torch::Tensor topk_indices,   // [B, topk] int32
    torch::Tensor seq_lens,       // [B] int32
    torch::Tensor partial_o,      // [B, H_kv, num_splits, group_size, 256] float32
    torch::Tensor partial_lse,    // [B, H_kv, num_splits, group_size] float32
    torch::Tensor out,            // [B, 16, 256] bf16
    double sm_scale,
    int64_t num_splits,
    int64_t warps_per_cta,
    int64_t kv_mode = 0,
    bool direct_slots = false) {
    const int B = static_cast<int>(q.size(0));
    const int num_q_heads = static_cast<int>(q.size(1));
    const int num_kv_heads = static_cast<int>(k_cache.size(1));
    const int group_size = num_q_heads / num_kv_heads;
    const int topk = static_cast<int>(topk_indices.size(1));
    if (B == 0) return;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(q.device().index());
    const float log2e_scale = static_cast<float>(sm_scale * 1.4426950408889634);

    TORCH_CHECK(group_size == 8 && q.size(2) == 256, "sm80_qsa_paged_decode expects GQA=8, head_dim=256");
    TORCH_CHECK(
        k_cache.stride(-1) == 1 && v_cache.stride(-1) == 1 &&
            (k_cache.stride(0) % 8 == 0) && (k_cache.stride(1) % 8 == 0) &&
            (v_cache.stride(0) % 8 == 0) && (v_cache.stride(1) % 8 == 0),
        "sm80_qsa_paged_decode requires unit trailing stride and 8-elem aligned KV strides");
    TORCH_CHECK(kv_mode >= 0 && kv_mode <= 2, "sm80_qsa_paged_decode kv_mode must be 0 (bf16), 1 (fp8_e4m3), or 2 (fp8_e5m2)");

    dim3 grid(static_cast<int>(num_splits), num_kv_heads, B);
    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    const void* k_ptr = k_cache.data_ptr();
    const void* v_ptr = v_cache.data_ptr();
    const int32_t* r2t_ptr = req_to_token.data_ptr<int32_t>();
    const int32_t* req_ptr = req_indices.data_ptr<int32_t>();
    const int32_t* topk_ptr = topk_indices.data_ptr<int32_t>();
    const int32_t* seq_ptr = seq_lens.data_ptr<int32_t>();
    float* po_ptr = partial_o.data_ptr<float>();
    float* pl_ptr = partial_lse.data_ptr<float>();

#define _XTS_DISPATCH_QSA(MODE)                                                                     \
    do {                                                                                            \
        if (direct_slots) {                                                                         \
            launch_sm80_qsa_split_kv<MODE, true>(                                                   \
                grid, static_cast<int>(warps_per_cta), stream,                                      \
                q_ptr, k_ptr, v_ptr, r2t_ptr, req_ptr, topk_ptr, seq_ptr,                           \
                po_ptr, pl_ptr, topk, num_kv_heads, static_cast<int>(num_splits),                   \
                q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1),                     \
                v_cache.stride(0), v_cache.stride(1), req_to_token.stride(0),                       \
                topk_indices.stride(0), log2e_scale);                                               \
        } else {                                                                                    \
            launch_sm80_qsa_split_kv<MODE, false>(                                                  \
                grid, static_cast<int>(warps_per_cta), stream,                                      \
                q_ptr, k_ptr, v_ptr, r2t_ptr, req_ptr, topk_ptr, seq_ptr,                           \
                po_ptr, pl_ptr, topk, num_kv_heads, static_cast<int>(num_splits),                   \
                q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1),                     \
                v_cache.stride(0), v_cache.stride(1), req_to_token.stride(0),                       \
                topk_indices.stride(0), log2e_scale);                                               \
        }                                                                                           \
    } while (0)

    if (kv_mode == 0) {
        _XTS_DISPATCH_QSA(0);
    } else if (kv_mode == 1) {
        _XTS_DISPATCH_QSA(1);
    } else {
        _XTS_DISPATCH_QSA(2);
    }
#undef _XTS_DISPATCH_QSA

    sm80_qsa_combine_kernel<256><<<B * num_q_heads, 256, 0, stream>>>(
        po_ptr,
        pl_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        num_kv_heads,
        group_size,
        static_cast<int>(num_splits),
        num_q_heads);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sm80_hc_mix_bf16", &sm80_hc_mix_bf16, "SM80 barrier-free HC mix (BF16)");
    m.def("sm80_hc_mix_fp8", &sm80_hc_mix_fp8, "SM80 barrier-free HC mix (FP8 E4M3)");
    m.def(
        "sm80_qsa_paged_decode",
        &sm80_qsa_paged_decode,
        "SM80 direct paged sparse GQA decode (BF16/FP8 KV)",
        py::arg("q"),
        py::arg("k_cache"),
        py::arg("v_cache"),
        py::arg("req_to_token"),
        py::arg("req_indices"),
        py::arg("topk_indices"),
        py::arg("seq_lens"),
        py::arg("partial_o"),
        py::arg("partial_lse"),
        py::arg("out"),
        py::arg("sm_scale"),
        py::arg("num_splits"),
        py::arg("warps_per_cta"),
        py::arg("kv_mode") = 0,
        py::arg("direct_slots") = false);
}
