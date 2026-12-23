// mp31_bf16_gemv.mu — Native MP31 (MTT S5000) Coalesced BF16 Small-M GEMV, Fused SwiGLU GEMV, & 512-Expert TopK-10 Softmax
// Iter 2 tuned:
//   - K<1024 sw8/sw4: direct __ldg on uint4 x (ZERO SMEM/barrier overhead for small x!)
//   - topk10_softmax_512: 4 warps (block=128, 4 experts/thread), local top-10 per warp, only 3 barriers total (~5-6us target!)
//   - swiglu: block=256 (8 warps/CTA)
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float b2f_bits(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float b2f_lo(uint32_t u) {
    return __uint_as_float((u & 0xFFFFu) << 16);
}

__device__ __forceinline__ float b2f_hi(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ uint16_t f2b_bits(float v) {
    __mt_bfloat16 bf = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&bf);
}

__device__ __forceinline__ float dot8_bf16(uint4 x, uint4 w) {
    float a0 = b2f_lo(x.x) * b2f_lo(w.x);
    float a1 = b2f_hi(x.x) * b2f_hi(w.x);
    a0 = fmaf(b2f_lo(x.y), b2f_lo(w.y), a0);
    a1 = fmaf(b2f_hi(x.y), b2f_hi(w.y), a1);
    a0 = fmaf(b2f_lo(x.z), b2f_lo(w.z), a0);
    a1 = fmaf(b2f_hi(x.z), b2f_hi(w.z), a1);
    a0 = fmaf(b2f_lo(x.w), b2f_lo(w.w), a0);
    a1 = fmaf(b2f_hi(x.w), b2f_hi(w.w), a1);
    return a0 + a1;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float subwarp8_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float subwarp4_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// Regime A: K >= 1024 and N <= 2048 -> 1 CTA (block=128, 4 warps) per output row n
template <int TM>
__global__ void mp31_bf16_gemv_cta_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ out,
    int M_total,
    int N,
    int K) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int m0 = blockIdx.y * 4;
    const int n_u4 = K >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K);

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int u = threadIdx.x; u < n_u4; u += 128) {
        const uint4 wv = __ldg(w_u4 + u);
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gm = m0 + m;
            if (gm < M_total) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(gm) * K);
                acc[m] += dot8_bf16(__ldg(x_u4 + u), wv);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = warp_reduce_sum(acc[m]);

    __shared__ float sm[4][TM];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < TM; ++m) sm[warp_id][m] = acc[m];
    }
    __syncthreads();

    if (threadIdx.x < TM) {
        const int m = threadIdx.x;
        const int gm = m0 + m;
        if (gm < M_total) {
            const float bval = (bias != nullptr) ? b2f_bits(__ldg(bias + n)) : 0.0f;
            float s = sm[0][m] + sm[1][m] + sm[2][m] + sm[3][m] + bval;
            out[static_cast<int64_t>(gm) * N + n] = f2b_bits(s);
        }
    }
}

// Regime B / E: 1 warp per output row n, 4 warps/CTA -> grid=(cdiv(N,4), cdiv(M,4)), block=128
template <int TM>
__global__ void mp31_bf16_gemv_warp_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ out,
    int M_total,
    int N,
    int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;
    const int m0 = blockIdx.y * 4;
    const int n_u4 = K >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K);

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int u = lane; u < n_u4; u += 32) {
        const uint4 wv = __ldg(w_u4 + u);
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gm = m0 + m;
            if (gm < M_total) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(gm) * K);
                acc[m] += dot8_bf16(__ldg(x_u4 + u), wv);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = warp_reduce_sum(acc[m]);

    if (lane == 0) {
        const float bval = (bias != nullptr) ? b2f_bits(__ldg(bias + n)) : 0.0f;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gm = m0 + m;
            if (gm < M_total) {
                out[static_cast<int64_t>(gm) * N + n] = f2b_bits(acc[m] + bval);
            }
        }
    }
}

// Regime C: K < 1024 and K % 64 == 0 -> 8-thread sub-warp per row n, ZERO SMEM/barrier (direct __ldg)
template <int TM>
__global__ void mp31_bf16_gemv_sw8_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ out,
    int M_total,
    int N,
    int K) {
    const int m0 = blockIdx.y * 4;
    const int n_u4 = K >> 3;
    const int sw = threadIdx.x >> 3;  // 0..15
    const int sl = threadIdx.x & 7;   // 0..7
    const int n = blockIdx.x * 16 + sw;

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    if (n < N) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K);
        for (int u = sl; u < n_u4; u += 8) {
            const uint4 wv = __ldg(w_u4 + u);
#pragma unroll
            for (int m = 0; m < TM; ++m) {
                const int gm = m0 + m;
                if (gm < M_total) {
                    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(gm) * K);
                    acc[m] += dot8_bf16(__ldg(x_u4 + u), wv);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = subwarp8_reduce_sum(acc[m]);

    if (sl == 0 && n < N) {
        const float bval = (bias != nullptr) ? b2f_bits(__ldg(bias + n)) : 0.0f;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gm = m0 + m;
            if (gm < M_total) {
                out[static_cast<int64_t>(gm) * N + n] = f2b_bits(acc[m] + bval);
            }
        }
    }
}

// Regime D: K < 1024 and K % 32 == 0 -> 4-thread sub-warp per row n, ZERO SMEM/barrier (direct __ldg)
template <int TM>
__global__ void mp31_bf16_gemv_sw4_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ out,
    int M_total,
    int N,
    int K) {
    const int m0 = blockIdx.y * 4;
    const int n_u4 = K >> 3;
    const int sw = threadIdx.x >> 2;  // 0..31
    const int sl = threadIdx.x & 3;   // 0..3
    const int n = blockIdx.x * 32 + sw;

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    if (n < N) {
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K);
        for (int u = sl; u < n_u4; u += 4) {
            const uint4 wv = __ldg(w_u4 + u);
#pragma unroll
            for (int m = 0; m < TM; ++m) {
                const int gm = m0 + m;
                if (gm < M_total) {
                    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(gm) * K);
                    acc[m] += dot8_bf16(__ldg(x_u4 + u), wv);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = subwarp4_reduce_sum(acc[m]);

    if (sl == 0 && n < N) {
        const float bval = (bias != nullptr) ? b2f_bits(__ldg(bias + n)) : 0.0f;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gm = m0 + m;
            if (gm < M_total) {
                out[static_cast<int64_t>(gm) * N + n] = f2b_bits(acc[m] + bval);
            }
        }
    }
}

// Kernel 2: Fused Gate+Up BF16 GEMV + SiLU*Up
// w_gu has shape [2 * I, K] (rows 0..I-1 gate, rows I..2I-1 up)
// grid = (I, cdiv(M, 4)), block = 256 (8 warps/CTA)
template <int TM>
__global__ void mp31_bf16_gemv_swiglu_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w_gu,
    uint16_t* __restrict__ out,
    int M_total,
    int I,
    int K) {
    const int i = blockIdx.x;
    if (i >= I) return;
    const int m0 = blockIdx.y * 4;
    const int n_u4 = K >> 3;

    const uint4* wg_u4 = reinterpret_cast<const uint4*>(w_gu + static_cast<int64_t>(i) * K);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(w_gu + static_cast<int64_t>(I + i) * K);

    float acc_g[TM], acc_u[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    for (int u = threadIdx.x; u < n_u4; u += 256) {
        const uint4 gv = __ldg(wg_u4 + u);
        const uint4 uv = __ldg(wu_u4 + u);
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gm = m0 + m;
            if (gm < M_total) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(gm) * K);
                const uint4 xv = __ldg(x_u4 + u);
                acc_g[m] += dot8_bf16(xv, gv);
                acc_u[m] += dot8_bf16(xv, uv);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc_g[m] = warp_reduce_sum(acc_g[m]);
        acc_u[m] = warp_reduce_sum(acc_u[m]);
    }

    __shared__ float sm_g[8][TM], sm_u[8][TM];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            sm_g[warp_id][m] = acc_g[m];
            sm_u[warp_id][m] = acc_u[m];
        }
    }
    __syncthreads();

    if (threadIdx.x < TM) {
        const int m = threadIdx.x;
        const int gm = m0 + m;
        if (gm < M_total) {
            const float g = sm_g[0][m] + sm_g[1][m] + sm_g[2][m] + sm_g[3][m] +
                            sm_g[4][m] + sm_g[5][m] + sm_g[6][m] + sm_g[7][m];
            const float u = sm_u[0][m] + sm_u[1][m] + sm_u[2][m] + sm_u[3][m] +
                            sm_u[4][m] + sm_u[5][m] + sm_u[6][m] + sm_u[7][m];
            const float silu_g = g / (1.0f + expf(-g));
            out[static_cast<int64_t>(gm) * I + i] = f2b_bits(silu_g * u);
        }
    }
}

// Kernel 3: Ultra-fast 4-warp 512-expert TopK=10 Softmax (block=128 -> ONLY 3 __syncthreads() total!)
// Each warp handles 128 consecutive experts (4 per thread): local top-10 in registers/warp shuffles (0 barriers!),
// 1 barrier to merge 4x10=40 candidates in warp 0!
__global__ void mp31_topk10_softmax_512_kernel(
    const uint16_t* __restrict__ logits,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int renormalize) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31

    __shared__ float sh_max[4];
    __shared__ float sh_sum[4];
    __shared__ float sh_cand_w[40];
    __shared__ int32_t sh_cand_i[40];
    __shared__ float sh_out_w[10];
    __shared__ int32_t sh_out_i[10];

    const uint16_t* row = logits + static_cast<int64_t>(m) * 512;
    const int e_base = tid * 4;
    // Load 4 consecutive BF16s in 1 uint2 (8 bytes)!
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(row + e_base));
    float p[4];
    p[0] = b2f_lo(raw.x);
    p[1] = b2f_hi(raw.x);
    p[2] = b2f_lo(raw.y);
    p[3] = b2f_hi(raw.y);

    // Barrier 1: Global max across 512 experts
    float lmax = fmaxf(fmaxf(p[0], p[1]), fmaxf(p[2], p[3]));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, lmax, off);
        lmax = ov > lmax ? ov : lmax;
    }
    if (lane == 0) sh_max[warp_id] = lmax;
    __syncthreads();
    const float gmax = fmaxf(fmaxf(sh_max[0], sh_max[1]), fmaxf(sh_max[2], sh_max[3]));

    // Barrier 2: Global exp sum across 512 experts
    float lsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __expf(p[i] - gmax);
        lsum += p[i];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    }
    if (lane == 0) sh_sum[warp_id] = lsum;
    __syncthreads();
    const float inv_sum = 1.0f / (sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]);

#pragma unroll
    for (int i = 0; i < 4; ++i) p[i] *= inv_sum;

    // Each warp selects its top-10 experts locally with ZERO barriers!
    for (int k = 0; k < 10; ++k) {
        float bv = -1e30f;
        int32_t bi = 999999;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int32_t ei = e_base + i;
            if (p[i] > bv || (p[i] == bv && ei < bi)) {
                bv = p[i];
                bi = ei;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sh_cand_w[warp_id * 10 + k] = bv;
            sh_cand_i[warp_id * 10 + k] = bi;
        }
        // Mask out winning expert without dynamic array indexing (keeps p[0..3] in registers)
        const int owned = bi - e_base;
        if (owned == 0) p[0] = -1e30f;
        else if (owned == 1) p[1] = -1e30f;
        else if (owned == 2) p[2] = -1e30f;
        else if (owned == 3) p[3] = -1e30f;
    }

    // Barrier 3: Final top-10 over 40 candidates in warp 0 (32 threads, 2 candidates for lanes 0..7, 1 for 8..31)
    __syncthreads();
    if (warp_id == 0) {
        float cw0 = (lane < 32) ? sh_cand_w[lane] : -1e30f;
        int32_t ci0 = (lane < 32) ? sh_cand_i[lane] : 999999;
        float cw1 = (lane < 8) ? sh_cand_w[32 + lane] : -1e30f;
        int32_t ci1 = (lane < 8) ? sh_cand_i[32 + lane] : 999999;

        float sel_sum = 0.0f;
        for (int k = 0; k < 10; ++k) {
            float bv = cw0;
            int32_t bi = ci0;
            if (cw1 > bv || (cw1 == bv && ci1 < bi)) {
                bv = cw1;
                bi = ci1;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                sh_out_w[k] = bv;
                sh_out_i[k] = bi;
            }
            sel_sum += bv;
            if (ci0 == bi) cw0 = -1e30f;
            if (ci1 == bi) cw1 = -1e30f;
        }
        __syncwarp();
        if (lane < 10) {
            float w = sh_out_w[lane];
            if (renormalize && sel_sum > 0.0f) w /= sel_sum;
            topk_weights[static_cast<int64_t>(m) * 10 + lane] = w;
            topk_ids[static_cast<int64_t>(m) * 10 + lane] = sh_out_i[lane];
        }
    }
}

}  // namespace

extern "C" int mp31_bf16_gemv_run(
    uintptr_t stream_,
    uintptr_t x_bf16,
    uintptr_t w_bf16,
    uintptr_t bias_bf16,
    uintptr_t out_bf16,
    int M,
    int N,
    int K) {
    if (M < 1 || M > 8 || N <= 0 || K <= 0 || (K & 7) != 0) return -1;
    if ((x_bf16 & 15) != 0 || (w_bf16 & 15) != 0) return -1;

    musaStream_t s = reinterpret_cast<musaStream_t>(stream_);
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_bf16);
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(w_bf16);
    const uint16_t* bp = bias_bf16 ? reinterpret_cast<const uint16_t*>(bias_bf16) : nullptr;
    uint16_t* op = reinterpret_cast<uint16_t*>(out_bf16);
    const int gy = (M + 3) / 4;
    const dim3 block(128, 1, 1);

    if (K >= 1024 && N <= 2048) {
        const dim3 grid(N, gy, 1);
        if (M <= 1) mp31_bf16_gemv_cta_kernel<1><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
        else if (M <= 2) mp31_bf16_gemv_cta_kernel<2><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
        else if (M <= 3) mp31_bf16_gemv_cta_kernel<3><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
        else mp31_bf16_gemv_cta_kernel<4><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
    } else if (K < 1024 && (K & 63) == 0) {
        const dim3 grid((N + 15) / 16, gy, 1);
        if (M <= 1) mp31_bf16_gemv_sw8_kernel<1><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
        else if (M <= 2) mp31_bf16_gemv_sw8_kernel<2><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
        else if (M <= 3) mp31_bf16_gemv_sw8_kernel<3><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
        else mp31_bf16_gemv_sw8_kernel<4><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
    } else if (K < 1024 && (K & 31) == 0) {
        const dim3 grid((N + 31) / 32, gy, 1);
        if (M <= 1) mp31_bf16_gemv_sw4_kernel<1><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
        else if (M <= 2) mp31_bf16_gemv_sw4_kernel<2><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
        else if (M <= 3) mp31_bf16_gemv_sw4_kernel<3><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
        else mp31_bf16_gemv_sw4_kernel<4><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
    } else {
        const dim3 grid((N + 3) / 4, gy, 1);
        if (M <= 1) mp31_bf16_gemv_warp_kernel<1><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
        else if (M <= 2) mp31_bf16_gemv_warp_kernel<2><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
        else if (M <= 3) mp31_bf16_gemv_warp_kernel<3><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
        else mp31_bf16_gemv_warp_kernel<4><<<grid, block, 0, s>>>(xp, wp, bp, op, M, N, K);
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int mp31_bf16_gemv_swiglu_run(
    uintptr_t stream_,
    uintptr_t x_bf16,
    uintptr_t w_gu_bf16,
    uintptr_t out_bf16,
    int M,
    int I,
    int K) {
    if (M < 1 || M > 8 || I <= 0 || K <= 0 || (K & 7) != 0) return -1;
    if ((x_bf16 & 15) != 0 || (w_gu_bf16 & 15) != 0) return -1;

    musaStream_t s = reinterpret_cast<musaStream_t>(stream_);
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_bf16);
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(w_gu_bf16);
    uint16_t* op = reinterpret_cast<uint16_t*>(out_bf16);
    const int gy = (M + 3) / 4;
    const dim3 grid(I, gy, 1);
    const dim3 block(256, 1, 1);

    if (M <= 1) mp31_bf16_gemv_swiglu_kernel<1><<<grid, block, 0, s>>>(xp, wp, op, M, I, K);
    else if (M <= 2) mp31_bf16_gemv_swiglu_kernel<2><<<grid, block, 0, s>>>(xp, wp, op, M, I, K);
    else if (M <= 3) mp31_bf16_gemv_swiglu_kernel<3><<<grid, block, 0, s>>>(xp, wp, op, M, I, K);
    else mp31_bf16_gemv_swiglu_kernel<4><<<grid, block, 0, s>>>(xp, wp, op, M, I, K);
    return static_cast<int>(musaGetLastError());
}

extern "C" int mp31_topk10_softmax_512_run(
    uintptr_t stream_,
    uintptr_t logits_bf16,
    uintptr_t topk_weights_f32,
    uintptr_t topk_ids_i32,
    int M,
    int renormalize) {
    if (M < 1 || M > 16) return -1;
    musaStream_t s = reinterpret_cast<musaStream_t>(stream_);
    mp31_topk10_softmax_512_kernel<<<dim3(M, 1, 1), dim3(128, 1, 1), 0, s>>>(
        reinterpret_cast<const uint16_t*>(logits_bf16),
        reinterpret_cast<float*>(topk_weights_f32),
        reinterpret_cast<int32_t*>(topk_ids_i32),
        renormalize);
    return static_cast<int>(musaGetLastError());
}
