#include <musa_runtime.h>
#include <musa_fp8.h>
#include <musa_fp16.h>
#include <cstdint>
#include <cmath>

__device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// 1-pass vectorized quantization:
// x: [M, K] bf16 (stride xm in elements, must be multiple of 8)
// q: [M, K] e4m3fn
// sa: [K/GK, M_PAD] f32 ColMajor (i.e. sa[g * M_PAD + row])
// Grid: (ceil(M_PAD / 4), K / GK), Block: 128 threads (4 warps, 1 warp per row)
// Supports GK = 256, 512, 768, 1280 (ITERS = 1, 2, 3, 5) and any K == GK (rowwise if GK == K).
template <int ITERS>
__global__ void quant_act_colmajor_kernel(
    const uint16_t* __restrict__ x,
    uint8_t* __restrict__ q,
    float* __restrict__ sa,
    int stride_xm,
    int M,
    int K,
    int M_PAD,
    int GK
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    int g = blockIdx.y;

    if (row >= M) {
        if (row < M_PAD && lane == 0) {
            sa[static_cast<size_t>(g) * M_PAD + row] = 1.0f;
        }
        return;
    }

    const uint4* x_row = reinterpret_cast<const uint4*>(
        x + static_cast<size_t>(row) * stride_xm + static_cast<size_t>(g) * GK
    );
    uint2* q_row = reinterpret_cast<uint2*>(
        q + static_cast<size_t>(row) * K + static_cast<size_t>(g) * GK
    );

    float vals[ITERS][8];
    float local_max = 0.0f;

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        uint4 r = x_row[(it << 5) + lane];
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&r);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float fv = bf16_to_f32(h[i]);
            vals[it][i] = fv;
            local_max = fmaxf(local_max, fabsf(fv));
        }
    }

    float amax = warp_reduce_max(local_max);
    float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv = 1.0f / sc;

    if (lane == 0) {
        sa[static_cast<size_t>(g) * M_PAD + row] = sc;
    }

    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        uint32_t q_lo = __musa_cvt_float4_to_fp8x4(
            make_float4(vals[it][0] * inv, vals[it][1] * inv, vals[it][2] * inv, vals[it][3] * inv),
            __MT_SATFINITE, __MT_E4M3
        );
        uint32_t q_hi = __musa_cvt_float4_to_fp8x4(
            make_float4(vals[it][4] * inv, vals[it][5] * inv, vals[it][6] * inv, vals[it][7] * inv),
            __MT_SATFINITE, __MT_E4M3
        );
        q_row[(it << 5) + lane] = make_uint2(q_lo, q_hi);
    }
}

// Rowwise FP8 quant for torch._scaled_mm:
// Grid: (ceil(M / 4), 1), Block: 128 threads, handles arbitrary K multiple of 256.
__global__ void quant_act_rowwise_bf16_kernel(
    const uint16_t* __restrict__ x,
    uint8_t* __restrict__ q,
    float* __restrict__ sa,
    int stride_xm,
    int M,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp_id;
    if (row >= M) return;

    const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * stride_xm);
    uint2* q_row = reinterpret_cast<uint2*>(q + static_cast<size_t>(row) * K);
    int k_u4 = K >> 3;

    float local_max = 0.0f;
    for (int idx = lane; idx < k_u4; idx += 32) {
        uint4 r = x_row[idx];
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&r);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            local_max = fmaxf(local_max, fabsf(bf16_to_f32(h[i])));
        }
    }
    float amax = warp_reduce_max(local_max);
    float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv = 1.0f / sc;
    if (lane == 0) sa[row] = sc;

    for (int idx = lane; idx < k_u4; idx += 32) {
        uint4 r = x_row[idx];
        const uint16_t* h = reinterpret_cast<const uint16_t*>(&r);
        uint32_t q_lo = __musa_cvt_float4_to_fp8x4(
            make_float4(bf16_to_f32(h[0]) * inv, bf16_to_f32(h[1]) * inv, bf16_to_f32(h[2]) * inv, bf16_to_f32(h[3]) * inv),
            __MT_SATFINITE, __MT_E4M3
        );
        uint32_t q_hi = __musa_cvt_float4_to_fp8x4(
            make_float4(bf16_to_f32(h[4]) * inv, bf16_to_f32(h[5]) * inv, bf16_to_f32(h[6]) * inv, bf16_to_f32(h[7]) * inv),
            __MT_SATFINITE, __MT_E4M3
        );
        q_row[idx] = make_uint2(q_lo, q_hi);
    }
}

// Fast Small-M (1 <= M <= 8) Block-[32,32] FP8 GEMM/GEMV
// Design:
// Each CTA handles BN=8 rows (aligned to 32, so all 8 rows share exact SAME weight_scale block!),
// using 4 warps = 128 threads: 1 warp computes 2 rows, OR Split-K inside CTA?
// Wait: we want high CTA count even for N=512 -> BN=4, 4 warps splitting K!
// Wait: if BN=4 rows and 4 warps collaborate (warps split K in steps of 4*512=2048 when K%256==0 -> steps of 4*256=1024),
// each lane processes 8 weights (uint2 = 8 bytes) -> warp = 256 weights -> 8 scales per warp -> exact!
// Even better: use 256 weights per warp per step, OR 512 weights per warp per step (uint4 = 16 bytes)!
// Wait: if each lane handles 16 weights (uint4 = 16 FP8), 32 lanes = 512 weights? If K is multiple of 256 (e.g. 1280, 2304):
//   with Split-K=1 across 1 warp (or 2 warps? 2 warps * 256 = 512 weights? 1280 = 5*256, 2304 = 9*256).
//   Handling `k_idx = (step * warp_cnt + warp_id) * 256`: works for ANY K % 256 == 0!
//   AND each lane reads 8 FP8 weights (`uint2`, or wait: two rows of 8 FP8 weights = 16 bytes!).
//   And load `x[m, k0..k0+255]` directly via L1/L2 or SMEM? Since each lane in a warp only loads X for k0 + lane*8..+7 ONCE
//   and multiplies against RN rows (e.g. BN = 4 rows), X is ALREADY in registers for all RN rows!
template <int M_MAX, int BN, int WARPS>
__global__ void fp8_blk32_smallm_kernel(
    const uint16_t* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ WS,
    uint16_t* __restrict__ Y,
    int M,
    int N,
    int K,
    int stride_xm,
    int stride_wn,
    int stride_wsn,
    int stride_ym
) {
    int n0 = blockIdx.x * BN;
    if (n0 >= N) return;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ws_row = n0 >> 5;
    int k_blk32_base = lane >> 2;  // 0..7 within the 256-wide tile

    float acc[M_MAX][BN];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        #pragma unroll
        for (int r = 0; r < BN; ++r) acc[m][r] = 0.0f;
    }

    // K step across warps = WARPS * 256
    for (int k0 = warp_id * 256; k0 < K; k0 += WARPS * 256) {
        int kb = (k0 >> 5) + k_blk32_base;
        float sc = WS[static_cast<size_t>(ws_row) * stride_wsn + kb];

        // Load X[0..M-1, k0 + lane*8 .. +7] into registers (scaled by sc? Better multiply dot by sc!)
        float xv[M_MAX][8];
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                uint4 xr = *reinterpret_cast<const uint4*>(
                    X + static_cast<size_t>(m) * stride_xm + k0 + (lane << 3)
                );
                const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xr);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    xv[m][i] = bf16_to_f32(xh[i]) * sc;
                }
            }
        }

        // Load BN weight rows and accumulate
        #pragma unroll
        for (int r = 0; r < BN; ++r) {
            uint2 wr = *reinterpret_cast<const uint2*>(
                W + static_cast<size_t>(n0 + r) * stride_wn + k0 + (lane << 3)
            );
            // Convert 8 FP8 bytes -> 4 half2 -> 8 floats via hardware intrin __musa_e4m32f16_rn_bst2
            float wf[8];
            const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wr);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                __half2_raw h2 = __musa_cvt_fp8x2_to_halfraw2(w16[c], __MT_E4M3);
                __half_raw hx, hy;
                hx.x = h2.x; hy.x = h2.y;
                wf[c * 2]     = __half2float(*reinterpret_cast<const half*>(&hx));
                wf[c * 2 + 1] = __half2float(*reinterpret_cast<const half*>(&hy));
            }
            #pragma unroll
            for (int m = 0; m < M_MAX; ++m) {
                if (m < M) {
                    float s = acc[m][r];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        s = fmaf(xv[m][i], wf[i], s);
                    }
                    acc[m][r] = s;
                }
            }
        }
    }

    // Intra-warp reduction first
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
            #pragma unroll
            for (int r = 0; r < BN; ++r) {
                acc[m][r] = warp_reduce_sum(acc[m][r]);
            }
        }
    }

    __shared__ float smem[WARPS][M_MAX][BN];
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                #pragma unroll
                for (int r = 0; r < BN; ++r) {
                    smem[warp_id][m][r] = acc[m][r];
                }
            }
        }
    }
    __syncthreads();

    // Parallel writeback across first M*BN threads
    int tid = threadIdx.x;
    if (tid < M * BN) {
        int m = tid / BN;
        int r = tid % BN;
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) tot += smem[w][m][r];
        Y[static_cast<size_t>(m) * stride_ym + (n0 + r)] = f32_to_bf16_rn(tot);
    }
}

extern "C" {

int mp31_quant_act_colmajor_bf16(
    const void* x, void* q, void* sa,
    int stride_xm, int M, int K, int M_PAD, int GK, void* stream_ptr
) {
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    int ng = K / GK;
    dim3 grid((M_PAD + 3) / 4, ng, 1);
    dim3 block(128, 1, 1);
    if (GK == 256) {
        quant_act_colmajor_kernel<1><<<grid, block, 0, stream>>>(
            (const uint16_t*)x, (uint8_t*)q, (float*)sa, stride_xm, M, K, M_PAD, GK);
    } else if (GK == 512) {
        quant_act_colmajor_kernel<2><<<grid, block, 0, stream>>>(
            (const uint16_t*)x, (uint8_t*)q, (float*)sa, stride_xm, M, K, M_PAD, GK);
    } else if (GK == 768) {
        quant_act_colmajor_kernel<3><<<grid, block, 0, stream>>>(
            (const uint16_t*)x, (uint8_t*)q, (float*)sa, stride_xm, M, K, M_PAD, GK);
    } else if (GK == 1280) {
        quant_act_colmajor_kernel<5><<<grid, block, 0, stream>>>(
            (const uint16_t*)x, (uint8_t*)q, (float*)sa, stride_xm, M, K, M_PAD, GK);
    } else {
        return -1;
    }
    return 0;
}

int mp31_quant_act_rowwise_bf16(
    const void* x, void* q, void* sa,
    int stride_xm, int M, int K, void* stream_ptr
) {
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dim3 grid((M + 3) / 4, 1, 1);
    dim3 block(128, 1, 1);
    quant_act_rowwise_bf16_kernel<<<grid, block, 0, stream>>>(
        (const uint16_t*)x, (uint8_t*)q, (float*)sa, stride_xm, M, K);
    return 0;
}

int mp31_fp8_blk32_smallm_bf16(
    const void* x, const void* w, const void* ws, void* y,
    int M, int N, int K,
    int stride_xm, int stride_wn, int stride_wsn, int stride_ym,
    int variant, void* stream_ptr
) {
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    if (M <= 0 || M > 8 || (N % 32) != 0 || (K % 256) != 0) return -1;
    if (variant == 0) {
        // BN=4, WARPS=4 -> 128 threads, N/4 CTAs
        dim3 grid(N / 4, 1, 1);
        dim3 block(128, 1, 1);
        if (M == 1) fp8_blk32_smallm_kernel<1, 4, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, M, N, K, stride_xm, stride_wn, stride_wsn, stride_ym);
        else if (M <= 4) fp8_blk32_smallm_kernel<4, 4, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, M, N, K, stride_xm, stride_wn, stride_wsn, stride_ym);
        else fp8_blk32_smallm_kernel<8, 4, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, M, N, K, stride_xm, stride_wn, stride_wsn, stride_ym);
    } else if (variant == 1) {
        // BN=8, WARPS=2 -> 64 threads, N/8 CTAs
        dim3 grid(N / 8, 1, 1);
        dim3 block(64, 1, 1);
        if (M == 1) fp8_blk32_smallm_kernel<1, 8, 2><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, M, N, K, stride_xm, stride_wn, stride_wsn, stride_ym);
        else if (M <= 4) fp8_blk32_smallm_kernel<4, 8, 2><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, M, N, K, stride_xm, stride_wn, stride_wsn, stride_ym);
        else fp8_blk32_smallm_kernel<8, 8, 2><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, M, N, K, stride_xm, stride_wn, stride_wsn, stride_ym);
    } else {
        // BN=2, WARPS=4 -> 128 threads, N/2 CTAs (extra parallelism for small N=512, 1280)
        dim3 grid(N / 2, 1, 1);
        dim3 block(128, 1, 1);
        if (M == 1) fp8_blk32_smallm_kernel<1, 2, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, M, N, K, stride_xm, stride_wn, stride_wsn, stride_ym);
        else if (M <= 4) fp8_blk32_smallm_kernel<4, 2, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, M, N, K, stride_xm, stride_wn, stride_wsn, stride_ym);
        else fp8_blk32_smallm_kernel<8, 2, 4><<<grid, block, 0, stream>>>((const uint16_t*)x, (const uint8_t*)w, (const float*)ws, (uint16_t*)y, M, N, K, stride_xm, stride_wn, stride_wsn, stride_ym);
    }
    return 0;
}

}
