// mp31_fp8_gemv.mu — Native MP31 (MTT S5000) [128, 128] Block-FP8 Small-M GEMV (M = 1..16) + Fused SwiGLU GEMV
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

// Branchless bit-exact E4M3FN decode (no ldexpf)
__device__ __forceinline__ float decode_e4m3fn(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24;
    const uint32_t body = b & 0x7Fu;
    if (body == 0u || body == 0x7Fu) return 0.0f;
    const uint32_t exp = body >> 3;
    const uint32_t mant = body & 0x7u;
    if (exp == 0u) {
        const float v = static_cast<float>(mant) * __uint_as_float(0x3b000000u);  // 2^-9
        return s ? -v : v;
    }
    return __uint_as_float(s | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __mt_bfloat16 bf = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&bf);
}

__device__ __forceinline__ void decode_fp8x4(
    uint32_t w_u32,
    const float* __restrict__ lut,
    float& w0, float& w1, float& w2, float& w3) {
    w0 = lut[(w_u32      ) & 0xFFu];
    w1 = lut[(w_u32 >>  8) & 0xFFu];
    w2 = lut[(w_u32 >> 16) & 0xFFu];
    w3 = lut[(w_u32 >> 24) & 0xFFu];
}

__device__ __forceinline__ void decode_fp8x16(
    const uint4& wv,
    const float* __restrict__ lut,
    float w[16]) {
    decode_fp8x4(wv.x, lut, w[ 0], w[ 1], w[ 2], w[ 3]);
    decode_fp8x4(wv.y, lut, w[ 4], w[ 5], w[ 6], w[ 7]);
    decode_fp8x4(wv.z, lut, w[ 8], w[ 9], w[10], w[11]);
    decode_fp8x4(wv.w, lut, w[12], w[13], w[14], w[15]);
}

__device__ __forceinline__ float dot4_fp32_bf162(
    float w0, float w1, float w2, float w3,
    uint32_t x_lo,
    uint32_t x_hi) {
    float acc = w0 * __uint_as_float((x_lo & 0xFFFFu) << 16);
    acc = fmaf(w1, __uint_as_float( x_lo & 0xFFFF0000u), acc);
    acc = fmaf(w2, __uint_as_float((x_hi & 0xFFFFu) << 16), acc);
    acc = fmaf(w3, __uint_as_float( x_hi & 0xFFFF0000u), acc);
    return acc;
}

__device__ __forceinline__ float dot16_fp32_bf16(
    const float w[16],
    const uint4& x0,
    const uint4& x1) {
    return dot4_fp32_bf162(w[ 0], w[ 1], w[ 2], w[ 3], x0.x, x0.y)
         + dot4_fp32_bf162(w[ 4], w[ 5], w[ 6], w[ 7], x0.z, x0.w)
         + dot4_fp32_bf162(w[ 8], w[ 9], w[10], w[11], x1.x, x1.y)
         + dot4_fp32_bf162(w[12], w[13], w[14], w[15], x1.z, x1.w);
}

// Tiled Block-128 FP8 GEMV supporting M=1..16 via gy=(M+3)/4 and TM=1..4
template <int TM>
__global__ void mp31_fp8_blk128_gemv_tiled_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    int M_total,
    int N,
    int K,
    int scale_k) {
    __shared__ float lut_e4m3[256];
    for (int i = threadIdx.x; i < 256; i += 128) {
        lut_e4m3[i] = decode_e4m3fn(static_cast<uint32_t>(i));
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;
    const int m0 = blockIdx.y * 4;

    const int n_u4 = K >> 4;
    const uint4* w_u4_row = reinterpret_cast<const uint4*>(w_fp8 + static_cast<int64_t>(n) * K);
    const float* s_row = w_scale + static_cast<int64_t>(n >> 7) * scale_k;

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int u = lane; u < n_u4; u += 32) {
        const uint4 wv = __ldg(w_u4_row + u);
        const float sc = __ldg(s_row + (u >> 3));
        float w[16];
        decode_fp8x16(wv, lut_e4m3, w);

#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gm = m0 + m;
            if (gm < M_total) {
                const uint4* x_u4_m = reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(gm) * K);
                const uint4 x0 = __ldg(x_u4_m + (u * 2));
                const uint4 x1 = __ldg(x_u4_m + (u * 2 + 1));
                acc[m] = fmaf(dot16_fp32_bf16(w, x0, x1), sc, acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = warp_reduce_sum(acc[m]);

    if (lane == 0) {
        const float bval = (bias_bf16 != nullptr)
            ? __uint_as_float(static_cast<uint32_t>(__ldg(bias_bf16 + n)) << 16)
            : 0.0f;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gm = m0 + m;
            if (gm < M_total) {
                out_bf16[static_cast<int64_t>(gm) * N + n] = f32_to_bf16_bits(acc[m] + bval);
            }
        }
    }
}

template <int TM>
__device__ __forceinline__ void accum_fp8_row_smem(
    uint4 wv,
    float sc,
    int lane,
    const float* __restrict__ lut,
    const uint32_t (&x_smem)[TM][8][32],
    float acc[TM]) {
    float dot[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) dot[m] = 0.0f;
    const uint32_t wq[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float fw0, fw1, fw2, fw3;
        decode_fp8x4(wq[q], lut, fw0, fw1, fw2, fw3);
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            dot[m] += dot4_fp32_bf162(
                fw0, fw1, fw2, fw3,
                x_smem[m][q * 2][lane],
                x_smem[m][q * 2 + 1][lane]);
        }
    }
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = fmaf(dot[m], sc, acc[m]);
}

template <int TM>
__device__ __forceinline__ void store_fp8_row_tiled(
    int n,
    int lane,
    int m0,
    int M_total,
    int N,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    float acc[TM]) {
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = warp_reduce_sum(acc[m]);
    if (lane == 0 && n < N) {
        const float bval = (bias_bf16 != nullptr)
            ? __uint_as_float(static_cast<uint32_t>(__ldg(bias_bf16 + n)) << 16)
            : 0.0f;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gm = m0 + m;
            if (gm < M_total) {
                out_bf16[static_cast<int64_t>(gm) * N + n] = f32_to_bf16_bits(acc[m] + bval);
            }
        }
    }
}

template <int TM>
__global__ void mp31_fp8_blk128_gemv_smem_tiled_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    int M_total,
    int N,
    int K,
    int scale_k) {
    const int tid = threadIdx.x;
    __shared__ float lut_e4m3[256];
    __shared__ uint32_t x_smem[TM][8][32];

    lut_e4m3[tid] = decode_e4m3fn(static_cast<uint32_t>(tid));
    __syncthreads();

    const int m0 = blockIdx.y * 4;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n0 = blockIdx.x * 16 + warp_id * 2;
    const int n1 = n0 + 1;
    const bool valid0 = (n0 < N);
    const bool valid1 = (n1 < N);

    const int n_u4 = K >> 4;
    const int x_u4_total = K >> 3;
    const uint4* w0_u4 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<int64_t>(n0) * K);
    const uint4* w1_u4 = reinterpret_cast<const uint4*>(w_fp8 + static_cast<int64_t>(n1) * K);
    const float* s0_row = w_scale + static_cast<int64_t>(n0 >> 7) * scale_k;

    float acc0[TM], acc1[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const int m_ld = tid >> 6;
    const int gm_ld = m0 + m_ld;
    const int idx64 = tid & 63;
    const int ld_lane = idx64 >> 1;
    const int ld_half = idx64 & 1;

    for (int u_base = 0; u_base < n_u4; u_base += 32) {
        if (m_ld < TM) {
            const int x_idx = (u_base << 1) + idx64;
            uint4 xv = make_uint4(0u, 0u, 0u, 0u);
            if (gm_ld < M_total && x_idx < x_u4_total) {
                const uint4* x_u4_m_ld = reinterpret_cast<const uint4*>(
                    x_bf16 + static_cast<int64_t>(gm_ld) * K);
                xv = __ldg(x_u4_m_ld + x_idx);
            }
            const int s_off = ld_half << 2;
            x_smem[m_ld][s_off + 0][ld_lane] = xv.x;
            x_smem[m_ld][s_off + 1][ld_lane] = xv.y;
            x_smem[m_ld][s_off + 2][ld_lane] = xv.z;
            x_smem[m_ld][s_off + 3][ld_lane] = xv.w;
        }
        __syncthreads();

        const int u = u_base + lane;
        if (u < n_u4 && valid0) {
            const float sc = __ldg(s0_row + (u >> 3));
            const uint4 wv0 = __ldg(w0_u4 + u);
            accum_fp8_row_smem<TM>(wv0, sc, lane, lut_e4m3, x_smem, acc0);
            if (valid1) {
                const uint4 wv1 = __ldg(w1_u4 + u);
                accum_fp8_row_smem<TM>(wv1, sc, lane, lut_e4m3, x_smem, acc1);
            }
        }
        __syncthreads();
    }

    store_fp8_row_tiled<TM>(n0, lane, m0, M_total, N, bias_bf16, out_bf16, acc0);
    store_fp8_row_tiled<TM>(n1, lane, m0, M_total, N, bias_bf16, out_bf16, acc1);
}

// Fused Gate+Up [128, 128] Block-FP8 GEMV + SiLU*Up for shared_expert (M = 1..16)
// grid = (I, cdiv(M, 4)), block = 256 (8 warps/CTA; each CTA reads x once across K and handles row i & I+i)
template <int TM>
__global__ void mp31_fp8_blk128_gemv_swiglu_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_gu_fp8,
    const float* __restrict__ w_gu_scale,
    uint16_t* __restrict__ out_bf16,
    int M_total,
    int I,
    int K,
    int scale_k) {
    const int i = blockIdx.x;
    if (i >= I) return;
    const int m0 = blockIdx.y * 4;

    __shared__ float lut_e4m3[256];
    lut_e4m3[threadIdx.x] = decode_e4m3fn(static_cast<uint32_t>(threadIdx.x));
    __syncthreads();

    const int n_u4 = K >> 4;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(w_gu_fp8 + static_cast<int64_t>(i) * K);
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(w_gu_fp8 + static_cast<int64_t>(I + i) * K);
    const float* sg_row = w_gu_scale + static_cast<int64_t>(i >> 7) * scale_k;
    const float* su_row = w_gu_scale + static_cast<int64_t>((I + i) >> 7) * scale_k;

    float acc_g[TM], acc_u[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    for (int u = threadIdx.x; u < n_u4; u += 256) {
        const uint4 gwv = __ldg(wg_u4 + u);
        const uint4 uwv = __ldg(wu_u4 + u);
        const float scg = __ldg(sg_row + (u >> 3));
        const float scu = __ldg(su_row + (u >> 3));
        float gw[16], uw[16];
        decode_fp8x16(gwv, lut_e4m3, gw);
        decode_fp8x16(uwv, lut_e4m3, uw);

#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gm = m0 + m;
            if (gm < M_total) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(gm) * K);
                const uint4 x0 = __ldg(x_u4 + (u * 2));
                const uint4 x1 = __ldg(x_u4 + (u * 2 + 1));
                acc_g[m] = fmaf(dot16_fp32_bf16(gw, x0, x1), scg, acc_g[m]);
                acc_u[m] = fmaf(dot16_fp32_bf16(uw, x0, x1), scu, acc_u[m]);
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
            const float silu_g = g / (1.0f + __expf(-g));
            out_bf16[static_cast<int64_t>(gm) * I + i] = f32_to_bf16_bits(silu_g * u);
        }
    }
}

}  // namespace

extern "C" int mp31_fp8_blk128_gemv(
    uintptr_t stream_,
    uintptr_t x_bf16,
    uintptr_t w_fp8,
    uintptr_t w_scale,
    uintptr_t bias_bf16,
    uintptr_t out_bf16,
    int M,
    int N,
    int K) {
    if (M < 1 || M > 16 || N <= 0 || K <= 0 || (K & 127) != 0) return -1;
    if ((x_bf16 & 15) != 0 || (w_fp8 & 15) != 0) return -1;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_);
    const int gy = (M + 3) / 4;
    const dim3 grid((N + 3) / 4, gy, 1);
    const dim3 block(128, 1, 1);
    const dim3 grid_smem((N + 15) / 16, gy, 1);
    const dim3 block_smem(256, 1, 1);
    const int scale_k = K >> 7;

    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_bf16);
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(w_fp8);
    const float* sp = reinterpret_cast<const float*>(w_scale);
    const uint16_t* bp = bias_bf16 ? reinterpret_cast<const uint16_t*>(bias_bf16) : nullptr;
    uint16_t* op = reinterpret_cast<uint16_t*>(out_bf16);

    if (M <= 1) {
        mp31_fp8_blk128_gemv_tiled_kernel<1><<<grid, block, 0, stream>>>(xp, wp, sp, bp, op, M, N, K, scale_k);
    } else if (M <= 2) {
        mp31_fp8_blk128_gemv_tiled_kernel<2><<<grid, block, 0, stream>>>(xp, wp, sp, bp, op, M, N, K, scale_k);
    } else if (M == 3) {
        mp31_fp8_blk128_gemv_smem_tiled_kernel<3><<<grid_smem, block_smem, 0, stream>>>(xp, wp, sp, bp, op, M, N, K, scale_k);
    } else {
        mp31_fp8_blk128_gemv_smem_tiled_kernel<4><<<grid_smem, block_smem, 0, stream>>>(xp, wp, sp, bp, op, M, N, K, scale_k);
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int mp31_fp8_blk128_gemv_swiglu(
    uintptr_t stream_,
    uintptr_t x_bf16,
    uintptr_t w_gu_fp8,
    uintptr_t w_gu_scale,
    uintptr_t out_bf16,
    int M,
    int I,
    int K) {
    if (M < 1 || M > 16 || I <= 0 || K <= 0 || (I & 127) != 0 || (K & 127) != 0) return -1;
    if ((x_bf16 & 15) != 0 || (w_gu_fp8 & 15) != 0) return -1;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_);
    const int gy = (M + 3) / 4;
    const dim3 grid(I, gy, 1);
    const dim3 block(256, 1, 1);
    const int scale_k = K >> 7;

    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_bf16);
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(w_gu_fp8);
    const float* sp = reinterpret_cast<const float*>(w_gu_scale);
    uint16_t* op = reinterpret_cast<uint16_t*>(out_bf16);

    if (M <= 1) mp31_fp8_blk128_gemv_swiglu_kernel<1><<<grid, block, 0, stream>>>(xp, wp, sp, op, M, I, K, scale_k);
    else if (M <= 2) mp31_fp8_blk128_gemv_swiglu_kernel<2><<<grid, block, 0, stream>>>(xp, wp, sp, op, M, I, K, scale_k);
    else if (M <= 3) mp31_fp8_blk128_gemv_swiglu_kernel<3><<<grid, block, 0, stream>>>(xp, wp, sp, op, M, I, K, scale_k);
    else mp31_fp8_blk128_gemv_swiglu_kernel<4><<<grid, block, 0, stream>>>(xp, wp, sp, op, M, I, K, scale_k);

    return static_cast<int>(musaGetLastError());
}
