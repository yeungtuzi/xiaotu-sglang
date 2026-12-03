// mp31_fp8_gemv.mu — Native MP31 (MTT S5000) [128, 128] Block-FP8 Small-M GEMV (M = 1..8)
// Replaces slow Triton per-token quant + w8a8_block_fp8_matmul for small M.
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float decode_e4m3fn(uint32_t b) {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    float v = 0.0f;
    if (exp == 0u) {
        if (mant != 0u) {
            v = ldexpf(static_cast<float>(mant), -9);
        }
    } else if (exp == 15u && mant == 7u) {
        v = 0.0f;  // E4M3FN NaN guard
    } else {
        v = (1.0f + static_cast<float>(mant) * 0.125f) * ldexpf(1.0f, static_cast<int>(exp) - 7);
    }
    return sign ? -v : v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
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

template <int TM>
__global__ void mp31_fp8_blk128_gemv_kernel(
    const uint16_t* __restrict__ x_bf16,      // [M, K]
    const uint8_t* __restrict__ w_fp8,        // [N, K]
    const float* __restrict__ w_scale,        // [cdiv(N, 128), K / 128]
    const uint16_t* __restrict__ bias_bf16,   // [N] or nullptr
    uint16_t* __restrict__ out_bf16,          // [M, N]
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

    const int n_u4 = K >> 4;  // 16 FP8 weights per uint4
    const uint4* w_u4_row = reinterpret_cast<const uint4*>(w_fp8 + static_cast<int64_t>(n) * K);
    const float* s_row = w_scale + static_cast<int64_t>(n >> 7) * scale_k;

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc[m] = 0.0f;
    }

    for (int u = lane; u < n_u4; u += 32) {
        const uint4 wv = __ldg(w_u4_row + u);
        const float sc = __ldg(s_row + (u >> 3));
        float w[16];
        decode_fp8x16(wv, lut_e4m3, w);

#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint4* x_u4_m = reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(m) * K);
            const uint4 x0 = __ldg(x_u4_m + (u * 2));
            const uint4 x1 = __ldg(x_u4_m + (u * 2 + 1));

            const float dot = dot16_fp32_bf16(w, x0, x1);
            acc[m] = fmaf(dot, sc, acc[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
    }

    if (lane == 0) {
        const float bval = (bias_bf16 != nullptr)
            ? __uint_as_float(static_cast<uint32_t>(bias_bf16[n]) << 16)
            : 0.0f;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            __mt_bfloat16 bf = __float2bfloat16_rn(acc[m] + bval);
            out_bf16[static_cast<int64_t>(m) * N + n] = *reinterpret_cast<const uint16_t*>(&bf);
        }
    }
}

__global__ void mp31_fp8_blk128_gemv_dyn_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    int M,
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

    const int n_u4 = K >> 4;
    const uint4* w_u4_row = reinterpret_cast<const uint4*>(w_fp8 + static_cast<int64_t>(n) * K);
    const float* s_row = w_scale + static_cast<int64_t>(n >> 7) * scale_k;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int u = lane; u < n_u4; u += 32) {
        const uint4 wv = __ldg(w_u4_row + u);
        const float sc = __ldg(s_row + (u >> 3));
        float w[16];
        decode_fp8x16(wv, lut_e4m3, w);

        for (int m = 0; m < M; ++m) {
            const uint4* x_u4_m = reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(m) * K);
            const uint4 x0 = __ldg(x_u4_m + (u * 2));
            const uint4 x1 = __ldg(x_u4_m + (u * 2 + 1));

            const float dot = dot16_fp32_bf16(w, x0, x1);
            acc[m] = fmaf(dot, sc, acc[m]);
        }
    }

    for (int m = 0; m < M; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
    }
    if (lane == 0) {
        const float bval = (bias_bf16 != nullptr)
            ? __uint_as_float(static_cast<uint32_t>(bias_bf16[n]) << 16)
            : 0.0f;
        for (int m = 0; m < M; ++m) {
            __mt_bfloat16 bf = __float2bfloat16_rn(acc[m] + bval);
            out_bf16[static_cast<int64_t>(m) * N + n] = *reinterpret_cast<const uint16_t*>(&bf);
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
    for (int m = 0; m < TM; ++m) {
        dot[m] = 0.0f;
    }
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
    for (int m = 0; m < TM; ++m) {
        acc[m] = fmaf(dot[m], sc, acc[m]);
    }
}

template <int TM>
__device__ __forceinline__ void store_fp8_row(
    int n,
    int lane,
    int N,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    float acc[TM]) {
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
    }
    if (lane == 0 && n < N) {
        const float bval = (bias_bf16 != nullptr)
            ? __uint_as_float(static_cast<uint32_t>(bias_bf16[n]) << 16)
            : 0.0f;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            __mt_bfloat16 bf = __float2bfloat16_rn(acc[m] + bval);
            out_bf16[static_cast<int64_t>(m) * N + n] = *reinterpret_cast<const uint16_t*>(&bf);
        }
    }
}

template <int TM>
__global__ void mp31_fp8_blk128_gemv_smem_kernel(
    const uint16_t* __restrict__ x_bf16,      // [M, K]
    const uint8_t* __restrict__ w_fp8,        // [N, K]
    const float* __restrict__ w_scale,        // [cdiv(N, 128), K / 128]
    const uint16_t* __restrict__ bias_bf16,   // [N] or nullptr
    uint16_t* __restrict__ out_bf16,          // [M, N]
    int N,
    int K,
    int scale_k) {
    const int tid = threadIdx.x;
    __shared__ float lut_e4m3[256];
    __shared__ uint32_t x_smem[TM][8][32];

    lut_e4m3[tid] = decode_e4m3fn(static_cast<uint32_t>(tid));
    __syncthreads();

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

    float acc0[TM];
    float acc1[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const int m_ld = tid >> 6;
    const int idx64 = tid & 63;
    const int ld_lane = idx64 >> 1;
    const int ld_half = idx64 & 1;
    const uint4* x_u4_m_ld = reinterpret_cast<const uint4*>(
        x_bf16 + static_cast<int64_t>(m_ld) * K);

    for (int u_base = 0; u_base < n_u4; u_base += 32) {
        if (m_ld < TM) {
            const int x_idx = (u_base << 1) + idx64;
            const uint4 xv = (x_idx < x_u4_total)
                ? __ldg(x_u4_m_ld + x_idx)
                : make_uint4(0u, 0u, 0u, 0u);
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

    store_fp8_row<TM>(n0, lane, N, bias_bf16, out_bf16, acc0);
    store_fp8_row<TM>(n1, lane, N, bias_bf16, out_bf16, acc1);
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
    if (M < 1 || M > 8 || N <= 0 || K <= 0 || (K & 127) != 0) return -1;
    if ((x_bf16 & 15) != 0 || (w_fp8 & 15) != 0) return -1;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_);
    const dim3 grid((N + 3) / 4, 1, 1);
    const dim3 block(128, 1, 1);
    const dim3 grid_smem((N + 15) / 16, 1, 1);
    const dim3 block_smem(256, 1, 1);
    const int scale_k = K >> 7;

    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_bf16);
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(w_fp8);
    const float* sp = reinterpret_cast<const float*>(w_scale);
    const uint16_t* bp = bias_bf16 ? reinterpret_cast<const uint16_t*>(bias_bf16) : nullptr;
    uint16_t* op = reinterpret_cast<uint16_t*>(out_bf16);

    switch (M) {
        case 1:
            mp31_fp8_blk128_gemv_kernel<1><<<grid, block, 0, stream>>>(xp, wp, sp, bp, op, N, K, scale_k);
            break;
        case 2:
            mp31_fp8_blk128_gemv_kernel<2><<<grid, block, 0, stream>>>(xp, wp, sp, bp, op, N, K, scale_k);
            break;
        case 3:
            mp31_fp8_blk128_gemv_smem_kernel<3><<<grid_smem, block_smem, 0, stream>>>(xp, wp, sp, bp, op, N, K, scale_k);
            break;
        case 4:
            mp31_fp8_blk128_gemv_smem_kernel<4><<<grid_smem, block_smem, 0, stream>>>(xp, wp, sp, bp, op, N, K, scale_k);
            break;
        case 8:
            mp31_fp8_blk128_gemv_kernel<8><<<grid, block, 0, stream>>>(xp, wp, sp, bp, op, N, K, scale_k);
            break;
        default:
            mp31_fp8_blk128_gemv_dyn_kernel<<<grid, block, 0, stream>>>(xp, wp, sp, bp, op, M, N, K, scale_k);
            break;
    }
    return static_cast<int>(musaGetLastError());
}
