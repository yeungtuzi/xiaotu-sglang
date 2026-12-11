// mp31_hc_fused.mu — Native MP31 (MTT S5000) Fused HyperConnection Kernels (M = 1..16, BF16 + optional FP8 Mix)
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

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

__device__ __forceinline__ uint32_t pack_bf162(float lo, float hi) {
    return static_cast<uint32_t>(f2b_bits(lo)) | (static_cast<uint32_t>(f2b_bits(hi)) << 16);
}

__device__ __forceinline__ float decode_e4m3fn(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24;
    const uint32_t body = b & 0x7Fu;
    if (body == 0u || body == 0x7Fu) return 0.0f;
    const uint32_t exp = body >> 3;
    const uint32_t mant = body & 0x7u;
    if (exp == 0u) {
        const float v = static_cast<float>(mant) * __uint_as_float(0x3b000000u);
        return s ? -v : v;
    }
    return __uint_as_float(s | ((exp + 120u) << 23) | (mant << 20));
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

__device__ __forceinline__ float dot8_bf16_f32(uint4 w, float4 h0, float4 h1) {
    float a0 = b2f_lo(w.x) * h0.x;
    float a1 = b2f_hi(w.x) * h0.y;
    a0 = fmaf(b2f_lo(w.y), h0.z, a0);
    a1 = fmaf(b2f_hi(w.y), h0.w, a1);
    a0 = fmaf(b2f_lo(w.z), h1.x, a0);
    a1 = fmaf(b2f_hi(w.z), h1.y, a1);
    a0 = fmaf(b2f_lo(w.w), h1.z, a0);
    a1 = fmaf(b2f_hi(w.w), h1.w, a1);
    return a0 + a1;
}

__device__ __forceinline__ float dot16_fp8_bf16(
    uint4 w_u8x16,
    const float* __restrict__ lut,
    uint4 x0,
    uint4 x1) {
    float acc = 0.0f;
    const uint32_t wu[4] = {w_u8x16.x, w_u8x16.y, w_u8x16.z, w_u8x16.w};
    const uint32_t xu[4] = {x0.x, x0.y, x0.z, x0.w};
    const uint32_t xv[4] = {x1.x, x1.y, x1.z, x1.w};
    for (int i = 0; i < 2; ++i) {
        const uint32_t w = wu[i];
        const uint32_t xa = xu[i * 2];
        const uint32_t xb = xu[i * 2 + 1];
        acc = fmaf(lut[(w      ) & 0xFFu], b2f_lo(xa), acc);
        acc = fmaf(lut[(w >>  8) & 0xFFu], b2f_hi(xa), acc);
        acc = fmaf(lut[(w >> 16) & 0xFFu], b2f_lo(xb), acc);
        acc = fmaf(lut[(w >> 24) & 0xFFu], b2f_hi(xb), acc);
    }
    for (int i = 0; i < 2; ++i) {
        const uint32_t w = wu[2 + i];
        const uint32_t xa = xv[i * 2];
        const uint32_t xb = xv[i * 2 + 1];
        acc = fmaf(lut[(w      ) & 0xFFu], b2f_lo(xa), acc);
        acc = fmaf(lut[(w >>  8) & 0xFFu], b2f_hi(xa), acc);
        acc = fmaf(lut[(w >> 16) & 0xFFu], b2f_lo(xb), acc);
        acc = fmaf(lut[(w >> 24) & 0xFFu], b2f_hi(xb), acc);
    }
    return acc;
}

__device__ __forceinline__ float dot16_fp8_f32(
    uint4 w_u8x16,
    const float* __restrict__ lut,
    float4 h0,
    float4 h1,
    float4 h2,
    float4 h3) {
    const uint32_t wu[4] = {w_u8x16.x, w_u8x16.y, w_u8x16.z, w_u8x16.w};
    const float4 hs[4] = {h0, h1, h2, h3};
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w = wu[i];
        acc = fmaf(lut[(w      ) & 0xFFu], hs[i].x, acc);
        acc = fmaf(lut[(w >>  8) & 0xFFu], hs[i].y, acc);
        acc = fmaf(lut[(w >> 16) & 0xFFu], hs[i].z, acc);
        acc = fmaf(lut[(w >> 24) & 0xFFu], hs[i].w, acc);
    }
    return acc;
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

template <int TM>
__global__ void mp31_hc_down_silu_kernel(
    const uint16_t* __restrict__ x_norm,
    const uint16_t* __restrict__ w_down,
    float* __restrict__ h_out,
    int M_total,
    int K,
    int L,
    float inv_hc) {
    const int l = blockIdx.x;
    if (l >= L) return;
    const int m0 = blockIdx.y * 4;

    const int n_u4 = K >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_down + static_cast<int64_t>(l) * K);

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int u = threadIdx.x; u < n_u4; u += 256) {
        const uint4 wv = __ldg(w_u4 + u);
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gm = m0 + m;
            if (gm < M_total) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(x_norm + static_cast<int64_t>(gm) * K);
                acc[m] += dot8_bf16(__ldg(x_u4 + u), wv);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = warp_reduce_sum(acc[m]);

    __shared__ float sm[8][TM];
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
            float s = (sm[0][m] + sm[1][m] + sm[2][m] + sm[3][m] +
                       sm[4][m] + sm[5][m] + sm[6][m] + sm[7][m]) * inv_hc;
            h_out[static_cast<int64_t>(gm) * L + l] = s / (1.0f + expf(-s));
        }
    }
}

template <int TM>
__global__ void mp31_hc_down_silu_fp8_kernel(
    const uint16_t* __restrict__ x_norm,
    const uint8_t* __restrict__ w_down_u8,
    const float* __restrict__ s_down_f32,
    float* __restrict__ h_out,
    int M_total,
    int K,
    int L,
    float inv_hc) {
    const int l = blockIdx.x;
    if (l >= L) return;
    const int m0 = blockIdx.y * 4;

    __shared__ float lut_e4m3[256];
    lut_e4m3[threadIdx.x] = decode_e4m3fn(static_cast<uint32_t>(threadIdx.x));
    __syncthreads();

    const int n_u4 = K >> 4;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_down_u8 + static_cast<int64_t>(l) * K);

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    for (int u = threadIdx.x; u < n_u4; u += 256) {
        const uint4 wv = __ldg(w_u4 + u);
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gm = m0 + m;
            if (gm < M_total) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(x_norm + static_cast<int64_t>(gm) * K);
                acc[m] += dot16_fp8_bf16(wv, lut_e4m3, __ldg(x_u4 + u * 2), __ldg(x_u4 + u * 2 + 1));
            }
        }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = warp_reduce_sum(acc[m]);

    __shared__ float sm[8][TM];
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
            const float w_sc = __ldg(s_down_f32 + l);
            float s = (sm[0][m] + sm[1][m] + sm[2][m] + sm[3][m] +
                       sm[4][m] + sm[5][m] + sm[6][m] + sm[7][m]) * w_sc * inv_hc;
            h_out[static_cast<int64_t>(gm) * L + l] = s / (1.0f + expf(-s));
        }
    }
}

template <int TM>
__global__ void mp31_hc_up_sigmoid_mix_w4_kernel(
    const float* __restrict__ h_f32,
    const uint16_t* __restrict__ w_up,
    const uint16_t* __restrict__ x_norm,
    uint16_t* __restrict__ out,
    int M_total,
    int hs,
    int L,
    int hc,
    float inv_hc) {
    extern __shared__ float sh_h[];
    const int m0 = blockIdx.y * 4;
    const int rows_here = (M_total - m0) < TM ? (M_total - m0) : TM;
    const int total_h4 = (rows_here * L) >> 2;
    const float4* h_f4 = reinterpret_cast<const float4*>(h_f32 + static_cast<int64_t>(m0) * L);
    float4* sh_f4 = reinterpret_cast<float4*>(sh_h);
    for (int idx = threadIdx.x; idx < total_h4; idx += 128) {
        sh_f4[idx] = __ldg(h_f4 + idx);
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c = lane >> 3;
    const int sl = lane & 7;
    const int j = blockIdx.x * 4 + warp_id;
    const int n_u4 = L >> 3;
    const int K_total = hc * hs;

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    if (j < hs && c < hc) {
        const uint4* w_row = reinterpret_cast<const uint4*>(
            w_up + static_cast<int64_t>(c * hs + j) * L);
        for (int u = sl; u < n_u4; u += 8) {
            const uint4 wv = __ldg(w_row + u);
            const int k0 = u << 3;
#pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (m0 + m < M_total) {
                    const float4 h0 = *reinterpret_cast<const float4*>(&sh_h[m * L + k0]);
                    const float4 h1 = *reinterpret_cast<const float4*>(&sh_h[m * L + k0 + 4]);
                    acc[m] += dot8_bf16_f32(wv, h0, h1);
                }
            }
        }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc[m] = subwarp8_reduce_sum(acc[m]);
        float term = 0.0f;
        if (sl == 0 && j < hs && c < hc && (m0 + m < M_total)) {
            const float sig = 1.0f / (1.0f + expf(-acc[m]));
            const float xv = __uint_as_float(
                static_cast<uint32_t>(__ldg(x_norm + static_cast<int64_t>(m0 + m) * K_total + c * hs + j)) << 16);
            term = sig * xv;
        }
        term += __shfl_xor_sync(0xffffffffu, term, 8);
        term += __shfl_xor_sync(0xffffffffu, term, 16);
        if (lane == 0 && j < hs && (m0 + m < M_total)) {
            out[static_cast<int64_t>(m0 + m) * hs + j] = f2b_bits(term * inv_hc);
        }
    }
}

template <int TM>
__global__ void mp31_hc_up_sigmoid_mix_fp8_w4_kernel(
    const float* __restrict__ h_f32,
    const uint8_t* __restrict__ w_up_u8,
    const float* __restrict__ s_up_f32,
    const uint16_t* __restrict__ x_norm,
    uint16_t* __restrict__ out,
    int M_total,
    int hs,
    int L,
    int hc,
    float inv_hc) {
    extern __shared__ float sh_dyn[];
    float* lut_e4m3 = sh_dyn;  // 256 floats
    float* sh_h = sh_dyn + 256;

    const int tid = threadIdx.x;
    lut_e4m3[tid] = decode_e4m3fn(static_cast<uint32_t>(tid));
    lut_e4m3[tid + 128] = decode_e4m3fn(static_cast<uint32_t>(tid + 128));

    const int m0 = blockIdx.y * 4;
    const int rows_here = (M_total - m0) < TM ? (M_total - m0) : TM;
    const int total_h4 = (rows_here * L) >> 2;
    const float4* h_f4 = reinterpret_cast<const float4*>(h_f32 + static_cast<int64_t>(m0) * L);
    float4* sh_f4 = reinterpret_cast<float4*>(sh_h);
    for (int idx = tid; idx < total_h4; idx += 128) {
        sh_f4[idx] = __ldg(h_f4 + idx);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int c = lane >> 3;
    const int sl = lane & 7;
    const int j = blockIdx.x * 4 + warp_id;
    const int n_u4 = L >> 4;  // 16 FP8 weights per uint4
    const int K_total = hc * hs;

    float acc[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    if (j < hs && c < hc) {
        const uint4* w_row = reinterpret_cast<const uint4*>(
            w_up_u8 + static_cast<int64_t>(c * hs + j) * L);
        for (int u = sl; u < n_u4; u += 8) {
            const uint4 wv = __ldg(w_row + u);
            const int k0 = u << 4;
#pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (m0 + m < M_total) {
                    const float4 h0 = *reinterpret_cast<const float4*>(&sh_h[m * L + k0 + 0]);
                    const float4 h1 = *reinterpret_cast<const float4*>(&sh_h[m * L + k0 + 4]);
                    const float4 h2 = *reinterpret_cast<const float4*>(&sh_h[m * L + k0 + 8]);
                    const float4 h3 = *reinterpret_cast<const float4*>(&sh_h[m * L + k0 + 12]);
                    acc[m] += dot16_fp8_f32(wv, lut_e4m3, h0, h1, h2, h3);
                }
            }
        }
    }

    const float w_sc = (j < hs && c < hc) ? __ldg(s_up_f32 + c * hs + j) : 1.0f;
#pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc[m] = subwarp8_reduce_sum(acc[m]) * w_sc;
        float term = 0.0f;
        if (sl == 0 && j < hs && c < hc && (m0 + m < M_total)) {
            const float sig = 1.0f / (1.0f + expf(-acc[m]));
            const float xv = __uint_as_float(
                static_cast<uint32_t>(__ldg(x_norm + static_cast<int64_t>(m0 + m) * K_total + c * hs + j)) << 16);
            term = sig * xv;
        }
        term += __shfl_xor_sync(0xffffffffu, term, 8);
        term += __shfl_xor_sync(0xffffffffu, term, 16);
        if (lane == 0 && j < hs && (m0 + m < M_total)) {
            out[static_cast<int64_t>(m0 + m) * hs + j] = f2b_bits(term * inv_hc);
        }
    }
}

__global__ void mp31_hc_inject_combine_kernel(
    const uint16_t* __restrict__ x_norm,
    const uint16_t* __restrict__ w_inj,
    const uint16_t* __restrict__ residual,
    const uint16_t* __restrict__ block_out,
    uint16_t* __restrict__ out,
    int hs,
    int hc,
    float inv_hc) {
    const int m = blockIdx.x;
    const int K = hc * hs;
    const int n_u4 = K >> 3;
    const int n_hs_u4 = hs >> 3;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_norm + static_cast<int64_t>(m) * K);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_inj);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int u = threadIdx.x; u < n_u4; u += 512) {
        const uint4 xv = __ldg(x_u4 + u);
        acc0 += dot8_bf16(xv, __ldg(w_u4 + u));
        acc1 += dot8_bf16(xv, __ldg(w_u4 + n_u4 + u));
        acc2 += dot8_bf16(xv, __ldg(w_u4 + 2 * n_u4 + u));
        acc3 += dot8_bf16(xv, __ldg(w_u4 + 3 * n_u4 + u));
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    acc2 = warp_reduce_sum(acc2);
    acc3 = warp_reduce_sum(acc3);

    __shared__ float sh_red[16][4];
    __shared__ float sh_gate[4];
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        sh_red[warp_id][0] = acc0;
        sh_red[warp_id][1] = acc1;
        sh_red[warp_id][2] = acc2;
        sh_red[warp_id][3] = acc3;
    }
    __syncthreads();

    if (threadIdx.x < 4) {
        const int c = threadIdx.x;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) s += sh_red[w][c];
        sh_gate[c] = 2.0f / (1.0f + expf(-(s * inv_hc)));
    }
    __syncthreads();

    const uint4* res_u4 = reinterpret_cast<const uint4*>(residual + static_cast<int64_t>(m) * K);
    const uint4* bo_u4 = reinterpret_cast<const uint4*>(block_out + static_cast<int64_t>(m) * hs);
    uint4* out_u4 = reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * K);

    for (int u = threadIdx.x; u < n_u4; u += 512) {
        int c = 0;
        int uh = u;
        if (uh >= n_hs_u4) { uh -= n_hs_u4; c = 1; }
        if (uh >= n_hs_u4) { uh -= n_hs_u4; c = 2; }
        if (uh >= n_hs_u4) { uh -= n_hs_u4; c = 3; }

        const float g = sh_gate[c];
        const uint4 rv = __ldg(res_u4 + u);
        const uint4 bv = __ldg(bo_u4 + uh);

        uint4 ov;
        ov.x = pack_bf162(fmaf(b2f_lo(bv.x), g, b2f_lo(rv.x)), fmaf(b2f_hi(bv.x), g, b2f_hi(rv.x)));
        ov.y = pack_bf162(fmaf(b2f_lo(bv.y), g, b2f_lo(rv.y)), fmaf(b2f_hi(bv.y), g, b2f_hi(rv.y)));
        ov.z = pack_bf162(fmaf(b2f_lo(bv.z), g, b2f_lo(rv.z)), fmaf(b2f_hi(bv.z), g, b2f_hi(rv.z)));
        ov.w = pack_bf162(fmaf(b2f_lo(bv.w), g, b2f_lo(rv.w)), fmaf(b2f_hi(bv.w), g, b2f_hi(rv.w)));
        out_u4[u] = ov;
    }
}

}  // namespace

extern "C" int mp31_hc_down_silu_run(
    uintptr_t stream_,
    uintptr_t x_norm_bf16,
    uintptr_t w_down_bf16,
    uintptr_t h_out_f32,
    int M,
    int K,
    int L,
    int hc) {
    if (M < 1 || M > 16 || K <= 0 || L <= 0 || hc <= 0 || (K & 7) != 0) return -1;
    if ((x_norm_bf16 & 15) != 0 || (w_down_bf16 & 15) != 0) return -1;

    musaStream_t s = reinterpret_cast<musaStream_t>(stream_);
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_norm_bf16);
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(w_down_bf16);
    float* hp = reinterpret_cast<float*>(h_out_f32);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int gy = (M + 3) / 4;
    const dim3 grid(L, gy, 1);
    const dim3 block(256, 1, 1);

    if (M <= 1) {
        mp31_hc_down_silu_kernel<1><<<grid, block, 0, s>>>(xp, wp, hp, M, K, L, inv_hc);
    } else if (M <= 2) {
        mp31_hc_down_silu_kernel<2><<<grid, block, 0, s>>>(xp, wp, hp, M, K, L, inv_hc);
    } else if (M <= 3) {
        mp31_hc_down_silu_kernel<3><<<grid, block, 0, s>>>(xp, wp, hp, M, K, L, inv_hc);
    } else {
        mp31_hc_down_silu_kernel<4><<<grid, block, 0, s>>>(xp, wp, hp, M, K, L, inv_hc);
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int mp31_hc_up_sigmoid_mix_run(
    uintptr_t stream_,
    uintptr_t h_f32,
    uintptr_t w_up_bf16,
    uintptr_t x_norm_bf16,
    uintptr_t out_bf16,
    int M,
    int hs,
    int L,
    int hc) {
    if (M < 1 || M > 16 || hs <= 0 || L <= 0 || hc != 4 || (L & 7) != 0) return -1;
    if ((w_up_bf16 & 15) != 0 || (h_f32 & 15) != 0) return -1;

    musaStream_t s = reinterpret_cast<musaStream_t>(stream_);
    const float* hp = reinterpret_cast<const float*>(h_f32);
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(w_up_bf16);
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_norm_bf16);
    uint16_t* op = reinterpret_cast<uint16_t*>(out_bf16);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int gy = (M + 3) / 4;
    const dim3 grid((hs + 3) / 4, gy, 1);
    const dim3 block(128, 1, 1);
    const int tm = M < 4 ? M : 4;
    const size_t smem = static_cast<size_t>(tm) * L * sizeof(float);

    if (M <= 1) {
        mp31_hc_up_sigmoid_mix_w4_kernel<1><<<grid, block, smem, s>>>(hp, wp, xp, op, M, hs, L, hc, inv_hc);
    } else if (M <= 2) {
        mp31_hc_up_sigmoid_mix_w4_kernel<2><<<grid, block, smem, s>>>(hp, wp, xp, op, M, hs, L, hc, inv_hc);
    } else if (M <= 3) {
        mp31_hc_up_sigmoid_mix_w4_kernel<3><<<grid, block, smem, s>>>(hp, wp, xp, op, M, hs, L, hc, inv_hc);
    } else {
        mp31_hc_up_sigmoid_mix_w4_kernel<4><<<grid, block, smem, s>>>(hp, wp, xp, op, M, hs, L, hc, inv_hc);
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int mp31_hc_mix_fused_run(
    uintptr_t stream_,
    uintptr_t x_norm_bf16,
    uintptr_t w_down_bf16,
    uintptr_t w_up_bf16,
    uintptr_t h_tmp_f32,
    uintptr_t out_bf16,
    int M,
    int hs,
    int L,
    int hc) {
    int rc = mp31_hc_down_silu_run(stream_, x_norm_bf16, w_down_bf16, h_tmp_f32, M, hc * hs, L, hc);
    if (rc != 0) return rc;
    return mp31_hc_up_sigmoid_mix_run(stream_, h_tmp_f32, w_up_bf16, x_norm_bf16, out_bf16, M, hs, L, hc);
}

extern "C" int mp31_hc_mix_fp8_fused_run(
    uintptr_t stream_,
    uintptr_t x_norm_bf16,
    uintptr_t w_down_fp8,
    uintptr_t s_down_f32,
    uintptr_t w_up_fp8,
    uintptr_t s_up_f32,
    uintptr_t h_tmp_f32,
    uintptr_t out_bf16,
    int M,
    int hs,
    int L,
    int hc) {
    const int K = hc * hs;
    if (M < 1 || M > 16 || hs <= 0 || L <= 0 || hc != 4 || (K & 15) != 0 || (L & 15) != 0) return -1;
    if ((x_norm_bf16 & 15) != 0 || (w_down_fp8 & 15) != 0 || (w_up_fp8 & 15) != 0 || (h_tmp_f32 & 15) != 0) return -1;

    musaStream_t s = reinterpret_cast<musaStream_t>(stream_);
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_norm_bf16);
    const uint8_t* wdp = reinterpret_cast<const uint8_t*>(w_down_fp8);
    const float* sdp = reinterpret_cast<const float*>(s_down_f32);
    const uint8_t* wup = reinterpret_cast<const uint8_t*>(w_up_fp8);
    const float* sup = reinterpret_cast<const float*>(s_up_f32);
    float* hp = reinterpret_cast<float*>(h_tmp_f32);
    uint16_t* op = reinterpret_cast<uint16_t*>(out_bf16);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int gy = (M + 3) / 4;

    if (M <= 1) mp31_hc_down_silu_fp8_kernel<1><<<dim3(L, gy, 1), dim3(256, 1, 1), 0, s>>>(xp, wdp, sdp, hp, M, K, L, inv_hc);
    else if (M <= 2) mp31_hc_down_silu_fp8_kernel<2><<<dim3(L, gy, 1), dim3(256, 1, 1), 0, s>>>(xp, wdp, sdp, hp, M, K, L, inv_hc);
    else if (M <= 3) mp31_hc_down_silu_fp8_kernel<3><<<dim3(L, gy, 1), dim3(256, 1, 1), 0, s>>>(xp, wdp, sdp, hp, M, K, L, inv_hc);
    else mp31_hc_down_silu_fp8_kernel<4><<<dim3(L, gy, 1), dim3(256, 1, 1), 0, s>>>(xp, wdp, sdp, hp, M, K, L, inv_hc);

    const int tm = M < 4 ? M : 4;
    const size_t smem = (256 + static_cast<size_t>(tm) * L) * sizeof(float);
    const dim3 grid_up((hs + 3) / 4, gy, 1);
    if (M <= 1) mp31_hc_up_sigmoid_mix_fp8_w4_kernel<1><<<grid_up, dim3(128, 1, 1), smem, s>>>(hp, wup, sup, xp, op, M, hs, L, hc, inv_hc);
    else if (M <= 2) mp31_hc_up_sigmoid_mix_fp8_w4_kernel<2><<<grid_up, dim3(128, 1, 1), smem, s>>>(hp, wup, sup, xp, op, M, hs, L, hc, inv_hc);
    else if (M <= 3) mp31_hc_up_sigmoid_mix_fp8_w4_kernel<3><<<grid_up, dim3(128, 1, 1), smem, s>>>(hp, wup, sup, xp, op, M, hs, L, hc, inv_hc);
    else mp31_hc_up_sigmoid_mix_fp8_w4_kernel<4><<<grid_up, dim3(128, 1, 1), smem, s>>>(hp, wup, sup, xp, op, M, hs, L, hc, inv_hc);
    return static_cast<int>(musaGetLastError());
}

extern "C" int mp31_hc_inject_combine_run(
    uintptr_t stream_,
    uintptr_t x_norm_bf16,
    uintptr_t w_inj_bf16,
    uintptr_t residual_bf16,
    uintptr_t block_out_bf16,
    uintptr_t out_bf16,
    int M,
    int hs,
    int hc) {
    if (M < 1 || M > 16 || hs <= 0 || hc != 4 || (hs & 7) != 0) return -1;
    if ((x_norm_bf16 & 15) != 0 || (w_inj_bf16 & 15) != 0 || (residual_bf16 & 15) != 0 ||
        (block_out_bf16 & 15) != 0 || (out_bf16 & 15) != 0) return -1;

    musaStream_t s = reinterpret_cast<musaStream_t>(stream_);
    mp31_hc_inject_combine_kernel<<<dim3(M, 1, 1), dim3(512, 1, 1), 0, s>>>(
        reinterpret_cast<const uint16_t*>(x_norm_bf16),
        reinterpret_cast<const uint16_t*>(w_inj_bf16),
        reinterpret_cast<const uint16_t*>(residual_bf16),
        reinterpret_cast<const uint16_t*>(block_out_bf16),
        reinterpret_cast<uint16_t*>(out_bf16),
        hs,
        hc,
        1.0f / static_cast<float>(hc));
    return static_cast<int>(musaGetLastError());
}
