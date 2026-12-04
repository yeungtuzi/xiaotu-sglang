// musa_nvfp4_moe.mu — Portable MUSA (mp_22 + mp_31) Native NVFP4 (group_size=16) MoE & Dequant kernels.
// Supports both M1000 (mp_22) and MTT S5000 (mp_31) without hardware FP8 tensor cores or muDNN FP8 casts.
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__device__ __forceinline__ float fp4_val_init(uint32_t nib) {
    uint32_t m = nib & 7u;
    uint32_t mag = (m == 0u) ? 0u : ((m == 1u) ? 0x3f000000u : ((m + 252u) << 22));
    return __uint_as_float(mag | ((nib & 8u) << 28));
}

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
        v = 0.0f;
    } else {
        v = (1.0f + static_cast<float>(mant) * 0.125f) * ldexpf(1.0f, static_cast<int>(exp) - 7);
    }
    return sign ? -v : v;
}

__device__ __forceinline__ void init_luts(float2* fp4_lut, float* e4m3_lut, int tid, int block_size) {
    for (int i = tid; i < 256; i += block_size) {
        fp4_lut[i] = make_float2(fp4_val_init(i & 0xFu), fp4_val_init((i >> 4) & 0xFu));
        e4m3_lut[i] = decode_e4m3fn(static_cast<uint32_t>(i));
    }
}

__device__ __forceinline__ float dot8_lut_bf16(
    uint32_t word,
    const float2* __restrict__ fp4_lut,
    const uint4 x_u4) {
    const float2 w0 = fp4_lut[(word      ) & 0xFFu];
    const float2 w1 = fp4_lut[(word >>  8) & 0xFFu];
    const float2 w2 = fp4_lut[(word >> 16) & 0xFFu];
    const float2 w3 = fp4_lut[(word >> 24) & 0xFFu];
    float acc = w0.x * __uint_as_float((x_u4.x & 0xFFFFu) << 16);
    acc = fmaf(w0.y, __uint_as_float( x_u4.x & 0xFFFF0000u), acc);
    acc = fmaf(w1.x, __uint_as_float((x_u4.y & 0xFFFFu) << 16), acc);
    acc = fmaf(w1.y, __uint_as_float( x_u4.y & 0xFFFF0000u), acc);
    acc = fmaf(w2.x, __uint_as_float((x_u4.z & 0xFFFFu) << 16), acc);
    acc = fmaf(w2.y, __uint_as_float( x_u4.z & 0xFFFF0000u), acc);
    acc = fmaf(w3.x, __uint_as_float((x_u4.w & 0xFFFFu) << 16), acc);
    acc = fmaf(w3.y, __uint_as_float( x_u4.w & 0xFFFF0000u), acc);
    return acc;
}

__device__ __forceinline__ float dot8_lut_f4(
    uint32_t word,
    const float2* __restrict__ fp4_lut,
    float4 x0,
    float4 x1) {
    const float2 w0 = fp4_lut[(word      ) & 0xFFu];
    const float2 w1 = fp4_lut[(word >>  8) & 0xFFu];
    const float2 w2 = fp4_lut[(word >> 16) & 0xFFu];
    const float2 w3 = fp4_lut[(word >> 24) & 0xFFu];
    float acc = w0.x * x0.x;
    acc = fmaf(w0.y, x0.y, acc);
    acc = fmaf(w1.x, x0.z, acc);
    acc = fmaf(w1.y, x0.w, acc);
    acc = fmaf(w2.x, x1.x, acc);
    acc = fmaf(w2.y, x1.y, acc);
    acc = fmaf(w3.x, x1.z, acc);
    acc = fmaf(w3.y, x1.w, acc);
    return acc;
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __mt_bfloat16 bf = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&bf);
}

__device__ __forceinline__ uint4 dequant_u32_to_bf16_u4(
    uint32_t word,
    const float2* __restrict__ fp4_lut,
    float scale) {
    const float2 p0 = fp4_lut[(word      ) & 0xFFu];
    const float2 p1 = fp4_lut[(word >>  8) & 0xFFu];
    const float2 p2 = fp4_lut[(word >> 16) & 0xFFu];
    const float2 p3 = fp4_lut[(word >> 24) & 0xFFu];
    uint4 out;
    out.x = static_cast<uint32_t>(f32_to_bf16_bits(p0.x * scale))
          | (static_cast<uint32_t>(f32_to_bf16_bits(p0.y * scale)) << 16);
    out.y = static_cast<uint32_t>(f32_to_bf16_bits(p1.x * scale))
          | (static_cast<uint32_t>(f32_to_bf16_bits(p1.y * scale)) << 16);
    out.z = static_cast<uint32_t>(f32_to_bf16_bits(p2.x * scale))
          | (static_cast<uint32_t>(f32_to_bf16_bits(p2.y * scale)) << 16);
    out.w = static_cast<uint32_t>(f32_to_bf16_bits(p3.x * scale))
          | (static_cast<uint32_t>(f32_to_bf16_bits(p3.y * scale)) << 16);
    return out;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ int read_expert_id(const void* ids, int idx, int ids_is_i64) {
    if (ids_is_i64) {
        return static_cast<int>(reinterpret_cast<const int64_t*>(ids)[idx]);
    }
    return reinterpret_cast<const int32_t*>(ids)[idx];
}

__device__ __forceinline__ float read_weight(const void* wts, int idx, int wts_is_bf16) {
    if (wts_is_bf16) {
        uint16_t b = reinterpret_cast<const uint16_t*>(wts)[idx];
        return __uint_as_float(static_cast<uint32_t>(b) << 16);
    }
    return reinterpret_cast<const float*>(wts)[idx];
}

// Kernel 1: Gate + Up NVFP4 (group_size=16) GEMV + SwiGLU
// Grid: (cdiv(I, 4), M * topk), Block: 128 threads (4 warps, 1 output row per warp)
__global__ void nvfp4_gu_swiglu_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ s13_u8,
    const float* __restrict__ gs13_f32,
    const void* __restrict__ ids,
    float* __restrict__ act_out,
    int H,
    int I,
    int topk,
    int ids_is_i64) {
    __shared__ float2 fp4_lut[256];
    __shared__ float e4m3_lut[256];
    init_luts(fp4_lut, e4m3_lut, threadIdx.x, 128);
    __syncthreads();

    const int p = blockIdx.y;
    const int e = read_expert_id(ids, p, ids_is_i64);
    if (e < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= I) return;

    const int tok = p / topk;
    const uint4* x_u4_row = reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(tok) * H);

    const int n_u4 = H >> 5;   // 32 elements = 16 bytes = 2 NVFP4 groups of 16
    const int n_grp = H >> 4;  // group_size = 16
    const int h_half = H >> 1;
    const int64_t exp_w_off = static_cast<int64_t>(e) * (2 * I) * h_half;
    const int64_t exp_s_off = static_cast<int64_t>(e) * (2 * I) * n_grp;

    const uint4* wg_row = reinterpret_cast<const uint4*>(
        w13_u8 + exp_w_off + static_cast<int64_t>(row) * h_half);
    const uint8_t* sg_row = s13_u8 + exp_s_off + static_cast<int64_t>(row) * n_grp;
    const uint4* wu_row = reinterpret_cast<const uint4*>(
        w13_u8 + exp_w_off + static_cast<int64_t>(row + I) * h_half);
    const uint8_t* su_row = s13_u8 + exp_s_off + static_cast<int64_t>(row + I) * n_grp;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int b = lane; b < n_u4; b += 32) {
        const uint4 x0 = __ldg(x_u4_row + (b * 4 + 0));
        const uint4 x1 = __ldg(x_u4_row + (b * 4 + 1));
        const uint4 x2 = __ldg(x_u4_row + (b * 4 + 2));
        const uint4 x3 = __ldg(x_u4_row + (b * 4 + 3));

        const uint4 pg = __ldg(wg_row + b);
        const uint4 pu = __ldg(wu_row + b);

        const float sg0 = e4m3_lut[__ldg(sg_row + (2 * b + 0))];
        const float sg1 = e4m3_lut[__ldg(sg_row + (2 * b + 1))];
        const float su0 = e4m3_lut[__ldg(su_row + (2 * b + 0))];
        const float su1 = e4m3_lut[__ldg(su_row + (2 * b + 1))];

        const float dg0 = dot8_lut_bf16(pg.x, fp4_lut, x0) + dot8_lut_bf16(pg.y, fp4_lut, x1);
        const float dg1 = dot8_lut_bf16(pg.z, fp4_lut, x2) + dot8_lut_bf16(pg.w, fp4_lut, x3);
        const float du0 = dot8_lut_bf16(pu.x, fp4_lut, x0) + dot8_lut_bf16(pu.y, fp4_lut, x1);
        const float du1 = dot8_lut_bf16(pu.z, fp4_lut, x2) + dot8_lut_bf16(pu.w, fp4_lut, x3);

        acc_g = fmaf(dg0, sg0, fmaf(dg1, sg1, acc_g));
        acc_u = fmaf(du0, su0, fmaf(du1, su1, acc_u));
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);

    if (lane == 0) {
        acc_g *= __ldg(gs13_f32 + static_cast<int64_t>(e) * 2 + 0);
        acc_u *= __ldg(gs13_f32 + static_cast<int64_t>(e) * 2 + 1);
        act_out[static_cast<int64_t>(p) * I + row] = (acc_g / (1.0f + __expf(-acc_g))) * acc_u;
    }
}

// Kernel 2: Deterministic Warp-Parallel Multi-Expert NVFP4 Down Projection -> direct BF16
// Grid: (cdiv(H, 4), M), Block: 128 threads (4 warps, 1 output row of 1 token per warp)
__global__ void nvfp4_down_det_kernel(
    const float* __restrict__ act_buf,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ s2_u8,
    const float* __restrict__ gs2_f32,
    const void* __restrict__ ids,
    const void* __restrict__ wts,
    uint16_t* __restrict__ out_bf16,
    int H,
    int I,
    int topk,
    int ids_is_i64,
    int wts_is_bf16) {
    __shared__ float2 fp4_lut[256];
    __shared__ float e4m3_lut[256];
    init_luts(fp4_lut, e4m3_lut, threadIdx.x, 128);
    __syncthreads();

    const int tok = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= H) return;

    const int n_u4 = I >> 5;
    const int n_grp = I >> 4;
    const int i_half = I >> 1;
    float acc = 0.0f;

    if (n_u4 <= 32) {
        const int exps_per_step = 32 / n_u4;
        const int e_lane = lane / n_u4;
        const int b_lane = lane % n_u4;
        if (e_lane < exps_per_step) {
            for (int j0 = 0; j0 < topk; j0 += exps_per_step) {
                const int j = j0 + e_lane;
                if (j < topk) {
                    const int p = tok * topk + j;
                    const int e = read_expert_id(ids, p, ids_is_i64);
                    if (e >= 0) {
                        const uint4* w2_row = reinterpret_cast<const uint4*>(
                            w2_u8 + static_cast<int64_t>(e) * H * i_half + static_cast<int64_t>(row) * i_half);
                        const uint8_t* s2_row =
                            s2_u8 + static_cast<int64_t>(e) * H * n_grp + static_cast<int64_t>(row) * n_grp;
                        const float4* a_f4_row = reinterpret_cast<const float4*>(
                            act_buf + static_cast<int64_t>(p) * I);

                        const uint4 p2 = __ldg(w2_row + b_lane);
                        const float s0 = e4m3_lut[__ldg(s2_row + (2 * b_lane + 0))];
                        const float s1 = e4m3_lut[__ldg(s2_row + (2 * b_lane + 1))];
                        const float d0 = dot8_lut_f4(p2.x, fp4_lut, a_f4_row[b_lane * 8 + 0], a_f4_row[b_lane * 8 + 1])
                                       + dot8_lut_f4(p2.y, fp4_lut, a_f4_row[b_lane * 8 + 2], a_f4_row[b_lane * 8 + 3]);
                        const float d1 = dot8_lut_f4(p2.z, fp4_lut, a_f4_row[b_lane * 8 + 4], a_f4_row[b_lane * 8 + 5])
                                       + dot8_lut_f4(p2.w, fp4_lut, a_f4_row[b_lane * 8 + 6], a_f4_row[b_lane * 8 + 7]);
                        const float ew = __ldg(gs2_f32 + e) * read_weight(wts, p, wts_is_bf16);
                        acc = fmaf(fmaf(d0, s0, d1 * s1), ew, acc);
                    }
                }
            }
        }
    } else {
        for (int j = 0; j < topk; ++j) {
            const int p = tok * topk + j;
            const int e = read_expert_id(ids, p, ids_is_i64);
            if (e < 0) continue;
            const uint4* w2_row = reinterpret_cast<const uint4*>(
                w2_u8 + static_cast<int64_t>(e) * H * i_half + static_cast<int64_t>(row) * i_half);
            const uint8_t* s2_row =
                s2_u8 + static_cast<int64_t>(e) * H * n_grp + static_cast<int64_t>(row) * n_grp;
            const float4* a_f4_row = reinterpret_cast<const float4*>(
                act_buf + static_cast<int64_t>(p) * I);
            const float ew = __ldg(gs2_f32 + e) * read_weight(wts, p, wts_is_bf16);
            for (int b = lane; b < n_u4; b += 32) {
                const uint4 p2 = __ldg(w2_row + b);
                const float s0 = e4m3_lut[__ldg(s2_row + (2 * b + 0))];
                const float s1 = e4m3_lut[__ldg(s2_row + (2 * b + 1))];
                const float d0 = dot8_lut_f4(p2.x, fp4_lut, a_f4_row[b * 8 + 0], a_f4_row[b * 8 + 1])
                               + dot8_lut_f4(p2.y, fp4_lut, a_f4_row[b * 8 + 2], a_f4_row[b * 8 + 3]);
                const float d1 = dot8_lut_f4(p2.z, fp4_lut, a_f4_row[b * 8 + 4], a_f4_row[b * 8 + 5])
                               + dot8_lut_f4(p2.w, fp4_lut, a_f4_row[b * 8 + 6], a_f4_row[b * 8 + 7]);
                acc = fmaf(fmaf(d0, s0, d1 * s1), ew, acc);
            }
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out_bf16[static_cast<int64_t>(tok) * H + row] = f32_to_bf16_bits(acc);
    }
}

// Kernel 3: Fast NVFP4 [Rows, K/2] + E4M3 [Rows, K/16] + global_scale -> BF16 [Rows, K]
__global__ void nvfp4_dequant_mat_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ s_u8,
    float global_scale,
    uint16_t* __restrict__ out_bf16,
    int Rows,
    int K) {
    __shared__ float2 fp4_lut[256];
    __shared__ float e4m3_lut[256];
    init_luts(fp4_lut, e4m3_lut, threadIdx.x, 128);
    __syncthreads();

    const int n_u4 = K >> 5;
    const int64_t total_chunks = static_cast<int64_t>(Rows) * n_u4;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_chunks) return;

    const int row = static_cast<int>(idx / n_u4);
    const int b = static_cast<int>(idx % n_u4);
    const int n_grp = K >> 4;
    const int k_half = K >> 1;

    const uint4* w_u4_row = reinterpret_cast<const uint4*>(w_u8 + static_cast<int64_t>(row) * k_half);
    const uint4 pw = __ldg(w_u4_row + b);
    const float s0 = e4m3_lut[__ldg(s_u8 + static_cast<int64_t>(row) * n_grp + (2 * b + 0))] * global_scale;
    const float s1 = e4m3_lut[__ldg(s_u8 + static_cast<int64_t>(row) * n_grp + (2 * b + 1))] * global_scale;

    uint4* out_u4 = reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(row) * K + static_cast<int64_t>(b) * 32);
    out_u4[0] = dequant_u32_to_bf16_u4(pw.x, fp4_lut, s0);
    out_u4[1] = dequant_u32_to_bf16_u4(pw.y, fp4_lut, s0);
    out_u4[2] = dequant_u32_to_bf16_u4(pw.z, fp4_lut, s1);
    out_u4[3] = dequant_u32_to_bf16_u4(pw.w, fp4_lut, s1);
}

}  // namespace

extern "C" int musa_nvfp4_moe_forward(
    uintptr_t stream_,
    uintptr_t x_bf16,
    uintptr_t w13_u8,
    uintptr_t s13_u8,
    uintptr_t gs13_f32,
    uintptr_t w2_u8,
    uintptr_t s2_u8,
    uintptr_t gs2_f32,
    uintptr_t ids,
    uintptr_t wts,
    uintptr_t act_buf,
    uintptr_t out_bf16,
    int M,
    int H,
    int I,
    int topk,
    int ids_is_i64,
    int wts_is_bf16) {
    if (M <= 0 || topk <= 0 || H <= 0 || I <= 0) return -1;
    if ((H & 31) != 0 || (I & 31) != 0) return -1;
    if ((x_bf16 & 15) != 0 || (w13_u8 & 15) != 0 || (w2_u8 & 15) != 0 || (act_buf & 15) != 0) return -1;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_);
    const int nslots = M * topk;
    dim3 grid_gu((I + 3) / 4, nslots, 1);
    dim3 grid_dn((H + 3) / 4, M, 1);
    dim3 block(128, 1, 1);

    nvfp4_gu_swiglu_kernel<<<grid_gu, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16),
        reinterpret_cast<const uint8_t*>(w13_u8),
        reinterpret_cast<const uint8_t*>(s13_u8),
        reinterpret_cast<const float*>(gs13_f32),
        reinterpret_cast<const void*>(ids),
        reinterpret_cast<float*>(act_buf),
        H, I, topk, ids_is_i64);

    nvfp4_down_det_kernel<<<grid_dn, block, 0, stream>>>(
        reinterpret_cast<const float*>(act_buf),
        reinterpret_cast<const uint8_t*>(w2_u8),
        reinterpret_cast<const uint8_t*>(s2_u8),
        reinterpret_cast<const float*>(gs2_f32),
        reinterpret_cast<const void*>(ids),
        reinterpret_cast<const void*>(wts),
        reinterpret_cast<uint16_t*>(out_bf16),
        H, I, topk, ids_is_i64, wts_is_bf16);

    return static_cast<int>(musaGetLastError());
}

extern "C" int musa_nvfp4_dequant_mat(
    uintptr_t stream_,
    uintptr_t w_u8,
    uintptr_t s_u8,
    float global_scale,
    uintptr_t out_bf16,
    int Rows,
    int K) {
    if (Rows <= 0 || K <= 0 || (K & 31) != 0) return -1;
    if ((w_u8 & 15) != 0 || (out_bf16 & 15) != 0) return -1;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_);
    const int64_t total_chunks = static_cast<int64_t>(Rows) * (K >> 5);
    const int blocks = static_cast<int>((total_chunks + 127) / 128);
    nvfp4_dequant_mat_kernel<<<dim3(blocks, 1, 1), dim3(128, 1, 1), 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_u8),
        reinterpret_cast<const uint8_t*>(s_u8),
        global_scale,
        reinterpret_cast<uint16_t*>(out_bf16),
        Rows, K);

    return static_cast<int>(musaGetLastError());
}
