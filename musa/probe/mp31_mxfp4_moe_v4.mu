// mp31_mxfp4_moe_v4.mu — Deterministic zero-alloc Native MP31 MXFP4 MoE kernel v4
// Key improvements over qfnmx_moe.mu & mp31_mxfp4_moe.mu:
//   1. Shared-memory float2 lut256 (2 bytes decoded per lookup) + uint4 128-bit weight loads + E8M0 shift
//   2. Zero tok tensor, zero ids/wts dtype cast copies on host
//   3. Down kernel parallelizes across active experts within each warp (e_lane, b_lane) -> deterministic,
//      zero atomicAdd, zero out_f32 zeroing/copy, direct BF16 output
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <cstdint>
#include <math.h>

namespace {

__device__ __forceinline__ float fp4_val_init(uint32_t nib) {
    uint32_t m = nib & 7u;
    uint32_t mag = (m == 0u) ? 0u : ((m == 1u) ? 0x3f000000u : ((m + 252u) << 22));
    return __uint_as_float(mag | ((nib & 8u) << 28));
}

__device__ __forceinline__ void init_lut256(float2* lut, int tid, int block_size) {
    for (int i = tid; i < 256; i += block_size) {
        lut[i] = make_float2(fp4_val_init(i & 0xFu), fp4_val_init((i >> 4) & 0xFu));
    }
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ float dot8_lut_bf16(
    uint32_t word,
    const float2* __restrict__ lut,
    const uint4 x_u4) {
    float2 w0 = lut[(word      ) & 0xFFu];
    float2 w1 = lut[(word >>  8) & 0xFFu];
    float2 w2 = lut[(word >> 16) & 0xFFu];
    float2 w3 = lut[(word >> 24) & 0xFFu];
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
    const float2* __restrict__ lut,
    float4 x0,
    float4 x1) {
    float2 w0 = lut[(word      ) & 0xFFu];
    float2 w1 = lut[(word >>  8) & 0xFFu];
    float2 w2 = lut[(word >> 16) & 0xFFu];
    float2 w3 = lut[(word >> 24) & 0xFFu];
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

// Kernel 1: Gate + Up MXFP4 GEMV + SwiGLU
// Grid: (cdiv(I, 4), M * topk), Block: 128 threads (4 warps, 1 output row per warp)
__global__ void mxfp4_gu_swiglu_v4_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ s13_u8,
    const void* __restrict__ ids,
    float* __restrict__ act_out,
    int H,
    int I,
    int topk,
    int ids_is_i64) {
    __shared__ float2 lut[256];
    init_lut256(lut, threadIdx.x, 128);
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

    const int n_blk = H >> 5;
    const int h_half = H >> 1;
    const int64_t exp_w_off = static_cast<int64_t>(e) * (2 * I) * h_half;
    const int64_t exp_s_off = static_cast<int64_t>(e) * (2 * I) * n_blk;

    const uint4* wg_row = reinterpret_cast<const uint4*>(
        w13_u8 + exp_w_off + static_cast<int64_t>(row) * h_half);
    const uint8_t* sg_row = s13_u8 + exp_s_off + static_cast<int64_t>(row) * n_blk;
    const uint4* wu_row = reinterpret_cast<const uint4*>(
        w13_u8 + exp_w_off + static_cast<int64_t>(row + I) * h_half);
    const uint8_t* su_row = s13_u8 + exp_s_off + static_cast<int64_t>(row + I) * n_blk;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int b = lane; b < n_blk; b += 32) {
        const uint4 x0 = __ldg(x_u4_row + (b * 4 + 0));
        const uint4 x1 = __ldg(x_u4_row + (b * 4 + 1));
        const uint4 x2 = __ldg(x_u4_row + (b * 4 + 2));
        const uint4 x3 = __ldg(x_u4_row + (b * 4 + 3));

        const uint4 pg = __ldg(wg_row + b);
        const uint4 pu = __ldg(wu_row + b);

        float dg = dot8_lut_bf16(pg.x, lut, x0) + dot8_lut_bf16(pg.y, lut, x1)
                 + dot8_lut_bf16(pg.z, lut, x2) + dot8_lut_bf16(pg.w, lut, x3);
        float du = dot8_lut_bf16(pu.x, lut, x0) + dot8_lut_bf16(pu.y, lut, x1)
                 + dot8_lut_bf16(pu.z, lut, x2) + dot8_lut_bf16(pu.w, lut, x3);

        acc_g = fmaf(dg, e8m0_to_f32(__ldg(sg_row + b)), acc_g);
        acc_u = fmaf(du, e8m0_to_f32(__ldg(su_row + b)), acc_u);
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);

    if (lane == 0) {
        act_out[static_cast<int64_t>(p) * I + row] = (acc_g / (1.0f + __expf(-acc_g))) * acc_u;
    }
}

// Kernel 2: Deterministic Warp-Parallel Multi-Expert Down Projection -> direct BF16
// Grid: (cdiv(H, 4), M), Block: 128 threads (4 warps, 1 output row of 1 token per warp)
__global__ void mxfp4_down_det_v4_kernel(
    const float* __restrict__ act_buf,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ s2_u8,
    const void* __restrict__ ids,
    const void* __restrict__ wts,
    uint16_t* __restrict__ out_bf16,
    int H,
    int I,
    int topk,
    int ids_is_i64,
    int wts_is_bf16) {
    __shared__ float2 lut[256];
    init_lut256(lut, threadIdx.x, 128);
    __syncthreads();

    const int tok = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= H) return;

    const int n_blk = I >> 5;
    const int i_half = I >> 1;
    float acc = 0.0f;

    if (n_blk <= 32) {
        const int exps_per_step = 32 / n_blk;
        const int e_lane = lane / n_blk;
        const int b_lane = lane % n_blk;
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
                            s2_u8 + static_cast<int64_t>(e) * H * n_blk + static_cast<int64_t>(row) * n_blk;
                        const float4* a_f4_row = reinterpret_cast<const float4*>(
                            act_buf + static_cast<int64_t>(p) * I);

                        const uint4 p2 = __ldg(w2_row + b_lane);
                        float d = dot8_lut_f4(p2.x, lut, a_f4_row[b_lane * 8 + 0], a_f4_row[b_lane * 8 + 1])
                                + dot8_lut_f4(p2.y, lut, a_f4_row[b_lane * 8 + 2], a_f4_row[b_lane * 8 + 3])
                                + dot8_lut_f4(p2.z, lut, a_f4_row[b_lane * 8 + 4], a_f4_row[b_lane * 8 + 5])
                                + dot8_lut_f4(p2.w, lut, a_f4_row[b_lane * 8 + 6], a_f4_row[b_lane * 8 + 7]);
                        const float sc = e8m0_to_f32(__ldg(s2_row + b_lane)) * read_weight(wts, p, wts_is_bf16);
                        acc = fmaf(d, sc, acc);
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
                s2_u8 + static_cast<int64_t>(e) * H * n_blk + static_cast<int64_t>(row) * n_blk;
            const float4* a_f4_row = reinterpret_cast<const float4*>(
                act_buf + static_cast<int64_t>(p) * I);
            const float w_tok = read_weight(wts, p, wts_is_bf16);
            for (int b = lane; b < n_blk; b += 32) {
                const uint4 p2 = __ldg(w2_row + b);
                float d = dot8_lut_f4(p2.x, lut, a_f4_row[b * 8 + 0], a_f4_row[b * 8 + 1])
                        + dot8_lut_f4(p2.y, lut, a_f4_row[b * 8 + 2], a_f4_row[b * 8 + 3])
                        + dot8_lut_f4(p2.z, lut, a_f4_row[b * 8 + 4], a_f4_row[b * 8 + 5])
                        + dot8_lut_f4(p2.w, lut, a_f4_row[b * 8 + 6], a_f4_row[b * 8 + 7]);
                acc = fmaf(d, e8m0_to_f32(__ldg(s2_row + b)) * w_tok, acc);
            }
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        __mt_bfloat16 bf = __float2bfloat16_rn(acc);
        out_bf16[static_cast<int64_t>(tok) * H + row] = *reinterpret_cast<const uint16_t*>(&bf);
    }
}

}  // namespace

extern "C" int mp31_mxfp4_moe_v4_forward(
    uintptr_t stream_,
    uintptr_t x_bf16,
    uintptr_t w13_u8,
    uintptr_t s13_u8,
    uintptr_t w2_u8,
    uintptr_t s2_u8,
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

    mxfp4_gu_swiglu_v4_kernel<<<grid_gu, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16),
        reinterpret_cast<const uint8_t*>(w13_u8),
        reinterpret_cast<const uint8_t*>(s13_u8),
        reinterpret_cast<const void*>(ids),
        reinterpret_cast<float*>(act_buf),
        H, I, topk, ids_is_i64);

    mxfp4_down_det_v4_kernel<<<grid_dn, block, 0, stream>>>(
        reinterpret_cast<const float*>(act_buf),
        reinterpret_cast<const uint8_t*>(w2_u8),
        reinterpret_cast<const uint8_t*>(s2_u8),
        reinterpret_cast<const void*>(ids),
        reinterpret_cast<const void*>(wts),
        reinterpret_cast<uint16_t*>(out_bf16),
        H, I, topk, ids_is_i64, wts_is_bf16);

    return static_cast<int>(musaGetLastError());
}
