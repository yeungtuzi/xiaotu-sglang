// Native MP31 (MTT S5000) high-bandwidth 4-bit MXFP4 GPU MoE kernel (v3).
// Key optimizations:
//   1. 2 KB shared-memory float2 lut256[256]: 1 lookup decodes 2 FP4 nibbles (1 byte) at once!
//   2. Zero 20 KB x_s smem: x (10 KB) stays 100% L1/L2-resident, maximizing MP occupancy.
//   3. 4 warps (128 threads) per CTA, 1 output row per warp, low register pressure.
//   4. 128-bit uint4 coalesced weight loads (32 lanes x 16B = 512B/warp) + E8M0 bit-shift scale.
// Total VRAM: 17.95 MiB/expert (2.0x capacity & 2.0x lower HBM traffic vs FP8).

#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>
#include <math.h>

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

__device__ __forceinline__ float dot8_lut_f4(
    uint32_t word,
    const float2* __restrict__ lut,
    float4 x0, float4 x1
) {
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

__device__ __forceinline__ float dot8_lut_bf16(
    uint32_t word,
    const float2* __restrict__ lut,
    const uint4 x_u4  // 8 bfloat16s packed in 16 bytes
) {
    float2 w0 = lut[(word      ) & 0xFFu];
    float2 w1 = lut[(word >>  8) & 0xFFu];
    float2 w2 = lut[(word >> 16) & 0xFFu];
    float2 w3 = lut[(word >> 24) & 0xFFu];
    float x0 = __uint_as_float((x_u4.x & 0xFFFFu) << 16);
    float x1 = __uint_as_float( x_u4.x & 0xFFFF0000u);
    float x2 = __uint_as_float((x_u4.y & 0xFFFFu) << 16);
    float x3 = __uint_as_float( x_u4.y & 0xFFFF0000u);
    float x4 = __uint_as_float((x_u4.z & 0xFFFFu) << 16);
    float x5 = __uint_as_float( x_u4.z & 0xFFFF0000u);
    float x6 = __uint_as_float((x_u4.w & 0xFFFFu) << 16);
    float x7 = __uint_as_float( x_u4.w & 0xFFFF0000u);
    float acc = w0.x * x0;
    acc = fmaf(w0.y, x1, acc);
    acc = fmaf(w1.x, x2, acc);
    acc = fmaf(w1.y, x3, acc);
    acc = fmaf(w2.x, x4, acc);
    acc = fmaf(w2.y, x5, acc);
    acc = fmaf(w3.x, x6, acc);
    acc = fmaf(w3.y, x7, acc);
    return acc;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Kernel 1: Gate + Up MXFP4 GEMV + SwiGLU
// Grid: (cdiv(I, 4), P), Block: 128 threads (4 warps, 1 output row per warp)
__global__ void mxfp4_gu_swiglu_v3_kernel(
    const uint16_t* __restrict__ x_bf16,        // [T, H] as uint16
    const uint8_t* __restrict__ w13_u8,         // [S, 2*I, H/2]
    const uint8_t* __restrict__ s13_u8,         // [S, 2*I, H/32]
    const int32_t* __restrict__ slots,          // [P] (-1 = skip)
    float* __restrict__ act_out,                // [P, I]
    int H, int I, int K, float swiglu_limit
) {
    const int p = blockIdx.y;
    const int slot = slots[p];
    if (slot < 0) return;

    __shared__ float2 lut[256];
    init_lut256(lut, threadIdx.x, 128);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= I) return;

    const int tok = p / K;
    const uint4* x_u4_row = reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(tok) * H);

    const int n_blk = H >> 5;
    const int h_half = H >> 1;
    const int64_t slot_w_off = static_cast<int64_t>(slot) * (2 * I) * h_half;
    const int64_t slot_s_off = static_cast<int64_t>(slot) * (2 * I) * n_blk;

    const uint4* wg_row = reinterpret_cast<const uint4*>(w13_u8 + slot_w_off + static_cast<int64_t>(row) * h_half);
    const uint8_t* sg_row = s13_u8 + slot_s_off + static_cast<int64_t>(row) * n_blk;
    const uint4* wu_row = reinterpret_cast<const uint4*>(w13_u8 + slot_w_off + static_cast<int64_t>(row + I) * h_half);
    const uint8_t* su_row = s13_u8 + slot_s_off + static_cast<int64_t>(row + I) * n_blk;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (int b = lane; b < n_blk; b += 32) {
        const uint4 x0 = x_u4_row[b * 4 + 0];
        const uint4 x1 = x_u4_row[b * 4 + 1];
        const uint4 x2 = x_u4_row[b * 4 + 2];
        const uint4 x3 = x_u4_row[b * 4 + 3];

        const uint4 pg = wg_row[b];
        const uint4 pu = wu_row[b];

        float dg = dot8_lut_bf16(pg.x, lut, x0) + dot8_lut_bf16(pg.y, lut, x1)
                 + dot8_lut_bf16(pg.z, lut, x2) + dot8_lut_bf16(pg.w, lut, x3);
        float du = dot8_lut_bf16(pu.x, lut, x0) + dot8_lut_bf16(pu.y, lut, x1)
                 + dot8_lut_bf16(pu.z, lut, x2) + dot8_lut_bf16(pu.w, lut, x3);

        acc_g = fmaf(dg, e8m0_to_f32(sg_row[b]), acc_g);
        acc_u = fmaf(du, e8m0_to_f32(su_row[b]), acc_u);
    }

    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);

    if (lane == 0) {
        if (swiglu_limit > 0.0f) {
            if (acc_g > swiglu_limit) acc_g = swiglu_limit;
            if (acc_u > swiglu_limit) acc_u = swiglu_limit;
            if (acc_u < -swiglu_limit) acc_u = -swiglu_limit;
        }
        act_out[static_cast<int64_t>(p) * I + row] = (acc_g / (1.0f + __expf(-acc_g))) * acc_u;
    }
}

// Kernel 2: Down MXFP4 GEMV + weighted atomicAdd into out_f32[T, H]
// Grid: (cdiv(H, 4), P), Block: 128 threads (4 warps, 1 output row per warp)
__global__ void mxfp4_down_atomic_v3_kernel(
    const float* __restrict__ act,              // [P, I]
    const uint8_t* __restrict__ w2_u8,          // [S, H, I/2]
    const uint8_t* __restrict__ s2_u8,          // [S, H, I/32]
    const int32_t* __restrict__ slots,          // [P] (-1 = skip)
    const float* __restrict__ wts_flat,         // [P]
    float* __restrict__ out_f32,                // [T, H]
    int H, int I, int K
) {
    const int p = blockIdx.y;
    const int slot = slots[p];
    if (slot < 0) return;

    __shared__ float2 lut[256];
    init_lut256(lut, threadIdx.x, 128);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= H) return;

    const float4* a_f4_row = reinterpret_cast<const float4*>(act + static_cast<int64_t>(p) * I);

    const int n_blk = I >> 5;
    const int i_half = I >> 1;
    const int64_t slot_w_off = static_cast<int64_t>(slot) * H * i_half;
    const int64_t slot_s_off = static_cast<int64_t>(slot) * H * n_blk;

    const uint4* w2_row = reinterpret_cast<const uint4*>(w2_u8 + slot_w_off + static_cast<int64_t>(row) * i_half);
    const uint8_t* s2_row = s2_u8 + slot_s_off + static_cast<int64_t>(row) * n_blk;

    float acc = 0.0f;
    for (int b = lane; b < n_blk; b += 32) {
        const uint4 p2 = w2_row[b];
        float d = dot8_lut_f4(p2.x, lut, a_f4_row[b * 8 + 0], a_f4_row[b * 8 + 1])
                + dot8_lut_f4(p2.y, lut, a_f4_row[b * 8 + 2], a_f4_row[b * 8 + 3])
                + dot8_lut_f4(p2.z, lut, a_f4_row[b * 8 + 4], a_f4_row[b * 8 + 5])
                + dot8_lut_f4(p2.w, lut, a_f4_row[b * 8 + 6], a_f4_row[b * 8 + 7]);
        acc = fmaf(d, e8m0_to_f32(s2_row[b]), acc);
    }

    acc = warp_reduce_sum(acc);

    if (lane == 0) {
        const int tok = p / K;
        const float w_tok = wts_flat[p];
        atomicAdd(out_f32 + static_cast<int64_t>(tok) * H + row, acc * w_tok);
    }
}

extern "C" {

int mp31_mxfp4_moe_forward(
    const void* x_bf16,
    const void* w13_u8,
    const void* s13_u8,
    const void* w2_u8,
    const void* s2_u8,
    const int32_t* slots,
    const float* wts_flat,
    float* act_buf,
    float* out_f32,
    int T, int P, int H, int I, int K,
    float swiglu_limit,
    void* stream_ptr
) {
    if (P <= 0 || T <= 0) return 0;
    if ((H & 31) != 0 || (I & 31) != 0) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);

    dim3 grid_gu((I + 3) / 4, P);
    dim3 grid_dn((H + 3) / 4, P);
    dim3 block(128);

    mxfp4_gu_swiglu_v3_kernel<<<grid_gu, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16),
        reinterpret_cast<const uint8_t*>(w13_u8),
        reinterpret_cast<const uint8_t*>(s13_u8),
        slots, act_buf, H, I, K, swiglu_limit
    );

    mxfp4_down_atomic_v3_kernel<<<grid_dn, block, 0, stream>>>(
        act_buf,
        reinterpret_cast<const uint8_t*>(w2_u8),
        reinterpret_cast<const uint8_t*>(s2_u8),
        slots, wts_flat, out_f32, H, I, K
    );

    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

} // extern "C"
