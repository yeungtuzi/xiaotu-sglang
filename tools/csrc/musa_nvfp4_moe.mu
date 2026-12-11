// musa_nvfp4_moe.mu — Portable MUSA (mp_22 + mp_31) Native NVFP4 (group_size=16) MoE, Linear GEMV, Quantizer & Batch Dequant kernels.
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

// Branchless bit-exact E4M3FN decode (eliminates scalar ldexpf in CTA init).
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

// Round-to-nearest-even float32 -> E4M3FN byte (0x7F NaN, max 448.0).
__device__ __forceinline__ uint8_t f32_to_e4m3fn_bits(float v) {
    if (!(v == v)) return 0x7Fu;
    const uint32_t u = __float_as_uint(v);
    const uint32_t sign = (u >> 24) & 0x80u;
    const float av = fabsf(v);
    if (av >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (av < 0.0009765625f) return static_cast<uint8_t>(sign);  // < 2^-10 rounds to 0
    const uint32_t au = u & 0x7FFFFFFFu;
    const int exp_f = static_cast<int>((au >> 23) & 0xFFu) - 127;
    if (exp_f < -6) {
        const uint32_t m = static_cast<uint32_t>(__float2int_rn(av * 512.0f));
        if (m >= 8u) return static_cast<uint8_t>(sign | (1u << 3));
        return static_cast<uint8_t>(sign | m);
    }
    const uint32_t mant23 = au & 0x7FFFFFu;
    uint32_t mant3 = mant23 >> 20;
    const uint32_t rem = mant23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant3 & 1u))) {
        mant3 += 1u;
    }
    uint32_t exp4 = static_cast<uint32_t>(exp_f + 7);
    if (mant3 >= 8u) {
        mant3 = 0u;
        exp4 += 1u;
    }
    if (exp4 > 15u || (exp4 == 15u && mant3 > 6u)) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    return static_cast<uint8_t>(sign | (exp4 << 3) | mant3);
}

__device__ __forceinline__ uint8_t quant_e2m1_nibble(float v) {
    const uint8_t neg = (v < 0.0f) ? 8u : 0u;
    const float av = fabsf(v);
    uint8_t c = 0u;
    if (av >= 0.25f) c += 1u;
    if (av >= 0.75f) c += 1u;
    if (av >= 1.25f) c += 1u;
    if (av >= 1.75f) c += 1u;
    if (av >= 2.50f) c += 1u;
    if (av >= 3.50f) c += 1u;
    if (av >= 5.00f) c += 1u;
    return neg | c;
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

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, offset);
        v = ov > v ? ov : v;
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

// Kernel 1 (v1): Gate + Up NVFP4 (group_size=16) GEMV + SwiGLU (1 row per warp, 4 warps/CTA)
__global__ void nvfp4_gu_swiglu_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ s13_u8,
    const float* __restrict__ gs13_f32,
    const void* __restrict__ ids,
    float* __restrict__ act_out,
    int H,
    int I,
    int topk_packed,
    int ids_is_i64) {
    __shared__ float2 fp4_lut[256];
    __shared__ float e4m3_lut[256];
    init_luts(fp4_lut, e4m3_lut, threadIdx.x, 128);
    __syncthreads();

    const int topk = topk_packed & 0xFFFF;
    const int max_e = (topk_packed >> 16) > 0 ? (topk_packed >> 16) : 0x7fffffff;
    const int p = blockIdx.y;
    const int e = read_expert_id(ids, p, ids_is_i64);
    if (e < 0 || e >= max_e) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= I) return;

    const int tok = p / topk;
    const uint4* x_u4_row = reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(tok) * H);

    const int n_u4 = H >> 5;
    const int n_grp = H >> 4;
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

// Kernel 1 (v2): R rows per warp (shares x0..x3 loads + LUT across R rows), 4 warps/CTA
template <int RN>
__global__ void nvfp4_gu_swiglu_v2_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ s13_u8,
    const float* __restrict__ gs13_f32,
    const void* __restrict__ ids,
    float* __restrict__ act_out,
    int H,
    int I,
    int topk_packed,
    int ids_is_i64) {
    __shared__ float2 fp4_lut[256];
    __shared__ float e4m3_lut[256];
    init_luts(fp4_lut, e4m3_lut, threadIdx.x, 128);
    __syncthreads();

    const int topk = topk_packed & 0xFFFF;
    const int max_e = (topk_packed >> 16) > 0 ? (topk_packed >> 16) : 0x7fffffff;
    const int p = blockIdx.y;
    const int e = read_expert_id(ids, p, ids_is_i64);
    if (e < 0 || e >= max_e) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * RN;
    if (row0 >= I) return;

    const int tok = p / topk;
    const uint4* x_u4_row = reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(tok) * H);

    const int n_u4 = H >> 5;
    const int n_grp = H >> 4;
    const int h_half = H >> 1;
    const int64_t exp_w_off = static_cast<int64_t>(e) * (2 * I) * h_half;
    const int64_t exp_s_off = static_cast<int64_t>(e) * (2 * I) * n_grp;

    float acc_g[RN];
    float acc_u[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }

    for (int b = lane; b < n_u4; b += 32) {
        const uint4 x0 = __ldg(x_u4_row + (b * 4 + 0));
        const uint4 x1 = __ldg(x_u4_row + (b * 4 + 1));
        const uint4 x2 = __ldg(x_u4_row + (b * 4 + 2));
        const uint4 x3 = __ldg(x_u4_row + (b * 4 + 3));

#pragma unroll
        for (int r = 0; r < RN; ++r) {
            const int row = row0 + r;
            if (row < I) {
                const uint4* wg_row = reinterpret_cast<const uint4*>(
                    w13_u8 + exp_w_off + static_cast<int64_t>(row) * h_half);
                const uint8_t* sg_row = s13_u8 + exp_s_off + static_cast<int64_t>(row) * n_grp;
                const uint4* wu_row = reinterpret_cast<const uint4*>(
                    w13_u8 + exp_w_off + static_cast<int64_t>(row + I) * h_half);
                const uint8_t* su_row = s13_u8 + exp_s_off + static_cast<int64_t>(row + I) * n_grp;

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

                acc_g[r] = fmaf(dg0, sg0, fmaf(dg1, sg1, acc_g[r]));
                acc_u[r] = fmaf(du0, su0, fmaf(du1, su1, acc_u[r]));
            }
        }
    }

    const float gsg = __ldg(gs13_f32 + static_cast<int64_t>(e) * 2 + 0);
    const float gsu = __ldg(gs13_f32 + static_cast<int64_t>(e) * 2 + 1);
#pragma unroll
    for (int r = 0; r < RN; ++r) {
        acc_g[r] = warp_reduce_sum(acc_g[r]);
        acc_u[r] = warp_reduce_sum(acc_u[r]);
        const int row = row0 + r;
        if (lane == 0 && row < I) {
            const float ag = acc_g[r] * gsg;
            const float au = acc_u[r] * gsu;
            act_out[static_cast<int64_t>(p) * I + row] = (ag / (1.0f + __expf(-ag))) * au;
        }
    }
}

// Kernel 2 (v1): Deterministic Warp-Parallel Multi-Expert NVFP4 Down Projection -> direct BF16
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
    int topk_packed,
    int ids_is_i64,
    int wts_is_bf16) {
    __shared__ float2 fp4_lut[256];
    __shared__ float e4m3_lut[256];
    init_luts(fp4_lut, e4m3_lut, threadIdx.x, 128);
    __syncthreads();

    const int topk = topk_packed & 0xFFFF;
    const int max_e = (topk_packed >> 16) > 0 ? (topk_packed >> 16) : 0x7fffffff;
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
                    if (e >= 0 && e < max_e) {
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
            if (e < 0 || e >= max_e) continue;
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

// Kernel 2 (v2): SMEM pre-scaled activations + RN rows per warp (eliminates uncoalesced act_buf reads!)
template <int RN>
__global__ void nvfp4_down_det_smem_kernel(
    const float* __restrict__ act_buf,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ s2_u8,
    const float* __restrict__ gs2_f32,
    const void* __restrict__ ids,
    const void* __restrict__ wts,
    uint16_t* __restrict__ out_bf16,
    int H,
    int I,
    int topk_packed,
    int ids_is_i64,
    int wts_is_bf16) {
    extern __shared__ float sh_mem[];
    // sh_mem layout:
    //   float2 fp4_lut[256] (512 floats)
    //   float e4m3_lut[256] (256 floats)
    //   float sh_act[topk * I]
    float2* fp4_lut = reinterpret_cast<float2*>(sh_mem);
    float* e4m3_lut = reinterpret_cast<float*>(fp4_lut + 256);
    int* sh_e = reinterpret_cast<int*>(e4m3_lut + 256);
    float* sh_act = reinterpret_cast<float*>(sh_e + 64);

    const int topk = topk_packed & 0xFFFF;
    const int max_e = (topk_packed >> 16) > 0 ? (topk_packed >> 16) : 0x7fffffff;
    const int tid = threadIdx.x;
    init_luts(fp4_lut, e4m3_lut, tid, 128);

    const int tok = blockIdx.y;
    const int n_f4 = I >> 2;
    const int p_base = tok * topk;
    for (int j = tid; j < topk; j += 128) {
        const int e = read_expert_id(ids, p_base + j, ids_is_i64);
        sh_e[j] = e;
    }
    __syncthreads();

    for (int j = 0; j < topk; ++j) {
        const int p = p_base + j;
        const int e = sh_e[j];
        if (e < 0 || e >= max_e) continue;
        const float ew = __ldg(gs2_f32 + e) * read_weight(wts, p, wts_is_bf16);
        const float4* a_src = reinterpret_cast<const float4*>(act_buf + static_cast<int64_t>(p) * I);
        float4* a_dst = reinterpret_cast<float4*>(sh_act + static_cast<int64_t>(j) * I);
        const int n_u4_ld = I >> 5;
        for (int idx = tid; idx < n_f4; idx += 128) {
            const float4 av = __ldg(a_src + idx);
            const int b = idx >> 3;
            const int q = idx & 7;
            // Transposed SMEM layout [q][b] makes reads across b_lane contiguous (0 bank conflicts)
            a_dst[q * n_u4_ld + b] = make_float4(av.x * ew, av.y * ew, av.z * ew, av.w * ew);
        }
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * RN;
    if (row0 >= H) return;

    const int n_u4 = I >> 5;
    const int n_grp = I >> 4;
    const int i_half = I >> 1;

    float acc[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) acc[r] = 0.0f;

    const int exps_per_step = 32 / n_u4;
    const int e_lane = lane / n_u4;
    const int b_lane = lane - e_lane * n_u4;
    if (e_lane < exps_per_step) {
        for (int j0 = 0; j0 < topk; j0 += exps_per_step) {
            const int j = j0 + e_lane;
            if (j < topk) {
                const int e = sh_e[j];
                if (e >= 0 && e < max_e) {
                    const float4* a_f4_row = reinterpret_cast<const float4*>(sh_act + static_cast<int64_t>(j) * I);
                    const float4 a0 = a_f4_row[0 * n_u4 + b_lane];
                    const float4 a1 = a_f4_row[1 * n_u4 + b_lane];
                    const float4 a2 = a_f4_row[2 * n_u4 + b_lane];
                    const float4 a3 = a_f4_row[3 * n_u4 + b_lane];
                    const float4 a4 = a_f4_row[4 * n_u4 + b_lane];
                    const float4 a5 = a_f4_row[5 * n_u4 + b_lane];
                    const float4 a6 = a_f4_row[6 * n_u4 + b_lane];
                    const float4 a7 = a_f4_row[7 * n_u4 + b_lane];

                    const int64_t ew_off = static_cast<int64_t>(e) * H * i_half;
                    const int64_t es_off = static_cast<int64_t>(e) * H * n_grp;
#pragma unroll
                    for (int r = 0; r < RN; ++r) {
                        const int row = row0 + r;
                        if (row < H) {
                            const uint4 p2 = __ldg(reinterpret_cast<const uint4*>(
                                w2_u8 + ew_off + static_cast<int64_t>(row) * i_half) + b_lane);
                            const uint8_t* s2_row = s2_u8 + es_off + static_cast<int64_t>(row) * n_grp;
                            const float s0 = e4m3_lut[__ldg(s2_row + (2 * b_lane + 0))];
                            const float s1 = e4m3_lut[__ldg(s2_row + (2 * b_lane + 1))];
                            const float d0 = dot8_lut_f4(p2.x, fp4_lut, a0, a1)
                                           + dot8_lut_f4(p2.y, fp4_lut, a2, a3);
                            const float d1 = dot8_lut_f4(p2.z, fp4_lut, a4, a5)
                                           + dot8_lut_f4(p2.w, fp4_lut, a6, a7);
                            acc[r] = fmaf(d0, s0, fmaf(d1, s1, acc[r]));
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RN; ++r) {
        acc[r] = warp_reduce_sum(acc[r]);
        const int row = row0 + r;
        if (lane == 0 && row < H) {
            out_bf16[static_cast<int64_t>(tok) * H + row] = f32_to_bf16_bits(acc[r]);
        }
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
    const int b = static_cast<int>(idx - static_cast<int64_t>(row) * n_u4);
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

// Kernel 4: Mark active experts on GPU (0 CPU sync)
__global__ void mark_active_experts_kernel(
    const void* __restrict__ ids,
    int total_slots,
    int ids_is_i64,
    uint8_t* __restrict__ active_mask,
    int E) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_slots) return;
    const int e = read_expert_id(ids, idx, ids_is_i64);
    if (e >= 0 && e < E) {
        active_mask[e] = 1u;
    }
}

// Kernel 5: Zero-sync active-expert NVFP4 -> BF16 dequant across all E experts
__global__ void nvfp4_dequant_experts_bf16_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ s_u8,
    const float* __restrict__ gs_f32,
    const uint8_t* __restrict__ active_mask,
    uint16_t* __restrict__ out_bf16,
    int E,
    int N,
    int K,
    int gs_cols) {
    const int e = blockIdx.y;
    if (e >= E) return;
    if (active_mask != nullptr && __ldg(active_mask + e) == 0u) return;

    __shared__ float2 fp4_lut[256];
    __shared__ float e4m3_lut[256];
    init_luts(fp4_lut, e4m3_lut, threadIdx.x, 128);
    __syncthreads();

    const int n_u4 = K >> 5;
    const int n_grp = K >> 4;
    const int k_half = K >> 1;
    const int half_n = N >> 1;

    const float gs0 = __ldg(gs_f32 + static_cast<int64_t>(e) * gs_cols);
    const float gs1 = (gs_cols > 1) ? __ldg(gs_f32 + static_cast<int64_t>(e) * gs_cols + 1) : gs0;

    const int64_t w_exp = static_cast<int64_t>(e) * N * k_half;
    const int64_t s_exp = static_cast<int64_t>(e) * N * n_grp;
    const int64_t o_exp = static_cast<int64_t>(e) * N * K;

    const int64_t total_chunks = static_cast<int64_t>(N) * n_u4;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_chunks;
         idx += stride) {
        const int row = static_cast<int>(idx / n_u4);
        const int b = static_cast<int>(idx - static_cast<int64_t>(row) * n_u4);
        const float gs = (row < half_n) ? gs0 : gs1;

        const uint4 pw = __ldg(reinterpret_cast<const uint4*>(
            w_u8 + w_exp + static_cast<int64_t>(row) * k_half) + b);
        const uint8_t* sr = s_u8 + s_exp + static_cast<int64_t>(row) * n_grp;
        const float s0 = e4m3_lut[__ldg(sr + (2 * b + 0))] * gs;
        const float s1 = e4m3_lut[__ldg(sr + (2 * b + 1))] * gs;

        uint4* out_u4 = reinterpret_cast<uint4*>(
            out_bf16 + o_exp + static_cast<int64_t>(row) * K + static_cast<int64_t>(b) * 32);
        out_u4[0] = dequant_u32_to_bf16_u4(pw.x, fp4_lut, s0);
        out_u4[1] = dequant_u32_to_bf16_u4(pw.y, fp4_lut, s0);
        out_u4[2] = dequant_u32_to_bf16_u4(pw.z, fp4_lut, s1);
        out_u4[3] = dequant_u32_to_bf16_u4(pw.w, fp4_lut, s1);
    }
}

// Kernel 6 helper (16 elements per g -> 4 uint32 words of FP8 bytes)
__device__ __forceinline__ uint32_t cvt_nvfp4_byte2_to_fp8x4(
    uint32_t two_bytes,
    const float2* __restrict__ fp4_lut,
    float sc) {
    const float2 p0 = fp4_lut[two_bytes & 0xFFu];
    const float2 p1 = fp4_lut[(two_bytes >> 8) & 0xFFu];
    return static_cast<uint32_t>(f32_to_e4m3fn_bits(p0.x * sc))
         | (static_cast<uint32_t>(f32_to_e4m3fn_bits(p0.y * sc)) << 8)
         | (static_cast<uint32_t>(f32_to_e4m3fn_bits(p1.x * sc)) << 16)
         | (static_cast<uint32_t>(f32_to_e4m3fn_bits(p1.y * sc)) << 24);
}

__global__ void nvfp4_dequant_experts_fp8_blk128_v2_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ s_u8,
    const float* __restrict__ gs_f32,
    const uint8_t* __restrict__ active_mask,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int E,
    int N,
    int K,
    int gs_cols) {
    const int e = blockIdx.z;
    if (e >= E) return;
    if (active_mask != nullptr && __ldg(active_mask + e) == 0u) return;

    const int bn = blockIdx.y;
    const int bk = blockIdx.x;
    const int tid = threadIdx.x;
    const int row = bn * 128 + tid;
    if (row >= N) return;

    __shared__ float2 fp4_lut[256];
    __shared__ float e4m3_lut[256];
    __shared__ uint8_t sh_w[128][64];
    __shared__ uint8_t sh_s[128][8];
    __shared__ float sh_wmax[4];
    __shared__ float sh_blk_sc;

    init_luts(fp4_lut, e4m3_lut, tid, 128);
    __syncthreads();

    const int half_n = N >> 1;
    const float gs0 = __ldg(gs_f32 + static_cast<int64_t>(e) * gs_cols);
    const float gs1 = (gs_cols > 1) ? __ldg(gs_f32 + static_cast<int64_t>(e) * gs_cols + 1) : gs0;
    const float gs = (row < half_n) ? gs0 : gs1;

    const int k_half = K >> 1;
    const int n_grp = K >> 4;
    const int nb_n = N >> 7;
    const int nb_k = K >> 7;

    const uint4* src_w = reinterpret_cast<const uint4*>(
        w_u8 + (static_cast<int64_t>(e) * N + row) * k_half + bk * 64);
    uint4* dst_w = reinterpret_cast<uint4*>(sh_w[tid]);
    const uint4 w0 = __ldg(src_w + 0);
    const uint4 w1 = __ldg(src_w + 1);
    const uint4 w2 = __ldg(src_w + 2);
    const uint4 w3 = __ldg(src_w + 3);
    dst_w[0] = w0;
    dst_w[1] = w1;
    dst_w[2] = w2;
    dst_w[3] = w3;

    const uint2 src_s = __ldg(reinterpret_cast<const uint2*>(
        s_u8 + (static_cast<int64_t>(e) * N + row) * n_grp + bk * 8));
    *reinterpret_cast<uint2*>(sh_s[tid]) = src_s;

    const uint8_t* sb = reinterpret_cast<const uint8_t*>(&src_s);
    const uint32_t wu[16] = {
        w0.x, w0.y, w0.z, w0.w,
        w1.x, w1.y, w1.z, w1.w,
        w2.x, w2.y, w2.z, w2.w,
        w3.x, w3.y, w3.z, w3.w,
    };
    float local_max = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const float sc = fabsf(e4m3_lut[sb[g]] * gs);
        const uint32_t a = wu[g * 2 + 0];
        const uint32_t b = wu[g * 2 + 1];
        float m = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 pa = fp4_lut[(a >> (k * 8)) & 0xFFu];
            const float2 pb = fp4_lut[(b >> (k * 8)) & 0xFFu];
            m = fmaxf(m, fmaxf(fabsf(pa.x), fabsf(pa.y)));
            m = fmaxf(m, fmaxf(fabsf(pb.x), fabsf(pb.y)));
        }
        local_max = fmaxf(local_max, m * sc);
    }

    float rmax = warp_reduce_max(local_max);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sh_wmax[warp_id] = rmax;
    __syncthreads();

    if (tid == 0) {
        const float amax = fmaxf(fmaxf(sh_wmax[0], sh_wmax[1]), fmaxf(sh_wmax[2], sh_wmax[3]));
        const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
        sh_blk_sc = sc;
        out_scale[(static_cast<int64_t>(e) * nb_n + bn) * nb_k + bk] = sc;
    }
    __syncthreads();

    const float inv_blk_sc = 1.0f / sh_blk_sc;
    uint4* out_u4 = reinterpret_cast<uint4*>(
        out_fp8 + (static_cast<int64_t>(e) * N + row) * K + bk * 128);
    const uint32_t* sw_u32 = reinterpret_cast<const uint32_t*>(sh_w[tid]);

#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const float sc = e4m3_lut[sh_s[tid][g]] * gs * inv_blk_sc;
        const uint32_t a = sw_u32[g * 2 + 0];
        const uint32_t b = sw_u32[g * 2 + 1];
        uint4 ov;
        ov.x = cvt_nvfp4_byte2_to_fp8x4(a & 0xFFFFu, fp4_lut, sc);
        ov.y = cvt_nvfp4_byte2_to_fp8x4(a >> 16, fp4_lut, sc);
        ov.z = cvt_nvfp4_byte2_to_fp8x4(b & 0xFFFFu, fp4_lut, sc);
        ov.w = cvt_nvfp4_byte2_to_fp8x4(b >> 16, fp4_lut, sc);
        out_u4[g] = ov;
    }
}

// Kernel 7: Fast BF16 [Rows, K] -> ModelOpt NVFP4 (uint8 [Rows, K/2], E4M3FN [Rows, K/16])
// 1 thread processes 1 group of 16 BF16 elements (2 uint4 loads -> 1 uint2 NVFP4 store + 1 uint8 scale store)
__global__ void nvfp4_quant_mat_kernel(
    const uint16_t* __restrict__ in_bf16,
    uint8_t* __restrict__ out_w_u8,
    uint8_t* __restrict__ out_s_u8,
    float global_scale,
    int Rows,
    int K) {
    const int n_grp = K >> 4;
    const int k_half = K >> 1;
    const int64_t total_groups = static_cast<int64_t>(Rows) * n_grp;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_groups) return;

    const int row = static_cast<int>(idx / n_grp);
    const int g = static_cast<int>(idx - static_cast<int64_t>(row) * n_grp);
    const uint4* src = reinterpret_cast<const uint4*>(
        in_bf16 + static_cast<int64_t>(row) * K + static_cast<int64_t>(g) * 16);
    const uint4 v0 = __ldg(src + 0);
    const uint4 v1 = __ldg(src + 1);

    float xf[16];
    const uint32_t raw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float f0 = __uint_as_float((raw[i] & 0xFFFFu) << 16);
        const float f1 = __uint_as_float(raw[i] & 0xFFFF0000u);
        xf[i * 2 + 0] = f0;
        xf[i * 2 + 1] = f1;
        bmax = fmaxf(bmax, fmaxf(fabsf(f0), fabsf(f1)));
    }

    float raw_sf = bmax / (6.0f * global_scale);
    if (raw_sf > 448.0f) raw_sf = 448.0f;
    const uint8_t sb = f32_to_e4m3fn_bits(raw_sf);
    const float eff_sc = fmaxf(decode_e4m3fn(sb) * global_scale, 1e-12f);
    const float inv_sc = 1.0f / eff_sc;

    uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t n0 = quant_e2m1_nibble(xf[i * 2 + 0] * inv_sc);
        const uint8_t n1 = quant_e2m1_nibble(xf[i * 2 + 1] * inv_sc);
        p0 |= static_cast<uint32_t>(n0 | (n1 << 4)) << (i * 8);

        const uint8_t m0 = quant_e2m1_nibble(xf[8 + i * 2 + 0] * inv_sc);
        const uint8_t m1 = quant_e2m1_nibble(xf[8 + i * 2 + 1] * inv_sc);
        p1 |= static_cast<uint32_t>(m0 | (m1 << 4)) << (i * 8);
    }

    *reinterpret_cast<uint2*>(
        out_w_u8 + static_cast<int64_t>(row) * k_half + static_cast<int64_t>(g) * 8) = make_uint2(p0, p1);
    out_s_u8[static_cast<int64_t>(row) * n_grp + g] = sb;
}

// Kernel 8: Native NVFP4 Linear GEMV for Small M (M = 1..16 viaTM=1..4 + gy=cdiv(M,4))
// Block=128 (4 warps x RN rows per warp)
template <int TM, int RN>
__global__ void nvfp4_gemv_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ s_u8,
    float global_scale,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    int M_total,
    int N,
    int K) {
    __shared__ float2 fp4_lut[256];
    __shared__ float e4m3_lut[256];
    init_luts(fp4_lut, e4m3_lut, threadIdx.x, 128);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp_id) * RN;
    if (row0 >= N) return;
    const int m0 = blockIdx.y * 4;

    const int n_u4 = K >> 5;
    const int n_grp = K >> 4;
    const int k_half = K >> 1;

    float acc[RN][TM];
#pragma unroll
    for (int r = 0; r < RN; ++r) {
#pragma unroll
        for (int m = 0; m < TM; ++m) acc[r][m] = 0.0f;
    }

    for (int b = lane; b < n_u4; b += 32) {
        uint4 x0[TM], x1[TM], x2[TM], x3[TM];
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const int gm = m0 + m;
            if (gm < M_total) {
                const uint4* x_u4_row = reinterpret_cast<const uint4*>(
                    x_bf16 + static_cast<int64_t>(gm) * K);
                x0[m] = __ldg(x_u4_row + (b * 4 + 0));
                x1[m] = __ldg(x_u4_row + (b * 4 + 1));
                x2[m] = __ldg(x_u4_row + (b * 4 + 2));
                x3[m] = __ldg(x_u4_row + (b * 4 + 3));
            }
        }
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const uint4 pw = __ldg(reinterpret_cast<const uint4*>(
                    w_u8 + static_cast<int64_t>(row) * k_half) + b);
                const uint8_t* sr = s_u8 + static_cast<int64_t>(row) * n_grp;
                const float s0 = e4m3_lut[__ldg(sr + (2 * b + 0))];
                const float s1 = e4m3_lut[__ldg(sr + (2 * b + 1))];
#pragma unroll
                for (int m = 0; m < TM; ++m) {
                    if (m0 + m < M_total) {
                        const float d0 = dot8_lut_bf16(pw.x, fp4_lut, x0[m])
                                       + dot8_lut_bf16(pw.y, fp4_lut, x1[m]);
                        const float d1 = dot8_lut_bf16(pw.z, fp4_lut, x2[m])
                                       + dot8_lut_bf16(pw.w, fp4_lut, x3[m]);
                        acc[r][m] = fmaf(d0, s0, fmaf(d1, s1, acc[r][m]));
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RN; ++r) {
        const int row = row0 + r;
        const float bval = (lane == 0 && bias_bf16 != nullptr && row < N)
            ? __uint_as_float(static_cast<uint32_t>(__ldg(bias_bf16 + row)) << 16)
            : 0.0f;
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            acc[r][m] = warp_reduce_sum(acc[r][m]);
            const int gm = m0 + m;
            if (lane == 0 && row < N && gm < M_total) {
                out_bf16[static_cast<int64_t>(gm) * N + row] =
                    f32_to_bf16_bits(acc[r][m] * global_scale + bval);
            }
        }
    }
}

}  // namespace

extern "C" int musa_nvfp4_moe_forward_v1(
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
    const int topk_val = topk & 0xFFFF;
    if (M <= 0 || topk_val <= 0 || H <= 0 || I <= 0) return -1;
    if ((H & 31) != 0 || (I & 31) != 0) return -1;
    if ((x_bf16 & 15) != 0 || (w13_u8 & 15) != 0 || (w2_u8 & 15) != 0 || (act_buf & 15) != 0) return -1;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_);
    const int nslots = M * topk_val;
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

extern "C" int musa_nvfp4_moe_forward_v2(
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
    const int topk_val = topk & 0xFFFF;
    if (M <= 0 || topk_val <= 0 || H <= 0 || I <= 0) return -1;
    if ((H & 31) != 0 || (I & 31) != 0) return -1;
    if ((x_bf16 & 15) != 0 || (w13_u8 & 15) != 0 || (w2_u8 & 15) != 0 || (act_buf & 15) != 0) return -1;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_);
    const int nslots = M * topk_val;
    dim3 block(128, 1, 1);

    // Gate+Up: 2 rows per warp (8 rows/CTA) cuts CTAs & x loads 2x
    dim3 grid_gu((I + 7) / 8, nslots, 1);
    nvfp4_gu_swiglu_v2_kernel<2><<<grid_gu, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16),
        reinterpret_cast<const uint8_t*>(w13_u8),
        reinterpret_cast<const uint8_t*>(s13_u8),
        reinterpret_cast<const float*>(gs13_f32),
        reinterpret_cast<const void*>(ids),
        reinterpret_cast<float*>(act_buf),
        H, I, topk, ids_is_i64);

    // Down: SMEM-cached pre-scaled activations when (topk * I <= 8192 and n_u4 <= 32)
    const int n_u4 = I >> 5;
    if (n_u4 <= 32 && (32 % n_u4) == 0 && topk_val <= 64 && topk_val * I <= 8192) {
        const size_t smem_bytes = (256 * sizeof(float2) + 256 * sizeof(float) + 64 * sizeof(int)
                                 + static_cast<size_t>(topk_val) * I * sizeof(float));
        dim3 grid_dn((H + 7) / 8, M, 1);
        nvfp4_down_det_smem_kernel<2><<<grid_dn, block, smem_bytes, stream>>>(
            reinterpret_cast<const float*>(act_buf),
            reinterpret_cast<const uint8_t*>(w2_u8),
            reinterpret_cast<const uint8_t*>(s2_u8),
            reinterpret_cast<const float*>(gs2_f32),
            reinterpret_cast<const void*>(ids),
            reinterpret_cast<const void*>(wts),
            reinterpret_cast<uint16_t*>(out_bf16),
            H, I, topk, ids_is_i64, wts_is_bf16);
    } else {
        dim3 grid_dn((H + 3) / 4, M, 1);
        nvfp4_down_det_kernel<<<grid_dn, block, 0, stream>>>(
            reinterpret_cast<const float*>(act_buf),
            reinterpret_cast<const uint8_t*>(w2_u8),
            reinterpret_cast<const uint8_t*>(s2_u8),
            reinterpret_cast<const float*>(gs2_f32),
            reinterpret_cast<const void*>(ids),
            reinterpret_cast<const void*>(wts),
            reinterpret_cast<uint16_t*>(out_bf16),
            H, I, topk, ids_is_i64, wts_is_bf16);
    }

    return static_cast<int>(musaGetLastError());
}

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
    return musa_nvfp4_moe_forward_v2(
        stream_, x_bf16, w13_u8, s13_u8, gs13_f32,
        w2_u8, s2_u8, gs2_f32, ids, wts, act_buf, out_bf16,
        M, H, I, topk, ids_is_i64, wts_is_bf16);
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

extern "C" int musa_nvfp4_mark_active_experts(
    uintptr_t stream_,
    uintptr_t ids,
    int total_slots,
    int ids_is_i64,
    uintptr_t active_mask_u8,
    int E) {
    if (E <= 0 || total_slots < 0) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_);
    musaMemsetAsync(reinterpret_cast<void*>(active_mask_u8), 0, static_cast<size_t>(E), stream);
    if (total_slots > 0) {
        const int blocks = (total_slots + 255) / 256;
        mark_active_experts_kernel<<<dim3(blocks, 1, 1), dim3(256, 1, 1), 0, stream>>>(
            reinterpret_cast<const void*>(ids),
            total_slots,
            ids_is_i64,
            reinterpret_cast<uint8_t*>(active_mask_u8),
            E);
    }
    return static_cast<int>(musaGetLastError());
}

extern "C" int musa_nvfp4_dequant_experts_bf16(
    uintptr_t stream_,
    uintptr_t w_u8,
    uintptr_t s_u8,
    uintptr_t gs_f32,
    uintptr_t active_mask_u8,
    uintptr_t out_bf16,
    int E,
    int N,
    int K,
    int gs_cols) {
    if (E <= 0 || N <= 0 || K <= 0 || (K & 31) != 0 || (gs_cols != 1 && gs_cols != 2)) return -1;
    if ((w_u8 & 15) != 0 || (out_bf16 & 15) != 0) return -1;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_);
    const int64_t chunks_per_exp = static_cast<int64_t>(N) * (K >> 5);
    int gx = static_cast<int>((chunks_per_exp + 127) / 128);
    if (gx > 512) gx = 512;
    if (gx < 1) gx = 1;
    nvfp4_dequant_experts_bf16_kernel<<<dim3(gx, E, 1), dim3(128, 1, 1), 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_u8),
        reinterpret_cast<const uint8_t*>(s_u8),
        reinterpret_cast<const float*>(gs_f32),
        active_mask_u8 ? reinterpret_cast<const uint8_t*>(active_mask_u8) : nullptr,
        reinterpret_cast<uint16_t*>(out_bf16),
        E, N, K, gs_cols);
    return static_cast<int>(musaGetLastError());
}

extern "C" int musa_nvfp4_dequant_experts_fp8(
    uintptr_t stream_,
    uintptr_t w_u8,
    uintptr_t s_u8,
    uintptr_t gs_f32,
    uintptr_t active_mask_u8,
    uintptr_t out_fp8,
    uintptr_t out_scale_f32,
    int E,
    int N,
    int K,
    int gs_cols) {
    if (E <= 0 || N <= 0 || K <= 0 || (N & 127) != 0 || (K & 127) != 0 || (gs_cols != 1 && gs_cols != 2)) return -1;
    if ((w_u8 & 15) != 0 || (out_fp8 & 15) != 0) return -1;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_);
    dim3 grid(K >> 7, N >> 7, E);
    nvfp4_dequant_experts_fp8_blk128_v2_kernel<<<grid, dim3(128, 1, 1), 0, stream>>>(
        reinterpret_cast<const uint8_t*>(w_u8),
        reinterpret_cast<const uint8_t*>(s_u8),
        reinterpret_cast<const float*>(gs_f32),
        active_mask_u8 ? reinterpret_cast<const uint8_t*>(active_mask_u8) : nullptr,
        reinterpret_cast<uint8_t*>(out_fp8),
        reinterpret_cast<float*>(out_scale_f32),
        E, N, K, gs_cols);
    return static_cast<int>(musaGetLastError());
}

extern "C" int musa_nvfp4_quant_mat(
    uintptr_t stream_,
    uintptr_t in_bf16,
    uintptr_t out_w_u8,
    uintptr_t out_s_u8,
    float global_scale,
    int Rows,
    int K) {
    if (Rows <= 0 || K <= 0 || (K & 31) != 0 || global_scale <= 0.0f) return -1;
    if ((in_bf16 & 15) != 0 || (out_w_u8 & 7) != 0) return -1;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_);
    const int64_t total_groups = static_cast<int64_t>(Rows) * (K >> 4);
    const int blocks = static_cast<int>((total_groups + 255) / 256);
    nvfp4_quant_mat_kernel<<<dim3(blocks, 1, 1), dim3(256, 1, 1), 0, stream>>>(
        reinterpret_cast<const uint16_t*>(in_bf16),
        reinterpret_cast<uint8_t*>(out_w_u8),
        reinterpret_cast<uint8_t*>(out_s_u8),
        global_scale,
        Rows, K);
    return static_cast<int>(musaGetLastError());
}

extern "C" int musa_nvfp4_gemv(
    uintptr_t stream_,
    uintptr_t x_bf16,
    uintptr_t w_u8,
    uintptr_t s_u8,
    float global_scale,
    uintptr_t bias_bf16,
    uintptr_t out_bf16,
    int M,
    int N,
    int K) {
    if (M < 1 || M > 16 || N <= 0 || K <= 0 || (K & 31) != 0) return -1;
    if ((x_bf16 & 15) != 0 || (w_u8 & 15) != 0) return -1;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_);
    const int gy = (M + 3) / 4;
    const dim3 block(128, 1, 1);
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_bf16);
    const uint8_t* wp = reinterpret_cast<const uint8_t*>(w_u8);
    const uint8_t* sp = reinterpret_cast<const uint8_t*>(s_u8);
    const uint16_t* bp = bias_bf16 ? reinterpret_cast<const uint16_t*>(bias_bf16) : nullptr;
    uint16_t* op = reinterpret_cast<uint16_t*>(out_bf16);

    // 2 rows per warp for large vocab (N >= 16384), 1 row per warp otherwise
    if (N >= 16384) {
        const dim3 grid((N + 7) / 8, gy, 1);
        if (M <= 1) nvfp4_gemv_kernel<1, 2><<<grid, block, 0, stream>>>(xp, wp, sp, global_scale, bp, op, M, N, K);
        else if (M <= 2) nvfp4_gemv_kernel<2, 2><<<grid, block, 0, stream>>>(xp, wp, sp, global_scale, bp, op, M, N, K);
        else if (M <= 3) nvfp4_gemv_kernel<3, 2><<<grid, block, 0, stream>>>(xp, wp, sp, global_scale, bp, op, M, N, K);
        else nvfp4_gemv_kernel<4, 2><<<grid, block, 0, stream>>>(xp, wp, sp, global_scale, bp, op, M, N, K);
    } else {
        const dim3 grid((N + 3) / 4, gy, 1);
        if (M <= 1) nvfp4_gemv_kernel<1, 1><<<grid, block, 0, stream>>>(xp, wp, sp, global_scale, bp, op, M, N, K);
        else if (M <= 2) nvfp4_gemv_kernel<2, 1><<<grid, block, 0, stream>>>(xp, wp, sp, global_scale, bp, op, M, N, K);
        else if (M <= 3) nvfp4_gemv_kernel<3, 1><<<grid, block, 0, stream>>>(xp, wp, sp, global_scale, bp, op, M, N, K);
        else nvfp4_gemv_kernel<4, 1><<<grid, block, 0, stream>>>(xp, wp, sp, global_scale, bp, op, M, N, K);
    }
    return static_cast<int>(musaGetLastError());
}
