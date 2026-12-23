// Specialized SM80 (A100) BF16-width compute engine for native MXFP4 weights.
//
// Design highlights:
// 1. Canonical row-major packed MXFP4 layout shared directly with NUMA host shards:
//      W: [S, N, K/2] uint8  (low nibble = even k, high nibble = odd k)
//      S: [S, N, K/32] uint8 (E8M0 exponent bytes; val = 2^(s - 127), s==0 -> 2^-127)
//    Zero Marlin repack and zero K-transpose staging buffers required.
// 2. Pure-register bitwise E2M1 -> __nv_bfloat162 decode via explicit PTX mul.rn.bf16x2
//    (non-FTZ, exact across all 16 nibbles including subnormal +-0.5) and pure BF16x2
//    E8M0 scaling (zero __constant__ LUT bank serialization, zero FP32 dequant intermediate).
// 3. Kernel 1 (Small-M decode, M=1..32): in-kernel active-slot compaction (CUDA Graph safe),
//    quarter-warp (8 lanes = 128B coalesced uint4) vectorized BF16x2 Gate+Up+Clamped-SwiGLU
//    and Down projection with additive weighted atomicAdd accumulation.
// 4. Kernel 2 (Large-M prefill, M>=16): multi-stage cp.async.cg.shared.global Tensor Core
//    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 grouped GEMM consuming row-major
//    [Et, N, K/2] directly, plus vectorized bf16x2 clamped SwiGLU epilogue.

#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace sm80_mxfp4 {

// ---------------------------------------------------------------------------
// Pure-register BF16x2 MXFP4 dequant helpers
// ---------------------------------------------------------------------------

// Bitwise E2M1 packed byte -> __nv_bfloat162 (lo nibble in .x / low16, hi nibble in .y / high16).
// Value before scaling: E2M1 in BF16 * 2^-126; explicit mul.rn.bf16x2 by 2^+126 (0x7E807E80)
// produces exact BF16x2 values {+-0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}.
__device__ __forceinline__ __nv_bfloat162 e2m1_byte_to_bf162(uint32_t b) {
    uint32_t p = ((b & 0xF0u) << 24) | ((b & 0x0Fu) << 12);
    uint32_t raw = (p & 0x80008000u) | ((p & 0x70007000u) >> 6);
    constexpr uint32_t kBias2p126 = 0x7E807E80u;
    const __nv_bfloat162 r2 = *reinterpret_cast<const __nv_bfloat162*>(&raw);
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&kBias2p126);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __hmul2(r2, b2);
#else
    return r2;
#endif
}

// Broadcast single E8M0 scale byte -> packed BF16x2 bits.
__device__ __forceinline__ uint32_t e8m0_to_bf162_u32(uint32_t s) {
    uint32_t bf = (s == 0u) ? 0x0040u : ((s >= 255u) ? 0u : (s << 7));
    return bf | (bf << 16);
}

// Convert E8M0 byte -> float scalar (exact 2^(s-127) for 1..254, 2^-127 for 0, 0 for 255).
__device__ __forceinline__ float e8m0_to_f32(uint32_t s) {
    uint32_t bits = (s == 0u) ? 0x00400000u : ((s >= 255u) ? 0u : (s << 23));
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t pack_bf162_mul(uint32_t a_u32, uint32_t b_u32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(&a_u32);
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&b_u32);
    __nv_bfloat162 o2 = __hmul2(a2, b2);
    return *reinterpret_cast<const uint32_t*>(&o2);
#else
    return 0u;
#endif
}

__device__ __forceinline__ __nv_bfloat162 bf162_hadd2(__nv_bfloat162 a, __nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __hadd2(a, b);
#else
    return a;
#endif
}

__device__ __forceinline__ __nv_bfloat162 bf162_hmul2(__nv_bfloat162 a, __nv_bfloat162 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __hmul2(a, b);
#else
    return a;
#endif
}

__device__ __forceinline__ __nv_bfloat162 bf162_hfma2(__nv_bfloat162 a, __nv_bfloat162 b, __nv_bfloat162 c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __hfma2(a, b, c);
#else
    return c;
#endif
}

//Exhaustive verification kernel for all 16 nibbles x 255 E8M0 scale values in BF16x2.
__global__ void dequant_verify_kernel(
    const uint8_t* __restrict__ bytes,   // [N]
    const uint8_t* __restrict__ scales,  // [N]
    __nv_bfloat162* __restrict__ out_unscaled,
    __nv_bfloat162* __restrict__ out_scaled,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    __nv_bfloat162 w = e2m1_byte_to_bf162((uint32_t)bytes[idx]);
    out_unscaled[idx] = w;
    uint32_t sc_u32 = e8m0_to_bf162_u32((uint32_t)scales[idx]);
    uint32_t wu = *reinterpret_cast<const uint32_t*>(&w);
    uint32_t scaled_u = pack_bf162_mul(wu, sc_u32);
    out_scaled[idx] = *reinterpret_cast<const __nv_bfloat162*>(&scaled_u);
}

// ---------------------------------------------------------------------------
// Kernel 1: Small-M Decode (M=1..32) In-Kernel Dispatch + BF16x2 Vectorized Compute
// ---------------------------------------------------------------------------

template <int MAX_A, int MAX_SLOTS>
__global__ void smallm_build_active_slots_kernel(
    const int32_t* __restrict__ topk_ids,       // [T, TOPK]
    const float* __restrict__ topk_weights,     // [T, TOPK]
    const int32_t* __restrict__ expert_to_slot, // [E], -1 if not GPU-resident
    int32_t* __restrict__ active_slot_id,       // [MAX_SLOTS], -1 unused
    int32_t* __restrict__ active_cnt,           // [MAX_SLOTS]
    int32_t* __restrict__ active_tok,           // [MAX_SLOTS, MAX_A]
    float* __restrict__ active_wt,              // [MAX_SLOTS, MAX_A]
    int T,
    int TOPK,
    int E
) {
    __shared__ int32_t sh_slot[MAX_SLOTS];
    __shared__ int32_t sh_cnt[MAX_SLOTS];
    __shared__ int32_t sh_nslots;

    if (threadIdx.x == 0) {
        int nslots = 0;
        const int nass = T * TOPK;
        for (int ai = 0; ai < nass; ++ai) {
            int e = topk_ids[ai];
            int slot = (e >= 0 && e < E) ? expert_to_slot[e] : -1;
            if (slot < 0) continue;
            float w = topk_weights[ai];
            if (w == 0.0f) continue;
            int found = -1;
            for (int u = 0; u < nslots; ++u) {
                if (sh_slot[u] == slot) {
                    found = u;
                    break;
                }
            }
            if (found < 0) {
                if (nslots >= MAX_SLOTS) continue;
                found = nslots++;
                sh_slot[found] = slot;
                sh_cnt[found] = 0;
            }
            int c = sh_cnt[found];
            if (c < MAX_A) {
                active_tok[found * MAX_A + c] = ai / TOPK;
                active_wt[found * MAX_A + c] = w;
                sh_cnt[found] = c + 1;
            }
        }
        sh_nslots = nslots;
    }
    __syncthreads();

    int nslots = sh_nslots;
    for (int s = threadIdx.x; s < MAX_SLOTS; s += blockDim.x) {
        if (s < nslots) {
            active_slot_id[s] = sh_slot[s];
            active_cnt[s] = sh_cnt[s];
        } else {
            active_slot_id[s] = -1;
            active_cnt[s] = 0;
        }
    }
}

__device__ __forceinline__ float qwarp_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 8);
    return v;
}

// Decode 16 packed bytes (uint4) -> 16 BF16x2 registers once per 32-element MXFP4 group.
__device__ __forceinline__ void decode_group32_bf16x2(uint4 w16, __nv_bfloat162 wf[16]) {
    const uint32_t wwords[4] = {w16.x, w16.y, w16.z, w16.w};
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t ww = wwords[wi];
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            wf[wi * 4 + bi] = e2m1_byte_to_bf162((ww >> (8 * bi)) & 0xFFu);
        }
    }
}

// Dot decoded 32-element BF16x2 weights against one token's 32 BF16 activations (loaded as 4 x uint4).
__device__ __forceinline__ float dot_group32_one_tok(
    const __nv_bfloat162 wf[16],
    const __nv_bfloat162 xv[16],
    float sc_f32,
    float acc
) {
    uint32_t z = 0u;
    const __nv_bfloat162 zero2 = *reinterpret_cast<const __nv_bfloat162*>(&z);
    __nv_bfloat162 s0 = zero2, s1 = zero2;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s0 = bf162_hfma2(wf[2 * i], xv[2 * i], s0);
        s1 = bf162_hfma2(wf[2 * i + 1], xv[2 * i + 1], s1);
    }
    __nv_bfloat162 s = bf162_hadd2(s0, s1);
    float2 fs = __bfloat1622float2(s);
    return fmaf(fs.x + fs.y, sc_f32, acc);
}

template <int MAX_A, int ROWS_PER_CTA>
__global__ void mxfp4_smallm_gate_up_swiglu_kernel(
    const __nv_bfloat16* __restrict__ X,        // [T, H]
    const uint8_t* __restrict__ W13,            // [S, 2*I, H/2]
    const uint8_t* __restrict__ S13,            // [S, 2*I, H/32]
    const int32_t* __restrict__ active_slot_id, // [num_active_slots]
    const int32_t* __restrict__ active_cnt,     // [num_active_slots]
    const int32_t* __restrict__ active_tok,     // [num_active_slots, MAX_A]
    __nv_bfloat16* __restrict__ inter,          // [num_active_slots * MAX_A, I]
    int H,
    int I,
    float limit
) {
    const int slot_idx = blockIdx.y;
    const int slot = __ldg(active_slot_id + slot_idx);
    if (slot < 0) return;
    const int na = __ldg(active_cnt + slot_idx);
    if (na <= 0) return;

    // 8 threads per (gate_n, up_n) pair; ROWS_PER_CTA pairs per CTA => ROWS_PER_CTA * 8 threads/CTA
    const int qwarp_id = threadIdx.x >> 3;
    const int lane = threadIdx.x & 7;
    const int n = blockIdx.x * ROWS_PER_CTA + qwarp_id;
    if (n >= I) return;

    int toks[MAX_A];
#pragma unroll
    for (int c = 0; c < MAX_A; ++c) {
        toks[c] = (c < na) ? __ldg(active_tok + slot_idx * MAX_A + c) : 0;
    }

    const int64_t half_h = H >> 1;
    const int64_t sc_h = H >> 5;
    const uint8_t* wg_ptr = W13 + ((int64_t)slot * (2 * I) + n) * half_h;
    const uint8_t* wu_ptr = W13 + ((int64_t)slot * (2 * I) + I + n) * half_h;
    const uint8_t* sg_ptr = S13 + ((int64_t)slot * (2 * I) + n) * sc_h;
    const uint8_t* su_ptr = S13 + ((int64_t)slot * (2 * I) + I + n) * sc_h;

    float acc_g[MAX_A];
    float acc_u[MAX_A];
#pragma unroll
    for (int c = 0; c < MAX_A; ++c) {
        acc_g[c] = 0.0f;
        acc_u[c] = 0.0f;
    }

    const int ngroups = (int)sc_h;
    for (int grp = lane; grp < ngroups; grp += 8) {
        const uint4 wg16 = __ldg(reinterpret_cast<const uint4*>(wg_ptr + (int64_t)grp * 16));
        const uint4 wu16 = __ldg(reinterpret_cast<const uint4*>(wu_ptr + (int64_t)grp * 16));
        const float scg = e8m0_to_f32((uint32_t)__ldg(sg_ptr + grp));
        const float scu = e8m0_to_f32((uint32_t)__ldg(su_ptr + grp));
        __nv_bfloat162 wfg[16];
        __nv_bfloat162 wfu[16];
        decode_group32_bf16x2(wg16, wfg);
        decode_group32_bf16x2(wu16, wfu);

        for (int c = 0; c < na; ++c) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (int64_t)toks[c] * H + (int64_t)grp * 32);
            __nv_bfloat162 xv[16];
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                uint4 x16 = __ldg(xp + v);
                xv[v * 4 + 0] = *reinterpret_cast<const __nv_bfloat162*>(&x16.x);
                xv[v * 4 + 1] = *reinterpret_cast<const __nv_bfloat162*>(&x16.y);
                xv[v * 4 + 2] = *reinterpret_cast<const __nv_bfloat162*>(&x16.z);
                xv[v * 4 + 3] = *reinterpret_cast<const __nv_bfloat162*>(&x16.w);
            }
            acc_g[c] = dot_group32_one_tok(wfg, xv, scg, acc_g[c]);
            acc_u[c] = dot_group32_one_tok(wfu, xv, scu, acc_u[c]);
        }
    }

#pragma unroll
    for (int c = 0; c < MAX_A; ++c) {
        if (c >= na) break;
        float g = qwarp_sum_f32(acc_g[c]);
        float u = qwarp_sum_f32(acc_u[c]);
        if (lane == 0) {
            if (limit > 0.0f) {
                g = fminf(g, limit);
                u = fminf(fmaxf(u, -limit), limit);
            }
            float act = g * (1.0f / (1.0f + __expf(-g))) * u;
            inter[(int64_t)(slot_idx * MAX_A + c) * I + n] = __float2bfloat16(act);
        }
    }
}

template <int MAX_A, int ROWS_PER_CTA>
__global__ void mxfp4_smallm_down_kernel(
    const __nv_bfloat16* __restrict__ inter,    // [num_active_slots * MAX_A, I]
    const uint8_t* __restrict__ W2,             // [S, H, I/2]
    const uint8_t* __restrict__ S2,             // [S, H, I/32]
    const int32_t* __restrict__ active_slot_id, // [num_active_slots]
    const int32_t* __restrict__ active_cnt,     // [num_active_slots]
    const int32_t* __restrict__ active_tok,     // [num_active_slots, MAX_A]
    const float* __restrict__ active_wt,        // [num_active_slots, MAX_A]
    float* __restrict__ out_f32,                // [T, H]
    int H,
    int I
) {
    const int slot_idx = blockIdx.y;
    const int slot = __ldg(active_slot_id + slot_idx);
    if (slot < 0) return;
    const int na = __ldg(active_cnt + slot_idx);
    if (na <= 0) return;

    const int qwarp_id = threadIdx.x >> 3;
    const int lane = threadIdx.x & 7;
    const int h = blockIdx.x * ROWS_PER_CTA + qwarp_id;
    if (h >= H) return;

    int toks[MAX_A];
    float wts[MAX_A];
#pragma unroll
    for (int c = 0; c < MAX_A; ++c) {
        if (c < na) {
            toks[c] = __ldg(active_tok + slot_idx * MAX_A + c);
            wts[c] = __ldg(active_wt + slot_idx * MAX_A + c);
        } else {
            toks[c] = 0;
            wts[c] = 0.0f;
        }
    }

    const int64_t half_i = I >> 1;
    const int64_t sc_i = I >> 5;
    const uint8_t* w2_ptr = W2 + ((int64_t)slot * H + h) * half_i;
    const uint8_t* s2_ptr = S2 + ((int64_t)slot * H + h) * sc_i;

    float acc[MAX_A];
#pragma unroll
    for (int c = 0; c < MAX_A; ++c) acc[c] = 0.0f;

    const int ngroups = (int)sc_i;
    for (int grp = lane; grp < ngroups; grp += 8) {
        const uint4 w16 = __ldg(reinterpret_cast<const uint4*>(w2_ptr + (int64_t)grp * 16));
        const float sc = e8m0_to_f32((uint32_t)__ldg(s2_ptr + grp));
        __nv_bfloat162 wf[16];
        decode_group32_bf16x2(w16, wf);
        for (int c = 0; c < na; ++c) {
            const uint4* xp = reinterpret_cast<const uint4*>(
                inter + (int64_t)(slot_idx * MAX_A + c) * I + (int64_t)grp * 32);
            __nv_bfloat162 xv[16];
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                uint4 x16 = __ldg(xp + v);
                xv[v * 4 + 0] = *reinterpret_cast<const __nv_bfloat162*>(&x16.x);
                xv[v * 4 + 1] = *reinterpret_cast<const __nv_bfloat162*>(&x16.y);
                xv[v * 4 + 2] = *reinterpret_cast<const __nv_bfloat162*>(&x16.z);
                xv[v * 4 + 3] = *reinterpret_cast<const __nv_bfloat162*>(&x16.w);
            }
            acc[c] = dot_group32_one_tok(wf, xv, sc, acc[c]);
        }
    }

#pragma unroll
    for (int c = 0; c < MAX_A; ++c) {
        if (c >= na) break;
        float val = qwarp_sum_f32(acc[c]);
        if (lane == 0) {
            atomicAdd(&out_f32[(int64_t)toks[c] * H + h], val * wts[c]);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Large-M Prefill Tensor Core Grouped GEMM (mma.sync.m16n8k16)
//   Consumes canonical row-major W [Et, N, K/2] + S [Et, N, K/32] directly!
// ---------------------------------------------------------------------------

// Clamped SwiGLU BF16x2 epilogue: inter [R, 2*I] -> act [R, I]
__global__ void clamped_swiglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ inter, // [R, 2*I]
    __nv_bfloat16* __restrict__ act,         // [R, I]
    int R,
    int I,
    float limit
) {
    const int row = blockIdx.y;
    const int col2 = blockIdx.x * blockDim.x + threadIdx.x; // 2 elements per thread
    const int col = col2 * 2;
    if (row >= R || col >= I) return;

    const __nv_bfloat16* row_ptr = inter + (int64_t)row * (2 * I);
    __nv_bfloat162* out_ptr = reinterpret_cast<__nv_bfloat162*>(act + (int64_t)row * I);

    if (col + 1 < I) {
        const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(row_ptr + col);
        const __nv_bfloat162 u2 = *reinterpret_cast<const __nv_bfloat162*>(row_ptr + I + col);
        float2 fg = __bfloat1622float2(g2);
        float2 fu = __bfloat1622float2(u2);
        if (limit > 0.0f) {
            fg.x = fminf(fg.x, limit);
            fg.y = fminf(fg.y, limit);
            fu.x = fminf(fmaxf(fu.x, -limit), limit);
            fu.y = fminf(fmaxf(fu.y, -limit), limit);
        }
        float ox = fg.x * (1.0f / (1.0f + __expf(-fg.x))) * fu.x;
        float oy = fg.y * (1.0f / (1.0f + __expf(-fg.y))) * fu.y;
        out_ptr[col2] = __floats2bfloat162_rn(ox, oy);
    } else {
        float fg = __bfloat162float(row_ptr[col]);
        float fu = __bfloat162float(row_ptr[I + col]);
        if (limit > 0.0f) {
            fg = fminf(fg, limit);
            fu = fminf(fmaxf(fu, -limit), limit);
        }
        act[(int64_t)row * I + col] = __float2bfloat16(fg * (1.0f / (1.0f + __expf(-fg))) * fu);
    }
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_dst, const void* gmem_src, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_dst), "l"(gmem_src), "r"(src_bytes)
    );
#endif
}

__device__ __forceinline__ void cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

__device__ __forceinline__ uint32_t smem_ptr_u32(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
#else
    return 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t a[4], uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(smem_addr)
    );
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
#endif
}

// Tile: BM=64 (2x2 warps) or BM=16 (1x4 warps), BN=64, BK=64, STAGES=2.
// Constraints: K % 64 == 0. Supports distinct input gather (in_tok) and scatter atomicAdd (out_tok).
template <bool HAS_IN_GATHER, bool HAS_OUT_SCATTER, bool OUT_F32_ATOMIC, int BM_TILE>
__global__ void __launch_bounds__(128, 2) mxfp4_tc_grouped_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M_src, K]
    const int32_t* __restrict__ in_tok,      // [n_rows] if HAS_IN_GATHER else nullptr
    const int32_t* __restrict__ out_tok,     // [n_rows] if HAS_OUT_SCATTER else nullptr
    const float* __restrict__ wts,           // [n_rows] if non-null else nullptr
    const int32_t* __restrict__ seg_start,   // [Et + 1]
    const uint8_t* __restrict__ W,           // [Et, N, K/2]
    const uint8_t* __restrict__ S,           // [Et, N, K/32]
    void* __restrict__ Out,                  // bf16 [n_rows, N] or f32 [T_out, N]
    int K,
    int N,
    int out_ld
) {
    constexpr int BM = BM_TILE;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int STAGES = 2;
    constexpr int M_SUB = (BM_TILE == 16) ? 1 : 2;
    constexpr int N_SUB = (BM_TILE == 16) ? 2 : 4;
    constexpr int A_STEPS = (BM_TILE == 16) ? 1 : 4;
    constexpr int A_STRIDE = 72;
    constexpr int BW_STRIDE = 48;
    constexpr int BS_STRIDE = 4;

    __shared__ alignas(16) __nv_bfloat16 sm_A[STAGES][BM * A_STRIDE];
    __shared__ alignas(16) uint8_t sm_Bw[STAGES][BN * BW_STRIDE];
    __shared__ alignas(16) uint8_t sm_Bs[STAGES][BN * BS_STRIDE];
    __shared__ int32_t sm_in_tok[BM];

    const int e = blockIdx.z;
    const int base = __ldg(seg_start + e);
    const int end = __ldg(seg_start + e + 1);
    const int mt = blockIdx.y;
    const int m0 = base + mt * BM;
    if (m0 >= end) return;
    const int n0 = blockIdx.x * BN;
    if (n0 >= N) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = (BM_TILE == 16) ? 0 : (warp_id >> 1);
    const int warp_n = (BM_TILE == 16) ? warp_id : (warp_id & 1);

    if (tid < BM) {
        int g_row = m0 + tid;
        if (g_row < end) {
            sm_in_tok[tid] = HAS_IN_GATHER ? __ldg(in_tok + g_row) : g_row;
        } else {
            sm_in_tok[tid] = -1;
        }
    }
    __syncthreads();

    const int64_t half_k = K >> 1;
    const int64_t sc_k = K >> 5;
    const uint8_t* W_e = W + (int64_t)e * N * half_k;
    const uint8_t* S_e = S + (int64_t)e * N * sc_k;

    float acc[M_SUB][N_SUB][4];
#pragma unroll
    for (int im = 0; im < M_SUB; ++im) {
#pragma unroll
        for (int in = 0; in < N_SUB; ++in) {
            acc[im][in][0] = 0.0f;
            acc[im][in][1] = 0.0f;
            acc[im][in][2] = 0.0f;
            acc[im][in][3] = 0.0f;
        }
    }

    const int num_k_tiles = K / BK;

    auto issue_stage = [&](int kt, int stg) {
        const int kk = kt * BK;
        const int a_row_sub = tid >> 3;
        const int a_k8 = (tid & 7) << 3;
#pragma unroll
        for (int s = 0; s < A_STEPS; ++s) {
            int mr = s * 16 + a_row_sub;
            int tok = sm_in_tok[mr];
            bool valid = (tok >= 0);
            const void* src = valid ? (X + (int64_t)tok * K + kk + a_k8) : X;
            uint32_t dst = smem_ptr_u32(&sm_A[stg][mr * A_STRIDE + a_k8]);
            cp_async_cg_16(dst, src, valid ? 16 : 0);
        }
        {
            int br = tid >> 1;
            int bk16 = (tid & 1) << 4;
            int ng = n0 + br;
            bool valid = (ng < N);
            const void* src = valid ? (W_e + (int64_t)ng * half_k + (kk >> 1) + bk16) : W_e;
            uint32_t dst = smem_ptr_u32(&sm_Bw[stg][br * BW_STRIDE + bk16]);
            cp_async_cg_16(dst, src, valid ? 16 : 0);
        }
        if (tid < BN) {
            int ng = n0 + tid;
            if (ng < N) {
                uint16_t sv = *reinterpret_cast<const uint16_t*>(S_e + (int64_t)ng * sc_k + (kk >> 5));
                *reinterpret_cast<uint16_t*>(&sm_Bs[stg][tid * BS_STRIDE]) = sv;
            } else {
                *reinterpret_cast<uint16_t*>(&sm_Bs[stg][tid * BS_STRIDE]) = 0x7F7Fu;
            }
        }
        cp_async_commit_group();
    };

    if (num_k_tiles > 0) {
        issue_stage(0, 0);
    }

    const int grp_l = lane_id >> 2;
    const int k_l = lane_id & 3;
    const int ldm_q = lane_id >> 3;
    const int ldm_r = lane_id & 7;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur_stg = kt & 1;
        if (kt + 1 < num_k_tiles) {
            issue_stage(kt + 1, cur_stg ^ 1);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        uint32_t sc_bf162[N_SUB][2];
#pragma unroll
        for (int in = 0; in < N_SUB; ++in) {
            int nr = warp_n * (N_SUB * 8) + in * 8 + grp_l;
            uint16_t sv = *reinterpret_cast<const uint16_t*>(&sm_Bs[cur_stg][nr * BS_STRIDE]);
            sc_bf162[in][0] = e8m0_to_bf162_u32((uint32_t)(sv & 0xFFu));
            sc_bf162[in][1] = e8m0_to_bf162_u32((uint32_t)((sv >> 8) & 0xFFu));
        }

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int sc_idx = ks >> 1;
            uint32_t frag_a[M_SUB][4];
#pragma unroll
            for (int im = 0; im < M_SUB; ++im) {
                int a_row = warp_m * 32 + im * 16 + (ldm_q & 1) * 8 + ldm_r;
                int a_col = ks * 16 + (ldm_q >> 1) * 8;
                uint32_t addr = smem_ptr_u32(&sm_A[cur_stg][a_row * A_STRIDE + a_col]);
                ldmatrix_x4(frag_a[im], addr);
            }

#pragma unroll
            for (int in = 0; in < N_SUB; ++in) {
                int nr = warp_n * (N_SUB * 8) + in * 8 + grp_l;
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(
                    &sm_Bw[cur_stg][nr * BW_STRIDE + ks * 8 + 0]);
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(
                    &sm_Bw[cur_stg][nr * BW_STRIDE + ks * 8 + 4]);
                const uint32_t b0_raw = (w0 >> (8 * k_l)) & 0xFFu;
                const uint32_t b1_raw = (w1 >> (8 * k_l)) & 0xFFu;
                __nv_bfloat162 bf0 = e2m1_byte_to_bf162(b0_raw);
                __nv_bfloat162 bf1 = e2m1_byte_to_bf162(b1_raw);
                uint32_t b0_u = pack_bf162_mul(*reinterpret_cast<const uint32_t*>(&bf0), sc_bf162[in][sc_idx]);
                uint32_t b1_u = pack_bf162_mul(*reinterpret_cast<const uint32_t*>(&bf1), sc_bf162[in][sc_idx]);
                uint32_t frag_b[2] = {b0_u, b1_u};

#pragma unroll
                for (int im = 0; im < M_SUB; ++im) {
                    mma_m16n8k16_bf16(acc[im][in], frag_a[im], frag_b, acc[im][in]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int im = 0; im < M_SUB; ++im) {
        int m_loc0 = warp_m * 32 + im * 16 + grp_l;
        int m_loc1 = m_loc0 + 8;
        int g0 = m0 + m_loc0;
        int g1 = m0 + m_loc1;
        bool v0 = (g0 < end);
        bool v1 = (g1 < end);
        float w0 = (v0 && wts != nullptr) ? __ldg(wts + g0) : 1.0f;
        float w1 = (v1 && wts != nullptr) ? __ldg(wts + g1) : 1.0f;
        int out_r0 = v0 ? (HAS_OUT_SCATTER ? __ldg(out_tok + g0) : g0) : -1;
        int out_r1 = v1 ? (HAS_OUT_SCATTER ? __ldg(out_tok + g1) : g1) : -1;

#pragma unroll
        for (int in = 0; in < N_SUB; ++in) {
            int ng = n0 + warp_n * (N_SUB * 8) + in * 8 + 2 * k_l;
            if (ng + 1 < N) {
                if (OUT_F32_ATOMIC) {
                    float* dst = reinterpret_cast<float*>(Out);
                    if (v0 && out_r0 >= 0) {
                        atomicAdd(&dst[(int64_t)out_r0 * out_ld + ng + 0], acc[im][in][0] * w0);
                        atomicAdd(&dst[(int64_t)out_r0 * out_ld + ng + 1], acc[im][in][1] * w0);
                    }
                    if (v1 && out_r1 >= 0) {
                        atomicAdd(&dst[(int64_t)out_r1 * out_ld + ng + 0], acc[im][in][2] * w1);
                        atomicAdd(&dst[(int64_t)out_r1 * out_ld + ng + 1], acc[im][in][3] * w1);
                    }
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(Out);
                    if (v0 && out_r0 >= 0) {
                        *reinterpret_cast<__nv_bfloat162*>(&dst[(int64_t)out_r0 * out_ld + ng]) =
                            __floats2bfloat162_rn(acc[im][in][0] * w0, acc[im][in][1] * w0);
                    }
                    if (v1 && out_r1 >= 0) {
                        *reinterpret_cast<__nv_bfloat162*>(&dst[(int64_t)out_r1 * out_ld + ng]) =
                            __floats2bfloat162_rn(acc[im][in][2] * w1, acc[im][in][3] * w1);
                    }
                }
            } else if (ng < N) {
                if (OUT_F32_ATOMIC) {
                    float* dst = reinterpret_cast<float*>(Out);
                    if (v0 && out_r0 >= 0) atomicAdd(&dst[(int64_t)out_r0 * out_ld + ng], acc[im][in][0] * w0);
                    if (v1 && out_r1 >= 0) atomicAdd(&dst[(int64_t)out_r1 * out_ld + ng], acc[im][in][2] * w1);
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(Out);
                    if (v0 && out_r0 >= 0) dst[(int64_t)out_r0 * out_ld + ng] = __float2bfloat16(acc[im][in][0] * w0);
                    if (v1 && out_r1 >= 0) dst[(int64_t)out_r1 * out_ld + ng] = __float2bfloat16(acc[im][in][2] * w1);
                }
            }
        }
    }
}

template <int MAX_A, bool IS_DOWN, bool SPLITK_ATOMIC, int BK>
__global__ void __launch_bounds__(128, 2) mxfp4_smallm_tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,          // [!IS_DOWN: T, K] or [IS_DOWN: MAX_SLOTS*MAX_A, K]
    const uint8_t* __restrict__ W,                // [S, N, K/2]
    const uint8_t* __restrict__ S,                // [S, N, K/32]
    const int32_t* __restrict__ scratch_slot_id,  // [MAX_SLOTS]
    const int32_t* __restrict__ scratch_cnt,      // [MAX_SLOTS]
    const int32_t* __restrict__ scratch_tok,      // [MAX_SLOTS * MAX_A]
    const float* __restrict__ scratch_wt,         // [MAX_SLOTS * MAX_A] (IS_DOWN)
    float* __restrict__ Out,                      // [!IS_DOWN: gu_f32 MAX_SLOTS*MAX_A*N] or [IS_DOWN: out_f32 T*N]
    int K,
    int N,
    int split_k,
    int m_tiles
) {
    constexpr int BM = 16;
    constexpr int BN = 64;
    constexpr int STAGES = 2;
    constexpr int N_SUB = 2;
    constexpr int A_STRIDE = BK + 8;
    constexpr int BW_STRIDE = (BK / 2) + 16;
    constexpr int BS_STRIDE = 4;

    const int s = blockIdx.z;
    const int cnt = __ldg(scratch_cnt + s);
    const int m_tile = blockIdx.y % m_tiles;
    const int sk = blockIdx.y / m_tiles;
    const int m0 = m_tile * BM;
    if (m0 >= cnt) return;

    const int n0 = blockIdx.x * BN;
    if (n0 >= N) return;

    const int slot = __ldg(scratch_slot_id + s);
    if (slot < 0) return;

    const int num_k_tiles = K / BK;
    const int kt_start = (num_k_tiles * sk) / split_k;
    const int kt_end = (num_k_tiles * (sk + 1)) / split_k;
    if (kt_start >= kt_end) return;

    __shared__ alignas(16) __nv_bfloat16 sm_A[STAGES][BM * A_STRIDE];
    __shared__ alignas(16) uint8_t sm_Bw[STAGES][BN * BW_STRIDE];
    __shared__ alignas(16) uint8_t sm_Bs[STAGES][BN * BS_STRIDE];
    __shared__ int32_t sm_in_tok[BM];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    if (tid < BM) {
        const int mr = m0 + tid;
        if (mr < cnt) {
            sm_in_tok[tid] = IS_DOWN ? (s * MAX_A + mr) : __ldg(scratch_tok + (int64_t)s * MAX_A + mr);
        } else {
            sm_in_tok[tid] = -1;
        }
    }
    __syncthreads();

    const int64_t half_k = K >> 1;
    const int64_t sc_k = K >> 5;
    const uint8_t* W_e = W + (int64_t)slot * N * half_k;
    const uint8_t* S_e = S + (int64_t)slot * N * sc_k;

    float acc[N_SUB][4];
#pragma unroll
    for (int in = 0; in < N_SUB; ++in) {
        acc[in][0] = 0.0f;
        acc[in][1] = 0.0f;
        acc[in][2] = 0.0f;
        acc[in][3] = 0.0f;
    }

    constexpr int A_THREADS_PER_ROW = BK / 8;
    constexpr int A_ROWS_PER_PASS = 128 / A_THREADS_PER_ROW;
    constexpr int K_A_PASSES = BM / A_ROWS_PER_PASS;
    constexpr int B_CHUNKS_PER_ROW = BK / 32;
    constexpr int B_ROWS_PER_PASS = 128 / B_CHUNKS_PER_ROW;
    constexpr int K_B_PASSES = BN / B_ROWS_PER_PASS;

    auto issue_stage = [&](int kt, int stg) {
        const int kk = kt * BK;
#pragma unroll
        for (int p = 0; p < K_A_PASSES; ++p) {
            const int a_row = p * A_ROWS_PER_PASS + (tid / A_THREADS_PER_ROW);
            const int a_k8 = (tid & (A_THREADS_PER_ROW - 1)) << 3;
            const int tok = sm_in_tok[a_row];
            const bool valid_a = (tok >= 0);
            const void* src_a = valid_a ? (X + (int64_t)tok * K + kk + a_k8) : X;
            cp_async_cg_16(smem_ptr_u32(&sm_A[stg][a_row * A_STRIDE + a_k8]), src_a, valid_a ? 16 : 0);
        }

#pragma unroll
        for (int p = 0; p < K_B_PASSES; ++p) {
            const int br = p * B_ROWS_PER_PASS + (tid / B_CHUNKS_PER_ROW);
            const int bk16 = (tid & (B_CHUNKS_PER_ROW - 1)) << 4;
            const int ng = n0 + br;
            const bool valid_b = (ng < N);
            const void* src_b = valid_b ? (W_e + (int64_t)ng * half_k + (kk >> 1) + bk16) : W_e;
            cp_async_cg_16(smem_ptr_u32(&sm_Bw[stg][br * BW_STRIDE + bk16]), src_b, valid_b ? 16 : 0);
        }

        if (tid < BN) {
            const int s_ng = n0 + tid;
            if constexpr (BK == 128) {
                if (s_ng < N) {
                    const uint32_t sv = *reinterpret_cast<const uint32_t*>(S_e + (int64_t)s_ng * sc_k + (kk >> 5));
                    *reinterpret_cast<uint32_t*>(&sm_Bs[stg][tid * BS_STRIDE]) = sv;
                } else {
                    *reinterpret_cast<uint32_t*>(&sm_Bs[stg][tid * BS_STRIDE]) = 0x7F7F7F7Fu;
                }
            } else {
                if (s_ng < N) {
                    const uint16_t sv = *reinterpret_cast<const uint16_t*>(S_e + (int64_t)s_ng * sc_k + (kk >> 5));
                    *reinterpret_cast<uint16_t*>(&sm_Bs[stg][tid * BS_STRIDE]) = sv;
                } else {
                    *reinterpret_cast<uint16_t*>(&sm_Bs[stg][tid * BS_STRIDE]) = 0x7F7Fu;
                }
            }
        }
        cp_async_commit_group();
    };

    issue_stage(kt_start, 0);

    const int grp_l = lane_id >> 2;
    const int k_l = lane_id & 3;
    const int ldm_q = lane_id >> 3;
    const int ldm_r = lane_id & 7;
    constexpr int NUM_SC_GROUPS = BK / 32;

    for (int kt = kt_start; kt < kt_end; ++kt) {
        const int cur_stg = (kt - kt_start) & 1;
        if (kt + 1 < kt_end) {
            issue_stage(kt + 1, cur_stg ^ 1);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        uint32_t sv_Packed[N_SUB];
#pragma unroll
        for (int in = 0; in < N_SUB; ++in) {
            const int nr = warp_id * (N_SUB * 8) + in * 8 + grp_l;
            sv_Packed[in] = *reinterpret_cast<const uint32_t*>(&sm_Bs[cur_stg][nr * BS_STRIDE]);
        }

#pragma unroll
        for (int kg = 0; kg < NUM_SC_GROUPS; ++kg) {
            uint32_t sc_bf162[N_SUB];
#pragma unroll
            for (int in = 0; in < N_SUB; ++in) {
                sc_bf162[in] = e8m0_to_bf162_u32((sv_Packed[in] >> (8 * kg)) & 0xFFu);
            }
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int ks = kg * 2 + sub;
                uint32_t frag_a[4];
                const int a_row = (ldm_q & 1) * 8 + ldm_r;
                const int a_col = ks * 16 + (ldm_q >> 1) * 8;
                ldmatrix_x4(frag_a, smem_ptr_u32(&sm_A[cur_stg][a_row * A_STRIDE + a_col]));

#pragma unroll
                for (int in = 0; in < N_SUB; ++in) {
                    const int nr = warp_id * (N_SUB * 8) + in * 8 + grp_l;
                    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(&sm_Bw[cur_stg][nr * BW_STRIDE + ks * 8 + 0]);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(&sm_Bw[cur_stg][nr * BW_STRIDE + ks * 8 + 4]);
                    const uint32_t b0_raw = (w0 >> (8 * k_l)) & 0xFFu;
                    const uint32_t b1_raw = (w1 >> (8 * k_l)) & 0xFFu;
                    __nv_bfloat162 bf0 = e2m1_byte_to_bf162(b0_raw);
                    __nv_bfloat162 bf1 = e2m1_byte_to_bf162(b1_raw);
                    uint32_t b0_u = pack_bf162_mul(*reinterpret_cast<const uint32_t*>(&bf0), sc_bf162[in]);
                    uint32_t b1_u = pack_bf162_mul(*reinterpret_cast<const uint32_t*>(&bf1), sc_bf162[in]);
                    uint32_t frag_b[2] = {b0_u, b1_u};
                    mma_m16n8k16_bf16(acc[in], frag_a, frag_b, acc[in]);
                }
            }
        }
        __syncthreads();
    }

    const int mr0 = m0 + grp_l;
    const int mr1 = mr0 + 8;
    const bool v0 = (mr0 < cnt);
    const bool v1 = (mr1 < cnt);
    const float w0 = (IS_DOWN && v0) ? __ldg(scratch_wt + (int64_t)s * MAX_A + mr0) : 1.0f;
    const float w1 = (IS_DOWN && v1) ? __ldg(scratch_wt + (int64_t)s * MAX_A + mr1) : 1.0f;
    const int out_r0 = v0 ? (IS_DOWN ? __ldg(scratch_tok + (int64_t)s * MAX_A + mr0) : (s * MAX_A + mr0)) : -1;
    const int out_r1 = v1 ? (IS_DOWN ? __ldg(scratch_tok + (int64_t)s * MAX_A + mr1) : (s * MAX_A + mr1)) : -1;

#pragma unroll
    for (int in = 0; in < N_SUB; ++in) {
        const int ng = n0 + warp_id * (N_SUB * 8) + in * 8 + 2 * k_l;
        if (ng + 1 < N) {
            if constexpr (SPLITK_ATOMIC || IS_DOWN) {
                if (v0 && out_r0 >= 0) {
                    atomicAdd(&Out[(int64_t)out_r0 * N + ng + 0], acc[in][0] * w0);
                    atomicAdd(&Out[(int64_t)out_r0 * N + ng + 1], acc[in][1] * w0);
                }
                if (v1 && out_r1 >= 0) {
                    atomicAdd(&Out[(int64_t)out_r1 * N + ng + 0], acc[in][2] * w1);
                    atomicAdd(&Out[(int64_t)out_r1 * N + ng + 1], acc[in][3] * w1);
                }
            } else {
                if (v0 && out_r0 >= 0) {
                    *reinterpret_cast<float2*>(&Out[(int64_t)out_r0 * N + ng]) = make_float2(acc[in][0], acc[in][1]);
                }
                if (v1 && out_r1 >= 0) {
                    *reinterpret_cast<float2*>(&Out[(int64_t)out_r1 * N + ng]) = make_float2(acc[in][2], acc[in][3]);
                }
            }
        } else if (ng < N) {
            if constexpr (SPLITK_ATOMIC || IS_DOWN) {
                if (v0 && out_r0 >= 0) atomicAdd(&Out[(int64_t)out_r0 * N + ng], acc[in][0] * w0);
                if (v1 && out_r1 >= 0) atomicAdd(&Out[(int64_t)out_r1 * N + ng], acc[in][2] * w1);
            } else {
                if (v0 && out_r0 >= 0) Out[(int64_t)out_r0 * N + ng] = acc[in][0];
                if (v1 && out_r1 >= 0) Out[(int64_t)out_r1 * N + ng] = acc[in][2];
            }
        }
    }
}

template <int MAX_A>
__global__ void mxfp4_smallm_swiglu_zero_kernel(
    float* __restrict__ gu_f32,               // [MAX_SLOTS * MAX_A, 2*I]
    const int32_t* __restrict__ scratch_cnt,  // [MAX_SLOTS]
    __nv_bfloat16* __restrict__ inter_bf16,   // [MAX_SLOTS * MAX_A, I]
    int I,
    float limit
) {
    const int s = blockIdx.z;
    const int m = blockIdx.y;
    if (m >= __ldg(scratch_cnt + s)) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= I) return;

    const int64_t row = (int64_t)s * MAX_A + m;
    const int64_t base = row * (2 * I);
    float g = gu_f32[base + i];
    float u = gu_f32[base + I + i];
    gu_f32[base + i] = 0.0f;
    gu_f32[base + I + i] = 0.0f;

    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    const float val = (g / (1.0f + __expf(-g))) * u;
    inter_bf16[row * I + i] = __float2bfloat16(val);
}

}  // namespace sm80_mxfp4

// ---------------------------------------------------------------------------
// PyTorch bindings
// ---------------------------------------------------------------------------

std::vector<torch::Tensor> dequant_verify(torch::Tensor bytes, torch::Tensor scales) {
    TORCH_CHECK(bytes.is_cuda() && scales.is_cuda());
    TORCH_CHECK(bytes.dtype() == torch::kUInt8 && scales.dtype() == torch::kUInt8);
    int64_t N = bytes.numel();
    TORCH_CHECK(scales.numel() == N);
    auto out_u = torch::empty({N, 2}, bytes.options().dtype(torch::kBFloat16));
    auto out_s = torch::empty({N, 2}, bytes.options().dtype(torch::kBFloat16));
    if (N > 0) {
        cudaStream_t stream = c10::cuda::getCurrentCUDAStream(bytes.device().index()).stream();
        int blocks = (int)((N + 255) / 256);
        sm80_mxfp4::dequant_verify_kernel<<<blocks, 256, 0, stream>>>(
            bytes.data_ptr<uint8_t>(),
            scales.data_ptr<uint8_t>(),
            reinterpret_cast<__nv_bfloat162*>(out_u.data_ptr()),
            reinterpret_cast<__nv_bfloat162*>(out_s.data_ptr()),
            (int)N
        );
    }
    return {out_u, out_s};
}

template <int MAX_A, int MAX_SLOTS>
static void launch_smallm_impl(
    torch::Tensor x_bf16,
    torch::Tensor w13_u8,
    torch::Tensor s13_u8,
    torch::Tensor w2_u8,
    torch::Tensor s2_u8,
    torch::Tensor topk_ids_i32,
    torch::Tensor topk_wts_f32,
    torch::Tensor expert_to_slot_i32,
    torch::Tensor scratch_slot_id,
    torch::Tensor scratch_cnt,
    torch::Tensor scratch_tok,
    torch::Tensor scratch_wt,
    torch::Tensor scratch_inter_bf16,
    torch::Tensor out_f32,
    double swiglu_limit
) {
    const int T = (int)x_bf16.size(0);
    const int H = (int)x_bf16.size(1);
    const int I = (int)(w13_u8.size(1) / 2);
    const int TOPK = (int)topk_ids_i32.size(1);
    const int E = (int)expert_to_slot_i32.size(0);
    const int S = (int)w13_u8.size(0);
    const int launch_slots = std::max(1, std::min(MAX_SLOTS, std::min(S, T * TOPK)));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_bf16.device().index()).stream();

    sm80_mxfp4::smallm_build_active_slots_kernel<MAX_A, MAX_SLOTS><<<1, 128, 0, stream>>>(
        topk_ids_i32.data_ptr<int32_t>(),
        topk_wts_f32.data_ptr<float>(),
        expert_to_slot_i32.data_ptr<int32_t>(),
        scratch_slot_id.data_ptr<int32_t>(),
        scratch_cnt.data_ptr<int32_t>(),
        scratch_tok.data_ptr<int32_t>(),
        scratch_wt.data_ptr<float>(),
        T,
        TOPK,
        E
    );

    constexpr int GU_ROWS = 8; // 8 * 8 = 64 threads/CTA
    dim3 grid_gu((unsigned)((I + GU_ROWS - 1) / GU_ROWS), (unsigned)launch_slots, 1);
    sm80_mxfp4::mxfp4_smallm_gate_up_swiglu_kernel<MAX_A, GU_ROWS><<<grid_gu, GU_ROWS * 8, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
        w13_u8.data_ptr<uint8_t>(),
        s13_u8.data_ptr<uint8_t>(),
        scratch_slot_id.data_ptr<int32_t>(),
        scratch_cnt.data_ptr<int32_t>(),
        scratch_tok.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(scratch_inter_bf16.data_ptr()),
        H,
        I,
        (float)swiglu_limit
    );

    constexpr int DN_ROWS = 16; // 16 * 8 = 128 threads/CTA
    dim3 grid_dn((unsigned)((H + DN_ROWS - 1) / DN_ROWS), (unsigned)launch_slots, 1);
    sm80_mxfp4::mxfp4_smallm_down_kernel<MAX_A, DN_ROWS><<<grid_dn, DN_ROWS * 8, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(scratch_inter_bf16.data_ptr()),
        w2_u8.data_ptr<uint8_t>(),
        s2_u8.data_ptr<uint8_t>(),
        scratch_slot_id.data_ptr<int32_t>(),
        scratch_cnt.data_ptr<int32_t>(),
        scratch_tok.data_ptr<int32_t>(),
        scratch_wt.data_ptr<float>(),
        out_f32.data_ptr<float>(),
        H,
        I
    );
}

template <int MAX_A, int MAX_SLOTS>
static void launch_smallm_tc_impl(
    torch::Tensor x_bf16,
    torch::Tensor w13_u8,
    torch::Tensor s13_u8,
    torch::Tensor w2_u8,
    torch::Tensor s2_u8,
    torch::Tensor topk_ids_i32,
    torch::Tensor topk_wts_f32,
    torch::Tensor expert_to_slot_i32,
    torch::Tensor scratch_slot_id,
    torch::Tensor scratch_cnt,
    torch::Tensor scratch_tok,
    torch::Tensor scratch_wt,
    torch::Tensor scratch_inter_bf16,
    torch::Tensor scratch_gu_f32,
    torch::Tensor out_f32,
    double swiglu_limit,
    int split_k_gu,
    int split_k_dn
) {
    const int T = (int)x_bf16.size(0);
    const int H = (int)x_bf16.size(1);
    const int S = (int)w13_u8.size(0);
    const int I = (int)(w13_u8.size(1) / 2);
    const int TOPK = (int)topk_ids_i32.size(1);
    const int E = (int)expert_to_slot_i32.size(0);
    const int launch_slots = std::max(1, std::min(MAX_SLOTS, std::min(S, T * TOPK)));
    const int m_act = std::max(1, std::min(T, MAX_A));
    const int m_tiles = (m_act + 15) / 16;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_bf16.device().index()).stream();

    sm80_mxfp4::smallm_build_active_slots_kernel<MAX_A, MAX_SLOTS><<<1, 128, 0, stream>>>(
        topk_ids_i32.data_ptr<int32_t>(),
        topk_wts_f32.data_ptr<float>(),
        expert_to_slot_i32.data_ptr<int32_t>(),
        scratch_slot_id.data_ptr<int32_t>(),
        scratch_cnt.data_ptr<int32_t>(),
        scratch_tok.data_ptr<int32_t>(),
        scratch_wt.data_ptr<float>(),
        T,
        TOPK,
        E
    );

    const bool gu_bk128 = ((H % 128) == 0);
    const bool dn_bk128 = ((I % 128) == 0);
    const int sk_gu = std::max(1, std::min(split_k_gu, H / (gu_bk128 ? 128 : 64)));
    const int sk_dn = std::max(1, std::min(split_k_dn, I / (dn_bk128 ? 128 : 64)));

    dim3 grid_gu((unsigned)((2 * I + 63) / 64), (unsigned)(sk_gu * m_tiles), (unsigned)launch_slots);
    auto run_gu = [&](auto atomic_tag, auto bk_tag) {
        constexpr bool IS_AT = decltype(atomic_tag)::value;
        constexpr int BK = decltype(bk_tag)::value;
        sm80_mxfp4::mxfp4_smallm_tc_splitk_kernel<MAX_A, false, IS_AT, BK><<<grid_gu, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
            w13_u8.data_ptr<uint8_t>(),
            s13_u8.data_ptr<uint8_t>(),
            scratch_slot_id.data_ptr<int32_t>(),
            scratch_cnt.data_ptr<int32_t>(),
            scratch_tok.data_ptr<int32_t>(),
            nullptr,
            scratch_gu_f32.data_ptr<float>(),
            H,
            2 * I,
            sk_gu,
            m_tiles
        );
    };
    if (sk_gu == 1) {
        if (gu_bk128) run_gu(std::false_type{}, std::integral_constant<int, 128>{});
        else run_gu(std::false_type{}, std::integral_constant<int, 64>{});
    } else {
        if (gu_bk128) run_gu(std::true_type{}, std::integral_constant<int, 128>{});
        else run_gu(std::true_type{}, std::integral_constant<int, 64>{});
    }

    dim3 grid_act((unsigned)((I + 255) / 256), (unsigned)m_act, (unsigned)launch_slots);
    sm80_mxfp4::mxfp4_smallm_swiglu_zero_kernel<MAX_A><<<grid_act, 256, 0, stream>>>(
        scratch_gu_f32.data_ptr<float>(),
        scratch_cnt.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(scratch_inter_bf16.data_ptr()),
        I,
        (float)swiglu_limit
    );

    dim3 grid_dn((unsigned)((H + 63) / 64), (unsigned)(sk_dn * m_tiles), (unsigned)launch_slots);
    auto run_dn = [&](auto bk_tag) {
        constexpr int BK = decltype(bk_tag)::value;
        sm80_mxfp4::mxfp4_smallm_tc_splitk_kernel<MAX_A, true, true, BK><<<grid_dn, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(scratch_inter_bf16.data_ptr()),
            w2_u8.data_ptr<uint8_t>(),
            s2_u8.data_ptr<uint8_t>(),
            scratch_slot_id.data_ptr<int32_t>(),
            scratch_cnt.data_ptr<int32_t>(),
            scratch_tok.data_ptr<int32_t>(),
            scratch_wt.data_ptr<float>(),
            out_f32.data_ptr<float>(),
            I,
            H,
            sk_dn,
            m_tiles
        );
    };
    if (dn_bk128) run_dn(std::integral_constant<int, 128>{});
    else run_dn(std::integral_constant<int, 64>{});
}

static int get_env_int_cached(const char* name, int defval) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : defval;
}

void mxfp4_smallm_moe(
    torch::Tensor x_bf16,
    torch::Tensor w13_u8,
    torch::Tensor s13_u8,
    torch::Tensor w2_u8,
    torch::Tensor s2_u8,
    torch::Tensor topk_ids_i32,
    torch::Tensor topk_wts_f32,
    torch::Tensor expert_to_slot_i32,
    torch::Tensor scratch_slot_id,
    torch::Tensor scratch_cnt,
    torch::Tensor scratch_tok,
    torch::Tensor scratch_wt,
    torch::Tensor scratch_inter_bf16,
    torch::Tensor scratch_gu_f32,
    torch::Tensor out_f32,
    double swiglu_limit,
    int64_t tc_min_t = -1,
    int64_t split_k_gu = -1,
    int64_t split_k_dn = -1
) {
    const int T = (int)x_bf16.size(0);
    if (T <= 0) return;
    const int H = (int)x_bf16.size(1);
    const int S = (int)w13_u8.size(0);
    const int I = (int)(w13_u8.size(1) / 2);
    const int TOPK = (int)topk_ids_i32.size(1);
    const int max_slots = (int)scratch_slot_id.size(0);
    const int max_a = (int)(scratch_tok.numel() / max_slots);
    TORCH_CHECK(T <= max_a, "T exceeds preallocated scratch_tok max_a");
    TORCH_CHECK(std::min(S, T * TOPK) <= max_slots, "active slots exceed scratch_slot_id");

    static const int kDefaultTcMinT = get_env_int_cached("XTS_SMALLM_TC_MIN_T", 6);
    static const int kEnvSplitKGu = get_env_int_cached("XTS_SMALLM_SPLITK_GU", 0);
    static const int kDefaultSplitKDn = get_env_int_cached("XTS_SMALLM_SPLITK_DN", 1);
    const int eff_tc_min_t = (tc_min_t >= 0) ? (int)tc_min_t : kDefaultTcMinT;
    const int eff_sk_gu = (split_k_gu > 0) ? (int)split_k_gu : (kEnvSplitKGu > 0 ? kEnvSplitKGu : (T >= 8 ? 4 : 1));
    const int eff_sk_dn = (split_k_dn > 0) ? (int)split_k_dn : kDefaultSplitKDn;

    const bool use_tc = (T >= eff_tc_min_t) && ((H % 64) == 0) && ((I % 64) == 0);
    if (use_tc) {
        TORCH_CHECK(scratch_gu_f32.numel() >= (int64_t)max_slots * max_a * (2 * I), "scratch_gu_f32 too small");
    }

    auto dispatch_bucket = [&](auto max_a_tag, auto max_slots_tag) {
        constexpr int BA = decltype(max_a_tag)::value;
        constexpr int BS = decltype(max_slots_tag)::value;
        if (use_tc) {
            launch_smallm_tc_impl<BA, BS>(
                x_bf16, w13_u8, s13_u8, w2_u8, s2_u8, topk_ids_i32, topk_wts_f32,
                expert_to_slot_i32, scratch_slot_id, scratch_cnt, scratch_tok, scratch_wt,
                scratch_inter_bf16, scratch_gu_f32, out_f32, swiglu_limit, eff_sk_gu, eff_sk_dn);
        } else {
            launch_smallm_impl<BA, BS>(
                x_bf16, w13_u8, s13_u8, w2_u8, s2_u8, topk_ids_i32, topk_wts_f32,
                expert_to_slot_i32, scratch_slot_id, scratch_cnt, scratch_tok, scratch_wt,
                scratch_inter_bf16, out_f32, swiglu_limit);
        }
    };

    // Dispatch specialized compile-time MAX_A & MAX_SLOTS buckets (minimal register pressure!)
    if (max_a <= 1 && max_slots <= 8) {
        dispatch_bucket(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{});
    } else if (max_a <= 4 && max_slots <= 24) {
        dispatch_bucket(std::integral_constant<int, 4>{}, std::integral_constant<int, 24>{});
    } else if (max_a <= 8 && max_slots <= 48) {
        dispatch_bucket(std::integral_constant<int, 8>{}, std::integral_constant<int, 48>{});
    } else if (max_a <= 16 && max_slots <= 96) {
        dispatch_bucket(std::integral_constant<int, 16>{}, std::integral_constant<int, 96>{});
    } else {
        TORCH_CHECK(max_a <= 32 && max_slots <= 192, "max_a<=32 and max_slots<=192 supported");
        dispatch_bucket(std::integral_constant<int, 32>{}, std::integral_constant<int, 192>{});
    }
}

void clamped_swiglu_bf16(torch::Tensor inter_bf16, torch::Tensor act_bf16, double swiglu_limit) {
    const int R = (int)inter_bf16.size(0);
    const int I = (int)(inter_bf16.size(1) / 2);
    if (R <= 0 || I <= 0) return;
    TORCH_CHECK(act_bf16.size(0) >= R && act_bf16.size(1) == I);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(inter_bf16.device().index()).stream();
    const int pairs = (I + 1) / 2;
    dim3 grid((unsigned)((pairs + 255) / 256), (unsigned)R, 1);
    sm80_mxfp4::clamped_swiglu_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(inter_bf16.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(act_bf16.data_ptr()),
        R,
        I,
        (float)swiglu_limit
    );
}

void mxfp4_grouped_gemm_tc(
    torch::Tensor x_bf16,
    c10::optional<torch::Tensor> in_tok_opt,
    c10::optional<torch::Tensor> out_tok_opt,
    c10::optional<torch::Tensor> wts_opt,
    torch::Tensor seg_start_i32,
    torch::Tensor w_u8,
    torch::Tensor s_u8,
    torch::Tensor out_tensor,
    int64_t max_e_rows
) {
    const int Et = (int)w_u8.size(0);
    const int N = (int)w_u8.size(1);
    const int K = (int)(w_u8.size(2) * 2);
    if (Et <= 0 || N <= 0 || K <= 0 || max_e_rows <= 0) return;
    TORCH_CHECK(K % 64 == 0, "mxfp4_grouped_gemm_tc requires K % 64 == 0, got K=", K);
    TORCH_CHECK(x_bf16.is_contiguous() && w_u8.is_contiguous() && s_u8.is_contiguous());

    const int bm_tile = (max_e_rows <= 16) ? 16 : 64;
    const int max_m_tiles = (int)((max_e_rows + bm_tile - 1) / bm_tile);
    const int n_tiles = (N + 63) / 64;
    dim3 grid((unsigned)n_tiles, (unsigned)max_m_tiles, (unsigned)Et);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x_bf16.device().index()).stream();

    const int32_t* in_tok_ptr = in_tok_opt.has_value() ? in_tok_opt->data_ptr<int32_t>() : nullptr;
    const int32_t* out_tok_ptr = out_tok_opt.has_value() ? out_tok_opt->data_ptr<int32_t>() : nullptr;
    const float* wts_ptr = wts_opt.has_value() ? wts_opt->data_ptr<float>() : nullptr;
    const int out_ld = (int)out_tensor.stride(0);
    const bool out_f32_atomic = (out_tensor.dtype() == torch::kFloat32);

    auto launch = [&](auto has_in_tag, auto has_out_tag, auto f32_tag) {
        if (bm_tile == 16) {
            sm80_mxfp4::mxfp4_tc_grouped_gemm_kernel<
                decltype(has_in_tag)::value,
                decltype(has_out_tag)::value,
                decltype(f32_tag)::value,
                16><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
                in_tok_ptr,
                out_tok_ptr,
                wts_ptr,
                seg_start_i32.data_ptr<int32_t>(),
                w_u8.data_ptr<uint8_t>(),
                s_u8.data_ptr<uint8_t>(),
                out_tensor.data_ptr(),
                K,
                N,
                out_ld
            );
        } else {
            sm80_mxfp4::mxfp4_tc_grouped_gemm_kernel<
                decltype(has_in_tag)::value,
                decltype(has_out_tag)::value,
                decltype(f32_tag)::value,
                64><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr()),
                in_tok_ptr,
                out_tok_ptr,
                wts_ptr,
                seg_start_i32.data_ptr<int32_t>(),
                w_u8.data_ptr<uint8_t>(),
                s_u8.data_ptr<uint8_t>(),
                out_tensor.data_ptr(),
                K,
                N,
                out_ld
            );
        }
    };

    if (in_tok_ptr != nullptr) {
        if (out_tok_ptr != nullptr) {
            if (out_f32_atomic) launch(std::true_type{}, std::true_type{}, std::true_type{});
            else launch(std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            if (out_f32_atomic) launch(std::true_type{}, std::false_type{}, std::true_type{});
            else launch(std::true_type{}, std::false_type{}, std::false_type{});
        }
    } else {
        if (out_tok_ptr != nullptr) {
            if (out_f32_atomic) launch(std::false_type{}, std::true_type{}, std::true_type{});
            else launch(std::false_type{}, std::true_type{}, std::false_type{});
        } else {
            if (out_f32_atomic) launch(std::false_type{}, std::false_type{}, std::true_type{});
            else launch(std::false_type{}, std::false_type{}, std::false_type{});
        }
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dequant_verify", &dequant_verify, "Verify SM80 BF16x2 MXFP4 dequant");
    m.def(
        "mxfp4_smallm_moe",
        &mxfp4_smallm_moe,
        "SM80 BF16x2+TC Split-K raw-MXFP4 Small-M MoE",
        py::arg("x_bf16"),
        py::arg("w13_u8"),
        py::arg("s13_u8"),
        py::arg("w2_u8"),
        py::arg("s2_u8"),
        py::arg("topk_ids_i32"),
        py::arg("topk_wts_f32"),
        py::arg("expert_to_slot_i32"),
        py::arg("scratch_slot_id"),
        py::arg("scratch_cnt"),
        py::arg("scratch_tok"),
        py::arg("scratch_wt"),
        py::arg("scratch_inter_bf16"),
        py::arg("scratch_gu_f32"),
        py::arg("out_f32"),
        py::arg("swiglu_limit"),
        py::arg("tc_min_t") = -1,
        py::arg("split_k_gu") = -1,
        py::arg("split_k_dn") = -1
    );
    m.def("clamped_swiglu_bf16", &clamped_swiglu_bf16, "SM80 BF16x2 clamped SwiGLU");
    m.def("mxfp4_grouped_gemm_tc", &mxfp4_grouped_gemm_tc, "SM80 BF16 Tensor Core raw-MXFP4 grouped GEMM");
}
