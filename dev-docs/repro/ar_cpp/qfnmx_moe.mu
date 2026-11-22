// qfnmx_moe.mu — MXFP4 小 M 专家 GEMV（decode bs=1），**合并访存版**
//
// 布局（同 src/.../quantization/mxfp4.py:571，per-rank / TP 切分后）：
//   W [E, N, K/2] u8  低 nibble = 偶 k、高 nibble = 奇 k（E2M1）
//   S [E, N, K/32] u8 e8m0：scale = 2^(b-127)
//
// 每个 warp 负责一个输出列 n：32 个 lane 沿 K 方向**连续**读 uint32（合并访存），
// 每个 uint32 = 8 个 k；lane 内先按 e8m0 块缩放累加，最后 warp shuffle 归约。
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <cstdint>

#define QB2F(x) __bfloat162float(x)

__constant__ float c_e2m1[16] = {
    0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __forceinline__ float e8m0(unsigned b) { return exp2f((float)((int)b - 127)); }

// 一个 warp 算一个 (slot, n) 的内积；blockDim.x = 32 * WARPS
template <int WARPS>
__device__ __forceinline__ float gemv_one(const uint8_t* __restrict__ Wr,
                                          const uint8_t* __restrict__ Sr,
                                          const __mt_bfloat16* __restrict__ sx, int npk) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float acc = 0.f;
    for (int w = lane; w < npk / 4; w += 32) {
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(Wr) + w);
        const float sc = e8m0(__ldg(Sr + (w >> 2)));
        const int k0 = w * 8;
        float p = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const unsigned nib = (v >> (4 * q)) & 0xF;  // 每个 uint32 内 k 递增
            p = fmaf(c_e2m1[nib], QB2F(sx[k0 + q]), p);
        }
        acc = fmaf(sc, p, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;  // 只有 lane0 有效
}

// ---------------- gate_up：gu[slots, N]，N = 2*I ----------------
extern "C" __global__ void moe_gu_kernel(const __mt_bfloat16* __restrict__ x, const uint8_t* __restrict__ W,
                                         const uint8_t* __restrict__ S, const int* __restrict__ ids,
                                         float* __restrict__ gu, int K, int N) {
    extern __shared__ __mt_bfloat16 smem_x[];  // K 个 bf16
    for (int i = threadIdx.x; i < K; i += blockDim.x) smem_x[i] = x[i];
    __syncthreads();
    const int slot = blockIdx.y;
    const int e = __ldg(ids + slot);
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (e < 0 || n >= N) return;
    const int64_t base = (int64_t)e * N * (K / 2) + (int64_t)n * (K / 2);
    const float v = gemv_one<0>(W + base, S + (int64_t)e * N * (K / 32) + (int64_t)n * (K / 32),
                                smem_x, K / 2);
    if ((threadIdx.x & 31) == 0) gu[(int64_t)slot * N + n] = v;
}

// SwiGLU：gu[slots, 2I] -> act[slots, I]
extern "C" __global__ void moe_swiglu_kernel(const float* __restrict__ gu, float* __restrict__ act,
                                             int I) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= I) return;
    const int slot = blockIdx.y;
    const float g = gu[(int64_t)slot * 2 * I + i];
    const float u = gu[(int64_t)slot * 2 * I + I + i];
    act[(int64_t)slot * I + i] = (g / (1.f + expf(-g))) * u;
}

// ---------------- down：out[H] += wts[slot] * act[slot,:] @ W2[e,:,:] ----------------
extern "C" __global__ void moe_dn_kernel(const float* __restrict__ act, const uint8_t* __restrict__ W,
                                         const uint8_t* __restrict__ S, const int* __restrict__ ids,
                                         const float* __restrict__ wts, float* __restrict__ out,
                                         int I, int H) {
    extern __shared__ float smem_a[];  // I 个 float
    const float* ar_g = act + (int64_t)blockIdx.z * I;
    for (int i = threadIdx.x; i < I; i += blockDim.x) smem_a[i] = ar_g[i];
    __syncthreads();
    const int e = __ldg(ids + blockIdx.z);
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (e < 0 || n >= H) return;
    const uint8_t* Wr = W + (int64_t)e * H * (I / 2) + (int64_t)n * (I / 2);
    const uint8_t* Sr = S + (int64_t)e * H * (I / 32) + (int64_t)n * (I / 32);
    // 复用 gemv_one：x 换成 float 不方便，这里单独实现（把 act 转 bf16 会掉精度）
    const int lane = threadIdx.x & 31;
    const float* ar = smem_a;
    float acc = 0.f;
    for (int w = lane; w < (I / 2) / 4; w += 32) {
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(Wr) + w);
        const float sc = e8m0(__ldg(Sr + (w >> 2)));
        const int k0 = w * 8;
        float p = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) p = fmaf(c_e2m1[(v >> (4 * q)) & 0xF], ar[k0 + q], p);
        acc = fmaf(sc, p, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) atomicAdd(&out[n], __ldg(wts + blockIdx.z) * acc);
}

static constexpr int WARPS = 8;  // 每 block 8 个输出列

extern "C" int qfnmx_moe_gu_run(uintptr_t stream_, uintptr_t x, uintptr_t w, uintptr_t s,
                                uintptr_t ids, uintptr_t gu, int K, int N, int nslots) {
    dim3 grid((N + WARPS - 1) / WARPS, nslots);
    moe_gu_kernel<<<grid, 32 * WARPS, K * 2, (musaStream_t)stream_>>>(
        (const __mt_bfloat16*)x, (const uint8_t*)w, (const uint8_t*)s, (const int*)ids, (float*)gu,
        K, N);
    return (int)musaGetLastError();
}

extern "C" int qfnmx_moe_swiglu_run(uintptr_t stream_, uintptr_t gu, uintptr_t act, int I,
                                    int nslots) {
    dim3 grid((I + 127) / 128, nslots);
    moe_swiglu_kernel<<<grid, 128, 0, (musaStream_t)stream_>>>((const float*)gu, (float*)act, I);
    return (int)musaGetLastError();
}

extern "C" int qfnmx_moe_dn_run(uintptr_t stream_, uintptr_t act, uintptr_t w, uintptr_t s,
                                uintptr_t ids, uintptr_t wts, uintptr_t out, int I, int H,
                                int nslots) {
    dim3 grid((H + WARPS - 1) / WARPS, 1, nslots);
    moe_dn_kernel<<<grid, 32 * WARPS, I * 4, (musaStream_t)stream_>>>(
        (const float*)act, (const uint8_t*)w, (const uint8_t*)s, (const int*)ids, (const float*)wts,
        (float*)out, I, H);
    return (int)musaGetLastError();
}
