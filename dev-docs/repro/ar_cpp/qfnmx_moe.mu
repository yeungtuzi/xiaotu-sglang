// qfnmx_moe.mu — MXFP4 小 M 专家 GEMV（decode 与 MTP verify 共用，M ≤ 8）
//
// 布局（同 src/.../quantization/mxfp4.py:571，per-rank / TP 切分后）：
//   W13 [E, 2I, K/2] u8  低 nibble = 偶 k、高 nibble = 奇 k（E2M1）
//   S13 [E, 2I, K/32] u8 e8m0：scale = 2^(b-127)
//   W2  [E, H, I/2]  u8 / S2 [E, H, I/32] u8
//
// slot = (token, expert) 对，共 M*topk 个；tok[s] 指出该 slot 属于哪个 token。
//   act[slot, I] = SwiGLU(x[tok[slot]] @ W13[e].gate, x[tok[slot]] @ W13[e].up)
//   out[t, n]    = Σ_{slot: tok=t} wts[slot] * (act[slot] · W2[e, n])
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <cstdint>

#define QB2F(x) __bfloat162float(x)

__constant__ float c_e2m1[16] = {
    0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __forceinline__ float e8m0(unsigned b) { return exp2f((float)((int)b - 127)); }

// 一个 warp 算一个 (slot, n) 的内积：32 lane 沿 K 连续读 uint32
__device__ __forceinline__ float gemv_bf16(const uint8_t* __restrict__ Wr,
                                           const uint8_t* __restrict__ Sr,
                                           const __mt_bfloat16* __restrict__ sx, int npk) {
    const int lane = threadIdx.x & 31;
    float acc = 0.f;
    for (int w = lane; w < npk / 4; w += 32) {
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(Wr) + w);
        const float sc = e8m0(__ldg(Sr + (w >> 2)));
        const int k0 = w * 8;
        float p = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) p = fmaf(c_e2m1[(v >> (4 * q)) & 0xF], QB2F(sx[k0 + q]), p);
        acc = fmaf(sc, p, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

// ---------------- gate_up + SwiGLU：act[ns, I] ----------------
extern "C" __global__ void moe_gu_kernel(const __mt_bfloat16* __restrict__ x,   // [M, K]
                                         const uint8_t* __restrict__ W,         // [E, N, K/2]
                                         const uint8_t* __restrict__ S,         // [E, N, K/32]
                                         const int* __restrict__ ids,           // [ns]
                                         const int* __restrict__ tok,           // [ns]
                                         float* __restrict__ act,               // [ns, I]
                                         int K, int N) {
    extern __shared__ __mt_bfloat16 smem_x[];  // 该 slot 所属 token 的 x（K 个 bf16）
    const int slot = blockIdx.y;
    const int t = __ldg(tok + slot);
    const __mt_bfloat16* xr = x + (int64_t)t * K;
    for (int i = threadIdx.x; i < K; i += blockDim.x) smem_x[i] = xr[i];
    __syncthreads();
    const int I = N >> 1;
    const int e = __ldg(ids + slot);
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * (blockDim.x >> 5) + warp;  // 0..I-1
    if (e < 0 || n >= I) return;
    const int64_t rowW = (int64_t)e * N * (K / 2);
    const int64_t rowS = (int64_t)e * N * (K / 32);
    const float g = gemv_bf16(W + rowW + (int64_t)n * (K / 2),
                              S + rowS + (int64_t)n * (K / 32), smem_x, K / 2);
    const float u = gemv_bf16(W + rowW + (int64_t)(n + I) * (K / 2),
                              S + rowS + (int64_t)(n + I) * (K / 32), smem_x, K / 2);
    if ((threadIdx.x & 31) == 0) act[(int64_t)slot * I + n] = (g / (1.f + expf(-g))) * u;
}

// ---------------- down：out[M, H]，warp 内循环该 token 的所有 slot ----------------
extern "C" __global__ void moe_dn_kernel(const float* __restrict__ act, const uint8_t* __restrict__ W,
                                         const uint8_t* __restrict__ S, const int* __restrict__ ids,
                                         const float* __restrict__ wts, float* __restrict__ out,
                                         int I, int H, int topk, int M) {
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= H) return;
    const int lane = threadIdx.x & 31;
    for (int t = 0; t < M; ++t) {
        float total = 0.f;
        for (int j = 0; j < topk; ++j) {
            const int slot = t * topk + j;
            const int e = __ldg(ids + slot);
            if (e < 0) continue;
            const uint8_t* Wr = W + (int64_t)e * H * (I / 2) + (int64_t)n * (I / 2);
            const uint8_t* Sr = S + (int64_t)e * H * (I / 32) + (int64_t)n * (I / 32);
            const float* ar = act + (int64_t)slot * I;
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
            total += __ldg(wts + slot) * acc;
        }
        if (lane == 0) out[(int64_t)t * H + n] = total;
    }
}

static constexpr int WARPS = 8;

extern "C" int qfnmx_moe_gu_run(uintptr_t stream_, uintptr_t x, uintptr_t w, uintptr_t s,
                                uintptr_t ids, uintptr_t tok, uintptr_t act, int K, int N,
                                int nslots) {
    dim3 grid((N / 2 + WARPS - 1) / WARPS, nslots);
    moe_gu_kernel<<<grid, 32 * WARPS, K * 2, (musaStream_t)stream_>>>(
        (const __mt_bfloat16*)x, (const uint8_t*)w, (const uint8_t*)s, (const int*)ids,
        (const int*)tok, (float*)act, K, N);
    return (int)musaGetLastError();
}


// ===== dn v3：把 topk 维并行到 grid（每 warp 只算 1 个 slot）=====
// 现在 dn 每个 warp 串行处理 10 个 slot ⇒ 独立访存只有 10×1 组在飞，
// 实测 320 GB/s 贴着随机下限。改成 grid=(H/8, topk) 后 warp 数 ×10，MLP 大幅提升。
extern "C" __global__ void moe_dn_slot_kernel(const float* __restrict__ act,
                                              const uint8_t* __restrict__ W,
                                              const uint8_t* __restrict__ S,
                                              const int* __restrict__ ids,
                                              const float* __restrict__ wts,
                                              float* __restrict__ tmp, int I, int H, int topk) {
    const int warp = threadIdx.x >> 5;
    const int n = blockIdx.x * (blockDim.x >> 5) + warp;
    if (n >= H) return;
    const int j = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int slot = j;
    const int e = __ldg(ids + slot);
    float acc = 0.f;
    if (e >= 0) {
        const uint8_t* Wr = W + (int64_t)e * H * (I / 2) + (int64_t)n * (I / 2);
        const uint8_t* Sr = S + (int64_t)e * H * (I / 32) + (int64_t)n * (I / 32);
        const float* ar = act + (int64_t)slot * I;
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
        if (lane == 0) tmp[(int64_t)j * H + n] = __ldg(wts + slot) * acc;
    } else if (lane == 0) {
        tmp[(int64_t)j * H + n] = 0.f;
    }
}

// 把 topk 份 partial 加起来（H 个输出，每 block 8 行）
extern "C" __global__ void moe_dn_reduce_kernel(const float* __restrict__ tmp,
                                                float* __restrict__ out, int H, int topk) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H) return;
    float s = 0.f;
    for (int j = 0; j < topk; ++j) s += tmp[(int64_t)j * H + idx];
    out[idx] = s;
}

extern "C" int qfnmx_moe_dn_v3_run(uintptr_t stream_, uintptr_t act, uintptr_t w, uintptr_t s,
                                   uintptr_t ids, uintptr_t wts, uintptr_t tmp, uintptr_t out,
                                   int I, int H, int topk) {
    musaStream_t st = (musaStream_t)stream_;
    dim3 grid((H + WARPS - 1) / WARPS, topk, 1);
    moe_dn_slot_kernel<<<grid, 32 * WARPS, 0, st>>>(
        (const float*)act, (const uint8_t*)w, (const uint8_t*)s, (const int*)ids,
        (const float*)wts, (float*)tmp, I, H, topk);
    moe_dn_reduce_kernel<<<(H + 255) / 256, 256, 0, st>>>((const float*)tmp, (float*)out, H, topk);
    return (int)musaGetLastError();
}

extern "C" int qfnmx_moe_dn_run(uintptr_t stream_, uintptr_t act, uintptr_t w, uintptr_t s,
                                uintptr_t ids, uintptr_t wts, uintptr_t out, int I, int H,
                                int topk, int M) {
    dim3 grid((H + WARPS - 1) / WARPS, 1, 1);
    moe_dn_kernel<<<grid, 32 * WARPS, 0, (musaStream_t)stream_>>>(
        (const float*)act, (const uint8_t*)w, (const uint8_t*)s, (const int*)ids, (const float*)wts,
        (float*)out, I, H, topk, M);
    return (int)musaGetLastError();
}
