// HC（hyper-connection）mix 的自制 MUSA kernel：把 4 行低秩投影从厂商 `_gemv` 手里接管。
//
// 动机（本会话实测）：decode 里 `_gemv` 占 18.8%（576 次 × 129 µs），每层 2 次，
// 正是 attn/mlp 两个 HC mix：down [320,10240] + up [10240,320]，每 mix 只读 13.1 MB，
// 129 µs 对应有效带宽 ~100 GB/s（峰值 1300）⇒ 典型的"行数太少、厂商 GEMM 退化"。
//
// 设计（rows=4 的 decode；prefill 大 M 不走这里）：
//   stage1 (down)：每个 block 负责 JB=8 个 lowrank 输出，thread 沿 K 维分段累加；
//                   4 行 × 8 输出 = 32 个寄存器累加器，最后 block 内归约。
//   stage2 (up)  ：每个 block 负责 NB 个输出列，thread 一个列，沿 lowrank 累加。
#include <musa_runtime.h>
#include <cstdint>
#include <musa_bf16.h>

#define ROWS 4
#define JB 8
#define TB 128

__device__ __forceinline__ float b2f(const __mt_bfloat16 v) { return __bfloat162float(v); }

// y[ROWS][L] = x[ROWS][K] @ down[L][K]^T
extern "C" __global__ void hc_down_kernel(const __mt_bfloat16* __restrict__ x,
                                          const __mt_bfloat16* __restrict__ down,
                                          float* __restrict__ y,
                                          int K, int L)
{
    const int j0 = blockIdx.x * JB;
    const int t = threadIdx.x;
    float acc[JB][ROWS];
#pragma unroll
    for (int j = 0; j < JB; ++j)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[j][r] = 0.f;

    for (int k = t; k < K; k += TB) {
        float xv[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) xv[r] = b2f(x[r * K + k]);
#pragma unroll
        for (int j = 0; j < JB; ++j) {
            const float w = b2f(down[(j0 + j) * K + k]);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) acc[j][r] = fmaf(w, xv[r], acc[j][r]);
        }
    }
    __shared__ float sm[JB * ROWS * TB];
#pragma unroll
    for (int j = 0; j < JB; ++j)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) sm[(j * ROWS + r) * TB + t] = acc[j][r];
    __syncthreads();
    // 每个 (j,r) 对一个线程做归约（原来 thread0 串行，慢）
    const int pair = t;
    if (pair < JB * ROWS) {
        const int j = pair / ROWS, r = pair % ROWS;
        if (j0 + j < L) {
            float s = 0.f;
            for (int i = 0; i < TB; ++i) s += sm[(j * ROWS + r) * TB + i];
            y[r * L + j0 + j] = s;
        }
    }
}

// out[ROWS][N] = y[ROWS][L] @ up[N][L]^T
// upT 是 [L, N]（加载时把 [N, L] 转置一次），这样同一 l 下相邻 n 连续，访存 coalesced
extern "C" __global__ void hc_up_kernel(const float* __restrict__ y,
                                        const __mt_bfloat16* __restrict__ upT,
                                        __mt_bfloat16* __restrict__ out,
                                        int L, int N)
{
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;
    for (int l = 0; l < L; ++l) {
        const float w = b2f(upT[l * N + n]);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[r] = fmaf(w, y[r * L + l], acc[r]);
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) out[r * N + n] = __float2bfloat16(acc[r]);
}

// mode: 0=两段都跑, 1=只 down, 2=只 up（用于分段计时）
extern "C" int qfnmx_hc_mix_run(uintptr_t stream_, uintptr_t x, uintptr_t w_down, uintptr_t w_up,
                                uintptr_t y, uintptr_t out, int K, int L, int N, int mode)
{
    musaStream_t s = (musaStream_t)stream_;
    if (mode != 2) {
        int grid1 = (L + JB - 1) / JB;
        hc_down_kernel<<<grid1, TB, 0, s>>>((const __mt_bfloat16*)x, (const __mt_bfloat16*)w_down,
                                            (float*)y, K, L);
    }
    if (mode != 1) {
        int grid2 = (N + TB - 1) / TB;
        hc_up_kernel<<<grid2, TB, 0, s>>>((const float*)y, (const __mt_bfloat16*)w_up,
                                          (__mt_bfloat16*)out, L, N);
    }
    return (int)musaGetLastError();
}

// ===== HC combine 的门控投影：[1, K] @ [K, 4]（厂商 GEMV 在 N=4 上实测 67 µs/次，只读 80 KB!）=====
#define INJ_TB 1024
extern "C" __global__ void hc_inject_kernel(const __mt_bfloat16* __restrict__ x,
                                            const __mt_bfloat16* __restrict__ w,  // [4, K]
                                            float* __restrict__ out,            // [4]
                                            float* __restrict__ gate,           // [4] 2*sigmoid(out)
                                            int K, int inv_hc)
{
    const int t = threadIdx.x;
    // 每个线程处理**连续**的一段 K（原来按 stride 跳，40 次串行 2 字节读，纯延迟受限）
    const int per = K / INJ_TB;
    const int k0 = t * per;
    float acc[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = 0.f;

    int i = 0;
    for (; i + 8 <= per; i += 8) {
        float xv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) xv[u] = b2f(x[k0 + i + u]);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const __mt_bfloat16* wr = w + r * K + k0 + i;
#pragma unroll
            for (int u = 0; u < 8; ++u) acc[r] = fmaf(b2f(wr[u]), xv[u], acc[r]);
        }
    }
    for (; i < per; ++i) {
        const float xv = b2f(x[k0 + i]);
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] = fmaf(b2f(w[r * K + k0 + i]), xv, acc[r]);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[r] += __shfl_down_sync(0xffffffffu, acc[r], off);
    }
    __shared__ float sm[4 * (INJ_TB / 32)];
    const int warp = t >> 5, lane = t & 31;
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sm[r * (INJ_TB / 32) + warp] = acc[r];
    }
    __syncthreads();
    if (t < 4) {
        float s = 0.f;
        for (int j = 0; j < INJ_TB / 32; ++j) s += sm[t * (INJ_TB / 32) + j];
        const float v = s / (float)inv_hc;
        out[t] = v;
        if (gate) gate[t] = 2.f / (1.f + expf(-v));
    }
}

extern "C" int qfnmx_hc_inject_run(uintptr_t stream_, uintptr_t x, uintptr_t w, uintptr_t out,
                                   int K, int hc)
{
    musaStream_t s = (musaStream_t)stream_;
    hc_inject_kernel<<<1, INJ_TB, 0, s>>>((const __mt_bfloat16*)x, (const __mt_bfloat16*)w,
                                          (float*)out, nullptr, K, hc);
    return (int)musaGetLastError();
}

// 带 gate 输出（2*sigmoid(logit/hc)）的版本：省掉 Python 侧 sigmoid + mul 两个 kernel
extern "C" int qfnmx_hc_inject_gate_run(uintptr_t stream_, uintptr_t x, uintptr_t w,
                                        uintptr_t out, uintptr_t gate, int K, int hc)
{
    musaStream_t s = (musaStream_t)stream_;
    hc_inject_kernel<<<1, INJ_TB, 0, s>>>((const __mt_bfloat16*)x, (const __mt_bfloat16*)w,
                                          (float*)out, (float*)gate, K, hc);
    return (int)musaGetLastError();
}

// ===== HC mix 的 down 投影：[rows, K] @ [K, L]，rows<=4（decode 时 rows=1）=====
// 与 inject 同样的手法：每线程处理**连续** K 段 + warp 归约（原来 stride 版 40 次串行 2B 读，延迟受限）
#define DN_JB 8
#define DN_TB 256
extern "C" __global__ void hc_down_kernel2(const __mt_bfloat16* __restrict__ x,
                                           const __mt_bfloat16* __restrict__ w,   // [L, K]
                                           float* __restrict__ out,              // [rows, L]
                                           int rows, int K, int L)
{
    const int t = threadIdx.x;
    const int j0 = blockIdx.x * DN_JB;
    const int per = K / DN_TB;
    const int k0 = t * per;
    float acc[DN_JB][4];
#pragma unroll
    for (int j = 0; j < DN_JB; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[j][r] = 0.f;

    int i = 0;
    for (; i + 8 <= per; i += 8) {
        float xv[4][8];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < rows) {
#pragma unroll
                for (int u = 0; u < 8; ++u) xv[r][u] = b2f(x[r * K + k0 + i + u]);
            }
        }
#pragma unroll
        for (int j = 0; j < DN_JB; ++j) {
            const __mt_bfloat16* wr = w + (j0 + j) * K + k0 + i;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float wv = b2f(wr[u]);
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    if (r < rows) acc[j][r] = fmaf(wv, xv[r][u], acc[j][r]);
            }
        }
    }
    for (; i < per; ++i) {
#pragma unroll
        for (int j = 0; j < DN_JB; ++j) {
            const float wv = b2f(w[(j0 + j) * K + k0 + i]);
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (r < rows) acc[j][r] = fmaf(wv, b2f(x[r * K + k0 + i]), acc[j][r]);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int j = 0; j < DN_JB; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[j][r] += __shfl_down_sync(0xffffffffu, acc[j][r], off);
    }
    __shared__ float sm[DN_JB * 4 * (DN_TB / 32)];
    const int warp = t >> 5, lane = t & 31;
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < DN_JB; ++j)
#pragma unroll
            for (int r = 0; r < 4; ++r) sm[(j * 4 + r) * (DN_TB / 32) + warp] = acc[j][r];
    }
    __syncthreads();
    if (t < DN_JB * 4) {
        const int j = t / 4, r = t % 4;
        if (r < rows && j0 + j < L) {
            float sum = 0.f;
            for (int q = 0; q < DN_TB / 32; ++q) sum += sm[(j * 4 + r) * (DN_TB / 32) + q];
            out[r * L + j0 + j] = sum;
        }
    }
}

extern "C" int qfnmx_hc_down_run(uintptr_t stream_, uintptr_t x, uintptr_t w, uintptr_t out,
                                 int rows, int K, int L)
{
    musaStream_t s = (musaStream_t)stream_;
    int grid = (L + DN_JB - 1) / DN_JB;
    hc_down_kernel2<<<grid, DN_TB, 0, s>>>((const __mt_bfloat16*)x, (const __mt_bfloat16*)w,
                                           (float*)out, rows, K, L);
    return (int)musaGetLastError();
}

// ===== HC mix 的 down 投影，**rows=1 特化**（decode）：只要 8 个累加器，避免寄存器 spill =====
extern "C" __global__ void hc_down_r1_kernel(const __mt_bfloat16* __restrict__ x,   // [K]
                                             const __mt_bfloat16* __restrict__ w,   // [L, K]
                                             float* __restrict__ out,               // [L]
                                             int K, int L)
{
    const int t = threadIdx.x;
    const int j0 = blockIdx.x * DN_JB;
    const int per = K / DN_TB;
    const int k0 = t * per;
    float acc[DN_JB];
#pragma unroll
    for (int j = 0; j < DN_JB; ++j) acc[j] = 0.f;

    int i = 0;
    for (; i + 8 <= per; i += 8) {
        float xv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) xv[u] = b2f(x[k0 + i + u]);
#pragma unroll
        for (int j = 0; j < DN_JB; ++j) {
            const __mt_bfloat16* wr = w + (j0 + j) * K + k0 + i;
#pragma unroll
            for (int u = 0; u < 8; ++u) acc[j] = fmaf(b2f(wr[u]), xv[u], acc[j]);
        }
    }
    for (; i < per; ++i) {
        const float xv = b2f(x[k0 + i]);
#pragma unroll
        for (int j = 0; j < DN_JB; ++j) acc[j] = fmaf(b2f(w[(j0 + j) * K + k0 + i]), xv, acc[j]);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int j = 0; j < DN_JB; ++j) acc[j] += __shfl_down_sync(0xffffffffu, acc[j], off);
    }
    __shared__ float sm[DN_JB * (DN_TB / 32)];
    const int warp = t >> 5, lane = t & 31;
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < DN_JB; ++j) sm[j * (DN_TB / 32) + warp] = acc[j];
    }
    __syncthreads();
    if (t < DN_JB && j0 + t < L) {
        float sum = 0.f;
        for (int q = 0; q < DN_TB / 32; ++q) sum += sm[t * (DN_TB / 32) + q];
        out[j0 + t] = sum;
    }
}

extern "C" int qfnmx_hc_down_r1_run(uintptr_t stream_, uintptr_t x, uintptr_t w, uintptr_t out,
                                    int K, int L)
{
    musaStream_t s = (musaStream_t)stream_;
    int grid = (L + DN_JB - 1) / DN_JB;
    hc_down_r1_kernel<<<grid, DN_TB, 0, s>>>((const __mt_bfloat16*)x, (const __mt_bfloat16*)w,
                                             (float*)out, K, L);
    return (int)musaGetLastError();
}
extern "C" __global__ void hc_down_r1b_kernel(const __mt_bfloat16* __restrict__ x,   // [K]
                                             const __mt_bfloat16* __restrict__ w,   // [L, K]
                                             __mt_bfloat16* __restrict__ out,      // [L] bf16（避免下游再转一次）
                                             int K, int L)
{
    const int t = threadIdx.x;
    const int j0 = blockIdx.x * DN_JB;
    const int per = K / DN_TB;
    const int k0 = t * per;
    float acc[DN_JB];
#pragma unroll
    for (int j = 0; j < DN_JB; ++j) acc[j] = 0.f;

    int i = 0;
    for (; i + 8 <= per; i += 8) {
        float xv[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) xv[u] = b2f(x[k0 + i + u]);
#pragma unroll
        for (int j = 0; j < DN_JB; ++j) {
            const __mt_bfloat16* wr = w + (j0 + j) * K + k0 + i;
#pragma unroll
            for (int u = 0; u < 8; ++u) acc[j] = fmaf(b2f(wr[u]), xv[u], acc[j]);
        }
    }
    for (; i < per; ++i) {
        const float xv = b2f(x[k0 + i]);
#pragma unroll
        for (int j = 0; j < DN_JB; ++j) acc[j] = fmaf(b2f(w[(j0 + j) * K + k0 + i]), xv, acc[j]);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int j = 0; j < DN_JB; ++j) acc[j] += __shfl_down_sync(0xffffffffu, acc[j], off);
    }
    __shared__ float sm[DN_JB * (DN_TB / 32)];
    const int warp = t >> 5, lane = t & 31;
    if (lane == 0) {
#pragma unroll
        for (int j = 0; j < DN_JB; ++j) sm[j * (DN_TB / 32) + warp] = acc[j];
    }
    __syncthreads();
    if (t < DN_JB && j0 + t < L) {
        float sum = 0.f;
        for (int q = 0; q < DN_TB / 32; ++q) sum += sm[t * (DN_TB / 32) + q];
        out[j0 + t] = __float2bfloat16(sum);
    }
}

extern "C" int qfnmx_hc_down_r1b_run(uintptr_t stream_, uintptr_t x, uintptr_t w, uintptr_t out,
                                     int K, int L)
{
    musaStream_t s = (musaStream_t)stream_;
    int grid = (L + DN_JB - 1) / DN_JB;
    hc_down_r1b_kernel<<<grid, DN_TB, 0, s>>>((const __mt_bfloat16*)x, (const __mt_bfloat16*)w,
                                              (__mt_bfloat16*)out, K, L);
    return (int)musaGetLastError();
}

