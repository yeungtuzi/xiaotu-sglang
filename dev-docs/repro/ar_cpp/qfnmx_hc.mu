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
