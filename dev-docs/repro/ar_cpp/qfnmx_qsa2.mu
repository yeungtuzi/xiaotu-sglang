// qfnmx_qsa2.mu — QSA 稀疏 decode：flash-decoding 风格 split-K（两 kernel）
//
//   q       [QH, D]     bf16
//   k_cache [S, KV, D]  bf16（slot stride = KV*D）
//   v_cache [S, KV, D]  bf16
//   slots   [TOPK]      int32（-1 无效）
// 输出 out [QH, D] bf16
//
// kernel1: grid=(QH, SPLITS)，每 block 处理一段 key，写 partial (m, l, acc[D])
// kernel2: grid=(QH)，把 SPLITS 段按 online-softmax 归约
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <cstdint>

#define BF2F(x) __bfloat162float(x)
#define F2BF(x) __float2bfloat16(x)

extern "C" __global__ void qsa_split_kernel(const __mt_bfloat16* __restrict__ q,
                                            const __mt_bfloat16* __restrict__ k_cache,
                                            const __mt_bfloat16* __restrict__ v_cache,
                                            const int* __restrict__ slots, float* __restrict__ p_acc,
                                            float* __restrict__ p_m, float* __restrict__ p_l,
                                            int QH, int KV, int D, int TOPK, int slot_stride,
                                            float scale, int SPLITS) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int t = threadIdx.x;
    const int kv = h / (QH / KV);
    const int per = (TOPK + SPLITS - 1) / SPLITS;
    const int k0 = sp * per, k1 = min(TOPK, k0 + per);

    __shared__ float s_q[256];
    __shared__ float s_p[256];
    __shared__ float s_red[64];
    s_q[t] = BF2F(q[h * D + t]);
    __syncthreads();

    // 本段内每个 (key) 的分数：线程 t 负责 key = k0 + t, k0+t+D, ...
    float m = -INFINITY;
    for (int k = k0 + t; k < k1; k += D) {
        const int s = __ldg(slots + k);
        float acc = 0.f;
        if (s >= 0) {
            const __mt_bfloat16* kr = k_cache + (int64_t)s * slot_stride + kv * D;
#pragma unroll 8
            for (int d = 0; d < D; ++d) acc = fmaf(s_q[d], BF2F(kr[d]), acc);
            acc *= scale;
        } else {
            acc = -INFINITY;
        }
        s_p[k - k0] = acc;
        m = fmaxf(m, acc);
    }
    __syncthreads();
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, off));
    if ((t & 31) == 0) s_red[t >> 5] = m;
    __syncthreads();
    if (t < 32) {
        float v = (t < (D / 32)) ? s_red[t] : -INFINITY;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        if (t == 0) s_red[63] = v;
    }
    __syncthreads();
    const float mmax = s_red[63];

    float lsum = 0.f;
    for (int k = k0 + t; k < k1; k += D) {
        const float sc = s_p[k - k0];
        const float e = (sc == -INFINITY) ? 0.f : expf(sc - mmax);
        s_p[k - k0] = e;
        lsum += e;
    }
    __syncthreads();
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, off);
    if ((t & 31) == 0) s_red[t >> 5] = lsum;
    __syncthreads();
    if (t < 32) {
        float v = (t < (D / 32)) ? s_red[t] : 0.f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (t == 0) s_red[63] = v;
    }
    __syncthreads();
    const float ltot = s_red[63];

    float acc = 0.f;
    for (int k = k0; k < k1; ++k) {
        const float pk = s_p[k - k0];
        if (pk == 0.f) continue;
        const int s = __ldg(slots + k);
        if (s >= 0) acc = fmaf(pk, BF2F(v_cache[(int64_t)s * slot_stride + kv * D + t]), acc);
    }
    const int64_t idx = ((int64_t)h * SPLITS + sp) * D + t;
    p_acc[idx] = acc;
    if (t == 0) { p_m[h * SPLITS + sp] = mmax; p_l[h * SPLITS + sp] = ltot; }
}

extern "C" __global__ void qsa_combine_kernel(const float* __restrict__ p_acc,
                                              const float* __restrict__ p_m,
                                              const float* __restrict__ p_l,
                                              __mt_bfloat16* __restrict__ out, int QH, int D,
                                              int SPLITS) {
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float s_w[64];
    __shared__ float s_M, s_tot;
    if (t == 0) {
        float M = -INFINITY;
        for (int s = 0; s < SPLITS; ++s) M = fmaxf(M, p_m[h * SPLITS + s]);
        s_M = M;
        float tot = 0.f;
        for (int s = 0; s < SPLITS; ++s) {
            const float w = (p_l[h * SPLITS + s] > 0.f) ? expf(p_m[h * SPLITS + s] - M) : 0.f;
            s_w[s] = w;
            tot += w * p_l[h * SPLITS + s];
        }
        s_tot = (tot > 0.f) ? tot : 1.f;
    }
    __syncthreads();
    float acc = 0.f;
    for (int s = 0; s < SPLITS; ++s)
        acc += s_w[s] * p_acc[((int64_t)h * SPLITS + s) * D + t];
    out[h * D + t] = F2BF(acc / s_tot);
}

extern "C" int qfnmx_qsa2_run(uintptr_t stream_, uintptr_t q, uintptr_t kc, uintptr_t vc,
                              uintptr_t slots, uintptr_t out, uintptr_t part, int QH, int KV,
                              int D, int TOPK, int slot_stride, float scale, int SPLITS) {
    musaStream_t st = (musaStream_t)stream_;
    float* p_acc = (float*)part;
    float* p_m = p_acc + (int64_t)QH * SPLITS * D;
    float* p_l = p_m + (int64_t)QH * SPLITS;
    dim3 g1(QH, SPLITS);
    qsa_split_kernel<<<g1, 256, 0, st>>>((const __mt_bfloat16*)q, (const __mt_bfloat16*)kc,
                                         (const __mt_bfloat16*)vc, (const int*)slots, p_acc, p_m,
                                         p_l, QH, KV, D, TOPK, slot_stride, scale, SPLITS);
    qsa_combine_kernel<<<QH, 256, 0, st>>>(p_acc, p_m, p_l, (__mt_bfloat16*)out, QH, D, SPLITS);
    return (int)musaGetLastError();
}
