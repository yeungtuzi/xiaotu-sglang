// qfnmx_qsa.mu — QSA 稀疏注意力 decode 融合 kernel（替代 MUSA 上走的 torch 参考实现）
//
//   q          [QH, D]        bf16
//   k_cache    [S, KV, D]     bf16   （物理 slot 布局，slot stride = KV*D）
//   v_cache    [S, KV, D]     bf16
//   slots      [TOPK]         int32  （物理 slot，-1 表示无效）
//   out        [QH, D]        bf16
//   scale      float
//
// 每个 block 负责一个 q head：QK^T（整段 topk）→ softmax → PV，全部在片上完成。
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <cstdint>

#define BF2F(x) __bfloat162float(x)
#define F2BF(x) __float2bfloat16(x)
#define MAXK 2048

extern "C" __global__ void qsa_sparse_decode_kernel(const __mt_bfloat16* __restrict__ q,
                                                    const __mt_bfloat16* __restrict__ k_cache,
                                                    const __mt_bfloat16* __restrict__ v_cache,
                                                    const int* __restrict__ slots,
                                                    __mt_bfloat16* __restrict__ out,
                                                    int QH, int KV, int D, int TOPK,
                                                    int slot_stride, float scale) {
    const int h = blockIdx.x;              // q head
    const int t = threadIdx.x;             // 0..D-1
    const int kv = h / (QH / KV);
    __shared__ float s_q[256];
    __shared__ float s_p[MAXK];
    __shared__ float s_red[64];

    s_q[t] = BF2F(q[h * D + t]);
    __syncthreads();

    // ---- QK^T：每线程负责 TOPK/D 个 key ----
    for (int k = t; k < TOPK; k += D) {
        const int s = __ldg(slots + k);
        float acc = -INFINITY;
        if (s >= 0) {
            const __mt_bfloat16* kr = k_cache + (int64_t)s * slot_stride + kv * D;
            acc = 0.f;
#pragma unroll 8
            for (int d = 0; d < D; ++d) acc = fmaf(s_q[d], BF2F(kr[d]), acc);
            acc *= scale;
        }
        s_p[k] = acc;
    }
    __syncthreads();

    // ---- 行内 max（先 warp 归约，再跨 warp）----
    float m = -INFINITY;
    for (int k = t; k < TOPK; k += D) m = fmaxf(m, s_p[k]);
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

    // ---- exp + sum ----
    float psum = 0.f;
    for (int k = t; k < TOPK; k += D) {
        const float e = (s_p[k] == -INFINITY) ? 0.f : expf(s_p[k] - mmax);
        s_p[k] = e;
        psum += e;
    }
    __syncthreads();
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) psum += __shfl_down_sync(0xffffffffu, psum, off);
    if ((t & 31) == 0) s_red[t >> 5] = psum;
    __syncthreads();
    if (t < 32) {
        float v = (t < (D / 32)) ? s_red[t] : 0.f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (t == 0) s_red[63] = v;
    }
    __syncthreads();
    const float inv = 1.f / s_red[63];

    // ---- PV：key 分 4 段并行累加（每线程 4 份中的一份），再归约 ----
    __shared__ float s_acc[4][256];
    for (int part = 0; part < 4; ++part) {
        float a = 0.f;
        const int k0 = part * (TOPK / 4), k1 = (part == 3) ? TOPK : (part + 1) * (TOPK / 4);
        for (int k = k0; k < k1; ++k) {
            const float pk = s_p[k];
            if (pk == 0.f) continue;
            const int s = __ldg(slots + k);
            if (s >= 0) a = fmaf(pk, BF2F(v_cache[(int64_t)s * slot_stride + kv * D + t]), a);
        }
        s_acc[part][t] = a;
    }
    __syncthreads();
    out[h * D + t] = F2BF((s_acc[0][t] + s_acc[1][t] + s_acc[2][t] + s_acc[3][t]) * inv);
}

extern "C" int qfnmx_qsa_decode_run(uintptr_t stream_, uintptr_t q, uintptr_t kc, uintptr_t vc,
                                    uintptr_t slots, uintptr_t out, int QH, int KV, int D,
                                    int TOPK, int slot_stride, float scale) {
    qsa_sparse_decode_kernel<<<QH, 256, 0, (musaStream_t)stream_>>>(
        (const __mt_bfloat16*)q, (const __mt_bfloat16*)kc, (const __mt_bfloat16*)vc,
        (const int*)slots, (__mt_bfloat16*)out, QH, KV, D, TOPK, slot_stride, scale);
    return (int)musaGetLastError();
}
