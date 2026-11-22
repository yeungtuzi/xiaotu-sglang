// qfnmx_gdn_conv.mu — GDN short-conv 解码融合：index_select + cat + conv1d + silu + 状态更新
// 全部合成一次 kernel（卷积核 4、状态 3 列 ⇒ 每个 (slot,c) 只出一个输出）
//
//   out[t,c] = silu( Σ_{j<3} conv_state[slot,c,j] * w[c,j] + x[t,c] * w[c,3] )
//   conv_state[slot,c,:] <- [s1, s2, x[t,c]]        （原地移位）
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <cstdint>

#define BF2F(x) __bfloat162float(x)
#define F2BF(x) __float2bfloat16(x)

// conv_state [S, C, 3] bf16；x [T, C] bf16；w [C, 4] bf16（conv1d groups=C 展开）
// idx [T] int32（每个 token 对应的 state 槽位）
extern "C" __global__ void gdn_conv_kernel(const __mt_bfloat16* __restrict__ x,
                                           const __mt_bfloat16* __restrict__ w,
                                           __mt_bfloat16* __restrict__ st,   // [S, C, 3]
                                           const int* __restrict__ idx,
                                           __mt_bfloat16* __restrict__ out,  // [T, C]
                                           int T, int C) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int slot = __ldg(idx + t);
    __mt_bfloat16* s = st + (int64_t)slot * C * 3 + (int64_t)c * 3;
    const float s0 = BF2F(s[0]), s1 = BF2F(s[1]), s2 = BF2F(s[2]);
    const float xv = BF2F(x[(int64_t)t * C + c]);
    const float* wrow = (const float*)0;  // 占位，避免未用告警
    (void)wrow;
    const __mt_bfloat16* wr = w + (int64_t)c * 4;
    const float acc = s0 * BF2F(wr[0]) + s1 * BF2F(wr[1]) + s2 * BF2F(wr[2]) + xv * BF2F(wr[3]);
    out[(int64_t)t * C + c] = F2BF(acc / (1.f + expf(-acc)));
    // 状态原地移位
    s[0] = F2BF(s1);
    s[1] = F2BF(s2);
    s[2] = F2BF(xv);
}

extern "C" int qfnmx_gdn_conv_run(uintptr_t stream_, uintptr_t x, uintptr_t w, uintptr_t st,
                                  uintptr_t idx, uintptr_t out, int T, int C) {
    dim3 grid((C + 255) / 256, T);
    gdn_conv_kernel<<<grid, 256, 0, (musaStream_t)stream_>>>(
        (const __mt_bfloat16*)x, (const __mt_bfloat16*)w, (__mt_bfloat16*)st, (const int*)idx,
        (__mt_bfloat16*)out, T, C);
    return (int)musaGetLastError();
}
