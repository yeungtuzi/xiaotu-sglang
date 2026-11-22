// qfnmx_gdn_conv.mu — GDN short-conv 解码融合（去掉 index_select + cat + conv1d + silu 四次往返）
//
// 线上实测形状（qwen4_exp._short_conv）：
//   x           [T, C]        bf16      (T=1 于 decode)
//   conv_state  [S, C, L]     bf16      L=9（state_len）
//   w           [C, 1, K]     bf16      K=4，dilation=3
//   idx         [T]           int64     （每个 token 的 state 槽位）
//
// 语义（与 F.conv1d(padding=9, dilation=3) 的第 0 号输出一致）：
//   out[t,c] = silu( w0*s[0] + w1*s[3] + w2*s[6] + w3*x[t,c] )
//   s[0..L-2] <- s[1..L-1];  s[L-1] <- x[t,c]
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <cstdint>

#define BF2F(x) __bfloat162float(x)
#define F2BF(x) __float2bfloat16(x)

extern "C" __global__ void gdn_conv_kernel(const __mt_bfloat16* __restrict__ x,
                                           const __mt_bfloat16* __restrict__ w,
                                           __mt_bfloat16* __restrict__ st,   // [S, C, L]
                                           const int64_t* __restrict__ idx,
                                           __mt_bfloat16* __restrict__ out,  // [T, C]
                                           int T, int C, int L, int KD, int dil) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int64_t slot = idx[t];
    __mt_bfloat16* s = st + slot * (int64_t)C * L + (int64_t)c * L;
    const __mt_bfloat16* wr = w + (int64_t)c * KD;
    float acc = 0.f;
#pragma unroll 4
    for (int k = 0; k < KD - 1; ++k) acc += BF2F(s[k * dil]) * BF2F(wr[k]);
    const float xv = BF2F(x[(int64_t)t * C + c]);
    acc += xv * BF2F(wr[KD - 1]);
    out[(int64_t)t * C + c] = F2BF(acc / (1.f + expf(-acc)));
    // 原地左移一位并追加 x
    for (int j = 0; j < L - 1; ++j) s[j] = s[j + 1];
    s[L - 1] = F2BF(xv);
}

extern "C" int qfnmx_gdn_conv_run(uintptr_t stream_, uintptr_t x, uintptr_t w, uintptr_t st,
                                  uintptr_t idx, uintptr_t out, int T, int C, int L, int KD,
                                  int dil) {
    dim3 grid((C + 255) / 256, T);
    gdn_conv_kernel<<<grid, 256, 0, (musaStream_t)stream_>>>(
        (const __mt_bfloat16*)x, (const __mt_bfloat16*)w, (__mt_bfloat16*)st,
        (const int64_t*)idx, (__mt_bfloat16*)out, T, C, L, KD, dil);
    return (int)musaGetLastError();
}
