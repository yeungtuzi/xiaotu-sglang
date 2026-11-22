// 空 kernel / 轻量 kernel 的启动成本标定：MUSA 图内每个 node 的固定开销
#include <musa_runtime.h>
#include <cstdint>

extern "C" __global__ void empty_kernel() {}

extern "C" __global__ void tiny_kernel(float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = out[i] * 1.000001f;
}

extern "C" int qfnmx_empty_run(uintptr_t stream_, int n) {
    for (int i = 0; i < n; ++i) empty_kernel<<<1, 32, 0, (musaStream_t)stream_>>>();
    return (int)musaGetLastError();
}

extern "C" int qfnmx_tiny_run(uintptr_t stream_, uintptr_t out, int n, int blocks) {
    tiny_kernel<<<blocks, 128, 0, (musaStream_t)stream_>>>((float*)out, blocks * 128);
    return (int)musaGetLastError();
}
