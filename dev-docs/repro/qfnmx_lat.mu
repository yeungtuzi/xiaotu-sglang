// 显存访问延迟：指针追逐（每步一次**依赖** load），可分 L1/L2/HBM 三档
#include <musa_runtime.h>
#include <cstdint>

extern "C" __global__ void chase_kernel(const int* __restrict__ next, int* __restrict__ out,
                                        int iters, int nthreads) {
    const int t = threadIdx.x + blockIdx.x * blockDim.x;
    int idx = t * 7 % 1024;
    for (int i = 0; i < iters; ++i) idx = __ldg(next + idx);
    out[t] = idx;
}

extern "C" int chase_run(uintptr_t s_, uintptr_t next, uintptr_t out, int iters, int nthr) {
    chase_kernel<<<1, nthr, 0, (musaStream_t)s_>>>((const int*)next, (int*)out, iters, nthr);
    return (int)musaGetLastError();
}

extern "C" __global__ void noop_kernel(int* out) { if (out) *out = 1; }

extern "C" int noop_run(uintptr_t s_, uintptr_t out, int nthr) {
    noop_kernel<<<1, nthr, 0, (musaStream_t)s_>>>((int*)out);
    return (int)musaGetLastError();
}

extern "C" int noop_run_many(uintptr_t s_, uintptr_t out, int nthr, int n) {
    for (int i = 0; i < n; ++i) noop_kernel<<<1, nthr, 0, (musaStream_t)s_>>>((int*)out);
    return (int)musaGetLastError();
}

extern "C" int memcpy_run(uintptr_t s_, uintptr_t dst, uintptr_t src, int bytes) {
    musaMemcpyAsync((void*)dst, (const void*)src, bytes, musaMemcpyDeviceToDevice,
                    (musaStream_t)s_);
    return (int)musaGetLastError();
}
