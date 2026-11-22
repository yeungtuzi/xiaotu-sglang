// 跨卡可见性最小实验：rank r 用内核/拷贝引擎写对端，再由对端内核按不同 load 限定符读。
#include <musa_runtime.h>
#include <cstdint>

__device__ __forceinline__ float ldsys_f(const float* p) {
    unsigned v; asm volatile("ld.global.sys.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return __uint_as_float(v);
}
__device__ __forceinline__ int ldsys_i(const int* p) {
    unsigned v; asm volatile("ld.global.sys.b32 %0, [%1];" : "=r"(v) : "l"(p)); return (int)v;
}

extern "C" __global__ void pv_write(const float* __restrict__ src, float* __restrict__ peer_dst,
                                    int* __restrict__ peer_flag, int n, int val)
{
    for (int i = threadIdx.x; i < n; i += blockDim.x) peer_dst[i] = src[i];
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *peer_flag = val;
    }
}

extern "C" __global__ void pv_read(const float* __restrict__ src, const int* __restrict__ flag,
                                   float* __restrict__ out, int* __restrict__ flag_out,
                                   int n, int mode)
{
    if (mode == 0) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = src[i];
        if (threadIdx.x == 0) *flag_out = *flag;
    } else if (mode == 1) {
        volatile const float* p = (volatile const float*)src;
        for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = p[i];
        volatile const int* q = (volatile const int*)flag;
        if (threadIdx.x == 0) *flag_out = *q;
    }
}

extern "C" int pv_write_run(uintptr_t s_, uintptr_t src, uintptr_t dst, uintptr_t flag, int n, int val) {
    pv_write<<<1, 1024, 0, (musaStream_t)s_>>>((const float*)src, (float*)dst, (int*)flag, n, val);
    return (int)musaGetLastError();
}

extern "C" int pv_read_run(uintptr_t s_, uintptr_t src, uintptr_t flag, uintptr_t out,
                           uintptr_t flag_out, int n, int mode) {
    pv_read<<<1, 1024, 0, (musaStream_t)s_>>>((const float*)src, (const int*)flag, (float*)out,
                                              (int*)flag_out, n, mode);
    return (int)musaGetLastError();
}

// 用拷贝引擎写对端（数据 + flag 各一次）
extern "C" int pv_memcpy_run(uintptr_t s_, uintptr_t src, uintptr_t dst, uintptr_t flag_src,
                             uintptr_t flag_dst, int bytes, int flag_bytes, int peer_dev) {
    musaStream_t s = (musaStream_t)s_;
    musaMemcpyPeerAsync((void*)dst, peer_dev, (const void*)src, 1 - peer_dev, bytes, s);
    musaMemcpyPeerAsync((void*)flag_dst, peer_dev, (const void*)flag_src, 1 - peer_dev, flag_bytes, s);
    return (int)musaGetLastError();
}
