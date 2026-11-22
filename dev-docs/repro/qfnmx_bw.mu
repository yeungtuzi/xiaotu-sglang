// 顺序读 vs 随机读带宽（判断当前 kernel 是连续还是分散访问）
#include <musa_runtime.h>
#include <cstdint>

// 顺序读：每线程读 4 个 uint4（64B），求和写回
extern "C" __global__ void seq_read(const uint4* __restrict__ p, int64_t n4, float* out) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (; i < n4; i += stride) {
        uint4 v = __ldg(p + i);
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 0xdeadbeefu) out[0] = 1.f;
}

// 随机读：按 idx 表跳（每个 idx 是一次独立访存，非依赖）
extern "C" __global__ void rand_read(const uint4* __restrict__ p, const int* __restrict__ idx,
                                     int n, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (; i < n; i += stride) {
        uint4 v = __ldg(p + __ldg(idx + i));
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 0xdeadbeefu) out[0] = 1.f;
}

extern "C" int seq_run(uintptr_t s_, uintptr_t p, int64_t n4, int blocks, int threads, uintptr_t out) {
    seq_read<<<blocks, threads, 0, (musaStream_t)s_>>>((const uint4*)p, n4, (float*)out);
    return (int)musaGetLastError();
}

extern "C" int rand_run(uintptr_t s_, uintptr_t p, uintptr_t idx, int n, int blocks, int threads,
                        uintptr_t out) {
    rand_read<<<blocks, threads, 0, (musaStream_t)s_>>>((const uint4*)p, (const int*)idx, n,
                                                        (float*)out);
    return (int)musaGetLastError();
}
