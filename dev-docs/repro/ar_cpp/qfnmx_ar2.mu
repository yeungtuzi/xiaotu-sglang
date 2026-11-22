// 自制 TP=2 all-reduce 第 2 版：**用拷贝引擎写 flag**（内核原子在跨卡拉不通）。
//
// 已知事实（本会话实测）：
//   * 内核普通 store 写对端显存 —— 有效（数据能到）；
//   * 内核 atomicExch/atomicExch_system 写对端 —— **不落地**（host 读 flag 仍为 0）；
//   * musaStreamWriteValue32/WaitValue32 头文件有声明，但**没有任何库导出**（此版本未实现）；
//   * 拷贝引擎（musaMemcpyPeerAsync / torch copy_）跨卡写 —— 有效（28–34 GB/s 已验证）。
// ⇒ 因此用"拷贝引擎写 4 字节 flag"来通知对端，再用内核自旋**读自己**的 flag。
//    全部是 stream 操作，可被 CUDA graph 捕获。
#include <musa_runtime.h>
#include <cstdint>

extern "C" __global__ void copy_to_peer(const float* __restrict__ src, float* __restrict__ dst,
                                       int n, int* peer_flag, int seq)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = src[i];
    // 整个 grid 里由 (0,0) 线程在数据写完后置位（普通 store，不走原子）
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        *peer_flag = seq;
    }
}

// 自旋等 flag（三种读法各测一遍，看哪种能看见跨卡写）
extern "C" __global__ void spin_wait(int* flag, int seq, int spin_limit, int mode, int* iters)
{
    int i = 0;
    if (mode == 0) {                       // volatile 读
        volatile int* p = (volatile int*)flag;
        while (*p != seq && i < spin_limit) i++;
    } else if (mode == 1) {                // 原子读
        while (atomicAdd(flag, 0) != seq && i < spin_limit) i++;
    } else {                               // volatile + __threadfence 组合
        volatile int* p = (volatile int*)flag;
        int v = *p;
        while (v != seq && i < spin_limit) {
            __threadfence();
            v = *p;
            i++;
        }
    }
    iters[blockIdx.x * blockDim.x + threadIdx.x] = i;
}

extern "C" __global__ void add_local(const float* __restrict__ a, const float* __restrict__ b,
                                    float* __restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride) out[i] = a[i] + b[i];
}

// 一次 AR：copy → 拷贝引擎写对端 flag → 自旋 → 相加（全部同一条 stream）
extern "C" int qfnmx_ar2_run(uintptr_t stream_, uintptr_t mine, uintptr_t my_stage, uintptr_t peer_stage,
                             uintptr_t my_flag, uintptr_t peer_flag, uintptr_t out,
                             uintptr_t h_seq_src, int n, int block, int seq, int spin_limit, int mode,
                             uintptr_t iters, int my_dev, int peer_dev)
{
    musaStream_t s = (musaStream_t)stream_;
    int nblk = (n + block - 1) / block;
    // 数据与 flag 都由 kernel 用普通 store 写到对端（已实测：普通 store 能到，原子不能）
    copy_to_peer<<<nblk, block, 0, s>>>((const float*)mine, (float*)peer_stage, n,
                                        (int*)peer_flag, seq);
    spin_wait<<<1, 1, 0, s>>>((int*)my_flag, seq, spin_limit, mode, (int*)iters);
    add_local<<<nblk, block, 0, s>>>((const float*)mine, (const float*)my_stage, (float*)out, n);
    return (int)musaGetLastError();
}

extern "C" int qfnmx_ar2_add(uintptr_t stream_, uintptr_t a, uintptr_t b, uintptr_t out, int n, int block) {
    int nblk = (n + block - 1) / block;
    add_local<<<nblk, block, 0, (musaStream_t)stream_>>>((const float*)a, (const float*)b, (float*)out, n);
    return (int)musaGetLastError();
}

extern "C" int qfnmx_ar2_copy(uintptr_t stream_, uintptr_t src, uintptr_t dst, uintptr_t flag, int n, int block, int seq) {
    int nblk = (n + block - 1) / block;
    copy_to_peer<<<nblk, block, 0, (musaStream_t)stream_>>>((const float*)src, (float*)dst, n, (int*)flag, seq);
    return (int)musaGetLastError();
}
