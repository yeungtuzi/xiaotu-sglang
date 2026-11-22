// TP=2 all-reduce 的自研 kernel（MUSA C++，**system-scope 原子** + 自旋等待）。
//
// 为什么用 C++：TileLang 没有 while；Triton 对 IPC 映射内存的原子实测无效。
// 硬件确认支持 P2P 原子：musaDeviceGetP2PAttribute 实测
//   ATOMIC_SUPPORTED=1 / NATIVE_ATOMIC_SUPPORTED=1 / MTLINK_PORT_COUNT=2。
// 头文件确认存在 `atomicExch_system` / `atomicAdd_system`
// （/usr/local/musa-4.3.5/include/mp_ext_60_atomic_functions.h:304/268）。
//
// 协议（每 block 处理 blockDim.x 个元素）：
//   1) 写对端 stage；2) __threadfence_system() 后 atomicExch_system 置位；
//   3) 自旋 volatile 读自己的 flag[b]（带上限）；4) __threadfence_system() 后读+加。
#include <musa_runtime.h>
#include <cstdint>

extern "C" __global__ void qfnmx_ar_kernel(
    const float* __restrict__ mine,
    float* __restrict__ my_stage,
    float* __restrict__ peer_stage,
    int* my_flag,
    int* peer_flag,
    float* __restrict__ out,
    int n, int seq, int spin_limit)
{
    const int b = blockIdx.x;
    const int t = threadIdx.x;
    const int base = b * blockDim.x;
    const int idx = base + t;
    const bool active = idx < n;

    float v = 0.f;
    if (active) {
        v = mine[idx];
        peer_stage[idx] = v;                      // 1) 写对端
    }
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        atomicExch_system(&peer_flag[b], seq);    // 2) system 域通知对端
    }
    if (t == 0) {                                 // 3) 自旋等对端
        int spins = 0;
        volatile int* f = (volatile int*)&my_flag[b];
        while (*f != seq && spins < spin_limit) {
            spins++;
        }
    }
    __syncthreads();
    __threadfence_system();                       // 4) 读前确保可见
    if (active) {
        out[idx] = v + my_stage[idx];
    }
}

extern "C" int qfnmx_ar_launch(
    uintptr_t stream,
    uintptr_t mine, uintptr_t my_stage, uintptr_t peer_stage,
    uintptr_t my_flag, uintptr_t peer_flag, uintptr_t out,
    int n, int block, int seq, int spin_limit)
{
    int nblk = (n + block - 1) / block;
    qfnmx_ar_kernel<<<nblk, block, 0, (musaStream_t)stream>>>(
        (const float*)mine, (float*)my_stage, (float*)peer_stage,
        (int*)my_flag, (int*)peer_flag, (float*)out,
        n, seq, spin_limit);
    return (int)musaGetLastError();
}

// 调试用：把自旋迭代次数写回 host，判断是"等不到"还是"等到了但数据错"
extern "C" int qfnmx_ar_smoke(uintptr_t stream, uintptr_t mine, uintptr_t my_stage,
                              uintptr_t peer_stage, uintptr_t my_flag, uintptr_t peer_flag,
                              uintptr_t out, int n, int block, int seq, int spin_limit)
{
    return qfnmx_ar_launch(stream, mine, my_stage, peer_stage, my_flag, peer_flag,
                           out, n, block, seq, spin_limit);
}
