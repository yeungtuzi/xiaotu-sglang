// 自研 TP=2 all-reduce v3：单 block 写对端 + 设备态序号 + 自旋读自己 flag。
// 全部状态在显存里（send_seq / my_flag / seen），因此**可以被 CUDA 图重复回放**：
// 图里捕获的常量 seq 无法区分第 N 次调用，而这里每次执行都自增。
// 已知（qfnmx_ar2.mu 实测）：内核普通 store 能写到对端显存；atomic 不能。
#include <musa_runtime.h>
#include <cstdint>
#include <musa_bf16.h>

__device__ __forceinline__ float b2f(__mt_bfloat16 v) { return __bfloat162float(v); }

extern "C" __global__ void ar3_send(const __mt_bfloat16* __restrict__ mine,
                                    __mt_bfloat16* __restrict__ peer_recv,
                                    int* __restrict__ peer_flag,
                                    int* __restrict__ send_seq, int n)
{
    const int t = threadIdx.x;
    for (int i = t; i < n; i += blockDim.x) peer_recv[i] = mine[i];
    __syncthreads();
    if (t == 0) {
        __threadfence_system();
        const int s = *send_seq + 1;
        *send_seq = s;
        __threadfence_system();
        *peer_flag = s;   // 通知对端：我的数据已经落到你的 peer_recv[0..n)
    }
}

extern "C" __global__ void ar3_wait_add(const __mt_bfloat16* __restrict__ mine,
                                        const __mt_bfloat16* __restrict__ peer_recv,
                                        __mt_bfloat16* __restrict__ out,
                                        const int* __restrict__ my_flag,
                                        int* __restrict__ seen, int n, int spin_limit)
{
    if (threadIdx.x == 0) {
        volatile int* p = (volatile int*)my_flag;
        int i = 0;
        while (*p == *seen && i < spin_limit) i++;
        *seen = *p;
    }
    __syncthreads();
    // 对端是由另一张卡写进来的，必须绕过 L1（volatile / ld.cg），否则可能读到旧值
    volatile const __mt_bfloat16* pr = (volatile const __mt_bfloat16*)peer_recv;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        out[i] = (__mt_bfloat16)(b2f(mine[i]) + b2f(pr[i]));
}

extern "C" int qfnmx_ar3_run(uintptr_t stream_, uintptr_t mine, uintptr_t peer_recv,
                             uintptr_t my_flag, uintptr_t peer_flag, uintptr_t send_seq,
                             uintptr_t seen, uintptr_t out, int n, int spin_limit)
{
    musaStream_t s = (musaStream_t)stream_;
    const int tb = 1024;
    ar3_send<<<1, tb, 0, s>>>((const __mt_bfloat16*)mine, (__mt_bfloat16*)peer_recv,
                              (int*)peer_flag, (int*)send_seq, n);
    ar3_wait_add<<<1, tb, 0, s>>>((const __mt_bfloat16*)mine, (const __mt_bfloat16*)peer_recv,
                                  (__mt_bfloat16*)out, (const int*)my_flag, (int*)seen, n,
                                  spin_limit);
    return (int)musaGetLastError();
}
