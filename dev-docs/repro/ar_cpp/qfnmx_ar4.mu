// 拷贝引擎写对端 + 内核自旋（设备态 seen）——AR 第 4 版
#include <musa_runtime.h>
#include <cstdint>
#include <musa_bf16.h>

__device__ __forceinline__ float b2f(const __mt_bfloat16 v) { return __bfloat162float(v); }

extern "C" __global__ void ar4_wait_add(const __mt_bfloat16* __restrict__ mine,
                                        const __mt_bfloat16* __restrict__ peer_buf,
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
    volatile const __mt_bfloat16* pb = (volatile const __mt_bfloat16*)peer_buf;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        out[i] = (__mt_bfloat16)(b2f(mine[i]) + b2f(pb[i]));
}

extern "C" int ar4_copy(uintptr_t s_, uintptr_t src, uintptr_t dst_peer, uintptr_t flag_src,
                        uintptr_t flag_dst_peer, int bytes, int flag_bytes, int my_dev) {
    musaStream_t s = (musaStream_t)s_;
    musaError_t e1 = musaMemcpyPeerAsync((void*)dst_peer, 1 - my_dev, (const void*)src, my_dev,
                                         bytes, s);
    musaError_t e2 = musaMemcpyPeerAsync((void*)flag_dst_peer, 1 - my_dev, (const void*)flag_src,
                                         my_dev, flag_bytes, s);
    return (int)(e1 != 0 ? e1 : e2);
}

extern "C" int ar4_wait_add_run(uintptr_t s_, uintptr_t mine, uintptr_t peer_buf, uintptr_t out,
                                uintptr_t my_flag, uintptr_t seen, int n, int spin_limit) {
    ar4_wait_add<<<1, 1024, 0, (musaStream_t)s_>>>((const __mt_bfloat16*)mine,
                                                   (const __mt_bfloat16*)peer_buf,
                                                   (__mt_bfloat16*)out, (const int*)my_flag,
                                                   (int*)seen, n, spin_limit);
    return (int)musaGetLastError();
}
