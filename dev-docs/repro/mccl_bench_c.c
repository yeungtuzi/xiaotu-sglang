/* 不依赖 torch 的 MCCL all-reduce 延迟基准（单进程双卡，mcclCommInitAll）。
 * 编译：g++ -O2 -I$P/musa/include -I$P/include mccl_bench_c.c -L$P/lib -L$P/musa/lib -lmccl -lmusart -o mccl_bench_c
 * 运行：LD_LIBRARY_PATH=$P/lib:$P/musa/lib MUSA_VISIBLE_DEVICES=1,2 ./mccl_bench_c
 */
#include <mccl.h>
#include <musa_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define CK(x) do { mcclResult_t _r=(x); if(_r!=mcclSuccess){ \
    fprintf(stderr,"MCCL err %s @%d\n", mcclGetErrorString(_r), __LINE__); return 1;} } while(0)
#define MK(x) do { musaError_t _r=(x); if(_r!=musaSuccess){ \
    fprintf(stderr,"MUSA err %s @%d\n", musaGetErrorString(_r), __LINE__); return 1;} } while(0)

int main(int argc, char **argv) {
    int ndev = 2;
    mcclComm_t comms[2];
    int devs[2] = {0, 1};
    CK(mcclCommInitAll(comms, ndev, devs));
    printf("MCCL comm init ok (%d devices)\n", ndev);
    int ver = 0;
    if (mcclGetVersion(&ver) == mcclSuccess)
        printf("MCCL version code: %d\n", ver);

    size_t sizes[] = {8, 5120, 65536, 1048576, 16777216};
    int iters[]    = {200, 200, 200, 100, 20};
    printf("%12s %12s %12s\n", "bytes", "us/call", "GB/s");
    for (int s = 0; s < 5; s++) {
        size_t bytes = sizes[s];
        int n = iters[s];
        void *send[2], *recv[2];
        musaStream_t st[2];
        for (int i = 0; i < ndev; i++) {
            MK(musaSetDevice(i));
            MK(musaStreamCreate(&st[i]));
            MK(musaMalloc(&send[i], bytes));
            MK(musaMalloc(&recv[i], bytes));
            MK(musaMemset(send[i], 0, bytes));
        }
        for (int w = 0; w < 20; w++)
            for (int i = 0; i < ndev; i++) {
                MK(musaSetDevice(i));
                CK(mcclAllReduce(send[i], recv[i], bytes / 4, mcclFloat, mcclSum, comms[i], st[i]));
            }
        for (int i = 0; i < ndev; i++) { MK(musaSetDevice(i)); MK(musaStreamSynchronize(st[i])); }

        musaEvent_t e0[2], e1[2];
        for (int i = 0; i < ndev; i++) {
            MK(musaSetDevice(i));
            MK(musaEventCreate(&e0[i]));
            MK(musaEventCreate(&e1[i]));
            MK(musaEventRecord(e0[i], st[i]));
        }
        for (int it = 0; it < n; it++)
            for (int i = 0; i < ndev; i++) {
                MK(musaSetDevice(i));
                CK(mcclAllReduce(send[i], recv[i], bytes / 4, mcclFloat, mcclSum, comms[i], st[i]));
            }
        for (int i = 0; i < ndev; i++) {
            MK(musaSetDevice(i));
            MK(musaEventRecord(e1[i], st[i]));
            MK(musaStreamSynchronize(st[i]));
        }
        float ms = 0;
        for (int i = 0; i < ndev; i++) { MK(musaSetDevice(i)); MK(musaEventElapsedTime(&ms, e0[i], e1[i])); }
        double us = (double)ms * 1000.0 / n;
        printf("%12zu %12.1f %12.2f\n", bytes, us, bytes / us / 1000.0);
        for (int i = 0; i < ndev; i++) {
            MK(musaSetDevice(i));
            MK(musaFree(send[i]));
            MK(musaFree(recv[i]));
            MK(musaStreamDestroy(st[i]));
        }
    }
    return 0;
}
