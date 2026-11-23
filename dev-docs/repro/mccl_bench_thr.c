/* MCCL all-reduce 延迟：单进程 + 每卡一个线程（避免 musaSetDevice 抖动）。
 * 编译：g++ -O2 -pthread -I$P/musa/include -I$P/include mccl_bench_thr.c -L$P/lib -L$P/musa/lib -lmccl -lmusart -o mccl_bench_thr
 */
#include <mccl.h>
#include <musa_runtime.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    int dev; mcclComm_t comm; size_t bytes; int iters; double us;
} arg_t;

static pthread_barrier_t bar;

static void *worker(void *vp) {
    arg_t *a = (arg_t *)vp;
    musaSetDevice(a->dev);
    void *s = NULL, *r = NULL;
    musaStream_t st;
    musaStreamCreate(&st);
    musaMalloc(&s, a->bytes);
    musaMalloc(&r, a->bytes);
    musaMemset(s, 0, a->bytes);
    for (int i = 0; i < 20; i++)
        mcclAllReduce(s, r, a->bytes / 4, mcclFloat, mcclSum, a->comm, st);
    musaStreamSynchronize(st);
    musaEvent_t e0, e1;
    musaEventCreate(&e0);
    musaEventCreate(&e1);
    pthread_barrier_wait(&bar);
    musaEventRecord(e0, st);
    for (int i = 0; i < a->iters; i++)
        mcclAllReduce(s, r, a->bytes / 4, mcclFloat, mcclSum, a->comm, st);
    musaEventRecord(e1, st);
    musaStreamSynchronize(st);
    float ms = 0;
    musaEventElapsedTime(&ms, e0, e1);
    a->us = (double)ms * 1000.0 / a->iters;
    return NULL;
}

int main(void) {
    const int ndev = 2;
    mcclComm_t comms[2];
    int devs[2] = {0, 1};
    if (mcclCommInitAll(comms, ndev, devs) != mcclSuccess) { printf("init failed\n"); return 1; }
    int ver = 0;
    mcclGetVersion(&ver);
    printf("MCCL version code: %d (1 proc, %d threads)\n", ver, ndev);
    size_t sizes[] = {5120, 65536, 1048576, 16777216};
    int iters[] = {500, 300, 100, 20};
    printf("%12s %12s %12s\n", "bytes", "us/call", "GB/s");
    for (int s = 0; s < 4; s++) {
        arg_t args[2];
        pthread_t th[2];
        pthread_barrier_init(&bar, NULL, ndev + 1);
        for (int i = 0; i < ndev; i++) {
            args[i] = (arg_t){i, comms[i], sizes[s], iters[s], 0.0};
            pthread_create(&th[i], NULL, worker, &args[i]);
        }
        pthread_barrier_wait(&bar); /* 一起开始计时 */
        double worst = 0;
        for (int i = 0; i < ndev; i++) {
            pthread_join(th[i], NULL);
            if (args[i].us > worst) worst = args[i].us;
        }
        pthread_barrier_destroy(&bar);
        printf("%12zu %12.1f %12.2f\n", sizes[s], worst, sizes[s] / worst / 1000.0);
    }
    return 0;
}
