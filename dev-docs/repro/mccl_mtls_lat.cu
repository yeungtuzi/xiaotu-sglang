// MTLink Sharp (MTLS) 缓冲区注册 vs 普通缓冲区的 all-reduce 延迟对比。
// 编译：mcc -O2 -o mccl_mtls_lat mccl_mtls_lat.cu -lmccl -lmusart
// 运行（2 rank，无需 MPI）：RANK=0 LOCAL_RANK=0 ./mccl_mtls_lat & RANK=1 LOCAL_RANK=1 ./mccl_mtls_lat
#include <mccl.h>
#include <musa_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CK(x)                                                                  \
    do {                                                                       \
        auto _r = (x);                                                         \
        if (_r != mcclSuccess) {                                               \
            fprintf(stderr, "MCCL error %s at %s:%d\n", mcclGetErrorString(_r), \
                    __FILE__, __LINE__);                                       \
            exit(1);                                                           \
        }                                                                      \
    } while (0)
#define MK(x)                                                                  \
    do {                                                                       \
        auto _r = (x);                                                         \
        if (_r != musaSuccess) {                                               \
            fprintf(stderr, "MUSA error %s at %s:%d\n",                        \
                    musaGetErrorString(_r), __FILE__, __LINE__);               \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static void bench(const char *name, mcclComm_t comm, void *send, void *recv,
                  size_t bytes, musaStream_t stream, int iters, int rank) {
    // warmup
    for (int i = 0; i < 20; i++)
        CK(mcclAllReduce(send, recv, bytes / 4, mcclFloat, mcclSum, comm, stream));
    MK(musaStreamSynchronize(stream));
    musaEvent_t e0, e1;
    MK(musaEventCreate(&e0));
    MK(musaEventCreate(&e1));
    MK(musaEventRecord(e0, stream));
    for (int i = 0; i < iters; i++)
        CK(mcclAllReduce(send, recv, bytes / 4, mcclFloat, mcclSum, comm, stream));
    MK(musaEventRecord(e1, stream));
    MK(musaStreamSynchronize(stream));
    float ms = 0;
    MK(musaEventElapsedTime(&ms, e0, e1));
    double us = ms * 1000.0 / iters;
    if (rank == 0)
        printf("%-34s %8zu B  %8.1f us/call  %7.1f MB/s\n", name, bytes, us,
               bytes / us / 1000.0);
    MK(musaEventDestroy(e0));
    MK(musaEventDestroy(e1));
}

int main() {
    int rank = atoi(getenv("RANK") ? getenv("RANK") : "0");
    int lr = atoi(getenv("LOCAL_RANK") ? getenv("LOCAL_RANK") : "0");
    MK(musaSetDevice(lr));

    mcclUniqueId id;
    const char *idfile = "/home/mccuseradmin/s5000/transfer/mccl_id.bin";
    char ready[256];
    snprintf(ready, sizeof(ready), "%s.ready", idfile);
    if (rank == 0) {
        CK(mcclGetUniqueId(&id));
        FILE *f = fopen(idfile, "wb");
        fwrite(&id, sizeof(id), 1, f);
        fclose(f);
        FILE *g = fopen(ready, "w");
        fclose(g);
    } else {
        for (int i = 0; i < 600 && access(ready, F_OK) != 0; i++) usleep(100000);
        FILE *f = fopen(idfile, "rb");
        if (!f) { fprintf(stderr, "no id file\n"); return 1; }
        fread(&id, sizeof(id), 1, f);
        fclose(f);
    }

    mcclComm_t comm;
    CK(mcclCommInitRank(&comm, 2, id, rank));
    if (rank == 0) printf("MCCL %d ranks, dev=%d/%d\n", 2, 0, 1);

    musaStream_t stream;
    MK(musaStreamCreate(&stream));

    const size_t BYTES = 2560 * 2;  // 5 KB (bf16 维度等价)
    const int ITERS = 200;
    void *s1, *r1, *s2, *r2;
    MK(musaMalloc(&s1, BYTES));
    MK(musaMalloc(&r1, BYTES));
    MK(musaMemset(s1, 0, BYTES));
    MK(musaMemset(r1, 0, BYTES));

    bench("普通 musaMalloc", comm, s1, r1, BYTES, stream, ITERS, rank);

    // MTLS：mcclMemAlloc + mcclCommRegister
    CK(mcclMemAlloc(&s2, BYTES));
    CK(mcclMemAlloc(&r2, BYTES));
    MK(musaMemset(s2, 0, BYTES));
    MK(musaMemset(r2, 0, BYTES));
    void *hs = NULL, *hr = NULL;
    mcclResult_t rr1 = mcclCommRegister(comm, s2, BYTES, &hs);
    mcclResult_t rr2 = mcclCommRegister(comm, r2, BYTES, &hr);
    if (rr1 != mcclSuccess || rr2 != mcclSuccess) {
        if (rank == 0)
            printf("%-34s 注册失败: %s\n", "MTLS 注册(mcclMemAlloc)",
                   mcclGetErrorString(rr1 != mcclSuccess ? rr1 : rr2));
    } else {
        bench("MTLS 注册(mcclMemAlloc+register)", comm, s2, r2, BYTES, stream,
              ITERS, rank);
    }

    // 32 KB / 1 MB 参考点（普通缓冲）
    const size_t B32 = 32 * 1024, B1M = 1024 * 1024;
    void *s3, *r3;
    MK(musaMalloc(&s3, B1M));
    MK(musaMalloc(&r3, B1M));
    MK(musaMemset(s3, 0, B1M));
    MK(musaMemset(r3, 0, B1M));
    bench("普通 musaMalloc", comm, s3, r3, B32, stream, 100, rank);
    bench("普通 musaMalloc", comm, s3, r3, B1M, stream, 50, rank);

    CK(mcclCommDestroy(comm));
    return 0;
}
