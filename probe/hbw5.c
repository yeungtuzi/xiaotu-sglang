// Host DRAM read bandwidth: distinct physical cores, 1 thread per core,
// threads spread round-robin across the two sockets' physical cores.
// (CPUs 0-63 = node0 physical, 64-127 = node1 physical, 128-191 / 192-255 = SMT
//  siblings, so using 0-63 and 64-127 avoids SMT oversubscription entirely.)
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { int cpu; unsigned char *base; size_t bytes; double gbs; } arg_t;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9; }

static void *run(void *p) {
    arg_t *a = (arg_t *)p;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(a->cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    __m256i acc = _mm256_setzero_si256();
    size_t n = a->bytes;
    double t0 = now();
    for (size_t i = 0; i + 32 <= n; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(a->base + i));
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(v, _mm256_setzero_si256()));
    }
    double dt = now() - t0;
    unsigned long long o[4]; _mm256_storeu_si256((__m256i *)o, acc);
    __asm__ __volatile__("" ::"r"(o[0]));
    a->gbs = n / dt / 1e9;
    return NULL;
}

int main(int argc, char **argv) {
    int nt = atoi(argv[1]);        // threads
    size_t gb = atol(argv[2]);
    int trials = atoi(argv[3]);
    int smt = argc > 4 ? atoi(argv[4]) : 0;   // 1 = also allow SMT siblings
    size_t total = gb << 30;
    unsigned char *buf = aligned_alloc(4096, total);
    memset(buf, 1, total);
    for (int t = 0; t < trials; t++) {
        pthread_t th[512]; arg_t args[512];
        size_t per = total / nt;
        for (int i = 0; i < nt; i++) {
            // alternate sockets; within a socket use consecutive physical cores
            int cpu;
            if (smt) cpu = i;                      // 0..255 as-is (SMT siblings included)
            else cpu = (i % 2) ? 64 + (i / 2) : (i / 2);   // physical only
            args[i] = (arg_t){cpu, buf + (size_t)i * per, per, 0.0};
            pthread_create(&th[i], NULL, run, &args[i]);
        }
        double agg = 0;
        for (int i = 0; i < nt; i++) { pthread_join(th[i], NULL); agg += args[i].gbs; }
        printf("read thr=%3d smt=%d  %6.1f GB/s\n", nt, smt, agg);
        fflush(stdout);
    }
    return 0;
}
