// Host DRAM streaming bandwidth: shared buffer, per-thread slices, first touched
// by the thread that later reads them (so each slice is NUMA-local), AVX2 read /
// AVX2 copy. Per trial only the read loop is timed, and the aggregate comes from
// one wall-clock window around the whole thread group - per-thread sums inflate
// when threads overlap.
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { int cpu; unsigned char *base; size_t bytes; int mode; int touch_only; } arg_t;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9; }

static void *run(void *p) {
    arg_t *a = (arg_t *)p;
    cpu_set_t set; CPU_ZERO(&set); CPU_SET(a->cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    size_t n = a->bytes;
    if (a->touch_only) { memset(a->base, 1, n); return NULL; }
    if (a->mode == 0) {
        __m256i acc = _mm256_setzero_si256();
        for (size_t i = 0; i + 32 <= n; i += 32) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(a->base + i));
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(v, _mm256_setzero_si256()));
        }
        unsigned long long out[4];
        _mm256_storeu_si256((__m256i *)out, acc);
        __asm__ __volatile__("" ::"r"(out[0]));
    } else {
        unsigned char *dst = a->base + n;
        for (size_t i = 0; i + 32 <= n; i += 32)
            _mm256_storeu_si256((__m256i *)(dst + i), _mm256_loadu_si256((const __m256i *)(a->base + i)));
    }
    return NULL;
}

static void spawn(int nthreads, arg_t *args, pthread_t *th, int touch, size_t per, int mode) {
    for (int i = 0; i < nthreads; i++) {
        int node = i % 2, idx = (i / 2) % 128;
        args[i].cpu = node * 64 + (idx % 64) + (idx >= 64 ? 128 : 0);
        args[i].mode = mode;
        args[i].touch_only = touch;
        args[i].base = args[0].base;   // filled by caller via args[0]
        args[i].bytes = per;
        (void)th;
    }
}

int main(int argc, char **argv) {
    int nthreads = atoi(argv[1]);
    size_t gb = atol(argv[2]);
    int trials = atoi(argv[3]);
    int mode = atoi(argv[4]);
    int only_node = (argc > 5) ? atoi(argv[5]) : -1;  // -1 both, 0 or 1 = pin all threads there
    size_t total = gb << 30;
    unsigned char *buf = aligned_alloc(4096, total);
    if (!buf) { printf("alloc failed\n"); return 1; }
    size_t per = (mode ? total / 2 : total) / nthreads;
    pthread_t th[512]; arg_t args[512];
    // pre-touch: each slice written by the thread that will read it
    for (int i = 0; i < nthreads; i++) {
        int node = (only_node >= 0) ? only_node : (i % 2);
        int idx = (only_node >= 0) ? (i % 128) : ((i / 2) % 128);
        args[i].cpu = node * 64 + (idx % 64) + (idx >= 64 ? 128 : 0);
        args[i].base = buf + (size_t)i * per;
        args[i].bytes = per;
        args[i].mode = mode;
        args[i].touch_only = 1;
        pthread_create(&th[i], NULL, run, &args[i]);
    }
    for (int i = 0; i < nthreads; i++) pthread_join(th[i], NULL);
    for (int t = 0; t < trials; t++) {
        double t0 = now();
        for (int i = 0; i < nthreads; i++) {
            args[i].touch_only = 0;
            pthread_create(&th[i], NULL, run, &args[i]);
        }
        for (int i = 0; i < nthreads; i++) pthread_join(th[i], NULL);
        double dt = now() - t0;
        printf("%s thr=%3d wall=%6.1f GB/s\n", mode ? "copy" : "read", nthreads,
               (double)nthreads * per * (mode ? 2 : 1) / dt / 1e9);
        fflush(stdout);
    }
    return 0;
}
