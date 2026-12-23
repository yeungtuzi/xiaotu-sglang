/* 捕获期可用的 MUSA 分配器（状态全部走环境变量，避免 .so 被加载成多份时静态变量不共享）：
 *   MUSA_ARENA_CAPTURE=1        → 捕获模式
 *   MUSA_ARENA_BASE=<hex>       → 预分配竞技场基址
 *   MUSA_ARENA_SIZE=<十进制>    → 竞技场字节数
 * 正常模式转发 musaMalloc/musaFree（musaMalloc 在 libmusart.so，签名 musaError_t(void**, size_t)）。
 */
#define _GNU_SOURCE
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <dlfcn.h>

typedef int (*malloc_fn_t)(void**, size_t);
typedef int (*free_fn_t)(void*);

static malloc_fn_t real_malloc = NULL;
static free_fn_t   real_free   = NULL;
static size_t bump_off = 0;
static size_t n_bump = 0, n_real = 0, n_fail = 0;

static void init_real(void) {
    if (real_malloc) return;
    void* h = NULL;
    const char* names[] = {"libmusart.so", "libmusart.so.5", "libmusart.so.4",
                           "libmusa.so.1", "libmusa.so"};
    for (int i = 0; i < 5 && !h; ++i) h = dlopen(names[i], RTLD_NOW | RTLD_GLOBAL);
    if (h) {
        real_malloc = (malloc_fn_t)dlsym(h, "musaMalloc");
        real_free   = (free_fn_t)dlsym(h, "musaFree");
    }
}

static int env_on(const char* name) {
    const char* s = getenv(name);
    return s && s[0] == '1';
}

void* my_malloc(size_t size, int device, void* stream) {
    init_real();
    if (env_on("MUSA_ARENA_CAPTURE")) {
        const char* b = getenv("MUSA_ARENA_BASE");
        const char* z = getenv("MUSA_ARENA_SIZE");
        if (b && z) {
            uintptr_t base = (uintptr_t)strtoull(b, NULL, 16);
            size_t sz = (size_t)strtoull(z, NULL, 10);
            size_t need = (size + 511) & ~((size_t)511);
            if (bump_off + need <= sz) {
                void* p = (void*)(base + bump_off);
                bump_off += need;
                n_bump++;
                return p;
            }
            n_fail++;
        }
    }
    n_real++;
    void* p = NULL;
    if (real_malloc && real_malloc(&p, size) == 0) return p;
    return NULL;
}

void my_free(void* ptr, size_t size, int device, void* stream) {
    if (!ptr) return;
    const char* b = getenv("MUSA_ARENA_BASE");
    const char* z = getenv("MUSA_ARENA_SIZE");
    if (b && z) {
        uintptr_t base = (uintptr_t)strtoull(b, NULL, 16);
        size_t sz = (size_t)strtoull(z, NULL, 10);
        if ((uintptr_t)ptr >= base && (uintptr_t)ptr < base + sz) return;  /* 竞技场不回收 */
    }
    init_real();
    if (real_free) real_free(ptr);
}

size_t arena_used(void)   { return bump_off; }
size_t arena_bump_count(void) { return n_bump; }
size_t arena_real_count(void) { return n_real; }
size_t arena_fail_count(void) { return n_fail; }
