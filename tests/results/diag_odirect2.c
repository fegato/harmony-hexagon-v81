/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <errno.h>
#include <dlfcn.h>
#include <time.h>

typedef void (*rpcmem_init_fn)(void);
typedef void* (*rpcmem_alloc2_fn)(int, uint32_t, int);
typedef void (*rpcmem_free_fn)(void*);

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}
int main(void) {
    void *lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    rpcmem_init_fn rinit = (rpcmem_init_fn)dlsym(lib, "rpcmem_init");
    rpcmem_alloc2_fn ralloc2 = (rpcmem_alloc2_fn)dlsym(lib, "rpcmem_alloc2");
    rpcmem_free_fn rfree = (rpcmem_free_fn)dlsym(lib, "rpcmem_free");
    if (rinit) rinit();
    size_t sz = 1200 * 1024;
    void *rpc = ralloc2(25, 1, (int)(2 * 1024 * 1024));
    void *rpc_unc = ralloc2(25, 2, (int)(2 * 1024 * 1024)); /* RPCMEM_FLAG_UNCACHED=2 */
    void *bounce = NULL; posix_memalign(&bounce, 4096, 2 * 1024 * 1024);
    int fd_d = open("/data/local/tmp/q4/qwen4_iq3xxs.q4rm", O_RDONLY | O_DIRECT);
    int fd_b = open("/data/local/tmp/q4/qwen4_iq3xxs.q4rm", O_RDONLY);
    errno = 0; ssize_t r1 = pread(fd_d, rpc, 4096, 4096);
    printf("O_DIRECT -> rpcmem(cached=1):   r=%zd errno=%d (%s)\n", r1, errno, strerror(errno));
    errno = 0; ssize_t r2 = pread(fd_d, rpc_unc, 4096, 4096);
    printf("O_DIRECT -> rpcmem(uncached=2): r=%zd errno=%d (%s)\n", r2, errno, strerror(errno));
    errno = 0; ssize_t r3 = pread(fd_b, rpc, sz, 2ULL<<30);
    printf("buffered -> rpcmem(cached=1):   r=%zd errno=%d (%s)\n", r3, errno, strerror(errno));
    double t0 = now_ms();
    for (int i = 0; i < 16; i++) {
        uint64_t off = (3ULL<<30) + (uint64_t)i * 64ULL * 1024 * 1024;
        ssize_t r = pread(fd_d, bounce, sz, (off_t)off);
        if (r != (ssize_t)sz) { printf("bounce fail i=%d r=%zd errno=%d\n", i, r, errno); break; }
        memcpy(rpc, bounce, sz);
    }
    double t1 = now_ms();
    printf("16x 1.17MiB O_DIRECT->bounce->memcpy(rpc) 1T: %.2f ms (%.1f MB/s)\n", t1-t0, (16.0*sz/1048576.0)/((t1-t0)/1000.0));
    double t2 = now_ms();
    for (int i = 0; i < 16; i++) memcpy(rpc, bounce, sz);
    double t3 = now_ms();
    printf("16x 1.17MiB memcpy(rpc,bounce) only 1T:       %.2f ms (%.1f GB/s)\n", t3-t2, (16.0*sz/1e9)/((t3-t2)/1000.0));
    close(fd_d); close(fd_b); free(bounce); rfree(rpc); rfree(rpc_unc);
    return 0;
}