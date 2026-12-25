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

int main(void) {
    void *lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!lib) { printf("dlopen fail: %s\n", dlerror()); return 1; }
    rpcmem_init_fn rinit = (rpcmem_init_fn)dlsym(lib, "rpcmem_init");
    rpcmem_alloc2_fn ralloc2 = (rpcmem_alloc2_fn)dlsym(lib, "rpcmem_alloc2");
    rpcmem_free_fn rfree = (rpcmem_free_fn)dlsym(lib, "rpcmem_free");
    if (rinit) rinit();
    void *p = ralloc2(25, 1, 2 * 1024 * 1024); /* RPCMEM_HEAP_ID_SYSTEM=25, DEFAULT_FLAGS=1 */
    printf("rpcmem_alloc2 ptr=%p align4k=%lu\n", p, (unsigned long)((uintptr_t)p & 4095));
    int fd_dir = open("/data/local/tmp/q4/qwen4_iq3xxs.q4rm", O_RDONLY | O_DIRECT);
    printf("open O_DIRECT fd=%d errno=%d (%s)\n", fd_dir, errno, strerror(errno));
    if (fd_dir >= 0 && p) {
        errno = 0;
        ssize_t r = pread(fd_dir, p, 4096, 4096);
        printf("pread(O_DIRECT -> rpcmem) r=%zd errno=%d (%s)\n", r, errno, strerror(errno));
        errno = 0;
        r = pread(fd_dir, p, 1024*1024, 1024*1024*1024ULL);
        printf("pread(O_DIRECT 1MB @1GB -> rpcmem) r=%zd errno=%d (%s)\n", r, errno, strerror(errno));
        void *hp = NULL;
        posix_memalign(&hp, 4096, 4096);
        errno = 0;
        r = pread(fd_dir, hp, 4096, 4096);
        printf("pread(O_DIRECT -> heap) r=%zd errno=%d (%s)\n", r, errno, strerror(errno));
        free(hp);
        close(fd_dir);
    }
    if (p) rfree(p);
    return 0;
}