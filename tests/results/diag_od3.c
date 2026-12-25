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

typedef void* (*rpcmem_alloc2_fn)(int, uint32_t, int);
typedef void (*rpcmem_free_fn)(void*);

int main(void) {
    void *lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    rpcmem_alloc2_fn ralloc2 = (rpcmem_alloc2_fn)dlsym(lib, "rpcmem_alloc2");
    rpcmem_free_fn rfree = (rpcmem_free_fn)dlsym(lib, "rpcmem_free");
    int fd_d = open("/data/local/tmp/q4/qwen4_iq3xxs.q4rm", O_RDONLY | O_DIRECT);
    for (int f = 0; f <= 1; f++) {
        void *p = ralloc2(25, (uint32_t)f, 64 * 1024 * 1024);
        errno = 0; ssize_t r0 = pread(fd_d, p, 4096, 4096);
        int e0 = errno;
        memset(p, 0, 8192);
        errno = 0; ssize_t r1 = pread(fd_d, p, 4096, 4096);
        int e1 = errno;
        printf("flag=%d (64MB): untouched r=%zd errno=%d | faulted r=%zd errno=%d\n", f, r0, e0, r1, e1);
        rfree(p);
    }
    void *p256 = ralloc2(25, 1, 256 * 1024 * 1024);
    errno = 0; ssize_t r2 = pread(fd_d, p256, 1228800, 10ULL<<30);
    printf("flag=1 (256MB): r=%zd errno=%d (%s)\n", r2, errno, strerror(errno));
    rfree(p256);
    close(fd_d);
    return 0;
}