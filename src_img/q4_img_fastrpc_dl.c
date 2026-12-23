/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_fastrpc_dl.c — Play-Store-Compliant Runtime dlopen("libcdsprpc.so")
 *                       FastRPC Shim for libharmony_image_engine.so & q4-img.
 *
 * Eliminates libcdsprpc.so from DT_NEEDED and eliminates RUNPATH/RPATH while
 * keeping all 11 wrapper symbols local via harmony_image_jni.map so unmodified
 * dsp_img/build/q4_img_dsp_stub.c binds directly with zero interposition loops.
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(Q4_IMG_APK_DLOPEN) && defined(__ANDROID__)
#include "remote.h"
#include "rpcmem.h"
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#if defined(Q4_IMG_APK_DLOPEN) && defined(__ANDROID__)

typedef int   (*pfn_remote_handle64_open)(const char *, remote_handle64 *);
typedef int   (*pfn_remote_handle64_invoke)(remote_handle64, uint32_t, remote_arg *);
typedef int   (*pfn_remote_handle64_close)(remote_handle64);
typedef int   (*pfn_remote_handle64_control)(remote_handle64, uint32_t, void *, uint32_t);
typedef int   (*pfn_remote_handle_control)(uint32_t, void *, uint32_t);
typedef int   (*pfn_remote_session_control)(uint32_t, void *, uint32_t);
typedef int   (*pfn_fastrpc_mmap)(int, int, void *, int, size_t, enum fastrpc_map_flags);
typedef int   (*pfn_fastrpc_munmap)(int, int, void *, size_t);
typedef void *(*pfn_rpcmem_alloc2)(int, uint32, size_t);
typedef void  (*pfn_rpcmem_free)(void *);
typedef int   (*pfn_rpcmem_to_fd)(void *);

typedef struct q4_img_fastrpc_dl_tbl {
    void                        *dl_handle;
    bool                         ready;
    pfn_remote_handle64_open     h64_open;
    pfn_remote_handle64_invoke   h64_invoke;
    pfn_remote_handle64_close    h64_close;
    pfn_remote_handle64_control  h64_control;
    pfn_remote_handle_control    h_control;
    pfn_remote_session_control   sess_control;
    pfn_fastrpc_mmap             frpc_mmap;
    pfn_fastrpc_munmap           frpc_munmap;
    pfn_rpcmem_alloc2            mem_alloc2;
    pfn_rpcmem_free              mem_free;
    pfn_rpcmem_to_fd             mem_to_fd;
} q4_img_fastrpc_dl_tbl_t;

static pthread_once_t          g_img_fastrpc_once = PTHREAD_ONCE_INIT;
static q4_img_fastrpc_dl_tbl_t g_img_fastrpc_tbl;

static void img_fastrpc_dl_load_once(void) {
    /* Soname-first per Android 16 SP-HAL public.libraries.txt policy */
    void *h = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        h = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (!h) {
        g_img_fastrpc_tbl.ready = false;
        return;
    }

    g_img_fastrpc_tbl.h64_open     = (pfn_remote_handle64_open)(uintptr_t)dlsym(h, "remote_handle64_open");
    g_img_fastrpc_tbl.h64_invoke   = (pfn_remote_handle64_invoke)(uintptr_t)dlsym(h, "remote_handle64_invoke");
    g_img_fastrpc_tbl.h64_close    = (pfn_remote_handle64_close)(uintptr_t)dlsym(h, "remote_handle64_close");
    g_img_fastrpc_tbl.h64_control  = (pfn_remote_handle64_control)(uintptr_t)dlsym(h, "remote_handle64_control");
    g_img_fastrpc_tbl.h_control    = (pfn_remote_handle_control)(uintptr_t)dlsym(h, "remote_handle_control");
    g_img_fastrpc_tbl.sess_control = (pfn_remote_session_control)(uintptr_t)dlsym(h, "remote_session_control");
    g_img_fastrpc_tbl.frpc_mmap    = (pfn_fastrpc_mmap)(uintptr_t)dlsym(h, "fastrpc_mmap");
    g_img_fastrpc_tbl.frpc_munmap  = (pfn_fastrpc_munmap)(uintptr_t)dlsym(h, "fastrpc_munmap");
    g_img_fastrpc_tbl.mem_alloc2   = (pfn_rpcmem_alloc2)(uintptr_t)dlsym(h, "rpcmem_alloc2");
    g_img_fastrpc_tbl.mem_free     = (pfn_rpcmem_free)(uintptr_t)dlsym(h, "rpcmem_free");
    g_img_fastrpc_tbl.mem_to_fd    = (pfn_rpcmem_to_fd)(uintptr_t)dlsym(h, "rpcmem_to_fd");

    if (g_img_fastrpc_tbl.h64_open && g_img_fastrpc_tbl.h64_invoke && g_img_fastrpc_tbl.h64_close &&
        g_img_fastrpc_tbl.h64_control && g_img_fastrpc_tbl.h_control && g_img_fastrpc_tbl.sess_control &&
        g_img_fastrpc_tbl.frpc_mmap && g_img_fastrpc_tbl.frpc_munmap &&
        g_img_fastrpc_tbl.mem_alloc2 && g_img_fastrpc_tbl.mem_free && g_img_fastrpc_tbl.mem_to_fd) {
        g_img_fastrpc_tbl.dl_handle = h;
        g_img_fastrpc_tbl.ready     = true;
    } else {
        dlclose(h);
        g_img_fastrpc_tbl.dl_handle = NULL;
        g_img_fastrpc_tbl.ready     = false;
    }
}

bool q4_img_fastrpc_dl_available(void) {
    pthread_once(&g_img_fastrpc_once, img_fastrpc_dl_load_once);
    return g_img_fastrpc_tbl.ready;
}

int remote_handle64_open(const char *name, remote_handle64 *ph) {
    if (!q4_img_fastrpc_dl_available()) return -1;
    return g_img_fastrpc_tbl.h64_open(name, ph);
}

int remote_handle64_invoke(remote_handle64 h, uint32_t dwScalars, remote_arg *pra) {
    if (!q4_img_fastrpc_dl_available()) return -1;
    return g_img_fastrpc_tbl.h64_invoke(h, dwScalars, pra);
}

int remote_handle64_close(remote_handle64 h) {
    if (!q4_img_fastrpc_dl_available()) return -1;
    return g_img_fastrpc_tbl.h64_close(h);
}

int remote_handle64_control(remote_handle64 h, uint32_t req, void *data, uint32_t datalen) {
    if (!q4_img_fastrpc_dl_available()) return -1;
    return g_img_fastrpc_tbl.h64_control(h, req, data, datalen);
}

int remote_handle_control(uint32_t req, void *data, uint32_t datalen) {
    if (!q4_img_fastrpc_dl_available()) return -1;
    return g_img_fastrpc_tbl.h_control(req, data, datalen);
}

int remote_session_control(uint32_t req, void *data, uint32_t datalen) {
    if (!q4_img_fastrpc_dl_available()) return -1;
    return g_img_fastrpc_tbl.sess_control(req, data, datalen);
}

int fastrpc_mmap(int domain, int fd, void *addr, int offset, size_t length, enum fastrpc_map_flags flags) {
    if (!q4_img_fastrpc_dl_available()) return -1;
    return g_img_fastrpc_tbl.frpc_mmap(domain, fd, addr, offset, length, flags);
}

int fastrpc_munmap(int domain, int fd, void *addr, size_t length) {
    if (!q4_img_fastrpc_dl_available()) return -1;
    return g_img_fastrpc_tbl.frpc_munmap(domain, fd, addr, length);
}

void *rpcmem_alloc2(int heapid, uint32 flags, size_t size) {
    if (!q4_img_fastrpc_dl_available()) return NULL;
    return g_img_fastrpc_tbl.mem_alloc2(heapid, flags, size);
}

void rpcmem_free(void *po) {
    if (!q4_img_fastrpc_dl_available() || !po) return;
    g_img_fastrpc_tbl.mem_free(po);
}

int rpcmem_to_fd(void *po) {
    if (!q4_img_fastrpc_dl_available() || !po) return -1;
    return g_img_fastrpc_tbl.mem_to_fd(po);
}

#else

bool q4_img_fastrpc_dl_available(void) {
    return false;
}

#endif /* Q4_IMG_APK_DLOPEN && __ANDROID__ */

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
