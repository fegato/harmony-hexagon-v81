/*
 * fastrpc_dl.c - Play-Store-compliant runtime dlopen("libcdsprpc.so") FastRPC shim
 *
 * Compiled ONLY in android-jni mode (-DQ4_ANDROID_APK_DLOPEN) for libharmony_engine.so.
 * Eliminates libcdsprpc.so from DT_NEEDED and eliminates RUNPATH/RPATH so the APK
 * passes Android 16 Play Store namespace checks while preserving 0.0% overhead on
 * Qualcomm SM8850 (Hexagon v81) and failing closed cleanly to ARM64 CPU on devices
 * without Qualcomm FastRPC.
 *
 * All 11 FastRPC/rpcmem wrapper symbols are kept non-exported (local) via
 * src/harmony_jni.map so unmodified dsp/build/q4_dsp_stub.c and src/fastrpc_bridge.c
 * bind to them at link time with zero risk of ELF symbol interposition loops.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(Q4_ANDROID_APK_DLOPEN)

#include "remote.h"
#include "rpcmem.h"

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

typedef struct q4_fastrpc_dl_tbl {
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
} q4_fastrpc_dl_tbl_t;

static pthread_once_t      g_fastrpc_once = PTHREAD_ONCE_INIT;
static q4_fastrpc_dl_tbl_t g_fastrpc_tbl;

static void fastrpc_dl_load_once(void) {
    /* Soname-first per Android 16 SP-HAL public.libraries.txt policy; never
     * force /vendor/lib64 unless bare soname resolution fails on older OEMs. */
    void *h = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        h = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (!h) {
        g_fastrpc_tbl.ready = false;
        return;
    }

    g_fastrpc_tbl.h64_open     = (pfn_remote_handle64_open)(uintptr_t)dlsym(h, "remote_handle64_open");
    g_fastrpc_tbl.h64_invoke   = (pfn_remote_handle64_invoke)(uintptr_t)dlsym(h, "remote_handle64_invoke");
    g_fastrpc_tbl.h64_close    = (pfn_remote_handle64_close)(uintptr_t)dlsym(h, "remote_handle64_close");
    g_fastrpc_tbl.h64_control  = (pfn_remote_handle64_control)(uintptr_t)dlsym(h, "remote_handle64_control");
    g_fastrpc_tbl.h_control    = (pfn_remote_handle_control)(uintptr_t)dlsym(h, "remote_handle_control");
    g_fastrpc_tbl.sess_control = (pfn_remote_session_control)(uintptr_t)dlsym(h, "remote_session_control");
    g_fastrpc_tbl.frpc_mmap    = (pfn_fastrpc_mmap)(uintptr_t)dlsym(h, "fastrpc_mmap");
    g_fastrpc_tbl.frpc_munmap  = (pfn_fastrpc_munmap)(uintptr_t)dlsym(h, "fastrpc_munmap");
    g_fastrpc_tbl.mem_alloc2   = (pfn_rpcmem_alloc2)(uintptr_t)dlsym(h, "rpcmem_alloc2");
    g_fastrpc_tbl.mem_free     = (pfn_rpcmem_free)(uintptr_t)dlsym(h, "rpcmem_free");
    g_fastrpc_tbl.mem_to_fd    = (pfn_rpcmem_to_fd)(uintptr_t)dlsym(h, "rpcmem_to_fd");

    if (g_fastrpc_tbl.h64_open && g_fastrpc_tbl.h64_invoke && g_fastrpc_tbl.h64_close &&
        g_fastrpc_tbl.h64_control && g_fastrpc_tbl.h_control && g_fastrpc_tbl.sess_control &&
        g_fastrpc_tbl.frpc_mmap && g_fastrpc_tbl.frpc_munmap &&
        g_fastrpc_tbl.mem_alloc2 && g_fastrpc_tbl.mem_free && g_fastrpc_tbl.mem_to_fd) {
        g_fastrpc_tbl.dl_handle = h;
        g_fastrpc_tbl.ready     = true;
    } else {
        dlclose(h);
        g_fastrpc_tbl.dl_handle = NULL;
        g_fastrpc_tbl.ready     = false;
    }
}

bool q4_fastrpc_dl_available(void) {
    pthread_once(&g_fastrpc_once, fastrpc_dl_load_once);
    return g_fastrpc_tbl.ready;
}

int remote_handle64_open(const char *name, remote_handle64 *ph) {
    if (!q4_fastrpc_dl_available()) return -1;
    return g_fastrpc_tbl.h64_open(name, ph);
}

int remote_handle64_invoke(remote_handle64 h, uint32_t dwScalars, remote_arg *pra) {
    if (!q4_fastrpc_dl_available()) return -1;
    return g_fastrpc_tbl.h64_invoke(h, dwScalars, pra);
}

int remote_handle64_close(remote_handle64 h) {
    if (!q4_fastrpc_dl_available()) return -1;
    return g_fastrpc_tbl.h64_close(h);
}

int remote_handle64_control(remote_handle64 h, uint32_t req, void *data, uint32_t datalen) {
    if (!q4_fastrpc_dl_available()) return -1;
    return g_fastrpc_tbl.h64_control(h, req, data, datalen);
}

int remote_handle_control(uint32_t req, void *data, uint32_t datalen) {
    if (!q4_fastrpc_dl_available()) return -1;
    return g_fastrpc_tbl.h_control(req, data, datalen);
}

int remote_session_control(uint32_t req, void *data, uint32_t datalen) {
    if (!q4_fastrpc_dl_available()) return -1;
    return g_fastrpc_tbl.sess_control(req, data, datalen);
}

int fastrpc_mmap(int domain, int fd, void *addr, int offset, size_t length, enum fastrpc_map_flags flags) {
    if (!q4_fastrpc_dl_available()) return -1;
    return g_fastrpc_tbl.frpc_mmap(domain, fd, addr, offset, length, flags);
}

int fastrpc_munmap(int domain, int fd, void *addr, size_t length) {
    if (!q4_fastrpc_dl_available()) return -1;
    return g_fastrpc_tbl.frpc_munmap(domain, fd, addr, length);
}

void *rpcmem_alloc2(int heapid, uint32 flags, size_t size) {
    if (!q4_fastrpc_dl_available()) return NULL;
    return g_fastrpc_tbl.mem_alloc2(heapid, flags, size);
}

void rpcmem_free(void *po) {
    if (!q4_fastrpc_dl_available() || !po) return;
    g_fastrpc_tbl.mem_free(po);
}

int rpcmem_to_fd(void *po) {
    if (!q4_fastrpc_dl_available() || !po) return -1;
    return g_fastrpc_tbl.mem_to_fd(po);
}

#endif /* Q4_ANDROID_APK_DLOPEN */
