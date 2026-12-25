/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_fastrpc.c — Hexagon v81/v79 FastRPC Bridge for Image Engine
 *
 * Binds libq4_img_skel.so (v81) / libq4_img_skel_v79.so (v79) via
 * dsp_img/build/q4_img_dsp_stub.c + runtime dlopen("libcdsprpc.so"),
 * manages rpcmem dma40 (v81) / pinned 32-bit T1 (v79) buffers, and provides
 * a clean CPU-reference fallback when cDSP hardware is unavailable.
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#if defined(__has_include)
#  if __has_include(<linux/dma-buf.h>)
#    include <linux/dma-buf.h>
#    define Q4_IMG_HAVE_DMABUF_IOCTL 1
#  endif
#endif

#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
#include "remote.h"
#include "rpcmem.h"
#include "q4_img_dsp.h"

#ifndef FASTRPC_MAP_FD_EXTENDED
#  define FASTRPC_MAP_FD_EXTENDED 17
#endif
#ifndef FASTRPC_MAP_FD_DELAYED_EXTENDED
#  define FASTRPC_MAP_FD_DELAYED_EXTENDED 18
#endif
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

typedef struct rpc_scratch_slot {
    void    *host_ptr;
    int32_t  fd;
    uint64_t dsp_va;
    size_t   cap_bytes;
    bool     is_va40;
} rpc_scratch_slot_t;

struct q4_img_fastrpc {
    q4_img_dsp_caps_t  caps;
    rpc_scratch_slot_t scratch[2];
    _Atomic bool       vtcm_yielded;
    uint32_t           pre_yield_vtcm_bytes;
    _Atomic uint32_t   preempt_flags;
    uint64_t           preempt_ctrl_va;
    void              *preempt_buf_host;
    int32_t            preempt_buf_fd;
    uint64_t           preempt_buf_va;
    size_t             preempt_buf_cap;
    bool               preempt_buf_va40;
    _Atomic uint32_t  *preempt_ctrl_host_ptr;
#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
    remote_handle64    handle;
    bool               handle_open;
#endif
};

static void preempt_ctrl_word_store(q4_img_fastrpc_t *rpc, uint32_t val) {
    if (!rpc || !rpc->preempt_ctrl_host_ptr) return;
    atomic_store_explicit(rpc->preempt_ctrl_host_ptr, val, memory_order_release);
    if (rpc->preempt_buf_fd >= 0) {
        q4_img_fastrpc_sync_dmabuf_write(rpc->preempt_buf_fd);
    }
}

static uint32_t preempt_effective_flags(const q4_img_fastrpc_t *rpc) {
    if (!rpc) return 0u;
    uint32_t f = atomic_load_explicit(&rpc->preempt_flags, memory_order_acquire);
    if (rpc->preempt_ctrl_host_ptr) {
        f |= atomic_load_explicit(rpc->preempt_ctrl_host_ptr, memory_order_acquire);
    }
    return f;
}

static uint32_t mark_host_vtcm_yielded(q4_img_fastrpc_t *rpc) {
    if (!rpc) return 0u;
    uint32_t released = 0u;
    if (!atomic_exchange_explicit(&rpc->vtcm_yielded, true, memory_order_acq_rel)) {
        released = rpc->caps.vtcm_locked_bytes;
        if (released > 0u) {
            rpc->pre_yield_vtcm_bytes = released;
        }
    }
    rpc->caps.vtcm_yielded      = true;
    rpc->caps.vtcm_locked_bytes = 0u;
    return released;
}

static pthread_mutex_t g_dsp_path_mu       = PTHREAD_MUTEX_INITIALIZER;
static pthread_once_t  g_dsp_path_once     = PTHREAD_ONCE_INIT;
static const char     *g_dsp_path_init_dir = NULL;

static bool dsp_path_list_contains(const char *list, const char *entry) {
    if (!list || !list[0] || !entry || !entry[0]) return false;
    const size_t elen = strlen(entry);
    const char *p = list;
    while (*p) {
        const char *sep = strchr(p, ';');
        const size_t tlen = sep ? (size_t)(sep - p) : strlen(p);
        if (tlen == elen && memcmp(p, entry, elen) == 0) return true;
        if (!sep) break;
        p = sep + 1;
    }
    return false;
}

static void dsp_path_append_unique(char *buf, size_t cap, const char *entry) {
    if (!buf || cap == 0u || !entry || !entry[0]) return;
    if (dsp_path_list_contains(buf, entry)) return;
    const size_t cur_len = strlen(buf);
    const size_t ent_len = strlen(entry);
    const size_t need = cur_len + (cur_len > 0u ? 1u : 0u) + ent_len + 1u;
    if (need > cap) return;
    if (cur_len > 0u) {
        buf[cur_len] = ';';
        memcpy(buf + cur_len + 1u, entry, ent_len + 1u);
    } else {
        memcpy(buf, entry, ent_len + 1u);
    }
}

static void dsp_path_update_var(const char *var_name, const char *dsp_lib_dir) {
    static const char *const k_sys[3] = {
        "/vendor/dsp/cdsp",
        "/vendor/lib/rfsa/adsp",
        "/system/lib/rfsa/adsp"
    };
    char buf[2048];
    buf[0] = '\0';
    if (dsp_lib_dir && dsp_lib_dir[0]) {
        dsp_path_append_unique(buf, sizeof(buf), dsp_lib_dir);
    }
    const char *existing = getenv(var_name);
    if (existing && existing[0]) {
        const char *p = existing;
        while (*p) {
            const char *sep = strchr(p, ';');
            const size_t tlen = sep ? (size_t)(sep - p) : strlen(p);
            if (tlen > 0u && tlen < 512u) {
                char tok[512];
                memcpy(tok, p, tlen);
                tok[tlen] = '\0';
                dsp_path_append_unique(buf, sizeof(buf), tok);
            }
            if (!sep) break;
            p = sep + 1;
        }
    }
    for (size_t i = 0u; i < 3u; i++) {
        dsp_path_append_unique(buf, sizeof(buf), k_sys[i]);
    }
    if (buf[0]) {
        (void)setenv(var_name, buf, 1);
    }
}

static void configure_img_dsp_paths_once(void) {
    dsp_path_update_var("ADSP_LIBRARY_PATH", g_dsp_path_init_dir);
    dsp_path_update_var("CDSP_LIBRARY_PATH", g_dsp_path_init_dir);
}

static void configure_img_dsp_paths(const char *dsp_lib_dir) {
    pthread_mutex_lock(&g_dsp_path_mu);
    g_dsp_path_init_dir = dsp_lib_dir;
    pthread_once(&g_dsp_path_once, configure_img_dsp_paths_once);
    g_dsp_path_init_dir = NULL;
    pthread_mutex_unlock(&g_dsp_path_mu);
}

q4_img_fastrpc_t *q4_img_fastrpc_open(const char *dsp_lib_dir, q4_img_dsp_caps_t *out_caps) {
    q4_img_fastrpc_t *rpc = (q4_img_fastrpc_t *)calloc(1u, sizeof(*rpc));
    if (!rpc) return NULL;
    rpc->scratch[0].fd = -1;
    rpc->scratch[1].fd = -1;
    rpc->preempt_buf_fd = -1;
    atomic_init(&rpc->vtcm_yielded, false);
    atomic_init(&rpc->preempt_flags, 0u);
    snprintf(rpc->caps.backend_name, sizeof(rpc->caps.backend_name), "cpu-ref");

#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
    if (q4_img_fastrpc_dl_available()) {
        configure_img_dsp_paths(dsp_lib_dir);

        /* Enable unsigned PD on CDSP_DOMAIN_ID (verified Android 16 recipe) */
        struct remote_rpc_control_unsigned_module um;
        memset(&um, 0, sizeof(um));
        um.domain = CDSP_DOMAIN_ID;
        um.enable = 1;
        (void)remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));

        static const char *const k_uris[3] = {
            "file:///libq4_img_skel.so?q4_img_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp",
            "file:///libq4_img_skel_v79.so?q4_img_dsp_skel_handle_invoke&_modver=1.0&_dom=cdsp",
            q4_img_dsp_URI "&_dom=cdsp"
        };
        for (size_t i = 0u; i < 3u; i++) {
            remote_handle64 h = (remote_handle64)-1;
            if (q4_img_dsp_open(k_uris[i], &h) == 0 && h != (remote_handle64)-1) {
                uint32 abi = 0u, arch = 0u, hwt = 0u, hvx = 0u, hmx = 0u, vtcm = 0u, clk = 0u;
                int32  prc = 0, hrc = 0;
                if (q4_img_dsp_get_caps(h, &abi, &arch, &hwt, &hvx, &hmx, &vtcm, &clk, &prc, &hrc) == 0) {
                    rpc->handle                 = h;
                    rpc->handle_open            = true;
                    rpc->caps.dsp_active        = true;
                    rpc->caps.abi_version       = abi;
                    rpc->caps.arch_rev          = arch;
                    rpc->caps.hw_threads        = hwt;
                    rpc->caps.hvx_128b_units    = hvx;
                    rpc->caps.hmx_units         = hmx;
                    rpc->caps.vtcm_locked_bytes = vtcm;
                    rpc->pre_yield_vtcm_bytes   = vtcm;
                    rpc->caps.core_clk_mhz      = clk;
                    rpc->caps.dma40_supported   = (arch >= 0x81u);
                    snprintf(rpc->caps.backend_name, sizeof(rpc->caps.backend_name),
                             (arch >= 0x81u) ? "hexagon-v81" : "hexagon-v79");
#ifdef DSPRPC_CONTROL_LATENCY
                    /* FastRPC low-latency QoS (NG-HW-16): RPC_POLL_QOS(3, 1000 us) cuts RTT
                     * 93.7 -> 56.0 us (-40%); hard-clamped <= 5000 us (never pass 10000 us!). */
                    {
                        struct remote_rpc_control_latency lc;
                        memset(&lc, 0, sizeof(lc));
                        lc.enable  = 3u;     /* RPC_POLL_QOS */
                        lc.latency = 1000u;  /* 1 ms poll window */
                        int qrc = remote_handle64_control(h, DSPRPC_CONTROL_LATENCY, &lc, sizeof(lc));
                        if (qrc != 0) {
                            (void)remote_handle_control(DSPRPC_CONTROL_LATENCY, &lc, sizeof(lc));
                        }
                    }
#endif
#if defined(Q4_IMG_HAVE_DSP_PREEMPT)
                    /* Bind a 4 KiB 32-bit T1 DMA-BUF preemption control word for zero-RPC
                     * mid-block cancel signaling; gracefully fall back if an older skel lacks v2.1. */
                    {
                        void    *p_hp   = NULL;
                        int32_t  p_fd   = -1;
                        uint64_t p_va   = 0ULL;
                        bool     p_va40 = false;
                        int32    pst    = -1;
                        uint32   pprev  = 0u;
                        if (q4_img_fastrpc_alloc_buf(rpc, 4096u, false,
                                                     &p_hp, &p_fd, &p_va, &p_va40) == Q4_IMG_OK &&
                            p_hp && p_fd >= 0 && p_va != 0ULL &&
                            (p_va >> 32) == 0ULL && (p_va & 3ULL) == 0ULL) {
                            memset(p_hp, 0, 64u);
                            q4_img_fastrpc_sync_dmabuf_write(p_fd);
                            if (q4_img_dsp_set_preempt_ctrl(rpc->handle, (uint64)p_va, 0u,
                                                            &pst, &pprev) == 0 && pst == 0) {
                                rpc->preempt_buf_host      = p_hp;
                                rpc->preempt_buf_fd        = p_fd;
                                rpc->preempt_buf_va        = p_va;
                                rpc->preempt_buf_cap       = 4096u;
                                rpc->preempt_buf_va40      = p_va40;
                                rpc->preempt_ctrl_host_ptr = (_Atomic uint32_t *)p_hp;
                                rpc->preempt_ctrl_va       = p_va;
                                rpc->caps.preempt_supported = true;
                            } else {
                                q4_img_fastrpc_free_buf(rpc, p_hp, p_fd, 4096u, p_va40);
                            }
                        } else {
                            if (p_hp) {
                                q4_img_fastrpc_free_buf(rpc, p_hp, p_fd, 4096u, p_va40);
                            }
                            if (q4_img_dsp_set_preempt_ctrl(rpc->handle, 0ULL, 0u,
                                                            &pst, &pprev) == 0 && pst == 0) {
                                rpc->caps.preempt_supported = true;
                            }
                        }
                    }
#endif
                    break;
                }
                (void)q4_img_dsp_close(h);
            }
        }
    }
#else
    (void)dsp_lib_dir;
    (void)configure_img_dsp_paths;
#endif

    if (out_caps) *out_caps = rpc->caps;
    return rpc;
}

void q4_img_fastrpc_close(q4_img_fastrpc_t *rpc) {
    if (!rpc) return;
#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB) && defined(Q4_IMG_HAVE_DSP_PREEMPT)
    if (rpc->handle_open && rpc->caps.preempt_supported) {
        int32  st   = 0;
        uint32 prev = 0u;
        (void)q4_img_dsp_set_preempt_ctrl(rpc->handle, 0ULL, 0u, &st, &prev);
    }
#endif
    if (rpc->preempt_buf_host) {
        rpc->preempt_ctrl_host_ptr = NULL;
        rpc->preempt_ctrl_va       = 0ULL;
        q4_img_fastrpc_free_buf(rpc, rpc->preempt_buf_host, rpc->preempt_buf_fd,
                                rpc->preempt_buf_cap, rpc->preempt_buf_va40);
        rpc->preempt_buf_host = NULL;
        rpc->preempt_buf_fd   = -1;
        rpc->preempt_buf_va   = 0ULL;
        rpc->preempt_buf_cap  = 0u;
        rpc->preempt_buf_va40 = false;
    }
    q4_img_fastrpc_release_scratch(rpc);
#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
    if (rpc->handle_open) {
        (void)q4_img_dsp_close(rpc->handle);
        rpc->handle_open = false;
    }
#endif
    free(rpc);
}

void q4_img_fastrpc_get_caps(const q4_img_fastrpc_t *rpc, q4_img_dsp_caps_t *out_caps) {
    if (!out_caps) return;
    memset(out_caps, 0, sizeof(*out_caps));
    if (!rpc) {
        snprintf(out_caps->backend_name, sizeof(out_caps->backend_name), "cpu-ref");
        return;
    }
    *out_caps = rpc->caps;
    out_caps->vtcm_yielded = atomic_load_explicit(&rpc->vtcm_yielded, memory_order_acquire);
    if (out_caps->vtcm_yielded) {
        out_caps->vtcm_locked_bytes = 0u;
    }
}

int q4_img_fastrpc_alloc_buf(q4_img_fastrpc_t *rpc,
                             size_t bytes,
                             bool prefer_va40,
                             void **out_host_ptr,
                             int32_t *out_fd,
                             uint64_t *out_dsp_va,
                             bool *out_is_va40) {
    if (out_host_ptr) *out_host_ptr = NULL;
    if (out_fd)       *out_fd       = -1;
    if (out_dsp_va)   *out_dsp_va   = 0ULL;
    if (out_is_va40)  *out_is_va40  = false;
    if (!out_host_ptr || bytes == 0u) return Q4_IMG_ERR_ARG;

    const size_t aligned = (bytes + 4095u) & ~((size_t)4095u);

#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
    if (rpc && rpc->handle_open && q4_img_fastrpc_dl_available()) {
#ifdef RPCMEM_FLAG_CACHED
        const uint32 rflags = RPCMEM_FLAG_CACHED;
#else
        const uint32 rflags = RPCMEM_DEFAULT_FLAGS;
#endif
        void *ptr = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, rflags, aligned);
        if (ptr) {
            int fd = rpcmem_to_fd(ptr);
            if (fd >= 0) {
                bool mapped = false;
                bool used40 = false;
                if (prefer_va40 && rpc->caps.dma40_supported) {
                    if (fastrpc_mmap(CDSP_DOMAIN_ID, fd, ptr, 0, aligned,
                                     (enum fastrpc_map_flags)FASTRPC_MAP_FD_EXTENDED) == 0 ||
                        fastrpc_mmap(CDSP_DOMAIN_ID, fd, ptr, 0, aligned,
                                     (enum fastrpc_map_flags)FASTRPC_MAP_FD_DELAYED_EXTENDED) == 0) {
                        mapped = true;
                        used40 = true;
                    }
                }
                if (!mapped) {
                    if (fastrpc_mmap(CDSP_DOMAIN_ID, fd, ptr, 0, aligned, FASTRPC_MAP_FD) == 0) {
                        mapped = true;
                        used40 = false;
                    }
                }
                if (mapped) {
                    int32  mrc = -1;
                    uint64 dva = 0ULL, dpa = 0ULL;
                    if (q4_img_dsp_map_fd_va(rpc->handle, (int32)fd, &mrc, &dva, &dpa) == 0 &&
                        mrc == 0 && dva != 0ULL) {
                        *out_host_ptr = ptr;
                        if (out_fd)      *out_fd      = (int32_t)fd;
                        if (out_dsp_va)  *out_dsp_va  = (uint64_t)dva;
                        if (out_is_va40) *out_is_va40 = used40;
                        return Q4_IMG_OK;
                    }
                    (void)fastrpc_munmap(CDSP_DOMAIN_ID, fd, ptr, aligned);
                }
            }
            rpcmem_free(ptr);
        }
    }
#else
    (void)rpc;
    (void)prefer_va40;
#endif

    void *hp = NULL;
    if (posix_memalign(&hp, 4096u, aligned) != 0 || !hp) return Q4_IMG_ERR_OOM;
    *out_host_ptr = hp;
    return Q4_IMG_OK;
}

int q4_img_fastrpc_alloc_host_dmabuf(q4_img_fastrpc_t *rpc,
                                     size_t bytes,
                                     void **out_host_ptr,
                                     int32_t *out_fd) {
    if (out_host_ptr) *out_host_ptr = NULL;
    if (out_fd)       *out_fd       = -1;
    if (!out_host_ptr || bytes == 0u) return Q4_IMG_ERR_ARG;

    const size_t aligned = (bytes + 4095u) & ~((size_t)4095u);
#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
    if (rpc && rpc->handle_open && q4_img_fastrpc_dl_available()) {
#ifdef RPCMEM_FLAG_CACHED
        const uint32 rflags = RPCMEM_FLAG_CACHED;
#else
        const uint32 rflags = RPCMEM_DEFAULT_FLAGS;
#endif
        void *ptr = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, rflags, aligned);
        if (!ptr) return Q4_IMG_ERR_OOM;
        int fd = rpcmem_to_fd(ptr);
        if (fd < 0) {
            rpcmem_free(ptr);
            return Q4_IMG_ERR_DSP;
        }
        *out_host_ptr = ptr;
        if (out_fd) *out_fd = (int32_t)fd;
        return Q4_IMG_OK;
    }
#else
    (void)rpc;
    (void)aligned;
#endif
    return Q4_IMG_ERR_DSP;
}

int q4_img_fastrpc_map_dmabuf(q4_img_fastrpc_t *rpc,
                              void *host_ptr,
                              int32_t fd,
                              size_t bytes,
                              bool prefer_va40,
                              uint64_t *out_dsp_va,
                              bool *out_is_va40) {
    if (out_dsp_va)  *out_dsp_va  = 0ULL;
    if (out_is_va40) *out_is_va40 = false;
    if (!rpc || !host_ptr || fd < 0 || bytes == 0u) return Q4_IMG_ERR_ARG;

    const size_t aligned = (bytes + 4095u) & ~((size_t)4095u);
#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
    if (rpc->handle_open && q4_img_fastrpc_dl_available()) {
        bool mapped = false;
        bool used40 = false;
        if (prefer_va40 && rpc->caps.dma40_supported) {
            if (fastrpc_mmap(CDSP_DOMAIN_ID, (int)fd, host_ptr, 0, aligned,
                             (enum fastrpc_map_flags)FASTRPC_MAP_FD_EXTENDED) == 0 ||
                fastrpc_mmap(CDSP_DOMAIN_ID, (int)fd, host_ptr, 0, aligned,
                             (enum fastrpc_map_flags)FASTRPC_MAP_FD_DELAYED_EXTENDED) == 0) {
                mapped = true;
                used40 = true;
            }
        }
        if (!mapped) {
            if (fastrpc_mmap(CDSP_DOMAIN_ID, (int)fd, host_ptr, 0, aligned, FASTRPC_MAP_FD) == 0) {
                mapped = true;
                used40 = false;
            }
        }
        if (mapped) {
            int32  mrc = -1;
            uint64 dva = 0ULL, dpa = 0ULL;
            if (q4_img_dsp_map_fd_va(rpc->handle, (int32)fd, &mrc, &dva, &dpa) == 0 &&
                mrc == 0 && dva != 0ULL) {
                if (out_dsp_va)  *out_dsp_va  = (uint64_t)dva;
                if (out_is_va40) *out_is_va40 = used40;
                return Q4_IMG_OK;
            }
            (void)fastrpc_munmap(CDSP_DOMAIN_ID, (int)fd, host_ptr, aligned);
        }
    }
#else
    (void)aligned;
    (void)prefer_va40;
#endif
    return Q4_IMG_ERR_DSP;
}

void q4_img_fastrpc_free_host_dmabuf(q4_img_fastrpc_t *rpc,
                                     void *host_ptr,
                                     int32_t fd) {
    (void)rpc;
    (void)fd;
    if (!host_ptr) return;
#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
    if (fd >= 0 && q4_img_fastrpc_dl_available()) {
        rpcmem_free(host_ptr);
        return;
    }
#endif
    free(host_ptr);
}

void q4_img_fastrpc_sync_dmabuf_write(int32_t fd) {
#if defined(Q4_IMG_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    if (fd >= 0) {
        struct dma_buf_sync s;
        s.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE;
        while (ioctl((int)fd, DMA_BUF_IOCTL_SYNC, &s) < 0 && errno == EINTR) {}
        s.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
        while (ioctl((int)fd, DMA_BUF_IOCTL_SYNC, &s) < 0 && errno == EINTR) {}
    }
#else
    (void)fd;
#endif
}

void q4_img_fastrpc_free_buf(q4_img_fastrpc_t *rpc,
                             void *host_ptr,
                             int32_t fd,
                             size_t bytes,
                             bool is_va40) {
    (void)is_va40;
    if (!host_ptr) return;
#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
    if (rpc && fd >= 0 && q4_img_fastrpc_dl_available()) {
        const size_t aligned = (bytes + 4095u) & ~((size_t)4095u);
        if (rpc->handle_open) {
            int32 urc = 0;
            (void)q4_img_dsp_unmap_fd_va(rpc->handle, (int32)fd, &urc);
        }
        (void)fastrpc_munmap(CDSP_DOMAIN_ID, fd, host_ptr, aligned);
        rpcmem_free(host_ptr);
        return;
    }
#else
    (void)rpc;
    (void)fd;
    (void)bytes;
#endif
    free(host_ptr);
}

int q4_img_fastrpc_get_scratch(q4_img_fastrpc_t *rpc,
                               int slot,
                               size_t min_bytes,
                               bool prefer_va40,
                               void **out_host_ptr,
                               uint64_t *out_dsp_va,
                               bool *out_is_va40) {
    if (out_host_ptr) *out_host_ptr = NULL;
    if (out_dsp_va)   *out_dsp_va   = 0ULL;
    if (out_is_va40)  *out_is_va40  = false;
    if (!rpc || (slot != 0 && slot != 1) || min_bytes == 0u || !out_host_ptr) {
        return Q4_IMG_ERR_ARG;
    }

    const size_t aligned = (min_bytes + 4095u) & ~((size_t)4095u);
    rpc_scratch_slot_t *s = &rpc->scratch[slot];
    /* Reuse existing mapped DMA-BUF when capacity and VA class match */
    if (s->host_ptr && s->cap_bytes >= aligned && (!s->is_va40 || prefer_va40)) {
        *out_host_ptr = s->host_ptr;
        if (out_dsp_va)  *out_dsp_va  = s->dsp_va;
        if (out_is_va40) *out_is_va40 = s->is_va40;
        return Q4_IMG_OK;
    }

    if (s->host_ptr) {
        q4_img_fastrpc_free_buf(rpc, s->host_ptr, s->fd, s->cap_bytes, s->is_va40);
        s->host_ptr  = NULL;
        s->fd        = -1;
        s->dsp_va    = 0ULL;
        s->cap_bytes = 0u;
        s->is_va40   = false;
    }

    void *hp = NULL;
    int32_t fd = -1;
    uint64_t va = 0ULL;
    bool is40 = false;
    int rc = q4_img_fastrpc_alloc_buf(rpc, aligned, prefer_va40, &hp, &fd, &va, &is40);
    if (rc != Q4_IMG_OK || !hp) return (rc != Q4_IMG_OK) ? rc : Q4_IMG_ERR_OOM;

    s->host_ptr  = hp;
    s->fd        = fd;
    s->dsp_va    = va;
    s->cap_bytes = aligned;
    s->is_va40   = is40;
    *out_host_ptr = hp;
    if (out_dsp_va)  *out_dsp_va  = va;
    if (out_is_va40) *out_is_va40 = is40;
    return Q4_IMG_OK;
}

void q4_img_fastrpc_release_scratch(q4_img_fastrpc_t *rpc) {
    if (!rpc) return;
    for (int i = 0; i < 2; i++) {
        rpc_scratch_slot_t *s = &rpc->scratch[i];
        if (s->host_ptr) {
            q4_img_fastrpc_free_buf(rpc, s->host_ptr, s->fd, s->cap_bytes, s->is_va40);
            s->host_ptr  = NULL;
            s->fd        = -1;
            s->dsp_va    = 0ULL;
            s->cap_bytes = 0u;
            s->is_va40   = false;
        }
    }
}

/* =========================================================================
 * v2.1 Step-Boundary VTCM Yield / Resume & Zero-Overhead Preemption Control
 * ========================================================================= */

int q4_img_fastrpc_yield_vtcm(q4_img_fastrpc_t *rpc,
                              uint32_t flags,
                              uint32_t *out_released_bytes) {
    if (out_released_bytes) *out_released_bytes = 0u;
    if (!rpc) return Q4_IMG_ERR_ARG;

#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
    if (rpc->handle_open) {
#if defined(Q4_IMG_HAVE_DSP_PREEMPT)
        if (!rpc->caps.preempt_supported) return Q4_IMG_ERR_DSP;
        int32  st  = -1;
        uint32 rel = 0u;
        AEEResult r = q4_img_dsp_yield_vtcm(rpc->handle, (uint32)flags, &st, &rel);
        if (r != 0 || st != 0) return Q4_IMG_ERR_DSP;
        if ((flags & Q4_IMG_YIELD_FLAG_FORCE_CANCEL) != 0u) {
            uint32_t f = atomic_fetch_or_explicit(&rpc->preempt_flags,
                                                  Q4_IMG_PREEMPT_CANCEL,
                                                  memory_order_acq_rel) |
                         Q4_IMG_PREEMPT_CANCEL;
            preempt_ctrl_word_store(rpc, f);
        }
        (void)mark_host_vtcm_yielded(rpc);
        if (out_released_bytes) *out_released_bytes = (uint32_t)rel;
        return Q4_IMG_OK;
#else
        return Q4_IMG_ERR_DSP;
#endif
    }
#endif

    if ((flags & Q4_IMG_YIELD_FLAG_FORCE_CANCEL) != 0u) {
        uint32_t f = atomic_fetch_or_explicit(&rpc->preempt_flags,
                                              Q4_IMG_PREEMPT_CANCEL,
                                              memory_order_acq_rel) |
                     Q4_IMG_PREEMPT_CANCEL;
        preempt_ctrl_word_store(rpc, f);
    }
    uint32_t released = mark_host_vtcm_yielded(rpc);
    if (out_released_bytes) *out_released_bytes = released;
    return Q4_IMG_OK;
}

int q4_img_fastrpc_resume_vtcm(q4_img_fastrpc_t *rpc,
                               uint32_t flags,
                               uint32_t *out_locked_bytes,
                               int32_t *out_hmx_lock_rc) {
    if (out_locked_bytes) *out_locked_bytes = 0u;
    if (out_hmx_lock_rc)  *out_hmx_lock_rc  = 0;
    if (!rpc) return Q4_IMG_ERR_ARG;

#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
    if (rpc->handle_open) {
#if defined(Q4_IMG_HAVE_DSP_PREEMPT)
        if (!rpc->caps.preempt_supported) return Q4_IMG_ERR_DSP;
        int32  st     = -1;
        uint32 locked = 0u;
        int32  hrc    = 0;
        AEEResult r = q4_img_dsp_resume_vtcm(rpc->handle, (uint32)flags, &st, &locked, &hrc);
        if (out_locked_bytes) *out_locked_bytes = (uint32_t)locked;
        if (out_hmx_lock_rc)  *out_hmx_lock_rc  = (int32_t)hrc;
        if (r != 0 || st != 0) {
            /* Fail-closed: remain yielded until a subsequent resume succeeds. */
            atomic_store_explicit(&rpc->vtcm_yielded, true, memory_order_release);
            rpc->caps.vtcm_yielded      = true;
            rpc->caps.vtcm_locked_bytes = 0u;
            return Q4_IMG_ERR_DSP;
        }
        uint32_t f = atomic_load_explicit(&rpc->preempt_flags, memory_order_acquire);
        f &= ~(Q4_IMG_PREEMPT_CANCEL | Q4_IMG_PREEMPT_AUTO_YIELD);
        atomic_store_explicit(&rpc->preempt_flags, f, memory_order_release);
        preempt_ctrl_word_store(rpc, f);
        atomic_store_explicit(&rpc->vtcm_yielded, false, memory_order_release);
        rpc->caps.vtcm_yielded      = false;
        rpc->caps.vtcm_locked_bytes = (uint32_t)locked;
        rpc->pre_yield_vtcm_bytes   = (uint32_t)locked;
        return Q4_IMG_OK;
#else
        (void)flags;
        return Q4_IMG_ERR_DSP;
#endif
    }
#else
    (void)flags;
#endif

    uint32_t f = atomic_load_explicit(&rpc->preempt_flags, memory_order_acquire);
    f &= ~(Q4_IMG_PREEMPT_CANCEL | Q4_IMG_PREEMPT_AUTO_YIELD);
    atomic_store_explicit(&rpc->preempt_flags, f, memory_order_release);
    preempt_ctrl_word_store(rpc, f);
    atomic_store_explicit(&rpc->vtcm_yielded, false, memory_order_release);
    rpc->caps.vtcm_yielded      = false;
    rpc->caps.vtcm_locked_bytes = rpc->pre_yield_vtcm_bytes;
    if (out_locked_bytes) *out_locked_bytes = rpc->caps.vtcm_locked_bytes;
    if (out_hmx_lock_rc)  *out_hmx_lock_rc  = 0;
    return Q4_IMG_OK;
}

int q4_img_fastrpc_set_preempt_ctrl(q4_img_fastrpc_t *rpc,
                                    uint64_t ctrl_va,
                                    uint32_t ctrl_flags,
                                    uint32_t *out_prev_flags) {
    if (out_prev_flags) *out_prev_flags = 0u;
    if (!rpc) return Q4_IMG_ERR_ARG;

    const bool keep_va = ((ctrl_flags & Q4_IMG_PREEMPT_KEEP_CTRL_VA) != 0u);
    if (!keep_va && ctrl_va != 0ULL &&
        (((ctrl_va >> 32) != 0ULL) || ((ctrl_va & 3ULL) != 0ULL))) {
        if (out_prev_flags) {
            *out_prev_flags = atomic_load_explicit(&rpc->preempt_flags, memory_order_acquire);
        }
        return Q4_IMG_ERR_ARG;
    }

    const uint32_t clean_flags = ctrl_flags & ~Q4_IMG_PREEMPT_KEEP_CTRL_VA;

#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
    if (rpc->handle_open) {
#if defined(Q4_IMG_HAVE_DSP_PREEMPT)
        if (!rpc->caps.preempt_supported) return Q4_IMG_ERR_DSP;
        if (rpc->preempt_ctrl_host_ptr &&
            (keep_va ? (rpc->preempt_ctrl_va == rpc->preempt_buf_va)
                     : (ctrl_va == rpc->preempt_buf_va))) {
            preempt_ctrl_word_store(rpc, clean_flags);
        }
        int32  st   = -1;
        uint32 prev = 0u;
        AEEResult r = q4_img_dsp_set_preempt_ctrl(rpc->handle, (uint64)ctrl_va,
                                                  (uint32)ctrl_flags, &st, &prev);
        if (out_prev_flags) *out_prev_flags = (uint32_t)prev;
        if (r != 0 || st != 0) {
            return (r == 0 && st == -1) ? Q4_IMG_ERR_ARG : Q4_IMG_ERR_DSP;
        }
        if (!keep_va) rpc->preempt_ctrl_va = ctrl_va;
        atomic_store_explicit(&rpc->preempt_flags, clean_flags, memory_order_release);
        return Q4_IMG_OK;
#else
        return Q4_IMG_ERR_DSP;
#endif
    }
#endif

    uint32_t prev = atomic_exchange_explicit(&rpc->preempt_flags, clean_flags,
                                             memory_order_acq_rel);
    if (!keep_va) rpc->preempt_ctrl_va = ctrl_va;
    if (rpc->preempt_ctrl_host_ptr && rpc->preempt_ctrl_va == rpc->preempt_buf_va) {
        preempt_ctrl_word_store(rpc, clean_flags);
    }
    if (out_prev_flags) *out_prev_flags = prev;
    return Q4_IMG_OK;
}

bool q4_img_fastrpc_is_yielded(const q4_img_fastrpc_t *rpc) {
    return rpc ? atomic_load_explicit(&rpc->vtcm_yielded, memory_order_acquire) : false;
}

bool q4_img_fastrpc_is_preempt_requested(const q4_img_fastrpc_t *rpc) {
    return (preempt_effective_flags(rpc) & Q4_IMG_PREEMPT_CANCEL) != 0u;
}

bool q4_img_fastrpc_auto_yield_requested(const q4_img_fastrpc_t *rpc) {
    return (preempt_effective_flags(rpc) & Q4_IMG_PREEMPT_AUTO_YIELD) != 0u;
}

uint64_t q4_img_fastrpc_get_preempt_ctrl_va(const q4_img_fastrpc_t *rpc) {
    return rpc ? rpc->preempt_ctrl_va : 0ULL;
}

int q4_img_fastrpc_request_preempt(q4_img_fastrpc_t *rpc, bool auto_yield) {
    if (!rpc) return Q4_IMG_ERR_ARG;
    const uint32_t flags = Q4_IMG_PREEMPT_CANCEL |
                           (auto_yield ? Q4_IMG_PREEMPT_AUTO_YIELD : 0u);
    atomic_store_explicit(&rpc->preempt_flags, flags, memory_order_release);
    if (rpc->preempt_ctrl_host_ptr && rpc->preempt_ctrl_va == rpc->preempt_buf_va) {
        /* Zero-RPC lockless wakeup: safe to call while a DSP compute RPC is in flight. */
        preempt_ctrl_word_store(rpc, flags);
        return Q4_IMG_OK;
    }
#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB) && defined(Q4_IMG_HAVE_DSP_PREEMPT)
    if (rpc->handle_open && rpc->caps.preempt_supported) {
        int32  st   = -1;
        uint32 prev = 0u;
        AEEResult r = q4_img_dsp_set_preempt_ctrl(rpc->handle, 0ULL,
                                                  (uint32)(Q4_IMG_PREEMPT_KEEP_CTRL_VA | flags),
                                                  &st, &prev);
        if (r != 0 || st != 0) return Q4_IMG_ERR_DSP;
    }
#endif
    return Q4_IMG_OK;
}

int q4_img_fastrpc_clear_preempt(q4_img_fastrpc_t *rpc) {
    if (!rpc) return Q4_IMG_ERR_ARG;
    atomic_store_explicit(&rpc->preempt_flags, 0u, memory_order_release);
    preempt_ctrl_word_store(rpc, 0u);
#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB) && defined(Q4_IMG_HAVE_DSP_PREEMPT)
    if (rpc->handle_open && rpc->caps.preempt_supported) {
        int32  st   = -1;
        uint32 prev = 0u;
        AEEResult r = q4_img_dsp_set_preempt_ctrl(rpc->handle, 0ULL,
                                                  (uint32)Q4_IMG_PREEMPT_KEEP_CTRL_VA,
                                                  &st, &prev);
        if (r != 0 || st != 0) return Q4_IMG_ERR_DSP;
    }
#endif
    return Q4_IMG_OK;
}

static int check_rpc_compute_ready(q4_img_fastrpc_t *rpc) {
    if (atomic_load_explicit(&rpc->vtcm_yielded, memory_order_acquire)) {
        return Q4_IMG_ERR_YIELDED;
    }
    const uint32_t pf = preempt_effective_flags(rpc);
    if ((pf & Q4_IMG_PREEMPT_CANCEL) != 0u) {
        if ((pf & Q4_IMG_PREEMPT_AUTO_YIELD) != 0u) {
            (void)q4_img_fastrpc_yield_vtcm(rpc, 0u, NULL);
        }
        return Q4_IMG_ERR_PREEMPTED;
    }
    return Q4_IMG_OK;
}

#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
static int dispatch_dsp_rc(q4_img_fastrpc_t *rpc,
                           AEEResult aee,
                           int32 status,
                           uint64 pc,
                           uint64_t *out_pc) {
    if (out_pc) *out_pc = (uint64_t)pc;
    if (aee == 0 && status == 0) return Q4_IMG_OK;
    if (aee == 0 && status == Q4_IMG_ERR_PREEMPTED) {
        if (rpc && q4_img_fastrpc_auto_yield_requested(rpc)) {
            mark_host_vtcm_yielded(rpc);
        }
        return Q4_IMG_ERR_PREEMPTED;
    }
    if (aee == 0 && status == -5 && rpc &&
        atomic_load_explicit(&rpc->vtcm_yielded, memory_order_acquire)) {
        return Q4_IMG_ERR_YIELDED;
    }
    return Q4_IMG_ERR_DSP;
}

int q4_img_fastrpc_gemm(q4_img_fastrpc_t *rpc, const q4_img_gemm_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p) return Q4_IMG_ERR_ARG;
    int ready = check_rpc_compute_ready(rpc);
    if (ready != Q4_IMG_OK) return ready;
    if (!rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_gemm(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(rpc, r, st, pc, out_pcycles);
}

int q4_img_fastrpc_attn(q4_img_fastrpc_t *rpc, const q4_img_attn_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p) return Q4_IMG_ERR_ARG;
    int ready = check_rpc_compute_ready(rpc);
    if (ready != Q4_IMG_OK) return ready;
    if (!rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_attn(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(rpc, r, st, pc, out_pcycles);
}

int q4_img_fastrpc_mrope(q4_img_fastrpc_t *rpc, const q4_img_mrope_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p) return Q4_IMG_ERR_ARG;
    int ready = check_rpc_compute_ready(rpc);
    if (ready != Q4_IMG_OK) return ready;
    if (!rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_mrope(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(rpc, r, st, pc, out_pcycles);
}

int q4_img_fastrpc_adaln(q4_img_fastrpc_t *rpc, const q4_img_adaln_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p) return Q4_IMG_ERR_ARG;
    int ready = check_rpc_compute_ready(rpc);
    if (ready != Q4_IMG_OK) return ready;
    if (!rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_adaln(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(rpc, r, st, pc, out_pcycles);
}

int q4_img_fastrpc_double_block(q4_img_fastrpc_t *rpc, const q4_img_double_block_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p) return Q4_IMG_ERR_ARG;
    int ready = check_rpc_compute_ready(rpc);
    if (ready != Q4_IMG_OK) return ready;
    if (!rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_double_block(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(rpc, r, st, pc, out_pcycles);
}

int q4_img_fastrpc_single_block(q4_img_fastrpc_t *rpc, const q4_img_single_block_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p) return Q4_IMG_ERR_ARG;
    int ready = check_rpc_compute_ready(rpc);
    if (ready != Q4_IMG_OK) return ready;
    if (!rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_single_block(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(rpc, r, st, pc, out_pcycles);
}

int q4_img_fastrpc_te_layer(q4_img_fastrpc_t *rpc, const q4_img_te_layer_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p) return Q4_IMG_ERR_ARG;
    int ready = check_rpc_compute_ready(rpc);
    if (ready != Q4_IMG_OK) return ready;
    if (!rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_te_layer(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(rpc, r, st, pc, out_pcycles);
}

int q4_img_fastrpc_s3_block(q4_img_fastrpc_t *rpc, const q4_img_s3_block_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p) return Q4_IMG_ERR_ARG;
    int ready = check_rpc_compute_ready(rpc);
    if (ready != Q4_IMG_OK) return ready;
    if (!rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_s3_block(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(rpc, r, st, pc, out_pcycles);
}

int q4_img_fastrpc_moe_chunk(q4_img_fastrpc_t *rpc, const q4_img_moe_chunk_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p) return Q4_IMG_ERR_ARG;
    int ready = check_rpc_compute_ready(rpc);
    if (ready != Q4_IMG_OK) return ready;
#if defined(Q4_IMG_HAVE_DSP_MOE_CHUNK)
    if (!rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_moe_chunk(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(rpc, r, st, pc, out_pcycles);
#else
    return Q4_IMG_ERR_DSP;
#endif
}

int q4_img_fastrpc_ocr_reader_run(q4_img_fastrpc_t *rpc, const q4_img_ocr_reader_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p) return Q4_IMG_ERR_ARG;
    int ready = check_rpc_compute_ready(rpc);
    if (ready != Q4_IMG_OK) return ready;
#if defined(Q4_IMG_HAVE_DSP_OCR_READER)
    if (!rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_ocr_reader_run(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(rpc, r, st, pc, out_pcycles);
#else
    return Q4_IMG_ERR_DSP;
#endif
}

int q4_img_fastrpc_flush_dsp_l2_f32(q4_img_fastrpc_t *rpc,
                                    uint64_t dsp_va,
                                    uint32_t n_rows,
                                    uint32_t row_floats) {
    if (!rpc || dsp_va == 0ULL || (dsp_va >> 32) != 0ULL || n_rows == 0u || row_floats == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    if (!rpc->handle_open) return Q4_IMG_ERR_DSP;
    q4_img_s3_block_params_t sp;
    memset(&sp, 0, sizeof(sp));
    sp.x_va        = dsp_va;
    sp.n_tot       = n_rows;
    sp.hidden_size = row_floats;
    sp.scratch_va  = 0ULL;
    sp.flags       = Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT;
    int32 st = 0; uint64 pc = 0ULL;
    /* Intentionally bypass check_rpc_compute_ready() so dirty DSP L2 lines are flushed
     * even if host-side preempt/yield was armed asynchronously after the prior block.
     * On the DSP, both enter_rc != Q4_OK (-5 / -14) and scratch_va == 0 (-1) execute
     * q4_dcache_flush_inv(x_va, n_rows * row_floats * 4) before returning AEE_SUCCESS. */
    AEEResult r = q4_img_dsp_s3_block(rpc->handle, (const unsigned char *)&sp, (int)sizeof(sp), &st, &pc);
    if (r == 0 && (st == -1 || st == Q4_IMG_ERR_PREEMPTED || st == -5)) {
        return Q4_IMG_OK;
    }
    return Q4_IMG_ERR_DSP;
}
#else
#define DEFINE_IMG_RPC_DISPATCH(fn_name, param_type, dsp_sym)                          \
int fn_name(q4_img_fastrpc_t *rpc, const param_type *p, uint64_t *out_pcycles) {       \
    if (out_pcycles) *out_pcycles = 0ULL;                                              \
    if (!rpc || !p) return Q4_IMG_ERR_ARG;                                             \
    int ready = check_rpc_compute_ready(rpc);                                          \
    if (ready != Q4_IMG_OK) return ready;                                              \
    if (!rpc->caps.dsp_active) return Q4_IMG_ERR_DSP;                                  \
    (void)p;                                                                           \
    return dsp_sym;                                                                    \
}

DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_gemm,         q4_img_gemm_params_t,         Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_attn,         q4_img_attn_params_t,         Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_mrope,        q4_img_mrope_params_t,        Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_adaln,        q4_img_adaln_params_t,        Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_double_block, q4_img_double_block_params_t, Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_single_block, q4_img_single_block_params_t, Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_te_layer,     q4_img_te_layer_params_t,     Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_s3_block,     q4_img_s3_block_params_t,     Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_moe_chunk,       q4_img_moe_chunk_params_t,       Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_ocr_reader_run,  q4_img_ocr_reader_params_t,      Q4_IMG_ERR_DSP)

int q4_img_fastrpc_flush_dsp_l2_f32(q4_img_fastrpc_t *rpc,
                                    uint64_t dsp_va,
                                    uint32_t n_rows,
                                    uint32_t row_floats) {
    if (!rpc || dsp_va == 0ULL || (dsp_va >> 32) != 0ULL || n_rows == 0u || row_floats == 0u) {
        return Q4_IMG_ERR_ARG;
    }
    return rpc->caps.dsp_active ? Q4_IMG_ERR_DSP : Q4_IMG_OK;
}
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
