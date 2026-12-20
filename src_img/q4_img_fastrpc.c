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
#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
    remote_handle64    handle;
    bool               handle_open;
#endif
};

static void configure_img_dsp_paths(const char *dsp_lib_dir) {
    const char *sys_paths = "/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp";
    char buf[1024];
    if (dsp_lib_dir && dsp_lib_dir[0]) {
        snprintf(buf, sizeof(buf), "%s;%s", dsp_lib_dir, sys_paths);
    } else {
        snprintf(buf, sizeof(buf), "%s", sys_paths);
    }
    (void)setenv("ADSP_LIBRARY_PATH", buf, 1);
    (void)setenv("CDSP_LIBRARY_PATH", buf, 1);
}

q4_img_fastrpc_t *q4_img_fastrpc_open(const char *dsp_lib_dir, q4_img_dsp_caps_t *out_caps) {
    q4_img_fastrpc_t *rpc = (q4_img_fastrpc_t *)calloc(1u, sizeof(*rpc));
    if (!rpc) return NULL;
    rpc->scratch[0].fd = -1;
    rpc->scratch[1].fd = -1;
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
                    rpc->caps.core_clk_mhz      = clk;
                    rpc->caps.dma40_supported   = (arch >= 0x81u);
                    snprintf(rpc->caps.backend_name, sizeof(rpc->caps.backend_name),
                             (arch >= 0x81u) ? "hexagon-v81" : "hexagon-v79");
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
        s.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
        (void)ioctl((int)fd, DMA_BUF_IOCTL_SYNC, &s);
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

#define DEFINE_IMG_RPC_DISPATCH(fn_name, param_type, dsp_sym)                          \
int fn_name(q4_img_fastrpc_t *rpc, const param_type *p, uint64_t *out_pcycles) {       \
    if (out_pcycles) *out_pcycles = 0ULL;                                              \
    if (!rpc || !p) return Q4_IMG_ERR_ARG;                                             \
    if (!rpc->caps.dsp_active) return Q4_IMG_ERR_DSP;                                  \
    (void)p;                                                                           \
    return dsp_sym;                                                                    \
}

#if defined(__ANDROID__) && defined(Q4_IMG_HAVE_DSP_STUB)
static int dispatch_dsp_rc(AEEResult aee, int32 status, uint64 pc, uint64_t *out_pc) {
    if (out_pc) *out_pc = (uint64_t)pc;
    return (aee == 0 && status == 0) ? Q4_IMG_OK : Q4_IMG_ERR_DSP;
}

int q4_img_fastrpc_gemm(q4_img_fastrpc_t *rpc, const q4_img_gemm_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p || !rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_gemm(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(r, st, pc, out_pcycles);
}

int q4_img_fastrpc_attn(q4_img_fastrpc_t *rpc, const q4_img_attn_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p || !rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_attn(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(r, st, pc, out_pcycles);
}

int q4_img_fastrpc_mrope(q4_img_fastrpc_t *rpc, const q4_img_mrope_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p || !rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_mrope(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(r, st, pc, out_pcycles);
}

int q4_img_fastrpc_adaln(q4_img_fastrpc_t *rpc, const q4_img_adaln_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p || !rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_adaln(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(r, st, pc, out_pcycles);
}

int q4_img_fastrpc_double_block(q4_img_fastrpc_t *rpc, const q4_img_double_block_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p || !rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_double_block(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(r, st, pc, out_pcycles);
}

int q4_img_fastrpc_single_block(q4_img_fastrpc_t *rpc, const q4_img_single_block_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p || !rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_single_block(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(r, st, pc, out_pcycles);
}

int q4_img_fastrpc_te_layer(q4_img_fastrpc_t *rpc, const q4_img_te_layer_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p || !rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_te_layer(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(r, st, pc, out_pcycles);
}

int q4_img_fastrpc_s3_block(q4_img_fastrpc_t *rpc, const q4_img_s3_block_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
    if (!rpc || !p || !rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_s3_block(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(r, st, pc, out_pcycles);
}

int q4_img_fastrpc_moe_chunk(q4_img_fastrpc_t *rpc, const q4_img_moe_chunk_params_t *p, uint64_t *out_pcycles) {
    if (out_pcycles) *out_pcycles = 0ULL;
#if defined(Q4_IMG_HAVE_DSP_MOE_CHUNK)
    if (!rpc || !p || !rpc->handle_open) return Q4_IMG_ERR_DSP;
    int32 st = -1; uint64 pc = 0ULL;
    AEEResult r = q4_img_dsp_moe_chunk(rpc->handle, (const unsigned char *)p, (int)sizeof(*p), &st, &pc);
    return dispatch_dsp_rc(r, st, pc, out_pcycles);
#else
    (void)rpc; (void)p;
    return Q4_IMG_ERR_DSP;
#endif
}
#else
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_gemm,         q4_img_gemm_params_t,         Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_attn,         q4_img_attn_params_t,         Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_mrope,        q4_img_mrope_params_t,        Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_adaln,        q4_img_adaln_params_t,        Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_double_block, q4_img_double_block_params_t, Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_single_block, q4_img_single_block_params_t, Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_te_layer,     q4_img_te_layer_params_t,     Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_s3_block,     q4_img_s3_block_params_t,     Q4_IMG_ERR_DSP)
DEFINE_IMG_RPC_DISPATCH(q4_img_fastrpc_moe_chunk,    q4_img_moe_chunk_params_t,    Q4_IMG_ERR_DSP)
#endif
