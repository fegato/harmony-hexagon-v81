/* SPDX-License-Identifier: Apache-2.0 */
/*
 * dma40_qos_skel.c — Hexagon v81 Unsigned-PD skeleton for 40-bit User-DMA
 * (desc_type=10 + HAP_mem_request(HAP_MEM_FLAGS_EXTENDED_MAP)) & FastRPC QoS RTT probe.
 *
 * Clean-room C11 skeleton targeting Hexagon SDK 6.7.0.0 / HEXAGON_Tools 21.0.04 (-mv81).
 * Build with -nodefaultlibs + static libgcc.a/libm.a + qurt_user_dma.o -> 0 DT_NEEDED.
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <qurt_memory.h>
#include <qurt_user_dma.h>
#include <HAP_vtcm_mgr.h>
#include <HAP_power.h>
#include <HAP_perf.h>
#include <HAP_compute_res.h>
#include <HAP_mem.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include "dma40_qos_probe.h"

/* Mark runtime shell memory APIs weak so the .so loads with 0 DT_NEEDED even if absent */
#pragma weak HAP_mem_request
#pragma weak HAP_mmap_get
#pragma weak HAP_mmap_put
#pragma weak HAP_mmap2
#pragma weak HAP_munmap2

/* Hexagon v81 hardware User-DMA descriptors (HexSDK hexagon_types.h predates v75/v81 2D layout) */
typedef struct __attribute__((aligned(16))) dma_desc_1d_v81_s {
    void    *next;
    uint32_t size       : 24;
    uint32_t desc_size  : 2;   /* 0 = 1D (32-bit VA only) */
    uint32_t dst_comp   : 1;
    uint32_t src_comp   : 1;
    uint32_t dst_bypass : 1;
    uint32_t src_bypass : 1;
    uint32_t order      : 1;
    uint32_t done       : 1;
    uint32_t src;
    uint32_t dst;
} dma_desc_1d_v81_t;

typedef struct __attribute__((aligned(32))) dma_desc_2d_v81_s {
    void    *next;
    uint32_t dst_stride : 24;
    uint32_t desc_size  : 2;   /* 1 = 2D (32 B descriptor) */
    uint32_t dst_comp   : 1;
    uint32_t src_comp   : 1;
    uint32_t dst_bypass : 1;
    uint32_t src_bypass : 1;
    uint32_t order      : 1;
    uint32_t done       : 1;
    uint32_t src;              /* bits [31:0] of source DSP VA */
    uint32_t dst;              /* bits [31:0] of dest DSP VA */
    uint32_t desc_type  : 8;   /* 9 = 2D 24-bit (32-bit VA), 10 = 2D 40-bit extended VA (v81+) */
    uint32_t src_upper  : 8;   /* bits [39:32] of source VA */
    uint32_t dst_upper  : 8;   /* bits [39:32] of dest VA */
    uint32_t allocation : 2;   /* cache allocation hint (0 = default) */
    uint32_t reserved0  : 2;
    uint32_t transform  : 4;   /* HW transform mode (0 = none) */
    uint32_t row_size   : 24;  /* bytes per row (max 0x00FFFFFF, safe <= 0x00F00000) */
    uint32_t nrows_lo   : 8;   /* bits [7:0] of row count */
    uint32_t nrows_hi   : 8;   /* bits [15:8] of row count */
    uint32_t src_stride : 24;  /* source row stride in bytes */
    uint32_t offset     : 24;
    uint32_t reserved1  : 8;
} dma_desc_2d_v81_t;

_Static_assert(sizeof(void *) == 4, "Hexagon User PD must be ILP32");
_Static_assert(sizeof(dma_desc_1d_v81_t) == 16, "dma_desc_1d_v81_t must be 16 bytes");
_Static_assert(sizeof(dma_desc_2d_v81_t) == 32, "dma_desc_2d_v81_t must be 32 bytes");

#define DMA40_MAX_CHUNK_BYTES  0x00F00000u  /* 15 MiB safe contiguous 2D row_size */
#define DMA40_MAX_CHAIN        256u
#define DMA40_POLL_SPIN_LIMIT  200000000u

/* Ordering barrier release(%0):at before handing descriptor to HW User-DMA engine */
static inline void dma_release_line(const void *addr) {
    __asm__ volatile(" release(%0):at" : : "r"(addr) : "memory");
}

static inline void dma_issue_start(void *desc) {
    dma_release_line(desc);
    __asm__ volatile(" dmstart(%0)" : : "r"(desc) : "memory");
}

static inline void dma_issue_link(void *cur, void *next) {
    dma_release_line(next);
    __asm__ volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(next) : "memory");
}

static inline uint32_t dma_poll_once(void) {
    uint32_t ret = 0;
    __asm__ volatile(" %0 = dmpoll" : "=r"(ret) : : "memory");
    return ret;
}

static inline uint32_t dma_wait_all(void) {
    uint32_t ret = 0;
    __asm__ volatile(" %0 = dmwait" : "=r"(ret) : : "memory");
    return ret;
}

static inline void clean_desc_ddr(void *ptr, size_t nbytes) {
    /* Mandatory v81 rule #3 (#25): flush+invalidate L1D+L2 to DDR so HW uDMA sees fresh done=0 */
    size_t aligned = (nbytes + 63u) & ~63u;
    qurt_mem_cache_clean((qurt_addr_t)ptr, (qurt_size_t)aligned,
                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}

static inline void inv_desc_ddr(void *ptr, size_t nbytes) {
    size_t aligned = (nbytes + 63u) & ~63u;
    qurt_mem_cache_clean((qurt_addr_t)ptr, (qurt_size_t)aligned,
                         QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
}

typedef struct {
    void    *pwr_ctx;
    uint32_t vtcm_ctx;
    void    *vtcm_ptr;
    uint32_t vtcm_size;
    int32_t  pwr_rc;
} dma40_ctx_t;

static uint32_t query_clk_mhz(void *pwr_ctx, HAP_Power_response_type type) {
    HAP_power_response_t resp;
    memset(&resp, 0, sizeof(resp));
    resp.type = type;
    if (HAP_power_get(pwr_ctx, &resp) == 0) {
        return resp.clkFreqHz / 1000000u;
    }
    return 0;
}

static void boost_clocks(dma40_ctx_t *ctx) {
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE;
    req.dcvs_v3.dcvs_enable = FALSE;
    req.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
    req.dcvs_v3.set_bus_params = TRUE;
    req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable = TRUE;
    req.dcvs_v3.sleep_disable = TRUE;
    ctx->pwr_rc = HAP_power_set(ctx->pwr_ctx, &req);

    /* Lock CENG bus to MAX (do NOT call HAP_power_set_mips_bw without mips -> drops 2112->1824 MHz) */
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_CENG_bus;
    req.ceng_bus.target_corner = HAP_DCVS_VCORNER_MAX;
    req.ceng_bus.min_corner = HAP_DCVS_VCORNER_MAX;
    req.ceng_bus.max_corner = HAP_DCVS_VCORNER_MAX;
    HAP_power_set(ctx->pwr_ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    HAP_power_set(ctx->pwr_ctx, &req);
}

static void acquire_vtcm(dma40_ctx_t *ctx, uint32_t *avail_out) {
    unsigned int avail = 0, max_page = 0, num_pages = 0;
    HAP_query_avail_VTCM(&avail, &max_page, &num_pages);
    if (avail_out) *avail_out = avail;
    if (ctx->vtcm_ptr) return;

    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    uint32_t want = (avail >= 4u * 1024u * 1024u) ? avail : (4u * 1024u * 1024u);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, want, 256u * 1024u, 1024u * 1024u);
    /* Always pass timeout = 0 (TVM/HexSDK quirk: non-zero timeout can hang on acquire contention) */
    uint32_t cid = HAP_compute_res_acquire(&attr, 0);
    if (!cid) {
        /* Fallback: ask for smaller 2 MiB slice (e.g., if a 2nd PD is probed) */
        HAP_compute_res_attr_init(&attr);
        HAP_compute_res_attr_set_vtcm_param_v2(&attr, 2u * 1024u * 1024u, 256u * 1024u, 256u * 1024u);
        cid = HAP_compute_res_acquire(&attr, 0);
    }
    if (cid) {
        void *ptr = NULL;
        unsigned int sz = 0;
        HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &ptr, &sz);
        ctx->vtcm_ctx = cid;
        ctx->vtcm_ptr = ptr;
        ctx->vtcm_size = sz;
    }
}

int dma40_qos_probe_open(const char *uri, remote_handle64 *h) {
    (void)uri;
    dma40_ctx_t *ctx = (dma40_ctx_t *)calloc(1, sizeof(dma40_ctx_t));
    if (!ctx) return -1;
    ctx->pwr_ctx = (void *)ctx;
    *h = (remote_handle64)(uintptr_t)ctx;
    return 0;
}

int dma40_qos_probe_close(remote_handle64 h) {
    dma40_ctx_t *ctx = (dma40_ctx_t *)(uintptr_t)h;
    if (ctx) {
        if (ctx->vtcm_ctx) {
            HAP_compute_res_release(ctx->vtcm_ctx);
            ctx->vtcm_ctx = 0;
        }
        HAP_power_destroy(ctx->pwr_ctx);
        free(ctx);
    }
    return 0;
}

int dma40_qos_probe_init_dsp(
    remote_handle64 h,
    uint32 *arch_ver,
    uint32 *hvx_arch_macro,
    uint32 *ptr_size,
    uint32 *vtcm_avail_bytes,
    uint32 *vtcm_locked_bytes,
    uint32 *clk_mhz,
    uint32 *hmx_clk_mhz,
    uint32 *has_hap_mem_req,
    uint32 *has_hap_mmap_get,
    uint32 *has_hap_mmap2,
    int32  *pwr_rc
) {
    dma40_ctx_t *ctx = (dma40_ctx_t *)(uintptr_t)h;
    if (!ctx) return -1;
    boost_clocks(ctx);
    uint32_t avail = 0;
    acquire_vtcm(ctx, &avail);

    qurt_arch_version_t av;
    memset(&av, 0, sizeof(av));
    qurt_sysenv_get_arch_version(&av);

    *arch_ver          = (uint32)av.arch_version;
#ifdef __HVX_ARCH__
    *hvx_arch_macro    = (uint32)__HVX_ARCH__;
#else
    *hvx_arch_macro    = 0;
#endif
    *ptr_size          = (uint32)sizeof(void *);
    *vtcm_avail_bytes  = avail;
    *vtcm_locked_bytes = ctx->vtcm_size;
    *clk_mhz           = query_clk_mhz(ctx->pwr_ctx, HAP_power_get_clk_Freq);
    *hmx_clk_mhz       = query_clk_mhz(ctx->pwr_ctx, HAP_power_get_hmx_core_clk_Freq);
    *has_hap_mem_req   = (HAP_mem_request != NULL) ? 1u : 0u;
    *has_hap_mmap_get  = (HAP_mmap_get != NULL) ? 1u : 0u;
    *has_hap_mmap2     = (HAP_mmap2 != NULL) ? 1u : 0u;
    *pwr_rc            = ctx->pwr_rc;
    return 0;
}

int dma40_qos_probe_ping_noop(
    remote_handle64 h,
    uint32  seq,
    uint32 *echo,
    uint64 *dsp_us
) {
    (void)h;
    *echo = seq ^ 0xA55A0000u;
    *dsp_us = (uint64)HAP_perf_get_time_us();
    return 0;
}

int dma40_qos_probe_spin_work(
    remote_handle64 h,
    uint32  target_us,
    uint32 *actual_us
) {
    (void)h;
    uint64_t t0 = HAP_perf_get_time_us();
    uint64_t dt = 0;
    while ((dt = HAP_perf_get_time_us() - t0) < (uint64_t)target_us) {
        __asm__ volatile(" pause(#64)" ::: "memory");
    }
    *actual_us = (uint32)dt;
    return 0;
}

int dma40_qos_probe_ext_map_fd(
    remote_handle64 h,
    int32   fd,
    uint64  size,
    uint32  map_mode,
    int32  *map_rc,
    uint64 *dsp_va,
    uint64 *dsp_pa,
    uint32 *sid,
    int32  *out_flags,
    uint64 *out_len
) {
    (void)h;
    *map_rc = -1;
    *dsp_va = 0;
    *dsp_pa = 0;
    *sid = 0;
    *out_flags = 0;
    *out_len = 0;

    if (map_mode == 5u) {
        if (!HAP_mmap_get) { *map_rc = -98; return 0; }
        void *va = NULL;
        uint64 pa = 0;
        int rc = HAP_mmap_get(fd, &va, &pa);
        *map_rc = rc;
        *dsp_va = (uint64)(uintptr_t)va;
        *dsp_pa = pa;
        return 0;
    }

    if (!HAP_mem_request) {
        *map_rc = -99;
        return 0;
    }

    HAP_mem_req_payload_t p;
    memset(&p, 0, sizeof(p));

    if (map_mode == 3u) {
        p.request_id = HAP_GET_FD_INFO;
        p.getfd.fd = fd;
        int rc = HAP_mem_request(&p);
        *map_rc    = rc;
        *dsp_va    = p.getfd.va;
        *dsp_pa    = p.getfd.pa;
        *sid       = p.getfd.sid;
        *out_flags = p.getfd.flags;
        *out_len   = p.getfd.len;
        return 0;
    }

    uint64_t reserved_va = 0;
    if (map_mode == 4u) {
        p.request_id = HAP_RESERVE_VA;
        p.reserve.len = size;
        p.reserve.prot = HAP_PROT_READ;
        p.reserve.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
        int rrc = HAP_mem_request(&p);
        if (rrc != 0) {
            *map_rc = rrc;
            return 0;
        }
        reserved_va = p.reserve.dsp_va;
        memset(&p, 0, sizeof(p));
    }

    p.request_id = HAP_MEM_MAP;
    p.mmap.addr  = reserved_va;
    p.mmap.len   = size;
    p.mmap.fd    = fd;
    p.mmap.dsp_pa = 0;
    if (map_mode == 0u || map_mode == 4u) {
        p.mmap.prot  = HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ;
        p.mmap.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
    } else if (map_mode == 1u) {
        p.mmap.prot  = HAP_MEM_CACHE_WRITEBACK | HAP_PROT_READ;
        p.mmap.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
    } else if (map_mode == 2u) {
        p.mmap.prot  = HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ | HAP_PROT_WRITE;
        p.mmap.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
    } else if (map_mode == 6u) {
        p.mmap.prot  = HAP_MEM_CACHE_WRITEBACK | HAP_PROT_READ;
        p.mmap.flags = HAP_MEM_FLAGS_DSP_MAP;
    } else {
        *map_rc = -97;
        return 0;
    }

    int rc = HAP_mem_request(&p);
    *map_rc = rc;
    *dsp_va = p.mmap.dsp_va;
    *dsp_pa = p.mmap.dsp_pa;

    if (rc != 0 && reserved_va != 0) {
        HAP_mem_req_payload_t u;
        memset(&u, 0, sizeof(u));
        u.request_id = HAP_UNRESERVE_VA;
        u.unreserve.dsp_va = reserved_va;
        u.unreserve.len = size;
        HAP_mem_request(&u);
    } else if (rc == 0) {
        /* Best-effort metadata query via HAP_GET_FD_INFO (does not change refcount) */
        HAP_mem_req_payload_t g;
        memset(&g, 0, sizeof(g));
        g.request_id = HAP_GET_FD_INFO;
        g.getfd.fd = fd;
        if (HAP_mem_request(&g) == 0) {
            if (*dsp_pa == 0) *dsp_pa = g.getfd.pa;
            *sid = g.getfd.sid;
            *out_flags = g.getfd.flags;
            *out_len = g.getfd.len;
        }
    }
    return 0;
}

int dma40_qos_probe_ext_unmap_va(
    remote_handle64 h,
    int32   fd,
    uint64  dsp_va,
    uint64  size,
    uint32  map_mode,
    int32  *unmap_rc
) {
    (void)h;
    *unmap_rc = 0;
    if (map_mode == 3u) {
        /* HAP_GET_FD_INFO does not increment refcount */
        return 0;
    }
    if (map_mode == 5u) {
        if (!HAP_mmap_put) { *unmap_rc = -98; return 0; }
        *unmap_rc = HAP_mmap_put(fd);
        return 0;
    }
    if (!HAP_mem_request) { *unmap_rc = -99; return 0; }

    HAP_mem_req_payload_t p;
    memset(&p, 0, sizeof(p));
    p.request_id = HAP_MEM_UNMAP;
    p.munmap.dsp_va = dsp_va;
    p.munmap.len = size;
    int rc = HAP_mem_request(&p);

    if (map_mode == 4u && dsp_va != 0) {
        HAP_mem_req_payload_t u;
        memset(&u, 0, sizeof(u));
        u.request_id = HAP_UNRESERVE_VA;
        u.unreserve.dsp_va = dsp_va;
        u.unreserve.len = size;
        int urc = HAP_mem_request(&u);
        if (rc == 0) rc = urc;
    }
    *unmap_rc = rc;
    return 0;
}

static void fill_desc_2d(
    dma_desc_2d_v81_t *d,
    void *next,
    uint64_t src_va,
    uint32_t dst_va32,
    uint32_t n_bytes,
    uint32_t desc_type,
    uint32_t src_bypass,
    uint32_t dst_bypass
) {
    memset(d, 0, sizeof(*d));
    d->next       = next;
    d->dst_stride = n_bytes;
    d->desc_size  = 1u; /* 2D 32-byte descriptor */
    d->dst_comp   = 0u;
    d->src_comp   = 0u;
    d->dst_bypass = dst_bypass ? 1u : 0u;
    d->src_bypass = src_bypass ? 1u : 0u;
    d->order      = 0u;
    d->done       = 0u;
    d->src        = (uint32_t)(src_va & 0xFFFFFFFFull);
    d->dst        = dst_va32;
    d->desc_type  = desc_type & 0xFFu;
    d->src_upper  = (uint32_t)((src_va >> 32) & 0xFFu);
    d->dst_upper  = 0u;
    d->allocation = 0u;
    d->reserved0  = 0u;
    d->transform  = 0u;
    d->row_size   = n_bytes;
    d->nrows_lo   = 1u; /* nrows = 1 for contiguous 1D transfer */
    d->nrows_hi   = 0u;
    d->src_stride = n_bytes;
    d->offset     = 0u;
    d->reserved1  = 0u;
}

int dma40_qos_probe_udma_read_verify(
    remote_handle64 h,
    uint64  src_va,
    uint64  offset,
    uint32  n_bytes,
    uint32  desc_mode,
    uint32  src_bypass,
    int32  *rc_out,
    uint32 *dm_status,
    uint32 *dstate_after,
    uint64 *word_first,
    uint64 *word_last,
    uint64 *usec
) {
    dma40_ctx_t *ctx = (dma40_ctx_t *)(uintptr_t)h;
    *rc_out = -1;
    *dm_status = 0;
    *dstate_after = 0;
    *word_first = 0;
    *word_last = 0;
    *usec = 0;
    if (!ctx || !ctx->vtcm_ptr) { *rc_out = -1; return 0; }
    if (n_bytes < 16u || n_bytes > DMA40_MAX_CHUNK_BYTES) { *rc_out = -2; return 0; }

    uint8_t *dst = (uint8_t *)(((uintptr_t)ctx->vtcm_ptr + 4095u) & ~4095u);
    uint32_t avail = (uint32_t)((uint8_t *)ctx->vtcm_ptr + ctx->vtcm_size - dst);
    if (n_bytes > avail) { *rc_out = -3; return 0; }

    uint64_t full_src = src_va + offset;
    if ((full_src >> 40) != 0ull) { *rc_out = -4; return 0; }
    if ((desc_mode == 0u || desc_mode == 9u) && (full_src >> 32) != 0ull) {
        *rc_out = -5; /* 32-bit descriptor cannot encode bits [39:32] */
        return 0;
    }

    /* DDR-resident descriptor (mandatory v81 rule #2: NEVER place uDMA descriptors in VTCM!) */
    void *raw_desc = memalign(64, 64);
    if (!raw_desc) { *rc_out = -6; return 0; }
    memset(raw_desc, 0, 64);

    if (desc_mode == 0u) {
        dma_desc_1d_v81_t *d = (dma_desc_1d_v81_t *)raw_desc;
        d->next       = NULL;
        d->size       = n_bytes;
        d->desc_size  = 0u;
        d->dst_bypass = 1u;
        d->src_bypass = src_bypass ? 1u : 0u;
        d->order      = 0u;
        d->done       = 0u;
        d->src        = (uint32_t)full_src;
        d->dst        = (uint32_t)(uintptr_t)dst;
    } else if (desc_mode == 9u || desc_mode == 10u || desc_mode == 11u) {
        uint32_t dtype = (desc_mode == 9u) ? 9u : 10u;
        fill_desc_2d((dma_desc_2d_v81_t *)raw_desc, NULL, full_src,
                     (uint32_t)(uintptr_t)dst, n_bytes, dtype, src_bypass, 1u);
    } else {
        free(raw_desc);
        *rc_out = -7;
        return 0;
    }
    clean_desc_ddr(raw_desc, 64);

    /* Poison VTCM destination sentinels */
    *(volatile uint64_t *)dst = 0xDEAD0001DEAD0001ull;
    *(volatile uint64_t *)(dst + n_bytes - 8u) = 0xDEAD0002DEAD0002ull;

    /* Mandatory v81 rule #1: hold HVX 128B lock around User-DMA commands */
    int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (lrc != QURT_EOK) { free(raw_desc); *rc_out = -8; return 0; }

    uint32_t st = 0;
    uint64_t u0 = HAP_perf_get_time_us();
    dma_issue_start(raw_desc);
    if (desc_mode == 11u) {
        volatile dma_desc_2d_v81_t *vd = (volatile dma_desc_2d_v81_t *)raw_desc;
        uint32_t spins = 0;
        for (;;) {
            st = dma_poll_once();
            inv_desc_ddr(raw_desc, 64);
            if (vd->done || (st & 0x3u) == 0u || (st & 0x2u) != 0u) break;
            if (++spins >= DMA40_POLL_SPIN_LIMIT) { *rc_out = -9; break; }
        }
        st = dma_wait_all();
    } else {
        st = dma_wait_all();
    }
    uint64_t u1 = HAP_perf_get_time_us();
    qurt_hvx_unlock();

    inv_desc_ddr(raw_desc, 64);
    uint32_t done_bit = (desc_mode == 0u)
        ? ((dma_desc_1d_v81_t *)raw_desc)->done
        : ((dma_desc_2d_v81_t *)raw_desc)->done;

    *word_first   = *(const volatile uint64_t *)dst;
    *word_last    = *(const volatile uint64_t *)(dst + n_bytes - 8u);
    *dm_status    = st;
    *dstate_after = done_bit;
    *usec         = u1 - u0;
    if (*rc_out != -9) *rc_out = 0;
    free(raw_desc);
    return 0;
}

int dma40_qos_probe_udma_bench_40(
    remote_handle64 h,
    uint64  src_va,
    uint64  total_bytes,
    uint32  chunk_bytes,
    uint32  iters,
    uint32  desc_mode,
    uint32  src_bypass,
    uint32  use_dmlink,
    int32  *rc_out,
    uint64 *usec,
    uint64 *pcycles,
    uint32 *dm_status,
    uint32 *dstate_after,
    uint32 *n_chunks_out,
    uint64 *last_word_first,
    uint64 *last_word_last
) {
    dma40_ctx_t *ctx = (dma40_ctx_t *)(uintptr_t)h;
    *rc_out = -1;
    *usec = 0; *pcycles = 0; *dm_status = 0; *dstate_after = 0;
    *n_chunks_out = 0; *last_word_first = 0; *last_word_last = 0;
    if (!ctx || !ctx->vtcm_ptr) { *rc_out = -1; return 0; }
    if (chunk_bytes < 4096u || chunk_bytes > DMA40_MAX_CHUNK_BYTES) { *rc_out = -2; return 0; }

    uint8_t *dst0 = (uint8_t *)(((uintptr_t)ctx->vtcm_ptr + 4095u) & ~4095u);
    uint32_t avail = (uint32_t)((uint8_t *)ctx->vtcm_ptr + ctx->vtcm_size - dst0);
    if (chunk_bytes > avail) { *rc_out = -3; return 0; }
    uint8_t *dst1 = (chunk_bytes * 2u <= avail) ? (dst0 + chunk_bytes) : dst0;

    uint32_t n_chunks = (uint32_t)(total_bytes / chunk_bytes);
    if (n_chunks > DMA40_MAX_CHAIN) n_chunks = DMA40_MAX_CHAIN;
    if (n_chunks < 1u) { *rc_out = -4; return 0; }
    if ((desc_mode == 0u || desc_mode == 9u) && ((src_va + (uint64_t)n_chunks * chunk_bytes - 1ull) >> 32) != 0ull) {
        *rc_out = -5;
        return 0;
    }

    size_t desc_stride = (desc_mode == 0u) ? sizeof(dma_desc_1d_v81_t) : sizeof(dma_desc_2d_v81_t);
    size_t arr_bytes = ((size_t)n_chunks * desc_stride + 63u) & ~63u;
    uint8_t *arr = (uint8_t *)memalign(64, arr_bytes);
    if (!arr) { *rc_out = -6; return 0; }

    int lrc = qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (lrc != QURT_EOK) { free(arr); *rc_out = -8; return 0; }

    uint64_t tot_us = 0, tot_cyc = 0;
    uint32_t st = 0, ds = 0;
    uint8_t *last_d = ((n_chunks - 1u) & 1u) ? dst1 : dst0;

    for (uint32_t it = 0; it < iters; it++) {
        for (uint32_t i = 0; i < n_chunks; i++) {
            uint64_t s = src_va + (uint64_t)i * chunk_bytes;
            uint32_t d = (uint32_t)(uintptr_t)((i & 1u) ? dst1 : dst0);
            void *nxt = (!use_dmlink && (i + 1u < n_chunks)) ? (void *)(arr + (size_t)(i + 1u) * desc_stride) : NULL;
            if (desc_mode == 0u) {
                dma_desc_1d_v81_t *p = (dma_desc_1d_v81_t *)(arr + (size_t)i * desc_stride);
                memset(p, 0, sizeof(*p));
                p->next = nxt;
                p->size = chunk_bytes;
                p->desc_size = 0u;
                p->dst_bypass = 1u;
                p->src_bypass = src_bypass ? 1u : 0u;
                p->order = 0u;
                p->done = 0u;
                p->src = (uint32_t)s;
                p->dst = d;
            } else {
                uint32_t dtype = (desc_mode == 9u) ? 9u : 10u;
                dma_desc_2d_v81_t *p = (dma_desc_2d_v81_t *)(arr + (size_t)i * desc_stride);
                fill_desc_2d(p, nxt, s, d, chunk_bytes, dtype, src_bypass, 1u);
            }
        }
        clean_desc_ddr(arr, arr_bytes);

        *(volatile uint64_t *)last_d = 0xBAD0000000000000ull | it;
        *(volatile uint64_t *)(last_d + chunk_bytes - 8u) = 0xBAD1000000000000ull | it;

        uint64_t u0 = HAP_perf_get_time_us();
        uint64_t c0 = HAP_perf_get_pcycles();
        if (!use_dmlink) {
            for (size_t off = 0; off < arr_bytes; off += 64u) {
                dma_release_line(arr + off);
            }
            __asm__ volatile(" dmstart(%0)" : : "r"(arr) : "memory");
            st = dma_wait_all();
        } else {
            dma_issue_start(arr);
            for (uint32_t i = 1u; i < n_chunks; i++) {
                dma_issue_link(arr + (size_t)(i - 1u) * desc_stride,
                               arr + (size_t)i * desc_stride);
            }
            st = dma_wait_all();
        }
        uint64_t c1 = HAP_perf_get_pcycles();
        uint64_t u1 = HAP_perf_get_time_us();
        tot_us  += (u1 - u0);
        tot_cyc += (c1 - c0);
    }
    qurt_hvx_unlock();

    inv_desc_ddr(arr, arr_bytes);
    if (desc_mode == 0u) {
        ds = ((dma_desc_1d_v81_t *)arr)->done |
             (((dma_desc_1d_v81_t *)(arr + (size_t)(n_chunks - 1u) * desc_stride))->done << 1);
    } else {
        ds = ((dma_desc_2d_v81_t *)arr)->done |
             (((dma_desc_2d_v81_t *)(arr + (size_t)(n_chunks - 1u) * desc_stride))->done << 1);
    }

    *last_word_first = *(const volatile uint64_t *)last_d;
    *last_word_last  = *(const volatile uint64_t *)(last_d + chunk_bytes - 8u);
    *usec            = tot_us;
    *pcycles         = tot_cyc;
    *dm_status       = st;
    *dstate_after    = ds;
    *n_chunks_out    = n_chunks;
    *rc_out          = 0;
    free(arr);
    return 0;
}
