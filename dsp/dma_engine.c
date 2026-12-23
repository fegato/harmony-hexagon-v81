/* SPDX-License-Identifier: Apache-2.0 */
/* dma_engine.c - Hexagon v81 hardware user-DMA (75.36 GB/s DDR->VTCM on SM8850!)
 *
 * MANDATORY SM8850 SILICON RULES (verified by hw-gate #25):
 *   1. Calling thread MUST hold qurt_hvx_lock(QURT_HVX_MODE_128B) before Q6_dmstart_A
 *      (else PD crashes with 0x8000040d).
 *   2. Descriptor ring MUST reside in DDR (memalign(64)), NEVER VTCM
 *      (VTCM-resident descriptor crashes PD with 0x8000040d).
 *   3. Before reusing a descriptor (dstate=0), MUST call qurt_mem_cache_clean with
 *      QURT_MEM_CACHE_FLUSH_INVALIDATE on QURT_MEM_DCACHE (L1-only dccleaninva leaves
 *      stale dstate=1 in L2/DDR causing silent skip!).
 *   4. srcbypass=1 avoids CDSP L2 read bottleneck (75.36 GB/s vs 45.36 GB/s cached!).
 */
#include "q4_dsp_internal.h"

#include <stdlib.h>
#include <string.h>
#include <hexagon_protos.h>
#include <qurt_memory.h>
#include <qurt_user_dma.h>

void q4_dma_init(q4_dma_ctx_t *d, uint32_t max_descs, int enable_udma) {
    memset(d, 0, sizeof(*d));
    if (max_descs == 0u) max_descs = 64u;
    /* Give each logical descriptor its own 64B cacheline (2 x 32B stride) so flushing
     * slot B never collides with HW writing done=1 on in-flight slot A! */
    size_t bytes = (size_t)max_descs * 64u;
    /* Rule #2: DDR-resident 64B-aligned descriptor ring (NEVER VTCM!). */
    q4_udma_desc0_t *ring = (q4_udma_desc0_t *)memalign(64u, bytes);
    if (ring) {
        memset(ring, 0, bytes);
        (void)qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)ring, (qurt_size_t)bytes,
                                   QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    }
    d->desc_ring    = ring;
    d->max_descs    = ring ? max_descs : 0u;
    d->udma_enabled = (enable_udma && ring != NULL) ? 1 : 0;
    d->backend      = d->udma_enabled ? Q4_DMA_BACKEND_UDMA : Q4_DMA_BACKEND_L2FETCH;
    q4_dma_pace_init(&d->pace);
}

void q4_dma_destroy(q4_dma_ctx_t *d) {
    if (!d) return;
    if (d->desc_ring) {
        free(d->desc_ring);
        d->desc_ring = NULL;
    }
    d->max_descs    = 0u;
    d->udma_enabled = 0;
    d->backend      = Q4_DMA_BACKEND_L2FETCH;
}

void q4_dma_l2fetch_1d(const void *ptr, uint32_t bytes) {
    if (!ptr || bytes == 0u) return;
    uint32_t w = (bytes > 65535u) ? 65535u : bytes;
    /* HEXAGON_V64_CREATE_H(dir=0, stride=w, width=w, height=1):
     * lo32 (r4) = (width << 16) | height, hi32 (r5) = (dir << 16) | stride. */
    uint64_t cfg = ((uint64_t)w << 32) | ((uint64_t)w << 16) | 1ULL;
    Q6_l2fetch_AP((void *)(uintptr_t)ptr, cfg);
}

void q4_dma_l2fetch_2d(const void *ptr, uint32_t width, uint32_t height, uint32_t stride) {
    if (!ptr || width == 0u || height == 0u) return;
    uint64_t cfg = (((uint64_t)stride & 0xFFFFULL) << 32) |
                   (((uint64_t)width  & 0xFFFFULL) << 16) |
                   ((uint64_t)height  & 0xFFFFULL);
    Q6_l2fetch_AP((void *)(uintptr_t)ptr, cfg);
}

static inline void q4_dma_release_line(const void *addr) {
    /* Ordering barrier required before handing descriptor to Hexagon v81 HW uDMA (#131/#134). */
    __asm__ volatile(" release(%0):at" : : "r"(addr) : "memory");
}

static inline void *q4_dma_slot_ptr(const q4_dma_ctx_t *d, uint32_t slot) {
    return (void *)((uint8_t *)d->desc_ring + (size_t)slot * 64u);
}

static inline void q4_fill_desc0_flush(q4_udma_desc0_t *desc, void *dst, const void *src,
                                       uint32_t bytes, int bypass_l2) {
    desc->next      = 0u;
    desc->length    = bytes & 0x00FFFFFFu;
    desc->desctype  = 0u; /* TYPE0 1D linear */
    desc->dstcomp   = 0u;
    desc->srccomp   = 0u;
    desc->dstbypass = bypass_l2 ? 1u : 0u;
    desc->srcbypass = bypass_l2 ? 1u : 0u; /* 1 => 75.36 GB/s DDR->VTCM! */
    desc->order     = 1u;
    desc->dstate    = 0u;
    desc->src       = (uint32_t)(uintptr_t)src;
    desc->dst       = (uint32_t)(uintptr_t)dst;
    /* Rule #3: Full 64B L1+L2 flush+invalidate so HW never sees stale dstate=1. */
    (void)qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)desc, (qurt_size_t)64u,
                               QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}

static inline void q4_fill_desc1_2d_flush(q4_udma_desc1_t *desc, void *dst_vtcm,
                                          const void *src_ddr, uint32_t row_size,
                                          uint32_t nrows, uint32_t src_stride,
                                          uint32_t dst_stride, int bypass_l2) {
    memset(desc, 0, sizeof(*desc));
    desc->next           = 0u;
    desc->length         = 0u;
    desc->desctype       = 1u; /* TYPE1 2D */
    desc->dstcomp        = 0u;
    desc->srccomp        = 0u;
    desc->dstbypass      = 0u; /* dst is VTCM */
    desc->srcbypass      = bypass_l2 ? 1u : 0u;
    desc->order          = 1u;
    desc->dstate         = 0u;
    desc->src            = (uint32_t)(uintptr_t)src_ddr;
    desc->dst            = (uint32_t)(uintptr_t)dst_vtcm;
    desc->allocation     = 0u;
    desc->padding        = 0u;
    desc->roiwidth       = row_size & 0xFFFFu;
    desc->roiheight      = nrows & 0xFFFFu;
    desc->srcstride      = src_stride & 0xFFFFu;
    desc->dststride      = dst_stride & 0xFFFFu;
    desc->srcwidthoffset = 0u;
    desc->dstwidthoffset = 0u;
    (void)qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)desc, (qurt_size_t)64u,
                               QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}

#if !defined(__HEXAGON_ARCH__) || (__HEXAGON_ARCH__ >= 81)
static inline void q4_fill_desc2d_va40_2d_flush(q4_udma_desc2d_v81_t *desc, void *dst_vtcm,
                                                uint64_t src_va64, uint32_t row_size,
                                                uint32_t nrows, uint32_t src_stride,
                                                uint32_t dst_stride, int bypass_l2) {
    memset(desc, 0, sizeof(*desc));
    desc->next       = 0u;
    desc->dst_stride = dst_stride & 0x00FFFFFFu;
    desc->desc_size  = 1u; /* 2D 32-byte descriptor */
    desc->dst_comp   = 0u;
    desc->src_comp   = 0u;
    desc->dst_bypass = 0u; /* dst is VTCM */
    desc->src_bypass = bypass_l2 ? 1u : 0u;
    desc->order      = 1u; /* strict write-before-done ordering for per-slot dmpoll */
    desc->done       = 0u;
    desc->src        = (uint32_t)(src_va64 & 0xFFFFFFFFULL);
    desc->dst        = (uint32_t)(uintptr_t)dst_vtcm;
    desc->desc_type  = Q4_UDMA_DESC_TYPE_2D_VA40; /* 10 = 40-bit extended VA (v81+) */
    desc->src_upper  = (uint32_t)((src_va64 >> 32) & 0xFFULL);
    desc->dst_upper  = 0u;
    desc->allocation = 0u;
    desc->reserved0  = 0u;
    desc->transform  = 0u;
    desc->row_size   = row_size & 0x00FFFFFFu;
    desc->nrows_lo   = nrows & 0xFFu;
    desc->nrows_hi   = (nrows >> 8) & 0xFFu;
    desc->src_stride = src_stride & 0x00FFFFFFu;
    desc->offset     = 0u;
    desc->reserved1  = 0u;
    (void)qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)desc, (qurt_size_t)64u,
                               QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}

static inline void q4_fill_desc2d_va40_flush(q4_udma_desc2d_v81_t *desc, void *dst_vtcm,
                                             uint64_t src_va64, uint32_t bytes, int bypass_l2) {
    q4_fill_desc2d_va40_2d_flush(desc, dst_vtcm, src_va64, bytes, 1u, bytes, bytes, bypass_l2);
}

static inline void q4_fill_desc2d_store_va40_flush(q4_udma_desc2d_v81_t *desc, uint64_t dst_va64,
                                                   const void *src_vtcm, uint32_t bytes,
                                                   int bypass_l2) {
    memset(desc, 0, sizeof(*desc));
    desc->next       = 0u;
    desc->dst_stride = bytes;
    desc->desc_size  = 1u; /* 2D 32-byte descriptor */
    desc->dst_comp   = 0u;
    desc->src_comp   = 0u;
    desc->dst_bypass = bypass_l2 ? 1u : 0u; /* dst is DDR */
    desc->src_bypass = 0u;                  /* src is VTCM */
    desc->order      = 1u;
    desc->done       = 0u;
    desc->src        = (uint32_t)(uintptr_t)src_vtcm;
    desc->dst        = (uint32_t)(dst_va64 & 0xFFFFFFFFULL);
    desc->desc_type  = Q4_UDMA_DESC_TYPE_2D_VA40; /* 10 = 40-bit extended VA (v81+) */
    desc->src_upper  = 0u;
    desc->dst_upper  = (uint32_t)((dst_va64 >> 32) & 0xFFULL);
    desc->allocation = 0u;
    desc->reserved0  = 0u;
    desc->transform  = 0u;
    desc->row_size   = bytes;
    desc->nrows_lo   = 1u;
    desc->nrows_hi   = 0u;
    desc->src_stride = bytes;
    desc->offset     = 0u;
    desc->reserved1  = 0u;
    (void)qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)desc, (qurt_size_t)64u,
                               QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}
#endif

int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                         const void *src_ddr, uint32_t bytes, int bypass_l2) {
    if (!d || !dst_vtcm || !src_ddr || bytes == 0u) return Q4_ERR_INVALID_ARG;

    if (d->backend == Q4_DMA_BACKEND_UDMA && slot < d->max_descs && bytes <= 0x00FFFFFFu) {
        q4_udma_desc0_t *desc = (q4_udma_desc0_t *)q4_dma_slot_ptr(d, slot);
        q4_fill_desc0_flush(desc, dst_vtcm, src_ddr, bytes, bypass_l2);
        /* Rule #1: caller thread MUST hold qurt_hvx_lock(QURT_HVX_MODE_128B). */
        q4_dma_pace_apply(q4_dma_pace_on_submit(&d->pace, bytes));
        q4_dma_release_line(desc);
        Q6_dmstart_A(desc);
        return Q4_OK;
    }

    memcpy(dst_vtcm, src_ddr, bytes);
    return Q4_OK;
}

static inline uint32_t q4_dma_mul_sat_u32(uint32_t a, uint32_t b) {
    uint64_t p = (uint64_t)a * (uint64_t)b;
    return (p > (uint64_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)p;
}

int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t prev_slot, uint32_t next_slot,
                   void *dst_vtcm, const void *src_ddr, uint32_t bytes, int bypass_l2) {
    if (!d || !dst_vtcm || !src_ddr || bytes == 0u) return Q4_ERR_INVALID_ARG;

    if (d->backend == Q4_DMA_BACKEND_UDMA &&
        prev_slot < d->max_descs && next_slot < d->max_descs &&
        bytes <= 0x00FFFFFFu) {
        void *prev = q4_dma_slot_ptr(d, prev_slot);
        q4_udma_desc0_t *next = (q4_udma_desc0_t *)q4_dma_slot_ptr(d, next_slot);
        q4_fill_desc0_flush(next, dst_vtcm, src_ddr, bytes, bypass_l2);
        q4_dma_pace_apply(q4_dma_pace_on_submit(&d->pace, bytes));
        q4_dma_release_line(next);
        Q6_dmlink_AA(prev, next);
        return Q4_OK;
    }

    /* Ordering guard: drain prev_slot before falling back to synchronous memcpy. */
    if (d->backend == Q4_DMA_BACKEND_UDMA) {
        if (prev_slot < d->max_descs) (void)q4_dma_wait_slot(d, prev_slot);
        else                          (void)q4_dma_wait_all(d);
    }
    memcpy(dst_vtcm, src_ddr, bytes);
    return Q4_OK;
}

int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                              uint64_t src_va64, uint32_t bytes, int bypass_l2) {
    if (!d || !dst_vtcm || src_va64 == 0ULL || bytes == 0u) return Q4_ERR_INVALID_ARG;
    if (!q4_va_is_ext40(src_va64)) {
        return q4_dma_copy_async_1d(d, slot, dst_vtcm,
                                    (const void *)(uintptr_t)src_va64, bytes, bypass_l2);
    }
    /* Extended 40-bit VA (sid=13): NEVER cast to 32-bit pointer or memcpy! */
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
    /* SM8750 (v79) uDMA does not support desc_type=10 (40-bit VA). */
    return Q4_ERR_DMA_FAULT;
#else
    if (d->backend != Q4_DMA_BACKEND_UDMA || slot >= d->max_descs ||
        bytes > Q4_UDMA_VA40_MAX_BYTES || (src_va64 >> 40) != 0ULL) {
        return Q4_ERR_DMA_FAULT;
    }
    q4_udma_desc2d_v81_t *desc = (q4_udma_desc2d_v81_t *)q4_dma_slot_ptr(d, slot);
    q4_fill_desc2d_va40_flush(desc, dst_vtcm, src_va64, bytes, bypass_l2);
    q4_dma_pace_apply(q4_dma_pace_on_submit(&d->pace, bytes));
    q4_dma_release_line(desc);
    Q6_dmstart_A(desc);
    return Q4_OK;
#endif
}

int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t prev_slot, uint32_t next_slot,
                        void *dst_vtcm, uint64_t src_va64, uint32_t bytes, int bypass_l2) {
    if (!d || !dst_vtcm || src_va64 == 0ULL || bytes == 0u) return Q4_ERR_INVALID_ARG;
    if (!q4_va_is_ext40(src_va64)) {
        return q4_dma_link_1d(d, prev_slot, next_slot, dst_vtcm,
                              (const void *)(uintptr_t)src_va64, bytes, bypass_l2);
    }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
    return Q4_ERR_DMA_FAULT;
#else
    if (d->backend != Q4_DMA_BACKEND_UDMA || prev_slot >= d->max_descs ||
        next_slot >= d->max_descs || bytes > Q4_UDMA_VA40_MAX_BYTES ||
        (src_va64 >> 40) != 0ULL) {
        return Q4_ERR_DMA_FAULT;
    }
    void *prev = q4_dma_slot_ptr(d, prev_slot);
    q4_udma_desc2d_v81_t *next = (q4_udma_desc2d_v81_t *)q4_dma_slot_ptr(d, next_slot);
    q4_fill_desc2d_va40_flush(next, dst_vtcm, src_va64, bytes, bypass_l2);
    q4_dma_pace_apply(q4_dma_pace_on_submit(&d->pace, bytes));
    q4_dma_release_line(next);
    Q6_dmlink_AA(prev, next);
    return Q4_OK;
#endif
}

int q4_dma_store_async_1d_va64(q4_dma_ctx_t *d, uint32_t slot, uint64_t dst_va64,
                               const void *src_vtcm, uint32_t bytes, int bypass_l2) {
    if (!d || !src_vtcm || dst_va64 == 0ULL || bytes == 0u) return Q4_ERR_INVALID_ARG;
    if (!q4_va_is_ext40(dst_va64)) {
        return q4_dma_copy_async_1d(d, slot, (void *)(uintptr_t)dst_va64,
                                    src_vtcm, bytes, bypass_l2);
    }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
    return Q4_ERR_DMA_FAULT;
#else
    if (d->backend != Q4_DMA_BACKEND_UDMA || slot >= d->max_descs ||
        bytes > Q4_UDMA_VA40_MAX_BYTES || (dst_va64 >> 40) != 0ULL) {
        return Q4_ERR_DMA_FAULT;
    }
    q4_udma_desc2d_v81_t *desc = (q4_udma_desc2d_v81_t *)q4_dma_slot_ptr(d, slot);
    q4_fill_desc2d_store_va40_flush(desc, dst_va64, src_vtcm, bytes, bypass_l2);
    q4_dma_pace_apply(q4_dma_pace_on_submit(&d->pace, bytes));
    q4_dma_release_line(desc);
    Q6_dmstart_A(desc);
    return Q4_OK;
#endif
}

int q4_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                              uint64_t src_va64, uint32_t row_size, uint32_t nrows,
                              uint32_t src_stride, uint32_t dst_stride, int bypass_l2) {
    if (!d || !dst_vtcm || src_va64 == 0ULL || row_size == 0u || nrows == 0u ||
        nrows > 65535u || src_stride < row_size || dst_stride < row_size) {
        return Q4_ERR_INVALID_ARG;
    }
    const int is_ext40 = q4_va_is_ext40(src_va64);
    const int fits_t1  = (!is_ext40 && row_size <= 65535u &&
                          src_stride <= 65535u && dst_stride <= 65535u) ? 1 : 0;

    if (d->backend == Q4_DMA_BACKEND_UDMA && slot < d->max_descs) {
        if (fits_t1) {
            q4_udma_desc1_t *desc = (q4_udma_desc1_t *)q4_dma_slot_ptr(d, slot);
            q4_fill_desc1_2d_flush(desc, dst_vtcm, (const void *)(uintptr_t)src_va64,
                                   row_size, nrows, src_stride, dst_stride, bypass_l2);
            q4_dma_pace_apply(q4_dma_pace_on_submit(&d->pace, q4_dma_mul_sat_u32(row_size, nrows)));
            q4_dma_release_line(desc);
            Q6_dmstart_A(desc);
            return Q4_OK;
        }
#if !defined(__HEXAGON_ARCH__) || (__HEXAGON_ARCH__ >= 81)
        if ((src_va64 >> 40) == 0ULL && row_size <= Q4_UDMA_VA40_MAX_BYTES &&
            src_stride <= Q4_UDMA_VA40_MAX_BYTES && dst_stride <= Q4_UDMA_VA40_MAX_BYTES) {
            q4_udma_desc2d_v81_t *desc = (q4_udma_desc2d_v81_t *)q4_dma_slot_ptr(d, slot);
            q4_fill_desc2d_va40_2d_flush(desc, dst_vtcm, src_va64, row_size, nrows,
                                         src_stride, dst_stride, bypass_l2);
            q4_dma_pace_apply(q4_dma_pace_on_submit(&d->pace, q4_dma_mul_sat_u32(row_size, nrows)));
            q4_dma_release_line(desc);
            Q6_dmstart_A(desc);
            return Q4_OK;
        }
#endif
    }

    if (is_ext40) return Q4_ERR_DMA_FAULT;
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src_va64;
    uint8_t       *dp = (uint8_t *)dst_vtcm;
    for (uint32_t r = 0u; r < nrows; ++r) {
        memcpy(dp + (size_t)r * dst_stride, sp + (size_t)r * src_stride, row_size);
    }
    return Q4_OK;
}

int q4_dma_link_2d_va64(q4_dma_ctx_t *d, uint32_t prev_slot, uint32_t next_slot,
                        void *dst_vtcm, uint64_t src_va64, uint32_t row_size,
                        uint32_t nrows, uint32_t src_stride, uint32_t dst_stride,
                        int bypass_l2) {
    if (!d || !dst_vtcm || src_va64 == 0ULL || row_size == 0u || nrows == 0u ||
        nrows > 65535u || src_stride < row_size || dst_stride < row_size) {
        return Q4_ERR_INVALID_ARG;
    }
    const int is_ext40 = q4_va_is_ext40(src_va64);
    const int fits_t1  = (!is_ext40 && row_size <= 65535u &&
                          src_stride <= 65535u && dst_stride <= 65535u) ? 1 : 0;

    if (d->backend == Q4_DMA_BACKEND_UDMA &&
        prev_slot < d->max_descs && next_slot < d->max_descs) {
        void *prev = q4_dma_slot_ptr(d, prev_slot);
        if (fits_t1) {
            q4_udma_desc1_t *next = (q4_udma_desc1_t *)q4_dma_slot_ptr(d, next_slot);
            q4_fill_desc1_2d_flush(next, dst_vtcm, (const void *)(uintptr_t)src_va64,
                                   row_size, nrows, src_stride, dst_stride, bypass_l2);
            q4_dma_pace_apply(q4_dma_pace_on_submit(&d->pace, q4_dma_mul_sat_u32(row_size, nrows)));
            q4_dma_release_line(next);
            Q6_dmlink_AA(prev, next);
            return Q4_OK;
        }
#if !defined(__HEXAGON_ARCH__) || (__HEXAGON_ARCH__ >= 81)
        if ((src_va64 >> 40) == 0ULL && row_size <= Q4_UDMA_VA40_MAX_BYTES &&
            src_stride <= Q4_UDMA_VA40_MAX_BYTES && dst_stride <= Q4_UDMA_VA40_MAX_BYTES) {
            q4_udma_desc2d_v81_t *next = (q4_udma_desc2d_v81_t *)q4_dma_slot_ptr(d, next_slot);
            q4_fill_desc2d_va40_2d_flush(next, dst_vtcm, src_va64, row_size, nrows,
                                         src_stride, dst_stride, bypass_l2);
            q4_dma_pace_apply(q4_dma_pace_on_submit(&d->pace, q4_dma_mul_sat_u32(row_size, nrows)));
            q4_dma_release_line(next);
            Q6_dmlink_AA(prev, next);
            return Q4_OK;
        }
#endif
    }

    if (is_ext40) return Q4_ERR_DMA_FAULT;
    if (d->backend == Q4_DMA_BACKEND_UDMA) {
        if (prev_slot < d->max_descs) (void)q4_dma_wait_slot(d, prev_slot);
        else                          (void)q4_dma_wait_all(d);
    }
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src_va64;
    uint8_t       *dp = (uint8_t *)dst_vtcm;
    for (uint32_t r = 0u; r < nrows; ++r) {
        memcpy(dp + (size_t)r * dst_stride, sp + (size_t)r * src_stride, row_size);
    }
    return Q4_OK;
}

uint32_t q4_dma_poll(const q4_dma_ctx_t *d) {
    if (d && d->backend == Q4_DMA_BACKEND_UDMA) {
        return (uint32_t)Q6_R_dmpoll();
    }
    return 0u;
}

/* Wave 1K/150 2A-2: Non-draining per-slot completion wait (MobiInfer#230 concept).
 * Polls Q6_R_dmpoll() + descriptor bit 31 (dstate/done) on slot's dedicated 64B line
 * so a linked successor (dmlink) keeps streaming DDR->VTCM without draining to idle! */
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) {
    if (!d || d->backend != Q4_DMA_BACKEND_UDMA) return 0u;
    if (slot >= d->max_descs) return q4_dma_wait_all(d);
    const int pace_time = q4_dma_pace_want_timing(&d->pace);
    const uint64_t t0   = q4_read_pcycles();
    void *desc_line = q4_dma_slot_ptr(d, slot);
    volatile const uint32_t *w1 = (volatile const uint32_t *)((const uint8_t *)desc_line + 4u);
    uint32_t st = 0u;
    uint32_t spins = 0u;
    for (;;) {
        st = (uint32_t)Q6_R_dmpoll();
        const uint32_t engine_st = st & 3u;
        if (engine_st == 0u || engine_st == 3u) {
            /* Engine idle (all queued descriptors done) or hardware error */
            break;
        }
        (void)qurt_mem_cache_clean((qurt_addr_t)(uintptr_t)desc_line, (qurt_size_t)64u,
                                   QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        if ((*w1 & 0x80000000u) != 0u) {
            /* Target slot completed (order=1 guarantees data visible before done=1) */
            break;
        }
        /* Bounded watchdog (~1 s @ 2 GHz): prevents infinite hang if waited on an unlaunched slot. */
        if ((++spins & 0xFFFu) == 0u) {
            const uint64_t now = q4_read_pcycles();
            if (now > t0 && (now - t0) > 2000000000ULL) {
                st = q4_dma_wait_all(d);
                return st;
            }
        }
        __asm__ volatile("pause(#16)" ::: "memory");
    }
    __asm__ volatile("syncht" ::: "memory");
    if (pace_time) {
        const uint64_t t1 = q4_read_pcycles();
        (void)q4_dma_pace_on_wait_done(&d->pace, (t1 >= t0) ? (t1 - t0) : 0ULL);
    }
    return st;
}

uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) {
    if (d && d->backend == Q4_DMA_BACKEND_UDMA) {
        const int pace_time = q4_dma_pace_want_timing(&d->pace);
        const uint64_t t0   = pace_time ? q4_read_pcycles() : 0ULL;
        uint32_t st = (uint32_t)Q6_R_dmwait();
        (void)qurt_user_dma_dmsyncht();
        if (pace_time) {
            const uint64_t t1 = q4_read_pcycles();
            (void)q4_dma_pace_on_wait_done(&d->pace, (t1 >= t0) ? (t1 - t0) : 0ULL);
        }
        return st;
    }
    return 0u;
}

static inline void q4_dcache_op_aligned(const void *ptr, size_t bytes, qurt_mem_cache_op_t op) {
    if (!ptr || bytes == 0u) return;
    /* Round out to full 64B L1D/L2 cachelines; qurt_mem_cache_clean executes syncht on v60+.
     * Note (NG-ISA-10 / #71): FASTRPC_MAP_FD + HAP_mmap_get maps DMA-BUFs WB-cached in
     * Hexagon's non-snooped L1D/L2 even when allocated RPCMEM_FLAG_UNCACHED on ARM64! */
    uintptr_t raw   = (uintptr_t)ptr;
    uintptr_t start = raw & ~(uintptr_t)63u;
    uintptr_t end_r = raw + bytes;
    if (end_r < raw) end_r = ~(uintptr_t)63u;
    uintptr_t end   = (end_r + 63u) & ~(uintptr_t)63u;
    if (end <= start) end = start + 64u;
    (void)qurt_mem_cache_clean((qurt_addr_t)start, (qurt_size_t)(end - start),
                               op, QURT_MEM_DCACHE);
}

void q4_dcache_invalidate(const void *ptr, size_t bytes) {
    q4_dcache_op_aligned(ptr, bytes, QURT_MEM_CACHE_INVALIDATE);
}

void q4_dcache_clean(const void *ptr, size_t bytes) {
    q4_dcache_op_aligned(ptr, bytes, QURT_MEM_CACHE_FLUSH_INVALIDATE);
}

void q4_dcache_flush_inv(const void *ptr, size_t bytes) {
    q4_dcache_op_aligned(ptr, bytes, QURT_MEM_CACHE_FLUSH_INVALIDATE);
}
