/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * dsp/q4_cdsp_hypervisor.c — Unified Single-PD CDSP Multi-Modality Hypervisor
 *
 * Implements:
 *   1. Deterministic 4 MiB TLB-page-safe (NG-HW-4MB-PAGE) VTCM partition planner
 *      and formal validator across 4 MiB (fallback), 8 MiB (v79/v81 SM8850), and
 *      12 MiB (v85 SM8975) tiers for all 6 active compute modalities.
 *   2. Atomic single-PD intra-VTCM modality switcher (< 0.1 ms, zero dual-PD
 *      VTCM deadlock, monotonic lease generations, stale-lease rejection).
 *   3. Gate 3E-1 (#2095)-immune DCVS/CENG MIN idle power step-down with ZERO
 *      calls to HAP_power_set_HMX_v2(FALSE) or HAP_power_set_HVX(FALSE) while
 *      VTCM is acquired, plus zero-leak vote accounting on shutdown.
 *   4. Lock-free <= 20 ms preemption polling for Voice barge-in turn-taking.
 *   5. Safe DDR-only dcache wrappers rejecting VTCM range cache operations.
 */
#include "q4_cdsp_hypervisor.h"

#include <string.h>

#ifdef __hexagon__
static inline uint64_t hyp_default_pcycles(void) {
    uint64_t c = 0ULL;
    __asm__ volatile("%0 = c15:14" : "=r"(c));
    return c;
}
static inline void hyp_default_vtcm_fence(void) {
    __asm__ volatile("syncht" ::: "memory");
}
static inline void hyp_cpu_relax(void) {
    __asm__ volatile("pause(#4)" ::: "memory");
}
#else
static inline uint64_t hyp_default_pcycles(void) {
    return 0ULL;
}
static _Atomic uint32_t g_hyp_host_fence = 0u;
static inline void hyp_default_vtcm_fence(void) {
    (void)atomic_fetch_add_explicit(&g_hyp_host_fence, 0u, memory_order_seq_cst);
}
static inline void hyp_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    (void)atomic_load_explicit(&g_hyp_host_fence, memory_order_acquire);
#endif
}
#endif

static inline void hyp_lock(q4_cdsp_hypervisor_t *h) {
    while (atomic_exchange_explicit(&h->lock, 1u, memory_order_acquire) != 0u) {
        while (atomic_load_explicit(&h->lock, memory_order_relaxed) != 0u) {
            hyp_cpu_relax();
        }
    }
}

static inline void hyp_unlock(q4_cdsp_hypervisor_t *h) {
    atomic_store_explicit(&h->lock, 0u, memory_order_release);
}

static inline uint32_t hyp_clamp_idle_ms(uint32_t ms) {
    return (ms > Q4_HYP_MAX_IDLE_TIMEOUT_MS) ? Q4_HYP_MAX_IDLE_TIMEOUT_MS : ms;
}

static inline bool hyp_is_pow2(uint32_t x) {
    return (x != 0u) && ((x & (x - 1u)) == 0u);
}

static inline uint64_t hyp_sat_add_u64(uint64_t a, uint64_t b) {
    return (UINT64_MAX - a < b) ? UINT64_MAX : (a + b);
}

static inline uint64_t hyp_read_pcycles(const q4_cdsp_hypervisor_t *h) {
    if (h && h->ops.read_pcycles) {
        return h->ops.read_pcycles(h->ops_ctx);
    }
    return hyp_default_pcycles();
}

static inline void hyp_do_vtcm_fence(const q4_cdsp_hypervisor_t *h) {
    if (h && h->ops.vtcm_fence) {
        h->ops.vtcm_fence(h->ops_ctx);
    } else {
        hyp_default_vtcm_fence();
    }
}

/* =========================================================================
 * 1. 4 MiB TLB-Page-Safe VTCM Partition Planner & Formal Validator
 * ========================================================================= */

static int hyp_vtcm_add_region(q4_hyp_vtcm_plan_t *plan,
                               uint32_t *cur_off,
                               const char *name,
                               uint32_t size,
                               uint32_t align,
                               uint32_t flags) {
    if (!plan || !cur_off || !name || size == 0u || !hyp_is_pow2(align)) {
        return Q4_HYP_ERR_ARG;
    }
    if (plan->region_count >= Q4_HYP_MAX_VTCM_REGIONS) {
        return Q4_HYP_ERR_VTCM;
    }

    const int guard_4mb = ((flags & (Q4_HYP_REGION_FLAG_HMX | Q4_HYP_REGION_FLAG_BIAS)) != 0u) ? 1 : 0;
    const uintptr_t base = plan->vtcm_base;
    const uintptr_t end  = base + (uintptr_t)plan->vtcm_total_bytes;
    if (end < base) return Q4_HYP_ERR_VTCM;

    uintptr_t raw = base + (uintptr_t)(*cur_off);
    if (raw < base) return Q4_HYP_ERR_VTCM;

    uintptr_t p = (raw + (uintptr_t)(align - 1u)) & ~(uintptr_t)(align - 1u);
    if (p < raw) return Q4_HYP_ERR_VTCM;

    if (guard_4mb) {
        const uintptr_t page_sz    = (uintptr_t)Q4_HYP_VTCM_4MB_PAGE_BYTES;
        const uintptr_t page_mask  = (uintptr_t)Q4_HYP_VTCM_4MB_PAGE_MASK;
        const uintptr_t tail_guard = (uintptr_t)Q4_HYP_VTCM_4MB_TAIL_GUARD;

        if ((uintptr_t)size > page_sz - tail_guard) {
            return Q4_HYP_ERR_4MB_GUARD;
        }
        uintptr_t next_page = (p & ~page_mask) + page_sz;
        if (next_page < p) return Q4_HYP_ERR_4MB_GUARD;

        if (p + (uintptr_t)size < p || p + (uintptr_t)size + tail_guard < p) {
            return Q4_HYP_ERR_4MB_GUARD;
        }
        if (p + (uintptr_t)size + tail_guard > next_page) {
            /* Advance cleanly to the start of the next 4 MiB TLB page. */
            p = (next_page + (uintptr_t)(align - 1u)) & ~(uintptr_t)(align - 1u);
            if (p < next_page) return Q4_HYP_ERR_4MB_GUARD;
            next_page = (p & ~page_mask) + page_sz;
            if (next_page < p || p + (uintptr_t)size + tail_guard > next_page) {
                return Q4_HYP_ERR_4MB_GUARD;
            }
        }
    }

    if (p + (uintptr_t)size < p || p + (uintptr_t)size > end) {
        return Q4_HYP_ERR_VTCM;
    }

    const uint32_t off = (uint32_t)(p - base);
    q4_hyp_vtcm_region_t *r = &plan->regions[plan->region_count++];
    r->name   = name;
    r->offset = off;
    r->size   = size;
    r->align  = align;
    r->flags  = flags;

    *cur_off = off + size;
    if (*cur_off > plan->used_bytes) {
        plan->used_bytes = *cur_off;
    }
    return Q4_HYP_OK;
}

typedef struct {
    const char *name;
    uint32_t    size_kib;
    uint32_t    align;
    uint32_t    flags;
} hyp_reg_spec_t;

static int hyp_vtcm_emit_specs(q4_hyp_vtcm_plan_t *plan,
                               const hyp_reg_spec_t *specs,
                               uint32_t count) {
    uint32_t cur = plan->pinned_bytes;
    for (uint32_t i = 0u; i < count; ++i) {
        int rc = hyp_vtcm_add_region(plan,
                                     &cur,
                                     specs[i].name,
                                     specs[i].size_kib * 1024u,
                                     specs[i].align,
                                     specs[i].flags);
        if (rc != Q4_HYP_OK) return rc;
    }
    return Q4_HYP_OK;
}

int q4_hyp_vtcm_validate_plan(const q4_hyp_vtcm_plan_t *plan) {
    if (!plan) return Q4_HYP_ERR_ARG;
    if (!q4_hyp_modality_is_valid(plan->modality)) return Q4_HYP_ERR_ARG;
    if (plan->vtcm_base == 0u || (plan->vtcm_base & (Q4_HYP_ALIGN_HMX_CROUTON - 1u)) != 0u) {
        return Q4_HYP_ERR_ALIGN;
    }
    if (plan->vtcm_total_bytes < Q4_HYP_VTCM_MIN_BYTES) {
        return Q4_HYP_ERR_VTCM;
    }
    if (plan->vtcm_base + (uintptr_t)plan->vtcm_total_bytes < plan->vtcm_base) {
        return Q4_HYP_ERR_VTCM;
    }
    if (plan->pinned_bytes < Q4_HYP_VTCM_PINNED_BYTES ||
        plan->pinned_bytes >= plan->vtcm_total_bytes) {
        return Q4_HYP_ERR_VTCM;
    }
    if (plan->region_count > Q4_HYP_MAX_VTCM_REGIONS) {
        return Q4_HYP_ERR_VTCM;
    }
    if (plan->modality == Q4_HYP_MOD_IDLE) {
        return (plan->region_count == 0u) ? Q4_HYP_OK : Q4_HYP_ERR_STATE;
    }
    if (plan->region_count == 0u) {
        return Q4_HYP_ERR_VTCM;
    }

    const uintptr_t base = plan->vtcm_base;
    const uintptr_t page_mask = (uintptr_t)Q4_HYP_VTCM_4MB_PAGE_MASK;
    const uintptr_t page_sz   = (uintptr_t)Q4_HYP_VTCM_4MB_PAGE_BYTES;
    const uintptr_t guard_sz  = (uintptr_t)Q4_HYP_VTCM_4MB_TAIL_GUARD;

    for (uint32_t i = 0u; i < plan->region_count; ++i) {
        const q4_hyp_vtcm_region_t *ri = &plan->regions[i];
        if (!ri->name || ri->size == 0u || !hyp_is_pow2(ri->align)) {
            return Q4_HYP_ERR_ARG;
        }
        if (ri->offset < plan->pinned_bytes) {
            return Q4_HYP_ERR_OVERLAP;
        }
        if (ri->offset > plan->vtcm_total_bytes || ri->size > plan->vtcm_total_bytes - ri->offset) {
            return Q4_HYP_ERR_VTCM;
        }

        const uintptr_t addr = base + (uintptr_t)ri->offset;
        if (addr < base) return Q4_HYP_ERR_VTCM;
        if ((addr & (uintptr_t)(ri->align - 1u)) != 0u) {
            return Q4_HYP_ERR_ALIGN;
        }
        if ((ri->flags & Q4_HYP_REGION_FLAG_HMX) != 0u && ri->align < Q4_HYP_ALIGN_HMX_CROUTON) {
            return Q4_HYP_ERR_ALIGN;
        }
        if ((ri->flags & Q4_HYP_REGION_FLAG_BIAS) != 0u && ri->align < Q4_HYP_ALIGN_HMX_BIAS) {
            return Q4_HYP_ERR_ALIGN;
        }
        if ((ri->flags & Q4_HYP_REGION_FLAG_HVX) != 0u && ri->align < Q4_HYP_ALIGN_HVX) {
            return Q4_HYP_ERR_ALIGN;
        }

        /* Formal 4 MiB TLB-page boundary + 8 KiB tail guard proof for every HMX/bias region */
        if ((ri->flags & (Q4_HYP_REGION_FLAG_HMX | Q4_HYP_REGION_FLAG_BIAS)) != 0u) {
            if ((uintptr_t)ri->size > page_sz - guard_sz) {
                return Q4_HYP_ERR_4MB_GUARD;
            }
            const uintptr_t page_start = addr & ~page_mask;
            const uintptr_t page_limit = page_start + page_sz;
            if (page_limit < page_start) return Q4_HYP_ERR_4MB_GUARD;
            if (addr + (uintptr_t)ri->size < addr ||
                addr + (uintptr_t)ri->size + guard_sz < addr) {
                return Q4_HYP_ERR_4MB_GUARD;
            }
            if (addr + (uintptr_t)ri->size + guard_sz > page_limit) {
                return Q4_HYP_ERR_4MB_GUARD;
            }
        }

        /* Pairwise non-overlap check across all regions */
        const uint32_t i_start = ri->offset;
        const uint32_t i_end   = ri->offset + ri->size;
        for (uint32_t j = i + 1u; j < plan->region_count; ++j) {
            const q4_hyp_vtcm_region_t *rj = &plan->regions[j];
            const uint32_t j_start = rj->offset;
            const uint32_t j_end   = rj->offset + rj->size;
            if (i_start < j_end && j_start < i_end) {
                return Q4_HYP_ERR_OVERLAP;
            }
        }
    }

    return Q4_HYP_OK;
}

int q4_hyp_vtcm_plan_modality(uintptr_t vtcm_base,
                              uint32_t vtcm_bytes,
                              q4_hyp_modality_t modality,
                              q4_hyp_vtcm_plan_t *out_plan) {
    if (!out_plan) return Q4_HYP_ERR_ARG;
    memset(out_plan, 0, sizeof(*out_plan));

    if (!q4_hyp_modality_is_valid(modality)) return Q4_HYP_ERR_ARG;
    if (vtcm_base == 0u || (vtcm_base & (Q4_HYP_ALIGN_HMX_CROUTON - 1u)) != 0u) {
        return Q4_HYP_ERR_ALIGN;
    }
    if (vtcm_bytes < Q4_HYP_VTCM_MIN_BYTES) {
        return Q4_HYP_ERR_VTCM;
    }
    if (vtcm_base + (uintptr_t)vtcm_bytes < vtcm_base) {
        return Q4_HYP_ERR_VTCM;
    }

    const uint8_t tier_mb = q4_hyp_vtcm_tier_mb(vtcm_bytes);

    out_plan->modality         = modality;
    out_plan->vtcm_base        = vtcm_base;
    out_plan->vtcm_total_bytes = vtcm_bytes;
    out_plan->pinned_bytes     = Q4_HYP_VTCM_PINNED_BYTES;
    out_plan->used_bytes       = Q4_HYP_VTCM_PINNED_BYTES;
    out_plan->tier_mb          = tier_mb;

    if (modality == Q4_HYP_MOD_IDLE) {
        out_plan->valid = 1u;
        return Q4_HYP_OK;
    }

    /* Modality-specific 4 MiB TLB-page-safe layouts across 4 / 8 / 12 MiB tiers.
     * HMX regions carry Q4_HYP_REGION_FLAG_HMX (2048B align + 4 MiB page + 8 KiB tail guard). */
    const uint32_t F_HMX  = Q4_HYP_REGION_FLAG_HMX;
    const uint32_t F_BIAS = Q4_HYP_REGION_FLAG_BIAS;
    const uint32_t F_HVX  = Q4_HYP_REGION_FLAG_HVX;

    int rc = Q4_HYP_OK;
    if (modality == Q4_HYP_MOD_AUDIO_ASR || modality == Q4_HYP_MOD_AUDIO_TTS) {
        static const hyp_reg_spec_t k_audio_8m[] = {
            { "wgt_crot_0",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_crot_1",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_raw_0",       768u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "wgt_raw_1",       768u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
            { "act_u16_rm",      256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "act_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "act_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_1",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "attn_tile",      1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "conv_scratch",    512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "epilogue_f32",    512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "worker_scratch",  384u, Q4_HYP_ALIGN_HVX,         F_HVX  },
        };
        static const hyp_reg_spec_t k_audio_8m_misaligned[] = {
            { "wgt_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_raw_0",       512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "wgt_raw_1",       512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
            { "act_u16_rm",      256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "act_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "act_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_1",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "attn_tile",       512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "conv_scratch",    256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "epilogue_f32",    256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "worker_scratch",  256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
        };
        static const hyp_reg_spec_t k_audio_2m[] = {
            { "wgt_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_crot_1",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_raw_0",       128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "wgt_raw_1",       128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
            { "act_u16_rm",      128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "act_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "act_crot_1",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_1",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "attn_tile",       192u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "conv_scratch",     64u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "epilogue_f32",     64u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "worker_scratch",   64u, Q4_HYP_ALIGN_HVX,         F_HVX  },
        };
        static const hyp_reg_spec_t k_audio_2m_misaligned[] = {
            { "wgt_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_crot_1",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_raw_0",       128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "wgt_raw_1",       128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
            { "act_u16_rm",      128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "act_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "act_crot_1",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_0",       64u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_1",       64u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "attn_tile",       128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "conv_scratch",     64u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "epilogue_f32",     64u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "worker_scratch",   64u, Q4_HYP_ALIGN_HVX,         F_HVX  },
        };
        if (tier_mb == 12u) {
            static const hyp_reg_spec_t k_audio_12m[] = {
                { "wgt_crot_0",     1536u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",     1536u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_u16_rm",      512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "act_crot_0",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "act_crot_1",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_raw_0",       512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "attn_tile",      1536u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_raw_1",       512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "conv_scratch",    512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "epilogue_f32",    512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_audio_12m,
                                     (uint32_t)(sizeof(k_audio_12m) / sizeof(k_audio_12m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_audio_8m,
                                         (uint32_t)(sizeof(k_audio_8m) / sizeof(k_audio_8m[0])));
            }
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_audio_8m_misaligned,
                                         (uint32_t)(sizeof(k_audio_8m_misaligned) /
                                                    sizeof(k_audio_8m_misaligned[0])));
            }
        } else if (tier_mb == 8u) {
            rc = hyp_vtcm_emit_specs(out_plan, k_audio_8m,
                                     (uint32_t)(sizeof(k_audio_8m) / sizeof(k_audio_8m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_audio_8m_misaligned,
                                         (uint32_t)(sizeof(k_audio_8m_misaligned) /
                                                    sizeof(k_audio_8m_misaligned[0])));
            }
        } else if (tier_mb == 4u) {
            static const hyp_reg_spec_t k_audio_4m[] = {
                { "wgt_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_raw_0",       256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "wgt_raw_1",       256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_u16_rm",      128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "act_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "act_crot_1",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_1",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",       512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "conv_scratch",    256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "epilogue_f32",    256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_audio_4m,
                                     (uint32_t)(sizeof(k_audio_4m) / sizeof(k_audio_4m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_audio_2m,
                                         (uint32_t)(sizeof(k_audio_2m) / sizeof(k_audio_2m[0])));
            }
        } else {
            rc = hyp_vtcm_emit_specs(out_plan, k_audio_2m,
                                     (uint32_t)(sizeof(k_audio_2m) / sizeof(k_audio_2m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_audio_2m_misaligned,
                                         (uint32_t)(sizeof(k_audio_2m_misaligned) /
                                                    sizeof(k_audio_2m_misaligned[0])));
            }
        }
    } else if (modality == Q4_HYP_MOD_LLM) {
        static const hyp_reg_spec_t k_llm_8m[] = {
            { "expert_buf_0",   2048u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "expert_buf_1",   1920u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "act_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "act_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_1",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
            { "epilogue_f32",    512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "worker_scratch",  512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
        };
        static const hyp_reg_spec_t k_llm_8m_compact[] = {
            { "expert_buf_0",   1536u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "expert_buf_1",   1536u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "act_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "act_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_1",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
            { "epilogue_f32",    256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "worker_scratch",  256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
        };
        if (tier_mb == 12u) {
            static const hyp_reg_spec_t k_llm_12m[] = {
                { "expert_buf_0",   3072u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "expert_buf_1",   3072u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "act_crot_0",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "act_crot_1",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_0",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_1",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",      128u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "epilogue_f32",    512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_llm_12m,
                                     (uint32_t)(sizeof(k_llm_12m) / sizeof(k_llm_12m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_llm_8m,
                                         (uint32_t)(sizeof(k_llm_8m) / sizeof(k_llm_8m[0])));
            }
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_llm_8m_compact,
                                         (uint32_t)(sizeof(k_llm_8m_compact) / sizeof(k_llm_8m_compact[0])));
            }
        } else if (tier_mb == 8u) {
            rc = hyp_vtcm_emit_specs(out_plan, k_llm_8m,
                                     (uint32_t)(sizeof(k_llm_8m) / sizeof(k_llm_8m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_llm_8m_compact,
                                         (uint32_t)(sizeof(k_llm_8m_compact) /
                                                    sizeof(k_llm_8m_compact[0])));
            }
        } else if (tier_mb == 4u) {
            static const hyp_reg_spec_t k_llm_4m[] = {
                { "expert_buf_0",   1024u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "expert_buf_1",   1024u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "act_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "epilogue_f32",    256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            static const hyp_reg_spec_t k_llm_4m_misaligned[] = {
                { "expert_buf_0",    512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "expert_buf_1",    512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "act_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "epilogue_f32",    256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_llm_4m,
                                     (uint32_t)(sizeof(k_llm_4m) / sizeof(k_llm_4m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_llm_4m_misaligned,
                                         (uint32_t)(sizeof(k_llm_4m_misaligned) /
                                                    sizeof(k_llm_4m_misaligned[0])));
            }
        } else {
            static const hyp_reg_spec_t k_llm_2m[] = {
                { "expert_buf_0",    384u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "expert_buf_1",    384u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "act_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "epilogue_f32",    128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            static const hyp_reg_spec_t k_llm_2m_misaligned[] = {
                { "expert_buf_0",    256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "expert_buf_1",    256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "act_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",       64u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "epilogue_f32",    128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_llm_2m,
                                     (uint32_t)(sizeof(k_llm_2m) / sizeof(k_llm_2m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_llm_2m_misaligned,
                                         (uint32_t)(sizeof(k_llm_2m_misaligned) /
                                                    sizeof(k_llm_2m_misaligned[0])));
            }
        }
    } else if (modality == Q4_HYP_MOD_VIT) {
        static const hyp_reg_spec_t k_vit_8m[] = {
            { "wgt_raw_0",      1536u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "wgt_raw_1",      1536u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "wgt_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
            { "wgt_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "act_crot",       1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "attn_tile",      1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_f32",        1024u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "misc",            384u, Q4_HYP_ALIGN_HVX,         F_HVX  },
        };
        static const hyp_reg_spec_t k_vit_8m_compact[] = {
            { "wgt_raw_0",      1024u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "wgt_raw_1",      1024u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "wgt_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
            { "act_crot",        768u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "attn_tile",       768u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_f32",         768u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "misc",            256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
        };
        if (tier_mb == 12u) {
            static const hyp_reg_spec_t k_vit_12m[] = {
                { "wgt_raw_0",      2048u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "wgt_raw_1",      2048u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "wgt_crot_0",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "act_crot",       1536u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "attn_tile",      1536u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_f32",        1536u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "misc",            512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_vit_12m,
                                     (uint32_t)(sizeof(k_vit_12m) / sizeof(k_vit_12m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_vit_8m,
                                         (uint32_t)(sizeof(k_vit_8m) / sizeof(k_vit_8m[0])));
            }
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_vit_8m_compact,
                                         (uint32_t)(sizeof(k_vit_8m_compact) / sizeof(k_vit_8m_compact[0])));
            }
        } else if (tier_mb == 8u) {
            rc = hyp_vtcm_emit_specs(out_plan, k_vit_8m,
                                     (uint32_t)(sizeof(k_vit_8m) / sizeof(k_vit_8m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_vit_8m_compact,
                                         (uint32_t)(sizeof(k_vit_8m_compact) /
                                                    sizeof(k_vit_8m_compact[0])));
            }
        } else if (tier_mb == 4u) {
            static const hyp_reg_spec_t k_vit_4m[] = {
                { "wgt_raw_0",       768u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "wgt_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot",        512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",       512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_f32",         512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "misc",            256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            static const hyp_reg_spec_t k_vit_4m_misaligned[] = {
                { "wgt_raw_0",       512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "wgt_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot",        256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",       384u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_f32",         256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "misc",            256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_vit_4m,
                                     (uint32_t)(sizeof(k_vit_4m) / sizeof(k_vit_4m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_vit_4m_misaligned,
                                         (uint32_t)(sizeof(k_vit_4m_misaligned) /
                                                    sizeof(k_vit_4m_misaligned[0])));
            }
        } else {
            static const hyp_reg_spec_t k_vit_2m[] = {
                { "wgt_raw_0",       384u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "wgt_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot",        256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",       384u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_f32",         256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "misc",            128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            static const hyp_reg_spec_t k_vit_2m_misaligned[] = {
                { "wgt_raw_0",       256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "wgt_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot",        128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",       128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_f32",         128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "misc",            128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_vit_2m,
                                     (uint32_t)(sizeof(k_vit_2m) / sizeof(k_vit_2m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_vit_2m_misaligned,
                                         (uint32_t)(sizeof(k_vit_2m_misaligned) /
                                                    sizeof(k_vit_2m_misaligned[0])));
            }
        }
    } else if (modality == Q4_HYP_MOD_DIT) {
        static const hyp_reg_spec_t k_dit_8m[] = {
            { "wgt_crot_0",     1536u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_crot_1",     1536u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "bias_banks",      128u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
            { "act_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "act_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "attn_tile",      1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "epilogue_f32",    512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "worker_scratch",  512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
        };
        static const hyp_reg_spec_t k_dit_8m_compact[] = {
            { "wgt_crot_0",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_crot_1",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "bias_banks",      128u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
            { "act_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "act_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_1",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "attn_tile",       512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "epilogue_f32",    512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "worker_scratch",  256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
        };
        if (tier_mb == 12u) {
            static const hyp_reg_spec_t k_dit_12m[] = {
                { "wgt_crot_0",     1536u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",     1536u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",      128u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot_0",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "act_crot_1",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",      1536u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "epilogue_f32",   1024u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  768u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_dit_12m,
                                     (uint32_t)(sizeof(k_dit_12m) / sizeof(k_dit_12m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_dit_8m,
                                         (uint32_t)(sizeof(k_dit_8m) / sizeof(k_dit_8m[0])));
            }
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_dit_8m_compact,
                                         (uint32_t)(sizeof(k_dit_8m_compact) / sizeof(k_dit_8m_compact[0])));
            }
        } else if (tier_mb == 8u) {
            rc = hyp_vtcm_emit_specs(out_plan, k_dit_8m,
                                     (uint32_t)(sizeof(k_dit_8m) / sizeof(k_dit_8m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_dit_8m_compact,
                                         (uint32_t)(sizeof(k_dit_8m_compact) /
                                                    sizeof(k_dit_8m_compact[0])));
            }
        } else if (tier_mb == 4u) {
            static const hyp_reg_spec_t k_dit_4m[] = {
                { "wgt_crot_0",      768u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",      768u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",       512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "epilogue_f32",    256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            static const hyp_reg_spec_t k_dit_4m_misaligned[] = {
                { "wgt_crot_0",      384u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",      384u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",       256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "epilogue_f32",    256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_dit_4m,
                                     (uint32_t)(sizeof(k_dit_4m) / sizeof(k_dit_4m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_dit_4m_misaligned,
                                         (uint32_t)(sizeof(k_dit_4m_misaligned) /
                                                    sizeof(k_dit_4m_misaligned[0])));
            }
        } else {
            static const hyp_reg_spec_t k_dit_2m[] = {
                { "wgt_crot_0",      384u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",      384u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",       256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "epilogue_f32",    128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            static const hyp_reg_spec_t k_dit_2m_misaligned[] = {
                { "wgt_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",       64u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",       128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "epilogue_f32",    128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_dit_2m,
                                     (uint32_t)(sizeof(k_dit_2m) / sizeof(k_dit_2m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_dit_2m_misaligned,
                                         (uint32_t)(sizeof(k_dit_2m_misaligned) /
                                                    sizeof(k_dit_2m_misaligned[0])));
            }
        }
    } else {
        /* Q4_HYP_MOD_OCR */
        static const hyp_reg_spec_t k_ocr_8m[] = {
            { "wgt_crot_0",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_crot_1",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_raw_0",       768u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "wgt_raw_1",       768u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
            { "act_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "act_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_1",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "attn_tile",      1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "epilogue_f32",    512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "worker_scratch",  512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
        };
        static const hyp_reg_spec_t k_ocr_8m_compact[] = {
            { "wgt_crot_0",      768u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "wgt_crot_1",      768u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
            { "act_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "act_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "out_crot_1",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "attn_tile",       512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
            { "epilogue_f32",    512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            { "worker_scratch",  256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
        };
        if (tier_mb == 12u) {
            static const hyp_reg_spec_t k_ocr_12m[] = {
                { "wgt_crot_0",     1536u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",     1536u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot_0",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "act_crot_1",     1024u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",      1536u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "epilogue_f32",    768u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  512u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_ocr_12m,
                                     (uint32_t)(sizeof(k_ocr_12m) / sizeof(k_ocr_12m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_ocr_8m,
                                         (uint32_t)(sizeof(k_ocr_8m) / sizeof(k_ocr_8m[0])));
            }
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_ocr_8m_compact,
                                         (uint32_t)(sizeof(k_ocr_8m_compact) / sizeof(k_ocr_8m_compact[0])));
            }
        } else if (tier_mb == 8u) {
            rc = hyp_vtcm_emit_specs(out_plan, k_ocr_8m,
                                     (uint32_t)(sizeof(k_ocr_8m) / sizeof(k_ocr_8m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_ocr_8m_compact,
                                         (uint32_t)(sizeof(k_ocr_8m_compact) /
                                                    sizeof(k_ocr_8m_compact[0])));
            }
        } else if (tier_mb == 4u) {
            static const hyp_reg_spec_t k_ocr_4m[] = {
                { "wgt_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot_0",      512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",       512u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "epilogue_f32",    256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            static const hyp_reg_spec_t k_ocr_4m_misaligned[] = {
                { "wgt_crot_0",      384u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",      384u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",       256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "epilogue_f32",    256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  256u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_ocr_4m,
                                     (uint32_t)(sizeof(k_ocr_4m) / sizeof(k_ocr_4m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_ocr_4m_misaligned,
                                         (uint32_t)(sizeof(k_ocr_4m_misaligned) /
                                                    sizeof(k_ocr_4m_misaligned[0])));
            }
        } else {
            static const hyp_reg_spec_t k_ocr_2m[] = {
                { "wgt_crot_0",      384u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",      384u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot_0",      256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",       256u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "epilogue_f32",    128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            static const hyp_reg_spec_t k_ocr_2m_misaligned[] = {
                { "wgt_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "wgt_crot_1",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "bias_banks",       64u, Q4_HYP_ALIGN_HMX_BIAS,    F_BIAS },
                { "act_crot_0",      128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "out_crot_0",       64u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "attn_tile",       128u, Q4_HYP_ALIGN_HMX_CROUTON, F_HMX  },
                { "epilogue_f32",    128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
                { "worker_scratch",  128u, Q4_HYP_ALIGN_HVX,         F_HVX  },
            };
            rc = hyp_vtcm_emit_specs(out_plan, k_ocr_2m,
                                     (uint32_t)(sizeof(k_ocr_2m) / sizeof(k_ocr_2m[0])));
            if (rc != Q4_HYP_OK) {
                out_plan->region_count = 0u;
                out_plan->used_bytes   = out_plan->pinned_bytes;
                rc = hyp_vtcm_emit_specs(out_plan, k_ocr_2m_misaligned,
                                         (uint32_t)(sizeof(k_ocr_2m_misaligned) /
                                                    sizeof(k_ocr_2m_misaligned[0])));
            }
        }
    }

    if (rc != Q4_HYP_OK) {
        out_plan->valid = 0u;
        return rc;
    }

    rc = q4_hyp_vtcm_validate_plan(out_plan);
    out_plan->valid = (rc == Q4_HYP_OK) ? 1u : 0u;
    return rc;
}

static const q4_hyp_vtcm_region_t *hyp_find_region(const q4_hyp_vtcm_plan_t *plan,
                                                   const char *name) {
    for (uint32_t i = 0u; i < plan->region_count; ++i) {
        if (plan->regions[i].name && strcmp(plan->regions[i].name, name) == 0) {
            return &plan->regions[i];
        }
    }
    return NULL;
}

int q4_hyp_vtcm_bind_audio(const q4_hyp_vtcm_plan_t *plan,
                           q4_hyp_audio_vtcm_t *out_audio) {
    if (!plan || !out_audio) return Q4_HYP_ERR_ARG;
    memset(out_audio, 0, sizeof(*out_audio));
    if (plan->modality != Q4_HYP_MOD_AUDIO_ASR && plan->modality != Q4_HYP_MOD_AUDIO_TTS) {
        return Q4_HYP_ERR_STATE;
    }
    int rc = q4_hyp_vtcm_validate_plan(plan);
    if (rc != Q4_HYP_OK) return rc;

    const q4_hyp_vtcm_region_t *wc0 = hyp_find_region(plan, "wgt_crot_0");
    const q4_hyp_vtcm_region_t *wc1 = hyp_find_region(plan, "wgt_crot_1");
    const q4_hyp_vtcm_region_t *wr0 = hyp_find_region(plan, "wgt_raw_0");
    const q4_hyp_vtcm_region_t *wr1 = hyp_find_region(plan, "wgt_raw_1");
    const q4_hyp_vtcm_region_t *bs  = hyp_find_region(plan, "bias_banks");
    const q4_hyp_vtcm_region_t *arm = hyp_find_region(plan, "act_u16_rm");
    const q4_hyp_vtcm_region_t *ac0 = hyp_find_region(plan, "act_crot_0");
    const q4_hyp_vtcm_region_t *ac1 = hyp_find_region(plan, "act_crot_1");
    const q4_hyp_vtcm_region_t *oc0 = hyp_find_region(plan, "out_crot_0");
    const q4_hyp_vtcm_region_t *oc1 = hyp_find_region(plan, "out_crot_1");
    const q4_hyp_vtcm_region_t *att = hyp_find_region(plan, "attn_tile");
    const q4_hyp_vtcm_region_t *cnv = hyp_find_region(plan, "conv_scratch");
    const q4_hyp_vtcm_region_t *epi = hyp_find_region(plan, "epilogue_f32");
    const q4_hyp_vtcm_region_t *wrk = hyp_find_region(plan, "worker_scratch");

    if (!wc0 || !wc1 || !wr0 || !wr1 || !bs || !arm ||
        !ac0 || !ac1 || !oc0 || !oc1 || !att || !cnv || !epi || !wrk) {
        return Q4_HYP_ERR_VTCM;
    }

    uint8_t *base = (uint8_t *)plan->vtcm_base;
    out_audio->wgt_crot[0]          = base + wc0->offset;
    out_audio->wgt_crot[1]          = base + wc1->offset;
    out_audio->wgt_crot_bytes       = (wc0->size < wc1->size) ? wc0->size : wc1->size;
    out_audio->wgt_raw[0]           = base + wr0->offset;
    out_audio->wgt_raw[1]           = base + wr1->offset;
    out_audio->wgt_raw_bytes        = (wr0->size < wr1->size) ? wr0->size : wr1->size;
    out_audio->bias_banks           = (uint32_t *)(void *)(base + bs->offset);
    out_audio->bias_banks_bytes     = bs->size;
    out_audio->act_u16_rm           = (uint16_t *)(void *)(base + arm->offset);
    out_audio->act_u16_rm_bytes     = arm->size;
    out_audio->act_crot[0]          = base + ac0->offset;
    out_audio->act_crot[1]          = base + ac1->offset;
    out_audio->act_crot_bytes       = (ac0->size < ac1->size) ? ac0->size : ac1->size;
    out_audio->out_crot[0]          = base + oc0->offset;
    out_audio->out_crot[1]          = base + oc1->offset;
    out_audio->out_crot_bytes       = (oc0->size < oc1->size) ? oc0->size : oc1->size;
    out_audio->attn_tile            = base + att->offset;
    out_audio->attn_tile_bytes      = att->size;
    out_audio->conv_scratch         = base + cnv->offset;
    out_audio->conv_scratch_bytes   = cnv->size;
    out_audio->epilogue_f32         = (float *)(void *)(base + epi->offset);
    out_audio->epilogue_f32_bytes   = epi->size;
    out_audio->worker_scratch       = base + wrk->offset;
    out_audio->worker_scratch_bytes = wrk->size;
    out_audio->worker_stride        = (wrk->size / 8u) & ~(Q4_HYP_ALIGN_HVX - 1u);
    out_audio->valid                = 1u;
    return Q4_HYP_OK;
}

/* =========================================================================
 * 2. Internal Power & Telemetry Mirror Helpers (Caller holds h->lock)
 * ========================================================================= */

static void hyp_sync_shm_locked(q4_cdsp_hypervisor_t *h) {
    if (!h->shm_ctrl) return;
    q4_hyp_shm_ctrl_t *s = h->shm_ctrl;
    s->magic                = Q4_HYP_ABI_MAGIC;
    s->version              = Q4_HYP_ABI_VERSION;
    s->preempt_req          = atomic_load_explicit(&h->preempt_req, memory_order_relaxed);
    s->preempt_target_mod   = atomic_load_explicit(&h->preempt_target_mod, memory_order_relaxed);
    s->preempt_seq          = atomic_load_explicit(&h->preempt_seq, memory_order_relaxed);
    s->preempt_requester_id = atomic_load_explicit(&h->preempt_requester_id, memory_order_relaxed);
    s->preempt_deadline_us  = atomic_load_explicit(&h->preempt_deadline_us, memory_order_relaxed);
    s->idle_timeout_ms      = h->idle_timeout_ms;

    s->active_mod           = (uint32_t)h->active_mod;
    s->power_state          = (uint32_t)h->power_state;
    s->active_owner_id      = h->active_owner_id;
    s->active_ops           = h->active_ops;
    s->lease_gen            = h->lease_gen;
    s->preempt_ack_seq      = atomic_load_explicit(&h->preempt_ack_seq, memory_order_relaxed);
    s->vtcm_bytes           = h->vtcm_bytes;
    s->vtcm_tier_mb         = h->vtcm_tier_mb;

    s->mod_switches         = h->mod_switches;
    s->preempt_yields       = h->preempt_yields;
    s->idle_entries         = h->idle_entries;
    s->idle_wakeups         = h->idle_wakeups;
    s->hmx_power_off_calls  = h->hmx_power_off_calls;
    s->hvx_power_off_calls  = h->hvx_power_off_calls;
    s->last_switch_pcycles  = h->last_switch_pcycles;
    s->max_switch_pcycles   = h->max_switch_pcycles;
    s->last_preempt_us      = h->last_preempt_us;
    s->max_preempt_us       = h->max_preempt_us;

    s->dcvs_votes           = h->dcvs_votes;
    s->ceng_votes           = h->ceng_votes;
    s->hvx_power_votes      = h->hvx_power_votes;
    s->hmx_power_votes      = h->hmx_power_votes;
    s->hmx_lock_depth       = h->hmx_lock_depth;
    s->dcache_clean_calls   = h->dcache_clean_calls;
    s->dcache_inv_calls     = h->dcache_inv_calls;
    s->dcache_rejected_vtcm = h->dcache_rejected_vtcm;
}

static int hyp_apply_turbo_locked(q4_cdsp_hypervisor_t *h) {
    if (!h->dcvs_votes) {
        if (h->ops.set_dcvs_turbo && h->ops.set_dcvs_turbo(h->ops_ctx) != 0) {
            return Q4_HYP_ERR_STATE;
        }
        h->dcvs_votes = 1u;
    }
    if (!h->latency_voted) {
        if (h->ops.set_sleep_latency && h->ops.set_sleep_latency(h->ops_ctx, 2u) != 0) {
            return Q4_HYP_ERR_STATE;
        }
        h->latency_voted = 1u;
    }
    if (!h->ceng_votes) {
        if (h->ops.set_ceng_turbo && h->ops.set_ceng_turbo(h->ops_ctx) != 0) {
            return Q4_HYP_ERR_STATE;
        }
        h->ceng_votes = 1u;
    }
    if (!h->hmx_clock_turbo) {
        if (h->ops.set_hmx_clock_turbo && h->ops.set_hmx_clock_turbo(h->ops_ctx) != 0) {
            return Q4_HYP_ERR_STATE;
        }
        h->hmx_clock_turbo = 1u;
    }
    h->power_state = Q4_HYP_PWR_TURBO;
    return Q4_HYP_OK;
}

/* Gate 3E-1 (#2095)-SAFE idle power step-down:
 *   - Drops HMX clock to default/gate ONLY (set_power=FALSE, NEVER power_up=FALSE!)
 *   - Drops CENG_bus to MIN/DISABLE
 *   - Drops DCVS_v3 to MIN/DISABLE + resets sleep latency to 65535 us
 *   - Keeps HVX & HMX powered ON and VTCM completely intact (hmx_power_off_calls == 0!). */
static int hyp_apply_idle_min_locked(q4_cdsp_hypervisor_t *h) {
    if (h->active_ops > 0u || h->hmx_lock_depth > 0u) {
        return Q4_HYP_ERR_BUSY;
    }
    if (h->power_state == Q4_HYP_PWR_IDLE_MIN) {
        return Q4_HYP_OK;
    }
    if (h->hmx_clock_turbo) {
        if (h->ops.set_hmx_clock_idle_gate && h->ops.set_hmx_clock_idle_gate(h->ops_ctx) != 0) {
            return Q4_HYP_ERR_STATE;
        }
        h->hmx_clock_turbo = 0u;
    }
    if (h->ceng_votes) {
        if (h->ops.set_ceng_idle_min && h->ops.set_ceng_idle_min(h->ops_ctx) != 0) {
            return Q4_HYP_ERR_STATE;
        }
        h->ceng_votes = 0u;
    }
    if (h->dcvs_votes) {
        if (h->ops.set_dcvs_idle_min && h->ops.set_dcvs_idle_min(h->ops_ctx) != 0) {
            return Q4_HYP_ERR_STATE;
        }
        h->dcvs_votes = 0u;
    }
    if (h->latency_voted) {
        if (h->ops.set_sleep_latency && h->ops.set_sleep_latency(h->ops_ctx, 65535u) != 0) {
            return Q4_HYP_ERR_STATE;
        }
        h->latency_voted = 0u;
    }
    /* HARD INVARIANT: hvx_power_votes and hmx_power_votes stay 1; power_off calls stay 0! */
    h->power_state = Q4_HYP_PWR_IDLE_MIN;
    h->idle_entries++;
    return Q4_HYP_OK;
}

static bool hyp_range_overlaps_vtcm(const q4_cdsp_hypervisor_t *h,
                                    const void *ptr,
                                    size_t bytes) {
    const uintptr_t p0 = (uintptr_t)ptr;
    const uintptr_t p1 = p0 + bytes;
    const uintptr_t v0 = h->vtcm_base;
    const uintptr_t v1 = v0 + (uintptr_t)h->vtcm_bytes;
    if (p1 < p0 || v1 < v0) return true;
    return (p0 < v1) && (v0 < p1);
}

/* =========================================================================
 * 3. Public Hypervisor Lifecycle, Atomic Leasing, Preemption & Power API
 * ========================================================================= */

int q4_hyp_init(q4_cdsp_hypervisor_t *h,
                uintptr_t vtcm_base,
                uint32_t vtcm_bytes,
                const q4_hyp_power_ops_t *ops,
                void *ops_ctx,
                q4_hyp_shm_ctrl_t *shm_ctrl_opt,
                uint32_t idle_timeout_ms,
                uint64_t now_us) {
    if (!h) return Q4_HYP_ERR_ARG;
    if (vtcm_base == 0u || (vtcm_base & (Q4_HYP_ALIGN_HMX_CROUTON - 1u)) != 0u) {
        return Q4_HYP_ERR_ALIGN;
    }
    if (vtcm_bytes < Q4_HYP_VTCM_MIN_BYTES) {
        return Q4_HYP_ERR_VTCM;
    }

    /* Pre-validate that at least LLM & AUDIO_ASR plans are 4 MiB-safe on this VTCM arena. */
    q4_hyp_vtcm_plan_t probe_plan;
    int rc = q4_hyp_vtcm_plan_modality(vtcm_base, vtcm_bytes, Q4_HYP_MOD_LLM, &probe_plan);
    if (rc != Q4_HYP_OK) return rc;
    rc = q4_hyp_vtcm_plan_modality(vtcm_base, vtcm_bytes, Q4_HYP_MOD_AUDIO_ASR, &probe_plan);
    if (rc != Q4_HYP_OK) return rc;

    memset(h, 0, sizeof(*h));
    atomic_init(&h->lock, 0u);
    atomic_init(&h->preempt_req, 0u);
    atomic_init(&h->preempt_target_mod, (uint32_t)Q4_HYP_MOD_IDLE);
    atomic_init(&h->preempt_seq, 0u);
    atomic_init(&h->preempt_ack_seq, 0u);
    atomic_init(&h->preempt_requester_id, 0u);
    atomic_init(&h->preempt_requested_us, 0ULL);
    atomic_init(&h->preempt_deadline_us, 0ULL);

    h->vtcm_base    = vtcm_base;
    h->vtcm_bytes   = vtcm_bytes;
    h->pinned_bytes = Q4_HYP_VTCM_PINNED_BYTES;
    h->vtcm_tier_mb = q4_hyp_vtcm_tier_mb(vtcm_bytes);
    if (ops) h->ops = *ops;
    h->ops_ctx      = ops_ctx;
    h->shm_ctrl     = shm_ctrl_opt;

    h->idle_timeout_ms  = hyp_clamp_idle_ms(idle_timeout_ms);
    h->idle_timeout_us  = (uint64_t)h->idle_timeout_ms * 1000ULL;
    h->last_activity_us = now_us;
    h->active_mod       = Q4_HYP_MOD_IDLE;
    (void)q4_hyp_vtcm_plan_modality(vtcm_base, vtcm_bytes, Q4_HYP_MOD_IDLE, &h->active_plan);

    /* Power up HVX + HMX ONCE for the lifetime of this single FastRPC PD (fail-closed!). */
    if (h->ops.power_up_hvx_hmx_once && h->ops.power_up_hvx_hmx_once(h->ops_ctx) != 0) {
        h->power_state = Q4_HYP_PWR_UNINIT;
        hyp_sync_shm_locked(h);
        return Q4_HYP_ERR_STATE;
    }
    h->hvx_power_votes = 1u;
    h->hmx_power_votes = 1u;

    rc = hyp_apply_turbo_locked(h);
    if (rc != Q4_HYP_OK) {
        /* Roll back any partial votes and power down cleanly so leaked_votes == 0. */
        (void)hyp_apply_idle_min_locked(h);
        if (h->ops.power_down_hvx_hmx_final) {
            (void)h->ops.power_down_hvx_hmx_final(h->ops_ctx);
        }
        h->hvx_power_votes = 0u;
        h->hmx_power_votes = 0u;
        h->idle_entries    = 0u;
        h->power_state     = Q4_HYP_PWR_UNINIT;
        hyp_sync_shm_locked(h);
        return rc;
    }
    h->initialized = 1u;
    hyp_sync_shm_locked(h);
    return Q4_HYP_OK;
}

int q4_hyp_shutdown(q4_cdsp_hypervisor_t *h) {
    if (!h) return Q4_HYP_ERR_ARG;
    hyp_lock(h);
    if (!h->initialized) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STATE;
    }
    if (h->active_ops > 0u || h->hmx_lock_depth > 0u) {
        hyp_unlock(h);
        return Q4_HYP_ERR_BUSY;
    }

    hyp_do_vtcm_fence(h);
    (void)hyp_apply_idle_min_locked(h);

    /* Final PD teardown ONLY: release HVX/HMX power votes cleanly so leaked_votes == 0. */
    if (h->hvx_power_votes || h->hmx_power_votes) {
        if (h->ops.power_down_hvx_hmx_final) {
            (void)h->ops.power_down_hvx_hmx_final(h->ops_ctx);
        }
        h->hvx_power_votes = 0u;
        h->hmx_power_votes = 0u;
    }

    h->active_mod      = Q4_HYP_MOD_IDLE;
    h->active_owner_id = 0u;
    h->active_priority = 0u;
    h->power_state     = Q4_HYP_PWR_SHUTDOWN;
    h->initialized     = 0u;
    atomic_store_explicit(&h->preempt_req, 0u, memory_order_release);
    hyp_sync_shm_locked(h);
    hyp_unlock(h);
    return Q4_HYP_OK;
}

int q4_hyp_acquire_lease(q4_cdsp_hypervisor_t *h,
                         q4_hyp_modality_t mod,
                         uint32_t owner_id,
                         uint32_t priority,
                         uint64_t now_us,
                         q4_hyp_lease_t *out_lease) {
    if (!h || !out_lease || owner_id == 0u || !q4_hyp_modality_is_compute(mod)) {
        return Q4_HYP_ERR_ARG;
    }
    memset(out_lease, 0, sizeof(*out_lease));

    hyp_lock(h);
    if (!h->initialized) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STATE;
    }

    /* Exclusive single-VTCM ownership: reject if another modality or owner holds active_ops. */
    if (h->active_ops > 0u) {
        if (h->active_mod != mod || h->active_owner_id != owner_id) {
            /* If higher-priority requester (e.g. Voice barge-in), latch cooperative preemption! */
            if (priority > h->active_priority) {
                atomic_store_explicit(&h->preempt_target_mod, (uint32_t)mod, memory_order_relaxed);
                atomic_store_explicit(&h->preempt_requester_id, owner_id, memory_order_relaxed);
                atomic_store_explicit(&h->preempt_requested_us, now_us, memory_order_relaxed);
                atomic_store_explicit(&h->preempt_deadline_us,
                                      hyp_sat_add_u64(now_us, Q4_HYP_DEFAULT_PREEMPT_BUDGET_US),
                                      memory_order_relaxed);
                atomic_fetch_add_explicit(&h->preempt_seq, 1u, memory_order_acq_rel);
                atomic_store_explicit(&h->preempt_req, 1u, memory_order_release);
                hyp_sync_shm_locked(h);
            }
            hyp_unlock(h);
            return Q4_HYP_ERR_BUSY;
        }
        /* Re-entrant same-owner same-modality acquire is forbidden to prevent ambiguous release. */
        hyp_unlock(h);
        return Q4_HYP_ERR_BUSY;
    }

    if (h->hmx_lock_depth > 0u) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STATE;
    }

    const uint64_t c0 = hyp_read_pcycles(h);

    /* Plan & validate target modality's 4 MiB-safe VTCM layout BEFORE waking clocks! */
    q4_hyp_vtcm_plan_t plan;
    int rc = q4_hyp_vtcm_plan_modality(h->vtcm_base, h->vtcm_bytes, mod, &plan);
    if (rc != Q4_HYP_OK) {
        hyp_sync_shm_locked(h);
        hyp_unlock(h);
        return rc;
    }

    /* Wake from DCVS/CENG MIN idle (zero HMX power-off ever happened -> instant clean wake!). */
    if (h->power_state == Q4_HYP_PWR_IDLE_MIN) {
        rc = hyp_apply_turbo_locked(h);
        if (rc != Q4_HYP_OK) {
            hyp_sync_shm_locked(h);
            hyp_unlock(h);
            return rc;
        }
        h->idle_wakeups++;
    }

    /* Retire all prior VTCM stores across the modality boundary. */
    hyp_do_vtcm_fence(h);

    if (h->active_mod != mod) {
        h->mod_switches++;
    }
    h->active_mod      = mod;
    h->active_owner_id = owner_id;
    h->active_priority = priority;
    h->active_ops      = 1u;
    h->lease_gen++;
    h->active_plan     = plan;
    h->last_activity_us = now_us;

    /* Clear preemption request if the requested target modality + requester just acquired. */
    if (atomic_load_explicit(&h->preempt_req, memory_order_acquire) != 0u &&
        atomic_load_explicit(&h->preempt_target_mod, memory_order_relaxed) == (uint32_t)mod) {
        const uint32_t req_id = atomic_load_explicit(&h->preempt_requester_id, memory_order_relaxed);
        if (req_id == 0u || req_id == owner_id) {
            const uint64_t req_us = atomic_load_explicit(&h->preempt_requested_us, memory_order_relaxed);
            if (now_us >= req_us && req_us > 0ULL) {
                const uint64_t lat = now_us - req_us;
                h->last_preempt_us = lat;
                if (lat > h->max_preempt_us) h->max_preempt_us = lat;
            }
            const uint32_t seq = atomic_load_explicit(&h->preempt_seq, memory_order_relaxed);
            atomic_store_explicit(&h->preempt_ack_seq, seq, memory_order_relaxed);
            atomic_store_explicit(&h->preempt_req, 0u, memory_order_release);
        }
    }

    const uint64_t c1 = hyp_read_pcycles(h);
    if (c1 >= c0) {
        const uint64_t cyc = c1 - c0;
        h->last_switch_pcycles = cyc;
        if (cyc > h->max_switch_pcycles) h->max_switch_pcycles = cyc;
    }

    out_lease->modality    = mod;
    out_lease->owner_id    = owner_id;
    out_lease->priority    = priority;
    out_lease->lease_gen   = h->lease_gen;
    out_lease->acquired_us = now_us;
    out_lease->vtcm_base   = h->vtcm_base;
    out_lease->vtcm_bytes  = h->vtcm_bytes;
    out_lease->active      = 1u;
    out_lease->plan        = plan;

    hyp_sync_shm_locked(h);
    hyp_unlock(h);
    return Q4_HYP_OK;
}

int q4_hyp_release_lease(q4_cdsp_hypervisor_t *h,
                         q4_hyp_lease_t *lease,
                         uint64_t now_us) {
    if (!h || !lease) return Q4_HYP_ERR_ARG;

    hyp_lock(h);
    if (!h->initialized) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STATE;
    }
    if (!lease->active ||
        h->active_ops == 0u ||
        h->active_mod != lease->modality ||
        h->active_owner_id != lease->owner_id ||
        h->lease_gen != lease->lease_gen) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STALE_LEASE;
    }
    if (h->hmx_lock_depth > 0u) {
        hyp_unlock(h);
        return Q4_HYP_ERR_BUSY;
    }

    /* Ensure all VTCM writes from the departing modality retire before handoff. */
    hyp_do_vtcm_fence(h);

    h->active_ops      = 0u;
    h->active_owner_id = 0u;
    h->active_priority = 0u;
    if (now_us >= h->last_activity_us) {
        h->last_activity_us = now_us;
    }

    /* Count cooperative barge-in yields when releasing while a preemption is pending. */
    if (atomic_load_explicit(&h->preempt_req, memory_order_acquire) != 0u) {
        h->preempt_yields++;
    }

    lease->active = 0u;
    hyp_sync_shm_locked(h);
    hyp_unlock(h);
    return Q4_HYP_OK;
}

int q4_hyp_hmx_lock_enter(q4_cdsp_hypervisor_t *h, const q4_hyp_lease_t *lease) {
    if (!h || !lease) return Q4_HYP_ERR_ARG;
    hyp_lock(h);
    if (!h->initialized || !lease->active || h->active_ops == 0u ||
        h->lease_gen != lease->lease_gen || h->active_owner_id != lease->owner_id) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STALE_LEASE;
    }
    if (h->power_state != Q4_HYP_PWR_TURBO) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STATE;
    }
    h->hmx_lock_depth++;
    hyp_sync_shm_locked(h);
    hyp_unlock(h);
    return Q4_HYP_OK;
}

int q4_hyp_hmx_lock_exit(q4_cdsp_hypervisor_t *h, const q4_hyp_lease_t *lease) {
    if (!h || !lease) return Q4_HYP_ERR_ARG;
    hyp_lock(h);
    if (!h->initialized || !lease->active || h->lease_gen != lease->lease_gen ||
        h->active_owner_id != lease->owner_id) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STALE_LEASE;
    }
    if (h->hmx_lock_depth == 0u) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STATE;
    }
    hyp_do_vtcm_fence(h);
    h->hmx_lock_depth--;
    hyp_sync_shm_locked(h);
    hyp_unlock(h);
    return Q4_HYP_OK;
}

int q4_hyp_request_preempt(q4_cdsp_hypervisor_t *h,
                           q4_hyp_modality_t target_mod,
                           uint32_t requester_id,
                           uint64_t budget_us,
                           uint64_t now_us) {
    if (!h || requester_id == 0u || !q4_hyp_modality_is_compute(target_mod)) {
        return Q4_HYP_ERR_ARG;
    }
    if (budget_us == 0ULL || budget_us > Q4_HYP_DEFAULT_PREEMPT_BUDGET_US) {
        budget_us = Q4_HYP_DEFAULT_PREEMPT_BUDGET_US;
    }

    hyp_lock(h);
    if (!h->initialized) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STATE;
    }
    atomic_store_explicit(&h->preempt_target_mod, (uint32_t)target_mod, memory_order_relaxed);
    atomic_store_explicit(&h->preempt_requester_id, requester_id, memory_order_relaxed);
    atomic_store_explicit(&h->preempt_requested_us, now_us, memory_order_relaxed);
    atomic_store_explicit(&h->preempt_deadline_us, hyp_sat_add_u64(now_us, budget_us), memory_order_relaxed);
    atomic_fetch_add_explicit(&h->preempt_seq, 1u, memory_order_acq_rel);
    atomic_store_explicit(&h->preempt_req, 1u, memory_order_release);
    hyp_sync_shm_locked(h);
    hyp_unlock(h);
    return Q4_HYP_OK;
}

void q4_hyp_clear_preempt(q4_cdsp_hypervisor_t *h) {
    if (!h) return;
    hyp_lock(h);
    atomic_store_explicit(&h->preempt_req, 0u, memory_order_release);
    hyp_sync_shm_locked(h);
    hyp_unlock(h);
}

bool q4_hyp_should_yield(const q4_cdsp_hypervisor_t *h,
                         const q4_hyp_lease_t *lease,
                         uint64_t now_us) {
    if (!h || !lease || !lease->active) return false;
    (void)now_us;
    if (atomic_load_explicit(&h->preempt_req, memory_order_acquire) == 0u) {
        return false;
    }
    const uint32_t target = atomic_load_explicit(&h->preempt_target_mod, memory_order_relaxed);
    if (target == (uint32_t)lease->modality) {
        const uint32_t req_id = atomic_load_explicit(&h->preempt_requester_id, memory_order_relaxed);
        return (req_id != lease->owner_id);
    }
    return true;
}

int q4_hyp_enter_idle_power(q4_cdsp_hypervisor_t *h, uint64_t now_us) {
    if (!h) return Q4_HYP_ERR_ARG;
    hyp_lock(h);
    if (!h->initialized) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STATE;
    }
    int rc = hyp_apply_idle_min_locked(h);
    if (rc == Q4_HYP_OK && now_us >= h->last_activity_us) {
        h->last_activity_us = now_us;
    }
    hyp_sync_shm_locked(h);
    hyp_unlock(h);
    return rc;
}

int q4_hyp_poll_idle_power(q4_cdsp_hypervisor_t *h, uint64_t now_us) {
    if (!h) return Q4_HYP_ERR_ARG;
    hyp_lock(h);
    if (!h->initialized) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STATE;
    }
    int rc = Q4_HYP_OK;
    if (h->power_state == Q4_HYP_PWR_TURBO &&
        h->active_ops == 0u &&
        h->hmx_lock_depth == 0u &&
        h->idle_timeout_us > 0ULL &&
        now_us >= h->last_activity_us &&
        (now_us - h->last_activity_us) >= h->idle_timeout_us) {
        rc = hyp_apply_idle_min_locked(h);
    }
    hyp_sync_shm_locked(h);
    hyp_unlock(h);
    return rc;
}

int q4_hyp_set_idle_timeout_ms(q4_cdsp_hypervisor_t *h, uint32_t timeout_ms, uint64_t now_us) {
    if (!h) return Q4_HYP_ERR_ARG;
    hyp_lock(h);
    if (!h->initialized) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STATE;
    }
    h->idle_timeout_ms = hyp_clamp_idle_ms(timeout_ms);
    h->idle_timeout_us = (uint64_t)h->idle_timeout_ms * 1000ULL;
    if (now_us > h->last_activity_us) {
        h->last_activity_us = now_us;
    }
    hyp_sync_shm_locked(h);
    hyp_unlock(h);
    return Q4_HYP_OK;
}

/* =========================================================================
 * 4. Safe DDR-Only Data Cache Boundaries (Blocks Cache Ops on VTCM!)
 * ========================================================================= */

int q4_hyp_dcache_clean(q4_cdsp_hypervisor_t *h, const void *ptr, size_t bytes) {
    if (!h || !ptr || bytes == 0u) return Q4_HYP_ERR_ARG;
    hyp_lock(h);
    if (!h->initialized) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STATE;
    }
    if (hyp_range_overlaps_vtcm(h, ptr, bytes)) {
        h->dcache_rejected_vtcm++;
        hyp_sync_shm_locked(h);
        hyp_unlock(h);
        return Q4_HYP_ERR_DCACHE_VTCM;
    }
    if (h->ops.dcache_clean) {
        h->ops.dcache_clean(h->ops_ctx, ptr, bytes);
    }
    h->dcache_clean_calls++;
    hyp_sync_shm_locked(h);
    hyp_unlock(h);
    return Q4_HYP_OK;
}

int q4_hyp_dcache_invalidate(q4_cdsp_hypervisor_t *h, const void *ptr, size_t bytes) {
    if (!h || !ptr || bytes == 0u) return Q4_HYP_ERR_ARG;
    hyp_lock(h);
    if (!h->initialized) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STATE;
    }
    if (hyp_range_overlaps_vtcm(h, ptr, bytes)) {
        h->dcache_rejected_vtcm++;
        hyp_sync_shm_locked(h);
        hyp_unlock(h);
        return Q4_HYP_ERR_DCACHE_VTCM;
    }
    if (h->ops.dcache_invalidate) {
        h->ops.dcache_invalidate(h->ops_ctx, ptr, bytes);
    }
    h->dcache_inv_calls++;
    hyp_sync_shm_locked(h);
    hyp_unlock(h);
    return Q4_HYP_OK;
}

int q4_hyp_dcache_flush_inv(q4_cdsp_hypervisor_t *h, const void *ptr, size_t bytes) {
    if (!h || !ptr || bytes == 0u) return Q4_HYP_ERR_ARG;
    hyp_lock(h);
    if (!h->initialized) {
        hyp_unlock(h);
        return Q4_HYP_ERR_STATE;
    }
    if (hyp_range_overlaps_vtcm(h, ptr, bytes)) {
        h->dcache_rejected_vtcm++;
        hyp_sync_shm_locked(h);
        hyp_unlock(h);
        return Q4_HYP_ERR_DCACHE_VTCM;
    }
    if (h->ops.dcache_flush_inv) {
        h->ops.dcache_flush_inv(h->ops_ctx, ptr, bytes);
    }
    h->dcache_clean_calls++;
    h->dcache_inv_calls++;
    hyp_sync_shm_locked(h);
    hyp_unlock(h);
    return Q4_HYP_OK;
}

void q4_hyp_vtcm_fence(q4_cdsp_hypervisor_t *h) {
    hyp_do_vtcm_fence(h);
}

int q4_hyp_snapshot_ctrl(q4_cdsp_hypervisor_t *h, q4_hyp_shm_ctrl_t *out_ctrl) {
    if (!h || !out_ctrl) return Q4_HYP_ERR_ARG;
    memset(out_ctrl, 0, sizeof(*out_ctrl));
    hyp_lock(h);
    q4_hyp_shm_ctrl_t *saved = h->shm_ctrl;
    h->shm_ctrl = out_ctrl;
    hyp_sync_shm_locked(h);
    h->shm_ctrl = saved;
    hyp_unlock(h);
    return Q4_HYP_OK;
}

bool q4_hyp_verify_vote_invariants(q4_cdsp_hypervisor_t *h) {
    if (!h) return false;
    hyp_lock(h);
    bool ok = true;
    /* #2095 Hard Invariant: NEVER power off HMX or HVX while PD is alive! */
    if (h->hmx_power_off_calls != 0u || h->hvx_power_off_calls != 0u) {
        ok = false;
    }
    if (h->power_state == Q4_HYP_PWR_TURBO) {
        if (h->dcvs_votes != 1u || h->ceng_votes != 1u ||
            h->hvx_power_votes != 1u || h->hmx_power_votes != 1u ||
            h->hmx_clock_turbo != 1u) {
            ok = false;
        }
    } else if (h->power_state == Q4_HYP_PWR_IDLE_MIN) {
        if (h->dcvs_votes != 0u || h->ceng_votes != 0u ||
            h->hvx_power_votes != 1u || h->hmx_power_votes != 1u ||
            h->hmx_clock_turbo != 0u || h->active_ops != 0u ||
            h->hmx_lock_depth != 0u) {
            ok = false;
        }
    } else if (h->power_state == Q4_HYP_PWR_SHUTDOWN) {
        if (h->dcvs_votes != 0u || h->ceng_votes != 0u ||
            h->hvx_power_votes != 0u || h->hmx_power_votes != 0u ||
            h->hmx_clock_turbo != 0u || h->active_ops != 0u ||
            h->hmx_lock_depth != 0u) {
            ok = false;
        }
    }
    hyp_unlock(h);
    return ok;
}
