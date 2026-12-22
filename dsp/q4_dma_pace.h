/*
 * q4_dma_pace.h — Decode-Only Adaptive DSP-Autonomous DMA / LPDDR5X Pacing
 *
 * Zero-overhead default-OFF (mode == 0 -> single predicted-taken branch, 0 extra
 * cycles on the foreground fast-path!) closed-loop DMA pacing controller driven
 * by measured hardware uDMA wait slack (pcycles per KiB) with hysteresis deadband.
 *
 * Hard safety invariants:
 *   1. Default OFF (Q4_DMA_PACE_MODE_OFF == 0).
 *   2. Strictly decode-only: active ONLY when 1 <= active_n_tok <= 8
 *      (compute-bound prefill chunks with n_tok > 8 or n_tok == 0 NEVER throttle!).
 *   3. Transfer-size floor: transfers < 4 KiB (Q4_DMA_PACE_MIN_BYTES) ALWAYS bypass
 *      so small metadata/descriptor/tail transfers incur zero pacing delay.
 *   4. Integer-only fixed-point EWMA + bounded pause(#4) backoff (0 FP, 0 spills).
 *
 * Clean-room Apache-2.0, portable ISO C11 + Hexagon v79/v81/v85.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef Q4_DMA_PACE_H
#define Q4_DMA_PACE_H

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_DMA_PACE_MODE_OFF          0u  /* Default: 0 overhead on foreground fast-path */
#define Q4_DMA_PACE_MODE_AUTO         1u  /* Closed-loop hysteresis bus-master pacing */
#define Q4_DMA_PACE_MODE_AGGRESSIVE   2u  /* Tighter LPDDR5X thermal/concurrency yield */

#define Q4_DMA_PACE_MAX_DECODE_TOK    8u     /* Hard decode-only ceiling (prefill > 8 bypassed!) */
#define Q4_DMA_PACE_MIN_BYTES         4096u  /* Hard floor: transfers < 4 KiB bypassed! */
#define Q4_DMA_PACE_CTRL_MAGIC        0x50414345u /* "PACE" optional Q4_OP_SET_POWER_MODE tag */

/* Zero-ABI-break optional session_flags bits for q4_dsp_init_session(..., flags) */
#define Q4_SESSION_FLAG_DMA_PACE_AUTO (1u << 28)
#define Q4_SESSION_FLAG_DMA_PACE_AGGR (1u << 29)

typedef struct q4_dma_pace_s {
    uint32_t mode;               /* 0=OFF (default), 1=AUTO, 2=AGGRESSIVE */
    uint32_t active_n_tok;       /* Current op token batch (0 = prefill/non-decode) */
    uint32_t decode_eligible;    /* 1 iff 1 <= active_n_tok <= Q4_DMA_PACE_MAX_DECODE_TOK */
    uint32_t hi_cyc_per_kib;     /* Upper hysteresis threshold (bus contention) */
    uint32_t lo_cyc_per_kib;     /* Lower hysteresis threshold (bus clear) */
    uint32_t step_up;            /* Backoff ramp increment in pause(#4) iters */
    uint32_t step_down;          /* Backoff release decrement in pause(#4) iters */
    uint32_t max_pause_iters;    /* Hard upper bound on pause(#4) iterations */
    uint32_t ewma_cyc_per_kib;   /* Smoothed integer DMA wait slack (pcycles / KiB) */
    uint32_t pause_iters;        /* Current bounded pause(#4) iteration count */
    uint64_t pending_bytes;      /* Eligible decode DMA bytes submitted since last wait */
    uint64_t paced_submits;      /* Telemetry: submissions that applied pause_iters > 0 */
    uint64_t paced_waits;        /* Telemetry: waits that updated EWMA */
    uint64_t bypassed_prefill;   /* Telemetry: submissions bypassed by prefill guard */
    uint64_t bypassed_small;     /* Telemetry: submissions bypassed by < 4 KiB guard */
    uint64_t total_pause_iters;  /* Telemetry: cumulative pause(#4) iterations issued */
} q4_dma_pace_t;

static inline void q4_dma_pace_set_mode(q4_dma_pace_t *p, uint32_t mode) {
    if (!p) return;
    if (mode > Q4_DMA_PACE_MODE_AGGRESSIVE) mode = Q4_DMA_PACE_MODE_AUTO;
    p->mode = mode;
    p->pending_bytes = 0ULL;
    if (mode == Q4_DMA_PACE_MODE_OFF) {
        p->pause_iters      = 0u;
        p->ewma_cyc_per_kib = 0u;
        p->hi_cyc_per_kib   = 48u;
        p->lo_cyc_per_kib   = 28u;
        p->step_up          = 2u;
        p->step_down        = 1u;
        p->max_pause_iters  = 16u;
    } else if (mode == Q4_DMA_PACE_MODE_AUTO) {
        /* ~44 GB/s contention threshold vs ~75 GB/s uncontended @ 2.11 GHz */
        p->hi_cyc_per_kib   = 48u;
        p->lo_cyc_per_kib   = 28u;
        p->step_up          = 2u;
        p->step_down        = 1u;
        p->max_pause_iters  = 16u;
    } else {
        /* Aggressive coexistence / thermal-budget pacing */
        p->hi_cyc_per_kib   = 36u;
        p->lo_cyc_per_kib   = 20u;
        p->step_up          = 4u;
        p->step_down        = 1u;
        p->max_pause_iters  = 32u;
    }
    if (p->pause_iters > p->max_pause_iters) {
        p->pause_iters = p->max_pause_iters;
    }
}

static inline void q4_dma_pace_init(q4_dma_pace_t *p) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    q4_dma_pace_set_mode(p, Q4_DMA_PACE_MODE_OFF);
}

/* Notify pacing controller of active op batch size (n_tok == 0 or > 8 => prefill bypass). */
static inline void q4_dma_pace_set_batch(q4_dma_pace_t *p, uint32_t n_tok) {
    if (!p) return;
    p->active_n_tok = n_tok;
    const uint32_t elig = (n_tok > 0u && n_tok <= Q4_DMA_PACE_MAX_DECODE_TOK) ? 1u : 0u;
    p->decode_eligible = elig;
    if (!elig) {
        /* Hard prefill guard: immediately clear any decode backoff & pending window! */
        p->pause_iters   = 0u;
        p->pending_bytes = 0ULL;
    }
}

/* Called right before kicking a hardware uDMA transfer of `bytes`.
 * Returns number of pause(#4) iterations to apply (0 on default-OFF, prefill, or < 4 KiB!). */
static inline uint32_t q4_dma_pace_on_submit(q4_dma_pace_t *p, uint32_t bytes) {
    if (__builtin_expect(!p || p->mode == Q4_DMA_PACE_MODE_OFF, 1)) {
        return 0u;
    }
    if (!p->decode_eligible) {
        p->bypassed_prefill++;
        return 0u;
    }
    if (bytes < Q4_DMA_PACE_MIN_BYTES) {
        p->bypassed_small++;
        return 0u;
    }
    p->pending_bytes += (uint64_t)bytes;
    const uint32_t iters = p->pause_iters;
    if (iters > 0u) {
        p->paced_submits++;
        p->total_pause_iters += (uint64_t)iters;
    }
    return iters;
}

/* Returns 1 iff caller should bracket Q6_R_dmwait() with pcycle timing. */
static inline int q4_dma_pace_want_timing(const q4_dma_pace_t *p) {
    if (__builtin_expect(!p || p->mode == Q4_DMA_PACE_MODE_OFF, 1)) {
        return 0;
    }
    return (p->decode_eligible && p->pending_bytes >= (uint64_t)Q4_DMA_PACE_MIN_BYTES) ? 1 : 0;
}

/* Closed-loop hysteresis update driven by measured DMA wait pcycles.
 * Returns the updated pause_iters level for the next eligible decode DMA launch. */
static inline uint32_t q4_dma_pace_on_wait_done(q4_dma_pace_t *p, uint64_t wait_pcycles) {
    if (__builtin_expect(!p || p->mode == Q4_DMA_PACE_MODE_OFF, 1)) {
        return 0u;
    }
    const uint64_t bytes = p->pending_bytes;
    p->pending_bytes = 0ULL;
    if (!p->decode_eligible || bytes < (uint64_t)Q4_DMA_PACE_MIN_BYTES) {
        return 0u;
    }

    uint64_t cpk64 = (wait_pcycles <= (UINT64_MAX >> 10))
                   ? ((wait_pcycles << 10) / bytes)
                   : (wait_pcycles / (bytes >> 10));
    if (cpk64 > 1000000ULL) cpk64 = 1000000ULL;
    const uint32_t sample = (uint32_t)cpk64;

    uint32_t ewma = p->ewma_cyc_per_kib;
    if (p->paced_waits == 0ULL) {
        ewma = sample;
    } else {
        ewma = (ewma * 3u + sample + 2u) >> 2;
    }
    p->ewma_cyc_per_kib = ewma;
    p->paced_waits++;

    if (ewma > p->hi_cyc_per_kib) {
        uint32_t nxt = p->pause_iters + p->step_up;
        if (nxt > p->max_pause_iters) nxt = p->max_pause_iters;
        p->pause_iters = nxt;
    } else if (ewma < p->lo_cyc_per_kib) {
        p->pause_iters = (p->pause_iters > p->step_down) ? (p->pause_iters - p->step_down) : 0u;
    }
    return p->pause_iters;
}

static inline void q4_dma_pace_apply(uint32_t pause_iters) {
#ifdef __hexagon__
    for (uint32_t i = 0u; i < pause_iters; ++i) {
        __asm__ volatile("pause(#4)" ::: "memory");
    }
#else
    (void)pause_iters;
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_DMA_PACE_H */
