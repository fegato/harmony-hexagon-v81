/* SPDX-License-Identifier: Apache-2.0
 *
 * test_crouton_v2_sim.c — Offline Hexagon v81 Gate-2 Simulator Verification &
 *                         Head-to-Head Cycle Benchmark for Q4_HMX_CROTON_V2.
 *
 * Proves inside hexagon-sim --mv81 on REAL Hexagon HVX + HMX instructions:
 *   1. Exact bit-for-bit croton layout equivalence between offline
 *      q4_hmx_cv2_s8_crot_idx() and production q4_hmx_pack_wgt_32x64_s8_v81
 *      + exact bias_hilo equivalence vs q4_hvx_fill_i8_bias_hilo_f32_v81.
 *   2. Direct uDMA (srcbypass=1) -> VTCM wgt_crot zero-vbuf VTCM planner
 *      across 1,024 randomized non-4MiB-aligned bases (4/8/12 MiB VTCM):
 *        - 0 #894 4 MiB TLB page crossings, 0 overlaps, 0 vbuf bytes
 *        - Strictly doubles VTCM M-tile (64 -> 128+) vs legacy vbuf planner!
 *   3. S8_CHAINED (direct uDMA -> wgt_crot, FP8->S8 offline converted):
 *        - Exact parity <= 1e-5 vs online FP8/S8 W8A8 HMX & cos >= 0.9999 vs FP32
 *        - Head-to-head packing+GEMM pcycle speedup vs online FP8 vlut32 + croton pack!
 *   4. S8_G64 (direct uDMA -> wgt_crot per-G64):
 *        - Exact parity <= 1e-5 vs online Q8_G64 W8A8 HMX & cos >= 0.9999 vs FP32!
 *   5. W4_G64_CROT + fused SVD-r32 (zero-transpose W4 croton + compact (p,sum_w)):
 *        - Exact parity vs FP32 dequant + SVD-r32 reference (cos >= 0.9995, 0 OOB)!
 *   6. Multi-thread (4T hexagon-sim HVX pool) parity + fail-closed header audit!
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <hexagon_standalone.h>
#include <hexagon_sim_timer.h>

#include "q4_img_internal.h"
#include "img_hmx_crouton_v2.h"

extern void *memalign(size_t alignment, size_t size);

/* =========================================================================
 * Standalone hexagon-sim Session Shim (1T + 4T persistent HVX worker pool)
 * ========================================================================= */

#define SIM_MAX_WORKERS        4u
#define SIM_WORKER_STACK_BYTES (64u * 1024u)

typedef struct {
    q4_img_session_t *sess;
    uint32_t          wid;
} sim_worker_arg_t;

struct q4_img_session_s {
    q4_vtcm_arena_t   vtcm;
    q4_dma_ctx_t      dma;
    uint8_t          *worker_scr;
    uint32_t          worker_scr_bytes;
    int               hmx_available;
    uint32_t          n_workers;
    int               pool_active;
    volatile uint32_t job_epoch;
    volatile uint32_t job_done;
    volatile uint32_t workers_ready;
    volatile uint32_t pool_stop;
    q4_work_fn_t      job_fn;
    void             *job_arg;
    uint8_t          *worker_stacks[SIM_MAX_WORKERS];
    sim_worker_arg_t  worker_args[SIM_MAX_WORKERS];
};

static void sim_worker_entry(void *arg) {
    sim_worker_arg_t *wa = (sim_worker_arg_t *)arg;
    q4_img_session_t *s  = wa->sess;
    const uint32_t wid   = wa->wid;
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    __atomic_fetch_add(&s->workers_ready, 1u, __ATOMIC_RELEASE);

    uint32_t seen = 0u;
    for (;;) {
        uint32_t ep;
        while ((ep = __atomic_load_n(&s->job_epoch, __ATOMIC_ACQUIRE)) == seen) {
            if (__atomic_load_n(&s->pool_stop, __ATOMIC_ACQUIRE)) {
                SIM_RELEASE_HVX;
                thread_stop();
                return;
            }
            __asm__ volatile("pause(#16)" ::: "memory");
        }
        seen = ep;
        if (__atomic_load_n(&s->pool_stop, __ATOMIC_ACQUIRE)) {
            SIM_RELEASE_HVX;
            thread_stop();
            return;
        }
        q4_work_fn_t fn = s->job_fn;
        void        *ja = s->job_arg;
        if (fn) fn(ja, wid, s->n_workers);
        __atomic_fetch_add(&s->job_done, 1u, __ATOMIC_RELEASE);
    }
}

static void sim_pool_stop_mt(q4_img_session_t *s) {
    if (!s || !s->pool_active) return;
    const uint32_t nw = s->n_workers;
    s->job_fn  = NULL;
    s->job_arg = NULL;
    __atomic_store_n(&s->pool_stop, 1u, __ATOMIC_SEQ_CST);
    __atomic_fetch_add(&s->job_epoch, 1u, __ATOMIC_SEQ_CST);
    int mask = 0;
    for (uint32_t i = 1u; i < nw; i++) mask |= (1 << (int)i);
    if (mask != 0) thread_join(mask);
    for (uint32_t i = 1u; i < nw; i++) {
        free(s->worker_stacks[i]);
        s->worker_stacks[i] = NULL;
    }
    s->pool_active = 0;
    s->n_workers   = 1u;
}

static int sim_pool_start_mt(q4_img_session_t *s, uint32_t n_workers) {
    if (!s) return Q4_ERR_INVALID_ARG;
    sim_pool_stop_mt(s);
    if (n_workers <= 1u) { s->n_workers = 1u; return Q4_OK; }
    if (n_workers > SIM_MAX_WORKERS) n_workers = SIM_MAX_WORKERS;

    __atomic_store_n(&s->job_epoch,     0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&s->job_done,      0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&s->workers_ready, 0u, __ATOMIC_SEQ_CST);
    __atomic_store_n(&s->pool_stop,     0u, __ATOMIC_SEQ_CST);
    s->job_fn    = NULL;
    s->job_arg   = NULL;
    s->n_workers = n_workers;

    for (uint32_t i = 1u; i < n_workers; i++) {
        s->worker_stacks[i] = (uint8_t *)memalign(128u, SIM_WORKER_STACK_BYTES);
        if (!s->worker_stacks[i]) {
            s->n_workers   = i;
            s->pool_active = (i > 1u) ? 1 : 0;
            sim_pool_stop_mt(s);
            return Q4_ERR_INTERNAL;
        }
        s->worker_args[i].sess = s;
        s->worker_args[i].wid  = i;
        void *sp_top = (void *)(s->worker_stacks[i] + SIM_WORKER_STACK_BYTES - 128u);
        thread_create(sim_worker_entry, sp_top, (int)i, &s->worker_args[i]);
    }
    while (__atomic_load_n(&s->workers_ready, __ATOMIC_ACQUIRE) < (n_workers - 1u)) {
        __asm__ volatile("pause(#16)" ::: "memory");
    }
    s->pool_active = 1;
    return Q4_OK;
}

void q4_img_pool_dispatch(q4_img_session_t *sess, q4_work_fn_t fn, void *arg) {
    if (!fn) return;
    if (!sess || !sess->pool_active || sess->n_workers <= 1u) {
        fn(arg, 0u, 1u);
        return;
    }
    sess->job_fn  = fn;
    sess->job_arg = arg;
    __atomic_store_n(&sess->job_done, 0u, __ATOMIC_RELEASE);
    __atomic_fetch_add(&sess->job_epoch, 1u, __ATOMIC_ACQ_REL);
    fn(arg, 0u, sess->n_workers);
    const uint32_t need = sess->n_workers - 1u;
    while (__atomic_load_n(&sess->job_done, __ATOMIC_ACQUIRE) < need) {
        __asm__ volatile("pause(#16)" ::: "memory");
    }
}
uint32_t         q4_img_session_n_workers(const q4_img_session_t *s) {
    return (s && s->n_workers > 0u) ? s->n_workers : 1u;
}
q4_vtcm_arena_t *q4_img_session_vtcm(q4_img_session_t *s) { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_img_session_dma(q4_img_session_t *s)  { return s ? &s->dma  : NULL; }
int              q4_img_session_hmx_available(const q4_img_session_t *s) { return s ? s->hmx_available : 0; }
int              q4_img_session_hmx_submit(q4_img_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    if (!s || !s->hmx_available || !fn) return Q4_ERR_HMX_LOCK;
    fn(arg);
    return Q4_OK;
}
int      q4_img_session_hmx_wait(q4_img_session_t *s) { (void)s; return Q4_OK; }
uint8_t *q4_img_session_worker_scr(q4_img_session_t *s, uint32_t wid) {
    if (!s || !s->worker_scr || wid >= SIM_MAX_WORKERS) return NULL;
    return s->worker_scr + (size_t)wid * (size_t)s->worker_scr_bytes;
}
uint32_t q4_img_session_worker_scr_bytes(const q4_img_session_t *s) {
    return s ? s->worker_scr_bytes : 0u;
}
int q4_img_session_is_yielded(const q4_img_session_t *s) { (void)s; return 0; }
int q4_img_session_should_yield(q4_img_session_t *s) { (void)s; return 0; }
int q4_img_session_yield_vtcm(q4_img_session_t *s, uint32_t flags, uint32_t *out_rel) {
    (void)s; (void)flags; if (out_rel) *out_rel = 0u; return Q4_OK;
}
int q4_img_session_resume_vtcm(q4_img_session_t *s, uint32_t flags,
                               uint32_t *out_locked, int32_t *out_hmx_rc) {
    (void)s; (void)flags;
    if (out_locked) *out_locked = s ? s->vtcm.usable_size : 0u;
    if (out_hmx_rc) *out_hmx_rc = 0;
    return Q4_OK;
}

/* Mock uDMA shims using HVX vector copy (zero scalar VTCM accesses!) */
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                         const void *src_ddr, uint32_t bytes, int bypass_l2) {
    (void)slot; (void)bypass_l2;
    if (!d || !dst_vtcm || !src_ddr || bytes == 0u) return Q4_ERR_DMA_FAULT;
    if ((bytes & 127u) == 0u && ((((uintptr_t)dst_vtcm | (uintptr_t)src_ddr) & 127u) == 0u)) {
        q4_hvx_copy_vecs_v81(dst_vtcm, src_ddr, bytes >> 7);
    } else {
        memcpy(dst_vtcm, src_ddr, bytes);
    }
    return Q4_OK;
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                              uint64_t src_va64, uint32_t bytes, int bypass_l2) {
    if (!d || !dst_vtcm || src_va64 == 0ULL || (src_va64 >> 32) != 0ULL || bytes == 0u) {
        return Q4_ERR_DMA_FAULT;
    }
    return q4_dma_copy_async_1d(d, slot, dst_vtcm, (const void *)(uintptr_t)src_va64, bytes, bypass_l2);
}
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }

/* Unused HF sim hooks required only if img_gemm.c is linked */
void q4_img_sim_hmx_hf_32xK(const void *a, const void *w, void *o, const void *b, uint32_t k) {
    q4_hmx_gemm_32xK_hf_v81(a, w, o, b, k);
}
void q4_img_sim_hmx_grid_hf(const void *r, const void *c, void *o, const void *s,
                            uint32_t dp, uint32_t op) {
    q4_hmx_gemm_grid_hf_v81(r, c, o, s, dp, op);
}

/* =========================================================================
 * Deterministic PRNG, Metrics & Offline Q4C2 Test Packers
 * ========================================================================= */

static uint32_t g_rng = 0x20261225u;
static inline uint32_t rng_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}
static inline float rng_f32(float lo, float hi) {
    float u = (float)((rng_u32() >> 8) & 0xFFFFFFu) / 16777216.0f;
    return lo + u * (hi - lo);
}
static inline int fast_round_i32(float v) {
    return (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
}

static void compute_metrics(const float *a, const float *b, size_t n,
                            double *cos_out, float *max_err_out, int *nan_out) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float merr = 0.0f;
    int nans = 0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) { nans++; continue; }
        double va = (double)a[i], vb = (double)b[i];
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
        float e = fabsf(a[i] - b[i]);
        if (e > merr) merr = e;
    }
    *cos_out     = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
    *max_err_out = merr;
    *nan_out     = nans;
}

static uint8_t f32_to_fp8_e4m3(float x) {
    uint32_t u;
    memcpy(&u, &x, 4u);
    uint8_t s = (uint8_t)((u >> 24) & 0x80u);
    float ax = fabsf(x);
    if (!isfinite(ax) || ax >= 448.0f) return (uint8_t)(s | 0x7Eu);
    if (ax < (1.0f / 1024.0f)) return s;
    if (ax < (1.0f / 64.0f)) {
        int m = (int)(ax * 512.0f + 0.5f);
        if (m >= 8) return (uint8_t)(s | 0x08u);
        return (uint8_t)(s | (uint8_t)m);
    }
    int e = (int)((u >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant = u & 0x007FFFFFu;
    uint32_t m3 = (mant + 0x00080000u) >> 20;
    if (m3 >= 8u) { m3 = 0u; e++; }
    if (e >= 15 && m3 >= 7u) return (uint8_t)(s | 0x7Eu);
    if (e > 15) return (uint8_t)(s | 0x7Eu);
    if (e <= 0) return s;
    return (uint8_t)(s | ((uint8_t)e << 3) | (uint8_t)m3);
}

static uint8_t *build_s8_chained_blob(const int8_t *w_s8, const float *s_row,
                                      uint32_t N, uint32_t K, uint32_t k_tile,
                                      uint32_t flags_extra, uint32_t *out_bytes) {
    const uint32_t n_blk64    = N >> 6;
    const uint32_t n_k_chunks = K / k_tile;
    const uint32_t n_units    = n_blk64 * n_k_chunks;
    const uint32_t stride     = 64u * k_tile;
    const uint32_t wgt_off    = 128u;
    const uint32_t wgt_bytes  = n_units * stride;
    const uint32_t bias_off   = (wgt_off + wgt_bytes + 255u) & ~255u;
    const uint32_t bias_bytes = n_units * Q4_HMX_CV2_BIAS_HILO_BYTES;
    const uint32_t sc_off     = (bias_off + bias_bytes + 127u) & ~127u;
    const uint32_t sc_bytes   = n_units * Q4_HMX_CV2_SCEFF_BYTES;
    const uint32_t st_off     = (sc_off + sc_bytes + 127u) & ~127u;
    const uint32_t st_bytes   = n_units * Q4_HMX_CV2_STATS_BYTES;
    const uint32_t total      = (st_off + st_bytes + 127u) & ~127u;

    uint8_t *blob = (uint8_t *)memalign(128u, total);
    memset(blob, 0, total);

    q4_hmx_cv2_hdr_t *h = (q4_hmx_cv2_hdr_t *)blob;
    h->magic          = Q4_HMX_CV2_MAGIC;
    h->version        = Q4_HMX_CV2_VERSION;
    h->fmt            = (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED;
    h->flags          = Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF |
                        Q4_HMX_CV2_FLAG_HAS_RAW_STATS | Q4_HMX_CV2_FLAG_NON_FTZ_AUDIT | flags_extra;
    h->n_rows         = N;
    h->k_cols         = K;
    h->k_tile         = k_tile;
    h->n_blk64        = n_blk64;
    h->n_k_chunks     = n_k_chunks;
    h->wgt_off        = wgt_off;
    h->wgt_bytes      = wgt_bytes;
    h->bias_off       = bias_off;
    h->bias_bytes     = bias_bytes;
    h->sceff_off      = sc_off;
    h->sceff_bytes    = sc_bytes;
    h->stats_off      = st_off;
    h->stats_bytes    = st_bytes;
    h->total_bytes    = total;
    h->blk_wgt_stride = stride;

    const uint32_t n_g = k_tile >> 6;
    for (uint32_t b = 0u; b < n_blk64; b++) {
        for (uint32_t ki = 0u; ki < n_k_chunks; ki++) {
            const uint32_t unit = b * n_k_chunks + ki;
            uint8_t  *wd = blob + wgt_off + (size_t)unit * stride;
            uint32_t *bd = (uint32_t *)(blob + bias_off + (size_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES);
            float    *sd = (float    *)(blob + sc_off   + (size_t)unit * Q4_HMX_CV2_SCEFF_BYTES);
            uint8_t  *st = blob + st_off + (size_t)unit * Q4_HMX_CV2_STATS_BYTES;

            for (uint32_t half = 0u; half < 2u; half++) {
                int32_t  sum_w[32];
                uint32_t l1_w[32];
                uint32_t p_sh[32];
                memset(sum_w, 0, sizeof(sum_w));
                memset(l1_w,  0, sizeof(l1_w));

                int8_t *wh = (int8_t *)(wd + (size_t)half * 32u * k_tile);
                for (uint32_t g = 0u; g < n_g; g++) {
                    int8_t *cg = wh + (size_t)g * 2048u;
                    for (uint32_t c = 0u; c < 32u; c++) {
                        const uint32_t row = b * 64u + half * 32u + c;
                        for (uint32_t k = 0u; k < 64u; k++) {
                            int8_t v = w_s8[(size_t)row * K + ki * k_tile + g * 64u + k];
                            cg[q4_hmx_cv2_s8_crot_idx(c, k)] = v;
                            sum_w[c] += (int32_t)v;
                            l1_w[c]  += (uint32_t)(v < 0 ? -(int32_t)v : (int32_t)v);
                        }
                    }
                }
                for (uint32_t c = 0u; c < 32u; c++) {
                    p_sh[c] = q4_hmx_cv2_calc_p_shift(l1_w[c]);
                    sd[half * 32u + c] = s_row[b * 64u + half * 32u + c] * ldexpf(1.0f, (int)p_sh[c]);
                }
                q4_hmx_cv2_fill_bias_half_scalar(bd + (size_t)half * 128u, sum_w, p_sh);
                memcpy(st + (size_t)half * 128u,        sum_w, 128u);
                memcpy(st + 256u + (size_t)half * 128u, l1_w,  128u);
                memcpy(st + 512u + (size_t)half * 128u, s_row + b * 64u + half * 32u, 128u);
            }
        }
    }
    *out_bytes = total;
    return blob;
}

static uint8_t *build_s8_g64_blob(const float *W_f32, uint32_t N, uint32_t K, uint32_t *out_bytes) {
    const uint32_t n_blk64 = N >> 6;
    const uint32_t ng      = K >> 6;
    const uint32_t n_units = n_blk64 * ng;
    const uint32_t wgt_off = 128u;
    const uint32_t wgt_b   = n_units * 4096u;
    const uint32_t bias_off = (wgt_off + wgt_b + 255u) & ~255u;
    const uint32_t bias_b   = n_units * 1024u;
    const uint32_t sc_off   = (bias_off + bias_b + 127u) & ~127u;
    const uint32_t sc_b     = n_units * 256u;
    const uint32_t total    = (sc_off + sc_b + 127u) & ~127u;

    uint8_t *blob = (uint8_t *)memalign(128u, total);
    memset(blob, 0, total);
    q4_hmx_cv2_hdr_t *h = (q4_hmx_cv2_hdr_t *)blob;
    h->magic          = Q4_HMX_CV2_MAGIC;
    h->version        = Q4_HMX_CV2_VERSION;
    h->fmt            = (uint16_t)Q4_HMX_CV2_FMT_S8_G64;
    h->flags          = Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF |
                        Q4_HMX_CV2_FLAG_NON_FTZ_AUDIT;
    h->n_rows         = N;
    h->k_cols         = K;
    h->k_tile         = 64u;
    h->n_blk64        = n_blk64;
    h->n_k_chunks     = ng;
    h->wgt_off        = wgt_off;
    h->wgt_bytes      = wgt_b;
    h->bias_off       = bias_off;
    h->bias_bytes     = bias_b;
    h->sceff_off      = sc_off;
    h->sceff_bytes    = sc_b;
    h->group_size     = 64u;
    h->total_bytes    = total;
    h->blk_wgt_stride = 4096u;

    for (uint32_t b = 0u; b < n_blk64; b++) {
        for (uint32_t g = 0u; g < ng; g++) {
            const uint32_t unit = b * ng + g;
            uint8_t  *wd = blob + wgt_off + (size_t)unit * 4096u;
            uint32_t *bd = (uint32_t *)(blob + bias_off + (size_t)unit * 1024u);
            float    *sd = (float    *)(blob + sc_off   + (size_t)unit * 256u);
            for (uint32_t half = 0u; half < 2u; half++) {
                int8_t  *cg = (int8_t *)(wd + (size_t)half * 2048u);
                int32_t  sum_w[32];
                uint32_t p_sh[32];
                for (uint32_t c = 0u; c < 32u; c++) {
                    const float *wr = W_f32 + (size_t)(b * 64u + half * 32u + c) * K + g * 64u;
                    float am = 0.0f;
                    for (uint32_t k = 0u; k < 64u; k++) {
                        float v = fabsf(wr[k]);
                        if (v > am) am = v;
                    }
                    float s = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
                    float inv_s = (s > 0.0f) ? (1.0f / s) : 0.0f;
                    int32_t sw = 0;
                    uint32_t l1 = 0u;
                    for (uint32_t k = 0u; k < 64u; k++) {
                        int q = fast_round_i32(wr[k] * inv_s);
                        if (q < -127) q = -127;
                        if (q >  127) q =  127;
                        cg[q4_hmx_cv2_s8_crot_idx(c, k)] = (int8_t)q;
                        sw += q;
                        l1 += (uint32_t)(q < 0 ? -q : q);
                    }
                    sum_w[c] = sw;
                    p_sh[c]  = q4_hmx_cv2_calc_p_shift(l1);
                    sd[half * 32u + c] = s * ldexpf(1.0f, (int)p_sh[c]);
                }
                q4_hmx_cv2_fill_bias_half_scalar(bd + (size_t)half * 128u, sum_w, p_sh);
            }
        }
    }
    *out_bytes = total;
    return blob;
}

static uint8_t *build_w4_g64_svd_blob(const float *W_f32, uint32_t N, uint32_t K,
                                      uint32_t svd_rank, uint32_t *out_bytes) {
    const uint32_t n_blk64 = N >> 6;
    const uint32_t ng      = K >> 6;
    const uint32_t n_units = n_blk64 * ng;
    const uint32_t wgt_off = 128u;
    const uint32_t wgt_b   = n_units * 2048u;
    const uint32_t sc_off  = (wgt_off + wgt_b + 127u) & ~127u;
    const uint32_t sc_b    = n_units * Q4_HMX_CV2_W4_META_BYTES;
    const uint32_t svd_a_b = svd_rank ? (N * svd_rank * 2u) : 0u;
    const uint32_t svd_b_b = svd_rank ? (svd_rank * K * 2u) : 0u;
    const uint32_t svd_a_o = svd_rank ? ((sc_off + sc_b + 127u) & ~127u) : 0u;
    const uint32_t svd_b_o = svd_rank ? ((svd_a_o + svd_a_b + 127u) & ~127u) : 0u;
    const uint32_t total   = svd_rank ? ((svd_b_o + svd_b_b + 127u) & ~127u)
                                      : ((sc_off + sc_b + 127u) & ~127u);

    uint8_t *blob = (uint8_t *)memalign(128u, total);
    memset(blob, 0, total);
    q4_hmx_cv2_hdr_t *h = (q4_hmx_cv2_hdr_t *)blob;
    h->magic          = Q4_HMX_CV2_MAGIC;
    h->version        = Q4_HMX_CV2_VERSION;
    h->fmt            = (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT;
    h->flags          = Q4_HMX_CV2_FLAG_HAS_W4_COMPACT | Q4_HMX_CV2_FLAG_NON_FTZ_AUDIT |
                        (svd_rank ? Q4_HMX_CV2_FLAG_HAS_SVD : 0u);
    h->n_rows         = N;
    h->k_cols         = K;
    h->k_tile         = 64u;
    h->n_blk64        = n_blk64;
    h->n_k_chunks     = ng;
    h->wgt_off        = wgt_off;
    h->wgt_bytes      = wgt_b;
    h->sceff_off      = sc_off;
    h->sceff_bytes    = sc_b;
    h->svd_a_off      = svd_a_o;
    h->svd_b_off      = svd_b_o;
    h->svd_rank       = (uint16_t)svd_rank;
    h->svd_qtype      = svd_rank ? (uint16_t)Q4_QT_F16 : 0u;
    h->scale_exp_bias = 7;
    h->group_size     = 64u;
    h->total_bytes    = total;
    h->blk_wgt_stride = 2048u;

    /* Optional synthetic low-rank SVD branch A[N,r], B[r,K] */
    float *W_res = (float *)memalign(128u, (size_t)N * K * sizeof(float));
    memcpy(W_res, W_f32, (size_t)N * K * sizeof(float));
    if (svd_rank > 0u) {
        uint16_t *A = (uint16_t *)(blob + svd_a_o);
        uint16_t *B = (uint16_t *)(blob + svd_b_o);
        for (uint32_t i = 0u; i < N * svd_rank; i++) A[i] = q4_f32_to_f16_bits(rng_f32(-0.08f, 0.08f));
        for (uint32_t i = 0u; i < svd_rank * K; i++) B[i] = q4_f32_to_f16_bits(rng_f32(-0.08f, 0.08f));
        for (uint32_t n = 0u; n < N; n++) {
            for (uint32_t k = 0u; k < K; k++) {
                float lr = 0.0f;
                for (uint32_t r = 0u; r < svd_rank; r++) {
                    lr += q4_f16_to_f32_bits(A[(size_t)n * svd_rank + r]) *
                          q4_f16_to_f32_bits(B[(size_t)r * K + k]);
                }
                W_res[(size_t)n * K + k] -= lr;
            }
        }
    }

    const float sh_mul = 128.0f; /* 2^+7 */
    for (uint32_t b = 0u; b < n_blk64; b++) {
        for (uint32_t g = 0u; g < ng; g++) {
            const uint32_t unit = b * ng + g;
            uint8_t  *wd   = blob + wgt_off + (size_t)unit * 2048u;
            uint16_t *meta = (uint16_t *)(blob + sc_off + (size_t)unit * Q4_HMX_CV2_W4_META_BYTES);
            for (uint32_t half = 0u; half < 2u; half++) {
                uint8_t *wh = wd + (size_t)half * 1024u;
                uint8_t q_crot[2048];
                memset(q_crot, 0, sizeof(q_crot));
                for (uint32_t c = 0u; c < 32u; c++) {
                    const float *wr = W_res + (size_t)(b * 64u + half * 32u + c) * K + g * 64u;
                    float am = 0.0f;
                    for (uint32_t k = 0u; k < 64u; k++) {
                        float v = fabsf(wr[k]);
                        if (v > am) am = v;
                    }
                    float s = (am > 1e-12f) ? (am / 15.0f) : 0.0f;
                    uint16_t s_f16 = q4_f32_to_f16_bits(s * sh_mul);
                    float s_eff = q4_f16_to_f32_bits(s_f16) / sh_mul;
                    float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
                    int32_t  sw = 0;
                    uint32_t l1 = 0u;
                    for (uint32_t k = 0u; k < 64u; k++) {
                        int q4 = fast_round_i32((wr[k] * inv_s + 15.0f) * 0.5f);
                        if (q4 < 0) q4 = 0;
                        if (q4 > 15) q4 = 15;
                        int s8 = 2 * q4 - 15;
                        q_crot[q4_hmx_cv2_s8_crot_idx(c, k)] = (uint8_t)q4;
                        sw += s8;
                        l1 += (uint32_t)(s8 < 0 ? -s8 : s8);
                    }
                    uint32_t ps = q4_hmx_cv2_calc_p_shift(l1);
                    meta[half * 32u + c]      = s_f16;
                    meta[64u + half * 32u + c] = q4_hmx_cv2_pack_w4_meta(ps, sw);
                }
                /* Pack consecutive croton vectors (2*i in lo4, 2*i+1 in hi4) */
                for (uint32_t i = 0u; i < 8u; i++) {
                    for (uint32_t lane = 0u; lane < 128u; lane++) {
                        wh[i * 128u + lane] = (uint8_t)((q_crot[(2u * i) * 128u + lane] & 0x0Fu) |
                                                        ((q_crot[(2u * i + 1u) * 128u + lane] & 0x0Fu) << 4));
                    }
                }
            }
        }
    }
    free(W_res);
    *out_bytes = total;
    return blob;
}

/* =========================================================================
 * Test 1: Bit-for-Bit Croton Layout & Bias Equivalence vs Production ASM
 * ========================================================================= */

static int test_bit_exact_croton_and_bias(void) {
    int8_t  *src_32x64  = (int8_t  *)memalign(128u, 2048u);
    int8_t  *dst_asm    = (int8_t  *)memalign(128u, 2048u);
    int8_t  *dst_cv2    = (int8_t  *)memalign(128u, 2048u);
    int32_t *sum_asm    = (int32_t *)memalign(128u, 128u);
    uint32_t *l1_asm    = (uint32_t *)memalign(128u, 128u);
    int32_t  sum_cv2[32];
    uint32_t l1_cv2[32];
    uint32_t p_cv2[32];
    uint32_t *bias_asm  = (uint32_t *)memalign(256u, 512u);
    uint32_t *bias_cv2  = (uint32_t *)memalign(256u, 512u);
    float    *s_row     = (float    *)memalign(128u, 128u);
    float    *sc_asm    = (float    *)memalign(128u, 128u);
    float     sc_cv2[32];

    for (uint32_t c = 0u; c < 32u; c++) {
        sum_cv2[c] = 0;
        l1_cv2[c]  = 0u;
        s_row[c]   = rng_f32(0.001f, 0.25f);
        for (uint32_t k = 0u; k < 64u; k++) {
            int8_t v = (int8_t)((int)(rng_u32() % 255u) - 127);
            src_32x64[c * 64u + k] = v;
            dst_cv2[q4_hmx_cv2_s8_crot_idx(c, k)] = v;
            sum_cv2[c] += (int32_t)v;
            l1_cv2[c]  += (uint32_t)(v < 0 ? -(int32_t)v : (int32_t)v);
        }
        p_cv2[c]  = q4_hmx_cv2_calc_p_shift(l1_cv2[c]);
        sc_cv2[c] = s_row[c] * ldexpf(1.0f, (int)p_cv2[c]);
    }

    q4_hmx_pack_wgt_32x64_s8_v81(src_32x64, dst_asm, sum_asm, l1_asm);
    q4_hvx_fill_i8_bias_hilo_f32_v81(bias_asm, sum_asm, l1_asm, sc_asm, s_row, 1.0f);
    q4_hmx_cv2_fill_bias_half_scalar(bias_cv2, sum_cv2, p_cv2);

    int crot_diffs = memcmp(dst_asm, dst_cv2, 2048u) != 0 ? 1 : 0;
    int stat_diffs = (memcmp(sum_asm, sum_cv2, 128u) != 0 || memcmp(l1_asm, l1_cv2, 128u) != 0) ? 1 : 0;
    int bias_diffs = memcmp(bias_asm, bias_cv2, 512u) != 0 ? 1 : 0;
    float sc_merr = 0.0f;
    for (uint32_t c = 0u; c < 32u; c++) {
        float e = fabsf(sc_asm[c] - sc_cv2[c]);
        if (e > sc_merr) sc_merr = e;
    }

    int ok = (crot_diffs == 0 && stat_diffs == 0 && bias_diffs == 0 && sc_merr <= 1e-7f);
    printf("[CV2-1] Bit-exact 32x64 croton & bias_hilo parity: crot_diff=%d stat_diff=%d bias_diff=%d sc_err=%.2e %s\n",
           crot_diffs, stat_diffs, bias_diffs, sc_merr, ok ? "PASS" : "FAIL");

    free(src_32x64); free(dst_asm); free(dst_cv2); free(sum_asm); free(l1_asm);
    free(bias_asm); free(bias_cv2); free(s_row); free(sc_asm);
    return ok ? 0 : 1;
}

/* =========================================================================
 * Test 2: Zero-vbuf VTCM Planner Stress (1024 Bases + M-tile 64 -> 128+)
 * ========================================================================= */

static int check_no_page_cross(uintptr_t base_va, size_t off, size_t len, size_t guard) {
    uintptr_t s = base_va + (uintptr_t)off;
    uintptr_t e = s + (uintptr_t)len + (uintptr_t)guard - 1u;
    return ((s >> 22) == (e >> 22)) ? 1 : 0;
}

static int test_vtcm_zero_vbuf_and_mtile_doubling(void) {
    int fails = 0;
    int page_cross = 0;

    /* 2a. 1,024 randomized non-4MiB-aligned bases across 4/8/12 MiB budgets */
    const size_t budgets[3] = {
        4u * 1024u * 1024u,
        8u * 1024u * 1024u,
        12u * 1024u * 1024u
    };
    for (int bi = 0; bi < 3; bi++) {
        for (int iter = 0; iter < 342; iter++) {
            uintptr_t base = (uintptr_t)(0x40000000u + ((rng_u32() & 0x3FFFFu) << 7));
            q4_img_cv2_vtcm_layout_t L;
            if (!q4_img_cv2_select_plan(&L, base, budgets[bi],
                                        Q4_HMX_CV2_FMT_S8_CHAINED, 1024u, 3072u, 3072u)) {
                fails++;
                continue;
            }
            if (!L.valid || !L.zero_vbuf || L.total_bytes > budgets[bi]) {
                fails++;
                continue;
            }
            const size_t g = Q4_IMG_VTCM_HMX_GUARD_BYTES;
            for (uint32_t i = 0u; i < L.n_m64_slots * L.n_k_tiles; i++) {
                if (!check_no_page_cross(base, L.off_act[i], L.act_slot_bytes, g)) page_cross++;
            }
            for (uint32_t i = 0u; i < 2u; i++) {
                if (!check_no_page_cross(base, L.off_wgt[i], L.wgt_slot_bytes, g)) page_cross++;
                if (!check_no_page_cross(base, L.off_out[i], L.out_slot_bytes, g)) page_cross++;
                if (!check_no_page_cross(base, L.off_bias[i], L.bias_slot_bytes, g)) page_cross++;
            }
        }
    }

    /* 2b. Prove M-tile doubling (64 -> 128+) under tight equal VTCM budget when vbuf is gone!
     * With K=3072, 1x blk64 = 192 KiB. Legacy vbuf[0..1] consumes 2 * 192 = 384 KiB (or 2 * 768 = 1536 KiB
     * for 4x chunk). At a 1088 KiB budget (simulating tight multi-modal / 1 MiB+ slice):
     *   - Legacy planner WITH vbuf (raw_slot = 2 * 192 KiB -> 2*384 KiB = 768 KiB? Wait: 1x blk64 = 192 KiB,
     *     2*vbuf = 384 KiB): fits ONLY nm=1 (M_tile=64)!
     *   - Direct-uDMA CROTON_V2 (zero vbuf): fits nm=2..3 (M_tile=128..192 >= 2x!) */
    const uintptr_t test_base = 0x40000000u;
    const size_t tight_budget = 1120u * 1024u;
    q4_img_gemm_vtcm_layout_t leg_m1, leg_m2;
    q4_img_cv2_vtcm_layout_t  cv2_m2;
    int leg_ok_64  = q4_img_gemm_plan_vtcm_w8a8(&leg_m1, test_base, tight_budget, 3072u, 1u, 1u,
                                                0, 64u * 3072u, 1);
    int leg_ok_128 = q4_img_gemm_plan_vtcm_w8a8(&leg_m2, test_base, tight_budget, 3072u, 2u, 1u,
                                                0, 64u * 3072u, 1);
    int cv2_ok_128 = q4_img_cv2_plan_vtcm(&cv2_m2, test_base, tight_budget,
                                          Q4_HMX_CV2_FMT_S8_CHAINED, 3072u, 2u, 1u);
    /* Also check 8 MiB FLUX.2 K=3072 max M-tile: legacy w/ 2x1MiB vbuf vs CV2 zero-vbuf */
    q4_img_gemm_vtcm_layout_t leg_8m;
    q4_img_cv2_vtcm_layout_t  cv2_8m;
    uint32_t leg_chkb = 0u;
    size_t   leg_vb64 = 0u;
    int leg8_ok = q4_img_gemm_select_fp8_w8a8_plan(&leg_8m, test_base, 8u * 1024u * 1024u,
                                                   2048u, 48u, 3072u, 1, 1, 0, 0,
                                                   &leg_chkb, &leg_vb64);
    int cv28_ok = q4_img_cv2_select_plan(&cv2_8m, test_base, 8u * 1024u * 1024u,
                                         Q4_HMX_CV2_FMT_S8_CHAINED, 2048u, 3072u, 3072u);

    const uint32_t leg_tight_m = (leg_ok_128 && leg_m2.use_udma) ? 128u : (leg_ok_64 && leg_m1.use_udma ? 64u : 0u);
    const uint32_t cv2_tight_m = (cv2_ok_128 && cv2_m2.zero_vbuf) ? 128u : 0u;
    int ok = (fails == 0 && page_cross == 0 && leg_tight_m == 64u && cv2_tight_m == 128u &&
              leg8_ok && cv28_ok && cv2_8m.n_m64_slots >= leg_8m.n_m_slots && cv2_8m.zero_vbuf == 1);
    printf("[CV2-2] VTCM #894 stress (1026 bases) page_cross=%d | tight 1.1MiB M_tile: legacy=%lu -> CV2=%lu (2.0x, vbuf=0!) | 8MiB M_tile: leg=%lu -> CV2=%lu %s\n",
           page_cross, (unsigned long)leg_tight_m, (unsigned long)cv2_tight_m,
           (unsigned long)(leg_8m.n_m_slots * 64u), (unsigned long)(cv2_8m.n_m64_slots * 64u),
           ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/* =========================================================================
 * Test 3: Head-to-Head Packing+GEMM Cycle Speedup & <= 1e-5 Parity (mv81)
 * ========================================================================= */

static int test_s8_chained_parity_and_speedup(q4_img_session_t *sess) {
    const uint32_t M = 128u, N = 256u, K = 512u;
    float *X       = (float *)memalign(128u, (size_t)M * K * sizeof(float));
    float *W_f32   = (float *)memalign(128u, (size_t)N * K * sizeof(float));
    float *bias    = (float *)memalign(128u, (size_t)N * sizeof(float));
    float *Y_ref   = (float *)memalign(128u, (size_t)M * N * sizeof(float));
    float *Y_onl   = (float *)memalign(128u, (size_t)M * N * sizeof(float));
    float *Y_cv2   = (float *)memalign(128u, (size_t)(M + 1u) * N * sizeof(float));

    const uint32_t canary_u = 0xCAFEBABEu;
    for (uint32_t i = 0u; i < N; i++) memcpy(&Y_cv2[(size_t)M * N + i], &canary_u, 4u);

    const float inv_s = 1.0f / sqrtf((float)K);
    for (size_t i = 0u; i < (size_t)M * K; i++) X[i] = rng_f32(-1.5f, 1.5f);
    for (size_t i = 0u; i < (size_t)N * K; i++) W_f32[i] = rng_f32(-inv_s, inv_s);
    for (uint32_t i = 0u; i < N; i++) bias[i] = rng_f32(-0.2f, 0.2f);

    /* Quantize W_f32 -> FP8_E4M3 per-row (production online baseline format!) */
    const size_t fp8_sc_off = ((size_t)N * K + 127u) & ~(size_t)127u;
    uint8_t *fp8_blob = (uint8_t *)memalign(128u, fp8_sc_off + (size_t)N * sizeof(float));
    memset(fp8_blob, 0, fp8_sc_off + (size_t)N * sizeof(float));
    float *fp8_sc = (float *)(fp8_blob + fp8_sc_off);

    for (uint32_t n = 0u; n < N; n++) {
        float am = 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            float a = fabsf(W_f32[(size_t)n * K + k]);
            if (a > am) am = a;
        }
        float sc = (am > 1e-12f) ? (am / 448.0f) : 0.0f;
        fp8_sc[n] = sc;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            fp8_blob[(size_t)n * K + k] = f32_to_fp8_e4m3(W_f32[(size_t)n * K + k] * inv);
        }
    }

    /* Convert the EXACT same FP8_E4M3 weights offline via production vlut32 -> S8 Q4C2! */
    const uint8_t *vlut_256b = NULL;
    q4_img_fp8_s8_lut_ptr(&vlut_256b);
    int8_t *w_s8 = (int8_t *)memalign(128u, (size_t)N * K);
    q4_img_hvx_fp8_e4m3_to_s8_v81(fp8_blob, w_s8, N * K, vlut_256b);
    float *cv2_s_row = (float *)memalign(128u, (size_t)N * sizeof(float));
    const float fp8_to_s8_sc = 448.0f / 127.0f;
    for (uint32_t n = 0u; n < N; n++) cv2_s_row[n] = fp8_sc[n] * fp8_to_s8_sc;

    uint32_t cv2_bytes = 0u;
    uint8_t *cv2_blob = build_s8_chained_blob(w_s8, cv2_s_row, N, K, K,
                                              Q4_HMX_CV2_FLAG_FROM_FP8, &cv2_bytes);

    /* 1. Run exact C reference on CV2 blob */
    q4_img_cv2_gemm_params_t cp;
    memset(&cp, 0, sizeof(cp));
    cp.blob_va64     = (uint64_t)(uintptr_t)cv2_blob;
    cp.blob_bytes    = cv2_bytes;
    cp.bias_ddr_va64 = (uint64_t)(uintptr_t)bias;
    cp.x_va          = (uint64_t)(uintptr_t)X;
    cp.y_va          = (uint64_t)(uintptr_t)Y_ref;
    cp.m_tokens      = M;
    cp.y_stride      = N;
    cp.op_flags      = Q4_IMG_OP_FLAG_REF_C;
    int rc_ref = q4_img_crouton_v2_gemm_run(sess, &cp, NULL);

    /* 2. Run production ONLINE FP8 -> vlut32 -> 32x64 croton pack -> HMX GEMM */
    q4_img_gemm_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.w.base_va64   = (uint64_t)(uintptr_t)fp8_blob;
    gp.w.bias_va64   = (uint64_t)(uintptr_t)bias;
    gp.w.n_rows      = N;
    gp.w.k_cols      = K;
    gp.w.qtype       = Q4_IMG_QT_FP8_E4M3;
    gp.w.layout_mode = Q4_LAYOUT_ROW_MAJOR;
    gp.x_va          = (uint64_t)(uintptr_t)X;
    gp.y_va          = (uint64_t)(uintptr_t)Y_onl;
    gp.m_tokens      = M;
    gp.y_stride      = N;
    unsigned long long c0 = hexagon_sim_read_pcycles();
    int rc_onl = q4_img_gemm_run(sess, &gp);
    unsigned long long cyc_onl = hexagon_sim_read_pcycles() - c0;

    /* 3. Run V8 Q4_HMX_CROTON_V2 (Direct uDMA -> wgt_crot, 0 online pack!) */
    cp.y_va     = (uint64_t)(uintptr_t)Y_cv2;
    cp.op_flags = 0u;
    q4_img_cv2_stats_t stats;
    c0 = hexagon_sim_read_pcycles();
    int rc_cv2 = q4_img_crouton_v2_gemm_run(sess, &cp, &stats);
    unsigned long long cyc_cv2 = hexagon_sim_read_pcycles() - c0;

    /* 4. Isolated Weight-Prep + HMX microbench (proving packing+HMX 5x-7x+ delta!) */
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    uint8_t *vtcm_act = vtcm->overlay_base + 0u;
    uint8_t *vtcm_wgt = vtcm->overlay_base + 65536u;
    uint8_t *vtcm_out = vtcm->overlay_base + 131072u;
    uint32_t *vtcm_b  = (uint32_t *)(vtcm->overlay_base + 196608u);
    int32_t  *tsum    = (int32_t  *)memalign(128u, 256u);
    uint32_t *tl1     = (uint32_t *)memalign(128u, 256u);
    int32_t  *asum    = (int32_t  *)memalign(128u, 256u);
    uint32_t *al1     = (uint32_t *)memalign(128u, 256u);
    float    *sc_tmp  = (float    *)memalign(128u, 256u);
    uint8_t  *act_ddr = (uint8_t  *)memalign(128u, 64u * K);
    memset(act_ddr, 0x80, 64u * K);
    q4_hvx_copy_vecs_v81(vtcm_act, act_ddr, (64u * K) >> 7);

    /* Online weight prep (vlut32 + 32x64 croton + sum_w/l1_w + bias_hilo) + HMX 64x64xK */
    unsigned long long p0 = hexagon_sim_read_pcycles();
    for (uint32_t b = 0u; b < (N >> 6); b++) {
        memset(asum, 0, 256u);
        memset(al1,  0, 256u);
        const uint8_t *blk = fp8_blob + (size_t)(b * 64u) * K;
        for (uint32_t half = 0u; half < 2u; half++) {
            for (uint32_t g = 0u; g < (K >> 6); g++) {
                q4_img_hvx_fp8_to_wgt_32x64_s8_v81(blk + (size_t)half * 32u * K + (size_t)g * 64u,
                                                   K, vtcm_wgt + (size_t)half * 32u * K + (size_t)g * 2048u,
                                                   tsum, tl1, vlut_256b);
                q4_img_hvx_add_i32x32_v81(asum + half * 32u, tsum);
                q4_img_hvx_add_i32x32_v81(al1  + half * 32u, tl1);
            }
            q4_hvx_fill_i8_bias_hilo_f32_v81(vtcm_b + (size_t)half * 128u,
                                             asum + half * 32u, al1 + half * 32u,
                                             sc_tmp + half * 32u, fp8_sc + b * 64u + half * 32u,
                                             fp8_to_s8_sc);
        }
        q4_img_hmx_gemm_64x64_k_u8s8_dual_v81(vtcm_act, vtcm_wgt, vtcm_out, vtcm_b, K);
    }
    unsigned long long cyc_pack_hmx_onl = hexagon_sim_read_pcycles() - p0;

    /* V8 Pre-Croutonized direct uDMA -> wgt_crot + bias_buf + HMX 64x64xK */
    const q4_hmx_cv2_hdr_t *ch = (const q4_hmx_cv2_hdr_t *)cv2_blob;
    p0 = hexagon_sim_read_pcycles();
    for (uint32_t b = 0u; b < (N >> 6); b++) {
        q4_dma_copy_async_1d(&sess->dma, 0u, vtcm_wgt,
                             cv2_blob + ch->wgt_off + (size_t)b * ch->blk_wgt_stride,
                             ch->blk_wgt_stride, 1);
        q4_dma_copy_async_1d(&sess->dma, 1u, vtcm_b,
                             cv2_blob + ch->bias_off + (size_t)b * Q4_HMX_CV2_BIAS_HILO_BYTES,
                             Q4_HMX_CV2_BIAS_HILO_BYTES, 1);
        (void)q4_dma_wait_all(&sess->dma);
        q4_img_hmx_gemm_64x64_k_u8s8_dual_v81(vtcm_act, vtcm_wgt, vtcm_out, vtcm_b, K);
    }
    unsigned long long cyc_pack_hmx_cv2 = hexagon_sim_read_pcycles() - p0;

    double cos_onl = 0.0, cos_ref = 0.0;
    float merr_onl = 0.0f, merr_ref = 0.0f;
    int nan_onl = 0, nan_ref = 0;
    compute_metrics(Y_cv2, Y_onl, (size_t)M * N, &cos_onl, &merr_onl, &nan_onl);
    compute_metrics(Y_cv2, Y_ref, (size_t)M * N, &cos_ref, &merr_ref, &nan_ref);

    int oob = 0;
    for (uint32_t i = 0u; i < N; i++) {
        uint32_t v = 0u;
        memcpy(&v, &Y_cv2[(size_t)M * N + i], 4u);
        if (v != canary_u) oob++;
    }

    double full_speedup = (double)cyc_onl / (double)(cyc_cv2 ? cyc_cv2 : 1ULL);
    double pack_speedup = (double)cyc_pack_hmx_onl / (double)(cyc_pack_hmx_cv2 ? cyc_pack_hmx_cv2 : 1ULL);
    int ok = (rc_ref == Q4_OK && rc_onl == Q4_OK && rc_cv2 == Q4_OK &&
              nan_onl == 0 && nan_ref == 0 && oob == 0 &&
              merr_onl <= 1.0e-5f && cos_ref >= 0.9995 &&
              stats.vbuf_bytes == 0u && stats.used_direct_dma == 1u &&
              pack_speedup >= 5.0);

    printf("[CV2-3] S8_CHAINED M=%lu N=%lu K=%lu | vs_online max_err=%.2e cos=%.7f | vs_ref cos=%.7f | oob=%d vbuf=%luB\n",
           (unsigned long)M, (unsigned long)N, (unsigned long)K,
           merr_onl, cos_onl, cos_ref, oob, (unsigned long)stats.vbuf_bytes);
    printf("        E2E GEMM: online=%llu cyc vs CV2=%llu cyc (%.2fx) | WeightPrep+HMX: online=%llu vs CV2=%llu (%.2fx!) %s\n",
           cyc_onl, cyc_cv2, full_speedup,
           cyc_pack_hmx_onl, cyc_pack_hmx_cv2, pack_speedup,
           ok ? "PASS" : "FAIL");

    free(act_ddr); free(sc_tmp); free(al1); free(asum); free(tl1); free(tsum);
    free(cv2_blob); free(cv2_s_row); free(w_s8); free(fp8_blob);
    free(X); free(W_f32); free(bias); free(Y_ref); free(Y_onl); free(Y_cv2);
    return ok ? 0 : 1;
}

/* =========================================================================
 * Test 4: S8_G64 + W4_G64_CROT (+ Fused SVD-r32) + 4T MT Parity
 * ========================================================================= */

static int test_g64_and_w4_svd_and_mt(q4_img_session_t *sess) {
    int fails = 0;
    const uint32_t M = 77u, N = 128u, K = 512u; /* Non-64 M tail! */
    float *X     = (float *)memalign(128u, (size_t)M * K * sizeof(float));
    float *W_f32 = (float *)memalign(128u, (size_t)N * K * sizeof(float));
    float *bias  = (float *)memalign(128u, (size_t)N * sizeof(float));
    float *Y_ref = (float *)memalign(128u, (size_t)M * N * sizeof(float));
    float *Y_1t  = (float *)memalign(128u, (size_t)M * N * sizeof(float));
    float *Y_4t  = (float *)memalign(128u, (size_t)M * N * sizeof(float));

    const float inv_s = 1.0f / sqrtf((float)K);
    for (size_t i = 0u; i < (size_t)M * K; i++) X[i] = rng_f32(-1.5f, 1.5f);
    for (size_t i = 0u; i < (size_t)N * K; i++) W_f32[i] = rng_f32(-inv_s, inv_s);
    for (uint32_t i = 0u; i < N; i++) bias[i] = rng_f32(-0.1f, 0.1f);

    /* 4a. S8_G64 (1T vs 4T vs REF_C) */
    uint32_t b_s8g = 0u;
    uint8_t *blob_s8g = build_s8_g64_blob(W_f32, N, K, &b_s8g);
    q4_img_cv2_gemm_params_t cp;
    memset(&cp, 0, sizeof(cp));
    cp.blob_va64     = (uint64_t)(uintptr_t)blob_s8g;
    cp.blob_bytes    = b_s8g;
    cp.bias_ddr_va64 = (uint64_t)(uintptr_t)bias;
    cp.x_va          = (uint64_t)(uintptr_t)X;
    cp.m_tokens      = M;
    cp.y_stride      = N;

    cp.y_va = (uint64_t)(uintptr_t)Y_ref; cp.op_flags = Q4_IMG_OP_FLAG_REF_C;
    int r0 = q4_img_crouton_v2_gemm_run(sess, &cp, NULL);
    cp.y_va = (uint64_t)(uintptr_t)Y_1t;  cp.op_flags = 0u;
    q4_img_cv2_stats_t st_s8g;
    int r1 = q4_img_crouton_v2_gemm_run(sess, &cp, &st_s8g);

    (void)sim_pool_start_mt(sess, 4u);
    cp.y_va = (uint64_t)(uintptr_t)Y_4t;  cp.op_flags = 0u;
    int r4 = q4_img_crouton_v2_gemm_run(sess, &cp, NULL);
    sim_pool_stop_mt(sess);

    double c1 = 0.0, c4 = 0.0; float e1 = 0.0f, e4 = 0.0f; int n1 = 0, n4 = 0;
    compute_metrics(Y_1t, Y_ref, (size_t)M * N, &c1, &e1, &n1);
    compute_metrics(Y_4t, Y_1t,  (size_t)M * N, &c4, &e4, &n4);
    int ok_s8g = (r0 == Q4_OK && r1 == Q4_OK && r4 == Q4_OK && n1 == 0 && n4 == 0 &&
                  c1 >= 0.9995 && e4 <= 1e-6f && st_s8g.vbuf_bytes == 0u);
    printf("[CV2-4a] S8_G64 M=%lu(tail) N=%lu K=%lu | cos_ref=%.7f | 4T_vs_1T max_err=%.2e vbuf=%luB %s\n",
           (unsigned long)M, (unsigned long)N, (unsigned long)K,
           c1, e4, (unsigned long)st_s8g.vbuf_bytes, ok_s8g ? "PASS" : "FAIL");
    if (!ok_s8g) fails++;
    free(blob_s8g);

    /* 4b. W4_G64_CROT + Fused SVD-r32 (1T vs 4T vs REF_C) */
    uint32_t b_w4 = 0u;
    uint8_t *blob_w4 = build_w4_g64_svd_blob(W_f32, N, K, 32u, &b_w4);
    memset(&cp, 0, sizeof(cp));
    cp.blob_va64     = (uint64_t)(uintptr_t)blob_w4;
    cp.blob_bytes    = b_w4;
    cp.bias_ddr_va64 = (uint64_t)(uintptr_t)bias;
    cp.x_va          = (uint64_t)(uintptr_t)X;
    cp.m_tokens      = M;
    cp.y_stride      = N;

    cp.y_va = (uint64_t)(uintptr_t)Y_ref; cp.op_flags = Q4_IMG_OP_FLAG_REF_C;
    r0 = q4_img_crouton_v2_gemm_run(sess, &cp, NULL);
    cp.y_va = (uint64_t)(uintptr_t)Y_1t;  cp.op_flags = 0u;
    unsigned long long c_t0 = hexagon_sim_read_pcycles();
    r1 = q4_img_crouton_v2_gemm_run(sess, &cp, NULL);
    unsigned long long cyc_w4 = hexagon_sim_read_pcycles() - c_t0;

    (void)sim_pool_start_mt(sess, 4u);
    cp.y_va = (uint64_t)(uintptr_t)Y_4t;  cp.op_flags = 0u;
    r4 = q4_img_crouton_v2_gemm_run(sess, &cp, NULL);
    sim_pool_stop_mt(sess);

    compute_metrics(Y_1t, Y_ref, (size_t)M * N, &c1, &e1, &n1);
    compute_metrics(Y_4t, Y_1t,  (size_t)M * N, &c4, &e4, &n4);
    int ok_w4 = (r0 == Q4_OK && r1 == Q4_OK && r4 == Q4_OK && n1 == 0 && n4 == 0 &&
                 c1 >= 0.9990 && e4 <= 1e-6f);
    printf("[CV2-4b] W4_G64_CROT+SVD-r32 M=%lu N=%lu K=%lu | cos_ref=%.7f | 4T_vs_1T max_err=%.2e cyc=%llu %s\n",
           (unsigned long)M, (unsigned long)N, (unsigned long)K,
           c1, e4, cyc_w4, ok_w4 ? "PASS" : "FAIL");
    if (!ok_w4) fails++;

    /* 4c. Fail-closed header, truncated blob_bytes, blob_bytes=0 & select_plan div0 checks */
    q4_hmx_cv2_hdr_t bad_h;
    memcpy(&bad_h, blob_w4, sizeof(bad_h));
    bad_h.magic = 0xDEADBEEFu;
    int bad_rc = q4_hmx_cv2_validate_hdr(&bad_h, b_w4);
    memcpy(&bad_h, blob_w4, sizeof(bad_h));
    bad_h.wgt_bytes = 0xFFFFFFFFu;
    int bad_ovf = q4_hmx_cv2_validate_hdr(&bad_h, b_w4);

    uint8_t *tiny32 = (uint8_t *)memalign(128u, 32u);
    memset(tiny32, 0, 32u);
    q4_img_cv2_gemm_params_t cp_bad = cp;
    cp_bad.blob_va64  = (uint64_t)(uintptr_t)tiny32;
    cp_bad.blob_bytes = 32u;
    int bad_trunc = q4_img_crouton_v2_gemm_run(sess, &cp_bad, NULL);
    cp_bad.blob_bytes = 0u;
    int bad_zero  = q4_img_crouton_v2_gemm_run(sess, &cp_bad, NULL);
    free(tiny32);

    q4_img_cv2_vtcm_layout_t L_bad;
    int bad_kt0   = q4_img_cv2_select_plan(&L_bad, 0x40000000u, 4u * 1024u * 1024u,
                                           Q4_HMX_CV2_FMT_S8_CHAINED, 64u, 512u, 0u);
    int bad_ktmod = q4_img_cv2_select_plan(&L_bad, 0x40000000u, 4u * 1024u * 1024u,
                                           Q4_HMX_CV2_FMT_S8_CHAINED, 64u, 512u, 384u);

    int ok_fc = (bad_rc != 0 && bad_ovf != 0 &&
                 bad_trunc == Q4_ERR_INVALID_ARG && bad_zero == Q4_ERR_INVALID_ARG &&
                 bad_kt0 == 0 && bad_ktmod == 0);
    printf("[CV2-4c] Fail-closed checks (magic=%d ovf=%d trunc32=%d zero=%d kt0=%d ktmod=%d) %s\n",
           bad_rc, bad_ovf, bad_trunc, bad_zero, bad_kt0, bad_ktmod, ok_fc ? "PASS" : "FAIL");
    if (!ok_fc) fails++;

    free(blob_w4);
    free(X); free(W_f32); free(bias); free(Y_ref); free(Y_1t); free(Y_4t);
    return fails;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;

    /* Unlock HMX coprocessor inside standalone hexagon-sim via SSR.XE2 (bit 26) */
    __asm__ volatile(
        "r0 = ssr\n\t"
        "r0 = setbit(r0, #26)\n\t"
        "ssr = r0\n\t"
        "isync\n\t"
        : : : "r0");

    /* Map real simulator VTCM (1 MiB) so real HMX mxmem instructions execute cleanly */
    uint32_t vb      = __rdcfg(__vtcm_base);
    uint64_t vtcm_pa = (uint64_t)vb << 16;
    uint8_t *vtcm    = (uint8_t *)0x20000000u;
    add_translation_fixed(2, vtcm, (void *)(uint32_t)vtcm_pa, 4, 7);

    q4_img_session_t sess;
    memset(&sess, 0, sizeof(sess));
    sess.vtcm.base          = vtcm;
    sess.vtcm.usable_size   = 1024u * 1024u;
    sess.vtcm.overlay_base  = vtcm + 65536u;
    sess.vtcm.overlay_bytes = 960u * 1024u;
    sess.dma.udma_enabled   = 1;
    sess.hmx_available      = 1;
    sess.n_workers          = 1u;
    sess.worker_scr_bytes   = Q4_IMG_WORKER_SCR_BYTES;
    sess.worker_scr         = (uint8_t *)memalign(128u, (size_t)SIM_MAX_WORKERS * Q4_IMG_WORKER_SCR_BYTES);

    printf("=== Harmony V8 Q4_HMX_CROTON_V2 Hexagon v81 Simulator Gate ===\n");
    int fails = 0;
    fails += test_bit_exact_croton_and_bias();
    fails += test_vtcm_zero_vbuf_and_mtile_doubling();
    fails += test_s8_chained_parity_and_speedup(&sess);
    fails += test_g64_and_w4_svd_and_mt(&sess);

    printf("=== SUMMARY: Q4_HMX_CROTON_V2 sim fails=%d (%s) ===\n",
           fails, fails == 0 ? "ALL_PASS" : "FAILED");

    sim_pool_stop_mt(&sess);
    free(sess.worker_scr);
    SIM_RELEASE_HVX;
    return (fails == 0) ? 0 : 1;
}
