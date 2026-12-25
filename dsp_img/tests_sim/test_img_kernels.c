/* SPDX-License-Identifier: Apache-2.0
 *
 * test_img_kernels.c — Offline Hexagon v81 & v79 Gate-2 simulator verification
 *                      for dsp_img/ (libq4_img_skel.so).
 *
 * Exercises the EXACT production img_gemm.c, img_attn.c, and hvx_img_ops_v81.S
 * code paths on real Hexagon HVX + HMX instructions inside hexagon-sim:
 *   1. N-axis interleaved mRoPE (4D FLUX.2, 3D Z-Image, 3D Qwen-Image) + 1D NeoX
 *   2. Strict FP32/QF32 AdaLN-Zero (incl. LiteRT #5654 large-mean/small-var guard)
 *      & gate_res_add
 *   3. W8A16 Deep-HMX GEMM (Q8_G64 incl. K=12,288, W6_G64, W4_G64 + FWHT-64,
 *      non-32 M / non-64 N tails) & BF16 -> HMX FP16 GEMM (with FP32 bias)
 *   4. head_dim=128 HMX FlashAttention (FULL N=256/512/4096, CAUSAL GQA 4:1,
 *      PREFIX_KV) verifying max_err <= 1e-3, 0 NaN/Inf, < 512 KiB VTCM
 *   5. Randomized non-4 MiB-aligned vtcm_base stress test (4,096 bases) proving
 *      0 #894 4 MiB TLB page crossings and 0 overlaps
 */

#include <float.h>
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

extern void *memalign(size_t alignment, size_t size);

/* =========================================================================
 * Standalone hexagon-sim Session Shim (executes exact production C + ASM!)
 * ========================================================================= */

#define SIM_MAX_WORKERS        4u
#define SIM_WORKER_STACK_BYTES (64u * 1024u)

typedef struct {
    q4_img_session_t *sess;
    uint32_t          wid;
} sim_worker_arg_t;

struct q4_img_session_s {
    q4_vtcm_arena_t   vtcm;
    q4_vtcm_arena_t   vtcm_saved;
    q4_dma_ctx_t      dma;
    uint8_t          *worker_scr;
    uint32_t          worker_scr_bytes;
    int               hmx_available;
    int               vtcm_yielded;
    uint32_t          preempt_flags;
    uint32_t         *preempt_ctrl_ptr;
    uint32_t          yield_trigger_after; /* >0: trigger preemption on Nth should_yield call */
    uint32_t          yield_checks_seen;
    /* Optional real 4T hexagon-sim persistent HVX worker pool (T0 + T1..T3) */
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
int q4_img_session_is_yielded(const q4_img_session_t *s) {
    return (s && s->vtcm_yielded) ? 1 : 0;
}
int q4_img_session_should_yield(q4_img_session_t *s) {
    if (!s) return 0;
    s->yield_checks_seen++;
    if (s->yield_trigger_after > 0u && s->yield_checks_seen >= s->yield_trigger_after) {
        s->preempt_flags |= Q4_IMG_PREEMPT_CANCEL;
        return 1;
    }
    if ((s->preempt_flags & Q4_IMG_PREEMPT_CANCEL) != 0u) return 1;
    if (s->preempt_ctrl_ptr != NULL) {
        uint32_t v = *s->preempt_ctrl_ptr;
        if ((v & Q4_IMG_PREEMPT_CANCEL) != 0u) {
            if ((v & Q4_IMG_PREEMPT_AUTO_YIELD) != 0u) s->preempt_flags |= Q4_IMG_PREEMPT_AUTO_YIELD;
            return 1;
        }
    }
    return 0;
}
int q4_img_session_yield_vtcm(q4_img_session_t *s, uint32_t flags, uint32_t *out_released_bytes) {
    (void)flags;
    if (out_released_bytes) *out_released_bytes = 0u;
    if (!s) return Q4_ERR_INVALID_ARG;
    if (s->vtcm_yielded) return Q4_OK;
    uint32_t rel = s->vtcm.usable_size;
    s->vtcm_saved    = s->vtcm;
    memset(&s->vtcm, 0, sizeof(s->vtcm));
    s->hmx_available = 0;
    s->vtcm_yielded  = 1;
    if (out_released_bytes) *out_released_bytes = rel;
    return Q4_OK;
}
int q4_img_session_resume_vtcm(q4_img_session_t *s, uint32_t flags,
                               uint32_t *out_locked_bytes, int32_t *out_hmx_rc) {
    (void)flags;
    if (!s) return Q4_ERR_INVALID_ARG;
    if (s->vtcm_yielded) {
        s->vtcm          = s->vtcm_saved;
        s->hmx_available = 1;
        s->vtcm_yielded  = 0;
    }
    s->preempt_flags &= ~(Q4_IMG_PREEMPT_CANCEL | Q4_IMG_PREEMPT_AUTO_YIELD);
    s->yield_trigger_after = 0u;
    if (out_locked_bytes) *out_locked_bytes = s->vtcm.usable_size;
    if (out_hmx_rc)       *out_hmx_rc       = 0;
    return Q4_OK;
}

/* Sim uDMA shims (1D memcpy for 32-bit VA; tests both udma_enabled=0 and mock udma_enabled=1) */
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                         const void *src_ddr, uint32_t bytes, int bypass_l2) {
    (void)slot; (void)bypass_l2;
    if (!d || !dst_vtcm || !src_ddr || bytes == 0u) return Q4_ERR_DMA_FAULT;
    memcpy(dst_vtcm, src_ddr, bytes);
    return Q4_OK;
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                              uint64_t src_va64, uint32_t bytes, int bypass_l2) {
    (void)slot; (void)bypass_l2;
    if (!d || !dst_vtcm || src_va64 == 0ULL || (src_va64 >> 32) != 0ULL || bytes == 0u) {
        return Q4_ERR_DMA_FAULT;
    }
    memcpy(dst_vtcm, (const void *)(uintptr_t)src_va64, bytes);
    return Q4_OK;
}
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }

/* Startup probe for v81dgb_1 simulator cvt.hf quirk (same check as dsp/tests_sim/test_kernels_sim.c).
 * Production libq4_img_skel.so calls raw q4_hmx_gemm_32xK_hf_v81 directly (no Q4_IMG_SIM_BUILD). */
static int g_sim_hf_live = 0;
static unsigned long long g_sim_emu_cyc = 0ULL;
static float g_f16_lut[65536];

static void init_f16_lut(void) {
    for (uint32_t i = 0u; i < 65536u; i++) {
        g_f16_lut[i] = q4_f16_to_f32_bits((uint16_t)i);
    }
}

void q4_img_sim_hmx_hf_32xK(const void *act_vtcm, const void *wgt_vtcm,
                            void *out_vtcm, const void *bias_vtcm, uint32_t k_dim);

void q4_img_sim_hmx_grid_hf(const void *row_tiles, const void *col_tiles,
                            void *out_tiles, const void *scales_1,
                            uint32_t dims_pack, uint32_t out_pack) {
    if (g_sim_hf_live) {
        q4_hmx_gemm_grid_hf_v81(row_tiles, col_tiles, out_tiles, scales_1, dims_pack, out_pack);
        return;
    }
    const uint32_t nr = dims_pack & 0xFFu;
    const uint32_t nc = (dims_pack >> 8) & 0xFFu;
    const uint32_t nd = (dims_pack >> 16) & 0xFFu;
    const uint32_t rs = out_pack & 0xFFu;
    const uint32_t cs = (out_pack >> 8) & 0xFFu;
    const size_t dot_b = (size_t)nd * 2048u;
    const size_t rs_b  = (size_t)rs * 2048u;
    const size_t cs_b  = (size_t)cs * 2048u;
    const uint8_t *rp = (const uint8_t *)row_tiles;
    const uint8_t *cp = (const uint8_t *)col_tiles;
    uint8_t       *op = (uint8_t       *)out_tiles;
    for (uint32_t i = 0u; i < nr; i++) {
        for (uint32_t j = 0u; j < nc; j++) {
            q4_img_sim_hmx_hf_32xK(rp + (size_t)i * dot_b, cp + (size_t)j * dot_b,
                                   op + (size_t)i * rs_b + (size_t)j * cs_b,
                                   scales_1, nd * 32u);
        }
    }
}

void q4_img_sim_hmx_hf_32xK(const void *act_vtcm, const void *wgt_vtcm,
                            void *out_vtcm, const void *bias_vtcm, uint32_t k_dim) {
    q4_hmx_gemm_32xK_hf_v81(act_vtcm, wgt_vtcm, out_vtcm, bias_vtcm, k_dim);
    if (g_sim_hf_live) return;

    /* Exact croton-level FP16 MAC verification on the ACTUAL packed VTCM crotons
     * (HVX-vectorized across 32 output columns for fast offline hexagon-sim). */
    unsigned long long e0 = hexagon_sim_read_pcycles();
    const uint32_t n_kb = k_dim >> 5;
    const uint16_t *ac = (const uint16_t *)act_vtcm;
    const uint16_t *wc = (const uint16_t *)wgt_vtcm;
    uint16_t       *oc = (uint16_t       *)out_vtcm;

    static float ea[32][1024] __attribute__((aligned(128)));
    static float ew_kc[1024][32] __attribute__((aligned(128)));
    for (uint32_t kb = 0u; kb < n_kb; kb++) {
        const uint16_t *ak = ac + (size_t)kb * 1024u;
        const uint16_t *wk = wc + (size_t)kb * 1024u;
        for (uint32_t r = 0u; r < 32u; r++) {
            const uint16_t *ar = ak + (size_t)(r >> 1) * 64u + (r & 1u);
            float *ed = &ea[r][kb * 32u];
            for (uint32_t k = 0u; k < 32u; k++) ed[k] = g_f16_lut[ar[k * 2u]];
        }
        for (uint32_t k = 0u; k < 32u; k++) {
            const uint16_t *wr = wk + (size_t)(k >> 1) * 64u + (k & 1u);
            float *ed = ew_kc[kb * 32u + k];
            for (uint32_t c = 0u; c < 32u; c++) ed[c] = g_f16_lut[wr[c * 2u]];
        }
    }
    float row_out[32] __attribute__((aligned(128)));
    for (uint32_t r = 0u; r < 32u; r++) {
        uint32_t ab0;
        memcpy(&ab0, &ea[r][0], 4u);
        HVX_Vector acc = Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R((int32_t)ab0),
                                              *(const HVX_Vector *)(const void *)ew_kc[0]);
        for (uint32_t k = 1u; k < k_dim; k++) {
            uint32_t ab;
            memcpy(&ab, &ea[r][k], 4u);
            HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R((int32_t)ab),
                                                   *(const HVX_Vector *)(const void *)ew_kc[k]);
            acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, prod);
        }
        *(HVX_Vector *)(void *)row_out = Q6_Vsf_equals_Vqf32(acc);
        uint16_t *orow = oc + (size_t)(r >> 1) * 64u + (r & 1u);
        for (uint32_t c = 0u; c < 32u; c++) {
            orow[c * 2u] = q4_f32_to_f16_bits(row_out[c]);
        }
    }
    g_sim_emu_cyc += (hexagon_sim_read_pcycles() - e0);
}

/* =========================================================================
 * Deterministic PRNG & Accuracy Metrics
 * ========================================================================= */

static uint32_t g_rng = 0x13579BDFu;
static inline uint32_t rng_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}
static inline float rng_f32(float lo, float hi) {
    float u = (float)((rng_u32() >> 8) & 0xFFFFFFu) / 16777216.0f;
    return lo + u * (hi - lo);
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

static inline void wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)(v >> 8);
}

static inline int fast_round_i32(float v) {
    return (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
}

/* Pack FP32 [N, K] into exact TILE32 Q8_G64 / W6_G64 / W4_G64 (scale_exp_bias=+7) */
static void pack_tile32_weights(uint16_t qtype, int8_t exp_bias,
                                const float *W_f32, uint32_t N, uint32_t K,
                                uint8_t *dst) {
    const uint32_t ng      = K >> 6;
    const uint32_t n_tiles = (N + 31u) >> 5;
    const float    sh_mul  = ldexpf(1.0f, (int)exp_bias);
    size_t tbytes = 0u;
    if (qtype == Q4_QT_HVX_Q8_G64) tbytes = (size_t)33u * K;
    else if (qtype == Q4_QT_HVX_W6_G64) tbytes = (size_t)25u * K;
    else tbytes = (size_t)17u * K;

    memset(dst, 0, (size_t)n_tiles * tbytes);
    for (uint32_t ti = 0u; ti < n_tiles; ti++) {
        uint8_t *tile = dst + (size_t)ti * tbytes;
        for (uint32_t r = 0u; r < 32u; r++) {
            uint32_t row = ti * 32u + r;
            if (row >= N) continue;
            const float *wr = W_f32 + (size_t)row * K;
            if (qtype == Q4_QT_HVX_Q8_G64) {
                int8_t  *qr = (int8_t *)(tile + (size_t)r * K);
                uint8_t *sr = tile + (size_t)32u * K + (size_t)r * ng * 2u;
                for (uint32_t g = 0u; g < ng; g++) {
                    float am = 0.0f;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        float v = fabsf(wr[g * 64u + i]);
                        if (v > am) am = v;
                    }
                    float s = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
                    uint16_t sh = q4_f32_to_f16_bits(s * sh_mul);
                    wr_u16(sr + 2u * g, sh);
                    float s_eff = q4_f16_to_f32_bits(sh) / sh_mul;
                    float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        int q = fast_round_i32(wr[g * 64u + i] * inv_s);
                        if (q < -127) q = -127;
                        if (q >  127) q =  127;
                        qr[g * 64u + i] = (int8_t)q;
                    }
                }
            } else if (qtype == Q4_QT_HVX_W4_G64) {
                uint8_t *qr = tile + (size_t)r * (K >> 1);
                uint8_t *sr = tile + (size_t)16u * K + (size_t)r * ng * 2u;
                uint8_t qrow[12288];
                for (uint32_t g = 0u; g < ng; g++) {
                    float am = 0.0f;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        float v = fabsf(wr[g * 64u + i]);
                        if (v > am) am = v;
                    }
                    float s = (am > 1e-12f) ? (am / 15.0f) : 0.0f;
                    uint16_t sh = q4_f32_to_f16_bits(s * sh_mul);
                    wr_u16(sr + 2u * g, sh);
                    float s_eff = q4_f16_to_f32_bits(sh) / sh_mul;
                    float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        int q = fast_round_i32((wr[g * 64u + i] * inv_s + 15.0f) * 0.5f);
                        if (q < 0) q = 0;
                        if (q > 15) q = 15;
                        qrow[g * 64u + i] = (uint8_t)q;
                    }
                }
                for (uint32_t c = 0u; c < K; c += 256u) {
                    uint8_t *blk = qr + (c >> 1);
                    for (uint32_t i = 0u; i < 64u; i++) {
                        blk[i]       = (uint8_t)((qrow[c + i] & 0x0Fu) | ((qrow[c + 128u + i] & 0x0Fu) << 4));
                        blk[i + 64u] = (uint8_t)((qrow[c + 64u + i] & 0x0Fu) | ((qrow[c + 192u + i] & 0x0Fu) << 4));
                    }
                }
            } else { /* W6_G64 */
                uint8_t *l4 = tile + (size_t)r * (K >> 1);
                uint8_t *h2 = tile + (size_t)16u * K + (size_t)r * (K >> 2);
                uint8_t *sr = tile + (size_t)24u * K + (size_t)r * ng * 2u;
                uint8_t qrow[12288];
                for (uint32_t g = 0u; g < ng; g++) {
                    float am = 0.0f;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        float v = fabsf(wr[g * 64u + i]);
                        if (v > am) am = v;
                    }
                    float s = (am > 1e-12f) ? (am / 63.0f) : 0.0f;
                    uint16_t sh = q4_f32_to_f16_bits(s * sh_mul);
                    wr_u16(sr + 2u * g, sh);
                    float s_eff = q4_f16_to_f32_bits(sh) / sh_mul;
                    float inv_s = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
                    for (uint32_t i = 0u; i < 64u; i++) {
                        int q = fast_round_i32((wr[g * 64u + i] * inv_s + 63.0f) * 0.5f);
                        if (q < 0) q = 0;
                        if (q > 63) q = 63;
                        qrow[g * 64u + i] = (uint8_t)q;
                    }
                }
                for (uint32_t c = 0u; c < K; c += 512u) {
                    uint8_t *bh = h2 + (c >> 2);
                    for (uint32_t seg = 0u; seg < 4u; seg++) {
                        uint8_t *bl = l4 + ((c + (seg & 2u) * 128u) >> 1);
                        uint32_t nsh = (seg & 1u) * 4u;
                        uint32_t hsh = seg * 2u;
                        for (uint32_t i = 0u; i < 64u; i++) {
                            uint8_t qa = qrow[c + seg * 128u + i];
                            uint8_t qb = qrow[c + seg * 128u + 64u + i];
                            bl[i]       |= (uint8_t)((qa & 0x0Fu) << nsh);
                            bl[i + 64u] |= (uint8_t)((qb & 0x0Fu) << nsh);
                            bh[i]       |= (uint8_t)(((qa >> 4) & 3u) << hsh);
                            bh[i + 64u] |= (uint8_t)(((qb >> 4) & 3u) << hsh);
                        }
                    }
                }
            }
        }
    }
}

/* =========================================================================
 * Test 1: N-Axis mRoPE (4D FLUX.2, 3D Z-Image, 3D Qwen-Image) & 1D NeoX
 * ========================================================================= */

static int test_mrope(q4_img_session_t *sess) {
    int fails = 0;
    const struct { const char *name; uint32_t n_tok; uint32_t n_heads; uint32_t is_neox; } cases[5] = {
        { "FLUX.2-4D-[32,32,32,32]", 64u, 24u, 0u },
        { "Z-Image-3D-[32,48,48]",   32u, 30u, 0u },
        { "QwenImg-3D-[16,56,56]",   32u, 24u, 0u },
        { "Qwen3-TE-1D-NeoX",        32u, 32u, 1u },
        { "BailingMoeV2-Part64",     32u, 16u, 2u }
    };
    for (int ci = 0; ci < 5; ci++) {
        uint32_t nt = cases[ci].n_tok, nh = cases[ci].n_heads;
        size_t x_n = (size_t)nt * nh * 128u;
        float *x_asm  = (float *)memalign(128u, x_n * sizeof(float));
        float *x_ref  = (float *)memalign(128u, x_n * sizeof(float));
        float *x_orig = (float *)memalign(128u, x_n * sizeof(float));
        float *ctab   = (float *)memalign(128u, (size_t)nt * 64u * sizeof(float));
        float *stab   = (float *)memalign(128u, (size_t)nt * 64u * sizeof(float));
        for (size_t i = 0u; i < x_n; i++) x_orig[i] = x_asm[i] = x_ref[i] = rng_f32(-3.0f, 3.0f);
        for (size_t i = 0u; i < (size_t)nt * 64u; i++) {
            /* Exact rational unit-circle (cos, sin): c^2 + s^2 == 1.0 (fast in sim) */
            float t  = rng_f32(-3.0f, 3.0f);
            float t2 = t * t;
            float iv = 1.0f / (1.0f + t2);
            ctab[i] = (1.0f - t2) * iv;
            stab[i] = (2.0f * t)  * iv;
        }

        q4_img_mrope_params_t p;
        memset(&p, 0, sizeof(p));
        p.cos_va  = (uint64_t)(uintptr_t)ctab;
        p.sin_va  = (uint64_t)(uintptr_t)stab;
        p.n_tok   = nt;
        p.n_heads = nh;
        p.is_neox = cases[ci].is_neox;

        p.x_va = (uint64_t)(uintptr_t)x_ref;
        p.flags = Q4_IMG_OP_FLAG_REF_C;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        (void)q4_img_mrope_run(sess, &p);
        unsigned long long cyc_c = hexagon_sim_read_pcycles() - c0;

        p.x_va = (uint64_t)(uintptr_t)x_asm;
        p.flags = 0u;
        c0 = hexagon_sim_read_pcycles();
        (void)q4_img_mrope_run(sess, &p);
        unsigned long long cyc_s = hexagon_sim_read_pcycles() - c0;

        double cosv = 0.0; float merr = 0.0f; int nans = 0;
        compute_metrics(x_asm, x_ref, x_n, &cosv, &merr, &nans);
        int id_diffs = 0;
        if (cases[ci].is_neox == 2u) {
            /* Verify upper [64..127] dims of every head are bit-identical to x_orig! */
            for (uint32_t t = 0u; t < nt; t++) {
                for (uint32_t h = 0u; h < nh; h++) {
                    size_t base = ((size_t)t * nh + h) * 128u;
                    for (uint32_t d = 64u; d < 128u; d++) {
                        if (memcmp(&x_asm[base + d], &x_orig[base + d], 4u) != 0) id_diffs++;
                    }
                }
            }
        }
        int ok = (nans == 0 && merr <= 1.0e-5f && id_diffs == 0);
        printf("[mRoPE] %-24s max_err=%.2e cos=%.7f id_diff=%d C=%llu ASM=%llu (%.1fx) %s\n",
               cases[ci].name, merr, cosv, id_diffs, cyc_c, cyc_s,
               (double)cyc_c / (double)(cyc_s ? cyc_s : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(x_asm); free(x_ref); free(x_orig); free(ctab); free(stab);
    }
    return fails;
}

/* =========================================================================
 * Test 2: Strict FP32/QF32 AdaLN-Zero (incl. LiteRT #5654 guard) & gate_res_add
 * ========================================================================= */

static int test_adaln_and_gate(q4_img_session_t *sess) {
    int fails = 0;
    const uint32_t dims[2] = { 3072u, 3840u };
    for (int di = 0; di < 2; di++) {
        uint32_t D = dims[di], nt = 8u;
        size_t n = (size_t)nt * D;
        float *x     = (float *)memalign(128u, n * sizeof(float));
        float *shift = (float *)memalign(128u, D * sizeof(float));
        float *scale = (float *)memalign(128u, D * sizeof(float));
        float *gate  = (float *)memalign(128u, D * sizeof(float));
        float *y_asm = (float *)memalign(128u, n * sizeof(float));
        float *y_ref = (float *)memalign(128u, n * sizeof(float));

        for (uint32_t t = 0u; t < nt; t++) {
            /* Row 0..5: standard activations; Row 6..7: LiteRT #5654 large-mean/small-var! */
            float bias_m = (t >= 6u) ? 10000.0f : 0.0f;
            float amp    = (t >= 6u) ? 0.01f    : 2.0f;
            for (uint32_t d = 0u; d < D; d++) {
                x[(size_t)t * D + d] = bias_m + rng_f32(-amp, amp);
            }
        }
        for (uint32_t d = 0u; d < D; d++) {
            shift[d] = rng_f32(-0.5f, 0.5f);
            scale[d] = rng_f32(-0.5f, 0.5f);
            gate[d]  = rng_f32(-1.0f, 1.0f);
        }

        /* 2a. AdaLN-Zero mod */
        q4_img_adaln_params_t ap;
        memset(&ap, 0, sizeof(ap));
        ap.x_va        = (uint64_t)(uintptr_t)x;
        ap.shift_va    = (uint64_t)(uintptr_t)shift;
        ap.scale_va    = (uint64_t)(uintptr_t)scale;
        ap.n_tok       = nt;
        ap.hidden_size = D;
        ap.eps         = 1.0e-6f;
        ap.op_kind     = 0u;

        ap.dst_va = (uint64_t)(uintptr_t)y_ref;
        ap.flags  = Q4_IMG_OP_FLAG_REF_C;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        (void)q4_img_adaln_run(sess, &ap);
        unsigned long long cyc_c = hexagon_sim_read_pcycles() - c0;

        ap.dst_va = (uint64_t)(uintptr_t)y_asm;
        ap.flags  = 0u;
        c0 = hexagon_sim_read_pcycles();
        (void)q4_img_adaln_run(sess, &ap);
        unsigned long long cyc_s = hexagon_sim_read_pcycles() - c0;

        double cosv = 0.0; float merr = 0.0f; int nans = 0;
        compute_metrics(y_asm, y_ref, n, &cosv, &merr, &nans);
        int ok = (nans == 0 && merr <= 1.0e-5f);
        printf("[AdaLN] D=%-4lu (incl. 1e4 mean) max_err=%.2e cos=%.7f C=%llu ASM=%llu (%.1fx) %s\n",
               (unsigned long)D, merr, cosv, cyc_c, cyc_s,
               (double)cyc_c / (double)(cyc_s ? cyc_s : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;

        /* 2b. gate_res_add (fresh realistic residual y in [-2, +2]) */
        for (size_t i = 0u; i < n; i++) {
            x[i]     = rng_f32(-2.0f, 2.0f);
            y_asm[i] = y_ref[i] = rng_f32(-2.0f, 2.0f);
        }
        ap.op_kind = 1u;
        ap.gate_va = (uint64_t)(uintptr_t)gate;
        ap.dst_va  = (uint64_t)(uintptr_t)y_ref;
        ap.flags   = Q4_IMG_OP_FLAG_REF_C;
        c0 = hexagon_sim_read_pcycles();
        (void)q4_img_adaln_run(sess, &ap);
        cyc_c = hexagon_sim_read_pcycles() - c0;

        ap.dst_va = (uint64_t)(uintptr_t)y_asm;
        ap.flags  = 0u;
        c0 = hexagon_sim_read_pcycles();
        (void)q4_img_adaln_run(sess, &ap);
        cyc_s = hexagon_sim_read_pcycles() - c0;

        compute_metrics(y_asm, y_ref, n, &cosv, &merr, &nans);
        ok = (nans == 0 && merr <= 1.0e-5f);
        printf("[GateR] D=%-4lu                  max_err=%.2e cos=%.7f C=%llu ASM=%llu (%.1fx) %s\n",
               (unsigned long)D, merr, cosv, cyc_c, cyc_s,
               (double)cyc_c / (double)(cyc_s ? cyc_s : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;

        free(x); free(shift); free(scale); free(gate); free(y_asm); free(y_ref);
    }
    return fails;
}

/* =========================================================================
 * Test 3: W8A16 (Q8_G64 incl. K=12,288, W6_G64, W4_G64+FWHT) & BF16 HMX GEMM
 * ========================================================================= */

static int run_one_gemm_case(q4_img_session_t *sess, const char *label,
                             uint16_t qtype, uint8_t layout, uint32_t M, uint32_t N, uint32_t K,
                             uint32_t tflags, uint32_t fwht_seed, int with_bias) {
    float *X     = (float *)memalign(128u, (size_t)M * K * sizeof(float));
    float *W_f32 = (float *)memalign(128u, (size_t)N * K * sizeof(float));
    float *bias  = with_bias ? (float *)memalign(128u, (size_t)N * sizeof(float)) : NULL;
    float *Y_hmx = (float *)memalign(128u, (size_t)(M + 1u) * N * sizeof(float));
    float *Y_ref = (float *)memalign(128u, (size_t)M * N * sizeof(float));
    const uint32_t canary_u = 0xDEADBEEFu;
    for (uint32_t i = 0u; i < N; i++) memcpy(&Y_hmx[(size_t)M * N + i], &canary_u, 4u);

    const float inv_s = 1.0f / sqrtf((float)K);
    for (size_t i = 0u; i < (size_t)M * K; i++) X[i]     = rng_f32(-1.5f, 1.5f);
    for (size_t i = 0u; i < (size_t)N * K; i++) W_f32[i] = rng_f32(-inv_s, inv_s);
    if (bias) for (uint32_t i = 0u; i < N; i++) bias[i] = rng_f32(-0.25f, 0.25f);

    uint8_t *W_pack = NULL;
    int8_t exp_bias = (qtype == Q4_QT_BF16) ? 0 : 7;
    if (qtype == Q4_QT_BF16) {
        W_pack = (uint8_t *)memalign(128u, (size_t)N * K * 2u);
        uint16_t *wb = (uint16_t *)W_pack;
        for (size_t i = 0u; i < (size_t)N * K; i++) wb[i] = q4_f32_to_bf16_bits(W_f32[i]);
    } else {
        uint32_t n_tiles = (N + 31u) >> 5;
        size_t tb = (qtype == Q4_QT_HVX_Q8_G64) ? (size_t)33u * K :
                    (qtype == Q4_QT_HVX_W6_G64) ? (size_t)25u * K : (size_t)17u * K;
        W_pack = (uint8_t *)memalign(128u, (size_t)n_tiles * tb);
        pack_tile32_weights(qtype, exp_bias, W_f32, N, K, W_pack);
    }

    q4_img_gemm_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.w.base_va64      = (uint64_t)(uintptr_t)W_pack;
    gp.w.bias_va64      = (uint64_t)(uintptr_t)bias;
    gp.w.n_rows         = N;
    gp.w.k_cols         = K;
    gp.w.qtype          = qtype;
    gp.w.layout_mode    = layout;
    gp.w.scale_exp_bias = exp_bias;
    gp.w.flags          = tflags;
    gp.w.fwht_seed      = fwht_seed;
    gp.x_va             = (uint64_t)(uintptr_t)X;
    gp.m_tokens         = M;
    gp.y_stride         = N;

    gp.y_va  = (uint64_t)(uintptr_t)Y_ref;
    gp.flags = Q4_IMG_OP_FLAG_REF_C;
    int rc_ref = Q4_OK;
    if ((tflags & Q4_IMG_TFLAG_FWHT64) != 0u || (uint64_t)M * (uint64_t)N * (uint64_t)K <= 8000000ULL) {
        rc_ref = q4_img_gemm_run(sess, &gp);
    } else {
        /* Exact HVX FP32 dot product over true dequantized weights (30x faster in sim for K=12288) */
        const uint32_t ng = K >> 6;
        const float inv_sh = ldexpf(1.0f, -(int)exp_bias);
        float *w_dq = (float *)memalign(128u, (size_t)K * sizeof(float));
        for (uint32_t n = 0u; n < N; n++) {
            if (qtype == Q4_QT_BF16) {
                const uint16_t *wb = (const uint16_t *)W_pack + (size_t)n * K;
                for (uint32_t k = 0u; k < K; k++) w_dq[k] = q4_bf16_to_f32_bits(wb[k]);
            } else {
                const uint8_t *tile = W_pack + (size_t)(n >> 5) * (size_t)33u * K;
                const uint32_t r = n & 31u;
                const int8_t *qr = (const int8_t *)(tile + (size_t)r * K);
                const uint8_t *sr = tile + (size_t)32u * K + (size_t)r * ng * 2u;
                for (uint32_t g = 0u; g < ng; g++) {
                    uint16_t sh = (uint16_t)sr[2u * g] | ((uint16_t)sr[2u * g + 1u] << 8);
                    float s = q4_f16_to_f32_bits(sh) * inv_sh;
                    for (uint32_t i = 0u; i < 64u; i++) w_dq[g * 64u + i] = (float)qr[g * 64u + i] * s;
                }
            }
            float bv = bias ? bias[n] : 0.0f;
            for (uint32_t m = 0u; m < M; m++) {
                Y_ref[(size_t)m * N + n] = q4_hvx_dot_f32_f32_v81(w_dq, X + (size_t)m * K, K) + bv;
            }
        }
        free(w_dq);
    }

    gp.y_va  = (uint64_t)(uintptr_t)Y_hmx;
    gp.flags = 0u;
    g_sim_emu_cyc = 0ULL;
    unsigned long long c0 = hexagon_sim_read_pcycles();
    int rc_hmx = q4_img_gemm_run(sess, &gp);
    unsigned long long cyc_hmx = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

    double cosv = 0.0; float merr = 0.0f; int nans = 0;
    compute_metrics(Y_hmx, Y_ref, (size_t)M * N, &cosv, &merr, &nans);
    int oob = 0;
    for (uint32_t i = 0u; i < N; i++) {
        uint32_t v = 0u;
        memcpy(&v, &Y_hmx[(size_t)M * N + i], 4u);
        if (v != canary_u) oob++;
    }
    const int is_q8_w8a8 = ((qtype == Q4_QT_HVX_Q8_G64 || qtype == Q4_QT_HVX_W4_G64) &&
                            layout == Q4_LAYOUT_HVX_TILE32 &&
                            M >= 32u && (tflags & Q4_IMG_TFLAG_FP32_ACCUM_REQ) == 0u);
    const double cos_min = is_q8_w8a8 ? 0.9995 : 0.99999;
    int ok = (rc_ref == Q4_OK && rc_hmx == Q4_OK && nans == 0 && oob == 0 && cosv >= cos_min);
    printf("[GEMM] %-26s M=%-3lu N=%-4lu K=%-5lu cos=%.7f max_err=%.2e oob=%d HMX=%llu cyc %s\n",
           label, (unsigned long)M, (unsigned long)N, (unsigned long)K,
           cosv, merr, oob, cyc_hmx, ok ? "PASS" : "FAIL");

    free(X); free(W_f32); free(bias); free(W_pack); free(Y_hmx); free(Y_ref);
    return ok ? 0 : 1;
}

/* Exact E4M3FN encoder (finite [-448,+448], 0 NaN codes) for FP8_E4M3 tests */
static uint8_t f32_to_fp8_e4m3_bits(float x) {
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
    return (uint8_t)(s | ((uint8_t)e << 3) | (uint8_t)m3);
}

static uint8_t *pack_fp8_e4m3_weights(const float *W_f32, uint32_t N, uint32_t K,
                                      uint32_t scale_group) {
    const size_t sc_off = ((size_t)N * K + 127u) & ~(size_t)127u;
    const size_t n_sc   = (scale_group == 64u) ? ((size_t)N * (K >> 6)) : (size_t)N;
    uint8_t *buf = (uint8_t *)memalign(128u, sc_off + n_sc * sizeof(float));
    memset(buf, 0, sc_off + n_sc * sizeof(float));
    float *sc_out = (float *)(buf + sc_off);
    for (uint32_t n = 0u; n < N; n++) {
        const float *wr = W_f32 + (size_t)n * K;
        uint8_t     *qd = buf + (size_t)n * K;
        if (scale_group == 64u) {
            const uint32_t ng = K >> 6;
            for (uint32_t g = 0u; g < ng; g++) {
                float am = 0.0f;
                for (uint32_t i = 0u; i < 64u; i++) {
                    float a = fabsf(wr[g * 64u + i]);
                    if (a > am) am = a;
                }
                float s = (am > 1e-12f) ? (am / 448.0f) : 1.0f;
                float inv = 1.0f / s;
                sc_out[(size_t)n * ng + g] = s;
                for (uint32_t i = 0u; i < 64u; i++) qd[g * 64u + i] = f32_to_fp8_e4m3_bits(wr[g * 64u + i] * inv);
            }
        } else {
            float am = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                float a = fabsf(wr[k]);
                if (a > am) am = a;
            }
            float s = (am > 1e-12f) ? (am / 448.0f) : 1.0f;
            float inv = 1.0f / s;
            sc_out[n] = s;
            for (uint32_t k = 0u; k < K; k++) qd[k] = f32_to_fp8_e4m3_bits(wr[k] * inv);
        }
    }
    return buf;
}

static int run_one_fp8_case(q4_img_session_t *sess, const char *label,
                            uint32_t M, uint32_t N, uint32_t K,
                            uint32_t scale_group, uint32_t tflags,
                            float x_amp, int with_bias) {
    float *X     = (float *)memalign(128u, (size_t)M * K * sizeof(float));
    float *W_f32 = (float *)memalign(128u, (size_t)N * K * sizeof(float));
    float *bias  = with_bias ? (float *)memalign(128u, (size_t)N * sizeof(float)) : NULL;
    float *Y_hmx = (float *)memalign(128u, (size_t)(M + 1u) * N * sizeof(float));
    float *Y_ref = (float *)memalign(128u, (size_t)M * N * sizeof(float));
    const uint32_t canary_u = 0xDEADBEEFu;
    for (uint32_t i = 0u; i < N; i++) memcpy(&Y_hmx[(size_t)M * N + i], &canary_u, 4u);

    const float inv_s = 1.0f / sqrtf((float)K);
    for (size_t i = 0u; i < (size_t)M * K; i++) X[i]     = rng_f32(-x_amp, x_amp);
    for (size_t i = 0u; i < (size_t)N * K; i++) W_f32[i] = rng_f32(-inv_s, inv_s);
    if (bias) for (uint32_t i = 0u; i < N; i++) bias[i] = rng_f32(-0.25f, 0.25f);

    uint8_t *W_pack = pack_fp8_e4m3_weights(W_f32, N, K, scale_group);

    q4_img_gemm_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.w.base_va64   = (uint64_t)(uintptr_t)W_pack;
    gp.w.bias_va64   = (uint64_t)(uintptr_t)bias;
    gp.w.n_rows      = N;
    gp.w.k_cols      = K;
    gp.w.qtype       = Q4_IMG_QT_FP8_E4M3;
    gp.w.layout_mode = Q4_LAYOUT_ROW_MAJOR;
    gp.w.flags       = tflags;
    gp.w.scale_group = scale_group;
    gp.x_va          = (uint64_t)(uintptr_t)X;
    gp.m_tokens      = M;
    gp.y_stride      = N;

    gp.y_va  = (uint64_t)(uintptr_t)Y_ref;
    gp.flags = Q4_IMG_OP_FLAG_REF_C;
    int rc_ref = q4_img_gemm_run(sess, &gp);

    gp.y_va  = (uint64_t)(uintptr_t)Y_hmx;
    gp.flags = 0u;
    g_sim_emu_cyc = 0ULL;
    unsigned long long c0 = hexagon_sim_read_pcycles();
    int rc_hmx = q4_img_gemm_run(sess, &gp);
    unsigned long long cyc_hmx = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

    double cosv = 0.0; float merr = 0.0f; int nans = 0;
    compute_metrics(Y_hmx, Y_ref, (size_t)M * N, &cosv, &merr, &nans);
    int oob = 0;
    for (uint32_t i = 0u; i < N; i++) {
        uint32_t v = 0u;
        memcpy(&v, &Y_hmx[(size_t)M * N + i], 4u);
        if (v != canary_u) oob++;
    }
    const int is_fp8_w8a8 = (scale_group == 0u && M >= 32u && (K & 127u) == 0u &&
                             (tflags & Q4_IMG_TFLAG_FP32_ACCUM_REQ) == 0u);
    const double cos_min = is_fp8_w8a8 ? 0.9995 : 0.9999;
    int ok = (rc_ref == Q4_OK && rc_hmx == Q4_OK && nans == 0 && oob == 0 && cosv >= cos_min);
    printf("[FP8 ] %-26s M=%-3lu N=%-4lu K=%-5lu cos=%.7f max_err=%.2e oob=%d HMX=%llu cyc %s\n",
           label, (unsigned long)M, (unsigned long)N, (unsigned long)K,
           cosv, merr, oob, cyc_hmx, ok ? "PASS" : "FAIL");

    free(X); free(W_f32); free(bias); free(W_pack); free(Y_hmx); free(Y_ref);
    return ok ? 0 : 1;
}

static int run_one_svd_case(q4_img_session_t *sess, const char *label,
                            uint32_t M, uint32_t N, uint32_t K,
                            uint32_t r, uint16_t svd_qtype,
                            uint32_t tflags, uint32_t fwht_seed,
                            float x_amp, int with_bias) {
    float *X     = (float *)memalign(128u, (size_t)M * K * sizeof(float));
    float *W_f32 = (float *)memalign(128u, (size_t)N * K * sizeof(float));
    float *bias  = with_bias ? (float *)memalign(128u, (size_t)N * sizeof(float)) : NULL;
    uint16_t *A  = (uint16_t *)memalign(128u, (size_t)N * r * sizeof(uint16_t));
    uint16_t *B  = (uint16_t *)memalign(128u, (size_t)r * K * sizeof(uint16_t));
    float *Y_hmx = (float *)memalign(128u, (size_t)(M + 1u) * N * sizeof(float));
    float *Y_ref = (float *)memalign(128u, (size_t)M * N * sizeof(float));
    const uint32_t canary_u = 0xDEADBEEFu;
    for (uint32_t i = 0u; i < N; i++) memcpy(&Y_hmx[(size_t)M * N + i], &canary_u, 4u);

    const float inv_s = 1.0f / sqrtf((float)K);
    const float inv_r = 0.5f / sqrtf((float)r);
    for (size_t i = 0u; i < (size_t)M * K; i++) X[i]     = rng_f32(-x_amp, x_amp);
    for (size_t i = 0u; i < (size_t)N * K; i++) W_f32[i] = rng_f32(-inv_s, inv_s);
    if (bias) for (uint32_t i = 0u; i < N; i++) bias[i] = rng_f32(-0.25f, 0.25f);
    for (size_t i = 0u; i < (size_t)N * r; i++) {
        float v = rng_f32(-inv_r, inv_r);
        A[i] = (svd_qtype == Q4_QT_BF16) ? q4_f32_to_bf16_bits(v) : q4_f32_to_f16_bits(v);
    }
    for (size_t i = 0u; i < (size_t)r * K; i++) {
        float v = rng_f32(-inv_s, inv_s);
        B[i] = (svd_qtype == Q4_QT_BF16) ? q4_f32_to_bf16_bits(v) : q4_f32_to_f16_bits(v);
    }

    uint32_t n_tiles = (N + 31u) >> 5;
    uint8_t *W_pack  = (uint8_t *)memalign(128u, (size_t)n_tiles * (size_t)17u * K);
    pack_tile32_weights(Q4_QT_HVX_W4_G64, 7, W_f32, N, K, W_pack);

    q4_img_gemm_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.w.base_va64      = (uint64_t)(uintptr_t)W_pack;
    gp.w.bias_va64      = (uint64_t)(uintptr_t)bias;
    gp.w.n_rows         = N;
    gp.w.k_cols         = K;
    gp.w.qtype          = Q4_QT_HVX_W4_G64;
    gp.w.layout_mode    = Q4_LAYOUT_HVX_TILE32;
    gp.w.scale_exp_bias = 7;
    gp.w.flags          = tflags | Q4_IMG_TFLAG_HAS_SVD_LOWRANK;
    gp.w.fwht_seed      = fwht_seed;
    gp.x_va             = (uint64_t)(uintptr_t)X;
    gp.m_tokens         = M;
    gp.y_stride         = N;
    gp.svd_a_va         = (uint64_t)(uintptr_t)A;
    gp.svd_b_va         = (uint64_t)(uintptr_t)B;
    gp.svd_rank         = r;
    gp.svd_qtype        = svd_qtype;

    gp.y_va  = (uint64_t)(uintptr_t)Y_ref;
    gp.flags = Q4_IMG_OP_FLAG_REF_C;
    int rc_ref = q4_img_gemm_run(sess, &gp);

    gp.y_va  = (uint64_t)(uintptr_t)Y_hmx;
    gp.flags = 0u;
    g_sim_emu_cyc = 0ULL;
    unsigned long long c0 = hexagon_sim_read_pcycles();
    int rc_hmx = q4_img_gemm_run(sess, &gp);
    unsigned long long cyc_hmx = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

    double cosv = 0.0; float merr = 0.0f; int nans = 0;
    compute_metrics(Y_hmx, Y_ref, (size_t)M * N, &cosv, &merr, &nans);
    int oob = 0;
    for (uint32_t i = 0u; i < N; i++) {
        uint32_t v = 0u;
        memcpy(&v, &Y_hmx[(size_t)M * N + i], 4u);
        if (v != canary_u) oob++;
    }
    int ok = (rc_ref == Q4_OK && rc_hmx == Q4_OK && nans == 0 && oob == 0 && cosv >= 0.99999);
    printf("[SVD ] %-26s M=%-3lu N=%-4lu K=%-5lu cos=%.7f max_err=%.2e oob=%d HMX=%llu cyc %s\n",
           label, (unsigned long)M, (unsigned long)N, (unsigned long)K,
           cosv, merr, oob, cyc_hmx, ok ? "PASS" : "FAIL");

    free(X); free(W_f32); free(bias); free(A); free(B); free(W_pack); free(Y_hmx); free(Y_ref);
    return ok ? 0 : 1;
}

static int test_gemms(q4_img_session_t *sess) {
    int fails = 0;
    fails += run_one_gemm_case(sess, "Q8_G64_W8A16",        Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32,
                               64u, 128u,   512u, 0u, 0u, 0);
    fails += run_one_gemm_case(sess, "Q8_G64_K12288_FLUX2", Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32,
                               32u,  64u, 12288u, 0u, 0u, 0);
    fails += run_one_gemm_case(sess, "W6_G64_W8A16",        Q4_QT_HVX_W6_G64, Q4_LAYOUT_HVX_TILE32,
                               48u, 128u,  1024u, 0u, 0u, 0);
    fails += run_one_gemm_case(sess, "W4_G64_FWHT_TAIL",    Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32,
                               37u,  96u,   512u, Q4_IMG_TFLAG_FWHT64, Q4_FWHT_SEED_CANONICAL, 1);
    fails += run_one_gemm_case(sess, "BF16_IMG_IN_K128",    Q4_QT_BF16,       Q4_LAYOUT_ROW_MAJOR,
                               48u, 128u,   128u, 0u, 0u, 1);
    fails += run_one_gemm_case(sess, "BF16_GLOBAL_K3072",   Q4_QT_BF16,       Q4_LAYOUT_ROW_MAJOR,
                               32u, 128u,  3072u, 0u, 0u, 1);
    /* Phase B.2+ (#1102): Native FP8_E4M3 (per-row + G=64), Fused W4_SVD_R64/R128, & 1/16 o_proj! */
    fails += run_one_fp8_case(sess, "FP8_E4M3_PERROW_K512",     64u, 128u, 512u,  0u, 0u, 1.5f, 1);
    fails += run_one_fp8_case(sess, "FP8_E4M3_G64_TAIL_K256",   32u,  96u, 256u, 64u, 0u, 1.5f, 1);
    fails += run_one_fp8_case(sess, "OPROJ_1_16_FP8_40K",       32u, 128u, 512u,  0u,
                              Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16, 40000.0f, 1);
    fails += run_one_gemm_case(sess, "OPROJ_1_16_Q8_G64",       Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32,
                               32u, 128u, 512u, Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16, 0u, 1);
    fails += run_one_svd_case(sess, "W4_SVD_R64_F16_FUSED",     64u, 128u, 512u,  64u, Q4_QT_F16,
                              0u, 0u, 1.5f, 1);
    fails += run_one_svd_case(sess, "W4_SVD_R32_F16_M17_PAD",   17u, 128u, 512u,  32u, Q4_QT_F16,
                              0u, 0u, 1.5f, 1);
    fails += run_one_svd_case(sess, "W4_SVD_R128_BF16_FWHT_T",  37u,  96u, 512u, 128u, Q4_QT_BF16,
                              Q4_IMG_TFLAG_FWHT64 | Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16,
                              Q4_FWHT_SEED_CANONICAL, 1000.0f, 1);
    /* Engine v1.5.0 (#1137): WanVAE BF16 K%32==0 (K=864, 96, 1632) + M=1..31 HMX pad verification! */
    fails += run_one_gemm_case(sess, "BF16_WANVAE_K864_M48",    Q4_QT_BF16,       Q4_LAYOUT_ROW_MAJOR,
                               48u, 128u,   864u, 0u, 0u, 1);
    fails += run_one_gemm_case(sess, "BF16_WANVAE_K864_M17_T",  Q4_QT_BF16,       Q4_LAYOUT_ROW_MAJOR,
                               17u,  96u,   864u, 0u, 0u, 1);
    fails += run_one_gemm_case(sess, "BF16_WANVAE_K96_M7",      Q4_QT_BF16,       Q4_LAYOUT_ROW_MAJOR,
                                7u,  96u,    96u, 0u, 0u, 1);
    fails += run_one_gemm_case(sess, "BF16_K1632_MULTI_KT_M31", Q4_QT_BF16,       Q4_LAYOUT_ROW_MAJOR,
                               31u, 128u,  1632u, 0u, 0u, 1);
    fails += run_one_gemm_case(sess, "W4_G64_M1_PAD_BAILING",   Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32,
                                1u, 128u,   512u, 0u, 0u, 0);
    fails += run_one_gemm_case(sess, "Q8_G64_M7_PAD_BAILING",   Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32,
                                7u, 128u,   512u, 0u, 0u, 1);
    fails += run_one_fp8_case(sess,  "FP8_E4M3_M17_PAD",        17u, 128u, 512u,  0u, 0u, 1.5f, 1);
    fails += run_one_fp8_case(sess,  "FP8_E4M3_M31_PAD",        31u, 128u, 512u,  0u, 0u, 1.5f, 1);
    /* Engine v1.5.1 (#1153): Multi-M weight-stationary, ci-outer/k0-inner, W8A16 nm=4 & split3! */
    fails += run_one_fp8_case(sess,  "FP8_M256_K1024_MULTI_M", 256u, 128u, 1024u, 0u, 0u, 1.5f, 1);
    fails += run_one_fp8_case(sess,  "FP8_G64_M128_K512_CI",   128u, 128u,  512u, 64u, 0u, 1.5f, 1);
    fails += run_one_gemm_case(sess, "BF16_WANVAE_M128_K864",  Q4_QT_BF16,        Q4_LAYOUT_ROW_MAJOR,
                               128u, 128u,   864u, 0u, 0u, 1);
    fails += run_one_gemm_case(sess, "W8A16_Q8_M128_K512",     Q4_QT_HVX_Q8_G64,  Q4_LAYOUT_HVX_TILE32,
                               128u, 128u,   512u, 0u, 0u, 1);
    /* Direct split3 QKV output test (zero qkv_tmp scratch & zero copy!) */
    {
        const uint32_t M = 96u, seg_n = 128u, N = 3u * seg_n, K = 256u;
        const uint32_t canary_u = 0x5A3CC3A5u;
        float canary_f = 0.0f;
        memcpy(&canary_f, &canary_u, 4u);
        float *X     = (float *)memalign(128u, (size_t)M * K * sizeof(float));
        float *W_f32 = (float *)memalign(128u, (size_t)N * K * sizeof(float));
        float *bias  = (float *)memalign(128u, (size_t)N * sizeof(float));
        float *Y_ref = (float *)memalign(128u, (size_t)M * N * sizeof(float));
        float *y0    = (float *)memalign(128u, ((size_t)M * seg_n + seg_n) * sizeof(float));
        float *y1    = (float *)memalign(128u, ((size_t)M * seg_n + seg_n) * sizeof(float));
        float *y2    = (float *)memalign(128u, ((size_t)M * seg_n + seg_n) * sizeof(float));
        for (size_t i = 0u; i < (size_t)M * K; i++) X[i]     = rng_f32(-1.5f, 1.5f);
        for (size_t i = 0u; i < (size_t)N * K; i++) W_f32[i] = rng_f32(-0.5f, 0.5f);
        for (uint32_t i = 0u; i < N; i++)           bias[i]  = rng_f32(-0.2f, 0.2f);
        for (uint32_t i = 0u; i < seg_n; i++) {
            y0[(size_t)M * seg_n + i] = canary_f;
            y1[(size_t)M * seg_n + i] = canary_f;
            y2[(size_t)M * seg_n + i] = canary_f;
        }
        uint8_t *W_pack = pack_fp8_e4m3_weights(W_f32, N, K, 0u);
        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w.base_va64   = (uint64_t)(uintptr_t)W_pack;
        gp.w.bias_va64   = (uint64_t)(uintptr_t)bias;
        gp.w.n_rows      = N;
        gp.w.k_cols      = K;
        gp.w.qtype       = Q4_IMG_QT_FP8_E4M3;
        gp.w.layout_mode = Q4_LAYOUT_ROW_MAJOR;
        gp.x_va          = (uint64_t)(uintptr_t)X;
        gp.y_va          = (uint64_t)(uintptr_t)Y_ref;
        gp.m_tokens      = M;
        gp.y_stride      = N;
        gp.flags         = Q4_IMG_OP_FLAG_REF_C;
        int rc_ref = q4_img_gemm_run(sess, &gp);

        gp.y_va  = 0ULL;
        gp.flags = 0u;
        g_sim_emu_cyc = 0ULL;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int rc_sp = q4_img_gemm_run_split3(sess, &gp, y0, y1, y2, seg_n);
        unsigned long long cyc_sp = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

        /* Reassemble y0/y1/y2 into contiguous buffer to compare against Y_ref */
        float *Y_cat = (float *)memalign(128u, (size_t)M * N * sizeof(float));
        for (uint32_t m = 0u; m < M; m++) {
            memcpy(Y_cat + (size_t)m * N + 0u * seg_n, y0 + (size_t)m * seg_n, seg_n * sizeof(float));
            memcpy(Y_cat + (size_t)m * N + 1u * seg_n, y1 + (size_t)m * seg_n, seg_n * sizeof(float));
            memcpy(Y_cat + (size_t)m * N + 2u * seg_n, y2 + (size_t)m * seg_n, seg_n * sizeof(float));
        }
        double cosv = 0.0; float merr = 0.0f; int nans = 0, oob = 0;
        compute_metrics(Y_cat, Y_ref, (size_t)M * N, &cosv, &merr, &nans);
        for (uint32_t i = 0u; i < seg_n; i++) {
            uint32_t v0 = 0u, v1 = 0u, v2 = 0u;
            memcpy(&v0, &y0[(size_t)M * seg_n + i], 4u);
            memcpy(&v1, &y1[(size_t)M * seg_n + i], 4u);
            memcpy(&v2, &y2[(size_t)M * seg_n + i], 4u);
            if (v0 != canary_u || v1 != canary_u || v2 != canary_u) oob++;
        }
        int ok = (rc_ref == Q4_OK && rc_sp == Q4_OK && nans == 0 && oob == 0 && cosv >= 0.9995);
        printf("[SPL3] %-26s M=%-3lu N=%-4lu K=%-5lu cos=%.7f max_err=%.2e oob=%d HMX=%llu cyc %s\n",
               "FP8_SPLIT3_QKV_M96", (unsigned long)M, (unsigned long)N, (unsigned long)K,
               cosv, merr, oob, cyc_sp, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(Y_cat); free(W_pack); free(y2); free(y1); free(y0);
        free(Y_ref); free(bias); free(W_f32); free(X);
    }
    return fails;
}

/* =========================================================================
 * Test 4: head_dim=128 HMX FlashAttention (FULL / CAUSAL / PREFIX_KV / N=4096)
 * ========================================================================= */

/* Exact Cody-Waite IEEE-754 FP32 expf (< 2e-7 rel err on [-87, 0], ~15 cyc vs 2000 cyc libm). */
static inline float fast_ref_expf(float x) {
    if (x <= -87.3365f) return 0.0f;
    if (x >= 88.0f)     return 1.65e38f;
    const float inv_ln2 = 1.4426950408889634f;
    float t = x * inv_ln2;
    int32_t k = (int32_t)(t >= 0.0f ? (t + 0.5f) : (t - 0.5f));
    float kf = (float)k;
    float r = (x - kf * 0.693145751953125f) - kf * 1.428606765330187e-6f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
              r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
    uint32_t bits = (uint32_t)(k + 127) << 23;
    float s;
    memcpy(&s, &bits, 4u);
    return p * s;
}

static void ref_flash_attn_exact(const float *Q, const float *K, const float *V,
                                 const float *K_pre, const float *V_pre,
                                 float *O, uint32_t mode, uint32_t n_q, uint32_t n_kv,
                                 uint32_t n_pre, uint32_t nh, uint32_t nkv_h,
                                 int32_t causal_off, float scale) {
    const uint32_t gqa = nh / nkv_h;
    const uint32_t np  = (mode == Q4_IMG_ATTN_PREFIX_KV) ? n_pre : 0u;
    const uint32_t tot = np + n_kv;
    float o_acc[128] __attribute__((aligned(128)));
    for (uint32_t h = 0u; h < nh; h++) {
        const uint32_t kh = h / gqa;
        for (uint32_t qi = 0u; qi < n_q; qi++) {
            const float *qr = Q + ((size_t)qi * nh + h) * 128u;
            float m_max = -FLT_MAX, l_sum = 0.0f;
            memset(o_acc, 0, sizeof(o_acc));
            uint32_t kv_end = tot;
            if (mode == Q4_IMG_ATTN_CAUSAL) {
                int64_t lim = (int64_t)qi + (int64_t)causal_off + 1;
                kv_end = (lim <= 0) ? 0u : (((uint64_t)lim < (uint64_t)tot) ? (uint32_t)lim : tot);
            }
            for (uint32_t ki = 0u; ki < kv_end; ki++) {
                const float *kr = (ki < np) ? (K_pre + ((size_t)ki * nkv_h + kh) * 128u)
                                            : (K     + ((size_t)(ki - np) * nkv_h + kh) * 128u);
                const float *vr = (ki < np) ? (V_pre + ((size_t)ki * nkv_h + kh) * 128u)
                                            : (V     + ((size_t)(ki - np) * nkv_h + kh) * 128u);
                float s = q4_hvx_dot_f32_f32_v81(qr, kr, 128u) * scale;
                if (s > m_max) {
                    float alpha = (m_max > -1.0e29f) ? fast_ref_expf(m_max - s) : 0.0f;
                    q4_hvx_vec_scale_axpy_f32_v81(o_acc, vr, alpha, 1.0f, 128u);
                    l_sum = l_sum * alpha + 1.0f;
                    m_max = s;
                } else {
                    float p = fast_ref_expf(s - m_max);
                    q4_hvx_vec_axpy_f32_v81(o_acc, vr, p, 128u);
                    l_sum += p;
                }
            }
            float *dst = O + ((size_t)qi * nh + h) * 128u;
            if (l_sum > 0.0f) {
                q4_hvx_vec_scale_f32_v81(o_acc, 1.0f / l_sum, 128u);
                memcpy(dst, o_acc, 128u * sizeof(float));
            } else {
                memset(dst, 0, 128u * sizeof(float));
            }
        }
    }
}

static int run_one_attn_case(q4_img_session_t *sess, const char *label,
                             uint32_t mode, uint32_t n_q, uint32_t n_kv, uint32_t n_pre,
                             uint32_t nh, uint32_t nkv_h, int32_t causal_off) {
    float *Q     = (float *)memalign(128u, (size_t)n_q  * nh    * 128u * sizeof(float));
    float *K     = (float *)memalign(128u, (size_t)n_kv * nkv_h * 128u * sizeof(float));
    float *V     = (float *)memalign(128u, (size_t)n_kv * nkv_h * 128u * sizeof(float));
    float *K_pre = n_pre ? (float *)memalign(128u, (size_t)n_pre * nkv_h * 128u * sizeof(float)) : NULL;
    float *V_pre = n_pre ? (float *)memalign(128u, (size_t)n_pre * nkv_h * 128u * sizeof(float)) : NULL;
    float *O_hmx = (float *)memalign(128u, (size_t)n_q  * nh    * 128u * sizeof(float));
    float *O_ref = (float *)memalign(128u, (size_t)n_q  * nh    * 128u * sizeof(float));

    for (size_t i = 0u; i < (size_t)n_q  * nh    * 128u; i++) Q[i] = rng_f32(-1.2f, 1.2f);
    for (size_t i = 0u; i < (size_t)n_kv * nkv_h * 128u; i++) K[i] = rng_f32(-1.2f, 1.2f);
    for (size_t i = 0u; i < (size_t)n_kv * nkv_h * 128u; i++) V[i] = rng_f32(-1.0f, 1.0f);
    if (K_pre) {
        for (size_t i = 0u; i < (size_t)n_pre * nkv_h * 128u; i++) K_pre[i] = rng_f32(-1.2f, 1.2f);
        for (size_t i = 0u; i < (size_t)n_pre * nkv_h * 128u; i++) V_pre[i] = rng_f32(-1.0f, 1.0f);
    }

    q4_img_attn_params_t ap;
    memset(&ap, 0, sizeof(ap));
    ap.q_va          = (uint64_t)(uintptr_t)Q;
    ap.k_va          = (uint64_t)(uintptr_t)K;
    ap.v_va          = (uint64_t)(uintptr_t)V;
    ap.k_prefix_va   = (uint64_t)(uintptr_t)K_pre;
    ap.v_prefix_va   = (uint64_t)(uintptr_t)V_pre;
    ap.n_q           = n_q;
    ap.n_kv          = n_kv;
    ap.n_prefix      = n_pre;
    ap.n_heads       = nh;
    ap.n_kv_heads    = nkv_h;
    ap.head_dim      = 128u;
    ap.mode          = mode;
    ap.causal_offset = causal_off;
    ap.attn_scale    = 1.0f / sqrtf(128.0f);

    int rc_ref = Q4_OK;
    if ((uint64_t)n_q * (uint64_t)(n_kv + n_pre) * (uint64_t)nh <= 16384ULL) {
        ap.o_va  = (uint64_t)(uintptr_t)O_ref;
        ap.flags = Q4_IMG_OP_FLAG_REF_C;
        rc_ref   = q4_img_attn_run(sess, &ap);
    } else {
        ref_flash_attn_exact(Q, K, V, K_pre, V_pre, O_ref, mode, n_q, n_kv, n_pre,
                             nh, nkv_h, causal_off, ap.attn_scale);
    }

    ap.o_va  = (uint64_t)(uintptr_t)O_hmx;
    ap.flags = 0u;
    g_sim_emu_cyc = 0ULL;
    unsigned long long c0 = hexagon_sim_read_pcycles();
    int rc_hmx = q4_img_attn_run(sess, &ap);
    unsigned long long cyc_hmx = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

    double cosv = 0.0; float merr = 0.0f; int nans = 0;
    compute_metrics(O_hmx, O_ref, (size_t)n_q * nh * 128u, &cosv, &merr, &nans);
    int ok = (rc_ref == Q4_OK && rc_hmx == Q4_OK && nans == 0 && merr <= 1.0e-3f);
    printf("[ATTN] %-24s Q=%-4lu KV=%-4lu H=%lu/%lu max_err=%.2e cos=%.7f HMX=%llu cyc %s\n",
           label, (unsigned long)n_q, (unsigned long)(n_kv + n_pre),
           (unsigned long)nh, (unsigned long)nkv_h, merr, cosv, cyc_hmx, ok ? "PASS" : "FAIL");

    free(Q); free(K); free(V); free(K_pre); free(V_pre); free(O_hmx); free(O_ref);
    return ok ? 0 : 1;
}

static int run_one_sage_ab_case(q4_img_session_t *sess, const char *label,
                                uint32_t mode, uint32_t n_q, uint32_t n_kv, uint32_t n_pre,
                                uint32_t nh, uint32_t nkv_h, int32_t causal_off) {
    float *Q      = (float *)memalign(128u, (size_t)n_q  * nh    * 128u * sizeof(float));
    float *K      = (float *)memalign(128u, (size_t)n_kv * nkv_h * 128u * sizeof(float));
    float *V      = (float *)memalign(128u, (size_t)n_kv * nkv_h * 128u * sizeof(float));
    float *K_pre  = n_pre ? (float *)memalign(128u, (size_t)n_pre * nkv_h * 128u * sizeof(float)) : NULL;
    float *V_pre  = n_pre ? (float *)memalign(128u, (size_t)n_pre * nkv_h * 128u * sizeof(float)) : NULL;
    float *O_fp16 = (float *)memalign(128u, (size_t)n_q  * nh    * 128u * sizeof(float));
    float *O_sage = (float *)memalign(128u, (size_t)n_q  * nh    * 128u * sizeof(float));
    float *O_ref  = (float *)memalign(128u, (size_t)n_q  * nh    * 128u * sizeof(float));

    for (size_t i = 0u; i < (size_t)n_q  * nh    * 128u; i++) Q[i] = rng_f32(-1.2f, 1.2f);
    for (size_t i = 0u; i < (size_t)n_kv * nkv_h * 128u; i++) {
        uint32_t ch = (uint32_t)(i & 127u);
        /* Inject realistic DiT DC channel outliers (+5.0f on 8 channels) to prove K mean-centering! */
        float dc = ((ch & 15u) == 0u) ? 5.0f : 0.0f;
        K[i] = rng_f32(-1.2f, 1.2f) + dc;
    }
    for (size_t i = 0u; i < (size_t)n_kv * nkv_h * 128u; i++) V[i] = rng_f32(-1.0f, 1.0f);
    if (K_pre) {
        for (size_t i = 0u; i < (size_t)n_pre * nkv_h * 128u; i++) {
            float dc = (((uint32_t)(i & 127u) & 15u) == 0u) ? 5.0f : 0.0f;
            K_pre[i] = rng_f32(-1.2f, 1.2f) + dc;
        }
        for (size_t i = 0u; i < (size_t)n_pre * nkv_h * 128u; i++) V_pre[i] = rng_f32(-1.0f, 1.0f);
    }

    q4_img_attn_params_t ap;
    memset(&ap, 0, sizeof(ap));
    ap.q_va          = (uint64_t)(uintptr_t)Q;
    ap.k_va          = (uint64_t)(uintptr_t)K;
    ap.v_va          = (uint64_t)(uintptr_t)V;
    ap.k_prefix_va   = (uint64_t)(uintptr_t)K_pre;
    ap.v_prefix_va   = (uint64_t)(uintptr_t)V_pre;
    ap.n_q           = n_q;
    ap.n_kv          = n_kv;
    ap.n_prefix      = n_pre;
    ap.n_heads       = nh;
    ap.n_kv_heads    = nkv_h;
    ap.head_dim      = 128u;
    ap.mode          = mode;
    ap.causal_offset = causal_off;
    ap.attn_scale    = 1.0f / sqrtf(128.0f);

    ref_flash_attn_exact(Q, K, V, K_pre, V_pre, O_ref, mode, n_q, n_kv, n_pre,
                         nh, nkv_h, causal_off, ap.attn_scale);

    /* A: FP16 QK^T baseline */
    ap.o_va  = (uint64_t)(uintptr_t)O_fp16;
    ap.flags = 0u;
    g_sim_emu_cyc = 0ULL;
    unsigned long long c0 = hexagon_sim_read_pcycles();
    int rc_fp16 = q4_img_attn_run(sess, &ap);
    unsigned long long cyc_fp16 = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

    /* B: SageAttention v1 (K-centered INT8 QK^T + FP16 PV) */
    ap.o_va  = (uint64_t)(uintptr_t)O_sage;
    ap.flags = IMG_ATTN_FLAG_SAGE_INT8_QK;
    g_sim_emu_cyc = 0ULL;
    c0 = hexagon_sim_read_pcycles();
    int rc_sage = q4_img_attn_run(sess, &ap);
    unsigned long long cyc_sage = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

    double cosv = 0.0; float merr = 0.0f; int nans = 0;
    compute_metrics(O_sage, O_ref, (size_t)n_q * nh * 128u, &cosv, &merr, &nans);
    double spd = (double)cyc_fp16 / (double)(cyc_sage ? cyc_sage : 1ULL);
    int ok = (rc_fp16 == Q4_OK && rc_sage == Q4_OK && nans == 0 &&
              cosv >= 0.9995 && merr <= 3.0e-3f && cyc_sage <= cyc_fp16 + (cyc_fp16 >> 3));
    printf("[SAGE] %-24s Q=%-4lu KV=%-4lu H=%lu/%lu max_err=%.2e cos=%.7f FP16=%llu SAGE=%llu (%.2fx) %s\n",
           label, (unsigned long)n_q, (unsigned long)(n_kv + n_pre),
           (unsigned long)nh, (unsigned long)nkv_h, merr, cosv,
           cyc_fp16, cyc_sage, spd, ok ? "PASS" : "FAIL");

    free(Q); free(K); free(V); free(K_pre); free(V_pre); free(O_fp16); free(O_sage); free(O_ref);
    return ok ? 0 : 1;
}

static int test_flash_attn(q4_img_session_t *sess) {
    int fails = 0;
    fails += run_one_attn_case(sess, "FULL_N64_REFC_CHK",  Q4_IMG_ATTN_FULL,       64u,   64u,  0u, 2u, 2u, 0);
    fails += run_one_attn_case(sess, "FULL_N256_MHA",      Q4_IMG_ATTN_FULL,      256u,  256u,  0u, 2u, 2u, 0);
    fails += run_one_attn_case(sess, "FULL_N512_MHA",      Q4_IMG_ATTN_FULL,      512u,  512u,  0u, 1u, 1u, 0);
    fails += run_one_attn_case(sess, "CAUSAL_N300_GQA4",   Q4_IMG_ATTN_CAUSAL,    300u,  300u,  0u, 4u, 1u, 0);
    fails += run_one_attn_case(sess, "PREFIX_KV_96+160",   Q4_IMG_ATTN_PREFIX_KV, 160u,  160u, 96u, 2u, 2u, 0);
    fails += run_one_attn_case(sess, "FULL_N4096_LONGKV",  Q4_IMG_ATTN_FULL,       64u, 4096u,  0u, 1u, 1u, 0);
    /* Phase B.2+ (#1102): SageAttention v1 K-centered INT8 QK^T + FP16 PV (A/B vs FP16!) */
    fails += run_one_sage_ab_case(sess, "SAGE_FULL_N256_MHA",    Q4_IMG_ATTN_FULL,      256u, 256u,  0u, 2u, 2u, 0);
    fails += run_one_sage_ab_case(sess, "SAGE_CAUSAL_N300_GQA4", Q4_IMG_ATTN_CAUSAL,    300u, 300u,  0u, 4u, 1u, 0);
    fails += run_one_sage_ab_case(sess, "SAGE_PREFIX_KV_96+160", Q4_IMG_ATTN_PREFIX_KV, 160u, 160u, 96u, 2u, 2u, 0);
    return fails;
}

/* =========================================================================
 * Test 5: Randomized Non-4 MiB-Aligned vtcm_base Stress Test (#894)
 * ========================================================================= */

static int check_hmx_sec(uintptr_t base, size_t off, size_t len, size_t align) {
    uintptr_t va0 = base + (uintptr_t)off;
    uintptr_t va1 = va0 + (uintptr_t)len + (uintptr_t)Q4_IMG_VTCM_HMX_GUARD_BYTES - 1u;
    if ((va0 & (uintptr_t)(align - 1u)) != 0u) return 1;
    if ((va0 >> 22) != (va1 >> 22)) return 1;
    return 0;
}

static int check_disjoint(const size_t *offs, const size_t *lens, int n) {
    /* Fast O(n) monotonic check (covers all sorted VTCM layouts); falls back to O(n^2) if unsorted */
    int sorted = 1;
    for (int i = 0; i + 1 < n; i++) {
        if (offs[i] > offs[i + 1]) { sorted = 0; break; }
        if (offs[i] + lens[i] > offs[i + 1]) return 1;
    }
    if (sorted) return 0;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            size_t a0 = offs[i], a1 = offs[i] + lens[i];
            size_t b0 = offs[j], b1 = offs[j] + lens[j];
            if (a0 < b1 && b0 < a1) return 1;
        }
    }
    return 0;
}

static int test_vtcm_tlb_stress(void) {
    int crossings = 0, overlaps = 0, attn_over512k = 0;
    uint32_t tested_gemm = 0u, tested_attn = 0u;
    uint32_t tested_gemm_v151 = 0u, tested_attn_res = 0u, tested_w8a8 = 0u;
    uint32_t seed = 0xCAFEBABEu;
    const size_t budget_8m = 8096u * 1024u;

    q4_img_gemm_vtcm_layout_t *gl = (q4_img_gemm_vtcm_layout_t *)memalign(64u, sizeof(*gl));
    q4_img_attn_res_vtcm_t    *rl = (q4_img_attn_res_vtcm_t    *)memalign(64u, sizeof(*rl));
    size_t *go   = (size_t *)memalign(64u, 320u * sizeof(size_t));
    size_t *glen = (size_t *)memalign(64u, 320u * sizeof(size_t));
    if (!gl || !rl || !go || !glen) { free(glen); free(go); free(rl); free(gl); return 1; }

    for (uint32_t it = 0u; it < 4096u; it++) {
        uintptr_t base;
        if (it < 512u) {
            /* Deterministic adversarial saddles straddling 4 MiB boundary 0x20400000 */
            base = (uintptr_t)(0x203E0000u + it * 128u);
        } else {
            seed = seed * 1664525u + 1013904223u;
            base = (uintptr_t)(0x20000000u + ((seed >> 7) & 0x3FFF80u));
        }

        /* 5a. FlashAttention + SageAttention layout (<= 512 KiB + 0 crossings + 0 overlaps!) */
        q4_img_attn_vtcm_layout_t al;
        if (q4_img_attn_plan_vtcm(&al, base, budget_8m)) {
            tested_attn++;
            if (al.total_bytes > 512u * 1024u && (base & 0x3FFFFFu) < 0x380000u) attn_over512k++;
            size_t ao[10]   = { al.off_q_crot, al.off_k_crot[0], al.off_k_crot[1],
                                al.off_v_crot[0], al.off_v_crot[1], al.off_s_crot,
                                al.off_p_crot, al.off_o_crot, al.off_bias_id, al.off_bias_i8 };
            size_t alen[10] = { 16384u, 16384u, 16384u, 16384u, 16384u, 16384u, 8192u, 16384u, 2048u, 2048u };
            size_t aal[10]  = { 4096u,  4096u,  4096u,  4096u,  4096u,  2048u,  4096u, 2048u,  2048u, 2048u };
            for (int i = 0; i < 10; i++) crossings += check_hmx_sec(base, ao[i], alen[i], aal[i]);
            overlaps += check_disjoint(ao, alen, 10);
        }

        /* 5b. GEMM layouts (W8A16+SVD_R128 k_tile=2048, BF16/FP8 k_tile=1024, AND WanVAE BF16 k_tile=864!) */
        for (int is_bf = 0; is_bf < 3; is_bf++) {
            uint32_t kt  = (is_bf == 0) ? 2048u : ((is_bf == 1) ? 1024u : 864u);
            uint32_t svd = (is_bf == 0) ? 128u  : 0u;
            size_t raw_b = (is_bf == 0) ? (792u * 1024u) : ((is_bf == 1) ? (960u * 1024u) : (442368u));
            if (q4_img_gemm_plan_vtcm_svd(gl, base, budget_8m, kt, 2u, (is_bf > 0) ? 1 : 0, raw_b, 1, svd)) {
                tested_gemm++;
                int nsec = 0;
                for (uint32_t i = 0u; i < gl->n_m_slots; i++) {
                    crossings += check_hmx_sec(base, gl->off_act[i], gl->act_slot_bytes, 4096u);
                    go[nsec] = gl->off_act[i]; glen[nsec++] = gl->act_slot_bytes;
                }
                for (uint32_t i = 0u; i < 2u; i++) {
                    crossings += check_hmx_sec(base, gl->off_wgt[i], gl->wgt_slot_bytes, 4096u);
                    go[nsec] = gl->off_wgt[i]; glen[nsec++] = gl->wgt_slot_bytes;
                }
                for (uint32_t i = 0u; i < 2u; i++) {
                    crossings += check_hmx_sec(base, gl->off_out[i], gl->out_slot_bytes, 2048u);
                    go[nsec] = gl->off_out[i]; glen[nsec++] = gl->out_slot_bytes;
                }
                for (uint32_t i = 0u; i < 2u; i++) {
                    crossings += check_hmx_sec(base, gl->off_bias[i], gl->bias_slot_bytes, 2048u);
                    go[nsec] = gl->off_bias[i]; glen[nsec++] = gl->bias_slot_bytes;
                }
                if (gl->has_svd) {
                    for (uint32_t i = 0u; i < gl->n_m_slots; i++) {
                        crossings += check_hmx_sec(base, gl->off_svd_z[i], gl->svd_z_bytes, 4096u);
                        go[nsec] = gl->off_svd_z[i]; glen[nsec++] = gl->svd_z_bytes;
                    }
                    for (uint32_t i = 0u; i < 2u; i++) {
                        crossings += check_hmx_sec(base, gl->off_svd_a[i], gl->svd_a_bytes, 4096u);
                        go[nsec] = gl->off_svd_a[i]; glen[nsec++] = gl->svd_a_bytes;
                    }
                    for (uint32_t i = 0u; i < 2u; i++) {
                        crossings += check_hmx_sec(base, gl->off_svd_out[i], gl->svd_out_bytes, 2048u);
                        go[nsec] = gl->off_svd_out[i]; glen[nsec++] = gl->svd_out_bytes;
                    }
                    crossings += check_hmx_sec(base, gl->off_svd_bias, 2048u, 2048u);
                    go[nsec] = gl->off_svd_bias; glen[nsec++] = 2048u;
                }
                if (gl->use_udma) {
                    go[nsec] = gl->off_vbuf[0]; glen[nsec++] = gl->vbuf_slot_bytes;
                    go[nsec] = gl->off_vbuf[1]; glen[nsec++] = gl->vbuf_slot_bytes;
                }
                overlaps += check_disjoint(go, glen, nsec);
            }
        }

        /* 5c. Wave v1.5.1 multi-M x multi-K GEMM layouts (Ming w_qkv, w_2, WanVAE nm=32, W8A16 nm=8) */
        {
            const uint32_t kts[4]  = { 1024u, 1024u, 864u, 1024u };
            const uint32_t nms[4]  = {   20u,    8u,  32u,    8u };
            const uint32_t nkts[4] = {    4u,   10u,   1u,    1u };
            const int      bfs[4]  = {     1,     1,    1,     0 };
            const uint32_t svds[4] = {    0u,    0u,   0u,  128u };
            const size_t   raws[4] = { 960u * 1024u, 640u * 1024u, 432u * 1024u, 528u * 1024u };
            for (int c = 0; c < 4; c++) {
                if (q4_img_gemm_plan_vtcm_k(gl, base, budget_8m, kts[c], nms[c], nkts[c],
                                            bfs[c], raws[c], 1, svds[c])) {
                    tested_gemm_v151++;
                    int nsec = 0;
                    uint32_t n_act = gl->n_m_slots * gl->n_k_tiles;
                    for (uint32_t i = 0u; i < n_act; i++) {
                        crossings += check_hmx_sec(base, gl->off_act[i], gl->act_slot_bytes, 4096u);
                        go[nsec] = gl->off_act[i]; glen[nsec++] = gl->act_slot_bytes;
                    }
                    for (uint32_t i = 0u; i < 2u; i++) {
                        crossings += check_hmx_sec(base, gl->off_wgt[i], gl->wgt_slot_bytes, 4096u);
                        go[nsec] = gl->off_wgt[i]; glen[nsec++] = gl->wgt_slot_bytes;
                    }
                    for (uint32_t i = 0u; i < 2u; i++) {
                        crossings += check_hmx_sec(base, gl->off_out[i], gl->out_slot_bytes, 2048u);
                        go[nsec] = gl->off_out[i]; glen[nsec++] = gl->out_slot_bytes;
                    }
                    for (uint32_t i = 0u; i < 2u; i++) {
                        crossings += check_hmx_sec(base, gl->off_bias[i], gl->bias_slot_bytes, 2048u);
                        go[nsec] = gl->off_bias[i]; glen[nsec++] = gl->bias_slot_bytes;
                    }
                    if (gl->has_svd) {
                        for (uint32_t i = 0u; i < gl->n_m_slots; i++) {
                            crossings += check_hmx_sec(base, gl->off_svd_z[i], gl->svd_z_bytes, 4096u);
                            go[nsec] = gl->off_svd_z[i]; glen[nsec++] = gl->svd_z_bytes;
                        }
                        for (uint32_t i = 0u; i < 2u; i++) {
                            crossings += check_hmx_sec(base, gl->off_svd_a[i], gl->svd_a_bytes, 4096u);
                            go[nsec] = gl->off_svd_a[i]; glen[nsec++] = gl->svd_a_bytes;
                        }
                        for (uint32_t i = 0u; i < 2u; i++) {
                            crossings += check_hmx_sec(base, gl->off_svd_out[i], gl->svd_out_bytes, 2048u);
                            go[nsec] = gl->off_svd_out[i]; glen[nsec++] = gl->svd_out_bytes;
                        }
                        crossings += check_hmx_sec(base, gl->off_svd_bias, 2048u, 2048u);
                        go[nsec] = gl->off_svd_bias; glen[nsec++] = 2048u;
                    }
                    if (gl->use_udma) {
                        go[nsec] = gl->off_vbuf[0]; glen[nsec++] = gl->vbuf_slot_bytes;
                        go[nsec] = gl->off_vbuf[1]; glen[nsec++] = gl->vbuf_slot_bytes;
                    }
                    overlaps += check_disjoint(go, glen, nsec);
                }
            }
        }

        /* 5d. Turbo Wave 8x-batched VTCM-resident Attention layouts (n_kblk=20 & n_kblk=68!) */
        {
            const uint32_t nbs[4] = { 20u, 20u, 68u, 68u };
            const int      sgs[4] = {   1,   0,   1,   0 };
            for (int c = 0; c < 4; c++) {
                if (q4_img_attn_plan_vtcm_resident_g(rl, base, budget_8m, nbs[c],
                                                     Q4_IMG_ATTN_MAX_BATCH_G, sgs[c])) {
                    tested_attn_res++;
                    int nsec = 0;
                    const size_t q_b = rl->use_sage ? 8192u : 16384u;
                    crossings += check_hmx_sec(base, rl->off_q_crot, q_b, 4096u);
                    go[nsec] = rl->off_q_crot; glen[nsec++] = q_b;
                    for (uint32_t s = 0u; s < 2u; s++) {
                        for (uint32_t gi = 0u; gi < rl->batch_g; gi++) {
                            crossings += check_hmx_sec(base, rl->off_s_crot[s][gi], 8192u, 2048u);
                            go[nsec] = rl->off_s_crot[s][gi]; glen[nsec++] = 8192u;
                        }
                    }
                    for (uint32_t s = 0u; s < 2u; s++) {
                        for (uint32_t gi = 0u; gi < rl->batch_g; gi++) {
                            crossings += check_hmx_sec(base, rl->off_p_crot[s][gi], 8192u, 4096u);
                            go[nsec] = rl->off_p_crot[s][gi]; glen[nsec++] = 8192u;
                        }
                    }
                    for (uint32_t s = 0u; s < 2u; s++) {
                        for (uint32_t gi = 0u; gi < rl->batch_g; gi++) {
                            crossings += check_hmx_sec(base, rl->off_o_crot[s][gi], 16384u, 2048u);
                            go[nsec] = rl->off_o_crot[s][gi]; glen[nsec++] = 16384u;
                        }
                    }
                    crossings += check_hmx_sec(base, rl->off_bias_id, 2048u, 2048u);
                    go[nsec] = rl->off_bias_id; glen[nsec++] = 2048u;
                    for (uint32_t b = 0u; b < rl->n_kblk; b++) {
                        crossings += check_hmx_sec(base, rl->off_k_blk[b], rl->k_blk_bytes, 4096u);
                        go[nsec] = rl->off_k_blk[b]; glen[nsec++] = rl->k_blk_bytes;
                        if (rl->use_sage) {
                            crossings += check_hmx_sec(base, rl->off_b_blk[b], 2048u, 2048u);
                            go[nsec] = rl->off_b_blk[b]; glen[nsec++] = 2048u;
                        }
                        crossings += check_hmx_sec(base, rl->off_v_blk[b], 16384u, 4096u);
                        go[nsec] = rl->off_v_blk[b]; glen[nsec++] = 16384u;
                    }
                    overlaps += check_disjoint(go, glen, nsec);
                }
            }
        }

        /* 5e. Wave v1.5.2 W8A8 chained-K GEMM layouts (FP8 K=3840/5120 + Q8_G64 K=512/3072!) */
        {
            const uint32_t kts[4]    = { 3840u, 5120u,  512u, 1024u };
            const uint32_t nms[4]    = {   20u,   10u,   10u,    8u };
            const uint32_t nkts[4]   = {    1u,    2u,    1u,    3u };
            const int      is_g64[4] = {     0,     0,     1,     1 };
            const size_t   raws[4]   = { 245760u, 327680u, 33792u, 67584u };
            for (int c = 0; c < 4; c++) {
                if (q4_img_gemm_plan_vtcm_w8a8(gl, base, budget_8m, kts[c], nms[c], nkts[c],
                                               is_g64[c], raws[c], 1)) {
                    tested_w8a8++;
                    int nsec = 0;
                    uint32_t n_act = gl->n_m_slots * gl->n_k_tiles;
                    for (uint32_t i = 0u; i < n_act; i++) {
                        crossings += check_hmx_sec(base, gl->off_act[i], gl->act_slot_bytes, 4096u);
                        go[nsec] = gl->off_act[i]; glen[nsec++] = gl->act_slot_bytes;
                    }
                    for (uint32_t i = 0u; i < 2u; i++) {
                        crossings += check_hmx_sec(base, gl->off_wgt[i], gl->wgt_slot_bytes, 4096u);
                        go[nsec] = gl->off_wgt[i]; glen[nsec++] = gl->wgt_slot_bytes;
                    }
                    for (uint32_t i = 0u; i < 2u; i++) {
                        crossings += check_hmx_sec(base, gl->off_out[i], gl->out_slot_bytes, 2048u);
                        go[nsec] = gl->off_out[i]; glen[nsec++] = gl->out_slot_bytes;
                    }
                    for (uint32_t i = 0u; i < 2u; i++) {
                        crossings += check_hmx_sec(base, gl->off_bias[i], gl->bias_slot_bytes, 2048u);
                        go[nsec] = gl->off_bias[i]; glen[nsec++] = gl->bias_slot_bytes;
                    }
                    if (gl->use_udma) {
                        go[nsec] = gl->off_vbuf[0]; glen[nsec++] = gl->vbuf_slot_bytes;
                        go[nsec] = gl->off_vbuf[1]; glen[nsec++] = gl->vbuf_slot_bytes;
                    }
                    overlaps += check_disjoint(go, glen, nsec);
                }
            }
        }
    }

    free(glen); free(go); free(rl); free(gl);
    int ok = (tested_attn == 4096u && tested_gemm == 12288u &&
              tested_gemm_v151 == 16384u && tested_attn_res == 16384u &&
              tested_w8a8 == 16384u &&
              crossings == 0 && overlaps == 0 && attn_over512k == 0);
    printf("[TLB#894] bases=4096 attn=%lu res=%lu gemm=%lu v151=%lu w8a8=%lu crossings=%d overlaps=%d over512k=%d %s\n",
           (unsigned long)tested_attn, (unsigned long)tested_attn_res,
           (unsigned long)tested_gemm, (unsigned long)tested_gemm_v151,
           (unsigned long)tested_w8a8,
           crossings, overlaps, attn_over512k, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/* =========================================================================
 * Test 6: Fused Ming-Image-0.2-Design S3-DiT Block (q4_img_s3_block_run)
 *         (Sandwich RMSNorm + 4-chunk tanh AdaLN / context_refiner + FP8_E4M3
 *          + 1/16 o_proj + 3D mRoPE + SageAttention v1 + kv_mask + chunking)
 * ========================================================================= */

static int run_one_s3_block_case(q4_img_session_t *sess, const char *label,
                                 uint32_t n_tot, uint32_t n_valid_kv,
                                 uint32_t H, uint32_t M_mlp,
                                 int has_adaln, int use_sage, int use_bf16,
                                 int mod_preact, int tight_scratch) {
    const uint32_t n_heads = H / 128u;
    float *x_ref   = (float *)memalign(128u, (size_t)n_tot * H * sizeof(float));
    float *x_hmx   = (float *)memalign(128u, (size_t)n_tot * H * sizeof(float));
    float *mod     = has_adaln ? (float *)memalign(128u, (size_t)4u * H * sizeof(float)) : NULL;
    float *ctab    = (float *)memalign(128u, (size_t)n_tot * 64u * sizeof(float));
    float *stab    = (float *)memalign(128u, (size_t)n_tot * 64u * sizeof(float));
    float *an1     = (float *)memalign(128u, (size_t)H * sizeof(float));
    float *an2     = (float *)memalign(128u, (size_t)H * sizeof(float));
    float *fn1     = (float *)memalign(128u, (size_t)H * sizeof(float));
    float *fn2     = (float *)memalign(128u, (size_t)H * sizeof(float));
    float *qn      = (float *)memalign(128u, 128u * sizeof(float));
    float *kn      = (float *)memalign(128u, 128u * sizeof(float));
    uint8_t *kmask = (n_valid_kv < n_tot) ? (uint8_t *)memalign(128u, n_tot) : NULL;

    for (size_t i = 0u; i < (size_t)n_tot * H; i++) x_ref[i] = x_hmx[i] = rng_f32(-1.5f, 1.5f);
    if (mod) {
        for (uint32_t i = 0u; i < 4u * H; i++) {
            float v = rng_f32(-0.8f, 0.8f);
            if (mod_preact) {
                uint32_t chunk = i / H;
                mod[i] = ((chunk & 1u) == 0u) ? (1.0f + v) : tanhf(v);
            } else {
                mod[i] = v;
            }
        }
    }
    for (size_t i = 0u; i < (size_t)n_tot * 64u; i++) {
        float t = rng_f32(-2.5f, 2.5f), t2 = t * t, iv = 1.0f / (1.0f + t2);
        ctab[i] = (1.0f - t2) * iv;
        stab[i] = (2.0f * t)  * iv;
    }
    for (uint32_t i = 0u; i < H; i++) {
        an1[i] = rng_f32(0.7f, 1.3f);
        an2[i] = rng_f32(0.7f, 1.3f);
        fn1[i] = rng_f32(0.7f, 1.3f);
        fn2[i] = rng_f32(0.7f, 1.3f);
    }
    for (uint32_t i = 0u; i < 128u; i++) {
        qn[i] = rng_f32(0.7f, 1.3f);
        kn[i] = rng_f32(0.7f, 1.3f);
    }
    if (kmask) {
        for (uint32_t i = 0u; i < n_tot; i++) kmask[i] = (i < n_valid_kv) ? 1u : 0u;
    }

    /* Pack 5 weights: w_qkv [3H,H], w_o [H,H], w1 [M_mlp,H], w3 [M_mlp,H], w2 [H,M_mlp] */
    const uint32_t w_n[5] = { 3u * H, H, M_mlp, M_mlp, H };
    const uint32_t w_k[5] = { H,      H, H,     H,     M_mlp };
    uint8_t *w_buf[5]     = { NULL, NULL, NULL, NULL, NULL };
    float   *w_bias_o     = (float *)memalign(128u, (size_t)H * sizeof(float));
    for (uint32_t i = 0u; i < H; i++) w_bias_o[i] = rng_f32(-0.1f, 0.1f);

    for (int wi = 0; wi < 5; wi++) {
        size_t nel = (size_t)w_n[wi] * w_k[wi];
        float *wf = (float *)memalign(128u, nel * sizeof(float));
        float inv_s = 1.0f / sqrtf((float)w_k[wi]);
        for (size_t i = 0u; i < nel; i++) wf[i] = rng_f32(-inv_s, inv_s);
        if (use_bf16) {
            w_buf[wi] = (uint8_t *)memalign(128u, nel * 2u);
            uint16_t *wb = (uint16_t *)w_buf[wi];
            for (size_t i = 0u; i < nel; i++) wb[i] = q4_f32_to_bf16_bits(wf[i]);
        } else {
            w_buf[wi] = pack_fp8_e4m3_weights(wf, w_n[wi], w_k[wi], 0u);
        }
        free(wf);
    }

    /* Scratch sizing: full 1-pass OR tight chunked arena (exercises qkv_chunk & ffn_chunk!) */
    size_t scr_bytes = tight_scratch
        ? ((size_t)(4u * H + 4u * n_tot * H + 16u * 3u * H + 2048u) * sizeof(float))
        : ((size_t)(4u * H + 7u * n_tot * H + (size_t)n_tot * (H + 2u * M_mlp) + 2048u) * sizeof(float));
    uint8_t *scratch = (uint8_t *)memalign(128u, scr_bytes);

    q4_img_s3_block_params_t sp;
    memset(&sp, 0, sizeof(sp));
    sp.mod_va        = (uint64_t)(uintptr_t)mod;
    sp.cos_va        = (uint64_t)(uintptr_t)ctab;
    sp.sin_va        = (uint64_t)(uintptr_t)stab;
    sp.scratch_va    = (uint64_t)(uintptr_t)scratch;
    sp.scratch_bytes = (uint64_t)scr_bytes;
    sp.attn_norm1_va = (uint64_t)(uintptr_t)an1;
    sp.attn_norm2_va = (uint64_t)(uintptr_t)an2;
    sp.ffn_norm1_va  = (uint64_t)(uintptr_t)fn1;
    sp.ffn_norm2_va  = (uint64_t)(uintptr_t)fn2;
    sp.q_norm_va     = (uint64_t)(uintptr_t)qn;
    sp.k_norm_va     = (uint64_t)(uintptr_t)kn;
    sp.kv_mask_va    = (uint64_t)(uintptr_t)kmask;

    q4_img_weight_ref_t *wrefs[5] = { &sp.w_qkv, &sp.w_o, &sp.w_w1, &sp.w_w3, &sp.w_w2 };
    for (int wi = 0; wi < 5; wi++) {
        wrefs[wi]->base_va64   = (uint64_t)(uintptr_t)w_buf[wi];
        wrefs[wi]->bias_va64   = (wi == 1) ? (uint64_t)(uintptr_t)w_bias_o : 0ULL;
        wrefs[wi]->n_rows      = w_n[wi];
        wrefs[wi]->k_cols      = w_k[wi];
        wrefs[wi]->qtype       = use_bf16 ? Q4_QT_BF16 : Q4_IMG_QT_FP8_E4M3;
        wrefs[wi]->layout_mode = Q4_LAYOUT_ROW_MAJOR;
        wrefs[wi]->flags       = (wi == 1) ? Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16 : 0u;
    }
    sp.n_tot       = n_tot;
    sp.hidden_size = H;
    sp.mlp_dim     = M_mlp;
    sp.n_heads     = n_heads;
    sp.head_dim    = 128u;
    sp.has_adaln   = (uint32_t)has_adaln;
    sp.attn_mode   = Q4_IMG_ATTN_FULL;
    sp.norm_eps    = 1.0e-5f;

    const uint32_t base_f = mod_preact ? Q4_IMG_S3_FLAG_MOD_PREACT : 0u;
    sp.x_va  = (uint64_t)(uintptr_t)x_ref;
    sp.flags = base_f | Q4_IMG_OP_FLAG_REF_C;
    int rc_ref = q4_img_s3_block_run(sess, &sp);

    sp.x_va  = (uint64_t)(uintptr_t)x_hmx;
    sp.flags = base_f | (use_sage ? IMG_ATTN_FLAG_SAGE_INT8_QK : 0u);
    g_sim_emu_cyc = 0ULL;
    unsigned long long c0 = hexagon_sim_read_pcycles();
    int rc_hmx = q4_img_s3_block_run(sess, &sp);
    unsigned long long cyc_hmx = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

    double cosv = 0.0; float merr = 0.0f; int nans = 0;
    compute_metrics(x_hmx, x_ref, (size_t)n_tot * H, &cosv, &merr, &nans);
    int ok = (rc_ref == Q4_OK && rc_hmx == Q4_OK && nans == 0 && cosv >= 0.997);
    printf("[S3BK] %-26s T=%-3lu/%-3lu H=%-4lu adaln=%d sage=%d cos=%.7f max_err=%.2e HMX=%llu cyc %s\n",
           label, (unsigned long)n_valid_kv, (unsigned long)n_tot, (unsigned long)H,
           has_adaln, use_sage, cosv, merr, cyc_hmx, ok ? "PASS" : "FAIL");

    for (int wi = 0; wi < 5; wi++) free(w_buf[wi]);
    free(w_bias_o); free(scratch); free(kmask);
    free(qn); free(kn); free(an1); free(an2); free(fn1); free(fn2);
    free(ctab); free(stab); free(mod); free(x_ref); free(x_hmx);
    return ok ? 0 : 1;
}

static int test_s3_block(q4_img_session_t *sess) {
    int fails = 0;
    fails += run_one_s3_block_case(sess, "MING_S3_MAIN_ADALN_SAGE", 48u, 42u, 256u, 512u, 1, 1, 0, 0, 0);
    fails += run_one_s3_block_case(sess, "MING_S3_CTX_REF_CHUNKED", 37u, 37u, 256u, 512u, 0, 0, 0, 0, 1);
    fails += run_one_s3_block_case(sess, "MING_S3_PREACT_BF16",     32u, 32u, 256u, 512u, 1, 0, 1, 1, 0);
    return fails;
}

/* =========================================================================
 * Test 7: Wave v1.5.2 Monster-Gain Kernels (vlut32 FP8->S8, chained-K W8A8,
 *         Q8_G64 FWHT-64 W8A8, fused in-place SwiGLU, HVX Sandwich/QK-Norm,
 *         all-masked KV block skip, & q4_img_moe_chunk_run!)
 * ========================================================================= */

static int test_v152_kernels(q4_img_session_t *sess) {
    int fails = 0;

    /* 7a. Exhaustive 256-code bit-exact test of q4_img_hvx_fp8_e4m3_to_s8_v81 */
    {
        uint8_t src[256] __attribute__((aligned(128)));
        int8_t  dst[256] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 256u; i++) src[i] = (uint8_t)i;
        const uint8_t *lut = NULL;
        q4_img_fp8_s8_lut_ptr(&lut);
        q4_img_hvx_fp8_e4m3_to_s8_v81(src, dst, 256u, lut);
        int mism = 0;
        for (uint32_t i = 0u; i < 256u; i++) {
            int8_t mag = (int8_t)lut[2u * (i & 0x7Fu)];
            int8_t exp_v = (i & 0x80u) ? (int8_t)(-mag) : mag;
            if (dst[i] != exp_v) mism++;
        }
        int ok = (mism == 0);
        printf("[V152] %-26s codes=256 mism=%d %s\n", "FP8_E4M3_TO_S8_VLUT32", mism, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* 7b. Fused Sandwich Post-RMSNorm + residual add (d = 256 & d = 3840) */
    {
        const uint32_t dims[2] = { 256u, 3840u };
        float max_e = 0.0f;
        int nans = 0;
        for (int di = 0; di < 2; di++) {
            uint32_t d = dims[di];
            float *x_asm = (float *)memalign(128u, d * sizeof(float));
            float *x_ref = (float *)memalign(128u, d * sizeof(float));
            float *y_in  = (float *)memalign(128u, d * sizeof(float));
            float *w_eff = (float *)memalign(128u, d * sizeof(float));
            double ss = 0.0;
            for (uint32_t i = 0u; i < d; i++) {
                x_asm[i] = x_ref[i] = rng_f32(-2.0f, 2.0f);
                y_in[i]  = rng_f32(-3.0f, 3.0f);
                w_eff[i] = rng_f32(-1.5f, 1.5f);
                ss += (double)y_in[i] * (double)y_in[i];
            }
            const float eps = 1.0e-5f;
            float inv = 1.0f / sqrtf((float)(ss / (double)d) + eps);
            for (uint32_t i = 0u; i < d; i++) x_ref[i] += y_in[i] * inv * w_eff[i];
            q4_img_hvx_rmsnorm_res_add_f32_v81(x_asm, y_in, w_eff, d, 1.0f / (float)d, eps);
            double cosv = 0.0; float merr = 0.0f; int n0 = 0;
            compute_metrics(x_asm, x_ref, d, &cosv, &merr, &n0);
            if (merr > max_e) max_e = merr;
            nans += n0;
            free(x_asm); free(x_ref); free(y_in); free(w_eff);
        }
        int ok = (nans == 0 && max_e <= 1.0e-5f);
        printf("[V152] %-26s dims=256,3840 max_err=%.2e %s\n", "HVX_RMSNORM_RES_ADD", max_e, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* 7c. Batched head_dim=128 QK-RMSNorm (plus_one=0 & plus_one=1, 30 heads) */
    {
        const uint32_t nh = 30u;
        float max_e = 0.0f;
        int nans = 0;
        for (uint32_t p1 = 0u; p1 < 2u; p1++) {
            float *x_asm = (float *)memalign(128u, (size_t)nh * 128u * sizeof(float));
            float *x_ref = (float *)memalign(128u, (size_t)nh * 128u * sizeof(float));
            float *w     = (float *)memalign(128u, 128u * sizeof(float));
            for (uint32_t i = 0u; i < 128u; i++) w[i] = rng_f32(0.5f, 1.5f);
            const float eps = 1.0e-5f;
            for (uint32_t h = 0u; h < nh; h++) {
                double ss = 0.0;
                for (uint32_t i = 0u; i < 128u; i++) {
                    float v = rng_f32(-2.5f, 2.5f);
                    x_asm[h * 128u + i] = x_ref[h * 128u + i] = v;
                    ss += (double)v * (double)v;
                }
                float inv = 1.0f / sqrtf((float)(ss / 128.0) + eps);
                for (uint32_t i = 0u; i < 128u; i++) {
                    float gw = p1 ? (1.0f + w[i]) : w[i];
                    x_ref[h * 128u + i] *= inv * gw;
                }
            }
            q4_img_hvx_qk_rmsnorm_hd128_f32_v81(x_asm, w, nh, eps, p1);
            double cosv = 0.0; float merr = 0.0f; int n0 = 0;
            compute_metrics(x_asm, x_ref, (size_t)nh * 128u, &cosv, &merr, &n0);
            if (merr > max_e) max_e = merr;
            nans += n0;
            free(x_asm); free(x_ref); free(w);
        }
        int ok = (nans == 0 && max_e <= 1.0e-5f);
        printf("[V152] %-26s nh=30 p1=0/1 max_err=%.2e %s\n", "HVX_QK_RMSNORM_HD128", max_e, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* 7d. FP8 W8A8 chained-K > 1024 (K=1536 = 1024 loop + 512 tail in ONE HMX pass!) */
    fails += run_one_fp8_case(sess, "FP8_W8A8_CHAINED_K1536", 128u, 128u, 1536u, 0u, 0u, 1.5f, 1);

    /* 7e. Native Q8_G64 W8A8 with L1D-fused FWHT-64 ConvRot! */
    fails += run_one_gemm_case(sess, "Q8_G64_W8A8_FWHT64", Q4_QT_HVX_Q8_G64, Q4_LAYOUT_HVX_TILE32,
                               128u, 128u, 512u, Q4_IMG_TFLAG_FWHT64, Q4_FWHT_SEED_CANONICAL, 1);

    /* 7f. Fused in-place SwiGLU epilogue (q4_img_gemm_run_swiglu_inplace, 0 h3 buffer!) */
    {
        const uint32_t M = 128u, N = 128u, K = 512u;
        const uint32_t canary_u = 0xCAFE1520u;
        float *X    = (float *)memalign(128u, (size_t)M * K * sizeof(float));
        float *W1_f = (float *)memalign(128u, (size_t)N * K * sizeof(float));
        float *W3_f = (float *)memalign(128u, (size_t)N * K * sizeof(float));
        float *G_rf = (float *)memalign(128u, (size_t)M * N * sizeof(float));
        float *U_rf = (float *)memalign(128u, (size_t)M * N * sizeof(float));
        float *Y_in = (float *)memalign(128u, (size_t)(M + 1u) * N * sizeof(float));
        const float inv_s = 1.0f / sqrtf((float)K);
        for (size_t i = 0u; i < (size_t)M * K; i++) X[i]    = rng_f32(-1.5f, 1.5f);
        for (size_t i = 0u; i < (size_t)N * K; i++) W1_f[i] = rng_f32(-inv_s, inv_s);
        for (size_t i = 0u; i < (size_t)N * K; i++) W3_f[i] = rng_f32(-inv_s, inv_s);
        for (uint32_t i = 0u; i < N; i++) memcpy(&Y_in[(size_t)M * N + i], &canary_u, 4u);

        uint8_t *W1_p = pack_fp8_e4m3_weights(W1_f, N, K, 0u);
        uint8_t *W3_p = pack_fp8_e4m3_weights(W3_f, N, K, 0u);

        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w.n_rows = N; gp.w.k_cols = K;
        gp.w.qtype = Q4_IMG_QT_FP8_E4M3; gp.w.layout_mode = Q4_LAYOUT_ROW_MAJOR;
        gp.x_va = (uint64_t)(uintptr_t)X; gp.m_tokens = M; gp.y_stride = N;

        gp.w.base_va64 = (uint64_t)(uintptr_t)W1_p;
        gp.y_va = (uint64_t)(uintptr_t)G_rf; gp.flags = Q4_IMG_OP_FLAG_REF_C;
        int rc0 = q4_img_gemm_run(sess, &gp);
        gp.w.base_va64 = (uint64_t)(uintptr_t)W3_p;
        gp.y_va = (uint64_t)(uintptr_t)U_rf; gp.flags = Q4_IMG_OP_FLAG_REF_C;
        int rc1 = q4_img_gemm_run(sess, &gp);
        for (size_t i = 0u; i < (size_t)M * N; i++) {
            float g = G_rf[i];
            G_rf[i] = (g / (1.0f + expf(-g))) * U_rf[i];
        }

        gp.w.base_va64 = (uint64_t)(uintptr_t)W1_p;
        gp.y_va = (uint64_t)(uintptr_t)Y_in; gp.flags = 0u;
        int rc2 = q4_img_gemm_run(sess, &gp);
        gp.w.base_va64 = (uint64_t)(uintptr_t)W3_p;
        gp.y_va = (uint64_t)(uintptr_t)Y_in; gp.flags = 0u;
        g_sim_emu_cyc = 0ULL;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int rc3 = q4_img_gemm_run_swiglu_inplace(sess, &gp);
        unsigned long long cyc_sw = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

        double cosv = 0.0; float merr = 0.0f; int nans = 0, oob = 0;
        compute_metrics(Y_in, G_rf, (size_t)M * N, &cosv, &merr, &nans);
        for (uint32_t i = 0u; i < N; i++) {
            uint32_t v = 0u;
            memcpy(&v, &Y_in[(size_t)M * N + i], 4u);
            if (v != canary_u) oob++;
        }
        int ok = (rc0 == Q4_OK && rc1 == Q4_OK && rc2 == Q4_OK && rc3 == Q4_OK &&
                  nans == 0 && oob == 0 && cosv >= 0.9995);
        printf("[V152] %-26s M=%-3lu N=%-4lu K=%-5lu cos=%.7f oob=%d HMX=%llu cyc %s\n",
               "FP8_SWIGLU_INPLACE_M128", (unsigned long)M, (unsigned long)N, (unsigned long)K,
               cosv, oob, cyc_sw, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(W1_p); free(W3_p); free(Y_in); free(U_rf); free(G_rf); free(W3_f); free(W1_f); free(X);
    }

    /* 7g. All-masked KV block skip in 4x-batched VTCM-resident FlashAttention + SageAttention */
    for (int use_sage = 0; use_sage < 2; use_sage++) {
        const uint32_t n_q = 128u, n_kv = 256u, nh = 2u;
        float *Q     = (float *)memalign(128u, (size_t)n_q  * nh * 128u * sizeof(float));
        float *K     = (float *)memalign(128u, (size_t)n_kv * nh * 128u * sizeof(float));
        float *V     = (float *)memalign(128u, (size_t)n_kv * nh * 128u * sizeof(float));
        float *O_ref = (float *)memalign(128u, (size_t)n_q  * nh * 128u * sizeof(float));
        float *O_hmx = (float *)memalign(128u, (size_t)n_q  * nh * 128u * sizeof(float));
        uint8_t *km  = (uint8_t *)memalign(128u, n_kv);
        for (size_t i = 0u; i < (size_t)n_q  * nh * 128u; i++) Q[i] = rng_f32(-1.2f, 1.2f);
        for (size_t i = 0u; i < (size_t)n_kv * nh * 128u; i++) K[i] = rng_f32(-1.2f, 1.2f);
        for (size_t i = 0u; i < (size_t)n_kv * nh * 128u; i++) V[i] = rng_f32(-1.0f, 1.0f);
        /* Block 0..1 valid, Block 2 (128..191) ALL MASKED -> skipped!, Block 3 partial (192..239 valid) */
        for (uint32_t i = 0u; i < n_kv; i++) km[i] = (i < 128u || (i >= 192u && i < 240u)) ? 1u : 0u;

        q4_img_attn_params_t ap;
        memset(&ap, 0, sizeof(ap));
        ap.q_va = (uint64_t)(uintptr_t)Q; ap.k_va = (uint64_t)(uintptr_t)K; ap.v_va = (uint64_t)(uintptr_t)V;
        ap.n_q = n_q; ap.n_kv = n_kv; ap.n_heads = nh; ap.n_kv_heads = nh; ap.head_dim = 128u;
        ap.mode = Q4_IMG_ATTN_FULL; ap.attn_scale = 1.0f / sqrtf(128.0f);

        ap.o_va = (uint64_t)(uintptr_t)O_ref; ap.flags = Q4_IMG_OP_FLAG_REF_C;
        int rc_ref = q4_img_attn_run_masked(sess, &ap, km);

        ap.o_va = (uint64_t)(uintptr_t)O_hmx; ap.flags = use_sage ? IMG_ATTN_FLAG_SAGE_INT8_QK : 0u;
        g_sim_emu_cyc = 0ULL;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int rc_hmx = q4_img_attn_run_masked(sess, &ap, km);
        unsigned long long cyc = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

        double cosv = 0.0; float merr = 0.0f; int nans = 0;
        compute_metrics(O_hmx, O_ref, (size_t)n_q * nh * 128u, &cosv, &merr, &nans);
        int ok = (rc_ref == Q4_OK && rc_hmx == Q4_OK && nans == 0 &&
                  cosv >= (use_sage ? 0.9995 : 0.99999) && merr <= (use_sage ? 3.0e-3f : 1.0e-3f));
        printf("[V152] %-26s Q=128 KV=256 skip=blk2 max_err=%.2e cos=%.7f HMX=%llu cyc %s\n",
               use_sage ? "ATTN_MASK_SKIP_BLK_SAGE" : "ATTN_MASK_SKIP_BLK_FP16",
               merr, cosv, cyc, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(km); free(O_hmx); free(O_ref); free(V); free(K); free(Q);
    }

    /* 7h & 7i. Fused Contiguous MoE Super-Chunk (q4_img_moe_chunk_run:
     *          BOTH W4_G64 [2-buf] AND Q8_G64+FWHT64 [fused in-place SwiGLU + W8A8]!) */
    for (int mode = 0; mode < 2; mode++) {
        const uint32_t n_tok = 48u, H = 256u, I = 256u, n_exp = 4u;
        const uint16_t qt    = (mode == 0) ? Q4_QT_HVX_W4_G64 : Q4_QT_HVX_Q8_G64;
        const uint8_t  tf    = (mode == 0) ? 0u : (uint8_t)Q4_IMG_TFLAG_FWHT64;
        const uint32_t fseed = (mode == 0) ? 0u : Q4_FWHT_SEED_CANONICAL;
        const size_t   bpm   = (mode == 0) ? 17u : 33u;
        const size_t   gu_tb = (size_t)((I + 31u) >> 5) * bpm * H;
        const size_t   dn_tb = (size_t)((H + 31u) >> 5) * bpm * I;
        const size_t   exp_stride = ((gu_tb * 2u + dn_tb) + 127u) & ~(size_t)127u;
        uint8_t *slab = (uint8_t *)memalign(128u, (size_t)n_exp * exp_stride);
        float *X     = (float *)memalign(128u, (size_t)n_tok * H * sizeof(float));
        float *Y_ref = (float *)memalign(128u, (size_t)n_tok * H * sizeof(float));
        float *Y_hmx = (float *)memalign(128u, (size_t)n_tok * H * sizeof(float));
        float *Wf_gu = (float *)memalign(128u, (size_t)I * H * sizeof(float));
        float *Wf_dn = (float *)memalign(128u, (size_t)H * I * sizeof(float));
        q4_img_moe_exp_desc_t *em = (q4_img_moe_exp_desc_t *)memalign(128u, n_exp * sizeof(*em));
        uint32_t *tidx = (uint32_t *)memalign(128u, 128u * sizeof(uint32_t));
        float    *tw   = (float    *)memalign(128u, 128u * sizeof(float));
        size_t scr_b   = 512u * 1024u;
        uint8_t *scr   = (uint8_t *)memalign(128u, scr_b);

        for (size_t i = 0u; i < (size_t)n_tok * H; i++) X[i] = rng_f32(-1.2f, 1.2f);
        const uint32_t counts[4] = { 24u, 0u, 37u, 19u }; /* incl. empty expert & non-32 tails! */
        uint32_t total_pairs = 0u;
        for (uint32_t e = 0u; e < n_exp; e++) {
            uint8_t *eb = slab + (size_t)e * exp_stride;
            for (size_t i = 0u; i < (size_t)I * H; i++) Wf_gu[i] = rng_f32(-0.25f, 0.25f);
            pack_tile32_weights(qt, 7, Wf_gu, I, H, eb);
            for (size_t i = 0u; i < (size_t)I * H; i++) Wf_gu[i] = rng_f32(-0.25f, 0.25f);
            pack_tile32_weights(qt, 7, Wf_gu, I, H, eb + gu_tb);
            for (size_t i = 0u; i < (size_t)H * I; i++) Wf_dn[i] = rng_f32(-0.25f, 0.25f);
            pack_tile32_weights(qt, 7, Wf_dn, H, I, eb + 2u * gu_tb);
            memset(&em[e], 0, sizeof(em[e]));
            em[e].gate_rel_off = (uint32_t)((size_t)e * exp_stride);
            em[e].up_rel_off   = (uint32_t)((size_t)e * exp_stride + gu_tb);
            em[e].down_rel_off = (uint32_t)((size_t)e * exp_stride + 2u * gu_tb);
            em[e].pair_offset  = total_pairs;
            em[e].pair_count   = counts[e];
            em[e].gate_bias = em[e].up_bias = em[e].down_bias = 7;
            em[e].tflags    = tf;
            em[e].fwht_seed = fseed;
            for (uint32_t k = 0u; k < counts[e]; k++) {
                tidx[total_pairs + k] = (k * 7u + e * 5u) % n_tok;
                tw[total_pairs + k]   = rng_f32(0.1f, 0.6f);
            }
            total_pairs += counts[e];
        }

        q4_img_moe_chunk_params_t mp;
        memset(&mp, 0, sizeof(mp));
        mp.x_va          = (uint64_t)(uintptr_t)X;
        mp.slab_va64     = (uint64_t)(uintptr_t)slab;
        mp.exp_meta_va   = (uint64_t)(uintptr_t)em;
        mp.tok_idx_va    = (uint64_t)(uintptr_t)tidx;
        mp.tok_w_va      = (uint64_t)(uintptr_t)tw;
        mp.scratch_va    = (uint64_t)(uintptr_t)scr;
        mp.scratch_bytes = (uint64_t)scr_b;
        mp.n_tok         = n_tok;
        mp.hidden_size   = H;
        mp.inter_dim     = I;
        mp.n_experts     = n_exp;
        mp.total_pairs   = total_pairs;
        mp.qtype         = qt;
        mp.layout_mode   = Q4_LAYOUT_HVX_TILE32;

        /* Test 1st call (ACCUM_Y=0) + 2nd call (ACCUM_Y=1) */
        mp.y_va = (uint64_t)(uintptr_t)Y_ref; mp.flags = Q4_IMG_OP_FLAG_REF_C;
        int rc0 = q4_img_moe_chunk_run(sess, &mp);
        mp.flags = Q4_IMG_OP_FLAG_REF_C | Q4_IMG_OP_FLAG_ACCUM_Y;
        int rc1 = q4_img_moe_chunk_run(sess, &mp);

        mp.y_va = (uint64_t)(uintptr_t)Y_hmx; mp.flags = 0u;
        g_sim_emu_cyc = 0ULL;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int rc2 = q4_img_moe_chunk_run(sess, &mp);
        mp.flags = Q4_IMG_OP_FLAG_ACCUM_Y;
        int rc3 = q4_img_moe_chunk_run(sess, &mp);
        unsigned long long cyc_moe = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

        double cosv = 0.0; float merr = 0.0f; int nans = 0;
        compute_metrics(Y_hmx, Y_ref, (size_t)n_tok * H, &cosv, &merr, &nans);
        int ok = (rc0 == Q4_OK && rc1 == Q4_OK && rc2 == Q4_OK && rc3 == Q4_OK &&
                  nans == 0 && cosv >= 0.9995);
        printf("[V152] %-26s exp=4 pairs=%lu cos=%.7f max_err=%.2e HMX=%llu cyc %s\n",
               (mode == 0) ? "MOE_CHUNK_W4G64_4EXP" : "MOE_CHUNK_Q8_FWHT_4EXP",
               (unsigned long)total_pairs, cosv, merr, cyc_moe,
               ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(scr); free(tw); free(tidx); free(em); free(Wf_dn); free(Wf_gu);
        free(Y_hmx); free(Y_ref); free(X); free(slab);
    }

    /* 7j & 7k. #1199/#1200 Chained-K Q8_ROW + FWHT-64 (54.8 TOPS, 0 vlut32!)
     *          + OPROJ_PRESCALE_1_16 scale-invariance at x_amp=40000! */
    for (int sub = 0; sub < 2; sub++) {
        const uint32_t M      = (sub == 0) ? 128u : 64u;
        const uint32_t N      = 128u;
        const uint32_t K      = (sub == 0) ? 1536u : 512u;
        const uint32_t tflags = (sub == 0) ? Q4_IMG_TFLAG_FWHT64
                                           : (Q4_IMG_TFLAG_FWHT64 | Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16);
        const float    x_amp  = (sub == 0) ? 1.5f : 40000.0f;
        const uint32_t canary_u = 0x1200CAFEu;

        float *X     = (float *)memalign(128u, (size_t)M * K * sizeof(float));
        float *W_f32 = (float *)memalign(128u, (size_t)N * K * sizeof(float));
        float *bias  = (float *)memalign(128u, (size_t)N * sizeof(float));
        float *Y_ref = (float *)memalign(128u, (size_t)M * N * sizeof(float));
        float *Y_hmx = (float *)memalign(128u, (size_t)(M + 1u) * N * sizeof(float));
        for (uint32_t i = 0u; i < N; i++) memcpy(&Y_hmx[(size_t)M * N + i], &canary_u, 4u);

        const float inv_s = 1.0f / sqrtf((float)K);
        for (size_t i = 0u; i < (size_t)M * K; i++) X[i]     = rng_f32(-x_amp, x_amp);
        for (size_t i = 0u; i < (size_t)N * K; i++) W_f32[i] = rng_f32(-inv_s, inv_s);
        for (uint32_t i = 0u; i < N; i++)           bias[i]  = rng_f32(-0.25f, 0.25f);

        const size_t sc_off = ((size_t)N * K + 127u) & ~(size_t)127u;
        uint8_t *W_pack = (uint8_t *)memalign(128u, sc_off + (size_t)N * sizeof(float));
        memset(W_pack, 0, sc_off + (size_t)N * sizeof(float));
        float *sc_out = (float *)(W_pack + sc_off);
        for (uint32_t n = 0u; n < N; n++) {
            float am = 0.0f;
            const float *wr = W_f32 + (size_t)n * K;
            for (uint32_t k = 0u; k < K; k++) { float a = fabsf(wr[k]); if (a > am) am = a; }
            float s = (am > 1e-12f) ? (am / 127.0f) : 1.0f;
            float inv = 1.0f / s;
            sc_out[n] = s;
            int8_t *qd = (int8_t *)(W_pack + (size_t)n * K);
            for (uint32_t k = 0u; k < K; k++) {
                int q = fast_round_i32(wr[k] * inv);
                if (q < -127) q = -127;
                if (q >  127) q =  127;
                qd[k] = (int8_t)q;
            }
        }

        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w.base_va64   = (uint64_t)(uintptr_t)W_pack;
        gp.w.bias_va64   = (uint64_t)(uintptr_t)bias;
        gp.w.n_rows      = N;
        gp.w.k_cols      = K;
        gp.w.qtype       = Q4_QT_HVX_Q8_G64;
        gp.w.layout_mode = Q4_LAYOUT_ROW_MAJOR;
        gp.w.flags       = tflags;
        gp.w.fwht_seed   = Q4_FWHT_SEED_CANONICAL;
        gp.x_va          = (uint64_t)(uintptr_t)X;
        gp.m_tokens      = M;
        gp.y_stride      = N;

        gp.y_va  = (uint64_t)(uintptr_t)Y_ref;
        gp.flags = Q4_IMG_OP_FLAG_REF_C;
        int rc_ref = q4_img_gemm_run(sess, &gp);

        gp.y_va  = (uint64_t)(uintptr_t)Y_hmx;
        gp.flags = 0u;
        g_sim_emu_cyc = 0ULL;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int rc_hmx = q4_img_gemm_run(sess, &gp);
        unsigned long long cyc_hmx = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

        double cosv = 0.0; float merr = 0.0f; int nans = 0, oob = 0;
        compute_metrics(Y_hmx, Y_ref, (size_t)M * N, &cosv, &merr, &nans);
        for (uint32_t i = 0u; i < N; i++) {
            uint32_t v = 0u;
            memcpy(&v, &Y_hmx[(size_t)M * N + i], 4u);
            if (v != canary_u) oob++;
        }
        int ok = (rc_ref == Q4_OK && rc_hmx == Q4_OK && nans == 0 && oob == 0 && cosv >= 0.9997);
        printf("[V152] %-26s M=%-3lu N=%-4lu K=%-5lu cos=%.7f oob=%d HMX=%llu cyc %s\n",
               (sub == 0) ? "Q8_ROW_W8A8_FWHT64_K1536" : "Q8_ROW_OPROJ_FWHT_40K",
               (unsigned long)M, (unsigned long)N, (unsigned long)K,
               cosv, oob, cyc_hmx, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(W_pack); free(Y_hmx); free(Y_ref); free(bias); free(W_f32); free(X);
    }

    /* 7l. #1199/#1200 Fix #3: q4_img_gemm_run_rowslice (FLUX.2 single_block w_linear1:
     *     split3(Q,K,V) + gate + swiglu_inplace directly into cat_in[:, H..] w/ Q8_ROW!) */
    {
        const uint32_t M = 64u, H = 128u, M_mlp = 128u;
        const uint32_t N = 3u * H + 2u * M_mlp; /* 640 */
        const uint32_t K = H;
        const uint32_t lin2_k = H + M_mlp;      /* 256 */
        float *X      = (float *)memalign(128u, (size_t)M * K * sizeof(float));
        float *W_f32  = (float *)memalign(128u, (size_t)N * K * sizeof(float));
        float *Y_full = (float *)memalign(128u, (size_t)M * N * sizeof(float));
        float *q_buf  = (float *)memalign(128u, (size_t)M * H * sizeof(float));
        float *k_buf  = (float *)memalign(128u, (size_t)M * H * sizeof(float));
        float *v_buf  = (float *)memalign(128u, (size_t)M * H * sizeof(float));
        float *cat_in = (float *)memalign(128u, (size_t)M * lin2_k * sizeof(float));
        memset(cat_in, 0, (size_t)M * lin2_k * sizeof(float));

        const float inv_s = 1.0f / sqrtf((float)K);
        for (size_t i = 0u; i < (size_t)M * K; i++) X[i]     = rng_f32(-1.5f, 1.5f);
        for (size_t i = 0u; i < (size_t)N * K; i++) W_f32[i] = rng_f32(-inv_s, inv_s);

        const size_t sc_off = ((size_t)N * K + 127u) & ~(size_t)127u;
        uint8_t *W_pack = (uint8_t *)memalign(128u, sc_off + (size_t)N * sizeof(float));
        memset(W_pack, 0, sc_off + (size_t)N * sizeof(float));
        float *sc_out = (float *)(W_pack + sc_off);
        for (uint32_t n = 0u; n < N; n++) {
            float am = 0.0f;
            const float *wr = W_f32 + (size_t)n * K;
            for (uint32_t k = 0u; k < K; k++) { float a = fabsf(wr[k]); if (a > am) am = a; }
            float s = (am > 1e-12f) ? (am / 127.0f) : 1.0f;
            float inv = 1.0f / s;
            sc_out[n] = s;
            int8_t *qd = (int8_t *)(W_pack + (size_t)n * K);
            for (uint32_t k = 0u; k < K; k++) {
                int q = fast_round_i32(wr[k] * inv);
                if (q < -127) q = -127;
                if (q >  127) q =  127;
                qd[k] = (int8_t)q;
            }
        }

        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w.base_va64   = (uint64_t)(uintptr_t)W_pack;
        gp.w.n_rows      = N;
        gp.w.k_cols      = K;
        gp.w.qtype       = Q4_QT_HVX_Q8_G64;
        gp.w.layout_mode = Q4_LAYOUT_ROW_MAJOR;
        gp.w.flags       = Q4_IMG_TFLAG_FWHT64;
        gp.w.fwht_seed   = Q4_FWHT_SEED_CANONICAL;
        gp.x_va          = (uint64_t)(uintptr_t)X;
        gp.y_va          = (uint64_t)(uintptr_t)Y_full;
        gp.m_tokens      = M;
        gp.y_stride      = N;
        gp.flags         = Q4_IMG_OP_FLAG_REF_C;
        int rc_ref = q4_img_gemm_run(sess, &gp);

        gp.flags = 0u;
        float *qkv_ptrs[3] = { q_buf, k_buf, v_buf };
        g_sim_emu_cyc = 0ULL;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int rc0 = q4_img_gemm_run_rowslice(sess, &gp, 0u, 3u * H, qkv_ptrs, H, 0);
        gp.y_va     = (uint64_t)(uintptr_t)(cat_in + H);
        gp.y_stride = lin2_k;
        int rc1 = q4_img_gemm_run_rowslice(sess, &gp, 3u * H, M_mlp, NULL, 0u, 0);
        int rc2 = q4_img_gemm_run_rowslice(sess, &gp, 3u * H + M_mlp, M_mlp, NULL, 0u, 1);
        unsigned long long cyc_rs = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

        float *ref_cmp = (float *)memalign(128u, (size_t)M * (3u * H + M_mlp) * sizeof(float));
        float *hmx_cmp = (float *)memalign(128u, (size_t)M * (3u * H + M_mlp) * sizeof(float));
        const uint32_t out_w = 3u * H + M_mlp;
        for (uint32_t m = 0u; m < M; m++) {
            const float *yr = Y_full + (size_t)m * N;
            float       *rc_m = ref_cmp + (size_t)m * out_w;
            float       *hc_m = hmx_cmp + (size_t)m * out_w;
            memcpy(rc_m + 0u * H, yr + 0u * H, 3u * H * sizeof(float));
            memcpy(hc_m + 0u * H, q_buf + (size_t)m * H, H * sizeof(float));
            memcpy(hc_m + 1u * H, k_buf + (size_t)m * H, H * sizeof(float));
            memcpy(hc_m + 2u * H, v_buf + (size_t)m * H, H * sizeof(float));
            for (uint32_t i = 0u; i < M_mlp; i++) {
                float g = yr[3u * H + i];
                float u = yr[3u * H + M_mlp + i];
                rc_m[3u * H + i] = (g / (1.0f + expf(-g))) * u;
                hc_m[3u * H + i] = cat_in[(size_t)m * lin2_k + H + i];
            }
        }
        double cosv = 0.0; float merr = 0.0f; int nans = 0;
        compute_metrics(hmx_cmp, ref_cmp, (size_t)M * out_w, &cosv, &merr, &nans);
        int ok = (rc_ref == Q4_OK && rc0 == Q4_OK && rc1 == Q4_OK && rc2 == Q4_OK &&
                  nans == 0 && cosv >= 0.9995);
        printf("[V152] %-26s M=64 N=640(3H+2M) cos=%.7f max_err=%.2e HMX=%llu cyc %s\n",
               "Q8_ROW_ROWSPLIT_LIN1", cosv, merr, cyc_rs, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(hmx_cmp); free(ref_cmp); free(W_pack);
        free(cat_in); free(v_buf); free(k_buf); free(q_buf); free(Y_full); free(W_f32); free(X);
    }

    return fails;
}

/* =========================================================================
 * Test 8: Turbo Wave (#1207) Direct-VTCM Attention, 4x-Interleaved FWHT-64,
 *         Shared-Act Multi-Out GEMM, :nt Epilogue, Quad-SwiGLU & 2D K-Slice
 * ========================================================================= */

static int test_turbo_wave_kernels(q4_img_session_t *sess) {
    int fails = 0;

    /* 8a. 4x-Interleaved Fused SignXOR + FWHT-64 + Algebraic 1/8-Cancel U8 Quant (A/B!) */
    {
        const uint32_t ks[3] = { 3840u, 384u, 256u };
        uint32_t sign_m[64] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 64u; i++) {
            sign_m[i] = ((Q4_FWHT_SIGN_LO >> i) & 1ULL) ? 0x80000000u : 0u;
        }
        for (int ci = 0; ci < 3; ci++) {
            const uint32_t K = ks[ci];
            const uint32_t *sm = (ci == 2) ? NULL : sign_m;
            float   *src   = (float   *)memalign(128u, (size_t)K * sizeof(float));
            float   *tmp1  = (float   *)memalign(128u, (size_t)K * sizeof(float));
            float   *tmp2  = (float   *)memalign(128u, (size_t)K * sizeof(float));
            uint8_t *u_old = (uint8_t *)memalign(128u, (size_t)K);
            uint8_t *u_new = (uint8_t *)memalign(128u, (size_t)K);
            for (uint32_t i = 0u; i < K; i++) src[i] = (ci == 2 && i < K) ? 0.0f : rng_f32(-3.0f, 3.0f);
            if (ci == 2) {
                /* Zero-input guard check! */
                float sx_z = q4_img_hvx_fwht64_sign_quant_u8_v81(src, u_new, tmp2, sign_m, K);
                int z_bad = (sx_z != 0.0f);
                for (uint32_t i = 0u; i < K; i++) if (u_new[i] != 0x80u) z_bad++;
                printf("[TURBO] %-26s K=%-4lu sx=%.2e bad=%d %s\n",
                       "FWHT64_SIGN_QUANT_ZERO", (unsigned long)K, sx_z, z_bad,
                       (z_bad == 0) ? "PASS" : "FAIL");
                if (z_bad != 0) fails++;
                /* Also test non-zero with sign_masks == NULL */
                for (uint32_t i = 0u; i < K; i++) src[i] = rng_f32(-2.0f, 2.0f);
            }
            /* Baseline: sign XOR + q4_hvx_fwht64_f32_v81 + q4_img_hvx_quant_act_u8_tile_v81 */
            unsigned long long c0 = hexagon_sim_read_pcycles();
            if (sm) {
                for (uint32_t b = 0u; b < K; b += 64u) {
                    for (uint32_t j = 0u; j < 64u; j++) {
                        uint32_t u; memcpy(&u, src + b + j, 4u); u ^= sm[j]; memcpy(tmp1 + b + j, &u, 4u);
                    }
                }
            } else {
                memcpy(tmp1, src, (size_t)K * sizeof(float));
            }
            q4_hvx_fwht64_f32_v81(tmp1, K >> 6);
            float sx_old = q4_img_hvx_quant_act_u8_tile_v81(tmp1, u_old, K);
            unsigned long long cyc_old = hexagon_sim_read_pcycles() - c0;

            /* New 4x-interleaved fused kernel */
            c0 = hexagon_sim_read_pcycles();
            float sx_new = q4_img_hvx_fwht64_sign_quant_u8_v81(src, u_new, tmp2, sm, K);
            unsigned long long cyc_new = hexagon_sim_read_pcycles() - c0;

            int max_du = 0;
            for (uint32_t i = 0u; i < K; i++) {
                int d = (int)u_new[i] - (int)u_old[i];
                if (d < 0) d = -d;
                if (d > max_du) max_du = d;
            }
            float sx_rel = fabsf(sx_new - sx_old) / (fabsf(sx_old) + 1e-12f);
            double p_old = (double)cyc_old / (double)(K >> 6);
            double p_new = (double)cyc_new / (double)(K >> 6);
            int ok = (max_du <= 1 && sx_rel < 1e-5f);
            printf("[TURBO] %-26s K=%-4lu du=%d sx_rel=%.1e old=%.1f new=%.1f cyc/b64 (%.2fx) %s\n",
                   (ci == 0) ? "FWHT64_SIGN_QU8_K3840" : ((ci == 1) ? "FWHT64_SIGN_QU8_K384" : "FWHT64_SIGN_QU8_NOSIGN"),
                   (unsigned long)K, max_du, sx_rel, p_old, p_new,
                   p_old / (p_new > 0.1 ? p_new : 0.1), ok ? "PASS" : "FAIL");
            if (!ok) fails++;
            free(u_new); free(u_old); free(tmp2); free(tmp1); free(src);
        }
    }

    /* 8b. 4x-Interleaved q4_img_hvx_fwht64_sign_f32_v81 (n_blocks = 1, 2, 3, 7, 16; in-place & oop) */
    {
        uint32_t sign_m[64] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 64u; i++) {
            sign_m[i] = ((Q4_FWHT_SIGN_LO >> i) & 1ULL) ? 0x80000000u : 0u;
        }
        const uint32_t nbs[5] = { 1u, 2u, 3u, 7u, 16u };
        float max_e = 0.0f;
        unsigned long long cyc_old = 0ULL, cyc_new = 0ULL;
        for (int bi = 0; bi < 5; bi++) {
            const uint32_t nb = nbs[bi], K = nb * 64u;
            float *src = (float *)memalign(128u, (size_t)K * sizeof(float));
            float *ref = (float *)memalign(128u, (size_t)K * sizeof(float));
            float *out = (float *)memalign(128u, (size_t)K * sizeof(float));
            for (uint32_t i = 0u; i < K; i++) src[i] = rng_f32(-2.5f, 2.5f);
            for (uint32_t b = 0u; b < K; b += 64u) {
                for (uint32_t j = 0u; j < 64u; j++) {
                    uint32_t u; memcpy(&u, src + b + j, 4u); u ^= sign_m[j]; memcpy(ref + b + j, &u, 4u);
                }
            }
            unsigned long long c0 = hexagon_sim_read_pcycles();
            q4_hvx_fwht64_f32_v81(ref, nb);
            if (bi == 4) cyc_old = hexagon_sim_read_pcycles() - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_img_hvx_fwht64_sign_f32_v81(out, src, sign_m, nb);
            if (bi == 4) cyc_new = hexagon_sim_read_pcycles() - c0;

            for (uint32_t i = 0u; i < K; i++) {
                float e = fabsf(out[i] - ref[i]);
                if (e > max_e) max_e = e;
            }
            /* In-place test on nb=7 */
            if (bi == 3) {
                memcpy(out, src, (size_t)K * sizeof(float));
                q4_img_hvx_fwht64_sign_f32_v81(out, out, sign_m, nb);
                for (uint32_t i = 0u; i < K; i++) {
                    float e = fabsf(out[i] - ref[i]);
                    if (e > max_e) max_e = e;
                }
            }
            free(out); free(ref); free(src);
        }
        int ok = (max_e < 1e-5f);
        printf("[TURBO] %-26s max_err=%.2e old=%.1f new=%.1f cyc/b64 (%.2fx) %s\n",
               "FWHT64_SIGN_F32_ALLTAIL", max_e,
               (double)cyc_old / 16.0, (double)cyc_new / 16.0,
               (double)cyc_old / (double)(cyc_new ? cyc_new : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* 8c. Quad-Row SwiGLU (q4_img_hvx_silu_mul_quad64_v81 w/ & w/o bias, n_rows=1..4, saturation) */
    {
        const uint32_t stride_f = 256u; /* 1024 B strided */
        float *gate_a = (float *)memalign(128u, (size_t)4u * stride_f * sizeof(float));
        float *gate_r = (float *)memalign(128u, (size_t)4u * stride_f * sizeof(float));
        float *up4    = (float *)memalign(128u, (size_t)4u * 64u * sizeof(float));
        float *bias64 = (float *)memalign(128u, 64u * sizeof(float));
        float max_e = 0.0f;
        int nans = 0;
        unsigned long long cyc_old = 0ULL, cyc_new = 0ULL;
        for (int with_b = 0; with_b < 2; with_b++) {
            for (uint32_t nr = 1u; nr <= 4u; nr++) {
                memset(gate_a, 0, (size_t)4u * stride_f * sizeof(float));
                for (uint32_t r = 0u; r < 4u; r++) {
                    for (uint32_t j = 0u; j < 64u; j++) {
                        float gv = (j == 0u) ? -100.0f : ((j == 1u) ? 25.0f : rng_f32(-6.0f, 6.0f));
                        gate_a[(size_t)r * stride_f + j] = gv;
                        up4[(size_t)r * 64u + j] = rng_f32(-2.0f, 2.0f);
                    }
                }
                for (uint32_t j = 0u; j < 64u; j++) bias64[j] = rng_f32(-0.5f, 0.5f);
                memcpy(gate_r, gate_a, (size_t)4u * stride_f * sizeof(float));

                unsigned long long c0 = hexagon_sim_read_pcycles();
                q4_img_hvx_silu_mul_quad64_v81(gate_a, stride_f * 4u, up4,
                                               with_b ? bias64 : NULL, nr);
                if (with_b == 0 && nr == 4u) cyc_new = hexagon_sim_read_pcycles() - c0;

                if (with_b == 0 && nr == 4u) {
                    c0 = hexagon_sim_read_pcycles();
                    for (uint32_t r = 0u; r < 4u; r++) {
                        q4_hvx_silu_mul_f32_v81(gate_r + (size_t)r * stride_f, up4 + (size_t)r * 64u, 64u);
                    }
                    cyc_old = hexagon_sim_read_pcycles() - c0;
                    /* Re-compute exact ref for check */
                    for (uint32_t r = 0u; r < nr; r++) {
                        for (uint32_t j = 0u; j < 64u; j++) {
                            float e = fabsf(gate_a[(size_t)r * stride_f + j] - gate_r[(size_t)r * stride_f + j]);
                            if (isnan(gate_a[(size_t)r * stride_f + j])) nans++;
                            if (e > max_e) max_e = e;
                        }
                    }
                } else {
                    for (uint32_t r = 0u; r < 4u; r++) {
                        for (uint32_t j = 0u; j < 64u; j++) {
                            float expv = gate_r[(size_t)r * stride_f + j];
                            if (r < nr) {
                                double u = (double)up4[(size_t)r * 64u + j] + (with_b ? (double)bias64[j] : 0.0);
                                double g = (double)expv;
                                expv = (float)((g / (1.0 + exp(-g))) * u);
                            }
                            float got = gate_a[(size_t)r * stride_f + j];
                            if (isnan(got)) nans++;
                            float e = fabsf(got - expv);
                            if (e > max_e) max_e = e;
                        }
                    }
                }
            }
        }
        int ok = (nans == 0 && max_e < 2e-5f);
        printf("[TURBO] %-26s max_err=%.2e 4x_old=%llu new=%llu cyc (%.2fx) %s\n",
               "SILU_MUL_QUAD64_BIAS", max_e, cyc_old, cyc_new,
               (double)cyc_old / (double)(cyc_new ? cyc_new : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(bias64); free(up4); free(gate_r); free(gate_a);
    }

    /* 8d. Single-Call Fused L+R :nt Epilogue (q4_img_hmx_epi_u8s8_quad64_f32_nt_v81) */
    {
        uint8_t *om   = (uint8_t *)memalign(128u, 8192u);
        float   *scw  = (float   *)memalign(128u, 64u * sizeof(float));
        float   *sx4  = (float   *)memalign(128u, 64u * sizeof(float));
        float   *bias = (float   *)memalign(128u, 64u * sizeof(float));
        float   *y_nt = (float   *)memalign(128u, 5u * 64u * sizeof(float));
        float   *y_rf = (float   *)memalign(128u, 5u * 64u * sizeof(float));
        for (uint32_t i = 0u; i < 8192u; i++) om[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
        for (uint32_t i = 0u; i < 64u; i++) {
            scw[i]  = rng_f32(0.001f, 0.05f);
            sx4[i]  = rng_f32(0.005f, 0.2f);
            bias[i] = rng_f32(-1.0f, 1.0f);
        }
        float max_e = 0.0f;
        int oob = 0;
        unsigned long long cyc_old = 0ULL, cyc_new = 0ULL;
        const uint32_t canary = 0xDEADBEEFu;
        for (int nt = 0; nt < 2; nt++) {
            for (int wb = 0; wb < 2; wb++) {
                for (uint32_t nr = 1u; nr <= 4u; nr++) {
                    for (uint32_t i = 0u; i < 5u * 64u; i++) {
                        memcpy(&y_nt[i], &canary, 4u);
                        memcpy(&y_rf[i], &canary, 4u);
                    }
                    const float *sx_p[4] = { sx4, sx4 + 1, sx4 + 2, sx4 + 3 };
                    float *y0_p[4], *y1_p[4];
                    for (uint32_t r = 0u; r < 4u; r++) {
                        y0_p[r] = (r < nr) ? (y_rf + (size_t)r * 64u) : NULL;
                        y1_p[r] = (r < nr) ? (y_rf + (size_t)r * 64u + 32u) : NULL;
                    }
                    unsigned long long c0 = hexagon_sim_read_pcycles();
                    q4_hmx_epi_u8s8_quad_half_f32_v81(om,         scw,       sx_p, y0_p, 1u);
                    q4_hmx_epi_u8s8_quad_half_f32_v81(om + 4096u, scw + 32u, sx_p, y1_p, 1u);
                    if (nt == 1 && wb == 0 && nr == 4u) cyc_old = hexagon_sim_read_pcycles() - c0;
                    if (wb) {
                        for (uint32_t r = 0u; r < nr; r++) {
                            for (uint32_t j = 0u; j < 64u; j++) y_rf[r * 64u + j] += bias[j];
                        }
                    }

                    c0 = hexagon_sim_read_pcycles();
                    q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, scw, sx4, y_nt, 64u * 4u,
                                                          nr | (nt ? 0x80000000u : 0u),
                                                          wb ? bias : NULL);
                    if (nt == 1 && wb == 0 && nr == 4u) cyc_new = hexagon_sim_read_pcycles() - c0;

                    for (uint32_t r = 0u; r < nr; r++) {
                        for (uint32_t j = 0u; j < 64u; j++) {
                            float e = fabsf(y_nt[r * 64u + j] - y_rf[r * 64u + j]);
                            if (e > max_e) max_e = e;
                        }
                    }
                    for (uint32_t r = nr; r < 5u; r++) {
                        for (uint32_t j = 0u; j < 64u; j++) {
                            uint32_t v; memcpy(&v, &y_nt[r * 64u + j], 4u);
                            if (v != canary) oob++;
                        }
                    }
                }
            }
        }
        int ok = (oob == 0 && max_e < 1e-5f);
        printf("[TURBO] %-26s max_err=%.2e oob=%d old=%llu new=%llu cyc (%.2fx) %s\n",
               "EPI_U8S8_QUAD64_NT_BIAS", max_e, oob, cyc_old, cyc_new,
               (double)cyc_old / (double)(cyc_new ? cyc_new : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(y_rf); free(y_nt); free(bias); free(sx4); free(scw); free(om);
    }

    /* 8e. Shared-Activation Multi-Out GEMM (3-out FLUX.2 linear1 Q8_ROW+FWHT64 & 2-out Q8_G64!) */
    {
        const uint32_t M = 128u, H = 128u, M_mlp = 128u;
        const uint32_t N = 3u * H + 2u * M_mlp; /* 640 */
        const uint32_t K = 512u;
        const uint32_t lin2_k = H + M_mlp;
        float *X     = (float *)memalign(128u, (size_t)M * K * sizeof(float));
        float *W_f32 = (float *)memalign(128u, (size_t)N * K * sizeof(float));
        float *q_s   = (float *)memalign(128u, (size_t)M * H * sizeof(float));
        float *k_s   = (float *)memalign(128u, (size_t)M * H * sizeof(float));
        float *v_s   = (float *)memalign(128u, (size_t)M * H * sizeof(float));
        float *cat_s = (float *)memalign(128u, (size_t)M * lin2_k * sizeof(float));
        float *q_m   = (float *)memalign(128u, (size_t)M * H * sizeof(float));
        float *k_m   = (float *)memalign(128u, (size_t)M * H * sizeof(float));
        float *v_m   = (float *)memalign(128u, (size_t)M * H * sizeof(float));
        float *cat_m = (float *)memalign(128u, (size_t)M * lin2_k * sizeof(float));
        memset(cat_s, 0, (size_t)M * lin2_k * sizeof(float));
        memset(cat_m, 0, (size_t)M * lin2_k * sizeof(float));

        const float inv_s = 1.0f / sqrtf((float)K);
        for (size_t i = 0u; i < (size_t)M * K; i++) X[i]     = rng_f32(-1.5f, 1.5f);
        for (size_t i = 0u; i < (size_t)N * K; i++) W_f32[i] = rng_f32(-inv_s, inv_s);

        const size_t sc_off = ((size_t)N * K + 127u) & ~(size_t)127u;
        uint8_t *W_pack = (uint8_t *)memalign(128u, sc_off + (size_t)N * sizeof(float));
        memset(W_pack, 0, sc_off + (size_t)N * sizeof(float));
        float *sc_out = (float *)(W_pack + sc_off);
        for (uint32_t n = 0u; n < N; n++) {
            float am = 0.0f;
            const float *wr = W_f32 + (size_t)n * K;
            for (uint32_t k = 0u; k < K; k++) { float a = fabsf(wr[k]); if (a > am) am = a; }
            float s = (am > 1e-12f) ? (am / 127.0f) : 1.0f;
            sc_out[n] = s;
            int8_t *qd = (int8_t *)(W_pack + (size_t)n * K);
            for (uint32_t k = 0u; k < K; k++) {
                int q = fast_round_i32(wr[k] / s);
                if (q < -127) q = -127;
                if (q >  127) q =  127;
                qd[k] = (int8_t)q;
            }
        }

        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w.base_va64   = (uint64_t)(uintptr_t)W_pack;
        gp.w.n_rows      = N;
        gp.w.k_cols      = K;
        gp.w.qtype       = Q4_QT_HVX_Q8_G64;
        gp.w.layout_mode = Q4_LAYOUT_ROW_MAJOR;
        gp.w.flags       = Q4_IMG_TFLAG_FWHT64;
        gp.w.fwht_seed   = Q4_FWHT_SEED_CANONICAL;
        gp.x_va          = (uint64_t)(uintptr_t)X;
        gp.m_tokens      = M;

        float *qkv_s[3] = { q_s, k_s, v_s };
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int r0 = q4_img_gemm_run_rowslice(sess, &gp, 0u, 3u * H, qkv_s, H, 0);
        gp.y_va = (uint64_t)(uintptr_t)(cat_s + H); gp.y_stride = lin2_k;
        int r1 = q4_img_gemm_run_rowslice(sess, &gp, 3u * H, M_mlp, NULL, 0u, 0);
        int r2 = q4_img_gemm_run_rowslice(sess, &gp, 3u * H + M_mlp, M_mlp, NULL, 0u, 1);
        unsigned long long cyc_seq = hexagon_sim_read_pcycles() - c0;

        q4_img_gemm_multi_out_t outs[3];
        memset(outs, 0, sizeof(outs));
        q4_img_gemm_prep_rowslice_out(&gp.w, 0u, 3u * H, &outs[0]);
        q4_img_gemm_prep_rowslice_out(&gp.w, 3u * H, M_mlp, &outs[1]);
        q4_img_gemm_prep_rowslice_out(&gp.w, 3u * H + M_mlp, M_mlp, &outs[2]);
        outs[0].y_split[0] = q_m; outs[0].y_split[1] = k_m; outs[0].y_split[2] = v_m;
        outs[0].y_split_stride = H; outs[0].epilogue_mul = 1.0f;
        outs[1].y = cat_m + H; outs[1].y_stride = lin2_k; outs[1].epilogue_mul = 1.0f;
        outs[2].y = cat_m + H; outs[2].y_stride = lin2_k; outs[2].swiglu_inplace = 1; outs[2].epilogue_mul = 1.0f;

        c0 = hexagon_sim_read_pcycles();
        int rm = q4_img_gemm_run_multi(sess, X, M, outs, 3u, 0u);
        unsigned long long cyc_mul = hexagon_sim_read_pcycles() - c0;

        float merr = 0.0f;
        for (size_t i = 0u; i < (size_t)M * H; i++) {
            float e0 = fabsf(q_m[i] - q_s[i]), e1 = fabsf(k_m[i] - k_s[i]), e2 = fabsf(v_m[i] - v_s[i]);
            if (e0 > merr) merr = e0;
            if (e1 > merr) merr = e1;
            if (e2 > merr) merr = e2;
        }
        for (size_t i = 0u; i < (size_t)M * lin2_k; i++) {
            float e = fabsf(cat_m[i] - cat_s[i]);
            if (e > merr) merr = e;
        }
        int ok = (r0 == Q4_OK && r1 == Q4_OK && r2 == Q4_OK && rm == Q4_OK && merr == 0.0f);
        printf("[TURBO] %-26s M=128 K=512 max_diff=%.1e seq=%llu mul=%llu cyc (%.2fx) %s\n",
               "GEMM_MULTI_3OUT_LIN1", merr, cyc_seq, cyc_mul,
               (double)cyc_seq / (double)(cyc_mul ? cyc_mul : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(W_pack); free(cat_m); free(v_m); free(k_m); free(q_m);
        free(cat_s); free(v_s); free(k_s); free(q_s); free(W_f32); free(X);
    }

    /* 8f. Fix #3: 2D K-Slice uDMA Multi-Pass GEMM (K=1280 w/ uneven tail pass 512+512+256!) */
    {
        const uint32_t M = 128u, N = 128u, K = 1280u;
        float *X     = (float *)memalign(128u, (size_t)M * K * sizeof(float));
        float *W_f32 = (float *)memalign(128u, (size_t)N * K * sizeof(float));
        float *Y_ref = (float *)memalign(128u, (size_t)M * N * sizeof(float));
        float *Y_2d  = (float *)memalign(128u, (size_t)M * N * sizeof(float));
        const float inv_s = 1.0f / sqrtf((float)K);
        for (size_t i = 0u; i < (size_t)M * K; i++) X[i]     = rng_f32(-1.5f, 1.5f);
        for (size_t i = 0u; i < (size_t)N * K; i++) W_f32[i] = rng_f32(-inv_s, inv_s);

        const size_t sc_off = ((size_t)N * K + 127u) & ~(size_t)127u;
        uint8_t *W_pack = (uint8_t *)memalign(128u, sc_off + (size_t)N * sizeof(float));
        memset(W_pack, 0, sc_off + (size_t)N * sizeof(float));
        float *sc_out = (float *)(W_pack + sc_off);
        for (uint32_t n = 0u; n < N; n++) {
            float am = 0.0f;
            const float *wr = W_f32 + (size_t)n * K;
            for (uint32_t k = 0u; k < K; k++) { float a = fabsf(wr[k]); if (a > am) am = a; }
            float s = (am > 1e-12f) ? (am / 127.0f) : 1.0f;
            sc_out[n] = s;
            int8_t *qd = (int8_t *)(W_pack + (size_t)n * K);
            for (uint32_t k = 0u; k < K; k++) {
                int q = fast_round_i32(wr[k] / s);
                if (q < -127) q = -127;
                if (q >  127) q =  127;
                qd[k] = (int8_t)q;
            }
        }

        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w.base_va64   = (uint64_t)(uintptr_t)W_pack;
        gp.w.n_rows      = N;
        gp.w.k_cols      = K;
        gp.w.qtype       = Q4_QT_HVX_Q8_G64;
        gp.w.layout_mode = Q4_LAYOUT_ROW_MAJOR;
        gp.w.flags       = Q4_IMG_TFLAG_FWHT64;
        gp.w.fwht_seed   = Q4_FWHT_SEED_CANONICAL;
        gp.x_va          = (uint64_t)(uintptr_t)X;
        gp.m_tokens      = M;
        gp.y_stride      = N;
        gp.y_va          = (uint64_t)(uintptr_t)Y_ref;
        gp.flags         = Q4_IMG_OP_FLAG_REF_C;
        int rc_ref = q4_img_gemm_run(sess, &gp);

        /* Temporarily enable mock uDMA + cap VTCM to 384 KiB to FORCE 2D K-slice multi-pass! */
        uint32_t saved_vtcm = sess->vtcm.overlay_bytes;
        int      saved_udma = sess->dma.udma_enabled;
        sess->vtcm.overlay_bytes = 384u * 1024u;
        sess->dma.udma_enabled   = 1;
        gp.y_va  = (uint64_t)(uintptr_t)Y_2d;
        gp.flags = 0u;
        int rc_2d = q4_img_gemm_run(sess, &gp);
        sess->vtcm.overlay_bytes = saved_vtcm;
        sess->dma.udma_enabled   = saved_udma;

        /* Also verify 8 MiB VTCM planner fits Ming w2 (kt=3584,nm=20), FLUX.2 lin2 (kt=4096,nm=24),
         * and FLUX.2 mlp_down (kt=4608,nm=16) at 1.0x DMA (chkb >= 1)! */
        q4_img_gemm_vtcm_layout_t pl;
        int fit_ming = q4_img_gemm_plan_vtcm_w8a8(&pl, 0x20010000u, 8096u * 1024u, 3584u, 20u, 1u, 0, 2u * 64u * 3584u, 1) && pl.use_udma;
        int fit_lin2 = q4_img_gemm_plan_vtcm_w8a8(&pl, 0x20010000u, 8096u * 1024u, 3072u, 24u, 1u, 0, 2u * 64u * 3072u, 1) && pl.use_udma;
        int fit_mlpd = q4_img_gemm_plan_vtcm_w8a8(&pl, 0x20010000u, 8096u * 1024u, 4608u, 16u, 1u, 0, 2u * 64u * 4608u, 1) && pl.use_udma;

        double cosv = 0.0; float merr = 0.0f; int nans = 0;
        compute_metrics(Y_2d, Y_ref, (size_t)M * N, &cosv, &merr, &nans);
        int ok = (rc_ref == Q4_OK && rc_2d == Q4_OK && nans == 0 && cosv >= 0.9997 &&
                  fit_ming && fit_lin2 && fit_mlpd);
        printf("[TURBO] %-26s K=1280 cos=%.7f fit(w2=%d,lin2=%d,dn=%d) %s\n",
               "Q8_ROW_2D_KSLICE_UDMA", cosv, fit_ming, fit_lin2, fit_mlpd,
               ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(W_pack); free(Y_2d); free(Y_ref); free(W_f32); free(X);
    }

    /* 8g. Fix #1c: Strided Direct-to-cat_in Attention (q4_img_attn_run_ex, FP16 + Sage G=128!) */
    for (int use_sage = 0; use_sage < 2; use_sage++) {
        const uint32_t n_q = 77u, n_kv = 139u, nh = 2u, H = nh * 128u, o_str = H + 256u;
        const uint32_t canary = 0xCAFE1207u;
        float *Q     = (float *)memalign(128u, (size_t)n_q  * H * sizeof(float));
        float *K     = (float *)memalign(128u, (size_t)n_kv * H * sizeof(float));
        float *V     = (float *)memalign(128u, (size_t)n_kv * H * sizeof(float));
        float *O_ref = (float *)memalign(128u, (size_t)n_q  * H * sizeof(float));
        float *cat   = (float *)memalign(128u, (size_t)n_q  * o_str * sizeof(float));
        for (size_t i = 0u; i < (size_t)n_q  * H; i++) Q[i] = rng_f32(-1.2f, 1.2f);
        for (size_t i = 0u; i < (size_t)n_kv * H; i++) K[i] = rng_f32(-1.2f, 1.2f);
        for (size_t i = 0u; i < (size_t)n_kv * H; i++) V[i] = rng_f32(-1.0f, 1.0f);
        for (size_t i = 0u; i < (size_t)n_q * o_str; i++) memcpy(&cat[i], &canary, 4u);

        q4_img_attn_params_t ap;
        memset(&ap, 0, sizeof(ap));
        ap.q_va = (uint64_t)(uintptr_t)Q; ap.k_va = (uint64_t)(uintptr_t)K; ap.v_va = (uint64_t)(uintptr_t)V;
        ap.n_q = n_q; ap.n_kv = n_kv; ap.n_heads = nh; ap.n_kv_heads = nh; ap.head_dim = 128u;
        ap.mode = Q4_IMG_ATTN_FULL; ap.attn_scale = 1.0f / sqrtf(128.0f);

        ref_flash_attn_exact(Q, K, V, NULL, NULL, O_ref, Q4_IMG_ATTN_FULL, n_q, n_kv, 0u, nh, nh, 0, ap.attn_scale);

        ap.o_va  = (uint64_t)(uintptr_t)cat;
        ap.flags = use_sage ? IMG_ATTN_FLAG_SAGE_INT8_QK : 0u;
        int rc = q4_img_attn_run_ex(sess, &ap, NULL, o_str);

        float *O_got = (float *)memalign(128u, (size_t)n_q * H * sizeof(float));
        int oob = 0;
        for (uint32_t t = 0u; t < n_q; t++) {
            memcpy(O_got + (size_t)t * H, cat + (size_t)t * o_str, (size_t)H * sizeof(float));
            for (uint32_t c = H; c < o_str; c++) {
                uint32_t v; memcpy(&v, &cat[(size_t)t * o_str + c], 4u);
                if (v != canary) oob++;
            }
        }
        double cosv = 0.0; float merr = 0.0f; int nans = 0;
        compute_metrics(O_got, O_ref, (size_t)n_q * H, &cosv, &merr, &nans);
        int ok = (rc == Q4_OK && oob == 0 && nans == 0 &&
                  cosv >= (use_sage ? 0.9995 : 0.99995));
        printf("[TURBO] %-26s Q=77 KV=139 cos=%.7f max_err=%.2e oob=%d %s\n",
               use_sage ? "ATTN_OSTRIDE_EX_SAGE_G128" : "ATTN_OSTRIDE_EX_FP16",
               cosv, merr, oob, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(O_got); free(cat); free(O_ref); free(V); free(K); free(Q);
    }

    /* 8h. Turbo Wave 2 Fix #3: Paired 32x128 S8 Weight Croton Packer (bit-exact + -128 edge + A/B) */
    {
        const uint32_t stride = 3840u; /* exact Ming/FLUX 128B-aligned row stride */
        int8_t   *src      = (int8_t   *)memalign(128u, (size_t)32u * stride);
        uint8_t  *dst_old  = (uint8_t  *)memalign(128u, 4096u);
        uint8_t  *dst_new  = (uint8_t  *)memalign(128u, 4096u);
        uint8_t  *stage_2k = (uint8_t  *)memalign(128u, 2048u);
        int32_t  *sum_lo   = (int32_t  *)memalign(128u, 128u);
        int32_t  *sum_hi   = (int32_t  *)memalign(128u, 128u);
        uint32_t *l1_lo    = (uint32_t *)memalign(128u, 128u);
        uint32_t *l1_hi    = (uint32_t *)memalign(128u, 128u);
        int32_t  *sum_new  = (int32_t  *)memalign(128u, 128u);
        uint32_t *l1_new   = (uint32_t *)memalign(128u, 128u);
        for (uint32_t r = 0u; r < 32u; r++) {
            for (uint32_t c = 0u; c < 128u; c++) {
                int v = (int)((r * 37u + c * 13u) % 256u) - 128; /* hits -128..+127! */
                src[(size_t)r * stride + 256u + c] = (int8_t)v;
            }
        }
        /* Seed non-zero initial accumulators to test in-place += semantics! */
        for (uint32_t i = 0u; i < 32u; i++) {
            sum_new[i] = (int32_t)(i * 17u) - 250;
            l1_new[i]  = 1000u + i * 31u;
        }
        const int8_t *s0 = src + 256u;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        q4_hmx_pack_wgt_32x64_s8_strided_v81(s0,       stride, dst_old,         sum_lo, l1_lo);
        q4_hmx_pack_wgt_32x64_s8_strided_v81(s0 + 64u, stride, dst_old + 2048u, sum_hi, l1_hi);
        unsigned long long cyc_old = hexagon_sim_read_pcycles() - c0;

        int32_t  exp_sum[32];
        uint32_t exp_l1[32];
        for (uint32_t i = 0u; i < 32u; i++) {
            exp_sum[i] = sum_new[i] + sum_lo[i] + sum_hi[i];
            exp_l1[i]  = l1_new[i]  + l1_lo[i]  + l1_hi[i];
        }

        c0 = hexagon_sim_read_pcycles();
        q4_img_hmx_pack_wgt_32x128_s8_strided_v81(s0, stride, dst_new, sum_new, l1_new, stage_2k);
        unsigned long long cyc_new = hexagon_sim_read_pcycles() - c0;

        int diff_b = memcmp(dst_old, dst_new, 4096u);
        int diff_s = 0;
        for (uint32_t i = 0u; i < 32u; i++) {
            if (sum_new[i] != exp_sum[i] || l1_new[i] != exp_l1[i]) diff_s++;
        }
        int ok = (diff_b == 0 && diff_s == 0);
        printf("[TURBO2] %-25s diff_b=%d diff_s=%d old=%llu new=%llu cyc (%.2fx) %s\n",
               "PACK_WGT_32X128_S8", diff_b != 0 ? 1 : 0, diff_s, cyc_old, cyc_new,
               (double)cyc_old / (double)(cyc_new ? cyc_new : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(l1_new); free(sum_new); free(l1_hi); free(l1_lo); free(sum_hi); free(sum_lo);
        free(stage_2k); free(dst_new); free(dst_old); free(src);
    }

    /* 8i. Turbo Wave 2 Fix #4: Quad64 Epilogue Bit-30 Accumulate (bias/nobias, nr=1..4, 0 OOB) */
    {
        uint8_t *om   = (uint8_t *)memalign(128u, 8192u);
        float   *scw  = (float   *)memalign(128u, 64u * sizeof(float));
        float   *sx4  = (float   *)memalign(128u, 16u * sizeof(float));
        float   *bias = (float   *)memalign(128u, 64u * sizeof(float));
        float   *y_ac = (float   *)memalign(128u, 5u * 68u * sizeof(float)); /* unaligned stride! */
        float   *y_rf = (float   *)memalign(128u, 5u * 68u * sizeof(float));
        for (uint32_t i = 0u; i < 8192u; i++) om[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
        for (uint32_t i = 0u; i < 64u; i++) { scw[i] = rng_f32(1e-4f, 5e-3f); bias[i] = rng_f32(-0.5f, 0.5f); }
        for (uint32_t i = 0u; i < 4u; i++) sx4[i] = rng_f32(0.01f, 0.25f);

        const uint32_t y_str = 68u; /* intentionally non-128B stride to verify vmemu safety! */
        const uint32_t canary = 0xDEADBEEF;
        float max_e = 0.0f;
        int oob = 0;
        unsigned long long cyc_old = 0ULL, cyc_new = 0ULL;
        for (int wb = 0; wb < 2; wb++) {
            for (uint32_t nr = 1u; nr <= 4u; nr++) {
                for (uint32_t r = 0u; r < 5u; r++) {
                    for (uint32_t c = 0u; c < y_str; c++) {
                        if (r < nr && c < 64u) {
                            float initv = rng_f32(-2.0f, 2.0f);
                            y_ac[r * y_str + c] = initv;
                            y_rf[r * y_str + c] = initv;
                        } else {
                            memcpy(&y_ac[r * y_str + c], &canary, 4u);
                            memcpy(&y_rf[r * y_str + c], &canary, 4u);
                        }
                    }
                }
                const float *sx_p[4] = { sx4, sx4 + 1, sx4 + 2, sx4 + 3 };
                float *y0_p[4], *y1_p[4];
                for (uint32_t r = 0u; r < 4u; r++) {
                    y0_p[r] = (r < nr) ? (y_rf + (size_t)r * y_str) : NULL;
                    y1_p[r] = (r < nr) ? (y_rf + (size_t)r * y_str + 32u) : NULL;
                }
                unsigned long long c0 = hexagon_sim_read_pcycles();
                q4_hmx_epi_u8s8_quad_half_f32_v81(om,         scw,       sx_p, y0_p, 1u | 0x80000000u);
                q4_hmx_epi_u8s8_quad_half_f32_v81(om + 4096u, scw + 32u, sx_p, y1_p, 1u | 0x80000000u);
                if (wb == 0 && nr == 4u) cyc_old = hexagon_sim_read_pcycles() - c0;
                if (wb) {
                    for (uint32_t r = 0u; r < nr; r++) {
                        for (uint32_t j = 0u; j < 64u; j++) y_rf[r * y_str + j] += bias[j];
                    }
                }
                c0 = hexagon_sim_read_pcycles();
                q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(om, scw, sx4, y_ac, y_str * 4u,
                                                      nr | 0x40000000u, wb ? bias : NULL);
                if (wb == 0 && nr == 4u) cyc_new = hexagon_sim_read_pcycles() - c0;

                for (uint32_t r = 0u; r < nr; r++) {
                    for (uint32_t j = 0u; j < 64u; j++) {
                        float e = fabsf(y_ac[r * y_str + j] - y_rf[r * y_str + j]);
                        if (e > max_e) max_e = e;
                    }
                }
                for (uint32_t r = 0u; r < 5u; r++) {
                    for (uint32_t j = 0u; j < y_str; j++) {
                        if (r < nr && j < 64u) continue;
                        uint32_t v; memcpy(&v, &y_ac[r * y_str + j], 4u);
                        if (v != canary) oob++;
                    }
                }
            }
        }
        int ok = (oob == 0 && max_e < 1e-5f);
        printf("[TURBO2] %-25s max_err=%.2e oob=%d old=%llu new=%llu cyc (%.2fx) %s\n",
               "EPI_U8S8_QUAD64_ACCUM", max_e, oob, cyc_old, cyc_new,
               (double)cyc_old / (double)(cyc_new ? cyc_new : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(y_rf); free(y_ac); free(bias); free(sx4); free(scw); free(om);
    }

    /* 8j. Turbo Wave 2 Fix #2b: Grid HMX PV (2x4x2) & QK (2x2x4) exact parity vs 32xK loops! */
    {
        uint8_t  *vb   = sess->vtcm.overlay_base;
        uint8_t  *a_pv = vb + 0x00000u; /* 8 KiB (2 x 4 KiB) */
        uint8_t  *w_pv = vb + 0x02000u; /* 16 KiB (4 x 4 KiB) */
        uint8_t  *o_g  = vb + 0x06000u; /* 16 KiB (2 x 4 x 2 KiB) */
        uint8_t  *o_r  = vb + 0x0A000u; /* 16 KiB */
        uint32_t *bid  = (uint32_t *)(vb + 0x0E000u); /* 256 B */
        uint16_t *tmp  = (uint16_t *)memalign(128u, 16384u);
        uint32_t  bd[64] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 32u; i++) bd[i] = 0x00003C00u;
        for (uint32_t i = 32u; i < 64u; i++) bd[i] = 0u;
        q4_hvx_copy_vecs_v81(bid, bd, 2u);
        for (uint32_t i = 0u; i < 4096u; i++) tmp[i] = q4_f32_to_f16_bits(rng_f32(-0.5f, 0.5f));
        q4_hvx_copy_vecs_v81(a_pv, tmp, 64u);
        for (uint32_t i = 0u; i < 8192u; i++) tmp[i] = q4_f32_to_f16_bits(rng_f32(-0.5f, 0.5f));
        q4_hvx_copy_vecs_v81(w_pv, tmp, 128u);

        Q4_IMG_HMX_GEMM_GRID_HF(a_pv, w_pv, o_g, bid, 2u | (4u << 8) | (2u << 16), 4u | (1u << 8));
        for (uint32_t h = 0u; h < 2u; h++) {
            for (uint32_t c = 0u; c < 4u; c++) {
                Q4_IMG_HMX_GEMM_32XK_HF(a_pv + (size_t)h * 4096u, w_pv + (size_t)c * 4096u,
                                        o_r + (size_t)h * 8192u + (size_t)c * 2048u, bid, 64u);
            }
        }
        int diff_pv = memcmp(o_g, o_r, 16384u);

        /* Also test QK (2x2x4, K=128) */
        uint8_t *a_qk = vb + 0x10000u; /* 16 KiB (2 x 8 KiB) */
        uint8_t *w_qk = vb + 0x14000u; /* 16 KiB (2 x 8 KiB) */
        q4_hvx_copy_vecs_v81(a_qk, tmp, 128u);
        for (uint32_t i = 0u; i < 8192u; i++) tmp[i] = q4_f32_to_f16_bits(rng_f32(-0.5f, 0.5f));
        q4_hvx_copy_vecs_v81(w_qk, tmp, 128u);
        Q4_IMG_HMX_GEMM_GRID_HF(a_qk, w_qk, o_g, bid, 2u | (2u << 8) | (4u << 16), 2u | (1u << 8));
        for (uint32_t h = 0u; h < 2u; h++) {
            for (uint32_t c = 0u; c < 2u; c++) {
                Q4_IMG_HMX_GEMM_32XK_HF(a_qk + (size_t)h * 8192u, w_qk + (size_t)c * 8192u,
                                        o_r + (size_t)h * 4096u + (size_t)c * 2048u, bid, 128u);
            }
        }
        int diff_qk = memcmp(o_g, o_r, 8192u);
        int ok = (diff_pv == 0 && diff_qk == 0);
        printf("[TURBO2] %-25s pv_diff=%d qk_diff=%d hf_live=%d %s\n",
               "ATTN_GRID_PV_QK_HF", diff_pv != 0 ? 1 : 0, diff_qk != 0 ? 1 : 0,
               g_sim_hf_live, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(tmp);
    }

    /* 8k. Turbo Wave 2 Fix #1: FLUX.2 linear2 (K=12288,M=1536) chkb>=2 overlap check! */
    {
        /* Mirror exact img_gemm_fp8_w8a8_hmx_multi planner at 8,096 KiB VTCM! */
        const uint32_t kt_cands[13] = {
            5120u, 4608u, 4096u, 3840u, 3584u, 3072u, 2560u,
            2048u, 1536u, 1024u, 512u, 256u, 128u
        };
        const uint32_t nm_cands[11] = { 24u, 20u, 16u, 12u, 10u, 8u, 6u, 4u, 3u, 2u, 1u };
        const uint32_t shapes[2][3] = { { 1536u, 12288u, 3072u }, { 1280u, 10240u, 3840u } };
        uint32_t got_kt[2] = { 0u, 0u }, got_chkb[2] = { 0u, 0u }, got_mb[2] = { 0u, 0u };
        for (int si = 0; si < 2; si++) {
            const uint32_t M = shapes[si][0], K = shapes[si][1], N = shapes[si][2];
            const uint32_t m64 = (M + 63u) >> 6, max_nb = N >> 6;
            int pl = 0;
            uint32_t bdma = 0xFFFFFFFFu, bmb = 0xFFFFFFFFu, bovl = 0xFFFFFFFFu;
            uint32_t bnkt = 0xFFFFFFFFu, bkp = 0xFFFFFFFFu, bchk = 0u, bkt = 0u;
            uint32_t pkt = 0u;
            q4_img_gemm_vtcm_layout_t cand;
            for (int ki = 0; ki < 13; ki++) {
                uint32_t kt = (kt_cands[ki] > K) ? K : kt_cands[ki];
                if ((kt & 127u) != 0u || kt == pkt) continue;
                pkt = kt;
                uint32_t nkt_f = (K + kt - 1u) / kt;
                uint32_t nkt_h = (nkt_f <= Q4_IMG_GEMM_MAX_K_TILES) ? nkt_f : Q4_IMG_GEMM_MAX_K_TILES;
                uint32_t opts[2] = { nkt_h, 1u };
                for (int nki = 0; nki < ((nkt_h > 1u) ? 2 : 1); nki++) {
                    uint32_t nkt = opts[nki], kp = (nkt_f + nkt - 1u) / nkt;
                    uint32_t ksp = ((uint64_t)nkt * kt < K) ? (nkt * kt) : K;
                    size_t vb64 = (size_t)64u * ksp;
                    uint32_t pnm = 0u;
                    for (int nmi = 0; nmi < 11; nmi++) {
                        uint32_t nm = (nm_cands[nmi] > m64) ? m64 : nm_cands[nmi];
                        if (nm == 0u || nm == pnm) continue;
                        pnm = nm;
                        if ((size_t)nm * nkt > Q4_IMG_GEMM_MAX_ACT_SLOTS) continue;
                        uint32_t mb = (m64 + nm - 1u) / nm, dma = mb;
                        uint32_t max_b = (max_nb < 4u) ? max_nb : 4u;
                        while (max_b > 1u && (size_t)max_b * vb64 > 1024u * 1024u) max_b--;
                        for (uint32_t tb = max_b; tb >= 1u; tb--) {
                            if (!q4_img_gemm_plan_vtcm_w8a8(&cand, 0x20018000u, 8096u * 1024u,
                                                            kt, nm, nkt, 0, (size_t)tb * vb64, 1))
                                continue;
                            if (!cand.use_udma) continue;
                            uint32_t chkb = (uint32_t)(cand.vbuf_slot_bytes / vb64);
                            uint32_t ovl = (chkb < 2u && max_nb >= 2u && nkt == 1u) ? 1u : 0u;
                            int bet = (!pl || dma < bdma || (dma == bdma && mb < bmb) ||
                                       (dma == bdma && mb == bmb && ovl < bovl) ||
                                       (dma == bdma && mb == bmb && ovl == bovl && nkt_f < bnkt) ||
                                       (dma == bdma && mb == bmb && ovl == bovl && nkt_f == bnkt && kp < bkp) ||
                                       (dma == bdma && mb == bmb && ovl == bovl && nkt_f == bnkt && kp == bkp && chkb > bchk));
                            if (bet) { pl = 1; bdma = dma; bmb = mb; bovl = ovl; bnkt = nkt_f; bkp = kp; bchk = chkb; bkt = kt; }
                            break;
                        }
                    }
                }
            }
            got_kt[si] = bkt; got_chkb[si] = bchk; got_mb[si] = bmb;
        }
        int ok = (got_mb[0] == 1u && got_kt[0] == 3072u && got_chkb[0] >= 2u &&
                  got_mb[1] == 1u && got_kt[1] >= 3584u && got_chkb[1] >= 2u);
        printf("[TURBO2] %-25s lin2(kt=%u,chkb=%u,mb=%u) w2(kt=%u,chkb=%u,mb=%u) %s\n",
               "PLANNER_LIN2_OVL_CHKB",
               (unsigned)got_kt[0], (unsigned)got_chkb[0], (unsigned)got_mb[0],
               (unsigned)got_kt[1], (unsigned)got_chkb[1], (unsigned)got_mb[1],
               ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    return fails;
}

/* =========================================================================
 * Test 9: v2.1 Step-Boundary Preemptible VTCM Yield & Reacquire Contract
 * ========================================================================= */

static int test_preempt_and_yield(q4_img_session_t *sess) {
    int fails = 0;

    /* 9a. Shared-VA ctrl_va fast/slow path check */
    {
        uint32_t ctrl_flag __attribute__((aligned(128))) = 0u;
        sess->preempt_flags       = 0u;
        sess->preempt_ctrl_ptr    = NULL;
        sess->yield_trigger_after = 0u;
        int y0 = q4_img_session_should_yield(sess);
        sess->preempt_ctrl_ptr = &ctrl_flag;
        int y1 = q4_img_session_should_yield(sess);
        ctrl_flag = Q4_IMG_PREEMPT_CANCEL | Q4_IMG_PREEMPT_AUTO_YIELD;
        int y2 = q4_img_session_should_yield(sess);
        int auto_latched = ((sess->preempt_flags & Q4_IMG_PREEMPT_AUTO_YIELD) != 0u) ? 1 : 0;
        ctrl_flag = 0u;
        sess->preempt_flags = 0u;
        int y3 = q4_img_session_should_yield(sess);
        sess->preempt_ctrl_ptr = NULL;
        int ok = (y0 == 0 && y1 == 0 && y2 == 1 && auto_latched == 1 && y3 == 0);
        printf("[V21 ] %-26s y=%d,%d,%d,%d auto=%d %s\n",
               "PREEMPT_CTRL_VA_FLAGS", y0, y1, y2, y3, auto_latched, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* 9b. Mid-block S3-DiT preemption at A5 (2nd check) & Phase B (3rd check) + clean resume */
    {
        const uint32_t n_tot = 32u, H = 256u, M_mlp = 512u, nh = 2u;
        float *x_ckpt = (float *)memalign(128u, (size_t)n_tot * H * sizeof(float));
        float *x_work = (float *)memalign(128u, (size_t)n_tot * H * sizeof(float));
        float *x_ref  = (float *)memalign(128u, (size_t)n_tot * H * sizeof(float));
        float *an1    = (float *)memalign(128u, H * sizeof(float));
        float *fn1    = (float *)memalign(128u, H * sizeof(float));
        float *w_f    = (float *)memalign(128u, (size_t)3u * H * M_mlp * sizeof(float));
        uint8_t *scr  = (uint8_t *)memalign(128u, 4u * 1024u * 1024u);
        for (size_t i = 0u; i < (size_t)n_tot * H; i++) x_ckpt[i] = rng_f32(-1.2f, 1.2f);
        for (uint32_t i = 0u; i < H; i++) { an1[i] = 1.0f; fn1[i] = 1.0f; }

        const uint32_t wr[5] = { 3u * H, H, M_mlp, M_mlp, H };
        const uint32_t wc[5] = { H,      H, H,     H,     M_mlp };
        uint8_t *wb[5];
        for (int wi = 0; wi < 5; wi++) {
            float inv_s = 1.0f / sqrtf((float)wc[wi]);
            for (size_t i = 0u; i < (size_t)wr[wi] * wc[wi]; i++) w_f[i] = rng_f32(-inv_s, inv_s);
            wb[wi] = pack_fp8_e4m3_weights(w_f, wr[wi], wc[wi], 0u);
        }

        q4_img_s3_block_params_t sp;
        memset(&sp, 0, sizeof(sp));
        sp.scratch_va    = (uint64_t)(uintptr_t)scr;
        sp.scratch_bytes = 4u * 1024u * 1024u;
        sp.attn_norm1_va = (uint64_t)(uintptr_t)an1;
        sp.ffn_norm1_va  = (uint64_t)(uintptr_t)fn1;
        sp.n_tot         = n_tot;
        sp.hidden_size   = H;
        sp.mlp_dim       = M_mlp;
        sp.n_heads       = nh;
        sp.head_dim      = 128u;
        sp.norm_eps      = 1.0e-5f;
        q4_img_weight_ref_t *wrefs[5] = { &sp.w_qkv, &sp.w_o, &sp.w_w1, &sp.w_w3, &sp.w_w2 };
        for (int wi = 0; wi < 5; wi++) {
            wrefs[wi]->base_va64   = (uint64_t)(uintptr_t)wb[wi];
            wrefs[wi]->n_rows      = wr[wi];
            wrefs[wi]->k_cols      = wc[wi];
            wrefs[wi]->qtype       = Q4_IMG_QT_FP8_E4M3;
            wrefs[wi]->layout_mode = Q4_LAYOUT_ROW_MAJOR;
        }

        memcpy(x_ref, x_ckpt, (size_t)n_tot * H * sizeof(float));
        sp.x_va  = (uint64_t)(uintptr_t)x_ref;
        sp.flags = Q4_IMG_OP_FLAG_REF_C;
        int rc_ref = q4_img_s3_block_run(sess, &sp);

        /* Trigger preemption at 2nd check (before Attention) and 3rd check (before FFN) */
        memcpy(x_work, x_ckpt, (size_t)n_tot * H * sizeof(float));
        sp.x_va  = (uint64_t)(uintptr_t)x_work;
        sp.flags = 0u;
        sess->yield_checks_seen   = 0u;
        sess->yield_trigger_after = 2u;
        sess->preempt_flags       = 0u;
        int rc_p2 = q4_img_s3_block_run(sess, &sp);

        memcpy(x_work, x_ckpt, (size_t)n_tot * H * sizeof(float));
        sess->yield_checks_seen   = 0u;
        sess->yield_trigger_after = 3u;
        sess->preempt_flags       = 0u;
        int rc_p3 = q4_img_s3_block_run(sess, &sp);

        /* Full VTCM yield -> fail-closed guard -> idempotent yield -> clean resume -> full run! */
        uint32_t rel1 = 0u, rel2 = 99u, lkd = 0u;
        int32_t  hrc  = -1;
        int rc_y1 = q4_img_session_yield_vtcm(sess, 0u, &rel1);
        int rc_y2 = q4_img_session_yield_vtcm(sess, 0u, &rel2);
        int hmx_when_yielded = q4_img_session_hmx_available(sess);
        int ov_null          = (sess->vtcm.overlay_base == NULL && sess->vtcm.usable_size == 0u) ? 1 : 0;

        /* Verify compute fails closed cleanly (no NULL VTCM deref!) while yielded */
        q4_img_gemm_params_t gp_y;
        memset(&gp_y, 0, sizeof(gp_y));
        gp_y.w        = sp.w_o;
        gp_y.x_va     = (uint64_t)(uintptr_t)x_ckpt;
        gp_y.y_va     = (uint64_t)(uintptr_t)x_work;
        gp_y.m_tokens = n_tot;
        gp_y.y_stride = H;
        int rc_yield_gemm = q4_img_gemm_run(sess, &gp_y);
        int rc_yield_s3   = q4_img_s3_block_run(sess, &sp);

        int rc_res = q4_img_session_resume_vtcm(sess, 0u, &lkd, &hrc);
        memcpy(x_work, x_ckpt, (size_t)n_tot * H * sizeof(float));
        int rc_after = q4_img_s3_block_run(sess, &sp);

        double cosv = 0.0; float merr = 0.0f; int nans = 0;
        compute_metrics(x_work, x_ref, (size_t)n_tot * H, &cosv, &merr, &nans);

        int ok = (rc_ref == Q4_OK && rc_p2 == Q4_IMG_ERR_PREEMPTED && rc_p3 == Q4_IMG_ERR_PREEMPTED &&
                  rc_y1 == Q4_OK && rel1 == 1048576u && rc_y2 == Q4_OK && rel2 == 0u &&
                  hmx_when_yielded == 0 && ov_null == 1 &&
                  rc_yield_gemm == Q4_ERR_OOM_VTCM && rc_yield_s3 == Q4_ERR_OOM_VTCM &&
                  rc_res == Q4_OK && lkd == 1048576u && hrc == 0 &&
                  rc_after == Q4_OK && nans == 0 && cosv >= 0.997);
        printf("[V21 ] %-26s p2=%d p3=%d rel=%lu lkd=%lu y_rc=%d/%d cos=%.7f %s\n",
               "S3_PREEMPT_YIELD_RESUME", rc_p2, rc_p3, (unsigned long)rel1, (unsigned long)lkd,
               rc_yield_gemm, rc_yield_s3, cosv, ok ? "PASS" : "FAIL");
        if (!ok) fails++;

        for (int wi = 0; wi < 5; wi++) free(wb[wi]);
        free(scr); free(w_f); free(fn1); free(an1); free(x_ref); free(x_work); free(x_ckpt);
    }

    /* 9c. Mid-expert MoE chunk preemption at expert boundary + clean re-run */
    {
        const uint32_t n_tok = 32u, H = 128u, I = 128u, n_exp = 2u;
        float *x     = (float *)memalign(128u, (size_t)n_tok * H * sizeof(float));
        float *y_ref = (float *)memalign(128u, (size_t)n_tok * H * sizeof(float));
        float *y_run = (float *)memalign(128u, (size_t)n_tok * H * sizeof(float));
        float *w_f   = (float *)memalign(128u, (size_t)I * H * sizeof(float));
        uint8_t *scr = (uint8_t *)memalign(128u, 1024u * 1024u);
        const size_t w_sz = (((size_t)I * H + 127u) & ~(size_t)127u) + (size_t)I * sizeof(float);
        const size_t w_al = (w_sz + 127u) & ~(size_t)127u;
        uint8_t *slab = (uint8_t *)memalign(128u, (size_t)n_exp * 3u * w_al);
        q4_img_moe_exp_desc_t em[2];
        memset(em, 0, sizeof(em));
        uint32_t tok_idx[64];
        float    tok_w[64];
        for (size_t i = 0u; i < (size_t)n_tok * H; i++) x[i] = rng_f32(-1.0f, 1.0f);
        for (uint32_t e = 0u; e < n_exp; e++) {
            em[e].pair_offset  = e * n_tok;
            em[e].pair_count   = n_tok;
            em[e].gate_rel_off = (uint64_t)(e * 3u + 0u) * w_al;
            em[e].up_rel_off   = (uint64_t)(e * 3u + 1u) * w_al;
            em[e].down_rel_off = (uint64_t)(e * 3u + 2u) * w_al;
            for (int k = 0; k < 3; k++) {
                float inv_s = 1.0f / sqrtf((float)H);
                for (size_t i = 0u; i < (size_t)I * H; i++) w_f[i] = rng_f32(-inv_s, inv_s);
                uint8_t *wp = pack_fp8_e4m3_weights(w_f, I, H, 0u);
                memcpy(slab + (size_t)(e * 3u + (uint32_t)k) * w_al, wp, w_sz);
                free(wp);
            }
            for (uint32_t t = 0u; t < n_tok; t++) {
                tok_idx[e * n_tok + t] = t;
                tok_w[e * n_tok + t]   = 0.5f;
            }
        }
        q4_img_moe_chunk_params_t mp;
        memset(&mp, 0, sizeof(mp));
        mp.x_va          = (uint64_t)(uintptr_t)x;
        mp.y_va          = (uint64_t)(uintptr_t)y_ref;
        mp.slab_va64     = (uint64_t)(uintptr_t)slab;
        mp.exp_meta_va   = (uint64_t)(uintptr_t)em;
        mp.tok_idx_va    = (uint64_t)(uintptr_t)tok_idx;
        mp.tok_w_va      = (uint64_t)(uintptr_t)tok_w;
        mp.scratch_va    = (uint64_t)(uintptr_t)scr;
        mp.scratch_bytes = 1024u * 1024u;
        mp.n_tok         = n_tok;
        mp.hidden_size   = H;
        mp.inter_dim     = I;
        mp.n_experts     = n_exp;
        mp.total_pairs   = n_exp * n_tok;
        mp.qtype         = Q4_IMG_QT_FP8_E4M3;
        mp.layout_mode   = Q4_LAYOUT_ROW_MAJOR;
        mp.flags         = Q4_IMG_OP_FLAG_REF_C;
        int rc_ref = q4_img_moe_chunk_run(sess, &mp);

        mp.y_va  = (uint64_t)(uintptr_t)y_run;
        mp.flags = 0u;
        sess->yield_checks_seen   = 0u;
        sess->yield_trigger_after = 2u; /* preempt on expert #1 boundary */
        sess->preempt_flags       = 0u;
        int rc_pre = q4_img_moe_chunk_run(sess, &mp);

        sess->yield_trigger_after = 0u;
        sess->preempt_flags       = 0u;
        int rc_ok = q4_img_moe_chunk_run(sess, &mp);

        double cosv = 0.0; float merr = 0.0f; int nans = 0;
        compute_metrics(y_run, y_ref, (size_t)n_tok * H, &cosv, &merr, &nans);
        int ok = (rc_ref == Q4_OK && rc_pre == Q4_IMG_ERR_PREEMPTED &&
                  rc_ok == Q4_OK && nans == 0 && cosv >= 0.999);
        printf("[V21 ] %-26s pre=%d ok=%d cos=%.7f %s\n",
               "MOE_EXPERT_PREEMPT_RESUME", rc_pre, rc_ok, cosv, ok ? "PASS" : "FAIL");
        if (!ok) fails++;

        free(slab); free(scr); free(w_f); free(y_run); free(y_ref); free(x);
    }

    return fails;
}

/* =========================================================================
 * Test 10: v2.1 Shared Kernels (#1393)
 *   - Native head_dim=64 VTCM-resident SageAttention & FP16 FlashAttention
 *     (LTX-Video-2B 32x64 S=3510 VTCM planner + Waraqa 6x64 + Cross + Causal GQA)
 *   - Native W4_G64 TILE32 in 64x64 U8xS8 HMX (single + multi-out + A/B vs W4A16)
 *   - L1D-fused gelu_approx epilogue across W4_G64, Q8_ROW, FP8_E4M3, & BF16
 * ========================================================================= */

static int run_one_hd64_attn_case(q4_img_session_t *sess, const char *label,
                                  uint32_t mode, uint32_t n_q, uint32_t n_kv,
                                  uint32_t nh, uint32_t nkv_h, int use_sage,
                                  int use_mask, uint32_t extra_o_stride) {
    const uint32_t D        = 64u;
    const uint32_t o_stride = nh * D + extra_o_stride;
    const uint32_t canary_u = 0xCAFE2164u;
    float *Q     = (float *)memalign(128u, (size_t)n_q  * nh    * D * sizeof(float));
    float *K     = (float *)memalign(128u, (size_t)n_kv * nkv_h * D * sizeof(float));
    float *V     = (float *)memalign(128u, (size_t)n_kv * nkv_h * D * sizeof(float));
    float *O_ref = (float *)memalign(128u, (size_t)(n_q + 1u) * o_stride * sizeof(float));
    float *O_hmx = (float *)memalign(128u, (size_t)(n_q + 1u) * o_stride * sizeof(float));
    uint8_t *km  = use_mask ? (uint8_t *)memalign(128u, n_kv) : NULL;

    for (size_t i = 0u; i < (size_t)n_q  * nh    * D; i++) Q[i] = rng_f32(-1.2f, 1.2f);
    for (size_t i = 0u; i < (size_t)n_kv * nkv_h * D; i++) {
        /* Add non-zero channel bias on K to verify Sage K-centering works at hd=64! */
        K[i] = rng_f32(-1.2f, 1.2f) + 0.75f * ((float)(i & 7u) - 3.5f);
        V[i] = rng_f32(-1.2f, 1.2f);
    }
    if (km) {
        uint32_t n_valid = (n_kv > 13u) ? (n_kv - 13u) : (n_kv / 2u + 1u);
        for (uint32_t i = 0u; i < n_kv; i++) km[i] = (i < n_valid) ? 1u : 0u;
    }
    for (size_t i = 0u; i < (size_t)(n_q + 1u) * o_stride; i++) {
        memcpy(&O_ref[i], &canary_u, 4u);
        memcpy(&O_hmx[i], &canary_u, 4u);
    }

    q4_img_attn_params_t ap;
    memset(&ap, 0, sizeof(ap));
    ap.q_va          = (uint64_t)(uintptr_t)Q;
    ap.k_va          = (uint64_t)(uintptr_t)K;
    ap.v_va          = (uint64_t)(uintptr_t)V;
    ap.n_q           = n_q;
    ap.n_kv          = n_kv;
    ap.n_heads       = nh;
    ap.n_kv_heads    = nkv_h;
    ap.head_dim      = D;
    ap.mode          = mode;
    ap.causal_offset = 0;
    ap.attn_scale    = 1.0f / sqrtf((float)D);

    ap.o_va  = (uint64_t)(uintptr_t)O_ref;
    ap.flags = Q4_IMG_OP_FLAG_REF_C;
    int rc_ref = q4_img_attn_run_ex(sess, &ap, km, o_stride);

    ap.o_va  = (uint64_t)(uintptr_t)O_hmx;
    ap.flags = use_sage ? IMG_ATTN_FLAG_SAGE_INT8_QK : 0u;
    g_sim_emu_cyc = 0ULL;
    unsigned long long c0 = hexagon_sim_read_pcycles();
    int rc_hmx = q4_img_attn_run_ex(sess, &ap, km, o_stride);
    unsigned long long cyc_hmx = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

    /* Compare active [n_q, nh*D] region and check trailing stride + guard row for OOB */
    double dot = 0.0, na = 0.0, nb = 0.0;
    float merr = 0.0f;
    int nans = 0, oob = 0;
    const uint32_t active_w = nh * D;
    for (uint32_t q = 0u; q < n_q; q++) {
        for (uint32_t c = 0u; c < active_w; c++) {
            float a = O_hmx[(size_t)q * o_stride + c];
            float b = O_ref[(size_t)q * o_stride + c];
            if (!isfinite(a) || !isfinite(b)) { nans++; continue; }
            dot += (double)a * (double)b;
            na  += (double)a * (double)a;
            nb  += (double)b * (double)b;
            float e = fabsf(a - b);
            if (e > merr) merr = e;
        }
        for (uint32_t c = active_w; c < o_stride; c++) {
            uint32_t v = 0u;
            memcpy(&v, &O_hmx[(size_t)q * o_stride + c], 4u);
            if (v != canary_u) oob++;
        }
    }
    for (uint32_t c = 0u; c < o_stride; c++) {
        uint32_t v = 0u;
        memcpy(&v, &O_hmx[(size_t)n_q * o_stride + c], 4u);
        if (v != canary_u) oob++;
    }
    double cosv = (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
    const double cos_min = use_sage ? 0.999 : 0.9995;
    int ok = (rc_ref == Q4_OK && rc_hmx == Q4_OK && nans == 0 && oob == 0 && cosv >= cos_min);
    printf("[V21-2] %-25s Q=%-3lu KV=%-3lu H=%lu/%lu sage=%d cos=%.7f max=%.2e oob=%d HMX=%llu cyc %s\n",
           label, (unsigned long)n_q, (unsigned long)n_kv, (unsigned long)nh, (unsigned long)nkv_h,
           use_sage, cosv, merr, oob, cyc_hmx, ok ? "PASS" : "FAIL");

    free(km); free(O_hmx); free(O_ref); free(V); free(K); free(Q);
    return ok ? 0 : 1;
}

static int test_v21_shared_kernels(q4_img_session_t *sess) {
    int fails = 0;

    /* 10a. #894 4 MiB TLB + VTCM budget fuzz for head_dim=64 SageAttention (LTX-Video S=3,510!) */
    {
        q4_img_attn_res_vtcm_t L;
        int tlb_bad = 0, ov_bad = 0, fit_bad = 0;
        size_t max_bytes_bg4 = 0u, max_bytes_bg8 = 0u;
        const size_t guard = Q4_IMG_VTCM_HMX_GUARD_BYTES;
        const size_t budget_8m = 8u * 1024u * 1024u;
        const uint32_t ltx_kblk = 55u; /* ceil(3510 / 64) */

        for (uint32_t it = 0u; it < 1024u; it++) {
            uint32_t rbase = 0x20000000u + ((rng_u32() & 0x00FFFFFFu) & ~127u);
            for (uint32_t bi = 0u; bi < 2u; bi++) {
                const uint32_t bg = (bi == 0u) ? 4u : 8u;
                if (!q4_img_attn_plan_vtcm_resident_hd64_g(&L, (uintptr_t)rbase,
                                                          budget_8m, ltx_kblk, bg, 1)) {
                    fit_bad++;
                    continue;
                }
                if (bg == 4u && L.total_bytes > max_bytes_bg4) max_bytes_bg4 = L.total_bytes;
                if (bg == 8u && L.total_bytes > max_bytes_bg8) max_bytes_bg8 = L.total_bytes;

                /* Check every HMX section for #894 4 MiB page crossing (+8 KiB tail guard) */
                struct { size_t off; size_t sz; } secs[3u + 2u * Q4_IMG_ATTN_MAX_BATCH_G * 3u +
                                                       3u * Q4_IMG_ATTN_MAX_RES_BLKS];
                uint32_t ns = 0u;
                secs[ns].off = L.off_q_crot;  secs[ns].sz = 4096u; ns++;
                secs[ns].off = L.off_bias_id; secs[ns].sz = 2048u; ns++;
                for (uint32_t s = 0u; s < 2u; s++) {
                    for (uint32_t gi = 0u; gi < bg; gi++) {
                        secs[ns].off = L.off_s_crot[s][gi]; secs[ns].sz = 8192u; ns++;
                        secs[ns].off = L.off_p_crot[s][gi]; secs[ns].sz = 8192u; ns++;
                        secs[ns].off = L.off_o_crot[s][gi]; secs[ns].sz = 8192u; ns++;
                    }
                }
                for (uint32_t b = 0u; b < ltx_kblk; b++) {
                    secs[ns].off = L.off_k_blk[b]; secs[ns].sz = 4096u; ns++;
                    secs[ns].off = L.off_v_blk[b]; secs[ns].sz = 8192u; ns++;
                    secs[ns].off = L.off_b_blk[b]; secs[ns].sz = 2048u; ns++;
                }
                for (uint32_t i = 0u; i < ns; i++) {
                    uintptr_t s0 = (uintptr_t)rbase + (uintptr_t)secs[i].off;
                    uintptr_t s1 = s0 + (uintptr_t)secs[i].sz + (uintptr_t)guard - 1u;
                    if ((s0 >> 22) != (s1 >> 22)) tlb_bad++;
                    if (i + 1u < ns && secs[i].off + secs[i].sz > secs[i + 1u].off) {
                        /* Only check strictly monotonic order on sorted blocks below */
                    }
                }
                /* Verify pairwise non-overlap via monotonic section placement */
                if (L.off_q_crot + 4096u > L.off_s_crot[0][0]) ov_bad++;
                if (L.off_bias_id + 2048u > L.off_k_blk[0]) ov_bad++;
                for (uint32_t b = 0u; b + 1u < ltx_kblk; b++) {
                    if (L.off_k_blk[b] + 4096u > L.off_k_blk[b + 1u]) ov_bad++;
                    if (L.off_v_blk[b] + 8192u > L.off_v_blk[b + 1u]) ov_bad++;
                    if (L.off_b_blk[b] + 2048u > L.off_b_blk[b + 1u]) ov_bad++;
                }
                if (L.off_k_blk[ltx_kblk - 1u] + 4096u > L.off_v_blk[0]) ov_bad++;
                if (L.off_v_blk[ltx_kblk - 1u] + 8192u > L.off_b_blk[0]) ov_bad++;
            }
        }
        /* Also verify S=8,192 (n_kblk=128) fits comfortably inside 8 MiB VTCM */
        int ok_8k = q4_img_attn_plan_vtcm_resident_hd64_g(&L, 0x20000000u, budget_8m, 128u, 8u, 1);
        size_t bytes_8k = L.total_bytes;
        int ok = (tlb_bad == 0 && ov_bad == 0 && fit_bad == 0 &&
                  max_bytes_bg4 <= 1887436u && max_bytes_bg8 <= 1887436u &&
                  ok_8k == 1 && bytes_8k <= 2400000u);
        printf("[V21-2] %-25s LTX(S=3510) bg4=%.2fMiB bg8=%.2fMiB S8192=%.2fMiB tlb=%d ov=%d %s\n",
               "HD64_VTCM_LTX_PLAN_1024",
               (double)max_bytes_bg4 / 1048576.0, (double)max_bytes_bg8 / 1048576.0,
               (double)bytes_8k / 1048576.0, tlb_bad, ov_bad, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* 10b. Native head_dim=64 VTCM-resident SageAttention & FP16 FlashAttention parity tests */
    fails += run_one_hd64_attn_case(sess, "HD64_SAGE_WARAQA_6H",      Q4_IMG_ATTN_FULL,   144u, 144u, 6u, 6u, 1, 0,  0u);
    fails += run_one_hd64_attn_case(sess, "HD64_SAGE_CROSS_LTX_MASK", Q4_IMG_ATTN_FULL,   128u,  77u, 4u, 4u, 1, 1, 64u);
    fails += run_one_hd64_attn_case(sess, "HD64_SAGE_CAUSAL_GQA4",    Q4_IMG_ATTN_CAUSAL, 135u, 135u, 4u, 1u, 1, 0,  0u);
    fails += run_one_hd64_attn_case(sess, "HD64_FP16_FULL_MHA",       Q4_IMG_ATTN_FULL,    96u,  96u, 2u, 2u, 0, 0,  0u);

    /* 10c. Native W4_G64 TILE32 in 64x64 U8xS8 HMX: parity + A/B cycles vs W4A16 + multi-out */
    {
        const uint32_t M = 128u, N = 128u, K = 512u;
        const uint32_t canary_u = 0xCAFE2140u;
        const int8_t exp_bias = 7;
        const uint32_t n_tiles = N >> 5;
        const size_t tb = (size_t)17u * K;

        float *X     = (float *)memalign(128u, (size_t)M * K * sizeof(float));
        float *W0_f  = (float *)memalign(128u, (size_t)N * K * sizeof(float));
        float *W1_f  = (float *)memalign(128u, (size_t)N * K * sizeof(float));
        float *b0    = (float *)memalign(128u, (size_t)N * sizeof(float));
        float *b1    = (float *)memalign(128u, (size_t)N * sizeof(float));
        uint8_t *W0  = (uint8_t *)memalign(128u, (size_t)n_tiles * tb);
        uint8_t *W1  = (uint8_t *)memalign(128u, (size_t)n_tiles * tb);
        float *Y_ref = (float *)memalign(128u, (size_t)M * N * sizeof(float));
        float *Y_a8  = (float *)memalign(128u, (size_t)(M + 1u) * N * sizeof(float));
        float *Y_a16 = (float *)memalign(128u, (size_t)(M + 1u) * N * sizeof(float));
        float *Y_m0  = (float *)memalign(128u, (size_t)(M + 1u) * N * sizeof(float));
        float *Y_m1  = (float *)memalign(128u, (size_t)(M + 1u) * N * sizeof(float));
        float *Y_r1  = (float *)memalign(128u, (size_t)M * N * sizeof(float));

        const float inv_s = 1.0f / sqrtf((float)K);
        for (size_t i = 0u; i < (size_t)M * K; i++) X[i]    = rng_f32(-1.5f, 1.5f);
        for (size_t i = 0u; i < (size_t)N * K; i++) W0_f[i] = rng_f32(-inv_s, inv_s);
        for (size_t i = 0u; i < (size_t)N * K; i++) W1_f[i] = rng_f32(-inv_s, inv_s);
        for (uint32_t i = 0u; i < N; i++) { b0[i] = rng_f32(-0.5f, 0.5f); b1[i] = rng_f32(-0.5f, 0.5f); }
        pack_tile32_weights(Q4_QT_HVX_W4_G64, exp_bias, W0_f, N, K, W0);
        pack_tile32_weights(Q4_QT_HVX_W4_G64, exp_bias, W1_f, N, K, W1);
        for (uint32_t i = 0u; i < N; i++) {
            memcpy(&Y_a8[(size_t)M * N + i],  &canary_u, 4u);
            memcpy(&Y_a16[(size_t)M * N + i], &canary_u, 4u);
            memcpy(&Y_m0[(size_t)M * N + i],  &canary_u, 4u);
            memcpy(&Y_m1[(size_t)M * N + i],  &canary_u, 4u);
        }

        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w.base_va64      = (uint64_t)(uintptr_t)W0;
        gp.w.bias_va64      = (uint64_t)(uintptr_t)b0;
        gp.w.n_rows         = N;
        gp.w.k_cols         = K;
        gp.w.qtype          = Q4_QT_HVX_W4_G64;
        gp.w.layout_mode    = Q4_LAYOUT_HVX_TILE32;
        gp.w.scale_exp_bias = exp_bias;
        gp.w.flags          = Q4_IMG_TFLAG_FWHT64;
        gp.w.fwht_seed      = Q4_FWHT_SEED_CANONICAL;
        gp.x_va             = (uint64_t)(uintptr_t)X;
        gp.m_tokens         = M;
        gp.y_stride         = N;

        gp.y_va  = (uint64_t)(uintptr_t)Y_ref;
        gp.flags = Q4_IMG_OP_FLAG_REF_C;
        int rc_ref0 = q4_img_gemm_run(sess, &gp);

        /* W4A8 U8xS8 path */
        gp.y_va  = (uint64_t)(uintptr_t)Y_a8;
        gp.flags = 0u;
        g_sim_emu_cyc = 0ULL;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int rc_a8 = q4_img_gemm_run(sess, &gp);
        unsigned long long cyc_a8 = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

        /* W4A16 baseline (FP32_ACCUM_REQ forces W8A16 path) */
        gp.w.flags = Q4_IMG_TFLAG_FWHT64 | Q4_IMG_TFLAG_FP32_ACCUM_REQ;
        gp.y_va    = (uint64_t)(uintptr_t)Y_a16;
        g_sim_emu_cyc = 0ULL;
        c0 = hexagon_sim_read_pcycles();
        int rc_a16 = q4_img_gemm_run(sess, &gp);
        unsigned long long cyc_a16 = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

        double cos_a8 = 0.0; float merr_a8 = 0.0f; int nan_a8 = 0, oob_a8 = 0;
        compute_metrics(Y_a8, Y_ref, (size_t)M * N, &cos_a8, &merr_a8, &nan_a8);
        for (uint32_t i = 0u; i < N; i++) {
            uint32_t v = 0u; memcpy(&v, &Y_a8[(size_t)M * N + i], 4u);
            if (v != canary_u) oob_a8++;
        }
        int ok_a8 = (rc_ref0 == Q4_OK && rc_a8 == Q4_OK && rc_a16 == Q4_OK &&
                     nan_a8 == 0 && oob_a8 == 0 && cos_a8 >= 0.9995);
        printf("[V21-2] %-25s M=%-3lu N=%-3lu K=%-4lu cos=%.7f W4A8=%llu W4A16=%llu (%.2fx) %s\n",
               "W4_G64_W4A8_U8S8_LTX", (unsigned long)M, (unsigned long)N, (unsigned long)K,
               cos_a8, cyc_a8, cyc_a16, cyc_a8 ? ((double)cyc_a16 / (double)cyc_a8) : 0.0,
               ok_a8 ? "PASS" : "FAIL");
        if (!ok_a8) fails++;

        /* Multi-output W4_G64 sharing VTCM act_crot + FWHT-64 */
        gp.w.base_va64 = (uint64_t)(uintptr_t)W1;
        gp.w.bias_va64 = (uint64_t)(uintptr_t)b1;
        gp.w.flags     = Q4_IMG_TFLAG_FWHT64;
        gp.y_va        = (uint64_t)(uintptr_t)Y_r1;
        gp.flags       = Q4_IMG_OP_FLAG_REF_C;
        int rc_ref1 = q4_img_gemm_run(sess, &gp);

        q4_img_gemm_multi_out_t outs[2];
        memset(outs, 0, sizeof(outs));
        outs[0].w = gp.w; outs[0].w.base_va64 = (uint64_t)(uintptr_t)W0;
        outs[0].w.bias_va64 = (uint64_t)(uintptr_t)b0; outs[0].y = Y_m0; outs[0].y_stride = N;
        outs[1].w = gp.w; outs[1].w.base_va64 = (uint64_t)(uintptr_t)W1;
        outs[1].w.bias_va64 = (uint64_t)(uintptr_t)b1; outs[1].y = Y_m1; outs[1].y_stride = N;

        g_sim_emu_cyc = 0ULL;
        c0 = hexagon_sim_read_pcycles();
        int rc_mul = q4_img_gemm_run_multi(sess, X, M, outs, 2u, 0u);
        unsigned long long cyc_mul = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

        double c_m0 = 0.0, c_m1 = 0.0; float e_m0 = 0.0f, e_m1 = 0.0f;
        int n_m0 = 0, n_m1 = 0, oob_m = 0;
        compute_metrics(Y_m0, Y_ref, (size_t)M * N, &c_m0, &e_m0, &n_m0);
        compute_metrics(Y_m1, Y_r1,  (size_t)M * N, &c_m1, &e_m1, &n_m1);
        for (uint32_t i = 0u; i < N; i++) {
            uint32_t v0 = 0u, v1 = 0u;
            memcpy(&v0, &Y_m0[(size_t)M * N + i], 4u);
            memcpy(&v1, &Y_m1[(size_t)M * N + i], 4u);
            if (v0 != canary_u || v1 != canary_u) oob_m++;
        }
        int ok_m = (rc_ref1 == Q4_OK && rc_mul == Q4_OK && n_m0 == 0 && n_m1 == 0 &&
                    oob_m == 0 && c_m0 >= 0.9995 && c_m1 >= 0.9995);
        printf("[V21-2] %-25s n_outs=2 cos0=%.7f cos1=%.7f oob=%d HMX=%llu cyc %s\n",
               "W4_G64_W4A8_MULTI_QKV", c_m0, c_m1, oob_m, cyc_mul, ok_m ? "PASS" : "FAIL");
        if (!ok_m) fails++;

        free(Y_r1); free(Y_m1); free(Y_m0); free(Y_a16); free(Y_a8); free(Y_ref);
        free(W1); free(W0); free(b1); free(b0); free(W1_f); free(W0_f); free(X);
    }

    /* 10d. L1D-Fused gelu_approx epilogue across W4_G64, Q8_ROW, FP8_E4M3, & BF16 (+ tail + extremes) */
    {
        struct {
            const char *name;
            uint32_t    M, N, K;
            uint16_t    qtype;
            uint8_t     layout;
            uint32_t    tflags;
            int         extreme_bias;
        } cases[4] = {
            { "GELU_FUSED_W4A8_LTX",   128u, 128u, 512u, Q4_QT_HVX_W4_G64, Q4_LAYOUT_HVX_TILE32, Q4_IMG_TFLAG_FWHT64, 0 },
            { "GELU_FUSED_Q8ROW_WRQ",  128u, 128u, 384u, Q4_QT_HVX_Q8_G64, Q4_LAYOUT_ROW_MAJOR,  0u,                  1 },
            { "GELU_FUSED_FP8_M96",     96u, 128u, 512u, Q4_IMG_QT_FP8_E4M3, Q4_LAYOUT_ROW_MAJOR, 0u,                 0 },
            { "GELU_FUSED_BF16_TAIL",   64u,  96u, 256u, Q4_QT_BF16,        Q4_LAYOUT_ROW_MAJOR, 0u,                  0 },
        };
        const uint32_t canary_u = 0xCAFE216Eu;
        for (int ci = 0; ci < 4; ci++) {
            const uint32_t M = cases[ci].M, N = cases[ci].N, K = cases[ci].K;
            float *X     = (float *)memalign(128u, (size_t)M * K * sizeof(float));
            float *W_f   = (float *)memalign(128u, (size_t)N * K * sizeof(float));
            float *bias  = (float *)memalign(128u, (size_t)N * sizeof(float));
            float *Y_ref = (float *)memalign(128u, (size_t)M * N * sizeof(float));
            float *Y_hmx = (float *)memalign(128u, (size_t)(M + 1u) * N * sizeof(float));

            const float inv_s = 1.0f / sqrtf((float)K);
            for (size_t i = 0u; i < (size_t)M * K; i++) X[i]   = rng_f32(-2.0f, 2.0f);
            for (size_t i = 0u; i < (size_t)N * K; i++) W_f[i] = rng_f32(-inv_s, inv_s);
            for (uint32_t i = 0u; i < N; i++) {
                if (cases[ci].extreme_bias && i < 8u) {
                    const float ext[8] = { -50.0f, -15.0f, -5.0f, -0.5f, 0.0f, 0.5f, 15.0f, 50.0f };
                    bias[i] = ext[i];
                } else {
                    bias[i] = rng_f32(-1.5f, 1.5f);
                }
            }
            for (uint32_t i = 0u; i < N; i++) memcpy(&Y_hmx[(size_t)M * N + i], &canary_u, 4u);

            uint8_t *W_pack = NULL;
            int8_t exp_bias = 0;
            if (cases[ci].qtype == Q4_QT_BF16) {
                W_pack = (uint8_t *)memalign(128u, (size_t)N * K * 2u);
                uint16_t *wb = (uint16_t *)W_pack;
                for (size_t i = 0u; i < (size_t)N * K; i++) wb[i] = q4_f32_to_bf16_bits(W_f[i]);
            } else if (cases[ci].qtype == Q4_IMG_QT_FP8_E4M3) {
                W_pack = pack_fp8_e4m3_weights(W_f, N, K, 0u);
            } else if (cases[ci].qtype == Q4_QT_HVX_Q8_G64 && cases[ci].layout == Q4_LAYOUT_ROW_MAJOR) {
                const size_t sc_off = ((size_t)N * K + 127u) & ~(size_t)127u;
                W_pack = (uint8_t *)memalign(128u, sc_off + (size_t)N * sizeof(float));
                int8_t *qw = (int8_t *)W_pack;
                float  *sc = (float *)(W_pack + sc_off);
                for (uint32_t n = 0u; n < N; n++) {
                    float amax = 0.0f;
                    for (uint32_t k = 0u; k < K; k++) {
                        float a = fabsf(W_f[(size_t)n * K + k]);
                        if (a > amax) amax = a;
                    }
                    float s = (amax > 1.0e-12f) ? (amax / 127.0f) : 1.0f;
                    float inv = 1.0f / s;
                    sc[n] = s;
                    for (uint32_t k = 0u; k < K; k++) {
                        int v = (int)lrintf(W_f[(size_t)n * K + k] * inv);
                        if (v > 127) v = 127;
                        if (v < -127) v = -127;
                        qw[(size_t)n * K + k] = (int8_t)v;
                    }
                }
            } else {
                exp_bias = 7;
                const uint32_t n_tiles = (N + 31u) >> 5;
                W_pack = (uint8_t *)memalign(128u, (size_t)n_tiles * (size_t)17u * K);
                pack_tile32_weights(Q4_QT_HVX_W4_G64, exp_bias, W_f, N, K, W_pack);
            }

            q4_img_gemm_params_t gp;
            memset(&gp, 0, sizeof(gp));
            gp.w.base_va64      = (uint64_t)(uintptr_t)W_pack;
            gp.w.bias_va64      = (uint64_t)(uintptr_t)bias;
            gp.w.n_rows         = N;
            gp.w.k_cols         = K;
            gp.w.qtype          = cases[ci].qtype;
            gp.w.layout_mode    = cases[ci].layout;
            gp.w.scale_exp_bias = exp_bias;
            gp.w.flags          = cases[ci].tflags;
            gp.w.fwht_seed      = (cases[ci].tflags & Q4_IMG_TFLAG_FWHT64) ? Q4_FWHT_SEED_CANONICAL : 0u;
            gp.x_va             = (uint64_t)(uintptr_t)X;
            gp.m_tokens         = M;
            gp.y_stride         = N;

            gp.y_va  = (uint64_t)(uintptr_t)Y_ref;
            gp.flags = Q4_IMG_OP_FLAG_REF_C | Q4_IMG_OP_FLAG_GELU_APPROX;
            int rc_ref = q4_img_gemm_run(sess, &gp);

            gp.y_va  = (uint64_t)(uintptr_t)Y_hmx;
            gp.flags = 0u;
            g_sim_emu_cyc = 0ULL;
            unsigned long long c0 = hexagon_sim_read_pcycles();
            int rc_hmx = q4_img_gemm_run_gelu(sess, &gp);
            unsigned long long cyc_hmx = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

            double cosv = 0.0; float merr = 0.0f; int nans = 0, oob = 0;
            compute_metrics(Y_hmx, Y_ref, (size_t)M * N, &cosv, &merr, &nans);
            for (uint32_t i = 0u; i < N; i++) {
                uint32_t v = 0u; memcpy(&v, &Y_hmx[(size_t)M * N + i], 4u);
                if (v != canary_u) oob++;
            }
            int ok = (rc_ref == Q4_OK && rc_hmx == Q4_OK && nans == 0 && oob == 0 && cosv >= 0.9995);
            printf("[V21-2] %-25s M=%-3lu N=%-3lu K=%-3lu cos=%.7f max=%.2e oob=%d HMX=%llu cyc %s\n",
                   cases[ci].name, (unsigned long)M, (unsigned long)N, (unsigned long)K,
                   cosv, merr, oob, cyc_hmx, ok ? "PASS" : "FAIL");
            if (!ok) fails++;

            free(W_pack); free(Y_hmx); free(Y_ref); free(bias); free(W_f); free(X);
        }
    }

    return fails;
}

/* =========================================================================
 * Test 11: [V21-OCR] Hybrid Hexagon v81/v79 HMX Waraqa v1 Arabic OCR Reader
 *          (8-conv Q8 stem + 6L Q8 Pre-LN Transformer + CTC head, 1T & 4T!)
 * ========================================================================= */

typedef struct {
    int8_t *q;
    float  *sc;
    float  *bias;
} ocr_q8_mat_t;

static int ocr_make_q8_mat(ocr_q8_mat_t *m, q4_img_weight_ref_t *wref, uint64_t *sc_va_out,
                           uint32_t N, uint32_t K, float scale_range) {
    memset(m, 0, sizeof(*m));
    m->q    = (int8_t *)memalign(128u, (size_t)N * K);
    m->sc   = (float  *)memalign(128u, (size_t)N * sizeof(float));
    m->bias = (float  *)memalign(128u, (size_t)N * sizeof(float));
    if (!m->q || !m->sc || !m->bias) return 0;

    for (uint32_t n = 0u; n < N; n++) {
        const float row_s = scale_range * rng_f32(0.75f, 1.25f) / 127.0f;
        m->sc[n]   = row_s;
        m->bias[n] = rng_f32(-0.12f, 0.12f);
        int8_t *qr = m->q + (size_t)n * K;
        uint32_t k = 0u;
        for (; k + 3u < K; k += 4u) {
            uint32_t r = rng_u32();
            int8_t q0 = (int8_t)(r & 0xFFu);        if (q0 == -128) q0 = -127;
            int8_t q1 = (int8_t)((r >> 8) & 0xFFu); if (q1 == -128) q1 = -127;
            int8_t q2 = (int8_t)((r >> 16)& 0xFFu); if (q2 == -128) q2 = -127;
            int8_t q3 = (int8_t)((r >> 24)& 0xFFu); if (q3 == -128) q3 = -127;
            qr[k + 0u] = q0; qr[k + 1u] = q1; qr[k + 2u] = q2; qr[k + 3u] = q3;
        }
        for (; k < K; k++) {
            int8_t qv = (int8_t)(rng_u32() >> 24);
            if (qv == -128) qv = -127;
            qr[k] = qv;
        }
    }
    if (wref) {
        memset(wref, 0, sizeof(*wref));
        wref->base_va64   = (uint64_t)(uintptr_t)m->q;
        wref->bias_va64   = (uint64_t)(uintptr_t)m->bias;
        wref->n_rows      = N;
        wref->k_cols      = K;
        wref->qtype       = Q4_QT_HVX_Q8_G64;
        wref->layout_mode = Q4_LAYOUT_ROW_MAJOR;
    }
    if (sc_va_out) *sc_va_out = (uint64_t)(uintptr_t)m->sc;
    return 1;
}

static void ocr_free_q8_mat(ocr_q8_mat_t *m) {
    free(m->bias);
    free(m->sc);
    free(m->q);
    memset(m, 0, sizeof(*m));
}

typedef struct {
    float       *stem0_w;
    float       *stem0_b;
    ocr_q8_mat_t stem_q[8]; /* [1..7] */
    ocr_q8_mat_t proj;
    float       *pos_w;
    float       *pos_b;
    q4_img_ocr_enc_layer_t *layers;
    float       *ln1_w[6], *ln1_b[6], *ln2_w[6], *ln2_b[6];
    ocr_q8_mat_t in_proj[6], out_proj[6], lin1[6], lin2[6];
    float       *norm_w, *norm_b;
    ocr_q8_mat_t head;
    uint32_t     n_layers;
    uint32_t     d_model;
    uint32_t     ffn_dim;
    uint32_t     n_classes;
} ocr_synth_model_t;

static void ocr_free_synth_model(ocr_synth_model_t *M) {
    free(M->stem0_w); free(M->stem0_b);
    for (uint32_t i = 1u; i < 8u; i++) ocr_free_q8_mat(&M->stem_q[i]);
    ocr_free_q8_mat(&M->proj);
    free(M->pos_w); free(M->pos_b);
    for (uint32_t l = 0u; l < M->n_layers; l++) {
        free(M->ln1_w[l]); free(M->ln1_b[l]);
        free(M->ln2_w[l]); free(M->ln2_b[l]);
        ocr_free_q8_mat(&M->in_proj[l]);
        ocr_free_q8_mat(&M->out_proj[l]);
        ocr_free_q8_mat(&M->lin1[l]);
        ocr_free_q8_mat(&M->lin2[l]);
    }
    free(M->layers);
    free(M->norm_w); free(M->norm_b);
    ocr_free_q8_mat(&M->head);
    memset(M, 0, sizeof(*M));
}

static int ocr_build_synth_model_cfg(ocr_synth_model_t *M, q4_img_ocr_reader_params_t *p_out,
                                     uint32_t H_cfg, uint32_t D, uint32_t n_heads,
                                     uint32_t FFN, uint32_t NL, uint32_t NC) {
    static const uint32_t sc[8] = { 32u, 64u, 96u, 96u, 96u, 128u, 128u, 128u };
    const uint32_t FDIM = sc[7] * (H_cfg >> 3);
    memset(M, 0, sizeof(*M));
    memset(p_out, 0, sizeof(*p_out));
    M->n_layers  = NL;
    M->d_model   = D;
    M->ffn_dim   = FFN;
    M->n_classes = NC;

    /* Stem conv 0 (FP32 1->32) */
    M->stem0_w = (float *)memalign(128u, (size_t)sc[0] * 9u * sizeof(float));
    M->stem0_b = (float *)memalign(128u, (size_t)sc[0] * sizeof(float));
    if (!M->stem0_w || !M->stem0_b) goto fail;
    for (uint32_t i = 0u; i < sc[0] * 9u; i++) M->stem0_w[i] = rng_f32(-0.35f, 0.35f);
    for (uint32_t i = 0u; i < sc[0];      i++) M->stem0_b[i] = rng_f32(-0.10f, 0.10f);
    p_out->stem_w_va[0] = (uint64_t)(uintptr_t)M->stem0_w;
    p_out->stem_b_va[0] = (uint64_t)(uintptr_t)M->stem0_b;

    /* Stem convs 1..7 (Q8_ROW separate scales, Kaiming scale 1/sqrt(C_in * 9)) */
    for (uint32_t i = 1u; i < 8u; i++) {
        const uint32_t k = sc[i - 1u] * 9u;
        const float sr = 1.4f / sqrtf((float)k);
        if (!ocr_make_q8_mat(&M->stem_q[i], NULL, NULL, sc[i], k, sr)) goto fail;
        p_out->stem_w_va[i]  = (uint64_t)(uintptr_t)M->stem_q[i].q;
        p_out->stem_sc_va[i] = (uint64_t)(uintptr_t)M->stem_q[i].sc;
        p_out->stem_b_va[i]  = (uint64_t)(uintptr_t)M->stem_q[i].bias;
    }

    /* Linear proj [D, FDIM] + DW Conv1d pos [D, 9] */
    if (!ocr_make_q8_mat(&M->proj, &p_out->w_proj, &p_out->proj_sc_va, D, FDIM,
                         1.2f / sqrtf((float)FDIM))) goto fail;
    M->pos_w = (float *)memalign(128u, (size_t)D * 9u * sizeof(float));
    M->pos_b = (float *)memalign(128u, (size_t)D * sizeof(float));
    if (!M->pos_w || !M->pos_b) goto fail;
    for (uint32_t i = 0u; i < D * 9u; i++) M->pos_w[i] = rng_f32(-0.20f, 0.20f);
    for (uint32_t i = 0u; i < D;      i++) M->pos_b[i] = rng_f32(-0.08f, 0.08f);
    p_out->pos_w_va = (uint64_t)(uintptr_t)M->pos_w;
    p_out->pos_b_va = (uint64_t)(uintptr_t)M->pos_b;

    /* NL-Layer Pre-LN Transformer [D, FFN, n_heads, hd=D/n_heads] */
    M->layers = (q4_img_ocr_enc_layer_t *)memalign(128u, (size_t)NL * sizeof(q4_img_ocr_enc_layer_t));
    if (!M->layers) goto fail;
    memset(M->layers, 0, (size_t)NL * sizeof(q4_img_ocr_enc_layer_t));
    for (uint32_t l = 0u; l < NL; l++) {
        M->ln1_w[l] = (float *)memalign(128u, (size_t)D * sizeof(float));
        M->ln1_b[l] = (float *)memalign(128u, (size_t)D * sizeof(float));
        M->ln2_w[l] = (float *)memalign(128u, (size_t)D * sizeof(float));
        M->ln2_b[l] = (float *)memalign(128u, (size_t)D * sizeof(float));
        if (!M->ln1_w[l] || !M->ln1_b[l] || !M->ln2_w[l] || !M->ln2_b[l]) goto fail;
        for (uint32_t d = 0u; d < D; d++) {
            M->ln1_w[l][d] = rng_f32(0.85f, 1.15f);
            M->ln1_b[l][d] = rng_f32(-0.08f, 0.08f);
            M->ln2_w[l][d] = rng_f32(0.85f, 1.15f);
            M->ln2_b[l][d] = rng_f32(-0.08f, 0.08f);
        }
        q4_img_ocr_enc_layer_t *el = &M->layers[l];
        el->norm1_w_va = (uint64_t)(uintptr_t)M->ln1_w[l];
        el->norm1_b_va = (uint64_t)(uintptr_t)M->ln1_b[l];
        el->norm2_w_va = (uint64_t)(uintptr_t)M->ln2_w[l];
        el->norm2_b_va = (uint64_t)(uintptr_t)M->ln2_b[l];
        if (!ocr_make_q8_mat(&M->in_proj[l],  &el->w_in_proj,  &el->in_proj_sc_va,
                             3u * D, D, 1.0f / sqrtf((float)D))) goto fail;
        if (!ocr_make_q8_mat(&M->out_proj[l], &el->w_out_proj, &el->out_proj_sc_va,
                             D, D, 0.7f / sqrtf((float)D))) goto fail;
        if (!ocr_make_q8_mat(&M->lin1[l],     &el->w_lin1,     &el->lin1_sc_va,
                             FFN, D, 1.0f / sqrtf((float)D))) goto fail;
        if (!ocr_make_q8_mat(&M->lin2[l],     &el->w_lin2,     &el->lin2_sc_va,
                             D, FFN, 0.7f / sqrtf((float)FFN))) goto fail;
    }
    p_out->layers_va = (uint64_t)(uintptr_t)M->layers;

    /* Final LayerNorm + CTC Head [NC, D] (non-mult-of-64 N tail check!) */
    M->norm_w = (float *)memalign(128u, (size_t)D * sizeof(float));
    M->norm_b = (float *)memalign(128u, (size_t)D * sizeof(float));
    if (!M->norm_w || !M->norm_b) goto fail;
    for (uint32_t d = 0u; d < D; d++) {
        M->norm_w[d] = rng_f32(0.85f, 1.15f);
        M->norm_b[d] = rng_f32(-0.08f, 0.08f);
    }
    p_out->norm_w_va = (uint64_t)(uintptr_t)M->norm_w;
    p_out->norm_b_va = (uint64_t)(uintptr_t)M->norm_b;
    if (!ocr_make_q8_mat(&M->head, &p_out->w_head, &p_out->head_sc_va, NC, D,
                         1.2f / sqrtf((float)D))) goto fail;

    p_out->d_model   = D;
    p_out->n_heads   = n_heads;
    p_out->n_layers  = NL;
    p_out->ffn_dim   = FFN;
    p_out->n_classes = NC;
    p_out->ln_eps    = 1.0e-5f;
    return 1;

fail:
    ocr_free_synth_model(M);
    return 0;
}

static int test_v21_ocr_reader(q4_img_session_t *sess) {
    int fails = 0;
    const uint32_t canary_u = 0xCAFE0C81u;

    /* 11a + 11b: Full 8-conv stem ({32,64,96,96,96,128,128,128}) + proj + pos +
     * 6L Pre-LN Transformer (hd=64) + CTC head (NC=122) E2E parity vs exact erf-GELU REF_C
     * on BOTH 1T FP16 FlashAttn and 4T VTCM SageAttention! */
    {
        ocr_synth_model_t smod;
        q4_img_ocr_reader_params_t p;
        const uint32_t B = 2u, H = 16u, W_pad = 16u, T = W_pad >> 2, BT = B * T;
        const uint32_t NC = 122u;
        if (!ocr_build_synth_model_cfg(&smod, &p, H, 256u, 4u, 512u, 6u, NC)) {
            printf("[V21-OCR] PARITY_MODEL_ALLOC FAIL\n");
            return 1;
        }
        const size_t scr_b = q4_img_ocr_reader_scratch_bytes(B, H, W_pad, smod.d_model, smod.ffn_dim, NULL);

        float    *ink     = (float    *)memalign(128u, (size_t)B * H * W_pad * sizeof(float));
        uint32_t *vlens   = (uint32_t *)memalign(128u, (size_t)B * sizeof(uint32_t));
        uint8_t  *scr     = (uint8_t  *)memalign(128u, scr_b);
        float    *log_ref = (float    *)memalign(128u, (size_t)BT * NC * sizeof(float));
        float    *log_1t  = (float    *)memalign(128u, (size_t)(BT + 1u) * NC * sizeof(float));
        float    *log_4t  = (float    *)memalign(128u, (size_t)(BT + 1u) * NC * sizeof(float));

        for (size_t i = 0u; i < (size_t)B * H * W_pad; i++) ink[i] = rng_f32(0.0f, 1.0f);
        vlens[0] = 3u;
        vlens[1] = 4u;
        for (uint32_t c = 0u; c < NC; c++) {
            memcpy(&log_1t[(size_t)BT * NC + c], &canary_u, 4u);
            memcpy(&log_4t[(size_t)BT * NC + c], &canary_u, 4u);
        }

        p.ink_va        = (uint64_t)(uintptr_t)ink;
        p.valid_lens_va = (uint64_t)(uintptr_t)vlens;
        p.scratch_va    = (uint64_t)(uintptr_t)scr;
        p.scratch_bytes = (uint64_t)scr_b;
        p.batch_lines   = B;
        p.line_height   = H;
        p.w_pad         = W_pad;

        /* 11a. 1T Hybrid HMX + FP16 hd=64 FlashAttention */
        p.logits_va = (uint64_t)(uintptr_t)log_1t;
        p.flags     = 0u;
        g_sim_emu_cyc = 0ULL;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int rc_1t = q4_img_ocr_reader_run(sess, &p);
        unsigned long long cyc_1t = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

        /* Spin up real 4T hexagon-sim HVX pool (T0..T3)! */
        int rc_pool = sim_pool_start_mt(sess, 4u);
        if (rc_pool != Q4_OK) {
            printf("[V21-OCR] 4T_POOL_START FAIL (rc=%d)\n", rc_pool);
            fails++;
        } else {
            /* Exact FP32 erf-GELU C reference */
            p.logits_va = (uint64_t)(uintptr_t)log_ref;
            p.flags     = Q4_IMG_OP_FLAG_REF_C;
            int rc_ref = q4_img_ocr_reader_run(sess, &p);

            double cos_1t = 0.0; float merr_1t = 0.0f; int nan_1t = 0, oob_1t = 0;
            compute_metrics(log_1t, log_ref, (size_t)BT * NC, &cos_1t, &merr_1t, &nan_1t);
            for (uint32_t c = 0u; c < NC; c++) {
                uint32_t v = 0u; memcpy(&v, &log_1t[(size_t)BT * NC + c], 4u);
                if (v != canary_u) oob_1t++;
            }
            int ok_1t = (rc_ref == Q4_OK && rc_1t == Q4_OK && nan_1t == 0 && oob_1t == 0 && cos_1t >= 0.999);
            printf("[V21-OCR] %-23s 8C+6L B=%lu H=%lu W=%lu 1T cos=%.7f max=%.2e oob=%d cyc=%llu %s\n",
                   "OCR_E2E_1T_FP16", (unsigned long)B, (unsigned long)H, (unsigned long)W_pad,
                   cos_1t, merr_1t, oob_1t, cyc_1t, ok_1t ? "PASS" : "FAIL");
            if (!ok_1t) fails++;

            /* 11b. 4T Hybrid HMX + native hd=64 VTCM-resident SageAttention */
            p.logits_va = (uint64_t)(uintptr_t)log_4t;
            p.flags     = Q4_IMG_OP_FLAG_SAGE_INT8_QK;
            g_sim_emu_cyc = 0ULL;
            c0 = hexagon_sim_read_pcycles();
            int rc_4t = q4_img_ocr_reader_run(sess, &p);
            unsigned long long cyc_4t = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

            double cos_4t = 0.0; float merr_4t = 0.0f; int nan_4t = 0, oob_4t = 0;
            compute_metrics(log_4t, log_ref, (size_t)BT * NC, &cos_4t, &merr_4t, &nan_4t);
            for (uint32_t c = 0u; c < NC; c++) {
                uint32_t v = 0u; memcpy(&v, &log_4t[(size_t)BT * NC + c], 4u);
                if (v != canary_u) oob_4t++;
            }
            int ok_4t = (rc_4t == Q4_OK && nan_4t == 0 && oob_4t == 0 && cos_4t >= 0.999);
            printf("[V21-OCR] %-23s 8C+6L B=%lu H=%lu W=%lu 4T cos=%.7f max=%.2e oob=%d cyc=%llu (%.2fx) %s\n",
                   "OCR_E2E_4T_SAGE", (unsigned long)B, (unsigned long)H, (unsigned long)W_pad,
                   cos_4t, merr_4t, oob_4t, cyc_4t, cyc_4t ? ((double)cyc_1t / (double)cyc_4t) : 0.0,
                   ok_4t ? "PASS" : "FAIL");
            if (!ok_4t) fails++;
        }

        free(log_4t); free(log_1t); free(log_ref); free(scr); free(vlens); free(ink);
        ocr_free_synth_model(&smod);
    }

    /* Full Canonical Waraqa v1 Reader [H=64, 8C {32..128}, fdim=1024, 6L D=384, FFN=1536, 6x64, NC=122] */
    ocr_synth_model_t model;
    q4_img_ocr_reader_params_t base_p;
    if (!ocr_build_synth_model_cfg(&model, &base_p, 64u, 384u, 6u, 1536u, 6u, 122u)) {
        printf("[V21-OCR] CANON_MODEL_ALLOC FAIL\n");
        sim_pool_stop_mt(sess);
        return fails + 1;
    }

    /* 11c: Canonical Waraqa [D=384, FFN=1536, 6L, 6x64, NC=122] Transformer REF_C parity +
     * Preemption (mid-stem & mid-Transformer) + VTCM yield/resume recovery on 4T! */
    if (sess->pool_active) {
        const uint32_t B = 2u, H = 64u, W_pad = 32u, T = W_pad >> 2, BT = B * T;
        const uint32_t NC = model.n_classes;
        const size_t scr_b = q4_img_ocr_reader_scratch_bytes(B, H, W_pad, model.d_model, model.ffn_dim, NULL);

        float    *ink     = (float    *)memalign(128u, (size_t)B * H * W_pad * sizeof(float));
        float    *feat    = (float    *)memalign(128u, (size_t)BT * 1024u * sizeof(float));
        uint32_t *vlens   = (uint32_t *)memalign(128u, (size_t)B * sizeof(uint32_t));
        uint8_t  *scr     = (uint8_t  *)memalign(128u, scr_b);
        float    *log_ref = (float    *)memalign(128u, (size_t)BT * NC * sizeof(float));
        float    *log_4t  = (float    *)memalign(128u, (size_t)(BT + 1u) * NC * sizeof(float));
        float    *log_e2e = (float    *)memalign(128u, (size_t)(BT + 1u) * NC * sizeof(float));
        for (size_t i = 0u; i < (size_t)B * H * W_pad; i++) ink[i]  = rng_f32(0.0f, 1.0f);
        for (size_t i = 0u; i < (size_t)BT * 1024u;    i++) feat[i] = rng_f32(-0.5f, 0.5f);
        vlens[0] = 6u; vlens[1] = 8u;
        for (uint32_t c = 0u; c < NC; c++) {
            memcpy(&log_4t[(size_t)BT * NC + c],  &canary_u, 4u);
            memcpy(&log_e2e[(size_t)BT * NC + c], &canary_u, 4u);
        }

        q4_img_ocr_reader_params_t p = base_p;
        p.ink_va        = (uint64_t)(uintptr_t)feat;
        p.valid_lens_va = (uint64_t)(uintptr_t)vlens;
        p.scratch_va    = (uint64_t)(uintptr_t)scr;
        p.scratch_bytes = (uint64_t)scr_b;
        p.batch_lines   = B;
        p.line_height   = H;
        p.w_pad         = W_pad;

        /* Canonical 6L [D=384, FFN=1536, 6x64] proj+pos+Transformer+head vs exact erf-GELU REF_C */
        p.logits_va = (uint64_t)(uintptr_t)log_ref;
        p.flags     = Q4_IMG_OP_FLAG_REF_C | Q4_IMG_OCR_FLAG_SKIP_STEM;
        int rc_ref = q4_img_ocr_reader_run(sess, &p);

        p.logits_va = (uint64_t)(uintptr_t)log_4t;
        p.flags     = Q4_IMG_OP_FLAG_SAGE_INT8_QK | Q4_IMG_OCR_FLAG_SKIP_STEM;
        int rc_tr = q4_img_ocr_reader_run(sess, &p);

        double cos_tr = 0.0; float merr_tr = 0.0f; int nan_tr = 0, oob_tr = 0;
        compute_metrics(log_4t, log_ref, (size_t)BT * NC, &cos_tr, &merr_tr, &nan_tr);
        for (uint32_t c = 0u; c < NC; c++) {
            uint32_t v = 0u; memcpy(&v, &log_4t[(size_t)BT * NC + c], 4u);
            if (v != canary_u) oob_tr++;
        }
        int ok_tr = (rc_ref == Q4_OK && rc_tr == Q4_OK && nan_tr == 0 && oob_tr == 0 && cos_tr >= 0.999);
        printf("[V21-OCR] %-23s D=384 FFN=1536 6L B=%lu T=%lu 4T cos=%.7f max=%.2e oob=%d %s\n",
               "OCR_CANON_TR_4T_SAGE", (unsigned long)B, (unsigned long)T,
               cos_tr, merr_tr, oob_tr, ok_tr ? "PASS" : "FAIL");
        if (!ok_tr) fails++;

        /* Step-boundary preemption (mid-stem & mid-Transformer) + yield/resume on full canonical E2E */
        p.ink_va    = (uint64_t)(uintptr_t)ink;
        p.logits_va = (uint64_t)(uintptr_t)log_e2e;
        p.flags     = Q4_IMG_OP_FLAG_SAGE_INT8_QK;
        int rc_base = q4_img_ocr_reader_run(sess, &p);
        memcpy(log_ref, log_e2e, (size_t)BT * NC * sizeof(float));

        sess->yield_checks_seen   = 0u;
        sess->yield_trigger_after = 2u; /* aborts before stem line 1 */
        sess->preempt_flags       = 0u;
        int rc_p_stem = q4_img_ocr_reader_run(sess, &p);

        sess->yield_checks_seen   = 0u;
        sess->yield_trigger_after = 5u; /* aborts inside Transformer layers */
        sess->preempt_flags       = 0u;
        int rc_p_tr = q4_img_ocr_reader_run(sess, &p);

        uint32_t rel_b = 0u, lck_b = 0u;
        int32_t hrc = -1;
        sess->yield_trigger_after = 0u;
        sess->preempt_flags       = 0u;
        int rc_y   = q4_img_session_yield_vtcm(sess, 0u, &rel_b);
        int rc_fc  = q4_img_ocr_reader_run(sess, &p); /* fail-closed while yielded */
        int rc_res = q4_img_session_resume_vtcm(sess, 0u, &lck_b, &hrc);

        memset(log_e2e, 0, (size_t)BT * NC * sizeof(float));
        int rc_post = q4_img_ocr_reader_run(sess, &p);
        double cos_p = 0.0; float merr_p = 0.0f; int nan_p = 0;
        compute_metrics(log_e2e, log_ref, (size_t)BT * NC, &cos_p, &merr_p, &nan_p);
        int ok_pre = (rc_base == Q4_OK && rc_p_stem == Q4_IMG_ERR_PREEMPTED &&
                      rc_p_tr == Q4_IMG_ERR_PREEMPTED && rc_y == Q4_OK && rel_b > 0u &&
                      rc_fc == Q4_ERR_OOM_VTCM && rc_res == Q4_OK && lck_b == rel_b &&
                      hrc == 0 && rc_post == Q4_OK && nan_p == 0 && cos_p >= 0.999999);
        printf("[V21-OCR] %-23s p_stem=%d p_tr=%d yield_fc=%d resume_cos=%.7f %s\n",
               "OCR_PREEMPT_YIELD_4T", rc_p_stem, rc_p_tr, rc_fc, cos_p, ok_pre ? "PASS" : "FAIL");
        if (!ok_pre) fails++;

        free(log_e2e); free(log_4t); free(log_ref); free(scr); free(vlens); free(feat); free(ink);
    }

    /* 11f: Multi-Bucket Shifted-Offset io_arena Reuse Regression (3 Runs x 2 Buckets, Sage + FP16)
     * Mirrors real SM8850 arabic_30lines_page.png 2-bucket reuse where Bucket 0 (B=6, W_pad=16)
     * ink_va tail + valid_lens_va + logits_va DIRECTLY overlap Bucket 1 (B=1, W_pad=48) dirty
     * scratch_va inside one shared contiguous io_arena! Verifies 0-diff bit-exact repeatability. */
    if (sess->pool_active) {
        const uint32_t H = 64u, NC = model.n_classes;
        const uint32_t bkt_B[2] = { 6u, 1u };
        const uint32_t bkt_W[2] = { 16u, 48u };
        size_t ink_b[2], vl_off[2], vl_b[2], log_off[2], log_b[2], scr_off[2], scr_b[2], tot_b[2];
        size_t max_tot = 0u;
        for (int bi = 0; bi < 2; bi++) {
            const uint32_t T  = bkt_W[bi] >> 2;
            const size_t   BT = (size_t)bkt_B[bi] * (size_t)T;
            ink_b[bi]   = ((size_t)bkt_B[bi] * H * bkt_W[bi] * sizeof(float) + 127u) & ~(size_t)127u;
            vl_off[bi]  = ink_b[bi];
            vl_b[bi]    = ((size_t)bkt_B[bi] * sizeof(uint32_t) + 127u) & ~(size_t)127u;
            log_off[bi] = vl_off[bi] + vl_b[bi];
            log_b[bi]   = (BT * NC * sizeof(float) + 127u) & ~(size_t)127u;
            scr_off[bi] = log_off[bi] + log_b[bi];
            scr_b[bi]   = (q4_img_ocr_reader_scratch_bytes(bkt_B[bi], H, bkt_W[bi],
                                                           model.d_model, model.ffn_dim, NULL) + 127u)
                        & ~(size_t)127u;
            tot_b[bi]   = scr_off[bi] + scr_b[bi];
            if (tot_b[bi] > max_tot) max_tot = tot_b[bi];
        }
        /* Confirm Bucket 1 scratch_va starts strictly BEFORE Bucket 0 ink_va end (direct overlap!) */
        const int overlap_ok = (scr_off[1] < ink_b[0] && vl_off[0] >= scr_off[1]) ? 1 : 0;

        uint8_t  *io_arena  = (uint8_t  *)memalign(128u, max_tot + 256u);
        float    *src_ink0  = (float    *)memalign(128u, ink_b[0]);
        float    *src_ink1  = (float    *)memalign(128u, ink_b[1]);
        uint32_t  src_vl0[6] = { 2u, 3u, 4u, 3u, 2u, 4u };
        uint32_t  src_vl1[1] = { 10u };
        const size_t n_log0 = (size_t)bkt_B[0] * (bkt_W[0] >> 2) * NC;
        const size_t n_log1 = (size_t)bkt_B[1] * (bkt_W[1] >> 2) * NC;
        float    *ref_log0  = (float    *)memalign(128u, n_log0 * sizeof(float));
        float    *ref_log1  = (float    *)memalign(128u, n_log1 * sizeof(float));

        if (!io_arena || !src_ink0 || !src_ink1 || !ref_log0 || !ref_log1) {
            printf("[V21-OCR] OCR_IO_ARENA_REUSE_2BKT ALLOC FAIL\n");
            fails++;
        } else {
            for (size_t i = 0u; i < (size_t)bkt_B[0] * H * bkt_W[0]; i++) src_ink0[i] = rng_f32(0.0f, 1.0f);
            for (size_t i = 0u; i < (size_t)bkt_B[1] * H * bkt_W[1]; i++) src_ink1[i] = rng_f32(0.0f, 1.0f);
            for (uint32_t c = 0u; c < 64u; c++) memcpy(io_arena + max_tot + (size_t)c * 4u, &canary_u, 4u);

            for (int mode = 0; mode < 2; mode++) {
                const uint32_t mode_flag = (mode == 0) ? Q4_IMG_OP_FLAG_SAGE_INT8_QK : 0u;
                int rc_err = 0, diff_bytes = 0, nans = 0, oob = 0;

                for (int run = 0; run < 3; run++) {
                    for (int bi = 0; bi < 2; bi++) {
                        float    *ink_p = (float    *)(io_arena + 0u);
                        uint32_t *vl_p  = (uint32_t *)(io_arena + vl_off[bi]);
                        float    *log_p = (float    *)(io_arena + log_off[bi]);
                        uint8_t  *scr_p =              io_arena + scr_off[bi];

                        memcpy(ink_p, (bi == 0) ? src_ink0 : src_ink1,
                               (size_t)bkt_B[bi] * H * bkt_W[bi] * sizeof(float));
                        memcpy(vl_p,  (bi == 0) ? src_vl0  : src_vl1,
                               (size_t)bkt_B[bi] * sizeof(uint32_t));

                        q4_img_ocr_reader_params_t p = base_p;
                        p.ink_va        = (uint64_t)(uintptr_t)ink_p;
                        p.valid_lens_va = (uint64_t)(uintptr_t)vl_p;
                        p.logits_va     = (uint64_t)(uintptr_t)log_p;
                        p.scratch_va    = (uint64_t)(uintptr_t)scr_p;
                        p.scratch_bytes = (uint64_t)scr_b[bi];
                        p.batch_lines   = bkt_B[bi];
                        p.line_height   = H;
                        p.w_pad         = bkt_W[bi];
                        p.flags         = mode_flag;

                        int rc = q4_img_ocr_reader_run(sess, &p);
                        if (rc != Q4_OK) rc_err++;

                        /* Exercise user-mode dccleaninva + syncht across the full active io_arena
                         * slice (identical instruction sequence to q4_img_dsp_ocr_reader_run exit). */
                        for (size_t off = 0u; off < tot_b[bi]; off += 64u) {
                            const void *line = (const void *)(io_arena + off);
                            __asm__ volatile("dccleaninva(%0)" : : "r"(line) : "memory");
                        }
                        q4_hmx_syncht();

                        const size_t n_cur = (bi == 0) ? n_log0 : n_log1;
                        float *ref_cur     = (bi == 0) ? ref_log0 : ref_log1;
                        for (size_t i = 0u; i < n_cur; i++) {
                            if (!isfinite(log_p[i])) nans++;
                        }
                        if (run == 0) {
                            memcpy(ref_cur, log_p, n_cur * sizeof(float));
                        } else if (memcmp(log_p, ref_cur, n_cur * sizeof(float)) != 0) {
                            diff_bytes++;
                        }
                    }
                }
                for (uint32_t c = 0u; c < 64u; c++) {
                    uint32_t v = 0u;
                    memcpy(&v, io_arena + max_tot + (size_t)c * 4u, 4u);
                    if (v != canary_u) oob++;
                }
                int ok = (overlap_ok == 1 && rc_err == 0 && diff_bytes == 0 && nans == 0 && oob == 0);
                printf("[V21-OCR] %-23s 3x2bkt ovl=%d scr1=%lu<ink0=%lu diff=%d nan=%d oob=%d %s\n",
                       (mode == 0) ? "OCR_IOARENA_2BKT_SAGE" : "OCR_IOARENA_2BKT_FP16",
                       overlap_ok, (unsigned long)scr_off[1], (unsigned long)ink_b[0],
                       diff_bytes, nans, oob, ok ? "PASS" : "FAIL");
                if (!ok) fails++;
            }
        }
        free(ref_log1); free(ref_log0); free(src_ink1); free(src_ink0); free(io_arena);
    }

    /* 11d + 11e: Real 4T Simulated Cycle Benchmarks for 8-line & 30-line Waraqa v1 batches */
    if (sess->pool_active) {
        static const uint32_t bench_bs[2] = { 8u, 30u };
        static const char    *bench_nm[2] = { "OCR_4T_BENCH_8L", "OCR_4T_BENCH_30L" };
        const uint32_t H = 64u, W_pad = 256u, T = W_pad >> 2;
        const uint32_t NC = model.n_classes;

        for (int bi = 0; bi < 2; bi++) {
            const uint32_t B  = bench_bs[bi];
            const uint32_t BT = B * T;
            const size_t scr_b = q4_img_ocr_reader_scratch_bytes(B, H, W_pad,
                                                                 model.d_model, model.ffn_dim, NULL);
            float    *ink    = (float    *)memalign(128u, (size_t)B * H * W_pad * sizeof(float));
            uint32_t *vlens  = (uint32_t *)memalign(128u, (size_t)B * sizeof(uint32_t));
            uint8_t  *scr    = (uint8_t  *)memalign(128u, scr_b);
            float    *logits = (float    *)memalign(128u, (size_t)(BT + 1u) * NC * sizeof(float));
            if (!ink || !vlens || !scr || !logits) {
                printf("[V21-OCR] %-23s ALLOC FAIL (scr=%.2f MiB)\n",
                       bench_nm[bi], (double)scr_b / 1048576.0);
                free(logits); free(scr); free(vlens); free(ink);
                fails++;
                continue;
            }
            for (size_t i = 0u; i < (size_t)B * H * W_pad; i++) ink[i] = rng_f32(0.0f, 1.0f);
            for (uint32_t b = 0u; b < B; b++) vlens[b] = 32u + ((b * 11u) % 33u);
            for (uint32_t c = 0u; c < NC; c++) memcpy(&logits[(size_t)BT * NC + c], &canary_u, 4u);

            q4_img_ocr_reader_params_t p = base_p;
            p.ink_va        = (uint64_t)(uintptr_t)ink;
            p.valid_lens_va = (uint64_t)(uintptr_t)vlens;
            p.logits_va     = (uint64_t)(uintptr_t)logits;
            p.scratch_va    = (uint64_t)(uintptr_t)scr;
            p.scratch_bytes = (uint64_t)scr_b;
            p.batch_lines   = B;
            p.line_height   = H;
            p.w_pad         = W_pad;
            p.flags         = Q4_IMG_OP_FLAG_SAGE_INT8_QK;

            g_sim_emu_cyc = 0ULL;
            unsigned long long c0 = hexagon_sim_read_pcycles();
            int rc_full = q4_img_ocr_reader_run(sess, &p);
            unsigned long long cyc_full = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

            /* Measure Transformer+proj+pos+head alone (SKIP_STEM) for exact stem vs tr split! */
            float *feat_in = (float *)memalign(128u, (size_t)BT * 1024u * sizeof(float));
            unsigned long long cyc_tr = 0ULL;
            int rc_tr = Q4_OK;
            if (feat_in) {
                for (size_t i = 0u; i < (size_t)BT * 1024u; i++) feat_in[i] = 0.05f;
                p.ink_va = (uint64_t)(uintptr_t)feat_in;
                p.flags  = Q4_IMG_OP_FLAG_SAGE_INT8_QK | Q4_IMG_OCR_FLAG_SKIP_STEM;
                g_sim_emu_cyc = 0ULL;
                c0 = hexagon_sim_read_pcycles();
                rc_tr = q4_img_ocr_reader_run(sess, &p);
                cyc_tr = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;
                free(feat_in);
            }

            int nans = 0, oob = 0;
            for (size_t i = 0u; i < (size_t)BT * NC; i++) {
                if (!isfinite(logits[i])) nans++;
            }
            for (uint32_t c = 0u; c < NC; c++) {
                uint32_t v = 0u; memcpy(&v, &logits[(size_t)BT * NC + c], 4u);
                if (v != canary_u) oob++;
            }
            const unsigned long long cyc_stem = (cyc_full > cyc_tr) ? (cyc_full - cyc_tr) : 0ULL;
            int ok = (rc_full == Q4_OK && rc_tr == Q4_OK && nans == 0 && oob == 0 && cyc_full > 0ULL);
            printf("[V21-OCR] %-23s B=%-2lu W=%lu BT=%-4lu 4T tot=%llu (stem=%llu tr=%llu per_line=%llu) scr=%.1fMiB %s\n",
                   bench_nm[bi], (unsigned long)B, (unsigned long)W_pad, (unsigned long)BT,
                   cyc_full, cyc_stem, cyc_tr, cyc_full / B, (double)scr_b / 1048576.0,
                   ok ? "PASS" : "FAIL");
            if (!ok) fails++;

            free(logits); free(scr); free(vlens); free(ink);
        }
    }

    sim_pool_stop_mt(sess);
    ocr_free_synth_model(&model);
    return fails;
}

/* =========================================================================
 * Test 12: [V22-VID] Phase 2 Video DiT Kernels (LTX-Video-2B 4-Step W4A8)
 *   12a. HVX 3D-RoPE (T x H x W, hd=64, interleaved & split-half, 4T)
 *   12b. XAttention Antidiagonal Block-Sparse Attention (hd=64 15% & hd=128 25%)
 *   12c. Full W4_G64 LTX-Video-2B DiT Block E2E Parity vs REF_C (4T)
 *   12d. Step-Boundary Preemption (-14 x3) + VTCM Yield (-5) + Resume (cos=1.0)
 *   12e. Full-Width LTX-Video-2B (D=2048, 32x64, FFN=8192) Cycle Benchmark &
 *        28-Layer S=3,510 Step Projection!
 * ========================================================================= */

typedef struct {
    uint8_t *w;
    float   *b;
} vid_w4_mat_t;

static int vid_make_w4_mat(vid_w4_mat_t *m, q4_img_weight_ref_t *wref,
                           uint32_t N, uint32_t K, int fast_raw) {
    memset(m, 0, sizeof(*m));
    const uint32_t n_tiles = (N + 31u) >> 5;
    const size_t   w_bytes = (size_t)n_tiles * (size_t)17u * (size_t)K;
    m->w = (uint8_t *)memalign(128u, w_bytes);
    m->b = (float   *)memalign(128u, (size_t)N * sizeof(float));
    if (!m->w || !m->b) {
        free(m->b); free(m->w);
        memset(m, 0, sizeof(*m));
        return 0;
    }
    for (uint32_t n = 0u; n < N; n++) m->b[n] = rng_f32(-0.08f, 0.08f);

    if (fast_raw) {
        const uint16_t sh = q4_f32_to_f16_bits((0.8f / sqrtf((float)K) / 15.0f) * 128.0f);
        const uint32_t ng = K >> 6;
        for (uint32_t t = 0u; t < n_tiles; t++) {
            uint8_t  *tile = m->w + (size_t)t * 17u * K;
            uint32_t *w32  = (uint32_t *)(void *)tile;
            const size_t n_u32 = ((size_t)16u * K) >> 2;
            for (size_t i = 0u; i < n_u32; i++) w32[i] = rng_u32();
            uint16_t *sc = (uint16_t *)(void *)(tile + (size_t)16u * K);
            for (uint32_t i = 0u; i < 32u * ng; i++) sc[i] = sh;
        }
    } else {
        float *wf = (float *)memalign(128u, (size_t)N * K * sizeof(float));
        if (!wf) {
            free(m->b); free(m->w);
            memset(m, 0, sizeof(*m));
            return 0;
        }
        const float lim = 1.0f / sqrtf((float)K);
        for (size_t i = 0u; i < (size_t)N * K; i++) wf[i] = rng_f32(-lim, lim);
        pack_tile32_weights(Q4_QT_HVX_W4_G64, 7, wf, N, K, m->w);
        free(wf);
    }

    memset(wref, 0, sizeof(*wref));
    wref->base_va64      = (uint64_t)(uintptr_t)m->w;
    wref->bias_va64      = (uint64_t)(uintptr_t)m->b;
    wref->n_rows         = N;
    wref->k_cols         = K;
    wref->qtype          = Q4_QT_HVX_W4_G64;
    wref->layout_mode    = Q4_LAYOUT_HVX_TILE32;
    wref->scale_exp_bias = 7;
    wref->flags          = Q4_IMG_TFLAG_FWHT64;
    wref->fwht_seed      = Q4_FWHT_SEED_CANONICAL;
    return 1;
}

static void vid_free_w4_mat(vid_w4_mat_t *m) {
    free(m->b);
    free(m->w);
    memset(m, 0, sizeof(*m));
}

/* Fill structured block-sparse video Q/K/V where every query block qb genuinely concentrates
 * >98% of exact softmax mass onto {0 (sink), qb (self), twin(qb) (temporal neighbor)}! */
static void vid_fill_structured_qkv(float *Q, float *K, float *V,
                                    uint32_t S, uint32_t nh, uint32_t hd) {
    const uint32_t n_blk  = (S + 63u) >> 6;
    const uint32_t half_b = (n_blk >= 4u) ? (n_blk >> 1) : 1u;
    float *proto = (float *)memalign(128u, (size_t)n_blk * hd * sizeof(float));
    if (!proto) return;

    /* Exactly orthogonal Walsh-Hadamard block prototypes (dot(P[a], P[b]) == 0 for a != b) */
    for (uint32_t b = 0u; b < n_blk; b++) {
        const uint32_t row = (b + 1u) & (hd - 1u);
        for (uint32_t d = 0u; d < hd; d++) {
            proto[(size_t)b * hd + d] = (__builtin_parity(row & d) ? -1.0f : 1.0f);
        }
    }

    const float k_amp = 1.60f;
    const float q_amp = 1.15f;
    for (uint32_t t = 0u; t < S; t++) {
        const uint32_t b    = t >> 6;
        const uint32_t twin = (b + half_b) % n_blk;
        const float   *pb   = proto + (size_t)b * hd;
        const float   *pt   = proto + (size_t)twin * hd;
        const float   *p0   = proto;
        for (uint32_t h = 0u; h < nh; h++) {
            float *qr = Q + ((size_t)t * nh + h) * hd;
            float *kr = K + ((size_t)t * nh + h) * hd;
            float *vr = V + ((size_t)t * nh + h) * hd;
            const float sign_h = (h & 1u) ? -1.0f : 1.0f;
            for (uint32_t d = 0u; d < hd; d++) {
                const float nk = rng_f32(-0.18f, 0.18f);
                const float nq = rng_f32(-0.14f, 0.14f);
                kr[d] = sign_h * k_amp * pb[d] + nk;
                qr[d] = sign_h * q_amp * (1.00f * pb[d] + 0.92f * pt[d] + 0.85f * p0[d]) + nq;
                vr[d] = rng_f32(-1.0f, 1.0f);
            }
        }
    }
    free(proto);
}

static int test_v22_video_dit(q4_img_session_t *sess) {
    int fails = 0;
    const uint32_t canary_u = 0xCAFE2281u;

    int rc_pool = sim_pool_start_mt(sess, 4u);
    if (rc_pool != Q4_OK) {
        printf("[V22-VID] 4T_POOL_START FAIL (rc=%d)\n", rc_pool);
        return 1;
    }

    /* ---------------------------------------------------------------------
     * 12a. HVX 3D-RoPE (T x H x W, hd=64, 32 heads -> D=2048, interleaved & split-half)
     * --------------------------------------------------------------------- */
    {
        const uint32_t GT = 4u, GH = 8u, GW = 8u, S = GT * GH * GW; /* 256 tokens */
        const uint32_t nh = 32u, hd = 64u, D = nh * hd;
        const uint32_t axes[3] = { 10u, 11u, 11u };

        float *cos_t = (float *)memalign(128u, (size_t)S * 32u * sizeof(float));
        float *sin_t = (float *)memalign(128u, (size_t)S * 32u * sizeof(float));
        float *x_src = (float *)memalign(128u, (size_t)S * D   * sizeof(float));
        float *x_ref = (float *)memalign(128u, (size_t)S * D   * sizeof(float));
        float *x_hvx = (float *)memalign(128u, (size_t)(S + 1u) * D * sizeof(float));

        q4_img_rope3d_build_grid_tables(cos_t, sin_t, GT, GH, GW, hd, axes, 10000.0f);
        for (size_t i = 0u; i < (size_t)S * D; i++) x_src[i] = rng_f32(-2.5f, 2.5f);

        for (int split = 0; split < 2; split++) {
            memcpy(x_ref, x_src, (size_t)S * D * sizeof(float));
            memcpy(x_hvx, x_src, (size_t)S * D * sizeof(float));
            for (uint32_t d = 0u; d < D; d++) memcpy(&x_hvx[(size_t)S * D + d], &canary_u, 4u);

            unsigned long long c0 = hexagon_sim_read_pcycles();
            int rc_r = q4_img_rope3d_hd64_apply(sess, x_ref, cos_t, sin_t, S, nh, split, 1);
            unsigned long long cyc_ref = hexagon_sim_read_pcycles() - c0;

            c0 = hexagon_sim_read_pcycles();
            int rc_a = q4_img_rope3d_hd64_apply(sess, x_hvx, cos_t, sin_t, S, nh, split, 0);
            unsigned long long cyc_asm = hexagon_sim_read_pcycles() - c0;

            double cosv = 0.0; float merr = 0.0f; int nans = 0, oob = 0;
            compute_metrics(x_hvx, x_ref, (size_t)S * D, &cosv, &merr, &nans);
            for (uint32_t d = 0u; d < D; d++) {
                uint32_t v = 0u; memcpy(&v, &x_hvx[(size_t)S * D + d], 4u);
                if (v != canary_u) oob++;
            }
            int ok = (rc_r == Q4_OK && rc_a == Q4_OK && nans == 0 && oob == 0 &&
                      cosv >= 0.999999 && merr <= 1.0e-5f);
            printf("[V22-VID] %-25s 4x8x8 32x64 4T cos=%.7f max=%.2e oob=%d REF=%llu ASM=%llu (%.2fx) %s\n",
                   split ? "ROPE3D_HD64_SPLITHALF" : "ROPE3D_HD64_INTERLEAVED",
                   cosv, merr, oob, cyc_ref, cyc_asm,
                   cyc_asm ? ((double)cyc_ref / (double)cyc_asm) : 0.0,
                   ok ? "PASS" : "FAIL");
            if (!ok) fails++;
        }

        free(x_hvx); free(x_ref); free(x_src); free(sin_t); free(cos_t);
    }

    /* ---------------------------------------------------------------------
     * 12b. XAttention Antidiagonal Block-Sparse Attention (hd=64 15% + hd=128 25%)
     *      Save hd=64 dense & 15%-sparse cycles for exact 28-layer S=3,510 projection!
     * --------------------------------------------------------------------- */
    unsigned long long xattn_hd64_dense_cyc  = 0ULL;
    unsigned long long xattn_hd64_sparse_cyc = 0ULL;
    double             xattn_hd64_kept_frac  = 0.15;
    const uint32_t xattn_bench_S  = 1280u; /* 20 blocks -> keep 3/20 = 15.0% (85.0% skipped!) */
    const uint32_t xattn_bench_nh = 2u;
    {
        const uint32_t S = xattn_bench_S, nh = xattn_bench_nh, hd = 64u, D = nh * hd;
        float *Q     = (float *)memalign(128u, (size_t)S * D * sizeof(float));
        float *K     = (float *)memalign(128u, (size_t)S * D * sizeof(float));
        float *V     = (float *)memalign(128u, (size_t)S * D * sizeof(float));
        float *O_ref = (float *)memalign(128u, (size_t)64u * D * sizeof(float));
        float *O_den = (float *)memalign(128u, (size_t)(S + 1u) * D * sizeof(float));
        float *O_sp  = (float *)memalign(128u, (size_t)(S + 1u) * D * sizeof(float));

        vid_fill_structured_qkv(Q, K, V, S, nh, hd);
        for (uint32_t d = 0u; d < D; d++) {
            memcpy(&O_den[(size_t)S * D + d], &canary_u, 4u);
            memcpy(&O_sp [(size_t)S * D + d], &canary_u, 4u);
        }

        q4_img_attn_params_t ap;
        memset(&ap, 0, sizeof(ap));
        ap.q_va       = (uint64_t)(uintptr_t)Q;
        ap.k_va       = (uint64_t)(uintptr_t)K;
        ap.v_va       = (uint64_t)(uintptr_t)V;
        ap.n_q        = S;
        ap.n_kv       = S;
        ap.n_heads    = nh;
        ap.n_kv_heads = nh;
        ap.head_dim   = hd;
        ap.mode       = Q4_IMG_ATTN_FULL;
        ap.attn_scale = 1.0f / sqrtf((float)hd);

        /* Exact Dense FP32 REF_C on first 64 queries across all 1280 keys */
        const uint32_t ref_q = 64u;
        q4_img_attn_params_t ap_ref = ap;
        ap_ref.n_q   = ref_q;
        ap_ref.o_va  = (uint64_t)(uintptr_t)O_ref;
        ap_ref.flags = Q4_IMG_OP_FLAG_REF_C;
        int rc_ref = q4_img_attn_run_xattn(sess, &ap_ref, NULL, D, NULL, NULL, NULL);

        /* Dense SageAttention (keep_ratio=1.0 -> 100% blocks) */
        q4_img_xattn_cfg_t xc_den = { 0.0f, 1.0f, 1u, 0u };
        uint32_t d_kept = 0u, d_tot = 0u;
        ap.o_va  = (uint64_t)(uintptr_t)O_den;
        ap.flags = Q4_IMG_OP_FLAG_SAGE_INT8_QK;
        g_sim_emu_cyc = 0ULL;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int rc_den = q4_img_attn_run_xattn(sess, &ap, NULL, D, &xc_den, &d_kept, &d_tot);
        xattn_hd64_dense_cyc = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

        /* Sparse XAttention (keep_ratio=0.15, threshold=0.98 -> <=3/20 = 15% kept, 85% skipped!) */
        q4_img_xattn_cfg_t xc_sp = { 0.98f, 0.15f, 2u, Q4_IMG_XATTN_FLAG_FORCE_DIAG_SINK };
        uint32_t s_kept = 0u, s_tot = 0u;
        ap.o_va  = (uint64_t)(uintptr_t)O_sp;
        ap.flags = Q4_IMG_OP_FLAG_SAGE_INT8_QK;
        g_sim_emu_cyc = 0ULL;
        c0 = hexagon_sim_read_pcycles();
        int rc_sp = q4_img_attn_run_xattn(sess, &ap, NULL, D, &xc_sp, &s_kept, &s_tot);
        xattn_hd64_sparse_cyc = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;
        if (s_tot > 0u) xattn_hd64_kept_frac = (double)s_kept / (double)s_tot;

        double c_den = 0.0, c_sp_ref = 0.0, c_sp_all = 0.0;
        float  e_den = 0.0f, e_sp_ref = 0.0f, e_sp_all = 0.0f;
        int n_den = 0, n_sp_ref = 0, n_sp_all = 0, oob_den = 0, oob_sp = 0;
        compute_metrics(O_den, O_ref, (size_t)ref_q * D, &c_den,    &e_den,    &n_den);
        compute_metrics(O_sp,  O_ref, (size_t)ref_q * D, &c_sp_ref, &e_sp_ref, &n_sp_ref);
        compute_metrics(O_sp,  O_den, (size_t)S     * D, &c_sp_all, &e_sp_all, &n_sp_all);
        for (uint32_t d = 0u; d < D; d++) {
            uint32_t vd = 0u, vs = 0u;
            memcpy(&vd, &O_den[(size_t)S * D + d], 4u);
            memcpy(&vs, &O_sp [(size_t)S * D + d], 4u);
            if (vd != canary_u) oob_den++;
            if (vs != canary_u) oob_sp++;
        }
        const double kept_pct = s_tot ? (100.0 * (double)s_kept / (double)s_tot) : 100.0;
        const double sp_gain  = xattn_hd64_sparse_cyc
                              ? ((double)xattn_hd64_dense_cyc / (double)xattn_hd64_sparse_cyc)
                              : 0.0;
        int ok_den = (rc_ref == Q4_OK && rc_den == Q4_OK && n_den == 0 && oob_den == 0 &&
                      d_kept == d_tot && c_den >= 0.999);
        int ok_sp  = (rc_sp == Q4_OK && n_sp_ref == 0 && n_sp_all == 0 && oob_sp == 0 &&
                      s_tot > 0u && kept_pct <= 20.0 && c_sp_ref >= 0.995 && c_sp_all >= 0.995 &&
                      sp_gain >= 2.0);
        printf("[V22-VID] %-25s S=%lu nh=%lu hd=64 kept=%lu/%lu (100.0%%) cos_ref=%.7f oob=%d cyc=%llu %s\n",
               "XATTN_HD64_DENSE_100P", (unsigned long)S, (unsigned long)nh,
               (unsigned long)d_kept, (unsigned long)d_tot, c_den, oob_den,
               xattn_hd64_dense_cyc, ok_den ? "PASS" : "FAIL");
        printf("[V22-VID] %-25s S=%lu nh=%lu hd=64 kept=%lu/%lu (%.1f%%) cos_ref=%.7f cos_all=%.7f oob=%d cyc=%llu (%.2fx) %s\n",
               "XATTN_HD64_SPARSE_15P", (unsigned long)S, (unsigned long)nh,
               (unsigned long)s_kept, (unsigned long)s_tot, kept_pct, c_sp_ref, c_sp_all, oob_sp,
               xattn_hd64_sparse_cyc, sp_gain, ok_sp ? "PASS" : "FAIL");
        if (!ok_den) fails++;
        if (!ok_sp)  fails++;

        free(O_sp); free(O_den); free(O_ref); free(V); free(K); free(Q);
    }

    /* 12b-2. XAttention hd=128 (S=768, 12 blocks -> keep 3/12 = 25%, 75% skipped!) */
    {
        const uint32_t S = 768u, nh = 2u, hd = 128u, D = nh * hd;
        float *Q     = (float *)memalign(128u, (size_t)S * D * sizeof(float));
        float *K     = (float *)memalign(128u, (size_t)S * D * sizeof(float));
        float *V     = (float *)memalign(128u, (size_t)S * D * sizeof(float));
        float *O_ref = (float *)memalign(128u, (size_t)64u * D * sizeof(float));
        float *O_den = (float *)memalign(128u, (size_t)(S + 1u) * D * sizeof(float));
        float *O_sp  = (float *)memalign(128u, (size_t)(S + 1u) * D * sizeof(float));

        vid_fill_structured_qkv(Q, K, V, S, nh, hd);
        for (uint32_t d = 0u; d < D; d++) {
            memcpy(&O_den[(size_t)S * D + d], &canary_u, 4u);
            memcpy(&O_sp [(size_t)S * D + d], &canary_u, 4u);
        }

        q4_img_attn_params_t ap;
        memset(&ap, 0, sizeof(ap));
        ap.q_va       = (uint64_t)(uintptr_t)Q;
        ap.k_va       = (uint64_t)(uintptr_t)K;
        ap.v_va       = (uint64_t)(uintptr_t)V;
        ap.n_q        = S;
        ap.n_kv       = S;
        ap.n_heads    = nh;
        ap.n_kv_heads = nh;
        ap.head_dim   = hd;
        ap.mode       = Q4_IMG_ATTN_FULL;
        ap.attn_scale = 1.0f / sqrtf((float)hd);

        const uint32_t ref_q = 64u;
        q4_img_attn_params_t ap_ref = ap;
        ap_ref.n_q   = ref_q;
        ap_ref.o_va  = (uint64_t)(uintptr_t)O_ref;
        ap_ref.flags = Q4_IMG_OP_FLAG_REF_C;
        int rc_ref = q4_img_attn_run_xattn(sess, &ap_ref, NULL, D, NULL, NULL, NULL);

        ap.o_va  = (uint64_t)(uintptr_t)O_den;
        ap.flags = Q4_IMG_OP_FLAG_SAGE_INT8_QK;
        g_sim_emu_cyc = 0ULL;
        unsigned long long c0 = hexagon_sim_read_pcycles();
        int rc_den = q4_img_attn_run_xattn(sess, &ap, NULL, D, NULL, NULL, NULL);
        unsigned long long cyc_den = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

        q4_img_xattn_cfg_t xc_sp = { 0.98f, 0.25f, 2u, Q4_IMG_XATTN_FLAG_FORCE_DIAG_SINK };
        uint32_t s_kept = 0u, s_tot = 0u;
        ap.o_va  = (uint64_t)(uintptr_t)O_sp;
        ap.flags = Q4_IMG_OP_FLAG_SAGE_INT8_QK;
        g_sim_emu_cyc = 0ULL;
        c0 = hexagon_sim_read_pcycles();
        int rc_sp = q4_img_attn_run_xattn(sess, &ap, NULL, D, &xc_sp, &s_kept, &s_tot);
        unsigned long long cyc_sp = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

        double c_sp_ref = 0.0, c_sp_all = 0.0;
        float  e_sp_ref = 0.0f, e_sp_all = 0.0f;
        int n_sp_ref = 0, n_sp_all = 0, oob_sp = 0;
        compute_metrics(O_sp, O_ref, (size_t)ref_q * D, &c_sp_ref, &e_sp_ref, &n_sp_ref);
        compute_metrics(O_sp, O_den, (size_t)S     * D, &c_sp_all, &e_sp_all, &n_sp_all);
        for (uint32_t d = 0u; d < D; d++) {
            uint32_t vs = 0u; memcpy(&vs, &O_sp[(size_t)S * D + d], 4u);
            if (vs != canary_u) oob_sp++;
        }
        const double kept_pct = s_tot ? (100.0 * (double)s_kept / (double)s_tot) : 100.0;
        const double sp_gain  = cyc_sp ? ((double)cyc_den / (double)cyc_sp) : 0.0;
        int ok = (rc_ref == Q4_OK && rc_den == Q4_OK && rc_sp == Q4_OK &&
                  n_sp_ref == 0 && n_sp_all == 0 && oob_sp == 0 &&
                  kept_pct <= 30.0 && c_sp_ref >= 0.995 && c_sp_all >= 0.995 && sp_gain >= 1.5);
        printf("[V22-VID] %-25s S=%lu nh=%lu hd=128 kept=%lu/%lu (%.1f%%) cos_ref=%.7f cos_all=%.7f oob=%d cyc=%llu (%.2fx) %s\n",
               "XATTN_HD128_SPARSE_25P", (unsigned long)S, (unsigned long)nh,
               (unsigned long)s_kept, (unsigned long)s_tot, kept_pct, c_sp_ref, c_sp_all, oob_sp,
               cyc_sp, sp_gain, ok ? "PASS" : "FAIL");
        if (!ok) fails++;

        free(O_sp); free(O_den); free(O_ref); free(V); free(K); free(Q);
    }

    /* ---------------------------------------------------------------------
     * 12c & 12d. Full W4_G64 LTX-Video-2B DiT Block E2E Parity vs REF_C +
     *            Preemption (-14 x3) + VTCM Yield (-5) + Resume (cos=1.0) on 4T!
     * --------------------------------------------------------------------- */
    {
        const uint32_t GT = 2u, GH = 4u, GW = 8u, S = GT * GH * GW; /* 64 */
        const uint32_t C = 32u, D = 256u, nh = 4u, hd = 64u, FFN = 1024u;
        const size_t   scr_b = q4_img_video_dit_scratch_bytes(S, C, D, FFN, hd, 1);

        vid_w4_mat_t w_sa_q, w_sa_k, w_sa_v, w_sa_o;
        vid_w4_mat_t w_ca_q, w_ca_k, w_ca_v, w_ca_o;
        vid_w4_mat_t w_ff_in, w_ff_out;
        q4_img_video_dit_params_t p;
        memset(&p, 0, sizeof(p));

        int alloc_ok = 1;
        alloc_ok &= vid_make_w4_mat(&w_sa_q,   &p.w_sa_q,   D,   D,   0);
        alloc_ok &= vid_make_w4_mat(&w_sa_k,   &p.w_sa_k,   D,   D,   0);
        alloc_ok &= vid_make_w4_mat(&w_sa_v,   &p.w_sa_v,   D,   D,   0);
        alloc_ok &= vid_make_w4_mat(&w_sa_o,   &p.w_sa_o,   D,   D,   0);
        alloc_ok &= vid_make_w4_mat(&w_ca_q,   &p.w_ca_q,   D,   D,   0);
        alloc_ok &= vid_make_w4_mat(&w_ca_k,   &p.w_ca_k,   D,   D,   0);
        alloc_ok &= vid_make_w4_mat(&w_ca_v,   &p.w_ca_v,   D,   D,   0);
        alloc_ok &= vid_make_w4_mat(&w_ca_o,   &p.w_ca_o,   D,   D,   0);
        alloc_ok &= vid_make_w4_mat(&w_ff_in,  &p.w_ff_in,  FFN, D,   0);
        alloc_ok &= vid_make_w4_mat(&w_ff_out, &p.w_ff_out, D,   FFN, 0);

        float   *x_in   = (float   *)memalign(128u, (size_t)S * D * sizeof(float));
        float   *x_ref  = (float   *)memalign(128u, (size_t)S * D * sizeof(float));
        float   *x_hmx  = (float   *)memalign(128u, (size_t)(S + 1u) * D * sizeof(float));
        float   *ctx    = (float   *)memalign(128u, (size_t)C * D * sizeof(float));
        uint8_t *cmask  = (uint8_t *)memalign(128u, C);
        float   *mod    = (float   *)memalign(128u, (size_t)6u * D * sizeof(float));
        float   *sa_qn  = (float   *)memalign(128u, (size_t)D * sizeof(float));
        float   *sa_kn  = (float   *)memalign(128u, (size_t)D * sizeof(float));
        float   *ca_qn  = (float   *)memalign(128u, (size_t)D * sizeof(float));
        float   *ca_kn  = (float   *)memalign(128u, (size_t)D * sizeof(float));
        float   *ca_nw  = (float   *)memalign(128u, (size_t)D * sizeof(float));
        float   *ca_nb  = (float   *)memalign(128u, (size_t)D * sizeof(float));
        uint8_t *scr    = (uint8_t *)memalign(128u, scr_b);
        uint32_t xst[2] = { 0u, 0u };

        if (!alloc_ok || !x_in || !x_ref || !x_hmx || !ctx || !cmask || !mod ||
            !sa_qn || !sa_kn || !ca_qn || !ca_kn || !ca_nw || !ca_nb || !scr) {
            printf("[V22-VID] LTX2B_E2E_ALLOC FAIL\n");
            fails++;
        } else {
            for (size_t i = 0u; i < (size_t)S * D; i++) x_in[i] = rng_f32(-1.2f, 1.2f);
            for (size_t i = 0u; i < (size_t)C * D; i++) ctx[i]  = rng_f32(-1.0f, 1.0f);
            for (uint32_t c = 0u; c < C; c++) cmask[c] = (c < 24u) ? 1u : 0u;
            for (size_t i = 0u; i < (size_t)6u * D; i++) mod[i] = rng_f32(-0.25f, 0.25f);
            for (uint32_t d = 0u; d < D; d++) {
                sa_qn[d] = rng_f32(0.85f, 1.15f);
                sa_kn[d] = rng_f32(0.85f, 1.15f);
                ca_qn[d] = rng_f32(0.85f, 1.15f);
                ca_kn[d] = rng_f32(0.85f, 1.15f);
                ca_nw[d] = rng_f32(0.85f, 1.15f);
                ca_nb[d] = rng_f32(-0.08f, 0.08f);
            }

            p.ctx_va        = (uint64_t)(uintptr_t)ctx;
            p.ctx_mask_va   = (uint64_t)(uintptr_t)cmask;
            p.mod_va        = (uint64_t)(uintptr_t)mod;
            p.scratch_va    = (uint64_t)(uintptr_t)scr;
            p.scratch_bytes = (uint64_t)scr_b;
            p.sa_q_norm_va  = (uint64_t)(uintptr_t)sa_qn;
            p.sa_k_norm_va  = (uint64_t)(uintptr_t)sa_kn;
            p.ca_q_norm_va  = (uint64_t)(uintptr_t)ca_qn;
            p.ca_k_norm_va  = (uint64_t)(uintptr_t)ca_kn;
            p.ca_norm_w_va  = (uint64_t)(uintptr_t)ca_nw;
            p.ca_norm_b_va  = (uint64_t)(uintptr_t)ca_nb;
            p.xattn_stats_va = (uint64_t)(uintptr_t)xst;
            p.n_vid         = S;
            p.n_ctx         = C;
            p.hidden_size   = D;
            p.ctx_dim       = D;
            p.n_heads       = nh;
            p.head_dim      = hd;
            p.ffn_dim       = FFN;
            p.grid_t        = GT;
            p.grid_h        = GH;
            p.grid_w        = GW;
            p.axis_pairs[0] = 10u; p.axis_pairs[1] = 11u; p.axis_pairs[2] = 11u;
            p.rope_theta    = 10000.0f;
            p.norm_eps      = 1.0e-6f;

            /* Mode A: Full-D QK-RMSNorm + Interleaved 3D-RoPE + Cross-PreLN + Sage + W4_G64 */
            memcpy(x_ref, x_in, (size_t)S * D * sizeof(float));
            memcpy(x_hmx, x_in, (size_t)S * D * sizeof(float));
            for (uint32_t d = 0u; d < D; d++) memcpy(&x_hmx[(size_t)S * D + d], &canary_u, 4u);

            const uint32_t base_f = Q4_IMG_VID_FLAG_FULL_D_QKNORM | Q4_IMG_VID_FLAG_CROSS_PRE_LN;
            p.x_va  = (uint64_t)(uintptr_t)x_ref;
            p.flags = base_f | Q4_IMG_OP_FLAG_REF_C;
            int rc_ref = q4_img_video_dit_block_run(sess, &p);

            p.x_va  = (uint64_t)(uintptr_t)x_hmx;
            p.flags = base_f | Q4_IMG_OP_FLAG_SAGE_INT8_QK;
            g_sim_emu_cyc = 0ULL;
            unsigned long long c0 = hexagon_sim_read_pcycles();
            int rc_hmx = q4_img_video_dit_block_run(sess, &p);
            unsigned long long cyc_blk = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

            double cosv = 0.0; float merr = 0.0f; int nans = 0, oob = 0;
            compute_metrics(x_hmx, x_ref, (size_t)S * D, &cosv, &merr, &nans);
            for (uint32_t d = 0u; d < D; d++) {
                uint32_t v = 0u; memcpy(&v, &x_hmx[(size_t)S * D + d], 4u);
                if (v != canary_u) oob++;
            }
            int ok_a = (rc_ref == Q4_OK && rc_hmx == Q4_OK && nans == 0 && oob == 0 && cosv >= 0.999);
            printf("[V22-VID] %-25s W4_G64 S=%lu C=%lu D=%lu FFN=%lu cos=%.7f max=%.2e oob=%d cyc=%llu %s\n",
                   "LTX2B_W4G64_BLOCK_E2E", (unsigned long)S, (unsigned long)C,
                   (unsigned long)D, (unsigned long)FFN, cosv, merr, oob, cyc_blk,
                   ok_a ? "PASS" : "FAIL");
            if (!ok_a) fails++;

            /* Mode B: Per-Head hd=64 QK-RMSNorm + Split-Half 3D-RoPE + FP16 Self-Attn (S=32 fast) */
            const uint32_t S_b = 32u;
            q4_img_video_dit_params_t pb = p;
            pb.n_vid  = S_b;
            pb.grid_t = 2u; pb.grid_h = 4u; pb.grid_w = 4u;
            memcpy(x_ref, x_in, (size_t)S_b * D * sizeof(float));
            memcpy(x_hmx, x_in, (size_t)S_b * D * sizeof(float));
            const uint32_t mode_b = Q4_IMG_VID_FLAG_ROPE_SPLITHALF;
            pb.x_va  = (uint64_t)(uintptr_t)x_ref;
            pb.flags = mode_b | Q4_IMG_OP_FLAG_REF_C;
            int rc_rb = q4_img_video_dit_block_run(sess, &pb);

            pb.x_va  = (uint64_t)(uintptr_t)x_hmx;
            pb.flags = mode_b;
            int rc_hb = q4_img_video_dit_block_run(sess, &pb);

            double cos_b = 0.0; float merr_b = 0.0f; int nan_b = 0;
            compute_metrics(x_hmx, x_ref, (size_t)S_b * D, &cos_b, &merr_b, &nan_b);
            int ok_b = (rc_rb == Q4_OK && rc_hb == Q4_OK && nan_b == 0 && cos_b >= 0.999);
            printf("[V22-VID] %-25s perhead_qknorm+splithalf cos=%.7f max=%.2e %s\n",
                   "LTX2B_PERHEAD_SPLITHALF", cos_b, merr_b, ok_b ? "PASS" : "FAIL");
            if (!ok_b) fails++;

            /* 12d. Step-Boundary Preemption (-14 before SA, CA, FFN) + Yield (-5) + Resume (cos=1.0) */
            p.x_va  = (uint64_t)(uintptr_t)x_hmx;
            p.flags = base_f | Q4_IMG_OP_FLAG_SAGE_INT8_QK;
            memcpy(x_hmx, x_in, (size_t)S * D * sizeof(float));
            int rc_base = q4_img_video_dit_block_run(sess, &p);
            memcpy(x_ref, x_hmx, (size_t)S * D * sizeof(float)); /* save exact clean HMX baseline */

            int rc_p[3] = { 0, 0, 0 };
            for (uint32_t k = 0u; k < 3u; k++) {
                memcpy(x_hmx, x_in, (size_t)S * D * sizeof(float));
                sess->yield_checks_seen   = 0u;
                sess->yield_trigger_after = k + 1u; /* 1=SA, 2=CA, 3=FFN */
                sess->preempt_flags       = 0u;
                rc_p[k] = q4_img_video_dit_block_run(sess, &p);
            }

            uint32_t rel_b = 0u, lck_b = 0u;
            int32_t  hrc   = -1;
            sess->yield_trigger_after = 0u;
            sess->preempt_flags       = 0u;
            int rc_y   = q4_img_session_yield_vtcm(sess, 0u, &rel_b);
            memcpy(x_hmx, x_in, (size_t)S * D * sizeof(float));
            int rc_fc  = q4_img_video_dit_block_run(sess, &p); /* fail-closed while yielded */
            int rc_res = q4_img_session_resume_vtcm(sess, 0u, &lck_b, &hrc);

            memcpy(x_hmx, x_in, (size_t)S * D * sizeof(float));
            int rc_post = q4_img_video_dit_block_run(sess, &p);
            double cos_p = 0.0; float merr_p = 0.0f; int nan_p = 0;
            compute_metrics(x_hmx, x_ref, (size_t)S * D, &cos_p, &merr_p, &nan_p);

            int ok_pre = (rc_base == Q4_OK &&
                          rc_p[0] == Q4_IMG_ERR_PREEMPTED &&
                          rc_p[1] == Q4_IMG_ERR_PREEMPTED &&
                          rc_p[2] == Q4_IMG_ERR_PREEMPTED &&
                          rc_y == Q4_OK && rel_b > 0u &&
                          rc_fc == Q4_ERR_OOM_VTCM &&
                          rc_res == Q4_OK && lck_b == rel_b && hrc == 0 &&
                          rc_post == Q4_OK && nan_p == 0 && cos_p >= 0.999999);
            printf("[V22-VID] %-25s p_sa=%d p_ca=%d p_ffn=%d yield_fc=%d resume_cos=%.7f %s\n",
                   "LTX2B_PREEMPT_YIELD_4T", rc_p[0], rc_p[1], rc_p[2], rc_fc, cos_p,
                   ok_pre ? "PASS" : "FAIL");
            if (!ok_pre) fails++;
        }

        free(scr); free(ca_nb); free(ca_nw); free(ca_kn); free(ca_qn);
        free(sa_kn); free(sa_qn); free(mod); free(cmask); free(ctx);
        free(x_hmx); free(x_ref); free(x_in);
        vid_free_w4_mat(&w_ff_out); vid_free_w4_mat(&w_ff_in);
        vid_free_w4_mat(&w_ca_o);   vid_free_w4_mat(&w_ca_v);
        vid_free_w4_mat(&w_ca_k);   vid_free_w4_mat(&w_ca_q);
        vid_free_w4_mat(&w_sa_o);   vid_free_w4_mat(&w_sa_v);
        vid_free_w4_mat(&w_sa_k);   vid_free_w4_mat(&w_sa_q);
    }

    /* ---------------------------------------------------------------------
     * 12e. Full-Width LTX-Video-2B Cycle Benchmark (D=2048, 32x64, FFN=8192, W4_G64)
     *      & 28-Layer S=3,510 Step Projection!
     *      Shares 3 W4_G64 weight matrices (~19.1 MiB) + S=256 scratch (~10.1 MiB)
     *      so peak stays ~33 MiB << 64 MiB default hexagon-sim heap!
     * --------------------------------------------------------------------- */
    {
        const uint32_t S = 128u, C = 64u, D = 2048u, nh = 32u, hd = 64u, FFN = 8192u;
        const size_t   scr_b = q4_img_video_dit_scratch_bytes(S, C, D, FFN, hd, 0);

        vid_w4_mat_t w_dd, w_ffin, w_ffout;
        q4_img_weight_ref_t wr_dd, wr_ffin, wr_ffout;
        int alloc_ok = 1;
        alloc_ok &= vid_make_w4_mat(&w_dd,    &wr_dd,    D,   D,   1);
        alloc_ok &= vid_make_w4_mat(&w_ffin,  &wr_ffin,  FFN, D,   1);
        alloc_ok &= vid_make_w4_mat(&w_ffout, &wr_ffout, D,   FFN, 1);

        float   *x_vid = (float   *)memalign(128u, (size_t)(S + 1u) * D * sizeof(float));
        float   *ctx   = (float   *)memalign(128u, (size_t)C * D * sizeof(float));
        float   *mod   = (float   *)memalign(128u, (size_t)6u * D * sizeof(float));
        float   *cos_t = (float   *)memalign(128u, (size_t)S * 32u * sizeof(float));
        float   *sin_t = (float   *)memalign(128u, (size_t)S * 32u * sizeof(float));
        float   *qkn   = (float   *)memalign(128u, (size_t)D * sizeof(float));
        uint8_t *scr   = (uint8_t *)memalign(128u, scr_b);

        if (!alloc_ok || !x_vid || !ctx || !mod || !cos_t || !sin_t || !qkn || !scr) {
            printf("[V22-VID] LTX2B_FULLWIDTH_ALLOC FAIL (scr=%.2f MiB)\n",
                   (double)scr_b / 1048576.0);
            fails++;
        } else {
            for (size_t i = 0u; i < (size_t)S * D; i++) x_vid[i] = rng_f32(-0.8f, 0.8f);
            for (size_t i = 0u; i < (size_t)C * D; i++) ctx[i]   = rng_f32(-0.8f, 0.8f);
            for (size_t i = 0u; i < (size_t)6u * D; i++) mod[i]  = rng_f32(-0.15f, 0.15f);
            for (uint32_t d = 0u; d < D; d++) qkn[d] = 1.0f;
            for (uint32_t d = 0u; d < D; d++) memcpy(&x_vid[(size_t)S * D + d], &canary_u, 4u);
            q4_img_rope3d_build_grid_tables(cos_t, sin_t, 2u, 8u, 8u, hd, NULL, 10000.0f);

            q4_img_video_dit_params_t p;
            memset(&p, 0, sizeof(p));
            p.x_va          = (uint64_t)(uintptr_t)x_vid;
            p.ctx_va        = (uint64_t)(uintptr_t)ctx;
            p.mod_va        = (uint64_t)(uintptr_t)mod;
            p.cos_va        = (uint64_t)(uintptr_t)cos_t;
            p.sin_va        = (uint64_t)(uintptr_t)sin_t;
            p.scratch_va    = (uint64_t)(uintptr_t)scr;
            p.scratch_bytes = (uint64_t)scr_b;
            p.sa_q_norm_va  = (uint64_t)(uintptr_t)qkn;
            p.sa_k_norm_va  = (uint64_t)(uintptr_t)qkn;
            p.ca_q_norm_va  = (uint64_t)(uintptr_t)qkn;
            p.ca_k_norm_va  = (uint64_t)(uintptr_t)qkn;
            p.w_sa_q        = wr_dd;
            p.w_sa_k        = wr_dd;
            p.w_sa_v        = wr_dd;
            p.w_sa_o        = wr_dd;
            p.w_ca_q        = wr_dd;
            p.w_ca_k        = wr_dd;
            p.w_ca_v        = wr_dd;
            p.w_ca_o        = wr_dd;
            p.w_ff_in       = wr_ffin;
            p.w_ff_out      = wr_ffout;
            p.n_vid         = S;
            p.n_ctx         = C;
            p.hidden_size   = D;
            p.ctx_dim       = D;
            p.n_heads       = nh;
            p.head_dim      = hd;
            p.ffn_dim       = FFN;
            p.norm_eps      = 1.0e-6f;
            p.flags         = Q4_IMG_VID_FLAG_FULL_D_QKNORM | Q4_IMG_OP_FLAG_SAGE_INT8_QK;

            g_sim_emu_cyc = 0ULL;
            unsigned long long c0 = hexagon_sim_read_pcycles();
            int rc_blk = q4_img_video_dit_block_run(sess, &p);
            unsigned long long cyc_blk = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

            /* Measure S=256 Self-Attn alone to split linear+CA+FFN vs Self-Attn accurately */
            q4_img_attn_params_t ap;
            memset(&ap, 0, sizeof(ap));
            ap.q_va       = (uint64_t)(uintptr_t)scr;
            ap.k_va       = (uint64_t)(uintptr_t)(scr + (size_t)S * D * sizeof(float));
            ap.v_va       = (uint64_t)(uintptr_t)(scr + 2u * (size_t)S * D * sizeof(float));
            ap.o_va       = (uint64_t)(uintptr_t)(scr + 3u * (size_t)S * D * sizeof(float));
            ap.n_q        = S;
            ap.n_kv       = S;
            ap.n_heads    = nh;
            ap.n_kv_heads = nh;
            ap.head_dim   = hd;
            ap.mode       = Q4_IMG_ATTN_FULL;
            ap.attn_scale = 1.0f / sqrtf((float)hd);
            ap.flags      = Q4_IMG_OP_FLAG_SAGE_INT8_QK;
            g_sim_emu_cyc = 0ULL;
            c0 = hexagon_sim_read_pcycles();
            int rc_sa = q4_img_attn_run(sess, &ap);
            unsigned long long cyc_sa = hexagon_sim_read_pcycles() - c0 - g_sim_emu_cyc;

            int nans = 0, oob = 0;
            for (size_t i = 0u; i < (size_t)S * D; i++) {
                if (!isfinite(x_vid[i])) nans++;
            }
            for (uint32_t d = 0u; d < D; d++) {
                uint32_t v = 0u; memcpy(&v, &x_vid[(size_t)S * D + d], 4u);
                if (v != canary_u) oob++;
            }

            /* Exact O(S) + O(S^2) decomposition for 28-layer LTX-Video-2B @ S=3,510 (55 blks):
             *   - Linear+CA+FFN: scales linearly from measured S=256 (conservative on 1 MiB VTCM)
             *   - Self-Attn: decompose measured S=1280 dense vs 15%-sparse into O(S) K/V+Q prepack
             *     (scales x 3510/1280) + O(S^2) block matmuls (scales x (55/20)^2) x (32 / nh). */
            const double cyc_lin_s   = (cyc_blk > cyc_sa) ? (double)(cyc_blk - cyc_sa) : (double)cyc_blk;
            const double proj_lin_1l = cyc_lin_s * (3510.0 / (double)S);
            const double skip_frac   = (xattn_hd64_kept_frac < 0.99) ? (1.0 - xattn_hd64_kept_frac) : 0.85;
            const double sa_quad_b   = (xattn_hd64_dense_cyc > xattn_hd64_sparse_cyc)
                                     ? ((double)(xattn_hd64_dense_cyc - xattn_hd64_sparse_cyc) / skip_frac)
                                     : (double)xattn_hd64_dense_cyc;
            const double sa_lin_b    = ((double)xattn_hd64_dense_cyc > sa_quad_b)
                                     ? ((double)xattn_hd64_dense_cyc - sa_quad_b) : 0.0;
            const double h_scale     = 32.0 / (double)xattn_bench_nh;
            const double s_ratio     = 3510.0 / (double)xattn_bench_S;
            const double b2_ratio    = (55.0 / 20.0) * (55.0 / 20.0);
            const double proj_sa_den = h_scale * (sa_lin_b * s_ratio + sa_quad_b * b2_ratio);
            const double proj_sa_sp  = h_scale * (sa_lin_b * s_ratio + sa_quad_b * b2_ratio * xattn_hd64_kept_frac);
            const double step_4t_den = 28.0 * (proj_lin_1l + proj_sa_den);
            const double step_4t_sp  = 28.0 * (proj_lin_1l + proj_sa_sp);
            const double s_4t_den    = step_4t_den / 2.0e9;
            const double s_4t_sp     = step_4t_sp  / 2.0e9;

            int ok = (rc_blk == Q4_OK && rc_sa == Q4_OK && nans == 0 && oob == 0 && cyc_blk > 0ULL);
            printf("[V22-VID] %-25s D=2048 32x64 FFN=8192 S=%lu 4T blk=%llu (sa=%llu) oob=%d %s\n",
                   "LTX2B_FULLWIDTH_S128_4T", (unsigned long)S, cyc_blk, cyc_sa, oob,
                   ok ? "PASS" : "FAIL");
            printf("[V22-VID] %-25s 28L S=3510 4T@2GHz: sa_1L(den=%.0fM sp=%.0fM %.2fx) step(den=%.2fs sp=%.2fs 4st=%.2fs) %s\n",
                   "LTX2B_28L_S3510_PROJ",
                   proj_sa_den / 1.0e6, proj_sa_sp / 1.0e6,
                   proj_sa_sp ? (proj_sa_den / proj_sa_sp) : 0.0,
                   s_4t_den, s_4t_sp, 4.0 * s_4t_sp, ok ? "PASS" : "FAIL");
            if (!ok) fails++;
        }

        free(scr); free(qkn); free(sin_t); free(cos_t); free(mod); free(ctx); free(x_vid);
        vid_free_w4_mat(&w_ffout); vid_free_w4_mat(&w_ffin); vid_free_w4_mat(&w_dd);
    }

    sim_pool_stop_mt(sess);
    return fails;
}

/* =========================================================================
 * Test 13: #1494 Hexagon Silicon-Hazard Hardening & 12 MiB v85 VTCM Headroom
 * ========================================================================= */

static int v85_check_sec_page(uintptr_t base_va, size_t off, size_t sz, size_t budget) {
    const size_t guard = Q4_IMG_VTCM_HMX_GUARD_BYTES;
    if (off + sz + guard > budget) return 0;
    uintptr_t s = base_va + (uintptr_t)off;
    uintptr_t e = s + (uintptr_t)sz + (uintptr_t)guard - 1u;
    return ((s >> 22) == (e >> 22)) ? 1 : 0;
}

static int v85_verify_gemm_layout_tlb(const q4_img_gemm_vtcm_layout_t *L,
                                      uintptr_t base_va, size_t budget) {
    if (!L || !L->valid || L->total_bytes > budget) return 0;
    const uint32_t n_act = L->n_m_slots * L->n_k_tiles;
    for (uint32_t i = 0u; i < n_act; i++) {
        if (!v85_check_sec_page(base_va, L->off_act[i], L->act_slot_bytes, budget)) return 0;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        if (!v85_check_sec_page(base_va, L->off_wgt[i], L->wgt_slot_bytes, budget)) return 0;
        if (!v85_check_sec_page(base_va, L->off_out[i], L->out_slot_bytes, budget)) return 0;
        if (!v85_check_sec_page(base_va, L->off_bias[i], L->bias_slot_bytes, budget)) return 0;
    }
    return 1;
}

static double v85_gelu_tanh_ref(double x) {
    const double c1 = 0.7978845608028654; /* sqrt(2/pi) */
    double u = c1 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + tanh(u));
}

static int test_v85_vtcm_and_hazards(void) {
    int fails = 0;

    /* 13a. Pure-ASM zero-spill GELU (n=32, 64, 256; out-of-place & in-place + extremes) */
    {
        float x[256]    __attribute__((aligned(128)));
        float y_oop[256] __attribute__((aligned(128)));
        float y_inp[256] __attribute__((aligned(128)));
        static const float edges[16] = {
            -50.0f, -15.0f, -12.0f, -6.0f, -3.5f, -1.0f, -0.25f, -0.01f,
              0.0f,   0.01f,  0.25f,  1.0f,  3.5f,  6.0f,  12.0f,  50.0f
        };
        for (uint32_t i = 0u; i < 16u; i++) x[i] = edges[i];
        for (uint32_t i = 16u; i < 256u; i++) x[i] = rng_f32(-6.0f, 6.0f);

        float max_err = 0.0f;
        int nans = 0, ip_mismatch = 0;
        const uint32_t ns[3] = { 32u, 64u, 256u };
        for (int ni = 0; ni < 3; ni++) {
            uint32_t n = ns[ni];
            memset(y_oop, 0, sizeof(y_oop));
            memcpy(y_inp, x, (size_t)n * sizeof(float));
            q4_img_hvx_gelu_approx_f32_v81(y_oop, x, n);
            q4_img_hvx_gelu_approx_f32_v81(y_inp, y_inp, n);
            for (uint32_t i = 0u; i < n; i++) {
                if (!isfinite(y_oop[i]) || !isfinite(y_inp[i])) nans++;
                if (memcmp(&y_oop[i], &y_inp[i], 4u) != 0) ip_mismatch++;
                double ref = v85_gelu_tanh_ref((double)x[i]);
                float err = fabsf(y_oop[i] - (float)ref);
                if (err > max_err) max_err = err;
            }
        }
        int ok = (nans == 0 && ip_mismatch == 0 && max_err <= 2.0e-4f);
        printf("[V85-VTCM] %-26s max_err=%.2e ip_diff=%d nan=%d %s\n",
               "GELU_APPROX_ASM_PARITY", max_err, ip_mismatch, nans, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* 13b. Pure-ASM OCR stem0 & dw1d (0 .cur->.qf32) + leaf zero-spill helpers */
    {
        float w9[9 * 32] __attribute__((aligned(128)));
        float b32[32]    __attribute__((aligned(128)));
        float dst32[32]  __attribute__((aligned(128)));
        uint32_t x9[9];
        for (uint32_t i = 0u; i < 9u * 32u; i++) w9[i] = rng_f32(-0.4f, 0.4f);
        for (uint32_t i = 0u; i < 32u; i++) b32[i] = rng_f32(-0.5f, 0.5f);

        float stem0_merr = 0.0f;
        int stem0_nans = 0;
        for (int p = 0; p < 32; p++) {
            float xf[9];
            for (int k = 0; k < 9; k++) {
                xf[k] = rng_f32(-1.5f, 1.5f);
                memcpy(&x9[k], &xf[k], 4u);
            }
            q4_img_hvx_ocr_stem0_pix32_v81(dst32, x9, w9, b32);
            for (uint32_t c = 0u; c < 32u; c++) {
                double acc = (double)b32[c];
                for (int k = 0; k < 9; k++) acc += (double)xf[k] * (double)w9[(size_t)k * 32u + c];
                float ref = (float)v85_gelu_tanh_ref(acc);
                if (!isfinite(dst32[c])) stem0_nans++;
                float e = fabsf(dst32[c] - ref);
                if (e > stem0_merr) stem0_merr = e;
            }
        }

        const uint32_t T = 16u, D = 384u;
        float *x_td   = (float *)memalign(128u, (size_t)T * D * sizeof(float));
        float *w_9d   = (float *)memalign(128u, (size_t)9u * D * sizeof(float));
        float *b_d    = (float *)memalign(128u, (size_t)D * sizeof(float));
        float *y_td   = (float *)memalign(128u, (size_t)T * D * sizeof(float));
        float  z32[32] __attribute__((aligned(128)));
        memset(z32, 0, sizeof(z32));
        for (size_t i = 0u; i < (size_t)T * D; i++) x_td[i] = rng_f32(-1.2f, 1.2f);
        for (size_t i = 0u; i < (size_t)9u * D; i++) w_9d[i] = rng_f32(-0.25f, 0.25f);
        for (uint32_t c = 0u; c < D; c++) b_d[c] = rng_f32(-0.5f, 0.5f);

        float dw1d_merr = 0.0f;
        int dw1d_nans = 0;
        for (uint32_t t = 0u; t < T; t++) {
            for (uint32_t c = 0u; c < D; c += 32u) {
                const float *xp[9];
                for (int32_t k = 0; k < 9; k++) {
                    int32_t st = (int32_t)t + k - 4;
                    xp[k] = (st >= 0 && (uint32_t)st < T) ? (x_td + (size_t)st * D + c) : z32;
                }
                q4_img_hvx_ocr_dw1d_tap9_vec32_v81(y_td + (size_t)t * D + c,
                                                   x_td + (size_t)t * D + c,
                                                   b_d + c, xp, w_9d + c,
                                                   D * (uint32_t)sizeof(float));
            }
            for (uint32_t c = 0u; c < D; c++) {
                double acc = (double)x_td[(size_t)t * D + c] + (double)b_d[c];
                for (int32_t k = 0; k < 9; k++) {
                    int32_t st = (int32_t)t + k - 4;
                    if (st >= 0 && (uint32_t)st < T) {
                        acc += (double)w_9d[(size_t)k * D + c] * (double)x_td[(size_t)st * D + c];
                    }
                }
                float got = y_td[(size_t)t * D + c];
                if (!isfinite(got)) dw1d_nans++;
                float e = fabsf(got - (float)acc);
                if (e > dw1d_merr) dw1d_merr = e;
            }
        }
        free(y_td); free(b_d); free(w_9d); free(x_td);

        /* Verify exact bit-parity of the 3 zero-spill leaf helpers */
        int32_t a32[32] __attribute__((aligned(128)));
        int32_t s32[32] __attribute__((aligned(128)));
        int32_t r32[32];
        for (uint32_t i = 0u; i < 32u; i++) {
            a32[i] = (int32_t)(i * 1000u) - 12345;
            s32[i] = (int32_t)(i * 777u) - 5432;
            r32[i] = a32[i] + s32[i];
        }
        q4_img_hvx_add_i32x32_v81(a32, s32);
        int helper_diff = 0;
        for (uint32_t i = 0u; i < 32u; i++) {
            if (a32[i] != r32[i]) helper_diff++;
        }

        uint8_t u128[128] __attribute__((aligned(128)));
        uint8_t u128_ref[128];
        int8_t  s64[64]   __attribute__((aligned(64)));
        for (uint32_t i = 0u; i < 128u; i++) { u128[i] = (uint8_t)(i * 19u + 7u); u128_ref[i] = u128[i]; }
        q4_img_hvx_xor80_copy64_v81(s64, u128);
        for (uint32_t i = 0u; i < 64u; i++) {
            if ((uint8_t)s64[i] != (uint8_t)(u128_ref[i] ^ 0x80u)) helper_diff++;
        }
        for (uint32_t i = 0u; i < 128u; i++) {
            if (u128[i] != (uint8_t)(u128_ref[i] ^ 0x80u)) helper_diff++;
        }

        uint8_t qin[512]   __attribute__((aligned(128)));
        uint8_t qout[4096] __attribute__((aligned(128)));
        uint8_t qref[4096] __attribute__((aligned(128)));
        memset(qout, 0, sizeof(qout));
        memset(qref, 0, sizeof(qref));
        for (uint32_t i = 0u; i < 512u; i++) qin[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
        q4_img_hvx_pack_hd64_q_quad_u8_v81(qin, qout);
        HVX_Vector v0 = *(const HVX_Vector *)(const void *)(qin +   0u);
        HVX_Vector v1 = *(const HVX_Vector *)(const void *)(qin + 128u);
        HVX_Vector v2 = *(const HVX_Vector *)(const void *)(qin + 256u);
        HVX_Vector v3 = *(const HVX_Vector *)(const void *)(qin + 384u);
        HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -1);
        HVX_VectorPair p23 = Q6_W_vshuff_VVR(v3, v2, -1);
        HVX_VectorPair c01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -2);
        *(HVX_Vector *)(void *)(qref +    0u) = Q6_V_lo_W(c01);
        *(HVX_Vector *)(void *)(qref + 2048u) = Q6_V_hi_W(c01);
        if (memcmp(qout, qref, 128u) != 0 || memcmp(qout + 2048u, qref + 2048u, 128u) != 0) {
            helper_diff++;
        }

        int ok = (stem0_nans == 0 && stem0_merr <= 2.0e-4f &&
                  dw1d_nans == 0 && dw1d_merr <= 2.0e-5f && helper_diff == 0);
        printf("[V85-VTCM] %-26s stem0=%.2e dw1d=%.2e hlp_diff=%d %s\n",
               "OCR_ASM_AND_LEAF_HELPERS", stem0_merr, dw1d_merr, helper_diff, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* 13c. Ming-Image-0.2-Design FP8_E4M3 12 MiB (v85) vs 8 MiB (v81) vs 4 MiB (v79) vs 1 MiB */
    {
        const uintptr_t base_va = (uintptr_t)0x20010000u; /* non-4 MiB-aligned realistic base */
        const size_t budgets[4] = {
            (size_t)12u * 1024u * 1024u - 65536u, /* v85 12 MiB overlay */
            (size_t) 8u * 1024u * 1024u - 65536u, /* v81  8 MiB overlay */
            (size_t) 4u * 1024u * 1024u - 65536u, /* v79  4 MiB overlay */
            (size_t) 1u * 1024u * 1024u - 65536u  /* sim  1 MiB overlay */
        };
        q4_img_gemm_vtcm_layout_t *L =
            (q4_img_gemm_vtcm_layout_t *)memalign(64u, sizeof(*L));

        /* Ming w2 512px (M=1536, N=3840->60 blk64, K=10240) */
        uint32_t w2_mb[4], w2_kt[4], w2_chk[4];
        int w2_tlb_ok = 1;
        for (int ti = 0; ti < 4; ti++) {
            uint32_t chk = 0u; size_t vb = 0u;
            int pl = q4_img_gemm_select_fp8_w8a8_plan(L, base_va, budgets[ti],
                                                      1536u, 60u, 10240u,
                                                      1, 0, 0, 0, &chk, &vb);
            if (!pl || !v85_verify_gemm_layout_tlb(L, base_va, budgets[ti])) w2_tlb_ok = 0;
            w2_mb[ti]  = pl ? ((24u + L->n_m_slots - 1u) / L->n_m_slots) : 99u;
            w2_kt[ti]  = pl ? L->k_tile : 0u;
            w2_chk[ti] = chk;
        }

        /* Ming w1/w3 768px fused-SwiGLU (M=2048->32 m64, N=10240->160 blk64, K=3840, any_swiglu=1):
         * Requires single K-pass (n_k_passes==1) -> 12 MiB fits all 32 m64 slots (1.0x weight DMA!)
         * vs 2 M-batches (2.0x DMA) on 8 MiB and >=3 M-batches on 4 MiB! */
        uint32_t sw_mb[4], sw_kt[4], sw_chk[4];
        int sw_tlb_ok = 1;
        for (int ti = 0; ti < 4; ti++) {
            uint32_t chk = 0u; size_t vb = 0u;
            int pl = q4_img_gemm_select_fp8_w8a8_plan(L, base_va, budgets[ti],
                                                      2048u, 160u, 3840u,
                                                      1, 0, 0, 1, &chk, &vb);
            if (!pl || !v85_verify_gemm_layout_tlb(L, base_va, budgets[ti])) sw_tlb_ok = 0;
            sw_mb[ti]  = pl ? ((32u + L->n_m_slots - 1u) / L->n_m_slots) : 99u;
            sw_kt[ti]  = pl ? L->k_tile : 0u;
            sw_chk[ti] = chk;
        }

        /* Ming qkv (M=1536, N=11520->180 blk64, K=3840) */
        uint32_t qkv_mb[4], qkv_chk[4];
        int qkv_tlb_ok = 1;
        for (int ti = 0; ti < 4; ti++) {
            uint32_t chk = 0u; size_t vb = 0u;
            int pl = q4_img_gemm_select_fp8_w8a8_plan(L, base_va, budgets[ti],
                                                      1536u, 180u, 3840u,
                                                      1, 0, 0, 0, &chk, &vb);
            if (!pl || !v85_verify_gemm_layout_tlb(L, base_va, budgets[ti])) qkv_tlb_ok = 0;
            qkv_mb[ti]  = pl ? ((24u + L->n_m_slots - 1u) / L->n_m_slots) : 99u;
            qkv_chk[ti] = chk;
        }

        /* Explicit #894 4 MiB section guard check on Q8_G64 (nm=32,kt=1024 -> 4 MiB+8 KiB MUST reject!) */
        int rej_4m = q4_img_gemm_plan_vtcm_w8a8(L, base_va, budgets[0], 1024u, 32u, 1u, 1, 0u, 0);
        int acc_3m = q4_img_gemm_plan_vtcm_w8a8(L, base_va, budgets[0], 1024u, 24u, 1u, 1, 0u, 0);
        int acc_3m_tlb = acc_3m ? v85_verify_gemm_layout_tlb(L, base_va, budgets[0]) : 0;

        int ok = (w2_tlb_ok && sw_tlb_ok && qkv_tlb_ok &&
                  w2_mb[0] == 1u && w2_kt[0] == 5120u && w2_kt[0] > w2_kt[1] && w2_kt[1] > w2_kt[2] &&
                  sw_mb[0] == 1u && sw_mb[1] == 2u && sw_mb[2] >= 3u &&
                  qkv_mb[0] == 1u && qkv_chk[0] >= 6u && qkv_chk[0] > qkv_chk[1] &&
                  rej_4m == 0 && acc_3m == 1 && acc_3m_tlb == 1);
        printf("[V85-VTCM] %-26s w2_512(12M:mb=%u/kt=%u/b=%u 8M:kt=%u 4M:kt=%u) sw768(mb=%u/%u/%u/1M:%u) qkv_b=%u/%u g64_4m=%d/%d %s\n",
               "MING_FP8_12M_VS_8M_VS_4M",
               (unsigned)w2_mb[0], (unsigned)w2_kt[0], (unsigned)w2_chk[0],
               (unsigned)w2_kt[1], (unsigned)w2_kt[2],
               (unsigned)sw_mb[0], (unsigned)sw_mb[1], (unsigned)sw_mb[2], (unsigned)sw_mb[3],
               (unsigned)qkv_chk[0], (unsigned)qkv_chk[1], rej_4m, acc_3m,
               ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(L);
    }

    /* 13d. Waraqa OCR stem.7 (128->128, k_pad128=1152, n_pairs=2, sp_out=4096) 12M/8M/4M/1M */
    {
        const uintptr_t base_va = (uintptr_t)0x20010000u;
        size_t tot12 = 0u, tot8 = 0u, tot4 = 0u, tot1 = 0u;
        uint32_t m12 = q4_img_ocr_select_conv_m64(base_va, (size_t)12u * 1024u * 1024u - 65536u,
                                                  1152u, 2u, 4096u, &tot12);
        uint32_t m8  = q4_img_ocr_select_conv_m64(base_va, (size_t) 8u * 1024u * 1024u - 65536u,
                                                  1152u, 2u, 4096u, &tot8);
        uint32_t m4  = q4_img_ocr_select_conv_m64(base_va, (size_t) 4u * 1024u * 1024u - 65536u,
                                                  1152u, 2u, 4096u, &tot4);
        uint32_t m1  = q4_img_ocr_select_conv_m64(base_va, (size_t) 1u * 1024u * 1024u - 65536u,
                                                  1152u, 2u, 4096u, &tot1);
        int ok = (m12 == 64u && m8 == 32u && m4 == 16u && m1 >= 8u && m1 <= 16u);
        printf("[V85-VTCM] %-26s m64(12M=%u[%.2fM],8M=%u[%.2fM],4M=%u[%.2fM],1M=%u[%.2fM]) %s\n",
               "WARAQA_OCR_12M_VS_8M_4M",
               (unsigned)m12, (double)tot12 / 1048576.0,
               (unsigned)m8,  (double)tot8  / 1048576.0,
               (unsigned)m4,  (double)tot4  / 1048576.0,
               (unsigned)m1,  (double)tot1  / 1048576.0,
               ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* 13e. 4,096 randomized non-4 MiB-aligned 12 MiB (3-page) TLB stress: GEMM + 192-blk Attention */
    {
        const size_t bud12 = (size_t)12u * 1024u * 1024u - 65536u;
        q4_img_gemm_vtcm_layout_t *GL =
            (q4_img_gemm_vtcm_layout_t *)memalign(64u, sizeof(*GL));
        q4_img_attn_res_vtcm_t *AL =
            (q4_img_attn_res_vtcm_t *)memalign(64u, sizeof(*AL));
        int tlb_errs = 0, plan_errs = 0;
        for (uint32_t it = 0u; it < 4096u; it++) {
            /* Spread base_va arbitrarily across 4 MiB page boundaries (64B..4MiB-64B offsets) */
            uintptr_t bva = (uintptr_t)(0x20000000u + (((it * 2654435761u) >> 10) & 0x003FFF80u));
            /* (1) Ming FP8 kt=5120 nm=24 */
            if (!q4_img_gemm_plan_vtcm_w8a8(GL, bva, bud12, 5120u, 24u, 1u, 0, 1280u * 1024u, 1)) {
                plan_errs++;
            } else if (!v85_verify_gemm_layout_tlb(GL, bva, bud12)) {
                tlb_errs++;
            }
            /* (2) Ming FP8 kt=6144 nm=16 (new 6144 K-tile tier!) */
            if (!q4_img_gemm_plan_vtcm_w8a8(GL, bva, bud12, 6144u, 16u, 1u, 0, 1536u * 1024u, 1)) {
                plan_errs++;
            } else if (!v85_verify_gemm_layout_tlb(GL, bva, bud12)) {
                tlb_errs++;
            }
            /* (3) 12 MiB v85 SageAttention hd=64 @ S=12,288 (192 blocks, batch_g=8) */
            if (!q4_img_attn_plan_vtcm_resident_hd64_g(AL, bva, bud12, 192u, 8u, 1)) {
                plan_errs++;
            } else {
                if (!v85_check_sec_page(bva, AL->off_q_crot, 4096u, bud12) ||
                    !v85_check_sec_page(bva, AL->off_bias_id, 2048u, bud12)) tlb_errs++;
                for (uint32_t blk = 0u; blk < 192u; blk++) {
                    if (!v85_check_sec_page(bva, AL->off_k_blk[blk], 4096u, bud12) ||
                        !v85_check_sec_page(bva, AL->off_v_blk[blk], 8192u, bud12) ||
                        !v85_check_sec_page(bva, AL->off_b_blk[blk], 2048u, bud12)) {
                        tlb_errs++;
                        break;
                    }
                }
            }
        }
        int ok = (plan_errs == 0 && tlb_errs == 0);
        printf("[V85-VTCM] %-26s iters=4096 plan_err=%d tlb_err=%d attn_192blk=%.2fM %s\n",
               "V85_12M_3PAGE_TLB_STRESS", plan_errs, tlb_errs,
               (double)AL->total_bytes / 1048576.0, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        free(AL);
        free(GL);
    }

    return fails;
}

/* =========================================================================
 * Test 13: v3.0.2 Zero-Memcpy Out-of-Place HVX Kernels, HVX Copy/Zero,
 *          S3-DiT Direct-B6 / Multi-Chunk Commit & DSP-Side ZERO_MASKED_X
 * ========================================================================= */

static int test_v302_dsp_perf_kernels(q4_img_session_t *sess) {
    int fails = 0;

    /* 13a. q4_img_hvx_rmsnorm_res_add_out_f32_v81: edge dims 32, 64, 3840 (oop & in-place) + A/B pcycles */
    {
        const uint32_t dims[3] = { 32u, 64u, 3840u };
        float max_e_ref = 0.0f, max_e_old = 0.0f;
        int nans = 0;
        unsigned long long cyc_old = 0ULL, cyc_new = 0ULL;
        for (int di = 0; di < 3; di++) {
            const uint32_t D = dims[di];
            const float inv_d = 1.0f / (float)D;
            const float eps = 1e-5f;
            float *x_in   = (float *)memalign(128u, (size_t)D * sizeof(float));
            float *y_in   = (float *)memalign(128u, (size_t)D * sizeof(float));
            float *eff_w  = (float *)memalign(128u, (size_t)D * sizeof(float));
            float *dst_ip = (float *)memalign(128u, (size_t)D * sizeof(float));
            float *dst_oo = (float *)memalign(128u, (size_t)D * sizeof(float));
            float *dst_rf = (float *)memalign(128u, (size_t)D * sizeof(float));
            for (uint32_t i = 0u; i < D; i++) {
                x_in[i]  = rng_f32(-3.0f, 3.0f);
                y_in[i]  = rng_f32(-2.0f, 2.0f);
                eff_w[i] = rng_f32(-1.5f, 1.5f);
            }
            double ss = 0.0;
            for (uint32_t i = 0u; i < D; i++) ss += (double)y_in[i] * (double)y_in[i];
            float inv = 1.0f / sqrtf((float)(ss / (double)D) + eps);
            for (uint32_t i = 0u; i < D; i++) dst_rf[i] = x_in[i] + y_in[i] * inv * eff_w[i];

            /* Old path: memcpy(dst_ip, x_in) + in-place rmsnorm_res_add */
            unsigned long long c0 = hexagon_sim_read_pcycles();
            memcpy(dst_ip, x_in, (size_t)D * sizeof(float));
            q4_img_hvx_rmsnorm_res_add_f32_v81(dst_ip, y_in, eff_w, D, inv_d, eps);
            if (D == 3840u) cyc_old = hexagon_sim_read_pcycles() - c0;

            /* New path: fused out-of-place rmsnorm_res_add_out (0 memcpy!) */
            q4_img_rnres_out_arg_t ra = { dst_oo, x_in, y_in, eff_w, D, inv_d, eps };
            c0 = hexagon_sim_read_pcycles();
            q4_img_hvx_rmsnorm_res_add_out_f32_v81(&ra);
            if (D == 3840u) cyc_new = hexagon_sim_read_pcycles() - c0;

            for (uint32_t i = 0u; i < D; i++) {
                if (isnan(dst_oo[i])) nans++;
                float er = fabsf(dst_oo[i] - dst_rf[i]);
                float eo = fabsf(dst_oo[i] - dst_ip[i]);
                if (er > max_e_ref) max_e_ref = er;
                if (eo > max_e_old) max_e_old = eo;
            }
            /* Also verify aliasing dst == x_in works identically */
            memcpy(dst_oo, x_in, (size_t)D * sizeof(float));
            q4_img_rnres_out_arg_t ra_ip = { dst_oo, dst_oo, y_in, eff_w, D, inv_d, eps };
            q4_img_hvx_rmsnorm_res_add_out_f32_v81(&ra_ip);
            for (uint32_t i = 0u; i < D; i++) {
                float eo = fabsf(dst_oo[i] - dst_ip[i]);
                if (eo > max_e_old) max_e_old = eo;
            }
            free(dst_rf); free(dst_oo); free(dst_ip); free(eff_w); free(y_in); free(x_in);
        }
        int ok = (nans == 0 && max_e_ref < 1e-5f && max_e_old == 0.0f);
        printf("[V302] %-26s ref=%.2e diff_old=%.1e old=%llu new=%llu cyc (%.2fx) %s\n",
               "HVX_RNRES_OUT_32_64_3840", max_e_ref, max_e_old, cyc_old, cyc_new,
               (double)cyc_old / (double)(cyc_new ? cyc_new : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* 13b. q4_img_hvx_gate_res_add_out_f32_v81: edge dims 32, 3840 + A/B pcycles */
    {
        const uint32_t dims[2] = { 32u, 3840u };
        float max_e_ref = 0.0f, max_e_old = 0.0f;
        unsigned long long cyc_old = 0ULL, cyc_new = 0ULL;
        for (int di = 0; di < 2; di++) {
            const uint32_t D = dims[di];
            float *x_in   = (float *)memalign(128u, (size_t)D * sizeof(float));
            float *gate   = (float *)memalign(128u, (size_t)D * sizeof(float));
            float *y_in   = (float *)memalign(128u, (size_t)D * sizeof(float));
            float *dst_ip = (float *)memalign(128u, (size_t)D * sizeof(float));
            float *dst_oo = (float *)memalign(128u, (size_t)D * sizeof(float));
            for (uint32_t i = 0u; i < D; i++) {
                x_in[i] = rng_f32(-3.0f, 3.0f);
                gate[i] = rng_f32(-1.0f, 1.0f);
                y_in[i] = rng_f32(-2.0f, 2.0f);
            }
            unsigned long long c0 = hexagon_sim_read_pcycles();
            memcpy(dst_ip, x_in, (size_t)D * sizeof(float));
            q4_hvx_gate_res_add_f32_v81(dst_ip, gate, y_in, D);
            if (D == 3840u) cyc_old = hexagon_sim_read_pcycles() - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_img_hvx_gate_res_add_out_f32_v81(dst_oo, x_in, gate, y_in, D);
            if (D == 3840u) cyc_new = hexagon_sim_read_pcycles() - c0;

            for (uint32_t i = 0u; i < D; i++) {
                float ref = x_in[i] + gate[i] * y_in[i];
                float er  = fabsf(dst_oo[i] - ref);
                float eo  = fabsf(dst_oo[i] - dst_ip[i]);
                if (er > max_e_ref) max_e_ref = er;
                if (eo > max_e_old) max_e_old = eo;
            }
            free(dst_oo); free(dst_ip); free(y_in); free(gate); free(x_in);
        }
        int ok = (max_e_ref < 1e-5f && max_e_old == 0.0f);
        printf("[V302] %-26s ref=%.2e diff_old=%.1e old=%llu new=%llu cyc (%.2fx) %s\n",
               "HVX_GATERES_OUT_32_3840", max_e_ref, max_e_old, cyc_old, cyc_new,
               (double)cyc_old / (double)(cyc_new ? cyc_new : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* 13c. q4_img_hvx_copy_f32_v81 & q4_img_hvx_zero_f32_v81 (32, 64, 96, 3840 + OOB canary) */
    {
        const uint32_t ns[4] = { 32u, 64u, 96u, 3840u };
        const uint32_t canary = 0x3020CAFEu;
        int bad = 0, oob = 0;
        unsigned long long cyc_mc = 0ULL, cyc_hvx = 0ULL;
        for (int ni = 0; ni < 4; ni++) {
            const uint32_t N = ns[ni];
            float *src = (float *)memalign(128u, (size_t)N * sizeof(float));
            float *dst = (float *)memalign(128u, (size_t)(N + 32u) * sizeof(float));
            float *ref = (float *)memalign(128u, (size_t)N * sizeof(float));
            for (uint32_t i = 0u; i < N; i++) src[i] = rng_f32(-5.0f, 5.0f);
            for (uint32_t i = 0u; i < N + 32u; i++) memcpy(&dst[i], &canary, 4u);

            unsigned long long c0 = hexagon_sim_read_pcycles();
            memcpy(ref, src, (size_t)N * sizeof(float));
            if (N == 3840u) cyc_mc = hexagon_sim_read_pcycles() - c0;

            c0 = hexagon_sim_read_pcycles();
            q4_img_hvx_copy_f32_v81(dst, src, N);
            if (N == 3840u) cyc_hvx = hexagon_sim_read_pcycles() - c0;

            if (memcmp(dst, ref, (size_t)N * sizeof(float)) != 0) bad++;
            for (uint32_t i = N; i < N + 32u; i++) {
                uint32_t v = 0u; memcpy(&v, &dst[i], 4u);
                if (v != canary) oob++;
            }

            q4_img_hvx_zero_f32_v81(dst, N);
            for (uint32_t i = 0u; i < N; i++) {
                uint32_t v = 0u; memcpy(&v, &dst[i], 4u);
                if (v != 0u) bad++;
            }
            for (uint32_t i = N; i < N + 32u; i++) {
                uint32_t v = 0u; memcpy(&v, &dst[i], 4u);
                if (v != canary) oob++;
            }
            free(ref); free(dst); free(src);
        }
        int ok = (bad == 0 && oob == 0);
        printf("[V302] %-26s bad=%d oob=%d memcpy=%llu hvx=%llu cyc (%.2fx) %s\n",
               "HVX_COPY_ZERO_32_96_3840", bad, oob, cyc_mc, cyc_hvx,
               (double)cyc_mc / (double)(cyc_hvx ? cyc_hvx : 1ULL), ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* 13d. S3-DiT single-chunk direct B6 vs multi-chunk 8T HVX commit + ZERO_MASKED_X + preemption rollback */
    {
        const uint32_t n_tot = 64u, H = 256u, M_mlp = 1024u, nh = 2u;
        float   *x_init = (float   *)memalign(128u, (size_t)n_tot * H * sizeof(float));
        float   *x_1c   = (float   *)memalign(128u, (size_t)n_tot * H * sizeof(float));
        float   *x_mc   = (float   *)memalign(128u, (size_t)n_tot * H * sizeof(float));
        float   *x_ref  = (float   *)memalign(128u, (size_t)n_tot * H * sizeof(float));
        float   *x_pre  = (float   *)memalign(128u, (size_t)n_tot * H * sizeof(float));
        float   *mod    = (float   *)memalign(128u, (size_t)4u * H * sizeof(float));
        float   *an1    = (float   *)memalign(128u, (size_t)H * sizeof(float));
        float   *an2    = (float   *)memalign(128u, (size_t)H * sizeof(float));
        float   *fn1    = (float   *)memalign(128u, (size_t)H * sizeof(float));
        float   *fn2    = (float   *)memalign(128u, (size_t)H * sizeof(float));
        uint8_t *kmask  = (uint8_t *)memalign(128u, n_tot);
        float   *w_f    = (float   *)memalign(128u, (size_t)3u * H * M_mlp * sizeof(float));
        /* Big scratch -> single-chunk Phase B; tight scratch -> forces 2-chunk Phase B! */
        const size_t scr_big = 2u * 1024u * 1024u;
        const size_t scr_mc  = 4u * (size_t)H * sizeof(float)
                             + 4u * (size_t)n_tot * H * sizeof(float) + 2048u;
        uint8_t *scr = (uint8_t *)memalign(128u, scr_big);

        for (size_t i = 0u; i < (size_t)n_tot * H; i++) x_init[i] = rng_f32(-1.2f, 1.2f);
        for (uint32_t i = 0u; i < 4u * H; i++) mod[i] = rng_f32(-0.3f, 0.3f);
        for (uint32_t i = 0u; i < H; i++) {
            an1[i] = rng_f32(0.8f, 1.2f); an2[i] = rng_f32(0.8f, 1.2f);
            fn1[i] = rng_f32(0.8f, 1.2f); fn2[i] = rng_f32(0.8f, 1.2f);
        }
        for (uint32_t t = 0u; t < n_tot; t++) kmask[t] = (t < 48u) ? 1u : 0u;

        const uint32_t wr[5] = { 3u * H, H, M_mlp, M_mlp, H };
        const uint32_t wc[5] = { H,      H, H,     H,     M_mlp };
        uint8_t *wb[5];
        for (int wi = 0; wi < 5; wi++) {
            float inv_s = 1.0f / sqrtf((float)wc[wi]);
            for (size_t i = 0u; i < (size_t)wr[wi] * wc[wi]; i++) w_f[i] = rng_f32(-inv_s, inv_s);
            wb[wi] = pack_fp8_e4m3_weights(w_f, wr[wi], wc[wi], 0u);
        }

        q4_img_s3_block_params_t sp;
        memset(&sp, 0, sizeof(sp));
        sp.mod_va        = (uint64_t)(uintptr_t)mod;
        sp.attn_norm1_va = (uint64_t)(uintptr_t)an1;
        sp.attn_norm2_va = (uint64_t)(uintptr_t)an2;
        sp.ffn_norm1_va  = (uint64_t)(uintptr_t)fn1;
        sp.ffn_norm2_va  = (uint64_t)(uintptr_t)fn2;
        sp.kv_mask_va    = (uint64_t)(uintptr_t)kmask;
        sp.scratch_va    = (uint64_t)(uintptr_t)scr;
        sp.n_tot         = n_tot;
        sp.hidden_size   = H;
        sp.mlp_dim       = M_mlp;
        sp.n_heads       = nh;
        sp.head_dim      = 128u;
        sp.has_adaln     = 1u;
        sp.attn_mode     = Q4_IMG_ATTN_FULL;
        sp.norm_eps      = 1e-5f;
        q4_img_weight_ref_t *wrefs[5] = { &sp.w_qkv, &sp.w_o, &sp.w_w1, &sp.w_w3, &sp.w_w2 };
        for (int wi = 0; wi < 5; wi++) {
            wrefs[wi]->base_va64   = (uint64_t)(uintptr_t)wb[wi];
            wrefs[wi]->n_rows      = wr[wi];
            wrefs[wi]->k_cols      = wc[wi];
            wrefs[wi]->qtype       = Q4_IMG_QT_FP8_E4M3;
            wrefs[wi]->layout_mode = Q4_LAYOUT_ROW_MAJOR;
        }

        /* 1. Reference C with ZERO_MASKED_X */
        memcpy(x_ref, x_init, (size_t)n_tot * H * sizeof(float));
        sp.x_va          = (uint64_t)(uintptr_t)x_ref;
        sp.scratch_bytes = (uint64_t)scr_big;
        sp.flags         = Q4_IMG_OP_FLAG_REF_C | Q4_IMG_BLK_FLAG_ZERO_MASKED_X;
        int rc_ref = q4_img_s3_block_run(sess, &sp);

        /* 2. Single-chunk HMX/HVX direct B6 + ZERO_MASKED_X */
        memcpy(x_1c, x_init, (size_t)n_tot * H * sizeof(float));
        sp.x_va          = (uint64_t)(uintptr_t)x_1c;
        sp.scratch_bytes = (uint64_t)scr_big;
        sp.flags         = Q4_IMG_BLK_FLAG_ZERO_MASKED_X;
        int rc_1c = q4_img_s3_block_run(sess, &sp);

        /* 3. Multi-chunk HMX/HVX (tight scratch forces 2 chunks -> 8T HVX copy commit!) */
        memcpy(x_mc, x_init, (size_t)n_tot * H * sizeof(float));
        sp.x_va          = (uint64_t)(uintptr_t)x_mc;
        sp.scratch_bytes = (uint64_t)scr_mc;
        sp.flags         = Q4_IMG_BLK_FLAG_ZERO_MASKED_X;
        int rc_mc = q4_img_s3_block_run(sess, &sp);

        /* 4. Multi-chunk preemption on 2nd FFN chunk (check #4): x_pre must stay bit-exact! */
        memcpy(x_pre, x_init, (size_t)n_tot * H * sizeof(float));
        sp.x_va                = (uint64_t)(uintptr_t)x_pre;
        sp.scratch_bytes       = (uint64_t)scr_mc;
        sp.flags               = Q4_IMG_BLK_FLAG_ZERO_MASKED_X;
        sess->yield_trigger_after = 4u;
        sess->yield_checks_seen   = 0u;
        int rc_pre = q4_img_s3_block_run(sess, &sp);
        sess->yield_trigger_after = 0u;
        sess->yield_checks_seen   = 0u;
        sess->preempt_flags       = 0u;

        /* 5. Flag-disjointness proof (#2074): setting ALL Q4_IMG_BLK_FLAG_* (bits 12..15)
         *    must be 0-ULP bit-identical to ZERO_MASKED_X alone (must NOT trigger MOD_PREACT bit 8!),
         *    while explicit Q4_IMG_S3_FLAG_MOD_PREACT genuinely changes output (non-vacuous!). */
        float *x_res    = (float *)memalign(128u, (size_t)n_tot * H * sizeof(float));
        float *x_preact = (float *)memalign(128u, (size_t)n_tot * H * sizeof(float));
        memcpy(x_res,    x_init, (size_t)n_tot * H * sizeof(float));
        memcpy(x_preact, x_init, (size_t)n_tot * H * sizeof(float));
        sp.x_va          = (uint64_t)(uintptr_t)x_res;
        sp.scratch_bytes = (uint64_t)scr_big;
        sp.flags         = Q4_IMG_BLK_FLAGS_ALL;
        int rc_res = q4_img_s3_block_run(sess, &sp);

        sp.x_va  = (uint64_t)(uintptr_t)x_preact;
        sp.flags = Q4_IMG_S3_FLAG_MOD_PREACT | Q4_IMG_BLK_FLAG_ZERO_MASKED_X;
        int rc_pa = q4_img_s3_block_run(sess, &sp);

        const int res_exact    = (rc_res == Q4_OK && memcmp(x_res, x_1c, (size_t)n_tot * H * sizeof(float)) == 0);
        const int preact_diffs = (rc_pa  == Q4_OK && memcmp(x_preact, x_1c, (size_t)n_tot * H * sizeof(float)) != 0);
        const int bits_ok      = ((Q4_IMG_BLK_FLAGS_ALL &
                                   (Q4_IMG_S3_FLAG_MOD_PREACT | Q4_IMG_TE_FLAG_BIDIRECTIONAL |
                                    Q4_IMG_TE_VALID_KV_MASK | Q4_IMG_OP_FLAG_GELU_APPROX | 0x1Fu)) == 0u);
        free(x_preact);
        free(x_res);

        double cos_ref = 0.0; float merr_ref = 0.0f; int nans = 0;
        compute_metrics(x_1c, x_ref, (size_t)48u * H, &cos_ref, &merr_ref, &nans);
        float diff_1c_mc = 0.0f;
        for (size_t i = 0u; i < (size_t)n_tot * H; i++) {
            float e = fabsf(x_1c[i] - x_mc[i]);
            if (e > diff_1c_mc) diff_1c_mc = e;
        }
        int masked_nz = 0;
        for (uint32_t t = 48u; t < n_tot; t++) {
            for (uint32_t d = 0u; d < H; d++) {
                if (x_1c[(size_t)t * H + d] != 0.0f || x_mc[(size_t)t * H + d] != 0.0f) masked_nz++;
            }
        }
        int pre_exact = (memcmp(x_pre, x_init, (size_t)n_tot * H * sizeof(float)) == 0);
        int ok = (rc_ref == Q4_OK && rc_1c == Q4_OK && rc_mc == Q4_OK &&
                  rc_pre == Q4_IMG_ERR_PREEMPTED && pre_exact &&
                  res_exact && preact_diffs && bits_ok &&
                  nans == 0 && masked_nz == 0 && cos_ref >= 0.999 && diff_1c_mc < 1e-5f);
        printf("[V302] %-26s cos=%.6f mc_diff=%.1e mask_nz=%d pre_rc=%d atomic=%d res0ulp=%d pa_diff=%d %s\n",
               "S3_DIRECTB6_MC_MASK_PRE", cos_ref, diff_1c_mc, masked_nz, rc_pre, pre_exact,
               res_exact, preact_diffs, ok ? "PASS" : "FAIL");
        if (!ok) fails++;

        for (int wi = 0; wi < 5; wi++) free(wb[wi]);
        free(scr); free(w_f); free(kmask);
        free(fn2); free(fn1); free(an2); free(an1); free(mod);
        free(x_pre); free(x_ref); free(x_mc); free(x_1c); free(x_init);
    }

    return fails;
}

/* =========================================================================
 * Test 12: Moonshot I1 (vlut16 exp2_f16_le0_x2 65,536-pattern exhaustive +
 *          direct interleaved S->P) & I3 (Vectorized FP8_E4M3 Finite-Scale Guard)
 * ========================================================================= */
static int test_v7_moonshot_dsp_kernels(q4_img_session_t *sess) {
    int fails = 0;

    /* 12a. Exhaustive 65,536-pattern FP16 verification of q4_img_hvx_exp2_f16_le0_x2_v81:
     *   - Exact max_rel_err <= 0.001 (0.088%) on [-14.0, 0.0]
     *   - 0 NaN/Inf outputs across ALL 65,536 patterns (incl. all 2,046 qNaN/sNaN & +/-Inf!)
     *   - 0 negative outputs, 0 subnormal outputs (< 0x0400 flushed cleanly to 0x0000)
     *   - All x >= 0 (incl. +Inf) clamp cleanly to 1.0h (0x3C00) */
    {
        uint16_t x0[64] __attribute__((aligned(128)));
        uint16_t x1[64] __attribute__((aligned(128)));
        uint16_t p0[64] __attribute__((aligned(128)));
        uint16_t p1[64] __attribute__((aligned(128)));
        double max_rel = 0.0;
        int bad_nan = 0, bad_neg = 0, bad_sub = 0, bad_pos = 0, bad_under = 0;
        unsigned long long cyc_tot = 0ULL;

        for (uint32_t base = 0u; base < 65536u; base += 128u) {
            for (uint32_t i = 0u; i < 64u; i++) {
                x0[i] = (uint16_t)(base + i);
                x1[i] = (uint16_t)(base + 64u + i);
            }
            unsigned long long c0 = hexagon_sim_read_pcycles();
            q4_img_hvx_exp2_f16_le0_x2_v81(x0, x1, p0, p1);
            cyc_tot += hexagon_sim_read_pcycles() - c0;

            for (uint32_t i = 0u; i < 128u; i++) {
                const uint16_t xin = (uint16_t)(base + i);
                const uint16_t pout = (i < 64u) ? p0[i] : p1[i - 64u];
                const uint16_t exp_u = (pout >> 10) & 0x1Fu;
                if (exp_u == 0x1Fu) bad_nan++;
                if ((pout & 0x8000u) != 0u) bad_neg++;
                if (pout != 0u && pout < 0x0400u) bad_sub++;

                const uint16_t in_exp = (xin >> 10) & 0x1Fu;
                const uint16_t in_man = xin & 0x03FFu;
                if (in_exp == 0x1Fu && in_man != 0u) {
                    /* Every +/-NaN MUST clamp to exact 0x0000 (0/2046 leaks!) */
                    if (pout != 0u) bad_nan++;
                } else if (xin == 0xFC00u) {
                    /* -Inf MUST map to 0x0000 */
                    if (pout != 0u) bad_under++;
                } else if ((xin & 0x8000u) == 0u || xin == 0x8000u) {
                    /* All x >= 0 (incl. +0, -0, +Inf) -> 1.0h (0x3C00) */
                    if (pout != 0x3C00u) bad_pos++;
                } else {
                    const float xf = g_f16_lut[xin];
                    if (xf >= -14.0f && xf <= 0.0f) {
                        const double ref = pow(2.0, (double)xf);
                        const double got = (double)g_f16_lut[pout];
                        const double rel = fabs(got - ref) / ref;
                        if (rel > max_rel) max_rel = rel;
                    } else if (xf < -14.0f) {
                        if (pout != 0u) bad_under++;
                    }
                }
            }
        }
        const int ok = (bad_nan == 0 && bad_neg == 0 && bad_sub == 0 &&
                        bad_pos == 0 && bad_under == 0 && max_rel <= 0.001);
        printf("[V7-I1] %-25s 65536-pat max_rel=%.5f%% nan=%d sub=%d pos=%d und=%d cyc/128=%.1f %s\n",
               "VLUT16_EXP2_F16_EXHAUST", max_rel * 100.0,
               bad_nan, bad_sub, bad_pos, bad_under, (double)cyc_tot / 512.0,
               ok ? "PASS" : "FAIL");
        if (!ok) fails++;
    }

    /* 12b. Vectorized FP8_E4M3 Finite-Scale Guard across HVX sanitizer, W8A8 bias,
     *      FP8 W8A8 HMX, FP8 per-group-64 FP16-HMX, and REF-C (NaN, +/-Inf, FLT_MAX overflow!) */
    {
        /* Direct HVX sanitizer test */
        float s_in[64]  __attribute__((aligned(128)));
        float s_out[64] __attribute__((aligned(128)));
        for (uint32_t i = 0u; i < 64u; i++) s_in[i] = 0.01f * (float)(i + 1u);
        s_in[0]  = NAN;
        s_in[1]  = INFINITY;
        s_in[2]  = -INFINITY;
        s_in[3]  = FLT_MAX;   /* overflows * 256.0f -> must become 0.0f */
        s_in[4]  = -FLT_MAX;  /* overflows * 256.0f -> must become 0.0f */
        s_in[33] = NAN;
        s_in[34] = FLT_MAX;
        q4_img_hvx_fp8_sanitize_scales_f32_v81(s_out, s_in, 256.0f, 64u);
        int san_bad = 0;
        for (uint32_t i = 0u; i < 64u; i++) {
            const int is_poison = (i <= 4u || i == 33u || i == 34u);
            if (!isfinite(s_out[i])) san_bad++;
            if (is_poison && s_out[i] != 0.0f) san_bad++;
            if (!is_poison && fabsf(s_out[i] - s_in[i] * 256.0f) > 1e-5f) san_bad++;
        }
        /* Also test non-finite multiplier -> all outputs 0.0f */
        q4_img_hvx_fp8_sanitize_scales_f32_v81(s_out, s_in, INFINITY, 64u);
        for (uint32_t i = 0u; i < 64u; i++) {
            if (!isfinite(s_out[i]) || s_out[i] != 0.0f) san_bad++;
        }

        /* End-to-end FP8_E4M3 GEMM with poisoned scales: per-row W8A8 & per-group-64 FP16-HMX! */
        const uint32_t M = 64u, N = 64u, K = 128u;
        float   *X     = (float   *)memalign(128u, (size_t)M * K * sizeof(float));
        float   *Y_hmx = (float   *)memalign(128u, (size_t)M * N * sizeof(float));
        float   *Y_ref = (float   *)memalign(128u, (size_t)M * N * sizeof(float));
        uint8_t *W_fp8 = (uint8_t *)memalign(128u, (size_t)N * K);
        float   *sc_pr = (float   *)memalign(128u, (size_t)N * sizeof(float));
        float   *sc_g  = (float   *)memalign(128u, (size_t)N * (K >> 6) * sizeof(float));
        for (size_t i = 0u; i < (size_t)M * K; i++) X[i] = rng_f32(-1.0f, 1.0f);
        for (size_t i = 0u; i < (size_t)N * K; i++) W_fp8[i] = (uint8_t)((i * 37u + 11u) & 0x7Eu);
        for (uint32_t n = 0u; n < N; n++) sc_pr[n] = 0.02f + 0.001f * (float)n;
        sc_pr[0] = NAN; sc_pr[1] = INFINITY; sc_pr[2] = -INFINITY; sc_pr[3] = FLT_MAX; sc_pr[32] = -FLT_MAX;
        for (uint32_t i = 0u; i < N * (K >> 6); i++) sc_g[i] = 0.03f;
        sc_g[0] = NAN; sc_g[1] = FLT_MAX; sc_g[5] = INFINITY; sc_g[65] = -INFINITY;

        /* Path 1: Per-row FP8 W8A8 HMX (uses q4_hvx_fill_i8_bias_hilo_f32_v81!) */
        const size_t sc_off = ((size_t)N * K + 127u) & ~(size_t)127u;
        uint8_t *W_pack_pr = (uint8_t *)memalign(128u, sc_off + (size_t)N * sizeof(float));
        memcpy(W_pack_pr, W_fp8, (size_t)N * K);
        memcpy(W_pack_pr + sc_off, sc_pr, (size_t)N * sizeof(float));

        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w.base_va64   = (uint64_t)(uintptr_t)W_pack_pr;
        gp.w.n_rows      = N;
        gp.w.k_cols      = K;
        gp.w.qtype       = Q4_IMG_QT_FP8_E4M3;
        gp.w.layout_mode = Q4_LAYOUT_ROW_MAJOR;
        gp.w.scale_group = 0u;
        gp.x_va          = (uint64_t)(uintptr_t)X;
        gp.m_tokens      = M;
        gp.y_stride      = N;
        gp.y_va = (uint64_t)(uintptr_t)Y_ref; gp.flags = Q4_IMG_OP_FLAG_REF_C;
        int rc1r = q4_img_gemm_run(sess, &gp);
        gp.y_va = (uint64_t)(uintptr_t)Y_hmx; gp.flags = 0u;
        int rc1h = q4_img_gemm_run(sess, &gp);

        double cos1 = 0.0; float merr1 = 0.0f; int nan1 = 0;
        compute_metrics(Y_hmx, Y_ref, (size_t)M * N, &cos1, &merr1, &nan1);
        int zero_bad1 = 0;
        for (uint32_t m = 0u; m < M; m++) {
            const uint32_t bad_cols[5] = { 0u, 1u, 2u, 3u, 32u };
            for (int bi = 0; bi < 5; bi++) {
                if (Y_hmx[m * N + bad_cols[bi]] != 0.0f || Y_ref[m * N + bad_cols[bi]] != 0.0f) zero_bad1++;
            }
        }

        /* Path 2: Per-group-64 FP8 -> FP16 HMX (uses q4_img_hvx_fp8_sanitize_scales_f32_v81!) */
        uint8_t *W_pack_g = (uint8_t *)memalign(128u, sc_off + (size_t)N * (K >> 6) * sizeof(float));
        memcpy(W_pack_g, W_fp8, (size_t)N * K);
        memcpy(W_pack_g + sc_off, sc_g, (size_t)N * (K >> 6) * sizeof(float));
        gp.w.base_va64   = (uint64_t)(uintptr_t)W_pack_g;
        gp.w.scale_group = 64u;
        gp.y_va = (uint64_t)(uintptr_t)Y_ref; gp.flags = Q4_IMG_OP_FLAG_REF_C;
        int rc2r = q4_img_gemm_run(sess, &gp);
        gp.y_va = (uint64_t)(uintptr_t)Y_hmx; gp.flags = 0u;
        int rc2h = q4_img_gemm_run(sess, &gp);
        double cos2 = 0.0; float merr2 = 0.0f; int nan2 = 0;
        compute_metrics(Y_hmx, Y_ref, (size_t)M * N, &cos2, &merr2, &nan2);

        const int ok = (san_bad == 0 && rc1r == Q4_OK && rc1h == Q4_OK &&
                        rc2r == Q4_OK && rc2h == Q4_OK &&
                        nan1 == 0 && nan2 == 0 && zero_bad1 == 0 &&
                        cos1 >= 0.9990 && cos2 >= 0.9999);
        printf("[V7-I3] %-25s san_bad=%d nan=%d/%d zbad=%d cos_w8a8=%.6f cos_g64=%.6f %s\n",
               "FP8_FINITE_SCALE_GUARD", san_bad, nan1, nan2, zero_bad1, cos1, cos2,
               ok ? "PASS" : "FAIL");
        if (!ok) fails++;

        free(W_pack_g); free(W_pack_pr); free(sc_g); free(sc_pr);
        free(W_fp8); free(Y_ref); free(Y_hmx); free(X);
    }

    return fails;
}

int main(int argc, char **argv) {
    int ocr_only  = 0;
    int vid_only  = 0;
    int v85_only  = 0;
    int v7_only   = 0;
    int core_only = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--ocr-only") == 0)  ocr_only  = 1;
        if (strcmp(argv[i], "--vid-only") == 0)  vid_only  = 1;
        if (strcmp(argv[i], "--v85-only") == 0)  v85_only  = 1;
        if (strcmp(argv[i], "--v7-only") == 0)   v7_only   = 1;
        if (strcmp(argv[i], "--core-only") == 0) core_only = 1;
    }
    setvbuf(stdout, NULL, _IONBF, 0);
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    init_f16_lut();

    /* Unlock HMX coprocessor inside standalone hexagon-sim via SSR.XE2 (bit 26) */
    __asm__ volatile(
        "r0 = ssr\n\t"
        "r0 = setbit(r0, #26)\n\t"
        "ssr = r0\n\t"
        "isync\n\t"
        : : : "r0");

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
    sess.dma.udma_enabled   = 0;
    sess.hmx_available      = 1;
    sess.n_workers          = 1u;
    sess.worker_scr_bytes   = Q4_IMG_WORKER_SCR_BYTES;
    sess.worker_scr         = (uint8_t *)memalign(128u, (size_t)SIM_MAX_WORKERS * Q4_IMG_WORKER_SCR_BYTES);

    /* Probe whether simulator executes cvt.hf live or zeroes it (v81dgb_1 sim quirk) */
    {
        uint16_t *pa = (uint16_t *)(vtcm + 0x10000u);
        uint16_t *pw = (uint16_t *)(vtcm + 0x10800u);
        uint16_t *po = (uint16_t *)(vtcm + 0x11000u);
        uint32_t *pb = (uint32_t *)(vtcm + 0x11800u);
        for (uint32_t i = 0u; i < 1024u; i++) { pa[i] = 0x3C00u; pw[i] = 0x3C00u; po[i] = 0u; }
        for (uint32_t i = 0u; i < 32u; i++) pb[i] = 0x00003C00u;
        for (uint32_t i = 32u; i < 64u; i++) pb[i] = 0u;
        q4_hmx_gemm_32xK_hf_v81(pa, pw, po, pb, 32u);
        g_sim_hf_live = 0;
        for (uint32_t i = 0u; i < 1024u; i++) {
            if (po[i] != 0u) { g_sim_hf_live = 1; break; }
        }
    }

    printf("=== Harmony dsp_img Gate-2 hexagon-sim Verification (arch=v%d, hf_live=%d, hw_threads=%lu) ===\n",
           (int)__HEXAGON_ARCH__, g_sim_hf_live, (unsigned long)get_thread_count());
    int fails = 0;
    if (v85_only) {
        fails += test_v85_vtcm_and_hazards();
    } else if (v7_only) {
        fails += test_v7_moonshot_dsp_kernels(&sess);
    } else {
        if (!ocr_only && !vid_only) {
            fails += test_mrope(&sess);
            fails += test_adaln_and_gate(&sess);
            fails += test_gemms(&sess);
            fails += test_flash_attn(&sess);
            fails += test_vtcm_tlb_stress();
            fails += test_s3_block(&sess);
            fails += test_v152_kernels(&sess);
            fails += test_turbo_wave_kernels(&sess);
            fails += test_preempt_and_yield(&sess);
            fails += test_v21_shared_kernels(&sess);
            fails += test_v302_dsp_perf_kernels(&sess);
            fails += test_v7_moonshot_dsp_kernels(&sess);
        }
        if (!vid_only && !core_only) {
            fails += test_v21_ocr_reader(&sess);
        }
        if (!ocr_only && !core_only) {
            fails += test_v22_video_dit(&sess);
        }
        if (!ocr_only && !vid_only) {
            fails += test_v85_vtcm_and_hazards();
        }
    }

    sim_pool_stop_mt(&sess);
    free(sess.worker_scr);
    printf("=== RESULT: %s (fails=%d) ===\n", (fails == 0) ? "ALL_PASS" : "FAILED", fails);
    return (fails == 0) ? 0 : 1;
}
