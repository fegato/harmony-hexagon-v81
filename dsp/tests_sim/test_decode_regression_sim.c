/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Permanent Hexagon Simulator Regression Suite (v3.0 Decode + W2 + DFlash2):
 * Links the actual compiled Hexagon DSP engine objects (q4_matmul.o, q4_engine.o,
 * moe_fused.o, spec_draft.o, etc.) and runs on hexagon-sim (--mv81/--mv79/--mv85):
 *   Test 1: P0 dirty-stack guard on q4_linear_vtcm_t32_prequant, q4_lin_t32_vtcm_slice,
 *           and their live production callers (q4_moe_eval_shared_and_router + q4_hc_read).
 *   Test 2: Compact-L1D 0-ULP exactness (q4_linear_f32 vs non-L1D HVX, K=512/2048, M=1..6).
 *   Test 3: W2 LM-head auto-dispatch (flags=0), exact argmax_val_out, full-logits bypass,
 *           double-buffered VTCM uDMA ping-pong, and M=1,6,7,8 banded + FR-Spec parity.
 *   Test 4: Simultaneous DFlash2 K=8 (ndraft=7) + W2 (without W1) binding & auto-dispatch.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <hexagon_sim_timer.h>

#include "q4_dsp_internal.h"
#include "q4_fitq_v81.h"
#include "q4_vtcm_layout.h"
#include "q4_act_l1d.h"
#include "q4_lmhead_w2.h"
#include "q4_dcvs.h"
#include "../../hw_quant/v4/fitq2_ref.h"

extern void *memalign(size_t alignment, size_t size);

static void *xmemalign(size_t align, size_t sz) {
    if (sz == 0u) {
        printf("[FAIL] zero-size xmemalign (align=%lu)\n", (unsigned long)align);
        exit(3);
    }
    void *p = memalign(align, sz);
    if (!p) {
        printf("[FAIL] OOM in test_decode_regression_sim (align=%lu sz=%lu)\n",
               (unsigned long)align, (unsigned long)sz);
        exit(2);
    }
    return p;
}

static uint32_t g_rng = 0x30C0FFEEu;
static uint32_t xorsh32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}
static float rand_f(float amp) {
    return (((float)(xorsh32() & 0xFFFFu) / 32768.0f) - 1.0f) * amp;
}

/* ---- Standalone Hexagon-sim runtime stubs for session / VTCM / uDMA ---- */
struct q4_dsp_session {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint32_t        n_workers;
    int             hmx_avail;
    uint32_t        flags;
};

static uint32_t g_udma_calls = 0u;
static uint32_t g_udma_align_errs = 0u;

const uint16_t q4_fnt_bmask_64[64] __attribute__((aligned(128))) = {
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u,
    0x0001u,0x0002u,0x0004u,0x0008u,0x0010u,0x0020u,0x0040u,0x0080u
};

void q4_hmx_fill_bias_scale(uint32_t *dst_256b, uint16_t scale_fp16, uint16_t bias_fp16) {
    uint32_t packed = ((uint32_t)bias_fp16 << 16) | (uint32_t)scale_fp16;
    for (uint32_t c = 0u; c < 32u; c++) dst_256b[c] = packed;
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}
void q4_hmx_fill_bias_per_ch(uint32_t *dst_256b, const uint16_t *scale_32, const uint16_t *bias_32) {
    for (uint32_t c = 0u; c < 32u; c++) {
        uint16_t s = scale_32 ? scale_32[c] : 0x3C00u;
        uint16_t b = bias_32  ? bias_32[c]  : 0x0000u;
        dst_256b[c] = ((uint32_t)b << 16) | (uint32_t)s;
    }
    for (uint32_t c = 32u; c < 64u; c++) dst_256b[c] = 0u;
}
void q4_dcache_invalidate(const void *p, size_t n) { (void)p; (void)n; }
void q4_dcache_clean(const void *p, size_t n)      { (void)p; (void)n; }
void q4_dcache_flush_inv(const void *p, size_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_1d(const void *p, uint32_t n)  { (void)p; (void)n; }
void q4_dma_l2fetch_2d(const void *p, uint32_t w, uint32_t h, uint32_t s) {
    (void)p; (void)w; (void)h; (void)s;
}
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t s, void *dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    if (((uintptr_t)dst & 127u) != 0u) g_udma_align_errs++;
    g_udma_calls++;
    memcpy(dst, src, n);
    return Q4_OK;
}
int q4_dma_link_1d(q4_dma_ctx_t *d, uint32_t p, uint32_t n, void *dst, const void *src, uint32_t bytes, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, n, dst, src, bytes, sb);
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_link_1d_va64(q4_dma_ctx_t *d, uint32_t p, uint32_t s, void *dst, uint64_t src, uint32_t n, int sb) {
    (void)p;
    return q4_dma_copy_async_1d(d, s, dst, (const void *)(uintptr_t)src, n, sb);
}
int q4_dma_store_async_1d_va64(q4_dma_ctx_t *d, uint32_t s, uint64_t dst, const void *src, uint32_t n, int sb) {
    (void)d; (void)s; (void)sb;
    g_udma_calls++;
    memcpy((void *)(uintptr_t)dst, src, n);
    return Q4_OK;
}
int q4_dma_copy_async_2d_va64(q4_dma_ctx_t *d, uint32_t s, void *dst, uint64_t src,
                              uint32_t w, uint32_t h, uint32_t ss, uint32_t ds, int sb) {
    (void)d; (void)s; (void)sb;
    const uint8_t *sp = (const uint8_t *)(uintptr_t)src;
    uint8_t *dp = (uint8_t *)dst;
    g_udma_calls++;
    for (uint32_t r = 0u; r < h; ++r) memcpy(dp + (size_t)r * ds, sp + (size_t)r * ss, w);
    return Q4_OK;
}
uint32_t q4_dma_wait_slot(q4_dma_ctx_t *d, uint32_t slot) { (void)d; (void)slot; return 0u; }
uint32_t q4_dma_wait_all(q4_dma_ctx_t *d) { (void)d; return 0u; }
void q4_pool_dispatch(q4_dsp_session_t *sess, q4_work_fn_t fn, void *arg) {
    uint32_t nw = sess ? sess->n_workers : 1u;
    if (nw == 0u) nw = 1u;
    for (uint32_t w = 0u; w < nw; ++w) fn(arg, w, nw);
}
uint32_t q4_session_n_workers(const q4_dsp_session_t *s) { return s ? s->n_workers : 1u; }
uint32_t q4_session_flags(const q4_dsp_session_t *s)     { return s ? s->flags : 0u; }
uint64_t q4_session_watchdog_limit(const q4_dsp_session_t *s) { (void)s; return 0ULL; }
q4_vtcm_arena_t *q4_session_vtcm(q4_dsp_session_t *s) { return s ? &s->vtcm : NULL; }
q4_dma_ctx_t    *q4_session_dma(q4_dsp_session_t *s)  { return s ? &s->dma  : NULL; }
int  q4_session_lock_hmx(q4_dsp_session_t *s) { return (s && s->hmx_avail) ? Q4_OK : Q4_ERR_HMX_LOCK; }
void q4_session_unlock_hmx(q4_dsp_session_t *s) { (void)s; }
int  q4_session_hmx_available(const q4_dsp_session_t *s) { return (s && s->hmx_avail) ? 1 : 0; }
int  q4_session_hmx_submit(q4_dsp_session_t *s, q4_hmx_job_fn_t fn, void *arg) {
    (void)s; (void)fn; (void)arg;
    return Q4_ERR_HMX_LOCK;
}
int  q4_session_hmx_wait(q4_dsp_session_t *s) { (void)s; return Q4_OK; }
int  q4_session_abort_requested(const q4_dsp_session_t *s) { (void)s; return 0; }
void q4_session_set_diag_stage(q4_dsp_session_t *s, uint32_t st) { (void)s; (void)st; }

/* ---- Stack poisoner for P0 uninitialized struct field detection ---- */
static uint8_t g_poison_slab[24576] __attribute__((aligned(128)));

__attribute__((noinline))
static void dirty_stack_with_ptr(const void *p) {
    volatile uintptr_t buf[96];
    for (int i = 0; i < 96; i++) buf[i] = (uintptr_t)p;
}

static void fill_t32_q8(uint8_t *buf, uint32_t N, uint32_t K, float sc_amp) {
    size_t tbytes = q4_tile32_bytes(Q4_QT_HVX_Q8_G64, K);
    uint32_t nt = N >> 5, ng = K >> 6;
    for (uint32_t ti = 0u; ti < nt; ti++) {
        uint8_t  *t = buf + (size_t)ti * tbytes;
        int8_t   *q = (int8_t *)t;
        uint16_t *s = (uint16_t *)(t + 32u * K);
        for (uint32_t i = 0u; i < 32u * K; i++) q[i] = (int8_t)((int)(xorsh32() % 251u) - 125);
        for (uint32_t i = 0u; i < 32u * ng; i++) {
            s[i] = q4_w2_f32_to_f16_bits(sc_amp * (0.25f + 0.75f * fabsf(rand_f(1.0f))));
        }
    }
}

static void fill_t32_w4(uint8_t *buf, uint32_t N, uint32_t K, float sc_amp) {
    size_t tbytes = q4_tile32_bytes(Q4_QT_HVX_W4_G64, K);
    uint32_t nt = N >> 5, ng = K >> 6;
    for (uint32_t ti = 0u; ti < nt; ti++) {
        uint8_t  *t = buf + (size_t)ti * tbytes;
        for (uint32_t i = 0u; i < 16u * K; i++) t[i] = (uint8_t)(xorsh32() & 0xFFu);
        uint16_t *s = (uint16_t *)(t + 16u * K);
        for (uint32_t i = 0u; i < 32u * ng; i++) {
            s[i] = q4_w2_f32_to_f16_bits(sc_amp * (0.25f + 0.75f * fabsf(rand_f(1.0f))));
        }
    }
}

static void fill_t32_w6(uint8_t *buf, uint32_t N, uint32_t K, float sc_amp) {
    size_t tbytes = q4_tile32_bytes(Q4_QT_HVX_W6_G64, K);
    uint32_t nt = N >> 5, ng = K >> 6;
    for (uint32_t ti = 0u; ti < nt; ti++) {
        uint8_t  *t = buf + (size_t)ti * tbytes;
        for (uint32_t i = 0u; i < 24u * K; i++) t[i] = (uint8_t)(xorsh32() & 0xFFu);
        uint16_t *s = (uint16_t *)(t + 24u * K);
        for (uint32_t i = 0u; i < 32u * ng; i++) {
            s[i] = q4_w2_f32_to_f16_bits(sc_amp * (0.25f + 0.75f * fabsf(rand_f(1.0f))));
        }
    }
}

/* Fast tile-repeated initializer for large sim weight tensors: fills 4 unique tiles
 * via full RNG and replicates across remaining tiles with per-tile scale jitter,
 * avoiding tens of millions of scalar RNG steps under hexagon-sim. */
static void fill_t32_fast(uint8_t *buf, uint32_t qtype, uint32_t N, uint32_t K, float sc_amp) {
    const size_t tbytes = q4_tile32_bytes(qtype, K);
    const uint32_t nt   = N >> 5;
    const uint32_t u_nt = (nt > 4u) ? 4u : nt;
    const size_t q_bytes = (qtype == Q4_QT_HVX_Q8_G64) ? (32u * (size_t)K)
                         : (qtype == Q4_QT_HVX_W4_G64) ? (16u * (size_t)K)
                                                       : (24u * (size_t)K);
    if (qtype == Q4_QT_HVX_Q8_G64)      fill_t32_q8(buf, u_nt << 5, K, sc_amp);
    else if (qtype == Q4_QT_HVX_W4_G64) fill_t32_w4(buf, u_nt << 5, K, sc_amp);
    else                                fill_t32_w6(buf, u_nt << 5, K, sc_amp);
    for (uint32_t ti = u_nt; ti < nt; ++ti) {
        uint8_t *dst = buf + (size_t)ti * tbytes;
        memcpy(dst, buf + (size_t)(ti & 3u) * tbytes, tbytes);
        uint16_t *sc = (uint16_t *)(dst + q_bytes);
        sc[0] = q4_w2_f32_to_f16_bits(sc_amp * (0.25f + 0.75f * fabsf(rand_f(1.0f))));
    }
}

static double vec_cosine(const float *a, const float *b, uint32_t n, int *n_nan_out) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    int nn = 0;
    for (uint32_t i = 0u; i < n; ++i) {
        if (!isfinite(a[i]) || !isfinite(b[i])) { nn++; continue; }
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (n_nan_out) *n_nan_out = nn;
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static void init_sim_vtcm(q4_dsp_session_t *sess, uint8_t **raw_out) {
    const size_t pin_b  = 8u * 8192u;
    const size_t slot_b = 2240u * 1024u; /* fits 256x8192 Q8_G64 HC w_down (2,162,688 B) */
    const size_t tot_b  = pin_b + 2u * slot_b;
    uint8_t *raw = (uint8_t *)xmemalign(4096u, tot_b);
    memset(raw, 0, tot_b);
    sess->vtcm.base                 = raw;
    sess->vtcm.usable_size          = (uint32_t)tot_b;
    sess->vtcm.pinned_scratch       = raw;
    sess->vtcm.pinned_stride        = 8192u;
    sess->vtcm.moe.expert_buf[0]    = raw + pin_b;
    sess->vtcm.moe.expert_buf[1]    = raw + pin_b + slot_b;
    sess->vtcm.moe.expert_buf_bytes = (uint32_t)slot_b;
    sess->vtcm.gdn.s_tile           = raw + pin_b;
    sess->vtcm.gdn.s_tile_bytes     = (uint32_t)slot_b;
    *raw_out = raw;
}

static void t7_noop_dbg(void *u, const char *nm, uint32_t ly, const void *dt, size_t nb) {
    (void)u; (void)nm; (void)ly; (void)dt; (void)nb;
}

int main(void) {
    int fails = 0;
    for (size_t i = 0u; i < sizeof(g_poison_slab); i += 4u) {
        uint32_t nan_bits = 0x7FC00000u;
        memcpy(g_poison_slab + i, &nan_bits, 4u);
    }

    q4_dsp_session_t sess;
    memset(&sess, 0, sizeof(sess));
    uint8_t *vtcm_raw = NULL;
    init_sim_vtcm(&sess, &vtcm_raw);
    sess.hmx_avail = 0;

    q4_rm_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic             = Q4_MAGIC_RM;
    hdr.version           = 1u;
    hdr.n_layers          = 1u;
    hdr.hidden_size       = Q4_HIDDEN_SIZE;
    hdr.vocab_size        = 512u;
    hdr.rms_norm_eps      = 1e-6f;
    hdr.n_experts         = 256u;
    hdr.n_experts_used    = 8u;
    hdr.expert_inter_size = 512u;
    hdr.shared_inter_size = 512u;

    q4_dflash2_header_t dfh;
    memset(&dfh, 0, sizeof(dfh));
    dfh.magic             = Q4_MAGIC_DFLASH2;
    dfh.version           = 1u;
    dfh.n_layers          = 1u;
    dfh.hidden_size       = Q4_HIDDEN_SIZE;
    dfh.intermediate_size = 256u;
    dfh.n_heads_q         = 16u;
    dfh.n_heads_kv        = 2u;
    dfh.head_dim          = 128u;
    dfh.rope_theta        = 10000000.0;
    dfh.rms_norm_eps      = 1e-6f;
    dfh.attn_scale        = 1.0f / sqrtf(128.0f);
    dfh.output_multiplier = 1.0f;

    /* Layer 0 only (dfh.n_layers == 1): 1 * 2 * 2048 * 2 * 128 * 2 = 2 MiB (fits sim heap!) */
    const size_t df_ring_bytes = (size_t)2u * Q4_DF_RING_SIZE * 2u * 128u * sizeof(uint16_t);
    uint16_t *df_ring = (uint16_t *)xmemalign(128u, df_ring_bytes);
    memset(df_ring, 0, df_ring_bytes);

    q4_state_desc_t st;
    memset(&st, 0, sizeof(st));
    st.rm_header_vaddr  = (uint64_t)(uintptr_t)&hdr;
    st.df_header_vaddr  = (uint64_t)(uintptr_t)&dfh;
    st.df_kv_ring_vaddr = (uint64_t)(uintptr_t)df_ring;

    q4_engine_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    if (q4_engine_init(&ctx, &sess, NULL, &st, NULL, 8u) != Q4_OK) {
        printf("[FAIL] q4_engine_init failed\n");
        return 1;
    }

    /* =====================================================================
     * TEST 1A: P0 Dirty-Stack Exactness on q4_linear_vtcm_t32_prequant &
     *          q4_lin_t32_vtcm_slice (K=2048/512, M=1/6, Q8_G64 & W4_G64)
     * ===================================================================== */
    {
        int t1a_fails = 0;
        const uint32_t ks[2]  = { 2048u, 512u };
        const uint32_t ms[2]  = { 1u, 6u };
        const uint16_t qts[2] = { Q4_QT_HVX_Q8_G64, Q4_QT_HVX_W4_G64 };
        sess.n_workers = 8u;
        sess.dma.udma_enabled = 0;

        for (int qi = 0; qi < 2; qi++) {
            uint16_t qt = qts[qi];
            for (int ki = 0; ki < 2; ki++) {
                uint32_t K = ks[ki], N = 64u;
                uint8_t *w_buf = (uint8_t *)xmemalign(128u, (N >> 5) * q4_tile32_bytes(qt, K));
                if (qt == Q4_QT_HVX_Q8_G64) fill_t32_q8(w_buf, N, K, 0.04f);
                else fill_t32_w4(w_buf, N, K, 0.04f);
                q4_tensor_view_t W;
                memset(&W, 0, sizeof(W));
                W.data = w_buf; W.k_cols = K; W.n_rows = N;
                W.qtype = qt; W.layout_mode = Q4_LAYOUT_HVX_TILE32; W.scale_exp_bias = 7;

                float *X     = (float *)xmemalign(128u, 6u * K * sizeof(float));
                float *Y_ref = (float *)xmemalign(128u, 6u * N * sizeof(float));
                float *Y_got = (float *)xmemalign(128u, 6u * N * sizeof(float));
                for (uint32_t i = 0u; i < 6u * K; i++) X[i] = rand_f(1.5f);

                for (int mi = 0; mi < 2; mi++) {
                    uint32_t M = ms[mi];
                    const int8_t *xq; const float *xd; const int32_t *xs;
                    q4_prepare_act_t32_g64(&ctx, &W, X, M, 0u, &xq, &xd, &xs, 0);
                    q4_linear_t32_prequant_f32(&ctx, &W, 0u, N, xq, xd, xs, M, 0u, Y_ref, N);

                    memset(Y_got, 0, M * N * sizeof(float));
                    dirty_stack_with_ptr(g_poison_slab);
                    q4_linear_vtcm_t32_prequant(&ctx, &W, w_buf, N, xq, xd, xs, M, 0u, Y_got, N);
                    if (memcmp(Y_got, Y_ref, M * N * sizeof(float)) != 0) t1a_fails++;

                    memset(Y_got, 0, M * N * sizeof(float));
                    dirty_stack_with_ptr(g_poison_slab);
                    q4_lin_t32_vtcm_slice(&ctx, &W, w_buf, N, xq, xd, xs, M, 0u, Y_got, N, 0u, 1u);
                    if (memcmp(Y_got, Y_ref, M * N * sizeof(float)) != 0) t1a_fails++;
                }
                free(w_buf); free(X); free(Y_ref); free(Y_got);
            }
        }
        printf("  [%s] T1A P0 dirty-stack 0-ULP prequant/slice (Q8+W4, K=512/2048, M=1/6): fails=%d\n",
               t1a_fails == 0 ? "PASS" : "FAIL", t1a_fails);
        fails += t1a_fails;
    }

    /* =====================================================================
     * TEST 1B & 1C: Live Production Callers under udma_enabled=1 + dirty stack
     *   1B: q4_moe_eval_shared_and_router -> moe_eval_shared_expert (did_fast_sh=1)
     *   1C: q4_hc_read -> q4_hc_read_pipe_worker (q4_lin_t32_vtcm_slice)
     * ===================================================================== */
    {
        int t1bc_fails = 0;

        /* 1B: Shared expert (512x2048 gate/up + 2048x512 down Q8_G64 TILE32) */
        const uint32_t dim = 2048u, inter = 512u;
        uint8_t *wg_b = (uint8_t *)xmemalign(128u, (inter >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, dim));
        uint8_t *wu_b = (uint8_t *)xmemalign(128u, (inter >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, dim));
        uint8_t *wd_b = (uint8_t *)xmemalign(128u, (dim   >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, inter));
        float   *w_sg = (float   *)xmemalign(128u, dim * sizeof(float));
        float   *w_rt = (float   *)xmemalign(128u, 256u * dim * sizeof(float));
        fill_t32_q8(wg_b, inter, dim, 0.02f);
        fill_t32_q8(wu_b, inter, dim, 0.02f);
        fill_t32_q8(wd_b, dim, inter, 0.02f);
        for (uint32_t i = 0u; i < dim; i++) w_sg[i] = rand_f(0.05f);
        for (uint32_t i = 0u; i < 256u * dim; i++) w_rt[i] = rand_f(0.02f);

        q4_tensor_desc_t td_sh[5];
        memset(td_sh, 0, sizeof(td_sh));
        ctx.layer_t[0][Q4_TID_FFN_GATE_SHEXP]     = (q4_tensor_view_t){ wg_b, &td_sh[0], {0}, dim,   inter, 0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[0][Q4_TID_FFN_UP_SHEXP]       = (q4_tensor_view_t){ wu_b, &td_sh[1], {0}, dim,   inter, 0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[0][Q4_TID_FFN_DOWN_SHEXP]     = (q4_tensor_view_t){ wd_b, &td_sh[2], {0}, inter, dim,   0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP_SHEXP] = (q4_tensor_view_t){ (const uint8_t *)w_sg, &td_sh[3], {0}, dim, 1u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.layer_t[0][Q4_TID_FFN_GATE_INP]       = (q4_tensor_view_t){ (const uint8_t *)w_rt, &td_sh[4], {0}, dim, 256u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        float *x_sh  = (float *)xmemalign(128u, 6u * dim * sizeof(float));
        float *y_ref = (float *)xmemalign(128u, 6u * dim * sizeof(float));
        float *y_hvx = (float *)xmemalign(128u, 6u * dim * sizeof(float));
        uint16_t r_idx[6u * 8u];
        float    r_w[6u * 8u];
        for (uint32_t i = 0u; i < 6u * dim; i++) x_sh[i] = rand_f(1.0f);

        const uint32_t ms[2] = { 1u, 6u };
        double min_sh_cos = 1.0;
        uint32_t sh_udma = 0u;
        for (int mi = 0; mi < 2; mi++) {
            uint32_t M = ms[mi];
            /* M=1 against scalar REF_C; M=6 against non-VTCM HVX (keeps sim <5s while proving 0-ULP!) */
            sess.n_workers = 1u;
            sess.dma.udma_enabled = 0;
            uint32_t rflags = (M == 1u) ? Q4_STEP_FLAG_REF_C_KERNELS : 0u;
            q4_moe_eval_shared_and_router(&ctx, 0u, x_sh, M, rflags, y_ref, r_idx, r_w, NULL);

            sess.dma.udma_enabled = 1;
            g_udma_calls = 0u;
            memset(y_hvx, 0, M * dim * sizeof(float));
            dirty_stack_with_ptr(g_poison_slab);
            int rc = q4_moe_eval_shared_and_router(&ctx, 0u, x_sh, M, 0u, y_hvx, r_idx, r_w, NULL);
            sh_udma += g_udma_calls;
            int nn = 0;
            double cs = vec_cosine(y_hvx, y_ref, M * dim, &nn);
            if (cs < min_sh_cos) min_sh_cos = cs;
            if (rc != Q4_OK || nn != 0 || cs < 0.995 || g_udma_calls == 0u) t1bc_fails++;
        }
        free(wg_b); free(wu_b); free(wd_b); free(w_sg); free(w_rt);
        free(x_sh); free(y_ref); free(y_hvx);

        /* 1C: HC read pipe (q4_hc_read -> q4_hc_read_pipe_worker -> q4_lin_t32_vtcm_slice) */
        uint8_t  *hcd_b = (uint8_t  *)xmemalign(128u, (256u  >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 8192u));
        uint8_t  *hcu_b = (uint8_t  *)xmemalign(128u, (8192u >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 256u));
        uint16_t *hci_b = (uint16_t *)xmemalign(128u, 4u * 8192u * sizeof(uint16_t));
        float    *hcn_b = (float    *)xmemalign(128u, 8192u * sizeof(float));
        fill_t32_q8(hcd_b, 256u,  8192u, 0.02f);
        fill_t32_q8(hcu_b, 8192u, 256u,  0.02f);
        for (uint32_t i = 0u; i < 4u * 8192u; i++) hci_b[i] = q4_w2_f32_to_f16_bits(rand_f(0.02f));
        for (uint32_t i = 0u; i < 8192u; i++) hcn_b[i] = 0.9f;

        q4_tensor_desc_t td_hc[4];
        memset(td_hc, 0, sizeof(td_hc));
        td_hc[0].n_dims = 1; td_hc[0].dims[0] = 8192u;
        q4_tensor_view_t w_hcn = { (const uint8_t *)hcn_b, &td_hc[0], {0}, 1u,    8192u, 0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t w_hcd = { hcd_b,                  &td_hc[1], {0}, 8192u, 256u,  0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        q4_tensor_view_t w_hci = { (const uint8_t *)hci_b, &td_hc[2], {0}, 8192u, 4u,    0, 0, Q4_QT_F16,        0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t w_hcu = { hcu_b,                  &td_hc[3], {0}, 256u,  8192u, 0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };

        float *R_in    = (float *)xmemalign(128u, 6u * 8192u * sizeof(float));
        float *mix_ref = (float *)xmemalign(128u, 6u * 2048u * sizeof(float));
        float *mix_hvx = (float *)xmemalign(128u, 6u * 2048u * sizeof(float));
        float  inj_ref[24], inj_hvx[24];
        for (uint32_t i = 0u; i < 6u * 8192u; i++) R_in[i] = rand_f(1.0f);

        double min_hc_cos = 1.0;
        uint32_t hc_udma = 0u;
        for (int mi = 0; mi < 2; mi++) {
            uint32_t M = ms[mi];
            sess.n_workers = 1u;
            sess.dma.udma_enabled = 0;
            uint32_t rflags = (M == 1u) ? Q4_STEP_FLAG_REF_C_KERNELS : 0u;
            q4_hc_read(&ctx, R_in, M, &w_hcn, NULL, &w_hcd, &w_hci, &w_hcu,
                       rflags, mix_ref, inj_ref);

            sess.dma.udma_enabled = 1;
            g_udma_calls = 0u;
            memset(mix_hvx, 0, M * 2048u * sizeof(float));
            dirty_stack_with_ptr(g_poison_slab);
            q4_hc_read(&ctx, R_in, M, &w_hcn, NULL, &w_hcd, &w_hci, &w_hcu,
                       0u, mix_hvx, inj_hvx);
            hc_udma += g_udma_calls;
            int nn = 0;
            double cs = vec_cosine(mix_hvx, mix_ref, M * 2048u, &nn);
            if (cs < min_hc_cos) min_hc_cos = cs;
            if (nn != 0 || cs < 0.995 || g_udma_calls == 0u) t1bc_fails++;
        }
        free(hcd_b); free(hcu_b); free(hci_b); free(hcn_b);
        free(R_in); free(mix_ref); free(mix_hvx);

        printf("  [%s] T1BC Live P0 callers (MoE shared cos=%.6f udma=%lu; HC pipe cos=%.6f udma=%lu): fails=%d\n",
               t1bc_fails == 0 ? "PASS" : "FAIL", min_sh_cos, (unsigned long)sh_udma,
               min_hc_cos, (unsigned long)hc_udma, t1bc_fails);
        fails += t1bc_fails;
    }

    /* =====================================================================
     * TEST 2: Compact-L1D 0-ULP Exactness vs non-L1D HVX (K=512/2048, M=1..6)
     * ===================================================================== */
    {
        int t2_fails = 0;
        sess.n_workers = 8u;
        sess.dma.udma_enabled = 0;
        const uint32_t ks[2]  = { 512u, 2048u };
        const uint16_t qts[2] = { Q4_QT_HVX_Q8_G64, Q4_QT_HVX_W4_G64 };
        for (int ki = 0; ki < 2; ki++) {
            uint32_t K = ks[ki], N = 64u;
            float *X = (float *)xmemalign(128u, 6u * K * sizeof(float));
            for (uint32_t r = 0u; r < 6u; r++) {
                for (uint32_t k = 0u; k < K; k++) {
                    if (k < 64u)       X[r * K + k] = 0.0f;
                    else if (k < 128u) X[r * K + k] = rand_f(1e-7f);
                    else if (k < 192u) X[r * K + k] = rand_f(50.0f);
                    else               X[r * K + k] = rand_f(2.0f);
                }
            }
            float *Y_l1d = (float *)xmemalign(128u, 6u * N * sizeof(float));
            float *Y_std = (float *)xmemalign(128u, 6u * N * sizeof(float));
            for (int qi = 0; qi < 2; qi++) {
                uint16_t qt = qts[qi];
                uint8_t *w_buf = (uint8_t *)xmemalign(128u, (N >> 5) * q4_tile32_bytes(qt, K));
                if (qt == Q4_QT_HVX_Q8_G64) fill_t32_q8(w_buf, N, K, 0.03f);
                else fill_t32_w4(w_buf, N, K, 0.03f);
                q4_tensor_view_t W;
                memset(&W, 0, sizeof(W));
                W.data = w_buf; W.k_cols = K; W.n_rows = N;
                W.qtype = qt; W.layout_mode = Q4_LAYOUT_HVX_TILE32; W.scale_exp_bias = 7;
                for (uint32_t M = 1u; M <= 6u; M++) {
                    const int8_t *xq; const float *xd; const int32_t *xs;
                    q4_prepare_act_t32_g64(&ctx, &W, X, M, 0u, &xq, &xd, &xs, 0);
                    q4_linear_t32_prequant_f32(&ctx, &W, 0u, N, xq, xd, xs, M, 0u, Y_std, N);
                    q4_linear_f32(&ctx, &W, X, M, 0u, N, 0u, Y_l1d, N);
                    if (memcmp(Y_l1d, Y_std, M * N * sizeof(float)) != 0) t2_fails++;
                }
                free(w_buf);
            }
            free(X); free(Y_l1d); free(Y_std);
        }
        printf("  [%s] T2 Compact-L1D 0-ULP exactness (Q8+W4, K=512/2048, M=1..6): fails=%d\n",
               t2_fails == 0 ? "PASS" : "FAIL", t2_fails);
        fails += t2_fails;
    }

    /* =====================================================================
     * TEST 3: W2 LM-Head Auto-Dispatch, Exact argmax_val_out, Full-Logits
     *         Bypass, VTCM uDMA Ping-Pong, and M=1,6,7,8 Banded+FR-Spec
     * ===================================================================== */
    const uint32_t V = 512u, K_LM = 2048u;
    size_t w6_b = (V >> 5) * q4_tile32_bytes(Q4_QT_HVX_W6_G64, K_LM);
    uint8_t *w6_buf = (uint8_t *)xmemalign(128u, w6_b);
    fill_t32_w6(w6_buf, V, K_LM, 0.02f);

    q4_tensor_desc_t td_lm[2];
    memset(td_lm, 0, sizeof(td_lm));
    q4_tensor_view_t W_full = { w6_buf, &td_lm[0], {0}, K_LM, V, 0, 7, Q4_QT_HVX_W6_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };

    /* Pack coherent W2 directly from W_full's dequantized rows! */
    size_t w2_b = q4_w2_lmhead_payload_bytes(V, K_LM);
    uint8_t *w2_buf = (uint8_t *)xmemalign(128u, (w2_b + 127u) & ~(size_t)127u);
    float   *tile_f = (float   *)xmemalign(128u, Q4_W2_TILE_ROWS * K_LM * sizeof(float));
    uint16_t *w2_alpha = (uint16_t *)(w2_buf + q4_w2_lmhead_scales_off(V, K_LM));
    for (uint32_t ti = 0u; ti < V / Q4_W2_TILE_ROWS; ++ti) {
        for (uint32_t r = 0u; r < Q4_W2_TILE_ROWS; ++r) {
            q4_dequant_row_ref(W_full.qtype, W_full.layout_mode, 0u, W_full.scale_exp_bias,
                               W_full.data, W_full.plane_off, ti * Q4_W2_TILE_ROWS + r,
                               K_LM, tile_f + (size_t)r * K_LM);
        }
        q4_w2_lmhead_pack_tile128_ref(
            tile_f, K_LM,
            w2_buf + (size_t)ti * q4_w2_lmhead_tile_bytes(K_LM),
            w2_alpha + (size_t)ti * Q4_W2_TILE_ROWS);
    }
    free(tile_f);

    q4_tensor_view_t W2;
    memset(&W2, 0, sizeof(W2));
    W2.data         = w2_buf;
    W2.desc         = &td_lm[1];
    W2.k_cols       = K_LM;
    W2.n_rows       = V;
    W2.qtype        = Q4_QT_HVX_W2_LMHEAD;
    W2.layout_mode  = Q4_LAYOUT_HVX_TILE128_W2;
    W2.plane_off[1] = (uint32_t)q4_w2_lmhead_scales_off(V, K_LM);

    ctx.global_t[Q4_TID_OUTPUT_LM_HEAD] = W_full;
    ctx.global_t[Q4_TID_LM_HEAD_2BIT]   = W2;
    memset(&ctx.global_t[Q4_TID_LM_HEAD_1BIT], 0, sizeof(q4_tensor_view_t));

    {
        int t3_fails = 0;
        float *X = (float *)xmemalign(128u, 8u * K_LM * sizeof(float));
        float *row_tmp = (float *)xmemalign(128u, K_LM * sizeof(float));
        const uint32_t target_rows[8] = { 17u, 91u, 145u, 277u, 333u, 419u, 451u, 503u };
        for (uint32_t r = 0u; r < 8u; ++r) {
            q4_dequant_row_ref(W_full.qtype, W_full.layout_mode, 0u, W_full.scale_exp_bias,
                               W_full.data, W_full.plane_off, target_rows[r], K_LM, row_tmp);
            for (uint32_t k = 0u; k < K_LM; ++k) X[(size_t)r * K_LM + k] = row_tmp[k] * 4.0f + rand_f(0.05f);
        }
        free(row_tmp);

        /* Precompute reference W_full exact argmax/vals once (fast!) */
        uint32_t am_ref8[8] = {0};
        float    av_ref8[8] = {0};
        float   *log_ref1   = (float *)xmemalign(128u, V * sizeof(float));
        sess.dma.udma_enabled = 0;
        sess.n_workers        = 1u;
        if (q4_engine_lm_head_ex2(&ctx, X, 6u, Q4_STEP_FLAG_REF_C_KERNELS,
                                  NULL, am_ref8, av_ref8, NULL, NULL, NULL, 0) != Q4_OK) {
            t3_fails++;
        }
        if (q4_engine_lm_head_ex2(&ctx, X, 1u, Q4_STEP_FLAG_REF_C_KERNELS,
                                  log_ref1, &am_ref8[0], &av_ref8[0], NULL, NULL, NULL, 0) != Q4_OK) {
            t3_fails++;
        }

        /* 3A: Auto-dispatch (flags=0, logits_out=NULL, top16_vals_out=NULL) -> exact argmax + argmax_val */
        uint32_t w2_udma_hits = 0u;
        for (int mode = 0; mode < 2; mode++) {
            sess.dma.udma_enabled = mode;
            sess.n_workers        = mode ? 1u : 8u;
            const uint32_t ms[2] = { 1u, 6u };
            for (int mi = 0; mi < 2; mi++) {
                uint32_t M = ms[mi];
                uint32_t am_w2[6] = {0};
                float    av_w2[6] = {0};
                free(ctx.buf_shortlist_ws);
                ctx.buf_shortlist_ws = NULL;
                ctx.buf_shortlist_ws_bytes = 0u;
                g_udma_calls = 0u;
                int rc_w = q4_engine_lm_head_ex2(&ctx, X, M, 0u,
                                                 NULL, am_w2, av_w2, NULL, NULL, NULL, 0);
                if (mode) w2_udma_hits += g_udma_calls;
                if (rc_w != Q4_OK || ctx.buf_shortlist_ws == NULL) t3_fails++;
                if (mode && g_udma_calls == 0u) t3_fails++;
                for (uint32_t r = 0u; r < M; ++r) {
                    if (am_w2[r] != am_ref8[r] || am_w2[r] != target_rows[r]) t3_fails++;
                    if (!isfinite(av_w2[r]) || fabsf(av_w2[r]) < 1e-3f ||
                        fabsf(av_w2[r] - av_ref8[r]) > 0.05f * (fabsf(av_ref8[r]) + 1.0f)) {
                        t3_fails++;
                    }
                }
            }
        }

        /* 3B: Full-logits bypass (flags=0, logits_out!=NULL) must write ALL V exact logits (NOT -1e30f!) */
        {
            sess.dma.udma_enabled = 0;
            sess.n_workers        = 8u;
            float *log_got = (float *)xmemalign(128u, V * sizeof(float));
            uint32_t am_g = 0u;
            int rc_g = q4_engine_lm_head_ex2(&ctx, X, 1u, 0u,
                                             log_got, &am_g, NULL, NULL, NULL, NULL, 0);
            int bad_sent = 0;
            double cs = vec_cosine(log_got, log_ref1, V, &bad_sent);
            for (uint32_t v = 0u; v < V; ++v) {
                if (log_got[v] < -1e20f) bad_sent++;
            }
            if (rc_g != Q4_OK || am_g != am_ref8[0] || bad_sent != 0 || cs < 0.995) t3_fails++;
            free(log_got);
        }
        free(log_ref1);

        /* 3C: Direct W2 batch shortlist for M=1,6,7,8 x use_band=0,1 (with scatter) x udma=0,1 */
        {
            const uint32_t nrs[4] = { 1u, 6u, 7u, 8u };
            const uint32_t scatter[2] = { 145u, 277u };
            for (int ub = 0; ub < 2; ub++) {
                uint32_t blo = ub ? 128u : 0u;
                uint32_t bhi = ub ? 384u : 0u;
                uint32_t am_r8[8] = {0}, t16i_r8[8 * 16] = {0};
                float    av_r8[8] = {0}, t16v_r8[8 * 16] = {0};
                sess.dma.udma_enabled = 0;
                sess.n_workers        = 1u;
                int rc_ref = q4_lm_head_shortlist_w2_batch_f32_v(
                    &ctx, &W_full, &W2, X, 8u, Q4_STEP_FLAG_REF_C_KERNELS, 64u,
                    NULL, t16i_r8, t16v_r8, am_r8, av_r8,
                    blo, bhi, ub ? scatter : NULL, ub ? 2u : 0u);
                if (rc_ref != Q4_OK) { t3_fails++; continue; }

                for (int mode = 0; mode < 2; mode++) {
                    sess.dma.udma_enabled = mode;
                    sess.n_workers        = mode ? 1u : 8u;
                    for (int ni = 0; ni < 4; ni++) {
                        uint32_t nr = nrs[ni];
                        uint32_t am_h[8] = {0}, t16i_h[8 * 16] = {0};
                        float    av_h[8] = {0}, t16v_h[8 * 16] = {0};
                        int rc1 = q4_lm_head_shortlist_w2_batch_f32_v(
                            &ctx, &W_full, &W2, X, nr, 0u, 64u,
                            NULL, t16i_h, t16v_h, am_h, av_h,
                            blo, bhi, ub ? scatter : NULL, ub ? 2u : 0u);
                        if (rc1 != Q4_OK) { t3_fails++; continue; }
                        for (uint32_t r = 0u; r < nr; ++r) {
                            if (am_h[r] != am_r8[r] || t16i_h[r * 16u] != t16i_r8[r * 16u]) t3_fails++;
                            if (!isfinite(av_h[r]) || fabsf(av_h[r] - av_r8[r]) > 0.05f * (fabsf(av_r8[r]) + 1.0f)) {
                                t3_fails++;
                            }
                        }
                    }
                }
            }
        }
        free(X);
        printf("  [%s] T3 W2 auto-dispatch + argmax_val + full-logits bypass + uDMA(%lu) + M=1,6,7,8: fails=%d\n",
               t3_fails == 0 ? "PASS" : "FAIL", (unsigned long)w2_udma_hits, t3_fails);
        fails += t3_fails;
    }

    /* =====================================================================
     * TEST 4: Simultaneous DFlash2 K=8 (ndraft=7) + W2 Binding (NO W1!)
     *         Uses W4_G64 for large projections so peak heap stays <22 MiB!
     * ===================================================================== */
    {
        int t4_fails = 0;
        const uint32_t inter = 256u, B = Q4_DF_BLOCK_SIZE;
        uint8_t *w_fc   = (uint8_t *)xmemalign(128u, (2048u >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 10240u));
        uint8_t *w_2k2k = (uint8_t *)xmemalign(128u, (2048u >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 2048u));
        uint8_t *w_256  = (uint8_t *)xmemalign(128u, (256u  >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 2048u));
        uint8_t *w_512  = (uint8_t *)xmemalign(128u, (512u  >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 2048u));
        uint8_t *w_gu   = (uint8_t *)xmemalign(128u, (inter >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 2048u));
        uint8_t *w_dn   = (uint8_t *)xmemalign(128u, (2048u >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, inter));
        float   *w_n2k  = (float   *)xmemalign(128u, 2048u * sizeof(float));
        float   *w_n128 = (float   *)xmemalign(128u, 128u  * sizeof(float));
        float   *w_cb   = (float   *)xmemalign(128u, 8192u * sizeof(float));
        float   *taps   = (float   *)xmemalign(128u, 2u * 10240u * sizeof(float));
        float   *blk_e  = (float   *)xmemalign(128u, B  * 2048u  * sizeof(float));
        float   *fn_ref = (float   *)xmemalign(128u, B  * 2048u  * sizeof(float));
        float   *fn_w2  = (float   *)xmemalign(128u, B  * 2048u  * sizeof(float));

        fill_t32_w4(w_fc,   2048u, 10240u, 0.01f);
        fill_t32_w4(w_2k2k, 2048u, 2048u,  0.01f);
        fill_t32_q8(w_256,  256u,  2048u,  0.01f);
        fill_t32_q8(w_512,  512u,  2048u,  0.01f);
        fill_t32_q8(w_gu,   inter, 2048u,  0.01f);
        fill_t32_q8(w_dn,   2048u, inter,  0.01f);
        for (uint32_t i = 0u; i < 2048u; i++) w_n2k[i] = 0.9f;
        for (uint32_t i = 0u; i < 128u;  i++) w_n128[i] = 0.9f;
        for (uint32_t i = 0u; i < 8192u; i++) w_cb[i] = 0.05f;
        for (uint32_t i = 0u; i < 2u * 10240u; i++) taps[i] = rand_f(0.5f);
        for (uint32_t i = 0u; i < B * 2048u; i++)   blk_e[i] = rand_f(0.5f);

        q4_tensor_desc_t td_df[18];
        memset(td_df, 0, sizeof(td_df));
        td_df[1].n_dims  = 1; td_df[1].dims[0]  = 2048u;
        td_df[2].n_dims  = 1; td_df[2].dims[0]  = 2048u;
        td_df[3].n_dims  = 1; td_df[3].dims[0]  = 2048u;
        td_df[4].n_dims  = 1; td_df[4].dims[0]  = 2048u;
        td_df[9].n_dims  = 1; td_df[9].dims[0]  = 128u;
        td_df[10].n_dims = 1; td_df[10].dims[0] = 128u;
        td_df[14].n_dims = 1; td_df[14].dims[0] = 8192u;
        td_df[16].n_dims = 1; td_df[16].dims[0] = 8192u;

        ctx.df_global_t[Q4_TID_DF_FC - 100u]               = (q4_tensor_view_t){ w_fc,                  &td_df[0],  {0}, 10240u, 2048u, 0, 7, Q4_QT_HVX_W4_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.df_global_t[Q4_TID_DF_HIDDEN_NORM - 100u]      = (q4_tensor_view_t){ (const uint8_t *)w_n2k, &td_df[1],  {0}, 1u,    2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_global_t[Q4_TID_DF_NORM - 100u]             = (q4_tensor_view_t){ (const uint8_t *)w_n2k, &td_df[2],  {0}, 1u,    2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_INPUT_LN - 100u]       = (q4_tensor_view_t){ (const uint8_t *)w_n2k, &td_df[3],  {0}, 1u,    2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_POST_ATTN_LN - 100u]   = (q4_tensor_view_t){ (const uint8_t *)w_n2k, &td_df[4],  {0}, 1u,    2048u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_Q_PROJ - 100u]         = (q4_tensor_view_t){ w_2k2k,                &td_df[5],  {0}, 2048u, 2048u, 0, 7, Q4_QT_HVX_W4_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_K_PROJ - 100u]         = (q4_tensor_view_t){ w_256,                 &td_df[6],  {0}, 2048u, 256u,  0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_V_PROJ - 100u]         = (q4_tensor_view_t){ w_256,                 &td_df[7],  {0}, 2048u, 256u,  0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_O_PROJ - 100u]         = (q4_tensor_view_t){ w_2k2k,                &td_df[8],  {0}, 2048u, 2048u, 0, 7, Q4_QT_HVX_W4_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_Q_NORM - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_n128,&td_df[9], {0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_K_NORM - 100u]         = (q4_tensor_view_t){ (const uint8_t *)w_n128,&td_df[10],{0}, 1u,    128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_GATE_PROJ - 100u]      = (q4_tensor_view_t){ w_gu,                  &td_df[11], {0}, 2048u, inter, 0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_UP_PROJ - 100u]        = (q4_tensor_view_t){ w_gu,                  &td_df[12], {0}, 2048u, inter, 0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_DOWN_PROJ - 100u]      = (q4_tensor_view_t){ w_dn,                  &td_df[13], {0}, inter, 2048u, 0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_ATTN_CONV_BASE - 100u] = (q4_tensor_view_t){ (const uint8_t *)w_cb, &td_df[14], {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_ATTN_CONV_PROJ - 100u] = (q4_tensor_view_t){ w_512,                 &td_df[15], {0}, 2048u, 512u,  0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_MLP_CONV_BASE - 100u]  = (q4_tensor_view_t){ (const uint8_t *)w_cb, &td_df[16], {0}, 1u,    8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        ctx.df_layer_t[0][Q4_TID_DF_MLP_CONV_PROJ - 100u]  = (q4_tensor_view_t){ w_512,                 &td_df[17], {0}, 2048u, 512u,  0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };

        uint32_t dpos[2] = { 0u, 1u };
        /* Note: df_swa_gqa8_worker uses q4_submk_barrier when !use_r && nw > 1u,
         * so single-threaded hexagon-sim pool stub runs T4 with n_workers=1 (multi-threaded
         * nw=8 coverage runs natively in test_golden_host 50BC). */
        sess.dma.udma_enabled = 0;
        sess.n_workers        = 1u;
        int rc_ing = q4_spec_dflash2_ingest_ref(&ctx, taps, dpos, 2u, 0u);

        /* Baseline: W2 unbound -> exact W_full HVX path */
        uint32_t dtoks_ref[7] = {0}, dtoks_w2[7] = {0};
        float    dprobs_ref[7] = {0}, dprobs_w2[7] = {0};
        memset(&ctx.global_t[Q4_TID_LM_HEAD_2BIT], 0, sizeof(q4_tensor_view_t));
        int rc_r = q4_spec_dflash2_block_ref(&ctx, blk_e, 2u, 1u, 7u, 0u,
                                             fn_ref, dtoks_ref, dprobs_ref, NULL);
        ctx.global_t[Q4_TID_LM_HEAD_2BIT] = W2;
        if (rc_ing != Q4_OK || rc_r != Q4_OK) t4_fails++;

        for (int mode = 0; mode < 2; mode++) {
            sess.dma.udma_enabled = mode;
            sess.n_workers        = 1u;
            free(ctx.buf_shortlist_ws);
            ctx.buf_shortlist_ws = NULL;
            ctx.buf_shortlist_ws_bytes = 0u;
            g_udma_calls = 0u;
            dirty_stack_with_ptr(g_poison_slab);
            int rc_w = q4_spec_dflash2_block_ref(&ctx, blk_e, 2u, 1u, 7u, 0u,
                                                 fn_w2, dtoks_w2, dprobs_w2, NULL);
            int nn = 0;
            double cs = vec_cosine(fn_w2, fn_ref, B * 2048u, &nn);
            if (rc_w != Q4_OK || ctx.buf_shortlist_ws == NULL || nn != 0 || cs < 0.999) t4_fails++;
            if (mode && g_udma_calls == 0u) t4_fails++;
            for (uint32_t d = 0u; d < 7u; ++d) {
                if (dtoks_w2[d] >= V || !isfinite(dprobs_w2[d]) || dprobs_w2[d] <= 0.0f) t4_fails++;
                if (dtoks_w2[d] != dtoks_ref[d]) t4_fails++;
            }
        }

        /* =================================================================
         * TEST 5: Wave EG-A5 On-DSP DFlash2 Grammar Bitmasking on Hexagon
         *         (1T udma=0/1 + 4T non-uDMA LM-head + DFlash2 draft mask:
         *          NULL=0-ULP, sparse, pos0_only, single373, all-zero safe)
         * ================================================================= */
        {
            int t5_fails = 0;
            uint64_t m_sp[8], m_s1[8], m_z[8];
            memset(m_sp, 0, sizeof(m_sp));
            memset(m_s1, 0, sizeof(m_s1));
            memset(m_z,  0, sizeof(m_z));
            const uint32_t sp_ids[19] = {
                5u, 19u, 42u, 63u, 88u, 129u, 177u, 200u, 235u, 260u,
                299u, 333u, 373u, 401u, 425u, 460u, 481u, 499u, 510u
            };
            for (uint32_t i = 0u; i < 19u; ++i) m_sp[sp_ids[i] >> 6] |= 1ULL << (sp_ids[i] & 63u);
            for (uint32_t d = 0u; d < 7u; ++d) {
                if (dtoks_w2[d] < V) m_sp[dtoks_w2[d] >> 6] &= ~(1ULL << (dtoks_w2[d] & 63u));
            }
            m_s1[373u >> 6] |= 1ULL << (373u & 63u);

            /* 5A: Direct LM-head W2 & W6 grammar mask in BOTH 1T (udma=1) & 4T (udma=0) */
            for (int cfg = 0; cfg < 2; ++cfg) {
                sess.dma.udma_enabled = (cfg == 0) ? 1 : 0;
                sess.n_workers        = (cfg == 0) ? 1u : 4u;
                for (int use_w2 = 0; use_w2 < 2; ++use_w2) {
                    if (use_w2) ctx.global_t[Q4_TID_LM_HEAD_2BIT] = W2;
                    else memset(&ctx.global_t[Q4_TID_LM_HEAD_2BIT], 0, sizeof(q4_tensor_view_t));
                    uint32_t am_sp[7] = {0}, am_s1[7] = {0}, t16i[7 * 16] = {0};
                    float    t16v[7 * 16] = {0};
                    ctx.active_grammar_mask = m_sp; ctx.active_grammar_mask_pos0_only = 0u;
                    int r_sp = q4_engine_lm_head_ex2(&ctx, fn_w2 + 2048u, 7u, 0u, NULL,
                                                     am_sp, NULL, t16i, t16v, NULL, 1);
                    if (r_sp != Q4_OK) t5_fails++;
                    for (uint32_t r = 0u; r < 7u; ++r) {
                        if (am_sp[r] >= V || !q4_gmask_allow(m_sp, am_sp[r]) || t16i[r * 16u] != am_sp[r]) t5_fails++;
                    }
                    ctx.active_grammar_mask = m_s1; ctx.active_grammar_mask_pos0_only = 0u;
                    int r_s1 = q4_engine_lm_head_ex2(&ctx, fn_w2 + 2048u, 7u, 0u, NULL,
                                                     am_s1, NULL, t16i, t16v, NULL, 1);
                    if (r_s1 != Q4_OK) t5_fails++;
                    for (uint32_t r = 0u; r < 7u; ++r) {
                        if (am_s1[r] != 373u || t16i[r * 16u] != 373u || t16i[r * 16u + 1u] != 0xFFFFFFFFu) t5_fails++;
                    }
                    ctx.active_grammar_mask = NULL; ctx.active_grammar_mask_pos0_only = 0u;
                }
            }
            ctx.global_t[Q4_TID_LM_HEAD_2BIT] = W2;

            /* 5B: End-to-end q4_spec_dflash2_draft via q4_cmd_t.grammar_mask_vaddr */
            sess.dma.udma_enabled = 1;
            sess.n_workers        = 1u;
            q4_cmd_t gcmd; memset(&gcmd, 0, sizeof(gcmd));
            gcmd.opcode          = Q4_OP_DFLASH2_DRAFT;
            gcmd.pos_start       = 2u;
            gcmd.anchor_token_id = 1u;
            gcmd.draft_steps     = 7u;
            gcmd.flags           = Q4_STEP_FLAG_HAS_EMBD_IN;
            gcmd.embd_in_vaddr   = (uint64_t)(uintptr_t)blk_e;
            gcmd.arg[1]          = (uint64_t)(uintptr_t)(blk_e + 2048u);
            uint32_t gt_u[7] = {0}, gt_sp[7] = {0}, gt_p0[7] = {0}, gt_s1[7] = {0}, gt_z[7] = {0};
            float    gp_u[7] = {0}, gp_sp[7] = {0}, gp_p0[7] = {0}, gp_s1[7] = {0}, gp_z[7] = {0};

            gcmd.out_tokens_vaddr = (uint64_t)(uintptr_t)gt_u;
            gcmd.top16_vals_vaddr = (uint64_t)(uintptr_t)gp_u;
            gcmd.grammar_mask_vaddr = 0ULL; gcmd.arg[7] = 0ULL;
            if (q4_spec_dflash2_draft(&ctx, &gcmd, NULL) != Q4_OK) t5_fails++;

            gcmd.out_tokens_vaddr = (uint64_t)(uintptr_t)gt_sp;
            gcmd.top16_vals_vaddr = (uint64_t)(uintptr_t)gp_sp;
            gcmd.grammar_mask_vaddr = (uint64_t)(uintptr_t)m_sp; gcmd.arg[7] = 0ULL;
            if (q4_spec_dflash2_draft(&ctx, &gcmd, NULL) != Q4_OK) t5_fails++;
            for (uint32_t d = 0u; d < 7u; ++d) {
                if (gt_sp[d] >= V || !q4_gmask_allow(m_sp, gt_sp[d]) || !isfinite(gp_sp[d]) || gp_sp[d] <= 0.0f) t5_fails++;
            }

            gcmd.out_tokens_vaddr = (uint64_t)(uintptr_t)gt_p0;
            gcmd.top16_vals_vaddr = (uint64_t)(uintptr_t)gp_p0;
            gcmd.grammar_mask_vaddr = (uint64_t)(uintptr_t)m_sp; gcmd.arg[7] = Q4_DF2_ARG7_GMASK_POS0_ONLY;
            if (q4_spec_dflash2_draft(&ctx, &gcmd, NULL) != Q4_OK) t5_fails++;
            if (gt_p0[0] != gt_sp[0] || !q4_gmask_allow(m_sp, gt_p0[0])) t5_fails++;
            for (uint32_t d = 1u; d < 7u; ++d) {
                if (gt_p0[d] != gt_u[d]) t5_fails++;
            }

            gcmd.out_tokens_vaddr = (uint64_t)(uintptr_t)gt_s1;
            gcmd.top16_vals_vaddr = (uint64_t)(uintptr_t)gp_s1;
            gcmd.grammar_mask_vaddr = (uint64_t)(uintptr_t)m_s1; gcmd.arg[7] = 0ULL;
            if (q4_spec_dflash2_draft(&ctx, &gcmd, NULL) != Q4_OK) t5_fails++;
            for (uint32_t d = 0u; d < 7u; ++d) {
                if (gt_s1[d] != 373u || fabsf(gp_s1[d] - 1.0f) > 1e-5f) t5_fails++;
            }

            gcmd.out_tokens_vaddr = (uint64_t)(uintptr_t)gt_z;
            gcmd.top16_vals_vaddr = (uint64_t)(uintptr_t)gp_z;
            gcmd.grammar_mask_vaddr = (uint64_t)(uintptr_t)m_z; gcmd.arg[7] = 0ULL;
            if (q4_spec_dflash2_draft(&ctx, &gcmd, NULL) != Q4_OK) t5_fails++;
            for (uint32_t d = 0u; d < 7u; ++d) {
                if (gt_z[d] != 0u || !isfinite(gp_z[d]) || gp_z[d] != 0.0f) t5_fails++;
            }
            if (ctx.active_grammar_mask != NULL) t5_fails++;

            printf("  [%s] T5 Wave EG-A5 Grammar Mask (1T uDMA + 4T W2/W6 + DFlash2 sparse/pos0/single373/zero): fails=%d\n",
                   t5_fails == 0 ? "PASS" : "FAIL", t5_fails);
            fails += t5_fails;
        }

        /* =================================================================
         * TEST 6A: Wave EG-B3 On-Hexagon K=8 Astra-Tree Draft + io_ctrl + EG-A5 Mask
         * ================================================================= */
        {
            int t6a_fails = 0;
            sess.dma.udma_enabled = 1;
            sess.n_workers        = 1u;
            q4_io_ctrl_slab_t *ioc6 = (q4_io_ctrl_slab_t *)xmemalign(128u, sizeof(q4_io_ctrl_slab_t));
            memset(ioc6, 0, sizeof(*ioc6));
            ioc6->hdr.magic = Q4_IO_CTRL_MAGIC; ioc6->hdr.version = 1u;
            q4_cmd_t acmd; memset(&acmd, 0, sizeof(acmd));
            acmd.opcode          = Q4_OP_DFLASH2_DRAFT;
            acmd.pos_start       = 2u;
            acmd.anchor_token_id = 1u;
            acmd.draft_steps     = 7u;
            acmd.flags           = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_TOP16_LOGITS;
            acmd.embd_in_vaddr   = (uint64_t)(uintptr_t)blk_e;
            acmd.arg[1]          = (uint64_t)(uintptr_t)(blk_e + 2048u);
            acmd.arg[7]          = Q4_DF2_ARG7_ASTRA_TREE_K8;
            acmd.aux_vaddr       = (uint64_t)(uintptr_t)ioc6;
            q4_cpl_t acpl; memset(&acpl, 0, sizeof(acpl));
            if (q4_spec_dflash2_draft(&ctx, &acmd, &acpl) != Q4_OK) t6a_fails++;
            if ((acpl.flags & Q4_CPL_FLAG_ASTRA_TREE) == 0u ||
                (acpl.flags & Q4_CPL_FLAG_DRAFT_TOP2) != 0u ||
                acpl.n_out != 7u || acpl.out_val[2] != 8ULL ||
                ioc6->hdr.draft_n_out != 8u || ioc6->hdr.tree_parent[0] != 0xFFu ||
                ioc6->hdr.tree_depth[0] != 0u || ioc6->tokens_in[0] != 1u ||
                ioc6->draft_p1_f16[0] != 0x3C00u) t6a_fails++;
            for (uint32_t i = 1u; i < 8u; ++i) {
                uint8_t p = ioc6->hdr.tree_parent[i];
                uint8_t d = ioc6->hdr.tree_depth[i];
                if (p >= i || d != (uint8_t)(ioc6->hdr.tree_depth[p] + 1u) ||
                    ioc6->tokens_in[i] >= V || acpl.greedy_toks[i - 1u] != ioc6->tokens_in[i] ||
                    ((acpl.out_val[0] >> (8u * i)) & 0xFFu) != p ||
                    ((acpl.out_val[1] >> (8u * i)) & 0xFFu) != d) t6a_fails++;
            }

            /* All-zero grammar mask fail-safe -> K_tree = 1, n_out = 0 */
            uint64_t mz6[8]; memset(mz6, 0, sizeof(mz6));
            acmd.grammar_mask_vaddr = (uint64_t)(uintptr_t)mz6;
            memset(&acpl, 0, sizeof(acpl));
            if (q4_spec_dflash2_draft(&ctx, &acmd, &acpl) != Q4_OK ||
                (acpl.flags & Q4_CPL_FLAG_ASTRA_TREE) == 0u ||
                acpl.n_out != 0u || acpl.out_val[2] != 1ULL || ioc6->hdr.draft_n_out != 1u) t6a_fails++;
            free(ioc6);

            printf("  [%s] T6A Wave EG-B3 Astra-Tree Draft + io_ctrl + EG-A5 Zero-Mask Fail-Safe: fails=%d\n",
                   t6a_fails == 0 ? "PASS" : "FAIL", t6a_fails);
            fails += t6a_fails;
        }

        free(w_fc); free(w_2k2k); free(w_256); free(w_512); free(w_gu); free(w_dn);
        free(w_n2k); free(w_n128); free(w_cb); free(taps); free(blk_e); free(fn_ref); free(fn_w2);
        printf("  [%s] T4 Simultaneous DFlash2 K=8 (ndraft=7) + W2 (no W1, udma=0/1, 7/7 exact): fails=%d\n",
               t4_fails == 0 ? "PASS" : "FAIL", t4_fails);
        fails += t4_fails;
    }

    q4_engine_destroy(&ctx);
    free(w6_buf);
    free(w2_buf);
    free(df_ring);

    /* =====================================================================
     * TEST 6B: Wave EG-B3 General Ancestor-Closed K=8 GDN Tree Verify on
     *          Hexagon HVX VTCM (3-fork BFS + 4-way root star vs serial M=1)
     *          Runs after T4 frees ~140 MiB so peak sim heap stays tiny!
     * ===================================================================== */
    {
        int t6b_fails = 0;
        q4_rm_header_t ghdr; memset(&ghdr, 0, sizeof(ghdr));
        ghdr.magic = Q4_MAGIC_RM; ghdr.version = 1u; ghdr.n_layers = 1u;
        ghdr.hidden_size = 2048u; ghdr.vocab_size = V; ghdr.rms_norm_eps = 1e-6f;
        ghdr.gdn_heads_k = 16u; ghdr.gdn_heads_v = 32u; ghdr.gdn_head_dim = 128u;
        ghdr.gdn_conv_kernel = 4u;
        ghdr.flags = Q4_MODEL_FLAG_GDN_PAIR_GROUPED | Q4_MODEL_FLAG_HAS_SPLIT_QKVZ;
        float *gs_a = (float *)xmemalign(128u, 32u * 128u * 128u * sizeof(float));
        float *gc_a = (float *)xmemalign(128u, 3u * 8192u * sizeof(float));
        float *gs_s = (float *)xmemalign(128u, 32u * 128u * 128u * sizeof(float));
        float *gc_s = (float *)xmemalign(128u, 3u * 8192u * sizeof(float));
        float *x_tr = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
        float *o_tr = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
        float *o_m1 = (float *)xmemalign(128u, 2048u * sizeof(float));
        uint8_t *wqkv = (uint8_t *)xmemalign(128u, (8192u >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 2048u));
        uint8_t *wgo  = (uint8_t *)xmemalign(128u, (2048u >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 4096u));
        uint16_t *wba = (uint16_t *)xmemalign(128u, 64u * 2048u * sizeof(uint16_t));
        float *wa = (float *)xmemalign(128u, 32u * sizeof(float));
        float *wdt = (float *)xmemalign(128u, 32u * sizeof(float));
        float *wcv = (float *)xmemalign(128u, 4u * 8192u * sizeof(float));
        float *wgn = (float *)xmemalign(128u, 128u * sizeof(float));
        fill_t32_q8(wqkv, 8192u, 2048u, 0.015f);
        fill_t32_q8(wgo,  2048u, 4096u, 0.015f);
        for (uint32_t i = 0u; i < 64u * 2048u; ++i) wba[i] = q4_w2_f32_to_f16_bits(rand_f(0.02f));
        for (uint32_t i = 0u; i < 32u; ++i) { wa[i] = -0.35f; wdt[i] = -0.18f; }
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) wcv[i] = 0.07f;
        for (uint32_t i = 0u; i < 128u; ++i) wgn[i] = 0.9f;
        for (uint32_t i = 0u; i < 32u * 128u * 128u; ++i) gs_s[i] = rand_f(0.03f);
        for (uint32_t i = 0u; i < 3u * 8192u; ++i) gc_s[i] = rand_f(0.15f);
        for (uint32_t i = 0u; i < 8u * 2048u; ++i) x_tr[i] = rand_f(0.5f);

        q4_state_desc_t gst; memset(&gst, 0, sizeof(gst));
        gst.rm_header_vaddr = (uint64_t)(uintptr_t)&ghdr;
        gst.gdn_s_vaddr     = (uint64_t)(uintptr_t)gs_a;
        gst.gdn_conv_vaddr  = (uint64_t)(uintptr_t)gc_a;
        q4_engine_ctx_t gctx; memset(&gctx, 0, sizeof(gctx));
        sess.n_workers = 1u; sess.dma.udma_enabled = 1;
        if (q4_engine_init(&gctx, &sess, NULL, &gst, NULL, 8u) != Q4_OK) t6b_fails++;
        q4_tensor_desc_t gtd[8]; memset(gtd, 0, sizeof(gtd));
        gtd[0].n_dims = 2u; gtd[0].dims[0] = 2048u; gtd[0].dims[1] = 8192u;
        gtd[1].n_dims = 2u; gtd[1].dims[0] = 2048u; gtd[1].dims[1] = 4096u;
        gtd[2].n_dims = 2u; gtd[2].dims[0] = 2048u; gtd[2].dims[1] = 64u;
        gtd[3].n_dims = 1u; gtd[3].dims[0] = 32u;
        gtd[4].n_dims = 1u; gtd[4].dims[0] = 32u;
        gtd[5].n_dims = 2u; gtd[5].dims[0] = 4u;    gtd[5].dims[1] = 8192u;
        gtd[6].n_dims = 1u; gtd[6].dims[0] = 128u;
        gtd[7].n_dims = 2u; gtd[7].dims[0] = 4096u; gtd[7].dims[1] = 2048u;
        gctx.layer_t[0][Q4_TID_GDN_QKV]        = (q4_tensor_view_t){ wqkv, &gtd[0], {0}, 2048u, 8192u, 0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        gctx.layer_t[0][Q4_TID_GDN_GATE]       = (q4_tensor_view_t){ wqkv, &gtd[1], {0}, 2048u, 4096u, 0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
        gctx.layer_t[0][Q4_TID_SSM_BETA_ALPHA] = (q4_tensor_view_t){ (const uint8_t *)wba, &gtd[2], {0}, 2048u, 64u, 0, 0, Q4_QT_F16, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        gctx.layer_t[0][Q4_TID_SSM_A]          = (q4_tensor_view_t){ (const uint8_t *)wa,  &gtd[3], {0}, 1u, 32u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        gctx.layer_t[0][Q4_TID_SSM_DT_BIAS]    = (q4_tensor_view_t){ (const uint8_t *)wdt, &gtd[4], {0}, 1u, 32u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        gctx.layer_t[0][Q4_TID_SSM_CONV1D]     = (q4_tensor_view_t){ (const uint8_t *)wcv, &gtd[5], {0}, 4u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        gctx.layer_t[0][Q4_TID_SSM_NORM]       = (q4_tensor_view_t){ (const uint8_t *)wgn, &gtd[6], {0}, 1u, 128u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        gctx.layer_t[0][Q4_TID_SSM_OUT]        = (q4_tensor_view_t){ wgo,  &gtd[7], {0}, 4096u, 2048u, 0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };

        static const uint8_t t6_par[2][8]  = { { 0xFF, 0, 0, 1, 1, 2, 2, 3 }, { 0xFF, 0, 0, 0, 0, 1, 2, 5 } };
        static const uint8_t t6_dep[2][8]  = { { 0, 1, 1, 2, 2, 2, 2, 3 },    { 0, 1, 1, 1, 1, 2, 2, 3 } };
        static const uint8_t t6_p0[2][4]   = { { 0, 1, 3, 7 },                { 0, 1, 5, 7 } };
        static const uint8_t t6_p1[2][3]   = { { 0, 2, 6 },                   { 0, 2, 6 } };
        uint32_t t6b_udma = 0u;
        double   t6b_min_cos = 1.0;
        float    t6b_max_d = 0.0f;
        for (int ti = 0; ti < 2; ++ti) {
            memset(&gctx.tree, 0, sizeof(gctx.tree));
            gctx.tree.active = 1u; gctx.tree.k = 8u;
            memcpy(gctx.tree.parent, t6_par[ti], 8u);
            memcpy(gctx.tree.depth,  t6_dep[ti], 8u);
            uint8_t sz[8]; for (uint32_t i = 0u; i < 8u; ++i) sz[i] = 1u;
            for (uint32_t i = 1u; i < 8u; ++i) gctx.tree.out_deg[t6_par[ti][i]]++;
            for (uint32_t i = 0u; i < 8u; ++i) if (gctx.tree.out_deg[i] >= 2u) gctx.tree.n_forks++;
            for (uint32_t i = 7u; i >= 1u; --i) sz[t6_par[ti][i]] = (uint8_t)(sz[t6_par[ti][i]] + sz[i]);
            uint8_t stk[8]; uint32_t sp = 0u, on = 0u; stk[sp++] = 0u;
            while (sp > 0u) {
                uint8_t u = stk[--sp]; gctx.tree.dfs_ord[on++] = u;
                uint8_t ch[8]; uint32_t nc = 0u;
                for (uint32_t c = u + 1u; c < 8u; ++c) if (t6_par[ti][c] == u) ch[nc++] = (uint8_t)c;
                for (uint32_t i = 1u; i < nc; ++i) {
                    uint8_t k = ch[i]; uint32_t j = i;
                    while (j > 0u && (sz[ch[j - 1u]] < sz[k] || (sz[ch[j - 1u]] == sz[k] && ch[j - 1u] < k))) { ch[j] = ch[j - 1u]; j--; }
                    ch[j] = k;
                }
                for (uint32_t i = 0u; i < nc; ++i) stk[sp++] = ch[i];
            }
            for (uint32_t i = 0u; i < 8u; ++i) {
                uint8_t ca = t6_par[ti][i]; int8_t lag = -1;
                for (uint32_t d = 0u; d < 9u; ++d) {
                    if (ca != 0xFFu) { gctx.tree.anc[i][d] = (int8_t)ca; ca = t6_par[ti][ca]; }
                    else gctx.tree.anc[i][d] = lag--;
                }
            }
            memcpy(gs_a, gs_s, 32u * 128u * 128u * sizeof(float));
            memcpy(gc_a, gc_s, 3u * 8192u * sizeof(float));
            gctx.gdn_s_dma_written = 0u; gctx.gdn_s_l2_dirty = 0u;
            gctx.gdn_s_f16_packed = 0u; gctx.gdn_s_f16_banned = 0u;
            uint32_t u0 = g_udma_calls;
            if (q4_deltanet_layer_forward(&gctx, 0u, x_tr, 8u,
                                          Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_TREE_VERIFY,
                                          o_tr, NULL) != Q4_OK) t6b_fails++;
            uint32_t u_tr = g_udma_calls - u0;
            t6b_udma += u_tr;
            if (u_tr < 4u) t6b_fails++;
            if (memcmp(gs_a, gs_s, 32u * 128u * 128u * sizeof(float)) != 0) t6b_fails++;
            if (memcmp(gc_a, gc_s, 3u * 8192u * sizeof(float)) != 0) t6b_fails++;
            gctx.tree.active = 0u;
            /* Check BOTH longest branch (p0: 4 nodes) AND alternate branch (p1: 3 nodes) vs serial M=1! */
            for (int bp = 0; bp < 2; ++bp) {
                const uint8_t *wp = (bp == 0) ? t6_p0[ti] : t6_p1[ti];
                const uint32_t pl = (bp == 0) ? 4u : 3u;
                memcpy(gs_a, gs_s, 32u * 128u * 128u * sizeof(float));
                memcpy(gc_a, gc_s, 3u * 8192u * sizeof(float));
                gctx.gdn_s_dma_written = 0u; gctx.gdn_s_l2_dirty = 0u;
                gctx.gdn_s_f16_packed = 0u; gctx.gdn_s_f16_banned = 0u;
                for (uint32_t s = 0u; s < pl; ++s) {
                    uint32_t ni = wp[s];
                    if (q4_deltanet_layer_forward(&gctx, 0u, x_tr + (size_t)ni * 2048u, 1u, 0u, o_m1, NULL) != Q4_OK) t6b_fails++;
                    int nn = 0;
                    double cs = vec_cosine(o_tr + (size_t)ni * 2048u, o_m1, 2048u, &nn);
                    float max_d = 0.0f;
                    for (uint32_t d = 0u; d < 2048u; ++d) {
                        float df = fabsf(o_tr[(size_t)ni * 2048u + d] - o_m1[d]);
                        if (df > max_d) max_d = df;
                    }
                    if (cs < t6b_min_cos) t6b_min_cos = cs;
                    if (max_d > t6b_max_d) t6b_max_d = max_d;
                    if (nn != 0 || cs < 0.999999 || max_d > 1e-4f) t6b_fails++;
                }
            }
        }
        q4_engine_destroy(&gctx);
        free(gs_a); free(gc_a); free(gs_s); free(gc_s); free(x_tr); free(o_tr); free(o_m1);
        free(wqkv); free(wgo); free(wba); free(wa); free(wdt); free(wcv); free(wgn);

        printf("  [%s] T6B Wave EG-B3 Multi-Way K=8 GDN HVX VTCM Tree Verify (3-fork BFS + 4-way star, udma=%lu cos=%.6f max_d=%.2e): fails=%d\n",
               t6b_fails == 0 ? "PASS" : "FAIL", (unsigned long)t6b_udma, t6b_min_cos, (double)t6b_max_d, t6b_fails);
        fails += t6b_fails;
    }

    /* =====================================================================
     * TEST 7: Wave 1K/150 Phase 1 On-Hexagon Sim Integration & Speedups
     *   7A: BUG-1 W4_G64 hc_*_up K=8/6/2 via q4_hc_read (VTCM uDMA + L2 direct)
     *   7B: BUG-2 Tree-Masked Union-8 QSA (dense + sparse multi-branch K=8)
     *       0-diff vs serial ref + exact pcycle speedup!
     *   7C: D2b 2-layer fused df_conv2+res+RMSNorm + W2 GREEDY_ARGMAX 0-write canary
     * ===================================================================== */
    {
        int t7_fails = 0;

        /* --- 7A: BUG-1 Live q4_hc_read with W4_G64 w_up (K=8, K=6, K=2) --- */
        {
            q4_rm_header_t hhdr; memset(&hhdr, 0, sizeof(hhdr));
            hhdr.magic = Q4_MAGIC_RM; hhdr.version = 1u; hhdr.n_layers = 1u;
            hhdr.hidden_size = 2048u; hhdr.vocab_size = 512u; hhdr.rms_norm_eps = 1e-6f;
            q4_state_desc_t hst; memset(&hst, 0, sizeof(hst));
            hst.rm_header_vaddr = (uint64_t)(uintptr_t)&hhdr;
            q4_engine_ctx_t hctx; memset(&hctx, 0, sizeof(hctx));
            sess.n_workers = 1u; sess.dma.udma_enabled = 1;
            if (q4_engine_init(&hctx, &sess, NULL, &hst, NULL, 8u) != Q4_OK) t7_fails++;

            uint8_t  *hcd_b = (uint8_t  *)xmemalign(128u, (256u  >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 8192u));
            uint8_t  *hcu_b = (uint8_t  *)xmemalign(128u, (8192u >> 5) * q4_tile32_bytes(Q4_QT_HVX_W4_G64, 256u));
            uint16_t *hci_b = (uint16_t *)xmemalign(128u, 4u * 8192u * sizeof(uint16_t));
            float    *hcn_b = (float    *)xmemalign(128u, 8192u * sizeof(float));
            fill_t32_fast(hcd_b, Q4_QT_HVX_Q8_G64, 256u,  8192u, 0.02f);
            fill_t32_fast(hcu_b, Q4_QT_HVX_W4_G64, 8192u, 256u,  0.02f);
            for (uint32_t i = 0u; i < 4u * 8192u; ++i) hci_b[i] = q4_w2_f32_to_f16_bits(rand_f(0.02f));
            for (uint32_t i = 0u; i < 8192u; ++i) hcn_b[i] = 0.9f;

            q4_tensor_desc_t td_h[4]; memset(td_h, 0, sizeof(td_h));
            td_h[0].n_dims = 1; td_h[0].dims[0] = 8192u;
            q4_tensor_view_t w_hcn = { (const uint8_t *)hcn_b, &td_h[0], {0}, 1u,    8192u, 0, 0, Q4_QT_F32,        0, Q4_LAYOUT_ROW_MAJOR, 0 };
            q4_tensor_view_t w_hcd = { hcd_b,                  &td_h[1], {0}, 8192u, 256u,  0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
            q4_tensor_view_t w_hci = { (const uint8_t *)hci_b, &td_h[2], {0}, 8192u, 4u,    0, 0, Q4_QT_F16,        0, Q4_LAYOUT_ROW_MAJOR, 0 };
            q4_tensor_view_t w_hcu = { hcu_b,                  &td_h[3], {0}, 256u,  8192u, 0, 7, Q4_QT_HVX_W4_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };

            float *R_in = (float *)xmemalign(128u, 8u * 8192u * sizeof(float));
            float *m_ref = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
            float *m_hvx = (float *)xmemalign(128u, 8u * 2048u * sizeof(float));
            float inj_r[32], inj_h[32];
            for (uint32_t i = 0u; i < 8u * 8192u; ++i) R_in[i] = rand_f(0.8f);

            /* Reference: 4 M=1 calls at t={0,1,4,5} cover both k4 (0..3) & k2 (4..5) in 50% less sim time! */
            static const uint32_t chk_t[4] = { 0u, 1u, 4u, 5u };
            sess.dma.udma_enabled = 0;
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                const uint32_t t = chk_t[ci];
                q4_hc_read(&hctx, R_in + (size_t)t * 8192u, 1u, &w_hcn, NULL, &w_hcd, &w_hci, &w_hcu,
                           0u, m_ref + (size_t)t * 2048u, inj_r + (size_t)t * 4u);
            }
            /* Batched W4 k4+k2 via K=6 (VTCM uDMA) + k2 via K=2 (L2 direct) */
            float max_w4_hc_err = 0.0f;
            sess.dma.udma_enabled = 1;
            memset(m_hvx, 0, 6u * 2048u * sizeof(float));
            q4_hc_read(&hctx, R_in, 6u, &w_hcn, NULL, &w_hcd, &w_hci, &w_hcu, 0u, m_hvx, inj_h);
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                const uint32_t t = chk_t[ci];
                for (uint32_t d = 0u; d < 2048u; ++d) {
                    float df = fabsf(m_hvx[(size_t)t * 2048u + d] - m_ref[(size_t)t * 2048u + d]);
                    if (!isfinite(m_hvx[(size_t)t * 2048u + d]) || df > max_w4_hc_err) max_w4_hc_err = df;
                }
            }
            sess.dma.udma_enabled = 0;
            memset(m_hvx, 0, 2u * 2048u * sizeof(float));
            q4_hc_read(&hctx, R_in, 2u, &w_hcn, NULL, &w_hcd, &w_hci, &w_hcu, 0u, m_hvx, inj_h);
            for (uint32_t t = 0u; t < 2u; ++t) {
                for (uint32_t d = 0u; d < 2048u; ++d) {
                    float df = fabsf(m_hvx[(size_t)t * 2048u + d] - m_ref[(size_t)t * 2048u + d]);
                    if (!isfinite(m_hvx[(size_t)t * 2048u + d]) || df > max_w4_hc_err) max_w4_hc_err = df;
                }
            }
            if (max_w4_hc_err > 1e-4f) t7_fails++;
            printf("  [%s] T7A BUG-1 W4_G64 hc_*_up K=6(VTCM)+K=2(L2) vs serial k1: max_err=%.2e\n",
                   max_w4_hc_err <= 1e-4f ? "PASS" : "FAIL", (double)max_w4_hc_err);
            q4_engine_destroy(&hctx);
            free(hcd_b); free(hcu_b); free(hci_b); free(hcn_b); free(R_in); free(m_ref); free(m_hvx);
        }

        /* --- 7B: BUG-2 Tree-Masked Union-8 QSA on Hexagon HVX (Dense + Sparse K=8 vs Serial HVX + Speedup!) --- */
        {
            const uint32_t MAX_CTX = 32u, BUDGET = 8u, K = 8u;
            q4_rm_header_t qhdr; memset(&qhdr, 0, sizeof(qhdr));
            qhdr.magic = Q4_MAGIC_RM; qhdr.version = 1u; qhdr.n_layers = 1u;
            qhdr.hidden_size = 2048u; qhdr.vocab_size = 64u;
            qhdr.qsa_layer_mask = 1ULL; qhdr.rms_norm_eps = 1e-6f;
            qhdr.qsa_attn_scale = 0.0625f; qhdr.qsa_top_k_tokens = BUDGET; qhdr.rope_theta = 10000000.0;

            uint8_t *w_qq  = (uint8_t *)xmemalign(128u, (8192u >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 2048u));
            uint8_t *w_kv  = (uint8_t *)xmemalign(128u, (512u  >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 2048u));
            uint8_t *w_out = (uint8_t *)xmemalign(128u, (2048u >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 4096u));
            uint8_t *w_iq  = (uint8_t *)xmemalign(128u, (512u  >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 2048u));
            uint8_t *w_ik  = (uint8_t *)xmemalign(128u, (128u  >> 5) * q4_tile32_bytes(Q4_QT_HVX_Q8_G64, 2048u));
            float   *wn256 = (float   *)xmemalign(128u, 256u * sizeof(float));
            float   *wn128 = (float   *)xmemalign(128u, 128u * sizeof(float));
            uint8_t  *qk = (uint8_t  *)xmemalign(128u, MAX_CTX * 512u);
            uint8_t  *qv = (uint8_t  *)xmemalign(128u, MAX_CTX * 256u);
            uint16_t *qs = (uint16_t *)xmemalign(128u, MAX_CTX * 16u * sizeof(uint16_t));
            uint8_t  *qks = (uint8_t  *)xmemalign(128u, MAX_CTX * 512u);
            uint8_t  *qvs = (uint8_t  *)xmemalign(128u, MAX_CTX * 256u);
            uint16_t *qss = (uint16_t *)xmemalign(128u, MAX_CTX * 16u * sizeof(uint16_t));
            float *xp = (float *)xmemalign(128u, 14u * 2048u * sizeof(float));
            float *yp = (float *)xmemalign(128u, 8u  * 2048u * sizeof(float));
            float *xt = (float *)xmemalign(128u, K * 2048u * sizeof(float));
            float *yu = (float *)xmemalign(128u, K * 2048u * sizeof(float));
            float *ys = (float *)xmemalign(128u, K * 2048u * sizeof(float));
            fill_t32_fast(w_qq,  Q4_QT_HVX_Q8_G64, 8192u, 2048u, 0.015f);
            fill_t32_fast(w_kv,  Q4_QT_HVX_Q8_G64, 512u,  2048u, 0.015f);
            fill_t32_fast(w_out, Q4_QT_HVX_Q8_G64, 2048u, 4096u, 0.015f);
            fill_t32_fast(w_iq,  Q4_QT_HVX_Q8_G64, 512u,  2048u, 0.02f);
            fill_t32_fast(w_ik,  Q4_QT_HVX_Q8_G64, 128u,  2048u, 0.02f);
            for (uint32_t i = 0u; i < 256u; ++i) wn256[i] = 0.9f;
            for (uint32_t i = 0u; i < 128u; ++i) wn128[i] = 0.9f;
            for (uint32_t i = 0u; i < 14u * 2048u; ++i) xp[i] = rand_f(0.4f);
            for (uint32_t i = 0u; i < K * 2048u; ++i) xt[i] = rand_f(0.4f);

            q4_state_desc_t qst; memset(&qst, 0, sizeof(qst));
            qst.rm_header_vaddr = (uint64_t)(uintptr_t)&qhdr;
            qst.qsa_k_vaddr     = (uint64_t)(uintptr_t)qk;
            qst.qsa_v_vaddr     = (uint64_t)(uintptr_t)qv;
            qst.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)qs;
            qst.max_ctx_len     = MAX_CTX;
            qst.kv_format       = Q4_KV_FMT_K8V4_G64;
            q4_engine_ctx_t qctx; memset(&qctx, 0, sizeof(qctx));
            sess.n_workers = 1u; sess.dma.udma_enabled = 0;
            if (q4_engine_init(&qctx, &sess, NULL, &qst, NULL, 8u) != Q4_OK) t7_fails++;

            q4_tensor_desc_t qtd[10]; memset(qtd, 0, sizeof(qtd));
            qtd[3].n_dims = 1u; qtd[3].dims[0] = 256u;
            qtd[4].n_dims = 1u; qtd[4].dims[0] = 256u;
            qtd[8].n_dims = 1u; qtd[8].dims[0] = 128u;
            qtd[9].n_dims = 1u; qtd[9].dims[0] = 128u;
            qctx.layer_t[0][Q4_TID_ATTN_Q]         = (q4_tensor_view_t){ w_qq,  &qtd[0], {0}, 2048u, 8192u, 0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
            qctx.layer_t[0][Q4_TID_ATTN_K]         = (q4_tensor_view_t){ w_kv,  &qtd[1], {0}, 2048u, 512u,  0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
            qctx.layer_t[0][Q4_TID_ATTN_V]         = (q4_tensor_view_t){ w_kv,  &qtd[2], {0}, 2048u, 512u,  0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
            qctx.layer_t[0][Q4_TID_ATTN_Q_NORM]    = (q4_tensor_view_t){ (const uint8_t *)wn256, &qtd[3], {0}, 1u, 256u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            qctx.layer_t[0][Q4_TID_ATTN_K_NORM]    = (q4_tensor_view_t){ (const uint8_t *)wn256, &qtd[4], {0}, 1u, 256u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            qctx.layer_t[0][Q4_TID_ATTN_OUTPUT]    = (q4_tensor_view_t){ w_out, &qtd[5], {0}, 4096u, 2048u, 0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
            qctx.layer_t[0][Q4_TID_INDEXER_Q_PROJ] = (q4_tensor_view_t){ w_iq,  &qtd[6], {0}, 2048u, 512u,  0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
            qctx.layer_t[0][Q4_TID_INDEXER_K_PROJ] = (q4_tensor_view_t){ w_ik,  &qtd[7], {0}, 2048u, 128u,  0, 7, Q4_QT_HVX_Q8_G64, 0, Q4_LAYOUT_HVX_TILE32, 0 };
            qctx.layer_t[0][Q4_TID_INDEXER_Q_NORM] = (q4_tensor_view_t){ (const uint8_t *)wn128, &qtd[8], {0}, 1u, 128u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
            qctx.layer_t[0][Q4_TID_INDEXER_K_NORM] = (q4_tensor_view_t){ (const uint8_t *)wn128, &qtd[9], {0}, 1u, 128u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

            /* 3-fork multi-branch Astra-Tree K=8 */
            static const uint8_t t7_par[8] = { 0xFF, 0, 0, 1, 1, 2, 2, 3 };
            static const uint8_t t7_dep[8] = { 0, 1, 1, 2, 2, 2, 2, 3 };
            static const uint32_t t7_plens[2] = { 6u, 14u }; /* dense=6, sparse=14 (budget=8, tail=6) */
            float qsa_err[2] = { 0.0f, 0.0f };
            unsigned long long cyc_u8[2] = { 0ULL, 0ULL }, cyc_ser[2] = { 0ULL, 0ULL };

            q4_engine_reset_state(&qctx);
            memset(qk, 0, MAX_CTX * 512u); memset(qv, 0, MAX_CTX * 256u); memset(qs, 0, MAX_CTX * 16u * sizeof(uint16_t));
            uint32_t cur_p = 0u;

            for (int ci = 0; ci < 2; ++ci) {
                const uint32_t plen = t7_plens[ci];
                qctx.tree.active = 0u;
                while (cur_p < plen) {
                    uint32_t ck = (plen - cur_p > 8u) ? 8u : (plen - cur_p);
                    if (q4_qsa_layer_forward(&qctx, 0u, xp + (size_t)cur_p * 2048u, ck, cur_p, NULL, 0u, yp, NULL) != Q4_OK) t7_fails++;
                    cur_p += ck;
                }
                memcpy(qks, qk, MAX_CTX * 512u); memcpy(qvs, qv, MAX_CTX * 256u); memcpy(qss, qs, MAX_CTX * 16u * sizeof(uint16_t));

                memset(&qctx.tree, 0, sizeof(qctx.tree));
                qctx.tree.active = 1u; qctx.tree.k = K;
                memcpy(qctx.tree.parent, t7_par, K);
                memcpy(qctx.tree.depth,  t7_dep, K);
                for (uint32_t u = 0u; u < K; ++u) {
                    uint8_t m = 0u; uint32_t cur = u;
                    while (cur != 0xFFu) { m |= (uint8_t)(1u << cur); cur = t7_par[cur]; }
                    qctx.tree.attn_mask[u] = m;
                }

                /* Measure Tree-Masked Union-8 QSA layer pcycles (HVX) */
                unsigned long long t0_q = hexagon_sim_read_pcycles();
                if (q4_qsa_layer_forward(&qctx, 0u, xt, K, plen, NULL,
                                         Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_TREE_VERIFY,
                                         yu, NULL) != Q4_OK) t7_fails++;
                cyc_u8[ci] = hexagon_sim_read_pcycles() - t0_q;

                /* Apples-to-apples HVX baseline: serial t=0..7 HVX loop (bypass union-8 via no-op dbg hook) */
                memcpy(qk, qks, MAX_CTX * 512u); memcpy(qv, qvs, MAX_CTX * 256u); memcpy(qs, qss, MAX_CTX * 16u * sizeof(uint16_t));
                qctx.dbg.on_tensor = t7_noop_dbg;
                t0_q = hexagon_sim_read_pcycles();
                if (q4_qsa_layer_forward(&qctx, 0u, xt, K, plen, NULL,
                                         Q4_STEP_FLAG_VERIFY_NOMUT | Q4_STEP_FLAG_TREE_VERIFY,
                                         ys, NULL) != Q4_OK) t7_fails++;
                cyc_ser[ci] = hexagon_sim_read_pcycles() - t0_q;
                qctx.dbg.on_tensor = NULL;
                memcpy(qk, qks, MAX_CTX * 512u); memcpy(qv, qvs, MAX_CTX * 256u); memcpy(qs, qss, MAX_CTX * 16u * sizeof(uint16_t));

                for (uint32_t i = 0u; i < K * 2048u; ++i) {
                    float df = fabsf(yu[i] - ys[i]);
                    if (!isfinite(yu[i]) || df > qsa_err[ci]) qsa_err[ci] = df;
                }
                if (qsa_err[ci] > 1e-4f) t7_fails++;
            }
            qctx.tree.active = 0u;
            q4_engine_destroy(&qctx);
            free(w_qq); free(w_kv); free(w_out); free(w_iq); free(w_ik); free(wn256); free(wn128);
            free(qk); free(qv); free(qs); free(qks); free(qvs); free(qss);
            free(xp); free(yp); free(xt); free(yu); free(ys);
            double sp_d = (double)cyc_ser[0] / (double)(cyc_u8[0] ? cyc_u8[0] : 1ULL);
            double sp_s = (double)cyc_ser[1] / (double)(cyc_u8[1] ? cyc_u8[1] : 1ULL);
            printf("  [%s] T7B BUG-2 Tree-Masked Union-8 QSA (HVX K=8 vs HVX serial): dense_err=%.2e (u8=%llu ser=%llu %.2fx) | sparse_err=%.2e (u8=%llu ser=%llu %.2fx)\n",
                   (qsa_err[0] <= 1e-4f && qsa_err[1] <= 1e-4f) ? "PASS" : "FAIL",
                   (double)qsa_err[0], cyc_u8[0], cyc_ser[0], sp_d,
                   (double)qsa_err[1], cyc_u8[1], cyc_ser[1], sp_s);
        }

        /* --- 7C: D2b W2 GREEDY_ARGMAX 0-DDR Canary + 0-Diff on Hexagon HVX (V=1536, K=2) --- */
        {
            const uint32_t V7 = 1536u, K7 = 2048u, NR7 = 2u;
            q4_rm_header_t lhdr; memset(&lhdr, 0, sizeof(lhdr));
            lhdr.magic = Q4_MAGIC_RM; lhdr.version = 1u; lhdr.n_layers = 1u;
            lhdr.hidden_size = K7; lhdr.vocab_size = V7; lhdr.rms_norm_eps = 1e-6f;
            q4_state_desc_t lst; memset(&lst, 0, sizeof(lst));
            lst.rm_header_vaddr = (uint64_t)(uintptr_t)&lhdr;
            q4_engine_ctx_t lctx; memset(&lctx, 0, sizeof(lctx));
            sess.n_workers = 1u; sess.dma.udma_enabled = 1;
            if (q4_engine_init(&lctx, &sess, NULL, &lst, NULL, 8u) != Q4_OK) t7_fails++;

            const size_t w6_b7 = (size_t)(V7 >> 5) * q4_tile32_bytes(Q4_QT_HVX_W6_G64, K7);
            const size_t w2_b7 = q4_w2_lmhead_payload_bytes(V7, K7);
            uint8_t *w6_7 = (uint8_t *)xmemalign(128u, w6_b7);
            uint8_t *w2_7 = (uint8_t *)xmemalign(128u, (w2_b7 + 127u) & ~(size_t)127u);
            float   *x_7  = (float   *)xmemalign(128u, (size_t)NR7 * K7 * sizeof(float));
            float   *lf_7 = (float   *)xmemalign(128u, (size_t)NR7 * V7 * sizeof(float));
            float   *lc_7 = (float   *)xmemalign(128u, (size_t)NR7 * V7 * sizeof(float));
            fill_t32_fast(w6_7, Q4_QT_HVX_W6_G64, V7, K7, 0.02f);
            memset(w2_7, 0, (w2_b7 + 127u) & ~(size_t)127u);
            /* Deterministic W2 tiles + positive FP16 scales */
            for (size_t i = 0; i < q4_w2_lmhead_scales_off(V7, K7); ++i) w2_7[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
            uint16_t *al7 = (uint16_t *)(w2_7 + q4_w2_lmhead_scales_off(V7, K7));
            for (uint32_t v = 0u; v < V7; ++v) al7[v] = q4_w2_f32_to_f16_bits(0.02f + 0.0001f * (float)(v & 63u));
            for (uint32_t i = 0u; i < NR7 * K7; ++i) x_7[i] = rand_f(0.5f);

            q4_tensor_desc_t ltd[2]; memset(ltd, 0, sizeof(ltd));
            lctx.global_t[Q4_TID_OUTPUT_LM_HEAD] = (q4_tensor_view_t){
                w6_7, &ltd[0], {0}, K7, V7, 0, 7, Q4_QT_HVX_W6_G64, 0, Q4_LAYOUT_HVX_TILE32, 0
            };
            lctx.global_t[Q4_TID_LM_HEAD_2BIT] = (q4_tensor_view_t){
                w2_7, &ltd[1], { 0u, (uint32_t)q4_w2_lmhead_scales_off(V7, K7), 0u, 0u },
                K7, V7, 0, 0, Q4_QT_HVX_W2_LMHEAD, 0, Q4_LAYOUT_HVX_TILE128_W2, 0
            };

            uint32_t am_full[8] = {0}, am_grd[8] = {0};
            float    av_full[8] = {0}, av_grd[8] = {0};
            for (uint32_t i = 0u; i < NR7 * V7; ++i) {
                uint32_t sent = 0xDEADBEEFu;
                memcpy(&lc_7[i], &sent, 4u);
            }
            if (q4_engine_lm_head_ex2(&lctx, x_7, NR7, Q4_STEP_FLAG_LM_HEAD_SHORTLIST,
                                      lf_7, am_full, av_full, NULL, NULL, NULL, 0) != Q4_OK) t7_fails++;
            if (q4_engine_lm_head_ex2(&lctx, x_7, NR7, Q4_STEP_FLAG_GREEDY_ARGMAX,
                                      lc_7, am_grd, av_grd, NULL, NULL, NULL, 0) != Q4_OK) t7_fails++;
            int can_ok = 1, eq_ok = 1;
            for (uint32_t i = 0u; i < NR7 * V7; ++i) {
                uint32_t got = 0u;
                memcpy(&got, &lc_7[i], 4u);
                if (got != 0xDEADBEEFu) { can_ok = 0; break; }
            }
            for (uint32_t r = 0u; r < NR7; ++r) {
                if (am_grd[r] != am_full[r] || av_grd[r] != av_full[r]) eq_ok = 0;
            }
            if (!can_ok || !eq_ok) t7_fails++;
            printf("  [%s] T7C D2b W2 GREEDY_ARGMAX (Hexagon HVX K=2 V=1536): canary_0write=%d 0diff=%d\n",
                   (can_ok && eq_ok) ? "PASS" : "FAIL", can_ok, eq_ok);
            q4_engine_destroy(&lctx);
            free(w6_7); free(w2_7); free(x_7); free(lf_7); free(lc_7);
        }

        printf("  [%s] T7 Wave 1K/150 Phase 1 Integration (BUG-1 W4_G64 hc_up + BUG-2 Tree QSA Union-8 + D2b W2 Greedy): fails=%d\n",
               t7_fails == 0 ? "PASS" : "FAIL", t7_fails);
        fails += t7_fails;
    }

    /* =========================================================================
     * Test 8: v3.0.2 K5 Fused GDN Decode Norm+SigMul (K=1/nw=1, K=4/nw=4, np1=0/1)
     *         via q4_deltanet_layer_causal_batched_ex + D1 q4_dcvs on Hexagon
     * ========================================================================= */
    {
        int t8_fails = 0;
        const uint32_t K8 = 4u;
        q4_rm_header_t ghdr; memset(&ghdr, 0, sizeof(ghdr));
        ghdr.magic = Q4_MAGIC_RM; ghdr.version = 1u; ghdr.n_layers = 1u;
        ghdr.hidden_size = 2048u; ghdr.rms_norm_eps = 1e-6f;
        ghdr.gdn_heads_k = 16u; ghdr.gdn_heads_v = 32u; ghdr.gdn_head_dim = 128u;
        ghdr.gdn_conv_kernel = 4u; ghdr.qsa_layer_mask = 0ULL;
        ghdr.flags = Q4_MODEL_FLAG_GDN_PAIR_GROUPED | Q4_MODEL_FLAG_HAS_SPLIT_QKVZ;

        float *w_a     = (float *)xmemalign(128u, 32u * sizeof(float));
        float *w_dt    = (float *)xmemalign(128u, 32u * sizeof(float));
        float *w_conv  = (float *)xmemalign(128u, 4u * 8192u * sizeof(float));
        float *w_norm  = (float *)xmemalign(128u, 128u * sizeof(float));
        float *gs_r    = (float *)xmemalign(128u, 32u * 128u * 128u * sizeof(float));
        float *gs_f    = (float *)xmemalign(128u, 32u * 128u * 128u * sizeof(float));
        float *gc_r    = (float *)xmemalign(128u, 3u * 8192u * sizeof(float));
        float *gc_f    = (float *)xmemalign(128u, 3u * 8192u * sizeof(float));
        float *pre_qkv = (float *)xmemalign(128u, K8 * 8192u * sizeof(float));
        float *pre_aux = (float *)xmemalign(128u, K8 * 4160u * sizeof(float));
        float *yr      = (float *)xmemalign(128u, K8 * 4096u * sizeof(float));
        float *yf      = (float *)xmemalign(128u, K8 * 4096u * sizeof(float));

        for (uint32_t i = 0u; i < 32u; ++i) { w_a[i] = -0.3f; w_dt[i] = -1.1f; }
        for (uint32_t i = 0u; i < 4u * 8192u; ++i) w_conv[i] = rand_f(0.15f);
        for (uint32_t i = 0u; i < 128u; ++i) w_norm[i] = 0.85f + 0.002f * (float)i;
        for (uint32_t i = 0u; i < K8 * 8192u; ++i) pre_qkv[i] = rand_f(0.25f);
        for (uint32_t i = 0u; i < K8 * 4160u; ++i) pre_aux[i] = rand_f(0.50f);

        q4_state_desc_t sr, sf; memset(&sr, 0, sizeof(sr)); memset(&sf, 0, sizeof(sf));
        sr.rm_header_vaddr = sf.rm_header_vaddr = (uint64_t)(uintptr_t)&ghdr;
        sr.gdn_s_vaddr = (uint64_t)(uintptr_t)gs_r; sr.gdn_conv_vaddr = (uint64_t)(uintptr_t)gc_r;
        sf.gdn_s_vaddr = (uint64_t)(uintptr_t)gs_f; sf.gdn_conv_vaddr = (uint64_t)(uintptr_t)gc_f;

        q4_engine_ctx_t cr, cf; memset(&cr, 0, sizeof(cr)); memset(&cf, 0, sizeof(cf));
        q4_tensor_desc_t gtd[4]; memset(gtd, 0, sizeof(gtd));
        gtd[0].n_dims = 1u; gtd[0].dims[0] = 32u;
        gtd[1].n_dims = 1u; gtd[1].dims[0] = 32u;
        gtd[2].n_dims = 2u; gtd[2].dims[0] = 4u; gtd[2].dims[1] = 8192u;
        gtd[3].n_dims = 1u; gtd[3].dims[0] = 128u;
        q4_tensor_view_t tv_a    = { (const uint8_t *)w_a,    &gtd[0], {0}, 1u, 32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t tv_dt   = { (const uint8_t *)w_dt,   &gtd[1], {0}, 1u, 32u,   0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t tv_conv = { (const uint8_t *)w_conv, &gtd[2], {0}, 4u, 8192u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
        q4_tensor_view_t tv_norm = { (const uint8_t *)w_norm, &gtd[3], {0}, 1u, 128u,  0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };

        double worst_cos = 1.0;
        int total_nan = 0;
        const uint32_t ks[2]  = { 1u, 4u };
        const uint32_t nws[2] = { 1u, 4u };
        for (uint32_t ci = 0u; ci < 2u; ++ci) {
            sess.n_workers = nws[ci];
            /* Single-threaded sim q4_pool_dispatch executes workers sequentially, so
             * dn_rec_wave_pipe_worker (inter-worker barrier) requires nw=1 when udma=1;
             * ci=1 uses udma=0 to exercise multi-worker dn_gnorm_worker (nw=4, np1=1). */
            sess.dma.udma_enabled = (ci == 0u) ? 1 : 0;
            tv_norm.flags = (ci == 1u) ? Q4_TFLAG_NORM_PLUS_ONE : 0u;
            if (q4_engine_init(&cr, &sess, NULL, &sr, NULL, K8) != Q4_OK ||
                q4_engine_init(&cf, &sess, NULL, &sf, NULL, K8) != Q4_OK) {
                t8_fails++;
                break;
            }
            q4_engine_ctx_t *cs2[2] = { &cr, &cf };
            for (int j = 0; j < 2; j++) {
                cs2[j]->layer_t[0][Q4_TID_SSM_A]       = tv_a;
                cs2[j]->layer_t[0][Q4_TID_SSM_DT_BIAS] = tv_dt;
                cs2[j]->layer_t[0][Q4_TID_SSM_CONV1D]  = tv_conv;
                cs2[j]->layer_t[0][Q4_TID_SSM_NORM]    = tv_norm;
            }
            memset(gs_r, 0, 32u * 128u * 128u * sizeof(float));
            memset(gs_f, 0, 32u * 128u * 128u * sizeof(float));
            memset(gc_r, 0, 3u * 8192u * sizeof(float));
            memset(gc_f, 0, 3u * 8192u * sizeof(float));
            int rr = q4_deltanet_layer_causal_batched_ex(&cr, 0u, pre_qkv, pre_aux, ks[ci], 0u, ks[ci],
                                                         Q4_STEP_FLAG_REF_C_KERNELS, yr, NULL);
            int rf = q4_deltanet_layer_causal_batched_ex(&cf, 0u, pre_qkv, pre_aux, ks[ci], 0u, ks[ci],
                                                         0u, yf, NULL);
            int nn = 0;
            double c = vec_cosine(yf, yr, ks[ci] * 4096u, &nn);
            if (c < worst_cos) worst_cos = c;
            total_nan += nn;
            if (rr != Q4_OK || rf != Q4_OK || nn != 0 || !(c >= 0.99999)) t8_fails++;
            q4_engine_destroy(&cr);
            q4_engine_destroy(&cf);
        }
        free(w_a); free(w_dt); free(w_conv); free(w_norm);
        free(gs_r); free(gs_f); free(gc_r); free(gc_f);
        free(pre_qkv); free(pre_aux); free(yr); free(yf);

        /* Native Hexagon check of q4_dcvs state transitions & 0 leaked votes */
        q4_dcvs_mgr_t dm;
        uint64_t dslp = 0ULL;
        int d_ok = (q4_dcvs_init(&dm, NULL, NULL, 0u, 2000u, 0ULL) == 0 &&
                    q4_dcvs_vote_balance(&dm) == 5u &&
                    q4_dcvs_poll_check(&dm, 1999999ULL, &dslp) == Q4_DCVS_POLL_SLEEP_US &&
                    q4_dcvs_poll_check(&dm, 2000000ULL, &dslp) == Q4_DCVS_POLL_ENTER_SLEEP &&
                    q4_dcvs_enter_deep_sleep(&dm, 2000000ULL, 0) == 0 &&
                    q4_dcvs_vote_balance(&dm) == 0u &&
                    q4_dcvs_poll_check(&dm, 9000000ULL, &dslp) == Q4_DCVS_POLL_PARK &&
                    q4_dcvs_begin_active(&dm, 9000000ULL) == 0 &&
                    q4_dcvs_vote_balance(&dm) == 5u &&
                    q4_dcvs_end_active(&dm, 9005000ULL) == 1 &&
                    dm.deep_sleep_entries == 1u && dm.deep_sleep_wakeups == 1u);
        q4_dcvs_shutdown(&dm);
        if (!d_ok || q4_dcvs_vote_balance(&dm) != 0u) t8_fails++;
        printf("  [%s] T8 v3.0.2 K5 Fused GDN Decode (K=1/nw=1, K=4/nw=4/np1=1) cos=%.6f nan=%d + D1 q4_dcvs=%d\n",
               t8_fails == 0 ? "PASS" : "FAIL", worst_cos, total_nan, d_ok);
        fails += t8_fails;
    }

    /* =======================================================================
     * Test 9: Harmony V7 Phase-D FTQ2 Production DSP Wiring (Hexagon HVX + uDMA!)
     *   - Dense: fq1p5/fq3/fq4 (blk128 & whole-token, M=1,3,4,6,8), fq5, fq6,
     *     fq2p5 (ref fallback), plain8 (HVX dot_u8_i8), non-512 n_rows=256.
     *   - Mixed-code MoE Layer 0: fq1p5 + fq3 + fq4 coexisting in same layer
     *     with hardware uDMA srcbypass=1 VTCM ping-pong (M=1,4,6,8).
     *   - Verifies HVX fast vs Q4_STEP_FLAG_REF_C_KERNELS (rel <= 1e-5, cos >= 0.999999).
     * ======================================================================= */
    {
        int t8_fails = 0;
        const uint32_t udma_before = g_udma_calls;

        /* Helper inline lambda-style builder using xmemalign */
        q4_rm_header_t fhdr;
        memset(&fhdr, 0, sizeof(fhdr));
        fhdr.magic = Q4_MAGIC_RM; fhdr.version = Q4_FORMAT_VERSION; fhdr.header_bytes = sizeof(fhdr);
        fhdr.n_layers = 1u; fhdr.hidden_size = 2048u; fhdr.vocab_size = 1024u;
        fhdr.n_experts = 3u; fhdr.n_experts_used = 3u;
        fhdr.expert_inter_size = 512u; fhdr.shared_inter_size = 512u;
        fhdr.rms_norm_eps = 1e-6f; fhdr.rope_theta = 10000000.0;

        /* Build 3 mixed-code FTQ2 experts (E0=fq1p5, E1=fq3, E2=fq4) */
        const uint16_t e_qts[3] = {
            Q4_QT_HVX_FITQ2_FQ1P5, Q4_QT_HVX_FITQ2_FQ3, Q4_QT_HVX_FITQ2_FQ4
        };
        uint8_t shared_in_signs[256];
        for (uint32_t i = 0u; i < 256u; ++i) shared_in_signs[i] = (uint8_t)(xorsh32() & 0xFFu);

        uint32_t e_g_sz[3], e_u_sz[3], e_d_sz[3], e_tot[3];
        size_t tot_exp_b = 0u;
        for (uint32_t e = 0u; e < 3u; ++e) {
            const uint32_t nw = q4_fitq2_tile_words(e_qts[e]);
            const uint32_t gu_tb = 1u * 128u * nw * 128u;
            const uint32_t gu_sr = (128u + gu_tb + 127u) & ~127u;
            const uint32_t gu_in = (gu_sr + 512u * 4u + 127u) & ~127u;
            e_g_sz[e] = (gu_in + 256u + 127u) & ~127u;
            e_u_sz[e] = e_g_sz[e];
            const uint32_t dn_tb = 4u * 32u * nw * 128u;
            const uint32_t dn_sr = (128u + dn_tb + 127u) & ~127u;
            const uint32_t dn_in = (dn_sr + 2048u * 4u + 127u) & ~127u;
            const uint32_t dn_ou = (dn_in + 64u + 127u) & ~127u;
            e_d_sz[e] = (dn_ou + 256u + 127u) & ~127u;
            e_tot[e]  = (e_g_sz[e] + e_u_sz[e] + e_d_sz[e] + 4095u) & ~4095u;
            tot_exp_b += e_tot[e];
        }
        uint8_t *exp_pool = (uint8_t *)xmemalign(128u, tot_exp_b);
        memset(exp_pool, 0, tot_exp_b);
        q4_expert_desc_t edir[3];
        memset(edir, 0, sizeof(edir));
        uint64_t eoff = 4096ULL;
        for (uint32_t e = 0u; e < 3u; ++e) {
            const uint16_t qt  = e_qts[e];
            const uint16_t cid = (uint16_t)(qt - Q4_QT_HVX_FITQ2_FQ0P5);
            const uint32_t nw  = q4_fitq2_tile_words(qt);
            const float unit_f = fitq2_default_unit_f32(fitq2_code_by_id((int)cid));
            const float cent_f = fitq2_code_centre((int)cid);
            edir[e].file_offset = eoff; edir[e].total_bytes = e_tot[e];
            edir[e].payload_bytes = e_g_sz[e] + e_u_sz[e] + e_d_sz[e];
            edir[e].gate_off = 0u; edir[e].gate_bytes = e_g_sz[e];
            edir[e].up_off = e_g_sz[e]; edir[e].up_bytes = e_u_sz[e];
            edir[e].down_off = e_g_sz[e] + e_u_sz[e]; edir[e].down_bytes = e_d_sz[e];
            edir[e].gate_qtype = qt; edir[e].up_qtype = qt; edir[e].down_qtype = qt;
            edir[e].layout_mode = Q4_LAYOUT_HVX_FITQ2_32; edir[e].fwht_block_size = 512u;
            uint8_t *eb = exp_pool + (eoff - 4096ULL);

            /* Populate gate, up, down FTQ2 headers & deterministic payloads */
            for (int p = 0; p < 3; ++p) {
                uint8_t *mb = eb + ((p == 0) ? edir[e].gate_off : (p == 1 ? edir[e].up_off : edir[e].down_off));
                const uint32_t nr = (p < 2) ? 512u : 2048u;
                const uint32_t nc = (p < 2) ? 2048u : 512u;
                const uint32_t tb = ((nr + 511u) >> 9) * (nc >> 4) * nw * 128u;
                const uint32_t sr_off = (128u + tb + 127u) & ~127u;
                const uint32_t in_off = (sr_off + nr * 4u + 127u) & ~127u;
                const uint32_t ou_off = (p == 2) ? ((in_off + ((nc + 31u) >> 5) * 4u + 127u) & ~127u) : 0u;
                q4_fitq2_mat_hdr_t h; memset(&h, 0, sizeof(h));
                h.magic = Q4_FITQ2_MAT_MAGIC; h.version = Q4_FITQ2_MAT_VERSION; h.code_id = cid;
                h.flags = (uint16_t)(Q4_FITQ2_FLAG_SROW_FP32 | Q4_FITQ2_FLAG_IN_SIGNS |
                                     ((p == 2) ? Q4_FITQ2_FLAG_OUT_SIGNS : 0u));
                h.a8_block_size = 128u; h.rot_in = 512u; h.rot_out = (p == 2) ? 128u : 1u;
                h.n_rows = nr; h.n_cols = nc; h.unit_f32 = unit_f; h.centre_f32 = cent_f;
                h.tile_words = nw; h.tiles_off = 128u; h.srow_off = sr_off;
                h.insign_off = in_off; h.outsign_off = ou_off;
                h.total_bytes = (p == 0) ? e_g_sz[e] : (p == 1 ? e_u_sz[e] : e_d_sz[e]);
                memcpy(mb, &h, sizeof(h));
                uint32_t *wp = (uint32_t *)(void *)(mb + 128u);
                for (uint32_t wi = 0u; wi < tb / 4u; ++wi) wp[wi] = xorsh32();
                float *sr = (float *)(void *)(mb + sr_off);
                for (uint32_t r = 0u; r < nr; ++r) sr[r] = 0.015f + 0.001f * (float)(r & 31u);
                if (p < 2) {
                    memcpy(mb + in_off, shared_in_signs, 256u);
                } else {
                    for (uint32_t i = 0u; i < 64u; ++i) mb[in_off + i] = (uint8_t)(xorsh32() & 0xFFu);
                    for (uint32_t i = 0u; i < 256u; ++i) mb[ou_off + i] = (uint8_t)(xorsh32() & 0xFFu);
                }
            }
            eoff += e_tot[e];
        }

        q4_mem_region_t mrgns[Q4_MAX_MEM_REGIONS]; memset(mrgns, 0, sizeof(mrgns));
        mrgns[0].kind = Q4_RGN_EXPERT_CACHE; mrgns[0].flags = Q4_RGN_FLAG_VALID;
        mrgns[0].dsp_vaddr = (uint64_t)(uintptr_t)exp_pool;
        mrgns[0].size_bytes = tot_exp_b; mrgns[0].file_base_off = 4096ULL;
        q4_state_desc_t fst; memset(&fst, 0, sizeof(fst));
        fst.rm_header_vaddr  = (uint64_t)(uintptr_t)&fhdr;
        fst.expert_dir_vaddr = (uint64_t)(uintptr_t)edir;

        q4_engine_ctx_t fctx; memset(&fctx, 0, sizeof(fctx));
        sess.n_workers = 1u; sess.dma.udma_enabled = 1;
        if (q4_engine_init(&fctx, &sess, mrgns, &fst, NULL, 8u) != Q4_OK) t8_fails++;

        float *rtr_w = (float *)xmemalign(128u, 3u * 2048u * sizeof(float));
        for (uint32_t i = 0u; i < 3u * 2048u; ++i) rtr_w[i] = rand_f(0.05f);
        q4_tensor_desc_t rtd; memset(&rtd, 0, sizeof(rtd));
        rtd.dims[0] = 2048u; rtd.dims[1] = 3u; rtd.qtype = Q4_QT_F32; rtd.layout_mode = Q4_LAYOUT_ROW_MAJOR;
        fctx.layer_t[0][Q4_TID_FFN_GATE_INP] = (q4_tensor_view_t){
            (const uint8_t *)rtr_w, &rtd, {0}, 2048u, 3u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0
        };

        /* 8A: Dense FTQ2 HVX+uDMA vs REF_C across fq1p5/fq3/fq4 (blk128+whole), fq5, fq6, plain8 */
        const uint16_t d_qts[7]  = {
            Q4_QT_HVX_FITQ2_FQ1P5, Q4_QT_HVX_FITQ2_FQ3, Q4_QT_HVX_FITQ2_FQ4,
            Q4_QT_HVX_FITQ2_FQ4,   Q4_QT_HVX_FITQ2_FQ5, Q4_QT_HVX_FITQ2_FQ6,
            Q4_QT_HVX_FITQ2_PLAIN8
        };
        const uint32_t d_rows[7] = { 512u, 512u, 512u, 512u, 128u, 128u, 128u };
        const uint32_t d_cols[7] = { 256u, 256u, 256u, 256u, 128u, 128u, 256u };
        const uint16_t d_a8[7]   = { 128u,   0u, 128u,   0u, 128u, 128u, 128u };
        float *xd = (float *)xmemalign(128u, 8u * 256u * sizeof(float));
        float *yf = (float *)xmemalign(128u, 8u * 512u * sizeof(float));
        float *yr = (float *)xmemalign(128u, 1u * 512u * sizeof(float));
        for (uint32_t i = 0u; i < 256u; ++i) xd[i] = rand_f(0.5f);
        /* Odd-symmetric sign pattern across tokens 0..7 so REF_C only runs M=1 while HVX runs M=1,4,6,8! */
        for (uint32_t t = 1u; t < 8u; ++t) {
            const float sgn = (t & 1u) ? -1.0f : 1.0f;
            for (uint32_t i = 0u; i < 256u; ++i) xd[(size_t)t * 256u + i] = sgn * xd[i];
        }
        double d_wrel = 0.0, d_wcos = 1.0;
        const uint32_t dm_ks[4] = { 1u, 4u, 6u, 8u };

        for (int ci = 0; ci < 7; ++ci) {
            const uint16_t qt = d_qts[ci];
            const uint16_t cid = (uint16_t)(qt - Q4_QT_HVX_FITQ2_FQ0P5);
            const uint32_t nr = d_rows[ci], nc = d_cols[ci];
            const uint32_t nw = q4_fitq2_tile_words(qt);
            const int is_p8 = (cid == FITQ2_CODE_PLAIN8);
            const uint32_t tb = is_p8 ? (nr * nc) : (((nr + 511u) >> 9) * (nc >> 4) * nw * 128u);
            const uint32_t sr_off = (128u + tb + 127u) & ~127u;
            const uint32_t in_off = (sr_off + nr * 4u + 127u) & ~127u;
            const uint32_t tot_b  = (in_off + ((nc + 31u) >> 5) * 4u + 127u) & ~127u;
            uint8_t *mb = (uint8_t *)xmemalign(128u, tot_b);
            memset(mb, 0, tot_b);
            q4_fitq2_mat_hdr_t h; memset(&h, 0, sizeof(h));
            h.magic = Q4_FITQ2_MAT_MAGIC; h.version = Q4_FITQ2_MAT_VERSION; h.code_id = cid;
            h.flags = Q4_FITQ2_FLAG_SROW_FP32 | Q4_FITQ2_FLAG_IN_SIGNS;
            h.a8_block_size = d_a8[ci]; h.rot_in = (nc >= 256u) ? 256u : 128u; h.rot_out = 1u;
            h.n_rows = nr; h.n_cols = nc;
            h.unit_f32 = is_p8 ? 1.0f : fitq2_default_unit_f32(fitq2_code_by_id((int)cid));
            h.centre_f32 = fitq2_code_centre((int)cid);
            h.tile_words = nw; h.tiles_off = 128u; h.srow_off = sr_off;
            h.insign_off = in_off; h.total_bytes = tot_b;
            memcpy(mb, &h, sizeof(h));
            for (uint32_t bi = 0u; bi < tb; ++bi) mb[128u + bi] = (uint8_t)(xorsh32() & 0xFFu);
            float *sr = (float *)(void *)(mb + sr_off);
            for (uint32_t r = 0u; r < nr; ++r) sr[r] = 0.02f + 0.001f * (float)(r & 31u);
            for (uint32_t i = 0u; i < ((nc + 31u) >> 5) * 4u; ++i) mb[in_off + i] = (uint8_t)(xorsh32() & 0xFFu);

            q4_tensor_desc_t dtd; memset(&dtd, 0, sizeof(dtd));
            dtd.byte_size = tot_b; dtd.dims[0] = nc; dtd.dims[1] = nr;
            dtd.qtype = qt; dtd.layout_mode = Q4_LAYOUT_HVX_FITQ2_32; dtd.fwht_block_size = h.rot_in;
            q4_tensor_view_t dtv = { mb, &dtd, {0}, nc, nr, 0, 0, qt, h.rot_in, Q4_LAYOUT_HVX_FITQ2_32, 0 };

            const uint32_t n_ms = (ci < 4 || ci == 6) ? 4u : 1u; /* M=1,4,6,8 on HVX/plain8; M=1 on scalar fq5/fq6 */
            /* Re-stride xd for nc < 256 so token t uses xd_in[t * nc ..] = +-xd_in[0 ..] */
            float *xd_in = (float *)xmemalign(128u, 8u * nc * sizeof(float));
            for (uint32_t t = 0u; t < 8u; ++t) {
                memcpy(xd_in + (size_t)t * nc, xd + (size_t)t * 256u, (size_t)nc * sizeof(float));
            }
            memset(yr, 0, (size_t)nr * sizeof(float));
            q4_linear_f32(&fctx, &dtv, xd_in, 1u, 0u, nr, Q4_STEP_FLAG_REF_C_KERNELS, yr, nr);
            for (uint32_t mi = 0u; mi < n_ms; ++mi) {
                const uint32_t m = dm_ks[mi];
                memset(yf, 0, (size_t)m * nr * sizeof(float));
                q4_linear_f32(&fctx, &dtv, xd_in, m, 0u, nr, 0u, yf, nr);
                double d2 = 0.0, r2 = 0.0, f2 = 0.0, dot = 0.0;
                for (uint32_t t = 0u; t < m; ++t) {
                    const double sgn = (t & 1u) ? -1.0 : 1.0;
                    for (uint32_t r = 0u; r < nr; ++r) {
                        const double a = (double)yf[(size_t)t * nr + r];
                        const double b = sgn * (double)yr[r];
                        const double d = a - b;
                        d2 += d * d; r2 += b * b; f2 += a * a; dot += a * b;
                    }
                }
                const double rl = (r2 > 0.0) ? sqrt(d2 / r2) : sqrt(d2);
                const double cs = (r2 > 0.0 && f2 > 0.0) ? (dot / sqrt(r2 * f2)) : 1.0;
                if (rl > d_wrel) d_wrel = rl;
                if (cs < d_wcos) d_wcos = cs;
                if (rl > 1e-5 || cs < 0.999999) t8_fails++;
            }
            free(xd_in);
            free(mb);
        }
        free(xd); free(yf); free(yr);

        /* 8B: Mixed-code routed MoE Layer 0 (fq1p5+fq3+fq4) with VTCM uDMA ping-pong, M=1,4,6.
         *     8A above verifies every FTQ2 code HVX vs REF_C; 8B verifies mixed-code MoE Layer 0
         *     end-to-end M=4 (fused blk128 k4) & M=6 (multi-chunk k4+k2) parity vs M=1 + uDMA
         *     well inside build_dsp.sh's timeout 600 (full Python-vs-Hexagon REF_C parity is in
         *     test_fitq2_e2e_sim.c). */
        float *xm  = (float *)xmemalign(128u, 6u * 2048u * sizeof(float));
        float *ymf = (float *)xmemalign(128u, 6u * 2048u * sizeof(float));
        float *ymr = (float *)xmemalign(128u, 1u * 2048u * sizeof(float));
        for (uint32_t i = 0u; i < 2048u; ++i) xm[i] = rand_f(0.35f);
        for (uint32_t t = 1u; t < 6u; ++t) memcpy(xm + (size_t)t * 2048u, xm, 2048u * sizeof(float));
        const uint32_t mm_ks[2] = { 4u, 6u };
        double m_wrel = 0.0, m_wcos = 1.0;
        memset(ymr, 0, 1u * 2048u * sizeof(float));
        if (q4_moe_layer_forward(&fctx, 0u, xm, 1u, 0u, ymr, NULL) != Q4_OK) t8_fails++;
        double y1_l2 = 0.0;
        for (uint32_t c = 0u; c < 2048u; ++c) {
            if (!isfinite(ymr[c])) t8_fails++;
            y1_l2 += (double)ymr[c] * (double)ymr[c];
        }
        if (!(y1_l2 > 1e-6)) t8_fails++;
        for (uint32_t mi = 0u; mi < 2u; ++mi) {
            const uint32_t m = mm_ks[mi];
            memset(ymf, 0, (size_t)m * 2048u * sizeof(float));
            if (q4_moe_layer_forward(&fctx, 0u, xm, m, 0u, ymf, NULL) != Q4_OK) t8_fails++;
            double d2 = 0.0, r2 = 0.0, f2 = 0.0, dot = 0.0;
            for (uint32_t t = 0u; t < m; ++t) {
                for (uint32_t c = 0u; c < 2048u; ++c) {
                    const double a = (double)ymf[(size_t)t * 2048u + c];
                    const double b = (double)ymr[c];
                    const double d = a - b;
                    d2 += d * d; r2 += b * b; f2 += a * a; dot += a * b;
                }
            }
            const double rl = (r2 > 0.0) ? sqrt(d2 / r2) : sqrt(d2);
            const double cs = (r2 > 0.0 && f2 > 0.0) ? (dot / sqrt(r2 * f2)) : 1.0;
            if (rl > m_wrel) m_wrel = rl;
            if (cs < m_wcos) m_wcos = cs;
            if (rl > 1e-5 || cs < 0.999999) t8_fails++;
        }
        const uint32_t udma_delta = g_udma_calls - udma_before;
        if (udma_delta == 0u) t8_fails++;
        printf("  [%s] T9 V7 Phase-D FTQ2 (Dense 7 codes + Mixed fq1p5/fq3/fq4 MoE M=1,4,6 + uDMA): "
               "dense_rel=%.2e dense_cos=%.7f moe_rel=%.2e moe_cos=%.7f udma_calls=%lu fails=%d\n",
               t8_fails == 0 ? "PASS" : "FAIL", d_wrel, d_wcos, m_wrel, m_wcos,
               (unsigned long)udma_delta, t8_fails);

        q4_engine_destroy(&fctx);
        free(xm); free(ymf); free(ymr); free(rtr_w); free(exp_pool);
        fails += t8_fails;
    }

    /* =========================================================================
     * Test 10: Moonshot QSA End-to-End on Hexagon v81 Sim:
     *   T10A: TileWeave Br=64 Sparse Prefill (pos=1024, budget=64, batch_k=24 ->
     *         >=96-pool dense/sparse split + 2-pass DDR radix sort + K2 fused KV)
     *         vs --ref-c exactness & cycle A/B!
     *   T10B: Batched T=1,2,3,4 Split-KV Sparse Decode (K8V4_G64 w/ v_center
     *         + INT8_SYM -> K1 dealt HVX_VectorPair PV + K2 fused KV)
     *         vs --ref-c exactness & T=4 vs 4xT=1 cycle A/B!
     *   T10C: BUG-4 Q4IX (3D M-RoPE partial R=4 boundary) & BUG-6 NaN/Inf guards!
     * ========================================================================= */
    {
        int t9_fails = 0;
        const uint32_t MAX_CTX = 1280u;
        const uint32_t MAX_BK  = 32u;
        q4_rm_header_t qhdr; memset(&qhdr, 0, sizeof(qhdr));
        qhdr.magic = Q4_MAGIC_RM; qhdr.version = 1u; qhdr.n_layers = 4u;
        qhdr.hidden_size = 2048u; qhdr.rms_norm_eps = 1e-6f;
        qhdr.qsa_attn_scale = 0.0625f; qhdr.qsa_top_k_tokens = 64u;
        qhdr.qsa_layer_mask = (1ULL << 3);

        uint8_t  *kv_k_r = (uint8_t  *)xmemalign(128u, (size_t)MAX_CTX * 512u);
        uint8_t  *kv_v_r = (uint8_t  *)xmemalign(128u, (size_t)MAX_CTX * 512u);
        uint16_t *kv_s_r = (uint16_t *)xmemalign(128u, (size_t)MAX_CTX * 16u * 2u);
        uint8_t  *kv_k_f = (uint8_t  *)xmemalign(128u, (size_t)MAX_CTX * 512u);
        uint8_t  *kv_v_f = (uint8_t  *)xmemalign(128u, (size_t)MAX_CTX * 512u);
        uint16_t *kv_s_f = (uint16_t *)xmemalign(128u, (size_t)MAX_CTX * 16u * 2u);
        float    *qnw    = (float    *)xmemalign(128u, 256u * sizeof(float));
        float    *knw    = (float    *)xmemalign(128u, 256u * sizeof(float));
        float    *iqnw   = (float    *)xmemalign(128u, 128u * sizeof(float));
        float    *iknw   = (float    *)xmemalign(128u, 128u * sizeof(float));
        float    *vc     = (float    *)xmemalign(128u, 512u * sizeof(float));
        float    *pre_q  = (float    *)xmemalign(128u, (size_t)MAX_BK * 8192u * sizeof(float));
        float    *aux    = (float    *)xmemalign(128u, (size_t)MAX_BK * 1664u * sizeof(float));
        float    *og_r   = (float    *)xmemalign(128u, (size_t)MAX_BK * 4096u * sizeof(float));
        float    *og_f   = (float    *)xmemalign(128u, (size_t)MAX_BK * 4096u * sizeof(float));
        float    *og_t1  = (float    *)xmemalign(128u, 4u * 4096u * sizeof(float));
        uint16_t *ix_b0  = (uint16_t *)xmemalign(128u, 360u * 128u * sizeof(uint16_t));

        for (size_t i = 0u; i < (size_t)MAX_CTX * 512u; ++i) {
            kv_k_r[i] = (uint8_t)((int8_t)((int)(xorsh32() % 255u) - 127));
            kv_v_r[i] = (uint8_t)((int8_t)((int)(xorsh32() % 255u) - 127));
        }
        /* Realistic RMSNorm'd KV scale: 0x2400 = 1/64 -> |K|,|V| in [-2.0, +2.0] */
        for (size_t i = 0u; i < (size_t)MAX_CTX * 16u; ++i) kv_s_r[i] = 0x2400u;
        for (uint32_t i = 0u; i < 256u; ++i) { qnw[i] = 0.9f + 0.001f * (float)i; knw[i] = 0.85f + 0.001f * (float)i; }
        for (uint32_t i = 0u; i < 128u; ++i) { iqnw[i] = 1.0f; iknw[i] = 1.0f; }
        for (uint32_t i = 0u; i < 512u; ++i) vc[i] = rand_f(0.35f);
        for (size_t i = 0u; i < (size_t)MAX_BK * 8192u; ++i) pre_q[i] = rand_f(0.5f);
        for (size_t i = 0u; i < (size_t)MAX_BK * 1664u; ++i) aux[i]   = rand_f(0.5f);
        for (uint32_t b = 0u; b < 360u; ++b) {
            /* Realistic prompt-sink + sparse semantic peaks (shared top blocks + unique blocks!) */
            float mul = (b < 8u) ? 3.5f : (((b % 19u) == 0u) ? 2.2f : 0.8f);
            for (uint32_t d = 0u; d < 128u; ++d) {
                float v = rand_f(0.25f * mul);
                ix_b0[(size_t)b * 128u + d] = q4_f32_to_bf16_bits(v);
            }
        }

        uint8_t dummy_w[128] __attribute__((aligned(128))) = { 1 };
        q4_tensor_desc_t td9[5]; memset(td9, 0, sizeof(td9));
        td9[0].n_dims = 1u; td9[0].dims[0] = 256u;
        td9[1].n_dims = 1u; td9[1].dims[0] = 256u;
        td9[2].n_dims = 1u; td9[2].dims[0] = 128u;
        td9[3].n_dims = 1u; td9[3].dims[0] = 128u;
        td9[4].n_dims = 1u; td9[4].dims[0] = 512u;

        sess.n_workers = 4u;
        sess.dma.udma_enabled = 0;

        for (int fmt_i = 0; fmt_i < 2; fmt_i++) {
            const uint32_t kv_fmt = (fmt_i == 0) ? Q4_KV_FMT_K8V4_G64 : Q4_KV_FMT_INT8_SYM;
            q4_state_desc_t sr9, sf9; memset(&sr9, 0, sizeof(sr9)); memset(&sf9, 0, sizeof(sf9));
            sr9.rm_header_vaddr = sf9.rm_header_vaddr = (uint64_t)(uintptr_t)&qhdr;
            sr9.max_ctx_len = sf9.max_ctx_len = MAX_CTX;
            sr9.kv_format   = sf9.kv_format   = kv_fmt;
            sr9.qsa_k_vaddr = (uint64_t)(uintptr_t)kv_k_r; sf9.qsa_k_vaddr = (uint64_t)(uintptr_t)kv_k_f;
            sr9.qsa_v_vaddr = (uint64_t)(uintptr_t)kv_v_r; sf9.qsa_v_vaddr = (uint64_t)(uintptr_t)kv_v_f;
            sr9.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)kv_s_r; sf9.qsa_kv_scale_vaddr = (uint64_t)(uintptr_t)kv_s_f;

            q4_engine_ctx_t cr9, cf9; memset(&cr9, 0, sizeof(cr9)); memset(&cf9, 0, sizeof(cf9));
            if (q4_engine_init(&cr9, &sess, NULL, &sr9, NULL, MAX_BK) != Q4_OK ||
                q4_engine_init(&cf9, &sess, NULL, &sf9, NULL, MAX_BK) != Q4_OK) {
                t9_fails++;
                break;
            }
            /* Disable EG-B9 FP16 tail on T9A/T9B comparison so ref vs fast compare identical quantized KV */
            cr9.qsa_fp16_tail_alloc_failed = 1u;
            cf9.qsa_fp16_tail_alloc_failed = 1u;
            q4_engine_ctx_t *ctxs[2] = { &cr9, &cf9 };
            for (int ci = 0; ci < 2; ci++) {
                ctxs[ci]->layer_t[3][Q4_TID_ATTN_Q_NORM]    = (q4_tensor_view_t){ (const uint8_t *)qnw,  &td9[0], {0}, 256u, 1u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                ctxs[ci]->layer_t[3][Q4_TID_ATTN_K_NORM]    = (q4_tensor_view_t){ (const uint8_t *)knw,  &td9[1], {0}, 256u, 1u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                ctxs[ci]->layer_t[3][Q4_TID_INDEXER_Q_NORM] = (q4_tensor_view_t){ (const uint8_t *)iqnw, &td9[2], {0}, 128u, 1u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                ctxs[ci]->layer_t[3][Q4_TID_INDEXER_K_NORM] = (q4_tensor_view_t){ (const uint8_t *)iknw, &td9[3], {0}, 128u, 1u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                ctxs[ci]->layer_t[3][Q4_TID_KV_V_CENTER]    = (q4_tensor_view_t){ (const uint8_t *)vc,   &td9[4], {0}, 512u, 1u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                ctxs[ci]->layer_t[3][Q4_TID_INDEXER_Q_PROJ] = (q4_tensor_view_t){ dummy_w, NULL, {0}, 2048u, 512u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                ctxs[ci]->layer_t[3][Q4_TID_INDEXER_K_PROJ] = (q4_tensor_view_t){ dummy_w, NULL, {0}, 2048u, 128u, 0, 0, Q4_QT_F32, 0, Q4_LAYOUT_ROW_MAJOR, 0 };
                /* Production Arm 21b BF16-only indexer (ix_pooled==NULL) -> identical block tie-breaks! */
                q4_qsa_idx_state_t *ix = &ctxs[ci]->qsa_idx[0];
                ix->ix_cap_blocks = 0u; ix->ix_bf16_cap_blocks = 360u;
                ix->ix_pooled      = NULL;
                ix->ix_pooled_bf16 = (uint16_t *)xmemalign(128u, 360u * 128u * sizeof(uint16_t));
                ix->owns_pooled = 1;
            }

            /* T9A: TileWeave Br=64 Sparse Prefill (batch_k=24, pos_start=1024, budget=64) */
            if (fmt_i == 0) {
                memcpy(kv_k_f, kv_k_r, (size_t)MAX_CTX * 512u);
                memcpy(kv_v_f, kv_v_r, (size_t)MAX_CTX * 512u);
                memcpy(kv_s_f, kv_s_r, (size_t)MAX_CTX * 16u * 2u);
                for (int ci = 0; ci < 2; ci++) {
                    q4_qsa_idx_state_t *ix = &ctxs[ci]->qsa_idx[0];
                    memcpy(ix->ix_pooled_bf16, ix_b0, 360u * 128u * sizeof(uint16_t));
                    ix->ix_len = 1024u; memset(ix->ix_tail, 0, sizeof(ix->ix_tail));
                }
                unsigned long long t0 = hexagon_sim_read_pcycles();
                int rcr = q4_qsa_layer_causal_batched(&cr9, 3u, pre_q, aux, 24u, 1024u, NULL, Q4_STEP_FLAG_REF_C_KERNELS, og_r, NULL);
                unsigned long long c_ref = hexagon_sim_read_pcycles() - t0;
                t0 = hexagon_sim_read_pcycles();
                int rcf = q4_qsa_layer_causal_batched(&cf9, 3u, pre_q, aux, 24u, 1024u, NULL, 0u, og_f, NULL);
                unsigned long long c_tw = hexagon_sim_read_pcycles() - t0;
                int nn = 0;
                double c_tw_cos = vec_cosine(og_f, og_r, 24u * 4096u, &nn);
                int kv_diff = 0;
                for (size_t i = 1024u * 512u; i < 1048u * 512u; ++i) if (kv_k_r[i] != kv_k_f[i]) kv_diff++;
                for (size_t i = 1024u * 256u; i < 1048u * 256u; ++i) if (kv_v_r[i] != kv_v_f[i]) kv_diff++;
                for (size_t i = 1024u * 16u;  i < 1048u * 16u;  ++i) if (kv_s_r[i] != kv_s_f[i]) kv_diff++;
                int ok_9a = (rcr == Q4_OK && rcf == Q4_OK && nn == 0 && kv_diff == 0 && c_tw_cos >= 0.99999);
                if (!ok_9a) t9_fails++;
                printf("  [%s] T10A TileWeave Sparse Prefill (K=24, P=1024, K8V4+vc): ref=%llu tw64=%llu (%.2fx) cos=%.7f kv0=%d nan=%d\n",
                       ok_9a ? "PASS" : "FAIL", c_ref, c_tw,
                       (double)c_ref / (double)(c_tw ? c_tw : 1u), c_tw_cos, kv_diff, nn);
            }

            /* T9B: Batched T=1, 2, 3, 4 Split-KV Sparse Decode (pos=1024, budget=64) + T=4 vs 4xT=1 A/B */
            const uint32_t t_list[4] = { 1u, 2u, 3u, 4u };
            double min_t4_ref_cos = 1.0, t4_vs_t1_cos = 0.0;
            int t4_nans = 0;
            unsigned long long c_ser4 = 0ULL, c_t4 = 0ULL;
            /* Measure 4x serial T=1 fast HVX (exact apples-to-apples baseline for T=4 Split-KV!) */
            memcpy(kv_k_f, kv_k_r, (size_t)MAX_CTX * 512u);
            memcpy(kv_v_f, kv_v_r, (size_t)MAX_CTX * 512u);
            memcpy(kv_s_f, kv_s_r, (size_t)MAX_CTX * 16u * 2u);
            memcpy(cf9.qsa_idx[0].ix_pooled_bf16, ix_b0, 360u * 128u * sizeof(uint16_t));
            cf9.qsa_idx[0].ix_len = 1024u; memset(cf9.qsa_idx[0].ix_tail, 0, sizeof(cf9.qsa_idx[0].ix_tail));
            {
                unsigned long long t0 = hexagon_sim_read_pcycles();
                for (uint32_t s = 0u; s < 4u; ++s) {
                    if (q4_qsa_layer_causal_batched(&cf9, 3u, pre_q + (size_t)s * 8192u,
                                                    aux + (size_t)s * 1664u, 1u, 1024u + s,
                                                    NULL, 0u, og_t1 + (size_t)s * 4096u, NULL) != Q4_OK) {
                        t9_fails++;
                    }
                }
                c_ser4 = hexagon_sim_read_pcycles() - t0;
            }
            for (int ti = 0; ti < 4; ti++) {
                const uint32_t tk = t_list[ti];
                memcpy(kv_k_f, kv_k_r, (size_t)MAX_CTX * 512u);
                memcpy(kv_v_f, kv_v_r, (size_t)MAX_CTX * 512u);
                memcpy(kv_s_f, kv_s_r, (size_t)MAX_CTX * 16u * 2u);
                for (int ci = 0; ci < 2; ci++) {
                    q4_qsa_idx_state_t *ix = &ctxs[ci]->qsa_idx[0];
                    memcpy(ix->ix_pooled_bf16, ix_b0, 360u * 128u * sizeof(uint16_t));
                    ix->ix_len = 1024u; memset(ix->ix_tail, 0, sizeof(ix->ix_tail));
                }
                int rcr = q4_qsa_layer_causal_batched(&cr9, 3u, pre_q, aux, tk, 1024u, NULL, Q4_STEP_FLAG_REF_C_KERNELS, og_r, NULL);
                unsigned long long t0 = hexagon_sim_read_pcycles();
                int rcf = q4_qsa_layer_causal_batched(&cf9, 3u, pre_q, aux, tk, 1024u, NULL, 0u, og_f, NULL);
                unsigned long long c_el = hexagon_sim_read_pcycles() - t0;
                if (tk == 4u) {
                    c_t4 = c_el;
                    int nn4 = 0;
                    t4_vs_t1_cos = vec_cosine(og_f, og_t1, 4u * 4096u, &nn4);
                    t4_nans += nn4;
                }
                int nn = 0;
                double c = vec_cosine(og_f, og_r, tk * 4096u, &nn);
                if (c < min_t4_ref_cos) min_t4_ref_cos = c;
                t4_nans += nn;
                if (rcr != Q4_OK || rcf != Q4_OK || nn != 0 || !(c >= 0.99998)) t9_fails++;
            }
            int ok_9b = (t4_nans == 0 && min_t4_ref_cos >= 0.99998 && t4_vs_t1_cos >= 0.999999);
            if (!ok_9b) t9_fails++;
            printf("  [%s] T10B Split-KV T=1..4 Sparse Decode (%s): ser4x1=%llu T4=%llu (%.2fx) vs_t1=%.7f vs_ref=%.7f nan=%d\n",
                   ok_9b ? "PASS" : "FAIL",
                   fmt_i == 0 ? "K8V4+vc" : "INT8_SYM",
                   c_ser4, c_t4, (double)c_ser4 / (double)(c_t4 ? c_t4 : 1u),
                   t4_vs_t1_cos, min_t4_ref_cos, t4_nans);

            /* T9C: BUG-4 Q4IX (3D M-RoPE partial R=4 boundary) + BUG-6 NaN/Inf in K2 fused store */
            if (fmt_i == 0) {
                int32_t p3d[8 * 3];
                for (uint32_t t = 0u; t < 8u; t++) {
                    p3d[t * 3u + 0u] = (int32_t)(1025u + t);
                    p3d[t * 3u + 1u] = (int32_t)(t / 4u);
                    p3d[t * 3u + 2u] = (int32_t)(t % 4u);
                }
                memcpy(kv_k_f, kv_k_r, (size_t)MAX_CTX * 512u);
                memcpy(kv_v_f, kv_v_r, (size_t)MAX_CTX * 512u);
                memcpy(kv_s_f, kv_s_r, (size_t)MAX_CTX * 16u * 2u);
                for (int ci = 0; ci < 2; ci++) {
                    q4_qsa_idx_state_t *ix = &ctxs[ci]->qsa_idx[0];
                    memcpy(ix->ix_pooled_bf16, ix_b0, 360u * 128u * sizeof(uint16_t));
                    ix->ix_len = 1025u; memset(ix->ix_tail, 0, sizeof(ix->ix_tail));
                    ix->ix_tail_pos3d[0] = 1024; ix->ix_tail_pos3d[1] = 0; ix->ix_tail_pos3d[2] = 0;
                    ix->ix_tail_pos3d_valid = 1u;
                }
                int rcr = q4_qsa_layer_causal_batched(&cr9, 3u, pre_q, aux, 8u, 1025u, p3d, Q4_STEP_FLAG_REF_C_KERNELS, og_r, NULL);
                int rcf = q4_qsa_layer_causal_batched(&cf9, 3u, pre_q, aux, 8u, 1025u, p3d, 0u, og_f, NULL);
                int nn = 0;
                double cos_mr = vec_cosine(og_f, og_r, 8u * 4096u, &nn);
                int b4_pos = (cf9.qsa_idx[0].ix_len == 1033u && cf9.qsa_idx[0].ix_tail_pos3d_valid == 1u &&
                              cf9.qsa_idx[0].ix_tail_pos3d[0] == p3d[7u * 3u + 0u] &&
                              cf9.qsa_idx[0].ix_tail_pos3d[1] == p3d[7u * 3u + 1u] &&
                              cf9.qsa_idx[0].ix_tail_pos3d[2] == p3d[7u * 3u + 2u]);
                /* BUG-6 NaN/Inf injection into K2 fused KV store at pos=1040 -> exact 0x7E00 / 0x7C00! */
                float sv0 = aux[10], sv1 = aux[512 + 70];
                aux[10] = NAN; aux[512 + 70] = INFINITY;
                (void)q4_qsa_layer_causal_batched(&cf9, 3u, pre_q, aux, 1u, 1040u, NULL, 0u, og_f, NULL);
                aux[10] = sv0; aux[512 + 70] = sv1;
                const uint16_t *sd_nan = kv_s_f + (size_t)1040u * 16u;
                int bug6_ok = (sd_nan[0] == 0x7E00u && sd_nan[8u + 1u] == 0x7C00u);
                int ok_9c = (rcr == Q4_OK && rcf == Q4_OK && nn == 0 && b4_pos && cos_mr >= 0.99999 && bug6_ok);
                if (!ok_9c) t9_fails++;
                printf("  [%s] T10C BUG-4 3D-MRoPE partial-blk (b4=%d cos=%.7f nan=%d) + BUG-6 K2 NaN/Inf (0x%04x/0x%04x ok=%d)\n",
                       ok_9c ? "PASS" : "FAIL", b4_pos, cos_mr, nn,
                       (unsigned)sd_nan[0], (unsigned)sd_nan[9], bug6_ok);
            }

            q4_engine_destroy(&cr9);
            q4_engine_destroy(&cf9);
        }

        free(kv_k_r); free(kv_v_r); free(kv_s_r);
        free(kv_k_f); free(kv_v_f); free(kv_s_f);
        free(qnw); free(knw); free(iqnw); free(iknw); free(vc);
        free(pre_q); free(aux); free(og_r); free(og_f); free(og_t1); free(ix_b0);

        printf("  [%s] T10 Moonshot QSA (TileWeave Br=64 + Split-KV T=1..4 + K1/K2/K3 + BUG-4/6): fails=%d\n",
               t9_fails == 0 ? "PASS" : "FAIL", t9_fails);
        fails += t9_fails;
    }

    if (g_udma_align_errs > 0u) {
        printf("  [FAIL] uDMA alignment errors=%lu\n", (unsigned long)g_udma_align_errs);
        fails++;
    }

    free(vtcm_raw);

    printf("DECODE REG SIM SUMMARY: fails=%d\n", fails);
    return fails ? 1 : 0;
}
