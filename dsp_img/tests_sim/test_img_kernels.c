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

struct q4_img_session_s {
    q4_vtcm_arena_t vtcm;
    q4_dma_ctx_t    dma;
    uint8_t        *worker_scr;
    uint32_t        worker_scr_bytes;
    int             hmx_available;
};

void q4_img_pool_dispatch(q4_img_session_t *sess, q4_work_fn_t fn, void *arg) {
    (void)sess;
    if (fn) fn(arg, 0u, 1u);
}
uint32_t         q4_img_session_n_workers(const q4_img_session_t *s) { (void)s; return 1u; }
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
    (void)wid;
    return s ? s->worker_scr : NULL;
}
uint32_t q4_img_session_worker_scr_bytes(const q4_img_session_t *s) {
    return s ? s->worker_scr_bytes : 0u;
}

/* Dummy uDMA link stubs (udma_enabled == 0 in standalone sim) */
int q4_dma_copy_async_1d(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                         const void *src_ddr, uint32_t bytes, int bypass_l2) {
    (void)d; (void)slot; (void)dst_vtcm; (void)src_ddr; (void)bytes; (void)bypass_l2;
    return Q4_ERR_DMA_FAULT;
}
int q4_dma_copy_async_1d_va64(q4_dma_ctx_t *d, uint32_t slot, void *dst_vtcm,
                              uint64_t src_va64, uint32_t bytes, int bypass_l2) {
    (void)d; (void)slot; (void)dst_vtcm; (void)src_va64; (void)bytes; (void)bypass_l2;
    return Q4_ERR_DMA_FAULT;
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
static inline float rng_f32(float lo, float hi) {
    g_rng = g_rng * 1664525u + 1013904223u;
    float u = (float)((g_rng >> 8) & 0xFFFFFFu) / 16777216.0f;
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
    if ((uint64_t)M * (uint64_t)N * (uint64_t)K <= 8000000ULL) {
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
    int ok = (rc_ref == Q4_OK && rc_hmx == Q4_OK && nans == 0 && oob == 0 && cosv >= 0.99999);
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
    int ok = (rc_ref == Q4_OK && rc_hmx == Q4_OK && nans == 0 && oob == 0 && cosv >= 0.9999);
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
              cosv >= 0.9995 && merr <= 3.0e-3f && cyc_sage < cyc_fp16);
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
    uint32_t seed = 0xCAFEBABEu;
    const size_t budget_8m = 8096u * 1024u;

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
            q4_img_gemm_vtcm_layout_t gl;
            uint32_t kt  = (is_bf == 0) ? 2048u : ((is_bf == 1) ? 1024u : 864u);
            uint32_t svd = (is_bf == 0) ? 128u  : 0u;
            size_t raw_b = (is_bf == 0) ? (792u * 1024u) : ((is_bf == 1) ? (960u * 1024u) : (442368u));
            if (q4_img_gemm_plan_vtcm_svd(&gl, base, budget_8m, kt, 2u, (is_bf > 0) ? 1 : 0, raw_b, 1, svd)) {
                tested_gemm++;
                size_t go[20]; size_t glen[20]; int nsec = 0;
                for (uint32_t i = 0u; i < gl.n_m_slots; i++) {
                    crossings += check_hmx_sec(base, gl.off_act[i], gl.act_slot_bytes, 4096u);
                    go[nsec] = gl.off_act[i]; glen[nsec++] = gl.act_slot_bytes;
                }
                for (uint32_t i = 0u; i < 2u; i++) {
                    crossings += check_hmx_sec(base, gl.off_wgt[i], gl.wgt_slot_bytes, 4096u);
                    go[nsec] = gl.off_wgt[i]; glen[nsec++] = gl.wgt_slot_bytes;
                    crossings += check_hmx_sec(base, gl.off_out[i], gl.out_slot_bytes, 2048u);
                    go[nsec] = gl.off_out[i]; glen[nsec++] = gl.out_slot_bytes;
                    crossings += check_hmx_sec(base, gl.off_bias[i], gl.bias_slot_bytes, 2048u);
                    go[nsec] = gl.off_bias[i]; glen[nsec++] = gl.bias_slot_bytes;
                }
                if (gl.has_svd) {
                    for (uint32_t i = 0u; i < gl.n_m_slots; i++) {
                        crossings += check_hmx_sec(base, gl.off_svd_z[i], gl.svd_z_bytes, 4096u);
                        go[nsec] = gl.off_svd_z[i]; glen[nsec++] = gl.svd_z_bytes;
                    }
                    for (uint32_t i = 0u; i < 2u; i++) {
                        crossings += check_hmx_sec(base, gl.off_svd_a[i], gl.svd_a_bytes, 4096u);
                        go[nsec] = gl.off_svd_a[i]; glen[nsec++] = gl.svd_a_bytes;
                        crossings += check_hmx_sec(base, gl.off_svd_out[i], gl.svd_out_bytes, 2048u);
                        go[nsec] = gl.off_svd_out[i]; glen[nsec++] = gl.svd_out_bytes;
                    }
                    crossings += check_hmx_sec(base, gl.off_svd_bias, 2048u, 2048u);
                    go[nsec] = gl.off_svd_bias; glen[nsec++] = 2048u;
                }
                if (gl.use_udma) {
                    go[nsec] = gl.off_vbuf[0]; glen[nsec++] = gl.vbuf_slot_bytes;
                    go[nsec] = gl.off_vbuf[1]; glen[nsec++] = gl.vbuf_slot_bytes;
                }
                overlaps += check_disjoint(go, glen, nsec);
            }
        }
    }

    int ok = (tested_attn == 4096u && tested_gemm == 12288u &&
              crossings == 0 && overlaps == 0 && attn_over512k == 0);
    printf("[TLB#894] bases=4096 attn=%lu gemm=%lu crossings=%d overlaps=%d over512k=%d %s\n",
           (unsigned long)tested_attn, (unsigned long)tested_gemm,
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

int main(void) {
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
    sess.worker_scr_bytes   = Q4_IMG_WORKER_SCR_BYTES;
    sess.worker_scr         = (uint8_t *)memalign(128u, Q4_IMG_WORKER_SCR_BYTES);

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

    printf("=== Harmony dsp_img Gate-2 hexagon-sim Verification (arch=v%d, hf_live=%d) ===\n",
           (int)__HEXAGON_ARCH__, g_sim_hf_live);
    int fails = 0;
    fails += test_mrope(&sess);
    fails += test_adaln_and_gate(&sess);
    fails += test_gemms(&sess);
    fails += test_flash_attn(&sess);
    fails += test_vtcm_tlb_stress();
    fails += test_s3_block(&sess);

    free(sess.worker_scr);
    printf("=== RESULT: %s (fails=%d) ===\n", (fails == 0) ? "ALL_PASS" : "FAILED", fails);
    return (fails == 0) ? 0 : 1;
}
