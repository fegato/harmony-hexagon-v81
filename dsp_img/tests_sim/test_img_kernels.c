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
    const int is_q8_w8a8 = (qtype == Q4_QT_HVX_Q8_G64 && layout == Q4_LAYOUT_HVX_TILE32 &&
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
    fails += test_v152_kernels(&sess);
    fails += test_turbo_wave_kernels(&sess);

    free(sess.worker_scr);
    printf("=== RESULT: %s (fails=%d) ===\n", (fails == 0) ? "ALL_PASS" : "FAILED", fails);
    return (fails == 0) ? 0 : 1;
}
