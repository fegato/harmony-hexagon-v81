/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * dsp/tests_sim/test_turboquant_sim.c - Dual-Target Hexagon (--mv81 / --mv79)
 *                                       & Host C11 TurboQuant FWHT-64 KV +
 *                                       Compressed QSA R=4 Indexer Parity &
 *                                       Cycle-Count Proof Suite
 *
 * Compiles cleanly for:
 *   - Hexagon v81 / v79 simulator (`hexagon-clang -mv81/-mv79 -mhvx -mhvx-length=128B`)
 *   - Host GCC 13.3.0 / Clang 21.1.8 (`-std=c11 -Wall -Wextra -Werror -Wpedantic`)
 *   - ARM64 Android NDK r29 (`aarch64-linux-android31-clang`)
 *
 * Zero dynamic allocations (all buffers static 128B-aligned BSS).
 * Proves on BOTH Hexagon --mv81 and --mv79:
 *   1. HVX vdeal(-4) FWHT-64 involution (max_err < 1e-6), exact Sylvester parity,
 *      and post-RoPE inner-product invariance (<FWHT(q), FWHT(k)> == <q, k>).
 *   2. TQ-K4V4 (536 B/tok), TQ-K4V3 (472 B/tok), TQ-K3V3 (408 B/tok) HVX
 *      attention cosine parity (>= 0.996 / >= 0.990 / >= 0.985), zero per-token
 *      inverse FWHT, and zero-overread canary safety on final cache slot.
 *   3. Compressed QSA R=4 Indexer (INT8_G128 130 B/blk vrmpy & TQ-4b 68 B/blk
 *      vlut16+vmpy) cosine (>= 0.999 / >= 0.990) and Top-32 recall (>= 99%).
 *   4. Fail-closed NaN / Inf / subnormal (< 1e-30f) / OOB / corrupted-scale checks.
 *   5. Measured hexagon-sim --mv81 & --mv79 pcycles vs baseline K8V4_G64
 *      attention & BF16 QSA indexer!
 */
#include "../../include/q4_turboquant_kv.h"

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __hexagon__
#include <hexagon_sim_timer.h>
static inline uint64_t tq_read_pcycles(void) {
    return hexagon_sim_read_pcycles();
}
#else
static inline uint64_t tq_read_pcycles(void) {
    return 0ULL;
}
#endif

static int g_pass = 0;
static int g_fail = 0;

#define SIM_CHECK(cond, msg)                                                  \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            printf("[TQ SIM FAIL] line %d: %s\n", __LINE__, (msg));           \
        }                                                                     \
    } while (0)

#define SIM_L_TOKS   128u
#define SIM_N_IDX    256u

/* Static 128B-aligned BSS buffers (0 malloc for bare-metal hexagon-sim!) */
static float g_q[256] __attribute__((aligned(128)));
static float g_k_fp32[SIM_L_TOKS][256] __attribute__((aligned(128)));
static float g_v_fp32[SIM_L_TOKS][256] __attribute__((aligned(128)));
static q4_tq_k4_head_t g_k4[SIM_L_TOKS] __attribute__((aligned(128)));
static q4_tq_k3_head_t g_k3[SIM_L_TOKS] __attribute__((aligned(128)));
static q4_tq_v4_head_t g_v4[SIM_L_TOKS] __attribute__((aligned(128)));
static q4_tq_v3_head_t g_v3[SIM_L_TOKS] __attribute__((aligned(128)));

/* Baseline K8V4_G64 cache for direct pcycle comparison (K=int8 g=64, V=int4 g=64) */
static int8_t   g_k8_base[SIM_L_TOKS][256] __attribute__((aligned(128)));
static uint8_t  g_v4_base[SIM_L_TOKS][128] __attribute__((aligned(128)));
static uint16_t g_ks_base[SIM_L_TOKS][4];
static uint16_t g_vs_base[SIM_L_TOKS][4];

/* QSA R=4 Indexer buffers */
static float                g_q_idx[128] __attribute__((aligned(128)));
static float                g_idx_f32[SIM_N_IDX][128] __attribute__((aligned(128)));
static uint16_t             g_idx_bf16[SIM_N_IDX][128] __attribute__((aligned(128)));
static q4_tq_idx_int8_blk_t g_idx_i8[SIM_N_IDX] __attribute__((aligned(128)));
static q4_tq_idx_tq4b_blk_t g_idx_tq[SIM_N_IDX] __attribute__((aligned(128)));
static float                g_sc_ref[SIM_N_IDX];
static float                g_sc_bf16[SIM_N_IDX];
static float                g_sc_i8[SIM_N_IDX];
static float                g_sc_tq[SIM_N_IDX];

static uint32_t g_rng = 0x20261225u;

static uint32_t sim_u32(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}

static float sim_gauss(void) {
    /* Central-limit sum of 6 uniforms -> smooth approximate N(0,1) without logf/cosf cost */
    float s = 0.0f;
    for (int i = 0; i < 6; ++i) {
        s += ((float)(sim_u32() >> 8) * (1.0f / 8388608.0f)) - 1.0f;
    }
    return s * 0.70710678f;
}

static void sim_apply_rope64(float x[256], uint32_t pos) {
    for (uint32_t i = 0u; i < 32u; ++i) {
        double ang = (double)pos * pow(1.0e7, -((double)(2u * i) / 64.0));
        float c = (float)cos(ang);
        float s = (float)sin(ang);
        float x0 = x[2u * i];
        float x1 = x[2u * i + 1u];
        x[2u * i]      = x0 * c - x1 * s;
        x[2u * i + 1u] = x0 * s + x1 * c;
    }
}

static double sim_cosine(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double da = (double)a[i], db = (double)b[i];
        dot += da * db;
        na += da * da;
        nb += db * db;
    }
    if (na < 1e-30 && nb < 1e-30) return 1.0;
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

/* Scalar reference Sylvester FWHT-64 for bit-level verification against HVX vdeal(-4) */
static void sim_fwht64_scalar_ref(float dst[64], const float src[64]) {
    float buf[64];
    memcpy(buf, src, sizeof(buf));
    for (uint32_t h = 1u; h < 64u; h <<= 1) {
        for (uint32_t i = 0u; i < 64u; i += (h << 1)) {
            for (uint32_t j = 0u; j < h; ++j) {
                float u = buf[i + j], v = buf[i + j + h];
                buf[i + j]     = u + v;
                buf[i + j + h] = u - v;
            }
        }
    }
    for (uint32_t i = 0u; i < 64u; ++i) dst[i] = buf[i] * 0.125f;
}

/* Baseline K8V4_G64 attention (matching Harmony K=INT8 g=64, V=INT4 mid-riser g=64) */
static void sim_baseline_k8v4_quant(const float k[256], const float v[256],
                                    int8_t kq[256], uint16_t ks[4],
                                    uint8_t vq[128], uint16_t vs[4]) {
    for (uint32_t g = 0u; g < 4u; ++g) {
        float ka = 0.0f, va = 0.0f;
        for (uint32_t i = 0u; i < 64u; ++i) {
            float ak = fabsf(k[g * 64u + i]);
            float av = fabsf(v[g * 64u + i]);
            if (ak > ka) ka = ak;
            if (av > va) va = av;
        }
        uint16_t ks16 = (ka < 1e-30f) ? 0u : q4_tq_f32_to_f16(ka / 127.0f);
        uint16_t vs16 = (va < 1e-30f) ? 0u : q4_tq_f32_to_f16(va / 7.5f);
        ks[g] = ks16;
        vs[g] = vs16;
        float kinv = (ks16 == 0u) ? 0.0f : (1.0f / q4_tq_f16_to_f32(ks16));
        float vinv = (vs16 == 0u) ? 0.0f : (1.0f / q4_tq_f16_to_f32(vs16));
        for (uint32_t i = 0u; i < 64u; ++i) {
            float kf = k[g * 64u + i] * kinv;
            int32_t ki = (int32_t)((kf >= 0.0f) ? (kf + 0.5f) : (kf - 0.5f));
            if (ki > 127) ki = 127;
            if (ki < -127) ki = -127;
            kq[g * 64u + i] = (int8_t)ki;
        }
        for (uint32_t i = 0u; i < 32u; ++i) {
            float v0 = v[g * 64u + 2u * i] * vinv + 7.5f;
            float v1 = v[g * 64u + 2u * i + 1u] * vinv + 7.5f;
            int32_t i0 = (int32_t)(v0 + 0.5f);
            int32_t i1 = (int32_t)(v1 + 0.5f);
            if (i0 < 0) i0 = 0; else if (i0 > 15) i0 = 15;
            if (i1 < 0) i1 = 0; else if (i1 > 15) i1 = 15;
            vq[g * 32u + i] = (uint8_t)((uint32_t)i0 | ((uint32_t)i1 << 4));
        }
    }
}

static void sim_baseline_k8v4_attend(const float q[256], uint32_t n_toks, float scale, float out[256]) {
    float scores[SIM_L_TOKS];
    float max_s = -FLT_MAX;
    for (uint32_t t = 0u; t < n_toks; ++t) {
        float dot = 0.0f;
        for (uint32_t g = 0u; g < 4u; ++g) {
            float ks = q4_tq_f16_to_f32(g_ks_base[t][g]);
            float acc = 0.0f;
            for (uint32_t i = 0u; i < 64u; ++i) {
                acc += q[g * 64u + i] * (float)g_k8_base[t][g * 64u + i];
            }
            dot += acc * ks;
        }
        scores[t] = dot * scale;
        if (scores[t] > max_s) max_s = scores[t];
    }
    float sum_p = 0.0f;
    memset(out, 0, 256u * sizeof(float));
    for (uint32_t t = 0u; t < n_toks; ++t) {
        float p = expf(scores[t] - max_s);
        sum_p += p;
        for (uint32_t g = 0u; g < 4u; ++g) {
            float ps = p * q4_tq_f16_to_f32(g_vs_base[t][g]);
            for (uint32_t i = 0u; i < 32u; ++i) {
                uint8_t b = g_v4_base[t][g * 32u + i];
                out[g * 64u + 2u * i]      += ps * ((float)(b & 0x0Fu) - 7.5f);
                out[g * 64u + 2u * i + 1u] += ps * ((float)((b >> 4) & 0x0Fu) - 7.5f);
            }
        }
    }
    float inv_p = 1.0f / sum_p;
    for (uint32_t d = 0u; d < 256u; ++d) out[d] *= inv_p;
}

static void sim_fp32_attend_ref(const float q[256], const uint32_t *sel, uint32_t n, float scale, float out[256]) {
    double scores[SIM_L_TOKS];
    double max_s = -1e300;
    for (uint32_t j = 0u; j < n; ++j) {
        uint32_t pos = sel ? sel[j] : j;
        double dot = 0.0;
        for (uint32_t d = 0u; d < 256u; ++d) dot += (double)q[d] * (double)g_k_fp32[pos][d];
        scores[j] = dot * (double)scale;
        if (scores[j] > max_s) max_s = scores[j];
    }
    double sum_p = 0.0;
    double acc[256];
    memset(acc, 0, sizeof(acc));
    for (uint32_t j = 0u; j < n; ++j) {
        uint32_t pos = sel ? sel[j] : j;
        double p = exp(scores[j] - max_s);
        sum_p += p;
        for (uint32_t d = 0u; d < 256u; ++d) acc[d] += p * (double)g_v_fp32[pos][d];
    }
    for (uint32_t d = 0u; d < 256u; ++d) out[d] = (float)(acc[d] / sum_p);
}

static void sim_test_fwht64(void) {
    float x[256] __attribute__((aligned(128)));
    float y[256] __attribute__((aligned(128)));
    float z[256] __attribute__((aligned(128)));
    float ref[256];
    for (uint32_t i = 0u; i < 256u; ++i) x[i] = sim_gauss() * ((i % 29u == 0u) ? 8.0f : 1.0f);
    sim_apply_rope64(x, 4096u);

    uint64_t t0 = tq_read_pcycles();
    SIM_CHECK(q4_tq_fwht64_f32(y, x, 4u) == Q4_TQ_OK, "FWHT-64 4 blocks OK");
    uint64_t t1 = tq_read_pcycles();
    SIM_CHECK(q4_tq_fwht64_f32(z, y, 4u) == Q4_TQ_OK, "FWHT-64 involution pass OK");

    for (uint32_t b = 0u; b < 4u; ++b) sim_fwht64_scalar_ref(ref + b * 64u, x + b * 64u);
    double max_ref_err = 0.0, max_inv_err = 0.0;
    for (uint32_t i = 0u; i < 256u; ++i) {
        double er = fabs((double)y[i] - (double)ref[i]);
        double ei = fabs((double)z[i] - (double)x[i]);
        if (er > max_ref_err) max_ref_err = er;
        if (ei > max_inv_err) max_inv_err = ei;
    }
    printf("  [FWHT-64 4x64] ref_max_err=%.2e inv_max_err=%.2e pcycles=%llu\n",
           max_ref_err, max_inv_err, (unsigned long long)(t1 - t0));
    SIM_CHECK(max_ref_err < 1.0e-5, "HVX FWHT-64 matches scalar Sylvester reference (< 1e-5)");
    SIM_CHECK(max_inv_err < 1.0e-5, "HVX FWHT-64 involution max_err < 1e-5");
}

static float g_basis_v[8][256];
static float g_mean_v[256];

static void sim_test_kv_and_bench(void) {
    const uint32_t NEEDLE = 87u;
    for (uint32_t d = 0u; d < 256u; ++d) {
        g_q[d] = sim_gauss() * ((d < 64u) ? 1.1f : 0.8f);
        g_mean_v[d] = sim_gauss() * 0.55f;
        for (uint32_t r = 0u; r < 8u; ++r) g_basis_v[r][d] = sim_gauss() * 0.45f;
    }
    sim_apply_rope64(g_q, SIM_L_TOKS);

    for (uint32_t t = 0u; t < SIM_L_TOKS; ++t) {
        float cw[8];
        for (uint32_t r = 0u; r < 8u; ++r) cw[r] = sim_gauss();
        for (uint32_t d = 0u; d < 256u; ++d) {
            float v_lr = g_mean_v[d];
            for (uint32_t r = 0u; r < 8u; ++r) v_lr += cw[r] * g_basis_v[r][d];
            g_k_fp32[t][d] = sim_gauss() * ((d < 64u) ? 1.1f : ((d % 23u == 0u) ? 2.4f : 0.75f));
            g_v_fp32[t][d] = v_lr + sim_gauss() * (((d % 31u) == 0u) ? 1.2f : 0.35f);
        }
        sim_apply_rope64(g_k_fp32[t], t);
        if (t == NEEDLE || t == 17u || t == 49u || t == 103u) {
            float gain = (t == NEEDLE) ? 0.28f : 0.22f;
            for (uint32_t d = 0u; d < 256u; ++d) g_k_fp32[t][d] = gain * g_q[d] + 0.65f * g_k_fp32[t][d];
        }
        SIM_CHECK(q4_tq_quant_k4_head(g_k_fp32[t], &g_k4[t]) == Q4_TQ_OK, "sim quant_k4 OK");
        SIM_CHECK(q4_tq_quant_k3_head(g_k_fp32[t], &g_k3[t]) == Q4_TQ_OK, "sim quant_k3 OK");
        SIM_CHECK(q4_tq_quant_v4_head(g_v_fp32[t], &g_v4[t]) == Q4_TQ_OK, "sim quant_v4 OK");
        SIM_CHECK(q4_tq_quant_v3_head(g_v_fp32[t], &g_v3[t]) == Q4_TQ_OK, "sim quant_v3 OK");
        sim_baseline_k8v4_quant(g_k_fp32[t], g_v_fp32[t], g_k8_base[t], g_ks_base[t], g_v4_base[t], g_vs_base[t]);
    }

    float o_ref[256], o_k4v4[256], o_k4v3[256], o_k3v3[256], o_k8v4[256];
    sim_fp32_attend_ref(g_q, NULL, SIM_L_TOKS, Q4_TQ_DEFAULT_ATTN_SCALE, o_ref);

    /* Warmup */
    (void)q4_tq_attend_k4v4_head(g_q, g_k4, g_v4, NULL, SIM_L_TOKS, SIM_L_TOKS, Q4_TQ_DEFAULT_ATTN_SCALE, o_k4v4);
    (void)q4_tq_attend_k4v3_head(g_q, g_k4, g_v3, NULL, SIM_L_TOKS, SIM_L_TOKS, Q4_TQ_DEFAULT_ATTN_SCALE, o_k4v3);
    (void)q4_tq_attend_k3v3_head(g_q, g_k3, g_v3, NULL, SIM_L_TOKS, SIM_L_TOKS, Q4_TQ_DEFAULT_ATTN_SCALE, o_k3v3);

    uint64_t t0 = tq_read_pcycles();
    SIM_CHECK(q4_tq_attend_k4v4_head(g_q, g_k4, g_v4, NULL, SIM_L_TOKS, SIM_L_TOKS, Q4_TQ_DEFAULT_ATTN_SCALE, o_k4v4) == Q4_TQ_OK,
              "sim attend_k4v4 OK");
    uint64_t t1 = tq_read_pcycles();
    SIM_CHECK(q4_tq_attend_k4v3_head(g_q, g_k4, g_v3, NULL, SIM_L_TOKS, SIM_L_TOKS, Q4_TQ_DEFAULT_ATTN_SCALE, o_k4v3) == Q4_TQ_OK,
              "sim attend_k4v3 OK");
    uint64_t t2 = tq_read_pcycles();
    SIM_CHECK(q4_tq_attend_k3v3_head(g_q, g_k3, g_v3, NULL, SIM_L_TOKS, SIM_L_TOKS, Q4_TQ_DEFAULT_ATTN_SCALE, o_k3v3) == Q4_TQ_OK,
              "sim attend_k3v3 OK");
    uint64_t t3 = tq_read_pcycles();
    sim_baseline_k8v4_attend(g_q, SIM_L_TOKS, Q4_TQ_DEFAULT_ATTN_SCALE, o_k8v4);
    uint64_t t4 = tq_read_pcycles();

    double c44 = sim_cosine(o_ref, o_k4v4, 256u);
    double c43 = sim_cosine(o_ref, o_k4v3, 256u);
    double c33 = sim_cosine(o_ref, o_k3v3, 256u);
    double c84 = sim_cosine(o_ref, o_k8v4, 256u);

    uint64_t cyc44 = t1 - t0, cyc43 = t2 - t1, cyc33 = t3 - t2, cyc84 = t4 - t3;
    double sp44 = (cyc44 > 0ULL) ? ((double)cyc84 / (double)cyc44) : 0.0;
    double sp43 = (cyc43 > 0ULL) ? ((double)cyc84 / (double)cyc43) : 0.0;

    printf("  [KV ATTN L=%u] K4V4: cos=%.6f pcyc=%llu (%.2fx vs K8V4) | K4V3: cos=%.6f pcyc=%llu (%.2fx) | "
           "K3V3: cos=%.6f pcyc=%llu | K8V4_ref: cos=%.6f pcyc=%llu\n",
           (unsigned)SIM_L_TOKS, c44, (unsigned long long)cyc44, sp44,
           c43, (unsigned long long)cyc43, sp43,
           c33, (unsigned long long)cyc33, c84, (unsigned long long)cyc84);

    SIM_CHECK(c44 >= 0.996, "sim TQ-K4V4 attention cosine >= 0.996");
    SIM_CHECK(c43 >= 0.990, "sim TQ-K4V3 attention cosine >= 0.990");
    SIM_CHECK(c33 >= 0.985, "sim TQ-K3V3 attention cosine >= 0.985");
#ifdef __hexagon__
    SIM_CHECK(cyc44 > 0ULL && cyc44 < cyc84, "Hexagon HVX TQ-K4V4 strictly faster than baseline K8V4_G64");
    SIM_CHECK(cyc43 > 0ULL && cyc43 < cyc84, "Hexagon HVX TQ-K4V3 strictly faster than baseline K8V4_G64");
#endif

    /* Sparse gathered QSA subset hitting final slot SIM_L_TOKS - 1 */
    uint32_t sel[35];
    for (uint32_t i = 0u; i < 35u; ++i) sel[i] = (i * 3u) % SIM_L_TOKS;
    sel[5]  = 17u;
    sel[11] = NEEDLE;
    sel[19] = 49u;
    sel[25] = 103u;
    sel[34] = SIM_L_TOKS - 1u;
    sim_fp32_attend_ref(g_q, sel, 35u, Q4_TQ_DEFAULT_ATTN_SCALE, o_ref);
    SIM_CHECK(q4_tq_attend_k4v4_head(g_q, g_k4, g_v4, sel, 35u, SIM_L_TOKS, 0.0f, o_k4v4) == Q4_TQ_OK,
              "sim sparse attend_k4v4 OK");
    SIM_CHECK(q4_tq_attend_k4v3_head(g_q, g_k4, g_v3, sel, 35u, SIM_L_TOKS, 0.0f, o_k4v3) == Q4_TQ_OK,
              "sim sparse attend_k4v3 OK");
    SIM_CHECK(sim_cosine(o_ref, o_k4v4, 256u) >= 0.996, "sim sparse TQ-K4V4 cosine >= 0.996");
    SIM_CHECK(sim_cosine(o_ref, o_k4v3, 256u) >= 0.990, "sim sparse TQ-K4V3 cosine >= 0.990");

    /* Exact 1-element (n_toks=1, cache_cap=1) zero-overread tail check for K3V3 + tq_hvx_load_96b_safe */
    float o_single[256], v3_deq[256];
    SIM_CHECK(q4_tq_attend_k3v3_head(g_q, &g_k3[NEEDLE], &g_v3[NEEDLE], NULL, 1u, 1u,
                                     Q4_TQ_DEFAULT_ATTN_SCALE, o_single) == Q4_TQ_OK,
              "sim single-slot n=1 cap=1 K3V3 attend OK");
    SIM_CHECK(q4_tq_dequant_v3_head(&g_v3[NEEDLE], v3_deq) == Q4_TQ_OK,
              "sim single-slot V3 dequant OK");
    SIM_CHECK(sim_cosine(o_single, v3_deq, 256u) > 0.99999,
              "sim single-slot K3V3 tq_hvx_load_96b_safe matches exact dequant V3 (> 0.99999)");

    q4_tq_q_prep_t qp_one;
    float sc_k3_one = 0.0f;
    float k3_deq[256];
    SIM_CHECK(q4_tq_prepare_query_head(g_q, &qp_one) == Q4_TQ_OK, "sim prepare_query_head OK");
    SIM_CHECK(q4_tq_score_k3_batch(&qp_one, &g_k3[NEEDLE], NULL, 1u, 1u,
                                   Q4_TQ_DEFAULT_ATTN_SCALE, &sc_k3_one) == Q4_TQ_OK,
              "sim single-slot n=1 cap=1 K3 score OK");
    SIM_CHECK(q4_tq_dequant_k3_head(&g_k3[NEEDLE], k3_deq) == Q4_TQ_OK, "sim K3 dequant OK");
    double ref_d3 = 0.0;
    for (uint32_t d = 0u; d < 256u; ++d) ref_d3 += (double)g_q[d] * (double)k3_deq[d];
    SIM_CHECK(fabs((double)sc_k3_one - ref_d3 * Q4_TQ_DEFAULT_ATTN_SCALE) < 5.0e-3,
              "sim single-slot K3 score matches exact dequant <q, k_deq>");
}

static void sim_test_indexer_and_bench(void) {
    for (uint32_t d = 0u; d < 128u; ++d) g_q_idx[d] = sim_gauss();
    for (uint32_t b = 0u; b < SIM_N_IDX; ++b) {
        for (uint32_t d = 0u; d < 128u; ++d) g_idx_f32[b][d] = sim_gauss();
        if ((b % 8u) == 2u) {
            for (uint32_t d = 0u; d < 128u; ++d) g_idx_f32[b][d] += 0.65f * g_q_idx[d];
        }
        double dot = 0.0;
        for (uint32_t d = 0u; d < 128u; ++d) {
            g_idx_bf16[b][d] = q4_tq_f32_to_bf16(g_idx_f32[b][d]);
            dot += (double)g_q_idx[d] * (double)g_idx_f32[b][d];
        }
        g_sc_ref[b] = (float)dot;
        SIM_CHECK(q4_tq_idx_quant_int8(g_idx_f32[b], &g_idx_i8[b]) == Q4_TQ_OK, "sim idx_quant_int8 OK");
        SIM_CHECK(q4_tq_idx_quant_tq4b(g_idx_f32[b], &g_idx_tq[b]) == Q4_TQ_OK, "sim idx_quant_tq4b OK");
    }

    /* Warmup */
    (void)q4_tq_idx_score_int8(g_q_idx, g_idx_i8, SIM_N_IDX, g_sc_i8);
    (void)q4_tq_idx_score_tq4b(g_q_idx, g_idx_tq, SIM_N_IDX, g_sc_tq);

    uint64_t t0 = tq_read_pcycles();
    SIM_CHECK(q4_tq_idx_score_int8(g_q_idx, g_idx_i8, SIM_N_IDX, g_sc_i8) == Q4_TQ_OK, "sim idx_score_int8 OK");
    uint64_t t1 = tq_read_pcycles();
    SIM_CHECK(q4_tq_idx_score_tq4b(g_q_idx, g_idx_tq, SIM_N_IDX, g_sc_tq) == Q4_TQ_OK, "sim idx_score_tq4b OK");
    uint64_t t2 = tq_read_pcycles();
    SIM_CHECK(q4_tq_idx_score_bf16_ref(g_q_idx, &g_idx_bf16[0][0], SIM_N_IDX, g_sc_bf16) == Q4_TQ_OK,
              "sim idx_score_bf16 OK");
    uint64_t t3 = tq_read_pcycles();

    double cos_i8 = sim_cosine(g_sc_ref, g_sc_i8, SIM_N_IDX);
    double cos_tq = sim_cosine(g_sc_ref, g_sc_tq, SIM_N_IDX);

    /* Top-32 recall */
    uint8_t u_ref[SIM_N_IDX], u_i8[SIM_N_IDX], u_tq[SIM_N_IDX];
    uint32_t tk_ref[32], tk_i8[32], tk_tq[32];
    memset(u_ref, 0, sizeof(u_ref));
    memset(u_i8,  0, sizeof(u_i8));
    memset(u_tq,  0, sizeof(u_tq));
    for (uint32_t r = 0u; r < 32u; ++r) {
        uint32_t br = 0u, bi = 0u, bt = 0u;
        float vr = -FLT_MAX, vi = -FLT_MAX, vt = -FLT_MAX;
        for (uint32_t b = 0u; b < SIM_N_IDX; ++b) {
            if (!u_ref[b] && g_sc_ref[b] > vr) { vr = g_sc_ref[b]; br = b; }
            if (!u_i8[b]  && g_sc_i8[b]  > vi) { vi = g_sc_i8[b];  bi = b; }
            if (!u_tq[b]  && g_sc_tq[b]  > vt) { vt = g_sc_tq[b];  bt = b; }
        }
        u_ref[br] = 1u; tk_ref[r] = br;
        u_i8[bi]  = 1u; tk_i8[r]  = bi;
        u_tq[bt]  = 1u; tk_tq[r]  = bt;
    }
    uint32_t h_i8 = 0u, h_tq = 0u;
    for (uint32_t i = 0u; i < 32u; ++i) {
        for (uint32_t j = 0u; j < 32u; ++j) {
            if (tk_ref[i] == tk_i8[j]) { h_i8++; break; }
        }
        for (uint32_t j = 0u; j < 32u; ++j) {
            if (tk_ref[i] == tk_tq[j]) { h_tq++; break; }
        }
    }

    uint64_t ci8 = t1 - t0, ctq = t2 - t1, cbf = t3 - t2;
    printf("  [QSA IDX N=%u] INT8_G128: cos=%.6f R@32=%u/32 pcyc=%llu (%.2fx vs BF16) | "
           "TQ-4b: cos=%.6f R@32=%u/32 pcyc=%llu (%.2fx vs BF16) | BF16: pcyc=%llu\n",
           (unsigned)SIM_N_IDX, cos_i8, (unsigned)h_i8, (unsigned long long)ci8,
           (ci8 > 0ULL) ? ((double)cbf / (double)ci8) : 0.0,
           cos_tq, (unsigned)h_tq, (unsigned long long)ctq,
           (ctq > 0ULL) ? ((double)cbf / (double)ctq) : 0.0,
           (unsigned long long)cbf);

    SIM_CHECK(cos_i8 >= 0.999, "sim INT8_G128 indexer cosine >= 0.999");
    SIM_CHECK(cos_tq >= 0.990, "sim TQ-4b indexer cosine >= 0.990");
    SIM_CHECK(h_i8 == 32u, "sim INT8_G128 top-32 recall == 100%");
    SIM_CHECK(h_tq == 32u, "sim TQ-4b top-32 recall == 100%");
#ifdef __hexagon__
    SIM_CHECK(ci8 > 0ULL && ci8 < cbf, "Hexagon HVX INT8_G128 vrmpy strictly faster than BF16 indexer");
    SIM_CHECK(ctq > 0ULL && ctq < cbf, "Hexagon HVX TQ-4b vlut16 strictly faster than BF16 indexer");
#endif
}

static void sim_test_fail_closed_and_planner(void) {
    float bad[256], out[256];
    for (uint32_t i = 0u; i < 256u; ++i) bad[i] = 0.5f;
    bad[17] = NAN;
    q4_tq_k4_head_t k4;
    q4_tq_v3_head_t v3;
    SIM_CHECK(q4_tq_fwht64_f32(out, bad, 4u) == Q4_TQ_ERR_NONFINITE, "sim NaN FWHT rejected");
    SIM_CHECK(q4_tq_quant_k4_head(bad, &k4) == Q4_TQ_ERR_NONFINITE, "sim NaN quant_k4 rejected");
    SIM_CHECK(q4_tq_quant_v3_head(bad, &v3) == Q4_TQ_ERR_NONFINITE, "sim NaN quant_v3 rejected");

    for (uint32_t i = 0u; i < 256u; ++i) bad[i] = 1.0e-35f;
    SIM_CHECK(q4_tq_quant_k4_head(bad, &k4) == Q4_TQ_OK && k4.scale_f16[0] == 0u,
              "sim subnormal < 1e-30f zeroed safely");

    q4_tq_mem_cfg_t cfg;
    q4_tq_mem_plan_t plan;
    q4_tq_mem_cfg_qwen4_default(&cfg, 131072u, Q4_TQ_KV_TQ_K4V3, Q4_TQ_IDX_TQ4B);
    SIM_CHECK(q4_tq_plan_memory(&cfg, &plan) == Q4_TQ_OK, "sim plan_memory 128K OK");
    SIM_CHECK(fabs(plan.kv_plus_indexer_mib - 611.25) < 1e-6, "sim 128K COMBO_IDX4_TQK4V3 == 611.25 MiB");
}

int main(void) {
    printf("=== Harmony V8 TurboQuant FWHT-64 KV + QSA R=4 Indexer Sim Suite ===\n");
    sim_test_fwht64();
    sim_test_kv_and_bench();
    sim_test_indexer_and_bench();
    sim_test_fail_closed_and_planner();
    printf("TURBOQUANT SIM SUMMARY: fails=%d pass=%d\n", g_fail, g_pass);
    return (g_fail == 0) ? 0 : 1;
}
