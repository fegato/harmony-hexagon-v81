/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_turboquant_kv.c - Comprehensive Host C11 Verification Suite for
 *                              Harmony V8 RoPE-Isolated FWHT-64 Deterministic
 *                              Lloyd-Max TurboQuant KV + QSA R=4 Indexer
 *
 * Verifies:
 *   1. Exact ABI struct sizes, centroid table symmetry & Gaussian SQNR
 *      (4-bit ~20.22 dB, 3-bit ~14.62 dB), and non-FTZ FP16/BF16 edge cases.
 *   2. Deterministic FWHT-64 involution (max_err < 1e-6), Parseval norm
 *      preservation, post-RoPE inner-product invariance (<FWHT(q),FWHT(k)> == <q,k>),
 *      and strict RoPE[0..63] / NoPE[64..255] block isolation.
 *   3. TQ-K4V4 (536 B/tok), TQ-K4V3 (472 B/tok), TQ-K3V3 (408 B/tok) zero-
 *      inverse-FWHT Q.K and P.V equivalence, tiled online-softmax boundary
 *      exactness, and full attention output cosine (>= 0.996 / >= 0.990 / >= 0.985)
 *      across dense & sparse QSA needle workloads.
 *   4. Compressed QSA R=4 Indexer (INT8_G128 130 B/blk, TQ-4b 68 B/blk)
 *      cosine parity (>= 0.999 / >= 0.990) and Top-K block recall (>= 99%).
 *   5. Exact overflow-safe Memory Footprint Planner (q4_tq_plan_memory) at
 *      16K / 64K / 128K for COMBO_IDX4_TQK4V3 (~305 / ~611 MiB) and
 *      COMBO_IDX8_TQK4V4 (~356 / ~711 MiB) + Allotrope 32+128 FP16 sidecar.
 *   6. 5,000-iteration NaN/Inf/subnormal/overflow/corrupted-scale/OOB fuzzing
 *      + multi-threaded pthread concurrency test (0 races under TSan).
 */
#include "q4_turboquant_kv.h"

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define TQ_CHECK(cond, msg)                                                   \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                     \
    } while (0)

/* Deterministic xorshift64* PRNG + Box-Muller Gaussian generator */
typedef struct rng_s {
    uint64_t s;
} rng_t;

static uint64_t rng_u64(rng_t *r) {
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return x * 2685821657736338717ULL;
}

static float rng_u01(rng_t *r) {
    return (float)((rng_u64(r) >> 40) + 1ULL) * (1.0f / 16777217.0f);
}

static float rng_gauss(rng_t *r) {
    float u1 = rng_u01(r);
    float u2 = rng_u01(r);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530717958647692f * u2);
}

/* Apply real partial IMRoPE (dims [0..63], theta = 1e7) leaving NoPE [64..255] untouched */
static void apply_partial_rope_256(float x[256], uint32_t pos) {
    for (uint32_t i = 0u; i < 32u; ++i) {
        double freq = pow(1.0e7, -((double)(2u * i) / 64.0));
        double ang  = (double)pos * freq;
        float c = (float)cos(ang);
        float s = (float)sin(ang);
        float x0 = x[2u * i];
        float x1 = x[2u * i + 1u];
        x[2u * i]      = x0 * c - x1 * s;
        x[2u * i + 1u] = x0 * s + x1 * c;
    }
}

static double vec_cosine(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double da = (double)a[i];
        double db = (double)b[i];
        dot += da * db;
        na  += da * da;
        nb  += db * db;
    }
    if (na < 1e-30 && nb < 1e-30) return 1.0;
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static double vec_sqnr_db(const float *ref, const float *est, uint32_t n) {
    double sig = 0.0, err = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        double r = (double)ref[i];
        double e = r - (double)est[i];
        sig += r * r;
        err += e * e;
    }
    if (err <= 1e-30) return 120.0;
    return 10.0 * log10(sig / err);
}

static void ref_fp32_attention(const float *q_256,
                               const float *k_all,
                               const float *v_all,
                               const uint32_t *sel_pos,
                               uint32_t n_toks,
                               float attn_scale,
                               float *out_256) {
    double *scores = (double *)malloc((size_t)n_toks * sizeof(double));
    if (!scores) return;
    double max_s = -1e300;
    for (uint32_t j = 0u; j < n_toks; ++j) {
        const uint32_t pos = sel_pos ? sel_pos[j] : j;
        const float *kj = k_all + (size_t)pos * 256u;
        double dot = 0.0;
        for (uint32_t d = 0u; d < 256u; ++d) {
            dot += (double)q_256[d] * (double)kj[d];
        }
        scores[j] = dot * (double)attn_scale;
        if (scores[j] > max_s) max_s = scores[j];
    }
    double sum_p = 0.0;
    double acc[256];
    memset(acc, 0, sizeof(acc));
    for (uint32_t j = 0u; j < n_toks; ++j) {
        const uint32_t pos = sel_pos ? sel_pos[j] : j;
        const float *vj = v_all + (size_t)pos * 256u;
        double p = exp(scores[j] - max_s);
        sum_p += p;
        for (uint32_t d = 0u; d < 256u; ++d) {
            acc[d] += p * (double)vj[d];
        }
    }
    for (uint32_t d = 0u; d < 256u; ++d) {
        out_256[d] = (float)(acc[d] / sum_p);
    }
    free(scores);
}

/* =========================================================================
 * Test 1: ABI Layout, Lloyd-Max Centroids & IEEE-754 FP16/BF16 Edge Cases
 * ========================================================================= */
static void test_abi_centroids_and_fp16(void) {
    TQ_CHECK(sizeof(q4_tq_k4_head_t) == 136u, "sizeof(q4_tq_k4_head_t) == 136");
    TQ_CHECK(sizeof(q4_tq_k3_head_t) == 104u, "sizeof(q4_tq_k3_head_t) == 104");
    TQ_CHECK(sizeof(q4_tq_v4_head_t) == 132u, "sizeof(q4_tq_v4_head_t) == 132");
    TQ_CHECK(sizeof(q4_tq_v3_head_t) == 100u, "sizeof(q4_tq_v3_head_t) == 100");
    TQ_CHECK(sizeof(q4_tq_idx_int8_blk_t) == 130u, "sizeof(q4_tq_idx_int8_blk_t) == 130");
    TQ_CHECK(sizeof(q4_tq_idx_tq4b_blk_t) == 68u, "sizeof(q4_tq_idx_tq4b_blk_t) == 68");
    TQ_CHECK(2u * sizeof(q4_tq_k4_head_t) + 2u * sizeof(q4_tq_v4_head_t) == 536u, "TQ-K4V4 == 536 B/tok");
    TQ_CHECK(2u * sizeof(q4_tq_k4_head_t) + 2u * sizeof(q4_tq_v3_head_t) == 472u, "TQ-K4V3 == 472 B/tok");
    TQ_CHECK(2u * sizeof(q4_tq_k3_head_t) + 2u * sizeof(q4_tq_v3_head_t) == 408u, "TQ-K3V3 == 408 B/tok");

    const float *c4 = q4_tq_lloyd4_centroids();
    const float *c3 = q4_tq_lloyd3_centroids();
    bool c4_ok = true, c3_ok = true;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (fabsf(c4[i] + c4[15u - i]) > 1e-7f) c4_ok = false;
        if (i + 1u < 16u && !(c4[i] < c4[i + 1u])) c4_ok = false;
    }
    for (uint32_t i = 8u; i < 15u; ++i) {
        if (!(c4[i] < c4[i + 1u])) c4_ok = false;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (fabsf(c3[i] + c3[7u - i]) > 1e-7f) c3_ok = false;
    }
    for (uint32_t i = 0u; i < 7u; ++i) {
        if (!(c3[i] < c3[i + 1u])) c3_ok = false;
    }
    TQ_CHECK(c4_ok, "4-bit Lloyd-Max centroids strictly monotonic & odd-symmetric");
    TQ_CHECK(c3_ok, "3-bit Lloyd-Max centroids strictly monotonic & odd-symmetric");

    /* Empirical N(0,1) SQNR across 256 blocks = 16,384 Gaussian samples */
    rng_t rng = { 0xCAFEBABE12345678ULL };
    const uint32_t NBLK = 256u;
    float *src = (float *)malloc((size_t)NBLK * 64u * sizeof(float));
    float *dq4 = (float *)malloc((size_t)NBLK * 64u * sizeof(float));
    float *dq3 = (float *)malloc((size_t)NBLK * 64u * sizeof(float));
    TQ_CHECK(src && dq4 && dq3, "malloc Gaussian SQNR buffers");
    if (src && dq4 && dq3) {
        for (uint32_t b = 0u; b < NBLK; ++b) {
            uint8_t q32[32], q24[24];
            uint16_t s4 = 0u, s3 = 0u;
            for (uint32_t i = 0u; i < 64u; ++i) src[b * 64u + i] = rng_gauss(&rng);
            TQ_CHECK(q4_tq_quant_block64_4b(src + b * 64u, q32, &s4) == Q4_TQ_OK, "quant_block64_4b OK");
            TQ_CHECK(q4_tq_dequant_block64_4b(q32, s4, dq4 + b * 64u) == Q4_TQ_OK, "dequant_block64_4b OK");
            TQ_CHECK(q4_tq_quant_block64_3b(src + b * 64u, q24, &s3) == Q4_TQ_OK, "quant_block64_3b OK");
            TQ_CHECK(q4_tq_dequant_block64_3b(q24, s3, dq3 + b * 64u) == Q4_TQ_OK, "dequant_block64_3b OK");
        }
        double sqnr4 = vec_sqnr_db(src, dq4, NBLK * 64u);
        double sqnr3 = vec_sqnr_db(src, dq3, NBLK * 64u);
        printf("  [SQNR N(0,1)] 4-bit Lloyd-Max=%.2f dB (theory 20.22), 3-bit=%.2f dB (theory 14.62)\n",
               sqnr4, sqnr3);
        TQ_CHECK(sqnr4 >= 19.7 && sqnr4 <= 21.0, "4-bit Gaussian Lloyd-Max SQNR near 20.22 dB");
        TQ_CHECK(sqnr3 >= 14.2 && sqnr3 <= 15.5, "3-bit Gaussian Lloyd-Max SQNR near 14.62 dB");
    }
    free(src);
    free(dq4);
    free(dq3);

    /* Non-FTZ FP16 subnormal + clamp-to-finite-max verification */
    TQ_CHECK(q4_tq_f16_to_f32(0x0001u) > 0.0f && fabsf(q4_tq_f16_to_f32(0x0001u) - 5.96046448e-8f) < 1e-12f,
             "FP16 smallest positive subnormal exact (non-FTZ)");
    TQ_CHECK(q4_tq_f32_to_f16(1.0e20f) == 0x7BFFu, "FP16 clamps huge finite value to 0x7BFF (65504)");
    TQ_CHECK(q4_tq_f32_to_f16(-1.0e20f) == 0xFBFFu, "FP16 clamps huge negative finite value to 0xFBFF");
    TQ_CHECK(q4_tq_f32_to_f16(0.0f) == 0x0000u, "FP16 +0.0 exact");
}

/* =========================================================================
 * Test 2: Deterministic RoPE-Isolated FWHT-64 Involution & Invariance
 * ========================================================================= */
static void test_fwht64_invariants(void) {
    rng_t rng = { 0x20261225A5A55A5AULL };
    float q[256], k[256], fq[256], fk[256], inv_q[256], inpl[256];

    /* 2a. Unit-scale post-RoPE involution (exact abs max_err < 1e-6) */
    for (uint32_t i = 0u; i < 256u; ++i) {
        q[i] = rng_gauss(&rng);
        k[i] = rng_gauss(&rng);
    }
    apply_partial_rope_256(q, 12345u);
    apply_partial_rope_256(k, 67890u);

    TQ_CHECK(q4_tq_fwht64_f32(fq, q, 4u) == Q4_TQ_OK, "FWHT-64 out-of-place Q OK");
    TQ_CHECK(q4_tq_fwht64_f32(fk, k, 4u) == Q4_TQ_OK, "FWHT-64 out-of-place K OK");
    TQ_CHECK(q4_tq_fwht64_f32(inv_q, fq, 4u) == Q4_TQ_OK, "FWHT-64 second application OK");

    /* In-place matches out-of-place bit-for-bit */
    memcpy(inpl, q, sizeof(q));
    TQ_CHECK(q4_tq_fwht64_f32(inpl, inpl, 4u) == Q4_TQ_OK, "FWHT-64 in-place OK");
    double max_inpl_diff = 0.0;
    double max_inv_err = 0.0;
    double dot_orig = 0.0, dot_had = 0.0, norm_orig = 0.0, norm_had = 0.0;
    for (uint32_t i = 0u; i < 256u; ++i) {
        double d_ip = fabs((double)inpl[i] - (double)fq[i]);
        double d_iv = fabs((double)inv_q[i] - (double)q[i]);
        if (d_ip > max_inpl_diff) max_inpl_diff = d_ip;
        if (d_iv > max_inv_err) max_inv_err = d_iv;
        dot_orig  += (double)q[i] * (double)k[i];
        dot_had   += (double)fq[i] * (double)fk[i];
        norm_orig += (double)q[i] * (double)q[i];
        norm_had  += (double)fq[i] * (double)fq[i];
    }
    double dot_rel = fabs(dot_orig - dot_had) / (fabs(dot_orig) + 1.0);
    double norm_rel = fabs(norm_orig - norm_had) / (norm_orig + 1.0);
    printf("  [FWHT-64] inv_max_err=%.2e inpl_diff=%.2e dot_rel=%.2e norm_rel=%.2e\n",
           max_inv_err, max_inpl_diff, dot_rel, norm_rel);
    TQ_CHECK(max_inpl_diff == 0.0, "FWHT-64 in-place == out-of-place bit-exact");
    TQ_CHECK(max_inv_err < 1.0e-6, "FWHT-64 involution max_err < 1e-6");
    TQ_CHECK(dot_rel < 1.0e-5, "FWHT-64 post-RoPE inner-product invariance < 1e-5");
    TQ_CHECK(norm_rel < 1.0e-6, "FWHT-64 Parseval L2-norm preservation < 1e-6");

    /* 2b. Heavy 18.5x outlier-channel orthogonality (rel_err < 1e-6) */
    double max_q_abs = 0.0, max_out_err = 0.0;
    for (uint32_t i = 0u; i < 256u; ++i) {
        q[i] *= ((i % 37u) == 0u) ? 18.5f : 1.0f;
        if (fabs((double)q[i]) > max_q_abs) max_q_abs = fabs((double)q[i]);
    }
    TQ_CHECK(q4_tq_fwht64_f32(fq, q, 4u) == Q4_TQ_OK, "FWHT-64 outlier pass 1 OK");
    TQ_CHECK(q4_tq_fwht64_f32(inv_q, fq, 4u) == Q4_TQ_OK, "FWHT-64 outlier pass 2 OK");
    for (uint32_t i = 0u; i < 256u; ++i) {
        double e = fabs((double)inv_q[i] - (double)q[i]);
        if (e > max_out_err) max_out_err = e;
    }
    TQ_CHECK((max_out_err / (max_q_abs + 1.0)) < 1.0e-6, "FWHT-64 18.5x outlier relative involution < 1e-6");

    /* Strict RoPE[0..63] / NoPE[64..255] block isolation proof */
    float k_pert[256], fk_pert[256];
    memcpy(k_pert, k, sizeof(k));
    for (uint32_t i = 64u; i < 256u; ++i) k_pert[i] += 100.0f;
    TQ_CHECK(q4_tq_fwht64_f32(fk_pert, k_pert, 4u) == Q4_TQ_OK, "FWHT-64 perturbed NoPE OK");
    TQ_CHECK(memcmp(fk, fk_pert, 64u * sizeof(float)) == 0,
             "RoPE block [0..63] 100% isolated from NoPE [64..255] perturbation");

    memcpy(k_pert, k, sizeof(k));
    for (uint32_t i = 0u; i < 64u; ++i) k_pert[i] -= 77.0f;
    TQ_CHECK(q4_tq_fwht64_f32(fk_pert, k_pert, 4u) == Q4_TQ_OK, "FWHT-64 perturbed RoPE OK");
    TQ_CHECK(memcmp(fk + 64u, fk_pert + 64u, 192u * sizeof(float)) == 0,
             "NoPE blocks [64..255] 100% isolated from RoPE [0..63] perturbation");
}

/* =========================================================================
 * Test 3: TQ-K4V4, TQ-K4V3, TQ-K3V3 Zero-Inverse-FWHT & Attention Fidelity
 * ========================================================================= */
static void test_turboquant_attention_fidelity(void) {
    rng_t rng = { 0x9988776655443322ULL };
    const uint32_t L = 256u;
    const uint32_t NEEDLE_POS = 173u;
    float *k_fp32 = (float *)malloc((size_t)L * 256u * sizeof(float));
    float *v_fp32 = (float *)malloc((size_t)L * 256u * sizeof(float));
    q4_tq_k4_head_t *k4 = (q4_tq_k4_head_t *)malloc((size_t)L * sizeof(q4_tq_k4_head_t));
    q4_tq_k3_head_t *k3 = (q4_tq_k3_head_t *)malloc((size_t)L * sizeof(q4_tq_k3_head_t));
    q4_tq_v4_head_t *v4 = (q4_tq_v4_head_t *)malloc((size_t)L * sizeof(q4_tq_v4_head_t));
    q4_tq_v3_head_t *v3 = (q4_tq_v3_head_t *)malloc((size_t)L * sizeof(q4_tq_v3_head_t));
    TQ_CHECK(k_fp32 && v_fp32 && k4 && k3 && v4 && v3, "malloc KV attention test buffers");
    if (!k_fp32 || !v_fp32 || !k4 || !k3 || !v4 || !v3) goto cleanup;

    float q_vec[256];
    float basis_v[8][256];
    float mean_v[256];
    for (uint32_t d = 0u; d < 256u; ++d) {
        /* Realistic Qwen4 Q: higher amplitude on RoPE[0..63] + outlier channels */
        float amp = (d < 64u) ? 1.1f : ((d % 29u == 0u) ? 2.5f : 0.75f);
        q_vec[d] = rng_gauss(&rng) * amp;
        mean_v[d] = rng_gauss(&rng) * 0.55f;
        for (uint32_t r = 0u; r < 8u; ++r) {
            basis_v[r][d] = rng_gauss(&rng) * 0.45f;
        }
    }
    apply_partial_rope_256(q_vec, L);

    for (uint32_t t = 0u; t < L; ++t) {
        float *kt = k_fp32 + (size_t)t * 256u;
        float *vt = v_fp32 + (size_t)t * 256u;
        float cw[8];
        for (uint32_t r = 0u; r < 8u; ++r) cw[r] = rng_gauss(&rng);
        for (uint32_t d = 0u; d < 256u; ++d) {
            float kamp = (d < 64u) ? 1.1f : ((d % 23u == 0u) ? 2.5f : 0.75f);
            float v_lr = mean_v[d];
            for (uint32_t r = 0u; r < 8u; ++r) v_lr += cw[r] * basis_v[r][d];
            kt[d] = rng_gauss(&rng) * kamp;
            vt[d] = v_lr + rng_gauss(&rng) * (((d % 31u) == 0u) ? 1.2f : 0.35f);
        }
        apply_partial_rope_256(kt, t);
        if (t == NEEDLE_POS || t == 19u || t == 71u || t == 131u) {
            /* Realistic multi-head salient anchors (focused yet non-degenerate softmax) */
            float gain = (t == NEEDLE_POS) ? 0.28f : 0.22f;
            for (uint32_t d = 0u; d < 256u; ++d) {
                kt[d] = gain * q_vec[d] + 0.65f * kt[d];
            }
        }
        TQ_CHECK(q4_tq_quant_k4_head(kt, &k4[t]) == Q4_TQ_OK, "quant_k4_head OK");
        TQ_CHECK(q4_tq_quant_k3_head(kt, &k3[t]) == Q4_TQ_OK, "quant_k3_head OK");
        TQ_CHECK(q4_tq_quant_v4_head(vt, &v4[t]) == Q4_TQ_OK, "quant_v4_head OK");
        TQ_CHECK(q4_tq_quant_v3_head(vt, &v3[t]) == Q4_TQ_OK, "quant_v3_head OK");
    }

    /* 3a. Prove zero-inverse-FWHT Q.K scoring matches explicit dequant <q, k_deq> */
    q4_tq_q_prep_t q_prep;
    TQ_CHECK(q4_tq_prepare_query_head(q_vec, &q_prep) == Q4_TQ_OK, "prepare_query_head OK");
    float scores_k4[256], scores_k3[256], ref_scores_k4[256], ref_scores_k3[256];
    TQ_CHECK(q4_tq_score_k4_batch(&q_prep, k4, NULL, L, L, Q4_TQ_DEFAULT_ATTN_SCALE, scores_k4) == Q4_TQ_OK,
             "score_k4_batch dense OK");
    TQ_CHECK(q4_tq_score_k3_batch(&q_prep, k3, NULL, L, L, Q4_TQ_DEFAULT_ATTN_SCALE, scores_k3) == Q4_TQ_OK,
             "score_k3_batch dense OK");

    double max_k4_diff = 0.0, max_k3_diff = 0.0;
    for (uint32_t t = 0u; t < L; ++t) {
        float dk4[256], dk3[256];
        TQ_CHECK(q4_tq_dequant_k4_head(&k4[t], dk4) == Q4_TQ_OK, "dequant_k4_head OK");
        TQ_CHECK(q4_tq_dequant_k3_head(&k3[t], dk3) == Q4_TQ_OK, "dequant_k3_head OK");
        double d4 = 0.0, d3 = 0.0;
        for (uint32_t d = 0u; d < 256u; ++d) {
            d4 += (double)q_vec[d] * (double)dk4[d];
            d3 += (double)q_vec[d] * (double)dk3[d];
        }
        ref_scores_k4[t] = (float)(d4 * Q4_TQ_DEFAULT_ATTN_SCALE);
        ref_scores_k3[t] = (float)(d3 * Q4_TQ_DEFAULT_ATTN_SCALE);
        double e4 = fabs((double)scores_k4[t] - (double)ref_scores_k4[t]);
        double e3 = fabs((double)scores_k3[t] - (double)ref_scores_k3[t]);
        if (e4 > max_k4_diff) max_k4_diff = e4;
        if (e3 > max_k3_diff) max_k3_diff = e3;
    }
    printf("  [0-InvFWHT Q.K] k4_max_diff=%.2e k3_max_diff=%.2e\n", max_k4_diff, max_k3_diff);
    TQ_CHECK(max_k4_diff < 1.0e-4, "Zero-inverse-FWHT K4 Q.K matches dequant <q,k_deq> (< 1e-4)");
    TQ_CHECK(max_k3_diff < 1.0e-4, "Zero-inverse-FWHT K3 Q.K matches dequant <q,k_deq> (< 1e-4)");

    /* 3b. Prove zero-per-token-inverse-FWHT P.V matches per-token dequant sum */
    float weights[256];
    float w_sum = 0.0f;
    for (uint32_t t = 0u; t < L; ++t) {
        weights[t] = (t == NEEDLE_POS) ? 0.55f : (0.45f / (float)(L - 1u));
        w_sum += weights[t];
    }
    for (uint32_t t = 0u; t < L; ++t) weights[t] /= w_sum;

    float pv_v4[256], pv_v3[256], ref_pv4[256], ref_pv3[256];
    memset(ref_pv4, 0, sizeof(ref_pv4));
    memset(ref_pv3, 0, sizeof(ref_pv3));
    for (uint32_t t = 0u; t < L; ++t) {
        float dv4[256], dv3[256];
        TQ_CHECK(q4_tq_dequant_v4_head(&v4[t], dv4) == Q4_TQ_OK, "dequant_v4_head OK");
        TQ_CHECK(q4_tq_dequant_v3_head(&v3[t], dv3) == Q4_TQ_OK, "dequant_v3_head OK");
        for (uint32_t d = 0u; d < 256u; ++d) {
            ref_pv4[d] += weights[t] * dv4[d];
            ref_pv3[d] += weights[t] * dv3[d];
        }
    }
    TQ_CHECK(q4_tq_pv_weighted_v4_head(weights, v4, NULL, L, L, pv_v4) == Q4_TQ_OK, "pv_weighted_v4 OK");
    TQ_CHECK(q4_tq_pv_weighted_v3_head(weights, v3, NULL, L, L, pv_v3) == Q4_TQ_OK, "pv_weighted_v3 OK");
    double pv4_cos = vec_cosine(pv_v4, ref_pv4, 256u);
    double pv3_cos = vec_cosine(pv_v3, ref_pv3, 256u);
    printf("  [0-InvFWHT P.V] v4_cos=%.8f v3_cos=%.8f\n", pv4_cos, pv3_cos);
    TQ_CHECK(pv4_cos > 0.999999, "Zero-per-token-inverse-FWHT V4 P.V matches per-token dequant");
    TQ_CHECK(pv3_cos > 0.999999, "Zero-per-token-inverse-FWHT V3 P.V matches per-token dequant");

    /* 3c. Full end-to-end attention output cosine vs exact FP32 (dense + sparse QSA + tile boundaries) */
    float o_ref[256], o_k4v4[256], o_k4v3[256], o_k3v3[256];
    ref_fp32_attention(q_vec, k_fp32, v_fp32, NULL, L, Q4_TQ_DEFAULT_ATTN_SCALE, o_ref);
    TQ_CHECK(q4_tq_attend_k4v4_head(q_vec, k4, v4, NULL, L, L, Q4_TQ_DEFAULT_ATTN_SCALE, o_k4v4) == Q4_TQ_OK,
             "attend_k4v4 dense OK");
    TQ_CHECK(q4_tq_attend_k4v3_head(q_vec, k4, v3, NULL, L, L, Q4_TQ_DEFAULT_ATTN_SCALE, o_k4v3) == Q4_TQ_OK,
             "attend_k4v3 dense OK");
    TQ_CHECK(q4_tq_attend_k3v3_head(q_vec, k3, v3, NULL, L, L, Q4_TQ_DEFAULT_ATTN_SCALE, o_k3v3) == Q4_TQ_OK,
             "attend_k3v3 dense OK");

    double cos_k4v4 = vec_cosine(o_ref, o_k4v4, 256u);
    double cos_k4v3 = vec_cosine(o_ref, o_k4v3, 256u);
    double cos_k3v3 = vec_cosine(o_ref, o_k3v3, 256u);
    printf("  [ATTN DENSE L=%u] K4V4 cos=%.6f | K4V3 cos=%.6f | K3V3 cos=%.6f\n",
           (unsigned)L, cos_k4v4, cos_k4v3, cos_k3v3);
    TQ_CHECK(cos_k4v4 >= 0.996, "TQ-K4V4 dense attention cosine >= 0.996");
    TQ_CHECK(cos_k4v3 >= 0.990, "TQ-K4V3 dense attention cosine >= 0.990");
    TQ_CHECK(cos_k3v3 >= 0.985, "TQ-K3V3 dense attention cosine >= 0.985");

    /* Sparse QSA gathered subset (non-contiguous, includes final slot L-1 AND salient anchors) */
    uint32_t sel[65];
    uint32_t ns = 0u;
    for (uint32_t i = 0u; i < 64u; ++i) sel[ns++] = (i * 3u + 1u) % L;
    sel[5]  = 19u;
    sel[11] = 71u;
    sel[17] = NEEDLE_POS;
    sel[29] = 131u;
    sel[63] = L - 1u; /* exercises zero-overread tail at pos == cache_cap - 1 */
    sel[ns++] = 0u;

    ref_fp32_attention(q_vec, k_fp32, v_fp32, sel, ns, Q4_TQ_DEFAULT_ATTN_SCALE, o_ref);
    TQ_CHECK(q4_tq_attend_k4v4_head(q_vec, k4, v4, sel, ns, L, 0.0f, o_k4v4) == Q4_TQ_OK,
             "attend_k4v4 sparse QSA OK");
    TQ_CHECK(q4_tq_attend_k4v3_head(q_vec, k4, v3, sel, ns, L, 0.0f, o_k4v3) == Q4_TQ_OK,
             "attend_k4v3 sparse QSA OK");
    TQ_CHECK(q4_tq_attend_k3v3_head(q_vec, k3, v3, sel, ns, L, 0.0f, o_k3v3) == Q4_TQ_OK,
             "attend_k3v3 sparse QSA OK");

    double sc44 = vec_cosine(o_ref, o_k4v4, 256u);
    double sc43 = vec_cosine(o_ref, o_k4v3, 256u);
    double sc33 = vec_cosine(o_ref, o_k3v3, 256u);
    printf("  [ATTN SPARSE n=%u] K4V4 cos=%.6f | K4V3 cos=%.6f | K3V3 cos=%.6f\n",
           (unsigned)ns, sc44, sc43, sc33);
    TQ_CHECK(sc44 >= 0.996, "TQ-K4V4 sparse QSA attention cosine >= 0.996");
    TQ_CHECK(sc43 >= 0.990, "TQ-K4V3 sparse QSA attention cosine >= 0.990");
    TQ_CHECK(sc33 >= 0.985, "TQ-K3V3 sparse QSA attention cosine >= 0.985");

    /* Multi-length tile boundary checks (1, 31, 32, 33, 63, 64, 65):
     * Verify BOTH exact tiled online-softmax vs 2-pass dequantized attention
     * AND fidelity against unquantized FP32. */
    const uint32_t lens[7] = { 1u, 31u, 32u, 33u, 63u, 64u, 65u };
    for (uint32_t li = 0u; li < 7u; ++li) {
        uint32_t n = lens[li];
        ref_fp32_attention(q_vec, k_fp32, v_fp32, NULL, n, Q4_TQ_DEFAULT_ATTN_SCALE, o_ref);
        TQ_CHECK(q4_tq_attend_k4v4_head(q_vec, k4, v4, NULL, n, n, Q4_TQ_DEFAULT_ATTN_SCALE, o_k4v4) == Q4_TQ_OK,
                 "tile-boundary K4V4 OK");
        TQ_CHECK(q4_tq_attend_k4v3_head(q_vec, k4, v3, NULL, n, n, Q4_TQ_DEFAULT_ATTN_SCALE, o_k4v3) == Q4_TQ_OK,
                 "tile-boundary K4V3 OK");
        const double min44 = (n == 1u) ? 0.993 : 0.996;
        const double min43 = (n == 1u) ? 0.978 : 0.990;
        TQ_CHECK(vec_cosine(o_ref, o_k4v4, 256u) >= min44, "tile-boundary K4V4 cosine passes");
        TQ_CHECK(vec_cosine(o_ref, o_k4v3, 256u) >= min43, "tile-boundary K4V3 cosine passes");

        /* Exact 2-pass softmax equivalence check on the same quantized K4/V3 */
        float q_sc[65], q_p[65], o_2pass[256];
        TQ_CHECK(q4_tq_score_k4_batch(&q_prep, k4, NULL, n, n, Q4_TQ_DEFAULT_ATTN_SCALE, q_sc) == Q4_TQ_OK,
                 "2-pass score K4 OK");
        float ms = q_sc[0];
        for (uint32_t i = 1u; i < n; ++i) {
            if (q_sc[i] > ms) ms = q_sc[i];
        }
        float ls = 0.0f;
        for (uint32_t i = 0u; i < n; ++i) {
            q_p[i] = expf(q_sc[i] - ms);
            ls += q_p[i];
        }
        for (uint32_t i = 0u; i < n; ++i) q_p[i] /= ls;
        TQ_CHECK(q4_tq_pv_weighted_v3_head(q_p, v3, NULL, n, n, o_2pass) == Q4_TQ_OK, "2-pass PV V3 OK");
        double max_tile_err = 0.0;
        for (uint32_t d = 0u; d < 256u; ++d) {
            double e = fabs((double)o_k4v3[d] - (double)o_2pass[d]);
            if (e > max_tile_err) max_tile_err = e;
        }
        TQ_CHECK(max_tile_err < 1.0e-5, "tiled online softmax matches exact 2-pass softmax (< 1e-5)");
    }

    /* Argmax needle identification check: verify sharp single needle peak is #1 in K4 & K3 */
    uint32_t best4 = 0u, best3 = 0u;
    for (uint32_t t = 1u; t < L; ++t) {
        if (scores_k4[t] > scores_k4[best4]) best4 = t;
        if (scores_k3[t] > scores_k3[best3]) best3 = t;
    }
    TQ_CHECK(best4 == NEEDLE_POS && best3 == NEEDLE_POS,
             "TQ-K4 & TQ-K3 argmax score retrieves exact planted needle position");

cleanup:
    free(k_fp32);
    free(v_fp32);
    free(k4);
    free(k3);
    free(v4);
    free(v3);
}

/* =========================================================================
 * Test 4: Compressed QSA R=4 Indexer (INT8_G128 130 B/blk & TQ-4b 68 B/blk)
 * ========================================================================= */
static void find_topk_indices(const float *scores, uint32_t n, uint32_t k, uint32_t *out_idx) {
    uint8_t *used = (uint8_t *)calloc(n, 1u);
    if (!used) return;
    for (uint32_t r = 0u; r < k && r < n; ++r) {
        uint32_t best = 0u;
        float best_v = -FLT_MAX;
        for (uint32_t i = 0u; i < n; ++i) {
            if (!used[i] && scores[i] > best_v) {
                best_v = scores[i];
                best = i;
            }
        }
        used[best] = 1u;
        out_idx[r] = best;
    }
    free(used);
}

static double topk_recall(const uint32_t *ref_tk, const uint32_t *est_tk, uint32_t k) {
    uint32_t hit = 0u;
    for (uint32_t i = 0u; i < k; ++i) {
        for (uint32_t j = 0u; j < k; ++j) {
            if (ref_tk[i] == est_tk[j]) {
                hit++;
                break;
            }
        }
    }
    return (k > 0u) ? ((double)hit / (double)k) : 1.0;
}

static void test_qsa_r4_indexer(void) {
    rng_t rng = { 0x1122334455667788ULL };
    const uint32_t NBLK = 1024u;
    const uint32_t TOPK = 64u;
    float *pooled_f32 = (float *)malloc((size_t)NBLK * 128u * sizeof(float));
    uint16_t *bf16_blks = (uint16_t *)malloc((size_t)NBLK * 128u * sizeof(uint16_t));
    q4_tq_idx_int8_blk_t *i8_blks = (q4_tq_idx_int8_blk_t *)malloc((size_t)NBLK * sizeof(q4_tq_idx_int8_blk_t));
    q4_tq_idx_tq4b_blk_t *tq_blks = (q4_tq_idx_tq4b_blk_t *)malloc((size_t)NBLK * sizeof(q4_tq_idx_tq4b_blk_t));
    float *sc_ref = (float *)malloc((size_t)NBLK * sizeof(float));
    float *sc_bf16 = (float *)malloc((size_t)NBLK * sizeof(float));
    float *sc_i8 = (float *)malloc((size_t)NBLK * sizeof(float));
    float *sc_tq = (float *)malloc((size_t)NBLK * sizeof(float));
    TQ_CHECK(pooled_f32 && bf16_blks && i8_blks && tq_blks && sc_ref && sc_bf16 && sc_i8 && sc_tq,
             "malloc QSA R=4 indexer buffers");
    if (!pooled_f32 || !bf16_blks || !i8_blks || !tq_blks || !sc_ref || !sc_bf16 || !sc_i8 || !sc_tq) {
        goto cleanup;
    }

    float q_idx[128];
    for (uint32_t d = 0u; d < 128u; ++d) q_idx[d] = rng_gauss(&rng);

    for (uint32_t b = 0u; b < NBLK; ++b) {
        float *pb = pooled_f32 + (size_t)b * 128u;
        for (uint32_t d = 0u; d < 128u; ++d) {
            pb[d] = rng_gauss(&rng) * (((d % 19u) == 0u) ? 3.0f : 1.0f);
        }
        /* Plant 64 salient blocks (realistic QSA sparse selection structure) */
        if ((b % 16u) == 3u) {
            float gain = 0.55f + 0.01f * (float)(b / 16u);
            for (uint32_t d = 0u; d < 128u; ++d) pb[d] += gain * q_idx[d];
        }
        double dot = 0.0;
        for (uint32_t d = 0u; d < 128u; ++d) {
            bf16_blks[(size_t)b * 128u + d] = q4_tq_f32_to_bf16(pb[d]);
            dot += (double)q_idx[d] * (double)pb[d];
        }
        sc_ref[b] = (float)dot;
        TQ_CHECK(q4_tq_idx_quant_int8(pb, &i8_blks[b]) == Q4_TQ_OK, "idx_quant_int8 OK");
        TQ_CHECK(q4_tq_idx_quant_tq4b(pb, &tq_blks[b]) == Q4_TQ_OK, "idx_quant_tq4b OK");
    }

    TQ_CHECK(q4_tq_idx_score_bf16_ref(q_idx, bf16_blks, NBLK, sc_bf16) == Q4_TQ_OK, "idx_score_bf16_ref OK");
    TQ_CHECK(q4_tq_idx_score_int8(q_idx, i8_blks, NBLK, sc_i8) == Q4_TQ_OK, "idx_score_int8 OK");
    TQ_CHECK(q4_tq_idx_score_tq4b(q_idx, tq_blks, NBLK, sc_tq) == Q4_TQ_OK, "idx_score_tq4b OK");

    double cos_bf16 = vec_cosine(sc_ref, sc_bf16, NBLK);
    double cos_i8   = vec_cosine(sc_ref, sc_i8, NBLK);
    double cos_tq   = vec_cosine(sc_ref, sc_tq, NBLK);

    uint32_t tk_ref[64], tk_i8[64], tk_tq[64];
    find_topk_indices(sc_ref, NBLK, TOPK, tk_ref);
    find_topk_indices(sc_i8,  NBLK, TOPK, tk_i8);
    find_topk_indices(sc_tq,  NBLK, TOPK, tk_tq);
    double rec_i8 = topk_recall(tk_ref, tk_i8, TOPK);
    double rec_tq = topk_recall(tk_ref, tk_tq, TOPK);

    printf("  [QSA R=4 IDX N=%u] BF16 cos=%.6f | INT8_G128 cos=%.6f R@%u=%.2f%% | TQ-4b cos=%.6f R@%u=%.2f%%\n",
           (unsigned)NBLK, cos_bf16, cos_i8, (unsigned)TOPK, rec_i8 * 100.0,
           cos_tq, (unsigned)TOPK, rec_tq * 100.0);
    TQ_CHECK(cos_i8 >= 0.999, "QSA INT8_G128 indexer score cosine >= 0.999");
    TQ_CHECK(cos_tq >= 0.990, "QSA TQ-4b indexer score cosine >= 0.990");
    TQ_CHECK(rec_i8 >= 0.99, "QSA INT8_G128 top-64 block recall >= 99%");
    TQ_CHECK(rec_tq >= 0.99, "QSA TQ-4b top-64 block recall >= 99%");

    /* Exact single-block (n_blocks = 1) zero-overread ASan check + dequant round-trip */
    float s_one_i8 = 0.0f, s_one_tq = 0.0f;
    float dq_i8[128], dq_tq[128];
    q4_tq_idx_int8_blk_t *one_i8 = (q4_tq_idx_int8_blk_t *)malloc(sizeof(*one_i8));
    q4_tq_idx_tq4b_blk_t *one_tq = (q4_tq_idx_tq4b_blk_t *)malloc(sizeof(*one_tq));
    if (one_i8 && one_tq) {
        *one_i8 = i8_blks[3];
        *one_tq = tq_blks[3];
        TQ_CHECK(q4_tq_idx_score_int8(q_idx, one_i8, 1u, &s_one_i8) == Q4_TQ_OK, "1-blk INT8 score ASan OK");
        TQ_CHECK(q4_tq_idx_score_tq4b(q_idx, one_tq, 1u, &s_one_tq) == Q4_TQ_OK, "1-blk TQ4b score ASan OK");
        TQ_CHECK(fabsf(s_one_i8 - sc_i8[3]) < 1e-5f, "1-blk INT8 matches batch score");
        TQ_CHECK(fabsf(s_one_tq - sc_tq[3]) < 1e-5f, "1-blk TQ4b matches batch score");
        TQ_CHECK(q4_tq_idx_dequant_int8(one_i8, dq_i8) == Q4_TQ_OK, "idx_dequant_int8 OK");
        TQ_CHECK(q4_tq_idx_dequant_tq4b(one_tq, dq_tq) == Q4_TQ_OK, "idx_dequant_tq4b OK");
        TQ_CHECK(vec_cosine(pooled_f32 + 3u * 128u, dq_i8, 128u) >= 0.999, "idx_dequant_int8 cos >= 0.999");
        TQ_CHECK(vec_cosine(pooled_f32 + 3u * 128u, dq_tq, 128u) >= 0.990, "idx_dequant_tq4b cos >= 0.990");
    }
    free(one_i8);
    free(one_tq);

cleanup:
    free(pooled_f32);
    free(bf16_blks);
    free(i8_blks);
    free(tq_blks);
    free(sc_ref);
    free(sc_bf16);
    free(sc_i8);
    free(sc_tq);
}

/* =========================================================================
 * Test 5: Exact Memory Footprint Planner (16K / 64K / 128K + Overflow)
 * ========================================================================= */
static void test_memory_planner(void) {
    q4_tq_mem_cfg_t cfg;
    q4_tq_mem_plan_t p16, p64, p128;

    /* COMBO_IDX4_TQK4V3 at 16K, 64K, 128K */
    q4_tq_mem_cfg_qwen4_default(&cfg, 16384u, Q4_TQ_KV_TQ_K4V3, Q4_TQ_IDX_TQ4B);
    TQ_CHECK(q4_tq_plan_memory(&cfg, &p16) == Q4_TQ_OK, "plan COMBO_IDX4_TQK4V3 @ 16K OK");
    q4_tq_mem_cfg_qwen4_default(&cfg, 65536u, Q4_TQ_KV_TQ_K4V3, Q4_TQ_IDX_TQ4B);
    TQ_CHECK(q4_tq_plan_memory(&cfg, &p64) == Q4_TQ_OK, "plan COMBO_IDX4_TQK4V3 @ 64K OK");
    q4_tq_mem_cfg_qwen4_default(&cfg, 131072u, Q4_TQ_KV_TQ_K4V3, Q4_TQ_IDX_TQ4B);
    TQ_CHECK(q4_tq_plan_memory(&cfg, &p128) == Q4_TQ_OK, "plan COMBO_IDX4_TQK4V3 @ 128K OK");

    printf("  [PLAN COMBO_IDX4_TQK4V3] 16K=%.2f MiB | 64K=%.2f MiB (with 160-tok FP16=%.2f) | "
           "128K=%.2f MiB (%.2fx vs %.0f MiB BF16)\n",
           p16.kv_plus_indexer_mib, p64.kv_plus_indexer_mib, p64.total_with_sidecar_mib,
           p128.kv_plus_indexer_mib, p128.compression_ratio_vs_bf16, p128.baseline_bf16_total_mib);
    TQ_CHECK(p128.kv_bytes_per_tok_layer == 472u && p128.idx_bytes_per_block == 68u, "K4V3=472 B, IDX4=68 B");
    TQ_CHECK(fabs(p64.kv_plus_indexer_mib - 305.625) < 1e-6, "COMBO_IDX4_TQK4V3 @ 64K == 305.625 MiB");
    TQ_CHECK(fabs(p128.kv_plus_indexer_mib - 611.25) < 1e-6, "COMBO_IDX4_TQK4V3 @ 128K == 611.25 MiB");
    TQ_CHECK(fabs(p128.baseline_bf16_total_mib - 2640.0) < 1e-6, "BF16 baseline @ 128K == 2640.0 MiB");
    TQ_CHECK(p128.compression_ratio_vs_bf16 > 4.31 && p128.compression_ratio_vs_bf16 < 4.33,
             "COMBO_IDX4_TQK4V3 128K compression == 4.32x");
    TQ_CHECK(p128.allotrope_sidecar_bytes == 3276800ULL, "Allotrope 160-tok FP16 sidecar == 3.125 MiB");

    /* COMBO_IDX8_TQK4V4 at 16K, 64K, 128K */
    q4_tq_mem_cfg_qwen4_default(&cfg, 16384u, Q4_TQ_KV_TQ_K4V4, Q4_TQ_IDX_INT8_G128);
    TQ_CHECK(q4_tq_plan_memory(&cfg, &p16) == Q4_TQ_OK, "plan COMBO_IDX8_TQK4V4 @ 16K OK");
    q4_tq_mem_cfg_qwen4_default(&cfg, 65536u, Q4_TQ_KV_TQ_K4V4, Q4_TQ_IDX_INT8_G128);
    TQ_CHECK(q4_tq_plan_memory(&cfg, &p64) == Q4_TQ_OK, "plan COMBO_IDX8_TQK4V4 @ 64K OK");
    q4_tq_mem_cfg_qwen4_default(&cfg, 131072u, Q4_TQ_KV_TQ_K4V4, Q4_TQ_IDX_INT8_G128);
    TQ_CHECK(q4_tq_plan_memory(&cfg, &p128) == Q4_TQ_OK, "plan COMBO_IDX8_TQK4V4 @ 128K OK");

    printf("  [PLAN COMBO_IDX8_TQK4V4] 16K=%.2f MiB | 64K=%.2f MiB (with 160-tok FP16=%.2f) | "
           "128K=%.2f MiB (%.2fx vs %.0f MiB BF16)\n",
           p16.kv_plus_indexer_mib, p64.kv_plus_indexer_mib, p64.total_with_sidecar_mib,
           p128.kv_plus_indexer_mib, p128.compression_ratio_vs_bf16, p128.baseline_bf16_total_mib);
    TQ_CHECK(p128.kv_bytes_per_tok_layer == 536u && p128.idx_bytes_per_block == 130u, "K4V4=536 B, IDX8=130 B");
    TQ_CHECK(fabs(p64.kv_plus_indexer_mib - 355.3125) < 1e-6, "COMBO_IDX8_TQK4V4 @ 64K == 355.3125 MiB");
    TQ_CHECK(fabs(p128.kv_plus_indexer_mib - 710.625) < 1e-6, "COMBO_IDX8_TQK4V4 @ 128K == 710.625 MiB");

    /* Fail-closed invalid / overflow checks */
    TQ_CHECK(q4_tq_plan_memory(NULL, &p128) == Q4_TQ_ERR_INVALID_ARG, "NULL cfg rejected");
    cfg.head_dim = 96u;
    TQ_CHECK(q4_tq_plan_memory(&cfg, &p128) == Q4_TQ_ERR_INVALID_ARG, "non-multiple-of-128 head_dim rejected");
    q4_tq_mem_cfg_qwen4_default(&cfg, UINT32_MAX, Q4_TQ_KV_TQ_K4V4, Q4_TQ_IDX_TQ4B);
    cfg.n_qsa_layers = UINT32_MAX;
    cfg.kv_heads = UINT32_MAX;
    TQ_CHECK(q4_tq_plan_memory(&cfg, &p128) == Q4_TQ_ERR_OVERFLOW, "uint64 overflow rejected fail-closed");
}

/* =========================================================================
 * Test 6: 5,000-Iteration Adversarial NaN/Inf/Subnormal/Overflow/OOB Fuzzing
 * ========================================================================= */
static float make_fuzz_float(rng_t *r, uint32_t mode) {
    uint32_t bits = 0u;
    switch (mode % 10u) {
        case 0u: bits = 0x7FC00000u; break;                      /* +qNaN */
        case 1u: bits = 0xFFC01234u; break;                      /* -qNaN */
        case 2u: bits = 0x7F800000u; break;                      /* +Inf */
        case 3u: bits = 0xFF800000u; break;                      /* -Inf */
        case 4u: return 1.0e-38f;                                /* subnormal < 1e-30 */
        case 5u: return -1.0e-32f;                               /* negative tiny < 1e-30 */
        case 6u: return 5.0e-8f;                                 /* FP16 subnormal edge */
        case 7u: return 1.0e25f;                                 /* squares overflow FP32! */
        case 8u: return -3.0e37f;                                /* FWHT butterfly overflow! */
        default: return rng_gauss(r) * 0.5f;
    }
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static void test_adversarial_fuzz_5000(void) {
    rng_t rng = { 0xDEADBEEFCAFE0001ULL };
    uint32_t nonfin_rejected = 0u;
    uint32_t subnorm_zeroed  = 0u;
    uint32_t huge_handled    = 0u;
    uint32_t oob_rejected    = 0u;

    for (uint32_t iter = 0u; iter < 5000u; ++iter) {
        float x256[256], y256[256];
        q4_tq_k4_head_t k4;
        q4_tq_v3_head_t v3;
        q4_tq_idx_int8_blk_t bi8;
        q4_tq_idx_tq4b_blk_t btq;

        const uint32_t kind = iter % 5u;
        if (kind == 0u) {
            /* Inject NaN or Inf at random position -> MUST fail closed! */
            for (uint32_t i = 0u; i < 256u; ++i) x256[i] = rng_gauss(&rng);
            x256[rng_u64(&rng) % 256u] = make_fuzz_float(&rng, (uint32_t)(rng_u64(&rng) % 4u));
            int rc1 = q4_tq_fwht64_f32(y256, x256, 4u);
            int rc2 = q4_tq_quant_k4_head(x256, &k4);
            int rc3 = q4_tq_quant_v3_head(x256, &v3);
            if (rc1 == Q4_TQ_ERR_NONFINITE && rc2 == Q4_TQ_ERR_NONFINITE && rc3 == Q4_TQ_ERR_NONFINITE) {
                nonfin_rejected++;
            }
            /* Verify zeroed safe output on failure */
            for (uint32_t i = 0u; i < 256u; ++i) {
                if (y256[i] != 0.0f) g_fail++;
            }
        } else if (kind == 1u) {
            /* Subnormal (< 1e-30f) -> MUST encode to exact 0 scale & finite 0.0f dequant! */
            for (uint32_t i = 0u; i < 256u; ++i) {
                x256[i] = ((i & 1u) ? 1.0f : -1.0f) * 1.0e-34f;
            }
            int rc1 = q4_tq_quant_k4_head(x256, &k4);
            int rc2 = q4_tq_dequant_k4_head(&k4, y256);
            int rc3 = q4_tq_idx_quant_int8(x256, &bi8);
            int rc4 = q4_tq_idx_quant_tq4b(x256, &btq);
            bool all_zero = (k4.scale_f16[0] == 0u && bi8.scale_f16 == 0u && btq.scale_f16[0] == 0u);
            for (uint32_t i = 0u; i < 256u; ++i) {
                if (y256[i] != 0.0f) all_zero = false;
            }
            if (rc1 == Q4_TQ_OK && rc2 == Q4_TQ_OK && rc3 == Q4_TQ_OK && rc4 == Q4_TQ_OK && all_zero) {
                subnorm_zeroed++;
            }
        } else if (kind == 2u) {
            /* Huge finite inputs (1e22f where x^2 overflows FP32!) -> clamped finite FP16, 0 NaN/Inf */
            for (uint32_t i = 0u; i < 256u; ++i) {
                x256[i] = ((rng_u64(&rng) & 1ULL) ? 1.0f : -1.0f) * 1.0e22f;
            }
            int rc1 = q4_tq_quant_k4_head(x256, &k4);
            int rc2 = q4_tq_dequant_k4_head(&k4, y256);
            int rc3 = q4_tq_quant_v3_head(x256, &v3);
            bool all_fin = true;
            for (uint32_t i = 0u; i < 256u; ++i) {
                if (!isfinite(y256[i])) all_fin = false;
            }
            if (rc1 == Q4_TQ_OK && rc2 == Q4_TQ_OK && rc3 == Q4_TQ_OK && all_fin) {
                huge_handled++;
            }
        } else if (kind == 3u) {
            /* Corrupted NaN/Inf scale_f16 in stored KV & Indexer -> MUST fail closed! */
            memset(&k4, 0, sizeof(k4));
            memset(&v3, 0, sizeof(v3));
            memset(&bi8, 0, sizeof(bi8));
            memset(&btq, 0, sizeof(btq));
            const uint16_t bad_h[4] = { 0x7C00u, 0xFC00u, 0x7E00u, 0xFFFFu };
            uint16_t bh = bad_h[iter & 3u];
            k4.scale_f16[iter & 3u] = bh;
            v3.scale_f16[iter & 1u] = bh;
            bi8.scale_f16 = bh;
            btq.scale_f16[iter & 1u] = bh;
            float sc = 0.0f;
            for (uint32_t i = 0u; i < 256u; ++i) x256[i] = 0.25f;
            int r1 = q4_tq_dequant_k4_head(&k4, y256);
            int r2 = q4_tq_dequant_v3_head(&v3, y256);
            int r3 = q4_tq_idx_score_int8(x256, &bi8, 1u, &sc);
            int r4 = q4_tq_idx_score_tq4b(x256, &btq, 1u, &sc);
            int r5 = q4_tq_attend_k4v3_head(x256, &k4, &v3, NULL, 1u, 1u, 0.0625f, y256);
            if (r1 == Q4_TQ_ERR_NONFINITE && r2 == Q4_TQ_ERR_NONFINITE &&
                r3 == Q4_TQ_ERR_NONFINITE && r4 == Q4_TQ_ERR_NONFINITE &&
                r5 == Q4_TQ_ERR_NONFINITE) {
                nonfin_rejected++;
            }
        } else {
            /* OOB sel_pos & NULL pointer fail-closed checks */
            memset(&k4, 0, sizeof(k4));
            memset(&v3, 0, sizeof(v3));
            for (uint32_t i = 0u; i < 256u; ++i) x256[i] = 0.1f;
            uint32_t bad_pos[2] = { 0u, 1u + (iter % 17u) };
            int r1 = q4_tq_attend_k4v3_head(x256, &k4, &v3, bad_pos, 2u, 1u, 0.0625f, y256);
            int r2 = q4_tq_attend_k4v3_head(NULL, &k4, &v3, NULL, 1u, 1u, 0.0625f, y256);
            int r3 = q4_tq_fwht64_f32(NULL, x256, 4u);
            if (r1 == Q4_TQ_ERR_INVALID_ARG && r2 == Q4_TQ_ERR_INVALID_ARG && r3 == Q4_TQ_ERR_INVALID_ARG) {
                oob_rejected++;
            }
        }
    }

    printf("  [FUZZ 5000] nonfin_rej=%u subnorm_zero=%u huge_ok=%u oob_rej=%u\n",
           (unsigned)nonfin_rejected, (unsigned)subnorm_zeroed,
           (unsigned)huge_handled, (unsigned)oob_rejected);
    TQ_CHECK(nonfin_rejected == 2000u, "all 2,000 NaN/Inf/corrupted-scale fuzz cases rejected fail-closed");
    TQ_CHECK(subnorm_zeroed == 1000u, "all 1,000 subnormal (< 1e-30f) fuzz cases zeroed cleanly");
    TQ_CHECK(huge_handled == 1000u, "all 1,000 huge 1e22f overflow-risk cases handled with 0 NaN/Inf");
    TQ_CHECK(oob_rejected == 1000u, "all 1,000 OOB/NULL fuzz cases rejected fail-closed");

    /* Explicit FWHT-64 butterfly overflow fail-closed check (64 * 3e37f > FLT_MAX) */
    float ov_in[64], ov_out[64];
    for (uint32_t i = 0u; i < 64u; ++i) ov_in[i] = 3.0e37f;
    TQ_CHECK(q4_tq_fwht64_f32(ov_out, ov_in, 1u) == Q4_TQ_ERR_NONFINITE,
             "FWHT-64 butterfly overflow rejected fail-closed");
    bool ov_zero = true;
    for (uint32_t i = 0u; i < 64u; ++i) {
        if (ov_out[i] != 0.0f) ov_zero = false;
    }
    TQ_CHECK(ov_zero, "FWHT-64 butterfly overflow zeroes output buffer");
}

/* =========================================================================
 * Test 7: Multi-Threaded Concurrency Test (TSan 0-Race Verification)
 * ========================================================================= */
typedef struct worker_arg_s {
    uint32_t tid;
    int      fails;
} worker_arg_t;

static void *tsan_worker_fn(void *arg) {
    worker_arg_t *wa = (worker_arg_t *)arg;
    rng_t rng = { 0xABCDEF0000000001ULL + (uint64_t)wa->tid * 999983ULL };
    q4_tq_k4_head_t k4[36];
    q4_tq_v3_head_t v3[36];
    q4_tq_idx_int8_blk_t bi8[16];
    q4_tq_idx_tq4b_blk_t btq[16];
    float q[256], out[256], sc[16];

    for (uint32_t it = 0u; it < 40u; ++it) {
        for (uint32_t d = 0u; d < 256u; ++d) q[d] = rng_gauss(&rng);
        for (uint32_t t = 0u; t < 36u; ++t) {
            float kv[256];
            for (uint32_t d = 0u; d < 256u; ++d) kv[d] = rng_gauss(&rng);
            if (q4_tq_quant_k4_head(kv, &k4[t]) != Q4_TQ_OK) wa->fails++;
            if (q4_tq_quant_v3_head(kv, &v3[t]) != Q4_TQ_OK) wa->fails++;
        }
        if (q4_tq_attend_k4v3_head(q, k4, v3, NULL, 36u, 36u, 0.0625f, out) != Q4_TQ_OK) wa->fails++;
        for (uint32_t b = 0u; b < 16u; ++b) {
            if (q4_tq_idx_quant_int8(q, &bi8[b]) != Q4_TQ_OK) wa->fails++;
            if (q4_tq_idx_quant_tq4b(q, &btq[b]) != Q4_TQ_OK) wa->fails++;
        }
        if (q4_tq_idx_score_int8(q, bi8, 16u, sc) != Q4_TQ_OK) wa->fails++;
        if (q4_tq_idx_score_tq4b(q, btq, 16u, sc) != Q4_TQ_OK) wa->fails++;
    }
    return NULL;
}

static void test_multithread_tsan(void) {
    pthread_t th[4];
    worker_arg_t args[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        args[i].tid = i;
        args[i].fails = 0;
        TQ_CHECK(pthread_create(&th[i], NULL, tsan_worker_fn, &args[i]) == 0, "pthread_create OK");
    }
    int total_f = 0;
    for (uint32_t i = 0u; i < 4u; ++i) {
        TQ_CHECK(pthread_join(th[i], NULL) == 0, "pthread_join OK");
        total_f += args[i].fails;
    }
    TQ_CHECK(total_f == 0, "4-thread concurrent TurboQuant KV + Indexer stress 0 failures");
}

int main(void) {
    printf("=== Harmony V8 TurboQuant FWHT-64 KV + QSA R=4 Indexer Host Unit Suite ===\n");
    test_abi_centroids_and_fp16();
    test_fwht64_invariants();
    test_turboquant_attention_fidelity();
    test_qsa_r4_indexer();
    test_memory_planner();
    test_adversarial_fuzz_5000();
    test_multithread_tsan();
    printf("TURBOQUANT HOST SUMMARY: fails=%d pass=%d\n", g_fail, g_pass);
    return (g_fail == 0) ? 0 : 1;
}
