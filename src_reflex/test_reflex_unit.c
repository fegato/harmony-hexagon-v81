/* SPDX-License-Identifier: Apache-2.0
 *
 * test_reflex_unit.c — Comprehensive Unit & Parity Test Suite for Tier-0 Reflex Runtime
 *
 * Verifies:
 *   1. FIPS 180-4 SHA-256 (NIST vectors), IEEE 802.3 CRC32 & FP16 exact conversions
 *   2. W4_G64, Q4_0 & Q8_ROW quantization + GEMM/GEMV exact & FP32 parity (M=1, M=7, M=16)
 *   3. Exact Qwen3.5 GDN (FP32 state S, SiLU/sigmoid gate, tiled/grouped heads) & partial RoPE
 *   4. Q4RF v1 container fail-closed integrity guards (magic/version/CRC32/SHA-256/OOB/truncation)
 *   5. Full hybrid 4-layer (3 GDN + 1 GQA) model parity vs FP64 reference (cos >= 0.999)
 *      across BOTH W4_G64 and Q4_0 bodies + pruned 64->248,320 canonical vocab map
 *   6. Strictly zero-malloc decode verification across 16 consecutive q4_reflex_step calls
 *   7. LPDDR5X Bus-Contention Token Pacer timing enforcement & mid-core affinity API
 *   8. Multi-slot state pool (1..4 slots, < 0.05 ms switch, bit-exact interleaved parity, 0 malloc)
 *   9. Dynamic q4_reflex_set_tps_cap live pacing & < 1 ms per-layer/sleep atomic cancel
 *  10. Zero-alloc fast intent/tool JSON router ({"route":"...","handle":"..."})
 */

#define _GNU_SOURCE
#include "q4_reflex.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__linux__)
#include <sched.h>
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 33))
#include <malloc.h>
#define RF_HAVE_MALLINFO2 1
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                         \
    if (cond) {                                                       \
        g_pass++;                                                     \
    } else {                                                          \
        g_fail++;                                                     \
        fprintf(stderr, "  [FAIL] %s (line %d)\n", (msg), __LINE__);  \
    }                                                                 \
} while (0)

static double cosine_sim_f32(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double x = (double)a[i], y = (double)b[i];
        dot += x * y;
        na  += x * x;
        nb  += y * y;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / sqrt(na * nb);
}

static uint64_t t_rng(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

static float t_rand_sym(uint64_t *s, float scale) {
    double u = (double)(t_rng(s) >> 11u) * (1.0 / 9007199254740992.0);
    return (float)((u * 2.0 - 1.0) * (double)scale);
}

/* =========================================================================
 * 1. Crypto (SHA-256 / CRC32) & FP16 Conversions
 * ========================================================================= */

static void hex_encode32(const uint8_t d[32], char out[65]) {
    static const char hx[] = "0123456789abcdef";
    for (int i = 0; i < 32; i++) {
        out[i * 2]     = hx[d[i] >> 4u];
        out[i * 2 + 1] = hx[d[i] & 0x0Fu];
    }
    out[64] = '\0';
}

static void test_crypto_and_fp16(void) {
    printf("[test] 1. FIPS 180-4 SHA-256, IEEE 802.3 CRC32 & FP16 exact conversions...\n");

    uint8_t d[32];
    char hex[65];
    bool hw = false;

    q4_rf_sha256_buf("", 0u, d, &hw);
    hex_encode32(d, hex);
    CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
          "SHA-256 empty string NIST vector");

    q4_rf_sha256_buf("abc", 3u, d, &hw);
    hex_encode32(d, hex);
    CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
          "SHA-256 'abc' NIST vector");

    const char *v448 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    q4_rf_sha256_buf(v448, strlen(v448), d, &hw);
    hex_encode32(d, hex);
    CHECK(strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0,
          "SHA-256 448-bit NIST vector");

    /* Streaming vs one-shot parity over 100 KB non-multiple-of-64 buffer */
    const size_t big_n = 100003u;
    uint8_t *big = (uint8_t *)malloc(big_n);
    CHECK(big != NULL, "alloc 100KB SHA-256 buffer");
    if (big) {
        for (size_t i = 0u; i < big_n; i++) big[i] = (uint8_t)((i * 73u + 19u) & 0xFFu);
        uint8_t d1[32], d2[32];
        q4_rf_sha256_buf(big, big_n, d1, NULL);
        q4_rf_sha256_ctx_t ctx;
        q4_rf_sha256_init(&ctx);
        q4_rf_sha256_update(&ctx, big, 17u);
        q4_rf_sha256_update(&ctx, big + 17u, 4096u);
        q4_rf_sha256_update(&ctx, big + 4113u, big_n - 4113u);
        q4_rf_sha256_final(&ctx, d2);
        CHECK(memcmp(d1, d2, 32u) == 0, "SHA-256 streaming multi-chunk matches one-shot");
        free(big);
    }

    CHECK(q4_rf_crc32(0u, "123456789", 9u) == 0xCBF43926u, "IEEE 802.3 CRC32 standard vector");

    const float vals[7] = { 0.0f, -0.0f, 1.0f, -3.5f, 0.0001220703125f, 65504.0f, 1e-5f };
    bool fp16_ok = true;
    for (int i = 0; i < 7; i++) {
        uint16_t h16 = q4_rf_f32_to_fp16(vals[i]);
        float    rt  = q4_rf_fp16_to_f32(h16);
        float tol = (fabsf(vals[i]) > 1e-4f) ? (fabsf(vals[i]) * 2e-3f) : 1e-6f;
        if (fabsf(rt - vals[i]) > tol) fp16_ok = false;
    }
    CHECK(fp16_ok, "IEEE-754 binary16 <-> float32 round-trip exact across normals & subnormals");
}

/* =========================================================================
 * 2. W4_G64, Q4_0 & Q8_ROW Quantization + GEMM/GEMV Parity
 * ========================================================================= */

static void test_w4_q8_gemm_gemv_parity(void) {
    printf("[test] 2. W4_G64, Q4_0 & Q8_ROW GEMM/GEMV parity (M=1, M=7, M=16, accum=0/1)...\n");
    q4_reflex_backend_t backend = q4_reflex_detect_backend();
    uint64_t applied = 0ULL;
    q4_rf_tpool_t *pool = q4_rf_tpool_create(4u, Q4_RF_DEFAULT_MID_CORE_MASK, &applied);
    CHECK(pool != NULL && applied != 0ULL, "create mid-core pinned 4T pool");

    q4_rf_gemm_scratch_t sc;
    CHECK(q4_rf_gemm_scratch_init(&sc, 4u, 16u, 256u) == Q4_RF_OK, "init pre-allocated GEMM scratch");

    const uint32_t qtypes[3] = { Q4_RF_QT_Q8_ROW, Q4_RF_QT_W4_G64, Q4_RF_QT_Q4_0 };
    const uint32_t ms[3]     = { 1u, 7u, 16u };
    const uint32_t ns[2]     = { 19u, 64u };
    const uint32_t K         = 128u;

    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int qi = 0; qi < 3; qi++) {
        const uint32_t qt = qtypes[qi];
        bool qt_ok = true;
        for (int ni = 0; ni < 2; ni++) {
            const uint32_t N = ns[ni];
            const size_t wb = (size_t)q4_rf_tensor_expected_bytes(qt, N, K);
            float   *W_f32 = (float   *)malloc((size_t)N * K * sizeof(float));
            float   *W_deq = (float   *)malloc((size_t)N * K * sizeof(float));
            uint8_t *W_q   = (uint8_t *)malloc(wb);
            for (uint32_t i = 0u; i < N * K; i++) W_f32[i] = t_rand_sym(&rng, 0.5f);

            int qrc = (qt == Q4_RF_QT_Q8_ROW) ? q4_rf_quantize_q8_row(W_f32, N, K, W_q)
                    : (qt == Q4_RF_QT_W4_G64) ? q4_rf_quantize_w4_g64(W_f32, N, K, W_q)
                                              : q4_rf_quantize_q4_0(W_f32, N, K, W_q);
            if (qrc != Q4_RF_OK) qt_ok = false;
            for (uint32_t r = 0u; r < N; r++) {
                if (q4_rf_dequantize_row(qt, W_q, r, N, K, W_deq + (size_t)r * K) != Q4_RF_OK) {
                    qt_ok = false;
                }
            }

            for (int mi = 0; mi < 3; mi++) {
                const uint32_t M = ms[mi];
                float *X     = (float *)malloc((size_t)M * K * sizeof(float));
                float *Y_got = (float *)malloc((size_t)M * N * sizeof(float));
                float *Y_ref = (float *)malloc((size_t)M * N * sizeof(float));
                float *Y_fp  = (float *)malloc((size_t)M * N * sizeof(float));
                for (uint32_t i = 0u; i < M * K; i++) X[i] = t_rand_sym(&rng, 1.0f);
                for (uint32_t i = 0u; i < M * N; i++) {
                    Y_got[i] = 0.25f * (float)(i & 7u);
                    Y_ref[i] = Y_got[i];
                    Y_fp[i]  = Y_got[i];
                }

                /* Test accum = false */
                int rc0 = q4_rf_linear(pool, backend, &sc, X, qt, W_q, Y_got, M, N, K, false);
                for (uint32_t m = 0u; m < M; m++) {
                    for (uint32_t n = 0u; n < N; n++) {
                        double acc_dq = 0.0, acc_fp = 0.0;
                        for (uint32_t k = 0u; k < K; k++) {
                            acc_dq += (double)X[m * K + k] * (double)W_deq[n * K + k];
                            acc_fp += (double)X[m * K + k] * (double)W_f32[n * K + k];
                        }
                        Y_ref[m * N + n] = (float)acc_dq;
                        Y_fp[m * N + n]  = (float)acc_fp;
                    }
                }
                double cos_dq = cosine_sim_f32(Y_got, Y_ref, (size_t)M * N);
                double cos_fp = cosine_sim_f32(Y_got, Y_fp,  (size_t)M * N);
                if (rc0 != Q4_RF_OK || cos_dq < 0.9998 || cos_fp < 0.990) {
                    fprintf(stderr, "    qt=%u M=%u N=%u accum=0 cos_dq=%.6f cos_fp=%.6f\n",
                            qt, M, N, cos_dq, cos_fp);
                    qt_ok = false;
                }

                /* Test accum = true */
                float *Y_acc = (float *)malloc((size_t)M * N * sizeof(float));
                for (uint32_t i = 0u; i < M * N; i++) {
                    Y_acc[i] = -0.3f * (float)((i % 5u) + 1u);
                    Y_ref[i] = Y_acc[i] + Y_got[i];
                }
                int rc1 = q4_rf_linear(pool, backend, &sc, X, qt, W_q, Y_acc, M, N, K, true);
                float max_ae = 0.0f;
                for (uint32_t i = 0u; i < M * N; i++) {
                    float d = fabsf(Y_acc[i] - Y_ref[i]);
                    if (d > max_ae) max_ae = d;
                }
                if (rc1 != Q4_RF_OK || max_ae > 1e-4f) {
                    fprintf(stderr, "    qt=%u M=%u N=%u accum=1 max_ae=%g\n", qt, M, N, max_ae);
                    qt_ok = false;
                }
                free(Y_acc); free(X); free(Y_got); free(Y_ref); free(Y_fp);
            }
            free(W_f32); free(W_deq); free(W_q);
        }
        CHECK(qt_ok, (qt == Q4_RF_QT_Q8_ROW) ? "Q8_ROW GEMM/GEMV exact & FP32 parity (M=1/7/16, accum=0/1)"
                   : (qt == Q4_RF_QT_W4_G64) ? "W4_G64 GEMM/GEMV exact & FP32 parity (M=1/7/16, accum=0/1)"
                                             : "Q4_0 GEMM/GEMV exact & FP32 parity (M=1/7/16, accum=0/1)");
    }

    q4_rf_gemm_scratch_free(&sc);
    q4_rf_tpool_destroy(pool);
}

/* =========================================================================
 * 3. Independent FP64 Reference GDN & Partial RoPE Verification
 * ========================================================================= */

static double ref_sigmoid64(double x) {
    return (x >= 0.0) ? (1.0 / (1.0 + exp(-x))) : (exp(x) / (1.0 + exp(x)));
}

static double ref_silu64(double x) { return x * ref_sigmoid64(x); }

static double ref_softplus64(double x) {
    return (x > 20.0) ? x : log1p(exp(x));
}

static void ref_gdn_step_f64(double *S_mat, double *conv_hist,
                             const double *qkv_in, const double *z_in,
                             const double *beta_raw, const double *alpha_raw,
                             const double *conv_w, const double *ssm_a,
                             const double *dt_bias, const double *ssm_norm,
                             double *out_y,
                             uint32_t hk, uint32_t hv, uint32_t dk, uint32_t dv,
                             uint32_t conv_k, double eps,
                             bool gate_sigmoid, bool pair_grouped) {
    const uint32_t qd = hk * dk, vd = hv * dv, cssm = 2u * qd + vd;
    const uint32_t ht = conv_k - 1u;
    double *h = (double *)calloc(cssm, sizeof(double));
    for (uint32_t c = 0u; c < cssm; c++) {
        double sum = 0.0;
        for (uint32_t k = 0u; k < ht; k++) sum += conv_w[c * conv_k + k] * conv_hist[c * ht + k];
        sum += conv_w[c * conv_k + ht] * qkv_in[c];
        h[c] = ref_silu64(sum);
        for (uint32_t k = 0u; k + 1u < ht; k++) conv_hist[c * ht + k] = conv_hist[c * ht + k + 1u];
        if (ht > 0u) conv_hist[c * ht + ht - 1u] = qkv_in[c];
    }
    for (uint32_t qh = 0u; qh < hk; qh++) {
        double sq = 0.0, sk = 0.0;
        for (uint32_t d = 0u; d < dk; d++) {
            sq += h[qh * dk + d] * h[qh * dk + d];
            sk += h[qd + qh * dk + d] * h[qd + qh * dk + d];
        }
        double iq = 1.0 / sqrt(sq + eps), ik = 1.0 / sqrt(sk + eps);
        for (uint32_t d = 0u; d < dk; d++) {
            h[qh * dk + d] *= iq;
            h[qd + qh * dk + d] *= ik;
        }
    }
    const double inv_sdk = 1.0 / sqrt((double)dk);
    const uint32_t vpk = hv / hk;
    for (uint32_t vh = 0u; vh < hv; vh++) {
        const uint32_t qh = pair_grouped ? (vh / vpk) : (vh % hk);
        const double *qv = h + qh * dk;
        const double *kv = h + qd + qh * dk;
        const double *vv = h + 2u * qd + vh * dv;
        const double *zv = z_in + vh * dv;
        double *S = S_mat + (size_t)vh * dk * dv;
        double g = exp(ssm_a[vh] * ref_softplus64(alpha_raw[vh] + dt_bias[vh]));
        double b = ref_sigmoid64(beta_raw[vh]);
        double kv_dot[256], o[256];
        for (uint32_t c = 0u; c < dv; c++) {
            double acc = 0.0;
            for (uint32_t r = 0u; r < dk; r++) acc += S[r * dv + c] * kv[r];
            kv_dot[c] = (vv[c] - g * acc) * b;
        }
        for (uint32_t c = 0u; c < dv; c++) {
            double acc = 0.0;
            for (uint32_t r = 0u; r < dk; r++) {
                S[r * dv + c] = g * S[r * dv + c] + kv[r] * kv_dot[c];
                acc += S[r * dv + c] * qv[r];
            }
            o[c] = acc * inv_sdk;
        }
        double ssq = 0.0;
        for (uint32_t c = 0u; c < dv; c++) ssq += o[c] * o[c];
        double irms = 1.0 / sqrt(ssq / (double)dv + eps);
        for (uint32_t c = 0u; c < dv; c++) {
            double zg = gate_sigmoid ? ref_sigmoid64(zv[c]) : ref_silu64(zv[c]);
            out_y[vh * dv + c] = o[c] * irms * ssm_norm[c] * zg;
        }
    }
    free(h);
}

static void test_gdn_and_rope_parity(void) {
    printf("[test] 3. Exact Gated DeltaNet (FP32 state S, SiLU/sigmoid, tiled/grouped) & partial RoPE...\n");
    const uint32_t hk = 2u, hv = 4u, dk = 32u, dv = 32u, ck = 4u;
    const uint32_t cssm = 2u * hk * dk + hv * dv;
    const uint32_t vdim = hv * dv;

    uint64_t rng = 0xCAFEBABE11223344ULL;
    float  *cw_f = (float  *)malloc((size_t)cssm * ck * sizeof(float));
    double *cw_d = (double *)malloc((size_t)cssm * ck * sizeof(double));
    for (uint32_t i = 0u; i < cssm * ck; i++) { cw_f[i] = t_rand_sym(&rng, 0.5f); cw_d[i] = cw_f[i]; }

    float  sa_f[4], dt_f[4], sn_f[32];
    double sa_d[4], dt_d[4], sn_d[32];
    for (uint32_t i = 0u; i < hv; i++) {
        sa_f[i] = -0.1f - 0.5f * (float)i; sa_d[i] = sa_f[i];
        dt_f[i] = -1.2f + 0.3f * (float)i; dt_d[i] = dt_f[i];
    }
    for (uint32_t i = 0u; i < dv; i++) { sn_f[i] = 0.8f + 0.01f * (float)i; sn_d[i] = sn_f[i]; }

    bool all_modes_ok = true;
    for (int mode = 0; mode < 4; mode++) {
        const bool gsig = ((mode & 1) != 0);
        const bool ggrp = ((mode & 2) != 0);
        float  *S_f  = (float  *)calloc((size_t)hv * dk * dv, sizeof(float));
        double *S_d  = (double *)calloc((size_t)hv * dk * dv, sizeof(double));
        float  *ch_f = (float  *)calloc((size_t)cssm * (ck - 1u), sizeof(float));
        double *ch_d = (double *)calloc((size_t)cssm * (ck - 1u), sizeof(double));
        float  *th_f = (float  *)malloc((size_t)cssm * sizeof(float));
        float  *y_f  = (float  *)malloc((size_t)vdim * sizeof(float));
        double *y_d  = (double *)malloc((size_t)vdim * sizeof(double));
        float  *y_df = (float  *)malloc((size_t)vdim * sizeof(float));
        float  *qkv_f = (float  *)malloc((size_t)cssm * sizeof(float));
        double *qkv_d = (double *)malloc((size_t)cssm * sizeof(double));
        float  *z_f   = (float  *)malloc((size_t)vdim * sizeof(float));
        double *z_d   = (double *)malloc((size_t)vdim * sizeof(double));

        for (int step = 0; step < 8; step++) {
            float b_f[4], a_f[4];
            double b_d[4], a_d[4];
            for (uint32_t i = 0u; i < cssm; i++) { qkv_f[i] = t_rand_sym(&rng, 1.0f); qkv_d[i] = qkv_f[i]; }
            for (uint32_t i = 0u; i < vdim; i++) { z_f[i]   = t_rand_sym(&rng, 1.5f); z_d[i]   = z_f[i]; }
            for (uint32_t i = 0u; i < hv;   i++) {
                b_f[i] = t_rand_sym(&rng, 1.0f); b_d[i] = b_f[i];
                a_f[i] = t_rand_sym(&rng, 1.0f); a_d[i] = a_f[i];
            }
            q4_rf_gdn_step_f32(S_f, ch_f, qkv_f, z_f, b_f, a_f, cw_f, sa_f, dt_f, sn_f,
                               y_f, th_f, hk, hv, dk, dv, ck, 1e-6f, gsig, ggrp);
            ref_gdn_step_f64(S_d, ch_d, qkv_d, z_d, b_d, a_d, cw_d, sa_d, dt_d, sn_d,
                             y_d, hk, hv, dk, dv, ck, 1e-6, gsig, ggrp);
            for (uint32_t i = 0u; i < vdim; i++) y_df[i] = (float)y_d[i];
            double cs = cosine_sim_f32(y_f, y_df, vdim);
            float max_e = 0.0f;
            for (uint32_t i = 0u; i < vdim; i++) {
                float e = fabsf(y_f[i] - y_df[i]);
                if (e > max_e) max_e = e;
            }
            if (cs < 0.999999 || max_e > 1e-5f) all_modes_ok = false;
        }
        free(S_f); free(S_d); free(ch_f); free(ch_d); free(th_f);
        free(y_f); free(y_d); free(y_df); free(qkv_f); free(qkv_d); free(z_f); free(z_d);
    }
    free(cw_f); free(cw_d);
    CHECK(all_modes_ok, "GDN 8-step FP32 state S matches FP64 reference (cos>=0.999999, all 4 gate/pair modes)");

    /* Partial NeoX RoPE (rot_dim = 64 of head_dim = 256, theta = 1e7, pos = 4095) */
    float x[256], orig[256];
    for (int i = 0; i < 256; i++) { x[i] = sinf((float)i * 0.17f); orig[i] = x[i]; }
    q4_rf_rope_neox_partial(x, 1u, 256u, 64u, 4095u, 10000000.0f);
    bool rope_ok = true;
    for (int p = 0; p < 32; p++) {
        double ang = 4095.0 * pow(10000000.0, -2.0 * (double)p / 64.0);
        float c = (float)cos(ang), s = (float)sin(ang);
        float e0 = orig[p] * c - orig[p + 32] * s;
        float e1 = orig[p] * s + orig[p + 32] * c;
        if (fabsf(x[p] - e0) > 1e-5f || fabsf(x[p + 32] - e1) > 1e-5f) rope_ok = false;
    }
    for (int d = 64; d < 256; d++) {
        if (x[d] != orig[d]) rope_ok = false;
    }
    CHECK(rope_ok, "Partial NeoX RoPE (64/256, theta=1e7, pos=4095) exact & unrotated tail preserved");
}

/* Verbatim pre-EG-A6 untiled scalar FP32 GDN reference for parity & A/B microbenchmark */
static void ref_gdn_untiled_step_f32(float *S_mat,
                                     float *conv_hist,
                                     const float *qkv_in,
                                     const float *z_in,
                                     const float *beta_raw,
                                     const float *alpha_raw,
                                     const float *conv_w,
                                     const float *ssm_a,
                                     const float *dt_bias,
                                     const float *ssm_norm,
                                     float *out_y,
                                     float *tmp_h,
                                     uint32_t hk,
                                     uint32_t hv,
                                     uint32_t dk,
                                     uint32_t dv,
                                     uint32_t conv_k,
                                     float eps,
                                     bool gate_sigmoid,
                                     bool pair_grouped) {
    const uint32_t q_dim = hk * dk;
    const uint32_t v_dim = hv * dv;
    const uint32_t c_ssm = 2u * q_dim + v_dim;
    const uint32_t hist_taps = (conv_k > 1u) ? (conv_k - 1u) : 0u;

    for (uint32_t c = 0u; c < c_ssm; c++) {
        const float *cw = conv_w + (size_t)c * conv_k;
        float *ch = (hist_taps > 0u && conv_hist) ? (conv_hist + (size_t)c * hist_taps) : NULL;
        float sum = 0.0f;
        if (ch) {
            for (uint32_t k = 0u; k < hist_taps; k++) sum += cw[k] * ch[k];
        }
        const float x_cur = qkv_in[c];
        sum += cw[conv_k - 1u] * x_cur;
        tmp_h[c] = q4_rf_silu_scalar(sum);
        if (ch) {
            for (uint32_t k = 0u; k + 1u < hist_taps; k++) ch[k] = ch[k + 1u];
            ch[hist_taps - 1u] = x_cur;
        }
    }
    float *q_all = tmp_h;
    float *k_all = tmp_h + q_dim;
    float *v_all = tmp_h + 2u * q_dim;
    for (uint32_t qh = 0u; qh < hk; qh++) {
        q4_rf_l2norm(q_all + (size_t)qh * dk, q_all + (size_t)qh * dk, dk, eps);
        q4_rf_l2norm(k_all + (size_t)qh * dk, k_all + (size_t)qh * dk, dk, eps);
    }

    const float inv_sqrt_dk = 1.0f / sqrtf((float)dk);
    const uint32_t v_per_k = (hv >= hk && hk > 0u) ? (hv / hk) : 1u;
    for (uint32_t vh = 0u; vh < hv; vh++) {
        const uint32_t qh = pair_grouped ? (vh / v_per_k) : (vh % hk);
        const float *qh_vec = q_all + (size_t)qh * dk;
        const float *kh_vec = k_all + (size_t)qh * dk;
        const float *vh_vec = v_all + (size_t)vh * dv;
        const float *zh_vec = z_in + (size_t)vh * dv;
        float *S = S_mat + (size_t)vh * (size_t)dk * (size_t)dv;

        const float g_val = expf(ssm_a[vh] * q4_rf_softplus_scalar(alpha_raw[vh] + dt_bias[vh]));
        const float beta  = q4_rf_sigmoid_scalar(beta_raw[vh]);
        float kv_buf[256], o_buf[256];
        memset(kv_buf, 0, (size_t)dv * sizeof(float));
        memset(o_buf,  0, (size_t)dv * sizeof(float));

        for (uint32_t r = 0u; r < dk; r++) {
            const float kr = kh_vec[r];
            const float *sr = S + (size_t)r * dv;
            for (uint32_t col = 0u; col < dv; col++) kv_buf[col] += sr[col] * kr;
        }
        for (uint32_t col = 0u; col < dv; col++) {
            kv_buf[col] = (vh_vec[col] - g_val * kv_buf[col]) * beta;
        }
        for (uint32_t r = 0u; r < dk; r++) {
            const float kr = kh_vec[r];
            const float qr = qh_vec[r];
            float *sr = S + (size_t)r * dv;
            for (uint32_t col = 0u; col < dv; col++) {
                const float sn = g_val * sr[col] + kr * kv_buf[col];
                sr[col] = sn;
                o_buf[col] += sn * qr;
            }
        }
        double ssq = 0.0;
        for (uint32_t col = 0u; col < dv; col++) {
            o_buf[col] *= inv_sqrt_dk;
            ssq += (double)o_buf[col] * (double)o_buf[col];
        }
        const float inv_rms = (float)(1.0 / sqrt(ssq / (double)dv + (double)eps));
        float *yh = out_y + (size_t)vh * dv;
        for (uint32_t col = 0u; col < dv; col++) {
            const float gn = ssm_norm ? ssm_norm[col] : 1.0f;
            const float zg = gate_sigmoid ? q4_rf_sigmoid_scalar(zh_vec[col])
                                          : q4_rf_silu_scalar(zh_vec[col]);
            yh[col] = o_buf[col] * inv_rms * gn * zg;
        }
    }
}

static void test_gdn_l1d_tiled_parity_and_bench(void) {
    printf("[test] 3b. EG-A6 L1D-Tiled GDN Chunk/Decode Parity (cos>=0.99999, max<1e-5) & Microbenchmark...\n");

    /* Part A: Multi-token chunk T=16 with odd dv=36 (full DV_TILE=16 + tail=4) across all 4 modes vs FP64 */
    {
        const uint32_t T = 16u, hk = 2u, hv = 4u, dk = 32u, dv = 36u, ck = 4u;
        const uint32_t cssm = 2u * hk * dk + hv * dv;
        const uint32_t vdim = hv * dv;
        uint64_t rng = 0xD1E2F3A4B5C60718ULL;

        float  *cw_f = (float  *)malloc((size_t)cssm * ck * sizeof(float));
        double *cw_d = (double *)malloc((size_t)cssm * ck * sizeof(double));
        float  *sa_f = (float  *)malloc(hv * sizeof(float));
        double *sa_d = (double *)malloc(hv * sizeof(double));
        float  *dt_f = (float  *)malloc(hv * sizeof(float));
        double *dt_d = (double *)malloc(hv * sizeof(double));
        float  *sn_f = (float  *)malloc(dv * sizeof(float));
        double *sn_d = (double *)malloc(dv * sizeof(double));
        float  *qkv_f = (float  *)malloc((size_t)T * cssm * sizeof(float));
        double *qkv_d = (double *)malloc((size_t)T * cssm * sizeof(double));
        float  *z_f   = (float  *)malloc((size_t)T * vdim * sizeof(float));
        double *z_d   = (double *)malloc((size_t)T * vdim * sizeof(double));
        float  *b_f   = (float  *)malloc((size_t)T * hv * sizeof(float));
        double *b_d   = (double *)malloc((size_t)T * hv * sizeof(double));
        float  *a_f   = (float  *)malloc((size_t)T * hv * sizeof(float));
        double *a_d   = (double *)malloc((size_t)T * hv * sizeof(double));

        for (uint32_t i = 0u; i < cssm * ck; i++) { cw_f[i] = t_rand_sym(&rng, 0.5f); cw_d[i] = cw_f[i]; }
        for (uint32_t i = 0u; i < hv; i++) {
            sa_f[i] = -0.15f - 0.35f * (float)i; sa_d[i] = sa_f[i];
            dt_f[i] = -1.0f + 0.25f * (float)i;  dt_d[i] = dt_f[i];
        }
        for (uint32_t i = 0u; i < dv; i++) { sn_f[i] = 0.75f + 0.01f * (float)i; sn_d[i] = sn_f[i]; }
        for (uint32_t i = 0u; i < T * cssm; i++) { qkv_f[i] = t_rand_sym(&rng, 1.0f); qkv_d[i] = qkv_f[i]; }
        for (uint32_t i = 0u; i < T * vdim; i++) { z_f[i]   = t_rand_sym(&rng, 1.5f); z_d[i]   = z_f[i]; }
        for (uint32_t i = 0u; i < T * hv;   i++) {
            b_f[i] = t_rand_sym(&rng, 1.0f); b_d[i] = b_f[i];
            a_f[i] = t_rand_sym(&rng, 1.0f); a_d[i] = a_f[i];
        }

        double min_cos = 1.0;
        float  max_err_y = 0.0f, max_err_s = 0.0f;
        for (int mode = 0; mode < 4; mode++) {
            const bool gsig = ((mode & 1) != 0);
            const bool ggrp = ((mode & 2) != 0);
            float  *S_f  = (float  *)calloc((size_t)hv * dk * dv, sizeof(float));
            double *S_d  = (double *)calloc((size_t)hv * dk * dv, sizeof(double));
            float  *ch_f = (float  *)calloc((size_t)cssm * (ck - 1u), sizeof(float));
            double *ch_d = (double *)calloc((size_t)cssm * (ck - 1u), sizeof(double));
            float  *th_f = (float  *)malloc((size_t)T * cssm * sizeof(float));
            float  *y_f  = (float  *)calloc((size_t)T * vdim, sizeof(float));
            double *y_d  = (double *)calloc((size_t)T * vdim, sizeof(double));
            float  *y_df = (float  *)malloc((size_t)T * vdim * sizeof(float));

            q4_rf_gdn_chunk_f32(NULL, S_f, ch_f, qkv_f, z_f, b_f, a_f, cw_f, sa_f, dt_f, sn_f,
                                y_f, th_f, T, hk, hv, dk, dv, ck, 1e-6f, gsig, ggrp);
            for (uint32_t t = 0u; t < T; t++) {
                ref_gdn_step_f64(S_d, ch_d,
                                 qkv_d + (size_t)t * cssm, z_d + (size_t)t * vdim,
                                 b_d + (size_t)t * hv, a_d + (size_t)t * hv,
                                 cw_d, sa_d, dt_d, sn_d,
                                 y_d + (size_t)t * vdim, hk, hv, dk, dv, ck, 1e-6, gsig, ggrp);
            }
            for (uint32_t i = 0u; i < T * vdim; i++) {
                y_df[i] = (float)y_d[i];
                float e = fabsf(y_f[i] - y_df[i]);
                if (e > max_err_y) max_err_y = e;
            }
            double cs = cosine_sim_f32(y_f, y_df, T * vdim);
            if (cs < min_cos) min_cos = cs;
            for (size_t i = 0u; i < (size_t)hv * dk * dv; i++) {
                float e = fabsf(S_f[i] - (float)S_d[i]);
                if (e > max_err_s) max_err_s = e;
            }
            free(S_f); free(S_d); free(ch_f); free(ch_d);
            free(th_f); free(y_f); free(y_d); free(y_df);
        }
        printf("       [gdn-chunk-odd] T=16 dv=36 (4 modes): min_cos=%.8f max_err_y=%.3e max_err_S=%.3e\n",
               min_cos, max_err_y, max_err_s);
        CHECK(min_cos >= 0.999999 && max_err_y < 1e-5f && max_err_s < 1e-5f,
              "L1D-tiled GDN chunk T=16 (dv=36 tail, all 4 modes) matches FP64 ref (cos>=0.999999, max<1e-5)");

        free(cw_f); free(cw_d); free(sa_f); free(sa_d); free(dt_f); free(dt_d);
        free(sn_f); free(sn_d); free(qkv_f); free(qkv_d); free(z_f); free(z_d);
        free(b_f); free(b_d); free(a_f); free(a_d);
    }

    /* Part B: Real Qwen3.5-0.8B GDN shape (HV=16, HK=16, DK=128, DV=128) parity (T=1 & T=16, 4T) + microbench */
    {
        const uint32_t T = 16u, hk = 16u, hv = 16u, dk = 128u, dv = 128u, ck = 4u;
        const uint32_t cssm = 2u * hk * dk + hv * dv; /* 6144 */
        const uint32_t vdim = hv * dv;                /* 2048 */
        const size_t   s_elems = (size_t)hv * dk * dv; /* 262144 = 1.0 MiB FP32 */
        uint64_t rng = 0x55AA12349876CAFEULL;

        float *cw    = (float *)malloc((size_t)cssm * ck * sizeof(float));
        float *sa    = (float *)malloc(hv * sizeof(float));
        float *dt    = (float *)malloc(hv * sizeof(float));
        float *sn    = (float *)malloc(dv * sizeof(float));
        float *qkv   = (float *)malloc((size_t)T * cssm * sizeof(float));
        float *z_in  = (float *)malloc((size_t)T * vdim * sizeof(float));
        float *beta  = (float *)malloc((size_t)T * hv * sizeof(float));
        float *alpha = (float *)malloc((size_t)T * hv * sizeof(float));
        float *th    = (float *)malloc((size_t)T * cssm * sizeof(float));

        float *S_ref = (float *)calloc(s_elems, sizeof(float));
        float *S_dec = (float *)calloc(s_elems, sizeof(float));
        float *S_chk = (float *)calloc(s_elems, sizeof(float));
        float *ch_ref = (float *)calloc((size_t)cssm * (ck - 1u), sizeof(float));
        float *ch_dec = (float *)calloc((size_t)cssm * (ck - 1u), sizeof(float));
        float *ch_chk = (float *)calloc((size_t)cssm * (ck - 1u), sizeof(float));
        float *y_ref  = (float *)calloc((size_t)T * vdim, sizeof(float));
        float *y_dec  = (float *)calloc((size_t)T * vdim, sizeof(float));
        float *y_chk  = (float *)calloc((size_t)T * vdim, sizeof(float));

        for (uint32_t i = 0u; i < cssm * ck; i++) cw[i] = t_rand_sym(&rng, 0.35f);
        for (uint32_t i = 0u; i < hv; i++) {
            sa[i] = -0.10f - 0.12f * (float)i;
            dt[i] = -1.50f + 0.15f * (float)i;
        }
        for (uint32_t i = 0u; i < dv; i++) sn[i] = 0.85f + 0.002f * (float)i;
        for (uint32_t i = 0u; i < T * cssm; i++) qkv[i]   = t_rand_sym(&rng, 0.9f);
        for (uint32_t i = 0u; i < T * vdim; i++) z_in[i]  = t_rand_sym(&rng, 1.2f);
        for (uint32_t i = 0u; i < T * hv;   i++) {
            beta[i]  = t_rand_sym(&rng, 1.0f);
            alpha[i] = t_rand_sym(&rng, 1.0f);
        }

        uint64_t aff = 0ULL;
        q4_rf_tpool_t *pool = q4_rf_tpool_create(4u, ~0ULL, &aff);

        /* 1) Untiled FP32 scalar reference over T=16 tokens */
        for (uint32_t t = 0u; t < T; t++) {
            ref_gdn_untiled_step_f32(S_ref, ch_ref,
                                     qkv + (size_t)t * cssm, z_in + (size_t)t * vdim,
                                     beta + (size_t)t * hv, alpha + (size_t)t * hv,
                                     cw, sa, dt, sn,
                                     y_ref + (size_t)t * vdim, th,
                                     hk, hv, dk, dv, ck, 1e-6f, false, false);
        }

        /* 2) L1D-tiled 4T single-token decode (16 consecutive T=1 steps) */
        for (uint32_t t = 0u; t < T; t++) {
            q4_rf_gdn_chunk_f32(pool, S_dec, ch_dec,
                                qkv + (size_t)t * cssm, z_in + (size_t)t * vdim,
                                beta + (size_t)t * hv, alpha + (size_t)t * hv,
                                cw, sa, dt, sn,
                                y_dec + (size_t)t * vdim, th,
                                1u, hk, hv, dk, dv, ck, 1e-6f, false, false);
        }

        /* 3) L1D-tiled 4T multi-token chunk prefill (one T=16 chunk) */
        q4_rf_gdn_chunk_f32(pool, S_chk, ch_chk, qkv, z_in, beta, alpha,
                            cw, sa, dt, sn, y_chk, th,
                            T, hk, hv, dk, dv, ck, 1e-6f, false, false);

        const double cos_dec = cosine_sim_f32(y_dec, y_ref, T * vdim);
        const double cos_chk = cosine_sim_f32(y_chk, y_ref, T * vdim);
        float max_dec_y = 0.0f, max_dec_s = 0.0f;
        float max_chk_y = 0.0f, max_chk_s = 0.0f;
        for (uint32_t i = 0u; i < T * vdim; i++) {
            float ed = fabsf(y_dec[i] - y_ref[i]);
            float ec = fabsf(y_chk[i] - y_ref[i]);
            if (ed > max_dec_y) max_dec_y = ed;
            if (ec > max_chk_y) max_chk_y = ec;
        }
        for (size_t i = 0u; i < s_elems; i++) {
            float ed = fabsf(S_dec[i] - S_ref[i]);
            float ec = fabsf(S_chk[i] - S_ref[i]);
            if (ed > max_dec_s) max_dec_s = ed;
            if (ec > max_chk_s) max_chk_s = ec;
        }
        printf("       [gdn-0.8B-parity] HV=16 DK=128 DV=128 (4T): "
               "T=1 cos=%.8f max_y=%.3e max_S=%.3e | T=16 cos=%.8f max_y=%.3e max_S=%.3e\n",
               cos_dec, max_dec_y, max_dec_s, cos_chk, max_chk_y, max_chk_s);
        CHECK(cos_dec >= 0.99999 && max_dec_y < 1e-5f && max_dec_s < 1e-5f,
              "Qwen3.5-0.8B (16x128x128, 4T) L1D-tiled T=1 decode matches untiled FP32 ref (cos>=0.99999, max<1e-5)");
        CHECK(cos_chk >= 0.99999 && max_chk_y < 1e-5f && max_chk_s < 1e-5f,
              "Qwen3.5-0.8B (16x128x128, 4T) L1D-tiled T=16 prefill matches untiled FP32 ref (cos>=0.99999, max<1e-5)");

        /* Deterministic GDN Timing Microbenchmark: Untiled 1T vs L1D-Tiled 1T vs L1D-Tiled 4T */
        const uint32_t n_reps = 4u; /* 4 x 16 = 64 token-layers (3.5x a full 18L layer sweep) */
        const uint64_t t_u0 = q4_reflex_now_ns();
        for (uint32_t rep = 0u; rep < n_reps; rep++) {
            for (uint32_t t = 0u; t < T; t++) {
                ref_gdn_untiled_step_f32(S_ref, ch_ref,
                                         qkv + (size_t)t * cssm, z_in + (size_t)t * vdim,
                                         beta + (size_t)t * hv, alpha + (size_t)t * hv,
                                         cw, sa, dt, sn, y_ref + (size_t)t * vdim, th,
                                         hk, hv, dk, dv, ck, 1e-6f, false, false);
            }
        }
        const double ms_untiled = (double)(q4_reflex_now_ns() - t_u0) * 1e-6;

        const uint64_t t_t1_0 = q4_reflex_now_ns();
        for (uint32_t rep = 0u; rep < n_reps; rep++) {
            q4_rf_gdn_chunk_f32(NULL, S_dec, ch_dec, qkv, z_in, beta, alpha,
                                cw, sa, dt, sn, y_dec, th,
                                T, hk, hv, dk, dv, ck, 1e-6f, false, false);
        }
        const double ms_tiled_1t = (double)(q4_reflex_now_ns() - t_t1_0) * 1e-6;

        const uint64_t t_t4_0 = q4_reflex_now_ns();
        for (uint32_t rep = 0u; rep < n_reps; rep++) {
            q4_rf_gdn_chunk_f32(pool, S_chk, ch_chk, qkv, z_in, beta, alpha,
                                cw, sa, dt, sn, y_chk, th,
                                T, hk, hv, dk, dv, ck, 1e-6f, false, false);
        }
        const double ms_tiled_4t = (double)(q4_reflex_now_ns() - t_t4_0) * 1e-6;

        const uint64_t t_du_0 = q4_reflex_now_ns();
        for (uint32_t t = 0u; t < T; t++) {
            ref_gdn_untiled_step_f32(S_ref, ch_ref,
                                     qkv + (size_t)t * cssm, z_in + (size_t)t * vdim,
                                     beta + (size_t)t * hv, alpha + (size_t)t * hv,
                                     cw, sa, dt, sn, y_ref + (size_t)t * vdim, th,
                                     hk, hv, dk, dv, ck, 1e-6f, false, false);
        }
        const double ms_dec_untiled = (double)(q4_reflex_now_ns() - t_du_0) * 1e-6;

        const uint64_t t_dt1_0 = q4_reflex_now_ns();
        for (uint32_t t = 0u; t < T; t++) {
            q4_rf_gdn_chunk_f32(NULL, S_dec, ch_dec,
                                qkv + (size_t)t * cssm, z_in + (size_t)t * vdim,
                                beta + (size_t)t * hv, alpha + (size_t)t * hv,
                                cw, sa, dt, sn, y_dec + (size_t)t * vdim, th,
                                1u, hk, hv, dk, dv, ck, 1e-6f, false, false);
        }
        const double ms_dec_1t = (double)(q4_reflex_now_ns() - t_dt1_0) * 1e-6;

        const uint64_t t_d1_0 = q4_reflex_now_ns();
        for (uint32_t t = 0u; t < T; t++) {
            q4_rf_gdn_chunk_f32(pool, S_chk, ch_chk,
                                qkv + (size_t)t * cssm, z_in + (size_t)t * vdim,
                                beta + (size_t)t * hv, alpha + (size_t)t * hv,
                                cw, sa, dt, sn, y_chk + (size_t)t * vdim, th,
                                1u, hk, hv, dk, dv, ck, 1e-6f, false, false);
        }
        const double ms_dec_4t = (double)(q4_reflex_now_ns() - t_d1_0) * 1e-6;

        const double sp_1t  = (ms_tiled_1t > 1e-6) ? (ms_untiled / ms_tiled_1t) : 0.0;
        const double sp_4t  = (ms_tiled_4t > 1e-6) ? (ms_untiled / ms_tiled_4t) : 0.0;
        const double dsp_1t = (ms_dec_1t > 1e-6) ? (ms_dec_untiled / ms_dec_1t) : 0.0;
        const double dsp_4t = (ms_dec_4t > 1e-6) ? (ms_dec_untiled / ms_dec_4t) : 0.0;
        bool bench_finite = true;
        for (uint32_t i = 0u; i < T * vdim; i++) {
            if (!isfinite(y_dec[i]) || !isfinite(y_chk[i])) { bench_finite = false; break; }
        }
        printf("       [gdn-bench-prefill] 64 tok-layers (4x T=16, 16x128x128 FP32 S): "
               "untiled_1T=%.2fms | l1d_tiled_1T=%.2fms (%.2fx) | l1d_tiled_4T=%.2fms (%.2fx)\n",
               ms_untiled, ms_tiled_1t, sp_1t, ms_tiled_4t, sp_4t);
        printf("       [gdn-bench-decode]  16 tok-layers (16x T=1, 16x128x128 FP32 S): "
               "untiled_1T=%.2fms | l1d_tiled_1T=%.2fms (%.2fx) | l1d_tiled_4T=%.2fms (%.2fx)\n",
               ms_dec_untiled, ms_dec_1t, dsp_1t, ms_dec_4t, dsp_4t);
        CHECK(bench_finite && ms_untiled > 0.0 && ms_tiled_1t > 0.0 && ms_tiled_4t > 0.0 &&
              ms_dec_untiled > 0.0 && ms_dec_1t > 0.0 && ms_dec_4t > 0.0,
              "Deterministic GDN microbenchmark (16x128x128 FP32 S) finite & valid timings");

        q4_rf_tpool_destroy(pool);
        free(cw); free(sa); free(dt); free(sn); free(qkv); free(z_in); free(beta); free(alpha); free(th);
        free(S_ref); free(S_dec); free(S_chk); free(ch_ref); free(ch_dec); free(ch_chk);
        free(y_ref); free(y_dec); free(y_chk);
    }
}

/* =========================================================================
 * 4 & 5. Synthetic Q4RF v1 Hybrid Model Builder + FP64 Reference + Integrity
 * ========================================================================= */

typedef struct mock_tensor_entry {
    q4_rf_tensor_desc_t td;
    uint8_t            *bytes;
    float              *deq_f32; /* dequantized FP32 ground truth for FP64 ref */
} mock_tensor_entry_t;

typedef struct mock_q4rf_model {
    q4_rf_header_t      hdr;
    uint32_t            vmap[64];
    mock_tensor_entry_t entries[128];
    uint32_t            n_entries;
} mock_q4rf_model_t;

static void mock_model_free(mock_q4rf_model_t *m) {
    for (uint32_t i = 0u; i < m->n_entries; i++) {
        free(m->entries[i].bytes);
        free(m->entries[i].deq_f32);
    }
    memset(m, 0, sizeof(*m));
}

static void mock_add_tensor(mock_q4rf_model_t *m, uint32_t role, int32_t layer,
                            uint32_t qtype, uint32_t rows, uint32_t cols,
                            const float *src_f32, bool with_crc) {
    mock_tensor_entry_t *e = &m->entries[m->n_entries++];
    memset(e, 0, sizeof(*e));
    e->td.role_id   = role;
    e->td.layer_id  = layer;
    e->td.qtype     = qtype;
    e->td.rows      = rows;
    e->td.cols      = cols;
    e->td.byte_size = q4_rf_tensor_expected_bytes(qtype, rows, cols);
    e->bytes        = (uint8_t *)calloc(1u, (size_t)e->td.byte_size);
    e->deq_f32      = (float   *)calloc((size_t)rows * cols, sizeof(float));

    if (qtype == Q4_RF_QT_F32) {
        memcpy(e->bytes, src_f32, (size_t)e->td.byte_size);
    } else if (qtype == Q4_RF_QT_F16) {
        uint16_t *h16 = (uint16_t *)e->bytes;
        for (size_t i = 0u; i < (size_t)rows * cols; i++) h16[i] = q4_rf_f32_to_fp16(src_f32[i]);
    } else if (qtype == Q4_RF_QT_Q8_ROW) {
        (void)q4_rf_quantize_q8_row(src_f32, rows, cols, e->bytes);
    } else if (qtype == Q4_RF_QT_W4_G64) {
        (void)q4_rf_quantize_w4_g64(src_f32, rows, cols, e->bytes);
    } else if (qtype == Q4_RF_QT_Q4_0) {
        (void)q4_rf_quantize_q4_0(src_f32, rows, cols, e->bytes);
    }
    for (uint32_t r = 0u; r < rows; r++) {
        (void)q4_rf_dequantize_row(qtype, e->bytes, r, rows, cols, e->deq_f32 + (size_t)r * cols);
    }
    if (with_crc) {
        e->td.crc32 = q4_rf_crc32(0u, e->bytes, (size_t)e->td.byte_size);
    }
}

static const float *mock_find_deq(const mock_q4rf_model_t *m, uint32_t role, int32_t layer) {
    for (uint32_t i = 0u; i < m->n_entries; i++) {
        if (m->entries[i].td.role_id == role && m->entries[i].td.layer_id == layer) {
            return m->entries[i].deq_f32;
        }
    }
    return NULL;
}

static int build_and_write_mock_q4rf(const char *path, uint32_t body_qtype, mock_q4rf_model_t *m) {
    memset(m, 0, sizeof(*m));
    q4_rf_header_t *h = &m->hdr;
    h->magic              = Q4_RF_MAGIC;
    h->version            = Q4_RF_FMT_VERSION;
    h->header_bytes       = Q4_RF_HEADER_BYTES;
    h->flags              = Q4_RF_FLAG_GQA_GATED | Q4_RF_FLAG_GQA_QK_NORM |
                            Q4_RF_FLAG_PRUNED_VOCAB_MAP | Q4_RF_FLAG_HAS_PAYLOAD_SHA256;
    h->num_layers         = 4u; /* 3 GDN (0,1,2) + 1 GQA (3) — exact 3:1 Qwen3.5 ratio! */
    h->hidden_size        = 128u;
    h->intermediate_size  = 256u;
    h->vocab_size         = Q4_RF_QWEN35_08B_VOCAB; /* 248,320 canonical Qwen4 vocab */
    h->pruned_vocab_size  = 64u;
    h->max_context_len    = 128u;
    h->gqa_q_heads        = 4u;
    h->gqa_kv_heads       = 2u;
    h->gqa_head_dim       = 64u;
    h->rope_rot_dim       = 16u;
    h->rope_theta         = 10000000.0f;
    h->rms_norm_eps       = 1e-6f;
    h->gdn_k_heads        = 2u;
    h->gdn_v_heads        = 4u;
    h->gdn_k_dim          = 32u;
    h->gdn_v_dim          = 32u;
    h->gdn_conv_kernel    = 4u;
    h->full_attn_interval = 4u;
    h->gqa_layer_mask     = (1ULL << 3u);
    h->bos_token_id       = 151644;
    h->eos_token_id       = 248044;
    h->pad_token_id       = 151643;
    snprintf(h->arch_name,     sizeof(h->arch_name),     "qwen35-0.8b-reflex");
    snprintf(h->license_spdx,  sizeof(h->license_spdx),  "Apache-2.0");
    snprintf(h->quant_profile, sizeof(h->quant_profile),
             (body_qtype == Q4_RF_QT_F32)    ? "f32-ref"
           : (body_qtype == Q4_RF_QT_W4_G64) ? "w4g64-body-q8-head"
                                             : "q4_0-body-q8-head");

    /* Pruned 64-entry map referencing real canonical Qwen4 IDs up to 248,044 */
    m->vmap[0] = 151643u; /* pad */
    m->vmap[1] = 151644u; /* bos */
    m->vmap[2] = 248044u; /* eos */
    for (uint32_t i = 3u; i < 64u; i++) m->vmap[i] = i * 3137u;

    uint64_t rng = (body_qtype == Q4_RF_QT_W4_G64) ? 0xABCDEF0123456789ULL : 0x9988776655443322ULL;
    const uint32_t H = h->hidden_size, I = h->intermediate_size, PV = h->pruned_vocab_size;
    const uint32_t C_ssm = 2u * h->gdn_k_heads * h->gdn_k_dim + h->gdn_v_heads * h->gdn_v_dim;
    const uint32_t V_dim = h->gdn_v_heads * h->gdn_v_dim;
    const uint32_t NQ = h->gqa_q_heads, NKV = h->gqa_kv_heads, HD = h->gqa_head_dim;

    float *tmp = (float *)malloc((size_t)I * C_ssm * sizeof(float));
    if (!tmp) return -1;

    const uint32_t head_qt = (body_qtype == Q4_RF_QT_F32) ? Q4_RF_QT_F32 : Q4_RF_QT_Q8_ROW;
    const uint32_t emb_qt  = (body_qtype == Q4_RF_QT_F32) ? Q4_RF_QT_F32 : Q4_RF_QT_F16;

    /* Global tensors */
    for (uint32_t i = 0u; i < PV * H; i++) tmp[i] = t_rand_sym(&rng, 0.35f);
    mock_add_tensor(m, Q4_RF_ROLE_TOKEN_EMBD, -1, emb_qt, PV, H, tmp, true);

    for (uint32_t i = 0u; i < H; i++) tmp[i] = 0.9f + 0.2f * ((float)(i & 7u) / 7.0f);
    mock_add_tensor(m, Q4_RF_ROLE_OUTPUT_NORM, -1, Q4_RF_QT_F32, H, 1u, tmp, true);

    for (uint32_t i = 0u; i < PV * H; i++) tmp[i] = t_rand_sym(&rng, 0.30f);
    mock_add_tensor(m, Q4_RF_ROLE_LM_HEAD, -1, head_qt, PV, H, tmp, true);

    /* Per-layer tensors (layers 0,1,2 = GDN, layer 3 = GQA) with realistic 1/sqrt(fan_in) init */
    for (uint32_t l = 0u; l < h->num_layers; l++) {
        for (uint32_t i = 0u; i < H; i++) tmp[i] = 0.95f + 0.05f * sinf((float)(i + l));
        mock_add_tensor(m, Q4_RF_ROLE_ATTN_NORM, (int32_t)l, Q4_RF_QT_F32, H, 1u, tmp, false);
        mock_add_tensor(m, Q4_RF_ROLE_FFN_NORM,  (int32_t)l, Q4_RF_QT_F32, H, 1u, tmp, false);

        for (uint32_t i = 0u; i < I * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
        mock_add_tensor(m, Q4_RF_ROLE_FFN_GATE, (int32_t)l, body_qtype, I, H, tmp, false);
        for (uint32_t i = 0u; i < I * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
        mock_add_tensor(m, Q4_RF_ROLE_FFN_UP,   (int32_t)l, body_qtype, I, H, tmp, false);
        for (uint32_t i = 0u; i < H * I; i++) tmp[i] = t_rand_sym(&rng, 0.04f);
        mock_add_tensor(m, Q4_RF_ROLE_FFN_DOWN, (int32_t)l, body_qtype, H, I, tmp, false);

        if (l < 3u) {
            for (uint32_t i = 0u; i < C_ssm * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
            mock_add_tensor(m, Q4_RF_ROLE_GDN_QKV,   (int32_t)l, body_qtype, C_ssm, H, tmp, false);
            for (uint32_t i = 0u; i < V_dim * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
            mock_add_tensor(m, Q4_RF_ROLE_GDN_GATE,  (int32_t)l, body_qtype, V_dim, H, tmp, false);
            /* Q8_ROW promotion for ssm_beta / ssm_alpha (fraQtl recipe!) */
            for (uint32_t i = 0u; i < h->gdn_v_heads * H; i++) tmp[i] = t_rand_sym(&rng, 0.15f);
            mock_add_tensor(m, Q4_RF_ROLE_GDN_BETA,  (int32_t)l, head_qt, h->gdn_v_heads, H, tmp, false);
            for (uint32_t i = 0u; i < h->gdn_v_heads * H; i++) tmp[i] = t_rand_sym(&rng, 0.15f);
            mock_add_tensor(m, Q4_RF_ROLE_GDN_ALPHA, (int32_t)l, head_qt, h->gdn_v_heads, H, tmp, false);
            for (uint32_t i = 0u; i < C_ssm * h->gdn_conv_kernel; i++) tmp[i] = t_rand_sym(&rng, 0.25f);
            mock_add_tensor(m, Q4_RF_ROLE_GDN_CONV1D, (int32_t)l, Q4_RF_QT_F32, C_ssm, h->gdn_conv_kernel, tmp, false);
            for (uint32_t i = 0u; i < h->gdn_v_heads; i++) tmp[i] = -0.25f - 0.2f * (float)i;
            mock_add_tensor(m, Q4_RF_ROLE_GDN_SSM_A,   (int32_t)l, Q4_RF_QT_F32, h->gdn_v_heads, 1u, tmp, false);
            for (uint32_t i = 0u; i < h->gdn_v_heads; i++) tmp[i] = -0.5f + 0.2f * (float)i;
            mock_add_tensor(m, Q4_RF_ROLE_GDN_DT_BIAS, (int32_t)l, Q4_RF_QT_F32, h->gdn_v_heads, 1u, tmp, false);
            for (uint32_t i = 0u; i < h->gdn_v_dim; i++) tmp[i] = 0.85f + 0.01f * (float)i;
            mock_add_tensor(m, Q4_RF_ROLE_GDN_NORM,    (int32_t)l, Q4_RF_QT_F32, h->gdn_v_dim, 1u, tmp, false);
            for (uint32_t i = 0u; i < H * V_dim; i++) tmp[i] = t_rand_sym(&rng, 0.04f);
            mock_add_tensor(m, Q4_RF_ROLE_GDN_OUT,     (int32_t)l, body_qtype, H, V_dim, tmp, false);
        } else {
            for (uint32_t i = 0u; i < NQ * HD * 2u * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
            mock_add_tensor(m, Q4_RF_ROLE_GQA_Q, (int32_t)l, body_qtype, NQ * HD * 2u, H, tmp, false);
            for (uint32_t i = 0u; i < NKV * HD * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
            mock_add_tensor(m, Q4_RF_ROLE_GQA_K, (int32_t)l, body_qtype, NKV * HD, H, tmp, false);
            for (uint32_t i = 0u; i < NKV * HD * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
            mock_add_tensor(m, Q4_RF_ROLE_GQA_V, (int32_t)l, body_qtype, NKV * HD, H, tmp, false);
            for (uint32_t i = 0u; i < H * NQ * HD; i++) tmp[i] = t_rand_sym(&rng, 0.04f);
            mock_add_tensor(m, Q4_RF_ROLE_GQA_O, (int32_t)l, body_qtype, H, NQ * HD, tmp, false);
            for (uint32_t i = 0u; i < HD; i++) tmp[i] = 0.9f + 0.005f * (float)i;
            mock_add_tensor(m, Q4_RF_ROLE_GQA_Q_NORM, (int32_t)l, Q4_RF_QT_F32, HD, 1u, tmp, false);
            mock_add_tensor(m, Q4_RF_ROLE_GQA_K_NORM, (int32_t)l, Q4_RF_QT_F32, HD, 1u, tmp, false);
        }
    }
    free(tmp);

    /* Compute 64B-aligned file offsets & payload SHA-256 */
    h->tensor_count     = m->n_entries;
    h->tensor_table_off = Q4_RF_HEADER_BYTES;
    const uint64_t tbl_sz  = (uint64_t)h->tensor_count * sizeof(q4_rf_tensor_desc_t);
    h->vocab_map_off    = (h->tensor_table_off + tbl_sz + 63ULL) & ~63ULL;
    const uint64_t vmap_sz = (uint64_t)PV * 4ULL;
    h->data_off         = (h->vocab_map_off + vmap_sz + 63ULL) & ~63ULL;

    uint64_t cur = h->data_off;
    for (uint32_t i = 0u; i < m->n_entries; i++) {
        cur = (cur + 63ULL) & ~63ULL;
        m->entries[i].td.file_offset = cur;
        cur += m->entries[i].td.byte_size;
    }
    h->total_file_bytes = cur;

    uint8_t *file_img = (uint8_t *)calloc(1u, (size_t)h->total_file_bytes);
    if (!file_img) return -1;

    for (uint32_t i = 0u; i < m->n_entries; i++) {
        memcpy(file_img + m->entries[i].td.file_offset,
               m->entries[i].bytes, (size_t)m->entries[i].td.byte_size);
    }
    q4_rf_sha256_buf(file_img + h->data_off,
                     (size_t)(h->total_file_bytes - h->data_off),
                     h->payload_sha256, NULL);
    h->header_crc32 = q4_rf_crc32(0u, h, offsetof(q4_rf_header_t, header_crc32));

    memcpy(file_img, h, sizeof(*h));
    for (uint32_t i = 0u; i < m->n_entries; i++) {
        memcpy(file_img + h->tensor_table_off + (size_t)i * sizeof(q4_rf_tensor_desc_t),
               &m->entries[i].td, sizeof(q4_rf_tensor_desc_t));
    }
    memcpy(file_img + h->vocab_map_off, m->vmap, (size_t)vmap_sz);

    FILE *fp = fopen(path, "wb");
    if (!fp) { free(file_img); return -1; }
    const size_t nw = fwrite(file_img, 1u, (size_t)h->total_file_bytes, fp);
    fclose(fp);
    free(file_img);
    return (nw == (size_t)h->total_file_bytes) ? 0 : -1;
}

static void ref_rmsnorm64(const double *x, const float *g, double *y, uint32_t d, double eps) {
    double ssq = 0.0;
    for (uint32_t i = 0u; i < d; i++) ssq += x[i] * x[i];
    double inv = 1.0 / sqrt(ssq / (double)d + eps);
    for (uint32_t i = 0u; i < d; i++) y[i] = x[i] * inv * (double)g[i];
}

static void ref_matvec64(const float *W, const double *x, double *y,
                         uint32_t rows, uint32_t cols, bool accum) {
    for (uint32_t r = 0u; r < rows; r++) {
        double acc = accum ? y[r] : 0.0;
        const float *wr = W + (size_t)r * cols;
        for (uint32_t c = 0u; c < cols; c++) acc += (double)wr[c] * x[c];
        y[r] = acc;
    }
}

/* Independent FP64 ground-truth forward pass of the 4-layer hybrid model */
static void run_mock_fp64_ref(const mock_q4rf_model_t *m,
                              const int32_t *prompt_ids, uint32_t n_tok,
                              float *out_logits) {
    const q4_rf_header_t *h = &m->hdr;
    const uint32_t H = h->hidden_size, I = h->intermediate_size, PV = h->pruned_vocab_size;
    const uint32_t HK = h->gdn_k_heads, HV = h->gdn_v_heads, DK = h->gdn_k_dim, DV = h->gdn_v_dim;
    const uint32_t CK = h->gdn_conv_kernel, C_ssm = 2u * HK * DK + HV * DV, V_dim = HV * DV;
    const uint32_t NQ = h->gqa_q_heads, NKV = h->gqa_kv_heads, HD = h->gqa_head_dim;

    double *S_gdn[3], *ch_gdn[3];
    for (int l = 0; l < 3; l++) {
        S_gdn[l]  = (double *)calloc((size_t)HV * DK * DV, sizeof(double));
        ch_gdn[l] = (double *)calloc((size_t)C_ssm * (CK - 1u), sizeof(double));
    }
    double *kc = (double *)calloc((size_t)n_tok * NKV * HD, sizeof(double));
    double *vc = (double *)calloc((size_t)n_tok * NKV * HD, sizeof(double));

    double x[256], xn[256], qkv[512], z[256], beta[16], alpha[16], gdny[256];
    double gq[512], gk[256], gv[256], go[256], mg[256], mu[256], logits64[64];

    const float *emb = mock_find_deq(m, Q4_RF_ROLE_TOKEN_EMBD, -1);
    const float *on  = mock_find_deq(m, Q4_RF_ROLE_OUTPUT_NORM, -1);
    const float *lmh = mock_find_deq(m, Q4_RF_ROLE_LM_HEAD, -1);

    for (uint32_t t = 0u; t < n_tok; t++) {
        uint32_t row = 0u; /* pad fallback */
        for (uint32_t i = 0u; i < PV; i++) {
            if ((int32_t)m->vmap[i] == prompt_ids[t]) { row = i; break; }
        }
        for (uint32_t d = 0u; d < H; d++) x[d] = (double)emb[row * H + d];

        for (uint32_t l = 0u; l < h->num_layers; l++) {
            ref_rmsnorm64(x, mock_find_deq(m, Q4_RF_ROLE_ATTN_NORM, (int32_t)l), xn, H, 1e-6);
            if (l < 3u) {
                ref_matvec64(mock_find_deq(m, Q4_RF_ROLE_GDN_QKV,   (int32_t)l), xn, qkv,   C_ssm, H, false);
                ref_matvec64(mock_find_deq(m, Q4_RF_ROLE_GDN_GATE,  (int32_t)l), xn, z,     V_dim, H, false);
                ref_matvec64(mock_find_deq(m, Q4_RF_ROLE_GDN_BETA,  (int32_t)l), xn, beta,  HV,    H, false);
                ref_matvec64(mock_find_deq(m, Q4_RF_ROLE_GDN_ALPHA, (int32_t)l), xn, alpha, HV,    H, false);

                const float *cw_f = mock_find_deq(m, Q4_RF_ROLE_GDN_CONV1D,  (int32_t)l);
                const float *sa_f = mock_find_deq(m, Q4_RF_ROLE_GDN_SSM_A,   (int32_t)l);
                const float *dt_f = mock_find_deq(m, Q4_RF_ROLE_GDN_DT_BIAS, (int32_t)l);
                const float *sn_f = mock_find_deq(m, Q4_RF_ROLE_GDN_NORM,    (int32_t)l);
                double cw_d[512 * 4], sa_d[16], dt_d[16], sn_d[64];
                for (uint32_t i = 0u; i < C_ssm * CK; i++) cw_d[i] = cw_f[i];
                for (uint32_t i = 0u; i < HV; i++) { sa_d[i] = sa_f[i]; dt_d[i] = dt_f[i]; }
                for (uint32_t i = 0u; i < DV; i++) sn_d[i] = sn_f[i];

                ref_gdn_step_f64(S_gdn[l], ch_gdn[l], qkv, z, beta, alpha, cw_d, sa_d, dt_d, sn_d,
                                 gdny, HK, HV, DK, DV, CK, 1e-6, false, false);
                ref_matvec64(mock_find_deq(m, Q4_RF_ROLE_GDN_OUT, (int32_t)l), gdny, x, H, V_dim, true);
            } else {
                ref_matvec64(mock_find_deq(m, Q4_RF_ROLE_GQA_Q, (int32_t)l), xn, gq, NQ * HD * 2u, H, false);
                ref_matvec64(mock_find_deq(m, Q4_RF_ROLE_GQA_K, (int32_t)l), xn, gk, NKV * HD, H, false);
                ref_matvec64(mock_find_deq(m, Q4_RF_ROLE_GQA_V, (int32_t)l), xn, gv, NKV * HD, H, false);

                const float *qn = mock_find_deq(m, Q4_RF_ROLE_GQA_Q_NORM, (int32_t)l);
                const float *kn = mock_find_deq(m, Q4_RF_ROLE_GQA_K_NORM, (int32_t)l);
                for (uint32_t qh = 0u; qh < NQ; qh++) {
                    double *qv = gq + qh * (2u * HD);
                    ref_rmsnorm64(qv, qn, qv, HD, 1e-6);
                    for (uint32_t p = 0u; p < h->rope_rot_dim / 2u; p++) {
                        double ang = (double)t * pow((double)h->rope_theta, -2.0 * (double)p / (double)h->rope_rot_dim);
                        double c = cos(ang), s = sin(ang), a = qv[p], b = qv[p + h->rope_rot_dim / 2u];
                        qv[p] = a * c - b * s; qv[p + h->rope_rot_dim / 2u] = a * s + b * c;
                    }
                }
                for (uint32_t kh = 0u; kh < NKV; kh++) {
                    double *kv = gk + kh * HD;
                    ref_rmsnorm64(kv, kn, kv, HD, 1e-6);
                    for (uint32_t p = 0u; p < h->rope_rot_dim / 2u; p++) {
                        double ang = (double)t * pow((double)h->rope_theta, -2.0 * (double)p / (double)h->rope_rot_dim);
                        double c = cos(ang), s = sin(ang), a = kv[p], b = kv[p + h->rope_rot_dim / 2u];
                        kv[p] = a * c - b * s; kv[p + h->rope_rot_dim / 2u] = a * s + b * c;
                    }
                }
                memcpy(kc + (size_t)t * NKV * HD, gk, (size_t)NKV * HD * sizeof(double));
                memcpy(vc + (size_t)t * NKV * HD, gv, (size_t)NKV * HD * sizeof(double));

                const double scale = 1.0 / sqrt((double)HD);
                for (uint32_t qh = 0u; qh < NQ; qh++) {
                    const uint32_t kh = qh / (NQ / NKV);
                    const double *qv = gq + qh * (2u * HD);
                    const double *gt = qv + HD;
                    double sc[128], ms = -1e30;
                    for (uint32_t j = 0u; j <= t; j++) {
                        double dot = 0.0;
                        const double *kj = kc + ((size_t)j * NKV + kh) * HD;
                        for (uint32_t d = 0u; d < HD; d++) dot += qv[d] * kj[d];
                        sc[j] = dot * scale;
                        if (sc[j] > ms) ms = sc[j];
                    }
                    double se = 0.0;
                    for (uint32_t j = 0u; j <= t; j++) { sc[j] = exp(sc[j] - ms); se += sc[j]; }
                    double *ov = go + qh * HD;
                    memset(ov, 0, (size_t)HD * sizeof(double));
                    for (uint32_t j = 0u; j <= t; j++) {
                        const double p = sc[j] / se;
                        const double *vj = vc + ((size_t)j * NKV + kh) * HD;
                        for (uint32_t d = 0u; d < HD; d++) ov[d] += p * vj[d];
                    }
                    for (uint32_t d = 0u; d < HD; d++) ov[d] *= ref_sigmoid64(gt[d]);
                }
                ref_matvec64(mock_find_deq(m, Q4_RF_ROLE_GQA_O, (int32_t)l), go, x, H, NQ * HD, true);
            }

            ref_rmsnorm64(x, mock_find_deq(m, Q4_RF_ROLE_FFN_NORM, (int32_t)l), xn, H, 1e-6);
            ref_matvec64(mock_find_deq(m, Q4_RF_ROLE_FFN_GATE, (int32_t)l), xn, mg, I, H, false);
            ref_matvec64(mock_find_deq(m, Q4_RF_ROLE_FFN_UP,   (int32_t)l), xn, mu, I, H, false);
            for (uint32_t i = 0u; i < I; i++) mg[i] = ref_silu64(mg[i]) * mu[i];
            ref_matvec64(mock_find_deq(m, Q4_RF_ROLE_FFN_DOWN, (int32_t)l), mg, x, H, I, true);
        }
    }

    ref_rmsnorm64(x, on, xn, H, 1e-6);
    ref_matvec64(lmh, xn, logits64, PV, H, false);
    for (uint32_t i = 0u; i < PV; i++) out_logits[i] = (float)logits64[i];

    for (int l = 0; l < 3; l++) { free(S_gdn[l]); free(ch_gdn[l]); }
    free(kc); free(vc);
}

static void test_multi_slot_cancel_tps_cap_and_router(q4_reflex_engine_t *eng);

static void test_q4rf_integrity_hybrid_parity_zeromalloc_and_pacer(void) {
    printf("[test] 4-7. Q4RF integrity, 4L GDN+GQA parity (W4_G64 & Q4_0), 0-malloc decode & bus pacer...\n");

    char p_w4[256], p_q40[256], p_f32[256], p_bad[256];
    snprintf(p_w4,  sizeof(p_w4),  "/tmp/q4rf_w4g64_%ld.q4rf", (long)getpid());
    snprintf(p_q40, sizeof(p_q40), "/tmp/q4rf_q4_0_%ld.q4rf",  (long)getpid());
    snprintf(p_f32, sizeof(p_f32), "/tmp/q4rf_f32_%ld.q4rf",   (long)getpid());
    snprintf(p_bad, sizeof(p_bad), "/tmp/q4rf_bad_%ld.q4rf",   (long)getpid());

    mock_q4rf_model_t mw4, mq40, mf32;
    CHECK(build_and_write_mock_q4rf(p_w4,  Q4_RF_QT_W4_G64, &mw4)  == 0 &&
          build_and_write_mock_q4rf(p_q40, Q4_RF_QT_Q4_0,   &mq40) == 0 &&
          build_and_write_mock_q4rf(p_f32, Q4_RF_QT_F32,    &mf32) == 0,
          "build & write W4_G64, Q4_0 and F32 hybrid 4L Q4RF v1 containers");

    /* 4. Fail-closed integrity tests on tampered copies of p_w4 */
    {
        FILE *fp = fopen(p_w4, "rb");
        fseek(fp, 0, SEEK_END);
        size_t fsz = (size_t)ftell(fp);
        rewind(fp);
        uint8_t *orig = (uint8_t *)malloc(fsz);
        const size_t nr = fread(orig, 1u, fsz, fp);
        fclose(fp);
        CHECK(nr == fsz, "read mock Q4RF file for tamper tests");

        uint8_t *mut = (uint8_t *)malloc(fsz);
        q4_reflex_engine_t *eb = NULL;
        char err[256];

        /* 4a. Bad magic */
        memcpy(mut, orig, fsz);
        mut[0] ^= 0xFFu;
        fp = fopen(p_bad, "wb"); fwrite(mut, 1u, fsz, fp); fclose(fp);
        int rc_mag = q4_reflex_open(p_bad, NULL, &eb, err, sizeof(err));

        /* 4b. Header CRC32 tamper (flip num_layers byte without recomputing CRC32) */
        memcpy(mut, orig, fsz);
        mut[16] ^= 0x01u;
        fp = fopen(p_bad, "wb"); fwrite(mut, 1u, fsz, fp); fclose(fp);
        int rc_crc = q4_reflex_open(p_bad, NULL, &eb, err, sizeof(err));

        /* 4c. Payload 1-bit flip -> HW/SW SHA-256 rejection */
        memcpy(mut, orig, fsz);
        mut[mw4.hdr.data_off + 17u] ^= 0x01u;
        fp = fopen(p_bad, "wb"); fwrite(mut, 1u, fsz, fp); fclose(fp);
        int rc_sha = q4_reflex_open(p_bad, NULL, &eb, err, sizeof(err));

        /* 4d. Truncated file */
        fp = fopen(p_bad, "wb"); fwrite(orig, 1u, fsz - 128u, fp); fclose(fp);
        int rc_trc = q4_reflex_open(p_bad, NULL, &eb, err, sizeof(err));

        /* 4e. Tensor table OOB offset (with valid header CRC32 & SHA-256!) */
        memcpy(mut, orig, fsz);
        q4_rf_tensor_desc_t bad_td;
        memcpy(&bad_td, mut + mw4.hdr.tensor_table_off, sizeof(bad_td));
        bad_td.file_offset = mw4.hdr.total_file_bytes + 64ULL;
        memcpy(mut + mw4.hdr.tensor_table_off, &bad_td, sizeof(bad_td));
        fp = fopen(p_bad, "wb"); fwrite(mut, 1u, fsz, fp); fclose(fp);
        int rc_oob = q4_reflex_open(p_bad, NULL, &eb, err, sizeof(err));

        /* Extreme dimensions (4 GiB vocab_size + 32-bit HK*DK wrap) with VALID header CRC32 (#136) */
        memcpy(mut, orig, fsz);
        q4_rf_header_t bad_dim;
        memcpy(&bad_dim, mut, sizeof(bad_dim));
        bad_dim.vocab_size  = 0x40000000u;
        bad_dim.gdn_k_heads = 0x10000000u;
        bad_dim.gdn_v_heads = 0x10000000u;
        bad_dim.header_crc32 = q4_rf_crc32(0u, &bad_dim, offsetof(q4_rf_header_t, header_crc32));
        memcpy(mut, &bad_dim, sizeof(bad_dim));
        fp = fopen(p_bad, "wb"); fwrite(mut, 1u, fsz, fp); fclose(fp);
        int rc_dim = q4_reflex_open(p_bad, NULL, &eb, err, sizeof(err));

        CHECK(rc_mag == Q4_RF_ERR_FORMAT && rc_crc == Q4_RF_ERR_CRC32 &&
              rc_sha == Q4_RF_ERR_SHA256 && rc_trc == Q4_RF_ERR_FORMAT &&
              rc_oob == Q4_RF_ERR_FORMAT && rc_dim == Q4_RF_ERR_FORMAT && eb == NULL,
              "Q4RF fail-closed integrity guards (bad magic, header CRC32, payload SHA-256, trunc, OOB, extreme dims)");
        free(orig); free(mut);
        unlink(p_bad);
    }

    /* 5. Hybrid 4L GDN+GQA numerical parity vs FP64 reference (F32, W4_G64 and Q4_0!) */
    const int32_t prompt[6] = { 151644, 3 * 3137, 7 * 3137, 99999, 15 * 3137, 31 * 3137 }; /* includes OOV 99999! */
    const char *paths[3]    = { p_w4, p_q40, p_f32 };
    const mock_q4rf_model_t *models[3] = { &mw4, &mq40, &mf32 };

    for (int mi = 0; mi < 3; mi++) {
        q4_reflex_cfg_t cfg;
        q4_reflex_cfg_default(&cfg);
        cfg.num_threads   = 4u;
        cfg.verify_sha256 = true;
        cfg.kv_fp16       = false; /* FP32 KV for strict numerical parity check */

        q4_reflex_engine_t *eng = NULL;
        char err[256] = {0};
        int orc = q4_reflex_open(paths[mi], &cfg, &eng, err, sizeof(err));
        CHECK(orc == Q4_RF_OK && eng != NULL,
              (mi == 0) ? "open W4_G64 Q4RF hybrid 4L model"
            : (mi == 1) ? "open Q4_0 Q4RF hybrid 4L model"
                        : "open F32 Q4RF hybrid 4L model");
        if (!eng) continue;

        float ref_logits[64], prefill_logits[64], step_logits[64];
        run_mock_fp64_ref(models[mi], prompt, 6u, ref_logits);

        int prc = q4_reflex_prefill(eng, prompt, 6u, prefill_logits, 64u);
        double cos_ref = cosine_sim_f32(prefill_logits, ref_logits, 64u);
        uint32_t best_ref = 0u, best_got = 0u;
        for (uint32_t i = 1u; i < 64u; i++) {
            if (ref_logits[i]     > ref_logits[best_ref])     best_ref = i;
            if (prefill_logits[i] > prefill_logits[best_got]) best_got = i;
        }

        /* Reset & run token-by-token via q4_reflex_step -> verify prefill == decode parity */
        q4_reflex_reset(eng);
        int32_t next_tok = -1;
        int src = Q4_RF_OK;
        for (uint32_t t = 0u; t < 6u && src == Q4_RF_OK; t++) {
            src = q4_reflex_step(eng, prompt[t], NULL, step_logits, 64u, &next_tok);
        }
        double cos_ps = cosine_sim_f32(prefill_logits, step_logits, 64u);
        const bool vocab_map_ok = (
            q4_reflex_pruned_to_canonical(eng, best_got) == next_tok &&
            q4_reflex_canonical_to_pruned(eng, next_tok) == (int32_t)best_got &&
            q4_reflex_canonical_to_pruned(eng, 99999) == -1
        );

        const double min_cos = (mi == 2) ? 0.999999 : 0.999;
        CHECK(prc == Q4_RF_OK && src == Q4_RF_OK &&
              cos_ref >= min_cos && best_ref == best_got &&
              cos_ps >= 0.9999 && vocab_map_ok,
              (mi == 0)
                  ? "W4_G64 4L GDN+GQA W4A8 parity vs FP64 (cos>=0.999, exact top-1), prefill==step & 64->248K vocab map"
            : (mi == 1)
                  ? "Q4_0   4L GDN+GQA W4A8 parity vs FP64 (cos>=0.999, exact top-1), prefill==step & 64->248K vocab map"
                  : "F32    4L GDN+GQA exact parity vs FP64 (cos>=0.999999, exact top-1), prefill==step");

        if (mi == 0) {
            /* 6. Strictly ZERO-MALLOC decode across 16 consecutive steps */
            q4_reflex_reset(eng);
            int32_t tok = 151644;
            /* Warmup 1 step so glibc/pthread lazy state is settled */
            (void)q4_reflex_step(eng, tok, NULL, NULL, 0u, &tok);
#if defined(RF_HAVE_MALLINFO2)
            struct mallinfo2 mi_before = mallinfo2();
#endif
            bool step_ok = true;
            for (int k = 0; k < 16; k++) {
                if (q4_reflex_step(eng, tok, NULL, NULL, 0u, &tok) != Q4_RF_OK) {
                    step_ok = false;
                    break;
                }
            }
#if defined(RF_HAVE_MALLINFO2)
            struct mallinfo2 mi_after = mallinfo2();
            const bool zero_heap_delta = (mi_after.uordblks == mi_before.uordblks &&
                                          mi_after.hblkhd   == mi_before.hblkhd);
#else
            const bool zero_heap_delta = true;
#endif
            q4_reflex_stats_t st_zm;
            q4_reflex_get_stats(eng, &st_zm);
            CHECK(step_ok && zero_heap_delta && st_zm.decode_alloc_count == 0ULL &&
                  st_zm.sha256_verified && st_zm.decode_tokens == 17u,
                  "Zero-malloc decode verified (0 heap delta across 16 consecutive q4_reflex_step calls)");

            /* 7. LPDDR5X Bus-Contention Token Pacer timing enforcement & mid-core affinity */
            CHECK(q4_reflex_set_bus_pace(eng, -5.0f) == Q4_RF_ERR_ARG &&
                  q4_reflex_set_bus_pace(eng, NAN)   == Q4_RF_ERR_ARG,
                  "Bus pacer rejects negative/NaN rates fail-closed");

            q4_reflex_reset(eng);
            (void)q4_reflex_set_bus_pace(eng, 0.0f);
            uint64_t tf0 = q4_reflex_now_ns();
            int32_t tk = 151644;
            for (int k = 0; k < 5; k++) (void)q4_reflex_step(eng, tk, NULL, NULL, 0u, &tk);
            double unthrottled_ms = (double)(q4_reflex_now_ns() - tf0) * 1e-6;
            q4_reflex_stats_t st_fast;
            q4_reflex_get_stats(eng, &st_fast);

            /* Enable 40 tok/s cap (25 ms/token -> 5 tokens >= 100 ms wall, ~125 ms nominal) */
            q4_reflex_reset(eng);
            CHECK(q4_reflex_set_bus_pace(eng, 40.0f) == Q4_RF_OK &&
                  fabsf(q4_reflex_get_bus_pace(eng) - 40.0f) < 1e-5f,
                  "Set LPDDR5X bus pacer to 40.0 tok/s");
            uint64_t tp0 = q4_reflex_now_ns();
            tk = 151644;
            for (int k = 0; k < 5; k++) (void)q4_reflex_step(eng, tk, NULL, NULL, 0u, &tk);
            double paced_ms = (double)(q4_reflex_now_ns() - tp0) * 1e-6;
            q4_reflex_stats_t st_paced;
            q4_reflex_get_stats(eng, &st_paced);

            /* Dynamically unthrottle back to 0.0f and verify immediate full speed */
            (void)q4_reflex_set_bus_pace(eng, 0.0f);
            uint64_t tu0 = q4_reflex_now_ns();
            for (int k = 0; k < 5; k++) (void)q4_reflex_step(eng, tk, NULL, NULL, 0u, &tk);
            double resumed_ms = (double)(q4_reflex_now_ns() - tu0) * 1e-6;

            uint64_t aff = 0ULL;
            int arc = q4_reflex_set_core_affinity(eng, Q4_RF_DEFAULT_MID_CORE_MASK, &aff);
            char *json = q4_reflex_format_stats_json(eng);
            const bool json_ok = (json != NULL &&
                                  strstr(json, "\"decode_allocs\":0") != NULL &&
                                  strstr(json, "\"sha256_ok\":true") != NULL);
            free(json);

            /* Also test q4_reflex_generate with deterministic top-k/top-p sampling */
            q4_reflex_reset(eng);
            q4_reflex_sample_cfg_t scfg;
            q4_reflex_sample_cfg_default(&scfg);
            scfg.temperature = 0.8f;
            scfg.top_k       = 8u;
            scfg.top_p       = 0.9f;
            scfg.seed        = 42ULL;
            int32_t g1[8], g2[8];
            uint32_t ng1 = 0u, ng2 = 0u;
            int gr1 = q4_reflex_generate(eng, prompt, 4u, 8u, &scfg, NULL, NULL, g1, &ng1);
            q4_reflex_reset(eng);
            int gr2 = q4_reflex_generate(eng, prompt, 4u, 8u, &scfg, NULL, NULL, g2, &ng2);
            bool det_ok = (gr1 == Q4_RF_OK && gr2 == Q4_RF_OK && ng1 > 0u && ng1 == ng2 &&
                           memcmp(g1, g2, (size_t)ng1 * sizeof(int32_t)) == 0);

            CHECK(st_fast.paced_sleep_ms == 0.0 && unthrottled_ms < 50.0 &&
                  paced_ms >= 95.0 && st_paced.paced_sleep_ms >= 50.0 &&
                  st_paced.decode_tok_s <= 50.0 && resumed_ms < 50.0 &&
                  arc == Q4_RF_OK && aff != 0ULL && json_ok && det_ok,
                  "LPDDR5X bus pacer timing enforcement, dynamic unthrottle, mid-core affinity & deterministic sampling");

            test_multi_slot_cancel_tps_cap_and_router(eng);
        }

        q4_reflex_close(eng);
    }

    mock_model_free(&mw4);
    mock_model_free(&mq40);
    mock_model_free(&mf32);
    unlink(p_w4);
    unlink(p_q40);
    unlink(p_f32);
}

/* =========================================================================
 * 8-10. Multi-Slot State Pool, Dynamic TPS Cap, < 1ms Atomic Cancel & JSON Router
 * ========================================================================= */

typedef struct test_layer_cancel_ctx {
    q4_reflex_engine_t *eng;
    uint32_t            cancel_at_layer;
    uint32_t            layers_seen;
    uint64_t            cancel_ts_ns;
    bool                armed;
} test_layer_cancel_ctx_t;

static void test_layer_cancel_cb(uint32_t layer_idx, uint32_t num_layers, void *user) {
    (void)num_layers;
    test_layer_cancel_ctx_t *ctx = (test_layer_cancel_ctx_t *)user;
    if (!ctx || !ctx->armed) return;
    ctx->layers_seen++;
    if (layer_idx == ctx->cancel_at_layer) {
        ctx->cancel_ts_ns = q4_reflex_now_ns();
        q4_reflex_cancel(ctx->eng);
    }
}

typedef struct test_async_cancel_arg {
    q4_reflex_engine_t *eng;
    uint64_t            delay_ns;
    uint64_t            cancel_ts_ns;
} test_async_cancel_arg_t;

static void *test_async_cancel_thread(void *arg) {
    test_async_cancel_arg_t *a = (test_async_cancel_arg_t *)arg;
    q4_reflex_sleep_ns(a->delay_ns);
    a->cancel_ts_ns = q4_reflex_now_ns();
    q4_reflex_cancel(a->eng);
    return NULL;
}

static void test_multi_slot_cancel_tps_cap_and_router(q4_reflex_engine_t *eng) {
    printf("[test] 8. Multi-slot state pool (1..4 slots, <0.05ms switch, bit-exact interleaving, 0 malloc)...\n");

    q4_reflex_reset(eng);
    (void)q4_reflex_set_tps_cap(eng, 0.0f);

    /* 8a. Lifecycle, capacity cap = 4, fail-closed bounds, slot reuse & active fallback */
    CHECK(q4_reflex_slot_count(eng) == 1u && q4_reflex_slot_active(eng) == 0 &&
          q4_reflex_slot_destroy(eng, 0) == Q4_RF_ERR_ARG,
          "Default slot 0 resident at open; sole remaining slot protected from destroy");

    int32_t s1 = -1, s2 = -1, s3 = -1, s4 = -1;
    int c1 = q4_reflex_slot_create(eng, &s1);
    int c2 = q4_reflex_slot_create(eng, &s2);
    int c3 = q4_reflex_slot_create(eng, &s3);
    int c4 = q4_reflex_slot_create(eng, &s4);
    CHECK(c1 == Q4_RF_OK && s1 == 1 && c2 == Q4_RF_OK && s2 == 2 &&
          c3 == Q4_RF_OK && s3 == 3 && c4 == Q4_RF_ERR_FULL && s4 == -1 &&
          q4_reflex_slot_count(eng) == 4u &&
          q4_reflex_slot_select(eng, -1) == Q4_RF_ERR_ARG &&
          q4_reflex_slot_select(eng, 4)  == Q4_RF_ERR_ARG &&
          q4_reflex_slot_reset(eng, 99)  == Q4_RF_ERR_ARG,
          "Create up to 4 hot resident slots; reject 5th slot (Q4_RF_ERR_FULL) and invalid IDs");

    /* Destroy Slot 2 -> reuse Slot 2; select & destroy Slot 3 -> fallback active to Slot 0 */
    int d2 = q4_reflex_slot_destroy(eng, 2);
    int bad_sel = q4_reflex_slot_select(eng, 2);
    int32_t s2_re = -1;
    int c2_re = q4_reflex_slot_create(eng, &s2_re);
    int sel3 = q4_reflex_slot_select(eng, 3);
    int d3 = q4_reflex_slot_destroy(eng, 3);
    int32_t fallback_active = q4_reflex_slot_active(eng);
    int32_t s3_re = -1;
    int c3_re = q4_reflex_slot_create(eng, &s3_re);
    CHECK(d2 == Q4_RF_OK && bad_sel == Q4_RF_ERR_ARG &&
          c2_re == Q4_RF_OK && s2_re == 2 &&
          sel3 == Q4_RF_OK && d3 == Q4_RF_OK && fallback_active == 0 &&
          c3_re == Q4_RF_OK && s3_re == 3 && q4_reflex_slot_count(eng) == 4u,
          "Slot destroy/reuse & active-slot fallback to slot 0 work cleanly");

    /* 8b. Capture isolated reference outputs for 4 distinct conversations */
    const int32_t seqs[4][4] = {
        { 151644,  1 * 3137,  5 * 3137,  9 * 3137 },
        { 151644,  2 * 3137, 11 * 3137, 23 * 3137 },
        { 151644,  4 * 3137, 19 * 3137, 37 * 3137 },
        { 151644,  8 * 3137, 29 * 3137, 51 * 3137 }
    };
    int32_t ref_toks[4][4];
    float   ref_logits[4][64];
    bool    ref_ok = true;

    (void)q4_reflex_slot_select(eng, 0);
    for (int s = 0; s < 4; s++) {
        (void)q4_reflex_slot_reset(eng, 0);
        if (q4_reflex_prefill(eng, seqs[s], 4u, NULL, 0u) != Q4_RF_OK) ref_ok = false;
        int32_t tok = seqs[s][3];
        for (int k = 0; k < 4; k++) {
            float *out_l = (k == 3) ? ref_logits[s] : NULL;
            if (q4_reflex_step(eng, tok, NULL, out_l, out_l ? 64u : 0u, &tok) != Q4_RF_OK) {
                ref_ok = false;
            }
            ref_toks[s][k] = tok;
        }
    }

    /* 8c. Run all 4 slots INTERLEAVED (switching every token), verify bit-exact parity,
     *     < 0.05 ms switch latency, and strictly 0 mallocs! */
    for (int s = 0; s < 4; s++) (void)q4_reflex_slot_reset(eng, s);
    (void)q4_reflex_slot_select(eng, 0);

    /* Measure 1000 slot switches for strict < 0.05 ms latency check */
    uint64_t sw_max_ns = 0ULL;
    const uint64_t sw_t0 = q4_reflex_now_ns();
    for (int i = 0; i < 1000; i++) {
        const uint64_t a = q4_reflex_now_ns();
        (void)q4_reflex_slot_select(eng, i & 3);
        const uint64_t dt = q4_reflex_now_ns() - a;
        if (dt > sw_max_ns) sw_max_ns = dt;
    }
    const double sw_avg_ms = (double)(q4_reflex_now_ns() - sw_t0) * 1e-6 / 1000.0;

    int32_t got_toks[4][4];
    float   got_logits[4][64];
    int32_t cur_tok[4] = { seqs[0][3], seqs[1][3], seqs[2][3], seqs[3][3] };

#if defined(RF_HAVE_MALLINFO2)
    struct mallinfo2 mi_ms0 = mallinfo2();
#endif
    bool interleave_ok = true;
    for (int s = 0; s < 4; s++) {
        if (q4_reflex_slot_select(eng, s) != Q4_RF_OK ||
            q4_reflex_prefill(eng, seqs[s], 4u, NULL, 0u) != Q4_RF_OK) {
            interleave_ok = false;
        }
    }
    for (int k = 0; k < 4; k++) {
        for (int s = 0; s < 4; s++) {
            float *out_l = (k == 3) ? got_logits[s] : NULL;
            if (q4_reflex_slot_select(eng, s) != Q4_RF_OK ||
                q4_reflex_step(eng, cur_tok[s], NULL, out_l, out_l ? 64u : 0u, &cur_tok[s]) != Q4_RF_OK) {
                interleave_ok = false;
            }
            got_toks[s][k] = cur_tok[s];
        }
    }
#if defined(RF_HAVE_MALLINFO2)
    struct mallinfo2 mi_ms1 = mallinfo2();
    const bool ms_zero_heap = (mi_ms1.uordblks == mi_ms0.uordblks &&
                               mi_ms1.hblkhd   == mi_ms0.hblkhd);
#else
    const bool ms_zero_heap = true;
#endif

    bool bit_exact = true;
    for (int s = 0; s < 4; s++) {
        if (memcmp(ref_toks[s], got_toks[s], sizeof(ref_toks[s])) != 0) bit_exact = false;
        if (memcmp(ref_logits[s], got_logits[s], sizeof(ref_logits[s])) != 0) bit_exact = false;
    }

    /* Resetting only Slot 1 must leave Slots 0, 2, 3 untouched at pos == 8 */
    (void)q4_reflex_slot_reset(eng, 1);
    q4_reflex_slot_t info0, info1, info2, info3;
    (void)q4_reflex_slot_get_info(eng, 0, &info0);
    (void)q4_reflex_slot_get_info(eng, 1, &info1);
    (void)q4_reflex_slot_get_info(eng, 2, &info2);
    (void)q4_reflex_slot_get_info(eng, 3, &info3);
    q4_reflex_stats_t st_ms;
    q4_reflex_get_stats(eng, &st_ms);
    printf("       [multi-slot] 4 slots bit-exact=%d, avg_switch=%.6f ms (max=%.4f ms), live_slots=%u, state_bytes=%llu\n",
           bit_exact ? 1 : 0, sw_avg_ms, (double)sw_max_ns * 1e-6,
           st_ms.live_slots, (unsigned long long)st_ms.state_alloc_bytes);

    CHECK(ref_ok && interleave_ok && bit_exact && ms_zero_heap &&
          st_ms.decode_alloc_count == 0ULL && sw_avg_ms < 0.05 &&
          info0.pos == 8u && info1.pos == 0u && info2.pos == 8u && info3.pos == 8u &&
          info0.state_bytes > 0ULL && st_ms.slot_switches >= 1000ULL,
          "4-slot interleaved decode is bit-exact vs isolated runs, <0.05ms switch, isolated reset, 0 mallocs");

    /* 9. Dynamic q4_reflex_set_tps_cap live pacing & < 1 ms atomic per-layer / sleep cancel */
    printf("[test] 9. Dynamic q4_reflex_set_tps_cap (20 -> 12 -> 0) & <1ms atomic mid-layer/sleep cancel...\n");
    CHECK(q4_reflex_set_tps_cap(eng, -1.0f) == Q4_RF_ERR_ARG &&
          q4_reflex_set_tps_cap(eng, NAN)   == Q4_RF_ERR_ARG,
          "q4_reflex_set_tps_cap rejects negative/NaN rates fail-closed");

    (void)q4_reflex_slot_select(eng, 0);
    q4_reflex_reset(eng);
    CHECK(q4_reflex_set_tps_cap(eng, 20.0f) == Q4_RF_OK &&
          fabsf(q4_reflex_get_tps_cap(eng) - 20.0f) < 1e-5f &&
          fabsf(q4_reflex_get_bus_pace(eng) - 20.0f) < 1e-5f,
          "q4_reflex_set_tps_cap(20.0) synchronizes live LPDDR5X pacer cap");

    int32_t tcap = 151644;
    const uint64_t tc0 = q4_reflex_now_ns();
    for (int k = 0; k < 3; k++) (void)q4_reflex_step(eng, tcap, NULL, NULL, 0u, &tcap);
    const double ms_20tps = (double)(q4_reflex_now_ns() - tc0) * 1e-6;

    /* Live downshift to 12 tok/s (Adreno VAE coexistence tier: ~83.3 ms/tok) */
    (void)q4_reflex_set_tps_cap(eng, 12.0f);
    const uint64_t tc1 = q4_reflex_now_ns();
    for (int k = 0; k < 2; k++) (void)q4_reflex_step(eng, tcap, NULL, NULL, 0u, &tcap);
    const double ms_12tps = (double)(q4_reflex_now_ns() - tc1) * 1e-6;

    /* Live restore to unthrottled 0.0f */
    (void)q4_reflex_set_tps_cap(eng, 0.0f);
    const uint64_t tc2 = q4_reflex_now_ns();
    for (int k = 0; k < 4; k++) (void)q4_reflex_step(eng, tcap, NULL, NULL, 0u, &tcap);
    const double ms_0tps = (double)(q4_reflex_now_ns() - tc2) * 1e-6;

    q4_reflex_stats_t st_cap;
    q4_reflex_get_stats(eng, &st_cap);
    CHECK(ms_20tps >= 120.0 && ms_12tps >= 140.0 && ms_0tps < 50.0 &&
          st_cap.paced_sleep_ms >= 200.0 && st_cap.bus_pace_max_tok_s == 0.0f,
          "Dynamic q4_reflex_set_tps_cap enforces 20 tok/s -> 12 tok/s -> 0 unthrottled live");

    /* 9b. Per-layer lock-free atomic cancel (< 1 ms mid-forward abort) */
    q4_reflex_reset(eng);
    CHECK(q4_reflex_prefill(eng, seqs[0], 2u, NULL, 0u) == Q4_RF_OK,
          "Prefill 2 tokens cleanly before mid-layer cancel test");

    test_layer_cancel_ctx_t lctx;
    memset(&lctx, 0, sizeof(lctx));
    lctx.eng             = eng;
    lctx.cancel_at_layer = 1u; /* abort at layer 1 of 4 -> layers 2 & 3 MUST NOT execute */
    lctx.armed           = true;
    q4_reflex_set_layer_cb(eng, test_layer_cancel_cb, &lctx);

    int32_t aborted_tok = -99;
    int rc_mid = q4_reflex_step(eng, 151644, NULL, NULL, 0u, &aborted_tok);
    const double mid_abort_ms = (double)(q4_reflex_now_ns() - lctx.cancel_ts_ns) * 1e-6;
    q4_reflex_set_layer_cb(eng, NULL, NULL);

    q4_reflex_stats_t st_can;
    q4_reflex_get_stats(eng, &st_can);
    const bool was_canceled = q4_reflex_is_canceled(eng);
    q4_reflex_clear_cancel(eng);
    const bool now_cleared = !q4_reflex_is_canceled(eng);
    printf("       [cancel] mid-layer abort rc=%d layers_seen=%u/4 pos=%u abort_latency=%.4f ms\n",
           rc_mid, lctx.layers_seen, st_can.pos, mid_abort_ms);

    CHECK(rc_mid == Q4_RF_ERR_CANCEL && lctx.layers_seen == 2u &&
          st_can.pos == 2u && mid_abort_ms < 1.0 &&
          was_canceled && now_cleared && st_can.cancel_aborts >= 1ULL,
          "Lock-free atomic cancel aborts mid-layer in <1ms without advancing pos");

    /* 9c. Async thread cancel waking an in-flight 5 tok/s (200 ms) paced sleep immediately */
    q4_reflex_reset(eng);
    (void)q4_reflex_set_tps_cap(eng, 5.0f); /* 200 ms target interval */
    test_async_cancel_arg_t ac_arg = { eng, 15000000ULL, 0ULL }; /* cancel after 15 ms */
    pthread_t ac_thr;
    const int pt_rc = pthread_create(&ac_thr, NULL, test_async_cancel_thread, &ac_arg);
    const uint64_t ts_sleep0 = q4_reflex_now_ns();
    int rc_slp = q4_reflex_step(eng, 151644, NULL, NULL, 0u, NULL);
    const uint64_t ts_sleep1 = q4_reflex_now_ns();
    if (pt_rc == 0) pthread_join(ac_thr, NULL);
    const double sleep_wall_ms = (double)(ts_sleep1 - ts_sleep0) * 1e-6;
    const double sleep_wake_ms = (ac_arg.cancel_ts_ns > 0ULL && ts_sleep1 >= ac_arg.cancel_ts_ns)
                               ? (double)(ts_sleep1 - ac_arg.cancel_ts_ns) * 1e-6 : 999.0;
    (void)q4_reflex_set_tps_cap(eng, 0.0f);
    q4_reflex_clear_cancel(eng);
    printf("       [cancel] paced-sleep abort rc=%d wall=%.2f ms (vs 200ms cap) wake=%.3f ms\n",
           rc_slp, sleep_wall_ms, sleep_wake_ms);

    CHECK(pt_rc == 0 && rc_slp == Q4_RF_ERR_CANCEL &&
          sleep_wall_ms < 80.0 && sleep_wake_ms < 10.0,
          "Atomic cancel interrupts 200ms paced sleep cleanly via <=0.5ms slices");

    /* 10. Zero-Alloc Fast Intent/Tool Router JSON Mode */
    printf("[test] 10. Zero-alloc fast intent/tool JSON router (4x3 schema + live Slot 3 + 0 mallocs)...\n");

    const int32_t route_toks[Q4_RF_ROUTE_COUNT]   = { 3 * 3137, 4 * 3137, 5 * 3137, 6 * 3137 };
    const int32_t handle_toks[Q4_RF_HANDLE_COUNT] = { 7 * 3137, 8 * 3137, 9 * 3137 };
    const int32_t dup_route[Q4_RF_ROUTE_COUNT]    = { 3 * 3137, 3 * 3137, 5 * 3137, 6 * 3137 };

    q4_rf_json_router_t r_bad;
    CHECK(q4_reflex_router_init(&r_bad, dup_route, handle_toks, false) == Q4_RF_ERR_ARG,
          "Router init rejects duplicate candidate token IDs fail-closed");

    /* 10a. Exhaustive 4 routes x 3 handles constrained masking & strict JSON verification */
    bool matrix_ok = true;
    for (int ri = 0; ri < Q4_RF_ROUTE_COUNT; ri++) {
        for (int hi = 0; hi < Q4_RF_HANDLE_COUNT; hi++) {
            q4_rf_json_router_t r;
            if (q4_reflex_router_init(&r, route_toks, handle_toks, false) != Q4_RF_OK) {
                matrix_ok = false;
                continue;
            }
            float lbuf[64];
            for (int v = 0; v < 64; v++) lbuf[v] = 50.0f; /* giant forbidden distractor logits! */
            lbuf[3] = 1.0f; lbuf[4] = 1.0f; lbuf[5] = 1.0f; lbuf[6] = 1.0f;
            lbuf[3 + ri] = 5.5f;

            if (q4_reflex_router_mask_logits(eng, &r, lbuf, 64u) != Q4_RF_OK) matrix_ok = false;
            if (lbuf[0] > -1e20f || lbuf[63] > -1e20f) matrix_ok = false;

            int32_t picked_r = -1;
            if (q4_reflex_router_step_logits(eng, &r, lbuf, 64u, &picked_r) != Q4_RF_OK ||
                picked_r != route_toks[ri]) {
                matrix_ok = false;
            }

            for (int v = 0; v < 64; v++) lbuf[v] = 80.0f;
            lbuf[7] = 0.5f; lbuf[8] = 0.5f; lbuf[9] = 0.5f;
            lbuf[7 + hi] = 4.5f;
            if (q4_reflex_router_mask_logits(eng, &r, lbuf, 64u) != Q4_RF_OK) matrix_ok = false;
            if (lbuf[3] > -1e20f || lbuf[63] > -1e20f) matrix_ok = false;

            int32_t picked_h = -1;
            if (q4_reflex_router_step_logits(eng, &r, lbuf, 64u, &picked_h) != Q4_RF_OK ||
                picked_h != handle_toks[hi]) {
                matrix_ok = false;
            }

            char jbuf[Q4_RF_ROUTE_JSON_MIN_CAP];
            q4_rf_route_t  vr = Q4_RF_ROUTE_TIER0;
            q4_rf_handle_t vh = Q4_RF_HANDLE_NONE;
            if (q4_reflex_router_format_json(&r, jbuf, sizeof(jbuf)) != Q4_RF_OK ||
                q4_reflex_router_validate_json(jbuf, &vr, &vh) != Q4_RF_OK ||
                (int)vr != ri || (int)vh != hi) {
                matrix_ok = false;
            }
        }
    }

    /* Validate rejection of malformed/injected JSON strings */
    const bool bad_json_rejected = (
        q4_reflex_router_validate_json("", NULL, NULL) == Q4_RF_ERR_FORMAT &&
        q4_reflex_router_validate_json("{\"route\":\"evil\",\"handle\":\"none\"}", NULL, NULL) == Q4_RF_ERR_FORMAT &&
        q4_reflex_router_validate_json("{\"route\":\"mcp\",\"handle\":\"@root\"}", NULL, NULL) == Q4_RF_ERR_FORMAT &&
        q4_reflex_router_validate_json("{\"route\":\"tier0\",\"handle\":\"none\"} ", NULL, NULL) == Q4_RF_ERR_FORMAT
    );
    CHECK(matrix_ok && bad_json_rejected,
          "Zero-alloc JSON router constrains all 4x3 (route, handle) pairs & rejects malformed JSON");

    /* 10b. Live end-to-end q4_reflex_route_intent on Slot 3 (Fast Intent Router) with 0 mallocs */
    (void)q4_reflex_slot_select(eng, 3);
    (void)q4_reflex_slot_reset(eng, 3);
    q4_rf_route_result_t r_warm;
    (void)q4_reflex_route_intent(eng, seqs[3], 4u, route_toks, handle_toks, false, &r_warm);

    (void)q4_reflex_slot_reset(eng, 3);
#if defined(RF_HAVE_MALLINFO2)
    struct mallinfo2 mi_rt0 = mallinfo2();
#endif
    q4_rf_route_result_t r_free, r_local;
    int rc_rf = q4_reflex_route_intent(eng, seqs[3], 4u, route_toks, handle_toks, false, &r_free);
    (void)q4_reflex_slot_reset(eng, 3);
    int rc_rl = q4_reflex_route_intent(eng, seqs[0], 4u, route_toks, handle_toks, true, &r_local);
#if defined(RF_HAVE_MALLINFO2)
    struct mallinfo2 mi_rt1 = mallinfo2();
    const bool rt_zero_heap = (mi_rt1.uordblks == mi_rt0.uordblks &&
                               mi_rt1.hblkhd   == mi_rt0.hblkhd);
#else
    const bool rt_zero_heap = true;
#endif

    q4_rf_route_t  vr1 = Q4_RF_ROUTE_TIER0, vr2 = Q4_RF_ROUTE_TIER0;
    q4_rf_handle_t vh1 = Q4_RF_HANDLE_NONE, vh2 = Q4_RF_HANDLE_NONE;
    const bool v1_ok = (q4_reflex_router_validate_json(r_free.json,  &vr1, &vh1) == Q4_RF_OK &&
                        vr1 == r_free.route && vh1 == r_free.handle);
    const bool v2_ok = (q4_reflex_router_validate_json(r_local.json, &vr2, &vh2) == Q4_RF_OK &&
                        vr2 == r_local.route && vh2 == r_local.handle &&
                        (r_local.route == Q4_RF_ROUTE_MCP || r_local.handle == Q4_RF_HANDLE_NONE));

    char *stats_json = q4_reflex_format_stats_json(eng);
    const bool stats_fields_ok = (stats_json != NULL &&
                                  strstr(stats_json, "\"active_slot\":3") != NULL &&
                                  strstr(stats_json, "\"live_slots\":4")  != NULL &&
                                  strstr(stats_json, "\"slot_switches\":") != NULL &&
                                  strstr(stats_json, "\"cancel_aborts\":") != NULL);
    free(stats_json);

    q4_reflex_stats_t st_rt;
    q4_reflex_get_stats(eng, &st_rt);
    printf("       [router] json=%s (%.3f ms, p_r=%.3f, p_h=%.3f) local=%s (%.3f ms) zero_heap=%d\n",
           r_free.json, r_free.elapsed_ms, r_free.route_prob, r_free.handle_prob,
           r_local.json, r_local.elapsed_ms, rt_zero_heap ? 1 : 0);

    CHECK(rc_rf == Q4_RF_OK && rc_rl == Q4_RF_OK && v1_ok && v2_ok &&
          r_free.route_prob > 0.0f && r_free.route_prob <= 1.0001f &&
          r_free.elapsed_ms < 250.0 && rt_zero_heap && st_rt.decode_alloc_count == 0ULL &&
          stats_fields_ok,
          "Live Slot-3 q4_reflex_route_intent emits valid JSON with 0 mallocs & telemetry");

    /* Cleanly release extra slots back down to Slot 0 */
    CHECK(q4_reflex_slot_destroy(eng, 3) == Q4_RF_OK &&
          q4_reflex_slot_destroy(eng, 2) == Q4_RF_OK &&
          q4_reflex_slot_destroy(eng, 1) == Q4_RF_OK &&
          q4_reflex_slot_count(eng) == 1u && q4_reflex_slot_active(eng) == 0,
          "Destroy extra slots 3..1 cleanly returning to Slot 0");
}

static void test_live_q4rf_smoke_if_present(void) {
    const char *path = getenv("Q4_REFLEX_TEST_MODEL");
    if (!path || !path[0]) {
        printf("[test] 11. Live .q4rf smoke test skipped (set Q4_REFLEX_TEST_MODEL=<path.q4rf> to enable)\n");
        return;
    }
    printf("[test] 11. Live .q4rf multi-slot/pacing/router smoke test (%s)...\n", path);
    q4_reflex_cfg_t cfg;
    q4_reflex_cfg_default(&cfg);
    cfg.num_threads = 4u;
    cfg.max_context_len = 256u;
    cfg.verify_sha256 = true;
    q4_reflex_engine_t *eng = NULL;
    char err[256] = {0};
    int rc = q4_reflex_open(path, &cfg, &eng, err, sizeof(err));
    CHECK(rc == Q4_RF_OK && eng != NULL, "Open live .q4rf model with SHA-256 verification");
    if (!eng) return;

    int32_t s1 = -1;
    CHECK(q4_reflex_slot_create(eng, &s1) == Q4_RF_OK && s1 == 1 &&
          q4_reflex_slot_select(eng, s1) == Q4_RF_OK,
          "Live .q4rf multi-slot create & select");
    int32_t tok = 1;
    int src = q4_reflex_step(eng, tok, NULL, NULL, 0u, &tok);
    q4_reflex_stats_t st;
    q4_reflex_get_stats(eng, &st);
    CHECK(src == Q4_RF_OK && st.sha256_verified && st.decode_alloc_count == 0ULL,
          "Live .q4rf single-token decode zero-malloc smoke pass");
    q4_reflex_close(eng);
}

/* =========================================================================
 * 12. Issue #127 & #83: Cold-Start Multithreaded CRC32 (TSan), Misaligned
 *     Q8_ROW Scale (UBSan), Backend Clamp & Caller Affinity Preservation
 * ========================================================================= */

typedef struct crc_worker_arg {
    const uint8_t *buf;
    size_t         len;
    uint32_t       expected_vec;
    uint32_t       out_buf_crc;
    bool           ok;
} crc_worker_arg_t;

static void *crc_worker_thread(void *p) {
    crc_worker_arg_t *a = (crc_worker_arg_t *)p;
    bool ok = true;
    uint32_t ref_buf = 0u;
    for (int i = 0; i < 200; i++) {
        uint32_t c1 = q4_rf_crc32(0u, "123456789", 9u);
        uint32_t c2 = q4_rf_crc32(0u, a->buf, a->len);
        if (c1 != a->expected_vec) ok = false;
        if (i == 0) ref_buf = c2;
        else if (c2 != ref_buf) ok = false;
    }
    a->out_buf_crc = ref_buf;
    a->ok          = ok;
    return NULL;
}

static void test_crc32_multithreaded_tsan(void) {
    printf("[test] 12. Cold-start 8-thread concurrent q4_rf_crc32() (TSan pthread_once check)...\n");
    uint8_t buf[2048];
    for (size_t i = 0u; i < sizeof(buf); i++) buf[i] = (uint8_t)((i * 131u + 7u) & 0xFFu);

    pthread_t ths[8];
    crc_worker_arg_t args[8];
    for (int i = 0; i < 8; i++) {
        args[i].buf          = buf;
        args[i].len          = sizeof(buf);
        args[i].expected_vec = 0xCBF43926u;
        args[i].out_buf_crc  = 0u;
        args[i].ok           = false;
        CHECK(pthread_create(&ths[i], NULL, crc_worker_thread, &args[i]) == 0,
              "spawn CRC32 concurrency worker");
    }
    bool all_ok = true;
    for (int i = 0; i < 8; i++) {
        (void)pthread_join(ths[i], NULL);
        if (!args[i].ok || args[i].out_buf_crc != args[0].out_buf_crc) all_ok = false;
    }
    CHECK(all_ok, "8-thread concurrent cold-start q4_rf_crc32() race-free & identical");
}

static void test_q8_misaligned_backend_clamp_and_caller_affinity(void) {
    printf("[test] 13. UBSan Q8_ROW misaligned scales (rows=3,cols=5), backend clamp & caller affinity...\n");

    /* 13a. Q8_ROW with rows=3, cols=5 -> scale offset = 15 (misaligned mod 4 == 3!) */
    {
        const uint32_t N = 3u, K = 5u;
        const float W_f32[3 * 5] = {
             0.50f, -1.25f,  0.75f, -0.25f,  1.00f,
            -0.80f,  0.40f,  1.60f, -0.20f,  0.10f,
             0.33f, -0.66f,  0.99f,  0.11f, -0.44f
        };
        const size_t wb = (size_t)q4_rf_tensor_expected_bytes(Q4_RF_QT_Q8_ROW, N, K);
        uint8_t *W_q = (uint8_t *)malloc(wb);
        float    W_dq[3 * 5];
        CHECK(wb == 15u + 12u && W_q != NULL, "Q8_ROW (3x5) byte size = 27B (unaligned scale offset 15)");
        int qrc = q4_rf_quantize_q8_row(W_f32, N, K, W_q);
        bool dq_ok = (qrc == Q4_RF_OK);
        for (uint32_t r = 0u; r < N; r++) {
            if (q4_rf_dequantize_row(Q4_RF_QT_Q8_ROW, W_q, r, N, K, W_dq + r * K) != Q4_RF_OK) {
                dq_ok = false;
            }
        }

        const float X[3 * 5] = {
            1.0f, -0.5f, 0.25f, 0.75f, -1.0f,
            0.2f,  0.8f, -0.4f, 0.6f,  0.3f,
           -0.9f,  0.1f,  0.5f, -0.7f, 0.4f
        };
        float Y1[3] = { 0.0f }, Y3[9] = { 0.0f };
        /* Deliberately pass Q4_RF_BACKEND_ARM64_I8MM to verify backend clamping (#83) */
        int r1 = q4_rf_linear(NULL, Q4_RF_BACKEND_ARM64_I8MM, NULL, X, Q4_RF_QT_Q8_ROW, W_q, Y1, 1u, N, K, false);
        int r3 = q4_rf_linear(NULL, Q4_RF_BACKEND_ARM64_I8MM, NULL, X, Q4_RF_QT_Q8_ROW, W_q, Y3, 3u, N, K, false);

        bool math_ok = (r1 == Q4_RF_OK && r3 == Q4_RF_OK);
        for (uint32_t m = 0u; m < 3u; m++) {
            for (uint32_t n = 0u; n < N; n++) {
                float ref = 0.0f;
                for (uint32_t k = 0u; k < K; k++) ref += X[m * K + k] * W_dq[n * K + k];
                if (fabsf(Y3[m * N + n] - ref) > 0.05f) math_ok = false;
                if (m == 0u && fabsf(Y1[n] - ref) > 0.05f) math_ok = false;
            }
        }
        CHECK(dq_ok && math_ok,
              "Q8_ROW rows=3,cols=5 misaligned float scales UBSan-clean & clamped backend parity");
        free(W_q);
    }

    /* 13b. Caller thread CPU affinity must NOT be hijacked by tpool_create or tpool_set_affinity */
#if defined(__linux__)
    {
        cpu_set_t orig;
        CPU_ZERO(&orig);
        bool aff_ok = true;
        if (sched_getaffinity(0, sizeof(orig), &orig) == 0) {
            int c0 = -1, c1 = -1;
            for (int c = 0; c < 64 && c < CPU_SETSIZE; c++) {
                if (CPU_ISSET(c, &orig)) {
                    if (c0 < 0) c0 = c;
                    else if (c1 < 0) { c1 = c; break; }
                }
            }
            if (c0 >= 0 && c1 >= 0) {
                cpu_set_t pin_caller, after_create, after_set;
                CPU_ZERO(&pin_caller);
                CPU_SET(c0, &pin_caller);
                if (sched_setaffinity(0, sizeof(pin_caller), &pin_caller) == 0) {
                    uint64_t applied = 0ULL;
                    q4_rf_tpool_t *tp = q4_rf_tpool_create(2u, (1ULL << (uint32_t)c1), &applied);
                    CPU_ZERO(&after_create);
                    (void)sched_getaffinity(0, sizeof(after_create), &after_create);
                    if (!tp || !CPU_EQUAL(&pin_caller, &after_create)) aff_ok = false;

                    if (tp) {
                        uint64_t applied2 = 0ULL;
                        (void)q4_rf_tpool_set_affinity(tp, (1ULL << (uint32_t)c1), &applied2);
                        CPU_ZERO(&after_set);
                        (void)sched_getaffinity(0, sizeof(after_set), &after_set);
                        if (!CPU_EQUAL(&pin_caller, &after_set)) aff_ok = false;
                        q4_rf_tpool_destroy(tp);
                    }
                    (void)sched_setaffinity(0, sizeof(orig), &orig);
                }
            } else {
                uint64_t applied = 0ULL;
                q4_rf_tpool_t *tp = q4_rf_tpool_create(2u, Q4_RF_DEFAULT_MID_CORE_MASK, &applied);
                cpu_set_t after_create;
                CPU_ZERO(&after_create);
                (void)sched_getaffinity(0, sizeof(after_create), &after_create);
                if (!tp || !CPU_EQUAL(&orig, &after_create)) aff_ok = false;
                q4_rf_tpool_destroy(tp);
            }
        }
        CHECK(aff_ok, "Caller thread CPU affinity unchanged after q4_rf_tpool_create/set_affinity/destroy");
    }
#endif
}

/* =========================================================================
 * 14. Issue #108 & #96/#87: Full-Range top_k/top_p, step(seed), Cancel GDN
 *     Desync Guard, route_intent Isolation, <|im_end|> (248046) & Loop Guard
 * ========================================================================= */

/* Build a compact 2-layer (1 GDN + 1 GQA) synthetic Q4RF v1 model with custom vocab size & weights */
typedef struct tiny_q4rf_spec {
    uint32_t vocab_pv;         /* e.g. 200 or 16 */
    int32_t  eos_id;           /* e.g. 248044 */
    bool     zero_trunk;       /* true => residual identity trunk (for exact deterministic token tests) */
    int      det_mode;         /* 0=random, 1=always emit vmap[3] (<|im_end|>), 2=always emit vmap[4], 3=2-cycle vmap[4]<->vmap[5] */
} tiny_q4rf_spec_t;

static int write_tiny_custom_q4rf(const char *path, const tiny_q4rf_spec_t *spec, uint32_t *out_vmap) {
    const uint32_t PV = spec->vocab_pv;
    const uint32_t H = 64u, I = 64u, HK = 2u, HV = 2u, DK = 16u, DV = 16u, CK = 4u;
    const uint32_t C_ssm = 2u * HK * DK + HV * DV;
    const uint32_t V_dim = HV * DV;
    const uint32_t NQ = 2u, NKV = 1u, HD = 32u;

    q4_rf_header_t h;
    memset(&h, 0, sizeof(h));
    h.magic              = Q4_RF_MAGIC;
    h.version            = Q4_RF_FMT_VERSION;
    h.header_bytes       = Q4_RF_HEADER_BYTES;
    h.flags              = Q4_RF_FLAG_PRUNED_VOCAB_MAP | Q4_RF_FLAG_HAS_PAYLOAD_SHA256;
    h.num_layers         = 2u; /* L0 = GDN, L1 = GQA */
    h.hidden_size        = H;
    h.intermediate_size  = I;
    h.vocab_size         = Q4_RF_QWEN35_08B_VOCAB;
    h.pruned_vocab_size  = PV;
    h.max_context_len    = 128u;
    h.gqa_q_heads        = NQ;
    h.gqa_kv_heads       = NKV;
    h.gqa_head_dim       = HD;
    h.rope_rot_dim       = 16u;
    h.rope_theta         = 10000000.0f;
    h.rms_norm_eps       = 1e-6f;
    h.gdn_k_heads        = HK;
    h.gdn_v_heads        = HV;
    h.gdn_k_dim          = DK;
    h.gdn_v_dim          = DV;
    h.gdn_conv_kernel    = CK;
    h.full_attn_interval = 2u;
    h.gqa_layer_mask     = (1ULL << 1u);
    h.bos_token_id       = 151644;
    h.eos_token_id       = spec->eos_id;
    h.pad_token_id       = 151643;
    snprintf(h.arch_name,     sizeof(h.arch_name),     "qwen35-tiny-test");
    snprintf(h.license_spdx,  sizeof(h.license_spdx),  "Apache-2.0");
    snprintf(h.quant_profile, sizeof(h.quant_profile), "f32-test");

    uint32_t *vmap = (uint32_t *)calloc(PV, sizeof(uint32_t));
    if (!vmap) return -1;
    vmap[0] = 151643u; /* pad */
    vmap[1] = 151644u; /* bos */
    vmap[2] = 248044u; /* <|endoftext|> */
    vmap[3] = 248046u; /* <|im_end|> */
    for (uint32_t i = 4u; i < PV; i++) vmap[i] = 1000u + i * 7u;
    if (out_vmap) memcpy(out_vmap, vmap, (size_t)PV * sizeof(uint32_t));

    q4_rf_tensor_desc_t tds[64];
    uint8_t *blobs[64];
    uint32_t nt = 0u;
    memset(tds, 0, sizeof(tds));
    memset(blobs, 0, sizeof(blobs));

    float *tmp = (float *)calloc((size_t)(PV > C_ssm ? PV : C_ssm) * (size_t)H * 2u, sizeof(float));
    if (!tmp) { free(vmap); return -1; }
    uint64_t rng = 0x7766554433221100ULL;

    #define ADD_F32(ROLE, LAYER, ROWS, COLS, FILL_EXPR) do {                          \
        q4_rf_tensor_desc_t *td = &tds[nt];                                           \
        td->role_id   = (ROLE);                                                       \
        td->layer_id  = (LAYER);                                                      \
        td->qtype     = Q4_RF_QT_F32;                                                 \
        td->rows      = (ROWS);                                                       \
        td->cols      = (COLS);                                                       \
        td->byte_size = q4_rf_tensor_expected_bytes(Q4_RF_QT_F32, (ROWS), (COLS));    \
        memset(tmp, 0, (size_t)td->byte_size);                                        \
        FILL_EXPR;                                                                    \
        blobs[nt] = (uint8_t *)malloc((size_t)td->byte_size);                         \
        memcpy(blobs[nt], tmp, (size_t)td->byte_size);                                \
        nt++;                                                                         \
    } while (0)

    /* Global embeddings */
    ADD_F32(Q4_RF_ROLE_TOKEN_EMBD, -1, PV, H, {
        if (spec->det_mode == 1 || spec->det_mode == 2) {
            for (uint32_t r = 0u; r < PV; r++) tmp[(size_t)r * H + 0u] = 1.0f;
        } else if (spec->det_mode == 3) {
            /* Token 4 embeds to +e0, Token 5 (and prompt bos) embeds to -e0 */
            for (uint32_t r = 0u; r < PV; r++) tmp[(size_t)r * H + 0u] = (r == 4u) ? 1.0f : -1.0f;
        } else {
            for (uint32_t i = 0u; i < PV * H; i++) tmp[i] = t_rand_sym(&rng, 0.35f);
        }
    });

    ADD_F32(Q4_RF_ROLE_OUTPUT_NORM, -1, H, 1u, {
        for (uint32_t i = 0u; i < H; i++) tmp[i] = 1.0f;
    });

    ADD_F32(Q4_RF_ROLE_LM_HEAD, -1, PV, H, {
        if (spec->det_mode == 1) {
            /* Row 3 (<|im_end|> = 248046) dominates strongly */
            for (uint32_t r = 0u; r < PV; r++) tmp[(size_t)r * H + 0u] = (r == 3u) ? 5.0f : 0.0f;
        } else if (spec->det_mode == 2) {
            /* Row 4 dominates strongly, Row 5 second-highest (for repeat_penalty break test) */
            for (uint32_t r = 0u; r < PV; r++) {
                tmp[(size_t)r * H + 0u] = (r == 4u) ? 2.0f : (r == 5u) ? 1.0f : 0.0f;
            }
        } else if (spec->det_mode == 3) {
            /* +e0 (from token 4) -> picks token 5; -e0 (from token 5/bos) -> picks token 4! */
            tmp[(size_t)5u * H + 0u] =  5.0f;
            tmp[(size_t)4u * H + 0u] = -5.0f;
        } else {
            for (uint32_t i = 0u; i < PV * H; i++) tmp[i] = t_rand_sym(&rng, 0.35f);
        }
    });

    for (uint32_t l = 0u; l < 2u; l++) {
        ADD_F32(Q4_RF_ROLE_ATTN_NORM, (int32_t)l, H, 1u, {
            for (uint32_t i = 0u; i < H; i++) tmp[i] = 1.0f;
        });
        ADD_F32(Q4_RF_ROLE_FFN_NORM, (int32_t)l, H, 1u, {
            for (uint32_t i = 0u; i < H; i++) tmp[i] = 1.0f;
        });
        ADD_F32(Q4_RF_ROLE_FFN_GATE, (int32_t)l, I, H, {
            if (!spec->zero_trunk) for (uint32_t i = 0u; i < I * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
        });
        ADD_F32(Q4_RF_ROLE_FFN_UP, (int32_t)l, I, H, {
            if (!spec->zero_trunk) for (uint32_t i = 0u; i < I * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
        });
        ADD_F32(Q4_RF_ROLE_FFN_DOWN, (int32_t)l, H, I, {
            if (!spec->zero_trunk) for (uint32_t i = 0u; i < H * I; i++) tmp[i] = t_rand_sym(&rng, 0.05f);
        });

        if (l == 0u) {
            ADD_F32(Q4_RF_ROLE_GDN_QKV, (int32_t)l, C_ssm, H, {
                if (!spec->zero_trunk) for (uint32_t i = 0u; i < C_ssm * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
            });
            ADD_F32(Q4_RF_ROLE_GDN_GATE, (int32_t)l, V_dim, H, {
                if (!spec->zero_trunk) for (uint32_t i = 0u; i < V_dim * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
            });
            ADD_F32(Q4_RF_ROLE_GDN_BETA, (int32_t)l, HV, H, {
                if (!spec->zero_trunk) for (uint32_t i = 0u; i < HV * H; i++) tmp[i] = t_rand_sym(&rng, 0.1f);
            });
            ADD_F32(Q4_RF_ROLE_GDN_ALPHA, (int32_t)l, HV, H, {
                if (!spec->zero_trunk) for (uint32_t i = 0u; i < HV * H; i++) tmp[i] = t_rand_sym(&rng, 0.1f);
            });
            ADD_F32(Q4_RF_ROLE_GDN_CONV1D, (int32_t)l, C_ssm, CK, {
                if (!spec->zero_trunk) for (uint32_t i = 0u; i < C_ssm * CK; i++) tmp[i] = t_rand_sym(&rng, 0.2f);
            });
            ADD_F32(Q4_RF_ROLE_GDN_SSM_A, (int32_t)l, HV, 1u, {
                for (uint32_t i = 0u; i < HV; i++) tmp[i] = -0.3f;
            });
            ADD_F32(Q4_RF_ROLE_GDN_DT_BIAS, (int32_t)l, HV, 1u, {
                for (uint32_t i = 0u; i < HV; i++) tmp[i] = -0.5f;
            });
            ADD_F32(Q4_RF_ROLE_GDN_NORM, (int32_t)l, DV, 1u, {
                for (uint32_t i = 0u; i < DV; i++) tmp[i] = 1.0f;
            });
            ADD_F32(Q4_RF_ROLE_GDN_OUT, (int32_t)l, H, V_dim, {
                if (!spec->zero_trunk) for (uint32_t i = 0u; i < H * V_dim; i++) tmp[i] = t_rand_sym(&rng, 0.05f);
            });
        } else {
            ADD_F32(Q4_RF_ROLE_GQA_Q, (int32_t)l, NQ * HD, H, {
                if (!spec->zero_trunk) for (uint32_t i = 0u; i < NQ * HD * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
            });
            ADD_F32(Q4_RF_ROLE_GQA_K, (int32_t)l, NKV * HD, H, {
                if (!spec->zero_trunk) for (uint32_t i = 0u; i < NKV * HD * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
            });
            ADD_F32(Q4_RF_ROLE_GQA_V, (int32_t)l, NKV * HD, H, {
                if (!spec->zero_trunk) for (uint32_t i = 0u; i < NKV * HD * H; i++) tmp[i] = t_rand_sym(&rng, 0.08f);
            });
            ADD_F32(Q4_RF_ROLE_GQA_O, (int32_t)l, H, NQ * HD, {
                if (!spec->zero_trunk) for (uint32_t i = 0u; i < H * NQ * HD; i++) tmp[i] = t_rand_sym(&rng, 0.05f);
            });
        }
    }
    #undef ADD_F32

    h.tensor_count     = nt;
    h.tensor_table_off = Q4_RF_HEADER_BYTES;
    const uint64_t tbl_sz  = (uint64_t)nt * sizeof(q4_rf_tensor_desc_t);
    h.vocab_map_off    = (h.tensor_table_off + tbl_sz + 63ULL) & ~63ULL;
    const uint64_t vmap_sz = (uint64_t)PV * 4ULL;
    h.data_off         = (h.vocab_map_off + vmap_sz + 63ULL) & ~63ULL;

    uint64_t cur = h.data_off;
    for (uint32_t i = 0u; i < nt; i++) {
        cur = (cur + 63ULL) & ~63ULL;
        tds[i].file_offset = cur;
        cur += tds[i].byte_size;
    }
    h.total_file_bytes = cur;

    uint8_t *img = (uint8_t *)calloc(1u, (size_t)h.total_file_bytes);
    if (!img) {
        for (uint32_t i = 0u; i < nt; i++) free(blobs[i]);
        free(tmp); free(vmap);
        return -1;
    }
    for (uint32_t i = 0u; i < nt; i++) {
        memcpy(img + tds[i].file_offset, blobs[i], (size_t)tds[i].byte_size);
        free(blobs[i]);
    }
    q4_rf_sha256_buf(img + h.data_off, (size_t)(h.total_file_bytes - h.data_off), h.payload_sha256, NULL);
    h.header_crc32 = q4_rf_crc32(0u, &h, offsetof(q4_rf_header_t, header_crc32));
    memcpy(img, &h, sizeof(h));
    memcpy(img + h.tensor_table_off, tds, (size_t)tbl_sz);
    memcpy(img + h.vocab_map_off, vmap, (size_t)vmap_sz);

    FILE *fp = fopen(path, "wb");
    int wrc = -1;
    if (fp) {
        if (fwrite(img, 1u, (size_t)h.total_file_bytes, fp) == (size_t)h.total_file_bytes) wrc = 0;
        fclose(fp);
    }
    free(img); free(tmp); free(vmap);
    return wrc;
}

static void test_sampler_seed_cancel_desync_and_route_isolation(void) {
    printf("[test] 14. Issue #108: top_k=0/100 + top_p=0.0001, step(seed), cancel desync & route_intent isolation...\n");

    char path[256];
    snprintf(path, sizeof(path), "/tmp/q4rf_issue108_%ld.q4rf", (long)getpid());
    const tiny_q4rf_spec_t spec = { 200u, Q4_RF_QWEN35_EOS_TOKEN_ID, false, 0 };
    uint32_t vmap[200];
    CHECK(write_tiny_custom_q4rf(path, &spec, vmap) == 0, "write 200-vocab Q4RF model for #108 tests");

    q4_reflex_cfg_t cfg;
    q4_reflex_cfg_default(&cfg);
    cfg.num_threads   = 2u;
    cfg.verify_sha256 = true;
    q4_reflex_engine_t *eng = NULL;
    char err[256] = {0};
    CHECK(q4_reflex_open(path, &cfg, &eng, err, sizeof(err)) == Q4_RF_OK && eng != NULL,
          "open 200-vocab Q4RF model");
    if (!eng) { unlink(path); return; }

    /* 14a. Full-range top_k (0, 100) + top_p (0.0001) at T=10.0 */
    const int32_t prompt[3] = { (int32_t)vmap[1], (int32_t)vmap[4], (int32_t)vmap[5] };
    float logits[200];
    CHECK(q4_reflex_prefill(eng, prompt, 3u, logits, 200u) == Q4_RF_OK, "prefill 200-vocab model");

    /* Identify exact greedy argmax and exact top-100 pruned set */
    uint32_t best_idx = 0u;
    for (uint32_t i = 1u; i < 200u; i++) {
        if (logits[i] > logits[best_idx]) best_idx = i;
    }
    const int32_t greedy_tok = q4_reflex_pruned_to_canonical(eng, best_idx);

    uint32_t order[200];
    for (uint32_t i = 0u; i < 200u; i++) order[i] = i;
    for (uint32_t i = 0u; i < 200u; i++) {
        for (uint32_t j = i + 1u; j < 200u; j++) {
            if (logits[order[j]] > logits[order[i]] ||
                (logits[order[j]] == logits[order[i]] && order[j] < order[i])) {
                uint32_t t = order[i]; order[i] = order[j]; order[j] = t;
            }
        }
    }
    bool in_top100[200];
    memset(in_top100, 0, sizeof(in_top100));
    for (uint32_t i = 0u; i < 100u; i++) in_top100[order[i]] = true;

    bool top_p_k0_ok = true;
    bool top_p_k100_ok = true;
    for (uint64_t sd = 1ULL; sd <= 32ULL; sd++) {
        q4_reflex_sample_cfg_t sc;
        q4_reflex_sample_cfg_default(&sc);
        sc.temperature = 10.0f;
        sc.top_k       = 0u;
        sc.top_p       = 0.0001f;
        sc.seed        = sd * 100003ULL;

        int32_t out_t = -1;
        uint32_t ng = 0u;
        q4_reflex_reset(eng);
        if (q4_reflex_generate(eng, prompt, 3u, 1u, &sc, NULL, NULL, &out_t, &ng) != Q4_RF_OK ||
            ng != 1u || out_t != greedy_tok) {
            top_p_k0_ok = false;
        }

        sc.top_k = 100u;
        out_t = -1; ng = 0u;
        q4_reflex_reset(eng);
        if (q4_reflex_generate(eng, prompt, 3u, 1u, &sc, NULL, NULL, &out_t, &ng) != Q4_RF_OK ||
            ng != 1u || out_t != greedy_tok) {
            top_p_k100_ok = false;
        }
    }

    bool top_k100_only_ok = true;
    int32_t first_k100 = -1;
    uint32_t distinct_k100 = 0u;
    for (uint64_t sd = 1ULL; sd <= 64ULL; sd++) {
        q4_reflex_sample_cfg_t sc;
        q4_reflex_sample_cfg_default(&sc);
        sc.temperature = 5.0f;
        sc.top_k       = 100u;
        sc.top_p       = 1.0f;
        sc.seed        = sd * 7919ULL;
        int32_t out_t = -1;
        uint32_t ng = 0u;
        q4_reflex_reset(eng);
        if (q4_reflex_generate(eng, prompt, 3u, 1u, &sc, NULL, NULL, &out_t, &ng) != Q4_RF_OK || ng != 1u) {
            top_k100_only_ok = false;
            continue;
        }
        int32_t pi = q4_reflex_canonical_to_pruned(eng, out_t);
        if (pi < 0 || pi >= 200 || !in_top100[pi]) top_k100_only_ok = false;
        if (first_k100 < 0) first_k100 = out_t;
        else if (out_t != first_k100) distinct_k100++;
    }
    CHECK(top_p_k0_ok && top_p_k100_ok && top_k100_only_ok && distinct_k100 > 0u,
          "rf_sample_pruned_idx honors top_p=0.0001 at T=10 for top_k=0 & top_k=100, and top_k=100 boundary");

    /* 14b. q4_reflex_step() honors sample_opt->seed deterministically & differentiates across seeds */
    bool step_seed_det = true;
    int32_t step_first = -1;
    uint32_t step_diff = 0u;
    for (uint64_t sd = 1ULL; sd <= 24ULL; sd++) {
        q4_reflex_sample_cfg_t sc;
        q4_reflex_sample_cfg_default(&sc);
        sc.temperature = 5.0f;
        sc.top_k       = 0u;
        sc.top_p       = 1.0f;
        sc.seed        = 0x100000ULL + sd * 9973ULL;
        int32_t t1 = -1, t2 = -1;
        q4_reflex_reset(eng);
        int r1 = q4_reflex_step(eng, prompt[0], &sc, NULL, 0u, &t1);
        q4_reflex_reset(eng);
        int r2 = q4_reflex_step(eng, prompt[0], &sc, NULL, 0u, &t2);
        if (r1 != Q4_RF_OK || r2 != Q4_RF_OK || t1 != t2) step_seed_det = false;
        if (step_first < 0) step_first = t1;
        else if (t1 != step_first) step_diff++;
    }
    CHECK(step_seed_det && step_diff > 0u,
          "q4_reflex_step() honors sample_opt->seed (deterministic per seed, varies across seeds)");

    /* 14c. Mid-layer cancel marks active slot desynced until slot_reset/reset; other slots unaffected */
    int32_t s1 = -1;
    CHECK(q4_reflex_slot_create(eng, &s1) == Q4_RF_OK && s1 == 1, "create Slot 1 for desync isolation test");
    (void)q4_reflex_slot_select(eng, 0);
    q4_reflex_reset(eng);
    CHECK(q4_reflex_prefill(eng, prompt, 2u, NULL, 0u) == Q4_RF_OK, "prefill Slot 0 before cancel");

    /* Cancel BEFORE layer 0 mutates state -> slot must remain CLEAN */
    test_layer_cancel_ctx_t l0_ctx;
    memset(&l0_ctx, 0, sizeof(l0_ctx));
    l0_ctx.eng = eng; l0_ctx.cancel_at_layer = 0u; l0_ctx.armed = true;
    q4_reflex_set_layer_cb(eng, test_layer_cancel_cb, &l0_ctx);
    int rc_l0 = q4_reflex_step(eng, prompt[2], NULL, NULL, 0u, NULL);
    q4_reflex_set_layer_cb(eng, NULL, NULL);
    q4_reflex_clear_cancel(eng);
    int rc_after_l0 = q4_reflex_step(eng, prompt[2], NULL, NULL, 0u, NULL);
    CHECK(rc_l0 == Q4_RF_ERR_CANCEL && rc_after_l0 == Q4_RF_OK,
          "Cancel before layer 0 does not mark slot desynced");

    /* Cancel at layer 1 AFTER layer 0 GDN mutated state -> slot MUST be marked desynced! */
    test_layer_cancel_ctx_t l1_ctx;
    memset(&l1_ctx, 0, sizeof(l1_ctx));
    l1_ctx.eng = eng; l1_ctx.cancel_at_layer = 1u; l1_ctx.armed = true;
    q4_reflex_set_layer_cb(eng, test_layer_cancel_cb, &l1_ctx);
    int rc_l1 = q4_reflex_step(eng, prompt[0], NULL, NULL, 0u, NULL);
    q4_reflex_set_layer_cb(eng, NULL, NULL);
    q4_reflex_clear_cancel(eng);

    int rc_dirty_step    = q4_reflex_step(eng, prompt[0], NULL, NULL, 0u, NULL);
    int rc_dirty_prefill = q4_reflex_prefill(eng, prompt, 1u, NULL, 0u);
    /* Slot 1 remains completely healthy while Slot 0 is desynced */
    (void)q4_reflex_slot_select(eng, s1);
    int rc_slot1_ok = q4_reflex_step(eng, prompt[0], NULL, NULL, 0u, NULL);
    /* Switching back to Slot 0 still refuses until slot_reset */
    (void)q4_reflex_slot_select(eng, 0);
    int rc_still_dirty = q4_reflex_step(eng, prompt[0], NULL, NULL, 0u, NULL);
    (void)q4_reflex_slot_reset(eng, 0);
    int rc_clean_again = q4_reflex_step(eng, prompt[0], NULL, NULL, 0u, NULL);
    CHECK(rc_l1 == Q4_RF_ERR_CANCEL &&
          rc_dirty_step == Q4_RF_ERR_STATE && rc_dirty_prefill == Q4_RF_ERR_STATE &&
          rc_slot1_ok == Q4_RF_OK && rc_still_dirty == Q4_RF_ERR_STATE &&
          rc_clean_again == Q4_RF_OK,
          "Mid-layer cancel marks only active slot desynced (Q4_RF_ERR_STATE) until slot_reset");

    /* 14d. q4_reflex_route_intent clears stale cancel, preserves Slot 0 bit-exact, & 40x calls never ERR_CTX */
    (void)q4_reflex_slot_select(eng, 0);
    q4_reflex_reset(eng);
    CHECK(q4_reflex_prefill(eng, prompt, 3u, NULL, 0u) == Q4_RF_OK, "prefill Slot 0 for route_intent baseline");
    int32_t tok = prompt[2];
    int32_t ref_cont[3];
    float   ref_cont_logits[200];
    for (int k = 0; k < 3; k++) {
        CHECK(q4_reflex_step(eng, tok, NULL, (k == 2) ? ref_cont_logits : NULL, (k == 2) ? 200u : 0u, &tok) == Q4_RF_OK,
              "baseline Slot 0 continuation");
        ref_cont[k] = tok;
    }

    q4_reflex_reset(eng);
    CHECK(q4_reflex_prefill(eng, prompt, 3u, NULL, 0u) == Q4_RF_OK, "replay Slot 0 prefix before route_intent");
    /* Inject stale cancel flag before calling route_intent */
    q4_reflex_cancel(eng);

    const int32_t r_toks[Q4_RF_ROUTE_COUNT]   = { (int32_t)vmap[6], (int32_t)vmap[7], (int32_t)vmap[8], (int32_t)vmap[9] };
    const int32_t h_toks[Q4_RF_HANDLE_COUNT]  = { (int32_t)vmap[10], (int32_t)vmap[11], (int32_t)vmap[12] };
    bool route40_ok = true;
    q4_rf_route_result_t rres;
    /* 40 calls * 4 tokens = 160 > max_ctx (128): must NEVER leak pos or hit Q4_RF_ERR_CTX! */
    for (int i = 0; i < 40; i++) {
        int rrc = q4_reflex_route_intent(eng, prompt, 3u, r_toks, h_toks, false, &rres);
        if (rrc != Q4_RF_OK || q4_reflex_router_validate_json(rres.json, NULL, NULL) != Q4_RF_OK) {
            route40_ok = false;
            break;
        }
    }
    q4_reflex_slot_t s0_info;
    (void)q4_reflex_slot_get_info(eng, 0, &s0_info);

    tok = prompt[2];
    int32_t got_cont[3];
    float   got_cont_logits[200];
    bool cont_ok = true;
    for (int k = 0; k < 3; k++) {
        if (q4_reflex_step(eng, tok, NULL, (k == 2) ? got_cont_logits : NULL, (k == 2) ? 200u : 0u, &tok) != Q4_RF_OK) {
            cont_ok = false;
        }
        got_cont[k] = tok;
    }
    CHECK(route40_ok && q4_reflex_slot_active(eng) == 0 && s0_info.pos == 3u &&
          cont_ok && memcmp(ref_cont, got_cont, sizeof(ref_cont)) == 0 &&
          memcmp(ref_cont_logits, got_cont_logits, sizeof(ref_cont_logits)) == 0,
          "q4_reflex_route_intent clears stale cancel, survives 40x calls (>max_ctx), & preserves Slot 0 bit-exact");

    q4_reflex_close(eng);
    unlink(path);
}

static void test_im_end_stop_and_repetition_guards(void) {
    printf("[test] 15. Issue #96 & #87: <|im_end|> (248046) stop, custom stop, repeat_penalty & n-gram loop guard...\n");

    char p_imend[256], p_rep1[256], p_cyc2[256];
    snprintf(p_imend, sizeof(p_imend), "/tmp/q4rf_imend_%ld.q4rf", (long)getpid());
    snprintf(p_rep1,  sizeof(p_rep1),  "/tmp/q4rf_rep1_%ld.q4rf",  (long)getpid());
    snprintf(p_cyc2,  sizeof(p_cyc2),  "/tmp/q4rf_cyc2_%ld.q4rf",  (long)getpid());

    uint32_t vmap[16];
    const tiny_q4rf_spec_t s_imend = { 16u, Q4_RF_QWEN35_EOS_TOKEN_ID, true, 1 };
    const tiny_q4rf_spec_t s_rep1  = { 16u, Q4_RF_QWEN35_EOS_TOKEN_ID, true, 2 };
    const tiny_q4rf_spec_t s_cyc2  = { 16u, Q4_RF_QWEN35_EOS_TOKEN_ID, true, 3 };
    CHECK(write_tiny_custom_q4rf(p_imend, &s_imend, vmap) == 0 &&
          write_tiny_custom_q4rf(p_rep1,  &s_rep1,  vmap) == 0 &&
          write_tiny_custom_q4rf(p_cyc2,  &s_cyc2,  vmap) == 0,
          "write deterministic stop-token & repetition-loop Q4RF test models");

    q4_reflex_cfg_t cfg;
    q4_reflex_cfg_default(&cfg);
    cfg.num_threads   = 1u;
    cfg.verify_sha256 = true;
    const int32_t prompt[1] = { (int32_t)vmap[1] };

    /* 15a. Automatic <|im_end|> (248046) stop + ignore_eos override */
    {
        q4_reflex_engine_t *eng = NULL;
        char err[256] = {0};
        CHECK(q4_reflex_open(p_imend, &cfg, &eng, err, sizeof(err)) == Q4_RF_OK && eng != NULL,
              "open <|im_end|> stop-token test model");
        if (eng) {
            int32_t out[16];
            uint32_t ng = 0u;
            /* Zero-initialized sample_cfg (backward-compat) MUST stop at <|im_end|> (248046) */
            q4_reflex_sample_cfg_t sc_zero;
            memset(&sc_zero, 0, sizeof(sc_zero));
            int rc1 = q4_reflex_generate(eng, prompt, 1u, 16u, &sc_zero, NULL, NULL, out, &ng);
            CHECK(rc1 == Q4_RF_OK && ng == 1u && out[0] == Q4_RF_QWEN35_IM_END_ID,
                  "q4_reflex_generate() stops cleanly on <|im_end|> (248046) with 0-init config");

            /* ignore_eos = true + disable_loop_guard = true runs all 16 tokens */
            q4_reflex_reset(eng);
            sc_zero.ignore_eos         = true;
            sc_zero.disable_loop_guard = true;
            ng = 0u;
            int rc2 = q4_reflex_generate(eng, prompt, 1u, 16u, &sc_zero, NULL, NULL, out, &ng);
            CHECK(rc2 == Q4_RF_OK && ng == 16u && out[0] == Q4_RF_QWEN35_IM_END_ID,
                  "ignore_eos=true overrides <|im_end|> stop token");
            q4_reflex_close(eng);
        }
    }

    /* 15b. Single-token repetition loop guard (>= 8 repeats), custom stop_token_ids & repeat_penalty */
    {
        q4_reflex_engine_t *eng = NULL;
        char err[256] = {0};
        CHECK(q4_reflex_open(p_rep1, &cfg, &eng, err, sizeof(err)) == Q4_RF_OK && eng != NULL,
              "open single-token repeat test model");
        if (eng) {
            int32_t out[32];
            uint32_t ng = 0u;
            q4_reflex_sample_cfg_t sc;
            q4_reflex_sample_cfg_default(&sc);
            int rc1 = q4_reflex_generate(eng, prompt, 1u, 32u, &sc, NULL, NULL, out, &ng);
            CHECK(rc1 == Q4_RF_OK && ng == 8u && out[0] == (int32_t)vmap[4] && out[7] == (int32_t)vmap[4],
                  "Loop guard terminates single-token infinite loop cleanly at 8 consecutive repeats");

            /* Custom caller stop_token_ids stops immediately at 1 token */
            q4_reflex_reset(eng);
            sc.stop_token_ids[0] = (int32_t)vmap[4];
            sc.n_stop_tokens     = 1u;
            ng = 0u;
            int rc2 = q4_reflex_generate(eng, prompt, 1u, 32u, &sc, NULL, NULL, out, &ng);
            CHECK(rc2 == Q4_RF_OK && ng == 1u && out[0] == (int32_t)vmap[4],
                  "Caller-configured stop_token_ids terminates generation immediately");

            /* repeat_penalty > 1.0f penalizes vmap[4] (logit 2.0 -> 2.0/5.0=0.4 < 1.0) so step 1 picks vmap[5] */
            q4_reflex_reset(eng);
            q4_reflex_sample_cfg_default(&sc);
            sc.repeat_penalty = 5.0f;
            sc.repeat_last_n  = 16u;
            ng = 0u;
            int rc3 = q4_reflex_generate(eng, prompt, 1u, 4u, &sc, NULL, NULL, out, &ng);
            CHECK(rc3 == Q4_RF_OK && ng == 4u &&
                  out[0] == (int32_t)vmap[4] && out[1] == (int32_t)vmap[5],
                  "repeat_penalty > 1.0f breaks greedy single-token repetition");
            q4_reflex_close(eng);
        }
    }

    /* 15c. Multi-token 2-cycle loop guard (A,B,A,B,A,B,A,B -> terminates at 8 tokens vs 32) */
    {
        q4_reflex_engine_t *eng = NULL;
        char err[256] = {0};
        CHECK(q4_reflex_open(p_cyc2, &cfg, &eng, err, sizeof(err)) == Q4_RF_OK && eng != NULL,
              "open 2-token cycle test model");
        if (eng) {
            int32_t out[32];
            uint32_t ng = 0u;
            q4_reflex_sample_cfg_t sc;
            q4_reflex_sample_cfg_default(&sc);
            int rc1 = q4_reflex_generate(eng, prompt, 1u, 32u, &sc, NULL, NULL, out, &ng);
            CHECK(rc1 == Q4_RF_OK && ng == 8u &&
                  out[0] == (int32_t)vmap[4] && out[1] == (int32_t)vmap[5] &&
                  out[6] == (int32_t)vmap[4] && out[7] == (int32_t)vmap[5],
                  "N-gram cycle loop guard terminates 2-token loop cleanly at 4 consecutive repeats (8 tokens)");

            q4_reflex_reset(eng);
            sc.disable_loop_guard = true;
            ng = 0u;
            int rc2 = q4_reflex_generate(eng, prompt, 1u, 16u, &sc, NULL, NULL, out, &ng);
            CHECK(rc2 == Q4_RF_OK && ng == 16u,
                  "disable_loop_guard=true allows full 16-token run when explicitly requested");
            q4_reflex_close(eng);
        }
    }

    unlink(p_imend);
    unlink(p_rep1);
    unlink(p_cyc2);
}

/* =========================================================================
 * 16. Accelerated SIMD Primitives, Fused SwiGLU/Multi & Sparse LM-Head Parity
 * ========================================================================= */

static void test_simd_fused_and_sparse_parity(void) {
    printf("[test] 16. Fast SIMD FP16/SiLU/RMSNorm/RoPE, Fused SwiGLU/Multi & Sparse LM-head parity...\n");

    /* 16a. 0-ULP exhaustive FP16->F32 vector parity across ALL 65,536 uint16 bit patterns */
    {
        uint16_t *all_h = (uint16_t *)malloc(65536u * sizeof(uint16_t));
        float    *all_f = (float    *)malloc(65536u * sizeof(float));
        CHECK(all_h != NULL && all_f != NULL, "alloc 65536 FP16 exhaustive parity buffer");
        if (all_h && all_f) {
            for (uint32_t i = 0u; i < 65536u; i++) all_h[i] = (uint16_t)i;
            q4_rf_fp16_to_f32_vec(all_h, all_f, 65536u);
            bool exact = true;
            for (uint32_t i = 0u; i < 65536u; i++) {
                const float ref = q4_rf_fp16_to_f32((uint16_t)i);
                if (isnan(ref)) {
                    if (!isnan(all_f[i])) { exact = false; break; }
                } else {
                    uint32_t b0 = 0u, b1 = 0u;
                    memcpy(&b0, &ref, 4u);
                    memcpy(&b1, &all_f[i], 4u);
                    if (b0 != b1) { exact = false; break; }
                }
            }
            CHECK(exact, "q4_rf_fp16_to_f32_vec matches scalar IEEE-754 0-ULP across all 65,536 bit patterns");
        }
        free(all_h);
        free(all_f);
    }

    /* 16b. Fast vectorized SiLU_mul, FP16 dot/axpy, F32 dot/axpy, RMSNorm, L2Norm & RoPE */
    {
        const uint32_t N = 1031u; /* non-multiple of 16 to exercise SIMD + tail */
        float *a = (float *)malloc(N * sizeof(float));
        float *b = (float *)malloc(N * sizeof(float));
        float *y_opt = (float *)malloc(N * sizeof(float));
        float *y_ref = (float *)malloc(N * sizeof(float));
        uint16_t *b16 = (uint16_t *)malloc(N * sizeof(uint16_t));
        uint64_t rng = 0x1122334455667788ULL;

        for (uint32_t i = 0u; i < N; i++) {
            a[i] = -20.0f + 40.0f * ((float)i / (float)(N - 1u));
            b[i] = t_rand_sym(&rng, 2.0f);
        }
        a[0] = -100.0f; a[1] = -87.5f; a[2] = 0.0f; a[3] = 87.5f; a[4] = 100.0f;
        q4_rf_silu_mul(a, b, y_opt, N);
        float max_silu_rel = 0.0f;
        for (uint32_t i = 0u; i < N; i++) {
            y_ref[i] = q4_rf_silu_scalar(a[i]) * b[i];
            const float denom = fabsf(y_ref[i]) > 1e-5f ? fabsf(y_ref[i]) : 1.0f;
            const float rel = fabsf(y_opt[i] - y_ref[i]) / denom;
            if (rel > max_silu_rel) max_silu_rel = rel;
        }
        const double cos_silu = cosine_sim_f32(y_opt, y_ref, N);
        CHECK(cos_silu >= 0.999999 && max_silu_rel < 5e-6f,
              "Vectorized q4_rf_silu_mul matches scalar ref (cos>=0.999999, rel<5e-6 incl. extremes)");

        /* FP16 bulk convert, dot, and axpy */
        q4_rf_f32_to_fp16_vec(b, b16, N);
        double ref_dot16 = 0.0, ref_dot32 = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            ref_dot16 += (double)a[i] * (double)q4_rf_fp16_to_f32(b16[i]);
            ref_dot32 += (double)a[i] * (double)b[i];
            y_opt[i] = 0.25f * b[i];
            y_ref[i] = 0.25f * b[i] + 0.75f * q4_rf_fp16_to_f32(b16[i]);
        }
        const float got_dot16 = q4_rf_dot_f32_f16(a, b16, N);
        const float got_dot32 = q4_rf_dot_f32_f32(a, b, N);
        q4_rf_axpy_f32_f16(y_opt, 0.75f, b16, N);
        float max_ax16 = 0.0f;
        for (uint32_t i = 0u; i < N; i++) {
            const float d = fabsf(y_opt[i] - y_ref[i]);
            if (d > max_ax16) max_ax16 = d;
        }
        CHECK(fabsf(got_dot16 - (float)ref_dot16) < 1e-3f &&
              fabsf(got_dot32 - (float)ref_dot32) < 1e-3f &&
              max_ax16 < 1e-5f,
              "SIMD FP16/FP32 dot & AXPY exact parity on non-aligned length N=1031");

        /* RoPE apply_cs exact parity */
        float r1[256], r2[256], ct[32], st[32];
        for (uint32_t i = 0u; i < 256u; i++) r1[i] = r2[i] = t_rand_sym(&rng, 1.0f);
        for (uint32_t p = 0u; p < 32u; p++) {
            const double ang = 1337.0 * pow(10000000.0, -2.0 * (double)p / 64.0);
            ct[p] = (float)cos(ang);
            st[p] = (float)sin(ang);
        }
        q4_rf_rope_neox_partial(r1, 1u, 256u, 64u, 1337u, 10000000.0f);
        q4_rf_rope_neox_apply_cs(r2, 64u, ct, st);
        float max_rope = 0.0f;
        for (uint32_t i = 0u; i < 256u; i++) {
            const float d = fabsf(r1[i] - r2[i]);
            if (d > max_rope) max_rope = d;
        }
        CHECK(max_rope < 1e-6f, "q4_rf_rope_neox_apply_cs matches q4_rf_rope_neox_partial (<1e-6)");

        free(a); free(b); free(y_opt); free(y_ref); free(b16);
    }

    /* 16c. Fused SwiGLU, Multi-Projection & Sparse LM-Head exact parity across all 5 qtypes */
    {
        q4_reflex_backend_t be = q4_reflex_detect_backend();
        uint64_t aff = 0ULL;
        q4_rf_tpool_t *pool = q4_rf_tpool_create(4u, ~0ULL, &aff);
        q4_rf_gemm_scratch_t sc;
        CHECK(q4_rf_gemm_scratch_init(&sc, 4u, 8u, 128u) == Q4_RF_OK, "init scratch for fused parity");

        const uint32_t N = 96u, K = 128u;
        const uint32_t qtypes[5] = {
            Q4_RF_QT_F32, Q4_RF_QT_F16, Q4_RF_QT_Q8_ROW, Q4_RF_QT_W4_G64, Q4_RF_QT_Q4_0
        };
        uint64_t rng = 0x5566778899AABBCCULL;
        float *X   = (float *)malloc((size_t)7u * K * sizeof(float));
        float *Wg  = (float *)malloc((size_t)N * K * sizeof(float));
        float *Wu  = (float *)malloc((size_t)N * K * sizeof(float));
        float *Y1  = (float *)malloc((size_t)7u * N * sizeof(float));
        float *Y2  = (float *)malloc((size_t)7u * N * sizeof(float));
        float *Yr1 = (float *)malloc((size_t)7u * N * sizeof(float));
        float *Yr2 = (float *)malloc((size_t)7u * N * sizeof(float));
        for (uint32_t i = 0u; i < 7u * K; i++) X[i]  = t_rand_sym(&rng, 0.8f);
        for (uint32_t i = 0u; i < N * K;  i++) { Wg[i] = t_rand_sym(&rng, 0.4f); Wu[i] = t_rand_sym(&rng, 0.4f); }

        bool fused_ok = true, multi_ok = true, sparse_ok = true;
        for (int qi = 0; qi < 5; qi++) {
            const uint32_t qt = qtypes[qi];
            const size_t wb = (size_t)q4_rf_tensor_expected_bytes(qt, N, K);
            uint8_t *qWg = (uint8_t *)malloc(wb);
            uint8_t *qWu = (uint8_t *)malloc(wb);
            if (qt == Q4_RF_QT_F32) {
                memcpy(qWg, Wg, wb); memcpy(qWu, Wu, wb);
            } else if (qt == Q4_RF_QT_F16) {
                q4_rf_f32_to_fp16_vec(Wg, (uint16_t *)qWg, N * K);
                q4_rf_f32_to_fp16_vec(Wu, (uint16_t *)qWu, N * K);
            } else if (qt == Q4_RF_QT_Q8_ROW) {
                (void)q4_rf_quantize_q8_row(Wg, N, K, qWg);
                (void)q4_rf_quantize_q8_row(Wu, N, K, qWu);
            } else if (qt == Q4_RF_QT_W4_G64) {
                (void)q4_rf_quantize_w4_g64(Wg, N, K, qWg);
                (void)q4_rf_quantize_w4_g64(Wu, N, K, qWu);
            } else {
                (void)q4_rf_quantize_q4_0(Wg, N, K, qWg);
                (void)q4_rf_quantize_q4_0(Wu, N, K, qWu);
            }

            /* Test M=1 and M=7 */
            const uint32_t ms[2] = { 1u, 7u };
            for (int mi = 0; mi < 2; mi++) {
                const uint32_t M = ms[mi];
                /* Fused SwiGLU vs separate */
                (void)q4_rf_linear(pool, be, &sc, X, qt, qWg, Yr1, M, N, K, false);
                (void)q4_rf_linear(pool, be, &sc, X, qt, qWu, Yr2, M, N, K, false);
                q4_rf_silu_mul(Yr1, Yr2, Yr1, M * N);
                if (q4_rf_linear_fused_swiglu(pool, be, &sc, X, qt, qWg, qWu, Y1, Y2, M, N, K) != Q4_RF_OK ||
                    cosine_sim_f32(Y1, Yr1, (size_t)M * N) < 0.999999) {
                    fused_ok = false;
                }

                /* Multi-projection vs separate */
                (void)q4_rf_linear(pool, be, &sc, X, qt, qWg, Yr1, M, N, K, false);
                (void)q4_rf_linear(pool, be, &sc, X, qt, qWu, Yr2, M, N, K, false);
                const q4_rf_linear_proj_t projs[2] = {
                    { qWg, Y1, N, false },
                    { qWu, Y2, N, false }
                };
                if (q4_rf_linear_multi(pool, be, &sc, X, qt, M, K, projs, 2u) != Q4_RF_OK ||
                    cosine_sim_f32(Y1, Yr1, (size_t)M * N) < 0.999999 ||
                    cosine_sim_f32(Y2, Yr2, (size_t)M * N) < 0.999999) {
                    multi_ok = false;
                }
            }

            /* Sparse LM-head rows vs full M=1 linear */
            (void)q4_rf_linear(pool, be, &sc, X, qt, qWg, Yr1, 1u, N, K, false);
            const uint32_t pick[4] = { 0u, 17u, 63u, 95u };
            float sp_out[4] = { 0.0f };
            if (q4_rf_linear_sparse_rows(&sc, X, qt, qWg, N, K, pick, 4u, sp_out) != Q4_RF_OK) {
                sparse_ok = false;
            } else {
                for (int k = 0; k < 4; k++) {
                    if (fabsf(sp_out[k] - Yr1[pick[k]]) > 1e-4f) sparse_ok = false;
                }
            }
            const uint32_t bad_pick[1] = { N };
            if (q4_rf_linear_sparse_rows(&sc, X, qt, qWg, N, K, bad_pick, 1u, sp_out) != Q4_RF_ERR_ARG) {
                sparse_ok = false;
            }
            free(qWg); free(qWu);
        }
        CHECK(fused_ok,  "q4_rf_linear_fused_swiglu exact parity across all 5 qtypes (M=1, M=7)");
        CHECK(multi_ok,  "q4_rf_linear_multi exact parity across all 5 qtypes (M=1, M=7)");
        CHECK(sparse_ok, "q4_rf_linear_sparse_rows exact parity across all 5 qtypes & OOB reject");

        free(X); free(Wg); free(Wu); free(Y1); free(Y2); free(Yr1); free(Yr2);
        q4_rf_gemm_scratch_free(&sc);
        q4_rf_tpool_destroy(pool);
    }
}

/* =========================================================================
 * 17. Fail-Closed < 1 ms Bilingual Fast-Path Positive Tests (100% Exact)
 * ========================================================================= */

static void test_fastpath_positive_bilingual_and_calendar(void) {
    printf("[test] 17. Fail-closed <1ms bilingual fast-path positive tests (EN+AR+٠..٩, units, calendar, tools)...\n");

    /* 17a. Pure exact arithmetic (EN + Arabic + Eastern-Arabic ٠..٩ + Persian ۰..۹) */
    typedef struct arith_case {
        const char     *query;
        const char     *expected_ans;
        bool            expect_i64;
        int64_t         expected_i64;
        q4_rf_fp_lang_t expected_lang;
    } arith_case_t;

    static const arith_case_t k_arith[] = {
        { "2 + 2",                                           "4",                  true,  4LL,                   Q4_RF_FP_LANG_EN },
        { "123 + 456",                                       "579",                true,  579LL,                 Q4_RF_FP_LANG_EN },
        { "(3 + 5) * 2 - 4 / 2",                             "14",                 true,  14LL,                  Q4_RF_FP_LANG_EN },
        { "0.1 + 0.2",                                       "0.3",                false, 0LL,                   Q4_RF_FP_LANG_EN },
        { "7 / 2",                                           "3.5",                false, 0LL,                   Q4_RF_FP_LANG_EN },
        { "1 / 8",                                           "0.125",              false, 0LL,                   Q4_RF_FP_LANG_EN },
        { "2^10",                                            "1024",               true,  1024LL,                Q4_RF_FP_LANG_EN },
        { "2^3^2",                                           "512",                true,  512LL,                 Q4_RF_FP_LANG_EN },
        { "(-2)^2",                                          "4",                  true,  4LL,                   Q4_RF_FP_LANG_EN },
        { "-(2^2)",                                          "-4",                 true,  -4LL,                  Q4_RF_FP_LANG_EN },
        { "17 % 5",                                          "2",                  true,  2LL,                   Q4_RF_FP_LANG_EN },
        { "0 % 7",                                           "0",                  true,  0LL,                   Q4_RF_FP_LANG_EN },
        { "123456789 * 987654321",                           "121932631112635269", true,  121932631112635269LL,  Q4_RF_FP_LANG_EN },
        { "What is (12 + 8) * 5?",                           "100",                true,  100LL,                 Q4_RF_FP_LANG_EN },
        { "Calculate 100 - 37.5 =",                          "62.5",               false, 0LL,                   Q4_RF_FP_LANG_EN },
        /* Eastern-Arabic ٠..٩ + Unicode × ÷ − + Arabic wrappers */
        { "\xD9\xA2\xD9\xA5 \xC3\x97 \xD9\xA4 + \xD9\xA1\xD9\xA0", "110", true, 110LL, Q4_RF_FP_LANG_AR }, /* ٢٥ × ٤ + ١٠ */
        { "\xD8\xA7\xD8\xAD\xD8\xB3\xD8\xA8 (\xD9\xA2\xD9\xA5 + \xD9\xA1\xD9\xA5) \xC3\x97 \xD9\xA3 \xE2\x88\x92 \xD9\xA1\xD9\xA0\xD8\x9F",
          "110", true, 110LL, Q4_RF_FP_LANG_AR }, /* احسب (٢٥ + ١٥) × ٣ − ١٠؟ */
        { "\xD9\x83\xD9\x85 \xD9\xA1\xD9\xA0\xD9\xA0 \xC3\xB7 \xD9\xA8\xD8\x9F",
          "12.5", false, 0LL, Q4_RF_FP_LANG_AR }, /* كم ١٠٠ ÷ ٨؟ */
        { "\xD9\x85\xD8\xA7 \xD9\x86\xD8\xA7\xD8\xAA\xD8\xAC \xD9\xA7 \xC3\x97 \xD9\xA8",
          "56", true, 56LL, Q4_RF_FP_LANG_AR }, /* ما ناتج ٧ × ٨ */
        { "\xDB\xB1\xDB\xB2 + \xDB\xB3\xDB\xB4", "46", true, 46LL, Q4_RF_FP_LANG_AR }, /* Persian ۱۲ + ۳۴ */
        { "\xD9\xA1\xD9\xAB\xD9\xA5 + \xD9\xA2\xD9\xAB\xD9\xA5", "4", true, 4LL, Q4_RF_FP_LANG_AR } /* ١٫٥ + ٢٫٥ */
    };

    bool arith_ok = true;
    for (size_t i = 0u; i < sizeof(k_arith) / sizeof(k_arith[0]); i++) {
        q4_rf_fastpath_result_t r;
        const q4_rf_fp_status_t st = q4_reflex_fastpath_eval_cstr(k_arith[i].query, &r);
        if (st != Q4_RF_FP_SOLVED || r.kind != Q4_RF_FP_KIND_ARITHMETIC ||
            r.lang != k_arith[i].expected_lang ||
            strcmp(r.answer, k_arith[i].expected_ans) != 0 ||
            r.has_exact_i64 != k_arith[i].expect_i64 ||
            (k_arith[i].expect_i64 && r.exact_i64 != k_arith[i].expected_i64)) {
            fprintf(stderr, "    arith fail [%zu]: q='%s' st=%d got='%s' exp='%s'\n",
                    i, k_arith[i].query, (int)st, r.answer, k_arith[i].expected_ans);
            arith_ok = false;
        }
    }
    /* Verify Eastern-Arabic answer_ar formatting */
    q4_rf_fastpath_result_t r_ar;
    (void)q4_reflex_fastpath_eval_cstr("\xD9\xA2\xD9\xA5 \xC3\x97 \xD9\xA4 + \xD9\xA1\xD9\xA0", &r_ar);
    CHECK(arith_ok && strcmp(r_ar.answer_ar, "\xD9\xA1\xD9\xA1\xD9\xA0") == 0,
          "Pure bilingual exact arithmetic (21 EN+AR+٠..٩+Persian+rational cases, 0.1+0.2==0.3 exact)");

    /* 17b. Exact SI / Metric / Temperature / IEC-Byte / Time / Volume Unit Conversions */
    typedef struct unit_case {
        const char *query;
        const char *expected_ans;
    } unit_case_t;

    static const unit_case_t k_units_pos[] = {
        { "2.5 km to m",                     "2500 m" },
        { "10 in to cm",                     "25.4 cm" },
        { "25.4 cm in in",                   "10 in" },
        { "1 mile to m",                     "1609.344 m" },
        { "convert 500 mm to cm",            "50 cm" },
        { "\xD8\xAD\xD9\x88\xD9\x84 \xD9\xA5 \xD9\x83\xD9\x85 \xD8\xA5\xD9\x84\xD9\x89 \xD9\x85\xD8\xAA\xD8\xB1", "5000 m" }, /* حول ٥ كم إلى متر */
        { "\xD9\xA1\xD9\xA0\xD9\xA0 \xD8\xB3\xD9\x85 \xD8\xA5\xD9\x84\xD9\x89 \xD9\x85\xD8\xAA\xD8\xB1", "1 m" }, /* ١٠٠ سم إلى متر */
        { "2.5 kg to g",                     "2500 g" },
        { "1 lb to g",                       "453.59237 g" },
        { "1 tonne to kg",                   "1000 kg" },
        { "\xD9\xA3 \xD9\x83\xD8\xAC\xD9\x85 \xD8\xA5\xD9\x84\xD9\x89 \xD8\xAC\xD8\xB1\xD8\xA7\xD9\x85", "3000 g" }, /* ٣ كجم إلى جرام */
        { "0 C to F",                        "32 F" },
        { "100\xC2\xB0" "C to \xC2\xB0" "F", "212 F" }, /* 100°C to °F */
        { "-40 C to F",                      "-40 F" },
        { "98.6 F to C",                     "37 C" },
        { "0 C to K",                        "273.15 K" },
        { "273.15 K to C",                   "0 C" },
        { "\xD9\xA2\xD9\xA5 \xD9\x85\xD8\xA6\xD9\x88\xD9\x8A\xD8\xA9 \xD8\xA5\xD9\x84\xD9\x89 \xD9\x81\xD9\x87\xD8\xB1\xD9\x86\xD9\x87\xD8\xA7\xD9\x8A\xD8\xAA", "77 F" }, /* ٢٥ مئوية إلى فهرنهايت */
        { "2 GiB to MiB",                    "2048 MiB" },
        { "1 KiB to bytes",                  "1024 B" },
        { "64 bytes to bits",                "512 bit" },
        { "\xD9\xA8 \xD8\xA8\xD8\xA7\xD9\x8A\xD8\xAA \xD8\xA5\xD9\x84\xD9\x89 \xD8\xA8\xD8\xAA", "64 bit" }, /* ٨ بايت إلى بت */
        { "2.5 hours to min",                "150 min" },
        { "1 day to s",                      "86400 s" },
        { "1.5 L to mL",                     "1500 mL" },
        { "\xD9\xA2 \xD9\x84\xD8\xAA\xD8\xB1 \xD8\xA5\xD9\x84\xD9\x89 \xD9\x85\xD9\x84", "2000 mL" } /* ٢ لتر إلى مل */
    };

    bool unit_ok = true;
    for (size_t i = 0u; i < sizeof(k_units_pos) / sizeof(k_units_pos[0]); i++) {
        q4_rf_fastpath_result_t r;
        const q4_rf_fp_status_t st = q4_reflex_fastpath_eval_cstr(k_units_pos[i].query, &r);
        if (st != Q4_RF_FP_SOLVED || r.kind != Q4_RF_FP_KIND_UNIT_CONVERT ||
            strcmp(r.answer, k_units_pos[i].expected_ans) != 0) {
            fprintf(stderr, "    unit fail [%zu]: q='%s' st=%d got='%s' exp='%s'\n",
                    i, k_units_pos[i].query, (int)st, r.answer, k_units_pos[i].expected_ans);
            unit_ok = false;
        }
    }
    CHECK(unit_ok, "Exact bilingual unit conversions (26 Length/Mass/Temp/IEC-Byte/Time/Volume cases)");

    /* 17c. Exhaustive 201-year (1900..2100 = 73,415 days) Gregorian <-> Tabular Hijri bijection + queries */
    {
        bool cal_bij_ok = true;
        int32_t prev_wd = -1;
        uint32_t n_days = 0u;
        for (int32_t y = 1900; y <= 2100 && cal_bij_ok; y++) {
            for (int32_t m = 1; m <= 12 && cal_bij_ok; m++) {
                for (int32_t d = 1; d <= 31; d++) {
                    if (!q4_rf_cal_greg_is_valid(y, m, d)) continue;
                    int32_t hy = 0, hm = 0, hd = 0, gy2 = 0, gm2 = 0, gd2 = 0;
                    const int wd = q4_rf_cal_greg_weekday(y, m, d);
                    if (wd < 0 || wd > 6 || (prev_wd >= 0 && wd != (prev_wd + 1) % 7)) {
                        cal_bij_ok = false;
                        break;
                    }
                    prev_wd = wd;
                    if (!q4_rf_cal_greg_to_hijri_tabular(y, m, d, &hy, &hm, &hd) ||
                        !q4_rf_cal_hijri_tabular_to_greg(hy, hm, hd, &gy2, &gm2, &gd2) ||
                        gy2 != y || gm2 != m || gd2 != d) {
                        cal_bij_ok = false;
                        break;
                    }
                    n_days++;
                }
            }
        }
        /* Exact anchor: 0622-07-19 proleptic Gregorian == 0001-01-01 AH (Friday = 4) */
        int32_t eh_y = 0, eh_m = 0, eh_d = 0;
        const bool epoch_ok = q4_rf_cal_greg_to_hijri_tabular(622, 7, 19, &eh_y, &eh_m, &eh_d) &&
                              eh_y == 1 && eh_m == 1 && eh_d == 1 &&
                              q4_rf_cal_greg_weekday(622, 7, 19) == 4 &&
                              q4_rf_cal_greg_weekday(1970, 1, 1) == 3 &&
                              q4_rf_cal_greg_weekday(2000, 1, 1) == 5;

        q4_rf_fastpath_result_t r_wd, r_wd_ar, r_g2h, r_h2g, r_g2h_ar;
        const bool q_ok =
            q4_reflex_fastpath_eval_cstr("weekday 2026-01-01", &r_wd) == Q4_RF_FP_SOLVED &&
            strcmp(r_wd.answer, "Thursday") == 0 &&
            q4_reflex_fastpath_eval_cstr("\xD9\x8A\xD9\x88\xD9\x85 \xD8\xA7\xD9\x84\xD8\xA3\xD8\xB3\xD8\xA8\xD9\x88\xD8\xB9 \xD9\xA2\xD9\xA0\xD9\xA2\xD9\xA6-\xD9\xA0\xD9\xA1-\xD9\xA0\xD9\xA1", &r_wd_ar) == Q4_RF_FP_SOLVED &&
            strcmp(r_wd_ar.answer, "Thursday") == 0 &&
            q4_reflex_fastpath_eval_cstr("2026-01-01 to hijri", &r_g2h) == Q4_RF_FP_SOLVED &&
            strstr(r_g2h.answer, "1447-07-12 AH (Hijri tabular/civil)") != NULL &&
            q4_reflex_fastpath_eval_cstr("hijri 1447-07-12 to gregorian", &r_h2g) == Q4_RF_FP_SOLVED &&
            strstr(r_h2g.answer, "2026-01-01 CE (from Hijri tabular/civil)") != NULL &&
            q4_reflex_fastpath_eval_cstr("\xD8\xAA\xD8\xAD\xD9\x88\xD9\x8A\xD9\x84 \xD9\xA2\xD9\xA0\xD9\xA2\xD9\xA6-\xD9\xA0\xD9\xA1-\xD9\xA0\xD9\xA1 \xD8\xA5\xD9\x84\xD9\x89 \xD9\x87\xD8\xAC\xD8\xB1\xD9\x8A", &r_g2h_ar) == Q4_RF_FP_SOLVED &&
            strstr(r_g2h_ar.answer, "1447-07-12 AH") != NULL;

        CHECK(cal_bij_ok && n_days == 73414u && epoch_ok && q_ok,
              "Exhaustive 73,414-day (1900..2100) Gregorian<->Tabular Hijri bijection, epoch & bilingual queries");
    }

    /* 17d. Zero-ambiguity explicit tool-intent pre-classification hints */
    typedef struct tool_case {
        const char     *query;
        q4_rf_fp_tool_t tool;
        q4_rf_route_t   route;
        q4_rf_handle_t  handle;
    } tool_case_t;

    static const tool_case_t k_tools[] = {
        { "@pc open budget.xlsx",                 Q4_RF_FP_TOOL_MCP_REMOTE,  Q4_RF_ROUTE_MCP,   Q4_RF_HANDLE_PC   },
        { "@me check calendar",                   Q4_RF_FP_TOOL_MCP_REMOTE,  Q4_RF_ROUTE_MCP,   Q4_RF_HANDLE_ME   },
        { "/image sunset over Riyadh",            Q4_RF_FP_TOOL_IMAGE_GEN,   Q4_RF_ROUTE_MEDIA, Q4_RF_HANDLE_NONE },
        { "/\xD8\xB5\xD9\x88\xD8\xB1\xD8\xA9 \xD8\xBA\xD8\xB1\xD9\x88\xD8\xA8", Q4_RF_FP_TOOL_IMAGE_GEN, Q4_RF_ROUTE_MEDIA, Q4_RF_HANDLE_NONE }, /* /صورة غروب */
        { "/ocr scan receipt.png",                Q4_RF_FP_TOOL_OCR_SCAN,    Q4_RF_ROUTE_MEDIA, Q4_RF_HANDLE_NONE },
        { "/\xD9\x88\xD8\xB1\xD9\x82\xD8\xA9 \xD9\x85\xD8\xB3\xD8\xAD", Q4_RF_FP_TOOL_OCR_SCAN, Q4_RF_ROUTE_MEDIA, Q4_RF_HANDLE_NONE }, /* /ورقة مسح */
        { "/voice read this aloud",               Q4_RF_FP_TOOL_VOICE_AUDIO, Q4_RF_ROUTE_MEDIA, Q4_RF_HANDLE_NONE },
        { "/\xD8\xB5\xD9\x88\xD8\xAA \xD8\xA7\xD9\x82\xD8\xB1\xD8\xA3", Q4_RF_FP_TOOL_VOICE_AUDIO, Q4_RF_ROUTE_MEDIA, Q4_RF_HANDLE_NONE }, /* /صوت اقرأ */
        { "/office summarize Q3.docx",            Q4_RF_FP_TOOL_OFFICE_DOC,  Q4_RF_ROUTE_TIER1, Q4_RF_HANDLE_NONE },
        { "/\xD9\x85\xD9\x83\xD8\xAA\xD8\xA8 \xD8\xAA\xD9\x82\xD8\xB1\xD9\x8A\xD8\xB1", Q4_RF_FP_TOOL_OFFICE_DOC, Q4_RF_ROUTE_TIER1, Q4_RF_HANDLE_NONE } /* /مكتب تقرير */
    };

    bool tool_ok = true;
    for (size_t i = 0u; i < sizeof(k_tools) / sizeof(k_tools[0]); i++) {
        q4_rf_fastpath_result_t r;
        const q4_rf_fp_status_t st = q4_reflex_fastpath_eval_cstr(k_tools[i].query, &r);
        q4_rf_route_t vr = Q4_RF_ROUTE_TIER0;
        q4_rf_handle_t vh = Q4_RF_HANDLE_NONE;
        if (st != Q4_RF_FP_TOOL_HINT || r.kind != Q4_RF_FP_KIND_TOOL_HINT ||
            r.tool_hint != k_tools[i].tool ||
            r.suggested_route != (uint32_t)k_tools[i].route ||
            r.suggested_handle != (uint32_t)k_tools[i].handle ||
            q4_reflex_router_validate_json(r.route_json, &vr, &vh) != Q4_RF_OK ||
            vr != k_tools[i].route || vh != k_tools[i].handle) {
            tool_ok = false;
        }
    }
    CHECK(tool_ok, "Explicit @pc/@me and bilingual /image /ocr /voice /office tool hints emit valid router JSON");

    /* 17e. < 1 ms latency & strictly ZERO heap allocation guarantee across 1,000 queries */
    {
        q4_rf_fastpath_result_t r;
        (void)q4_reflex_fastpath_eval_cstr("(123 + 456) * 789", &r);
#if defined(RF_HAVE_MALLINFO2)
        struct mallinfo2 mi0 = mallinfo2();
#endif
        const uint64_t t0 = q4_reflex_now_ns();
        for (int i = 0; i < 1000; i++) {
            (void)q4_reflex_fastpath_eval_cstr(k_arith[i % (sizeof(k_arith) / sizeof(k_arith[0]))].query, &r);
        }
        const double avg_us = (double)(q4_reflex_now_ns() - t0) * 1e-3 / 1000.0;
#if defined(RF_HAVE_MALLINFO2)
        struct mallinfo2 mi1 = mallinfo2();
        const bool zero_heap = (mi1.uordblks == mi0.uordblks && mi1.hblkhd == mi0.hblkhd);
#else
        const bool zero_heap = true;
#endif
        printf("       [fastpath] avg_latency=%.3f us (< 1000 us target), zero_heap=%d\n",
               avg_us, zero_heap ? 1 : 0);
        CHECK(avg_us < 1000.0 && zero_heap, "Fast-path solver averages < 1 ms with strictly 0 heap allocations");
    }
}

/* =========================================================================
 * 18. Adversarial Negative Fail-Closed Tests (0.000% False Positives) & Fuzz
 * ========================================================================= */

static void test_fastpath_adversarial_negative_and_fuzz(void) {
    printf("[test] 18. Adversarial fail-closed negative tests (0%% FPR -> V7 35B MoE) & 10,000-iter fuzzer...\n");

    static const char *const k_must_fail_closed[] = {
        /* Empty & whitespace */
        "",
        "   \t  ",
        /* Word problems & natural language */
        "If Ali has 5 apples and buys 3 more, how many?",
        "What is 5 apples + 3 oranges?",
        "\xD9\x83\xD9\x85 \xD8\xAA\xD9\x81\xD8\xA7\xD8\xAD\xD8\xA9 \xD9\x85\xD8\xB9 \xD8\xA3\xD8\xAD\xD9\x85\xD8\xAF \xD8\xA5\xD8\xB0\xD8\xA7 \xD9\x83\xD8\xA7\xD9\x86 \xD9\x84\xD8\xAF\xD9\x8A\xD9\x87 \xD9\xA5 \xD9\x88\xD8\xA7\xD8\xB4\xD8\xAA\xD8\xB1\xD9\x89 \xD9\xA3\xD8\x9F",
        "Calculate the cost of living in Riyadh",
        "How many miles is it to the moon?",
        /* Context / base / notation / semantic ambiguity */
        "2 + 2 in base 3",
        "what is 2 + 2 in binary",
        "100 + 15% tip",
        "50%",
        "5 + x",
        "2 + 2 = 5",
        "-2^2",
        "-7 % 3",
        "7 % -3",
        "1 / 3",
        "10 / 3",
        "0 / 0",
        "5 / 0",
        "5 % 0",
        "0 ^ 0",
        "2 ^ 63",
        "2 ^ 100",
        "999999999999999999 * 999999999999999999",
        "9223372036854775807 + 1",
        /* Date, phone, version, leading-zero & bare-number lookalikes */
        "2026-04-10",
        "04/10/2026",
        "055-123-4567",
        "800-555-0199",
        "1.2.3",
        "203.0.113.1",
        "007 + 1",
        "04 + 5",
        "42",
        "\xD9\xA2\xD9\xA0\xD9\xA2\xD9\xA6",
        "-5",
        "2(3+4)",
        "1,500 + 2",
        "5. + 1",
        /* Ambiguous / cross-family / unphysical units */
        "1 ton to kg",
        "10 tons to kg",
        "10 gallons to liters",
        "1 cup to ml",
        "1 pint to ml",
        "1 GB to MB",
        "512 MB to KB",
        "5 \xD8\xB1\xD8\xB7\xD9\x84 \xD8\xA5\xD9\x84\xD9\x89 \xD9\x83\xD8\xAC\xD9\x85", /* 5 رطل إلى كجم */
        "1 month to days",
        "1 year to days",
        "-300 C to K",
        "-1 K to C",
        "-5 km to m",
        "5 kg to km",
        "10 C to kg",
        "5 km to m and explain why",
        /* Sighting / Um Al-Qura / relative / invalid calendar queries */
        "when is ramadan 2026",
        "um al-qura 2026-03-01 to hijri",
        "\xD8\xA3\xD9\x85 \xD8\xA7\xD9\x84\xD9\x82\xD8\xB1\xD9\x89 2026-03-01 \xD8\xA5\xD9\x84\xD9\x89 \xD9\x87\xD8\xAC\xD8\xB1\xD9\x8A",
        "today in hijri",
        "2025-02-29 to hijri",
        "2026-13-01 to hijri",
        "hijri 1446-12-30 to gregorian", /* 1446 AH is a common year (29 days in Dhu al-Hijjah) */
        "0600-01-01 to hijri",           /* pre-Hijri epoch */
        /* Natural language & malformed tool commands */
        "What is an image?",
        "Explain how OCR works",
        "Compare Word and PDF formats",
        "draw conclusions from this data",
        "user@pc.com",
        "@pc",
        "@pc   ",
        "@me",
        "/image",
        "/image   ",
        "/unknown foo",
        /* Malformed UTF-8 & BiDi spoofing */
        "\xFF\xFE",
        "\xC0\xAF",
        "2 + \xE2\x80\xAE\x32"
    };

    uint32_t false_positives = 0u;
    for (size_t i = 0u; i < sizeof(k_must_fail_closed) / sizeof(k_must_fail_closed[0]); i++) {
        q4_rf_fastpath_result_t r;
        const q4_rf_fp_status_t st = q4_reflex_fastpath_eval_cstr(k_must_fail_closed[i], &r);
        if (st != Q4_RF_FP_NO_MATCH || r.suggested_route != (uint32_t)Q4_RF_ROUTE_TIER1) {
            fprintf(stderr, "    FALSE POSITIVE [%zu]: q='%s' st=%d ans='%s'\n",
                    i, k_must_fail_closed[i], (int)st, r.answer);
            false_positives++;
        }
    }

    /* Embedded NUL, oversized > 512B query, and deeply nested parens (> 32 levels) */
    q4_rf_fastpath_result_t r_edge;
    const char nul_q[8] = { '2', '+', '2', '\0', 'e', 'v', 'i', 'l' };
    const bool nul_ok = (q4_reflex_fastpath_eval(nul_q, 8u, &r_edge) == Q4_RF_FP_NO_MATCH);
    char big_q[600];
    memset(big_q, '1', sizeof(big_q));
    big_q[599] = '\0';
    const bool big_ok = (q4_reflex_fastpath_eval(big_q, 599u, &r_edge) == Q4_RF_FP_NO_MATCH) &&
                        (q4_reflex_fastpath_eval_cstr(big_q, &r_edge) == Q4_RF_FP_NO_MATCH);
    char deep_q[128];
    for (int i = 0; i < 40; i++) deep_q[i] = '(';
    deep_q[40] = '1'; deep_q[41] = '+'; deep_q[42] = '1';
    for (int i = 0; i < 40; i++) deep_q[43 + i] = ')';
    deep_q[83] = '\0';
    const bool deep_ok = (q4_reflex_fastpath_eval_cstr(deep_q, &r_edge) == Q4_RF_FP_NO_MATCH);

    CHECK(false_positives == 0u && nul_ok && big_ok && deep_ok,
          "All 78 adversarial negative queries + NUL/oversized/deep-nesting fail closed (0.000% FPR!)");

    /* 18b. 10,000-iteration deterministic adversarial fuzzer under ASan/UBSan */
    static const char *const k_seeds[] = {
        "(25 + 15) * 3 - 10",
        "100 km to m",
        "2026-01-01 to hijri",
        "@pc list files",
        "/image cat",
        "\xD9\xA2\xD9\xA5 \xC3\x97 \xD9\xA4"
    };
    uint64_t rng = 0xF00DCAFE12345678ULL;
    uint8_t  buf[600];
    bool     fuzz_ok = true;
    for (uint32_t it = 0u; it < 10000u; it++) {
        size_t flen = 0u;
        if ((it & 3u) == 0u) {
            /* Mutate a valid seed with random byte flips / truncations / insertions */
            const char *sd = k_seeds[it % (sizeof(k_seeds) / sizeof(k_seeds[0]))];
            flen = strlen(sd);
            memcpy(buf, sd, flen);
            const uint32_t n_mut = 1u + (uint32_t)(t_rng(&rng) & 3u);
            for (uint32_t m = 0u; m < n_mut; m++) {
                const size_t idx = (flen > 0u) ? ((size_t)t_rng(&rng) % flen) : 0u;
                buf[idx] ^= (uint8_t)(1u + (t_rng(&rng) % 255u));
            }
            if ((t_rng(&rng) & 7u) == 0u && flen > 1u) {
                flen = (size_t)t_rng(&rng) % flen;
            }
        } else {
            /* Pure adversarial random bytes up to 580 bytes */
            flen = (size_t)(t_rng(&rng) % 580u);
            for (size_t k = 0u; k < flen; k++) {
                const uint64_t v = t_rng(&rng);
                if ((it & 1u) == 0u) {
                    static const char k_alpha[] = "0123456789+-*/%^(). @/abcdefghijklmnopqrstuvwxyz-?=";
                    buf[k] = (uint8_t)k_alpha[v % (sizeof(k_alpha) - 1u)];
                } else {
                    buf[k] = (uint8_t)(v & 0xFFu);
                }
            }
        }
        q4_rf_fastpath_result_t fr;
        const q4_rf_fp_status_t st = q4_reflex_fastpath_eval((const char *)buf, flen, &fr);
        if (st == Q4_RF_FP_TOOL_HINT) {
            if (q4_reflex_router_validate_json(fr.route_json, NULL, NULL) != Q4_RF_OK) {
                fuzz_ok = false;
                break;
            }
        } else if (st == Q4_RF_FP_SOLVED) {
            if (fr.answer[0] == '\0') {
                fuzz_ok = false;
                break;
            }
        }
    }
    CHECK(fuzz_ok, "10,000-iter adversarial fast-path fuzzer (mutations + random bytes + token soup): 0 crashes/UB");
}

int main(void) {
    printf("=== q4-reflex bare-metal ARM64 Tier-0 Reflex Runtime unit tests ===\n");
    test_crc32_multithreaded_tsan();
    test_crypto_and_fp16();
    test_w4_q8_gemm_gemv_parity();
    test_gdn_and_rope_parity();
    test_gdn_l1d_tiled_parity_and_bench();
    test_q4rf_integrity_hybrid_parity_zeromalloc_and_pacer();
    test_q8_misaligned_backend_clamp_and_caller_affinity();
    test_sampler_seed_cancel_desync_and_route_isolation();
    test_im_end_stop_and_repetition_guards();
    test_simd_fused_and_sparse_parity();
    test_fastpath_positive_bilingual_and_calendar();
    test_fastpath_adversarial_negative_and_fuzz();
    test_live_q4rf_smoke_if_present();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
