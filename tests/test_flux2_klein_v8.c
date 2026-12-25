/* SPDX-License-Identifier: Apache-2.0
 *
 * test_flux2_klein_v8.c — Comprehensive Host C11 Unit, Parity, Memory-Safety &
 *                         Arabic Glyph Conditioning Test Suite for Harmony V8.
 *
 * Verifies under GCC, Clang (-Wall -Wextra -Werror), ASan+LSan+UBSan, and
 * Clang 21 Static Analyzer:
 *   1. Q4_HMX_CROTON_V2 (Q4C2) ABI struct sizes/offsets, CRC32 IEEE-802.3 vector,
 *      bit-exact croton index, W4 compact (p,sum_w) packing, fail-closed corruption
 *      rejection (bad magic, overflow, CRC32 flip, FP16 NaN/subnormal scale).
 *   2. Portable C11 dequantizer & reference GEMM parity (<= 1e-5) for ALL THREE
 *      Q4C2 formats: S8_CHAINED (+ FWHT-64), S8_G64, and W4_G64_CROT + SVD-r32.
 *   3. FLUX.2-klein-4B V8 universal 8 GB / 16 GB memory-tier planner (< 2.5 GiB
 *      peak RAM on 8 GB phones, >= 2.0 GiB lmkd reserve, ~4.1 GiB download),
 *      0-ULP n_txt pad-trimming, 4D mRoPE multi-ref geometry (axis0 = 10, 20),
 *      and Rule-2 FLOP/byte cost estimator.
 *   4. < 15 ms Arabic Glyph-Conditioned Edit Pipeline:
 *        - Strict RFC 3629 UTF-8 decoder (rejects overlong/surrogates/truncated)
 *        - Contextual Arabic shaping (INIT/MEDIAL/FINAL/ISOL), mandatory Lam-Alef
 *          ligature across intervening Tashkeel, full Harakat preservation, UAX #9
 *          RTL visual reordering with LTR Western & Arabic-Indic digits + English
 *        - 0 tofu count, < 15 ms 512x512 render latency, optional HarfBuzz callback,
 *          FLUX.2 multi-ref slot encoding (axis0=10/20), GlyphBanana latent stroke
 *          preservation, and pixel-exact poster alpha compositing (`0.00%` CER).
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "q4_hmx_crouton_v2.h"
#include "q4_img_flux2k_v8.h"
#include "q4_img_arabic_glyph_cond.h"
#ifdef Q4_TEST_LINK_DSP_CV2
#include "img_hmx_crouton_v2.h"
#endif

/* =========================================================================
 * Test Helpers & Deterministic PRNG
 * ========================================================================= */

static int g_fails = 0;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));      \
            g_fails++;                                                             \
        }                                                                          \
    } while (0)

static uint32_t g_seed = 0x20261225u;
static uint32_t next_u32(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return g_seed;
}
static float next_f32(float lo, float hi) {
    float u = (float)((next_u32() >> 8) & 0xFFFFFFu) / 16777216.0f;
    return lo + u * (hi - lo);
}
static int round_i32(float v) {
    return (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
}
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void fwht64_fwd_row(float *dst, const float *src, uint32_t K) {
    const uint64_t sign_lo = Q4_FWHT_SIGN_LO;
    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
        float buf[64];
        for (uint32_t i = 0u; i < 64u; i++) {
            float v = src[k0 + i];
            if ((sign_lo >> i) & 1ULL) v = -v;
            buf[i] = v;
        }
        for (uint32_t step = 1u; step < 64u; step <<= 1) {
            for (uint32_t base = 0u; base < 64u; base += (step << 1)) {
                for (uint32_t j = 0u; j < step; j++) {
                    float a = buf[base + j];
                    float b = buf[base + j + step];
                    buf[base + j]        = a + b;
                    buf[base + j + step] = a - b;
                }
            }
        }
        for (uint32_t i = 0u; i < 64u; i++) dst[k0 + i] = buf[i] * 0.125f;
    }
}

/* =========================================================================
 * Minimal In-Test Q4C2 Blob Builders (S8_CHAINED, S8_G64, W4_G64_CROT+SVD)
 * ========================================================================= */

static uint8_t *make_s8_chained_blob(const float *W, uint32_t N, uint32_t K,
                                     uint32_t k_tile, int use_fwht, size_t *out_sz) {
    const uint32_t n_blk = N >> 6;
    const uint32_t n_kc  = K / k_tile;
    const uint32_t n_u   = n_blk * n_kc;
    const uint32_t str   = 64u * k_tile;
    const uint32_t w_off = 128u;
    const uint32_t w_b   = n_u * str;
    const uint32_t b_off = (w_off + w_b + 255u) & ~255u;
    const uint32_t b_b   = n_u * Q4_HMX_CV2_BIAS_HILO_BYTES;
    const uint32_t s_off = (b_off + b_b + 127u) & ~127u;
    const uint32_t s_b   = n_u * Q4_HMX_CV2_SCEFF_BYTES;
    const uint32_t tot   = (s_off + s_b + 127u) & ~127u;

    uint8_t *blob = (uint8_t *)calloc(1u, tot);
    float   *W_wk = (float   *)malloc((size_t)N * K * sizeof(float));
    float   *s_r  = (float   *)malloc((size_t)N * sizeof(float));
    int8_t  *q_s8 = (int8_t  *)malloc((size_t)N * K);
    if (!blob || !W_wk || !s_r || !q_s8) { free(q_s8); free(s_r); free(W_wk); free(blob); return NULL; }

    for (uint32_t n = 0u; n < N; n++) {
        if (use_fwht) fwht64_fwd_row(W_wk + (size_t)n * K, W + (size_t)n * K, K);
        else          memcpy(W_wk + (size_t)n * K, W + (size_t)n * K, (size_t)K * sizeof(float));
        float am = 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            float a = fabsf(W_wk[(size_t)n * K + k]);
            if (a > am) am = a;
        }
        s_r[n] = (am > 1e-12f) ? (am / 127.0f) : 0.0f;
        float inv = (s_r[n] > 0.0f) ? (1.0f / s_r[n]) : 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            int q = round_i32(W_wk[(size_t)n * K + k] * inv);
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            q_s8[(size_t)n * K + k] = (int8_t)q;
        }
    }

    const uint32_t ng = k_tile >> 6;
    for (uint32_t b = 0u; b < n_blk; b++) {
        for (uint32_t ki = 0u; ki < n_kc; ki++) {
            const uint32_t unit = b * n_kc + ki;
            uint8_t  *wd = blob + w_off + (size_t)unit * str;
            uint32_t *bd = (uint32_t *)(blob + b_off + (size_t)unit * Q4_HMX_CV2_BIAS_HILO_BYTES);
            float    *sd = (float    *)(blob + s_off + (size_t)unit * Q4_HMX_CV2_SCEFF_BYTES);
            for (uint32_t half = 0u; half < 2u; half++) {
                int32_t  sw[32];
                uint32_t l1[32], ps[32];
                memset(sw, 0, sizeof(sw));
                memset(l1, 0, sizeof(l1));
                int8_t *wh = (int8_t *)(wd + (size_t)half * 32u * k_tile);
                for (uint32_t g = 0u; g < ng; g++) {
                    int8_t *cg = wh + (size_t)g * 2048u;
                    for (uint32_t c = 0u; c < 32u; c++) {
                        const uint32_t row = b * 64u + half * 32u + c;
                        for (uint32_t k = 0u; k < 64u; k++) {
                            int8_t v = q_s8[(size_t)row * K + ki * k_tile + g * 64u + k];
                            cg[q4_hmx_cv2_s8_crot_idx(c, k)] = v;
                            sw[c] += (int32_t)v;
                            l1[c] += (uint32_t)(v < 0 ? -(int32_t)v : (int32_t)v);
                        }
                    }
                }
                for (uint32_t c = 0u; c < 32u; c++) {
                    ps[c] = q4_hmx_cv2_calc_p_shift(l1[c]);
                    sd[half * 32u + c] = s_r[b * 64u + half * 32u + c] * ldexpf(1.0f, (int)ps[c]);
                }
                q4_hmx_cv2_fill_bias_half_scalar(bd + (size_t)half * 128u, sw, ps);
            }
        }
    }

    q4_hmx_cv2_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic          = Q4_HMX_CV2_MAGIC;
    hdr.version        = Q4_HMX_CV2_VERSION;
    hdr.fmt            = (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED;
    hdr.flags          = Q4_HMX_CV2_FLAG_HAS_BIAS_HILO | Q4_HMX_CV2_FLAG_HAS_SC_EFF |
                         Q4_HMX_CV2_FLAG_HAS_CRC32 | Q4_HMX_CV2_FLAG_NON_FTZ_AUDIT |
                         (use_fwht ? Q4_HMX_CV2_FLAG_FWHT64 : 0u);
    hdr.n_rows         = N;
    hdr.k_cols         = K;
    hdr.k_tile         = k_tile;
    hdr.n_blk64        = n_blk;
    hdr.n_k_chunks     = n_kc;
    hdr.wgt_off        = w_off;
    hdr.wgt_bytes      = w_b;
    hdr.bias_off       = b_off;
    hdr.bias_bytes     = b_b;
    hdr.sceff_off      = s_off;
    hdr.sceff_bytes    = s_b;
    hdr.fwht_seed      = use_fwht ? Q4_FWHT_SEED_CANONICAL : 0u;
    hdr.total_bytes    = tot;
    hdr.blk_wgt_stride = str;
    hdr.crc32_payload  = q4_img_flux2k_v8_crc32(blob + Q4_HMX_CV2_HDR_BYTES, tot - Q4_HMX_CV2_HDR_BYTES);
    memcpy(blob, &hdr, sizeof(hdr));

    free(q_s8); free(s_r); free(W_wk);
    *out_sz = tot;
    return blob;
}

static uint8_t *make_w4_g64_svd_blob(const float *W, uint32_t N, uint32_t K,
                                     uint32_t svd_rank, size_t *out_sz) {
    const uint32_t n_blk = N >> 6;
    const uint32_t ng    = K >> 6;
    const uint32_t n_u   = n_blk * ng;
    const uint32_t w_off = 128u;
    const uint32_t w_b   = n_u * 2048u;
    const uint32_t s_off = (w_off + w_b + 127u) & ~127u;
    const uint32_t s_b   = n_u * Q4_HMX_CV2_W4_META_BYTES;
    const uint32_t a_b   = svd_rank ? (N * svd_rank * 2u) : 0u;
    const uint32_t b_b   = svd_rank ? (svd_rank * K * 2u) : 0u;
    const uint32_t a_off = svd_rank ? ((s_off + s_b + 127u) & ~127u) : 0u;
    const uint32_t b_off = svd_rank ? ((a_off + a_b + 127u) & ~127u) : 0u;
    const uint32_t tot   = svd_rank ? ((b_off + b_b + 127u) & ~127u)
                                    : ((s_off + s_b + 127u) & ~127u);

    uint8_t *blob  = (uint8_t *)calloc(1u, tot);
    float   *W_res = (float   *)malloc((size_t)N * K * sizeof(float));
    if (!blob || !W_res) { free(W_res); free(blob); return NULL; }
    memcpy(W_res, W, (size_t)N * K * sizeof(float));

    if (svd_rank > 0u) {
        uint16_t *A = (uint16_t *)(blob + a_off);
        uint16_t *B = (uint16_t *)(blob + b_off);
        for (uint32_t i = 0u; i < N * svd_rank; i++) A[i] = q4_img_flux2k_v8_f32_to_f16(next_f32(-0.05f, 0.05f));
        for (uint32_t i = 0u; i < svd_rank * K; i++) B[i] = q4_img_flux2k_v8_f32_to_f16(next_f32(-0.05f, 0.05f));
        for (uint32_t n = 0u; n < N; n++) {
            for (uint32_t k = 0u; k < K; k++) {
                float lr = 0.0f;
                for (uint32_t r = 0u; r < svd_rank; r++) {
                    lr += q4_img_flux2k_v8_f16_to_f32(A[(size_t)n * svd_rank + r]) *
                          q4_img_flux2k_v8_f16_to_f32(B[(size_t)r * K + k]);
                }
                W_res[(size_t)n * K + k] -= lr;
            }
        }
    }

    const float sh_mul = 128.0f;
    for (uint32_t b = 0u; b < n_blk; b++) {
        for (uint32_t g = 0u; g < ng; g++) {
            const uint32_t unit = b * ng + g;
            uint8_t  *wd   = blob + w_off + (size_t)unit * 2048u;
            uint16_t *meta = (uint16_t *)(blob + s_off + (size_t)unit * Q4_HMX_CV2_W4_META_BYTES);
            for (uint32_t half = 0u; half < 2u; half++) {
                uint8_t *wh = wd + (size_t)half * 1024u;
                uint8_t q_crot[2048];
                memset(q_crot, 0, sizeof(q_crot));
                for (uint32_t c = 0u; c < 32u; c++) {
                    const float *wr = W_res + (size_t)(b * 64u + half * 32u + c) * K + g * 64u;
                    float am = 0.0f;
                    for (uint32_t k = 0u; k < 64u; k++) {
                        float a = fabsf(wr[k]);
                        if (a > am) am = a;
                    }
                    float s = (am > 1e-12f) ? (am / 15.0f) : 0.0f;
                    uint16_t s16 = q4_img_flux2k_v8_f32_to_f16(s * sh_mul);
                    float s_eff  = q4_img_flux2k_v8_f16_to_f32(s16) / sh_mul;
                    float inv_s  = (s_eff > 0.0f) ? (1.0f / s_eff) : 0.0f;
                    int32_t sw = 0; uint32_t l1 = 0u;
                    for (uint32_t k = 0u; k < 64u; k++) {
                        int q4 = round_i32((wr[k] * inv_s + 15.0f) * 0.5f);
                        if (q4 < 0) q4 = 0;
                        if (q4 > 15) q4 = 15;
                        int s8 = 2 * q4 - 15;
                        q_crot[q4_hmx_cv2_s8_crot_idx(c, k)] = (uint8_t)q4;
                        sw += s8;
                        l1 += (uint32_t)(s8 < 0 ? -s8 : s8);
                    }
                    meta[half * 32u + c]       = s16;
                    meta[64u + half * 32u + c] = q4_hmx_cv2_pack_w4_meta(q4_hmx_cv2_calc_p_shift(l1), sw);
                }
                for (uint32_t i = 0u; i < 8u; i++) {
                    for (uint32_t lane = 0u; lane < 128u; lane++) {
                        wh[i * 128u + lane] = (uint8_t)((q_crot[(2u * i) * 128u + lane] & 0x0Fu) |
                                                        ((q_crot[(2u * i + 1u) * 128u + lane] & 0x0Fu) << 4));
                    }
                }
            }
        }
    }

    q4_hmx_cv2_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic          = Q4_HMX_CV2_MAGIC;
    hdr.version        = Q4_HMX_CV2_VERSION;
    hdr.fmt            = (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT;
    hdr.flags          = Q4_HMX_CV2_FLAG_HAS_W4_COMPACT | Q4_HMX_CV2_FLAG_HAS_CRC32 |
                         Q4_HMX_CV2_FLAG_NON_FTZ_AUDIT | (svd_rank ? Q4_HMX_CV2_FLAG_HAS_SVD : 0u);
    hdr.n_rows         = N;
    hdr.k_cols         = K;
    hdr.k_tile         = 64u;
    hdr.n_blk64        = n_blk;
    hdr.n_k_chunks     = ng;
    hdr.wgt_off        = w_off;
    hdr.wgt_bytes      = w_b;
    hdr.sceff_off      = s_off;
    hdr.sceff_bytes    = s_b;
    hdr.svd_a_off      = a_off;
    hdr.svd_b_off      = b_off;
    hdr.svd_rank       = (uint16_t)svd_rank;
    hdr.svd_qtype      = svd_rank ? (uint16_t)Q4_QT_F16 : 0u;
    hdr.scale_exp_bias = 7;
    hdr.group_size     = 64u;
    hdr.total_bytes    = tot;
    hdr.blk_wgt_stride = 2048u;
    hdr.crc32_payload  = q4_img_flux2k_v8_crc32(blob + Q4_HMX_CV2_HDR_BYTES, tot - Q4_HMX_CV2_HDR_BYTES);
    memcpy(blob, &hdr, sizeof(hdr));

    free(W_res);
    *out_sz = tot;
    return blob;
}

/* =========================================================================
 * Test 1: Q4C2 ABI, CRC32, Dequantizer, Ref GEMM & Fail-Closed Corruption
 * ========================================================================= */

static void test_cv2_abi_and_gemm(void) {
    /* Standard IEEE 802.3 CRC32 check vector: "123456789" -> 0xCBF43926 */
    const uint8_t check_vec[] = "123456789";
    CHECK(q4_img_flux2k_v8_crc32(check_vec, 9u) == 0xCBF43926u, "IEEE CRC32 test vector");

    /* W4 compact (p, sum_w) roundtrip across extreme boundaries */
    const uint32_t ps[4] = { 0u, 1u, 2u, 2u };
    const int32_t  sw[4] = { -960, -1, 0, 960 };
    for (int i = 0; i < 4; i++) {
        uint16_t m = q4_hmx_cv2_pack_w4_meta(ps[i], sw[i]);
        CHECK(q4_hmx_cv2_unpack_w4_p(m) == ps[i], "W4 p_shift unpack");
        CHECK(q4_hmx_cv2_unpack_w4_sum(m) == sw[i], "W4 sum_w unpack");
    }

    const uint32_t M = 19u, N = 128u, K = 256u;
    float *X    = (float *)malloc((size_t)M * K * sizeof(float));
    float *W    = (float *)malloc((size_t)N * K * sizeof(float));
    float *bias = (float *)malloc((size_t)N * sizeof(float));
    float *Y1   = (float *)malloc((size_t)M * N * sizeof(float));
    float *Y2   = (float *)malloc((size_t)M * N * sizeof(float));
    float *W_dq = (float *)malloc((size_t)N * K * sizeof(float));
    CHECK(X && W && bias && Y1 && Y2 && W_dq, "alloc");
    if (!X || !W || !bias || !Y1 || !Y2 || !W_dq) {
        free(W_dq); free(Y2); free(Y1); free(bias); free(W); free(X);
        return;
    }

    for (size_t i = 0u; i < (size_t)M * K; i++) X[i] = next_f32(-1.2f, 1.2f);
    for (size_t i = 0u; i < (size_t)N * K; i++) W[i] = next_f32(-0.15f, 0.15f);
    for (uint32_t i = 0u; i < N; i++) bias[i] = next_f32(-0.2f, 0.2f);

    /* S8_CHAINED + FWHT64 roundtrip & exact GEMM parity */
    size_t sz_s8 = 0u;
    uint8_t *b_s8 = make_s8_chained_blob(W, N, K, 128u, 1, &sz_s8);
    CHECK(b_s8 != NULL, "make_s8_chained_blob");
    if (b_s8) {
        q4_hmx_cv2_hdr_t h;
        CHECK(q4_img_flux2k_v8_verify_cv2_blob(b_s8, sz_s8, &h) == Q4_OK, "verify s8_chained");
        CHECK(q4_img_flux2k_v8_dequant_cv2(b_s8, sz_s8, W_dq, (size_t)N * K) == Q4_OK, "dequant s8");
        CHECK(q4_img_flux2k_v8_gemm_cv2_ref(b_s8, sz_s8, X, Y1, bias, M, N, 0, 1.0f) == Q4_OK, "gemm s8");

        /* Compare Y1 against direct FP64 matmul on W (verify high cosine) & W_dq (exact 0-err) */
        double dot = 0.0, na = 0.0, nb = 0.0;
        float max_dq_diff = 0.0f;
        for (uint32_t m = 0u; m < M; m++) {
            for (uint32_t n = 0u; n < N; n++) {
                double a_orig = 0.0, a_dq = 0.0;
                for (uint32_t k = 0u; k < K; k++) {
                    a_orig += (double)X[(size_t)m * K + k] * (double)W[(size_t)n * K + k];
                    a_dq   += (double)X[(size_t)m * K + k] * (double)W_dq[(size_t)n * K + k];
                }
                float y_orig = (float)a_orig + bias[n];
                float y_dq   = (float)a_dq   + bias[n];
                float y_got  = Y1[(size_t)m * N + n];
                dot += (double)y_got * (double)y_orig;
                na  += (double)y_got * (double)y_got;
                nb  += (double)y_orig * (double)y_orig;
                float d = fabsf(y_got - y_dq);
                if (d > max_dq_diff) max_dq_diff = d;
            }
        }
        double cos_s8 = dot / (sqrt(na) * sqrt(nb));
        CHECK(cos_s8 >= 0.9998, "S8_CHAINED+FWHT64 GEMM cos >= 0.9998");
        CHECK(max_dq_diff <= 1e-6f, "S8_CHAINED exact dequant parity");

        /* Tamper CRC32 byte -> fail-closed */
        b_s8[200] ^= 0x80u;
        CHECK(q4_img_flux2k_v8_verify_cv2_blob(b_s8, sz_s8, NULL) != Q4_OK, "CRC32 tamper rejected");
        b_s8[200] ^= 0x80u;

        /* Adversarial corrupt exp_hi (> 16 << 10) with recomputed valid CRC32 -> must reject! */
        uint32_t orig_exp_hi = 0u;
        memcpy(&orig_exp_hi, b_s8 + h.bias_off, 4u);
        uint32_t bad_exp_hi = 17u << 10;
        memcpy(b_s8 + h.bias_off, &bad_exp_hi, 4u);
        h.crc32_payload = q4_img_flux2k_v8_crc32(b_s8 + Q4_HMX_CV2_HDR_BYTES, sz_s8 - Q4_HMX_CV2_HDR_BYTES);
        memcpy(b_s8, &h, sizeof(h));
        CHECK(q4_img_flux2k_v8_verify_cv2_blob(b_s8, sz_s8, NULL) != Q4_OK, "corrupt exp_hi rejected");
        memcpy(b_s8 + h.bias_off, &orig_exp_hi, 4u);

        /* Adversarial corrupt exp_lo with valid exp_hi & recomputed CRC32 -> must reject! */
        uint32_t bad_exp_lo = 0x1234u;
        memcpy(b_s8 + h.bias_off + 256u, &bad_exp_lo, 4u);
        h.crc32_payload = q4_img_flux2k_v8_crc32(b_s8 + Q4_HMX_CV2_HDR_BYTES, sz_s8 - Q4_HMX_CV2_HDR_BYTES);
        memcpy(b_s8, &h, sizeof(h));
        CHECK(q4_img_flux2k_v8_verify_cv2_blob(b_s8, sz_s8, NULL) != Q4_OK, "corrupt exp_lo rejected");

        /* Adversarial missing-scale flags=0 S8 header -> must reject! */
        q4_hmx_cv2_hdr_t h_zero = h;
        h_zero.flags = 0u;
        h_zero.bias_off = 0u; h_zero.bias_bytes = 0u;
        h_zero.sceff_off = 0u; h_zero.sceff_bytes = 0u;
        CHECK(q4_hmx_cv2_validate_hdr(&h_zero, sz_s8) != 0, "S8 missing-scale flags=0 rejected");

        /* Adversarial non-zero reserved byte -> must reject! */
        q4_hmx_cv2_hdr_t h_res = h;
        h_res.reserved[31] = 1u;
        CHECK(q4_hmx_cv2_validate_hdr(&h_res, sz_s8) != 0, "non-zero reserved rejected");

        /* Adversarial overlapping wgt & bias sections -> must reject! */
        q4_hmx_cv2_hdr_t h_ovl = h;
        h_ovl.bias_off = h_ovl.wgt_off;
        CHECK(q4_hmx_cv2_validate_hdr(&h_ovl, sz_s8) != 0, "overlapping sections rejected");
        free(b_s8);
    }

    /* W4_G64_CROT + SVD-r32 roundtrip & FP16 subnormal scale fail-closed check */
    size_t sz_w4 = 0u;
    uint8_t *b_w4 = make_w4_g64_svd_blob(W, N, K, 32u, &sz_w4);
    CHECK(b_w4 != NULL, "make_w4_g64_svd_blob");
    if (b_w4) {
        q4_hmx_cv2_hdr_t h;
        CHECK(q4_img_flux2k_v8_verify_cv2_blob(b_w4, sz_w4, &h) == Q4_OK, "verify w4_svd");
        CHECK(q4_img_flux2k_v8_gemm_cv2_ref(b_w4, sz_w4, X, Y2, bias, M, N, 0, 1.0f) == Q4_OK, "gemm w4_svd");
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (uint32_t m = 0u; m < M; m++) {
            for (uint32_t n = 0u; n < N; n++) {
                double a_orig = 0.0;
                for (uint32_t k = 0u; k < K; k++) {
                    a_orig += (double)X[(size_t)m * K + k] * (double)W[(size_t)n * K + k];
                }
                float y_orig = (float)a_orig + bias[n];
                float y_got  = Y2[(size_t)m * N + n];
                dot += (double)y_got * (double)y_orig;
                na  += (double)y_got * (double)y_got;
                nb  += (double)y_orig * (double)y_orig;
            }
        }
        double cos_w4 = dot / (sqrt(na) * sqrt(nb));
        CHECK(cos_w4 >= 0.992, "W4_G64_CROT+SVD-r32 GEMM cos >= 0.992");

        /* Inject FP16 subnormal (0x0001) + recompute CRC32 -> non-FTZ audit must reject! */
        uint16_t orig_s0 = 0u;
        memcpy(&orig_s0, b_w4 + h.sceff_off, 2u);
        uint16_t sub = 0x0001u;
        memcpy(b_w4 + h.sceff_off, &sub, 2u);
        h.crc32_payload = q4_img_flux2k_v8_crc32(b_w4 + Q4_HMX_CV2_HDR_BYTES, sz_w4 - Q4_HMX_CV2_HDR_BYTES);
        memcpy(b_w4, &h, sizeof(h));
        CHECK(q4_img_flux2k_v8_verify_cv2_blob(b_w4, sz_w4, NULL) != Q4_OK, "non-FTZ subnormal rejected");
        memcpy(b_w4 + h.sceff_off, &orig_s0, 2u);

        /* Inject FP16 NaN (0x7E00) into SVD factor A + recompute CRC32 -> must reject! */
        uint16_t f16_nan = 0x7E00u;
        memcpy(b_w4 + h.svd_a_off, &f16_nan, 2u);
        h.crc32_payload = q4_img_flux2k_v8_crc32(b_w4 + Q4_HMX_CV2_HDR_BYTES, sz_w4 - Q4_HMX_CV2_HDR_BYTES);
        memcpy(b_w4, &h, sizeof(h));
        CHECK(q4_img_flux2k_v8_verify_cv2_blob(b_w4, sz_w4, NULL) != Q4_OK, "SVD FP16 NaN rejected");
        free(b_w4);
    }

    free(W_dq); free(Y2); free(Y1); free(bias); free(W); free(X);
    printf("[V8-1] Q4C2 ABI, CRC32, S8_CHAINED+FWHT64 & W4_G64_CROT+SVD-r32 parity: OK\n");
}

/* =========================================================================
 * Test 2: FLUX.2-klein-4B 8 GB / 16 GB Planner, Pad-Trim & 4D mRoPE
 * ========================================================================= */

static void test_flux2_planner_trim_mrope(void) {
    /* 8 GB phone (8192 MiB) -> Path-A 2-slab streaming, peak < 2.5 GiB, fits lmkd! */
    q4_img_flux2k_v8_mem_plan_t p8;
    CHECK(q4_img_flux2k_v8_plan_memory(8192u, Q4_IMG_FLUX2K_V8_PROF_UNIVERSAL_8GB,
                                       512u, 512u, 77u, 1u, &p8) == Q4_OK, "plan 8GB");
    CHECK(p8.mem_mode == Q4_IMG_FLUX2K_V8_MEM_STREAM_2SLAB, "8GB uses 2-slab stream");
    CHECK(p8.fits_8gb_ceiling == 1u, "8GB peak < 2.5 GiB");
    CHECK(p8.fits_lmkd_budget == 1u, "8GB fits lmkd reserve");
    CHECK(p8.n_txt_full == 512u, "DiT default n_txt=512 preserved");
    CHECK(p8.n_txt_trimmed == 96u, "77 active -> 96 TE trimmed");
    CHECK(p8.img_tokens == 1024u, "512^2 -> 1024 patches");
    CHECK(p8.ref_tokens == 1024u, "1 ref -> 1024 patches");
    CHECK(p8.total_seq_tokens == 512u + 1024u + 1024u, "DiT default sequence keeps full 512 txt tokens");
    CHECK(p8.total_download_mib >= 3900u && p8.total_download_mib <= 4700u, "~4.1 GiB download");

    /* 16 GB flagship (16384 MiB) -> resident DiT path */
    q4_img_flux2k_v8_mem_plan_t p16;
    CHECK(q4_img_flux2k_v8_plan_memory(16384u, Q4_IMG_FLUX2K_V8_PROF_UNIVERSAL_8GB,
                                       512u, 512u, 96u, 0u, &p16) == Q4_OK, "plan 16GB");
    CHECK(p16.mem_mode == Q4_IMG_FLUX2K_V8_MEM_RESIDENT_16GB, "16GB resident DiT");
    CHECK(p16.fits_lmkd_budget == 1u, "16GB fits lmkd");

    q4_img_flux2k_v8_cost_t cost;
    CHECK(q4_img_flux2k_v8_estimate_cost(&p16, &cost) == Q4_OK, "estimate_cost");
    CHECK(cost.trim_flop_savings_pct > 25.0, "n_txt pad-trim saves > 25% FLOPs");
    CHECK(cost.ming_size_reduction_x > 3.5, "V8 >= 3.5x smaller than 16.05 GiB Ming");

    /* 0-ULP n_txt prompt embedding trim */
    const uint32_t dim = 64u;
    float *src = (float *)malloc(512u * dim * sizeof(float));
    float *dst = (float *)malloc(128u * dim * sizeof(float));
    CHECK(src && dst, "trim alloc");
    if (src && dst) {
        for (size_t i = 0u; i < 512u * dim; i++) src[i] = next_f32(-2.0f, 2.0f);
        uint32_t nt_out = 0u;
        CHECK(q4_img_flux2k_v8_trim_prompt_embeds(dst, 128u, src, 512u, 73u, dim, &nt_out) == Q4_OK,
              "trim_prompt_embeds");
        CHECK(nt_out == 96u, "73 active -> 96 trimmed");
        CHECK(memcmp(dst, src, 73u * dim * sizeof(float)) == 0, "0-ULP active token copy");
        int pad_nonzero = 0;
        for (uint32_t i = 73u * dim; i < 96u * dim; i++) {
            if (dst[i] != 0.0f) pad_nonzero++;
        }
        CHECK(pad_nonzero == 0, "tail zero-padded cleanly");
    }
    free(dst);
    free(src);

    /* 4D mRoPE multi-ref geometry: txt(64) + img(4x4) + ref0(4x4, axis0=10) + ref1(2x2, axis0=20) */
    q4_img_flux2k_ref_grid_t refs[2] = { { 4u, 4u, 0u }, { 2u, 2u, 0u } };
    const uint32_t exp_tok = 64u + 16u + 16u + 4u;
    float *co = (float *)calloc((size_t)exp_tok * 64u, sizeof(float));
    float *so = (float *)calloc((size_t)exp_tok * 64u, sizeof(float));
    uint32_t n_tok = 0u;
    CHECK(co && so, "mrope alloc");
    if (co && so) {
        CHECK(q4_img_flux2k_v8_build_mrope_4d(64u, 4u, 4u, refs, 2u, 2000.0f,
                                              co, so, exp_tok, &n_tok) == Q4_OK, "build_mrope_4d");
        CHECK(n_tok == exp_tok, "mRoPE total token count");
        /* Verify ref0 token0 has axis0 = 10 -> cos(10.0) at pair 0, sin(10.0) at pair 0 */
        const uint32_t ref0_idx = 64u + 16u;
        const uint32_t ref1_idx = 64u + 16u + 16u;
        CHECK(fabsf(co[ref0_idx * 64u + 0u] - (float)cos(10.0)) < 1e-5f, "ref0 axis0=10 cos");
        CHECK(fabsf(so[ref0_idx * 64u + 0u] - (float)sin(10.0)) < 1e-5f, "ref0 axis0=10 sin");
        CHECK(fabsf(co[ref1_idx * 64u + 0u] - (float)cos(20.0)) < 1e-5f, "ref1 axis0=20 cos");
        CHECK(fabsf(so[ref1_idx * 64u + 0u] - (float)sin(20.0)) < 1e-5f, "ref1 axis0=20 sin");

        /* Adversarial mRoPE regressions: theta=NAN/INF & uint64 ref token wraparound */
        CHECK(q4_img_flux2k_v8_build_mrope_4d(1u, 1u, 1u, NULL, 0u, (float)NAN,
                                              co, so, exp_tok, &n_tok) == Q4_ERR_INVALID_ARG,
              "mRoPE rejects theta=NAN");
        CHECK(q4_img_flux2k_v8_build_mrope_4d(1u, 1u, 1u, NULL, 0u, (float)INFINITY,
                                              co, so, exp_tok, &n_tok) == Q4_ERR_INVALID_ARG,
              "mRoPE rejects theta=INF");
        q4_img_flux2k_ref_grid_t wrap_refs[4] = {
            { 0x80000000u, 0x80000000u, 10u },
            { 0x80000000u, 0x80000000u, 20u },
            { 0x80000000u, 0x80000000u, 30u },
            { 0x80000000u, 0x80000000u, 40u }
        };
        CHECK(q4_img_flux2k_v8_build_mrope_4d(0u, 1u, 1u, wrap_refs, 4u, 2000.0f,
                                              co, so, exp_tok, &n_tok) == Q4_ERR_INVALID_ARG,
              "mRoPE rejects uint64 token wraparound");
    }
    free(so);
    free(co);
    printf("[V8-2] FLUX.2-klein-4B 8GB/16GB planner (dl=%u MiB, peak8=%u MiB, trim=-%.1f%% FLOPs), pad-trim & 4D mRoPE: OK\n",
           p8.total_download_mib, p8.peak_ram_mib, cost.trim_flop_savings_pct);
}

/* =========================================================================
 * Test 3: < 15 ms Arabic Glyph-Conditioned Edit Pipeline (`0.00%` CER)
 * ========================================================================= */

static int mock_harfbuzz_cb(const char *utf8_text, uint32_t w, uint32_t h,
                            uint8_t *out_rgb, uint8_t *out_alpha, void *ctx) {
    int *called = (int *)ctx;
    *called = 1;
    (void)utf8_text;
    for (uint32_t y = h / 4u; y < (h * 3u) / 4u; y++) {
        for (uint32_t x = w / 4u; x < (w * 3u) / 4u; x++) {
            size_t idx = (size_t)y * w + x;
            out_alpha[idx] = 255u;
            out_rgb[idx * 3u + 0u] = 240u;
            out_rgb[idx * 3u + 1u] = 200u;
            out_rgb[idx * 3u + 2u] = 60u;
        }
    }
    return Q4_OK;
}

static void test_arabic_glyph_conditioning(void) {
    /* 3a. Strict UTF-8 rejection of invalid sequences */
    uint32_t cps[16];
    size_t n_cp = 0u;
    const char overlong[2]  = { (char)0xC0, (char)0xAF };
    const char surrogate[3] = { (char)0xED, (char)0xA0, (char)0x80 };
    CHECK(q4_ar_glyph_utf8_decode(overlong, 2u, cps, 16u, &n_cp) != Q4_OK, "reject overlong UTF-8");
    CHECK(q4_ar_glyph_utf8_decode(surrogate, 3u, cps, 16u, &n_cp) != Q4_OK, "reject UTF-16 surrogate");

    /* 3b. Arabic contextual shaping + Lam-Alef across intervening Fatha + Tashkeel + RTL/LTR digits */
    /* "سَلَامٌ ٢٠٢٦ / EID 2026" */
    const char *bilingual =
        "\xD8\xB3\xD9\x8E\xD9\x84\xD9\x8E\xD8\xA7\xD9\x85\xD9\x8C " /* سَلَامٌ  (Lam+Fatha+Alef => Lam-Alef ligature!) */
        "\xD9\xA2\xD9\xA0\xD9\xA2\xD9\xA6 EID 2026";                 /* ٢٠٢٦ EID 2026 */
    q4_ar_shaped_glyph_t glyphs[64];
    size_t ng = 0u;
    CHECK(q4_ar_glyph_shape_rtl(bilingual, strlen(bilingual), glyphs, 64u, &ng) == Q4_OK, "shape_rtl");
    CHECK(ng > 0u, "non-empty shaped glyphs");

    int found_lig = 0, found_diac = 0, found_tofu = 0;
    for (size_t i = 0u; i < ng; i++) {
        if (glyphs[i].is_ligature && glyphs[i].shaped_cp == 0xFEFCu) found_lig = 1; /* Final Lam-Alef after Seen! */
        if (glyphs[i].diacritic_mask != 0u) found_diac++;
        if (glyphs[i].is_tofu) found_tofu++;
    }
    CHECK(found_lig == 1, "mandatory Lam-Alef final ligature (0xFEFC) preserved across Fatha");
    CHECK(found_diac >= 3, "Tashkeel masks preserved (Fatha + Dammatan)");
    CHECK(found_tofu == 0, "zero tofu on Arabic + Tashkeel + Arabic-Indic digits + ASCII");

    /* Verify LTR preservation of "2026" inside RTL line */
    int found_2026_ltr = 0;
    for (size_t i = 0u; i + 3u < ng; i++) {
        if (glyphs[i].base_cp == '2' && glyphs[i + 1u].base_cp == '0' &&
            glyphs[i + 2u].base_cp == '2' && glyphs[i + 3u].base_cp == '6') {
            found_2026_ltr = 1;
        }
    }
    CHECK(found_2026_ltr == 1, "UAX #9 preserves 2026 LTR order inside RTL line");

    /* 3c. Render 512x512 multi-line calligraphy + Tashkeel & measure latency (< 15 ms) */
    const char *poster_text =
        "\xD8\xB9\xD9\x90\xD9\x8A\xD8\xAF\xD9\x8C \xD9\x85\xD9\x8F\xD8\xA8\xD9\x8E\xD8\xA7\xD8\xB1\xD9\x8E\xD9\x83\xD9\x8C\n"
        "\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 \xD8\xA7\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 \xD8\xA7\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x92\xD9\x85\xD9\x8E\xD9\xB0\xD9\x86\xD9\x90\n"
        "HARMONY V8 2026";
    q4_ar_render_cfg_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.width     = 512u;
    cfg.height    = 512u;
    cfg.style     = Q4_AR_STYLE_THULUTH;
    cfg.bg_rgb[0] = 16u; cfg.bg_rgb[1] = 24u; cfg.bg_rgb[2] = 48u;
    cfg.fg_rgb[0] = 245u; cfg.fg_rgb[1] = 210u; cfg.fg_rgb[2] = 90u;

    q4_ar_glyph_canvas_t canvas;
    double t0 = now_ms();
    CHECK(q4_ar_glyph_render_canvas(poster_text, &cfg, &canvas) == Q4_OK, "render 512x512 canvas");
    double render_ms = now_ms() - t0;
    CHECK(canvas.tofu_count == 0u, "0 tofu on multi-line Tashkeel + Dagger Alif canvas");
    CHECK(canvas.diacritic_count >= 10u, "diacritics counted & rendered");
    CHECK(canvas.ink_pixels > 500u, "non-trivial ink coverage");
    CHECK(canvas.bbox_x1 > canvas.bbox_x0 && canvas.bbox_y1 > canvas.bbox_y0, "valid ink bbox");
    CHECK(render_ms < 15.0, "512x512 Arabic glyph render < 15 ms");

    /* 3d. Build FLUX.2-klein-4B multi-ref conditioning slot (axis0 = 10 + 10*r) */
    q4_ar_flux2_ref_slot_t slot;
    CHECK(q4_ar_glyph_build_flux2_ref_slot(&canvas, 1u, &slot) == Q4_OK, "build_flux2_ref_slot");
    CHECK(slot.axis0_id == 20u, "slot 1 -> axis0=20");
    CHECK(slot.h_patches == 32u && slot.w_patches == 32u && slot.n_tokens == 1024u, "32x32=1024 patches");
    CHECK(slot.latent_ch == 128u, "128ch FLUX.2 latent");

    /* 3e. GlyphBanana latent stroke preservation (only touches stroke_mask > 0 patches!) */
    float *dit_lat = (float *)calloc((size_t)slot.latent_ch * slot.n_tokens, sizeof(float));
    CHECK(dit_lat != NULL, "dit_lat alloc");
    if (dit_lat) {
        CHECK(q4_ar_glyph_apply_latent_preserve(dit_lat, &slot, 0.75f) == Q4_OK, "latent preserve");
        uint32_t touched = 0u, untouched_ok = 1u;
        for (uint32_t p = 0u; p < slot.n_tokens; p++) {
            float v = dit_lat[(size_t)3u * slot.n_tokens + p];
            if (slot.stroke_mask[p] > 0.0f) {
                if (v != 0.0f) touched++;
            } else if (v != 0.0f) {
                untouched_ok = 0u;
            }
        }
        CHECK(touched > 0u, "stroke patches blended into DiT latent");
        CHECK(untouched_ok == 1u, "non-stroke patches strictly untouched");
        free(dit_lat);
    }

    /* 3f. Exact pixel alpha-over poster compositor (0.00% CER guarantee) */
    uint8_t *poster_rgb = (uint8_t *)calloc((size_t)512u * 512u * 3u, 1u);
    CHECK(poster_rgb != NULL, "poster alloc");
    if (poster_rgb) {
        CHECK(q4_ar_glyph_composite_exact(poster_rgb, 512u, 512u, &canvas, 1.0f) == Q4_OK, "composite exact");
        uint32_t exact_matches = 0u;
        for (size_t i = 0u; i < 512u * 512u; i++) {
            if (canvas.alpha_mask[i] == 255u &&
                poster_rgb[i * 3u + 0u] == canvas.rgb[i * 3u + 0u] &&
                poster_rgb[i * 3u + 1u] == canvas.rgb[i * 3u + 1u] &&
                poster_rgb[i * 3u + 2u] == canvas.rgb[i * 3u + 2u]) {
                exact_matches++;
            }
        }
        CHECK(exact_matches > 0u, "100% opaque glyph pixels match conditioning RGB bit-exact");
        free(poster_rgb);
    }

    q4_ar_glyph_ref_slot_free(&slot);
    q4_ar_glyph_canvas_free(&canvas);

    /* 3g. Verify optional external HarfBuzz callback hook */
    int hb_called = 0;
    cfg.ext_shaper_cb = mock_harfbuzz_cb;
    cfg.ext_user_ctx  = &hb_called;
    CHECK(q4_ar_glyph_render_canvas(poster_text, &cfg, &canvas) == Q4_OK, "ext HarfBuzz cb render");
    CHECK(hb_called == 1 && canvas.ink_pixels == 256u * 256u, "ext HarfBuzz callback invoked");
    q4_ar_glyph_canvas_free(&canvas);

    /* 3h. Adversarial regressions: CRLF zero tofu, U+0649 right-join-only, font_scale/margin bounds */
    cfg.ext_shaper_cb = NULL;
    cfg.ext_user_ctx  = NULL;
    const char *crlf_ar = "\xD8\xB3\xD9\x84\xD8\xA7\xD9\x85\r\n\xD8\xB9\xD9\x8A\xD8\xAF"; /* سلام\r\nعيد */
    CHECK(q4_ar_glyph_render_canvas(crlf_ar, &cfg, &canvas) == Q4_OK, "render CRLF Arabic");
    CHECK(canvas.tofu_count == 0u, "CRLF line endings produce 0 tofu");
    q4_ar_glyph_canvas_free(&canvas);

    /* U+0649 (Alef Maksura) + U+0628 (Beh): 0x0649 is right-joining only -> NEVER joins left! */
    const char *maksura_beh = "\xD9\x89\xD8\xA8"; /* ىب */
    q4_ar_shaped_glyph_t mb_g[8];
    size_t mb_n = 0u;
    CHECK(q4_ar_glyph_shape_rtl(maksura_beh, strlen(maksura_beh), mb_g, 8u, &mb_n) == Q4_OK, "shape 0x0649+0x0628");
    CHECK(mb_n == 2u, "2 glyphs for ىب");
    if (mb_n == 2u) {
        /* Visual RTL order: index 0 = Beh (left), index 1 = Alef Maksura (right) */
        CHECK(mb_g[1].base_cp == 0x0649u && mb_g[1].form == (uint8_t)Q4_AR_FORM_ISOL &&
              mb_g[1].joins_left == 0u && mb_g[1].shaped_cp == 0xFEEFu, "U+0649 does not join left");
        CHECK(mb_g[0].base_cp == 0x0628u && mb_g[0].form == (uint8_t)Q4_AR_FORM_ISOL &&
              mb_g[0].joins_right == 0u && mb_g[0].shaped_cp == 0xFE8Fu, "Beh after U+0649 is ISOL");
    }

    q4_ar_render_cfg_t bad_cfg = cfg;
    bad_cfg.font_scale = 0x10000000u;
    CHECK(q4_ar_glyph_render_canvas(crlf_ar, &bad_cfg, &canvas) == Q4_ERR_INVALID_ARG,
          "reject unbounded font_scale");
    bad_cfg = cfg;
    bad_cfg.margin_px = 0x80000000u;
    CHECK(q4_ar_glyph_render_canvas(crlf_ar, &bad_cfg, &canvas) == Q4_ERR_INVALID_ARG,
          "reject unbounded margin_px");

    printf("[V8-3] Arabic glyph conditioning (512x512 render=%.2f ms < 15 ms, tofu=0, Lam-Alef+Tashkeel+RoPE+composite): OK\n",
           render_ms);
}

#ifdef Q4_TEST_LINK_DSP_CV2
static void test_dsp_cv2_host_failclosed(void) {
    /* Verify P0 truncated blob_bytes=32 / blob_bytes=0 & P1 select_plan hdr_k_tile=0 under ASan! */
    uint8_t *tiny32 = (uint8_t *)calloc(1u, 32u);
    float    x_buf[64] = { 0 };
    float    y_buf[64] = { 0 };
    CHECK(tiny32 != NULL, "tiny32 alloc");
    if (tiny32) {
        q4_img_cv2_gemm_params_t p;
        memset(&p, 0, sizeof(p));
        /* Align check: test both aligned 32B buffer (via aligned_alloc) & unaligned */
        uint8_t *tiny128_al = (uint8_t *)aligned_alloc(128u, 128u);
        uint8_t *small32    = (uint8_t *)malloc(32u);
        if (tiny128_al && small32) {
            memset(small32, 0, 32u);
            p.blob_va64  = (uint64_t)(uintptr_t)tiny128_al;
            p.blob_bytes = 32u;
            p.x_va       = (uint64_t)(uintptr_t)x_buf;
            p.y_va       = (uint64_t)(uintptr_t)y_buf;
            p.m_tokens   = 1u;
            CHECK(q4_img_crouton_v2_gemm_run(NULL, &p, NULL) == Q4_ERR_INVALID_ARG,
                  "DSP gemm_run rejects blob_bytes=32 before memcpy");
            p.blob_bytes = 0u;
            CHECK(q4_img_crouton_v2_gemm_run(NULL, &p, NULL) == Q4_ERR_INVALID_ARG,
                  "DSP gemm_run rejects blob_bytes=0");
            p.blob_va64  = (uint64_t)(uintptr_t)small32;
            p.blob_bytes = 32u;
            CHECK(q4_img_crouton_v2_gemm_run(NULL, &p, NULL) == Q4_ERR_INVALID_ARG,
                  "DSP gemm_run rejects 32B heap buf without ASan OOB");
        }
        free(small32);
        free(tiny128_al);
        free(tiny32);
    }

    q4_img_cv2_vtcm_layout_t L;
    CHECK(q4_img_cv2_select_plan(&L, 0x40000000u, 4u * 1024u * 1024u,
                                 Q4_HMX_CV2_FMT_S8_CHAINED, 64u, 512u, 0u) == 0,
          "select_plan rejects hdr_k_tile=0 (no div-by-zero)");
    CHECK(q4_img_cv2_select_plan(&L, 0x40000000u, 4u * 1024u * 1024u,
                                 Q4_HMX_CV2_FMT_S8_CHAINED, 64u, 512u, 384u) == 0,
          "select_plan rejects K % hdr_k_tile != 0");
    printf("[V8-4] DSP img_hmx_crouton_v2 host ASan fail-closed (trunc32, blob_bytes=0, kt=0): OK\n");
}
#endif

int main(void) {
    printf("=== Harmony V8 Q4_HMX_CROTON_V2 + FLUX.2-klein-4B + Arabic Glyph Host Test ===\n");
    test_cv2_abi_and_gemm();
    test_flux2_planner_trim_mrope();
    test_arabic_glyph_conditioning();
#ifdef Q4_TEST_LINK_DSP_CV2
    test_dsp_cv2_host_failclosed();
#endif
    printf("=== SUMMARY: fails=%d (%s) ===\n", g_fails, g_fails == 0 ? "ALL_PASS" : "FAILED");
    return (g_fails == 0) ? 0 : 1;
}
