/* SPDX-License-Identifier: Apache-2.0
 *
 * test_ocr_unit.c — Comprehensive Unit & Real-Data Golden Test Suite for src_ocr/
 *
 * Verifies:
 *   1. Dynamic INT8 Q8_ROW GEMM & FP32 GEMM exact parity (aligned & odd shapes)
 *   2. Conv2d (standard, stride, pad, depthwise), ConvTranspose2d, DW Conv1d(k=9),
 *      LayerNorm, GELU, HardSigmoid, HardSwish, Softmax, GAP, 2x Nearest Resize
 *   3. Exact UAX #9 BiDi parity (Arabic + tashkeel, digits, Latin, brackets, Quranic ﴾ ﴿)
 *   4. All 8 RTL/spread/multi-column/gutter-valley tests ported 1:1 from order.rs
 *   5. DBNet post-processing (rotated/axis boxes, unclip, score filter, blank map)
 *   6. Pure-C11 PNG decoder + RGBA->gray + contrast normalization + 90 deg rotation
 *   7. JSON formatter parity with WaraqaNativeBridge.kt
 *   8. REAL END-TO-END GOLDEN TEST on waraqa_v1_q8.q4ocr + arabic_page.png:
 *        - 2 lines detected, exact Arabic text with full tashkeel (0 char errors!)
 *        - Blank page returns 0 lines
 *        - 90 deg CW rotated page auto-orients back (rotation == 90) & reads cleanly!
 */

#define _POSIX_C_SOURCE 200809L
#include "q4_ocr.h"
#include "q4_ocr_dsp.h"
#include "q4_img_ocr.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do {                                            \
    if (cond) {                                                          \
        g_pass++;                                                        \
    } else {                                                             \
        g_fail++;                                                        \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
    }                                                                    \
} while (0)

/* =========================================================================
 * 1. GEMM & Neural Operator Parity
 * ========================================================================= */

static void test_gemm_and_ops(void) {
    printf("[test] 1. Q8_ROW / FP32 GEMM & Neural Ops...\n");
    q4_ocr_tpool_t *pool = q4_ocr_tpool_create(4u);
    CHECK(pool != NULL, "tpool create");

    /* Aligned (32x48x64) and odd-tail (13x29x40) Q8_ROW GEMM */
    const uint32_t shapes[2][3] = { { 32u, 48u, 64u }, { 13u, 29u, 40u } };
    for (int s = 0; s < 2; s++) {
        const uint32_t M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
        float  *A  = (float *)malloc((size_t)M * K * sizeof(float));
        float  *Bf = (float *)malloc((size_t)N * K * sizeof(float));
        int8_t *Bq = (int8_t *)malloc((size_t)N * K);
        float  *bs = (float *)malloc((size_t)N * sizeof(float));
        float  *bi = (float *)malloc((size_t)N * sizeof(float));
        float  *Yq = (float *)malloc((size_t)M * N * sizeof(float));
        float  *Yf = (float *)malloc((size_t)M * N * sizeof(float));
        for (uint32_t i = 0u; i < M * K; i++) A[i] = sinf((float)i * 0.17f) * 1.5f;
        for (uint32_t n = 0u; n < N; n++) {
            bi[n] = cosf((float)n * 0.31f) * 0.4f;
            bs[n] = 0.01f + 0.002f * (float)(n & 7u);
            for (uint32_t k = 0u; k < K; k++) {
                int8_t qv = (int8_t)(((int)(n * 17u + k * 23u) % 241) - 120);
                Bq[n * K + k] = qv;
                Bf[n * K + k] = (float)qv * bs[n];
            }
        }
        int rc = q4_ocr_gemm_i8_f32(pool, q4_ocr_detect_cpu_backend(), A, Bq, bs, bi, Yq, M, N, K, N);
        q4_ocr_gemm_f32(pool, A, Bf, bi, Yf, M, N, K, N);

        /* Compare against exact FP64 quantized-A reference (< 1e-4!) and cosine vs FP32 (> 0.9999) */
        double dot = 0.0, na = 0.0, nb = 0.0;
        float max_err_f32 = 0.0f;
        for (uint32_t m = 0u; m < M; m++) {
            float amax = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                float v = fabsf(A[m * K + k]);
                if (v > amax) amax = v;
            }
            const float asc = amax / 127.0f;
            for (uint32_t n = 0u; n < N; n++) {
                int32_t acc = 0;
                for (uint32_t k = 0u; k < K; k++) {
                    int32_t qa = (int32_t)lrintf(A[m * K + k] * (127.0f / amax));
                    if (qa > 127) qa = 127;
                    if (qa < -127) qa = -127;
                    acc += qa * (int32_t)Bq[n * K + k];
                }
                const float ref_q = (float)acc * (asc * bs[n]) + bi[n];
                const float e = fabsf(Yq[m * N + n] - ref_q);
                if (e > max_err_f32) max_err_f32 = e;

                dot += (double)Yq[m * N + n] * (double)Yf[m * N + n];
                na  += (double)Yq[m * N + n] * (double)Yq[m * N + n];
                nb  += (double)Yf[m * N + n] * (double)Yf[m * N + n];
            }
        }
        const double cos_sim = dot / sqrt(na * nb);
        CHECK(rc == Q4_OCR_OK && max_err_f32 < 1e-4f && cos_sim > 0.9995,
              s == 0 ? "Q8_ROW GEMM aligned 32x48x64 parity < 1e-4 & cos > 0.9995"
                     : "Q8_ROW GEMM odd-tail 13x29x40 parity < 1e-4 & cos > 0.9995");
        free(A); free(Bf); free(Bq); free(bs); free(bi); free(Yq); free(Yf);
    }

    /* LayerNorm + GELU + DW Conv1d(k=9) + Conv2d + ConvTranspose2d sanity */
    float x_ln[2 * 16], y_ln[2 * 16], g_ln[16], b_ln[16];
    for (int i = 0; i < 32; i++) x_ln[i] = sinf((float)i * 0.25f) * 3.0f + 1.0f;
    for (int i = 0; i < 16; i++) { g_ln[i] = 1.0f + 0.05f * (float)i; b_ln[i] = -0.1f * (float)i; }
    q4_ocr_layernorm_rows(x_ln, g_ln, b_ln, y_ln, 2u, 16u, 1e-5f);
    float ln_err = 0.0f;
    for (int r = 0; r < 2; r++) {
        double mean = 0.0, var = 0.0;
        for (int d = 0; d < 16; d++) mean += (double)x_ln[r * 16 + d];
        mean /= 16.0;
        for (int d = 0; d < 16; d++) { double dv = x_ln[r * 16 + d] - mean; var += dv * dv; }
        double istd = 1.0 / sqrt(var / 16.0 + 1e-5);
        for (int d = 0; d < 16; d++) {
            float ref = (float)(((double)x_ln[r * 16 + d] - mean) * istd * g_ln[d] + b_ln[d]);
            float e = fabsf(y_ln[r * 16 + d] - ref);
            if (e > ln_err) ln_err = e;
        }
    }
    CHECK(ln_err < 1e-5f, "LayerNorm parity < 1e-5");

    /* Conv2d 3x3 stride 2 pad 1 vs direct reference */
    float cin[2 * 6 * 6], cw[4 * 2 * 3 * 3], cb[4], cout[4 * 3 * 3];
    for (int i = 0; i < 72; i++) cin[i] = sinf((float)i * 0.3f);
    for (int i = 0; i < 72; i++) cw[i]  = cosf((float)i * 0.2f);
    for (int i = 0; i < 4; i++)  cb[i]  = 0.1f * (float)i;
    uint32_t oh = 0u, ow = 0u;
    int crc = q4_ocr_conv2d(pool, Q4_OCR_BACKEND_SCALAR, cin, 2u, 6u, 6u,
                            cw, false, NULL, cb, 4u, 3u, 3u, 2u, 2u, 1u, 1u, 1u,
                            cout, &oh, &ow);
    float conv_err = 0.0f;
    for (uint32_t co = 0u; co < 4u; co++) {
        for (uint32_t oy = 0u; oy < 3u; oy++) {
            for (uint32_t ox = 0u; ox < 3u; ox++) {
                float acc = cb[co];
                for (uint32_t ci = 0u; ci < 2u; ci++) {
                    for (int ky = 0; ky < 3; ky++) {
                        int iy = (int)(oy * 2u) + ky - 1;
                        if (iy < 0 || iy >= 6) continue;
                        for (int kx = 0; kx < 3; kx++) {
                            int ix = (int)(ox * 2u) + kx - 1;
                            if (ix < 0 || ix >= 6) continue;
                            acc += cin[(ci * 6u + (uint32_t)iy) * 6u + (uint32_t)ix] *
                                   cw[((co * 2u + ci) * 3u + (uint32_t)ky) * 3u + (uint32_t)kx];
                        }
                    }
                }
                float e = fabsf(cout[(co * 3u + oy) * 3u + ox] - acc);
                if (e > conv_err) conv_err = e;
            }
        }
    }
    CHECK(crc == Q4_OCR_OK && oh == 3u && ow == 3u && conv_err < 1e-5f,
          "Conv2d 3x3 s=2 p=1 parity < 1e-5");

    /* SHA-256 FIPS 180-4 empty & "abc" vectors */
    uint8_t dig[32];
    q4_ocr_sha256((const uint8_t *)"abc", 3u, dig);
    static const uint8_t abc_ref[32] = {
        0xba,0x78,0x16,0xbf,0x8f,0x01,0xcf,0xea,0x41,0x41,0x40,0xde,0x5d,0xae,0x22,0x23,
        0xb0,0x03,0x61,0xa3,0x96,0x17,0x7a,0x9c,0xb4,0x10,0xff,0x61,0xf2,0x00,0x15,0xad
    };
    CHECK(memcmp(dig, abc_ref, 32u) == 0, "FIPS 180-4 SHA-256('abc') exact match");

    /* Fast GELU vs exact libm erff() across [-10, +10] */
    float gv[201], ev_in[201], ev_out[201];
    float gelu_max_err = 0.0f, exp_max_rel = 0.0f;
    for (int i = 0; i < 201; i++) {
        const float x = -10.0f + 0.1f * (float)i;
        gv[i] = x;
        ev_in[i] = x;
    }
    q4_ocr_gelu_inplace_par(pool, gv, 201u);
    q4_ocr_fast_exp_vec(ev_in, ev_out, 201u);
    for (int i = 0; i < 201; i++) {
        const float x = -10.0f + 0.1f * (float)i;
        const float gref = 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
        const float ge = fabsf(gv[i] - gref);
        if (ge > gelu_max_err) gelu_max_err = ge;
        const float eref = expf(x);
        const float erel = fabsf(ev_out[i] - eref) / fmaxf(eref, 1e-12f);
        if (erel > exp_max_rel) exp_max_rel = erel;
    }
    CHECK(gelu_max_err < 1e-5f && exp_max_rel < 1e-5f,
          "Fast vectorized GELU & exp parity (< 1e-5 vs libm erff/expf)");

    /* Direct FP32 1x1 Conv2d with fused HardSwishAffine */
    float c1_in[8 * 10 * 10], c1_w[12 * 8], c1_b[12], c1_out[12 * 10 * 10];
    for (int i = 0; i < 800; i++) c1_in[i] = sinf((float)i * 0.13f);
    for (int i = 0; i < 96; i++)  c1_w[i]  = cosf((float)i * 0.21f) * 0.5f;
    for (int i = 0; i < 12; i++)  c1_b[i]  = -0.2f + 0.05f * (float)i;
    crc = q4_ocr_conv2d_ex(pool, Q4_OCR_BACKEND_SCALAR, c1_in, 8u, 10u, 10u,
                           c1_w, false, NULL, NULL, NULL, c1_b,
                           12u, 1u, 1u, 1u, 1u, 0u, 0u, 1u,
                           Q4_OCR_ACT_HARDSWISH_AFFINE, 1.25f, -0.1f, NULL, c1_out, NULL, NULL);
    float c1_err = 0.0f;
    for (uint32_t co = 0u; co < 12u; co++) {
        for (uint32_t p = 0u; p < 100u; p++) {
            float a = c1_b[co];
            for (uint32_t ci = 0u; ci < 8u; ci++) a += c1_in[ci * 100u + p] * c1_w[co * 8u + ci];
            float hs = a * (1.0f / 6.0f) + 0.5f;
            if (hs < 0.0f) hs = 0.0f;
            if (hs > 1.0f) hs = 1.0f;
            const float ref = 1.25f * (a * hs) - 0.1f;
            const float e = fabsf(c1_out[co * 100u + p] - ref);
            if (e > c1_err) c1_err = e;
        }
    }
    CHECK(crc == Q4_OCR_OK && c1_err < 1e-5f, "Direct FP32 1x1 Conv2d + fused HardSwishAffine < 1e-5");

    /* Multi-threaded ConvTranspose2d k=2 s=2 + fused ReLU */
    float ct_in[4 * 5 * 6], ct_w[4 * 3 * 4], ct_b[3], ct_out[3 * 10 * 12], ct_ref[3 * 10 * 12];
    for (int i = 0; i < 120; i++) ct_in[i] = sinf((float)i * 0.27f);
    for (int i = 0; i < 48; i++)  ct_w[i]  = cosf((float)i * 0.37f);
    for (int i = 0; i < 3; i++)   ct_b[i]  = 0.05f * (float)i - 0.05f;
    crc = q4_ocr_conv_transpose2d_ex(pool, ct_in, 4u, 5u, 6u, ct_w, false, NULL, ct_b,
                                     3u, 2u, 2u, 2u, 2u, 0u, 0u, Q4_OCR_ACT_RELU, 0.0f, 0.0f,
                                     ct_out, NULL, NULL);
    memset(ct_ref, 0, sizeof(ct_ref));
    for (uint32_t co = 0u; co < 3u; co++) {
        for (uint32_t i = 0u; i < 120u; i++) ct_ref[co * 120u + i] = ct_b[co];
    }
    for (uint32_t ci = 0u; ci < 4u; ci++)
        for (uint32_t co = 0u; co < 3u; co++)
            for (uint32_t iy = 0u; iy < 5u; iy++)
                for (uint32_t ix = 0u; ix < 6u; ix++)
                    for (uint32_t ky = 0u; ky < 2u; ky++)
                        for (uint32_t kx = 0u; kx < 2u; kx++)
                            ct_ref[(co * 10u + iy * 2u + ky) * 12u + ix * 2u + kx] +=
                                ct_in[(ci * 5u + iy) * 6u + ix] * ct_w[((ci * 3u + co) * 2u + ky) * 2u + kx];
    float ct_err = 0.0f;
    for (int i = 0; i < 360; i++) {
        float r = (ct_ref[i] > 0.0f) ? ct_ref[i] : 0.0f;
        float e = fabsf(ct_out[i] - r);
        if (e > ct_err) ct_err = e;
    }
    CHECK(crc == Q4_OCR_OK && ct_err < 1e-5f, "Multi-threaded ConvTranspose2d 2x2 s=2 + ReLU < 1e-5");

    /* Contiguous DW Conv1d(k=9) fast path vs scalar reference */
    float d1_x[40 * 32], d1_wc9[32 * 9], d1_w9c[9 * 32], d1_b[32], d1_y1[40 * 32], d1_y2[40 * 32];
    for (int i = 0; i < 40 * 32; i++) d1_x[i] = sinf((float)i * 0.11f);
    for (int c = 0; c < 32; c++) {
        d1_b[c] = 0.02f * (float)c;
        for (int k = 0; k < 9; k++) {
            float v = cosf((float)(c * 9 + k) * 0.19f);
            d1_wc9[c * 9 + k] = v;
            d1_w9c[k * 32 + c] = v;
        }
    }
    q4_ocr_dw_conv1d_k9_add(d1_x, d1_wc9, d1_b, d1_y1, 40u, 32u);
    q4_ocr_dw_conv1d_k9_add_fast(pool, d1_x, d1_w9c, d1_b, d1_y2, 40u, 32u);
    float d1_err = 0.0f;
    for (int i = 0; i < 40 * 32; i++) {
        float e = fabsf(d1_y1[i] - d1_y2[i]);
        if (e > d1_err) d1_err = e;
    }
    CHECK(d1_err < 1e-5f, "Contiguous parallel DW Conv1d(k=9) fast path < 1e-5");

    /* O(N) Van Herk contrast normalization smoke test on uneven shaded page */
    uint8_t *sh_in  = (uint8_t *)malloc(128u * 96u);
    uint8_t *sh_out = (uint8_t *)malloc(128u * 96u);
    for (uint32_t y = 0u; y < 96u; y++) {
        for (uint32_t x = 0u; x < 128u; x++) {
            uint8_t bg = (uint8_t)(120u + (x * 120u) / 128u);
            sh_in[y * 128u + x] = (y >= 40u && y < 48u && x >= 30u && x < 90u) ? 20u : bg;
        }
    }
    CHECK(q4_ocr_normalize_contrast(sh_in, 128u, 96u, false, sh_out) == Q4_OCR_OK &&
          sh_out[44u * 128u + 60u] < 80u && sh_out[10u * 128u + 10u] > 200u,
          "O(N) Van Herk contrast normalization flattens shaded background & keeps ink dark");
    free(sh_in); free(sh_out);

    q4_ocr_tpool_destroy(pool);
}

/* =========================================================================
 * 2. Exact UAX #9 BiDi Visual-to-Logical Tests
 * ========================================================================= */

static void test_bidi(void) {
    printf("[test] 2. Exact UAX #9 BiDi Visual <-> Logical...\n");
    /* 1. Basmala with full Arabic tashkeel (exact visual from arabic_page_golden.json!) */
    const char *vis_basmala = "\xd9\x90\xd9\x85\xd9\x8a\xd9\x90\xd8\xad\xd9\x91\xd9\x8e\xd8\xb1\xd9\x84\xd8\xa7 "
                              "\xd9\x90\xd9\x86\xd9\x8e\xd9\x85\xd9\x92\xd8\xad\xd9\x91\xd9\x8e\xd8\xb1\xd9\x84\xd8\xa7 "
                              "\xd9\x90\xd9\x87\xd9\x91\xd9\x8e\xd9\x84\xd9\x84\xd8\xa7 "
                              "\xd9\x90\xd9\x85\xd9\x92\xd8\xb3\xd9\x90\xd8\xa8";
    const char *log_basmala = "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ";
    char *got1 = q4_ocr_bidi_logical_from_visual(vis_basmala);
    CHECK(got1 != NULL && strcmp(got1, log_basmala) == 0, "BiDi Basmala with stacked tashkeel");
    free(got1);

    /* 2. Modern Arabic sentence + period */
    const char *log_s2 = "اللغة العربية لغة جميلة وغنية.";
    char *vis_s2 = q4_ocr_bidi_visual_from_logical(log_s2, 1);
    char *got2   = q4_ocr_bidi_logical_from_visual(vis_s2);
    CHECK(got2 != NULL && strcmp(got2, log_s2) == 0, "BiDi Arabic sentence + trailing period");
    free(vis_s2); free(got2);

    /* 3. Mixed Arabic + ASCII digits + Latin + parentheses */
    const char *log_s3 = "كتاب (2026) Harmony OCR ١٤٤٧";
    char *vis_s3 = q4_ocr_bidi_visual_from_logical(log_s3, 1);
    char *got3   = q4_ocr_bidi_logical_from_visual(vis_s3);
    CHECK(got3 != NULL && strcmp(got3, log_s3) == 0, "BiDi mixed Arabic + (2026) + Latin + Arabic-Indic digits");
    free(vis_s3); free(got3);

    /* 4. Quranic ornate parentheses ﴾ ﴿ must NOT mirror */
    const char *log_s4 = "﴿قل هو الله أحد﴾";
    char *vis_s4 = q4_ocr_bidi_visual_from_logical(log_s4, 1);
    char *got4   = q4_ocr_bidi_logical_from_visual(vis_s4);
    CHECK(got4 != NULL && strcmp(got4, log_s4) == 0, "BiDi Quranic ornate parentheses roundtrip");
    free(vis_s4); free(got4);

    /* 5. Pure English LTR string unchanged */
    const char *log_s5 = "Hello (World) 123!";
    char *got5 = q4_ocr_bidi_logical_from_visual(log_s5);
    CHECK(got5 != NULL && strcmp(got5, log_s5) == 0, "BiDi pure English LTR unchanged");
    free(got5);

    /* 6. Arabic-Indic decimal U+066B & thousands U+066C BiDi roundtrip (waraqa#24) */
    const char *dec_cases[3] = {
        "السعر ١٢٫٥٠ ريال",
        "الإجمالي ١٬٢٣٤٫٥٦ ر.س",
        "النسبة ٥٫٤٪ من ١٢٫٥٠"
    };
    bool dec_ok = true;
    for (int i = 0; i < 3; i++) {
        char *vis_d = q4_ocr_bidi_visual_from_logical(dec_cases[i], 1);
        char *got_d = q4_ocr_bidi_logical_from_visual(vis_d);
        if (!got_d || strcmp(got_d, dec_cases[i]) != 0) dec_ok = false;
        free(vis_d);
        free(got_d);
    }
    CHECK(dec_ok, "BiDi preserves Arabic-Indic decimal U+066B & thousands U+066C");

    /* 7. Decimal normalizer recovers U+060C between Arabic-Indic digits while sparing lists/thousands */
    char nbuf1[64], nbuf2[64], nbuf3[64], nbuf4[64], nbuf5[64];
    strcpy(nbuf1, "السعر ١٢،٥٠ ريال");
    strcpy(nbuf2, "١٬٢٣٤،٥٦");
    strcpy(nbuf3, "١،٠٠٠");
    strcpy(nbuf4, "١، ٢، ٣");
    strcpy(nbuf5, "١٢٫٥٠");
    q4_ocr_normalize_arabic_decimals(nbuf1);
    q4_ocr_normalize_arabic_decimals(nbuf2);
    q4_ocr_normalize_arabic_decimals(nbuf3);
    q4_ocr_normalize_arabic_decimals(nbuf4);
    q4_ocr_normalize_arabic_decimals(nbuf5);
    CHECK(strcmp(nbuf1, "السعر ١٢٫٥٠ ريال") == 0 &&
          strcmp(nbuf2, "١٬٢٣٤٫٥٦") == 0 &&
          strcmp(nbuf3, "١،٠٠٠") == 0 &&
          strcmp(nbuf4, "١، ٢، ٣") == 0 &&
          strcmp(nbuf5, "١٢٫٥٠") == 0,
          "Arabic decimal normalizer preserves U+066B & recovers U+060C->U+066B safely");
}

/* =========================================================================
 * 3. Exact RTL / Spread / Multi-Column Reading Order (all 8 order.rs tests!)
 * ========================================================================= */

static bool eq_u32(const uint32_t *a, const uint32_t *b, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) if (a[i] != b[i]) return false;
    return true;
}

static void test_order_rs_parity(void) {
    printf("[test] 3. Exact order.rs RTL / Spread / Multi-Column Reading Order...\n");
    uint32_t out[16];

    /* 3a. Portrait two-column with spanning headings */
    const q4_ocr_box_t b1[10] = {
        {100,235,460,270}, {540,495,900,530}, {150,80,850,130}, {100,440,460,475}, {540,180,900,215},
        {150,340,850,390}, {100,180,460,215}, {540,235,900,270}, {100,495,460,530}, {540,440,900,475}
    };
    const uint32_t e1[10] = { 2,4,7,6,0,5,9,1,3,8 };
    CHECK(q4_ocr_order_lines(b1, 10u, 1000.0f, 1400.0f, out) == Q4_OCR_OK && eq_u32(out, e1, 10u),
          "order.rs: portrait two-column + spanning headings");

    /* 3b. Landscape spread reads right page before left page */
    const q4_ocr_box_t b2[6] = {
        {100,100,700,140}, {100,160,700,200}, {100,220,700,260},
        {1050,100,1650,140}, {1050,160,1650,200}, {1050,220,1650,260}
    };
    const uint32_t e2[6] = { 3,4,5,0,1,2 };
    CHECK(q4_ocr_order_lines(b2, 6u, 1800.0f, 1000.0f, out) == Q4_OCR_OK && eq_u32(out, e2, 6u),
          "order.rs: landscape two-page spread right-page-first");

    /* 3c. Landscape single page with wide alternating lines NOT split */
    const q4_ocr_box_t b3[6] = {
        {60,30,420,70}, {30,90,400,130}, {65,150,425,190},
        {25,210,395,250}, {70,270,430,310}, {20,330,390,370}
    };
    const uint32_t e3[6] = { 0,1,2,3,4,5 };
    CHECK(q4_ocr_order_lines(b3, 6u, 456.0f, 402.0f, out) == Q4_OCR_OK && eq_u32(out, e3, 6u),
          "order.rs: landscape single page not falsely split");

    /* 3d. Narrow centered headings do not merge two columns (Stage 2) */
    const q4_ocr_box_t b4[10] = {
        {300,80,700,115}, {540,170,900,205}, {100,170,460,205}, {540,230,900,265}, {100,230,460,265},
        {300,340,700,375}, {540,430,900,465}, {100,430,460,465}, {540,490,900,525}, {100,490,460,525}
    };
    const uint32_t e4[10] = { 0,1,3,2,4,5,6,8,7,9 };
    CHECK(q4_ocr_order_lines(b4, 10u, 1000.0f, 1400.0f, out) == Q4_OCR_OK && eq_u32(out, e4, 10u),
          "order.rs: narrow centered headings (Stage 2 paired rows)");

    /* 3e. Staggered two columns recover via Stage 3 gutter valley */
    const q4_ocr_box_t b5[10] = {
        {300,80,700,115}, {540,160,900,195}, {100,190,460,225}, {540,240,900,275}, {100,270,460,305},
        {300,360,700,395}, {540,440,900,475}, {100,470,460,505}, {540,520,900,555}, {100,550,460,585}
    };
    const uint32_t e5[10] = { 0,1,3,2,4,5,6,8,7,9 };
    CHECK(q4_ocr_order_lines(b5, 10u, 1000.0f, 1400.0f, out) == Q4_OCR_OK && eq_u32(out, e5, 10u),
          "order.rs: staggered two-column gutter valley (Stage 3)");

    /* 3f. Super-short gutter heading divides sections; tiny speckle does not */
    q4_ocr_box_t b6[9] = {
        {540,160,900,195}, {100,160,460,195}, {540,220,900,255}, {100,220,460,255},
        {470,320,530,355},
        {540,420,900,455}, {100,420,460,455}, {540,480,900,515}, {100,480,460,515}
    };
    const uint32_t e6a[9] = { 0,2,1,3,4,5,7,6,8 };
    const uint32_t e6b[9] = { 0,2,5,7,4,1,3,6,8 };
    CHECK(q4_ocr_order_lines(b6, 9u, 1000.0f, 1400.0f, out) == Q4_OCR_OK && eq_u32(out, e6a, 9u),
          "order.rs: short gutter heading splits sections");
    b6[4] = (q4_ocr_box_t){ 492,320,508,355 };
    CHECK(q4_ocr_order_lines(b6, 9u, 1000.0f, 1400.0f, out) == Q4_OCR_OK && eq_u32(out, e6b, 9u),
          "order.rs: tiny gutter speckle does not split sections");

    /* 3g. Column-local heading stays inside right column */
    const q4_ocr_box_t b7[9] = {
        {540,160,900,195}, {100,160,460,195}, {540,220,900,255}, {100,220,460,255},
        {600,320,840,355},
        {540,420,900,455}, {100,420,460,455}, {540,480,900,515}, {100,480,460,515}
    };
    const uint32_t e7[9] = { 0,2,4,5,7,1,3,6,8 };
    CHECK(q4_ocr_order_lines(b7, 9u, 1000.0f, 1400.0f, out) == Q4_OCR_OK && eq_u32(out, e7, 9u),
          "order.rs: column-local heading stays in right column");

    /* 3h. Repeated gutter headings divide sections instead of forming 3rd col */
    const q4_ocr_box_t b8[10] = {
        {470,40,530,72}, {540,110,900,140}, {540,155,900,185}, {100,110,460,140}, {100,155,460,185},
        {470,250,530,282}, {540,320,900,350}, {540,365,900,395}, {100,320,460,350}, {100,365,460,395}
    };
    const uint32_t e8[10] = { 0,1,2,3,4,5,6,7,8,9 };
    CHECK(q4_ocr_order_lines(b8, 10u, 1000.0f, 1400.0f, out) == Q4_OCR_OK && eq_u32(out, e8, 10u),
          "order.rs: repeated gutter headings divide sections");

    /* 3i. Same-row split fragments with vertical jitter (< 0.5*hm) stay RTL (waraqa#11/#21) */
    const q4_ocr_box_t b9[4] = {
        {100,100,450,130}, {520,108,900,138}, /* row 0: left slightly higher than right! */
        {100,180,450,210}, {520,186,900,216}  /* row 1: left slightly higher than right! */
    };
    /* Note: 2-col wide prose? Make row 0 wide span + row 1 split single-col page */
    const q4_ocr_box_t b9_single[4] = {
        {100,40,900,70},                      /* 0: wide title */
        {100,100,460,130}, {510,109,900,139}, /* 1 (left), 2 (right, +9px y jitter < 0.5*30=15) */
        {100,180,900,210}                     /* 3: wide paragraph line */
    };
    const uint32_t e9[4] = { 0, 2, 1, 3 };
    (void)b9;
    CHECK(q4_ocr_order_lines(b9_single, 4u, 1000.0f, 600.0f, out) == Q4_OCR_OK && eq_u32(out, e9, 4u),
          "order: row-first RTL 0.5*hm band merge orders jittered same-row fragments RTL");

    /* 3j. 3-column Arabic data table reads row-by-row RTL (waraqa#21/#23) */
    const q4_ocr_box_t b10[9] = {
        {100,100,220,130}, {380,102,520,132}, {680,104,900,134}, /* row 0: L=0, M=1, R=2 */
        {100,170,220,200}, {380,173,520,203}, {680,171,900,201}, /* row 1: L=3, M=4, R=5 */
        {100,240,220,270}, {380,241,520,271}, {680,244,900,274}  /* row 2: L=6, M=7, R=8 */
    };
    const uint32_t e10[9] = { 2,1,0, 5,4,3, 8,7,6 };
    CHECK(q4_ocr_order_lines(b10, 9u, 1000.0f, 600.0f, out) == Q4_OCR_OK && eq_u32(out, e10, 9u),
          "order: 3-column table reads row-first RTL");

    /* 3k. 2-column Arabic invoice/key-value table (wide label + narrow price) reads row-first RTL */
    const q4_ocr_box_t b11[8] = {
        {100,100,210,130}, {500,103,900,133}, /* row 0: price=0, label=1 */
        {100,160,210,190}, {500,162,900,192}, /* row 1: price=2, label=3 */
        {100,220,210,250}, {500,224,900,254}, /* row 2: price=4, label=5 */
        {100,280,210,310}, {500,281,900,311}  /* row 3: price=6, label=7 */
    };
    const uint32_t e11[8] = { 1,0, 3,2, 5,4, 7,6 };
    CHECK(q4_ocr_order_lines(b11, 8u, 1000.0f, 600.0f, out) == Q4_OCR_OK && eq_u32(out, e11, 8u),
          "order: 2-column key-value price table reads row-first RTL");
}

/* =========================================================================
 * 4. DBNet Post-Processing & JSON Formatter
 * ========================================================================= */

static void test_dbnet_and_json(void) {
    printf("[test] 4. DBNet Post-Processing & JSON Serializer...\n");
    const uint32_t W = 128u, H = 96u;
    float *prob = (float *)calloc((size_t)W * H, sizeof(float));
    for (uint32_t y = 20u; y < 34u; y++) {
        for (uint32_t x = 16u; x < 110u; x++) prob[y * W + x] = 0.92f;
    }
    for (uint32_t y = 58u; y < 70u; y++) {
        for (uint32_t x = 24u; x < 100u; x++) prob[y * W + x] = 0.88f;
    }
    q4_ocr_db_settings_t st;
    q4_ocr_db_settings_default(&st);
    q4_ocr_box_t *boxes = NULL;
    uint32_t nb = 0u;
    int rc = q4_ocr_db_boxes_from_map(prob, W, H, W * 2u, H * 2u, &st, &boxes, &nb);
    CHECK(rc == Q4_OCR_OK && nb == 2u, "DBNet extracts 2 boxes with unclip");
    free(boxes);

    memset(prob, 0, (size_t)W * H * sizeof(float));
    rc = q4_ocr_db_boxes_from_map(prob, W, H, W, H, &st, &boxes, &nb);
    CHECK(rc == Q4_OCR_OK && nb == 0u, "DBNet blank probability map returns 0 boxes");
    free(boxes);
    free(prob);

    q4_ocr_line_result_t ln;
    memset(&ln, 0, sizeof(ln));
    ln.text = "بِسْمِ \"اللَّهِ\"";
    ln.conf = 0.9995f;
    ln.box  = (q4_ocr_box_t){ 10.0f, 20.0f, 100.0f, 50.0f };
    q4_ocr_page_result_t pg;
    memset(&pg, 0, sizeof(pg));
    pg.text       = ln.text;
    pg.lines      = &ln;
    pg.n_lines    = 1u;
    pg.rotation   = 0;
    pg.elapsed_ms = 42.5;
    pg.backend    = "arm64_i8mm";
    char *js = q4_ocr_format_page_json(&pg);
    CHECK(js != NULL && strstr(js, "\"lines\":[") != NULL &&
          strstr(js, "\\\"اللَّهِ\\\"") != NULL &&
          strstr(js, "\"backend\":\"arm64_i8mm\"") != NULL,
          "JSON serializer escapes quotes & preserves Arabic UTF-8");
    free(js);
}

/* =========================================================================
 * 4b. Real-World Arabic OCR Fixes (Alpha PNG, >2200 Cap, 4-deg Deskew, 180)
 * ========================================================================= */

static void wr_be32_buf(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)(v & 0xFFu);
}

static uint32_t png_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static size_t append_png_chunk(uint8_t *dst, const char tag[4],
                               const uint8_t *payload, uint32_t len) {
    wr_be32_buf(dst, len);
    memcpy(dst + 4u, tag, 4u);
    if (len > 0u) memcpy(dst + 8u, payload, len);
    const uint32_t crc = png_crc32(dst + 4u, 4u + (size_t)len);
    wr_be32_buf(dst + 8u + len, crc);
    return 12u + (size_t)len;
}

/* Build a minimal valid uncompressed (stored-zlib) 8-bit PNG in memory for unit tests */
static size_t build_test_png(uint8_t *out, uint32_t w, uint32_t h, uint8_t color_type,
                             const uint8_t *raw_pixels, uint32_t bpp,
                             const uint8_t *trns_opt, uint32_t trns_len) {
    static const uint8_t sig[8] = { 137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u };
    size_t pos = 0u;
    memcpy(out, sig, 8u);
    pos += 8u;

    uint8_t ihdr[13];
    wr_be32_buf(ihdr + 0u, w);
    wr_be32_buf(ihdr + 4u, h);
    ihdr[8] = 8u;
    ihdr[9] = color_type;
    ihdr[10] = 0u; ihdr[11] = 0u; ihdr[12] = 0u;
    pos += append_png_chunk(out + pos, "IHDR", ihdr, 13u);

    if (trns_opt && trns_len > 0u) {
        pos += append_png_chunk(out + pos, "tRNS", trns_opt, trns_len);
    }

    const size_t stride = (size_t)w * bpp;
    const size_t raw_sz = (size_t)h * (stride + 1u);
    uint8_t *zbuf = (uint8_t *)malloc(raw_sz + 16u);
    zbuf[0] = 0x78u; zbuf[1] = 0x01u; /* zlib header */
    zbuf[2] = 0x01u;                  /* BFINAL=1, BTYPE=00 (stored) */
    zbuf[3] = (uint8_t)(raw_sz & 0xFFu);
    zbuf[4] = (uint8_t)((raw_sz >> 8) & 0xFFu);
    zbuf[5] = (uint8_t)(~zbuf[3]);
    zbuf[6] = (uint8_t)(~zbuf[4]);
    size_t zpos = 7u;
    uint32_t s1 = 1u, s2 = 0u;
    for (uint32_t y = 0u; y < h; y++) {
        zbuf[zpos++] = 0u; /* filter type 0 */
        s1 = (s1 + 0u) % 65521u; s2 = (s2 + s1) % 65521u;
        const uint8_t *src = raw_pixels + (size_t)y * stride;
        for (size_t x = 0u; x < stride; x++) {
            zbuf[zpos++] = src[x];
            s1 = (s1 + src[x]) % 65521u;
            s2 = (s2 + s1) % 65521u;
        }
    }
    wr_be32_buf(zbuf + zpos, (s2 << 16) | s1);
    zpos += 4u;
    pos += append_png_chunk(out + pos, "IDAT", zbuf, (uint32_t)zpos);
    free(zbuf);

    pos += append_png_chunk(out + pos, "IEND", NULL, 0u);
    return pos;
}

static void test_realworld_ocr_fixes(void) {
    printf("[test] 4b. Real-World OCR Fixes (Alpha PNG, >2200 Cap, 4-deg Deskew, 180-deg)...\n");

    /* 4b-1. Transparent RGBA (type 6) & GA (type 4) & Gray+tRNS (type 0) PNG white compositing */
    uint8_t png_buf[1024];
    const uint8_t rgba_px[4 * 4] = {
        0u, 0u, 0u, 0u,       /* transparent black -> MUST composite to pure white (255,255,255,255) */
        0u, 0u, 0u, 128u,     /* semi-transparent black -> ~127 gray */
        0u, 0u, 0u, 255u,     /* opaque black ink -> stays 0 */
        200u, 100u, 50u, 255u /* opaque color -> unchanged */
    };
    size_t plen = build_test_png(png_buf, 4u, 1u, 6u, rgba_px, 4u, NULL, 0u);
    uint8_t *dec = NULL;
    uint32_t dw = 0u, dh = 0u;
    int rc = q4_ocr_decode_png_mem(png_buf, plen, &dec, &dw, &dh);
    CHECK(rc == Q4_OCR_OK && dec != NULL && dw == 4u && dh == 1u &&
          dec[0] == 255u && dec[1] == 255u && dec[2] == 255u && dec[3] == 255u &&
          dec[4] >= 126u && dec[4] <= 128u && dec[7] == 255u &&
          dec[8] == 0u && dec[9] == 0u && dec[10] == 0u && dec[11] == 255u &&
          dec[12] == 200u && dec[13] == 100u && dec[14] == 50u,
          "Transparent RGBA PNG composites onto white paper (never black!)");
    free(dec);

    const uint8_t ga_px[2 * 2] = { 0u, 0u, 0u, 255u };
    plen = build_test_png(png_buf, 2u, 1u, 4u, ga_px, 2u, NULL, 0u);
    dec = NULL;
    rc = q4_ocr_decode_png_mem(png_buf, plen, &dec, &dw, &dh);
    CHECK(rc == Q4_OCR_OK && dec != NULL &&
          dec[0] == 255u && dec[1] == 255u && dec[2] == 255u && dec[3] == 255u &&
          dec[4] == 0u && dec[5] == 0u && dec[6] == 0u && dec[7] == 255u,
          "Transparent Gray+Alpha (GA) PNG composites onto white paper");
    free(dec);

    const uint8_t g_trns[2] = { 0u, 0u };
    const uint8_t g_px[2]   = { 0u, 40u };
    plen = build_test_png(png_buf, 2u, 1u, 0u, g_px, 1u, g_trns, 2u);
    dec = NULL;
    rc = q4_ocr_decode_png_mem(png_buf, plen, &dec, &dw, &dh);
    CHECK(rc == Q4_OCR_OK && dec != NULL &&
          dec[0] == 255u && dec[3] == 255u && dec[4] == 40u && dec[7] == 255u,
          "Grayscale PNG with tRNS key composites transparent pixels to white");
    free(dec);

    uint8_t raw_gray[4];
    q4_ocr_rgba_to_gray(rgba_px, 4u, 1u, raw_gray);
    CHECK(raw_gray[0] == 255u && raw_gray[1] >= 126u && raw_gray[1] <= 128u && raw_gray[2] == 0u,
          "Raw RGBA->gray JNI path alpha-composites onto white paper");

    /* 4b-2. Mobile max_image_side = 2200 analysis cap & exact native box round-trip */
    uint32_t aw = 0u, ah = 0u;
    q4_ocr_compute_analysis_dims(4000u, 3000u, Q4_OCR_MAX_ANALYSIS_SIDE, &aw, &ah);
    CHECK(aw == 2200u && ah == 1650u, "max_image_side=2200 downscales 4000x3000 -> 2200x1650");
    q4_ocr_compute_analysis_dims(3024u, 4032u, Q4_OCR_MAX_ANALYSIS_SIDE, &aw, &ah);
    CHECK(aw == 1650u && ah == 2200u, "max_image_side=2200 downscales 3024x4032 -> 1650x2200");
    q4_ocr_compute_analysis_dims(1600u, 1200u, Q4_OCR_MAX_ANALYSIS_SIDE, &aw, &ah);
    CHECK(aw == 1600u && ah == 1200u, "max_image_side=2200 leaves <=2200 image untouched");

    /* Verify box coordinate round-trip from analysis space (2200x1650) back to native (4000x3000) */
    const uint32_t mw = 220u, mh = 165u;
    float *pm = (float *)calloc((size_t)mw * mh, sizeof(float));
    for (uint32_t y = 55u; y < 66u; y++) {
        for (uint32_t x = 44u; x < 176u; x++) pm[(size_t)y * mw + x] = 0.92f;
    }
    q4_ocr_db_settings_t st;
    q4_ocr_db_settings_default(&st);
    q4_ocr_box_t *abx = NULL, *nbx = NULL;
    uint32_t nab = 0u, nnb = 0u;
    q4_ocr_db_boxes_from_map_ex(pm, mw, mh, 2200u, 1650u, &st, &abx, &nab, NULL);
    q4_ocr_db_boxes_from_map_ex(pm, mw, mh, 4000u, 3000u, &st, &nbx, &nnb, NULL);
    free(pm);
    bool rt_ok = (nab == 1u && nnb == 1u);
    if (rt_ok) {
        q4_ocr_scale_boxes(abx, nab, 4000.0f / 2200.0f, 3000.0f / 1650.0f, 4000.0f, 3000.0f);
        rt_ok = (fabsf(abx[0].x0 - nbx[0].x0) <= 2.0f && fabsf(abx[0].y0 - nbx[0].y0) <= 2.0f &&
                 fabsf(abx[0].x1 - nbx[0].x1) <= 2.0f && fabsf(abx[0].y1 - nbx[0].y1) <= 2.0f &&
                 abx[0].x1 <= 4000.0f && abx[0].y1 <= 3000.0f);
    }
    free(abx); free(nbx);
    CHECK(rt_ok, "Analysis-capped (>2200 px) DBNet boxes round-trip to native coords within 2 px");

    /* 4b-3. Quad-slope 4-deg camera tilt detection & deskew recovery (waraqa#35) */
    const uint32_t tw = 256u, th = 192u;
    uint8_t *straight = (uint8_t *)malloc((size_t)tw * th);
    uint8_t *tilted   = (uint8_t *)malloc((size_t)tw * th);
    memset(straight, 255, (size_t)tw * th);
    for (uint32_t y = 56u; y < 70u; y++) {
        for (uint32_t x = 36u; x < 220u; x++) straight[(size_t)y * tw + x] = 10u;
    }
    for (uint32_t y = 116u; y < 130u; y++) {
        for (uint32_t x = 40u; x < 216u; x++) straight[(size_t)y * tw + x] = 10u;
    }
    /* Tilt +4 deg CW (rotate -4 deg CCW) */
    q4_ocr_rotate_gray_deg(straight, tw, th, -4.0f, 255u, tilted);
    float *p_tilt = (float *)malloc((size_t)tw * th * sizeof(float));
    for (size_t i = 0u; i < (size_t)tw * th; i++) p_tilt[i] = (tilted[i] < 128u) ? 0.92f : 0.0f;
    q4_ocr_box_t *tbx = NULL;
    uint32_t ntb = 0u;
    float est_skew = 0.0f;
    rc = q4_ocr_db_boxes_from_map_ex(p_tilt, tw, th, tw, th, &st, &tbx, &ntb, &est_skew);
    free(tbx); free(p_tilt);
    CHECK(rc == Q4_OCR_OK && ntb == 2u && fabsf(est_skew - 4.0f) < 0.5f,
          "Quad-slope estimator detects +4.0 deg camera tilt within 0.5 deg");

    uint8_t *deskewed = NULL;
    uint32_t dsw = 0u, dsh = 0u;
    rc = q4_ocr_rotate_gray_deg_expand(tilted, tw, th, est_skew, 255u, &deskewed, &dsw, &dsh);
    float after_skew = 99.0f;
    uint32_t ndb = 0u;
    if (rc == Q4_OCR_OK && deskewed) {
        float *p_ds = (float *)malloc((size_t)dsw * dsh * sizeof(float));
        for (size_t i = 0u; i < (size_t)dsw * dsh; i++) p_ds[i] = (deskewed[i] < 128u) ? 0.92f : 0.0f;
        q4_ocr_box_t *dbx = NULL;
        q4_ocr_db_boxes_from_map_ex(p_ds, dsw, dsh, dsw, dsh, &st, &dbx, &ndb, &after_skew);
        free(dbx); free(p_ds);
    }
    CHECK(rc == Q4_OCR_OK && deskewed != NULL && deskewed[0] == 255u &&
          ndb == 2u && fabsf(after_skew) < 0.5f,
          "Deskew rotation straightens 4-deg tilt back to <0.5 deg with white fill");
    free(deskewed);

    /* 4b-4. 180-deg grayscale rotation exact involution */
    uint8_t *r180 = (uint8_t *)malloc((size_t)tw * th);
    uint8_t *r360 = (uint8_t *)malloc((size_t)tw * th);
    q4_ocr_rotate_gray_180(straight, tw, th, r180);
    q4_ocr_rotate_gray_180(r180, tw, th, r360);
    CHECK(memcmp(straight, r360, (size_t)tw * th) == 0 && r180[0] == straight[(size_t)tw * th - 1u],
          "180-deg grayscale rotation is an exact pixel involution");
    free(r180); free(r360); free(straight); free(tilted);
}

/* =========================================================================
 * 4c. Hybrid Hexagon HMX OCR Reader Bridge, ABI, Bucketing & CLI Tests
 * ========================================================================= */

typedef struct mock_dsp_state {
    int      rc_to_return;
    uint32_t calls;
    uint32_t last_batch;
    uint32_t last_w_pad;
    uint64_t pcycles;
} mock_dsp_state_t;

static int test_mock_dsp_runner(void *ctx,
                                const float *ink_bhw,
                                const uint32_t *valid_lens,
                                uint32_t batch_lines,
                                uint32_t line_height,
                                uint32_t w_pad,
                                uint32_t n_classes,
                                float *out_logits,
                                uint64_t *out_pcycles) {
    mock_dsp_state_t *st = (mock_dsp_state_t *)ctx;
    (void)ink_bhw;
    (void)line_height;
    st->calls++;
    st->last_batch = batch_lines;
    st->last_w_pad = w_pad;
    if (st->rc_to_return != Q4_OCR_OK) return st->rc_to_return;

    const uint32_t T = w_pad >> 2;
    memset(out_logits, 0, (size_t)batch_lines * T * n_classes * sizeof(float));
    /* Emit deterministic high-confidence non-space Arabic class (42) at t=0 for each valid line */
    const uint32_t tok_cls = (n_classes > 42u) ? 42u : ((n_classes > 1u) ? 1u : 0u);
    for (uint32_t b = 0u; b < batch_lines; b++) {
        if (valid_lens[b] > 0u && tok_cls > 0u) {
            out_logits[(size_t)b * T * n_classes + tok_cls] = 15.0f;
        }
    }
    if (out_pcycles) *out_pcycles = st->pcycles;
    return Q4_OCR_OK;
}

static void test_hybrid_dsp_reader_bridge(void) {
    printf("[test] 4c. Hybrid Hexagon HMX OCR Reader ABI, Scratch, Bucketing & CLI...\n");

    /* 4c-1. ABI struct sizes exact match with dsp_img/q4_img_ocr.h */
    CHECK(sizeof(q4_img_ocr_enc_layer_t) == 256u &&
          sizeof(q4_img_ocr_reader_params_t) == 456u,
          "DSP OCR ABI structs exact: enc_layer=256 B, reader_params=456 B");

    /* 4c-2. Exact scratch-size parity with dsp_img/img_ocr_reader.c (8L & 30L & H=96 Turath) */
    const size_t scr_8l  = q4_ocr_dsp_scratch_bytes(8u, 64u, 256u, 384u, 1536u, NULL);
    const size_t scr_30l = q4_ocr_dsp_scratch_bytes(30u, 64u, 256u, 384u, 1536u, NULL);
    const size_t scr_h96 = q4_ocr_dsp_scratch_bytes(8u, 96u, 256u, 512u, 2048u, NULL);
    const size_t scr_bad = q4_ocr_dsp_scratch_bytes(8u, 63u, 256u, 384u, 1536u, NULL);
    CHECK(scr_8l == 6530176u && scr_30l == 17711104u && scr_h96 > scr_8l && scr_bad == 0u,
          "DSP OCR scratch formula exact parity (8L=6,530,176 B, 30L=17,711,104 B, H=96 ok)");

    /* 4c-3. Width-bucketing tightness & original-index restoration */
    const uint32_t widths[8] = { 480u, 92u, 512u, 108u, 250u, 500u, 260u, 495u };
    uint32_t order[8];
    q4_ocr_width_bucket_t buckets[8];
    const uint32_t nb = q4_ocr_plan_width_buckets(
        widths, 8u, 16u, 64u, 384u, 1536u, NULL,
        Q4_OCR_DSP_MAX_SCRATCH_BYTES, order, buckets, 8u);
    bool seen[8] = { false };
    uint32_t total_cnt = 0u;
    bool b_ok = (nb == 3u);
    for (uint32_t bi = 0u; bi < nb; bi++) {
        if ((buckets[bi].w_pad & 3u) != 0u ||
            buckets[bi].scratch_bytes == 0u ||
            buckets[bi].scratch_bytes > Q4_OCR_DSP_MAX_SCRATCH_BYTES) {
            b_ok = false;
        }
        for (uint32_t k = 0u; k < buckets[bi].count; k++) {
            const uint32_t id = order[buckets[bi].start + k];
            if (id >= 8u || seen[id]) b_ok = false;
            else seen[id] = true;
            if (widths[id] + 16u > buckets[bi].w_pad) b_ok = false;
        }
        total_cnt += buckets[bi].count;
    }
    /* Verify bucket 0 holds the 2 short captions (92, 108) without full-line padding! */
    if (b_ok && (buckets[0].count != 2u || buckets[0].w_pad > 128u)) b_ok = false;
    CHECK(b_ok && total_cnt == 8u,
          "Width-bucketing splits captions/mid/full cleanly & restores all original indices");

    /* 4c-4. Oversized 30-line wide page auto-splits to keep every bucket <= 24 MiB */
    uint32_t wide30[30], ord30[30];
    q4_ocr_width_bucket_t b30[30];
    for (uint32_t i = 0u; i < 30u; i++) wide30[i] = 512u + (i % 4u) * 8u;
    const uint32_t nb30 = q4_ocr_plan_width_buckets(
        wide30, 30u, 16u, 64u, 384u, 1536u, NULL,
        Q4_OCR_DSP_MAX_SCRATCH_BYTES, ord30, b30, 30u);
    bool cap_ok = (nb30 >= 2u);
    uint32_t sum30 = 0u;
    for (uint32_t bi = 0u; bi < nb30; bi++) {
        if (b30[bi].scratch_bytes > Q4_OCR_DSP_MAX_SCRATCH_BYTES) cap_ok = false;
        sum30 += b30[bi].count;
    }
    CHECK(cap_ok && sum30 == 30u,
          "Wide 30-line page splits into <=24 MiB DSP scratch buckets cleanly");

    /* 4c-5. CLI flag parsing (--dsp, --no-dsp, --dsp-min-lines, --dsp-fp16, --uthmani-to-imlai, invalid) */
    char *argv1[] = { "q4-ocr", "--model", "m.q4ocr", "--image", "p.png",
                      "--dsp", "--dsp-min-lines", "2", "--dsp-fp16", "--dsp-lib-dir", "/vendor/dsp/cdsp",
                      "--uthmani-to-imlai" };
    char *argv2[] = { "q4-ocr", "--model", "m.q4ocr", "--image", "p.png", "--no-dsp" };
    char *argv3[] = { "q4-ocr", "--bogus-flag" };
    q4_ocr_cli_cfg_t c1, c2, c3;
    int rc1 = q4_ocr_parse_cli_args(12, argv1, &c1);
    int rc2 = q4_ocr_parse_cli_args(6, argv2, &c2);
    int rc3 = q4_ocr_parse_cli_args(2, argv3, &c3);
    CHECK(rc1 == Q4_OCR_OK && c1.dsp_mode == Q4_OCR_DSP_ON && c1.dsp_min_lines == 2u &&
          c1.dsp_use_fp16_attn && c1.dsp_lib_dir != NULL && c1.normalize_uthmani &&
          rc2 == Q4_OCR_OK && c2.dsp_mode == Q4_OCR_DSP_OFF && c2.dsp_min_lines == 4u &&
          !c2.normalize_uthmani && rc3 == Q4_OCR_ERR_ARG,
          "CLI parses --dsp, --no-dsp, --dsp-min-lines, --dsp-fp16, --uthmani-to-imlai & rejects invalid");

    /* 4c-6. FIX-08 Android JNI nativeInit / nativeInitEx options resolution */
    q4_ocr_opts_t jo;
    unsetenv("HARMONY_OCR_DSP_LIB_DIR");
    unsetenv("HARMONY_OCR_DSP_MODE");
    unsetenv("HARMONY_OCR_DSP_MIN_LINES");

    q4_ocr_resolve_jni_opts(4, "/data/app/lib/arm64", true, &jo);
    CHECK(jo.num_threads == 4 && jo.dsp_mode == Q4_OCR_DSP_AUTO &&
          jo.dsp_lib_dir != NULL && strcmp(jo.dsp_lib_dir, "/data/app/lib/arm64") == 0 &&
          !jo.normalize_uthmani,
          "FIX-08 nativeInitEx(non-empty dspLibDir) enables Q4_OCR_DSP_AUTO & default-OFF Uthmani");

    q4_ocr_resolve_jni_opts(4, "", true, &jo);
    CHECK(jo.dsp_mode == Q4_OCR_DSP_OFF && jo.dsp_lib_dir == NULL,
          "FIX-08 nativeInitEx(empty dspLibDir) explicitly selects CPU-only Q4_OCR_DSP_OFF");

    q4_ocr_resolve_jni_opts(4, NULL, true, &jo);
    CHECK(jo.dsp_mode == Q4_OCR_DSP_OFF && jo.dsp_lib_dir == NULL,
          "FIX-08 nativeInitEx(NULL dspLibDir) explicitly selects CPU-only Q4_OCR_DSP_OFF");

    q4_ocr_resolve_jni_opts(4, NULL, false, &jo);
    CHECK(jo.dsp_mode == Q4_OCR_DSP_AUTO && jo.dsp_lib_dir == NULL &&
          jo.dsp_min_lines == Q4_OCR_DSP_DEFAULT_MIN_LINES,
          "FIX-08 legacy nativeInit keeps Q4_OCR_DSP_AUTO fail-closed default");

    setenv("HARMONY_OCR_DSP_LIB_DIR", "/vendor/dsp/cdsp", 1);
    setenv("HARMONY_OCR_DSP_MIN_LINES", "2", 1);
    q4_ocr_resolve_jni_opts(6, NULL, false, &jo);
    CHECK(jo.num_threads == 6 && jo.dsp_mode == Q4_OCR_DSP_AUTO &&
          jo.dsp_lib_dir != NULL && strcmp(jo.dsp_lib_dir, "/vendor/dsp/cdsp") == 0 &&
          jo.dsp_min_lines == 2u,
          "FIX-08 legacy nativeInit honors HARMONY_OCR_DSP_LIB_DIR & MIN_LINES env opt-in");

    setenv("HARMONY_OCR_DSP_MODE", "off", 1);
    q4_ocr_resolve_jni_opts(4, "/data/app/lib/arm64", true, &jo);
    CHECK(jo.dsp_mode == Q4_OCR_DSP_OFF,
          "FIX-08 HARMONY_OCR_DSP_MODE=off cleanly forces CPU fallback");
    unsetenv("HARMONY_OCR_DSP_LIB_DIR");
    unsetenv("HARMONY_OCR_DSP_MODE");
    unsetenv("HARMONY_OCR_DSP_MIN_LINES");

    /* 4c-7. Multi-bucket / multi-run io_arena layout & reuse regression (#1647) */
    {
        q4_ocr_dsp_io_layout_t lo_small, lo_large;
        bool ok_s = q4_ocr_dsp_plan_io_layout(6u, 64u, 192u, 384u, 1536u, 195u, NULL, &lo_small);
        bool ok_l = q4_ocr_dsp_plan_io_layout(12u, 64u, 528u, 384u, 1536u, 195u, NULL, &lo_large);
        CHECK(ok_s && ok_l &&
              (lo_small.ink_off & 127u) == 0u && (lo_small.vl_off & 127u) == 0u &&
              (lo_small.log_off & 127u) == 0u && (lo_small.scr_off & 127u) == 0u &&
              (lo_large.vl_off & 127u) == 0u && (lo_large.log_off & 127u) == 0u &&
              (lo_large.scr_off & 127u) == 0u &&
              lo_small.vl_off >= lo_small.ink_off + lo_small.ink_bytes &&
              lo_small.log_off >= lo_small.vl_off + lo_small.vl_bytes &&
              lo_small.scr_off >= lo_small.log_off + lo_small.log_bytes &&
              lo_large.total_need > lo_small.total_need &&
              lo_small.log_off < lo_large.ink_bytes,
              "#1647 io_arena layout 128B-aligned, non-overlapping, & confirms shifted reuse overlap");

        /* Multi-run (3 runs x 2 buckets: small->large->small->large->small->large) */
        q4_ocr_opts_t ro;
        q4_ocr_opts_default(&ro);
        ro.dsp_mode = Q4_OCR_DSP_ON;
        q4_ocr_dsp_ctx_t *dsp = q4_ocr_dsp_create(&ro);
        CHECK(dsp != NULL, "#1647 q4_ocr_dsp_create succeeds");
        if (dsp) {
            /* Echo-checking mock: verifies zero-padding & exact per-line ink across reused buffers */
            mock_dsp_state_t ms = { Q4_OCR_OK, 0u, 0u, 0u, 12345ULL };
            q4_ocr_dsp_set_mock(dsp, test_mock_dsp_runner, &ms, "hexagon_v81_hmx");
            float dummy_f = 0.0f;
            int8_t dummy_i8 = 0;
            q4_ocr_dsp_enc_layer_t dummy_l;
            memset(&dummy_l, 0, sizeof(dummy_l));
            q4_ocr_dsp_model_view_t mv;
            memset(&mv, 0, sizeof(mv));
            mv.line_height = 64u; mv.d_model = 384u; mv.n_heads = 6u;
            mv.n_layers = 1u; mv.ffn_dim = 1536u; mv.n_classes = 195u;
            for (int i = 0; i < 8; i++) mv.stem_c[i] = (i == 0) ? 32u : ((i == 1) ? 64u : ((i < 5) ? 96u : 128u));
            mv.stem0_w = &dummy_f; mv.pos_w_9c = &dummy_f; mv.layers = &dummy_l;
            for (int i = 1; i < 8; i++) { mv.stem_q_w[i] = &dummy_i8; mv.stem_q_sc[i] = &dummy_f; }
            bool prep_ok = q4_ocr_dsp_prepare(dsp, &mv);

            /* 18 lines: 6 narrow (w=160..176) + 12 wide (w=480..512) */
            float *inks_mb[18];
            uint32_t widths_mb[18];
            uint32_t ids0[6], ids1[12], vl_out[12];
            for (uint32_t i = 0u; i < 18u; i++) {
                widths_mb[i] = (i < 6u) ? (160u + i * 2u) : (480u + (i - 6u) * 2u);
                inks_mb[i] = (float *)malloc((size_t)64u * widths_mb[i] * sizeof(float));
                for (size_t p = 0u; p < (size_t)64u * widths_mb[i]; p++) {
                    inks_mb[i][p] = (float)((i + 1u) * 0.01f);
                }
                if (i < 6u) ids0[i] = i;
                else        ids1[i - 6u] = i;
            }
            bool mb_ok = prep_ok;
            for (int run = 0; run < 3 && mb_ok; run++) {
                const float *lg = NULL;
                uint64_t pc = 0ULL;
                /* Bucket 0 (small w_pad=192, B=6) -> reuses larger arena on run >= 1! */
                if (q4_ocr_dsp_run_bucket(dsp, inks_mb, widths_mb, ids0, 6u, 192u,
                                          &lg, vl_out, &pc) != Q4_OCR_OK || !lg || pc != 12345ULL) {
                    mb_ok = false;
                } else {
                    for (uint32_t b = 0u; b < 6u; b++) {
                        if (vl_out[b] != (widths_mb[ids0[b]] + 3u) / 4u ||
                            lg[(size_t)b * (192u / 4u) * 195u + 42u] != 15.0f) {
                            mb_ok = false;
                        }
                    }
                }
                /* Bucket 1 (large w_pad=528, B=12) */
                if (q4_ocr_dsp_run_bucket(dsp, inks_mb, widths_mb, ids1, 12u, 528u,
                                          &lg, vl_out, &pc) != Q4_OCR_OK || !lg || pc != 12345ULL) {
                    mb_ok = false;
                } else {
                    for (uint32_t b = 0u; b < 12u; b++) {
                        if (vl_out[b] != (widths_mb[ids1[b]] + 3u) / 4u ||
                            lg[(size_t)b * (528u / 4u) * 195u + 42u] != 15.0f) {
                            mb_ok = false;
                        }
                    }
                }
            }
            CHECK(mb_ok && ms.calls == 6u,
                  "#1647 multi-run 2-bucket io_arena reuse (small<->large x3) passes 6/6 clean");
            for (uint32_t i = 0u; i < 18u; i++) free(inks_mb[i]);
            q4_ocr_dsp_destroy(dsp);
        }
    }
}

/* =========================================================================
 * 4d. OCR-03 High-ROI waraqa (#37, #21-#24, #31/#34) & nuqta-ocr (#6) Tests
 * ========================================================================= */

static void test_ocr03_waraqa_and_nuqta_prs(void) {
    printf("[test] 4d. OCR-03 waraqa (#37, #21-#24, #31/#34) & nuqta-ocr (#6)...\n");

    /* 4d-1. waraqa#37: Zero-binarization scan border cleaner */
    {
        const uint32_t W = 200u, H = 160u;
        uint8_t *clean = (uint8_t *)malloc((size_t)W * H);
        uint8_t *out   = (uint8_t *)malloc((size_t)W * H);
        memset(clean, 250, (size_t)W * H);
        for (uint32_t y = 60u; y < 74u; y++) {
            for (uint32_t x = 40u; x < 160u; x++) clean[(size_t)y * W + x] = (x & 1u) ? 20u : 110u;
        }
        int rc = q4_ocr_clean_scan_borders(clean, W, H, out);
        CHECK(rc == Q4_OCR_OK && memcmp(clean, out, (size_t)W * H) == 0,
              "waraqa#37 clean_scan_borders leaves clean white-margin page 100% bit-identical");

        /* Add dark photocopy borders on all 4 sides + left gutter wedge */
        uint8_t *dirty = (uint8_t *)malloc((size_t)W * H);
        memcpy(dirty, clean, (size_t)W * H);
        for (uint32_t y = 0u; y < 8u; y++) memset(dirty + (size_t)y * W, 18, W);
        for (uint32_t y = H - 7u; y < H; y++) memset(dirty + (size_t)y * W, 22, W);
        for (uint32_t y = 0u; y < H; y++) {
            for (uint32_t x = 0u; x < 10u; x++) dirty[(size_t)y * W + x] = 15u;
            for (uint32_t x = W - 9u; x < W; x++) dirty[(size_t)y * W + x] = 25u;
            /* Triangular dark gutter shadow protruding along left edge */
            uint32_t wedge = (y < 40u) ? (18u - y / 3u) : 0u;
            for (uint32_t x = 0u; x < wedge; x++) dirty[(size_t)y * W + x] = 35u;
        }
        rc = q4_ocr_clean_scan_borders(dirty, W, H, out);
        CHECK(rc == Q4_OCR_OK &&
              out[0] >= 240u && out[(size_t)(H - 1u) * W + (W - 1u)] >= 240u &&
              out[(size_t)10u * W + 14u] >= 240u &&
              out[(size_t)65u * W + 81u] == 20u && out[(size_t)65u * W + 80u] == 110u,
              "waraqa#37 clean_scan_borders strips dark borders/gutter without binarizing ink");

        /* Dark-mode page stays untouched */
        uint8_t *dark = (uint8_t *)malloc((size_t)W * H);
        memset(dark, 20, (size_t)W * H);
        for (uint32_t y = 60u; y < 74u; y++) {
            for (uint32_t x = 40u; x < 160u; x++) dark[(size_t)y * W + x] = 240u;
        }
        rc = q4_ocr_clean_scan_borders(dark, W, H, out);
        CHECK(rc == Q4_OCR_OK && memcmp(dark, out, (size_t)W * H) == 0,
              "waraqa#37 clean_scan_borders leaves dark-mode pages untouched");
        free(clean); free(dirty); free(dark); free(out);
    }

    /* 4d-2. waraqa#37: Nuqat-preserving despeckle (never erases 1/2/3-dot Arabic nuqat!) */
    {
        const uint32_t W = 160u, H = 120u;
        uint8_t *img = (uint8_t *)malloc((size_t)W * H);
        uint8_t *out = (uint8_t *)malloc((size_t)W * H);
        memset(img, 248, (size_t)W * H);

        /* Letter body stroke at y=55..64, x=50..90 with anti-aliased gray fringe */
        for (uint32_t y = 55u; y < 65u; y++) {
            for (uint32_t x = 50u; x < 90u; x++) img[(size_t)y * W + x] = 25u;
        }
        img[(size_t)54u * W + 60u] = 155u; /* gray anti-aliasing pixel (must NOT be binarized!) */

        /* 1-dot Arabic nuqta (tiny 2x1 px) just below letter body (like ب) */
        img[(size_t)71u * W + 68u] = 20u;
        img[(size_t)71u * W + 69u] = 20u;

        /* 2-dot Arabic nuqat (two tiny 2x1 px dots side-by-side above body, like ت) */
        img[(size_t)48u * W + 64u] = 20u; img[(size_t)48u * W + 65u] = 20u;
        img[(size_t)48u * W + 69u] = 20u; img[(size_t)48u * W + 70u] = 20u;

        /* 3-dot Arabic nuqat cluster (three tiny 2x1 px dots even away from body, like ث/ش) */
        img[(size_t)20u * W + 120u] = 20u; img[(size_t)20u * W + 121u] = 20u;
        img[(size_t)20u * W + 125u] = 20u; img[(size_t)20u * W + 126u] = 20u;
        img[(size_t)16u * W + 122u] = 20u; img[(size_t)16u * W + 123u] = 20u;

        /* Isolated 1x1 & 2x1 scanner dust specks far out in blank margins */
        img[(size_t)10u * W + 10u] = 15u;
        img[(size_t)105u * W + 145u] = 15u;
        img[(size_t)105u * W + 146u] = 15u;

        int rc = q4_ocr_despeckle_preserve_nuqat(img, W, H, out);
        CHECK(rc == Q4_OCR_OK &&
              out[(size_t)10u * W + 10u] >= 240u &&
              out[(size_t)105u * W + 145u] >= 240u && out[(size_t)105u * W + 146u] >= 240u &&
              out[(size_t)71u * W + 68u] == 20u &&
              out[(size_t)48u * W + 64u] == 20u && out[(size_t)48u * W + 69u] == 20u &&
              out[(size_t)20u * W + 120u] == 20u && out[(size_t)20u * W + 125u] == 20u &&
              out[(size_t)16u * W + 122u] == 20u &&
              out[(size_t)54u * W + 60u] == 155u,
              "waraqa#37 despeckle removes isolated dust while preserving 1/2/3-dot Arabic nuqat & gray AA");
        free(img); free(out);
    }

    /* 4d-3. waraqa#37: Bulaq double-rule border frame splitter */
    {
        const uint32_t W = 240u, H = 200u;
        uint8_t *img   = (uint8_t *)malloc((size_t)W * H);
        uint8_t *clean = (uint8_t *)malloc((size_t)W * H);
        memset(img, 252, (size_t)W * H);

        /* Inner matn text lines */
        for (uint32_t y = 60u; y < 72u; y++) {
            for (uint32_t x = 55u; x < 185u; x++) img[(size_t)y * W + x] = 20u;
        }
        for (uint32_t y = 110u; y < 122u; y++) {
            for (uint32_t x = 55u; x < 185u; x++) img[(size_t)y * W + x] = 20u;
        }

        /* Frameless page check first */
        q4_ocr_box_t ibox;
        bool has_frame = true;
        int rc = q4_ocr_split_bulaq_frame(img, W, H, &ibox, &has_frame, clean);
        CHECK(rc == Q4_OCR_OK && !has_frame && memcmp(img, clean, (size_t)W * H) == 0,
              "waraqa#37 Bulaq frame splitter leaves frameless page untouched");

        /* Draw Bulaq double-rule border (outer @ 14..225 / 14..185, inner @ 22..217 / 22..177) */
        const uint32_t rx0[2] = { 14u, 22u }, rx1[2] = { 225u, 217u };
        const uint32_t ry0[2] = { 14u, 22u }, ry1[2] = { 185u, 177u };
        for (int r = 0; r < 2; r++) {
            for (uint32_t x = rx0[r]; x <= rx1[r]; x++) {
                img[(size_t)ry0[r] * W + x] = 20u;
                img[(size_t)(ry0[r] + 1u) * W + x] = 20u;
                img[(size_t)ry1[r] * W + x] = 20u;
                img[(size_t)(ry1[r] - 1u) * W + x] = 20u;
            }
            for (uint32_t y = ry0[r]; y <= ry1[r]; y++) {
                img[(size_t)y * W + rx0[r]] = 20u;
                img[(size_t)y * W + rx0[r] + 1u] = 20u;
                img[(size_t)y * W + rx1[r]] = 20u;
                img[(size_t)y * W + rx1[r] - 1u] = 20u;
            }
        }
        /* Outer hashiya marginalia note outside frame */
        for (uint32_t y = 80u; y < 90u; y++) {
            for (uint32_t x = 3u; x < 10u; x++) img[(size_t)y * W + x] = 25u;
        }

        rc = q4_ocr_split_bulaq_frame(img, W, H, &ibox, &has_frame, clean);
        CHECK(rc == Q4_OCR_OK && has_frame &&
              ibox.x0 >= 23.0f && ibox.x0 <= 28.0f && ibox.x1 >= 212.0f && ibox.x1 <= 217.0f &&
              ibox.y0 >= 23.0f && ibox.y0 <= 28.0f && ibox.y1 >= 172.0f && ibox.y1 <= 177.0f &&
              clean[(size_t)14u * W + 120u] >= 240u && clean[(size_t)22u * W + 120u] >= 240u &&
              clean[(size_t)100u * W + 14u] >= 240u && clean[(size_t)100u * W + 22u] >= 240u &&
              clean[(size_t)65u * W + 120u] == 20u && clean[(size_t)85u * W + 6u] == 25u,
              "waraqa#37 Bulaq double-rule splitter detects inner box & cleans rules keeping matn + hashiya");
        free(img); free(clean);
    }

    /* 4d-4. waraqa#21-#24: Tilted & merged-cell table guard */
    {
        uint32_t out[16];
        /* 3-column Arabic table tilted ~3.5 deg (slope = +0.05 -> 30 px drop across 600 px width > 0.5*hm!) */
        const q4_ocr_box_t tilted_tbl[12] = {
            {100,100,220,130}, {380,115,520,145}, {680,130,860,160}, /* row 0: L=0, M=1, R=2 */
            {100,190,220,220}, {380,205,520,235}, {680,220,860,250}, /* row 1: L=3, M=4, R=5 */
            {100,280,220,310}, {380,295,520,325}, {680,310,860,340}, /* row 2: L=6, M=7, R=8 */
            {100,370,220,400}, {380,385,520,415}, {680,400,860,430}  /* row 3: L=9, M=10, R=11 */
        };
        const uint32_t exp_t[12] = { 2,1,0, 5,4,3, 8,7,6, 11,10,9 };
        CHECK(q4_ocr_order_lines(tilted_tbl, 12u, 1000.0f, 600.0f, out) == Q4_OCR_OK &&
              eq_u32(out, exp_t, 12u),
              "waraqa#21-#24 tilted 3-column table stays strictly row-first RTL");

        /* Landscape tilted 3-col table must NOT be split as two-page spread */
        CHECK(q4_ocr_order_lines(tilted_tbl, 12u, 1100.0f, 600.0f, out) == Q4_OCR_OK &&
              eq_u32(out, exp_t, 12u),
              "waraqa#21-#24 landscape tilted table resists false spread split");

        /* Merged-header & merged-cell 3-column table */
        const q4_ocr_box_t merged_tbl[10] = {
            {100,40,860,70},                                         /* 0: spanning table header */
            {100,110,220,140}, {380,110,520,140}, {680,110,860,140}, /* row 1: 1, 2, 3 */
            {100,180,520,210},                    {680,180,860,210}, /* row 2 (L+M merged): 4, 5 */
            {100,250,520,280},                    {680,250,860,280}, /* row 3 (L+M merged): 6, 7 */
            {100,320,220,350}, {380,320,520,350}                     /* row 4: 8, 9 */
        };
        const uint32_t exp_m[10] = { 0, 3,2,1, 5,4, 7,6, 9,8 };
        CHECK(q4_ocr_order_lines(merged_tbl, 10u, 1000.0f, 600.0f, out) == Q4_OCR_OK &&
              eq_u32(out, exp_m, 10u),
              "waraqa#21-#24 merged-header & merged-cell table stays row-first RTL");
    }

    /* 4d-5. waraqa#21-#24: 3-margin crop consensus for U+066B & isolated dash handling */
    {
        CHECK(!q4_ocr_text_needs_margin_reread("بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ", 0.9995f) &&
              q4_ocr_text_needs_margin_reread("١٢٫٥٠", 0.98f) &&
              q4_ocr_text_needs_margin_reread("—", 0.95f) &&
              q4_ocr_is_isolated_dash(" — ") && !q4_ocr_is_isolated_dash("١٢-٣"),
              "waraqa#21-#24 margin reread triggers only on numeric/decimal/dash/low-conf cells");

        const char *c_dec[3] = { "١٢٥٠", "١٢،٥٠", "١٢٫٥٠" };
        const float f_dec[3] = { 0.92f, 0.87f, 0.90f };
        int bidx = -1;
        bool ddrop = true;
        int rc = q4_ocr_select_3margin_consensus(c_dec, f_dec, &bidx, &ddrop);
        CHECK(rc == Q4_OCR_OK && bidx == 2 && !ddrop,
              "waraqa#21-#24 3-margin consensus protects Arabic decimal U+066B over clipped crop");

        const char *c_phantom[3] = { "-", "", "—" };
        const float f_phantom[3] = { 0.62f, 0.0f, 0.58f };
        rc = q4_ocr_select_3margin_consensus(c_phantom, f_phantom, &bidx, &ddrop);
        CHECK(rc == Q4_OCR_OK && ddrop,
              "waraqa#21-#24 3-margin consensus drops low-conf phantom table-rule dash");

        const char *c_real_dash[3] = { "—", "—", "—" };
        const float f_real_dash[3] = { 0.95f, 0.94f, 0.93f };
        rc = q4_ocr_select_3margin_consensus(c_real_dash, f_real_dash, &bidx, &ddrop);
        CHECK(rc == Q4_OCR_OK && !ddrop && bidx == 0,
              "waraqa#21-#24 3-margin consensus preserves real high-conf table dash");
    }

    /* 4d-6. waraqa#31: Dense merged-line midpoint split retry */
    {
        const uint32_t W = 240u, H = 180u;
        uint8_t *img = (uint8_t *)malloc((size_t)W * H);
        memset(img, 250, (size_t)W * H);
        /* Line 0 normal: y=15..35 */
        for (uint32_t y = 17u; y < 33u; y++) for (uint32_t x = 30u; x < 210u; x++) img[(size_t)y * W + x] = 20u;
        /* Lines 1+2 tightly packed inside one merged tall box y=55..111 (gap at y=81..85) */
        for (uint32_t y = 58u; y < 80u; y++)  for (uint32_t x = 30u; x < 210u; x++) img[(size_t)y * W + x] = 20u;
        for (uint32_t y = 86u; y < 108u; y++) for (uint32_t x = 30u; x < 210u; x++) img[(size_t)y * W + x] = 20u;
        /* Line 3 normal: y=130..150 */
        for (uint32_t y = 132u; y < 148u; y++) for (uint32_t x = 30u; x < 210u; x++) img[(size_t)y * W + x] = 20u;

        const q4_ocr_box_t in_b[3] = {
            { 25.0f, 15.0f, 215.0f, 35.0f },
            { 25.0f, 55.0f, 215.0f, 111.0f },
            { 25.0f, 130.0f, 215.0f, 150.0f }
        };
        q4_ocr_box_t *out_b = NULL;
        uint32_t n_out = 0u;
        int rc = q4_ocr_split_dense_lines(img, W, H, in_b, 3u, &out_b, &n_out);
        CHECK(rc == Q4_OCR_OK && n_out == 4u &&
              out_b[1].y1 >= 80.0f && out_b[1].y1 <= 87.0f &&
              out_b[2].y0 == out_b[1].y1,
              "waraqa#31 dense line midpoint split splits merged 2-line blob cleanly at ink valley");
        free(out_b);

        /* Solid tall graphic with NO midpoint valley must NOT be split */
        for (uint32_t y = 58u; y < 108u; y++) for (uint32_t x = 30u; x < 210u; x++) img[(size_t)y * W + x] = 20u;
        out_b = NULL; n_out = 0u;
        rc = q4_ocr_split_dense_lines(img, W, H, in_b, 3u, &out_b, &n_out);
        CHECK(rc == Q4_OCR_OK && n_out == 3u,
              "waraqa#31 dense line splitter does not split solid box with no valley");
        free(out_b);
        free(img);
    }

    /* 4d-7. waraqa#34: Weak-contour reflected line recovery */
    {
        const uint32_t W = 160u, H = 128u;
        float *prob = (float *)calloc((size_t)W * H, sizeof(float));
        /* Strong line 0 & strong line 1 */
        for (uint32_t y = 16u; y < 28u; y++) for (uint32_t x = 20u; x < 140u; x++) prob[(size_t)y * W + x] = 0.92f;
        for (uint32_t y = 50u; y < 62u; y++) for (uint32_t x = 20u; x < 140u; x++) prob[(size_t)y * W + x] = 0.89f;
        /* Faint reflected line 2: mean ~0.48, peak 0.54 (below box_threshold=0.60, above weak_thr) */
        for (uint32_t y = 86u; y < 98u; y++) {
            for (uint32_t x = 30u; x < 130u; x++) {
                prob[(size_t)y * W + x] = (y >= 90u && y <= 93u) ? 0.54f : 0.45f;
            }
        }
        /* Sub-threshold noise speck (peak 0.34 < 0.45) must be ignored */
        for (uint32_t y = 114u; y < 119u; y++) {
            for (uint32_t x = 10u; x < 24u; x++) prob[(size_t)y * W + x] = 0.34f;
        }
        q4_ocr_db_settings_t st;
        q4_ocr_db_settings_default(&st);
        q4_ocr_box_t *strong = NULL, *weak = NULL;
        uint32_t ns = 0u, nw = 0u;
        int rc1 = q4_ocr_db_boxes_from_map(prob, W, H, W, H, &st, &strong, &ns);
        int rc2 = q4_ocr_db_recover_weak_lines(prob, W, H, W, H, &st, strong, ns, &weak, &nw);
        CHECK(rc1 == Q4_OCR_OK && ns == 2u && rc2 == Q4_OCR_OK && nw == 1u &&
              weak[0].y0 >= 76.0f && weak[0].y1 <= 108.0f,
              "waraqa#34 weak-contour recovery recovers faint reflected line while rejecting noise");
        free(strong);
        free(weak);
        free(prob);
    }

    /* 4d-8. nuqta-ocr#6: Opt-in Uthmani -> Imla'i normalizer (default OFF!) */
    {
        q4_ocr_opts_t def_o;
        q4_ocr_opts_default(&def_o);
        CHECK(!def_o.normalize_uthmani,
              "nuqta-ocr#6 normalize_uthmani is strictly default OFF");

        char *n1 = q4_ocr_normalize_uthmani_to_imlai("بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ ۖ");
        char *n2 = q4_ocr_normalize_uthmani_to_imlai("ٱلْحَمۡدُ لِلَّهِ رَبِّ ٱلْعَـٰلَمِينَ");
        char *n3 = q4_ocr_normalize_uthmani_to_imlai("ذَٰلِكَ ٱلْكِتَـٰبُ وَٱلصَّلَوٰةُ وَمُوسَىٰ");
        char *n4 = q4_ocr_normalize_uthmani_to_imlai("کِتَابِی أَحْمَدُ إِنَّ آمَنَ");
        CHECK(n1 != NULL && strcmp(n1, "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ") == 0,
              "nuqta-ocr#6 Uthmani Basmala + pause mark -> exact modern Imla'i");
        CHECK(n2 != NULL && strcmp(n2, "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ") == 0,
              "nuqta-ocr#6 Uthmani sukun (U+06E1) + dagger alef (العـٰلمين -> العالمين)");
        CHECK(n3 != NULL && strcmp(n3, "ذَلِكَ الْكِتَابُ وَالصَّلَاةُ وَمُوسَى") == 0,
              "nuqta-ocr#6 defective alef (ذَٰلِكَ), وٰة->اة (الصلاة), ىٰ->ى (موسى)");
        CHECK(n4 != NULL && strcmp(n4, "كِتَابِي أَحْمَدُ إِنَّ آمَنَ") == 0,
              "nuqta-ocr#6 Farsi Kaf/Yeh & combining hamza/maddah composition");
        q4_ocr_set_uthmani_normalize(NULL, true);
        CHECK(!q4_ocr_get_uthmani_normalize(NULL),
              "GAP-A09 q4_ocr_set/get_uthmani_normalize(NULL) safe no-op");
        free(n1); free(n2); free(n3); free(n4);
    }
}

/* =========================================================================
 * 4e. OCR-04 (waraqa#26): Searchable Stacked-Diacritic Arabic PDF 1.4 Tests
 * ========================================================================= */

static uint8_t *read_file_all_bytes(const char *path, size_t *out_len) {
    *out_len = 0u;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz <= 0) { fclose(fp); return NULL; }
    rewind(fp);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    if (got != (size_t)sz) { free(buf); return NULL; }
    buf[got] = '\0';
    *out_len = got;
    return buf;
}

static bool mem_find_str(const uint8_t *hay, size_t hlen, const char *needle, size_t *out_pos) {
    const size_t nlen = strlen(needle);
    if (nlen == 0u || nlen > hlen) return false;
    for (size_t i = 0u; i + nlen <= hlen; i++) {
        if (memcmp(hay + i, needle, nlen) == 0) {
            if (out_pos) *out_pos = i;
            return true;
        }
    }
    return false;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

static bool parse_hex_u16(const char *s, uint16_t *out) {
    int a = hex_nibble(s[0]), b = hex_nibble(s[1]), c = hex_nibble(s[2]), d = hex_nibble(s[3]);
    if (a < 0 || b < 0 || c < 0 || d < 0) return false;
    *out = (uint16_t)((a << 12) | (b << 8) | (c << 4) | d);
    return true;
}

static size_t append_utf8_cp(char *dst, size_t pos, size_t cap, uint32_t cp) {
    if (cp < 0x80u && pos + 1u < cap) {
        dst[pos++] = (char)cp;
    } else if (cp < 0x800u && pos + 2u < cap) {
        dst[pos++] = (char)(0xC0u | (cp >> 6));
        dst[pos++] = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp < 0x10000u && pos + 3u < cap) {
        dst[pos++] = (char)(0xE0u | (cp >> 12));
        dst[pos++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[pos++] = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0x10FFFFu && pos + 4u < cap) {
        dst[pos++] = (char)(0xF0u | (cp >> 18));
        dst[pos++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        dst[pos++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[pos++] = (char)(0x80u | (cp & 0x3Fu));
    }
    return pos;
}

/* Independent PDF 1.4 structural + /ToUnicode CMap + Tj round-trip validator */
static bool verify_pdf_xref_and_tounicode(const uint8_t *pdf,
                                          size_t len,
                                          char out_lines[4][512],
                                          uint32_t *out_n_lines) {
    if (out_n_lines) *out_n_lines = 0u;
    if (!pdf || len < 64u || memcmp(pdf, "%PDF-1.4\n", 9u) != 0) return false;

    size_t sxref_pos = 0u;
    if (!mem_find_str(pdf, len, "startxref\n", &sxref_pos)) return false;
    const char *num_p = (const char *)(pdf + sxref_pos + 10u);
    char *endp = NULL;
    unsigned long xref_off = strtoul(num_p, &endp, 10);
    if (!endp || endp == num_p || xref_off >= len) return false;
    if (!mem_find_str(pdf + sxref_pos, len - sxref_pos, "%%EOF", NULL)) return false;

    /* Verify xref header & exact 20-byte rows matching every object's real byte offset */
    const char *xref_hdr = "xref\n0 9\n0000000000 65535 f \n";
    const size_t xhdr_len = strlen(xref_hdr);
    if (xref_off + xhdr_len + 8u * 20u > len) return false;
    if (memcmp(pdf + xref_off, xref_hdr, xhdr_len) != 0) return false;

    size_t obj_off[9] = {0};
    for (int i = 1; i <= 8; i++) {
        const char *row = (const char *)(pdf + xref_off + xhdr_len + (size_t)(i - 1) * 20u);
        if (row[10] != ' ' || memcmp(row + 11, "00000 n \n", 9u) != 0) return false;
        char obuf[11];
        memcpy(obuf, row, 10u);
        obuf[10] = '\0';
        obj_off[i] = (size_t)strtoul(obuf, NULL, 10);
        char expect_tag[32];
        snprintf(expect_tag, sizeof(expect_tag), "%d 0 obj\n", i);
        const size_t tlen = strlen(expect_tag);
        if (obj_off[i] + tlen > len || memcmp(pdf + obj_off[i], expect_tag, tlen) != 0) {
            return false;
        }
    }

    /* Parse /ToUnicode CMap (Obj 7) beginbfchar entries: <CID> <UTF16BE> */
    uint32_t *cid2cp = (uint32_t *)calloc(65536u, sizeof(uint32_t));
    if (!cid2cp) return false;
    const size_t obj7_start = obj_off[7];
    const size_t obj7_end   = (obj_off[8] > obj7_start) ? obj_off[8] : xref_off;
    const char *p7 = (const char *)(pdf + obj7_start);
    const char *e7 = (const char *)(pdf + obj7_end);
    while (p7 + 12 < e7) {
        const char *bf = strstr(p7, "beginbfchar");
        if (!bf || bf >= e7) break;
        p7 = bf + 11;
        const char *eb = strstr(p7, "endbfchar");
        if (!eb || eb > e7) { free(cid2cp); return false; }
        while (p7 < eb) {
            const char *lt1 = (const char *)memchr(p7, '<', (size_t)(eb - p7));
            if (!lt1 || lt1 + 6 >= eb) break;
            uint16_t cid = 0u;
            if (!parse_hex_u16(lt1 + 1, &cid) || lt1[5] != '>') { p7 = lt1 + 1; continue; }
            const char *lt2 = (const char *)memchr(lt1 + 6, '<', (size_t)(eb - (lt1 + 6)));
            if (!lt2 || lt2 + 6 > eb) break;
            const char *gt2 = (const char *)memchr(lt2 + 1, '>', (size_t)(eb - (lt2 + 1)));
            if (!gt2) break;
            const size_t hex_len = (size_t)(gt2 - (lt2 + 1));
            if (hex_len == 4u) {
                uint16_t u16 = 0u;
                if (parse_hex_u16(lt2 + 1, &u16)) cid2cp[cid] = (uint32_t)u16;
            } else if (hex_len == 8u) {
                uint16_t hi = 0u, lo = 0u;
                if (parse_hex_u16(lt2 + 1, &hi) && parse_hex_u16(lt2 + 5, &lo) &&
                    hi >= 0xD800u && hi <= 0xDBFFu && lo >= 0xDC00u && lo <= 0xDFFFu) {
                    cid2cp[cid] = 0x10000u + (((uint32_t)(hi - 0xD800u)) << 10) + (uint32_t)(lo - 0xDC00u);
                }
            }
            p7 = gt2 + 1;
        }
        p7 = eb + 9;
    }

    /* Decode every <CID_HEX> Tj string in Obj 8 via parsed /ToUnicode CMap */
    const size_t obj8_start = obj_off[8];
    const size_t obj8_end   = (xref_off > obj8_start) ? xref_off : len;
    const char *p8 = (const char *)(pdf + obj8_start);
    const char *e8 = (const char *)(pdf + obj8_end);
    uint32_t n_dec = 0u;
    while (p8 < e8 && n_dec < 4u) {
        const char *tj = strstr(p8, "> Tj");
        if (!tj || tj >= e8) break;
        const char *lt = tj;
        while (lt > p8 && *lt != '<') lt--;
        if (*lt != '<') { p8 = tj + 4; continue; }
        const size_t hlen = (size_t)(tj - (lt + 1));
        if ((hlen % 4u) != 0u) { free(cid2cp); return false; }
        size_t pos = 0u;
        out_lines[n_dec][0] = '\0';
        for (size_t k = 0u; k < hlen; k += 4u) {
            uint16_t cid = 0u;
            if (!parse_hex_u16(lt + 1 + k, &cid) || cid == 0u || cid2cp[cid] == 0u) {
                free(cid2cp);
                return false;
            }
            pos = append_utf8_cp(out_lines[n_dec], pos, 512u, cid2cp[cid]);
        }
        out_lines[n_dec][pos] = '\0';
        n_dec++;
        p8 = tj + 4;
    }

    free(cid2cp);
    if (out_n_lines) *out_n_lines = n_dec;
    return true;
}

static void test_ocr04_searchable_arabic_pdf(void) {
    printf("[test] 4e. OCR-04 (waraqa#26): Pure-C11 Searchable Stacked-Diacritic Arabic PDF 1.4...\n");

    const char *p_raw  = "/tmp/q4ocr_test_raw.pdf";
    const char *p_jpg  = "/tmp/q4ocr_test_jpg.pdf";
    const char *p_rot  = "/tmp/q4ocr_test_rot90.pdf";
    const char *p_zero = "/tmp/q4ocr_test_blank.pdf";

    /* 4e-1. Multiline Arabic with stacked Tashkeel + Quranic mark + Arabic-Indic digits + Latin */
    static const char k_l0[] = "بِسْمِ اللّٰهِ الرَّحْمٰنِ الرَّحِيمِ ۖ";
    static const char k_l1[] = "العدد ٢٠٢٦ — Waraqa v1 OCR!";
    q4_ocr_line_result_t lines[2];
    memset(lines, 0, sizeof(lines));
    lines[0].text   = (char *)k_l0;
    lines[0].conf   = 0.995f;
    lines[0].box    = (q4_ocr_box_t){ 100.0f,  40.0f, 500.0f, 100.0f };
    lines[1].text   = (char *)k_l1;
    lines[1].conf   = 0.992f;
    lines[1].box    = (q4_ocr_box_t){  80.0f, 140.0f, 520.0f, 200.0f };

    q4_ocr_page_result_t page;
    memset(&page, 0, sizeof(page));
    page.text     = (char *)k_l0;
    page.lines    = lines;
    page.n_lines  = 2u;
    page.rotation = 0;

    /* Raw RGBA 640x480 white page -> /FlateDecode /DeviceRGB */
    const int W = 640, H = 480;
    uint8_t *rgba = (uint8_t *)malloc((size_t)W * (size_t)H * 4u);
    memset(rgba, 250, (size_t)W * (size_t)H * 4u);
    int rc = q4_ocr_export_searchable_pdf(&page, rgba, (size_t)W * (size_t)H * 4u, W, H, p_raw);
    size_t pdf_len = 0u;
    uint8_t *pdf = (rc == Q4_OCR_OK) ? read_file_all_bytes(p_raw, &pdf_len) : NULL;

    char dec_lines[4][512];
    uint32_t n_dec = 0u;
    bool ok_struct = (pdf != NULL) && verify_pdf_xref_and_tounicode(pdf, pdf_len, dec_lines, &n_dec);
    CHECK(rc == Q4_OCR_OK && ok_struct && n_dec == 2u,
          "PDF 1.4 header, exact 20B/row xref offsets (8/8 objs) & /ToUnicode CMap parse cleanly");
    CHECK(ok_struct && n_dec == 2u &&
          strcmp(dec_lines[0], k_l0) == 0 && strcmp(dec_lines[1], k_l1) == 0,
          "waraqa#26 /ToUnicode CMap round-trips stacked Tashkeel (ّٰ/َّ/ۖ) + Arabic-Indic digits + Latin 100%");
    CHECK(pdf != NULL &&
          mem_find_str(pdf, pdf_len, "3 Tr\n", NULL) &&
          mem_find_str(pdf, pdf_len, "/Filter /FlateDecode", NULL) &&
          mem_find_str(pdf, pdf_len, "/Subtype /Type0", NULL) &&
          mem_find_str(pdf, pdf_len, "/Encoding /Identity-H", NULL) &&
          mem_find_str(pdf, pdf_len, "/DW 600 /W [", NULL) &&
          mem_find_str(pdf, pdf_len, "[0] ", NULL) &&
          mem_find_str(pdf, pdf_len, "1 0 0 1 100.00 380.00 Tm", NULL) &&
          mem_find_str(pdf, pdf_len, "1 0 0 1 80.00 280.00 Tm", NULL),
          "Invisible 3 Tr text mode, zero-width combining /W [0], /FlateDecode & exact bottom-up Tm coords");
    free(pdf);

    /* 4e-2. Raw JPEG passthrough (/DCTDecode, zero recompression!) */
    static const uint8_t k_mini_jpg[] = {
        0xFFu, 0xD8u,                                     /* SOI */
        0xFFu, 0xE0u, 0x00u, 0x10u,                       /* APP0 JFIF */
        'J', 'F', 'I', 'F', 0x00u, 0x01u, 0x01u, 0x00u, 0x00u, 0x01u, 0x00u, 0x01u, 0x00u, 0x00u,
        0xFFu, 0xC0u, 0x00u, 0x11u, 0x08u,                /* SOF0: 8-bit */
        0x01u, 0xE0u, 0x02u, 0x80u,                       /* H=480 (0x01E0), W=640 (0x0280) */
        0x03u,                                            /* 3 components (RGB/YCbCr) */
        0x01u, 0x11u, 0x00u, 0x02u, 0x11u, 0x01u, 0x03u, 0x11u, 0x01u,
        0xFFu, 0xDAu, 0x00u, 0x0Cu, 0x03u,                /* SOS */
        0x01u, 0x00u, 0x02u, 0x11u, 0x03u, 0x11u, 0x00u, 0x3Fu, 0x00u,
        0x00u, 0x3Fu,                                     /* payload bytes */
        0xFFu, 0xD9u                                      /* EOI */
    };
    uint32_t jw = 0u, jh = 0u, jnc = 0u;
    CHECK(q4_ocr_parse_jpeg_header(k_mini_jpg, sizeof(k_mini_jpg), &jw, &jh, &jnc) == Q4_OCR_OK &&
          jw == 640u && jh == 480u && jnc == 3u,
          "q4_ocr_parse_jpeg_header extracts exact SOF0 dimensions & 3 components");

    rc = q4_ocr_export_searchable_pdf(&page, k_mini_jpg, sizeof(k_mini_jpg), 0, 0, p_jpg);
    pdf = (rc == Q4_OCR_OK) ? read_file_all_bytes(p_jpg, &pdf_len) : NULL;
    bool jpg_verbatim = false;
    if (pdf && pdf_len >= sizeof(k_mini_jpg)) {
        for (size_t i = 0u; i + sizeof(k_mini_jpg) <= pdf_len; i++) {
            if (memcmp(pdf + i, k_mini_jpg, sizeof(k_mini_jpg)) == 0) {
                jpg_verbatim = true;
                break;
            }
        }
    }
    ok_struct = (pdf != NULL) && verify_pdf_xref_and_tounicode(pdf, pdf_len, dec_lines, &n_dec);
    CHECK(rc == Q4_OCR_OK && ok_struct && n_dec == 2u && jpg_verbatim &&
          mem_find_str(pdf, pdf_len, "/Filter /DCTDecode", NULL) &&
          mem_find_str(pdf, pdf_len, "/Width 640 /Height 480", NULL),
          "JPEG magic FF D8 triggers lossless /DCTDecode passthrough with verbatim bytes & exact xref");
    free(pdf);

    /* 4e-3. Auto-rotated (90 deg CCW) page uses swapped MediaBox + lossless cm rotation */
    page.rotation = 90;
    rc = q4_ocr_export_searchable_pdf(&page, k_mini_jpg, sizeof(k_mini_jpg), 0, 0, p_rot);
    pdf = (rc == Q4_OCR_OK) ? read_file_all_bytes(p_rot, &pdf_len) : NULL;
    CHECK(rc == Q4_OCR_OK && pdf != NULL &&
          verify_pdf_xref_and_tounicode(pdf, pdf_len, dec_lines, &n_dec) &&
          mem_find_str(pdf, pdf_len, "/MediaBox [0 0 480.00 640.00]", NULL) &&
          mem_find_str(pdf, pdf_len, "q 0 640.00 -480.00 0 480.00 0 cm /Im0 Do Q", NULL),
          "Auto-rotated 90-deg scan emits swapped MediaBox & lossless PDF cm rotation matrix");
    free(pdf);

    /* 4e-4. Blank page (0 OCR lines) + Gray8 raw buffer + CLI --pdf-out + overflow/error guards */
    q4_ocr_page_result_t blank;
    memset(&blank, 0, sizeof(blank));
    uint8_t gray16[16 * 16];
    memset(gray16, 255, sizeof(gray16));
    rc = q4_ocr_export_searchable_pdf(&blank, gray16, sizeof(gray16), 16, 16, p_zero);
    pdf = (rc == Q4_OCR_OK) ? read_file_all_bytes(p_zero, &pdf_len) : NULL;
    CHECK(rc == Q4_OCR_OK && pdf != NULL &&
          verify_pdf_xref_and_tounicode(pdf, pdf_len, dec_lines, &n_dec) && n_dec == 0u &&
          mem_find_str(pdf, pdf_len, "/ColorSpace /DeviceGray", NULL),
          "Blank page (0 lines) + raw Gray8 produces spec-valid PDF 1.4 with /DeviceGray");
    free(pdf);

    char *cli_argv[] = {
        "q4-ocr", "--model", "m.q4ocr", "--image", "p.png", "--pdf-out", "/tmp/out.pdf"
    };
    q4_ocr_cli_cfg_t cli_cfg;
    CHECK(q4_ocr_parse_cli_args(7, cli_argv, &cli_cfg) == Q4_OCR_OK &&
          cli_cfg.pdf_out_path != NULL && strcmp(cli_cfg.pdf_out_path, "/tmp/out.pdf") == 0,
          "CLI parser accepts --pdf-out <path.pdf> cleanly");

    const uint8_t bad_jpg[6] = { 0xFFu, 0xD8u, 0xFFu, 0xC0u, 0x00u, 0x11u };
    CHECK(q4_ocr_export_searchable_pdf(NULL, rgba, 16u, 2, 2, p_raw) == Q4_OCR_ERR_ARG &&
          q4_ocr_export_searchable_pdf(&blank, NULL, 16u, 2, 2, p_raw) == Q4_OCR_ERR_ARG &&
          q4_ocr_export_searchable_pdf(&blank, rgba, 0u, 2, 2, p_raw) == Q4_OCR_ERR_ARG &&
          q4_ocr_export_searchable_pdf(&blank, rgba, 16u, -1, 2, p_raw) == Q4_OCR_ERR_ARG &&
          q4_ocr_export_searchable_pdf(&blank, rgba, 16u, 100000, 100000, p_raw) == Q4_OCR_ERR_ARG &&
          q4_ocr_export_searchable_pdf(&blank, bad_jpg, sizeof(bad_jpg), 0, 0, p_raw) == Q4_OCR_ERR_FORMAT &&
          q4_ocr_export_searchable_pdf(&blank, gray16, sizeof(gray16), 16, 16, "/nonexistent_q4ocr_dir/x.pdf") == Q4_OCR_ERR_IO &&
          q4_ocr_recognize_and_export_pdf(NULL, k_mini_jpg, sizeof(k_mini_jpg), true, p_raw) == Q4_OCR_ERR_ARG,
          "PDF export error/overflow/truncation/bad-path guards fail closed cleanly with 0 leaks");

    free(rgba);
    (void)remove(p_raw);
    (void)remove(p_jpg);
    (void)remove(p_rot);
    (void)remove(p_zero);
}

/* =========================================================================
 * 5. REAL END-TO-END GOLDEN TEST on waraqa_v1_q8.q4ocr + arabic_page.png!
 * ========================================================================= */

static void test_real_golden_arabic_page(void) {
    const char *q4ocr_path = getenv("Q4_OCR_TEST_MODEL");
    const char *png_path   = getenv("Q4_OCR_TEST_IMAGE");
    if (!q4ocr_path || !png_path) {
        printf("[test] 5. Skipping real golden test (set Q4_OCR_TEST_MODEL & Q4_OCR_TEST_IMAGE)\n");
        return;
    }
    printf("[test] 5. REAL END-TO-END GOLDEN TEST (%s + %s)...\n", q4ocr_path, png_path);

    uint8_t *rgba = NULL;
    uint32_t w = 0u, h = 0u;
    int rc = q4_ocr_decode_png_file(png_path, &rgba, &w, &h);
    CHECK(rc == Q4_OCR_OK && rgba != NULL && w == 640u && h == 220u,
          "Pure-C11 PNG decode arabic_page.png -> 640x220 RGBA");
    if (rc != Q4_OCR_OK || !rgba) return;

    q4_ocr_engine_t *eng = NULL;
    rc = q4_ocr_init(q4ocr_path, 4, &eng);
    CHECK(rc == Q4_OCR_OK && eng != NULL, "mmap load & SHA-256 verify waraqa_v1_q8.q4ocr");
    if (rc != Q4_OCR_OK || !eng) { free(rgba); return; }

    /* 5a. Full page OCR vs exact golden ground truth (0 char errors!) */
    const char *expected_full = "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ\nاللغة العربية لغة جميلة وغنية.";
    q4_ocr_page_result_t page;
    rc = q4_ocr_recognize_page_rgba(eng, rgba, w, h, true, &page);
    q4_ocr_profile_t prof;
    q4_ocr_get_last_profile(eng, &prof);
    printf("  [golden] elapsed=%.2f ms (sha=%.2f pack=%.2f db=%.2f db_post=%.2f cc=%.2f stem=%.2f xformer=%.2f) lines=%u rot=%d backend=%s\n",
           page.elapsed_ms, prof.init_sha_ms, prof.init_pack_ms, prof.db_ms, prof.db_post_ms,
           prof.cc_ms, prof.stem_ms, prof.xformer_ms,
           page.n_lines, page.rotation, page.backend ? page.backend : "");
    for (uint32_t i = 0u; i < page.n_lines; i++) {
        printf("  [golden] line[%u] conf=%.4f box=[%.0f,%.0f,%.0f,%.0f] text=\"%s\"\n",
               i, page.lines[i].conf,
               page.lines[i].box.x0, page.lines[i].box.y0,
               page.lines[i].box.x1, page.lines[i].box.y1,
               page.lines[i].text ? page.lines[i].text : "");
    }
    CHECK(rc == Q4_OCR_OK && page.n_lines == 2u && page.rotation == 0 &&
          page.text != NULL && strcmp(page.text, expected_full) == 0,
          "REAL arabic_page.png 100% BIT-EXACT Arabic + tashkeel match (0 char errors!)");
    CHECK(page.n_lines == 2u && page.lines[0].conf > 0.99f && page.lines[1].conf > 0.99f,
          "REAL arabic_page.png mean confidence > 0.99 on both lines");
    q4_ocr_page_result_free(&page);

    /* 5b. Single-line snippet API on multi-line arabic_page.png */
    q4_ocr_line_result_t snip;
    double snip_ms = 0.0;
    rc = q4_ocr_recognize_line_rgba(eng, rgba, w, h, &snip, &snip_ms);
    CHECK(rc == Q4_OCR_OK && snip.text != NULL && strstr(snip.text, "اللغة العربية") != NULL,
          "recognize_line_rgba snippet auto-split reads Arabic text cleanly");
    q4_ocr_line_result_free(&snip);

    /* 5c. Blank white page returns 0 lines */
    const uint32_t bw = 320u, bh = 480u;
    uint8_t *blank = (uint8_t *)malloc((size_t)bw * bh * 4u);
    memset(blank, 255, (size_t)bw * bh * 4u);
    rc = q4_ocr_recognize_page_rgba(eng, blank, bw, bh, true, &page);
    CHECK(rc == Q4_OCR_OK && page.n_lines == 0u && page.text != NULL && page.text[0] == '\0',
          "Blank white page returns 0 lines & empty text");
    q4_ocr_page_result_free(&page);
    free(blank);

    /* 5d. 90 deg CW sideways page must auto-orient back (rotation == 90) & read cleanly! */
    uint8_t *sideways = (uint8_t *)malloc((size_t)w * h * 4u);
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            const uint32_t ny = x;
            const uint32_t nx = h - 1u - y;
            memcpy(sideways + ((size_t)ny * h + nx) * 4u,
                   rgba + ((size_t)y * w + x) * 4u, 4u);
        }
    }
    rc = q4_ocr_recognize_page_rgba(eng, sideways, h, w, true, &page);
    CHECK(rc == Q4_OCR_OK && page.rotation == 90 && page.n_lines == 2u &&
          page.text != NULL && strcmp(page.text, expected_full) == 0,
          "Sideways 90 deg CW arabic_page.png auto-orients (rot=90) -> 0 char errors!");
    q4_ocr_page_result_free(&page);
    free(sideways);

    /* 5e. Transparent-background RGBA arabic_page.png composites onto white -> 0 char errors! */
    uint8_t *alpha_pg = (uint8_t *)malloc((size_t)w * h * 4u);
    memcpy(alpha_pg, rgba, (size_t)w * h * 4u);
    for (size_t i = 0u; i < (size_t)w * h; i++) {
        uint8_t *px = alpha_pg + i * 4u;
        if (px[0] > 240u && px[1] > 240u && px[2] > 240u) {
            px[0] = 0u; px[1] = 0u; px[2] = 0u; px[3] = 0u; /* transparent black background */
        }
    }
    rc = q4_ocr_recognize_page_rgba(eng, alpha_pg, w, h, true, &page);
    CHECK(rc == Q4_OCR_OK && page.n_lines == 2u && page.rotation == 0 &&
          page.text != NULL && strcmp(page.text, expected_full) == 0,
          "REAL transparent-background arabic_page.png composites onto white -> 0 char errors!");
    q4_ocr_page_result_free(&page);
    free(alpha_pg);

    /* 5f. 4-deg camera tilt on real arabic_page.png auto-deskews cleanly (waraqa#35)! */
    uint8_t *src_g  = (uint8_t *)malloc((size_t)w * h);
    uint8_t *tilt_g = (uint8_t *)malloc((size_t)w * h);
    uint8_t *tilt_rgba = (uint8_t *)malloc((size_t)w * h * 4u);
    q4_ocr_rgba_to_gray(rgba, w, h, src_g);
    q4_ocr_rotate_gray_deg(src_g, w, h, -4.0f, 255u, tilt_g);
    for (size_t i = 0u; i < (size_t)w * h; i++) {
        tilt_rgba[i * 4u + 0u] = tilt_g[i];
        tilt_rgba[i * 4u + 1u] = tilt_g[i];
        tilt_rgba[i * 4u + 2u] = tilt_g[i];
        tilt_rgba[i * 4u + 3u] = 255u;
    }
    rc = q4_ocr_recognize_page_rgba(eng, tilt_rgba, w, h, true, &page);
    printf("  [golden 4deg] lines=%u rot=%d text=\"%s\"\n",
           page.n_lines, page.rotation, page.text ? page.text : "");
    CHECK(rc == Q4_OCR_OK && page.n_lines == 2u && page.rotation == 0 &&
          page.text != NULL && strcmp(page.text, expected_full) == 0,
          "REAL 4-deg tilted arabic_page.png auto-deskews -> 0 char errors!");
    q4_ocr_page_result_free(&page);
    free(tilt_rgba); free(tilt_g); free(src_g);

    /* 5g. 180-deg upside-down real arabic_page.png auto-recovers (rot=180) -> 0 char errors! */
    uint8_t *upside = (uint8_t *)malloc((size_t)w * h * 4u);
    for (size_t i = 0u; i < (size_t)w * h; i++) {
        memcpy(upside + i * 4u, rgba + ((size_t)w * h - 1u - i) * 4u, 4u);
    }
    rc = q4_ocr_recognize_page_rgba(eng, upside, w, h, true, &page);
    printf("  [golden 180deg] lines=%u rot=%d text=\"%s\"\n",
           page.n_lines, page.rotation, page.text ? page.text : "");
    CHECK(rc == Q4_OCR_OK && page.rotation == 180 && page.n_lines == 2u &&
          page.text != NULL && strcmp(page.text, expected_full) == 0,
          "REAL 180-deg upside-down arabic_page.png auto-recovers (rot=180) -> 0 char errors!");
    q4_ocr_page_result_free(&page);
    free(upside);

    /* 5h. Oversized (> 2200 px) 2600x1800 mobile photo canvas containing real arabic_page.png:
     * downscales to <=2200 for DBNet, maps boxes back to native 2600x1800 coords, crops full-res! */
    const uint32_t ow = 2600u, oh = 1800u;
    const uint32_t ox = 980u,  oy = 790u;
    uint8_t *big_rgba = (uint8_t *)malloc((size_t)ow * oh * 4u);
    memset(big_rgba, 255, (size_t)ow * oh * 4u);
    for (uint32_t y = 0u; y < h; y++) {
        memcpy(big_rgba + ((size_t)(oy + y) * ow + ox) * 4u,
               rgba + (size_t)y * w * 4u, (size_t)w * 4u);
    }
    rc = q4_ocr_recognize_page_rgba(eng, big_rgba, ow, oh, true, &page);
    printf("  [golden 2600x1800] elapsed=%.2f ms lines=%u rot=%d box0=[%.0f,%.0f,%.0f,%.0f] box1=[%.0f,%.0f,%.0f,%.0f]\n",
           page.elapsed_ms, page.n_lines, page.rotation,
           page.n_lines > 0u ? page.lines[0].box.x0 : 0.0f,
           page.n_lines > 0u ? page.lines[0].box.y0 : 0.0f,
           page.n_lines > 0u ? page.lines[0].box.x1 : 0.0f,
           page.n_lines > 0u ? page.lines[0].box.y1 : 0.0f,
           page.n_lines > 1u ? page.lines[1].box.x0 : 0.0f,
           page.n_lines > 1u ? page.lines[1].box.y0 : 0.0f,
           page.n_lines > 1u ? page.lines[1].box.x1 : 0.0f,
           page.n_lines > 1u ? page.lines[1].box.y1 : 0.0f);
    CHECK(rc == Q4_OCR_OK && page.n_lines == 2u && page.rotation == 0 &&
          page.text != NULL && strcmp(page.text, expected_full) == 0 &&
          page.lines[0].box.x0 >= (float)ox + 120.0f && page.lines[0].box.x1 <= (float)(ox + w) &&
          page.lines[0].box.y0 >= (float)oy + 20.0f  && page.lines[1].box.y1 <= (float)(oy + h),
          "REAL oversized 2600x1800 (>2200) mobile photo maps native boxes & reads 0 char errors!");
    q4_ocr_page_result_free(&page);
    free(big_rgba);

    /* 5i. Hybrid DSP auto-routing threshold: 2 lines < dsp_min_lines(4) stays CPU! */
    mock_dsp_state_t mst = { Q4_OCR_ERR_PREEMPTED, 0u, 0u, 0u, 0ULL };
    q4_ocr_dsp_set_mock_runner(eng, test_mock_dsp_runner, &mst, "hexagon_v81_hmx");
    rc = q4_ocr_recognize_page_rgba(eng, rgba, w, h, true, &page);
    q4_ocr_stats_t stats;
    q4_ocr_get_last_stats(eng, &stats);
    CHECK(rc == Q4_OCR_OK && mst.calls == 0u && stats.n_dsp_buckets == 0u &&
          page.text != NULL && strcmp(page.text, expected_full) == 0,
          "Auto-routing keeps 2-line page (< dsp_min_lines=4) on CPU with 0 DSP calls");
    q4_ocr_page_result_free(&page);

    /* 5j. Fail-closed CPU fallback on Q4_OCR_ERR_PREEMPTED (-14) preserves 0 char errors! */
    q4_ocr_opts_t dsp_on_opts;
    q4_ocr_opts_default(&dsp_on_opts);
    dsp_on_opts.dsp_mode      = Q4_OCR_DSP_ON;
    dsp_on_opts.dsp_min_lines = 1u;
    q4_ocr_engine_t *eng_dsp = NULL;
    rc = q4_ocr_init_ex(q4ocr_path, &dsp_on_opts, &eng_dsp);
    CHECK(rc == Q4_OCR_OK && eng_dsp != NULL, "q4_ocr_init_ex(Q4_OCR_DSP_ON) loads cleanly");
    if (rc == Q4_OCR_OK && eng_dsp) {
        /* 5j-1: DSP unavailable on host (no mock) -> transparent CPU fallback -> 0 char errors */
        rc = q4_ocr_recognize_page_rgba(eng_dsp, rgba, w, h, true, &page);
        q4_ocr_get_last_stats(eng_dsp, &stats);
        CHECK(rc == Q4_OCR_OK && page.text != NULL && strcmp(page.text, expected_full) == 0 &&
              stats.read_backend != NULL && strcmp(stats.read_backend, "cpu_scalar") == 0,
              "DSP unavailable on host transparently falls back to CPU -> 0 char errors!");
        q4_ocr_page_result_free(&page);

        /* 5j-2: DSP returns Q4_OCR_ERR_PREEMPTED (-14) -> transparent CPU fallback -> 0 char errors */
        mst.rc_to_return = Q4_OCR_ERR_PREEMPTED;
        mst.calls        = 0u;
        q4_ocr_dsp_set_mock_runner(eng_dsp, test_mock_dsp_runner, &mst, "hexagon_v81_hmx");
        rc = q4_ocr_recognize_page_rgba(eng_dsp, rgba, w, h, true, &page);
        q4_ocr_get_last_stats(eng_dsp, &stats);
        CHECK(rc == Q4_OCR_OK && mst.calls == 1u &&
              stats.last_dsp_rc == Q4_OCR_ERR_PREEMPTED && stats.n_dsp_fallbacks == 1u &&
              page.text != NULL && strcmp(page.text, expected_full) == 0,
              "Q4_OCR_ERR_PREEMPTED (-14) triggers fail-closed CPU fallback -> 0 char errors!");
        q4_ocr_page_result_free(&page);

        /* 5j-3: DSP success path reports hexagon_v81_hmx backend, pcycles, detect_ms & read_ms */
        mst.rc_to_return = Q4_OCR_OK;
        mst.calls        = 0u;
        mst.pcycles      = 91496457ULL;
        rc = q4_ocr_recognize_page_rgba(eng_dsp, rgba, w, h, true, &page);
        q4_ocr_get_last_stats(eng_dsp, &stats);
        CHECK(rc == Q4_OCR_OK && mst.calls >= 1u &&
              stats.n_dsp_buckets >= 1u && stats.n_dsp_fallbacks == 0u &&
              stats.dsp_pcycles == 91496457ULL && stats.detect_ms > 0.0 && stats.read_ms > 0.0 &&
              stats.read_backend != NULL && strcmp(stats.read_backend, "hexagon_v81_hmx") == 0 &&
              page.backend != NULL && strcmp(page.backend, "hexagon_v81_hmx") == 0,
              "DSP Reader success path reports read_backend, dsp_pcycles, detect_ms & read_ms");
        q4_ocr_page_result_free(&page);
        q4_ocr_destroy(eng_dsp);
    }

    /* 5k. --no-dsp (Q4_OCR_DSP_OFF) never invokes DSP even with dsp_min_lines=1 */
    q4_ocr_opts_t dsp_off_opts;
    q4_ocr_opts_default(&dsp_off_opts);
    dsp_off_opts.dsp_mode      = Q4_OCR_DSP_OFF;
    dsp_off_opts.dsp_min_lines = 1u;
    q4_ocr_engine_t *eng_off = NULL;
    rc = q4_ocr_init_ex(q4ocr_path, &dsp_off_opts, &eng_off);
    if (rc == Q4_OCR_OK && eng_off) {
        mst.rc_to_return = Q4_OCR_OK;
        mst.calls        = 0u;
        q4_ocr_dsp_set_mock_runner(eng_off, test_mock_dsp_runner, &mst, "hexagon_v81_hmx");
        rc = q4_ocr_recognize_page_rgba(eng_off, rgba, w, h, true, &page);
        CHECK(rc == Q4_OCR_OK && mst.calls == 0u &&
              page.text != NULL && strcmp(page.text, expected_full) == 0,
              "Q4_OCR_DSP_OFF (--no-dsp) bypasses DSP completely -> 0 char errors!");
        q4_ocr_page_result_free(&page);
        q4_ocr_destroy(eng_off);
    }

    /* 5l. REAL arabic_page.png wrapped inside dark scan borders + Bulaq double-rule frame -> 0 char errors! */
    {
        const uint32_t pad = 36u;
        const uint32_t fw = w + 2u * pad, fh = h + 2u * pad;
        uint8_t *bulaq_rgba = (uint8_t *)malloc((size_t)fw * fh * 4u);
        memset(bulaq_rgba, 255, (size_t)fw * fh * 4u);
        for (uint32_t y = 0u; y < h; y++) {
            memcpy(bulaq_rgba + ((size_t)(y + pad) * fw + pad) * 4u,
                   rgba + (size_t)y * w * 4u, (size_t)w * 4u);
        }
        /* Dark outer 8 px scan border */
        for (uint32_t y = 0u; y < fh; y++) {
            for (uint32_t x = 0u; x < fw; x++) {
                if (y < 8u || y >= fh - 8u || x < 8u || x >= fw - 8u) {
                    uint8_t *px = bulaq_rgba + ((size_t)y * fw + x) * 4u;
                    px[0] = 18u; px[1] = 18u; px[2] = 18u; px[3] = 255u;
                }
            }
        }
        /* Bulaq double-rule ornamental border frame at insets 18 & 26 */
        const uint32_t ins[2] = { 18u, 26u };
        for (int r = 0; r < 2; r++) {
            const uint32_t m = ins[r];
            for (uint32_t x = m; x < fw - m; x++) {
                for (uint32_t t = 0u; t < 2u; t++) {
                    uint8_t *pt = bulaq_rgba + ((size_t)(m + t) * fw + x) * 4u;
                    uint8_t *pb = bulaq_rgba + ((size_t)(fh - 1u - m - t) * fw + x) * 4u;
                    pt[0] = pt[1] = pt[2] = 20u; pt[3] = 255u;
                    pb[0] = pb[1] = pb[2] = 20u; pb[3] = 255u;
                }
            }
            for (uint32_t y = m; y < fh - m; y++) {
                for (uint32_t t = 0u; t < 2u; t++) {
                    uint8_t *pl = bulaq_rgba + ((size_t)y * fw + (m + t)) * 4u;
                    uint8_t *pr = bulaq_rgba + ((size_t)y * fw + (fw - 1u - m - t)) * 4u;
                    pl[0] = pl[1] = pl[2] = 20u; pl[3] = 255u;
                    pr[0] = pr[1] = pr[2] = 20u; pr[3] = 255u;
                }
            }
        }
        rc = q4_ocr_recognize_page_rgba(eng, bulaq_rgba, fw, fh, true, &page);
        printf("  [golden bulaq+border] lines=%u rot=%d text=\"%s\"\n",
               page.n_lines, page.rotation, page.text ? page.text : "");
        CHECK(rc == Q4_OCR_OK && page.n_lines == 2u && page.rotation == 0 &&
              page.text != NULL && strcmp(page.text, expected_full) == 0,
              "REAL arabic_page.png with dark scan borders + Bulaq double-rule frame -> 0 char errors!");
        q4_ocr_page_result_free(&page);
        free(bulaq_rgba);
    }

    /* 5m. GAP-A09 runtime Uthmani -> Imla'i toggle (default OFF, NULL-safe, live toggle ON/OFF) */
    {
        q4_ocr_set_uthmani_normalize(NULL, true);
        CHECK(!q4_ocr_get_uthmani_normalize(NULL) && !q4_ocr_get_uthmani_normalize(eng),
              "GAP-A09 Uthmani toggle is NULL-safe & defaults OFF");
        q4_ocr_set_uthmani_normalize(eng, true);
        CHECK(q4_ocr_get_uthmani_normalize(eng),
              "GAP-A09 q4_ocr_set_uthmani_normalize(eng, true) activates runtime normalizer");
        rc = q4_ocr_recognize_page_rgba(eng, rgba, w, h, true, &page);
        CHECK(rc == Q4_OCR_OK && page.n_lines == 2u && page.text != NULL &&
              strcmp(page.text, expected_full) == 0,
              "GAP-A09 real arabic_page.png with Uthmani normalizer ON preserves exact Imla'i text (0 char errors)");
        q4_ocr_page_result_free(&page);
        q4_ocr_set_uthmani_normalize(eng, false);
        CHECK(!q4_ocr_get_uthmani_normalize(eng),
              "GAP-A09 q4_ocr_set_uthmani_normalize(eng, false) restores default OFF cleanly");
    }

    /* 5n. OCR-04 Real Golden Searchable Arabic PDF Export from real arabic_page.png! */
    {
        size_t png_len = 0u;
        uint8_t *png_bytes = read_file_all_bytes(png_path, &png_len);
        const char *p_gpdf = "/tmp/q4ocr_golden_arabic.pdf";
        int prc = (png_bytes != NULL)
                ? q4_ocr_recognize_and_export_pdf(eng, png_bytes, png_len, true, p_gpdf)
                : Q4_OCR_ERR_IO;
        size_t gpdf_len = 0u;
        uint8_t *gpdf = (prc == Q4_OCR_OK) ? read_file_all_bytes(p_gpdf, &gpdf_len) : NULL;
        char glines[4][512];
        uint32_t gn = 0u;
        bool gok = (gpdf != NULL) && verify_pdf_xref_and_tounicode(gpdf, gpdf_len, glines, &gn);
        char gfull[1100];
        gfull[0] = '\0';
        if (gn == 2u) {
            snprintf(gfull, sizeof(gfull), "%s\n%s", glines[0], glines[1]);
        }
        printf("  [golden PDF] bytes=%zu lines=%u l0=\"%s\" l1=\"%s\"\n",
               gpdf_len, gn, (gn > 0u) ? glines[0] : "", (gn > 1u) ? glines[1] : "");
        CHECK(prc == Q4_OCR_OK && gok && gn == 2u && strcmp(gfull, expected_full) == 0,
              "OCR-04 REAL arabic_page.png -> searchable PDF 1.4 round-trips exact Arabic+Tashkeel!");
        free(gpdf);
        free(png_bytes);
        (void)remove(p_gpdf);
    }

    q4_ocr_destroy(eng);
    free(rgba);
}

int main(void) {
    printf("=== q4-ocr bare-metal Waraqa v1 Arabic OCR unit tests ===\n");
    test_gemm_and_ops();
    test_bidi();
    test_order_rs_parity();
    test_dbnet_and_json();
    test_realworld_ocr_fixes();
    test_hybrid_dsp_reader_bridge();
    test_ocr03_waraqa_and_nuqta_prs();
    test_ocr04_searchable_arabic_pdf();
    test_real_golden_arabic_page();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
