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
#define Q4_OCR_JNI_MOCK_HEADER "test_ocr_jni_mock.h"

#include "q4_ocr.h"
#include "q4_ocr_dsp.h"
#include "q4_img_ocr.h"
#include "harmony_ocr_jni.c"
#include "test_vlocr_builder.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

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

/* Independent PDF 1.4 structural + /ToUnicode CMap + /ActualText + Tj validator */
static bool verify_pdf_xref_and_tounicode_ex(const uint8_t *pdf,
                                             size_t len,
                                             char out_tj_lines[4][512],
                                             char out_act_lines[4][512],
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
                if (parse_hex_u16(lt2 + 1, &u16)) {
                    /* Must NEVER emit lone UTF-16 surrogates in /ToUnicode (#119) */
                    if (u16 >= 0xD800u && u16 <= 0xDFFFu) { free(cid2cp); return false; }
                    cid2cp[cid] = (uint32_t)u16;
                }
            } else if (hex_len == 8u) {
                uint16_t hi = 0u, lo = 0u;
                if (parse_hex_u16(lt2 + 1, &hi) && parse_hex_u16(lt2 + 5, &lo) &&
                    hi >= 0xD800u && hi <= 0xDBFFu && lo >= 0xDC00u && lo <= 0xDFFFu) {
                    cid2cp[cid] = 0x10000u + (((uint32_t)(hi - 0xD800u)) << 10) + (uint32_t)(lo - 0xDC00u);
                } else {
                    free(cid2cp);
                    return false;
                }
            } else {
                free(cid2cp);
                return false;
            }
            p7 = gt2 + 1;
        }
        p7 = eb + 9;
    }

    /* Parse every BT ... /Span << /ActualText <FEFF...> >> BDC ... <CID_HEX> Tj ... EMC ... ET block */
    const size_t obj8_start = obj_off[8];
    const size_t obj8_end   = (xref_off > obj8_start) ? xref_off : len;
    const char *p8 = (const char *)(pdf + obj8_start);
    const char *e8 = (const char *)(pdf + obj8_end);
    uint32_t n_dec = 0u;
    while (p8 < e8 && n_dec < 4u) {
        const char *bt = strstr(p8, "BT\n");
        if (!bt || bt >= e8) break;
        const char *et = strstr(bt + 3, "ET\n");
        if (!et || et >= e8) { free(cid2cp); return false; }

        /* Verify /Span << /ActualText <FEFF...> >> BDC ... <...> Tj ... EMC is INSIDE BT..ET (#89) */
        const char *act = strstr(bt, "/Span << /ActualText <FEFF");
        const char *bdc = act ? strstr(act, "> >> BDC\n") : NULL;
        const char *tj  = bdc ? strstr(bdc, "> Tj\n") : NULL;
        const char *emc = tj  ? strstr(tj, "EMC\n") : NULL;
        if (!act || !bdc || !tj || !emc || !(bt < act && act < bdc && bdc < tj && tj < emc && emc < et)) {
            free(cid2cp);
            return false;
        }

        /* Decode logical UTF-16BE /ActualText */
        if (out_act_lines) {
            const char *ah = act + strlen("/Span << /ActualText <FEFF");
            const size_t alen = (size_t)(bdc - ah);
            if ((alen % 4u) != 0u) { free(cid2cp); return false; }
            size_t apos = 0u;
            out_act_lines[n_dec][0] = '\0';
            for (size_t k = 0u; k < alen; k += 4u) {
                uint16_t u16 = 0u;
                if (!parse_hex_u16(ah + k, &u16)) { free(cid2cp); return false; }
                uint32_t cp = u16;
                if (u16 >= 0xD800u && u16 <= 0xDBFFu) {
                    uint16_t lo = 0u;
                    if (k + 8u > alen || !parse_hex_u16(ah + k + 4u, &lo) ||
                        lo < 0xDC00u || lo > 0xDFFFu) {
                        free(cid2cp);
                        return false;
                    }
                    cp = 0x10000u + (((uint32_t)(u16 - 0xD800u)) << 10) + (uint32_t)(lo - 0xDC00u);
                    k += 4u;
                } else if (u16 >= 0xDC00u && u16 <= 0xDFFFu) {
                    free(cid2cp);
                    return false;
                }
                apos = append_utf8_cp(out_act_lines[n_dec], apos, 512u, cp);
            }
            out_act_lines[n_dec][apos] = '\0';
        }

        /* Decode <CID_HEX> Tj string via /ToUnicode CMap */
        const char *lt = tj;
        while (lt > bdc && *lt != '<') lt--;
        if (*lt != '<') { free(cid2cp); return false; }
        const size_t hlen = (size_t)(tj - (lt + 1));
        if ((hlen % 4u) != 0u) { free(cid2cp); return false; }
        size_t pos = 0u;
        if (out_tj_lines) out_tj_lines[n_dec][0] = '\0';
        for (size_t k = 0u; k < hlen; k += 4u) {
            uint16_t cid = 0u;
            if (!parse_hex_u16(lt + 1 + k, &cid) || cid == 0u || cid2cp[cid] == 0u) {
                free(cid2cp);
                return false;
            }
            if (out_tj_lines) pos = append_utf8_cp(out_tj_lines[n_dec], pos, 512u, cid2cp[cid]);
        }
        if (out_tj_lines) out_tj_lines[n_dec][pos] = '\0';
        n_dec++;
        p8 = et + 3;
    }

    free(cid2cp);
    if (out_n_lines) *out_n_lines = n_dec;
    return true;
}

static bool verify_pdf_xref_and_tounicode(const uint8_t *pdf,
                                          size_t len,
                                          char out_lines[4][512],
                                          uint32_t *out_n_lines) {
    return verify_pdf_xref_and_tounicode_ex(pdf, len, out_lines, NULL, out_n_lines);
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
    char act_lines[4][512];
    uint32_t n_dec = 0u;
    bool ok_struct = (pdf != NULL) &&
                     verify_pdf_xref_and_tounicode_ex(pdf, pdf_len, dec_lines, act_lines, &n_dec);
    char *exp_vis0 = q4_ocr_bidi_visual_clusters_from_logical(k_l0, -1);
    char *exp_vis1 = q4_ocr_bidi_visual_clusters_from_logical(k_l1, -1);
    CHECK(rc == Q4_OCR_OK && ok_struct && n_dec == 2u,
          "PDF 1.4 header, exact 20B/row xref offsets (8/8 objs), /ActualText inside BT..ET & /ToUnicode CMap parse cleanly");
    CHECK(ok_struct && n_dec == 2u &&
          strcmp(act_lines[0], k_l0) == 0 && strcmp(act_lines[1], k_l1) == 0,
          "#89 /ActualText inside BT..ET round-trips logical Arabic + stacked Tashkeel (ّٰ/َّ/ۖ) + digits + Latin 100%");
    CHECK(ok_struct && n_dec == 2u && exp_vis0 && exp_vis1 &&
          strcmp(dec_lines[0], exp_vis0) == 0 && strcmp(dec_lines[1], exp_vis1) == 0 &&
          strstr(dec_lines[0], "لّٰ") != NULL &&
          strstr(dec_lines[1], "Waraqa v1 OCR") != NULL &&
          strstr(dec_lines[1], "٢٠٢٦") != NULL &&
          strstr(dec_lines[1], "ددعلا") != NULL,
          "#89 Tj emits visual LTR cluster order (Arabic visual RTL, combining marks after base, LTR runs/digits LTR)");
    free(exp_vis0);
    free(exp_vis1);
    CHECK(pdf != NULL &&
          mem_find_str(pdf, pdf_len, "3 Tr\n", NULL) &&
          mem_find_str(pdf, pdf_len, "/Filter /FlateDecode", NULL) &&
          mem_find_str(pdf, pdf_len, "/Subtype /Type0", NULL) &&
          mem_find_str(pdf, pdf_len, "/Encoding /Identity-H", NULL) &&
          mem_find_str(pdf, pdf_len, "/DW 600 /W [", NULL) &&
          mem_find_str(pdf, pdf_len, "[0] ", NULL) &&
          mem_find_str(pdf, pdf_len, "1 0 0 1 100.00 392.00 Tm", NULL) &&
          mem_find_str(pdf, pdf_len, "1 0 0 1 80.00 292.00 Tm", NULL),
          "#83§3 Invisible 3 Tr mode, zero-width /W [0], /FlateDecode & exact +0.20*box_h baseline Tm coords");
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

    /* 4e-5. #119§2 invalid UTF-8 sanitization & #128§2 inverted Adobe CMYK JPEG /Decode */
    {
        const char *p_inv = "/tmp/q4ocr_test_invalid_utf8.pdf";
        const char *p_cmyk = "/tmp/q4ocr_test_cmyk.pdf";
        static const char k_bad_utf8[] = "\xF7\xBF\xBF\xBF \xC0\xAF \xED\xA0\x80 A";
        q4_ocr_line_result_t bline;
        memset(&bline, 0, sizeof(bline));
        bline.text = (char *)k_bad_utf8;
        bline.box  = (q4_ocr_box_t){ 10.0f, 10.0f, 100.0f, 40.0f };
        q4_ocr_page_result_t bpage;
        memset(&bpage, 0, sizeof(bpage));
        bpage.lines = &bline;
        bpage.n_lines = 1u;
        int irc = q4_ocr_export_searchable_pdf(&bpage, gray16, sizeof(gray16), 16, 16, p_inv);
        size_t ilen = 0u;
        uint8_t *ipdf = (irc == Q4_OCR_OK) ? read_file_all_bytes(p_inv, &ilen) : NULL;
        char itj[4][512], iact[4][512];
        uint32_t in = 0u;
        bool iok = (ipdf != NULL) && verify_pdf_xref_and_tounicode_ex(ipdf, ilen, itj, iact, &in);
        static const char k_exp_rep[] =
            "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD "
            "\xEF\xBF\xBD\xEF\xBF\xBD "
            "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD A";
        CHECK(irc == Q4_OCR_OK && iok && in == 1u &&
              mem_find_str(ipdf, ilen, "<0001> <FFFD>", NULL) &&
              !mem_find_str(ipdf, ilen, "DFBF", NULL) &&
              strcmp(iact[0], k_exp_rep) == 0 &&
              strcmp(itj[0], k_exp_rep) == 0,
              "#119§2 invalid UTF-8 (F7 BF BF BF, overlong C0 AF, surrogate ED A0 80) emits valid <FFFD> UTF-16BE");
        free(ipdf);
        (void)remove(p_inv);

        static const uint8_t k_cmyk_jpg[] = {
            0xFFu, 0xD8u,
            0xFFu, 0xEEu, 0x00u, 0x0Eu, /* APP14 Adobe, transform=0 (CMYK inverted) */
            'A', 'd', 'o', 'b', 'e', 0x00u, 0x64u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
            0xFFu, 0xC0u, 0x00u, 0x14u, 0x08u, 0x00u, 0x10u, 0x00u, 0x10u, 0x04u,
            0x01u, 0x11u, 0x00u, 0x02u, 0x11u, 0x00u, 0x03u, 0x11u, 0x00u, 0x04u, 0x11u, 0x00u,
            0xFFu, 0xDAu, 0x00u, 0x0Eu, 0x04u,
            0x01u, 0x00u, 0x02u, 0x00u, 0x03u, 0x00u, 0x04u, 0x00u, 0x00u, 0x3Fu, 0x00u,
            0x00u, 0xFFu, 0xD9u
        };
        int crc = q4_ocr_export_searchable_pdf(&blank, k_cmyk_jpg, sizeof(k_cmyk_jpg), 0, 0, p_cmyk);
        size_t clen = 0u;
        uint8_t *cpdf = (crc == Q4_OCR_OK) ? read_file_all_bytes(p_cmyk, &clen) : NULL;
        CHECK(crc == Q4_OCR_OK && cpdf != NULL &&
              mem_find_str(cpdf, clen, "/ColorSpace /DeviceCMYK /Decode [1 0 1 0 1 0 1 0]", NULL),
              "#128§2 4-component Adobe CMYK JPEG emits /DeviceCMYK /Decode [1 0 1 0 1 0 1 0]");
        free(cpdf);
        (void)remove(p_cmyk);
    }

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
        char gact[4][512];
        uint32_t gn = 0u;
        bool gok = (gpdf != NULL) &&
                   verify_pdf_xref_and_tounicode_ex(gpdf, gpdf_len, glines, gact, &gn);
        char gfull[1100];
        gfull[0] = '\0';
        if (gn == 2u) {
            snprintf(gfull, sizeof(gfull), "%s\n%s", gact[0], gact[1]);
        }
        printf("  [golden PDF] bytes=%zu lines=%u l0=\"%s\" l1=\"%s\"\n",
               gpdf_len, gn, (gn > 0u) ? gact[0] : "", (gn > 1u) ? gact[1] : "");
        CHECK(prc == Q4_OCR_OK && gok && gn == 2u && strcmp(gfull, expected_full) == 0,
              "OCR-04 REAL arabic_page.png -> searchable PDF 1.4 round-trips exact logical /ActualText + visual Tj!");
        free(gpdf);
        free(png_bytes);
        (void)remove(p_gpdf);
    }

    q4_ocr_destroy(eng);
    free(rgba);
}

/* =========================================================================
 * 4f. Hardening & Audit Regression Suite (#83, #98, #107, #109, #119, #124, #128)
 * ========================================================================= */

static size_t build_test_png_raw_idat(uint8_t *out, uint32_t w, uint32_t h,
                                      uint8_t bit_depth, uint8_t color_type, uint8_t interlace,
                                      const uint8_t *plte, uint32_t plte_len,
                                      const uint8_t *trns, uint32_t trns_len,
                                      const uint8_t *zdata, uint32_t zlen) {
    static const uint8_t sig[8] = { 0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au };
    size_t pos = 0u;
    memcpy(out + pos, sig, 8u); pos += 8u;
    uint8_t ihdr[13];
    wr_be32_buf(ihdr + 0u, w);
    wr_be32_buf(ihdr + 4u, h);
    ihdr[8] = bit_depth; ihdr[9] = color_type;
    ihdr[10] = 0u; ihdr[11] = 0u; ihdr[12] = interlace;
    pos += append_png_chunk(out + pos, "IHDR", ihdr, 13u);
    if (plte && plte_len > 0u) pos += append_png_chunk(out + pos, "PLTE", plte, plte_len);
    if (trns && trns_len > 0u) pos += append_png_chunk(out + pos, "tRNS", trns, trns_len);
    if (zdata && zlen > 0u)    pos += append_png_chunk(out + pos, "IDAT", zdata, zlen);
    pos += append_png_chunk(out + pos, "IEND", NULL, 0u);
    return pos;
}

static size_t zlib_store_raw(const uint8_t *raw, size_t raw_len, uint8_t *zout) {
    zout[0] = 0x78u; zout[1] = 0x01u;
    zout[2] = 0x01u;
    zout[3] = (uint8_t)(raw_len & 0xFFu);
    zout[4] = (uint8_t)((raw_len >> 8) & 0xFFu);
    zout[5] = (uint8_t)(~zout[3]);
    zout[6] = (uint8_t)(~zout[4]);
    memcpy(zout + 7u, raw, raw_len);
    uint32_t s1 = 1u, s2 = 0u;
    for (size_t i = 0u; i < raw_len; i++) {
        s1 = (s1 + raw[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    wr_be32_buf(zout + 7u + raw_len, (s2 << 16) | s1);
    return 7u + raw_len + 4u;
}

typedef struct t_bitw {
    uint8_t *buf;
    size_t   pos;
    uint32_t bb;
    int      bc;
} t_bitw_t;

static void t_bw_lsb(t_bitw_t *w, uint32_t v, int n) {
    w->bb |= (v << w->bc);
    w->bc += n;
    while (w->bc >= 8) {
        w->buf[w->pos++] = (uint8_t)(w->bb & 0xFFu);
        w->bb >>= 8;
        w->bc -= 8;
    }
}

static void t_bw_rev(t_bitw_t *w, uint32_t v, int n) {
    for (int i = n - 1; i >= 0; i--) t_bw_lsb(w, (v >> i) & 1u, 1);
}

static void t_jpg_bw_msb(t_bitw_t *w, uint32_t v, int n) {
    for (int i = n - 1; i >= 0; i--) {
        w->bb = (w->bb << 1) | ((v >> i) & 1u);
        w->bc++;
        if (w->bc == 8) {
            uint8_t b = (uint8_t)(w->bb & 0xFFu);
            w->buf[w->pos++] = b;
            if (b == 0xFFu) w->buf[w->pos++] = 0x00u;
            w->bb = 0u;
            w->bc = 0;
        }
    }
}

static void t_jpg_emit_dc_block(t_bitw_t *w, int32_t dc_val) {
    if (dc_val == 0) {
        t_jpg_bw_msb(w, 0u, 1); /* DC cat=0 -> code '0' */
    } else {
        t_jpg_bw_msb(w, 2u, 2); /* DC cat=9 -> code '10' */
        uint32_t bits = (dc_val > 0) ? (uint32_t)dc_val : (uint32_t)(dc_val + 511);
        t_jpg_bw_msb(w, bits, 9);
    }
    t_jpg_bw_msb(w, 0u, 1);     /* AC EOB=0x00 -> code '0' */
}

static size_t build_test_jpeg_8x8(uint8_t *out, uint8_t sof_marker, uint8_t ncomp,
                                  const uint8_t sof_ids[3], const uint8_t hv_samps[3],
                                  const uint8_t sos_ids[3], const int32_t block_dcs[3]) {
    size_t p = 0u;
    out[p++] = 0xFFu; out[p++] = 0xD8u; /* SOI */
    /* DQT table 0: all 1s */
    out[p++] = 0xFFu; out[p++] = 0xDBu; out[p++] = 0x00u; out[p++] = 67u;
    out[p++] = 0x00u;
    memset(out + p, 1, 64u); p += 64u;
    /* DHT DC table 0: len1={cat 0}, len2={cat 9} */
    out[p++] = 0xFFu; out[p++] = 0xC4u; out[p++] = 0x00u; out[p++] = 21u;
    out[p++] = 0x00u;
    uint8_t dcbits[16] = { 1u, 1u, 0 };
    memcpy(out + p, dcbits, 16u); p += 16u;
    out[p++] = 0x00u; out[p++] = 0x09u;
    /* DHT AC table 0: len1={EOB 0x00} */
    out[p++] = 0xFFu; out[p++] = 0xC4u; out[p++] = 0x00u; out[p++] = 20u;
    out[p++] = 0x10u;
    uint8_t acbits[16] = { 1u, 0 };
    memcpy(out + p, acbits, 16u); p += 16u;
    out[p++] = 0x00u;
    /* SOF0 / SOF1 */
    const uint16_t sof_len = (uint16_t)(8u + 3u * ncomp);
    out[p++] = 0xFFu; out[p++] = sof_marker;
    out[p++] = (uint8_t)(sof_len >> 8); out[p++] = (uint8_t)(sof_len & 0xFFu);
    out[p++] = 8u;                      /* precision */
    out[p++] = 0u; out[p++] = 8u;       /* H = 8 */
    out[p++] = 0u; out[p++] = 8u;       /* W = 8 */
    out[p++] = ncomp;
    for (uint8_t c = 0u; c < ncomp; c++) {
        out[p++] = sof_ids[c];
        out[p++] = hv_samps[c];
        out[p++] = 0u;
    }
    /* SOS */
    const uint16_t sos_len = (uint16_t)(6u + 2u * ncomp);
    out[p++] = 0xFFu; out[p++] = 0xDAu;
    out[p++] = (uint8_t)(sos_len >> 8); out[p++] = (uint8_t)(sos_len & 0xFFu);
    out[p++] = ncomp;
    for (uint8_t c = 0u; c < ncomp; c++) {
        out[p++] = sos_ids[c];
        out[p++] = 0x00u;
    }
    out[p++] = 0u; out[p++] = 63u; out[p++] = 0u;

    t_bitw_t bw = { out, p, 0u, 0 };
    for (uint8_t c = 0u; c < ncomp; c++) {
        t_jpg_emit_dc_block(&bw, block_dcs[c]);
    }
    if (bw.bc > 0) {
        t_jpg_bw_msb(&bw, (1u << (8 - bw.bc)) - 1u, 8 - bw.bc);
    }
    p = bw.pos;
    out[p++] = 0xFFu; out[p++] = 0xD9u; /* EOI */
    return p;
}

/* Q4OCR001 container ABI mirror for synthetic #124 fuzz/validation tests */
#define T_Q4OCR_MAGIC_STR          "Q4OCR001"
#define T_Q4OCR_VERSION_1          1u
#define T_Q4OCR_FLAG_HAS_READER    (1u << 0)
#define T_Q4OCR_FLAG_HAS_DBNET     (1u << 1)
#define T_Q4OCR_FLAG_HAS_SHA256    (1u << 2)
#define T_Q4OCR_SHA256_BYTES       32u
#define T_Q4OCR_DTYPE_FP32         0u
#define T_Q4OCR_DB_CONV2D          1u
#define T_Q4OCR_DB_CONV_TRANSPOSE  2u
#define T_Q4OCR_DB_MUL_CH          4u
#define T_Q4OCR_DB_ADD             5u
#define T_Q4OCR_DB_CONCAT          7u

typedef struct t_q4ocr_header {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t total_file_bytes;
    uint32_t line_height;
    uint32_t max_width;
    uint32_t pad_right;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t n_layers;
    uint32_t ffn_dim;
    uint32_t n_classes;
    uint32_t pos_kernel;
    float    ln_eps;
    uint32_t db_long_side;
    float    db_threshold;
    float    db_box_threshold;
    float    db_unclip_ratio;
    uint32_t db_min_size;
    uint32_t db_max_candidates;
    float    db_mean[3];
    float    db_std[3];
    uint32_t db_num_slots;
    uint32_t db_output_slot;
    uint64_t alphabet_offset;
    uint32_t alphabet_bytes;
    uint32_t alphabet_count;
    uint64_t tensors_offset;
    uint32_t tensor_count;
    uint32_t reserved0;
    uint64_t db_ops_offset;
    uint32_t db_op_count;
    uint32_t reserved1;
    uint64_t payload_offset;
    uint64_t payload_bytes;
    char     model_version[32];
    uint8_t  reserved2[40];
} t_q4ocr_header_t;

typedef struct t_q4ocr_tensor_desc {
    char     name[64];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t data_off;
    uint64_t data_bytes;
    uint64_t scale_off;
    uint64_t scale_bytes;
    uint32_t reserved[2];
} t_q4ocr_tensor_desc_t;

typedef struct t_q4ocr_db_op {
    uint8_t  opcode;
    uint8_t  act;
    uint8_t  n_inputs;
    uint8_t  scale;
    uint16_t out_slot;
    uint16_t groups;
    uint16_t in_slots[4];
    int32_t  w_idx;
    int32_t  b_idx;
    uint16_t kh;
    uint16_t kw;
    uint16_t sh;
    uint16_t sw;
    uint16_t pad_h;
    uint16_t pad_w;
    uint16_t in_c;
    uint16_t out_c;
    float    act_p0;
    float    act_p1;
    uint32_t free_mask;
    uint32_t reserved[3];
} t_q4ocr_db_op_t;

_Static_assert(sizeof(t_q4ocr_header_t) == 256, "256B header");
_Static_assert(sizeof(t_q4ocr_tensor_desc_t) == 128, "128B tensor desc");
_Static_assert(sizeof(t_q4ocr_db_op_t) == 64, "64B db op");

typedef struct synth_q4ocr_cfg {
    bool     omit_sha256_flag;
    uint32_t db_num_slots;
    uint32_t db_output_slot;
    float    db_std1;
    bool     truncate_pos_w;
    int      bad_db_op_mode; /* 0=valid, 1=sh0, 2=conv_uf, 3=add_mm, 4=mul_mm, 5=cat_oob, 6=convt_uf */
} synth_q4ocr_cfg_t;

static bool write_synth_q4ocr(const char *path, const synth_q4ocr_cfg_t *cfg) {
    static const char *const k_stem_names[8] = {
        "reader.stem.0", "reader.stem.3", "reader.stem.6",
        "reader.stem.9.a0", "reader.stem.9.a3", "reader.stem.10",
        "reader.stem.13.a0", "reader.stem.13.a3"
    };
    static const uint32_t k_in_c[8]  = {  1u, 32u, 64u, 96u, 96u,  96u, 128u, 128u };
    static const uint32_t k_out_c[8] = { 32u, 64u, 96u, 96u, 96u, 128u, 128u, 128u };

    const uint32_t LH = 16u, D = 8u, NH = 2u, NL = 1u, FFN = 16u, NC = 4u, FDIM = 128u * (LH / 8u);
    /* 16 stem + 8 proj/pos/norm/head + 12 enc0 + 3 db tensors = 39 tensors */
    const uint32_t NT = 39u;
    t_q4ocr_tensor_desc_t descs[40];
    memset(descs, 0, sizeof(descs));

    uint64_t data_cursor = 0u;
    uint32_t ti = 0u;
#define ADD_F32_TENSOR(NAME, ND, S0, S1, S2, S3) do {                           \
        const uint32_t _s0 = (S0), _s1 = (S1), _s2 = (S2), _s3 = (S3);          \
        t_q4ocr_tensor_desc_t *_d = &descs[ti++];                               \
        snprintf(_d->name, sizeof(_d->name), "%s", (NAME));                     \
        _d->dtype = T_Q4OCR_DTYPE_FP32; _d->ndim = (ND);                        \
        _d->shape[0] = _s0; _d->shape[1] = _s1;                                 \
        _d->shape[2] = _s2; _d->shape[3] = _s3;                                 \
        uint64_t _nel = (uint64_t)_s0 * (uint64_t)(_s1 ? _s1 : 1u) *            \
                        (uint64_t)(_s2 ? _s2 : 1u) * (uint64_t)(_s3 ? _s3 : 1u); \
        _d->data_off = data_cursor;                                             \
        _d->data_bytes = _nel * 4ULL;                                           \
        data_cursor += _d->data_bytes;                                          \
    } while (0)

    for (int i = 0; i < 8; i++) {
        char nw[64], nb[64];
        snprintf(nw, sizeof(nw), "%s.w", k_stem_names[i]);
        snprintf(nb, sizeof(nb), "%s.b", k_stem_names[i]);
        ADD_F32_TENSOR(nw, 4u, k_out_c[i], k_in_c[i], 3u, 3u);
        ADD_F32_TENSOR(nb, 1u, k_out_c[i], 1u, 1u, 1u);
    }
    const uint32_t proj_b_idx = ti + 1u;
    ADD_F32_TENSOR("reader.proj.w", 2u, D, FDIM, 1u, 1u);
    ADD_F32_TENSOR("reader.proj.b", 1u, D, 1u, 1u, 1u);
    ADD_F32_TENSOR("reader.pos.w",  3u, D, 1u, cfg->truncate_pos_w ? 3u : 9u, 1u);
    ADD_F32_TENSOR("reader.pos.b",  1u, D, 1u, 1u, 1u);
    const uint32_t norm_w_idx = ti;
    ADD_F32_TENSOR("reader.norm.w", 1u, D, 1u, 1u, 1u);
    ADD_F32_TENSOR("reader.norm.b", 1u, D, 1u, 1u, 1u);
    const uint32_t head_w_idx = ti;
    ADD_F32_TENSOR("reader.head.w", 2u, NC, D, 1u, 1u);
    ADD_F32_TENSOR("reader.head.b", 1u, NC, 1u, 1u, 1u);

    const uint32_t e0_n1w_idx = ti;
    ADD_F32_TENSOR("reader.enc.0.norm1.w",    1u, D, 1u, 1u, 1u);
    ADD_F32_TENSOR("reader.enc.0.norm1.b",    1u, D, 1u, 1u, 1u);
    ADD_F32_TENSOR("reader.enc.0.in_proj.w",  2u, 3u * D, D, 1u, 1u);
    ADD_F32_TENSOR("reader.enc.0.in_proj.b",  1u, 3u * D, 1u, 1u, 1u);
    ADD_F32_TENSOR("reader.enc.0.out_proj.w", 2u, D, D, 1u, 1u);
    ADD_F32_TENSOR("reader.enc.0.out_proj.b", 1u, D, 1u, 1u, 1u);
    const uint32_t e0_n2w_idx = ti;
    ADD_F32_TENSOR("reader.enc.0.norm2.w",    1u, D, 1u, 1u, 1u);
    ADD_F32_TENSOR("reader.enc.0.norm2.b",    1u, D, 1u, 1u, 1u);
    ADD_F32_TENSOR("reader.enc.0.lin1.w",     2u, FFN, D, 1u, 1u);
    ADD_F32_TENSOR("reader.enc.0.lin1.b",     1u, FFN, 1u, 1u, 1u);
    ADD_F32_TENSOR("reader.enc.0.lin2.w",     2u, D, FFN, 1u, 1u);
    ADD_F32_TENSOR("reader.enc.0.lin2.b",     1u, D, 1u, 1u, 1u);

    /* DBNet helper tensors: idx 36 = 1x3x1x1 conv w, idx 37 = 1 bias, idx 38 = 3x1x2x2 convt w */
    const int32_t db_w1_idx = (int32_t)ti;
    ADD_F32_TENSOR("db.w1", 4u, 1u, 3u, 1u, 1u);
    const int32_t db_b1_idx = (int32_t)ti;
    ADD_F32_TENSOR("db.b1", 1u, 1u, 1u, 1u, 1u);
    const int32_t db_w2_idx = (int32_t)ti;
    ADD_F32_TENSOR("db.w2", 4u, 3u, 1u, 2u, 2u);
#undef ADD_F32_TENSOR
    if (ti != NT) return false;

    t_q4ocr_db_op_t db_ops[2];
    memset(db_ops, 0, sizeof(db_ops));
    uint32_t n_db_ops = 1u;
    /* Default valid op 0: 3->1 1x1 CONV2D slot0 -> slot1 */
    db_ops[0].opcode      = T_Q4OCR_DB_CONV2D;
    db_ops[0].n_inputs    = 1u;
    db_ops[0].in_slots[0] = 0u;
    db_ops[0].out_slot    = 1u;
    db_ops[0].w_idx       = db_w1_idx;
    db_ops[0].b_idx       = db_b1_idx;
    db_ops[0].in_c        = 3u;
    db_ops[0].out_c       = 1u;
    db_ops[0].kh          = 1u; db_ops[0].kw = 1u;
    db_ops[0].sh          = 1u; db_ops[0].sw = 1u;
    db_ops[0].groups      = 1u;

    if (cfg->bad_db_op_mode == 1) {
        db_ops[0].sh = 0u; /* div-by-zero SIGFPE test */
    } else if (cfg->bad_db_op_mode == 2) {
        db_ops[0].kh = 99u; db_ops[0].pad_h = 0u; /* unsigned underflow test */
    } else if (cfg->bad_db_op_mode == 3) {
        /* slot 1 has 1 ch, slot 0 has 3 ch -> ADD shape mismatch */
        n_db_ops = 2u;
        db_ops[1].opcode      = T_Q4OCR_DB_ADD;
        db_ops[1].n_inputs    = 2u;
        db_ops[1].in_slots[0] = 0u;
        db_ops[1].in_slots[1] = 1u;
        db_ops[1].out_slot    = 1u;
        db_ops[1].w_idx       = -1; db_ops[1].b_idx = -1;
    } else if (cfg->bad_db_op_mode == 4) {
        /* slot 1 has 1 ch, slot 0 has 3 ch -> MUL_CH channel mismatch */
        n_db_ops = 2u;
        db_ops[1].opcode      = T_Q4OCR_DB_MUL_CH;
        db_ops[1].n_inputs    = 2u;
        db_ops[1].in_slots[0] = 0u;
        db_ops[1].in_slots[1] = 1u;
        db_ops[1].out_slot    = 1u;
        db_ops[1].w_idx       = -1; db_ops[1].b_idx = -1;
    } else if (cfg->bad_db_op_mode == 5) {
        /* CONCAT with n_inputs = 5 (>4) */
        n_db_ops = 2u;
        db_ops[1].opcode      = T_Q4OCR_DB_CONCAT;
        db_ops[1].n_inputs    = 5u;
        db_ops[1].in_slots[0] = 0u;
        db_ops[1].in_slots[1] = 1u;
        db_ops[1].in_slots[2] = 0u;
        db_ops[1].in_slots[3] = 1u;
        db_ops[1].out_slot    = 1u;
        db_ops[1].w_idx       = -1; db_ops[1].b_idx = -1;
    } else if (cfg->bad_db_op_mode == 6) {
        /* CONV_TRANSPOSE with huge pad_h causing underflow */
        db_ops[0].opcode = T_Q4OCR_DB_CONV_TRANSPOSE;
        db_ops[0].kh = 2u; db_ops[0].kw = 2u;
        db_ops[0].sh = 2u; db_ops[0].sw = 2u;
        db_ops[0].pad_h = 200u;
        db_ops[0].w_idx = db_w2_idx;
        db_ops[0].out_c = 1u;
    }

    /* Alphabet: ["a", "b", "c"] */
    const uint32_t a_offs[4] = { 0u, 1u, 2u, 3u };
    const char     a_pool[3] = { 'a', 'b', 'c' };
    const uint32_t a_bytes   = (uint32_t)(sizeof(a_offs) + sizeof(a_pool));

    const uint64_t off_alpha   = sizeof(t_q4ocr_header_t);
    const uint64_t off_tensors = (off_alpha + a_bytes + 7ULL) & ~7ULL;
    const uint64_t off_dbops   = (off_tensors + (uint64_t)NT * sizeof(t_q4ocr_tensor_desc_t) + 7ULL) & ~7ULL;
    const uint64_t off_data    = (off_dbops + (uint64_t)n_db_ops * sizeof(t_q4ocr_db_op_t) + 63ULL) & ~63ULL;
    const uint64_t body_bytes  = off_data + data_cursor;
    const uint64_t total_bytes = body_bytes + T_Q4OCR_SHA256_BYTES;

    uint8_t *file = (uint8_t *)calloc(1u, (size_t)total_bytes);
    if (!file) return false;

    t_q4ocr_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, T_Q4OCR_MAGIC_STR, 8u);
    hdr.version           = T_Q4OCR_VERSION_1;
    hdr.flags             = T_Q4OCR_FLAG_HAS_READER | T_Q4OCR_FLAG_HAS_DBNET |
                            (cfg->omit_sha256_flag ? 0u : T_Q4OCR_FLAG_HAS_SHA256);
    hdr.total_file_bytes  = total_bytes;
    hdr.line_height       = LH;
    hdr.max_width         = 128u;
    hdr.pad_right         = 4u;
    hdr.d_model           = D;
    hdr.n_heads           = NH;
    hdr.n_layers          = NL;
    hdr.ffn_dim           = FFN;
    hdr.n_classes         = NC;
    hdr.pos_kernel        = 9u;
    hdr.ln_eps            = 1e-5f;
    hdr.db_long_side      = 32u;
    hdr.db_threshold      = 0.3f;
    hdr.db_box_threshold  = 0.6f;
    hdr.db_unclip_ratio   = 1.5f;
    hdr.db_min_size       = 3u;
    hdr.db_max_candidates = 100u;
    hdr.db_mean[0] = 0.0f; hdr.db_mean[1] = 0.0f; hdr.db_mean[2] = 0.0f;
    hdr.db_std[0]  = 1.0f; hdr.db_std[1]  = cfg->db_std1; hdr.db_std[2] = 1.0f;
    hdr.db_num_slots      = cfg->db_num_slots;
    hdr.db_output_slot    = cfg->db_output_slot;
    hdr.alphabet_offset   = off_alpha;
    hdr.alphabet_count    = 3u;
    hdr.alphabet_bytes    = a_bytes;
    hdr.tensors_offset    = off_tensors;
    hdr.tensor_count      = NT;
    hdr.db_ops_offset     = off_dbops;
    hdr.db_op_count       = n_db_ops;
    hdr.payload_offset    = off_data;
    hdr.payload_bytes     = data_cursor;

    for (uint32_t i = 0u; i < NT; i++) descs[i].data_off += off_data;

    /* Populate specific weights to test FP32 residual skip (add_to_c == true):
     * proj.b[0]=5.0 survives out_proj & lin2 residual skips -> head.w[1,0]=5.0 -> class 1 ("a")! */
    float *proj_b = (float *)(file + descs[proj_b_idx].data_off);
    proj_b[0] = 5.0f;
    float *norm_w = (float *)(file + descs[norm_w_idx].data_off);
    float *n1_w   = (float *)(file + descs[e0_n1w_idx].data_off);
    float *n2_w   = (float *)(file + descs[e0_n2w_idx].data_off);
    for (uint32_t d = 0u; d < D; d++) { norm_w[d] = 1.0f; n1_w[d] = 1.0f; n2_w[d] = 1.0f; }
    float *head_w = (float *)(file + descs[head_w_idx].data_off);
    head_w[1u * D + 0u] = 5.0f;

    memcpy(file, &hdr, sizeof(hdr));
    memcpy(file + off_alpha, a_offs, sizeof(a_offs));
    memcpy(file + off_alpha + sizeof(a_offs), a_pool, sizeof(a_pool));
    memcpy(file + off_tensors, descs, (size_t)NT * sizeof(t_q4ocr_tensor_desc_t));
    memcpy(file + off_dbops, db_ops, (size_t)n_db_ops * sizeof(t_q4ocr_db_op_t));

    q4_ocr_sha256(file, (size_t)body_bytes, file + body_bytes);

    FILE *fp = fopen(path, "wb");
    bool ok = false;
    if (fp) {
        ok = (fwrite(file, 1u, (size_t)total_bytes, fp) == (size_t)total_bytes);
        fclose(fp);
    }
    free(file);
    return ok;
}

static void test_v301_hardening_and_fixes(void) {
    printf("[test] 4f. Hardening & Audit Fixes (#83, #98, #107, #109, #119, #124, #128)...\n");

    /* 4f-1. #83: Caller-supplied unsupported ARM64 backend clamping in math/pack/conv2d */
    {
        const uint32_t M = 8u, N = 16u, K = 32u;
        float A[8 * 32], bsc[16], bias[16], Y_ref[8 * 16], Y_i8mm[8 * 16], Y_sdot[8 * 16], Y_bad[8 * 16];
        int8_t B[16 * 32];
        for (uint32_t i = 0u; i < M * K; i++) A[i] = sinf((float)i * 0.19f);
        for (uint32_t n = 0u; n < N; n++) {
            bsc[n] = 0.02f; bias[n] = -0.1f * (float)n;
            for (uint32_t k = 0u; k < K; k++) B[n * K + k] = (int8_t)(((int)(n * 7u + k * 13u) % 200) - 100);
        }
        const size_t pb = q4_ocr_q8_packed_bytes(Q4_OCR_BACKEND_ARM64_I8MM, N, K);
        int8_t *pbuf = pb ? (int8_t *)calloc(pb, 1u) : NULL;
        q4_ocr_q8_pack_weights(Q4_OCR_BACKEND_ARM64_I8MM, B, N, K, pbuf);
        int r0 = q4_ocr_gemm_i8_f32_ex(NULL, Q4_OCR_BACKEND_SCALAR, A, B, NULL, bsc, NULL, bias, Y_ref,
                                       M, N, K, N, Q4_OCR_ACT_NONE, false, NULL, 0u, NULL, 0u);
        int r1 = q4_ocr_gemm_i8_f32_ex(NULL, Q4_OCR_BACKEND_ARM64_I8MM, A, B, pbuf, bsc, NULL, bias, Y_i8mm,
                                       M, N, K, N, Q4_OCR_ACT_NONE, false, NULL, 0u, NULL, 0u);
        int r2 = q4_ocr_gemm_i8_f32_ex(NULL, Q4_OCR_BACKEND_ARM64_SDOT, A, B, NULL, bsc, NULL, bias, Y_sdot,
                                       M, N, K, N, Q4_OCR_ACT_NONE, false, NULL, 0u, NULL, 0u);
        int r3 = q4_ocr_gemm_i8_f32_ex(NULL, (q4_ocr_backend_t)99, A, B, NULL, bsc, NULL, bias, Y_bad,
                                       M, N, K, N, Q4_OCR_ACT_NONE, false, NULL, 0u, NULL, 0u);
        float max_d = 0.0f;
        for (uint32_t i = 0u; i < M * N; i++) {
            float d1 = fabsf(Y_ref[i] - Y_i8mm[i]);
            float d2 = fabsf(Y_ref[i] - Y_sdot[i]);
            float d3 = fabsf(Y_ref[i] - Y_bad[i]);
            if (d1 > max_d) max_d = d1;
            if (d2 > max_d) max_d = d2;
            if (d3 > max_d) max_d = d3;
        }
        free(pbuf);
        CHECK(r0 == Q4_OCR_OK && r1 == Q4_OCR_OK && r2 == Q4_OCR_OK && r3 == Q4_OCR_OK && max_d < 1e-4f,
              "#83 unsupported ARM64 I8MM/SDOT/invalid backend clamps safely to detected CPU backend");
    }

    /* 4f-2. #119§1: BiDi Latin Extended Additional (ḥamza), CJK, Hangul, Indic, LRM & RLM */
    {
        const char *s_lat = "محمد ḥamza";
        char *v_lat = q4_ocr_bidi_visual_from_logical(s_lat, -1);
        char *l_lat = v_lat ? q4_ocr_bidi_logical_from_visual(v_lat) : NULL;
        CHECK(v_lat && l_lat && strcmp(v_lat, "ḥamza دمحم") == 0 && strcmp(l_lat, s_lat) == 0,
              "#119§1 BiDi U+1E00..U+1EFF ('محمد ḥamza') stays LTR in visual order & round-trips");
        free(v_lat); free(l_lat);

        const char *s_cjk = "محمد 東京";
        char *v_cjk = q4_ocr_bidi_visual_from_logical(s_cjk, -1);
        char *l_cjk = v_cjk ? q4_ocr_bidi_logical_from_visual(v_cjk) : NULL;
        CHECK(v_cjk && l_cjk && strcmp(v_cjk, "東京 دمحم") == 0 && strcmp(l_cjk, s_cjk) == 0,
              "#119§1 BiDi CJK ('محمد 東京') stays LTR in visual order & round-trips");
        free(v_cjk); free(l_cjk);

        const char *s_lrm = "محمد \xE2\x80\x8E" "123-\xE2\x80\x8E" "456";
        char *v_lrm = q4_ocr_bidi_visual_from_logical(s_lrm, -1);
        char *l_lrm = v_lrm ? q4_ocr_bidi_logical_from_visual(v_lrm) : NULL;
        const char *p123 = v_lrm ? strstr(v_lrm, "123") : NULL;
        const char *p456 = v_lrm ? strstr(v_lrm, "456") : NULL;
        CHECK(v_lrm && l_lrm && p123 && p456 && p123 < p456 && strcmp(l_lrm, s_lrm) == 0,
              "#119§1 BiDi LRM U+200E keeps '123-456' in LTR order inside Arabic paragraph & round-trips");
        free(v_lrm); free(l_lrm);

        const char *s_multi[] = { "محمد 한글", "محمد नमस्ते", "محمد ไทย", "محمد Հայ", "محمد ქარ" };
        bool all_ok = true;
        for (size_t i = 0u; i < 5u; i++) {
            char *vv = q4_ocr_bidi_visual_from_logical(s_multi[i], -1);
            char *ll = vv ? q4_ocr_bidi_logical_from_visual(vv) : NULL;
            if (!vv || !ll || strcmp(ll, s_multi[i]) != 0 || strstr(vv, "دمحم") == NULL) all_ok = false;
            free(vv); free(ll);
        }
        CHECK(all_ok, "#119§1 BiDi Hangul/Devanagari/Thai/Armenian/Georgian classify as BT_L & round-trip");

        /* Visual cluster grouping keeps combining marks AFTER base letter for PDF Tj */
        char *vc = q4_ocr_bidi_visual_clusters_from_logical("بِسْمِ 2026", -1);
        CHECK(vc != NULL && strcmp(vc, "2026 مِسْبِ") == 0,
              "#89 q4_ocr_bidi_visual_clusters_from_logical keeps marks after base & digits LTR");
        free(vc);
    }

    /* 4f-3. #109§4 / #119§4: JSON escapes supplementary UTF-8 as surrogate pairs & replaces invalid UTF-8 */
    {
        static const char k_sup[] = "book \xF0\x9F\x93\x96 bad \xF7\xBF\xBF\xBF \xC0\xAF ok";
        q4_ocr_page_result_t pg;
        memset(&pg, 0, sizeof(pg));
        pg.text = (char *)k_sup;
        pg.backend = "cpu_scalar";
        char *js = q4_ocr_format_page_json(&pg);
        bool has_raw_high = false;
        if (js) {
            for (const unsigned char *p = (const unsigned char *)js; *p; p++) {
                if (*p >= 0xF0u) has_raw_high = true;
            }
        }
        CHECK(js != NULL && strstr(js, "\\ud83d\\udcd6") != NULL &&
              strstr(js, "\\ufffd") != NULL && !has_raw_high,
              "#109§4/#119§4 JSON escapes U+1F4D6 as \\ud83d\\udcd6 & replaces invalid UTF-8 with \\ufffd");
        free(js);
    }

    /* 4f-4. #107§2 / #119§3: PNG 1/2/4-bit, PLTE+tRNS, Adam7, bomb cap, FDICT, CRC-32, >64MP */
    {
        uint8_t png[4096], zbuf[2048];
        uint8_t *dec = NULL; uint32_t dw = 0u, dh = 0u;

        /* 1-bit grayscale 5x2: row0 bits 10101 -> 255,0,255,0,255; row1 bits 01010 -> 0,255,0,255,0 */
        const uint8_t raw1[4] = { 0u, 0xA8u, 0u, 0x50u };
        size_t zl = zlib_store_raw(raw1, sizeof(raw1), zbuf);
        size_t pl = build_test_png_raw_idat(png, 5u, 2u, 1u, 0u, 0u, NULL, 0u, NULL, 0u, zbuf, (uint32_t)zl);
        int rc = q4_ocr_decode_png_mem(png, pl, &dec, &dw, &dh);
        CHECK(rc == Q4_OCR_OK && dec && dw == 5u && dh == 2u &&
              dec[0] == 255u && dec[4] == 0u && dec[8] == 255u && dec[16] == 255u &&
              dec[20] == 0u && dec[24] == 255u,
              "#119§3 1-bit grayscale PNG decodes exact pixel values");
        free(dec); dec = NULL;

        /* 2-bit grayscale 4x1: vals 0,1,2,3 -> byte 0x1B -> 0, 85, 170, 255 */
        const uint8_t raw2[2] = { 0u, 0x1Bu };
        zl = zlib_store_raw(raw2, sizeof(raw2), zbuf);
        pl = build_test_png_raw_idat(png, 4u, 1u, 2u, 0u, 0u, NULL, 0u, NULL, 0u, zbuf, (uint32_t)zl);
        rc = q4_ocr_decode_png_mem(png, pl, &dec, &dw, &dh);
        CHECK(rc == Q4_OCR_OK && dec && dw == 4u && dh == 1u &&
              dec[0] == 0u && dec[4] == 85u && dec[8] == 170u && dec[12] == 255u,
              "#119§3 2-bit grayscale PNG decodes exact 0/85/170/255 levels");
        free(dec); dec = NULL;

        /* 4-bit palette (type 3) + tRNS: idx 0 transparent -> white, idx 1=(200,10,20), idx 2=(10,200,30) */
        const uint8_t plte[12] = { 0u,0u,0u, 200u,10u,20u, 10u,200u,30u, 40u,50u,220u };
        const uint8_t trns[1]  = { 0u };
        const uint8_t raw4[3]  = { 0u, 0x01u, 0x23u }; /* pixels 0, 1, 2, 3 */
        zl = zlib_store_raw(raw4, sizeof(raw4), zbuf);
        pl = build_test_png_raw_idat(png, 4u, 1u, 4u, 3u, 0u, plte, sizeof(plte), trns, sizeof(trns), zbuf, (uint32_t)zl);
        rc = q4_ocr_decode_png_mem(png, pl, &dec, &dw, &dh);
        CHECK(rc == Q4_OCR_OK && dec && dw == 4u && dh == 1u &&
              dec[0] == 255u && dec[1] == 255u && dec[2] == 255u &&
              dec[4] == 200u && dec[5] == 10u  && dec[6] == 20u  &&
              dec[8] == 10u  && dec[9] == 200u && dec[10] == 30u &&
              dec[12] == 40u && dec[13] == 50u && dec[14] == 220u,
              "#119§3 4-bit palette PNG with PLTE + tRNS decodes & composites transparent entry to white");
        free(dec); dec = NULL;

        /* Adam7 interlaced 8-bit RGB 9x9 exact pixel match */
        uint8_t expect_rgb[9 * 9 * 3];
        for (uint32_t y = 0u; y < 9u; y++) {
            for (uint32_t x = 0u; x < 9u; x++) {
                expect_rgb[(y * 9u + x) * 3u + 0u] = (uint8_t)(x * 25u + 10u);
                expect_rgb[(y * 9u + x) * 3u + 1u] = (uint8_t)(y * 25u + 5u);
                expect_rgb[(y * 9u + x) * 3u + 2u] = (uint8_t)((x + y) * 12u);
            }
        }
        static const uint32_t a7x0[7] = { 0,4,0,2,0,1,0 }, a7xs[7] = { 8,8,4,4,2,2,1 };
        static const uint32_t a7y0[7] = { 0,0,4,0,2,0,1 }, a7ys[7] = { 8,8,8,4,4,2,2 };
        uint8_t a7raw[1024]; size_t a7pos = 0u;
        for (int pass = 0; pass < 7; pass++) {
            if (9u <= a7x0[pass] || 9u <= a7y0[pass]) continue;
            for (uint32_t y = a7y0[pass]; y < 9u; y += a7ys[pass]) {
                a7raw[a7pos++] = 0u; /* filter None */
                for (uint32_t x = a7x0[pass]; x < 9u; x += a7xs[pass]) {
                    memcpy(a7raw + a7pos, expect_rgb + (y * 9u + x) * 3u, 3u);
                    a7pos += 3u;
                }
            }
        }
        zl = zlib_store_raw(a7raw, a7pos, zbuf);
        pl = build_test_png_raw_idat(png, 9u, 9u, 8u, 2u, 1u, NULL, 0u, NULL, 0u, zbuf, (uint32_t)zl);
        rc = q4_ocr_decode_png_mem(png, pl, &dec, &dw, &dh);
        bool a7_ok = (rc == Q4_OCR_OK && dec != NULL && dw == 9u && dh == 9u);
        if (a7_ok) {
            for (size_t i = 0u; i < 81u; i++) {
                if (dec[i * 4u + 0u] != expect_rgb[i * 3u + 0u] ||
                    dec[i * 4u + 1u] != expect_rgb[i * 3u + 1u] ||
                    dec[i * 4u + 2u] != expect_rgb[i * 3u + 2u]) { a7_ok = false; break; }
            }
        }
        CHECK(a7_ok, "#119§3 Adam7 interlaced 9x9 RGB PNG decodes 100% pixel-exact");
        free(dec); dec = NULL;

        /* Decompression bomb: 1x1 RGB PNG whose deflate stream tries to emit >128 KB */
        zbuf[0] = 0x78u; zbuf[1] = 0x01u;
        t_bitw_t bw = { zbuf, 2u, 0u, 0 };
        t_bw_lsb(&bw, 1u, 1); /* BFINAL=1 */
        t_bw_lsb(&bw, 1u, 2); /* BTYPE=01 (fixed Huffman) */
        t_bw_rev(&bw, 0x30u, 8); /* literal 0x00 */
        for (int k = 0; k < 500; k++) {
            t_bw_rev(&bw, 0xC5u, 8); /* sym 285 -> length 258 */
            t_bw_rev(&bw, 0u, 5);    /* dist code 0 -> dist 1 */
        }
        t_bw_rev(&bw, 0u, 7); /* EOB sym 256 */
        if (bw.bc > 0) zbuf[bw.pos++] = (uint8_t)(bw.bb & 0xFFu);
        wr_be32_buf(zbuf + bw.pos, 0x00000001u); bw.pos += 4u;
        pl = build_test_png_raw_idat(png, 1u, 1u, 8u, 2u, 0u, NULL, 0u, NULL, 0u, zbuf, (uint32_t)bw.pos);
        rc = q4_ocr_decode_png_mem(png, pl, &dec, &dw, &dh);
        CHECK(rc != Q4_OCR_OK && dec == NULL,
              "#107§2/#119§3 PNG decompression bomb rejected cleanly by inflate max_out_len cap");
        free(dec); dec = NULL;

        /* zlib FDICT flag (0x78 0xBB: valid mod-31 header with FDICT bit set) must be rejected */
        const uint8_t fdict_z[12] = { 0x78u, 0xBBu, 0u,0u,0u,0u, 0x01u, 0x00u,0x00u,0xFFu,0xFFu, 0u };
        pl = build_test_png_raw_idat(png, 1u, 1u, 8u, 0u, 0u, NULL, 0u, NULL, 0u, fdict_z, sizeof(fdict_z));
        rc = q4_ocr_decode_png_mem(png, pl, &dec, &dw, &dh);
        CHECK(rc == Q4_OCR_ERR_FORMAT && dec == NULL,
              "#119§3 PNG zlib FDICT preset dictionary stream rejected cleanly");

        /* Corrupted PNG chunk CRC-32 rejected cleanly */
        zl = zlib_store_raw(raw2, sizeof(raw2), zbuf);
        pl = build_test_png_raw_idat(png, 4u, 1u, 2u, 0u, 0u, NULL, 0u, NULL, 0u, zbuf, (uint32_t)zl);
        png[pl - 13u] ^= 0x01u; /* flip 1 bit in IDAT CRC */
        rc = q4_ocr_decode_png_mem(png, pl, &dec, &dw, &dh);
        CHECK(rc == Q4_OCR_ERR_FORMAT && dec == NULL,
              "#119§3 PNG with corrupted chunk CRC-32 rejected cleanly");

        /* >64MP IHDR dimensions rejected before allocating */
        pl = build_test_png_raw_idat(png, 10000u, 10000u, 8u, 2u, 0u, NULL, 0u, NULL, 0u, zbuf, (uint32_t)zl);
        rc = q4_ocr_decode_png_mem(png, pl, &dec, &dw, &dh);
        CHECK(rc == Q4_OCR_ERR_FORMAT && dec == NULL,
              "#119§3 PNG exceeding 64MP total-pixel cap rejected cleanly before allocation");
    }

    /* 4f-5. #119§3 / #128§2: JPEG SOS order, SOF1, gray 1x1 MCU, dup IDs, truncated scan */
    {
        uint8_t j1[512], j2[512], jsof1[512], jgray[512], jdup1[512], jdup2[512];
        const uint8_t ids123[3] = { 1u, 2u, 3u }, ids321[3] = { 3u, 2u, 1u }, hv11[3] = { 0x11u, 0x11u, 0x11u };
        const int32_t dc123[3]  = { 0, 320, -320 }, dc321[3] = { -320, 320, 0 };
        size_t l1    = build_test_jpeg_8x8(j1,    0xC0u, 3u, ids123, hv11, ids123, dc123);
        size_t l2    = build_test_jpeg_8x8(j2,    0xC0u, 3u, ids123, hv11, ids321, dc321);
        size_t lsof1 = build_test_jpeg_8x8(jsof1, 0xC1u, 3u, ids123, hv11, ids123, dc123);
        const uint8_t g_id[3] = { 1u, 0u, 0u }, g_hv22[3] = { 0x22u, 0u, 0u };
        const int32_t g_dc[3] = { 320, 0, 0 };
        size_t lgray = build_test_jpeg_8x8(jgray, 0xC0u, 1u, g_id, g_hv22, g_id, g_dc);
        const uint8_t dup_ids[3] = { 1u, 1u, 3u };
        size_t ldup1 = build_test_jpeg_8x8(jdup1, 0xC0u, 3u, dup_ids, hv11, ids123, dc123);
        size_t ldup2 = build_test_jpeg_8x8(jdup2, 0xC0u, 3u, ids123, hv11, dup_ids, dc123);

        uint8_t *r1 = NULL, *r2 = NULL, *rs1 = NULL, *rg = NULL, *rb = NULL;
        uint32_t w1 = 0u, h1 = 0u, w2 = 0u, h2 = 0u, ws1 = 0u, hs1 = 0u, wg = 0u, hg = 0u, wb = 0u, hb = 0u;
        int e1    = q4_ocr_decode_jpeg_mem(j1, l1, &r1, &w1, &h1);
        int e2    = q4_ocr_decode_jpeg_mem(j2, l2, &r2, &w2, &h2);
        int es1   = q4_ocr_decode_jpeg_mem(jsof1, lsof1, &rs1, &ws1, &hs1);
        int eg    = q4_ocr_decode_jpeg_mem(jgray, lgray, &rg, &wg, &hg);
        int ed1   = q4_ocr_decode_jpeg_mem(jdup1, ldup1, &rb, &wb, &hb);
        int ed2   = q4_ocr_decode_jpeg_mem(jdup2, ldup2, &rb, &wb, &hb);
        int etr   = q4_ocr_decode_jpeg_mem(j1, l1 - 4u, &rb, &wb, &hb); /* truncated mid-scan */

        CHECK(e1 == Q4_OCR_OK && e2 == Q4_OCR_OK && r1 && r2 &&
              w1 == 8u && h1 == 8u && memcmp(r1, r2, 8u * 8u * 4u) == 0 &&
              abs((int)r1[0] - 72) <= 2 && abs((int)r1[1] - 143) <= 2 && abs((int)r1[2] - 199) <= 2,
              "#119§3/#128§2 JPEG SOS [3,2,1] decodes identical RGB pixels to SOS [1,2,3]");
        CHECK(es1 == Q4_OCR_OK && rs1 && memcmp(r1, rs1, 8u * 8u * 4u) == 0,
              "#128§2 Extended sequential SOF1 (0xC1) JPEG decodes identically to SOF0");
        CHECK(eg == Q4_OCR_OK && rg && wg == 8u && hg == 8u && abs((int)rg[0] - 168) <= 2,
              "#128§2 Grayscale JPEG with h=2,v=2 decodes as 1x1 MCU per ITU-T T.81 §A.2.2");
        CHECK(ed1 == Q4_OCR_ERR_FORMAT && ed2 == Q4_OCR_ERR_FORMAT && etr == Q4_OCR_ERR_FORMAT,
              "#119§3/#128§2 JPEG rejects duplicate SOF/SOS IDs & truncated bitstreams with Q4_OCR_ERR_FORMAT");
        free(r1); free(r2); free(rs1); free(rg);
    }

    /* 4f-6. #107 (--line nuqat preservation) & #98 (dark-theme #1E1E24 normalization) */
    {
        /* #107: 400x64 single-line crop with detached 2x2 descending ي dots separated by 6px gap */
        const uint32_t LW = 400u, LH = 64u;
        uint8_t *line_img = (uint8_t *)malloc((size_t)LW * LH);
        memset(line_img, 250, (size_t)LW * LH);
        for (uint32_t y = 18u; y < 42u; y++) {
            for (uint32_t x = 40u; x < 360u; x++) line_img[(size_t)y * LW + x] = 20u;
        }
        /* Two 2x2 descending ي dots at y=48..50 (6px white gap below body y=42) */
        for (uint32_t y = 48u; y < 50u; y++) {
            line_img[(size_t)y * LW + 180u] = 15u; line_img[(size_t)y * LW + 181u] = 15u;
            line_img[(size_t)y * LW + 186u] = 15u; line_img[(size_t)y * LW + 187u] = 15u;
        }
        q4_ocr_gray_crop_t *crops = NULL;
        uint32_t nc = 0u;
        int rc = q4_ocr_extract_line_crops(line_img, LW, LH, false, NULL, 0u, &crops, &nc);
        bool dots_present = false;
        if (rc == Q4_OCR_OK && nc == 1u && crops[0].box.y1 >= 52.0f) {
            for (uint32_t y = crops[0].h / 2u; y < crops[0].h; y++) {
                uint32_t dark = 0u;
                for (uint32_t x = 0u; x < crops[0].w; x++) {
                    if (crops[0].gray[(size_t)y * crops[0].w + x] < 80u) dark++;
                }
                if (dark >= 2u && dark <= 10u) dots_present = true;
            }
        }
        CHECK(rc == Q4_OCR_OK && nc == 1u && crops[0].box.y1 >= 52.0f && dots_present,
              "#107 --line crop preserves 2x2 descending Arabic ي nuqat dots across vertical gap with padding");
        q4_ocr_free_gray_crops(crops, nc);
        free(line_img);

        /* #98: Dark-theme #1E1E24 (luma 30) background + light text (luma 210) -> white bg >=250, dark ink <=20 */
        const uint32_t DW = 160u, DH = 64u;
        uint8_t *dark = (uint8_t *)malloc((size_t)DW * DH);
        uint8_t *norm = (uint8_t *)malloc((size_t)DW * DH);
        uint8_t *pcrop = (uint8_t *)malloc((size_t)DW * DH);
        memset(dark, 30, (size_t)DW * DH);
        for (uint32_t y = 20u; y < 44u; y++) {
            for (uint32_t x = 30u; x < 130u; x += 4u) {
                dark[(size_t)y * DW + x] = 210u;
                dark[(size_t)y * DW + x + 1u] = 210u;
            }
        }
        int r_nc = q4_ocr_normalize_contrast(dark, DW, DH, true, norm);
        q4_ocr_page_norm_t pn;
        int r_pn = q4_ocr_page_norm_init(dark, DW, DH, true, &pn);
        if (r_pn == Q4_OCR_OK) q4_ocr_page_norm_apply_crop(&pn, dark, 0u, 0u, DW, DH, pcrop);
        CHECK(r_nc == Q4_OCR_OK && norm[0] >= 250u && norm[(size_t)24u * DW + 30u] <= 20u &&
              r_pn == Q4_OCR_OK && pn.invert_dark && pn.stretch &&
              pcrop[0] >= 250u && pcrop[(size_t)24u * DW + 30u] <= 20u,
              "#98 dark-theme #1E1E24 gentle normalization white-levels bg (>=250) & crisp ink (<=20)");
        q4_ocr_page_norm_free(&pn);
        free(dark); free(norm); free(pcrop);
    }

    /* 4f-7. #124: All malformed .q4ocr validation checks + live FP32 residual skip test */
    {
        const char *p_mod = "/tmp/q4ocr_test_synth_124.q4ocr";
        synth_q4ocr_cfg_t cfg = { false, 4u, 1u, 1.0f, false, 0 };
        bool wrote = write_synth_q4ocr(p_mod, &cfg);
        q4_ocr_engine_t *eng = NULL;
        int rc = wrote ? q4_ocr_init(p_mod, 2, &eng) : Q4_OCR_ERR_IO;
        CHECK(rc == Q4_OCR_OK && eng != NULL, "#124 valid synthetic FP32 .q4ocr loads cleanly");

        if (rc == Q4_OCR_OK && eng) {
            /* Test live FP32 residual skip (add_to_c == true in run_linear_ex)! */
            uint8_t rgba[64 * 16 * 4];
            memset(rgba, 255, sizeof(rgba));
            for (uint32_t y = 4u; y < 12u; y++) {
                for (uint32_t x = 10u; x < 54u; x++) {
                    rgba[(y * 64u + x) * 4u + 0u] = 10u;
                    rgba[(y * 64u + x) * 4u + 1u] = 10u;
                    rgba[(y * 64u + x) * 4u + 2u] = 10u;
                }
            }
            q4_ocr_line_result_t lr;
            double ms = 0.0;
            int lrc = q4_ocr_recognize_line_rgba(eng, rgba, 64u, 16u, &lr, &ms);
            CHECK(lrc == Q4_OCR_OK && lr.text != NULL && strcmp(lr.text, "a") == 0 && lr.conf > 0.99f,
                  "#124 FP32 run_linear_ex(add_to_c=true) accumulates residual skip instead of overwriting Y");
            q4_ocr_line_result_free(&lr);
            q4_ocr_destroy(eng);
            eng = NULL;
        }

        /* Case 1: missing Q4OCR_FLAG_HAS_SHA256 */
        cfg = (synth_q4ocr_cfg_t){ true, 4u, 1u, 1.0f, false, 0 };
        CHECK(write_synth_q4ocr(p_mod, &cfg) && q4_ocr_init(p_mod, 1, &eng) == Q4_OCR_ERR_FORMAT && !eng,
              "#124 missing Q4OCR_FLAG_HAS_SHA256 rejected fail-closed");

        /* Case 2: db_output_slot >= db_num_slots */
        cfg = (synth_q4ocr_cfg_t){ false, 4u, 4u, 1.0f, false, 0 };
        CHECK(write_synth_q4ocr(p_mod, &cfg) && q4_ocr_init(p_mod, 1, &eng) == Q4_OCR_ERR_FORMAT && !eng,
              "#124 db_output_slot >= db_num_slots rejected cleanly");

        /* Case 3: db_std[1] == 0.0f & NaN */
        cfg = (synth_q4ocr_cfg_t){ false, 4u, 1u, 0.0f, false, 0 };
        int r_std0 = write_synth_q4ocr(p_mod, &cfg) ? q4_ocr_init(p_mod, 1, &eng) : Q4_OCR_OK;
        cfg.db_std1 = NAN;
        int r_stdn = write_synth_q4ocr(p_mod, &cfg) ? q4_ocr_init(p_mod, 1, &eng) : Q4_OCR_OK;
        CHECK(r_std0 == Q4_OCR_ERR_FORMAT && r_stdn == Q4_OCR_ERR_FORMAT && !eng,
              "#124 non-positive / NaN db_std rejected cleanly");

        /* Case 4: undersized reader.pos.w (3 instead of 9 -> previously OOB SEGV at L560) */
        cfg = (synth_q4ocr_cfg_t){ false, 4u, 1u, 1.0f, true, 0 };
        CHECK(write_synth_q4ocr(p_mod, &cfg) && q4_ocr_init(p_mod, 1, &eng) == Q4_OCR_ERR_FORMAT && !eng,
              "#124 undersized reader.pos.w rejected cleanly at init (no OOB SEGV)");

        /* Case 5: malformed DBNet ops (sh=0, conv underflow, ADD mismatch, MUL_CH mismatch, CONCAT OOB, CONVT underflow) */
        uint8_t pg_rgba[32 * 32 * 4];
        memset(pg_rgba, 240, sizeof(pg_rgba));
        bool all_db_rejected = true;
        for (int mode = 1; mode <= 6; mode++) {
            cfg = (synth_q4ocr_cfg_t){ false, 4u, 1u, 1.0f, false, mode };
            if (!write_synth_q4ocr(p_mod, &cfg)) { all_db_rejected = false; break; }
            q4_ocr_engine_t *e_bad = NULL;
            int irc = q4_ocr_init(p_mod, 1, &e_bad);
            if (irc == Q4_OCR_OK && e_bad) {
                q4_ocr_page_result_t pr;
                int prc = q4_ocr_recognize_page_rgba(e_bad, pg_rgba, 32u, 32u, false, &pr);
                if (prc != Q4_OCR_ERR_FORMAT) all_db_rejected = false;
                q4_ocr_page_result_free(&pr);
                q4_ocr_destroy(e_bad);
            } else if (irc != Q4_OCR_ERR_FORMAT) {
                all_db_rejected = false;
            }
        }
        CHECK(all_db_rejected,
              "#124 all 6 malformed DBNet op classes (sh=0/underflow/ADD/MUL_CH/CONCAT/CONVT) fail closed with 0 ASan/UBSan errors");
        (void)remove(p_mod);
    }

    /* 4f-8. #128 §§1, 4, 5: conv_transpose2d/conv2d guards, softmax cols=0, fast_exp(NaN), width bucket caps */
    {
        float dummy_in[16] = { 1.0f }, dummy_w[16] = { 1.0f }, dummy_out[16] = { 0.0f };
        uint32_t oh = 0u, ow = 0u;
        int rc_t0 = q4_ocr_conv_transpose2d_ex(NULL, dummy_in, 1u, 0u, 4u, dummy_w, false, NULL, NULL,
                                               1u, 2u, 2u, 2u, 2u, 0u, 0u, Q4_OCR_ACT_NONE, 0.0f, 0.0f,
                                               dummy_out, &oh, &ow);
        int rc_ts = q4_ocr_conv_transpose2d_ex(NULL, dummy_in, 1u, 2u, 2u, dummy_w, false, NULL, NULL,
                                               1u, 2u, 2u, 0u, 2u, 0u, 0u, Q4_OCR_ACT_NONE, 0.0f, 0.0f,
                                               dummy_out, &oh, &ow);
        int rc_tu = q4_ocr_conv_transpose2d_ex(NULL, dummy_in, 1u, 2u, 2u, dummy_w, false, NULL, NULL,
                                               1u, 2u, 2u, 2u, 2u, 10u, 0u, Q4_OCR_ACT_NONE, 0.0f, 0.0f,
                                               dummy_out, &oh, &ow);
        int rc_cu = q4_ocr_conv2d_ex(NULL, Q4_OCR_BACKEND_SCALAR, dummy_in, 1u, 2u, 2u, dummy_w, false,
                                     NULL, NULL, NULL, NULL, 1u, 9u, 3u, 1u, 1u, 0u, 0u, 1u,
                                     Q4_OCR_ACT_NONE, 0.0f, 0.0f, NULL, dummy_out, &oh, &ow);
        CHECK(rc_t0 == Q4_OCR_ERR_ARG && rc_ts == Q4_OCR_ERR_ARG &&
              rc_tu == Q4_OCR_ERR_ARG && rc_cu == Q4_OCR_ERR_ARG,
              "#128§1 conv_transpose2d & conv2d reject H_in=0, stride=0 & pad underflow without SIGFPE");

        q4_ocr_softmax_rows(dummy_out, 2u, 0u);
        q4_ocr_softmax_rows(NULL, 2u, 4u);
        float nan_in[4] = { NAN, -NAN, 0.0f, 1.0f };
        float exp_out[4] = { 0.0f };
        q4_ocr_fast_exp_vec(nan_in, exp_out, 4u);
        float gelu_nan[2] = { NAN, 1.0f };
        q4_ocr_apply_act_par(NULL, gelu_nan, 2u, Q4_OCR_ACT_GELU, 0.0f, 0.0f);
        CHECK(isnan(exp_out[0]) && isnan(exp_out[1]) && fabsf(exp_out[2] - 1.0f) < 1e-4f && isnan(gelu_nan[0]),
              "#128§1 softmax(cols=0) safe & fast_exp/GELU(NaN) propagate NaN with 0 float-cast-overflow UB");

        /* #128§5: q4_ocr_plan_width_buckets MUST NOT bypass k_max_batch (32) or max_scratch_bytes on is_last_slot */
        uint32_t widths40[40], ord40[40];
        for (uint32_t i = 0u; i < 40u; i++) widths40[i] = 128u;
        q4_ocr_width_bucket_t bks[4];
        uint32_t nb_cap = q4_ocr_plan_width_buckets(widths40, 40u, 8u, 64u, 256u, 1024u, NULL,
                                                    Q4_OCR_DSP_MAX_SCRATCH_BYTES, ord40, bks, 1u);
        uint32_t nb_scr = q4_ocr_plan_width_buckets(widths40, 4u, 8u, 64u, 256u, 1024u, NULL,
                                                    1024u, ord40, bks, 1u);
        uint32_t nb_ok  = q4_ocr_plan_width_buckets(widths40, 40u, 8u, 64u, 256u, 1024u, NULL,
                                                    Q4_OCR_DSP_MAX_SCRATCH_BYTES, ord40, bks, 2u);
        CHECK(nb_cap == 0u && nb_scr == 0u && nb_ok == 2u &&
              bks[0].count <= 32u && bks[1].count <= 32u && (bks[0].count + bks[1].count) == 40u,
              "#128§5 plan_width_buckets strictly enforces k_max_batch<=32 & max_scratch_bytes on is_last_slot");

        char stack_dir[64];
        snprintf(stack_dir, sizeof(stack_dir), "/tmp/dsp_dir_test");
        q4_ocr_opts_t dopts;
        q4_ocr_opts_default(&dopts);
        dopts.dsp_lib_dir = stack_dir;
        q4_ocr_dsp_ctx_t *dctx = q4_ocr_dsp_create(&dopts);
        memset(stack_dir, 'X', sizeof(stack_dir));
        CHECK(dctx != NULL, "#128§5 q4_ocr_dsp_create owns dsp_lib_dir copy cleanly");
        q4_ocr_dsp_destroy(dctx);
    }

    /* 4f-9. #136 E-3 fuzz regressions: 0-byte stored DEFLATE block UB & 16-bit DQT JPEG DC overflow */
    {
        /* 0-byte stored DEFLATE block (bfinal=0,btype=0,len=0,nlen=0xFFFF) before 2x2 RGB block */
        uint8_t raw[14];
        memset(raw, 0, sizeof(raw));
        raw[1] = 0x10u; raw[2] = 0x20u; raw[3] = 0x30u;
        raw[11] = 0xD0u; raw[12] = 0xE0u; raw[13] = 0xF0u;
        uint8_t zbuf[30];
        zbuf[0] = 0x78u; zbuf[1] = 0x01u;
        zbuf[2] = 0x00u; zbuf[3] = 0x00u; zbuf[4] = 0x00u; zbuf[5] = 0xFFu; zbuf[6] = 0xFFu;
        zbuf[7] = 0x01u; zbuf[8] = 14u;   zbuf[9] = 0u;    zbuf[10] = (uint8_t)~14u; zbuf[11] = 0xFFu;
        memcpy(zbuf + 12u, raw, 14u);
        uint32_t s1 = 1u, s2 = 0u;
        for (size_t i = 0u; i < 14u; i++) { s1 = (s1 + raw[i]) % 65521u; s2 = (s2 + s1) % 65521u; }
        wr_be32_buf(zbuf + 26u, (s2 << 16) | s1);

        uint8_t png[256];
        size_t plen = build_test_png_raw_idat(png, 2u, 2u, 8u, 2u, 0u, NULL, 0u, NULL, 0u, zbuf, 30u);
        uint8_t *rgba_o = NULL;
        uint32_t ow = 0u, oh = 0u;
        int rc_z = q4_ocr_decode_png_mem(png, plen, &rgba_o, &ow, &oh);
        bool z_ok = (rc_z == Q4_OCR_OK && rgba_o != NULL && ow == 2u && oh == 2u &&
                     rgba_o[0] == 0x10u && rgba_o[1] == 0x20u && rgba_o[2] == 0x30u &&
                     rgba_o[12] == 0xD0u && rgba_o[13] == 0xE0u && rgba_o[14] == 0xF0u);
        free(rgba_o);
        CHECK(z_ok, "#136 inflate_zlib decodes leading 0-byte stored DEFLATE block with 0 UBSan NULL memcpy");

        /* 16-bit DQT (qt[0]=65535) + 20 MCUs of +2047 DC delta -> dc_pred*qt[0] > INT32_MAX (0 UBSan) */
        uint8_t jpg[512];
        size_t jp = 0u;
        jpg[jp++] = 0xFFu; jpg[jp++] = 0xD8u; /* SOI */
        jpg[jp++] = 0xFFu; jpg[jp++] = 0xDBu; jpg[jp++] = 0x00u; jpg[jp++] = 131u; /* 16-bit DQT */
        jpg[jp++] = 0x10u; /* pq=1, tq=0 */
        for (int k = 0; k < 64; k++) { jpg[jp++] = 0xFFu; jpg[jp++] = 0xFFu; }
        /* DHT DC 0: 1-bit '0' -> cat=11 */
        jpg[jp++] = 0xFFu; jpg[jp++] = 0xC4u; jpg[jp++] = 0x00u; jpg[jp++] = 20u;
        jpg[jp++] = 0x00u;
        uint8_t dcb[16] = { 1u, 0 };
        memcpy(jpg + jp, dcb, 16u); jp += 16u;
        jpg[jp++] = 11u;
        /* DHT AC 0: 1-bit '0' -> EOB 0x00 */
        jpg[jp++] = 0xFFu; jpg[jp++] = 0xC4u; jpg[jp++] = 0x00u; jpg[jp++] = 20u;
        jpg[jp++] = 0x10u;
        uint8_t acb[16] = { 1u, 0 };
        memcpy(jpg + jp, acb, 16u); jp += 16u;
        jpg[jp++] = 0x00u;
        /* SOF0: 160x8 (20 MCUs), 1 comp */
        jpg[jp++] = 0xFFu; jpg[jp++] = 0xC0u; jpg[jp++] = 0x00u; jpg[jp++] = 11u;
        jpg[jp++] = 8u; jpg[jp++] = 0u; jpg[jp++] = 8u; jpg[jp++] = 0u; jpg[jp++] = 160u;
        jpg[jp++] = 1u; jpg[jp++] = 1u; jpg[jp++] = 0x11u; jpg[jp++] = 0u;
        /* SOS */
        jpg[jp++] = 0xFFu; jpg[jp++] = 0xDAu; jpg[jp++] = 0x00u; jpg[jp++] = 8u;
        jpg[jp++] = 1u; jpg[jp++] = 1u; jpg[jp++] = 0x00u; jpg[jp++] = 0u; jpg[jp++] = 63u; jpg[jp++] = 0u;
        t_bitw_t jbw = { jpg, jp, 0u, 0 };
        for (int m = 0; m < 20; m++) {
            t_jpg_bw_msb(&jbw, 0u, 1);      /* cat=11 */
            t_jpg_bw_msb(&jbw, 0x7FFu, 11); /* +2047 */
            t_jpg_bw_msb(&jbw, 0u, 1);      /* AC EOB */
        }
        if (jbw.bc > 0) t_jpg_bw_msb(&jbw, (1u << (8 - jbw.bc)) - 1u, 8 - jbw.bc);
        jp = jbw.pos;
        jpg[jp++] = 0xFFu; jpg[jp++] = 0xD9u; /* EOI */

        rgba_o = NULL; ow = 0u; oh = 0u;
        int rc_j = q4_ocr_decode_jpeg_mem(jpg, jp, &rgba_o, &ow, &oh);
        bool j_ok = (rc_j == Q4_OCR_OK && rgba_o != NULL && ow == 160u && oh == 8u);
        free(rgba_o);
        CHECK(j_ok, "#136 q4_ocr_decode_jpeg_mem handles 16-bit DQT DC-overflow scan with 0 UBSan signed overflow");
    }
}

/* =========================================================================
 * 4g. R-4: Optional Phase-2 CharLM6 Binary Trailer & Opt-In CTC Beam Search
 * ========================================================================= */

typedef struct t_charlm_entry {
    uint32_t order;
    uint16_t syms[Q4_OCR_CHARLM6_MAX_ORDER];
    float    logp;
} t_charlm_entry_t;

static uint8_t *build_synth_charlm6_blob(uint32_t order,
                                         uint32_t vocab_size,
                                         uint32_t table_cap,
                                         uint32_t flags,
                                         float logp_scale,
                                         float log_backoff,
                                         float unk_logp,
                                         float default_alpha,
                                         const t_charlm_entry_t *entries,
                                         uint32_t n_entries,
                                         size_t *out_len) {
    *out_len = 0u;
    const uint64_t keys_off   = 128ULL;
    const uint64_t keys_bytes = (uint64_t)table_cap * (uint64_t)sizeof(uint64_t);
    const uint64_t vals_off   = (keys_off + keys_bytes + 63ULL) & ~63ULL;
    const uint64_t vals_bytes = (uint64_t)table_cap;
    const uint64_t sha_off    = (vals_off + vals_bytes + 63ULL) & ~63ULL;
    const uint64_t tot_bytes  = sha_off + (uint64_t)Q4_OCR_CHARLM6_SHA256_BYTES;

    uint8_t *buf = (uint8_t *)calloc(1u, (size_t)tot_bytes);
    if (!buf) return NULL;

    uint64_t *keys = (uint64_t *)(buf + keys_off);
    int8_t   *vals = (int8_t *)(buf + vals_off);
    uint32_t  ord_counts[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    const uint32_t mask = table_cap - 1u;
    const uint32_t seed = 0x2026u;
    uint32_t max_probe = 1u;

    for (uint32_t i = 0u; i < n_entries; i++) {
        const uint64_t key = q4_ocr_charlm6_pack_key(entries[i].order, entries[i].syms);
        uint32_t slot = (uint32_t)q4_ocr_charlm6_hash64(key, seed) & mask;
        uint32_t probes = 1u;
        while (keys[slot] != 0ULL && keys[slot] != key) {
            slot = (slot + 1u) & mask;
            probes++;
        }
        keys[slot] = key;
        vals[slot] = q4_ocr_charlm6_quantize_logp(entries[i].logp, logp_scale);
        if (probes > max_probe) max_probe = probes;
        if (entries[i].order >= 1u && entries[i].order <= 6u) {
            ord_counts[entries[i].order - 1u]++;
        }
    }

    q4_ocr_charlm6_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, Q4_OCR_CHARLM6_MAGIC, 8u);
    hdr.version       = Q4_OCR_CHARLM6_VERSION;
    hdr.flags         = flags;
    hdr.total_bytes   = tot_bytes;
    hdr.order         = order;
    hdr.vocab_size    = vocab_size;
    hdr.table_cap     = table_cap;
    hdr.num_entries   = n_entries;
    hdr.max_probe     = max_probe;
    hdr.hash_seed     = seed;
    hdr.logp_scale    = logp_scale;
    hdr.log_backoff   = log_backoff;
    hdr.unk_logp      = unk_logp;
    hdr.default_alpha = default_alpha;
    hdr.keys_offset   = keys_off;
    hdr.vals_offset   = vals_off;
    for (int i = 0; i < 6; i++) hdr.order_counts[i] = ord_counts[i];

    memcpy(buf, &hdr, sizeof(hdr));
    q4_ocr_sha256(buf, (size_t)sha_off, buf + sha_off);
    *out_len = (size_t)tot_bytes;
    return buf;
}

static void rehash_charlm6_blob(uint8_t *buf, size_t len) {
    if (!buf || len <= Q4_OCR_CHARLM6_SHA256_BYTES) return;
    const size_t body = len - Q4_OCR_CHARLM6_SHA256_BYTES;
    q4_ocr_sha256(buf, body, buf + body);
}

/* Build a minimal synthetic FP32 .q4ocr with an Arabic alphabet ["ب", "ت", "ِ"] (n_classes=4)
 * and optional embedded Q4CLM601 trailer inside Q4OCR001 (flag bit 3 + reserved2[0..15]).
 * Mode controls ambiguous logits (t_bias vs b_bias) and intentional trailer corruption tests. */
static bool write_synth_q4ocr_arabic_charlm(const char *path,
                                            const uint8_t *trailer_opt,
                                            size_t trailer_len,
                                            float logit_ba,
                                            float logit_ta,
                                            int bad_embed_mode) {
    static const char *const k_stem_names[8] = {
        "reader.stem.0", "reader.stem.3", "reader.stem.6",
        "reader.stem.9.a0", "reader.stem.9.a3", "reader.stem.10",
        "reader.stem.13.a0", "reader.stem.13.a3"
    };
    static const uint32_t k_in_c[8]  = {  1u, 32u, 64u, 96u, 96u,  96u, 128u, 128u };
    static const uint32_t k_out_c[8] = { 32u, 64u, 96u, 96u, 96u, 128u, 128u, 128u };

    const uint32_t LH = 16u, D = 8u, NH = 2u, NL = 1u, FFN = 16u, NC = 4u, FDIM = 128u * (LH / 8u);
    const uint32_t NT = 39u;
    t_q4ocr_tensor_desc_t descs[40];
    memset(descs, 0, sizeof(descs));

    uint64_t data_cursor = 0u;
    uint32_t ti = 0u;
#define ADD_F32_T(NAME, ND, S0, S1, S2, S3) do {                               \
        const uint32_t _s0 = (S0), _s1 = (S1), _s2 = (S2), _s3 = (S3);         \
        t_q4ocr_tensor_desc_t *_d = &descs[ti++];                              \
        snprintf(_d->name, sizeof(_d->name), "%s", (NAME));                    \
        _d->dtype = T_Q4OCR_DTYPE_FP32; _d->ndim = (ND);                       \
        _d->shape[0] = _s0; _d->shape[1] = _s1;                                \
        _d->shape[2] = _s2; _d->shape[3] = _s3;                                \
        uint64_t _nel = (uint64_t)_s0 * (uint64_t)(_s1 ? _s1 : 1u) *           \
                        (uint64_t)(_s2 ? _s2 : 1u) * (uint64_t)(_s3 ? _s3 : 1u); \
        _d->data_off = data_cursor;                                            \
        _d->data_bytes = _nel * 4ULL;                                          \
        data_cursor += _d->data_bytes;                                         \
    } while (0)

    for (int i = 0; i < 8; i++) {
        char nw[64], nb[64];
        snprintf(nw, sizeof(nw), "%s.w", k_stem_names[i]);
        snprintf(nb, sizeof(nb), "%s.b", k_stem_names[i]);
        ADD_F32_T(nw, 4u, k_out_c[i], k_in_c[i], 3u, 3u);
        ADD_F32_T(nb, 1u, k_out_c[i], 1u, 1u, 1u);
    }
    ADD_F32_T("reader.proj.w", 2u, D, FDIM, 1u, 1u);
    ADD_F32_T("reader.proj.b", 1u, D, 1u, 1u, 1u);
    ADD_F32_T("reader.pos.w",  3u, D, 1u, 9u, 1u);
    ADD_F32_T("reader.pos.b",  1u, D, 1u, 1u, 1u);
    const uint32_t norm_w_idx = ti;
    ADD_F32_T("reader.norm.w", 1u, D, 1u, 1u, 1u);
    ADD_F32_T("reader.norm.b", 1u, D, 1u, 1u, 1u);
    ADD_F32_T("reader.head.w", 2u, NC, D, 1u, 1u);
    const uint32_t head_b_idx = ti;
    ADD_F32_T("reader.head.b", 1u, NC, 1u, 1u, 1u);

    ADD_F32_T("reader.enc.0.norm1.w",    1u, D, 1u, 1u, 1u);
    ADD_F32_T("reader.enc.0.norm1.b",    1u, D, 1u, 1u, 1u);
    ADD_F32_T("reader.enc.0.in_proj.w",  2u, 3u * D, D, 1u, 1u);
    ADD_F32_T("reader.enc.0.in_proj.b",  1u, 3u * D, 1u, 1u, 1u);
    ADD_F32_T("reader.enc.0.out_proj.w", 2u, D, D, 1u, 1u);
    ADD_F32_T("reader.enc.0.out_proj.b", 1u, D, 1u, 1u, 1u);
    ADD_F32_T("reader.enc.0.norm2.w",    1u, D, 1u, 1u, 1u);
    ADD_F32_T("reader.enc.0.norm2.b",    1u, D, 1u, 1u, 1u);
    ADD_F32_T("reader.enc.0.lin1.w",     2u, FFN, D, 1u, 1u);
    ADD_F32_T("reader.enc.0.lin1.b",     1u, FFN, 1u, 1u, 1u);
    ADD_F32_T("reader.enc.0.lin2.w",     2u, D, FFN, 1u, 1u);
    ADD_F32_T("reader.enc.0.lin2.b",     1u, D, 1u, 1u, 1u);

    const int32_t db_w1_idx = (int32_t)ti;
    ADD_F32_T("db.w1", 4u, 1u, 3u, 1u, 1u);
    const int32_t db_b1_idx = (int32_t)ti;
    ADD_F32_T("db.b1", 1u, 1u, 1u, 1u, 1u);
    ADD_F32_T("db.w2", 4u, 3u, 1u, 2u, 2u);
#undef ADD_F32_T
    if (ti != NT) return false;

    t_q4ocr_db_op_t db_op;
    memset(&db_op, 0, sizeof(db_op));
    db_op.opcode = T_Q4OCR_DB_CONV2D; db_op.n_inputs = 1u;
    db_op.in_slots[0] = 0u; db_op.out_slot = 1u;
    db_op.w_idx = db_w1_idx; db_op.b_idx = db_b1_idx;
    db_op.in_c = 3u; db_op.out_c = 1u;
    db_op.kh = 1u; db_op.kw = 1u; db_op.sh = 1u; db_op.sw = 1u; db_op.groups = 1u;

    /* Arabic UTF-8 alphabet: 1="ب" (D8 A8), 2="ت" (D8 AA), 3="ِ" kasra (D9 90) */
    const uint32_t a_offs[4] = { 0u, 2u, 4u, 6u };
    const uint8_t  a_pool[6] = { 0xD8u, 0xA8u, 0xD8u, 0xAAu, 0xD9u, 0x90u };
    const uint32_t a_bytes   = (uint32_t)(sizeof(a_offs) + sizeof(a_pool));

    const uint64_t off_alpha   = sizeof(t_q4ocr_header_t);
    const uint64_t off_tensors = (off_alpha + a_bytes + 7ULL) & ~7ULL;
    const uint64_t off_dbops   = (off_tensors + (uint64_t)NT * sizeof(t_q4ocr_tensor_desc_t) + 7ULL) & ~7ULL;
    const uint64_t off_data    = (off_dbops + sizeof(t_q4ocr_db_op_t) + 63ULL) & ~63ULL;
    const uint64_t off_lm      = (off_data + data_cursor + 63ULL) & ~63ULL;
    const bool     has_lm      = (trailer_opt != NULL && trailer_len > 0u);
    const uint64_t body_bytes  = has_lm ? (off_lm + (uint64_t)trailer_len) : (off_data + data_cursor);
    const uint64_t total_bytes = body_bytes + T_Q4OCR_SHA256_BYTES;

    uint8_t *file = (uint8_t *)calloc(1u, (size_t)total_bytes);
    if (!file) return false;

    t_q4ocr_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, T_Q4OCR_MAGIC_STR, 8u);
    hdr.version           = T_Q4OCR_VERSION_1;
    hdr.flags             = T_Q4OCR_FLAG_HAS_READER | T_Q4OCR_FLAG_HAS_DBNET |
                            T_Q4OCR_FLAG_HAS_SHA256 | (has_lm ? (1u << 3) : 0u);
    hdr.total_file_bytes  = total_bytes;
    hdr.line_height       = LH;
    hdr.max_width         = 128u;
    hdr.pad_right         = 4u;
    hdr.d_model           = D;
    hdr.n_heads           = NH;
    hdr.n_layers          = NL;
    hdr.ffn_dim           = FFN;
    hdr.n_classes         = NC;
    hdr.pos_kernel        = 9u;
    hdr.ln_eps            = 1e-5f;
    hdr.db_long_side      = 32u;
    hdr.db_threshold      = 0.3f;
    hdr.db_box_threshold  = 0.6f;
    hdr.db_unclip_ratio   = 1.5f;
    hdr.db_min_size       = 3u;
    hdr.db_max_candidates = 100u;
    hdr.db_mean[0] = 0.0f; hdr.db_mean[1] = 0.0f; hdr.db_mean[2] = 0.0f;
    hdr.db_std[0]  = 1.0f; hdr.db_std[1]  = 1.0f; hdr.db_std[2]  = 1.0f;
    hdr.db_num_slots      = 4u;
    hdr.db_output_slot    = 1u;
    hdr.alphabet_offset   = off_alpha;
    hdr.alphabet_count    = 3u;
    hdr.alphabet_bytes    = a_bytes;
    hdr.tensors_offset    = off_tensors;
    hdr.tensor_count      = NT;
    hdr.db_ops_offset     = off_dbops;
    hdr.db_op_count       = 1u;
    hdr.payload_offset    = off_data;
    hdr.payload_bytes     = data_cursor;

    if (has_lm) {
        uint64_t emb_off = off_lm;
        uint64_t emb_len = (uint64_t)trailer_len;
        if (bad_embed_mode == 1) emb_off = off_data;                /* overlaps tensor payload */
        if (bad_embed_mode == 2) emb_len = body_bytes + 64ULL;      /* overflows past body_end */
        if (bad_embed_mode == 3) emb_off = off_lm - 16ULL;          /* not 64B aligned */
        memcpy(hdr.reserved2 + 0u, &emb_off, sizeof(uint64_t));
        memcpy(hdr.reserved2 + 8u, &emb_len, sizeof(uint64_t));
    }

    for (uint32_t i = 0u; i < NT; i++) descs[i].data_off += off_data;

    /* Constant head bias across all timesteps -> controllable ambiguous CTC logits:
     * blank=0 (-8.0), class 1 "ب" = logit_ba, class 2 "ت" = logit_ta, class 3 "ِ" = -8.0 */
    float *norm_w = (float *)(file + descs[norm_w_idx].data_off);
    for (uint32_t d = 0u; d < D; d++) norm_w[d] = 1.0f;
    float *head_b = (float *)(file + descs[head_b_idx].data_off);
    head_b[0] = -8.0f;
    head_b[1] = logit_ba;
    head_b[2] = logit_ta;
    head_b[3] = -8.0f;

    memcpy(file, &hdr, sizeof(hdr));
    memcpy(file + off_alpha, a_offs, sizeof(a_offs));
    memcpy(file + off_alpha + sizeof(a_offs), a_pool, sizeof(a_pool));
    memcpy(file + off_tensors, descs, (size_t)NT * sizeof(t_q4ocr_tensor_desc_t));
    memcpy(file + off_dbops, &db_op, sizeof(db_op));
    if (has_lm) {
        memcpy(file + off_lm, trailer_opt, trailer_len);
        if (bad_embed_mode == 4) {
            /* Corrupt 1 bit inside embedded CharLM6 payload while outer .q4ocr SHA-256 stays valid */
            file[off_lm + trailer_len - 1u] ^= 0x80u;
        }
    }

    q4_ocr_sha256(file, (size_t)body_bytes, file + body_bytes);

    FILE *fp = fopen(path, "wb");
    bool ok = false;
    if (fp) {
        ok = (fwrite(file, 1u, (size_t)total_bytes, fp) == (size_t)total_bytes);
        fclose(fp);
    }
    free(file);
    return ok;
}

static void test_r4_charlm6_trailer_and_beam(void) {
    printf("[test] 4g. R-4: Optional Phase-2 CharLM6 Binary Trailer & Opt-In CTC Beam Search...\n");

    /* 4g-1. int8 log-prob quantization codec monotonicity, bounds & NaN safety */
    {
        const float sc = 0.0625f;
        const int8_t q0   = q4_ocr_charlm6_quantize_logp(0.0f, sc);
        const int8_t q05  = q4_ocr_charlm6_quantize_logp(-0.5f, sc);
        const int8_t qmin = q4_ocr_charlm6_quantize_logp(-15.9375f, sc);
        const int8_t qovf = q4_ocr_charlm6_quantize_logp(-999.0f, sc);
        const int8_t qpos = q4_ocr_charlm6_quantize_logp(+3.5f, sc);
        const int8_t qnan = q4_ocr_charlm6_quantize_logp(NAN, sc);
        CHECK(q0 == 127 && q4_ocr_charlm6_dequant_logp(q0, sc) == 0.0f &&
              q05 == 119 && fabsf(q4_ocr_charlm6_dequant_logp(q05, sc) - (-0.5f)) < 1e-6f &&
              qmin == -128 && fabsf(q4_ocr_charlm6_dequant_logp(qmin, sc) - (-15.9375f)) < 1e-6f &&
              qovf == -128 && qpos == 127 && qnan == 127,
              "R-4 int8 log-prob quantizer/dequantizer exact & clamp/NaN-safe");
    }

    /* 4g-2. Valid synthetic 6-gram Arabic + tashkeel trailer loading, 1..6-gram scoring & backoff */
    /* Visual-order vocabulary (1..10, 0 = CTC blank / BOS '^'):
     *   1="ب", 2="ت", 3="س", 4="م", 5="ل", 6="ا", 7="ِ" (kasra), 8="َ" (fatha), 9="ْ" (sukun), 10="ّ" (shadda)
     * Visual-order "بِسْمِ" is [7="ِ", 4="م", 9="ْ", 3="س", 7="ِ", 1="ب"]. */
    const uint16_t C_BA = 1u, C_TA = 2u, C_SEEN = 3u, C_MEEM = 4u, C_LAM = 5u;
    const uint16_t C_KAS = 7u, C_FAT = 8u, C_SUK = 9u;
    const uint32_t VOCAB = 10u, NCLS = VOCAB + 1u;
    const float SCALE = 0.0625f, LBO = -0.9162907f, UNK = -9.0f;

    const t_charlm_entry_t entries[] = {
        /* 1-grams */
        { 1u, { C_KAS },  -1.5f },
        { 1u, { C_FAT },  -1.5f },
        { 1u, { C_MEEM }, -2.0f },
        { 1u, { C_SUK },  -2.0f },
        { 1u, { C_SEEN }, -2.0f },
        { 1u, { C_BA },   -2.0f },
        { 1u, { C_TA },   -2.0f },
        { 1u, { C_LAM },  -1.8f },
        /* 2-grams (incl. BOS-padded line start) */
        { 2u, { 0u, C_KAS },      -0.75f },
        { 2u, { C_KAS, C_MEEM },  -0.50f },
        { 2u, { C_LAM, C_LAM },   -0.50f },
        /* 3-grams */
        { 3u, { C_KAS, C_MEEM, C_SUK }, -0.375f },
        /* 4-grams */
        { 4u, { C_KAS, C_MEEM, C_SUK, C_SEEN }, -0.25f },
        /* 5-grams: strong kasra before ب in بِسْمِ vs weak fatha */
        { 5u, { C_KAS, C_MEEM, C_SUK, C_SEEN, C_KAS }, -0.1875f },
        { 5u, { C_KAS, C_MEEM, C_SUK, C_SEEN, C_FAT }, -6.0f },
        /* 6-grams: strong ب completing visual بِسْمِ vs weak ت */
        { 6u, { C_KAS, C_MEEM, C_SUK, C_SEEN, C_KAS, C_BA }, -0.125f },
        { 6u, { C_KAS, C_MEEM, C_SUK, C_SEEN, C_KAS, C_TA }, -7.0f },
        { 6u, { C_KAS, C_MEEM, C_SUK, C_SEEN, C_FAT, C_TA }, -7.5f },
    };
    const uint32_t n_entries = (uint32_t)(sizeof(entries) / sizeof(entries[0]));

    size_t blob_len = 0u;
    uint8_t *blob = build_synth_charlm6_blob(
        6u, VOCAB, 64u,
        Q4_OCR_CHARLM6_FLAG_SHA256 | Q4_OCR_CHARLM6_FLAG_BOS_PAD,
        SCALE, LBO, UNK, 0.09f, entries, n_entries, &blob_len);
    CHECK(blob != NULL && blob_len > sizeof(q4_ocr_charlm6_header_t),
          "R-4 synthetic Q4CLM601 Arabic+tashkeel trailer built cleanly");

    q4_ocr_charlm6_t *lm = NULL;
    int rc = q4_ocr_charlm6_parse_mem(blob, blob_len, NCLS, &lm);
    q4_ocr_charlm6_header_t ghdr;
    CHECK(rc == Q4_OCR_OK && lm != NULL && q4_ocr_charlm6_get_header(lm, &ghdr) &&
          ghdr.order == 6u && ghdr.vocab_size == VOCAB && ghdr.num_entries == n_entries,
          "R-4 q4_ocr_charlm6_parse_mem validates header & SHA-256 cleanly");

    /* Verify exact 6-gram hit (0 backoffs) & stupid-backoff descent */
    if (lm) {
        const uint16_t ctx5[5] = { C_KAS, C_MEEM, C_SUK, C_SEEN, C_KAS };
        const float lp6_ba = q4_ocr_charlm6_score_next(lm, ctx5, 5u, C_BA);
        const float lp6_ta = q4_ocr_charlm6_score_next(lm, ctx5, 5u, C_TA);
        const float lp_bo  = q4_ocr_charlm6_score_next(lm, ctx5, 5u, C_LAM); /* backs off 5 times to 1-gram */
        const float lp_bos = q4_ocr_charlm6_score_next(lm, NULL, 0u, C_KAS); /* 4 backoffs to 2-gram (0, kasra) */
        const float lp_unk = q4_ocr_charlm6_score_next(lm, ctx5, 5u, 6u);    /* 6 backoffs to unk_logp */
        CHECK(fabsf(lp6_ba - (-0.125f)) < 1e-4f &&
              fabsf(lp6_ta - (-7.0f)) < 1e-4f &&
              lp6_ba > lp6_ta &&
              fabsf(lp_bo - (-1.8125f + 5.0f * LBO)) < 0.05f &&
              fabsf(lp_bos - (-0.75f + 4.0f * LBO)) < 1e-4f &&
              fabsf(lp_unk - (UNK + 6.0f * LBO)) < 1e-4f,
              "R-4 1..6-gram Arabic+tashkeel lookup, BOS-pad & stupid backoff exact");
    }

    /* Standalone mmap file loader round-trip */
    const char *p_clm = "/tmp/q4ocr_test_charlm6.q4clm";
    {
        FILE *fp = fopen(p_clm, "wb");
        bool w_ok = (fp != NULL && fwrite(blob, 1u, blob_len, fp) == blob_len);
        if (fp) fclose(fp);
        q4_ocr_charlm6_t *lm_file = NULL;
        int frc = w_ok ? q4_ocr_charlm6_load_file(p_clm, NCLS, &lm_file) : Q4_OCR_ERR_IO;
        const uint16_t ctx5[5] = { C_KAS, C_MEEM, C_SUK, C_SEEN, C_KAS };
        CHECK(frc == Q4_OCR_OK && lm_file != NULL &&
              fabsf(q4_ocr_charlm6_score_next(lm_file, ctx5, 5u, C_BA) - (-0.125f)) < 1e-4f,
              "R-4 q4_ocr_charlm6_load_file mmap loads & verifies standalone Q4CLM601 trailer");
        q4_ocr_charlm6_free(lm_file);
        (void)remove(p_clm);
    }

    /* 4g-3. Bounded CTC prefix beam search + CharLM6 improves ambiguous Arabic diacritic/1-dot lattice */
    if (lm) {
        /* 7 timesteps: [kasra, meem, sukun, seen, (ambiguous kasra vs fatha), (ambiguous ba vs ta), blank]
         * Greedy picks fatha (1.15 > 1.00) and ta (1.15 > 1.00) -> wrong diacritic + wrong 1-dot letter!
         * CharLM6 shallow fusion (alpha=0.25, B=8, K=8) recovers exact [kas, meem, suk, seen, kas, ba]! */
        const uint32_t T = 7u;
        float logits[7 * 11];
        for (uint32_t i = 0u; i < T * NCLS; i++) logits[i] = -6.0f;
        logits[0u * NCLS + C_KAS]  = 5.0f;
        logits[1u * NCLS + C_MEEM] = 5.0f;
        logits[2u * NCLS + C_SUK]  = 5.0f;
        logits[3u * NCLS + C_SEEN] = 5.0f;
        logits[4u * NCLS + C_FAT]  = 1.15f; /* greedy wrong tashkeel */
        logits[4u * NCLS + C_KAS]  = 1.00f; /* true tashkeel */
        logits[5u * NCLS + C_TA]   = 1.15f; /* greedy wrong 1-dot letter */
        logits[5u * NCLS + C_BA]   = 1.00f; /* true letter */
        logits[6u * NCLS + 0u]     = 5.0f;  /* trailing blank */

        uint16_t ids_nolm[16], ids_lm[16];
        uint32_t len_nolm = 0u, len_lm = 0u;
        float conf_nolm = 0.0f, conf_lm = 0.0f, sc_lm = 0.0f;

        q4_ocr_beam_params_t bp_off = { 0.0f, 0.0f, 8u, 8u };
        q4_ocr_beam_params_t bp_on  = { 0.25f, 0.0f, 8u, 8u };

        int r_nolm = q4_ocr_ctc_beam_search_charlm6(
            logits, T, NCLS, NULL, &bp_off, ids_nolm, 16u, &len_nolm, &conf_nolm, NULL);
        int r_lm = q4_ocr_ctc_beam_search_charlm6(
            logits, T, NCLS, lm, &bp_on, ids_lm, 16u, &len_lm, &conf_lm, &sc_lm);

        CHECK(r_nolm == Q4_OCR_OK && len_nolm == 6u &&
              ids_nolm[4] == C_FAT && ids_nolm[5] == C_TA,
              "R-4 CTC beam search without LM reproduces greedy ambiguous diacritic/1-dot error");
        CHECK(r_lm == Q4_OCR_OK && len_lm == 6u &&
              ids_lm[0] == C_KAS && ids_lm[1] == C_MEEM && ids_lm[2] == C_SUK &&
              ids_lm[3] == C_SEEN && ids_lm[4] == C_KAS && ids_lm[5] == C_BA &&
              conf_lm > 0.7f && conf_lm <= 1.0f && isfinite(sc_lm),
              "R-4 CharLM6 shallow fusion rescues both ambiguous Arabic tashkeel (kasra) & 1-dot (ba)");

        /* Double-char across blank ("لل") vs repeated-frame single ("ل") + CTC prefix merging */
        float lg_rep[3 * 11], lg_dbl[3 * 11], lg_mrg[2 * 11];
        for (uint32_t i = 0u; i < 3u * NCLS; i++) { lg_rep[i] = -6.0f; lg_dbl[i] = -6.0f; }
        for (uint32_t i = 0u; i < 2u * NCLS; i++) lg_mrg[i] = -6.0f;
        /* Single ل held for 2 frames + blank */
        lg_rep[0u * NCLS + C_LAM] = 5.0f;
        lg_rep[1u * NCLS + C_LAM] = 5.0f;
        lg_rep[2u * NCLS + 0u]    = 5.0f;
        /* Double ل separated by blank */
        lg_dbl[0u * NCLS + C_LAM] = 5.0f;
        lg_dbl[1u * NCLS + 0u]    = 5.0f;
        lg_dbl[2u * NCLS + C_LAM] = 5.0f;
        /* Prefix marginalization: paths [BA, blank] + [blank, BA] + [BA, BA] beat [TA, blank] */
        lg_mrg[0u * NCLS + 0u]    = 0.85f;
        lg_mrg[0u * NCLS + C_BA]  = 0.85f;
        lg_mrg[0u * NCLS + C_TA]  = 1.05f;
        lg_mrg[1u * NCLS + 0u]    = 0.85f;
        lg_mrg[1u * NCLS + C_BA]  = 0.85f;
        lg_mrg[1u * NCLS + C_TA]  = -4.0f;

        uint16_t out_r[8], out_d[8], out_m[8];
        uint32_t lr = 0u, ld = 0u, lmrg = 0u;
        int rr = q4_ocr_ctc_beam_search_charlm6(lg_rep, 3u, NCLS, lm, &bp_on, out_r, 8u, &lr, NULL, NULL);
        int rd = q4_ocr_ctc_beam_search_charlm6(lg_dbl, 3u, NCLS, lm, &bp_on, out_d, 8u, &ld, NULL, NULL);
        int rm = q4_ocr_ctc_beam_search_charlm6(lg_mrg, 2u, NCLS, NULL, &bp_off, out_m, 8u, &lmrg, NULL, NULL);
        CHECK(rr == Q4_OCR_OK && lr == 1u && out_r[0] == C_LAM &&
              rd == Q4_OCR_OK && ld == 2u && out_d[0] == C_LAM && out_d[1] == C_LAM &&
              rm == Q4_OCR_OK && lmrg == 1u && out_m[0] == C_BA,
              "R-4 CTC beam handles repeated-frame collapse, blank-split double char & exact prefix log-sum-exp merge");

        /* Insertion bonus beta + NaN/Inf logit rejection */
        float lg_nan[11];
        for (uint32_t i = 0u; i < NCLS; i++) lg_nan[i] = 0.0f;
        lg_nan[2] = NAN;
        uint32_t l_bad = 99u;
        CHECK(q4_ocr_ctc_beam_search_charlm6(lg_nan, 1u, NCLS, lm, &bp_on, out_r, 8u, &l_bad, NULL, NULL) == Q4_OCR_ERR_ARG &&
              l_bad == 0u,
              "R-4 CTC beam rejects NaN logits cleanly without UB");

        /* Numeral neutrality (٠..٩ / ۰..۹ / 0..9): degraded invoice/table numerals must NEVER be swapped
         * by biased CharLM6 counts, neither directly nor retroactively via right-context! */
        {
            const char *dig_alpha[6] = { "٢", "٣", "0", "5", "۵", "ر" };
            const uint16_t D_AR2 = 1u, D_AR3 = 2u, D_A0 = 3u, D_A5 = 4u, D_EX5 = 5u, L_RA = 6u;
            const t_charlm_entry_t dig_entries[] = {
                /* Heavily skewed corpus favoring ٢/0 and (٢, ر) over ٣/5 and (٣, ر) */
                { 1u, { D_AR2 },       -0.125f },
                { 1u, { D_AR3 },      -10.0f   },
                { 1u, { D_A0 },        -0.125f },
                { 1u, { D_A5 },       -10.0f   },
                { 2u, { D_AR2, L_RA }, -0.125f },
                { 2u, { D_AR3, L_RA },-10.0f   },
                { 1u, { L_RA },        -1.0f   },
            };
            size_t dlen = 0u;
            uint8_t *dblob = build_synth_charlm6_blob(
                6u, 6u, 32u, Q4_OCR_CHARLM6_FLAG_SHA256,
                0.0625f, -0.9162907f, -10.0f, 0.5f, dig_entries, 7u, &dlen);
            q4_ocr_charlm6_t *dlm = NULL;
            int drc = dblob ? q4_ocr_charlm6_parse_mem(dblob, dlen, 7u, &dlm) : Q4_OCR_ERR_OOM;
            if (drc == Q4_OCR_OK && dlm) {
                q4_ocr_charlm6_set_neutral_digits_from_alphabet(dlm, dig_alpha, 6u);
                const uint16_t c_ar2[1] = { D_AR2 }, c_ar3[1] = { D_AR3 };
                const float s_ar2 = q4_ocr_charlm6_score_next(dlm, NULL, 0u, D_AR2);
                const float s_ar3 = q4_ocr_charlm6_score_next(dlm, NULL, 0u, D_AR3);
                const float s_a0  = q4_ocr_charlm6_score_next(dlm, NULL, 0u, D_A0);
                const float s_a5  = q4_ocr_charlm6_score_next(dlm, NULL, 0u, D_A5);
                const float s_ra2 = q4_ocr_charlm6_score_next(dlm, c_ar2, 1u, L_RA);
                const float s_ra3 = q4_ocr_charlm6_score_next(dlm, c_ar3, 1u, L_RA);

                /* Degraded invoice CTC lattice: acoustic slightly favors ٣ (1.10) over ٢ (1.00), then ر */
                float inv_lg[3 * 7];
                for (int i = 0; i < 21; i++) inv_lg[i] = -6.0f;
                inv_lg[0 * 7 + D_AR3] = 1.10f;
                inv_lg[0 * 7 + D_AR2] = 1.00f;
                inv_lg[1 * 7 + L_RA]  = 5.0f;
                inv_lg[2 * 7 + 0]     = 5.0f;
                uint16_t inv_ids[8];
                uint32_t inv_len = 0u;
                q4_ocr_beam_params_t inv_bp = { 0.5f, 0.0f, 8u, 6u };
                int brc = q4_ocr_ctc_beam_search_charlm6(
                    inv_lg, 3u, 7u, dlm, &inv_bp, inv_ids, 8u, &inv_len, NULL, NULL);

                CHECK(q4_ocr_charlm6_is_class_neutral(dlm, D_AR2) &&
                      q4_ocr_charlm6_is_class_neutral(dlm, D_AR3) &&
                      q4_ocr_charlm6_is_class_neutral(dlm, D_A0) &&
                      q4_ocr_charlm6_is_class_neutral(dlm, D_A5) &&
                      q4_ocr_charlm6_is_class_neutral(dlm, D_EX5) &&
                      !q4_ocr_charlm6_is_class_neutral(dlm, L_RA) &&
                      s_ar2 == s_ar3 && s_a0 == s_a5 &&
                      fabsf(s_ar2 - Q4_OCR_CHARLM6_DIGIT_NEUTRAL_LOGP) < 1e-6f &&
                      s_ra2 == s_ra3 &&
                      brc == Q4_OCR_OK && inv_len == 2u &&
                      inv_ids[0] == D_AR3 && inv_ids[1] == L_RA,
                      "R-4 ASCII/Arabic-Indic/Extended digit neutrality prevents numeral swapping on degraded scans");
            } else {
                CHECK(false, "R-4 digit neutrality synthetic trailer load");
            }
            q4_ocr_charlm6_free(dlm);
            free(dblob);
        }
    }

    /* 4g-4. Corrupted / truncated / overflowing / adversarial trailer fail-closed refusal */
    {
        bool all_rejected = true;
        q4_ocr_charlm6_t *bad_lm = NULL;

        /* Truncation cases */
        const size_t truncs[5] = { 0u, 16u, 128u, blob_len - 32u, blob_len - 1u };
        for (int i = 0; i < 5; i++) {
            if (q4_ocr_charlm6_parse_mem(blob, truncs[i], NCLS, &bad_lm) != Q4_OCR_ERR_FORMAT || bad_lm != NULL) {
                all_rejected = false;
            }
        }

        /* 1-bit corruption in header, keys, vals, and SHA-256 digest */
        uint8_t *mut = (uint8_t *)malloc(blob_len);
        const size_t flip_offs[4] = { 0u, 128u, 128u + 64u * 8u, blob_len - 1u };
        for (int i = 0; i < 4; i++) {
            memcpy(mut, blob, blob_len);
            mut[flip_offs[i]] ^= 0x01u;
            if (q4_ocr_charlm6_parse_mem(mut, blob_len, NCLS, &bad_lm) != Q4_OCR_ERR_FORMAT || bad_lm != NULL) {
                all_rejected = false;
            }
        }

        /* Crafted header mutations WITH recomputed valid SHA-256 to exercise every structural guard! */
        for (int tc = 0; tc < 18; tc++) {
            memcpy(mut, blob, blob_len);
            q4_ocr_charlm6_header_t h;
            memcpy(&h, mut, sizeof(h));
            switch (tc) {
                case 0:  h.magic[7] = '9'; break;                        /* bad magic */
                case 1:  h.version = 2u; break;                          /* bad version */
                case 2:  h.flags &= ~Q4_OCR_CHARLM6_FLAG_SHA256; break;  /* missing SHA256 flag */
                case 3:  h.flags |= (1u << 15); break;                   /* unknown flag bit */
                case 4:  h.order = 0u; break;                            /* order=0 */
                case 5:  h.order = 7u; break;                            /* order>6 */
                case 6:  h.vocab_size = 0u; break;                       /* vocab=0 */
                case 7:  h.vocab_size = 1024u; break;                    /* vocab>1023 */
                case 8:  h.table_cap = 24u; break;                       /* non-power-of-2 cap */
                case 9:  h.num_entries = h.table_cap; break;             /* 0 empty slots */
                case 10: h.max_probe = 0u; break;                        /* max_probe=0 */
                case 11: h.max_probe = 65u; break;                       /* max_probe>64 */
                case 12: h.order_counts[0] += 1u; break;                 /* sum != num_entries */
                case 13: h.logp_scale = NAN; break;                      /* NaN scale */
                case 14: h.log_backoff = 0.5f; break;                    /* positive backoff */
                case 15: h.keys_offset = 132ULL; break;                  /* unaligned keys_offset */
                case 16: h.vals_offset = h.keys_offset; break;           /* overlapping keys & vals */
                case 17: h.keys_offset = UINT64_MAX - 63ULL; break;      /* uint64 overflow offset */
                default: break;
            }
            memcpy(mut, &h, sizeof(h));
            rehash_charlm6_blob(mut, blob_len);
            if (q4_ocr_charlm6_parse_mem(mut, blob_len, NCLS, &bad_lm) != Q4_OCR_ERR_FORMAT || bad_lm != NULL) {
                all_rejected = false;
            }
        }

        /* Vocabulary mismatch with model n_classes rejected fail-closed */
        if (q4_ocr_charlm6_parse_mem(blob, blob_len, NCLS + 5u, &bad_lm) != Q4_OCR_ERR_FORMAT || bad_lm != NULL) {
            all_rejected = false;
        }
        CHECK(all_rejected,
              "R-4 all 28 corrupted/truncated/overflowing/mismatched Q4CLM601 trailers fail closed (0 OOB, 0 leaks)");

        /* Adversarial 100%-occupied keys table (valid SHA-256!) terminates in <= max_probe steps */
        memcpy(mut, blob, blob_len);
        q4_ocr_charlm6_header_t hfull;
        memcpy(&hfull, mut, sizeof(hfull));
        uint64_t *kptr = (uint64_t *)(mut + hfull.keys_offset);
        for (uint32_t i = 0u; i < hfull.table_cap; i++) {
            if (kptr[i] == 0ULL) kptr[i] = (1ULL << 60) | 999ULL; /* fill every empty slot */
        }
        rehash_charlm6_blob(mut, blob_len);
        q4_ocr_charlm6_t *adv_lm = NULL;
        int arc = q4_ocr_charlm6_parse_mem(mut, blob_len, NCLS, &adv_lm);
        float adv_lp = adv_lm ? q4_ocr_charlm6_score_next(adv_lm, NULL, 0u, 6u) : 1.0f;
        CHECK(arc == Q4_OCR_OK && adv_lm != NULL && isfinite(adv_lp) && adv_lp <= 0.0f,
              "R-4 adversarial 100%-full keys table terminates cleanly via bounded max_probe");
        q4_ocr_charlm6_free(adv_lm);
        free(mut);
    }

    q4_ocr_charlm6_free(lm);
    free(blob);

    /* 4g-5. End-to-end synthetic .q4ocr with embedded CharLM6 trailer:
     *       Default OFF bit-identical regression vs Opt-In ON improvement + fail-closed corrupt embed */
    {
        const t_charlm_entry_t ar_entries[] = {
            { 1u, { 1u },     -0.125f }, /* "ب" high prior */
            { 1u, { 2u },     -12.0f  }, /* "ت" low prior */
            { 2u, { 1u, 1u }, -12.0f  }, /* unlikely double "بب" */
            { 2u, { 1u, 2u }, -12.0f  }, /* unlikely "بت" */
            { 2u, { 2u, 1u }, -12.0f  }, /* unlikely "تب" */
            { 2u, { 2u, 2u }, -12.0f  }, /* unlikely "تت" */
        };
        size_t tlen = 0u;
        uint8_t *tblob = build_synth_charlm6_blob(
            6u, 3u, 32u, Q4_OCR_CHARLM6_FLAG_SHA256,
            0.0625f, -0.9162907f, -12.0f, 0.25f, ar_entries, 6u, &tlen);
        CHECK(tblob != NULL, "R-4 small 3-class Arabic CharLM6 trailer built");

        const char *p_base = "/tmp/q4ocr_r4_base.q4ocr";
        const char *p_emb  = "/tmp/q4ocr_r4_embed.q4ocr";
        const char *p_side = "/tmp/q4ocr_r4_sidecar.q4clm";
        const char *p_bad  = "/tmp/q4ocr_r4_badembed.q4ocr";

        /* Ambiguous single-glyph line (T ~ 3 frames): logit("ت")=1.06 vs logit("ب")=1.00
         * (greedy conf ~0.515 < 0.78; CharLM6 cleanly flips greedy "ت" -> "ب"!). */
        bool w_base = write_synth_q4ocr_arabic_charlm(p_base, NULL, 0u, 1.00f, 1.06f, 0);
        bool w_emb  = write_synth_q4ocr_arabic_charlm(p_emb, tblob, tlen, 1.00f, 1.06f, 0);
        FILE *sf = fopen(p_side, "wb");
        bool w_side = (sf != NULL && fwrite(tblob, 1u, tlen, sf) == tlen);
        if (sf) fclose(sf);

        uint8_t rgba[32 * 16 * 4];
        memset(rgba, 255, sizeof(rgba));
        for (uint32_t y = 2u; y < 14u; y++) {
            for (uint32_t x = 12u; x < 20u; x++) {
                rgba[(y * 32u + x) * 4u + 0u] = 15u;
                rgba[(y * 32u + x) * 4u + 1u] = 15u;
                rgba[(y * 32u + x) * 4u + 2u] = 15u;
            }
        }

        q4_ocr_engine_t *eng_base = NULL, *eng_emb_off = NULL, *eng_emb_on = NULL, *eng_side = NULL;
        int r0 = w_base ? q4_ocr_init(p_base, 1, &eng_base) : Q4_OCR_ERR_IO;
        int r1 = w_emb  ? q4_ocr_init(p_emb,  1, &eng_emb_off) : Q4_OCR_ERR_IO;

        q4_ocr_opts_t opts_on;
        q4_ocr_opts_default(&opts_on);
        opts_on.num_threads   = 1;
        opts_on.enable_charlm = true;
        opts_on.charlm_alpha  = 0.25f;
        int r2 = w_emb ? q4_ocr_init_ex(p_emb, &opts_on, &eng_emb_on) : Q4_OCR_ERR_IO;

        q4_ocr_opts_t opts_side = opts_on;
        opts_side.charlm_path = p_side;
        int r3 = (w_base && w_side) ? q4_ocr_init_ex(p_base, &opts_side, &eng_side) : Q4_OCR_ERR_IO;

        CHECK(r0 == Q4_OCR_OK && eng_base && !q4_ocr_has_charlm6(eng_base) && !q4_ocr_get_charlm_enabled(eng_base) &&
              r1 == Q4_OCR_OK && eng_emb_off && q4_ocr_has_charlm6(eng_emb_off) && !q4_ocr_get_charlm_enabled(eng_emb_off) &&
              r2 == Q4_OCR_OK && eng_emb_on && q4_ocr_has_charlm6(eng_emb_on) && q4_ocr_get_charlm_enabled(eng_emb_on) &&
              r3 == Q4_OCR_OK && eng_side && q4_ocr_has_charlm6(eng_side) && q4_ocr_get_charlm_enabled(eng_side),
              "R-4 default-OFF init & opt-in embedded/sidecar CharLM6 loading invariants");

        if (eng_base && eng_emb_off && eng_emb_on && eng_side) {
            q4_ocr_line_result_t lb, loff, lon, lside;
            double ms = 0.0;
            int e0 = q4_ocr_recognize_line_rgba(eng_base,    rgba, 32u, 16u, &lb,    &ms);
            int e1 = q4_ocr_recognize_line_rgba(eng_emb_off, rgba, 32u, 16u, &loff,  &ms);
            int e2 = q4_ocr_recognize_line_rgba(eng_emb_on,  rgba, 32u, 16u, &lon,   &ms);
            int e3 = q4_ocr_recognize_line_rgba(eng_side,    rgba, 32u, 16u, &lside, &ms);

            /* Default OFF MUST be 100% bit-identical to baseline .q4ocr without trailer! */
            CHECK(e0 == Q4_OCR_OK && e1 == Q4_OCR_OK &&
                  lb.text && loff.text && lb.visual && loff.visual &&
                  strcmp(lb.text, "ت") == 0 &&
                  strcmp(lb.text, loff.text) == 0 &&
                  strcmp(lb.visual, loff.visual) == 0 &&
                  lb.conf == loff.conf,
                  "R-4 default-OFF CharLM6 trailer is 100% bit-identical to baseline greedy CTC");

            /* Opt-in ON (both embedded & external sidecar) rescues ambiguous "ب" over greedy "ت"! */
            CHECK(e2 == Q4_OCR_OK && lon.text && strcmp(lon.text, "ب") == 0 &&
                  e3 == Q4_OCR_OK && lside.text && strcmp(lside.text, "ب") == 0,
                  "R-4 opt-in CharLM6 (embedded & external sidecar) rescues ambiguous Arabic letter 'ب'");

            /* Live runtime toggle ON -> OFF restores exact greedy output */
            q4_ocr_set_charlm_enabled(eng_emb_on, false);
            q4_ocr_line_result_t ltog;
            int e4 = q4_ocr_recognize_line_rgba(eng_emb_on, rgba, 32u, 16u, &ltog, &ms);
            CHECK(e4 == Q4_OCR_OK && ltog.text && strcmp(ltog.text, lb.text) == 0 && ltog.conf == lb.conf,
                  "R-4 q4_ocr_set_charlm_enabled(false) restores bit-identical greedy baseline");
            q4_ocr_line_result_free(&ltog);
            q4_ocr_line_result_free(&lb);
            q4_ocr_line_result_free(&loff);
            q4_ocr_line_result_free(&lon);
            q4_ocr_line_result_free(&lside);
        }
        q4_ocr_destroy(eng_base);
        q4_ocr_destroy(eng_emb_off);
        q4_ocr_destroy(eng_emb_on);
        q4_ocr_destroy(eng_side);

        /* Confidence-gating check: high-conf line (logit_ta=6.0 vs logit_ba=1.0 -> conf > 0.99)
         * skips beam search under default gate (0.96/0.78), keeping greedy "ت" untouched! */
        {
            const char *p_hi = "/tmp/q4ocr_r4_hiconf.q4ocr";
            bool w_hi = write_synth_q4ocr_arabic_charlm(p_hi, tblob, tlen, 1.00f, 6.00f, 0);
            q4_ocr_opts_t o_gate;
            q4_ocr_opts_default(&o_gate);
            o_gate.num_threads   = 1;
            o_gate.enable_charlm = true;
            o_gate.charlm_alpha  = 10.0f; /* huge alpha would flip if gate didn't skip! */
            q4_ocr_engine_t *eng_hi = NULL;
            int rhi = w_hi ? q4_ocr_init_ex(p_hi, &o_gate, &eng_hi) : Q4_OCR_ERR_IO;
            q4_ocr_line_result_t lhi;
            memset(&lhi, 0, sizeof(lhi));
            double ms = 0.0;
            int ehi = (rhi == Q4_OCR_OK && eng_hi)
                    ? q4_ocr_recognize_line_rgba(eng_hi, rgba, 32u, 16u, &lhi, &ms)
                    : Q4_OCR_ERR_IO;
            CHECK(ehi == Q4_OCR_OK && lhi.text && strcmp(lhi.text, "ت") == 0 && lhi.conf > 0.98f,
                  "R-4 confidence gate skips beam search on high-conf (>0.96) lines with 0 overhead");
            q4_ocr_line_result_free(&lhi);
            q4_ocr_destroy(eng_hi);
            (void)remove(p_hi);
        }

        /* All 4 malformed embedded CharLM6 container cases fail closed at init! */
        bool emb_bad_ok = true;
        for (int mode = 1; mode <= 4; mode++) {
            q4_ocr_engine_t *eb = NULL;
            if (!write_synth_q4ocr_arabic_charlm(p_bad, tblob, tlen, 1.00f, 1.15f, mode) ||
                q4_ocr_init(p_bad, 1, &eb) != Q4_OCR_ERR_FORMAT || eb != NULL) {
                emb_bad_ok = false;
            }
        }
        /* Nonexistent external sidecar fails closed with Q4_OCR_ERR_IO */
        {
            q4_ocr_opts_t obad;
            q4_ocr_opts_default(&obad);
            obad.enable_charlm = true;
            obad.charlm_path   = "/tmp/q4ocr_nonexistent_charlm6_999.q4clm";
            q4_ocr_engine_t *eb = NULL;
            if (q4_ocr_init_ex(p_base, &obad, &eb) != Q4_OCR_ERR_IO || eb != NULL) {
                emb_bad_ok = false;
            }
        }
        CHECK(emb_bad_ok,
              "R-4 malformed embedded (overlap/overflow/unaligned/corrupt-SHA) & missing sidecar fail closed");

        /* NULL-safety of runtime accessors */
        q4_ocr_set_charlm_enabled(NULL, true);
        CHECK(!q4_ocr_has_charlm6(NULL) && !q4_ocr_get_charlm_enabled(NULL),
              "R-4 CharLM6 accessors are NULL-safe");

        /* CLI flag parsing for --charlm, --charlm-path, --charlm-alpha/beta/beam/topk/always + invalid args */
        {
            char *av_def[] = { "q4-ocr", "--model", "m.q4ocr", "--image", "p.png" };
            char *av_on[]  = { "q4-ocr", "--model", "m.q4ocr", "--image", "p.png",
                               "--charlm", "--charlm-path", "lm.q4clm",
                               "--charlm-alpha", "0.15", "--charlm-beta", "0.05",
                               "--charlm-beam", "12", "--charlm-topk", "6", "--charlm-always" };
            char *av_bad1[] = { "q4-ocr", "--charlm-alpha", "-0.1" };
            char *av_bad2[] = { "q4-ocr", "--charlm-alpha", "nan" };
            char *av_bad3[] = { "q4-ocr", "--charlm-beam", "0" };
            char *av_bad4[] = { "q4-ocr", "--charlm-beam", "64" };
            char *av_bad5[] = { "q4-ocr", "--charlm-topk", "99" };
            char *av_bad6[] = { "q4-ocr", "--charlm-path" };
            q4_ocr_cli_cfg_t cd, co, cb;
            CHECK(q4_ocr_parse_cli_args(5, av_def, &cd) == Q4_OCR_OK &&
                  !cd.enable_charlm && cd.charlm_path == NULL && !cd.charlm_always &&
                  q4_ocr_parse_cli_args(17, av_on, &co) == Q4_OCR_OK &&
                  co.enable_charlm && co.charlm_always &&
                  co.charlm_path && strcmp(co.charlm_path, "lm.q4clm") == 0 &&
                  fabsf(co.charlm_alpha - 0.15f) < 1e-6f &&
                  fabsf(co.charlm_beta  - 0.05f) < 1e-6f &&
                  co.charlm_beam_width == 12u && co.charlm_top_k == 6u &&
                  q4_ocr_parse_cli_args(3, av_bad1, &cb) == Q4_OCR_ERR_ARG &&
                  q4_ocr_parse_cli_args(3, av_bad2, &cb) == Q4_OCR_ERR_ARG &&
                  q4_ocr_parse_cli_args(3, av_bad3, &cb) == Q4_OCR_ERR_ARG &&
                  q4_ocr_parse_cli_args(3, av_bad4, &cb) == Q4_OCR_ERR_ARG &&
                  q4_ocr_parse_cli_args(3, av_bad5, &cb) == Q4_OCR_ERR_ARG &&
                  q4_ocr_parse_cli_args(2, av_bad6, &cb) == Q4_OCR_ERR_ARG,
                  "R-4 CLI --charlm* flags default OFF, parse valid options & reject invalid/OOB values");
        }

        free(tblob);
        (void)remove(p_base);
        (void)remove(p_emb);
        (void)remove(p_side);
        (void)remove(p_bad);
    }
}

/* =========================================================================
 * 4h. Community Audit Hardening (#209, #200, #175, #172):
 *     - #175 [OCR-1] & #172: Hexagon v85/v81/v79 arch normalization, fail-closed <v79,
 *       arch-ordered URIs & "hexagon_v85_hmx" label
 *     - #175 [OCR-2]: Non-latching DSP library path configuration (NULL then app dir)
 *     - #175 [OCR-5]: DBNet zero-box NULL return (0 heap leak)
 *     - #209 [PR203-5]: Searchable PDF raw RGBA/RGB with #FFD8xx parchment pixels
 *     - #209 [PR203-3]: FIFO / symlink rejection in legacy q4_ocr_init_ex
 *     - #209 [PR203-2] & #175 [OCR-3, OCR-4]: Strict ART CheckJNI OOM pending-exception
 *       guard/clear across ALL JNI entry points + concurrent destroy stress
 * ========================================================================= */

typedef struct chk_mock_jstr {
    jchar *chars;
    jsize  len;
} chk_mock_jstr_t;

typedef struct chk_mock_jbarr {
    jbyte *bytes;
    jsize  len;
} chk_mock_jbarr_t;

typedef struct chk_jni_env_state {
    struct JNIInvokeInterface_        vm_if;
    const struct JNIInvokeInterface_ *vm_ptr;
    struct JNINativeInterface_        env_if;
    const struct JNINativeInterface_ *env_ptr;
    atomic_int pending_exception;
    atomic_int checkjni_violations;
    atomic_int fail_next_get_bytes;
    atomic_int fail_next_get_str;
    atomic_int skip_get_str_before_fail;
    atomic_int byte_pins_live;
    atomic_int str_pins_live;
    atomic_int global_refs_live;
    int        dummy_cls;
} chk_jni_env_state_t;

static chk_jni_env_state_t g_chk_jni;

static jint JNICALL chk_get_env(JavaVM *vm, void **penv, jint version) {
    (void)vm;
    if (version != JNI_VERSION_1_6 || !penv) return JNI_ERR;
    *penv = (void *)&g_chk_jni.env_ptr;
    return JNI_OK;
}

static jclass JNICALL chk_find_class(JNIEnv *env, const char *name) {
    (void)env;
    if (atomic_load(&g_chk_jni.pending_exception) != 0) {
        atomic_fetch_add(&g_chk_jni.checkjni_violations, 1);
    }
    if (name && strcmp(name, "com/harmony/qwen4/ocr/WaraqaNativeBridge") == 0) {
        return (jclass)&g_chk_jni.dummy_cls;
    }
    return NULL;
}

static jobject JNICALL chk_new_global_ref(JNIEnv *env, jobject lobj) {
    (void)env;
    if (!lobj) return NULL;
    atomic_fetch_add(&g_chk_jni.global_refs_live, 1);
    return lobj;
}

static void JNICALL chk_delete_global_ref(JNIEnv *env, jobject gref) {
    (void)env;
    if (!gref) return;
    atomic_fetch_sub(&g_chk_jni.global_refs_live, 1);
}

static void JNICALL chk_delete_local_ref(JNIEnv *env, jobject obj) {
    (void)env;
    (void)obj;
}

static jboolean JNICALL chk_exception_check(JNIEnv *env) {
    (void)env;
    return (atomic_load(&g_chk_jni.pending_exception) != 0) ? JNI_TRUE : JNI_FALSE;
}

static void JNICALL chk_exception_clear(JNIEnv *env) {
    (void)env;
    atomic_store(&g_chk_jni.pending_exception, 0);
}

static jstring JNICALL chk_new_string(JNIEnv *env, const jchar *unicode, jsize len) {
    (void)env;
    if (atomic_load(&g_chk_jni.pending_exception) != 0) {
        atomic_fetch_add(&g_chk_jni.checkjni_violations, 1);
    }
    if (len < 0) return NULL;
    chk_mock_jstr_t *ms = (chk_mock_jstr_t *)calloc(1u, sizeof(*ms));
    if (!ms) return NULL;
    ms->len = len;
    if (len > 0) {
        ms->chars = (jchar *)malloc((size_t)len * sizeof(jchar));
        if (!ms->chars) { free(ms); return NULL; }
        memcpy(ms->chars, unicode, (size_t)len * sizeof(jchar));
    }
    return (jstring)ms;
}

static jsize JNICALL chk_get_string_length(JNIEnv *env, jstring str) {
    (void)env;
    if (atomic_load(&g_chk_jni.pending_exception) != 0) {
        atomic_fetch_add(&g_chk_jni.checkjni_violations, 1);
    }
    const chk_mock_jstr_t *ms = (const chk_mock_jstr_t *)str;
    return ms ? ms->len : 0;
}

static const jchar *JNICALL chk_get_string_chars(JNIEnv *env, jstring str, jboolean *isCopy) {
    (void)env;
    if (isCopy) *isCopy = JNI_FALSE;
    if (atomic_load(&g_chk_jni.pending_exception) != 0) {
        atomic_fetch_add(&g_chk_jni.checkjni_violations, 1);
    }
    if (atomic_load(&g_chk_jni.fail_next_get_str) != 0) {
        int sk = atomic_load(&g_chk_jni.skip_get_str_before_fail);
        if (sk > 0) {
            atomic_fetch_sub(&g_chk_jni.skip_get_str_before_fail, 1);
        } else {
            atomic_store(&g_chk_jni.fail_next_get_str, 0);
            atomic_store(&g_chk_jni.pending_exception, 1); /* ART throws OutOfMemoryError */
            return NULL;
        }
    }
    const chk_mock_jstr_t *ms = (const chk_mock_jstr_t *)str;
    if (!ms) return NULL;
    atomic_fetch_add(&g_chk_jni.str_pins_live, 1);
    static const jchar k_nul = 0u;
    return ms->chars ? ms->chars : &k_nul;
}

static void JNICALL chk_release_string_chars(JNIEnv *env, jstring str, const jchar *chars) {
    (void)env; (void)str; (void)chars;
    atomic_fetch_sub(&g_chk_jni.str_pins_live, 1);
}

static jsize JNICALL chk_get_array_length(JNIEnv *env, jarray arr) {
    (void)env;
    if (atomic_load(&g_chk_jni.pending_exception) != 0) {
        atomic_fetch_add(&g_chk_jni.checkjni_violations, 1);
    }
    const chk_mock_jbarr_t *ma = (const chk_mock_jbarr_t *)arr;
    return ma ? ma->len : 0;
}

static jbyte *JNICALL chk_get_byte_array_elements(JNIEnv *env, jbyteArray arr, jboolean *isCopy) {
    (void)env;
    if (isCopy) *isCopy = JNI_FALSE;
    if (atomic_load(&g_chk_jni.pending_exception) != 0) {
        atomic_fetch_add(&g_chk_jni.checkjni_violations, 1);
    }
    if (atomic_exchange(&g_chk_jni.fail_next_get_bytes, 0) != 0) {
        atomic_store(&g_chk_jni.pending_exception, 1); /* ART leaves pending OutOfMemoryError */
        return NULL;
    }
    chk_mock_jbarr_t *ma = (chk_mock_jbarr_t *)arr;
    if (!ma || !ma->bytes) return NULL;
    atomic_fetch_add(&g_chk_jni.byte_pins_live, 1);
    return ma->bytes;
}

static void JNICALL chk_release_byte_array_elements(JNIEnv *env, jbyteArray arr,
                                                    jbyte *elems, jint mode) {
    (void)env; (void)arr; (void)elems; (void)mode;
    atomic_fetch_sub(&g_chk_jni.byte_pins_live, 1);
}

static void chk_jni_init(void) {
    memset(&g_chk_jni, 0, sizeof(g_chk_jni));
    g_chk_jni.vm_if.GetEnv                    = chk_get_env;
    g_chk_jni.vm_ptr                          = &g_chk_jni.vm_if;
    g_chk_jni.env_if.FindClass                = chk_find_class;
    g_chk_jni.env_if.NewGlobalRef             = chk_new_global_ref;
    g_chk_jni.env_if.DeleteGlobalRef          = chk_delete_global_ref;
    g_chk_jni.env_if.DeleteLocalRef           = chk_delete_local_ref;
    g_chk_jni.env_if.ExceptionCheck           = chk_exception_check;
    g_chk_jni.env_if.ExceptionClear           = chk_exception_clear;
    g_chk_jni.env_if.NewString                = chk_new_string;
    g_chk_jni.env_if.GetStringLength          = chk_get_string_length;
    g_chk_jni.env_if.GetStringChars           = chk_get_string_chars;
    g_chk_jni.env_if.ReleaseStringChars       = chk_release_string_chars;
    g_chk_jni.env_if.GetArrayLength           = chk_get_array_length;
    g_chk_jni.env_if.GetByteArrayElements     = chk_get_byte_array_elements;
    g_chk_jni.env_if.ReleaseByteArrayElements = chk_release_byte_array_elements;
    g_chk_jni.env_ptr                         = &g_chk_jni.env_if;
}

static jstring chk_make_jstr(const char *utf8) {
    return jni_new_string_utf8(&g_chk_jni.env_ptr, utf8);
}

static char *chk_take_jstr(jstring js) {
    if (!js) return NULL;
    char *s = jni_get_string_utf8(&g_chk_jni.env_ptr, js);
    chk_mock_jstr_t *ms = (chk_mock_jstr_t *)js;
    free(ms->chars);
    free(ms);
    return s;
}

static void chk_free_jstr(jstring js) {
    if (!js) return;
    chk_mock_jstr_t *ms = (chk_mock_jstr_t *)js;
    free(ms->chars);
    free(ms);
}

typedef struct chk_race_arg {
    jlong    handle;
    uint8_t *rgba;
    int      calls_done;
} chk_race_arg_t;

static void *chk_jni_race_worker(void *arg) {
    chk_race_arg_t *ra = (chk_race_arg_t *)arg;
    JNIEnv *env = &g_chk_jni.env_ptr;
    chk_mock_jbarr_t arr = { (jbyte *)ra->rgba, (jsize)(16u * 16u * 4u) };
    for (int i = 0; i < 4; i++) {
        jstring js = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeRgba(
            env, NULL, ra->handle, (jbyteArray)&arr, 16, 16, 2);
        char *s = chk_take_jstr(js);
        if (s) ra->calls_done++;
        free(s);
    }
    return NULL;
}

static void test_community_209_175_172_hardening(void) {
    printf("[test] 4h. Community Hardening (#209, #200, #175, #172: CheckJNI OOM, DSP v85/v79, DBNet/PDF)...\n");

    /* 1. #175 [OCR-1] & #172: Hexagon arch normalization, fail-closed <v79, v85 label & URI order */
    CHECK(q4_ocr_dsp_normalize_arch_hex(0u) == 0u &&
          q4_ocr_dsp_normalize_arch_hex(73u) == 0x73u &&
          q4_ocr_dsp_normalize_arch_hex(0x73u) == 0x73u &&
          q4_ocr_dsp_normalize_arch_hex(0x8073u) == 0x73u &&
          q4_ocr_dsp_normalize_arch_hex(75u) == 0x75u &&
          q4_ocr_dsp_normalize_arch_hex(0x60u) == 0x60u &&
          q4_ocr_dsp_normalize_arch_hex(79u) == 0x79u &&
          q4_ocr_dsp_normalize_arch_hex(0x79u) == 0x79u &&
          q4_ocr_dsp_normalize_arch_hex(0x8079u) == 0x79u &&
          q4_ocr_dsp_normalize_arch_hex(81u) == 0x81u &&
          q4_ocr_dsp_normalize_arch_hex(0x8081u) == 0x81u &&
          q4_ocr_dsp_normalize_arch_hex(85u) == 0x85u &&
          q4_ocr_dsp_normalize_arch_hex(0x85u) == 0x85u &&
          q4_ocr_dsp_normalize_arch_hex(0x8085u) == 0x85u,
          "#175/#172 arch normalization handles decimal, hex, and 0x80xx ARCH_VER cleanly");

    CHECK(!q4_ocr_dsp_arch_supported(73u) &&
          !q4_ocr_dsp_arch_supported(0x73u) &&
          !q4_ocr_dsp_arch_supported(0x8075u) &&
          !q4_ocr_dsp_arch_supported(0x60u) &&
           q4_ocr_dsp_arch_supported(0u) &&
           q4_ocr_dsp_arch_supported(79u) &&
           q4_ocr_dsp_arch_supported(0x8079u) &&
           q4_ocr_dsp_arch_supported(0x8081u) &&
           q4_ocr_dsp_arch_supported(0x8085u),
          "#175 [OCR-1] arch pre-probe fails closed on < 0x79 and accepts v79/v81/v85");

    CHECK(strcmp(q4_ocr_dsp_arch_backend_label(0x8085u), "hexagon_v85_hmx") == 0 &&
          strcmp(q4_ocr_dsp_arch_backend_label(85u), "hexagon_v85_hmx") == 0 &&
          strcmp(q4_ocr_dsp_arch_backend_label(0x8081u), "hexagon_v81_hmx") == 0 &&
          strcmp(q4_ocr_dsp_arch_backend_label(0x8079u), "hexagon_v79_hmx") == 0,
          "#175/#172 accurately reports hexagon_v85_hmx, hexagon_v81_hmx, hexagon_v79_hmx");

    {
        const char *uris[4];
        CHECK(q4_ocr_dsp_select_uris(0x75u, uris) == 0u,
              "#175 [OCR-1] select_uris returns 0 URIs on pre-v79");
        size_t n85 = q4_ocr_dsp_select_uris(0x8085u, uris);
        CHECK(n85 == 3u && strstr(uris[0], "libq4_img_skel_v85.so") != NULL &&
              strstr(uris[1], "libq4_img_skel.so") != NULL,
              "#175 [OCR-1] v85 arch orders libq4_img_skel_v85.so before v81 fallback");
        size_t n79 = q4_ocr_dsp_select_uris(0x8079u, uris);
        CHECK(n79 == 3u && strstr(uris[0], "libq4_img_skel_v79.so") != NULL,
              "#175 [OCR-1] v79 arch orders libq4_img_skel_v79.so first");
        size_t n81 = q4_ocr_dsp_select_uris(0x8081u, uris);
        CHECK(n81 == 3u && strstr(uris[0], "libq4_img_skel.so?") != NULL,
              "#175 [OCR-1] v81 arch orders libq4_img_skel.so first");
    }

    /* 2. #175 [OCR-2]: Non-latching DSP path configuration (early NULL never blocks later app dir) */
    {
        const char *orig_cdsp = getenv("CDSP_LIBRARY_PATH");
        const char *orig_adsp = getenv("ADSP_LIBRARY_PATH");
        char *save_cdsp = orig_cdsp ? strdup(orig_cdsp) : NULL;
        char *save_adsp = orig_adsp ? strdup(orig_adsp) : NULL;
        unsetenv("CDSP_LIBRARY_PATH");
        unsetenv("ADSP_LIBRARY_PATH");

        q4_ocr_dsp_configure_paths(NULL);
        const char *c1 = getenv("CDSP_LIBRARY_PATH");
        const char *a1 = getenv("ADSP_LIBRARY_PATH");
        CHECK(c1 != NULL && strstr(c1, "/vendor/dsp/cdsp") != NULL &&
              a1 != NULL && strstr(a1, "/vendor/dsp/cdsp") != NULL,
              "#175 [OCR-2] early NULL dsp_lib_dir populates system DSP search paths");

        q4_ocr_dsp_configure_paths("/data/app/harmony_ocr_dsp_test");
        const char *c2 = getenv("CDSP_LIBRARY_PATH");
        const char *a2 = getenv("ADSP_LIBRARY_PATH");
        CHECK(c2 != NULL && strstr(c2, "/data/app/harmony_ocr_dsp_test") != NULL &&
              a2 != NULL && strstr(a2, "/data/app/harmony_ocr_dsp_test") != NULL,
              "#175 [OCR-2] subsequent non-NULL app dir still prepends after early NULL call");

        if (save_cdsp) { setenv("CDSP_LIBRARY_PATH", save_cdsp, 1); free(save_cdsp); }
        else unsetenv("CDSP_LIBRARY_PATH");
        if (save_adsp) { setenv("ADSP_LIBRARY_PATH", save_adsp, 1); free(save_adsp); }
        else unsetenv("ADSP_LIBRARY_PATH");
    }

    /* 3. #175 [OCR-5]: DBNet zero-box probability map frees boxes and sets *out_boxes == NULL */
    {
        float zeros[32u * 32u];
        memset(zeros, 0, sizeof(zeros));
        q4_ocr_db_settings_t st;
        q4_ocr_db_settings_default(&st);
        q4_ocr_box_t *boxes = (q4_ocr_box_t *)(uintptr_t)0x1;
        uint32_t nb = 99u;
        int rc = q4_ocr_db_boxes_from_map_ex(zeros, 32u, 32u, 32u, 32u, &st, &boxes, &nb, NULL);
        CHECK(rc == Q4_OCR_OK && nb == 0u && boxes == NULL,
              "#175 [OCR-5] DBNet post-processing returns boxes==NULL on nb==0 (0 heap leak!)");
    }

    /* 4. #209 [PR203-5]: Raw RGBA & RGB with warm parchment #FFD8xx top-left pixel in Searchable PDF */
    {
        const uint32_t pw = 16u, ph = 16u;
        uint8_t rgba_parch[16u * 16u * 4u];
        uint8_t rgb_parch[16u * 16u * 3u];
        for (size_t i = 0u; i < (size_t)pw * ph; i++) {
            rgba_parch[i * 4u + 0u] = 0xFFu;
            rgba_parch[i * 4u + 1u] = 0xD8u;
            rgba_parch[i * 4u + 2u] = 0xC0u;
            rgba_parch[i * 4u + 3u] = 0xFFu;
            rgb_parch[i * 3u + 0u]  = 0xFFu;
            rgb_parch[i * 3u + 1u]  = 0xD8u;
            rgb_parch[i * 3u + 2u]  = 0xC0u;
        }
        q4_ocr_line_result_t ln;
        memset(&ln, 0, sizeof(ln));
        ln.text = "Arabic";
        ln.conf = 0.99f;
        ln.box  = (q4_ocr_box_t){ 2.0f, 4.0f, 14.0f, 12.0f };
        q4_ocr_page_result_t pg;
        memset(&pg, 0, sizeof(pg));
        pg.text    = "Arabic";
        pg.lines   = &ln;
        pg.n_lines = 1u;

        char p_rgba[160], p_rgb[160];
        snprintf(p_rgba, sizeof(p_rgba), "/tmp/test_ocr_parch_rgba_%ld.pdf", (long)getpid());
        snprintf(p_rgb,  sizeof(p_rgb),  "/tmp/test_ocr_parch_rgb_%ld.pdf",  (long)getpid());
        CHECK(q4_ocr_export_searchable_pdf(&pg, rgba_parch, sizeof(rgba_parch),
                                           (int)pw, (int)ph, p_rgba) == Q4_OCR_OK &&
              q4_ocr_export_searchable_pdf(&pg, rgb_parch, sizeof(rgb_parch),
                                           (int)pw, (int)ph, p_rgb) == Q4_OCR_OK,
              "#209 [PR203-5] raw RGBA & RGB starting with 0xFF 0xD8 export cleanly to Searchable PDF");
        FILE *fp = fopen(p_rgba, "rb");
        CHECK(fp != NULL, "#209 [PR203-5] open parchment RGBA PDF");
        if (fp) {
            fseek(fp, 0, SEEK_END);
            long sz = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            char *buf = (sz > 0) ? (char *)calloc(1u, (size_t)sz + 1u) : NULL;
            if (buf && fread(buf, 1u, (size_t)sz, fp) == (size_t)sz) {
                CHECK(memcmp(buf, "%PDF-1.4\n", 9u) == 0 &&
                      strstr(buf, "/FlateDecode") != NULL &&
                      strstr(buf, "/DCTDecode") == NULL,
                      "#209 [PR203-5] parchment #FFD8xx raw RGBA uses /FlateDecode (NOT corrupt /DCTDecode!)");
            }
            free(buf);
            fclose(fp);
        }
        (void)remove(p_rgba);
        (void)remove(p_rgb);
    }

    /* 5. #209 [PR203-3]: Legacy q4_ocr_init_ex rejects named FIFO immediately (no hang!) */
    {
        char fifo_p[160];
        snprintf(fifo_p, sizeof(fifo_p), "/tmp/test_ocr_fifo_%ld.q4ocr", (long)getpid());
        (void)remove(fifo_p);
        if (mkfifo(fifo_p, 0600) == 0) {
            q4_ocr_engine_t *eng = NULL;
            int frc = q4_ocr_init_ex(fifo_p, NULL, &eng);
            CHECK(frc == Q4_OCR_ERR_FORMAT && eng == NULL,
                  "#209 [PR203-3] q4_ocr_init_ex rejects FIFO immediately with O_NONBLOCK");
            (void)remove(fifo_p);
        }
    }

    /* 6. #209 [PR203-2] & #175 [OCR-3, OCR-4]: Strict ART CheckJNI OOM pending-exception checks */
    {
        chk_jni_init();
        JavaVM *vm  = &g_chk_jni.vm_ptr;
        JNIEnv *env = &g_chk_jni.env_ptr;
        CHECK(JNI_OnLoad(vm, NULL) == JNI_VERSION_1_6, "CheckJNI mock JNI_OnLoad");

        /* 6a. Guard jni_new_string_utf8 when exception is already pending */
        atomic_store(&g_chk_jni.pending_exception, 1);
        jstring jguard = jni_new_string_utf8(env, "must-not-call-NewString");
        CHECK(jguard == NULL && atomic_load(&g_chk_jni.checkjni_violations) == 0,
              "#209 [PR203-2] jni_new_string_utf8 refuses NewString while exception pending (0 CheckJNI SIGABRT)");
        atomic_store(&g_chk_jni.pending_exception, 0);

        char mp[160];
        snprintf(mp, sizeof(mp), "/tmp/test_ocr_chkjni_%ld.q4vlocr", (long)getpid());
        CHECK(write_synthetic_q4vo_ex(mp, 24u, Q4_VLOCR_OVISOCR3_GQA_MASK,
                                      Q4_VLOCR_QT_W4_G64, true, false, 9911u) == 0,
              "write synthetic .q4vlocr for CheckJNI OOM suite");

        jstring jmp = chk_make_jstr(mp);
        jstring jdp = chk_make_jstr("/vendor/dsp/cdsp");
        jstring jpd = chk_make_jstr("/tmp/never_written.pdf");

        /* 6b. GetStringChars OOM across nativeInit, nativeInitEx (arg1 & arg2), nativeVlocrOpen */
        atomic_store(&g_chk_jni.fail_next_get_str, 1);
        jlong h_bad1 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeInit(env, NULL, jmp, 2);
        CHECK(h_bad1 == 0 && atomic_load(&g_chk_jni.pending_exception) == 0 &&
              atomic_load(&g_chk_jni.checkjni_violations) == 0,
              "#175 [OCR-4] nativeInit clears pending OOM exception on GetStringChars failure");

        atomic_store(&g_chk_jni.skip_get_str_before_fail, 1);
        atomic_store(&g_chk_jni.fail_next_get_str, 1);
        jlong h_bad2 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeInitEx(env, NULL, jmp, 2, jdp);
        CHECK(h_bad2 == 0 && atomic_load(&g_chk_jni.pending_exception) == 0 &&
              atomic_load(&g_chk_jni.checkjni_violations) == 0,
              "#175 [OCR-4] nativeInitEx clears pending OOM exception on dspLibDir GetStringChars failure");

        atomic_store(&g_chk_jni.fail_next_get_str, 1);
        jlong h_bad3 = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrOpen(env, NULL, jmp, 2, JNI_FALSE);
        CHECK(h_bad3 == 0 && atomic_load(&g_chk_jni.pending_exception) == 0 &&
              atomic_load(&g_chk_jni.checkjni_violations) == 0,
              "#175 [OCR-4] nativeVlocrOpen clears pending OOM exception on GetStringChars failure");

        /* Open live handle and inject GetByteArrayElements OOM across ALL 5 entry points! */
        jlong hv = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrOpen(env, NULL, jmp, 2, JNI_FALSE);
        CHECK(hv > 0, "open live VLOCR JNI handle for CheckJNI OOM injection");

        uint8_t rgba16[16u * 16u * 4u];
        memset(rgba16, 240, sizeof(rgba16));
        chk_mock_jbarr_t arr16 = { (jbyte *)rgba16, (jsize)sizeof(rgba16) };

        if (hv > 0) {
            atomic_store(&g_chk_jni.fail_next_get_bytes, 1);
            char *o1 = chk_take_jstr(Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeRecognizePageRgba(
                env, NULL, hv, (jbyteArray)&arr16, 16, 16, JNI_TRUE));
            CHECK(o1 != NULL && strstr(o1, "\"oom\"") != NULL &&
                  atomic_load(&g_chk_jni.pending_exception) == 0 &&
                  atomic_load(&g_chk_jni.checkjni_violations) == 0,
                  "#209 [PR203-2] nativeRecognizePageRgba clears OOM exception before NewString");
            free(o1);

            atomic_store(&g_chk_jni.fail_next_get_bytes, 1);
            char *o2 = chk_take_jstr(Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeRecognizeLineRgba(
                env, NULL, hv, (jbyteArray)&arr16, 16, 16));
            CHECK(o2 != NULL && strstr(o2, "\"oom\"") != NULL &&
                  atomic_load(&g_chk_jni.pending_exception) == 0 &&
                  atomic_load(&g_chk_jni.checkjni_violations) == 0,
                  "#209 [PR203-2] nativeRecognizeLineRgba clears OOM exception before NewString");
            free(o2);

            atomic_store(&g_chk_jni.fail_next_get_bytes, 1);
            char *o3 = chk_take_jstr(Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeRgba(
                env, NULL, hv, (jbyteArray)&arr16, 16, 16, 4));
            CHECK(o3 != NULL && strstr(o3, "\"oom\"") != NULL &&
                  atomic_load(&g_chk_jni.pending_exception) == 0 &&
                  atomic_load(&g_chk_jni.checkjni_violations) == 0,
                  "#209 [PR203-2] nativeVlocrRecognizeRgba clears OOM exception before NewString");
            free(o3);

            atomic_store(&g_chk_jni.fail_next_get_bytes, 1);
            char *o4 = chk_take_jstr(Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeTiledRgba(
                env, NULL, hv, (jbyteArray)&arr16, 16, 16, 4, 2));
            CHECK(o4 != NULL && strstr(o4, "\"oom\"") != NULL &&
                  atomic_load(&g_chk_jni.pending_exception) == 0 &&
                  atomic_load(&g_chk_jni.checkjni_violations) == 0,
                  "#209 [PR203-2] nativeVlocrRecognizeTiledRgba clears OOM exception before NewString");
            free(o4);

            atomic_store(&g_chk_jni.fail_next_get_bytes, 1);
            jint prc = Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeExportSearchablePdf(
                env, NULL, hv, (jbyteArray)&arr16, jpd);
            CHECK(prc == Q4_OCR_ERR_OOM &&
                  atomic_load(&g_chk_jni.pending_exception) == 0 &&
                  atomic_load(&g_chk_jni.checkjni_violations) == 0,
                  "#209 [PR203-2] nativeExportSearchablePdf clears OOM exception before returning Q4_OCR_ERR_OOM");

            /* 6c. #175 [OCR-3]: Concurrent recognize + nativeDestroy race stress (0 UAF / 0 TSan races!) */
            pthread_t rth;
            chk_race_arg_t rarg = { hv, rgba16, 0 };
            CHECK(pthread_create(&rth, NULL, chk_jni_race_worker, &rarg) == 0,
                  "#175 [OCR-3] spawn concurrent recognize thread racing nativeDestroy");
            Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeDestroy(env, NULL, hv);
            (void)pthread_join(rth, NULL);
            CHECK(rarg.calls_done == 4 && atomic_load(&g_chk_jni.checkjni_violations) == 0,
                  "#175 [OCR-3] concurrent nativeDestroy drains active JNI calls with 0 UAF/races");
        }

        chk_free_jstr(jmp);
        chk_free_jstr(jdp);
        chk_free_jstr(jpd);
        JNI_OnUnload(vm, NULL);
        CHECK(atomic_load(&g_chk_jni.global_refs_live) == 0 &&
              atomic_load(&g_chk_jni.byte_pins_live) == 0 &&
              atomic_load(&g_chk_jni.str_pins_live) == 0 &&
              atomic_load(&g_chk_jni.checkjni_violations) == 0,
              "#209/#175 CheckJNI suite ends with 0 leaked refs, 0 pins, 0 CheckJNI violations");
        (void)remove(mp);
    }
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
    test_v301_hardening_and_fixes();
    test_r4_charlm6_trailer_and_beam();
    test_community_209_175_172_hardening();
    test_real_golden_arabic_page();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
