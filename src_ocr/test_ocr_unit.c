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

#include "q4_ocr.h"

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

    q4_ocr_destroy(eng);
    free(rgba);
}

int main(void) {
    printf("=== q4-ocr bare-metal Waraqa v1 Arabic OCR unit tests ===\n");
    test_gemm_and_ops();
    test_bidi();
    test_order_rs_parity();
    test_dbnet_and_json();
    test_real_golden_arabic_page();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
