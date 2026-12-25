/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_audio_superstack.c — End-to-End Integration Suite for Harmony V8
 *                                 Merged Voice Superstack:
 *                                   1. Supertonic-3 (Q4AU v1 model_kind = 5, 44.1 kHz)
 *                                      Colab L4 Arabic Alif Wasla (U+0671 -> U+0627, 0 OOV)
 *                                   2. Unified q4_audio_engine_* auto-detection, 5-step
 *                                      default, 8-step Ultra Quality, style/lang routing
 *                                   3. 50 Hz streaming callback + instant mid-chunk barge-in
 *                                      abort (callback cancel & atomic abort)
 *                                   4. Smart Turn v3 (Q4ST v1) + Eager Full-Duplex Turn-Taking
 *                                      (EOT trigger -> eager Supertonic-3 Clause-1 hold ->
 *                                       resume-speech cancel with 0 leaked samples -> commit
 *                                       -> live Supertonic-3 streaming -> barge-in abort)
 *                                   5. Concurrent multi-threaded TSan + ASan/LSan/UBSan stress
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"
#include "q4_tts_supertonic3.h"
#include "q4_eager_duplex.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (cond) {                                                              \
            g_pass++;                                                            \
        } else {                                                                 \
            g_fail++;                                                            \
            fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __func__, __LINE__,       \
                    ##__VA_ARGS__);                                              \
        }                                                                        \
    } while (0)

static uint64_t rng_next(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ULL;
}

static float rng_sym(uint64_t *st, float scale) {
    float u = (float)((rng_next(st) >> 40) & 0xFFFFFFu) / 16777216.0f;
    return (u * 2.0f - 1.0f) * scale;
}

static size_t align64(size_t x) {
    return (x + 63u) & ~(size_t)63u;
}

static bool write_file_bytes(const char *path, const uint8_t *buf, size_t len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    bool ok = (fwrite(buf, 1u, len, fp) == len);
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static void gen_speech_10ms(int16_t *dst, size_t n, uint64_t offset, float amp) {
    for (size_t i = 0u; i < n; i++) {
        const double t = (double)(offset + i) / 16000.0;
        const double v = (double)amp * (0.50 * sin(2.0 * M_PI * 310.0 * t)
                                      + 0.30 * sin(2.0 * M_PI * 770.0 * t)
                                      + 0.15 * sin(2.0 * M_PI * 1490.0 * t)
                                      + 0.05 * sin(2.0 * M_PI * 2410.0 * t));
        long q = lrint(v * 32767.0);
        if (q >  32767L) q =  32767L;
        if (q < -32768L) q = -32768L;
        dst[i] = (int16_t)q;
    }
}

/* =========================================================================
 * 1. Synthetic Supertonic-3 (Q4AU v1 model_kind = 5) Pack Builder
 *    Explicitly maps U+0671 (Alif Wasla) -> -1 (OOV) matching real weights!
 * ========================================================================= */

typedef struct ss_tensor_s {
    char     name[64];
    uint32_t qtype;
    uint32_t n_dims;
    uint32_t dims[4];
    uint8_t *data;
    size_t   byte_size;
} ss_tensor_t;

typedef struct ss_builder_s {
    ss_tensor_t *items;
    uint32_t     count;
    uint32_t     cap;
} ss_builder_t;

static void ss_builder_free(ss_builder_t *b) {
    if (!b) return;
    for (uint32_t i = 0u; i < b->count; i++) free(b->items[i].data);
    free(b->items);
    memset(b, 0, sizeof(*b));
}

static bool ss_add_f32(ss_builder_t *b, const char *name,
                       uint32_t n_dims, uint32_t d0, uint32_t d1,
                       const float *vals_opt, uint64_t *seed, float scale, float offset) {
    if (b->count == b->cap) {
        uint32_t ncap = (b->cap == 0u) ? 256u : b->cap * 2u;
        ss_tensor_t *ni = (ss_tensor_t *)realloc(b->items, (size_t)ncap * sizeof(*ni));
        if (!ni) return false;
        b->items = ni;
        b->cap = ncap;
    }
    ss_tensor_t *t = &b->items[b->count++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->qtype   = Q4_AUD_QT_F32;
    t->n_dims  = n_dims;
    t->dims[0] = d0;
    t->dims[1] = (n_dims >= 2u) ? d1 : 0u;
    const size_t n = (size_t)d0 * ((n_dims >= 2u) ? (size_t)d1 : 1u);
    t->byte_size = n * sizeof(float);
    t->data = (uint8_t *)malloc(t->byte_size);
    if (!t->data) return false;
    float *fp = (float *)(void *)t->data;
    if (vals_opt) {
        memcpy(fp, vals_opt, t->byte_size);
    } else {
        for (size_t i = 0u; i < n; i++) fp[i] = offset + rng_sym(seed, scale);
    }
    return true;
}

static bool ss_add_q8(ss_builder_t *b, const char *name,
                      uint32_t rows, uint32_t cols, uint64_t *seed, float scale) {
    if (b->count == b->cap) {
        uint32_t ncap = (b->cap == 0u) ? 256u : b->cap * 2u;
        ss_tensor_t *ni = (ss_tensor_t *)realloc(b->items, (size_t)ncap * sizeof(*ni));
        if (!ni) return false;
        b->items = ni;
        b->cap = ncap;
    }
    ss_tensor_t *t = &b->items[b->count++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->qtype   = Q4_AUD_QT_Q8_0_G32;
    t->n_dims  = 2u;
    t->dims[0] = rows;
    t->dims[1] = cols;
    const size_t nb = ((size_t)cols + 31u) >> 5;
    const size_t rstride = nb * Q4_AUD_Q8_BLOCK_BYTES;
    t->byte_size = (size_t)rows * rstride;
    t->data = (uint8_t *)calloc(1u, t->byte_size);
    float *row_f = (float *)malloc((size_t)cols * sizeof(float));
    if (!t->data || !row_f) { free(row_f); return false; }
    for (uint32_t r = 0u; r < rows; r++) {
        for (uint32_t c = 0u; c < cols; c++) row_f[c] = rng_sym(seed, scale);
        q4_aud_quantize_q8_0(row_f, t->data + (size_t)r * rstride, cols);
    }
    free(row_f);
    return true;
}

static bool ss_add_convnext(ss_builder_t *b, const char *pfx,
                            uint32_t dim, uint32_t inter, uint32_t k, uint64_t *seed) {
    char nm[96];
    bool ok = true;
    snprintf(nm, sizeof(nm), "%s.dw.w", pfx);   ok &= ss_add_f32(b, nm, 2u, dim, k, NULL, seed, 0.08f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.dw.b", pfx);   ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.norm.w", pfx); ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.05f, 1.0f);
    snprintf(nm, sizeof(nm), "%s.norm.b", pfx); ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.pw1.w", pfx);  ok &= ss_add_q8 (b, nm, inter, dim, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.pw1.b", pfx);  ok &= ss_add_f32(b, nm, 1u, inter, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.pw2.w", pfx);  ok &= ss_add_q8 (b, nm, dim, inter, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.pw2.b", pfx);  ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.gamma", pfx);  ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.05f, 0.5f);
    return ok;
}

static bool ss_add_rel_attn(ss_builder_t *b, const char *pfx,
                            uint32_t dim, uint32_t heads, uint32_t ffn, uint32_t win, uint64_t *seed) {
    char nm[96];
    const uint32_t dh = dim / heads;
    bool ok = true;
    snprintf(nm, sizeof(nm), "%s.rel_k", pfx); ok &= ss_add_f32(b, nm, 2u, 2u * win + 1u, dh, NULL, seed, 0.05f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.rel_v", pfx); ok &= ss_add_f32(b, nm, 2u, 2u * win + 1u, dh, NULL, seed, 0.05f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.q.w", pfx);   ok &= ss_add_q8 (b, nm, dim, dim, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.q.b", pfx);   ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.k.w", pfx);   ok &= ss_add_q8 (b, nm, dim, dim, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.k.b", pfx);   ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.v.w", pfx);   ok &= ss_add_q8 (b, nm, dim, dim, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.v.b", pfx);   ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.o.w", pfx);   ok &= ss_add_q8 (b, nm, dim, dim, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.o.b", pfx);   ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.n1.w", pfx);  ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.05f, 1.0f);
    snprintf(nm, sizeof(nm), "%s.n1.b", pfx);  ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.ff1.w", pfx); ok &= ss_add_q8 (b, nm, ffn, dim, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.ff1.b", pfx); ok &= ss_add_f32(b, nm, 1u, ffn, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.ff2.w", pfx); ok &= ss_add_q8 (b, nm, dim, ffn, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.ff2.b", pfx); ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.n2.w", pfx);  ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.05f, 1.0f);
    snprintf(nm, sizeof(nm), "%s.n2.b", pfx);  ok &= ss_add_f32(b, nm, 1u, dim, 0u, NULL, seed, 0.01f, 0.0f);
    return ok;
}

static bool ss_add_cross_attn(ss_builder_t *b, const char *pfx,
                              uint32_t q_d, uint32_t kv_d, uint32_t units, bool has_norm, uint64_t *seed) {
    char nm[96];
    bool ok = true;
    snprintf(nm, sizeof(nm), "%s.q.w", pfx); ok &= ss_add_q8 (b, nm, units, q_d,  seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.q.b", pfx); ok &= ss_add_f32(b, nm, 1u, units, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.k.w", pfx); ok &= ss_add_q8 (b, nm, units, kv_d, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.k.b", pfx); ok &= ss_add_f32(b, nm, 1u, units, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.v.w", pfx); ok &= ss_add_q8 (b, nm, units, kv_d, seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.v.b", pfx); ok &= ss_add_f32(b, nm, 1u, units, 0u, NULL, seed, 0.01f, 0.0f);
    snprintf(nm, sizeof(nm), "%s.o.w", pfx); ok &= ss_add_q8 (b, nm, q_d, units,  seed, 0.08f);
    snprintf(nm, sizeof(nm), "%s.o.b", pfx); ok &= ss_add_f32(b, nm, 1u, q_d,   0u, NULL, seed, 0.01f, 0.0f);
    if (has_norm) {
        snprintf(nm, sizeof(nm), "%s.norm.w", pfx); ok &= ss_add_f32(b, nm, 1u, q_d, 0u, NULL, seed, 0.05f, 1.0f);
        snprintf(nm, sizeof(nm), "%s.norm.b", pfx); ok &= ss_add_f32(b, nm, 1u, q_d, 0u, NULL, seed, 0.01f, 0.0f);
    }
    return ok;
}

static bool build_synthetic_supertonic3_q4aud(const char *out_path, uint64_t seed_init) {
    uint64_t seed = seed_init;
    ss_builder_t b;
    memset(&b, 0, sizeof(b));

    const uint32_t V = 256u, dp_d = 16u, te_d = 32u, ve_d = 32u, voc_d = 32u;
    const uint32_t ldim = 8u, cf = 2u, c_lat = ldim * cf;
    const uint32_t base_chunk = 32u;
    const uint32_t n_st = 4u, st_d = 32u, n_dp = 2u, dp_st_d = 8u;
    const uint32_t dp_pred_h = 32u, ve_td = 16u, ve_th = 32u, voc_hh = 64u;
    const float prelu_dp[1]  = { 0.21f };
    const float dp_fc1_b[1]  = { -2.2f }; /* exp(-2.2) ~= 0.11 s => ~4850 samples (~6x 50 Hz chunks) */
    const float prelu_voc[1] = { 0.002f };

    bool ok = true;
    ok &= ss_add_f32(&b, "dp.sentence_token", 1u, dp_d, 0u, NULL, &seed, 0.1f, 0.0f);
    ok &= ss_add_f32(&b, "dp.char_emb.weight", 2u, V, dp_d, NULL, &seed, 0.1f, 0.0f);
    ok &= ss_add_convnext(&b, "dp.conv.0", dp_d, 32u, 5u, &seed);
    ok &= ss_add_rel_attn(&b, "dp.attn.0", dp_d, 2u, 32u, 4u, &seed);
    ok &= ss_add_q8 (&b, "dp.proj_out.w", dp_d, dp_d, &seed, 0.08f);
    ok &= ss_add_q8 (&b, "dp.pred.fc0.w", dp_pred_h, dp_d + n_dp * dp_st_d, &seed, 0.05f);
    ok &= ss_add_f32(&b, "dp.pred.fc0.b", 1u, dp_pred_h, 0u, NULL, &seed, 0.02f, 0.0f);
    ok &= ss_add_f32(&b, "dp.pred.prelu", 1u, 1u, 0u, prelu_dp, &seed, 0.0f, 0.0f);
    ok &= ss_add_q8 (&b, "dp.pred.fc1.w", 1u, dp_pred_h, &seed, 0.02f);
    ok &= ss_add_f32(&b, "dp.pred.fc1.b", 1u, 1u, 0u, dp_fc1_b, &seed, 0.0f, 0.0f);

    ok &= ss_add_f32(&b, "te.char_emb.weight", 2u, V, te_d, NULL, &seed, 0.1f, 0.0f);
    ok &= ss_add_convnext(&b, "te.conv.0", te_d, 64u, 5u, &seed);
    ok &= ss_add_rel_attn(&b, "te.attn.0", te_d, 2u, 64u, 4u, &seed);
    ok &= ss_add_f32(&b, "te.style_key", 2u, n_st, st_d, NULL, &seed, 0.1f, 0.0f);
    ok &= ss_add_cross_attn(&b, "te.spte.a1", te_d, st_d, te_d, false, &seed);
    ok &= ss_add_cross_attn(&b, "te.spte.a2", te_d, st_d, te_d, false, &seed);
    ok &= ss_add_f32(&b, "te.spte.norm.w", 1u, te_d, 0u, NULL, &seed, 0.05f, 1.0f);
    ok &= ss_add_f32(&b, "te.spte.norm.b", 1u, te_d, 0u, NULL, &seed, 0.01f, 0.0f);

    ok &= ss_add_f32(&b, "ve.uncond.text", 1u, te_d, 0u, NULL, &seed, 0.1f, 0.0f);
    ok &= ss_add_f32(&b, "ve.uncond.skey", 2u, n_st, st_d, NULL, &seed, 0.1f, 0.0f);
    ok &= ss_add_f32(&b, "ve.uncond.sval", 2u, n_st, st_d, NULL, &seed, 0.1f, 0.0f);
    ok &= ss_add_q8 (&b, "ve.proj_in.w", ve_d, c_lat, &seed, 0.08f);
    ok &= ss_add_q8 (&b, "ve.time.fc0.w", ve_th, ve_td, &seed, 0.08f);
    ok &= ss_add_f32(&b, "ve.time.fc0.b", 1u, ve_th, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= ss_add_q8 (&b, "ve.time.fc2.w", ve_td, ve_th, &seed, 0.08f);
    ok &= ss_add_f32(&b, "ve.time.fc2.b", 1u, ve_td, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= ss_add_convnext(&b, "ve.b0.c0.0", ve_d, 64u, 5u, &seed);
    ok &= ss_add_q8 (&b, "ve.b0.time.w", ve_d, ve_td, &seed, 0.08f);
    ok &= ss_add_f32(&b, "ve.b0.time.b", 1u, ve_d, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= ss_add_convnext(&b, "ve.b0.c1", ve_d, 64u, 5u, &seed);
    ok &= ss_add_cross_attn(&b, "ve.b0.tattn", ve_d, te_d, 32u, true, &seed);
    ok &= ss_add_convnext(&b, "ve.b0.c2", ve_d, 64u, 5u, &seed);
    ok &= ss_add_cross_attn(&b, "ve.b0.sattn", ve_d, st_d, 32u, true, &seed);
    ok &= ss_add_convnext(&b, "ve.last.0", ve_d, 64u, 5u, &seed);
    ok &= ss_add_q8 (&b, "ve.proj_out.w", c_lat, ve_d, &seed, 0.08f);

    ok &= ss_add_f32(&b, "voc.latent_mean", 1u, ldim, 0u, NULL, &seed, 0.05f, 0.0f);
    ok &= ss_add_f32(&b, "voc.latent_std",  1u, ldim, 0u, NULL, &seed, 0.1f,  1.0f);
    ok &= ss_add_q8 (&b, "voc.embed.w", voc_d, 5u * ldim, &seed, 0.08f);
    ok &= ss_add_f32(&b, "voc.embed.b", 1u, voc_d, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= ss_add_convnext(&b, "voc.conv.0", voc_d, 64u, 5u, &seed);
    ok &= ss_add_f32(&b, "voc.bn.w",    1u, voc_d, 0u, NULL, &seed, 0.05f, 1.0f);
    ok &= ss_add_f32(&b, "voc.bn.b",    1u, voc_d, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= ss_add_f32(&b, "voc.bn.mean", 1u, voc_d, 0u, NULL, &seed, 0.02f, 0.0f);
    ok &= ss_add_f32(&b, "voc.bn.var",  1u, voc_d, 0u, NULL, &seed, 0.1f,  1.0f);
    ok &= ss_add_q8 (&b, "voc.head1.w", voc_hh, 3u * voc_d, &seed, 0.06f);
    ok &= ss_add_f32(&b, "voc.head1.b", 1u, voc_hh, 0u, NULL, &seed, 0.01f, 0.0f);
    ok &= ss_add_f32(&b, "voc.head_prelu", 1u, 1u, 0u, prelu_voc, &seed, 0.0f, 0.0f);
    ok &= ss_add_q8 (&b, "voc.head2.w", base_chunk, voc_hh, &seed, 0.12f);

    static const char *const k_voices[10] = { "M1","M2","M3","M4","M5","F1","F2","F3","F4","F5" };
    for (int vi = 0; vi < 10; vi++) {
        uint64_t vs = seed_init + (uint64_t)(vi + 1) * 7919ULL;
        char nm[64];
        snprintf(nm, sizeof(nm), "style.%s.ttl", k_voices[vi]);
        ok &= ss_add_f32(&b, nm, 2u, n_st, st_d, NULL, &vs, 0.25f, 0.0f);
        snprintf(nm, sizeof(nm), "style.%s.dp", k_voices[vi]);
        ok &= ss_add_f32(&b, nm, 2u, n_dp, dp_st_d, NULL, &vs, 0.25f, 0.0f);
    }
    if (!ok) { ss_builder_free(&b); return false; }

    /* Unicode indexer: ASCII + Arabic letters/Tashkeel mapped, U+0671 EXPLICITLY -1 (OOV!) */
    int16_t *indexer = (int16_t *)malloc(65536u * sizeof(int16_t));
    if (!indexer) { ss_builder_free(&b); return false; }
    for (size_t i = 0u; i < 65536u; i++) indexer[i] = -1;
    int16_t next_id = 1;
    for (uint32_t cp = 0x20u; cp <= 0x7Eu; cp++) indexer[cp] = next_id++;
    for (uint32_t cp = 0x0621u; cp <= 0x064Au; cp++) indexer[cp] = next_id++;
    for (uint32_t cp = 0x064Bu; cp <= 0x0655u; cp++) indexer[cp] = next_id++;
    indexer[0x0671u] = -1; /* Verbatim Colab L4 finding: real Supertonic-3 maps U+0671 -> -1! */

    const char *meta_json =
        "{\"model_id\":\"supertone-oss-archive/supertonic-3-superstack-test\","
        "\"license\":\"BigScience-Open-RAIL-M\","
        "\"open_rail_m_notice\":\"Supertone/supertonic-3 governed by BigScience Open RAIL-M Attachment A.\","
        "\"sample_rate\":44100,\"base_chunk_size\":32,\"chunk_compress_factor\":2,"
        "\"latent_dim\":8,\"normalizer_scale\":0.25,\"cfg_scale\":3.0,"
        "\"default_steps\":5,\"default_speed\":1.05,\"vocab_size\":256,"
        "\"n_style_ttl\":4,\"style_ttl_dim\":32,\"n_style_dp\":2,\"style_dp_dim\":8,"
        "\"dp_dim\":16,\"dp_conv_layers\":1,\"dp_conv_k\":5,\"dp_conv_inter\":32,\"dp_conv_dilations\":[1],"
        "\"dp_attn_layers\":1,\"dp_attn_heads\":2,\"dp_attn_ffn\":32,\"dp_attn_rel_window\":4,\"dp_pred_hdim\":32,"
        "\"te_dim\":32,\"te_conv_layers\":1,\"te_conv_k\":5,\"te_conv_inter\":64,\"te_conv_dilations\":[1],"
        "\"te_attn_layers\":1,\"te_attn_heads\":2,\"te_attn_ffn\":64,\"te_attn_rel_window\":4,"
        "\"te_spte_heads\":2,\"te_spte_units\":32,"
        "\"ve_dim\":32,\"ve_time_dim\":16,\"ve_time_hdim\":32,\"ve_n_blocks\":1,"
        "\"ve_c0_layers\":1,\"ve_c0_dilations\":[1],\"ve_conv_k\":5,\"ve_conv_inter\":64,"
        "\"ve_tattn_heads\":2,\"ve_tattn_units\":32,\"ve_tattn_rotary_base\":10000.0,\"ve_tattn_rotary_scale\":10.0,"
        "\"ve_sattn_heads\":2,\"ve_sattn_units\":32,\"ve_last_layers\":1,\"ve_last_dilations\":[1],"
        "\"voc_dim\":32,\"voc_embed_k\":5,\"voc_conv_layers\":1,\"voc_conv_k\":5,\"voc_conv_inter\":64,"
        "\"voc_conv_dilations\":[1],\"voc_head1_k\":3,\"voc_head_hdim\":64}";

    const uint32_t n_tensors = b.count;
    const size_t meta_len    = strlen(meta_json);
    const size_t vocab_len   = 65536u * sizeof(int16_t);
    size_t cursor = Q4_AUD_HEADER_BYTES;
    const size_t meta_off = cursor;
    cursor = align64(cursor + meta_len);
    const size_t vocab_off = cursor;
    cursor = align64(cursor + vocab_len);
    const size_t tbl_off = cursor;
    cursor = align64(cursor + (size_t)n_tensors * Q4_AUD_TENSOR_ENTRY_SIZE);

    size_t *offs = (size_t *)calloc(n_tensors, sizeof(size_t));
    if (!offs) { free(indexer); ss_builder_free(&b); return false; }
    for (uint32_t i = 0u; i < n_tensors; i++) {
        offs[i] = align64(cursor);
        cursor = align64(offs[i] + b.items[i].byte_size);
    }

    uint8_t *buf = (uint8_t *)calloc(1u, cursor);
    if (!buf) { free(offs); free(indexer); ss_builder_free(&b); return false; }
    memcpy(buf + meta_off, meta_json, meta_len);
    memcpy(buf + vocab_off, indexer, vocab_len);
    free(indexer);

    q4_audio_tensor_entry_t *tbl = (q4_audio_tensor_entry_t *)(void *)(buf + tbl_off);
    for (uint32_t i = 0u; i < n_tensors; i++) {
        memcpy(tbl[i].name, b.items[i].name, sizeof(tbl[i].name));
        tbl[i].name[63]  = '\0';
        tbl[i].qtype     = b.items[i].qtype;
        tbl[i].n_dims    = b.items[i].n_dims;
        for (int d = 0; d < 4; d++) tbl[i].dims[d] = b.items[i].dims[d];
        tbl[i].data_off  = (uint64_t)offs[i];
        tbl[i].byte_size = (uint64_t)b.items[i].byte_size;
        memcpy(buf + offs[i], b.items[i].data, b.items[i].byte_size);
    }
    free(offs);
    ss_builder_free(&b);

    q4_audio_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0] = Q4_AUD_MAGIC_0; hdr.magic[1] = Q4_AUD_MAGIC_1;
    hdr.magic[2] = Q4_AUD_MAGIC_2; hdr.magic[3] = Q4_AUD_MAGIC_3;
    hdr.version          = Q4_AUD_FORMAT_VERSION;
    hdr.model_kind       = Q4_AUD_MODEL_SUPERTONIC3;
    hdr.flags            = Q4_AUD_FLAG_HAS_SHA256 | Q4_AUD_FLAG_BILINGUAL_AR_EN;
    hdr.n_tensors        = n_tensors;
    hdr.sample_rate      = 44100u;
    hdr.meta_json_off    = (uint64_t)meta_off;
    hdr.meta_json_len    = (uint64_t)meta_len;
    hdr.vocab_off        = (uint64_t)vocab_off;
    hdr.vocab_len        = (uint64_t)vocab_len;
    hdr.tensor_table_off = (uint64_t)tbl_off;
    q4_aud_sha256(buf + Q4_AUD_HEADER_BYTES, cursor - Q4_AUD_HEADER_BYTES, hdr.sha256);
    memcpy(buf, &hdr, sizeof(hdr));

    bool wr = write_file_bytes(out_path, buf, cursor);
    free(buf);
    return wr;
}

/* =========================================================================
 * 2. Synthetic Smart Turn v3 (Q4ST v1) Pack Builder
 * ========================================================================= */

static bool st_add_i8(ss_builder_t *b, const char *name,
                      uint32_t n_dims, uint32_t d0, uint32_t d1, uint32_t d2,
                      uint64_t *seed, float scale) {
    if (b->count == b->cap) {
        uint32_t ncap = (b->cap == 0u) ? 64u : b->cap * 2u;
        ss_tensor_t *ni = (ss_tensor_t *)realloc(b->items, (size_t)ncap * sizeof(*ni));
        if (!ni) return false;
        b->items = ni;
        b->cap = ncap;
    }
    ss_tensor_t *t = &b->items[b->count++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->qtype   = Q4_ST_QT_I8_PER_ROW;
    t->n_dims  = n_dims;
    t->dims[0] = d0;
    t->dims[1] = d1;
    t->dims[2] = (n_dims >= 3u) ? d2 : 0u;
    const uint32_t rows = d0;
    const uint32_t k    = (n_dims >= 3u) ? (d1 * d2) : d1;
    const size_t rstride = (size_t)(4u + ((k + 3u) & ~3u));
    t->byte_size = (size_t)rows * rstride;
    t->data = (uint8_t *)calloc(1u, t->byte_size);
    if (!t->data) return false;
    for (uint32_t r = 0u; r < rows; r++) {
        uint8_t *row = t->data + (size_t)r * rstride;
        float sc = scale / 127.0f;
        memcpy(row, &sc, 4u);
        int8_t *qs = (int8_t *)(row + 4u);
        for (uint32_t j = 0u; j < k; j++) {
            int q = (int)lrintf(rng_sym(seed, 100.0f));
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            qs[j] = (int8_t)q;
        }
    }
    return true;
}

static bool build_synthetic_smart_turn_q4st(const char *out_path, float final_bias, uint64_t seed_init) {
    uint64_t seed = seed_init;
    ss_builder_t b;
    memset(&b, 0, sizeof(b));

    const uint32_t d_model = 16u, n_heads = 2u, ffn = 32u, n_mels = 80u;
    const uint32_t max_pos = 50u, pool_h = 16u, cls_h1 = 16u, cls_h2 = 8u;
    float ones[64], zeros[64];
    for (int i = 0; i < 64; i++) { ones[i] = 1.0f; zeros[i] = 0.0f; }

    bool ok = true;
    ok &= st_add_i8 (&b, "enc.conv1.w",   3u, d_model, n_mels, 3u, &seed, 0.04f);
    ok &= ss_add_f32(&b, "enc.conv1.b",   1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "enc.conv2.w",   3u, d_model, d_model, 3u, &seed, 0.04f);
    ok &= ss_add_f32(&b, "enc.conv2.b",   1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "enc.pos_embed", 2u, max_pos, d_model, NULL, &seed, 0.05f, 0.0f);
    ok &= ss_add_f32(&b, "enc.L0.sa_ln.w",1u, d_model, 0u, ones,  &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "enc.L0.sa_ln.b",1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "enc.L0.q.w",    2u, d_model, d_model, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "enc.L0.q.b",    1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "enc.L0.k.w",    2u, d_model, d_model, 0u, &seed, 0.05f);
    ok &= st_add_i8 (&b, "enc.L0.v.w",    2u, d_model, d_model, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "enc.L0.v.b",    1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "enc.L0.o.w",    2u, d_model, d_model, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "enc.L0.o.b",    1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "enc.L0.ff_ln.w",1u, d_model, 0u, ones,  &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "enc.L0.ff_ln.b",1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "enc.L0.fc1.w",  2u, ffn, d_model, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "enc.L0.fc1.b",  1u, ffn, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "enc.L0.fc2.w",  2u, d_model, ffn, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "enc.L0.fc2.b",  1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "enc.ln.w",      1u, d_model, 0u, ones,  &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "enc.ln.b",      1u, d_model, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "pool.fc1.w",    2u, pool_h, d_model, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "pool.fc1.b",    1u, pool_h, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "pool.fc2.w",    2u, 1u, pool_h, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "pool.fc2.b",    1u, 1u, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "cls.fc1.w",     2u, cls_h1, d_model, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "cls.fc1.b",     1u, cls_h1, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "cls.ln.w",      1u, cls_h1, 0u, ones,  &seed, 0.0f, 0.0f);
    ok &= ss_add_f32(&b, "cls.ln.b",      1u, cls_h1, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "cls.fc2.w",     2u, cls_h2, cls_h1, 0u, &seed, 0.05f);
    ok &= ss_add_f32(&b, "cls.fc2.b",     1u, cls_h2, 0u, zeros, &seed, 0.0f, 0.0f);
    ok &= st_add_i8 (&b, "cls.fc3.w",     2u, 1u, cls_h2, 0u, &seed, 0.02f);
    ok &= ss_add_f32(&b, "cls.fc3.b",     1u, 1u, 0u, &final_bias, &seed, 0.0f, 0.0f);
    if (!ok) { ss_builder_free(&b); return false; }

    char meta[512];
    int mlen = snprintf(meta, sizeof(meta),
        "{\"model_type\":\"smart_turn_v3\",\"license\":\"BSD-2-Clause\","
        "\"n_layers\":1,\"d_model\":%u,\"n_heads\":%u,\"ffn_dim\":%u,"
        "\"max_source_pos\":%u,\"pool_hidden\":%u,\"cls_h1\":%u,\"cls_h2\":%u,"
        "\"layer_norm_eps\":1e-5}",
        d_model, n_heads, ffn, max_pos, pool_h, cls_h1, cls_h2);

    const uint32_t nt = b.count;
    size_t cursor = Q4_ST_HEADER_BYTES;
    const size_t meta_off = cursor;
    cursor = align64(cursor + (size_t)mlen);
    const size_t tbl_off = cursor;
    cursor = align64(cursor + (size_t)nt * Q4_ST_TENSOR_ENTRY_SIZE);
    size_t *offs = (size_t *)calloc(nt, sizeof(size_t));
    if (!offs) { ss_builder_free(&b); return false; }
    for (uint32_t i = 0u; i < nt; i++) {
        offs[i] = align64(cursor);
        cursor = align64(offs[i] + b.items[i].byte_size);
    }

    uint8_t *buf = (uint8_t *)calloc(1u, cursor);
    if (!buf) { free(offs); ss_builder_free(&b); return false; }
    memcpy(buf + meta_off, meta, (size_t)mlen);
    q4_st_tensor_entry_t *tbl = (q4_st_tensor_entry_t *)(void *)(buf + tbl_off);
    for (uint32_t i = 0u; i < nt; i++) {
        memcpy(tbl[i].name, b.items[i].name, sizeof(tbl[i].name));
        tbl[i].name[63]  = '\0';
        tbl[i].qtype     = b.items[i].qtype;
        tbl[i].n_dims    = b.items[i].n_dims;
        for (int d = 0; d < 4; d++) tbl[i].dims[d] = b.items[i].dims[d];
        tbl[i].data_off  = (uint64_t)offs[i];
        tbl[i].byte_size = (uint64_t)b.items[i].byte_size;
        memcpy(buf + offs[i], b.items[i].data, b.items[i].byte_size);
    }
    free(offs);
    ss_builder_free(&b);

    q4_st_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0] = Q4_ST_MAGIC_0; hdr.magic[1] = Q4_ST_MAGIC_1;
    hdr.magic[2] = Q4_ST_MAGIC_2; hdr.magic[3] = Q4_ST_MAGIC_3;
    hdr.version          = Q4_ST_FORMAT_VERSION;
    hdr.model_kind       = Q4_ST_MODEL_SMART_TURN_V3;
    hdr.flags            = Q4_ST_FLAG_HAS_SHA256 | Q4_ST_FLAG_COMMERCIAL_OK | Q4_ST_FLAG_MULTILINGUAL_23;
    hdr.n_tensors        = nt;
    hdr.sample_rate      = 16000u;
    hdr.n_mel_bins       = n_mels;
    hdr.n_fft            = 400u;
    hdr.hop_length       = 160u;
    hdr.max_audio_sec    = 1u;
    hdr.meta_json_off    = (uint64_t)meta_off;
    hdr.meta_json_len    = (uint64_t)mlen;
    hdr.tensor_table_off = (uint64_t)tbl_off;
    q4_aud_sha256(buf + Q4_ST_HEADER_BYTES, cursor - Q4_ST_HEADER_BYTES, hdr.sha256);
    memcpy(buf, &hdr, sizeof(hdr));

    bool wr = write_file_bytes(out_path, buf, cursor);
    free(buf);
    return wr;
}

/* =========================================================================
 * 3. Streaming & Duplex Observers
 * ========================================================================= */

typedef struct ss_stream_cap_s {
    int16_t           *pcm;
    size_t             len;
    size_t             cap;
    uint32_t           chunks;
    uint32_t           finals;
    uint32_t           max_chunk;
    uint32_t           sr;
    uint32_t           abort_at_chunk;
    bool               use_engine_abort;
    q4_audio_engine_t *eng;
} ss_stream_cap_t;

static bool ss_stream_cb(const int16_t *pcm16,
                         size_t n_samples,
                         uint32_t sample_rate,
                         bool is_final,
                         void *user) {
    ss_stream_cap_t *c = (ss_stream_cap_t *)user;
    c->chunks++;
    if (is_final) c->finals++;
    if ((uint32_t)n_samples > c->max_chunk) c->max_chunk = (uint32_t)n_samples;
    c->sr = sample_rate;
    if (c->len + n_samples > c->cap) {
        size_t ncap = (c->cap == 0u) ? 4096u : c->cap * 2u;
        while (ncap < c->len + n_samples) ncap *= 2u;
        int16_t *nb = (int16_t *)realloc(c->pcm, ncap * sizeof(int16_t));
        if (!nb) return false;
        c->pcm = nb;
        c->cap = ncap;
    }
    memcpy(c->pcm + c->len, pcm16, n_samples * sizeof(int16_t));
    c->len += n_samples;
    if (c->abort_at_chunk > 0u && c->chunks >= c->abort_at_chunk) {
        if (c->use_engine_abort && c->eng) {
            q4_audio_engine_tts_abort(c->eng);
            return true; /* next chunk stops via atomic abort */
        }
        return false; /* immediate callback cancel */
    }
    return true;
}

typedef struct ss_duplex_obs_s {
    q4_duplex_engine_t *deng;
    q4_audio_engine_t  *aeng;
    uint32_t            spec_triggers;
    uint32_t            commits;
    uint32_t            cancels;
    uint32_t            barge_ins;
    uint64_t            last_spec_gen;
    uint64_t            last_commit_gen;
    size_t              playback_samples;
    uint32_t            playback_calls;
    bool                leaked_during_spec;
    double              last_barge_ms;
} ss_duplex_obs_t;

static void ss_duplex_evt_cb(const q4_duplex_event_t *evt, void *user) {
    ss_duplex_obs_t *o = (ss_duplex_obs_t *)user;
    if (!o || !evt) return;
    if (evt->kind == Q4_DUPLEX_EVT_SPEC_ASR_TRIGGER) {
        o->spec_triggers++;
        o->last_spec_gen = evt->generation_id;
    } else if (evt->kind == Q4_DUPLEX_EVT_COMMIT_PLAYBACK) {
        o->commits++;
        o->last_commit_gen = evt->generation_id;
    } else if (evt->kind == Q4_DUPLEX_EVT_CANCEL_SPECULATION) {
        o->cancels++;
    } else if (evt->kind == Q4_DUPLEX_EVT_INSTANT_BARGE_IN_ABORT) {
        o->barge_ins++;
        o->last_barge_ms = evt->barge_in_latency_ms;
        if (o->aeng) q4_audio_engine_tts_abort(o->aeng);
    }
}

static void ss_duplex_play_cb(const int16_t *pcm16,
                              size_t n_samples,
                              uint32_t sample_rate,
                              uint64_t generation_id,
                              bool is_final,
                              void *user) {
    (void)pcm16;
    (void)sample_rate;
    (void)generation_id;
    (void)is_final;
    ss_duplex_obs_t *o = (ss_duplex_obs_t *)user;
    if (!o) return;
    if (o->deng && q4_duplex_get_state(o->deng) == Q4_DUPLEX_STATE_PAUSE_SPECULATE) {
        o->leaked_during_spec = true;
    }
    o->playback_calls++;
    o->playback_samples += n_samples;
}

typedef struct ss_duplex_feed_ctx_s {
    q4_duplex_engine_t *deng;
    uint64_t            gen;
    uint32_t            chunks_pushed;
    uint32_t            trigger_barge_after;
} ss_duplex_feed_ctx_t;

static bool ss_duplex_tts_stream_cb(const int16_t *pcm16,
                                    size_t n_samples,
                                    uint32_t sample_rate,
                                    bool is_final,
                                    void *user) {
    (void)sample_rate;
    ss_duplex_feed_ctx_t *fc = (ss_duplex_feed_ctx_t *)user;
    int rc = q4_duplex_push_held_tts_pcm16(fc->deng, fc->gen, pcm16, n_samples, is_final);
    if (rc != Q4_DUPLEX_OK) return false;
    fc->chunks_pushed++;
    if (fc->trigger_barge_after > 0u && fc->chunks_pushed >= fc->trigger_barge_after) {
        (void)q4_duplex_trigger_barge_in(fc->deng);
        return false;
    }
    return true;
}

/* =========================================================================
 * 4. TSan Concurrency Stress Workers
 * ========================================================================= */

typedef struct ss_tsan_arg_s {
    const char          *st3_path;
    q4_smart_turn_ctx_t *st_ctx;
    int                  worker_id;
    bool                 ok;
} ss_tsan_arg_t;

static void *ss_tsan_worker(void *arg) {
    ss_tsan_arg_t *w = (ss_tsan_arg_t *)arg;
    char err[256] = {0};
    q4_audio_engine_t *eng = NULL;
    if (q4_audio_engine_open(NULL, w->st3_path, true, 2, &eng, err, sizeof(err)) != Q4_AUD_OK || !eng) {
        w->ok = false;
        return NULL;
    }
    /* Synthesize Quranic Alif Wasla text via Supertonic-3 */
    static const char k_ar_wasla[] =
        "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F "
        "\xD9\x84\xD9\x90\xD9\x84\xD9\x8E\xD9\x91\xD9\x87\xD9\x90";
    int16_t *pcm = NULL;
    size_t n = 0u;
    uint32_t sr = 0u;
    q4_tts_stats_t st;
    int trc = q4_tts_synthesize_pcm16(eng->tts, k_ar_wasla,
                                      (w->worker_id & 1) ? "ar;style=F1" : "ar;style=M1",
                                      0.0f, 0u, false, 0u, &pcm, &n, &sr, &st);
    bool ok = (trc == Q4_AUD_OK && pcm != NULL && n > 0u && sr == 44100u && st.n_steps == 5u);
    free(pcm);

    /* Concurrently score Smart Turn v3 on 16 kHz speech frame */
    int16_t sp[1600];
    gen_speech_10ms(sp, 1600u, (uint64_t)w->worker_id * 1600u, 0.30f);
    q4_smart_turn_result_t sres;
    int src = q4_smart_turn_score_pcm16(w->st_ctx, sp, 1600u, 0.50f, &sres);
    ok &= (src == Q4_DUPLEX_OK && isfinite(sres.eot_prob) &&
           sres.eot_prob >= 0.0f && sres.eot_prob <= 1.0f);

    q4_audio_engine_close(eng);
    w->ok = ok;
    return NULL;
}

/* =========================================================================
 * 5. Main End-to-End Voice Superstack Verification
 * ========================================================================= */

int main(void) {
    char st3_path[256], q4st_hi_path[256], wav_path[256];
    const long pid = (long)getpid();
    snprintf(st3_path,     sizeof(st3_path),     "/tmp/harmony_ss_st3_%ld.q4aud", pid);
    snprintf(q4st_hi_path, sizeof(q4st_hi_path), "/tmp/harmony_ss_q4st_%ld.q4st", pid);
    snprintf(wav_path,     sizeof(wav_path),     "/tmp/harmony_ss_out_%ld.wav",   pid);

    CHECK(build_synthetic_supertonic3_q4aud(st3_path, 20261225ULL),
          "Build SHA-256-signed synthetic Supertonic-3 Q4AU (model_kind=5, U+0671=-1 OOV)");
    CHECK(build_synthetic_smart_turn_q4st(q4st_hi_path, +3.0f, 20260417ULL),
          "Build SHA-256-signed synthetic Smart Turn v3 Q4ST v1 (high EOT bias)");

    /* ---------------------------------------------------------------------
     * Test 1: Colab L4 Arabic Alif Wasla (U+0671 -> U+0627) Folding & 0 OOV
     * --------------------------------------------------------------------- */
    {
        char err[256] = {0};
        q4_tts_st3_ctx_t *st3 = NULL;
        int orc = q4_tts_supertonic3_open(st3_path, true, 2, &st3, err, sizeof(err));
        CHECK(orc == Q4_AUD_OK && st3 != NULL, "Direct Supertonic-3 open succeeds: %s", err);

        q4_tts_st3_params_t dp;
        q4_tts_supertonic3_default_params(&dp);
        CHECK(Q4_ST3_DEFAULT_STEPS == 5u && dp.steps == 5u,
              "Supertonic-3 default synthesis steps == 5 (Colab L4 sweet spot)");

        /* ٱلْحَمْدُ لِلَّهِ vs الْحَمْدُ لِلَّهِ */
        static const char k_wasla[] =
            "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F "
            "\xD9\x84\xD9\x90\xD9\x84\xD9\x8E\xD9\x91\xD9\x87\xD9\x90";
        static const char k_plain[] =
            "\xD8\xA7\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F "
            "\xD9\x84\xD9\x90\xD9\x84\xD9\x8E\xD9\x91\xD9\x87\xD9\x90";

        char nw[256], np[256], npf[128];
        CHECK(q4_tts_supertonic3_normalize_text(k_wasla, "ar", nw, sizeof(nw)) == Q4_AUD_OK &&
              q4_tts_supertonic3_normalize_text(k_plain, "ar", np, sizeof(np)) == Q4_AUD_OK &&
              strstr(nw, "\xD9\xB1") == NULL &&
              strstr(nw, "\xD8\xA7") != NULL &&
              strcmp(nw, np) == 0,
              "U+0671 Alif Wasla folds cleanly to U+0627 Alif in 'ٱلْحَمْدُ لِلَّهِ'");

        CHECK(q4_tts_supertonic3_normalize_text("\xEF\xAD\x90\xEF\xAD\x91", "ar", npf, sizeof(npf)) == Q4_AUD_OK &&
              strcmp(npf, "<ar>\xD8\xA7\xD8\xA7.</ar>") == 0,
              "Arabic presentation forms U+FB50/U+FB51 NFKD->U+0671->U+0627 fold cleanly");

        if (st3) {
            uint32_t ids_w[256], ids_p[256];
            size_t len_w = 0u, len_p = 0u;
            CHECK(q4_tts_supertonic3_encode_text(st3, k_wasla, "ar", ids_w, 256u, &len_w) == Q4_AUD_OK &&
                  q4_tts_supertonic3_encode_text(st3, k_plain, "ar", ids_p, 256u, &len_p) == Q4_AUD_OK &&
                  len_w == len_p && len_w >= 20u &&
                  memcmp(ids_w, ids_p, len_w * sizeof(uint32_t)) == 0,
                  "U+0671 encodes with 0 OOV (exact %zu==%zu token-ID match vs U+0627 even when indexer[0x0671]==-1)",
                  len_w, len_p);
            q4_tts_supertonic3_close(st3);
        }
    }

    /* ---------------------------------------------------------------------
     * Test 2: Unified q4_audio_engine_* Auto-Detection of Supertonic-3
     *         (5-step default, 8-step Ultra Quality, style routing, WAV, 50 Hz stream & barge-in)
     * --------------------------------------------------------------------- */
    q4_audio_engine_t *aeng = NULL;
    {
        char err[256] = {0};
        int orc = q4_audio_engine_open(NULL, st3_path, true, 2, &aeng, err, sizeof(err));
        CHECK(orc == Q4_AUD_OK && aeng && aeng->tts &&
              q4_tts_get_model_kind(aeng->tts) == (uint32_t)Q4_AUD_MODEL_SUPERTONIC3 &&
              q4_tts_get_sample_rate(aeng->tts) == 44100u,
              "Unified q4_audio_engine_open auto-detects Supertonic-3 (model_kind=5, 44100 Hz): %s", err);

        if (aeng) {
            char caps[1536];
            CHECK(q4_audio_engine_get_capabilities_json(aeng, caps, sizeof(caps)) == Q4_AUD_OK &&
                  strstr(caps, "\"tts_ready\":true") != NULL &&
                  strstr(caps, "\"supertonic3\":true") != NULL &&
                  strstr(caps, "\"smart_turn_v3\":true") != NULL &&
                  strstr(caps, "\"eager_duplex\":true") != NULL &&
                  strstr(caps, "\"default_steps_st3\":5") != NULL &&
                  strstr(caps, "\"sample_rate_tts\":44100") != NULL &&
                  strstr(caps, "\"jni_exports\":11") != NULL &&
                  strstr(caps, "supertonic-3") != NULL,
                  "Capabilities JSON advertises Supertonic-3 (44100 Hz, 5-step default) + Smart Turn v3 + Duplex");

            static const char k_wasla[] =
                "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F "
                "\xD9\x84\xD9\x90\xD9\x84\xD9\x8E\xD9\x91\xD9\x87\xD9\x90";

            /* 2a: ode_steps = 0 -> exact 5-step default @ 44.1 kHz */
            int16_t *pcm5 = NULL, *pcm5_f2 = NULL, *pcm8 = NULL;
            size_t n5 = 0u, n5_f2 = 0u, n8 = 0u;
            uint32_t sr5 = 0u, sr5_f2 = 0u, sr8 = 0u;
            q4_tts_stats_t st5, st5_f2, st8;
            CHECK(q4_tts_synthesize_pcm16(aeng->tts, k_wasla, "ar;style=M1;seed=777",
                                          0.0f, 0u, false, 0u, &pcm5, &n5, &sr5, &st5) == Q4_AUD_OK &&
                  sr5 == 44100u && st5.n_steps == 5u && n5 > 1800u,
                  "Unified q4_tts_synthesize_pcm16(ode_steps=0) runs 5-step default @ 44.1 kHz (n=%zu, steps=%u)",
                  n5, st5.n_steps);

            /* 2b: Style routing F2 != M1 */
            CHECK(q4_tts_synthesize_pcm16(aeng->tts, k_wasla, "ar;style=F2;seed=777",
                                          0.0f, 0u, false, 0u, &pcm5_f2, &n5_f2, &sr5_f2, &st5_f2) == Q4_AUD_OK &&
                  sr5_f2 == 44100u && n5_f2 > 0u &&
                  (n5 != n5_f2 || memcmp(pcm5, pcm5_f2, n5 * sizeof(int16_t)) != 0),
                  "Unified lang_hint 'ar;style=F2' selects distinct voice style vs M1");

            /* 2c: Ultra Quality 8 steps */
            CHECK(q4_tts_synthesize_pcm16(aeng->tts, k_wasla, "ar;style=M1;seed=777",
                                          1.05f, 8u, false, 0u, &pcm8, &n8, &sr8, &st8) == Q4_AUD_OK &&
                  sr8 == 44100u && st8.n_steps == 8u && n8 > 0u,
                  "Unified Supertonic-3 supports 8-step Ultra Quality (steps=%u, n=%zu)", st8.n_steps, n8);

            /* 2d: WAV output @ 44.1 kHz */
            q4_tts_stats_t stw;
            q4_aud_wav_t wav_read;
            memset(&wav_read, 0, sizeof(wav_read));
            CHECK(q4_tts_synthesize_to_wav(aeng->tts, k_wasla, "ar;style=M1", wav_path,
                                           0.0f, 0u, false, &stw) == Q4_AUD_OK &&
                  stw.sample_rate == 44100u && stw.n_steps == 5u &&
                  q4_aud_wav_read_mono(wav_path, &wav_read) == Q4_AUD_OK &&
                  wav_read.sample_rate == 44100u && wav_read.n_samples > 0u,
                  "Unified q4_tts_synthesize_to_wav writes valid 44.1 kHz RIFF/WAVE");
            free(wav_read.samples);
            unlink(wav_path);

            /* 2e: 50 Hz streaming 0-ULP parity vs batch */
            ss_stream_cap_t sc;
            memset(&sc, 0, sizeof(sc));
            q4_tts_stats_t sts;
            CHECK(q4_tts_synthesize_pcm16_stream(aeng->tts, k_wasla, "ar;style=M1;seed=777",
                                                 0.0f, 0u, false, 0u, ss_stream_cb, &sc, &sts) == Q4_AUD_OK &&
                  sc.sr == 44100u && sc.finals == 1u && sc.max_chunk <= 882u &&
                  sc.len == n5 && memcmp(sc.pcm, pcm5, n5 * sizeof(int16_t)) == 0,
                  "Unified Supertonic-3 50 Hz stream achieves 0-ULP parity vs batch (chunks=%u, len=%zu)",
                  sc.chunks, sc.len);
            free(sc.pcm);

            /* 2f: Mid-chunk barge-in abort (callback cancel on chunk 2) */
            ss_stream_cap_t sc_cb;
            memset(&sc_cb, 0, sizeof(sc_cb));
            sc_cb.abort_at_chunk = 2u;
            int r_cb = q4_tts_synthesize_pcm16_stream(aeng->tts, k_wasla, "ar;style=M1;seed=777",
                                                      0.85f, 0u, false, 0u, ss_stream_cb, &sc_cb, NULL);
            uint32_t ttfa = 0u, tot = 0u, fl = 0u;
            bool ab = false;
            (void)q4_tts_get_last_stream_info(aeng->tts, &ttfa, &tot, &fl, &ab);
            CHECK(r_cb == Q4_AUD_OK && ab && sc_cb.chunks == 2u && sc_cb.len < n5,
                  "Unified Supertonic-3 callback barge-in aborts cleanly on chunk 2 (chunks=%u, ab=%d)",
                  sc_cb.chunks, (int)ab);
            free(sc_cb.pcm);

            /* 2g: Mid-chunk barge-in abort via q4_audio_engine_tts_abort() */
            ss_stream_cap_t sc_at;
            memset(&sc_at, 0, sizeof(sc_at));
            sc_at.abort_at_chunk   = 2u;
            sc_at.use_engine_abort = true;
            sc_at.eng              = aeng;
            int r_at = q4_tts_synthesize_pcm16_stream(aeng->tts, k_wasla, "ar;style=M1;seed=777",
                                                      0.85f, 0u, false, 0u, ss_stream_cb, &sc_at, NULL);
            ab = false;
            (void)q4_tts_get_last_stream_info(aeng->tts, &ttfa, &tot, &fl, &ab);
            CHECK(r_at == Q4_AUD_OK && ab && sc_at.chunks == 2u,
                  "Unified q4_audio_engine_tts_abort() stops Supertonic-3 mid-chunk (chunks=%u, ab=%d)",
                  sc_at.chunks, (int)ab);
            free(sc_at.pcm);

            free(pcm5);
            free(pcm5_f2);
            free(pcm8);
        }
    }

    /* ---------------------------------------------------------------------
     * Test 3: Live Smart Turn v3 + Eager Full-Duplex + Supertonic-3 Combined
     *         (EOT trigger -> eager Clause-1 hold -> resume-speech cancel ->
     *          commit -> Supertonic-3 streaming -> instant barge-in abort)
     * --------------------------------------------------------------------- */
    q4_smart_turn_ctx_t *st_ctx = NULL;
    {
        char err[256] = {0};
        int src = q4_smart_turn_open(q4st_hi_path, true, 2, &st_ctx, err, sizeof(err));
        CHECK(src == Q4_DUPLEX_OK && st_ctx != NULL, "Smart Turn v3 Q4ST open succeeds: %s", err);

        if (st_ctx && aeng && aeng->tts) {
            /* Direct Smart Turn v3 scoring check */
            int16_t sp_buf[3200];
            gen_speech_10ms(sp_buf, 3200u, 0u, 0.35f);
            q4_smart_turn_result_t sres;
            CHECK(q4_smart_turn_score_pcm16(st_ctx, sp_buf, 3200u, 0.50f, &sres) == Q4_DUPLEX_OK &&
                  isfinite(sres.eot_prob) && sres.eot_prob > 0.70f && sres.is_complete,
                  "Live Smart Turn v3 scores EOT probability=%.4f (> 0.70)", sres.eot_prob);

            /* Wire live Smart Turn v3 into Eager Full-Duplex state machine */
            ss_duplex_obs_t obs;
            memset(&obs, 0, sizeof(obs));
            obs.aeng = aeng;

            q4_duplex_cfg_t dcfg;
            q4_duplex_cfg_default(&dcfg, Q4_DUPLEX_LANG_ARABIC);
            dcfg.playback_sample_rate = 44100u;
            dcfg.smart_turn_ctx       = st_ctx;
            dcfg.auto_cascade_spec    = false;
            dcfg.event_cb             = ss_duplex_evt_cb;
            dcfg.playback_cb          = ss_duplex_play_cb;
            dcfg.user                 = &obs;

            q4_duplex_engine_t *deng = NULL;
            CHECK(q4_duplex_create(&dcfg, &deng) == Q4_DUPLEX_OK && deng != NULL,
                  "Create Eager Full-Duplex engine wired to live Smart Turn v3");
            if (deng) {
                obs.deng = deng;
                int16_t sp10[160], sil10[160];
                memset(sil10, 0, sizeof(sil10));
                uint64_t off = 0u;

                /* Phase A: User speaks 400 ms -> pauses -> Smart Turn triggers PAUSE_SPECULATE */
                for (int f = 0; f < 40; f++) {
                    gen_speech_10ms(sp10, 160u, off, 0.35f);
                    off += 160u;
                    (void)q4_duplex_push_audio_pcm16(deng, sp10, 160u, 16000u);
                }
                CHECK(q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_SPEAKING,
                      "Duplex transitions IDLE -> SPEAKING on harmonic speech");

                for (int f = 0; f < 60 && q4_duplex_get_state(deng) != Q4_DUPLEX_STATE_PAUSE_SPECULATE; f++) {
                    (void)q4_duplex_push_audio_pcm16(deng, sil10, 160u, 16000u);
                }
                const uint64_t gen_spec = q4_duplex_get_generation(deng);
                CHECK(q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_PAUSE_SPECULATE &&
                      obs.spec_triggers >= 1u && gen_spec > 0u,
                      "Smart Turn EOT triggers eager PAUSE_SPECULATE (gen=%llu, triggers=%u)",
                      (unsigned long long)gen_spec, obs.spec_triggers);

                /* Eagerly run Supertonic-3 Clause-1 synthesis and hold silently (0 leaked samples!) */
                CHECK(q4_duplex_notify_spec_asr_ready(deng, gen_spec, "hello") == Q4_DUPLEX_OK &&
                      q4_duplex_notify_spec_llm_clause1_ready(deng, gen_spec, "alhamdulillah") == Q4_DUPLEX_OK,
                      "Epoch-fenced eager ASR + LLM Clause-1 notifications accepted");

                int16_t *c1_pcm = NULL;
                size_t c1_n = 0u;
                uint32_t c1_sr = 0u;
                CHECK(q4_tts_synthesize_pcm16(
                          aeng->tts,
                          "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F",
                          "ar;style=M1", 0.0f, 0u, false, 0u, &c1_pcm, &c1_n, &c1_sr, NULL) == Q4_AUD_OK &&
                      c1_pcm != NULL && c1_n > 0u,
                      "Eager Supertonic-3 synthesizes Clause-1 silently during PAUSE_SPECULATE");

                if (c1_pcm) {
                    const size_t push_n = (c1_n < 1764u) ? c1_n : 1764u;
                    CHECK(q4_duplex_push_held_tts_pcm16(deng, gen_spec, c1_pcm, push_n, false) == Q4_DUPLEX_OK &&
                          obs.playback_samples == 0u && !obs.leaked_during_spec,
                          "Held Supertonic-3 Clause-1 emits ZERO speaker samples during PAUSE_SPECULATE");
                }

                /* User resumes speaking -> CANCEL_SPECULATION, discard held audio, advance epoch! */
                for (int f = 0; f < 18; f++) {
                    gen_speech_10ms(sp10, 160u, off, 0.38f);
                    off += 160u;
                    (void)q4_duplex_push_audio_pcm16(deng, sp10, 160u, 16000u);
                }
                const uint64_t gen_after_cancel = q4_duplex_get_generation(deng);
                q4_duplex_stats_t st_cancel;
                q4_duplex_get_stats(deng, &st_cancel);
                CHECK(obs.cancels >= 1u &&
                      gen_after_cancel > gen_spec &&
                      q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_SPEAKING &&
                      st_cancel.held_samples_discarded > 0u &&
                      obs.playback_samples == 0u,
                      "Resume-speech cancels eager speculation cleanly (cancels=%u, discarded=%zu, leaked=%zu)",
                      obs.cancels, st_cancel.held_samples_discarded, obs.playback_samples);

                /* Stale gen_spec TTS chunk MUST be rejected */
                if (c1_pcm) {
                    CHECK(q4_duplex_push_held_tts_pcm16(deng, gen_spec, c1_pcm, 160u, false) == Q4_DUPLEX_ERR_STALE_GEN,
                          "Stale-generation Supertonic-3 chunk rejected with Q4_DUPLEX_ERR_STALE_GEN");
                    free(c1_pcm);
                }

                /* Phase B: Real end-of-turn pause -> PAUSE_SPECULATE -> COMMIT_SPEAK ->
                 *          stream live Supertonic-3 44.1 kHz audio -> mid-chunk barge-in abort */
                for (int f = 0; f < 100 && q4_duplex_get_state(deng) != Q4_DUPLEX_STATE_COMMIT_SPEAK; f++) {
                    (void)q4_duplex_push_audio_pcm16(deng, sil10, 160u, 16000u);
                }
                const uint64_t gen_commit = q4_duplex_get_generation(deng);
                CHECK(q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_COMMIT_SPEAK && obs.commits >= 1u,
                      "Smart Turn EOT commits playback (state=%s, commits=%u, gen=%llu)",
                      q4_duplex_state_name(q4_duplex_get_state(deng)),
                      obs.commits, (unsigned long long)gen_commit);

                ss_duplex_feed_ctx_t fc = { deng, gen_commit, 0u, 2u };
                int sstream_rc = q4_tts_synthesize_pcm16_stream(
                    aeng->tts,
                    "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F "
                    "\xD9\x84\xD9\x90\xD9\x84\xD9\x8E\xD9\x91\xD9\x87\xD9\x90",
                    "ar;style=F1", 0.85f, 0u, false, 0u,
                    ss_duplex_tts_stream_cb, &fc, NULL);
                CHECK(sstream_rc == Q4_AUD_OK &&
                      fc.chunks_pushed == 2u &&
                      obs.playback_samples > 0u &&
                      obs.barge_ins >= 1u &&
                      obs.last_barge_ms < 10.0 &&
                      q4_duplex_is_aborted(deng) &&
                      q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_IDLE,
                      "Live Supertonic-3 commit stream emits playback then aborts mid-chunk on BARGE_IN "
                      "(chunks=%u, played=%zu, barge_ms=%.3f, state=%s)",
                      fc.chunks_pushed, obs.playback_samples, obs.last_barge_ms,
                      q4_duplex_state_name(q4_duplex_get_state(deng)));

                q4_duplex_destroy(deng);
            }
        }
    }

    /* ---------------------------------------------------------------------
     * Test 4: Concurrent Multi-Threaded TSan Stress (Supertonic-3 + Smart Turn v3)
     * --------------------------------------------------------------------- */
    if (st_ctx) {
        pthread_t th[4];
        ss_tsan_arg_t args[4];
        bool created[4] = { false, false, false, false };
        for (int i = 0; i < 4; i++) {
            args[i].st3_path  = st3_path;
            args[i].st_ctx    = st_ctx;
            args[i].worker_id = i;
            args[i].ok        = false;
            created[i] = (pthread_create(&th[i], NULL, ss_tsan_worker, &args[i]) == 0);
        }
        bool all_ok = true;
        for (int i = 0; i < 4; i++) {
            if (created[i]) pthread_join(th[i], NULL);
            all_ok &= (created[i] && args[i].ok);
        }
        CHECK(all_ok, "4-thread concurrent Supertonic-3 + Smart Turn v3 TSan stress passes with 0 races");
    }

    q4_audio_engine_close(aeng);
    q4_smart_turn_close(st_ctx);
    unlink(st3_path);
    unlink(q4st_hi_path);

    printf("\n=== Harmony V8 Audio Superstack E2E Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
