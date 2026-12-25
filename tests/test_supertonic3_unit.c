/* SPDX-License-Identifier: Apache-2.0
 *
 * test_supertonic3_unit.c — Standalone Pure-C11 Verification, Parity, Fuzz,
 *                           TSan, and Benchmark Suite for Supertone/supertonic-3
 *                           (`Q4AU` v1 `model_kind = 5`, Zero ONNXRuntime).
 *
 * Tests:
 *   1. Header / geometry / BigScience Open RAIL-M notice / 10 voices / 31+1 langs / 10 tags
 *   2. Multilingual UTF-8 + Arabic NFKD/Tashkeel + expression-tag normalizer & encoder parity
 *   3. Exact Python NumPy <-> C11 numerical parity (duration, latent, 44.1 kHz PCM)
 *   4. End-to-end FP32 / PCM16 / 44.1 kHz RIFF-WAV / 16 kHz & 24 kHz resampling / all voices & tags
 *   5. 50 Hz streaming callback (0-ULP parity vs batch) + callback & atomic barge-in abort
 *   6. 17 structural & cryptographic malformed `.q4aud` fuzz rejection cases (fail-closed)
 *   7. Multi-threaded TSan stress test (concurrent contexts + 4T GEMM + atomic abort + MADV_DONTNEED)
 *   8. Latency & RTF benchmark (synthetic-mini + optional `--real-pack` 99.2M weights)
 */

#define _GNU_SOURCE
#include "q4_tts_supertonic3.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* =========================================================================
 * 1. Minimal Assertion & Reporting Harness
 * ========================================================================= */

static int g_tests_passed = 0;
static int g_tests_failed = 0;

#define ST3_CHECK(cond, msg, ...)                                                    \
    do {                                                                             \
        if (!(cond)) {                                                               \
            fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __func__, __LINE__,           \
                    ##__VA_ARGS__);                                                  \
            g_tests_failed++;                                                        \
            return false;                                                            \
        }                                                                            \
    } while (0)

#define ST3_RUN(fn, ...)                                                             \
    do {                                                                             \
        fprintf(stdout, "[RUN ] %s\n", #fn);                                         \
        fflush(stdout);                                                              \
        if (fn(__VA_ARGS__)) {                                                       \
            fprintf(stdout, "[PASS] %s\n", #fn);                                     \
            g_tests_passed++;                                                        \
        } else {                                                                     \
            fprintf(stderr, "[FAIL] %s\n", #fn);                                     \
        }                                                                            \
    } while (0)

/* =========================================================================
 * 2. Self-Contained File I/O & SHA-256 (For Re-Signing Structural Fuzz Packs)
 * ========================================================================= */

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    long sz = ftell(fp);
    if (sz < 0) {
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    if (sz > 0 && fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) {
        free(buf);
        fclose(fp);
        return NULL;
    }
    buf[sz] = 0u;
    fclose(fp);
    *out_len = (size_t)sz;
    return buf;
}

static bool write_entire_file(const char *path, const uint8_t *data, size_t len) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    bool ok = (len == 0u) || (fwrite(data, 1u, len, fp) == len);
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static inline uint32_t test_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void test_sha256(const uint8_t *data, size_t len, uint8_t out32[32]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const size_t full = len & ~(size_t)63u;
    for (size_t off = 0u; off <= full; off += 64u) {
        uint8_t tail[128];
        const uint8_t *blk = NULL;
        size_t n_blocks = 1u;
        if (off < full) {
            blk = data + off;
        } else {
            memset(tail, 0, sizeof(tail));
            const size_t rem = len - full;
            if (rem > 0u) memcpy(tail, data + full, rem);
            tail[rem] = 0x80u;
            const size_t pad_len = (rem < 56u) ? 64u : 128u;
            const uint64_t bit_len = (uint64_t)len * 8ULL;
            for (int i = 0; i < 8; i++) {
                tail[pad_len - 1u - (size_t)i] = (uint8_t)((bit_len >> (i * 8)) & 0xFFu);
            }
            blk = tail;
            n_blocks = pad_len / 64u;
        }
        for (size_t bi = 0u; bi < n_blocks; bi++) {
            const uint8_t *b = blk + bi * 64u;
            uint32_t w[64];
            for (int i = 0; i < 16; i++) {
                w[i] = ((uint32_t)b[i * 4 + 0] << 24) |
                       ((uint32_t)b[i * 4 + 1] << 16) |
                       ((uint32_t)b[i * 4 + 2] << 8)  |
                       ((uint32_t)b[i * 4 + 3]);
            }
            for (int i = 16; i < 64; i++) {
                uint32_t s0 = test_rotr32(w[i - 15], 7u) ^ test_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
                uint32_t s1 = test_rotr32(w[i - 2], 17u) ^ test_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16] + s0 + w[i - 7] + s1;
            }
            uint32_t a0 = st[0], a1 = st[1], a2 = st[2], a3 = st[3];
            uint32_t a4 = st[4], a5 = st[5], a6 = st[6], a7 = st[7];
            for (int i = 0; i < 64; i++) {
                uint32_t S1  = test_rotr32(a4, 6u) ^ test_rotr32(a4, 11u) ^ test_rotr32(a4, 25u);
                uint32_t ch  = (a4 & a5) ^ ((~a4) & a6);
                uint32_t t1  = a7 + S1 + ch + k[i] + w[i];
                uint32_t S0  = test_rotr32(a0, 2u) ^ test_rotr32(a0, 13u) ^ test_rotr32(a0, 22u);
                uint32_t maj = (a0 & a1) ^ (a0 & a2) ^ (a1 & a2);
                uint32_t t2  = S0 + maj;
                a7 = a6; a6 = a5; a5 = a4; a4 = a3 + t1;
                a3 = a2; a2 = a1; a1 = a0; a0 = t1 + t2;
            }
            st[0] += a0; st[1] += a1; st[2] += a2; st[3] += a3;
            st[4] += a4; st[5] += a5; st[6] += a6; st[7] += a7;
        }
    }
    for (int i = 0; i < 8; i++) {
        out32[i * 4 + 0] = (uint8_t)(st[i] >> 24);
        out32[i * 4 + 1] = (uint8_t)(st[i] >> 16);
        out32[i * 4 + 2] = (uint8_t)(st[i] >> 8);
        out32[i * 4 + 3] = (uint8_t)(st[i]);
    }
}

static void resign_q4aud(uint8_t *buf, size_t len) {
    if (len < Q4_AUD_HEADER_BYTES) return;
    q4_audio_header_t hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    hdr.flags |= Q4_AUD_FLAG_HAS_SHA256;
    test_sha256(buf + Q4_AUD_HEADER_BYTES, len - Q4_AUD_HEADER_BYTES, hdr.sha256);
    memcpy(buf, &hdr, sizeof(hdr));
}

/* =========================================================================
 * 3. Minimal Zero-Dependency Parity JSON Fixture Parser
 * ========================================================================= */

typedef struct {
    char      name[32];
    char      text[256];
    char      lang[16];
    char      voice[16];
    uint32_t *text_ids;
    size_t    n_text_ids;
    float     duration_sec;
    float    *latent;
    size_t    n_latent;
    float    *pcm;
    size_t    n_pcm;
} parity_case_t;

typedef struct {
    char name[32];
    char lang[16];
    char input[256];
    char expected[512];
} norm_parity_case_t;

typedef struct {
    uint32_t           T_lat;
    uint32_t           C_lat;
    uint32_t           steps;
    float              speed;
    float             *z0;
    size_t             n_z0;
    norm_parity_case_t norm_cases[24];
    size_t             n_norm_cases;
    parity_case_t      cases[2];
    size_t             n_cases;
} parity_fixture_t;

static void parity_fixture_free(parity_fixture_t *fx) {
    free(fx->z0);
    for (size_t i = 0u; i < 2u; i++) {
        free(fx->cases[i].text_ids);
        free(fx->cases[i].latent);
        free(fx->cases[i].pcm);
    }
    memset(fx, 0, sizeof(*fx));
}

static const char *json_find_key_in(const char *start, const char *end, const char *key) {
    char pat[128];
    int n = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (n <= 0 || (size_t)n >= sizeof(pat)) return NULL;
    const char *p = start;
    while (p < end) {
        const char *hit = strstr(p, pat);
        if (!hit || hit >= end) return NULL;
        const char *q = hit + (size_t)n;
        while (q < end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
        if (q < end && *q == ':') {
            q++;
            while (q < end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) q++;
            return q;
        }
        p = hit + 1;
    }
    return NULL;
}

static bool json_parse_u32(const char *s, const char *e, const char *key, uint32_t *out) {
    const char *v = json_find_key_in(s, e, key);
    if (!v) return false;
    char *ep = NULL;
    unsigned long val = strtoul(v, &ep, 10);
    if (ep == v) return false;
    *out = (uint32_t)val;
    return true;
}

static bool json_parse_f32(const char *s, const char *e, const char *key, float *out) {
    const char *v = json_find_key_in(s, e, key);
    if (!v) return false;
    char *ep = NULL;
    double val = strtod(v, &ep);
    if (ep == v) return false;
    *out = (float)val;
    return true;
}

static bool json_parse_str(const char *s, const char *e, const char *key, char *out, size_t cap) {
    const char *v = json_find_key_in(s, e, key);
    if (!v || *v != '"') return false;
    v++;
    size_t len = 0u;
    while (v < e && *v != '"') {
        if (*v == '\\' && v + 1 < e) {
            v++;
            if (*v == 'u' && v + 4 < e) {
                /* Decode \uXXXX JSON escape into UTF-8 (Arabic characters in json.dumps) */
                char hex[5];
                memcpy(hex, v + 1, 4u);
                hex[4] = '\0';
                uint32_t cp = (uint32_t)strtoul(hex, NULL, 16);
                if (cp < 0x80u) {
                    if (len + 1u < cap) out[len++] = (char)cp;
                } else if (cp < 0x800u) {
                    if (len + 2u < cap) {
                        out[len++] = (char)(0xC0u | (cp >> 6));
                        out[len++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                } else {
                    if (len + 3u < cap) {
                        out[len++] = (char)(0xE0u | (cp >> 12));
                        out[len++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
                        out[len++] = (char)(0x80u | (cp & 0x3Fu));
                    }
                }
                v += 5;
                continue;
            }
        }
        if (len + 1u < cap) out[len++] = *v;
        v++;
    }
    out[len] = '\0';
    return (v < e && *v == '"');
}

static bool json_parse_f32_array(const char *s, const char *e, const char *key,
                                 float **out_arr, size_t *out_n) {
    const char *v = json_find_key_in(s, e, key);
    if (!v || *v != '[') return false;
    v++;
    size_t cap = 64u, n = 0u;
    float *arr = (float *)malloc(cap * sizeof(float));
    if (!arr) return false;
    while (v < e) {
        while (v < e && (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n' || *v == ',')) v++;
        if (v >= e || *v == ']') break;
        char *ep = NULL;
        double val = strtod(v, &ep);
        if (ep == v) {
            free(arr);
            return false;
        }
        if (n == cap) {
            cap *= 2u;
            float *tmp = (float *)realloc(arr, cap * sizeof(float));
            if (!tmp) {
                free(arr);
                return false;
            }
            arr = tmp;
        }
        arr[n++] = (float)val;
        v = ep;
    }
    *out_arr = arr;
    *out_n = n;
    return true;
}

static bool json_parse_u32_array(const char *s, const char *e, const char *key,
                                 uint32_t **out_arr, size_t *out_n) {
    const char *v = json_find_key_in(s, e, key);
    if (!v || *v != '[') return false;
    v++;
    size_t cap = 64u, n = 0u;
    uint32_t *arr = (uint32_t *)malloc(cap * sizeof(uint32_t));
    if (!arr) return false;
    while (v < e) {
        while (v < e && (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n' || *v == ',')) v++;
        if (v >= e || *v == ']') break;
        char *ep = NULL;
        unsigned long val = strtoul(v, &ep, 10);
        if (ep == v) {
            free(arr);
            return false;
        }
        if (n == cap) {
            cap *= 2u;
            uint32_t *tmp = (uint32_t *)realloc(arr, cap * sizeof(uint32_t));
            if (!tmp) {
                free(arr);
                return false;
            }
            arr = tmp;
        }
        arr[n++] = (uint32_t)val;
        v = ep;
    }
    *out_arr = arr;
    *out_n = n;
    return true;
}

static bool load_parity_fixture(const char *json_path, parity_fixture_t *fx) {
    memset(fx, 0, sizeof(*fx));
    size_t len = 0u;
    uint8_t *raw = read_entire_file(json_path, &len);
    if (!raw) return false;
    const char *s = (const char *)raw;
    const char *e = s + len;

    bool ok = json_parse_u32(s, e, "T_lat", &fx->T_lat) &&
              json_parse_u32(s, e, "C_lat", &fx->C_lat) &&
              json_parse_u32(s, e, "steps", &fx->steps) &&
              json_parse_f32(s, e, "speed", &fx->speed) &&
              json_parse_f32_array(s, e, "z0", &fx->z0, &fx->n_z0);
    if (!ok) {
        free(raw);
        parity_fixture_free(fx);
        return false;
    }

    /* Optional multilingual NFKD + CCC normalization parity cases */
    const char *nc = json_find_key_in(s, e, "norm_cases");
    if (nc && *nc == '[') {
        const char *np = nc + 1;
        while (np < e && fx->n_norm_cases < 24u) {
            const char *os = strchr(np, '{');
            const char *arr_end = strchr(np, ']');
            if (!os || os >= e || (arr_end && arr_end < os)) break;
            int depth = 0;
            bool in_str = false;
            const char *q = os;
            while (q < e) {
                if (*q == '"' && (q == os || q[-1] != '\\')) in_str = !in_str;
                if (!in_str) {
                    if (*q == '{') depth++;
                    else if (*q == '}') {
                        depth--;
                        if (depth == 0) break;
                    }
                }
                q++;
            }
            if (q >= e || depth != 0) break;
            norm_parity_case_t *nc_item = &fx->norm_cases[fx->n_norm_cases];
            if (json_parse_str(os, q + 1, "name", nc_item->name, sizeof(nc_item->name)) &&
                json_parse_str(os, q + 1, "lang", nc_item->lang, sizeof(nc_item->lang)) &&
                json_parse_str(os, q + 1, "input", nc_item->input, sizeof(nc_item->input)) &&
                json_parse_str(os, q + 1, "expected", nc_item->expected, sizeof(nc_item->expected))) {
                fx->n_norm_cases++;
            }
            np = q + 1;
        }
    }

    const char *cases = json_find_key_in(s, e, "cases");
    if (!cases || *cases != '[') {
        free(raw);
        parity_fixture_free(fx);
        return false;
    }

    const char *p = cases + 1;
    while (p < e && fx->n_cases < 2u) {
        const char *obj_s = strchr(p, '{');
        if (!obj_s || obj_s >= e) break;
        /* Match balanced braces */
        int depth = 0;
        bool in_str = false;
        const char *q = obj_s;
        while (q < e) {
            if (*q == '"' && (q == obj_s || q[-1] != '\\')) in_str = !in_str;
            if (!in_str) {
                if (*q == '{') depth++;
                else if (*q == '}') {
                    depth--;
                    if (depth == 0) break;
                }
            }
            q++;
        }
        if (q >= e || depth != 0) break;
        parity_case_t *c = &fx->cases[fx->n_cases];
        bool cok = json_parse_str(obj_s, q + 1, "name", c->name, sizeof(c->name)) &&
                   json_parse_str(obj_s, q + 1, "text", c->text, sizeof(c->text)) &&
                   json_parse_str(obj_s, q + 1, "lang", c->lang, sizeof(c->lang)) &&
                   json_parse_str(obj_s, q + 1, "voice", c->voice, sizeof(c->voice)) &&
                   json_parse_u32_array(obj_s, q + 1, "text_ids", &c->text_ids, &c->n_text_ids) &&
                   json_parse_f32(obj_s, q + 1, "duration_sec", &c->duration_sec) &&
                   json_parse_f32_array(obj_s, q + 1, "latent", &c->latent, &c->n_latent) &&
                   json_parse_f32_array(obj_s, q + 1, "pcm", &c->pcm, &c->n_pcm);
        if (!cok) {
            free(raw);
            parity_fixture_free(fx);
            return false;
        }
        fx->n_cases++;
        p = q + 1;
    }

    free(raw);
    return fx->n_cases == 2u;
}

/* =========================================================================
 * 4. Numerical Metrics Helpers
 * ========================================================================= */

static double vec_cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static float vec_max_abs_err(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static bool pcm_f32_is_finite_and_active(const float *x, size_t n, float *out_peak, float *out_rms) {
    if (!x || n == 0u) return false;
    float peak = 0.0f;
    double sum2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(x[i])) return false;
        float a = fabsf(x[i]);
        if (a > peak) peak = a;
        sum2 += (double)x[i] * (double)x[i];
    }
    if (out_peak) *out_peak = peak;
    if (out_rms) *out_rms = (float)sqrt(sum2 / (double)n);
    return peak > 1e-5f;
}

/* =========================================================================
 * 5. Test 1: Metadata, Geometry, Voices, Languages, Tags & Open RAIL-M
 * ========================================================================= */

static bool test_metadata_and_introspection(const char *f32_pack, const char *q8_pack) {
    char err[256] = {0};
    q4_tts_st3_ctx_t *ctx_f32 = NULL;
    q4_tts_st3_ctx_t *ctx_q8 = NULL;

    ST3_CHECK(q4_tts_supertonic3_open(f32_pack, true, 1, &ctx_f32, err, sizeof(err)) == Q4_AUD_OK,
              "open f32 failed: %s", err);
    ST3_CHECK(q4_tts_supertonic3_open(q8_pack, true, 2, &ctx_q8, err, sizeof(err)) == Q4_AUD_OK,
              "open q8 failed: %s", err);

    q4_tts_st3_geom_t g;
    ST3_CHECK(q4_tts_supertonic3_get_geom(ctx_q8, &g), "get_geom failed");
    ST3_CHECK(g.sample_rate == Q4_ST3_SAMPLE_RATE, "unexpected sr=%u", g.sample_rate);
    ST3_CHECK(g.n_voices == Q4_ST3_NUM_VOICES, "unexpected n_voices=%u", g.n_voices);
    ST3_CHECK(g.has_open_rail_m_notice, "missing Open RAIL-M notice flag");
    ST3_CHECK(g.sha256_verified, "sha256_verified should be true");
    ST3_CHECK(g.file_size > Q4_AUD_HEADER_BYTES, "invalid file_size");
    ST3_CHECK(fabsf(g.normalizer_scale - 0.25f) < 1e-6f, "unexpected normalizer_scale=%f", g.normalizer_scale);
    ST3_CHECK(fabsf(g.cfg_scale - 3.0f) < 1e-6f, "unexpected cfg_scale=%f", g.cfg_scale);

    const char *mname = q4_tts_supertonic3_model_name(ctx_q8);
    ST3_CHECK(mname && strstr(mname, "supertonic-3") != NULL, "bad model_name=%s", mname ? mname : "NULL");

    const char *notice = q4_tts_supertonic3_license_notice(ctx_q8);
    ST3_CHECK(notice && strstr(notice, "Attachment A") != NULL && strstr(notice, "RAIL-M") != NULL,
              "bad license notice");

    const char *voices[16];
    uint32_t nv = q4_tts_supertonic3_list_voices(ctx_q8, voices, 16u);
    ST3_CHECK(nv == 10u, "expected 10 voices, got %u", nv);
    static const char *const exp_voices[10] = {
        "M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"
    };
    for (uint32_t i = 0u; i < 10u; i++) {
        ST3_CHECK(strcmp(voices[i], exp_voices[i]) == 0, "voice[%u]=%s != %s", i, voices[i], exp_voices[i]);
    }

    static const char *const ok_langs[] = {
        "en", "ar", "ko", "ja", "fr", "de", "es", "ru", "hi", "tr", "vi", "na"
    };
    for (size_t i = 0u; i < sizeof(ok_langs) / sizeof(ok_langs[0]); i++) {
        ST3_CHECK(q4_tts_supertonic3_is_lang_supported(ok_langs[i]), "lang %s rejected", ok_langs[i]);
    }
    ST3_CHECK(!q4_tts_supertonic3_is_lang_supported("zz"), "zz should fail");
    ST3_CHECK(!q4_tts_supertonic3_is_lang_supported(""), "empty lang should fail");
    ST3_CHECK(!q4_tts_supertonic3_is_lang_supported(NULL), "NULL lang should fail");

    static const char *const expr_tags[Q4_ST3_NUM_EXPR_TAGS] = {
        "<laugh>", "<breath>", "<sigh>", "<cough>", "<yawn>",
        "<gasp>", "<scream>", "<throatclear>", "<surprise>", "<sad>"
    };
    for (size_t i = 0u; i < Q4_ST3_NUM_EXPR_TAGS; i++) {
        ST3_CHECK(q4_tts_supertonic3_is_expr_tag_supported(expr_tags[i]), "tag %s rejected", expr_tags[i]);
    }
    ST3_CHECK(!q4_tts_supertonic3_is_expr_tag_supported("<unknown>"), "unknown tag accepted");
    ST3_CHECK(!q4_tts_supertonic3_is_expr_tag_supported(NULL), "NULL tag accepted");

    q4_tts_st3_params_t dp;
    q4_tts_supertonic3_default_params(&dp);
    ST3_CHECK(strcmp(dp.voice, "M1") == 0, "default voice mismatch");
    ST3_CHECK(strcmp(dp.lang, "na") == 0, "default lang mismatch");
    ST3_CHECK(Q4_ST3_DEFAULT_STEPS == 5u && dp.steps == 5u,
              "default steps must be 5 (Colab L4 sweet spot), got %u", dp.steps);

    q4_tts_supertonic3_close(ctx_f32);
    q4_tts_supertonic3_close(ctx_q8);
    return true;
}

/* =========================================================================
 * 6. Test 2: Multilingual Normalizer & Char-ID Encoder Parity
 * ========================================================================= */

static bool test_normalizer_and_encoder(const char *f32_pack, const parity_fixture_t *fx) {
    char err[256] = {0};
    q4_tts_st3_ctx_t *ctx = NULL;
    ST3_CHECK(q4_tts_supertonic3_open(f32_pack, true, 1, &ctx, err, sizeof(err)) == Q4_AUD_OK,
              "open failed: %s", err);

    /* English normalization + punctuation + inline tag + smart quotes/emoji */
    char norm[512];
    ST3_CHECK(q4_tts_supertonic3_normalize_text("  Hello \xE2\x80\x9Cworld\xE2\x80\x9D <laugh> \xF0\x9F\x98\x80  ",
                                                "en", norm, sizeof(norm)) == Q4_AUD_OK,
              "en normalize failed");
    ST3_CHECK(strstr(norm, "<en>") == norm, "missing <en> prefix: %s", norm);
    ST3_CHECK(strstr(norm, "</en>") != NULL, "missing </en> suffix: %s", norm);
    ST3_CHECK(strstr(norm, "<laugh>") != NULL, "lost <laugh> tag: %s", norm);
    ST3_CHECK(strstr(norm, "\xF0\x9F\x98\x80") == NULL, "emoji not stripped: %s", norm);

    /* Arabic NFKD decomposition of Alef with Hamza Above (U+0623 -> U+0627 + U+0654) */
    const char *ar_in = "\xD8\xA3\xD9\x87\xD9\x84\xD8\xA7\xD9\x8B <breath>"; /* أهلاً <breath> */
    ST3_CHECK(q4_tts_supertonic3_normalize_text(ar_in, "ar", norm, sizeof(norm)) == Q4_AUD_OK,
              "ar normalize failed");
    ST3_CHECK(strstr(norm, "<ar>") == norm, "missing <ar> prefix");
    ST3_CHECK(strstr(norm, "\xD8\xA7\xD9\x94") != NULL, "Arabic U+0623 NFKD decomposition missing");
    ST3_CHECK(strstr(norm, "<breath>") != NULL, "lost <breath> tag in Arabic");

    /* Colab L4 catch: Quranic Alif Wasla U+0671 (ٱ) & presentation forms U+FB50/U+FB51 fold -> U+0627 (ا) */
    {
        /* ٱلْحَمْدُ لِلَّهِ (U+0671 + ل + ْ + ح + َ + م + ْ + د + ُ + ' ' + ل + ِ + ل + َ + ّ + ه + ِ) */
        const char *ar_wasla =
            "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F "
            "\xD9\x84\xD9\x90\xD9\x84\xD9\x8E\xD9\x91\xD9\x87\xD9\x90";
        /* الْحَمْدُ لِلَّهِ (plain Alif U+0627) */
        const char *ar_plain =
            "\xD8\xA7\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F "
            "\xD9\x84\xD9\x90\xD9\x84\xD9\x8E\xD9\x91\xD9\x87\xD9\x90";
        char norm_w[512], norm_p[512];
        ST3_CHECK(q4_tts_supertonic3_normalize_text(ar_wasla, "ar", norm_w, sizeof(norm_w)) == Q4_AUD_OK,
                  "Alif Wasla normalize failed");
        ST3_CHECK(q4_tts_supertonic3_normalize_text(ar_plain, "ar", norm_p, sizeof(norm_p)) == Q4_AUD_OK,
                  "plain Alif normalize failed");
        ST3_CHECK(strstr(norm_w, "\xD9\xB1") == NULL, "U+0671 Alif Wasla leaked into normalized text: %s", norm_w);
        ST3_CHECK(strstr(norm_w, "\xD8\xA7") != NULL, "folded U+0627 Alif missing from normalized text: %s", norm_w);
        ST3_CHECK(strcmp(norm_w, norm_p) == 0,
                  "U+0671 normalized output differs from U+0627 ('%s' != '%s')", norm_w, norm_p);

        /* Presentation forms U+FB50 (ﭐ) and U+FB51 (ﭑ) NFKD->U+0671->U+0627 */
        char norm_pf[128];
        ST3_CHECK(q4_tts_supertonic3_normalize_text("\xEF\xAD\x90\xEF\xAD\x91", "ar", norm_pf, sizeof(norm_pf)) == Q4_AUD_OK,
                  "U+FB50/FB51 normalize failed");
        ST3_CHECK(strcmp(norm_pf, "<ar>\xD8\xA7\xD8\xA7.</ar>") == 0,
                  "U+FB50/FB51 did not fold to U+0627: %s", norm_pf);

        uint32_t ids_w[256], ids_p[256];
        size_t nw = 0u, np = 0u;
        ST3_CHECK(q4_tts_supertonic3_encode_text(ctx, ar_wasla, "ar", ids_w, 256u, &nw) == Q4_AUD_OK,
                  "encode Alif Wasla failed");
        ST3_CHECK(q4_tts_supertonic3_encode_text(ctx, ar_plain, "ar", ids_p, 256u, &np) == Q4_AUD_OK,
                  "encode plain Alif failed");
        ST3_CHECK(nw == np && nw > 0u && memcmp(ids_w, ids_p, nw * sizeof(uint32_t)) == 0,
                  "U+0671 encoded IDs (%zu) != U+0627 encoded IDs (%zu)", nw, np);
    }

    /* Invalid lang rejection */
    ST3_CHECK(q4_tts_supertonic3_normalize_text("Hello", "xx", norm, sizeof(norm)) == Q4_AUD_ERR_UNSUP,
              "unsupported lang should return Q4_AUD_ERR_UNSUP");

    /* Full 31-language NFKD + CCC + multi-space punct exact byte-for-byte Python parity */
    ST3_CHECK(fx->n_norm_cases >= 13u, "missing norm_cases in parity fixture (%zu)", fx->n_norm_cases);
    for (size_t ni = 0u; ni < fx->n_norm_cases; ni++) {
        const norm_parity_case_t *nc = &fx->norm_cases[ni];
        char got[512];
        int nrc = q4_tts_supertonic3_normalize_text(nc->input, nc->lang, got, sizeof(got));
        if (nrc != Q4_AUD_OK || strcmp(got, nc->expected) != 0) {
            q4_tts_supertonic3_close(ctx);
            ST3_CHECK(false, "norm parity %s (%s) mismatch: rc=%d got='%s' exp='%s'",
                      nc->name, nc->lang, nrc, got, nc->expected);
        }
    }
    fprintf(stdout, "  [INFO] 31-lang NFKD+CCC normalizer parity: %zu/%zu exact UTF-8 matches\n",
            fx->n_norm_cases, fx->n_norm_cases);

    /* Exact token-for-token char-id parity against Python fixture (EN + AR) */
    for (size_t ci = 0u; ci < fx->n_cases; ci++) {
        const parity_case_t *c = &fx->cases[ci];
        uint32_t ids[512];
        size_t n_ids = 0u;
        ST3_CHECK(q4_tts_supertonic3_encode_text(ctx, c->text, c->lang, ids, 512u, &n_ids) == Q4_AUD_OK,
                  "encode_text failed on %s", c->name);
        ST3_CHECK(n_ids == c->n_text_ids, "%s: n_ids %zu != ref %zu", c->name, n_ids, c->n_text_ids);
        for (size_t i = 0u; i < n_ids; i++) {
            ST3_CHECK(ids[i] == c->text_ids[i], "%s: id[%zu] = %u != ref %u",
                      c->name, i, ids[i], c->text_ids[i]);
        }
        fprintf(stdout, "  [INFO] encoder parity %s: %zu/%zu exact IDs match\n",
                c->name, n_ids, c->n_text_ids);
    }

    q4_tts_supertonic3_close(ctx);
    return true;
}

/* =========================================================================
 * 7. Test 3: Exact Python NumPy <-> C11 Numerical Parity (F32 & Q8_0)
 * ========================================================================= */

static bool test_exact_python_c11_parity(const char *f32_pack,
                                         const char *q8_pack,
                                         const parity_fixture_t *fx) {
    char err[256] = {0};
    q4_tts_st3_ctx_t *ctx_f32_1t = NULL;
    q4_tts_st3_ctx_t *ctx_f32_4t = NULL;
    q4_tts_st3_ctx_t *ctx_q8     = NULL;

    ST3_CHECK(q4_tts_supertonic3_open(f32_pack, true, 1, &ctx_f32_1t, err, sizeof(err)) == Q4_AUD_OK,
              "open f32 1t failed: %s", err);
    ST3_CHECK(q4_tts_supertonic3_open(f32_pack, true, 4, &ctx_f32_4t, err, sizeof(err)) == Q4_AUD_OK,
              "open f32 4t failed: %s", err);
    ST3_CHECK(q4_tts_supertonic3_open(q8_pack, true, 4, &ctx_q8, err, sizeof(err)) == Q4_AUD_OK,
              "open q8 4t failed: %s", err);

    const size_t lat_elems = (size_t)fx->T_lat * (size_t)fx->C_lat;
    ST3_CHECK(fx->n_z0 == lat_elems, "z0 size mismatch %zu vs %zu", fx->n_z0, lat_elems);

    float *lat_1t = (float *)calloc(lat_elems, sizeof(float));
    float *lat_4t = (float *)calloc(lat_elems, sizeof(float));
    float *lat_q8 = (float *)calloc(lat_elems, sizeof(float));
    if (!lat_1t || !lat_4t || !lat_q8) {
        free(lat_1t);
        free(lat_4t);
        free(lat_q8);
        q4_tts_supertonic3_close(ctx_f32_1t);
        q4_tts_supertonic3_close(ctx_f32_4t);
        q4_tts_supertonic3_close(ctx_q8);
        ST3_CHECK(false, "OOM");
    }

    for (size_t ci = 0u; ci < fx->n_cases; ci++) {
        const parity_case_t *c = &fx->cases[ci];
        float dur_1t = 0.0f, dur_4t = 0.0f, dur_q8 = 0.0f;
        float *pcm_1t = NULL, *pcm_4t = NULL, *pcm_q8 = NULL;
        size_t n_1t = 0u, n_4t = 0u, n_q8 = 0u;

        int rc1 = q4_tts_supertonic3_forward_parity(
            ctx_f32_1t, c->text_ids, c->n_text_ids, c->voice, fx->speed, fx->steps,
            fx->z0, fx->T_lat, &dur_1t, lat_1t, &pcm_1t, &n_1t);
        int rc4 = q4_tts_supertonic3_forward_parity(
            ctx_f32_4t, c->text_ids, c->n_text_ids, c->voice, fx->speed, fx->steps,
            fx->z0, fx->T_lat, &dur_4t, lat_4t, &pcm_4t, &n_4t);
        int rcq = q4_tts_supertonic3_forward_parity(
            ctx_q8, c->text_ids, c->n_text_ids, c->voice, fx->speed, fx->steps,
            fx->z0, fx->T_lat, &dur_q8, lat_q8, &pcm_q8, &n_q8);

        if (rc1 != Q4_AUD_OK || rc4 != Q4_AUD_OK || rcq != Q4_AUD_OK ||
            n_1t != c->n_pcm || n_4t != c->n_pcm || n_q8 != c->n_pcm) {
            free(pcm_1t);
            free(pcm_4t);
            free(pcm_q8);
            free(lat_1t);
            free(lat_4t);
            free(lat_q8);
            q4_tts_supertonic3_close(ctx_f32_1t);
            q4_tts_supertonic3_close(ctx_f32_4t);
            q4_tts_supertonic3_close(ctx_q8);
            ST3_CHECK(false, "%s: forward_parity failed (%d,%d,%d) or n_pcm mismatch (%zu,%zu,%zu vs %zu)",
                      c->name, rc1, rc4, rcq, n_1t, n_4t, n_q8, c->n_pcm);
        }

        const float dur_err = fabsf(dur_1t - c->duration_sec);
        const float lat_err = vec_max_abs_err(lat_1t, c->latent, lat_elems);
        const float pcm_err = vec_max_abs_err(pcm_1t, c->pcm, n_1t);
        const double pcm_cos = vec_cosine_sim(pcm_1t, c->pcm, n_1t);
        const float mt_err  = vec_max_abs_err(pcm_1t, pcm_4t, n_1t);

        const double q8_lat_cos = vec_cosine_sim(lat_q8, c->latent, lat_elems);
        const double q8_pcm_cos = vec_cosine_sim(pcm_q8, c->pcm, n_q8);
        const float q8_dur_rel  = fabsf(dur_q8 - c->duration_sec) / fmaxf(c->duration_sec, 1e-4f);

        fprintf(stdout,
                "  [INFO] parity %s: F32 dur_err=%.2e lat_err=%.2e pcm_err=%.2e cos=%.7f mt_err=%.2e | "
                "Q8 dur_rel=%.3f lat_cos=%.5f pcm_cos=%.5f\n",
                c->name, dur_err, lat_err, pcm_err, pcm_cos, mt_err,
                q8_dur_rel, q8_lat_cos, q8_pcm_cos);

        bool pass_case = (dur_err < 1e-4f) && (lat_err < 1e-4f) &&
                         (pcm_err < 5e-4f) && (pcm_cos > 0.99999) &&
                         (mt_err < 1e-5f) &&
                         (q8_dur_rel < 0.10f) && (q8_lat_cos > 0.99) && (q8_pcm_cos > 0.98);
        free(pcm_1t);
        free(pcm_4t);
        free(pcm_q8);
        if (!pass_case) {
            free(lat_1t);
            free(lat_4t);
            free(lat_q8);
            q4_tts_supertonic3_close(ctx_f32_1t);
            q4_tts_supertonic3_close(ctx_f32_4t);
            q4_tts_supertonic3_close(ctx_q8);
            ST3_CHECK(false, "%s: parity threshold failed", c->name);
        }
    }

    /* Subnormal activation stability guard (1e-38f z0 -> finite, zero +INF/NaN in Q8 quantizer) */
    {
        float *z_sub = (float *)calloc(lat_elems, sizeof(float));
        if (!z_sub) {
            free(lat_1t); free(lat_4t); free(lat_q8);
            q4_tts_supertonic3_close(ctx_f32_1t);
            q4_tts_supertonic3_close(ctx_f32_4t);
            q4_tts_supertonic3_close(ctx_q8);
            ST3_CHECK(false, "OOM");
        }
        for (size_t i = 0u; i < lat_elems; i++) z_sub[i] = ((i & 1u) ? 1.0f : -1.0f) * 1e-38f;
        float dur_sub = 0.0f;
        float *pcm_sub = NULL;
        size_t n_sub = 0u;
        int rc_sub = q4_tts_supertonic3_forward_parity(
            ctx_q8, fx->cases[0].text_ids, fx->cases[0].n_text_ids, "M1", fx->speed, fx->steps,
            z_sub, fx->T_lat, &dur_sub, NULL, &pcm_sub, &n_sub);
        free(z_sub);
        bool sub_ok = (rc_sub == Q4_AUD_OK) && isfinite(dur_sub) && (n_sub == fx->cases[0].n_pcm);
        if (sub_ok) {
            for (size_t i = 0u; i < n_sub; i++) {
                if (!isfinite(pcm_sub[i])) { sub_ok = false; break; }
            }
        }
        free(pcm_sub);
        if (!sub_ok) {
            free(lat_1t); free(lat_4t); free(lat_q8);
            q4_tts_supertonic3_close(ctx_f32_1t);
            q4_tts_supertonic3_close(ctx_f32_4t);
            q4_tts_supertonic3_close(ctx_q8);
            ST3_CHECK(false, "subnormal Q8 activation guard failed (rc=%d)", rc_sub);
        }
    }

    free(lat_1t);
    free(lat_4t);
    free(lat_q8);
    q4_tts_supertonic3_close(ctx_f32_1t);
    q4_tts_supertonic3_close(ctx_f32_4t);
    q4_tts_supertonic3_close(ctx_q8);
    return true;
}

/* =========================================================================
 * 8. Test 4: E2E Synthesis, 44.1 kHz WAV Header, Resampling, Voices & Tags
 * ========================================================================= */

static uint16_t rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static bool test_e2e_synthesis_and_wav(const char *q8_pack, const char *tmp_dir) {
    char err[256] = {0};
    q4_tts_st3_ctx_t *ctx = NULL;
    ST3_CHECK(q4_tts_supertonic3_open(q8_pack, true, 2, &ctx, err, sizeof(err)) == Q4_AUD_OK,
              "open failed: %s", err);

    q4_tts_st3_params_t p;
    q4_tts_supertonic3_default_params(&p);
    p.voice = "M1";
    p.lang  = "en";
    p.steps = 3u;
    p.seed  = 987654321ULL;

    /* Deterministic PCM16 repeatability */
    int16_t *pcm_a = NULL, *pcm_b = NULL;
    size_t n_a = 0u, n_b = 0u;
    uint32_t sr_a = 0u, sr_b = 0u;
    q4_tts_stats_t st_a, st_b;
    ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx, "Hello <laugh> world!", &p,
                                                  &pcm_a, &n_a, &sr_a, &st_a) == Q4_AUD_OK,
              "synth pcm16 A failed");
    ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx, "Hello <laugh> world!", &p,
                                                  &pcm_b, &n_b, &sr_b, &st_b) == Q4_AUD_OK,
              "synth pcm16 B failed");
    ST3_CHECK(sr_a == 44100u && sr_b == 44100u && n_a > 0u && n_a == n_b,
              "repeatability length/sr mismatch");
    ST3_CHECK(memcmp(pcm_a, pcm_b, n_a * sizeof(int16_t)) == 0,
              "same seed produced non-identical PCM16");
    ST3_CHECK(st_a.sample_rate == 44100u && st_a.n_steps == 3u && st_a.audio_sec > 0.0,
              "invalid stats");
    free(pcm_b);

    /* Exact 44.1 kHz RIFF/WAVE file parity vs synthesize_pcm16 */
    char wav_path[512];
    snprintf(wav_path, sizeof(wav_path), "%s/st3_unit_44k.wav", tmp_dir);
    q4_tts_stats_t st_w;
    ST3_CHECK(q4_tts_supertonic3_synthesize_to_wav(ctx, "Hello <laugh> world!", &p,
                                                   wav_path, &st_w) == Q4_AUD_OK,
              "synthesize_to_wav failed");
    size_t wav_len = 0u;
    uint8_t *wav_bytes = read_entire_file(wav_path, &wav_len);
    unlink(wav_path);
    ST3_CHECK(wav_bytes != NULL && wav_len == 44u + n_a * 2u,
              "WAV size mismatch: %zu vs %zu", wav_len, 44u + n_a * 2u);
    ST3_CHECK(memcmp(wav_bytes + 0, "RIFF", 4u) == 0 &&
              memcmp(wav_bytes + 8, "WAVE", 4u) == 0 &&
              memcmp(wav_bytes + 12, "fmt ", 4u) == 0 &&
              memcmp(wav_bytes + 36, "data", 4u) == 0,
              "bad RIFF/WAVE markers");
    ST3_CHECK(rd_u16_le(wav_bytes + 20) == 1u &&
              rd_u16_le(wav_bytes + 22) == 1u &&
              rd_u32_le(wav_bytes + 24) == 44100u &&
              rd_u32_le(wav_bytes + 28) == 88200u &&
              rd_u16_le(wav_bytes + 32) == 2u &&
              rd_u16_le(wav_bytes + 34) == 16u &&
              rd_u32_le(wav_bytes + 40) == (uint32_t)(n_a * 2u),
              "WAV header fields mismatch");
    /* Little-endian PCM16 payload match */
    for (size_t i = 0u; i < n_a; i++) {
        int16_t s = (int16_t)rd_u16_le(wav_bytes + 44u + i * 2u);
        if (s != pcm_a[i]) {
            free(wav_bytes);
            free(pcm_a);
            q4_tts_supertonic3_close(ctx);
            ST3_CHECK(false, "WAV sample[%zu] %d != pcm16 %d", i, (int)s, (int)pcm_a[i]);
        }
    }
    free(wav_bytes);
    free(pcm_a);

    /* All 10 preset voices produce finite non-silent 44.1 kHz audio & M1 != F1 */
    static const char *const voices[10] = {
        "M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"
    };
    float *pcm_m1 = NULL;
    size_t n_m1 = 0u;
    bool m1_f1_differ = false;
    for (int vi = 0; vi < 10; vi++) {
        p.voice = voices[vi];
        p.steps = 2u;
        float *f32 = NULL;
        size_t nf = 0u;
        uint32_t sr = 0u;
        ST3_CHECK(q4_tts_supertonic3_synthesize_f32(ctx, "Voice check.", &p,
                                                    &f32, &nf, &sr, NULL) == Q4_AUD_OK,
                  "voice %s failed", voices[vi]);
        float pk = 0.0f, rms = 0.0f;
        bool active = pcm_f32_is_finite_and_active(f32, nf, &pk, &rms);
        ST3_CHECK(active && sr == 44100u, "voice %s silent or non-finite", voices[vi]);
        if (vi == 0) {
            pcm_m1 = f32;
            n_m1 = nf;
        } else {
            if (strcmp(voices[vi], "F1") == 0) {
                size_t cmp_n = (nf < n_m1) ? nf : n_m1;
                if (nf != n_m1 || vec_max_abs_err(pcm_m1, f32, cmp_n) > 1e-4f) {
                    m1_f1_differ = true;
                }
            }
            free(f32);
        }
    }
    free(pcm_m1);
    ST3_CHECK(m1_f1_differ, "M1 and F1 produced identical waveforms");

    /* All 10 expressive tags + Arabic + language-agnostic "na" */
    p.voice = "F2";
    p.lang  = "na";
    p.steps = 2u;
    const char *all_tags =
        "Hi <laugh> <breath> <sigh> <cough> <yawn> <gasp> <scream> <throatclear> <surprise> <sad>.";
    float *f_tags = NULL;
    size_t n_tags = 0u;
    uint32_t sr_tags = 0u;
    ST3_CHECK(q4_tts_supertonic3_synthesize_f32(ctx, all_tags, &p,
                                                &f_tags, &n_tags, &sr_tags, NULL) == Q4_AUD_OK,
              "10 expression tags synth failed");
    ST3_CHECK(pcm_f32_is_finite_and_active(f_tags, n_tags, NULL, NULL), "tags audio invalid");
    free(f_tags);

    /* Optional resampling: 16 kHz & 24 kHz */
    p.voice = "M2";
    p.lang  = "ar";
    p.steps = 2u;
    p.target_sample_rate = 16000u;
    int16_t *pcm16k = NULL;
    size_t n16k = 0u;
    uint32_t sr16k = 0u;
    ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx, "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7\xD9\x8B",
                                                  &p, &pcm16k, &n16k, &sr16k, NULL) == Q4_AUD_OK,
              "16k resample failed");
    ST3_CHECK(sr16k == 16000u && n16k > 0u, "unexpected 16k output");
    free(pcm16k);

    p.target_sample_rate = 24000u;
    int16_t *pcm24k = NULL;
    size_t n24k = 0u;
    uint32_t sr24k = 0u;
    ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx, "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7\xD9\x8B",
                                                  &p, &pcm24k, &n24k, &sr24k, NULL) == Q4_AUD_OK,
              "24k resample failed");
    ST3_CHECK(sr24k == 24000u && n24k >= n16k, "unexpected 24k output (%zu vs %zu)", n24k, n16k);
    free(pcm24k);

    /* Reject unknown voice / unsupported lang / NaN speed / OOB target_sr cleanly */
    p.target_sample_rate = 0u;
    p.voice = "NO_SUCH_VOICE";
    p.lang  = "en";
    ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx, "Hi", &p, &pcm16k, &n16k, &sr16k, NULL) == Q4_AUD_ERR_NOTFOUND,
              "unknown voice should return NOTFOUND");
    p.voice = "M1";
    p.lang  = "zz";
    ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx, "Hi", &p, &pcm16k, &n16k, &sr16k, NULL) == Q4_AUD_ERR_UNSUP,
              "unknown lang should return UNSUP");
    p.lang  = "en";
    p.speed = (float)NAN;
    ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx, "Hi", &p, &pcm16k, &n16k, &sr16k, NULL) == Q4_AUD_ERR_ARG,
              "NaN speed should return ARG");
    p.speed = 1.05f;
    p.target_sample_rate = 999999u;
    ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx, "Hi", &p, &pcm16k, &n16k, &sr16k, NULL) == Q4_AUD_ERR_ARG,
              "OOB target_sr should return ARG");
    p.target_sample_rate = 0u;
    p.silence_sec = (float)NAN;
    ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx, "Hi", &p, &pcm16k, &n16k, &sr16k, NULL) == Q4_AUD_ERR_ARG,
              "NaN silence_sec should return ARG");
    p.silence_sec = 25.0f;
    ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx, "Hi", &p, &pcm16k, &n16k, &sr16k, NULL) == Q4_AUD_ERR_ARG,
              "OOB silence_sec should return ARG");

    /* Long-text chunking (max_len=300 EN & max_len=120 JA) + silence_sec zero-sample pauses */
    {
        const char *long_en =
            "First sentence of a long multi-chunk utterance testing Supertonic-3 chunking behavior. "
            "Second sentence keeps adding enough text so the first chunk stays near three hundred characters cleanly. "
            "Third sentence pushes the combined input well past the three hundred character limit cleanly. "
            "Fourth sentence lives strictly inside the second synthesized chunk with an inserted silence pause.";
        p.voice = "M1";
        p.lang = "en";
        p.steps = 2u;
        p.seed = 12345ULL;
        p.target_sample_rate = 0u;
        p.silence_sec = 0.0f;
        float *f_s0 = NULL, *f_s25 = NULL;
        size_t n_s0 = 0u, n_s25 = 0u;
        uint32_t sr_s0 = 0u, sr_s25 = 0u;
        int rc0 = q4_tts_supertonic3_synthesize_f32(ctx, long_en, &p, &f_s0, &n_s0, &sr_s0, NULL);
        p.silence_sec = 0.25f;
        int rc25 = q4_tts_supertonic3_synthesize_f32(ctx, long_en, &p, &f_s25, &n_s25, &sr_s25, NULL);
        const size_t exp_gap = 11025u; /* 0.25s * 44100 Hz */
        bool chunk_ok = (rc0 == Q4_AUD_OK && rc25 == Q4_AUD_OK &&
                         sr_s0 == 44100u && sr_s25 == 44100u &&
                         n_s25 == n_s0 + exp_gap);
        free(f_s0);
        free(f_s25);
        if (!chunk_ok) {
            q4_tts_supertonic3_close(ctx);
            ST3_CHECK(false, "EN long-text chunking silence delta failed (rc=%d,%d n=%zu vs %zu)",
                      rc0, rc25, n_s0, n_s25);
        }

        /* Japanese chunking at max_len = 120 codepoints (>130 kana) */
        char long_ja[600];
        size_t jpos = 0u;
        for (int r = 0; r < 14; r++) {
            const char *seg = "\xE3\x81\x8C\xE3\x81\x8E\xE3\x81\x90\xE3\x81\x92\xE3\x81\x94"
                              "\xE3\x83\x91\xE3\x83\x94\xE3\x83\x97\xE3\x83\x9A\xE3\x83\x9D"; /* 10 kana */
            size_t sl = strlen(seg);
            memcpy(long_ja + jpos, seg, sl);
            jpos += sl;
        }
        long_ja[jpos] = '\0';
        p.lang = "ja";
        p.silence_sec = 0.0f;
        float *j_s0 = NULL, *j_s10 = NULL;
        size_t nj0 = 0u, nj10 = 0u;
        rc0 = q4_tts_supertonic3_synthesize_f32(ctx, long_ja, &p, &j_s0, &nj0, &sr_s0, NULL);
        p.silence_sec = 0.10f;
        rc25 = q4_tts_supertonic3_synthesize_f32(ctx, long_ja, &p, &j_s10, &nj10, &sr_s25, NULL);
        bool ja_ok = (rc0 == Q4_AUD_OK && rc25 == Q4_AUD_OK && nj10 == nj0 + 4410u);
        free(j_s0);
        free(j_s10);
        if (!ja_ok) {
            q4_tts_supertonic3_close(ctx);
            ST3_CHECK(false, "JA max_len=120 chunking silence delta failed (rc=%d,%d n=%zu vs %zu)",
                      rc0, rc25, nj0, nj10);
        }
    }

    /* Ultra Quality 8-step synthesis supported cleanly alongside 5-step default */
    {
        q4_tts_st3_params_t pu;
        q4_tts_supertonic3_default_params(&pu);
        ST3_CHECK(pu.steps == 5u, "default steps != 5");
        pu.voice = "F1";
        pu.lang  = "ar";
        pu.steps = 8u;
        pu.seed  = 424242ULL;
        float *f8 = NULL;
        size_t n8 = 0u;
        uint32_t sr8 = 0u;
        q4_tts_stats_t st8;
        int rc8 = q4_tts_supertonic3_synthesize_f32(
            ctx, "\xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x85\xD9\x92\xD8\xAF\xD9\x8F \xD9\x84\xD9\x90\xD9\x84\xD9\x8E\xD9\x91\xD9\x87\xD9\x90",
            &pu, &f8, &n8, &sr8, &st8);
        bool ok8 = (rc8 == Q4_AUD_OK && sr8 == 44100u && st8.n_steps == 8u &&
                    pcm_f32_is_finite_and_active(f8, n8, NULL, NULL));
        free(f8);
        if (!ok8) {
            q4_tts_supertonic3_close(ctx);
            ST3_CHECK(false, "8-step Ultra Quality Arabic Alif Wasla synthesis failed (rc=%d steps=%u)", rc8, st8.n_steps);
        }
    }

    q4_tts_supertonic3_close(ctx);
    return true;
}

/* =========================================================================
 * 9. Test 5: 50 Hz Streaming Callback (0-ULP Parity) & Barge-In Abort
 * ========================================================================= */

typedef struct {
    int16_t          *buf;
    size_t            len;
    size_t            cap;
    uint32_t          n_chunks;
    uint32_t          n_finals;
    uint32_t          max_chunk;
    uint32_t          last_sr;
    uint32_t          abort_after_chunk;
    bool              use_atomic_abort;
    q4_tts_st3_ctx_t *ctx;
} stream_capture_t;

static bool stream_cb(const int16_t *pcm16, size_t n_samples,
                      uint32_t sample_rate, bool is_final, void *user) {
    stream_capture_t *cap = (stream_capture_t *)user;
    cap->n_chunks++;
    if (is_final) cap->n_finals++;
    if ((uint32_t)n_samples > cap->max_chunk) cap->max_chunk = (uint32_t)n_samples;
    cap->last_sr = sample_rate;
    if (cap->len + n_samples > cap->cap) {
        size_t ncap = (cap->cap == 0u) ? 4096u : cap->cap * 2u;
        while (ncap < cap->len + n_samples) ncap *= 2u;
        int16_t *tmp = (int16_t *)realloc(cap->buf, ncap * sizeof(int16_t));
        if (!tmp) return false;
        cap->buf = tmp;
        cap->cap = ncap;
    }
    if (n_samples > 0u) {
        memcpy(cap->buf + cap->len, pcm16, n_samples * sizeof(int16_t));
        cap->len += n_samples;
    }
    if (cap->abort_after_chunk > 0u && cap->n_chunks >= cap->abort_after_chunk) {
        if (cap->use_atomic_abort) {
            q4_tts_supertonic3_request_abort(cap->ctx);
            return true; /* next chunk must stop via atomic flag */
        }
        return false; /* immediate callback cancel */
    }
    return true;
}

static bool test_streaming_50hz_and_abort(const char *q8_pack) {
    char err[256] = {0};
    q4_tts_st3_ctx_t *ctx = NULL;
    ST3_CHECK(q4_tts_supertonic3_open(q8_pack, true, 2, &ctx, err, sizeof(err)) == Q4_AUD_OK,
              "open failed: %s", err);

    const uint32_t srs[2] = {44100u, 16000u};
    for (int si = 0; si < 2; si++) {
        q4_tts_st3_params_t p;
        q4_tts_supertonic3_default_params(&p);
        p.voice = "F3";
        p.lang  = "en";
        p.steps = 3u;
        p.seed  = 11223344ULL;
        p.target_sample_rate = srs[si];

        int16_t *batch = NULL;
        size_t n_batch = 0u;
        uint32_t sr_batch = 0u;
        ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx, "Streaming parity check!", &p,
                                                      &batch, &n_batch, &sr_batch, NULL) == Q4_AUD_OK,
                  "batch synth failed");

        stream_capture_t cap;
        memset(&cap, 0, sizeof(cap));
        cap.ctx = ctx;
        q4_tts_stats_t st;
        ST3_CHECK(q4_tts_supertonic3_synthesize_stream(ctx, "Streaming parity check!", &p,
                                                       stream_cb, &cap, &st) == Q4_AUD_OK,
                  "stream synth failed");
        const uint32_t exp_max_chunk = (srs[si] / 50u);
        bool ok = (cap.last_sr == srs[si]) &&
                  (cap.n_finals == 1u) &&
                  (cap.max_chunk <= exp_max_chunk) &&
                  (cap.len == n_batch) &&
                  (memcmp(cap.buf, batch, n_batch * sizeof(int16_t)) == 0);
        free(batch);
        free(cap.buf);
        ST3_CHECK(ok, "50 Hz stream parity failed at sr=%u (chunks=%u, finals=%u, max_chunk=%u)",
                  srs[si], cap.n_chunks, cap.n_finals, cap.max_chunk);
    }

    /* Barge-in abort via callback returning false */
    q4_tts_st3_params_t p;
    q4_tts_supertonic3_default_params(&p);
    p.voice = "M1";
    p.lang  = "en";
    p.steps = 3u;
    p.seed  = 7777ULL;
    p.speed = 0.8f; /* ensure >= 2 chunks */

    stream_capture_t cap_cb;
    memset(&cap_cb, 0, sizeof(cap_cb));
    cap_cb.ctx = ctx;
    cap_cb.abort_after_chunk = 1u;
    cap_cb.use_atomic_abort = false;
    int rc_cb = q4_tts_supertonic3_synthesize_stream(
        ctx, "This is a longer sentence to guarantee multiple 50 Hz audio chunks.", &p,
        stream_cb, &cap_cb, NULL);
    free(cap_cb.buf);
    ST3_CHECK(rc_cb == Q4_AUD_ERR_ABORT && cap_cb.n_chunks == 1u,
              "callback barge-in abort failed: rc=%d chunks=%u", rc_cb, cap_cb.n_chunks);

    /* Barge-in abort via atomic q4_tts_supertonic3_request_abort() */
    stream_capture_t cap_at;
    memset(&cap_at, 0, sizeof(cap_at));
    cap_at.ctx = ctx;
    cap_at.abort_after_chunk = 1u;
    cap_at.use_atomic_abort = true;
    int rc_at = q4_tts_supertonic3_synthesize_stream(
        ctx, "This is a longer sentence to guarantee multiple 50 Hz audio chunks.", &p,
        stream_cb, &cap_at, NULL);
    free(cap_at.buf);
    ST3_CHECK(rc_at == Q4_AUD_ERR_ABORT && cap_at.n_chunks == 1u,
              "atomic barge-in abort failed: rc=%d chunks=%u", rc_at, cap_at.n_chunks);

    q4_tts_supertonic3_close(ctx);
    return true;
}

/* =========================================================================
 * 10. Test 6: 17 Malformed `.q4aud` Fuzz Rejection Cases (Fail-Closed)
 * ========================================================================= */

static bool run_fuzz_case(const char *tmp_path, const uint8_t *buf, size_t len,
                          int expected_rc_or_0, const char *label) {
    if (!write_entire_file(tmp_path, buf, len)) {
        fprintf(stderr, "  [FAIL] could not write fuzz file for %s\n", label);
        return false;
    }
    char err[256] = {0};
    q4_tts_st3_ctx_t *ctx = NULL;
    int rc = q4_tts_supertonic3_open(tmp_path, true, 1, &ctx, err, sizeof(err));
    if (ctx) q4_tts_supertonic3_close(ctx);
    if (rc >= 0 || ctx != NULL || err[0] == '\0') {
        fprintf(stderr, "  [FAIL] fuzz %s unexpectedly succeeded (rc=%d, err='%s')\n", label, rc, err);
        return false;
    }
    if (expected_rc_or_0 != 0 && rc != expected_rc_or_0) {
        fprintf(stderr, "  [FAIL] fuzz %s expected rc=%d, got rc=%d (%s)\n",
                label, expected_rc_or_0, rc, err);
        return false;
    }
    return true;
}

static bool test_malformed_q4aud_fuzz_rejection(const char *q8_pack, const char *tmp_dir) {
    size_t orig_len = 0u;
    uint8_t *orig = read_entire_file(q8_pack, &orig_len);
    if (!orig || orig_len <= Q4_AUD_HEADER_BYTES) {
        free(orig);
        ST3_CHECK(false, "cannot read q8 pack");
    }

    char fuzz_path[512];
    snprintf(fuzz_path, sizeof(fuzz_path), "%s/st3_fuzz_tmp.q4aud", tmp_dir);

    uint8_t *mut = (uint8_t *)malloc(orig_len);
    if (!mut) {
        free(orig);
        ST3_CHECK(false, "OOM");
    }

    bool all_ok = true;
    q4_audio_header_t hdr;
    q4_audio_tensor_entry_t te;

    /* 1. Truncated < 128 B */
    all_ok &= run_fuzz_case(fuzz_path, orig, 64u, Q4_AUD_ERR_FORMAT, "truncated_64B");

    /* 2. Bad magic */
    memcpy(mut, orig, orig_len);
    mut[3] = 'X';
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "bad_magic");

    /* 3. Bad version */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    hdr.version = 2u;
    memcpy(mut, &hdr, sizeof(hdr));
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "bad_version");

    /* 4. Wrong model_kind (2 = SILMA instead of 5) */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    hdr.model_kind = Q4_AUD_MODEL_SILMA_TTS_V1_VOCOS;
    memcpy(mut, &hdr, sizeof(hdr));
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_UNSUP, "wrong_model_kind");

    /* 5. Non-zero reserved0 */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    hdr.reserved0 = 1u;
    memcpy(mut, &hdr, sizeof(hdr));
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "nonzero_reserved0");

    /* 6. Missing SHA-256 flag */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    hdr.flags &= ~Q4_AUD_FLAG_HAS_SHA256;
    memcpy(mut, &hdr, sizeof(hdr));
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_SHA256, "missing_sha256_flag");

    /* 7. Zeroed SHA-256 digest */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    memset(hdr.sha256, 0, 32u);
    memcpy(mut, &hdr, sizeof(hdr));
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_SHA256, "zero_sha256");

    /* 8. Single bit-flip tamper in payload */
    memcpy(mut, orig, orig_len);
    mut[orig_len - 1u] ^= 0x01u;
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_SHA256, "payload_bitflip");

    /* 9. OOB meta_json_off (re-signed!) */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    hdr.meta_json_off = (uint64_t)orig_len;
    memcpy(mut, &hdr, sizeof(hdr));
    resign_q4aud(mut, orig_len);
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "oob_meta_json");

    /* 10. Missing BigScience Open RAIL-M notice in meta_json (re-signed!) */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    {
        char *mj = (char *)(mut + hdr.meta_json_off);
        char *hit = strstr(mj, "open_rail_m_notice");
        if (hit) memcpy(hit, "xxxx_xxxx_x_xxxxxx", 18u);
    }
    resign_q4aud(mut, orig_len);
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "missing_open_rail_m");

    /* 11. Invalid vocab_len != 65536*2 (re-signed!) */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    hdr.vocab_len = 65535u * 2u;
    memcpy(mut, &hdr, sizeof(hdr));
    resign_q4aud(mut, orig_len);
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "bad_vocab_len");

    /* 12. OOB tensor_table_off (re-signed!) */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    hdr.tensor_table_off = (uint64_t)orig_len - 16u;
    memcpy(mut, &hdr, sizeof(hdr));
    resign_q4aud(mut, orig_len);
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "oob_tensor_table");

    /* 13. Misaligned tensor data_off (re-signed!) */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    memcpy(&te, mut + hdr.tensor_table_off, sizeof(te));
    te.data_off += 1u;
    memcpy(mut + hdr.tensor_table_off, &te, sizeof(te));
    resign_q4aud(mut, orig_len);
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "misaligned_tensor_off");

    /* 14. Tensor byte_size mismatch (re-signed!) */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    memcpy(&te, mut + hdr.tensor_table_off, sizeof(te));
    te.byte_size = (te.byte_size >= 4u) ? (te.byte_size - 4u) : 0u;
    memcpy(mut + hdr.tensor_table_off, &te, sizeof(te));
    resign_q4aud(mut, orig_len);
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "tensor_bytesize_mismatch");

    /* 15. Invalid tensor n_dims = 5 (re-signed!) */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    memcpy(&te, mut + hdr.tensor_table_off, sizeof(te));
    te.n_dims = 5u;
    memcpy(mut + hdr.tensor_table_off, &te, sizeof(te));
    resign_q4aud(mut, orig_len);
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "invalid_ndims_5");

    /* 16. Duplicate tensor name (re-signed!) */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    if (hdr.n_tensors >= 2u) {
        q4_audio_tensor_entry_t te0, te1;
        memcpy(&te0, mut + hdr.tensor_table_off, sizeof(te0));
        memcpy(&te1, mut + hdr.tensor_table_off + sizeof(te1), sizeof(te1));
        memcpy(te1.name, te0.name, sizeof(te1.name));
        memcpy(mut + hdr.tensor_table_off + sizeof(te1), &te1, sizeof(te1));
        resign_q4aud(mut, orig_len);
        all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "duplicate_tensor_name");
    }

    /* 17. Overlapping tensor data span (point tensor 1 to tensor 0's data_off, re-signed!) */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    if (hdr.n_tensors >= 2u) {
        q4_audio_tensor_entry_t te0, te1;
        memcpy(&te0, mut + hdr.tensor_table_off, sizeof(te0));
        memcpy(&te1, mut + hdr.tensor_table_off + sizeof(te1), sizeof(te1));
        te1.data_off = te0.data_off;
        memcpy(mut + hdr.tensor_table_off + sizeof(te1), &te1, sizeof(te1));
        resign_q4aud(mut, orig_len);
        all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "overlapping_tensor_span");
    }

    /* 18. Non-finite FP16 scale (NaN = 0x7E00) inside Q8_0_G32 matrix weight (re-signed!) */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    for (uint32_t ti = 0u; ti < hdr.n_tensors; ti++) {
        q4_audio_tensor_entry_t tcur;
        memcpy(&tcur, mut + hdr.tensor_table_off + (size_t)ti * sizeof(tcur), sizeof(tcur));
        if (tcur.qtype == Q4_AUD_QT_Q8_0_G32 && tcur.n_dims == 2u) {
            uint16_t nan_h = 0x7E00u;
            memcpy(mut + tcur.data_off, &nan_h, 2u);
            resign_q4aud(mut, orig_len);
            all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "nan_q8_fp16_scale");
            break;
        }
    }

    /* 19. Header vs meta_json sample_rate mismatch (re-signed!) */
    memcpy(mut, orig, orig_len);
    memcpy(&hdr, mut, sizeof(hdr));
    hdr.sample_rate = 24000u; /* meta_json says 44100 */
    memcpy(mut, &hdr, sizeof(hdr));
    resign_q4aud(mut, orig_len);
    all_ok &= run_fuzz_case(fuzz_path, mut, orig_len, Q4_AUD_ERR_FORMAT, "sr_header_meta_mismatch");

    unlink(fuzz_path);
    free(mut);
    free(orig);

    /* 20. Reject non-regular directory path */
    {
        char err[256] = {0};
        q4_tts_st3_ctx_t *ctx = NULL;
        int rc = q4_tts_supertonic3_open(tmp_dir, true, 1, &ctx, err, sizeof(err));
        if (ctx) q4_tts_supertonic3_close(ctx);
        all_ok &= ((rc == Q4_AUD_ERR_IO || rc == Q4_AUD_ERR_FORMAT) && ctx == NULL && err[0] != '\0');
    }

    ST3_CHECK(all_ok, "one or more malformed .q4aud fuzz cases failed");
    fprintf(stdout, "  [INFO] 20/20 malformed .q4aud fuzz mutations rejected fail-closed\n");
    return true;
}

/* =========================================================================
 * 11. Test 7: Multi-Threaded TSan Stress + MADV_DONTNEED + Concurrent Abort
 * ========================================================================= */

typedef struct {
    q4_tts_st3_ctx_t *ctx;
    const char       *text;
    const char       *lang;
    const char       *voice;
    bool              ok;
} mt_worker_arg_t;

static void *mt_synth_worker(void *arg) {
    mt_worker_arg_t *w = (mt_worker_arg_t *)arg;
    q4_tts_st3_params_t p;
    q4_tts_supertonic3_default_params(&p);
    p.voice = w->voice;
    p.lang  = w->lang;
    p.steps = 3u;
    p.seed  = 55555ULL;
    float *pcm = NULL;
    size_t n = 0u;
    uint32_t sr = 0u;
    int rc = q4_tts_supertonic3_synthesize_f32(w->ctx, w->text, &p, &pcm, &n, &sr, NULL);
    w->ok = (rc == Q4_AUD_OK) && (sr == 44100u) && pcm_f32_is_finite_and_active(pcm, n, NULL, NULL);
    free(pcm);
    return NULL;
}

static void *mt_abort_trigger(void *arg) {
    q4_tts_st3_ctx_t *ctx = (q4_tts_st3_ctx_t *)arg;
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 1000000L; /* 1 ms */
    nanosleep(&ts, NULL);
    q4_tts_supertonic3_request_abort(ctx);
    return NULL;
}

static bool test_multithreaded_tsan_and_dontneed(const char *q8_pack) {
    char err[256] = {0};
    q4_tts_st3_ctx_t *ctx1 = NULL;
    q4_tts_st3_ctx_t *ctx2 = NULL;
    ST3_CHECK(q4_tts_supertonic3_open(q8_pack, true, 2, &ctx1, err, sizeof(err)) == Q4_AUD_OK,
              "open ctx1 failed: %s", err);
    ST3_CHECK(q4_tts_supertonic3_open(q8_pack, true, 2, &ctx2, err, sizeof(err)) == Q4_AUD_OK,
              "open ctx2 failed: %s", err);

    /* Concurrent synthesis on two independent contexts (exercises zero global mutable state) */
    mt_worker_arg_t a1 = {ctx1, "Concurrent thread one <laugh>!", "en", "M1", false};
    mt_worker_arg_t a2 = {ctx2, "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7\xD9\x8B <sigh>!", "ar", "F2", false};
    pthread_t th1, th2;
    ST3_CHECK(pthread_create(&th1, NULL, mt_synth_worker, &a1) == 0, "pthread_create 1 failed");
    ST3_CHECK(pthread_create(&th2, NULL, mt_synth_worker, &a2) == 0, "pthread_create 2 failed");
    pthread_join(th1, NULL);
    pthread_join(th2, NULL);
    ST3_CHECK(a1.ok && a2.ok, "concurrent worker synthesis failed (%d, %d)", a1.ok, a2.ok);

    /* MADV_DONTNEED page trim + subsequent synthesis */
    q4_tts_supertonic3_advise_dontneed(ctx1);
    q4_tts_st3_params_t p;
    q4_tts_supertonic3_default_params(&p);
    p.voice = "M3";
    p.lang  = "en";
    p.steps = 3u;
    int16_t *pcm = NULL;
    size_t n = 0u;
    uint32_t sr = 0u;
    ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx1, "Post-madvise check.", &p,
                                                  &pcm, &n, &sr, NULL) == Q4_AUD_OK,
              "post-madvise synth failed");
    ST3_CHECK(sr == 44100u && n > 0u, "post-madvise invalid output");
    free(pcm);

    /* Cross-thread atomic barge-in race check (TSan clean) */
    pthread_t th_abort;
    ST3_CHECK(pthread_create(&th_abort, NULL, mt_abort_trigger, ctx1) == 0, "pthread_create abort failed");
    p.steps = 8u;
    float *f_ab = NULL;
    size_t n_ab = 0u;
    int rc_ab = q4_tts_supertonic3_synthesize_f32(ctx1, "Cross-thread abort stress test.", &p,
                                                  &f_ab, &n_ab, &sr, NULL);
    pthread_join(th_abort, NULL);
    free(f_ab);
    ST3_CHECK(rc_ab == Q4_AUD_OK || rc_ab == Q4_AUD_ERR_ABORT, "unexpected rc=%d", rc_ab);

    /* 4-thread internal GEMM fan-out */
    q4_tts_st3_ctx_t *ctx4 = NULL;
    ST3_CHECK(q4_tts_supertonic3_open(q8_pack, true, 4, &ctx4, err, sizeof(err)) == Q4_AUD_OK,
              "open ctx4 failed: %s", err);
    p.steps = 5u;
    ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx4, "Four thread internal GEMM.", &p,
                                                  &pcm, &n, &sr, NULL) == Q4_AUD_OK,
              "4T GEMM synth failed");
    free(pcm);

    q4_tts_supertonic3_close(ctx4);
    q4_tts_supertonic3_close(ctx2);
    q4_tts_supertonic3_close(ctx1);
    return true;
}

/* =========================================================================
 * 12. Test 8: Synthetic-Mini & Optional Real-99.2M Latency Benchmark
 * ========================================================================= */

static bool test_latency_benchmark(const char *q8_pack, const char *real_pack_opt, const char *tmp_dir) {
    char err[256] = {0};
    q4_tts_st3_ctx_t *ctx = NULL;
    ST3_CHECK(q4_tts_supertonic3_open(q8_pack, true, 4, &ctx, err, sizeof(err)) == Q4_AUD_OK,
              "open q8 bench failed: %s", err);

    q4_tts_st3_params_t p;
    q4_tts_supertonic3_default_params(&p);
    p.voice = "M1";
    p.lang  = "en";
    p.steps = 5u;
    p.seed  = 2026ULL;

    int16_t *pcm = NULL;
    size_t n = 0u;
    uint32_t sr = 0u;
    q4_tts_stats_t st;
    ST3_CHECK(q4_tts_supertonic3_synthesize_pcm16(ctx, "Harmony V8 Supertonic-3 benchmark.", &p,
                                                  &pcm, &n, &sr, &st) == Q4_AUD_OK,
              "mini bench failed");
    fprintf(stdout,
            "  [BENCH] synthetic-mini Q8 (4T, %u steps): samples=%zu (%.3fs @ %u Hz), "
            "elapsed=%.2f ms, RTF=%.4f\n",
            st.n_steps, n, st.audio_sec, sr, st.elapsed_ms, st.rtf);
    free(pcm);
    q4_tts_supertonic3_close(ctx);

    if (real_pack_opt && real_pack_opt[0] != '\0') {
        q4_tts_st3_ctx_t *rctx = NULL;
        ST3_CHECK(q4_tts_supertonic3_open(real_pack_opt, true, 4, &rctx, err, sizeof(err)) == Q4_AUD_OK,
                  "open real pack failed: %s", err);

        q4_tts_st3_geom_t rg;
        ST3_CHECK(q4_tts_supertonic3_get_geom(rctx, &rg), "real get_geom failed");
        ST3_CHECK(rg.sample_rate == 44100u && rg.dp_dim == 64u && rg.te_dim == 256u &&
                  rg.ve_dim == 512u && rg.ve_n_blocks == 4u && rg.voc_dim == 512u &&
                  rg.voc_conv_layers == 10u && rg.n_voices == 10u && rg.has_open_rail_m_notice,
                  "real pack geometry mismatch");
        fprintf(stdout,
                "  [REAL] loaded %.3f MiB pack (sr=%u, dp=%u, te=%u, ve=%u x %u, voc=%u x %u, voices=%u)\n",
                (double)rg.file_size / (1024.0 * 1024.0), rg.sample_rate, rg.dp_dim, rg.te_dim,
                rg.ve_dim, rg.ve_n_blocks, rg.voc_dim, rg.voc_conv_layers, rg.n_voices);

        /* Real English + <laugh> synthesis (5 steps, M1) */
        p.voice = "M1";
        p.lang  = "en";
        p.steps = 5u;
        p.seed  = 42ULL;
        float *f_en = NULL;
        size_t n_en = 0u;
        uint32_t sr_en = 0u;
        q4_tts_stats_t st_en;
        ST3_CHECK(q4_tts_supertonic3_synthesize_f32(
                      rctx, "Hello from Harmony! <laugh> Pure C eleven Supertonic three is running.",
                      &p, &f_en, &n_en, &sr_en, &st_en) == Q4_AUD_OK,
                  "real EN synth failed");
        float pk_en = 0.0f, rms_en = 0.0f;
        ST3_CHECK(pcm_f32_is_finite_and_active(f_en, n_en, &pk_en, &rms_en), "real EN audio invalid");
        fprintf(stdout,
                "  [REAL-BENCH] EN (M1, 4T, %u steps): %.3fs @ %u Hz, elapsed=%.1f ms, RTF=%.3f, "
                "peak=%.4f, rms=%.4f\n",
                st_en.n_steps, st_en.audio_sec, sr_en, st_en.elapsed_ms, st_en.rtf, pk_en, rms_en);
        free(f_en);

        /* Real Arabic synthesis (5 steps, F1) + WAV write check */
        p.voice = "F1";
        p.lang  = "ar";
        p.steps = 5u;
        p.seed  = 42ULL;
        char ar_wav[512];
        snprintf(ar_wav, sizeof(ar_wav), "%s/st3_real_ar.wav", tmp_dir);
        q4_tts_stats_t st_ar;
        ST3_CHECK(q4_tts_supertonic3_synthesize_to_wav(
                      rctx, "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7\xD9\x8B \xD8\xA8\xD9\x83\xD9\x85 \xD9\x81\xD9\x8A \xD9\x87\xD8\xA7\xD8\xB1\xD9\x85\xD9\x88\xD9\x86\xD9\x8A!",
                      &p, ar_wav, &st_ar) == Q4_AUD_OK,
                  "real AR wav synth failed");
        size_t ar_wav_len = 0u;
        uint8_t *ar_bytes = read_entire_file(ar_wav, &ar_wav_len);
        unlink(ar_wav);
        bool ar_ok = (ar_bytes != NULL && ar_wav_len > 44u &&
                      rd_u32_le(ar_bytes + 24) == 44100u);
        free(ar_bytes);
        if (!ar_ok) {
            q4_tts_supertonic3_close(rctx);
            ST3_CHECK(false, "real AR WAV invalid");
        }
        fprintf(stdout,
                "  [REAL-BENCH] AR (F1, 4T, %u steps): %.3fs @ 44100 Hz, elapsed=%.1f ms, RTF=%.3f, "
                "wav=%zu B\n",
                st_ar.n_steps, st_ar.audio_sec, st_ar.elapsed_ms, st_ar.rtf, ar_wav_len);

        q4_tts_supertonic3_close(rctx);
    }

    return true;
}

/* =========================================================================
 * 13. Main Entrypoint
 * ========================================================================= */

int main(int argc, char **argv) {
    const char *f32_pack  = NULL;
    const char *f32_ref   = NULL;
    const char *q8_pack   = NULL;
    const char *real_pack = NULL;
    const char *tmp_dir   = "/tmp";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--f32-pack") == 0 && i + 1 < argc) {
            f32_pack = argv[++i];
        } else if (strcmp(argv[i], "--f32-ref") == 0 && i + 1 < argc) {
            f32_ref = argv[++i];
        } else if (strcmp(argv[i], "--q8-pack") == 0 && i + 1 < argc) {
            q8_pack = argv[++i];
        } else if (strcmp(argv[i], "--real-pack") == 0 && i + 1 < argc) {
            real_pack = argv[++i];
        } else if (strcmp(argv[i], "--tmp-dir") == 0 && i + 1 < argc) {
            tmp_dir = argv[++i];
        } else {
            fprintf(stderr,
                    "Usage: %s --f32-pack <f32.q4aud> --f32-ref <parity.json> "
                    "--q8-pack <q8.q4aud> [--real-pack <real.q4aud>] [--tmp-dir <dir>]\n",
                    argv[0]);
            return 2;
        }
    }

    if (!f32_pack || !f32_ref || !q8_pack) {
        fprintf(stderr, "Missing required --f32-pack / --f32-ref / --q8-pack arguments.\n");
        return 2;
    }

    parity_fixture_t fx;
    if (!load_parity_fixture(f32_ref, &fx)) {
        fprintf(stderr, "[FAIL] Could not load parity fixture JSON: %s\n", f32_ref);
        return 1;
    }

    ST3_RUN(test_metadata_and_introspection, f32_pack, q8_pack);
    ST3_RUN(test_normalizer_and_encoder, f32_pack, &fx);
    ST3_RUN(test_exact_python_c11_parity, f32_pack, q8_pack, &fx);
    ST3_RUN(test_e2e_synthesis_and_wav, q8_pack, tmp_dir);
    ST3_RUN(test_streaming_50hz_and_abort, q8_pack);
    ST3_RUN(test_malformed_q4aud_fuzz_rejection, q8_pack, tmp_dir);
    ST3_RUN(test_multithreaded_tsan_and_dontneed, q8_pack);
    ST3_RUN(test_latency_benchmark, q8_pack, real_pack, tmp_dir);

    parity_fixture_free(&fx);

    fprintf(stdout, "\n=== Supertonic-3 C11 Test Summary: %d passed, %d failed ===\n",
            g_tests_passed, g_tests_failed);
    return (g_tests_failed == 0) ? 0 : 1;
}
