/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v8_endpoints.c - Comprehensive Verification, 8-Thread TSan Stress
 *                             & Live Loopback HTTP Suite for Harmony V8 Live
 *                             Core Engine Endpoints (include/q4_v8_endpoints.h)
 *
 * Covers:
 *   1. #201 Quran Tajweed & Waqf (POST /v1/harmony/quran/tajweed):
 *        - Full Uthmani Ayat Al-Kursi (2:255) & Surah Al-Mulk (67:1) preservation
 *          (Alif Wasla U+0671, Dagger Alif U+0670, Maddah U+0653 without NFC collapse,
 *          Waqf marks U+06D6..U+06DC, verse medallions).
 *        - Exact JSON fields (words, waqf, rules, context_block) + max_bytes bounding
 *          + fail-closed 400/413 error handling.
 *   2. #204 Editable Bilingual User Notes (GET/POST/PUT/DELETE /v1/harmony/notes +
 *      POST /v1/harmony/notes/query):
 *        - Strict 0-overhead unconfigured mode (503, 0 files created).
 *        - Lazy mode-0600 journal creation, EN + Arabic Tashkeel CRUD, partial PUT,
 *          bilingual BM25+IDF query + bounded <user_notes> block, true zero-scrubbing
 *          DELETE ?id=<N> verified by raw on-disk byte scan (0 canary bytes left!),
 *          and full reopen persistence reload.
 *   3. #208 Regime-3 Ambient Noise Gate & O(1) Salient KV (POST /v1/harmony/salient/scan
 *      + prefill compaction):
 *        - Exact fields (chunks_total, chunks_shed, shed_ratio, budget_bytes, active_spans).
 *        - 0.00% false shedding on EN prose, Arabic prose, Uthmani Quran, and C11 code.
 *        - Heavy shedding on sustained base64/hex/random floods with valid UTF-8 output.
 *   4. 8-Thread TSan Concurrency Stress Test (0 races, 0 deadlocks, 0 leaks).
 *   5. Optional Live Loopback HTTP Server End-to-End Tests (`-DQ4_V8_EP_TEST_WITH_HTTP`):
 *        - Constant-time Bearer auth (401 vs 200) across ALL new endpoints.
 *        - Live /v1/chat/completions opt-in X-Harmony-Use-Notes: 1 & X-Harmony-Noise-Gate: 1.
 *        - Extended GET /v1/harmony/v8-status (tajweed_ready, notes_ready, notes_count,
 *          noise_gate_enabled, noise_chunks_shed).
 *        - Optional RFC 8259 JSON dump (`Q4_V8_EP_DUMP_JSON`) for Python `json.loads()`.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "q4_v8_endpoints.h"
#include "q4_quran_verify.h"
#include "q4_v8_orchestrator.h"
#include "q4_salient_kv.h"

#ifdef Q4_V8_EP_TEST_WITH_HTTP
#include "q4_runtime.h"
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <sys/socket.h>
#endif

#include <fcntl.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;
static FILE *g_json_dump_fp = NULL;

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        if (cond) {                                                               \
            g_pass++;                                                             \
        } else {                                                                  \
            g_fail++;                                                             \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
        }                                                                         \
    } while (0)

static void dump_json_sample(const char *tag, const char *json) {
    if (!g_json_dump_fp || !json) return;
    fprintf(g_json_dump_fp, "<<<JSON:%s>>>\n%s\n<<<END>>>\n", tag ? tag : "sample", json);
    fflush(g_json_dump_fp);
}

static bool is_valid_utf8(const char *s, size_t len) {
    const uint8_t *u = (const uint8_t *)s;
    size_t i = 0u;
    while (i < len) {
        uint8_t c = u[i];
        if (c < 0x80u) {
            i += 1u;
        } else if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1u >= len || (u[i + 1u] & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (c >= 0xE0u && c <= 0xEFu) {
            if (i + 2u >= len ||
                (u[i + 1u] & 0xC0u) != 0x80u || (u[i + 2u] & 0xC0u) != 0x80u ||
                (c == 0xE0u && u[i + 1u] < 0xA0u) ||
                (c == 0xEDu && u[i + 1u] >= 0xA0u)) return false;
            i += 3u;
        } else if (c >= 0xF0u && c <= 0xF4u) {
            if (i + 3u >= len ||
                (u[i + 1u] & 0xC0u) != 0x80u || (u[i + 2u] & 0xC0u) != 0x80u ||
                (u[i + 3u] & 0xC0u) != 0x80u ||
                (c == 0xF0u && u[i + 1u] < 0x90u) ||
                (c == 0xF4u && u[i + 1u] >= 0x90u)) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

static uint64_t extract_json_u64_field(const char *json, const char *key) {
    if (!json || !key) return 0ULL;
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    const char *p = strstr(json, pat);
    if (!p) return 0ULL;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t') p++;
    return strtoull(p, NULL, 10);
}

static bool file_contains_bytes(const char *path, const char *needle) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return false; }
    long sz = ftell(f);
    if (sz <= 0 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return false; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return false; }
    size_t got = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    size_t nlen = strlen(needle);
    bool found = (nlen > 0u && got >= nlen && memmem(buf, got, needle, nlen) != NULL);
    free(buf);
    return found;
}

static void build_base64_flood(char *dst, size_t len) {
    static const char k_b64[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    uint64_t x = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0u; i < len; i++) {
        x ^= x >> 12u;
        x ^= x << 25u;
        x ^= x >> 27u;
        uint64_t r = x * 0x2545F4914F6CDD1DULL;
        dst[i] = k_b64[(r >> 58u) & 63u];
    }
    dst[len] = '\0';
}

/* Self-contained HQUR v1 binary fixture builder for offline endpoint tests */
static const uint32_t k_ep_sha256[64] = {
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

static uint32_t ep_rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

static void ep_sha256_blk(uint32_t st[8], const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)b[i * 4] << 24) | ((uint32_t)b[i * 4 + 1] << 16) |
               ((uint32_t)b[i * 4 + 2] << 8) | (uint32_t)b[i * 4 + 3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ep_rotr32(w[i - 15], 7u) ^ ep_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        uint32_t s1 = ep_rotr32(w[i - 2], 17u) ^ ep_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], bb = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ep_rotr32(e, 6u) ^ ep_rotr32(e, 11u) ^ ep_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + k_ep_sha256[i] + w[i];
        uint32_t S0 = ep_rotr32(a, 2u) ^ ep_rotr32(a, 13u) ^ ep_rotr32(a, 22u);
        uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = bb; bb = a; a = t1 + t2;
    }
    st[0] += a; st[1] += bb; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void ep_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t i = 0u;
    while (i + 64u <= len) { ep_sha256_blk(st, data + i); i += 64u; }
    uint8_t pad[128];
    memset(pad, 0, sizeof(pad));
    size_t rem = len - i;
    if (rem > 0u) memcpy(pad, data + i, rem);
    pad[rem] = 0x80u;
    size_t plen = (rem + 9u <= 64u) ? 64u : 128u;
    uint64_t bits = (uint64_t)len * 8ULL;
    for (int j = 0; j < 8; j++) pad[plen - 8u + (size_t)j] = (uint8_t)(bits >> (56 - j * 8));
    ep_sha256_blk(st, pad);
    if (plen == 128u) ep_sha256_blk(st, pad + 64);
    for (int j = 0; j < 8; j++) {
        out[j * 4] = (uint8_t)(st[j] >> 24);
        out[j * 4 + 1] = (uint8_t)(st[j] >> 16);
        out[j * 4 + 2] = (uint8_t)(st[j] >> 8);
        out[j * 4 + 3] = (uint8_t)st[j];
    }
}

static void ep_wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)(v >> 8);
}
static void ep_wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu); p[3] = (uint8_t)(v >> 24);
}

static const char k_ep_kursi_full[] =
    "ٱللَّهُ لَآ إِلَٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
    "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ "
    "لَّهُۥ مَا فِى ٱلسَّمَٰوَٰتِ وَمَا فِى ٱلْأَرْضِ ۗ "
    "مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦ ۚ "
    "يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ ۖ "
    "وَلَا يُحِيطُونَ بِشَىْءٍ مِّنْ عِلْمِهِۦٓ إِلَّا بِمَا شَآءَ ۚ "
    "وَسِعَ كُرْسِيُّهُ ٱلسَّمَٰوَٰتِ وَٱلْأَرْضَ ۖ "
    "وَلَا يَـُٔودُهُۥ حِفْظُهُمَا ۚ "
    "وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ";

/* Exact Task 1.3 OCR-corrupted Ayat al-Kursi (Word 16: ٱلسَّمَٰتِ, Word 43: لَتَّٰلࣱا) */
static const char k_ep_kursi_corrupted[] =
    "ٱللَّهُ لَآ إِلَٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
    "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ "
    "لَّهُۥ مَا فِى ٱلسَّمَٰتِ وَمَا فِى ٱلْأَرْضِ ۗ "
    "مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦ ۚ "
    "يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ ۖ "
    "وَلَا يُحِيطُونَ بِشَىْءٍ مِّنْ عِلْمِهِۦٓ إِلَّا بِمَا شَآءَ ۚ "
    "وَسِعَ كُرْسِيُّهُ لَتَّٰلࣱا وَٱلْأَرْضَ ۖ "
    "وَلَا يَـُٔودُهُۥ حِفْظُهُمَا ۚ "
    "وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ";

static uint8_t *build_ep_hqur_fixture(size_t *out_len) {
    typedef struct {
        uint16_t surah, ayah, page;
        uint8_t juz, sajdah;
        const char *text;
    } row_t;
    static const row_t rows[] = {
        { 1u,  1u,   1u,  1u, 0u, "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ" },
        { 1u,  2u,   1u,  1u, 0u, "ٱلْحَمْدُ لِلَّهِ رَبِّ ٱلْعَٰلَمِينَ" },
        { 2u,  255u, 42u, 3u, 0u, k_ep_kursi_full },
        { 22u, 77u,  341u, 17u, 1u,
          "يَٰٓأَيُّهَا ٱلَّذِينَ ءَامَنُوا۟ ٱرْكَعُوا۟ وَٱسْجُدُوا۟ وَٱعْبُدُوا۟ رَبَّكُمْ وَٱفْعَلُوا۟ ٱلْخَيْرَ لَعَلَّكُمْ تُفْلِحُونَ ۩" },
        { 55u, 13u,  531u, 27u, 0u, "فَبِأَىِّ ءَالَآءِ رَبِّكُمَا تُكَذِّبَانِ" },
        { 55u, 16u,  531u, 27u, 0u, "فَبِأَىِّ ءَالَآءِ رَبِّكُمَا تُكَذِّبَانِ" }
    };
    const uint16_t n_surahs = 4u;
    const uint32_t n_ayahs  = (uint32_t)(sizeof(rows) / sizeof(rows[0]));
    const char *attr = "Tanzil Quran Text (Uthmani, CC BY 3.0) - https://tanzil.net";
    const size_t attr_len = strlen(attr);

    const size_t sec1_sz = (size_t)n_surahs * 64u;
    const size_t sec2_sz = 2u * 4u;
    const size_t sec3_sz = 1u * 6u;
    const size_t sec4_sz = 1u * 4u;
    const size_t sec5_sz = (size_t)n_ayahs * 16u;

    size_t pool_sz = 4u + attr_len + 1u;
    for (uint32_t i = 0u; i < n_ayahs; i++) pool_sz += strlen(rows[i].text) + 1u;

    const size_t raw_sz = sec1_sz + sec2_sz + sec3_sz + sec4_sz + sec5_sz + pool_sz;
    const size_t total_len = 64u + raw_sz;
    uint8_t *buf = (uint8_t *)calloc(1u, total_len);
    if (!buf) return NULL;

    uint8_t *raw = buf + 64u;
    struct { uint16_t s, cnt, sp, ep; uint32_t first; uint8_t pl, bp, ord; const char *en, *ar; } sm[4] = {
        { 1u,  2u, 1u,   1u,   0u, 0u, 0u, 5u,   "Al-Faatiha", "الفاتحة" },
        { 2u,  1u, 42u,  42u,  2u, 1u, 1u, 87u,  "Al-Baqara",  "البقرة"  },
        { 22u, 1u, 341u, 341u, 3u, 1u, 1u, 103u, "Al-Hajj",    "الحج"    },
        { 55u, 2u, 531u, 531u, 4u, 1u, 1u, 97u,  "Ar-Rahmaan", "الرحمن"  }
    };
    for (uint16_t i = 0u; i < n_surahs; i++) {
        uint8_t *r = raw + (size_t)i * 64u;
        ep_wr_u16(r + 0u, sm[i].s);
        ep_wr_u16(r + 2u, sm[i].cnt);
        ep_wr_u32(r + 4u, sm[i].first);
        r[8]  = sm[i].pl;
        r[9]  = sm[i].bp;
        r[10] = sm[i].ord;
        ep_wr_u16(r + 12u, sm[i].sp);
        ep_wr_u16(r + 14u, sm[i].ep);
        snprintf((char *)(r + 16u), 24u, "%s", sm[i].en);
        snprintf((char *)(r + 40u), 24u, "%s", sm[i].ar);
    }

    size_t off = sec1_sz;
    ep_wr_u16(raw + off + 0u, 1u); ep_wr_u16(raw + off + 2u, 1u);
    ep_wr_u16(raw + off + 4u, 2u); ep_wr_u16(raw + off + 6u, 255u);
    off += sec2_sz;
    ep_wr_u16(raw + off + 0u, 22u); ep_wr_u16(raw + off + 2u, 77u); raw[off + 4u] = 1u;
    off += sec3_sz;
    ep_wr_u16(raw + off + 0u, 1u); ep_wr_u16(raw + off + 2u, 1u);
    off += sec4_sz;

    const size_t sec5_off = off;
    const size_t sec6_off = sec5_off + sec5_sz;
    ep_wr_u32(raw + sec6_off, (uint32_t)attr_len);
    memcpy(raw + sec6_off + 4u, attr, attr_len + 1u);
    size_t cur_pool = 4u + attr_len + 1u;

    for (uint32_t i = 0u; i < n_ayahs; i++) {
        size_t tl = strlen(rows[i].text);
        uint8_t *r = raw + sec5_off + (size_t)i * 16u;
        ep_wr_u16(r + 0u, rows[i].surah);
        ep_wr_u16(r + 2u, rows[i].ayah);
        ep_wr_u16(r + 4u, rows[i].page);
        r[6] = rows[i].juz;
        r[7] = rows[i].sajdah;
        ep_wr_u32(r + 8u, (uint32_t)cur_pool);
        ep_wr_u32(r + 12u, (uint32_t)tl);
        memcpy(raw + sec6_off + cur_pool, rows[i].text, tl + 1u);
        cur_pool += tl + 1u;
    }

    ep_wr_u32(buf + 0u, Q4_HQUR_MAGIC_LE);
    ep_wr_u16(buf + 4u, Q4_HQUR_VERSION);
    ep_wr_u16(buf + 6u, 0u); /* raw uncompressed */
    ep_wr_u32(buf + 8u, (uint32_t)raw_sz);
    ep_wr_u32(buf + 12u, (uint32_t)raw_sz);
    ep_wr_u16(buf + 16u, n_surahs);
    ep_wr_u32(buf + 18u, n_ayahs);
    ep_wr_u16(buf + 22u, 2u); /* page_count */
    ep_wr_u16(buf + 24u, 1u); /* sajdah_count */
    ep_wr_u16(buf + 26u, 1u); /* juz_count */
    ep_wr_u32(buf + 28u, 0u); /* reserved */
    ep_sha256(raw, raw_sz, buf + 32u);

    *out_len = total_len;
    return buf;
}

/* Ayat Al-Kursi (2:255) excerpt in full Uthmani script with Alif Wasla (U+0671),
 * Dagger Alif (U+0670), Maddah (ا + U+0653), Waqf Jaiz (U+06DA ۚ),
 * Waqf Wasl Awla (U+06D6 ۖ), and End-of-Ayah medallion (U+06DD ۝). */
static const char k_ayat_kursi_uthmani[] =
    "\xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x8F \xD9\x84\xD9\x8E\xD8\xA7\xD9\x93 "
    "\xD8\xA5\xD9\x90\xD9\x84\xD9\x8E\xD9\xB0\xD9\x87\xD9\x8E \xD8\xA5\xD9\x90\xD9\x84\xD9\x91\xD9\x8E\xD8\xA7 "
    "\xD9\x87\xD9\x8F\xD9\x88\xD9\x8E \xD9\xB1\xD9\x84\xD9\x92\xD8\xAD\xD9\x8E\xD9\x8A\xD9\x91\xD9\x8F "
    "\xD9\xB1\xD9\x84\xD9\x92\xD9\x82\xD9\x8E\xD9\x8A\xD9\x91\xD9\x8F\xD9\x88\xD9\x85\xD9\x8F \xDB\x9A "
    "\xD9\x84\xD9\x8E\xD8\xA7 \xD8\xAA\xD9\x8E\xD8\xA3\xD9\x92\xD8\xAE\xD9\x8F\xD8\xB0\xD9\x8F\xD9\x87\xD9\x8F\xDB\xA5 "
    "\xD8\xB3\xD9\x90\xD9\x86\xD9\x8E\xD8\xA9\xD9\x8C \xD9\x88\xD9\x8E\xD9\x84\xD9\x8E\xD8\xA7 "
    "\xD9\x86\xD9\x8E\xD9\x88\xD9\x92\xD9\x85\xD9\x8C \xDB\x9A \xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x8F\xDB\xA5 "
    "\xD9\x85\xD9\x8E\xD8\xA7 \xD9\x81\xD9\x90\xD9\x89 \xD9\xB1\xD9\x84\xD8\xB3\xD9\x91\xD9\x8E\xD9\x85\xD9\x8E\xD9\xB0\xD9\x88\xD9\x8E\xD9\xB0\xD8\xAA\xD9\x90 "
    "\xD9\x88\xD9\x8E\xD9\x85\xD9\x8E\xD8\xA7 \xD9\x81\xD9\x90\xD9\x89 \xD9\xB1\xD9\x84\xD9\x92\xD8\xA3\xD9\x8E\xD8\xB1\xD9\x92\xD8\xB6\xD9\x90 \xDB\x97 "
    "\xDB\x9D\xD9\xA2\xD9\xA5\xD9\xA5";

/* =========================================================================
 * Test 1: Quran Tajweed & Waqf Endpoint (#201)
 * ========================================================================= */
static void test_quran_tajweed_endpoint(void) {
    printf("[test 1] Quran Tajweed & Waqf Endpoint (POST /v1/harmony/quran/tajweed)\n");

    q4_v8_endpoints_t *ep = q4_v8_endpoints_create(NULL);
    CHECK(ep != NULL, "endpoints create succeeds");
    if (!ep) return;

    /* 1a. Full Uthmani Ayat Al-Kursi */
    char req[2048];
    snprintf(req, sizeof(req), "{\"text\":\"%s\",\"max_bytes\":4096}", k_ayat_kursi_uthmani);
    q4_v8_ep_resp_t resp;
    CHECK(q4_v8_ep_handle_quran_tajweed(ep, req, strlen(req), &resp) == 0 &&
          resp.http_status == 200 && resp.body != NULL &&
          is_valid_utf8(resp.body, resp.body_len),
          "tajweed endpoint returns 200 OK valid UTF-8 JSON on Ayat Al-Kursi");
    dump_json_sample("tajweed_kursi", resp.body);

    CHECK(resp.body != NULL &&
          strstr(resp.body, "\"words\":[") != NULL &&
          strstr(resp.body, "\"waqf\":[") != NULL &&
          strstr(resp.body, "\"rules\":[") != NULL &&
          strstr(resp.body, "\"mushaf_color\":\"") != NULL &&
          strstr(resp.body, "\"byte_start\":") != NULL &&
          strstr(resp.body, "\"byte_end\":") != NULL &&
          strstr(resp.body, "\"sajdah_count\":0") != NULL &&
          strstr(resp.body, "\"legacy_kfgqpc_normalized\":false") != NULL &&
          strstr(resp.body, "\"context_block\":\"<quran_tajweed_analysis>") != NULL &&
          strstr(resp.body, "</quran_tajweed_analysis>\"") != NULL &&
          strstr(resp.body, "\"code\":\"waqf_jaiz\"") != NULL &&
          strstr(resp.body, "\"code\":\"waqf_waqf_awla\"") != NULL &&
          extract_json_u64_field(resp.body, "word_count") >= 15ULL &&
          extract_json_u64_field(resp.body, "waqf_count") == 3ULL &&
          extract_json_u64_field(resp.body, "rule_count") >= 10ULL &&
          extract_json_u64_field(resp.body, "ayah_marker_count") == 1ULL,
          "tajweed JSON contains exact words/waqf/rules/mushaf_color/byte_offsets/context_block");
    q4_v8_ep_resp_free(&resp);

    /* 1b. Bounded max_bytes (512) strictly caps context_block_bytes <= 512 */
    snprintf(req, sizeof(req), "{\"text\":\"%s\",\"max_bytes\":512}", k_ayat_kursi_uthmani);
    CHECK(q4_v8_ep_handle_quran_tajweed(ep, req, strlen(req), &resp) == 0 &&
          resp.http_status == 200 &&
          extract_json_u64_field(resp.body, "context_block_bytes") < 512ULL &&
          strstr(resp.body, "</quran_tajweed_analysis>\"") != NULL,
          "tajweed max_bytes=512 strictly bounds context_block and keeps closing tag");
    dump_json_sample("tajweed_bounded", resp.body);
    q4_v8_ep_resp_free(&resp);

    /* 1c. Empty string is valid -> 0 words/waqf/rules */
    const char *req_empty = "{\"text\":\"\"}";
    CHECK(q4_v8_ep_handle_quran_tajweed(ep, req_empty, strlen(req_empty), &resp) == 0 &&
          resp.http_status == 200 &&
          extract_json_u64_field(resp.body, "word_count") == 0ULL &&
          extract_json_u64_field(resp.body, "rule_count") == 0ULL,
          "tajweed accepts empty text cleanly with 0 words/rules");
    q4_v8_ep_resp_free(&resp);

    /* 1d. Malformed JSON & missing text -> 400 Bad Request */
    const char *req_bad = "{broken";
    CHECK(q4_v8_ep_handle_quran_tajweed(ep, req_bad, strlen(req_bad), &resp) == 0 &&
          resp.http_status == 400,
          "tajweed rejects malformed JSON with 400");
    q4_v8_ep_resp_free(&resp);

    const char *req_notext = "{\"max_bytes\":1024}";
    CHECK(q4_v8_ep_handle_quran_tajweed(ep, req_notext, strlen(req_notext), &resp) == 0 &&
          resp.http_status == 400,
          "tajweed rejects missing text field with 400");
    q4_v8_ep_resp_free(&resp);

    /* 1e. Stateless NULL controller still serves Tajweed cleanly */
    CHECK(q4_v8_ep_handle_quran_tajweed(NULL, req_empty, strlen(req_empty), &resp) == 0 &&
          resp.http_status == 200,
          "tajweed handler works cleanly when ep==NULL (fuzz/stateless safety)");
    q4_v8_ep_resp_free(&resp);

    q4_v8_ep_stats_t st;
    q4_v8_endpoints_get_stats(ep, &st);
    CHECK(st.tajweed_ready && st.tajweed_requests == 3ULL && st.tajweed_words_analyzed >= 30ULL &&
          !st.notes_ready && st.notes_count == 0u && !st.noise_gate_enabled,
          "tajweed telemetry counters update while unconfigured notes stays 0 overhead");

    q4_v8_endpoints_destroy(ep);
}

/* =========================================================================
 * Test 2: Editable Bilingual User Notes CRUD & Disk-Scrub Erase (#204)
 * ========================================================================= */
static void test_bilingual_notes_crud_and_scrub(void) {
    printf("[test 2] Editable Bilingual User Notes CRUD, Mode 0600 & Zero-Scrub Erase\n");

    char db_path[256];
    snprintf(db_path, sizeof(db_path), "/tmp/harmony_v8_ep_notes_%lu.q4n", (unsigned long)getpid());
    (void)unlink(db_path);

    /* 2a. Unconfigured controller: 0 overhead, 503 on all notes routes */
    q4_v8_endpoints_t *ep = q4_v8_endpoints_create(NULL);
    CHECK(ep != NULL, "unconfigured endpoints create succeeds");
    if (!ep) return;

    q4_v8_ep_resp_t resp;
    CHECK(q4_v8_ep_handle_notes_get(ep, "", &resp) == 0 && resp.http_status == 503 &&
          strstr(resp.body, "notes_not_configured") != NULL,
          "unconfigured GET /v1/harmony/notes returns 503 notes_not_configured");
    q4_v8_ep_resp_free(&resp);

    const char *p_en = "{\"subject\":\"Project Secret\",\"body\":\"CANARY_SECRET_ERASE_987654321 launch code\",\"tags\":\"work,secret\"}";
    CHECK(q4_v8_ep_handle_notes_post(ep, p_en, strlen(p_en), &resp) == 0 && resp.http_status == 503,
          "unconfigured POST /v1/harmony/notes returns 503");
    q4_v8_ep_resp_free(&resp);

    /* 2b. Configure notes_db_path -> still lazy until first access! */
    q4_v8_ep_cfg_t cfg;
    q4_v8_ep_cfg_default(&cfg);
    cfg.notes_db_path = db_path;
    CHECK(q4_v8_endpoints_set_config(ep, &cfg) == 0, "set_config with notes_db_path succeeds");

    struct stat st_before;
    CHECK(stat(db_path, &st_before) != 0, "notes DB file is NOT created until lazy first access");

    /* 2c. POST EN secret note + Arabic Tashkeel note + Code preference note */
    CHECK(q4_v8_ep_handle_notes_post(ep, p_en, strlen(p_en), &resp) == 0 && resp.http_status == 200,
          "POST /v1/harmony/notes adds EN secret note lazily");
    uint64_t id_en = extract_json_u64_field(resp.body, "id");
    CHECK(id_en > 0ULL && strstr(resp.body, "CANARY_SECRET_ERASE_987654321") != NULL,
          "POST returns assigned positive note ID and echoed body");
    dump_json_sample("notes_post_en", resp.body);
    q4_v8_ep_resp_free(&resp);

    struct stat st_file;
    CHECK(stat(db_path, &st_file) == 0 && (st_file.st_mode & 0777) == 0600,
          "lazily created notes DB has strict POSIX mode 0600");

    const char *p_ar =
        "{\"subject\":\"\xD9\x85\xD9\x8E\xD9\x88\xD9\x92\xD8\xB9\xD9\x90\xD8\xAF\xD9\x8F \xD8\xA7\xD9\x84\xD8\xB7\xD9\x91\xD9\x8E\xD8\xA8\xD9\x90\xD9\x8A\xD8\xA8\xD9\x90\","
        "\"body\":\"\xD8\xA7\xD9\x84\xD8\xB3\xD9\x91\xD9\x8E\xD8\xA7\xD8\xB9\xD9\x8E\xD8\xA9\xD9\x8F \xD8\xA7\xD9\x84\xD8\xAB\xD9\x91\xD9\x8E\xD8\xA7\xD9\x84\xD9\x90\xD8\xAB\xD9\x8E\xD8\xA9\xD9\x8F \xD9\x81\xD9\x8A \xD8\xB9\xD9\x90\xD9\x8A\xD9\x8E\xD8\xA7\xD8\xAF\xD9\x8E\xD8\xA9\xD9\x90 \xD8\xA7\xD9\x84\xD8\xB1\xD9\x91\xD9\x90\xD9\x8A\xD9\x8E\xD8\xA7\xD8\xB6\xD9\x90\","
        "\"tags\":\"\xD8\xB5\xD8\xAD\xD8\xA9,\xD9\x85\xD9\x88\xD8\xA7\xD8\xB9\xD9\x8A\xD8\xAF\"}";
    CHECK(q4_v8_ep_handle_notes_post(ep, p_ar, strlen(p_ar), &resp) == 0 && resp.http_status == 200,
          "POST /v1/harmony/notes adds Arabic Tashkeel note");
    uint64_t id_ar = extract_json_u64_field(resp.body, "id");
    CHECK(id_ar > 0ULL && id_ar != id_en, "Arabic note assigned distinct positive ID");
    q4_v8_ep_resp_free(&resp);

    const char *p_code = "{\"subject\":\"Preferred Language\",\"body\":\"Always answer code questions in clean ISO C11\",\"tags\":\"dev,c11\"}";
    CHECK(q4_v8_ep_handle_notes_post(ep, p_code, strlen(p_code), &resp) == 0 && resp.http_status == 200,
          "POST /v1/harmony/notes adds coding preference note");
    uint64_t id_code = extract_json_u64_field(resp.body, "id");
    CHECK(id_code > 0ULL, "coding note assigned positive ID");
    q4_v8_ep_resp_free(&resp);

    /* 2d. GET list + stats + single GET ?id=<N> */
    CHECK(q4_v8_ep_handle_notes_get(ep, "", &resp) == 0 && resp.http_status == 200 &&
          extract_json_u64_field(resp.body, "live_notes") == 3ULL &&
          strstr(resp.body, "Preferred Language") != NULL &&
          strstr(resp.body, "CANARY_SECRET_ERASE_987654321") != NULL,
          "GET /v1/harmony/notes returns stats + all 3 live notes");
    dump_json_sample("notes_get_list", resp.body);
    q4_v8_ep_resp_free(&resp);

    char qs[64];
    snprintf(qs, sizeof(qs), "id=%llu", (unsigned long long)id_code);
    CHECK(q4_v8_ep_handle_notes_get(ep, qs, &resp) == 0 && resp.http_status == 200 &&
          strstr(resp.body, "ISO C11") != NULL,
          "GET /v1/harmony/notes?id=<N> fetches exact single note");
    q4_v8_ep_resp_free(&resp);

    /* 2e. PUT partial edit preserves omitted subject & tags */
    char put_req[512];
    snprintf(put_req, sizeof(put_req),
             "{\"id\":%llu,\"body\":\"Always write zero-dependency ISO C11 with -Werror\"}",
             (unsigned long long)id_code);
    CHECK(q4_v8_ep_handle_notes_put(ep, "", put_req, strlen(put_req), &resp) == 0 &&
          resp.http_status == 200 &&
          strstr(resp.body, "Preferred Language") != NULL &&
          strstr(resp.body, "zero-dependency ISO C11 with -Werror") != NULL &&
          strstr(resp.body, "dev,c11") != NULL,
          "PUT /v1/harmony/notes partial edit updates body while preserving subject & tags");
    dump_json_sample("notes_put", resp.body);
    q4_v8_ep_resp_free(&resp);

    const char *put_missing = "{\"id\":999999,\"body\":\"nope\"}";
    CHECK(q4_v8_ep_handle_notes_put(ep, "", put_missing, strlen(put_missing), &resp) == 0 &&
          resp.http_status == 404,
          "PUT unknown note ID returns 404");
    q4_v8_ep_resp_free(&resp);

    /* 2f. POST /v1/harmony/notes/query (bilingual EN + Tashkeel-free AR -> <user_notes>) */
    const char *q_ar = "{\"query\":\"\xD9\x85\xD9\x88\xD8\xB9\xD8\xAF \xD8\xA7\xD9\x84\xD8\xB7\xD8\xA8\xD9\x8A\xD8\xA8 \xD8\xA7\xD9\x84\xD8\xB1\xD9\x8A\xD8\xA7\xD8\xB6\",\"top_k\":3,\"max_bytes\":1024}";
    CHECK(q4_v8_ep_handle_notes_query(ep, q_ar, strlen(q_ar), &resp) == 0 &&
          resp.http_status == 200 &&
          extract_json_u64_field(resp.body, "hit_count") >= 1ULL &&
          strstr(resp.body, "<user_notes>\\n") != NULL &&
          strstr(resp.body, "</user_notes>") != NULL,
          "POST /v1/harmony/notes/query matches Arabic Tashkeel note from unvocalized query");
    dump_json_sample("notes_query_ar", resp.body);
    q4_v8_ep_resp_free(&resp);

    /* 2g. DELETE ?id=<N> -> true zero-scrubbing erase + atomic disk compaction! */
    CHECK(file_contains_bytes(db_path, "CANARY_SECRET_ERASE_987654321"),
          "sanity: canary secret exists on disk BEFORE DELETE");
    snprintf(qs, sizeof(qs), "id=%llu", (unsigned long long)id_en);
    CHECK(q4_v8_ep_handle_notes_delete(ep, qs, "", 0u, &resp) == 0 &&
          resp.http_status == 200 &&
          strstr(resp.body, "\"erased\":true") != NULL &&
          strstr(resp.body, "\"scrubbed\":true") != NULL &&
          strstr(resp.body, "\"compacted\":true") != NULL &&
          extract_json_u64_field(resp.body, "live_notes") == 2ULL,
          "DELETE /v1/harmony/notes?id=<N> erases & compacts note cleanly");
    dump_json_sample("notes_delete", resp.body);
    q4_v8_ep_resp_free(&resp);

    CHECK(!file_contains_bytes(db_path, "CANARY_SECRET_ERASE_987654321"),
          "TRUE SCRUB: ZERO erased canary bytes remain anywhere on disk after DELETE");
    CHECK(stat(db_path, &st_file) == 0 && (st_file.st_mode & 0777) == 0600,
          "compacted notes DB strictly preserves POSIX mode 0600");

    /* Re-deleting erased ID returns 404 */
    CHECK(q4_v8_ep_handle_notes_delete(ep, qs, "", 0u, &resp) == 0 && resp.http_status == 404,
          "second DELETE of erased ID returns 404");
    q4_v8_ep_resp_free(&resp);

    /* 2h. Full restart persistence reload (seed live_ids from existing journal!) */
    q4_v8_endpoints_destroy(ep);
    ep = q4_v8_endpoints_create(&cfg);
    CHECK(ep != NULL, "recreate endpoints pointing to persisted notes DB");
    if (ep) {
        CHECK(q4_v8_ep_handle_notes_get(ep, "", &resp) == 0 && resp.http_status == 200 &&
              extract_json_u64_field(resp.body, "live_notes") == 2ULL &&
              strstr(resp.body, "zero-dependency ISO C11 with -Werror") != NULL &&
              strstr(resp.body, "CANARY_SECRET_ERASE_987654321") == NULL,
              "reopened notes DB recovers all 2 surviving notes (EN+AR) and 0 erased notes");
        q4_v8_ep_resp_free(&resp);
        q4_v8_endpoints_destroy(ep);
    }

    /* 2i. Regression [P1-4]: HARMONY_NOTES_DB env MUST NOT override explicit unconfigured cfg
     *     or disabling via set_config(&off_cfg) (env is applied ONLY via q4_v8_ep_cfg_apply_env) */
    {
        char env_db[256];
        snprintf(env_db, sizeof(env_db), "/tmp/harmony_v8_env_guard_%lu.q4n", (unsigned long)getpid());
        (void)unlink(env_db);

        const char *prev_env = getenv("HARMONY_NOTES_DB");
        char *saved_env = prev_env ? strdup(prev_env) : NULL;
        (void)setenv("HARMONY_NOTES_DB", env_db, 1);

        q4_v8_endpoints_t *ep_null = q4_v8_endpoints_create(NULL);
        CHECK(ep_null != NULL, "create(NULL) succeeds with HARMONY_NOTES_DB set");
        if (ep_null) {
            struct stat est;
            CHECK(q4_v8_ep_handle_notes_get(ep_null, "", &resp) == 0 && resp.http_status == 503 &&
                  resp.body != NULL && strstr(resp.body, "notes_not_configured") != NULL,
                  "create(NULL) stays unconfigured (503) even when HARMONY_NOTES_DB env is set");
            q4_v8_ep_resp_free(&resp);

            CHECK(q4_v8_ep_handle_notes_post(ep_null, p_en, strlen(p_en), &resp) == 0 &&
                  resp.http_status == 503 && stat(env_db, &est) != 0,
                  "POST on create(NULL) returns 503 and does NOT create HARMONY_NOTES_DB file");
            q4_v8_ep_resp_free(&resp);

            /* Enable explicitly, then disable via off_cfg while env is still set */
            q4_v8_ep_cfg_t on_cfg, off_cfg;
            q4_v8_ep_cfg_default(&on_cfg);
            on_cfg.notes_in_memory = true;
            q4_v8_ep_cfg_default(&off_cfg);
            CHECK(q4_v8_endpoints_set_config(ep_null, &on_cfg) == 0 &&
                  q4_v8_endpoints_set_config(ep_null, &off_cfg) == 0 &&
                  q4_v8_ep_handle_notes_get(ep_null, "", &resp) == 0 &&
                  resp.http_status == 503 && stat(env_db, &est) != 0,
                  "set_config(&off_cfg) disables notes without falling back to HARMONY_NOTES_DB");
            q4_v8_ep_resp_free(&resp);
            q4_v8_endpoints_destroy(ep_null);
        }

        /* Explicit opt-in via q4_v8_ep_cfg_apply_env() DOES pick up HARMONY_NOTES_DB */
        q4_v8_ep_cfg_t env_cfg;
        q4_v8_ep_cfg_default(&env_cfg);
        q4_v8_ep_cfg_apply_env(&env_cfg);
        CHECK(env_cfg.notes_db_path != NULL && strcmp(env_cfg.notes_db_path, env_db) == 0,
              "q4_v8_ep_cfg_apply_env() explicitly reads HARMONY_NOTES_DB");

        if (saved_env) {
            (void)setenv("HARMONY_NOTES_DB", saved_env, 1);
            free(saved_env);
        } else {
            (void)unsetenv("HARMONY_NOTES_DB");
        }
        (void)unlink(env_db);
    }

    /* 2j. Regression [P1-5]: Unpaired high surrogate rollback & lone surrogate -> U+FFFD */
    {
        q4_v8_ep_cfg_t mcfg;
        q4_v8_ep_cfg_default(&mcfg);
        mcfg.notes_in_memory = true;
        q4_v8_endpoints_t *ep_sur = q4_v8_endpoints_create(&mcfg);
        CHECK(ep_sur != NULL, "in-memory endpoints create for JSON surrogate regression");
        if (ep_sur) {
            const char *s_unpaired = "{\"subject\":\"\\uD83D\\u0041XYZ\",\"body\":\"ok\"}";
            CHECK(q4_v8_ep_handle_notes_post(ep_sur, s_unpaired, strlen(s_unpaired), &resp) == 0 &&
                  resp.http_status == 200 && resp.body != NULL &&
                  is_valid_utf8(resp.body, resp.body_len) &&
                  strstr(resp.body, "\xEF\xBF\xBD" "AXYZ") != NULL,
                  "unpaired high surrogate + \\u0041 emits U+FFFD and preserves 'AXYZ' verbatim");
            dump_json_sample("notes_post_unpaired_surrogate", resp.body);
            q4_v8_ep_resp_free(&resp);

            const char *s_low = "{\"subject\":\"\\uDC00LOW\",\"body\":\"ok\"}";
            CHECK(q4_v8_ep_handle_notes_post(ep_sur, s_low, strlen(s_low), &resp) == 0 &&
                  resp.http_status == 200 && resp.body != NULL &&
                  is_valid_utf8(resp.body, resp.body_len) &&
                  strstr(resp.body, "\xEF\xBF\xBD" "LOW") != NULL,
                  "lone low surrogate maps cleanly to valid UTF-8 U+FFFD");
            dump_json_sample("notes_post_lone_low_surrogate", resp.body);
            q4_v8_ep_resp_free(&resp);

            const char *s_hi_pair = "{\"subject\":\"\\uD83D\\uD83D\\uDE00PAIR\",\"body\":\"ok\"}";
            CHECK(q4_v8_ep_handle_notes_post(ep_sur, s_hi_pair, strlen(s_hi_pair), &resp) == 0 &&
                  resp.http_status == 200 && resp.body != NULL &&
                  is_valid_utf8(resp.body, resp.body_len) &&
                  strstr(resp.body, "\xEF\xBF\xBD\xF0\x9F\x98\x80PAIR") != NULL,
                  "unpaired high surrogate before valid surrogate pair rolls back & decodes emoji");
            dump_json_sample("notes_post_high_before_pair", resp.body);
            q4_v8_ep_resp_free(&resp);

            q4_v8_endpoints_destroy(ep_sur);
        }
    }

    (void)unlink(db_path);
}

/* =========================================================================
 * Test 3: Regime-3 Ambient Noise Gate & O(1) Salient KV (#208)
 * ========================================================================= */
static void test_salient_scan_and_noise_gate(void) {
    printf("[test 3] Regime-3 Ambient Noise Gate & O(1) Salient KV (0.00%% False Shed)\n");

    q4_v8_endpoints_t *ep = q4_v8_endpoints_create(NULL);
    CHECK(ep != NULL, "endpoints create for salient scan");
    if (!ep) return;

    /* 3a. 0.00% false shedding across EN prose, Arabic prose, Uthmani Quran, and C11 code */
    const char *clean_samples[4] = {
        "Harmony V8 runs Qwen4-35B-A3B locally on Snapdragon 8 Elite Gen 5 with zero cloud "
        "dependency, deterministic Tajweed analysis, bilingual user memory, and bounded "
        "salient KV registers that fit comfortably inside 8 GB smartphones.",
        "\xD8\xAA\xD8\xB9\xD9\x85\xD9\x84 \xD9\x85\xD9\x86\xD8\xB5\xD8\xA9 \xD9\x87\xD8\xA7\xD8\xB1\xD9\x85\xD9\x88\xD9\x86\xD9\x8A \xD8\xA8\xD8\xA7\xD9\x84\xD9\x83\xD8\xA7\xD9\x85\xD9\x84 \xD8\xB9\xD9\x84\xD9\x89 \xD8\xA7\xD9\x84\xD8\xAC\xD9\x87\xD8\xA7\xD8\xB2 \xD8\xAF\xD9\x88\xD9\x86 \xD8\xA7\xD9\x84\xD8\xAD\xD8\xA7\xD8\xAC\xD8\xA9 \xD8\xA5\xD9\x84\xD9\x89 \xD8\xA7\xD9\x84\xD8\xA5\xD9\x86\xD8\xAA\xD8\xB1\xD9\x86\xD8\xAA\xD8\x8C "
        "\xD9\x88\xD8\xAA\xD9\x88\xD9\x81\xD8\xB1 \xD8\xAA\xD8\xAD\xD9\x84\xD9\x8A\xD9\x84 \xD8\xA7\xD9\x84\xD8\xAA\xD8\xAC\xD9\x88\xD9\x8A\xD8\xAF \xD8\xA7\xD9\x84\xD8\xAF\xD9\x82\xD9\x8A\xD9\x82 \xD9\x88\xD8\xA7\xD9\x84\xD8\xB0\xD8\xA7\xD9\x83\xD8\xB1\xD8\xA9 \xD8\xA7\xD9\x84\xD8\xB4\xD8\xAE\xD8\xB5\xD9\x8A\xD8\xA9 \xD8\xA7\xD9\x84\xD8\xAB\xD9\x86\xD8\xA7\xD8\xA6\xD9\x8A\xD8\xA9.",
        k_ayat_kursi_uthmani,
        "static uint32_t hash_u32(uint32_t x) { x ^= x >> 16; x *= 0x7feb352du; "
        "x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }\n"
        "int main(void) { uint32_t acc = 0; for (uint32_t i = 0; i < 64; i++) acc += hash_u32(i); return (int)(acc & 1u); }"
    };
    const char *clean_names[4] = { "EN prose", "AR prose", "Uthmani Quran", "C11 code" };

    for (int i = 0; i < 4; i++) {
        char req[2048];
        /* Escape newlines for C11 sample */
        char esc[1024];
        size_t eo = 0u;
        for (const char *p = clean_samples[i]; *p && eo + 2u < sizeof(esc); p++) {
            if (*p == '\n') { esc[eo++] = '\\'; esc[eo++] = 'n'; }
            else { esc[eo++] = *p; }
        }
        esc[eo] = '\0';
        snprintf(req, sizeof(req), "{\"text\":\"%s\"}", esc);

        q4_v8_ep_resp_t resp;
        CHECK(q4_v8_ep_handle_salient_scan(ep, req, strlen(req), &resp) == 0 &&
              resp.http_status == 200 &&
              extract_json_u64_field(resp.body, "chunks_shed") == 0ULL &&
              extract_json_u64_field(resp.body, "budget_bytes") > 0ULL &&
              extract_json_u64_field(resp.body, "budget_bytes") <= Q4_SKV_8GB_KV_CAP_BYTES &&
              strstr(resp.body, "\"active_spans\":[") != NULL,
              clean_names[i]);
        q4_v8_ep_resp_free(&resp);

        char *comp = NULL;
        int crc = q4_v8_ep_compact_noise_for_prefill(
            ep, clean_samples[i], strlen(clean_samples[i]), &comp, NULL, NULL, NULL);
        CHECK(crc == 0 && comp == NULL, "prefill noise gate sheds 0 chunks on clean EN/AR/Quran/Code");
    }

    /* 3b. Sustained Base64 flood embedded between Arabic & English prose */
    char b64[4097];
    build_base64_flood(b64, 4096u);
    char mixed[5120];
    snprintf(mixed, sizeof(mixed),
             "User question in Arabic: \xD9\x85\xD8\xA7 \xD9\x87\xD9\x8A \xD8\xB9\xD8\xA7\xD8\xB5\xD9\x85\xD8\xA9 \xD8\xA7\xD9\x84\xD9\x8A\xD8\xA7\xD8\xA8\xD8\xA7\xD9\x86\xD8\x9F\n\n%s\n\nPlease answer concisely.",
             b64);

    char scan_req[6144];
    char esc_mixed[5600];
    size_t eo = 0u;
    for (const char *p = mixed; *p && eo + 2u < sizeof(esc_mixed); p++) {
        if (*p == '\n') { esc_mixed[eo++] = '\\'; esc_mixed[eo++] = 'n'; }
        else { esc_mixed[eo++] = *p; }
    }
    esc_mixed[eo] = '\0';
    snprintf(scan_req, sizeof(scan_req), "{\"text\":\"%s\",\"include_compacted\":true}", esc_mixed);

    q4_v8_ep_resp_t resp;
    CHECK(q4_v8_ep_handle_salient_scan(ep, scan_req, strlen(scan_req), &resp) == 0 &&
          resp.http_status == 200 &&
          extract_json_u64_field(resp.body, "chunks_total") >= 60ULL &&
          extract_json_u64_field(resp.body, "chunks_shed") >= 50ULL &&
          strstr(resp.body, "\"shed_ratio\":") != NULL &&
          strstr(resp.body, "\"budget_bytes\":") != NULL &&
          strstr(resp.body, "\"active_spans\":[") != NULL &&
          strstr(resp.body, "\"compacted_text\":") != NULL &&
          strstr(resp.body, "Please answer concisely.") != NULL,
          "POST /v1/harmony/salient/scan sheds sustained 4 KiB base64 flood & keeps prose");
    dump_json_sample("salient_scan_flood", resp.body);
    q4_v8_ep_resp_free(&resp);

    char *comp = NULL;
    size_t comp_len = 0u;
    uint32_t cshed = 0u;
    size_t bshed = 0u;
    int crc = q4_v8_ep_compact_noise_for_prefill(ep, mixed, strlen(mixed),
                                                 &comp, &comp_len, &cshed, &bshed);
    CHECK(crc == 1 && comp != NULL && cshed >= 50u && bshed >= 3200u &&
          comp_len < strlen(mixed) / 2u &&
          is_valid_utf8(comp, comp_len) &&
          strstr(comp, "\xD8\xB9\xD8\xA7\xD8\xB5\xD9\x85\xD8\xA9") != NULL &&
          strstr(comp, "Please answer concisely.") != NULL,
          "prefill compaction strips base64 flood while preserving valid Arabic+EN UTF-8");
    free(comp);

    /* 3c. Extended status JSON merger */
    char merged[4096];
    int mn = q4_v8_endpoints_merge_status_json(
        ep, "{\"status\":\"ok\",\"version\":\"v8\",\"reflex_solved\":2}",
        merged, sizeof(merged));
    CHECK(mn > 0 &&
          strstr(merged, "\"reflex_solved\":2") != NULL &&
          strstr(merged, "\"tajweed_ready\":true") != NULL &&
          strstr(merged, "\"quran_db_ready\":false") != NULL &&
          strstr(merged, "\"notes_ready\":false") != NULL &&
          strstr(merged, "\"notes_count\":0") != NULL &&
          strstr(merged, "\"noise_gate_enabled\":false") != NULL &&
          extract_json_u64_field(merged, "noise_chunks_shed") >= 100ULL &&
          strstr(merged, "\"medium\"") == NULL,
          "v8-status merger emits all V8 endpoint + quran_db fields cleanly");
    dump_json_sample("v8_status_merged", merged);

    q4_v8_endpoints_destroy(ep);
}

/* =========================================================================
 * Test 3B: Offline Canonical Quran Verify & Lookup Endpoints
 *          (POST /v1/harmony/quran/verify + GET/POST /v1/harmony/quran/lookup)
 * ========================================================================= */
static void test_quran_verify_and_lookup_endpoints(void) {
    printf("[test 3B] Offline Canonical Quran Verify & Lookup Endpoints\n");

    q4_v8_endpoints_t *ep = q4_v8_endpoints_create(NULL);
    CHECK(ep != NULL, "endpoints create for quran verify/lookup");
    if (!ep) return;

    /* 3B.1 Unconfigured returns 503 quran_db_not_configured */
    q4_v8_ep_resp_t resp;
    const char *vreq_empty = "{\"text\":\"ٱللَّهُ\"}";
    CHECK(q4_v8_ep_handle_quran_verify(ep, vreq_empty, strlen(vreq_empty), &resp) == 0 &&
          resp.http_status == 503 &&
          strstr(resp.body, "quran_db_not_configured") != NULL,
          "unconfigured POST /v1/harmony/quran/verify returns 503");
    q4_v8_ep_resp_free(&resp);

    CHECK(q4_v8_ep_handle_quran_lookup(ep, "ref=2:255", NULL, 0u, &resp) == 0 &&
          resp.http_status == 503 &&
          strstr(resp.body, "quran_db_not_configured") != NULL,
          "unconfigured GET /v1/harmony/quran/lookup returns 503");
    q4_v8_ep_resp_free(&resp);

    /* 3B.2 CLI argument parser (--quran-db <path> & --quran-db=<path>) */
    {
        char *argv1[] = { "q4-npu", "--quran-db", "/tmp/test.q4qr", "--port", "8080" };
        char *argv2[] = { "q4-npu", "--quran-db=/tmp/test2.q4qr" };
        const char *p1 = NULL, *p2 = NULL;
        CHECK(q4_v8_endpoints_parse_quran_cli_arg(5, argv1, &p1) == 1 &&
              p1 != NULL && strcmp(p1, "/tmp/test.q4qr") == 0,
              "CLI parser parses --quran-db <path> cleanly");
        CHECK(q4_v8_endpoints_parse_quran_cli_arg(2, argv2, &p2) == 1 &&
              p2 != NULL && strcmp(p2, "/tmp/test2.q4qr") == 0,
              "CLI parser parses --quran-db=<path> cleanly");
    }

    /* 3B.3 Load self-contained HQUR v1 pack into memory */
    size_t pack_len = 0u;
    uint8_t *pack = build_ep_hqur_fixture(&pack_len);
    CHECK(pack != NULL && pack_len > 64u, "build in-memory HQUR v1 fixture");
    if (!pack) { q4_v8_endpoints_destroy(ep); return; }

    CHECK(q4_v8_endpoints_set_quran_db_memory(ep, pack, pack_len) == 0,
          "q4_v8_endpoints_set_quran_db_memory succeeds");

    /* 3B.4 Verbatim 2:255 -> EXACT_MATCH */
    {
        char vreq[4096];
        snprintf(vreq, sizeof(vreq), "{\"text\":\"%s\"}", k_ep_kursi_full);
        CHECK(q4_v8_ep_handle_quran_verify(ep, vreq, strlen(vreq), &resp) == 0 &&
              resp.http_status == 200 &&
              is_valid_utf8(resp.body, resp.body_len) &&
              strstr(resp.body, "\"verdict\":\"EXACT_MATCH\"") != NULL &&
              strstr(resp.body, "\"verified\":true") != NULL &&
              extract_json_u64_field(resp.body, "surah") == 2ULL &&
              extract_json_u64_field(resp.body, "ayah_start") == 255ULL &&
              extract_json_u64_field(resp.body, "madani_page") == 42ULL &&
              extract_json_u64_field(resp.body, "canonical_word_count") == 50ULL &&
              extract_json_u64_field(resp.body, "diff_count") == 0ULL,
              "POST /v1/harmony/quran/verify EXACT_MATCH on canonical 2:255 (50 words, page 42)");
        dump_json_sample("quran_verify_exact", resp.body);
        q4_v8_ep_resp_free(&resp);
    }

    /* 3B.5 Task 1.3 corrupted 2:255 (Words 16 & 43) + include_tajweed:true -> MISMATCH_WITH_DIFF */
    {
        char vreq[4096];
        snprintf(vreq, sizeof(vreq), "{\"text\":\"%s\",\"include_tajweed\":true}", k_ep_kursi_corrupted);
        CHECK(q4_v8_ep_handle_quran_verify(ep, vreq, strlen(vreq), &resp) == 0 &&
              resp.http_status == 200 &&
              is_valid_utf8(resp.body, resp.body_len) &&
              strstr(resp.body, "\"verdict\":\"MISMATCH_WITH_DIFF\"") != NULL &&
              strstr(resp.body, "\"verified\":true") != NULL &&
              extract_json_u64_field(resp.body, "surah") == 2ULL &&
              extract_json_u64_field(resp.body, "ayah_start") == 255ULL &&
              extract_json_u64_field(resp.body, "diff_count") == 2ULL &&
              strstr(resp.body, "\"word_index\":16") != NULL &&
              strstr(resp.body, "\"word_index\":43") != NULL &&
              strstr(resp.body, "\"canonical_text\":") != NULL &&
              extract_json_u64_field(resp.body, "tajweed_word_count") == 50ULL &&
              extract_json_u64_field(resp.body, "tajweed_rule_count") >= 30ULL,
              "POST /v1/harmony/quran/verify recovers exact 2:255 + flags Words 16 & 43 + Tajweed");
        dump_json_sample("quran_verify_task13_diff", resp.body);
        q4_v8_ep_resp_free(&resp);
    }

    /* 3B.6 Repeated 55:13/55:16 -> AMBIGUOUS; non-Quran Arabic -> NOT_QURAN */
    {
        const char *v_amb = "{\"text\":\"فَبِأَىِّ ءَالَآءِ رَبِّكُمَا تُكَذِّبَانِ\"}";
        CHECK(q4_v8_ep_handle_quran_verify(ep, v_amb, strlen(v_amb), &resp) == 0 &&
              resp.http_status == 200 &&
              strstr(resp.body, "\"verdict\":\"AMBIGUOUS\"") != NULL &&
              strstr(resp.body, "\"verified\":false") != NULL &&
              extract_json_u64_field(resp.body, "candidate_count") == 2ULL,
              "POST /v1/harmony/quran/verify returns AMBIGUOUS on repeated 55:13/55:16");
        dump_json_sample("quran_verify_ambiguous", resp.body);
        q4_v8_ep_resp_free(&resp);

        const char *v_nq = "{\"text\":\"مرحبا بكم في اختبار نص عربي عادي عن الطقس والبرمجة\"}";
        CHECK(q4_v8_ep_handle_quran_verify(ep, v_nq, strlen(v_nq), &resp) == 0 &&
              resp.http_status == 200 &&
              strstr(resp.body, "\"verdict\":\"NOT_QURAN\"") != NULL &&
              strstr(resp.body, "\"verified\":false") != NULL,
              "POST /v1/harmony/quran/verify fails closed with NOT_QURAN on non-Quran Arabic");
        dump_json_sample("quran_verify_not_quran", resp.body);
        q4_v8_ep_resp_free(&resp);
    }

    /* 3B.7 GET & POST /v1/harmony/quran/lookup (ref, surah+ayah 22:77 Sajdah, Arabic search, 404/400) */
    {
        CHECK(q4_v8_ep_handle_quran_lookup(ep, "ref=2:255", NULL, 0u, &resp) == 0 &&
              resp.http_status == 200 &&
              strstr(resp.body, "\"mode\":\"ayah\"") != NULL &&
              extract_json_u64_field(resp.body, "surah") == 2ULL &&
              extract_json_u64_field(resp.body, "ayah") == 255ULL &&
              extract_json_u64_field(resp.body, "madani_page") == 42ULL,
              "GET /v1/harmony/quran/lookup?ref=2:255 returns canonical Ayat al-Kursi");
        dump_json_sample("quran_lookup_ref", resp.body);
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "surah=22&ayah=77", NULL, 0u, &resp) == 0 &&
              resp.http_status == 200 &&
              strstr(resp.body, "\"has_sajdah\":true") != NULL &&
              extract_json_u64_field(resp.body, "madani_page") == 341ULL,
              "GET /v1/harmony/quran/lookup?surah=22&ayah=77 returns 15th Sajdah has_sajdah=true");
        dump_json_sample("quran_lookup_sajdah", resp.body);
        q4_v8_ep_resp_free(&resp);

        const char *l_post = "{\"query\":\"وسع كرسيه السماوات والارض\",\"top_k\":3}";
        CHECK(q4_v8_ep_handle_quran_lookup(ep, "", l_post, strlen(l_post), &resp) == 0 &&
              resp.http_status == 200 &&
              strstr(resp.body, "\"mode\":\"search\"") != NULL &&
              extract_json_u64_field(resp.body, "hit_count") >= 1ULL &&
              extract_json_u64_field(resp.body, "surah") == 2ULL &&
              extract_json_u64_field(resp.body, "ayah") == 255ULL,
              "POST /v1/harmony/quran/lookup Arabic search finds 2:255 at rank 1");
        dump_json_sample("quran_lookup_search", resp.body);
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "ref=2:256", NULL, 0u, &resp) == 0 &&
              resp.http_status == 404,
              "GET /v1/harmony/quran/lookup?ref=2:256 missing in fixture returns 404");
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "ref=99:999", NULL, 0u, &resp) == 0 &&
              resp.http_status == 400,
              "GET /v1/harmony/quran/lookup?ref=99:999 invalid range returns 400");
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "", NULL, 0u, &resp) == 0 &&
              resp.http_status == 400,
              "GET /v1/harmony/quran/lookup with empty query returns 400");
        q4_v8_ep_resp_free(&resp);

        /* Round-2 [P1-6]: Malformed query params & out-of-range ayah_end fail closed! */
        CHECK(q4_v8_ep_handle_quran_lookup(ep, "surah=2&ayah=255&ayah_end=bad", NULL, 0u, &resp) == 0 &&
              resp.http_status == 400,
              "GET /v1/harmony/quran/lookup?surah=2&ayah=255&ayah_end=bad returns 400");
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "q=وسع&top_k=bad", NULL, 0u, &resp) == 0 &&
              resp.http_status == 400,
              "GET /v1/harmony/quran/lookup?q=...&top_k=bad returns 400");
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "surah=abc&q=وسع", NULL, 0u, &resp) == 0 &&
              resp.http_status == 400,
              "GET /v1/harmony/quran/lookup?surah=abc&q=... returns 400");
        q4_v8_ep_resp_free(&resp);

        CHECK(q4_v8_ep_handle_quran_lookup(ep, "ref=1:1-15", NULL, 0u, &resp) == 0 &&
              resp.http_status == 404,
              "GET /v1/harmony/quran/lookup?ref=1:1-15 (out-of-range ayah_end) returns 404 (never lies)");
        q4_v8_ep_resp_free(&resp);

        /* Round-2 [P0-1]: POST /v1/harmony/quran/verify >512 words returns 413 too_many_words */
        {
            const char *wu = "ٱللَّهُ ";
            size_t wul = strlen(wu);
            size_t bcap = 520u * wul + 32u;
            char *bigreq = (char *)malloc(bcap);
            CHECK(bigreq != NULL, "alloc >512 word HTTP verify request");
            if (bigreq) {
                size_t p = 0u;
                memcpy(bigreq + p, "{\"text\":\"", 9u); p += 9u;
                for (size_t i = 0u; i < 520u; i++) { memcpy(bigreq + p, wu, wul); p += wul; }
                memcpy(bigreq + p, "\"}", 3u); p += 2u;
                CHECK(q4_v8_ep_handle_quran_verify(ep, bigreq, p, &resp) == 0 &&
                      resp.http_status == 413 &&
                      strstr(resp.body, "too_many_words") != NULL,
                      "POST /v1/harmony/quran/verify >512 words fails closed with HTTP 413 too_many_words");
                q4_v8_ep_resp_free(&resp);
                free(bigreq);
            }
        }
    }

    /* 3B.8 v8-status reflects quran_db_ready=true + verify/lookup counters */
    {
        char merged[4096];
        int mn = q4_v8_endpoints_merge_status_json(ep, "{\"status\":\"ok\",\"version\":\"v8\"}",
                                                   merged, sizeof(merged));
        CHECK(mn > 0 &&
              strstr(merged, "\"quran_db_ready\":true") != NULL &&
              extract_json_u64_field(merged, "quran_verify_requests") >= 4ULL &&
              extract_json_u64_field(merged, "quran_lookup_requests") >= 3ULL,
              "v8-status reports quran_db_ready=true and live verify/lookup counters");
        dump_json_sample("v8_status_with_quran_db", merged);
    }

    /* 3B.9 HARMONY_QURAN_DB env loader test via temporary file */
    {
        char tmp_pack[256];
        snprintf(tmp_pack, sizeof(tmp_pack), "/tmp/harmony_test_hqur_%lu.q4qr", (unsigned long)getpid());
        FILE *f = fopen(tmp_pack, "wb");
        CHECK(f != NULL && fwrite(pack, 1u, pack_len, f) == pack_len, "write temp HQUR pack");
        if (f) fclose(f);

        const char *prev_env = getenv("HARMONY_QURAN_DB");
        char *saved_env = prev_env ? strdup(prev_env) : NULL;
        (void)setenv("HARMONY_QURAN_DB", tmp_pack, 1);

        q4_v8_endpoints_t *ep2 = q4_v8_endpoints_create(NULL);
        CHECK(ep2 != NULL, "create ep2 for HARMONY_QURAN_DB env check");
        if (ep2) {
            q4_v8_endpoints_apply_quran_env(ep2);
            CHECK(q4_v8_ep_handle_quran_lookup(ep2, "ref=1:1", NULL, 0u, &resp) == 0 &&
                  resp.http_status == 200 &&
                  extract_json_u64_field(resp.body, "surah") == 1ULL,
                  "q4_v8_endpoints_apply_quran_env loads HARMONY_QURAN_DB cleanly");
            q4_v8_ep_resp_free(&resp);
            q4_v8_endpoints_destroy(ep2);
        }

        if (saved_env) { (void)setenv("HARMONY_QURAN_DB", saved_env, 1); free(saved_env); }
        else { (void)unsetenv("HARMONY_QURAN_DB"); }
        (void)unlink(tmp_pack);
    }

    free(pack);
    q4_v8_endpoints_destroy(ep);
}

/* =========================================================================
 * Test 4: 8-Thread TSan Concurrency Stress Test (0 Races, 0 Deadlocks)
 * ========================================================================= */
typedef struct ep_tsan_arg {
    q4_v8_endpoints_t *ep;
    uint32_t           tid;
    uint32_t           iters;
    uint32_t           errors;
} ep_tsan_arg_t;

static void *ep_tsan_worker(void *p) {
    ep_tsan_arg_t *a = (ep_tsan_arg_t *)p;
    char flood[1025];
    build_base64_flood(flood, 1024u);

    for (uint32_t it = 0u; it < a->iters; it++) {
        /* 1. Concurrent Tajweed */
        if ((it % 4u) == 0u) {
            char treq[1024];
            snprintf(treq, sizeof(treq), "{\"text\":\"%s\",\"max_bytes\":1024}", k_ayat_kursi_uthmani);
            q4_v8_ep_resp_t tr;
            if (q4_v8_ep_handle_quran_tajweed(a->ep, treq, strlen(treq), &tr) != 0 || tr.http_status != 200) {
                a->errors++;
            }
            q4_v8_ep_resp_free(&tr);
        }

        /* 2. Concurrent Notes CRUD + Query */
        if ((it % 3u) == 0u) {
            char nreq[256];
            snprintf(nreq, sizeof(nreq),
                     "{\"subject\":\"t%u_n%u\",\"body\":\"thread %u note payload %u\",\"tags\":\"stress\"}",
                     a->tid, it, a->tid, it);
            q4_v8_ep_resp_t nr;
            if (q4_v8_ep_handle_notes_post(a->ep, nreq, strlen(nreq), &nr) != 0 || nr.http_status != 200) {
                a->errors++;
            } else {
                uint64_t nid = extract_json_u64_field(nr.body, "id");
                if (nid > 0ULL && (it % 6u) == 0u) {
                    char dqs[48];
                    snprintf(dqs, sizeof(dqs), "id=%llu", (unsigned long long)nid);
                    q4_v8_ep_resp_t dr;
                    (void)q4_v8_ep_handle_notes_delete(a->ep, dqs, "", 0u, &dr);
                    q4_v8_ep_resp_free(&dr);
                }
            }
            q4_v8_ep_resp_free(&nr);
        } else {
            const char *qreq = "{\"query\":\"thread note payload\",\"top_k\":3}";
            q4_v8_ep_resp_t qr;
            if (q4_v8_ep_handle_notes_query(a->ep, qreq, strlen(qreq), &qr) != 0 || qr.http_status != 200) {
                a->errors++;
            }
            q4_v8_ep_resp_free(&qr);
        }

        /* 3. Concurrent Salient Scan + Prefill Noise Compaction */
        if ((it % 5u) == 0u) {
            char sreq[1536];
            snprintf(sreq, sizeof(sreq), "{\"text\":\"Intro text: %s End text.\"}", flood);
            q4_v8_ep_resp_t sr;
            if (q4_v8_ep_handle_salient_scan(a->ep, sreq, strlen(sreq), &sr) != 0 || sr.http_status != 200) {
                a->errors++;
            }
            q4_v8_ep_resp_free(&sr);
        }

        /* 4. Concurrent Quran Verify & Lookup + v8-status merge */
        if ((it % 6u) == 0u) {
            char vreq[2560];
            snprintf(vreq, sizeof(vreq), "{\"text\":\"%s\"}", k_ep_kursi_corrupted);
            q4_v8_ep_resp_t vr;
            if (q4_v8_ep_handle_quran_verify(a->ep, vreq, strlen(vreq), &vr) != 0 || vr.http_status != 200) {
                a->errors++;
            }
            q4_v8_ep_resp_free(&vr);

            q4_v8_ep_resp_t lr;
            if (q4_v8_ep_handle_quran_lookup(a->ep, "ref=2:255", NULL, 0u, &lr) != 0 || lr.http_status != 200) {
                a->errors++;
            }
            q4_v8_ep_resp_free(&lr);
        }
        if ((it % 7u) == 0u) {
            char stbuf[2048];
            if (q4_v8_endpoints_merge_status_json(a->ep, "{\"status\":\"ok\",\"version\":\"v8\"}",
                                                  stbuf, sizeof(stbuf)) <= 0) {
                a->errors++;
            }
        }
    }
    return NULL;
}

static void test_tsan_8thread_stress(void) {
    printf("[test 4] 8-Thread Concurrency Stress (TSan Race & Deadlock Gate)\n");

    q4_v8_ep_cfg_t cfg;
    q4_v8_ep_cfg_default(&cfg);
    cfg.notes_in_memory   = true;
    cfg.enable_noise_gate = true;
    cfg.enable_auto_notes = true;
    q4_v8_endpoints_t *ep = q4_v8_endpoints_create(&cfg);
    CHECK(ep != NULL, "in-memory endpoints create for 8-thread TSan stress");
    if (!ep) return;

    size_t pack_len = 0u;
    uint8_t *pack = build_ep_hqur_fixture(&pack_len);
    CHECK(pack != NULL && q4_v8_endpoints_set_quran_db_memory(ep, pack, pack_len) == 0,
          "attach HQUR fixture for 8-thread TSan stress");
    free(pack);

    enum { N_THREADS = 8, ITERS = 48 };
    pthread_t th[N_THREADS];
    ep_tsan_arg_t args[N_THREADS];
    for (int i = 0; i < N_THREADS; i++) {
        args[i].ep     = ep;
        args[i].tid    = (uint32_t)i;
        args[i].iters  = (uint32_t)ITERS;
        args[i].errors = 0u;
        CHECK(pthread_create(&th[i], NULL, ep_tsan_worker, &args[i]) == 0,
              "spawn TSan endpoint worker thread");
    }

    uint32_t total_errs = 0u;
    for (int i = 0; i < N_THREADS; i++) {
        pthread_join(th[i], NULL);
        total_errs += args[i].errors;
    }

    q4_v8_ep_stats_t st;
    q4_v8_endpoints_get_stats(ep, &st);
    CHECK(total_errs == 0u && st.tajweed_requests > 0ULL &&
          st.notes_ready && st.notes_count > 0u &&
          st.salient_scans > 0ULL && st.noise_chunks_shed > 0ULL,
          "8-thread endpoint stress completed with 0 errors and consistent atomic counters");

    q4_v8_endpoints_destroy(ep);
}

#ifdef Q4_V8_EP_TEST_WITH_HTTP
/* =========================================================================
 * Test 5: Live Loopback HTTP Server Wiring, Bearer Auth & Opt-In Chat Hooks
 * ========================================================================= */
static void *ep_http_srv_thread(void *p) {
    q4_http_serve_blocking((q4_http_server_t *)p);
    return NULL;
}

static char *ep_http_roundtrip(uint16_t port, const char *raw_req) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return NULL;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return NULL;
    }
    size_t req_len = strlen(raw_req);
    size_t sent = 0u;
    while (sent < req_len) {
        ssize_t w = send(fd, raw_req + sent, req_len - sent, 0);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            close(fd);
            return NULL;
        }
        sent += (size_t)w;
    }
    size_t cap = 16384u, len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) { close(fd); return NULL; }
    for (;;) {
        if (len + 4096u >= cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); close(fd); return NULL; }
            buf = nb;
        }
        ssize_t r = recv(fd, buf + len, cap - len - 1u, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        len += (size_t)r;
    }
    buf[len] = '\0';
    close(fd);
    return buf;
}

static const char *http_body_ptr(const char *resp) {
    if (!resp) return NULL;
    const char *sep = strstr(resp, "\r\n\r\n");
    return sep ? (sep + 4) : NULL;
}

static void test_live_http_endpoints(void) {
    printf("[test 5] Live HTTP Loopback Wiring, Bearer Auth, Auto-Notes & Prefill Noise Gate\n");

    char db_path[256];
    snprintf(db_path, sizeof(db_path), "/tmp/harmony_v8_http_notes_%lu.q4n", (unsigned long)getpid());
    (void)unlink(db_path);

    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "cpu-ref engine opens for live V8 endpoints HTTP test");
    if (!eng) return;

    const char *k_key = "v8-endpoints-bearer-key-2026";
    q4_http_config_t hcfg = {
        "127.0.0.1", 0, Q4_THINK_OFF, Q4_SPEC_OFF, 0,
        "qwen4-35b-a3b-v8", 0u, 4096u, k_key, false, false
    };
    q4_http_server_t *srv = q4_http_start(eng, &hcfg);
    CHECK(srv != NULL && q4_http_port(srv) > 0 && q4_http_v8_endpoints(srv) != NULL,
          "HTTP server starts with attached q4_v8_endpoints");
    if (!srv) { q4_engine_close(eng); return; }

    pthread_t th;
    pthread_create(&th, NULL, ep_http_srv_thread, srv);
    const uint16_t port = q4_http_port(srv);

    /* 5a. Constant-time Bearer auth enforced (401) across ALL new endpoints */
    const char *unauth_reqs[] = {
        "POST /v1/harmony/quran/tajweed HTTP/1.1\r\nHost: localhost\r\nContent-Length: 11\r\n\r\n{\"text\":\"\"}",
        "POST /v1/harmony/quran/verify HTTP/1.1\r\nHost: localhost\r\nContent-Length: 11\r\n\r\n{\"text\":\"\"}",
        "GET /v1/harmony/quran/lookup?ref=2:255 HTTP/1.1\r\nHost: localhost\r\n\r\n",
        "POST /v1/harmony/quran/lookup HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        "GET /v1/harmony/notes HTTP/1.1\r\nHost: localhost\r\n\r\n",
        "POST /v1/harmony/notes HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        "PUT /v1/harmony/notes HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        "DELETE /v1/harmony/notes?id=1 HTTP/1.1\r\nHost: localhost\r\n\r\n",
        "POST /v1/harmony/notes/query HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
        "POST /v1/harmony/salient/scan HTTP/1.1\r\nHost: localhost\r\nContent-Length: 11\r\n\r\n{\"text\":\"\"}",
        "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong-token\r\n\r\n"
    };
    for (size_t i = 0u; i < sizeof(unauth_reqs) / sizeof(unauth_reqs[0]); i++) {
        char *r = ep_http_roundtrip(port, unauth_reqs[i]);
        CHECK(r != NULL && strstr(r, "401 Unauthorized") != NULL,
              "unauthenticated / wrong-Bearer request rejected with 401 on V8 endpoint");
        free(r);
    }

    /* 5b. Initial /v1/harmony/v8-status when notes_db unconfigured (0 overhead!) */
    {
        char req[512];
        snprintf(req, sizeof(req),
                 "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_key);
        char *r = ep_http_roundtrip(port, req);
        const char *jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"tajweed_ready\":true") != NULL &&
              strstr(jb, "\"notes_ready\":false") != NULL &&
              strstr(jb, "\"notes_count\":0") != NULL &&
              strstr(jb, "\"noise_gate_enabled\":false") != NULL &&
              strstr(jb, "\"noise_chunks_shed\":0") != NULL,
              "initial /v1/harmony/v8-status reports tajweed_ready=true, notes_ready=false, noise_gate=false");
        dump_json_sample("http_v8_status_initial", jb);
        free(r);
    }

    /* 5c. Configure notes DB via q4_http_v8_endpoints_init() */
    {
        q4_v8_ep_cfg_t epcfg;
        q4_v8_ep_cfg_default(&epcfg);
        epcfg.notes_db_path = db_path;
        CHECK(q4_http_v8_endpoints_init(srv, &epcfg) == 0,
              "q4_http_v8_endpoints_init configures notes_db_path live");
    }

    /* 5d. Live POST /v1/harmony/quran/tajweed */
    {
        char body[2048], req[3072];
        snprintf(body, sizeof(body), "{\"text\":\"%s\",\"max_bytes\":4096}", k_ayat_kursi_uthmani);
        snprintf(req, sizeof(req),
                 "POST /v1/harmony/quran/tajweed HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(body), body);
        char *r = ep_http_roundtrip(port, req);
        const char *jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"words\":[") != NULL &&
              strstr(jb, "\"waqf\":[") != NULL &&
              strstr(jb, "\"rules\":[") != NULL &&
              strstr(jb, "<quran_tajweed_analysis>") != NULL,
              "live HTTP POST /v1/harmony/quran/tajweed succeeds with full analysis JSON");
        dump_json_sample("http_tajweed", jb);
        free(r);
    }

    /* 5d2. Live POST /v1/harmony/quran/verify + GET/POST /v1/harmony/quran/lookup */
    {
        size_t pack_len = 0u;
        uint8_t *pack = build_ep_hqur_fixture(&pack_len);
        CHECK(pack != NULL &&
              q4_v8_endpoints_set_quran_db_memory(q4_http_v8_endpoints(srv), pack, pack_len) == 0,
              "attach HQUR fixture live to running HTTP server");
        free(pack);

        char body[3072], req[4096];
        snprintf(body, sizeof(body), "{\"text\":\"%s\",\"include_tajweed\":true}", k_ep_kursi_corrupted);
        snprintf(req, sizeof(req),
                 "POST /v1/harmony/quran/verify HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(body), body);
        char *r = ep_http_roundtrip(port, req);
        const char *jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"verdict\":\"MISMATCH_WITH_DIFF\"") != NULL &&
              extract_json_u64_field(jb, "diff_count") == 2ULL &&
              strstr(jb, "\"word_index\":16") != NULL &&
              strstr(jb, "\"word_index\":43") != NULL,
              "live HTTP POST /v1/harmony/quran/verify recovers Task 1.3 Ayat al-Kursi with 2 diffs");
        dump_json_sample("http_quran_verify", jb);
        free(r);

        snprintf(req, sizeof(req),
                 "GET /v1/harmony/quran/lookup?surah=22&ayah=77 HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_key);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"has_sajdah\":true") != NULL,
              "live HTTP GET /v1/harmony/quran/lookup?surah=22&ayah=77 returns 15th Sajdah");
        dump_json_sample("http_quran_lookup_get", jb);
        free(r);

        const char *lbody = "{\"query\":\"وسع كرسيه السماوات\",\"top_k\":2}";
        snprintf(req, sizeof(req),
                 "POST /v1/harmony/quran/lookup HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(lbody), lbody);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"mode\":\"search\"") != NULL &&
              extract_json_u64_field(jb, "surah") == 2ULL &&
              extract_json_u64_field(jb, "ayah") == 255ULL,
              "live HTTP POST /v1/harmony/quran/lookup searches Ayat al-Kursi");
        dump_json_sample("http_quran_lookup_post", jb);
        free(r);

        snprintf(req, sizeof(req),
                 "DELETE /v1/harmony/quran/lookup HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_key);
        r = ep_http_roundtrip(port, req);
        CHECK(r && strstr(r, "405 Method Not Allowed") != NULL,
              "live HTTP DELETE /v1/harmony/quran/lookup rejected with 405");
        free(r);
    }

    /* 5e. Live Notes CRUD over HTTP (POST -> GET -> PUT -> POST /query -> DELETE ?id=) */
    uint64_t note_id_keep = 0ULL;
    uint64_t note_id_del  = 0ULL;
    {
        const char *b1 = "{\"subject\":\"Coffee Preference\",\"body\":\"User loves dark roast espresso with cardamom every morning\",\"tags\":\"coffee,prefs\"}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/harmony/notes HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(b1), b1);
        char *r = ep_http_roundtrip(port, req);
        const char *jb = http_body_ptr(r);
        note_id_keep = extract_json_u64_field(jb, "id");
        CHECK(r && strstr(r, "200 OK") != NULL && note_id_keep > 0ULL,
              "live HTTP POST /v1/harmony/notes creates note #1");
        dump_json_sample("http_notes_post1", jb);
        free(r);

        const char *b2 = "{\"subject\":\"Temp Secret\",\"body\":\"HTTP_CANARY_SCRUB_XYZ999\",\"tags\":\"tmp\"}";
        snprintf(req, sizeof(req),
                 "POST /v1/harmony/notes HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(b2), b2);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        note_id_del = extract_json_u64_field(jb, "id");
        CHECK(r && strstr(r, "200 OK") != NULL && note_id_del > 0ULL && note_id_del != note_id_keep,
              "live HTTP POST /v1/harmony/notes creates note #2");
        free(r);

        /* PUT edit note #1 */
        char put_b[512];
        snprintf(put_b, sizeof(put_b),
                 "{\"id\":%llu,\"body\":\"User prefers Ethiopian dark roast espresso with cardamom and zero sugar\"}",
                 (unsigned long long)note_id_keep);
        snprintf(req, sizeof(req),
                 "PUT /v1/harmony/notes HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(put_b), put_b);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "Ethiopian dark roast") != NULL,
              "live HTTP PUT /v1/harmony/notes edits note #1");
        dump_json_sample("http_notes_put", jb);
        free(r);

        /* GET /v1/harmony/notes */
        snprintf(req, sizeof(req),
                 "GET /v1/harmony/notes HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_key);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              extract_json_u64_field(jb, "live_notes") == 2ULL,
              "live HTTP GET /v1/harmony/notes lists 2 notes + stats");
        dump_json_sample("http_notes_get", jb);
        free(r);

        /* POST /v1/harmony/notes/query */
        const char *qb = "{\"query\":\"espresso cardamom coffee\",\"top_k\":3}";
        snprintf(req, sizeof(req),
                 "POST /v1/harmony/notes/query HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(qb), qb);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              extract_json_u64_field(jb, "hit_count") >= 1ULL &&
              strstr(jb, "<user_notes>") != NULL,
              "live HTTP POST /v1/harmony/notes/query returns hits + <user_notes> block");
        dump_json_sample("http_notes_query", jb);
        free(r);

        /* DELETE /v1/harmony/notes?id=<note_id_del> */
        snprintf(req, sizeof(req),
                 "DELETE /v1/harmony/notes?id=%llu HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n",
                 (unsigned long long)note_id_del, k_key);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"erased\":true") != NULL &&
              extract_json_u64_field(jb, "live_notes") == 1ULL &&
              !file_contains_bytes(db_path, "HTTP_CANARY_SCRUB_XYZ999"),
              "live HTTP DELETE /v1/harmony/notes?id=<N> scrubs & compacts disk cleanly");
        dump_json_sample("http_notes_delete", jb);
        free(r);

        /* Regression [P1-3]: Path-ID with query string + '&' injection guard */
        const char *b3 = "{\"subject\":\"Path ID Canary\",\"body\":\"HTTP_PATH_CANARY_777\",\"tags\":\"path\"}";
        snprintf(req, sizeof(req),
                 "POST /v1/harmony/notes HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(b3), b3);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        uint64_t note_id_path = extract_json_u64_field(jb, "id");
        CHECK(r && strstr(r, "200 OK") != NULL && note_id_path > 0ULL,
              "live HTTP POST /v1/harmony/notes creates note #3 for REST path-ID regression");
        free(r);

        /* 3a: GET /v1/harmony/notes/<id>?foo=bar MUST return single note, NOT all-notes list */
        snprintf(req, sizeof(req),
                 "GET /v1/harmony/notes/%llu?foo=bar HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n",
                 (unsigned long long)note_id_keep, k_key);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"note\":{") != NULL &&
              strstr(jb, "\"notes\":[") == NULL &&
              extract_json_u64_field(jb, "id") == note_id_keep,
              "GET /v1/harmony/notes/<id>?foo=bar returns single note (not full list)");
        dump_json_sample("http_notes_get_path_qs", jb);
        free(r);

        /* 3c: DELETE /v1/harmony/notes/<id>&injected=1 MUST fail 400 invalid_id & NOT erase! */
        snprintf(req, sizeof(req),
                 "DELETE /v1/harmony/notes/%llu&injected=1 HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n",
                 (unsigned long long)note_id_path, k_key);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        CHECK(r && strstr(r, "400 Bad Request") != NULL && jb &&
              strstr(jb, "\"invalid_id\"") != NULL,
              "DELETE /v1/harmony/notes/<id>&injected=1 rejected with 400 invalid_id");
        free(r);

        /* Verify note_id_path survived the rejected '&' injection untouched */
        snprintf(req, sizeof(req),
                 "GET /v1/harmony/notes/%llu HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n",
                 (unsigned long long)note_id_path, k_key);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "HTTP_PATH_CANARY_777") != NULL,
              "note survives rejected '&' path-injection DELETE intact");
        free(r);

        /* 3b: DELETE /v1/harmony/notes/<id>?confirm=1 binds path ID cleanly and erases */
        snprintf(req, sizeof(req),
                 "DELETE /v1/harmony/notes/%llu?confirm=1 HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n",
                 (unsigned long long)note_id_path, k_key);
        r = ep_http_roundtrip(port, req);
        jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"erased\":true") != NULL &&
              extract_json_u64_field(jb, "id") == note_id_path &&
              extract_json_u64_field(jb, "live_notes") == 1ULL &&
              !file_contains_bytes(db_path, "HTTP_PATH_CANARY_777"),
              "DELETE /v1/harmony/notes/<id>?confirm=1 binds path ID, scrubs & compacts");
        dump_json_sample("http_notes_delete_path_qs", jb);
        free(r);
    }

    /* 5f. Live /v1/chat/completions opt-in X-Harmony-Use-Notes: 1 increases prompt_tokens */
    {
        const char *chat_b =
            "{\"stream\":false,\"max_tokens\":2,\"temperature\":0,\"reasoning_effort\":\"off\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"How do I like my espresso coffee with cardamom?\"}]}";
        char req_plain[1024], req_notes[1024];
        snprintf(req_plain, sizeof(req_plain),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(chat_b), chat_b);
        snprintf(req_notes, sizeof(req_notes),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nX-Harmony-Use-Notes: 1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(chat_b), chat_b);

        char *r_plain = ep_http_roundtrip(port, req_plain);
        char *r_notes = ep_http_roundtrip(port, req_notes);
        uint64_t pt_plain = extract_json_u64_field(http_body_ptr(r_plain), "prompt_tokens");
        uint64_t pt_notes = extract_json_u64_field(http_body_ptr(r_notes), "prompt_tokens");
        CHECK(r_plain && strstr(r_plain, "200 OK") != NULL &&
              r_notes && strstr(r_notes, "200 OK") != NULL &&
              pt_notes > pt_plain,
              "X-Harmony-Use-Notes: 1 injects <user_notes> into /v1/chat/completions prompt");
        free(r_plain);
        free(r_notes);

        /* Regression [P1-1]: Structured array-content system message MUST also receive <user_notes> */
        const char *chat_struct_sys =
            "{\"stream\":false,\"max_tokens\":2,\"temperature\":0,\"reasoning_effort\":\"off\","
            "\"messages\":["
            "{\"role\":\"system\",\"content\":[{\"type\":\"text\",\"text\":\"You are a concise assistant.\"}]},"
            "{\"role\":\"user\",\"content\":\"How do I like my espresso coffee with cardamom?\"}"
            "]}";
        snprintf(req_plain, sizeof(req_plain),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(chat_struct_sys), chat_struct_sys);
        snprintf(req_notes, sizeof(req_notes),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nX-Harmony-Use-Notes: 1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(chat_struct_sys), chat_struct_sys);

        r_plain = ep_http_roundtrip(port, req_plain);
        r_notes = ep_http_roundtrip(port, req_notes);
        pt_plain = extract_json_u64_field(http_body_ptr(r_plain), "prompt_tokens");
        pt_notes = extract_json_u64_field(http_body_ptr(r_notes), "prompt_tokens");
        CHECK(r_plain && strstr(r_plain, "200 OK") != NULL &&
              r_notes && strstr(r_notes, "200 OK") != NULL &&
              pt_notes > pt_plain,
              "X-Harmony-Use-Notes: 1 appends <user_notes> to structured array-content system message");
        free(r_plain);
        free(r_notes);
    }

    /* 5g. Live POST /v1/harmony/salient/scan & opt-in X-Harmony-Noise-Gate: 1 on chat */
    {
        char b64[3073];
        build_base64_flood(b64, 3072u);

        char sbody[4096], sreq[5120];
        snprintf(sbody, sizeof(sbody), "{\"text\":\"Summary request: %s Thanks.\"}", b64);
        snprintf(sreq, sizeof(sreq),
                 "POST /v1/harmony/salient/scan HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(sbody), sbody);
        char *rs = ep_http_roundtrip(port, sreq);
        const char *jb = http_body_ptr(rs);
        CHECK(rs && strstr(rs, "200 OK") != NULL && jb &&
              extract_json_u64_field(jb, "chunks_total") >= 40ULL &&
              extract_json_u64_field(jb, "chunks_shed") >= 35ULL &&
              extract_json_u64_field(jb, "budget_bytes") > 0ULL &&
              strstr(jb, "\"active_spans\":[") != NULL,
              "live HTTP POST /v1/harmony/salient/scan returns shed stats + budget + spans");
        dump_json_sample("http_salient_scan", jb);
        free(rs);

        char st_req[512];
        snprintf(st_req, sizeof(st_req),
                 "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_key);
        char *r_st0 = ep_http_roundtrip(port, st_req);
        uint64_t comp0 = extract_json_u64_field(http_body_ptr(r_st0), "noise_gate_compactions");
        uint64_t shed0 = extract_json_u64_field(http_body_ptr(r_st0), "noise_chunks_shed");
        free(r_st0);

        /* Chat with 3 KiB base64 flood: X-Harmony-Noise-Gate: 1 dramatically cuts prompt_tokens! */
        char cbody[4096], creq_raw[5120], creq_ng[5120];
        snprintf(cbody, sizeof(cbody),
                 "{\"stream\":false,\"max_tokens\":2,\"temperature\":0,\"reasoning_effort\":\"off\","
                 "\"messages\":[{\"role\":\"user\",\"content\":\"Question: %s Answer yes.\"}]}", b64);
        snprintf(creq_raw, sizeof(creq_raw),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(cbody), cbody);
        snprintf(creq_ng, sizeof(creq_ng),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nX-Harmony-Noise-Gate: 1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(cbody), cbody);
        char *r_raw = ep_http_roundtrip(port, creq_raw);
        char *r_ng  = ep_http_roundtrip(port, creq_ng);
        uint64_t pt_raw = extract_json_u64_field(http_body_ptr(r_raw), "prompt_tokens");
        uint64_t pt_ng  = extract_json_u64_field(http_body_ptr(r_ng), "prompt_tokens");
        CHECK(r_raw && strstr(r_raw, "200 OK") != NULL &&
              r_ng && strstr(r_ng, "200 OK") != NULL &&
              pt_ng > 0ULL && pt_raw > pt_ng * 2ULL,
              "X-Harmony-Noise-Gate: 1 compacts base64 flood before NPU prefill (>2x token cut)");
        free(r_raw);
        free(r_ng);

        char *r_st1 = ep_http_roundtrip(port, st_req);
        uint64_t comp1 = extract_json_u64_field(http_body_ptr(r_st1), "noise_gate_compactions");
        uint64_t shed1 = extract_json_u64_field(http_body_ptr(r_st1), "noise_chunks_shed");
        free(r_st1);
        uint64_t plain_shed_delta = (shed1 >= shed0) ? (shed1 - shed0) : 0ULL;
        CHECK(comp1 == comp0 + 1ULL && plain_shed_delta >= 35ULL,
              "plain chat noise gate records exactly 1 compaction");

        /* Regression [P1-2]: Structured array-content message compacts ONCE (0 double-count!) */
        snprintf(cbody, sizeof(cbody),
                 "{\"stream\":false,\"max_tokens\":2,\"temperature\":0,\"reasoning_effort\":\"off\","
                 "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\","
                 "\"text\":\"Question: %s Answer yes.\"}]}]}", b64);
        snprintf(creq_ng, sizeof(creq_ng),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nX-Harmony-Noise-Gate: 1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(cbody), cbody);
        char *r_sng = ep_http_roundtrip(port, creq_ng);
        uint64_t pt_sng = extract_json_u64_field(http_body_ptr(r_sng), "prompt_tokens");
        free(r_sng);

        char *r_st2 = ep_http_roundtrip(port, st_req);
        uint64_t comp2 = extract_json_u64_field(http_body_ptr(r_st2), "noise_gate_compactions");
        uint64_t shed2 = extract_json_u64_field(http_body_ptr(r_st2), "noise_chunks_shed");
        free(r_st2);
        CHECK(pt_sng == pt_ng &&
              comp2 == comp1 + 1ULL &&
              (shed2 - shed1) == plain_shed_delta,
              "structured array-content chat noise gate compacts ONCE (exact 1x chunks_shed, 0 double-count)");

        /* Clean Uthmani Quran prompt with X-Harmony-Noise-Gate: 1 -> EXACT 0-token diff! */
        snprintf(cbody, sizeof(cbody),
                 "{\"stream\":false,\"max_tokens\":2,\"temperature\":0,\"reasoning_effort\":\"off\","
                 "\"messages\":[{\"role\":\"user\",\"content\":\"%s\"}]}", k_ayat_kursi_uthmani);
        snprintf(creq_raw, sizeof(creq_raw),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(cbody), cbody);
        snprintf(creq_ng, sizeof(creq_ng),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nX-Harmony-Noise-Gate: 1\r\n"
                 "Content-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s", k_key, strlen(cbody), cbody);
        r_raw = ep_http_roundtrip(port, creq_raw);
        r_ng  = ep_http_roundtrip(port, creq_ng);
        pt_raw = extract_json_u64_field(http_body_ptr(r_raw), "prompt_tokens");
        pt_ng  = extract_json_u64_field(http_body_ptr(r_ng), "prompt_tokens");
        CHECK(r_raw && strstr(r_raw, "200 OK") != NULL &&
              r_ng && strstr(r_ng, "200 OK") != NULL &&
              pt_raw == pt_ng && pt_raw > 0ULL,
              "X-Harmony-Noise-Gate: 1 has 0.00% false shedding (exact 0-token diff) on Uthmani Quran");
        free(r_raw);
        free(r_ng);
    }

    /* 5h. Final GET /v1/harmony/v8-status reports exact live counters */
    {
        char req[512];
        snprintf(req, sizeof(req),
                 "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_key);
        char *r = ep_http_roundtrip(port, req);
        const char *jb = http_body_ptr(r);
        CHECK(r && strstr(r, "200 OK") != NULL && jb &&
              strstr(jb, "\"tajweed_ready\":true") != NULL &&
              strstr(jb, "\"quran_db_ready\":true") != NULL &&
              extract_json_u64_field(jb, "quran_verify_requests") == 1ULL &&
              extract_json_u64_field(jb, "quran_lookup_requests") == 2ULL &&
              strstr(jb, "\"notes_ready\":true") != NULL &&
              extract_json_u64_field(jb, "notes_count") == 1ULL &&
              extract_json_u64_field(jb, "noise_chunks_shed") >= 100ULL &&
              extract_json_u64_field(jb, "tajweed_requests") == 1ULL &&
              extract_json_u64_field(jb, "notes_chat_injections") == 2ULL &&
              extract_json_u64_field(jb, "noise_gate_compactions") == 2ULL &&
              strstr(jb, "\"medium\"") == NULL,
              "final GET /v1/harmony/v8-status reports exact live tajweed/quran_db/notes/noise counters");
        dump_json_sample("http_v8_status_final", jb);
        free(r);
    }

    q4_http_stop(srv);
    pthread_join(th, NULL);
    q4_http_destroy(srv);
    q4_engine_close(eng);
    (void)unlink(db_path);
}
#endif /* Q4_V8_EP_TEST_WITH_HTTP */

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    const char *dump_path = getenv("Q4_V8_EP_DUMP_JSON");
    if (dump_path && dump_path[0]) {
        g_json_dump_fp = fopen(dump_path, "wb");
    }

    printf("=== Harmony V8 Live Core Engine Endpoints Verification Suite ===\n");
    test_quran_tajweed_endpoint();
    test_bilingual_notes_crud_and_scrub();
    test_salient_scan_and_noise_gate();
    test_quran_verify_and_lookup_endpoints();
    test_tsan_8thread_stress();
#ifdef Q4_V8_EP_TEST_WITH_HTTP
    test_live_http_endpoints();
#endif

    if (g_json_dump_fp) {
        fclose(g_json_dump_fp);
        g_json_dump_fp = NULL;
    }
    printf("\nSUMMARY: passed=%d failed=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
