/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_quran_verify.c - Pure-C11 Verification, Fail-Closed Security,
 *                             Task 1.3 Ayat al-Kursi Recovery, Thread-Safety
 *                             & Optional Full-6,236-Ayah Pack Suite for
 *                             include/q4_quran_verify.h / src/q4_quran_verify.c
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_quran_verify.h"
#include "q4_quran_tajweed.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        if (cond) {                                                               \
            g_pass++;                                                             \
        } else {                                                                  \
            g_fail++;                                                             \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
        }                                                                         \
    } while (0)

/* =========================================================================
 * Minimal In-Memory HQUR v1 Pack Builder for Self-Contained Unit Tests
 * (Zero binary blobs committed in git!)
 * ========================================================================= */

static void wr16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
}

static void wr32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static uint32_t rotr32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void test_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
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
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bit_len = (uint64_t)len * 8ULL;
    size_t total_blocks = ((len + 9u) + 63u) / 64u;
    for (size_t blk = 0u; blk < total_blocks; blk++) {
        uint8_t block[64];
        size_t off = blk * 64u;
        memset(block, 0, sizeof(block));
        if (off < len) {
            size_t avail = len - off;
            size_t take = (avail > 64u) ? 64u : avail;
            memcpy(block, data + off, take);
            if (avail < 64u) block[avail] = 0x80u;
        } else if (off == len) {
            block[0] = 0x80u;
        }
        if (blk + 1u == total_blocks) {
            for (int i = 0; i < 8; i++) block[63 - i] = (uint8_t)((bit_len >> (unsigned)(i * 8)) & 0xFFu);
        }
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)block[i * 4] << 24u) | ((uint32_t)block[i * 4 + 1] << 16u) |
                   ((uint32_t)block[i * 4 + 2] << 8u) | ((uint32_t)block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    for (int i = 0; i < 8; i++) {
        out[i * 4 + 0] = (uint8_t)((h[i] >> 24u) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((h[i] >> 16u) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((h[i] >> 8u) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(h[i] & 0xFFu);
    }
}

static uint32_t test_adler32(const uint8_t *d, size_t n) {
    uint32_t s1 = 1u, s2 = 0u;
    for (size_t i = 0u; i < n; i++) {
        s1 = (s1 + d[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16u) | s1;
}

/* Verbatim Tanzil Uthmani Ayat al-Kursi (2:255) — exact 50 words */
static const char *k_kursi_canonical =
    "ٱللَّهُ لَآ إِلَٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
    "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ "
    "لَّهُۥ مَا فِى ٱلسَّمَٰوَٰتِ وَمَا فِى ٱلْأَرْضِ ۗ "
    "مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦ ۚ "
    "يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ ۖ "
    "وَلَا يُحِيطُونَ بِشَىْءٍ مِّنْ عِلْمِهِۦٓ إِلَّا بِمَا شَآءَ ۚ "
    "وَسِعَ كُرْسِيُّهُ ٱلسَّمَٰوَٰتِ وَٱلْأَرْضَ ۖ "
    "وَلَا يَـُٔودُهُۥ حِفْظُهُمَا ۚ "
    "وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ";

/* Exact Task 1.3 corrupted Nuqta-0.8B OCR string for Ayat al-Kursi (2:255):
 *   - Word 16 corrupted: `ٱلسَّمَٰتِ` (dropped `وَٰ` vs canonical `ٱلسَّمَٰوَٰتِ`)
 *   - Word 43 corrupted: `لَتَّٰلࣱا`  (severe OCR garble vs canonical `ٱلسَّمَٰوَٰتِ`) */
static const char *k_kursi_task13_ocr_corrupted =
    "ٱللَّهُ لَآ إِلَٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
    "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ "
    "لَّهُۥ مَا فِى ٱلسَّمَٰتِ وَمَا فِى ٱلْأَرْضِ ۗ "
    "مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦ ۚ "
    "يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ ۖ "
    "وَلَا يُحِيطُونَ بِشَىْءٍ مِّنْ عِلْمِهِۦٓ إِلَّا بِمَا شَآءَ ۚ "
    "وَسِعَ كُرْسِيُّهُ لَتَّٰلࣱا وَٱلْأَرْضَ ۖ "
    "وَلَا يَـُٔودُهُۥ حِفْظُهُمَا ۚ "
    "وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ";

typedef struct fix_ayah {
    uint16_t surah, ayah, page;
    uint8_t juz, sajdah;
    const char *text;
} fix_ayah_t;

static uint8_t *build_fixture_hqur(bool wrap_zlib_stored, size_t *out_len) {
    static const fix_ayah_t k_ay[] = {
        { 1, 1, 1, 1, 0, "بِسْمِ ٱللَّهِ ٱلرَّحْمَٰنِ ٱلرَّحِيمِ" },
        { 1, 6, 1, 1, 0, "ٱهْدِنَا ٱلصِّرَٰطَ ٱلْمُسْتَقِيمَ" },
        { 1, 7, 1, 1, 0, "صِرَٰطَ ٱلَّذِينَ أَنْعَمْتَ عَلَيْهِمْ غَيْرِ ٱلْمَغْضُوبِ عَلَيْهِمْ وَلَا ٱلضَّآلِّينَ" },
        { 2, 255, 42, 3, 0, NULL }, /* filled with k_kursi_canonical */
        { 22, 77, 341, 17, 1, "يَٰٓأَيُّهَا ٱلَّذِينَ ءَامَنُوا۟ ٱرْكَعُوا۟ وَٱسْجُدُوا۟ وَٱعْبُدُوا۟ رَبَّكُمْ وَٱفْعَلُوا۟ ٱلْخَيْرَ لَعَلَّكُمْ تُفْلِحُونَ ۩" },
        { 55, 13, 531, 27, 0, "فَبِأَىِّ ءَالَآءِ رَبِّكُمَا تُكَذِّبَانِ" },
        { 55, 16, 531, 27, 0, "فَبِأَىِّ ءَالَآءِ رَبِّكُمَا تُكَذِّبَانِ" }
    };
    const uint16_t n_surahs = 4u;
    const uint32_t n_ayahs  = 7u;
    const char *attr = "Tanzil Quran Text (Uthmani, CC BY 3.0) - https://tanzil.net";
    size_t attr_len = strlen(attr);

    size_t sec1_sz = (size_t)n_surahs * 64u;
    size_t sec2_sz = 2u * 4u;
    size_t sec3_sz = 1u * 6u;
    size_t sec4_sz = 1u * 4u;
    size_t sec5_sz = (size_t)n_ayahs * 16u;

    size_t pool_sz = 4u + attr_len + 1u;
    for (uint32_t i = 0u; i < n_ayahs; i++) {
        const char *t = k_ay[i].text ? k_ay[i].text : k_kursi_canonical;
        pool_sz += strlen(t) + 1u;
    }

    size_t raw_sz = sec1_sz + sec2_sz + sec3_sz + sec4_sz + sec5_sz + pool_sz;
    uint8_t *raw = (uint8_t *)calloc(1u, raw_sz);
    if (!raw) return NULL;

    /* Section 1: 4 surahs (1, 2, 22, 55) */
    struct { uint16_t s, cnt, sp, ep; uint32_t first; uint8_t pl, bp, ord; const char *en, *ar; } sm[4] = {
        { 1,  3, 1,   1,   0, 0, 0, 5,   "Al-Faatiha", "الفاتحة" },
        { 2,  1, 42,  42,  3, 1, 1, 87,  "Al-Baqara",  "البقرة"  },
        { 22, 1, 341, 341, 4, 1, 1, 103, "Al-Hajj",    "الحج"    },
        { 55, 2, 531, 531, 5, 1, 1, 97,  "Ar-Rahmaan", "الرحمن"  }
    };
    for (uint16_t i = 0u; i < n_surahs; i++) {
        uint8_t *r = raw + (size_t)i * 64u;
        wr16_le(r + 0u, sm[i].s);
        wr16_le(r + 2u, sm[i].cnt);
        wr32_le(r + 4u, sm[i].first);
        r[8]  = sm[i].pl;
        r[9]  = sm[i].bp;
        r[10] = sm[i].ord;
        wr16_le(r + 12u, sm[i].sp);
        wr16_le(r + 14u, sm[i].ep);
        snprintf((char *)(r + 16u), 24u, "%s", sm[i].en);
        snprintf((char *)(r + 40u), 24u, "%s", sm[i].ar);
    }

    size_t off = sec1_sz;
    /* Section 2: 2 pages */
    wr16_le(raw + off + 0u, 1u); wr16_le(raw + off + 2u, 1u);
    wr16_le(raw + off + 4u, 2u); wr16_le(raw + off + 6u, 255u);
    off += sec2_sz;
    /* Section 3: 1 sajdah (22:77) */
    wr16_le(raw + off + 0u, 22u); wr16_le(raw + off + 2u, 77u); raw[off + 4u] = 1u;
    off += sec3_sz;
    /* Section 4: 1 juz */
    wr16_le(raw + off + 0u, 1u); wr16_le(raw + off + 2u, 1u);
    off += sec4_sz;

    size_t sec5_off = off;
    size_t sec6_off = sec5_off + sec5_sz;
    wr32_le(raw + sec6_off, (uint32_t)attr_len);
    memcpy(raw + sec6_off + 4u, attr, attr_len + 1u);
    size_t cur_pool = 4u + attr_len + 1u;

    for (uint32_t i = 0u; i < n_ayahs; i++) {
        const char *t = k_ay[i].text ? k_ay[i].text : k_kursi_canonical;
        size_t tl = strlen(t);
        uint8_t *r = raw + sec5_off + (size_t)i * 16u;
        wr16_le(r + 0u, k_ay[i].surah);
        wr16_le(r + 2u, k_ay[i].ayah);
        wr16_le(r + 4u, k_ay[i].page);
        r[6] = k_ay[i].juz;
        r[7] = k_ay[i].sajdah;
        wr32_le(r + 8u, (uint32_t)cur_pool);
        wr32_le(r + 12u, (uint32_t)tl);
        memcpy(raw + sec6_off + cur_pool, t, tl + 1u);
        cur_pool += tl + 1u;
    }

    uint8_t sha[32];
    test_sha256(raw, raw_sz, sha);

    uint8_t *payload = raw;
    size_t stored_sz = raw_sz;
    uint8_t *zbuf = NULL;
    uint16_t hdr_flags = 0u;

    if (wrap_zlib_stored) {
        /* Valid RFC 1950 zlib stream with single stored DEFLATE block (BTYPE=00) */
        stored_sz = 2u + 5u + raw_sz + 4u;
        zbuf = (uint8_t *)malloc(stored_sz);
        if (!zbuf) { free(raw); return NULL; }
        zbuf[0] = 0x78u;
        zbuf[1] = 0x01u;
        zbuf[2] = 0x01u; /* BFINAL=1, BTYPE=00 */
        wr16_le(zbuf + 3u, (uint16_t)raw_sz);
        wr16_le(zbuf + 5u, (uint16_t)(~((uint16_t)raw_sz)));
        memcpy(zbuf + 7u, raw, raw_sz);
        uint32_t adl = test_adler32(raw, raw_sz);
        zbuf[7u + raw_sz + 0u] = (uint8_t)((adl >> 24u) & 0xFFu);
        zbuf[7u + raw_sz + 1u] = (uint8_t)((adl >> 16u) & 0xFFu);
        zbuf[7u + raw_sz + 2u] = (uint8_t)((adl >> 8u) & 0xFFu);
        zbuf[7u + raw_sz + 3u] = (uint8_t)(adl & 0xFFu);
        payload = zbuf;
        hdr_flags = Q4_HQUR_FLAG_ZLIB;
    }

    uint8_t *pack = (uint8_t *)calloc(1u, Q4_HQUR_HEADER_BYTES + stored_sz);
    if (!pack) { free(zbuf); free(raw); return NULL; }
    wr32_le(pack + 0u, Q4_HQUR_MAGIC_LE);
    wr16_le(pack + 4u, Q4_HQUR_VERSION);
    wr16_le(pack + 6u, hdr_flags);
    wr32_le(pack + 8u, (uint32_t)raw_sz);
    wr32_le(pack + 12u, (uint32_t)stored_sz);
    wr16_le(pack + 16u, n_surahs);
    wr32_le(pack + 18u, n_ayahs);
    wr16_le(pack + 22u, 2u);
    wr16_le(pack + 24u, 1u);
    wr16_le(pack + 26u, 1u);
    wr32_le(pack + 28u, 0u);
    memcpy(pack + 32u, sha, 32u);
    memcpy(pack + Q4_HQUR_HEADER_BYTES, payload, stored_sz);

    *out_len = Q4_HQUR_HEADER_BYTES + stored_sz;
    free(zbuf);
    free(raw);
    return pack;
}

typedef struct tsan_verify_arg {
    const q4_quran_db_t *db;
    int                  iters;
    int                  errors;
} tsan_verify_arg_t;

static void *tsan_verify_worker(void *p) {
    tsan_verify_arg_t *a = (tsan_verify_arg_t *)p;
    q4_quran_verify_result_t res;
    q4_quran_verify_result_init(&res);
    for (int i = 0; i < a->iters; i++) {
        if (q4_quran_verify_text(a->db, k_kursi_task13_ocr_corrupted,
                                 strlen(k_kursi_task13_ocr_corrupted), 0u, &res) != 0 ||
            res.verdict != Q4_QURAN_VERIFY_MISMATCH_WITH_DIFF ||
            res.surah != 2u || res.ayah_start != 255u || res.diff_count != 2u) {
            a->errors++;
            break;
        }
    }
    q4_quran_verify_result_free(&res);
    return NULL;
}

static void run_core_verification_checks(const q4_quran_db_t *db, const char *label) {
    q4_quran_verify_result_t res;
    q4_quran_verify_result_init(&res);

    /* 1. Verbatim canonical Ayat al-Kursi (2:255) -> EXACT_MATCH, 50/50 words, 0 diffs! */
    CHECK(q4_quran_verify_text(db, k_kursi_canonical, strlen(k_kursi_canonical), 0u, &res) == 0 &&
          res.verdict == Q4_QURAN_VERIFY_EXACT_MATCH &&
          res.verified &&
          res.surah == 2u && res.ayah_start == 255u && res.ayah_end == 255u &&
          res.word_start == 1u && res.word_end == 50u &&
          res.madani_page == 42u && res.juz == 3u &&
          res.canonical_word_count == 50u && res.diff_count == 0u &&
          res.canonical_text != NULL && strcmp(res.canonical_text, k_kursi_canonical) == 0,
          label);

    /* 2. Task 1.3 corrupted Nuqta-0.8B Ayat al-Kursi (`ٱلسَّمَٰتِ` w16 & `لَتَّٰلࣱا` w43)
     *    -> MUST recover 50/50 exact canonical 2:255 AND flag BOTH exact corrupted words! */
    CHECK(q4_quran_verify_text(db, k_kursi_task13_ocr_corrupted,
                               strlen(k_kursi_task13_ocr_corrupted), 0u, &res) == 0 &&
          res.verdict == Q4_QURAN_VERIFY_MISMATCH_WITH_DIFF &&
          res.verified &&
          res.surah == 2u && res.ayah_start == 255u && res.ayah_end == 255u &&
          res.word_start == 1u && res.word_end == 50u &&
          res.madani_page == 42u &&
          res.canonical_word_count == 50u &&
          res.canonical_text != NULL && strcmp(res.canonical_text, k_kursi_canonical) == 0 &&
          res.diff_count == 2u,
          "Task 1.3 corrupted Ayat al-Kursi recovers 50/50 exact 2:255 with exact 2 diffs");

    if (res.diff_count >= 2u) {
        CHECK(res.diffs[0].word_index == 16u &&
              res.diffs[0].kind == Q4_QURAN_DIFF_LETTER &&
              strcmp(res.diffs[0].observed, "ٱلسَّمَٰتِ") == 0 &&
              strcmp(res.diffs[0].canonical, "ٱلسَّمَٰوَٰتِ") == 0,
              "Diff[0] flags exact Word 16: ٱلسَّمَٰتِ -> ٱلسَّمَٰوَٰتِ");
        CHECK(res.diffs[1].word_index == 43u &&
              res.diffs[1].kind == Q4_QURAN_DIFF_LETTER &&
              strcmp(res.diffs[1].observed, "لَتَّٰلࣱا") == 0 &&
              strcmp(res.diffs[1].canonical, "ٱلسَّمَٰوَٰتِ") == 0,
              "Diff[1] flags exact Word 43: لَتَّٰلࣱا -> ٱلسَّمَٰوَٰتِ");
    }

    /* 3. Dual-skeleton Imla'ei alignment (`صراط الذين أنعمت عليهم...` -> `1:7`) */
    {
        const char *imlaei_fatiha7 =
            "صراط الذين أنعمت عليهم غير المغضوب عليهم ولا الضالين";
        CHECK(q4_quran_verify_text(db, imlaei_fatiha7, strlen(imlaei_fatiha7), 0u, &res) == 0 &&
              res.verdict == Q4_QURAN_VERIFY_MISMATCH_WITH_DIFF &&
              res.verified && res.surah == 1u && res.ayah_start == 7u &&
              res.diff_count > 0u &&
              res.canonical_text != NULL && strstr(res.canonical_text, "ٱلضَّآلِّينَ") != NULL,
              "Unvocalized Imla'ei 1:7 aligns cleanly to canonical Uthmani 1:7 via dual-skeleton");
    }

    /* 4. Single harakah error detection (`لَا` missing Maddah U+0653 -> HARAKAH diff!)
     *    Include unique continuation `لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ` so 2:255 is unambiguous vs 3:2! */
    {
        const char *missing_maddah =
            "ٱللَّهُ لَا إِلَٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
            "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ";
        CHECK(q4_quran_verify_text(db, missing_maddah, strlen(missing_maddah), 0u, &res) == 0 &&
              res.verdict == Q4_QURAN_VERIFY_MISMATCH_WITH_DIFF &&
              res.surah == 2u && res.ayah_start == 255u &&
              res.diff_count == 1u &&
              res.diffs[0].word_index == 2u &&
              res.diffs[0].kind == Q4_QURAN_DIFF_HARAKAH,
              "Single dropped Maddah U+0653 on `لَا` caught as harakah_mismatch");
    }

    /* 5. Fail-closed NOT_QURAN on non-Quran Arabic & Latin */
    {
        static const char *non_quran[] = {
            "ذهب محمد إلى المدرسة في الصباح الباكر مع أصدقائه",
            "مرحبا بكم في تطبيق هارموني للذكاء الاصطناعي المحلي",
            "Hello world this is English text with no Quran verses",
            ""
        };
        for (size_t i = 0u; i < sizeof(non_quran) / sizeof(non_quran[0]); i++) {
            CHECK(q4_quran_verify_text(db, non_quran[i], strlen(non_quran[i]), 0u, &res) == 0 &&
                  res.verdict == Q4_QURAN_VERIFY_NOT_QURAN &&
                  !res.verified && res.canonical_text == NULL,
                  "Non-Quran Arabic/English/empty fails closed as NOT_QURAN");
        }
    }

    /* 6. Fail-closed AMBIGUOUS on repeated verses (`55:13` / `55:16` / ... 31x) */
    {
        const char *rep55 = "فَبِأَىِّ ءَالَآءِ رَبِّكُمَا تُكَذِّبَانِ";
        CHECK(q4_quran_verify_text(db, rep55, strlen(rep55), 0u, &res) == 0 &&
              res.verdict == Q4_QURAN_VERIFY_AMBIGUOUS &&
              !res.verified && res.candidate_count >= 2u,
              "Repeated Surah Ar-Rahman refrain fails closed as AMBIGUOUS");
    }

    /* 7. O(1) Lookup including 15th Sajdah at 22:77 & out-of-range fail-closed */
    {
        q4_quran_ayah_view_t av;
        CHECK(q4_quran_db_lookup_ayah(db, 2u, 255u, &av) == 0 &&
              av.madani_page == 42u && av.juz == 3u && !av.has_sajdah &&
              strcmp(av.text, k_kursi_canonical) == 0,
              "lookup_ayah(2, 255) returns verbatim Ayat al-Kursi + page 42 + juz 3");
        CHECK(q4_quran_db_lookup_ayah(db, 22u, 77u, &av) == 0 &&
              av.has_sajdah && strstr(av.text, "۩") != NULL,
              "lookup_ayah(22, 77) catches 15th Sajdah with U+06E9");
        CHECK(q4_quran_db_lookup_ayah(db, 115u, 1u, &av) == -1 &&
              q4_quran_db_lookup_ayah(db, 2u, 999u, &av) == -1,
              "lookup_ayah fails closed on out-of-range surah/ayah");
    }

    /* 8. Offline Dual-Skeleton BM25 Search (b=0.24) */
    {
        q4_quran_search_hit_t hits[5];
        size_t nh = 0u;
        const char *q_ar = "وسع كرسيه السماوات";
        CHECK(q4_quran_db_search(db, q_ar, strlen(q_ar), 5u, hits, &nh) == 0 &&
              nh >= 1u && hits[0].surah == 2u && hits[0].ayah == 255u,
              "Dual-skeleton BM25 search finds 2:255 from Imla'ei query `وسع كرسيه السماوات`");
    }

    /* 9. Adversarial Waqf-strip, Waqf-swap, Sajdah-strip & Farsi-Yeh exact-fidelity checks */
    {
        /* 9a. Stripping all 8 Waqf marks from 2:255 -> 8 WAQF diffs (EXACT_MATCH only with IGNORE_WAQF) */
        const char *kursi_no_waqf =
            "ٱللَّهُ لَآ إِلَٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ "
            "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ "
            "لَّهُۥ مَا فِى ٱلسَّمَٰوَٰتِ وَمَا فِى ٱلْأَرْضِ "
            "مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦ "
            "يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ "
            "وَلَا يُحِيطُونَ بِشَىْءٍ مِّنْ عِلْمِهِۦٓ إِلَّا بِمَا شَآءَ "
            "وَسِعَ كُرْسِيُّهُ ٱلسَّمَٰوَٰتِ وَٱلْأَرْضَ "
            "وَلَا يَـُٔودُهُۥ حِفْظُهُمَا "
            "وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ";
        CHECK(q4_quran_verify_text(db, kursi_no_waqf, strlen(kursi_no_waqf), 0u, &res) == 0 &&
              res.verdict == Q4_QURAN_VERIFY_MISMATCH_WITH_DIFF &&
              res.diff_count == 8u && res.diffs[0].kind == Q4_QURAN_DIFF_WAQF,
              "Stripping all 8 Waqf marks from 2:255 flags 8 Q4_QURAN_DIFF_WAQF diffs (NEVER EXACT_MATCH!)");
        CHECK(q4_quran_verify_text(db, kursi_no_waqf, strlen(kursi_no_waqf),
                                   Q4_QURAN_VERIFY_FLAG_IGNORE_WAQF, &res) == 0 &&
              res.verdict == Q4_QURAN_VERIFY_EXACT_MATCH && res.diff_count == 0u,
              "IGNORE_WAQF flag permits Waqf-stripped 2:255 as EXACT_MATCH");

        /* 9b. Stripping Sajdah sign ۩ (U+06E9) from 22:77 -> MISMATCH_WITH_DIFF (WAQF) */
        const char *saj_stripped =
            "يَٰٓأَيُّهَا ٱلَّذِينَ ءَامَنُوا۟ ٱرْكَعُوا۟ وَٱسْجُدُوا۟ وَٱعْبُدُوا۟ رَبَّكُمْ وَٱفْعَلُوا۟ ٱلْخَيْرَ لَعَلَّكُمْ تُفْلِحُونَ";
        CHECK(q4_quran_verify_text(db, saj_stripped, strlen(saj_stripped), 0u, &res) == 0 &&
              res.verdict == Q4_QURAN_VERIFY_MISMATCH_WITH_DIFF &&
              res.surah == 22u && res.ayah_start == 77u &&
              res.diff_count == 1u && res.diffs[0].kind == Q4_QURAN_DIFF_WAQF,
              "Stripping ۩ (U+06E9) from 22:77 caught as Q4_QURAN_DIFF_WAQF (NEVER EXACT_MATCH!)");

        /* 9c. Farsi Yeh (U+06CC) inside 1:1 -> caught as Q4_QURAN_DIFF_LETTER (NEVER silent EXACT_MATCH!) */
        const char *farsi_yeh_1_1 =
            "\xD8\xA8\xD9\x90\xD8\xB3\xD9\x92\xD9\x85\xD9\x90 "
            "\xD9\xB1\xD9\x84\xD9\x84\xD9\x91\xD9\x8E\xD9\x87\xD9\x90 "
            "\xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x92\xD9\x85\xD9\x8E\xD9\xB0\xD9\x86\xD9\x90 "
            "\xD9\xB1\xD9\x84\xD8\xB1\xD9\x91\xD9\x8E\xD8\xAD\xD9\x90\xDB\x8C\xD9\x85\xD9\x90";
        CHECK(q4_quran_verify_text(db, farsi_yeh_1_1, strlen(farsi_yeh_1_1), 0u, &res) == 0 &&
              res.verdict == Q4_QURAN_VERIFY_MISMATCH_WITH_DIFF &&
              res.surah == 1u && res.ayah_start == 1u &&
              res.diff_count == 1u && res.diffs[0].kind == Q4_QURAN_DIFF_LETTER,
              "Farsi Yeh U+06CC in 1:1 caught as Q4_QURAN_DIFF_LETTER (never silent EXACT_MATCH)");

        /* 9d. Round-2 [P0-1]: >512 words with fabricated tail MUST fail closed (rc=-2, NEVER EXACT_MATCH!) */
        {
            const char *w1 = "ٱللَّهُ ";
            size_t w1l = strlen(w1);
            const char *fab = "ذهب محمد إلى المدرسة صباحا مع أصدقائه وكتب رسالة طويلة";
            size_t fl = strlen(fab);
            char *over512 = (char *)malloc(520u * w1l + fl + 1u);
            CHECK(over512 != NULL, "alloc >512 word fail-closed input");
            if (over512) {
                for (size_t i = 0u; i < 520u; i++) memcpy(over512 + i * w1l, w1, w1l);
                memcpy(over512 + 520u * w1l, fab, fl + 1u);
                CHECK(q4_quran_verify_text(db, over512, 520u * w1l + fl, 0u, &res) == -2 &&
                      res.verdict == Q4_QURAN_VERIFY_NOT_QURAN && !res.verified,
                      "Round-2 [P0-1]: >512 words fails closed (rc=-2, NOT_QURAN, verified=false)");
                free(over512);
            }
        }

        /* 9e. Round-2 [P0-2]: Partial sub-ayah 2:255 prefix ending with Waqf `نَوْمٌ ۚ` preserves Waqf & roundtrips EXACT_MATCH */
        {
            const char *pfx12 =
                "ٱللَّهُ لَآ إِلَٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
                "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ";
            CHECK(q4_quran_verify_text(db, pfx12, strlen(pfx12), 0u, &res) == 0 &&
                  res.verdict == Q4_QURAN_VERIFY_EXACT_MATCH &&
                  res.canonical_text != NULL &&
                  strstr(res.canonical_text, "نَوْمٌ ۚ") != NULL,
                  "Round-2 [P0-2]: Partial 12-word 2:255 preserves trailing Waqf ۚ");
            if (res.canonical_text) {
                char *rt_copy = strdup(res.canonical_text);
                CHECK(rt_copy != NULL &&
                      q4_quran_verify_text(db, rt_copy, strlen(rt_copy), 0u, &res) == 0 &&
                      res.verdict == Q4_QURAN_VERIFY_EXACT_MATCH && res.diff_count == 0u,
                      "Round-2 [P0-2]: Partial 12-word canonical_text roundtrips as EXACT_MATCH (0 diffs)");
                free(rt_copy);
            }
        }

        /* 9f. Round-2 [P1-5]: Canonical Unicode CCC Tatweel `يَـُٔودُهُۥ` (U+0640+U+064F+U+0654) in 2:255 -> EXACT_MATCH */
        {
            const char *kursi_ccc =
                "ٱللَّهُ لَآ إِلَٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
                "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ "
                "لَّهُۥ مَا فِى ٱلسَّمَٰوَٰتِ وَمَا فِى ٱلْأَرْضِ ۗ "
                "مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦ ۚ "
                "يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ ۖ "
                "وَلَا يُحِيطُونَ بِشَىْءٍ مِّنْ عِلْمِهِۦٓ إِلَّا بِمَا شَآءَ ۚ "
                "وَسِعَ كُرْسِيُّهُ ٱلسَّمَٰوَٰتِ وَٱلْأَرْضَ ۖ "
                "وَلَا \xD9\x8A\xD9\x8E\xD9\x80\xD9\x8F\xD9\x94\xD9\x88\xD8\xAF\xD9\x8F\xD9\x87\xD9\x8F\xDB\xA5 حِفْظُهُمَا ۚ "
                "وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ";
            CHECK(q4_quran_verify_text(db, kursi_ccc, strlen(kursi_ccc), 0u, &res) == 0 &&
                  res.verdict == Q4_QURAN_VERIFY_EXACT_MATCH && res.diff_count == 0u,
                  "Round-2 [P1-5]: Canonical CCC Tatweel يَـُٔودُهُۥ in 2:255 -> EXACT_MATCH (0 diffs)");
        }
    }

    q4_quran_verify_result_free(&res);
}

int main(void) {
    printf("=== Harmony V8 Pure-C11 Offline Canonical Quran Verifier Suite ===\n");

    /* Part A: Self-contained raw & zlib-framed HQUR v1 fixture tests */
    for (int mode = 0; mode < 2; mode++) {
        size_t plen = 0u;
        uint8_t *pack = build_fixture_hqur(mode == 1, &plen);
        CHECK(pack != NULL && plen > Q4_HQUR_HEADER_BYTES, "Build in-memory HQUR v1 fixture");
        if (!pack) continue;

        q4_quran_db_t *db = q4_quran_db_open_memory(pack, plen);
        CHECK(db != NULL, mode == 0 ? "Open raw HQUR v1 fixture" : "Open zlib HQUR v1 fixture");
        if (db) {
            CHECK(strstr(q4_quran_db_attribution(db), "tanzil.net") != NULL,
                  "Attribution preserves tanzil.net CC BY 3.0 notice");
            run_core_verification_checks(db, mode == 0 ? "Raw fixture exact 2:255" : "Zlib fixture exact 2:255");

            /* Multi-threaded 8-thread concurrent verification (TSan race check) */
            if (mode == 1) {
                pthread_t th[8];
                tsan_verify_arg_t args[8];
                int terrs = 0;
                for (int t = 0; t < 8; t++) {
                    args[t].db = db;
                    args[t].iters = 40;
                    args[t].errors = 0;
                    CHECK(pthread_create(&th[t], NULL, tsan_verify_worker, &args[t]) == 0, "spawn TSan worker");
                }
                for (int t = 0; t < 8; t++) {
                    pthread_join(th[t], NULL);
                    terrs += args[t].errors;
                }
                CHECK(terrs == 0, "8-thread concurrent q4_quran_verify_text 0 errors / 0 races");
            }
            q4_quran_db_close(db);
        }

        /* Tamper fail-closed test: flip 1 bit in payload -> MUST fail closed (NULL)! */
        pack[plen - 1u] ^= 0x01u;
        CHECK(q4_quran_db_open_memory(pack, plen) == NULL,
              "Tampered HQUR v1 pack (1-bit flip) rejected fail-closed");
        /* Truncation fail-closed test */
        CHECK(q4_quran_db_open_memory(pack, 32u) == NULL,
              "Truncated HQUR v1 header rejected fail-closed");
        free(pack);
    }

    /* Part B: Live full 6,236-ayah HQUR v1 pack verification if HARMONY_QURAN_DB is set! */
    const char *live_db = getenv("HARMONY_QURAN_DB");
    if (live_db && live_db[0]) {
        printf("[live 6,236-ayah pack] Loading %s ...\n", live_db);
        q4_quran_db_t *db = q4_quran_db_open(live_db);
        CHECK(db != NULL, "Open full 6,236-ayah zlib-9 HQUR v1 pack");
        if (db) {
            q4_quran_db_stats_t st;
            q4_quran_db_get_stats(db, &st);
            printf("[live 6,236-ayah pack] surahs=%u ayahs=%u words=%u pages=%u sajdahs=%u juz=%u\n",
                   st.surah_count, st.ayah_count, st.word_count, st.page_count, st.sajdah_count, st.juz_count);
            CHECK(st.surah_count == 114u && st.ayah_count == 6236u &&
                  st.page_count == 604u && st.sajdah_count == 15u && st.juz_count == 30u,
                  "Live HQUR v1 pack has exact 114 surahs / 6236 ayahs / 604 pages / 15 sajdahs / 30 juz");

            q4_quran_surah_meta_t s9;
            CHECK(q4_quran_db_get_surah(db, 9u, &s9) == 0 && s9.bismillah_pre == 0u && s9.ayah_count == 129u,
                  "Surah 9 At-Tawbah has bismillah_pre=0 & 129 ayahs");

            run_core_verification_checks(db, "LIVE 6,236-ayah pack exact 2:255");

            /* Verify unique 1-word ayah (19:1 كٓهيعٓصٓ) vs repeated 1-word ayah (الٓمٓ -> AMBIGUOUS!) */
            q4_quran_verify_result_t r;
            q4_quran_verify_result_init(&r);
            CHECK(q4_quran_verify_text(db, "كٓهيعٓصٓ", strlen("كٓهيعٓصٓ"), 0u, &r) == 0 &&
                  r.verdict == Q4_QURAN_VERIFY_EXACT_MATCH && r.surah == 19u && r.ayah_start == 1u,
                  "Unique 1-word ayah 19:1 كٓهيعٓصٓ -> EXACT_MATCH");
            CHECK(q4_quran_verify_text(db, "الٓمٓ", strlen("الٓمٓ"), 0u, &r) == 0 &&
                  r.verdict == Q4_QURAN_VERIFY_AMBIGUOUS && r.candidate_count == 6u,
                  "Repeated 1-word ayah الٓمٓ (6 surahs) -> AMBIGUOUS(6)");

            /* Cross-surah span 113:5 + 114:1 -> reports exact surah=113, surah_end=114, ayah_start=5, ayah_end=1 */
            {
                q4_quran_ayah_view_t v113, v114;
                if (q4_quran_db_lookup_ayah(db, 113u, 5u, &v113) == 0 &&
                    q4_quran_db_lookup_ayah(db, 114u, 1u, &v114) == 0) {
                    char xbuf[512];
                    int xn = snprintf(xbuf, sizeof(xbuf), "%.*s %.*s",
                                      (int)v113.text_len, v113.text,
                                      (int)v114.text_len, v114.text);
                    CHECK(xn > 0 && q4_quran_verify_text(db, xbuf, (size_t)xn, 0u, &r) == 0 &&
                          r.verdict == Q4_QURAN_VERIFY_EXACT_MATCH &&
                          r.surah == 113u && r.surah_end == 114u &&
                          r.ayah_start == 5u && r.ayah_end == 1u,
                          "Cross-surah 113:5 + 114:1 returns exact surah=113, surah_end=114, ayah_start=5, ayah_end=1");
                }
            }

            /* Round-2 [P0-2]: Cross-ayah partial 2:255 tail + 2:256 head preserves ALL 4 Waqfs & roundtrips EXACT_MATCH */
            {
                const char *cross_part =
                    "وَسِعَ كُرْسِيُّهُ ٱلسَّمَٰوَٰتِ وَٱلْأَرْضَ ۖ "
                    "وَلَا يَـُٔودُهُۥ حِفْظُهُمَا ۚ وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ "
                    "لَآ إِكْرَاهَ فِى ٱلدِّينِ ۖ قَد تَّبَيَّنَ ٱلرُّشْدُ مِنَ ٱلْغَىِّ ۚ";
                CHECK(q4_quran_verify_text(db, cross_part, strlen(cross_part), 0u, &r) == 0 &&
                      r.verdict == Q4_QURAN_VERIFY_EXACT_MATCH &&
                      r.surah == 2u && r.ayah_start == 255u && r.ayah_end == 256u &&
                      r.canonical_text != NULL,
                      "Round-2 [P0-2]: Cross-ayah partial 2:255+2:256 matches EXACT_MATCH");
                if (r.canonical_text) {
                    char *rt2 = strdup(r.canonical_text);
                    CHECK(rt2 != NULL &&
                          q4_quran_verify_text(db, rt2, strlen(rt2), 0u, &r) == 0 &&
                          r.verdict == Q4_QURAN_VERIFY_EXACT_MATCH && r.diff_count == 0u,
                          "Round-2 [P0-2]: Cross-ayah partial canonical_text preserves all 4 Waqfs & roundtrips 0 diffs");
                    free(rt2);
                }
            }

            /* Round-2 [P1-3]: Disjoint 2:255 + 112:1 MUST NOT bleed into 2:256! */
            {
                q4_quran_ayah_view_t v255, v112;
                if (q4_quran_db_lookup_ayah(db, 2u, 255u, &v255) == 0 &&
                    q4_quran_db_lookup_ayah(db, 112u, 1u, &v112) == 0) {
                    char dbuf[1024];
                    int dn = snprintf(dbuf, sizeof(dbuf), "%.*s %.*s",
                                      (int)v255.text_len, v255.text,
                                      (int)v112.text_len, v112.text);
                    CHECK(dn > 0 && q4_quran_verify_text(db, dbuf, (size_t)dn, 0u, &r) == 0 &&
                          r.verdict == Q4_QURAN_VERIFY_MISMATCH_WITH_DIFF &&
                          r.surah == 2u && r.ayah_start == 255u && r.ayah_end == 255u &&
                          r.diff_count == 4u && r.diffs[0].kind == Q4_QURAN_DIFF_EXTRA_WORD,
                          "Round-2 [P1-3]: Disjoint 2:255 + 112:1 stays strictly 2:255 (ZERO bleed into 2:256!)");
                }
            }

            /* Round-2 [P1-4]: All 16 previously-conflated unique ayahs (incl. 23:9 vs 70:34) resolve EXACT_MATCH! */
            {
                static const struct { uint16_t s, a; } k_uniq16[] = {
                    {2u, 162u}, {3u, 88u}, {3u, 182u}, {8u, 51u},
                    {11u, 110u}, {41u, 45u}, {15u, 5u}, {23u, 43u},
                    {16u, 55u}, {30u, 34u}, {17u, 48u}, {25u, 9u},
                    {23u, 9u}, {70u, 34u}, {79u, 33u}, {80u, 32u}
                };
                bool all16_ok = true;
                for (size_t k = 0u; k < sizeof(k_uniq16) / sizeof(k_uniq16[0]); k++) {
                    q4_quran_ayah_view_t av;
                    if (q4_quran_db_lookup_ayah(db, k_uniq16[k].s, k_uniq16[k].a, &av) != 0 ||
                        q4_quran_verify_text(db, av.text, av.text_len, 0u, &r) != 0 ||
                        r.verdict != Q4_QURAN_VERIFY_EXACT_MATCH ||
                        r.surah != k_uniq16[k].s || r.ayah_start != k_uniq16[k].a) {
                        fprintf(stderr, "  uniq16 fail %u:%u -> verdict=%d %u:%u\n",
                                k_uniq16[k].s, k_uniq16[k].a, (int)r.verdict, r.surah, r.ayah_start);
                        all16_ok = false;
                    }
                }
                CHECK(all16_ok, "Round-2 [P1-4]: All 16 unique canonical ayahs (incl. 23:9 vs 70:34) resolve EXACT_MATCH");
            }
            q4_quran_verify_result_free(&r);

            q4_quran_db_close(db);
        }
    }

    printf("[test_quran_verify] SUMMARY: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
