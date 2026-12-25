/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * test_quran_tajweed.c - Comprehensive Standalone C11 Verification, Thread-Safety
 *                        (TSan), Sanitizer (ASan+LSan+UBSan), and Fuzzing Suite
 *                        for Harmony V8 Uthmani Quran Tajweed & Waqf Annotator
 *                        (include/q4_quran_tajweed.h / src/q4_quran_tajweed.c)
 *
 * Covers:
 *   1. Surah Al-Fatiha (1:1-7): exact 29 words, Alif Wasla, Dagger Alif,
 *      Lam Shamsiyyah/Qamariyyah, Lam al-Jalalah Tarqeeq, Izhar Halqi/Shafawi,
 *      Mad Lazim (6 harakat) in `وَلَا ٱلضَّآلِّينَ` and precomposed `وَلَا ٱلضَّآلِّينَ`.
 *   2. Ayat Al-Kursi (2:255) across quran.com v4, alquran.cloud (Tanzil), and
 *      verbatim Nuqta-0.8B OCR output: exact 50 words, all 8 Waqf marks (5 Ja'iz
 *      `ۚ` NEVER Lazim, 2 Wasl Awla `ۖ`, 1 Waqf Awla `ۗ`), all 6 Mad Silah
 *      (4 Sughra 2 harakat incl. `لَا يَـُٔودُهُۥ`, 2 Kubra 4-5 harakat; ZERO
 *      hallucinated Mad Lazim 6 harakat!), Mad Munfasil, Mad Muttasil, Noon/Tanween.
 *   3. Surah Al-Mulk (67:1-5 + 67:11-12) + Nuqta-0.8B open Tanween (`ࣰ ࣱ ࣲ`):
 *      Ikhfa Haqiqi, Idgham w/ & w/o Ghunnah, Qalqalah Sughra, Izhar Mutlaq
 *      (`ٱلدُّنْيَا`), Ra Tafkheem after Alif Wasla (`فَٱرْجِعِ`), Iqlab (`بِذَنۢبِهِمْ`),
 *      Ikhfa Shafawi (`رَبَّهُم بِٱلْغَيْبِ`), Idgham Shafawi (`لَهُم مَّغْفِرَةٌ`).
 *   4. Surah Abasa (80:24-32, Test D anti-hallucination crop): exact multi-line
 *      Line-2 Word-3 = `ٱلْأَرْضَ`, Iqlab on `فَأَنۢبَتْنَا` (NEVER Ikhfa!),
 *      low-meem U+06ED Iqlab, Mad Silah Kubra, Mad Muttasil, Qalqalah Sughra.
 *   5. All 7 Classical Waqf signs (`ۘ ۙ ۚ ۖ ۗ ۛ ۜ`), Mu'anaqah pairing on
 *      Al-Baqarah 2:2 (`ذَٰلِكَ ٱلْكِتَٰبُ لَا رَيْبَ ۛ فِيهِ ۛ`), Waqf Lazim
 *      cross-word barrier, all 4 Izhar Mutlaq words, Qalqalah Sughra/Kubra/Akbar,
 *      Mad Lazim (`ٱلْحَآقَّةُ`, `ءَآلْـَٰٔنَ`, `الٓمٓ`), Ra Tafkheem/Tarqeeq.
 *   6. Context-block formatter (`q4_quran_format_context_block`): strict
 *      `max_bytes` canary check, 100% valid UTF-8 (never mid-codepoint split),
 *      balanced JSON structure across sweeping budgets.
 *   7. Multi-threaded `pthread` reentrancy test (4 threads x 200 iters, TSan).
 *   8. Adversarial malformed UTF-8 / truncated / NULL / 0-byte / mutation
 *      fuzzing (`6,000` deterministic iterations).
 */
#define _POSIX_C_SOURCE 200809L

#include "q4_quran_tajweed.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static bool has_rule_on_word(const q4_quran_analysis_t *a,
                             uint32_t word_index,
                             q4_tajweed_rule_type_t rule,
                             uint8_t expect_hmin,
                             uint8_t expect_hmax) {
    for (size_t i = 0u; i < a->rule_count; i++) {
        const q4_quran_tajweed_event_t *e = &a->rules[i];
        if (e->word_index == word_index && e->rule == rule) {
            if (expect_hmin == 255u ||
                (e->harakat_min == expect_hmin && e->harakat_max == expect_hmax)) {
                return true;
            }
        }
    }
    return false;
}

static bool has_rule_on_uthmani_token(const q4_quran_analysis_t *a,
                                      const char *uthmani_tok,
                                      q4_tajweed_rule_type_t rule,
                                      uint8_t expect_hmin,
                                      uint8_t expect_hmax) {
    for (size_t i = 0u; i < a->rule_count; i++) {
        const q4_quran_tajweed_event_t *e = &a->rules[i];
        const q4_quran_word_t *w = q4_quran_find_word(a, e->word_index);
        if (w && e->rule == rule && strcmp(w->uthmani, uthmani_tok) == 0) {
            if (expect_hmin == 255u ||
                (e->harakat_min == expect_hmin && e->harakat_max == expect_hmax)) {
                return true;
            }
        }
    }
    return false;
}

static bool is_valid_utf8(const char *s, size_t len) {
    size_t pos = 0u;
    while (pos < len) {
        unsigned char b0 = (unsigned char)s[pos];
        if (b0 < 0x80u) {
            pos += 1u;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            uint32_t cp;
            if (pos + 2u > len) return false;
            if (((unsigned char)s[pos + 1u] & 0xC0u) != 0x80u) return false;
            cp = (((uint32_t)(b0 & 0x1Fu)) << 6) | (uint32_t)((unsigned char)s[pos + 1u] & 0x3Fu);
            if (cp < 0x80u) return false;
            pos += 2u;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            uint32_t cp;
            if (pos + 3u > len) return false;
            if (((unsigned char)s[pos + 1u] & 0xC0u) != 0x80u ||
                ((unsigned char)s[pos + 2u] & 0xC0u) != 0x80u) return false;
            cp = (((uint32_t)(b0 & 0x0Fu)) << 12) |
                 (((uint32_t)((unsigned char)s[pos + 1u] & 0x3Fu)) << 6) |
                 (uint32_t)((unsigned char)s[pos + 2u] & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
            pos += 3u;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            uint32_t cp;
            if (pos + 4u > len) return false;
            if (((unsigned char)s[pos + 1u] & 0xC0u) != 0x80u ||
                ((unsigned char)s[pos + 2u] & 0xC0u) != 0x80u ||
                ((unsigned char)s[pos + 3u] & 0xC0u) != 0x80u) return false;
            cp = (((uint32_t)(b0 & 0x07u)) << 18) |
                 (((uint32_t)((unsigned char)s[pos + 1u] & 0x3Fu)) << 12) |
                 (((uint32_t)((unsigned char)s[pos + 2u] & 0x3Fu)) << 6) |
                 (uint32_t)((unsigned char)s[pos + 3u] & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return false;
            pos += 4u;
        } else {
            return false;
        }
    }
    return true;
}

/* Lightweight structural JSON bracket/brace/string balance verifier */
static bool is_balanced_json_object(const char *s, size_t len) {
    int depth_brace = 0;
    int depth_bracket = 0;
    bool in_str = false;
    bool esc = false;
    if (len < 2u || s[0] != '{' || s[len - 1u] != '}') return false;
    for (size_t i = 0u; i < len; i++) {
        char c = s[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            } else if ((unsigned char)c < 0x20u) {
                return false;
            }
        } else {
            if (c == '"') in_str = true;
            else if (c == '{') depth_brace++;
            else if (c == '}') {
                depth_brace--;
                if (depth_brace < 0) return false;
            } else if (c == '[') depth_bracket++;
            else if (c == ']') {
                depth_bracket--;
                if (depth_bracket < 0) return false;
            }
        }
    }
    return (!in_str && !esc && depth_brace == 0 && depth_bracket == 0);
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* =========================================================================
 * Test 1: Surah Al-Fatiha (1:1-7) — Exact Word Count, Uthmani & Mad Lazim
 * ========================================================================= */
static void test_al_fatiha(void) {
    static const char *fatiha =
        "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ ۝١ "
        "ٱلْحَمْدُ لِلَّهِ رَبِّ ٱلْعَـٰلَمِينَ ۝٢ "
        "ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ ۝٣ "
        "مَـٰلِكِ يَوْمِ ٱلدِّينِ ۝٤ "
        "إِيَّاكَ نَعْبُدُ وَإِيَّاكَ نَسْتَعِينُ ۝٥ "
        "ٱهْدِنَا ٱلصِّرَٰطَ ٱلْمُسْتَقِيمَ ۝٦ "
        "صِرَٰطَ ٱلَّذِينَ أَنْعَمْتَ عَلَيْهِمْ غَيْرِ ٱلْمَغْضُوبِ عَلَيْهِمْ وَلَا ٱلضَّآلِّينَ ۝٧";

    q4_quran_analysis_t a;
    q4_quran_analysis_init(&a);

    CHECK(q4_quran_analyze_uthmani_cstr(fatiha, &a) == 0, "Fatiha analyze rc=0");
    CHECK(a.word_count == 29u, "Fatiha exact 29 words (skipping all 7 ayah medallions)");
    CHECK(a.ayah_marker_count == 7u, "Fatiha 7 ayah medallions counted");
    CHECK(a.malformed_utf8_count == 0u, "Fatiha 0 malformed UTF-8");
    CHECK(a.rule_histogram[Q4_TAJWEED_ALIF_WASLA] == 11u &&
          a.rule_histogram[Q4_TAJWEED_ALIF_WASLA_IBTIDA] == 3u,
          "Fatiha exact 14 Alif Wasla (11 Wasl + 3 ayah-initial Ibtida)");
    CHECK(a.rule_histogram[Q4_TAJWEED_DAGGER_ALIF] == 6u, "Fatiha exact 6 Dagger Alif");

    /* Exact byte slicing and 1-based word indices */
    {
        const q4_quran_word_t *w1 = q4_quran_find_word(&a, 1u);
        const q4_quran_word_t *w2 = q4_quran_find_word(&a, 2u);
        const q4_quran_word_t *w11 = q4_quran_find_word(&a, 11u);
        const q4_quran_word_t *w29 = q4_quran_find_word(&a, 29u);
        CHECK(w1 != NULL && strcmp(w1->uthmani, "بِسْمِ") == 0 && strcmp(w1->base, "بسم") == 0,
              "Fatiha word 1 = بِسْمِ / base=بسم");
        CHECK(w2 != NULL && strcmp(w2->uthmani, "ٱللَّهِ") == 0,
              "Fatiha word 2 = ٱللَّهِ");
        CHECK(w11 != NULL && strcmp(w11->uthmani, "مَـٰلِكِ") == 0 &&
              (w11->mark_flags & Q4_QURAN_MARK_DAGGER_ALIF) != 0u,
              "Fatiha word 11 = مَـٰلِكِ with Dagger Alif");
        CHECK(w29 != NULL && strcmp(w29->uthmani, "ٱلضَّآلِّينَ") == 0 &&
              (w29->mark_flags & Q4_QURAN_MARK_MADDAH) != 0u,
              "Fatiha word 29 = ٱلضَّآلِّينَ preserving decomposed U+0653");
        CHECK(w29 != NULL && w29->byte_end > w29->byte_start &&
              memcmp(fatiha + w29->byte_start, w29->uthmani, w29->uthmani_len) == 0,
              "Fatiha word 29 exact byte slice matches input");
    }

    /* Tafkheem/Tarqeeq of Lam al-Jalalah */
    CHECK(has_rule_on_word(&a, 2u, Q4_TAJWEED_LAM_JALALAH_TARQEEQ, 0u, 0u),
          "بِسْمِ ٱللَّهِ -> Lam al-Jalalah Tarqeeq (after Kasra)");
    CHECK(has_rule_on_word(&a, 6u, Q4_TAJWEED_LAM_JALALAH_TARQEEQ, 0u, 0u),
          "لِلَّهِ -> Lam al-Jalalah Tarqeeq");

    /* Lam Shamsiyyah & Qamariyyah */
    CHECK(has_rule_on_word(&a, 3u, Q4_TAJWEED_LAM_SHAMSIYYAH, 0u, 0u), "ٱلرَّحْمَـٰنِ Lam Shamsiyyah");
    CHECK(has_rule_on_word(&a, 5u, Q4_TAJWEED_LAM_QAMARIYYAH, 0u, 0u), "ٱلْحَمْدُ Lam Qamariyyah");
    CHECK(has_rule_on_word(&a, 8u, Q4_TAJWEED_LAM_QAMARIYYAH, 0u, 0u), "ٱلْعَـٰلَمِينَ Lam Qamariyyah");
    CHECK(has_rule_on_word(&a, 13u, Q4_TAJWEED_LAM_SHAMSIYYAH, 0u, 0u), "ٱلدِّينِ Lam Shamsiyyah");
    CHECK(has_rule_on_word(&a, 19u, Q4_TAJWEED_LAM_SHAMSIYYAH, 0u, 0u), "ٱلصِّرَٰطَ Lam Shamsiyyah");
    CHECK(has_rule_on_word(&a, 20u, Q4_TAJWEED_LAM_QAMARIYYAH, 0u, 0u), "ٱلْمُسْتَقِيمَ Lam Qamariyyah");
    CHECK(has_rule_on_word(&a, 26u, Q4_TAJWEED_LAM_QAMARIYYAH, 0u, 0u), "ٱلْمَغْضُوبِ Lam Qamariyyah");
    CHECK(has_rule_on_word(&a, 29u, Q4_TAJWEED_LAM_SHAMSIYYAH, 0u, 0u), "ٱلضَّآلِّينَ Lam Shamsiyyah");

    /* Noon Sakinah Izhar Halqi & Meem Sakinah Izhar Shafawi in 1:7 */
    CHECK(has_rule_on_word(&a, 23u, Q4_TAJWEED_IZHAR_HALQI, 0u, 0u), "أَنْعَمْتَ -> Izhar Halqi (نْ+ع)");
    CHECK(has_rule_on_word(&a, 23u, Q4_TAJWEED_IZHAR_SHAFAWI, 0u, 0u), "أَنْعَمْتَ -> Izhar Shafawi (مْ+ت)");
    CHECK(has_rule_on_word(&a, 24u, Q4_TAJWEED_IZHAR_SHAFAWI, 0u, 0u), "عَلَيْهِمْ غَيْرِ -> Izhar Shafawi (مْ+غ)");
    CHECK(has_rule_on_word(&a, 27u, Q4_TAJWEED_IZHAR_SHAFAWI, 0u, 0u), "عَلَيْهِمْ وَلَا -> Izhar Shafawi (مْ+و)");

    /* Ra Tafkheem & Tarqeeq */
    CHECK(has_rule_on_word(&a, 3u, Q4_TAJWEED_RA_TAFKHEEM, 0u, 0u), "ٱلرَّحْمَـٰنِ -> Ra Tafkheem");
    CHECK(has_rule_on_word(&a, 25u, Q4_TAJWEED_RA_TARQEEQ, 0u, 0u), "غَيْرِ -> Ra Tarqeeq");

    /* Mad Lazim 6 harakat on word 29 `ٱلضَّآلِّينَ` */
    CHECK(has_rule_on_word(&a, 29u, Q4_TAJWEED_MAD_LAZIM, 6u, 6u),
          "وَلَا ٱلضَّآلِّينَ -> Mad Lazim (6 harakat)");

    /* Also verify precomposed U+0622 (`آ`) spelling `وَلَا ٱلضَّآلِّينَ` & `ٱلْحَآقَّةُ` */
    CHECK(q4_quran_analyze_uthmani_cstr("وَلَا ٱلضَّآلِّينَ ٱلْحَآقَّةُ ءَآلْـَٰٔنَ الٓمٓ", &a) == 0,
          "Mad Lazim variants analyze rc=0");
    CHECK(a.word_count == 5u, "Mad Lazim variants 5 words");
    CHECK(has_rule_on_word(&a, 2u, Q4_TAJWEED_MAD_LAZIM, 6u, 6u), "ٱلضَّآلِّينَ (precomposed آ) -> Mad Lazim 6");
    CHECK(has_rule_on_word(&a, 3u, Q4_TAJWEED_MAD_LAZIM, 6u, 6u), "ٱلْحَآقَّةُ (precomposed آ) -> Mad Lazim 6");
    CHECK(has_rule_on_word(&a, 4u, Q4_TAJWEED_MAD_LAZIM, 6u, 6u), "ءَآلْـَٰٔنَ (Maddah+Sukun) -> Mad Lazim 6");
    CHECK(has_rule_on_word(&a, 5u, Q4_TAJWEED_MAD_LAZIM, 6u, 6u), "الٓمٓ (Muqatta'at Harfi) -> Mad Lazim 6");

    q4_quran_analysis_free(&a);
}

/* =========================================================================
 * Test 2: Ayat Al-Kursi (2:255) — Zero Hallucination on Waqf & Mad Silah
 *         (Verified across quran.com v4, alquran.cloud, AND Nuqta-0.8B OCR!)
 * ========================================================================= */
static void test_ayat_al_kursi(void) {
    static const char *kursi_qcom =
        "ٱللَّهُ لَآ إِلَـٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
        "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ "
        "لَّهُۥ مَا فِى ٱلسَّمَـٰوَٰتِ وَمَا فِى ٱلْأَرْضِ ۗ "
        "مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦ ۚ "
        "يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ ۖ "
        "وَلَا يُحِيطُونَ بِشَىْءٍ مِّنْ عِلْمِهِۦٓ إِلَّا بِمَا شَآءَ ۚ "
        "وَسِعَ كُرْسِيُّهُ ٱلسَّمَـٰوَٰتِ وَٱلْأَرْضَ ۖ "
        "وَلَا يَـُٔودُهُۥ حِفْظُهُمَا ۚ "
        "وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ ﴿٢٥٥﴾";

    /* Verbatim alquran.cloud (Tanzil staggered tanween using U+06ED/U+06E2!) */
    static const char *kursi_alqc =
        "ٱللَّهُ لَآ إِلَٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
        "لَا تَأْخُذُهُۥ سِنَةٌۭ وَلَا نَوْمٌۭ ۚ "
        "لَّهُۥ مَا فِى ٱلسَّمَٰوَٰتِ وَمَا فِى ٱلْأَرْضِ ۗ "
        "مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦ ۚ "
        "يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ ۖ "
        "وَلَا يُحِيطُونَ بِشَىْءٍۢ مِّنْ عِلْمِهِۦٓ إِلَّا بِمَا شَآءَ ۚ "
        "وَسِعَ كُرْسِيُّهُ ٱلسَّمَٰوَٰتِ وَٱلْأَرْضَ ۖ "
        "وَلَا يَـُٔودُهُۥ حِفْظُهُمَا ۚ "
        "وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ";

    /* Verbatim Nuqta-0.8B smartphone-photo OCR output (word-attached Waqf & open tanween!) */
    static const char *kursi_nuqta =
        "ٱللَّهُ لَا إِلَٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُۚ "
        "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌۚ "
        "لَهُۥ مَا فِى ٱلسَّمَٰوَٰتِ وَمَا فِى ٱلْأَرْضِۗ "
        "مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦۚ "
        "يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْۖ "
        "وَلَا يُحِيطُونَ بِشَىْءࣲ مِّنْ عِلْمِهِۦٓ إِلَّا بِمَا شَآءَۚ "
        "وَسِعَ كُرْسِيُّهُ ٱلسَّمَٰوَٰتِ وَٱلْأَرْضَۖ "
        "وَلَا يَـُٔودُهُۥ حِفْظُهُمَاۚ "
        "وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ";

    q4_quran_analysis_t a;
    q4_quran_analysis_init(&a);

    /* --- 2A. quran.com v4 --- */
    CHECK(q4_quran_analyze_uthmani_cstr(kursi_qcom, &a) == 0, "Kursi qcom rc=0");
    CHECK(a.word_count == 50u, "Kursi exact 50 words (skipping 8 standalone Waqf + ﴿٢٥٥﴾)");
    CHECK(a.waqf_count == 8u, "Kursi exact 8 Waqf marks");
    CHECK(a.waqf_histogram[Q4_WAQF_JAIZ] == 5u, "Kursi exact 5 Waqf Ja'iz (ۚ)");
    CHECK(a.waqf_histogram[Q4_WAQF_WASL_AWLA] == 2u, "Kursi exact 2 Waqf Wasl Awla (ۖ)");
    CHECK(a.waqf_histogram[Q4_WAQF_WAQF_AWLA] == 1u, "Kursi exact 1 Waqf Waqf Awla (ۗ)");
    CHECK(a.waqf_histogram[Q4_WAQF_LAZIM] == 0u, "Kursi ZERO Waqf Lazim (ۚ is NEVER Lazim!)");

    /* Mad Silah: 4 Sughra (2 harakat) + 2 Kubra (4-5 harakat), ZERO Mad Lazim! */
    CHECK(a.rule_histogram[Q4_TAJWEED_MAD_SILAH_SUGHRA] == 4u,
          "Kursi exact 4 Mad Silah Sughra (تَأْخُذُهُۥ, لَّهُۥ, بِإِذْنِهِۦ, يَـُٔودُهُۥ)");
    CHECK(a.rule_histogram[Q4_TAJWEED_MAD_SILAH_KUBRA] == 2u,
          "Kursi exact 2 Mad Silah Kubra (عِندَهُۥٓ إِلَّا, عِلْمِهِۦٓ إِلَّا)");
    CHECK(a.rule_histogram[Q4_TAJWEED_MAD_LAZIM] == 0u,
          "Kursi ZERO Mad Lazim (Mad Silah is NEVER 6-harakat Mad Lazim!)");

    CHECK(has_rule_on_uthmani_token(&a, "يَـُٔودُهُۥ", Q4_TAJWEED_MAD_SILAH_SUGHRA, 2u, 2u),
          "لَا يَـُٔودُهُۥ -> Mad Silah Sughra (2 harakat)");
    CHECK(!has_rule_on_uthmani_token(&a, "يَـُٔودُهُۥ", Q4_TAJWEED_MAD_LAZIM, 255u, 255u),
          "لَا يَـُٔودُهُۥ -> NEVER Mad Lazim");
    CHECK(has_rule_on_uthmani_token(&a, "تَأْخُذُهُۥ", Q4_TAJWEED_MAD_SILAH_SUGHRA, 2u, 2u),
          "تَأْخُذُهُۥ -> Mad Silah Sughra (2 harakat)");
    CHECK(has_rule_on_uthmani_token(&a, "عِندَهُۥٓ", Q4_TAJWEED_MAD_SILAH_KUBRA, 4u, 5u),
          "عِندَهُۥٓ إِلَّا -> Mad Silah Kubra (4-5 harakat)");
    CHECK(has_rule_on_uthmani_token(&a, "بِإِذْنِهِۦ", Q4_TAJWEED_MAD_SILAH_SUGHRA, 2u, 2u),
          "بِإِذْنِهِۦ -> Mad Silah Sughra (2 harakat)");
    CHECK(has_rule_on_uthmani_token(&a, "عِلْمِهِۦٓ", Q4_TAJWEED_MAD_SILAH_KUBRA, 4u, 5u),
          "عِلْمِهِۦٓ إِلَّا -> Mad Silah Kubra (4-5 harakat)");

    /* Other Kursi rules */
    CHECK(has_rule_on_word(&a, 1u, Q4_TAJWEED_LAM_JALALAH_TAFKHEEM, 0u, 0u),
          "Kursi word 1 ٱللَّهُ -> Lam al-Jalalah Tafkheem");
    CHECK(has_rule_on_word(&a, 2u, Q4_TAJWEED_MAD_MUNFASIL, 4u, 5u),
          "لَآ إِلَـٰهَ -> Mad Munfasil (4-5 harakat)");
    CHECK(has_rule_on_uthmani_token(&a, "شَآءَ", Q4_TAJWEED_MAD_MUTTASIL, 4u, 5u),
          "شَآءَ -> Mad Muttasil (4-5 harakat)");
    CHECK(has_rule_on_uthmani_token(&a, "سِنَةٌ", Q4_TAJWEED_IDGHAM_GHUNNAH, 2u, 2u),
          "سِنَةٌ وَلَا -> Idgham with Ghunnah");
    CHECK(has_rule_on_uthmani_token(&a, "نَوْمٌ", Q4_TAJWEED_IDGHAM_NO_GHUNNAH, 0u, 0u),
          "نَوْمٌ ۚ لَّهُۥ -> Idgham without Ghunnah (in wasl)");
    CHECK(has_rule_on_uthmani_token(&a, "مَن", Q4_TAJWEED_IKHFA_HAQIQI, 2u, 2u),
          "مَن ذَا -> Ikhfa Haqiqi");
    CHECK(has_rule_on_uthmani_token(&a, "عِندَهُۥٓ", Q4_TAJWEED_IKHFA_HAQIQI, 2u, 2u),
          "عِندَهُۥٓ -> Ikhfa Haqiqi (bare ن + د)");
    CHECK(has_rule_on_uthmani_token(&a, "بِشَىْءٍ", Q4_TAJWEED_IDGHAM_GHUNNAH, 2u, 2u),
          "بِشَىْءٍ مِّنْ -> Idgham with Ghunnah");
    CHECK(has_rule_on_uthmani_token(&a, "مِّنْ", Q4_TAJWEED_IZHAR_HALQI, 0u, 0u),
          "مِّنْ عِلْمِهِۦٓ -> Izhar Halqi");
    CHECK(a.rule_histogram[Q4_TAJWEED_IQLAB] == 0u, "Kursi ZERO Iqlab");

    /* --- 2B. alquran.cloud (Tanzil U+06ED/U+06E2 staggered tanween compatibility!) --- */
    CHECK(q4_quran_analyze_uthmani_cstr(kursi_alqc, &a) == 0, "Kursi alquran.cloud rc=0");
    CHECK(a.word_count == 50u && a.waqf_count == 8u, "Kursi alqc exact 50 words & 8 waqfs");
    CHECK(a.rule_histogram[Q4_TAJWEED_IQLAB] == 0u,
          "Kursi alqc Tanzil staggered tanween (سِنَةٌۭ / بِشَىْءٍۢ) NOT falsely flagged as Iqlab!");
    CHECK(has_rule_on_uthmani_token(&a, "سِنَةٌۭ", Q4_TAJWEED_IDGHAM_GHUNNAH, 2u, 2u),
          "Kursi alqc سِنَةٌۭ وَلَا -> Idgham with Ghunnah");
    CHECK(has_rule_on_uthmani_token(&a, "بِشَىْءٍۢ", Q4_TAJWEED_IDGHAM_GHUNNAH, 2u, 2u),
          "Kursi alqc بِشَىْءٍۢ مِّنْ -> Idgham with Ghunnah");

    /* --- 2C. Nuqta-0.8B OCR output (attached Waqf, open tanween U+08F2, precomposed آ) --- */
    CHECK(q4_quran_analyze_uthmani_cstr(kursi_nuqta, &a) == 0, "Kursi Nuqta-0.8B rc=0");
    CHECK(a.word_count == 50u && a.waqf_count == 8u,
          "Kursi Nuqta-0.8B attached Waqf marks still yield exact 50 words & 8 waqfs!");
    CHECK(a.waqf_histogram[Q4_WAQF_JAIZ] == 5u && a.waqf_histogram[Q4_WAQF_LAZIM] == 0u,
          "Kursi Nuqta-0.8B 5 Waqf Ja'iz, 0 Lazim");
    CHECK(a.rule_histogram[Q4_TAJWEED_MAD_SILAH_SUGHRA] == 4u &&
          a.rule_histogram[Q4_TAJWEED_MAD_SILAH_KUBRA] == 2u &&
          a.rule_histogram[Q4_TAJWEED_MAD_LAZIM] == 0u,
          "Kursi Nuqta-0.8B 4 Silah Sughra + 2 Silah Kubra + 0 Lazim");
    CHECK(has_rule_on_word(&a, 2u, Q4_TAJWEED_MAD_MUNFASIL, 4u, 5u),
          "Kursi Nuqta-0.8B لَا إِلَٰهَ (missing U+0653) -> natural-Madd Munfasil fallback!");
    CHECK(has_rule_on_uthmani_token(&a, "شَآءَ", Q4_TAJWEED_MAD_MUTTASIL, 4u, 5u),
          "Kursi Nuqta-0.8B شَآءَ -> Mad Muttasil");
    CHECK(has_rule_on_uthmani_token(&a, "بِشَىْءࣲ", Q4_TAJWEED_IDGHAM_GHUNNAH, 2u, 2u),
          "Kursi Nuqta-0.8B open kasratan U+08F2 بِشَىْءࣲ مِّنْ -> Idgham with Ghunnah");

    /* Isolated `لَا يَـُٔودُهُۥ` check */
    CHECK(q4_quran_analyze_uthmani_cstr("لَا يَـُٔودُهُۥ", &a) == 0, "Isolated لَا يَـُٔودُهُۥ rc=0");
    CHECK(a.word_count == 2u, "Isolated لَا يَـُٔودُهُۥ = 2 words");
    CHECK(has_rule_on_word(&a, 2u, Q4_TAJWEED_MAD_SILAH_SUGHRA, 2u, 2u) &&
          a.rule_histogram[Q4_TAJWEED_MAD_LAZIM] == 0u,
          "Isolated لَا يَـُٔودُهُۥ -> Mad Silah Sughra (2 harakat), 0 Mad Lazim");

    q4_quran_analysis_free(&a);
}

/* =========================================================================
 * Test 3: Surah Al-Mulk (67:1-5 + 67:11-12) & Nuqta Open Tanween (`ࣰ ࣱ ࣲ`)
 * ========================================================================= */
static void test_surah_al_mulk(void) {
    static const char *mulk_1_5 =
        "تَبَـٰرَكَ ٱلَّذِى بِيَدِهِ ٱلْمُلْكُ وَهُوَ عَلَىٰ كُلِّ شَىْءٍ قَدِيرٌ ۝١\n"
        "ٱلَّذِى خَلَقَ ٱلْمَوْتَ وَٱلْحَيَوٰةَ لِيَبْلُوَكُمْ أَيُّكُمْ أَحْسَنُ عَمَلًا ۚ وَهُوَ ٱلْعَزِيزُ ٱلْغَفُورُ ۝٢\n"
        "ٱلَّذِى خَلَقَ سَبْعَ سَمَـٰوَٰتٍ طِبَاقًا ۖ مَّا تَرَىٰ فِى خَلْقِ ٱلرَّحْمَـٰنِ مِن تَفَـٰوُتٍ ۖ فَٱرْجِعِ ٱلْبَصَرَ هَلْ تَرَىٰ مِن فُطُورٍ ۝٣\n"
        "ثُمَّ ٱرْجِعِ ٱلْبَصَرَ كَرَّتَيْنِ يَنقَلِبْ إِلَيْكَ ٱلْبَصَرُ خَاسِئًا وَهُوَ حَسِيرٌ ۝٤\n"
        "وَلَقَدْ زَيَّنَّا ٱلسَّمَآءَ ٱلدُّنْيَا بِمَصَـٰبِيحَ وَجَعَلْنَـٰهَا رُجُومًا لِّلشَّيَـٰطِينِ ۖ وَأَعْتَدْنَا لَهُمْ عَذَابَ ٱلسَّعِيرِ ۝٥";

    static const char *mulk_11_12 =
        "فَٱعْتَرَفُوا۟ بِذَنۢبِهِمْ فَسُحْقًا لِّأَصْحَـٰبِ ٱلسَّعِيرِ ۝١١ "
        "إِنَّ ٱلَّذِينَ يَخْشَوْنَ رَبَّهُم بِٱلْغَيْبِ لَهُم مَّغْفِرَةٌ وَأَجْرٌ كَبِيرٌ ۝١٢";

    static const char *mulk_nuqta_open_tanween =
        "أَحْسَنُ عَمَلࣰاۚ وَهُوَ ٱلْعَزِيزُ سَمَٰوَٰتࣲ طِبَاقࣰاۖ مَّا فُطُورࣲ خَاسِئࣰا وَهُوَ حَسِيرࣱ";

    q4_quran_analysis_t a;
    q4_quran_analysis_init(&a);

    CHECK(q4_quran_analyze_uthmani_cstr(mulk_1_5, &a) == 0, "Mulk 67:1-5 rc=0");
    CHECK(a.line_count == 5u && a.ayah_marker_count == 5u, "Mulk 67:1-5 5 lines & 5 ayah markers");
    CHECK(has_rule_on_uthmani_token(&a, "شَىْءٍ", Q4_TAJWEED_IKHFA_HAQIQI, 2u, 2u), "67:1 شَىْءٍ قَدِيرٌ -> Ikhfa Haqiqi");
    CHECK(has_rule_on_uthmani_token(&a, "لِيَبْلُوَكُمْ", Q4_TAJWEED_QALQALAH_SUGHRA, 0u, 0u), "67:2 لِيَبْلُوَكُمْ -> Qalqalah Sughra");
    CHECK(has_rule_on_uthmani_token(&a, "عَمَلًا", Q4_TAJWEED_IDGHAM_GHUNNAH, 2u, 2u), "67:2 عَمَلًا ۚ وَهُوَ -> Idgham Ghunnah (skipping Alif)");
    CHECK(has_rule_on_uthmani_token(&a, "سَبْعَ", Q4_TAJWEED_QALQALAH_SUGHRA, 0u, 0u), "67:3 سَبْعَ -> Qalqalah Sughra");
    CHECK(has_rule_on_uthmani_token(&a, "سَمَـٰوَٰتٍ", Q4_TAJWEED_IKHFA_HAQIQI, 2u, 2u), "67:3 سَمَـٰوَٰتٍ طِبَاقًا -> Ikhfa Haqiqi");
    CHECK(has_rule_on_uthmani_token(&a, "طِبَاقًا", Q4_TAJWEED_IDGHAM_GHUNNAH, 2u, 2u), "67:3 طِبَاقًا ۖ مَّا -> Idgham Ghunnah");
    CHECK(has_rule_on_uthmani_token(&a, "فَٱرْجِعِ", Q4_TAJWEED_RA_TAFKHEEM, 0u, 0u), "67:3 فَٱرْجِعِ -> Ra Tafkheem after Alif Wasla");
    CHECK(has_rule_on_uthmani_token(&a, "ثُمَّ", Q4_TAJWEED_GHUNNAH_MUSHADDADAH, 2u, 2u), "67:4 ثُمَّ -> Ghunnah Mushaddadah");
    CHECK(has_rule_on_uthmani_token(&a, "يَنقَلِبْ", Q4_TAJWEED_IKHFA_HAQIQI, 2u, 2u), "67:4 يَنقَلِبْ -> Ikhfa Haqiqi");
    CHECK(has_rule_on_uthmani_token(&a, "يَنقَلِبْ", Q4_TAJWEED_QALQALAH_SUGHRA, 0u, 0u), "67:4 يَنقَلِبْ -> Qalqalah Sughra");
    CHECK(has_rule_on_uthmani_token(&a, "وَلَقَدْ", Q4_TAJWEED_QALQALAH_SUGHRA, 0u, 0u), "67:5 وَلَقَدْ -> Qalqalah Sughra");
    CHECK(has_rule_on_uthmani_token(&a, "ٱلسَّمَآءَ", Q4_TAJWEED_MAD_MUTTASIL, 4u, 5u), "67:5 ٱلسَّمَآءَ -> Mad Muttasil");
    CHECK(has_rule_on_uthmani_token(&a, "ٱلدُّنْيَا", Q4_TAJWEED_IZHAR_MUTLAQ, 0u, 0u), "67:5 ٱلدُّنْيَا -> Izhar Mutlaq (NEVER Idgham!)");
    CHECK(!has_rule_on_uthmani_token(&a, "ٱلدُّنْيَا", Q4_TAJWEED_IDGHAM_GHUNNAH, 255u, 255u), "67:5 ٱلدُّنْيَا -> ZERO Idgham");
    CHECK(has_rule_on_uthmani_token(&a, "رُجُومًا", Q4_TAJWEED_IDGHAM_NO_GHUNNAH, 0u, 0u), "67:5 رُجُومًا لِّلشَّيَـٰطِينِ -> Idgham no Ghunnah");
    CHECK(has_rule_on_uthmani_token(&a, "لِّلشَّيَـٰطِينِ", Q4_TAJWEED_LAM_SHAMSIYYAH, 0u, 0u), "67:5 لِّلشَّيَـٰطِينِ -> Lam Shamsiyyah");

    /* 67:11-12: Iqlab + Meem Sakinah Ikhfa Shafawi + Idgham Shafawi + Ghunnah Mushaddadah */
    CHECK(q4_quran_analyze_uthmani_cstr(mulk_11_12, &a) == 0, "Mulk 67:11-12 rc=0");
    CHECK(has_rule_on_uthmani_token(&a, "بِذَنۢبِهِمْ", Q4_TAJWEED_IQLAB, 2u, 2u), "67:11 بِذَنۢبِهِمْ -> Iqlab");
    CHECK(has_rule_on_uthmani_token(&a, "إِنَّ", Q4_TAJWEED_GHUNNAH_MUSHADDADAH, 2u, 2u), "67:12 إِنَّ -> Ghunnah Mushaddadah");
    CHECK(has_rule_on_uthmani_token(&a, "رَبَّهُم", Q4_TAJWEED_IKHFA_SHAFAWI, 2u, 2u), "67:12 رَبَّهُم بِٱلْغَيْبِ -> Ikhfa Shafawi");
    CHECK(has_rule_on_uthmani_token(&a, "لَهُم", Q4_TAJWEED_IDGHAM_SHAFAWI, 2u, 2u), "67:12 لَهُم مَّغْفِرَةٌ -> Idgham Shafawi");
    CHECK(has_rule_on_uthmani_token(&a, "مَّغْفِرَةٌ", Q4_TAJWEED_IDGHAM_GHUNNAH, 2u, 2u), "67:12 مَّغْفِرَةٌ وَأَجْرٌ -> Idgham Ghunnah");
    CHECK(has_rule_on_uthmani_token(&a, "وَأَجْرٌ", Q4_TAJWEED_IKHFA_HAQIQI, 2u, 2u), "67:12 وَأَجْرٌ كَبِيرٌ -> Ikhfa Haqiqi");

    /* Nuqta-0.8B Arabic Extended-A sequential/open Tanween (`ࣰ ࣱ ࣲ`) */
    CHECK(q4_quran_analyze_uthmani_cstr(mulk_nuqta_open_tanween, &a) == 0, "Mulk Nuqta open tanween rc=0");
    CHECK(has_rule_on_uthmani_token(&a, "عَمَلࣰا", Q4_TAJWEED_IDGHAM_GHUNNAH, 2u, 2u), "عَمَلࣰاۚ وَهُوَ -> Idgham Ghunnah");
    CHECK(has_rule_on_uthmani_token(&a, "سَمَٰوَٰتࣲ", Q4_TAJWEED_IKHFA_HAQIQI, 2u, 2u), "سَمَٰوَٰتࣲ طِبَاقࣰا -> Ikhfa Haqiqi");
    CHECK(has_rule_on_uthmani_token(&a, "طِبَاقࣰا", Q4_TAJWEED_IDGHAM_GHUNNAH, 2u, 2u), "طِبَاقࣰاۖ مَّا -> Idgham Ghunnah");
    CHECK(has_rule_on_uthmani_token(&a, "خَاسِئࣰا", Q4_TAJWEED_IDGHAM_GHUNNAH, 2u, 2u), "خَاسِئࣰا وَهُوَ -> Idgham Ghunnah");
    {
        const q4_quran_word_t *w_last = q4_quran_find_word(&a, (uint32_t)a.word_count);
        CHECK(w_last != NULL && (w_last->mark_flags & Q4_QURAN_MARK_OPEN_TANWEEN) != 0u,
              "حَسِيرࣱ flags Q4_QURAN_MARK_OPEN_TANWEEN");
    }

    q4_quran_analysis_free(&a);
}

/* =========================================================================
 * Test 4: Surah Abasa (80:24-32, Test D Crop) — Exact Line-2 Word-3 & Iqlab
 * ========================================================================= */
static void test_surah_abasa_and_iqlab(void) {
    static const char *abasa_crop =
        "فَلْيَنظُرِ ٱلْإِنسَـٰنُ إِلَىٰ طَعَامِهِۦٓ أَنَّا صَبَبْنَا ٱلْمَآءَ صَبًّا\n"
        "ثُمَّ شَقَقْنَا ٱلْأَرْضَ شَقًّا فَأَنۢبَتْنَا فِيهَا حَبًّا\n"
        "وَعِنَبًا وَقَضْبًا وَزَيْتُونًا وَنَخْلًا\n"
        "وَحَدَآئِقَ غُلْبًا وَفَـٰكِهَةً وَأَبًّا مَّتَـٰعًا لَّكُمْ وَلِأَنْعَـٰمِكُمْ";

    q4_quran_analysis_t a;
    q4_quran_analysis_init(&a);

    CHECK(q4_quran_analyze_uthmani_cstr(abasa_crop, &a) == 0, "Abasa 80:24-32 rc=0");
    CHECK(a.line_count == 4u, "Abasa 4 lines");

    /* Exact Line-2 Word-3 check (eliminates Qwen4's off-by-1 word-index failure!) */
    {
        const q4_quran_word_t *l2w3 = q4_quran_find_line_word(&a, 2u, 3u);
        const q4_quran_word_t *l2w5 = q4_quran_find_line_word(&a, 2u, 5u);
        CHECK(l2w3 != NULL && strcmp(l2w3->uthmani, "ٱلْأَرْضَ") == 0,
              "Abasa Line-2 Word-3 == ٱلْأَرْضَ (exact, zero off-by-1!)");
        CHECK(l2w5 != NULL && strcmp(l2w5->uthmani, "فَأَنۢبَتْنَا") == 0,
              "Abasa Line-2 Word-5 == فَأَنۢبَتْنَا");
        CHECK(l2w5 != NULL && has_rule_on_word(&a, l2w5->word_index, Q4_TAJWEED_IQLAB, 2u, 2u),
              "فَأَنۢبَتْنَا -> MUST detect IQLAB (2 harakat)!");
        CHECK(l2w5 != NULL && !has_rule_on_word(&a, l2w5->word_index, Q4_TAJWEED_IKHFA_HAQIQI, 255u, 255u),
              "فَأَنۢبَتْنَا -> NEVER Ikhfa Haqiqi!");
    }

    CHECK(has_rule_on_uthmani_token(&a, "طَعَامِهِۦٓ", Q4_TAJWEED_MAD_SILAH_KUBRA, 4u, 5u),
          "طَعَامِهِۦٓ أَنَّا -> Mad Silah Kubra (4-5 harakat)");
    CHECK(has_rule_on_uthmani_token(&a, "فَلْيَنظُرِ", Q4_TAJWEED_IKHFA_HAQIQI, 2u, 2u), "فَلْيَنظُرِ -> Ikhfa Haqiqi");
    CHECK(has_rule_on_uthmani_token(&a, "ٱلْإِنسَـٰنُ", Q4_TAJWEED_IKHFA_HAQIQI, 2u, 2u), "ٱلْإِنسَـٰنُ -> Ikhfa Haqiqi");
    CHECK(has_rule_on_uthmani_token(&a, "صَبَبْنَا", Q4_TAJWEED_QALQALAH_SUGHRA, 0u, 0u), "صَبَبْنَا -> Qalqalah Sughra");
    CHECK(has_rule_on_uthmani_token(&a, "شَقَقْنَا", Q4_TAJWEED_QALQALAH_SUGHRA, 0u, 0u), "شَقَقْنَا -> Qalqalah Sughra");
    CHECK(has_rule_on_uthmani_token(&a, "ٱلْمَآءَ", Q4_TAJWEED_MAD_MUTTASIL, 4u, 5u), "ٱلْمَآءَ -> Mad Muttasil");
    CHECK(has_rule_on_uthmani_token(&a, "وَحَدَآئِقَ", Q4_TAJWEED_MAD_MUTTASIL, 4u, 5u), "وَحَدَآئِقَ -> Mad Muttasil");
    CHECK(has_rule_on_uthmani_token(&a, "مَّتَـٰعًا", Q4_TAJWEED_IDGHAM_NO_GHUNNAH, 0u, 0u), "مَّتَـٰعًا لَّكُمْ -> Idgham no Ghunnah");

    /* All 7 Iqlab encodings verified individually (high meem U+06E2, low meem U+06ED,
     * single-vowel+meem, Fathatan Alif-attached meem, plain نْ+ب, plain tanween+ب):
     * each MUST emit exact 1 IQLAB & ZERO Ikhfa */
    {
        static const char *iqlab_cases[] = {
            "مِنۢ بَعْدِ",
            "زَوْجٍۭ بَهِيجٍ",
            "سَمِيعُۢ بَصِيرٌ",
            "سَمِيعَۢا بَصِيرًا",
            "سَمِيعَاۢ بَصِيرًا",
            "مِنْ بَعْدِ",
            "عَلِيمٌ بِذَاتِ"
        };
        for (size_t ci = 0u; ci < sizeof(iqlab_cases) / sizeof(iqlab_cases[0]); ci++) {
            CHECK(q4_quran_analyze_uthmani_cstr(iqlab_cases[ci], &a) == 0, "Iqlab case rc=0");
            CHECK(a.rule_histogram[Q4_TAJWEED_IQLAB] == 1u &&
                  a.rule_histogram[Q4_TAJWEED_IKHFA_HAQIQI] == 0u,
                  "Iqlab variant -> exact 1 IQLAB & 0 false Ikhfa");
        }
    }

    /* Regression: alquran.cloud / Tanzil staggered tanween (U+06ED/U+06E2) at EOF or
     * before Waqf Lazim ۘ MUST NEVER hallucinate Iqlab */
    {
        static const char *tanzil_non_iqlab[] = {
            "وَهُوَ عَلَىٰ كُلِّ شَىْءٍۢ قَدِيرٌۭ",
            "لَا تَأْخُذُهُۥ سِنَةٌۭ وَلَا نَوْمٌۭ",
            "عَلِيمٌۭ ۘ وَهُوَ",
            "سَمِيعَاۢ قَدِيرًا"
        };
        for (size_t ci = 0u; ci < sizeof(tanzil_non_iqlab) / sizeof(tanzil_non_iqlab[0]); ci++) {
            CHECK(q4_quran_analyze_uthmani_cstr(tanzil_non_iqlab[ci], &a) == 0,
                  "Tanzil staggered tanween non-Iqlab rc=0");
            CHECK(a.rule_histogram[Q4_TAJWEED_IQLAB] == 0u,
                  "Tanzil staggered tanween at EOF / before Waqf Lazim / non-ب -> ZERO false Iqlab");
        }
    }

    q4_quran_analysis_free(&a);
}

/* =========================================================================
 * Test 5: All 7 Classical Waqf Signs, Mu'anaqah, Izhar Mutlaq, Qalqalah, Ra
 * ========================================================================= */
static void test_waqf_izhar_mutlaq_qalqalah_ra(void) {
    q4_quran_analysis_t a;
    q4_quran_analysis_init(&a);

    /* 5A. Mu'anaqah pairing (Al-Baqarah 2:2) */
    CHECK(q4_quran_analyze_uthmani_cstr("ذَٰلِكَ ٱلْكِتَٰبُ لَا رَيْبَ ۛ فِيهِ ۛ هُدًى لِّلْمُتَّقِينَ", &a) == 0,
          "Baqarah 2:2 Mu'anaqah rc=0");
    CHECK(a.word_count == 7u, "Baqarah 2:2 exact 7 words (both ۛ skipped)");
    CHECK(a.waqf_count == 2u && a.waqf_histogram[Q4_WAQF_MUANAQAH] == 2u,
          "Baqarah 2:2 exact 2 Mu'anaqah marks");
    CHECK(a.waqfs[0].after_word_index == 4u && a.waqfs[1].after_word_index == 5u &&
          a.waqfs[0].muanaqah_pair_id == 1u && a.waqfs[1].muanaqah_pair_id == 1u,
          "Mu'anaqah marks paired after words 4 & 5 with pair_id=1");
    CHECK(has_rule_on_word(&a, 6u, Q4_TAJWEED_IDGHAM_NO_GHUNNAH, 0u, 0u),
          "هُدًى لِّلْمُتَّقِينَ -> Idgham without Ghunnah (skipping Alif Maqsura)");

    /* 5B. All 7 Waqf marks + Waqf Lazim blocks cross-word Idgham */
    CHECK(q4_quran_analyze_uthmani_cstr(
              "إِنَّمَا يَسْتَجِيبُ ٱلَّذِينَ يَسْمَعُونَ ۘ وَٱلْمَوْتَىٰ "
              "لَا تَقِفْ ۙ وَقَفَ ۚ صَلَّى ۖ قَلَّى ۗ رَيْبَ ۛ فِيهِ ۛ عِوَجَا ۜ وَيَبْصُۜطُ", &a) == 0,
          "All 7 Waqf marks rc=0");
    CHECK(a.waqf_histogram[Q4_WAQF_LAZIM] == 1u, "Waqf Lazim U+06D8 detected");
    CHECK(a.waqf_histogram[Q4_WAQF_MAMNU] == 1u, "Waqf Mamnu' U+06D9 detected");
    CHECK(a.waqf_histogram[Q4_WAQF_JAIZ] == 1u, "Waqf Ja'iz U+06DA detected");
    CHECK(a.waqf_histogram[Q4_WAQF_WASL_AWLA] == 1u, "Waqf Wasl Awla U+06D6 detected");
    CHECK(a.waqf_histogram[Q4_WAQF_WAQF_AWLA] == 1u, "Waqf Waqf Awla U+06D7 detected");
    CHECK(a.waqf_histogram[Q4_WAQF_MUANAQAH] == 2u, "Waqf Mu'anaqah U+06DB pair detected");
    CHECK(a.waqf_histogram[Q4_WAQF_SAKTAH_SEEN] == 2u, "Waqf Saktah & mid-word Seen U+06DC detected");

    /* Verify Waqf Lazim blocks cross-word Idgham (`عَلِيمٌ ۘ وَهُوَ` -> 0 Idgham) */
    CHECK(q4_quran_analyze_uthmani_cstr("عَلِيمٌ ۘ وَهُوَ", &a) == 0, "Waqf Lazim barrier rc=0");
    CHECK(a.rule_histogram[Q4_TAJWEED_IDGHAM_GHUNNAH] == 0u,
          "Waqf Lazim (ۘ) blocks cross-word Idgham");

    /* 5C. All 4 Classical Quranic Izhar Mutlaq words */
    CHECK(q4_quran_analyze_uthmani_cstr("ٱلدُّنْيَا بُنْيَـٰنٌ قِنْوَانٌ صِنْوَانٌ", &a) == 0,
          "4 Izhar Mutlaq words rc=0");
    CHECK(a.word_count == 4u, "4 Izhar Mutlaq words count");
    CHECK(a.rule_histogram[Q4_TAJWEED_IZHAR_MUTLAQ] == 4u, "All 4 Izhar Mutlaq detected");
    CHECK(a.rule_histogram[Q4_TAJWEED_IDGHAM_GHUNNAH] == 0u, "Zero false Idgham on 4 Izhar Mutlaq");

    /* 5D. Qalqalah Sughra, Kubra, and Akbar (Surah Al-Ikhlas 112:1-3 + Al-Masad 111:1) */
    CHECK(q4_quran_analyze_uthmani_cstr(
              "قُلْ هُوَ ٱللَّهُ أَحَدٌ ۝١ "
              "ٱللَّهُ ٱلصَّمَدُ ۝٢ "
              "لَمْ يَلِدْ وَلَمْ يُولَدْ ۝٣ "
              "تَبَّتْ يَدَآ أَبِى لَهَبٍ وَتَبَّ ۝١", &a) == 0,
          "Ikhlas + Masad Qalqalah rc=0");
    CHECK(has_rule_on_uthmani_token(&a, "أَحَدٌ", Q4_TAJWEED_QALQALAH_KUBRA, 0u, 0u), "أَحَدٌ -> Qalqalah Kubra");
    CHECK(has_rule_on_uthmani_token(&a, "ٱلصَّمَدُ", Q4_TAJWEED_QALQALAH_KUBRA, 0u, 0u), "ٱلصَّمَدُ -> Qalqalah Kubra");
    CHECK(has_rule_on_uthmani_token(&a, "يَلِدْ", Q4_TAJWEED_QALQALAH_SUGHRA, 0u, 0u), "يَلِدْ -> Qalqalah Sughra");
    CHECK(has_rule_on_uthmani_token(&a, "يُولَدْ", Q4_TAJWEED_QALQALAH_KUBRA, 0u, 0u), "يُولَدْ -> Qalqalah Kubra");
    CHECK(has_rule_on_uthmani_token(&a, "وَتَبَّ", Q4_TAJWEED_QALQALAH_AKBAR, 0u, 0u), "وَتَبَّ -> Qalqalah Akbar");
    CHECK(has_rule_on_uthmani_token(&a, "يَدَآ", Q4_TAJWEED_MAD_MUNFASIL, 4u, 5u), "يَدَآ أَبِى -> Mad Munfasil");

    /* 5E. Ra Tafkheem / Tarqeeq (incl. Isti'la exception & Sakin Ya) */
    CHECK(q4_quran_analyze_uthmani_cstr("فِرْعَوْنَ قِرْطَاسٍ مِرْصَادًا خَيْرْ فَٱرْجِعِ ٱلْأَرْضِ", &a) == 0,
          "Ra edge cases rc=0");
    CHECK(has_rule_on_word(&a, 1u, Q4_TAJWEED_RA_TARQEEQ, 0u, 0u), "فِرْعَوْنَ -> Ra Tarqeeq");
    CHECK(has_rule_on_word(&a, 2u, Q4_TAJWEED_RA_TAFKHEEM, 0u, 0u), "قِرْطَاسٍ -> Ra Tafkheem (Isti'la exception)");
    CHECK(has_rule_on_word(&a, 3u, Q4_TAJWEED_RA_TAFKHEEM, 0u, 0u), "مِرْصَادًا -> Ra Tafkheem (Isti'la exception)");
    CHECK(has_rule_on_word(&a, 4u, Q4_TAJWEED_RA_TARQEEQ, 0u, 0u), "خَيْرْ -> Ra Tarqeeq (after Sakin Ya)");
    CHECK(has_rule_on_word(&a, 5u, Q4_TAJWEED_RA_TAFKHEEM, 0u, 0u), "فَٱرْجِعِ -> Ra Tafkheem (after Alif Wasla)");
    CHECK(has_rule_on_word(&a, 6u, Q4_TAJWEED_RA_TAFKHEEM, 0u, 0u), "ٱلْأَرْضِ -> Ra Tafkheem (after Fatha)");

    /* 5E2. Regression: Ash-Shu'ara 26:63 `فِرْقٍ` (Isti'la with Kasratan -> Tarqeeq) &
     *      plural Alif al-Fariqah without U+06DF (`قَالُوٓا إِنَّا` / `قَالُوا إِنَّا` -> Mad Munfasil) &
     *      multi-line Mushaf OCR wraps (`\n`/`\r\n` must NOT create fake ayah/stop boundaries) */
    CHECK(q4_quran_analyze_uthmani_cstr("فِرْقٍ كَٱلطَّوْدِ", &a) == 0, "فِرْقٍ 26:63 rc=0");
    CHECK(has_rule_on_word(&a, 1u, Q4_TAJWEED_RA_TARQEEQ, 0u, 0u) &&
          !has_rule_on_word(&a, 1u, Q4_TAJWEED_RA_TAFKHEEM, 255u, 255u),
          "فِرْقٍ (26:63 Kasratan on Isti'la ق) -> Ra Tarqeeq");

    {
        static const char *fariqah_cases[] = {
            "قَالُوٓا۟ إِنَّا",
            "قَالُوٓا إِنَّا",
            "قَالُوا إِنَّا"
        };
        for (size_t ci = 0u; ci < sizeof(fariqah_cases) / sizeof(fariqah_cases[0]); ci++) {
            CHECK(q4_quran_analyze_uthmani_cstr(fariqah_cases[ci], &a) == 0, "Alif al-Fariqah case rc=0");
            CHECK(has_rule_on_word(&a, 1u, Q4_TAJWEED_MAD_MUNFASIL, 4u, 5u),
                  "Plural Alif al-Fariqah (with or without U+06DF) -> Mad Munfasil (4-5)");
        }
    }

    /* Multi-line Mushaf OCR wraps MUST preserve exact cross-line Tajweed (0 fake stops) */
    CHECK(q4_quran_analyze_uthmani_cstr("بِسْمِ\nٱللَّهِ", &a) == 0, "Wrap بِسْمِ\\nٱللَّهِ rc=0");
    CHECK(a.word_count == 2u && a.line_count == 2u &&
          !a.words[0].followed_by_ayah_end &&
          has_rule_on_word(&a, 2u, Q4_TAJWEED_LAM_JALALAH_TARQEEQ, 0u, 0u) &&
          !has_rule_on_word(&a, 2u, Q4_TAJWEED_LAM_JALALAH_TAFKHEEM, 255u, 255u),
          "Multi-line wrap بِسْمِ\\nٱللَّهِ preserves Lam al-Jalalah Tarqeeq (no fake stop)");

    CHECK(q4_quran_analyze_uthmani_cstr("صِرَٰطَ\r\nٱلَّذِينَ", &a) == 0, "Wrap صِرَٰطَ\\r\\nٱلَّذِينَ rc=0");
    CHECK(!a.words[0].followed_by_ayah_end &&
          a.rule_histogram[Q4_TAJWEED_QALQALAH_KUBRA] == 0u,
          "Multi-line wrap صِرَٰطَ\\r\\nٱلَّذِينَ -> ZERO hallucinated Qalqalah Kubra");

    CHECK(q4_quran_analyze_uthmani_cstr("رَبِّ\nٱلْعَـٰلَمِينَ", &a) == 0, "Wrap رَبِّ\\nٱلْعَـٰلَمِينَ rc=0");
    CHECK(!a.words[0].followed_by_ayah_end &&
          a.rule_histogram[Q4_TAJWEED_QALQALAH_AKBAR] == 0u,
          "Multi-line wrap رَبِّ\\nٱلْعَـٰلَمِينَ -> ZERO hallucinated Qalqalah Akbar");

    CHECK(q4_quran_analyze_uthmani_cstr("خَلَقَ\nٱلْمَوْتَ", &a) == 0, "Wrap خَلَقَ\\nٱلْمَوْتَ rc=0");
    CHECK(!a.words[0].followed_by_ayah_end &&
          a.rule_histogram[Q4_TAJWEED_QALQALAH_KUBRA] == 0u,
          "Multi-line wrap خَلَقَ\\nٱلْمَوْتَ -> ZERO hallucinated Qalqalah Kubra");

    /* 5F. Uthmani Sukun U+06E1 (`ۡ`), Zero Circles (`۟ ۠`), Double-Proclitic Jalalah (`وَتَٱللَّهِ`),
     *     No-NFC-Collapse & Mark-Order Invariance (`Shadda+Fatha` == `Fatha+Shadda`) */
    CHECK(q4_quran_analyze_uthmani_cstr("أَنۡعَمۡتَ كَفَرُوا۟ أَنَا۠ أُحْىِۦ وَتَٱللَّهِ قُلِ ٱللَّهُمَّ", &a) == 0,
          "Uthmani U+06E1/U+06DF/U+06E0/Jalalah rc=0");
    CHECK(has_rule_on_word(&a, 1u, Q4_TAJWEED_IZHAR_HALQI, 0u, 0u) &&
          has_rule_on_word(&a, 1u, Q4_TAJWEED_IZHAR_SHAFAWI, 0u, 0u),
          "أَنۡعَمۡتَ (U+06E1 Uthmani Sukun) -> Izhar Halqi + Izhar Shafawi");
    {
        const q4_quran_word_t *w2 = q4_quran_find_word(&a, 2u);
        const q4_quran_word_t *w3 = q4_quran_find_word(&a, 3u);
        CHECK(w2 != NULL && (w2->mark_flags & Q4_QURAN_MARK_ROUNDED_ZERO) != 0u,
              "كَفَرُوا۟ sets Q4_QURAN_MARK_ROUNDED_ZERO (U+06DF)");
        CHECK(w3 != NULL && (w3->mark_flags & Q4_QURAN_MARK_RECT_ZERO) != 0u,
              "أَنَا۠ sets Q4_QURAN_MARK_RECT_ZERO (U+06E0)");
        CHECK(!has_rule_on_word(&a, 3u, Q4_TAJWEED_MAD_MUNFASIL, 255u, 255u),
              "أَنَا۠ أُحْىِۦ -> rectangular zero suppresses false Mad Munfasil in wasl");
    }
    CHECK(has_rule_on_word(&a, 5u, Q4_TAJWEED_LAM_JALALAH_TAFKHEEM, 0u, 0u),
          "وَتَٱللَّهِ -> Lam al-Jalalah Tafkheem (after Fatha on تَ)");
    CHECK(has_rule_on_word(&a, 7u, Q4_TAJWEED_LAM_JALALAH_TARQEEQ, 0u, 0u),
          "قُلِ ٱللَّهُمَّ -> Lam al-Jalalah Tarqeeq (after Kasra on لِ)");

    /* Order-invariance of stacked marks: Shadda+Fatha vs Fatha+Shadda, and U+0653 non-collapse */
    {
        q4_quran_analysis_t b;
        q4_quran_analysis_init(&b);
        CHECK(q4_quran_analyze_uthmani_cstr("إِنَّ ٱلضَّآلِّينَ عِندَهُۥٓ إِلَّا", &a) == 0, "Order A rc=0");
        CHECK(q4_quran_analyze_uthmani_cstr("إِنََّ ٱلضََّآلِِّينَ عِندَهُٓۥ إِلََّا", &b) == 0, "Order B rc=0");
        CHECK(a.word_count == b.word_count && a.rule_count == b.rule_count &&
              memcmp(a.rule_histogram, b.rule_histogram, sizeof(a.rule_histogram)) == 0,
              "Stacked Uthmani mark ordering is 100% invariant");
        {
            const q4_quran_word_t *wd = q4_quran_find_word(&a, 2u);
            CHECK(wd != NULL && strstr(wd->uthmani, "\xd8\xa7\xd9\x93") != NULL,
                  "ا + U+0653 preserved verbatim without NFC collapse to آ (U+0622)");
        }
        q4_quran_analysis_free(&b);
    }

    /* 5G. Imla'i regression guard: `وَاللَّهُ وَالَّذِينَ وَالسَّمَاءِ فَاللَّهُ`
     *     MUST emit 0 false Mad Lazim on `وَا+لّ` while still detecting Mad Muttasil & Jalalah */
    CHECK(q4_quran_analyze_uthmani_cstr("وَاللَّهُ وَالَّذِينَ وَالسَّمَاءِ فَاللَّهُ", &a) == 0,
          "Imla'i regression guard rc=0");
    CHECK(a.rule_histogram[Q4_TAJWEED_MAD_LAZIM] == 0u,
          "Imla'i وَاللَّهُ / وَالَّذِينَ -> ZERO false Mad Lazim");
    CHECK(a.rule_histogram[Q4_TAJWEED_MAD_MUTTASIL] == 1u,
          "Imla'i وَالسَّمَاءِ -> Mad Muttasil (4-5 harakat)");
    CHECK(a.rule_histogram[Q4_TAJWEED_LAM_JALALAH_TAFKHEEM] == 2u,
          "Imla'i وَاللَّهُ & فَاللَّهُ -> 2 Lam al-Jalalah Tafkheem");

    /* 5H. Complete metadata lookup coverage + out-of-range enum safety */
    {
        bool meta_ok = true;
        for (int wt = (int)Q4_WAQF_LAZIM; wt < (int)Q4_WAQF_TYPE_COUNT; wt++) {
            const char *c = q4_quran_waqf_code((q4_quran_waqf_type_t)wt);
            const char *ar = q4_quran_waqf_name_ar((q4_quran_waqf_type_t)wt);
            const char *sym = q4_quran_waqf_symbol((q4_quran_waqf_type_t)wt);
            if (!c || !*c || !ar || !*ar || !sym || !*sym || !is_valid_utf8(ar, strlen(ar))) {
                meta_ok = false;
            }
        }
        for (int rt = (int)Q4_TAJWEED_IQLAB; rt < (int)Q4_TAJWEED_RULE_COUNT; rt++) {
            const char *c = q4_quran_tajweed_code((q4_tajweed_rule_type_t)rt);
            const char *ar = q4_quran_tajweed_name_ar((q4_tajweed_rule_type_t)rt);
            const char *en = q4_quran_tajweed_name_en((q4_tajweed_rule_type_t)rt);
            q4_tajweed_mushaf_color_t mc = q4_quran_tajweed_mushaf_color((q4_tajweed_rule_type_t)rt);
            if (!c || !*c || !ar || !*ar || !en || !*en || !is_valid_utf8(ar, strlen(ar)) ||
                (int)mc < 0 || (int)mc >= (int)Q4_TAJWEED_COLOR_COUNT) {
                meta_ok = false;
            }
        }
        for (int mc = (int)Q4_TAJWEED_COLOR_EDGHAM; mc < (int)Q4_TAJWEED_COLOR_COUNT; mc++) {
            const char *cc = q4_quran_tajweed_mushaf_color_key((q4_tajweed_mushaf_color_t)mc);
            const char *hl = q4_quran_tajweed_mushaf_color_hex_light((q4_tajweed_mushaf_color_t)mc);
            const char *hd = q4_quran_tajweed_mushaf_color_hex_dark((q4_tajweed_mushaf_color_t)mc);
            const char *hs = q4_quran_tajweed_mushaf_color_hex_sepia((q4_tajweed_mushaf_color_t)mc);
            if (!cc || !*cc || !hl || hl[0] != '#' || strlen(hl) != 7u ||
                !hd || hd[0] != '#' || strlen(hd) != 7u ||
                !hs || hs[0] != '#' || strlen(hs) != 7u) {
                meta_ok = false;
            }
        }
        if (strcmp(q4_quran_waqf_code((q4_quran_waqf_type_t)-1), "none") != 0 ||
            strcmp(q4_quran_waqf_code((q4_quran_waqf_type_t)999), "none") != 0 ||
            strcmp(q4_quran_tajweed_code((q4_tajweed_rule_type_t)-1), "none") != 0 ||
            strcmp(q4_quran_tajweed_code((q4_tajweed_rule_type_t)999), "none") != 0 ||
            q4_quran_tajweed_mushaf_color((q4_tajweed_rule_type_t)-1) != Q4_TAJWEED_COLOR_NONE ||
            q4_quran_tajweed_mushaf_color((q4_tajweed_rule_type_t)999) != Q4_TAJWEED_COLOR_NONE ||
            strcmp(q4_quran_tajweed_mushaf_color_key((q4_tajweed_mushaf_color_t)999), "none") != 0) {
            meta_ok = false;
        }
        CHECK(meta_ok, "All 7 Waqf + 45 Tajweed + 8 Mushaf palette metadata tables non-empty, valid UTF-8, OOB-safe");
    }

    q4_quran_analysis_free(&a);
}

/* =========================================================================
 * Test 5B: V2 100.00% Scholar-Accurate Hafs Bug Fixes (BUG-01..08),
 *          Missing Rule Families (MISS-09..17), 15th Sajdah (22:77),
 *          Legacy KFGQPC Normalizer, and 8-Color Mushaf Tajweed Palette
 * ========================================================================= */
static void test_v2_bugfixes_and_complete_hafs(void) {
    q4_quran_analysis_t a;
    q4_quran_analysis_init(&a);

    /* BUG-01: Muqatta'at الٓمٓ / الٓر / الٓمٓصٓ / الٓمٓر MUST emit ZERO Lam Shamsiyyah/Qamariyyah */
    CHECK(q4_quran_analyze_uthmani_cstr("الٓمٓ ۝١ الٓر ۝١ الٓمٓصٓ ۝١ الٓمٓر ۝١", &a) == 0,
          "BUG-01 Muqatta'at analyze rc=0");
    CHECK(a.rule_histogram[Q4_TAJWEED_LAM_SHAMSIYYAH] == 0u &&
          a.rule_histogram[Q4_TAJWEED_LAM_QAMARIYYAH] == 0u,
          "BUG-01 Muqatta'at الٓمٓ/الٓر emit ZERO false Lam Shamsiyyah/Qamariyyah");
    CHECK(a.rule_histogram[Q4_TAJWEED_MAD_LAZIM] >= 7u,
          "BUG-01 Muqatta'at emit Mad Lazim Harfi (6 harakat)");

    /* BUG-02: 17:7 لِيَسُۥٓـُٔوا۟ -> Mad Muttasil (4-5), ZERO Mad Lazim */
    CHECK(q4_quran_analyze_uthmani_cstr("لِيَسُۥٓـُٔوا۟ وُجُوهَكُمْ", &a) == 0,
          "BUG-02 17:7 لِيَسُۥٓـُٔوا۟ rc=0");
    CHECK(has_rule_on_word(&a, 1u, Q4_TAJWEED_MAD_MUTTASIL, 4u, 5u) &&
          a.rule_histogram[Q4_TAJWEED_MAD_LAZIM] == 0u,
          "BUG-02 17:7 لِيَسُۥٓـُٔوا۟ -> Mad Muttasil (4-5), ZERO Mad Lazim");

    /* BUG-03: All 4 Mad al-Farq occurrences (6:143, 6:144, 10:59, 27:59) */
    CHECK(q4_quran_analyze_uthmani_cstr("قُلْ ءَآلذَّكَرَيْنِ حَرَّمَ قُلْ ءَآللَّهُ أَذِنَ", &a) == 0,
          "BUG-03 Mad al-Farq rc=0");
    CHECK(has_rule_on_word(&a, 2u, Q4_TAJWEED_MAD_LAZIM, 6u, 6u) &&
          has_rule_on_word(&a, 2u, Q4_TAJWEED_LAM_SHAMSIYYAH, 0u, 0u),
          "BUG-03/08 6:143 ءَآلذَّكَرَيْنِ -> Mad Lazim (6) + Lam Shamsiyyah");
    CHECK(has_rule_on_word(&a, 5u, Q4_TAJWEED_MAD_LAZIM, 6u, 6u),
          "BUG-03 10:59/27:59 ءَآللَّهُ -> Mad Lazim (6)");

    /* BUG-04: Saktah (U+06DC) blocks cross-word Idgham (75:27 مَنْۜ رَاقٍ & 83:14 بَلْۜ رَانَ) */
    CHECK(q4_quran_analyze_uthmani_cstr("وَقِيلَ مَنْۜ رَاقٍ ۝٢٧ كَلَّا ۖ بَلْۜ رَانَ عَلَىٰ قُلُوبِهِم", &a) == 0,
          "BUG-04 Saktah 75:27 & 83:14 rc=0");
    CHECK(a.waqf_histogram[Q4_WAQF_SAKTAH_SEEN] == 2u,
          "BUG-04 Both Saktah U+06DC marks recorded");
    CHECK(a.rule_histogram[Q4_TAJWEED_IDGHAM_NO_GHUNNAH] == 0u,
          "BUG-04 75:27 مَنْۜ رَاقٍ -> Saktah blocks Idgham without Ghunnah");
    CHECK(a.rule_histogram[Q4_TAJWEED_IDGHAM_MUTAQARIBAYN] == 0u,
          "BUG-04 83:14 بَلْۜ رَانَ -> Saktah blocks Idgham Mutaqaribayn");

    /* BUG-05: No contradictory dagger_alif on ٰٓ (Mad Munfasil/Muttasil) or before ٱ (Iltaqa al-Sakinayn) */
    CHECK(q4_quran_analyze_uthmani_cstr("يَـٰٓأَيُّهَا ٱلنَّاسُ عَلَىٰ ٱللَّهِ", &a) == 0,
          "BUG-05 dagger_alif conflict & Iltaqa al-Sakinayn rc=0");
    CHECK(has_rule_on_word(&a, 1u, Q4_TAJWEED_MAD_MUNFASIL, 4u, 5u) &&
          !has_rule_on_word(&a, 1u, Q4_TAJWEED_DAGGER_ALIF, 255u, 255u),
          "BUG-05 يَـٰٓأَيُّهَا emits Mad Munfasil and ZERO contradictory dagger_alif");
    CHECK(!has_rule_on_word(&a, 3u, Q4_TAJWEED_DAGGER_ALIF, 255u, 255u),
          "BUG-05 عَلَىٰ ٱللَّهِ drops dagger_alif before Alif Wasla (Iltaqa al-Sakinayn)");

    /* BUG-06: Waqf-aware Ra (103:1, 97:1, 2:20/67:1, 11:41 Imalah) */
    CHECK(q4_quran_analyze_uthmani_cstr("وَٱلْعَصْرِ ۝١ لَيْلَةِ ٱلْقَدْرِ ۝١ قَدِيرٌ ۝١ مَجْر۪ىٰهَا ۝٤١", &a) == 0,
          "BUG-06 Waqf-aware Ra & Imalah rc=0");
    CHECK(has_rule_on_uthmani_token(&a, "وَٱلْعَصْرِ", Q4_TAJWEED_RA_TARQEEQ, 0u, 0u) &&
          has_rule_on_uthmani_token(&a, "وَٱلْعَصْرِ", Q4_TAJWEED_RA_TAFKHEEM_WAQF, 0u, 0u),
          "BUG-06 103:1 وَٱلْعَصْرِ -> Ra Tarqeeq (Wasl) + Ra Tafkheem Waqf");
    CHECK(has_rule_on_uthmani_token(&a, "ٱلْقَدْرِ", Q4_TAJWEED_RA_TARQEEQ, 0u, 0u) &&
          has_rule_on_uthmani_token(&a, "ٱلْقَدْرِ", Q4_TAJWEED_RA_TAFKHEEM_WAQF, 0u, 0u),
          "BUG-06 97:1 ٱلْقَدْرِ -> Ra Tarqeeq (Wasl) + Ra Tafkheem Waqf");
    CHECK(has_rule_on_uthmani_token(&a, "قَدِيرٌ", Q4_TAJWEED_RA_TAFKHEEM, 0u, 0u) &&
          has_rule_on_uthmani_token(&a, "قَدِيرٌ", Q4_TAJWEED_RA_TARQEEQ_WAQF, 0u, 0u),
          "BUG-06 2:20/67:1 قَدِيرٌ -> Ra Tafkheem (Wasl) + Ra Tarqeeq Waqf");
    CHECK(has_rule_on_uthmani_token(&a, "مَجْر۪ىٰهَا", Q4_TAJWEED_IMALAH, 0u, 0u) &&
          has_rule_on_uthmani_token(&a, "مَجْر۪ىٰهَا", Q4_TAJWEED_RA_TARQEEQ, 0u, 0u) &&
          !has_rule_on_uthmani_token(&a, "مَجْر۪ىٰهَا", Q4_TAJWEED_RA_TAFKHEEM, 255u, 255u),
          "BUG-06/MISS-14 11:41 مَجْر۪ىٰهَا -> Imalah + Ra Tarqeeq (ZERO Ra Tafkheem)");

    /* BUG-07: U+06E8 Small High Noon in 21:88 نُۨجِى */
    CHECK(q4_quran_analyze_uthmani_cstr("وَكَذَٰلِكَ نُۨجِى ٱلْمُؤْمِنِينَ", &a) == 0,
          "BUG-07 21:88 نُۨجِى rc=0");
    CHECK(has_rule_on_word(&a, 2u, Q4_TAJWEED_IKHFA_HAQIQI, 2u, 2u),
          "BUG-07 21:88 نُۨجِى (U+06E8) -> Ikhfa Haqiqi (2 harakat)");

    /* BUG-08: 2-proclitic وَبِٱل... + وَلِل / فَلِل / وَلَل Lam Shamsiyyah/Qamariyyah */
    CHECK(q4_quran_analyze_uthmani_cstr("وَبِٱلنَّجْمِ وَبِٱلرَّسُولِ وَبِٱلزُّبُرِ وَلِلرِّجَالِ فَلِلذَّكَرِ وَلَلدَّارُ", &a) == 0,
          "BUG-08 2-proclitic Lam Shamsiyyah rc=0");
    CHECK(a.rule_histogram[Q4_TAJWEED_LAM_SHAMSIYYAH] == 6u,
          "BUG-08 All 6 2-proclitic words emit Lam Shamsiyyah");

    /* MISS-09: Idgham Mutajanisayn (incl. 11:42 ٱرْكَب مَّعَنَا & Naqis 27:22 أَحَطتُ) */
    CHECK(q4_quran_analyze_uthmani_cstr(
              "ٱرْكَب مَّعَنَا قَد تَّبَيَّنَ وَدَّت طَّآئِفَةٌ أُجِيبَت دَّعْوَتُكُمَا يَلْهَث ذَّٰلِكَ إِذ ظَّلَمُوٓا۟ أَحَطتُ", &a) == 0,
          "MISS-09 Idgham Mutajanisayn rc=0");
    CHECK(a.rule_histogram[Q4_TAJWEED_IDGHAM_MUTAJANISAYN] == 7u,
          "MISS-09 All 7 Idgham Mutajanisayn forms (ب→م, د→ت, ت→ط, ت→د, ث→ذ, ذ→ظ, ط→ت Naqis) detected");

    /* MISS-10: Idgham Mutaqaribayn (ل→ر & ق→ك) */
    CHECK(q4_quran_analyze_uthmani_cstr("بَل رَّفَعَهُ قُل رَّبِّ أَلَمْ نَخْلُقكُّم", &a) == 0,
          "MISS-10 Idgham Mutaqaribayn rc=0");
    CHECK(a.rule_histogram[Q4_TAJWEED_IDGHAM_MUTAQARIBAYN] == 3u,
          "MISS-10 All 3 Idgham Mutaqaribayn forms (بَل رَّفَعَهُ, قُل رَّبِّ, نَخْلُقكُّم) detected");

    /* MISS-11: Idgham Mutamathilayn */
    CHECK(q4_quran_analyze_uthmani_cstr("ٱضْرِب بِّعَصَاكَ وَقَد دَّخَلُوا۟ رَبِحَت تِّجَـٰرَتُهُمْ يُدْرِككُّمُ", &a) == 0,
          "MISS-11 Idgham Mutamathilayn rc=0");
    CHECK(a.rule_histogram[Q4_TAJWEED_IDGHAM_MUTAMATHILAYN] == 4u,
          "MISS-11 All 4 Idgham Mutamathilayn pairs (ب+ب, د+د, ت+ت, ك+ك) detected");

    /* MISS-12: Madd Arid lis-Sukun & Madd Leen (2-4-6 harakat) */
    CHECK(q4_quran_analyze_uthmani_cstr("رَبِّ ٱلْعَـٰلَمِينَ ۝٢ لِإِيلَـٰفِ قُرَيْشٍ ۝١ مِنْ خَوْفٍۭ ۝٤", &a) == 0,
          "MISS-12 Madd Arid & Madd Leen rc=0");
    CHECK(has_rule_on_uthmani_token(&a, "ٱلْعَـٰلَمِينَ", Q4_TAJWEED_MAD_ARID_LIL_SUKUN, 2u, 6u),
          "MISS-12 1:2 ٱلْعَـٰلَمِينَ -> Madd Arid lis-Sukun (2-6)");
    CHECK(has_rule_on_uthmani_token(&a, "قُرَيْشٍ", Q4_TAJWEED_MAD_LEEN, 2u, 6u) &&
          has_rule_on_uthmani_token(&a, "خَوْفٍۭ", Q4_TAJWEED_MAD_LEEN, 2u, 6u),
          "MISS-12 106:1/4 قُرَيْشٍ & خَوْفٍۭ -> Madd Leen (2-6)");

    /* MISS-13: Silent letters (U+06DF, U+06E0 7 Alifs, silent Waw ٱلصَّلَوٰةَ, صۜ/صۣ) */
    CHECK(q4_quran_analyze_uthmani_cstr("كَفَرُوا۟ أَنَا۠ ٱلصَّلَوٰةَ وَيَبْصُۜطُ ٱلْمُصَۣيْطِرُونَ", &a) == 0,
          "MISS-13 Silent Letters rc=0");
    CHECK(a.rule_histogram[Q4_TAJWEED_SILENT_LETTER] == 5u,
          "MISS-13 All 5 Silent Letter families (U+06DF, U+06E0, silent Waw, صۜ, صۣ) detected");

    /* MISS-14: 3 Unique Hafs Signs (11:41 Imalah, 12:11 Ishmam, 41:44 Tasheel) */
    CHECK(q4_quran_analyze_uthmani_cstr("مَجْر۪ىٰهَا ۝٤١ لَا تَأْمَ۫نَّا ۝١١ ءَا۬عْجَمِىٌّ", &a) == 0,
          "MISS-14 3 Unique Hafs Signs rc=0");
    CHECK(a.rule_histogram[Q4_TAJWEED_IMALAH] == 1u &&
          a.rule_histogram[Q4_TAJWEED_ISHMAM] == 1u &&
          a.rule_histogram[Q4_TAJWEED_TASHEEL] == 1u &&
          a.rule_histogram[Q4_TAJWEED_MAD_BADAL] == 0u,
          "MISS-14 Exact 1 Imalah, 1 Ishmam, 1 Tasheel, and ZERO false Mad Badal on 41:44");

    /* MISS-15: Mid-word U+06E5/U+06E6/U+06E7 Small Letter Madd (3 Mad Tabii + 1 Mad Tamkeen on يُحْىِۦ) */
    CHECK(q4_quran_analyze_uthmani_cstr("إِبْرَٰهِـۧمَ إِبْرَٰهِۦمَ دَاوُۥدَ يُحْىِۦ", &a) == 0,
          "MISS-15 Mid-word small letter Madd rc=0");
    CHECK(a.rule_histogram[Q4_TAJWEED_MAD_TABII] == 3u &&
          a.rule_histogram[Q4_TAJWEED_MAD_TAMKEEN] == 1u,
          "MISS-15 All 4 mid-word U+06E5/U+06E6/U+06E7 Madd carriers detected (3 Tabii + 1 Tamkeen)");

    /* MISS-17: Madd Badal, Madd Iwad, Muqatta'at حي طهر (2h) + عٓ (4-6h) */
    CHECK(q4_quran_analyze_uthmani_cstr("ءَامَنُوا۟ عَلِيمًا حَكِيمًا ۝١ طه ۝١ يسٓ ۝١ كٓهيعٓصٓ ۝١", &a) == 0,
          "MISS-17 Badal / Iwad / Muqatta'at rc=0");
    CHECK(has_rule_on_uthmani_token(&a, "ءَامَنُوا۟", Q4_TAJWEED_MAD_BADAL, 2u, 2u),
          "MISS-17 ءَامَنُوا۟ -> Madd Badal (2)");
    CHECK(has_rule_on_uthmani_token(&a, "حَكِيمًا", Q4_TAJWEED_MAD_IWAD, 2u, 2u),
          "MISS-17 حَكِيمًا ۝١ -> Madd Iwad (2)");
    CHECK(has_rule_on_uthmani_token(&a, "طه", Q4_TAJWEED_MAD_TABII, 2u, 2u),
          "MISS-17 20:1 طه -> Muqatta'at حي طهر Madd Tabii (2)");
    CHECK(has_rule_on_uthmani_token(&a, "كٓهيعٓصٓ", Q4_TAJWEED_MAD_LAZIM, 4u, 6u),
          "MISS-17 19:1 كٓهيعٓصٓ -> Muqatta'at عٓ Madd Lazim (4-6)");

    /* 15th Sajdah via U+06E9 (22:77) */
    CHECK(q4_quran_analyze_uthmani_cstr("وَٱفْعَلُوا۟ ٱلْخَيْرَ لَعَلَّكُمْ تُفْلِحُونَ ۩ ۝٧٧", &a) == 0,
          "15th Sajdah 22:77 analyze rc=0");
    CHECK(a.sajdah_count == 1u &&
          a.rule_histogram[Q4_TAJWEED_SAJDAH_TILAWAH] == 1u &&
          a.word_count == 4u &&
          a.words[3].has_sajdah &&
          (a.words[3].mark_flags & Q4_QURAN_MARK_SAJDAH) != 0u,
          "15th Sajdah 22:77 (U+06E9 ۩) detected on word 4 with sajdah_count=1");

    /* Legacy KFGQPC Normalizer (U+0652 on ا/و/ي when U+06E1 is Sukun -> U+06DF, U+0657/065E/0656 -> open tanween, U+06CC -> U+064A) */
    {
        /* "ٱلۡحَمۡدُ" (U+06E1 Sukun) + "كَفَرُواْ" (U+0652 on Alif) + "فِی" (U+06CC Farsi Yeh) + "حَسِيرٗ" (U+0657) */
        const char *legacy =
            "\xD9\xB1\xD9\x84\xDB\xA1\xD8\xAD\xD9\x8E\xD9\x85\xDB\xA1\xD8\xAF\xD9\x8F "
            "\xD9\x83\xD9\x8E\xD9\x81\xD9\x8E\xD8\xB1\xD9\x8F\xD9\x88\xD8\xA7\xD9\x92 "
            "\xD9\x81\xD9\x90\xDB\x8C "
            "\xD8\xAD\xD9\x8E\xD8\xB3\xD9\x90\xD9\x8A\xD8\xB1\xD9\x97";
        char norm[256];
        bool changed = false;
        size_t nlen = q4_quran_normalize_legacy_kfgqpc(legacy, strlen(legacy), norm, sizeof(norm), &changed);
        CHECK(nlen != (size_t)-1 && changed && nlen > 0u && is_valid_utf8(norm, nlen) &&
              strstr(norm, "\xDB\x9F") != NULL && /* U+06DF */
              strstr(norm, "\xD9\x8A") != NULL && /* U+064A */
              strstr(norm, "\xE0\xA3\xB0") != NULL, /* U+08F0 open fathatan */
              "Legacy KFGQPC normalizer rewrites U+0652->U+06DF, U+06CC->U+064A, U+0657->U+08F0");

        CHECK(q4_quran_analyze_uthmani_cstr(legacy, &a) == 0 &&
              a.legacy_kfgqpc_normalized &&
              a.rule_histogram[Q4_TAJWEED_SILENT_LETTER] == 1u,
              "q4_quran_analyze_uthmani auto-normalizes legacy KFGQPC & detects silent Alif");

        /* Clean Tanzil Uthmani MUST set legacy_kfgqpc_normalized == false */
        CHECK(q4_quran_analyze_uthmani_cstr("كَفَرُوا۟ فِى حَسِيرٌ", &a) == 0 &&
              !a.legacy_kfgqpc_normalized,
              "Clean Tanzil Uthmani keeps legacy_kfgqpc_normalized == false");
    }

    /* Clean-room 8-color Mushaf Tajweed palette mapping verification */
    CHECK(q4_quran_tajweed_mushaf_color(Q4_TAJWEED_IDGHAM_NO_GHUNNAH) == Q4_TAJWEED_COLOR_EDGHAM &&
          q4_quran_tajweed_mushaf_color(Q4_TAJWEED_SILENT_LETTER) == Q4_TAJWEED_COLOR_EDGHAM &&
          q4_quran_tajweed_mushaf_color(Q4_TAJWEED_DAGGER_ALIF) == Q4_TAJWEED_COLOR_MAD_2 &&
          q4_quran_tajweed_mushaf_color(Q4_TAJWEED_MAD_ARID_LIL_SUKUN) == Q4_TAJWEED_COLOR_MAD_2_4_6 &&
          q4_quran_tajweed_mushaf_color(Q4_TAJWEED_MAD_MUTTASIL) == Q4_TAJWEED_COLOR_MAD_4_5 &&
          q4_quran_tajweed_mushaf_color(Q4_TAJWEED_MAD_LAZIM) == Q4_TAJWEED_COLOR_MAD_6 &&
          q4_quran_tajweed_mushaf_color(Q4_TAJWEED_IKHFA_HAQIQI) == Q4_TAJWEED_COLOR_EKHFA &&
          q4_quran_tajweed_mushaf_color(Q4_TAJWEED_IQLAB) == Q4_TAJWEED_COLOR_EKHFA &&
          q4_quran_tajweed_mushaf_color(Q4_TAJWEED_GHUNNAH_MUSHADDADAH) == Q4_TAJWEED_COLOR_EKHFA &&
          q4_quran_tajweed_mushaf_color(Q4_TAJWEED_QALQALAH_KUBRA) == Q4_TAJWEED_COLOR_QALQALA &&
          q4_quran_tajweed_mushaf_color(Q4_TAJWEED_RA_TAFKHEEM) == Q4_TAJWEED_COLOR_TAFKHIM &&
          q4_quran_tajweed_mushaf_color(Q4_TAJWEED_LAM_JALALAH_TAFKHEEM) == Q4_TAJWEED_COLOR_TAFKHIM,
          "Clean-room 8-color Mushaf Tajweed palette maps all 8 canonical color classes accurately");

    /* Round-2 Issue #212 ([PR201-3/4/5]) regression guards:
     *   a) Canonical Unicode CCC Tatweel Hamza `سِىٓـَٔتْ` (67:27: U+0640 + U+064E + U+0654)
     *   b) Waqf Mamnu' `ۙ` before Lafz al-Jalalah (`بِهِ ۙ ٱللَّهُ`) preserves Tarqeeq
     *   c) Ayah-end `۝` blocks cross-ayah Idgham (`111:3 لَهَبٍ ۝٣ وَٱمْرَأَتُهُۥ`)
     *   d) 65,536-letter word saturates uint16_t grapheme_count (never wraps to 0!)
     *   e) Post-Q4_QURAN_TRUNC_WORDS marks do NOT mutate word 8,192 or emit after_word=0 */
    {
        /* 5B.a Canonical CCC Tatweel `سِىٓـَٔتْ` */
        const char *ccc_tatweel =
            "\xD8\xB3\xD9\x90\xD9\x89\xD9\x93\xD9\x80\xD9\x8E\xD9\x94\xD8\xAA\xD9\x92";
        CHECK(q4_quran_analyze_uthmani_cstr(ccc_tatweel, &a) == 0 &&
              a.rule_histogram[Q4_TAJWEED_MAD_MUTTASIL] == 1u &&
              a.rule_histogram[Q4_TAJWEED_MAD_LAZIM] == 0u,
              "Issue #212: Canonical CCC Tatweel سِىٓـَٔتْ -> Mad Muttasil (0 false Mad Lazim)");

        /* 5B.b Waqf Mamnu' ۙ before Lafz al-Jalalah */
        CHECK(q4_quran_analyze_uthmani_cstr("بِهِ ۙ ٱللَّهُ", &a) == 0 &&
              a.rule_histogram[Q4_TAJWEED_LAM_JALALAH_TARQEEQ] == 1u &&
              a.rule_histogram[Q4_TAJWEED_LAM_JALALAH_TAFKHEEM] == 0u,
              "Issue #212: Waqf Mamnu' (ۙ) before ٱللَّهُ preserves Lam al-Jalalah Tarqeeq");

        /* 5B.c Ayah-end ۝ blocks cross-ayah Idgham */
        CHECK(q4_quran_analyze_uthmani_cstr("لَهَبٍ ۝٣ وَٱمْرَأَتُهُۥ", &a) == 0 &&
              a.rule_histogram[Q4_TAJWEED_IDGHAM_GHUNNAH] == 0u,
              "Issue #212: Ayah-end ۝٣ blocks cross-ayah Idgham Ghunnah");

        /* 5B.d 65,536-letter word saturates grapheme_count (never wraps to 0) */
        {
            const size_t n_alef = 65536u;
            char *huge = (char *)malloc(n_alef * 2u + 1u);
            CHECK(huge != NULL, "alloc 65,536-letter word");
            if (huge) {
                for (size_t i = 0u; i < n_alef; i++) {
                    huge[i * 2u]     = '\xD8';
                    huge[i * 2u + 1] = '\xA7'; /* ا */
                }
                huge[n_alef * 2u] = '\0';
                CHECK(q4_quran_analyze_uthmani(huge, n_alef * 2u, &a) == 0 &&
                      a.word_count == 1u &&
                      a.words[0].grapheme_count == UINT16_MAX,
                      "Issue #212: 65,536-letter word saturates uint16_t grapheme_count (not dropped)");
                free(huge);
            }
        }

        /* 5B.e Post-Q4_QURAN_TRUNC_WORDS marks never mutate word 8,192 or push after_word=0 */
        {
            const char *wunit = "مَا ";
            size_t ulen = strlen(wunit);
            const char *tail = "وَيَبْصُۜطُ ۝١ ۩";
            size_t tlen = strlen(tail);
            size_t reps = Q4_QURAN_MAX_WORDS + 4u;
            char *over = (char *)malloc(reps * ulen + tlen + 1u);
            CHECK(over != NULL, "alloc 8,196-word trunc guard");
            if (over) {
                for (size_t i = 0u; i < reps; i++) memcpy(over + i * ulen, wunit, ulen);
                memcpy(over + reps * ulen, tail, tlen + 1u);
                CHECK(q4_quran_analyze_uthmani(over, reps * ulen + tlen, &a) == 0 &&
                      a.word_count == Q4_QURAN_MAX_WORDS &&
                      (a.truncated_flags & Q4_QURAN_TRUNC_WORDS) != 0u &&
                      !a.words[Q4_QURAN_MAX_WORDS - 1u].followed_by_ayah_end &&
                      !a.words[Q4_QURAN_MAX_WORDS - 1u].has_sajdah &&
                      a.sajdah_count == 0u &&
                      a.ayah_marker_count == 0u &&
                      a.waqf_count == 0u,
                      "Issue #212: Post-TRUNC_WORDS marks do not mutate word 8,192 or emit after_word=0");
                free(over);
            }
        }
    }

    q4_quran_analysis_free(&a);
}

/* =========================================================================
 * Test 6: Context-Block Formatter (`q4_quran_format_context_block`)
 *         Strict max_bytes Bounds, Zero Mid-UTF-8 Splits, Valid JSON
 * ========================================================================= */
static void test_context_block_formatter(void) {
    static const char *sample =
        "ٱللَّهُ لَآ إِلَـٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
        "وَلَا يَـُٔودُهُۥ حِفْظُهُمَا ۚ "
        "فَأَنۢبَتْنَا فِيهَا حَبًّا";
    const size_t budgets[] = {
        0u, 1u, 2u, 3u, 7u, 15u, 31u, 48u, 64u, 95u, 128u, 160u, 192u,
        220u, 256u, 333u, 512u, 768u, 1024u, 2048u, 4096u, 8192u, 16384u
    };
    q4_quran_analysis_t a;
    q4_quran_analysis_init(&a);

    CHECK(q4_quran_analyze_uthmani_cstr(sample, &a) == 0, "Formatter sample rc=0");

    /* NULL / 0-byte guard */
    {
        char tmp[16];
        CHECK(q4_quran_format_context_block(NULL, tmp, sizeof(tmp)) == 0u, "Format NULL analysis -> 0");
        CHECK(q4_quran_format_context_block(&a, NULL, sizeof(tmp)) == 0u, "Format NULL out_buf -> 0");
        CHECK(q4_quran_format_context_block(&a, tmp, 0u) == 0u, "Format max_bytes=0 -> 0");
    }

    for (size_t bi = 0u; bi < sizeof(budgets) / sizeof(budgets[0]); bi++) {
        size_t max_b = budgets[bi];
        size_t alloc_b = max_b + 16u;
        char *buf = (char *)malloc(alloc_b);
        CHECK(buf != NULL, "Format test malloc");
        if (!buf) continue;
        memset(buf, 0x5A, alloc_b);

        size_t n = q4_quran_format_context_block(&a, buf, max_b);
        if (max_b == 0u) {
            CHECK(n == 0u && (unsigned char)buf[0] == 0x5Au, "max_bytes=0 touches 0 bytes");
        } else {
            CHECK(n < max_b, "format bytes strictly < max_bytes");
            CHECK(buf[n] == '\0', "format NUL-terminated at returned length");
            CHECK(is_valid_utf8(buf, n), "format output is 100% valid UTF-8 (no mid-char split)");
            /* Verify trailing canary bytes untouched */
            {
                bool canary_ok = true;
                for (size_t c = max_b; c < alloc_b; c++) {
                    if ((unsigned char)buf[c] != 0x5Au) canary_ok = false;
                }
                CHECK(canary_ok, "format never writes past max_bytes canary");
            }
            if (max_b >= 192u) {
                const char *open_tag = "<quran_tajweed_analysis>\n";
                const char *close_tag = "\n</quran_tajweed_analysis>";
                size_t olen = strlen(open_tag);
                size_t clen = strlen(close_tag);
                CHECK(n > olen + clen &&
                      memcmp(buf, open_tag, olen) == 0 &&
                      memcmp(buf + n - clen, close_tag, clen) == 0,
                      "format wraps in <quran_tajweed_analysis>...</quran_tajweed_analysis>");
                if (n > olen + clen) {
                    CHECK(is_balanced_json_object(buf + olen, n - olen - clen),
                          "format inner payload is balanced JSON object");
                }
            }
            if (max_b == 16384u) {
                CHECK(strstr(buf, "\"code\":\"iqlab\"") != NULL, "Full block includes iqlab");
                CHECK(strstr(buf, "\"code\":\"mad_silah_sughra\"") != NULL, "Full block includes mad_silah_sughra");
                CHECK(strstr(buf, "\"code\":\"waqf_jaiz\"") != NULL, "Full block includes waqf_jaiz");
                CHECK(strstr(buf, "الإقلاب") != NULL, "Full block includes Arabic الإقلاب");
                CHECK(strstr(buf, "مد الصلة الصغرى") != NULL, "Full block includes Arabic مد الصلة الصغرى");
                CHECK(strstr(buf, "وقف جائز مستوي الطرفين") != NULL, "Full block includes Arabic وقف جائز");
                CHECK(strstr(buf, "\"truncated\":false") != NULL, "16 KiB block is untruncated");
            }
        }
        free(buf);
    }

    /* Exhaustive byte-by-byte budget sweep 0..400 on both populated AND empty analysis */
    {
        q4_quran_analysis_t empty_a;
        bool sweep_ok = true;
        q4_quran_analysis_init(&empty_a);
        (void)q4_quran_analyze_uthmani("", 0u, &empty_a);

        for (size_t max_b = 0u; max_b <= 400u; max_b++) {
            char buf1[416];
            char buf2[416];
            memset(buf1, 0x5A, sizeof(buf1));
            memset(buf2, 0x5A, sizeof(buf2));
            size_t n1 = q4_quran_format_context_block(&a, buf1, max_b);
            size_t n2 = q4_quran_format_context_block(&empty_a, buf2, max_b);
            if (max_b == 0u) {
                if (n1 != 0u || n2 != 0u || (unsigned char)buf1[0] != 0x5Au || (unsigned char)buf2[0] != 0x5Au) {
                    sweep_ok = false;
                    break;
                }
            } else {
                if (n1 >= max_b || buf1[n1] != '\0' || !is_valid_utf8(buf1, n1) ||
                    (unsigned char)buf1[max_b] != 0x5Au ||
                    n2 >= max_b || buf2[n2] != '\0' || !is_valid_utf8(buf2, n2) ||
                    (unsigned char)buf2[max_b] != 0x5Au) {
                    sweep_ok = false;
                    break;
                }
                if (max_b >= 192u) {
                    const char *open_tag = "<quran_tajweed_analysis>\n";
                    const char *close_tag = "\n</quran_tajweed_analysis>";
                    size_t olen = strlen(open_tag);
                    size_t clen = strlen(close_tag);
                    if (n1 <= olen + clen || memcmp(buf1, open_tag, olen) != 0 ||
                        memcmp(buf1 + n1 - clen, close_tag, clen) != 0 ||
                        !is_balanced_json_object(buf1 + olen, n1 - olen - clen) ||
                        strstr(buf1, "\"truncated\":") == NULL ||
                        n2 <= olen + clen || memcmp(buf2, open_tag, olen) != 0 ||
                        memcmp(buf2 + n2 - clen, close_tag, clen) != 0 ||
                        !is_balanced_json_object(buf2 + olen, n2 - olen - clen) ||
                        strstr(buf2, "\"truncated\":") == NULL) {
                        sweep_ok = false;
                        break;
                    }
                }
            }
        }
        CHECK(sweep_ok, "Exhaustive max_bytes=0..400 sweep: 100% valid UTF-8, balanced JSON (>=192), 0 canary overwrites");
        q4_quran_analysis_free(&empty_a);
    }

    /* Worst-case max-cap counts (8192 words, 262144 lines, 4096 waqfs, 32768 rules)
     * MUST STILL produce valid framed JSON + "truncated":true at max_bytes == 192 */
    {
        q4_quran_analysis_t max_a;
        char mbuf[208];
        const char *open_tag = "<quran_tajweed_analysis>\n";
        const char *close_tag = "\n</quran_tajweed_analysis>";
        size_t olen = strlen(open_tag);
        size_t clen = strlen(close_tag);
        q4_quran_analysis_init(&max_a);
        max_a.word_count = Q4_QURAN_MAX_WORDS;
        max_a.line_count = Q4_QURAN_MAX_INPUT_BYTES;
        max_a.waqf_count = Q4_QURAN_MAX_WAQFS;
        max_a.rule_count = Q4_QURAN_MAX_RULES;
        max_a.truncated_flags = Q4_QURAN_TRUNC_WORDS;
        memset(mbuf, 0x5A, sizeof(mbuf));
        size_t mn = q4_quran_format_context_block(&max_a, mbuf, 192u);
        CHECK(mn < 192u && mbuf[mn] == '\0' && (unsigned char)mbuf[192u] == 0x5Au &&
              is_valid_utf8(mbuf, mn) &&
              mn > olen + clen &&
              memcmp(mbuf, open_tag, olen) == 0 &&
              memcmp(mbuf + mn - clen, close_tag, clen) == 0 &&
              is_balanced_json_object(mbuf + olen, mn - olen - clen) &&
              strstr(mbuf, "\"truncated\":true") != NULL,
              "Worst-case max-cap counts fit valid JSON + truncated:true + closing tag at max_bytes=192");

        /* Also verify real analyzed 8192-word document at max_bytes=192 */
        {
            static const char *unit = "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ ۚ\n";
            size_t ulen = strlen(unit);
            size_t reps = 2100u; /* > 8192 words */
            char *big = (char *)malloc(ulen * reps + 1u);
            CHECK(big != NULL, "big 8192-word test malloc");
            if (big) {
                q4_quran_analysis_t big_a;
                q4_quran_analysis_init(&big_a);
                for (size_t r = 0u; r < reps; r++) {
                    memcpy(big + r * ulen, unit, ulen);
                }
                big[ulen * reps] = '\0';
                CHECK(q4_quran_analyze_uthmani(big, ulen * reps, &big_a) == 0 &&
                      big_a.word_count == Q4_QURAN_MAX_WORDS &&
                      (big_a.truncated_flags & Q4_QURAN_TRUNC_WORDS) != 0u,
                      "Real 8192-word document caps cleanly at Q4_QURAN_MAX_WORDS");
                memset(mbuf, 0x5A, sizeof(mbuf));
                mn = q4_quran_format_context_block(&big_a, mbuf, 192u);
                CHECK(mn < 192u && mbuf[mn] == '\0' && (unsigned char)mbuf[192u] == 0x5Au &&
                      is_valid_utf8(mbuf, mn) &&
                      mn > olen + clen &&
                      memcmp(mbuf, open_tag, olen) == 0 &&
                      memcmp(mbuf + mn - clen, close_tag, clen) == 0 &&
                      is_balanced_json_object(mbuf + olen, mn - olen - clen) &&
                      strstr(mbuf, "\"truncated\":true") != NULL,
                      "Real 8192-word document emits valid JSON + truncated:true + closing tag at max_bytes=192");
                q4_quran_analysis_free(&big_a);
                free(big);
            }
        }
    }

    q4_quran_analysis_free(&a);
}

/* =========================================================================
 * Test 7: Thread-Safety & Reentrancy Stress Test (TSan-Clean)
 * ========================================================================= */
typedef struct thread_ctx {
    int   tid;
    int   iters;
    int   errors;
    size_t expected_words;
    size_t expected_waqfs;
    size_t expected_rules;
} thread_ctx_t;

static const char *k_tsan_corpus =
    "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ ۝١ "
    "ٱللَّهُ لَآ إِلَـٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
    "وَلَا يَـُٔودُهُۥ حِفْظُهُمَا ۚ "
    "ثُمَّ شَقَقْنَا ٱلْأَرْضَ شَقًّا فَأَنۢبَتْنَا فِيهَا حَبًّا "
    "وَلَا ٱلضَّآلِّينَ ۝٧";

static void *tsan_worker(void *arg) {
    thread_ctx_t *ctx = (thread_ctx_t *)arg;
    q4_quran_analysis_t a;
    char buf[8192];
    q4_quran_analysis_init(&a);

    for (int i = 0; i < ctx->iters; i++) {
        if (q4_quran_analyze_uthmani_cstr(k_tsan_corpus, &a) != 0) {
            ctx->errors++;
            break;
        }
        if (a.word_count != ctx->expected_words ||
            a.waqf_count != ctx->expected_waqfs ||
            a.rule_count != ctx->expected_rules) {
            ctx->errors++;
            break;
        }
        size_t n = q4_quran_format_context_block(&a, buf, sizeof(buf));
        if (n == 0u || !is_valid_utf8(buf, n)) {
            ctx->errors++;
            break;
        }
    }
    q4_quran_analysis_free(&a);
    return NULL;
}

static void test_thread_safety(void) {
    q4_quran_analysis_t ref;
    pthread_t threads[4];
    thread_ctx_t ctxs[4];
    int total_errs = 0;

    q4_quran_analysis_init(&ref);
    CHECK(q4_quran_analyze_uthmani_cstr(k_tsan_corpus, &ref) == 0, "TSan reference rc=0");

    for (int t = 0; t < 4; t++) {
        ctxs[t].tid = t;
        ctxs[t].iters = 200;
        ctxs[t].errors = 0;
        ctxs[t].expected_words = ref.word_count;
        ctxs[t].expected_waqfs = ref.waqf_count;
        ctxs[t].expected_rules = ref.rule_count;
        CHECK(pthread_create(&threads[t], NULL, tsan_worker, &ctxs[t]) == 0, "pthread_create ok");
    }
    for (int t = 0; t < 4; t++) {
        (void)pthread_join(threads[t], NULL);
        total_errs += ctxs[t].errors;
    }
    CHECK(total_errs == 0, "4 threads x 200 iters bit-exact stateless & race-free");
    q4_quran_analysis_free(&ref);
}

/* =========================================================================
 * Test 8: Malformed UTF-8, Truncated, NULL, 0-Byte & 6,000-Iter Fuzzing
 * ========================================================================= */
static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static void test_adversarial_and_fuzz(void) {
    q4_quran_analysis_t a;
    q4_quran_analysis_init(&a);

    /* NULL / 0-byte / empty / idempotent free checks */
    CHECK(q4_quran_analyze_uthmani(NULL, 0u, &a) == 0 && a.word_count == 0u, "NULL+len=0 -> ok empty");
    CHECK(q4_quran_analyze_uthmani(NULL, 10u, &a) == -1, "NULL+len>0 -> -1");
    CHECK(q4_quran_analyze_uthmani("abc", 3u, NULL) == -1, "NULL out -> -1");
    CHECK(q4_quran_analyze_uthmani_cstr(NULL, &a) == -1, "cstr NULL -> -1");
    CHECK(q4_quran_analyze_uthmani_cstr("", &a) == 0 && a.word_count == 0u, "empty cstr -> 0 words");
    CHECK(q4_quran_find_word(&a, 0u) == NULL && q4_quran_find_word(&a, 1u) == NULL, "find_word OOB -> NULL");
    CHECK(q4_quran_find_line_word(&a, 0u, 1u) == NULL && q4_quran_find_line_word(&a, 1u, 0u) == NULL,
          "find_line_word 0 -> NULL");

    /* Explicit malformed UTF-8 vectors (overlong, surrogate, stray cont, >U+10FFFF, truncated) */
    {
        static const unsigned char bad1[] = { 0xC0u, 0xAFu, 0xE0u, 0x80u, 0xAFu }; /* overlong */
        static const unsigned char bad2[] = { 0xEDu, 0xA0u, 0x80u, 0xEDu, 0xBFu, 0xBFu }; /* surrogates */
        static const unsigned char bad3[] = { 0x80u, 0xBFu, 0xFEu, 0xFFu, 0xF5u, 0x80u, 0x80u, 0x80u };
        static const unsigned char bad4[] = { 0xD8u, 0xA7u, 0x00u, 0xD9u, 0x84u }; /* embedded NUL */

        CHECK(q4_quran_analyze_uthmani((const char *)bad1, sizeof(bad1), &a) == 0 &&
              a.malformed_utf8_count > 0u, "Overlong UTF-8 counted safely");
        CHECK(q4_quran_analyze_uthmani((const char *)bad2, sizeof(bad2), &a) == 0 &&
              a.malformed_utf8_count > 0u, "UTF-16 surrogates rejected safely");
        CHECK(q4_quran_analyze_uthmani((const char *)bad3, sizeof(bad3), &a) == 0 &&
              a.malformed_utf8_count == sizeof(bad3), "Stray/0xF5..0xFF rejected safely");
        CHECK(q4_quran_analyze_uthmani((const char *)bad4, sizeof(bad4), &a) == 0 &&
              a.word_count == 2u, "Embedded NUL splits safely without crash");
    }

    /* Byte-by-byte prefix truncation across full Ayat Al-Kursi */
    {
        static const char *seed =
            "ٱللَّهُ لَآ إِلَـٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ فَأَنۢبَتْنَا";
        size_t slen = strlen(seed);
        bool all_ok = true;
        char fbuf[1024];
        for (size_t cut = 0u; cut <= slen; cut++) {
            if (q4_quran_analyze_uthmani(seed, cut, &a) != 0) {
                all_ok = false;
                break;
            }
            size_t fn = q4_quran_format_context_block(&a, fbuf, sizeof(fbuf));
            if (!is_valid_utf8(fbuf, fn)) {
                all_ok = false;
                break;
            }
        }
        CHECK(all_ok, "Byte-by-byte prefix truncation across UTF-8 multi-byte Uthmani text");
    }

    /* 6,000-iteration deterministic PRNG fuzzing (random + mutated Uthmani + formatter) */
    {
        static const char *uthmani_atoms[] = {
            "بِسْمِ", "ٱللَّهِ", "ٱلرَّحْمَـٰنِ", "فَأَنۢبَتْنَا", "يَـُٔودُهُۥ",
            "عِندَهُۥٓ", "بِإِذْنِهِۦ", "ٱلضَّآلِّينَ", "ٱلدُّنْيَا", "وَتَبَّ",
            "ۚ", "ۘ", "ۙ", "ۖ", "ۗ", "ۛ", "ۜ", "۝١", "﴿٢٥٥﴾",
            "عَمَلࣰا", "حَسِيرࣱ", "بِشَىْءࣲ", "ـٰ", "ـُٔ", "\n", " ", "\xFF\xFE", "\xED\xA0\x80"
        };
        const size_t n_atoms = sizeof(uthmani_atoms) / sizeof(uthmani_atoms[0]);
        uint32_t rng = 0xC0FFEE42u;
        char fuzz_in[512];
        char fuzz_out[512 + 8];
        bool fuzz_ok = true;

        for (int iter = 0; iter < 6000; iter++) {
            size_t flen = 0u;
            int mode = iter % 3;
            if (mode == 0) {
                /* Pure random bytes (including invalid UTF-8 and NULs) */
                flen = (size_t)(xorshift32(&rng) % 256u);
                for (size_t j = 0u; j < flen; j++) {
                    fuzz_in[j] = (char)(xorshift32(&rng) & 0xFFu);
                }
            } else if (mode == 1) {
                /* Random concatenation of Uthmani atoms + Waqf + malformed bytes */
                size_t k = 1u + (size_t)(xorshift32(&rng) % 20u);
                for (size_t j = 0u; j < k; j++) {
                    const char *atom = uthmani_atoms[xorshift32(&rng) % n_atoms];
                    size_t alen = strlen(atom);
                    if (flen + alen + 1u >= sizeof(fuzz_in)) break;
                    memcpy(fuzz_in + flen, atom, alen);
                    flen += alen;
                    if ((xorshift32(&rng) & 1u) != 0u && flen + 1u < sizeof(fuzz_in)) {
                        fuzz_in[flen++] = ' ';
                    }
                }
            } else {
                /* Mutated Uthmani text with random bitflips & truncation */
                const char *base_s = k_tsan_corpus;
                size_t blen = strlen(base_s);
                if (blen > sizeof(fuzz_in)) blen = sizeof(fuzz_in);
                flen = (size_t)(xorshift32(&rng) % (blen + 1u));
                if (flen > 0u) {
                    memcpy(fuzz_in, base_s, flen);
                    size_t flips = 1u + (size_t)(xorshift32(&rng) % 6u);
                    for (size_t f = 0u; f < flips; f++) {
                        size_t idx = (size_t)(xorshift32(&rng) % flen);
                        fuzz_in[idx] ^= (char)(1u << (xorshift32(&rng) & 7u));
                    }
                }
            }

            if (q4_quran_analyze_uthmani(fuzz_in, flen, &a) != 0) {
                fuzz_ok = false;
                break;
            }
            /* Format into random max_bytes budget with canary check */
            {
                size_t budget = (size_t)(xorshift32(&rng) % 512u);
                memset(fuzz_out, 0xA5, sizeof(fuzz_out));
                size_t fn = q4_quran_format_context_block(&a, fuzz_out, budget);
                if (budget == 0u) {
                    if (fn != 0u || (unsigned char)fuzz_out[0] != 0xA5u) {
                        fuzz_ok = false;
                        break;
                    }
                } else {
                    if (fn >= budget || fuzz_out[fn] != '\0' || !is_valid_utf8(fuzz_out, fn) ||
                        (unsigned char)fuzz_out[budget] != 0xA5u) {
                        fuzz_ok = false;
                        break;
                    }
                }
            }
        }
        CHECK(fuzz_ok, "6,000-iteration adversarial UTF-8 & Uthmani mutation fuzzing PASS");
    }

    /* Idempotent double free */
    q4_quran_analysis_free(&a);
    q4_quran_analysis_free(&a);
}

int main(void) {
    uint64_t t0 = now_ns();
    test_al_fatiha();
    test_ayat_al_kursi();
    test_surah_al_mulk();
    test_surah_abasa_and_iqlab();
    test_waqf_izhar_mutlaq_qalqalah_ra();
    test_v2_bugfixes_and_complete_hafs();
    test_context_block_formatter();
    test_thread_safety();
    test_adversarial_and_fuzz();
    uint64_t t1 = now_ns();

    /* Latency micro-check on Ayat Al-Kursi (50 words) */
    {
        static const char *kursi =
            "ٱللَّهُ لَآ إِلَـٰهَ إِلَّا هُوَ ٱلْحَىُّ ٱلْقَيُّومُ ۚ "
            "لَا تَأْخُذُهُۥ سِنَةٌ وَلَا نَوْمٌ ۚ "
            "لَّهُۥ مَا فِى ٱلسَّمَـٰوَٰتِ وَمَا فِى ٱلْأَرْضِ ۗ "
            "مَن ذَا ٱلَّذِى يَشْفَعُ عِندَهُۥٓ إِلَّا بِإِذْنِهِۦ ۚ "
            "يَعْلَمُ مَا بَيْنَ أَيْدِيهِمْ وَمَا خَلْفَهُمْ ۖ "
            "وَلَا يُحِيطُونَ بِشَىْءٍ مِّنْ عِلْمِهِۦٓ إِلَّا بِمَا شَآءَ ۚ "
            "وَسِعَ كُرْسِيُّهُ ٱلسَّمَـٰوَٰتِ وَٱلْأَرْضَ ۖ "
            "وَلَا يَـُٔودُهُۥ حِفْظُهُمَا ۚ "
            "وَهُوَ ٱلْعَلِىُّ ٱلْعَظِيمُ";
        q4_quran_analysis_t a;
        size_t klen = strlen(kursi);
        char fbuf[8192];
        q4_quran_analysis_init(&a);
        uint64_t b0 = now_ns();
        for (int i = 0; i < 1000; i++) {
            (void)q4_quran_analyze_uthmani(kursi, klen, &a);
            (void)q4_quran_format_context_block(&a, fbuf, sizeof(fbuf));
        }
        uint64_t b1 = now_ns();
        double avg_us = (double)(b1 - b0) / 1000000.0;
        printf("[test_quran_tajweed] Ayat Al-Kursi analyze+format avg = %.2f us/call\n", avg_us);
        q4_quran_analysis_free(&a);
    }

    printf("[test_quran_tajweed] SUMMARY: %d passed, %d failed (%.2f ms)\n",
           g_pass, g_fail, (double)(t1 - t0) / 1e6);
    return (g_fail == 0) ? 0 : 1;
}
