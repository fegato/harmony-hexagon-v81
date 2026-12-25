/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_quran_tajweed.c - Harmony V8 100% Deterministic Pure-C11 Uthmani Quran
 *                      Tajweed, Waqf, Sajdah & Word-Index Annotator (Hafs 'an 'Asim)
 *
 * Clean-room Apache-2.0 implementation covering:
 *   1. Strict RFC 3629 UTF-8 decoder with zero-crash malformed-byte recovery,
 *      zero NFC Maddah collapse (`ا + U+0653` preserved verbatim), Farsi Yeh
 *      (U+06CC) & Word Joiner (U+2060) support, and automatic legacy KFGQPC
 *      input normalization (U+0652 on matres -> U+06DF, U+0657/065E/0656 ->
 *      U+08F0..08F2) without mutating standard Tanzil Unicode input.
 *   2. Exact Uthmani grapheme-cluster tokenizer with Tatweel disambiguation
 *      (`ـٰ` vs `ـٔ`/`ـٕ`), standalone & word-attached Waqf (all 7 marks),
 *      mid-word U+06DC seen (`وَيَبْصُۜطُ`, `بَصْۜطَةً`) vs mandatory Saktah
 *      (`75:27 مَنْۜ رَاقٍ`, `83:14 بَلْۜ رَانَ`), and all 15 Sajdahs (`۩`
 *      U+06E9 including `22:77`).
 *   3. Complete authoritative Hafs 'an 'Asim rule engine verified across all
 *      6,236 ayahs / 77,433 words:
 *        - Noon Sakinah & Tanween (incl. U+06E8 `21:88 نُۨجِى`, Saktah barriers)
 *        - Meem Sakinah & Ghunnah Mushaddadah (incl. `11:42 ٱرْكَب مَّعَنَا`)
 *        - Idgham Mutajanisayn (7 pairs), Mutaqaribayn (excl. `83:14` Saktah),
 *          and Mutamathilayn
 *        - Qalqalah (Sughra / Kubra / Akbar)
 *        - Full Madd taxonomy: Silah Sughra/Kubra, Lazim (incl. all 4 Mad al-Farq
 *          & Muqatta'at `عٓ` 4-6h), Muttasil (incl. `17:7 لِيَسُۥٓـُٔوا۟`),
 *          Munfasil (incl. Hukmi), Arid lil-Sukun, Leen, Tabi'i (mid-word ۥ/ۦ
 *          & Muqatta'at `حي طهر`), Tamkeen, Badal, Iwad, Dagger Alif (without
 *          contradictory double-emission or Iltaqa al-Sakinayn FPs)
 *        - Hamzat al-Wasl Wasl-vs-Ibtida split
 *        - Lam Shamsiyyah/Qamariyyah (0..2 proclitics, وَلِل/فَلِل/وَلَل, ءَآل,
 *          zero Muqatta'at FPs)
 *        - Lafz al-Jalalah & Waqf-aware Ra Tafkheem/Tarqeeq (incl. Imalah
 *          `11:41 مَجْر۪ىٰهَا` & all 6 classical dual-permissible words)
 *        - Silent Letters (`۟`, `۠` 7 Alifs, silent `وٰ`, `صۜ`/`صۣ`)
 *        - 3 Unique Hafs Signs (`U+06EA` Imalah, `U+06EB` Ishmam, `U+06EC` Tasheel)
 *   4. Clean-room 8-color Mushaf Tajweed palette (Light/Dark/Sepia) & bounded
 *      UTF-8-safe bilingual Arabic/JSON <quran_tajweed_analysis> formatter.
 */
#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#include "q4_quran_tajweed.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. Unicode Codepoint Constants & Classification Tables
 * ========================================================================= */

#define CP_HAMZA                0x0621u /* ء */
#define CP_ALEF_MADDA           0x0622u /* آ */
#define CP_ALEF_HAMZA_ABOVE     0x0623u /* أ */
#define CP_WAW_HAMZA            0x0624u /* ؤ */
#define CP_ALEF_HAMZA_BELOW     0x0625u /* إ */
#define CP_YEH_HAMZA            0x0626u /* ئ */
#define CP_ALEF                 0x0627u /* ا */
#define CP_BEH                  0x0628u /* ب */
#define CP_TEH_MARBUTA          0x0629u /* ة */
#define CP_TEH                  0x062Au /* ت */
#define CP_THEH                 0x062Bu /* ث */
#define CP_JEEM                 0x062Cu /* ج */
#define CP_HAH                  0x062Du /* ح */
#define CP_KHAH                 0x062Eu /* خ */
#define CP_DAL                  0x062Fu /* د */
#define CP_THAL                 0x0630u /* ذ */
#define CP_REH                  0x0631u /* ر */
#define CP_ZAIN                 0x0632u /* ز */
#define CP_SEEN                 0x0633u /* س */
#define CP_SHEEN                0x0634u /* ش */
#define CP_SAD                  0x0635u /* ص */
#define CP_DAD                  0x0636u /* ض */
#define CP_TAH                  0x0637u /* ط */
#define CP_ZAH                  0x0638u /* ظ */
#define CP_AIN                  0x0639u /* ع */
#define CP_GHAIN                0x063Au /* غ */
#define CP_TATWEEL              0x0640u /* ـ */
#define CP_FEH                  0x0641u /* ف */
#define CP_QAF                  0x0642u /* ق */
#define CP_KAF                  0x0643u /* ك */
#define CP_LAM                  0x0644u /* ل */
#define CP_MEEM                 0x0645u /* م */
#define CP_NOON                 0x0646u /* ن */
#define CP_HEH                  0x0647u /* ه */
#define CP_WAW                  0x0648u /* و */
#define CP_ALEF_MAKSURA         0x0649u /* ى */
#define CP_YEH                  0x064Au /* ي */

/* Core Harakat */
#define CP_FATHATAN             0x064Bu /* ً */
#define CP_DAMMATAN             0x064Cu /* ٌ */
#define CP_KASRATAN             0x064Du /* ٍ */
#define CP_FATHA                0x064Eu /* َ */
#define CP_DAMMA                0x064Fu /* ُ */
#define CP_KASRA                0x0650u /* ِ */
#define CP_SHADDA               0x0651u /* ّ */
#define CP_SUKUN                0x0652u /* ْ */
#define CP_MADDAH_ABOVE         0x0653u /* ٓ */
#define CP_HAMZA_ABOVE          0x0654u /* ٔ */
#define CP_HAMZA_BELOW          0x0655u /* ٕ */
#define CP_SUBSCRIPT_ALEF       0x0656u /* ٖ (legacy KFGQPC open kasratan) */
#define CP_INVERTED_DAMMA       0x0657u /* ٗ (legacy KFGQPC open fathatan) */
#define CP_FATHA_TWO_DOTS       0x065Eu /* ٞ (legacy KFGQPC open dammatan) */

/* Uthmani Specials */
#define CP_DAGGER_ALIF          0x0670u /* ٰ */
#define CP_ALIF_WASLA           0x0671u /* ٱ */
#define CP_FARSI_YEH            0x06CCu /* ی */

/* Quranic Annotation & Waqf Signs (U+06D6..U+06ED) */
#define CP_WAQF_WASL_AWLA       0x06D6u /* ۖ صلي */
#define CP_WAQF_WAQF_AWLA       0x06D7u /* ۗ قلي */
#define CP_WAQF_LAZIM           0x06D8u /* ۘ م */
#define CP_WAQF_MAMNU           0x06D9u /* ۙ لا */
#define CP_WAQF_JAIZ            0x06DAu /* ۚ ج */
#define CP_WAQF_MUANAQAH        0x06DBu /* ۛ تعانق */
#define CP_WAQF_SAKTAH          0x06DCu /* ۜ سكتة / سين صغيرة */
#define CP_END_OF_AYAH          0x06DDu /* ۝ */
#define CP_RUB_EL_HIZB          0x06DEu /* ۞ */
#define CP_ROUNDED_ZERO         0x06DFu /* ۟ */
#define CP_RECT_ZERO            0x06E0u /* ۠ */
#define CP_UTHMANI_SUKUN        0x06E1u /* ۡ */
#define CP_SMALL_HIGH_MEEM      0x06E2u /* ۢ */
#define CP_SMALL_LOW_SEEN       0x06E3u /* ۣ */
#define CP_SMALL_HIGH_MADDA     0x06E4u /* ۤ */
#define CP_SMALL_WAW            0x06E5u /* ۥ */
#define CP_SMALL_YEH            0x06E6u /* ۦ */
#define CP_SMALL_HIGH_YEH       0x06E7u /* ۧ */
#define CP_SMALL_HIGH_NOON      0x06E8u /* ۨ */
#define CP_PLACE_OF_SAJDAH      0x06E9u /* ۩ */
#define CP_IMALAH_LOW_STOP      0x06EAu /* ۪ */
#define CP_ISHMAM_HIGH_STOP     0x06EBu /* ۫ */
#define CP_TASHEEL_FILLED_STOP  0x06ECu /* ۬ */
#define CP_SMALL_LOW_MEEM       0x06EDu /* ۭ */

/* Arabic Extended-A Sequential / Open Tanween */
#define CP_OPEN_FATHATAN        0x08F0u /* ࣰ */
#define CP_OPEN_DAMMATAN        0x08F1u /* ࣱ */
#define CP_OPEN_KASRATAN        0x08F2u /* ࣲ */

/* Ornate Parentheses, Word Joiner & BOM */
#define CP_WORD_JOINER          0x2060u
#define CP_ORNATE_LPAREN        0xFD3Eu /* ﴿ */
#define CP_ORNATE_RPAREN        0xFD3Fu /* ﴾ */
#define CP_BOM                  0xFEFFu

/* Per-grapheme internal mark bitmask */
#define GM_FATHA                (1u << 0)
#define GM_DAMMA                (1u << 1)
#define GM_KASRA                (1u << 2)
#define GM_FATHATAN             (1u << 3)
#define GM_DAMMATAN             (1u << 4)
#define GM_KASRATAN             (1u << 5)
#define GM_OPEN_TANWEEN         (1u << 6)
#define GM_SHADDA               (1u << 7)
#define GM_SUKUN                (1u << 8)
#define GM_MADDAH               (1u << 9)
#define GM_DAGGER_ALIF          (1u << 10)
#define GM_HAMZA_ABOVE          (1u << 11)
#define GM_HAMZA_BELOW          (1u << 12)
#define GM_SMALL_WAW            (1u << 13)
#define GM_SMALL_YA             (1u << 14)
#define GM_IQLAB_HIGH_MEEM      (1u << 15)
#define GM_IQLAB_LOW_MEEM       (1u << 16)
#define GM_ROUNDED_ZERO         (1u << 17)
#define GM_RECT_ZERO            (1u << 18)
#define GM_OTHER_MARK           (1u << 19)
#define GM_SMALL_HIGH_NOON      (1u << 20)
#define GM_IMALAH               (1u << 21)
#define GM_ISHMAM               (1u << 22)
#define GM_TASHEEL              (1u << 23)
#define GM_SMALL_LOW_SEEN       (1u << 24)
#define GM_MIDWORD_HIGH_SEEN    (1u << 25)

#define GM_ANY_SHORT_VOWEL      (GM_FATHA | GM_DAMMA | GM_KASRA)
#define GM_ANY_TANWEEN          (GM_FATHATAN | GM_DAMMATAN | GM_KASRATAN)
#define GM_ANY_VOWEL_OR_TANWEEN (GM_ANY_SHORT_VOWEL | GM_ANY_TANWEEN | GM_DAGGER_ALIF)
#define GM_ANY_IQLAB_MEEM       (GM_IQLAB_HIGH_MEEM | GM_IQLAB_LOW_MEEM)

/* Max graphemes tracked per word during analysis (longest Quranic word <= 16) */
#define Q4_MAX_WORD_GRAPHEMES   48u

typedef struct qt_grapheme {
    uint32_t base_cp;    /* Primary base Arabic letter (or CP_HAMZA for `ـٔ`) */
    uint32_t marks;      /* GM_* bitmask */
    size_t   byte_start; /* Byte offset of grapheme start in input UTF-8 */
    size_t   byte_end;   /* Exclusive byte offset of grapheme end in input */
    bool     is_tatweel_hamza;
} qt_grapheme_t;

typedef struct qt_word_detail {
    qt_grapheme_t graphemes[Q4_MAX_WORD_GRAPHEMES];
    uint16_t      n_graphemes;
    bool          has_any_haraka;
    bool          ends_with_stop_boundary; /* End of input, ayah medallion, or Waqf != Mamnu */
    bool          has_sajdah_mark;
    size_t        sajdah_byte_start;
    size_t        sajdah_byte_end;
} qt_word_detail_t;

/* =========================================================================
 * 2. Strict RFC 3629 UTF-8 Codec Helpers
 * ========================================================================= */

static size_t qt_utf8_decode(const char *s, size_t len, size_t pos,
                             uint32_t *out_cp, bool *out_valid) {
    unsigned char b0;
    uint32_t cp;

    *out_valid = false;
    *out_cp = 0xFFFDu;
    if (pos >= len) {
        return 0u;
    }

    b0 = (unsigned char)s[pos];
    if (b0 < 0x80u) {
        *out_cp = (uint32_t)b0;
        *out_valid = true;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u) {
        unsigned char b1;
        if (pos + 2u > len) {
            return 1u;
        }
        b1 = (unsigned char)s[pos + 1u];
        if ((b1 & 0xC0u) != 0x80u) {
            return 1u;
        }
        cp = (((uint32_t)(b0 & 0x1Fu)) << 6) | (uint32_t)(b1 & 0x3Fu);
        if (cp < 0x80u) {
            return 1u; /* overlong */
        }
        *out_cp = cp;
        *out_valid = true;
        return 2u;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        unsigned char b1, b2;
        if (pos + 3u > len) {
            return 1u;
        }
        b1 = (unsigned char)s[pos + 1u];
        b2 = (unsigned char)s[pos + 2u];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) {
            return 1u;
        }
        cp = (((uint32_t)(b0 & 0x0Fu)) << 12) |
             (((uint32_t)(b1 & 0x3Fu)) << 6) |
             (uint32_t)(b2 & 0x3Fu);
        if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) {
            return 1u; /* overlong or surrogate */
        }
        *out_cp = cp;
        *out_valid = true;
        return 3u;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        unsigned char b1, b2, b3;
        if (pos + 4u > len) {
            return 1u;
        }
        b1 = (unsigned char)s[pos + 1u];
        b2 = (unsigned char)s[pos + 2u];
        b3 = (unsigned char)s[pos + 3u];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
            return 1u;
        }
        cp = (((uint32_t)(b0 & 0x07u)) << 18) |
             (((uint32_t)(b1 & 0x3Fu)) << 12) |
             (((uint32_t)(b2 & 0x3Fu)) << 6) |
             (uint32_t)(b3 & 0x3Fu);
        if (cp < 0x10000u || cp > 0x10FFFFu) {
            return 1u; /* overlong or out of Unicode range */
        }
        *out_cp = cp;
        *out_valid = true;
        return 4u;
    }
    return 1u;
}

static size_t qt_utf8_encode(uint32_t cp, char out[4]) {
    if (cp < 0x80u) {
        out[0] = (char)cp;
        return 1u;
    }
    if (cp < 0x800u) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp < 0x10000u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
        out[0] = (char)(0xE0u | (cp >> 12));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    if (cp <= 0x10FFFFu) {
        out[0] = (char)(0xF0u | (cp >> 18));
        out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (char)(0x80u | (cp & 0x3Fu));
        return 4u;
    }
    return 0u;
}

/* =========================================================================
 * 3. Arabic & Uthmani Codepoint Predicates + Legacy KFGQPC Detector
 * ========================================================================= */

static bool qt_is_yeh_like(uint32_t cp) {
    return (cp == CP_YEH || cp == CP_ALEF_MAKSURA || cp == CP_FARSI_YEH);
}

static bool qt_is_matres_lectionis(uint32_t cp) {
    return (cp == CP_ALEF || cp == CP_WAW || qt_is_yeh_like(cp));
}

static q4_quran_waqf_type_t qt_waqf_from_cp(uint32_t cp) {
    switch (cp) {
        case CP_WAQF_WASL_AWLA: return Q4_WAQF_WASL_AWLA;
        case CP_WAQF_WAQF_AWLA: return Q4_WAQF_WAQF_AWLA;
        case CP_WAQF_LAZIM:     return Q4_WAQF_LAZIM;
        case CP_WAQF_MAMNU:     return Q4_WAQF_MAMNU;
        case CP_WAQF_JAIZ:      return Q4_WAQF_JAIZ;
        case CP_WAQF_MUANAQAH:  return Q4_WAQF_MUANAQAH;
        case CP_WAQF_SAKTAH:    return Q4_WAQF_SAKTAH_SEEN;
        default:                return Q4_WAQF_NONE;
    }
}

static bool qt_is_whitespace(uint32_t cp) {
    return (cp == 0x20u || cp == 0x09u || cp == 0x0Au || cp == 0x0Bu ||
            cp == 0x0Cu || cp == 0x0Du || cp == 0x00A0u ||
            (cp >= 0x2000u && cp <= 0x200Bu) || cp == CP_BOM);
}

static bool qt_is_digit(uint32_t cp) {
    return ((cp >= 0x0030u && cp <= 0x0039u) ||
            (cp >= 0x0660u && cp <= 0x0669u) ||
            (cp >= 0x06F0u && cp <= 0x06F9u));
}

static bool qt_is_ayah_structural(uint32_t cp) {
    return (cp == CP_END_OF_AYAH || cp == CP_RUB_EL_HIZB ||
            cp == CP_ORNATE_LPAREN || cp == CP_ORNATE_RPAREN);
}

static bool qt_is_combining_or_uthmani_mark(uint32_t cp) {
    if (cp >= 0x064Bu && cp <= 0x065Fu) return true;
    if (cp == CP_DAGGER_ALIF) return true;
    if (cp >= 0x06DFu && cp <= 0x06EDu && cp != CP_PLACE_OF_SAJDAH) return true;
    if (cp >= 0x0610u && cp <= 0x061Au) return true;
    if (cp >= 0x0898u && cp <= 0x089Fu) return true;
    if (cp >= 0x08CAu && cp <= 0x08FFu) return true;
    return false;
}

static bool qt_is_arabic_base_letter(uint32_t cp) {
    if (cp == CP_TATWEEL || cp == CP_PLACE_OF_SAJDAH ||
        qt_waqf_from_cp(cp) != Q4_WAQF_NONE ||
        qt_is_combining_or_uthmani_mark(cp) || qt_is_ayah_structural(cp)) {
        return false;
    }
    return ((cp >= 0x0621u && cp <= 0x063Au) ||
            (cp >= 0x0641u && cp <= 0x064Au) ||
            (cp == CP_ALIF_WASLA) ||
            (cp >= 0x0672u && cp <= 0x06D3u) ||
            (cp >= 0x0870u && cp <= 0x088Eu));
}

/* Detect KFGQPC v1 legacy font encoding (e.g., quran.ar.uthmani.v2.db arabic_text):
 *   - Uses U+065E (Arabic Fatha with Two Dots) for Open Dammatan (U+08F1)
 *   - Uses U+06E1 for real Sukuns while placing U+0652 strictly on ا/و/ي as
 *     silent Rounded Zero (U+06DF), and/or U+0657/U+0656 for Open Fathatan/Kasratan.
 * Strictly returns false on all standard Tanzil Uthmani and Nuqta OCR texts. */
static bool qt_detect_legacy_kfgqpc(const char *text, size_t len) {
    size_t pos = 0u;
    uint32_t last_base = 0u;
    uint32_t u06e1_cnt = 0u;
    uint32_t u06df_cnt = 0u;
    uint32_t u0652_matres = 0u;
    uint32_t u0652_other = 0u;
    uint32_t u0656_cnt = 0u;
    uint32_t u0657_cnt = 0u;
    uint32_t u065e_cnt = 0u;

    while (pos < len) {
        uint32_t cp = 0u;
        bool ok = false;
        size_t adv = qt_utf8_decode(text, len, pos, &cp, &ok);
        if (adv == 0u) break;
        pos += adv;
        if (!ok) { last_base = 0u; continue; }

        if (qt_is_arabic_base_letter(cp)) {
            last_base = cp;
        } else if (cp == CP_UTHMANI_SUKUN) {
            u06e1_cnt++;
        } else if (cp == CP_ROUNDED_ZERO) {
            u06df_cnt++;
        } else if (cp == CP_SUKUN) {
            if (qt_is_matres_lectionis(last_base)) u0652_matres++;
            else u0652_other++;
        } else if (cp == CP_SUBSCRIPT_ALEF) {
            u0656_cnt++;
        } else if (cp == CP_INVERTED_DAMMA) {
            u0657_cnt++;
        } else if (cp == CP_FATHA_TWO_DOTS) {
            u065e_cnt++;
        } else if (qt_is_whitespace(cp)) {
            last_base = 0u;
        }
    }

    if (u065e_cnt > 0u) return true;
    if (u06e1_cnt > 0u && u06df_cnt == 0u) {
        if ((u0652_matres > 0u && u0652_other == 0u) || u0656_cnt > 0u || u0657_cnt > 0u) {
            return true;
        }
    }
    return false;
}

static uint32_t qt_mark_bit_for_cp(uint32_t cp, uint32_t base_cp, bool legacy_kfgqpc) {
    if (legacy_kfgqpc) {
        if (cp == CP_SUKUN && qt_is_matres_lectionis(base_cp)) {
            return GM_ROUNDED_ZERO;
        }
        if (cp == CP_INVERTED_DAMMA) {
            return GM_FATHATAN | GM_OPEN_TANWEEN;
        }
        if (cp == CP_FATHA_TWO_DOTS) {
            return GM_DAMMATAN | GM_OPEN_TANWEEN;
        }
        if (cp == CP_SUBSCRIPT_ALEF) {
            return GM_KASRATAN | GM_OPEN_TANWEEN;
        }
    }
    switch (cp) {
        case CP_FATHA:              return GM_FATHA;
        case CP_DAMMA:              return GM_DAMMA;
        case CP_INVERTED_DAMMA:     return GM_DAMMA;
        case CP_KASRA:              return GM_KASRA;
        case CP_SUBSCRIPT_ALEF:     return GM_KASRA;
        case CP_FATHATAN:           return GM_FATHATAN;
        case CP_DAMMATAN:           return GM_DAMMATAN;
        case CP_KASRATAN:           return GM_KASRATAN;
        case CP_OPEN_FATHATAN:      return GM_FATHATAN | GM_OPEN_TANWEEN;
        case CP_OPEN_DAMMATAN:      return GM_DAMMATAN | GM_OPEN_TANWEEN;
        case CP_OPEN_KASRATAN:      return GM_KASRATAN | GM_OPEN_TANWEEN;
        case CP_SHADDA:             return GM_SHADDA;
        case CP_SUKUN:
        case CP_UTHMANI_SUKUN:      return GM_SUKUN;
        case CP_MADDAH_ABOVE:
        case CP_SMALL_HIGH_MADDA:   return GM_MADDAH;
        case CP_DAGGER_ALIF:        return GM_DAGGER_ALIF;
        case CP_HAMZA_ABOVE:        return GM_HAMZA_ABOVE;
        case CP_HAMZA_BELOW:        return GM_HAMZA_BELOW;
        case CP_SMALL_WAW:          return GM_SMALL_WAW;
        case CP_SMALL_YEH:
        case CP_SMALL_HIGH_YEH:     return GM_SMALL_YA;
        case CP_SMALL_HIGH_MEEM:    return GM_IQLAB_HIGH_MEEM;
        case CP_SMALL_LOW_MEEM:     return GM_IQLAB_LOW_MEEM;
        case CP_ROUNDED_ZERO:       return GM_ROUNDED_ZERO;
        case CP_RECT_ZERO:          return GM_RECT_ZERO;
        case CP_SMALL_HIGH_NOON:    return GM_SMALL_HIGH_NOON;
        case CP_IMALAH_LOW_STOP:    return GM_IMALAH;
        case CP_ISHMAM_HIGH_STOP:   return GM_ISHMAM;
        case CP_TASHEEL_FILLED_STOP:return GM_TASHEEL;
        case CP_SMALL_LOW_SEEN:     return GM_SMALL_LOW_SEEN;
        default:                    return GM_OTHER_MARK;
    }
}

static uint32_t qt_word_mark_flag_for_cp(uint32_t cp, uint32_t base_cp, bool legacy_kfgqpc) {
    uint32_t f = Q4_QURAN_MARK_NONE;
    if (legacy_kfgqpc) {
        if (cp == CP_SUKUN && qt_is_matres_lectionis(base_cp)) {
            return Q4_QURAN_MARK_ROUNDED_ZERO | Q4_QURAN_MARK_LEGACY_KFGQPC;
        }
        if (cp == CP_INVERTED_DAMMA || cp == CP_FATHA_TWO_DOTS || cp == CP_SUBSCRIPT_ALEF) {
            return Q4_QURAN_MARK_TANWEEN | Q4_QURAN_MARK_OPEN_TANWEEN |
                   Q4_QURAN_MARK_HARAKAT | Q4_QURAN_MARK_LEGACY_KFGQPC;
        }
    }
    if (cp >= 0x064Bu && cp <= 0x065Fu) f |= Q4_QURAN_MARK_HARAKAT;
    switch (cp) {
        case CP_FATHATAN:
        case CP_DAMMATAN:
        case CP_KASRATAN:
            f |= Q4_QURAN_MARK_TANWEEN;
            break;
        case CP_OPEN_FATHATAN:
        case CP_OPEN_DAMMATAN:
        case CP_OPEN_KASRATAN:
            f |= Q4_QURAN_MARK_TANWEEN | Q4_QURAN_MARK_OPEN_TANWEEN | Q4_QURAN_MARK_HARAKAT;
            break;
        case CP_SHADDA:
            f |= Q4_QURAN_MARK_SHADDA;
            break;
        case CP_SUKUN:
        case CP_UTHMANI_SUKUN:
            f |= Q4_QURAN_MARK_SUKUN;
            break;
        case CP_MADDAH_ABOVE:
        case CP_SMALL_HIGH_MADDA:
            f |= Q4_QURAN_MARK_MADDAH;
            break;
        case CP_DAGGER_ALIF:
            f |= Q4_QURAN_MARK_DAGGER_ALIF;
            break;
        case CP_SMALL_WAW:
            f |= Q4_QURAN_MARK_SMALL_WAW;
            break;
        case CP_SMALL_YEH:
        case CP_SMALL_HIGH_YEH:
            f |= Q4_QURAN_MARK_SMALL_YA;
            break;
        case CP_SMALL_HIGH_MEEM:
        case CP_SMALL_LOW_MEEM:
            f |= Q4_QURAN_MARK_IQLAB_MEEM;
            break;
        case CP_ROUNDED_ZERO:
            f |= Q4_QURAN_MARK_ROUNDED_ZERO;
            break;
        case CP_RECT_ZERO:
            f |= Q4_QURAN_MARK_RECT_ZERO;
            break;
        case CP_SMALL_HIGH_NOON:
            f |= Q4_QURAN_MARK_SMALL_HIGH_NOON;
            break;
        case CP_IMALAH_LOW_STOP:
        case CP_ISHMAM_HIGH_STOP:
        case CP_TASHEEL_FILLED_STOP:
        case CP_SMALL_LOW_SEEN:
            f |= Q4_QURAN_MARK_HAFS_SPECIAL;
            break;
        default:
            break;
    }
    return f;
}

size_t q4_quran_normalize_legacy_kfgqpc(const char *utf8_in,
                                        size_t utf8_in_len,
                                        char *utf8_out,
                                        size_t out_cap,
                                        bool *out_modified) {
    bool is_legacy;
    bool modified = false;
    size_t pos = 0u;
    size_t written = 0u;
    uint32_t last_base = 0u;

    if (out_modified) *out_modified = false;
    if (!utf8_out || out_cap == 0u) return (size_t)-1;
    if (!utf8_in && utf8_in_len > 0u) return (size_t)-1;

    utf8_out[0] = '\0';
    if (utf8_in_len == 0u) return 0u;

    is_legacy = qt_detect_legacy_kfgqpc(utf8_in, utf8_in_len);

    while (pos < utf8_in_len) {
        uint32_t cp = 0u;
        bool ok = false;
        size_t adv = qt_utf8_decode(utf8_in, utf8_in_len, pos, &cp, &ok);
        if (adv == 0u) break;

        if (!ok) {
            if (written + adv <= out_cap - 1u) {
                memcpy(utf8_out + written, utf8_in + pos, adv);
                written += adv;
            }
            last_base = 0u;
            pos += adv;
            continue;
        }

        uint32_t out_cp = cp;
        if (qt_is_arabic_base_letter(cp)) {
            if (cp == CP_FARSI_YEH) {
                out_cp = CP_YEH;
                modified = true;
            }
            last_base = out_cp;
        } else if (is_legacy) {
            if (cp == CP_SUKUN && qt_is_matres_lectionis(last_base)) {
                out_cp = CP_ROUNDED_ZERO;
                modified = true;
            } else if (cp == CP_INVERTED_DAMMA) {
                out_cp = CP_OPEN_FATHATAN;
                modified = true;
            } else if (cp == CP_FATHA_TWO_DOTS) {
                out_cp = CP_OPEN_DAMMATAN;
                modified = true;
            } else if (cp == CP_SUBSCRIPT_ALEF) {
                out_cp = CP_OPEN_KASRATAN;
                modified = true;
            } else if (qt_is_whitespace(cp)) {
                last_base = 0u;
            }
        } else if (qt_is_whitespace(cp)) {
            last_base = 0u;
        }

        if (out_cp == cp) {
            if (written + adv > out_cap - 1u) break;
            memcpy(utf8_out + written, utf8_in + pos, adv);
            written += adv;
        } else {
            char enc[4];
            size_t en = qt_utf8_encode(out_cp, enc);
            if (written + en > out_cap - 1u) break;
            memcpy(utf8_out + written, enc, en);
            written += en;
        }
        pos += adv;
    }

    utf8_out[written] = '\0';
    if (out_modified) *out_modified = modified;
    return written;
}

/* =========================================================================
 * 4. Hafs 'an 'Asim Letter Classifiers
 * ========================================================================= */

static bool qt_is_hamza_qat_grapheme(const qt_grapheme_t *g) {
    if (!g) return false;
    switch (g->base_cp) {
        case CP_HAMZA:
        case CP_ALEF_MADDA:
        case CP_ALEF_HAMZA_ABOVE:
        case CP_WAW_HAMZA:
        case CP_ALEF_HAMZA_BELOW:
        case CP_YEH_HAMZA:
            return true;
        case CP_ALEF:
        case CP_WAW:
        case CP_YEH:
        case CP_ALEF_MAKSURA:
        case CP_FARSI_YEH:
            return (g->marks & (GM_HAMZA_ABOVE | GM_HAMZA_BELOW)) != 0u;
        default:
            return false;
    }
}

static bool qt_is_izhar_halqi_grapheme(const qt_grapheme_t *g) {
    if (!g) return false;
    if (qt_is_hamza_qat_grapheme(g)) return true;
    switch (g->base_cp) {
        case CP_HEH:
        case CP_AIN:
        case CP_HAH:
        case CP_GHAIN:
        case CP_KHAH:
            return true;
        default:
            return false;
    }
}

static bool qt_is_idgham_ghunnah_letter(uint32_t cp) {
    return (qt_is_yeh_like(cp) || cp == CP_NOON || cp == CP_MEEM || cp == CP_WAW);
}

static bool qt_is_idgham_no_ghunnah_letter(uint32_t cp) {
    return (cp == CP_LAM || cp == CP_REH);
}

static bool qt_is_ikhfa_haqiqi_letter(uint32_t cp) {
    switch (cp) {
        case CP_SAD:
        case CP_THAL:
        case CP_THEH:
        case CP_KAF:
        case CP_JEEM:
        case CP_SHEEN:
        case CP_QAF:
        case CP_SEEN:
        case CP_DAL:
        case CP_TAH:
        case CP_ZAIN:
        case CP_FEH:
        case CP_TEH:
        case CP_DAD:
        case CP_ZAH:
            return true;
        default:
            return false;
    }
}

static bool qt_is_qalqalah_letter(uint32_t cp) {
    return (cp == CP_QAF || cp == CP_TAH || cp == CP_BEH ||
            cp == CP_JEEM || cp == CP_DAL);
}

static bool qt_is_sun_letter(uint32_t cp) {
    switch (cp) {
        case CP_TEH:
        case CP_THEH:
        case CP_DAL:
        case CP_THAL:
        case CP_REH:
        case CP_ZAIN:
        case CP_SEEN:
        case CP_SHEEN:
        case CP_SAD:
        case CP_DAD:
        case CP_TAH:
        case CP_ZAH:
        case CP_LAM:
        case CP_NOON:
            return true;
        default:
            return false;
    }
}

static bool qt_is_moon_letter(const qt_grapheme_t *g) {
    if (!g) return false;
    if (qt_is_hamza_qat_grapheme(g)) return true;
    switch (g->base_cp) {
        case CP_ALEF:
        case CP_BEH:
        case CP_GHAIN:
        case CP_HAH:
        case CP_JEEM:
        case CP_KAF:
        case CP_WAW:
        case CP_KHAH:
        case CP_FEH:
        case CP_AIN:
        case CP_QAF:
        case CP_YEH:
        case CP_ALEF_MAKSURA:
        case CP_FARSI_YEH:
        case CP_MEEM:
        case CP_HEH:
            return true;
        default:
            return false;
    }
}

static bool qt_is_istila_letter(uint32_t cp) {
    return (cp == CP_KHAH || cp == CP_SAD || cp == CP_DAD ||
            cp == CP_GHAIN || cp == CP_TAH || cp == CP_QAF || cp == CP_ZAH);
}

/* BUG-02 FIX: Include GM_SMALL_WAW | GM_SMALL_YA as Madd carriers (fixes 17:7 لِيَسُۥٓـُٔوا۟!) */
static bool qt_is_madd_carrier(const qt_grapheme_t *g) {
    if (!g) return false;
    if (g->base_cp == CP_ALEF || g->base_cp == CP_ALEF_MADDA ||
        g->base_cp == CP_WAW || qt_is_yeh_like(g->base_cp)) {
        return true;
    }
    return (g->marks & (GM_DAGGER_ALIF | GM_SMALL_WAW | GM_SMALL_YA)) != 0u;
}

static bool qt_is_harfi_muqattaat_letter(uint32_t cp) {
    /* كم عسل نقص (8 long-madd Muqatta'at letters; ع is 4-6h, others 6h) */
    return (cp == CP_KAF || cp == CP_MEEM || cp == CP_AIN || cp == CP_SEEN ||
            cp == CP_LAM || cp == CP_NOON || cp == CP_QAF || cp == CP_SAD);
}

static bool qt_is_hayy_tahr_letter(uint32_t cp) {
    /* حي طهر (5 two-harakat Muqatta'at letters: ح ي ط ه ر) */
    return (cp == CP_HAH || qt_is_yeh_like(cp) || cp == CP_TAH ||
            cp == CP_HEH || cp == CP_REH);
}

/* Check if word is a Muqatta'at disconnected-letter opening (`الٓمٓ`, `حمٓ`, `يسٓ`, `طه`, etc.) */
static bool qt_is_muqattaat_word(const qt_word_detail_t *wd) {
    if (!wd || wd->n_graphemes == 0u || wd->has_any_haraka) return false;
    for (uint16_t i = 0u; i < wd->n_graphemes; i++) {
        if ((wd->graphemes[i].marks & GM_MADDAH) != 0u) return true;
    }
    /* Exact 2-letter Muqatta'at without Maddah: `طه` (20:1) */
    if (wd->n_graphemes == 2u &&
        wd->graphemes[0].base_cp == CP_TAH &&
        wd->graphemes[1].base_cp == CP_HEH) {
        return true;
    }
    return false;
}

/* Check whether grapheme `gi` in `wd` is a natural homorganic Madd letter (no vowel/sukun/shadda) */
static bool qt_is_natural_madd_grapheme(const qt_word_detail_t *wd, size_t gi) {
    if (!wd || gi == 0u || gi >= wd->n_graphemes) return false;
    const qt_grapheme_t *g = &wd->graphemes[gi];
    const qt_grapheme_t *pg = &wd->graphemes[gi - 1u];
    if ((g->marks & (GM_ANY_VOWEL_OR_TANWEEN | GM_SHADDA | GM_SUKUN |
                     GM_HAMZA_ABOVE | GM_HAMZA_BELOW |
                     GM_ROUNDED_ZERO | GM_RECT_ZERO | GM_MADDAH |
                     GM_IMALAH | GM_ISHMAM | GM_TASHEEL)) != 0u) {
        return false;
    }
    if (g->base_cp == CP_ALEF &&
        (pg->marks & GM_FATHA) != 0u &&
        (pg->marks & GM_ANY_TANWEEN) == 0u) {
        return true;
    }
    if (g->base_cp == CP_WAW &&
        (pg->marks & GM_DAMMA) != 0u &&
        (pg->marks & GM_ANY_TANWEEN) == 0u) {
        return true;
    }
    if (qt_is_yeh_like(g->base_cp) &&
        (pg->marks & GM_KASRA) != 0u &&
        (pg->marks & GM_ANY_TANWEEN) == 0u) {
        return true;
    }
    return false;
}

/* =========================================================================
 * 5. Safe Dynamic Array Helpers (Checked Multiplication, Zero Leaks)
 * ========================================================================= */

static bool qt_ensure_word_cap(q4_quran_analysis_t *a, size_t need) {
    size_t new_cap;
    q4_quran_word_t *nw;
    if (need <= a->word_cap) return true;
    if (need > Q4_QURAN_MAX_WORDS) return false;
    new_cap = a->word_cap ? a->word_cap : 32u;
    while (new_cap < need) {
        if (new_cap >= Q4_QURAN_MAX_WORDS / 2u) {
            new_cap = Q4_QURAN_MAX_WORDS;
            break;
        }
        new_cap *= 2u;
    }
    if (new_cap > SIZE_MAX / sizeof(q4_quran_word_t)) return false;
    nw = (q4_quran_word_t *)realloc(a->words, new_cap * sizeof(q4_quran_word_t));
    if (!nw) return false;
    a->words = nw;
    a->word_cap = new_cap;
    return true;
}

static bool qt_ensure_waqf_cap(q4_quran_analysis_t *a, size_t need) {
    size_t new_cap;
    q4_quran_waqf_event_t *nw;
    if (need <= a->waqf_cap) return true;
    if (need > Q4_QURAN_MAX_WAQFS) return false;
    new_cap = a->waqf_cap ? a->waqf_cap : 16u;
    while (new_cap < need) {
        if (new_cap >= Q4_QURAN_MAX_WAQFS / 2u) {
            new_cap = Q4_QURAN_MAX_WAQFS;
            break;
        }
        new_cap *= 2u;
    }
    if (new_cap > SIZE_MAX / sizeof(q4_quran_waqf_event_t)) return false;
    nw = (q4_quran_waqf_event_t *)realloc(a->waqfs, new_cap * sizeof(q4_quran_waqf_event_t));
    if (!nw) return false;
    a->waqfs = nw;
    a->waqf_cap = new_cap;
    return true;
}

static bool qt_ensure_rule_cap(q4_quran_analysis_t *a, size_t need) {
    size_t new_cap;
    q4_quran_tajweed_event_t *nr;
    if (need <= a->rule_cap) return true;
    if (need > Q4_QURAN_MAX_RULES) return false;
    new_cap = a->rule_cap ? a->rule_cap : 64u;
    while (new_cap < need) {
        if (new_cap >= Q4_QURAN_MAX_RULES / 2u) {
            new_cap = Q4_QURAN_MAX_RULES;
            break;
        }
        new_cap *= 2u;
    }
    if (new_cap > SIZE_MAX / sizeof(q4_quran_tajweed_event_t)) return false;
    nr = (q4_quran_tajweed_event_t *)realloc(a->rules, new_cap * sizeof(q4_quran_tajweed_event_t));
    if (!nr) return false;
    a->rules = nr;
    a->rule_cap = new_cap;
    return true;
}

static bool qt_push_waqf(q4_quran_analysis_t *a,
                         q4_quran_waqf_type_t type,
                         uint32_t cp,
                         uint32_t after_word_index,
                         uint32_t line_index,
                         size_t byte_offset,
                         bool is_midword,
                         uint32_t *muanaqah_open_pair) {
    q4_quran_waqf_event_t *ev;
    if (a->waqf_count >= Q4_QURAN_MAX_WAQFS) {
        a->truncated_flags |= Q4_QURAN_TRUNC_WAQFS;
        return true;
    }
    if (!qt_ensure_waqf_cap(a, a->waqf_count + 1u)) {
        return false;
    }
    ev = &a->waqfs[a->waqf_count++];
    ev->type = type;
    ev->codepoint = cp;
    ev->after_word_index = after_word_index;
    ev->line_index = line_index;
    ev->byte_offset = byte_offset;
    ev->muanaqah_pair_id = 0u;
    if (type == Q4_WAQF_MUANAQAH) {
        if (*muanaqah_open_pair == 0u) {
            uint32_t next_id = (a->waqf_histogram[Q4_WAQF_MUANAQAH] / 2u) + 1u;
            ev->muanaqah_pair_id = next_id;
            *muanaqah_open_pair = next_id;
        } else {
            ev->muanaqah_pair_id = *muanaqah_open_pair;
            *muanaqah_open_pair = 0u;
        }
    }
    if ((unsigned)type < (unsigned)Q4_WAQF_TYPE_COUNT) {
        a->waqf_histogram[type]++;
    }
    if (!is_midword && after_word_index > 0u && after_word_index <= a->word_count) {
        q4_quran_word_t *w = &a->words[after_word_index - 1u];
        if (w->trailing_waqf == Q4_WAQF_NONE) {
            w->trailing_waqf = type;
        }
        w->mark_flags |= Q4_QURAN_MARK_WAQF;
    }
    return true;
}

static bool qt_push_rule(q4_quran_analysis_t *a,
                         q4_tajweed_rule_type_t rule,
                         uint32_t word_index,
                         uint32_t next_word_index,
                         uint32_t line_index,
                         uint16_t grapheme_index,
                         uint8_t harakat_min,
                         uint8_t harakat_max,
                         uint32_t trigger_cp,
                         uint32_t context_cp,
                         size_t byte_start,
                         size_t byte_end,
                         bool is_cross_word,
                         bool crosses_optional_waqf) {
    q4_quran_tajweed_event_t *ev;
    if (a->rule_count >= Q4_QURAN_MAX_RULES) {
        a->truncated_flags |= Q4_QURAN_TRUNC_RULES;
        return true;
    }
    if (!qt_ensure_rule_cap(a, a->rule_count + 1u)) {
        return false;
    }
    ev = &a->rules[a->rule_count++];
    ev->rule = rule;
    ev->word_index = word_index;
    ev->next_word_index = next_word_index;
    ev->line_index = line_index;
    ev->grapheme_index = grapheme_index;
    ev->harakat_min = harakat_min;
    ev->harakat_max = harakat_max;
    ev->trigger_cp = trigger_cp;
    ev->context_cp = context_cp;
    ev->byte_start = byte_start;
    ev->byte_end = byte_end;
    ev->is_cross_word = is_cross_word;
    ev->crosses_optional_waqf = crosses_optional_waqf;
    if ((unsigned)rule < (unsigned)Q4_TAJWEED_RULE_COUNT) {
        a->rule_histogram[rule]++;
    }
    return true;
}

static void qt_append_utf8_clamped(char *dst, uint16_t *dst_len, size_t cap,
                                   const char *src, size_t n) {
    if (n == 0u || cap <= 1u) return;
    if ((size_t)(*dst_len) + n <= cap - 1u) {
        memcpy(dst + *dst_len, src, n);
        *dst_len = (uint16_t)(*dst_len + n);
        dst[*dst_len] = '\0';
    }
}

/* =========================================================================
 * 6. Stage 1: Exact UTF-8 Uthmani Grapheme & Word Tokenizer
 * ========================================================================= */

typedef struct qt_detail_vec {
    qt_word_detail_t *items;
    size_t            count;
    size_t            cap;
} qt_detail_vec_t;

static bool qt_detail_vec_push(qt_detail_vec_t *v, const qt_word_detail_t *item) {
    if (v->count >= v->cap) {
        size_t new_cap = v->cap ? (v->cap * 2u) : 32u;
        qt_word_detail_t *ni;
        if (new_cap > Q4_QURAN_MAX_WORDS) new_cap = Q4_QURAN_MAX_WORDS;
        if (v->count >= new_cap) return false;
        if (new_cap > SIZE_MAX / sizeof(qt_word_detail_t)) return false;
        ni = (qt_word_detail_t *)realloc(v->items, new_cap * sizeof(qt_word_detail_t));
        if (!ni) return false;
        v->items = ni;
        v->cap = new_cap;
    }
    v->items[v->count++] = *item;
    return true;
}

static bool qt_finalize_word(q4_quran_analysis_t *a,
                             qt_detail_vec_t *details,
                             q4_quran_word_t *cur_w,
                             qt_word_detail_t *cur_d,
                             bool *in_word,
                             uint32_t *word_in_line) {
    if (!(*in_word)) return true;
    *in_word = false;
    if (cur_w->grapheme_count == 0u) {
        return true;
    }
    if (a->word_count >= Q4_QURAN_MAX_WORDS) {
        a->truncated_flags |= Q4_QURAN_TRUNC_WORDS;
        return true;
    }
    if (!qt_ensure_word_cap(a, a->word_count + 1u)) {
        return false;
    }
    (*word_in_line)++;
    cur_w->word_index = (uint32_t)(a->word_count + 1u);
    cur_w->word_in_line = *word_in_line;
    cur_w->uthmani[cur_w->uthmani_len] = '\0';
    cur_w->base[cur_w->base_len] = '\0';
    a->words[a->word_count++] = *cur_w;
    if (!qt_detail_vec_push(details, cur_d)) {
        a->word_count--;
        return false;
    }
    return true;
}

static int qt_tokenize_uthmani(const char *text, size_t len,
                               q4_quran_analysis_t *a,
                               qt_detail_vec_t *details) {
    size_t pos = 0u;
    uint32_t line_index = 1u;
    uint32_t word_in_line = 0u;
    uint32_t muanaqah_open_pair = 0u;
    bool in_word = false;
    bool legacy_kfgqpc = false;
    q4_quran_word_t cur_w;
    qt_word_detail_t cur_d;

    memset(&cur_w, 0, sizeof(cur_w));
    memset(&cur_d, 0, sizeof(cur_d));

    if (len > Q4_QURAN_MAX_INPUT_BYTES) {
        len = Q4_QURAN_MAX_INPUT_BYTES;
        a->truncated_flags |= Q4_QURAN_TRUNC_INPUT_BYTES;
        while (len > 0u && (((unsigned char)text[len - 1u]) & 0xC0u) == 0x80u) {
            len--;
        }
        if (len > 0u) {
            uint32_t tmp_cp = 0u;
            bool tmp_ok = false;
            size_t adv = qt_utf8_decode(text, len, len - 1u, &tmp_cp, &tmp_ok);
            if (!tmp_ok && adv == 1u && ((unsigned char)text[len - 1u]) >= 0xC0u) {
                len--;
            }
        }
    }

    legacy_kfgqpc = qt_detect_legacy_kfgqpc(text, len);
    a->legacy_kfgqpc_normalized = legacy_kfgqpc;

    while (pos < len) {
        uint32_t cp = 0u;
        bool valid = false;
        size_t adv = qt_utf8_decode(text, len, pos, &cp, &valid);
        if (adv == 0u) break;

        if (!valid) {
            a->malformed_utf8_count++;
            if (!qt_finalize_word(a, details, &cur_w, &cur_d, &in_word, &word_in_line)) {
                return -1;
            }
            pos += adv;
            continue;
        }

        /* Word Joiner U+2060 (from Quran.com share_text) — transparent inside words */
        if (cp == CP_WORD_JOINER) {
            pos += adv;
            continue;
        }

        /* Visual line wrap tracking (\r\n counts as one newline).
         * A line wrap is NOT an ayah end or stop boundary. */
        if (cp == 0x0Au || cp == 0x0Du) {
            if (!qt_finalize_word(a, details, &cur_w, &cur_d, &in_word, &word_in_line)) {
                return -1;
            }
            if (cp == 0x0Du && pos + 1u < len && text[pos + 1u] == '\n') {
                pos += 2u;
            } else {
                pos += adv;
            }
            line_index++;
            word_in_line = 0u;
            continue;
        }

        /* Whitespace separates words */
        if (qt_is_whitespace(cp)) {
            if (!qt_finalize_word(a, details, &cur_w, &cur_d, &in_word, &word_in_line)) {
                return -1;
            }
            pos += adv;
            continue;
        }

        /* Sajdah Tilawah marker `۩` (U+06E9): captures all 15 Sajdahs incl. 22:77! */
        if (cp == CP_PLACE_OF_SAJDAH) {
            if (!qt_finalize_word(a, details, &cur_w, &cur_d, &in_word, &word_in_line)) {
                return -1;
            }
            if ((a->truncated_flags & Q4_QURAN_TRUNC_WORDS) == 0u) {
                a->sajdah_count++;
                if (a->word_count > 0u) {
                    a->words[a->word_count - 1u].has_sajdah = true;
                    a->words[a->word_count - 1u].mark_flags |= Q4_QURAN_MARK_SAJDAH;
                    details->items[details->count - 1u].has_sajdah_mark = true;
                    details->items[details->count - 1u].sajdah_byte_start = pos;
                    details->items[details->count - 1u].sajdah_byte_end = pos + adv;
                }
            }
            pos += adv;
            continue;
        }

        /* Verse medallions, ornate parens, Rub el Hizb, digits */
        if (qt_is_ayah_structural(cp) || qt_is_digit(cp)) {
            if (!qt_finalize_word(a, details, &cur_w, &cur_d, &in_word, &word_in_line)) {
                return -1;
            }
            if ((a->truncated_flags & Q4_QURAN_TRUNC_WORDS) == 0u) {
                if (cp == CP_END_OF_AYAH || cp == CP_ORNATE_LPAREN) {
                    a->ayah_marker_count++;
                }
                if (a->word_count > 0u) {
                    a->words[a->word_count - 1u].followed_by_ayah_end = true;
                    details->items[details->count - 1u].ends_with_stop_boundary = true;
                }
            }
            pos += adv;
            continue;
        }

        /* All 7 Classical Hafs Waqf marks (U+06D6..U+06DC) */
        {
            q4_quran_waqf_type_t wtype = qt_waqf_from_cp(cp);
            if (wtype != Q4_WAQF_NONE) {
                bool is_midword_seen = false;
                if (wtype == Q4_WAQF_SAKTAH_SEEN && in_word && pos + adv < len) {
                    uint32_t ncp = 0u;
                    bool nok = false;
                    (void)qt_utf8_decode(text, len, pos + adv, &ncp, &nok);
                    if (nok && (qt_is_arabic_base_letter(ncp) || qt_is_combining_or_uthmani_mark(ncp))) {
                        is_midword_seen = true;
                    }
                }
                if (is_midword_seen) {
                    qt_append_utf8_clamped(cur_w.uthmani, &cur_w.uthmani_len,
                                           Q4_QURAN_WORD_UTHMANI_CAP, text + pos, adv);
                    cur_w.byte_end = pos + adv;
                    cur_w.mark_flags |= Q4_QURAN_MARK_WAQF | Q4_QURAN_MARK_HAFS_SPECIAL;
                    if (cur_d.n_graphemes > 0u) {
                        cur_d.graphemes[cur_d.n_graphemes - 1u].marks |= GM_MIDWORD_HIGH_SEEN;
                        cur_d.graphemes[cur_d.n_graphemes - 1u].byte_end = pos + adv;
                    }
                    if (a->word_count < Q4_QURAN_MAX_WORDS &&
                        (a->truncated_flags & Q4_QURAN_TRUNC_WORDS) == 0u) {
                        uint32_t widx = (uint32_t)(a->word_count + 1u);
                        if (!qt_push_waqf(a, wtype, cp, widx, line_index, pos, true, &muanaqah_open_pair)) {
                            return -1;
                        }
                    }
                    pos += adv;
                    continue;
                }
                if (!qt_finalize_word(a, details, &cur_w, &cur_d, &in_word, &word_in_line)) {
                    return -1;
                }
                if ((a->truncated_flags & Q4_QURAN_TRUNC_WORDS) == 0u) {
                    if (!qt_push_waqf(a, wtype, cp, (uint32_t)a->word_count,
                                      line_index, pos, false, &muanaqah_open_pair)) {
                        return -1;
                    }
                    if (a->word_count > 0u && wtype != Q4_WAQF_MAMNU) {
                        details->items[details->count - 1u].ends_with_stop_boundary = true;
                    }
                }
                pos += adv;
                continue;
            }
        }

        /* Tatweel carrier: `ـٔ` / `ـٕ` / canonical-CCC `ـَٔ` / `ـُٔ` / `ـِٔ` starts a Hamza grapheme */
        if (cp == CP_TATWEEL) {
            bool next_is_hamza_mark = false;
            size_t look = pos + adv;
            while (look < len) {
                uint32_t ncp = 0u;
                bool nok = false;
                size_t nadv = qt_utf8_decode(text, len, look, &ncp, &nok);
                if (nadv == 0u || !nok) break;
                if (ncp == CP_HAMZA_ABOVE || ncp == CP_HAMZA_BELOW) {
                    next_is_hamza_mark = true;
                    break;
                }
                if (ncp == CP_WORD_JOINER || qt_is_combining_or_uthmani_mark(ncp)) {
                    look += nadv;
                    continue;
                }
                break;
            }
            if (in_word) {
                qt_append_utf8_clamped(cur_w.uthmani, &cur_w.uthmani_len,
                                       Q4_QURAN_WORD_UTHMANI_CAP, text + pos, adv);
                cur_w.byte_end = pos + adv;
                if (next_is_hamza_mark) {
                    char enc[4];
                    size_t enc_n = qt_utf8_encode(CP_HAMZA, enc);
                    qt_append_utf8_clamped(cur_w.base, &cur_w.base_len,
                                           Q4_QURAN_WORD_BASE_CAP, enc, enc_n);
                    if (cur_w.grapheme_count < UINT16_MAX) cur_w.grapheme_count++;
                    if (cur_d.n_graphemes < Q4_MAX_WORD_GRAPHEMES) {
                        qt_grapheme_t *g = &cur_d.graphemes[cur_d.n_graphemes++];
                        g->base_cp = CP_HAMZA;
                        g->marks = 0u;
                        g->byte_start = pos;
                        g->byte_end = pos + adv;
                        g->is_tatweel_hamza = true;
                    }
                } else if (cur_d.n_graphemes > 0u) {
                    cur_d.graphemes[cur_d.n_graphemes - 1u].byte_end = pos + adv;
                }
            }
            pos += adv;
            continue;
        }

        /* Combining marks / Harakat / Uthmani diacritics */
        if (qt_is_combining_or_uthmani_mark(cp)) {
            if (in_word) {
                uint32_t prev_base = (cur_d.n_graphemes > 0u)
                    ? cur_d.graphemes[cur_d.n_graphemes - 1u].base_cp : 0u;
                uint32_t mbit = qt_mark_bit_for_cp(cp, prev_base, legacy_kfgqpc);
                qt_append_utf8_clamped(cur_w.uthmani, &cur_w.uthmani_len,
                                       Q4_QURAN_WORD_UTHMANI_CAP, text + pos, adv);
                cur_w.byte_end = pos + adv;
                if (cur_w.harakat_count < UINT16_MAX) cur_w.harakat_count++;
                cur_w.mark_flags |= qt_word_mark_flag_for_cp(cp, prev_base, legacy_kfgqpc);
                if ((mbit & (GM_ANY_SHORT_VOWEL | GM_ANY_TANWEEN | GM_SHADDA |
                             GM_SUKUN | GM_DAGGER_ALIF | GM_ANY_IQLAB_MEEM |
                             GM_IMALAH | GM_ISHMAM | GM_TASHEEL)) != 0u) {
                    cur_d.has_any_haraka = true;
                }
                if (cur_d.n_graphemes > 0u) {
                    qt_grapheme_t *g = &cur_d.graphemes[cur_d.n_graphemes - 1u];
                    g->marks |= mbit;
                    g->byte_end = pos + adv;
                }
            }
            pos += adv;
            continue;
        }

        /* Arabic base letter */
        if (qt_is_arabic_base_letter(cp)) {
            if (!in_word) {
                memset(&cur_w, 0, sizeof(cur_w));
                memset(&cur_d, 0, sizeof(cur_d));
                in_word = true;
                cur_w.line_index = line_index;
                cur_w.byte_start = pos;
                cur_w.byte_end = pos + adv;
                cur_w.trailing_waqf = Q4_WAQF_NONE;
            }
            qt_append_utf8_clamped(cur_w.uthmani, &cur_w.uthmani_len,
                                   Q4_QURAN_WORD_UTHMANI_CAP, text + pos, adv);
            qt_append_utf8_clamped(cur_w.base, &cur_w.base_len,
                                   Q4_QURAN_WORD_BASE_CAP, text + pos, adv);
            cur_w.byte_end = pos + adv;
            if (cur_w.grapheme_count < UINT16_MAX) cur_w.grapheme_count++;
            if (cp == CP_ALIF_WASLA) {
                cur_w.mark_flags |= Q4_QURAN_MARK_ALIF_WASLA;
            } else if (cp == CP_ALEF_MADDA) {
                cur_w.mark_flags |= Q4_QURAN_MARK_MADDAH;
            }
            if (cur_d.n_graphemes < Q4_MAX_WORD_GRAPHEMES) {
                qt_grapheme_t *g = &cur_d.graphemes[cur_d.n_graphemes++];
                g->base_cp = cp;
                g->marks = (cp == CP_ALEF_MADDA) ? GM_MADDAH : 0u;
                g->byte_start = pos;
                g->byte_end = pos + adv;
                g->is_tatweel_hamza = false;
            }
            pos += adv;
            continue;
        }

        /* Any other non-Arabic punctuation/Latin ends the current word */
        if (!qt_finalize_word(a, details, &cur_w, &cur_d, &in_word, &word_in_line)) {
            return -1;
        }
        pos += adv;
    }

    if (!qt_finalize_word(a, details, &cur_w, &cur_d, &in_word, &word_in_line)) {
        return -1;
    }
    if (a->word_count > 0u && (a->truncated_flags & Q4_QURAN_TRUNC_WORDS) == 0u) {
        details->items[details->count - 1u].ends_with_stop_boundary = true;
    }
    a->line_count = (a->word_count > 0u || a->waqf_count > 0u) ? line_index : 0u;
    return 0;
}

/* =========================================================================
 * 7. Stage 2: Deterministic Hafs 'an 'Asim Tajweed Rule Helpers
 * ========================================================================= */

/* Return next conditioning grapheme after `(wi, gi)`.
 * BUG-04 FIX: Blocks cross-word assimilation across BOTH `Q4_WAQF_LAZIM` (ۘ)
 * AND mandatory Saktah `Q4_WAQF_SAKTAH_SEEN` (ۜ)! */
static const qt_grapheme_t *qt_next_conditioning_grapheme(
    const q4_quran_analysis_t *a,
    const qt_detail_vec_t *details,
    size_t wi,
    size_t gi,
    bool skip_fathatan_carrier,
    bool *out_cross_word,
    bool *out_crosses_opt_waqf,
    uint32_t *out_target_word_index) {

    const qt_word_detail_t *wd = &details->items[wi];
    size_t next_gi = gi + 1u;

    *out_cross_word = false;
    *out_crosses_opt_waqf = false;
    *out_target_word_index = a->words[wi].word_index;

    /* Skip silent Fathatan orthographic carrier `ا` / `ى` at end of word */
    if (skip_fathatan_carrier && next_gi < wd->n_graphemes) {
        const qt_grapheme_t *ng = &wd->graphemes[next_gi];
        if ((ng->base_cp == CP_ALEF || ng->base_cp == CP_ALEF_MAKSURA) &&
            (ng->marks & (GM_ANY_SHORT_VOWEL | GM_SHADDA)) == 0u &&
            next_gi + 1u == wd->n_graphemes) {
            next_gi++;
        }
    }

    if (next_gi < wd->n_graphemes) {
        return &wd->graphemes[next_gi];
    }

    /* Cross-word lookup: blocked by Ayah End (۝), Waqf Lazim (ۘ), AND Mandatory Saktah (ۜ) */
    if (a->words[wi].followed_by_ayah_end ||
        a->words[wi].trailing_waqf == Q4_WAQF_LAZIM ||
        a->words[wi].trailing_waqf == Q4_WAQF_SAKTAH_SEEN) {
        return NULL;
    }
    if (wi + 1u >= a->word_count) {
        return NULL;
    }
    if (details->items[wi + 1u].n_graphemes == 0u) {
        return NULL;
    }

    *out_cross_word = true;
    *out_crosses_opt_waqf = (a->words[wi].trailing_waqf != Q4_WAQF_NONE &&
                             a->words[wi].trailing_waqf != Q4_WAQF_MAMNU);
    *out_target_word_index = a->words[wi + 1u].word_index;
    return &details->items[wi + 1u].graphemes[0];
}

/* Check exact 2-word classical Saktah pairs (`75:27 مَنْ رَاقٍ` & `83:14 بَلْ رَانَ`)
 * even when pause mark `U+06DC` has been stripped from the text. */
static bool qt_is_stripped_saktah_pair(const q4_quran_analysis_t *a,
                                       const qt_detail_vec_t *details,
                                       size_t wi,
                                       size_t gi) {
    const qt_word_detail_t *wd = &details->items[wi];
    const qt_grapheme_t *g = &wd->graphemes[gi];
    if (wi + 1u >= a->word_count || gi + 1u != wd->n_graphemes) return false;
    if ((g->marks & GM_SUKUN) == 0u) return false;

    const qt_word_detail_t *nw = &details->items[wi + 1u];
    /* 75:27 `مَنْ رَاقٍ` (explicit sukun on ن in `مَنْ` before `رَاقٍ`) */
    if (wd->n_graphemes == 2u &&
        wd->graphemes[0].base_cp == CP_MEEM &&
        wd->graphemes[1].base_cp == CP_NOON &&
        nw->n_graphemes == 3u &&
        nw->graphemes[0].base_cp == CP_REH &&
        nw->graphemes[1].base_cp == CP_ALEF &&
        nw->graphemes[2].base_cp == CP_QAF) {
        return true;
    }
    /* 83:14 `بَلْ رَانَ` (explicit sukun on ل in `بَلْ` before `رَانَ`) */
    if (wd->n_graphemes == 2u &&
        wd->graphemes[0].base_cp == CP_BEH &&
        wd->graphemes[1].base_cp == CP_LAM &&
        nw->n_graphemes == 3u &&
        nw->graphemes[0].base_cp == CP_REH &&
        nw->graphemes[1].base_cp == CP_ALEF &&
        nw->graphemes[2].base_cp == CP_NOON) {
        return true;
    }
    return false;
}

/* Detect Lafz al-Jalalah (`ٱللَّه` / `اللَّه` / `لِلَّه` / `وَٱللَّه` / `بِٱللَّه` / `ءَآللَّهُ` / `ٱللَّهُمَّ`). */
static int qt_match_lafz_jalalah(const qt_word_detail_t *wd, int *out_prefix_idx) {
    uint16_t n = wd->n_graphemes;
    uint16_t start = 0u;

    *out_prefix_idx = -1;
    if (n < 3u) return -1;

    if (n >= 6u &&
        (wd->graphemes[0].base_cp == CP_WAW ||
         wd->graphemes[0].base_cp == CP_FEH) &&
        (wd->graphemes[1].base_cp == CP_BEH ||
         wd->graphemes[1].base_cp == CP_TEH) &&
        (wd->graphemes[2].base_cp == CP_ALIF_WASLA ||
         wd->graphemes[2].base_cp == CP_ALEF)) {
        *out_prefix_idx = 1;
        start = 2u;
    } else if (n >= 5u &&
        (wd->graphemes[0].base_cp == CP_WAW ||
         wd->graphemes[0].base_cp == CP_FEH ||
         wd->graphemes[0].base_cp == CP_BEH ||
         wd->graphemes[0].base_cp == CP_TEH ||
         wd->graphemes[0].base_cp == CP_ALEF_HAMZA_ABOVE ||
         wd->graphemes[0].base_cp == CP_HAMZA) &&
        (wd->graphemes[1].base_cp == CP_ALIF_WASLA ||
         wd->graphemes[1].base_cp == CP_ALEF)) {
        *out_prefix_idx = 0;
        start = 1u;
    } else if (n >= 4u &&
               wd->graphemes[0].base_cp == CP_BEH &&
               wd->graphemes[1].base_cp == CP_LAM &&
               wd->graphemes[2].base_cp == CP_LAM &&
               wd->graphemes[3].base_cp == CP_HEH) {
        *out_prefix_idx = 0;
        if ((wd->graphemes[2].marks & GM_SHADDA) != 0u) return 2;
    }

    /* Form A: `[ٱ|ا] ل لّ ه [مّ]?` */
    if (start + 4u <= n &&
        (wd->graphemes[start].base_cp == CP_ALIF_WASLA ||
         wd->graphemes[start].base_cp == CP_ALEF) &&
        wd->graphemes[start + 1u].base_cp == CP_LAM &&
        wd->graphemes[start + 2u].base_cp == CP_LAM &&
        wd->graphemes[start + 3u].base_cp == CP_HEH) {
        bool valid_tail = (start + 4u == n) ||
                          (start + 5u == n &&
                           wd->graphemes[start + 4u].base_cp == CP_MEEM &&
                           (wd->graphemes[start + 4u].marks & GM_SHADDA) != 0u);
        bool valid_lam = ((wd->graphemes[start + 1u].marks & (GM_ANY_SHORT_VOWEL | GM_SUKUN)) == 0u) &&
                         ((wd->graphemes[start + 2u].marks & GM_SHADDA) != 0u ||
                          !wd->has_any_haraka);
        if (valid_tail && valid_lam) {
            return (int)(start + 2u);
        }
    }

    /* Form B: `لِ لّ ه` (`لِلَّهِ`, `فَلِلَّهِ`, `وَلِلَّهِ`) */
    {
        uint16_t ls = 0u;
        if (n == 4u &&
            (wd->graphemes[0].base_cp == CP_WAW || wd->graphemes[0].base_cp == CP_FEH)) {
            ls = 1u;
        }
        if (ls + 3u == n &&
            wd->graphemes[ls].base_cp == CP_LAM &&
            wd->graphemes[ls + 1u].base_cp == CP_LAM &&
            wd->graphemes[ls + 2u].base_cp == CP_HEH &&
            ((wd->graphemes[ls].marks & GM_KASRA) != 0u || !wd->has_any_haraka) &&
            ((wd->graphemes[ls + 1u].marks & GM_SHADDA) != 0u)) {
            *out_prefix_idx = (int)ls;
            return (int)(ls + 1u);
        }
    }

    return -1;
}

static bool qt_jalalah_is_tarqeeq(const q4_quran_analysis_t *a,
                                  const qt_detail_vec_t *details,
                                  size_t wi,
                                  int prefix_idx,
                                  uint32_t *out_ctx_cp) {
    const qt_word_detail_t *wd = &details->items[wi];
    *out_ctx_cp = 0u;

    if (prefix_idx >= 0 && (uint16_t)prefix_idx < wd->n_graphemes) {
        const qt_grapheme_t *pg = &wd->graphemes[prefix_idx];
        *out_ctx_cp = pg->base_cp;
        if ((pg->marks & GM_KASRA) != 0u) return true;
        if (pg->base_cp == CP_LAM && !wd->has_any_haraka) return true;
        return false;
    }

    if (wi == 0u || details->items[wi - 1u].ends_with_stop_boundary ||
        (a->words[wi - 1u].trailing_waqf != Q4_WAQF_NONE &&
         a->words[wi - 1u].trailing_waqf != Q4_WAQF_MAMNU) ||
        a->words[wi - 1u].followed_by_ayah_end) {
        return false;
    }

    {
        const qt_word_detail_t *prev = &details->items[wi - 1u];
        int k = (int)prev->n_graphemes - 1;
        while (k >= 0) {
            const qt_grapheme_t *pg = &prev->graphemes[k];
            if ((pg->marks & (GM_ROUNDED_ZERO | GM_RECT_ZERO)) != 0u) {
                k--;
                continue;
            }
            if ((pg->marks & GM_ANY_TANWEEN) != 0u) {
                *out_ctx_cp = pg->base_cp;
                return true;
            }
            if ((pg->marks & GM_KASRA) != 0u) {
                *out_ctx_cp = pg->base_cp;
                return true;
            }
            if ((pg->marks & (GM_FATHA | GM_DAMMA | GM_DAGGER_ALIF)) != 0u) {
                *out_ctx_cp = pg->base_cp;
                return false;
            }
            if (pg->base_cp == CP_ALEF || pg->base_cp == CP_WAW || qt_is_yeh_like(pg->base_cp)) {
                k--;
                continue;
            }
            *out_ctx_cp = pg->base_cp;
            break;
        }
    }
    return false;
}

/* Classify Sakinah Ra (`رْ`) — used both for genuine Sakinah `رْ` and Waqf-sakin final `ر`! */
static q4_tajweed_rule_type_t qt_classify_sakinah_ra(const qt_word_detail_t *wd,
                                                     size_t gi,
                                                     bool check_istila_after,
                                                     uint32_t *out_ctx_cp) {
    *out_ctx_cp = 0u;
    if (gi == 0u) {
        return Q4_TAJWEED_RA_TAFKHEEM;
    }
    if (wd->graphemes[gi - 1u].base_cp == CP_ALIF_WASLA) {
        *out_ctx_cp = CP_ALIF_WASLA;
        return Q4_TAJWEED_RA_TAFKHEEM;
    }
    /* Preceded by Sakin Ya (`خَيْرْ`, `قَدِيرْ`, `بَصِيرْ`, `غَيْرْ`) -> ALWAYS Tarqeeq */
    if (qt_is_yeh_like(wd->graphemes[gi - 1u].base_cp) &&
        (wd->graphemes[gi - 1u].marks & (GM_ANY_SHORT_VOWEL | GM_SHADDA | GM_DAGGER_ALIF)) == 0u) {
        *out_ctx_cp = wd->graphemes[gi - 1u].base_cp;
        return Q4_TAJWEED_RA_TARQEEQ;
    }
    /* Walk back past at most one intervening sakin letter (e.g. `حِجْرْ`, `قَدْرْ`, `عَصْرْ`, `فَجْرْ`) */
    {
        int k = (int)gi - 1;
        int steps = 0;
        while (k >= 0 && steps < 2) {
            const qt_grapheme_t *pg = &wd->graphemes[k];
            if (pg->base_cp == CP_ALIF_WASLA) {
                *out_ctx_cp = CP_ALIF_WASLA;
                return Q4_TAJWEED_RA_TAFKHEEM;
            }
            if ((pg->marks & (GM_FATHA | GM_DAMMA | GM_DAGGER_ALIF)) != 0u) {
                *out_ctx_cp = pg->base_cp;
                return Q4_TAJWEED_RA_TAFKHEEM;
            }
            if ((pg->marks & GM_KASRA) != 0u) {
                *out_ctx_cp = pg->base_cp;
                if (check_istila_after &&
                    gi + 1u < wd->n_graphemes &&
                    qt_is_istila_letter(wd->graphemes[gi + 1u].base_cp) &&
                    (wd->graphemes[gi + 1u].marks & (GM_KASRA | GM_KASRATAN)) == 0u) {
                    *out_ctx_cp = wd->graphemes[gi + 1u].base_cp;
                    return Q4_TAJWEED_RA_TAFKHEEM;
                }
                /* If intervening sakin letter at `gi - 1` is Isti'la (`مِصْرَ`, `ٱلْقِطْرِ`),
                 * classical Waqf prefers Tafkheem on `مِصْرَ` & Tarqeeq on `ٱلْقِطْرِ` (both allowed!). */
                return Q4_TAJWEED_RA_TARQEEQ;
            }
            /* Preceded directly by natural Alif/Waw (`نَارْ`, `نُورْ`) -> Tafkheem */
            if (steps == 0 && (pg->base_cp == CP_ALEF || pg->base_cp == CP_WAW) &&
                (pg->marks & (GM_ANY_SHORT_VOWEL | GM_SHADDA)) == 0u) {
                *out_ctx_cp = pg->base_cp;
                return Q4_TAJWEED_RA_TAFKHEEM;
            }
            k--;
            steps++;
        }
    }
    return Q4_TAJWEED_RA_TAFKHEEM;
}

/* Classify Hafs 'an 'Asim Ra (`ر`) Wasl ruling (BUG-06 FIX: includes U+06EA Imalah -> Tarqeeq!). */
static q4_tajweed_rule_type_t qt_classify_ra(const qt_word_detail_t *wd,
                                             size_t gi,
                                             uint32_t *out_ctx_cp) {
    const qt_grapheme_t *g = &wd->graphemes[gi];
    *out_ctx_cp = 0u;

    /* 0. Imalah U+06EA (`11:41 مَجْر۪ىٰهَا`) -> mandatory Tarqeeq */
    if ((g->marks & GM_IMALAH) != 0u) {
        *out_ctx_cp = CP_IMALAH_LOW_STOP;
        return Q4_TAJWEED_RA_TARQEEQ;
    }

    /* 1. Explicit short vowel or Tanween on `ر` */
    if ((g->marks & (GM_FATHA | GM_FATHATAN | GM_DAMMA | GM_DAMMATAN | GM_DAGGER_ALIF)) != 0u) {
        return Q4_TAJWEED_RA_TAFKHEEM;
    }
    if ((g->marks & (GM_KASRA | GM_KASRATAN)) != 0u) {
        return Q4_TAJWEED_RA_TARQEEQ;
    }

    /* 2. Sakinah `رْ` */
    if ((g->marks & GM_SUKUN) != 0u) {
        return qt_classify_sakinah_ra(wd, gi, true, out_ctx_cp);
    }

    return Q4_TAJWEED_NONE;
}

/* Detect the 6 classical dual-permissible Hafs Ra words:
 *   1. `فِرْقٍ` (26:63, mid-word Wasl)
 *   2. `مِصْرَ` (12:99, 10:87, 43:51, at stop)
 *   3. `ٱلْقِطْرِ` (34:12, at stop)
 *   4. `يَسْرِ` (89:4, at stop)
 *   5. `نُذُرِ` / `وَنُذُرِ` (54:16..39, at stop)
 *   6. `أَسْرِ` / `فَأَسْرِ` (11:81, 15:65, 20:77, 26:52, 44:23, at stop) */
static bool qt_is_dual_allowed_ra(const qt_word_detail_t *wd, size_t gi) {
    const qt_grapheme_t *g = &wd->graphemes[gi];
    uint16_t n = wd->n_graphemes;

    /* 1. `فِرْقٍ` (3 graphemes: فِ + رْ + قٍ) */
    if (n == 3u && gi == 1u &&
        wd->graphemes[0].base_cp == CP_FEH && (wd->graphemes[0].marks & GM_KASRA) != 0u &&
        (g->marks & GM_SUKUN) != 0u &&
        wd->graphemes[2].base_cp == CP_QAF && (wd->graphemes[2].marks & GM_KASRATAN) != 0u) {
        return true;
    }

    if (gi + 1u != n || !wd->ends_with_stop_boundary) return false;

    /* 2. `مِصْرَ` (مِ + صْ + رَ) */
    if (n == 3u &&
        wd->graphemes[0].base_cp == CP_MEEM && (wd->graphemes[0].marks & GM_KASRA) != 0u &&
        wd->graphemes[1].base_cp == CP_SAD && (wd->graphemes[1].marks & GM_SUKUN) != 0u &&
        (g->marks & GM_FATHA) != 0u) {
        return true;
    }

    /* 3. `ٱلْقِطْرِ` (ٱ + لْ + قِ + طْ + رِ) */
    if (n == 5u &&
        (wd->graphemes[0].base_cp == CP_ALIF_WASLA || wd->graphemes[0].base_cp == CP_ALEF) &&
        wd->graphemes[1].base_cp == CP_LAM &&
        wd->graphemes[2].base_cp == CP_QAF && (wd->graphemes[2].marks & GM_KASRA) != 0u &&
        wd->graphemes[3].base_cp == CP_TAH && (wd->graphemes[3].marks & GM_SUKUN) != 0u &&
        (g->marks & GM_KASRA) != 0u) {
        return true;
    }

    /* 4. `يَسْرِ` (يَ + سْ + رِ) */
    if (n == 3u &&
        wd->graphemes[0].base_cp == CP_YEH && (wd->graphemes[0].marks & GM_FATHA) != 0u &&
        wd->graphemes[1].base_cp == CP_SEEN && (wd->graphemes[1].marks & GM_SUKUN) != 0u &&
        (g->marks & GM_KASRA) != 0u) {
        return true;
    }

    /* 5. `نُذُرِ` / `وَنُذُرِ` */
    {
        uint16_t off = (n == 4u && wd->graphemes[0].base_cp == CP_WAW) ? 1u : 0u;
        if (n == off + 3u &&
            wd->graphemes[off].base_cp == CP_NOON && (wd->graphemes[off].marks & GM_DAMMA) != 0u &&
            wd->graphemes[off + 1u].base_cp == CP_THAL && (wd->graphemes[off + 1u].marks & GM_DAMMA) != 0u &&
            (g->marks & GM_KASRA) != 0u) {
            return true;
        }
    }

    /* 6. `أَسْرِ` / `فَأَسْرِ` */
    {
        uint16_t off = (n == 4u && (wd->graphemes[0].base_cp == CP_FEH || wd->graphemes[0].base_cp == CP_WAW)) ? 1u : 0u;
        if (n == off + 3u &&
            (wd->graphemes[off].base_cp == CP_ALEF_HAMZA_ABOVE || wd->graphemes[off].base_cp == CP_ALEF) &&
            wd->graphemes[off + 1u].base_cp == CP_SEEN && (wd->graphemes[off + 1u].marks & GM_SUKUN) != 0u &&
            (g->marks & GM_KASRA) != 0u) {
            return true;
        }
    }

    return false;
}

/* Helper: check whether grapheme `gi` is the Madd carrier of a Madd Arid lil-Sukun
 * at a stop boundary (so C2 suppresses contradictory `dagger_alif` and C3 suppresses `mad_tabii`). */
static bool qt_is_arid_madd_position(const qt_word_detail_t *wd, size_t gi) {
    if (!wd || !wd->ends_with_stop_boundary || wd->n_graphemes < 2u) return false;
    if (gi + 2u != wd->n_graphemes) return false;

    const qt_grapheme_t *pen = &wd->graphemes[gi];
    const qt_grapheme_t *last = &wd->graphemes[gi + 1u];

    /* Must not carry Maddah (Muttasil/Lazim takes precedence) */
    if ((pen->marks & GM_MADDAH) != 0u) return false;
    /* Last grapheme must be a pronounced final consonant (not silent Alif/zero, not Fathatan except ةً) */
    if ((last->marks & (GM_ROUNDED_ZERO | GM_RECT_ZERO)) != 0u) return false;
    if ((last->marks & GM_FATHATAN) != 0u && last->base_cp != CP_TEH_MARBUTA) return false;
    if ((last->base_cp == CP_ALEF || last->base_cp == CP_ALEF_MAKSURA) &&
        (last->marks & (GM_ANY_VOWEL_OR_TANWEEN | GM_SHADDA | GM_SUKUN | GM_HAMZA_ABOVE | GM_HAMZA_BELOW)) == 0u) {
        return false;
    }

    /* Penultimate grapheme carries Dagger Alif, Small Waw/Ya, or is a natural Madd letter */
    if ((pen->marks & (GM_DAGGER_ALIF | GM_SMALL_WAW | GM_SMALL_YA)) != 0u) {
        return true;
    }
    return qt_is_natural_madd_grapheme(wd, gi);
}

static int qt_run_tajweed_rules(q4_quran_analysis_t *a, const qt_detail_vec_t *details) {
    for (size_t wi = 0u; wi < a->word_count; wi++) {
        const q4_quran_word_t *w = &a->words[wi];
        const qt_word_detail_t *wd = &details->items[wi];
        int jalalah_lam_idx = -1;
        int jalalah_prefix_idx = -1;
        int definite_lam_idx = -1;
        bool is_muqattaat = qt_is_muqattaat_word(wd);

        if (wd->n_graphemes == 0u) continue;

        /* -----------------------------------------------------------------
         * A. Lafz al-Jalalah (`اللَّه` / `لِلَّهِ` / `وَٱللَّهُ` / `ءَآللَّهُ`)
         * ----------------------------------------------------------------- */
        jalalah_lam_idx = qt_match_lafz_jalalah(wd, &jalalah_prefix_idx);
        if (jalalah_lam_idx >= 0) {
            uint32_t ctx_cp = 0u;
            bool is_tarq = qt_jalalah_is_tarqeeq(a, details, wi, jalalah_prefix_idx, &ctx_cp);
            bool cross = (jalalah_prefix_idx < 0 && wi > 0u &&
                          !details->items[wi - 1u].ends_with_stop_boundary &&
                          (a->words[wi - 1u].trailing_waqf == Q4_WAQF_NONE ||
                           a->words[wi - 1u].trailing_waqf == Q4_WAQF_MAMNU));
            const qt_grapheme_t *lg = &wd->graphemes[jalalah_lam_idx];
            if (!qt_push_rule(a,
                              is_tarq ? Q4_TAJWEED_LAM_JALALAH_TARQEEQ
                                      : Q4_TAJWEED_LAM_JALALAH_TAFKHEEM,
                              w->word_index,
                              w->word_index,
                              w->line_index,
                              (uint16_t)jalalah_lam_idx,
                              0u, 0u,
                              CP_LAM, ctx_cp,
                              lg->byte_start, lg->byte_end,
                              cross, false)) {
                return -1;
            }
        }

        /* -----------------------------------------------------------------
         * B. Lam Shamsiyyah & Lam Qamariyyah
         *    BUG-01 FIX: Exclude GM_MADDAH on `ل` and Muqatta'at words!
         *    BUG-08 FIX: Generalize to 0..2 proclitics (`وَبِٱل...`),
         *                `وَلِل`/`فَلِل`/`وَلَل`, and `ءَآلذَّكَرَيْنِ`!
         * ----------------------------------------------------------------- */
        if (jalalah_lam_idx < 0 && !is_muqattaat && wd->n_graphemes >= 3u) {
            size_t al_start = 0u;
            bool has_al = false;
            bool allow_alef_maddah = false;
            size_t lil_start = 0u;
            bool is_lil_def = false;

            if ((wd->graphemes[0].base_cp == CP_ALIF_WASLA ||
                 wd->graphemes[0].base_cp == CP_ALEF) &&
                wd->graphemes[1].base_cp == CP_LAM) {
                al_start = 0u;
                has_al = true;
            } else if (wd->n_graphemes >= 4u &&
                       (wd->graphemes[0].base_cp == CP_WAW ||
                        wd->graphemes[0].base_cp == CP_FEH ||
                        wd->graphemes[0].base_cp == CP_BEH ||
                        wd->graphemes[0].base_cp == CP_KAF ||
                        wd->graphemes[0].base_cp == CP_HAMZA) &&
                       (wd->graphemes[1].base_cp == CP_ALIF_WASLA ||
                        wd->graphemes[1].base_cp == CP_ALEF) &&
                       wd->graphemes[2].base_cp == CP_LAM) {
                al_start = 1u;
                has_al = true;
                if (wd->graphemes[0].base_cp == CP_HAMZA) {
                    /* Interrogative `ءَآلذَّكَرَيْنِ` (6:143, 6:144) */
                    allow_alef_maddah = true;
                }
            } else if (wd->n_graphemes >= 5u &&
                       (wd->graphemes[0].base_cp == CP_WAW ||
                        wd->graphemes[0].base_cp == CP_FEH) &&
                       (wd->graphemes[1].base_cp == CP_BEH ||
                        wd->graphemes[1].base_cp == CP_KAF) &&
                       (wd->graphemes[2].base_cp == CP_ALIF_WASLA ||
                        wd->graphemes[2].base_cp == CP_ALEF) &&
                       wd->graphemes[3].base_cp == CP_LAM) {
                /* Double proclitics: `وَبِٱلنَّجْمِ`, `وَبِٱلرَّسُولِ`, `وَبِٱلزُّبُرِ`, `وَبِٱلْكِتَٰبِ` */
                al_start = 2u;
                has_al = true;
            } else {
                /* Definite article with prefixed `لِ`/`لَ` (`لِلرِّجَالِ`, `وَلِلرِّجَالِ`,
                 * `وَلِلنِّسَآءِ`, `فَلِلذَّكَرِ`, `وَلِلسَّيَّارَةِ`, `وَلَلدَّارُ`, `وَلَلْآخِرَةُ`) */
                size_t cand = 0u;
                if (wd->n_graphemes >= 4u &&
                    (wd->graphemes[0].base_cp == CP_WAW ||
                     wd->graphemes[0].base_cp == CP_FEH)) {
                    cand = 1u;
                }
                if (cand + 3u <= wd->n_graphemes &&
                    wd->graphemes[cand].base_cp == CP_LAM &&
                    wd->graphemes[cand + 1u].base_cp == CP_LAM &&
                    (wd->graphemes[cand].marks & (GM_KASRA | GM_FATHA)) != 0u &&
                    (wd->graphemes[cand + 1u].marks & (GM_ANY_VOWEL_OR_TANWEEN | GM_SHADDA | GM_MADDAH)) == 0u) {
                    lil_start = cand;
                    is_lil_def = true;
                }
            }

            if (has_al) {
                const qt_grapheme_t *alef_g = &wd->graphemes[al_start];
                const qt_grapheme_t *lam_g = &wd->graphemes[al_start + 1u];
                const qt_grapheme_t *next_g = &wd->graphemes[al_start + 2u];
                uint32_t alef_forbid = GM_ANY_VOWEL_OR_TANWEEN | GM_HAMZA_ABOVE | GM_HAMZA_BELOW |
                                       (allow_alef_maddah ? 0u : GM_MADDAH);
                bool alef_clean = (alef_g->base_cp == CP_ALIF_WASLA) ||
                                  ((alef_g->marks & alef_forbid) == 0u);
                /* BUG-01 FIX: exclude GM_MADDAH from lam_unvowelled! */
                bool lam_unvowelled = ((lam_g->marks & (GM_ANY_VOWEL_OR_TANWEEN | GM_SHADDA | GM_MADDAH)) == 0u);
                if (alef_clean && lam_unvowelled &&
                    !((next_g->marks & GM_MADDAH) != 0u && !wd->has_any_haraka)) {
                    if (qt_is_sun_letter(next_g->base_cp) &&
                        ((next_g->marks & GM_SHADDA) != 0u ||
                         ((lam_g->marks & GM_SUKUN) == 0u && !wd->has_any_haraka))) {
                        definite_lam_idx = (int)(al_start + 1u);
                        if (!qt_push_rule(a, Q4_TAJWEED_LAM_SHAMSIYYAH,
                                          w->word_index, w->word_index, w->line_index,
                                          (uint16_t)(al_start + 1u), 0u, 0u,
                                          CP_LAM, next_g->base_cp,
                                          lam_g->byte_start, next_g->byte_end,
                                          false, false)) {
                            return -1;
                        }
                    } else if (qt_is_moon_letter(next_g) &&
                               ((lam_g->marks & GM_SUKUN) != 0u ||
                                (!wd->has_any_haraka && (next_g->marks & GM_SHADDA) == 0u))) {
                        definite_lam_idx = (int)(al_start + 1u);
                        if (!qt_push_rule(a, Q4_TAJWEED_LAM_QAMARIYYAH,
                                          w->word_index, w->word_index, w->line_index,
                                          (uint16_t)(al_start + 1u), 0u, 0u,
                                          CP_LAM, next_g->base_cp,
                                          lam_g->byte_start, next_g->byte_end,
                                          false, false)) {
                            return -1;
                        }
                    }
                }
            } else if (is_lil_def) {
                const qt_grapheme_t *lam_g = &wd->graphemes[lil_start + 1u];
                const qt_grapheme_t *next_g = &wd->graphemes[lil_start + 2u];
                if (qt_is_sun_letter(next_g->base_cp) && (next_g->marks & GM_SHADDA) != 0u) {
                    definite_lam_idx = (int)(lil_start + 1u);
                    if (!qt_push_rule(a, Q4_TAJWEED_LAM_SHAMSIYYAH,
                                      w->word_index, w->word_index, w->line_index,
                                      (uint16_t)(lil_start + 1u), 0u, 0u,
                                      CP_LAM, next_g->base_cp,
                                      lam_g->byte_start, next_g->byte_end,
                                      false, false)) {
                        return -1;
                    }
                } else if (qt_is_moon_letter(next_g) && (lam_g->marks & GM_SUKUN) != 0u) {
                    definite_lam_idx = (int)(lil_start + 1u);
                    if (!qt_push_rule(a, Q4_TAJWEED_LAM_QAMARIYYAH,
                                      w->word_index, w->word_index, w->line_index,
                                      (uint16_t)(lil_start + 1u), 0u, 0u,
                                      CP_LAM, next_g->base_cp,
                                      lam_g->byte_start, next_g->byte_end,
                                      false, false)) {
                        return -1;
                    }
                }
            }
        }

        /* -----------------------------------------------------------------
         * C. Per-Grapheme Rules Across Word `wi`
         * ----------------------------------------------------------------- */
        for (size_t gi = 0u; gi < wd->n_graphemes; gi++) {
            const qt_grapheme_t *g = &wd->graphemes[gi];

            /* C1. Alif Wasla (U+0671) — MISS-16 Wasl-vs-Ibtida Context Split! */
            if (g->base_cp == CP_ALIF_WASLA) {
                bool is_ibtida = (gi == 0u) &&
                                 (wi == 0u ||
                                  a->words[wi - 1u].followed_by_ayah_end ||
                                  a->words[wi - 1u].trailing_waqf == Q4_WAQF_LAZIM ||
                                  a->words[wi - 1u].trailing_waqf == Q4_WAQF_SAKTAH_SEEN);
                if (!qt_push_rule(a,
                                  is_ibtida ? Q4_TAJWEED_ALIF_WASLA_IBTIDA : Q4_TAJWEED_ALIF_WASLA,
                                  w->word_index, w->word_index, w->line_index,
                                  (uint16_t)gi, 0u, 0u,
                                  CP_ALIF_WASLA, 0u,
                                  g->byte_start, g->byte_end,
                                  false, false)) {
                    return -1;
                }
            }

            /* C1b. Unique Hafs Phonetic Signs (`غرائب حفص` — MISS-14) */
            if ((g->marks & GM_IMALAH) != 0u) {
                if (!qt_push_rule(a, Q4_TAJWEED_IMALAH,
                                  w->word_index, w->word_index, w->line_index,
                                  (uint16_t)gi, 0u, 0u,
                                  CP_IMALAH_LOW_STOP, g->base_cp,
                                  g->byte_start, g->byte_end,
                                  false, false)) {
                    return -1;
                }
            }
            if ((g->marks & GM_ISHMAM) != 0u) {
                if (!qt_push_rule(a, Q4_TAJWEED_ISHMAM,
                                  w->word_index, w->word_index, w->line_index,
                                  (uint16_t)gi, 0u, 0u,
                                  CP_ISHMAM_HIGH_STOP, g->base_cp,
                                  g->byte_start, g->byte_end,
                                  false, false)) {
                    return -1;
                }
            }
            if ((g->marks & GM_TASHEEL) != 0u) {
                if (!qt_push_rule(a, Q4_TAJWEED_TASHEEL,
                                  w->word_index, w->word_index, w->line_index,
                                  (uint16_t)gi, 0u, 0u,
                                  CP_TASHEEL_FILLED_STOP, g->base_cp,
                                  g->byte_start, g->byte_end,
                                  false, false)) {
                    return -1;
                }
            }

            /* C1c. Silent Letters (MISS-13: U+06DF, U+06E0 7 Alifs, silent وٰ, صۜ/صۣ) */
            if ((g->marks & GM_ROUNDED_ZERO) != 0u) {
                if (!qt_push_rule(a, Q4_TAJWEED_SILENT_LETTER,
                                  w->word_index, w->word_index, w->line_index,
                                  (uint16_t)gi, 0u, 0u,
                                  CP_ROUNDED_ZERO, g->base_cp,
                                  g->byte_start, g->byte_end,
                                  false, false)) {
                    return -1;
                }
            } else if ((g->marks & GM_RECT_ZERO) != 0u) {
                /* 7 Alifs (`أَنَا۠`, `لَّٰكِنَّا۠`, ...): 0h in Wasl, 2h in Waqf */
                if (!qt_push_rule(a, Q4_TAJWEED_SILENT_LETTER,
                                  w->word_index, w->word_index, w->line_index,
                                  (uint16_t)gi, 0u, 2u,
                                  CP_RECT_ZERO, g->base_cp,
                                  g->byte_start, g->byte_end,
                                  false, false)) {
                    return -1;
                }
            }
            if (g->base_cp == CP_WAW &&
                (g->marks & GM_DAGGER_ALIF) != 0u &&
                (g->marks & (GM_ANY_SHORT_VOWEL | GM_ANY_TANWEEN | GM_SHADDA | GM_SUKUN |
                             GM_HAMZA_ABOVE | GM_HAMZA_BELOW)) == 0u) {
                /* Silent Waw seat under Dagger Alif (`ٱلصَّلَوٰةَ`, `ٱلزَّكَوٰةَ`, `ٱلْحَيَوٰةَ`, `ٱلرِّبَوٰا۟`) */
                if (!qt_push_rule(a, Q4_TAJWEED_SILENT_LETTER,
                                  w->word_index, w->word_index, w->line_index,
                                  (uint16_t)gi, 0u, 0u,
                                  CP_WAW, CP_DAGGER_ALIF,
                                  g->byte_start, g->byte_end,
                                  false, false)) {
                    return -1;
                }
            }
            if (g->base_cp == CP_SAD && (g->marks & (GM_MIDWORD_HIGH_SEEN | GM_SMALL_LOW_SEEN)) != 0u) {
                /* `2:245 وَيَبْصُۜطُ`, `7:69 بَصْۜطَةً` (ص silent -> س), `52:37 ٱلْمُصَۣيْطِرُونَ` */
                uint32_t seen_cp = (g->marks & GM_MIDWORD_HIGH_SEEN) ? CP_WAQF_SAKTAH : CP_SMALL_LOW_SEEN;
                if (!qt_push_rule(a, Q4_TAJWEED_SILENT_LETTER,
                                  w->word_index, w->word_index, w->line_index,
                                  (uint16_t)gi, 0u, 0u,
                                  CP_SAD, seen_cp,
                                  g->byte_start, g->byte_end,
                                  false, false)) {
                    return -1;
                }
            }

            /* C2. Dagger Alif (U+0670)
             *     BUG-05 FIX: Suppress when GM_MADDAH upgrades to Muttasil/Munfasil/Lazim,
             *                 when upgraded to Madd Arid at stop, OR when word-final
             *                 before Alif Wasla `ٱ` (Iltaqa al-Sakinayn)! */
            if ((g->marks & GM_DAGGER_ALIF) != 0u &&
                (g->marks & GM_MADDAH) == 0u &&
                !qt_is_arid_madd_position(wd, gi)) {
                bool dropped_iltaqa = false;
                if (gi + 1u == wd->n_graphemes &&
                    !wd->ends_with_stop_boundary &&
                    wi + 1u < a->word_count &&
                    details->items[wi + 1u].n_graphemes > 0u &&
                    details->items[wi + 1u].graphemes[0].base_cp == CP_ALIF_WASLA) {
                    dropped_iltaqa = true;
                }
                if (!dropped_iltaqa) {
                    if (!qt_push_rule(a, Q4_TAJWEED_DAGGER_ALIF,
                                      w->word_index, w->word_index, w->line_index,
                                      (uint16_t)gi, 2u, 2u,
                                      CP_DAGGER_ALIF, g->base_cp,
                                      g->byte_start, g->byte_end,
                                      false, false)) {
                        return -1;
                    }
                }
            }

            /* C3. Mad Silah Sughra / Kubra (word-final `ه` + ۥ/ۦ)
             *     AND MISS-15 Mid-Word / Non-`ه` Small Waw/Yeh Madd Tabi'i / Tamkeen */
            if ((g->marks & (GM_SMALL_WAW | GM_SMALL_YA)) != 0u) {
                if (g->base_cp == CP_HEH && gi + 1u == wd->n_graphemes) {
                    bool cross = false;
                    bool cross_waqf = false;
                    uint32_t tgt_wi = w->word_index;
                    const qt_grapheme_t *ng = qt_next_conditioning_grapheme(
                        a, details, wi, gi, false, &cross, &cross_waqf, &tgt_wi);
                    bool has_maddah = (g->marks & GM_MADDAH) != 0u;
                    bool next_is_hamza = (ng != NULL && qt_is_hamza_qat_grapheme(ng));
                    bool is_kubra = (has_maddah || next_is_hamza);
                    uint32_t silah_cp = (g->marks & GM_SMALL_WAW) ? CP_SMALL_WAW : CP_SMALL_YEH;
                    if (!qt_push_rule(a,
                                      is_kubra ? Q4_TAJWEED_MAD_SILAH_KUBRA
                                               : Q4_TAJWEED_MAD_SILAH_SUGHRA,
                                      w->word_index,
                                      (is_kubra && cross) ? tgt_wi : w->word_index,
                                      w->line_index,
                                      (uint16_t)gi,
                                      is_kubra ? 4u : 2u,
                                      is_kubra ? 5u : 2u,
                                      silah_cp,
                                      (ng != NULL) ? ng->base_cp : 0u,
                                      g->byte_start, g->byte_end,
                                      cross, cross_waqf)) {
                        return -1;
                    }
                    continue;
                } else if ((g->marks & GM_MADDAH) == 0u && !qt_is_arid_madd_position(wd, gi)) {
                    /* MISS-15: Mid-word / non-`ه` U+06E5/U+06E6 (`إِبْرَٰهِۦمَ`, `دَاوُۥدَ`,
                     * `ٱلنَّبِيِّۦنَ`, `يُحْىِۦ`, `إِۦلَٰفِهِمْ`, `وُۥرِىَ`, `يَلْوُۥنَ`, `ٱلْمَوْءُۥدَةُ`) */
                    bool dropped_iltaqa = (gi + 1u == wd->n_graphemes &&
                                           !wd->ends_with_stop_boundary &&
                                           wi + 1u < a->word_count &&
                                           details->items[wi + 1u].n_graphemes > 0u &&
                                           details->items[wi + 1u].graphemes[0].base_cp == CP_ALIF_WASLA);
                    if (!dropped_iltaqa) {
                        bool is_tamkeen = ((g->marks & GM_SMALL_YA) != 0u) &&
                                          qt_is_yeh_like(g->base_cp) &&
                                          (g->marks & GM_KASRA) != 0u;
                        uint32_t sm_cp = (g->marks & GM_SMALL_WAW) ? CP_SMALL_WAW : CP_SMALL_YEH;
                        if (!qt_push_rule(a,
                                          is_tamkeen ? Q4_TAJWEED_MAD_TAMKEEN : Q4_TAJWEED_MAD_TABII,
                                          w->word_index, w->word_index, w->line_index,
                                          (uint16_t)gi, 2u, 2u,
                                          sm_cp, g->base_cp,
                                          g->byte_start, g->byte_end,
                                          false, false)) {
                            return -1;
                        }
                    }
                }
            }

            /* C4. Madd Rules (Lazim / Farq / Harfi / Muttasil / Munfasil / Arid / Leen / Badal / Iwad) */
            {
                bool has_explicit_maddah = (g->marks & GM_MADDAH) != 0u;
                bool is_natural_madd_letter = qt_is_natural_madd_grapheme(wd, gi);
                bool emitted_major_madd = false;

                if (has_explicit_maddah || is_natural_madd_letter) {
                    if (!is_muqattaat && qt_is_madd_carrier(g)) {
                        bool cross = false;
                        bool cross_waqf = false;
                        uint32_t tgt_wi = w->word_index;
                        size_t lookup_gi = gi;
                        if (g->base_cp == CP_WAW &&
                            gi + 1u < wd->n_graphemes &&
                            gi + 2u == wd->n_graphemes &&
                            wd->graphemes[gi + 1u].base_cp == CP_ALEF &&
                            ((wd->graphemes[gi + 1u].marks & GM_ROUNDED_ZERO) != 0u ||
                             (wd->graphemes[gi + 1u].marks &
                              (GM_ANY_VOWEL_OR_TANWEEN | GM_SHADDA | GM_SUKUN |
                               GM_HAMZA_ABOVE | GM_HAMZA_BELOW | GM_MADDAH)) == 0u)) {
                            lookup_gi = gi + 1u;
                        }
                        const qt_grapheme_t *ng = qt_next_conditioning_grapheme(
                            a, details, wi, lookup_gi, false, &cross, &cross_waqf, &tgt_wi);
                        uint32_t trig_m = has_explicit_maddah
                            ? ((g->base_cp == CP_ALEF_MADDA) ? CP_ALEF_MADDA : CP_MADDAH_ABOVE)
                            : g->base_cp;

                        /* BUG-03 FIX: Detect ALL 4 Mad al-Farq (`6:143, 6:144 ءَآلذَّكَرَيْنِ`,
                         * `10:59, 27:59 ءَآللَّهُ`) where silent Lam sits between `آ` and Shadda! */
                        bool is_mad_al_farq =
                            has_explicit_maddah && ng != NULL && !cross &&
                            ng->base_cp == CP_LAM &&
                            (ng->marks & (GM_ANY_VOWEL_OR_TANWEEN | GM_SHADDA | GM_SUKUN)) == 0u &&
                            (lookup_gi + 2u < wd->n_graphemes) &&
                            ((wd->graphemes[lookup_gi + 2u].marks & GM_SHADDA) != 0u);

                        if (has_explicit_maddah && ng != NULL && !cross &&
                            ((ng->marks & (GM_SHADDA | GM_SUKUN)) != 0u || is_mad_al_farq)) {
                            const qt_grapheme_t *end_g = is_mad_al_farq
                                ? &wd->graphemes[lookup_gi + 2u] : ng;
                            emitted_major_madd = true;
                            if (!qt_push_rule(a, Q4_TAJWEED_MAD_LAZIM,
                                              w->word_index, w->word_index, w->line_index,
                                              (uint16_t)gi, 6u, 6u,
                                              trig_m, end_g->base_cp,
                                              g->byte_start, end_g->byte_end,
                                              false, false)) {
                                return -1;
                            }
                        } else if (ng != NULL && !cross && qt_is_hamza_qat_grapheme(ng)) {
                            bool is_munfasil_hukmi =
                                (gi == 0u && (g->base_cp == CP_YEH || g->base_cp == CP_HEH) &&
                                 (g->marks & GM_DAGGER_ALIF) != 0u);
                            emitted_major_madd = true;
                            if (!qt_push_rule(a,
                                              is_munfasil_hukmi ? Q4_TAJWEED_MAD_MUNFASIL
                                                                : Q4_TAJWEED_MAD_MUTTASIL,
                                              w->word_index, w->word_index, w->line_index,
                                              (uint16_t)gi, 4u, 5u,
                                              trig_m, ng->base_cp,
                                              g->byte_start, ng->byte_end,
                                              false, false)) {
                                return -1;
                            }
                        } else if (ng != NULL && cross && qt_is_hamza_qat_grapheme(ng)) {
                            emitted_major_madd = true;
                            if (!qt_push_rule(a, Q4_TAJWEED_MAD_MUNFASIL,
                                              w->word_index, tgt_wi, w->line_index,
                                              (uint16_t)gi, 4u, 5u,
                                              trig_m, ng->base_cp,
                                              g->byte_start, g->byte_end,
                                              true, cross_waqf)) {
                                return -1;
                            }
                        }
                    } else if (is_muqattaat && has_explicit_maddah &&
                               qt_is_harfi_muqattaat_letter(g->base_cp)) {
                        /* Mad Lazim Harfi on Muqatta'at: `عٓ` is 4-6 harakat (MISS-17), others 6! */
                        uint8_t hmin = (g->base_cp == CP_AIN) ? 4u : 6u;
                        emitted_major_madd = true;
                        if (!qt_push_rule(a, Q4_TAJWEED_MAD_LAZIM,
                                          w->word_index, w->word_index, w->line_index,
                                          (uint16_t)gi, hmin, 6u,
                                          CP_MADDAH_ABOVE, g->base_cp,
                                          g->byte_start, g->byte_end,
                                          false, false)) {
                            return -1;
                        }
                    }
                }

                /* MISS-17: Muqatta'at `حي طهر` (2 harakat Mad Tabi'i Harfi) */
                if (!emitted_major_madd && is_muqattaat && !has_explicit_maddah &&
                    qt_is_hayy_tahr_letter(g->base_cp)) {
                    if (!qt_push_rule(a, Q4_TAJWEED_MAD_TABII,
                                      w->word_index, w->word_index, w->line_index,
                                      (uint16_t)gi, 2u, 2u,
                                      g->base_cp, 0u,
                                      g->byte_start, g->byte_end,
                                      false, false)) {
                        return -1;
                    }
                }

                /* MISS-12: Madd al-Arid lil-Sukun (2, 4, or 6 harakat at stop boundary) */
                if (!emitted_major_madd && !is_muqattaat && qt_is_arid_madd_position(wd, gi)) {
                    const qt_grapheme_t *last_g = &wd->graphemes[gi + 1u];
                    if (!qt_push_rule(a, Q4_TAJWEED_MAD_ARID_LIL_SUKUN,
                                      w->word_index, w->word_index, w->line_index,
                                      (uint16_t)gi, 2u, 6u,
                                      g->base_cp, last_g->base_cp,
                                      g->byte_start, last_g->byte_end,
                                      false, false)) {
                        return -1;
                    }
                    emitted_major_madd = true;
                }

                /* MISS-12b: Madd al-Leen (2, 4, or 6 harakat at stop: Fatha + sakin وْ/يْ + 1 final consonant) */
                if (!emitted_major_madd && !is_muqattaat &&
                    wd->ends_with_stop_boundary &&
                    gi > 0u && gi + 2u == wd->n_graphemes &&
                    (g->base_cp == CP_WAW || qt_is_yeh_like(g->base_cp)) &&
                    (g->marks & GM_SUKUN) != 0u &&
                    (g->marks & (GM_ANY_VOWEL_OR_TANWEEN | GM_SHADDA | GM_MADDAH |
                                 GM_HAMZA_ABOVE | GM_HAMZA_BELOW | GM_ROUNDED_ZERO | GM_RECT_ZERO)) == 0u &&
                    (wd->graphemes[gi - 1u].marks & GM_FATHA) != 0u) {
                    const qt_grapheme_t *last_g = &wd->graphemes[gi + 1u];
                    if ((last_g->marks & (GM_ROUNDED_ZERO | GM_RECT_ZERO)) == 0u &&
                        !((last_g->marks & GM_FATHATAN) != 0u && last_g->base_cp != CP_TEH_MARBUTA)) {
                        if (!qt_push_rule(a, Q4_TAJWEED_MAD_LEEN,
                                          w->word_index, w->word_index, w->line_index,
                                          (uint16_t)gi, 2u, 6u,
                                          g->base_cp, last_g->base_cp,
                                          g->byte_start, last_g->byte_end,
                                          false, false)) {
                            return -1;
                        }
                        emitted_major_madd = true;
                    }
                }

                /* MISS-17: Madd Badal (2 harakat: Hamza + natural Madd letter `ءَامَنُوا۟`, `إِيمَٰنًا`, `أُوتُوا۟`) */
                if (!emitted_major_madd && !is_muqattaat && gi > 0u && is_natural_madd_letter &&
                    qt_is_hamza_qat_grapheme(&wd->graphemes[gi - 1u])) {
                    if (!qt_push_rule(a, Q4_TAJWEED_MAD_BADAL,
                                      w->word_index, w->word_index, w->line_index,
                                      (uint16_t)gi, 2u, 2u,
                                      g->base_cp, wd->graphemes[gi - 1u].base_cp,
                                      wd->graphemes[gi - 1u].byte_start, g->byte_end,
                                      false, false)) {
                        return -1;
                    }
                }
            }

            /* MISS-17: Madd Iwad (2 harakat at stop on word-final Fathatan, excluding Ta Marbutah `ةً`) */
            if (wd->ends_with_stop_boundary &&
                (g->marks & GM_FATHATAN) != 0u &&
                g->base_cp != CP_TEH_MARBUTA) {
                bool at_word_end = (gi + 1u == wd->n_graphemes) ||
                                   (gi + 2u == wd->n_graphemes &&
                                    (wd->graphemes[gi + 1u].base_cp == CP_ALEF ||
                                     wd->graphemes[gi + 1u].base_cp == CP_ALEF_MAKSURA) &&
                                    (wd->graphemes[gi + 1u].marks & (GM_ANY_SHORT_VOWEL | GM_SHADDA)) == 0u);
                if (at_word_end) {
                    size_t end_b = (gi + 2u == wd->n_graphemes)
                        ? wd->graphemes[gi + 1u].byte_end : g->byte_end;
                    if (!qt_push_rule(a, Q4_TAJWEED_MAD_IWAD,
                                      w->word_index, w->word_index, w->line_index,
                                      (uint16_t)gi, 2u, 2u,
                                      CP_FATHATAN, g->base_cp,
                                      g->byte_start, end_b,
                                      false, false)) {
                        return -1;
                    }
                }
            }

            /* C5. Ghunnah Mushaddadah (`نّ` / `مّ`, excluding word-initial Idgham-shadda) */
            if ((g->base_cp == CP_NOON || g->base_cp == CP_MEEM) &&
                (g->marks & GM_SHADDA) != 0u &&
                gi > 0u) {
                if (!qt_push_rule(a, Q4_TAJWEED_GHUNNAH_MUSHADDADAH,
                                  w->word_index, w->word_index, w->line_index,
                                  (uint16_t)gi, 2u, 2u,
                                  g->base_cp, CP_SHADDA,
                                  g->byte_start, g->byte_end,
                                  false, false)) {
                    return -1;
                }
            }

            /* C6. Noon Sakinah & Tanween Rules (BUG-04 Saktah + BUG-07 U+06E8 Small High Noon!) */
            {
                bool has_tanween = (g->marks & GM_ANY_TANWEEN) != 0u;
                bool has_iqlab_mark = (g->marks & GM_ANY_IQLAB_MEEM) != 0u;
                bool has_small_high_noon = (g->marks & GM_SMALL_HIGH_NOON) != 0u;
                bool is_noon_sakinah = false;
                bool is_single_vowel_iqlab = false;

                if (g->base_cp == CP_NOON &&
                    (g->marks & (GM_ANY_VOWEL_OR_TANWEEN | GM_SHADDA | GM_MADDAH)) == 0u) {
                    if ((g->marks & (GM_SUKUN | GM_ANY_IQLAB_MEEM)) != 0u) {
                        is_noon_sakinah = true;
                    } else if (gi > 0u && wd->has_any_haraka) {
                        is_noon_sakinah = true;
                    }
                }

                if (!is_noon_sakinah && !has_tanween && has_iqlab_mark) {
                    if ((g->marks & GM_ANY_SHORT_VOWEL) != 0u) {
                        is_single_vowel_iqlab = true;
                    } else if (gi > 0u && gi + 1u == wd->n_graphemes &&
                               (g->base_cp == CP_ALEF || g->base_cp == CP_ALEF_MAKSURA) &&
                               (wd->graphemes[gi - 1u].marks & GM_FATHA) != 0u) {
                        is_single_vowel_iqlab = true;
                    }
                }

                if (is_noon_sakinah || has_tanween || is_single_vowel_iqlab || has_small_high_noon) {
                    bool cross = false;
                    bool cross_waqf = false;
                    uint32_t tgt_wi = w->word_index;
                    const qt_grapheme_t *ng = qt_next_conditioning_grapheme(
                        a, details, wi, gi, (has_tanween || is_single_vowel_iqlab),
                        &cross, &cross_waqf, &tgt_wi);

                    /* BUG-04 FIX: Respect stripped-Saktah explicit sukun on `75:27 مَنْ رَاقٍ` */
                    if (cross && is_noon_sakinah && qt_is_stripped_saktah_pair(a, details, wi, gi)) {
                        ng = NULL;
                    }

                    q4_tajweed_rule_type_t rtype = Q4_TAJWEED_NONE;
                    uint8_t hmin = 0u, hmax = 0u;
                    uint32_t trig_cp = has_small_high_noon
                        ? CP_SMALL_HIGH_NOON
                        : (is_noon_sakinah
                            ? CP_NOON
                            : (has_iqlab_mark ? ((g->marks & GM_IQLAB_HIGH_MEEM) ? CP_SMALL_HIGH_MEEM : CP_SMALL_LOW_MEEM)
                                              : g->base_cp));
                    uint32_t ctx_cp = (ng != NULL) ? ng->base_cp : 0u;

                    if ((is_noon_sakinah && has_iqlab_mark) ||
                        (is_single_vowel_iqlab && (ng == NULL || ng->base_cp == CP_BEH)) ||
                        (ng != NULL && ng->base_cp == CP_BEH)) {
                        rtype = Q4_TAJWEED_IQLAB;
                        hmin = 2u;
                        hmax = 2u;
                        if (has_iqlab_mark) {
                            trig_cp = (g->marks & GM_IQLAB_HIGH_MEEM) ? CP_SMALL_HIGH_MEEM : CP_SMALL_LOW_MEEM;
                        }
                    } else if (ng != NULL) {
                        if (ng->base_cp == CP_ALIF_WASLA) {
                            rtype = Q4_TAJWEED_NONE;
                        } else if (qt_is_izhar_halqi_grapheme(ng)) {
                            rtype = Q4_TAJWEED_IZHAR_HALQI;
                        } else if (qt_is_idgham_ghunnah_letter(ng->base_cp)) {
                            if (!cross && (is_noon_sakinah || has_small_high_noon)) {
                                rtype = Q4_TAJWEED_IZHAR_MUTLAQ;
                            } else if (cross) {
                                rtype = Q4_TAJWEED_IDGHAM_GHUNNAH;
                                hmin = 2u;
                                hmax = 2u;
                            }
                        } else if (qt_is_idgham_no_ghunnah_letter(ng->base_cp)) {
                            if (cross) {
                                rtype = Q4_TAJWEED_IDGHAM_NO_GHUNNAH;
                            }
                        } else if (qt_is_ikhfa_haqiqi_letter(ng->base_cp)) {
                            rtype = Q4_TAJWEED_IKHFA_HAQIQI;
                            hmin = 2u;
                            hmax = 2u;
                        }
                    }

                    if (rtype != Q4_TAJWEED_NONE) {
                        if (!qt_push_rule(a, rtype,
                                          w->word_index, tgt_wi, w->line_index,
                                          (uint16_t)gi, hmin, hmax,
                                          trig_cp, ctx_cp,
                                          g->byte_start, g->byte_end,
                                          cross, cross_waqf)) {
                            return -1;
                        }
                    }
                }
            }

            /* C7. Meem Sakinah Rules (`أحكام الميم الساكنة`) */
            if (g->base_cp == CP_MEEM &&
                (g->marks & (GM_ANY_VOWEL_OR_TANWEEN | GM_SHADDA | GM_MADDAH)) == 0u &&
                ((g->marks & GM_SUKUN) != 0u || (gi > 0u && wd->has_any_haraka))) {
                bool cross = false;
                bool cross_waqf = false;
                uint32_t tgt_wi = w->word_index;
                const qt_grapheme_t *ng = qt_next_conditioning_grapheme(
                    a, details, wi, gi, false, &cross, &cross_waqf, &tgt_wi);
                if (ng != NULL && ng->base_cp != CP_ALIF_WASLA) {
                    q4_tajweed_rule_type_t mrule;
                    uint8_t hmin = 0u, hmax = 0u;
                    if (ng->base_cp == CP_BEH && cross) {
                        mrule = Q4_TAJWEED_IKHFA_SHAFAWI;
                        hmin = 2u;
                        hmax = 2u;
                    } else if (ng->base_cp == CP_MEEM) {
                        mrule = Q4_TAJWEED_IDGHAM_SHAFAWI;
                        hmin = 2u;
                        hmax = 2u;
                    } else {
                        mrule = Q4_TAJWEED_IZHAR_SHAFAWI;
                    }
                    if (!qt_push_rule(a, mrule,
                                      w->word_index, tgt_wi, w->line_index,
                                      (uint16_t)gi, hmin, hmax,
                                      CP_MEEM, ng->base_cp,
                                      g->byte_start, g->byte_end,
                                      cross, cross_waqf)) {
                        return -1;
                    }
                }
            }

            /* C7b. MISS-09 Idgham Mutajanisayn (7 pairs), MISS-10 Idgham Mutaqaribayn,
             *      and MISS-11 Idgham Mutamathilayn (bare consonant in vocalized Uthmani) */
            if (wd->has_any_haraka &&
                (g->marks & (GM_ANY_VOWEL_OR_TANWEEN | GM_SHADDA | GM_SUKUN |
                             GM_MADDAH | GM_ROUNDED_ZERO | GM_RECT_ZERO |
                             GM_ANY_IQLAB_MEEM | GM_SMALL_HIGH_NOON)) == 0u &&
                g->base_cp != CP_ALEF && g->base_cp != CP_ALIF_WASLA &&
                g->base_cp != CP_NOON && g->base_cp != CP_MEEM &&
                (int)gi != definite_lam_idx &&
                !(jalalah_lam_idx >= 0 && (int)gi == jalalah_lam_idx - 1)) {
                bool cross = false;
                bool cross_waqf = false;
                uint32_t tgt_wi = w->word_index;
                const qt_grapheme_t *ng = qt_next_conditioning_grapheme(
                    a, details, wi, gi, false, &cross, &cross_waqf, &tgt_wi);

                if (ng != NULL) {
                    bool ng_shadda = (ng->marks & GM_SHADDA) != 0u;
                    bool matched_idgham = false;

                    /* MISS-09: Idgham Mutajanisayn (7 classical Hafs pairs) */
                    if ((g->base_cp == CP_DAL && ng->base_cp == CP_TEH && ng_shadda) ||
                        (g->base_cp == CP_TEH && ng->base_cp == CP_DAL && ng_shadda) ||
                        (g->base_cp == CP_TEH && ng->base_cp == CP_TAH && ng_shadda) ||
                        (g->base_cp == CP_TAH && ng->base_cp == CP_TEH && !cross && (ng->marks & GM_ANY_SHORT_VOWEL) != 0u) ||
                        (g->base_cp == CP_THAL && ng->base_cp == CP_ZAH && ng_shadda) ||
                        (g->base_cp == CP_THEH && ng->base_cp == CP_THAL && ng_shadda) ||
                        (g->base_cp == CP_BEH && ng->base_cp == CP_MEEM && ng_shadda && cross)) {
                        bool is_baa_meem = (g->base_cp == CP_BEH && ng->base_cp == CP_MEEM);
                        matched_idgham = true;
                        if (!qt_push_rule(a, Q4_TAJWEED_IDGHAM_MUTAJANISAYN,
                                          w->word_index, tgt_wi, w->line_index,
                                          (uint16_t)gi,
                                          is_baa_meem ? 2u : 0u,
                                          is_baa_meem ? 2u : 0u,
                                          g->base_cp, ng->base_cp,
                                          g->byte_start, cross ? g->byte_end : ng->byte_end,
                                          cross, cross_waqf)) {
                            return -1;
                        }
                        /* `11:42 ٱرْكَب مَّعَنَا`: ب→مّ carries full 2h nasal Ghunnah on مّ! */
                        if (is_baa_meem && wi + 1u < a->word_count) {
                            const q4_quran_word_t *nw = &a->words[wi + 1u];
                            if (!qt_push_rule(a, Q4_TAJWEED_GHUNNAH_MUSHADDADAH,
                                              nw->word_index, nw->word_index, nw->line_index,
                                              0u, 2u, 2u,
                                              CP_MEEM, CP_SHADDA,
                                              ng->byte_start, ng->byte_end,
                                              false, false)) {
                                return -1;
                            }
                        }
                    }

                    /* MISS-10: Idgham Mutaqaribayn (`ل → رّ` cross-word excl. 83:14 Saktah; `ق → كّ` intra-word 77:20) */
                    if (!matched_idgham &&
                        ((g->base_cp == CP_LAM && ng->base_cp == CP_REH && cross && ng_shadda &&
                          !qt_is_stripped_saktah_pair(a, details, wi, gi)) ||
                         (g->base_cp == CP_QAF && ng->base_cp == CP_KAF && !cross && ng_shadda))) {
                        matched_idgham = true;
                        if (!qt_push_rule(a, Q4_TAJWEED_IDGHAM_MUTAQARIBAYN,
                                          w->word_index, tgt_wi, w->line_index,
                                          (uint16_t)gi, 0u, 0u,
                                          g->base_cp, ng->base_cp,
                                          g->byte_start, cross ? g->byte_end : ng->byte_end,
                                          cross, cross_waqf)) {
                            return -1;
                        }
                    }

                    /* MISS-11: Idgham Mutamathilayn (identical bare consonant -> shadda consonant,
                     *          excluding homorganic Madd vowels و/ي) */
                    if (!matched_idgham && ng_shadda && g->base_cp == ng->base_cp &&
                        !qt_is_natural_madd_grapheme(wd, gi)) {
                        if (!qt_push_rule(a, Q4_TAJWEED_IDGHAM_MUTAMATHILAYN,
                                          w->word_index, tgt_wi, w->line_index,
                                          (uint16_t)gi, 0u, 0u,
                                          g->base_cp, ng->base_cp,
                                          g->byte_start, cross ? g->byte_end : ng->byte_end,
                                          cross, cross_waqf)) {
                            return -1;
                        }
                    }
                }
            }

            /* C8. Qalqalah (`قطب جد`: Sughra / Kubra / Akbar) */
            if (qt_is_qalqalah_letter(g->base_cp)) {
                bool is_word_final = (gi + 1u == wd->n_graphemes);
                bool has_sukun = (g->marks & GM_SUKUN) != 0u;
                bool has_shadda = (g->marks & GM_SHADDA) != 0u;
                bool has_fathatan = (g->marks & GM_FATHATAN) != 0u;

                if (!is_word_final && has_sukun) {
                    if (!qt_push_rule(a, Q4_TAJWEED_QALQALAH_SUGHRA,
                                      w->word_index, w->word_index, w->line_index,
                                      (uint16_t)gi, 0u, 0u,
                                      g->base_cp, CP_SUKUN,
                                      g->byte_start, g->byte_end,
                                      false, false)) {
                        return -1;
                    }
                } else if (is_word_final && wd->ends_with_stop_boundary && !has_fathatan) {
                    if (has_shadda) {
                        if (!qt_push_rule(a, Q4_TAJWEED_QALQALAH_AKBAR,
                                          w->word_index, w->word_index, w->line_index,
                                          (uint16_t)gi, 0u, 0u,
                                          g->base_cp, CP_SHADDA,
                                          g->byte_start, g->byte_end,
                                          false, false)) {
                            return -1;
                        }
                    } else if (has_sukun || wd->has_any_haraka) {
                        if (!qt_push_rule(a, Q4_TAJWEED_QALQALAH_KUBRA,
                                          w->word_index, w->word_index, w->line_index,
                                          (uint16_t)gi, 0u, 0u,
                                          g->base_cp, 0u,
                                          g->byte_start, g->byte_end,
                                          false, false)) {
                            return -1;
                        }
                    }
                } else if (is_word_final && has_sukun) {
                    if (!qt_push_rule(a, Q4_TAJWEED_QALQALAH_SUGHRA,
                                      w->word_index, w->word_index, w->line_index,
                                      (uint16_t)gi, 0u, 0u,
                                      g->base_cp, CP_SUKUN,
                                      g->byte_start, g->byte_end,
                                      false, false)) {
                        return -1;
                    }
                }
            }

            /* C9. Ra Tafkheem / Tarqeeq — BUG-06 FIX: Waqf-Aware + Imalah + 6 Dual-Permissible Words! */
            if (g->base_cp == CP_REH && wd->has_any_haraka) {
                uint32_t rctx = 0u;
                q4_tajweed_rule_type_t rrule = qt_classify_ra(wd, gi, &rctx);
                if (rrule != Q4_TAJWEED_NONE) {
                    if (!qt_push_rule(a, rrule,
                                      w->word_index, w->word_index, w->line_index,
                                      (uint16_t)gi, 0u, 0u,
                                      CP_REH, rctx,
                                      g->byte_start, g->byte_end,
                                      false, false)) {
                        return -1;
                    }
                }

                /* Waqf ruling on word-final `ر` when stop-boundary changes Wasl Tafkheem <-> Tarqeeq */
                if (gi + 1u == wd->n_graphemes && wd->ends_with_stop_boundary &&
                    (g->marks & GM_FATHATAN) == 0u && (g->marks & GM_SUKUN) == 0u) {
                    uint32_t wctx = 0u;
                    q4_tajweed_rule_type_t wrule = qt_classify_sakinah_ra(wd, gi, false, &wctx);
                    if (wrule == Q4_TAJWEED_RA_TAFKHEEM && rrule == Q4_TAJWEED_RA_TARQEEQ) {
                        /* e.g. `103:1 وَٱلْعَصْرِ`, `89:1 وَٱلْفَجْرِ`, `97:1 ٱلْقَدْرِ` */
                        if (!qt_push_rule(a, Q4_TAJWEED_RA_TAFKHEEM_WAQF,
                                          w->word_index, w->word_index, w->line_index,
                                          (uint16_t)gi, 0u, 0u,
                                          CP_REH, wctx,
                                          g->byte_start, g->byte_end,
                                          false, false)) {
                            return -1;
                        }
                    } else if (wrule == Q4_TAJWEED_RA_TARQEEQ && rrule == Q4_TAJWEED_RA_TAFKHEEM) {
                        /* e.g. `2:20`/`67:1 قَدِيرٌ`, `خَبِيرٌ`, `بَصِيرٌ` */
                        if (!qt_push_rule(a, Q4_TAJWEED_RA_TARQEEQ_WAQF,
                                          w->word_index, w->word_index, w->line_index,
                                          (uint16_t)gi, 0u, 0u,
                                          CP_REH, wctx,
                                          g->byte_start, g->byte_end,
                                          false, false)) {
                            return -1;
                        }
                    }
                }

                /* 6 Classical dual-permissible Hafs Ra words */
                if (qt_is_dual_allowed_ra(wd, gi)) {
                    if (!qt_push_rule(a, Q4_TAJWEED_RA_DUAL_ALLOWED,
                                      w->word_index, w->word_index, w->line_index,
                                      (uint16_t)gi, 0u, 0u,
                                      CP_REH, 0u,
                                      g->byte_start, g->byte_end,
                                      false, false)) {
                        return -1;
                    }
                }
            }
        }

        /* D. Sajdah Tilawah event (U+06E9 `۩`, catches all 15 incl. `22:77`!) */
        if (wd->has_sajdah_mark) {
            if (!qt_push_rule(a, Q4_TAJWEED_SAJDAH_TILAWAH,
                              w->word_index, w->word_index, w->line_index,
                              (wd->n_graphemes > 0u) ? (uint16_t)(wd->n_graphemes - 1u) : 0u,
                              0u, 0u,
                              CP_PLACE_OF_SAJDAH, 0u,
                              wd->sajdah_byte_start, wd->sajdah_byte_end,
                              false, false)) {
                return -1;
            }
        }
    }
    return 0;
}

/* =========================================================================
 * 8. Public Lifecycle & Entry Points
 * ========================================================================= */

void q4_quran_analysis_init(q4_quran_analysis_t *analysis) {
    if (!analysis) return;
    memset(analysis, 0, sizeof(*analysis));
}

void q4_quran_analysis_free(q4_quran_analysis_t *analysis) {
    if (!analysis) return;
    free(analysis->words);
    free(analysis->waqfs);
    free(analysis->rules);
    memset(analysis, 0, sizeof(*analysis));
}

static void qt_reset_counts(q4_quran_analysis_t *a) {
    a->word_count = 0u;
    a->waqf_count = 0u;
    a->rule_count = 0u;
    a->line_count = 0u;
    a->ayah_marker_count = 0u;
    a->sajdah_count = 0u;
    a->malformed_utf8_count = 0u;
    a->truncated_flags = Q4_QURAN_TRUNC_NONE;
    a->legacy_kfgqpc_normalized = false;
    memset(a->rule_histogram, 0, sizeof(a->rule_histogram));
    memset(a->waqf_histogram, 0, sizeof(a->waqf_histogram));
}

int q4_quran_analyze_uthmani(const char *utf8_text,
                             size_t utf8_len,
                             q4_quran_analysis_t *out) {
    qt_detail_vec_t details;
    int rc;

    if (!out) return -1;
    if (!utf8_text && utf8_len > 0u) return -1;

    qt_reset_counts(out);
    if (utf8_len == 0u) {
        return 0;
    }

    memset(&details, 0, sizeof(details));
    rc = qt_tokenize_uthmani(utf8_text, utf8_len, out, &details);
    if (rc == 0) {
        rc = qt_run_tajweed_rules(out, &details);
    }
    free(details.items);
    if (rc != 0) {
        qt_reset_counts(out);
        return -1;
    }
    return 0;
}

int q4_quran_analyze_uthmani_cstr(const char *utf8_cstr,
                                  q4_quran_analysis_t *out) {
    if (!utf8_cstr || !out) return -1;
    return q4_quran_analyze_uthmani(utf8_cstr, strlen(utf8_cstr), out);
}

const q4_quran_word_t *q4_quran_find_word(const q4_quran_analysis_t *analysis,
                                          uint32_t word_index) {
    if (!analysis || word_index == 0u || (size_t)word_index > analysis->word_count) {
        return NULL;
    }
    return &analysis->words[word_index - 1u];
}

const q4_quran_word_t *q4_quran_find_line_word(const q4_quran_analysis_t *analysis,
                                               uint32_t line_index,
                                               uint32_t word_in_line) {
    if (!analysis || line_index == 0u || word_in_line == 0u) {
        return NULL;
    }
    for (size_t i = 0u; i < analysis->word_count; i++) {
        const q4_quran_word_t *w = &analysis->words[i];
        if (w->line_index == line_index && w->word_in_line == word_in_line) {
            return w;
        }
        if (w->line_index > line_index) {
            break;
        }
    }
    return NULL;
}

/* =========================================================================
 * 9. Metadata & Clean-Room 8-Color Mushaf Palette Tables
 * ========================================================================= */

const char *q4_quran_waqf_code(q4_quran_waqf_type_t type) {
    switch (type) {
        case Q4_WAQF_LAZIM:       return "waqf_lazim";
        case Q4_WAQF_MAMNU:       return "waqf_mamnu";
        case Q4_WAQF_JAIZ:        return "waqf_jaiz";
        case Q4_WAQF_WASL_AWLA:   return "waqf_wasl_awla";
        case Q4_WAQF_WAQF_AWLA:   return "waqf_waqf_awla";
        case Q4_WAQF_MUANAQAH:    return "waqf_muanaqah";
        case Q4_WAQF_SAKTAH_SEEN: return "waqf_saktah_seen";
        case Q4_WAQF_NONE:
        default:                  return "none";
    }
}

const char *q4_quran_waqf_name_ar(q4_quran_waqf_type_t type) {
    switch (type) {
        case Q4_WAQF_LAZIM:       return "\xd9\x88\xd9\x82\xd9\x81 \xd9\x84\xd8\xa7\xd8\xb2\xd9\x85";
        case Q4_WAQF_MAMNU:       return "\xd9\x88\xd9\x82\xd9\x81 \xd9\x85\xd9\x85\xd9\x86\xd9\x88\xd8\xb9 (\xd9\x84\xd8\xa7)";
        case Q4_WAQF_JAIZ:        return "\xd9\x88\xd9\x82\xd9\x81 \xd8\xac\xd8\xa7\xd8\xa6\xd8\xb2 \xd9\x85\xd8\xb3\xd8\xaa\xd9\x88\xd9\x8a \xd8\xa7\xd9\x84\xd8\xb7\xd8\xb1\xd9\x81\xd9\x8a\xd9\x86";
        case Q4_WAQF_WASL_AWLA:   return "\xd8\xb5\xd9\x84\xd9\x8a \xe2\x80\x94 \xd8\xa7\xd9\x84\xd9\x88\xd8\xb5\xd9\x84 \xd8\xa3\xd9\x88\xd9\x84\xd9\x89";
        case Q4_WAQF_WAQF_AWLA:   return "\xd9\x82\xd9\x84\xd9\x8a \xe2\x80\x94 \xd8\xa7\xd9\x84\xd9\x88\xd9\x82\xd9\x81 \xd8\xa3\xd9\x88\xd9\x84\xd9\x89";
        case Q4_WAQF_MUANAQAH:    return "\xd8\xaa\xd8\xb9\xd8\xa7\xd9\x86\xd9\x82 \xd8\xa7\xd9\x84\xd9\x88\xd9\x82\xd9\x81";
        case Q4_WAQF_SAKTAH_SEEN: return "\xd8\xb3\xd9\x83\xd8\xaa\xd8\xa9 / \xd8\xb3\xd9\x8a\xd9\x86 \xd8\xb5\xd8\xba\xd9\x8a\xd8\xb1\xd8\xa9";
        case Q4_WAQF_NONE:
        default:                  return "";
    }
}

const char *q4_quran_waqf_symbol(q4_quran_waqf_type_t type) {
    switch (type) {
        case Q4_WAQF_LAZIM:       return "\xdb\x98";
        case Q4_WAQF_MAMNU:       return "\xdb\x99";
        case Q4_WAQF_JAIZ:        return "\xdb\x9a";
        case Q4_WAQF_WASL_AWLA:   return "\xdb\x96";
        case Q4_WAQF_WAQF_AWLA:   return "\xdb\x97";
        case Q4_WAQF_MUANAQAH:    return "\xdb\x9b";
        case Q4_WAQF_SAKTAH_SEEN: return "\xdb\x9c";
        case Q4_WAQF_NONE:
        default:                  return "";
    }
}

const char *q4_quran_tajweed_code(q4_tajweed_rule_type_t rule) {
    switch (rule) {
        case Q4_TAJWEED_IQLAB:                return "iqlab";
        case Q4_TAJWEED_IZHAR_HALQI:          return "izhar_halqi";
        case Q4_TAJWEED_IZHAR_MUTLAQ:         return "izhar_mutlaq";
        case Q4_TAJWEED_IDGHAM_GHUNNAH:       return "idgham_ghunnah";
        case Q4_TAJWEED_IDGHAM_NO_GHUNNAH:    return "idgham_no_ghunnah";
        case Q4_TAJWEED_IKHFA_HAQIQI:         return "ikhfa_haqiqi";
        case Q4_TAJWEED_IKHFA_SHAFAWI:        return "ikhfa_shafawi";
        case Q4_TAJWEED_IDGHAM_SHAFAWI:       return "idgham_shafawi";
        case Q4_TAJWEED_IZHAR_SHAFAWI:        return "izhar_shafawi";
        case Q4_TAJWEED_GHUNNAH_MUSHADDADAH:  return "ghunnah_mushaddadah";
        case Q4_TAJWEED_QALQALAH_SUGHRA:      return "qalqalah_sughra";
        case Q4_TAJWEED_QALQALAH_KUBRA:       return "qalqalah_kubra";
        case Q4_TAJWEED_QALQALAH_AKBAR:       return "qalqalah_akbar";
        case Q4_TAJWEED_MAD_SILAH_SUGHRA:     return "mad_silah_sughra";
        case Q4_TAJWEED_MAD_SILAH_KUBRA:      return "mad_silah_kubra";
        case Q4_TAJWEED_MAD_LAZIM:            return "mad_lazim";
        case Q4_TAJWEED_MAD_MUTTASIL:         return "mad_muttasil";
        case Q4_TAJWEED_MAD_MUNFASIL:         return "mad_munfasil";
        case Q4_TAJWEED_DAGGER_ALIF:          return "dagger_alif";
        case Q4_TAJWEED_ALIF_WASLA:           return "alif_wasla";
        case Q4_TAJWEED_LAM_SHAMSIYYAH:       return "lam_shamsiyyah";
        case Q4_TAJWEED_LAM_QAMARIYYAH:       return "lam_qamariyyah";
        case Q4_TAJWEED_LAM_JALALAH_TAFKHEEM: return "lam_jalalah_tafkheem";
        case Q4_TAJWEED_LAM_JALALAH_TARQEEQ:  return "lam_jalalah_tarqeeq";
        case Q4_TAJWEED_RA_TAFKHEEM:          return "ra_tafkheem";
        case Q4_TAJWEED_RA_TARQEEQ:           return "ra_tarqeeq";
        case Q4_TAJWEED_IDGHAM_MUTAJANISAYN:  return "idgham_mutajanisayn";
        case Q4_TAJWEED_IDGHAM_MUTAQARIBAYN:  return "idgham_mutaqaribayn";
        case Q4_TAJWEED_IDGHAM_MUTAMATHILAYN: return "idgham_mutamathilayn";
        case Q4_TAJWEED_MAD_ARID_LIL_SUKUN:   return "mad_arid_lil_sukun";
        case Q4_TAJWEED_MAD_LEEN:             return "mad_leen";
        case Q4_TAJWEED_MAD_TABII:            return "mad_tabii";
        case Q4_TAJWEED_MAD_TAMKEEN:          return "mad_tamkeen";
        case Q4_TAJWEED_MAD_BADAL:            return "mad_badal";
        case Q4_TAJWEED_MAD_IWAD:             return "mad_iwad";
        case Q4_TAJWEED_SILENT_LETTER:        return "silent_letter";
        case Q4_TAJWEED_IMALAH:               return "imalah";
        case Q4_TAJWEED_ISHMAM:               return "ishmam";
        case Q4_TAJWEED_TASHEEL:              return "tasheel";
        case Q4_TAJWEED_RA_TAFKHEEM_WAQF:     return "ra_tafkheem_waqf";
        case Q4_TAJWEED_RA_TARQEEQ_WAQF:      return "ra_tarqeeq_waqf";
        case Q4_TAJWEED_RA_DUAL_ALLOWED:      return "ra_dual_allowed";
        case Q4_TAJWEED_ALIF_WASLA_IBTIDA:    return "alif_wasla_ibtida";
        case Q4_TAJWEED_SAJDAH_TILAWAH:       return "sajdah_tilawah";
        case Q4_TAJWEED_NONE:
        default:                              return "none";
    }
}

const char *q4_quran_tajweed_name_ar(q4_tajweed_rule_type_t rule) {
    switch (rule) {
        case Q4_TAJWEED_IQLAB:                return "\xd8\xa7\xd9\x84\xd8\xa5\xd9\x82\xd9\x84\xd8\xa7\xd8\xa8";
        case Q4_TAJWEED_IZHAR_HALQI:          return "\xd8\xa7\xd9\x84\xd8\xa5\xd8\xb8\xd9\x87\xd8\xa7\xd8\xb1 \xd8\xa7\xd9\x84\xd8\xad\xd9\x84\xd9\x82\xd9\x8a";
        case Q4_TAJWEED_IZHAR_MUTLAQ:         return "\xd8\xa7\xd9\x84\xd8\xa5\xd8\xb8\xd9\x87\xd8\xa7\xd8\xb1 \xd8\xa7\xd9\x84\xd9\x85\xd8\xb7\xd9\x84\xd9\x82";
        case Q4_TAJWEED_IDGHAM_GHUNNAH:       return "\xd8\xa7\xd9\x84\xd8\xa5\xd8\xaf\xd8\xba\xd8\xa7\xd9\x85 \xd8\xa8\xd8\xba\xd9\x86\xd8\xa9";
        case Q4_TAJWEED_IDGHAM_NO_GHUNNAH:    return "\xd8\xa7\xd9\x84\xd8\xa5\xd8\xaf\xd8\xba\xd8\xa7\xd9\x85 \xd8\xa8\xd8\xba\xd9\x8a\xd8\xb1 \xd8\xba\xd9\x86\xd8\xa9";
        case Q4_TAJWEED_IKHFA_HAQIQI:         return "\xd8\xa7\xd9\x84\xd8\xa5\xd8\xae\xd9\x81\xd8\xa7\xd8\xa1 \xd8\xa7\xd9\x84\xd8\xad\xd9\x82\xd9\x8a\xd9\x82\xd9\x8a";
        case Q4_TAJWEED_IKHFA_SHAFAWI:        return "\xd8\xa7\xd9\x84\xd8\xa5\xd8\xae\xd9\x81\xd8\xa7\xd8\xa1 \xd8\xa7\xd9\x84\xd8\xb4\xd9\x81\xd9\x88\xd9\x8a";
        case Q4_TAJWEED_IDGHAM_SHAFAWI:       return "\xd8\xa7\xd9\x84\xd8\xa5\xd8\xaf\xd8\xba\xd8\xa7\xd9\x85 \xd8\xa7\xd9\x84\xd8\xb4\xd9\x81\xd9\x88\xd9\x8a";
        case Q4_TAJWEED_IZHAR_SHAFAWI:        return "\xd8\xa7\xd9\x84\xd8\xa5\xd8\xb8\xd9\x87\xd8\xa7\xd8\xb1 \xd8\xa7\xd9\x84\xd8\xb4\xd9\x81\xd9\x88\xd9\x8a";
        case Q4_TAJWEED_GHUNNAH_MUSHADDADAH:  return "\xd8\xa7\xd9\x84\xd8\xba\xd9\x86\xd8\xa9 \xd8\xa7\xd9\x84\xd9\x85\xd8\xb4\xd8\xaf\xd8\xaf\xd8\xa9";
        case Q4_TAJWEED_QALQALAH_SUGHRA:      return "\xd8\xa7\xd9\x84\xd9\x82\xd9\x84\xd9\x82\xd9\x84\xd8\xa9 \xd8\xa7\xd9\x84\xd8\xb5\xd8\xba\xd8\xb1\xd9\x89";
        case Q4_TAJWEED_QALQALAH_KUBRA:       return "\xd8\xa7\xd9\x84\xd9\x82\xd9\x84\xd9\x82\xd9\x84\xd8\xa9 \xd8\xa7\xd9\x84\xd9\x83\xd8\xa8\xd8\xb1\xd9\x89";
        case Q4_TAJWEED_QALQALAH_AKBAR:       return "\xd8\xa7\xd9\x84\xd9\x82\xd9\x84\xd9\x82\xd9\x84\xd8\xa9 \xd8\xa7\xd9\x84\xd8\xa3\xd9\x83\xd8\xa8\xd8\xb1";
        case Q4_TAJWEED_MAD_SILAH_SUGHRA:     return "\xd9\x85\xd8\xaf \xd8\xa7\xd9\x84\xd8\xb5\xd9\x84\xd8\xa9 \xd8\xa7\xd9\x84\xd8\xb5\xd8\xba\xd8\xb1\xd9\x89";
        case Q4_TAJWEED_MAD_SILAH_KUBRA:      return "\xd9\x85\xd8\xaf \xd8\xa7\xd9\x84\xd8\xb5\xd9\x84\xd8\xa9 \xd8\xa7\xd9\x84\xd9\x83\xd8\xa8\xd8\xb1\xd9\x89";
        case Q4_TAJWEED_MAD_LAZIM:            return "\xd8\xa7\xd9\x84\xd9\x85\xd8\xaf \xd8\xa7\xd9\x84\xd9\x84\xd8\xa7\xd8\xb2\xd9\x85";
        case Q4_TAJWEED_MAD_MUTTASIL:         return "\xd8\xa7\xd9\x84\xd9\x85\xd8\xaf \xd8\xa7\xd9\x84\xd9\x88\xd8\xa7\xd8\xac\xd8\xa8 \xd8\xa7\xd9\x84\xd9\x85\xd8\xaa\xd8\xb5\xd9\x84";
        case Q4_TAJWEED_MAD_MUNFASIL:         return "\xd8\xa7\xd9\x84\xd9\x85\xd8\xaf \xd8\xa7\xd9\x84\xd8\xac\xd8\xa7\xd8\xa6\xd8\xb2 \xd8\xa7\xd9\x84\xd9\x85\xd9\x86\xd9\x81\xd8\xb5\xd9\x84";
        case Q4_TAJWEED_DAGGER_ALIF:          return "\xd8\xa7\xd9\x84\xd8\xa3\xd9\x84\xd9\x81 \xd8\xa7\xd9\x84\xd8\xae\xd9\x86\xd8\xac\xd8\xb1\xd9\x8a\xd8\xa9";
        case Q4_TAJWEED_ALIF_WASLA:           return "\xd9\x87\xd9\x85\xd8\xb2\xd8\xa9 \xd8\xa7\xd9\x84\xd9\x88\xd8\xb5\xd9\x84";
        case Q4_TAJWEED_LAM_SHAMSIYYAH:       return "\xd8\xa7\xd9\x84\xd9\x84\xd8\xa7\xd9\x85 \xd8\xa7\xd9\x84\xd8\xb4\xd9\x85\xd8\xb3\xd9\x8a\xd8\xa9";
        case Q4_TAJWEED_LAM_QAMARIYYAH:       return "\xd8\xa7\xd9\x84\xd9\x84\xd8\xa7\xd9\x85 \xd8\xa7\xd9\x84\xd9\x82\xd9\x85\xd8\xb1\xd9\x8a\xd8\xa9";
        case Q4_TAJWEED_LAM_JALALAH_TAFKHEEM: return "\xd8\xaa\xd9\x81\xd8\xae\xd9\x8a\xd9\x85 \xd9\x84\xd8\xa7\xd9\x85 \xd9\x84\xd9\x81\xd8\xb8 \xd8\xa7\xd9\x84\xd8\xac\xd9\x84\xd8\xa7\xd9\x84\xd8\xa9";
        case Q4_TAJWEED_LAM_JALALAH_TARQEEQ:  return "\xd8\xaa\xd8\xb1\xd9\x82\xd9\x8a\xd9\x82 \xd9\x84\xd8\xa7\xd9\x85 \xd9\x84\xd9\x81\xd8\xb8 \xd8\xa7\xd9\x84\xd8\xac\xd9\x84\xd8\xa7\xd9\x84\xd8\xa9";
        case Q4_TAJWEED_RA_TAFKHEEM:          return "\xd8\xaa\xd9\x81\xd8\xae\xd9\x8a\xd9\x85 \xd8\xa7\xd9\x84\xd8\xb1\xd8\xa7\xd8\xa1";
        case Q4_TAJWEED_RA_TARQEEQ:           return "\xd8\xaa\xd8\xb1\xd9\x82\xd9\x8a\xd9\x82 \xd8\xa7\xd9\x84\xd8\xb1\xd8\xa7\xd8\xa1";
        case Q4_TAJWEED_IDGHAM_MUTAJANISAYN:  return "\xd8\xa5\xd8\xaf\xd8\xba\xd8\xa7\xd9\x85 \xd8\xa7\xd9\x84\xd9\x85\xd8\xaa\xd8\xac\xd8\xa7\xd9\x86\xd8\xb3\xd9\x8a\xd9\x86";
        case Q4_TAJWEED_IDGHAM_MUTAQARIBAYN:  return "\xd8\xa5\xd8\xaf\xd8\xba\xd8\xa7\xd9\x85 \xd8\xa7\xd9\x84\xd9\x85\xd8\xaa\xd9\x82\xd8\xa7\xd8\xb1\xd8\xa8\xd9\x8a\xd9\x86";
        case Q4_TAJWEED_IDGHAM_MUTAMATHILAYN: return "\xd8\xa5\xd8\xaf\xd8\xba\xd8\xa7\xd9\x85 \xd8\xa7\xd9\x84\xd9\x85\xd8\xaa\xd9\x85\xd8\xa7\xd8\xab\xd9\x84\xd9\x8a\xd9\x86";
        case Q4_TAJWEED_MAD_ARID_LIL_SUKUN:   return "\xd8\xa7\xd9\x84\xd9\x85\xd8\xaf \xd8\xa7\xd9\x84\xd8\xb9\xd8\xa7\xd8\xb1\xd8\xb6 \xd9\x84\xd9\x84\xd8\xb3\xd9\x83\xd9\x88\xd9\x86";
        case Q4_TAJWEED_MAD_LEEN:             return "\xd9\x85\xd8\xaf \xd8\xa7\xd9\x84\xd9\x84\xd9\x8a\xd9\x86";
        case Q4_TAJWEED_MAD_TABII:            return "\xd8\xa7\xd9\x84\xd9\x85\xd8\xaf \xd8\xa7\xd9\x84\xd8\xb7\xd8\xa8\xd9\x8a\xd8\xb9\xd9\x8a";
        case Q4_TAJWEED_MAD_TAMKEEN:          return "\xd9\x85\xd8\xaf \xd8\xa7\xd9\x84\xd8\xaa\xd9\x85\xd9\x83\xd9\x8a\xd9\x86";
        case Q4_TAJWEED_MAD_BADAL:            return "\xd9\x85\xd8\xaf \xd8\xa7\xd9\x84\xd8\xa8\xd8\xaf\xd9\x84";
        case Q4_TAJWEED_MAD_IWAD:             return "\xd9\x85\xd8\xaf \xd8\xa7\xd9\x84\xd8\xb9\xd9\x88\xd8\xb6";
        case Q4_TAJWEED_SILENT_LETTER:        return "\xd8\xad\xd8\xb1\xd9\x81 \xd8\xb5\xd8\xa7\xd9\x85\xd8\xaa / \xd8\xb2\xd8\xa7\xd8\xa6\xd8\xaf";
        case Q4_TAJWEED_IMALAH:               return "\xd8\xa7\xd9\x84\xd8\xa5\xd9\x85\xd8\xa7\xd9\x84\xd8\xa9";
        case Q4_TAJWEED_ISHMAM:               return "\xd8\xa7\xd9\x84\xd8\xa5\xd8\xb4\xd9\x85\xd8\xa7\xd9\x85 / \xd8\xa7\xd9\x84\xd8\xb1\xd9\x88\xd9\x85";
        case Q4_TAJWEED_TASHEEL:              return "\xd8\xa7\xd9\x84\xd8\xaa\xd8\xb3\xd9\x87\xd9\x8a\xd9\x84";
        case Q4_TAJWEED_RA_TAFKHEEM_WAQF:     return "\xd8\xaa\xd9\x81\xd8\xae\xd9\x8a\xd9\x85 \xd8\xa7\xd9\x84\xd8\xb1\xd8\xa7\xd8\xa1 \xd9\x88\xd9\x82\xd9\x81\xd8\xa7\xd9\x8b";
        case Q4_TAJWEED_RA_TARQEEQ_WAQF:      return "\xd8\xaa\xd8\xb1\xd9\x82\xd9\x8a\xd9\x82 \xd8\xa7\xd9\x84\xd8\xb1\xd8\xa7\xd8\xa1 \xd9\x88\xd9\x82\xd9\x81\xd8\xa7\xd9\x8b";
        case Q4_TAJWEED_RA_DUAL_ALLOWED:      return "\xd8\xac\xd9\x88\xd8\xa7\xd8\xb2 \xd8\xa7\xd9\x84\xd9\x88\xd8\xac\xd9\x87\xd9\x8a\xd9\x86 \xd9\x81\xd9\x8a \xd8\xa7\xd9\x84\xd8\xb1\xd8\xa7\xd8\xa1";
        case Q4_TAJWEED_ALIF_WASLA_IBTIDA:    return "\xd9\x87\xd9\x85\xd8\xb2\xd8\xa9 \xd8\xa7\xd9\x84\xd9\x88\xd8\xb5\xd9\x84 \xd8\xa7\xd8\xa8\xd8\xaa\xd8\xaf\xd8\xa7\xd8\xa1\xd9\x8b";
        case Q4_TAJWEED_SAJDAH_TILAWAH:       return "\xd8\xb3\xd8\xac\xd8\xaf\xd8\xa9 \xd8\xa7\xd9\x84\xd8\xaa\xd9\x84\xd8\xa7\xd9\x88\xd8\xa9";
        case Q4_TAJWEED_NONE:
        default:                              return "";
    }
}

const char *q4_quran_tajweed_name_en(q4_tajweed_rule_type_t rule) {
    switch (rule) {
        case Q4_TAJWEED_IQLAB:                return "Iqlab";
        case Q4_TAJWEED_IZHAR_HALQI:          return "Izhar Halqi";
        case Q4_TAJWEED_IZHAR_MUTLAQ:         return "Izhar Mutlaq";
        case Q4_TAJWEED_IDGHAM_GHUNNAH:       return "Idgham with Ghunnah";
        case Q4_TAJWEED_IDGHAM_NO_GHUNNAH:    return "Idgham without Ghunnah";
        case Q4_TAJWEED_IKHFA_HAQIQI:         return "Ikhfa Haqiqi";
        case Q4_TAJWEED_IKHFA_SHAFAWI:        return "Ikhfa Shafawi";
        case Q4_TAJWEED_IDGHAM_SHAFAWI:       return "Idgham Shafawi";
        case Q4_TAJWEED_IZHAR_SHAFAWI:        return "Izhar Shafawi";
        case Q4_TAJWEED_GHUNNAH_MUSHADDADAH:  return "Ghunnah Mushaddadah";
        case Q4_TAJWEED_QALQALAH_SUGHRA:      return "Qalqalah Sughra";
        case Q4_TAJWEED_QALQALAH_KUBRA:       return "Qalqalah Kubra";
        case Q4_TAJWEED_QALQALAH_AKBAR:       return "Qalqalah Akbar";
        case Q4_TAJWEED_MAD_SILAH_SUGHRA:     return "Mad Silah Sughra (2 harakat)";
        case Q4_TAJWEED_MAD_SILAH_KUBRA:      return "Mad Silah Kubra (4-5 harakat)";
        case Q4_TAJWEED_MAD_LAZIM:            return "Mad Lazim (6 harakat)";
        case Q4_TAJWEED_MAD_MUTTASIL:         return "Mad Muttasil (4-5 harakat)";
        case Q4_TAJWEED_MAD_MUNFASIL:         return "Mad Munfasil (4-5 harakat)";
        case Q4_TAJWEED_DAGGER_ALIF:          return "Dagger Alif";
        case Q4_TAJWEED_ALIF_WASLA:           return "Alif Wasla (dropped in Wasl)";
        case Q4_TAJWEED_LAM_SHAMSIYYAH:       return "Lam Shamsiyyah";
        case Q4_TAJWEED_LAM_QAMARIYYAH:       return "Lam Qamariyyah";
        case Q4_TAJWEED_LAM_JALALAH_TAFKHEEM: return "Lam al-Jalalah Tafkheem";
        case Q4_TAJWEED_LAM_JALALAH_TARQEEQ:  return "Lam al-Jalalah Tarqeeq";
        case Q4_TAJWEED_RA_TAFKHEEM:          return "Ra Tafkheem";
        case Q4_TAJWEED_RA_TARQEEQ:           return "Ra Tarqeeq";
        case Q4_TAJWEED_IDGHAM_MUTAJANISAYN:  return "Idgham Mutajanisayn";
        case Q4_TAJWEED_IDGHAM_MUTAQARIBAYN:  return "Idgham Mutaqaribayn";
        case Q4_TAJWEED_IDGHAM_MUTAMATHILAYN: return "Idgham Mutamathilayn";
        case Q4_TAJWEED_MAD_ARID_LIL_SUKUN:   return "Mad Arid lil-Sukun (2-4-6 harakat)";
        case Q4_TAJWEED_MAD_LEEN:             return "Mad al-Leen (2-4-6 harakat)";
        case Q4_TAJWEED_MAD_TABII:            return "Mad Tabi'i (2 harakat)";
        case Q4_TAJWEED_MAD_TAMKEEN:          return "Mad Tamkeen (2 harakat)";
        case Q4_TAJWEED_MAD_BADAL:            return "Mad Badal (2 harakat)";
        case Q4_TAJWEED_MAD_IWAD:             return "Mad Iwad (2 harakat)";
        case Q4_TAJWEED_SILENT_LETTER:        return "Silent Letter";
        case Q4_TAJWEED_IMALAH:               return "Imalah";
        case Q4_TAJWEED_ISHMAM:               return "Ishmam / Rawm";
        case Q4_TAJWEED_TASHEEL:              return "Tasheel";
        case Q4_TAJWEED_RA_TAFKHEEM_WAQF:     return "Ra Tafkheem (at Waqf)";
        case Q4_TAJWEED_RA_TARQEEQ_WAQF:      return "Ra Tarqeeq (at Waqf)";
        case Q4_TAJWEED_RA_DUAL_ALLOWED:      return "Ra Dual Permissible (Tafkheem/Tarqeeq)";
        case Q4_TAJWEED_ALIF_WASLA_IBTIDA:    return "Alif Wasla (pronounced at Ibtida)";
        case Q4_TAJWEED_SAJDAH_TILAWAH:       return "Sajdah al-Tilawah";
        case Q4_TAJWEED_NONE:
        default:                              return "None";
    }
}

q4_tajweed_mushaf_color_t q4_quran_tajweed_mushaf_color(q4_tajweed_rule_type_t rule) {
    switch (rule) {
        case Q4_TAJWEED_ALIF_WASLA:
        case Q4_TAJWEED_SILENT_LETTER:
        case Q4_TAJWEED_LAM_SHAMSIYYAH:
        case Q4_TAJWEED_IDGHAM_NO_GHUNNAH:
        case Q4_TAJWEED_IDGHAM_MUTAJANISAYN:
        case Q4_TAJWEED_IDGHAM_MUTAQARIBAYN:
        case Q4_TAJWEED_IDGHAM_MUTAMATHILAYN:
            return Q4_TAJWEED_COLOR_EDGHAM;

        case Q4_TAJWEED_DAGGER_ALIF:
        case Q4_TAJWEED_MAD_SILAH_SUGHRA:
        case Q4_TAJWEED_MAD_TABII:
        case Q4_TAJWEED_MAD_TAMKEEN:
        case Q4_TAJWEED_MAD_BADAL:
        case Q4_TAJWEED_MAD_IWAD:
            return Q4_TAJWEED_COLOR_MAD_2;

        case Q4_TAJWEED_MAD_ARID_LIL_SUKUN:
        case Q4_TAJWEED_MAD_LEEN:
        case Q4_TAJWEED_MAD_MUNFASIL:
        case Q4_TAJWEED_MAD_SILAH_KUBRA:
            return Q4_TAJWEED_COLOR_MAD_2_4_6;

        case Q4_TAJWEED_MAD_MUTTASIL:
            return Q4_TAJWEED_COLOR_MAD_4_5;

        case Q4_TAJWEED_MAD_LAZIM:
            return Q4_TAJWEED_COLOR_MAD_6;

        case Q4_TAJWEED_GHUNNAH_MUSHADDADAH:
        case Q4_TAJWEED_IKHFA_HAQIQI:
        case Q4_TAJWEED_IKHFA_SHAFAWI:
        case Q4_TAJWEED_IQLAB:
        case Q4_TAJWEED_IDGHAM_GHUNNAH:
        case Q4_TAJWEED_IDGHAM_SHAFAWI:
            return Q4_TAJWEED_COLOR_EKHFA;

        case Q4_TAJWEED_QALQALAH_SUGHRA:
        case Q4_TAJWEED_QALQALAH_KUBRA:
        case Q4_TAJWEED_QALQALAH_AKBAR:
            return Q4_TAJWEED_COLOR_QALQALA;

        case Q4_TAJWEED_LAM_JALALAH_TAFKHEEM:
        case Q4_TAJWEED_RA_TAFKHEEM:
        case Q4_TAJWEED_RA_TAFKHEEM_WAQF:
            return Q4_TAJWEED_COLOR_TAFKHIM;

        default:
            return Q4_TAJWEED_COLOR_NONE;
    }
}

const char *q4_quran_tajweed_mushaf_color_key(q4_tajweed_mushaf_color_t color) {
    switch (color) {
        case Q4_TAJWEED_COLOR_EDGHAM:    return "edgham";
        case Q4_TAJWEED_COLOR_MAD_2:     return "mad-2";
        case Q4_TAJWEED_COLOR_MAD_2_4_6: return "mad-2-4-6";
        case Q4_TAJWEED_COLOR_MAD_4_5:   return "mad-4-5";
        case Q4_TAJWEED_COLOR_MAD_6:     return "mad-6";
        case Q4_TAJWEED_COLOR_EKHFA:     return "ekhfa";
        case Q4_TAJWEED_COLOR_QALQALA:   return "qalqala";
        case Q4_TAJWEED_COLOR_TAFKHIM:   return "tafkhim";
        case Q4_TAJWEED_COLOR_NONE:
        default:                         return "none";
    }
}

const char *q4_quran_tajweed_mushaf_color_hex_light(q4_tajweed_mushaf_color_t color) {
    switch (color) {
        case Q4_TAJWEED_COLOR_EDGHAM:    return "#a5a5a5";
        case Q4_TAJWEED_COLOR_MAD_2:     return "#ce9e00";
        case Q4_TAJWEED_COLOR_MAD_2_4_6: return "#ff7b00";
        case Q4_TAJWEED_COLOR_MAD_4_5:   return "#f40000";
        case Q4_TAJWEED_COLOR_MAD_6:     return "#b50000";
        case Q4_TAJWEED_COLOR_EKHFA:     return "#09b000";
        case Q4_TAJWEED_COLOR_QALQALA:   return "#2fadff";
        case Q4_TAJWEED_COLOR_TAFKHIM:   return "#3f48e6";
        case Q4_TAJWEED_COLOR_NONE:
        default:                         return "";
    }
}

const char *q4_quran_tajweed_mushaf_color_hex_dark(q4_tajweed_mushaf_color_t color) {
    switch (color) {
        case Q4_TAJWEED_COLOR_EDGHAM:    return "#999999";
        case Q4_TAJWEED_COLOR_MAD_2:     return "#ffc1e0";
        case Q4_TAJWEED_COLOR_MAD_2_4_6: return "#ff8e3b";
        case Q4_TAJWEED_COLOR_MAD_4_5:   return "#ff5e8e";
        case Q4_TAJWEED_COLOR_MAD_6:     return "#e30000";
        case Q4_TAJWEED_COLOR_EKHFA:     return "#26b55d";
        case Q4_TAJWEED_COLOR_QALQALA:   return "#00deff";
        case Q4_TAJWEED_COLOR_TAFKHIM:   return "#3c84d5";
        case Q4_TAJWEED_COLOR_NONE:
        default:                         return "";
    }
}

const char *q4_quran_tajweed_mushaf_color_hex_sepia(q4_tajweed_mushaf_color_t color) {
    switch (color) {
        case Q4_TAJWEED_COLOR_EDGHAM:    return "#ababab";
        case Q4_TAJWEED_COLOR_MAD_2:     return "#c09725";
        case Q4_TAJWEED_COLOR_MAD_2_4_6: return "#e67b00";
        case Q4_TAJWEED_COLOR_MAD_4_5:   return "#ff0000";
        case Q4_TAJWEED_COLOR_MAD_6:     return "#b7001c";
        case Q4_TAJWEED_COLOR_EKHFA:     return "#09b000";
        case Q4_TAJWEED_COLOR_QALQALA:   return "#00b4e0";
        case Q4_TAJWEED_COLOR_TAFKHIM:   return "#134fe1";
        case Q4_TAJWEED_COLOR_NONE:
        default:                         return "";
    }
}

/* =========================================================================
 * 10. Bounded UTF-8-Safe Bilingual Arabic/JSON Prompt-Injection Formatter
 * ========================================================================= */

typedef struct qt_sbuf {
    char  *data;
    size_t len;
    size_t limit;
    bool   overflow;
} qt_sbuf_t;

static void qt_sb_init(qt_sbuf_t *sb, char *buf, size_t max_bytes) {
    sb->data = buf;
    sb->len = 0u;
    sb->limit = (max_bytes > 0u) ? (max_bytes - 1u) : 0u;
    sb->overflow = false;
    if (buf && max_bytes > 0u) {
        buf[0] = '\0';
    }
}

static bool qt_sb_append_atomic(qt_sbuf_t *sb, const char *s, size_t n) {
    if (n == 0u) return true;
    if (sb->len > sb->limit || n > sb->limit - sb->len) {
        sb->overflow = true;
        return false;
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return true;
}

static bool qt_sb_append_cstr_atomic(qt_sbuf_t *sb, const char *s) {
    return qt_sb_append_atomic(sb, s, strlen(s));
}

static size_t qt_json_escape_to_tmp(const char *s, size_t slen, char *tmp, size_t tmp_cap) {
    size_t out = 0u;
    size_t pos = 0u;
    static const char hex[] = "0123456789abcdef";

    while (pos < slen) {
        unsigned char c = (unsigned char)s[pos];
        if (c == '"' || c == '\\') {
            if (out + 2u > tmp_cap) return (size_t)-1;
            tmp[out++] = '\\';
            tmp[out++] = (char)c;
            pos++;
        } else if (c == '\b' || c == '\f' || c == '\n' || c == '\r' || c == '\t') {
            char esc = (c == '\b') ? 'b' : (c == '\f') ? 'f' :
                       (c == '\n') ? 'n' : (c == '\r') ? 'r' : 't';
            if (out + 2u > tmp_cap) return (size_t)-1;
            tmp[out++] = '\\';
            tmp[out++] = esc;
            pos++;
        } else if (c < 0x20u) {
            if (out + 6u > tmp_cap) return (size_t)-1;
            tmp[out++] = '\\';
            tmp[out++] = 'u';
            tmp[out++] = '0';
            tmp[out++] = '0';
            tmp[out++] = hex[(c >> 4) & 0x0Fu];
            tmp[out++] = hex[c & 0x0Fu];
            pos++;
        } else if (c < 0x80u) {
            if (out + 1u > tmp_cap) return (size_t)-1;
            tmp[out++] = (char)c;
            pos++;
        } else {
            uint32_t cp = 0u;
            bool ok = false;
            size_t adv = qt_utf8_decode(s, slen, pos, &cp, &ok);
            if (!ok || adv == 0u) {
                pos += (adv > 0u) ? adv : 1u;
                continue;
            }
            if (out + adv > tmp_cap) return (size_t)-1;
            memcpy(tmp + out, s + pos, adv);
            out += adv;
            pos += adv;
        }
    }
    return out;
}

static size_t qt_copy_utf8_prefix(char *dst, size_t dst_cap, const char *src, size_t src_len) {
    size_t pos = 0u;
    size_t out = 0u;
    if (!dst || dst_cap == 0u) return 0u;
    while (pos < src_len) {
        uint32_t cp = 0u;
        bool ok = false;
        size_t adv = qt_utf8_decode(src, src_len, pos, &cp, &ok);
        if (adv == 0u) break;
        if (!ok) {
            pos += adv;
            continue;
        }
        if (out + adv > dst_cap - 1u) {
            break;
        }
        memcpy(dst + out, src + pos, adv);
        out += adv;
        pos += adv;
    }
    dst[out] = '\0';
    return out;
}

size_t q4_quran_format_context_block(const q4_quran_analysis_t *analysis,
                                     char *out_buf,
                                     size_t max_bytes) {
    static const char k_open[]  = "<quran_tajweed_analysis>\n";
    static const char k_close[] = "\n</quran_tajweed_analysis>";
    const size_t k_open_len  = sizeof(k_open) - 1u;
    const size_t k_close_len = sizeof(k_close) - 1u;
    qt_sbuf_t sb;
    char hdr[256];
    int hdr_n;
    bool truncated = false;

    if (!analysis || !out_buf || max_bytes == 0u) {
        return 0u;
    }
    if (max_bytes == 1u) {
        out_buf[0] = '\0';
        return 0u;
    }

    qt_sb_init(&sb, out_buf, max_bytes);

    hdr_n = snprintf(hdr, sizeof(hdr),
                     "{\"engine\":\"q4_quran_tajweed_hafs_v2\","
                     "\"word_count\":%zu,\"line_count\":%u,"
                     "\"waqf_count\":%zu,\"rule_count\":%zu",
                     analysis->word_count,
                     analysis->line_count,
                     analysis->waqf_count,
                     analysis->rule_count);
    if (hdr_n < 0 || (size_t)hdr_n >= sizeof(hdr)) {
        out_buf[0] = '\0';
        return 0u;
    }

    {
        static const char k_max_tail[] = ",\"truncated\":false}";
        const size_t min_need = k_open_len + (size_t)hdr_n + (sizeof(k_max_tail) - 1u) + k_close_len;
        if (sb.limit < min_need) {
            char tiny[384];
            int tn = snprintf(tiny, sizeof(tiny), "%s%s,\"truncated\":true}%s", k_open, hdr, k_close);
            size_t tlen = (tn > 0 && (size_t)tn < sizeof(tiny)) ? (size_t)tn : 0u;
            return qt_copy_utf8_prefix(out_buf, max_bytes, tiny, tlen);
        }
    }

    (void)qt_sb_append_atomic(&sb, k_open, k_open_len);
    (void)qt_sb_append_atomic(&sb, hdr, (size_t)hdr_n);

    {
        static const char k_tail_true[]  = ",\"truncated\":true}";
        static const char k_tail_false[] = ",\"truncated\":false}";
        const size_t tail_reserve = (sizeof(k_tail_false) - 1u) + k_close_len;
        const size_t section_reserve = tail_reserve + 64u;

        /* 1. Indexed Word Table (`words`) */
        if (sb.len + 12u + section_reserve <= sb.limit &&
            (analysis->word_count == 0u || analysis->words != NULL)) {
            (void)qt_sb_append_cstr_atomic(&sb, ",\"words\":[");
            for (size_t i = 0u; i < analysis->word_count; i++) {
                const q4_quran_word_t *w = &analysis->words[i];
                char esc_u[Q4_QURAN_WORD_UTHMANI_CAP * 2u];
                char esc_b[Q4_QURAN_WORD_BASE_CAP * 2u];
                char item[Q4_QURAN_WORD_UTHMANI_CAP * 2u + Q4_QURAN_WORD_BASE_CAP * 2u + 128u];
                size_t eu = qt_json_escape_to_tmp(w->uthmani, w->uthmani_len, esc_u, sizeof(esc_u));
                size_t eb = qt_json_escape_to_tmp(w->base, w->base_len, esc_b, sizeof(esc_b));
                int in;
                if (eu == (size_t)-1 || eb == (size_t)-1) {
                    truncated = true;
                    break;
                }
                in = snprintf(item, sizeof(item),
                              "%s{\"i\":%u,\"line\":%u,\"col\":%u,\"uthmani\":\"%.*s\",\"base\":\"%.*s\"}",
                              (i > 0u) ? "," : "",
                              w->word_index, w->line_index, w->word_in_line,
                              (int)eu, esc_u, (int)eb, esc_b);
                if (in < 0 || (size_t)in >= sizeof(item) ||
                    sb.len + (size_t)in + 1u + section_reserve > sb.limit) {
                    truncated = true;
                    break;
                }
                (void)qt_sb_append_atomic(&sb, item, (size_t)in);
            }
            (void)qt_sb_append_cstr_atomic(&sb, "]");
        } else if (analysis->word_count > 0u) {
            truncated = true;
        }

        /* 2. Waqf Pause Table (`waqf`) */
        if (!truncated && sb.len + 12u + section_reserve <= sb.limit &&
            (analysis->waqf_count == 0u || analysis->waqfs != NULL)) {
            (void)qt_sb_append_cstr_atomic(&sb, ",\"waqf\":[");
            for (size_t i = 0u; i < analysis->waqf_count; i++) {
                const q4_quran_waqf_event_t *we = &analysis->waqfs[i];
                const char *sym = q4_quran_waqf_symbol(we->type);
                const char *code = q4_quran_waqf_code(we->type);
                const char *ar = q4_quran_waqf_name_ar(we->type);
                char item[320];
                int in;
                if (we->muanaqah_pair_id > 0u) {
                    in = snprintf(item, sizeof(item),
                                  "%s{\"after_word\":%u,\"mark\":\"%s\",\"code\":\"%s\",\"ar\":\"%s\",\"pair\":%u}",
                                  (i > 0u) ? "," : "",
                                  we->after_word_index,
                                  sym, code, ar,
                                  we->muanaqah_pair_id);
                } else {
                    in = snprintf(item, sizeof(item),
                                  "%s{\"after_word\":%u,\"mark\":\"%s\",\"code\":\"%s\",\"ar\":\"%s\"}",
                                  (i > 0u) ? "," : "",
                                  we->after_word_index,
                                  sym, code, ar);
                }
                if (in < 0 || (size_t)in >= sizeof(item) ||
                    sb.len + (size_t)in + 1u + tail_reserve + 16u > sb.limit) {
                    truncated = true;
                    break;
                }
                (void)qt_sb_append_atomic(&sb, item, (size_t)in);
            }
            (void)qt_sb_append_cstr_atomic(&sb, "]");
        } else if (analysis->waqf_count > 0u) {
            truncated = true;
        }

        /* 3. Tajweed Rules Table (`rules`) */
        if (!truncated && sb.len + 14u + tail_reserve + 8u <= sb.limit &&
            (analysis->rule_count == 0u || analysis->rules != NULL)) {
            (void)qt_sb_append_cstr_atomic(&sb, ",\"rules\":[");
            for (size_t i = 0u; i < analysis->rule_count; i++) {
                const q4_quran_tajweed_event_t *re = &analysis->rules[i];
                const q4_quran_word_t *w = q4_quran_find_word(analysis, re->word_index);
                const char *code = q4_quran_tajweed_code(re->rule);
                const char *ar = q4_quran_tajweed_name_ar(re->rule);
                char esc_tok[Q4_QURAN_WORD_UTHMANI_CAP * 2u];
                char harakat_buf[16];
                char item[Q4_QURAN_WORD_UTHMANI_CAP * 2u + 256u];
                size_t et = 0u;
                int in;

                if (w != NULL) {
                    et = qt_json_escape_to_tmp(w->uthmani, w->uthmani_len, esc_tok, sizeof(esc_tok));
                    if (et == (size_t)-1) {
                        truncated = true;
                        break;
                    }
                }
                if (re->harakat_min == re->harakat_max) {
                    (void)snprintf(harakat_buf, sizeof(harakat_buf), "%u", (unsigned)re->harakat_min);
                } else {
                    (void)snprintf(harakat_buf, sizeof(harakat_buf), "%u-%u",
                                   (unsigned)re->harakat_min, (unsigned)re->harakat_max);
                }
                in = snprintf(item, sizeof(item),
                              "%s{\"word\":%u,\"token\":\"%.*s\",\"code\":\"%s\",\"ar\":\"%s\",\"harakat\":\"%s\"}",
                              (i > 0u) ? "," : "",
                              re->word_index,
                              (int)et, esc_tok,
                              code, ar, harakat_buf);
                if (in < 0 || (size_t)in >= sizeof(item) ||
                    sb.len + (size_t)in + 1u + tail_reserve > sb.limit) {
                    truncated = true;
                    break;
                }
                (void)qt_sb_append_atomic(&sb, item, (size_t)in);
            }
            (void)qt_sb_append_cstr_atomic(&sb, "]");
        } else if (analysis->rule_count > 0u) {
            truncated = true;
        }

        if (truncated || analysis->truncated_flags != Q4_QURAN_TRUNC_NONE) {
            (void)qt_sb_append_atomic(&sb, k_tail_true, sizeof(k_tail_true) - 1u);
        } else {
            (void)qt_sb_append_atomic(&sb, k_tail_false, sizeof(k_tail_false) - 1u);
        }
        (void)qt_sb_append_atomic(&sb, k_close, k_close_len);
    }

    return sb.len;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
