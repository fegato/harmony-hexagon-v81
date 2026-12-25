/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_quran_tajweed.h - Harmony V8 100% Deterministic Pure-C11 Uthmani Quran
 *                      Tajweed, Waqf & Word-Index Annotator (Hafs 'an 'Asim)
 *
 * Architectural role in Harmony V8's 3-Stage Zero-Corruption Quran Pipeline:
 *   Stage 1 (Q4VLOCR Nuqta-0.8B + MushafStripTiler): extracts Arabic Mushaf text.
 *   Stage 1.5 (q4_quran_verify): snaps verified Quran spans to 100.000% verbatim
 *     canonical Tanzil Hafs Uthmani text (CC BY 3.0) with exact word/harakah diff.
 *   Stage 2 (THIS MODULE -> Qwen4-35B-A3B & Compose 8-color Mushaf UI): parses
 *     exact Uthmani Unicode WITHOUT NFC Maddah collapse, auto-normalizes legacy
 *     KFGQPC font codepoints if present, emits 100% exact 1-based word & line-word
 *     indices, executes all classical Hafs 'an 'Asim Waqf, Sajdah & Tajweed rules
 *     deterministically (including Waqf-aware Ra, Mad al-Farq, Mandatory Saktah,
 *     Idgham Mutajanisayn/Mutaqaribayn/Mutamathilayn, Madd Arid/Leen/Badal/Iwad/
 *     Tabi'i/Tamkeen, Silent Letters, 3 unique Hafs signs Imalah/Ishmam/Tasheel,
 *     and all 15 Sajdahs including 22:77), maps every rule to the clean-room
 *     8-color Mushaf Tajweed palette, and formats a bounded UTF-8-safe bilingual
 *     Arabic/JSON <quran_tajweed_analysis> context block.
 *
 * Thread-safety & portability:
 *   - Strictly ISO C11, zero mutable globals, 100% reentrant & thread-safe.
 *   - Pure portable C11 (zero vendor libs, zero arch-specific ISA intrinsics).
 *   - Never collapses Uthmani `ا + U+0653` via NFC; preserves all Uthmani marks.
 */
#ifndef Q4_QURAN_TAJWEED_H
#define Q4_QURAN_TAJWEED_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Safety Limits & Fixed Per-Word Buffer Capacities
 * ========================================================================= */

#define Q4_QURAN_MAX_INPUT_BYTES    262144u /* 256 KiB single-call safety cap */
#define Q4_QURAN_WORD_UTHMANI_CAP   128u    /* Max UTF-8 bytes per Uthmani word */
#define Q4_QURAN_WORD_BASE_CAP      64u     /* Max UTF-8 bytes per stripped base */
#define Q4_QURAN_MAX_WORDS          8192u
#define Q4_QURAN_MAX_RULES          32768u
#define Q4_QURAN_MAX_WAQFS          4096u

/* =========================================================================
 * Uthmani Mark Presence Bitmask (uint32_t macros for ISO C11 -Wpedantic)
 * ========================================================================= */

#define Q4_QURAN_MARK_NONE            ((uint32_t)0u)
#define Q4_QURAN_MARK_HARAKAT         ((uint32_t)1u << 0)  /* U+064B..U+065F */
#define Q4_QURAN_MARK_TANWEEN         ((uint32_t)1u << 1)  /* U+064B..U+064D / U+08F0..U+08F2 */
#define Q4_QURAN_MARK_OPEN_TANWEEN    ((uint32_t)1u << 2)  /* U+08F0..U+08F2 sequential tanween */
#define Q4_QURAN_MARK_SHADDA          ((uint32_t)1u << 3)  /* U+0651 */
#define Q4_QURAN_MARK_SUKUN           ((uint32_t)1u << 4)  /* U+0652 / U+06E1 */
#define Q4_QURAN_MARK_MADDAH          ((uint32_t)1u << 5)  /* U+0653 / U+06E4 / U+0622 */
#define Q4_QURAN_MARK_DAGGER_ALIF     ((uint32_t)1u << 6)  /* U+0670 */
#define Q4_QURAN_MARK_ALIF_WASLA      ((uint32_t)1u << 7)  /* U+0671 */
#define Q4_QURAN_MARK_SMALL_WAW       ((uint32_t)1u << 8)  /* U+06E5 */
#define Q4_QURAN_MARK_SMALL_YA        ((uint32_t)1u << 9)  /* U+06E6 */
#define Q4_QURAN_MARK_IQLAB_MEEM      ((uint32_t)1u << 10) /* U+06E2 / U+06ED */
#define Q4_QURAN_MARK_ROUNDED_ZERO    ((uint32_t)1u << 11) /* U+06DF */
#define Q4_QURAN_MARK_RECT_ZERO       ((uint32_t)1u << 12) /* U+06E0 */
#define Q4_QURAN_MARK_WAQF            ((uint32_t)1u << 13) /* U+06D6..U+06DC */
#define Q4_QURAN_MARK_SAJDAH          ((uint32_t)1u << 14) /* U+06E9 (۩) */
#define Q4_QURAN_MARK_SMALL_HIGH_NOON ((uint32_t)1u << 15) /* U+06E8 (ۨ) */
#define Q4_QURAN_MARK_HAFS_SPECIAL    ((uint32_t)1u << 16) /* U+06EA/06EB/06EC/06E3 */
#define Q4_QURAN_MARK_LEGACY_KFGQPC   ((uint32_t)1u << 17) /* Auto-normalized KFGQPC legacy hack */

/* Truncation flags reported in q4_quran_analysis_t::truncated_flags */
#define Q4_QURAN_TRUNC_NONE         ((uint32_t)0u)
#define Q4_QURAN_TRUNC_INPUT_BYTES  ((uint32_t)1u << 0)
#define Q4_QURAN_TRUNC_WORDS        ((uint32_t)1u << 1)
#define Q4_QURAN_TRUNC_RULES        ((uint32_t)1u << 2)
#define Q4_QURAN_TRUNC_WAQFS        ((uint32_t)1u << 3)

/* =========================================================================
 * All 7 Classical Hafs Waqf Marks (U+06D6..U+06DC)
 * ========================================================================= */

typedef enum q4_quran_waqf_type {
    Q4_WAQF_NONE        = 0,
    Q4_WAQF_LAZIM       = 1, /* U+06D8 (ۘ) وقف لازم — mandatory stop */
    Q4_WAQF_MAMNU       = 2, /* U+06D9 (ۙ) وقف ممنوع / لا — forbidden stop */
    Q4_WAQF_JAIZ        = 3, /* U+06DA (ۚ) وقف جائز مستوي الطرفين (ج) — NOT Lazim! */
    Q4_WAQF_WASL_AWLA   = 4, /* U+06D6 (ۖ) صلي — الوصل أولى */
    Q4_WAQF_WAQF_AWLA   = 5, /* U+06D7 (ۗ) قلي — الوقف أولى */
    Q4_WAQF_MUANAQAH    = 6, /* U+06DB (ۛ) تعانق الوقف — paired stop (one, not both) */
    Q4_WAQF_SAKTAH_SEEN = 7, /* U+06DC (ۜ) سكتة / سين صغيرة */
    Q4_WAQF_TYPE_COUNT  = 8
} q4_quran_waqf_type_t;

/* =========================================================================
 * Classical Hafs 'an 'Asim Deterministic Tajweed Rule Types (Complete)
 * ========================================================================= */

typedef enum q4_tajweed_rule_type {
    Q4_TAJWEED_NONE                 = 0,

    /* Noon Sakinah & Tanween (أحكام النون الساكنة والتنوين) */
    Q4_TAJWEED_IQLAB                = 1,  /* الإقلاب (2 harakat ghunnah) */
    Q4_TAJWEED_IZHAR_HALQI          = 2,  /* الإظهار الحلقي ({ء ه ع ح غ خ}) */
    Q4_TAJWEED_IZHAR_MUTLAQ         = 3,  /* الإظهار المطلق (الدنيا، بنيان، قنوان، صنوان) */
    Q4_TAJWEED_IDGHAM_GHUNNAH       = 4,  /* الإدغام بغنة ({ي ن م و} cross-word, 2 harakat) */
    Q4_TAJWEED_IDGHAM_NO_GHUNNAH    = 5,  /* الإدغام بغير غنة ({ل ر} cross-word) */
    Q4_TAJWEED_IKHFA_HAQIQI         = 6,  /* الإخفاء الحقيقي (15 letters + U+06E8, 2 harakat) */

    /* Meem Sakinah (أحكام الميم الساكنة) */
    Q4_TAJWEED_IKHFA_SHAFAWI        = 7,  /* الإخفاء الشفوي (before ب, 2 harakat) */
    Q4_TAJWEED_IDGHAM_SHAFAWI       = 8,  /* الإدغام الشفوي (before م, 2 harakat) */
    Q4_TAJWEED_IZHAR_SHAFAWI        = 9,  /* الإظهار الشفوي (all other 26 letters) */

    /* Ghunnah Mushaddadah (النون والميم المشددتان) */
    Q4_TAJWEED_GHUNNAH_MUSHADDADAH  = 10, /* الغنة المشددة (نّ / مّ, 2 harakat) */

    /* Qalqalah (القلقلة — قطب جد) */
    Q4_TAJWEED_QALQALAH_SUGHRA      = 11, /* القلقلة الصغرى (mid-word / continuing sukun) */
    Q4_TAJWEED_QALQALAH_KUBRA       = 12, /* القلقلة الكبرى (word-final stop, non-shadda) */
    Q4_TAJWEED_QALQALAH_AKBAR       = 13, /* القلقلة الأكبر (word-final stop with shadda) */

    /* Madd & Uthmani Script Features (المدود والرسم العثماني) */
    Q4_TAJWEED_MAD_SILAH_SUGHRA     = 14, /* مد الصلة الصغرى (ۥ/ۦ after ه, 2 harakat) */
    Q4_TAJWEED_MAD_SILAH_KUBRA      = 15, /* مد الصلة الكبرى (ۥ/ۦ before Hamza / +ٓ, 4-5 harakat) */
    Q4_TAJWEED_MAD_LAZIM            = 16, /* المد اللازم (6 harakat; عٓ 4-6; incl. Mad al-Farq) */
    Q4_TAJWEED_MAD_MUTTASIL         = 17, /* المد الواجب المتصل (4-5 harakat: maddah + hamza same word) */
    Q4_TAJWEED_MAD_MUNFASIL         = 18, /* المد الجائز المنفصل (4-5 harakat: maddah + hamza next word) */
    Q4_TAJWEED_DAGGER_ALIF          = 19, /* الألف الخنجرية (U+0670, 2 harakat tabi'i) */
    Q4_TAJWEED_ALIF_WASLA           = 20, /* همزة الوصل (U+0671 dropped in Wasl) */

    /* Lam Shamsiyyah / Qamariyyah (اللام الشمسية والقمرية) */
    Q4_TAJWEED_LAM_SHAMSIYYAH       = 21, /* اللام الشمسية (إدغام شمسي) */
    Q4_TAJWEED_LAM_QAMARIYYAH       = 22, /* اللام القمرية (إظهار قمري) */

    /* Tafkheem / Tarqeeq of Lam in Allah & Ra (التفخيم والترقيق) */
    Q4_TAJWEED_LAM_JALALAH_TAFKHEEM = 23, /* تفخيم لام لفظ الجلالة (اللَّه) */
    Q4_TAJWEED_LAM_JALALAH_TARQEEQ  = 24, /* ترقيق لام لفظ الجلالة (اللَّه) */
    Q4_TAJWEED_RA_TAFKHEEM          = 25, /* تفخيم الراء */
    Q4_TAJWEED_RA_TARQEEQ           = 26, /* ترقيق الراء */

    /* Classical Hafs Complete Rule Families (MISS-09..17 & Waqf-Aware Ra) */
    Q4_TAJWEED_IDGHAM_MUTAJANISAYN  = 27, /* إدغام المتجانسين (7 classical pairs) */
    Q4_TAJWEED_IDGHAM_MUTAQARIBAYN  = 28, /* إدغام المتقاربين (ل→ر excl. Saktah, ق→ك) */
    Q4_TAJWEED_IDGHAM_MUTAMATHILAYN = 29, /* إدغام المتماثلين الصغير */
    Q4_TAJWEED_MAD_ARID_LIL_SUKUN   = 30, /* المد العارض للسكون (2/4/6 harakat at stop) */
    Q4_TAJWEED_MAD_LEEN             = 31, /* مد اللين (2/4/6 harakat at stop) */
    Q4_TAJWEED_MAD_TABII            = 32, /* المد الطبيعي (mid-word ۥ/ۦ, Muqatta'at حي طهر 2h) */
    Q4_TAJWEED_MAD_TAMKEEN          = 33, /* مد التمكين (يِّۦ 2 harakat) */
    Q4_TAJWEED_MAD_BADAL            = 34, /* مد البدل (2 harakat) */
    Q4_TAJWEED_MAD_IWAD             = 35, /* مد العوض (2 harakat at stop on Fathatan excl. ةً) */
    Q4_TAJWEED_SILENT_LETTER        = 36, /* حرف صامت / زائد (۟, ۠ 7 Alifs, وٰ, صۜ/صۣ) */
    Q4_TAJWEED_IMALAH               = 37, /* الإمالة (U+06EA: 11:41 مَجْر۪ىٰهَا) */
    Q4_TAJWEED_ISHMAM               = 38, /* الإشمام / الروم (U+06EB: 12:11 تَأْمَ۫نَّا) */
    Q4_TAJWEED_TASHEEL              = 39, /* التسهيل (U+06EC: 41:44 ءَا۬عْجَمِىٌّ) */
    Q4_TAJWEED_RA_TAFKHEEM_WAQF     = 40, /* تفخيم الراء وقفاً (when Waqf differs from Wasl) */
    Q4_TAJWEED_RA_TARQEEQ_WAQF      = 41, /* ترقيق الراء وقفاً (when Waqf differs from Wasl) */
    Q4_TAJWEED_RA_DUAL_ALLOWED      = 42, /* جواز الوجهين في الراء (فِرْقٍ، مِصْرَ، القِطْرِ، يَسْرِ، نُذُرِ، أَسْرِ) */
    Q4_TAJWEED_ALIF_WASLA_IBTIDA    = 43, /* همزة الوصل ابتداءً (pronounced at utterance/ayah start) */
    Q4_TAJWEED_SAJDAH_TILAWAH       = 44, /* سجدة التلاوة (U+06E9 ۩ — all 15 incl. 22:77) */

    Q4_TAJWEED_RULE_COUNT           = 45
} q4_tajweed_rule_type_t;

/* =========================================================================
 * Clean-Room 8-Color Mushaf Tajweed Palette (Light / Dark / Sepia)
 * ========================================================================= */

typedef enum q4_tajweed_mushaf_color {
    Q4_TAJWEED_COLOR_NONE      = 0, /* "none"      */
    Q4_TAJWEED_COLOR_EDGHAM    = 1, /* "edgham"    - Silent / Wasl / Lam Shamsi / Idgham w/o ghunnah */
    Q4_TAJWEED_COLOR_MAD_2     = 2, /* "mad-2"     - Normal madd (2 harakat) */
    Q4_TAJWEED_COLOR_MAD_2_4_6 = 3, /* "mad-2-4-6" - Permissible / Arid / Leen / Munfasil (2/4/6) */
    Q4_TAJWEED_COLOR_MAD_4_5   = 4, /* "mad-4-5"   - Connected / Obligatory madd (4-5) */
    Q4_TAJWEED_COLOR_MAD_6     = 5, /* "mad-6"     - Necessary madd (6 harakat) */
    Q4_TAJWEED_COLOR_EKHFA     = 6, /* "ekhfa"     - Ghunnah / Ikhfa / Iqlab / Idgham w/ ghunnah */
    Q4_TAJWEED_COLOR_QALQALA   = 7, /* "qalqala"   - Qalqalah (echo) */
    Q4_TAJWEED_COLOR_TAFKHIM   = 8, /* "tafkhim"   - Tafkhim (heavy Lam al-Jalalah / Ra) */
    Q4_TAJWEED_COLOR_COUNT     = 9
} q4_tajweed_mushaf_color_t;

/* =========================================================================
 * Word, Waqf, Tajweed Event & Analysis Output Structs
 * ========================================================================= */

typedef struct q4_quran_word {
    uint32_t             word_index;                     /* Exact 1-based word index */
    uint32_t             line_index;                     /* Exact 1-based line index */
    uint32_t             word_in_line;                   /* Exact 1-based word index in line */
    size_t               byte_start;                     /* Start byte offset in input UTF-8 */
    size_t               byte_end;                       /* Exclusive end byte offset in input */
    char                 uthmani[Q4_QURAN_WORD_UTHMANI_CAP]; /* Full Uthmani UTF-8 (NUL-term) */
    uint16_t             uthmani_len;                    /* Byte length of `uthmani` */
    char                 base[Q4_QURAN_WORD_BASE_CAP];   /* Stripped Arabic base UTF-8 */
    uint16_t             base_len;                       /* Byte length of `base` */
    uint16_t             grapheme_count;                 /* Base Arabic grapheme count */
    uint16_t             harakat_count;                  /* Combining mark count */
    uint32_t             mark_flags;                     /* Q4_QURAN_MARK_* bitmask */
    q4_quran_waqf_type_t trailing_waqf;                  /* Waqf immediately following word */
    bool                 followed_by_ayah_end;           /* True if verse medallion/ayah marker follows */
    bool                 has_sajdah;                     /* True if U+06E9 (۩) Sajdah follows word */
} q4_quran_word_t;

typedef struct q4_quran_waqf_event {
    q4_quran_waqf_type_t type;
    uint32_t             codepoint;        /* U+06D6..U+06DC */
    uint32_t             after_word_index; /* 1-based word index (0 if leading) */
    uint32_t             line_index;       /* 1-based line index */
    uint32_t             muanaqah_pair_id; /* 1-based pair ID for U+06DB (0 otherwise) */
    size_t               byte_offset;      /* Byte offset of mark in input UTF-8 */
} q4_quran_waqf_event_t;

typedef struct q4_quran_tajweed_event {
    q4_tajweed_rule_type_t rule;
    uint32_t               word_index;            /* 1-based primary word index */
    uint32_t               next_word_index;       /* 1-based target word (== word_index if intra-word) */
    uint32_t               line_index;            /* 1-based line index */
    uint16_t               grapheme_index;        /* 0-based grapheme index within primary word */
    uint8_t                harakat_min;           /* Minimum elongation/ghunnah counts (0/2/4/6) */
    uint8_t                harakat_max;           /* Maximum elongation/ghunnah counts (0/2/5/6) */
    uint32_t               trigger_cp;            /* Primary conditioning base/mark Unicode codepoint */
    uint32_t               context_cp;            /* Conditioning neighbor letter codepoint (0 if none) */
    size_t                 byte_start;            /* Byte offset in input UTF-8 */
    size_t                 byte_end;              /* Exclusive byte offset in input UTF-8 */
    bool                   is_cross_word;         /* True if conditioned by next/prev word */
    bool                   crosses_optional_waqf; /* True if cross-word applies in wasl across optional waqf */
} q4_quran_tajweed_event_t;

typedef struct q4_quran_analysis {
    q4_quran_word_t          *words;
    size_t                    word_count;
    size_t                    word_cap;

    q4_quran_waqf_event_t    *waqfs;
    size_t                    waqf_count;
    size_t                    waqf_cap;

    q4_quran_tajweed_event_t *rules;
    size_t                    rule_count;
    size_t                    rule_cap;

    uint32_t                  line_count;
    uint32_t                  ayah_marker_count;
    uint32_t                  sajdah_count;
    uint32_t                  malformed_utf8_count;
    uint32_t                  truncated_flags;
    bool                      legacy_kfgqpc_normalized;

    uint32_t                  rule_histogram[Q4_TAJWEED_RULE_COUNT];
    uint32_t                  waqf_histogram[Q4_WAQF_TYPE_COUNT];
} q4_quran_analysis_t;

/* =========================================================================
 * Public API (Stateless, Reentrant, Thread-Safe)
 * ========================================================================= */

void q4_quran_analysis_init(q4_quran_analysis_t *analysis);
void q4_quran_analysis_free(q4_quran_analysis_t *analysis);

/* Parse exact Uthmani UTF-8 text (`utf8_len` bytes; 0 bytes = valid empty
 * input) and run all deterministic Waqf, Sajdah & Hafs 'an 'Asim Tajweed rules.
 * Automatically detects and handles legacy KFGQPC font codepoints without
 * mutating standard Tanzil Unicode input.
 * Returns 0 on success, -1 on invalid arguments or out-of-memory. */
int q4_quran_analyze_uthmani(const char *utf8_text,
                             size_t utf8_len,
                             q4_quran_analysis_t *out);

int q4_quran_analyze_uthmani_cstr(const char *utf8_cstr,
                                  q4_quran_analysis_t *out);

/* Standalone legacy KFGQPC UTF-8 normalizer: converts legacy font hacks
 * (U+0652 on ا/و/ي when U+06E1 is Sukun -> U+06DF; U+0657 -> U+08F0;
 * U+065E -> U+08F1; U+0656 -> U+08F2; U+06CC Farsi Yeh -> U+064A Arabic Yeh)
 * into clean standard Unicode Uthmani UTF-8. Standard Tanzil text passes
 * through byte-for-byte untouched (*out_modified = false).
 * Returns byte length written (excluding NUL), or (size_t)-1 on invalid args. */
size_t q4_quran_normalize_legacy_kfgqpc(const char *utf8_in,
                                        size_t utf8_in_len,
                                        char *utf8_out,
                                        size_t out_cap,
                                        bool *out_modified);

/* Format a compact, deterministic bilingual Arabic/JSON
 * `<quran_tajweed_analysis>...</quran_tajweed_analysis>` context block
 * strictly bounded by `max_bytes` (including trailing NUL terminator). */
size_t q4_quran_format_context_block(const q4_quran_analysis_t *analysis,
                                     char *out_buf,
                                     size_t max_bytes);

/* Word lookup helpers (1-based indices; return NULL if out of range). */
const q4_quran_word_t *q4_quran_find_word(const q4_quran_analysis_t *analysis,
                                          uint32_t word_index);
const q4_quran_word_t *q4_quran_find_line_word(const q4_quran_analysis_t *analysis,
                                               uint32_t line_index,
                                               uint32_t word_in_line);

/* Metadata lookup helpers (always return non-NULL static UTF-8 strings). */
const char *q4_quran_waqf_code(q4_quran_waqf_type_t type);
const char *q4_quran_waqf_name_ar(q4_quran_waqf_type_t type);
const char *q4_quran_waqf_symbol(q4_quran_waqf_type_t type);

const char *q4_quran_tajweed_code(q4_tajweed_rule_type_t rule);
const char *q4_quran_tajweed_name_ar(q4_tajweed_rule_type_t rule);
const char *q4_quran_tajweed_name_en(q4_tajweed_rule_type_t rule);

/* Clean-room 8-color Mushaf Tajweed palette mapping helpers. */
q4_tajweed_mushaf_color_t q4_quran_tajweed_mushaf_color(q4_tajweed_rule_type_t rule);
const char *q4_quran_tajweed_mushaf_color_key(q4_tajweed_mushaf_color_t color);
const char *q4_quran_tajweed_mushaf_color_hex_light(q4_tajweed_mushaf_color_t color);
const char *q4_quran_tajweed_mushaf_color_hex_dark(q4_tajweed_mushaf_color_t color);
const char *q4_quran_tajweed_mushaf_color_hex_sepia(q4_tajweed_mushaf_color_t color);

#ifdef __cplusplus
}
#endif

#endif /* Q4_QURAN_TAJWEED_H */
