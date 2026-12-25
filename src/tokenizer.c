/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * tokenizer.c - Zero-dependency fast BPE tokenizer & exact Qwen4 chat template
 *
 * Implements:
 *  - Binary tokenizer.q4t loader (raw-byte or GPT-2 byte-unicode encoded)
 *  - Exact Qwen4 pre-tokenizer regex in pure C11 with Unicode \p{L}\p{M}\p{N}\s:
 *    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
 *    | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 *  - O(n log n) min-heap + doubly-linked-list BPE merge loop
 *  - Longest-match special token scanner (strictly disabled when allow_special=false
 *    for anti-injection matching Qwen4 chat_template.jinja!)
 *  - Exact Qwen4 chat template (off|low|high|xhigh, multi-turn, reasoning_content)
 *  - Stateful UTF-8 streaming decoder (never emits broken partial glyphs!)
 *  - Stateful <think> / </think> splitter
 */
#define _GNU_SOURCE
#include "q4_runtime.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(__aarch64__) && !defined(Q4_NO_ASM)
#include <arm_neon.h>
#define Q4_TOK_HAVE_NEON 1
#else
#define Q4_TOK_HAVE_NEON 0
#endif

/* O(1) L1-resident Unicode category bitmasks (exact match to uc_is_* below) */
#define UC_CLS_NONE   0u
#define UC_CLS_LETTER 1u
#define UC_CLS_MARK   2u
#define UC_CLS_NUMBER 4u
#define UC_CLS_SPACE  8u

/* 128 B exact ASCII classification LUT (0x00..0x7F) */
static const uint8_t kAsciiClass128[128] = {
    0,0,0,0,0,0,0,0, 0,8,8,8,8,8,0,0, /* 0x00..0x0F: \t \n \v \f \r = SPACE (8) */
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, /* 0x10..0x1F */
    8,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, /* 0x20..0x2F: ' ' = SPACE (8) */
    4,4,4,4,4,4,4,4, 4,4,0,0,0,0,0,0, /* 0x30..0x3F: '0'..'9' = NUMBER (4) */
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, /* 0x40..0x4F: 'A'..'O' = LETTER (1) */
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,0, /* 0x50..0x5F: 'P'..'Z' = LETTER (1) */
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, /* 0x60..0x6F: 'a'..'o' = LETTER (1) */
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,0  /* 0x70..0x7F: 'p'..'z' = LETTER (1) */
};

/* 256 B exact Arabic block classification LUT (U+0600..U+06FF: letters, Tashkeel, Arabic-Indic digits) */
static const uint8_t kArabicClass256[256] = {
    0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0, /* 0x0600..0x060F */
    2,2,2,2, 2,2,2,2, 2,2,2,0, 0,0,0,0, /* 0x0610..0x061F */
    1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1, /* 0x0620..0x062F */
    1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1, /* 0x0630..0x063F */
    1,1,1,1, 1,1,1,1, 1,1,1,2, 2,2,2,2, /* 0x0640..0x064F */
    2,2,2,2, 2,2,2,2, 2,2,2,2, 2,2,2,2, /* 0x0650..0x065F */
    4,4,4,4, 4,4,4,4, 4,4,0,0, 0,0,1,1, /* 0x0660..0x066F */
    2,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1, /* 0x0670..0x067F */
    1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1, /* 0x0680..0x068F */
    1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1, /* 0x0690..0x069F */
    1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1, /* 0x06A0..0x06AF */
    1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1, /* 0x06B0..0x06BF */
    1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1, /* 0x06C0..0x06CF */
    1,1,1,1, 1,1,2,2, 2,2,2,2, 2,0,0,2, /* 0x06D0..0x06DF */
    2,2,2,2, 2,1,1,2, 2,0,2,2, 2,2,1,1, /* 0x06E0..0x06EF */
    4,4,4,4, 4,4,4,4, 4,4,1,1, 1,0,0,1  /* 0x06F0..0x06FF */
};

/* ---- FNV-1a hashing ---- */
static inline uint64_t fnv1a_bytes(const uint8_t *p, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static inline uint64_t hash_pair_u32(uint32_t a, uint32_t b) {
    uint64_t x = ((uint64_t)a << 32) | (uint64_t)b;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x ? x : 1ULL;
}

static size_t next_pow2(size_t n) {
    size_t p = 16;
    while (p < n) p <<= 1;
    return p;
}

/* ---- Minimal pure-C11 UTF-8 decode & Unicode category classification ---- */
static size_t utf8_decode_one(const uint8_t *s, size_t len, uint32_t *out_cp) {
    if (len == 0) { *out_cp = 0; return 0; }
    uint8_t c0 = s[0];
    if (c0 < 0x80) { *out_cp = c0; return 1; }
    if ((c0 & 0xE0) == 0xC0 && len >= 2 && (s[1] & 0xC0) == 0x80) {
        uint32_t cp = ((uint32_t)(c0 & 0x1F) << 6) | (uint32_t)(s[1] & 0x3F);
        if (cp >= 0x80) { *out_cp = cp; return 2; }
    } else if ((c0 & 0xF0) == 0xE0 && len >= 3 &&
               (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80) {
        uint32_t cp = ((uint32_t)(c0 & 0x0F) << 12) |
                      ((uint32_t)(s[1] & 0x3F) << 6) |
                      (uint32_t)(s[2] & 0x3F);
        if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) { *out_cp = cp; return 3; }
    } else if ((c0 & 0xF8) == 0xF0 && len >= 4 &&
               (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80 && (s[3] & 0xC0) == 0x80) {
        uint32_t cp = ((uint32_t)(c0 & 0x07) << 18) |
                      ((uint32_t)(s[1] & 0x3F) << 12) |
                      ((uint32_t)(s[2] & 0x3F) << 6) |
                      (uint32_t)(s[3] & 0x3F);
        if (cp >= 0x10000 && cp <= 0x10FFFF) { *out_cp = cp; return 4; }
    }
    *out_cp = 0xFFFD;
    return 1;
}

static bool uc_is_space(uint32_t cp) {
    if (cp < 0x80) return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f';
    if (cp == 0x0085 || cp == 0x00A0 || cp == 0x1680 || cp == 0x2028 || cp == 0x2029 ||
        cp == 0x202F || cp == 0x205F || cp == 0x3000) return true;
    return (cp >= 0x2000 && cp <= 0x200A);
}

static bool uc_is_number(uint32_t cp) {
    if (cp >= '0' && cp <= '9') return true;
    if (cp < 0x80) return false;
    return (cp == 0x00B2 || cp == 0x00B3 || cp == 0x00B9 ||
            (cp >= 0x00BC && cp <= 0x00BE) ||
            (cp >= 0x0660 && cp <= 0x0669) || /* Arabic-Indic */
            (cp >= 0x06F0 && cp <= 0x06F9) || /* Extended Arabic-Indic */
            (cp >= 0x0966 && cp <= 0x096F) || /* Devanagari */
            (cp >= 0x09E6 && cp <= 0x09EF) || /* Bengali */
            (cp >= 0x0E50 && cp <= 0x0E59) || /* Thai */
            (cp >= 0x2070 && cp <= 0x2079) || /* Superscripts */
            (cp >= 0x2080 && cp <= 0x2089) || /* Subscripts */
            (cp >= 0x2150 && cp <= 0x2188) || /* Number Forms */
            (cp >= 0x2460 && cp <= 0x249B) || /* Enclosed */
            (cp >= 0xFF10 && cp <= 0xFF19));  /* Fullwidth digits */
}

static bool uc_is_mark(uint32_t cp) {
    if (cp < 0x0300) return false;
    return ((cp >= 0x0300 && cp <= 0x036F) || /* Combining Diacritical */
            (cp >= 0x0483 && cp <= 0x0489) ||
            (cp >= 0x0591 && cp <= 0x05BD) ||
            (cp >= 0x0610 && cp <= 0x061A) ||
            (cp >= 0x064B && cp <= 0x065F) ||
            cp == 0x0670 ||
            (cp >= 0x06D6 && cp <= 0x06DC) || /* Quranic/Arabic combining marks */
            (cp >= 0x06DF && cp <= 0x06E4) ||
            cp == 0x06E7 || cp == 0x06E8 ||
            (cp >= 0x06EA && cp <= 0x06ED) ||
            (cp >= 0x08D3 && cp <= 0x08E1) || /* Arabic Extended-A combining marks */
            (cp >= 0x08E3 && cp <= 0x08FF) ||
            (cp >= 0x0900 && cp <= 0x0903) ||
            (cp >= 0x093A && cp <= 0x094F) ||
            (cp >= 0x0951 && cp <= 0x0957) ||
            (cp >= 0x0E31 && cp <= 0x0E3A) ||
            (cp >= 0x0E47 && cp <= 0x0E4E) ||
            (cp >= 0x1AB0 && cp <= 0x1AFF) ||
            (cp >= 0x1DC0 && cp <= 0x1DFF) ||
            (cp >= 0x20D0 && cp <= 0x20FF) ||
            (cp >= 0xFE00 && cp <= 0xFE0F) || /* Variation Selectors */
            (cp >= 0xFE20 && cp <= 0xFE2F) ||
            (cp >= 0xE0100 && cp <= 0xE01EF));
}

static bool uc_is_letter(uint32_t cp) {
    if (cp < 0x80) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    if (cp == 0x00AA || cp == 0x00B5 || cp == 0x00BA) return true;
    if (cp >= 0x00C0 && cp <= 0x00FF) return (cp != 0x00D7 && cp != 0x00F7);
    if (cp >= 0x0100 && cp <= 0x02C1) return true;  /* Latin Ext A/B, IPA */
    if (cp >= 0x02C6 && cp <= 0x02D1) return true;
    if (cp >= 0x02E0 && cp <= 0x02E4) return true;
    if (cp >= 0x0370 && cp <= 0x052F) {             /* Greek, Coptic, Cyrillic */
        if (cp == 0x0374 || cp == 0x0375 || cp == 0x037E || cp == 0x0384 ||
            cp == 0x0385 || cp == 0x0387 || (cp >= 0x0482 && cp <= 0x0489)) return false;
        return true;
    }
    if (cp >= 0x0531 && cp <= 0x0587) return true;  /* Armenian */
    if (cp >= 0x05D0 && cp <= 0x05F2) return true;  /* Hebrew */
    if (cp >= 0x0620 && cp <= 0x064A) return true;  /* Arabic */
    if (cp >= 0x066E && cp <= 0x06D5 && cp != 0x0670) return true;
    if (cp == 0x06E5 || cp == 0x06E6 || cp == 0x06EE || cp == 0x06EF ||
        (cp >= 0x06FA && cp <= 0x06FC) || cp == 0x06FF) return true;
    if (cp >= 0x0710 && cp <= 0x072F) return true;  /* Syriac */
    if (cp >= 0x0750 && cp <= 0x077F) return true;  /* Arabic Supplement */
    if (cp >= 0x08A0 && cp <= 0x08C9) return true;  /* Arabic Extended-A letters */
    if (cp >= 0x0904 && cp <= 0x0939) return true;  /* Devanagari */
    if (cp >= 0x0958 && cp <= 0x0961) return true;
    if (cp >= 0x0985 && cp <= 0x09B9) return true;  /* Bengali */
    if (cp >= 0x0E01 && cp <= 0x0E30) return true;  /* Thai */
    if (cp >= 0x0E40 && cp <= 0x0E46) return true;
    if (cp >= 0x10A0 && cp <= 0x10FF) return true;  /* Georgian */
    if (cp >= 0x1100 && cp <= 0x11FF) return true;  /* Hangul Jamo */
    if (cp >= 0x1E00 && cp <= 0x1EFF) return true;  /* Latin Ext Additional */
    if (cp >= 0x1F00 && cp <= 0x1FFF) return true;  /* Greek Extended */
    if (cp == 0x2102 || cp == 0x2107 || (cp >= 0x210A && cp <= 0x2113) ||
        cp == 0x2115 || (cp >= 0x2119 && cp <= 0x211D) || cp == 0x2124 ||
        cp == 0x2126 || cp == 0x2128 || (cp >= 0x212A && cp <= 0x212D) ||
        (cp >= 0x212F && cp <= 0x2139)) return true;
    if (cp == 0x3005 || cp == 0x3006 || (cp >= 0x3031 && cp <= 0x3035) ||
        cp == 0x303B || cp == 0x303C) return true;
    if (cp >= 0x3041 && cp <= 0x3096) return true;  /* Hiragana */
    if (cp >= 0x309D && cp <= 0x309F) return true;
    if (cp >= 0x30A1 && cp <= 0x30FA) return true;  /* Katakana */
    if (cp >= 0x30FC && cp <= 0x30FF) return true;
    if (cp >= 0x3105 && cp <= 0x312F) return true;  /* Bopomofo */
    if (cp >= 0x3131 && cp <= 0x318E) return true;  /* Hangul Compat */
    if (cp >= 0x3400 && cp <= 0x4DBF) return true;  /* CJK Ext A */
    if (cp >= 0x4E00 && cp <= 0x9FFF) return true;  /* CJK Unified */
    if (cp >= 0xAC00 && cp <= 0xD7A3) return true;  /* Hangul Syllables */
    if (cp >= 0xF900 && cp <= 0xFAFF) return true;  /* CJK Compat */
    if ((cp >= 0xFB50 && cp <= 0xFBB1) ||           /* Arabic Presentation Forms-A */
        (cp >= 0xFBD3 && cp <= 0xFD3D) ||
        (cp >= 0xFD50 && cp <= 0xFD8F) ||
        (cp >= 0xFD92 && cp <= 0xFDC7) ||
        (cp >= 0xFDF0 && cp <= 0xFDFB)) return true;
    if ((cp >= 0xFE70 && cp <= 0xFE74) ||           /* Arabic Presentation Forms-B */
        (cp >= 0xFE76 && cp <= 0xFEFC)) return true;
    if (cp >= 0xFF21 && cp <= 0xFF3A) return true;  /* Fullwidth A-Z */
    if (cp >= 0xFF41 && cp <= 0xFF5A) return true;  /* Fullwidth a-z */
    if (cp >= 0xFF66 && cp <= 0xFFDC) return true;  /* Halfwidth Katakana/Hangul */
    if (cp >= 0x20000 && cp <= 0x323AF) return true; /* CJK Ext B..H */
    return false;
}

static inline uint8_t uc_classify(uint32_t cp) {
    if (cp < 0x80u) return kAsciiClass128[cp];
    if (cp >= 0x0600u && cp <= 0x06FFu) return kArabicClass256[cp - 0x0600u];
    if (uc_is_letter(cp)) return UC_CLS_LETTER;
    if (uc_is_mark(cp))   return UC_CLS_MARK;
    if (uc_is_number(cp)) return UC_CLS_NUMBER;
    if (uc_is_space(cp))  return UC_CLS_SPACE;
    return UC_CLS_NONE;
}

/* ---- GPT-2 byte <-> unicode decode (if .q4t carries GPT-2 encoded pieces) ---- */
static void build_gpt2_u2b(int16_t u2b[512]) {
    for (int i = 0; i < 512; i++) u2b[i] = -1;
    bool present[256];
    memset(present, 0, sizeof(present));
    for (int b = '!'; b <= '~'; b++) { present[b] = true; u2b[b] = (int16_t)b; }
    for (int b = 0xA1; b <= 0xAC; b++) { present[b] = true; u2b[b] = (int16_t)b; }
    for (int b = 0xAE; b <= 0xFF; b++) { present[b] = true; u2b[b] = (int16_t)b; }
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (!present[b]) {
            u2b[256 + n] = (int16_t)b;
            n++;
        }
    }
}

/* ---- Hash tables ---- */
typedef struct vocab_slot {
    uint64_t hash;
    int32_t  id; /* -1 = empty */
} vocab_slot_t;

typedef struct merge_slot {
    uint64_t key;       /* ((uint64_t)a << 32) | b */
    uint32_t rank;      /* 0..num_merges-1 */
    int32_t  merged_id; /* -1 = empty */
} merge_slot_t;

typedef struct special_entry {
    int32_t  id;
    uint32_t off;
    uint32_t len;
    uint8_t  first_byte;
} special_entry_t;

struct q4_tokenizer {
    uint32_t vocab_size;
    uint32_t num_merges;
    uint32_t num_special;

    int32_t  bos_id;
    int32_t  eos_id;
    int32_t  eot_id;
    int32_t  im_start_id;
    int32_t  im_end_id;
    int32_t  think_open_id;
    int32_t  think_close_id;
    int32_t  vision_start_id;
    int32_t  vision_end_id;
    int32_t  image_pad_id;
    int32_t  video_pad_id;
    int32_t  tool_open_id;
    int32_t  tool_close_id;

    uint8_t  *blob;       /* concatenated raw UTF-8/byte token pieces */
    size_t    blob_size;
    uint32_t *piece_off;  /* [vocab_size] */
    uint16_t *piece_len;  /* [vocab_size] */
    uint8_t  *is_special; /* [vocab_size] */

    int32_t   byte_tok[256]; /* fast 1-byte -> token ID lookup */

    vocab_slot_t *vtab;
    size_t        vmask;

    merge_slot_t *mtab;
    size_t        mmask;

    special_entry_t *specials; /* sorted by descending length for longest-match */
    uint64_t         special_first_mask[4]; /* 256-bit O(1) lead-byte bitmap */
    bool             special_single_lead;
    uint8_t          special_lead_byte;
};

static int32_t vtab_find(const q4_tokenizer_t *tok, const uint8_t *p, size_t len) {
    if (len == 1 && tok->byte_tok[p[0]] >= 0) return tok->byte_tok[p[0]];
    if (!tok->vtab) return -1;
    uint64_t h = fnv1a_bytes(p, len);
    size_t idx = (size_t)h & tok->vmask;
    for (;;) {
        int32_t id = tok->vtab[idx].id;
        if (id < 0) return -1;
        if (tok->vtab[idx].hash == h &&
            tok->piece_len[id] == len &&
            memcmp(tok->blob + tok->piece_off[id], p, len) == 0) {
            return id;
        }
        idx = (idx + 1) & tok->vmask;
    }
}

static void vtab_insert(q4_tokenizer_t *tok, int32_t id) {
    const uint8_t *p = tok->blob + tok->piece_off[id];
    size_t len = tok->piece_len[id];
    if (len == 1 && !tok->is_special[id] && tok->byte_tok[p[0]] < 0) {
        tok->byte_tok[p[0]] = id;
    }
    uint64_t h = fnv1a_bytes(p, len);
    size_t idx = (size_t)h & tok->vmask;
    for (;;) {
        int32_t cur = tok->vtab[idx].id;
        if (cur < 0) {
            tok->vtab[idx].hash = h;
            tok->vtab[idx].id = id;
            return;
        }
        if (tok->vtab[idx].hash == h &&
            tok->piece_len[cur] == len &&
            memcmp(tok->blob + tok->piece_off[cur], p, len) == 0) {
            /* Keep non-special or earlier id */
            return;
        }
        idx = (idx + 1) & tok->vmask;
    }
}

static inline bool mtab_find(const q4_tokenizer_t *tok, int32_t a, int32_t b,
                             uint32_t *out_rank, int32_t *out_merged) {
    if (!tok->mtab || a < 0 || b < 0) return false;
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)b;
    size_t idx = (size_t)hash_pair_u32((uint32_t)a, (uint32_t)b) & tok->mmask;
    for (;;) {
        int32_t mid = tok->mtab[idx].merged_id;
        if (mid < 0) return false;
        if (tok->mtab[idx].key == key) {
            *out_rank = tok->mtab[idx].rank;
            *out_merged = mid;
            return true;
        }
        idx = (idx + 1) & tok->mmask;
    }
}

static void mtab_insert(q4_tokenizer_t *tok, uint32_t a, uint32_t b,
                        uint32_t rank, int32_t merged_id) {
    uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
    size_t idx = (size_t)hash_pair_u32(a, b) & tok->mmask;
    for (;;) {
        if (tok->mtab[idx].merged_id < 0) {
            tok->mtab[idx].key = key;
            tok->mtab[idx].rank = rank;
            tok->mtab[idx].merged_id = merged_id;
            return;
        }
        if (tok->mtab[idx].key == key) return; /* earlier (lower) rank wins */
        idx = (idx + 1) & tok->mmask;
    }
}

static int cmp_special_desc(const void *pa, const void *pb) {
    const special_entry_t *a = (const special_entry_t *)pa;
    const special_entry_t *b = (const special_entry_t *)pb;
    if (a->len > b->len) return -1;
    if (a->len < b->len) return 1;
    return (a->id < b->id) ? -1 : 1;
}

void q4_tok_free(q4_tokenizer_t *tok) {
    if (!tok) return;
    free(tok->blob);
    free(tok->piece_off);
    free(tok->piece_len);
    free(tok->is_special);
    free(tok->vtab);
    free(tok->mtab);
    free(tok->specials);
    free(tok);
}

static int tok_finalize_tables(q4_tokenizer_t *tok) {
    for (int i = 0; i < 256; i++) tok->byte_tok[i] = -1;
    size_t vcap = next_pow2((size_t)tok->vocab_size * 2 + 16);
    tok->vtab = (vocab_slot_t *)malloc(vcap * sizeof(vocab_slot_t));
    if (!tok->vtab) return -1;
    for (size_t i = 0; i < vcap; i++) { tok->vtab[i].hash = 0; tok->vtab[i].id = -1; }
    tok->vmask = vcap - 1;

    uint32_t sp_count = 0;
    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        if (tok->piece_len[i] == 0) continue;
        if (tok->is_special[i]) sp_count++;
        else vtab_insert(tok, (int32_t)i);
    }
    tok->num_special = sp_count;
    memset(tok->special_first_mask, 0, sizeof(tok->special_first_mask));
    tok->special_single_lead = false;
    tok->special_lead_byte   = 0u;
    if (sp_count > 0) {
        tok->specials = (special_entry_t *)malloc(sp_count * sizeof(special_entry_t));
        if (!tok->specials) return -1;
        uint32_t k = 0;
        bool all_same = true;
        uint8_t first_lead = 0u;
        for (uint32_t i = 0; i < tok->vocab_size; i++) {
            if (tok->is_special[i] && tok->piece_len[i] > 0) {
                uint8_t fb = tok->blob[tok->piece_off[i]];
                tok->specials[k].id         = (int32_t)i;
                tok->specials[k].off        = tok->piece_off[i];
                tok->specials[k].len        = tok->piece_len[i];
                tok->specials[k].first_byte = fb;
                tok->special_first_mask[fb >> 6] |= (1ULL << (fb & 63u));
                if (k == 0u) first_lead = fb;
                else if (fb != first_lead) all_same = false;
                k++;
            }
        }
        tok->special_single_lead = all_same;
        tok->special_lead_byte   = first_lead;
        qsort(tok->specials, sp_count, sizeof(special_entry_t), cmp_special_desc);
    }
    return 0;
}

/*
 * Canonical tokenizer.q4t loader (include/q4_format.h: Q4_MAGIC_TOK "Q4TK",
 * version == Q4_FORMAT_VERSION (0x00010000), 4,096 B q4_tok_header_t).
 * Auto-detects raw decoded UTF-8/bytes vs GPT-2 byte-unicode encoding in
 * vocab_strings regardless of whether flags bit 0 denotes byte-level semantics.
 */
static int seek_read(FILE *f, uint64_t off, void *dst, size_t nbytes) {
    if (nbytes == 0) return 0;
    if (fseeko(f, (off_t)off, SEEK_SET) != 0) return -1;
    return (fread(dst, 1, nbytes, f) == nbytes) ? 0 : -1;
}

static int32_t opt_tok_id(uint32_t raw, int32_t fallback) {
    return (raw == 0xFFFFFFFFu) ? fallback : (int32_t)raw;
}

q4_tokenizer_t *q4_tok_load(const char *path) {
    if (!path) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;

    struct stat st;
    if (fstat(fileno(f), &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size < (off_t)sizeof(q4_tok_header_t)) {
        fclose(f);
        return NULL;
    }
    const uint64_t fsize = (uint64_t)st.st_size;

    q4_tok_header_t hdr;
    if (fread(&hdr, sizeof(hdr), 1, f) != 1 ||
        hdr.magic != Q4_MAGIC_TOK ||
        hdr.version != Q4_FORMAT_VERSION ||
        hdr.header_bytes != sizeof(q4_tok_header_t) ||
        hdr.vocab_size == 0 ||
        hdr.vocab_size > (1u << 22)) {
        fclose(f);
        return NULL;
    }

    /* Validate all header table offsets/sizes against actual file size & sane ceilings BEFORE malloc() */
    const uint64_t voff_bytes = ((uint64_t)hdr.vocab_size + 1ULL) * sizeof(uint32_t);
    if (hdr.vocab_strings_bytes > (256ULL * 1024ULL * 1024ULL) ||
        hdr.vocab_offsets_off > fsize || voff_bytes > fsize - hdr.vocab_offsets_off ||
        hdr.vocab_strings_off > fsize || (uint64_t)hdr.vocab_strings_bytes > fsize - hdr.vocab_strings_off) {
        fclose(f);
        return NULL;
    }
    if (hdr.token_types_off != 0u &&
        (hdr.token_types_off > fsize || (uint64_t)hdr.vocab_size > fsize - hdr.token_types_off)) {
        fclose(f);
        return NULL;
    }
    if (hdr.n_added_tokens > 0u && hdr.added_ids_off != 0u) {
        if (hdr.n_added_tokens > hdr.vocab_size ||
            hdr.added_ids_off > fsize ||
            (uint64_t)hdr.n_added_tokens * sizeof(uint32_t) > fsize - hdr.added_ids_off) {
            fclose(f);
            return NULL;
        }
        if (hdr.added_flags_off != 0u &&
            (hdr.added_flags_off > fsize || (uint64_t)hdr.n_added_tokens > fsize - hdr.added_flags_off)) {
            fclose(f);
            return NULL;
        }
    }
    if (hdr.n_merges > 0u && hdr.merges_off != 0u) {
        if (hdr.n_merges > (1u << 23) ||
            hdr.merges_off > fsize ||
            (uint64_t)hdr.n_merges * 3ULL * sizeof(uint32_t) > fsize - hdr.merges_off) {
            fclose(f);
            return NULL;
        }
    }

    q4_tokenizer_t *tok = (q4_tokenizer_t *)calloc(1, sizeof(*tok));
    if (!tok) { fclose(f); return NULL; }

    tok->vocab_size     = hdr.vocab_size;
    tok->num_merges     = hdr.n_merges;
    tok->bos_id         = opt_tok_id(hdr.tok_bos, -1);
    tok->eot_id         = opt_tok_id(hdr.tok_eot, (int32_t)Q4_TOK_ENDOFTEXT);
    tok->im_start_id    = opt_tok_id(hdr.tok_im_start, (int32_t)Q4_TOK_IM_START);
    tok->im_end_id      = opt_tok_id(hdr.tok_im_end, (int32_t)Q4_TOK_IM_END);
    tok->eos_id         = opt_tok_id(hdr.tok_eos, tok->im_end_id);
    tok->think_open_id  = opt_tok_id(hdr.tok_think_start, (int32_t)Q4_TOK_THINK_START);
    tok->think_close_id = opt_tok_id(hdr.tok_think_end, (int32_t)Q4_TOK_THINK_END);

    uint32_t *voff = (uint32_t *)malloc((size_t)voff_bytes);
    uint8_t  *vstr = (uint8_t *)malloc((size_t)hdr.vocab_strings_bytes + 1u);
    uint8_t  *vtyp = (uint8_t *)calloc(hdr.vocab_size, sizeof(uint8_t));
    tok->piece_off  = (uint32_t *)calloc(hdr.vocab_size, sizeof(uint32_t));
    tok->piece_len  = (uint16_t *)calloc(hdr.vocab_size, sizeof(uint16_t));
    tok->is_special = (uint8_t *)calloc(hdr.vocab_size, sizeof(uint8_t));
    if (!voff || !vstr || !vtyp || !tok->piece_off || !tok->piece_len || !tok->is_special) {
        free(voff); free(vstr); free(vtyp); fclose(f); q4_tok_free(tok); return NULL;
    }

    if (seek_read(f, hdr.vocab_offsets_off, voff, (size_t)voff_bytes) != 0 ||
        seek_read(f, hdr.vocab_strings_off, vstr, (size_t)hdr.vocab_strings_bytes) != 0) {
        free(voff); free(vstr); free(vtyp); fclose(f); q4_tok_free(tok); return NULL;
    }
    if (hdr.token_types_off != 0) {
        if (seek_read(f, hdr.token_types_off, vtyp, hdr.vocab_size) != 0) {
            free(voff); free(vstr); free(vtyp); fclose(f); q4_tok_free(tok); return NULL;
        }
    } else {
        memset(vtyp, Q4_TOK_TYPE_NORMAL, hdr.vocab_size);
    }

    /* Mark control/special tokens from token_types[] and optional added_ids/added_flags */
    for (uint32_t i = 0; i < hdr.vocab_size; i++) {
        if (vtyp[i] == Q4_TOK_TYPE_CONTROL) tok->is_special[i] = 1u;
    }
    if (hdr.n_added_tokens > 0 && hdr.added_ids_off != 0) {
        uint32_t *aids = (uint32_t *)malloc((size_t)hdr.n_added_tokens * sizeof(uint32_t));
        uint8_t  *aflg = (uint8_t *)calloc(hdr.n_added_tokens, sizeof(uint8_t));
        if (aids && aflg &&
            seek_read(f, hdr.added_ids_off, aids, (size_t)hdr.n_added_tokens * sizeof(uint32_t)) == 0) {
            if (hdr.added_flags_off != 0) {
                (void)seek_read(f, hdr.added_flags_off, aflg, hdr.n_added_tokens);
            } else {
                memset(aflg, 1u, hdr.n_added_tokens);
            }
            for (uint32_t k = 0; k < hdr.n_added_tokens; k++) {
                if (aids[k] < hdr.vocab_size && (aflg[k] & 1u)) {
                    tok->is_special[aids[k]] = 1u;
                }
            }
        }
        free(aids);
        free(aflg);
    }

    /* Validate EVERY voff[i]..voff[i+1] monotonically (including special & unused entries!)
     * and compute exact required blob_cap with overflow protection before allocating tok->blob. */
    bool has_raw_space = false, has_gpt2_space = false;
    uint64_t need_blob = 0ULL;
    for (uint32_t i = 0; i < hdr.vocab_size; i++) {
        uint32_t a = voff[i], b = voff[i + 1];
        if (b < a || b > hdr.vocab_strings_bytes) {
            free(voff); free(vstr); free(vtyp); fclose(f); q4_tok_free(tok); return NULL;
        }
        uint32_t len = (vtyp[i] == Q4_TOK_TYPE_UNUSED) ? 0u : (b - a);
        if (len > 65535u) len = 65535u;
        if ((uint64_t)len + 1ULL > (uint64_t)UINT32_MAX - need_blob) {
            free(voff); free(vstr); free(vtyp); fclose(f); q4_tok_free(tok); return NULL;
        }
        need_blob += (uint64_t)len + 1ULL;
        if (!tok->is_special[i] && vtyp[i] != Q4_TOK_TYPE_UNUSED) {
            if (len == 1 && vstr[a] == 0x20) has_raw_space = true;
            else if (len == 2 && vstr[a] == 0xC4 && vstr[a + 1] == 0xA0) has_gpt2_space = true;
        }
    }
    if (need_blob > (512ULL * 1024ULL * 1024ULL)) {
        free(voff); free(vstr); free(vtyp); fclose(f); q4_tok_free(tok); return NULL;
    }
    bool decode_gpt2 = ((hdr.flags & 1u) != 0) && !has_raw_space && has_gpt2_space;
    int16_t u2b[512];
    if (decode_gpt2) build_gpt2_u2b(u2b);

    size_t blob_cap = (size_t)need_blob + 16u;
    tok->blob = (uint8_t *)malloc(blob_cap);
    if (!tok->blob) {
        free(voff); free(vstr); free(vtyp); fclose(f); q4_tok_free(tok); return NULL;
    }

    size_t blob_pos = 0;
    for (uint32_t i = 0; i < hdr.vocab_size; i++) {
        uint32_t a = voff[i], b = voff[i + 1];
        uint32_t blen = (vtyp[i] == Q4_TOK_TYPE_UNUSED) ? 0u : (b - a);
        if (blen > 65535u) blen = 65535u;
        if (blob_pos > (size_t)UINT32_MAX || blob_pos >= blob_cap || (size_t)blen + 1u > blob_cap - blob_pos) {
            free(voff); free(vstr); free(vtyp); fclose(f); q4_tok_free(tok); return NULL;
        }
        tok->piece_off[i] = (uint32_t)blob_pos;
        if (decode_gpt2 && !tok->is_special[i] && blen > 0) {
            const uint8_t *src = vstr + a;
            size_t j = 0, out_n = 0;
            while (j < blen) {
                uint32_t cp = 0;
                size_t step = utf8_decode_one(src + j, blen - j, &cp);
                if (cp < 512 && u2b[cp] >= 0) {
                    if (out_n + 1u >= blob_cap - blob_pos) {
                        free(voff); free(vstr); free(vtyp); fclose(f); q4_tok_free(tok); return NULL;
                    }
                    tok->blob[blob_pos + out_n++] = (uint8_t)u2b[cp];
                } else {
                    if (step >= blob_cap - blob_pos - out_n) {
                        free(voff); free(vstr); free(vtyp); fclose(f); q4_tok_free(tok); return NULL;
                    }
                    memcpy(tok->blob + blob_pos + out_n, src + j, step);
                    out_n += step;
                }
                j += step;
            }
            tok->piece_len[i] = (uint16_t)out_n;
            blob_pos += out_n;
        } else {
            if (blen > 0) memcpy(tok->blob + blob_pos, vstr + a, blen);
            tok->piece_len[i] = (uint16_t)blen;
            blob_pos += blen;
        }
        tok->blob[blob_pos++] = 0;
    }
    tok->blob_size = blob_pos;
    free(voff);
    free(vstr);
    free(vtyp);

    if (tok_finalize_tables(tok) != 0) {
        fclose(f); q4_tok_free(tok); return NULL;
    }

    tok->vision_start_id = q4_tok_special_id(tok, "<|vision_start|>");
    if (tok->vision_start_id < 0 && tok->vocab_size > Q4_TOK_VISION_START)
        tok->vision_start_id = (int32_t)Q4_TOK_VISION_START;
    tok->vision_end_id = q4_tok_special_id(tok, "<|vision_end|>");
    if (tok->vision_end_id < 0 && tok->vocab_size > Q4_TOK_VISION_END)
        tok->vision_end_id = (int32_t)Q4_TOK_VISION_END;
    tok->image_pad_id = q4_tok_special_id(tok, "<|image_pad|>");
    if (tok->image_pad_id < 0 && tok->vocab_size > Q4_TOK_IMAGE_PAD)
        tok->image_pad_id = (int32_t)Q4_TOK_IMAGE_PAD;
    tok->video_pad_id = q4_tok_special_id(tok, "<|video_pad|>");
    if (tok->video_pad_id < 0 && tok->vocab_size > Q4_TOK_VIDEO_PAD)
        tok->video_pad_id = (int32_t)Q4_TOK_VIDEO_PAD;
    tok->tool_open_id = q4_tok_special_id(tok, "<tool_call>");
    if (tok->tool_open_id < 0 && tok->vocab_size > Q4_TOK_TOOL_CALL_START)
        tok->tool_open_id = (int32_t)Q4_TOK_TOOL_CALL_START;
    tok->tool_close_id = q4_tok_special_id(tok, "</tool_call>");
    if (tok->tool_close_id < 0 && tok->vocab_size > Q4_TOK_TOOL_CALL_END)
        tok->tool_close_id = (int32_t)Q4_TOK_TOOL_CALL_END;

    if (hdr.n_merges > 0 && hdr.merges_off != 0) {
        size_t mcap = next_pow2((size_t)hdr.n_merges * 2 + 16);
        tok->mtab = (merge_slot_t *)malloc(mcap * sizeof(merge_slot_t));
        uint32_t *mbuf = (uint32_t *)malloc((size_t)hdr.n_merges * 3 * sizeof(uint32_t));
        if (!tok->mtab || !mbuf) {
            free(mbuf); fclose(f); q4_tok_free(tok); return NULL;
        }
        if (seek_read(f, hdr.merges_off, mbuf, (size_t)hdr.n_merges * 3 * sizeof(uint32_t)) != 0) {
            free(mbuf); fclose(f); q4_tok_free(tok); return NULL;
        }
        for (size_t i = 0; i < mcap; i++) {
            tok->mtab[i].key = 0;
            tok->mtab[i].rank = UINT32_MAX;
            tok->mtab[i].merged_id = -1;
        }
        tok->mmask = mcap - 1;
        for (uint32_t r = 0; r < hdr.n_merges; r++) {
            uint32_t ia = mbuf[r * 3 + 0];
            uint32_t ib = mbuf[r * 3 + 1];
            uint32_t im = mbuf[r * 3 + 2];
            if (ia < tok->vocab_size && ib < tok->vocab_size && im < tok->vocab_size) {
                mtab_insert(tok, ia, ib, r, (int32_t)im);
            }
        }
        free(mbuf);
    }

    (void)q4_fadvise_dontneed(fileno(f), 0ULL, 0ULL);
    fclose(f);
    return tok;
}

q4_tokenizer_t *q4_tok_create_dummy(uint32_t vocab_size) {
    if (vocab_size < 512) vocab_size = 512;
    q4_tokenizer_t *tok = (q4_tokenizer_t *)calloc(1, sizeof(*tok));
    if (!tok) return NULL;

    bool full = (vocab_size > Q4_TOK_THINK_CLOSE);
    tok->vocab_size      = vocab_size;
    tok->eot_id          = full ? (int32_t)Q4_TOK_ENDOFTEXT       : 256;
    tok->bos_id          = tok->eot_id;
    tok->im_start_id     = full ? (int32_t)Q4_TOK_IM_START        : 257;
    tok->im_end_id       = full ? (int32_t)Q4_TOK_IM_END          : 258;
    tok->eos_id          = tok->im_end_id;
    tok->think_open_id   = full ? (int32_t)Q4_TOK_THINK_OPEN      : 259;
    tok->think_close_id  = full ? (int32_t)Q4_TOK_THINK_CLOSE     : 260;
    tok->vision_start_id = full ? (int32_t)Q4_TOK_VISION_START    : 261;
    tok->vision_end_id   = full ? (int32_t)Q4_TOK_VISION_END      : 262;
    tok->image_pad_id    = full ? (int32_t)Q4_TOK_IMAGE_PAD       : 263;
    tok->video_pad_id    = full ? (int32_t)Q4_TOK_VIDEO_PAD       : 264;
    tok->tool_open_id    = full ? (int32_t)Q4_TOK_TOOL_CALL_START : 265;
    tok->tool_close_id   = full ? (int32_t)Q4_TOK_TOOL_CALL_END   : 266;

    tok->piece_off  = (uint32_t *)calloc(vocab_size, sizeof(uint32_t));
    tok->piece_len  = (uint16_t *)calloc(vocab_size, sizeof(uint16_t));
    tok->is_special = (uint8_t *)calloc(vocab_size, sizeof(uint8_t));
    tok->blob       = (uint8_t *)malloc(2048);
    if (!tok->piece_off || !tok->piece_len || !tok->is_special || !tok->blob) {
        q4_tok_free(tok); return NULL;
    }
    size_t pos = 0;
    for (uint32_t b = 0; b < 256; b++) {
        tok->piece_off[b] = (uint32_t)pos;
        tok->piece_len[b] = 1;
        tok->blob[pos++] = (uint8_t)b;
        tok->blob[pos++] = 0;
    }
    struct { int32_t id; const char *s; } sps[] = {
        { tok->eot_id,          "<|endoftext|>" },
        { tok->im_start_id,     "<|im_start|>" },
        { tok->im_end_id,       "<|im_end|>" },
        { tok->think_open_id,   "<think>" },
        { tok->think_close_id,  "</think>" },
        { tok->vision_start_id, "<|vision_start|>" },
        { tok->vision_end_id,   "<|vision_end|>" },
        { tok->image_pad_id,    "<|image_pad|>" },
        { tok->video_pad_id,    "<|video_pad|>" },
        { tok->tool_open_id,    "<tool_call>" },
        { tok->tool_close_id,   "</tool_call>" },
    };
    for (size_t i = 0; i < sizeof(sps) / sizeof(sps[0]); i++) {
        size_t l = strlen(sps[i].s);
        tok->piece_off[sps[i].id] = (uint32_t)pos;
        tok->piece_len[sps[i].id] = (uint16_t)l;
        tok->is_special[sps[i].id] = 1;
        memcpy(tok->blob + pos, sps[i].s, l + 1);
        pos += l + 1;
    }
    tok->blob_size = pos;
    if (tok_finalize_tables(tok) != 0) { q4_tok_free(tok); return NULL; }
    return tok;
}

uint32_t q4_tok_vocab_size(const q4_tokenizer_t *tok) {
    return tok ? tok->vocab_size : 0;
}

bool q4_tok_is_stop(const q4_tokenizer_t *tok, int32_t id) {
    if (!tok) return false;
    return id == tok->eos_id || id == tok->im_end_id || id == tok->eot_id;
}

int32_t q4_tok_special_id(const q4_tokenizer_t *tok, const char *name) {
    if (!tok || !name) return -1;
    size_t l = strlen(name);
    if (l == 0u) return -1;
    uint8_t fb = (uint8_t)name[0];
    if (((tok->special_first_mask[fb >> 6] >> (fb & 63u)) & 1ULL) == 0ULL) return -1;
    for (uint32_t i = 0; i < tok->num_special; i++) {
        if (tok->specials[i].first_byte == fb &&
            tok->specials[i].len == l &&
            memcmp(tok->blob + tok->specials[i].off, name, l) == 0) {
            return tok->specials[i].id;
        }
    }
    return -1;
}

size_t q4_tok_piece(const q4_tokenizer_t *tok, int32_t id, const uint8_t **out_ptr) {
    if (!tok || id < 0 || (uint32_t)id >= tok->vocab_size) {
        if (out_ptr) *out_ptr = NULL;
        return 0;
    }
    if (out_ptr) *out_ptr = tok->blob + tok->piece_off[id];
    return tok->piece_len[id];
}

/* ---- Exact Qwen4 pre-tokenizer single-piece scanner ----
 * Pattern:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)
 * | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
 * | \p{N}
 * |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
 * | \s*[\r\n]+
 * | \s+(?!\S)
 * | \s+
 */
/* Fast inner scanner for [\p{L}\p{M}]+ after the initial letter/mark match */
static inline size_t scan_letters_marks(const uint8_t *s, size_t len, size_t p) {
    while (p < len) {
        uint8_t b0 = s[p];
        if (b0 < 0x80u) {
            if (kAsciiClass128[b0] != UC_CLS_LETTER) break;
            p++;
            continue;
        }
        /* Fast 2-byte Arabic block U+0600..U+06FF (letters + Tashkeel combining marks) */
        if ((b0 & 0xFCu) == 0xD8u && p + 1u < len && (s[p + 1u] & 0xC0u) == 0x80u) {
            uint8_t cls = kArabicClass256[(((uint32_t)b0 & 3u) << 6) | ((uint32_t)s[p + 1u] & 0x3Fu)];
            if ((cls & (UC_CLS_LETTER | UC_CLS_MARK)) == 0u) break;
            p += 2u;
            continue;
        }
        uint32_t cp = 0u;
        size_t st = utf8_decode_one(s + p, len - p, &cp);
        if ((uc_classify(cp) & (UC_CLS_LETTER | UC_CLS_MARK)) == 0u) break;
        p += st;
    }
    return p;
}

static size_t qwen4_next_piece(const uint8_t *s, size_t len) {
    if (len == 0) return 0;

    uint8_t b0 = s[0];

    /* Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (b0 == '\'' && len >= 2) {
        int c1 = tolower((unsigned char)s[1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (len >= 3) {
            int c2 = tolower((unsigned char)s[2]);
            if ((c1 == 'r' && c2 == 'e') ||
                (c1 == 'v' && c2 == 'e') ||
                (c1 == 'l' && c2 == 'l')) return 3;
        }
    }

    /* Ultra-fast ASCII & 2-byte Arabic lead classification */
    uint32_t cp0 = 0u;
    size_t   st0 = 1u;
    uint8_t  cls0 = UC_CLS_NONE;
    if (b0 < 0x80u) {
        cp0  = b0;
        cls0 = kAsciiClass128[b0];
    } else if ((b0 & 0xFCu) == 0xD8u && len >= 2u && (s[1] & 0xC0u) == 0x80u) {
        st0  = 2u;
        cp0  = (((uint32_t)b0 & 0x1Fu) << 6) | ((uint32_t)s[1] & 0x3Fu);
        cls0 = kArabicClass256[cp0 - 0x0600u];
    } else {
        st0  = utf8_decode_one(s, len, &cp0);
        cls0 = uc_classify(cp0);
    }

    /* Alt 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
    if ((cls0 & (UC_CLS_LETTER | UC_CLS_MARK)) != 0u) {
        return scan_letters_marks(s, len, st0);
    }
    if (cp0 != '\r' && cp0 != '\n' && cls0 != UC_CLS_NUMBER && st0 < len) {
        uint8_t b1 = s[st0];
        size_t  st1 = 1u;
        uint8_t cls1 = UC_CLS_NONE;
        if (b1 < 0x80u) {
            cls1 = kAsciiClass128[b1];
        } else if ((b1 & 0xFCu) == 0xD8u && st0 + 1u < len && (s[st0 + 1u] & 0xC0u) == 0x80u) {
            st1  = 2u;
            cls1 = kArabicClass256[(((uint32_t)b1 & 3u) << 6) | ((uint32_t)s[st0 + 1u] & 0x3Fu)];
        } else {
            uint32_t cp1 = 0u;
            st1  = utf8_decode_one(s + st0, len - st0, &cp1);
            cls1 = uc_classify(cp1);
        }
        if ((cls1 & (UC_CLS_LETTER | UC_CLS_MARK)) != 0u) {
            return scan_letters_marks(s, len, st0 + st1);
        }
    }

    /* Alt 3: \p{N} (single digit) */
    if (cls0 == UC_CLS_NUMBER) return st0;

    /* Alt 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* */
    {
        size_t p = (b0 == ' ') ? 1u : 0u;
        if (p < len) {
            uint8_t bp = s[p];
            size_t  st = 1u;
            uint8_t cl = UC_CLS_NONE;
            if (bp < 0x80u) {
                cl = kAsciiClass128[bp];
            } else if ((bp & 0xFCu) == 0xD8u && p + 1u < len && (s[p + 1u] & 0xC0u) == 0x80u) {
                st = 2u;
                cl = kArabicClass256[(((uint32_t)bp & 3u) << 6) | ((uint32_t)s[p + 1u] & 0x3Fu)];
            } else {
                uint32_t cp = 0u;
                st = utf8_decode_one(s + p, len - p, &cp);
                cl = uc_classify(cp);
            }
            if (cl == UC_CLS_NONE) {
                p += st;
                while (p < len) {
                    uint8_t bx = s[p];
                    if (bx < 0x80u) {
                        if (kAsciiClass128[bx] != UC_CLS_NONE) break;
                        p++;
                        continue;
                    }
                    if ((bx & 0xFCu) == 0xD8u && p + 1u < len && (s[p + 1u] & 0xC0u) == 0x80u) {
                        if (kArabicClass256[(((uint32_t)bx & 3u) << 6) | ((uint32_t)s[p + 1u] & 0x3Fu)] != UC_CLS_NONE) {
                            break;
                        }
                        p += 2u;
                        continue;
                    }
                    uint32_t cp = 0u;
                    st = utf8_decode_one(s + p, len - p, &cp);
                    if (uc_classify(cp) != UC_CLS_NONE) break;
                    p += st;
                }
                while (p < len && (s[p] == '\r' || s[p] == '\n')) p++;
                return p;
            }
        }
    }

    /* Alt 5, 6, 7: whitespace runs (O(1) single-pass prev_p tracking) */
    if (cls0 == UC_CLS_SPACE) {
        size_t p = st0;
        size_t prev_p = 0u;
        size_t last_nl_end = (cp0 == '\r' || cp0 == '\n') ? st0 : 0u;
        while (p < len) {
            uint8_t bx = s[p];
            if (bx < 0x80u) {
                if (kAsciiClass128[bx] != UC_CLS_SPACE) break;
                prev_p = p;
                p++;
                if (bx == '\r' || bx == '\n') last_nl_end = p;
                continue;
            }
            uint32_t cp = 0u;
            size_t st = utf8_decode_one(s + p, len - p, &cp);
            if (!uc_is_space(cp)) break;
            prev_p = p;
            p += st;
        }
        /* Alt 5: \s*[\r\n]+ (greedy up to last CR/LF in contiguous whitespace) */
        if (last_nl_end > 0u) return last_nl_end;
        /* Alt 6: \s+(?!\S) -> if followed by non-space, leave the final whitespace char! */
        if (p < len && prev_p > 0u) return prev_p;
        /* Alt 7: \s+ */
        return p;
    }

    return st0;
}

/* ---- Min-heap BPE merge over a single piece ---- */
typedef struct bpe_node {
    int32_t  tok;
    int32_t  prev;
    int32_t  next;
    uint32_t gen;  /* incremented when node modified/removed to skip stale heap items */
    bool     alive;
} bpe_node_t;

typedef struct bpe_edge {
    uint32_t rank;
    int32_t  left;
    int32_t  merged;
    uint32_t gen_l;
    uint32_t gen_r;
} bpe_edge_t;

static inline bool edge_lt(bpe_edge_t a, bpe_edge_t b) {
    return (a.rank < b.rank) || (a.rank == b.rank && a.left < b.left);
}

static void bpe_heap_push(bpe_edge_t **h, bpe_edge_t *stack_buf,
                          size_t *n, size_t *cap, bpe_edge_t e) {
    if (*n >= *cap) {
        size_t nc = (*cap) ? (*cap * 2u) : 64u;
        bpe_edge_t *nh = NULL;
        if (*h == stack_buf) {
            nh = (bpe_edge_t *)malloc(nc * sizeof(bpe_edge_t));
            if (!nh) return;
            memcpy(nh, stack_buf, (*n) * sizeof(bpe_edge_t));
        } else {
            nh = (bpe_edge_t *)realloc(*h, nc * sizeof(bpe_edge_t));
            if (!nh) return;
        }
        *h = nh;
        *cap = nc;
    }
    size_t i = (*n)++;
    (*h)[i] = e;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (!edge_lt((*h)[i], (*h)[p])) break;
        bpe_edge_t tmp = (*h)[i]; (*h)[i] = (*h)[p]; (*h)[p] = tmp;
        i = p;
    }
}

static bpe_edge_t bpe_heap_pop(bpe_edge_t *h, size_t *n) {
    bpe_edge_t top = h[0];
    size_t sz = --(*n);
    if (sz > 0) {
        h[0] = h[sz];
        size_t i = 0;
        for (;;) {
            size_t l = 2 * i + 1, r = l + 1, sm = i;
            if (l < sz && edge_lt(h[l], h[sm])) sm = l;
            if (r < sz && edge_lt(h[r], h[sm])) sm = r;
            if (sm == i) break;
            bpe_edge_t tmp = h[i]; h[i] = h[sm]; h[sm] = tmp;
            i = sm;
        }
    }
    return top;
}

/* ---- Per-call lock-free BPE piece memo cache (0 shared state, 0 TSan races, 0 persistent RAM) ----
 * 48 B key / 16 IDs covers vocalized Arabic Tashkeel words (4 B/vocalized letter -> up to 12 chars)
 * as well as long code identifiers and JSON keys. */
#define BPE_PCACHE_MAX_KEY 48u
#define BPE_PCACHE_MAX_IDS 16u
#define BPE_PCACHE_STACK_N 64u
#define BPE_PCACHE_HEAP_N  512u

typedef struct bpe_pcache_slot {
    uint64_t hash;
    uint8_t  key_len;
    uint8_t  n_ids;
    uint8_t  key[BPE_PCACHE_MAX_KEY];
    int32_t  ids[BPE_PCACHE_MAX_IDS];
} bpe_pcache_slot_t;

typedef struct bpe_pcache {
    bpe_pcache_slot_t *slots;
    size_t             mask;
    bool               heap_owned;
} bpe_pcache_t;

static inline void bpe_pcache_init(bpe_pcache_t *pc, bpe_pcache_slot_t *stack_slots, size_t hint_bytes) {
    pc->slots = NULL;
    pc->mask  = 0u;
    pc->heap_owned = false;
    if (hint_bytes >= 2048u) {
        bpe_pcache_slot_t *hs = (bpe_pcache_slot_t *)calloc(BPE_PCACHE_HEAP_N, sizeof(bpe_pcache_slot_t));
        if (hs) {
            pc->slots = hs;
            pc->mask  = BPE_PCACHE_HEAP_N - 1u;
            pc->heap_owned = true;
            return;
        }
    }
    if (hint_bytes >= 128u && stack_slots) {
        memset(stack_slots, 0, BPE_PCACHE_STACK_N * sizeof(bpe_pcache_slot_t));
        pc->slots = stack_slots;
        pc->mask  = BPE_PCACHE_STACK_N - 1u;
    }
}

static inline void bpe_pcache_destroy(bpe_pcache_t *pc) {
    if (pc && pc->heap_owned) {
        free(pc->slots);
    }
    if (pc) {
        pc->slots = NULL;
        pc->mask  = 0u;
        pc->heap_owned = false;
    }
}

/* ---- Growable ID buffer & unified zero-overhead token sink ---- */
typedef struct id_vec {
    int32_t *data;
    size_t   len;
    size_t   cap;
    bool     oom;
} id_vec_t;

static void id_vec_reserve(id_vec_t *v, size_t extra) {
    if (v->oom) return;
    if (v->len + extra <= v->cap) return;
    size_t nc = v->cap ? v->cap * 2u : 256u;
    while (nc < v->len + extra) nc *= 2u;
    int32_t *nd = (int32_t *)realloc(v->data, nc * sizeof(int32_t));
    if (!nd) { v->oom = true; return; }
    v->data = nd;
    v->cap = nc;
}

static inline void id_vec_push(id_vec_t *v, int32_t id) {
    id_vec_reserve(v, 1u);
    if (!v->oom) v->data[v->len++] = id;
}

typedef struct tok_sink {
    int32_t  *out;
    int32_t   cap;
    int32_t   count;
    id_vec_t *vec; /* If non-NULL, emit directly into growable id_vec (single-pass chat encode!) */
} tok_sink_t;

static inline void tok_sink_emit1(tok_sink_t *sk, int32_t id) {
    if (sk->vec) {
        id_vec_push(sk->vec, id);
    } else if (sk->out && sk->count < sk->cap) {
        sk->out[sk->count] = id;
    }
    sk->count++;
}

static inline void tok_sink_emit_n(tok_sink_t *sk, const int32_t *ids, size_t n) {
    if (n == 0u) return;
    if (sk->vec) {
        id_vec_reserve(sk->vec, n);
        if (!sk->vec->oom) {
            memcpy(sk->vec->data + sk->vec->len, ids, n * sizeof(int32_t));
            sk->vec->len += n;
        }
    } else if (sk->out && sk->count < sk->cap) {
        size_t avail = (size_t)(sk->cap - sk->count);
        size_t cp = (n < avail) ? n : avail;
        memcpy(sk->out + sk->count, ids, cp * sizeof(int32_t));
    }
    sk->count += (int32_t)n;
}

/* Exact register-resident small-piece BPE (2 <= len <= 32): zero heap, zero malloc,
 * covers both English/Code and vocalized Arabic UTF-8 words with exact (rank ASC, left ASC) parity! */
static size_t encode_piece_small_bpe(const q4_tokenizer_t *tok,
                                     const uint8_t *p, size_t len,
                                     int32_t out_ids[32]) {
    uint32_t pair_rank[32];
    int32_t  pair_merged[32];
    size_t m = len;
    for (size_t i = 0u; i < m; i++) {
        int32_t bid = tok->byte_tok[p[i]];
        out_ids[i] = (bid >= 0) ? bid : 0;
    }
    for (size_t i = 0u; i + 1u < m; i++) {
        uint32_t rk = UINT32_MAX;
        int32_t  md = -1;
        if (mtab_find(tok, out_ids[i], out_ids[i + 1u], &rk, &md)) {
            pair_rank[i]   = rk;
            pair_merged[i] = md;
        } else {
            pair_rank[i]   = UINT32_MAX;
            pair_merged[i] = -1;
        }
    }
    while (m > 1u) {
        uint32_t best_rk = UINT32_MAX;
        size_t   best_i  = 0u;
        for (size_t i = 0u; i + 1u < m; i++) {
            if (pair_rank[i] < best_rk) { /* strict '<' preserves smallest left index on ties */
                best_rk = pair_rank[i];
                best_i  = i;
            }
        }
        if (best_rk == UINT32_MAX) break;

        out_ids[best_i] = pair_merged[best_i];
        size_t tail = m - best_i - 2u;
        if (tail > 0u) {
            memmove(out_ids + best_i + 1u, out_ids + best_i + 2u, tail * sizeof(int32_t));
            if (tail > 1u) {
                memmove(pair_rank + best_i + 1u, pair_rank + best_i + 2u, (tail - 1u) * sizeof(uint32_t));
                memmove(pair_merged + best_i + 1u, pair_merged + best_i + 2u, (tail - 1u) * sizeof(int32_t));
            }
        }
        m--;

        if (best_i > 0u) {
            uint32_t rk = UINT32_MAX; int32_t md = -1;
            if (mtab_find(tok, out_ids[best_i - 1u], out_ids[best_i], &rk, &md)) {
                pair_rank[best_i - 1u]   = rk;
                pair_merged[best_i - 1u] = md;
            } else {
                pair_rank[best_i - 1u]   = UINT32_MAX;
                pair_merged[best_i - 1u] = -1;
            }
        }
        if (best_i + 1u < m) {
            uint32_t rk = UINT32_MAX; int32_t md = -1;
            if (mtab_find(tok, out_ids[best_i], out_ids[best_i + 1u], &rk, &md)) {
                pair_rank[best_i]   = rk;
                pair_merged[best_i] = md;
            } else {
                pair_rank[best_i]   = UINT32_MAX;
                pair_merged[best_i] = -1;
            }
        }
    }
    return m;
}

static void encode_piece_sink(const q4_tokenizer_t *tok,
                              const uint8_t *p, size_t len,
                              bpe_pcache_t *pcache,
                              tok_sink_t *sk) {
    if (len == 0u) return;

    /* Fast path 1: single byte */
    if (len == 1u) {
        int32_t bid = tok->byte_tok[p[0]];
        if (bid >= 0) {
            tok_sink_emit1(sk, bid);
            return;
        }
        int32_t direct = vtab_find(tok, p, 1u);
        tok_sink_emit1(sk, (direct >= 0 && !tok->is_special[direct]) ? direct : 0);
        return;
    }

    /* Fast path 2: per-call piece memo cache (covers both direct vocab hits & repeated multi-token BPE!) */
    uint64_t h_piece = 0ULL;
    bpe_pcache_slot_t *cslot = NULL;
    if (pcache && pcache->slots && len <= BPE_PCACHE_MAX_KEY) {
        h_piece = fnv1a_bytes(p, len);
        cslot = &pcache->slots[(size_t)h_piece & pcache->mask];
        if (cslot->hash == h_piece && cslot->key_len == (uint8_t)len &&
            memcmp(cslot->key, p, len) == 0) {
            tok_sink_emit_n(sk, cslot->ids, cslot->n_ids);
            return;
        }
    }

    /* Fast path 3: exact whole-piece hit in vocab table */
    int32_t direct = vtab_find(tok, p, len);
    if (direct >= 0 && !tok->is_special[direct]) {
        if (cslot) {
            cslot->hash    = h_piece;
            cslot->key_len = (uint8_t)len;
            cslot->n_ids   = 1u;
            memcpy(cslot->key, p, len);
            cslot->ids[0]  = direct;
        }
        tok_sink_emit1(sk, direct);
        return;
    }

    if (tok->num_merges == 0u) {
        for (size_t i = 0u; i < len; i++) {
            int32_t bid = tok->byte_tok[p[i]];
            tok_sink_emit1(sk, (bid >= 0) ? bid : 0);
        }
        return;
    }

    /* Fast path 4: small piece (2 <= len <= 32) register-resident exact BPE (0 malloc/heap!) */
    if (len <= 32u) {
        int32_t small_ids[32];
        size_t n_out = encode_piece_small_bpe(tok, p, len, small_ids);
        if (cslot && n_out <= BPE_PCACHE_MAX_IDS) {
            cslot->hash    = h_piece;
            cslot->key_len = (uint8_t)len;
            cslot->n_ids   = (uint8_t)n_out;
            memcpy(cslot->key, p, len);
            memcpy(cslot->ids, small_ids, n_out * sizeof(int32_t));
        }
        tok_sink_emit_n(sk, small_ids, n_out);
        return;
    }

    /* General O(n log n) min-heap + doubly-linked list BPE with stack_nodes[128] & stack_heap[256] */
    bpe_node_t stack_nodes[128];
    bpe_node_t *nodes = (len <= 128u) ? stack_nodes : (bpe_node_t *)malloc(len * sizeof(bpe_node_t));
    if (!nodes) {
        /* Never silently drop user text on OOM: fall back to raw byte emission */
        for (size_t i = 0u; i < len; i++) {
            int32_t bid = tok->byte_tok[p[i]];
            tok_sink_emit1(sk, (bid >= 0) ? bid : 0);
        }
        return;
    }

    for (size_t i = 0u; i < len; i++) {
        int32_t bid = tok->byte_tok[p[i]];
        nodes[i].tok   = (bid >= 0) ? bid : 0;
        nodes[i].prev  = (i > 0u) ? (int32_t)(i - 1u) : -1;
        nodes[i].next  = (i + 1u < len) ? (int32_t)(i + 1u) : -1;
        nodes[i].gen   = 0u;
        nodes[i].alive = true;
    }

    bpe_edge_t stack_heap[256];
    bpe_edge_t *heap = stack_heap;
    size_t hlen = 0u, hcap = 256u;
    for (size_t i = 0u; i + 1u < len; i++) {
        uint32_t rank = 0u; int32_t mid = -1;
        if (mtab_find(tok, nodes[i].tok, nodes[i + 1u].tok, &rank, &mid)) {
            bpe_edge_t e = { rank, (int32_t)i, mid, 0u, 0u };
            bpe_heap_push(&heap, stack_heap, &hlen, &hcap, e);
        }
    }

    while (hlen > 0u) {
        bpe_edge_t e = bpe_heap_pop(heap, &hlen);
        int32_t l = e.left;
        if (!nodes[l].alive || nodes[l].gen != e.gen_l) continue;
        int32_t r = nodes[l].next;
        if (r < 0 || !nodes[r].alive || nodes[r].gen != e.gen_r) continue;

        /* Merge r into l */
        nodes[l].tok = e.merged;
        nodes[l].gen++;
        int32_t rn = nodes[r].next;
        nodes[l].next = rn;
        if (rn >= 0) nodes[rn].prev = l;
        nodes[r].alive = false;
        nodes[r].gen++;

        int32_t lp = nodes[l].prev;
        if (lp >= 0) {
            uint32_t rank = 0u; int32_t mid = -1;
            if (mtab_find(tok, nodes[lp].tok, nodes[l].tok, &rank, &mid)) {
                bpe_edge_t ne = { rank, lp, mid, nodes[lp].gen, nodes[l].gen };
                bpe_heap_push(&heap, stack_heap, &hlen, &hcap, ne);
            }
        }
        if (rn >= 0) {
            uint32_t rank = 0u; int32_t mid = -1;
            if (mtab_find(tok, nodes[l].tok, nodes[rn].tok, &rank, &mid)) {
                bpe_edge_t ne = { rank, l, mid, nodes[l].gen, nodes[rn].gen };
                bpe_heap_push(&heap, stack_heap, &hlen, &hcap, ne);
            }
        }
    }

    int32_t cache_buf[BPE_PCACHE_MAX_IDS];
    size_t  n_emitted = 0u;
    for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
        if (nodes[cur].alive) {
            if (cslot && n_emitted < BPE_PCACHE_MAX_IDS) {
                cache_buf[n_emitted] = nodes[cur].tok;
            }
            n_emitted++;
            tok_sink_emit1(sk, nodes[cur].tok);
        }
    }
    if (cslot && n_emitted > 0u && n_emitted <= BPE_PCACHE_MAX_IDS) {
        cslot->hash    = h_piece;
        cslot->key_len = (uint8_t)len;
        cslot->n_ids   = (uint8_t)n_emitted;
        memcpy(cslot->key, p, len);
        memcpy(cslot->ids, cache_buf, n_emitted * sizeof(int32_t));
    }

    if (heap != stack_heap) free(heap);
    if (nodes != stack_nodes) free(nodes);
}

static void encode_span_plain_sink(const q4_tokenizer_t *tok,
                                   const uint8_t *s, size_t len,
                                   bpe_pcache_t *pcache,
                                   tok_sink_t *sk) {
    size_t pos = 0u;
    while (pos < len) {
        size_t step = qwen4_next_piece(s + pos, len - pos);
        if (step == 0u) step = 1u;
        encode_piece_sink(tok, s + pos, step, pcache, sk);
        pos += step;
    }
}

static void encode_dispatch_sink(const q4_tokenizer_t *tok,
                                 const uint8_t *s, size_t text_len,
                                 bool allow_special,
                                 bpe_pcache_t *pcache,
                                 tok_sink_t *sk) {
    if (!allow_special || tok->num_special == 0u) {
        encode_span_plain_sink(tok, s, text_len, pcache, sk);
        return;
    }

    size_t span_start = 0u;
    size_t pos = 0u;
    while (pos < text_len) {
        if (tok->special_single_lead) {
            const uint8_t *hit = (const uint8_t *)memchr(s + pos, tok->special_lead_byte, text_len - pos);
            if (!hit) break;
            pos = (size_t)(hit - s);
        } else {
            while (pos < text_len) {
                uint8_t c = s[pos];
                if (((tok->special_first_mask[c >> 6] >> (c & 63u)) & 1ULL) != 0ULL) break;
                pos++;
            }
            if (pos >= text_len) break;
        }

        int32_t matched_id  = -1;
        size_t  matched_len = 0u;
        uint8_t c0 = s[pos];
        for (uint32_t i = 0u; i < tok->num_special; i++) {
            if (tok->specials[i].first_byte != c0) continue;
            size_t sl = tok->specials[i].len;
            if (sl <= text_len - pos &&
                memcmp(s + pos, tok->blob + tok->specials[i].off, sl) == 0) {
                matched_id  = tok->specials[i].id;
                matched_len = sl;
                break;
            }
        }
        if (matched_id >= 0) {
            if (pos > span_start) {
                encode_span_plain_sink(tok, s + span_start, pos - span_start, pcache, sk);
            }
            tok_sink_emit1(sk, matched_id);
            pos += matched_len;
            span_start = pos;
        } else {
            pos++;
        }
    }
    if (text_len > span_start) {
        encode_span_plain_sink(tok, s + span_start, text_len - span_start, pcache, sk);
    }
}

int32_t q4_tok_encode(const q4_tokenizer_t *tok,
                      const char *text, size_t text_len,
                      bool allow_special,
                      int32_t *out_ids, int32_t out_cap) {
    if (!tok || (!text && text_len > 0u)) return 0;
    bpe_pcache_slot_t stack_slots[BPE_PCACHE_STACK_N];
    bpe_pcache_t pcache;
    bpe_pcache_init(&pcache, stack_slots, text_len);
    tok_sink_t sk = { out_ids, out_cap, 0, NULL };
    encode_dispatch_sink(tok, (const uint8_t *)text, text_len, allow_special, &pcache, &sk);
    bpe_pcache_destroy(&pcache);
    return sk.count;
}

size_t q4_tok_decode(const q4_tokenizer_t *tok,
                     const int32_t *ids, size_t n_ids,
                     bool skip_special,
                     char *out, size_t out_cap) {
    if (!tok || !ids) {
        if (out && out_cap > 0u) out[0] = '\0';
        return 0u;
    }
    const uint32_t vocab_size   = tok->vocab_size;
    const uint8_t *blob         = tok->blob;
    const uint32_t *piece_off   = tok->piece_off;
    const uint16_t *piece_len   = tok->piece_len;
    const uint8_t *is_special   = tok->is_special;
    const size_t   max_write    = (out && out_cap > 1u) ? (out_cap - 1u) : 0u;
    size_t total = 0u;

    for (size_t i = 0u; i < n_ids; i++) {
        int32_t id = ids[i];
        if ((uint32_t)id >= vocab_size) continue;
        if (skip_special && is_special[id]) continue;
        size_t l = piece_len[id];
        if (l > 0u && total < max_write) {
            size_t avail = max_write - total;
            size_t copy = (l < avail) ? l : avail;
            memcpy(out + total, blob + piece_off[id], copy);
        }
        total += l;
    }
    if (out && out_cap > 0u) {
        size_t end = (total < out_cap - 1u) ? total : (out_cap - 1u);
        out[end] = '\0';
    }
    return total;
}

/* Single-pass direct encode into growable id_vec (eliminates 2x double-encode!) */
static void id_vec_push_seg_cached(id_vec_t *v, const q4_tokenizer_t *tok,
                                   const char *s, size_t len, bool allow_special,
                                   bpe_pcache_t *pcache) {
    if (!s || len == 0u || v->oom) return;
    tok_sink_t sk = { NULL, 0, 0, v };
    encode_dispatch_sink(tok, (const uint8_t *)s, len, allow_special, pcache, &sk);
}

static void id_vec_push_text(id_vec_t *v, const q4_tokenizer_t *tok,
                             const char *s, size_t len) {
    if (!s || len == 0u || v->oom) return;
    bpe_pcache_slot_t stack_slots[BPE_PCACHE_STACK_N];
    bpe_pcache_t pcache;
    bpe_pcache_init(&pcache, stack_slots, len);
    id_vec_push_seg_cached(v, tok, s, len, false /* anti-injection */, &pcache);
    bpe_pcache_destroy(&pcache);
}

static void id_vec_push_cstr(id_vec_t *v, const q4_tokenizer_t *tok, const char *s) {
    if (s) id_vec_push_text(v, tok, s, strlen(s));
}

static void trim_span(const char *s, const char **out_p, size_t *out_len) {
    if (!s) { *out_p = ""; *out_len = 0; return; }
    size_t n = strlen(s);
    size_t a = 0;
    while (a < n && isspace((unsigned char)s[a])) a++;
    size_t b = n;
    while (b > a && isspace((unsigned char)s[b - 1])) b--;
    *out_p = s + a;
    *out_len = b - a;
}

/*
 * Exact Qwen4 chat template (matching chat_template.jinja):
 *   <|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n
 *   for each msg:
 *     system/developer/user: <|im_start|>{role}\n{content}<|im_end|>\n
 *     assistant:             <|im_start|>assistant\n<think>{reasoning}</think>{content}<|im_end|>\n
 *     tool:                  <|im_start|>tool\n{content}\n<|im_end|>\n
 *   if add_generation_prompt:
 *     <|im_start|>assistant\n<think>  (+ </think> if effort == off)
 */
int32_t q4_tok_apply_chat_template(const q4_tokenizer_t *tok,
                                   const q4_chat_msg_t *msgs, size_t n_msgs,
                                   q4_think_effort_t effort,
                                   bool preserve_thinking,
                                   bool add_generation_prompt,
                                   int32_t **out_ids) {
    if (!tok || !out_ids) return -1;
    *out_ids = NULL;
    id_vec_t v = { NULL, 0, 0, false };

    /* Mandatory Qwen4 header system block */
    char sys_hdr[96];
    snprintf(sys_hdr, sizeof(sys_hdr), "system\nReasoning effort is set to %s.", q4_think_to_str(effort));
    id_vec_push(&v, tok->im_start_id);
    id_vec_push_cstr(&v, tok, sys_hdr);
    id_vec_push(&v, tok->im_end_id);
    id_vec_push_text(&v, tok, "\n", 1);

    ssize_t last_user = -1;
    if (!preserve_thinking) {
        for (size_t i = 0; i < n_msgs; i++) {
            if (msgs[i].role && strcmp(msgs[i].role, "user") == 0) last_user = (ssize_t)i;
        }
    }

    for (size_t i = 0; i < n_msgs; i++) {
        const char *role = msgs[i].role ? msgs[i].role : "user";
        if (strcmp(role, "developer") == 0) role = "system";

        if (strcmp(role, "system") == 0 || strcmp(role, "user") == 0) {
            id_vec_push(&v, tok->im_start_id);
            id_vec_push_cstr(&v, tok, role);
            id_vec_push_text(&v, tok, "\n", 1);
            if (msgs[i].content) id_vec_push_cstr(&v, tok, msgs[i].content);
            id_vec_push(&v, tok->im_end_id);
            id_vec_push_text(&v, tok, "\n", 1);
        } else if (strcmp(role, "assistant") == 0) {
            const char *rp = "", *cp = "";
            size_t rl = 0, cl = 0;
            if (preserve_thinking || (ssize_t)i >= last_user) {
                trim_span(msgs[i].reasoning_content, &rp, &rl);
            }
            trim_span(msgs[i].content, &cp, &cl);
            id_vec_push(&v, tok->im_start_id);
            id_vec_push_cstr(&v, tok, "assistant\n");
            id_vec_push(&v, tok->think_open_id);
            if (rl > 0) id_vec_push_text(&v, tok, rp, rl);
            id_vec_push(&v, tok->think_close_id);
            if (cl > 0) id_vec_push_text(&v, tok, cp, cl);
            id_vec_push(&v, tok->im_end_id);
            id_vec_push_text(&v, tok, "\n", 1);
        } else if (strcmp(role, "tool") == 0) {
            id_vec_push(&v, tok->im_start_id);
            id_vec_push_cstr(&v, tok, "tool\n");
            if (msgs[i].content) id_vec_push_cstr(&v, tok, msgs[i].content);
            id_vec_push_text(&v, tok, "\n", 1);
            id_vec_push(&v, tok->im_end_id);
            id_vec_push_text(&v, tok, "\n", 1);
        }
    }

    if (add_generation_prompt) {
        id_vec_push(&v, tok->im_start_id);
        id_vec_push_cstr(&v, tok, "assistant\n");
        id_vec_push(&v, tok->think_open_id);
        if (effort == Q4_THINK_OFF) {
            id_vec_push(&v, tok->think_close_id);
        }
    }

    if (v.oom) { free(v.data); return -1; }
    *out_ids = v.data;
    return (int32_t)v.len;
}

/* ============================================================================
 * Extended Qwen4 Segment-Based Chat Encoder (v47: Tools + Video + Anti-Injection)
 * Byte-for-byte port of Qwen/Qwen4-35B-A3B encoding_qwen4.py & processing_qwen4.py
 * ============================================================================ */

static void trim_leading_utf8(const char *s, size_t len, const char **out_p, size_t *out_len) {
    size_t a = 0;
    while (a < len) {
        uint32_t cp = 0;
        size_t st = utf8_decode_one((const uint8_t *)(s + a), len - a, &cp);
        if (!uc_is_space(cp)) break;
        a += st;
    }
    *out_p = s + a;
    *out_len = len - a;
}

static void trim_trailing_utf8(const char *s, size_t len, const char **out_p, size_t *out_len) {
    /* Walk forward tracking end of last non-space codepoint (exact UTF-8 safe) */
    size_t pos = 0, last_nonspace_end = 0;
    while (pos < len) {
        uint32_t cp = 0;
        size_t st = utf8_decode_one((const uint8_t *)(s + pos), len - pos, &cp);
        pos += st;
        if (!uc_is_space(cp)) last_nonspace_end = pos;
    }
    *out_p = s;
    *out_len = last_nonspace_end;
}

static void trim_span_utf8(const char *s, const char **out_p, size_t *out_len) {
    if (!s) { *out_p = ""; *out_len = 0; return; }
    const char *p = NULL;
    size_t l = 0;
    trim_leading_utf8(s, strlen(s), &p, &l);
    trim_trailing_utf8(p, l, out_p, out_len);
}

static void id_vec_push_seg(id_vec_t *v, const q4_tokenizer_t *tok,
                            const char *s, size_t len, bool allow_special) {
    if (!s || len == 0u || v->oom) return;
    bpe_pcache_slot_t stack_slots[BPE_PCACHE_STACK_N];
    bpe_pcache_t pcache;
    bpe_pcache_init(&pcache, stack_slots, len);
    id_vec_push_seg_cached(v, tok, s, len, allow_special, &pcache);
    bpe_pcache_destroy(&pcache);
}

static void id_vec_push_repeat(id_vec_t *v, int32_t id, uint32_t count) {
    if (count == 0 || v->oom) return;
    id_vec_reserve(v, (size_t)count);
    if (v->oom) return;
    for (uint32_t i = 0; i < count; i++) v->data[v->len++] = id;
}

void q4_chat_encode_opts_default(q4_chat_encode_opts_t *opts) {
    if (!opts) return;
    memset(opts, 0, sizeof(*opts));
    opts->reasoning_effort      = Q4_THINK_HIGH;
    opts->preserve_thinking     = true;
    opts->add_generation_prompt = true;
    opts->reorder_tool_results  = true;
    opts->tool_choice           = Q4_TOOL_CHOICE_AUTO;
}

int q4_resolve_thinking_controls(bool has_en, bool en,
                                 bool has_ef, q4_think_effort_t ef,
                                 q4_think_effort_t default_ef,
                                 q4_think_effort_t *out_ef) {
    if (!out_ef) return -1;
    if ((int)default_ef < Q4_THINK_OFF || (int)default_ef > Q4_THINK_XHIGH) return -1;
    if (has_ef && ((int)ef < Q4_THINK_OFF || (int)ef > Q4_THINK_XHIGH)) return -1;

    if (!has_en) {
        *out_ef = has_ef ? ef : default_ef;
        return 0;
    }
    if (!en) {
        if (!has_ef || ef == Q4_THINK_OFF) {
            *out_ef = Q4_THINK_OFF;
            return 0;
        }
        return -1; /* Conflict: enable_thinking=false with low/high/xhigh */
    }
    /* has_en && en == true */
    if (!has_ef) {
        *out_ef = (default_ef != Q4_THINK_OFF) ? default_ef : Q4_THINK_HIGH;
        return 0;
    }
    if (ef == Q4_THINK_OFF) {
        return -1; /* Conflict: enable_thinking=true with off */
    }
    *out_ef = ef;
    return 0;
}

/* Stable all-or-nothing tool result reordering (encoding_qwen4.py:485-561) */
int q4_tok_reorder_tool_messages(q4_chat_msg_ex_t *msgs, size_t n_msgs) {
    if (!msgs || n_msgs == 0) return 0;

    const q4_tool_call_msg_t *last_tcs = NULL;
    size_t last_n_tcs = 0;

    size_t i = 0;
    while (i < n_msgs) {
        const char *role = msgs[i].role ? msgs[i].role : "";
        if (strcmp(role, "assistant") == 0) {
            last_tcs = msgs[i].tool_calls;
            last_n_tcs = msgs[i].n_tool_calls;
            i++;
            continue;
        }
        if (strcmp(role, "tool") != 0) {
            /* Non-assistant non-tool turns do NOT clear id_index */
            i++;
            continue;
        }
        size_t s = i;
        while (i < n_msgs && msgs[i].role && strcmp(msgs[i].role, "tool") == 0) i++;
        size_t run_len = i - s;
        if (run_len <= 1 || !last_tcs || last_n_tcs == 0) continue;

        size_t *pos_arr = (size_t *)malloc(run_len * sizeof(size_t));
        if (!pos_arr) return -1;
        bool all_resolved = true;
        for (size_t k = 0; k < run_len; k++) {
            const char *cid = msgs[s + k].tool_call_id;
            size_t found = 0;
            if (cid && cid[0]) {
                for (size_t t = 0; t < last_n_tcs; t++) {
                    if (last_tcs[t].id && strcmp(last_tcs[t].id, cid) == 0) {
                        found = t + 1; /* 1-based; first occurrence wins */
                        break;
                    }
                }
            }
            if (found == 0) { all_resolved = false; break; }
            pos_arr[k] = found;
        }
        if (all_resolved) {
            /* Stable insertion sort by (pos_arr[k], original_offset) */
            for (size_t k = 1; k < run_len; k++) {
                q4_chat_msg_ex_t key_msg = msgs[s + k];
                size_t key_pos = pos_arr[k];
                size_t j = k;
                while (j > 0 && pos_arr[j - 1] > key_pos) {
                    msgs[s + j] = msgs[s + j - 1];
                    pos_arr[j] = pos_arr[j - 1];
                    j--;
                }
                msgs[s + j] = key_msg;
                pos_arr[j] = key_pos;
            }
        }
        free(pos_arr);
    }
    return 0;
}

static bool emit_media_part(id_vec_t *v, const q4_tokenizer_t *tok,
                            const q4_content_part_t *part,
                            const q4_chat_encode_opts_t *opts) {
    if (part->kind == Q4_PART_IMAGE) {
        if (tok->vision_start_id < 0 || tok->vision_end_id < 0 || tok->image_pad_id < 0)
            return false;
        id_vec_push(v, tok->vision_start_id);
        uint32_t m = 1u;
        if (opts && opts->images) {
            if (part->media_idx >= opts->n_images) return false;
            m = opts->images[part->media_idx].frame_seqlen;
            if (m == 0u) m = 1u;
        }
        id_vec_push_repeat(v, tok->image_pad_id, m);
        id_vec_push(v, tok->vision_end_id);
        return !v->oom;
    }
    if (part->kind == Q4_PART_VIDEO) {
        if (tok->vision_start_id < 0 || tok->vision_end_id < 0 || tok->video_pad_id < 0)
            return false;
        /* Outer <|vision_start|> preserved per processing_qwen4.py:12-45, 591-617 */
        id_vec_push(v, tok->vision_start_id);
        if (opts && opts->videos) {
            if (part->media_idx >= opts->n_videos) return false;
            const q4_vis_expand_desc_t *vd = &opts->videos[part->media_idx];
            uint32_t nt = vd->grid_t ? vd->grid_t : 1u;
            uint32_t fsl = vd->frame_seqlen ? vd->frame_seqlen : 1u;
            for (uint32_t f = 0; f < nt; f++) {
                double ts = vd->timestamps ? vd->timestamps[f] : (double)f;
                char tbuf[64];
                int tn = snprintf(tbuf, sizeof(tbuf), "<%.1f seconds>", ts);
                if (tn > 0) id_vec_push_seg(v, tok, tbuf, (size_t)tn, true);
                id_vec_push(v, tok->vision_start_id);
                id_vec_push_repeat(v, tok->video_pad_id, fsl);
                id_vec_push(v, tok->vision_end_id);
            }
        } else {
            id_vec_push(v, tok->video_pad_id);
        }
        id_vec_push(v, tok->vision_end_id);
        return !v->oom;
    }
    return false;
}

static bool emit_msg_content_parts(id_vec_t *v, const q4_tokenizer_t *tok,
                                   const q4_chat_msg_ex_t *m,
                                   const q4_chat_encode_opts_t *opts,
                                   bool trim_outer_text) {
    if (m->n_parts == 0 || !m->parts) {
        if (!m->content || !m->content[0]) return true;
        if (trim_outer_text) {
            const char *p = NULL;
            size_t l = 0;
            trim_span_utf8(m->content, &p, &l);
            if (l > 0) id_vec_push_seg(v, tok, p, l, false);
        } else {
            id_vec_push_seg(v, tok, m->content, strlen(m->content), false);
        }
        return !v->oom;
    }

    /* When trimming outer whitespace on assistant parts (encoding_qwen4.py:410-431),
     * precompute per-part text slices so leading/trailing trim stops at any non-text part. */
    const char **ptrs = (const char **)calloc(m->n_parts, sizeof(const char *));
    size_t *lens = (size_t *)calloc(m->n_parts, sizeof(size_t));
    if (!ptrs || !lens) { free(ptrs); free(lens); return false; }

    for (size_t k = 0; k < m->n_parts; k++) {
        if (m->parts[k].kind == Q4_PART_TEXT && m->parts[k].text) {
            ptrs[k] = m->parts[k].text;
            lens[k] = strlen(m->parts[k].text);
        }
    }
    if (trim_outer_text) {
        for (size_t k = 0; k < m->n_parts; k++) {
            if (m->parts[k].kind != Q4_PART_TEXT) break;
            if (lens[k] == 0) continue;
            trim_leading_utf8(ptrs[k], lens[k], &ptrs[k], &lens[k]);
            if (lens[k] > 0) break;
        }
        for (size_t k = m->n_parts; k > 0; k--) {
            size_t idx = k - 1;
            if (m->parts[idx].kind != Q4_PART_TEXT) break;
            if (lens[idx] == 0) continue;
            trim_trailing_utf8(ptrs[idx], lens[idx], &ptrs[idx], &lens[idx]);
            if (lens[idx] > 0) break;
        }
    }

    bool ok = true;
    for (size_t k = 0; k < m->n_parts; k++) {
        if (m->parts[k].kind == Q4_PART_TEXT) {
            if (lens[k] > 0) id_vec_push_seg(v, tok, ptrs[k], lens[k], false);
        } else {
            if (!emit_media_part(v, tok, &m->parts[k], opts)) { ok = false; break; }
        }
        if (v->oom) { ok = false; break; }
    }
    free(ptrs);
    free(lens);
    return ok && !v->oom;
}

int32_t q4_tok_encode_chat_ex(const q4_tokenizer_t *tok,
                              const q4_chat_msg_ex_t *msgs, size_t n_msgs,
                              const q4_chat_encode_opts_t *opts,
                              int32_t **out_ids) {
    if (!tok || !out_ids) return -1;
    *out_ids = NULL;

    q4_chat_encode_opts_t def_opts;
    if (!opts) {
        q4_chat_encode_opts_default(&def_opts);
        opts = &def_opts;
    }

    /* Step 1: Exact THINKING_MAPPING resolution */
    q4_think_effort_t eff = Q4_THINK_HIGH;
    if (q4_resolve_thinking_controls(opts->has_enable_thinking, opts->enable_thinking,
                                     opts->has_reasoning_effort, opts->reasoning_effort,
                                     opts->reasoning_effort, &eff) != 0) {
        return -1;
    }

    /* Validate forced tool choice if specified */
    if (opts->tool_choice == Q4_TOOL_CHOICE_FUNCTION) {
        if (!opts->forced_tool_name || !opts->forced_tool_name[0] || opts->n_tools == 0) {
            return -1;
        }
    }

    /* Step 2: Shallow copy + role normalization ("developer" -> "system", reject invalid) */
    q4_chat_msg_ex_t *work = NULL;
    if (n_msgs > 0) {
        if (!msgs) return -1;
        work = (q4_chat_msg_ex_t *)malloc(n_msgs * sizeof(q4_chat_msg_ex_t));
        if (!work) return -1;
        memcpy(work, msgs, n_msgs * sizeof(q4_chat_msg_ex_t));
        for (size_t i = 0; i < n_msgs; i++) {
            if (!work[i].role) { free(work); return -1; }
            if (strcmp(work[i].role, "developer") == 0) {
                work[i].role = "system";
            } else if (strcmp(work[i].role, "system") != 0 &&
                       strcmp(work[i].role, "user") != 0 &&
                       strcmp(work[i].role, "assistant") != 0 &&
                       strcmp(work[i].role, "tool") != 0) {
                free(work);
                return -1;
            }
        }
        /* preserve_thinking == false: strip reasoning_content strictly for i < last_user */
        if (!opts->preserve_thinking) {
            ssize_t last_user = -1;
            for (size_t i = 0; i < n_msgs; i++) {
                if (strcmp(work[i].role, "user") == 0) last_user = (ssize_t)i;
            }
            for (size_t i = 0; i < n_msgs; i++) {
                if ((ssize_t)i < last_user && strcmp(work[i].role, "assistant") == 0) {
                    work[i].reasoning_content = NULL;
                }
            }
        }
        /* Step 3: Stable all-or-nothing tool result reordering */
        if (opts->reorder_tool_results) {
            if (q4_tok_reorder_tool_messages(work, n_msgs) != 0) {
                free(work);
                return -1;
            }
        }
    }

    id_vec_t v = { NULL, 0, 0, false };

    /* Step 4: Leading effort system turn (index 0) + optional # Tools block */
    id_vec_push(&v, tok->im_start_id);
    id_vec_push_seg(&v, tok, "system\n", 7, false);
    {
        char eff_line[64];
        int en = snprintf(eff_line, sizeof(eff_line),
                          "Reasoning effort is set to %s.", q4_think_to_str(eff));
        if (en > 0) id_vec_push_seg(&v, tok, eff_line, (size_t)en, false);
    }

    bool include_tools = (opts->n_tools > 0 && opts->tools != NULL &&
                          opts->tool_choice != Q4_TOOL_CHOICE_NONE);
    if (include_tools) {
        static const char kToolsProse1[] =
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n";
        static const char kToolsProse2[] =
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n";
        static const char kToolsExampleBody[] =
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n";

        id_vec_push_seg(&v, tok, "\n\n", 2, true);
        id_vec_push_seg(&v, tok, kToolsProse1, sizeof(kToolsProse1) - 1, true);
        for (size_t t = 0; t < opts->n_tools; t++) {
            const char *raw = opts->tools[t].raw_schema_json;
            if (!raw || !raw[0]) { free(work); free(v.data); return -1; }
            char *norm = q4_tool_normalize_schema_json(raw, strlen(raw), NULL);
            if (!norm) { free(work); free(v.data); return -1; }
            id_vec_push_seg(&v, tok, norm, strlen(norm), false /* anti-injection! */);
            free(norm);
            id_vec_push_seg(&v, tok, "\n", 1, true);
            if (v.oom) { free(work); free(v.data); return -1; }
        }
        id_vec_push_seg(&v, tok, kToolsProse2, sizeof(kToolsProse2) - 1, true);
        if (tok->tool_open_id < 0 || tok->tool_close_id < 0) {
            free(work); free(v.data); return -1;
        }
        id_vec_push(&v, tok->tool_open_id);
        id_vec_push_seg(&v, tok, "\n", 1, false);
        id_vec_push_seg(&v, tok, kToolsExampleBody, sizeof(kToolsExampleBody) - 1, false);
        id_vec_push(&v, tok->tool_close_id);
    }
    id_vec_push(&v, tok->im_end_id);
    id_vec_push_seg(&v, tok, "\n", 1, false);

    /* Step 5: Per-role rendering with independent segment tokenization */
    for (size_t i = 0; i < n_msgs; i++) {
        const q4_chat_msg_ex_t *m = &work[i];
        if (strcmp(m->role, "system") == 0 || strcmp(m->role, "user") == 0) {
            id_vec_push(&v, tok->im_start_id);
            char hdr[16];
            int hn = snprintf(hdr, sizeof(hdr), "%s\n", m->role);
            id_vec_push_seg(&v, tok, hdr, (size_t)hn, false);
            if (!emit_msg_content_parts(&v, tok, m, opts, false)) {
                free(work); free(v.data); return -1;
            }
            id_vec_push(&v, tok->im_end_id);
            id_vec_push_seg(&v, tok, "\n", 1, false);
        } else if (strcmp(m->role, "tool") == 0) {
            /* Qwen4 exact tool turn: NO <tool_response>; mandatory \n before <|im_end|>\n */
            id_vec_push(&v, tok->im_start_id);
            id_vec_push_seg(&v, tok, "tool\n", 5, false);
            if (!emit_msg_content_parts(&v, tok, m, opts, false)) {
                free(work); free(v.data); return -1;
            }
            /* Separate segment for \n<|im_end|>\n -> zero cross-segment \n\n BPE merge (GT-1D)! */
            id_vec_push_seg(&v, tok, "\n", 1, false);
            id_vec_push(&v, tok->im_end_id);
            id_vec_push_seg(&v, tok, "\n", 1, false);
        } else if (strcmp(m->role, "assistant") == 0) {
            const char *rp = "";
            size_t rl = 0;
            if (m->reasoning_content) trim_span_utf8(m->reasoning_content, &rp, &rl);

            id_vec_push(&v, tok->im_start_id);
            id_vec_push_seg(&v, tok, "assistant\n", 10, false);
            id_vec_push(&v, tok->think_open_id);
            if (rl > 0) id_vec_push_seg(&v, tok, rp, rl, false);
            id_vec_push(&v, tok->think_close_id);

            if (!emit_msg_content_parts(&v, tok, m, opts, true)) {
                free(work); free(v.data); return -1;
            }

            if (m->n_tool_calls > 0 && m->tool_calls) {
                if (tok->tool_open_id < 0 || tok->tool_close_id < 0) {
                    free(work); free(v.data); return -1;
                }
                for (size_t t = 0; t < m->n_tool_calls; t++) {
                    size_t body_len = 0;
                    char *xml_body = q4_tool_format_call_xml_body(
                        m->tool_calls[t].name, m->tool_calls[t].arguments_json, &body_len);
                    if (!xml_body) { free(work); free(v.data); return -1; }
                    id_vec_push(&v, tok->tool_open_id);
                    id_vec_push_seg(&v, tok, "\n", 1, false);
                    /* Single contiguous allow_special=false segment for <function=...>...</function>\n */
                    id_vec_push_seg(&v, tok, xml_body, body_len, false);
                    free(xml_body);
                    id_vec_push(&v, tok->tool_close_id);
                }
            }
            id_vec_push(&v, tok->im_end_id);
            id_vec_push_seg(&v, tok, "\n", 1, false);
        }
        if (v.oom) { free(work); free(v.data); return -1; }
    }

    /* Generation prompt */
    if (opts->add_generation_prompt) {
        id_vec_push(&v, tok->im_start_id);
        id_vec_push_seg(&v, tok, "assistant\n", 10, false);
        id_vec_push(&v, tok->think_open_id);
        if (eff == Q4_THINK_OFF) {
            id_vec_push(&v, tok->think_close_id);
            if (include_tools && opts->tool_choice == Q4_TOOL_CHOICE_FUNCTION &&
                opts->forced_tool_name && opts->forced_tool_name[0] && tok->tool_open_id >= 0) {
                id_vec_push(&v, tok->tool_open_id);
                id_vec_push_seg(&v, tok, "\n", 1, false);
                size_t fn_len = strlen(opts->forced_tool_name);
                char *pref = (char *)malloc(fn_len + 16);
                if (!pref) { free(work); free(v.data); return -1; }
                int pn = snprintf(pref, fn_len + 16, "<function=%s>\n", opts->forced_tool_name);
                id_vec_push_seg(&v, tok, pref, (size_t)pn, false);
                free(pref);
            } else if (include_tools && opts->tool_choice == Q4_TOOL_CHOICE_REQUIRED &&
                       tok->tool_open_id >= 0) {
                id_vec_push(&v, tok->tool_open_id);
                id_vec_push_seg(&v, tok, "\n", 1, false);
            }
        }
    }

    free(work);
    if (v.oom) { free(v.data); return -1; }
    *out_ids = v.data;
    return (int32_t)v.len;
}

/* ---- Stateful UTF-8 streaming decoder (zero broken glyphs over SSE) ---- */
void q4_utf8_stream_init(q4_utf8_stream_t *st) {
    if (!st) return;
    st->len = 0;
}

static size_t utf8_expected_len(uint8_t b0) {
    if (b0 < 0x80) return 1;
    if (b0 >= 0xC2 && b0 <= 0xDF) return 2;
    if (b0 >= 0xE0 && b0 <= 0xEF) return 3;
    if (b0 >= 0xF0 && b0 <= 0xF4) return 4;
    return 0; /* invalid leading byte */
}

static bool utf8_valid_seq(const uint8_t *b, size_t n) {
    if (n == 1) return b[0] < 0x80;
    if (n == 2) return (b[0] >= 0xC2 && b[0] <= 0xDF) && ((b[1] & 0xC0) == 0x80);
    if (n == 3) {
        if ((b[1] & 0xC0) != 0x80 || (b[2] & 0xC0) != 0x80) return false;
        if (b[0] == 0xE0 && b[1] < 0xA0) return false; /* overlong */
        if (b[0] == 0xED && b[1] >= 0xA0) return false; /* surrogate */
        return (b[0] >= 0xE0 && b[0] <= 0xEF);
    }
    if (n == 4) {
        if ((b[1] & 0xC0) != 0x80 || (b[2] & 0xC0) != 0x80 || (b[3] & 0xC0) != 0x80) return false;
        if (b[0] == 0xF0 && b[1] < 0x90) return false; /* overlong */
        if (b[0] == 0xF4 && b[1] >= 0x90) return false; /* > U+10FFFF */
        return (b[0] >= 0xF0 && b[0] <= 0xF4);
    }
    return false;
}

static void emit_bytes(char *out, size_t out_cap, size_t *pos, const uint8_t *src, size_t n) {
    if (!out || out_cap == 0) { *pos += n; return; }
    size_t avail = (*pos < out_cap - 1) ? (out_cap - 1 - *pos) : 0;
    size_t cp = (n < avail) ? n : avail;
    if (cp > 0) memcpy(out + *pos, src, cp);
    *pos += cp;
}

static inline bool utf8_valid_3(uint8_t b0, uint8_t b1, uint8_t b2) {
    if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
    if (b0 == 0xE0u && b1 < 0xA0u) return false; /* overlong */
    if (b0 == 0xEDu && b1 >= 0xA0u) return false; /* surrogate */
    return true;
}

static inline bool utf8_valid_4(uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {
    if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
    if (b0 == 0xF0u && b1 < 0x90u) return false; /* overlong */
    if (b0 == 0xF4u && b1 >= 0x90u) return false; /* > U+10FFFF */
    return true;
}

size_t q4_utf8_stream_push(q4_utf8_stream_t *st,
                           const uint8_t *in, size_t in_len,
                           char *out, size_t out_cap) {
    static const uint8_t kRepl[3] = { 0xEF, 0xBF, 0xBD }; /* U+FFFD */
    if (!st || (in_len > 0u && !in)) {
        if (out && out_cap > 0u) out[0] = '\0';
        return 0u;
    }
    const size_t max_out = (out && out_cap > 0u) ? (out_cap - 1u) : 0u;
    size_t out_pos = 0u;
    size_t i = 0u;

    /* Ultra-fast whole-piece path for typical single-token decode (st->len == 0, in_len <= 16):
     * avoids inner loop dispatch when entire token piece is valid ASCII or 2-byte UTF-8 (Arabic). */
    if (st->len == 0u && in_len > 0u && in_len <= 16u) {
        bool all_ascii = true;
        for (size_t k = 0u; k < in_len; k++) {
            if (in[k] >= 0x80u) { all_ascii = false; break; }
        }
        if (all_ascii) {
            if (!out || out_cap == 0u) return in_len;
            size_t cp = (in_len < max_out) ? in_len : max_out;
            if (cp > 0u) memcpy(out, in, cp);
            out[cp] = '\0';
            return cp;
        }
    }

    while (i < in_len) {
        if (st->len == 0u) {
            uint8_t b = in[i];
            /* Fast path 1: contiguous ASCII run (ARMv8.0 NEON 16B / SWAR 8B -> single bulk memcpy) */
            if (b < 0x80u) {
                size_t run_start = i;
                i++;
#if Q4_TOK_HAVE_NEON
                while (i + 16u <= in_len) {
                    if (vmaxvq_u8(vld1q_u8(in + i)) >= 0x80u) break;
                    i += 16u;
                }
#endif
                while (i + 8u <= in_len) {
                    uint64_t w = 0ULL;
                    memcpy(&w, in + i, sizeof(w));
                    if ((w & 0x8080808080808080ULL) != 0ULL) break;
                    i += 8u;
                }
                while (i < in_len && in[i] < 0x80u) i++;
                emit_bytes(out, out_cap, &out_pos, in + run_start, i - run_start);
                continue;
            }
            /* Fast path 2: complete in-buffer 2-byte UTF-8 (all Arabic 0xD8..0xDB, Latin-Ext, etc.) */
            if (b >= 0xC2u && b <= 0xDFu) {
                if (i + 2u <= in_len && (in[i + 1u] & 0xC0u) == 0x80u) {
                    size_t run_start = i;
                    i += 2u;
                    while (i + 2u <= in_len &&
                           in[i] >= 0xC2u && in[i] <= 0xDFu &&
                           (in[i + 1u] & 0xC0u) == 0x80u) {
                        i += 2u;
                    }
                    emit_bytes(out, out_cap, &out_pos, in + run_start, i - run_start);
                    continue;
                }
                st->buf[st->len++] = b;
                i++;
                continue;
            }
            /* Fast path 3: complete in-buffer 3-byte UTF-8 (CJK, Arabic Pres Forms, ZWNJ/Bidi) */
            if (b >= 0xE0u && b <= 0xEFu) {
                if (i + 3u <= in_len && utf8_valid_3(b, in[i + 1u], in[i + 2u])) {
                    emit_bytes(out, out_cap, &out_pos, in + i, 3u);
                    i += 3u;
                    continue;
                }
                st->buf[st->len++] = b;
                i++;
                continue;
            }
            /* Fast path 4: complete in-buffer 4-byte UTF-8 (Emoji / supplementary planes) */
            if (b >= 0xF0u && b <= 0xF4u) {
                if (i + 4u <= in_len && utf8_valid_4(b, in[i + 1u], in[i + 2u], in[i + 3u])) {
                    emit_bytes(out, out_cap, &out_pos, in + i, 4u);
                    i += 4u;
                    continue;
                }
                st->buf[st->len++] = b;
                i++;
                continue;
            }
            /* Invalid leading byte -> U+FFFD */
            emit_bytes(out, out_cap, &out_pos, kRepl, 3u);
            i++;
        } else {
            uint8_t b = in[i];
            size_t exp = utf8_expected_len(st->buf[0]);
            if ((b & 0xC0u) != 0x80u) {
                /* Interrupted incomplete sequence -> emit U+FFFD and reprocess b */
                emit_bytes(out, out_cap, &out_pos, kRepl, 3u);
                st->len = 0u;
                continue;
            }
            st->buf[st->len++] = b;
            i++;
            if (st->len == exp) {
                if (utf8_valid_seq(st->buf, exp)) {
                    emit_bytes(out, out_cap, &out_pos, st->buf, exp);
                } else {
                    emit_bytes(out, out_cap, &out_pos, kRepl, 3u);
                }
                st->len = 0u;
            }
        }
    }
    if (out && out_cap > 0u) out[out_pos < out_cap ? out_pos : out_cap - 1u] = '\0';
    return out_pos;
}

size_t q4_utf8_stream_flush(q4_utf8_stream_t *st, char *out, size_t out_cap) {
    static const uint8_t kRepl[3] = { 0xEF, 0xBF, 0xBD };
    size_t out_pos = 0;
    if (st && st->len > 0) {
        emit_bytes(out, out_cap, &out_pos, kRepl, 3);
        st->len = 0;
    }
    if (out && out_cap > 0) out[out_pos < out_cap ? out_pos : out_cap - 1] = '\0';
    return out_pos;
}

/* ---- Stateful <think> / </think> streaming splitter (v47: tool tags + sglang#57593 + vllm#58147) ---- */
void q4_think_stream_init(q4_think_stream_t *st,
                          const q4_tokenizer_t *tok,
                          q4_think_effort_t effort) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->in_think        = (effort != Q4_THINK_OFF);
    st->seen_close      = (effort == Q4_THINK_OFF);
    st->tok_think_open  = tok ? tok->think_open_id  : Q4_TOK_THINK_OPEN;
    st->tok_think_close = tok ? tok->think_close_id : Q4_TOK_THINK_CLOSE;
    st->tok_tool_open   = tok ? tok->tool_open_id   : (int32_t)Q4_TOK_TOOL_CALL_START;
    st->tok_tool_close  = tok ? tok->tool_close_id  : (int32_t)Q4_TOK_TOOL_CALL_END;
    st->tok_seen                 = 0u;
    st->emit_tool_tags           = true;
    st->auto_close_think_on_tool = false;
    q4_utf8_stream_init(&st->utf8_think);
    q4_utf8_stream_init(&st->utf8_content);
}

void q4_think_stream_set_auto_close_on_tool(q4_think_stream_t *st, bool enable) {
    if (!st) return;
    st->auto_close_think_on_tool = enable;
}

int q4_think_stream_push(q4_think_stream_t *st,
                         const q4_tokenizer_t *tok,
                         int32_t token_id,
                         char *out, size_t out_cap,
                         size_t *out_len) {
    if (out_len) *out_len = 0;
    if (out && out_cap > 0) out[0] = '\0';
    if (!st || !tok) return 0;

    uint32_t idx = st->tok_seen++;

    /* sglang#57593: only honor <think> control token at stream position 0 before </think> */
    if (st->tok_think_open >= 0 && token_id == st->tok_think_open) {
        if (idx == 0u && !st->seen_close) {
            st->in_think = true;
            return 0;
        }
        /* Stray mid-stream control token: drop without re-entering reasoning */
        return 0;
    }
    if (st->tok_think_close >= 0 && token_id == st->tok_think_close) {
        if (st->in_think) {
            size_t fl = q4_utf8_stream_flush(&st->utf8_think, out, out_cap);
            st->in_think = false;
            st->seen_close = true;
            if (fl > 0) {
                if (out_len) *out_len = fl;
                return 1;
            }
            return 0;
        }
        st->seen_close = true;
        return 0;
    }
    if (q4_tok_is_stop(tok, token_id)) return 0;

    if (token_id < 0 || (uint32_t)token_id >= tok->vocab_size) return 0;

    /* BUG-5 (QwenLM/Qwen4#26 Shape T): When opt-in auto_close_think_on_tool is enabled,
     * a real special control token 248058 (<tool_call>) inside <think> cleanly closes <think>
     * and dispatches <tool_call> as content (kind=2) so <function=...> never leaks into
     * reasoning_content. Quoted prose "<tool_call>" uses regular BPE tokens, never 248058.
     * Default auto_close_think_on_tool=false preserves strict vllm#58147 drop semantics. */
    if (st->in_think && st->auto_close_think_on_tool && st->emit_tool_tags &&
        st->tok_tool_open >= 0 && token_id == st->tok_tool_open) {
        st->utf8_think.len = 0u;
        st->in_think = false;
        st->seen_close = true;
    }

    /* Preserve Q4_TOK_TOOL_CALL_START (248058) and Q4_TOK_TOOL_CALL_END (248059)
     * strictly OUTSIDE <think>; drop inside <think> to defeat vllm#58147! */
    if (!st->in_think && st->emit_tool_tags &&
        ((st->tok_tool_open >= 0 && token_id == st->tok_tool_open) ||
         (st->tok_tool_close >= 0 && token_id == st->tok_tool_close))) {
        size_t pos = 0;
        if (st->utf8_content.len > 0) {
            pos = q4_utf8_stream_flush(&st->utf8_content, out, out_cap);
        }
        const char *tag = (token_id == st->tok_tool_open) ? "<tool_call>" : "</tool_call>";
        size_t tlen = strlen(tag);
        if (out && out_cap > 0) {
            size_t avail = (pos < out_cap - 1) ? (out_cap - 1 - pos) : 0;
            size_t cp = (tlen < avail) ? tlen : avail;
            if (cp > 0) memcpy(out + pos, tag, cp);
            out[pos + cp] = '\0';
            pos += cp;
        } else {
            pos += tlen;
        }
        if (out_len) *out_len = pos;
        return (pos > 0) ? 2 : 0;
    }

    if (tok->is_special[token_id]) return 0;

    const uint8_t *p = tok->blob + tok->piece_off[token_id];
    size_t l = tok->piece_len[token_id];
    if (l == 0) return 0;

    q4_utf8_stream_t *u = st->in_think ? &st->utf8_think : &st->utf8_content;
    size_t n = q4_utf8_stream_push(u, p, l, out, out_cap);
    if (out_len) *out_len = n;
    return (n > 0) ? (st->in_think ? 1 : 2) : 0;
}

void q4_think_stream_flush(q4_think_stream_t *st,
                           char *out_reason, size_t cap_reason, size_t *len_reason,
                           char *out_content, size_t cap_content, size_t *len_content) {
    size_t lr = st ? q4_utf8_stream_flush(&st->utf8_think, out_reason, cap_reason) : 0;
    size_t lc = st ? q4_utf8_stream_flush(&st->utf8_content, out_content, cap_content) : 0;
    if (len_reason) *len_reason = lr;
    if (len_content) *len_content = lc;
}
