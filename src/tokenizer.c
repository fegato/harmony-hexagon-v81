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
    if (sp_count > 0) {
        tok->specials = (special_entry_t *)malloc(sp_count * sizeof(special_entry_t));
        if (!tok->specials) return -1;
        uint32_t k = 0;
        for (uint32_t i = 0; i < tok->vocab_size; i++) {
            if (tok->is_special[i] && tok->piece_len[i] > 0) {
                tok->specials[k].id = (int32_t)i;
                tok->specials[k].off = tok->piece_off[i];
                tok->specials[k].len = tok->piece_len[i];
                k++;
            }
        }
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
    for (uint32_t i = 0; i < tok->num_special; i++) {
        if (tok->specials[i].len == l &&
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
static size_t qwen4_next_piece(const uint8_t *s, size_t len) {
    if (len == 0) return 0;

    /* Alt 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (s[0] == '\'' && len >= 2) {
        int c1 = tolower((unsigned char)s[1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if (len >= 3) {
            int c2 = tolower((unsigned char)s[2]);
            if ((c1 == 'r' && c2 == 'e') ||
                (c1 == 'v' && c2 == 'e') ||
                (c1 == 'l' && c2 == 'l')) return 3;
        }
    }

    uint32_t cp0 = 0;
    size_t st0 = utf8_decode_one(s, len, &cp0);

    /* Alt 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
    if (uc_is_letter(cp0) || uc_is_mark(cp0)) {
        size_t p = st0;
        while (p < len) {
            uint32_t cp = 0;
            size_t st = utf8_decode_one(s + p, len - p, &cp);
            if (!uc_is_letter(cp) && !uc_is_mark(cp)) break;
            p += st;
        }
        return p;
    }
    if (cp0 != '\r' && cp0 != '\n' && !uc_is_number(cp0) && st0 < len) {
        uint32_t cp1 = 0;
        size_t st1 = utf8_decode_one(s + st0, len - st0, &cp1);
        if (uc_is_letter(cp1) || uc_is_mark(cp1)) {
            size_t p = st0 + st1;
            while (p < len) {
                uint32_t cp = 0;
                size_t st = utf8_decode_one(s + p, len - p, &cp);
                if (!uc_is_letter(cp) && !uc_is_mark(cp)) break;
                p += st;
            }
            return p;
        }
    }

    /* Alt 3: \p{N} (single digit) */
    if (uc_is_number(cp0)) return st0;

    /* Alt 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* */
    {
        size_t p = (s[0] == ' ') ? 1 : 0;
        if (p < len) {
            uint32_t cp = 0;
            size_t st = utf8_decode_one(s + p, len - p, &cp);
            if (!uc_is_space(cp) && !uc_is_letter(cp) && !uc_is_mark(cp) && !uc_is_number(cp)) {
                p += st;
                while (p < len) {
                    st = utf8_decode_one(s + p, len - p, &cp);
                    if (uc_is_space(cp) || uc_is_letter(cp) || uc_is_mark(cp) || uc_is_number(cp)) break;
                    p += st;
                }
                while (p < len && (s[p] == '\r' || s[p] == '\n')) p++;
                return p;
            }
        }
    }

    /* Alt 5, 6, 7: whitespace runs */
    if (uc_is_space(cp0)) {
        size_t p = st0;
        size_t last_nl_end = (cp0 == '\r' || cp0 == '\n') ? st0 : 0;
        while (p < len) {
            uint32_t cp = 0;
            size_t st = utf8_decode_one(s + p, len - p, &cp);
            if (!uc_is_space(cp)) break;
            p += st;
            if (cp == '\r' || cp == '\n') last_nl_end = p;
        }
        /* Alt 5: \s*[\r\n]+ (greedy up to last CR/LF in contiguous whitespace) */
        if (last_nl_end > 0) return last_nl_end;
        /* Alt 6: \s+(?!\S) -> if followed by non-space, leave the final whitespace char! */
        if (p < len) {
            /* Step back 1 UTF-8 codepoint */
            size_t prev = 0, cur = 0;
            while (cur < p) {
                uint32_t cp = 0;
                prev = cur;
                cur += utf8_decode_one(s + cur, p - cur, &cp);
            }
            if (prev > 0) return prev;
        }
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

static void bpe_heap_push(bpe_edge_t **h, size_t *n, size_t *cap, bpe_edge_t e) {
    if (*n >= *cap) {
        size_t nc = (*cap) ? (*cap * 2) : 64;
        bpe_edge_t *nh = (bpe_edge_t *)realloc(*h, nc * sizeof(bpe_edge_t));
        if (!nh) return;
        *h = nh; *cap = nc;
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

static int32_t encode_piece(const q4_tokenizer_t *tok,
                            const uint8_t *p, size_t len,
                            int32_t *out, int32_t cap, int32_t count) {
    if (len == 0) return count;
    /* Fast path: exact whole-piece hit in vocab table */
    int32_t direct = vtab_find(tok, p, len);
    if (direct >= 0 && !tok->is_special[direct]) {
        if (out && count < cap) out[count] = direct;
        return count + 1;
    }

    if (tok->num_merges == 0 || len == 1) {
        for (size_t i = 0; i < len; i++) {
            int32_t bid = tok->byte_tok[p[i]];
            if (bid < 0) bid = 0;
            if (out && count < cap) out[count] = bid;
            count++;
        }
        return count;
    }

    bpe_node_t stack_nodes[128];
    bpe_node_t *nodes = (len <= 128) ? stack_nodes : (bpe_node_t *)malloc(len * sizeof(bpe_node_t));
    if (!nodes) {
        /* Never silently drop user text on OOM: fall back to raw byte emission */
        for (size_t i = 0; i < len; i++) {
            int32_t bid = tok->byte_tok[p[i]];
            if (bid < 0) bid = 0;
            if (out && count < cap) out[count] = bid;
            count++;
        }
        return count;
    }

    for (size_t i = 0; i < len; i++) {
        int32_t bid = tok->byte_tok[p[i]];
        nodes[i].tok   = (bid >= 0) ? bid : 0;
        nodes[i].prev  = (i > 0) ? (int32_t)(i - 1) : -1;
        nodes[i].next  = (i + 1 < len) ? (int32_t)(i + 1) : -1;
        nodes[i].gen   = 0;
        nodes[i].alive = true;
    }

    bpe_edge_t *heap = NULL;
    size_t hlen = 0, hcap = 0;
    for (size_t i = 0; i + 1 < len; i++) {
        uint32_t rank = 0; int32_t mid = -1;
        if (mtab_find(tok, nodes[i].tok, nodes[i + 1].tok, &rank, &mid)) {
            bpe_edge_t e = { rank, (int32_t)i, mid, 0, 0 };
            bpe_heap_push(&heap, &hlen, &hcap, e);
        }
    }

    while (hlen > 0) {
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
            uint32_t rank = 0; int32_t mid = -1;
            if (mtab_find(tok, nodes[lp].tok, nodes[l].tok, &rank, &mid)) {
                bpe_edge_t ne = { rank, lp, mid, nodes[lp].gen, nodes[l].gen };
                bpe_heap_push(&heap, &hlen, &hcap, ne);
            }
        }
        if (rn >= 0) {
            uint32_t rank = 0; int32_t mid = -1;
            if (mtab_find(tok, nodes[l].tok, nodes[rn].tok, &rank, &mid)) {
                bpe_edge_t ne = { rank, l, mid, nodes[l].gen, nodes[rn].gen };
                bpe_heap_push(&heap, &hlen, &hcap, ne);
            }
        }
    }

    for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
        if (nodes[cur].alive) {
            if (out && count < cap) out[count] = nodes[cur].tok;
            count++;
        }
    }

    free(heap);
    if (nodes != stack_nodes) free(nodes);
    return count;
}

static int32_t encode_span_plain(const q4_tokenizer_t *tok,
                                 const uint8_t *s, size_t len,
                                 int32_t *out, int32_t cap, int32_t count) {
    size_t pos = 0;
    while (pos < len) {
        size_t step = qwen4_next_piece(s + pos, len - pos);
        if (step == 0) step = 1;
        count = encode_piece(tok, s + pos, step, out, cap, count);
        pos += step;
    }
    return count;
}

int32_t q4_tok_encode(const q4_tokenizer_t *tok,
                      const char *text, size_t text_len,
                      bool allow_special,
                      int32_t *out_ids, int32_t out_cap) {
    if (!tok || (!text && text_len > 0)) return 0;
    const uint8_t *s = (const uint8_t *)text;
    int32_t count = 0;

    if (!allow_special || tok->num_special == 0) {
        return encode_span_plain(tok, s, text_len, out_ids, out_cap, 0);
    }

    size_t span_start = 0;
    size_t pos = 0;
    while (pos < text_len) {
        int32_t matched_id = -1;
        size_t matched_len = 0;
        uint8_t c0 = s[pos];
        if (c0 == '<') { /* All Qwen4 special tokens begin with '<', fallback loop checks any */
            for (uint32_t i = 0; i < tok->num_special; i++) {
                size_t sl = tok->specials[i].len;
                if (sl <= text_len - pos &&
                    memcmp(s + pos, tok->blob + tok->specials[i].off, sl) == 0) {
                    matched_id = tok->specials[i].id;
                    matched_len = sl;
                    break;
                }
            }
        } else {
            for (uint32_t i = 0; i < tok->num_special; i++) {
                const uint8_t *sp = tok->blob + tok->specials[i].off;
                if (sp[0] == c0) {
                    size_t sl = tok->specials[i].len;
                    if (sl <= text_len - pos && memcmp(s + pos, sp, sl) == 0) {
                        matched_id = tok->specials[i].id;
                        matched_len = sl;
                        break;
                    }
                }
            }
        }
        if (matched_id >= 0) {
            if (pos > span_start) {
                count = encode_span_plain(tok, s + span_start, pos - span_start, out_ids, out_cap, count);
            }
            if (out_ids && count < out_cap) out_ids[count] = matched_id;
            count++;
            pos += matched_len;
            span_start = pos;
        } else {
            pos++;
        }
    }
    if (text_len > span_start) {
        count = encode_span_plain(tok, s + span_start, text_len - span_start, out_ids, out_cap, count);
    }
    return count;
}

size_t q4_tok_decode(const q4_tokenizer_t *tok,
                     const int32_t *ids, size_t n_ids,
                     bool skip_special,
                     char *out, size_t out_cap) {
    if (!tok || !ids) {
        if (out && out_cap > 0) out[0] = '\0';
        return 0;
    }
    size_t total = 0;
    for (size_t i = 0; i < n_ids; i++) {
        int32_t id = ids[i];
        if (id < 0 || (uint32_t)id >= tok->vocab_size) continue;
        if (skip_special && tok->is_special[id]) continue;
        const uint8_t *p = tok->blob + tok->piece_off[id];
        size_t l = tok->piece_len[id];
        if (out && out_cap > 1 && total < out_cap - 1) {
            size_t copy = l;
            if (total + copy > out_cap - 1) copy = out_cap - 1 - total;
            memcpy(out + total, p, copy);
        }
        total += l;
    }
    if (out && out_cap > 0) {
        size_t end = (total < out_cap - 1) ? total : (out_cap - 1);
        out[end] = '\0';
    }
    return total;
}

/* ---- Growable ID buffer for chat template ---- */
typedef struct id_vec {
    int32_t *data;
    size_t   len;
    size_t   cap;
    bool     oom;
} id_vec_t;

static void id_vec_reserve(id_vec_t *v, size_t extra) {
    if (v->oom) return;
    if (v->len + extra <= v->cap) return;
    size_t nc = v->cap ? v->cap * 2 : 256;
    while (nc < v->len + extra) nc *= 2;
    int32_t *nd = (int32_t *)realloc(v->data, nc * sizeof(int32_t));
    if (!nd) { v->oom = true; return; }
    v->data = nd;
    v->cap = nc;
}

static void id_vec_push(id_vec_t *v, int32_t id) {
    id_vec_reserve(v, 1);
    if (!v->oom) v->data[v->len++] = id;
}

static void id_vec_push_text(id_vec_t *v, const q4_tokenizer_t *tok,
                             const char *s, size_t len) {
    if (!s || len == 0 || v->oom) return;
    int32_t need = q4_tok_encode(tok, s, len, false /* anti-injection */, NULL, 0);
    if (need <= 0) return;
    id_vec_reserve(v, (size_t)need);
    if (v->oom) return;
    q4_tok_encode(tok, s, len, false, v->data + v->len, need);
    v->len += (size_t)need;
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
    if (!s || len == 0 || v->oom) return;
    int32_t need = q4_tok_encode(tok, s, len, allow_special, NULL, 0);
    if (need <= 0) return;
    id_vec_reserve(v, (size_t)need);
    if (v->oom) return;
    q4_tok_encode(tok, s, len, allow_special, v->data + v->len, need);
    v->len += (size_t)need;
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

size_t q4_utf8_stream_push(q4_utf8_stream_t *st,
                           const uint8_t *in, size_t in_len,
                           char *out, size_t out_cap) {
    static const uint8_t kRepl[3] = { 0xEF, 0xBF, 0xBD }; /* U+FFFD */
    size_t out_pos = 0;

    for (size_t i = 0; i < in_len; i++) {
        uint8_t b = in[i];
        if (st->len == 0) {
            if (b < 0x80) {
                emit_bytes(out, out_cap, &out_pos, &b, 1);
            } else {
                size_t exp = utf8_expected_len(b);
                if (exp == 0) emit_bytes(out, out_cap, &out_pos, kRepl, 3);
                else st->buf[st->len++] = b;
            }
        } else {
            size_t exp = utf8_expected_len(st->buf[0]);
            if ((b & 0xC0) != 0x80) {
                /* Interrupted incomplete sequence -> emit U+FFFD and reprocess b */
                emit_bytes(out, out_cap, &out_pos, kRepl, 3);
                st->len = 0;
                i--;
                continue;
            }
            st->buf[st->len++] = b;
            if (st->len == exp) {
                if (utf8_valid_seq(st->buf, exp)) {
                    emit_bytes(out, out_cap, &out_pos, st->buf, exp);
                } else {
                    emit_bytes(out, out_cap, &out_pos, kRepl, 3);
                }
                st->len = 0;
            }
        }
    }
    if (out && out_cap > 0) out[out_pos < out_cap ? out_pos : out_cap - 1] = '\0';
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
