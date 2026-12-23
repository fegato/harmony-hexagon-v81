/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_bidi.c — Exact UAX #9 Visual-to-Logical Arabic BiDi Reconstruction
 *
 * 1:1 port of Waraqa `bidi.py` (Apache-2.0):
 *   - Exact UAX #9 rules W1..W7, N0 (bracket pairing), N1..N2, I1..I2, L1..L2
 *   - Candidate generator + visual roundtrip verifier (`_islands(digits_join=1)`,
 *     `_reverse_runs`, `_islands(digits_join=0)`) across base levels (1, 0)
 *   - Quranic ornate parentheses U+FD3E / U+FD3F intentionally NOT mirrored
 *     (matching UAX #9 / HarfBuzz / FriBidi / Waraqa).
 */

#include "q4_ocr.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

typedef enum bidi_type {
    BT_L = 0,
    BT_R,
    BT_AL,
    BT_EN,
    BT_ES,
    BT_ET,
    BT_AN,
    BT_CS,
    BT_NSM,
    BT_BN,
    BT_B,
    BT_S,
    BT_WS,
    BT_ON
} bidi_type_t;

/* Exact RFC 3629 UTF-8 decode / encode helpers */
static uint32_t *utf8_to_cps(const char *s, size_t *out_n) {
    *out_n = 0u;
    if (!s) return NULL;
    const size_t slen = strlen(s);
    uint32_t *cps = (uint32_t *)malloc((slen + 1u) * sizeof(uint32_t));
    if (!cps) return NULL;
    const uint8_t *p = (const uint8_t *)s;
    size_t i = 0u, n = 0u;
    while (i < slen) {
        const uint8_t c = p[i];
        uint32_t cp = 0xFFFDu;
        if (c < 0x80u) {
            cp = c;
            i += 1u;
        } else if ((c & 0xE0u) == 0xC0u && i + 1u < slen && (p[i + 1u] & 0xC0u) == 0x80u) {
            const uint32_t v = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)(p[i + 1u] & 0x3Fu);
            if (v >= 0x80u) { cp = v; i += 2u; } else { i += 1u; }
        } else if ((c & 0xF0u) == 0xE0u && i + 2u < slen &&
                   (p[i + 1u] & 0xC0u) == 0x80u && (p[i + 2u] & 0xC0u) == 0x80u) {
            const uint32_t v = ((uint32_t)(c & 0x0Fu) << 12) |
                               ((uint32_t)(p[i + 1u] & 0x3Fu) << 6) |
                               (uint32_t)(p[i + 2u] & 0x3Fu);
            if (v >= 0x800u && (v < 0xD800u || v > 0xDFFFu)) { cp = v; i += 3u; } else { i += 1u; }
        } else if ((c & 0xF8u) == 0xF0u && i + 3u < slen &&
                   (p[i + 1u] & 0xC0u) == 0x80u && (p[i + 2u] & 0xC0u) == 0x80u &&
                   (p[i + 3u] & 0xC0u) == 0x80u) {
            const uint32_t v = ((uint32_t)(c & 0x07u) << 18) |
                               ((uint32_t)(p[i + 1u] & 0x3Fu) << 12) |
                               ((uint32_t)(p[i + 2u] & 0x3Fu) << 6) |
                               (uint32_t)(p[i + 3u] & 0x3Fu);
            if (v >= 0x10000u && v <= 0x10FFFFu) { cp = v; i += 4u; } else { i += 1u; }
        } else {
            i += 1u;
        }
        cps[n++] = cp;
    }
    *out_n = n;
    return cps;
}

static char *cps_to_utf8(const uint32_t *cps, size_t n) {
    char *out = (char *)malloc(n * 4u + 1u);
    if (!out) return NULL;
    size_t pos = 0u;
    for (size_t i = 0u; i < n; i++) {
        uint32_t cp = cps[i];
        if (cp < 0x80u) {
            out[pos++] = (char)cp;
        } else if (cp < 0x800u) {
            out[pos++] = (char)(0xC0u | (cp >> 6));
            out[pos++] = (char)(0x80u | (cp & 0x3Fu));
        } else if (cp < 0x10000u) {
            out[pos++] = (char)(0xE0u | (cp >> 12));
            out[pos++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            out[pos++] = (char)(0x80u | (cp & 0x3Fu));
        } else {
            out[pos++] = (char)(0xF0u | (cp >> 18));
            out[pos++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
            out[pos++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            out[pos++] = (char)(0x80u | (cp & 0x3Fu));
        }
    }
    out[pos] = '\0';
    return out;
}

static uint32_t mirror_cp(uint32_t cp) {
    switch (cp) {
        case '(':    return ')';
        case ')':    return '(';
        case '[':    return ']';
        case ']':    return '[';
        case '{':    return '}';
        case '}':    return '{';
        case '<':    return '>';
        case '>':    return '<';
        case 0x00ABu: return 0x00BBu; /* « <-> » */
        case 0x00BBu: return 0x00ABu;
        case 0x2039u: return 0x203Au; /* ‹ <-> › */
        case 0x203Au: return 0x2039u;
        default:     return cp;
    }
}

static uint32_t bracket_close_for(uint32_t cp) {
    if (cp == '(') return ')';
    if (cp == '[') return ']';
    if (cp == '{') return '}';
    return 0u;
}

static bool is_close_bracket(uint32_t cp) {
    return (cp == ')' || cp == ']' || cp == '}');
}

/* Exact Unicode UAX #9 bidirectional class matching Python unicodedata.bidirectional()
 * across ASCII, Latin-1/Extended, Cyrillic, Hebrew, Arabic, Persian, Quranic & symbols. */
static bidi_type_t bidi_class_of(uint32_t cp) {
    /* ASCII fast path */
    if (cp < 0x80u) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return BT_L;
        if (cp >= '0' && cp <= '9') return BT_EN;
        if (cp == ' ' || cp == '\f') return BT_WS;
        if (cp == '\n' || cp == '\r' || cp == 0x1Cu || cp == 0x1Du || cp == 0x1Eu) return BT_B;
        if (cp == '\t' || cp == 0x0Bu || cp == 0x1Fu) return BT_S;
        if (cp == '+' || cp == '-') return BT_ES;
        if (cp == '#' || cp == '$' || cp == '%') return BT_ET;
        if (cp == ',' || cp == '.' || cp == '/' || cp == ':') return BT_CS;
        if (cp <= 0x08u || (cp >= 0x0Eu && cp <= 0x1Bu) || cp == 0x7Fu) return BT_BN;
        return BT_ON;
    }

    /* Explicit BiDi direction marks LRM / RLM */
    if (cp == 0x200Eu) return BT_L;
    if (cp == 0x200Fu) return BT_R;

    /* Boundary neutrals (ZWNJ, ZWJ, format chars) */
    if (cp == 0x200Cu || cp == 0x200Du || cp == 0x00ADu || cp == 0xFEFFu) return BT_BN;
    if (cp == 0x00A0u) return BT_CS; /* NBSP */
    if (cp == 0x00B0u || cp == 0x00B1u || cp == 0x00A2u || cp == 0x00A3u || cp == 0x00A4u || cp == 0x00A5u) {
        return BT_ET;
    }
    if (cp == 0x00AAu || cp == 0x00B5u || cp == 0x00BAu) return BT_L;
    if (cp >= 0x00C0u && cp <= 0x02AFu) {
        if (cp == 0x00D7u || cp == 0x00F7u) return BT_ON;
        return BT_L;
    }
    if (cp >= 0x0300u && cp <= 0x036Fu) return BT_NSM;
    if (cp >= 0x0370u && cp <= 0x052Fu) return BT_L; /* Greek / Cyrillic (incl. U+043E) */
    if (cp >= 0x0531u && cp <= 0x0587u) return BT_L; /* Armenian */
    if (cp >= 0x0590u && cp <= 0x05FFu) {
        if (cp <= 0x05BDu || cp == 0x05BFu || cp == 0x05C1u || cp == 0x05C2u ||
            cp == 0x05C4u || cp == 0x05C5u || cp == 0x05C7u) return BT_NSM;
        return BT_R;
    }

    /* Core Arabic block U+0600..U+06FF (verified 1:1 against unicodedata!) */
    if (cp >= 0x0600u && cp <= 0x06FFu) {
        if (cp <= 0x0605u) return BT_AN;
        if (cp == 0x0606u || cp == 0x0607u) return BT_ON;
        if (cp == 0x0608u || cp == 0x060Bu || cp == 0x060Du) return BT_AL;
        if (cp == 0x0609u || cp == 0x060Au) return BT_ET;
        if (cp == 0x060Cu) return BT_CS; /* Arabic comma ، */
        if (cp == 0x060Eu || cp == 0x060Fu) return BT_ON;
        if (cp >= 0x0610u && cp <= 0x061Au) return BT_NSM; /* honorifics & signs */
        if (cp >= 0x061Bu && cp <= 0x064Au) return BT_AL;  /* ؛ ؞ ؟ letters + tatweel */
        if (cp >= 0x064Bu && cp <= 0x065Fu) return BT_NSM; /* tashkeel / harakat */
        if (cp >= 0x0660u && cp <= 0x0669u) return BT_AN;  /* Arabic-Indic digits ٠..٩ */
        if (cp == 0x066Au) return BT_ET;                   /* ٪ */
        if (cp == 0x066Bu || cp == 0x066Cu) return BT_AN;  /* ٫ ٬ */
        if (cp == 0x066Du) return BT_AL;                   /* ٭ */
        if (cp == 0x0670u) return BT_NSM;                  /* dagger alef ٰ */
        if (cp >= 0x066Eu && cp <= 0x06D5u) return BT_AL;  /* Arabic/Persian extended letters */
        if (cp >= 0x06D6u && cp <= 0x06DCu) return BT_NSM;
        if (cp == 0x06DDu) return BT_AN;                   /* ۝ End of Ayah */
        if (cp == 0x06DEu || cp == 0x06E9u) return BT_ON;  /* ۞ ۩ */
        if (cp >= 0x06DFu && cp <= 0x06E4u) return BT_NSM;
        if (cp == 0x06E5u || cp == 0x06E6u) return BT_AL;  /* ۥ ۦ */
        if (cp >= 0x06E7u && cp <= 0x06EDu) return BT_NSM;
        if (cp == 0x06EEu || cp == 0x06EFu) return BT_AL;
        if (cp >= 0x06F0u && cp <= 0x06F9u) return BT_EN;  /* Persian digits ۰..۹ are EN! */
        return BT_AL;                                      /* 0x06FA..0x06FF */
    }

    /* Arabic Supplement / Extended / Presentation Forms */
    if ((cp >= 0x0750u && cp <= 0x077Fu) || (cp >= 0x08A0u && cp <= 0x08D2u)) return BT_AL;
    if (cp >= 0x08D3u && cp <= 0x08FFu) return (cp == 0x08E2u) ? BT_AN : BT_NSM;
    if (cp == 0xFD3Eu || cp == 0xFD3Fu) return BT_ON; /* ﴾ ﴿ ornate parentheses */
    if ((cp >= 0xFB50u && cp <= 0xFDFFu) || (cp >= 0xFE70u && cp <= 0xFEFCu)) return BT_AL;

    /* Strong LTR scripts: Devanagari, Bengali, Thai, Georgian, Hangul, Latin Ext Addl, CJK */
    if ((cp >= 0x0904u && cp <= 0x0939u) || (cp >= 0x0958u && cp <= 0x0961u)) return BT_L; /* Devanagari */
    if (cp >= 0x0985u && cp <= 0x09B9u) return BT_L;                                       /* Bengali */
    if ((cp >= 0x0E01u && cp <= 0x0E30u) || (cp >= 0x0E40u && cp <= 0x0E46u)) return BT_L; /* Thai */
    if (cp >= 0x10A0u && cp <= 0x10FFu) return BT_L;                                       /* Georgian */
    if ((cp >= 0x1100u && cp <= 0x11FFu) || (cp >= 0x3131u && cp <= 0x318Eu) ||
        (cp >= 0xAC00u && cp <= 0xD7A3u)) return BT_L;                                     /* Hangul */
    if (cp >= 0x1E00u && cp <= 0x1EFFu) return BT_L;                                       /* Latin Extended Additional (ḥ ḍ ṣ ṭ ẓ) */
    if ((cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x3100u && cp <= 0x312Fu) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) || (cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu) || (cp >= 0x20000u && cp <= 0x323AFu)) return BT_L; /* CJK */

    /* Common Unicode whitespace */
    if ((cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u || cp == 0x205Fu || cp == 0x3000u) {
        return BT_WS;
    }
    return BT_ON;
}

static bool is_arabic_punct(uint32_t cp) {
    return (cp == 0x060Cu || cp == 0x061Bu || cp == 0x061Fu || cp == 0x00ABu || cp == 0x00BBu);
}

static bool has_rtl_cps(const uint32_t *cps, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        bidi_type_t bt = bidi_class_of(cps[i]);
        if (bt == BT_R || bt == BT_AL) return true;
    }
    for (size_t i = 0u; i < n; i++) {
        if (bidi_class_of(cps[i]) == BT_L) return false;
    }
    for (size_t i = 0u; i < n; i++) {
        if (bidi_class_of(cps[i]) == BT_AN || is_arabic_punct(cps[i])) return true;
    }
    return false;
}

static int strong_dir(bidi_type_t t) {
    if (t == BT_R || t == BT_EN || t == BT_AN) return 1; /* R */
    if (t == BT_L) return 0; /* L */
    return -1;
}

static bidi_type_t as_strong(bidi_type_t t) {
    if (t == BT_R || t == BT_EN || t == BT_AN) return BT_R;
    return t;
}

static bool is_neutral(bidi_type_t t) {
    return (t == BT_B || t == BT_S || t == BT_WS || t == BT_ON);
}

typedef struct brk_pair {
    size_t open_idx;
    size_t close_idx;
} brk_pair_t;

static int cmp_brk_pair(const void *a, const void *b) {
    const brk_pair_t *pa = (const brk_pair_t *)a;
    const brk_pair_t *pb = (const brk_pair_t *)b;
    if (pa->open_idx < pb->open_idx) return -1;
    if (pa->open_idx > pb->open_idx) return 1;
    if (pa->close_idx < pb->close_idx) return -1;
    if (pa->close_idx > pb->close_idx) return 1;
    return 0;
}

static void compute_bidi_levels(const uint32_t *cps, size_t n, int base, int *levels_out) {
    if (n == 0u) return;
    bidi_type_t *types = (bidi_type_t *)malloc(n * sizeof(bidi_type_t));
    size_t      *real  = (size_t *)malloc(n * sizeof(size_t));
    bidi_type_t *t     = (bidi_type_t *)malloc(n * sizeof(bidi_type_t));
    if (!types || !real || !t) {
        for (size_t i = 0u; i < n; i++) levels_out[i] = base;
        free(types); free(real); free(t);
        return;
    }

    size_t m = 0u;
    for (size_t i = 0u; i < n; i++) {
        types[i] = bidi_class_of(cps[i]);
        if (types[i] != BT_BN) {
            real[m] = i;
            t[m]    = types[i];
            m++;
        }
    }

    const bidi_type_t sos       = (base & 1) ? BT_R : BT_L;
    const bidi_type_t embedding = sos;

    /* W1: NSM takes previous type or sos */
    for (size_t k = 0u; k < m; k++) {
        if (t[k] == BT_NSM) t[k] = (k > 0u) ? t[k - 1u] : sos;
    }
    /* W2: EN -> AN after AL */
    bidi_type_t last = sos;
    for (size_t k = 0u; k < m; k++) {
        if (t[k] == BT_R || t[k] == BT_L || t[k] == BT_AL) last = t[k];
        else if (t[k] == BT_EN && last == BT_AL) t[k] = BT_AN;
    }
    /* W3: AL -> R */
    for (size_t k = 0u; k < m; k++) {
        if (t[k] == BT_AL) t[k] = BT_R;
    }
    /* W4: ES/CS between identical numbers */
    for (size_t k = 1u; k + 1u < m; k++) {
        if (t[k] == BT_ES && t[k - 1u] == BT_EN && t[k + 1u] == BT_EN) {
            t[k] = BT_EN;
        } else if (t[k] == BT_CS && t[k - 1u] == t[k + 1u] &&
                   (t[k - 1u] == BT_EN || t[k - 1u] == BT_AN)) {
            t[k] = t[k - 1u];
        }
    }
    /* W5: ET runs adjacent to EN -> EN */
    for (size_t k = 0u; k < m; ) {
        if (t[k] != BT_ET) { k++; continue; }
        size_t e = k;
        while (e < m && t[e] == BT_ET) e++;
        if ((k > 0u && t[k - 1u] == BT_EN) || (e < m && t[e] == BT_EN)) {
            for (size_t q = k; q < e; q++) t[q] = BT_EN;
        }
        k = e;
    }
    /* W6: remaining ES/ET/CS -> ON */
    for (size_t k = 0u; k < m; k++) {
        if (t[k] == BT_ES || t[k] == BT_ET || t[k] == BT_CS) t[k] = BT_ON;
    }
    /* W7: EN after strong L -> L */
    last = sos;
    for (size_t k = 0u; k < m; k++) {
        if (t[k] == BT_R || t[k] == BT_L) last = t[k];
        else if (t[k] == BT_EN && last == BT_L) t[k] = BT_L;
    }

    /* N0: paired brackets */
    uint32_t   stk_close[64];
    size_t     stk_pos[64];
    size_t     stk_len = 0u;
    brk_pair_t *pairs  = (brk_pair_t *)malloc((m + 1u) * sizeof(brk_pair_t));
    size_t      n_pairs = 0u;
    if (pairs) {
        for (size_t k = 0u; k < m; k++) {
            if (t[k] != BT_ON) continue;
            const uint32_t ch = cps[real[k]];
            const uint32_t cl = bracket_close_for(ch);
            if (cl != 0u) {
                if (stk_len < 63u) {
                    stk_close[stk_len] = cl;
                    stk_pos[stk_len]   = k;
                    stk_len++;
                }
            } else if (is_close_bracket(ch)) {
                for (size_t d = stk_len; d > 0u; d--) {
                    if (stk_close[d - 1u] == ch) {
                        pairs[n_pairs].open_idx  = stk_pos[d - 1u];
                        pairs[n_pairs].close_idx = k;
                        n_pairs++;
                        stk_len = d - 1u;
                        break;
                    }
                }
            }
        }
        if (n_pairs > 1u) qsort(pairs, n_pairs, sizeof(brk_pair_t), cmp_brk_pair);
        const int emb_dir = (embedding == BT_R) ? 1 : 0;
        for (size_t p = 0u; p < n_pairs; p++) {
            const size_t op = pairs[p].open_idx;
            const size_t cl = pairs[p].close_idx;
            bool has_l = false, has_r = false;
            for (size_t q = op + 1u; q < cl; q++) {
                int sd = strong_dir(t[q]);
                if (sd == 0) has_l = true;
                else if (sd == 1) has_r = true;
            }
            if (!has_l && !has_r) continue;
            bidi_type_t dir;
            if ((emb_dir == 1 && has_r) || (emb_dir == 0 && has_l)) {
                dir = embedding;
            } else {
                dir = sos;
                for (size_t q = op; q > 0u; q--) {
                    int sd = strong_dir(t[q - 1u]);
                    if (sd >= 0) { dir = (sd == 1) ? BT_R : BT_L; break; }
                }
            }
            t[op] = dir;
            t[cl] = dir;
        }
        free(pairs);
    }

    /* N1, N2: neutral runs */
    for (size_t k = 0u; k < m; ) {
        if (!is_neutral(t[k])) { k++; continue; }
        size_t e = k;
        while (e < m && is_neutral(t[e])) e++;
        const bidi_type_t before = (k > 0u) ? as_strong(t[k - 1u]) : sos;
        const bidi_type_t after  = (e < m)  ? as_strong(t[e])      : sos;
        const bidi_type_t fill   = (before == after) ? before : embedding;
        for (size_t q = k; q < e; q++) t[q] = fill;
        k = e;
    }

    /* I1, I2: resolved levels */
    for (size_t i = 0u; i < n; i++) levels_out[i] = base;
    for (size_t k = 0u; k < m; k++) {
        int lv;
        if ((base & 1) == 0) {
            lv = base + ((t[k] == BT_R) ? 1 : ((t[k] == BT_AN || t[k] == BT_EN) ? 2 : 0));
        } else {
            lv = base + ((t[k] == BT_L || t[k] == BT_EN || t[k] == BT_AN) ? 1 : 0);
        }
        levels_out[real[k]] = lv;
    }

    /* Boundary neutrals take neighbor's level */
    for (size_t i = 0u; i < n; i++) {
        if (types[i] == BT_BN) {
            if (i > 0u) levels_out[i] = levels_out[i - 1u];
            else if (i + 1u < n) levels_out[i] = levels_out[i + 1u];
            else levels_out[i] = base;
        }
    }

    /* L1: trailing whitespace / BN -> base level */
    for (size_t i = n; i > 0u; i--) {
        if (types[i - 1u] == BT_WS || types[i - 1u] == BT_BN) {
            levels_out[i - 1u] = base;
        } else {
            break;
        }
    }

    free(types);
    free(real);
    free(t);
}

static void visual_from_logical_cps(const uint32_t *cps, size_t n, int base, uint32_t *out) {
    if (n == 0u) return;
    int    *levels = (int *)malloc(n * sizeof(int));
    size_t *order  = (size_t *)malloc(n * sizeof(size_t));
    if (!levels || !order) {
        memcpy(out, cps, n * sizeof(uint32_t));
        free(levels); free(order);
        return;
    }
    compute_bidi_levels(cps, n, base, levels);
    for (size_t i = 0u; i < n; i++) order[i] = i;

    int max_lv = 0, min_odd = 999;
    bool any_odd = false;
    for (size_t i = 0u; i < n; i++) {
        if (levels[i] > max_lv) max_lv = levels[i];
        if ((levels[i] & 1) && levels[i] < min_odd) {
            min_odd = levels[i];
            any_odd = true;
        }
    }
    if (any_odd) {
        for (int lv = max_lv; lv >= min_odd; lv--) {
            for (size_t k = 0u; k < n; ) {
                if (levels[order[k]] < lv) { k++; continue; }
                size_t e = k;
                while (e < n && levels[order[e]] >= lv) e++;
                for (size_t a = k, b = e - 1u; a < b; a++, b--) {
                    size_t tmp = order[a];
                    order[a] = order[b];
                    order[b] = tmp;
                }
                k = e;
            }
        }
    }
    for (size_t i = 0u; i < n; i++) {
        const size_t idx = order[i];
        out[i] = (levels[idx] & 1) ? mirror_cp(cps[idx]) : cps[idx];
    }
    free(levels);
    free(order);
}

static int open_brackets_delta(const uint32_t *cps, size_t start, size_t end_excl) {
    int bal = 0;
    for (size_t i = start; i < end_excl; i++) {
        uint32_t c = cps[i];
        if (c == '(' || c == '[' || c == '{') bal++;
        else if (c == ')' || c == ']' || c == '}') bal--;
    }
    return bal;
}

/* Candidate 1 & 3: _islands(visual, digits_join) */
static void cand_islands(const uint32_t *vis, size_t n, bool digits_join, uint32_t *out) {
    enum { K_LTR = 0, K_RTL = 1, K_DIGIT = 2, K_NEUTRAL = 3 };
    uint8_t *kinds = (uint8_t *)malloc((n + 1u));
    typedef struct tok_span { size_t start, len; bool raw; } tok_span_t;
    tok_span_t *toks = (tok_span_t *)malloc((n + 1u) * sizeof(tok_span_t));
    if (!kinds || !toks) {
        memcpy(out, vis, n * sizeof(uint32_t));
        free(kinds); free(toks);
        return;
    }

    for (size_t i = 0u; i < n; i++) {
        bidi_type_t b = bidi_class_of(vis[i]);
        if (b == BT_L || (digits_join && (b == BT_EN || b == BT_AN))) kinds[i] = K_LTR;
        else if (b == BT_R || b == BT_AL) kinds[i] = K_RTL;
        else if (b == BT_EN || b == BT_AN) kinds[i] = K_DIGIT;
        else kinds[i] = K_NEUTRAL;
    }

    size_t ntok = 0u;
    for (size_t i = 0u; i < n; ) {
        if (kinds[i] == K_LTR || kinds[i] == K_DIGIT) {
            const uint8_t k = kinds[i];
            size_t j = i, last = i;
            while (j < n && kinds[j] != K_RTL &&
                   !((kinds[j] == K_LTR || kinds[j] == K_DIGIT) && kinds[j] != k)) {
                if (kinds[j] == k) last = j;
                j++;
            }
            while (last + 1u < n && is_close_bracket(vis[last + 1u]) &&
                   open_brackets_delta(vis, i, last + 1u) > 0) {
                last++;
            }
            toks[ntok].start = i;
            toks[ntok].len   = last - i + 1u;
            toks[ntok].raw   = true;
            ntok++;
            i = last + 1u;
        } else {
            toks[ntok].start = i;
            toks[ntok].len   = 1u;
            toks[ntok].raw   = false;
            ntok++;
            i++;
        }
    }

    size_t pos = 0u;
    for (size_t t = ntok; t > 0u; t--) {
        const tok_span_t ts = toks[t - 1u];
        if (ts.raw) {
            for (size_t q = 0u; q < ts.len; q++) out[pos++] = vis[ts.start + q];
        } else {
            out[pos++] = mirror_cp(vis[ts.start]);
        }
    }
    free(kinds);
    free(toks);
}

/* Candidate 2: _reverse_runs(visual) */
static void cand_reverse_runs(const uint32_t *vis, size_t n, uint32_t *out) {
    uint32_t *rev    = (uint32_t *)malloc(n * sizeof(uint32_t));
    int      *levels = (int *)malloc(n * sizeof(int));
    if (!rev || !levels) {
        memcpy(out, vis, n * sizeof(uint32_t));
        free(rev); free(levels);
        return;
    }
    for (size_t i = 0u; i < n; i++) rev[i] = mirror_cp(vis[n - 1u - i]);
    compute_bidi_levels(rev, n, 1, levels);

    size_t pos = 0u;
    for (size_t i = 0u; i < n; ) {
        if ((levels[i] & 1) == 0) {
            size_t j = i;
            while (j < n && (levels[j] & 1) == 0) j++;
            for (size_t q = j; q > i; q--) out[pos++] = mirror_cp(rev[q - 1u]);
            i = j;
        } else {
            out[pos++] = rev[i];
            i++;
        }
    }
    free(rev);
    free(levels);
}

static bool is_cluster_combining_cp(uint32_t cp) {
    if (cp >= 0x064Bu && cp <= 0x065Fu) return true;
    if (cp == 0x0670u)                 return true;
    if (cp >= 0x0610u && cp <= 0x061Au) return true;
    if (cp >= 0x06D6u && cp <= 0x06DCu) return true;
    if (cp >= 0x06DFu && cp <= 0x06E4u) return true;
    if (cp >= 0x06E7u && cp <= 0x06E8u) return true;
    if (cp >= 0x06EAu && cp <= 0x06EDu) return true;
    if (cp >= 0x0300u && cp <= 0x036Fu) return true;
    if (cp >= 0xFE00u && cp <= 0xFE0Fu) return true;
    if (cp == 0x200Cu || cp == 0x200Du) return true;
    return (bidi_class_of(cp) == BT_NSM);
}

/* Visual LTR ordering preserving [base, combining_marks...] glyph cluster order
 * inside RTL runs (required for PDF Tj with zero-width combining marks, #89).
 * Pass base_level < 0 to auto-detect paragraph direction via has_rtl_cps(). */
char *q4_ocr_bidi_visual_clusters_from_logical(const char *logical_utf8, int base_level) {
    if (!logical_utf8) return NULL;
    size_t n = 0u;
    uint32_t *cps = utf8_to_cps(logical_utf8, &n);
    if (!cps) return NULL;
    if (n == 0u) {
        char *empty = cps_to_utf8(cps, 0u);
        free(cps);
        return empty;
    }

    const int base = (base_level < 0) ? (has_rtl_cps(cps, n) ? 1 : 0) : (base_level & 1);
    int      *levels     = (int *)malloc(n * sizeof(int));
    size_t   *order      = (size_t *)malloc(n * sizeof(size_t));
    size_t   *cluster_id = (size_t *)malloc(n * sizeof(size_t));
    uint32_t *vis        = (uint32_t *)malloc((n + 1u) * sizeof(uint32_t));
    if (!levels || !order || !cluster_id || !vis) {
        free(cps); free(levels); free(order); free(cluster_id); free(vis);
        return NULL;
    }

    compute_bidi_levels(cps, n, base, levels);
    for (size_t i = 0u; i < n; i++) {
        order[i] = i;
        if (i > 0u && is_cluster_combining_cp(cps[i]) && levels[i] == levels[i - 1u]) {
            cluster_id[i] = cluster_id[i - 1u];
        } else {
            cluster_id[i] = i;
        }
    }

    int max_lv = 0, min_odd = 999;
    bool any_odd = false;
    for (size_t i = 0u; i < n; i++) {
        if (levels[i] > max_lv) max_lv = levels[i];
        if ((levels[i] & 1) && levels[i] < min_odd) {
            min_odd = levels[i];
            any_odd = true;
        }
    }
    if (any_odd) {
        for (int lv = max_lv; lv >= min_odd; lv--) {
            for (size_t k = 0u; k < n; ) {
                if (levels[order[k]] < lv) { k++; continue; }
                size_t e = k;
                while (e < n && levels[order[e]] >= lv) e++;
                for (size_t a = k, b = e - 1u; a < b; a++, b--) {
                    size_t tmp = order[a];
                    order[a] = order[b];
                    order[b] = tmp;
                }
                k = e;
            }
        }
        /* Restore [base, mark1, mark2...] order within every odd-level grapheme cluster */
        for (size_t p = 0u; p < n; ) {
            if ((levels[order[p]] & 1) == 0) { p++; continue; }
            const size_t cid = cluster_id[order[p]];
            size_t q = p + 1u;
            while (q < n && cluster_id[order[q]] == cid) q++;
            if (q - p > 1u) {
                for (size_t a = p, b = q - 1u; a < b; a++, b--) {
                    size_t tmp = order[a];
                    order[a] = order[b];
                    order[b] = tmp;
                }
            }
            p = q;
        }
    }

    for (size_t i = 0u; i < n; i++) {
        const size_t idx = order[i];
        vis[i] = (levels[idx] & 1) ? mirror_cp(cps[idx]) : cps[idx];
    }

    char *res = cps_to_utf8(vis, n);
    free(cps);
    free(levels);
    free(order);
    free(cluster_id);
    free(vis);
    return res;
}

char *q4_ocr_bidi_visual_from_logical(const char *logical_utf8, int base_level) {
    if (!logical_utf8) return NULL;
    size_t n = 0u;
    uint32_t *cps = utf8_to_cps(logical_utf8, &n);
    if (!cps) return NULL;
    uint32_t *vis = (uint32_t *)malloc((n + 1u) * sizeof(uint32_t));
    if (!vis) { free(cps); return NULL; }
    visual_from_logical_cps(cps, n, base_level, vis);
    char *res = cps_to_utf8(vis, n);
    free(cps);
    free(vis);
    return res;
}

char *q4_ocr_bidi_logical_from_visual(const char *visual_utf8) {
    if (!visual_utf8) return NULL;
    size_t n = 0u;
    uint32_t *vis = utf8_to_cps(visual_utf8, &n);
    if (!vis) return NULL;
    if (n == 0u || !has_rtl_cps(vis, n)) {
        char *copy = cps_to_utf8(vis, n);
        free(vis);
        return copy;
    }

    uint32_t *cands[3];
    uint32_t *chk = (uint32_t *)malloc(n * sizeof(uint32_t));
    cands[0] = (uint32_t *)malloc(n * sizeof(uint32_t));
    cands[1] = (uint32_t *)malloc(n * sizeof(uint32_t));
    cands[2] = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (!chk || !cands[0] || !cands[1] || !cands[2]) {
        free(vis); free(chk); free(cands[0]); free(cands[1]); free(cands[2]);
        return NULL;
    }

    cand_islands(vis, n, true, cands[0]);
    cand_reverse_runs(vis, n, cands[1]);
    cand_islands(vis, n, false, cands[2]);

    const uint32_t *winner = cands[0];
    bool found = false;
    const int bases[2] = { 1, 0 };
    for (int bi = 0; bi < 2 && !found; bi++) {
        for (int ci = 0; ci < 3; ci++) {
            visual_from_logical_cps(cands[ci], n, bases[bi], chk);
            if (memcmp(chk, vis, n * sizeof(uint32_t)) == 0) {
                winner = cands[ci];
                found  = true;
                break;
            }
        }
    }

    char *res = cps_to_utf8(winner, n);
    free(vis);
    free(chk);
    free(cands[0]);
    free(cands[1]);
    free(cands[2]);
    return res;
}

static bool is_arabic_indic_digit_utf8(const uint8_t *p) {
    /* U+0660..U+0669 in UTF-8: 0xD9 0xA0..0xA9 */
    return (p[0] == 0xD9u && p[1] >= 0xA0u && p[1] <= 0xA9u);
}

static bool is_arabic_sep_utf8(const uint8_t *p) {
    /* U+060C (0xD8 0x8C), U+066B (0xD9 0xAB), U+066C (0xD9 0xAC) */
    return (p[0] == 0xD8u && p[1] == 0x8Cu) ||
           (p[0] == 0xD9u && (p[1] == 0xABu || p[1] == 0xACu));
}

void q4_ocr_normalize_arabic_decimals(char *utf8_inplace) {
    if (!utf8_inplace) return;
    uint8_t *s = (uint8_t *)utf8_inplace;
    const size_t len = strlen(utf8_inplace);
    /* Both U+060C (Arabic comma: 0xD8 0x8C) and U+066B (Arabic decimal: 0xD9 0xAB)
     * are exact 2-byte UTF-8 sequences. Preserve existing U+066B/U+066C untouched,
     * and recover U+060C sandwiched directly between Arabic-Indic digits with
     * 1..2 fractional digits (not spaced lists "١، ٢" and not 3-digit thousands
     * groups "١،٠٠٠") into U+066B. */
    for (size_t i = 2u; i + 3u < len; i++) {
        if (s[i] != 0xD8u || s[i + 1u] != 0x8Cu) continue;
        if (!is_arabic_indic_digit_utf8(s + i - 2u)) continue;
        if (!is_arabic_indic_digit_utf8(s + i + 2u)) continue;

        /* Allow preceding U+066C thousands separator, but stop on prior comma/decimal */
        bool prev_sep = false;
        size_t b = i - 2u;
        while (b >= 2u) {
            if (is_arabic_indic_digit_utf8(s + b - 2u) ||
                (s[b - 2u] == 0xD9u && s[b - 1u] == 0xACu)) {
                b -= 2u;
            } else if (is_arabic_sep_utf8(s + b - 2u)) {
                prev_sep = true;
                break;
            } else {
                break;
            }
        }
        if (prev_sep) continue;

        /* Count trailing Arabic-Indic digits immediately after U+060C */
        size_t f = i + 2u;
        uint32_t frac_digits = 0u;
        while (f + 1u < len && is_arabic_indic_digit_utf8(s + f)) {
            frac_digits++;
            f += 2u;
        }
        const bool next_sep = (f + 1u < len && is_arabic_sep_utf8(s + f));
        if (!next_sep && frac_digits >= 1u && frac_digits <= 2u) {
            s[i]      = 0xD9u;
            s[i + 1u] = 0xABu;
        }
    }
}

/* =========================================================================
 * Opt-in Uthmani -> Imla'i Arabic Script Normalizer (nuqta-ocr#6)
 * ========================================================================= */

static bool is_arabic_diacritic_cp(uint32_t cp) {
    return (cp >= 0x064Bu && cp <= 0x065Fu) || cp == 0x0670u;
}

static bool is_uthmani_ignorable_mark(uint32_t cp) {
    if (cp >= 0x06D6u && cp <= 0x06DCu) return true; /* Quranic waqf / pause marks */
    if (cp == 0x06DDu || cp == 0x06DEu) return true; /* End of ayah / Rub el Hizb */
    if (cp == 0x06DFu || cp == 0x06E0u) return true; /* Small high rounded/upright zero */
    if (cp >= 0x06E2u && cp <= 0x06EDu) return true; /* Small high/low Quranic signs (excl. 0x06E1 sukun) */
    return false;
}

static bool is_arabic_word_cp(uint32_t cp) {
    return (cp >= 0x0621u && cp <= 0x064Au) ||
           (cp >= 0x064Bu && cp <= 0x065Fu) ||
           cp == 0x0670u || cp == 0x0671u ||
           cp == 0x06A9u || cp == 0x06C0u || cp == 0x06C1u || cp == 0x06C3u || cp == 0x06CCu ||
           (cp >= 0x06D6u && cp <= 0x06EDu);
}

/* Strip diacritics & tatweel from a normalized word skeleton to check defective-alef
 * modern Imla'i spellings (where U+0670 dagger alef is silent/omitted in Imla'i,
 * e.g. الرحمن, هذا, هذه, هؤلاء, ذلك, لكن, اله, الله, طه). */
static bool is_defective_alef_imlai_word(const uint32_t *word, size_t wlen) {
    uint32_t skel[32];
    size_t sl = 0u;
    for (size_t i = 0u; i < wlen && sl < 31u; i++) {
        uint32_t c = word[i];
        if (c == 0x0671u) c = 0x0627u;
        if (c == 0x0640u || is_arabic_diacritic_cp(c) || is_uthmani_ignorable_mark(c) || c == 0x06E1u) {
            continue;
        }
        if (c == 0x0623u || c == 0x0625u || c == 0x0622u) c = 0x0627u;
        skel[sl++] = c;
    }
    /* Optional single-letter prefixed clitics: و (0648), ف (0641), ب (0628), ك (0643), ل (0644) */
    size_t off = 0u;
    if (sl >= 3u && (skel[0] == 0x0648u || skel[0] == 0x0641u || skel[0] == 0x0628u ||
                     skel[0] == 0x0643u || skel[0] == 0x0644u)) {
        /* Check both raw and clitic-stripped forms below */
    }
    static const uint32_t k_rhmn[]  = { 0x0627u, 0x0644u, 0x0631u, 0x062Du, 0x0645u, 0x0646u }; /* الرحمن */
    static const uint32_t k_rhmn2[] = { 0x0631u, 0x062Du, 0x0645u, 0x0646u };                   /* رحمن */
    static const uint32_t k_haza[]  = { 0x0647u, 0x0630u, 0x0627u };                            /* هذا */
    static const uint32_t k_hazi[]  = { 0x0647u, 0x0630u, 0x0647u };                            /* هذه */
    static const uint32_t k_hzn[]   = { 0x0647u, 0x0630u, 0x0646u };                            /* هذن */
    static const uint32_t k_haul[]  = { 0x0647u, 0x0624u, 0x0644u, 0x0627u, 0x0621u };          /* هؤلاء */
    static const uint32_t k_zalik[] = { 0x0630u, 0x0644u, 0x0643u };                            /* ذلك */
    static const uint32_t k_zalkm[] = { 0x0630u, 0x0644u, 0x0643u, 0x0645u };                   /* ذلكم */
    static const uint32_t k_lkn[]   = { 0x0644u, 0x0643u, 0x0646u };                            /* لكن */
    static const uint32_t k_ilah[]  = { 0x0627u, 0x0644u, 0x0647u };                            /* اله */
    static const uint32_t k_allah[] = { 0x0627u, 0x0644u, 0x0644u, 0x0647u };                   /* الله */
    static const uint32_t k_lilah[] = { 0x0644u, 0x0644u, 0x0647u };                            /* لله */
    static const uint32_t k_taha[]  = { 0x0637u, 0x0647u };                                     /* طه */

    struct { const uint32_t *seq; size_t len; } tbl[] = {
        { k_rhmn, 6u }, { k_rhmn2, 4u }, { k_haza, 3u }, { k_hazi, 3u }, { k_hzn, 3u },
        { k_haul, 5u }, { k_zalik, 3u }, { k_zalkm, 4u }, { k_lkn, 3u },
        { k_ilah, 3u }, { k_allah, 4u }, { k_lilah, 3u }, { k_taha, 2u }
    };

    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) {
            if (sl >= 3u && (skel[0] == 0x0648u || skel[0] == 0x0641u || skel[0] == 0x0628u ||
                             skel[0] == 0x0643u || skel[0] == 0x0644u)) {
                off = 1u;
            } else {
                break;
            }
        }
        const size_t rem = sl - off;
        for (size_t t = 0u; t < sizeof(tbl) / sizeof(tbl[0]); t++) {
            if (rem == tbl[t].len && memcmp(skel + off, tbl[t].seq, rem * sizeof(uint32_t)) == 0) {
                return true;
            }
        }
    }
    return false;
}

char *q4_ocr_normalize_uthmani_to_imlai(const char *utf8) {
    if (!utf8) return NULL;
    size_t n = 0u;
    uint32_t *cps = utf8_to_cps(utf8, &n);
    if (!cps) return NULL;

    uint32_t *out = (uint32_t *)malloc((n * 2u + 4u) * sizeof(uint32_t));
    if (!out) { free(cps); return NULL; }
    size_t m = 0u;

    size_t i = 0u;
    while (i < n) {
        if (!is_arabic_word_cp(cps[i])) {
            uint32_t cp = cps[i++];
            if (cp == ' ') {
                if (m > 0u && out[m - 1u] != ' ') out[m++] = ' ';
            } else {
                out[m++] = cp;
            }
            continue;
        }

        const size_t wstart = i;
        while (i < n && is_arabic_word_cp(cps[i])) i++;
        const size_t wlen = i - wstart;
        const uint32_t *w = cps + wstart;
        const bool keep_defective = is_defective_alef_imlai_word(w, wlen);

        for (size_t k = 0u; k < wlen; k++) {
            uint32_t cp = w[k];
            if (is_uthmani_ignorable_mark(cp)) continue;
            if (cp == 0x0640u) continue; /* Tatweel / kashida carrier */

            /* Uthmani small-high-khah sukun -> standard Imla'i sukun */
            if (cp == 0x06E1u) { out[m++] = 0x0652u; continue; }
            /* Alef Wasla -> standard Alef */
            if (cp == 0x0671u) { out[m++] = 0x0627u; continue; }
            /* Persian/Uthmani variants -> standard Arabic */
            if (cp == 0x06A9u) { out[m++] = 0x0643u; continue; }
            if (cp == 0x06C0u || cp == 0x06C1u) { out[m++] = 0x0647u; continue; }
            if (cp == 0x06C3u) { out[m++] = 0x0629u; continue; }
            if (cp == 0x06CCu) {
                /* Farsi/dotless yeh: if followed by U+0670 -> Alef Maksura, else Yeh */
                const bool next_dagger = (k + 1u < wlen && w[k + 1u] == 0x0670u);
                out[m++] = next_dagger ? 0x0649u : 0x064Au;
                continue;
            }
            if (cp == 0x0656u) { out[m++] = 0x0650u; continue; } /* subscript alef -> kasra */
            if (cp == 0x0657u) { out[m++] = 0x064Fu; continue; } /* inverted damma -> damma */

            /* Combining Maddah / Hamza above / Hamza below composition onto previous carrier */
            if (cp == 0x0653u && m > 0u && out[m - 1u] == 0x0627u) {
                out[m - 1u] = 0x0622u; /* ا + ٓ -> آ */
                continue;
            }
            if (cp == 0x0654u && m > 0u) {
                if (out[m - 1u] == 0x0627u) { out[m - 1u] = 0x0623u; continue; }
                if (out[m - 1u] == 0x0648u) { out[m - 1u] = 0x0624u; continue; }
                if (out[m - 1u] == 0x0649u || out[m - 1u] == 0x064Au) { out[m - 1u] = 0x0626u; continue; }
            }
            if (cp == 0x0655u && m > 0u && out[m - 1u] == 0x0627u) {
                out[m - 1u] = 0x0625u; /* ا + ٕ -> إ */
                continue;
            }

            /* Superscript Dagger Alef (U+0670) context-aware Imla'i resolution */
            if (cp == 0x0670u) {
                /* Find most recent base letter before diacritics in out[] */
                size_t pb = m;
                while (pb > 0u && is_arabic_diacritic_cp(out[pb - 1u])) pb--;
                const uint32_t prev_base = (pb > 0u) ? out[pb - 1u] : 0u;

                /* Find next base letter in w[] */
                size_t nb = k + 1u;
                while (nb < wlen && (is_arabic_diacritic_cp(w[nb]) || w[nb] == 0x0640u ||
                                     is_uthmani_ignorable_mark(w[nb]))) {
                    nb++;
                }
                const uint32_t next_base = (nb < wlen) ? w[nb] : 0u;

                if (prev_base == 0x0649u || prev_base == 0x0627u) {
                    /* مُوسَىٰ -> مُوسَى : keep Alef Maksura / Alef, drop dagger alef */
                    continue;
                }
                if (prev_base == 0x0648u && (next_base == 0x0629u || next_base == 0x062Au)) {
                    /* صَلَوٰة -> صَلَاة : replace carrier Waw with Alef */
                    out[pb - 1u] = 0x0627u;
                    continue;
                }
                if (keep_defective) {
                    /* Defective-alef modern Imla'i word (الرحمن, هذا, ذلك, الله, etc.): drop dagger alef */
                    continue;
                }
                /* General Uthmani dagger alef (العـٰلمين -> العالمين, كتـٰب -> كتاب, مـٰلك -> مالك) */
                out[m++] = 0x0627u;
                continue;
            }

            out[m++] = cp;
        }
    }

    /* Trim leading/trailing ASCII spaces */
    size_t s0 = 0u;
    while (s0 < m && out[s0] == ' ') s0++;
    while (m > s0 && out[m - 1u] == ' ') m--;

    char *res = cps_to_utf8(out + s0, m - s0);
    free(out);
    free(cps);
    return res;
}

/* =========================================================================
 * 3-Margin Crop Consensus & Isolated Dash Helpers (waraqa#21-#24)
 * ========================================================================= */

static bool is_dash_or_rule_cp(uint32_t cp) {
    return cp == '-' || cp == '_' || cp == '=' ||
           cp == 0x0640u || cp == 0x2212u ||
           (cp >= 0x2010u && cp <= 0x2015u);
}

bool q4_ocr_is_isolated_dash(const char *utf8) {
    if (!utf8 || !utf8[0]) return false;
    size_t n = 0u;
    uint32_t *cps = utf8_to_cps(utf8, &n);
    if (!cps) return false;
    uint32_t n_dash = 0u;
    bool ok = true;
    for (size_t i = 0u; i < n; i++) {
        const uint32_t cp = cps[i];
        if (cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n') continue;
        if (is_dash_or_rule_cp(cp)) {
            n_dash++;
        } else {
            ok = false;
            break;
        }
    }
    free(cps);
    return ok && (n_dash >= 1u && n_dash <= 4u);
}

bool q4_ocr_text_needs_margin_reread(const char *utf8, float conf) {
    if (!utf8 || !utf8[0]) return false;
    if (q4_ocr_is_isolated_dash(utf8)) return true;

    size_t n = 0u;
    uint32_t *cps = utf8_to_cps(utf8, &n);
    if (!cps) return false;
    bool has_digit = false;
    bool has_sep_or_dash = false;
    uint32_t n_nonws = 0u;
    uint32_t n_letters = 0u;
    for (size_t i = 0u; i < n; i++) {
        const uint32_t cp = cps[i];
        if (cp == ' ' || cp == '\t') continue;
        n_nonws++;
        if ((cp >= '0' && cp <= '9') || (cp >= 0x0660u && cp <= 0x0669u)) {
            has_digit = true;
        } else if (cp == 0x066Bu || cp == 0x066Cu || cp == 0x060Cu ||
                   cp == '.' || cp == ',' || is_dash_or_rule_cp(cp)) {
            has_sep_or_dash = true;
        } else if ((cp >= 0x0621u && cp <= 0x064Au) ||
                   (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) {
            n_letters++;
        }
    }
    free(cps);

    /* Short numeric/decimal cells are sensitive to crop margin clipping of U+066B */
    if (has_digit && n_nonws <= 18u && n_letters <= 6u && (has_sep_or_dash || conf < 0.96f)) {
        return true;
    }
    /* Borderline short crops (never trigger on low-conf <0.72 upside-down garbage) */
    if (conf >= 0.72f && conf < 0.88f && n_nonws <= 18u) {
        return true;
    }
    return false;
}

static bool has_arabic_decimal_cp(const char *utf8) {
    if (!utf8 || utf8[0] == '\0') return false;
    const size_t len = strlen(utf8);
    for (size_t i = 0u; i + 1u < len; i++) {
        if ((uint8_t)utf8[i] == 0xD9u && (uint8_t)utf8[i + 1u] == 0xABu) return true; /* U+066B */
    }
    return false;
}

static bool has_any_decimal_sep(const char *utf8) {
    if (!utf8 || utf8[0] == '\0') return false;
    const size_t len = strlen(utf8);
    for (size_t i = 0u; i < len; i++) {
        const uint8_t b0 = (uint8_t)utf8[i];
        if (b0 == '.' || b0 == ',') return true;
        if (i + 1u < len) {
            const uint8_t b1 = (uint8_t)utf8[i + 1u];
            if (b0 == 0xD9u && b1 == 0xABu) return true; /* U+066B */
            if (b0 == 0xD8u && b1 == 0x8Cu) return true; /* U+060C */
        }
    }
    return false;
}

static void extract_digits_only(const char *utf8, char *out, size_t cap) {
    size_t pos = 0u;
    if (cap == 0u) return;
    if (!utf8 || utf8[0] == '\0') { out[0] = '\0'; return; }
    const size_t len = strlen(utf8);
    for (size_t i = 0u; i < len && pos + 1u < cap; ) {
        const uint8_t b0 = (uint8_t)utf8[i];
        if (b0 >= '0' && b0 <= '9') {
            out[pos++] = (char)b0;
            i++;
        } else if (b0 == 0xD9u && i + 1u < len &&
                   (uint8_t)utf8[i + 1u] >= 0xA0u && (uint8_t)utf8[i + 1u] <= 0xA9u) {
            out[pos++] = (char)('0' + ((uint8_t)utf8[i + 1u] - 0xA0u));
            i += 2u;
        } else {
            i++;
        }
    }
    out[pos] = '\0';
}

int q4_ocr_select_3margin_consensus(const char *texts[3],
                                    const float confs[3],
                                    int *out_best_idx,
                                    bool *out_drop_dash) {
    if (out_best_idx)  *out_best_idx  = 0;
    if (out_drop_dash) *out_drop_dash = false;
    if (!texts || !confs || !out_best_idx || !out_drop_dash) return Q4_OCR_ERR_ARG;

    const char *t[3] = {
        texts[0] ? texts[0] : "",
        texts[1] ? texts[1] : "",
        texts[2] ? texts[2] : ""
    };

    /* 1. Count exact text agreement & decimal separator presence */
    int votes[3] = { 0, 0, 0 };
    uint32_t n_dash = 0u;
    uint32_t n_dec_any = 0u;
    int best_u066b = -1;
    char digs[3][32];
    for (int i = 0; i < 3; i++) {
        extract_digits_only(t[i], digs[i], sizeof(digs[i]));
        if (q4_ocr_is_isolated_dash(t[i])) n_dash++;
        if (has_any_decimal_sep(t[i])) n_dec_any++;
        if (has_arabic_decimal_cp(t[i])) {
            if (best_u066b < 0 || confs[i] > confs[best_u066b]) best_u066b = i;
        }
        for (int j = 0; j < 3; j++) {
            if (t[i][0] != '\0' && strcmp(t[i], t[j]) == 0) votes[i]++;
        }
    }

    /* 2. Arabic decimal separator (U+066B) protection when >=2 margins see a decimal
     *    separator on identical digit payloads (e.g. tight clipped to ١٢٥٠, std/loose read ١٢٫٥٠). */
    int best_idx = -1;
    if (best_u066b >= 0 && n_dec_any >= 2u && digs[best_u066b][0] != '\0') {
        uint32_t same_dig_dec = 0u;
        for (int i = 0; i < 3; i++) {
            if (has_any_decimal_sep(t[i]) && strcmp(digs[i], digs[best_u066b]) == 0) {
                same_dig_dec++;
            }
        }
        if (same_dig_dec >= 2u && confs[best_u066b] >= 0.72f) {
            best_idx = best_u066b;
        }
    }

    /* 3. Exact 2-of-3 or 3-of-3 text majority */
    if (best_idx < 0) {
        for (int i = 0; i < 3; i++) {
            if (votes[i] >= 2 && t[i][0] != '\0') {
                if (best_idx < 0 || confs[i] > confs[best_idx]) best_idx = i;
            }
        }
    }

    /* 4. No strict majority: prefer highest-confidence non-dash non-empty candidate */
    if (best_idx < 0) {
        for (int i = 0; i < 3; i++) {
            if (t[i][0] == '\0' || q4_ocr_is_isolated_dash(t[i])) continue;
            if (best_idx < 0 || confs[i] > confs[best_idx]) best_idx = i;
        }
    }
    if (best_idx < 0) {
        best_idx = 0;
        for (int i = 1; i < 3; i++) {
            if (confs[i] > confs[best_idx]) best_idx = i;
        }
    }

    /* 5. Isolated-dash filter: suppress phantom horizontal rule artifacts (<2 dash votes
     *    or low mean confidence < 0.75), while preserving real high-conf table dashes! */
    if (q4_ocr_is_isolated_dash(t[best_idx])) {
        float dash_csum = 0.0f;
        for (int i = 0; i < 3; i++) {
            if (q4_ocr_is_isolated_dash(t[i])) dash_csum += confs[i];
        }
        const float dash_mean = n_dash ? (dash_csum / (float)n_dash) : 0.0f;
        if (n_dash < 2u || dash_mean < 0.75f) {
            /* Fall back to strong non-dash candidate if available, else drop phantom dash */
            int alt = -1;
            for (int i = 0; i < 3; i++) {
                if (t[i][0] != '\0' && !q4_ocr_is_isolated_dash(t[i]) && confs[i] >= 0.65f) {
                    if (alt < 0 || confs[i] > confs[alt]) alt = i;
                }
            }
            if (alt >= 0) {
                best_idx = alt;
                *out_drop_dash = false;
            } else {
                *out_drop_dash = true;
            }
        }
    }

    *out_best_idx = best_idx;
    return Q4_OCR_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
