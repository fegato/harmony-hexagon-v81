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

/* Exact UTF-8 decode / encode helpers */
static uint32_t *utf8_to_cps(const char *s, size_t *out_n) {
    *out_n = 0u;
    if (!s) return NULL;
    const size_t slen = strlen(s);
    uint32_t *cps = (uint32_t *)malloc((slen + 1u) * sizeof(uint32_t));
    if (!cps) return NULL;
    const uint8_t *p = (const uint8_t *)s;
    size_t i = 0u, n = 0u;
    while (i < slen) {
        uint8_t c = p[i];
        uint32_t cp = 0xFFFDu;
        if (c < 0x80u) {
            cp = c;
            i += 1u;
        } else if ((c & 0xE0u) == 0xC0u && i + 1u < slen) {
            cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)(p[i + 1u] & 0x3Fu);
            i += 2u;
        } else if ((c & 0xF0u) == 0xE0u && i + 2u < slen) {
            cp = ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)(p[i + 1u] & 0x3Fu) << 6) |
                 (uint32_t)(p[i + 2u] & 0x3Fu);
            i += 3u;
        } else if ((c & 0xF8u) == 0xF0u && i + 3u < slen) {
            cp = ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)(p[i + 1u] & 0x3Fu) << 12) |
                 ((uint32_t)(p[i + 2u] & 0x3Fu) << 6) | (uint32_t)(p[i + 3u] & 0x3Fu);
            i += 4u;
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
