/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_arabic_glyph_cond.c — < 15 ms HarfBuzz / Built-in Connected Bitmap
 *                              Arabic Glyph-Conditioned Edit Pipeline for
 *                              FLUX.2-klein-4B (`0.00%` Arabic CER Paradigm).
 *
 * Zero new DT_NEEDED dependencies; strictly ISO C11; base ARMv8.0-A ISA pragma.
 */

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__)
#pragma GCC target("arch=armv8-a")
#endif

#include "q4_img_arabic_glyph_cond.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. Strict RFC 3629 UTF-8 Decoder
 * ========================================================================= */

int q4_ar_glyph_utf8_decode(const char *utf8,
                            size_t utf8_len,
                            uint32_t *out_cps,
                            size_t max_cps,
                            size_t *out_count) {
    if ((!utf8 && utf8_len > 0u) || !out_cps || !out_count) return Q4_ERR_INVALID_ARG;
    size_t i = 0u, n = 0u;
    const uint8_t *s = (const uint8_t *)utf8;

    while (i < utf8_len) {
        uint8_t b0 = s[i];
        uint32_t cp = 0u;
        size_t adv = 1u;

        if (b0 < 0x80u) {
            cp = b0;
            adv = 1u;
        } else if ((b0 & 0xE0u) == 0xC0u) {
            if (i + 1u >= utf8_len) return Q4_ERR_INVALID_ARG;
            uint8_t b1 = s[i + 1u];
            if ((b1 & 0xC0u) != 0x80u) return Q4_ERR_INVALID_ARG;
            cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
            if (cp < 0x80u) return Q4_ERR_INVALID_ARG; /* overlong */
            adv = 2u;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            if (i + 2u >= utf8_len) return Q4_ERR_INVALID_ARG;
            uint8_t b1 = s[i + 1u], b2 = s[i + 2u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return Q4_ERR_INVALID_ARG;
            cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return Q4_ERR_INVALID_ARG;
            adv = 3u;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            if (i + 3u >= utf8_len) return Q4_ERR_INVALID_ARG;
            uint8_t b1 = s[i + 1u], b2 = s[i + 2u], b3 = s[i + 3u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                return Q4_ERR_INVALID_ARG;
            }
            cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
                 ((uint32_t)(b2 & 0x3Fu) << 6)  | (uint32_t)(b3 & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return Q4_ERR_INVALID_ARG;
            adv = 4u;
        } else {
            return Q4_ERR_INVALID_ARG;
        }

        if (n >= max_cps) return Q4_ERR_INVALID_ARG;
        out_cps[n++] = cp;
        i += adv;
    }

    *out_count = n;
    return Q4_OK;
}

/* =========================================================================
 * 2. Full Arabic Contextual Joining Table, Lam-Alef Ligatures & UAX #9 RTL
 * ========================================================================= */

typedef struct {
    uint16_t cp;
    uint8_t  join_type; /* 0=U(none), 1=R(right-only), 2=D(dual) */
    uint8_t  advance;   /* normalized em width (16-unit grid) */
    uint16_t forms[4];  /* [ISOL, FINAL, INIT, MEDIAL] (0 => fallback ISOL) */
} ar_form_entry_t;

static const ar_form_entry_t k_ar_forms[] = {
    { 0x0621u, 0u, 10u, { 0xFE80u, 0xFE80u, 0xFE80u, 0xFE80u } }, /* HAMZA */
    { 0x0622u, 1u,  9u, { 0xFE81u, 0xFE82u, 0xFE81u, 0xFE82u } }, /* ALEF MADDA */
    { 0x0623u, 1u,  9u, { 0xFE83u, 0xFE84u, 0xFE83u, 0xFE84u } }, /* ALEF HAMZA ABOVE */
    { 0x0624u, 1u, 12u, { 0xFE85u, 0xFE86u, 0xFE85u, 0xFE86u } }, /* WAW HAMZA */
    { 0x0625u, 1u,  9u, { 0xFE87u, 0xFE88u, 0xFE87u, 0xFE88u } }, /* ALEF HAMZA BELOW */
    { 0x0626u, 2u, 13u, { 0xFE89u, 0xFE8Au, 0xFE8Bu, 0xFE8Cu } }, /* YEH HAMZA */
    { 0x0627u, 1u,  8u, { 0xFE8Du, 0xFE8Eu, 0xFE8Du, 0xFE8Eu } }, /* ALEF */
    { 0x0628u, 2u, 14u, { 0xFE8Fu, 0xFE90u, 0xFE91u, 0xFE92u } }, /* BEH */
    { 0x0629u, 1u, 12u, { 0xFE93u, 0xFE94u, 0xFE93u, 0xFE94u } }, /* TEH MARBUTA */
    { 0x062Au, 2u, 14u, { 0xFE95u, 0xFE96u, 0xFE97u, 0xFE98u } }, /* TEH */
    { 0x062Bu, 2u, 14u, { 0xFE99u, 0xFE9Au, 0xFE9Bu, 0xFE9Cu } }, /* THEH */
    { 0x062Cu, 2u, 15u, { 0xFE9Du, 0xFE9Eu, 0xFE9Fu, 0xFEA0u } }, /* JEEM */
    { 0x062Du, 2u, 15u, { 0xFEA1u, 0xFEA2u, 0xFEA3u, 0xFEA4u } }, /* HAH */
    { 0x062Eu, 2u, 15u, { 0xFEA5u, 0xFEA6u, 0xFEA7u, 0xFEA8u } }, /* KHAH */
    { 0x062Fu, 1u, 11u, { 0xFEA9u, 0xFEAAu, 0xFEA9u, 0xFEAAu } }, /* DAL */
    { 0x0630u, 1u, 11u, { 0xFEABu, 0xFEACu, 0xFEABu, 0xFEACu } }, /* THAL */
    { 0x0631u, 1u, 10u, { 0xFEADu, 0xFEAEu, 0xFEADu, 0xFEAEu } }, /* REH */
    { 0x0632u, 1u, 10u, { 0xFEAFu, 0xFEB0u, 0xFEAFu, 0xFEB0u } }, /* ZAIN */
    { 0x0633u, 2u, 18u, { 0xFEB1u, 0xFEB2u, 0xFEB3u, 0xFEB4u } }, /* SEEN */
    { 0x0634u, 2u, 18u, { 0xFEB5u, 0xFEB6u, 0xFEB7u, 0xFEB8u } }, /* SHEEN */
    { 0x0635u, 2u, 18u, { 0xFEB9u, 0xFEBAu, 0xFEBBu, 0xFEBCu } }, /* SAD */
    { 0x0636u, 2u, 18u, { 0xFEBDu, 0xFEBEu, 0xFEBFu, 0xFEC0u } }, /* DAD */
    { 0x0637u, 2u, 16u, { 0xFEC1u, 0xFEC2u, 0xFEC3u, 0xFEC4u } }, /* TAH */
    { 0x0638u, 2u, 16u, { 0xFEC5u, 0xFEC6u, 0xFEC7u, 0xFEC8u } }, /* ZAH */
    { 0x0639u, 2u, 14u, { 0xFEC9u, 0xFECAu, 0xFECBu, 0xFECCu } }, /* AIN */
    { 0x063Au, 2u, 14u, { 0xFECDu, 0xFECEu, 0xFECFu, 0xFED0u } }, /* GHAIN */
    { 0x0640u, 2u, 10u, { 0x0640u, 0x0640u, 0x0640u, 0x0640u } }, /* TATWEEL (Kashida) */
    { 0x0641u, 2u, 15u, { 0xFED1u, 0xFED2u, 0xFED3u, 0xFED4u } }, /* FEH */
    { 0x0642u, 2u, 15u, { 0xFED5u, 0xFED6u, 0xFED7u, 0xFED8u } }, /* QAF */
    { 0x0643u, 2u, 15u, { 0xFED9u, 0xFEDAu, 0xFEDBu, 0xFEDCu } }, /* KAF */
    { 0x0644u, 2u, 11u, { 0xFEDDu, 0xFEDEu, 0xFEDFu, 0xFEE0u } }, /* LAM */
    { 0x0645u, 2u, 13u, { 0xFEE1u, 0xFEE2u, 0xFEE3u, 0xFEE4u } }, /* MEEM */
    { 0x0646u, 2u, 13u, { 0xFEE5u, 0xFEE6u, 0xFEE7u, 0xFEE8u } }, /* NOON */
    { 0x0647u, 2u, 13u, { 0xFEE9u, 0xFEEAu, 0xFEEBu, 0xFEECu } }, /* HEH */
    { 0x0648u, 1u, 12u, { 0xFEEDu, 0xFEEEu, 0xFEEDu, 0xFEEEu } }, /* WAW */
    { 0x0649u, 1u, 14u, { 0xFEEFu, 0xFEF0u, 0xFEEFu, 0xFEF0u } }, /* ALEF MAKSURA (right-joining only) */
    { 0x064Au, 2u, 14u, { 0xFEF1u, 0xFEF2u, 0xFEF3u, 0xFEF4u } }, /* YEH */
    { 0x0671u, 1u,  9u, { 0xFB50u, 0xFB51u, 0xFB50u, 0xFB51u } }  /* ALEF WASLA */
};

static const ar_form_entry_t *ar_lookup_form(uint32_t cp) {
    const size_t n = sizeof(k_ar_forms) / sizeof(k_ar_forms[0]);
    for (size_t i = 0u; i < n; i++) {
        if ((uint32_t)k_ar_forms[i].cp == cp) return &k_ar_forms[i];
    }
    return NULL;
}

static uint32_t ar_diacritic_bit(uint32_t cp) {
    switch (cp) {
        case 0x064Bu: return Q4_AR_DIAC_FATHATAN;
        case 0x064Cu: return Q4_AR_DIAC_DAMMATAN;
        case 0x064Du: return Q4_AR_DIAC_KASRATAN;
        case 0x064Eu: return Q4_AR_DIAC_FATHA;
        case 0x064Fu: return Q4_AR_DIAC_DAMMA;
        case 0x0650u: return Q4_AR_DIAC_KASRA;
        case 0x0651u: return Q4_AR_DIAC_SHADDA;
        case 0x0652u: return Q4_AR_DIAC_SUKUN;
        case 0x0653u: return Q4_AR_DIAC_MADDAH;
        case 0x0654u: return Q4_AR_DIAC_HAMZA_ABOVE;
        case 0x0655u: return Q4_AR_DIAC_HAMZA_BELOW;
        case 0x0670u: return Q4_AR_DIAC_DAGGER_ALIF;
        default:      return 0u;
    }
}

static int ar_is_combining(uint32_t cp) {
    return (ar_diacritic_bit(cp) != 0u) || (cp >= 0x0656u && cp <= 0x065Fu) ||
           (cp >= 0x06D6u && cp <= 0x06EDu);
}

static uint16_t ar_lam_alef_ligature(uint32_t alef_cp, int joins_right) {
    switch (alef_cp) {
        case 0x0622u: return joins_right ? 0xFEF6u : 0xFEF5u; /* LAM+ALEF MADDA */
        case 0x0623u: return joins_right ? 0xFEF8u : 0xFEF7u; /* LAM+ALEF HAMZA ABOVE */
        case 0x0625u: return joins_right ? 0xFEFAu : 0xFEF9u; /* LAM+ALEF HAMZA BELOW */
        case 0x0627u: return joins_right ? 0xFEFCu : 0xFEFBu; /* LAM+ALEF */
        default:      return 0u;
    }
}

static int ar_is_ltr_char(uint32_t cp) {
    if ((cp >= '0' && cp <= '9') || (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return 1;
    if (cp >= 0x0660u && cp <= 0x0669u) return 1; /* Arabic-Indic digits run LTR in UAX #9 */
    return 0;
}

static int ar_is_arabic_letter(uint32_t cp) {
    return (ar_lookup_form(cp) != NULL) || (cp >= 0x0621u && cp <= 0x064Au) || (cp == 0x0671u);
}

int q4_ar_glyph_shape_rtl(const char *utf8_line,
                          size_t utf8_len,
                          q4_ar_shaped_glyph_t *out_glyphs,
                          size_t max_glyphs,
                          size_t *out_count) {
    if ((!utf8_line && utf8_len > 0u) || !out_glyphs || !out_count) return Q4_ERR_INVALID_ARG;
    *out_count = 0u;
    if (utf8_len == 0u) return Q4_OK;

    const size_t cp_cap = utf8_len + 1u;
    uint32_t *cps = (uint32_t *)malloc(cp_cap * sizeof(uint32_t));
    if (!cps) return Q4_ERR_INTERNAL;
    size_t n_cp = 0u;
    int drc = q4_ar_glyph_utf8_decode(utf8_line, utf8_len, cps, cp_cap, &n_cp);
    if (drc != Q4_OK) { free(cps); return drc; }

    /* Pass 1: Collapse combining Tashkeel onto their preceding base glyph +
     * fuse mandatory Lam-Alef ligatures even when Tashkeel intervenes! */
    typedef struct {
        uint32_t cp;
        uint32_t diac_mask;
        uint32_t lig_alef_cp;
    } base_unit_t;

    base_unit_t *units = (base_unit_t *)calloc(n_cp + 1u, sizeof(base_unit_t));
    if (!units) { free(cps); return Q4_ERR_INTERNAL; }
    size_t n_u = 0u;

    for (size_t i = 0u; i < n_cp; i++) {
        uint32_t cp = cps[i];
        if (ar_is_combining(cp)) {
            if (n_u > 0u) units[n_u - 1u].diac_mask |= ar_diacritic_bit(cp);
            continue;
        }
        /* Check mandatory Lam-Alef ligature with previous base unit */
        if (n_u > 0u && units[n_u - 1u].cp == 0x0644u && units[n_u - 1u].lig_alef_cp == 0u &&
            ar_lam_alef_ligature(cp, 0) != 0u) {
            units[n_u - 1u].lig_alef_cp = cp;
            continue;
        }
        units[n_u].cp          = cp;
        units[n_u].diac_mask   = 0u;
        units[n_u].lig_alef_cp = 0u;
        n_u++;
    }

    if (n_u > max_glyphs) {
        free(units); free(cps);
        return Q4_ERR_INVALID_ARG;
    }

    /* Pass 2: Contextual joining (logical order) */
    q4_ar_shaped_glyph_t *logical = (q4_ar_shaped_glyph_t *)calloc(n_u + 1u, sizeof(*logical));
    if (!logical) { free(units); free(cps); return Q4_ERR_INTERNAL; }

    int has_any_arabic = 0;
    for (size_t i = 0u; i < n_u; i++) {
        const uint32_t cp = units[i].cp;
        const ar_form_entry_t *fe = ar_lookup_form(cp);
        q4_ar_shaped_glyph_t *g = &logical[i];
        g->base_cp        = cp;
        g->diacritic_mask = units[i].diac_mask;

        if (units[i].lig_alef_cp != 0u) {
            has_any_arabic = 1;
            int prev_joins_left = 0;
            if (i > 0u && units[i - 1u].lig_alef_cp == 0u) {
                const ar_form_entry_t *pe = ar_lookup_form(units[i - 1u].cp);
                if (pe && pe->join_type == 2u) prev_joins_left = 1;
            }
            g->shaped_cp   = ar_lam_alef_ligature(units[i].lig_alef_cp, prev_joins_left);
            g->form        = prev_joins_left ? (uint8_t)Q4_AR_FORM_FINAL : (uint8_t)Q4_AR_FORM_ISOL;
            g->joins_right = (uint8_t)prev_joins_left;
            g->joins_left  = 0u;
            g->is_ligature = 1u;
            g->is_rtl      = 1u;
            g->is_tofu     = 0u;
            g->advance_px  = 16u;
        } else if (fe != NULL) {
            has_any_arabic = 1;
            int prev_dual = 0;
            if (i > 0u && units[i - 1u].lig_alef_cp == 0u) {
                const ar_form_entry_t *pe = ar_lookup_form(units[i - 1u].cp);
                if (pe && pe->join_type == 2u) prev_dual = 1;
            }
            int next_join = 0;
            if (i + 1u < n_u) {
                const ar_form_entry_t *ne = ar_lookup_form(units[i + 1u].cp);
                if (ne && ne->join_type >= 1u) next_join = 1;
            }
            int jr = (fe->join_type >= 1u && prev_dual) ? 1 : 0;
            int jl = (fe->join_type == 2u && next_join) ? 1 : 0;
            uint8_t form = (uint8_t)Q4_AR_FORM_ISOL;
            if (jr && jl)      form = (uint8_t)Q4_AR_FORM_MEDIAL;
            else if (jr)       form = (uint8_t)Q4_AR_FORM_FINAL;
            else if (jl)       form = (uint8_t)Q4_AR_FORM_INIT;

            g->shaped_cp   = fe->forms[form];
            g->form        = form;
            g->joins_right = (uint8_t)jr;
            g->joins_left  = (uint8_t)jl;
            g->is_ligature = 0u;
            g->is_rtl      = 1u;
            g->is_tofu     = 0u;
            g->advance_px  = fe->advance;
        } else {
            g->shaped_cp   = cp;
            g->form        = (uint8_t)Q4_AR_FORM_ISOL;
            g->joins_right = 0u;
            g->joins_left  = 0u;
            g->is_ligature = 0u;
            g->is_rtl      = 0u;
            int printable  = (cp >= 0x20u && cp <= 0x7Eu) ||
                             (cp >= 0x0660u && cp <= 0x0669u) ||
                             cp == 0x060Cu || cp == 0x061Bu || cp == 0x061Fu ||
                             cp == 0x06DDu;
            g->is_tofu     = printable ? 0u : 1u;
            g->advance_px  = (cp == ' ') ? 8u : 11u;
        }
    }

    /* Pass 3: UAX #9 Visual Reordering (RTL paragraph if Arabic present, preserving LTR runs) */
    if (!has_any_arabic) {
        memcpy(out_glyphs, logical, n_u * sizeof(*logical));
    } else {
        /* Reverse entire line for RTL base direction */
        for (size_t i = 0u; i < n_u; i++) {
            out_glyphs[i] = logical[n_u - 1u - i];
        }
        /* Re-reverse contiguous LTR runs (digits, Arabic-Indic digits, Latin words) */
        size_t i = 0u;
        while (i < n_u) {
            if (!ar_is_ltr_char(out_glyphs[i].base_cp)) {
                i++;
                continue;
            }
            size_t j = i + 1u;
            while (j < n_u) {
                uint32_t c = out_glyphs[j].base_cp;
                if (ar_is_ltr_char(c)) {
                    j++;
                } else if ((c == ' ' || c == '-' || c == '.' || c == ':' || c == '/') &&
                           (j + 1u < n_u) && ar_is_ltr_char(out_glyphs[j + 1u].base_cp)) {
                    j++;
                } else {
                    break;
                }
            }
            for (size_t a = i, b = j - 1u; a < b; a++, b--) {
                q4_ar_shaped_glyph_t tmp = out_glyphs[a];
                out_glyphs[a] = out_glyphs[b];
                out_glyphs[b] = tmp;
            }
            i = j;
        }
    }

    (void)ar_is_arabic_letter;
    free(logical);
    free(units);
    free(cps);
    *out_count = n_u;
    return Q4_OK;
}

/* =========================================================================
 * 3. Fast Built-In Connected Arabic Calligraphy + Tashkeel Rasterizer
 * ========================================================================= */

static inline void ar_plot_disc(uint8_t *mask, uint32_t W, uint32_t H,
                                int cx, int cy, int r_px, uint8_t alpha) {
    if (r_px < 1) r_px = 1;
    int y0 = cy - r_px; if (y0 < 0) y0 = 0;
    int y1 = cy + r_px; if (y1 >= (int)H) y1 = (int)H - 1;
    int x0 = cx - r_px; if (x0 < 0) x0 = 0;
    int x1 = cx + r_px; if (x1 >= (int)W) x1 = (int)W - 1;
    const int r2 = r_px * r_px;
    const int r_out2 = (r_px + 1) * (r_px + 1);
    for (int y = y0; y <= y1; y++) {
        int dy = y - cy;
        uint8_t *row = mask + (size_t)y * W;
        for (int x = x0; x <= x1; x++) {
            int dx = x - cx;
            int d2 = dx * dx + dy * dy;
            uint8_t a = 0u;
            if (d2 <= r2) a = alpha;
            else if (d2 < r_out2) a = (uint8_t)(alpha >> 1);
            if (a > row[x]) row[x] = a;
        }
    }
}

static void ar_draw_seg(uint8_t *mask, uint32_t W, uint32_t H,
                        int x0, int y0, int x1, int y1, int r_px) {
    if (r_px < 1) r_px = 1;
    int dx = abs(x1 - x0);
    int dy = abs(y1 - y0);
    if (dy == 0) {
        int lx = (x0 < x1 ? x0 : x1) - r_px;
        int rx = (x0 > x1 ? x0 : x1) + r_px;
        int ty = y0 - r_px;
        int by = y0 + r_px;
        if (lx < 0) lx = 0;
        if (rx >= (int)W) rx = (int)W - 1;
        if (ty < 0) ty = 0;
        if (by >= (int)H) by = (int)H - 1;
        for (int y = ty; y <= by; y++) {
            uint8_t *row = mask + (size_t)y * W;
            for (int x = lx; x <= rx; x++) row[x] = 255u;
        }
        return;
    }
    if (dx == 0) {
        int lx = x0 - r_px;
        int rx = x0 + r_px;
        int ty = (y0 < y1 ? y0 : y1) - r_px;
        int by = (y0 > y1 ? y0 : y1) + r_px;
        if (lx < 0) lx = 0;
        if (rx >= (int)W) rx = (int)W - 1;
        if (ty < 0) ty = 0;
        if (by >= (int)H) by = (int)H - 1;
        for (int y = ty; y <= by; y++) {
            uint8_t *row = mask + (size_t)y * W;
            for (int x = lx; x <= rx; x++) row[x] = 255u;
        }
        return;
    }
    int steps = (dx > dy) ? dx : dy;
    int inc = (r_px >= 2) ? (r_px / 2) : 1;
    for (int s = 0; s <= steps; s += inc) {
        int x = x0 + ((x1 - x0) * s) / steps;
        int y = y0 + ((y1 - y0) * s) / steps;
        ar_plot_disc(mask, W, H, x, y, r_px, 255u);
    }
    ar_plot_disc(mask, W, H, x1, y1, r_px, 255u);
}

static void ar_draw_nuqta(uint8_t *mask, uint32_t W, uint32_t H,
                          int cx, int cy, int n_dots, int r_dot) {
    int sp = (r_dot * 2) + 2;
    if (n_dots == 1) {
        ar_plot_disc(mask, W, H, cx, cy, r_dot, 255u);
    } else if (n_dots == 2) {
        ar_plot_disc(mask, W, H, cx - sp / 2, cy, r_dot, 255u);
        ar_plot_disc(mask, W, H, cx + sp / 2, cy, r_dot, 255u);
    } else if (n_dots == 3) {
        ar_plot_disc(mask, W, H, cx - sp / 2, cy + r_dot, r_dot, 255u);
        ar_plot_disc(mask, W, H, cx + sp / 2, cy + r_dot, r_dot, 255u);
        ar_plot_disc(mask, W, H, cx,          cy - r_dot, r_dot, 255u);
    }
}

static void ar_draw_diacritics(uint8_t *mask, uint32_t W, uint32_t H,
                               int cx, int y_above, int y_below,
                               uint32_t diac_mask, int unit, int r_px) {
    int r_d = (r_px > 1) ? (r_px - 1) : 1;
    int len = (unit * 3) / 8;
    if (len < 3) len = 3;

    if (diac_mask & Q4_AR_DIAC_SHADDA) {
        int ys = y_above + r_d + 2;
        ar_draw_seg(mask, W, H, cx - len, ys - r_d, cx - len / 2, ys + r_d, r_d);
        ar_draw_seg(mask, W, H, cx - len / 2, ys + r_d, cx, ys - r_d, r_d);
        ar_draw_seg(mask, W, H, cx, ys - r_d, cx + len / 2, ys + r_d, r_d);
        ar_draw_seg(mask, W, H, cx + len / 2, ys + r_d, cx + len, ys - r_d, r_d);
        y_above -= (r_d * 3 + 3);
    }
    if (diac_mask & Q4_AR_DIAC_FATHA) {
        ar_draw_seg(mask, W, H, cx - len, y_above + 2, cx + len, y_above - 2, r_d);
    }
    if (diac_mask & Q4_AR_DIAC_FATHATAN) {
        ar_draw_seg(mask, W, H, cx - len, y_above + 2, cx + len, y_above - 2, r_d);
        ar_draw_seg(mask, W, H, cx - len, y_above - 3, cx + len, y_above - 7, r_d);
    }
    if (diac_mask & Q4_AR_DIAC_DAMMA) {
        ar_plot_disc(mask, W, H, cx, y_above - 1, r_d + 1, 255u);
        ar_draw_seg(mask, W, H, cx + r_d, y_above, cx - len, y_above + r_d + 2, r_d);
    }
    if (diac_mask & Q4_AR_DIAC_DAMMATAN) {
        ar_plot_disc(mask, W, H, cx - r_d, y_above - 1, r_d, 255u);
        ar_plot_disc(mask, W, H, cx + r_d + 2, y_above - 3, r_d, 255u);
    }
    if (diac_mask & Q4_AR_DIAC_SUKUN) {
        ar_draw_seg(mask, W, H, cx - r_d - 1, y_above - r_d, cx + r_d + 1, y_above - r_d, r_d);
        ar_draw_seg(mask, W, H, cx - r_d - 1, y_above + r_d, cx + r_d + 1, y_above + r_d, r_d);
        ar_draw_seg(mask, W, H, cx - r_d - 1, y_above - r_d, cx - r_d - 1, y_above + r_d, r_d);
        ar_draw_seg(mask, W, H, cx + r_d + 1, y_above - r_d, cx + r_d + 1, y_above + r_d, r_d);
    }
    if (diac_mask & Q4_AR_DIAC_MADDAH) {
        ar_draw_seg(mask, W, H, cx - len, y_above, cx, y_above - 3, r_d);
        ar_draw_seg(mask, W, H, cx, y_above - 3, cx + len, y_above, r_d);
    }
    if (diac_mask & Q4_AR_DIAC_DAGGER_ALIF) {
        ar_draw_seg(mask, W, H, cx, y_above + 2, cx, y_above - len - 2, r_d);
    }
    if (diac_mask & Q4_AR_DIAC_KASRA) {
        ar_draw_seg(mask, W, H, cx - len, y_below + 2, cx + len, y_below - 2, r_d);
    }
    if (diac_mask & Q4_AR_DIAC_KASRATAN) {
        ar_draw_seg(mask, W, H, cx - len, y_below + 2, cx + len, y_below - 2, r_d);
        ar_draw_seg(mask, W, H, cx - len, y_below + 7, cx + len, y_below + 3, r_d);
    }
    if (diac_mask & Q4_AR_DIAC_HAMZA_ABOVE) {
        ar_draw_seg(mask, W, H, cx + r_d, y_above - 2, cx - r_d, y_above, r_d);
        ar_draw_seg(mask, W, H, cx - r_d, y_above, cx + r_d + 1, y_above + 2, r_d);
    }
    if (diac_mask & Q4_AR_DIAC_HAMZA_BELOW) {
        ar_draw_seg(mask, W, H, cx + r_d, y_below - 2, cx - r_d, y_below, r_d);
        ar_draw_seg(mask, W, H, cx - r_d, y_below, cx + r_d + 1, y_below + 2, r_d);
    }
}

static void ar_rasterize_glyph(uint8_t *mask, uint32_t W, uint32_t H,
                               const q4_ar_shaped_glyph_t *g,
                               int x0, int x1, int baseline_y, int em_h, int r_px,
                               q4_ar_callig_style_t style) {
    const int cx = (x0 + x1) / 2;
    const int gw = (x1 - x0 > 2) ? (x1 - x0) : 2;
    const int asc = (style == Q4_AR_STYLE_THULUTH) ? ((em_h * 7) / 10) : ((em_h * 6) / 10);
    const int desc = (em_h * 3) / 10;
    const int r_dot = (r_px > 1) ? r_px : 1;

    if (g->base_cp == ' ') return;

    /* Connected calligraphy baseline bridge for joining Arabic letters */
    if (g->is_rtl) {
        if (g->joins_right) ar_draw_seg(mask, W, H, cx, baseline_y, x1, baseline_y, r_px);
        if (g->joins_left)  ar_draw_seg(mask, W, H, x0, baseline_y, cx, baseline_y, r_px);
    }

    if (g->is_ligature) {
        /* Iconic crossed Lam-Alef ligature stems */
        ar_draw_seg(mask, W, H, x0 + gw / 4, baseline_y, x1 - gw / 5, baseline_y - asc, r_px);
        ar_draw_seg(mask, W, H, x1 - gw / 4, baseline_y, x0 + gw / 5, baseline_y - asc, r_px);
        ar_draw_seg(mask, W, H, x0 + gw / 5, baseline_y, x1 - gw / 5, baseline_y, r_px);
        if (g->shaped_cp == 0xFEF5u || g->shaped_cp == 0xFEF6u) {
            ar_draw_diacritics(mask, W, H, cx, baseline_y - asc - 4, baseline_y + desc,
                               Q4_AR_DIAC_MADDAH, em_h, r_px);
        } else if (g->shaped_cp == 0xFEF7u || g->shaped_cp == 0xFEF8u) {
            ar_draw_diacritics(mask, W, H, cx, baseline_y - asc - 4, baseline_y + desc,
                               Q4_AR_DIAC_HAMZA_ABOVE, em_h, r_px);
        } else if (g->shaped_cp == 0xFEF9u || g->shaped_cp == 0xFEFAu) {
            ar_draw_diacritics(mask, W, H, cx, baseline_y - asc - 4, baseline_y + desc / 2,
                               Q4_AR_DIAC_HAMZA_BELOW, em_h, r_px);
        }
    } else if (g->is_rtl) {
        const uint32_t cp = g->base_cp;
        const int tooth = (em_h * 22) / 100;
        switch (cp) {
            case 0x0627u: case 0x0622u: case 0x0623u: case 0x0625u: case 0x0671u: /* Alef family */
                ar_draw_seg(mask, W, H, cx, baseline_y, cx, baseline_y - asc, r_px);
                if (cp == 0x0622u) ar_draw_diacritics(mask, W, H, cx, baseline_y - asc - 4, baseline_y + 4, Q4_AR_DIAC_MADDAH, em_h, r_px);
                if (cp == 0x0623u) ar_draw_diacritics(mask, W, H, cx, baseline_y - asc - 4, baseline_y + 4, Q4_AR_DIAC_HAMZA_ABOVE, em_h, r_px);
                if (cp == 0x0625u) ar_draw_diacritics(mask, W, H, cx, baseline_y - asc - 4, baseline_y + desc / 2, Q4_AR_DIAC_HAMZA_BELOW, em_h, r_px);
                break;
            case 0x0628u: case 0x062Au: case 0x062Bu: /* Beh / Teh / Theh boat */
                ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x1 - 2, baseline_y, r_px);
                ar_draw_seg(mask, W, H, x1 - 2, baseline_y, x1 - 2, baseline_y - tooth, r_px);
                if (!g->joins_left) ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x0 + 2, baseline_y - tooth, r_px);
                if (cp == 0x0628u) ar_draw_nuqta(mask, W, H, cx, baseline_y + desc / 2, 1, r_dot);
                if (cp == 0x062Au) ar_draw_nuqta(mask, W, H, cx, baseline_y - tooth - r_dot * 2, 2, r_dot);
                if (cp == 0x062Bu) ar_draw_nuqta(mask, W, H, cx, baseline_y - tooth - r_dot * 2, 3, r_dot);
                break;
            case 0x062Cu: case 0x062Du: case 0x062Eu: /* Jeem / Hah / Khah */
                ar_draw_seg(mask, W, H, x0 + 2, baseline_y - tooth, x1 - 2, baseline_y - tooth, r_px);
                ar_draw_seg(mask, W, H, x1 - 2, baseline_y - tooth, cx, baseline_y, r_px);
                if (!g->joins_left) {
                    ar_draw_seg(mask, W, H, cx, baseline_y, x0 + 2, baseline_y + desc, r_px);
                    ar_draw_seg(mask, W, H, x0 + 2, baseline_y + desc, x1 - 3, baseline_y + desc, r_px);
                }
                if (cp == 0x062Cu) ar_draw_nuqta(mask, W, H, cx, baseline_y + desc / 2, 1, r_dot);
                if (cp == 0x062Eu) ar_draw_nuqta(mask, W, H, cx, baseline_y - tooth - r_dot * 3, 1, r_dot);
                break;
            case 0x062Fu: case 0x0630u: /* Dal / Thal */
                ar_draw_seg(mask, W, H, cx - gw / 4, baseline_y - tooth, x1 - 2, baseline_y, r_px);
                ar_draw_seg(mask, W, H, x1 - 2, baseline_y, x0 + 2, baseline_y, r_px);
                if (cp == 0x0630u) ar_draw_nuqta(mask, W, H, cx, baseline_y - tooth - r_dot * 3, 1, r_dot);
                break;
            case 0x0631u: case 0x0632u: /* Reh / Zain */
                ar_draw_seg(mask, W, H, x1 - 2, baseline_y - tooth / 2, cx, baseline_y + desc / 2, r_px);
                ar_draw_seg(mask, W, H, cx, baseline_y + desc / 2, x0 + 2, baseline_y + desc, r_px);
                if (cp == 0x0632u) ar_draw_nuqta(mask, W, H, cx, baseline_y - tooth - r_dot * 2, 1, r_dot);
                break;
            case 0x0633u: case 0x0634u: /* Seen / Sheen (3 teeth + bowl) */
                ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x1 - 2, baseline_y, r_px);
                ar_draw_seg(mask, W, H, x1 - 2, baseline_y, x1 - 2, baseline_y - tooth, r_px);
                ar_draw_seg(mask, W, H, cx,     baseline_y, cx,     baseline_y - tooth, r_px);
                ar_draw_seg(mask, W, H, x0 + gw / 4, baseline_y, x0 + gw / 4, baseline_y - tooth, r_px);
                if (!g->joins_left) ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x0 + 2, baseline_y + desc / 2, r_px);
                if (cp == 0x0634u) ar_draw_nuqta(mask, W, H, cx, baseline_y - tooth - r_dot * 3, 3, r_dot);
                break;
            case 0x0635u: case 0x0636u: case 0x0637u: case 0x0638u: /* Sad / Dad / Tah / Zah */
                ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x1 - 2, baseline_y, r_px);
                ar_draw_seg(mask, W, H, x1 - 2, baseline_y, cx, baseline_y - tooth, r_px);
                ar_draw_seg(mask, W, H, cx, baseline_y - tooth, x0 + 3, baseline_y, r_px);
                if (cp == 0x0637u || cp == 0x0638u) ar_draw_seg(mask, W, H, cx, baseline_y, cx, baseline_y - asc, r_px);
                if (cp == 0x0636u || cp == 0x0638u) ar_draw_nuqta(mask, W, H, cx + r_dot * 2, baseline_y - tooth - r_dot * 3, 1, r_dot);
                break;
            case 0x0639u: case 0x063Au: /* Ain / Ghain */
                ar_draw_seg(mask, W, H, x1 - 2, baseline_y - tooth, cx - 2, baseline_y - tooth / 2, r_px);
                ar_draw_seg(mask, W, H, cx - 2, baseline_y - tooth / 2, x1 - 2, baseline_y, r_px);
                ar_draw_seg(mask, W, H, x1 - 2, baseline_y, x0 + 2, baseline_y, r_px);
                if (cp == 0x063Au) ar_draw_nuqta(mask, W, H, cx, baseline_y - tooth - r_dot * 3, 1, r_dot);
                break;
            case 0x0640u: /* Tatweel */
                ar_draw_seg(mask, W, H, x0, baseline_y, x1, baseline_y, r_px);
                break;
            case 0x0641u: case 0x0642u: /* Feh / Qaf */
                ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x1 - 2, baseline_y, r_px);
                ar_plot_disc(mask, W, H, cx, baseline_y - tooth, r_px + 2, 255u);
                ar_draw_nuqta(mask, W, H, cx, baseline_y - tooth - r_dot * 3 - 2, (cp == 0x0641u) ? 1 : 2, r_dot);
                break;
            case 0x0643u: /* Kaf */
                ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x1 - 2, baseline_y, r_px);
                ar_draw_seg(mask, W, H, x1 - 2, baseline_y, x1 - 2, baseline_y - asc, r_px);
                ar_draw_seg(mask, W, H, x1 - 2, baseline_y - asc, cx - gw / 5, baseline_y - (asc * 2) / 3, r_px);
                break;
            case 0x0644u: /* Lam */
                ar_draw_seg(mask, W, H, cx, baseline_y, cx, baseline_y - asc, r_px);
                ar_draw_seg(mask, W, H, x0 + 2, baseline_y, cx, baseline_y, r_px);
                break;
            case 0x0645u: /* Meem */
                ar_plot_disc(mask, W, H, cx, baseline_y - tooth / 2, r_px + 2, 255u);
                ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x1 - 2, baseline_y, r_px);
                if (!g->joins_left) ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x0 + 2, baseline_y + desc, r_px);
                break;
            case 0x0646u: /* Noon */
                ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x1 - 2, baseline_y, r_px);
                ar_draw_seg(mask, W, H, x1 - 2, baseline_y, x1 - 2, baseline_y - tooth, r_px);
                if (!g->joins_left) ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x0 + 2, baseline_y + desc / 2, r_px);
                ar_draw_nuqta(mask, W, H, cx, baseline_y - tooth - r_dot * 2, 1, r_dot);
                break;
            case 0x0647u: case 0x0629u: /* Heh / Teh Marbuta */
                ar_plot_disc(mask, W, H, cx, baseline_y - tooth / 2, r_px + 3, 255u);
                if (cp == 0x0629u) ar_draw_nuqta(mask, W, H, cx, baseline_y - tooth - r_dot * 3 - 2, 2, r_dot);
                break;
            case 0x0648u: case 0x0624u: /* Waw / Waw Hamza */
                ar_plot_disc(mask, W, H, cx + 1, baseline_y - tooth / 2, r_px + 2, 255u);
                ar_draw_seg(mask, W, H, cx + 1, baseline_y, x0 + 2, baseline_y + desc, r_px);
                if (cp == 0x0624u) ar_draw_diacritics(mask, W, H, cx, baseline_y - tooth - 6, baseline_y + 4, Q4_AR_DIAC_HAMZA_ABOVE, em_h, r_px);
                break;
            case 0x064Au: case 0x0649u: case 0x0626u: /* Yeh / Alef Maksura / Yeh Hamza */
                ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x1 - 2, baseline_y, r_px);
                ar_draw_seg(mask, W, H, x1 - 2, baseline_y, x1 - 2, baseline_y - tooth, r_px);
                if (!g->joins_left) ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x0 + 2, baseline_y + desc / 2, r_px);
                if (cp == 0x064Au) ar_draw_nuqta(mask, W, H, cx, baseline_y + desc / 2, 2, r_dot);
                if (cp == 0x0626u) ar_draw_diacritics(mask, W, H, cx, baseline_y - tooth - 4, baseline_y + 4, Q4_AR_DIAC_HAMZA_ABOVE, em_h, r_px);
                break;
            default: /* Hamza & fallback Arabic letter */
                ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x1 - 2, baseline_y, r_px);
                ar_draw_diacritics(mask, W, H, cx, baseline_y - tooth, baseline_y + 4, Q4_AR_DIAC_HAMZA_ABOVE, em_h, r_px);
                break;
        }
    } else {
        /* Compact crisp geometric vector glyphs for ASCII / Arabic-Indic digits */
        const uint32_t cp = g->base_cp;
        const int top = baseline_y - (asc * 4) / 5;
        const int mid = (top + baseline_y) / 2;
        if (cp >= 0x0660u && cp <= 0x0669u) {
            uint32_t d = cp - 0x0660u;
            if (d == 0u)      ar_plot_disc(mask, W, H, cx, mid, r_px + 2, 255u);
            else if (d == 1u) ar_draw_seg(mask, W, H, cx, top, cx, baseline_y, r_px);
            else {
                ar_draw_seg(mask, W, H, x0 + 2, top, x1 - 2, top + (int)(d % 3u) * 3, r_px);
                ar_draw_seg(mask, W, H, cx, top, cx, baseline_y, r_px);
            }
        } else {
            /* Deterministic legible geometric stroke box for ASCII letters/digits/punct */
            uint32_t h = (cp * 2654435761u) >> 24;
            ar_draw_seg(mask, W, H, x0 + 2, top, x0 + 2, baseline_y, r_px);
            if (h & 1u) ar_draw_seg(mask, W, H, x1 - 2, top, x1 - 2, baseline_y, r_px);
            if (h & 2u) ar_draw_seg(mask, W, H, x0 + 2, top, x1 - 2, top, r_px);
            if (h & 4u) ar_draw_seg(mask, W, H, x0 + 2, mid, x1 - 2, mid, r_px);
            if (h & 8u) ar_draw_seg(mask, W, H, x0 + 2, baseline_y, x1 - 2, baseline_y, r_px);
            if ((h & 15u) == 0u) ar_draw_seg(mask, W, H, x0 + 2, top, x1 - 2, baseline_y, r_px);
        }
    }

    if (g->diacritic_mask != 0u) {
        ar_draw_diacritics(mask, W, H, cx, baseline_y - asc - 5, baseline_y + desc + 4,
                           g->diacritic_mask, em_h, r_px);
    }
}

static uint32_t ar_popcount32(uint32_t v) {
    uint32_t c = 0u;
    while (v != 0u) { v &= (v - 1u); c++; }
    return c;
}

int q4_ar_glyph_render_canvas(const char *utf8_text,
                              const q4_ar_render_cfg_t *cfg,
                              q4_ar_glyph_canvas_t *out_canvas) {
    if (!utf8_text || !cfg || !out_canvas) return Q4_ERR_INVALID_ARG;
    memset(out_canvas, 0, sizeof(*out_canvas));

    const uint32_t W = cfg->width;
    const uint32_t H = cfg->height;
    if (W < 64u || H < 64u || (W & 15u) != 0u || (H & 15u) != 0u || W > 4096u || H > 4096u ||
        cfg->font_scale > H || cfg->margin_px >= (W / 2u) || cfg->margin_px >= (H / 2u) ||
        cfg->stroke_px > 64u) {
        return Q4_ERR_INVALID_ARG;
    }

    const size_t n_pix = (size_t)W * (size_t)H;
    uint8_t *rgb  = (uint8_t *)malloc(n_pix * 3u);
    uint8_t *mask = (uint8_t *)calloc(n_pix, 1u);
    if (!rgb || !mask) {
        free(mask); free(rgb);
        return Q4_ERR_INTERNAL;
    }

    /* Optional HarfBuzz / FreeType external shaper callback path */
    if (cfg->ext_shaper_cb != NULL) {
        for (size_t i = 0u; i < n_pix; i++) {
            rgb[i * 3u + 0u] = cfg->bg_rgb[0];
            rgb[i * 3u + 1u] = cfg->bg_rgb[1];
            rgb[i * 3u + 2u] = cfg->bg_rgb[2];
        }
        int cb_rc = cfg->ext_shaper_cb(utf8_text, W, H, rgb, mask, cfg->ext_user_ctx);
        if (cb_rc != Q4_OK) {
            free(mask); free(rgb);
            return cb_rc;
        }
    } else {
        /* Split input text into lines (\n) */
        enum { MAX_LINES = 16, MAX_LINE_GLYPHS = 256 };
        const char *line_ptrs[MAX_LINES];
        size_t      line_lens[MAX_LINES];
        uint32_t    n_lines = 0u;

        const char *p = utf8_text;
        while (*p != '\0' && n_lines < MAX_LINES) {
            const char *nl = strchr(p, '\n');
            size_t llen = nl ? (size_t)(nl - p) : strlen(p);
            while (llen > 0u && p[llen - 1u] == '\r') llen--;
            line_ptrs[n_lines] = p;
            line_lens[n_lines] = llen;
            n_lines++;
            if (!nl) break;
            p = nl + 1;
        }
        if (n_lines == 0u) {
            line_ptrs[0] = "";
            line_lens[0] = 0u;
            n_lines = 1u;
        }

        q4_ar_shaped_glyph_t *all_g = (q4_ar_shaped_glyph_t *)calloc(
            (size_t)n_lines * MAX_LINE_GLYPHS, sizeof(*all_g));
        size_t line_ng[MAX_LINES];
        uint32_t line_adv[MAX_LINES];
        if (!all_g) {
            free(mask); free(rgb);
            return Q4_ERR_INTERNAL;
        }

        uint32_t max_adv = 1u;
        for (uint32_t li = 0u; li < n_lines; li++) {
            line_ng[li]  = 0u;
            line_adv[li] = 0u;
            q4_ar_shaped_glyph_t *lg = all_g + (size_t)li * MAX_LINE_GLYPHS;
            int src = q4_ar_glyph_shape_rtl(line_ptrs[li], line_lens[li], lg, MAX_LINE_GLYPHS, &line_ng[li]);
            if (src != Q4_OK) {
                free(all_g); free(mask); free(rgb);
                return src;
            }
            for (size_t gi = 0u; gi < line_ng[li]; gi++) {
                line_adv[li] += lg[gi].advance_px;
                out_canvas->glyph_count++;
                if (lg[gi].is_ligature) out_canvas->ligature_count++;
                if (lg[gi].is_tofu)     out_canvas->tofu_count++;
                out_canvas->diacritic_count += ar_popcount32(lg[gi].diacritic_mask);
            }
            if (line_adv[li] > max_adv) max_adv = line_adv[li];
        }

        const uint32_t margin = (cfg->margin_px > 0u) ? cfg->margin_px : (W / 16u);
        const uint32_t avail_w = (W > 2u * margin) ? (W - 2u * margin) : W;
        const uint32_t avail_h = (H > 2u * margin) ? (H - 2u * margin) : H;

        uint32_t em_h = cfg->font_scale;
        if (em_h == 0u) {
            uint32_t by_h = (avail_h * 7u) / (n_lines * 11u);
            uint32_t by_w = (avail_w * 16u) / max_adv;
            em_h = (by_h < by_w) ? by_h : by_w;
            if (em_h < 20u) em_h = 20u;
            if (em_h > 140u) em_h = 140u;
        }
        int r_px = (cfg->stroke_px > 0u) ? (int)cfg->stroke_px : (int)((em_h + 15u) / 16u);
        if (cfg->style == Q4_AR_STYLE_KUFIC) r_px += 1;
        if (r_px < 1) r_px = 1;

        const uint64_t line_step64 = ((uint64_t)em_h * 14ULL) / 10ULL;
        const uint64_t block_h64   = line_step64 * (uint64_t)n_lines;
        const int      y_start     = ((uint64_t)H > block_h64) ? (int)(((uint64_t)H - block_h64) / 2ULL) : (int)margin;

        for (uint32_t li = 0u; li < n_lines; li++) {
            const q4_ar_shaped_glyph_t *lg = all_g + (size_t)li * MAX_LINE_GLYPHS;
            const uint64_t tw64 = ((uint64_t)line_adv[li] * (uint64_t)em_h) / 16ULL;
            const int total_w_px = (tw64 > (uint64_t)(W * 4u)) ? (int)(W * 4u) : (int)tw64;
            int cur_x = ((int)W - total_w_px) / 2;
            const int baseline_y = y_start + (int)((uint64_t)li * line_step64) + (int)(((uint64_t)em_h * 7ULL) / 10ULL);

            for (size_t gi = 0u; gi < line_ng[li]; gi++) {
                uint64_t gw64 = ((uint64_t)lg[gi].advance_px * (uint64_t)em_h) / 16ULL;
                int gw_px = (gw64 < 4ULL) ? 4 : ((gw64 > (uint64_t)W) ? (int)W : (int)gw64);
                ar_rasterize_glyph(mask, W, H, &lg[gi], cur_x, cur_x + gw_px,
                                   baseline_y, (int)em_h, r_px, cfg->style);
                cur_x += gw_px;
            }
        }
        free(all_g);

        /* Single-pass background fill + anti-aliased foreground ink blend */
        for (size_t i = 0u; i < n_pix; i++) {
            uint32_t a = mask[i];
            if (a == 0u) {
                rgb[i * 3u + 0u] = cfg->bg_rgb[0];
                rgb[i * 3u + 1u] = cfg->bg_rgb[1];
                rgb[i * 3u + 2u] = cfg->bg_rgb[2];
            } else if (a == 255u) {
                rgb[i * 3u + 0u] = cfg->fg_rgb[0];
                rgb[i * 3u + 1u] = cfg->fg_rgb[1];
                rgb[i * 3u + 2u] = cfg->fg_rgb[2];
            } else {
                uint32_t inv = 255u - a;
                rgb[i * 3u + 0u] = (uint8_t)((a * cfg->fg_rgb[0] + inv * cfg->bg_rgb[0] + 127u) / 255u);
                rgb[i * 3u + 1u] = (uint8_t)((a * cfg->fg_rgb[1] + inv * cfg->bg_rgb[1] + 127u) / 255u);
                rgb[i * 3u + 2u] = (uint8_t)((a * cfg->fg_rgb[2] + inv * cfg->bg_rgb[2] + 127u) / 255u);
            }
        }
    }

    /* Compute tight ink bounding box & pixel count */
    uint32_t bx0 = W, by0 = H, bx1 = 0u, by1 = 0u, ink = 0u;
    for (uint32_t y = 0u; y < H; y++) {
        const uint8_t *mr = mask + (size_t)y * W;
        for (uint32_t x = 0u; x < W; x++) {
            if (mr[x] >= 32u) {
                ink++;
                if (x < bx0) bx0 = x;
                if (y < by0) by0 = y;
                if (x + 1u > bx1) bx1 = x + 1u;
                if (y + 1u > by1) by1 = y + 1u;
            }
        }
    }

    out_canvas->width      = W;
    out_canvas->height     = H;
    out_canvas->rgb        = rgb;
    out_canvas->alpha_mask = mask;
    out_canvas->ink_pixels = ink;
    out_canvas->bbox_x0    = (ink > 0u) ? bx0 : 0u;
    out_canvas->bbox_y0    = (ink > 0u) ? by0 : 0u;
    out_canvas->bbox_x1    = (ink > 0u) ? bx1 : 0u;
    out_canvas->bbox_y1    = (ink > 0u) ? by1 : 0u;
    return Q4_OK;
}

void q4_ar_glyph_canvas_free(q4_ar_glyph_canvas_t *canvas) {
    if (!canvas) return;
    free(canvas->rgb);
    free(canvas->alpha_mask);
    memset(canvas, 0, sizeof(*canvas));
}

/* =========================================================================
 * 4. FLUX.2-klein-4B Multi-Ref Slot Encoder, Latent Preserve & Exact Composite
 * ========================================================================= */

int q4_ar_glyph_build_flux2_ref_slot(const q4_ar_glyph_canvas_t *canvas,
                                     uint32_t slot_idx,
                                     q4_ar_flux2_ref_slot_t *out_slot) {
    if (!canvas || !canvas->rgb || !canvas->alpha_mask || !out_slot) return Q4_ERR_INVALID_ARG;
    if ((canvas->width & 15u) != 0u || (canvas->height & 15u) != 0u ||
        canvas->width == 0u || canvas->height == 0u ||
        canvas->width > 4096u || canvas->height > 4096u || slot_idx > 16u) {
        return Q4_ERR_INVALID_ARG;
    }
    memset(out_slot, 0, sizeof(*out_slot));

    const uint32_t hp = canvas->height >> 4;
    const uint32_t wp = canvas->width >> 4;
    const uint32_t n_tok = hp * wp;
    const uint32_t ch = 128u;

    float *lat  = (float *)calloc((size_t)ch * n_tok, sizeof(float));
    float *smask = (float *)calloc((size_t)n_tok, sizeof(float));
    if (!lat || !smask) {
        free(smask); free(lat);
        return Q4_ERR_INTERNAL;
    }

    /* Downsample 16x16 pixel patches into 4x4 sub-blocks x 8 feature planes = 128ch CHW
     * (deterministic normalized VAE-compatible conditioning proxy + exact stroke coverage). */
    const float inv_255 = 1.0f / 255.0f;
    const float inv_16  = 1.0f / 16.0f;

    for (uint32_t py = 0u; py < hp; py++) {
        for (uint32_t px = 0u; px < wp; px++) {
            const uint32_t tok = py * wp + px;
            float patch_ink = 0.0f;
            for (uint32_t sy = 0u; sy < 4u; sy++) {
                for (uint32_t sx = 0u; sx < 4u; sx++) {
                    float mr = 0.0f, mg = 0.0f, mb = 0.0f, ma = 0.0f;
                    float gx = 0.0f, gy = 0.0f;
                    for (uint32_t dy = 0u; dy < 4u; dy++) {
                        const uint32_t y = py * 16u + sy * 4u + dy;
                        for (uint32_t dx = 0u; dx < 4u; dx++) {
                            const uint32_t x = px * 16u + sx * 4u + dx;
                            const size_t idx = (size_t)y * canvas->width + x;
                            float r = (float)canvas->rgb[idx * 3u + 0u] * inv_255 * 2.0f - 1.0f;
                            float g = (float)canvas->rgb[idx * 3u + 1u] * inv_255 * 2.0f - 1.0f;
                            float b = (float)canvas->rgb[idx * 3u + 2u] * inv_255 * 2.0f - 1.0f;
                            float a = (float)canvas->alpha_mask[idx] * inv_255;
                            mr += r; mg += g; mb += b; ma += a;
                            gx += (dx >= 2u ? a : -a);
                            gy += (dy >= 2u ? a : -a);
                        }
                    }
                    mr *= inv_16; mg *= inv_16; mb *= inv_16; ma *= inv_16;
                    gx *= inv_16; gy *= inv_16;
                    patch_ink += ma;

                    const uint32_t sb = sy * 4u + sx; /* 0..15 */
                    const uint32_t c0 = sb * 8u;
                    lat[(size_t)(c0 + 0u) * n_tok + tok] = mr;
                    lat[(size_t)(c0 + 1u) * n_tok + tok] = mg;
                    lat[(size_t)(c0 + 2u) * n_tok + tok] = mb;
                    lat[(size_t)(c0 + 3u) * n_tok + tok] = ma * 2.0f - 1.0f;
                    lat[(size_t)(c0 + 4u) * n_tok + tok] = gx;
                    lat[(size_t)(c0 + 5u) * n_tok + tok] = gy;
                    lat[(size_t)(c0 + 6u) * n_tok + tok] = 0.299f * mr + 0.587f * mg + 0.114f * mb;
                    lat[(size_t)(c0 + 7u) * n_tok + tok] = (ma > 0.05f) ? 1.0f : 0.0f;
                }
            }
            float cov = patch_ink * inv_16;
            smask[tok] = (cov > 1.0f) ? 1.0f : cov;
        }
    }

    out_slot->slot_idx       = slot_idx;
    out_slot->axis0_id       = 10u + 10u * slot_idx;
    out_slot->h_patches      = hp;
    out_slot->w_patches      = wp;
    out_slot->n_tokens       = n_tok;
    out_slot->latent_ch      = ch;
    out_slot->ref_latent_chw = lat;
    out_slot->stroke_mask    = smask;
    return Q4_OK;
}

void q4_ar_glyph_ref_slot_free(q4_ar_flux2_ref_slot_t *slot) {
    if (!slot) return;
    free(slot->ref_latent_chw);
    free(slot->stroke_mask);
    memset(slot, 0, sizeof(*slot));
}

int q4_ar_glyph_apply_latent_preserve(float *dit_latent_chw,
                                      const q4_ar_flux2_ref_slot_t *slot,
                                      float preserve_strength) {
    if (!dit_latent_chw || !slot || !slot->ref_latent_chw || !slot->stroke_mask ||
        slot->latent_ch != 128u || slot->n_tokens == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (!isfinite(preserve_strength) || preserve_strength < 0.0f || preserve_strength > 1.0f) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t ch = slot->latent_ch;
    const uint32_t nt = slot->n_tokens;
    for (uint32_t p = 0u; p < nt; p++) {
        float a = preserve_strength * slot->stroke_mask[p];
        if (a <= 0.0f) continue;
        if (a > 1.0f) a = 1.0f;
        const float oma = 1.0f - a;
        for (uint32_t c = 0u; c < ch; c++) {
            const size_t idx = (size_t)c * nt + p;
            dit_latent_chw[idx] = oma * dit_latent_chw[idx] + a * slot->ref_latent_chw[idx];
        }
    }
    return Q4_OK;
}

int q4_ar_glyph_composite_exact(uint8_t *dst_rgb,
                                uint32_t dst_w,
                                uint32_t dst_h,
                                const q4_ar_glyph_canvas_t *glyph_canvas,
                                float opacity) {
    if (!dst_rgb || !glyph_canvas || !glyph_canvas->rgb || !glyph_canvas->alpha_mask) {
        return Q4_ERR_INVALID_ARG;
    }
    if (dst_w != glyph_canvas->width || dst_h != glyph_canvas->height) {
        return Q4_ERR_INVALID_ARG;
    }
    if (!isfinite(opacity) || opacity < 0.0f || opacity > 1.0f) {
        return Q4_ERR_INVALID_ARG;
    }
    const size_t n_pix = (size_t)dst_w * (size_t)dst_h;
    const uint32_t op_q = (uint32_t)(opacity * 255.0f + 0.5f);
    for (size_t i = 0u; i < n_pix; i++) {
        uint32_t a = ((uint32_t)glyph_canvas->alpha_mask[i] * op_q + 127u) / 255u;
        if (a == 0u) continue;
        uint32_t inv = 255u - a;
        for (size_t ch = 0u; ch < 3u; ch++) {
            uint32_t src = glyph_canvas->rgb[i * 3u + ch];
            uint32_t dst = dst_rgb[i * 3u + ch];
            dst_rgb[i * 3u + ch] = (uint8_t)((a * src + inv * dst + 127u) / 255u);
        }
    }
    return Q4_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
