/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_effort_router.c - Harmony V8 Zero-Latency Bilingual (EN + Arabic)
 *                      Adaptive `reasoning_effort` Router Implementation
 *
 * Strictly ISO C11, zero heap allocation on hot path, < 50 us single-pass
 * UTF-8 + Arabic diacritic/hamza normalization + 1024-bit zero-false-negative
 * word/proclitic bloom prefilter + structural & lexical complexity scorer with
 * strict Fail-Upward safety guarantees.
 *
 * Qwen4-35B-A3B / Agent-Venus-35BA3B native contract:
 *   ONLY emits "off", "low", "high", or "xhigh" — NEVER "medium".
 */
#include "q4_effort_router.h"

#include <string.h>

/* =========================================================================
 * 1. Native Qwen4 Effort Enum <-> String Helpers (NEVER Emits "medium")
 * ========================================================================= */

static unsigned char er_ascii_lower(unsigned char c) {
    if (c >= (unsigned char)'A' && c <= (unsigned char)'Z') {
        return (unsigned char)(c + ('a' - 'A'));
    }
    return c;
}

static bool er_ascii_ieq(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (er_ascii_lower((unsigned char)*a) != er_ascii_lower((unsigned char)*b)) {
            return false;
        }
        a++;
        b++;
    }
    return (*a == '\0' && *b == '\0');
}

static bool er_tier_valid(q4_effort_tier_t t) {
    return (t == Q4_EFFORT_OFF || t == Q4_EFFORT_LOW ||
            t == Q4_EFFORT_HIGH || t == Q4_EFFORT_XHIGH);
}

const char *q4_effort_tier_to_str(q4_effort_tier_t tier) {
    switch (tier) {
        case Q4_EFFORT_OFF:   return "off";
        case Q4_EFFORT_LOW:   return "low";
        case Q4_EFFORT_XHIGH: return "xhigh";
        case Q4_EFFORT_HIGH:
        default:              return "high"; /* Fail-upward on out-of-range enum */
    }
}

bool q4_effort_tier_from_str(const char *s, q4_effort_tier_t *out) {
    if (!s || !out) return false;
    /* Strict Qwen4 native set: ONLY "off", "low", "high", "xhigh".
     * Explicitly REJECTS "medium" per V7_AUDIT_02_QWEN4_ECOSYSTEM.md. */
    if (er_ascii_ieq(s, "off"))   { *out = Q4_EFFORT_OFF;   return true; }
    if (er_ascii_ieq(s, "low"))   { *out = Q4_EFFORT_LOW;   return true; }
    if (er_ascii_ieq(s, "high"))  { *out = Q4_EFFORT_HIGH;  return true; }
    if (er_ascii_ieq(s, "xhigh")) { *out = Q4_EFFORT_XHIGH; return true; }
    return false;
}

bool q4_effort_tier_from_compat_str(const char *s, q4_effort_tier_t *out) {
    if (!s || !out) return false;
    if (q4_effort_tier_from_str(s, out)) return true;
    if (er_ascii_ieq(s, "none") || strcmp(s, "0") == 0) {
        *out = Q4_EFFORT_OFF;
        return true;
    }
    /* OpenAI "medium" fails UPWARD to Qwen4 native "high" (NEVER emits "medium"). */
    if (er_ascii_ieq(s, "medium") || er_ascii_ieq(s, "on")) {
        *out = Q4_EFFORT_HIGH;
        return true;
    }
    if (er_ascii_ieq(s, "max")) {
        *out = Q4_EFFORT_XHIGH;
        return true;
    }
    return false;
}

bool q4_effort_is_valid_native_str(const char *s) {
    if (!s) return false;
    return (strcmp(s, "off") == 0 ||
            strcmp(s, "low") == 0 ||
            strcmp(s, "high") == 0 ||
            strcmp(s, "xhigh") == 0);
}

const char *q4_effort_reason_to_str(q4_effort_reason_t reason) {
    switch (reason) {
        case Q4_EFFORT_REASON_EXPLICIT_OVERRIDE:  return "explicit_override";
        case Q4_EFFORT_REASON_EXPLICIT_XHIGH:     return "explicit_xhigh";
        case Q4_EFFORT_REASON_OLYMPIAD_OR_FORMAL: return "olympiad_or_formal";
        case Q4_EFFORT_REASON_STACKED_HARD_XHIGH: return "stacked_hard_xhigh";
        case Q4_EFFORT_REASON_HARD_MATH:          return "hard_math";
        case Q4_EFFORT_REASON_HARD_CODE:          return "hard_code";
        case Q4_EFFORT_REASON_HARD_ARABIC_CUE:    return "hard_arabic_cue";
        case Q4_EFFORT_REASON_HARD_NEGATION:      return "hard_negation";
        case Q4_EFFORT_REASON_HARD_MULTIHOP:      return "hard_multihop";
        case Q4_EFFORT_REASON_HARD_DOMAIN_NUANCE: return "hard_domain_nuance";
        case Q4_EFFORT_REASON_HARD_AGENT_PLAN:    return "hard_agent_plan";
        case Q4_EFFORT_REASON_FAIL_UPWARD_AMBIG:  return "fail_upward_ambiguity";
        case Q4_EFFORT_REASON_LOW_EVERYDAY:       return "low_everyday";
        case Q4_EFFORT_REASON_OFF_FAST_PATH:      return "off_fast_path";
        default:                                  return "fail_upward_ambiguity";
    }
}

uint32_t q4_effort_est_think_tokens(q4_effort_tier_t tier) {
    switch (tier) {
        case Q4_EFFORT_OFF:   return Q4_EFFORT_EST_THINK_OFF;
        case Q4_EFFORT_LOW:   return Q4_EFFORT_EST_THINK_LOW;
        case Q4_EFFORT_XHIGH: return Q4_EFFORT_EST_THINK_XHIGH;
        case Q4_EFFORT_HIGH:
        default:              return Q4_EFFORT_EST_THINK_HIGH;
    }
}

float q4_effort_est_speedup_vs_high(q4_effort_tier_t tier) {
    float base_total = (float)(Q4_EFFORT_EST_THINK_HIGH + Q4_EFFORT_EST_ANSWER_TOKS);
    float tier_total = (float)(q4_effort_est_think_tokens(tier) + Q4_EFFORT_EST_ANSWER_TOKS);
    return base_total / tier_total;
}

void q4_effort_router_cfg_default(q4_effort_router_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->min_tier                  = Q4_EFFORT_OFF;
    cfg->max_tier                  = Q4_EFFORT_XHIGH;
    cfg->ambiguity_tier            = Q4_EFFORT_HIGH;
    cfg->strict_fail_upward        = true;
    cfg->allow_off_with_tools      = true;
    cfg->agent_venus_default_xhigh = false;
    cfg->long_prompt_high_chars    = 1200u;
    cfg->xhigh_stack_score_thresh  = 130u;
}

void q4_effort_query_init(q4_effort_query_t *q, const char *prompt, size_t prompt_len) {
    if (!q) return;
    memset(q, 0, sizeof(*q));
    q->prompt = prompt;
    q->prompt_len = (prompt && prompt_len == 0u) ? strlen(prompt) : prompt_len;
}

/* =========================================================================
 * 2. Strict UTF-8 Decoder & Arabic Normalization (Zero Heap Allocation)
 * ========================================================================= */

static size_t er_utf8_decode(const uint8_t *s, size_t rem, uint32_t *out_cp, bool *out_bad) {
    uint8_t b0 = s[0];
    if (b0 < 0x80u) {
        *out_cp = (uint32_t)b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u) {
        if (rem < 2u || (s[1] & 0xC0u) != 0x80u) {
            *out_bad = true;
            *out_cp = 0xFFFDu;
            return 1u;
        }
        uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[1] & 0x3Fu);
        if (cp < 0x80u) {
            *out_bad = true;
            *out_cp = 0xFFFDu;
            return 1u;
        }
        *out_cp = cp;
        return 2u;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if (rem < 3u || (s[1] & 0xC0u) != 0x80u || (s[2] & 0xC0u) != 0x80u) {
            *out_bad = true;
            *out_cp = 0xFFFDu;
            return 1u;
        }
        uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12)
                    | ((uint32_t)(s[1] & 0x3Fu) << 6)
                    | (uint32_t)(s[2] & 0x3Fu);
        if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) {
            *out_bad = true;
            *out_cp = 0xFFFDu;
            return 1u;
        }
        *out_cp = cp;
        return 3u;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if (rem < 4u || (s[1] & 0xC0u) != 0x80u ||
            (s[2] & 0xC0u) != 0x80u || (s[3] & 0xC0u) != 0x80u) {
            *out_bad = true;
            *out_cp = 0xFFFDu;
            return 1u;
        }
        uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18)
                    | ((uint32_t)(s[1] & 0x3Fu) << 12)
                    | ((uint32_t)(s[2] & 0x3Fu) << 6)
                    | (uint32_t)(s[3] & 0x3Fu);
        if (cp < 0x10000u || cp > 0x10FFFFu) {
            *out_bad = true;
            *out_cp = 0xFFFDu;
            return 1u;
        }
        *out_cp = cp;
        return 4u;
    }
    *out_bad = true;
    *out_cp = 0xFFFDu;
    return 1u;
}

static size_t er_utf8_encode(uint32_t cp, char *dst, size_t cap) {
    if (cp < 0x80u) {
        if (cap < 1u) return 0u;
        dst[0] = (char)cp;
        return 1u;
    }
    if (cp < 0x800u) {
        if (cap < 2u) return 0u;
        dst[0] = (char)(0xC0u | (cp >> 6));
        dst[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        if (cap < 3u) return 0u;
        dst[0] = (char)(0xE0u | (cp >> 12));
        dst[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    if (cp <= 0x10FFFFu) {
        if (cap < 4u) return 0u;
        dst[0] = (char)(0xF0u | (cp >> 18));
        dst[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        dst[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        dst[3] = (char)(0x80u | (cp & 0x3Fu));
        return 4u;
    }
    return 0u;
}

static bool er_cp_is_arabic(uint32_t cp) {
    return (cp >= 0x0600u && cp <= 0x06FFu) ||
           (cp >= 0x0750u && cp <= 0x077Fu) ||
           (cp >= 0x08A0u && cp <= 0x08FFu) ||
           (cp >= 0xFB50u && cp <= 0xFDFFu) ||
           (cp >= 0xFE70u && cp <= 0xFEFFu);
}

static bool er_cp_is_arabic_diacritic_or_tatweel(uint32_t cp) {
    return (cp == 0x0640u) || /* tatweel / kashida */
           (cp >= 0x064Bu && cp <= 0x065Fu) || /* fathatan..hamza below */
           (cp == 0x0670u) || /* superscript alef */
           (cp >= 0x06D6u && cp <= 0x06EDu);
}

static bool er_cp_is_unicode_math(uint32_t cp) {
    if (cp == 0x00B1u || cp == 0x00D7u || cp == 0x00F7u) return true; /* ± × ÷ */
    if (cp == 0x00B2u || cp == 0x00B3u) return true;                  /* ² ³ */
    if (cp >= 0x2070u && cp <= 0x209Fu) return true;                  /* super/subscripts */
    if (cp >= 0x2190u && cp <= 0x21FFu) return true;                  /* arrows */
    if (cp >= 0x2200u && cp <= 0x22FFu) return true;                  /* math operators */
    if (cp >= 0x2A00u && cp <= 0x2AFFu) return true;                  /* supplemental math */
    if (cp == 0x2102u || cp == 0x2115u || cp == 0x211Au ||
        cp == 0x211Du || cp == 0x2124u) return true;                  /* ℂ ℕ ℚ ℝ ℤ */
    if ((cp >= 0x0391u && cp <= 0x03A9u) || (cp >= 0x03B1u && cp <= 0x03C9u)) {
        return true;
    }
    return false;
}

static bool er_cp_is_space(uint32_t cp) {
    return cp == (uint32_t)' ' || cp == (uint32_t)'\t' ||
           cp == (uint32_t)'\n' || cp == (uint32_t)'\r' ||
           cp == (uint32_t)'\v' || cp == (uint32_t)'\f' ||
           cp == 0x00A0u || cp == 0x200Bu || cp == 0x200Cu || cp == 0x200Du ||
           cp == 0xFEFFu;
}

static bool er_cp_is_word_char(uint32_t cp) {
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') ||
        (cp >= '0' && cp <= '9') || cp == '_') {
        return true;
    }
    if (er_cp_is_arabic(cp)) {
        if (cp == 0x060Cu || cp == 0x061Bu || cp == 0x061Fu) return false;
        return true;
    }
    return false;
}

static uint32_t er_normalize_cp(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return cp + ('a' - 'A');
    switch (cp) {
        case 0x0622u: /* آ */
        case 0x0623u: /* أ */
        case 0x0625u: /* إ */
        case 0x0671u: /* ٱ */
            return 0x0627u; /* ا */
        case 0x0629u: /* ة */
            return 0x0647u; /* ه */
        case 0x0649u: /* ى */
            return 0x064Au; /* ي */
        case 0x0624u: /* ؤ */
            return 0x0648u; /* و */
        case 0x0626u: /* ئ */
            return 0x064Au; /* ي */
        case 0x061Fu: /* ؟ */
            return (uint32_t)'?';
        case 0x060Cu: /* ، */
        case 0x066Cu: /* ٬ Arabic thousands separator */
            return (uint32_t)',';
        case 0x061Bu: /* ؛ */
            return (uint32_t)';';
        case 0x066Au: /* ٪ Arabic percent sign */
            return (uint32_t)'%';
        case 0x066Bu: /* ٫ Arabic decimal separator */
            return (uint32_t)'.';
        case 0x2018u: /* ‘ left single curly quote */
        case 0x2019u: /* ’ right single curly apostrophe (mobile don’t/can’t) */
        case 0x02BCu: /* ʼ modifier letter apostrophe */
            return (uint32_t)'\'';
        case 0x00ABu: /* « Arabic/French left guillemet */
        case 0x00BBu: /* » Arabic/French right guillemet */
        case 0x201Cu: /* “ left double curly quote */
        case 0x201Du: /* ” right double curly quote */
        case 0x201Eu: /* „ double low-9 quote */
        case 0x2039u: /* ‹ single guillemet */
        case 0x203Au: /* › single guillemet */
        case 0x2010u: /* ‐ hyphen */
        case 0x2011u: /* ‑ non-breaking hyphen */
        case 0x2012u: /* ‒ figure dash */
        case 0x2013u: /* – en-dash */
        case 0x2014u: /* — em-dash */
        case 0x2015u: /* ― horizontal bar */
        case 0x2022u: /* • bullet */
        case 0x2026u: /* … horizontal ellipsis */
            return (uint32_t)' ';
        default:
            break;
    }
    if (cp >= 0x0660u && cp <= 0x0669u) return (uint32_t)'0' + (cp - 0x0660u);
    if (cp >= 0x06F0u && cp <= 0x06F9u) return (uint32_t)'0' + (cp - 0x06F0u);
    /* Non-ASCII non-Arabic punctuation/symbols -> space so they never glue onto words! */
    if (cp >= 0x80u && !er_cp_is_arabic(cp)) {
        if ((cp >= 0x2000u && cp <= 0x206Fu) || (cp >= 0x3000u && cp <= 0x303Fu) ||
            (cp >= 0xFF01u && cp <= 0xFF0Fu) || (cp >= 0xFF1Au && cp <= 0xFF20u) ||
            (cp >= 0xFF3Bu && cp <= 0xFF40u) || (cp >= 0xFF5Bu && cp <= 0xFF65u)) {
            return (uint32_t)' ';
        }
    }
    return cp;
}

/* =========================================================================
 * 3. Normalized Window, 1024-Bit Zero-FN Bloom Prefilter & Matchers
 * ========================================================================= */

#define ER_NORM_BUF_CAP   6144u
#define ER_BLOOM_WORDS    16u    /* 16 * 64 = 1,024 bits (128 B on stack) */

typedef struct er_scan_state {
    char     norm[ER_NORM_BUF_CAP];
    size_t   norm_len;
    uint64_t en_bloom[ER_BLOOM_WORDS];
    uint64_t ar_bloom[ER_BLOOM_WORDS];
    uint32_t en_first_mask;
    uint32_t char_count;
    uint32_t word_count;
    uint32_t line_count;
    uint32_t question_marks;
    uint32_t arabic_chars;
    uint32_t latin_chars;
    uint32_t digit_chars;
    uint32_t semicolon_count;
    uint32_t brace_pairs;
    bool     malformed_utf8;
    bool     truncated_middle;
    bool     has_unicode_math;
    bool     has_code_fence;
    bool     has_inline_code_syntax;
    bool     has_ascii_math_expr;
    bool     has_latex_math;
    bool     has_raw_code_syntax;
    bool     has_numbered_parts;
    bool     has_backslash;
    bool     has_lparen;
    bool     has_hash;
    bool     has_colon;
    bool     has_angle;
} er_scan_state_t;

static bool er_byte_is_ascii_alnum(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

static bool er_byte_is_sep(unsigned char c) {
    if (c >= 0x80u) return false;
    return !er_byte_is_ascii_alnum(c);
}

static uint32_t er_hash2_en(unsigned char b0, unsigned char b1) {
    unsigned char b1n = (b1 == 0u || er_byte_is_sep(b1)) ? (unsigned char)' ' : b1;
    return (((uint32_t)b0 * 37u) ^ ((uint32_t)b1n * 131u)) & 1023u;
}

static uint32_t er_hash4_ar(const char *s) {
    uint32_t v = ((uint32_t)(uint8_t)s[0])
               | ((uint32_t)(uint8_t)s[1] << 8)
               | ((uint32_t)(uint8_t)s[2] << 16)
               | ((uint32_t)(uint8_t)s[3] << 24);
    v ^= v >> 16;
    v *= 0x7FEB352Du;
    v ^= v >> 15;
    return v & 1023u;
}

static void er_bloom_set(uint64_t bloom[ER_BLOOM_WORDS], uint32_t bit) {
    bloom[(bit >> 6) & 15u] |= (1ULL << (bit & 63u));
}

static bool er_bloom_test(const uint64_t bloom[ER_BLOOM_WORDS], uint32_t bit) {
    return (bloom[(bit >> 6) & 15u] & (1ULL << (bit & 63u))) != 0ULL;
}

static bool er_is_ar_one_clitic(unsigned char b0, unsigned char b1) {
    /* و(D9 88), ف(D9 81), ب(D8 A8), ك(D9 83), ل(D9 84) */
    return (b0 == 0xD9u && (b1 == 0x88u || b1 == 0x81u || b1 == 0x83u || b1 == 0x84u)) ||
           (b0 == 0xD8u && b1 == 0xA8u);
}

static bool er_is_ar_al_prefix(const unsigned char *p, size_t rem) {
    /* ال (D8 A7 D9 84) or لل (D9 84 D9 84) */
    if (rem < 4u) return false;
    return ((p[0] == 0xD8u && p[1] == 0xA7u) || (p[0] == 0xD9u && p[1] == 0x84u)) &&
           (p[2] == 0xD9u && p[3] == 0x84u);
}

/* Single O(norm_len) pass populating exact zero-false-negative 1024-bit blooms:
 *   - en_bloom: 2-byte prefix hash (O(1) per phrase check, 0 loops!).
 *   - ar_bloom: 4-byte (2-letter) Arabic stem hash at word start & after proclitics. */
static void er_build_word_blooms(er_scan_state_t *st) {
    const char *s = st->norm;
    size_t n = st->norm_len;
    size_t i = 0u;
    while (i < n) {
        while (i < n && er_byte_is_sep((unsigned char)s[i])) i++;
        if (i >= n) break;
        size_t wstart = i;
        unsigned char b0 = (unsigned char)s[wstart];
        if (b0 < 0x80u) {
            if (b0 >= (unsigned char)'a' && b0 <= (unsigned char)'z') {
                st->en_first_mask |= (1u << (b0 - (unsigned char)'a'));
            }
            unsigned char b1 = (wstart + 1u < n) ? (unsigned char)s[wstart + 1u] : (unsigned char)' ';
            er_bloom_set(st->en_bloom, er_hash2_en(b0, b1));
            i++;
            while (i < n && !er_byte_is_sep((unsigned char)s[i])) i++;
        } else {
            while (i < n && !er_byte_is_sep((unsigned char)s[i])) i++;
            size_t wlen = i - wstart;
            if (wlen >= 4u) {
                const unsigned char *wp = (const unsigned char *)(s + wstart);
                er_bloom_set(st->ar_bloom, er_hash4_ar(s + wstart));
                if (wlen >= 6u && er_is_ar_one_clitic(wp[0], wp[1])) {
                    er_bloom_set(st->ar_bloom, er_hash4_ar(s + wstart + 2u));
                }
                if (wlen >= 8u && er_is_ar_al_prefix(wp, wlen)) {
                    er_bloom_set(st->ar_bloom, er_hash4_ar(s + wstart + 4u));
                }
                if (wlen >= 10u && er_is_ar_one_clitic(wp[0], wp[1]) &&
                    er_is_ar_al_prefix(wp + 2u, wlen - 2u)) {
                    er_bloom_set(st->ar_bloom, er_hash4_ar(s + wstart + 6u));
                }
            }
        }
    }
}

static bool er_has_word_phrase(const char *norm, size_t norm_len,
                               const uint64_t *bloom, uint32_t en_first_mask,
                               bool is_ar_bloom, const char *phrase) {
    if (!phrase || !phrase[0] || norm_len < 3u) return false;
    if (bloom) {
        if (is_ar_bloom) {
            if (phrase[1] && phrase[2] && phrase[3] &&
                !er_bloom_test(bloom, er_hash4_ar(phrase))) {
                return false;
            }
        } else {
            unsigned char p0 = (unsigned char)phrase[0];
            if (p0 >= (unsigned char)'a' && p0 <= (unsigned char)'z') {
                if ((en_first_mask & (1u << (p0 - (unsigned char)'a'))) == 0u) {
                    return false;
                }
            }
            if (!er_bloom_test(bloom, er_hash2_en(p0, (unsigned char)phrase[1]))) {
                return false;
            }
        }
    }
    size_t plen = strlen(phrase);
    if (norm_len < plen + 2u) return false;
    const char *p = norm;
    const char *end = norm + norm_len;
    while (p < end) {
        const char *hit = strstr(p, phrase);
        if (!hit) return false;
        bool left_ok = (hit == norm) || er_byte_is_sep((unsigned char)hit[-1]);
        const char *after = hit + plen;
        bool right_ok = (after >= end) || er_byte_is_sep((unsigned char)after[0]);
        if (left_ok && right_ok) return true;
        p = hit + 1;
    }
    return false;
}

static bool er_is_ar_clitic_boundary(const char *norm, const char *hit) {
    if (hit <= norm) return true;
    if (er_byte_is_sep((unsigned char)hit[-1])) return true;

    if ((size_t)(hit - norm) >= 2u) {
        unsigned char b0 = (unsigned char)hit[-2];
        unsigned char b1 = (unsigned char)hit[-1];
        if (er_is_ar_one_clitic(b0, b1)) {
            if ((size_t)(hit - norm) == 2u || er_byte_is_sep((unsigned char)hit[-3])) {
                return true;
            }
        }
    }
    if ((size_t)(hit - norm) >= 4u) {
        const unsigned char *al = (const unsigned char *)(hit - 4);
        if (er_is_ar_al_prefix(al, 4u)) {
            if ((size_t)(hit - norm) == 4u || er_byte_is_sep((unsigned char)hit[-5])) {
                return true;
            }
            if ((size_t)(hit - norm) >= 6u) {
                unsigned char c0 = (unsigned char)hit[-6];
                unsigned char c1 = (unsigned char)hit[-5];
                if (er_is_ar_one_clitic(c0, c1) &&
                    ((size_t)(hit - norm) == 6u || er_byte_is_sep((unsigned char)hit[-7]))) {
                    return true;
                }
            }
        }
    }
    return false;
}

/* Check whether `after[0..rem)` is either a separator or a valid attached Arabic
 * object pronoun clitic (-ه, -ها, -هم, -هما, -هن, -نا, -ك, -كم, -ني) at word end. */
static bool er_is_ar_pronoun_or_sep(const char *after, const char *end) {
    if (after >= end) return true;
    if (er_byte_is_sep((unsigned char)after[0])) return true;
    size_t rem = (size_t)(end - after);
    const unsigned char *u = (const unsigned char *)after;
    /* 6-byte clitic: هما (D9 87 D9 85 D8 A7) */
    if (rem >= 6u && u[0] == 0xD9u && u[1] == 0x87u &&
        u[2] == 0xD9u && u[3] == 0x85u && u[4] == 0xD8u && u[5] == 0xA7u) {
        if (rem == 6u || er_byte_is_sep(u[6])) return true;
    }
    /* 4-byte clitics: ها / هم / هن / نا / كم / ني */
    if (rem >= 4u) {
        bool m4 =
            (u[0] == 0xD9u && u[1] == 0x87u &&
             ((u[2] == 0xD8u && u[3] == 0xA7u) ||
              (u[2] == 0xD9u && (u[3] == 0x85u || u[3] == 0x86u)))) ||
            (u[0] == 0xD9u && u[1] == 0x86u &&
             ((u[2] == 0xD8u && u[3] == 0xA7u) || (u[2] == 0xD9u && u[3] == 0x8Au))) ||
            (u[0] == 0xD9u && u[1] == 0x83u && u[2] == 0xD9u && u[3] == 0x85u);
        if (m4 && (rem == 4u || er_byte_is_sep(u[4]))) return true;
    }
    /* 2-byte clitics: ه (D9 87) / ك (D9 83) */
    if (rem >= 2u && u[0] == 0xD9u && (u[1] == 0x87u || u[1] == 0x83u)) {
        if (rem == 2u || er_byte_is_sep(u[2])) return true;
    }
    return false;
}

static bool er_has_ar_stem_ex(const char *norm, size_t norm_len,
                              const uint64_t ar_bloom[ER_BLOOM_WORDS],
                              const char *stem, bool allow_suffix,
                              bool allow_pronoun_suffix) {
    if (!stem || !stem[0] || norm_len < 3u) return false;
    if (stem[1] && stem[2] && stem[3] &&
        !er_bloom_test(ar_bloom, er_hash4_ar(stem))) {
        return false;
    }
    size_t slen = strlen(stem);
    if (norm_len < slen + 2u) return false;
    const char *p = norm;
    const char *end = norm + norm_len;
    while (p < end) {
        const char *hit = strstr(p, stem);
        if (!hit) return false;
        bool left_ok = er_is_ar_clitic_boundary(norm, hit);
        const char *after = hit + slen;
        bool right_ok = allow_suffix
                      ? true
                      : (allow_pronoun_suffix
                         ? er_is_ar_pronoun_or_sep(after, end)
                         : ((after >= end) || er_byte_is_sep((unsigned char)after[0])));
        if (left_ok && right_ok) return true;
        p = hit + 1;
    }
    return false;
}

static bool er_any_en_phrase(const er_scan_state_t *st,
                             const char *const *list, size_t count) {
    if (st->latin_chars == 0u) return false;
    for (size_t i = 0u; i < count; i++) {
        if (er_has_word_phrase(st->norm, st->norm_len, st->en_bloom, st->en_first_mask, false, list[i])) {
            return true;
        }
    }
    return false;
}

static bool er_any_ar_exact(const er_scan_state_t *st,
                            const char *const *list, size_t count) {
    if (st->arabic_chars == 0u) return false;
    for (size_t i = 0u; i < count; i++) {
        if (er_has_word_phrase(st->norm, st->norm_len, st->ar_bloom, 0u, true, list[i])) {
            return true;
        }
    }
    return false;
}

static bool er_any_ar_stem(const er_scan_state_t *st,
                           const char *const *list, size_t count,
                           bool allow_suffix) {
    if (st->arabic_chars == 0u) return false;
    for (size_t i = 0u; i < count; i++) {
        if (er_has_ar_stem_ex(st->norm, st->norm_len, st->ar_bloom, list[i], allow_suffix, false)) {
            return true;
        }
    }
    return false;
}

static bool er_any_ar_verbal_stem(const er_scan_state_t *st,
                                  const char *const *list, size_t count) {
    if (st->arabic_chars == 0u) return false;
    for (size_t i = 0u; i < count; i++) {
        if (er_has_ar_stem_ex(st->norm, st->norm_len, st->ar_bloom, list[i], false, true)) {
            return true;
        }
    }
    return false;
}

static bool er_any_substr(const char *hay, const char *const *list, size_t count) {
    for (size_t i = 0u; i < count; i++) {
        if (strstr(hay, list[i]) != NULL) return true;
    }
    return false;
}

/* =========================================================================
 * 4. Structural Feature Scanner (Single Pass, Head+Tail Preserved)
 * ========================================================================= */

static bool er_is_digit_ascii(unsigned char c) {
    return (c >= '0' && c <= '9');
}

static bool er_is_alpha_ascii(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static bool er_is_near_url_or_path(const char *s, size_t len, size_t pos) {
    size_t back = (pos > 16u) ? (pos - 16u) : 0u;
    for (size_t i = back; i + 2u < pos && i + 2u < len; i++) {
        if (s[i] == ':' && s[i + 1u] == '/' && s[i + 2u] == '/') return true;
    }
    if (s[pos] == '/' || s[pos] == '-') {
        if (pos >= 2u && pos + 5u < len &&
            er_is_digit_ascii((unsigned char)s[pos - 1u]) &&
            er_is_digit_ascii((unsigned char)s[pos + 1u])) {
            for (size_t j = pos + 2u; j <= pos + 4u && j < len; j++) {
                if (s[j] == s[pos]) return true;
            }
            if (pos >= 3u) {
                for (size_t j = pos - 3u; j < pos; j++) {
                    if (s[j] == s[pos]) return true;
                }
            }
        }
    }
    if (s[pos] == '/') {
        if (pos > 0u && er_is_alpha_ascii((unsigned char)s[pos - 1u]) &&
            pos + 1u < len && er_is_alpha_ascii((unsigned char)s[pos + 1u])) {
            return true;
        }
        if (pos + 1u < len && er_is_alpha_ascii((unsigned char)s[pos + 1u]) &&
            (pos == 0u || s[pos - 1u] == ' ' || s[pos - 1u] == '\n' || s[pos - 1u] == '\'' || s[pos - 1u] == '"')) {
            return true;
        }
    }
    return false;
}

static bool er_detect_math_expr_slice(const char *s, size_t len) {
    for (size_t i = 0u; i < len; i++) {
        char ch = s[i];
        if (ch != '+' && ch != '*' && ch != '^' && ch != '=' && ch != '/' && ch != '%' &&
            !(ch == '-' && i > 0u && s[i - 1u] == ' ' && i + 1u < len && s[i + 1u] == ' ')) {
            continue;
        }
        if (er_is_near_url_or_path(s, len, i)) continue;
        size_t l = i;
        while (l > 0u && s[l - 1u] == ' ') l--;
        size_t r = i + 1u;
        while (r < len && s[r] == ' ') r++;
        unsigned char lc = (l > 0u) ? (unsigned char)s[l - 1u] : 0u;
        unsigned char rc = (r < len) ? (unsigned char)s[r] : 0u;
        if (ch == '^' && (er_is_digit_ascii(lc) || er_is_alpha_ascii(lc) || lc == ')') &&
            (er_is_digit_ascii(rc) || er_is_alpha_ascii(rc) || rc == '{' || rc == '(' || rc == '-')) {
            return true;
        }
        if (ch == '%' && er_is_digit_ascii(lc)) {
            return true;
        }
        if (ch == '-' && er_is_digit_ascii(lc) && er_is_digit_ascii(rc)) {
            return true;
        }
        if ((ch == '*' || ch == '+' || ch == '=') &&
            (er_is_digit_ascii(lc) || lc == ')' ||
             (l >= 1u && er_is_alpha_ascii(lc) &&
              (l == 1u || !er_is_alpha_ascii((unsigned char)s[l - 2u])))) &&
            (er_is_digit_ascii(rc) || rc == '(' || rc == '-' ||
             (er_is_alpha_ascii(rc) &&
              (r + 1u >= len || !er_is_alpha_ascii((unsigned char)s[r + 1u]))))) {
            return true;
        }
        if (ch == '/' && er_is_digit_ascii(lc) && er_is_digit_ascii(rc)) {
            return true;
        }
    }
    return false;
}

static size_t er_align_utf8_boundary(const char *s, size_t pos, size_t len) {
    size_t p = pos;
    size_t steps = 0u;
    while (p < len && steps < 3u && (((uint8_t)s[p] & 0xC0u) == 0x80u)) {
        p++;
        steps++;
    }
    return p;
}

static void er_scan_structural_slice(const char *s, size_t len, er_scan_state_t *st,
                                     bool append_norm, size_t norm_limit) {
    size_t i = 0u;
    bool in_word = false;
    bool prev_space = (st->norm_len == 0u || st->norm[st->norm_len - 1u] == ' ');
    uint32_t open_braces = 0u;
    bool seen_part1 = false;
    bool seen_part2 = false;

    while (i < len) {
        unsigned char uch = (unsigned char)s[i];

        /* Hot ASCII letter fast-path (skips punctuation/UTF-8/math checks for >85% of bytes) */
        if ((uch >= (unsigned char)'a' && uch <= (unsigned char)'z') ||
            (uch >= (unsigned char)'A' && uch <= (unsigned char)'Z')) {
            st->char_count++;
            st->latin_chars++;
            if (!in_word) {
                st->word_count++;
                in_word = true;
            }
            if (append_norm && st->norm_len + 2u < norm_limit) {
                st->norm[st->norm_len++] = (char)((uch <= (unsigned char)'Z') ? (uch + ('a' - 'A')) : uch);
                prev_space = false;
            }
            i++;
            continue;
        }
        if (uch == (unsigned char)' ') {
            st->char_count++;
            in_word = false;
            if (append_norm && !prev_space && st->norm_len + 1u < norm_limit) {
                st->norm[st->norm_len++] = ' ';
                prev_space = true;
            }
            i++;
            continue;
        }

        char ch = (char)uch;
        if (ch == '\\') st->has_backslash = true;
        if (ch == '(')  st->has_lparen = true;
        if (ch == '#')  st->has_hash = true;
        if (ch == ':')  st->has_colon = true;
        if (ch == '<')  st->has_angle = true;

        /* Detect fenced code blocks ``` or ~~~ */
        if (i + 2u < len &&
            ((ch == '`' && s[i + 1u] == '`' && s[i + 2u] == '`') ||
             (ch == '~' && s[i + 1u] == '~' && s[i + 2u] == '~'))) {
            st->has_code_fence = true;
        }
        /* Detect inline code with programming syntax: `foo(x)` / `a->b` / `x = 1` */
        if (ch == '`' && (i + 1u >= len || s[i + 1u] != '`')) {
            size_t j = i + 1u;
            bool code_punct = false;
            while (j < len && j < i + 96u && s[j] != '`' && s[j] != '\n') {
                char c = s[j];
                if (c == '(' || c == ')' || c == '{' || c == '}' ||
                    c == ';' || c == '=' || c == '[' || c == ']') {
                    code_punct = true;
                }
                j++;
            }
            if (j < len && s[j] == '`' && code_punct) {
                st->has_inline_code_syntax = true;
            }
        }
        /* Detect LaTeX math markers */
        if (i + 1u < len &&
            ((ch == '$' && s[i + 1u] == '$') ||
             (ch == '\\' && (s[i + 1u] == '[' || s[i + 1u] == ']' ||
                             s[i + 1u] == '(' || s[i + 1u] == ')')))) {
            st->has_latex_math = true;
        }
        /* Detect raw operators ->, ::, &&, ||, !=, ==, <=, >= */
        if (i + 1u < len) {
            char b = s[i + 1u];
            if ((ch == '-' && b == '>') || (ch == ':' && b == ':') ||
                (ch == '&' && b == '&') || (ch == '|' && b == '|') ||
                (ch == '!' && b == '=') || (ch == '=' && b == '=') ||
                (ch == '<' && b == '=') || (ch == '>' && b == '=')) {
                if ((ch == '<' && b == '=') || (ch == '>' && b == '=') ||
                    (ch == '!' && b == '=') || (ch == '=' && b == '=')) {
                    st->has_ascii_math_expr = true;
                } else {
                    st->has_raw_code_syntax = true;
                }
            }
        }
        /* Detect numbered multi-part prompts: (1) ... (2) or 1. ... 2. or 1) ... 2) */
        if ((i == 0u || s[i - 1u] == ' ' || s[i - 1u] == '\n' || s[i - 1u] == '(') &&
            i + 1u < len) {
            if (ch == '1' && (s[i + 1u] == ')' || s[i + 1u] == '.')) {
                seen_part1 = true;
            } else if (ch == '2' && (s[i + 1u] == ')' || s[i + 1u] == '.') && seen_part1) {
                seen_part2 = true;
            }
        }
        /* Detect ASCII arithmetic on non-normalized middle slices (normalized slices
         * also run er_detect_math_expr_slice(st.norm, st.norm_len) to catch Arabic-Indic
         * digits and U+066A '٪' uniformly!). */
        if (!append_norm && (ch == '+' || ch == '*' || ch == '^' || ch == '=' || ch == '/' || ch == '%' ||
            (ch == '-' && i > 0u && s[i - 1u] == ' ' && i + 1u < len && s[i + 1u] == ' '))) {
            if (!er_is_near_url_or_path(s, len, i)) {
                size_t l = i;
                while (l > 0u && s[l - 1u] == ' ') l--;
                size_t r = i + 1u;
                while (r < len && s[r] == ' ') r++;
                unsigned char lc = (l > 0u) ? (unsigned char)s[l - 1u] : 0u;
                unsigned char rc = (r < len) ? (unsigned char)s[r] : 0u;
                if (ch == '^' && (er_is_digit_ascii(lc) || er_is_alpha_ascii(lc) || lc == ')') &&
                    (er_is_digit_ascii(rc) || er_is_alpha_ascii(rc) || rc == '{' || rc == '(' || rc == '-')) {
                    st->has_ascii_math_expr = true;
                } else if (ch == '%' && er_is_digit_ascii(lc)) {
                    st->has_ascii_math_expr = true;
                } else if (ch == '-' && er_is_digit_ascii(lc) && er_is_digit_ascii(rc)) {
                    st->has_ascii_math_expr = true;
                } else if ((ch == '*' || ch == '+' || ch == '=') &&
                           (er_is_digit_ascii(lc) || lc == ')' ||
                            (l >= 1u && er_is_alpha_ascii(lc) &&
                             (l == 1u || !er_is_alpha_ascii((unsigned char)s[l - 2u])))) &&
                           (er_is_digit_ascii(rc) || rc == '(' || rc == '-' ||
                            (er_is_alpha_ascii(rc) && (r + 1u >= len || !er_is_alpha_ascii((unsigned char)s[r + 1u]))))) {
                    st->has_ascii_math_expr = true;
                } else if (ch == '/' && er_is_digit_ascii(lc) && er_is_digit_ascii(rc)) {
                    st->has_ascii_math_expr = true;
                }
            }
        }

        if (ch == '\n') st->line_count++;
        if (ch == ';')  st->semicolon_count++;
        if (ch == '{')  open_braces++;
        if (ch == '}' && open_braces > 0u) {
            open_braces--;
            st->brace_pairs++;
        }

        uint32_t cp = 0u;
        size_t adv = er_utf8_decode((const uint8_t *)(s + i), len - i, &cp, &st->malformed_utf8);
        i += adv;
        st->char_count++;

        /* Embedded NUL byte inside explicit prompt_len: flag malformed (fail-upward)
         * and emit space into norm[] so subsequent bytes are NEVER truncated from scans. */
        if (cp == 0u) {
            st->malformed_utf8 = true;
            in_word = false;
            if (append_norm && !prev_space && st->norm_len + 1u < norm_limit) {
                st->norm[st->norm_len++] = ' ';
                prev_space = true;
            }
            continue;
        }

        if (cp == (uint32_t)'?' || cp == 0x061Fu) st->question_marks++;
        if (er_cp_is_unicode_math(cp)) st->has_unicode_math = true;

        bool is_ar = er_cp_is_arabic(cp);
        if (is_ar && !er_cp_is_arabic_diacritic_or_tatweel(cp) &&
            !(cp >= 0x0660u && cp <= 0x0669u) && !(cp >= 0x06F0u && cp <= 0x06F9u) &&
            cp != 0x060Cu && cp != 0x061Bu && cp != 0x061Fu) {
            st->arabic_chars++;
        } else if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) {
            st->latin_chars++;
        } else if ((cp >= '0' && cp <= '9') ||
                   (cp >= 0x0660u && cp <= 0x0669u) ||
                   (cp >= 0x06F0u && cp <= 0x06F9u)) {
            st->digit_chars++;
        }

        bool wc = er_cp_is_word_char(cp);
        if (wc && !in_word) {
            st->word_count++;
            in_word = true;
        } else if (!wc) {
            in_word = false;
        }

        if (!append_norm) continue;
        if (er_cp_is_arabic_diacritic_or_tatweel(cp)) continue;

        if (er_cp_is_space(cp)) {
            if (!prev_space && st->norm_len + 1u < norm_limit) {
                st->norm[st->norm_len++] = ' ';
                prev_space = true;
            }
            continue;
        }

        uint32_t ncp = er_normalize_cp(cp);
        if (ncp == (uint32_t)' ') {
            if (!prev_space && st->norm_len + 1u < norm_limit) {
                st->norm[st->norm_len++] = ' ';
                prev_space = true;
            }
            continue;
        }
        if (st->norm_len + 5u < norm_limit) {
            size_t wrote = er_utf8_encode(ncp, st->norm + st->norm_len, norm_limit - st->norm_len - 2u);
            st->norm_len += wrote;
            prev_space = false;
        }
    }

    if (seen_part1 && seen_part2) {
        st->has_numbered_parts = true;
    }
    if (st->brace_pairs >= 1u && st->semicolon_count >= 1u) {
        st->has_raw_code_syntax = true;
    }
}

/* =========================================================================
 * 5. Curated Bilingual Cue Tables (Canonical Normalized UTF-8)
 * ========================================================================= */

static const char *const kXHighExplicitEn[] = {
    "think deeply", "think very carefully", "think hard", "maximum effort",
    "max effort", "extra high", "xhigh", "deepest reasoning",
    "exhaustive analysis", "deep dive analysis"
};

static const char *const kXHighExplicitAr[] = {
    "\xd9\x81\xd9\x83\xd8\xb1 \xd8\xa8\xd8\xb9\xd9\x85\xd9\x82",                 /* فكر بعمق */
    "\xd9\x81\xd9\x83\xd8\xb1 \xd8\xac\xd9\x8a\xd8\xaf\xd8\xa7",                 /* فكر جيدا */
    "\xd8\xaa\xd9\x81\xd9\x83\xd9\x8a\xd8\xb1 \xd8\xb9\xd9\x85\xd9\x8a\xd9\x82", /* تفكير عميق */
    "\xd8\xa8\xd8\xb9\xd9\x85\xd9\x82 \xd8\xb4\xd8\xaf\xd9\x8a\xd8\xaf",         /* بعمق شديد */
    "\xd8\xa7\xd9\x82\xd8\xb5\xd9\x8a \xd8\xac\xd9\x87\xd8\xaf",                 /* اقصي جهد */
    "\xd8\xaa\xd8\xad\xd9\x84\xd9\x8a\xd9\x84 \xd9\x85\xd8\xb9\xd9\x85\xd9\x82 \xd8\xac\xd8\xaf\xd8\xa7" /* تحليل معمق جدا */
};

static const char *const kXHighOlympiadEn[] = {
    "olympiad", "imo", "aime", "putnam", "usamo",
    "rigorous proof", "formal proof", "complete proof",
    "prove formally", "prove by induction", "prove by contradiction",
    "mathematical induction", "fermat", "riemann", "diophantine",
    "pigeonhole principle", "ramsey", "number theory proof",
    "bijection proof", "np-complete", "np-hard", "halting problem"
};

static const char *const kXHighFormalEn[] = {
    "formal verification", "formally verify", "model checking",
    "lean 4", "lean4", "coq", "isabelle", "tla+", "cbmc",
    "hoare logic", "loop invariant", "soundness proof",
    "completeness proof", "satisfiability", "smt solver", "z3"
};

static const char *const kXHighMultiFileEn[] = {
    "multi-file", "multifile", "entire codebase", "full compiler",
    "write a compiler", "operating system kernel", "distributed consensus",
    "implement raft", "implement paxos", "b-tree storage engine",
    "from-scratch database", "end-to-end architecture"
};

static const char *const kXHighAr[] = {
    "\xd8\xa7\xd9\x88\xd9\x84\xd9\x85\xd8\xa8\xd9\x8a\xd8\xa7\xd8\xaf",                                 /* اولمبياد */
    "\xd8\xa7\xd8\xab\xd8\xa8\xd8\xa7\xd8\xaa \xd8\xb1\xd9\x8a\xd8\xa7\xd8\xb6\xd9\x8a",                 /* اثبات رياضي */
    "\xd8\xa7\xd8\xab\xd8\xa8\xd8\xaa \xd8\xb1\xd9\x8a\xd8\xa7\xd8\xb6\xd9\x8a\xd8\xa7",                 /* اثبت رياضيا */
    "\xd8\xa8\xd8\xb1\xd9\x87\xd9\x86 \xd8\xb1\xd9\x8a\xd8\xa7\xd8\xb6\xd9\x8a\xd8\xa7",                 /* برهن رياضيا */
    "\xd8\xa8\xd8\xb1\xd9\x87\xd8\xa7\xd9\x86 \xd8\xb1\xd9\x8a\xd8\xa7\xd8\xb6\xd9\x8a",                 /* برهان رياضي */
    "\xd8\xa8\xd8\xa7\xd9\x84\xd8\xa7\xd8\xb3\xd8\xaa\xd9\x82\xd8\xb1\xd8\xa7\xd8\xa1",                 /* بالاستقراء */
    "\xd8\xa7\xd9\x84\xd8\xa7\xd8\xb3\xd8\xaa\xd9\x82\xd8\xb1\xd8\xa7\xd8\xa1 \xd8\xa7\xd9\x84\xd8\xb1\xd9\x8a\xd8\xa7\xd8\xb6\xd9\x8a", /* الاستقراء الرياضي */
    "\xd8\xa8\xd8\xa7\xd9\x84\xd8\xaa\xd9\x86\xd8\xa7\xd9\x82\xd8\xb6",                                 /* بالتناقض */
    "\xd8\xaa\xd8\xad\xd9\x82\xd9\x82 \xd8\xb1\xd8\xb3\xd9\x85\xd9\x8a",                                 /* تحقق رسمي */
    "\xd8\xa7\xd8\xab\xd8\xa8\xd8\xa7\xd8\xaa \xd8\xb1\xd8\xb3\xd9\x85\xd9\x8a",                         /* اثبات رسمي */
    "\xd9\x85\xd8\xaa\xd8\xb9\xd8\xaf\xd8\xaf \xd8\xa7\xd9\x84\xd9\x85\xd9\x84\xd9\x81\xd8\xa7\xd8\xaa"  /* متعدد الملفات */
};

static const char *const kLatexBackslashSubstr[] = {
    "\\frac", "\\sum", "\\int", "\\sqrt", "\\lim", "\\begin{",
    "\\forall", "\\exists", "\\leq", "\\geq", "\\neq", "\\implies",
    "\\iff", "\\times", "\\cdot", "\\equiv", "\\pmod", "\\binom"
};

static const char *const kMathParenSubstr[] = {
    "sin(", "cos(", "tan(", "log(", "ln(", "sqrt(", "f(x)", "g(x)"
};

static const char *const kRawCodeParenSubstr[] = {
    "malloc(", "free(", "fn main(", "int main(", "console.log(",
    "printf(", "traceback (most recent"
};

static const char *const kRawCodeWordPhrases[] = {
    "async def", "typedef", "public static", "pub fn", "nullptr",
    "select * from", "create table", "inner join", "left join",
    "group by", "nullpointerexception", "assertionerror",
    "segmentation fault", "sigsegv"
};

static const char *const kMathKeywordsEn[] = {
    "prove", "proof", "calculate", "compute", "solve", "equation",
    "inequality", "derivative", "integral", "matrix", "eigenvalue",
    "determinant", "probability", "combinatorics", "permutation",
    "combination", "binomial", "factorial", "logarithm", "polynomial",
    "quadratic", "hypotenuse", "theorem", "lemma", "corollary",
    "modulo", "modulus", "prime", "primes", "gcd", "lcm", "divisor",
    "irrational", "converge", "diverge", "eigen", "laplace", "fourier",
    "differential", "bayes", "variance", "standard deviation",
    "compound interest", "molarity", "stoichiometry", "kinematics",
    "velocity", "acceleration", "voltage", "resistance", "ohm",
    "sqrt", "arctan", "arcsin", "arccos", "recurrence", "asymptotic"
};

static const char *const kCodeDebugEn[] = {
    "debug", "bug", "bugs", "crash", "crashes", "crashing", "segfault",
    "stack trace", "stacktrace", "traceback", "exception", "deadlock",
    "race condition", "memory leak", "use-after-free", "buffer overflow",
    "undefined behavior", "troubleshoot", "root cause", "failing test",
    "why does this fail", "why is this failing", "fix this code",
    "fix the error", "compile error", "linker error", "valgrind",
    "asan", "ubsan", "sanitizer"
};

static const char *const kCodeArchEn[] = {
    "refactor", "architecture", "architect", "system design",
    "design a system", "concurrency", "concurrent", "lock-free",
    "wait-free", "thread-safe", "mutex", "atomic", "semaphore",
    "distributed", "sharding", "microservice", "microservices",
    "kubernetes", "security audit", "vulnerability", "exploit",
    "sql injection", "xss", "csrf", "cryptography", "cipher",
    "time complexity", "space complexity", "big-o", "algorithm",
    "dynamic programming", "dijkstra", "segment tree", "red-black",
    "avl tree", "trie", "suffix automaton", "compiler", "kernel",
    "assembly", "hvx", "simd", "neon", "cuda", "triton", "verilog",
    "fpga", "cache-line", "memory ordering", "open addressing",
    "hash table", "ring buffer", "scheduler", "allocator"
};

static const char *const kNegationEn[] = {
    "not", "don't", "do not", "doesn't", "does not", "didn't", "did not",
    "never", "without", "except", "unless", "neither", "nor",
    "cannot", "can't", "won't", "wouldn't", "shouldn't", "mustn't",
    "none of", "other than", "excluding", "avoid", "forbid", "forbidden",
    "must not", "should not", "no longer", "false", "incorrect",
    "wrong", "contradict", "contradiction", "contrary", "instead of",
    "rather than", "nothing", "nobody", "nowhere"
};

/* Arabic negation particles (EXACT word boundaries to avoid false hits like السلام!) */
static const char *const kNegationArExact[] = {
    "\xd9\x84\xd8\xa7",                 /* لا */
    "\xd9\x88\xd9\x84\xd8\xa7",         /* ولا */
    "\xd9\x81\xd9\x84\xd8\xa7",         /* فلا */
    "\xd9\x84\xd9\x85",                 /* لم */
    "\xd9\x88\xd9\x84\xd9\x85",         /* ولم */
    "\xd9\x84\xd9\x86",                 /* لن */
    "\xd9\x88\xd9\x84\xd9\x86",         /* ولن */
    "\xd8\xa7\xd9\x84\xd8\xa7",         /* الا */
    "\xd8\xaf\xd9\x88\xd9\x86",         /* دون */
    "\xd8\xa8\xd8\xaf\xd9\x88\xd9\x86", /* بدون */
    "\xd9\x84\xd9\x8a\xd8\xb3",         /* ليس */
    "\xd9\x84\xd9\x8a\xd8\xb3\xd8\xaa", /* ليست */
    "\xd8\xba\xd9\x8a\xd8\xb1",         /* غير */
    "\xd8\xb9\xd8\xaf\xd8\xa7",         /* عدا */
    "\xd9\x85\xd8\xa7 \xd8\xb9\xd8\xaf\xd8\xa7", /* ما عدا */
    "\xd8\xa8\xd8\xa7\xd8\xb3\xd8\xaa\xd8\xab\xd9\x86\xd8\xa7\xd8\xa1", /* باستثناء */
    "\xd9\x85\xd9\x85\xd9\x86\xd9\x88\xd8\xb9", /* ممنوع */
    "\xd8\xaa\xd8\xac\xd9\x86\xd8\xa8", /* تجنب */
    "\xd8\xae\xd8\xb7\xd8\xa7",         /* خطا */
    "\xd8\xaa\xd9\x86\xd8\xa7\xd9\x82\xd8\xb6", /* تناقض */
    "\xd8\xb9\xd9\x83\xd8\xb3"          /* عكس */
};

static const char *const kMultiHopEn[] = {
    "why", "compare", "contrast", "difference between", "trade-off",
    "tradeoff", "pros and cons", "analyze", "analyse", "analysis",
    "evaluate", "critique", "justify", "derive", "deduce", "infer",
    "if and only if", "iff", "given that", "assuming", "suppose",
    "therefore", "hence", "consequently", "step by step", "step-by-step",
    "at least", "at most", "constraint", "constraints", "subject to",
    "satisfying", "must satisfy", "what if", "how many",
    "which of the following", "puzzle", "riddle", "paradox",
    "fallacy", "syllogism", "logic", "logical", "taller than",
    "older than", "faster than", "heavier than", "cheaper than",
    "mislabeled", "truth teller", "liar", "knights and knaves",
    "both", "respectively", "in order to", "optimize", "optimal"
};

/* Mandatory Arabic reasoning cues (أثبت، احسب، حلل، قارن، لماذا، كود، خطأ برمجي + stems) */
static const char *const kArabicReasoningExact[] = {
    "\xd8\xa7\xd8\xab\xd8\xa8\xd8\xaa",         /* اثبت (أثبت) */
    "\xd8\xa7\xd8\xab\xd8\xa8\xd8\xa7\xd8\xaa", /* اثبات (إثبات) */
    "\xd8\xa8\xd8\xb1\xd9\x87\xd9\x86",         /* برهن */
    "\xd8\xa8\xd8\xb1\xd9\x87\xd8\xa7\xd9\x86", /* برهان */
    "\xd8\xa7\xd8\xad\xd8\xb3\xd8\xa8",         /* احسب (أحسب) */
    "\xd8\xad\xd8\xb3\xd8\xa7\xd8\xa8",         /* حساب */
    "\xd8\xad\xd9\x84\xd9\x84",                 /* حلل */
    "\xd8\xaa\xd8\xad\xd9\x84\xd9\x8a\xd9\x84", /* تحليل */
    "\xd9\x82\xd8\xa7\xd8\xb1\xd9\x86",         /* قارن */
    "\xd9\x85\xd9\x82\xd8\xa7\xd8\xb1\xd9\x86\xd9\x87", /* مقارنه (مقارنة) */
    "\xd9\x84\xd9\x85\xd8\xa7\xd8\xb0\xd8\xa7", /* لماذا */
    "\xd9\x83\xd9\x88\xd8\xaf",                 /* كود */
    "\xd8\xa7\xd9\x83\xd9\x88\xd8\xa7\xd8\xaf", /* اكواد */
    "\xd8\xae\xd8\xb7\xd8\xa7 \xd8\xa8\xd8\xb1\xd9\x85\xd8\xac\xd9\x8a", /* خطا برمجي */
    "\xd8\xa7\xd8\xae\xd8\xb7\xd8\xa7\xd8\xa1 \xd8\xa8\xd8\xb1\xd9\x85\xd8\xac\xd9\x8a\xd9\x87", /* اخطاء برمجيه */
    "\xd8\xae\xd8\xb7\xd8\xa7 \xd8\xa7\xd9\x84\xd8\xa8\xd8\xb1\xd9\x85\xd8\xac\xd9\x8a", /* خطا البرمجي */
    "\xd8\xa7\xd9\x84\xd8\xae\xd8\xb7\xd8\xa7 \xd8\xa7\xd9\x84\xd8\xa8\xd8\xb1\xd9\x85\xd8\xac\xd9\x8a", /* الخطا البرمجي */
    "\xd9\x85\xd8\xb4\xd9\x83\xd9\x84\xd9\x87 \xd8\xa8\xd8\xb1\xd9\x85\xd8\xac\xd9\x8a\xd9\x87", /* مشكله برمجيه */
    "\xd8\xa8\xd8\xb1\xd9\x85\xd8\xac\xd9\x8a", /* برمجي */
    "\xd8\xa8\xd8\xb1\xd9\x85\xd8\xac\xd9\x87", /* برمجه */
    "\xd8\xa8\xd8\xb1\xd9\x85\xd8\xac",         /* برمج */
    "\xd8\xae\xd9\x88\xd8\xa7\xd8\xb1\xd8\xb2\xd9\x85\xd9\x8a\xd9\x87", /* خوارزميه */
    "\xd8\xae\xd9\x88\xd8\xa7\xd8\xb1\xd8\xb2\xd9\x85\xd9\x8a\xd8\xa7\xd8\xaa", /* خوارزميات */
    "\xd8\xaf\xd8\xa7\xd9\x84\xd9\x87",         /* داله */
    "\xd8\xab\xd8\xba\xd8\xb1\xd9\x87",         /* ثغره */
    "\xd8\xa7\xd8\xb3\xd8\xaa\xd9\x86\xd8\xaa\xd8\xac", /* استنتج */
    "\xd8\xa7\xd8\xb3\xd8\xaa\xd9\x86\xd8\xaa\xd8\xa7\xd8\xac", /* استنتاج */
    "\xd8\xa7\xd8\xb3\xd8\xaa\xd9\x86\xd8\xa8\xd8\xb7", /* استنبط */
    "\xd8\xa8\xd8\xb1\xd8\xb1",                 /* برر */
    "\xd8\xb9\xd9\x84\xd9\x84",                 /* علل */
    "\xd9\x86\xd8\xa7\xd9\x82\xd8\xb4",         /* ناقش */
    "\xd9\x82\xd9\x8a\xd9\x85",                 /* قيم */
    "\xd8\xaa\xd9\x82\xd9\x8a\xd9\x8a\xd9\x85", /* تقييم */
    "\xd8\xa7\xd9\x86\xd9\x82\xd8\xaf",         /* انقد */
    "\xd9\x85\xd8\xb9\xd8\xa7\xd8\xaf\xd9\x84\xd9\x87", /* معادله */
    "\xd9\x85\xd8\xb9\xd8\xa7\xd8\xaf\xd9\x84\xd8\xa7\xd8\xaa", /* معادلات */
    "\xd8\xa7\xd8\xad\xd8\xaa\xd9\x85\xd8\xa7\xd9\x84", /* احتمال */
    "\xd8\xa7\xd8\xad\xd8\xaa\xd9\x85\xd8\xa7\xd9\x84\xd9\x8a\xd9\x87", /* احتماليه */
    "\xd8\xaa\xd9\x83\xd8\xa7\xd9\x85\xd9\x84", /* تكامل */
    "\xd8\xaa\xd9\x81\xd8\xa7\xd8\xb6\xd9\x84", /* تفاضل */
    "\xd9\x85\xd8\xb4\xd8\xaa\xd9\x82\xd9\x87", /* مشتقه */
    "\xd9\x85\xd8\xb5\xd9\x81\xd9\x88\xd9\x81\xd9\x87", /* مصفوفه */
    "\xd9\x85\xd8\xab\xd9\x84\xd8\xab",         /* مثلث */
    "\xd8\xb2\xd8\xa7\xd9\x88\xd9\x8a\xd9\x87", /* زاويه */
    "\xd8\xac\xd8\xb0\xd8\xb1",                 /* جذر */
    "\xd9\x84\xd9\x88\xd8\xba\xd8\xa7\xd8\xb1\xd9\x8a\xd8\xaa\xd9\x85", /* لوغاريتم */
    "\xd9\x84\xd8\xba\xd8\xb2",                 /* لغز */
    "\xd8\xa7\xd9\x81\xd8\xaa\xd8\xb1\xd8\xb6", /* افترض */
    "\xd8\xa8\xd8\xa7\xd9\x81\xd8\xaa\xd8\xb1\xd8\xa7\xd8\xb6", /* بافتراض */
    "\xd8\xa7\xd9\x84\xd9\x81\xd8\xb1\xd9\x82 \xd8\xa8\xd9\x8a\xd9\x86", /* الفرق بين */
    "\xd9\x85\xd8\xa7 \xd8\xb3\xd8\xa8\xd8\xa8", /* ما سبب */
    "\xd9\x85\xd8\xa7 \xd8\xa7\xd8\xb3\xd8\xa8\xd8\xa7\xd8\xa8", /* ما اسباب */
    "\xd9\x85\xd8\xa7\xd8\xb0\xd8\xa7 \xd9\x84\xd9\x88", /* ماذا لو */
    "\xd9\x85\xd8\xa7 \xd9\x86\xd8\xa7\xd8\xaa\xd8\xac", /* ما ناتج */
    "\xd9\x83\xd9\x85 \xd9\x8a\xd8\xb3\xd8\xa7\xd9\x88\xd9\x8a", /* كم يساوي */
    "\xd9\x83\xd9\x85 \xd8\xb9\xd8\xaf\xd8\xaf", /* كم عدد */
    "\xd9\x85\xd8\xb2\xd8\xa7\xd9\x8a\xd8\xa7 \xd9\x88\xd8\xb9\xd9\x8a\xd9\x88\xd8\xa8", /* مزايا وعيوب */
    "\xd8\xae\xd8\xb7\xd9\x88\xd9\x87 \xd8\xa8\xd8\xae\xd8\xb7\xd9\x88\xd9\x87" /* خطوه بخطوه */
};

static const char *const kDomainNuanceEn[] = {
    "legal", "contract", "clause", "liability", "indemnity", "indemnification",
    "statute", "jurisdiction", "compliance", "gdpr", "hipaa", "antitrust",
    "patent", "tort", "arbitration", "fiduciary", "breach of contract",
    "medical", "diagnosis", "differential diagnosis", "symptom", "symptoms",
    "dosage", "contraindication", "drug interaction", "pathology", "clinical",
    "prognosis", "pharmacology", "ecg", "mri", "biopsy", "hypertension",
    "financial modeling", "valuation", "arbitrage", "risk analysis",
    "tax liability", "regulatory"
};

static const char *const kDomainNuanceAr[] = {
    "\xd9\x82\xd8\xa7\xd9\x86\xd9\x88\xd9\x86",         /* قانون */
    "\xd9\x82\xd8\xa7\xd9\x86\xd9\x88\xd9\x86\xd9\x8a", /* قانوني */
    "\xd8\xb9\xd9\x82\xd8\xaf",                         /* عقد */
    "\xd8\xa8\xd9\x86\xd8\xaf",                         /* بند */
    "\xd9\x84\xd8\xa7\xd9\x8a\xd8\xad\xd9\x87",         /* لايحه */
    "\xd8\xaa\xd8\xb4\xd8\xb1\xd9\x8a\xd8\xb9",         /* تشريع */
    "\xd9\x85\xd8\xb3\xd9\x88\xd9\x88\xd9\x84\xd9\x8a\xd9\x87", /* مسووليه */
    "\xd9\x86\xd8\xb2\xd8\xa7\xd8\xb9",                 /* نزاع */
    "\xd9\x81\xd9\x82\xd9\x87",                         /* فقه */
    "\xd8\xb4\xd8\xb1\xd8\xb9\xd9\x8a",                 /* شرعي */
    "\xd8\xb7\xd8\xa8\xd9\x8a",                         /* طبي */
    "\xd8\xaa\xd8\xb4\xd8\xae\xd9\x8a\xd8\xb5",         /* تشخيص */
    "\xd8\xa7\xd8\xb9\xd8\xb1\xd8\xa7\xd8\xb6",         /* اعراض */
    "\xd8\xac\xd8\xb1\xd8\xb9\xd9\x87",                 /* جرعه */
    "\xd8\xaf\xd9\x88\xd8\xa7\xd8\xa1",                 /* دواء */
    "\xd8\xaf\xd9\x88\xd8\xa7\xd9\x8a\xd9\x8a\xd9\x87", /* دواييه */
    "\xd8\xb9\xd9\x84\xd8\xa7\xd8\xac",                 /* علاج */
    "\xd8\xb3\xd8\xb1\xd9\x8a\xd8\xb1\xd9\x8a",         /* سريري */
    "\xd8\xa7\xd8\xb9\xd8\xb1\xd8\xa7\xd8\xa8",         /* اعراب */
    "\xd8\xa7\xd8\xb9\xd8\xb1\xd8\xa7\xd8\xa8\xd8\xa7", /* اعرابا */
    "\xd8\xa7\xd8\xb9\xd8\xb1\xd8\xa8",                 /* اعرب */
    "\xd8\xa8\xd9\x84\xd8\xa7\xd8\xba\xd9\x87",         /* بلاغه */
    "\xd8\xa8\xd9\x84\xd8\xa7\xd8\xba\xd9\x8a\xd9\x87", /* بلاغيه */
    "\xd8\xa7\xd8\xb3\xd8\xaa\xd8\xb9\xd8\xa7\xd8\xb1\xd9\x87", /* استعاره */
    "\xd9\x83\xd9\x86\xd8\xa7\xd9\x8a\xd9\x87",         /* كنايه */
    "\xd8\xb9\xd8\xb1\xd9\x88\xd8\xb6",                 /* عروض */
    "\xd8\xa8\xd8\xad\xd8\xb1 \xd8\xb4\xd8\xb9\xd8\xb1\xd9\x8a", /* بحر شعري */
    "\xd9\x81\xd8\xb1\xd9\x88\xd9\x82 \xd9\x84\xd8\xba\xd9\x88\xd9\x8a\xd9\x87", /* فروق لغويه */
    "\xd8\xac\xd8\xaf\xd9\x88\xd9\x8a",                 /* جدوي */
    "\xd9\x85\xd8\xae\xd8\xa7\xd8\xb7\xd8\xb1"          /* مخاطر */
};

static const char *const kMultiToolPlanEn[] = {
    "multi-step", "multistep", "workflow", "orchestrate", "pipeline",
    "automate", "agentic", "plan a", "execution plan", "step 1",
    "first check", "and then", "then verify", "cross-reference",
    "reconcile", "end-to-end"
};

static const char *const kMultiToolPlanAr[] = {
    "\xd8\xae\xd8\xb7\xd9\x87 \xd8\xb9\xd9\x85\xd9\x84",                 /* خطه عمل */
    "\xd9\x85\xd8\xaa\xd8\xb9\xd8\xaf\xd8\xaf \xd8\xa7\xd9\x84\xd8\xae\xd8\xb7\xd9\x88\xd8\xa7\xd8\xaa", /* متعدد الخطوات */
    "\xd8\xab\xd9\x85 \xd8\xaa\xd8\xad\xd9\x82\xd9\x82",                 /* ثم تحقق */
    "\xd8\xa7\xd9\x88\xd9\x84\xd8\xa7",                                 /* اولا */
    "\xd8\xab\xd8\xa7\xd9\x86\xd9\x8a\xd8\xa7"                          /* ثانيا */
};

/* Verbal Arabic reasoning stems allowing attached object pronouns (-ه/-ها/-هم/-هن/-نا/-ك/-كم) */
static const char *const kArabicReasoningVerbal[] = {
    "\xd8\xa7\xd8\xab\xd8\xa8\xd8\xaa",         /* اثبت */
    "\xd8\xa8\xd8\xb1\xd9\x87\xd9\x86",         /* برهن */
    "\xd8\xa7\xd8\xad\xd8\xb3\xd8\xa8",         /* احسب */
    "\xd8\xad\xd9\x84\xd9\x84",                 /* حلل */
    "\xd9\x82\xd8\xa7\xd8\xb1\xd9\x86",         /* قارن */
    "\xd8\xa7\xd8\xb3\xd8\xaa\xd9\x86\xd8\xaa\xd8\xac", /* استنتج */
    "\xd8\xa7\xd8\xb3\xd8\xaa\xd9\x86\xd8\xa8\xd8\xb7", /* استنبط */
    "\xd8\xa8\xd8\xb1\xd8\xb1",                 /* برر */
    "\xd8\xb9\xd9\x84\xd9\x84",                 /* علل */
    "\xd9\x86\xd8\xa7\xd9\x82\xd8\xb4",         /* ناقش */
    "\xd9\x82\xd9\x8a\xd9\x85",                 /* قيم */
    "\xd8\xa7\xd9\x86\xd9\x82\xd8\xaf",         /* انقد */
    "\xd8\xa7\xd8\xb9\xd8\xb1\xd8\xa8",         /* اعرب */
    "\xd8\xa8\xd8\xb1\xd9\x85\xd8\xac"          /* برمج */
};

/* Pure-greeting vocabulary: EASY_GREETING fires ONLY when EVERY word in the turn
 * belongs to this closed pleasantry vocabulary (blocks "OK, fix it", "Hi, what do you think?"). */
static const char *const kPureGreetingVocabEn[] = {
    "hi", "hello", "hey", "there", "good", "morning", "afternoon", "evening",
    "night", "thanks", "thank", "you", "so", "much", "thx", "bye", "goodbye",
    "see", "tomorrow", "later", "how", "are", "doing", "today", "nice", "to",
    "meet", "ok", "okay", "great", "sure", "please", "friend", "my"
};

static const char *const kPureGreetingVocabAr[] = {
    "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7",         /* مرحبا */
    "\xd8\xa7\xd9\x87\xd9\x84\xd8\xa7",                 /* اهلا */
    "\xd9\x88\xd8\xb3\xd9\x87\xd9\x84\xd8\xa7",         /* وسهلا */
    "\xd8\xa7\xd9\x84\xd8\xb3\xd9\x84\xd8\xa7\xd9\x85", /* السلام */
    "\xd8\xb9\xd9\x84\xd9\x8a\xd9\x83\xd9\x85",         /* عليكم */
    "\xd9\x88\xd8\xb1\xd8\xad\xd9\x85\xd9\x87",         /* ورحمه */
    "\xd8\xa7\xd9\x84\xd9\x84\xd9\x87",                 /* الله */
    "\xd9\x88\xd8\xa8\xd8\xb1\xd9\x83\xd8\xa7\xd8\xaa\xd9\x87", /* وبركاته */
    "\xd8\xb5\xd8\xa8\xd8\xa7\xd8\xad",                 /* صباح */
    "\xd9\x85\xd8\xb3\xd8\xa7\xd8\xa1",                 /* مساء */
    "\xd8\xa7\xd9\x84\xd8\xae\xd9\x8a\xd8\xb1",         /* الخير */
    "\xd8\xa7\xd9\x84\xd9\x86\xd9\x88\xd8\xb1",         /* النور */
    "\xd8\xb4\xd9\x83\xd8\xb1\xd8\xa7",                 /* شكرا */
    "\xd8\xac\xd8\xb2\xd9\x8a\xd9\x84\xd8\xa7",         /* جزيلا */
    "\xd9\x84\xd9\x83",                                 /* لك */
    "\xd8\xac\xd8\xb2\xd8\xa7\xd9\x83",                 /* جزاك */
    "\xd8\xae\xd9\x8a\xd8\xb1\xd8\xa7",                 /* خيرا */
    "\xd9\x83\xd9\x8a\xd9\x81",                         /* كيف */
    "\xd8\xad\xd8\xa7\xd9\x84\xd9\x83",                 /* حالك */
    "\xd8\xa7\xd9\x84\xd9\x8a\xd9\x88\xd9\x85",         /* اليوم */
    "\xd9\x85\xd8\xb9",                                 /* مع */
    "\xd8\xa7\xd9\x84\xd8\xb3\xd9\x84\xd8\xa7\xd9\x85\xd9\x87", /* السلامه */
    "\xd9\x87\xd9\x84\xd8\xa7",                         /* هلا */
    "\xd8\xb4\xd9\x84\xd9\x88\xd9\x86\xd9\x83",         /* شلونك */
    "\xd8\xa7\xd8\xb2\xd9\x8a\xd9\x83",                 /* ازيك */
    "\xd8\xaa\xd9\x85\xd8\xa7\xd9\x85",                 /* تمام */
    "\xd9\x8a\xd8\xb9\xd8\xb7\xd9\x8a\xd9\x83",         /* يعطيك */
    "\xd8\xa7\xd9\x84\xd8\xb9\xd8\xa7\xd9\x81\xd9\x8a\xd9\x87", /* العافيه */
    "\xd9\x85\xd9\x85\xd8\xaa\xd8\xa7\xd8\xb2",         /* ممتاز */
    "\xd9\x8a\xd8\xa7"                                  /* يا */
};

static bool er_word_in_list(const char *w, size_t wlen,
                            const char *const *list, size_t count) {
    for (size_t i = 0u; i < count; i++) {
        if (strlen(list[i]) == wlen && memcmp(w, list[i], wlen) == 0) {
            return true;
        }
    }
    return false;
}

static bool er_is_pure_greeting_turn(const er_scan_state_t *st) {
    if (st->word_count == 0u || st->word_count > 8u || st->digit_chars > 0u) return false;
    const char *s = st->norm;
    size_t n = st->norm_len;
    size_t i = 0u;
    while (i < n) {
        while (i < n && er_byte_is_sep((unsigned char)s[i])) i++;
        if (i >= n) break;
        size_t wstart = i;
        while (i < n && !er_byte_is_sep((unsigned char)s[i])) i++;
        size_t wlen = i - wstart;
        bool ok = false;
        if ((unsigned char)s[wstart] < 0x80u) {
            ok = er_word_in_list(s + wstart, wlen, kPureGreetingVocabEn,
                                 sizeof(kPureGreetingVocabEn) / sizeof(kPureGreetingVocabEn[0]));
        } else {
            ok = er_word_in_list(s + wstart, wlen, kPureGreetingVocabAr,
                                 sizeof(kPureGreetingVocabAr) / sizeof(kPureGreetingVocabAr[0]));
        }
        if (!ok) return false;
    }
    return true;
}

/* ---- High-Confidence OFF Fast-Path Tables ---- */
static const char *const kOffGreetingEn[] = {
    "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
    "good night", "thanks", "thank you", "thx", "bye", "goodbye",
    "see you", "how are you", "nice to meet you", "ok", "okay", "great"
};

static const char *const kOffGreetingAr[] = {
    "\xd9\x85\xd8\xb1\xd8\xad\xd8\xa8\xd8\xa7",                         /* مرحبا */
    "\xd8\xa7\xd9\x87\xd9\x84\xd8\xa7",                                 /* اهلا */
    "\xd8\xa7\xd9\x84\xd8\xb3\xd9\x84\xd8\xa7\xd9\x85 \xd8\xb9\xd9\x84\xd9\x8a\xd9\x83\xd9\x85", /* السلام عليكم */
    "\xd8\xb5\xd8\xa8\xd8\xa7\xd8\xad \xd8\xa7\xd9\x84\xd8\xae\xd9\x8a\xd8\xb1", /* صباح الخير */
    "\xd8\xb5\xd8\xa8\xd8\xa7\xd8\xad \xd8\xa7\xd9\x84\xd9\x86\xd9\x88\xd8\xb1", /* صباح النور */
    "\xd9\x85\xd8\xb3\xd8\xa7\xd8\xa1 \xd8\xa7\xd9\x84\xd8\xae\xd9\x8a\xd8\xb1", /* مساء الخير */
    "\xd9\x85\xd8\xb3\xd8\xa7\xd8\xa1 \xd8\xa7\xd9\x84\xd9\x86\xd9\x88\xd8\xb1", /* مساء النور */
    "\xd8\xb4\xd9\x83\xd8\xb1\xd8\xa7",                                 /* شكرا */
    "\xd8\xac\xd8\xb2\xd8\xa7\xd9\x83 \xd8\xa7\xd9\x84\xd9\x84\xd9\x87 \xd8\xae\xd9\x8a\xd8\xb1\xd8\xa7", /* جزاك الله خيرا */
    "\xd9\x83\xd9\x8a\xd9\x81 \xd8\xad\xd8\xa7\xd9\x84\xd9\x83",         /* كيف حالك */
    "\xd9\x85\xd8\xb9 \xd8\xa7\xd9\x84\xd8\xb3\xd9\x84\xd8\xa7\xd9\x85\xd9\x87", /* مع السلامه */
    "\xd9\x87\xd9\x84\xd8\xa7",                                         /* هلا */
    "\xd8\xb4\xd9\x84\xd9\x88\xd9\x86\xd9\x83",                         /* شلونك */
    "\xd8\xa7\xd8\xb2\xd9\x8a\xd9\x83",                                 /* ازيك */
    "\xd8\xaa\xd9\x85\xd8\xa7\xd9\x85",                                 /* تمام */
    "\xd9\x8a\xd8\xb9\xd8\xb7\xd9\x8a\xd9\x83 \xd8\xa7\xd9\x84\xd8\xb9\xd8\xa7\xd9\x81\xd9\x8a\xd9\x87" /* يعطيك العافيه */
};

static const char *const kOffTranslateEn[] = {
    "translate", "translation of", "how do you say", "say this in",
    "translate to", "translate into", "translate from"
};

static const char *const kOffTranslateAr[] = {
    "\xd8\xaa\xd8\xb1\xd8\xac\xd9\x85",         /* ترجم */
    "\xd8\xaa\xd8\xb1\xd8\xac\xd9\x85\xd9\x87", /* ترجمه */
    "\xd9\x83\xd9\x8a\xd9\x81 \xd8\xa7\xd9\x82\xd9\x88\xd9\x84" /* كيف اقول */
};

static const char *const kOffFactualEn[] = {
    "what is the capital of", "capital of", "who is the president",
    "who invented", "who wrote", "who painted", "who discovered",
    "when was", "where is", "what year did",
    "stand for", "define", "definition of", "meaning of",
    "currency of", "population of", "chemical symbol for",
    "boiling point of", "freezing point of", "largest planet",
    "smallest country", "tallest mountain", "longest river"
};

static const char *const kOffFactualAr[] = {
    "\xd8\xb9\xd8\xa7\xd8\xb5\xd9\x85\xd9\x87",                 /* عاصمه */
    "\xd9\x85\xd9\x86 \xd8\xa7\xd8\xae\xd8\xaa\xd8\xb1\xd8\xb9", /* من اخترع */
    "\xd9\x85\xd9\x86 \xd8\xa7\xd9\x84\xd9\x81",                 /* من الف */
    "\xd9\x85\xd8\xaa\xd9\x8a \xd8\xaa\xd8\xa7\xd8\xb3\xd8\xb3", /* متي تاسس */
    "\xd8\xa7\xd9\x8a\xd9\x86 \xd8\xaa\xd9\x82\xd8\xb9",         /* اين تقع */
    "\xd8\xa7\xd9\x8a\xd9\x86 \xd9\x8a\xd9\x82\xd8\xb9",         /* اين يقع */
    "\xd9\x85\xd8\xa7 \xd9\x85\xd8\xb9\xd9\x86\xd9\x8a",         /* ما معني */
    "\xd8\xb9\xd8\xb1\xd9\x81",                                 /* عرف */
    "\xd8\xb9\xd9\x85\xd9\x84\xd9\x87",                         /* عمله */
    "\xd8\xa7\xd9\x83\xd8\xa8\xd8\xb1 \xd9\x83\xd9\x88\xd9\x83\xd8\xa8", /* اكبر كوكب */
    "\xd8\xa7\xd8\xb7\xd9\x88\xd9\x84 \xd9\x86\xd9\x87\xd8\xb1"  /* اطول نهر */
};

static const char *const kOffFormatEn[] = {
    "format as", "convert to json", "convert to csv", "convert to markdown",
    "to uppercase", "to lowercase", "capitalize", "bullet points",
    "bulleted list", "fix typos", "fix spelling", "spellcheck", "proofread",
    "sort alphabetically", "remove duplicates", "clean up whitespace"
};

static const char *const kOffFormatAr[] = {
    "\xd9\x86\xd8\xb3\xd9\x82",                                 /* نسق */
    "\xd8\xb1\xd8\xaa\xd8\xa8 \xd8\xa7\xd8\xa8\xd8\xac\xd8\xaf\xd9\x8a\xd8\xa7", /* رتب ابجديا */
    "\xd8\xb5\xd8\xad\xd8\xad \xd8\xa7\xd9\x84\xd8\xa7\xd9\x85\xd9\x84\xd8\xa7\xd8\xa1", /* صحح الاملاء */
    "\xd8\xad\xd9\x88\xd9\x84 \xd8\xa7\xd9\x84\xd9\x8a \xd9\x82\xd8\xa7\xd9\x8a\xd9\x85\xd9\x87", /* حول الي قايمه */
    "\xd8\xad\xd9\x88\xd9\x84 \xd8\xa7\xd9\x84\xd9\x8a \xd8\xac\xd8\xaf\xd9\x88\xd9\x84" /* حول الي جدول */
};

static const char *const kOffSummaryEn[] = {
    "summarize", "summarise", "summary of", "tl;dr", "tldr",
    "brief summary", "in one sentence", "in two sentences", "short summary"
};

static const char *const kOffSummaryAr[] = {
    "\xd9\x84\xd8\xae\xd8\xb5",                 /* لخص */
    "\xd9\x85\xd9\x84\xd8\xae\xd8\xb5",         /* ملخص */
    "\xd8\xa7\xd8\xae\xd8\xaa\xd8\xb5\xd8\xb1"  /* اختصر */
};

static const char *const kOffDirectToolEn[] = {
    "open word", "open excel", "open powerpoint", "open outlook",
    "open calendar", "open settings", "open browser", "open app",
    "create a slide", "create a blank document", "new document",
    "insert table", "export pdf", "save file", "read file", "list files",
    "set a timer", "set timer", "set alarm", "set an alarm",
    "schedule a meeting", "schedule meeting", "take a screenshot",
    "screenshot", "check weather", "what is the weather", "what time is it"
};

static const char *const kOffDirectToolAr[] = {
    "\xd8\xa7\xd9\x81\xd8\xaa\xd8\xad \xd9\x88\xd9\x88\xd8\xb1\xd8\xaf", /* افتح وورد */
    "\xd8\xa7\xd9\x81\xd8\xaa\xd8\xad \xd8\xa7\xd9\x83\xd8\xb3\xd9\x84", /* افتح اكسل */
    "\xd8\xa7\xd9\x81\xd8\xaa\xd8\xad \xd8\xa7\xd9\x84\xd8\xa8\xd8\xb1\xd9\x8a\xd8\xaf", /* افتح البريد */
    "\xd8\xa7\xd8\xb6\xd8\xa8\xd8\xb7 \xd9\x85\xd9\x86\xd8\xa8\xd9\x87", /* اضبط منبه */
    "\xd8\xa7\xd8\xb6\xd8\xa8\xd8\xb7 \xd9\x85\xd9\x88\xd9\x82\xd8\xaa", /* اضبط موقت */
    "\xd8\xa7\xd9\x82\xd8\xb1\xd8\xa7 \xd8\xa7\xd9\x84\xd9\x85\xd9\x84\xd9\x81", /* اقرا الملف */
    "\xd8\xa7\xd8\xad\xd9\x81\xd8\xb8 \xd8\xa7\xd9\x84\xd9\x85\xd9\x84\xd9\x81", /* احفظ الملف */
    "\xd8\xa7\xd9\x86\xd8\xb4\xd9\x8a \xd8\xb9\xd8\xb1\xd8\xb6",         /* انشي عرض */
    "\xd8\xa7\xd8\xb1\xd8\xb3\xd9\x84 \xd8\xb1\xd8\xb3\xd8\xa7\xd9\x84\xd9\x87", /* ارسل رساله */
    "\xd8\xa7\xd8\xb6\xd9\x81 \xd9\x85\xd9\x88\xd8\xb9\xd8\xaf",         /* اضف موعد */
    "\xd8\xa7\xd9\x84\xd8\xb7\xd9\x82\xd8\xb3",                         /* الطقس */
    "\xd9\x83\xd9\x85 \xd8\xa7\xd9\x84\xd8\xb3\xd8\xa7\xd8\xb9\xd9\x87"  /* كم الساعه */
};

/* ---- High-Confidence LOW Fast-Path Tables ---- */
static const char *const kLowQaEn[] = {
    "explain", "what is", "what are", "how does", "how do", "how to",
    "tell me about", "describe", "give me tips", "tips for", "suggest",
    "recommend", "ideas for", "list 3", "list 5", "list 10", "give 5",
    "overview of", "introduction to", "basics of", "benefits of"
};

static const char *const kLowQaAr[] = {
    "\xd8\xa7\xd8\xb4\xd8\xb1\xd8\xad",         /* اشرح */
    "\xd9\x85\xd8\xa7 \xd9\x87\xd9\x88",         /* ما هو */
    "\xd9\x85\xd8\xa7 \xd9\x87\xd9\x8a",         /* ما هي */
    "\xd8\xad\xd8\xaf\xd8\xab\xd9\x86\xd9\x8a \xd8\xb9\xd9\x86", /* حدثني عن */
    "\xd8\xb5\xd9\x81",                         /* صف */
    "\xd8\xa7\xd9\x82\xd8\xaa\xd8\xb1\xd8\xad", /* اقترح */
    "\xd9\x86\xd8\xb5\xd8\xa7\xd9\x8a\xd8\xad", /* نصايح */
    "\xd8\xa7\xd9\x81\xd9\x83\xd8\xa7\xd8\xb1", /* افكار */
    "\xd8\xa7\xd8\xb0\xd9\x83\xd8\xb1",         /* اذكر */
    "\xd9\x81\xd9\x88\xd8\xa7\xd9\x8a\xd8\xaf", /* فوايد */
    "\xd9\x83\xd9\x8a\xd9\x81 \xd9\x8a\xd8\xb9\xd9\x85\xd9\x84", /* كيف يعمل */
    "\xd9\x83\xd9\x8a\xd9\x81 \xd8\xaa\xd8\xb9\xd9\x85\xd9\x84"  /* كيف تعمل */
};

static const char *const kLowShortCodeEn[] = {
    "python function", "python script", "python snippet", "python one-liner",
    "bash one-liner", "bash command", "shell command",
    "javascript function", "javascript snippet", "js snippet",
    "sql query to select", "regex for", "regex to", "regular expression for",
    "html button", "css flex", "css grid", "git command", "curl command",
    "sort a list in python", "reverse a string", "parse json in python",
    "read a file in python", "write a short function", "code snippet"
};

static const char *const kLowProseDraftEn[] = {
    "write an email", "draft an email", "draft a polite", "draft a formal",
    "draft a short", "write a polite", "write a formal", "draft a message",
    "write a message", "write a letter", "draft a letter", "cover letter",
    "thank you note", "write a thank", "write a short bio", "write a bio",
    "write a paragraph", "compose an email", "compose a message",
    "rewrite this", "paraphrase", "make this more polite",
    "make this more formal", "write an announcement", "write a post",
    "invitation email", "apology email", "meeting invite",
    "reply to this email"
};

static const char *const kLowProseDraftAr[] = {
    "\xd8\xa7\xd9\x83\xd8\xaa\xd8\xa8 \xd8\xa8\xd8\xb1\xd9\x8a\xd8\xaf", /* اكتب بريد */
    "\xd8\xa7\xd9\x83\xd8\xaa\xd8\xa8 \xd8\xa7\xd9\x8a\xd9\x85\xd9\x8a\xd9\x84", /* اكتب ايميل */
    "\xd8\xa7\xd9\x83\xd8\xaa\xd8\xa8 \xd8\xb1\xd8\xb3\xd8\xa7\xd9\x84\xd9\x87", /* اكتب رساله */
    "\xd8\xb5\xd8\xba \xd8\xb1\xd8\xb3\xd8\xa7\xd9\x84\xd9\x87",         /* صغ رساله */
    "\xd8\xb5\xd8\xba \xd8\xa8\xd8\xb1\xd9\x8a\xd8\xaf",                 /* صغ بريد */
    "\xd8\xa7\xd9\x83\xd8\xaa\xd8\xa8 \xd9\x81\xd9\x82\xd8\xb1\xd9\x87", /* اكتب فقره */
    "\xd8\xa7\xd9\x83\xd8\xaa\xd8\xa8 \xd8\xaa\xd9\x87\xd9\x86\xd9\x8a\xd9\x87", /* اكتب تهنيه */
    "\xd8\xa7\xd9\x83\xd8\xaa\xd8\xa8 \xd8\xa7\xd8\xb9\xd8\xaa\xd8\xb0\xd8\xa7\xd8\xb1", /* اكتب اعتذار */
    "\xd8\xa7\xd9\x83\xd8\xaa\xd8\xa8 \xd8\xae\xd8\xb7\xd8\xa7\xd8\xa8", /* اكتب خطاب */
    "\xd8\xa7\xd8\xb9\xd8\xaf \xd8\xb5\xd9\x8a\xd8\xa7\xd8\xba\xd9\x87", /* اعد صياغه */
    "\xd8\xa7\xd9\x83\xd8\xaa\xd8\xa8 \xd9\x85\xd9\x86\xd8\xb4\xd9\x88\xd8\xb1" /* اكتب منشور */
};

static const char *const kLowSimpleRagEn[] = {
    "extract the", "extract all", "find the", "pull out the",
    "what is the invoice", "what is the date", "what is the passcode",
    "what is the phone number", "what is the email", "from this text",
    "from the passage", "from this receipt", "from the snippet"
};

static const char *const kLowSimpleRagAr[] = {
    "\xd8\xa7\xd8\xb3\xd8\xaa\xd8\xae\xd8\xb1\xd8\xac",                 /* استخرج */
    "\xd9\x85\xd8\xa7 \xd9\x87\xd9\x88 \xd8\xa7\xd9\x84\xd8\xb1\xd9\x82\xd9\x85 \xd8\xa7\xd9\x84\xd9\x85\xd8\xb0\xd9\x83\xd9\x88\xd8\xb1", /* ما هو الرقم المذكور */
    "\xd9\x85\xd8\xa7 \xd8\xaa\xd8\xa7\xd8\xb1\xd9\x8a\xd8\xae",         /* ما تاريخ */
    "\xd9\x85\xd9\x86 \xd8\xa7\xd9\x84\xd9\x86\xd8\xb5"                  /* من النص */
};

#define ER_ARR_LEN(a) (sizeof(a) / sizeof((a)[0]))

/* =========================================================================
 * 6. Primary Adaptive Router Entrypoint (< 50 us, 0 Heap Allocations)
 * ========================================================================= */

static q4_effort_tier_t er_clamp_tier(q4_effort_tier_t t,
                                      q4_effort_tier_t lo,
                                      q4_effort_tier_t hi) {
    if (!er_tier_valid(t)) t = Q4_EFFORT_HIGH;
    if (!er_tier_valid(lo)) lo = Q4_EFFORT_OFF;
    if (!er_tier_valid(hi)) hi = Q4_EFFORT_XHIGH;
    if (lo > hi) {
        q4_effort_tier_t tmp = lo;
        lo = hi;
        hi = tmp;
    }
    if (t < lo) return lo;
    if (t > hi) return hi;
    return t;
}

static void er_finalize_decision(q4_effort_decision_t *out,
                                 q4_effort_tier_t tier,
                                 const q4_effort_router_cfg_t *cfg) {
    q4_effort_tier_t final_t = er_clamp_tier(tier, cfg->min_tier, cfg->max_tier);
    out->tier                = final_t;
    out->tier_str            = q4_effort_tier_to_str(final_t);
    out->est_think_tokens    = q4_effort_est_think_tokens(final_t);
    out->est_speedup_vs_high = q4_effort_est_speedup_vs_high(final_t);
}

int q4_effort_route(const q4_effort_router_cfg_t *cfg_in,
                    const q4_effort_query_t *query,
                    q4_effort_decision_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));

    q4_effort_router_cfg_t cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        q4_effort_router_cfg_default(&cfg);
    }
    if (!er_tier_valid(cfg.min_tier)) cfg.min_tier = Q4_EFFORT_OFF;
    if (!er_tier_valid(cfg.max_tier)) cfg.max_tier = Q4_EFFORT_XHIGH;
    if (!er_tier_valid(cfg.ambiguity_tier)) {
        cfg.ambiguity_tier = Q4_EFFORT_HIGH;
    } else if (cfg.strict_fail_upward && cfg.ambiguity_tier < Q4_EFFORT_HIGH) {
        cfg.ambiguity_tier = Q4_EFFORT_HIGH;
    } else if (!cfg.strict_fail_upward && cfg.ambiguity_tier < Q4_EFFORT_LOW) {
        cfg.ambiguity_tier = Q4_EFFORT_LOW;
    }
    if (cfg.long_prompt_high_chars == 0u) cfg.long_prompt_high_chars = 1200u;
    if (cfg.xhigh_stack_score_thresh == 0u) cfg.xhigh_stack_score_thresh = 130u;

    if (query && query->has_explicit_override) {
        q4_effort_tier_t req_t = er_tier_valid(query->explicit_effort)
                               ? query->explicit_effort
                               : Q4_EFFORT_HIGH;
        out->reason = Q4_EFFORT_REASON_EXPLICIT_OVERRIDE;
        out->failed_upward = !er_tier_valid(query->explicit_effort);
        er_finalize_decision(out, req_t, &cfg);
        return 0;
    }

    if (!query || !query->prompt) {
        out->cue_flags = Q4_EFFORT_CUE_AMBIGUITY;
        out->complexity_score = 30;
        out->reason = Q4_EFFORT_REASON_FAIL_UPWARD_AMBIG;
        out->failed_upward = true;
        er_finalize_decision(out, cfg.ambiguity_tier, &cfg);
        return 0;
    }

    size_t plen = (query->prompt_len > 0u) ? query->prompt_len : strlen(query->prompt);
    if (plen == 0u) {
        out->cue_flags = Q4_EFFORT_CUE_AMBIGUITY;
        out->complexity_score = 30;
        out->reason = Q4_EFFORT_REASON_FAIL_UPWARD_AMBIG;
        out->failed_upward = true;
        er_finalize_decision(out, cfg.ambiguity_tier, &cfg);
        return 0;
    }

    er_scan_state_t st;
    _Static_assert(offsetof(er_scan_state_t, norm_len) == ER_NORM_BUF_CAP,
                   "er_scan_state_t norm_len offset must match ER_NORM_BUF_CAP");
    /* Zero only metadata + 256 B blooms (skip zeroing 6 KiB norm[] on every call!) */
    memset((uint8_t *)&st + offsetof(er_scan_state_t, norm_len), 0,
           sizeof(st) - offsetof(er_scan_state_t, norm_len));
    st.norm[0] = ' ';
    st.norm_len = 1u;

    if (plen <= (size_t)Q4_EFFORT_MAX_SCAN_BYTES) {
        if (plen <= (ER_NORM_BUF_CAP - 64u)) {
            er_scan_structural_slice(query->prompt, plen, &st, true, ER_NORM_BUF_CAP - 2u);
        } else {
            size_t head_norm_bytes = er_align_utf8_boundary(query->prompt, 3840u, plen);
            size_t tail_raw = (plen > 2048u) ? (plen - 2048u) : head_norm_bytes;
            size_t tail_start = er_align_utf8_boundary(query->prompt, tail_raw, plen);
            if (tail_start < head_norm_bytes) tail_start = head_norm_bytes;
            er_scan_structural_slice(query->prompt, head_norm_bytes, &st, true, 4000u);
            if (tail_start > head_norm_bytes) {
                er_scan_structural_slice(query->prompt + head_norm_bytes,
                                         tail_start - head_norm_bytes, &st, false, 0u);
                if (st.norm_len + 1u < ER_NORM_BUF_CAP - 2u && st.norm[st.norm_len - 1u] != ' ') {
                    st.norm[st.norm_len++] = ' ';
                }
            }
            er_scan_structural_slice(query->prompt + tail_start, plen - tail_start,
                                     &st, true, ER_NORM_BUF_CAP - 2u);
        }
    } else {
        st.truncated_middle = true;
        size_t head_norm_end = er_align_utf8_boundary(query->prompt, 3840u, plen);
        size_t head_len = er_align_utf8_boundary(query->prompt, 24576u, plen);
        size_t tail_start = er_align_utf8_boundary(query->prompt, plen - 8192u, plen);
        size_t tail_norm_start = er_align_utf8_boundary(query->prompt, plen - 2048u, plen);
        if (head_len < head_norm_end) head_len = head_norm_end;
        if (tail_norm_start < tail_start) tail_norm_start = tail_start;
        er_scan_structural_slice(query->prompt, head_norm_end, &st, true, 4000u);
        if (head_len > head_norm_end) {
            er_scan_structural_slice(query->prompt + head_norm_end, head_len - head_norm_end, &st, false, 0u);
        }
        if (st.norm_len + 1u < ER_NORM_BUF_CAP - 2u && st.norm[st.norm_len - 1u] != ' ') {
            st.norm[st.norm_len++] = ' ';
        }
        if (tail_norm_start > tail_start) {
            er_scan_structural_slice(query->prompt + tail_start, tail_norm_start - tail_start, &st, false, 0u);
        }
        er_scan_structural_slice(query->prompt + tail_norm_start, plen - tail_norm_start, &st, true, ER_NORM_BUF_CAP - 2u);
    }

    if (st.norm_len + 1u < ER_NORM_BUF_CAP && st.norm[st.norm_len - 1u] != ' ') {
        st.norm[st.norm_len++] = ' ';
    }
    st.norm[st.norm_len] = '\0';

    out->char_count   = st.char_count;
    out->word_count   = st.word_count;
    out->is_arabic    = (st.arabic_chars > 0u);
    out->is_bilingual = (st.arabic_chars > 0u && st.latin_chars > 0u);

    if (st.word_count == 0u) {
        out->cue_flags = Q4_EFFORT_CUE_AMBIGUITY;
        out->complexity_score = 30;
        out->reason = Q4_EFFORT_REASON_FAIL_UPWARD_AMBIG;
        out->failed_upward = true;
        er_finalize_decision(out, cfg.ambiguity_tier, &cfg);
        return 0;
    }

    /* Single-pass 1024-bit zero-FN bloom prefilter -> O(N) routing (< 10 us even at 4 KiB!) */
    er_build_word_blooms(&st);
    if (!st.has_ascii_math_expr && er_detect_math_expr_slice(st.norm, st.norm_len)) {
        st.has_ascii_math_expr = true;
    }

    uint64_t cues = Q4_EFFORT_CUE_NONE;
    int32_t score = 0;

    /* ---- A. Malformed UTF-8 & Structural Hard Cues ---- */
    if (st.malformed_utf8) {
        cues |= Q4_EFFORT_CUE_MALFORMED_UTF8;
        score += 40;
    }
    if (st.has_unicode_math || st.has_ascii_math_expr || st.has_latex_math ||
        (st.has_backslash && er_any_substr(st.norm, kLatexBackslashSubstr, ER_ARR_LEN(kLatexBackslashSubstr))) ||
        (st.has_lparen && er_any_substr(st.norm, kMathParenSubstr, ER_ARR_LEN(kMathParenSubstr)))) {
        cues |= Q4_EFFORT_CUE_MATH_SYMBOL;
        score += 45;
    }
    if (st.has_code_fence || st.has_inline_code_syntax || st.has_raw_code_syntax ||
        (st.has_hash && strstr(st.norm, "#include") != NULL) ||
        (st.has_colon && strstr(st.norm, "std::") != NULL) ||
        (st.has_angle && strstr(st.norm, "template<") != NULL) ||
        (st.has_lparen && er_any_substr(st.norm, kRawCodeParenSubstr, ER_ARR_LEN(kRawCodeParenSubstr))) ||
        er_any_en_phrase(&st, kRawCodeWordPhrases, ER_ARR_LEN(kRawCodeWordPhrases))) {
        cues |= Q4_EFFORT_CUE_CODE_BLOCK;
        score += 45;
    }
    if (st.question_marks >= 2u || st.has_numbered_parts) {
        cues |= Q4_EFFORT_CUE_MULTI_QUESTION;
        score += 35;
    }

    /* ---- B. XHIGH Escalation Cues ---- */
    if (er_any_en_phrase(&st, kXHighExplicitEn, ER_ARR_LEN(kXHighExplicitEn)) ||
        er_any_ar_stem(&st, kXHighExplicitAr, ER_ARR_LEN(kXHighExplicitAr), false)) {
        cues |= Q4_EFFORT_CUE_EXPLICIT_XHIGH;
        score += 120;
    }
    if (er_any_en_phrase(&st, kXHighOlympiadEn, ER_ARR_LEN(kXHighOlympiadEn)) ||
        er_any_ar_stem(&st, kXHighAr, ER_ARR_LEN(kXHighAr), true)) {
        cues |= Q4_EFFORT_CUE_OLYMPIAD_PROOF;
        score += 110;
    }
    if (er_any_en_phrase(&st, kXHighFormalEn, ER_ARR_LEN(kXHighFormalEn))) {
        cues |= Q4_EFFORT_CUE_FORMAL_VERIFY;
        score += 110;
    }
    if (er_any_en_phrase(&st, kXHighMultiFileEn, ER_ARR_LEN(kXHighMultiFileEn))) {
        cues |= Q4_EFFORT_CUE_MULTIFILE_SYNTH;
        score += 105;
    }

    /* ---- C. Hard Bilingual Reasoning / Math / Code / Negation / Nuance Cues ---- */
    if (er_any_en_phrase(&st, kMathKeywordsEn, ER_ARR_LEN(kMathKeywordsEn))) {
        cues |= Q4_EFFORT_CUE_MATH_KEYWORD;
        score += 40;
    }
    if (er_any_en_phrase(&st, kCodeDebugEn, ER_ARR_LEN(kCodeDebugEn))) {
        cues |= Q4_EFFORT_CUE_CODE_DEBUG;
        score += 45;
    }
    if (er_any_en_phrase(&st, kCodeArchEn, ER_ARR_LEN(kCodeArchEn))) {
        cues |= Q4_EFFORT_CUE_CODE_COMPLEX_ARCH;
        score += 50;
    }
    if (er_any_en_phrase(&st, kNegationEn, ER_ARR_LEN(kNegationEn)) ||
        er_any_ar_exact(&st, kNegationArExact, ER_ARR_LEN(kNegationArExact))) {
        cues |= Q4_EFFORT_CUE_NEGATION;
        score += 35;
    }
    if (er_any_en_phrase(&st, kMultiHopEn, ER_ARR_LEN(kMultiHopEn))) {
        cues |= Q4_EFFORT_CUE_MULTIHOP;
        score += 40;
    }
    if (er_any_ar_stem(&st, kArabicReasoningExact, ER_ARR_LEN(kArabicReasoningExact), false) ||
        er_any_ar_verbal_stem(&st, kArabicReasoningVerbal, ER_ARR_LEN(kArabicReasoningVerbal))) {
        cues |= Q4_EFFORT_CUE_ARABIC_REASONING;
        score += 45;
    }
    if (er_any_en_phrase(&st, kDomainNuanceEn, ER_ARR_LEN(kDomainNuanceEn)) ||
        er_any_ar_stem(&st, kDomainNuanceAr, ER_ARR_LEN(kDomainNuanceAr), false)) {
        cues |= Q4_EFFORT_CUE_DOMAIN_NUANCE;
        score += 45;
    }
    if (er_any_en_phrase(&st, kMultiToolPlanEn, ER_ARR_LEN(kMultiToolPlanEn)) ||
        er_any_ar_stem(&st, kMultiToolPlanAr, ER_ARR_LEN(kMultiToolPlanAr), false) ||
        query->is_agent_loop_step) {
        cues |= Q4_EFFORT_CUE_MULTI_TOOL_PLAN;
        score += 45;
    }

    /* ---- D. Easy (OFF) & Everyday (LOW) Fast-Path Detection ----
     * Skip OFF/LOW scans on prompts already exceeding long_prompt_high_chars
     * (guaranteed >= HIGH via Q4_EFFORT_CUE_LONG_CONTEXT). */
    bool has_greeting_prefix = false;
    if (!st.truncated_middle && st.char_count <= cfg.long_prompt_high_chars) {
        if (st.word_count <= 10u &&
            (er_any_en_phrase(&st, kOffGreetingEn, ER_ARR_LEN(kOffGreetingEn)) ||
             er_any_ar_stem(&st, kOffGreetingAr, ER_ARR_LEN(kOffGreetingAr), false))) {
            has_greeting_prefix = true;
            if (er_is_pure_greeting_turn(&st)) {
                cues |= Q4_EFFORT_CUE_EASY_GREETING;
            }
        }
        if (er_any_en_phrase(&st, kOffTranslateEn, ER_ARR_LEN(kOffTranslateEn)) ||
            er_any_ar_stem(&st, kOffTranslateAr, ER_ARR_LEN(kOffTranslateAr), false)) {
            cues |= Q4_EFFORT_CUE_EASY_TRANSLATE;
        }
        if (er_any_en_phrase(&st, kOffFactualEn, ER_ARR_LEN(kOffFactualEn)) ||
            er_any_ar_stem(&st, kOffFactualAr, ER_ARR_LEN(kOffFactualAr), false)) {
            cues |= Q4_EFFORT_CUE_EASY_FACTUAL;
        }
        if (er_any_en_phrase(&st, kOffFormatEn, ER_ARR_LEN(kOffFormatEn)) ||
            er_any_ar_stem(&st, kOffFormatAr, ER_ARR_LEN(kOffFormatAr), false)) {
            cues |= Q4_EFFORT_CUE_EASY_FORMAT;
        }
        if (er_any_en_phrase(&st, kOffSummaryEn, ER_ARR_LEN(kOffSummaryEn)) ||
            er_any_ar_stem(&st, kOffSummaryAr, ER_ARR_LEN(kOffSummaryAr), false)) {
            cues |= Q4_EFFORT_CUE_EASY_SUMMARY;
        }
        if (er_any_en_phrase(&st, kOffDirectToolEn, ER_ARR_LEN(kOffDirectToolEn)) ||
            er_any_ar_stem(&st, kOffDirectToolAr, ER_ARR_LEN(kOffDirectToolAr), false)) {
            cues |= Q4_EFFORT_CUE_EASY_DIRECT_TOOL;
        }

        if (er_any_en_phrase(&st, kLowShortCodeEn, ER_ARR_LEN(kLowShortCodeEn))) {
            cues |= Q4_EFFORT_CUE_LOW_SHORT_CODE;
            score += 18;
        }
        if (er_any_en_phrase(&st, kLowProseDraftEn, ER_ARR_LEN(kLowProseDraftEn)) ||
            er_any_ar_stem(&st, kLowProseDraftAr, ER_ARR_LEN(kLowProseDraftAr), false)) {
            cues |= Q4_EFFORT_CUE_LOW_PROSE_DRAFT;
            score += 16;
        }
        if (er_any_en_phrase(&st, kLowSimpleRagEn, ER_ARR_LEN(kLowSimpleRagEn)) ||
            er_any_ar_stem(&st, kLowSimpleRagAr, ER_ARR_LEN(kLowSimpleRagAr), false)) {
            cues |= Q4_EFFORT_CUE_LOW_SIMPLE_RAG;
            score += 16;
        }
        if (er_any_en_phrase(&st, kLowQaEn, ER_ARR_LEN(kLowQaEn)) ||
            er_any_ar_stem(&st, kLowQaAr, ER_ARR_LEN(kLowQaAr), false)) {
            if ((cues & (Q4_EFFORT_CUE_EASY_FACTUAL | Q4_EFFORT_CUE_EASY_TRANSLATE |
                         Q4_EFFORT_CUE_EASY_DIRECT_TOOL | Q4_EFFORT_CUE_EASY_FORMAT)) == 0ULL) {
                cues |= Q4_EFFORT_CUE_LOW_QA;
                score += 14;
            }
        }
    }

    /* ---- E. Long-Context, System-Prompt, Tool & Multimodal Safety Guards ---- */
    if (st.truncated_middle || st.char_count > cfg.long_prompt_high_chars ||
        query->context_tokens >= 16384u) {
        cues |= Q4_EFFORT_CUE_LONG_CONTEXT;
        score += 30;
    }
    if (query->has_system_code_or_math &&
        (cues & Q4_EFFORT_CUE_EASY_GREETING) == 0ULL) {
        cues |= Q4_EFFORT_CUE_AMBIGUITY;
        score += 35;
    }
    if (query->n_images > 0u) {
        if ((cues & Q4_EFFORT_LOW_CUE_MASK) == 0ULL &&
            (cues & Q4_EFFORT_CUE_EASY_TRANSLATE) == 0ULL &&
            (cues & Q4_EFFORT_CUE_EASY_SUMMARY) == 0ULL) {
            cues |= Q4_EFFORT_CUE_MULTIMODAL_HARD;
            score += 35;
        }
    }

    /* ---- F. Final Deterministic Decision With Strict Fail-Upward Invariant ---- */
    out->cue_flags = cues;
    out->complexity_score = score;

    bool has_xhigh = (cues & Q4_EFFORT_XHIGH_CUE_MASK) != 0ULL;
    bool has_hard  = (cues & Q4_EFFORT_HARD_CUE_MASK)  != 0ULL;
    bool has_off   = (cues & Q4_EFFORT_OFF_CUE_MASK)   != 0ULL;
    bool has_low   = (cues & Q4_EFFORT_LOW_CUE_MASK)   != 0ULL;

    if (has_xhigh) {
        out->failed_upward = (has_off || has_low);
        if ((cues & Q4_EFFORT_CUE_EXPLICIT_XHIGH) != 0ULL) {
            out->reason = Q4_EFFORT_REASON_EXPLICIT_XHIGH;
        } else {
            out->reason = Q4_EFFORT_REASON_OLYMPIAD_OR_FORMAL;
        }
        er_finalize_decision(out, Q4_EFFORT_XHIGH, &cfg);
        return 0;
    }

    if (has_hard && score >= (int32_t)cfg.xhigh_stack_score_thresh) {
        out->failed_upward = true;
        out->reason = Q4_EFFORT_REASON_STACKED_HARD_XHIGH;
        er_finalize_decision(out, Q4_EFFORT_XHIGH, &cfg);
        return 0;
    }

    if (cfg.agent_venus_default_xhigh &&
        ((cues & Q4_EFFORT_CUE_MULTI_TOOL_PLAN) != 0ULL || query->is_agent_loop_step)) {
        out->failed_upward = true;
        out->reason = Q4_EFFORT_REASON_HARD_AGENT_PLAN;
        er_finalize_decision(out, Q4_EFFORT_XHIGH, &cfg);
        return 0;
    }

    if (has_hard) {
        out->failed_upward = (has_off || has_low || has_greeting_prefix ||
                              ((cues & Q4_EFFORT_CUE_AMBIGUITY) != 0ULL));
        if ((cues & (Q4_EFFORT_CUE_MATH_SYMBOL | Q4_EFFORT_CUE_MATH_KEYWORD)) != 0ULL) {
            out->reason = Q4_EFFORT_REASON_HARD_MATH;
        } else if ((cues & (Q4_EFFORT_CUE_CODE_BLOCK | Q4_EFFORT_CUE_CODE_DEBUG |
                            Q4_EFFORT_CUE_CODE_COMPLEX_ARCH)) != 0ULL) {
            out->reason = Q4_EFFORT_REASON_HARD_CODE;
        } else if ((cues & Q4_EFFORT_CUE_ARABIC_REASONING) != 0ULL) {
            out->reason = Q4_EFFORT_REASON_HARD_ARABIC_CUE;
        } else if ((cues & Q4_EFFORT_CUE_NEGATION) != 0ULL) {
            out->reason = Q4_EFFORT_REASON_HARD_NEGATION;
        } else if ((cues & (Q4_EFFORT_CUE_MULTIHOP | Q4_EFFORT_CUE_MULTI_QUESTION)) != 0ULL) {
            out->reason = Q4_EFFORT_REASON_HARD_MULTIHOP;
        } else if ((cues & Q4_EFFORT_CUE_DOMAIN_NUANCE) != 0ULL) {
            out->reason = Q4_EFFORT_REASON_HARD_DOMAIN_NUANCE;
        } else if ((cues & Q4_EFFORT_CUE_MULTI_TOOL_PLAN) != 0ULL) {
            out->reason = Q4_EFFORT_REASON_HARD_AGENT_PLAN;
        } else {
            out->reason = Q4_EFFORT_REASON_FAIL_UPWARD_AMBIG;
        }
        er_finalize_decision(out, Q4_EFFORT_HIGH, &cfg);
        return 0;
    }

    if (has_low) {
        out->failed_upward = has_off;
        out->reason = Q4_EFFORT_REASON_LOW_EVERYDAY;
        er_finalize_decision(out, Q4_EFFORT_LOW, &cfg);
        return 0;
    }

    if (has_off) {
        if (query->n_images > 0u) {
            out->failed_upward = true;
            out->reason = Q4_EFFORT_REASON_LOW_EVERYDAY;
            er_finalize_decision(out, Q4_EFFORT_LOW, &cfg);
            return 0;
        }
        if (query->n_tools_available > 0u) {
            bool direct_or_greet = (cues & (Q4_EFFORT_CUE_EASY_DIRECT_TOOL | Q4_EFFORT_CUE_EASY_GREETING)) != 0ULL;
            if (!cfg.allow_off_with_tools || !direct_or_greet) {
                out->failed_upward = true;
                out->reason = Q4_EFFORT_REASON_LOW_EVERYDAY;
                er_finalize_decision(out, Q4_EFFORT_LOW, &cfg);
                return 0;
            }
        }
        bool text_transform = (cues & (Q4_EFFORT_CUE_EASY_TRANSLATE |
                                       Q4_EFFORT_CUE_EASY_FORMAT |
                                       Q4_EFFORT_CUE_EASY_SUMMARY)) != 0ULL;
        uint32_t max_off_chars = text_transform ? cfg.long_prompt_high_chars : 420u;
        if (st.char_count <= max_off_chars) {
            out->failed_upward = false;
            out->reason = Q4_EFFORT_REASON_OFF_FAST_PATH;
            er_finalize_decision(out, Q4_EFFORT_OFF, &cfg);
            return 0;
        }
    }

    out->cue_flags |= Q4_EFFORT_CUE_AMBIGUITY;
    out->complexity_score += 30;
    out->failed_upward = true;
    out->reason = Q4_EFFORT_REASON_FAIL_UPWARD_AMBIG;
    er_finalize_decision(out, cfg.ambiguity_tier, &cfg);
    return 0;
}

q4_effort_tier_t q4_effort_route_text(const char *prompt,
                                      size_t prompt_len,
                                      q4_effort_decision_t *opt_out) {
    q4_effort_query_t q;
    q4_effort_query_init(&q, prompt, prompt_len);
    q4_effort_decision_t local;
    q4_effort_decision_t *dst = opt_out ? opt_out : &local;
    (void)q4_effort_route(NULL, &q, dst);
    return dst->tier;
}

/* =========================================================================
 * 7. Session Telemetry & Analytical Savings Accounting
 * ========================================================================= */

void q4_effort_stats_init(q4_effort_router_stats_t *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
}

void q4_effort_stats_record(q4_effort_router_stats_t *st,
                            const q4_effort_decision_t *dec,
                            uint64_t elapsed_ns) {
    if (!st || !dec) return;
    st->total_queries++;
    uint32_t idx = er_tier_valid(dec->tier) ? (uint32_t)dec->tier : (uint32_t)Q4_EFFORT_HIGH;
    st->tier_counts[idx]++;
    if (dec->failed_upward) st->failed_upward_count++;
    if (dec->is_arabic)     st->arabic_queries++;
    if (dec->is_bilingual)  st->bilingual_queries++;
    st->est_think_tokens_routed      += (uint64_t)dec->est_think_tokens;
    st->est_think_tokens_always_high += (uint64_t)Q4_EFFORT_EST_THINK_HIGH;
    st->total_route_ns               += elapsed_ns;
    if (elapsed_ns > st->max_route_ns) st->max_route_ns = elapsed_ns;
}

double q4_effort_stats_think_reduction_pct(const q4_effort_router_stats_t *st) {
    if (!st || st->est_think_tokens_always_high == 0ULL) return 0.0;
    double base = (double)st->est_think_tokens_always_high;
    double used = (double)st->est_think_tokens_routed;
    return 100.0 * (base - used) / base;
}

double q4_effort_stats_wall_speedup_vs_high(const q4_effort_router_stats_t *st) {
    if (!st || st->total_queries == 0ULL) return 1.0;
    double ans_total = (double)st->total_queries * (double)Q4_EFFORT_EST_ANSWER_TOKS;
    double base_toks = (double)st->est_think_tokens_always_high + ans_total;
    double used_toks = (double)st->est_think_tokens_routed + ans_total;
    if (used_toks <= 0.0) return 1.0;
    return base_toks / used_toks;
}
