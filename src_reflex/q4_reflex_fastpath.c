/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_reflex_fastpath.c — Fail-Closed < 1 ms Bilingual (EN + AR + Eastern-Arabic)
 *                        Deterministic Solver & Tool-Intent Pre-Router
 *
 * Design Guarantees:
 *   1. Strictly ZERO heap allocations (fixed bounded stack buffers only).
 *   2. Strictly thread-safe & reentrant (ZERO mutable global/static state).
 *   3. Strictly fail-closed (returns Q4_RF_FP_NO_MATCH on ANY ambiguity,
 *      invalid UTF-8, word problem, overflow, repeating non-terminating decimal,
 *      ambiguous unit, date-like arithmetic, sighting/Um Al-Qura calendar query,
 *      or natural-language prose).
 *   4. Strictly pure ISO C11 portable overflow-checked arithmetic (ZERO UB,
 *      ZERO __int128 GNU extensions, base ARMv8.0-A ISA safe).
 */

#define _GNU_SOURCE
#include "q4_reflex.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* =========================================================================
 * 1. Strict RFC 3629 UTF-8 Validation & Bilingual Numeral Helpers
 * ========================================================================= */

static bool fp_utf8_decode_one(const uint8_t *s, size_t len, size_t pos,
                               uint32_t *out_cp, size_t *out_adv) {
    if (pos >= len) return false;
    const uint8_t b0 = s[pos];
    if (b0 < 0x80u) {
        *out_cp  = (uint32_t)b0;
        *out_adv = 1u;
        return true;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (pos + 1u >= len) return false;
        const uint8_t b1 = s[pos + 1u];
        if ((b1 & 0xC0u) != 0x80u) return false;
        *out_cp  = ((uint32_t)(b0 & 0x1Fu) << 6u) | (uint32_t)(b1 & 0x3Fu);
        *out_adv = 2u;
        return true;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (pos + 2u >= len) return false;
        const uint8_t b1 = s[pos + 1u];
        const uint8_t b2 = s[pos + 2u];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
        const uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12u) |
                            ((uint32_t)(b1 & 0x3Fu) << 6u) |
                            (uint32_t)(b2 & 0x3Fu);
        if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
        *out_cp  = cp;
        *out_adv = 3u;
        return true;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (pos + 3u >= len) return false;
        const uint8_t b1 = s[pos + 1u];
        const uint8_t b2 = s[pos + 2u];
        const uint8_t b3 = s[pos + 3u];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
            return false;
        }
        const uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18u) |
                            ((uint32_t)(b1 & 0x3Fu) << 12u) |
                            ((uint32_t)(b2 & 0x3Fu) << 6u) |
                            (uint32_t)(b3 & 0x3Fu);
        if (cp < 0x10000u || cp > 0x10FFFFu) return false;
        *out_cp  = cp;
        *out_adv = 4u;
        return true;
    }
    return false;
}

static bool fp_is_space_cp(uint32_t cp) {
    return (cp == ' ' || cp == '\t' || cp == 0x00A0u);
}

static bool fp_is_arabic_cp(uint32_t cp) {
    return (cp >= 0x0600u && cp <= 0x06FFu) ||
           (cp >= 0x0750u && cp <= 0x077Fu) ||
           (cp >= 0x08A0u && cp <= 0x08FFu);
}

static int fp_digit_val(uint32_t cp, bool *is_eastern) {
    if (cp >= '0' && cp <= '9') {
        if (is_eastern) *is_eastern = false;
        return (int)(cp - '0');
    }
    if (cp >= 0x0660u && cp <= 0x0669u) {
        if (is_eastern) *is_eastern = true;
        return (int)(cp - 0x0660u);
    }
    if (cp >= 0x06F0u && cp <= 0x06F9u) {
        if (is_eastern) *is_eastern = true;
        return (int)(cp - 0x06F0u);
    }
    return -1;
}

static char fp_ascii_lower(char c) {
    if (c >= 'A' && c <= 'Z') return (char)(c - 'A' + 'a');
    return c;
}

/* Validate strict UTF-8, reject embedded NUL/control chars, trim whitespace,
 * and detect Arabic script / Eastern-Arabic digits. */
static bool fp_validate_and_trim(const char *raw, size_t raw_len,
                                 char *out, size_t out_cap, size_t *out_len,
                                 bool *has_arabic, bool *has_eastern_digits) {
    if (!raw || raw_len == 0u || raw_len > Q4_RF_FP_MAX_QUERY_BYTES) return false;
    const uint8_t *s = (const uint8_t *)raw;

    bool saw_ar = false;
    bool saw_ed = false;
    size_t pos = 0u;
    size_t first_nonspace = raw_len;
    size_t last_nonspace_end = 0u;

    while (pos < raw_len) {
        uint32_t cp = 0u;
        size_t adv = 0u;
        if (!fp_utf8_decode_one(s, raw_len, pos, &cp, &adv)) return false;
        /* Reject NUL and C0/C1 control characters (except space/tab). */
        if (cp < 0x20u && cp != '\t') return false;
        if (cp == 0x7Fu || (cp >= 0x80u && cp <= 0x9Fu)) return false;
        /* Reject zero-width / BiDi override control characters to prevent spoofing. */
        if ((cp >= 0x200Bu && cp <= 0x200Fu) || (cp >= 0x202Au && cp <= 0x202Eu) ||
            (cp >= 0x2066u && cp <= 0x2069u)) {
            return false;
        }
        if (fp_is_arabic_cp(cp)) saw_ar = true;
        if ((cp >= 0x0660u && cp <= 0x0669u) || (cp >= 0x06F0u && cp <= 0x06F9u)) {
            saw_ed = true;
        }
        if (!fp_is_space_cp(cp)) {
            if (first_nonspace == raw_len) first_nonspace = pos;
            last_nonspace_end = pos + adv;
        }
        pos += adv;
    }

    if (first_nonspace >= last_nonspace_end) return false;
    const size_t tlen = last_nonspace_end - first_nonspace;
    if (tlen + 1u > out_cap) return false;

    memcpy(out, raw + first_nonspace, tlen);
    out[tlen] = '\0';
    *out_len = tlen;
    *has_arabic = saw_ar;
    *has_eastern_digits = saw_ed;
    return true;
}

/* Convert ASCII digits '0'..'9' in src to Eastern-Arabic digits ٠..٩ (U+0660..U+0669). */
static void fp_to_eastern_arabic_digits(const char *src, char *dst, size_t dst_cap) {
    if (!src || !dst || dst_cap == 0u) return;
    size_t o = 0u;
    for (size_t i = 0u; src[i] != '\0'; i++) {
        const unsigned char c = (unsigned char)src[i];
        if (c >= '0' && c <= '9') {
            if (o + 2u >= dst_cap) break;
            dst[o++] = (char)0xD9u;
            dst[o++] = (char)(0xA0u + (c - '0'));
        } else {
            if (o + 1u >= dst_cap) break;
            dst[o++] = (char)c;
        }
    }
    dst[o] = '\0';
}

/* =========================================================================
 * 2. Portable ISO C11 Checked 64-bit / Exact Rational Arithmetic
 * ========================================================================= */

typedef struct fp_u128 {
    uint64_t hi;
    uint64_t lo;
} fp_u128_t;

static fp_u128_t fp_mul_u64_u64(uint64_t a, uint64_t b) {
    const uint64_t a_lo = a & 0xFFFFFFFFULL;
    const uint64_t a_hi = a >> 32u;
    const uint64_t b_lo = b & 0xFFFFFFFFULL;
    const uint64_t b_hi = b >> 32u;

    const uint64_t p0 = a_lo * b_lo;
    const uint64_t p1 = a_lo * b_hi;
    const uint64_t p2 = a_hi * b_lo;
    const uint64_t p3 = a_hi * b_hi;

    const uint64_t mid1 = (p0 >> 32u) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
    fp_u128_t r;
    r.lo = (p0 & 0xFFFFFFFFULL) | (mid1 << 32u);
    r.hi = p3 + (p1 >> 32u) + (p2 >> 32u) + (mid1 >> 32u);
    return r;
}

static bool fp_checked_add_i64(int64_t a, int64_t b, int64_t *out) {
    if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return false;
    *out = a + b;
    return true;
}

static bool fp_checked_neg_i64(int64_t a, int64_t *out) {
    if (a == INT64_MIN) return false;
    *out = -a;
    return true;
}

static uint64_t fp_abs_i64_u64(int64_t a) {
    if (a >= 0) return (uint64_t)a;
    return (uint64_t)(-(a + 1)) + 1ULL;
}

static bool fp_checked_mul_i64(int64_t a, int64_t b, int64_t *out) {
    if (a == 0 || b == 0) {
        *out = 0;
        return true;
    }
    const bool neg = ((a < 0) != (b < 0));
    const fp_u128_t prod = fp_mul_u64_u64(fp_abs_i64_u64(a), fp_abs_i64_u64(b));
    if (prod.hi != 0ULL) return false;
    if (!neg) {
        if (prod.lo > (uint64_t)INT64_MAX) return false;
        *out = (int64_t)prod.lo;
        return true;
    }
    /* Keep strictly inside [-INT64_MAX, +INT64_MAX] so negation never traps. */
    if (prod.lo > (uint64_t)INT64_MAX) return false;
    *out = -(int64_t)prod.lo;
    return true;
}

static uint64_t fp_gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0ULL) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

/* Exact rational num / den with den > 0, gcd(|num|, den) == 1, |num| <= INT64_MAX. */
typedef struct fp_rat {
    int64_t num;
    int64_t den;
} fp_rat_t;

static bool fp_rat_make(int64_t num, int64_t den, fp_rat_t *out) {
    if (den == 0 || num == INT64_MIN || den == INT64_MIN) return false;
    if (den < 0) {
        num = -num;
        den = -den;
    }
    if (num == 0) {
        out->num = 0;
        out->den = 1;
        return true;
    }
    const uint64_t g = fp_gcd_u64(fp_abs_i64_u64(num), (uint64_t)den);
    if (g == 0ULL) return false;
    out->num = num / (int64_t)g;
    out->den = den / (int64_t)g;
    return true;
}

static bool fp_rat_add(fp_rat_t a, fp_rat_t b, fp_rat_t *out) {
    if (a.den <= 0 || b.den <= 0) return false;
    const uint64_t g = fp_gcd_u64((uint64_t)a.den, (uint64_t)b.den);
    if (g == 0ULL) return false;
    const int64_t da = a.den / (int64_t)g;
    const int64_t db = b.den / (int64_t)g;
    int64_t t1 = 0, t2 = 0, n = 0, d = 0;
    if (!fp_checked_mul_i64(a.num, db, &t1) ||
        !fp_checked_mul_i64(b.num, da, &t2) ||
        !fp_checked_add_i64(t1, t2, &n) ||
        !fp_checked_mul_i64(da, b.den, &d)) {
        return false;
    }
    return fp_rat_make(n, d, out);
}

static bool fp_rat_sub(fp_rat_t a, fp_rat_t b, fp_rat_t *out) {
    int64_t neg_num = 0;
    if (!fp_checked_neg_i64(b.num, &neg_num)) return false;
    b.num = neg_num;
    return fp_rat_add(a, b, out);
}

static bool fp_rat_mul(fp_rat_t a, fp_rat_t b, fp_rat_t *out) {
    if (a.den <= 0 || b.den <= 0) return false;
    /* Cross-cancel before multiplying to maximize overflow headroom. */
    const uint64_t g1 = fp_gcd_u64(fp_abs_i64_u64(a.num), (uint64_t)b.den);
    const uint64_t g2 = fp_gcd_u64(fp_abs_i64_u64(b.num), (uint64_t)a.den);
    if (g1 == 0ULL || g2 == 0ULL) return false;
    const int64_t an = a.num / (int64_t)g1;
    const int64_t bd = b.den / (int64_t)g1;
    const int64_t bn = b.num / (int64_t)g2;
    const int64_t ad = a.den / (int64_t)g2;
    int64_t n = 0, d = 0;
    if (!fp_checked_mul_i64(an, bn, &n) || !fp_checked_mul_i64(ad, bd, &d)) {
        return false;
    }
    return fp_rat_make(n, d, out);
}

static bool fp_rat_div(fp_rat_t a, fp_rat_t b, fp_rat_t *out) {
    if (a.den <= 0 || b.den <= 0 || b.num == 0 || b.num == INT64_MIN) return false;
    fp_rat_t inv;
    if (b.num < 0) {
        if (!fp_rat_make(-b.den, -b.num, &inv)) return false;
    } else {
        if (!fp_rat_make(b.den, b.num, &inv)) return false;
    }
    return fp_rat_mul(a, inv, out);
}

static bool fp_rat_pow_u32(fp_rat_t base, uint32_t exp, fp_rat_t *out) {
    if (base.num == 0 && exp == 0u) return false; /* 0^0 is convention-dependent -> fail closed */
    if (exp > 62u) return false;
    fp_rat_t res = { 1, 1 };
    fp_rat_t cur = base;
    uint32_t e = exp;
    while (e > 0u) {
        if ((e & 1u) != 0u) {
            if (!fp_rat_mul(res, cur, &res)) return false;
        }
        e >>= 1u;
        if (e > 0u) {
            if (!fp_rat_mul(cur, cur, &cur)) return false;
        }
    }
    *out = res;
    return true;
}

/* Format exact rational if and only if it is an exact integer OR an exact
 * terminating decimal (den = 2^a * 5^b with max(a,b) <= 12).
 * Returns false on non-terminating repeating fractions (e.g. 1/3) so caller
 * fails closed cleanly without rounding lies! */
static bool fp_rat_format_exact(fp_rat_t r, char *buf, size_t cap,
                                bool *out_is_i64, int64_t *out_i64, double *out_dbl) {
    if (r.den <= 0 || r.num == INT64_MIN) return false;
    if (r.den == 1) {
        const int n = snprintf(buf, cap, "%lld", (long long)r.num);
        if (n <= 0 || (size_t)n >= cap) return false;
        if (out_is_i64) *out_is_i64 = true;
        if (out_i64)    *out_i64    = r.num;
        if (out_dbl)    *out_dbl    = (double)r.num;
        return true;
    }

    uint64_t d = (uint64_t)r.den;
    uint32_t c2 = 0u, c5 = 0u;
    while ((d % 2ULL) == 0ULL) { d /= 2ULL; c2++; }
    while ((d % 5ULL) == 0ULL) { d /= 5ULL; c5++; }
    if (d != 1ULL) return false; /* non-terminating decimal -> fail closed */

    const uint32_t frac_digits = (c2 > c5) ? c2 : c5;
    if (frac_digits == 0u || frac_digits > 12u) return false;

    const bool neg = (r.num < 0);
    const uint64_t anum = fp_abs_i64_u64(r.num);
    const uint64_t den  = (uint64_t)r.den;
    const uint64_t ipart = anum / den;
    uint64_t rem = anum % den;

    char frac_str[16];
    for (uint32_t i = 0u; i < frac_digits; i++) {
        /* rem < den <= INT64_MAX; check rem * 10 safely */
        if (rem > UINT64_MAX / 10ULL) return false;
        rem *= 10ULL;
        const uint64_t q = rem / den;
        rem %= den;
        frac_str[i] = (char)('0' + q);
    }
    uint32_t flen = frac_digits;
    while (flen > 0u && frac_str[flen - 1u] == '0') flen--;
    frac_str[flen] = '\0';

    int n = 0;
    if (flen == 0u) {
        n = snprintf(buf, cap, "%s%llu", neg ? "-" : "", (unsigned long long)ipart);
    } else {
        n = snprintf(buf, cap, "%s%llu.%s", neg ? "-" : "", (unsigned long long)ipart, frac_str);
    }
    if (n <= 0 || (size_t)n >= cap) return false;
    if (out_is_i64) *out_is_i64 = false;
    if (out_i64)    *out_i64    = 0;
    if (out_dbl)    *out_dbl    = (double)r.num / (double)r.den;
    return true;
}

/* Format rational for unit conversion: exact decimal when terminating (<= 12 digits),
 * otherwise exact rounded 6-decimal double ONLY when finite and well-scaled (e.g. F->C). */
static bool fp_rat_format_unit(fp_rat_t r, char *buf, size_t cap,
                               bool *out_is_i64, int64_t *out_i64, double *out_dbl) {
    if (fp_rat_format_exact(r, buf, cap, out_is_i64, out_i64, out_dbl)) return true;
    const double val = (double)r.num / (double)r.den;
    if (!isfinite(val) || fabs(val) > 1e15) return false;
    int n = snprintf(buf, cap, "%.6f", val);
    if (n <= 0 || (size_t)n >= cap) return false;
    /* Strip trailing zeros after decimal point */
    char *dot = strchr(buf, '.');
    if (dot) {
        char *end = buf + strlen(buf);
        while (end > dot + 1 && end[-1] == '0') *(--end) = '\0';
        if (end > dot && end[-1] == '.') *(--end) = '\0';
    }
    if (strcmp(buf, "-0") == 0) {
        buf[0] = '0';
        buf[1] = '\0';
    }
    if (out_is_i64) *out_is_i64 = false;
    if (out_i64)    *out_i64    = 0;
    if (out_dbl)    *out_dbl    = val;
    return true;
}

/* Parse a strict unsigned decimal number (0..9 or ٠..٩ or ۰..۹, optional '.' or '٫').
 * Rejects leading zeros like "04" or "007" (allows "0" and "0.xxx"), rejects commas,
 * rejects scientific notation, rejects overflow. */
static bool fp_parse_unsigned_rat(const char *s, size_t len, size_t *io_pos,
                                  fp_rat_t *out, bool *out_had_dot) {
    const uint8_t *u = (const uint8_t *)s;
    size_t pos = *io_pos;
    uint32_t cp = 0u;
    size_t adv = 0u;
    if (!fp_utf8_decode_one(u, len, pos, &cp, &adv)) return false;

    int d0 = fp_digit_val(cp, NULL);
    if (d0 < 0) return false;

    int64_t int_val = 0;
    uint32_t int_digits = 0u;
    const bool first_zero = (d0 == 0);

    while (pos < len) {
        if (!fp_utf8_decode_one(u, len, pos, &cp, &adv)) return false;
        const int dv = fp_digit_val(cp, NULL);
        if (dv < 0) break;
        int_digits++;
        if (int_digits > 18u) return false;
        if (first_zero && int_digits > 1u) return false; /* reject "04", "007" */
        int64_t next = 0;
        if (!fp_checked_mul_i64(int_val, 10, &next) || !fp_checked_add_i64(next, dv, &int_val)) {
            return false;
        }
        pos += adv;
    }

    bool had_dot = false;
    int64_t frac_val = 0;
    int64_t frac_den = 1;
    uint32_t frac_digits = 0u;

    if (pos < len && fp_utf8_decode_one(u, len, pos, &cp, &adv) && (cp == '.' || cp == 0x066Bu)) {
        had_dot = true;
        pos += adv;
        while (pos < len) {
            if (!fp_utf8_decode_one(u, len, pos, &cp, &adv)) return false;
            const int dv = fp_digit_val(cp, NULL);
            if (dv < 0) break;
            frac_digits++;
            if (frac_digits > 9u) return false;
            int64_t next_f = 0, next_d = 0;
            if (!fp_checked_mul_i64(frac_val, 10, &next_f) ||
                !fp_checked_add_i64(next_f, dv, &frac_val) ||
                !fp_checked_mul_i64(frac_den, 10, &next_d)) {
                return false;
            }
            frac_den = next_d;
            pos += adv;
        }
        if (frac_digits == 0u) return false; /* reject trailing dot like "5." */
        /* Reject second dot like "1.2.3" */
        if (pos < len && fp_utf8_decode_one(u, len, pos, &cp, &adv) && (cp == '.' || cp == 0x066Bu)) {
            return false;
        }
    }

    int64_t scaled = 0, total = 0;
    if (!fp_checked_mul_i64(int_val, frac_den, &scaled) ||
        !fp_checked_add_i64(scaled, frac_val, &total) ||
        !fp_rat_make(total, frac_den, out)) {
        return false;
    }
    *io_pos = pos;
    if (out_had_dot) *out_had_dot = had_dot;
    return true;
}

/* =========================================================================
 * 3. Exact Calendar Primitives (Gregorian <-> Tabular Islamic Hijri Civil)
 * ========================================================================= */

static bool fp_greg_is_leap(int32_t y) {
    return ((y % 4 == 0) && (y % 100 != 0)) || (y % 400 == 0);
}

static bool fp_hijri_is_leap(int32_t y) {
    if (y < 1) return false;
    return ((11 * (int64_t)y + 14) % 30) < 11;
}

bool q4_rf_cal_greg_is_valid(int32_t y, int32_t m, int32_t d) {
    static const int32_t k_mdays[12] = { 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 };
    if (y < 1 || y > 9999 || m < 1 || m > 12 || d < 1) return false;
    int32_t max_d = k_mdays[m - 1];
    if (m == 2 && fp_greg_is_leap(y)) max_d = 29;
    return d <= max_d;
}

bool q4_rf_cal_hijri_is_valid(int32_t y, int32_t m, int32_t d) {
    if (y < 1 || y > 9666 || m < 1 || m > 12 || d < 1) return false;
    int32_t max_d = (m % 2 == 1) ? 30 : 29;
    if (m == 12 && fp_hijri_is_leap(y)) max_d = 30;
    return d <= max_d;
}

static int64_t fp_greg_to_jdn(int32_t gy, int32_t gm, int32_t gd) {
    int64_t y = (int64_t)gy - ((gm <= 2) ? 1 : 0);
    const int64_t era = y / 400;
    const int64_t yoe = y - era * 400;
    const int64_t doy = (153 * ((int64_t)gm + ((gm > 2) ? -3 : 9)) + 2) / 5 + (int64_t)gd - 1;
    const int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    const int64_t days_since_1970 = era * 146097 + doe - 719468;
    return days_since_1970 + 2440588;
}

static void fp_jdn_to_greg(int64_t jdn, int32_t *out_y, int32_t *out_m, int32_t *out_d) {
    const int64_t z   = (jdn - 2440588) + 719468;
    const int64_t era = z / 146097;
    const int64_t doe = z - era * 146097;
    const int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    int64_t y         = yoe + era * 400;
    const int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const int64_t mp  = (5 * doy + 2) / 153;
    const int64_t d   = doy - (153 * mp + 2) / 5 + 1;
    const int64_t m   = mp + ((mp < 10) ? 3 : -9);
    y += (m <= 2) ? 1 : 0;
    *out_y = (int32_t)y;
    *out_m = (int32_t)m;
    *out_d = (int32_t)d;
}

/* Tabular Islamic (Hijri Civil / Kuwaity) epoch: 1 Muharram 1 AH = JDN 1948440
 * (Friday, 16 July 622 CE Julian / 19 July 622 CE proleptic Gregorian). */
#define Q4_RF_HIJRI_EPOCH_JDN 1948440LL

static int64_t fp_hijri_year_start_jdn(int64_t hy) {
    return Q4_RF_HIJRI_EPOCH_JDN + 354LL * (hy - 1LL) + (11LL * hy + 3LL) / 30LL;
}

static int64_t fp_hijri_to_jdn(int32_t hy, int32_t hm, int32_t hd) {
    return fp_hijri_year_start_jdn((int64_t)hy) +
           (59LL * ((int64_t)hm - 1LL) + 1LL) / 2LL +
           ((int64_t)hd - 1LL);
}

bool q4_rf_cal_greg_to_hijri_tabular(int32_t gy, int32_t gm, int32_t gd,
                                     int32_t *out_hy, int32_t *out_hm, int32_t *out_hd) {
    if (!out_hy || !out_hm || !out_hd || !q4_rf_cal_greg_is_valid(gy, gm, gd)) return false;
    const int64_t jdn = fp_greg_to_jdn(gy, gm, gd);
    if (jdn < Q4_RF_HIJRI_EPOCH_JDN) return false;

    const int64_t d = jdn - Q4_RF_HIJRI_EPOCH_JDN;
    int64_t hy = (30LL * d + 10646LL) / 10631LL;
    if (hy < 1LL) hy = 1LL;
    while (fp_hijri_year_start_jdn(hy) > jdn) hy--;
    while (fp_hijri_year_start_jdn(hy + 1LL) <= jdn) hy++;
    if (hy < 1LL || hy > 9666LL) return false;

    const int64_t doy = jdn - fp_hijri_year_start_jdn(hy);
    int64_t hm = (doy * 2LL + 1LL) / 59LL + 1LL;
    if (hm > 12LL) hm = 12LL;
    while (hm > 1LL && (59LL * (hm - 1LL) + 1LL) / 2LL > doy) hm--;
    while (hm < 12LL && (59LL * hm + 1LL) / 2LL <= doy) hm++;
    const int64_t hd = doy - (59LL * (hm - 1LL) + 1LL) / 2LL + 1LL;

    if (!q4_rf_cal_hijri_is_valid((int32_t)hy, (int32_t)hm, (int32_t)hd)) return false;
    *out_hy = (int32_t)hy;
    *out_hm = (int32_t)hm;
    *out_hd = (int32_t)hd;
    return true;
}

bool q4_rf_cal_hijri_tabular_to_greg(int32_t hy, int32_t hm, int32_t hd,
                                     int32_t *out_gy, int32_t *out_gm, int32_t *out_gd) {
    if (!out_gy || !out_gm || !out_gd || !q4_rf_cal_hijri_is_valid(hy, hm, hd)) return false;
    const int64_t jdn = fp_hijri_to_jdn(hy, hm, hd);
    if (jdn < 1721426LL || jdn > 5373484LL) return false; /* [0001-01-01 .. 9999-12-31] */
    int32_t gy = 0, gm = 0, gd = 0;
    fp_jdn_to_greg(jdn, &gy, &gm, &gd);
    if (!q4_rf_cal_greg_is_valid(gy, gm, gd)) return false;
    *out_gy = gy;
    *out_gm = gm;
    *out_gd = gd;
    return true;
}

int q4_rf_cal_greg_weekday(int32_t gy, int32_t gm, int32_t gd) {
    if (!q4_rf_cal_greg_is_valid(gy, gm, gd)) return -1;
    const int64_t jdn = fp_greg_to_jdn(gy, gm, gd);
    const int64_t w = jdn % 7LL;
    return (int)((w < 0LL) ? (w + 7LL) : w); /* 0=Mon, 1=Tue, ..., 6=Sun */
}

/* =========================================================================
 * 4. Domain 4: Zero-Ambiguity Tool-Intent Pre-Classification Hints
 * ========================================================================= */

static bool fp_ascii_eq_ci_n(const char *a, size_t alen, const char *lit) {
    const size_t llen = strlen(lit);
    if (alen != llen) return false;
    for (size_t i = 0u; i < llen; i++) {
        if (fp_ascii_lower(a[i]) != fp_ascii_lower(lit[i])) return false;
    }
    return true;
}

static bool fp_try_tool_hint(const char *q, size_t len, bool is_ar,
                             q4_rf_fastpath_result_t *res) {
    if (len < 4u) return false;
    /* Must start with explicit '@' (MCP handle) or '/' (slash command) */
    if (q[0] != '@' && q[0] != '/') return false;

    /* Find first whitespace separating command token from non-empty argument payload */
    const uint8_t *u = (const uint8_t *)q;
    size_t pos = 0u;
    size_t tok_end = 0u;
    while (pos < len) {
        uint32_t cp = 0u;
        size_t adv = 0u;
        if (!fp_utf8_decode_one(u, len, pos, &cp, &adv)) return false;
        if (fp_is_space_cp(cp)) {
            tok_end = pos;
            break;
        }
        pos += adv;
    }
    if (tok_end == 0u) return false; /* bare "@pc" or "/image" with no payload -> fail closed */

    /* Ensure non-empty payload follows whitespace */
    size_t p = tok_end;
    while (p < len) {
        uint32_t cp = 0u;
        size_t adv = 0u;
        if (!fp_utf8_decode_one(u, len, p, &cp, &adv)) return false;
        if (!fp_is_space_cp(cp)) break;
        p += adv;
    }
    if (p >= len) return false;

    q4_rf_fp_tool_t tool = Q4_RF_FP_TOOL_NONE;
    q4_rf_route_t   route = Q4_RF_ROUTE_TIER0;
    q4_rf_handle_t  handle = Q4_RF_HANDLE_NONE;

    if (q[0] == '@') {
        if (fp_ascii_eq_ci_n(q, tok_end, "@pc")) {
            tool   = Q4_RF_FP_TOOL_MCP_REMOTE;
            route  = Q4_RF_ROUTE_MCP;
            handle = Q4_RF_HANDLE_PC;
        } else if (fp_ascii_eq_ci_n(q, tok_end, "@me")) {
            tool   = Q4_RF_FP_TOOL_MCP_REMOTE;
            route  = Q4_RF_ROUTE_MCP;
            handle = Q4_RF_HANDLE_ME;
        } else {
            return false;
        }
    } else {
        /* Explicit slash commands (EN + Arabic) */
        if (fp_ascii_eq_ci_n(q, tok_end, "/image") ||
            fp_ascii_eq_ci_n(q, tok_end, "/img") ||
            (tok_end == strlen("/\xD8\xB5\xD9\x88\xD8\xB1\xD8\xA9") &&
             memcmp(q, "/\xD8\xB5\xD9\x88\xD8\xB1\xD8\xA9", tok_end) == 0)) {
            tool   = Q4_RF_FP_TOOL_IMAGE_GEN;
            route  = Q4_RF_ROUTE_MEDIA;
            handle = Q4_RF_HANDLE_NONE;
        } else if (fp_ascii_eq_ci_n(q, tok_end, "/ocr") ||
                   fp_ascii_eq_ci_n(q, tok_end, "/scan") ||
                   fp_ascii_eq_ci_n(q, tok_end, "/waraqa") ||
                   (tok_end == strlen("/\xD9\x85\xD8\xB3\xD8\xAD") &&
                    memcmp(q, "/\xD9\x85\xD8\xB3\xD8\xAD", tok_end) == 0) ||
                   (tok_end == strlen("/\xD9\x88\xD8\xB1\xD9\x82\xD8\xA9") &&
                    memcmp(q, "/\xD9\x88\xD8\xB1\xD9\x82\xD8\xA9", tok_end) == 0)) {
            tool   = Q4_RF_FP_TOOL_OCR_SCAN;
            route  = Q4_RF_ROUTE_MEDIA;
            handle = Q4_RF_HANDLE_NONE;
        } else if (fp_ascii_eq_ci_n(q, tok_end, "/voice") ||
                   fp_ascii_eq_ci_n(q, tok_end, "/tts") ||
                   fp_ascii_eq_ci_n(q, tok_end, "/asr") ||
                   fp_ascii_eq_ci_n(q, tok_end, "/transcribe") ||
                   (tok_end == strlen("/\xD8\xB5\xD9\x88\xD8\xAA") &&
                    memcmp(q, "/\xD8\xB5\xD9\x88\xD8\xAA", tok_end) == 0)) {
            tool   = Q4_RF_FP_TOOL_VOICE_AUDIO;
            route  = Q4_RF_ROUTE_MEDIA;
            handle = Q4_RF_HANDLE_NONE;
        } else if (fp_ascii_eq_ci_n(q, tok_end, "/office") ||
                   fp_ascii_eq_ci_n(q, tok_end, "/doc") ||
                   fp_ascii_eq_ci_n(q, tok_end, "/docx") ||
                   fp_ascii_eq_ci_n(q, tok_end, "/xlsx") ||
                   fp_ascii_eq_ci_n(q, tok_end, "/pptx") ||
                   fp_ascii_eq_ci_n(q, tok_end, "/pdf") ||
                   (tok_end == strlen("/\xD9\x85\xD9\x83\xD8\xAA\xD8\xA8") &&
                    memcmp(q, "/\xD9\x85\xD9\x83\xD8\xAA\xD8\xA8", tok_end) == 0)) {
            tool   = Q4_RF_FP_TOOL_OFFICE_DOC;
            route  = Q4_RF_ROUTE_TIER1;
            handle = Q4_RF_HANDLE_NONE;
        } else {
            return false;
        }
    }

    res->status           = Q4_RF_FP_TOOL_HINT;
    res->kind             = Q4_RF_FP_KIND_TOOL_HINT;
    res->lang             = is_ar ? Q4_RF_FP_LANG_AR : Q4_RF_FP_LANG_EN;
    res->tool_hint        = tool;
    res->suggested_route  = (uint32_t)route;
    res->suggested_handle = (uint32_t)handle;
    snprintf(res->route_json, sizeof(res->route_json),
             "{\"route\":\"%s\",\"handle\":\"%s\"}",
             q4_reflex_route_name(route), q4_reflex_handle_name(handle));
    return true;
}

/* =========================================================================
 * 5. String Tokenization Helpers (Space-Separated UTF-8 Tokens)
 * ========================================================================= */

#define FP_MAX_TOKS 12u

typedef struct fp_tok {
    const char *ptr;
    size_t      len;
} fp_tok_t;

static void fp_strip_trailing_qmark(const char *s, size_t *io_len) {
    size_t l = *io_len;
    while (l > 0u) {
        if (s[l - 1u] == '?' || s[l - 1u] == '=') {
            l--;
        } else if (l >= 2u && (uint8_t)s[l - 2u] == 0xD8u && (uint8_t)s[l - 1u] == 0x9Fu) {
            /* Arabic question mark U+061F (؟) */
            l -= 2u;
        } else if (s[l - 1u] == ' ' || s[l - 1u] == '\t') {
            l--;
        } else {
            break;
        }
    }
    *io_len = l;
}

static bool fp_split_tokens(const char *s, size_t len, fp_tok_t toks[FP_MAX_TOKS], uint32_t *out_n) {
    const uint8_t *u = (const uint8_t *)s;
    size_t pos = 0u;
    uint32_t n = 0u;
    while (pos < len) {
        uint32_t cp = 0u;
        size_t adv = 0u;
        while (pos < len && fp_utf8_decode_one(u, len, pos, &cp, &adv) && fp_is_space_cp(cp)) {
            pos += adv;
        }
        if (pos >= len) break;
        if (n >= FP_MAX_TOKS) return false;
        const size_t start = pos;
        while (pos < len && fp_utf8_decode_one(u, len, pos, &cp, &adv) && !fp_is_space_cp(cp)) {
            pos += adv;
        }
        toks[n].ptr = s + start;
        toks[n].len = pos - start;
        n++;
    }
    *out_n = n;
    return true;
}

static bool fp_tok_eq_utf8(fp_tok_t t, const char *lit) {
    const size_t llen = strlen(lit);
    return t.len == llen && memcmp(t.ptr, lit, llen) == 0;
}

static bool fp_tok_eq_ci(fp_tok_t t, const char *lit) {
    return fp_ascii_eq_ci_n(t.ptr, t.len, lit);
}

/* =========================================================================
 * 6. Domain 3: Exact Calendar Query Evaluator (Gregorian <-> Tabular Hijri)
 * ========================================================================= */

/* Parse exact YYYY-MM-DD (supporting 0..9, ٠..٩, ۰..۹; 4-digit year, 2-digit month & day) */
static bool fp_parse_iso_date(const char *s, size_t len,
                              int32_t *out_y, int32_t *out_m, int32_t *out_d) {
    const uint8_t *u = (const uint8_t *)s;
    size_t pos = 0u;
    int vals[3] = { 0, 0, 0 };
    const uint32_t need[3] = { 4u, 2u, 2u };

    for (int part = 0; part < 3; part++) {
        for (uint32_t i = 0u; i < need[part]; i++) {
            uint32_t cp = 0u;
            size_t adv = 0u;
            if (!fp_utf8_decode_one(u, len, pos, &cp, &adv)) return false;
            const int dv = fp_digit_val(cp, NULL);
            if (dv < 0) return false;
            vals[part] = vals[part] * 10 + dv;
            pos += adv;
        }
        if (part < 2) {
            if (pos >= len || s[pos] != '-') return false;
            pos++;
        }
    }
    if (pos != len) return false;
    *out_y = vals[0];
    *out_m = vals[1];
    *out_d = vals[2];
    return true;
}

static bool fp_is_to_sep(fp_tok_t t) {
    return fp_tok_eq_ci(t, "to") ||
           fp_tok_eq_ci(t, "in") ||
           fp_tok_eq_utf8(t, "\xD8\xA5\xD9\x84\xD9\x89") || /* إلى */
           fp_tok_eq_utf8(t, "\xD8\xA7\xD9\x84\xD9\x89");    /* الى */
}

static bool fp_is_hijri_word(fp_tok_t t) {
    return fp_tok_eq_ci(t, "hijri") ||
           fp_tok_eq_utf8(t, "\xD9\x87\xD8\xAC\xD8\xB1\xD9\x8A") ||         /* هجري */
           fp_tok_eq_utf8(t, "\xD8\xA7\xD9\x84\xD9\x87\xD8\xAC\xD8\xB1\xD9\x8A"); /* الهجري */
}

static bool fp_is_greg_word(fp_tok_t t) {
    return fp_tok_eq_ci(t, "gregorian") ||
           fp_tok_eq_utf8(t, "\xD9\x85\xD9\x8A\xD9\x84\xD8\xA7\xD8\xAF\xD9\x8A") ||         /* ميلادي */
           fp_tok_eq_utf8(t, "\xD8\xA7\xD9\x84\xD9\x85\xD9\x8A\xD9\x84\xD8\xA7\xD8\xAF\xD9\x8A"); /* الميلادي */
}

static bool fp_try_calendar(const char *q, size_t len, bool is_ar, bool eastern_digits,
                            q4_rf_fastpath_result_t *res) {
    static const char *const k_wday_en[7] = {
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    };
    static const char *const k_wday_ar[7] = {
        "\xD8\xA7\xD9\x84\xD8\xA5\xD8\xAB\xD9\x86\xD9\x8A\xD9\x86", /* الإثنين */
        "\xD8\xA7\xD9\x84\xD8\xAB\xD9\x84\xD8\xA7\xD8\xAB\xD8\xA7\xD8\xA1", /* الثلاثاء */
        "\xD8\xA7\xD9\x84\xD8\xA3\xD8\xB1\xD8\xA8\xD8\xB9\xD8\xA7\xD8\xA1", /* الأربعاء */
        "\xD8\xA7\xD9\x84\xD8\xAE\xD9\x85\xD9\x8A\xD8\xB3", /* الخميس */
        "\xD8\xA7\xD9\x84\xD8\xAC\xD9\x85\xD8\xB9\xD8\xA9", /* الجمعة */
        "\xD8\xA7\xD9\x84\xD8\xB3\xD8\xA8\xD8\xAA", /* السبت */
        "\xD8\xA7\xD9\x84\xD8\xA3\xD8\xAD\xD8\xAF"  /* الأحد */
    };

    size_t clen = len;
    fp_strip_trailing_qmark(q, &clen);
    if (clen == 0u) return false;

    fp_tok_t toks[FP_MAX_TOKS];
    uint32_t nt = 0u;
    if (!fp_split_tokens(q, clen, toks, &nt) || nt < 2u || nt > 5u) return false;

    /* Strip optional leading "convert" / "تحويل" / "حول" */
    uint32_t i = 0u;
    if (fp_tok_eq_ci(toks[0], "convert") ||
        fp_tok_eq_utf8(toks[0], "\xD8\xAA\xD8\xAD\xD9\x88\xD9\x8A\xD9\x84") || /* تحويل */
        fp_tok_eq_utf8(toks[0], "\xD8\xAD\xD9\x88\xD9\x84")) {                 /* حول */
        i = 1u;
    }
    const uint32_t rem = nt - i;

    /* Pattern A: Exact Gregorian weekday:
     *   "weekday YYYY-MM-DD" | "day of week YYYY-MM-DD" | "يوم الأسبوع YYYY-MM-DD" */
    int32_t y = 0, m = 0, d = 0;
    bool is_weekday = false;
    if (rem == 2u && fp_tok_eq_ci(toks[i], "weekday") &&
        fp_parse_iso_date(toks[i + 1u].ptr, toks[i + 1u].len, &y, &m, &d)) {
        is_weekday = true;
    } else if (rem == 4u && fp_tok_eq_ci(toks[i], "day") && fp_tok_eq_ci(toks[i + 1u], "of") &&
               fp_tok_eq_ci(toks[i + 2u], "week") &&
               fp_parse_iso_date(toks[i + 3u].ptr, toks[i + 3u].len, &y, &m, &d)) {
        is_weekday = true;
    } else if (rem == 3u &&
               fp_tok_eq_utf8(toks[i], "\xD9\x8A\xD9\x88\xD9\x85") && /* يوم */
               (fp_tok_eq_utf8(toks[i + 1u], "\xD8\xA7\xD9\x84\xD8\xA3\xD8\xB3\xD8\xA8\xD9\x88\xD8\xB9") || /* الأسبوع */
                fp_tok_eq_utf8(toks[i + 1u], "\xD8\xA7\xD9\x84\xD8\xA7\xD8\xB3\xD8\xA8\xD9\x88\xD8\xB9")) && /* الاسبوع */
               fp_parse_iso_date(toks[i + 2u].ptr, toks[i + 2u].len, &y, &m, &d)) {
        is_weekday = true;
    }

    if (is_weekday) {
        const int wd = q4_rf_cal_greg_weekday(y, m, d);
        if (wd < 0 || wd > 6) return false;
        res->status          = Q4_RF_FP_SOLVED;
        res->kind            = Q4_RF_FP_KIND_CALENDAR;
        res->lang            = is_ar ? Q4_RF_FP_LANG_AR : Q4_RF_FP_LANG_EN;
        res->suggested_route = (uint32_t)Q4_RF_ROUTE_TIER0;
        res->suggested_handle = (uint32_t)Q4_RF_HANDLE_NONE;
        res->has_exact_i64   = true;
        res->exact_i64       = (int64_t)wd;
        res->numeric_value   = (double)wd;
        snprintf(res->answer, sizeof(res->answer), "%s", k_wday_en[wd]);
        if (is_ar) {
            snprintf(res->answer_ar, sizeof(res->answer_ar), "%s", k_wday_ar[wd]);
        }
        return true;
    }

    /* Pattern B: Gregorian -> Hijri (tabular/civil):
     *   [gregorian] YYYY-MM-DD [gregorian] (to|in|إلى|الى) hijri */
    bool g2h = false;
    bool h2g = false;
    if (rem == 3u && fp_is_to_sep(toks[i + 1u])) {
        if (fp_is_hijri_word(toks[i + 2u]) &&
            fp_parse_iso_date(toks[i].ptr, toks[i].len, &y, &m, &d)) {
            g2h = true;
        }
    } else if (rem == 4u && fp_is_to_sep(toks[i + 2u])) {
        if (fp_is_greg_word(toks[i]) && fp_is_hijri_word(toks[i + 3u]) &&
            fp_parse_iso_date(toks[i + 1u].ptr, toks[i + 1u].len, &y, &m, &d)) {
            g2h = true;
        } else if (fp_is_greg_word(toks[i + 1u]) && fp_is_hijri_word(toks[i + 3u]) &&
                   fp_parse_iso_date(toks[i].ptr, toks[i].len, &y, &m, &d)) {
            g2h = true;
        } else if (fp_is_hijri_word(toks[i]) && fp_is_greg_word(toks[i + 3u]) &&
                   fp_parse_iso_date(toks[i + 1u].ptr, toks[i + 1u].len, &y, &m, &d)) {
            h2g = true;
        } else if (fp_is_hijri_word(toks[i + 1u]) && fp_is_greg_word(toks[i + 3u]) &&
                   fp_parse_iso_date(toks[i].ptr, toks[i].len, &y, &m, &d)) {
            h2g = true;
        }
    }

    if (g2h) {
        int32_t hy = 0, hm = 0, hd = 0;
        if (!q4_rf_cal_greg_to_hijri_tabular(y, m, d, &hy, &hm, &hd)) return false;
        res->status           = Q4_RF_FP_SOLVED;
        res->kind             = Q4_RF_FP_KIND_CALENDAR;
        res->lang             = is_ar ? Q4_RF_FP_LANG_AR : Q4_RF_FP_LANG_EN;
        res->suggested_route  = (uint32_t)Q4_RF_ROUTE_TIER0;
        res->suggested_handle = (uint32_t)Q4_RF_HANDLE_NONE;
        res->has_exact_i64    = true;
        res->exact_i64        = (int64_t)hy * 10000LL + (int64_t)hm * 100LL + (int64_t)hd;
        res->numeric_value    = (double)res->exact_i64;
        snprintf(res->answer, sizeof(res->answer),
                 "%04d-%02d-%02d AH (Hijri tabular/civil)", hy, hm, hd);
        if (is_ar || eastern_digits) {
            char tmp[128];
            snprintf(tmp, sizeof(tmp), "%04d-%02d-%02d \xD9\x87\xD9\x80 (\xD9\x87\xD8\xAC\xD8\xB1\xD9\x8A \xD8\xAD\xD8\xB3\xD8\xA7\xD8\xA8\xD9\x8A)",
                     hy, hm, hd);
            if (eastern_digits) {
                fp_to_eastern_arabic_digits(tmp, res->answer_ar, sizeof(res->answer_ar));
            } else {
                snprintf(res->answer_ar, sizeof(res->answer_ar), "%s", tmp);
            }
        }
        return true;
    }

    if (h2g) {
        int32_t gy = 0, gm = 0, gd = 0;
        if (!q4_rf_cal_hijri_tabular_to_greg(y, m, d, &gy, &gm, &gd)) return false;
        res->status           = Q4_RF_FP_SOLVED;
        res->kind             = Q4_RF_FP_KIND_CALENDAR;
        res->lang             = is_ar ? Q4_RF_FP_LANG_AR : Q4_RF_FP_LANG_EN;
        res->suggested_route  = (uint32_t)Q4_RF_ROUTE_TIER0;
        res->suggested_handle = (uint32_t)Q4_RF_HANDLE_NONE;
        res->has_exact_i64    = true;
        res->exact_i64        = (int64_t)gy * 10000LL + (int64_t)gm * 100LL + (int64_t)gd;
        res->numeric_value    = (double)res->exact_i64;
        snprintf(res->answer, sizeof(res->answer),
                 "%04d-%02d-%02d CE (from Hijri tabular/civil)", gy, gm, gd);
        if (is_ar || eastern_digits) {
            char tmp[128];
            snprintf(tmp, sizeof(tmp), "%04d-%02d-%02d \xD9\x85 (\xD9\x85\xD9\x86 \xD9\x87\xD8\xAC\xD8\xB1\xD9\x8A \xD8\xAD\xD8\xB3\xD8\xA7\xD8\xA8\xD9\x8A)",
                     gy, gm, gd);
            if (eastern_digits) {
                fp_to_eastern_arabic_digits(tmp, res->answer_ar, sizeof(res->answer_ar));
            } else {
                snprintf(res->answer_ar, sizeof(res->answer_ar), "%s", tmp);
            }
        }
        return true;
    }

    return false;
}

/* =========================================================================
 * 7. Domain 2: Exact SI / Metric / Temperature / IEC-Byte Unit Conversions
 * ========================================================================= */

typedef enum fp_unit_family_e {
    FP_UF_NONE = 0,
    FP_UF_LENGTH,
    FP_UF_MASS,
    FP_UF_TEMP,
    FP_UF_BYTES,
    FP_UF_TIME,
    FP_UF_VOLUME
} fp_unit_family_t;

typedef enum fp_temp_scale_e {
    FP_TEMP_C = 0,
    FP_TEMP_F = 1,
    FP_TEMP_K = 2
} fp_temp_scale_t;

typedef struct fp_unit_def {
    const char      *name;
    bool             case_sensitive;
    fp_unit_family_t family;
    const char      *canon_sym;
    int64_t          num; /* exact factor to family base unit (or temp_scale enum for TEMP) */
    int64_t          den;
} fp_unit_def_t;

/* Every factor below is an exact internationally standardized rational definition.
 * Intentionally OMITS ambiguous units: ton/tons, رطل, gallon/cup/pint/fl oz,
 * KB/MB/GB/TB (SI vs binary ambiguity), month/year (variable length). */
static const fp_unit_def_t k_units[] = {
    /* Length (base = meter) */
    { "mm",          false, FP_UF_LENGTH, "mm",  1LL,         1000LL },
    { "millimeter",  false, FP_UF_LENGTH, "mm",  1LL,         1000LL },
    { "millimeters", false, FP_UF_LENGTH, "mm",  1LL,         1000LL },
    { "millimetre",  false, FP_UF_LENGTH, "mm",  1LL,         1000LL },
    { "millimetres", false, FP_UF_LENGTH, "mm",  1LL,         1000LL },
    { "\xD9\x85\xD9\x84\xD9\x85", true, FP_UF_LENGTH, "mm", 1LL, 1000LL }, /* ملم */
    { "cm",          false, FP_UF_LENGTH, "cm",  1LL,          100LL },
    { "centimeter",  false, FP_UF_LENGTH, "cm",  1LL,          100LL },
    { "centimeters", false, FP_UF_LENGTH, "cm",  1LL,          100LL },
    { "centimetre",  false, FP_UF_LENGTH, "cm",  1LL,          100LL },
    { "centimetres", false, FP_UF_LENGTH, "cm",  1LL,          100LL },
    { "\xD8\xB3\xD9\x85", true, FP_UF_LENGTH, "cm", 1LL, 100LL }, /* سم */
    { "m",           false, FP_UF_LENGTH, "m",   1LL,            1LL },
    { "meter",       false, FP_UF_LENGTH, "m",   1LL,            1LL },
    { "meters",      false, FP_UF_LENGTH, "m",   1LL,            1LL },
    { "metre",       false, FP_UF_LENGTH, "m",   1LL,            1LL },
    { "metres",      false, FP_UF_LENGTH, "m",   1LL,            1LL },
    { "\xD9\x85", true, FP_UF_LENGTH, "m", 1LL, 1LL }, /* م */
    { "\xD9\x85\xD8\xAA\xD8\xB1", true, FP_UF_LENGTH, "m", 1LL, 1LL }, /* متر */
    { "km",          false, FP_UF_LENGTH, "km",  1000LL,         1LL },
    { "kilometer",   false, FP_UF_LENGTH, "km",  1000LL,         1LL },
    { "kilometers",  false, FP_UF_LENGTH, "km",  1000LL,         1LL },
    { "kilometre",   false, FP_UF_LENGTH, "km",  1000LL,         1LL },
    { "kilometres",  false, FP_UF_LENGTH, "km",  1000LL,         1LL },
    { "\xD9\x83\xD9\x85", true, FP_UF_LENGTH, "km", 1000LL, 1LL }, /* كم (only in unit slot!) */
    { "\xD9\x83\xD9\x8A\xD9\x84\xD9\x88\xD9\x85\xD8\xAA\xD8\xB1", true, FP_UF_LENGTH, "km", 1000LL, 1LL }, /* كيلومتر */
    { "in",          false, FP_UF_LENGTH, "in",  254LL,      10000LL },
    { "inch",        false, FP_UF_LENGTH, "in",  254LL,      10000LL },
    { "inches",      false, FP_UF_LENGTH, "in",  254LL,      10000LL },
    { "\xD8\xA8\xD9\x88\xD8\xB5\xD8\xA9", true, FP_UF_LENGTH, "in", 254LL, 10000LL }, /* بوصة */
    { "\xD8\xA5\xD9\x86\xD8\xB4", true, FP_UF_LENGTH, "in", 254LL, 10000LL }, /* إنش */
    { "ft",          false, FP_UF_LENGTH, "ft",  3048LL,     10000LL },
    { "foot",        false, FP_UF_LENGTH, "ft",  3048LL,     10000LL },
    { "feet",        false, FP_UF_LENGTH, "ft",  3048LL,     10000LL },
    { "\xD9\x82\xD8\xAF\xD9\x85", true, FP_UF_LENGTH, "ft", 3048LL, 10000LL }, /* قدم */
    { "yd",          false, FP_UF_LENGTH, "yd",  9144LL,     10000LL },
    { "yard",        false, FP_UF_LENGTH, "yd",  9144LL,     10000LL },
    { "yards",       false, FP_UF_LENGTH, "yd",  9144LL,     10000LL },
    { "\xD9\x8A\xD8\xA7\xD8\xB1\xD8\xAF\xD8\xA9", true, FP_UF_LENGTH, "yd", 9144LL, 10000LL }, /* ياردة */
    { "mi",          false, FP_UF_LENGTH, "mi",  1609344LL,   1000LL },
    { "mile",        false, FP_UF_LENGTH, "mi",  1609344LL,   1000LL },
    { "miles",       false, FP_UF_LENGTH, "mi",  1609344LL,   1000LL },
    { "\xD9\x85\xD9\x8A\xD9\x84", true, FP_UF_LENGTH, "mi", 1609344LL, 1000LL }, /* ميل */

    /* Mass (base = gram; international avoirdupois lb = 453.59237 g exact) */
    { "mg",          false, FP_UF_MASS, "mg",    1LL,             1000LL },
    { "milligram",   false, FP_UF_MASS, "mg",    1LL,             1000LL },
    { "milligrams",  false, FP_UF_MASS, "mg",    1LL,             1000LL },
    { "\xD9\x85\xD9\x84\xD8\xBA", true, FP_UF_MASS, "mg", 1LL, 1000LL }, /* ملغ */
    { "g",           false, FP_UF_MASS, "g",     1LL,                1LL },
    { "gram",        false, FP_UF_MASS, "g",     1LL,                1LL },
    { "grams",       false, FP_UF_MASS, "g",     1LL,                1LL },
    { "\xD8\xAC\xD9\x85", true, FP_UF_MASS, "g", 1LL, 1LL }, /* جم */
    { "\xD8\xBA", true, FP_UF_MASS, "g", 1LL, 1LL }, /* غ */
    { "\xD8\xBA\xD8\xB1\xD8\xA7\xD9\x85", true, FP_UF_MASS, "g", 1LL, 1LL }, /* غرام */
    { "\xD8\xAC\xD8\xB1\xD8\xA7\xD9\x85", true, FP_UF_MASS, "g", 1LL, 1LL }, /* جرام */
    { "kg",          false, FP_UF_MASS, "kg",    1000LL,             1LL },
    { "kilogram",    false, FP_UF_MASS, "kg",    1000LL,             1LL },
    { "kilograms",   false, FP_UF_MASS, "kg",    1000LL,             1LL },
    { "\xD9\x83\xD8\xAC\xD9\x85", true, FP_UF_MASS, "kg", 1000LL, 1LL }, /* كجم */
    { "\xD9\x83\xD8\xBA", true, FP_UF_MASS, "kg", 1000LL, 1LL }, /* كغ */
    { "\xD9\x83\xD9\x8A\xD9\x84\xD9\x88\xD8\xAC\xD8\xB1\xD8\xA7\xD9\x85", true, FP_UF_MASS, "kg", 1000LL, 1LL }, /* كيلوجرام */
    { "\xD9\x83\xD9\x8A\xD9\x84\xD9\x88\xD8\xBA\xD8\xB1\xD8\xA7\xD9\x85", true, FP_UF_MASS, "kg", 1000LL, 1LL }, /* كيلوغرام */
    { "tonne",       false, FP_UF_MASS, "t",     1000000LL,          1LL },
    { "tonnes",      false, FP_UF_MASS, "t",     1000000LL,          1LL },
    { "oz",          false, FP_UF_MASS, "oz",    45359237LL,   1600000LL },
    { "ounce",       false, FP_UF_MASS, "oz",    45359237LL,   1600000LL },
    { "ounces",      false, FP_UF_MASS, "oz",    45359237LL,   1600000LL },
    { "\xD8\xA3\xD9\x88\xD9\x86\xD8\xB5\xD8\xA9", true, FP_UF_MASS, "oz", 45359237LL, 1600000LL }, /* أونصة */
    { "lb",          false, FP_UF_MASS, "lb",    45359237LL,    100000LL },
    { "lbs",         false, FP_UF_MASS, "lb",    45359237LL,    100000LL },
    { "pound",       false, FP_UF_MASS, "lb",    45359237LL,    100000LL },
    { "pounds",      false, FP_UF_MASS, "lb",    45359237LL,    100000LL },
    { "\xD8\xA8\xD8\xA7\xD9\x88\xD9\x86\xD8\xAF", true, FP_UF_MASS, "lb", 45359237LL, 100000LL }, /* باوند */

    /* Temperature (affine exact formulas; num = fp_temp_scale_t) */
    { "c",           false, FP_UF_TEMP, "C",     FP_TEMP_C, 1LL },
    { "\xC2\xB0" "c", false, FP_UF_TEMP, "C",    FP_TEMP_C, 1LL }, /* °C */
    { "\xC2\xB0" "C", false, FP_UF_TEMP, "C",    FP_TEMP_C, 1LL },
    { "celsius",     false, FP_UF_TEMP, "C",     FP_TEMP_C, 1LL },
    { "\xD9\x85\xD8\xA6\xD9\x88\xD9\x8A\xD8\xA9", true, FP_UF_TEMP, "C", FP_TEMP_C, 1LL }, /* مئوية */
    { "\xD8\xB3\xD9\x8A\xD9\x84\xD9\x8A\xD8\xB2\xD9\x8A", true, FP_UF_TEMP, "C", FP_TEMP_C, 1LL }, /* سيليزي */
    { "\xD8\xB3\xD9\x8A\xD9\x84\xD8\xB3\xD9\x8A\xD9\x88\xD8\xB3", true, FP_UF_TEMP, "C", FP_TEMP_C, 1LL }, /* سيلسيوس */
    { "f",           false, FP_UF_TEMP, "F",     FP_TEMP_F, 1LL },
    { "\xC2\xB0" "f", false, FP_UF_TEMP, "F",    FP_TEMP_F, 1LL }, /* °F */
    { "\xC2\xB0" "F", false, FP_UF_TEMP, "F",    FP_TEMP_F, 1LL },
    { "fahrenheit",  false, FP_UF_TEMP, "F",     FP_TEMP_F, 1LL },
    { "\xD9\x81\xD9\x87\xD8\xB1\xD9\x86\xD9\x87\xD8\xA7\xD9\x8A\xD8\xAA", true, FP_UF_TEMP, "F", FP_TEMP_F, 1LL }, /* فهرنهايت */
    { "k",           false, FP_UF_TEMP, "K",     FP_TEMP_K, 1LL },
    { "kelvin",      false, FP_UF_TEMP, "K",     FP_TEMP_K, 1LL },
    { "\xD9\x83\xD9\x84\xD9\x81\xD9\x86", true, FP_UF_TEMP, "K", FP_TEMP_K, 1LL }, /* كلفن */

    /* Digital storage (IEC 80000-13 exact base = bit so bytes/bits stay integer!) */
    { "bit",         false, FP_UF_BYTES, "bit",  1LL,                          1LL },
    { "bits",        false, FP_UF_BYTES, "bit",  1LL,                          1LL },
    { "\xD8\xA8\xD8\xAA", true, FP_UF_BYTES, "bit", 1LL,                       1LL }, /* بت */
    { "B",           true,  FP_UF_BYTES, "B",    8LL,                          1LL },
    { "byte",        false, FP_UF_BYTES, "B",    8LL,                          1LL },
    { "bytes",       false, FP_UF_BYTES, "B",    8LL,                          1LL },
    { "\xD8\xA8\xD8\xA7\xD9\x8A\xD8\xAA", true, FP_UF_BYTES, "B", 8LL,         1LL }, /* بايت */
    { "KiB",         false, FP_UF_BYTES, "KiB",  8LL * 1024LL,                 1LL },
    { "MiB",         false, FP_UF_BYTES, "MiB",  8LL * 1024LL * 1024LL,        1LL },
    { "GiB",         false, FP_UF_BYTES, "GiB",  8LL * 1024LL * 1024LL * 1024LL, 1LL },
    { "TiB",         false, FP_UF_BYTES, "TiB",  8LL * 1024LL * 1024LL * 1024LL * 1024LL, 1LL },

    /* Time (base = second; intentionally omits month/year) */
    { "ms",          false, FP_UF_TIME, "ms",    1LL,     1000LL },
    { "millisecond", false, FP_UF_TIME, "ms",    1LL,     1000LL },
    { "milliseconds",false, FP_UF_TIME, "ms",    1LL,     1000LL },
    { "s",           false, FP_UF_TIME, "s",     1LL,        1LL },
    { "sec",         false, FP_UF_TIME, "s",     1LL,        1LL },
    { "secs",        false, FP_UF_TIME, "s",     1LL,        1LL },
    { "second",      false, FP_UF_TIME, "s",     1LL,        1LL },
    { "seconds",     false, FP_UF_TIME, "s",     1LL,        1LL },
    { "\xD8\xAB\xD8\xA7\xD9\x86\xD9\x8A\xD8\xA9", true, FP_UF_TIME, "s", 1LL, 1LL }, /* ثانية */
    { "min",         false, FP_UF_TIME, "min",   60LL,       1LL },
    { "mins",        false, FP_UF_TIME, "min",   60LL,       1LL },
    { "minute",      false, FP_UF_TIME, "min",   60LL,       1LL },
    { "minutes",     false, FP_UF_TIME, "min",   60LL,       1LL },
    { "\xD8\xAF\xD9\x82\xD9\x8A\xD9\x82\xD8\xA9", true, FP_UF_TIME, "min", 60LL, 1LL }, /* دقيقة */
    { "h",           false, FP_UF_TIME, "h",     3600LL,     1LL },
    { "hr",          false, FP_UF_TIME, "h",     3600LL,     1LL },
    { "hrs",         false, FP_UF_TIME, "h",     3600LL,     1LL },
    { "hour",        false, FP_UF_TIME, "h",     3600LL,     1LL },
    { "hours",       false, FP_UF_TIME, "h",     3600LL,     1LL },
    { "\xD8\xB3\xD8\xA7\xD8\xB9\xD8\xA9", true, FP_UF_TIME, "h", 3600LL, 1LL }, /* ساعة */
    { "day",         false, FP_UF_TIME, "day",   86400LL,    1LL },
    { "days",        false, FP_UF_TIME, "day",   86400LL,    1LL },
    { "\xD9\x8A\xD9\x88\xD9\x85", true, FP_UF_TIME, "day", 86400LL, 1LL }, /* يوم */

    /* SI Volume (base = milliliter; intentionally omits US/UK gallon/cup/pint) */
    { "ml",          false, FP_UF_VOLUME, "mL",  1LL,        1LL },
    { "milliliter",  false, FP_UF_VOLUME, "mL",  1LL,        1LL },
    { "milliliters", false, FP_UF_VOLUME, "mL",  1LL,        1LL },
    { "millilitre",  false, FP_UF_VOLUME, "mL",  1LL,        1LL },
    { "millilitres", false, FP_UF_VOLUME, "mL",  1LL,        1LL },
    { "\xD9\x85\xD9\x84", true, FP_UF_VOLUME, "mL", 1LL,     1LL }, /* مل */
    { "l",           false, FP_UF_VOLUME, "L",   1000LL,     1LL },
    { "liter",       false, FP_UF_VOLUME, "L",   1000LL,     1LL },
    { "liters",      false, FP_UF_VOLUME, "L",   1000LL,     1LL },
    { "litre",       false, FP_UF_VOLUME, "L",   1000LL,     1LL },
    { "litres",      false, FP_UF_VOLUME, "L",   1000LL,     1LL },
    { "\xD9\x84\xD8\xAA\xD8\xB1", true, FP_UF_VOLUME, "L", 1000LL, 1LL } /* لتر */
};

static const fp_unit_def_t *fp_lookup_unit(fp_tok_t t) {
    const size_t n = sizeof(k_units) / sizeof(k_units[0]);
    for (size_t i = 0u; i < n; i++) {
        if (k_units[i].case_sensitive) {
            if (fp_tok_eq_utf8(t, k_units[i].name)) return &k_units[i];
        } else {
            if (fp_tok_eq_ci(t, k_units[i].name)) return &k_units[i];
        }
    }
    return NULL;
}

static bool fp_parse_signed_rat_tok(fp_tok_t t, fp_rat_t *out) {
    if (t.len == 0u) return false;
    const uint8_t *u = (const uint8_t *)t.ptr;
    size_t pos = 0u;
    bool neg = false;
    uint32_t cp = 0u;
    size_t adv = 0u;
    if (!fp_utf8_decode_one(u, t.len, pos, &cp, &adv)) return false;
    if (cp == '-' || cp == 0x2212u) {
        neg = true;
        pos += adv;
    } else if (cp == '+') {
        pos += adv;
    }
    fp_rat_t mag = { 0, 1 };
    if (!fp_parse_unsigned_rat(t.ptr, t.len, &pos, &mag, NULL)) return false;
    if (pos != t.len) return false;
    if (neg) {
        int64_t nn = 0;
        if (!fp_checked_neg_i64(mag.num, &nn)) return false;
        mag.num = nn;
    }
    *out = mag;
    return true;
}

static bool fp_split_num_unit_tok(fp_tok_t tok, fp_rat_t *out_val, const fp_unit_def_t **out_unit) {
    if (tok.len < 2u) return false;
    const uint8_t *u = (const uint8_t *)tok.ptr;
    size_t pos = 0u;
    bool neg = false;
    uint32_t cp = 0u;
    size_t adv = 0u;
    if (!fp_utf8_decode_one(u, tok.len, pos, &cp, &adv)) return false;
    if (cp == '-' || cp == 0x2212u) {
        neg = true;
        pos += adv;
    } else if (cp == '+') {
        pos += adv;
    }
    fp_rat_t mag = { 0, 1 };
    if (!fp_parse_unsigned_rat(tok.ptr, tok.len, &pos, &mag, NULL)) return false;
    if (pos == 0u || pos >= tok.len) return false;
    fp_tok_t utok = { tok.ptr + pos, tok.len - pos };
    const fp_unit_def_t *ud = fp_lookup_unit(utok);
    if (!ud) return false;
    if (neg) {
        int64_t nn = 0;
        if (!fp_checked_neg_i64(mag.num, &nn)) return false;
        mag.num = nn;
    }
    *out_val  = mag;
    *out_unit = ud;
    return true;
}

static bool fp_try_unit_convert(const char *q, size_t len, bool is_ar, bool eastern_digits,
                                q4_rf_fastpath_result_t *res) {
    size_t clen = len;
    fp_strip_trailing_qmark(q, &clen);
    if (clen == 0u) return false;

    fp_tok_t toks[FP_MAX_TOKS];
    uint32_t nt = 0u;
    if (!fp_split_tokens(q, clen, toks, &nt) || nt < 3u || nt > 5u) return false;

    uint32_t i = 0u;
    if (fp_tok_eq_ci(toks[0], "convert") ||
        fp_tok_eq_utf8(toks[0], "\xD8\xAD\xD9\x88\xD9\x84") ||         /* حول */
        fp_tok_eq_utf8(toks[0], "\xD8\xAA\xD8\xAD\xD9\x88\xD9\x8A\xD9\x84")) { /* تحويل */
        i = 1u;
    }
    const uint32_t rem = nt - i;

    fp_rat_t val = { 0, 1 };
    const fp_unit_def_t *uf = NULL;
    const fp_unit_def_t *ut = NULL;
    fp_tok_t sep = { NULL, 0u };

    if (rem == 4u) {
        /* <number> <from_unit> (to|in|إلى|الى|كم) <to_unit> */
        if (!fp_parse_signed_rat_tok(toks[i], &val)) return false;
        uf  = fp_lookup_unit(toks[i + 1u]);
        sep = toks[i + 2u];
        ut  = fp_lookup_unit(toks[i + 3u]);
    } else if (rem == 3u) {
        /* Attached <number><from_unit> (to|in|إلى|الى|كم) <to_unit>, e.g. "100°C to °F" */
        if (!fp_split_num_unit_tok(toks[i], &val, &uf)) return false;
        sep = toks[i + 1u];
        ut  = fp_lookup_unit(toks[i + 2u]);
    } else {
        return false;
    }

    if (!fp_is_to_sep(sep) && !fp_tok_eq_utf8(sep, "\xD9\x83\xD9\x85")) { /* كم */
        return false;
    }
    if (!uf || !ut || uf->family != ut->family) return false;

    fp_rat_t out_val = { 0, 1 };
    if (uf->family == FP_UF_TEMP) {
        /* Convert input to Kelvin first and enforce physical absolute zero >= 0 K */
        const fp_rat_t k_off   = { 27315LL, 100LL };
        const fp_rat_t f_off   = { 32LL, 1LL };
        const fp_rat_t five_9  = { 5LL, 9LL };
        const fp_rat_t nine_5  = { 9LL, 5LL };
        fp_rat_t kelvin = { 0, 1 };
        fp_rat_t cels   = { 0, 1 };
        fp_rat_t tmp    = { 0, 1 };

        if (uf->num == FP_TEMP_C) {
            cels = val;
            if (!fp_rat_add(cels, k_off, &kelvin)) return false;
        } else if (uf->num == FP_TEMP_F) {
            if (!fp_rat_sub(val, f_off, &tmp) || !fp_rat_mul(tmp, five_9, &cels) ||
                !fp_rat_add(cels, k_off, &kelvin)) {
                return false;
            }
        } else {
            kelvin = val;
            if (!fp_rat_sub(kelvin, k_off, &cels)) return false;
        }
        if (kelvin.num < 0) return false; /* below absolute zero -> fail closed to 35B MoE */

        if (ut->num == FP_TEMP_C) {
            out_val = cels;
        } else if (ut->num == FP_TEMP_F) {
            if (!fp_rat_mul(cels, nine_5, &tmp) || !fp_rat_add(tmp, f_off, &out_val)) return false;
        } else {
            out_val = kelvin;
        }
    } else {
        /* Reject negative physical quantities for non-temperature units? Allow negative deltas?
         * Better: reject negative magnitudes for mass/bytes/time/length/volume -> fail closed. */
        if (val.num < 0) return false;
        fp_rat_t f_from, f_to, in_base;
        if (!fp_rat_make(uf->num, uf->den, &f_from) ||
            !fp_rat_make(ut->num, ut->den, &f_to) ||
            !fp_rat_mul(val, f_from, &in_base) ||
            !fp_rat_div(in_base, f_to, &out_val)) {
            return false;
        }
    }

    char num_str[96];
    bool is_i64 = false;
    int64_t exact_i64 = 0;
    double dbl = 0.0;
    if (!fp_rat_format_unit(out_val, num_str, sizeof(num_str), &is_i64, &exact_i64, &dbl)) {
        return false;
    }

    res->status           = Q4_RF_FP_SOLVED;
    res->kind             = Q4_RF_FP_KIND_UNIT_CONVERT;
    res->lang             = is_ar ? Q4_RF_FP_LANG_AR : Q4_RF_FP_LANG_EN;
    res->suggested_route  = (uint32_t)Q4_RF_ROUTE_TIER0;
    res->suggested_handle = (uint32_t)Q4_RF_HANDLE_NONE;
    res->has_exact_i64    = is_i64;
    res->exact_i64        = exact_i64;
    res->numeric_value    = dbl;
    snprintf(res->answer, sizeof(res->answer), "%s %s", num_str, ut->canon_sym);
    if (is_ar || eastern_digits) {
        if (eastern_digits) {
            fp_to_eastern_arabic_digits(res->answer, res->answer_ar, sizeof(res->answer_ar));
        } else {
            snprintf(res->answer_ar, sizeof(res->answer_ar), "%s", res->answer);
        }
    }
    return true;
}

/* =========================================================================
 * 8. Domain 1: Strict Bilingual Pure Arithmetic Expression Evaluator
 * ========================================================================= */

#define FP_EXPR_MAX_DEPTH 32u

typedef struct fp_expr_parser {
    const char *s;
    size_t      len;
    size_t      pos;
    uint32_t    depth;
    uint32_t    n_binops;
    bool        ok;
} fp_expr_parser_t;

static void fp_expr_skip_ws(fp_expr_parser_t *p) {
    const uint8_t *u = (const uint8_t *)p->s;
    while (p->pos < p->len) {
        uint32_t cp = 0u;
        size_t adv = 0u;
        if (!fp_utf8_decode_one(u, p->len, p->pos, &cp, &adv)) {
            p->ok = false;
            return;
        }
        if (!fp_is_space_cp(cp)) break;
        p->pos += adv;
    }
}

static bool fp_expr_peek_cp(const fp_expr_parser_t *p, uint32_t *out_cp, size_t *out_adv) {
    if (p->pos >= p->len) return false;
    return fp_utf8_decode_one((const uint8_t *)p->s, p->len, p->pos, out_cp, out_adv);
}

static bool fp_expr_parse_add(fp_expr_parser_t *p, fp_rat_t *out);

static bool fp_expr_parse_primary(fp_expr_parser_t *p, fp_rat_t *out) {
    if (!p->ok) return false;
    fp_expr_skip_ws(p);
    uint32_t cp = 0u;
    size_t adv = 0u;
    if (!fp_expr_peek_cp(p, &cp, &adv)) {
        p->ok = false;
        return false;
    }
    if (cp == '(') {
        if (p->depth >= FP_EXPR_MAX_DEPTH) {
            p->ok = false;
            return false;
        }
        p->depth++;
        p->pos += adv;
        if (!fp_expr_parse_add(p, out)) return false;
        fp_expr_skip_ws(p);
        if (!fp_expr_peek_cp(p, &cp, &adv) || cp != ')') {
            p->ok = false;
            return false;
        }
        p->pos += adv;
        p->depth--;
        return true;
    }
    if (fp_digit_val(cp, NULL) >= 0) {
        if (!fp_parse_unsigned_rat(p->s, p->len, &p->pos, out, NULL)) {
            p->ok = false;
            return false;
        }
        return true;
    }
    p->ok = false;
    return false;
}

static bool fp_expr_parse_unary(fp_expr_parser_t *p, fp_rat_t *out) {
    if (!p->ok) return false;
    fp_expr_skip_ws(p);
    uint32_t cp = 0u;
    size_t adv = 0u;
    if (fp_expr_peek_cp(p, &cp, &adv)) {
        if (cp == '+') {
            if (p->depth >= FP_EXPR_MAX_DEPTH) { p->ok = false; return false; }
            p->depth++;
            p->pos += adv;
            const bool r = fp_expr_parse_unary(p, out);
            p->depth--;
            return r;
        }
        if (cp == '-' || cp == 0x2212u) {
            if (p->depth >= FP_EXPR_MAX_DEPTH) { p->ok = false; return false; }
            p->depth++;
            p->pos += adv;
            fp_rat_t sub = { 0, 1 };
            const bool r = fp_expr_parse_unary(p, &sub);
            p->depth--;
            if (!r) return false;
            int64_t nn = 0;
            if (!fp_checked_neg_i64(sub.num, &nn)) { p->ok = false; return false; }
            out->num = nn;
            out->den = sub.den;
            return true;
        }
    }
    return fp_expr_parse_primary(p, out);
}

static bool fp_expr_parse_pow(fp_expr_parser_t *p, fp_rat_t *out) {
    fp_expr_skip_ws(p);
    uint32_t lead_cp = 0u;
    size_t lead_adv = 0u;
    const bool had_leading_sign = fp_expr_peek_cp(p, &lead_cp, &lead_adv) &&
                                  (lead_cp == '-' || lead_cp == 0x2212u || lead_cp == '+');
    if (!fp_expr_parse_unary(p, out)) return false;
    fp_expr_skip_ws(p);
    uint32_t cp = 0u;
    size_t adv = 0u;
    if (fp_expr_peek_cp(p, &cp, &adv) && cp == '^') {
        /* Fail closed on unparenthesized unary sign before '^' (e.g. "-2^2" is ambiguous
         * between -(2^2)=-4 and (-2)^2=4; explicit "(-2)^2" or "-(2^2)" are unambiguous). */
        if (had_leading_sign) {
            p->ok = false;
            return false;
        }
        if (p->depth >= FP_EXPR_MAX_DEPTH) { p->ok = false; return false; }
        p->depth++;
        p->pos += adv;
        p->n_binops++;
        fp_rat_t rhs = { 0, 1 };
        const bool r = fp_expr_parse_pow(p, &rhs); /* right-associative */
        p->depth--;
        if (!r) return false;
        /* Only exact non-negative integer exponents in [0..62] */
        if (rhs.den != 1 || rhs.num < 0 || rhs.num > 62) {
            p->ok = false;
            return false;
        }
        if (!fp_rat_pow_u32(*out, (uint32_t)rhs.num, out)) {
            p->ok = false;
            return false;
        }
    }
    return true;
}

static bool fp_expr_parse_mul(fp_expr_parser_t *p, fp_rat_t *out) {
    if (!fp_expr_parse_pow(p, out)) return false;
    for (;;) {
        fp_expr_skip_ws(p);
        uint32_t cp = 0u;
        size_t adv = 0u;
        if (!fp_expr_peek_cp(p, &cp, &adv)) break;
        if (cp == '*' || cp == 0x00D7u) { /* * or × */
            p->pos += adv;
            p->n_binops++;
            fp_rat_t rhs = { 0, 1 };
            if (!fp_expr_parse_pow(p, &rhs) || !fp_rat_mul(*out, rhs, out)) {
                p->ok = false;
                return false;
            }
        } else if (cp == '/' || cp == 0x00F7u) { /* / or ÷ */
            p->pos += adv;
            p->n_binops++;
            fp_rat_t rhs = { 0, 1 };
            if (!fp_expr_parse_pow(p, &rhs) || !fp_rat_div(*out, rhs, out)) {
                p->ok = false;
                return false;
            }
        } else if (cp == '%') {
            p->pos += adv;
            p->n_binops++;
            fp_rat_t rhs = { 0, 1 };
            if (!fp_expr_parse_pow(p, &rhs)) {
                p->ok = false;
                return false;
            }
            /* Strictly non-negative integer modulo (avoids C vs Python negative-% semantic split!) */
            if (out->den != 1 || rhs.den != 1 || out->num < 0 || rhs.num <= 0) {
                p->ok = false;
                return false;
            }
            out->num = out->num % rhs.num;
            out->den = 1;
        } else {
            break;
        }
    }
    return true;
}

static bool fp_expr_parse_add(fp_expr_parser_t *p, fp_rat_t *out) {
    if (!fp_expr_parse_mul(p, out)) return false;
    for (;;) {
        fp_expr_skip_ws(p);
        uint32_t cp = 0u;
        size_t adv = 0u;
        if (!fp_expr_peek_cp(p, &cp, &adv)) break;
        if (cp == '+') {
            p->pos += adv;
            p->n_binops++;
            fp_rat_t rhs = { 0, 1 };
            if (!fp_expr_parse_mul(p, &rhs) || !fp_rat_add(*out, rhs, out)) {
                p->ok = false;
                return false;
            }
        } else if (cp == '-' || cp == 0x2212u) { /* - or − */
            p->pos += adv;
            p->n_binops++;
            fp_rat_t rhs = { 0, 1 };
            if (!fp_expr_parse_mul(p, &rhs) || !fp_rat_sub(*out, rhs, out)) {
                p->ok = false;
                return false;
            }
        } else {
            break;
        }
    }
    return true;
}

/* Reject date-like / phone-like hyphenated or slash-separated patterns with NO spaces,
 * e.g. "2026-04-10", "04/10/2026", "055-123-4567", "800-555-0199". */
static bool fp_looks_like_date_or_phone(const char *s, size_t len) {
    const uint8_t *u = (const uint8_t *)s;
    size_t pos = 0u;
    uint32_t groups[4] = { 0u, 0u, 0u, 0u };
    uint32_t g_idx = 0u;
    uint32_t sep_cp = 0u;
    uint32_t n_seps = 0u;

    while (pos < len) {
        uint32_t cp = 0u;
        size_t adv = 0u;
        if (!fp_utf8_decode_one(u, len, pos, &cp, &adv)) return false;
        if (fp_digit_val(cp, NULL) >= 0) {
            if (g_idx < 4u) groups[g_idx]++;
        } else if (cp == '-' || cp == '/') {
            if (sep_cp == 0u) sep_cp = cp;
            else if (sep_cp != cp) return false;
            n_seps++;
            g_idx++;
            if (g_idx >= 4u) return true; /* 3+ tight hyphens/slashes -> ID/phone/path */
        } else {
            return false;
        }
        pos += adv;
    }
    if (n_seps == 2u) {
        /* Tight A-B-C or A/B/C: dates (4-2-2, 2-2-4, 1-2-4, 4-1-1) & phones (3-3-4) */
        if ((groups[0] == 4u && groups[1] >= 1u && groups[1] <= 2u && groups[2] >= 1u && groups[2] <= 2u) ||
            (groups[2] == 4u && groups[0] >= 1u && groups[0] <= 2u && groups[1] >= 1u && groups[1] <= 2u) ||
            (groups[0] == 3u && groups[1] == 3u && groups[2] == 4u)) {
            return true;
        }
    }
    return false;
}

static size_t fp_strip_math_prefix(const char *s, size_t len) {
    static const char *const k_en_pfx[] = {
        "calculate ", "compute ", "evaluate ", "eval ", "what is ", "what's "
    };
    static const char *const k_ar_pfx[] = {
        "\xD8\xA7\xD8\xAD\xD8\xB3\xD8\xA8 ",                                 /* احسب  */
        "\xD9\x85\xD8\xA7 \xD9\x86\xD8\xA7\xD8\xAA\xD8\xAC ",                 /* ما ناتج  */
        "\xD9\x86\xD8\xA7\xD8\xAA\xD8\xAC ",                                 /* ناتج  */
        "\xD9\x83\xD9\x85 "                                                  /* كم  */
    };

    for (size_t i = 0u; i < sizeof(k_en_pfx) / sizeof(k_en_pfx[0]); i++) {
        const size_t pl = strlen(k_en_pfx[i]);
        if (len > pl && fp_ascii_eq_ci_n(s, pl, k_en_pfx[i])) {
            size_t off = pl;
            while (off < len && (s[off] == ' ' || s[off] == '\t')) off++;
            return off;
        }
    }
    for (size_t i = 0u; i < sizeof(k_ar_pfx) / sizeof(k_ar_pfx[0]); i++) {
        const size_t pl = strlen(k_ar_pfx[i]);
        if (len > pl && memcmp(s, k_ar_pfx[i], pl) == 0) {
            size_t off = pl;
            while (off < len && (s[off] == ' ' || s[off] == '\t')) off++;
            return off;
        }
    }
    return 0u;
}

static bool fp_try_arithmetic(const char *q, size_t len, bool is_ar, bool eastern_digits,
                              q4_rf_fastpath_result_t *res) {
    size_t clen = len;
    fp_strip_trailing_qmark(q, &clen);
    if (clen == 0u) return false;

    const size_t off = fp_strip_math_prefix(q, clen);
    const char  *expr = q + off;
    const size_t elen = clen - off;
    if (elen == 0u) return false;

    if (fp_looks_like_date_or_phone(expr, elen)) return false;

    fp_expr_parser_t p;
    p.s        = expr;
    p.len      = elen;
    p.pos      = 0u;
    p.depth    = 0u;
    p.n_binops = 0u;
    p.ok       = true;

    fp_rat_t val = { 0, 1 };
    if (!fp_expr_parse_add(&p, &val) || !p.ok) return false;
    fp_expr_skip_ws(&p);
    /* Must consume 100% of expression and contain >= 1 binary operator (rejects bare "42") */
    if (!p.ok || p.pos != p.len || p.n_binops == 0u) return false;

    bool is_i64 = false;
    int64_t exact_i64 = 0;
    double dbl = 0.0;
    if (!fp_rat_format_exact(val, res->answer, sizeof(res->answer), &is_i64, &exact_i64, &dbl)) {
        return false;
    }

    res->status           = Q4_RF_FP_SOLVED;
    res->kind             = Q4_RF_FP_KIND_ARITHMETIC;
    res->lang             = (is_ar || eastern_digits) ? Q4_RF_FP_LANG_AR : Q4_RF_FP_LANG_EN;
    res->suggested_route  = (uint32_t)Q4_RF_ROUTE_TIER0;
    res->suggested_handle = (uint32_t)Q4_RF_HANDLE_NONE;
    res->has_exact_i64    = is_i64;
    res->exact_i64        = exact_i64;
    res->numeric_value    = dbl;
    if (eastern_digits) {
        fp_to_eastern_arabic_digits(res->answer, res->answer_ar, sizeof(res->answer_ar));
    } else if (is_ar) {
        snprintf(res->answer_ar, sizeof(res->answer_ar), "%s", res->answer);
    }
    return true;
}

/* =========================================================================
 * 9. Public Entry Points
 * ========================================================================= */

q4_rf_fp_status_t q4_reflex_fastpath_eval(const char *utf8_query,
                                          size_t query_len,
                                          q4_rf_fastpath_result_t *out_res) {
    const uint64_t t0 = q4_reflex_now_ns();
    if (!out_res) return Q4_RF_FP_NO_MATCH;
    memset(out_res, 0, sizeof(*out_res));
    out_res->status           = Q4_RF_FP_NO_MATCH;
    out_res->suggested_route  = (uint32_t)Q4_RF_ROUTE_TIER1; /* default fail-closed -> full 35B MoE */
    out_res->suggested_handle = (uint32_t)Q4_RF_HANDLE_NONE;

    char trimmed[Q4_RF_FP_MAX_QUERY_BYTES + 1u];
    size_t tlen = 0u;
    bool has_ar = false;
    bool has_ed = false;
    if (!fp_validate_and_trim(utf8_query, query_len, trimmed, sizeof(trimmed),
                              &tlen, &has_ar, &has_ed)) {
        out_res->elapsed_ns = q4_reflex_now_ns() - t0;
        return Q4_RF_FP_NO_MATCH;
    }

    if (fp_try_tool_hint(trimmed, tlen, has_ar, out_res)) {
        out_res->elapsed_ns = q4_reflex_now_ns() - t0;
        return out_res->status;
    }
    if (fp_try_calendar(trimmed, tlen, has_ar, has_ed, out_res)) {
        out_res->elapsed_ns = q4_reflex_now_ns() - t0;
        return out_res->status;
    }
    if (fp_try_unit_convert(trimmed, tlen, has_ar, has_ed, out_res)) {
        out_res->elapsed_ns = q4_reflex_now_ns() - t0;
        return out_res->status;
    }
    if (fp_try_arithmetic(trimmed, tlen, has_ar, has_ed, out_res)) {
        out_res->elapsed_ns = q4_reflex_now_ns() - t0;
        return out_res->status;
    }

    out_res->elapsed_ns = q4_reflex_now_ns() - t0;
    return Q4_RF_FP_NO_MATCH;
}

q4_rf_fp_status_t q4_reflex_fastpath_eval_cstr(const char *utf8_query,
                                               q4_rf_fastpath_result_t *out_res) {
    if (!utf8_query) {
        if (out_res) {
            memset(out_res, 0, sizeof(*out_res));
            out_res->status           = Q4_RF_FP_NO_MATCH;
            out_res->suggested_route  = (uint32_t)Q4_RF_ROUTE_TIER1;
            out_res->suggested_handle = (uint32_t)Q4_RF_HANDLE_NONE;
        }
        return Q4_RF_FP_NO_MATCH;
    }
    /* Bounded length scan (avoids reading unbounded buffers) */
    size_t len = 0u;
    while (len <= Q4_RF_FP_MAX_QUERY_BYTES && utf8_query[len] != '\0') len++;
    if (len > Q4_RF_FP_MAX_QUERY_BYTES) {
        if (out_res) {
            memset(out_res, 0, sizeof(*out_res));
            out_res->status           = Q4_RF_FP_NO_MATCH;
            out_res->suggested_route  = (uint32_t)Q4_RF_ROUTE_TIER1;
            out_res->suggested_handle = (uint32_t)Q4_RF_HANDLE_NONE;
        }
        return Q4_RF_FP_NO_MATCH;
    }
    return q4_reflex_fastpath_eval(utf8_query, len, out_res);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
