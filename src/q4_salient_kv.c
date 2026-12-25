/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * q4_salient_kv.c - Pure-Forward O(1) Salient-Hippocampus QSA KV Engine
 *
 * Clean-room ISO C11 implementation (zero external deps, zero backprop):
 *   1. Regime-3 Ambient Noise Gate (sliding H0 + hash-LZ77 min(lz_bpb, H0),
 *      16/64 B flanking prefix-sum guard, sustained hex/base64/minified-hash
 *      flood detection, UTF-8 Arabic/Quran prose protection).
 *   2. Bilingual EN+AR+Code normalizer (full 5-block Arabic, Tashkeel/Tatweel
 *      stripping, Alef/Ta-Marbuta/Maksura/Eastern-Arabic digit folding).
 *   3. 144 B (1,152-bit) whole-symbol Bloom filter (k=4 SipHash-2-4 + FNV-1a
 *      Kirsch-Mitzenmacher double hashing) + automatic >50% saturation fuse.
 *   4. Pure-forward window-integral salient span selector combining optional
 *      GDN ||delta_t||_2 residual, QSA attention/entropy, document rarity,
 *      and EN+AR+Code structural anchors under a strict O(1) token budget.
 *   5. Incremental O(delta) diff engine with compact block index + 8 KiB
 *      frequency sketch for QSA/GDN prefix reuse and edit parity.
 *   6. Exact O(1) QSA KV memory budget planner & fail-closed CRC32 snapshots.
 */

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "q4_salient_kv.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Internal Constants & Overflow-Safe Arithmetic Helpers
 * ========================================================================= */

#define SKV_LZ_HASH_BITS        10u
#define SKV_LZ_HASH_SIZE        (1u << SKV_LZ_HASH_BITS) /* 1,024 entries (2 KiB stack) */
#define SKV_LZ_HASH_MASK        (SKV_LZ_HASH_SIZE - 1u)
#define SKV_FREQ_SKETCH_BITS    12u
#define SKV_FREQ_SKETCH_SIZE    (1u << SKV_FREQ_SKETCH_BITS) /* 4,096 buckets (8 KiB) */
#define SKV_FREQ_SKETCH_MASK    (SKV_FREQ_SKETCH_SIZE - 1u)
#define SKV_ACTIVE_SET_BITS     13u
#define SKV_ACTIVE_SET_SIZE     (1u << SKV_ACTIVE_SET_BITS)  /* 8,192 slots */
#define SKV_ACTIVE_SET_MASK     (SKV_ACTIVE_SET_SIZE - 1u)
#define SKV_BLOCK_TARGET_BYTES  512u
#define SKV_MAX_CANDIDATES      256u
#define SKV_SNAP_HEADER_BYTES   48u

/* Domain-separated SipHash-2-4 keys (Harmony clean-room constants) */
#define SKV_SIP_K0              0x5134534B56384841ULL /* "Q4SKV8HA" */
#define SKV_SIP_K1              0x4D4F4E5932303236ULL /* "MONY2026" */
#define SKV_SIP_DIR_K0          0x3141592653589793ULL
#define SKV_SIP_DIR_K1          0x2718281828459045ULL

static inline bool skv_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0ULL && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline bool skv_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline bool skv_add_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) return false;
    *out = a + b;
    return true;
}

static inline float skv_sanitize_nonneg_f32(float x) {
    if (!isfinite(x) || x < 0.0f) return 0.0f;
    return x;
}

static inline uint32_t skv_read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static inline uint64_t skv_read_u64_le(const uint8_t *p) {
    return ((uint64_t)skv_read_u32_le(p)) |
           ((uint64_t)skv_read_u32_le(p + 4u) << 32u);
}

static inline void skv_write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static inline void skv_write_u64_le(uint8_t *p, uint64_t v) {
    skv_write_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    skv_write_u32_le(p + 4u, (uint32_t)(v >> 32u));
}

static inline uint32_t skv_float_to_bits(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float skv_bits_to_float(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t skv_popcount8(uint8_t x) {
    uint32_t v = (uint32_t)x;
    v = v - ((v >> 1u) & 0x55u);
    v = (v & 0x33u) + ((v >> 2u) & 0x33u);
    return (v + (v >> 4u)) & 0x0Fu;
}

/* =========================================================================
 * IEEE 802.3 CRC32 & SipHash-2-4 & FNV-1a/SplitMix64
 * ========================================================================= */

uint32_t q4_skv_crc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    if (!p && len > 0u) return 0u;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (uint32_t b = 0u; b < 8u; ++b) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1u));
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static inline uint64_t skv_rotl64(uint64_t x, uint32_t b) {
    return (x << b) | (x >> (64u - b));
}

static inline void skv_sipround(uint64_t *v0, uint64_t *v1, uint64_t *v2, uint64_t *v3) {
    *v0 += *v1;
    *v1 = skv_rotl64(*v1, 13u);
    *v1 ^= *v0;
    *v0 = skv_rotl64(*v0, 32u);
    *v2 += *v3;
    *v3 = skv_rotl64(*v3, 16u);
    *v3 ^= *v2;
    *v0 += *v3;
    *v3 = skv_rotl64(*v3, 21u);
    *v3 ^= *v0;
    *v2 += *v1;
    *v1 = skv_rotl64(*v1, 17u);
    *v1 ^= *v2;
    *v2 = skv_rotl64(*v2, 32u);
}

uint64_t q4_skv_siphash24(const uint8_t *data, size_t len, uint64_t k0, uint64_t k1) {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;
    uint64_t b  = ((uint64_t)(len & 0xFFu)) << 56u;

    if (!data) len = 0u;
    const size_t full_blocks = len / 8u;
    for (size_t i = 0u; i < full_blocks; ++i) {
        uint64_t m = skv_read_u64_le(data + i * 8u);
        v3 ^= m;
        skv_sipround(&v0, &v1, &v2, &v3);
        skv_sipround(&v0, &v1, &v2, &v3);
        v0 ^= m;
    }

    const uint8_t *tail = data ? (data + full_blocks * 8u) : NULL;
    const size_t rem = len & 7u;
    if (tail) {
        switch (rem) {
            case 7u: b |= ((uint64_t)tail[6]) << 48u; /* fallthrough */
            case 6u: b |= ((uint64_t)tail[5]) << 40u; /* fallthrough */
            case 5u: b |= ((uint64_t)tail[4]) << 32u; /* fallthrough */
            case 4u: b |= ((uint64_t)tail[3]) << 24u; /* fallthrough */
            case 3u: b |= ((uint64_t)tail[2]) << 16u; /* fallthrough */
            case 2u: b |= ((uint64_t)tail[1]) << 8u;  /* fallthrough */
            case 1u: b |= ((uint64_t)tail[0]);        break;
            default: break;
        }
    }

    v3 ^= b;
    skv_sipround(&v0, &v1, &v2, &v3);
    skv_sipround(&v0, &v1, &v2, &v3);
    v0 ^= b;

    v2 ^= 0xFFULL;
    skv_sipround(&v0, &v1, &v2, &v3);
    skv_sipround(&v0, &v1, &v2, &v3);
    skv_sipround(&v0, &v1, &v2, &v3);
    skv_sipround(&v0, &v1, &v2, &v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

static uint64_t skv_fnv1a64_mix(const uint8_t *data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    if (data) {
        for (size_t i = 0u; i < len; ++i) {
            h ^= (uint64_t)data[i];
            h *= 1099511628211ULL;
        }
    }
    /* SplitMix64 finalizer for strong avalanche */
    h += 0x9E3779B97F4A7C15ULL;
    h = (h ^ (h >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27u)) * 0x94D049BB133111EBULL;
    return h ^ (h >> 31u);
}

/* =========================================================================
 * Strict UTF-8 Codec & Bilingual EN+AR+Code Normalization
 * ========================================================================= */

static bool skv_utf8_decode(const uint8_t *s, size_t len, size_t *pos, uint32_t *out_cp) {
    if (!s || !pos || !out_cp || *pos >= len) return false;
    const size_t i = *pos;
    const uint8_t b0 = s[i];
    if (b0 < 0x80u) {
        *out_cp = (uint32_t)b0;
        *pos = i + 1u;
        return true;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (i + 2u > len) { *pos = i + 1u; return false; }
        uint8_t b1 = s[i + 1u];
        if ((b1 & 0xC0u) != 0x80u) { *pos = i + 1u; return false; }
        *out_cp = (((uint32_t)(b0 & 0x1Fu)) << 6u) | (uint32_t)(b1 & 0x3Fu);
        *pos = i + 2u;
        return true;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (i + 3u > len) { *pos = i + 1u; return false; }
        uint8_t b1 = s[i + 1u];
        uint8_t b2 = s[i + 2u];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) { *pos = i + 1u; return false; }
        if (b0 == 0xE0u && b1 < 0xA0u) { *pos = i + 1u; return false; } /* Overlong */
        if (b0 == 0xEDu && b1 >= 0xA0u) { *pos = i + 1u; return false; } /* Surrogate */
        *out_cp = (((uint32_t)(b0 & 0x0Fu)) << 12u) |
                  (((uint32_t)(b1 & 0x3Fu)) << 6u) |
                  (uint32_t)(b2 & 0x3Fu);
        *pos = i + 3u;
        return true;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (i + 4u > len) { *pos = i + 1u; return false; }
        uint8_t b1 = s[i + 1u];
        uint8_t b2 = s[i + 2u];
        uint8_t b3 = s[i + 3u];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
            *pos = i + 1u;
            return false;
        }
        if (b0 == 0xF0u && b1 < 0x90u) { *pos = i + 1u; return false; } /* Overlong */
        if (b0 == 0xF4u && b1 >= 0x90u) { *pos = i + 1u; return false; } /* > U+10FFFF */
        *out_cp = (((uint32_t)(b0 & 0x07u)) << 18u) |
                  (((uint32_t)(b1 & 0x3Fu)) << 12u) |
                  (((uint32_t)(b2 & 0x3Fu)) << 6u) |
                  (uint32_t)(b3 & 0x3Fu);
        *pos = i + 4u;
        return true;
    }
    *pos = i + 1u;
    return false;
}

static size_t skv_utf8_encode(uint32_t cp, uint8_t *out, size_t rem) {
    if (cp < 0x80u) {
        if (rem < 1u) return 0u;
        out[0] = (uint8_t)cp;
        return 1u;
    }
    if (cp < 0x800u) {
        if (rem < 2u) return 0u;
        out[0] = (uint8_t)(0xC0u | (cp >> 6u));
        out[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        if (rem < 3u) return 0u;
        out[0] = (uint8_t)(0xE0u | (cp >> 12u));
        out[1] = (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    if (cp <= 0x10FFFFu) {
        if (rem < 4u) return 0u;
        out[0] = (uint8_t)(0xF0u | (cp >> 18u));
        out[1] = (uint8_t)(0x80u | ((cp >> 12u) & 0x3Fu));
        out[2] = (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu));
        out[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 4u;
    }
    return 0u;
}

static inline bool skv_is_arabic_diacritic_or_tatweel(uint32_t cp) {
    if (cp == 0x0640u || cp == 0x0670u) return true;
    if (cp >= 0x0610u && cp <= 0x061Au) return true;
    if (cp >= 0x064Bu && cp <= 0x065Fu) return true;
    if (cp >= 0x06D6u && cp <= 0x06DCu) return true;
    if (cp >= 0x06DFu && cp <= 0x06E4u) return true;
    if (cp >= 0x06E7u && cp <= 0x06E8u) return true;
    if (cp >= 0x06EAu && cp <= 0x06EDu) return true;
    return false;
}

static inline bool skv_is_arabic_letter(uint32_t cp) {
    if (skv_is_arabic_diacritic_or_tatweel(cp)) return false;
    if ((cp >= 0x0620u && cp <= 0x063Fu) ||
        (cp >= 0x0641u && cp <= 0x064Au) ||
        (cp >= 0x066Eu && cp <= 0x066Fu) ||
        (cp >= 0x0671u && cp <= 0x06D3u) ||
        cp == 0x06D5u ||
        (cp >= 0x06EEu && cp <= 0x06EFu) ||
        (cp >= 0x06FAu && cp <= 0x06FCu) ||
        cp == 0x06FFu) {
        return true;
    }
    if ((cp >= 0x0750u && cp <= 0x077Fu) ||
        (cp >= 0x0870u && cp <= 0x08FFu) ||
        (cp >= 0xFB50u && cp <= 0xFDFFu) ||
        (cp >= 0xFE70u && cp <= 0xFEFFu)) {
        return true;
    }
    return false;
}

static inline bool skv_is_ascii_alnum(uint32_t cp) {
    return (cp >= '0' && cp <= '9') ||
           (cp >= 'A' && cp <= 'Z') ||
           (cp >= 'a' && cp <= 'z');
}

static inline bool skv_is_hex_char(uint8_t c) {
    return (c >= '0' && c <= '9') ||
           (c >= 'a' && c <= 'f') ||
           (c >= 'A' && c <= 'F');
}

static inline bool skv_is_strict_base64_char(uint8_t c) {
    return (c >= 'A' && c <= 'Z') ||
           (c >= 'a' && c <= 'z') ||
           (c >= '0' && c <= '9') ||
           c == '+' || c == '/' || c == '=';
}

static inline bool skv_is_ws_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' ||
           cp == '\v' || cp == '\f' || cp == 0x00A0u || cp == 0x200Bu ||
           cp == 0x200Cu || cp == 0x200Du || cp == 0xFEFFu;
}

static inline bool skv_is_word_cp(uint32_t cp) {
    if (skv_is_ascii_alnum(cp) || cp == '_' || cp == '-') return true;
    if (cp >= 0x0660u && cp <= 0x0669u) return true;
    if (cp >= 0x06F0u && cp <= 0x06F9u) return true;
    if (cp == 0x066Cu || cp == 0x066Bu) return true; /* Arabic thousands/decimal sep */
    if (skv_is_arabic_letter(cp) || skv_is_arabic_diacritic_or_tatweel(cp)) return true;
    /* General Latin-1 / Latin Extended / Cyrillic / Greek / CJK word chars */
    if ((cp >= 0x00C0u && cp <= 0x024Fu) ||
        (cp >= 0x0370u && cp <= 0x052Fu) ||
        (cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0x3040u && cp <= 0x30FFu)) {
        return true;
    }
    return false;
}

size_t q4_skv_normalize_symbol(const char *utf8_in,
                               size_t in_len,
                               char *out_norm,
                               size_t out_cap) {
    if (!out_norm || out_cap == 0u) return 0u;
    out_norm[0] = '\0';
    if (!utf8_in || in_len == 0u) return 0u;

    const uint8_t *s = (const uint8_t *)utf8_in;
    size_t pos = 0u;
    size_t out_pos = 0u;
    const size_t max_write = out_cap - 1u;

    while (pos < in_len && out_pos < max_write) {
        uint32_t cp = 0u;
        if (!skv_utf8_decode(s, in_len, &pos, &cp)) {
            continue;
        }
        if (skv_is_arabic_diacritic_or_tatweel(cp)) {
            continue;
        }
        if (cp == 0x066Cu) {
            /* Strip Arabic thousands separator so 250,000 == 250000 */
            continue;
        }
        if (cp == 0x066Bu) {
            cp = '.';
        } else if (cp >= 'A' && cp <= 'Z') {
            cp = (uint32_t)(cp - 'A' + 'a');
        } else if (cp >= 0x0660u && cp <= 0x0669u) {
            cp = (uint32_t)('0' + (cp - 0x0660u));
        } else if (cp >= 0x06F0u && cp <= 0x06F9u) {
            cp = (uint32_t)('0' + (cp - 0x06F0u));
        } else if (cp == 0x0622u || cp == 0x0623u || cp == 0x0625u || cp == 0x0671u) {
            cp = 0x0627u; /* Alef */
        } else if (cp == 0x0629u) {
            cp = 0x0647u; /* Ta-Marbuta -> Ha */
        } else if (cp == 0x0649u || cp == 0x0626u) {
            cp = 0x064Au; /* Alef Maksura / Hamza-on-Ya -> Ya */
        } else if (cp == 0x0624u) {
            cp = 0x0648u; /* Hamza-on-Waw -> Waw */
        }

        size_t w = skv_utf8_encode(cp, (uint8_t *)out_norm + out_pos, max_write - out_pos);
        if (w == 0u) break;
        out_pos += w;
    }

    out_norm[out_pos] = '\0';
    return out_pos;
}

bool q4_skv_is_stopword_norm(const char *norm_utf8, size_t norm_len) {
    static const char *const k_stops[] = {
        /* Common English stopwords */
        "the", "and", "for", "that", "this", "with", "from", "are", "was",
        "were", "have", "has", "had", "been", "will", "would", "could",
        "should", "into", "onto", "upon", "about", "there", "their", "them",
        "they", "then", "than", "when", "what", "which", "where", "while",
        "your", "our", "its", "can", "may", "also", "such", "each", "other",
        "some", "any", "all", "one", "two", "more", "most", "very", "just",
        /* Common normalized Arabic stopwords (UTF-8 hex-safe literals) */
        "\xD9\x81\xD9\x8A",             /* في */
        "\xD9\x85\xD9\x86",             /* من */
        "\xD8\xB9\xD9\x84\xD9\x8A",     /* على (normalized علي) */
        "\xD8\xA7\xD9\x84\xD9\x8A",     /* إلى (normalized الي) */
        "\xD8\xB9\xD9\x86",             /* عن */
        "\xD9\x87\xD8\xB0\xD8\xA7",     /* هذا */
        "\xD9\x87\xD8\xB0\xD9\x87",     /* هذه */
        "\xD8\xB0\xD9\x84\xD9\x83",     /* ذلك */
        "\xD8\xAA\xD9\x84\xD9\x83",     /* تلك */
        "\xD8\xA7\xD9\x84\xD8\xAA\xD9\x8A", /* التي */
        "\xD8\xA7\xD9\x84\xD8\xB0\xD9\x8A", /* الذي */
        "\xD9\x88\xD9\x81\xD9\x8A",     /* وفي */
        "\xD9\x88\xD9\x85\xD9\x86",     /* ومن */
        "\xD9\x83\xD9\x84",             /* كل */
        "\xD8\xA7\xD9\x88",             /* أو (normalized او) */
        "\xD8\xAB\xD9\x85",             /* ثم */
        "\xD9\x83\xD8\xA7\xD9\x86",     /* كان */
        "\xD8\xAA\xD9\x83\xD9\x88\xD9\x86"  /* تكون */
    };
    if (!norm_utf8 || norm_len == 0u) return true;
    const size_t n_stops = sizeof(k_stops) / sizeof(k_stops[0]);
    for (size_t i = 0u; i < n_stops; ++i) {
        size_t sl = strlen(k_stops[i]);
        if (sl == norm_len && memcmp(norm_utf8, k_stops[i], norm_len) == 0) {
            return true;
        }
    }
    return false;
}

static bool skv_is_valid_symbol_norm(const char *norm, size_t norm_len, uint32_t min_bytes) {
    if (!norm || norm_len < (size_t)min_bytes) return false;
    if (q4_skv_is_stopword_norm(norm, norm_len)) return false;
    bool has_alnum_or_nonascii = false;
    for (size_t i = 0u; i < norm_len; ++i) {
        uint8_t c = (uint8_t)norm[i];
        if (c >= 0x80u || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z')) {
            has_alnum_or_nonascii = true;
            break;
        }
    }
    return has_alnum_or_nonascii;
}

/* =========================================================================
 * Built-In Deterministic UTF-8 Tokenizer (Word / Arabic / Code Operators)
 * ========================================================================= */

int q4_skv_tokenize_utf8(const char *text,
                         size_t text_len,
                         q4_skv_token_span_t *out_tokens,
                         uint32_t max_tokens,
                         uint32_t *out_count) {
    if (!out_count) return -1;
    *out_count = 0u;
    if (text_len > 0u && !text) return -1;
    if (text_len > (size_t)Q4_SKV_MAX_DOC_BYTES) return -1;
    if (text_len == 0u) return 0;

    const uint8_t *s = (const uint8_t *)text;
    size_t pos = 0u;
    uint32_t count = 0u;

    while (pos < text_len) {
        size_t start = pos;
        uint32_t cp = 0u;
        bool ok = skv_utf8_decode(s, text_len, &pos, &cp);
        if (!ok) {
            continue;
        }
        if (skv_is_ws_cp(cp)) {
            continue;
        }

        size_t end = pos;
        if (skv_is_word_cp(cp) && cp != '-') {
            /* Consume contiguous word/identifier/UUID/number token */
            while (pos < text_len) {
                size_t save = pos;
                uint32_t ncp = 0u;
                if (!skv_utf8_decode(s, text_len, &pos, &ncp)) {
                    pos = save;
                    break;
                }
                if (skv_is_word_cp(ncp)) {
                    /* Keep internal '-' (UUIDs/contract IDs), stop on trailing '-' or '--' */
                    if (ncp == '-') {
                        size_t peek = pos;
                        uint32_t pcp = 0u;
                        if (peek >= text_len || !skv_utf8_decode(s, text_len, &peek, &pcp) ||
                            !skv_is_word_cp(pcp) || pcp == '-') {
                            pos = save;
                            break;
                        }
                    }
                    end = pos;
                } else if (ncp == '.' && pos < text_len) {
                    /* Keep decimal numbers like 120.50 or dotted version 3.14 */
                    size_t peek = pos;
                    uint32_t pcp = 0u;
                    if (skv_utf8_decode(s, text_len, &peek, &pcp) &&
                        ((pcp >= '0' && pcp <= '9') || (pcp >= 0x0660u && pcp <= 0x0669u))) {
                        end = pos;
                    } else {
                        pos = save;
                        break;
                    }
                } else {
                    pos = save;
                    break;
                }
            }
        } else {
            /* Group 2-char code logic operators: >=, <=, ==, !=, &&, ||, ->, => */
            if (pos < text_len) {
                uint8_t c0 = s[start];
                uint8_t c1 = s[pos];
                if ((c0 == '>' && c1 == '=') || (c0 == '<' && c1 == '=') ||
                    (c0 == '=' && c1 == '=') || (c0 == '!' && c1 == '=') ||
                    (c0 == '&' && c1 == '&') || (c0 == '|' && c1 == '|') ||
                    (c0 == '-' && c1 == '>') || (c0 == '=' && c1 == '>')) {
                    pos += 1u;
                    end = pos;
                }
            }
        }

        if (count >= Q4_SKV_MAX_TOKENS) break;
        if (out_tokens && count < max_tokens) {
            out_tokens[count].byte_start = (uint32_t)start;
            out_tokens[count].byte_end   = (uint32_t)end;
            out_tokens[count].token_id   = -1;
        }
        count++;
    }

    *out_count = count;
    return 0;
}

/* =========================================================================
 * 1. Regime-3 Ambient Noise Gate Implementation
 * ========================================================================= */

void q4_skv_noise_cfg_default(q4_skv_noise_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->chunk_bytes          = Q4_SKV_NOISE_CHUNK_DEFAULT;
    cfg->window_bytes         = Q4_SKV_NOISE_WINDOW_DEFAULT;
    cfg->flank_inner_bytes    = Q4_SKV_NOISE_FLANK_INNER;
    cfg->flank_outer_bytes    = Q4_SKV_NOISE_FLANK_OUTER;
    cfg->entropy_thresh_bpb   = Q4_SKV_NOISE_ENTROPY_THRESH;
    cfg->min_base64_run_bytes = 128u;
    cfg->min_hex_run_bytes    = 128u;
    cfg->min_hash_flood_lines = 4u;
    cfg->min_minified_line    = 1024u;
    cfg->enable_flank_guard   = true;
    cfg->enable_struct_flood  = true;
}

size_t q4_skv_noise_mask_bytes(size_t len, uint32_t chunk_bytes) {
    if (len == 0u || chunk_bytes == 0u) return 0u;
    size_t n_chunks = (len + (size_t)chunk_bytes - 1u) / (size_t)chunk_bytes;
    return (n_chunks + 7u) / 8u;
}

/* Pure-C11 fast hash-table LZ77 compressibility estimator (0 heap allocs!).
 * Returns estimated compressed bits-per-byte for block[0..blen-1]. */
static float skv_estimate_lz77_bpb(const uint8_t *block, size_t blen) {
    if (!block || blen == 0u) return 0.0f;
    if (blen < 4u) return 8.0f;

    uint16_t htab[SKV_LZ_HASH_SIZE];
    memset(htab, 0xFF, sizeof(htab)); /* 0xFFFF = empty */

    size_t i = 0u;
    uint32_t total_bits = 0u;
    while (i + 2u < blen) {
        uint32_t tri = ((uint32_t)block[i]) |
                       ((uint32_t)block[i + 1u] << 8u) |
                       ((uint32_t)block[i + 2u] << 16u);
        uint32_t h = ((tri * 2654435761u) >> (32u - SKV_LZ_HASH_BITS)) & SKV_LZ_HASH_MASK;
        uint16_t prev = htab[h];
        htab[h] = (uint16_t)i;

        size_t best_len = 0u;
        if (prev != 0xFFFFu && (size_t)prev < i) {
            size_t p = (size_t)prev;
            size_t max_m = blen - i;
            if (max_m > 34u) max_m = 34u;
            size_t m = 0u;
            while (m < max_m && block[p + m] == block[i + m]) {
                m++;
            }
            if (m >= 3u) {
                best_len = m;
            }
        }

        if (best_len >= 3u) {
            /* 1 flag bit + 10 distance bits + 5 length bits = 16 bits */
            total_bits += 16u;
            i += best_len;
        } else {
            /* 1 flag bit + 8 literal bits = 9 bits */
            total_bits += 9u;
            i += 1u;
        }
    }
    while (i < blen) {
        total_bits += 9u;
        i += 1u;
    }
    return (float)total_bits / (float)blen;
}

static float skv_entropy_from_hist(const uint32_t hist[256],
                                   uint32_t total,
                                   const float *nlog2n,
                                   uint32_t nlog2n_cap) {
    if (total <= 1u) return 0.0f;
    float sum_c_log_c = 0.0f;
    for (uint32_t b = 0u; b < 256u; ++b) {
        uint32_t c = hist[b];
        if (c > 0u) {
            if (c < nlog2n_cap) {
                sum_c_log_c += nlog2n[c];
            } else {
                sum_c_log_c += (float)c * log2f((float)c);
            }
        }
    }
    float tlogt = (total < nlog2n_cap) ? nlog2n[total] : ((float)total * log2f((float)total));
    float h = (tlogt - sum_c_log_c) / (float)total;
    return (h < 0.0f) ? 0.0f : h;
}

/* Returns true iff chunk is predominantly valid multi-byte UTF-8 prose
 * (e.g. Arabic/Quran/CJK) with zero binary control characters. */
static bool skv_chunk_is_valid_multibyte_prose(const uint8_t *data, size_t start, size_t end) {
    if (!data || end <= start) return false;
    size_t pos = start;
    size_t valid_bytes = 0u;
    size_t multibyte_bytes = 0u;
    size_t invalid_bytes = 0u;
    size_t ctrl_bytes = 0u;

    while (pos < end) {
        size_t before = pos;
        uint32_t cp = 0u;
        if (!skv_utf8_decode(data, end, &pos, &cp)) {
            /* Allow truncated multi-byte boundary only at chunk edge (<= 3 bytes) */
            if (before < start + 3u || before + 3u >= end) {
                continue;
            }
            invalid_bytes++;
            continue;
        }
        size_t step = pos - before;
        if (cp < 0x20u && cp != '\t' && cp != '\n' && cp != '\r') {
            ctrl_bytes++;
        } else if (cp == 0x7Fu) {
            ctrl_bytes++;
        } else {
            valid_bytes += step;
            if (step >= 2u) {
                multibyte_bytes += step;
            }
        }
    }

    const size_t n = end - start;
    return (ctrl_bytes == 0u) &&
           (invalid_bytes == 0u) &&
           (multibyte_bytes * 4u >= n) &&
           (valid_bytes * 10u >= n * 8u);
}

static bool skv_line_is_hash_flood(const uint8_t *line, size_t len) {
    if (!line || len < 32u) return false;
    size_t non_ws = 0u;
    size_t hash_chars = 0u;
    size_t long_tokens = 0u;
    size_t hex_pairs = 0u;

    size_t i = 0u;
    while (i < len) {
        if (line[i] == ' ' || line[i] == '\t' || line[i] == '\r' || line[i] == '\n') {
            i++;
            continue;
        }
        size_t tok_start = i;
        size_t hex_cnt = 0u;
        size_t b64_cnt = 0u;
        while (i < len && line[i] != ' ' && line[i] != '\t' &&
               line[i] != '\r' && line[i] != '\n' &&
               line[i] != ',' && line[i] != '"' && line[i] != '\'' &&
               line[i] != ':' && line[i] != ';' && line[i] != '}' &&
               line[i] != '{' && line[i] != '[' && line[i] != ']') {
            if (skv_is_hex_char(line[i])) hex_cnt++;
            if (skv_is_strict_base64_char(line[i])) b64_cnt++;
            i++;
        }
        size_t tok_len = i - tok_start;
        if (tok_len == 0u) {
            non_ws++;
            i++;
            continue;
        }
        non_ws += tok_len;

        /* Strip common prefix assignments (e.g. sha256=<hex>, sha512-<b64>) without
         * breaking trailing Base64 '=' padding. */
        size_t eff_start = tok_start;
        size_t eff_len = tok_len;
        for (size_t k = tok_start; k < tok_start + tok_len; ++k) {
            if ((line[k] == '=' || line[k] == '-') && (tok_start + tok_len - (k + 1u)) >= 32u) {
                eff_start = k + 1u;
                eff_len = (tok_start + tok_len) - eff_start;
                break;
            }
        }
        if (eff_start > tok_start) {
            hex_cnt = 0u;
            b64_cnt = 0u;
            for (size_t k = eff_start; k < eff_start + eff_len; ++k) {
                if (skv_is_hex_char(line[k])) hex_cnt++;
                if (skv_is_strict_base64_char(line[k])) b64_cnt++;
            }
        }

        if (eff_len == 2u && hex_cnt == 2u) {
            hex_pairs++;
            hash_chars += 2u;
        } else if (eff_len == 4u && line[eff_start] == '0' &&
                   (line[eff_start + 1u] == 'x' || line[eff_start + 1u] == 'X') &&
                   skv_is_hex_char(line[eff_start + 2u]) &&
                   skv_is_hex_char(line[eff_start + 3u])) {
            hex_pairs++;
            hash_chars += 4u;
        } else if (eff_len >= 32u && (hex_cnt == eff_len || b64_cnt == eff_len)) {
            /* Exclude simple repeated single char using 256-bit stack bitset */
            uint64_t seen_bits[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
            uint32_t uniq = 0u;
            for (size_t k = eff_start; k < eff_start + eff_len; ++k) {
                uint8_t ch = line[k];
                uint64_t bit = 1ULL << (ch & 63u);
                if ((seen_bits[ch >> 6u] & bit) == 0ULL) {
                    seen_bits[ch >> 6u] |= bit;
                    uniq++;
                }
            }
            if ((hex_cnt == eff_len && uniq >= 8u) || (b64_cnt == eff_len && uniq >= 20u)) {
                long_tokens++;
                hash_chars += eff_len;
            }
        }
    }

    if (non_ws == 0u) return false;
    if (hex_pairs >= 8u && hash_chars * 10u >= non_ws * 5u) return true;
    if (long_tokens >= 1u && hash_chars * 100u >= non_ws * 55u) return true;
    return false;
}

int q4_skv_noise_gate_scan(const uint8_t *data,
                           size_t len,
                           const q4_skv_noise_cfg_t *cfg_in,
                           uint8_t *out_shed_mask,
                           size_t out_shed_mask_cap,
                           q4_skv_noise_stats_t *out_stats) {
    q4_skv_noise_cfg_t cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        q4_skv_noise_cfg_default(&cfg);
    }
    if (cfg.chunk_bytes < Q4_SKV_NOISE_CHUNK_MIN || cfg.chunk_bytes > Q4_SKV_NOISE_CHUNK_MAX) {
        return -1;
    }
    if (cfg.window_bytes < 32u || cfg.window_bytes > 4096u) {
        return -1;
    }
    if (!isfinite(cfg.entropy_thresh_bpb) || cfg.entropy_thresh_bpb < 1.0f ||
        cfg.entropy_thresh_bpb > 8.0f) {
        return -1;
    }
    if (cfg.flank_inner_bytes > cfg.flank_outer_bytes) {
        return -1;
    }
    if (len > (size_t)Q4_SKV_MAX_DOC_BYTES) {
        return -1;
    }
    if (len > 0u && !data) {
        return -1;
    }

    const size_t mask_bytes = q4_skv_noise_mask_bytes(len, cfg.chunk_bytes);
    if (out_shed_mask) {
        if (out_shed_mask_cap < mask_bytes) return -1;
        if (mask_bytes > 0u) memset(out_shed_mask, 0, mask_bytes);
    }
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->total_bytes = len;
        out_stats->chunk_bytes = cfg.chunk_bytes;
    }
    if (len == 0u) {
        return 0;
    }

    const uint32_t num_chunks = (uint32_t)((len + (size_t)cfg.chunk_bytes - 1u) / (size_t)cfg.chunk_bytes);
    const uint32_t win_eff = (len < (size_t)cfg.window_bytes) ? (uint32_t)len : cfg.window_bytes;

    /* Precompute c * log2(c) table for O(1) histogram entropy.
     * Always cover at least [0..128] so boundary-bleed checks on ASCII chunks
     * up to 128 B can never read out of bounds even when window_bytes < chunk_bytes. */
    const uint32_t nlog_cap = ((win_eff > 128u) ? win_eff : 128u) + 1u;
    float *nlog2n = (float *)calloc((size_t)nlog_cap, sizeof(float));
    float *byte_bpb = (float *)calloc(len, sizeof(float));
    uint8_t *byte_kind = (uint8_t *)calloc(len, sizeof(uint8_t));
    double *pref = (double *)calloc(len + 1u, sizeof(double));
    if (!nlog2n || !byte_bpb || !byte_kind || !pref) {
        free(nlog2n);
        free(byte_bpb);
        free(byte_kind);
        free(pref);
        return -1;
    }

    nlog2n[0] = 0.0f;
    for (uint32_t c = 1u; c < nlog_cap; ++c) {
        nlog2n[c] = (float)c * log2f((float)c);
    }

    /* Step 1: O(N) Incremental Sliding-Window H0 + strided pure-C11 LZ77 min(lz_bpb, H0) */
    uint32_t hist[256];
    memset(hist, 0, sizeof(hist));
    size_t cur_w0 = 0u;
    size_t cur_w1 = (size_t)win_eff;
    double inc_clogc = 0.0;
    for (size_t i = cur_w0; i < cur_w1; ++i) {
        uint8_t b = data[i];
        uint32_t c0 = hist[b];
        hist[b] = c0 + 1u;
        inc_clogc += (double)nlog2n[c0 + 1u] - (double)nlog2n[c0];
    }

    const size_t lz_stride = (size_t)win_eff;
    size_t cached_lz_w0 = SIZE_MAX;
    float cached_lz_bpb = 8.0f;

    double sum_h0 = 0.0;
    double sum_lz = 0.0;
    double sum_eff = 0.0;
    const double win_tlogt = (double)nlog2n[win_eff];
    const double inv_win_eff = (win_eff > 1u) ? (1.0 / (double)win_eff) : 0.0;

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        size_t cs = (size_t)c * (size_t)cfg.chunk_bytes;
        size_t ce = cs + (size_t)cfg.chunk_bytes;
        if (ce > len) ce = len;
        size_t mid = cs + (ce - cs) / 2u;

        size_t target_w0 = (mid > (size_t)(win_eff / 2u)) ? (mid - (size_t)(win_eff / 2u)) : 0u;
        size_t target_w1 = target_w0 + (size_t)win_eff;
        if (target_w1 > len) {
            target_w1 = len;
            target_w0 = len - (size_t)win_eff;
        }

        /* Slide histogram & sum(c*log2(c)) incrementally in O(chunk_bytes) */
        if (target_w0 >= cur_w1 || target_w1 <= cur_w0) {
            memset(hist, 0, sizeof(hist));
            inc_clogc = 0.0;
            for (size_t i = target_w0; i < target_w1; ++i) {
                uint8_t b = data[i];
                uint32_t c0 = hist[b];
                hist[b] = c0 + 1u;
                inc_clogc += (double)nlog2n[c0 + 1u] - (double)nlog2n[c0];
            }
        } else {
            while (cur_w0 < target_w0) {
                uint8_t b = data[cur_w0++];
                uint32_t c0 = hist[b];
                hist[b] = c0 - 1u;
                inc_clogc += (double)nlog2n[c0 - 1u] - (double)nlog2n[c0];
            }
            while (cur_w0 > target_w0) {
                uint8_t b = data[--cur_w0];
                uint32_t c0 = hist[b];
                hist[b] = c0 + 1u;
                inc_clogc += (double)nlog2n[c0 + 1u] - (double)nlog2n[c0];
            }
            while (cur_w1 < target_w1) {
                uint8_t b = data[cur_w1++];
                uint32_t c0 = hist[b];
                hist[b] = c0 + 1u;
                inc_clogc += (double)nlog2n[c0 + 1u] - (double)nlog2n[c0];
            }
            while (cur_w1 > target_w1) {
                uint8_t b = data[--cur_w1];
                uint32_t c0 = hist[b];
                hist[b] = c0 - 1u;
                inc_clogc += (double)nlog2n[c0 - 1u] - (double)nlog2n[c0];
            }
        }
        cur_w0 = target_w0;
        cur_w1 = target_w1;

        float h0 = (win_eff > 1u) ? (float)((win_tlogt - inc_clogc) * inv_win_eff) : 0.0f;
        if (h0 < 0.0f) h0 = 0.0f;

        /* Recompute LZ77 on stride boundaries or full trailing window */
        size_t lz_bucket = (lz_stride > 0u) ? (cur_w0 / lz_stride) : 0u;
        if (lz_bucket != cached_lz_w0 || cur_w1 == len) {
            cached_lz_bpb = skv_estimate_lz77_bpb(data + cur_w0, cur_w1 - cur_w0);
            cached_lz_w0 = lz_bucket;
        }

        /* Critical clamp: min(lz_bpb, H0) prevents short tails/small blocks false-shedding */
        float eff = (cached_lz_bpb < h0) ? cached_lz_bpb : h0;

        /* Boundary-bleed guard: if this chunk itself is clean printable text with low
         * local entropy, never let a 512 B window bleed an adjacent binary flood into it. */
        if (eff > cfg.entropy_thresh_bpb) {
            bool has_bin_ctrl = false;
            bool has_hi_byte = false;
            for (size_t k = cs; k < ce; ++k) {
                uint8_t b = data[k];
                if (b >= 0x80u) has_hi_byte = true;
                else if ((b < 0x20u && b != '\t' && b != '\n' && b != '\r') || b == 0x7Fu) {
                    has_bin_ctrl = true;
                    break;
                }
            }
            if (!has_bin_ctrl && has_hi_byte && skv_chunk_is_valid_multibyte_prose(data, cs, ce)) {
                eff = cfg.entropy_thresh_bpb - 0.50f;
            } else if (!has_bin_ctrl && !has_hi_byte && (ce - cs) >= 16u && (ce - cs) <= 128u) {
                uint8_t chist[128];
                uint8_t uniq_b[128];
                uint32_t n_uniq = 0u;
                memset(chist, 0, sizeof(chist));
                for (size_t k = cs; k < ce; ++k) {
                    uint8_t b = data[k];
                    if (chist[b] == 0u) uniq_b[n_uniq++] = b;
                    chist[b]++;
                }
                double c_clogc = 0.0;
                for (uint32_t u = 0u; u < n_uniq; ++u) {
                    uint32_t cnt = (uint32_t)chist[uniq_b[u]];
                    if (cnt > 1u) {
                        c_clogc += (cnt < nlog_cap) ? (double)nlog2n[cnt]
                                                    : ((double)cnt * log2((double)cnt));
                    }
                }
                size_t clen = ce - cs;
                double clen_log = (clen < (size_t)nlog_cap) ? (double)nlog2n[clen]
                                                            : ((double)clen * log2((double)clen));
                float ch0 = (float)((clen_log - c_clogc) / (double)clen);
                if (ch0 <= 5.05f) {
                    eff = ch0;
                }
            }
        }

        sum_h0  += (double)h0;
        sum_lz  += (double)cached_lz_bpb;
        sum_eff += (double)eff;

        uint8_t kind = (eff > cfg.entropy_thresh_bpb) ? 1u : 0u; /* 1 = entropy flood */
        for (size_t i = cs; i < ce; ++i) {
            byte_bpb[i] = eff;
            byte_kind[i] = kind;
        }
    }

    /* Step 2: Structural Sustained Hex / Base64 / Minified-Hash Flood Detector */
    if (cfg.enable_struct_flood) {
        /* 2a. Contiguous (or 64/76-col newline-wrapped) Base64 flood runs */
        size_t i = 0u;
        while (i < len) {
            if (!skv_is_strict_base64_char(data[i])) {
                i++;
                continue;
            }
            size_t run_start = i;
            size_t b64_chars = 0u;
            size_t cur_seg = 0u;
            uint32_t bhist[256];
            memset(bhist, 0, sizeof(bhist));
            bool has_u = false, has_l = false, has_d = false;
            size_t run_end = i;

            while (i < len) {
                uint8_t ch = data[i];
                if (skv_is_strict_base64_char(ch)) {
                    bhist[ch]++;
                    b64_chars++;
                    cur_seg++;
                    if (ch >= 'A' && ch <= 'Z') has_u = true;
                    else if (ch >= 'a' && ch <= 'z') has_l = true;
                    else if (ch >= '0' && ch <= '9') has_d = true;
                    i++;
                    run_end = i;
                } else if ((ch == '\n' || ch == '\r') && cur_seg >= 60u) {
                    /* Allow standard MIME/PEM 64/76-col Base64 line wraps */
                    size_t nl_pos = i;
                    while (nl_pos < len && (data[nl_pos] == '\r' || data[nl_pos] == '\n')) nl_pos++;
                    if (nl_pos < len && skv_is_strict_base64_char(data[nl_pos])) {
                        i = nl_pos;
                        cur_seg = 0u;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }

            if (b64_chars >= (size_t)cfg.min_base64_run_bytes && has_u && has_l && has_d) {
                uint32_t uniq = 0u;
                for (uint32_t b = 0u; b < 256u; ++b) {
                    if (bhist[b] > 0u) uniq++;
                }
                float rh0 = skv_entropy_from_hist(bhist, (uint32_t)b64_chars, nlog2n, nlog_cap);
                if (uniq >= 28u && rh0 >= 4.70f) {
                    for (size_t k = run_start; k < run_end; ++k) {
                        if (byte_bpb[k] < 6.50f) byte_bpb[k] = 6.50f;
                        byte_kind[k] = 2u; /* base64 flood */
                    }
                }
            }
        }

        /* 2b. Contiguous (or 64-col wrapped) Hex flood runs (skip already-flagged runs) */
        i = 0u;
        while (i < len) {
            if (byte_kind[i] == 2u || !skv_is_hex_char(data[i])) {
                i++;
                continue;
            }
            size_t run_start = i;
            size_t hex_chars = 0u;
            size_t digit_chars = 0u;
            size_t alpha_chars = 0u;
            size_t cur_seg = 0u;
            uint32_t hhist[256];
            memset(hhist, 0, sizeof(hhist));
            size_t run_end = i;

            while (i < len) {
                uint8_t ch = data[i];
                if (skv_is_hex_char(ch)) {
                    uint8_t norm_c = (ch >= 'A' && ch <= 'F') ? (uint8_t)(ch - 'A' + 'a') : ch;
                    hhist[norm_c]++;
                    hex_chars++;
                    cur_seg++;
                    if (norm_c >= '0' && norm_c <= '9') digit_chars++;
                    else alpha_chars++;
                    i++;
                    run_end = i;
                } else if ((ch == '\n' || ch == '\r') && cur_seg >= 64u) {
                    size_t nl_pos = i;
                    while (nl_pos < len && (data[nl_pos] == '\r' || data[nl_pos] == '\n')) nl_pos++;
                    if (nl_pos < len && skv_is_hex_char(data[nl_pos])) {
                        i = nl_pos;
                        cur_seg = 0u;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }

            if (hex_chars >= (size_t)cfg.min_hex_run_bytes &&
                digit_chars * 5u >= hex_chars &&
                alpha_chars * 7u >= hex_chars) {
                uint32_t uniq = 0u;
                for (uint32_t b = 0u; b < 256u; ++b) {
                    if (hhist[b] > 0u) uniq++;
                }
                float rh0 = skv_entropy_from_hist(hhist, (uint32_t)hex_chars, nlog2n, nlog_cap);
                if (uniq >= 12u && rh0 >= 3.30f) {
                    for (size_t k = run_start; k < run_end; ++k) {
                        if (byte_bpb[k] < 6.50f) byte_bpb[k] = 6.50f;
                        byte_kind[k] = 3u; /* hex flood */
                    }
                }
            }
        }

        /* 2c. Line-level sustained hash/lockfile flood & minified high-entropy lines */
        size_t pos = 0u;
        uint32_t consec_hash_lines = 0u;
        size_t hash_block_start = 0u;

        while (pos < len) {
            size_t ls = pos;
            while (pos < len && data[pos] != '\n') pos++;
            size_t le = (pos < len && data[pos] == '\n') ? (pos + 1u) : pos;
            pos = le;
            size_t llen = le - ls;

            /* Fast skip if line is already fully marked by Step 2a/2b Base64/Hex detector */
            if (llen > 0u && byte_kind[ls] >= 2u && byte_kind[le - 1u] >= 2u) {
                bool all_marked = true;
                for (size_t k = ls; k < le; k += 64u) {
                    if (byte_kind[k] < 2u) { all_marked = false; break; }
                }
                if (all_marked) {
                    consec_hash_lines = 0u;
                    continue;
                }
            }

            /* Skip purely blank lines without breaking a hash-flood block only if short */
            bool blank = true;
            for (size_t k = ls; k < le; ++k) {
                if (data[k] != ' ' && data[k] != '\t' && data[k] != '\r' && data[k] != '\n') {
                    blank = false;
                    break;
                }
            }

            if (!blank && skv_line_is_hash_flood(data + ls, llen)) {
                if (consec_hash_lines == 0u) hash_block_start = ls;
                consec_hash_lines++;
            } else if (!blank) {
                if (consec_hash_lines >= cfg.min_hash_flood_lines) {
                    for (size_t k = hash_block_start; k < ls; ++k) {
                        if (byte_bpb[k] < 6.50f) byte_bpb[k] = 6.50f;
                        if (byte_kind[k] == 0u) byte_kind[k] = 3u;
                    }
                }
                consec_hash_lines = 0u;
            }

            /* Minified high-entropy / hash-bundle line detector */
            if (llen >= (size_t)cfg.min_minified_line) {
                size_t ws_cnt = 0u;
                size_t hi_utf8 = 0u;
                uint32_t lhist[256];
                memset(lhist, 0, sizeof(lhist));
                for (size_t k = ls; k < le; ++k) {
                    uint8_t ch = data[k];
                    lhist[ch]++;
                    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') ws_cnt++;
                    if (ch >= 0x80u) hi_utf8++;
                }
                if (ws_cnt * 50u < llen && hi_utf8 * 20u < llen) {
                    float lh0 = skv_entropy_from_hist(lhist, (uint32_t)llen, nlog2n, nlog_cap);
                    size_t sample_len = (llen > 1024u) ? 1024u : llen;
                    float llz = skv_estimate_lz77_bpb(data + ls, sample_len);
                    float leff = (llz < lh0) ? llz : lh0;
                    if (leff >= 5.10f) {
                        for (size_t k = ls; k < le; ++k) {
                            if (byte_bpb[k] < 6.50f) byte_bpb[k] = 6.50f;
                            if (byte_kind[k] == 0u) byte_kind[k] = 4u; /* minified flood */
                        }
                    }
                }
            }
        }
        if (consec_hash_lines >= cfg.min_hash_flood_lines) {
            for (size_t k = hash_block_start; k < len; ++k) {
                if (byte_bpb[k] < 6.50f) byte_bpb[k] = 6.50f;
                if (byte_kind[k] == 0u) byte_kind[k] = 3u;
            }
        }
    }

    /* Step 3: 16/64-Byte Flanking Prefix-Sum Guard (O(N)) */
    pref[0] = 0.0;
    for (size_t i = 0u; i < len; ++i) {
        pref[i + 1u] = pref[i] + (double)byte_bpb[i];
    }

    const size_t inner = (size_t)cfg.flank_inner_bytes;
    const size_t outer = (size_t)cfg.flank_outer_bytes;
    const double thresh = (double)cfg.entropy_thresh_bpb;

    size_t shed_bytes = 0u;
    uint32_t shed_chunks = 0u;
    size_t cnt_ent = 0u, cnt_b64 = 0u, cnt_hex = 0u, cnt_min = 0u;

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        size_t cs = (size_t)c * (size_t)cfg.chunk_bytes;
        size_t ce = cs + (size_t)cfg.chunk_bytes;
        if (ce > len) ce = len;
        size_t clen = ce - cs;
        size_t shed_in_chunk = 0u;
        size_t c_ent = 0u, c_b64 = 0u, c_hex = 0u, c_min = 0u;

        for (size_t i = cs; i < ce; ++i) {
            bool is_shed = false;
            if ((double)byte_bpb[i] > thresh) {
                if (!cfg.enable_flank_guard || outer <= inner) {
                    is_shed = true;
                } else {
                    size_t l1 = (i > inner) ? (i - inner) : 0u;
                    size_t l0 = (i > outer) ? (i - outer) : 0u;
                    size_t r0 = (i + inner < len) ? (i + inner) : len;
                    size_t r1 = (i + outer < len) ? (i + outer) : len;
                    size_t llen = l1 - l0;
                    size_t rlen = r1 - r0;
                    double ambient = 0.0;

                    if (llen > 0u && rlen > 0u) {
                        double lavg = (pref[l1] - pref[l0]) / (double)llen;
                        double ravg = (pref[r1] - pref[r0]) / (double)rlen;
                        ambient = (lavg < ravg) ? lavg : ravg;
                    } else if (llen > 0u) {
                        ambient = (pref[l1] - pref[l0]) / (double)llen;
                    } else if (rlen > 0u) {
                        ambient = (pref[r1] - pref[r0]) / (double)rlen;
                    } else {
                        /* Tiny buffer <= inner bytes: never false-shed short clean text */
                        ambient = (len >= 64u) ? (double)byte_bpb[i] : 0.0;
                    }

                    /* Protect tiny buffers (< 96 B) unless clearly random binary (> 6.0) */
                    if (len < 96u && (double)byte_bpb[i] < 6.20) {
                        ambient = 0.0;
                    }
                    is_shed = (ambient > thresh);
                }
            }
            if (is_shed) {
                shed_in_chunk++;
                if (byte_kind[i] == 2u) c_b64++;
                else if (byte_kind[i] == 3u) c_hex++;
                else if (byte_kind[i] == 4u) c_min++;
                else c_ent++;
            }
        }

        if (shed_in_chunk * 2u >= clen) {
            if (out_shed_mask) {
                out_shed_mask[c >> 3u] |= (uint8_t)(1u << (c & 7u));
            }
            shed_chunks++;
            shed_bytes += clen;
            cnt_ent += c_ent;
            cnt_b64 += c_b64;
            cnt_hex += c_hex;
            cnt_min += c_min;
        }
    }

    if (out_stats) {
        out_stats->total_bytes          = len;
        out_stats->kept_bytes           = len - shed_bytes;
        out_stats->shed_bytes           = shed_bytes;
        out_stats->chunk_bytes          = cfg.chunk_bytes;
        out_stats->num_chunks           = num_chunks;
        out_stats->shed_chunks          = shed_chunks;
        out_stats->shed_ratio           = (len > 0u) ? ((float)shed_bytes / (float)len) : 0.0f;
        out_stats->mean_h0_bpb          = (num_chunks > 0u) ? (float)(sum_h0 / (double)num_chunks) : 0.0f;
        out_stats->mean_lz_bpb          = (num_chunks > 0u) ? (float)(sum_lz / (double)num_chunks) : 0.0f;
        out_stats->mean_eff_bpb         = (num_chunks > 0u) ? (float)(sum_eff / (double)num_chunks) : 0.0f;
        out_stats->entropy_flood_bytes  = cnt_ent;
        out_stats->base64_flood_bytes   = cnt_b64;
        out_stats->hex_flood_bytes      = cnt_hex;
        out_stats->minified_flood_bytes = cnt_min;
    }

    free(nlog2n);
    free(byte_bpb);
    free(byte_kind);
    free(pref);
    return 0;
}

int q4_skv_noise_gate_compact(const uint8_t *data,
                              size_t len,
                              const uint8_t *shed_mask,
                              uint32_t chunk_bytes,
                              uint8_t *out_buf,
                              size_t out_cap,
                              size_t *out_written) {
    if (!out_written) return -1;
    *out_written = 0u;
    if (chunk_bytes == 0u) return -1;
    if (len > 0u && !data) return -1;
    if (len == 0u) return 0;

    const uint32_t num_chunks = (uint32_t)((len + (size_t)chunk_bytes - 1u) / (size_t)chunk_bytes);
    size_t wpos = 0u;
    for (uint32_t c = 0u; c < num_chunks; ++c) {
        if (q4_skv_chunk_is_shed(shed_mask, c)) continue;
        size_t cs = (size_t)c * (size_t)chunk_bytes;
        size_t ce = cs + (size_t)chunk_bytes;
        if (ce > len) ce = len;
        size_t clen = ce - cs;
        if (out_buf) {
            if (wpos + clen > out_cap) return -1;
            memcpy(out_buf + wpos, data + cs, clen);
        }
        wpos += clen;
    }
    *out_written = wpos;
    return 0;
}

/* =========================================================================
 * 2. 144 B (1,152-Bit) Whole-Symbol Bloom Filter + >50% Saturation Fuse
 * ========================================================================= */

static void skv_bloom_indices(const uint8_t *key, size_t key_len, uint32_t idx[Q4_SKV_BLOOM_HASHES]) {
    uint64_t d1 = q4_skv_siphash24(key, key_len, SKV_SIP_K0, SKV_SIP_K1);
    uint64_t d2 = skv_fnv1a64_mix(key, key_len);

    uint32_t h1 = (uint32_t)(d1 % (uint64_t)Q4_SKV_BLOOM_BITS);
    /* Force step coprime to 1152 = 2^7 * 3^2 so all k=4 bit indices are distinct */
    uint32_t step = (uint32_t)(d2 % (uint64_t)(Q4_SKV_BLOOM_BITS - 1u)) + 1u;
    if ((step & 1u) == 0u) step += 1u;
    if ((step % 3u) == 0u) step += 2u;
    if (step >= Q4_SKV_BLOOM_BITS) step = 1u;

    for (uint32_t j = 0u; j < Q4_SKV_BLOOM_HASHES; ++j) {
        idx[j] = (h1 + j * step) % Q4_SKV_BLOOM_BITS;
    }
}

void q4_skv_bloom_init(q4_skv_bloom_t *bloom) {
    if (!bloom) return;
    memset(bloom, 0, sizeof(*bloom));
}

void q4_skv_bloom_insert_raw(q4_skv_bloom_t *bloom, const uint8_t *key, size_t key_len) {
    if (!bloom || !key || key_len == 0u) return;
    uint32_t idx[Q4_SKV_BLOOM_HASHES];
    skv_bloom_indices(key, key_len, idx);
    for (uint32_t j = 0u; j < Q4_SKV_BLOOM_HASHES; ++j) {
        uint32_t byte_i = idx[j] >> 3u;
        uint8_t  bit_m  = (uint8_t)(1u << (idx[j] & 7u));
        if ((bloom->bits[byte_i] & bit_m) == 0u) {
            bloom->bits[byte_i] |= bit_m;
            bloom->bit_popcount++;
        }
    }
    bloom->inserted_count++;
    if (bloom->bit_popcount > Q4_SKV_BLOOM_SAT_BITS) {
        bloom->flags |= Q4_SKV_BLOOM_FLAG_SATURATED;
    }
}

bool q4_skv_bloom_contains_raw(const q4_skv_bloom_t *bloom, const uint8_t *key, size_t key_len) {
    if (!bloom || !key || key_len == 0u) return false;
    uint32_t idx[Q4_SKV_BLOOM_HASHES];
    skv_bloom_indices(key, key_len, idx);
    for (uint32_t j = 0u; j < Q4_SKV_BLOOM_HASHES; ++j) {
        uint32_t byte_i = idx[j] >> 3u;
        uint8_t  bit_m  = (uint8_t)(1u << (idx[j] & 7u));
        if ((bloom->bits[byte_i] & bit_m) == 0u) {
            return false;
        }
    }
    return true;
}

bool q4_skv_bloom_insert_symbol(q4_skv_bloom_t *bloom, const char *utf8_sym, size_t sym_len) {
    if (!bloom || !utf8_sym || sym_len == 0u) return false;
    char norm[Q4_SKV_MAX_SYMBOL_NORM_LEN + 1u];
    size_t nlen = q4_skv_normalize_symbol(utf8_sym, sym_len, norm, sizeof(norm));
    if (!skv_is_valid_symbol_norm(norm, nlen, 3u)) return false;
    q4_skv_bloom_insert_raw(bloom, (const uint8_t *)norm, nlen);
    return true;
}

bool q4_skv_bloom_contains_symbol(const q4_skv_bloom_t *bloom, const char *utf8_sym, size_t sym_len) {
    if (!bloom || !utf8_sym || sym_len == 0u) return false;
    char norm[Q4_SKV_MAX_SYMBOL_NORM_LEN + 1u];
    size_t nlen = q4_skv_normalize_symbol(utf8_sym, sym_len, norm, sizeof(norm));
    if (!skv_is_valid_symbol_norm(norm, nlen, 3u)) return false;
    return q4_skv_bloom_contains_raw(bloom, (const uint8_t *)norm, nlen);
}

float q4_skv_bloom_fill_ratio(const q4_skv_bloom_t *bloom) {
    if (!bloom) return 0.0f;
    return (float)bloom->bit_popcount / (float)Q4_SKV_BLOOM_BITS;
}

bool q4_skv_bloom_is_saturated(const q4_skv_bloom_t *bloom) {
    if (!bloom) return false;
    return (bloom->bit_popcount > Q4_SKV_BLOOM_SAT_BITS) ||
           ((bloom->flags & Q4_SKV_BLOOM_FLAG_SATURATED) != 0u);
}

void q4_skv_bloom_merge_or(q4_skv_bloom_t *dst, const q4_skv_bloom_t *src) {
    if (!dst || !src) return;
    uint32_t pop = 0u;
    for (uint32_t i = 0u; i < Q4_SKV_BLOOM_BYTES; ++i) {
        dst->bits[i] |= src->bits[i];
        pop += skv_popcount8(dst->bits[i]);
    }
    dst->bit_popcount = pop;
    if (UINT32_MAX - dst->inserted_count < src->inserted_count) {
        dst->inserted_count = UINT32_MAX;
    } else {
        dst->inserted_count += src->inserted_count;
    }
    dst->flags |= src->flags;
    if (dst->bit_popcount > Q4_SKV_BLOOM_SAT_BITS) {
        dst->flags |= Q4_SKV_BLOOM_FLAG_SATURATED;
    }
}

/* =========================================================================
 * 3. Bilingual EN+AR+Code Structural Salience Scorer
 * ========================================================================= */

static bool skv_eq_lit(const char *s, size_t n, const char *lit) {
    size_t l = strlen(lit);
    return (n == l) && (memcmp(s, lit, l) == 0);
}

static bool skv_is_code_logic_token(const char *raw, size_t raw_len,
                                    const char *norm, size_t norm_len) {
    if (raw && raw_len > 0u) {
        if (raw_len == 2u) {
            if ((raw[0] == '>' && raw[1] == '=') || (raw[0] == '<' && raw[1] == '=') ||
                (raw[0] == '=' && raw[1] == '=') || (raw[0] == '!' && raw[1] == '=') ||
                (raw[0] == '&' && raw[1] == '&') || (raw[0] == '|' && raw[1] == '|')) {
                return true;
            }
        } else if (raw_len == 1u) {
            if (raw[0] == '>' || raw[0] == '<' || raw[0] == '!') {
                return true;
            }
        }
    }
    if (!norm || norm_len == 0u) return false;
    static const char *const k_code[] = {
        "return", "if", "else", "elif", "while", "for", "switch", "case",
        "true", "false", "null", "none", "allow", "deny", "assert",
        "require", "throw", "raise", "def", "fn", "func", "function",
        "const", "static", "bool", "override", "reject", "grant", "revoke"
    };
    const size_t n_code = sizeof(k_code) / sizeof(k_code[0]);
    for (size_t i = 0u; i < n_code; ++i) {
        if (skv_eq_lit(norm, norm_len, k_code[i])) return true;
    }
    return false;
}

static bool skv_is_legal_or_constraint_token(const char *norm, size_t norm_len) {
    if (!norm || norm_len == 0u) return false;
    static const char *const k_cues[] = {
        /* English policy / contract cues */
        "must", "shall", "never", "unless", "except", "prohibited",
        "forbidden", "maximum", "minimum", "not", "without", "penalty",
        "expires", "expiry", "limit", "threshold", "cap", "only",
        "always", "mandatory", "deadline", "clause", "article", "section",
        "usd", "eur", "sar", "aed", "gbp",
        /* Normalized Arabic legal / constraint / financial cues */
        "\xD9\x84\xD8\xA7",                         /* لا */
        "\xD9\x8A\xD8\xAC\xD9\x88\xD8\xB2",         /* يجوز */
        "\xD9\x8A\xD8\xAD\xD8\xB8\xD8\xB1",         /* يحظر */
        "\xD9\x8A\xD9\x85\xD9\x86\xD8\xB9",         /* يمنع */
        "\xD9\x8A\xD8\xAC\xD8\xA8",                 /* يجب */
        "\xD9\x8A\xD9\x84\xD8\xAA\xD8\xB2\xD9\x85", /* يلتزم */
        "\xD8\xB3\xD9\x82\xD9\x81",                 /* سقف */
        "\xD8\xA8\xD8\xAD\xD8\xAF",                 /* بحد */
        "\xD8\xA7\xD9\x82\xD8\xB5\xD9\x8A",         /* اقصي (أقصى) */
        "\xD8\xA7\xD8\xAF\xD9\x86\xD9\x8A",         /* ادني (أدنى) */
        "\xD8\xBA\xD8\xB1\xD8\xA7\xD9\x85\xD9\x87", /* غرامه (غرامة) */
        "\xD9\x85\xD8\xA7\xD8\xAF\xD9\x87",         /* ماده (مادة) */
        "\xD8\xA8\xD9\x86\xD8\xAF",                 /* بند */
        "\xD8\xB4\xD8\xB1\xD8\xB7",                 /* شرط */
        "\xD8\xA8\xD8\xA7\xD8\xB3\xD8\xAA\xD8\xAB\xD9\x86\xD8\xA7\xD8\xA1", /* باستثناء */
        "\xD8\xB1\xD9\x8A\xD8\xA7\xD9\x84",         /* ريال */
        "\xD8\xAF\xD9\x88\xD9\x84\xD8\xA7\xD8\xB1", /* دولار */
        "\xD8\xAF\xD8\xB1\xD9\x87\xD9\x85",         /* درهم */
        "\xD9\x85\xD8\xA8\xD9\x84\xD8\xBA",         /* مبلغ */
        "\xD8\xAA\xD8\xA7\xD8\xB1\xD9\x8A\xD8\xAE", /* تاريخ */
        "\xD9\x86\xD8\xB3\xD8\xA8\xD9\x87",         /* نسبه (نسبة) */
        "\xD9\x81\xD9\x82\xD8\xB7",                 /* فقط */
        "\xD8\xAA\xD9\x81\xD9\x88\xD9\x8A\xD8\xB6", /* تفويض */
        "\xD8\xB9\xD9\x82\xD8\xAF"                  /* عقد */
    };
    const size_t n_cues = sizeof(k_cues) / sizeof(k_cues[0]);
    for (size_t i = 0u; i < n_cues; ++i) {
        if (skv_eq_lit(norm, norm_len, k_cues[i])) return true;
    }
    return false;
}

static float skv_token_structural_score(const char *raw, size_t raw_len,
                                        const char *norm, size_t norm_len,
                                        bool *out_is_anchor) {
    float s = 0.0f;
    bool anchor = false;

    if (skv_is_code_logic_token(raw, raw_len, norm, norm_len)) {
        s += 3.2f;
        anchor = true;
    }
    if (skv_is_legal_or_constraint_token(norm, norm_len)) {
        s += 3.0f;
        anchor = true;
    }

    uint32_t digits = 0u, lowers = 0u, uppers = 0u, dashes = 0u, underscores = 0u;
    uint32_t nonascii = 0u;
    for (size_t i = 0u; i < raw_len; ++i) {
        uint8_t c = (uint8_t)raw[i];
        if (c >= '0' && c <= '9') digits++;
        else if (c >= 'a' && c <= 'z') lowers++;
        else if (c >= 'A' && c <= 'Z') uppers++;
        else if (c == '-') dashes++;
        else if (c == '_') underscores++;
        else if (c >= 0x80u) nonascii++;
    }
    /* Count normalized digits as well (catches Eastern-Arabic digits!) */
    uint32_t norm_digits = 0u;
    for (size_t i = 0u; i < norm_len; ++i) {
        if (norm[i] >= '0' && norm[i] <= '9') norm_digits++;
    }

    /* UUID / contract ID / mixed alphanumeric code identifier */
    if ((digits > 0u && (uppers > 0u || lowers > 0u)) ||
        (dashes >= 2u && raw_len >= 12u) ||
        (underscores >= 1u && raw_len >= 6u)) {
        s += 4.5f;
        anchor = true;
    } else if (norm_digits >= 2u || (norm_digits == 1u && raw_len <= 4u)) {
        s += 2.6f;
        anchor = true;
    } else if (uppers >= 2u && lowers == 0u && raw_len >= 3u && raw_len <= 16u) {
        /* ALL_CAPS acronym / constant */
        s += 2.0f;
        anchor = true;
    } else if (uppers >= 1u && lowers >= 2u && raw_len >= 4u) {
        /* Proper noun / CamelCase identifier */
        s += 1.0f;
    } else if (nonascii >= 4u && norm_len >= 6u) {
        /* Longer Arabic/multilingual lexical entity */
        s += 0.6f;
    }

    if (out_is_anchor) *out_is_anchor = anchor;
    return s;
}

/* Compute robust median and scale (MAD * 1.4826 or std) over finite non-negative signals. */
static int skv_cmp_f32(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

static void skv_robust_baseline(const float *vals,
                                const uint8_t *is_noise,
                                uint32_t n,
                                float *out_med,
                                float *out_scale) {
    *out_med = 0.0f;
    *out_scale = 1.0f;
    if (!vals || n == 0u) return;

    /* Sample up to 2,048 non-noise values uniformly for O(1) robust stats */
    float sample[2048];
    uint32_t ns = 0u;
    uint32_t step = (n > 2048u) ? (n / 2048u) : 1u;
    for (uint32_t i = 0u; i < n && ns < 2048u; i += step) {
        if (is_noise && is_noise[i]) continue;
        sample[ns++] = skv_sanitize_nonneg_f32(vals[i]);
    }
    if (ns == 0u) return;

    qsort(sample, ns, sizeof(float), skv_cmp_f32);
    float med = sample[ns / 2u];
    float devs[2048];
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < ns; ++i) {
        float d = fabsf(sample[i] - med);
        devs[i] = d;
        sum_sq += (double)d * (double)d;
    }
    qsort(devs, ns, sizeof(float), skv_cmp_f32);
    float mad_scale = devs[ns / 2u] * 1.4826f;
    float rms_scale = (float)sqrt(sum_sq / (double)ns);
    float scale = (mad_scale > 1e-3f) ? mad_scale : ((rms_scale > 1e-3f) ? rms_scale : 0.25f);

    *out_med = med;
    *out_scale = scale;
}

/* =========================================================================
 * 4. Configuration & O(1) Budget Planner
 * ========================================================================= */

void q4_skv_config_default(q4_skv_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->max_salient_tokens = Q4_SKV_DEFAULT_BUDGET_TOKS;
    cfg->sink_tokens        = Q4_SKV_DEFAULT_SINK_TOKS;
    cfg->recent_tokens      = Q4_SKV_DEFAULT_RECENT_TOKS;
    cfg->max_spans          = Q4_SKV_DEFAULT_MAX_SPANS;
    cfg->macro_window_toks  = Q4_SKV_DEFAULT_MACRO_WIN;
    cfg->micro_window_toks  = Q4_SKV_DEFAULT_MICRO_WIN;
    cfg->max_span_toks      = Q4_SKV_DEFAULT_MAX_SPAN_TOKS;
    cfg->max_merge_toks     = Q4_SKV_DEFAULT_MAX_MERGE_TOKS;
    cfg->merge_gap_toks     = Q4_SKV_DEFAULT_MERGE_GAP_TOKS;
    cfg->min_symbol_bytes   = 3u;
    cfg->diff_flank_bytes   = 1024u;
    cfg->gdn_weight         = 3.5f;
    cfg->qsa_weight         = 2.0f;
    cfg->entropy_weight     = 1.5f;
    cfg->auto_noise_gate    = true;
    q4_skv_noise_cfg_default(&cfg->noise_cfg);
}

void q4_skv_config_for_ram_tier(q4_skv_config_t *cfg,
                                uint32_t total_ram_mb,
                                uint32_t *out_compact_threshold_toks) {
    q4_skv_config_default(cfg);
    uint32_t thresh = 4096u;
    if (total_ram_mb < 10000u) {
        /* 8 GB tier: aggressive O(1) <= 18.77 MiB compaction past 4k */
        thresh = 4096u;
    } else if (total_ram_mb < 14500u) {
        /* 12 GB tier: engage O(1) compaction past 8k */
        thresh = 8192u;
    } else {
        /* 16 GB+ tier: Regime-3 noise gate always on, compact opt-in past 32k */
        thresh = 32768u;
    }
    if (out_compact_threshold_toks) {
        *out_compact_threshold_toks = thresh;
    }
}

static bool skv_validate_config(const q4_skv_config_t *cfg) {
    if (!cfg) return false;
    if (cfg->max_salient_tokens < 16u || cfg->max_salient_tokens > 65536u) return false;
    if (cfg->max_spans == 0u || cfg->max_spans > Q4_SKV_MAX_SPANS) return false;
    if (cfg->macro_window_toks == 0u || cfg->macro_window_toks > 512u) return false;
    if (cfg->micro_window_toks == 0u || cfg->micro_window_toks > cfg->macro_window_toks) return false;
    if (cfg->max_span_toks == 0u || cfg->max_span_toks > cfg->max_salient_tokens) return false;
    if (cfg->max_merge_toks < cfg->max_span_toks) return false;
    if (cfg->min_symbol_bytes < 1u || cfg->min_symbol_bytes > 32u) return false;
    if (!isfinite(cfg->gdn_weight) || cfg->gdn_weight < 0.0f) return false;
    if (!isfinite(cfg->qsa_weight) || cfg->qsa_weight < 0.0f) return false;
    if (!isfinite(cfg->entropy_weight) || cfg->entropy_weight < 0.0f) return false;
    return true;
}

void q4_skv_budget_cfg_qwen4_default(q4_skv_budget_cfg_t *cfg, uint32_t context_len_toks) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_qsa_layers        = Q4_SKV_QSA_LAYERS_DEFAULT;
    cfg->kv_heads            = Q4_SKV_KV_HEADS_DEFAULT;
    cfg->head_dim            = Q4_SKV_HEAD_DIM_DEFAULT;
    cfg->salient_budget_toks = Q4_SKV_DEFAULT_BUDGET_TOKS;
    cfg->fp16_sidecar_toks   = Q4_SKV_DEFAULT_SIDECAR_TOKS;
    cfg->metadata_bytes      = Q4_SKV_DEFAULT_METADATA_BYTES;
    cfg->context_len_toks    = context_len_toks;
}

int q4_skv_plan_budget(const q4_skv_budget_cfg_t *cfg, q4_skv_budget_plan_t *out_plan) {
    if (!cfg || !out_plan) return -1;
    memset(out_plan, 0, sizeof(*out_plan));

    if (cfg->n_qsa_layers == 0u || cfg->n_qsa_layers > 128u) return -1;
    if (cfg->kv_heads == 0u || cfg->kv_heads > 64u) return -1;
    if (cfg->head_dim == 0u || cfg->head_dim > 1024u || (cfg->head_dim % Q4_SKV_GROUP_SIZE) != 0u) {
        return -1;
    }
    if (cfg->salient_budget_toks == 0u || cfg->context_len_toks == 0u) return -1;
    if (cfg->metadata_bytes < Q4_SKV_BLOOM_BYTES) return -1;

    /* Exact Harmony K8V4_G64 stride (matching include/q4_allotrope_kv.h):
     *   K = INT8 (1 B/elem), V = INT4 packed (0.5 B/elem),
     *   Scales = FP16 per 64-elem group for K + FP16 per 64-elem group for V (4 B/group). */
    const uint64_t elems_per_tok_layer = (uint64_t)cfg->kv_heads * (uint64_t)cfg->head_dim;
    const uint64_t groups_per_tok_layer = elems_per_tok_layer / (uint64_t)Q4_SKV_GROUP_SIZE;
    const uint64_t k8v4_bpt_layer = elems_per_tok_layer + (elems_per_tok_layer / 2ULL) +
                                    (groups_per_tok_layer * 4ULL);
    const uint64_t fp16_bpt_layer = elems_per_tok_layer * 4ULL; /* K+V in FP16 */

    uint64_t k8v4_per_tok = 0ULL;
    uint64_t fp16_per_tok = 0ULL;
    uint64_t k8v4_backing = 0ULL;
    uint64_t fp16_sidecar = 0ULL;
    if (!skv_mul_u64((uint64_t)cfg->n_qsa_layers, k8v4_bpt_layer, &k8v4_per_tok)) return -1;
    if (!skv_mul_u64((uint64_t)cfg->n_qsa_layers, fp16_bpt_layer, &fp16_per_tok)) return -1;
    if (!skv_mul_u64((uint64_t)cfg->salient_budget_toks, k8v4_per_tok, &k8v4_backing)) return -1;
    if (!skv_mul_u64((uint64_t)cfg->fp16_sidecar_toks, fp16_per_tok, &fp16_sidecar)) return -1;

    /* QSA R=4 BF16 indexer: 0 B when salient_budget_toks <= 2051 (dense bypass!),
     * otherwise ceil(toks / 4) * 256 B/block * n_qsa_layers. */
    const bool dense_bypass = (cfg->salient_budget_toks <= Q4_SKV_DENSE_BYPASS_MAX_TOKS);
    uint64_t r4_idx_bytes = 0ULL;
    if (!dense_bypass) {
        uint64_t n_blks = ((uint64_t)cfg->salient_budget_toks + 3ULL) / 4ULL;
        uint64_t per_l = 0ULL;
        if (!skv_mul_u64(n_blks, 256ULL, &per_l)) return -1;
        if (!skv_mul_u64(per_l, (uint64_t)cfg->n_qsa_layers, &r4_idx_bytes)) return -1;
    }

    uint64_t total_o1 = 0ULL;
    if (!skv_add_u64(k8v4_backing, fp16_sidecar, &total_o1)) return -1;
    if (!skv_add_u64(total_o1, r4_idx_bytes, &total_o1)) return -1;
    if (!skv_add_u64(total_o1, (uint64_t)cfg->metadata_bytes, &total_o1)) return -1;

    uint64_t full_fp16 = 0ULL;
    if (!skv_mul_u64((uint64_t)cfg->context_len_toks, fp16_per_tok, &full_fp16)) return -1;

    uint64_t full_r4_idx = 0ULL;
    if (cfg->context_len_toks > Q4_SKV_DENSE_BYPASS_MAX_TOKS) {
        uint64_t n_blks = ((uint64_t)cfg->context_len_toks + 3ULL) / 4ULL;
        uint64_t per_l = 0ULL;
        if (!skv_mul_u64(n_blks, 256ULL, &per_l)) return -1;
        if (!skv_mul_u64(per_l, (uint64_t)cfg->n_qsa_layers, &full_r4_idx)) return -1;
    }
    uint64_t full_plus_idx = 0ULL;
    if (!skv_add_u64(full_fp16, full_r4_idx, &full_plus_idx)) return -1;

    out_plan->n_qsa_layers                 = cfg->n_qsa_layers;
    out_plan->kv_heads                     = cfg->kv_heads;
    out_plan->head_dim                     = cfg->head_dim;
    out_plan->salient_budget_toks          = cfg->salient_budget_toks;
    out_plan->fp16_sidecar_toks            = cfg->fp16_sidecar_toks;
    out_plan->context_len_toks             = cfg->context_len_toks;
    out_plan->k8v4_bytes_per_tok_layer     = (uint32_t)k8v4_bpt_layer;
    out_plan->fp16_bytes_per_tok_layer     = (uint32_t)fp16_bpt_layer;
    out_plan->k8v4_backing_bytes           = k8v4_backing;
    out_plan->allotrope_fp16_sidecar_bytes = fp16_sidecar;
    out_plan->r4_indexer_bytes             = r4_idx_bytes;
    out_plan->metadata_bytes               = (uint64_t)cfg->metadata_bytes;
    out_plan->bloom_bytes                  = (uint64_t)Q4_SKV_BLOOM_BYTES;
    out_plan->total_o1_qsa_kv_bytes        = total_o1;
    out_plan->total_o1_qsa_kv_mib          = (double)total_o1 / (1024.0 * 1024.0);
    out_plan->full_fp16_qsa_kv_bytes       = full_fp16;
    out_plan->full_fp16_plus_idx_bytes     = full_plus_idx;
    out_plan->full_fp16_qsa_kv_gib         = (double)full_fp16 / (1024.0 * 1024.0 * 1024.0);
    out_plan->compression_ratio_vs_fp16    = (total_o1 > 0ULL) ? ((double)full_fp16 / (double)total_o1) : 0.0;
    out_plan->ufs_kv_decode_bytes_per_step = dense_bypass ? 0ULL : (r4_idx_bytes / 16ULL);
    out_plan->dense_bypass_active          = dense_bypass;
    out_plan->fits_8gb_32mib_cap           = (total_o1 <= Q4_SKV_8GB_KV_CAP_BYTES);
    return 0;
}

/* =========================================================================
 * 5. Pure-Forward Window-Integral Salient Span Selector
 * ========================================================================= */

typedef struct skv_peak_cand {
    uint32_t tok_idx;
    float    peak_score;
    float    gdn_val;
} skv_peak_cand_t;

static int skv_cmp_peak_desc(const void *a, const void *b) {
    const skv_peak_cand_t *pa = (const skv_peak_cand_t *)a;
    const skv_peak_cand_t *pb = (const skv_peak_cand_t *)b;
    if (pb->peak_score > pa->peak_score) return 1;
    if (pb->peak_score < pa->peak_score) return -1;
    return (pa->tok_idx > pb->tok_idx) - (pa->tok_idx < pb->tok_idx);
}

static int skv_cmp_span_score_desc(const void *a, const void *b) {
    const q4_skv_span_t *sa = (const q4_skv_span_t *)a;
    const q4_skv_span_t *sb = (const q4_skv_span_t *)b;
    if (sb->score > sa->score) return 1;
    if (sb->score < sa->score) return -1;
    return (sa->tok_start > sb->tok_start) - (sa->tok_start < sb->tok_start);
}

static int skv_cmp_span_pos_asc(const void *a, const void *b) {
    const q4_skv_span_t *sa = (const q4_skv_span_t *)a;
    const q4_skv_span_t *sb = (const q4_skv_span_t *)b;
    return (sa->tok_start > sb->tok_start) - (sa->tok_start < sb->tok_start);
}

/* Expand token range [lo, hi) outward to enclosing line / clause / code block
 * without crossing SHED_NOISE tokens or exceeding max_span_toks. */
static void skv_expand_span_boundaries(const char *text,
                                       const q4_skv_token_span_t *tokens,
                                       const uint8_t *is_noise,
                                       uint32_t mid_lo,
                                       uint32_t mid_hi,
                                       uint32_t center,
                                       uint32_t max_span_toks,
                                       uint32_t *out_start,
                                       uint32_t *out_end) {
    uint32_t s = center;
    uint32_t e = center + 1u;
    const uint32_t half_left = max_span_toks / 2u;
    const uint32_t half_right = max_span_toks - half_left;

    /* Expand left across up to 2 line breaks (keeps def/if + return together) */
    uint32_t nl_left = 0u;
    while (s > mid_lo && (center - s) < half_left) {
        if (is_noise[s - 1u]) break;
        /* Count newlines between token s-1 and token s */
        uint32_t b0 = tokens[s - 1u].byte_end;
        uint32_t b1 = tokens[s].byte_start;
        uint32_t nls = 0u;
        for (uint32_t k = b0; k < b1; ++k) {
            if (text[k] == '\n') nls++;
        }
        if (nls >= 2u) break; /* Paragraph break */
        if (nls == 1u) {
            nl_left++;
            if (nl_left > 2u) break;
        }
        s--;
    }

    /* Expand right across up to 2 line breaks */
    uint32_t nl_right = 0u;
    while (e < mid_hi && (e - center) < half_right) {
        if (is_noise[e]) break;
        uint32_t b0 = tokens[e - 1u].byte_end;
        uint32_t b1 = tokens[e].byte_start;
        uint32_t nls = 0u;
        for (uint32_t k = b0; k < b1; ++k) {
            if (text[k] == '\n') nls++;
        }
        if (nls >= 2u) break;
        if (nls == 1u) {
            nl_right++;
            if (nl_right > 2u) break;
        }
        e++;
    }

    /* Trim if expanded length exceeds max_span_toks */
    while ((e - s) > max_span_toks) {
        if ((center - s) > (e - 1u - center)) s++;
        else e--;
    }

    *out_start = s;
    *out_end = e;
}

/* Internal core selector shared by standalone q4_skv_select_spans and engine ingest/diff.
 * When ext_freq_sketch != NULL, uses it for global rarity instead of local-only frequencies. */
static int skv_select_spans_core(const char *text,
                                 size_t text_len,
                                 const q4_skv_token_span_t *tokens_in,
                                 uint32_t n_tokens_in,
                                 const q4_skv_signals_t *signals,
                                 const q4_skv_config_t *cfg,
                                 const uint16_t *ext_freq_sketch,
                                 uint32_t ext_total_non_noise,
                                 bool include_sink_recent,
                                 uint16_t *out_freq_sketch,
                                 q4_skv_selection_t *out_sel) {
    if (!out_sel || !skv_validate_config(cfg)) return -1;
    memset(out_sel, 0, sizeof(*out_sel));
    q4_skv_bloom_init(&out_sel->evicted_bloom);

    if (text_len > (size_t)Q4_SKV_MAX_DOC_BYTES) return -1;
    if (text_len > 0u && !text) return -1;
    if (text_len == 0u) return 0;

    /* Step 1: Resolve Regime-3 noise bitmask */
    uint8_t *own_mask = NULL;
    const uint8_t *shed_mask = NULL;
    uint32_t noise_chunk = cfg->noise_cfg.chunk_bytes;

    if (signals && signals->noise_shed_mask && signals->noise_chunk_bytes >= Q4_SKV_NOISE_CHUNK_MIN) {
        shed_mask = signals->noise_shed_mask;
        noise_chunk = signals->noise_chunk_bytes;
    } else if (cfg->auto_noise_gate) {
        size_t mbytes = q4_skv_noise_mask_bytes(text_len, cfg->noise_cfg.chunk_bytes);
        own_mask = (uint8_t *)calloc(mbytes ? mbytes : 1u, 1u);
        if (!own_mask) return -1;
        if (q4_skv_noise_gate_scan((const uint8_t *)text, text_len, &cfg->noise_cfg,
                                   own_mask, mbytes, &out_sel->noise_stats) != 0) {
            free(own_mask);
            return -1;
        }
        shed_mask = own_mask;
        noise_chunk = cfg->noise_cfg.chunk_bytes;
    }

    /* Step 2: Resolve token spans */
    q4_skv_token_span_t *own_tokens = NULL;
    const q4_skv_token_span_t *tokens = tokens_in;
    uint32_t n_tokens = n_tokens_in;

    if (!tokens) {
        if (q4_skv_tokenize_utf8(text, text_len, NULL, 0u, &n_tokens) != 0) {
            free(own_mask);
            return -1;
        }
        if (n_tokens == 0u) {
            free(own_mask);
            return 0;
        }
        own_tokens = (q4_skv_token_span_t *)malloc((size_t)n_tokens * sizeof(q4_skv_token_span_t));
        if (!own_tokens) {
            free(own_mask);
            return -1;
        }
        uint32_t actual = 0u;
        (void)q4_skv_tokenize_utf8(text, text_len, own_tokens, n_tokens, &actual);
        n_tokens = actual;
        tokens = own_tokens;
    } else {
        if (n_tokens == 0u || n_tokens > Q4_SKV_MAX_TOKENS) {
            free(own_mask);
            return (n_tokens == 0u) ? 0 : -1;
        }
        for (uint32_t t = 0u; t < n_tokens; ++t) {
            if (tokens[t].byte_start > tokens[t].byte_end ||
                (size_t)tokens[t].byte_end > text_len) {
                free(own_mask);
                return -1;
            }
        }
    }

    if (signals && (signals->gdn_delta_l2 || signals->qsa_attn_score || signals->tok_entropy) &&
        signals->n_tokens < n_tokens) {
        free(own_tokens);
        free(own_mask);
        return -1;
    }

    out_sel->total_doc_tokens = n_tokens;

    /* Allocate ephemeral per-token arrays */
    uint8_t *is_noise   = (uint8_t *)calloc((size_t)n_tokens, sizeof(uint8_t));
    uint8_t *is_anchor  = (uint8_t *)calloc((size_t)n_tokens, sizeof(uint8_t));
    uint8_t *is_kept    = (uint8_t *)calloc((size_t)n_tokens, sizeof(uint8_t));
    float   *tok_score  = (float *)calloc((size_t)n_tokens, sizeof(float));
    double  *pref_score = (double *)malloc(((size_t)n_tokens + 1u) * sizeof(double));
    uint16_t *local_freq = (uint16_t *)calloc(SKV_FREQ_SKETCH_SIZE, sizeof(uint16_t));
    if (!is_noise || !is_anchor || !is_kept || !tok_score || !pref_score || !local_freq) {
        free(is_noise);
        free(is_anchor);
        free(is_kept);
        free(tok_score);
        free(pref_score);
        free(local_freq);
        free(own_tokens);
        free(own_mask);
        return -1;
    }

    /* Step 3: Noise tagging & frequency sketch build */
    uint32_t non_noise_toks = 0u;
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        if (shed_mask) {
            uint32_t mid_b = tokens[t].byte_start + (tokens[t].byte_end - tokens[t].byte_start) / 2u;
            uint32_t cidx = mid_b / noise_chunk;
            if (q4_skv_chunk_is_shed(shed_mask, cidx)) {
                is_noise[t] = 1u;
                continue;
            }
        }
        non_noise_toks++;
        char norm[Q4_SKV_MAX_SYMBOL_NORM_LEN + 1u];
        size_t tlen = (size_t)(tokens[t].byte_end - tokens[t].byte_start);
        size_t nlen = q4_skv_normalize_symbol(text + tokens[t].byte_start, tlen, norm, sizeof(norm));
        if (nlen >= 2u) {
            uint64_t h = q4_skv_siphash24((const uint8_t *)norm, nlen, SKV_SIP_DIR_K0, SKV_SIP_DIR_K1);
            uint32_t bkt = (uint32_t)(h & SKV_FREQ_SKETCH_MASK);
            if (local_freq[bkt] < UINT16_MAX) local_freq[bkt]++;
        }
    }

    if (out_freq_sketch) {
        memcpy(out_freq_sketch, local_freq, SKV_FREQ_SKETCH_SIZE * sizeof(uint16_t));
    }

    const uint16_t *freq_ref = ext_freq_sketch ? ext_freq_sketch : local_freq;
    const float denom_toks = (float)((ext_total_non_noise > 0u) ? ext_total_non_noise :
                                     ((non_noise_toks > 0u) ? non_noise_toks : 1u));

    /* Step 4: Robust baseline for optional GDN / QSA / Entropy intrinsic signals */
    float gdn_med = 0.0f, gdn_scale = 1.0f;
    float qsa_med = 0.0f, qsa_scale = 1.0f;
    float ent_med = 0.0f, ent_scale = 1.0f;
    if (signals && signals->gdn_delta_l2) {
        skv_robust_baseline(signals->gdn_delta_l2, is_noise, n_tokens, &gdn_med, &gdn_scale);
    }
    if (signals && signals->qsa_attn_score) {
        skv_robust_baseline(signals->qsa_attn_score, is_noise, n_tokens, &qsa_med, &qsa_scale);
    }
    if (signals && signals->tok_entropy) {
        skv_robust_baseline(signals->tok_entropy, is_noise, n_tokens, &ent_med, &ent_scale);
    }

    /* Step 5: Per-token pure-forward salience score */
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        if (is_noise[t]) {
            tok_score[t] = 0.0f;
            continue;
        }
        const char *raw = text + tokens[t].byte_start;
        const size_t raw_len = (size_t)(tokens[t].byte_end - tokens[t].byte_start);
        char norm[Q4_SKV_MAX_SYMBOL_NORM_LEN + 1u];
        size_t nlen = q4_skv_normalize_symbol(raw, raw_len, norm, sizeof(norm));

        bool anchor = false;
        float sc = skv_token_structural_score(raw, raw_len, norm, nlen, &anchor);

        /* Document-level self-information / rarity */
        if (skv_is_valid_symbol_norm(norm, nlen, cfg->min_symbol_bytes)) {
            uint64_t h = q4_skv_siphash24((const uint8_t *)norm, nlen, SKV_SIP_DIR_K0, SKV_SIP_DIR_K1);
            uint32_t f = (uint32_t)freq_ref[h & SKV_FREQ_SKETCH_MASK];
            if (f == 0u) f = 1u;
            if (f <= 4u) {
                float idf = log2f((denom_toks + 4.0f) / (float)f);
                if (idf > 10.0f) idf = 10.0f;
                sc += 0.65f * idf;
                if (f <= 2u && denom_toks >= 64.0f) anchor = true;
            } else if (f <= 12u) {
                sc += 0.35f;
            }
        }

        /* Free GDN value-prediction residual ||delta_t||_2 excess */
        if (signals && signals->gdn_delta_l2) {
            float gv = skv_sanitize_nonneg_f32(signals->gdn_delta_l2[t]);
            float gz = (gv - gdn_med) / gdn_scale;
            if (gz > 0.5f) {
                if (gz > 20.0f) gz = 20.0f;
                sc += cfg->gdn_weight * gz;
                if (gz >= 3.0f) anchor = true;
            }
        }

        /* Optional QSA attention-sink / indexer mass excess */
        if (signals && signals->qsa_attn_score) {
            float qv = skv_sanitize_nonneg_f32(signals->qsa_attn_score[t]);
            float qz = (qv - qsa_med) / qsa_scale;
            if (qz > 0.5f) {
                if (qz > 15.0f) qz = 15.0f;
                sc += cfg->qsa_weight * qz;
                if (qz >= 3.0f) anchor = true;
            }
        }

        /* Optional token entropy / surprisal excess */
        if (signals && signals->tok_entropy) {
            float ev = skv_sanitize_nonneg_f32(signals->tok_entropy[t]);
            float ez = (ev - ent_med) / ent_scale;
            if (ez > 0.5f) {
                if (ez > 15.0f) ez = 15.0f;
                sc += cfg->entropy_weight * ez;
            }
        }

        tok_score[t] = sc;
        is_anchor[t] = anchor ? 1u : 0u;
    }

    /* Step 6: Pin sink prefix and recent suffix (when full-document selection) */
    uint32_t budget = cfg->max_salient_tokens;
    uint32_t sink_start = 0u;
    uint32_t sink_end = 0u;
    uint32_t recent_start = n_tokens;
    uint32_t recent_end = n_tokens;

    if (include_sink_recent) {
        if (non_noise_toks <= budget) {
            /* Count exact contiguous non-noise islands first. Only take the zero-eviction
             * shortcut when all islands fit inside max_spans + 2; otherwise fall through
             * to ranked selection + Bloom/spill eviction so zero clean tokens vanish silently! */
            uint32_t n_islands = 0u;
            uint32_t scan_t = 0u;
            while (scan_t < n_tokens) {
                while (scan_t < n_tokens && is_noise[scan_t]) scan_t++;
                if (scan_t >= n_tokens) break;
                n_islands++;
                while (scan_t < n_tokens && !is_noise[scan_t]) scan_t++;
            }

            if (n_islands <= cfg->max_spans + 2u) {
                uint32_t s_cnt = 0u;
                uint32_t t = 0u;
                uint32_t kept_total = 0u;
                while (t < n_tokens && s_cnt < cfg->max_spans + 2u) {
                    while (t < n_tokens && is_noise[t]) t++;
                    if (t >= n_tokens) break;
                    uint32_t st = t;
                    float best_sc = 0.0f;
                    float best_gdn = 0.0f;
                    while (t < n_tokens && !is_noise[t]) {
                        if (tok_score[t] > best_sc) best_sc = tok_score[t];
                        if (signals && signals->gdn_delta_l2) {
                            float gv = skv_sanitize_nonneg_f32(signals->gdn_delta_l2[t]);
                            if (gv > best_gdn) best_gdn = gv;
                        }
                        is_kept[t] = 1u;
                        kept_total++;
                        t++;
                    }
                    q4_skv_span_t *sp = &out_sel->spans[s_cnt++];
                    sp->tok_start  = st;
                    sp->tok_end    = t;
                    sp->byte_start = tokens[st].byte_start;
                    sp->byte_end   = tokens[t - 1u].byte_end;
                    sp->score      = best_sc;
                    sp->gdn_peak   = best_gdn;
                    sp->kind       = (st == 0u) ? Q4_SKV_SPAN_SINK : Q4_SKV_SPAN_SALIENT;
                }
                out_sel->num_spans = s_cnt;
                out_sel->active_token_count = kept_total;
                out_sel->evicted_token_count = (non_noise_toks > kept_total)
                                             ? (non_noise_toks - kept_total) : 0u;

                free(is_noise);
                free(is_anchor);
                free(is_kept);
                free(tok_score);
                free(pref_score);
                free(local_freq);
                free(own_tokens);
                free(own_mask);
                return 0;
            }
        }

        uint32_t want_sink = cfg->sink_tokens;
        uint32_t want_recent = cfg->recent_tokens;
        if (want_sink + want_recent > budget) {
            want_sink = budget / 4u;
            want_recent = budget / 2u;
        }

        /* Collect up to want_sink contiguous non-noise prefix tokens (never swallow noise holes) */
        uint32_t got_sink = 0u;
        uint32_t t = 0u;
        while (t < n_tokens && is_noise[t]) t++;
        sink_start = t;
        sink_end = t;
        while (t < n_tokens && !is_noise[t] && got_sink < want_sink) {
            is_kept[t] = 1u;
            got_sink++;
            t++;
            sink_end = t;
        }

        /* Collect up to want_recent contiguous non-noise suffix tokens (never swallow noise holes) */
        uint32_t got_recent = 0u;
        uint32_t r = n_tokens;
        while (r > sink_end && is_noise[r - 1u]) r--;
        recent_end = r;
        recent_start = r;
        while (r > sink_end && !is_noise[r - 1u] && got_recent < want_recent) {
            r--;
            is_kept[r] = 1u;
            got_recent++;
            recent_start = r;
        }
    }

    const uint32_t mid_lo = sink_end;
    const uint32_t mid_hi = (recent_start >= sink_end) ? recent_start : sink_end;

    /* Step 7: O(L) Prefix-Sum Macro + Micro Window-Integral Peak Extractor */
    pref_score[0] = 0.0;
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        pref_score[t + 1u] = pref_score[t] + (double)tok_score[t];
    }

    const uint32_t w_macro = cfg->macro_window_toks;
    const uint32_t w_micro = cfg->micro_window_toks;
    const uint32_t half_ma = w_macro / 2u;
    const uint32_t half_mi = w_micro / 2u;

    /* Collect top local maxima in [mid_lo, mid_hi) via bounded candidate heap/array */
    skv_peak_cand_t cands[SKV_MAX_CANDIDATES];
    uint32_t n_cands = 0u;
    uint32_t min_idx = 0u;
    float min_sc = 0.0f;

    const uint32_t stride_peak = (w_micro >= 4u) ? (w_micro / 2u) : 1u;
    for (uint32_t t = mid_lo; t < mid_hi; ++t) {
        if (is_noise[t]) continue;
        /* Only test candidate positions that have non-trivial local salience */
        if (tok_score[t] < 1.5f && !is_anchor[t]) continue;

        uint32_t ma0 = (t > half_ma) ? (t - half_ma) : mid_lo;
        if (ma0 < mid_lo) ma0 = mid_lo;
        uint32_t ma1 = t + half_ma + 1u;
        if (ma1 > mid_hi) ma1 = mid_hi;

        uint32_t mi0 = (t > half_mi) ? (t - half_mi) : mid_lo;
        if (mi0 < mid_lo) mi0 = mid_lo;
        uint32_t mi1 = t + half_mi + 1u;
        if (mi1 > mid_hi) mi1 = mid_hi;

        float macro_int = (float)(pref_score[ma1] - pref_score[ma0]);
        float micro_int = (float)(pref_score[mi1] - pref_score[mi0]);
        float peak = macro_int + 1.5f * micro_int + 2.0f * tok_score[t];
        float gval = (signals && signals->gdn_delta_l2) ? skv_sanitize_nonneg_f32(signals->gdn_delta_l2[t]) : 0.0f;

        /* Lightweight local-peak check within +/- stride_peak */
        bool dominated = false;
        uint32_t lchk = (t > stride_peak) ? (t - stride_peak) : mid_lo;
        if (lchk < mid_lo) lchk = mid_lo;
        uint32_t rchk = t + stride_peak;
        if (rchk >= mid_hi) rchk = (mid_hi > 0u) ? (mid_hi - 1u) : 0u;
        for (uint32_t u = lchk; u <= rchk; ++u) {
            if (u == t || is_noise[u]) continue;
            if (tok_score[u] > tok_score[t] + 1.0f) {
                dominated = true;
                break;
            }
        }
        if (dominated) continue;

        if (n_cands < SKV_MAX_CANDIDATES) {
            cands[n_cands].tok_idx    = t;
            cands[n_cands].peak_score = peak;
            cands[n_cands].gdn_val    = gval;
            n_cands++;
            if (n_cands == SKV_MAX_CANDIDATES) {
                min_idx = 0u;
                min_sc = cands[0].peak_score;
                for (uint32_t k = 1u; k < n_cands; ++k) {
                    if (cands[k].peak_score < min_sc) {
                        min_sc = cands[k].peak_score;
                        min_idx = k;
                    }
                }
            }
        } else if (peak > min_sc) {
            cands[min_idx].tok_idx    = t;
            cands[min_idx].peak_score = peak;
            cands[min_idx].gdn_val    = gval;
            min_idx = 0u;
            min_sc = cands[0].peak_score;
            for (uint32_t k = 1u; k < n_cands; ++k) {
                if (cands[k].peak_score < min_sc) {
                    min_sc = cands[k].peak_score;
                    min_idx = k;
                }
            }
        }
    }

    if (n_cands > 1u) {
        qsort(cands, n_cands, sizeof(skv_peak_cand_t), skv_cmp_peak_desc);
    }

    /* Step 8: Non-Maximum Suppression + Clause/Block Boundary Expansion + Merging */
    q4_skv_span_t mid_spans[Q4_SKV_MAX_SPANS * 2u];
    uint32_t n_mid = 0u;
    const uint32_t nms_radius = (w_macro >= 8u) ? (w_macro / 2u) : 4u;

    for (uint32_t i = 0u; i < n_cands && n_mid < (cfg->max_spans * 2u); ++i) {
        uint32_t ctr = cands[i].tok_idx;
        bool suppressed = false;
        for (uint32_t j = 0u; j < n_mid; ++j) {
            uint32_t s0 = (mid_spans[j].tok_start > nms_radius)
                        ? (mid_spans[j].tok_start - nms_radius) : 0u;
            uint32_t s1 = mid_spans[j].tok_end + nms_radius;
            if (ctr >= s0 && ctr < s1) {
                suppressed = true;
                break;
            }
        }
        if (suppressed) continue;

        uint32_t es = 0u, ee = 0u;
        skv_expand_span_boundaries(text, tokens, is_noise, mid_lo, mid_hi,
                                   ctr, cfg->max_span_toks, &es, &ee);
        if (ee <= es) continue;

        float gpeak = cands[i].gdn_val;
        if (signals && signals->gdn_delta_l2) {
            for (uint32_t t = es; t < ee; ++t) {
                float gv = skv_sanitize_nonneg_f32(signals->gdn_delta_l2[t]);
                if (gv > gpeak) gpeak = gv;
            }
        }

        mid_spans[n_mid].tok_start  = es;
        mid_spans[n_mid].tok_end    = ee;
        mid_spans[n_mid].byte_start = tokens[es].byte_start;
        mid_spans[n_mid].byte_end   = tokens[ee - 1u].byte_end;
        mid_spans[n_mid].score      = cands[i].peak_score;
        mid_spans[n_mid].gdn_peak   = gpeak;
        mid_spans[n_mid].kind       = Q4_SKV_SPAN_SALIENT;
        n_mid++;
    }

    /* Sort by position and merge overlapping / near-adjacent spans */
    if (n_mid > 1u) {
        qsort(mid_spans, n_mid, sizeof(q4_skv_span_t), skv_cmp_span_pos_asc);
        uint32_t out_m = 0u;
        for (uint32_t i = 0u; i < n_mid; ++i) {
            if (out_m == 0u) {
                mid_spans[out_m++] = mid_spans[i];
                continue;
            }
            q4_skv_span_t *prev = &mid_spans[out_m - 1u];
            q4_skv_span_t *cur  = &mid_spans[i];
            bool overlaps = (cur->tok_start <= prev->tok_end);
            bool near_adj = (!overlaps) && ((cur->tok_start - prev->tok_end) <= cfg->merge_gap_toks);
            uint32_t merged_end = (cur->tok_end > prev->tok_end) ? cur->tok_end : prev->tok_end;
            uint32_t merged_len = merged_end - prev->tok_start;

            if (overlaps || (near_adj && merged_len <= cfg->max_merge_toks)) {
                /* Ensure no shed-noise token lies in the bridge */
                bool bridge_clean = true;
                for (uint32_t t = prev->tok_end; t < cur->tok_start; ++t) {
                    if (is_noise[t]) { bridge_clean = false; break; }
                }
                if (bridge_clean) {
                    prev->tok_end  = merged_end;
                    prev->byte_end = tokens[merged_end - 1u].byte_end;
                    if (cur->score > prev->score) prev->score = cur->score;
                    if (cur->gdn_peak > prev->gdn_peak) prev->gdn_peak = cur->gdn_peak;
                    continue;
                }
            }
            if (overlaps && cur->tok_start < prev->tok_end) {
                /* Strictly disjoint trim */
                cur->tok_start = prev->tok_end;
                if (cur->tok_start >= cur->tok_end) continue;
                cur->byte_start = tokens[cur->tok_start].byte_start;
            }
            mid_spans[out_m++] = *cur;
        }
        n_mid = out_m;
    }

    /* Step 9: Rank middle spans by score and enforce strict O(1) active token budget */
    if (n_mid > 1u) {
        qsort(mid_spans, n_mid, sizeof(q4_skv_span_t), skv_cmp_span_score_desc);
    }

    uint32_t used_tokens = 0u;
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        if (is_kept[t]) used_tokens++;
    }

    q4_skv_span_t kept_spans[Q4_SKV_MAX_SPANS + 2u];
    uint32_t n_kept_spans = 0u;

    if (include_sink_recent && sink_end > sink_start) {
        kept_spans[n_kept_spans].tok_start  = sink_start;
        kept_spans[n_kept_spans].tok_end    = sink_end;
        kept_spans[n_kept_spans].byte_start = tokens[sink_start].byte_start;
        kept_spans[n_kept_spans].byte_end   = tokens[sink_end - 1u].byte_end;
        kept_spans[n_kept_spans].score      = 1e6f;
        kept_spans[n_kept_spans].gdn_peak   = 0.0f;
        kept_spans[n_kept_spans].kind       = Q4_SKV_SPAN_SINK;
        n_kept_spans++;
    }

    uint32_t accepted_mid = 0u;
    for (uint32_t i = 0u; i < n_mid && accepted_mid < cfg->max_spans; ++i) {
        uint32_t span_len = 0u;
        for (uint32_t t = mid_spans[i].tok_start; t < mid_spans[i].tok_end; ++t) {
            if (!is_noise[t] && !is_kept[t]) span_len++;
        }
        if (span_len == 0u) continue;
        if (used_tokens + span_len > budget) {
            /* If we have meaningful remaining headroom (>= 8 tok), keep truncated prefix */
            if (budget > used_tokens && (budget - used_tokens) >= 8u) {
                uint32_t rem = budget - used_tokens;
                uint32_t new_end = mid_spans[i].tok_start;
                uint32_t added = 0u;
                while (new_end < mid_spans[i].tok_end && added < rem) {
                    if (!is_noise[new_end] && !is_kept[new_end]) added++;
                    new_end++;
                }
                if (added > 0u) {
                    mid_spans[i].tok_end = new_end;
                    mid_spans[i].byte_end = tokens[new_end - 1u].byte_end;
                    span_len = added;
                } else {
                    continue;
                }
            } else {
                continue;
            }
        }
        for (uint32_t t = mid_spans[i].tok_start; t < mid_spans[i].tok_end; ++t) {
            if (!is_noise[t]) is_kept[t] = 1u;
        }
        used_tokens += span_len;
        kept_spans[n_kept_spans++] = mid_spans[i];
        accepted_mid++;
    }

    if (include_sink_recent && recent_end > recent_start) {
        kept_spans[n_kept_spans].tok_start  = recent_start;
        kept_spans[n_kept_spans].tok_end    = recent_end;
        kept_spans[n_kept_spans].byte_start = tokens[recent_start].byte_start;
        kept_spans[n_kept_spans].byte_end   = tokens[recent_end - 1u].byte_end;
        kept_spans[n_kept_spans].score      = 1e6f;
        kept_spans[n_kept_spans].gdn_peak   = 0.0f;
        kept_spans[n_kept_spans].kind       = Q4_SKV_SPAN_RECENT;
        n_kept_spans++;
    }

    if (n_kept_spans > 1u) {
        qsort(kept_spans, n_kept_spans, sizeof(q4_skv_span_t), skv_cmp_span_pos_asc);
    }

    memcpy(out_sel->spans, kept_spans, (size_t)n_kept_spans * sizeof(q4_skv_span_t));
    out_sel->num_spans = n_kept_spans;
    out_sel->active_token_count = used_tokens;
    out_sel->evicted_token_count = (non_noise_toks > used_tokens) ? (non_noise_toks - used_tokens) : 0u;

    /* Step 10: Populate 144 B Whole-Symbol Bloom & Evicted Spill Directory
     * Only index evicted salient/rare whole symbols (never high-frequency boilerplate
     * and never noise chunks), preventing RULER-style false escalations! */
    for (uint32_t t = 0u; t < n_tokens; ++t) {
        if (is_noise[t] || is_kept[t]) continue;

        const char *raw = text + tokens[t].byte_start;
        const size_t raw_len = (size_t)(tokens[t].byte_end - tokens[t].byte_start);
        char norm[Q4_SKV_MAX_SYMBOL_NORM_LEN + 1u];
        size_t nlen = q4_skv_normalize_symbol(raw, raw_len, norm, sizeof(norm));
        if (!skv_is_valid_symbol_norm(norm, nlen, cfg->min_symbol_bytes)) continue;

        uint64_t sym_hash = q4_skv_siphash24((const uint8_t *)norm, nlen, SKV_SIP_DIR_K0, SKV_SIP_DIR_K1);
        uint32_t freq = (uint32_t)freq_ref[sym_hash & SKV_FREQ_SKETCH_MASK];

        /* Evicted symbol qualifies iff it is rare (freq <= 6) OR an explicit anchor with modest freq */
        bool qualifies = (freq <= 6u) || (is_anchor[t] && freq <= 12u);
        if (!qualifies) continue;

        /* Deduplicate already-recorded symbol hash in spill directory */
        bool dup = false;
        for (uint32_t d = 0u; d < out_sel->spill_dir_count; ++d) {
            if (out_sel->spill_dir[d].symbol_hash == sym_hash) {
                dup = true;
                break;
            }
        }
        if (dup) continue;

        q4_skv_bloom_insert_raw(&out_sel->evicted_bloom, (const uint8_t *)norm, nlen);

        /* Record enclosing passage [p_bstart, p_bend) (~16 tokens) for <1 ms targeted fetch */
        uint32_t p_t0 = (t > 8u) ? (t - 8u) : 0u;
        uint32_t p_t1 = (t + 9u < n_tokens) ? (t + 9u) : n_tokens;
        while (p_t0 < t && is_noise[p_t0]) p_t0++;
        while (p_t1 > t + 1u && is_noise[p_t1 - 1u]) p_t1--;

        if (out_sel->spill_dir_count < Q4_SKV_MAX_SPILL_ENTRIES) {
            q4_skv_spill_entry_t *ent = &out_sel->spill_dir[out_sel->spill_dir_count++];
            ent->symbol_hash = sym_hash;
            ent->byte_start  = tokens[p_t0].byte_start;
            ent->byte_end    = tokens[p_t1 - 1u].byte_end;
            ent->tok_start   = p_t0;
            ent->tok_end     = p_t1;
            ent->salience    = tok_score[t];
        } else {
            out_sel->spill_dir_overflowed = true;
        }
    }

    free(is_noise);
    free(is_anchor);
    free(is_kept);
    free(tok_score);
    free(pref_score);
    free(local_freq);
    free(own_tokens);
    free(own_mask);
    return 0;
}

int q4_skv_select_spans(const char *text,
                        size_t text_len,
                        const q4_skv_token_span_t *tokens,
                        uint32_t n_tokens,
                        const q4_skv_signals_t *signals,
                        const q4_skv_config_t *cfg_in,
                        q4_skv_selection_t *out_sel) {
    q4_skv_config_t cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        q4_skv_config_default(&cfg);
    }
    return skv_select_spans_core(text, text_len, tokens, n_tokens, signals,
                                 &cfg, NULL, 0u, true, NULL, out_sel);
}

/* =========================================================================
 * 6. Thread-Safe Stateful Engine, Block Index, Incremental O(delta) Diff
 * ========================================================================= */

typedef struct skv_block_entry {
    uint32_t byte_start;
    uint32_t byte_len;
    uint32_t tok_start;
    uint32_t tok_count;
    uint8_t  is_noise;
} skv_block_entry_t;

struct q4_skv_engine {
    pthread_rwlock_t     rwlock;
    q4_skv_config_t      cfg;

    /* Backing UTF-8 document copy (enables O(delta) diff + <1 ms slice reads) */
    char                *doc_buf;
    size_t               doc_len;
    size_t               doc_cap;

    /* Compact ~512 B block index (~16 KiB for 512 KiB doc) for O(log B) diff lookup */
    skv_block_entry_t   *blocks;
    uint32_t             num_blocks;
    uint32_t             cap_blocks;

    /* Global 8 KiB frequency sketch for O(delta) diff global-rarity parity */
    uint16_t             freq_sketch[SKV_FREQ_SKETCH_SIZE];
    uint32_t             doc_tokens;
    uint32_t             non_noise_tokens;

    /* Active O(1) register spans & open-addressing active-symbol hash set */
    q4_skv_span_t        spans[Q4_SKV_MAX_SPANS + 2u];
    uint32_t             num_spans;
    uint32_t             active_tokens;
    uint64_t             active_sym_set[SKV_ACTIVE_SET_SIZE]; /* 0 = empty */

    /* Decoupled 144 B Whole-Symbol Bloom + Spill Directory */
    q4_skv_bloom_t       bloom;
    q4_skv_spill_entry_t spill_dir[Q4_SKV_MAX_SPILL_ENTRIES];
    uint32_t             spill_dir_count;
    bool                 spill_dir_overflowed;
    float                noise_shed_ratio;

    /* Telemetry (atomic counters for race-free concurrent read-lock queries!) */
    uint64_t             ingests;
    uint64_t             diffs_applied;
    _Atomic uint64_t     spill_queries;
    _Atomic uint64_t     route_fast_o1_count;
    _Atomic uint64_t     route_targeted_fetch_count;
    _Atomic uint64_t     route_global_escalate_count;
};

static void skv_active_set_clear(q4_skv_engine_t *eng) {
    memset(eng->active_sym_set, 0, sizeof(eng->active_sym_set));
}

static void skv_active_set_insert(q4_skv_engine_t *eng, uint64_t h) {
    if (h == 0ULL) h = 1ULL;
    uint32_t slot = (uint32_t)(h & SKV_ACTIVE_SET_MASK);
    for (uint32_t p = 0u; p < SKV_ACTIVE_SET_SIZE; ++p) {
        uint32_t idx = (slot + p) & SKV_ACTIVE_SET_MASK;
        if (eng->active_sym_set[idx] == h || eng->active_sym_set[idx] == 0ULL) {
            eng->active_sym_set[idx] = h;
            return;
        }
    }
}

static bool skv_active_set_contains(const q4_skv_engine_t *eng, uint64_t h) {
    if (h == 0ULL) h = 1ULL;
    uint32_t slot = (uint32_t)(h & SKV_ACTIVE_SET_MASK);
    for (uint32_t p = 0u; p < SKV_ACTIVE_SET_SIZE; ++p) {
        uint32_t idx = (slot + p) & SKV_ACTIVE_SET_MASK;
        uint64_t cur = eng->active_sym_set[idx];
        if (cur == h) return true;
        if (cur == 0ULL) return false;
    }
    return false;
}

/* Rebuild active whole-symbol set strictly from the O(1) kept spans (exact, no 256-tok cap). */
static void skv_rebuild_active_symbol_set(q4_skv_engine_t *eng) {
    skv_active_set_clear(eng);
    if (!eng->doc_buf || eng->doc_len == 0u) return;

    q4_skv_token_span_t *span_toks = NULL;
    uint32_t span_toks_cap = 0u;

    for (uint32_t s = 0u; s < eng->num_spans; ++s) {
        uint32_t bs = eng->spans[s].byte_start;
        uint32_t be = eng->spans[s].byte_end;
        if (bs >= be || (size_t)be > eng->doc_len) continue;

        size_t slen = (size_t)(be - bs);
        uint32_t ntok = 0u;
        if (q4_skv_tokenize_utf8(eng->doc_buf + bs, slen, NULL, 0u, &ntok) != 0 || ntok == 0u) {
            continue;
        }
        if (ntok > span_toks_cap) {
            q4_skv_token_span_t *nb = (q4_skv_token_span_t *)realloc(
                span_toks, (size_t)ntok * sizeof(q4_skv_token_span_t));
            if (!nb) break;
            span_toks = nb;
            span_toks_cap = ntok;
        }
        uint32_t actual = 0u;
        if (q4_skv_tokenize_utf8(eng->doc_buf + bs, slen, span_toks, ntok, &actual) != 0) {
            continue;
        }
        uint32_t lim = (actual < ntok) ? actual : ntok;
        for (uint32_t t = 0u; t < lim; ++t) {
            const char *raw = eng->doc_buf + bs + span_toks[t].byte_start;
            size_t rlen = (size_t)(span_toks[t].byte_end - span_toks[t].byte_start);
            char norm[Q4_SKV_MAX_SYMBOL_NORM_LEN + 1u];
            size_t nlen = q4_skv_normalize_symbol(raw, rlen, norm, sizeof(norm));
            if (skv_is_valid_symbol_norm(norm, nlen, eng->cfg.min_symbol_bytes)) {
                uint64_t h = q4_skv_siphash24((const uint8_t *)norm, nlen, SKV_SIP_DIR_K0, SKV_SIP_DIR_K1);
                skv_active_set_insert(eng, h);
            }
        }
    }
    free(span_toks);
}

typedef struct skv_spill_key {
    char    norm[Q4_SKV_MAX_SYMBOL_NORM_LEN + 1u];
    uint8_t len;
} skv_spill_key_t;

typedef struct skv_engine_full {
    struct q4_skv_engine base;
    skv_spill_key_t      spill_keys[Q4_SKV_MAX_SPILL_ENTRIES];
} skv_engine_full_t;

static void skv_rebuild_bloom_exact(skv_engine_full_t *ef) {
    q4_skv_engine_t *eng = &ef->base;
    q4_skv_bloom_t fresh;
    q4_skv_bloom_init(&fresh);
    for (uint32_t i = 0u; i < eng->spill_dir_count; ++i) {
        if (ef->spill_keys[i].len > 0u) {
            q4_skv_bloom_insert_raw(&fresh, (const uint8_t *)ef->spill_keys[i].norm,
                                    (size_t)ef->spill_keys[i].len);
        }
    }
    if (eng->spill_dir_overflowed) {
        /* Preserve conservative saturation/overflow state if previously overflowed */
        q4_skv_bloom_merge_or(&fresh, &eng->bloom);
    }
    eng->bloom = fresh;
}

/* Build compact ~512 B block index covering [0..doc_len) aligned cleanly to token boundaries. */
static int skv_build_blocks_for_range(const char *buf,
                                      size_t range_start,
                                      size_t range_end,
                                      uint32_t base_tok_start,
                                      const uint8_t *shed_mask,
                                      uint32_t noise_chunk,
                                      skv_block_entry_t **out_blks,
                                      uint32_t *out_n_blks,
                                      uint32_t *out_total_toks) {
    *out_blks = NULL;
    *out_n_blks = 0u;
    *out_total_toks = 0u;
    if (range_end <= range_start) return 0;

    const size_t rlen = range_end - range_start;
    uint32_t ntok = 0u;
    if (q4_skv_tokenize_utf8(buf + range_start, rlen, NULL, 0u, &ntok) != 0) return -1;

    q4_skv_token_span_t *toks = NULL;
    if (ntok > 0u) {
        toks = (q4_skv_token_span_t *)malloc((size_t)ntok * sizeof(q4_skv_token_span_t));
        if (!toks) return -1;
        uint32_t actual = 0u;
        (void)q4_skv_tokenize_utf8(buf + range_start, rlen, toks, ntok, &actual);
        ntok = actual;
    }

    uint32_t est_blks = (uint32_t)((rlen + SKV_BLOCK_TARGET_BYTES - 1u) / SKV_BLOCK_TARGET_BYTES) + 2u;
    skv_block_entry_t *blks = (skv_block_entry_t *)malloc((size_t)est_blks * sizeof(skv_block_entry_t));
    if (!blks) {
        free(toks);
        return -1;
    }

    uint32_t nb = 0u;
    size_t cur_b = 0u;
    uint32_t cur_t = 0u;
    while (cur_b < rlen) {
        size_t target_end = cur_b + SKV_BLOCK_TARGET_BYTES;
        if (target_end > rlen) target_end = rlen;

        /* Advance end to avoid splitting a UTF-8 codepoint or token */
        uint32_t t0 = cur_t;
        while (cur_t < ntok && (size_t)toks[cur_t].byte_end <= target_end) {
            cur_t++;
        }
        if (cur_t < ntok && (size_t)toks[cur_t].byte_start < target_end) {
            target_end = (size_t)toks[cur_t].byte_end;
            cur_t++;
        }
        if (target_end <= cur_b) target_end = rlen;

        if (nb == est_blks) {
            uint32_t new_cap = est_blks * 2u;
            skv_block_entry_t *tmp = (skv_block_entry_t *)realloc(blks, (size_t)new_cap * sizeof(skv_block_entry_t));
            if (!tmp) {
                free(blks);
                free(toks);
                return -1;
            }
            blks = tmp;
            est_blks = new_cap;
        }

        uint8_t blk_noise = 0u;
        if (shed_mask && noise_chunk > 0u) {
            size_t mid_rel = cur_b + (target_end - cur_b) / 2u;
            blk_noise = q4_skv_chunk_is_shed(shed_mask, (uint32_t)(mid_rel / (size_t)noise_chunk)) ? 1u : 0u;
        }

        blks[nb].byte_start = (uint32_t)(range_start + cur_b);
        blks[nb].byte_len   = (uint32_t)(target_end - cur_b);
        blks[nb].tok_start  = base_tok_start + t0;
        blks[nb].tok_count  = cur_t - t0;
        blks[nb].is_noise   = blk_noise;
        nb++;
        cur_b = target_end;
    }

    free(toks);
    *out_blks = blks;
    *out_n_blks = nb;
    *out_total_toks = ntok;
    return 0;
}

/* Populate spill_keys matching spill_dir entries from text + tokens (no fixed 64-tok cap). */
static void skv_populate_spill_keys_for_selection(const char *text,
                                                  size_t text_len,
                                                  const q4_skv_selection_t *sel,
                                                  uint32_t min_sym_bytes,
                                                  skv_spill_key_t *out_keys) {
    q4_skv_token_span_t *ptoks = NULL;
    uint32_t ptoks_cap = 0u;

    for (uint32_t i = 0u; i < sel->spill_dir_count; ++i) {
        out_keys[i].len = 0u;
        out_keys[i].norm[0] = '\0';
        uint32_t bs = sel->spill_dir[i].byte_start;
        uint32_t be = sel->spill_dir[i].byte_end;
        if (bs >= be || (size_t)be > text_len) continue;

        uint32_t ntok = 0u;
        if (q4_skv_tokenize_utf8(text + bs, (size_t)(be - bs), NULL, 0u, &ntok) != 0 || ntok == 0u) {
            continue;
        }
        if (ntok > ptoks_cap) {
            q4_skv_token_span_t *nb = (q4_skv_token_span_t *)realloc(
                ptoks, (size_t)ntok * sizeof(q4_skv_token_span_t));
            if (!nb) break;
            ptoks = nb;
            ptoks_cap = ntok;
        }
        uint32_t actual = 0u;
        if (q4_skv_tokenize_utf8(text + bs, (size_t)(be - bs), ptoks, ntok, &actual) != 0) {
            continue;
        }
        uint32_t lim = (actual < ntok) ? actual : ntok;
        for (uint32_t t = 0u; t < lim; ++t) {
            char norm[Q4_SKV_MAX_SYMBOL_NORM_LEN + 1u];
            size_t rlen = (size_t)(ptoks[t].byte_end - ptoks[t].byte_start);
            size_t nlen = q4_skv_normalize_symbol(text + bs + ptoks[t].byte_start, rlen, norm, sizeof(norm));
            if (!skv_is_valid_symbol_norm(norm, nlen, min_sym_bytes)) continue;
            uint64_t h = q4_skv_siphash24((const uint8_t *)norm, nlen, SKV_SIP_DIR_K0, SKV_SIP_DIR_K1);
            if (h == sel->spill_dir[i].symbol_hash) {
                memcpy(out_keys[i].norm, norm, nlen + 1u);
                out_keys[i].len = (uint8_t)nlen;
                break;
            }
        }
    }
    free(ptoks);
}

q4_skv_engine_t *q4_skv_engine_create(const q4_skv_config_t *cfg_in) {
    q4_skv_config_t cfg;
    if (cfg_in) {
        cfg = *cfg_in;
    } else {
        q4_skv_config_default(&cfg);
    }
    if (!skv_validate_config(&cfg)) return NULL;

    skv_engine_full_t *ef = (skv_engine_full_t *)calloc(1u, sizeof(skv_engine_full_t));
    if (!ef) return NULL;
    q4_skv_engine_t *eng = &ef->base;

    if (pthread_rwlock_init(&eng->rwlock, NULL) != 0) {
        free(ef);
        return NULL;
    }
    eng->cfg = cfg;
    q4_skv_bloom_init(&eng->bloom);
    atomic_init(&eng->spill_queries, 0ULL);
    atomic_init(&eng->route_fast_o1_count, 0ULL);
    atomic_init(&eng->route_targeted_fetch_count, 0ULL);
    atomic_init(&eng->route_global_escalate_count, 0ULL);
    return eng;
}

void q4_skv_engine_destroy(q4_skv_engine_t *eng) {
    if (!eng) return;
    skv_engine_full_t *ef = (skv_engine_full_t *)eng;
    free(eng->doc_buf);
    free(eng->blocks);
    pthread_rwlock_destroy(&eng->rwlock);
    free(ef);
}

void q4_skv_engine_reset(q4_skv_engine_t *eng) {
    if (!eng) return;
    skv_engine_full_t *ef = (skv_engine_full_t *)eng;
    pthread_rwlock_wrlock(&eng->rwlock);
    eng->doc_len = 0u;
    eng->num_blocks = 0u;
    memset(eng->freq_sketch, 0, sizeof(eng->freq_sketch));
    eng->doc_tokens = 0u;
    eng->non_noise_tokens = 0u;
    eng->num_spans = 0u;
    eng->active_tokens = 0u;
    skv_active_set_clear(eng);
    q4_skv_bloom_init(&eng->bloom);
    eng->spill_dir_count = 0u;
    eng->spill_dir_overflowed = false;
    eng->noise_shed_ratio = 0.0f;
    memset(ef->spill_keys, 0, sizeof(ef->spill_keys));
    pthread_rwlock_unlock(&eng->rwlock);
}

int q4_skv_ingest(q4_skv_engine_t *eng,
                  const char *text,
                  size_t text_len,
                  const q4_skv_signals_t *signals) {
    if (!eng) return -1;
    if (text_len > (size_t)Q4_SKV_MAX_DOC_BYTES) return -1;
    if (text_len > 0u && !text) return -1;

    skv_engine_full_t *ef = (skv_engine_full_t *)eng;
    q4_skv_selection_t *sel = (q4_skv_selection_t *)calloc(1u, sizeof(q4_skv_selection_t));
    if (!sel) return -1;

    pthread_rwlock_wrlock(&eng->rwlock);

    /* Ensure backing document capacity */
    if (text_len + 1u > eng->doc_cap) {
        size_t new_cap = (text_len + 1u) < 4096u ? 4096u : (text_len + 1u + (text_len / 4u));
        if (new_cap > (size_t)Q4_SKV_MAX_DOC_BYTES + 1u) {
            new_cap = (size_t)Q4_SKV_MAX_DOC_BYTES + 1u;
        }
        char *nb = (char *)realloc(eng->doc_buf, new_cap);
        if (!nb) {
            pthread_rwlock_unlock(&eng->rwlock);
            free(sel);
            return -1;
        }
        eng->doc_buf = nb;
        eng->doc_cap = new_cap;
    }

    if (text_len > 0u) {
        memcpy(eng->doc_buf, text, text_len);
    }
    if (eng->doc_buf) {
        eng->doc_buf[text_len] = '\0';
    }
    eng->doc_len = text_len;

    /* Run noise mask once for both selection and block index */
    uint8_t *noise_mask = NULL;
    q4_skv_signals_t eff_sig;
    memset(&eff_sig, 0, sizeof(eff_sig));
    if (signals) eff_sig = *signals;

    if (!eff_sig.noise_shed_mask && eng->cfg.auto_noise_gate && text_len > 0u) {
        size_t mbytes = q4_skv_noise_mask_bytes(text_len, eng->cfg.noise_cfg.chunk_bytes);
        noise_mask = (uint8_t *)calloc(mbytes ? mbytes : 1u, 1u);
        if (!noise_mask) {
            pthread_rwlock_unlock(&eng->rwlock);
            free(sel);
            return -1;
        }
        if (q4_skv_noise_gate_scan((const uint8_t *)eng->doc_buf, text_len, &eng->cfg.noise_cfg,
                                   noise_mask, mbytes, &sel->noise_stats) != 0) {
            free(noise_mask);
            pthread_rwlock_unlock(&eng->rwlock);
            free(sel);
            return -1;
        }
        eff_sig.noise_shed_mask = noise_mask;
        eff_sig.noise_chunk_bytes = eng->cfg.noise_cfg.chunk_bytes;
    }

    q4_skv_noise_stats_t saved_nstats = sel->noise_stats;
    int rc = skv_select_spans_core(eng->doc_buf, text_len, NULL, 0u,
                                   (signals || noise_mask) ? &eff_sig : NULL,
                                   &eng->cfg, NULL, 0u, true,
                                   eng->freq_sketch, sel);
    if (rc != 0) {
        free(noise_mask);
        pthread_rwlock_unlock(&eng->rwlock);
        free(sel);
        return -1;
    }
    if (noise_mask) {
        sel->noise_stats = saved_nstats;
    }

    /* Build compact block index for O(delta) diff */
    skv_block_entry_t *new_blks = NULL;
    uint32_t new_n_blks = 0u;
    uint32_t blk_toks = 0u;
    if (skv_build_blocks_for_range(eng->doc_buf, 0u, text_len, 0u,
                                   eff_sig.noise_shed_mask,
                                   eff_sig.noise_chunk_bytes ? eff_sig.noise_chunk_bytes : eng->cfg.noise_cfg.chunk_bytes,
                                   &new_blks, &new_n_blks, &blk_toks) != 0) {
        free(noise_mask);
        pthread_rwlock_unlock(&eng->rwlock);
        free(sel);
        return -1;
    }

    free(eng->blocks);
    eng->blocks = new_blks;
    eng->num_blocks = new_n_blks;
    eng->cap_blocks = new_n_blks;

    eng->doc_tokens           = sel->total_doc_tokens;
    eng->non_noise_tokens     = sel->active_token_count + sel->evicted_token_count;
    eng->num_spans            = sel->num_spans;
    eng->active_tokens        = sel->active_token_count;
    memcpy(eng->spans, sel->spans, (size_t)sel->num_spans * sizeof(q4_skv_span_t));
    eng->bloom                = sel->evicted_bloom;
    eng->spill_dir_count      = sel->spill_dir_count;
    eng->spill_dir_overflowed = sel->spill_dir_overflowed;
    memcpy(eng->spill_dir, sel->spill_dir, (size_t)sel->spill_dir_count * sizeof(q4_skv_spill_entry_t));
    eng->noise_shed_ratio     = sel->noise_stats.shed_ratio;

    skv_populate_spill_keys_for_selection(eng->doc_buf, text_len, sel,
                                          eng->cfg.min_symbol_bytes, ef->spill_keys);
    skv_rebuild_active_symbol_set(eng);
    eng->ingests++;

    free(noise_mask);
    pthread_rwlock_unlock(&eng->rwlock);
    free(sel);
    return 0;
}

/* Adjust global 8 KiB frequency sketch for a byte window (+1 or -1) in O(delta). */
static void skv_update_freq_sketch_slice(q4_skv_engine_t *eng,
                                         const char *slice,
                                         size_t slen,
                                         int delta) {
    if (!slice || slen == 0u) return;
    uint32_t ntok = 0u;
    if (q4_skv_tokenize_utf8(slice, slen, NULL, 0u, &ntok) != 0 || ntok == 0u) return;
    q4_skv_token_span_t *toks = (q4_skv_token_span_t *)malloc((size_t)ntok * sizeof(q4_skv_token_span_t));
    if (!toks) return;
    uint32_t actual = 0u;
    (void)q4_skv_tokenize_utf8(slice, slen, toks, ntok, &actual);

    for (uint32_t t = 0u; t < actual; ++t) {
        char norm[Q4_SKV_MAX_SYMBOL_NORM_LEN + 1u];
        size_t rlen = (size_t)(toks[t].byte_end - toks[t].byte_start);
        size_t nlen = q4_skv_normalize_symbol(slice + toks[t].byte_start, rlen, norm, sizeof(norm));
        if (nlen >= 2u) {
            uint64_t h = q4_skv_siphash24((const uint8_t *)norm, nlen, SKV_SIP_DIR_K0, SKV_SIP_DIR_K1);
            uint32_t bkt = (uint32_t)(h & SKV_FREQ_SKETCH_MASK);
            if (delta > 0) {
                if (eng->freq_sketch[bkt] < UINT16_MAX) eng->freq_sketch[bkt]++;
            } else if (delta < 0) {
                if (eng->freq_sketch[bkt] > 0u) eng->freq_sketch[bkt]--;
            }
        }
    }
    free(toks);
}

/* Binary search first block whose byte range ends strictly after byte_pos. */
static uint32_t skv_find_block_for_byte(const skv_block_entry_t *blocks,
                                        uint32_t num_blocks,
                                        size_t byte_pos) {
    uint32_t lo = 0u;
    uint32_t hi = num_blocks;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        size_t bend = (size_t)blocks[mid].byte_start + (size_t)blocks[mid].byte_len;
        if (bend <= byte_pos) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

int q4_skv_apply_diff(q4_skv_engine_t *eng,
                      size_t edit_start,
                      size_t old_end,
                      const char *new_bytes,
                      size_t new_len,
                      q4_skv_diff_result_t *out_res) {
    if (!eng) return -1;
    if (new_len > 0u && !new_bytes) return -1;
    if (edit_start > old_end) return -1;

    skv_engine_full_t *ef = (skv_engine_full_t *)eng;
    pthread_rwlock_wrlock(&eng->rwlock);

    if (old_end > eng->doc_len) {
        pthread_rwlock_unlock(&eng->rwlock);
        return -1;
    }

    const size_t old_span_len = old_end - edit_start;
    size_t new_doc_len = 0u;
    if (!skv_add_size(eng->doc_len - old_span_len, new_len, &new_doc_len) ||
        new_doc_len > (size_t)Q4_SKV_MAX_DOC_BYTES) {
        pthread_rwlock_unlock(&eng->rwlock);
        return -1;
    }

    if (out_res) memset(out_res, 0, sizeof(*out_res));

    /* Fast path: exact no-op edit */
    if (old_span_len == new_len &&
        (new_len == 0u || (eng->doc_buf && memcmp(eng->doc_buf + edit_start, new_bytes, new_len) == 0))) {
        if (out_res) {
            out_res->dirty_byte_start       = (uint32_t)edit_start;
            out_res->dirty_byte_end_old     = (uint32_t)old_end;
            out_res->dirty_byte_end_new     = (uint32_t)old_end;
            out_res->dirty_tok_start        = eng->doc_tokens;
            out_res->dirty_tok_end_old      = eng->doc_tokens;
            out_res->dirty_tok_end_new      = eng->doc_tokens;
            out_res->prefix_reusable_tokens = eng->doc_tokens;
            out_res->total_tokens_after     = eng->doc_tokens;
            out_res->active_tokens_after    = eng->active_tokens;
            out_res->spans_kept_before      = eng->num_spans;
            out_res->noop_edit              = true;
            out_res->bloom_fill_ratio       = q4_skv_bloom_fill_ratio(&eng->bloom);
        }
        pthread_rwlock_unlock(&eng->rwlock);
        return 0;
    }

    /* If document was empty or tiny (<= 4 KiB), full ingest is already < 0.2 ms */
    if (eng->doc_len == 0u || eng->num_blocks == 0u || new_doc_len <= 4096u) {
        char *tmp_doc = (char *)malloc(new_doc_len + 1u);
        if (!tmp_doc) {
            pthread_rwlock_unlock(&eng->rwlock);
            return -1;
        }
        if (edit_start > 0u && eng->doc_buf) memcpy(tmp_doc, eng->doc_buf, edit_start);
        if (new_len > 0u) memcpy(tmp_doc + edit_start, new_bytes, new_len);
        if (old_end < eng->doc_len && eng->doc_buf) {
            memcpy(tmp_doc + edit_start + new_len, eng->doc_buf + old_end, eng->doc_len - old_end);
        }
        tmp_doc[new_doc_len] = '\0';
        pthread_rwlock_unlock(&eng->rwlock);

        int rc = q4_skv_ingest(eng, tmp_doc, new_doc_len, NULL);
        free(tmp_doc);
        if (rc != 0) return -1;

        pthread_rwlock_wrlock(&eng->rwlock);
        eng->diffs_applied++;
        if (out_res) {
            out_res->dirty_byte_start       = (uint32_t)edit_start;
            out_res->dirty_byte_end_old     = (uint32_t)old_end;
            out_res->dirty_byte_end_new     = (uint32_t)(edit_start + new_len);
            out_res->dirty_tok_start        = 0u;
            out_res->dirty_tok_end_old      = eng->doc_tokens;
            out_res->dirty_tok_end_new      = eng->doc_tokens;
            out_res->prefix_reusable_tokens = 0u;
            out_res->total_tokens_after     = eng->doc_tokens;
            out_res->active_tokens_after    = eng->active_tokens;
            out_res->spans_recomputed       = eng->num_spans;
            out_res->rescanned_bytes        = new_doc_len;
            out_res->bloom_fill_ratio       = q4_skv_bloom_fill_ratio(&eng->bloom);
        }
        pthread_rwlock_unlock(&eng->rwlock);
        return 0;
    }

    /* Step 1: Locate dirty block window [b_lo .. b_hi) with flanking overlap */
    const size_t flank = (size_t)eng->cfg.diff_flank_bytes;
    size_t req_win_start = (edit_start > flank) ? (edit_start - flank) : 0u;
    size_t req_win_end_old = old_end + flank;
    if (req_win_end_old > eng->doc_len) req_win_end_old = eng->doc_len;

    uint32_t b_lo = skv_find_block_for_byte(eng->blocks, eng->num_blocks, req_win_start);
    if (b_lo >= eng->num_blocks) b_lo = eng->num_blocks - 1u;
    uint32_t b_hi = skv_find_block_for_byte(eng->blocks, eng->num_blocks, req_win_end_old);
    if (b_hi < eng->num_blocks) b_hi++;
    if (b_hi <= b_lo) b_hi = (b_lo + 1u <= eng->num_blocks) ? (b_lo + 1u) : eng->num_blocks;

    /* Expand [b_lo, b_hi) slightly if any existing span straddles its boundary */
    for (uint32_t s = 0u; s < eng->num_spans; ++s) {
        size_t w0 = (size_t)eng->blocks[b_lo].byte_start;
        size_t w1 = (size_t)eng->blocks[b_hi - 1u].byte_start +
                    (size_t)eng->blocks[b_hi - 1u].byte_len;
        if ((size_t)eng->spans[s].byte_start < w0 && (size_t)eng->spans[s].byte_end > w0) {
            uint32_t nb = skv_find_block_for_byte(eng->blocks, eng->num_blocks,
                                                  (size_t)eng->spans[s].byte_start);
            if (nb < b_lo) b_lo = nb;
        }
        if ((size_t)eng->spans[s].byte_start < w1 && (size_t)eng->spans[s].byte_end > w1) {
            uint32_t nb = skv_find_block_for_byte(eng->blocks, eng->num_blocks,
                                                  (size_t)eng->spans[s].byte_end);
            if (nb < eng->num_blocks) nb++;
            if (nb > b_hi) b_hi = nb;
        }
    }

    const size_t win_start     = (size_t)eng->blocks[b_lo].byte_start;
    const size_t win_end_old   = (size_t)eng->blocks[b_hi - 1u].byte_start +
                                 (size_t)eng->blocks[b_hi - 1u].byte_len;
    const uint32_t win_tok0    = eng->blocks[b_lo].tok_start;
    uint32_t old_win_toks      = 0u;
    for (uint32_t b = b_lo; b < b_hi; ++b) {
        old_win_toks += eng->blocks[b].tok_count;
    }
    const uint32_t win_tok1_old = win_tok0 + old_win_toks;

    /* Snapshot old dirty-window token boundaries BEFORE splicing so mid-token
     * and adjacent-insertion edits compute exact prefix_reusable_tokens (0 +1 over-count!). */
    uint32_t old_wtok_cnt = 0u;
    q4_skv_token_span_t *old_wtoks = NULL;
    if (win_end_old > win_start) {
        if (q4_skv_tokenize_utf8(eng->doc_buf + win_start, win_end_old - win_start,
                                 NULL, 0u, &old_wtok_cnt) == 0 && old_wtok_cnt > 0u) {
            old_wtoks = (q4_skv_token_span_t *)malloc((size_t)old_wtok_cnt * sizeof(q4_skv_token_span_t));
            if (!old_wtoks) {
                pthread_rwlock_unlock(&eng->rwlock);
                return -1;
            }
            uint32_t got_old = 0u;
            (void)q4_skv_tokenize_utf8(eng->doc_buf + win_start, win_end_old - win_start,
                                       old_wtoks, old_wtok_cnt, &got_old);
            old_wtok_cnt = got_old;
        }
    }

    /* Remove old dirty-window symbol counts from frequency sketch */
    skv_update_freq_sketch_slice(eng, eng->doc_buf + win_start, win_end_old - win_start, -1);

    /* Step 2: Splice raw UTF-8 bytes into doc_buf */
    if (new_doc_len + 1u > eng->doc_cap) {
        size_t new_cap = new_doc_len + 1u + (new_doc_len / 4u);
        if (new_cap > (size_t)Q4_SKV_MAX_DOC_BYTES + 1u) {
            new_cap = (size_t)Q4_SKV_MAX_DOC_BYTES + 1u;
        }
        char *nb = (char *)realloc(eng->doc_buf, new_cap);
        if (!nb) {
            /* Restore sketch on OOM */
            skv_update_freq_sketch_slice(eng, eng->doc_buf + win_start, win_end_old - win_start, +1);
            free(old_wtoks);
            pthread_rwlock_unlock(&eng->rwlock);
            return -1;
        }
        eng->doc_buf = nb;
        eng->doc_cap = new_cap;
    }

    const int64_t byte_delta = (int64_t)new_len - (int64_t)old_span_len;
    if (old_end < eng->doc_len && byte_delta != 0) {
        memmove(eng->doc_buf + edit_start + new_len,
                eng->doc_buf + old_end,
                eng->doc_len - old_end);
    }
    if (new_len > 0u) {
        memcpy(eng->doc_buf + edit_start, new_bytes, new_len);
    }
    eng->doc_len = new_doc_len;
    eng->doc_buf[new_doc_len] = '\0';

    const size_t win_end_new = (size_t)((int64_t)win_end_old + byte_delta);
    const size_t win_len_new = win_end_new - win_start;

    /* Tokenize new dirty window and compute exact unchanged prefix_reusable_tokens */
    uint32_t new_wtok_cnt = 0u;
    q4_skv_token_span_t *new_wtoks = NULL;
    if (win_len_new > 0u) {
        if (q4_skv_tokenize_utf8(eng->doc_buf + win_start, win_len_new,
                                 NULL, 0u, &new_wtok_cnt) == 0 && new_wtok_cnt > 0u) {
            new_wtoks = (q4_skv_token_span_t *)malloc((size_t)new_wtok_cnt * sizeof(q4_skv_token_span_t));
            if (!new_wtoks) {
                free(old_wtoks);
                pthread_rwlock_unlock(&eng->rwlock);
                return -1;
            }
            uint32_t got_new = 0u;
            (void)q4_skv_tokenize_utf8(eng->doc_buf + win_start, win_len_new,
                                       new_wtoks, new_wtok_cnt, &got_new);
            new_wtok_cnt = got_new;
        }
    }

    uint32_t pre_edit_toks = 0u;
    if (old_wtoks && new_wtoks) {
        while (pre_edit_toks < old_wtok_cnt && pre_edit_toks < new_wtok_cnt) {
            if (old_wtoks[pre_edit_toks].byte_start != new_wtoks[pre_edit_toks].byte_start ||
                old_wtoks[pre_edit_toks].byte_end   != new_wtoks[pre_edit_toks].byte_end) {
                break;
            }
            if (win_start + (size_t)old_wtoks[pre_edit_toks].byte_end > edit_start) {
                break;
            }
            pre_edit_toks++;
        }
    }
    const uint32_t exact_dirty_tok_start = win_tok0 + pre_edit_toks;
    free(old_wtoks);

    /* Update frequency sketch with new dirty window */
    skv_update_freq_sketch_slice(eng, eng->doc_buf + win_start, win_len_new, +1);

    /* Step 3: O(delta) Noise Gate scan on dirty window ONLY */
    uint8_t *win_mask = NULL;
    q4_skv_noise_stats_t win_nstats;
    memset(&win_nstats, 0, sizeof(win_nstats));
    if (eng->cfg.auto_noise_gate && win_len_new > 0u) {
        size_t mbytes = q4_skv_noise_mask_bytes(win_len_new, eng->cfg.noise_cfg.chunk_bytes);
        win_mask = (uint8_t *)calloc(mbytes ? mbytes : 1u, 1u);
        if (!win_mask) {
            free(new_wtoks);
            pthread_rwlock_unlock(&eng->rwlock);
            return -1;
        }
        if (q4_skv_noise_gate_scan((const uint8_t *)(eng->doc_buf + win_start), win_len_new,
                                   &eng->cfg.noise_cfg, win_mask, mbytes, &win_nstats) != 0) {
            free(win_mask);
            free(new_wtoks);
            pthread_rwlock_unlock(&eng->rwlock);
            return -1;
        }
    }

    /* Step 4: Rebuild ONLY the dirty blocks [b_lo .. b_hi) and shift trailing blocks */
    skv_block_entry_t *rep_blks = NULL;
    uint32_t rep_n_blks = 0u;
    uint32_t new_win_toks = 0u;
    if (skv_build_blocks_for_range(eng->doc_buf, win_start, win_end_new, win_tok0,
                                   win_mask, eng->cfg.noise_cfg.chunk_bytes,
                                   &rep_blks, &rep_n_blks, &new_win_toks) != 0) {
        free(win_mask);
        free(new_wtoks);
        pthread_rwlock_unlock(&eng->rwlock);
        return -1;
    }

    const int64_t tok_delta = (int64_t)new_win_toks - (int64_t)old_win_toks;
    const uint32_t tail_blks = eng->num_blocks - b_hi;
    const uint32_t total_new_blks = b_lo + rep_n_blks + tail_blks;

    if (total_new_blks > eng->cap_blocks) {
        uint32_t ncap = total_new_blks + 32u;
        skv_block_entry_t *nb = (skv_block_entry_t *)realloc(eng->blocks,
                                                             (size_t)ncap * sizeof(skv_block_entry_t));
        if (!nb) {
            free(rep_blks);
            free(win_mask);
            free(new_wtoks);
            pthread_rwlock_unlock(&eng->rwlock);
            return -1;
        }
        eng->blocks = nb;
        eng->cap_blocks = ncap;
    }
    if (tail_blks > 0u) {
        memmove(eng->blocks + b_lo + rep_n_blks,
                eng->blocks + b_hi,
                (size_t)tail_blks * sizeof(skv_block_entry_t));
    }
    if (rep_n_blks > 0u && rep_blks) {
        memcpy(eng->blocks + b_lo, rep_blks, (size_t)rep_n_blks * sizeof(skv_block_entry_t));
    }
    free(rep_blks);
    eng->num_blocks = total_new_blks;

    /* Shift trailing blocks' byte_start & tok_start in O(B) (<= 1,024 adds -> < 0.002 ms) */
    for (uint32_t b = b_lo + rep_n_blks; b < eng->num_blocks; ++b) {
        eng->blocks[b].byte_start = (uint32_t)((int64_t)eng->blocks[b].byte_start + byte_delta);
        eng->blocks[b].tok_start  = (uint32_t)((int64_t)eng->blocks[b].tok_start + tok_delta);
    }
    eng->doc_tokens = (uint32_t)((int64_t)eng->doc_tokens + tok_delta);

    /* Check if the entire edited range landed strictly inside Regime-3 shed noise */
    bool edit_is_noise_only = false;
    if (win_mask && new_len > 0u) {
        size_t rel_e0 = edit_start - win_start;
        size_t rel_e1 = rel_e0 + new_len;
        uint32_t c0 = (uint32_t)(rel_e0 / (size_t)eng->cfg.noise_cfg.chunk_bytes);
        uint32_t c1 = (uint32_t)((rel_e1 - 1u) / (size_t)eng->cfg.noise_cfg.chunk_bytes);
        edit_is_noise_only = true;
        for (uint32_t c = c0; c <= c1; ++c) {
            if (!q4_skv_chunk_is_shed(win_mask, c)) {
                edit_is_noise_only = false;
                break;
            }
        }
    }

    /* Step 5: O(delta) Salient Span Update (keep untouched prefix/suffix, re-score ONLY dirty window!) */
    q4_skv_span_t updated_spans[Q4_SKV_MAX_SPANS * 2u + 4u];
    uint32_t n_upd = 0u;
    uint32_t kept_before = 0u;
    uint32_t shifted_after = 0u;
    uint32_t recomputed_cnt = 0u;

    for (uint32_t s = 0u; s < eng->num_spans; ++s) {
        q4_skv_span_t sp = eng->spans[s];
        if ((size_t)sp.byte_end <= win_start) {
            /* Strictly before dirty window: bit-for-bit untouched */
            updated_spans[n_upd++] = sp;
            kept_before++;
        } else if ((size_t)sp.byte_start >= win_end_old) {
            /* Strictly after dirty window: shift offsets by exact delta */
            sp.byte_start = (uint32_t)((int64_t)sp.byte_start + byte_delta);
            sp.byte_end   = (uint32_t)((int64_t)sp.byte_end + byte_delta);
            sp.tok_start  = (uint32_t)((int64_t)sp.tok_start + tok_delta);
            sp.tok_end    = (uint32_t)((int64_t)sp.tok_end + tok_delta);
            updated_spans[n_upd++] = sp;
            shifted_after++;
        } else if (edit_is_noise_only) {
            /* Noise-only edit inside window: preserve any non-overlapping salient span safely */
            if ((size_t)sp.byte_end <= edit_start) {
                updated_spans[n_upd++] = sp;
                kept_before++;
            } else if ((size_t)sp.byte_start >= old_end) {
                sp.byte_start = (uint32_t)((int64_t)sp.byte_start + byte_delta);
                sp.byte_end   = (uint32_t)((int64_t)sp.byte_end + byte_delta);
                sp.tok_start  = (uint32_t)((int64_t)sp.tok_start + tok_delta);
                sp.tok_end    = (uint32_t)((int64_t)sp.tok_end + tok_delta);
                updated_spans[n_upd++] = sp;
                shifted_after++;
            }
        }
    }

    /* Update spill directory: keep entries outside dirty window (shifting trailing ones) */
    uint32_t new_spill_cnt = 0u;
    for (uint32_t i = 0u; i < eng->spill_dir_count; ++i) {
        q4_skv_spill_entry_t ent = eng->spill_dir[i];
        skv_spill_key_t key = ef->spill_keys[i];
        if ((size_t)ent.byte_end <= win_start) {
            eng->spill_dir[new_spill_cnt] = ent;
            ef->spill_keys[new_spill_cnt] = key;
            new_spill_cnt++;
        } else if ((size_t)ent.byte_start >= win_end_old) {
            ent.byte_start = (uint32_t)((int64_t)ent.byte_start + byte_delta);
            ent.byte_end   = (uint32_t)((int64_t)ent.byte_end + byte_delta);
            ent.tok_start  = (uint32_t)((int64_t)ent.tok_start + tok_delta);
            ent.tok_end    = (uint32_t)((int64_t)ent.tok_end + tok_delta);
            eng->spill_dir[new_spill_cnt] = ent;
            ef->spill_keys[new_spill_cnt] = key;
            new_spill_cnt++;
        }
    }
    eng->spill_dir_count = new_spill_cnt;

    /* Run salient span extraction ONLY on the dirty window [win_start, win_end_new) */
    if (!edit_is_noise_only && win_len_new > 0u) {
        q4_skv_selection_t *win_sel = (q4_skv_selection_t *)calloc(1u, sizeof(q4_skv_selection_t));
        if (win_sel) {
            q4_skv_config_t wcfg = eng->cfg;
            wcfg.auto_noise_gate = false;
            /* Bound dirty-window local spans to avoid blowing overall span cap */
            wcfg.max_spans = 8u;
            q4_skv_signals_t wsig;
            memset(&wsig, 0, sizeof(wsig));
            wsig.noise_shed_mask = win_mask;
            wsig.noise_chunk_bytes = eng->cfg.noise_cfg.chunk_bytes;

            if (skv_select_spans_core(eng->doc_buf + win_start, win_len_new,
                                      new_wtoks, new_wtok_cnt, win_mask ? &wsig : NULL,
                                      &wcfg, eng->freq_sketch, eng->non_noise_tokens,
                                      false, NULL, win_sel) == 0) {
                /* If dirty window touches doc BOF/EOF, pin exact non-overlapping SINK / RECENT bounds
                 * and exclude/trim their token ranges from win_sel->spans[] so zero duplicate spans arise! */
                uint32_t pin_sink_end_local = 0u;
                uint32_t pin_recent_start_local = new_wtok_cnt;
                const uint32_t nchunk = eng->cfg.noise_cfg.chunk_bytes;

                if (win_start == 0u && new_wtok_cnt > 0u && new_wtoks &&
                    n_upd < (Q4_SKV_MAX_SPANS * 2u + 4u)) {
                    uint32_t st0 = 0u;
                    while (st0 < new_wtok_cnt && win_mask) {
                        uint32_t mb = new_wtoks[st0].byte_start +
                                      (new_wtoks[st0].byte_end - new_wtoks[st0].byte_start) / 2u;
                        if (!q4_skv_chunk_is_shed(win_mask, mb / nchunk)) break;
                        st0++;
                    }
                    uint32_t st1 = st0;
                    uint32_t want = eng->cfg.sink_tokens;
                    while (st1 < new_wtok_cnt && (st1 - st0) < want) {
                        if (win_mask) {
                            uint32_t mb = new_wtoks[st1].byte_start +
                                          (new_wtoks[st1].byte_end - new_wtoks[st1].byte_start) / 2u;
                            if (q4_skv_chunk_is_shed(win_mask, mb / nchunk)) break;
                        }
                        st1++;
                    }
                    if (st1 > st0) {
                        q4_skv_span_t ssp;
                        memset(&ssp, 0, sizeof(ssp));
                        ssp.tok_start  = st0;
                        ssp.tok_end    = st1;
                        ssp.byte_start = new_wtoks[st0].byte_start;
                        ssp.byte_end   = new_wtoks[st1 - 1u].byte_end;
                        ssp.score      = 1e6f;
                        ssp.kind       = Q4_SKV_SPAN_SINK;
                        updated_spans[n_upd++] = ssp;
                        recomputed_cnt++;
                        pin_sink_end_local = st1;
                    }
                }
                if (win_end_new == eng->doc_len && new_wtok_cnt > pin_sink_end_local && new_wtoks &&
                    n_upd < (Q4_SKV_MAX_SPANS * 2u + 4u)) {
                    uint32_t rt1 = new_wtok_cnt;
                    while (rt1 > pin_sink_end_local && win_mask) {
                        uint32_t mb = new_wtoks[rt1 - 1u].byte_start +
                                      (new_wtoks[rt1 - 1u].byte_end - new_wtoks[rt1 - 1u].byte_start) / 2u;
                        if (!q4_skv_chunk_is_shed(win_mask, mb / nchunk)) break;
                        rt1--;
                    }
                    uint32_t rt0 = rt1;
                    uint32_t want = eng->cfg.recent_tokens;
                    while (rt0 > pin_sink_end_local && (rt1 - rt0) < want) {
                        if (win_mask) {
                            uint32_t mb = new_wtoks[rt0 - 1u].byte_start +
                                          (new_wtoks[rt0 - 1u].byte_end - new_wtoks[rt0 - 1u].byte_start) / 2u;
                            if (q4_skv_chunk_is_shed(win_mask, mb / nchunk)) break;
                        }
                        rt0--;
                    }
                    if (rt1 > rt0) {
                        q4_skv_span_t rsp;
                        memset(&rsp, 0, sizeof(rsp));
                        rsp.tok_start  = win_tok0 + rt0;
                        rsp.tok_end    = win_tok0 + rt1;
                        rsp.byte_start = (uint32_t)win_start + new_wtoks[rt0].byte_start;
                        rsp.byte_end   = (uint32_t)win_start + new_wtoks[rt1 - 1u].byte_end;
                        rsp.score      = 1e6f;
                        rsp.kind       = Q4_SKV_SPAN_RECENT;
                        updated_spans[n_upd++] = rsp;
                        recomputed_cnt++;
                        pin_recent_start_local = rt0;
                    }
                }
                /* Translate local window offsets to global document offsets, strictly trimming
                 * away any overlap with pinned SINK / RECENT ranges */
                for (uint32_t i = 0u; i < win_sel->num_spans && n_upd < (Q4_SKV_MAX_SPANS * 2u + 4u); ++i) {
                    uint32_t ls = win_sel->spans[i].tok_start;
                    uint32_t le = win_sel->spans[i].tok_end;
                    if (ls < pin_sink_end_local) ls = pin_sink_end_local;
                    if (le > pin_recent_start_local) le = pin_recent_start_local;
                    if (ls >= le || !new_wtoks || le > new_wtok_cnt) continue;

                    q4_skv_span_t sp = win_sel->spans[i];
                    sp.tok_start  = win_tok0 + ls;
                    sp.tok_end    = win_tok0 + le;
                    sp.byte_start = (uint32_t)win_start + new_wtoks[ls].byte_start;
                    sp.byte_end   = (uint32_t)win_start + new_wtoks[le - 1u].byte_end;
                    /* Boost freshly edited span slightly so 1-char code/clause edits stay resident */
                    if ((size_t)sp.byte_start <= edit_start + new_len && (size_t)sp.byte_end >= edit_start) {
                        sp.score += 12.0f;
                    }
                    updated_spans[n_upd++] = sp;
                    recomputed_cnt++;
                }

                /* Merge newly evicted symbols from dirty window into spill directory */
                skv_spill_key_t win_keys[Q4_SKV_MAX_SPILL_ENTRIES];
                skv_populate_spill_keys_for_selection(eng->doc_buf + win_start, win_len_new,
                                                      win_sel, eng->cfg.min_symbol_bytes, win_keys);
                for (uint32_t i = 0u; i < win_sel->spill_dir_count; ++i) {
                    q4_skv_spill_entry_t ent = win_sel->spill_dir[i];
                    ent.byte_start += (uint32_t)win_start;
                    ent.byte_end   += (uint32_t)win_start;
                    ent.tok_start  += win_tok0;
                    ent.tok_end    += win_tok0;

                    bool dup = false;
                    for (uint32_t d = 0u; d < eng->spill_dir_count; ++d) {
                        if (eng->spill_dir[d].symbol_hash == ent.symbol_hash) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) continue;
                    if (eng->spill_dir_count < Q4_SKV_MAX_SPILL_ENTRIES) {
                        eng->spill_dir[eng->spill_dir_count] = ent;
                        ef->spill_keys[eng->spill_dir_count] = win_keys[i];
                        eng->spill_dir_count++;
                    } else {
                        eng->spill_dir_overflowed = true;
                    }
                }
                if (win_sel->spill_dir_overflowed) {
                    eng->spill_dir_overflowed = true;
                }
            }
            free(win_sel);
        }
    }

    /* Enforce strict O(1) span count & token budget: evict lowest-score middle spans if needed */
    if (n_upd > 1u) {
        qsort(updated_spans, n_upd, sizeof(q4_skv_span_t), skv_cmp_span_score_desc);
    }

    uint32_t final_cnt = 0u;
    uint32_t final_toks = 0u;
    q4_skv_span_t final_spans[Q4_SKV_MAX_SPANS + 2u];
    const uint32_t max_total_spans = eng->cfg.max_spans + 2u;

    for (uint32_t i = 0u; i < n_upd; ++i) {
        uint32_t slen = (updated_spans[i].tok_end > updated_spans[i].tok_start)
                      ? (updated_spans[i].tok_end - updated_spans[i].tok_start) : 0u;
        if (slen == 0u) continue;

        /* Enforce strict pairwise disjointness (0 duplicate / overlapping spans!) */
        bool overlaps_kept = false;
        for (uint32_t k = 0u; k < final_cnt; ++k) {
            bool tok_ov = (updated_spans[i].tok_start < final_spans[k].tok_end) &&
                          (updated_spans[i].tok_end > final_spans[k].tok_start);
            bool byte_ov = (updated_spans[i].byte_start < final_spans[k].byte_end) &&
                           (updated_spans[i].byte_end > final_spans[k].byte_start);
            if (tok_ov || byte_ov) {
                overlaps_kept = true;
                break;
            }
        }
        if (overlaps_kept) continue;

        if (final_cnt < max_total_spans && final_toks + slen <= eng->cfg.max_salient_tokens) {
            final_spans[final_cnt++] = updated_spans[i];
            final_toks += slen;
        } else {
            /* Evicted span: insert ALL qualifying symbols into spill directory (no 64-tok cap!) */
            uint32_t bs = updated_spans[i].byte_start;
            uint32_t be = updated_spans[i].byte_end;
            if (bs < be && (size_t)be <= eng->doc_len) {
                uint32_t ntok = 0u;
                if (q4_skv_tokenize_utf8(eng->doc_buf + bs, (size_t)(be - bs), NULL, 0u, &ntok) == 0 &&
                    ntok > 0u) {
                    q4_skv_token_span_t *etoks =
                        (q4_skv_token_span_t *)malloc((size_t)ntok * sizeof(q4_skv_token_span_t));
                    if (etoks) {
                        uint32_t actual = 0u;
                        (void)q4_skv_tokenize_utf8(eng->doc_buf + bs, (size_t)(be - bs),
                                                   etoks, ntok, &actual);
                        uint32_t lim = (actual < ntok) ? actual : ntok;
                        for (uint32_t t = 0u; t < lim; ++t) {
                            char norm[Q4_SKV_MAX_SYMBOL_NORM_LEN + 1u];
                            size_t rlen = (size_t)(etoks[t].byte_end - etoks[t].byte_start);
                            size_t nlen = q4_skv_normalize_symbol(eng->doc_buf + bs + etoks[t].byte_start,
                                                                  rlen, norm, sizeof(norm));
                            if (!skv_is_valid_symbol_norm(norm, nlen, eng->cfg.min_symbol_bytes)) continue;
                            uint64_t h = q4_skv_siphash24((const uint8_t *)norm, nlen, SKV_SIP_DIR_K0, SKV_SIP_DIR_K1);
                            if (eng->freq_sketch[h & SKV_FREQ_SKETCH_MASK] > 8u) continue;
                            bool dup = false;
                            for (uint32_t d = 0u; d < eng->spill_dir_count; ++d) {
                                if (eng->spill_dir[d].symbol_hash == h) { dup = true; break; }
                            }
                            if (dup) continue;
                            if (eng->spill_dir_count < Q4_SKV_MAX_SPILL_ENTRIES) {
                                eng->spill_dir[eng->spill_dir_count].symbol_hash = h;
                                eng->spill_dir[eng->spill_dir_count].byte_start  = bs;
                                eng->spill_dir[eng->spill_dir_count].byte_end    = be;
                                eng->spill_dir[eng->spill_dir_count].tok_start   = updated_spans[i].tok_start;
                                eng->spill_dir[eng->spill_dir_count].tok_end     = updated_spans[i].tok_end;
                                eng->spill_dir[eng->spill_dir_count].salience    = updated_spans[i].score;
                                memcpy(ef->spill_keys[eng->spill_dir_count].norm, norm, nlen + 1u);
                                ef->spill_keys[eng->spill_dir_count].len = (uint8_t)nlen;
                                eng->spill_dir_count++;
                            } else {
                                eng->spill_dir_overflowed = true;
                            }
                        }
                        free(etoks);
                    }
                }
            }
        }
    }

    if (final_cnt > 1u) {
        qsort(final_spans, final_cnt, sizeof(q4_skv_span_t), skv_cmp_span_pos_asc);
    }

    eng->num_spans = final_cnt;
    eng->active_tokens = final_toks;
    memcpy(eng->spans, final_spans, (size_t)final_cnt * sizeof(q4_skv_span_t));

    /* Cleanly rebuild active symbol set & 144 B Bloom (0 stale ghost bits!) */
    skv_rebuild_active_symbol_set(eng);
    skv_rebuild_bloom_exact(ef);
    eng->diffs_applied++;

    if (out_res) {
        out_res->dirty_byte_start       = (uint32_t)edit_start;
        out_res->dirty_byte_end_old     = (uint32_t)old_end;
        out_res->dirty_byte_end_new     = (uint32_t)(edit_start + new_len);
        out_res->dirty_tok_start        = exact_dirty_tok_start;
        out_res->dirty_tok_end_old      = win_tok1_old;
        out_res->dirty_tok_end_new      = win_tok0 + new_win_toks;
        out_res->prefix_reusable_tokens = exact_dirty_tok_start;
        out_res->total_tokens_after     = eng->doc_tokens;
        out_res->active_tokens_after    = eng->active_tokens;
        out_res->spans_kept_before      = kept_before;
        out_res->spans_shifted_after    = shifted_after;
        out_res->spans_recomputed       = recomputed_cnt;
        out_res->rescanned_bytes        = win_len_new;
        out_res->noise_only_edit        = edit_is_noise_only;
        out_res->noop_edit              = false;
        out_res->bloom_fill_ratio       = q4_skv_bloom_fill_ratio(&eng->bloom);
    }

    free(win_mask);
    free(new_wtoks);
    pthread_rwlock_unlock(&eng->rwlock);
    return 0;
}

/* =========================================================================
 * 7. Decoupled Spill Query Router (Thread-Safe Concurrent Read Lock)
 * ========================================================================= */

int q4_skv_query_spill(q4_skv_engine_t *eng,
                       const char *query_text,
                       size_t query_len,
                       q4_skv_spill_query_result_t *out_res) {
    if (!eng || !out_res) return -1;
    if (query_len > 0u && !query_text) return -1;
    if (query_len > (size_t)Q4_SKV_MAX_DOC_BYTES) return -1;
    memset(out_res, 0, sizeof(*out_res));

    pthread_rwlock_rdlock(&eng->rwlock);

    const bool bloom_sat = q4_skv_bloom_is_saturated(&eng->bloom);
    const bool dir_ovf   = eng->spill_dir_overflowed;
    out_res->bloom_fill_ratio     = q4_skv_bloom_fill_ratio(&eng->bloom);
    out_res->bloom_saturated      = bloom_sat;
    out_res->spill_dir_overflowed = dir_ovf;

    /* Extract normalized whole symbols from query */
    q4_skv_token_span_t qtoks[256];
    uint32_t n_qtoks = 0u;
    if (query_len > 0u) {
        (void)q4_skv_tokenize_utf8(query_text, query_len, qtoks, 256u, &n_qtoks);
    }
    uint32_t lim = (n_qtoks < 256u) ? n_qtoks : 256u;

    uint32_t sym_cnt = 0u;
    uint32_t active_hits = 0u;
    uint32_t bloom_hits = 0u;
    uint32_t fetch_cnt = 0u;

    for (uint32_t t = 0u; t < lim; ++t) {
        char norm[Q4_SKV_MAX_SYMBOL_NORM_LEN + 1u];
        size_t rlen = (size_t)(qtoks[t].byte_end - qtoks[t].byte_start);
        size_t nlen = q4_skv_normalize_symbol(query_text + qtoks[t].byte_start, rlen, norm, sizeof(norm));
        if (!skv_is_valid_symbol_norm(norm, nlen, eng->cfg.min_symbol_bytes)) continue;

        sym_cnt++;
        uint64_t sh = q4_skv_siphash24((const uint8_t *)norm, nlen, SKV_SIP_DIR_K0, SKV_SIP_DIR_K1);
        if (skv_active_set_contains(eng, sh)) {
            active_hits++;
        }

        if (q4_skv_bloom_contains_raw(&eng->bloom, (const uint8_t *)norm, nlen)) {
            bloom_hits++;
            /* Locate exact [byte_start, byte_end) span(s) in spill directory */
            for (uint32_t d = 0u; d < eng->spill_dir_count && fetch_cnt < Q4_SKV_MAX_QUERY_MATCHES; ++d) {
                if (eng->spill_dir[d].symbol_hash == sh) {
                    bool dup = false;
                    for (uint32_t k = 0u; k < fetch_cnt; ++k) {
                        if (out_res->fetch_spans[k].byte_start == eng->spill_dir[d].byte_start &&
                            out_res->fetch_spans[k].byte_end == eng->spill_dir[d].byte_end) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        out_res->fetch_spans[fetch_cnt++] = eng->spill_dir[d];
                    }
                }
            }
        }
    }

    out_res->query_symbol_count  = sym_cnt;
    out_res->active_register_hits = active_hits;
    out_res->bloom_hits          = bloom_hits;
    out_res->fetch_span_count    = fetch_cnt;

    /* Decoupled 3-way fail-closed routing policy:
     *   1. Bloom saturated (>50% fill) OR spill directory overflowed -> GLOBAL_ESCALATE (0 silent false passes!)
     *   2. Evicted symbol hit Bloom -> TARGETED_FETCH (recover exact [byte_start, byte_end) in <1 ms)
     *   3. Otherwise -> FAST_O1 (serve directly from 18.77 MiB O(1) active register, 0 extra work!) */
    if (bloom_sat || dir_ovf) {
        out_res->route = Q4_SKV_ROUTE_GLOBAL_ESCALATE;
        atomic_fetch_add_explicit(&eng->route_global_escalate_count, 1ULL, memory_order_relaxed);
    } else if (fetch_cnt > 0u) {
        out_res->route = Q4_SKV_ROUTE_TARGETED_FETCH;
        atomic_fetch_add_explicit(&eng->route_targeted_fetch_count, 1ULL, memory_order_relaxed);
    } else if (bloom_hits > 0u) {
        /* Rare Bloom hit without matching directory entry: fail safe to targeted/escalate */
        out_res->route = Q4_SKV_ROUTE_GLOBAL_ESCALATE;
        atomic_fetch_add_explicit(&eng->route_global_escalate_count, 1ULL, memory_order_relaxed);
    } else {
        out_res->route = Q4_SKV_ROUTE_FAST_O1;
        atomic_fetch_add_explicit(&eng->route_fast_o1_count, 1ULL, memory_order_relaxed);
    }
    atomic_fetch_add_explicit(&eng->spill_queries, 1ULL, memory_order_relaxed);

    pthread_rwlock_unlock(&eng->rwlock);
    return 0;
}

/* =========================================================================
 * 8. Read-Only Inspection & Slice Extraction Helpers
 * ========================================================================= */

int q4_skv_get_spans(q4_skv_engine_t *eng,
                     q4_skv_span_t *out_spans,
                     uint32_t max_spans,
                     uint32_t *out_count) {
    if (!eng || !out_count) return -1;
    pthread_rwlock_rdlock(&eng->rwlock);
    *out_count = eng->num_spans;
    if (out_spans && max_spans > 0u) {
        uint32_t n = (eng->num_spans < max_spans) ? eng->num_spans : max_spans;
        memcpy(out_spans, eng->spans, (size_t)n * sizeof(q4_skv_span_t));
    }
    pthread_rwlock_unlock(&eng->rwlock);
    return 0;
}

int q4_skv_get_bloom(q4_skv_engine_t *eng, q4_skv_bloom_t *out_bloom) {
    if (!eng || !out_bloom) return -1;
    pthread_rwlock_rdlock(&eng->rwlock);
    *out_bloom = eng->bloom;
    pthread_rwlock_unlock(&eng->rwlock);
    return 0;
}

int q4_skv_get_stats(q4_skv_engine_t *eng, q4_skv_engine_stats_t *out_stats) {
    if (!eng || !out_stats) return -1;
    memset(out_stats, 0, sizeof(*out_stats));
    pthread_rwlock_rdlock(&eng->rwlock);
    out_stats->ingests                     = eng->ingests;
    out_stats->diffs_applied               = eng->diffs_applied;
    out_stats->spill_queries               = atomic_load_explicit(&eng->spill_queries, memory_order_relaxed);
    out_stats->route_fast_o1_count         = atomic_load_explicit(&eng->route_fast_o1_count, memory_order_relaxed);
    out_stats->route_targeted_fetch_count  = atomic_load_explicit(&eng->route_targeted_fetch_count, memory_order_relaxed);
    out_stats->route_global_escalate_count = atomic_load_explicit(&eng->route_global_escalate_count, memory_order_relaxed);
    out_stats->doc_bytes                   = eng->doc_len;
    out_stats->doc_tokens                  = eng->doc_tokens;
    out_stats->active_tokens               = eng->active_tokens;
    out_stats->num_spans                   = eng->num_spans;
    out_stats->spill_dir_count             = eng->spill_dir_count;
    out_stats->bloom_fill_ratio            = q4_skv_bloom_fill_ratio(&eng->bloom);
    out_stats->bloom_saturated             = q4_skv_bloom_is_saturated(&eng->bloom);
    out_stats->spill_dir_overflowed        = eng->spill_dir_overflowed;
    out_stats->noise_shed_ratio            = eng->noise_shed_ratio;
    pthread_rwlock_unlock(&eng->rwlock);
    return 0;
}

bool q4_skv_active_contains_symbol(q4_skv_engine_t *eng, const char *utf8_sym, size_t sym_len) {
    if (!eng || !utf8_sym || sym_len == 0u) return false;
    char norm[Q4_SKV_MAX_SYMBOL_NORM_LEN + 1u];
    size_t nlen = q4_skv_normalize_symbol(utf8_sym, sym_len, norm, sizeof(norm));
    if (!skv_is_valid_symbol_norm(norm, nlen, eng->cfg.min_symbol_bytes)) return false;
    uint64_t h = q4_skv_siphash24((const uint8_t *)norm, nlen, SKV_SIP_DIR_K0, SKV_SIP_DIR_K1);
    pthread_rwlock_rdlock(&eng->rwlock);
    bool hit = skv_active_set_contains(eng, h);
    pthread_rwlock_unlock(&eng->rwlock);
    return hit;
}

int q4_skv_extract_active_text(q4_skv_engine_t *eng,
                               char *out_buf,
                               size_t out_cap,
                               size_t *out_written) {
    if (!eng || !out_written) return -1;
    *out_written = 0u;
    pthread_rwlock_rdlock(&eng->rwlock);

    size_t pos = 0u;
    for (uint32_t s = 0u; s < eng->num_spans; ++s) {
        uint32_t bs = eng->spans[s].byte_start;
        uint32_t be = eng->spans[s].byte_end;
        if (bs >= be || (size_t)be > eng->doc_len) continue;
        size_t slen = (size_t)(be - bs);
        if (s > 0u) {
            if (out_buf) {
                if (pos + 1u >= out_cap) {
                    pthread_rwlock_unlock(&eng->rwlock);
                    return -1;
                }
                out_buf[pos] = '\n';
            }
            pos++;
        }
        if (out_buf) {
            if (pos + slen >= out_cap) {
                pthread_rwlock_unlock(&eng->rwlock);
                return -1;
            }
            memcpy(out_buf + pos, eng->doc_buf + bs, slen);
        }
        pos += slen;
    }
    if (out_buf && out_cap > 0u) {
        out_buf[(pos < out_cap) ? pos : (out_cap - 1u)] = '\0';
    }
    *out_written = pos;

    pthread_rwlock_unlock(&eng->rwlock);
    return 0;
}

int q4_skv_read_doc_slice(q4_skv_engine_t *eng,
                          uint32_t byte_start,
                          uint32_t byte_end,
                          char *out_buf,
                          size_t out_cap,
                          size_t *out_written) {
    if (!eng || !out_written) return -1;
    *out_written = 0u;
    if (byte_start > byte_end) return -1;

    pthread_rwlock_rdlock(&eng->rwlock);
    if ((size_t)byte_end > eng->doc_len) {
        pthread_rwlock_unlock(&eng->rwlock);
        return -1;
    }
    size_t slen = (size_t)(byte_end - byte_start);
    if (out_buf) {
        if (slen + 1u > out_cap) {
            pthread_rwlock_unlock(&eng->rwlock);
            return -1;
        }
        if (slen > 0u && eng->doc_buf) {
            memcpy(out_buf, eng->doc_buf + byte_start, slen);
        }
        out_buf[slen] = '\0';
    }
    *out_written = slen;
    pthread_rwlock_unlock(&eng->rwlock);
    return 0;
}

/* =========================================================================
 * 9. Fail-Closed IEEE CRC32 Snapshot Serialization ("Q4SK")
 * ========================================================================= */

static size_t skv_snap_payload_bytes(const q4_skv_engine_t *eng) {
    /* Payload layout:
     *   [156 B] Bloom (144 B bits + 3 x u32)
     *   [num_spans * 28 B] Spans
     *   [spill_dir_count * (28 B entry + 1 B key_len + key_len B norm)] */
    size_t bytes = Q4_SKV_BLOOM_BYTES + 12u;
    bytes += (size_t)eng->num_spans * 28u;
    const skv_engine_full_t *ef = (const skv_engine_full_t *)eng;
    for (uint32_t i = 0u; i < eng->spill_dir_count; ++i) {
        bytes += 29u + (size_t)ef->spill_keys[i].len;
    }
    return bytes;
}

size_t q4_skv_snapshot_size(q4_skv_engine_t *eng) {
    if (!eng) return 0u;
    pthread_rwlock_rdlock(&eng->rwlock);
    size_t total = SKV_SNAP_HEADER_BYTES + skv_snap_payload_bytes(eng);
    pthread_rwlock_unlock(&eng->rwlock);
    return total;
}

int q4_skv_snapshot_save(q4_skv_engine_t *eng,
                         uint8_t *out_buf,
                         size_t out_cap,
                         size_t *out_written) {
    if (!eng || !out_buf || !out_written) return -1;
    *out_written = 0u;

    pthread_rwlock_rdlock(&eng->rwlock);
    const size_t payload_len = skv_snap_payload_bytes(eng);
    const size_t total_len = SKV_SNAP_HEADER_BYTES + payload_len;
    if (out_cap < total_len) {
        pthread_rwlock_unlock(&eng->rwlock);
        return -1;
    }

    uint8_t *p = out_buf + SKV_SNAP_HEADER_BYTES;
    /* Bloom (156 B) */
    memcpy(p, eng->bloom.bits, Q4_SKV_BLOOM_BYTES);
    p += Q4_SKV_BLOOM_BYTES;
    skv_write_u32_le(p, eng->bloom.inserted_count); p += 4u;
    skv_write_u32_le(p, eng->bloom.bit_popcount);   p += 4u;
    skv_write_u32_le(p, eng->bloom.flags);          p += 4u;

    /* Spans */
    for (uint32_t i = 0u; i < eng->num_spans; ++i) {
        skv_write_u32_le(p, eng->spans[i].tok_start);                  p += 4u;
        skv_write_u32_le(p, eng->spans[i].tok_end);                    p += 4u;
        skv_write_u32_le(p, eng->spans[i].byte_start);                 p += 4u;
        skv_write_u32_le(p, eng->spans[i].byte_end);                   p += 4u;
        skv_write_u32_le(p, skv_float_to_bits(eng->spans[i].score));   p += 4u;
        skv_write_u32_le(p, skv_float_to_bits(eng->spans[i].gdn_peak));p += 4u;
        skv_write_u32_le(p, (uint32_t)eng->spans[i].kind);             p += 4u;
    }

    /* Spill directory + normalized keys */
    const skv_engine_full_t *ef = (const skv_engine_full_t *)eng;
    for (uint32_t i = 0u; i < eng->spill_dir_count; ++i) {
        skv_write_u64_le(p, eng->spill_dir[i].symbol_hash);                p += 8u;
        skv_write_u32_le(p, eng->spill_dir[i].byte_start);                 p += 4u;
        skv_write_u32_le(p, eng->spill_dir[i].byte_end);                   p += 4u;
        skv_write_u32_le(p, eng->spill_dir[i].tok_start);                  p += 4u;
        skv_write_u32_le(p, eng->spill_dir[i].tok_end);                    p += 4u;
        skv_write_u32_le(p, skv_float_to_bits(eng->spill_dir[i].salience));p += 4u;
        uint8_t klen = ef->spill_keys[i].len;
        *p++ = klen;
        if (klen > 0u) {
            memcpy(p, ef->spill_keys[i].norm, klen);
            p += klen;
        }
    }

    const uint32_t payload_crc = q4_skv_crc32(out_buf + SKV_SNAP_HEADER_BYTES, payload_len);

    /* Header (48 B, header_crc covers bytes 0..43) */
    uint8_t *h = out_buf;
    skv_write_u32_le(h + 0u,  Q4_SKV_SNAP_MAGIC);
    skv_write_u32_le(h + 4u,  Q4_SKV_SNAP_VERSION);
    skv_write_u32_le(h + 8u,  eng->doc_tokens);
    skv_write_u32_le(h + 12u, eng->active_tokens);
    skv_write_u32_le(h + 16u, eng->num_spans);
    skv_write_u32_le(h + 20u, eng->spill_dir_count);
    skv_write_u32_le(h + 24u, eng->spill_dir_overflowed ? 1u : 0u);
    skv_write_u32_le(h + 28u, skv_float_to_bits(eng->noise_shed_ratio));
    skv_write_u32_le(h + 32u, (uint32_t)payload_len);
    skv_write_u32_le(h + 36u, payload_crc);
    skv_write_u32_le(h + 40u, eng->cfg.max_salient_tokens);
    const uint32_t hdr_crc = q4_skv_crc32(h, 44u);
    skv_write_u32_le(h + 44u, hdr_crc);

    *out_written = total_len;
    pthread_rwlock_unlock(&eng->rwlock);
    return 0;
}

int q4_skv_snapshot_load(q4_skv_engine_t *eng,
                         const uint8_t *buf,
                         size_t buf_len) {
    if (!eng || !buf || buf_len < SKV_SNAP_HEADER_BYTES) return -1;

    /* Fail-closed header validation BEFORE taking write lock or mutating state */
    const uint32_t magic = skv_read_u32_le(buf + 0u);
    const uint32_t ver   = skv_read_u32_le(buf + 4u);
    if (magic != Q4_SKV_SNAP_MAGIC || ver != Q4_SKV_SNAP_VERSION) return -1;

    const uint32_t expect_hcrc = skv_read_u32_le(buf + 44u);
    if (q4_skv_crc32(buf, 44u) != expect_hcrc) return -1;

    const uint32_t doc_tokens   = skv_read_u32_le(buf + 8u);
    const uint32_t active_toks  = skv_read_u32_le(buf + 12u);
    const uint32_t num_spans    = skv_read_u32_le(buf + 16u);
    const uint32_t spill_cnt    = skv_read_u32_le(buf + 20u);
    const uint32_t ovf_flag     = skv_read_u32_le(buf + 24u);
    const float    shed_ratio   = skv_bits_to_float(skv_read_u32_le(buf + 28u));
    const uint32_t payload_len  = skv_read_u32_le(buf + 32u);
    const uint32_t expect_pcrc  = skv_read_u32_le(buf + 36u);
    const uint32_t snap_budget  = skv_read_u32_le(buf + 40u);

    if (num_spans > Q4_SKV_MAX_SPANS + 2u) return -1;
    if (spill_cnt > Q4_SKV_MAX_SPILL_ENTRIES) return -1;
    if (ovf_flag > 1u) return -1;
    if (!isfinite(shed_ratio) || shed_ratio < 0.0f || shed_ratio > 1.0f) return -1;
    if (snap_budget == 0u || active_toks > snap_budget) return -1;
    if ((size_t)payload_len != buf_len - SKV_SNAP_HEADER_BYTES) return -1;
    if (payload_len < Q4_SKV_BLOOM_BYTES + 12u) return -1;
    if (q4_skv_crc32(buf + SKV_SNAP_HEADER_BYTES, (size_t)payload_len) != expect_pcrc) {
        return -1;
    }

    /* Parse into local staging structs first (100% fail-closed!) */
    q4_skv_bloom_t       st_bloom;
    q4_skv_span_t        st_spans[Q4_SKV_MAX_SPANS + 2u];
    q4_skv_spill_entry_t st_spill[Q4_SKV_MAX_SPILL_ENTRIES];
    skv_spill_key_t      st_keys[Q4_SKV_MAX_SPILL_ENTRIES];
    memset(&st_bloom, 0, sizeof(st_bloom));
    memset(st_spans, 0, sizeof(st_spans));
    memset(st_spill, 0, sizeof(st_spill));
    memset(st_keys, 0, sizeof(st_keys));

    const uint8_t *p = buf + SKV_SNAP_HEADER_BYTES;
    const uint8_t *end = buf + buf_len;

    if ((size_t)(end - p) < Q4_SKV_BLOOM_BYTES + 12u) return -1;
    memcpy(st_bloom.bits, p, Q4_SKV_BLOOM_BYTES);
    p += Q4_SKV_BLOOM_BYTES;
    st_bloom.inserted_count = skv_read_u32_le(p); p += 4u;
    st_bloom.bit_popcount   = skv_read_u32_le(p); p += 4u;
    st_bloom.flags          = skv_read_u32_le(p); p += 4u;

    /* Recompute exact popcount to prevent forged popcount bypassing saturation fuse */
    uint32_t true_pop = 0u;
    for (uint32_t i = 0u; i < Q4_SKV_BLOOM_BYTES; ++i) {
        true_pop += skv_popcount8(st_bloom.bits[i]);
    }
    if (true_pop != st_bloom.bit_popcount) return -1;
    if (true_pop > Q4_SKV_BLOOM_SAT_BITS) {
        st_bloom.flags |= Q4_SKV_BLOOM_FLAG_SATURATED;
    }

    if ((size_t)(end - p) < (size_t)num_spans * 28u) return -1;
    uint64_t sum_span_toks = 0ULL;
    for (uint32_t i = 0u; i < num_spans; ++i) {
        st_spans[i].tok_start  = skv_read_u32_le(p); p += 4u;
        st_spans[i].tok_end    = skv_read_u32_le(p); p += 4u;
        st_spans[i].byte_start = skv_read_u32_le(p); p += 4u;
        st_spans[i].byte_end   = skv_read_u32_le(p); p += 4u;
        st_spans[i].score      = skv_bits_to_float(skv_read_u32_le(p)); p += 4u;
        st_spans[i].gdn_peak   = skv_bits_to_float(skv_read_u32_le(p)); p += 4u;
        uint32_t kind_u        = skv_read_u32_le(p); p += 4u;
        if (st_spans[i].tok_start > st_spans[i].tok_end ||
            st_spans[i].byte_start > st_spans[i].byte_end ||
            st_spans[i].tok_end > doc_tokens ||
            !isfinite(st_spans[i].score) || !isfinite(st_spans[i].gdn_peak) ||
            kind_u > (uint32_t)Q4_SKV_SPAN_RECENT) {
            return -1;
        }
        if (i > 0u && (st_spans[i].tok_start < st_spans[i - 1u].tok_end ||
                       st_spans[i].byte_start < st_spans[i - 1u].byte_end)) {
            return -1; /* Reject overlapping or out-of-order spans */
        }
        sum_span_toks += (uint64_t)(st_spans[i].tok_end - st_spans[i].tok_start);
        st_spans[i].kind = (q4_skv_span_kind_t)kind_u;
    }
    if (sum_span_toks > (uint64_t)active_toks) return -1;

    for (uint32_t i = 0u; i < spill_cnt; ++i) {
        if ((size_t)(end - p) < 29u) return -1;
        st_spill[i].symbol_hash = skv_read_u64_le(p); p += 8u;
        st_spill[i].byte_start  = skv_read_u32_le(p); p += 4u;
        st_spill[i].byte_end    = skv_read_u32_le(p); p += 4u;
        st_spill[i].tok_start   = skv_read_u32_le(p); p += 4u;
        st_spill[i].tok_end     = skv_read_u32_le(p); p += 4u;
        st_spill[i].salience    = skv_bits_to_float(skv_read_u32_le(p)); p += 4u;
        uint8_t klen            = *p++;
        if (klen > Q4_SKV_MAX_SYMBOL_NORM_LEN || (size_t)(end - p) < (size_t)klen ||
            st_spill[i].byte_start > st_spill[i].byte_end ||
            st_spill[i].tok_start > st_spill[i].tok_end ||
            !isfinite(st_spill[i].salience)) {
            return -1;
        }
        if (klen > 0u) {
            memcpy(st_keys[i].norm, p, klen);
            p += klen;
        }
        st_keys[i].norm[klen] = '\0';
        st_keys[i].len = klen;
    }
    if (p != end) return -1; /* Reject trailing garbage */

    /* Validate against target engine's own budget & commit atomically under write lock */
    skv_engine_full_t *ef = (skv_engine_full_t *)eng;
    pthread_rwlock_wrlock(&eng->rwlock);
    if (active_toks > eng->cfg.max_salient_tokens ||
        num_spans > eng->cfg.max_spans + 2u) {
        pthread_rwlock_unlock(&eng->rwlock);
        return -1;
    }

    /* Clear any stale prior document bytes, block index, frequency sketch, and active
     * symbol set (snapshots serialize the compact O(1) register, not raw doc_buf). */
    eng->doc_len = 0u;
    if (eng->doc_buf) eng->doc_buf[0] = '\0';
    eng->num_blocks = 0u;
    memset(eng->freq_sketch, 0, sizeof(eng->freq_sketch));
    skv_active_set_clear(eng);

    eng->doc_tokens           = doc_tokens;
    eng->active_tokens        = active_toks;
    eng->num_spans            = num_spans;
    eng->spill_dir_count      = spill_cnt;
    eng->spill_dir_overflowed = (ovf_flag != 0u);
    eng->noise_shed_ratio     = shed_ratio;
    eng->bloom                = st_bloom;
    memcpy(eng->spans, st_spans, (size_t)num_spans * sizeof(q4_skv_span_t));
    memcpy(eng->spill_dir, st_spill, (size_t)spill_cnt * sizeof(q4_skv_spill_entry_t));
    memcpy(ef->spill_keys, st_keys, (size_t)spill_cnt * sizeof(skv_spill_key_t));
    pthread_rwlock_unlock(&eng->rwlock);
    return 0;
}
