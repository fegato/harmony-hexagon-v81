/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_quran_verify.c - Harmony V8 100%-Offline Canonical Hafs Uthmani Quran
 *                     Verification, Alignment & Lookup Engine (Pure ISO C11)
 *
 * Zero external dependencies:
 *   - Clean-room FIPS 180-4 SHA-256 verifier
 *   - Clean-room RFC 1950/1951 zlib/DEFLATE inflater with Adler-32 verification
 *   - Immutable dual-skeleton (Uthmani + Imla'ei) 3-gram & 2-gram inverted index
 *   - Banded Needleman-Wunsch edit-distance aligner with fail-closed gates
 *   - Per-word, per-letter, per-harakah, per-waqf canonical diff generator
 *   - Dual-skeleton BM25 (b=0.24) offline Arabic search across all 6,236 ayahs
 */
#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#include "q4_quran_verify.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. Little-Endian Readers & Clean-Room FIPS 180-4 SHA-256
 * ========================================================================= */

static uint16_t qv_rd16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8u));
}

static uint32_t qv_rd32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static uint32_t qv_rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

static void qv_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bit_len = (uint64_t)len * 8ULL;
    size_t total_blocks = ((len + 9u) + 63u) / 64u;

    for (size_t blk = 0u; blk < total_blocks; blk++) {
        uint8_t block[64];
        size_t off = blk * 64u;
        memset(block, 0, sizeof(block));
        if (off < len) {
            size_t avail = len - off;
            size_t take = (avail > 64u) ? 64u : avail;
            memcpy(block, data + off, take);
            if (avail < 64u) {
                block[avail] = 0x80u;
            }
        } else if (off == len) {
            block[0] = 0x80u;
        }
        if (blk + 1u == total_blocks) {
            for (int i = 0; i < 8; i++) {
                block[63 - i] = (uint8_t)((bit_len >> (unsigned)(i * 8)) & 0xFFu);
            }
        }

        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)block[i * 4] << 24u) |
                   ((uint32_t)block[i * 4 + 1] << 16u) |
                   ((uint32_t)block[i * 4 + 2] << 8u) |
                   ((uint32_t)block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = qv_rotr32(w[i - 15], 7u) ^ qv_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            uint32_t s1 = qv_rotr32(w[i - 2], 17u) ^ qv_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = qv_rotr32(e, 6u) ^ qv_rotr32(e, 11u) ^ qv_rotr32(e, 25u);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = qv_rotr32(a, 2u) ^ qv_rotr32(a, 13u) ^ qv_rotr32(a, 22u);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    for (int i = 0; i < 8; i++) {
        out[i * 4 + 0] = (uint8_t)((h[i] >> 24u) & 0xFFu);
        out[i * 4 + 1] = (uint8_t)((h[i] >> 16u) & 0xFFu);
        out[i * 4 + 2] = (uint8_t)((h[i] >> 8u) & 0xFFu);
        out[i * 4 + 3] = (uint8_t)(h[i] & 0xFFu);
    }
}

/* =========================================================================
 * 2. Clean-Room RFC 1950 / RFC 1951 Zlib / DEFLATE Inflater (Zero -lz!)
 * ========================================================================= */

typedef struct qv_zbit {
    const uint8_t *src;
    size_t         len;
    size_t         pos;
    uint32_t       bitbuf;
    unsigned       nbits;
} qv_zbit_t;

typedef struct qv_zhuff {
    uint16_t count[16];
    uint16_t sym[288];
    unsigned max_sym;
} qv_zhuff_t;

static bool qv_zbit_read(qv_zbit_t *b, unsigned n, uint32_t *out) {
    while (b->nbits < n) {
        if (b->pos >= b->len) return false;
        b->bitbuf |= ((uint32_t)b->src[b->pos++]) << b->nbits;
        b->nbits += 8u;
    }
    *out = b->bitbuf & ((1u << n) - 1u);
    b->bitbuf >>= n;
    b->nbits -= n;
    return true;
}

static void qv_zbit_align_byte(qv_zbit_t *b) {
    unsigned drop = b->nbits & 7u;
    b->bitbuf >>= drop;
    b->nbits -= drop;
}

static bool qv_zhuff_build(qv_zhuff_t *h, const uint8_t *lens, unsigned nsyms) {
    uint16_t offs[16];
    int left = 1;
    memset(h->count, 0, sizeof(h->count));
    h->max_sym = nsyms;

    for (unsigned i = 0u; i < nsyms; i++) {
        if (lens[i] > 15u) return false;
        h->count[lens[i]]++;
    }
    if (h->count[0] == nsyms) {
        return true; /* empty tree allowed in RFC 1951 (e.g. unused dist tree) */
    }
    for (unsigned len = 1u; len <= 15u; len++) {
        left <<= 1;
        left -= (int)h->count[len];
        if (left < 0) return false; /* over-subscribed */
    }
    offs[1] = 0u;
    for (unsigned len = 1u; len < 15u; len++) {
        offs[len + 1u] = (uint16_t)(offs[len] + h->count[len]);
    }
    for (unsigned sym = 0u; sym < nsyms; sym++) {
        if (lens[sym] != 0u) {
            unsigned idx = offs[lens[sym]]++;
            if (idx >= 288u) return false;
            h->sym[idx] = (uint16_t)sym;
        }
    }
    return true;
}

static bool qv_zhuff_decode(qv_zbit_t *b, const qv_zhuff_t *h, uint32_t *out_sym) {
    int code = 0;
    int first = 0;
    int index = 0;
    for (unsigned len = 1u; len <= 15u; len++) {
        uint32_t bit = 0u;
        if (!qv_zbit_read(b, 1u, &bit)) return false;
        code |= (int)bit;
        int cnt = (int)h->count[len];
        if (code - cnt < first) {
            unsigned idx = (unsigned)(index + (code - first));
            if (idx >= 288u) return false;
            *out_sym = h->sym[idx];
            return true;
        }
        index += cnt;
        first += cnt;
        first <<= 1;
        code <<= 1;
    }
    return false;
}

static uint32_t qv_adler32(const uint8_t *data, size_t len) {
    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    for (size_t i = 0u; i < len; i++) {
        s1 += data[i];
        if (s1 >= 65521u) s1 -= 65521u;
        s2 += s1;
        if (s2 >= 65521u) s2 -= 65521u;
    }
    return (s2 << 16u) | s1;
}

static bool qv_zlib_inflate_exact(const uint8_t *src, size_t src_len,
                                  uint8_t *dst, size_t expected_len) {
    static const uint16_t k_len_base[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258
    };
    static const uint8_t k_len_ext[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0
    };
    static const uint16_t k_dist_base[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
        8193, 12289, 16385, 24577
    };
    static const uint8_t k_dist_ext[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13
    };
    static const uint8_t k_cl_order[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15
    };

    if (!src || !dst || src_len < 6u) return false;

    /* RFC 1950 zlib header check */
    uint8_t cmf = src[0];
    uint8_t flg = src[1];
    if ((cmf & 0x0Fu) != 8u) return false;
    if ((cmf >> 4u) > 7u) return false;
    if (((((uint32_t)cmf << 8u) | (uint32_t)flg) % 31u) != 0u) return false;
    if ((flg & 0x20u) != 0u) return false; /* preset dict unsupported */

    qv_zbit_t b;
    b.src = src + 2u;
    b.len = src_len - 6u; /* exclude 2-byte header and 4-byte trailing Adler-32 */
    b.pos = 0u;
    b.bitbuf = 0u;
    b.nbits = 0u;

    size_t out_pos = 0u;
    uint32_t bfinal = 0u;

    do {
        uint32_t btype = 0u;
        if (!qv_zbit_read(&b, 1u, &bfinal) || !qv_zbit_read(&b, 2u, &btype)) {
            return false;
        }
        if (btype == 0u) {
            /* Stored uncompressed block */
            uint32_t blen = 0u, nlen = 0u;
            qv_zbit_align_byte(&b);
            if (!qv_zbit_read(&b, 16u, &blen) || !qv_zbit_read(&b, 16u, &nlen)) {
                return false;
            }
            if ((blen ^ 0xFFFFu) != nlen) return false;
            /* Rewind any buffered whole bytes into src stream */
            while (b.nbits >= 8u) {
                b.pos--;
                b.nbits -= 8u;
            }
            b.bitbuf = 0u;
            b.nbits = 0u;
            if (blen > b.len - b.pos || blen > expected_len - out_pos) return false;
            if (blen > 0u) {
                memcpy(dst + out_pos, b.src + b.pos, blen);
                b.pos += blen;
                out_pos += blen;
            }
        } else if (btype == 1u || btype == 2u) {
            qv_zhuff_t litlen_h, dist_h;
            uint8_t lengths[320];
            if (btype == 1u) {
                for (unsigned i = 0u; i <= 143u; i++) lengths[i] = 8u;
                for (unsigned i = 144u; i <= 255u; i++) lengths[i] = 9u;
                for (unsigned i = 256u; i <= 279u; i++) lengths[i] = 7u;
                for (unsigned i = 280u; i <= 287u; i++) lengths[i] = 8u;
                if (!qv_zhuff_build(&litlen_h, lengths, 288u)) return false;
                for (unsigned i = 0u; i < 30u; i++) lengths[i] = 5u;
                if (!qv_zhuff_build(&dist_h, lengths, 30u)) return false;
            } else {
                uint32_t hlit = 0u, hdist = 0u, hclen = 0u;
                uint8_t cl_lens[19];
                qv_zhuff_t cl_h;
                if (!qv_zbit_read(&b, 5u, &hlit) ||
                    !qv_zbit_read(&b, 5u, &hdist) ||
                    !qv_zbit_read(&b, 4u, &hclen)) {
                    return false;
                }
                hlit += 257u;
                hdist += 1u;
                hclen += 4u;
                if (hlit > 286u || hdist > 30u || hclen > 19u) return false;
                memset(cl_lens, 0, sizeof(cl_lens));
                for (unsigned i = 0u; i < hclen; i++) {
                    uint32_t v = 0u;
                    if (!qv_zbit_read(&b, 3u, &v)) return false;
                    cl_lens[k_cl_order[i]] = (uint8_t)v;
                }
                if (!qv_zhuff_build(&cl_h, cl_lens, 19u)) return false;

                unsigned total = hlit + hdist;
                unsigned idx = 0u;
                while (idx < total) {
                    uint32_t sym = 0u;
                    if (!qv_zhuff_decode(&b, &cl_h, &sym)) return false;
                    if (sym < 16u) {
                        lengths[idx++] = (uint8_t)sym;
                    } else {
                        uint8_t rep_val = 0u;
                        uint32_t extra = 0u;
                        unsigned rep_cnt = 0u;
                        if (sym == 16u) {
                            if (idx == 0u || !qv_zbit_read(&b, 2u, &extra)) return false;
                            rep_val = lengths[idx - 1u];
                            rep_cnt = 3u + extra;
                        } else if (sym == 17u) {
                            if (!qv_zbit_read(&b, 3u, &extra)) return false;
                            rep_val = 0u;
                            rep_cnt = 3u + extra;
                        } else if (sym == 18u) {
                            if (!qv_zbit_read(&b, 7u, &extra)) return false;
                            rep_val = 0u;
                            rep_cnt = 11u + extra;
                        } else {
                            return false;
                        }
                        if (idx + rep_cnt > total) return false;
                        while (rep_cnt-- > 0u) {
                            lengths[idx++] = rep_val;
                        }
                    }
                }
                if (lengths[256] == 0u) return false; /* EOB must have code */
                if (!qv_zhuff_build(&litlen_h, lengths, hlit)) return false;
                if (!qv_zhuff_build(&dist_h, lengths + hlit, hdist)) return false;
            }

            for (;;) {
                uint32_t sym = 0u;
                if (!qv_zhuff_decode(&b, &litlen_h, &sym)) return false;
                if (sym < 256u) {
                    if (out_pos >= expected_len) return false;
                    dst[out_pos++] = (uint8_t)sym;
                } else if (sym == 256u) {
                    break;
                } else {
                    if (sym > 285u) return false;
                    unsigned lidx = sym - 257u;
                    uint32_t lext = 0u;
                    if (k_len_ext[lidx] > 0u && !qv_zbit_read(&b, k_len_ext[lidx], &lext)) {
                        return false;
                    }
                    size_t match_len = (size_t)k_len_base[lidx] + (size_t)lext;
                    uint32_t dsym = 0u;
                    if (!qv_zhuff_decode(&b, &dist_h, &dsym) || dsym >= 30u) return false;
                    uint32_t dext = 0u;
                    if (k_dist_ext[dsym] > 0u && !qv_zbit_read(&b, k_dist_ext[dsym], &dext)) {
                        return false;
                    }
                    size_t dist = (size_t)k_dist_base[dsym] + (size_t)dext;
                    if (dist == 0u || dist > out_pos || match_len > expected_len - out_pos) {
                        return false;
                    }
                    for (size_t k = 0u; k < match_len; k++) {
                        dst[out_pos] = dst[out_pos - dist];
                        out_pos++;
                    }
                }
            }
        } else {
            return false; /* reserved btype == 3 */
        }
    } while (!bfinal);

    if (out_pos != expected_len) return false;

    /* Verify trailing big-endian Adler-32 checksum */
    uint32_t expect_adler = ((uint32_t)src[src_len - 4u] << 24u) |
                            ((uint32_t)src[src_len - 3u] << 16u) |
                            ((uint32_t)src[src_len - 2u] << 8u) |
                            ((uint32_t)src[src_len - 1u]);
    if (qv_adler32(dst, out_pos) != expect_adler) return false;
    return true;
}

/* =========================================================================
 * 3. UTF-8 Decoder, Dual-Skeleton Normalizer & Exact Grapheme Diff Engine
 * ========================================================================= */

#define QV_SKEL_CAP         48u
#define QV_HASH_BUCKETS     131072u /* Power of 2 */
#define QV_HASH_MASK        (QV_HASH_BUCKETS - 1u)
#define QV_MAX_QUERY_WORDS  512u
#define QV_MAX_GRAPHEMES    48u

static size_t qv_utf8_decode(const char *s, size_t len, size_t pos,
                             uint32_t *out_cp, bool *out_ok) {
    *out_ok = false;
    *out_cp = 0xFFFDu;
    if (pos >= len) return 0u;
    unsigned char b0 = (unsigned char)s[pos];
    if (b0 < 0x80u) { *out_cp = b0; *out_ok = true; return 1u; }
    if ((b0 & 0xE0u) == 0xC0u) {
        if (pos + 2u > len) return 1u;
        unsigned char b1 = (unsigned char)s[pos + 1u];
        if ((b1 & 0xC0u) != 0x80u) return 1u;
        uint32_t cp = (((uint32_t)(b0 & 0x1Fu)) << 6u) | (uint32_t)(b1 & 0x3Fu);
        if (cp < 0x80u) return 1u;
        *out_cp = cp; *out_ok = true; return 2u;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if (pos + 3u > len) return 1u;
        unsigned char b1 = (unsigned char)s[pos + 1u];
        unsigned char b2 = (unsigned char)s[pos + 2u];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return 1u;
        uint32_t cp = (((uint32_t)(b0 & 0x0Fu)) << 12u) |
                      (((uint32_t)(b1 & 0x3Fu)) << 6u) | (uint32_t)(b2 & 0x3Fu);
        if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return 1u;
        *out_cp = cp; *out_ok = true; return 3u;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if (pos + 4u > len) return 1u;
        unsigned char b1 = (unsigned char)s[pos + 1u];
        unsigned char b2 = (unsigned char)s[pos + 2u];
        unsigned char b3 = (unsigned char)s[pos + 3u];
        if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 1u;
        uint32_t cp = (((uint32_t)(b0 & 0x07u)) << 18u) |
                      (((uint32_t)(b1 & 0x3Fu)) << 12u) |
                      (((uint32_t)(b2 & 0x3Fu)) << 6u) | (uint32_t)(b3 & 0x3Fu);
        if (cp < 0x10000u || cp > 0x10FFFFu) return 1u;
        *out_cp = cp; *out_ok = true; return 4u;
    }
    return 1u;
}

static bool qv_is_waqf_cp(uint32_t cp) {
    return (cp >= 0x06D6u && cp <= 0x06DCu);
}

static bool qv_is_ws(uint32_t cp) {
    return (cp == 0x20u || cp == 0x09u || cp == 0x0Au || cp == 0x0Bu ||
            cp == 0x0Cu || cp == 0x0Du || cp == 0x00A0u ||
            (cp >= 0x2000u && cp <= 0x200Bu) || cp == 0xFEFFu);
}

static bool qv_is_digit(uint32_t cp) {
    return ((cp >= 0x0030u && cp <= 0x0039u) ||
            (cp >= 0x0660u && cp <= 0x0669u) ||
            (cp >= 0x06F0u && cp <= 0x06F9u));
}

static bool qv_is_structural(uint32_t cp) {
    return (cp == 0x06DDu || cp == 0x06DEu ||
            cp == 0xFD3Eu || cp == 0xFD3Fu);
}

static bool qv_is_mark(uint32_t cp) {
    if (cp >= 0x064Bu && cp <= 0x065Fu) return true;
    if (cp == 0x0670u) return true;
    if (cp >= 0x06DFu && cp <= 0x06EDu && cp != 0x06E9u) return true;
    if (cp >= 0x0610u && cp <= 0x061Au) return true;
    if (cp >= 0x0898u && cp <= 0x089Fu) return true;
    if (cp >= 0x08CAu && cp <= 0x08FFu) return true;
    return false;
}

static bool qv_is_arabic_base(uint32_t cp) {
    if (cp == 0x0640u || qv_is_waqf_cp(cp) || qv_is_mark(cp) || qv_is_structural(cp)) {
        return false;
    }
    return ((cp >= 0x0621u && cp <= 0x063Au) ||
            (cp >= 0x0641u && cp <= 0x064Au) ||
            cp == 0x0671u ||
            (cp >= 0x0672u && cp <= 0x06D3u) ||
            (cp >= 0x0870u && cp <= 0x088Eu));
}

static char qv_map_base_skel(uint32_t cp) {
    switch (cp) {
        case 0x0622u: case 0x0623u: case 0x0625u: case 0x0627u: case 0x0671u: return 'A';
        case 0x0621u: return 'Q';
        case 0x0628u: return 'b';
        case 0x0629u: case 0x0647u: return 'h';
        case 0x062Au: return 't';
        case 0x062Bu: return 'v';
        case 0x062Cu: return 'j';
        case 0x062Du: return 'H';
        case 0x062Eu: return 'x';
        case 0x062Fu: return 'd';
        case 0x0630u: return 'V';
        case 0x0631u: return 'r';
        case 0x0632u: return 'z';
        case 0x0633u: return 's';
        case 0x0634u: return 'S';
        case 0x0635u: return 'C';
        case 0x0636u: return 'D';
        case 0x0637u: return 'T';
        case 0x0638u: return 'Z';
        case 0x0639u: return 'E';
        case 0x063Au: return 'g';
        case 0x0641u: return 'f';
        case 0x0642u: return 'q';
        case 0x0643u: case 0x06A9u: return 'k';
        case 0x0644u: return 'l';
        case 0x0645u: return 'm';
        case 0x0646u: return 'n';
        case 0x0648u: case 0x0624u: return 'w';
        case 0x0649u: case 0x064Au: case 0x0626u: case 0x06CCu: return 'y';
        default: return 0;
    }
}

/* Helper: scan all contiguous combining marks after U+0640 Tatweel for Hamza Above/Below
 * (handles BOTH U+0640+U+0654+vowel and Unicode canonical CCC order U+0640+vowel+U+0654). */
static bool qv_tatweel_has_hamza_mark(const char *s, size_t len, size_t after_pos) {
    size_t p = after_pos;
    while (p < len) {
        uint32_t ncp = 0u;
        bool nok = false;
        size_t nadv = qv_utf8_decode(s, len, p, &ncp, &nok);
        if (nadv == 0u || !nok) break;
        if (ncp == 0x0654u || ncp == 0x0655u) return true;
        if (ncp == 0x2060u || qv_is_mark(ncp)) {
            p += nadv;
            continue;
        }
        break;
    }
    return false;
}

/* Build both Uthmani (`sk_uth`) and Imla'ei (`sk_iml`) 1-byte-per-letter skeletons. */
static void qv_build_skeletons(const char *tok, size_t tok_len,
                               char sk_uth[QV_SKEL_CAP], uint8_t *out_uth_len,
                               char sk_iml[QV_SKEL_CAP], uint8_t *out_iml_len) {
    uint8_t ul = 0u;
    uint8_t il = 0u;
    uint32_t last_base_cp = 0u;
    bool last_base_had_vowel = false;
    size_t pos = 0u;

    while (pos < tok_len) {
        uint32_t cp = 0u;
        bool ok = false;
        size_t adv = qv_utf8_decode(tok, tok_len, pos, &cp, &ok);
        if (adv == 0u) break;
        pos += adv;
        if (!ok) continue;

        if (cp == 0x0640u) {
            /* Tatweel `ـٔ` / `ـٕ` / canonical-CCC `ـَٔ` / `ـُٔ` / `ـِٔ` carries Hamza */
            if (qv_tatweel_has_hamza_mark(tok, tok_len, pos)) {
                if (ul + 1u < QV_SKEL_CAP) sk_uth[ul++] = 'Q';
                if (il + 1u < QV_SKEL_CAP) sk_iml[il++] = 'Q';
                last_base_cp = 0x0621u;
                last_base_had_vowel = false;
            }
            continue;
        }
        if (cp == 0x0670u) {
            /* Dagger Alif expansion in Imla'ei skeleton:
             * Only rewrite silent UNVOWELED Waw seat (`ٱلصَّلَوٰةَ` -> `AlSlAh`);
             * preserve voweled Waw (`صَلَوَٰتِهِمْ` 23:9 -> `SlwAthm` vs `صَلَاتِهِمْ` 70:34 -> `SlAthm`)! */
            if (last_base_cp == 0x0648u && !last_base_had_vowel && il > 0u && sk_iml[il - 1u] == 'w') {
                sk_iml[il - 1u] = 'A';
            } else if (last_base_cp == 0x0649u) {
                /* Word-final `عَلَىٰ`/`مُوسَىٰ` keeps `y` in Imla'ei; skip extra A */
            } else {
                if (il + 1u < QV_SKEL_CAP) sk_iml[il++] = 'A';
            }
            continue;
        }
        if (cp == 0x064Eu || cp == 0x064Fu || cp == 0x0650u ||
            cp == 0x064Bu || cp == 0x064Cu || cp == 0x064Du ||
            cp == 0x0651u || cp == 0x08F0u || cp == 0x08F1u || cp == 0x08F2u) {
            last_base_had_vowel = true;
            continue;
        }
        if (qv_is_arabic_base(cp)) {
            char m = qv_map_base_skel(cp);
            if (m != 0) {
                if (ul + 1u < QV_SKEL_CAP) sk_uth[ul++] = m;
                /* In Imla'ei skeleton, collapse `ءَ + ا` (`ءَامَنُوا۟`) -> `A` (matches `آمنوا`) */
                if (m == 'A' && il > 0u && sk_iml[il - 1u] == 'Q') {
                    sk_iml[il - 1u] = 'A';
                } else if (m == 'w' && il > 0u && sk_iml[il - 1u] == 'Q') {
                    /* `يَـُٔودُهُۥ` (`yQwdh`) -> `ywwdh` (matches Imla'ei `يؤوده`) */
                    sk_iml[il - 1u] = 'w';
                    if (il + 1u < QV_SKEL_CAP) sk_iml[il++] = 'w';
                } else {
                    if (il + 1u < QV_SKEL_CAP) sk_iml[il++] = m;
                }
                last_base_cp = cp;
                last_base_had_vowel = false;
            }
        }
    }
    sk_uth[ul] = '\0';
    sk_iml[il] = '\0';
    *out_uth_len = ul;
    *out_iml_len = il;
}

static uint32_t qv_fnv1a(const char *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0u; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h;
}

static uint32_t qv_hash_ngram3(uint32_t h0, uint32_t h1, uint32_t h2) {
    uint32_t h = h0;
    h ^= h1 + 0x9e3779b9u + (h << 6u) + (h >> 2u);
    h ^= h2 + 0x9e3779b9u + (h << 6u) + (h >> 2u);
    return h;
}

static uint32_t qv_hash_ngram2(uint32_t h0, uint32_t h1) {
    uint32_t h = h0 ^ 0x85ebca6bu;
    h ^= h1 + 0x9e3779b9u + (h << 6u) + (h >> 2u);
    return h;
}

/* =========================================================================
 * 4. Exact Word / Harakah / Waqf Comparison (Order-Invariant Combining Marks)
 * ========================================================================= */

typedef struct qv_norm_g {
    uint32_t base_cp;
    uint32_t marks;
} qv_norm_g_t;

static uint32_t qv_norm_mark_bit(uint32_t cp) {
    switch (cp) {
        case 0x064Eu: return (1u << 0);  /* Fatha */
        case 0x064Fu: return (1u << 1);  /* Damma */
        case 0x0650u: return (1u << 2);  /* Kasra */
        case 0x064Bu:
        case 0x08F0u: return (1u << 3);  /* Fathatan / Open Fathatan */
        case 0x064Cu:
        case 0x08F1u: return (1u << 4);  /* Dammatan / Open Dammatan */
        case 0x064Du:
        case 0x08F2u: return (1u << 5);  /* Kasratan / Open Kasratan */
        case 0x0651u: return (1u << 6);  /* Shadda */
        case 0x0652u:
        case 0x06E1u: return (1u << 7);  /* Sukun / Uthmani Sukun */
        case 0x0653u:
        case 0x06E4u: return (1u << 8);  /* Maddah */
        case 0x0670u: return (1u << 9);  /* Dagger Alif */
        case 0x0654u: return (1u << 10); /* Hamza above */
        case 0x0655u: return (1u << 11); /* Hamza below */
        case 0x06E5u: return (1u << 12); /* Small Waw */
        case 0x06E6u:
        case 0x06E7u: return (1u << 13); /* Small Yeh / Small High Yeh */
        case 0x06E2u: return (1u << 14); /* Small High Meem */
        case 0x06EDu: return (1u << 15); /* Small Low Meem */
        case 0x06DFu: return (1u << 16); /* Rounded Zero */
        case 0x06E0u: return (1u << 17); /* Rectangular Zero */
        case 0x06E8u: return (1u << 18); /* Small High Noon */
        case 0x06EAu: return (1u << 19); /* Imalah */
        case 0x06EBu: return (1u << 20); /* Ishmam */
        case 0x06ECu: return (1u << 21); /* Tasheel */
        case 0x06E3u: return (1u << 22); /* Small Low Seen */
        case 0x06DCu: return (1u << 23); /* Mid-word Small High Seen */
        default:      return (1u << 24);
    }
}

static size_t qv_parse_norm_graphemes(const char *s, size_t len, qv_norm_g_t out[QV_MAX_GRAPHEMES]) {
    size_t n = 0u;
    size_t pos = 0u;
    while (pos < len) {
        uint32_t cp = 0u;
        bool ok = false;
        size_t adv = qv_utf8_decode(s, len, pos, &cp, &ok);
        if (adv == 0u) break;
        pos += adv;
        if (!ok || cp == 0x2060u) continue;

        if (cp == 0x0640u) {
            /* Ignore decorative Tatweel `ـٰ`, preserve Tatweel Hamza seat `ـٔ`/`ـٕ`/`ـَٔ`/`ـُٔ`/`ـِٔ` */
            if (qv_tatweel_has_hamza_mark(s, len, pos)) {
                if (n < QV_MAX_GRAPHEMES) {
                    out[n].base_cp = 0x0621u;
                    out[n].marks = 0u;
                    n++;
                }
            }
            continue;
        }
        if (qv_is_mark(cp) || cp == 0x06DCu) {
            if (n > 0u) {
                /* Skip redundant Hamza-above mark right after Tatweel-Hamza seat */
                if (!(out[n - 1u].base_cp == 0x0621u && (cp == 0x0654u || cp == 0x0655u))) {
                    out[n - 1u].marks |= qv_norm_mark_bit(cp);
                }
            }
            continue;
        }
        if (qv_is_arabic_base(cp)) {
            if (n < QV_MAX_GRAPHEMES) {
                /* Preserve exact base codepoint (do NOT silently fold Farsi Yeh U+06CC -> U+064A
                 * in exact diffing; alignment skeleton handles U+06CC so it is reported as a diff). */
                uint32_t bcp = cp;
                uint32_t m = 0u;
                if (bcp == 0x0622u) {
                    /* Precomposed `آ` == `ا + U+0653` */
                    bcp = 0x0627u;
                    m = (1u << 8);
                }
                out[n].base_cp = bcp;
                out[n].marks = m;
                n++;
            }
        }
    }
    return n;
}

static q4_quran_diff_kind_t qv_compare_word_exact(const char *obs, size_t obs_len,
                                                  uint32_t obs_waqf, bool obs_sajdah,
                                                  const char *can, size_t can_len,
                                                  uint32_t can_waqf, bool can_sajdah,
                                                  uint32_t flags) {
    qv_norm_g_t og[QV_MAX_GRAPHEMES];
    qv_norm_g_t cg[QV_MAX_GRAPHEMES];
    size_t on = qv_parse_norm_graphemes(obs, obs_len, og);
    size_t cn = qv_parse_norm_graphemes(can, can_len, cg);

    if (on != cn) return Q4_QURAN_DIFF_LETTER;
    for (size_t i = 0u; i < on; i++) {
        if (og[i].base_cp != cg[i].base_cp) return Q4_QURAN_DIFF_LETTER;
    }
    for (size_t i = 0u; i < on; i++) {
        if (og[i].marks != cg[i].marks) return Q4_QURAN_DIFF_HARAKAH;
    }
    if ((flags & Q4_QURAN_VERIFY_FLAG_IGNORE_WAQF) == 0u &&
        (obs_waqf != can_waqf || obs_sajdah != can_sajdah)) {
        return Q4_QURAN_DIFF_WAQF;
    }
    return Q4_QURAN_DIFF_NONE;
}

/* Bounded Levenshtein edit distance on 1-byte skeletons */
static uint32_t qv_levenshtein(const char *a, size_t alen, const char *b, size_t blen) {
    uint8_t prev[QV_SKEL_CAP + 1u];
    uint8_t curr[QV_SKEL_CAP + 1u];
    if (alen > QV_SKEL_CAP) alen = QV_SKEL_CAP;
    if (blen > QV_SKEL_CAP) blen = QV_SKEL_CAP;
    for (size_t j = 0u; j <= blen; j++) prev[j] = (uint8_t)j;
    for (size_t i = 1u; i <= alen; i++) {
        curr[0] = (uint8_t)i;
        for (size_t j = 1u; j <= blen; j++) {
            uint8_t cost = (a[i - 1u] == b[j - 1u]) ? 0u : 1u;
            uint8_t del = (uint8_t)(prev[j] + 1u);
            uint8_t ins = (uint8_t)(curr[j - 1u] + 1u);
            uint8_t sub = (uint8_t)(prev[j - 1u] + cost);
            uint8_t m = (del < ins) ? del : ins;
            if (sub < m) m = sub;
            curr[j] = m;
        }
        memcpy(prev, curr, blen + 1u);
    }
    return (uint32_t)prev[blen];
}

/* =========================================================================
 * 5. Immutable DB & Dual-Skeleton Inverted Index Structures
 * ========================================================================= */

typedef struct qv_ayah_rec {
    uint16_t surah;
    uint16_t ayah;
    uint16_t page;
    uint8_t  juz;
    uint8_t  flags;
    uint32_t text_off; /* offset in raw_payload */
    uint32_t text_len;
    uint32_t first_word_idx;
    uint16_t word_count;
} qv_ayah_rec_t;

typedef struct qv_word_rec {
    uint32_t ayah_idx;
    uint16_t word_in_ayah; /* 1-based */
    uint16_t tok_len;
    uint16_t tok_len_with_trailing; /* includes attached/standalone trailing Waqf/Sajdah bytes */
    uint32_t tok_off;      /* offset in raw_payload */
    uint32_t trailing_waqf;
    uint32_t h_uth;
    uint32_t h_iml;
    uint8_t  uth_len;
    uint8_t  iml_len;
    bool     trailing_sajdah;
    char     sk_uth[QV_SKEL_CAP];
    char     sk_iml[QV_SKEL_CAP];
} qv_word_rec_t;

typedef struct qv_posting {
    uint32_t hash;
    uint32_t word_pos;
    uint32_t next; /* 1-based index into postings[], 0 = end */
} qv_posting_t;

typedef struct qv_hash_index {
    uint32_t     *heads; /* QV_HASH_BUCKETS entries (1-based into nodes, 0 = empty) */
    qv_posting_t *nodes;
    size_t        count;
    size_t        cap;
} qv_hash_index_t;

struct q4_quran_db {
    uint8_t              *raw_payload;
    size_t                raw_payload_len;
    uint8_t               raw_sha256[32];
    const char           *attribution;

    q4_quran_surah_meta_t *surahs;
    uint16_t               surah_count;
    uint16_t               page_count;
    uint16_t               sajdah_count;
    uint16_t               juz_count;

    qv_ayah_rec_t         *ayahs;
    uint32_t               ayah_count;

    qv_word_rec_t         *words;
    uint32_t               word_count;

    qv_hash_index_t        idx3; /* Dual-skeleton 3-gram index */
    qv_hash_index_t        idx2; /* Dual-skeleton 2-gram fallback index */
    float                  avg_ayah_words;
};

static void qv_hidx_free(qv_hash_index_t *idx) {
    if (!idx) return;
    free(idx->heads);
    free(idx->nodes);
    memset(idx, 0, sizeof(*idx));
}

static bool qv_hidx_init(qv_hash_index_t *idx, size_t init_cap) {
    memset(idx, 0, sizeof(*idx));
    idx->heads = (uint32_t *)calloc(QV_HASH_BUCKETS, sizeof(uint32_t));
    if (!idx->heads) return false;
    if (init_cap < 64u) init_cap = 64u;
    idx->nodes = (qv_posting_t *)malloc(init_cap * sizeof(qv_posting_t));
    if (!idx->nodes) {
        free(idx->heads);
        idx->heads = NULL;
        return false;
    }
    idx->cap = init_cap;
    idx->count = 0u;
    return true;
}

static bool qv_hidx_add(qv_hash_index_t *idx, uint32_t hash, uint32_t word_pos) {
    if (idx->count >= idx->cap) {
        size_t nc = idx->cap * 2u;
        if (nc > SIZE_MAX / sizeof(qv_posting_t)) return false;
        qv_posting_t *nn = (qv_posting_t *)realloc(idx->nodes, nc * sizeof(qv_posting_t));
        if (!nn) return false;
        idx->nodes = nn;
        idx->cap = nc;
    }
    uint32_t bucket = hash & QV_HASH_MASK;
    uint32_t node_id = (uint32_t)(idx->count + 1u);
    qv_posting_t *p = &idx->nodes[idx->count++];
    p->hash = hash;
    p->word_pos = word_pos;
    p->next = idx->heads[bucket];
    idx->heads[bucket] = node_id;
    return true;
}

/* Tokenize a UTF-8 string into words (skipping verse medallions/digits/standalone Waqf).
 * Sets `*out_truncated = true` if input contains more than `max_out` lexical words. */
typedef struct qv_tok_span {
    size_t   byte_start;
    size_t   byte_end;
    size_t   byte_end_with_trailing;
    uint32_t trailing_waqf;
    bool     trailing_sajdah;
} qv_tok_span_t;

static size_t qv_tokenize_spans(const char *s, size_t len,
                                qv_tok_span_t *out, size_t max_out,
                                bool *out_truncated) {
    size_t count = 0u;
    size_t pos = 0u;
    bool in_w = false;
    bool truncated = false;
    size_t ws = 0u, we = 0u;

    while (pos < len) {
        uint32_t cp = 0u;
        bool ok = false;
        size_t adv = qv_utf8_decode(s, len, pos, &cp, &ok);
        if (adv == 0u) break;
        if (!ok) {
            if (in_w) {
                if (count < max_out) {
                    out[count].byte_start = ws;
                    out[count].byte_end = we;
                    out[count].byte_end_with_trailing = we;
                    out[count].trailing_waqf = 0u;
                    out[count].trailing_sajdah = false;
                    count++;
                } else {
                    truncated = true;
                }
                in_w = false;
            }
            pos += adv;
            continue;
        }
        if (cp == 0x2060u) {
            pos += adv;
            continue;
        }
        if (cp == 0x06E9u) {
            /* Sajdah sign ۩ attaches to current/previous lexical word for exact fidelity */
            if (in_w) {
                if (count < max_out) {
                    out[count].byte_start = ws;
                    out[count].byte_end = we;
                    out[count].byte_end_with_trailing = pos + adv;
                    out[count].trailing_waqf = 0u;
                    out[count].trailing_sajdah = true;
                    count++;
                } else {
                    truncated = true;
                }
                in_w = false;
            } else if (count > 0u && !truncated) {
                out[count - 1u].trailing_sajdah = true;
                out[count - 1u].byte_end_with_trailing = pos + adv;
            }
            pos += adv;
            continue;
        }
        if (qv_is_ws(cp) || qv_is_structural(cp) || qv_is_digit(cp)) {
            if (in_w) {
                if (count < max_out) {
                    out[count].byte_start = ws;
                    out[count].byte_end = we;
                    out[count].byte_end_with_trailing = we;
                    out[count].trailing_waqf = 0u;
                    out[count].trailing_sajdah = false;
                    count++;
                } else {
                    truncated = true;
                }
                in_w = false;
            }
            pos += adv;
            continue;
        }
        if (qv_is_waqf_cp(cp)) {
            /* Mid-word U+06DC small high seen stays inside word */
            bool midword = false;
            if (cp == 0x06DCu && in_w && pos + adv < len) {
                uint32_t ncp = 0u;
                bool nok = false;
                (void)qv_utf8_decode(s, len, pos + adv, &ncp, &nok);
                if (nok && (qv_is_arabic_base(ncp) || qv_is_mark(ncp))) {
                    midword = true;
                }
            }
            if (midword) {
                we = pos + adv;
                pos += adv;
                continue;
            }
            if (in_w) {
                if (count < max_out) {
                    out[count].byte_start = ws;
                    out[count].byte_end = we;
                    out[count].byte_end_with_trailing = pos + adv;
                    out[count].trailing_waqf = cp;
                    out[count].trailing_sajdah = false;
                    count++;
                } else {
                    truncated = true;
                }
                in_w = false;
            } else if (count > 0u && !truncated && out[count - 1u].trailing_waqf == 0u) {
                out[count - 1u].trailing_waqf = cp;
                out[count - 1u].byte_end_with_trailing = pos + adv;
            }
            pos += adv;
            continue;
        }
        if (qv_is_arabic_base(cp) || cp == 0x0640u || qv_is_mark(cp)) {
            if (!in_w && qv_is_arabic_base(cp)) {
                in_w = true;
                ws = pos;
                we = pos + adv;
            } else if (in_w) {
                we = pos + adv;
            }
            pos += adv;
            continue;
        }
        if (in_w) {
            if (count < max_out) {
                out[count].byte_start = ws;
                out[count].byte_end = we;
                out[count].byte_end_with_trailing = we;
                out[count].trailing_waqf = 0u;
                out[count].trailing_sajdah = false;
                count++;
            } else {
                truncated = true;
            }
            in_w = false;
        }
        pos += adv;
    }
    if (in_w) {
        if (count < max_out) {
            out[count].byte_start = ws;
            out[count].byte_end = we;
            out[count].byte_end_with_trailing = we;
            out[count].trailing_waqf = 0u;
            out[count].trailing_sajdah = false;
            count++;
        } else {
            truncated = true;
        }
    }
    if (out_truncated) *out_truncated = truncated;
    return count;
}

/* =========================================================================
 * 6. HQUR v1 Pack Loader (Memory & Disk)
 * ========================================================================= */

void q4_quran_db_close(q4_quran_db_t *db) {
    if (!db) return;
    qv_hidx_free(&db->idx3);
    qv_hidx_free(&db->idx2);
    free(db->words);
    free(db->ayahs);
    free(db->surahs);
    free(db->raw_payload);
    free(db);
}

q4_quran_db_t *q4_quran_db_open_memory(const uint8_t *pack_bytes, size_t pack_len) {
    if (!pack_bytes || pack_len < Q4_HQUR_HEADER_BYTES || pack_len > Q4_HQUR_MAX_FILE_BYTES) {
        return NULL;
    }

    uint32_t magic       = qv_rd32_le(pack_bytes + 0u);
    uint16_t version     = qv_rd16_le(pack_bytes + 4u);
    uint16_t flags       = qv_rd16_le(pack_bytes + 6u);
    uint32_t raw_len     = qv_rd32_le(pack_bytes + 8u);
    uint32_t stored_len  = qv_rd32_le(pack_bytes + 12u);
    uint16_t surah_cnt   = qv_rd16_le(pack_bytes + 16u);
    uint32_t ayah_cnt    = qv_rd32_le(pack_bytes + 18u);
    uint16_t page_cnt    = qv_rd16_le(pack_bytes + 22u);
    uint16_t sajdah_cnt  = qv_rd16_le(pack_bytes + 24u);
    uint16_t juz_cnt     = qv_rd16_le(pack_bytes + 26u);
    uint32_t reserved    = qv_rd32_le(pack_bytes + 28u);

    if (magic != Q4_HQUR_MAGIC_LE || version != Q4_HQUR_VERSION || reserved != 0u) {
        return NULL;
    }
    if ((flags & ~Q4_HQUR_FLAG_ZLIB) != 0u) return NULL;
    if (raw_len == 0u || raw_len > Q4_HQUR_MAX_RAW_BYTES) return NULL;
    if ((size_t)stored_len != pack_len - Q4_HQUR_HEADER_BYTES) return NULL;
    if (surah_cnt == 0u || surah_cnt > 114u || ayah_cnt == 0u || ayah_cnt > 6236u) return NULL;
    if (page_cnt > 604u || sajdah_cnt > 32u || juz_cnt > 30u) return NULL;

    q4_quran_db_t *db = (q4_quran_db_t *)calloc(1u, sizeof(*db));
    if (!db) return NULL;

    db->raw_payload = (uint8_t *)malloc(raw_len);
    if (!db->raw_payload) { q4_quran_db_close(db); return NULL; }
    db->raw_payload_len = raw_len;

    if ((flags & Q4_HQUR_FLAG_ZLIB) != 0u) {
        if (!qv_zlib_inflate_exact(pack_bytes + Q4_HQUR_HEADER_BYTES, stored_len,
                                   db->raw_payload, raw_len)) {
            q4_quran_db_close(db);
            return NULL;
        }
    } else {
        if (stored_len != raw_len) { q4_quran_db_close(db); return NULL; }
        memcpy(db->raw_payload, pack_bytes + Q4_HQUR_HEADER_BYTES, raw_len);
    }

    /* Fail-closed SHA-256 verification on uncompressed payload */
    qv_sha256(db->raw_payload, raw_len, db->raw_sha256);
    if (memcmp(db->raw_sha256, pack_bytes + 32u, 32u) != 0) {
        q4_quran_db_close(db);
        return NULL;
    }

    /* Strict section bounds validation */
    size_t sec1_sz = (size_t)surah_cnt * 64u;
    size_t sec2_sz = (size_t)page_cnt * 4u;
    size_t sec3_sz = (size_t)sajdah_cnt * 6u;
    size_t sec4_sz = (size_t)juz_cnt * 4u;
    size_t sec5_sz = (size_t)ayah_cnt * 16u;
    size_t hdr_tables_sz = sec1_sz + sec2_sz + sec3_sz + sec4_sz + sec5_sz;
    if (hdr_tables_sz + 5u > raw_len) {
        q4_quran_db_close(db);
        return NULL;
    }

    db->surah_count  = surah_cnt;
    db->ayah_count   = ayah_cnt;
    db->page_count   = page_cnt;
    db->sajdah_count = sajdah_cnt;
    db->juz_count    = juz_cnt;

    db->surahs = (q4_quran_surah_meta_t *)calloc(surah_cnt, sizeof(q4_quran_surah_meta_t));
    db->ayahs  = (qv_ayah_rec_t *)calloc(ayah_cnt, sizeof(qv_ayah_rec_t));
    if (!db->surahs || !db->ayahs) {
        q4_quran_db_close(db);
        return NULL;
    }

    /* Section 1: Surah Table */
    const uint8_t *p = db->raw_payload;
    for (uint16_t i = 0u; i < surah_cnt; i++) {
        const uint8_t *r = p + (size_t)i * 64u;
        q4_quran_surah_meta_t *sm = &db->surahs[i];
        sm->surah_num        = qv_rd16_le(r + 0u);
        sm->ayah_count       = qv_rd16_le(r + 2u);
        sm->first_ayah_idx   = qv_rd32_le(r + 4u);
        sm->revelation_place = r[8];
        sm->bismillah_pre    = r[9];
        sm->revelation_order = r[10];
        sm->start_page       = qv_rd16_le(r + 12u);
        sm->end_page         = qv_rd16_le(r + 14u);
        memcpy(sm->name_en, r + 16u, 24u);
        sm->name_en[23] = '\0';
        memcpy(sm->name_ar, r + 40u, 24u);
        sm->name_ar[23] = '\0';
        if (sm->first_ayah_idx > ayah_cnt || (uint32_t)sm->ayah_count > ayah_cnt - sm->first_ayah_idx) {
            q4_quran_db_close(db);
            return NULL;
        }
    }

    /* Section 6: String Pool header & attribution */
    size_t sec5_off = sec1_sz + sec2_sz + sec3_sz + sec4_sz;
    size_t sec6_off = sec5_off + sec5_sz;
    size_t sec6_len = raw_len - sec6_off;
    uint32_t attr_len = qv_rd32_le(db->raw_payload + sec6_off);
    if ((size_t)attr_len + 5u > sec6_len || db->raw_payload[sec6_off + 4u + attr_len] != 0u) {
        q4_quran_db_close(db);
        return NULL;
    }
    db->attribution = (const char *)(db->raw_payload + sec6_off + 4u);

    /* Section 5: Ayah Table + count total canonical words */
    size_t word_cap = (size_t)ayah_cnt * 14u + 64u;
    if (word_cap < 128u) word_cap = 128u;
    db->words = (qv_word_rec_t *)calloc(word_cap, sizeof(qv_word_rec_t));
    if (!db->words) { q4_quran_db_close(db); return NULL; }

    qv_tok_span_t tmp_toks[256];
    for (uint32_t i = 0u; i < ayah_cnt; i++) {
        const uint8_t *r = db->raw_payload + sec5_off + (size_t)i * 16u;
        qv_ayah_rec_t *ay = &db->ayahs[i];
        ay->surah    = qv_rd16_le(r + 0u);
        ay->ayah     = qv_rd16_le(r + 2u);
        ay->page     = qv_rd16_le(r + 4u);
        ay->juz      = r[6];
        ay->flags    = r[7];
        uint32_t toff = qv_rd32_le(r + 8u);
        uint32_t tlen = qv_rd32_le(r + 12u);
        if (toff < 4u + attr_len + 1u ||
            tlen > sec6_len || toff >= sec6_len || toff + tlen >= sec6_len ||
            db->raw_payload[sec6_off + toff + tlen] != 0u) {
            q4_quran_db_close(db);
            return NULL;
        }
        ay->text_off = (uint32_t)(sec6_off + toff);
        ay->text_len = tlen;
        ay->first_word_idx = db->word_count;

        const char *txt = (const char *)(db->raw_payload + ay->text_off);
        size_t nt = qv_tokenize_spans(txt, tlen, tmp_toks, 256u, NULL);
        ay->word_count = (uint16_t)nt;

        if ((size_t)db->word_count + nt > word_cap) {
            size_t old_cap = word_cap;
            while ((size_t)db->word_count + nt > word_cap) word_cap *= 2u;
            qv_word_rec_t *nw = (qv_word_rec_t *)realloc(db->words, word_cap * sizeof(qv_word_rec_t));
            if (!nw) { q4_quran_db_close(db); return NULL; }
            memset(nw + old_cap, 0, (word_cap - old_cap) * sizeof(qv_word_rec_t));
            db->words = nw;
        }
        for (size_t w = 0u; w < nt; w++) {
            qv_word_rec_t *wr = &db->words[db->word_count++];
            size_t wl  = tmp_toks[w].byte_end - tmp_toks[w].byte_start;
            size_t wlt = (tmp_toks[w].byte_end_with_trailing >= tmp_toks[w].byte_start)
                ? (tmp_toks[w].byte_end_with_trailing - tmp_toks[w].byte_start) : wl;
            wr->ayah_idx              = i;
            wr->word_in_ayah          = (uint16_t)(w + 1u);
            wr->tok_off               = ay->text_off + (uint32_t)tmp_toks[w].byte_start;
            wr->tok_len               = (uint16_t)((wl > 65535u) ? 65535u : wl);
            wr->tok_len_with_trailing = (uint16_t)((wlt > 65535u) ? 65535u : wlt);
            wr->trailing_waqf         = tmp_toks[w].trailing_waqf;
            wr->trailing_sajdah       = tmp_toks[w].trailing_sajdah;
            qv_build_skeletons(txt + tmp_toks[w].byte_start, wl,
                               wr->sk_uth, &wr->uth_len,
                               wr->sk_iml, &wr->iml_len);
            wr->h_uth = qv_fnv1a(wr->sk_uth, wr->uth_len);
            wr->h_iml = qv_fnv1a(wr->sk_iml, wr->iml_len);
        }
    }

    db->avg_ayah_words = (ayah_cnt > 0u) ? ((float)db->word_count / (float)ayah_cnt) : 1.0f;

    /* Build dual-skeleton 3-gram & 2-gram inverted indexes */
    if (!qv_hidx_init(&db->idx3, (size_t)db->word_count * 2u + 64u) ||
        !qv_hidx_init(&db->idx2, (size_t)db->word_count * 2u + 64u)) {
        q4_quran_db_close(db);
        return NULL;
    }

    for (uint32_t i = 0u; i + 2u < db->word_count; i++) {
        uint32_t hu = qv_hash_ngram3(db->words[i].h_uth, db->words[i + 1u].h_uth, db->words[i + 2u].h_uth);
        if (!qv_hidx_add(&db->idx3, hu, i)) { q4_quran_db_close(db); return NULL; }
        uint32_t hi = qv_hash_ngram3(db->words[i].h_iml, db->words[i + 1u].h_iml, db->words[i + 2u].h_iml);
        if (hi != hu) {
            if (!qv_hidx_add(&db->idx3, hi, i)) { q4_quran_db_close(db); return NULL; }
        }
    }
    for (uint32_t i = 0u; i + 1u < db->word_count; i++) {
        uint32_t hu = qv_hash_ngram2(db->words[i].h_uth, db->words[i + 1u].h_uth);
        if (!qv_hidx_add(&db->idx2, hu, i)) { q4_quran_db_close(db); return NULL; }
        uint32_t hi = qv_hash_ngram2(db->words[i].h_iml, db->words[i + 1u].h_iml);
        if (hi != hu) {
            if (!qv_hidx_add(&db->idx2, hi, i)) { q4_quran_db_close(db); return NULL; }
        }
    }

    return db;
}

q4_quran_db_t *q4_quran_db_open(const char *path) {
    if (!path || !path[0]) return NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < (long)Q4_HQUR_HEADER_BYTES || (unsigned long)sz > (unsigned long)Q4_HQUR_MAX_FILE_BYTES) {
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return NULL; }
    size_t got = fread(buf, 1u, (size_t)sz, fp);
    fclose(fp);
    if (got != (size_t)sz) { free(buf); return NULL; }
    q4_quran_db_t *db = q4_quran_db_open_memory(buf, got);
    free(buf);
    return db;
}

/* =========================================================================
 * 7. Metadata, O(1) Lookup & Dual-Skeleton BM25 (b=0.24) Offline Search
 * ========================================================================= */

void q4_quran_db_get_stats(const q4_quran_db_t *db, q4_quran_db_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!db) return;
    out->surah_count  = db->surah_count;
    out->ayah_count   = db->ayah_count;
    out->word_count   = db->word_count;
    out->page_count   = db->page_count;
    out->sajdah_count = db->sajdah_count;
    out->juz_count    = db->juz_count;
    memcpy(out->raw_payload_sha256, db->raw_sha256, 32u);
}

const char *q4_quran_db_attribution(const q4_quran_db_t *db) {
    return (db && db->attribution) ? db->attribution : "";
}

int q4_quran_db_get_surah(const q4_quran_db_t *db, uint16_t surah, q4_quran_surah_meta_t *out) {
    if (!db || !out || surah == 0u) return -1;
    for (uint16_t i = 0u; i < db->surah_count; i++) {
        if (db->surahs[i].surah_num == surah) {
            *out = db->surahs[i];
            return 0;
        }
    }
    return -1;
}

int q4_quran_db_lookup_ayah(const q4_quran_db_t *db,
                            uint16_t surah,
                            uint16_t ayah,
                            q4_quran_ayah_view_t *out) {
    if (!db || !out || surah == 0u || ayah == 0u) return -1;
    for (uint16_t s = 0u; s < db->surah_count; s++) {
        if (db->surahs[s].surah_num == surah) {
            const q4_quran_surah_meta_t *sm = &db->surahs[s];
            /* Fast direct index if ayahs are 1..ayah_count contiguous */
            if (ayah <= sm->ayah_count) {
                const qv_ayah_rec_t *cand = &db->ayahs[sm->first_ayah_idx + (uint32_t)(ayah - 1u)];
                if (cand->surah == surah && cand->ayah == ayah) {
                    out->surah       = cand->surah;
                    out->ayah        = cand->ayah;
                    out->madani_page = cand->page;
                    out->juz         = cand->juz;
                    out->has_sajdah  = (cand->flags & 1u) != 0u;
                    out->text        = (const char *)(db->raw_payload + cand->text_off);
                    out->text_len    = cand->text_len;
                    return 0;
                }
            }
            /* Fallback scan inside surah (supports sparse synthetic test fixtures e.g. 22:77) */
            for (uint32_t j = 0u; j < sm->ayah_count; j++) {
                const qv_ayah_rec_t *ay = &db->ayahs[sm->first_ayah_idx + j];
                if (ay->ayah == ayah) {
                    out->surah       = ay->surah;
                    out->ayah        = ay->ayah;
                    out->madani_page = ay->page;
                    out->juz         = ay->juz;
                    out->has_sajdah  = (ay->flags & 1u) != 0u;
                    out->text        = (const char *)(db->raw_payload + ay->text_off);
                    out->text_len    = ay->text_len;
                    return 0;
                }
            }
            return -1;
        }
    }
    return -1;
}

/* Dual-skeleton BM25 search (k1=1.2, b=0.24 matching Quran ayah length distribution!) */
int q4_quran_db_search(const q4_quran_db_t *db,
                       const char *query_utf8,
                       size_t query_len,
                       size_t top_k,
                       q4_quran_search_hit_t *out_hits,
                       size_t *out_count) {
    if (out_count) *out_count = 0u;
    if (!db || !query_utf8 || !out_hits || !out_count || top_k == 0u) return -1;
    if (query_len == 0u) return 0;

    qv_tok_span_t qtoks[32];
    size_t nq = qv_tokenize_spans(query_utf8, query_len, qtoks, 32u, NULL);
    if (nq == 0u) return 0;

    char q_uth[32][QV_SKEL_CAP];
    char q_iml[32][QV_SKEL_CAP];
    uint8_t q_ulen[32], q_ilen[32];
    uint32_t q_hu[32], q_hi[32];
    uint32_t df[32];
    memset(df, 0, sizeof(df));

    for (size_t t = 0u; t < nq; t++) {
        qv_build_skeletons(query_utf8 + qtoks[t].byte_start,
                           qtoks[t].byte_end - qtoks[t].byte_start,
                           q_uth[t], &q_ulen[t], q_iml[t], &q_ilen[t]);
        q_hu[t] = qv_fnv1a(q_uth[t], q_ulen[t]);
        q_hi[t] = qv_fnv1a(q_iml[t], q_ilen[t]);
    }

    /* Pass 1: exact + substring document frequency across ayahs */
    for (uint32_t ai = 0u; ai < db->ayah_count; ai++) {
        const qv_ayah_rec_t *ay = &db->ayahs[ai];
        for (size_t t = 0u; t < nq; t++) {
            if (q_ulen[t] == 0u) continue;
            bool hit = false;
            for (uint32_t w = 0u; w < ay->word_count; w++) {
                const qv_word_rec_t *wr = &db->words[ay->first_word_idx + w];
                if (wr->h_uth == q_hu[t] || wr->h_iml == q_hu[t] ||
                    wr->h_uth == q_hi[t] || wr->h_iml == q_hi[t]) {
                    hit = true;
                    break;
                }
            }
            if (hit) df[t]++;
        }
    }

    /* Pass 2: BM25 scoring (k1=1.2, b=0.24) + phrase adjacency bonus */
    size_t keep = (top_k > 64u) ? 64u : top_k;
    q4_quran_search_hit_t best[64];
    size_t n_best = 0u;
    const float k1 = 1.2f;
    const float b  = 0.24f;
    const float N  = (float)db->ayah_count;

    for (uint32_t ai = 0u; ai < db->ayah_count; ai++) {
        const qv_ayah_rec_t *ay = &db->ayahs[ai];
        float score = 0.0f;
        uint32_t prev_match_pos = UINT32_MAX;
        uint32_t adj_hits = 0u;

        for (size_t t = 0u; t < nq; t++) {
            if (q_ulen[t] == 0u || df[t] == 0u) continue;
            uint32_t tf = 0u;
            uint32_t first_pos = UINT32_MAX;
            for (uint32_t w = 0u; w < ay->word_count; w++) {
                const qv_word_rec_t *wr = &db->words[ay->first_word_idx + w];
                if (wr->h_uth == q_hu[t] || wr->h_iml == q_hu[t] ||
                    wr->h_uth == q_hi[t] || wr->h_iml == q_hi[t]) {
                    tf++;
                    if (first_pos == UINT32_MAX) first_pos = w;
                    if (prev_match_pos != UINT32_MAX && w == prev_match_pos + 1u) {
                        adj_hits++;
                    }
                }
            }
            if (tf > 0u) {
                float idf = logf(((N - (float)df[t] + 0.5f) / ((float)df[t] + 0.5f)) + 1.0f);
                float dl_norm = 1.0f - b + b * ((float)ay->word_count / db->avg_ayah_words);
                score += idf * (((float)tf * (k1 + 1.0f)) / ((float)tf + k1 * dl_norm));
                prev_match_pos = first_pos;
            }
        }
        if (score <= 0.0f) continue;
        score += (float)adj_hits * 1.5f;

        if (n_best < keep || score > best[n_best - 1u].score) {
            size_t ins = (n_best < keep) ? n_best++ : (keep - 1u);
            best[ins].surah       = ay->surah;
            best[ins].ayah        = ay->ayah;
            best[ins].madani_page = ay->page;
            best[ins].juz         = ay->juz;
            best[ins].has_sajdah  = (ay->flags & 1u) != 0u;
            best[ins].score       = score;
            while (ins > 0u && best[ins].score > best[ins - 1u].score) {
                q4_quran_search_hit_t tmp = best[ins - 1u];
                best[ins - 1u] = best[ins];
                best[ins] = tmp;
                ins--;
            }
        }
    }

    memcpy(out_hits, best, n_best * sizeof(q4_quran_search_hit_t));
    *out_count = n_best;
    return 0;
}

/* =========================================================================
 * 8. Canonical Verifier, Banded DP Aligner & Exact Per-Word Diff Engine
 * ========================================================================= */

typedef struct qv_qword {
    const char *ptr;
    size_t      len;
    uint32_t    trailing_waqf;
    bool        trailing_sajdah;
    char        sk_uth[QV_SKEL_CAP];
    char        sk_iml[QV_SKEL_CAP];
    uint8_t     uth_len;
    uint8_t     iml_len;
    uint32_t    h_uth;
    uint32_t    h_iml;
} qv_qword_t;

typedef struct qv_cand {
    int32_t  est_start;
    uint32_t votes;
} qv_cand_t;

typedef struct qv_align_eval {
    uint32_t canon_start;
    uint32_t canon_end; /* exclusive */
    float    score;
    float    base_sim;
    uint32_t matched_words;
    uint16_t surah;
    uint16_t ayah_start;
    uint16_t ayah_end;
    bool     exact_ayah_boundary;
} qv_align_eval_t;

static uint32_t qv_word_skel_dist(const qv_qword_t *q, const qv_word_rec_t *c, uint32_t *out_max_len) {
    uint32_t ml_u = (q->uth_len > c->uth_len) ? (uint32_t)q->uth_len : (uint32_t)c->uth_len;
    uint32_t ml_i = (q->iml_len > c->iml_len) ? (uint32_t)q->iml_len : (uint32_t)c->iml_len;
    if (q->h_uth == c->h_uth && q->uth_len == c->uth_len && memcmp(q->sk_uth, c->sk_uth, q->uth_len) == 0) {
        *out_max_len = ml_u ? ml_u : 1u;
        return 0u;
    }
    if (q->h_iml == c->h_iml && q->iml_len == c->iml_len && memcmp(q->sk_iml, c->sk_iml, q->iml_len) == 0) {
        *out_max_len = ml_i ? ml_i : 1u;
        return 0u;
    }
    if (q->h_uth == c->h_iml && q->uth_len == c->iml_len && memcmp(q->sk_uth, c->sk_iml, q->uth_len) == 0) {
        *out_max_len = ml_i ? ml_i : 1u;
        return 0u;
    }
    if (q->h_iml == c->h_uth && q->iml_len == c->uth_len && memcmp(q->sk_iml, c->sk_uth, q->iml_len) == 0) {
        *out_max_len = ml_u ? ml_u : 1u;
        return 0u;
    }

    /* Fast O(1) length-difference lower-bound cutoff: skips expensive Levenshtein
     * when even |lenA - lenB| already proves severe substitution (ed * 2 > ml). */
    uint32_t ml_ui = (q->uth_len > c->iml_len) ? (uint32_t)q->uth_len : (uint32_t)c->iml_len;
    uint32_t du_lb  = (q->uth_len > c->uth_len) ? (uint32_t)(q->uth_len - c->uth_len) : (uint32_t)(c->uth_len - q->uth_len);
    uint32_t di_lb  = (q->iml_len > c->iml_len) ? (uint32_t)(q->iml_len - c->iml_len) : (uint32_t)(c->iml_len - q->iml_len);
    uint32_t dui_lb = (q->uth_len > c->iml_len) ? (uint32_t)(q->uth_len - c->iml_len) : (uint32_t)(c->iml_len - q->uth_len);
    if (du_lb * 2u > (ml_u ? ml_u : 1u) &&
        di_lb * 2u > (ml_i ? ml_i : 1u) &&
        dui_lb * 2u > (ml_ui ? ml_ui : 1u)) {
        *out_max_len = ml_u ? ml_u : 1u;
        return *out_max_len;
    }

    uint32_t d1 = qv_levenshtein(q->sk_uth, q->uth_len, c->sk_uth, c->uth_len);
    uint32_t best_d = d1;
    uint32_t best_ml = ml_u;

    uint32_t d2 = qv_levenshtein(q->sk_iml, q->iml_len, c->sk_iml, c->iml_len);
    if (d2 * best_ml < best_d * (ml_i ? ml_i : 1u)) { best_d = d2; best_ml = ml_i; }

    uint32_t d3 = qv_levenshtein(q->sk_uth, q->uth_len, c->sk_iml, c->iml_len);
    if (d3 * best_ml < best_d * (ml_ui ? ml_ui : 1u)) { best_d = d3; best_ml = ml_ui; }

    *out_max_len = best_ml ? best_ml : 1u;
    return best_d;
}

static void qv_vote_cand(qv_cand_t *cands, size_t *ncands, size_t max_cands, int32_t est_start) {
    /* Bin nearby diagonals within ±2 words */
    for (size_t i = 0u; i < *ncands; i++) {
        int32_t diff = cands[i].est_start - est_start;
        if (diff >= -2 && diff <= 2) {
            cands[i].votes++;
            if (est_start < cands[i].est_start) {
                /* Keep median/anchor slightly stable */
            }
            return;
        }
    }
    if (*ncands < max_cands) {
        cands[*ncands].est_start = est_start;
        cands[*ncands].votes = 1u;
        (*ncands)++;
    } else {
        /* Replace lowest-vote entry if votes == 1 */
        size_t min_i = 0u;
        for (size_t i = 1u; i < *ncands; i++) {
            if (cands[i].votes < cands[min_i].votes) min_i = i;
        }
        if (cands[min_i].votes <= 1u) {
            cands[min_i].est_start = est_start;
            cands[min_i].votes = 1u;
        }
    }
}

static int qv_cmp_cand_desc(const void *a, const void *b) {
    const qv_cand_t *ca = (const qv_cand_t *)a;
    const qv_cand_t *cb = (const qv_cand_t *)b;
    if (ca->votes > cb->votes) return -1;
    if (ca->votes < cb->votes) return 1;
    return (ca->est_start < cb->est_start) ? -1 : (ca->est_start > cb->est_start ? 1 : 0);
}

/* Semi-global Needleman-Wunsch alignment of q[0..M-1] against canon[win_s..win_e-1].
 * Optionally extracts alignment pairs when `emit_diffs != NULL`. */
static bool qv_align_window(const q4_quran_db_t *db,
                            const qv_qword_t *q, size_t M,
                            uint32_t win_s, uint32_t win_e,
                            uint32_t flags,
                            qv_align_eval_t *out_eval,
                            q4_quran_word_diff_t *out_diffs,
                            size_t max_diffs,
                            size_t *out_diff_count) {
    if (win_e <= win_s || M == 0u || M > 512u) return false;
    size_t N = (size_t)(win_e - win_s);
    if (N == 0u || N > 640u) return false;
    size_t rows = M + 1u;

    /* 2-row L1-hot stack DP (5 KiB) + fixed-stride 2D backtrack table (zero non-linear indexing!) */
    float dp_prev[641];
    float dp_curr[641];
    uint8_t (*bt)[641] = (uint8_t (*)[641])calloc(rows, sizeof(*bt)); /* 1=diag, 2=up(extra q), 3=left(missing c) */
    if (!bt) {
        return false;
    }

    const float gap_cost = 0.95f;
    const float dp_inf   = 1.0e9f;
    for (size_t j = 0u; j <= N; j++) {
        dp_prev[j] = 0.0f; /* Free leading skip in canonical window */
        bt[0][j] = 0u;
    }

    /* True diagonal banding: bounds work to O(M * band) even on 512-word DoS inputs!
     * Window width N = M + slack (slack <= 24); band covers full slack + +/- 16 edits. */
    size_t slack = (N > M) ? (N - M) : 0u;
    size_t band  = (M <= 32u) ? N : (slack + 16u);
    if (band > N) band = N;

    for (size_t i = 1u; i <= M; i++) {
        for (size_t j = 0u; j <= N; j++) dp_curr[j] = dp_inf;
        dp_curr[0] = (float)i * gap_cost;
        bt[i][0]   = 2u;

        size_t j_lo = (i > 16u) ? (i - 16u) : 1u;
        size_t j_hi = i + band;
        if (j_hi > N) j_hi = N;
        if (j_lo > j_hi) j_lo = j_hi;
        for (size_t j = j_lo; j <= j_hi; j++) {
            uint32_t ml = 1u;
            uint32_t ed = qv_word_skel_dist(&q[i - 1u], &db->words[win_s + (uint32_t)(j - 1u)], &ml);
            /* Severe unrelated-word substitution penalty (gap_cost < 1.45 < 2*gap_cost):
             * - Mid-verse single corrupted word (e.g. Task 1.3 Word 43): 1.45 < 1.90 (still aligns 1-for-1!)
             * - Unrelated trailing/leading words (e.g. 2:255 + disjoint 112:1): 0.95 < 1.45 (extra_word, 0 bleed!) */
            float sub_c = (ed * 2u > ml) ? 1.45f : ((float)ed / (float)ml);

            float c_diag = dp_prev[j - 1u] + sub_c;
            float c_up   = dp_prev[j] + gap_cost;
            float c_left = dp_curr[j - 1u] + gap_cost;

            float best = c_diag;
            uint8_t dir = 1u;
            if (c_up < best)   { best = c_up;   dir = 2u; }
            if (c_left < best) { best = c_left; dir = 3u; }
            dp_curr[j] = best;
            bt[i][j]   = dir;
        }
        memcpy(dp_prev, dp_curr, (N + 1u) * sizeof(float));
    }

    /* Best ending column j in [1..N] (free trailing skip in canonical window) */
    size_t best_j = 1u;
    float best_cost = dp_prev[1u];
    for (size_t j = 2u; j <= N; j++) {
        if (dp_prev[j] < best_cost) {
            best_cost = dp_prev[j];
            best_j = j;
        }
    }

    /* Backtrack to recover exact alignment operations */
    typedef struct { uint8_t op; uint32_t qi; uint32_t ci; } qv_step_t;
    size_t max_steps = M + N + 2u;
    qv_step_t *steps = (qv_step_t *)malloc(max_steps * sizeof(qv_step_t));
    if (!steps) { free(bt); return false; }

    size_t nsteps = 0u;
    size_t ci = M;
    size_t cj = best_j;
    while (ci > 0u && nsteps < max_steps) {
        uint8_t dir = bt[ci][cj];
        if (dir == 1u && cj > 0u) {
            steps[nsteps].op = 1u;
            steps[nsteps].qi = (uint32_t)(ci - 1u);
            steps[nsteps].ci = win_s + (uint32_t)(cj - 1u);
            nsteps++;
            ci--; cj--;
        } else if (dir == 2u) {
            steps[nsteps].op = 2u;
            steps[nsteps].qi = (uint32_t)(ci - 1u);
            steps[nsteps].ci = win_s + (uint32_t)cj;
            nsteps++;
            ci--;
        } else if (dir == 3u && cj > 0u) {
            steps[nsteps].op = 3u;
            steps[nsteps].qi = (uint32_t)ci;
            steps[nsteps].ci = win_s + (uint32_t)(cj - 1u);
            nsteps++;
            cj--;
        } else {
            break;
        }
    }

    uint32_t c_start = win_s + (uint32_t)cj;
    uint32_t c_end   = win_s + (uint32_t)best_j;
    if (c_end <= c_start || nsteps == 0u) {
        free(steps); free(bt);
        return false;
    }

    /* Score alignment in forward order and optionally emit diffs */
    uint32_t total_edits = 0u;
    uint32_t total_chars = 0u;
    uint32_t matched_w   = 0u;
    size_t   ndiffs      = 0u;
    uint32_t span_word_i = 0u;

    for (size_t s = nsteps; s > 0u; s--) {
        const qv_step_t *st = &steps[s - 1u];
        if (st->op == 1u) {
            span_word_i++;
            const qv_qword_t *qw = &q[st->qi];
            const qv_word_rec_t *cw = &db->words[st->ci];
            uint32_t ml = 1u;
            uint32_t ed = qv_word_skel_dist(qw, cw, &ml);
            total_edits += ed;
            total_chars += ml;
            if (ed * 2u <= ml) matched_w++;

            if (out_diffs) {
                const char *ctok = (const char *)(db->raw_payload + cw->tok_off);
                q4_quran_diff_kind_t dk = qv_compare_word_exact(
                    qw->ptr, qw->len, qw->trailing_waqf, qw->trailing_sajdah,
                    ctok, cw->tok_len, cw->trailing_waqf, cw->trailing_sajdah, flags);
                if (dk != Q4_QURAN_DIFF_NONE && ndiffs < max_diffs) {
                    q4_quran_word_diff_t *d = &out_diffs[ndiffs++];
                    const qv_ayah_rec_t *ay = &db->ayahs[cw->ayah_idx];
                    memset(d, 0, sizeof(*d));
                    d->word_index   = span_word_i;
                    d->surah        = ay->surah;
                    d->ayah         = ay->ayah;
                    d->word_in_ayah = cw->word_in_ayah;
                    d->kind         = dk;
                    size_t ol = (qw->len < Q4_QURAN_VERIFY_TOKEN_CAP - 1u) ? qw->len : (Q4_QURAN_VERIFY_TOKEN_CAP - 1u);
                    size_t cl = (cw->tok_len < Q4_QURAN_VERIFY_TOKEN_CAP - 1u) ? cw->tok_len : (Q4_QURAN_VERIFY_TOKEN_CAP - 1u);
                    memcpy(d->observed, qw->ptr, ol);
                    d->observed[ol] = '\0';
                    memcpy(d->canonical, ctok, cl);
                    d->canonical[cl] = '\0';
                }
            }
        } else if (st->op == 2u) {
            /* Extra word in observed input */
            const qv_qword_t *qw = &q[st->qi];
            uint32_t wl = qw->uth_len ? (uint32_t)qw->uth_len : 1u;
            total_edits += wl;
            total_chars += wl;
            if (out_diffs && ndiffs < max_diffs) {
                q4_quran_word_diff_t *d = &out_diffs[ndiffs++];
                uint32_t ref_ci = (st->ci < db->word_count) ? st->ci : (db->word_count - 1u);
                const qv_word_rec_t *cw = &db->words[ref_ci];
                const qv_ayah_rec_t *ay = &db->ayahs[cw->ayah_idx];
                memset(d, 0, sizeof(*d));
                d->word_index   = span_word_i + 1u;
                d->surah        = ay->surah;
                d->ayah         = ay->ayah;
                d->word_in_ayah = cw->word_in_ayah;
                d->kind         = Q4_QURAN_DIFF_EXTRA_WORD;
                size_t ol = (qw->len < Q4_QURAN_VERIFY_TOKEN_CAP - 1u) ? qw->len : (Q4_QURAN_VERIFY_TOKEN_CAP - 1u);
                memcpy(d->observed, qw->ptr, ol);
                d->observed[ol] = '\0';
            }
        } else if (st->op == 3u) {
            /* Missing canonical word */
            span_word_i++;
            const qv_word_rec_t *cw = &db->words[st->ci];
            uint32_t wl = cw->uth_len ? (uint32_t)cw->uth_len : 1u;
            total_edits += wl;
            total_chars += wl;
            if (out_diffs && ndiffs < max_diffs) {
                q4_quran_word_diff_t *d = &out_diffs[ndiffs++];
                const qv_ayah_rec_t *ay = &db->ayahs[cw->ayah_idx];
                const char *ctok = (const char *)(db->raw_payload + cw->tok_off);
                memset(d, 0, sizeof(*d));
                d->word_index   = span_word_i;
                d->surah        = ay->surah;
                d->ayah         = ay->ayah;
                d->word_in_ayah = cw->word_in_ayah;
                d->kind         = Q4_QURAN_DIFF_MISSING_WORD;
                size_t cl = (cw->tok_len < Q4_QURAN_VERIFY_TOKEN_CAP - 1u) ? cw->tok_len : (Q4_QURAN_VERIFY_TOKEN_CAP - 1u);
                memcpy(d->canonical, ctok, cl);
                d->canonical[cl] = '\0';
            }
        }
    }

    float base_sim = (total_chars > 0u && total_edits < total_chars)
        ? (1.0f - (float)total_edits / (float)total_chars) : 0.0f;

    const qv_word_rec_t *w_first = &db->words[c_start];
    const qv_word_rec_t *w_last  = &db->words[c_end - 1u];
    const qv_ayah_rec_t *ay_s    = &db->ayahs[w_first->ayah_idx];
    const qv_ayah_rec_t *ay_e    = &db->ayahs[w_last->ayah_idx];
    bool exact_boundary = (w_first->word_in_ayah == 1u && w_last->word_in_ayah == ay_e->word_count);

    out_eval->canon_start         = c_start;
    out_eval->canon_end           = c_end;
    out_eval->base_sim            = base_sim;
    out_eval->matched_words       = matched_w;
    out_eval->surah               = ay_s->surah;
    out_eval->ayah_start          = ay_s->ayah;
    out_eval->ayah_end            = (ay_e->surah == ay_s->surah) ? ay_e->ayah : ay_s->ayah;
    out_eval->exact_ayah_boundary = exact_boundary;
    /* +0.020 exact full-ayah boundary tiebreaker (> 0.015 ambiguity margin so a full-ayah
     * match like 1:1 Basmalah cleanly beats a partial mid-ayah substring like 27:30, while
     * two equal full-ayah matches like 55:13 vs 55:16 still tie and fail closed AMBIGUOUS). */
    out_eval->score               = base_sim + (exact_boundary ? 0.020f : 0.0f);

    if (out_diff_count) *out_diff_count = ndiffs;

    free(steps);
    free(bt);
    return true;
}

void q4_quran_verify_result_init(q4_quran_verify_result_t *res) {
    if (!res) return;
    memset(res, 0, sizeof(*res));
}

void q4_quran_verify_result_free(q4_quran_verify_result_t *res) {
    if (!res) return;
    free(res->canonical_text);
    free(res->diffs);
    memset(res, 0, sizeof(*res));
}

static char *qv_build_canonical_span_text(const q4_quran_db_t *db,
                                          uint32_t c_start, uint32_t c_end,
                                          size_t *out_len) {
    const qv_word_rec_t *wf = &db->words[c_start];
    const qv_word_rec_t *wl = &db->words[c_end - 1u];

    /* Unified verbatim per-ayah slicer: preserves ALL interior and trailing Waqf
     * (U+06D6..U+06DC) and Sajdah (U+06E9) marks across full-ayah, partial sub-ayah,
     * and cross-ayah partial spans so every canonical_text roundtrips as EXACT_MATCH! */
    size_t total = 0u;
    for (uint32_t ai = wf->ayah_idx; ai <= wl->ayah_idx; ai++) {
        const qv_ayah_rec_t *ay = &db->ayahs[ai];
        uint32_t w0 = (ai == wf->ayah_idx) ? c_start : ay->first_word_idx;
        uint32_t w1 = (ai == wl->ayah_idx) ? (c_end - 1u) : (ay->first_word_idx + ay->word_count - 1u);
        size_t s0, s1;
        if (w0 == ay->first_word_idx && w1 == ay->first_word_idx + ay->word_count - 1u) {
            s0 = ay->text_off;
            s1 = (size_t)ay->text_off + (size_t)ay->text_len;
        } else {
            s0 = db->words[w0].tok_off;
            s1 = (size_t)db->words[w1].tok_off + (size_t)db->words[w1].tok_len_with_trailing;
            size_t ay_end = (size_t)ay->text_off + (size_t)ay->text_len;
            if (s1 > ay_end) s1 = ay_end;
        }
        if (ai > wf->ayah_idx) total += 1u;
        if (s1 > s0) total += (s1 - s0);
    }

    char *buf = (char *)malloc(total + 1u);
    if (!buf) return NULL;
    size_t pos = 0u;
    for (uint32_t ai = wf->ayah_idx; ai <= wl->ayah_idx; ai++) {
        const qv_ayah_rec_t *ay = &db->ayahs[ai];
        uint32_t w0 = (ai == wf->ayah_idx) ? c_start : ay->first_word_idx;
        uint32_t w1 = (ai == wl->ayah_idx) ? (c_end - 1u) : (ay->first_word_idx + ay->word_count - 1u);
        size_t s0, s1;
        if (w0 == ay->first_word_idx && w1 == ay->first_word_idx + ay->word_count - 1u) {
            s0 = ay->text_off;
            s1 = (size_t)ay->text_off + (size_t)ay->text_len;
        } else {
            s0 = db->words[w0].tok_off;
            s1 = (size_t)db->words[w1].tok_off + (size_t)db->words[w1].tok_len_with_trailing;
            size_t ay_end = (size_t)ay->text_off + (size_t)ay->text_len;
            if (s1 > ay_end) s1 = ay_end;
        }
        if (ai > wf->ayah_idx) buf[pos++] = ' ';
        if (s1 > s0) {
            memcpy(buf + pos, db->raw_payload + s0, s1 - s0);
            pos += (s1 - s0);
        }
    }
    buf[pos] = '\0';
    *out_len = pos;
    return buf;
}

int q4_quran_verify_text(const q4_quran_db_t *db,
                         const char *utf8_text,
                         size_t utf8_len,
                         uint32_t flags,
                         q4_quran_verify_result_t *out) {
    if (!db || !out) return -1;
    if (!utf8_text && utf8_len > 0u) return -1;

    q4_quran_verify_result_free(out);
    out->verdict = Q4_QURAN_VERIFY_NOT_QURAN;
    if (utf8_len == 0u || db->word_count == 0u) {
        return 0;
    }

    qv_tok_span_t *spans = (qv_tok_span_t *)malloc(QV_MAX_QUERY_WORDS * sizeof(qv_tok_span_t));
    if (!spans) return -1;
    bool truncated = false;
    size_t M = qv_tokenize_spans(utf8_text, utf8_len, spans, QV_MAX_QUERY_WORDS, &truncated);
    if (truncated) {
        /* Fail closed: never silently drop words >512 and certify a fabricated tail as EXACT_MATCH! */
        free(spans);
        out->verdict  = Q4_QURAN_VERIFY_NOT_QURAN;
        out->verified = false;
        return -2;
    }
    if (M == 0u) {
        free(spans);
        return 0;
    }

    qv_qword_t *q = (qv_qword_t *)calloc(M, sizeof(qv_qword_t));
    if (!q) { free(spans); return -1; }
    for (size_t i = 0u; i < M; i++) {
        q[i].ptr             = utf8_text + spans[i].byte_start;
        q[i].len             = spans[i].byte_end - spans[i].byte_start;
        q[i].trailing_waqf   = spans[i].trailing_waqf;
        q[i].trailing_sajdah = spans[i].trailing_sajdah;
        qv_build_skeletons(q[i].ptr, q[i].len, q[i].sk_uth, &q[i].uth_len, q[i].sk_iml, &q[i].iml_len);
        q[i].h_uth = qv_fnv1a(q[i].sk_uth, q[i].uth_len);
        q[i].h_iml = qv_fnv1a(q[i].sk_iml, q[i].iml_len);
    }
    free(spans);
    out->observed_word_count = (uint32_t)M;

    /* 1-word query: accept ONLY unique full 1-word ayah (e.g. `19:1 كٓهيعٓصٓ`) */
    if (M == 1u) {
        uint32_t hits = 0u;
        uint32_t hit_ai = 0u;
        for (uint32_t ai = 0u; ai < db->ayah_count; ai++) {
            if (db->ayahs[ai].word_count != 1u) continue;
            uint32_t ml = 1u;
            uint32_t ed = qv_word_skel_dist(&q[0], &db->words[db->ayahs[ai].first_word_idx], &ml);
            if (ed == 0u) {
                hits++;
                hit_ai = ai;
            }
        }
        if (hits == 0u) {
            free(q);
            return 0;
        }
        if (hits > 1u) {
            out->verdict = Q4_QURAN_VERIFY_AMBIGUOUS;
            out->candidate_count = hits;
            free(q);
            return 0;
        }
        const qv_ayah_rec_t *ay = &db->ayahs[hit_ai];
        const qv_word_rec_t *cw = &db->words[ay->first_word_idx];
        const char *ctok = (const char *)(db->raw_payload + cw->tok_off);
        q4_quran_diff_kind_t dk = qv_compare_word_exact(
            q[0].ptr, q[0].len, q[0].trailing_waqf, q[0].trailing_sajdah,
            ctok, cw->tok_len, cw->trailing_waqf, cw->trailing_sajdah, flags);
        out->verified             = true;
        out->surah                = ay->surah;
        out->surah_end            = ay->surah;
        out->ayah_start           = ay->ayah;
        out->ayah_end             = ay->ayah;
        out->word_start           = 1u;
        out->word_end             = 1u;
        out->madani_page          = ay->page;
        out->juz                  = ay->juz;
        out->has_sajdah           = (ay->flags & 1u) != 0u;
        out->base_similarity      = 1.0f;
        out->matched_words        = 1u;
        out->canonical_word_count = 1u;
        out->candidate_count      = 1u;
        out->canonical_text       = qv_build_canonical_span_text(db, ay->first_word_idx, ay->first_word_idx + 1u,
                                                                 &out->canonical_text_len);
        if (dk == Q4_QURAN_DIFF_NONE) {
            out->verdict = Q4_QURAN_VERIFY_EXACT_MATCH;
        } else {
            out->verdict = Q4_QURAN_VERIFY_MISMATCH_WITH_DIFF;
            out->diffs = (q4_quran_word_diff_t *)calloc(1u, sizeof(q4_quran_word_diff_t));
            if (out->diffs) {
                out->diff_count = 1u;
                out->diffs[0].word_index = 1u;
                out->diffs[0].surah = ay->surah;
                out->diffs[0].ayah = ay->ayah;
                out->diffs[0].word_in_ayah = 1u;
                out->diffs[0].kind = dk;
                size_t ol = (q[0].len < Q4_QURAN_VERIFY_TOKEN_CAP - 1u) ? q[0].len : (Q4_QURAN_VERIFY_TOKEN_CAP - 1u);
                size_t cl = (cw->tok_len < Q4_QURAN_VERIFY_TOKEN_CAP - 1u) ? cw->tok_len : (Q4_QURAN_VERIFY_TOKEN_CAP - 1u);
                memcpy(out->diffs[0].observed, q[0].ptr, ol);
                memcpy(out->diffs[0].canonical, ctok, cl);
            }
        }
        free(q);
        return 0;
    }

    /* Candidate anchor voting via dual-skeleton 3-gram (with 2-gram fallback) */
    qv_cand_t cands[128];
    size_t ncands = 0u;

    if (M >= 3u) {
        for (size_t i = 0u; i + 2u < M; i++) {
            uint32_t hashes[2];
            hashes[0] = qv_hash_ngram3(q[i].h_uth, q[i + 1u].h_uth, q[i + 2u].h_uth);
            hashes[1] = qv_hash_ngram3(q[i].h_iml, q[i + 1u].h_iml, q[i + 2u].h_iml);
            size_t nh = (hashes[1] != hashes[0]) ? 2u : 1u;
            for (size_t hi = 0u; hi < nh; hi++) {
                uint32_t nid = db->idx3.heads[hashes[hi] & QV_HASH_MASK];
                uint32_t cap_hits = 0u;
                while (nid != 0u && cap_hits < 64u) {
                    const qv_posting_t *p = &db->idx3.nodes[nid - 1u];
                    if (p->hash == hashes[hi]) {
                        int32_t est = (int32_t)p->word_pos - (int32_t)i;
                        if (est < 0) est = 0;
                        qv_vote_cand(cands, &ncands, 128u, est);
                        cap_hits++;
                    }
                    nid = p->next;
                }
            }
        }
    }

    /* Fallback to 2-gram inverted index when M == 2 or 3-gram found 0 hits (heavy corruption) */
    if (ncands == 0u && M >= 2u) {
        for (size_t i = 0u; i + 1u < M; i++) {
            uint32_t hashes[2];
            hashes[0] = qv_hash_ngram2(q[i].h_uth, q[i + 1u].h_uth);
            hashes[1] = qv_hash_ngram2(q[i].h_iml, q[i + 1u].h_iml);
            size_t nh = (hashes[1] != hashes[0]) ? 2u : 1u;
            for (size_t hi = 0u; hi < nh; hi++) {
                uint32_t nid = db->idx2.heads[hashes[hi] & QV_HASH_MASK];
                uint32_t cap_hits = 0u;
                while (nid != 0u && cap_hits < 64u) {
                    const qv_posting_t *p = &db->idx2.nodes[nid - 1u];
                    if (p->hash == hashes[hi]) {
                        int32_t est = (int32_t)p->word_pos - (int32_t)i;
                        if (est < 0) est = 0;
                        qv_vote_cand(cands, &ncands, 128u, est);
                        cap_hits++;
                    }
                    nid = p->next;
                }
            }
        }
    }

    if (ncands == 0u) {
        free(q);
        return 0; /* Fail-closed: NOT_QURAN */
    }

    qsort(cands, ncands, sizeof(qv_cand_t), qv_cmp_cand_desc);

    /* Evaluate up to 24 distinct candidate spans via banded Needleman-Wunsch */
    qv_align_eval_t evals[24];
    size_t nevals = 0u;
    size_t eval_limit = (ncands < 24u) ? ncands : 24u;
    uint32_t pad = (M <= 6u) ? 2u : (uint32_t)((M / 4u) + 3u);
    if (pad > 12u) pad = 12u;

    for (size_t ci = 0u; ci < eval_limit; ci++) {
        uint32_t est = (uint32_t)cands[ci].est_start;
        uint32_t ws = (est > pad) ? (est - pad) : 0u;
        uint32_t we = est + (uint32_t)M + pad;
        if (we > db->word_count) we = db->word_count;

        qv_align_eval_t ev;
        if (!qv_align_window(db, q, M, ws, we, flags, &ev, NULL, 0u, NULL)) continue;

        /* Deduplicate overlapping windows that converged to the same (surah, ayah_start, canon_start) */
        bool dup = false;
        for (size_t k = 0u; k < nevals; k++) {
            uint32_t d = (ev.canon_start > evals[k].canon_start)
                ? (ev.canon_start - evals[k].canon_start)
                : (evals[k].canon_start - ev.canon_start);
            if (ev.surah == evals[k].surah && ev.ayah_start == evals[k].ayah_start && d <= 2u) {
                if (ev.score > evals[k].score) evals[k] = ev;
                dup = true;
                break;
            }
        }
        if (!dup && nevals < 24u) {
            evals[nevals++] = ev;
        }
    }

    if (nevals == 0u) {
        free(q);
        return 0;
    }

    /* Select highest-scoring alignment & check ambiguity against distinct runner-ups */
    size_t best_i = 0u;
    for (size_t k = 1u; k < nevals; k++) {
        if (evals[k].score > evals[best_i].score) best_i = k;
    }
    qv_align_eval_t best = evals[best_i];

    /* Fail-closed minimum similarity & matched-word gates */
    float min_sim = (M == 2u) ? 0.92f : ((M <= 5u) ? 0.85f : 0.80f);
    uint32_t min_matched = (M == 2u) ? 2u : ((M <= 5u) ? (uint32_t)(M - 1u) : (uint32_t)((M * 75u + 99u) / 100u));
    if (best.base_sim < min_sim || best.matched_words < min_matched) {
        out->verdict         = Q4_QURAN_VERIFY_NOT_QURAN;
        out->base_similarity = best.base_sim;
        out->matched_words   = best.matched_words;
        free(q);
        return 0;
    }

    uint32_t close_cands = 0u;
    for (size_t k = 0u; k < nevals; k++) {
        if (evals[k].score + 0.015f >= best.score) {
            close_cands++;
        }
    }
    if (close_cands > 1u) {
        /* Exact-match disambiguation: when multiple verses share identical base-letter
         * skeletons (e.g. differing only in Waqf/harakah like 2:162 vs 3:88 or 11:110 vs 41:45),
         * check exact canonical diffs across tied candidates. If EXACTLY 1 candidate has 0 diffs
         * while all others have >= 1 diff, resolve uniquely; genuine duplicates (0 diffs on >=2)
         * still fail closed as AMBIGUOUS! */
        uint32_t exact_hits = 0u;
        size_t   exact_k    = 0u;
        q4_quran_word_diff_t tmp_d[2];
        for (size_t k = 0u; k < nevals; k++) {
            if (evals[k].score + 0.015f < best.score) continue;
            qv_align_eval_t chk_ev;
            size_t chk_nd = 0u;
            uint32_t cws = (evals[k].canon_start > 2u) ? (evals[k].canon_start - 2u) : 0u;
            uint32_t cwe = (evals[k].canon_end + 2u <= db->word_count) ? (evals[k].canon_end + 2u) : db->word_count;
            if (qv_align_window(db, q, M, cws, cwe, flags, &chk_ev, tmp_d, 2u, &chk_nd) &&
                chk_nd == 0u) {
                exact_hits++;
                exact_k = k;
            }
        }
        if (exact_hits == 1u) {
            best = evals[exact_k];
        } else {
            out->verdict         = Q4_QURAN_VERIFY_AMBIGUOUS;
            out->verified        = false;
            out->base_similarity = best.base_sim;
            out->matched_words   = best.matched_words;
            out->candidate_count = (exact_hits > 1u) ? exact_hits : close_cands;
            free(q);
            return 0;
        }
    }

    /* Final pass on winning span to emit exact per-word/harakah/waqf diffs */
    q4_quran_word_diff_t *diffs = (q4_quran_word_diff_t *)calloc(Q4_QURAN_VERIFY_MAX_DIFFS,
                                                                 sizeof(q4_quran_word_diff_t));
    if (!diffs) { free(q); return -1; }
    size_t ndiffs = 0u;
    qv_align_eval_t final_ev;
    uint32_t fws = (best.canon_start > 2u) ? (best.canon_start - 2u) : 0u;
    uint32_t fwe = (best.canon_end + 2u <= db->word_count) ? (best.canon_end + 2u) : db->word_count;
    if (!qv_align_window(db, q, M, fws, fwe, flags, &final_ev,
                         diffs, Q4_QURAN_VERIFY_MAX_DIFFS, &ndiffs)) {
        free(diffs);
        free(q);
        return -1;
    }

    const qv_word_rec_t *wf = &db->words[final_ev.canon_start];
    const qv_word_rec_t *wl = &db->words[final_ev.canon_end - 1u];
    const qv_ayah_rec_t *as = &db->ayahs[wf->ayah_idx];
    const qv_ayah_rec_t *ae = &db->ayahs[wl->ayah_idx];

    bool any_sajdah = false;
    for (uint32_t ai = wf->ayah_idx; ai <= wl->ayah_idx; ai++) {
        if ((db->ayahs[ai].flags & 1u) != 0u) any_sajdah = true;
    }

    out->verified             = true;
    out->verdict              = (ndiffs == 0u) ? Q4_QURAN_VERIFY_EXACT_MATCH
                                               : Q4_QURAN_VERIFY_MISMATCH_WITH_DIFF;
    out->surah                = as->surah;
    out->surah_end            = ae->surah;
    out->ayah_start           = as->ayah;
    out->ayah_end             = ae->ayah;
    out->word_start           = wf->word_in_ayah;
    out->word_end             = wl->word_in_ayah;
    out->madani_page          = as->page;
    out->juz                  = as->juz;
    out->has_sajdah           = any_sajdah;
    out->base_similarity      = final_ev.base_sim;
    out->matched_words        = final_ev.matched_words;
    out->canonical_word_count = final_ev.canon_end - final_ev.canon_start;
    out->candidate_count      = 1u;
    out->canonical_text       = qv_build_canonical_span_text(db, final_ev.canon_start, final_ev.canon_end,
                                                             &out->canonical_text_len);
    if (ndiffs > 0u) {
        out->diffs      = diffs;
        out->diff_count = ndiffs;
    } else {
        free(diffs);
        out->diffs      = NULL;
        out->diff_count = 0u;
    }

    free(q);
    return 0;
}

const char *q4_quran_verify_verdict_str(q4_quran_verify_verdict_t verdict) {
    switch (verdict) {
        case Q4_QURAN_VERIFY_EXACT_MATCH:        return "EXACT_MATCH";
        case Q4_QURAN_VERIFY_MISMATCH_WITH_DIFF: return "MISMATCH_WITH_DIFF";
        case Q4_QURAN_VERIFY_AMBIGUOUS:          return "AMBIGUOUS";
        case Q4_QURAN_VERIFY_NOT_QURAN:
        default:                                 return "NOT_QURAN";
    }
}

const char *q4_quran_diff_kind_str(q4_quran_diff_kind_t kind) {
    switch (kind) {
        case Q4_QURAN_DIFF_LETTER:       return "letter_mismatch";
        case Q4_QURAN_DIFF_HARAKAH:      return "harakah_mismatch";
        case Q4_QURAN_DIFF_WAQF:         return "waqf_mismatch";
        case Q4_QURAN_DIFF_MISSING_WORD: return "missing_word";
        case Q4_QURAN_DIFF_EXTRA_WORD:   return "extra_word";
        case Q4_QURAN_DIFF_NONE:
        default:                         return "none";
    }
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
