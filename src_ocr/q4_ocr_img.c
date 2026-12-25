/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_img.c — Zero-Dependency PNG Decoder & Waraqa Image Preprocessing
 *
 * Implements:
 *   - Pure-C11 RFC 1950/1951 DEFLATE/inflate + RFC 2083 PNG decoder
 *     (color types 0/2/3/4/6, bit depth 8/16, all 5 scanline filters, zero libz!)
 *   - Exact Waraqa `ocr.py` preprocessing:
 *       * RGBA alpha-composite onto white -> BT.601 luma
 *       * Dark-mode detection & inversion, elliptical morphological closing +
 *         box blur `_paper`, uneven-lighting division, 1..99 percentile stretch
 *       * Median 3x3 blur, Otsu threshold, `_preserve_thin_strokes`, `_joined`,
 *         `text_bands`, `finder_rows`, `line_crops`, `scale_to_height`
 *       * Exact OpenCV-matching INTER_LINEAR, INTER_CUBIC (Catmull-Rom a=-0.75),
 *         and INTER_AREA downsampling.
 */

#include "q4_ocr.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* =========================================================================
 * 1. Zero-Dependency RFC 1951 Inflate + RFC 2083 PNG Decoder
 * ========================================================================= */

typedef struct inf_br {
    const uint8_t *src;
    size_t         len;
    size_t         pos;
    uint32_t       bitbuf;
    int            bitcnt;
} inf_br_t;

static int br_fill(inf_br_t *br, int n) {
    while (br->bitcnt < n) {
        if (br->pos >= br->len) return -1;
        br->bitbuf |= (uint32_t)br->src[br->pos++] << br->bitcnt;
        br->bitcnt += 8;
    }
    return 0;
}

static int br_bits(inf_br_t *br, int n) {
    if (n == 0) return 0;
    if (br_fill(br, n) != 0) return -1;
    int v = (int)(br->bitbuf & ((1u << n) - 1u));
    br->bitbuf >>= n;
    br->bitcnt -= n;
    return v;
}

typedef struct huff_tbl {
    uint16_t count[16];
    uint16_t sym[288];
} huff_tbl_t;

static int huff_build(huff_tbl_t *ht, const uint8_t *lengths, int nsym) {
    memset(ht->count, 0, sizeof(ht->count));
    for (int i = 0; i < nsym; i++) {
        if (lengths[i] > 15u) return -1;
        ht->count[lengths[i]]++;
    }
    ht->count[0] = 0u;
    uint16_t offs[16];
    offs[1] = 0u;
    for (int len = 1; len < 15; len++) {
        offs[len + 1] = (uint16_t)(offs[len] + ht->count[len]);
    }
    for (int s = 0; s < nsym; s++) {
        if (lengths[s] != 0u) {
            ht->sym[offs[lengths[s]]++] = (uint16_t)s;
        }
    }
    return 0;
}

static int huff_decode(inf_br_t *br, const huff_tbl_t *ht) {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= 15; len++) {
        int bit = br_bits(br, 1);
        if (bit < 0) return -1;
        code |= bit;
        int cnt = (int)ht->count[len];
        if (code - cnt < first) {
            return (int)ht->sym[index + (code - first)];
        }
        index += cnt;
        first = (first + cnt) << 1;
        code <<= 1;
    }
    return -1;
}

typedef struct inf_out {
    uint8_t *buf;
    size_t   len;
    size_t   cap;
    size_t   max_cap;
} inf_out_t;

static int out_reserve(inf_out_t *o, size_t add) {
    if (add > o->max_cap || o->len > o->max_cap - add) return Q4_OCR_ERR_FORMAT;
    const size_t need = o->len + add;
    if (o->buf && need <= o->cap) return Q4_OCR_OK;
    size_t ncap = o->cap ? o->cap : 4096u;
    while (ncap < need) {
        if (ncap >= o->max_cap || ncap > o->max_cap / 2u) {
            ncap = o->max_cap;
            break;
        }
        ncap *= 2u;
    }
    if (ncap > o->max_cap) ncap = o->max_cap;
    if (ncap < need) ncap = need;
    uint8_t *nb = (uint8_t *)realloc(o->buf, ncap);
    if (!nb) return Q4_OCR_ERR_OOM;
    o->buf = nb;
    o->cap = ncap;
    return Q4_OCR_OK;
}

static int inflate_zlib(const uint8_t *zsrc, size_t zlen, size_t max_out_len,
                        uint8_t **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0u;
    if (!zsrc || zlen < 6u || max_out_len == 0u) return Q4_OCR_ERR_FORMAT;
    /* Zlib header check (RFC 1950 CMF/FLG): CM==8 (DEFLATE), CINFO<=7, checksum%31==0, reject FDICT */
    if ((zsrc[0] & 0x0Fu) != 8u || ((zsrc[0] >> 4) > 7u) ||
        (((uint32_t)zsrc[0] * 256u + zsrc[1]) % 31u) != 0u) {
        return Q4_OCR_ERR_FORMAT;
    }
    if (zsrc[1] & 0x20u) {
        return Q4_OCR_ERR_FORMAT; /* Preset dictionary (FDICT) is forbidden in PNG/zlib streams */
    }
    const size_t hdr = 2u;
    if (hdr >= zlen) return Q4_OCR_ERR_FORMAT;

    inf_br_t br;
    memset(&br, 0, sizeof(br));
    br.src = zsrc + hdr;
    br.len = zlen - hdr;

    inf_out_t out;
    memset(&out, 0, sizeof(out));
    out.max_cap = max_out_len;

    static const uint16_t len_base[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,
        35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static const uint8_t len_extra[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,
        3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static const uint16_t dist_base[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,
        257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static const uint8_t dist_extra[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,
        7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static const uint8_t cl_order[19] = {
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
    };

    int bfinal = 0;
    do {
        bfinal = br_bits(&br, 1);
        int btype = br_bits(&br, 2);
        if (bfinal < 0 || btype < 0 || btype == 3) { free(out.buf); return Q4_OCR_ERR_FORMAT; }

        if (btype == 0) {
            /* Stored uncompressed block */
            br.bitbuf = 0u;
            br.bitcnt = 0;
            if (br.pos + 4u > br.len) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
            uint16_t blen  = (uint16_t)(br.src[br.pos] | ((uint16_t)br.src[br.pos + 1u] << 8));
            uint16_t nblen = (uint16_t)(br.src[br.pos + 2u] | ((uint16_t)br.src[br.pos + 3u] << 8));
            br.pos += 4u;
            if ((uint16_t)(blen ^ 0xFFFFu) != nblen || br.pos + blen > br.len) {
                free(out.buf); return Q4_OCR_ERR_FORMAT;
            }
            if (blen > 0u) {
                int rrc = out_reserve(&out, blen);
                if (rrc != Q4_OCR_OK || !out.buf) { free(out.buf); return (rrc != Q4_OCR_OK) ? rrc : Q4_OCR_ERR_OOM; }
                memcpy(out.buf + out.len, br.src + br.pos, blen);
                out.len += blen;
                br.pos  += blen;
            }
            continue;
        }

        huff_tbl_t lit_ht, dist_ht;
        if (btype == 1) {
            uint8_t ll[288], dl[32];
            for (int i = 0; i <= 143; i++) ll[i] = 8u;
            for (int i = 144; i <= 255; i++) ll[i] = 9u;
            for (int i = 256; i <= 279; i++) ll[i] = 7u;
            for (int i = 280; i <= 287; i++) ll[i] = 8u;
            for (int i = 0; i < 32; i++) dl[i] = 5u;
            huff_build(&lit_ht, ll, 288);
            huff_build(&dist_ht, dl, 32);
        } else {
            int hlit  = br_bits(&br, 5);
            int hdist = br_bits(&br, 5);
            int hclen = br_bits(&br, 4);
            if (hlit < 0 || hdist < 0 || hclen < 0) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
            hlit += 257; hdist += 1; hclen += 4;
            if (hlit > 286 || hdist > 30) { free(out.buf); return Q4_OCR_ERR_FORMAT; }

            uint8_t cl[19];
            memset(cl, 0, sizeof(cl));
            for (int i = 0; i < hclen; i++) {
                int v = br_bits(&br, 3);
                if (v < 0) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
                cl[cl_order[i]] = (uint8_t)v;
            }
            huff_tbl_t cl_ht;
            if (huff_build(&cl_ht, cl, 19) != 0) { free(out.buf); return Q4_OCR_ERR_FORMAT; }

            uint8_t lens[320];
            int idx = 0, total = hlit + hdist;
            while (idx < total) {
                int s = huff_decode(&br, &cl_ht);
                if (s < 0) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
                if (s < 16) {
                    lens[idx++] = (uint8_t)s;
                } else {
                    int rep = 0;
                    uint8_t val = 0u;
                    if (s == 16) {
                        if (idx == 0) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
                        int ex = br_bits(&br, 2);
                        if (ex < 0) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
                        val = lens[idx - 1];
                        rep = 3 + ex;
                    } else if (s == 17) {
                        int ex = br_bits(&br, 3);
                        if (ex < 0) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
                        rep = 3 + ex;
                    } else if (s == 18) {
                        int ex = br_bits(&br, 7);
                        if (ex < 0) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
                        rep = 11 + ex;
                    } else {
                        free(out.buf); return Q4_OCR_ERR_FORMAT;
                    }
                    if (idx + rep > total) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
                    for (int r = 0; r < rep; r++) lens[idx++] = val;
                }
            }
            if (huff_build(&lit_ht, lens, hlit) != 0 ||
                huff_build(&dist_ht, lens + hlit, hdist) != 0) {
                free(out.buf); return Q4_OCR_ERR_FORMAT;
            }
        }

        for (;;) {
            int s = huff_decode(&br, &lit_ht);
            if (s < 0) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
            if (s < 256) {
                int rrc = out_reserve(&out, 1u);
                if (rrc != Q4_OCR_OK) { free(out.buf); return rrc; }
                out.buf[out.len++] = (uint8_t)s;
            } else if (s == 256) {
                break;
            } else {
                int li = s - 257;
                if (li < 0 || li >= 29) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
                int lex = br_bits(&br, len_extra[li]);
                if (lex < 0) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
                size_t mlen = (size_t)len_base[li] + (size_t)lex;

                int di = huff_decode(&br, &dist_ht);
                if (di < 0 || di >= 30) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
                int dex = br_bits(&br, dist_extra[di]);
                if (dex < 0) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
                size_t dist = (size_t)dist_base[di] + (size_t)dex;
                if (dist == 0u || dist > out.len) { free(out.buf); return Q4_OCR_ERR_FORMAT; }
                int rrc = out_reserve(&out, mlen);
                if (rrc != Q4_OCR_OK) { free(out.buf); return rrc; }
                for (size_t k = 0u; k < mlen; k++) {
                    out.buf[out.len] = out.buf[out.len - dist];
                    out.len++;
                }
            }
        }
    } while (!bfinal);

    *out_buf = out.buf;
    *out_len = out.len;
    return Q4_OCR_OK;
}

static uint32_t rd_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  |  (uint32_t)p[3];
}

static uint32_t png_chunk_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static uint8_t paeth_pred(uint8_t a, uint8_t b, uint8_t c) {
    int p  = (int)a + (int)b - (int)c;
    int pa = abs(p - (int)a);
    int pb = abs(p - (int)b);
    int pc = abs(p - (int)c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

static bool png_unfilter_pass(uint8_t *raw, size_t raw_len,
                              uint32_t ph, uint32_t bpp_bytes, size_t row_bytes,
                              size_t *io_off) {
    const size_t stride_in = 1u + row_bytes;
    const size_t need = (size_t)ph * stride_in;
    if (*io_off > raw_len || need > raw_len - *io_off) return false;
    uint8_t *base = raw + *io_off;
    uint8_t *prev = NULL;
    for (uint32_t y = 0u; y < ph; y++) {
        uint8_t *scan = base + (size_t)y * stride_in;
        const uint8_t flt = scan[0];
        uint8_t *cur = scan + 1u;
        switch (flt) {
            case 0u:
                break;
            case 1u:
                for (size_t x = bpp_bytes; x < row_bytes; x++) {
                    cur[x] = (uint8_t)(cur[x] + cur[x - bpp_bytes]);
                }
                break;
            case 2u:
                if (prev) {
                    for (size_t x = 0u; x < row_bytes; x++) {
                        cur[x] = (uint8_t)(cur[x] + prev[x]);
                    }
                }
                break;
            case 3u:
                for (size_t x = 0u; x < row_bytes; x++) {
                    const uint32_t a = (x >= bpp_bytes) ? cur[x - bpp_bytes] : 0u;
                    const uint32_t b = prev ? prev[x] : 0u;
                    cur[x] = (uint8_t)(cur[x] + ((a + b) >> 1));
                }
                break;
            case 4u:
                for (size_t x = 0u; x < row_bytes; x++) {
                    const uint8_t a = (x >= bpp_bytes) ? cur[x - bpp_bytes] : 0u;
                    const uint8_t b = prev ? prev[x] : 0u;
                    const uint8_t c = (prev && x >= bpp_bytes) ? prev[x - bpp_bytes] : 0u;
                    cur[x] = (uint8_t)(cur[x] + paeth_pred(a, b, c));
                }
                break;
            default:
                return false;
        }
        prev = cur;
    }
    *io_off += need;
    return true;
}

static void png_put_rgba_pixel(uint8_t *dst_rgba, const uint8_t *row, uint32_t px,
                               uint8_t color_type, uint8_t bit_depth,
                               const uint8_t plte[256 * 3], uint32_t plte_n,
                               const uint8_t trns[256], uint32_t trns_n,
                               bool has_trns_gray, uint16_t trns_g16,
                               bool has_trns_rgb, uint16_t trns_r16,
                               uint16_t trns_gr16, uint16_t trns_b16) {
    uint8_t r = 255u, g = 255u, b = 255u, a = 255u;
    if (bit_depth < 8u) {
        const uint32_t ppb   = 8u / bit_depth;
        const uint32_t shift = (ppb - 1u - (px % ppb)) * bit_depth;
        const uint32_t mask  = (1u << bit_depth) - 1u;
        const uint32_t val   = (row[px / ppb] >> shift) & mask;
        if (color_type == 3u) {
            if (val < plte_n) {
                r = plte[val * 3u + 0u];
                g = plte[val * 3u + 1u];
                b = plte[val * 3u + 2u];
            }
            if (val < trns_n) a = trns[val];
        } else {
            /* 1/2/4-bit grayscale scaled to [0..255] */
            const uint8_t gv = (uint8_t)((val * 255u) / mask);
            r = g = b = gv;
            if (has_trns_gray && val == trns_g16) a = 0u;
        }
    } else {
        const uint32_t step = bit_depth / 8u;
        const uint32_t spp  = (color_type == 0u || color_type == 3u) ? 1u
                            : ((color_type == 2u) ? 3u : ((color_type == 4u) ? 2u : 4u));
        const uint8_t *p = row + (size_t)px * (size_t)(spp * step);
        if (color_type == 0u) {
            r = g = b = p[0];
            if (has_trns_gray) {
                const uint16_t s16 = (bit_depth == 16u)
                    ? (uint16_t)(((uint16_t)p[0] << 8) | p[1])
                    : (uint16_t)p[0];
                if (s16 == trns_g16) a = 0u;
            }
        } else if (color_type == 2u) {
            r = p[0]; g = p[step]; b = p[2u * step];
            if (has_trns_rgb) {
                const uint16_t sr = (bit_depth == 16u)
                    ? (uint16_t)(((uint16_t)p[0] << 8) | p[1]) : (uint16_t)p[0];
                const uint16_t sg = (bit_depth == 16u)
                    ? (uint16_t)(((uint16_t)p[2] << 8) | p[3]) : (uint16_t)p[1];
                const uint16_t sb = (bit_depth == 16u)
                    ? (uint16_t)(((uint16_t)p[4] << 8) | p[5]) : (uint16_t)p[2];
                if (sr == trns_r16 && sg == trns_gr16 && sb == trns_b16) a = 0u;
            }
        } else if (color_type == 3u) {
            const uint32_t idx = p[0];
            if (idx < plte_n) {
                r = plte[idx * 3u + 0u];
                g = plte[idx * 3u + 1u];
                b = plte[idx * 3u + 2u];
            }
            if (idx < trns_n) a = trns[idx];
        } else if (color_type == 4u) {
            r = g = b = p[0];
            a = p[step];
        } else if (color_type == 6u) {
            r = p[0]; g = p[step]; b = p[2u * step]; a = p[3u * step];
        }
    }
    dst_rgba[0] = r;
    dst_rgba[1] = g;
    dst_rgba[2] = b;
    dst_rgba[3] = a;
}

int q4_ocr_decode_png_mem(const uint8_t *png_bytes,
                          size_t png_len,
                          uint8_t **out_rgba,
                          uint32_t *out_w,
                          uint32_t *out_h) {
    if (out_rgba) *out_rgba = NULL;
    if (out_w)    *out_w    = 0u;
    if (out_h)    *out_h    = 0u;
    if (!png_bytes || png_len < 33u || !out_rgba || !out_w || !out_h) return Q4_OCR_ERR_ARG;

    static const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    if (memcmp(png_bytes, sig, 8u) != 0) return Q4_OCR_ERR_FORMAT;

    uint32_t width = 0u, height = 0u;
    uint8_t  bit_depth = 0u, color_type = 0u, interlace = 0u;
    bool     have_ihdr = false;
    uint8_t  plte[256 * 3];
    memset(plte, 0, sizeof(plte));
    uint32_t plte_n = 0u;
    uint8_t  trns[256];
    memset(trns, 255, sizeof(trns));
    uint32_t trns_n = 0u;

    uint8_t *idat = NULL;
    size_t   idat_len = 0u, idat_cap = 0u;
    const size_t k_max_idat_bytes = (size_t)128u * 1024u * 1024u;

    size_t pos = 8u;
    while (pos + 12u <= png_len) {
        const uint32_t clen = rd_be32(png_bytes + pos);
        const uint8_t *ctyp = png_bytes + pos + 4u;
        pos += 8u;
        if (clen > 0x7FFFFFFFu || clen > png_len - pos - 4u) { free(idat); return Q4_OCR_ERR_FORMAT; }
        const uint8_t *cdata = png_bytes + pos;
        const uint32_t crc_file = rd_be32(cdata + clen);
        const uint32_t crc_calc = png_chunk_crc32(ctyp, 4u + (size_t)clen);
        if (crc_file != crc_calc) { free(idat); return Q4_OCR_ERR_FORMAT; }
        pos += (size_t)clen + 4u;

        if (memcmp(ctyp, "IHDR", 4u) == 0) {
            if (clen != 13u) { free(idat); return Q4_OCR_ERR_FORMAT; }
            width      = rd_be32(cdata + 0u);
            height     = rd_be32(cdata + 4u);
            bit_depth  = cdata[8];
            color_type = cdata[9];
            if (cdata[10] != 0u || cdata[11] != 0u) { free(idat); return Q4_OCR_ERR_FORMAT; }
            interlace  = cdata[12];
            have_ihdr  = true;
        } else if (memcmp(ctyp, "PLTE", 4u) == 0 && (clen % 3u) == 0u) {
            plte_n = (clen / 3u <= 256u) ? (clen / 3u) : 256u;
            memcpy(plte, cdata, (size_t)plte_n * 3u);
        } else if (memcmp(ctyp, "tRNS", 4u) == 0) {
            trns_n = (clen <= 256u) ? clen : 256u;
            memcpy(trns, cdata, trns_n);
        } else if (memcmp(ctyp, "IDAT", 4u) == 0 && clen > 0u) {
            if (clen > k_max_idat_bytes || idat_len > k_max_idat_bytes - clen) {
                free(idat);
                return Q4_OCR_ERR_FORMAT;
            }
            if (idat_len + clen > idat_cap) {
                size_t nc = idat_cap ? (idat_cap * 2u) : 8192u;
                while (nc < idat_len + clen) nc *= 2u;
                if (nc > k_max_idat_bytes) nc = k_max_idat_bytes;
                uint8_t *nb = (uint8_t *)realloc(idat, nc);
                if (!nb) { free(idat); return Q4_OCR_ERR_OOM; }
                idat     = nb;
                idat_cap = nc;
            }
            memcpy(idat + idat_len, cdata, clen);
            idat_len += clen;
        } else if (memcmp(ctyp, "IEND", 4u) == 0) {
            break;
        }
    }

    if (!have_ihdr || width == 0u || height == 0u || width > 16384u || height > 16384u ||
        (uint64_t)width * (uint64_t)height > 64000000ULL || !idat) {
        free(idat);
        return Q4_OCR_ERR_FORMAT;
    }
    if (interlace > 1u) {
        free(idat);
        return Q4_OCR_ERR_UNSUP;
    }

    uint32_t spp = 0u;
    if (color_type == 0u) spp = 1u;      /* Gray */
    else if (color_type == 2u) spp = 3u; /* RGB */
    else if (color_type == 3u) spp = 1u; /* Palette */
    else if (color_type == 4u) spp = 2u; /* Gray+Alpha */
    else if (color_type == 6u) spp = 4u; /* RGBA */
    else { free(idat); return Q4_OCR_ERR_UNSUP; }

    if (bit_depth != 1u && bit_depth != 2u && bit_depth != 4u &&
        bit_depth != 8u && bit_depth != 16u) {
        free(idat);
        return Q4_OCR_ERR_UNSUP;
    }
    if (bit_depth < 8u && color_type != 0u && color_type != 3u) {
        free(idat);
        return Q4_OCR_ERR_FORMAT;
    }
    if (color_type == 3u && (bit_depth == 16u || plte_n == 0u)) {
        free(idat);
        return Q4_OCR_ERR_FORMAT;
    }

    const uint32_t bpp_bits  = spp * bit_depth;
    const uint32_t bpp_bytes = (bpp_bits + 7u) / 8u;
    static const uint32_t a7_x0[7] = { 0u, 4u, 0u, 2u, 0u, 1u, 0u };
    static const uint32_t a7_y0[7] = { 0u, 0u, 4u, 0u, 2u, 0u, 1u };
    static const uint32_t a7_dx[7] = { 8u, 8u, 4u, 4u, 2u, 2u, 1u };
    static const uint32_t a7_dy[7] = { 8u, 8u, 8u, 4u, 4u, 2u, 2u };

    size_t raw_need = 0u;
    if (interlace == 0u) {
        const size_t rb = ((size_t)width * bpp_bits + 7u) / 8u;
        raw_need = (size_t)height * (1u + rb);
    } else {
        for (int p = 0; p < 7; p++) {
            const uint32_t pw = (width  > a7_x0[p]) ? ((width  - a7_x0[p] + a7_dx[p] - 1u) / a7_dx[p]) : 0u;
            const uint32_t ph = (height > a7_y0[p]) ? ((height - a7_y0[p] + a7_dy[p] - 1u) / a7_dy[p]) : 0u;
            if (pw > 0u && ph > 0u) {
                raw_need += (size_t)ph * (1u + ((size_t)pw * bpp_bits + 7u) / 8u);
            }
        }
    }

    uint8_t *raw = NULL;
    size_t   raw_len = 0u;
    int rc = inflate_zlib(idat, idat_len, raw_need, &raw, &raw_len);
    free(idat);
    if (rc != Q4_OCR_OK) return rc;
    if (raw_len < raw_need) {
        free(raw);
        return Q4_OCR_ERR_FORMAT;
    }

    uint8_t *rgba = (uint8_t *)malloc((size_t)width * (size_t)height * 4u);
    if (!rgba) {
        free(raw);
        return Q4_OCR_ERR_OOM;
    }

    const bool has_trns_gray = (color_type == 0u && trns_n >= 2u);
    const bool has_trns_rgb  = (color_type == 2u && trns_n >= 6u);
    const uint16_t trns_g16  = has_trns_gray ? (uint16_t)(((uint16_t)trns[0] << 8) | trns[1]) : 0u;
    const uint16_t trns_r16  = has_trns_rgb  ? (uint16_t)(((uint16_t)trns[0] << 8) | trns[1]) : 0u;
    const uint16_t trns_gr16 = has_trns_rgb  ? (uint16_t)(((uint16_t)trns[2] << 8) | trns[3]) : 0u;
    const uint16_t trns_b16  = has_trns_rgb  ? (uint16_t)(((uint16_t)trns[4] << 8) | trns[5]) : 0u;

    size_t off = 0u;
    if (interlace == 0u) {
        const size_t rb = ((size_t)width * bpp_bits + 7u) / 8u;
        if (!png_unfilter_pass(raw, raw_len, height, bpp_bytes, rb, &off)) {
            free(raw); free(rgba);
            return Q4_OCR_ERR_FORMAT;
        }
        for (uint32_t y = 0u; y < height; y++) {
            const uint8_t *row = raw + (size_t)y * (1u + rb) + 1u;
            uint8_t       *out = rgba + (size_t)y * width * 4u;
            for (uint32_t x = 0u; x < width; x++) {
                png_put_rgba_pixel(out + (size_t)x * 4u, row, x,
                                   color_type, bit_depth, plte, plte_n, trns, trns_n,
                                   has_trns_gray, trns_g16,
                                   has_trns_rgb, trns_r16, trns_gr16, trns_b16);
            }
        }
    } else {
        for (int p = 0; p < 7; p++) {
            const uint32_t pw = (width  > a7_x0[p]) ? ((width  - a7_x0[p] + a7_dx[p] - 1u) / a7_dx[p]) : 0u;
            const uint32_t ph = (height > a7_y0[p]) ? ((height - a7_y0[p] + a7_dy[p] - 1u) / a7_dy[p]) : 0u;
            if (pw == 0u || ph == 0u) continue;
            const size_t rb = ((size_t)pw * bpp_bits + 7u) / 8u;
            const size_t p_start = off;
            if (!png_unfilter_pass(raw, raw_len, ph, bpp_bytes, rb, &off)) {
                free(raw); free(rgba);
                return Q4_OCR_ERR_FORMAT;
            }
            for (uint32_t y = 0u; y < ph; y++) {
                const uint8_t *row = raw + p_start + (size_t)y * (1u + rb) + 1u;
                const uint32_t dy = a7_y0[p] + y * a7_dy[p];
                for (uint32_t x = 0u; x < pw; x++) {
                    const uint32_t dx = a7_x0[p] + x * a7_dx[p];
                    png_put_rgba_pixel(rgba + ((size_t)dy * width + dx) * 4u, row, x,
                                       color_type, bit_depth, plte, plte_n, trns, trns_n,
                                       has_trns_gray, trns_g16,
                                       has_trns_rgb, trns_r16, trns_gr16, trns_b16);
                }
            }
        }
    }
    free(raw);

    /* Alpha-composite transparent PNGs onto white paper (255,255,255) so
     * transparent screenshots/scans never render black in downstream ops. */
    q4_ocr_rgba_composite_white(rgba, width, height);

    *out_rgba = rgba;
    *out_w    = width;
    *out_h    = height;
    return Q4_OCR_OK;
}

int q4_ocr_decode_png_file(const char *path,
                           uint8_t **out_rgba,
                           uint32_t *out_w,
                           uint32_t *out_h) {
    if (!path || !out_rgba || !out_w || !out_h) return Q4_OCR_ERR_ARG;
    FILE *fp = fopen(path, "rb");
    if (!fp) return Q4_OCR_ERR_IO;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return Q4_OCR_ERR_IO; }
    long sz = ftell(fp);
    if (sz <= 0 || sz > 128L * 1024L * 1024L) { fclose(fp); return Q4_OCR_ERR_FORMAT; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return Q4_OCR_ERR_IO; }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return Q4_OCR_ERR_OOM; }
    if (fread(buf, 1u, (size_t)sz, fp) != (size_t)sz) { free(buf); fclose(fp); return Q4_OCR_ERR_IO; }
    fclose(fp);
    int rc = q4_ocr_decode_png_mem(buf, (size_t)sz, out_rgba, out_w, out_h);
    free(buf);
    return rc;
}

/* =========================================================================
 * 2. Grayscale Conversion, Rotation & Resizers (Linear / Cubic / Area)
 * ========================================================================= */

void q4_ocr_rgba_composite_white(uint8_t *rgba, uint32_t w, uint32_t h) {
    if (!rgba || w == 0u || h == 0u) return;
    const size_t n = (size_t)w * h;
    for (size_t i = 0u; i < n; i++) {
        uint8_t *px = rgba + i * 4u;
        const uint32_t a = px[3];
        if (a < 255u) {
            const uint32_t inv_a = 255u - a;
            px[0] = (uint8_t)((px[0] * a + 255u * inv_a + 127u) / 255u);
            px[1] = (uint8_t)((px[1] * a + 255u * inv_a + 127u) / 255u);
            px[2] = (uint8_t)((px[2] * a + 255u * inv_a + 127u) / 255u);
            px[3] = 255u;
        }
    }
}

void q4_ocr_rgba_to_gray(const uint8_t *rgba, uint32_t w, uint32_t h, uint8_t *out_gray) {
    const size_t n = (size_t)w * h;
    for (size_t i = 0u; i < n; i++) {
        uint32_t r = rgba[i * 4u + 0u];
        uint32_t g = rgba[i * 4u + 1u];
        uint32_t b = rgba[i * 4u + 2u];
        uint32_t a = rgba[i * 4u + 3u];
        if (a < 255u) {
            /* Alpha-composite onto white paper (255) matching flatten_alpha() */
            const uint32_t inv_a = 255u - a;
            r = (r * a + 255u * inv_a + 127u) / 255u;
            g = (g * a + 255u * inv_a + 127u) / 255u;
            b = (b * a + 255u * inv_a + 127u) / 255u;
        }
        /* PIL/BT.601 luma: (r*299 + g*587 + b*114 + 500) / 1000 */
        out_gray[i] = (uint8_t)((r * 299u + g * 587u + b * 114u + 500u) / 1000u);
    }
}

void q4_ocr_rotate_gray_90ccw(const uint8_t *src, uint32_t w, uint32_t h, uint8_t *dst) {
    /* Output has width = h, height = w: dst[y', x'] = src[x', w - 1 - y'] */
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            const uint32_t ny = w - 1u - x;
            const uint32_t nx = y;
            dst[(size_t)ny * h + nx] = src[(size_t)y * w + x];
        }
    }
}

void q4_ocr_rotate_gray_90cw(const uint8_t *src, uint32_t w, uint32_t h, uint8_t *dst) {
    /* Output has width = h, height = w: dst[x, h - 1 - y] = src[y, x] */
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            const uint32_t ny = x;
            const uint32_t nx = h - 1u - y;
            dst[(size_t)ny * h + nx] = src[(size_t)y * w + x];
        }
    }
}

void q4_ocr_rotate_gray_180(const uint8_t *src, uint32_t w, uint32_t h, uint8_t *dst) {
    if (!src || !dst || w == 0u || h == 0u) return;
    const size_t n = (size_t)w * h;
    for (size_t i = 0u; i < n; i++) {
        dst[i] = src[n - 1u - i];
    }
}

static void rotate_gray_affine(const uint8_t *src, uint32_t sw, uint32_t sh,
                               uint8_t *dst, uint32_t dw, uint32_t dh,
                               float angle_deg_ccw, uint8_t fill_val) {
    const float rad = angle_deg_ccw * (3.14159265358979323846f / 180.0f);
    const float cs  = cosf(rad);
    const float sn  = sinf(rad);
    const float scx = 0.5f * (float)(sw - 1u);
    const float scy = 0.5f * (float)(sh - 1u);
    const float dcx = 0.5f * (float)(dw - 1u);
    const float dcy = 0.5f * (float)(dh - 1u);
    const float max_x = (float)(sw - 1u);
    const float max_y = (float)(sh - 1u);

    for (uint32_t y = 0u; y < dh; y++) {
        const float dy = (float)y - dcy;
        const float row_sx = scx - dy * sn;
        const float row_sy = scy + dy * cs;
        uint8_t *dr = dst + (size_t)y * dw;
        for (uint32_t x = 0u; x < dw; x++) {
            const float dx = (float)x - dcx;
            const float sx = row_sx + dx * cs;
            const float sy = row_sy + dx * sn;
            if (sx < 0.0f || sx > max_x || sy < 0.0f || sy > max_y) {
                dr[x] = fill_val;
                continue;
            }
            const uint32_t x0 = (uint32_t)sx;
            const uint32_t y0 = (uint32_t)sy;
            const uint32_t x1 = (x0 + 1u < sw) ? (x0 + 1u) : x0;
            const uint32_t y1 = (y0 + 1u < sh) ? (y0 + 1u) : y0;
            const float fx = sx - (float)x0;
            const float fy = sy - (float)y0;
            const uint8_t *r0 = src + (size_t)y0 * sw;
            const uint8_t *r1 = src + (size_t)y1 * sw;
            const float v0 = (1.0f - fx) * (float)r0[x0] + fx * (float)r0[x1];
            const float v1 = (1.0f - fx) * (float)r1[x0] + fx * (float)r1[x1];
            float val = (1.0f - fy) * v0 + fy * v1 + 0.5f;
            if (val < 0.0f) val = 0.0f;
            if (val > 255.0f) val = 255.0f;
            dr[x] = (uint8_t)val;
        }
    }
}

void q4_ocr_rotate_gray_deg(const uint8_t *src, uint32_t w, uint32_t h,
                            float angle_deg_ccw, uint8_t fill_val, uint8_t *dst) {
    if (!src || !dst || w == 0u || h == 0u) return;
    rotate_gray_affine(src, w, h, dst, w, h, angle_deg_ccw, fill_val);
}

int q4_ocr_rotate_gray_deg_expand(const uint8_t *src, uint32_t w, uint32_t h,
                                  float angle_deg_ccw, uint8_t fill_val,
                                  uint8_t **out_dst, uint32_t *out_w, uint32_t *out_h) {
    if (out_dst) *out_dst = NULL;
    if (out_w)   *out_w   = 0u;
    if (out_h)   *out_h   = 0u;
    if (!src || w == 0u || h == 0u || !out_dst || !out_w || !out_h) return Q4_OCR_ERR_ARG;

    const float rad = fabsf(angle_deg_ccw) * (3.14159265358979323846f / 180.0f);
    const float cs  = cosf(rad);
    const float sn  = sinf(rad);
    uint32_t dw = (uint32_t)ceilf((float)w * cs + (float)h * sn);
    uint32_t dh = (uint32_t)ceilf((float)w * sn + (float)h * cs);
    if (dw < w) dw = w;
    if (dh < h) dh = h;

    uint8_t *dst = (uint8_t *)malloc((size_t)dw * dh);
    if (!dst) return Q4_OCR_ERR_OOM;
    rotate_gray_affine(src, w, h, dst, dw, dh, angle_deg_ccw, fill_val);
    *out_dst = dst;
    *out_w   = dw;
    *out_h   = dh;
    return Q4_OCR_OK;
}

void q4_ocr_compute_analysis_dims(uint32_t w, uint32_t h, uint32_t max_side,
                                  uint32_t *out_w, uint32_t *out_h) {
    const uint32_t long_s = (w > h) ? w : h;
    uint32_t aw = w, ah = h;
    if (max_side > 0u && long_s > max_side) {
        const float sc = (float)max_side / (float)long_s;
        aw = (uint32_t)lrintf((float)w * sc);
        ah = (uint32_t)lrintf((float)h * sc);
        if (aw < 1u) aw = 1u;
        if (ah < 1u) ah = 1u;
        if (aw > max_side) aw = max_side;
        if (ah > max_side) ah = max_side;
    }
    if (out_w) *out_w = aw;
    if (out_h) *out_h = ah;
}

void q4_ocr_scale_boxes(q4_ocr_box_t *boxes, uint32_t n_boxes,
                        float sx, float sy, float max_w, float max_h) {
    if (!boxes || n_boxes == 0u) return;
    for (uint32_t i = 0u; i < n_boxes; i++) {
        float x0 = boxes[i].x0 * sx;
        float y0 = boxes[i].y0 * sy;
        float x1 = boxes[i].x1 * sx;
        float y1 = boxes[i].y1 * sy;
        if (x0 < 0.0f) x0 = 0.0f;
        if (y0 < 0.0f) y0 = 0.0f;
        if (x1 > max_w) x1 = max_w;
        if (y1 > max_h) y1 = max_h;
        boxes[i].x0 = x0;
        boxes[i].y0 = y0;
        boxes[i].x1 = x1;
        boxes[i].y1 = y1;
    }
}

static uint8_t clamp_u8_f(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 255.0f) return 255u;
    return (uint8_t)(v + 0.5f);
}

void q4_ocr_resize_u8_linear(const uint8_t *src, uint32_t sw, uint32_t sh,
                             uint8_t *dst, uint32_t dw, uint32_t dh) {
    if (dw == sw && dh == sh) {
        memcpy(dst, src, (size_t)sw * sh);
        return;
    }
    const float sy_scale = (float)sh / (float)dh;
    const float sx_scale = (float)sw / (float)dw;
    for (uint32_t dy = 0u; dy < dh; dy++) {
        float fy = ((float)dy + 0.5f) * sy_scale - 0.5f;
        int32_t y0 = (int32_t)floorf(fy);
        float wy1 = fy - (float)y0;
        int32_t y1 = y0 + 1;
        if (y0 < 0) { y0 = 0; wy1 = 0.0f; }
        if (y1 >= (int32_t)sh) { y1 = (int32_t)sh - 1; }
        if (y0 >= (int32_t)sh) { y0 = (int32_t)sh - 1; }
        const float wy0 = 1.0f - wy1;
        const uint8_t *r0 = src + (size_t)y0 * sw;
        const uint8_t *r1 = src + (size_t)y1 * sw;
        uint8_t *dr = dst + (size_t)dy * dw;

        for (uint32_t dx = 0u; dx < dw; dx++) {
            float fx = ((float)dx + 0.5f) * sx_scale - 0.5f;
            int32_t x0 = (int32_t)floorf(fx);
            float wx1 = fx - (float)x0;
            int32_t x1 = x0 + 1;
            if (x0 < 0) { x0 = 0; wx1 = 0.0f; }
            if (x1 >= (int32_t)sw) { x1 = (int32_t)sw - 1; }
            if (x0 >= (int32_t)sw) { x0 = (int32_t)sw - 1; }
            const float wx0 = 1.0f - wx1;
            float v = wy0 * (wx0 * (float)r0[x0] + wx1 * (float)r0[x1]) +
                      wy1 * (wx0 * (float)r1[x0] + wx1 * (float)r1[x1]);
            dr[dx] = clamp_u8_f(v);
        }
    }
}

static void cubic_weights(float t, float w[4]) {
    /* OpenCV INTER_CUBIC keys kernel with A = -0.75 */
    const float A = -0.75f;
    w[0] = ((A * (t + 1.0f) - 5.0f * A) * (t + 1.0f) + 8.0f * A) * (t + 1.0f) - 4.0f * A;
    w[1] = ((A + 2.0f) * t - (A + 3.0f)) * t * t + 1.0f;
    w[2] = ((A + 2.0f) * (1.0f - t) - (A + 3.0f)) * (1.0f - t) * (1.0f - t) + 1.0f;
    w[3] = 1.0f - w[0] - w[1] - w[2];
}

void q4_ocr_resize_u8_cubic(const uint8_t *src, uint32_t sw, uint32_t sh,
                            uint8_t *dst, uint32_t dw, uint32_t dh) {
    if (dw == sw && dh == sh) {
        memcpy(dst, src, (size_t)sw * sh);
        return;
    }
    const float sy_scale = (float)sh / (float)dh;
    const float sx_scale = (float)sw / (float)dw;
    for (uint32_t dy = 0u; dy < dh; dy++) {
        float fy = ((float)dy + 0.5f) * sy_scale - 0.5f;
        int32_t iy = (int32_t)floorf(fy);
        float wy[4];
        cubic_weights(fy - (float)iy, wy);
        const uint8_t *rows[4];
        for (int k = 0; k < 4; k++) {
            int32_t yy = iy - 1 + k;
            if (yy < 0) yy = 0;
            if (yy >= (int32_t)sh) yy = (int32_t)sh - 1;
            rows[k] = src + (size_t)yy * sw;
        }
        uint8_t *dr = dst + (size_t)dy * dw;
        for (uint32_t dx = 0u; dx < dw; dx++) {
            float fx = ((float)dx + 0.5f) * sx_scale - 0.5f;
            int32_t ix = (int32_t)floorf(fx);
            float wx[4];
            cubic_weights(fx - (float)ix, wx);
            int32_t xs[4];
            for (int k = 0; k < 4; k++) {
                int32_t xx = ix - 1 + k;
                if (xx < 0) xx = 0;
                if (xx >= (int32_t)sw) xx = (int32_t)sw - 1;
                xs[k] = xx;
            }
            float acc = 0.0f;
            for (int ky = 0; ky < 4; ky++) {
                float rsum = wx[0] * (float)rows[ky][xs[0]] + wx[1] * (float)rows[ky][xs[1]] +
                             wx[2] * (float)rows[ky][xs[2]] + wx[3] * (float)rows[ky][xs[3]];
                acc += wy[ky] * rsum;
            }
            dr[dx] = clamp_u8_f(acc);
        }
    }
}

void q4_ocr_resize_u8_area(const uint8_t *src, uint32_t sw, uint32_t sh,
                           uint8_t *dst, uint32_t dw, uint32_t dh) {
    if (dw == sw && dh == sh) {
        memcpy(dst, src, (size_t)sw * sh);
        return;
    }
    if (dw >= sw && dh >= sh) {
        q4_ocr_resize_u8_linear(src, sw, sh, dst, dw, dh);
        return;
    }
    const float sy_scale = (float)sh / (float)dh;
    const float sx_scale = (float)sw / (float)dw;
    for (uint32_t dy = 0u; dy < dh; dy++) {
        const float y0 = (float)dy * sy_scale;
        const float y1 = (float)(dy + 1u) * sy_scale;
        const int32_t iy0 = (int32_t)floorf(y0);
        int32_t iy1 = (int32_t)ceilf(y1);
        if (iy1 > (int32_t)sh) iy1 = (int32_t)sh;
        uint8_t *dr = dst + (size_t)dy * dw;

        for (uint32_t dx = 0u; dx < dw; dx++) {
            const float x0 = (float)dx * sx_scale;
            const float x1 = (float)(dx + 1u) * sx_scale;
            const int32_t ix0 = (int32_t)floorf(x0);
            int32_t ix1 = (int32_t)ceilf(x1);
            if (ix1 > (int32_t)sw) ix1 = (int32_t)sw;

            float sum = 0.0f, wsum = 0.0f;
            for (int32_t sy = iy0; sy < iy1; sy++) {
                float wy = fminf((float)(sy + 1), y1) - fmaxf((float)sy, y0);
                if (wy <= 0.0f) continue;
                const uint8_t *srow = src + (size_t)sy * sw;
                for (int32_t sx = ix0; sx < ix1; sx++) {
                    float wx = fminf((float)(sx + 1), x1) - fmaxf((float)sx, x0);
                    if (wx <= 0.0f) continue;
                    const float w = wy * wx;
                    sum  += w * (float)srow[sx];
                    wsum += w;
                }
            }
            dr[dx] = (wsum > 0.0f) ? clamp_u8_f(sum / wsum) : 0u;
        }
    }
}

/* =========================================================================
 * 3. Contrast Normalization, Morphology, Otsu & Line Cropping (ocr.py)
 * ========================================================================= */

static float percentile_u8(const uint8_t *img, size_t n, float pct) {
    if (n == 0u) return 0.0f;
    uint64_t hist[256];
    memset(hist, 0, sizeof(hist));
    for (size_t i = 0u; i < n; i++) hist[img[i]]++;

    const double pos = (double)pct / 100.0 * (double)(n - 1u);
    const uint64_t lo_rank = (uint64_t)floor(pos);
    const uint64_t hi_rank = (uint64_t)ceil(pos);
    const double   frac    = pos - (double)lo_rank;

    uint64_t acc = 0ULL;
    int lo_v = 0, hi_v = 255;
    bool got_lo = false;
    for (int v = 0; v < 256; v++) {
        acc += hist[v];
        if (!got_lo && acc > lo_rank) { lo_v = v; got_lo = true; }
        if (acc > hi_rank) { hi_v = v; break; }
    }
    return (float)((double)lo_v * (1.0 - frac) + (double)hi_v * frac);
}

/* O(N) Van Herk / Gil-Werman exact 1D sliding min/max (bit-exact with O(N*rad) window, 3 ops/px!) */
static void morph_1d_h(const uint8_t *src, uint8_t *dst, uint32_t w, uint32_t h, int rad, bool is_max) {
    if (w == 0u || h == 0u) return;
    if (rad <= 0 || w == 1u) { memcpy(dst, src, (size_t)w * h); return; }
    const uint32_t r = (uint32_t)rad;
    if (r >= w - 1u) {
        for (uint32_t y = 0u; y < h; y++) {
            const uint8_t *sr = src + (size_t)y * w;
            uint8_t       *dr = dst + (size_t)y * w;
            uint8_t best = sr[0];
            if (is_max) { for (uint32_t x = 1u; x < w; x++) if (sr[x] > best) best = sr[x]; }
            else        { for (uint32_t x = 1u; x < w; x++) if (sr[x] < best) best = sr[x]; }
            memset(dr, best, (size_t)w);
        }
        return;
    }
    const uint64_t k = 2ULL * (uint64_t)r + 1ULL;
    uint8_t *pfx = (uint8_t *)malloc((size_t)w);
    uint8_t *sfx = (uint8_t *)malloc((size_t)w);
    if (!pfx || !sfx) {
        free(pfx); free(sfx);
        for (uint32_t y = 0u; y < h; y++) {
            const uint8_t *sr = src + (size_t)y * w;
            uint8_t       *dr = dst + (size_t)y * w;
            for (uint32_t x = 0u; x < w; x++) {
                const uint32_t x0 = (x > r) ? (x - r) : 0u;
                const uint32_t x1 = (w - 1u - x > r) ? (x + r) : (w - 1u);
                uint8_t best = sr[x0];
                if (is_max) { for (uint32_t i = x0; i < x1; i++) if (sr[i + 1u] > best) best = sr[i + 1u]; }
                else        { for (uint32_t i = x0; i < x1; i++) if (sr[i + 1u] < best) best = sr[i + 1u]; }
                dr[x] = best;
            }
        }
        return;
    }

    for (uint32_t y = 0u; y < h; y++) {
        const uint8_t *sr = src + (size_t)y * w;
        uint8_t       *dr = dst + (size_t)y * w;
        /* Forward prefix pass in blocks of k */
        if (is_max) {
            for (uint32_t x = 0u; x < w; x++) {
                pfx[x] = ((uint64_t)x % k == 0ULL) ? sr[x] : ((sr[x] > pfx[x - 1u]) ? sr[x] : pfx[x - 1u]);
            }
            for (uint32_t x = w; x-- > 0u; ) {
                sfx[x] = (x == w - 1u || ((uint64_t)x + 1ULL) % k == 0ULL)
                       ? sr[x] : ((sr[x] > sfx[x + 1u]) ? sr[x] : sfx[x + 1u]);
            }
            for (uint32_t x = 0u; x < w; x++) {
                const uint32_t lo = (x > r) ? (x - r) : 0u;
                const uint32_t hi = (w - 1u - x > r) ? (x + r) : (w - 1u);
                /* If lo and hi are in the same k-block, lo==0 or hi==w-1 boundary check */
                if ((uint64_t)lo / k == (uint64_t)hi / k) {
                    uint8_t best = sr[lo];
                    for (uint32_t i = lo; i < hi; i++) if (sr[i + 1u] > best) best = sr[i + 1u];
                    dr[x] = best;
                } else {
                    const uint8_t a = sfx[lo], b = pfx[hi];
                    dr[x] = (a > b) ? a : b;
                }
            }
        } else {
            for (uint32_t x = 0u; x < w; x++) {
                pfx[x] = ((uint64_t)x % k == 0ULL) ? sr[x] : ((sr[x] < pfx[x - 1u]) ? sr[x] : pfx[x - 1u]);
            }
            for (uint32_t x = w; x-- > 0u; ) {
                sfx[x] = (x == w - 1u || ((uint64_t)x + 1ULL) % k == 0ULL)
                       ? sr[x] : ((sr[x] < sfx[x + 1u]) ? sr[x] : sfx[x + 1u]);
            }
            for (uint32_t x = 0u; x < w; x++) {
                const uint32_t lo = (x > r) ? (x - r) : 0u;
                const uint32_t hi = (w - 1u - x > r) ? (x + r) : (w - 1u);
                if ((uint64_t)lo / k == (uint64_t)hi / k) {
                    uint8_t best = sr[lo];
                    for (uint32_t i = lo; i < hi; i++) if (sr[i + 1u] < best) best = sr[i + 1u];
                    dr[x] = best;
                } else {
                    const uint8_t a = sfx[lo], b = pfx[hi];
                    dr[x] = (a < b) ? a : b;
                }
            }
        }
    }
    free(pfx);
    free(sfx);
}

static inline void row_minmax_u8(const uint8_t *a, const uint8_t *b, uint8_t *out, uint32_t w, bool is_max) {
    uint32_t x = 0u;
#if defined(__aarch64__)
    if (is_max) {
        for (; x + 16u <= w; x += 16u) vst1q_u8(out + x, vmaxq_u8(vld1q_u8(a + x), vld1q_u8(b + x)));
    } else {
        for (; x + 16u <= w; x += 16u) vst1q_u8(out + x, vminq_u8(vld1q_u8(a + x), vld1q_u8(b + x)));
    }
#endif
    if (is_max) {
        for (; x < w; x++) out[x] = (a[x] > b[x]) ? a[x] : b[x];
    } else {
        for (; x < w; x++) out[x] = (a[x] < b[x]) ? a[x] : b[x];
    }
}

/* O(N) NEON Van Herk / Gil-Werman exact vertical sliding min/max (bit-exact, 16 px/insn!) */
static void morph_1d_v(const uint8_t *src, uint8_t *dst, uint32_t w, uint32_t h, int rad, bool is_max) {
    if (w == 0u || h == 0u) return;
    if (rad <= 0 || h == 1u) { memcpy(dst, src, (size_t)w * h); return; }
    const uint32_t r = (uint32_t)rad;
    if (r >= h - 1u) {
        memcpy(dst, src, (size_t)w);
        for (uint32_t y = 1u; y < h; y++) {
            row_minmax_u8(dst, src + (size_t)y * w, dst, w, is_max);
        }
        for (uint32_t y = 1u; y < h; y++) {
            memcpy(dst + (size_t)y * w, dst, (size_t)w);
        }
        return;
    }
    const uint64_t k = 2ULL * (uint64_t)r + 1ULL;
    uint8_t *pfx = (uint8_t *)malloc((size_t)w * h);
    uint8_t *sfx = (uint8_t *)malloc((size_t)w * h);
    if (!pfx || !sfx) {
        free(pfx); free(sfx);
        for (uint32_t y = 0u; y < h; y++) {
            const uint32_t y0 = (y > r) ? (y - r) : 0u;
            const uint32_t y1 = (h - 1u - y > r) ? (y + r) : (h - 1u);
            uint8_t *dr = dst + (size_t)y * w;
            memcpy(dr, src + (size_t)y0 * w, w);
            for (uint32_t yy = y0; yy < y1; yy++) {
                row_minmax_u8(dr, src + (size_t)(yy + 1u) * w, dr, w, is_max);
            }
        }
        return;
    }
    for (uint32_t y = 0u; y < h; y++) {
        if ((uint64_t)y % k == 0ULL) {
            memcpy(pfx + (size_t)y * w, src + (size_t)y * w, w);
        } else {
            row_minmax_u8(pfx + (size_t)(y - 1u) * w, src + (size_t)y * w, pfx + (size_t)y * w, w, is_max);
        }
    }
    for (uint32_t y = h; y-- > 0u; ) {
        if (y == h - 1u || ((uint64_t)y + 1ULL) % k == 0ULL) {
            memcpy(sfx + (size_t)y * w, src + (size_t)y * w, w);
        } else {
            row_minmax_u8(sfx + (size_t)(y + 1u) * w, src + (size_t)y * w, sfx + (size_t)y * w, w, is_max);
        }
    }
    for (uint32_t y = 0u; y < h; y++) {
        const uint32_t lo = (y > r) ? (y - r) : 0u;
        const uint32_t hi = (h - 1u - y > r) ? (y + r) : (h - 1u);
        uint8_t *dr = dst + (size_t)y * w;
        if ((uint64_t)lo / k == (uint64_t)hi / k) {
            memcpy(dr, src + (size_t)lo * w, w);
            for (uint32_t yy = lo; yy < hi; yy++) {
                row_minmax_u8(dr, src + (size_t)(yy + 1u) * w, dr, w, is_max);
            }
        } else {
            row_minmax_u8(sfx + (size_t)lo * w, pfx + (size_t)hi * w, dr, w, is_max);
        }
    }
    free(pfx);
    free(sfx);
}

/* Row-major cache-friendly O(N) separable box blur (bit-exact, aliasing-safe when src == tmp) */
static void box_blur_u8(const uint8_t *src, uint8_t *dst, uint8_t *tmp, uint32_t w, uint32_t h, int rad) {
    if (w == 0u || h == 0u) return;
    if (rad <= 0) {
        if (dst != src) memcpy(dst, src, (size_t)w * h);
        return;
    }
    const uint32_t r = (uint32_t)rad;
    const uint32_t init_w = (r < w - 1u) ? (r + 1u) : w;
    const uint32_t init_h = (r < h - 1u) ? (r + 1u) : h;
    uint8_t *row_copy = (src == tmp) ? (uint8_t *)malloc((size_t)w) : NULL;
    for (uint32_t y = 0u; y < h; y++) {
        const uint8_t *sr = src + (size_t)y * w;
        uint8_t       *tr = tmp + (size_t)y * w;
        if (row_copy) {
            memcpy(row_copy, sr, (size_t)w);
            sr = row_copy;
        }
        uint32_t sum = 0u;
        for (uint32_t x = 0u; x < init_w; x++) sum += sr[x];
        uint32_t cnt = init_w;
        for (uint32_t x = 0u; x < w; x++) {
            tr[x] = (cnt > 0u) ? (uint8_t)((sum + cnt / 2u) / cnt) : sr[x];
            if (x >= r) { sum -= sr[x - r]; cnt--; }
            if (w - 1u - x > r) { sum += sr[x + r + 1u]; cnt++; }
        }
    }
    free(row_copy);
    uint32_t *col_sum = (uint32_t *)calloc((size_t)w, sizeof(uint32_t));
    if (!col_sum) {
        for (uint32_t x = 0u; x < w; x++) {
            uint32_t sum = 0u;
            for (uint32_t y = 0u; y < init_h; y++) sum += tmp[(size_t)y * w + x];
            uint32_t cnt = init_h;
            for (uint32_t y = 0u; y < h; y++) {
                dst[(size_t)y * w + x] = (cnt > 0u) ? (uint8_t)((sum + cnt / 2u) / cnt) : tmp[(size_t)y * w + x];
                if (y >= r) { sum -= tmp[(size_t)(y - r) * w + x]; cnt--; }
                if (h - 1u - y > r) { sum += tmp[(size_t)(y + r + 1u) * w + x]; cnt++; }
            }
        }
        return;
    }
    uint32_t cnt = init_h;
    for (uint32_t y = 0u; y < init_h; y++) {
        const uint8_t *tr = tmp + (size_t)y * w;
        for (uint32_t x = 0u; x < w; x++) col_sum[x] += tr[x];
    }
    for (uint32_t y = 0u; y < h; y++) {
        uint8_t *dr = dst + (size_t)y * w;
        const uint32_t half = cnt / 2u;
        for (uint32_t x = 0u; x < w; x++) {
            dr[x] = (cnt > 0u) ? (uint8_t)((col_sum[x] + half) / cnt) : tmp[(size_t)y * w + x];
        }
        if (y >= r) {
            const uint8_t *rr = tmp + (size_t)(y - r) * w;
            for (uint32_t x = 0u; x < w; x++) col_sum[x] -= rr[x];
            cnt--;
        }
        if (h - 1u - y > r) {
            const uint8_t *ar = tmp + (size_t)(y + r + 1u) * w;
            for (uint32_t x = 0u; x < w; x++) col_sum[x] += ar[x];
            cnt++;
        }
    }
    free(col_sum);
}

int q4_ocr_normalize_contrast(const uint8_t *gray, uint32_t w, uint32_t h,
                              bool gentle, uint8_t *out_gray) {
    if (!gray || !out_gray || w == 0u || h == 0u ||
        w > (uint32_t)INT32_MAX || h > (uint32_t)INT32_MAX ||
        (size_t)w > SIZE_MAX / (size_t)h) {
        return Q4_OCR_ERR_ARG;
    }
    const size_t n = (size_t)w * (size_t)h;
    if (n < (size_t)w || n < (size_t)h) return Q4_OCR_ERR_ARG;
    memcpy(out_gray, gray, n);
    const uint32_t min_dim = (w < h) ? w : h;
    if (min_dim < 4u) return Q4_OCR_OK;
    if (n < 4u * (size_t)w || n < 4u * (size_t)h) return Q4_OCR_ERR_ARG;

    /* 1. Dark-mode inversion (_is_dark) */
    bool did_invert = false;
    float lo = percentile_u8(out_gray, n, 1.0f);
    float hi = percentile_u8(out_gray, n, 99.0f);
    if (hi - lo >= 25.0f) {
        const float mid = 0.5f * (lo + hi);
        size_t bright = 0u;
        for (size_t i = 0u; i < n; i++) {
            if ((float)out_gray[i] > mid) bright++;
        }
        if ((double)bright < 0.5 * (double)n) {
            did_invert = true;
            for (size_t i = 0u; i < n; i++) out_gray[i] = (uint8_t)(255u - out_gray[i]);
        }
    }

    /* 2. Paper background estimation & uneven-lighting flatten */
    if (min_dim >= 8u) {
        uint32_t k = (min_dim / 3u) | 1u;
        if (k < 3u) k = 3u;
        /* Cap radius on huge pages via 2x downsampled paper estimate if k > 41 */
        const int rad = (int)((k > 41u ? 41u : k) / 2u);
        uint8_t *tmp1 = (uint8_t *)malloc(n);
        uint8_t *tmp2 = (uint8_t *)malloc(n);
        if (!tmp1 || !tmp2) { free(tmp1); free(tmp2); return Q4_OCR_ERR_OOM; }

        /* Morph close = dilate -> erode, then box blur */
        morph_1d_h(out_gray, tmp1, w, h, rad, true);
        morph_1d_v(tmp1, tmp2, w, h, rad, true);
        morph_1d_h(tmp2, tmp1, w, h, rad, false);
        morph_1d_v(tmp1, tmp2, w, h, rad, false);
        box_blur_u8(tmp2, tmp1, tmp2, w, h, rad);

        const float p_lo = percentile_u8(tmp1, n, 5.0f);
        const float p_hi = percentile_u8(tmp1, n, 95.0f);
        if (!gentle || (p_hi - p_lo > 40.0f)) {
            for (size_t i = 0u; i < n; i++) {
                const float denom = (tmp1[i] > 1u) ? (float)tmp1[i] : 1.0f;
                float flat = ((float)out_gray[i] / denom) * 255.0f;
                if (flat < 0.0f) flat = 0.0f;
                if (flat > 255.0f) flat = 255.0f;
                out_gray[i] = (uint8_t)flat;
            }
        }
        free(tmp1);
        free(tmp2);
    }

    /* 3. Contrast stretch if dark-inverted (maps #1E1E24->224 cleanly to white 255, #98),
     *    !gentle, or faint (< 100 range) */
    lo = percentile_u8(out_gray, n, 1.0f);
    hi = percentile_u8(out_gray, n, 99.0f);
    if ((did_invert || !gentle || (hi - lo < 100.0f)) && (hi - lo >= 25.0f)) {
        const float scale = 255.0f / (hi - lo);
        for (size_t i = 0u; i < n; i++) {
            float v = ((float)out_gray[i] - lo) * scale;
            if (v < 0.0f) v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            out_gray[i] = (uint8_t)v;
        }
    }
    return Q4_OCR_OK;
}

int q4_ocr_page_norm_init(const uint8_t *gray, uint32_t w, uint32_t h,
                          bool gentle, q4_ocr_page_norm_t *out_pn) {
    if (!gray || !out_pn || w == 0u || h == 0u) return Q4_OCR_ERR_ARG;
    memset(out_pn, 0, sizeof(*out_pn));
    out_pn->page_w = w;
    out_pn->page_h = h;

    uint32_t sw = w, sh = h;
    q4_ocr_compute_analysis_dims(w, h, 960u, &sw, &sh);
    const size_t sn = (size_t)sw * sh;
    uint8_t *small = (uint8_t *)malloc(sn);
    if (!small) return Q4_OCR_ERR_OOM;
    if (sw == w && sh == h) {
        memcpy(small, gray, sn);
    } else {
        q4_ocr_resize_u8_area(gray, w, h, small, sw, sh);
    }

    const uint32_t min_dim = (sw < sh) ? sw : sh;
    if (min_dim < 4u) {
        free(small);
        return Q4_OCR_OK;
    }

    /* 1. Dark-mode detection */
    float lo = percentile_u8(small, sn, 1.0f);
    float hi = percentile_u8(small, sn, 99.0f);
    if (hi - lo >= 25.0f) {
        const float mid = 0.5f * (lo + hi);
        size_t bright = 0u;
        for (size_t i = 0u; i < sn; i++) {
            if ((float)small[i] > mid) bright++;
        }
        if ((double)bright < 0.5 * (double)sn) {
            out_pn->invert_dark = true;
            for (size_t i = 0u; i < sn; i++) small[i] = (uint8_t)(255u - small[i]);
        }
    }

    /* 2. Low-frequency paper illumination estimate on <=960 px thumbnail */
    if (min_dim >= 8u) {
        uint32_t k = (min_dim / 3u) | 1u;
        if (k < 3u) k = 3u;
        const int rad = (int)((k > 41u ? 41u : k) / 2u);
        uint8_t *tmp1 = (uint8_t *)malloc(sn);
        uint8_t *tmp2 = (uint8_t *)malloc(sn);
        if (!tmp1 || !tmp2) {
            free(tmp1); free(tmp2); free(small);
            return Q4_OCR_ERR_OOM;
        }
        morph_1d_h(small, tmp1, sw, sh, rad, true);
        morph_1d_v(tmp1, tmp2, sw, sh, rad, true);
        morph_1d_h(tmp2, tmp1, sw, sh, rad, false);
        morph_1d_v(tmp1, tmp2, sw, sh, rad, false);
        box_blur_u8(tmp2, tmp1, tmp2, sw, sh, rad);
        free(tmp2);

        const float p_lo = percentile_u8(tmp1, sn, 5.0f);
        const float p_hi = percentile_u8(tmp1, sn, 95.0f);
        if (!gentle || (p_hi - p_lo > 40.0f)) {
            out_pn->flatten_bg = true;
            out_pn->bg_map     = tmp1;
            out_pn->bg_w       = sw;
            out_pn->bg_h       = sh;
            for (size_t i = 0u; i < sn; i++) {
                const float denom = (tmp1[i] > 1u) ? (float)tmp1[i] : 1.0f;
                float flat = ((float)small[i] / denom) * 255.0f;
                if (flat < 0.0f) flat = 0.0f;
                if (flat > 255.0f) flat = 255.0f;
                small[i] = (uint8_t)flat;
            }
        } else {
            free(tmp1);
        }
    }

    /* 3. Faint-page / dark-theme contrast stretch (#98) */
    lo = percentile_u8(small, sn, 1.0f);
    hi = percentile_u8(small, sn, 99.0f);
    if ((out_pn->invert_dark || !gentle || (hi - lo < 100.0f)) && (hi - lo >= 25.0f)) {
        out_pn->stretch       = true;
        out_pn->stretch_lo    = lo;
        out_pn->stretch_scale = 255.0f / (hi - lo);
    }

    free(small);
    return Q4_OCR_OK;
}

void q4_ocr_page_norm_apply_crop(const q4_ocr_page_norm_t *pn,
                                 const uint8_t *page_gray,
                                 uint32_t x0, uint32_t y0,
                                 uint32_t cw, uint32_t ch,
                                 uint8_t *out_crop) {
    if (!pn || !page_gray || !out_crop || cw == 0u || ch == 0u) return;
    const uint32_t pw = pn->page_w;
    if (!pn->invert_dark && !pn->flatten_bg && !pn->stretch) {
        for (uint32_t y = 0u; y < ch; y++) {
            memcpy(out_crop + (size_t)y * cw,
                   page_gray + (size_t)(y0 + y) * pw + x0, cw);
        }
        return;
    }

    const float sx = pn->bg_map ? ((float)pn->bg_w / (float)pn->page_w) : 0.0f;
    const float sy = pn->bg_map ? ((float)pn->bg_h / (float)pn->page_h) : 0.0f;
    for (uint32_t y = 0u; y < ch; y++) {
        const uint8_t *sr = page_gray + (size_t)(y0 + y) * pw + x0;
        uint8_t       *dr = out_crop + (size_t)y * cw;
        float bgy = pn->bg_map ? (((float)(y0 + y) + 0.5f) * sy - 0.5f) : 0.0f;
        if (bgy < 0.0f) bgy = 0.0f;
        uint32_t by0 = pn->bg_map ? (uint32_t)bgy : 0u;
        if (pn->bg_map && by0 >= pn->bg_h) by0 = pn->bg_h - 1u;
        uint32_t by1 = (pn->bg_map && by0 + 1u < pn->bg_h) ? (by0 + 1u) : by0;
        const float fy = bgy - (float)by0;

        for (uint32_t x = 0u; x < cw; x++) {
            float v = pn->invert_dark ? (float)(255u - sr[x]) : (float)sr[x];
            if (pn->flatten_bg && pn->bg_map) {
                float bgx = ((float)(x0 + x) + 0.5f) * sx - 0.5f;
                if (bgx < 0.0f) bgx = 0.0f;
                uint32_t bx0 = (uint32_t)bgx;
                if (bx0 >= pn->bg_w) bx0 = pn->bg_w - 1u;
                uint32_t bx1 = (bx0 + 1u < pn->bg_w) ? (bx0 + 1u) : bx0;
                const float fx = bgx - (float)bx0;
                const uint8_t *br0 = pn->bg_map + (size_t)by0 * pn->bg_w;
                const uint8_t *br1 = pn->bg_map + (size_t)by1 * pn->bg_w;
                const float r0 = (1.0f - fx) * (float)br0[bx0] + fx * (float)br0[bx1];
                const float r1 = (1.0f - fx) * (float)br1[bx0] + fx * (float)br1[bx1];
                const float denom = fmaxf(1.0f, (1.0f - fy) * r0 + fy * r1);
                v = (v / denom) * 255.0f;
                if (v < 0.0f) v = 0.0f;
                if (v > 255.0f) v = 255.0f;
            }
            if (pn->stretch) {
                v = (v - pn->stretch_lo) * pn->stretch_scale;
                if (v < 0.0f) v = 0.0f;
                if (v > 255.0f) v = 255.0f;
            }
            dr[x] = (uint8_t)v;
        }
    }
}

void q4_ocr_page_norm_free(q4_ocr_page_norm_t *pn) {
    if (!pn) return;
    free(pn->bg_map);
    memset(pn, 0, sizeof(*pn));
}

int q4_ocr_scale_to_height(const uint8_t *gray, uint32_t w, uint32_t h,
                           uint32_t line_height, uint32_t max_width,
                           float **out_ink_f32, uint32_t *out_w) {
    if (out_ink_f32) *out_ink_f32 = NULL;
    if (out_w)       *out_w       = 0u;
    if (!gray || w == 0u || h == 0u || line_height == 0u || !out_ink_f32 || !out_w) {
        return Q4_OCR_ERR_ARG;
    }

    int32_t nw = (int32_t)lrintf((float)w * (float)line_height / (float)h);
    if (nw < 8) nw = 8;
    if ((uint32_t)nw > max_width) nw = (int32_t)max_width;
    const uint32_t new_w = (uint32_t)nw;

    uint8_t *rsz = (uint8_t *)malloc((size_t)line_height * new_w);
    float   *ink = (float *)malloc((size_t)line_height * new_w * sizeof(float));
    if (!rsz || !ink) { free(rsz); free(ink); return Q4_OCR_ERR_OOM; }

    if (h < line_height) {
        q4_ocr_resize_u8_cubic(gray, w, h, rsz, new_w, line_height);
    } else {
        q4_ocr_resize_u8_area(gray, w, h, rsz, new_w, line_height);
    }
    const size_t n = (size_t)line_height * new_w;
    for (size_t i = 0u; i < n; i++) {
        ink[i] = 1.0f - (float)rsz[i] * (1.0f / 255.0f);
    }
    free(rsz);
    *out_ink_f32 = ink;
    *out_w       = new_w;
    return Q4_OCR_OK;
}

/* --- Helpers for line_crops (exact ocr.py) --- */

static uint8_t otsu_threshold_u8(const uint8_t *img, size_t n) {
    uint64_t hist[256];
    memset(hist, 0, sizeof(hist));
    for (size_t i = 0u; i < n; i++) hist[img[i]]++;
    double sum_all = 0.0;
    for (int i = 0; i < 256; i++) sum_all += (double)i * (double)hist[i];

    double wB = 0.0, sumB = 0.0, max_var = -1.0;
    uint8_t best_t = 0u;
    for (int t = 0; t < 256; t++) {
        wB += (double)hist[t];
        if (wB <= 0.0) continue;
        const double wF = (double)n - wB;
        if (wF <= 0.0) break;
        sumB += (double)t * (double)hist[t];
        const double mB = sumB / wB;
        const double mF = (sum_all - sumB) / wF;
        const double diff = mB - mF;
        const double var_between = wB * wF * diff * diff;
        if (var_between > max_var) {
            max_var = var_between;
            best_t  = (uint8_t)t;
        }
    }
    return best_t;
}

/* 8-connected BFS flood fill labeling for _preserve_thin_strokes / _joined */
static void ccl_filter(const uint8_t *mask, const uint8_t *seeds, uint32_t w, uint32_t h,
                       bool keep_thin_isolated, uint8_t *out) {
    if (!mask || !seeds || !out || w == 0u || h == 0u ||
        w > (uint32_t)INT32_MAX || h > (uint32_t)INT32_MAX ||
        (size_t)w > SIZE_MAX / (size_t)h) {
        return;
    }
    const size_t n = (size_t)w * (size_t)h;
    if (n < (size_t)w || n < (size_t)h) return;
    if (n > SIZE_MAX / sizeof(uint32_t) || n > (size_t)UINT32_MAX) {
        memcpy(out, seeds, n);
        return;
    }
    uint8_t *vis = (uint8_t *)calloc(n, 1u);
    uint32_t *q  = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (!vis || !q) {
        memcpy(out, seeds, n);
        free(vis); free(q);
        return;
    }
    memcpy(out, seeds, n);

    size_t seed_cnt = 0u;
    for (size_t i = 0u; i < n; i++) if (seeds[i]) seed_cnt++;

    static const int dx[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
    static const int dy[8] = { -1,-1,-1,  0, 0,  1, 1, 1 };

    for (size_t i = 0u; i < n; i++) {
        if (!mask[i] || vis[i]) continue;
        size_t head = 0u, tail = 0u;
        q[tail++] = (uint32_t)i;
        vis[i] = 1u;
        bool touches_seed = (seeds[i] != 0u);
        uint32_t minx = (uint32_t)(i % w), maxx = minx;
        uint32_t miny = (uint32_t)(i / w), maxy = miny;

        while (head < tail) {
            const uint32_t cur = q[head++];
            const uint32_t cy = cur / w, cx = cur % w;
            if (cx < minx) minx = cx;
            if (cx > maxx) maxx = cx;
            if (cy < miny) miny = cy;
            if (cy > maxy) maxy = cy;
            if (seeds[cur]) touches_seed = true;
            for (int d = 0; d < 8; d++) {
                const int32_t nx = (int32_t)cx + dx[d];
                const int32_t ny = (int32_t)cy + dy[d];
                if (nx < 0 || ny < 0 || nx >= (int32_t)w || ny >= (int32_t)h) continue;
                const size_t ni = (size_t)ny * (size_t)w + (size_t)nx;
                if (ni < n && mask[ni] && !vis[ni]) {
                    vis[ni] = 1u;
                    if (tail < n) q[tail++] = (uint32_t)ni;
                }
            }
        }
        const uint32_t cw = maxx - minx + 1u;
        const uint32_t ch = maxy - miny + 1u;
        const bool keep = touches_seed ||
                          (keep_thin_isolated && tail >= 4u && (cw >= 4u || ch >= 4u));
        if (keep) {
            for (size_t k = 0u; k < tail; k++) out[q[k]] = 1u;
        }
    }

    size_t out_cnt = 0u;
    for (size_t i = 0u; i < n; i++) if (out[i]) out_cnt++;
    const size_t lim = (seed_cnt > 0u) ? (3u * seed_cnt) : 3u;
    if ((double)out_cnt > 0.3 * (double)n && out_cnt > lim) {
        if (keep_thin_isolated && seed_cnt > 0u) {
            free(vis); free(q);
            ccl_filter(mask, seeds, w, h, false, out);
            return;
        }
        memcpy(out, seeds, n);
    }

    free(vis);
    free(q);
}

typedef struct y_band { int32_t top, bot; } y_band_t;

static int cmp_y_band(const void *a, const void *b) {
    const y_band_t *ba = (const y_band_t *)a, *bb = (const y_band_t *)b;
    if (ba->top != bb->top) return (ba->top < bb->top) ? -1 : 1;
    return (ba->bot < bb->bot) ? -1 : ((ba->bot > bb->bot) ? 1 : 0);
}

static uint32_t find_text_bands(const uint8_t *ink, uint32_t w, uint32_t h, y_band_t **out_bands) {
    *out_bands = NULL;
    if (!ink || w == 0u || h == 0u || h > (uint32_t)INT32_MAX) return 0u;
    const float row_thr = ((0.003f * (float)w) > 1.0f) ? (0.003f * (float)w) : 1.0f;
    y_band_t *runs = (y_band_t *)malloc(((size_t)h + 1u) * sizeof(y_band_t));
    if (!runs) return 0u;
    uint32_t nr = 0u;
    bool in_run = false;
    int32_t rstart = 0;
    for (uint32_t y = 0u; y < h; y++) {
        uint32_t sum = 0u;
        const uint8_t *row = ink + (size_t)y * w;
        for (uint32_t x = 0u; x < w; x++) sum += row[x];
        const bool has = ((float)sum > row_thr);
        if (has && !in_run) { rstart = (int32_t)y; in_run = true; }
        else if (!has && in_run) { runs[nr].top = rstart; runs[nr].bot = (int32_t)y; nr++; in_run = false; }
    }
    if (in_run) { runs[nr].top = rstart; runs[nr].bot = (int32_t)h; nr++; }
    if (nr == 0u) { free(runs); return 0u; }

    int32_t tallest = 1;
    for (uint32_t i = 0u; i < nr; i++) {
        if (runs[i].bot - runs[i].top > tallest) tallest = runs[i].bot - runs[i].top;
    }

    /* Join gaps <= max(1, 0.18 * tallest) */
    uint32_t nj = 1u;
    const float gap_lim = (0.18f * (float)tallest > 1.0f) ? (0.18f * (float)tallest) : 1.0f;
    for (uint32_t i = 1u; i < nr; i++) {
        if ((float)(runs[i].top - runs[nj - 1u].bot) <= gap_lim) {
            runs[nj - 1u].bot = runs[i].bot;
        } else {
            runs[nj++] = runs[i];
        }
    }
    nr = nj;
    tallest = 1;
    for (uint32_t i = 0u; i < nr; i++) {
        if (runs[i].bot - runs[i].top > tallest) tallest = runs[i].bot - runs[i].top;
    }

    y_band_t *bands = (y_band_t *)malloc((size_t)(nr + 1u) * sizeof(y_band_t));
    y_band_t *small = (y_band_t *)malloc((size_t)(nr + 1u) * sizeof(y_band_t));
    if (!bands || !small) { free(runs); free(bands); free(small); return 0u; }
    uint32_t nb = 0u, ns = 0u;
    for (uint32_t i = 0u; i < nr; i++) {
        if ((float)(runs[i].bot - runs[i].top) >= 0.4f * (float)tallest) bands[nb++] = runs[i];
        else small[ns++] = runs[i];
    }
    free(runs);
    if (nb == 0u) { free(bands); free(small); return 0u; }

    /* Sort small bands tallest-first and attach dots/harakat to nearest band */
    for (uint32_t i = 1u; i < ns; i++) {
        y_band_t key = small[i];
        uint32_t j = i;
        while (j > 0u && (small[j - 1u].bot - small[j - 1u].top) < (key.bot - key.top)) {
            small[j] = small[j - 1u];
            j--;
        }
        small[j] = key;
    }
    for (uint32_t i = 0u; i < ns; i++) {
        const int32_t a = small[i].top, b = small[i].bot;
        uint32_t best = 0u;
        int32_t best_d = 1000000000;
        for (uint32_t k = 0u; k < nb; k++) {
            int32_t d1 = a - bands[k].bot;
            int32_t d2 = bands[k].top - b;
            int32_t d  = (d1 > d2) ? d1 : d2;
            if (d < best_d) { best_d = d; best = k; }
        }
        if ((float)best_d <= 0.55f * (float)(bands[best].bot - bands[best].top)) {
            if (a < bands[best].top) bands[best].top = a;
            if (b > bands[best].bot) bands[best].bot = b;
        } else if ((float)(b - a) >= 0.25f * (float)tallest) {
            bands[nb++] = small[i];
        }
    }
    free(small);

    qsort(bands, nb, sizeof(y_band_t), cmp_y_band);
    y_band_t *full = (y_band_t *)malloc((size_t)nb * sizeof(y_band_t));
    if (full) {
        uint32_t nf = 0u;
        for (uint32_t i = 0u; i < nb; i++) {
            const bool clipped = ((bands[i].top == 0 || bands[i].bot == (int32_t)h) &&
                                  (float)(bands[i].bot - bands[i].top) < 0.75f * (float)tallest);
            if (!clipped) full[nf++] = bands[i];
        }
        if (nf > 0u) {
            memcpy(bands, full, (size_t)nf * sizeof(y_band_t));
            nb = nf;
        }
        free(full);
    }
    *out_bands = bands;
    return nb;
}

int q4_ocr_extract_line_crops(const uint8_t *gray, uint32_t w, uint32_t h,
                              bool split,
                              const q4_ocr_box_t *finder_boxes, uint32_t n_finder_boxes,
                              q4_ocr_gray_crop_t **out_crops, uint32_t *out_n_crops) {
    if (out_crops)   *out_crops   = NULL;
    if (out_n_crops) *out_n_crops = 0u;
    if (!gray || w == 0u || h == 0u ||
        w > (uint32_t)INT32_MAX || h > (uint32_t)INT32_MAX ||
        (size_t)w > SIZE_MAX / (size_t)h || !out_crops || !out_n_crops) {
        return Q4_OCR_ERR_ARG;
    }

    const size_t n = (size_t)w * (size_t)h;
    if (n < (size_t)w || n < (size_t)h) return Q4_OCR_ERR_ARG;
    uint8_t *read = (uint8_t *)malloc(n);
    if (!read) return Q4_OCR_ERR_OOM;

    int rc = q4_ocr_normalize_contrast(gray, w, h, true, read);
    if (rc != Q4_OCR_OK) { free(read); return rc; }

    const uint32_t min_dim = (w < h) ? w : h;
    if (min_dim < 4u) {
        q4_ocr_gray_crop_t *c = (q4_ocr_gray_crop_t *)calloc(1u, sizeof(*c));
        if (!c) { free(read); return Q4_OCR_ERR_OOM; }
        c[0].gray = read; c[0].w = w; c[0].h = h;
        c[0].box = (q4_ocr_box_t){ 0.0f, 0.0f, (float)w, (float)h };
        *out_crops   = c;
        *out_n_crops = 1u;
        return Q4_OCR_OK;
    }
    if (n < 4u * (size_t)w || n < 4u * (size_t)h) { free(read); return Q4_OCR_ERR_ARG; }

    uint8_t rmin = 255u, rmax = 0u;
    for (size_t i = 0u; i < n; i++) {
        if (read[i] < rmin) rmin = read[i];
        if (read[i] > rmax) rmax = read[i];
    }

    if ((int)rmax - (int)rmin < 25) {
        q4_ocr_gray_crop_t *c = (q4_ocr_gray_crop_t *)calloc(1u, sizeof(*c));
        if (!c) { free(read); return Q4_OCR_ERR_OOM; }
        c[0].gray = read; c[0].w = w; c[0].h = h;
        c[0].box = (q4_ocr_box_t){ 0.0f, 0.0f, (float)w, (float)h };
        *out_crops   = c;
        *out_n_crops = 1u;
        return Q4_OCR_OK;
    }

    uint8_t *ink     = (uint8_t *)malloc(n);
    uint8_t *raw_lse = (uint8_t *)malloc(n);
    uint8_t *soft    = (uint8_t *)malloc(n);
    if (!ink || !raw_lse || !soft) {
        free(read); free(ink); free(raw_lse); free(soft);
        return Q4_OCR_ERR_OOM;
    }

    /* Do NOT use median3x3_u8 here (#107): median3x3 erases 1-2 px Arabic nuqat
     * (such as descending ي dots when h >= 36) before computing vertical ink bounds.
     * Compute ink directly from gentle-normalized `read` (matching full-page mode). */
    const uint8_t *ink_src = read;
    const float otsu = (float)otsu_threshold_u8(ink_src, n);
    const float lo = (float)rmin;
    const float hi = percentile_u8(ink_src, n, 99.0f);
    const float strict = fminf(otsu, lo + 0.5f * (hi - lo));
    const float loose  = fminf(otsu, lo + 0.8f * (hi - lo));

    for (size_t i = 0u; i < n; i++) {
        ink[i]     = ((float)ink_src[i] <= strict) ? 1u : 0u;
        raw_lse[i] = ((float)ink_src[i] <= loose)  ? 1u : 0u;
    }
    /* Connect thin strokes & anti-aliased fringes without erasing isolated 1-2 px dots */
    ccl_filter(raw_lse, ink, w, h, false, soft);
    free(raw_lse);

    y_band_t *bands = NULL;
    uint32_t nb = find_text_bands(ink, w, h, &bands);

    /* Optional finder_rows override when split && finder_boxes provided */
    if (split && finder_boxes && n_finder_boxes > 0u) {
        /* Compute _ink_in(finder_boxes, ink) */
        uint8_t *inside = (uint8_t *)calloc(n, 1u);
        size_t tot_ink = 0u, in_ink = 0u;
        if (inside) {
            for (uint32_t b = 0u; b < n_finder_boxes; b++) {
                int32_t y0 = (int32_t)fmaxf(0.0f, finder_boxes[b].y0);
                int32_t y1 = (int32_t)ceilf(finder_boxes[b].y1);
                int32_t x0 = (int32_t)fmaxf(0.0f, finder_boxes[b].x0);
                int32_t x1 = (int32_t)ceilf(finder_boxes[b].x1);
                if (y0 < 0) y0 = 0;
                if (y0 > (int32_t)h) y0 = (int32_t)h;
                if (y1 < 0) y1 = 0;
                if (y1 > (int32_t)h) y1 = (int32_t)h;
                if (x0 < 0) x0 = 0;
                if (x0 > (int32_t)w) x0 = (int32_t)w;
                if (x1 < 0) x1 = 0;
                if (x1 > (int32_t)w) x1 = (int32_t)w;
                for (int32_t y = y0; y < y1; y++) {
                    for (int32_t x = x0; x < x1; x++) inside[(size_t)y * w + (size_t)x] = 1u;
                }
            }
            for (size_t i = 0u; i < n; i++) {
                if (ink[i]) { tot_ink++; if (inside[i]) in_ink++; }
            }
            free(inside);
        }
        const float ink_ratio = tot_ink ? ((float)in_ink / (float)tot_ink) : 0.0f;
        if (tot_ink > 0u && ink_ratio >= 0.6f) {
            /* Merge vertically overlapping finder boxes into rows */
            y_band_t *frows = (y_band_t *)malloc((size_t)n_finder_boxes * sizeof(y_band_t));
            uint32_t *ord   = (uint32_t *)malloc((size_t)n_finder_boxes * sizeof(uint32_t));
            if (frows && ord) {
                for (uint32_t i = 0u; i < n_finder_boxes; i++) ord[i] = i;
                for (uint32_t i = 1u; i < n_finder_boxes; i++) {
                    uint32_t key = ord[i];
                    float kh = finder_boxes[key].y1 - finder_boxes[key].y0;
                    uint32_t j = i;
                    while (j > 0u && (finder_boxes[ord[j - 1u]].y1 - finder_boxes[ord[j - 1u]].y0) < kh) {
                        ord[j] = ord[j - 1u]; j--;
                    }
                    ord[j] = key;
                }
                float *ry0 = (float *)malloc((size_t)n_finder_boxes * sizeof(float));
                float *ry1 = (float *)malloc((size_t)n_finder_boxes * sizeof(float));
                uint32_t nfr = 0u;
                if (ry0 && ry1) {
                    for (uint32_t i = 0u; i < n_finder_boxes; i++) {
                        const q4_ocr_box_t bx = finder_boxes[ord[i]];
                        bool merged = false;
                        for (uint32_t r = 0u; r < nfr; r++) {
                            float ov = fminf(ry1[r], bx.y1) - fmaxf(ry0[r], bx.y0);
                            float mh = fminf(ry1[r] - ry0[r], bx.y1 - bx.y0);
                            if (ov >= 0.5f * mh) {
                                if (bx.y0 < ry0[r]) ry0[r] = bx.y0;
                                if (bx.y1 > ry1[r]) ry1[r] = bx.y1;
                                merged = true;
                                break;
                            }
                        }
                        if (!merged) { ry0[nfr] = bx.y0; ry1[nfr] = bx.y1; nfr++; }
                    }
                    if (nfr > nb) {
                        uint32_t nf_out = 0u;
                        for (uint32_t r = 0u; r < nfr; r++) {
                            int32_t t = (int32_t)fmaxf(0.0f, ry0[r] - 0.2f * (ry1[r] - ry0[r]));
                            int32_t b = (int32_t)fminf((float)h, ceilf(ry1[r] + 0.2f * (ry1[r] - ry0[r])));
                            if (t < 0) t = 0;
                            if (t > (int32_t)h) t = (int32_t)h;
                            if (b < 0) b = 0;
                            if (b > (int32_t)h) b = (int32_t)h;
                            int32_t first = -1, last = -1;
                            for (int32_t y = t; y < b; y++) {
                                bool any = false;
                                for (uint32_t x = 0u; x < w; x++) if (ink[(size_t)y * w + x]) { any = true; break; }
                                if (any) { if (first < 0) first = y; last = y; }
                            }
                            if (first >= 0) {
                                frows[nf_out].top = first;
                                frows[nf_out].bot = last + 1;
                                nf_out++;
                            }
                        }
                        if (nf_out > nb) {
                            qsort(frows, nf_out, sizeof(y_band_t), cmp_y_band);
                            free(bands);
                            bands = frows;
                            frows = NULL;
                            nb    = nf_out;
                        }
                    }
                }
                free(ry0); free(ry1);
            }
            free(frows); free(ord);
        }
    }

    if (nb == 0u) {
        free(ink); free(soft); free(bands);
        q4_ocr_gray_crop_t *c = (q4_ocr_gray_crop_t *)calloc(1u, sizeof(*c));
        if (!c) { free(read); return Q4_OCR_ERR_OOM; }
        c[0].gray = read; c[0].w = w; c[0].h = h;
        c[0].box = (q4_ocr_box_t){ 0.0f, 0.0f, (float)w, (float)h };
        *out_crops = c; *out_n_crops = 1u;
        return Q4_OCR_OK;
    }

    if (!split && nb > 1u) {
        uint32_t best = 0u;
        for (uint32_t i = 1u; i < nb; i++) {
            if ((bands[i].bot - bands[i].top) > (bands[best].bot - bands[best].top)) best = i;
        }
        bands[0] = bands[best];
        nb = 1u;
    }

    q4_ocr_gray_crop_t *crops = (q4_ocr_gray_crop_t *)calloc((size_t)nb, sizeof(q4_ocr_gray_crop_t));
    if (!crops) { free(read); free(ink); free(soft); free(bands); return Q4_OCR_ERR_OOM; }
    uint32_t nc = 0u;

    for (uint32_t i = 0u; i < nb; i++) {
        const int32_t top = bands[i].top, bot = bands[i].bot;
        if (top < 0 || bot <= top || bot > (int32_t)h) continue;
        int32_t c_left = -1, c_right = -1;
        for (uint32_t x = 0u; x < w; x++) {
            for (int32_t y = top; y < bot; y++) {
                if (ink[(size_t)y * w + x]) {
                    if (c_left < 0) c_left = (int32_t)x;
                    c_right = (int32_t)x + 1;
                    break;
                }
            }
        }
        if (c_left < 0) continue;

        int32_t th   = bot - top;
        int32_t up   = (i > 0u) ? ((bands[i - 1u].bot + top) / 2) : 0;
        int32_t down = (i + 1u < nb) ? ((bot + bands[i + 1u].top) / 2) : (int32_t)h;
        int32_t grow = (int32_t)lrintf(0.35f * (float)th);
        if (grow < 1) grow = 1;
        int32_t left = c_left, right = c_right;
        const float need = fmaxf(1.0f, 0.003f * (float)(right - left));
        int32_t t = top, b = bot;

        while (t > up && t > top - grow) {
            uint32_t s = 0u;
            for (int32_t x = left; x < right; x++) s += soft[(size_t)(t - 1) * w + (size_t)x];
            if ((float)s < need) break;
            t--;
        }
        while (b < down && b < bot + grow) {
            uint32_t s = 0u;
            for (int32_t x = left; x < right; x++) s += soft[(size_t)b * w + (size_t)x];
            if ((float)s < need) break;
            b++;
        }
        while (left > 0 && left > c_left - grow) {
            bool any = false;
            for (int32_t y = t; y < b; y++) if (soft[(size_t)y * w + (size_t)(left - 1)]) { any = true; break; }
            if (!any) break;
            left--;
        }
        while (right < (int32_t)w && right < c_right + grow) {
            bool any = false;
            for (int32_t y = t; y < b; y++) if (soft[(size_t)y * w + (size_t)right]) { any = true; break; }
            if (!any) break;
            right++;
        }

        /* Preserve detached Arabic nuqat (e.g. descending ي dots) & upper tashkeel
         * across vertical white gaps up to 0.65 * th without crossing neighbor line midpoints (#107). */
        {
            int32_t dot_reach = (int32_t)lrintf(0.65f * (float)th);
            if (dot_reach < 8) dot_reach = 8;
            const int32_t scan_x0 = (left > th / 2) ? (left - th / 2) : 0;
            const int32_t scan_x1 = (right + th / 2 < (int32_t)w) ? (right + th / 2) : (int32_t)w;
            const int32_t scan_up = (top - dot_reach > up) ? (top - dot_reach) : up;
            const int32_t scan_dn = (bot + dot_reach < down) ? (bot + dot_reach) : down;
            for (int32_t y = t - 1; y >= scan_up; y--) {
                bool any = false;
                const uint8_t *ir = ink + (size_t)y * w;
                for (int32_t x = scan_x0; x < scan_x1; x++) {
                    if (ir[x]) { any = true; break; }
                }
                if (any) t = y;
            }
            for (int32_t y = b; y < scan_dn; y++) {
                bool any = false;
                const uint8_t *ir = ink + (size_t)y * w;
                for (int32_t x = scan_x0; x < scan_x1; x++) {
                    if (ir[x]) { any = true; break; }
                }
                if (any) b = y + 1;
            }
            /* Also keep any detached left/right glyph fragments within [t, b) */
            for (int32_t x = left - 1; x >= scan_x0; x--) {
                bool any = false;
                for (int32_t y = t; y < b; y++) {
                    if (ink[(size_t)y * w + (size_t)x]) { any = true; break; }
                }
                if (any) left = x;
            }
            for (int32_t x = right; x < scan_x1; x++) {
                bool any = false;
                for (int32_t y = t; y < b; y++) {
                    if (ink[(size_t)y * w + (size_t)x]) { any = true; break; }
                }
                if (any) right = x + 1;
            }
        }

        th = b - t;
        int32_t pv = (int32_t)lrintf(0.2f * (float)th); if (pv < 2) pv = 2;
        int32_t ph = (int32_t)lrintf(0.4f * (float)th); if (ph < 2) ph = 2;
        const int32_t y0_w = t - pv, y1_w = b + pv;
        const int32_t x0_w = left - ph, x1_w = right + ph;
        const int32_t y0 = (y0_w > up) ? y0_w : up;
        const int32_t y1 = (y1_w < down) ? y1_w : down;
        const int32_t x0 = (x0_w > 0) ? x0_w : 0;
        const int32_t x1 = (x1_w < (int32_t)w) ? x1_w : (int32_t)w;
        if (y1 <= y0 || x1 <= x0) continue;

        const uint32_t cw = (uint32_t)(x1 - x0);
        const uint32_t ch = (uint32_t)(y1 - y0);
        const uint32_t pad_t = (i == 0u && y0 > y0_w) ? (uint32_t)(y0 - y0_w) : 0u;
        const uint32_t pad_b = (i + 1u == nb && y1_w > y1) ? (uint32_t)(y1_w - y1) : 0u;
        const uint32_t pad_l = (x0 > x0_w) ? (uint32_t)(x0 - x0_w) : 0u;
        const uint32_t pad_r = (x1_w > x1) ? (uint32_t)(x1_w - x1) : 0u;

        const uint32_t fw = cw + pad_l + pad_r;
        const uint32_t fh = ch + pad_t + pad_b;
        uint8_t *buf = (uint8_t *)malloc((size_t)fw * fh);
        if (!buf) continue;

        uint8_t paper = 255u;
        if (pad_t || pad_b || pad_l || pad_r) {
            uint8_t *tmp = (uint8_t *)malloc((size_t)cw * ch);
            if (tmp) {
                for (uint32_t yy = 0u; yy < ch; yy++) {
                    memcpy(tmp + (size_t)yy * cw, read + (size_t)(y0 + (int32_t)yy) * w + (size_t)x0, cw);
                }
                paper = (uint8_t)percentile_u8(tmp, (size_t)cw * ch, 90.0f);
                free(tmp);
            }
            memset(buf, paper, (size_t)fw * fh);
        }
        for (uint32_t yy = 0u; yy < ch; yy++) {
            memcpy(buf + (size_t)(pad_t + yy) * fw + pad_l,
                   read + (size_t)(y0 + (int32_t)yy) * w + (size_t)x0, cw);
        }
        crops[nc].gray = buf;
        crops[nc].w    = fw;
        crops[nc].h    = fh;
        crops[nc].box  = (q4_ocr_box_t){ (float)x0, (float)y0, (float)x1, (float)y1 };
        nc++;
    }

    free(ink); free(soft); free(bands);
    if (nc == 0u) {
        crops[0].gray = read; crops[0].w = w; crops[0].h = h;
        crops[0].box  = (q4_ocr_box_t){ 0.0f, 0.0f, (float)w, (float)h };
        nc = 1u;
    } else {
        free(read);
    }
    *out_crops   = crops;
    *out_n_crops = nc;
    return Q4_OCR_OK;
}

void q4_ocr_free_gray_crops(q4_ocr_gray_crop_t *crops, uint32_t n_crops) {
    if (!crops) return;
    for (uint32_t i = 0u; i < n_crops; i++) free(crops[i].gray);
    free(crops);
}

/* =========================================================================
 * 4. waraqa#37 Zero-Binarization Scan Border Cleaner, Nuqat-Preserving
 *    Despeckle, Bulaq Double-Rule Border Frame Splitter & waraqa#31 Split
 * ========================================================================= */

static uint8_t interior_paper_p90(const uint8_t *gray, uint32_t w, uint32_t h) {
    uint64_t hist[256];
    memset(hist, 0, sizeof(hist));
    const uint32_t x0 = w / 8u, x1 = w - w / 8u;
    const uint32_t y0 = h / 8u, y1 = h - h / 8u;
    uint64_t total = 0ULL;
    for (uint32_t y = y0; y < y1; y++) {
        const uint8_t *row = gray + (size_t)y * w;
        for (uint32_t x = x0; x < x1; x++) {
            hist[row[x]]++;
            total++;
        }
    }
    if (total == 0ULL) return 255u;
    const uint64_t target = (total * 90ULL) / 100ULL;
    uint64_t acc = 0ULL;
    for (int v = 0; v < 256; v++) {
        acc += hist[v];
        if (acc >= target) return (uint8_t)v;
    }
    return 255u;
}

int q4_ocr_clean_scan_borders(const uint8_t *gray, uint32_t w, uint32_t h,
                              uint8_t *out_gray) {
    if (!gray || !out_gray || w == 0u || h == 0u) return Q4_OCR_ERR_ARG;
    const size_t n = (size_t)w * h;
    if (out_gray != gray) memcpy(out_gray, gray, n);
    if (w < 32u || h < 32u) return Q4_OCR_OK;

    const uint8_t paper = interior_paper_p90(out_gray, w, h);
    if (paper < 130u) return Q4_OCR_OK; /* dark-mode page: do not treat borders as scan shadows */
    const uint8_t dark_thr = (uint8_t)(((int)paper - 45 < 165) ? ((int)paper - 45) : 165);
    if (dark_thr < 20u) return Q4_OCR_OK;

    uint32_t max_bx = (w * 18u) / 100u;
    uint32_t max_by = (h * 18u) / 100u;
    if (max_bx > 120u) max_bx = 120u;
    if (max_by > 120u) max_by = 120u;
    if (max_bx < 4u) max_bx = 4u;
    if (max_by < 4u) max_by = 4u;

    /* Stage 1: Edge-connected dark border & gutter-shadow flood-fill strictly within
     * outer 18% margin band. Runs BEFORE strip erasure so curved/wedge gutter shadows
     * attached to a dark photocopy border stay connected to the page perimeter! */
    uint32_t perim_dark = 0u;
    for (uint32_t x = 0u; x < w; x++) {
        if (out_gray[x] <= dark_thr) perim_dark++;
        if (out_gray[(size_t)(h - 1u) * w + x] <= dark_thr) perim_dark++;
    }
    for (uint32_t y = 1u; y + 1u < h; y++) {
        if (out_gray[(size_t)y * w] <= dark_thr) perim_dark++;
        if (out_gray[(size_t)y * w + (w - 1u)] <= dark_thr) perim_dark++;
    }
    if (perim_dark >= 8u) {
        uint8_t  *vis = (uint8_t *)calloc(n, 1u);
        uint32_t *q   = (uint32_t *)malloc(n * sizeof(uint32_t));
        if (!vis || !q) {
            free(vis); free(q);
            return Q4_OCR_ERR_OOM;
        }

        const uint32_t min_dim  = (w < h) ? w : h;
        const size_t   min_area = (min_dim / 3u > 32u) ? (size_t)(min_dim / 3u) : 32u;
        const uint32_t min_edge = (min_dim / 8u > 12u) ? (min_dim / 8u) : 12u;
        static const int dx[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
        static const int dy[8] = { -1,-1,-1,  0, 0,  1, 1, 1 };

        for (uint32_t side = 0u; side < 4u; side++) {
            const uint32_t lim = (side < 2u) ? w : h;
            for (uint32_t k = 0u; k < lim; k++) {
                uint32_t sx = 0u, sy = 0u;
                if (side == 0u)      { sx = k; sy = 0u; }
                else if (side == 1u) { sx = k; sy = h - 1u; }
                else if (side == 2u) { sx = 0u; sy = k; }
                else                 { sx = w - 1u; sy = k; }
                const size_t si = (size_t)sy * w + sx;
                if (vis[si] || out_gray[si] > dark_thr) continue;

                size_t head = 0u, tail = 0u;
                uint32_t edge_cnt = 0u;
                q[tail++] = (uint32_t)si;
                vis[si]   = 1u;
                while (head < tail) {
                    const uint32_t cur = q[head++];
                    const uint32_t cy  = cur / w, cx = cur % w;
                    if (cx == 0u || cy == 0u || cx + 1u == w || cy + 1u == h) edge_cnt++;
                    for (int d = 0; d < 8; d++) {
                        const int nx = (int)cx + dx[d];
                        const int ny = (int)cy + dy[d];
                        if (nx < 0 || ny < 0 || nx >= (int)w || ny >= (int)h) continue;
                        const bool in_band = ((uint32_t)nx < max_bx || (uint32_t)nx >= w - max_bx ||
                                              (uint32_t)ny < max_by || (uint32_t)ny >= h - max_by);
                        if (!in_band) continue;
                        const size_t ni = (size_t)ny * w + (size_t)nx;
                        if (!vis[ni] && out_gray[ni] <= dark_thr) {
                            vis[ni]   = 1u;
                            q[tail++] = (uint32_t)ni;
                        }
                    }
                }
                if (tail >= min_area || edge_cnt >= min_edge) {
                    for (size_t t = 0u; t < tail; t++) out_gray[q[t]] = paper;
                }
            }
        }
        free(vis);
        free(q);
    }

    /* Stage 2: Inward edge-strip scan on all 4 sides for any remaining dotted/noisy dark margins */
    uint32_t strip_top = 0u, strip_bot = 0u, strip_left = 0u, strip_right = 0u;
    for (uint32_t y = 0u; y < max_by; y++) {
        const uint8_t *r = out_gray + (size_t)y * w;
        uint32_t dk = 0u;
        uint64_t sum = 0ULL;
        for (uint32_t x = 0u; x < w; x++) {
            if (r[x] <= dark_thr) dk++;
            sum += r[x];
        }
        if (dk * 100u >= w * 55u || (dk * 100u >= w * 35u && sum < (uint64_t)w * (uint64_t)(paper - 50u))) {
            strip_top = y + 1u;
        } else {
            break;
        }
    }
    for (uint32_t d = 0u; d < max_by; d++) {
        const uint32_t y = h - 1u - d;
        const uint8_t *r = out_gray + (size_t)y * w;
        uint32_t dk = 0u;
        uint64_t sum = 0ULL;
        for (uint32_t x = 0u; x < w; x++) {
            if (r[x] <= dark_thr) dk++;
            sum += r[x];
        }
        if (dk * 100u >= w * 55u || (dk * 100u >= w * 35u && sum < (uint64_t)w * (uint64_t)(paper - 50u))) {
            strip_bot = d + 1u;
        } else {
            break;
        }
    }
    for (uint32_t x = 0u; x < max_bx; x++) {
        uint32_t dk = 0u;
        uint64_t sum = 0ULL;
        for (uint32_t y = 0u; y < h; y++) {
            const uint8_t v = out_gray[(size_t)y * w + x];
            if (v <= dark_thr) dk++;
            sum += v;
        }
        if (dk * 100u >= h * 55u || (dk * 100u >= h * 35u && sum < (uint64_t)h * (uint64_t)(paper - 50u))) {
            strip_left = x + 1u;
        } else {
            break;
        }
    }
    for (uint32_t d = 0u; d < max_bx; d++) {
        const uint32_t x = w - 1u - d;
        uint32_t dk = 0u;
        uint64_t sum = 0ULL;
        for (uint32_t y = 0u; y < h; y++) {
            const uint8_t v = out_gray[(size_t)y * w + x];
            if (v <= dark_thr) dk++;
            sum += v;
        }
        if (dk * 100u >= h * 55u || (dk * 100u >= h * 35u && sum < (uint64_t)h * (uint64_t)(paper - 50u))) {
            strip_right = d + 1u;
        } else {
            break;
        }
    }

    if (strip_top > 0u) {
        for (uint32_t y = 0u; y < strip_top; y++) memset(out_gray + (size_t)y * w, paper, w);
        if (strip_top < h) {
            uint8_t *r = out_gray + (size_t)strip_top * w;
            for (uint32_t x = 0u; x < w; x++) if (r[x] <= dark_thr + 20u) r[x] = paper;
        }
    }
    if (strip_bot > 0u) {
        for (uint32_t d = 0u; d < strip_bot; d++) memset(out_gray + (size_t)(h - 1u - d) * w, paper, w);
        if (strip_bot < h) {
            uint8_t *r = out_gray + (size_t)(h - 1u - strip_bot) * w;
            for (uint32_t x = 0u; x < w; x++) if (r[x] <= dark_thr + 20u) r[x] = paper;
        }
    }
    if (strip_left > 0u) {
        for (uint32_t y = 0u; y < h; y++) {
            uint8_t *r = out_gray + (size_t)y * w;
            memset(r, paper, strip_left);
            if (strip_left < w && r[strip_left] <= dark_thr + 20u) r[strip_left] = paper;
        }
    }
    if (strip_right > 0u) {
        for (uint32_t y = 0u; y < h; y++) {
            uint8_t *r = out_gray + (size_t)y * w;
            memset(r + (w - strip_right), paper, strip_right);
            if (strip_right < w && r[w - 1u - strip_right] <= dark_thr + 20u) {
                r[w - 1u - strip_right] = paper;
            }
        }
    }
    return Q4_OCR_OK;
}

typedef struct speck_cand {
    uint32_t comp_id;
    uint32_t x0, y0, x1, y1;
    uint32_t area;
    uint32_t pix[4];
} speck_cand_t;

int q4_ocr_despeckle_preserve_nuqat(const uint8_t *gray, uint32_t w, uint32_t h,
                                    uint8_t *out_gray) {
    if (!gray || !out_gray || w == 0u || h == 0u) return Q4_OCR_ERR_ARG;
    const size_t n = (size_t)w * h;
    if (out_gray != gray) memcpy(out_gray, gray, n);
    if (w < 16u || h < 16u) return Q4_OCR_OK;

    const uint8_t paper = interior_paper_p90(out_gray, w, h);
    if (paper < 120u) return Q4_OCR_OK;
    const uint8_t otsu = otsu_threshold_u8(out_gray, n);
    const uint8_t p_thr = (paper > 40u) ? (uint8_t)(paper - 40u) : 0u;
    const uint8_t thr   = (otsu < p_thr) ? otsu : p_thr;
    if (thr < 10u || (int)paper - (int)thr < 25) return Q4_OCR_OK;

    uint32_t *cid      = (uint32_t *)calloc(n, sizeof(uint32_t));
    uint8_t  *body_map = (uint8_t *)calloc(n, 1u);
    uint32_t *q        = (uint32_t *)malloc(n * sizeof(uint32_t));
    if (!cid || !body_map || !q) {
        free(cid); free(body_map); free(q);
        return Q4_OCR_ERR_OOM;
    }

    uint32_t speck_cap = 64u, n_specks = 0u;
    speck_cand_t *specks = (speck_cand_t *)malloc((size_t)speck_cap * sizeof(speck_cand_t));
    uint32_t body_h_cap = 64u, n_body_h = 0u;
    uint32_t *body_hs = (uint32_t *)malloc((size_t)body_h_cap * sizeof(uint32_t));
    if (!specks || !body_hs) {
        free(specks); free(body_hs); free(cid); free(body_map); free(q);
        return Q4_OCR_ERR_OOM;
    }

    static const int dx[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
    static const int dy[8] = { -1,-1,-1,  0, 0,  1, 1, 1 };
    uint32_t cur_id = 0u;

    for (size_t i = 0u; i < n; i++) {
        if (cid[i] != 0u || out_gray[i] > thr) continue;
        cur_id++;
        size_t head = 0u, tail = 0u;
        q[tail++] = (uint32_t)i;
        cid[i]    = cur_id;
        uint32_t x0 = (uint32_t)(i % w), x1 = x0;
        uint32_t y0 = (uint32_t)(i / w), y1 = y0;

        while (head < tail) {
            const uint32_t cur = q[head++];
            const uint32_t cy  = cur / w, cx = cur % w;
            if (cx < x0) x0 = cx;
            if (cx > x1) x1 = cx;
            if (cy < y0) y0 = cy;
            if (cy > y1) y1 = cy;
            for (int d = 0; d < 8; d++) {
                const int nx = (int)cx + dx[d];
                const int ny = (int)cy + dy[d];
                if (nx < 0 || ny < 0 || nx >= (int)w || ny >= (int)h) continue;
                const size_t ni = (size_t)ny * w + (size_t)nx;
                if (cid[ni] == 0u && out_gray[ni] <= thr) {
                    cid[ni]   = cur_id;
                    q[tail++] = (uint32_t)ni;
                }
            }
        }

        const uint32_t bw = x1 - x0 + 1u;
        const uint32_t bh = y1 - y0 + 1u;
        if (tail >= 12u || bw >= 5u || bh >= 5u) {
            for (size_t k = 0u; k < tail; k++) body_map[q[k]] = 1u;
            if (bh >= 6u && bh <= 120u) {
                if (n_body_h == body_h_cap) {
                    body_h_cap *= 2u;
                    uint32_t *nbh = (uint32_t *)realloc(body_hs, (size_t)body_h_cap * sizeof(uint32_t));
                    if (nbh) body_hs = nbh;
                }
                if (n_body_h < body_h_cap) body_hs[n_body_h++] = bh;
            }
        } else if (tail <= 3u && bw <= 2u && bh <= 2u) {
            if (n_specks == speck_cap) {
                speck_cap *= 2u;
                speck_cand_t *nsp = (speck_cand_t *)realloc(specks, (size_t)speck_cap * sizeof(speck_cand_t));
                if (!nsp) {
                    free(specks); free(body_hs); free(cid); free(body_map); free(q);
                    return Q4_OCR_ERR_OOM;
                }
                specks = nsp;
            }
            speck_cand_t *sc = &specks[n_specks++];
            sc->comp_id = cur_id;
            sc->x0 = x0; sc->y0 = y0; sc->x1 = x1; sc->y1 = y1;
            sc->area = (uint32_t)tail;
            for (uint32_t k = 0u; k < sc->area; k++) sc->pix[k] = q[k];
        }
    }

    uint32_t med_h = 24u;
    if (n_body_h > 0u) {
        for (uint32_t i = 1u; i < n_body_h; i++) {
            uint32_t key = body_hs[i];
            uint32_t j = i;
            while (j > 0u && body_hs[j - 1u] > key) { body_hs[j] = body_hs[j - 1u]; j--; }
            body_hs[j] = key;
        }
        med_h = body_hs[n_body_h / 2u];
        if (med_h < 12u) med_h = 12u;
        if (med_h > 80u) med_h = 80u;
    }

    const uint32_t body_rx = (med_h / 2u > 10u) ? (med_h / 2u) : 10u;
    const uint32_t body_ry = ((med_h * 85u) / 100u > 16u) ? ((med_h * 85u) / 100u) : 16u;
    const uint32_t dot_r   = ((med_h * 40u) / 100u > 10u) ? ((med_h * 40u) / 100u) : 10u;

    for (uint32_t s = 0u; s < n_specks; s++) {
        const speck_cand_t *sc = &specks[s];
        bool preserve = false;

        /* 1. Strict Nuqat / Tashkeel proximity guard near any Arabic letter body */
        const uint32_t bx0 = (sc->x0 > body_rx) ? (sc->x0 - body_rx) : 0u;
        const uint32_t bx1 = (sc->x1 + body_rx < w) ? (sc->x1 + body_rx) : (w - 1u);
        const uint32_t by0 = (sc->y0 > body_ry) ? (sc->y0 - body_ry) : 0u;
        const uint32_t by1 = (sc->y1 + body_ry < h) ? (sc->y1 + body_ry) : (h - 1u);
        for (uint32_t y = by0; y <= by1 && !preserve; y++) {
            const uint8_t *bm = body_map + (size_t)y * w;
            for (uint32_t x = bx0; x <= bx1; x++) {
                if (bm[x]) { preserve = true; break; }
            }
        }

        /* 2. Strict 2-dot / 3-dot Arabic nuqat cluster guard */
        if (!preserve) {
            const uint32_t nx0 = (sc->x0 > dot_r) ? (sc->x0 - dot_r) : 0u;
            const uint32_t nx1 = (sc->x1 + dot_r < w) ? (sc->x1 + dot_r) : (w - 1u);
            const uint32_t ny0 = (sc->y0 > dot_r) ? (sc->y0 - dot_r) : 0u;
            const uint32_t ny1 = (sc->y1 + dot_r < h) ? (sc->y1 + dot_r) : (h - 1u);
            for (uint32_t y = ny0; y <= ny1 && !preserve; y++) {
                const uint32_t *cr = cid + (size_t)y * w;
                for (uint32_t x = nx0; x <= nx1; x++) {
                    if (cr[x] != 0u && cr[x] != sc->comp_id) { preserve = true; break; }
                }
            }
        }

        if (preserve) continue;

        /* Truly isolated 1..3 px dust speck -> fill smoothly from surrounding paper */
        for (uint32_t k = 0u; k < sc->area; k++) {
            const uint32_t idx = sc->pix[k];
            const uint32_t cy  = idx / w, cx = idx % w;
            uint8_t nbv[8];
            uint32_t ncnt = 0u;
            for (int d = 0; d < 8; d++) {
                const int nx = (int)cx + dx[d];
                const int ny = (int)cy + dy[d];
                if (nx < 0 || ny < 0 || nx >= (int)w || ny >= (int)h) continue;
                const size_t ni = (size_t)ny * w + (size_t)nx;
                if (cid[ni] == 0u) nbv[ncnt++] = out_gray[ni];
            }
            if (ncnt == 0u) {
                out_gray[idx] = paper;
            } else {
                for (uint32_t a = 1u; a < ncnt; a++) {
                    uint8_t kv = nbv[a];
                    uint32_t b = a;
                    while (b > 0u && nbv[b - 1u] > kv) { nbv[b] = nbv[b - 1u]; b--; }
                    nbv[b] = kv;
                }
                out_gray[idx] = nbv[ncnt / 2u];
            }
        }
    }

    free(specks);
    free(body_hs);
    free(cid);
    free(body_map);
    free(q);
    return Q4_OCR_OK;
}

typedef struct rule_band {
    uint32_t pos0;
    uint32_t pos1;
    uint32_t span0;
    uint32_t span1;
} rule_band_t;

static uint32_t find_horiz_rules(const uint8_t *gray, uint32_t w, uint32_t y_lo, uint32_t y_hi,
                                 uint8_t thr, uint32_t min_span, uint32_t max_thick,
                                 rule_band_t *out, uint32_t max_out) {
    uint32_t nr = 0u;
    bool in_band = false;
    rule_band_t cur = { 0u, 0u, 0u, 0u };
    for (uint32_t y = y_lo; y < y_hi; y++) {
        const uint8_t *row = gray + (size_t)y * w;
        uint32_t best_len = 0u, best_s = 0u, best_e = 0u;
        uint32_t run_s = 0u, run_e = 0u, gap = 0u;
        bool active = false;
        for (uint32_t x = 0u; x < w; x++) {
            if (row[x] <= thr) {
                if (!active) { active = true; run_s = x; }
                run_e = x + 1u;
                gap = 0u;
            } else if (active) {
                gap++;
                if (gap > 3u) {
                    if (run_e - run_s > best_len) {
                        best_len = run_e - run_s; best_s = run_s; best_e = run_e;
                    }
                    active = false;
                }
            }
        }
        if (active && run_e - run_s > best_len) {
            best_len = run_e - run_s; best_s = run_s; best_e = run_e;
        }
        const bool is_rule = (best_len >= min_span);
        if (is_rule) {
            if (!in_band) {
                in_band = true;
                cur = (rule_band_t){ y, y + 1u, best_s, best_e };
            } else {
                cur.pos1 = y + 1u;
                if (best_s < cur.span0) cur.span0 = best_s;
                if (best_e > cur.span1) cur.span1 = best_e;
            }
        } else if (in_band) {
            if (cur.pos1 - cur.pos0 <= max_thick && nr < max_out) out[nr++] = cur;
            in_band = false;
        }
    }
    if (in_band && cur.pos1 - cur.pos0 <= max_thick && nr < max_out) out[nr++] = cur;
    return nr;
}

static uint32_t find_vert_rules(const uint8_t *gray, uint32_t w, uint32_t h,
                                uint32_t x_lo, uint32_t x_hi,
                                uint8_t thr, uint32_t min_span, uint32_t max_thick,
                                rule_band_t *out, uint32_t max_out) {
    uint32_t nr = 0u;
    bool in_band = false;
    rule_band_t cur = { 0u, 0u, 0u, 0u };
    for (uint32_t x = x_lo; x < x_hi; x++) {
        uint32_t best_len = 0u, best_s = 0u, best_e = 0u;
        uint32_t run_s = 0u, run_e = 0u, gap = 0u;
        bool active = false;
        for (uint32_t y = 0u; y < h; y++) {
            if (gray[(size_t)y * w + x] <= thr) {
                if (!active) { active = true; run_s = y; }
                run_e = y + 1u;
                gap = 0u;
            } else if (active) {
                gap++;
                if (gap > 3u) {
                    if (run_e - run_s > best_len) {
                        best_len = run_e - run_s; best_s = run_s; best_e = run_e;
                    }
                    active = false;
                }
            }
        }
        if (active && run_e - run_s > best_len) {
            best_len = run_e - run_s; best_s = run_s; best_e = run_e;
        }
        const bool is_rule = (best_len >= min_span);
        if (is_rule) {
            if (!in_band) {
                in_band = true;
                cur = (rule_band_t){ x, x + 1u, best_s, best_e };
            } else {
                cur.pos1 = x + 1u;
                if (best_s < cur.span0) cur.span0 = best_s;
                if (best_e > cur.span1) cur.span1 = best_e;
            }
        } else if (in_band) {
            if (cur.pos1 - cur.pos0 <= max_thick && nr < max_out) out[nr++] = cur;
            in_band = false;
        }
    }
    if (in_band && cur.pos1 - cur.pos0 <= max_thick && nr < max_out) out[nr++] = cur;
    return nr;
}

int q4_ocr_split_bulaq_frame(const uint8_t *gray, uint32_t w, uint32_t h,
                             q4_ocr_box_t *out_inner_box,
                             bool *out_has_frame,
                             uint8_t *out_cleaned_opt) {
    if (out_inner_box) *out_inner_box = (q4_ocr_box_t){ 0.0f, 0.0f, (float)w, (float)h };
    if (out_has_frame) *out_has_frame = false;
    if (!gray || w == 0u || h == 0u) return Q4_OCR_ERR_ARG;
    if (out_cleaned_opt && out_cleaned_opt != gray) {
        memcpy(out_cleaned_opt, gray, (size_t)w * h);
    }
    if (w < 80u || h < 80u) return Q4_OCR_OK;

    const uint8_t paper = interior_paper_p90(gray, w, h);
    if (paper < 120u) return Q4_OCR_OK;
    const uint8_t rule_thr = (uint8_t)(((int)paper - 35 < 185) ? ((int)paper - 35) : 185);
    const uint32_t min_dim = (w < h) ? w : h;
    const uint32_t max_thick = (min_dim / 35u > 10u) ? (min_dim / 35u) : 10u;

    const uint32_t y_band = (h * 28u) / 100u;
    const uint32_t x_band = (w * 28u) / 100u;
    rule_band_t top_r[8], bot_r[8], left_r[8], right_r[8];
    const uint32_t n_top   = find_horiz_rules(gray, w, 0u, y_band, rule_thr, (w * 50u) / 100u, max_thick, top_r, 8u);
    const uint32_t n_bot   = find_horiz_rules(gray, w, h - y_band, h, rule_thr, (w * 50u) / 100u, max_thick, bot_r, 8u);
    const uint32_t n_left  = find_vert_rules(gray, w, h, 0u, x_band, rule_thr, (h * 50u) / 100u, max_thick, left_r, 8u);
    const uint32_t n_right = find_vert_rules(gray, w, h, w - x_band, w, rule_thr, (h * 50u) / 100u, max_thick, right_r, 8u);

    if (n_top == 0u || n_bot == 0u || n_left == 0u || n_right == 0u) return Q4_OCR_OK;

    /* Validate closed rectangular frame geometry (supports single or double Bulaq rules) */
    const rule_band_t outer_top   = top_r[0];
    const rule_band_t inner_top   = top_r[n_top - 1u];
    const rule_band_t inner_bot   = bot_r[0];
    const rule_band_t outer_bot   = bot_r[n_bot - 1u];
    const rule_band_t outer_left  = left_r[0];
    const rule_band_t inner_left  = left_r[n_left - 1u];
    const rule_band_t inner_right = right_r[0];
    const rule_band_t outer_right = right_r[n_right - 1u];

    if (inner_right.pos0 <= inner_left.pos1 + 16u || inner_bot.pos0 <= inner_top.pos1 + 16u) {
        return Q4_OCR_OK;
    }
    const uint32_t iw = inner_right.pos0 - inner_left.pos1;
    const uint32_t ih = inner_bot.pos0 - inner_top.pos1;
    if (iw * 100u < w * 38u || ih * 100u < h * 38u) return Q4_OCR_OK;

    const int32_t tol_x = (int32_t)((w * 8u) / 100u + 4u);
    const int32_t tol_y = (int32_t)((h * 8u) / 100u + 4u);
    if (abs((int32_t)outer_top.span0 - (int32_t)outer_left.pos0) > tol_x ||
        abs((int32_t)outer_top.span1 - (int32_t)outer_right.pos1) > tol_x ||
        abs((int32_t)outer_left.span0 - (int32_t)outer_top.pos0) > tol_y ||
        abs((int32_t)outer_left.span1 - (int32_t)outer_bot.pos1) > tol_y) {
        return Q4_OCR_OK;
    }

    const uint32_t in_x0 = (inner_left.pos1 + 2u < inner_right.pos0) ? (inner_left.pos1 + 2u) : inner_left.pos1;
    const uint32_t in_y0 = (inner_top.pos1  + 2u < inner_bot.pos0)   ? (inner_top.pos1  + 2u) : inner_top.pos1;
    const uint32_t in_x1 = (inner_right.pos0 > in_x0 + 2u) ? (inner_right.pos0 - 2u) : inner_right.pos0;
    const uint32_t in_y1 = (inner_bot.pos0   > in_y0 + 2u) ? (inner_bot.pos0   - 2u) : inner_bot.pos0;

    if (out_has_frame) *out_has_frame = true;
    if (out_inner_box) {
        *out_inner_box = (q4_ocr_box_t){ (float)in_x0, (float)in_y0, (float)in_x1, (float)in_y1 };
    }

    if (out_cleaned_opt) {
        const uint8_t erase_thr = (uint8_t)(((int)rule_thr + 25 < 245) ? ((int)rule_thr + 25) : 245);
        const rule_band_t *hsets[2] = { top_r, bot_r };
        const uint32_t hcnts[2]     = { n_top, n_bot };
        for (int s = 0; s < 2; s++) {
            for (uint32_t i = 0u; i < hcnts[s]; i++) {
                const uint32_t y0 = (hsets[s][i].pos0 > 0u) ? (hsets[s][i].pos0 - 1u) : 0u;
                const uint32_t y1 = (hsets[s][i].pos1 + 1u <= h) ? (hsets[s][i].pos1 + 1u) : h;
                const uint32_t x0 = hsets[s][i].span0;
                const uint32_t x1 = (hsets[s][i].span1 <= w) ? hsets[s][i].span1 : w;
                for (uint32_t y = y0; y < y1; y++) {
                    uint8_t *r = out_cleaned_opt + (size_t)y * w;
                    for (uint32_t x = x0; x < x1; x++) {
                        if (r[x] <= erase_thr) r[x] = paper;
                    }
                }
            }
        }
        const rule_band_t *vsets[2] = { left_r, right_r };
        const uint32_t vcnts[2]     = { n_left, n_right };
        for (int s = 0; s < 2; s++) {
            for (uint32_t i = 0u; i < vcnts[s]; i++) {
                const uint32_t x0 = (vsets[s][i].pos0 > 0u) ? (vsets[s][i].pos0 - 1u) : 0u;
                const uint32_t x1 = (vsets[s][i].pos1 + 1u <= w) ? (vsets[s][i].pos1 + 1u) : w;
                const uint32_t y0 = vsets[s][i].span0;
                const uint32_t y1 = (vsets[s][i].span1 <= h) ? vsets[s][i].span1 : h;
                for (uint32_t y = y0; y < y1; y++) {
                    uint8_t *r = out_cleaned_opt + (size_t)y * w;
                    for (uint32_t x = x0; x < x1; x++) {
                        if (r[x] <= erase_thr) r[x] = paper;
                    }
                }
            }
        }
    }
    return Q4_OCR_OK;
}

int q4_ocr_try_split_box_midpoint(const uint8_t *gray, uint32_t w, uint32_t h,
                                  q4_ocr_box_t box, float ref_line_h,
                                  q4_ocr_box_t out_pair[2],
                                  bool *out_did_split) {
    if (out_did_split) *out_did_split = false;
    if (!gray || w == 0u || h == 0u || !out_pair || !out_did_split) return Q4_OCR_ERR_ARG;

    int32_t x0 = (int32_t)floorf(box.x0); if (x0 < 0) x0 = 0;
    int32_t y0 = (int32_t)floorf(box.y0); if (y0 < 0) y0 = 0;
    int32_t x1 = (int32_t)ceilf(box.x1);  if (x1 > (int32_t)w) x1 = (int32_t)w;
    int32_t y1 = (int32_t)ceilf(box.y1);  if (y1 > (int32_t)h) y1 = (int32_t)h;
    if (x1 <= x0 + 4 || y1 <= y0 + 16) return Q4_OCR_OK;

    const uint32_t cw = (uint32_t)(x1 - x0);
    const uint32_t ch = (uint32_t)(y1 - y0);
    const float min_half = (ref_line_h > 0.0f && 0.45f * ref_line_h > 8.0f) ? (0.45f * ref_line_h) : 8.0f;
    if ((float)ch < 2.0f * min_half) return Q4_OCR_OK;

    /* Estimate local paper p90 inside box */
    uint64_t hist[256];
    memset(hist, 0, sizeof(hist));
    for (uint32_t y = 0u; y < ch; y++) {
        const uint8_t *r = gray + (size_t)(y0 + (int32_t)y) * w + (size_t)x0;
        for (uint32_t x = 0u; x < cw; x++) hist[r[x]]++;
    }
    const uint64_t target = ((uint64_t)cw * (uint64_t)ch * 90ULL) / 100ULL;
    uint64_t acc = 0ULL;
    uint8_t paper = 255u;
    for (int v = 0; v < 256; v++) {
        acc += hist[v];
        if (acc >= target) { paper = (uint8_t)v; break; }
    }

    float *proj = (float *)malloc((size_t)ch * sizeof(float));
    float *sm   = (float *)malloc((size_t)ch * sizeof(float));
    if (!proj || !sm) { free(proj); free(sm); return Q4_OCR_ERR_OOM; }

    for (uint32_t y = 0u; y < ch; y++) {
        const uint8_t *r = gray + (size_t)(y0 + (int32_t)y) * w + (size_t)x0;
        double s = 0.0;
        for (uint32_t x = 0u; x < cw; x++) {
            if (r[x] < paper) s += (double)(paper - r[x]);
        }
        proj[y] = (float)(s / (double)cw);
    }
    for (uint32_t y = 0u; y < ch; y++) {
        const float p0 = proj[(y > 0u) ? (y - 1u) : 0u];
        const float p1 = proj[y];
        const float p2 = proj[(y + 1u < ch) ? (y + 1u) : (ch - 1u)];
        sm[y] = 0.25f * p0 + 0.5f * p1 + 0.25f * p2;
    }

    const uint32_t top_lo = (ch * 8u) / 100u;
    const uint32_t top_hi = (ch * 42u) / 100u;
    const uint32_t bot_lo = (ch * 58u) / 100u;
    const uint32_t bot_hi = (ch * 92u) / 100u;
    const uint32_t mid_lo = (ch * 34u) / 100u;
    const uint32_t mid_hi = (ch * 66u) / 100u;

    float peak_top = 0.0f, peak_bot = 0.0f;
    for (uint32_t y = top_lo; y < top_hi && y < ch; y++) if (sm[y] > peak_top) peak_top = sm[y];
    for (uint32_t y = bot_lo; y < bot_hi && y < ch; y++) if (sm[y] > peak_bot) peak_bot = sm[y];

    uint32_t best_y = ch / 2u;
    float best_v = 1e30f;
    for (uint32_t y = mid_lo; y <= mid_hi && y < ch; y++) {
        if (sm[y] < best_v) { best_v = sm[y]; best_y = y; }
    }
    free(proj);
    free(sm);

    const float min_peak = (peak_top < peak_bot) ? peak_top : peak_bot;
    if (min_peak >= 8.0f && best_v <= 0.42f * min_peak) {
        const float split_y = (float)y0 + (float)best_y + 0.5f;
        if (split_y - box.y0 >= min_half && box.y1 - split_y >= min_half) {
            out_pair[0] = (q4_ocr_box_t){ box.x0, box.y0, box.x1, split_y };
            out_pair[1] = (q4_ocr_box_t){ box.x0, split_y, box.x1, box.y1 };
            *out_did_split = true;
        }
    }
    return Q4_OCR_OK;
}

static int cmp_f32_img(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa < fb) ? -1 : ((fa > fb) ? 1 : 0);
}

int q4_ocr_split_dense_lines(const uint8_t *gray, uint32_t w, uint32_t h,
                             const q4_ocr_box_t *in_boxes, uint32_t n_in,
                             q4_ocr_box_t **out_boxes, uint32_t *out_n_out) {
    if (out_boxes) *out_boxes = NULL;
    if (out_n_out) *out_n_out = 0u;
    if (!gray || w == 0u || h == 0u || !out_boxes || !out_n_out) return Q4_OCR_ERR_ARG;
    if (n_in == 0u || !in_boxes) return Q4_OCR_OK;

    float *hs = (float *)malloc((size_t)n_in * sizeof(float));
    if (!hs) return Q4_OCR_ERR_OOM;
    for (uint32_t i = 0u; i < n_in; i++) {
        const float bh = in_boxes[i].y1 - in_boxes[i].y0;
        hs[i] = (bh > 1.0f) ? bh : 1.0f;
    }
    qsort(hs, n_in, sizeof(float), cmp_f32_img);
    const float med_h = (n_in & 1u) ? hs[n_in / 2u] : (0.5f * (hs[n_in / 2u - 1u] + hs[n_in / 2u]));
    free(hs);

    uint32_t cap = n_in * 2u + 8u;
    q4_ocr_box_t *res = (q4_ocr_box_t *)malloc((size_t)cap * sizeof(q4_ocr_box_t));
    if (!res) return Q4_OCR_ERR_OOM;
    uint32_t n_out = 0u;

    for (uint32_t i = 0u; i < n_in; i++) {
        q4_ocr_box_t stack[4];
        int depth[4];
        uint32_t sp = 0u;
        stack[sp] = in_boxes[i];
        depth[sp] = 0;
        sp++;

        while (sp > 0u) {
            sp--;
            const q4_ocr_box_t cur = stack[sp];
            const int d = depth[sp];
            const float bh = cur.y1 - cur.y0;
            const float bw = cur.x1 - cur.x0;
            bool did_split = false;
            q4_ocr_box_t pair[2];

            if (d < 2 && n_in >= 2u && bh >= 1.78f * med_h && bh >= 24.0f && bw >= 1.5f * med_h) {
                int rc = q4_ocr_try_split_box_midpoint(gray, w, h, cur, med_h, pair, &did_split);
                if (rc != Q4_OCR_OK) { free(res); return rc; }
            }
            if (did_split && sp + 2u <= 4u) {
                /* Push bottom first so top pops first */
                stack[sp] = pair[1]; depth[sp] = d + 1; sp++;
                stack[sp] = pair[0]; depth[sp] = d + 1; sp++;
            } else {
                if (n_out == cap) {
                    cap *= 2u;
                    q4_ocr_box_t *nr = (q4_ocr_box_t *)realloc(res, (size_t)cap * sizeof(q4_ocr_box_t));
                    if (!nr) { free(res); return Q4_OCR_ERR_OOM; }
                    res = nr;
                }
                res[n_out++] = cur;
            }
        }
    }

    *out_boxes = res;
    *out_n_out = n_out;
    return Q4_OCR_OK;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
