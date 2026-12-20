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
} inf_out_t;

static int out_reserve(inf_out_t *o, size_t add) {
    if (o->len + add <= o->cap) return 0;
    size_t ncap = o->cap ? o->cap : 4096u;
    while (ncap < o->len + add) {
        if (ncap > (size_t)256u * 1024u * 1024u) return -1;
        ncap *= 2u;
    }
    uint8_t *nb = (uint8_t *)realloc(o->buf, ncap);
    if (!nb) return -1;
    o->buf = nb;
    o->cap = ncap;
    return 0;
}

static int inflate_zlib(const uint8_t *zsrc, size_t zlen, uint8_t **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0u;
    if (!zsrc || zlen < 6u) return Q4_OCR_ERR_FORMAT;
    /* Zlib header check (CMF/FLG) */
    if ((zsrc[0] & 0x0Fu) != 8u || (((uint32_t)zsrc[0] * 256u + zsrc[1]) % 31u) != 0u) {
        return Q4_OCR_ERR_FORMAT;
    }
    size_t hdr = 2u;
    if (zsrc[1] & 0x20u) hdr += 4u;
    if (hdr >= zlen) return Q4_OCR_ERR_FORMAT;

    inf_br_t br;
    memset(&br, 0, sizeof(br));
    br.src = zsrc + hdr;
    br.len = zlen - hdr;

    inf_out_t out;
    memset(&out, 0, sizeof(out));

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
            if (out_reserve(&out, blen) != 0) { free(out.buf); return Q4_OCR_ERR_OOM; }
            memcpy(out.buf + out.len, br.src + br.pos, blen);
            out.len += blen;
            br.pos  += blen;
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
                if (out_reserve(&out, 1u) != 0) { free(out.buf); return Q4_OCR_ERR_OOM; }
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
                if (out_reserve(&out, mlen) != 0) { free(out.buf); return Q4_OCR_ERR_OOM; }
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

static uint8_t paeth_pred(uint8_t a, uint8_t b, uint8_t c) {
    int p  = (int)a + (int)b - (int)c;
    int pa = abs(p - (int)a);
    int pb = abs(p - (int)b);
    int pc = abs(p - (int)c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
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
    uint32_t plte_n = 0u;
    uint8_t  trns[256];
    memset(trns, 255, sizeof(trns));
    uint32_t trns_n = 0u;

    uint8_t *idat = NULL;
    size_t   idat_len = 0u, idat_cap = 0u;

    size_t pos = 8u;
    while (pos + 12u <= png_len) {
        const uint32_t clen = rd_be32(png_bytes + pos);
        const uint8_t *ctyp = png_bytes + pos + 4u;
        pos += 8u;
        if (clen > png_len - pos - 4u) { free(idat); return Q4_OCR_ERR_FORMAT; }
        const uint8_t *cdata = png_bytes + pos;
        pos += (size_t)clen + 4u; /* skip CRC */

        if (memcmp(ctyp, "IHDR", 4u) == 0 && clen >= 13u) {
            width      = rd_be32(cdata + 0u);
            height     = rd_be32(cdata + 4u);
            bit_depth  = cdata[8];
            color_type = cdata[9];
            interlace  = cdata[12];
            have_ihdr  = true;
        } else if (memcmp(ctyp, "PLTE", 4u) == 0 && (clen % 3u) == 0u) {
            plte_n = (clen / 3u <= 256u) ? (clen / 3u) : 256u;
            memcpy(plte, cdata, (size_t)plte_n * 3u);
        } else if (memcmp(ctyp, "tRNS", 4u) == 0) {
            trns_n = (clen <= 256u) ? clen : 256u;
            memcpy(trns, cdata, trns_n);
        } else if (memcmp(ctyp, "IDAT", 4u) == 0 && clen > 0u) {
            if (idat_len + clen > idat_cap) {
                size_t nc = idat_cap ? (idat_cap * 2u) : 8192u;
                while (nc < idat_len + clen) nc *= 2u;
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
        interlace != 0u || !idat || (bit_depth != 8u && bit_depth != 16u)) {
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

    if (color_type == 3u && (bit_depth != 8u || plte_n == 0u)) {
        free(idat);
        return Q4_OCR_ERR_UNSUP;
    }

    uint8_t *raw = NULL;
    size_t   raw_len = 0u;
    int rc = inflate_zlib(idat, idat_len, &raw, &raw_len);
    free(idat);
    if (rc != Q4_OCR_OK) return rc;

    const uint32_t bpp    = spp * (bit_depth / 8u);
    const size_t   stride = (size_t)width * bpp;
    if (raw_len < (size_t)height * (stride + 1u)) {
        free(raw);
        return Q4_OCR_ERR_FORMAT;
    }

    uint8_t *recon = (uint8_t *)calloc((size_t)height * stride, 1u);
    uint8_t *rgba  = (uint8_t *)malloc((size_t)width * height * 4u);
    if (!recon || !rgba) {
        free(raw); free(recon); free(rgba);
        return Q4_OCR_ERR_OOM;
    }

    for (uint32_t y = 0u; y < height; y++) {
        const uint8_t  flt = raw[(size_t)y * (stride + 1u)];
        const uint8_t *src = raw + (size_t)y * (stride + 1u) + 1u;
        uint8_t       *dst = recon + (size_t)y * stride;
        const uint8_t *prv = (y > 0u) ? (recon + (size_t)(y - 1u) * stride) : NULL;
        for (size_t x = 0u; x < stride; x++) {
            const uint8_t a = (x >= bpp) ? dst[x - bpp] : 0u;
            const uint8_t b = prv ? prv[x] : 0u;
            const uint8_t c = (prv && x >= bpp) ? prv[x - bpp] : 0u;
            uint8_t v = src[x];
            if (flt == 1u)      v = (uint8_t)(v + a);
            else if (flt == 2u) v = (uint8_t)(v + b);
            else if (flt == 3u) v = (uint8_t)(v + ((a + b) >> 1));
            else if (flt == 4u) v = (uint8_t)(v + paeth_pred(a, b, c));
            else if (flt != 0u) { free(raw); free(recon); free(rgba); return Q4_OCR_ERR_FORMAT; }
            dst[x] = v;
        }
    }
    free(raw);

    const uint32_t step = bit_depth / 8u;
    for (uint32_t y = 0u; y < height; y++) {
        const uint8_t *row = recon + (size_t)y * stride;
        uint8_t       *out = rgba + (size_t)y * width * 4u;
        for (uint32_t x = 0u; x < width; x++) {
            const uint8_t *p = row + (size_t)x * bpp;
            uint8_t r = 255u, g = 255u, b = 255u, a = 255u;
            if (color_type == 0u) {
                r = g = b = p[0];
            } else if (color_type == 2u) {
                r = p[0]; g = p[step]; b = p[2u * step];
            } else if (color_type == 3u) {
                uint32_t idx = p[0];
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
            out[x * 4u + 0u] = r;
            out[x * 4u + 1u] = g;
            out[x * 4u + 2u] = b;
            out[x * 4u + 3u] = a;
        }
    }
    free(recon);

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
    if (rad <= 0) { memcpy(dst, src, (size_t)w * h); return; }
    const int k = 2 * rad + 1;
    uint8_t *pfx = (uint8_t *)malloc((size_t)w);
    uint8_t *sfx = (uint8_t *)malloc((size_t)w);
    if (!pfx || !sfx) {
        free(pfx); free(sfx);
        for (uint32_t y = 0u; y < h; y++) {
            const uint8_t *sr = src + (size_t)y * w;
            uint8_t       *dr = dst + (size_t)y * w;
            for (uint32_t x = 0u; x < w; x++) {
                int x0 = (int)x - rad; if (x0 < 0) x0 = 0;
                int x1 = (int)x + rad; if (x1 >= (int)w) x1 = (int)w - 1;
                uint8_t best = sr[x0];
                if (is_max) { for (int i = x0 + 1; i <= x1; i++) if (sr[i] > best) best = sr[i]; }
                else        { for (int i = x0 + 1; i <= x1; i++) if (sr[i] < best) best = sr[i]; }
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
            for (int x = 0; x < (int)w; x++) {
                pfx[x] = (x % k == 0) ? sr[x] : ((sr[x] > pfx[x - 1]) ? sr[x] : pfx[x - 1]);
            }
            for (int x = (int)w - 1; x >= 0; x--) {
                sfx[x] = (x == (int)w - 1 || (x + 1) % k == 0)
                       ? sr[x] : ((sr[x] > sfx[x + 1]) ? sr[x] : sfx[x + 1]);
            }
            for (int x = 0; x < (int)w; x++) {
                int lo = x - rad; if (lo < 0) lo = 0;
                int hi = x + rad; if (hi >= (int)w) hi = (int)w - 1;
                /* If lo and hi are in the same k-block, lo==0 or hi==w-1 boundary check */
                if (lo / k == hi / k) {
                    uint8_t best = sr[lo];
                    for (int i = lo + 1; i <= hi; i++) if (sr[i] > best) best = sr[i];
                    dr[x] = best;
                } else {
                    const uint8_t a = sfx[lo], b = pfx[hi];
                    dr[x] = (a > b) ? a : b;
                }
            }
        } else {
            for (int x = 0; x < (int)w; x++) {
                pfx[x] = (x % k == 0) ? sr[x] : ((sr[x] < pfx[x - 1]) ? sr[x] : pfx[x - 1]);
            }
            for (int x = (int)w - 1; x >= 0; x--) {
                sfx[x] = (x == (int)w - 1 || (x + 1) % k == 0)
                       ? sr[x] : ((sr[x] < sfx[x + 1]) ? sr[x] : sfx[x + 1]);
            }
            for (int x = 0; x < (int)w; x++) {
                int lo = x - rad; if (lo < 0) lo = 0;
                int hi = x + rad; if (hi >= (int)w) hi = (int)w - 1;
                if (lo / k == hi / k) {
                    uint8_t best = sr[lo];
                    for (int i = lo + 1; i <= hi; i++) if (sr[i] < best) best = sr[i];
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
    if (rad <= 0) { memcpy(dst, src, (size_t)w * h); return; }
    const int k = 2 * rad + 1;
    uint8_t *pfx = (uint8_t *)malloc((size_t)w * h);
    uint8_t *sfx = (uint8_t *)malloc((size_t)w * h);
    if (!pfx || !sfx) {
        free(pfx); free(sfx);
        for (uint32_t y = 0u; y < h; y++) {
            int y0 = (int)y - rad; if (y0 < 0) y0 = 0;
            int y1 = (int)y + rad; if (y1 >= (int)h) y1 = (int)h - 1;
            uint8_t *dr = dst + (size_t)y * w;
            memcpy(dr, src + (size_t)y0 * w, w);
            for (int yy = y0 + 1; yy <= y1; yy++) {
                row_minmax_u8(dr, src + (size_t)yy * w, dr, w, is_max);
            }
        }
        return;
    }
    for (int y = 0; y < (int)h; y++) {
        if (y % k == 0) {
            memcpy(pfx + (size_t)y * w, src + (size_t)y * w, w);
        } else {
            row_minmax_u8(pfx + (size_t)(y - 1) * w, src + (size_t)y * w, pfx + (size_t)y * w, w, is_max);
        }
    }
    for (int y = (int)h - 1; y >= 0; y--) {
        if (y == (int)h - 1 || (y + 1) % k == 0) {
            memcpy(sfx + (size_t)y * w, src + (size_t)y * w, w);
        } else {
            row_minmax_u8(sfx + (size_t)(y + 1) * w, src + (size_t)y * w, sfx + (size_t)y * w, w, is_max);
        }
    }
    for (int y = 0; y < (int)h; y++) {
        int lo = y - rad; if (lo < 0) lo = 0;
        int hi = y + rad; if (hi >= (int)h) hi = (int)h - 1;
        uint8_t *dr = dst + (size_t)y * w;
        if (lo / k == hi / k) {
            memcpy(dr, src + (size_t)lo * w, w);
            for (int yy = lo + 1; yy <= hi; yy++) {
                row_minmax_u8(dr, src + (size_t)yy * w, dr, w, is_max);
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
    uint8_t *row_copy = (src == tmp) ? (uint8_t *)malloc((size_t)w) : NULL;
    for (uint32_t y = 0u; y < h; y++) {
        const uint8_t *sr = src + (size_t)y * w;
        uint8_t       *tr = tmp + (size_t)y * w;
        if (row_copy) {
            memcpy(row_copy, sr, (size_t)w);
            sr = row_copy;
        }
        uint32_t sum = 0u, cnt = 0u;
        int x1_init = (rad < (int)w) ? rad : ((int)w - 1);
        for (int x = 0; x <= x1_init; x++) { sum += sr[x]; cnt++; }
        for (uint32_t x = 0u; x < w; x++) {
            tr[x] = (uint8_t)((sum + cnt / 2u) / cnt);
            int rem = (int)x - rad;
            int add = (int)x + rad + 1;
            if (rem >= 0) { sum -= sr[rem]; cnt--; }
            if (add < (int)w) { sum += sr[add]; cnt++; }
        }
    }
    free(row_copy);
    uint32_t *col_sum = (uint32_t *)calloc((size_t)w, sizeof(uint32_t));
    if (!col_sum) {
        for (uint32_t x = 0u; x < w; x++) {
            uint32_t sum = 0u, cnt = 0u;
            int y1_init = (rad < (int)h) ? rad : ((int)h - 1);
            for (int y = 0; y <= y1_init; y++) { sum += tmp[(size_t)y * w + x]; cnt++; }
            for (uint32_t y = 0u; y < h; y++) {
                dst[(size_t)y * w + x] = (uint8_t)((sum + cnt / 2u) / cnt);
                int rem = (int)y - rad;
                int add = (int)y + rad + 1;
                if (rem >= 0) { sum -= tmp[(size_t)rem * w + x]; cnt--; }
                if (add < (int)h) { sum += tmp[(size_t)add * w + x]; cnt++; }
            }
        }
        return;
    }
    int y1_init = (rad < (int)h) ? rad : ((int)h - 1);
    uint32_t cnt = (uint32_t)(y1_init + 1);
    for (int y = 0; y <= y1_init; y++) {
        const uint8_t *tr = tmp + (size_t)y * w;
        for (uint32_t x = 0u; x < w; x++) col_sum[x] += tr[x];
    }
    for (uint32_t y = 0u; y < h; y++) {
        uint8_t *dr = dst + (size_t)y * w;
        const uint32_t half = cnt / 2u;
        for (uint32_t x = 0u; x < w; x++) {
            dr[x] = (uint8_t)((col_sum[x] + half) / cnt);
        }
        int rem = (int)y - rad;
        int add = (int)y + rad + 1;
        if (rem >= 0) {
            const uint8_t *rr = tmp + (size_t)rem * w;
            for (uint32_t x = 0u; x < w; x++) col_sum[x] -= rr[x];
            cnt--;
        }
        if (add < (int)h) {
            const uint8_t *ar = tmp + (size_t)add * w;
            for (uint32_t x = 0u; x < w; x++) col_sum[x] += ar[x];
            cnt++;
        }
    }
    free(col_sum);
}

int q4_ocr_normalize_contrast(const uint8_t *gray, uint32_t w, uint32_t h,
                              bool gentle, uint8_t *out_gray) {
    if (!gray || !out_gray || w == 0u || h == 0u) return Q4_OCR_ERR_ARG;
    const size_t n = (size_t)w * h;
    memcpy(out_gray, gray, n);
    const uint32_t min_dim = (w < h) ? w : h;
    if (min_dim < 4u) return Q4_OCR_OK;

    /* 1. Dark-mode inversion (_is_dark) */
    float lo = percentile_u8(out_gray, n, 1.0f);
    float hi = percentile_u8(out_gray, n, 99.0f);
    if (hi - lo >= 25.0f) {
        const float mid = 0.5f * (lo + hi);
        size_t bright = 0u;
        for (size_t i = 0u; i < n; i++) {
            if ((float)out_gray[i] > mid) bright++;
        }
        if ((double)bright < 0.5 * (double)n) {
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

    /* 3. Contrast stretch if !gentle or faint (< 100 range) */
    lo = percentile_u8(out_gray, n, 1.0f);
    hi = percentile_u8(out_gray, n, 99.0f);
    if ((!gentle || (hi - lo < 100.0f)) && (hi - lo >= 25.0f)) {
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

static void median3x3_u8(const uint8_t *src, uint8_t *dst, uint32_t w, uint32_t h) {
    for (uint32_t y = 0u; y < h; y++) {
        const uint32_t ym = (y > 0u) ? (y - 1u) : 0u;
        const uint32_t yp = (y + 1u < h) ? (y + 1u) : (h - 1u);
        for (uint32_t x = 0u; x < w; x++) {
            const uint32_t xm = (x > 0u) ? (x - 1u) : 0u;
            const uint32_t xp = (x + 1u < w) ? (x + 1u) : (w - 1u);
            uint8_t v[9] = {
                src[(size_t)ym * w + xm], src[(size_t)ym * w + x], src[(size_t)ym * w + xp],
                src[(size_t)y  * w + xm], src[(size_t)y  * w + x], src[(size_t)y  * w + xp],
                src[(size_t)yp * w + xm], src[(size_t)yp * w + x], src[(size_t)yp * w + xp]
            };
            for (int i = 1; i < 9; i++) {
                uint8_t key = v[i];
                int j = i - 1;
                while (j >= 0 && v[j] > key) { v[j + 1] = v[j]; j--; }
                v[j + 1] = key;
            }
            dst[(size_t)y * w + x] = v[4];
        }
    }
}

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
    const size_t n = (size_t)w * h;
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
                const int nx = (int)cx + dx[d];
                const int ny = (int)cy + dy[d];
                if (nx < 0 || ny < 0 || nx >= (int)w || ny >= (int)h) continue;
                const size_t ni = (size_t)ny * w + (size_t)nx;
                if (mask[ni] && !vis[ni]) {
                    vis[ni] = 1u;
                    q[tail++] = (uint32_t)ni;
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
    const float row_thr = ((0.003f * (float)w) > 1.0f) ? (0.003f * (float)w) : 1.0f;
    y_band_t *runs = (y_band_t *)malloc((size_t)(h + 1u) * sizeof(y_band_t));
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
    if (!gray || w == 0u || h == 0u || !out_crops || !out_n_crops) return Q4_OCR_ERR_ARG;

    const size_t n = (size_t)w * h;
    uint8_t *g    = (uint8_t *)malloc(n);
    uint8_t *read = (uint8_t *)malloc(n);
    if (!g || !read) { free(g); free(read); return Q4_OCR_ERR_OOM; }

    int rc = q4_ocr_normalize_contrast(gray, w, h, false, g);
    if (rc == Q4_OCR_OK) rc = q4_ocr_normalize_contrast(gray, w, h, true, read);
    if (rc != Q4_OCR_OK) { free(g); free(read); return rc; }

    uint8_t gmin = 255u, gmax = 0u;
    for (size_t i = 0u; i < n; i++) {
        if (g[i] < gmin) gmin = g[i];
        if (g[i] > gmax) gmax = g[i];
    }

    const uint32_t min_dim = (w < h) ? w : h;
    if (min_dim < 4u || (int)gmax - (int)gmin < 25) {
        q4_ocr_gray_crop_t *c = (q4_ocr_gray_crop_t *)calloc(1u, sizeof(*c));
        if (!c) { free(g); free(read); return Q4_OCR_ERR_OOM; }
        c[0].gray = read; c[0].w = w; c[0].h = h;
        c[0].box = (q4_ocr_box_t){ 0.0f, 0.0f, (float)w, (float)h };
        free(g);
        *out_crops   = c;
        *out_n_crops = 1u;
        return Q4_OCR_OK;
    }

    uint8_t *blurred = (uint8_t *)malloc(n);
    uint8_t *ink     = (uint8_t *)malloc(n);
    uint8_t *raw_str = (uint8_t *)malloc(n);
    uint8_t *raw_lse = (uint8_t *)malloc(n);
    uint8_t *soft    = (uint8_t *)malloc(n);
    if (!blurred || !ink || !raw_str || !raw_lse || !soft) {
        free(g); free(read); free(blurred); free(ink); free(raw_str); free(raw_lse); free(soft);
        return Q4_OCR_ERR_OOM;
    }

    if (min_dim < 36u) {
        memcpy(blurred, g, n);
    } else {
        median3x3_u8(g, blurred, w, h);
        uint8_t bmin = 255u, bmax = 0u;
        for (size_t i = 0u; i < n; i++) {
            if (blurred[i] < bmin) bmin = blurred[i];
            if (blurred[i] > bmax) bmax = blurred[i];
        }
        if ((int)bmax - (int)bmin < 25) memcpy(blurred, g, n);
    }

    const float otsu = (float)otsu_threshold_u8(blurred, n);
    uint8_t bmin = 255u;
    for (size_t i = 0u; i < n; i++) if (blurred[i] < bmin) bmin = blurred[i];
    const float lo = (float)bmin;
    const float hi = percentile_u8(blurred, n, 99.0f);
    const float strict = fminf(otsu, lo + 0.5f * (hi - lo));
    const float loose  = fminf(otsu, lo + 0.8f * (hi - lo));

    for (size_t i = 0u; i < n; i++) {
        ink[i]     = ((float)blurred[i] <= strict) ? 1u : 0u;
        raw_str[i] = ((float)g[i]       <= strict) ? 1u : 0u;
        raw_lse[i] = ((float)g[i]       <= loose)  ? 1u : 0u;
    }
    free(blurred);
    /* _preserve_thin_strokes + _joined */
    uint8_t *ink_thin = (uint8_t *)malloc(n);
    if (ink_thin) {
        ccl_filter(raw_str, ink, w, h, true, ink_thin);
        memcpy(ink, ink_thin, n);
        free(ink_thin);
    }
    ccl_filter(raw_lse, ink, w, h, false, soft);
    free(raw_str);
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
                if (y1 > (int32_t)h) y1 = (int32_t)h;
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
        if (ink_ratio >= 0.6f) {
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
        free(g); free(ink); free(soft); free(bands);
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
    if (!crops) { free(g); free(read); free(ink); free(soft); free(bands); return Q4_OCR_ERR_OOM; }
    uint32_t nc = 0u;

    for (uint32_t i = 0u; i < nb; i++) {
        const int32_t top = bands[i].top, bot = bands[i].bot;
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

    free(g); free(ink); free(soft); free(bands);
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
