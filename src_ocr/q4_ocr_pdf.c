/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_pdf.c — Zero-Dependency Pure-C11 PDF 1.4 Searchable Arabic OCR Exporter
 *                (waraqa#26 — Stacked-Diacritic Arabic + Tashkeel Overlay)
 *
 * Features:
 *   - Raw JPEG (/DCTDecode) passthrough when input carries JPEG magic (FF D8)
 *   - Pure-C11 baseline JPEG decoder (SOF0/DQT/DHT/DRI/SOS) so JNI/CLI can run
 *     OCR directly on JPEG scans AND embed original raw JPEG bytes losslessly!
 *   - PNG (decoded via q4_ocr_decode_png_mem) & raw RGB24/RGBA32/Gray8 embedding
 *     using a zero-dep RFC 1950 + RFC 1951 Fixed-Huffman LZ77 /FlateDecode stream
 *   - Invisible selectable/searchable text layer (`3 Tr`) with Type0 CIDFontType2
 *     (`/Identity-H`), zero-width `/W` metrics for combining Arabic Tashkeel &
 *     Quranic marks (`U+064B..U+065F`, `U+0670`, `U+0610..U+061A`, `U+06D6..U+06ED`),
 *     exact UTF-16BE `/ToUnicode` CMap (`beginbfchar` <= 100/block, BMP + surrogate
 *     pairs), and `/Span << /ActualText <FEFF...> >> BDC ... EMC`
 *   - Exact PDF bottom-up coordinate mapping (`y_pdf = page_h - y_bottom`, `Tm`/`Tz`)
 *     + lossless `cm` page orientation for auto-rotated (90/180/270 deg) scans
 *   - Byte-accurate 20-byte/row `xref` table, `startxref`, and `%%EOF`.
 */

#define _POSIX_C_SOURCE 200809L
#include "q4_ocr.h"
#include "q4_vlocr.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#define Q4_PDF_MAX_DIM        32768u
#define Q4_PDF_MAX_PIXELS     (64u * 1024u * 1024u)
#define Q4_PDF_MAX_UNI_GLYPHS 65530u

/* =========================================================================
 * 1. Dynamic Byte Buffer & Overflow-Safe Helpers
 * ========================================================================= */

typedef struct pdf_buf {
    uint8_t *data;
    size_t   len;
    size_t   cap;
    bool     oom;
} pdf_buf_t;

static void pbuf_free(pdf_buf_t *b) {
    if (!b) return;
    free(b->data);
    b->data = NULL;
    b->len  = 0u;
    b->cap  = 0u;
}

static bool pbuf_reserve(pdf_buf_t *b, size_t add) {
    if (!b || b->oom) return false;
    if (add > ((size_t)-1) - b->len) { b->oom = true; return false; }
    const size_t need = b->len + add;
    if (need <= b->cap) return true;
    size_t ncap = b->cap ? b->cap : 4096u;
    while (ncap < need) {
        if (ncap > ((size_t)512u * 1024u * 1024u)) { b->oom = true; return false; }
        ncap *= 2u;
    }
    uint8_t *nd = (uint8_t *)realloc(b->data, ncap);
    if (!nd) { b->oom = true; return false; }
    b->data = nd;
    b->cap  = ncap;
    return true;
}

static bool pbuf_append_bytes(pdf_buf_t *b, const void *src, size_t n) {
    if (n == 0u) return !b->oom;
    if (!pbuf_reserve(b, n)) return false;
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return true;
}

static bool pbuf_append_byte(pdf_buf_t *b, uint8_t v) {
    if (!pbuf_reserve(b, 1u)) return false;
    b->data[b->len++] = v;
    return true;
}

static bool pbuf_append_str(pdf_buf_t *b, const char *s) {
    return pbuf_append_bytes(b, s, strlen(s));
}

static bool pbuf_appendf(pdf_buf_t *b, const char *fmt, ...) {
    if (!b || b->oom) return false;
    char stack_tmp[512];
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(stack_tmp, sizeof(stack_tmp), fmt, ap);
    va_end(ap);
    if (n < 0) { va_end(ap2); b->oom = true; return false; }
    if ((size_t)n < sizeof(stack_tmp)) {
        va_end(ap2);
        return pbuf_append_bytes(b, stack_tmp, (size_t)n);
    }
    char *heap_tmp = (char *)malloc((size_t)n + 1u);
    if (!heap_tmp) { va_end(ap2); b->oom = true; return false; }
    vsnprintf(heap_tmp, (size_t)n + 1u, fmt, ap2);
    va_end(ap2);
    bool ok = pbuf_append_bytes(b, heap_tmp, (size_t)n);
    free(heap_tmp);
    return ok;
}

static uint16_t rd_be16(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

/* =========================================================================
 * 2. Zero-Dependency RFC 1950 + RFC 1951 Zlib Compressor (/FlateDecode)
 * ========================================================================= */

typedef struct def_bw {
    pdf_buf_t *out;
    uint32_t   bitbuf;
    int        bitcnt;
} def_bw_t;

static void def_put_bits(def_bw_t *bw, uint32_t val, int nbits) {
    bw->bitbuf |= (val << bw->bitcnt);
    bw->bitcnt += nbits;
    while (bw->bitcnt >= 8) {
        (void)pbuf_append_byte(bw->out, (uint8_t)(bw->bitbuf & 0xFFu));
        bw->bitbuf >>= 8;
        bw->bitcnt -= 8;
    }
}

static void def_put_rev_bits(def_bw_t *bw, uint32_t code, int nbits) {
    uint32_t rev = 0u;
    for (int i = 0; i < nbits; i++) {
        rev = (rev << 1) | ((code >> i) & 1u);
    }
    def_put_bits(bw, rev, nbits);
}

static void def_put_lit_fixed(def_bw_t *bw, uint32_t sym) {
    if (sym <= 143u) {
        def_put_rev_bits(bw, 0x30u + sym, 8);
    } else if (sym <= 255u) {
        def_put_rev_bits(bw, 0x190u + (sym - 144u), 9);
    } else if (sym <= 279u) {
        def_put_rev_bits(bw, sym - 256u, 7);
    } else {
        def_put_rev_bits(bw, 0xC0u + (sym - 280u), 8);
    }
}

static void def_put_match_fixed(def_bw_t *bw, uint32_t len, uint32_t dist_code) {
    /* RFC 1951 §3.2.5 length codes (len in [3..258]) */
    static const uint16_t lbase[29] = {
        3,4,5,6,7,8,9,10, 11,13,15,17, 19,23,27,31,
        35,43,51,59, 67,83,99,115, 131,163,195,227, 258
    };
    static const uint8_t lextra[29] = {
        0,0,0,0,0,0,0,0, 1,1,1,1, 2,2,2,2,
        3,3,3,3, 4,4,4,4, 5,5,5,5, 0
    };
    uint32_t idx = 0u;
    if (len == 258u) {
        idx = 28u;
    } else {
        while (idx + 1u < 28u && len >= lbase[idx + 1u]) idx++;
    }
    def_put_lit_fixed(bw, 257u + idx);
    if (lextra[idx] > 0u) {
        def_put_bits(bw, len - lbase[idx], lextra[idx]);
    }
    /* Fixed Huffman distance code is 5 bits MSB-first; dist_code 0 -> dist=1, 2 -> dist=3 */
    def_put_rev_bits(bw, dist_code, 5);
}

static uint32_t adler32_compute(const uint8_t *data, size_t len) {
    uint32_t s1 = 1u, s2 = 0u;
    const uint32_t mod = 65521u;
    size_t i = 0u;
    while (i < len) {
        size_t blk = len - i;
        if (blk > 5552u) blk = 5552u;
        for (size_t j = 0u; j < blk; j++) {
            s1 += data[i + j];
            s2 += s1;
        }
        s1 %= mod;
        s2 %= mod;
        i += blk;
    }
    return (s2 << 16) | s1;
}

/* Compress raw pixel/text stream into a 100% RFC 1950 zlib stream using RFC 1951
 * Fixed-Huffman encoding with distance-1 & distance-3 (RGB pixel run) LZ77 matching! */
static int pdf_zlib_compress(const uint8_t *src, size_t len, uint32_t stride_hint, pdf_buf_t *out) {
    if (!out) return Q4_OCR_ERR_ARG;
    /* RFC 1950 zlib header: CMF=0x78 (DEFLATE, 32K window), FLG=0x01 (check bits valid: 0x7801 % 31 == 0) */
    if (!pbuf_append_byte(out, 0x78u) || !pbuf_append_byte(out, 0x01u)) return Q4_OCR_ERR_OOM;

    if (len < 32u) {
        /* Single final stored block (BFINAL=1, BTYPE=00) */
        const uint16_t blen = (uint16_t)len;
        const uint16_t nlen = (uint16_t)(~blen);
        uint8_t hdr[5] = {
            0x01u,
            (uint8_t)(blen & 0xFFu), (uint8_t)(blen >> 8),
            (uint8_t)(nlen & 0xFFu), (uint8_t)(nlen >> 8)
        };
        if (!pbuf_append_bytes(out, hdr, 5u)) return Q4_OCR_ERR_OOM;
        if (len > 0u && !pbuf_append_bytes(out, src, len)) return Q4_OCR_ERR_OOM;
    } else {
        def_bw_t bw;
        bw.out    = out;
        bw.bitbuf = 0u;
        bw.bitcnt = 0;

        /* BFINAL=1, BTYPE=01 (Fixed Huffman) */
        def_put_bits(&bw, 1u, 1);
        def_put_bits(&bw, 1u, 2);

        size_t i = 0u;
        while (i < len && !out->oom) {
            uint32_t best_len = 0u;
            uint32_t best_dc  = 0u;
            /* Check dist=1 (grayscale/solid byte run) */
            if (i >= 1u) {
                uint32_t ml = 0u;
                const uint8_t prev = src[i - 1u];
                while (ml < 258u && i + ml < len && src[i + ml] == prev) ml++;
                if (ml >= 3u) {
                    best_len = ml;
                    best_dc  = 0u; /* dist code 0 => distance 1 */
                }
            }
            /* Check dist=3 (RGB24 pixel run: e.g. scanned white/cream paper!) */
            if (stride_hint == 3u && i >= 3u && best_len < 258u) {
                uint32_t ml = 0u;
                while (ml < 258u && i + ml < len && src[i + ml] == src[i + ml - 3u]) ml++;
                if (ml >= 4u && ml > best_len) {
                    best_len = ml;
                    best_dc  = 2u; /* dist code 2 => distance 3 */
                }
            }

            if (best_len >= 3u) {
                def_put_match_fixed(&bw, best_len, best_dc);
                i += best_len;
            } else {
                def_put_lit_fixed(&bw, src[i]);
                i++;
            }
        }
        def_put_lit_fixed(&bw, 256u); /* End-of-block */
        if (bw.bitcnt > 0) {
            (void)pbuf_append_byte(out, (uint8_t)(bw.bitbuf & 0xFFu));
        }
        if (out->oom) return Q4_OCR_ERR_OOM;
    }

    const uint32_t adl = adler32_compute(src, len);
    uint8_t tail[4] = {
        (uint8_t)((adl >> 24) & 0xFFu),
        (uint8_t)((adl >> 16) & 0xFFu),
        (uint8_t)((adl >>  8) & 0xFFu),
        (uint8_t)( adl        & 0xFFu)
    };
    if (!pbuf_append_bytes(out, tail, 4u)) return Q4_OCR_ERR_OOM;
    return Q4_OCR_OK;
}

/* =========================================================================
 * 3. JPEG Header Parser & Zero-Dependency Baseline JPEG Decoder (SOF0)
 * ========================================================================= */

static bool is_jpeg_magic(const uint8_t *b, size_t n) {
    return (b != NULL && n >= 4u && b[0] == 0xFFu && b[1] == 0xD8u);
}

static bool is_png_magic(const uint8_t *b, size_t n) {
    static const uint8_t k_png[8] = { 0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au };
    return (b != NULL && n >= 8u && memcmp(b, k_png, 8u) == 0);
}

int q4_ocr_parse_jpeg_header(const uint8_t *jpg_bytes,
                             size_t jpg_len,
                             uint32_t *out_w,
                             uint32_t *out_h,
                             uint32_t *out_n_comp) {
    if (out_w)      *out_w      = 0u;
    if (out_h)      *out_h      = 0u;
    if (out_n_comp) *out_n_comp = 0u;
    if (!is_jpeg_magic(jpg_bytes, jpg_len)) return Q4_OCR_ERR_FORMAT;

    size_t pos = 2u;
    while (pos + 1u < jpg_len) {
        if (jpg_bytes[pos] != 0xFFu) {
            pos++;
            continue;
        }
        while (pos < jpg_len && jpg_bytes[pos] == 0xFFu) pos++;
        if (pos >= jpg_len) break;
        const uint8_t marker = jpg_bytes[pos++];
        if (marker == 0x00u || marker == 0x01u || (marker >= 0xD0u && marker <= 0xD8u)) {
            continue;
        }
        if (marker == 0xD9u || marker == 0xDAu) break; /* EOI / SOS */

        if (pos + 2u > jpg_len) return Q4_OCR_ERR_FORMAT;
        const uint16_t seg_len = rd_be16(jpg_bytes + pos);
        if (seg_len < 2u || pos + seg_len > jpg_len) return Q4_OCR_ERR_FORMAT;

        /* SOF0 (Baseline), SOF1 (Extended Sequential), SOF2 (Progressive) */
        if (marker == 0xC0u || marker == 0xC1u || marker == 0xC2u) {
            if (seg_len < 8u) return Q4_OCR_ERR_FORMAT;
            const uint8_t  prec = jpg_bytes[pos + 2u];
            const uint32_t h    = rd_be16(jpg_bytes + pos + 3u);
            const uint32_t w    = rd_be16(jpg_bytes + pos + 5u);
            const uint32_t nc   = jpg_bytes[pos + 7u];
            if (prec != 8u || w == 0u || h == 0u || w > Q4_PDF_MAX_DIM || h > Q4_PDF_MAX_DIM ||
                (nc != 1u && nc != 3u && nc != 4u)) {
                return Q4_OCR_ERR_FORMAT;
            }
            if ((uint64_t)w * (uint64_t)h > (uint64_t)Q4_PDF_MAX_PIXELS) return Q4_OCR_ERR_FORMAT;
            if (out_w)      *out_w      = w;
            if (out_h)      *out_h      = h;
            if (out_n_comp) *out_n_comp = nc;
            return Q4_OCR_OK;
        }
        pos += seg_len;
    }
    return Q4_OCR_ERR_FORMAT;
}

/* Compact baseline SOF0 JPEG decoder (8-bit, 1 or 3 components, 4:4:4 / 4:2:2 / 4:2:0) */
typedef struct jpg_huff {
    uint8_t  bits[17];
    uint8_t  vals[256];
    int32_t  min_code[17];
    int32_t  max_code[17];
    int32_t  val_ptr[17];
    bool     valid;
} jpg_huff_t;

typedef struct jpg_comp {
    uint8_t id;
    uint8_t h_samp;
    uint8_t v_samp;
    uint8_t q_sel;
    uint8_t dc_sel;
    uint8_t ac_sel;
    int32_t dc_pred;
} jpg_comp_t;

typedef struct jpg_bs {
    const uint8_t *src;
    size_t         len;
    size_t         pos;
    uint32_t       buf;
    int            cnt;
    bool           eof;
} jpg_bs_t;

static void jpg_huff_build(jpg_huff_t *h) {
    int32_t code = 0;
    int32_t k = 0;
    for (int l = 1; l <= 16; l++) {
        if (h->bits[l] == 0u) {
            h->min_code[l] = 0;
            h->max_code[l] = -1;
            h->val_ptr[l]  = 0;
        } else {
            h->val_ptr[l]  = k;
            h->min_code[l] = code;
            code += (int32_t)h->bits[l];
            h->max_code[l] = code - 1;
            k += (int32_t)h->bits[l];
        }
        code <<= 1;
    }
    h->valid = true;
}

static int jpg_bs_next_bit(jpg_bs_t *bs) {
    if (bs->cnt == 0) {
        if (bs->pos >= bs->len) { bs->eof = true; return 0; }
        uint8_t b = bs->src[bs->pos++];
        if (b == 0xFFu) {
            while (bs->pos < bs->len && bs->src[bs->pos] == 0xFFu) bs->pos++;
            if (bs->pos >= bs->len) { bs->eof = true; return 0; }
            uint8_t next = bs->src[bs->pos++];
            if (next != 0x00u) {
                /* Marker hit (e.g. RST / EOI): step back so caller sees it */
                bs->pos -= 2u;
                bs->eof = true;
                return 0;
            }
        }
        bs->buf = b;
        bs->cnt = 8;
    }
    bs->cnt--;
    return (int)((bs->buf >> bs->cnt) & 1u);
}

static int32_t jpg_bs_read_bits(jpg_bs_t *bs, int n) {
    int32_t v = 0;
    for (int i = 0; i < n; i++) {
        v = (v << 1) | jpg_bs_next_bit(bs);
    }
    return v;
}

static int32_t jpg_extend(int32_t v, int t) {
    if (t <= 0) return 0;
    const int32_t vt = 1 << (t - 1);
    return (v < vt) ? (v - ((1 << t) - 1)) : v;
}

static int jpg_huff_decode(jpg_bs_t *bs, const jpg_huff_t *h) {
    if (!h->valid || bs->eof) return -1;
    int32_t code = 0;
    for (int l = 1; l <= 16; l++) {
        const int bit = jpg_bs_next_bit(bs);
        if (bs->eof) return -1;
        code = (code << 1) | bit;
        if (code <= h->max_code[l]) {
            const int idx = h->val_ptr[l] + (code - h->min_code[l]);
            if (idx < 0 || idx >= 256) return -1;
            return (int)h->vals[idx];
        }
    }
    return -1;
}

static void jpg_idct_8x8(const float zz_blk[64], uint8_t out[64]) {
    static const uint8_t k_unzz[64] = {
         0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    };
    /* Compile-time separable 1D cosine matrix C[u][x] = alpha(u)/2 * cos((2x+1)*u*pi/16) */
    static const float k_c[8][8] = {
        {  0.35355339f,  0.35355339f,  0.35355339f,  0.35355339f,  0.35355339f,  0.35355339f,  0.35355339f,  0.35355339f },
        {  0.49039264f,  0.41573481f,  0.27778512f,  0.09754516f, -0.09754516f, -0.27778512f, -0.41573481f, -0.49039264f },
        {  0.46193977f,  0.19134172f, -0.19134172f, -0.46193977f, -0.46193977f, -0.19134172f,  0.19134172f,  0.46193977f },
        {  0.41573481f, -0.09754516f, -0.49039264f, -0.27778512f,  0.27778512f,  0.49039264f,  0.09754516f, -0.41573481f },
        {  0.35355339f, -0.35355339f, -0.35355339f,  0.35355339f,  0.35355339f, -0.35355339f, -0.35355339f,  0.35355339f },
        {  0.27778512f, -0.49039264f,  0.09754516f,  0.41573481f, -0.41573481f, -0.09754516f,  0.49039264f, -0.27778512f },
        {  0.19134172f, -0.46193977f,  0.46193977f, -0.19134172f, -0.19134172f,  0.46193977f, -0.46193977f,  0.19134172f },
        {  0.09754516f, -0.27778512f,  0.41573481f, -0.49039264f,  0.49039264f, -0.41573481f,  0.27778512f, -0.09754516f }
    };

    float grid[64];
    for (int k = 0; k < 64; k++) grid[k_unzz[k]] = zz_blk[k];

    float tmp[64];
    for (int r = 0; r < 8; r++) {
        const float *row = grid + r * 8;
        float *dst = tmp + r * 8;
        for (int x = 0; x < 8; x++) {
            float acc = 0.0f;
            for (int u = 0; u < 8; u++) acc += row[u] * k_c[u][x];
            dst[x] = acc;
        }
    }
    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {
            float acc = 0.0f;
            for (int v = 0; v < 8; v++) acc += tmp[v * 8 + x] * k_c[v][y];
            float s = acc + 128.0f;
            if (!(s > 0.0f)) {
                out[y * 8 + x] = 0u;
            } else if (s >= 255.0f) {
                out[y * 8 + x] = 255u;
            } else {
                out[y * 8 + x] = (uint8_t)lrintf(s);
            }
        }
    }
}

static uint8_t clamp_u8_f(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 255.0f) return 255u;
    return (uint8_t)lrintf(v);
}

int q4_ocr_decode_jpeg_mem(const uint8_t *jpg_bytes,
                           size_t jpg_len,
                           uint8_t **out_rgba,
                           uint32_t *out_w,
                           uint32_t *out_h) {
    if (out_rgba) *out_rgba = NULL;
    if (out_w)    *out_w    = 0u;
    if (out_h)    *out_h    = 0u;
    if (!is_jpeg_magic(jpg_bytes, jpg_len) || !out_rgba || !out_w || !out_h) {
        return Q4_OCR_ERR_ARG;
    }

    uint16_t   qtbl[4][64];
    bool       qvalid[4] = { false, false, false, false };
    jpg_huff_t dc_ht[4];
    jpg_huff_t ac_ht[4];
    memset(qtbl, 0, sizeof(qtbl));
    memset(dc_ht, 0, sizeof(dc_ht));
    memset(ac_ht, 0, sizeof(ac_ht));

    uint32_t W = 0u, H = 0u, ncomp = 0u;
    jpg_comp_t comp[4];
    memset(comp, 0, sizeof(comp));
    uint32_t sos_order[4] = { 0u, 1u, 2u, 3u };
    uint32_t restart_interval = 0u;
    size_t sos_data_pos = 0u;

    size_t pos = 2u;
    while (pos + 1u < jpg_len) {
        if (jpg_bytes[pos] != 0xFFu) { pos++; continue; }
        while (pos < jpg_len && jpg_bytes[pos] == 0xFFu) pos++;
        if (pos >= jpg_len) break;
        const uint8_t marker = jpg_bytes[pos++];
        if (marker == 0x00u || marker == 0x01u || (marker >= 0xD0u && marker <= 0xD8u)) continue;
        if (marker == 0xD9u) break;

        if (pos + 2u > jpg_len) return Q4_OCR_ERR_FORMAT;
        const uint16_t seg_len = rd_be16(jpg_bytes + pos);
        if (seg_len < 2u || pos + seg_len > jpg_len) return Q4_OCR_ERR_FORMAT;
        const uint8_t *seg = jpg_bytes + pos + 2u;
        const size_t   slen = (size_t)seg_len - 2u;

        if (marker == 0xDBu) { /* DQT */
            size_t p = 0u;
            while (p < slen) {
                const uint8_t pq_tq = seg[p++];
                const uint8_t pq = (uint8_t)(pq_tq >> 4);
                const uint8_t tq = (uint8_t)(pq_tq & 0x0Fu);
                if (tq >= 4u || (pq != 0u && pq != 1u)) return Q4_OCR_ERR_FORMAT;
                const size_t need = (pq == 0u) ? 64u : 128u;
                if (p + need > slen) return Q4_OCR_ERR_FORMAT;
                for (int k = 0; k < 64; k++) {
                    qtbl[tq][k] = (pq == 0u) ? (uint16_t)seg[p + (size_t)k]
                                             : rd_be16(seg + p + (size_t)k * 2u);
                }
                qvalid[tq] = true;
                p += need;
            }
        } else if (marker == 0xC4u) { /* DHT */
            size_t p = 0u;
            while (p < slen) {
                const uint8_t tc_th = seg[p++];
                const uint8_t tc = (uint8_t)(tc_th >> 4);
                const uint8_t th = (uint8_t)(tc_th & 0x0Fu);
                if (tc > 1u || th >= 4u || p + 16u > slen) return Q4_OCR_ERR_FORMAT;
                jpg_huff_t *ht = (tc == 0u) ? &dc_ht[th] : &ac_ht[th];
                memset(ht, 0, sizeof(*ht));
                size_t total = 0u;
                for (int l = 1; l <= 16; l++) {
                    ht->bits[l] = seg[p++];
                    total += ht->bits[l];
                }
                if (total > 256u || p + total > slen) return Q4_OCR_ERR_FORMAT;
                memcpy(ht->vals, seg + p, total);
                p += total;
                jpg_huff_build(ht);
            }
        } else if (marker == 0xDDu) { /* DRI */
            if (slen < 2u) return Q4_OCR_ERR_FORMAT;
            restart_interval = rd_be16(seg);
        } else if (marker == 0xC0u || marker == 0xC1u) { /* SOF0 Baseline / SOF1 Extended Sequential DCT */
            if (slen < 6u) return Q4_OCR_ERR_FORMAT;
            const uint8_t prec = seg[0];
            H     = rd_be16(seg + 1u);
            W     = rd_be16(seg + 3u);
            ncomp = seg[5];
            if (prec != 8u || W == 0u || H == 0u || W > Q4_PDF_MAX_DIM || H > Q4_PDF_MAX_DIM ||
                (ncomp != 1u && ncomp != 3u) || slen < 6u + (size_t)ncomp * 3u) {
                return Q4_OCR_ERR_FORMAT;
            }
            if ((uint64_t)W * (uint64_t)H > (uint64_t)Q4_PDF_MAX_PIXELS) return Q4_OCR_ERR_FORMAT;
            for (uint32_t c = 0u; c < ncomp; c++) {
                comp[c].id     = seg[6u + c * 3u];
                const uint8_t hv = seg[7u + c * 3u];
                comp[c].h_samp = (uint8_t)(hv >> 4);
                comp[c].v_samp = (uint8_t)(hv & 0x0Fu);
                comp[c].q_sel  = seg[8u + c * 3u];
                for (uint32_t prev = 0u; prev < c; prev++) {
                    if (comp[prev].id == comp[c].id) return Q4_OCR_ERR_FORMAT;
                }
                const uint8_t max_samp = (ncomp == 1u) ? 4u : 2u;
                if (comp[c].h_samp == 0u || comp[c].h_samp > max_samp ||
                    comp[c].v_samp == 0u || comp[c].v_samp > max_samp ||
                    comp[c].q_sel >= 4u) {
                    return Q4_OCR_ERR_UNSUP;
                }
            }
            if (ncomp == 1u) {
                /* ITU-T T.81 §A.2.2: single-component non-interleaved scan always uses 1x1 MCU */
                comp[0].h_samp = 1u;
                comp[0].v_samp = 1u;
            }
        } else if (marker == 0xC2u) {
            return Q4_OCR_ERR_UNSUP; /* Progressive JPEG not needed for baseline scan decode */
        } else if (marker == 0xDAu) { /* SOS */
            if (W == 0u || H == 0u || slen < 1u + (size_t)ncomp * 2u + 3u) return Q4_OCR_ERR_FORMAT;
            const uint8_t ns = seg[0];
            if (ns != ncomp) return Q4_OCR_ERR_UNSUP;
            bool seen_in_sos[4] = { false, false, false, false };
            for (uint32_t i = 0u; i < ns; i++) {
                const uint8_t cs = seg[1u + i * 2u];
                const uint8_t td_ta = seg[2u + i * 2u];
                bool matched = false;
                for (uint32_t c = 0u; c < ncomp; c++) {
                    if (comp[c].id == cs) {
                        if (seen_in_sos[c]) return Q4_OCR_ERR_FORMAT; /* Duplicate SOS component */
                        comp[c].dc_sel = (uint8_t)(td_ta >> 4);
                        comp[c].ac_sel = (uint8_t)(td_ta & 0x0Fu);
                        if (comp[c].dc_sel >= 4u || comp[c].ac_sel >= 4u) return Q4_OCR_ERR_FORMAT;
                        seen_in_sos[c] = true;
                        sos_order[i]   = c;
                        matched = true;
                        break;
                    }
                }
                if (!matched) return Q4_OCR_ERR_FORMAT;
            }
            sos_data_pos = pos + seg_len;
            break;
        }
        pos += seg_len;
    }

    if (W == 0u || H == 0u || sos_data_pos == 0u || sos_data_pos >= jpg_len) {
        return Q4_OCR_ERR_FORMAT;
    }
    uint32_t h_max = 1u, v_max = 1u;
    for (uint32_t c = 0u; c < ncomp; c++) {
        if (!qvalid[comp[c].q_sel] || !dc_ht[comp[c].dc_sel].valid || !ac_ht[comp[c].ac_sel].valid) {
            return Q4_OCR_ERR_FORMAT;
        }
        if (comp[c].h_samp > h_max) h_max = comp[c].h_samp;
        if (comp[c].v_samp > v_max) v_max = comp[c].v_samp;
    }

    uint8_t *rgba = (uint8_t *)malloc((size_t)W * (size_t)H * 4u);
    if (!rgba) return Q4_OCR_ERR_OOM;

    const uint32_t mcu_w = h_max * 8u;
    const uint32_t mcu_h = v_max * 8u;
    const uint32_t mcu_cols = (W + mcu_w - 1u) / mcu_w;
    const uint32_t mcu_rows = (H + mcu_h - 1u) / mcu_h;

    jpg_bs_t bs;
    memset(&bs, 0, sizeof(bs));
    bs.src = jpg_bytes;
    bs.len = jpg_len;
    bs.pos = sos_data_pos;

    uint32_t mcu_count = 0u;
    uint8_t cbuf[3][16 * 16]; /* max 2x2 blocks per component */
    memset(cbuf, 0, sizeof(cbuf));

    for (uint32_t mr = 0u; mr < mcu_rows; mr++) {
        for (uint32_t mc = 0u; mc < mcu_cols; mc++) {
            if (restart_interval > 0u && mcu_count > 0u && (mcu_count % restart_interval) == 0u) {
                bs.cnt = 0;
                bs.eof = false;
                for (uint32_t c = 0u; c < ncomp; c++) comp[c].dc_pred = 0;
                while (bs.pos + 1u < bs.len && bs.src[bs.pos] == 0xFFu && bs.src[bs.pos + 1u] == 0xFFu) {
                    bs.pos++;
                }
                if (bs.pos + 1u < bs.len && bs.src[bs.pos] == 0xFFu &&
                    bs.src[bs.pos + 1u] >= 0xD0u && bs.src[bs.pos + 1u] <= 0xD7u) {
                    bs.pos += 2u;
                }
            }
            mcu_count++;

            for (uint32_t si = 0u; si < ncomp; si++) {
                const uint32_t c = sos_order[si];
                const uint32_t hs = comp[c].h_samp;
                const uint32_t vs = comp[c].v_samp;
                const uint16_t *qt = qtbl[comp[c].q_sel];
                const jpg_huff_t *dch = &dc_ht[comp[c].dc_sel];
                const jpg_huff_t *ach = &ac_ht[comp[c].ac_sel];

                for (uint32_t bv = 0u; bv < vs; bv++) {
                    for (uint32_t bh = 0u; bh < hs; bh++) {
                        float zz[64];
                        memset(zz, 0, sizeof(zz));
                        int t = jpg_huff_decode(&bs, dch);
                        if (t < 0 || t > 11 || bs.eof) { free(rgba); return Q4_OCR_ERR_FORMAT; }
                        int32_t diff_bits = jpg_bs_read_bits(&bs, t);
                        if (bs.eof) { free(rgba); return Q4_OCR_ERR_FORMAT; }
                        int32_t diff = jpg_extend(diff_bits, t);
                        int64_t next_dc = (int64_t)comp[c].dc_pred + (int64_t)diff;
                        if (next_dc < -65536) next_dc = -65536;
                        else if (next_dc > 65535) next_dc = 65535;
                        comp[c].dc_pred = (int32_t)next_dc;
                        zz[0] = (float)comp[c].dc_pred * (float)qt[0];

                        int k = 1;
                        while (k < 64) {
                            int rs = jpg_huff_decode(&bs, ach);
                            if (rs < 0 || bs.eof) { free(rgba); return Q4_OCR_ERR_FORMAT; }
                            if (rs == 0x00) break; /* EOB */
                            const int run = (rs >> 4) & 0x0F;
                            const int sz  = rs & 0x0F;
                            if (rs == 0xF0) { k += 16; continue; }
                            if (sz > 11) { free(rgba); return Q4_OCR_ERR_FORMAT; }
                            k += run;
                            if (k >= 64) break;
                            int32_t ac_bits = jpg_bs_read_bits(&bs, sz);
                            if (bs.eof) { free(rgba); return Q4_OCR_ERR_FORMAT; }
                            int32_t ac = jpg_extend(ac_bits, sz);
                            zz[k] = (float)ac * (float)qt[k];
                            k++;
                        }

                        uint8_t blk[64];
                        jpg_idct_8x8(zz, blk);
                        const uint32_t cw = hs * 8u;
                        for (uint32_t y = 0u; y < 8u; y++) {
                            memcpy(cbuf[c] + (bv * 8u + y) * cw + bh * 8u, blk + y * 8u, 8u);
                        }
                    }
                }
            }

            /* Write MCU into output RGBA buffer */
            for (uint32_t py = 0u; py < mcu_h; py++) {
                const uint32_t iy = mr * mcu_h + py;
                if (iy >= H) break;
                for (uint32_t px = 0u; px < mcu_w; px++) {
                    const uint32_t ix = mc * mcu_w + px;
                    if (ix >= W) break;
                    uint8_t *dst = rgba + ((size_t)iy * (size_t)W + (size_t)ix) * 4u;
                    if (ncomp == 1u) {
                        const uint8_t g = cbuf[0][py * (comp[0].h_samp * 8u) + px];
                        dst[0] = g; dst[1] = g; dst[2] = g; dst[3] = 255u;
                    } else {
                        const uint32_t yx = (px * comp[0].h_samp) / h_max;
                        const uint32_t yy = (py * comp[0].v_samp) / v_max;
                        const uint32_t bx = (px * comp[1].h_samp) / h_max;
                        const uint32_t by = (py * comp[1].v_samp) / v_max;
                        const uint32_t rx = (px * comp[2].h_samp) / h_max;
                        const uint32_t ry = (py * comp[2].v_samp) / v_max;
                        const float Y  = (float)cbuf[0][yy * (comp[0].h_samp * 8u) + yx];
                        const float Cb = (float)cbuf[1][by * (comp[1].h_samp * 8u) + bx] - 128.0f;
                        const float Cr = (float)cbuf[2][ry * (comp[2].h_samp * 8u) + rx] - 128.0f;
                        dst[0] = clamp_u8_f(Y + 1.402f * Cr);
                        dst[1] = clamp_u8_f(Y - 0.344136f * Cb - 0.714136f * Cr);
                        dst[2] = clamp_u8_f(Y + 1.772f * Cb);
                        dst[3] = 255u;
                    }
                }
            }
        }
    }

    *out_rgba = rgba;
    *out_w    = W;
    *out_h    = H;
    return Q4_OCR_OK;
}

/* =========================================================================
 * 4. UTF-8 / Combining-Diacritic / Dense CID Table & /ToUnicode CMap
 * ========================================================================= */

static size_t pdf_utf8_next(const char *s, size_t len, size_t pos, uint32_t *out_cp) {
    const uint8_t b0 = (uint8_t)s[pos];
    if (b0 < 0x80u) {
        *out_cp = b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 2u <= len) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x1Fu)) << 6) | (uint32_t)(b1 & 0x3Fu);
            if (cp >= 0x80u) {
                *out_cp = cp;
                return 2u;
            }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 3u <= len) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        const uint8_t b2 = (uint8_t)s[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x0Fu)) << 12) |
                                (((uint32_t)(b1 & 0x3Fu)) << 6)  |
                                (uint32_t)(b2 & 0x3Fu);
            if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) {
                *out_cp = cp;
                return 3u;
            }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 4u <= len) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        const uint8_t b2 = (uint8_t)s[pos + 2u];
        const uint8_t b3 = (uint8_t)s[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x07u)) << 18) |
                                (((uint32_t)(b1 & 0x3Fu)) << 12) |
                                (((uint32_t)(b2 & 0x3Fu)) << 6)  |
                                (uint32_t)(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                *out_cp = cp;
                return 4u;
            }
        }
    }
    *out_cp = 0xFFFDu;
    return 1u;
}

static bool pbuf_append_utf8_cp(pdf_buf_t *b, uint32_t cp) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) cp = 0xFFFDu;
    if (cp < 0x80u) {
        return pbuf_append_byte(b, (uint8_t)cp);
    } else if (cp < 0x800u) {
        uint8_t u[2] = { (uint8_t)(0xC0u | (cp >> 6)), (uint8_t)(0x80u | (cp & 0x3Fu)) };
        return pbuf_append_bytes(b, u, 2u);
    } else if (cp < 0x10000u) {
        uint8_t u[3] = {
            (uint8_t)(0xE0u | (cp >> 12)),
            (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)),
            (uint8_t)(0x80u | (cp & 0x3Fu))
        };
        return pbuf_append_bytes(b, u, 3u);
    } else {
        uint8_t u[4] = {
            (uint8_t)(0xF0u | (cp >> 18)),
            (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu)),
            (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)),
            (uint8_t)(0x80u | (cp & 0x3Fu))
        };
        return pbuf_append_bytes(b, u, 4u);
    }
}

/* Detect Adobe APP14 CMYK/YCCK marker (defaulting to Adobe inverted CMYK per PDF 1.4 §8.9.5) */
static bool jpeg_cmyk_needs_invert_decode(const uint8_t *jpg_bytes, size_t jpg_len) {
    size_t pos = 2u;
    while (pos + 1u < jpg_len) {
        if (jpg_bytes[pos] != 0xFFu) { pos++; continue; }
        while (pos < jpg_len && jpg_bytes[pos] == 0xFFu) pos++;
        if (pos >= jpg_len) break;
        const uint8_t marker = jpg_bytes[pos++];
        if (marker == 0x00u || marker == 0x01u || (marker >= 0xD0u && marker <= 0xD8u)) continue;
        if (marker == 0xD9u || marker == 0xDAu) break;
        if (pos + 2u > jpg_len) break;
        const uint16_t seg_len = rd_be16(jpg_bytes + pos);
        if (seg_len < 2u || pos + seg_len > jpg_len) break;
        if (marker == 0xEEu && seg_len >= 14u && memcmp(jpg_bytes + pos + 2u, "Adobe", 5u) == 0) {
            const uint8_t transform = jpg_bytes[pos + 13u];
            return (transform == 0u || transform == 2u);
        }
        pos += seg_len;
    }
    /* Standard Adobe / libjpeg 4-component CMYK JPEGs store inverted CMYK samples */
    return true;
}

/* Arabic Tashkeel, Dagger Alef, Quranic annotations, and Unicode combining marks (zero-width in /W!) */
static bool pdf_is_combining_mark(uint32_t cp) {
    if (cp >= 0x064Bu && cp <= 0x065Fu) return true; /* Fathatan..Wavy Hamza Below (Tashkeel + Shadda + Sukun) */
    if (cp == 0x0670u)                 return true; /* Superscript Alef (Dagger Alef ٰ) */
    if (cp >= 0x0610u && cp <= 0x061Au) return true; /* Arabic honorific & small marks */
    if (cp >= 0x06D6u && cp <= 0x06DCu) return true; /* Quranic stop/annotation marks */
    if (cp >= 0x06DFu && cp <= 0x06E4u) return true; /* Small high rounded zero, madda, etc. */
    if (cp >= 0x06E7u && cp <= 0x06E8u) return true; /* Small high yeh / noon */
    if (cp >= 0x06EAu && cp <= 0x06EDu) return true; /* Empty centre low/high stop & small low meem */
    if (cp >= 0x0300u && cp <= 0x036Fu) return true; /* Combining Diacritical Marks */
    if (cp >= 0xFE00u && cp <= 0xFE0Fu) return true; /* Variation Selectors */
    if (cp == 0x200Cu || cp == 0x200Du) return true; /* ZWNJ / ZWJ */
    return false;
}

typedef struct pdf_cid_table {
    uint32_t *cps;   /* cps[cid - 1] = Unicode codepoint (cid starts at 1, never 0/.notdef!) */
    uint32_t  count;
    uint32_t  cap;
} pdf_cid_table_t;

static void cid_table_free(pdf_cid_table_t *t) {
    free(t->cps);
    t->cps   = NULL;
    t->count = 0u;
    t->cap   = 0u;
}

static uint16_t cid_table_intern(pdf_cid_table_t *t, uint32_t cp) {
    if (cp == 0u || cp > 0x10FFFFu) cp = 0xFFFDu;
    for (uint32_t i = 0u; i < t->count; i++) {
        if (t->cps[i] == cp) return (uint16_t)(i + 1u);
    }
    if (t->count >= Q4_PDF_MAX_UNI_GLYPHS) return 1u;
    if (t->count >= t->cap) {
        uint32_t ncap = t->cap ? (t->cap * 2u) : 128u;
        if (ncap > Q4_PDF_MAX_UNI_GLYPHS) ncap = Q4_PDF_MAX_UNI_GLYPHS;
        uint32_t *nc = (uint32_t *)realloc(t->cps, (size_t)ncap * sizeof(uint32_t));
        if (!nc) return 0u;
        t->cps = nc;
        t->cap = ncap;
    }
    t->cps[t->count++] = cp;
    return (uint16_t)t->count;
}

static bool pbuf_append_utf16be_hex(pdf_buf_t *b, uint32_t cp) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) cp = 0xFFFDu;
    if (cp <= 0xFFFFu) {
        return pbuf_appendf(b, "%04X", (unsigned int)cp);
    }
    const uint32_t u  = cp - 0x10000u;
    const uint32_t hi = 0xD800u + (u >> 10);
    const uint32_t lo = 0xDC00u + (u & 0x3FFu);
    return pbuf_appendf(b, "%04X%04X", (unsigned int)hi, (unsigned int)lo);
}

static int build_tounicode_cmap(const pdf_cid_table_t *tbl, pdf_buf_t *out) {
    static const char k_head[] =
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\n"
        "begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /HarmonyArabicOCR-UCS def\n"
        "/CMapType 2 def\n"
        "1 begincodespacerange\n"
        "<0001> <FFFF>\n"
        "endcodespacerange\n";
    static const char k_tail[] =
        "endcmap\n"
        "CMapName currentdict /CMap defineresource pop\n"
        "end\n"
        "end\n";

    if (!pbuf_append_str(out, k_head)) return Q4_OCR_ERR_OOM;

    if (tbl->count == 0u) {
        if (!pbuf_append_str(out, "1 beginbfchar\n<0001> <0020>\nendbfchar\n")) return Q4_OCR_ERR_OOM;
    } else {
        /* Adobe Technical Note #5014 requires <= 100 entries per beginbfchar block */
        uint32_t idx = 0u;
        while (idx < tbl->count) {
            uint32_t chunk = tbl->count - idx;
            if (chunk > 100u) chunk = 100u;
            if (!pbuf_appendf(out, "%u beginbfchar\n", (unsigned int)chunk)) return Q4_OCR_ERR_OOM;
            for (uint32_t j = 0u; j < chunk; j++) {
                const uint32_t cid = idx + j + 1u;
                const uint32_t cp  = tbl->cps[idx + j];
                if (!pbuf_appendf(out, "<%04X> <", (unsigned int)cid)) return Q4_OCR_ERR_OOM;
                if (!pbuf_append_utf16be_hex(out, cp)) return Q4_OCR_ERR_OOM;
                if (!pbuf_append_str(out, ">\n")) return Q4_OCR_ERR_OOM;
            }
            if (!pbuf_append_str(out, "endbfchar\n")) return Q4_OCR_ERR_OOM;
            idx += chunk;
        }
    }

    if (!pbuf_append_str(out, k_tail)) return Q4_OCR_ERR_OOM;
    return Q4_OCR_OK;
}

/* =========================================================================
 * 5. PDF 1.4 Writer Public Entry Points
 * ========================================================================= */

int q4_ocr_export_searchable_pdf(const q4_ocr_page_result_t *res,
                                 const uint8_t *img_bytes,
                                 size_t img_len,
                                 int img_w,
                                 int img_h,
                                 const char *out_pdf_path) {
    if (!res || !img_bytes || img_len == 0u || !out_pdf_path || !out_pdf_path[0]) {
        return Q4_OCR_ERR_ARG;
    }
    if (img_w < 0 || img_h < 0) return Q4_OCR_ERR_ARG;

    /* 1. Prepare image XObject payload (raw JPEG /DCTDecode OR RGB/Gray /FlateDecode) */
    uint32_t w = (uint32_t)img_w;
    uint32_t h = (uint32_t)img_h;
    const char *color_space  = "/DeviceRGB";
    const char *decode_entry = "";
    const char *img_filter   = "/FlateDecode";
    const uint8_t *img_stream_ptr = NULL;
    size_t         img_stream_len = 0u;
    pdf_buf_t      img_flate      = { NULL, 0u, 0u, false };
    uint8_t       *tmp_rgba       = NULL;
    uint8_t       *tmp_rgb        = NULL;

    const bool raw_dims_ok = (w > 0u && h > 0u && w <= Q4_PDF_MAX_DIM && h <= Q4_PDF_MAX_DIM &&
                              (uint64_t)w * (uint64_t)h <= (uint64_t)Q4_PDF_MAX_PIXELS);
    /* Skip JPEG/PNG magic sniffing when img_len matches exact raw RGBA byte length
     * so warm parchment #FFD8xx top-left pixels never misclassify as JPEG! */
    const bool is_exact_raw_rgba = raw_dims_ok &&
                                   ((uint64_t)img_len == (uint64_t)w * (uint64_t)h * 4ULL);
    bool handled_encoded = false;

    if (!is_exact_raw_rgba && is_jpeg_magic(img_bytes, img_len)) {
        uint32_t jw = 0u, jh = 0u, jnc = 0u;
        int jrc = q4_ocr_parse_jpeg_header(img_bytes, img_len, &jw, &jh, &jnc);
        if (jrc == Q4_OCR_OK) {
            w = jw;
            h = jh;
            color_space    = (jnc == 1u) ? "/DeviceGray" : ((jnc == 4u) ? "/DeviceCMYK" : "/DeviceRGB");
            if (jnc == 4u && jpeg_cmyk_needs_invert_decode(img_bytes, img_len)) {
                decode_entry = " /Decode [1 0 1 0 1 0 1 0]";
            }
            img_filter     = "/DCTDecode";
            img_stream_ptr = img_bytes;
            img_stream_len = img_len;
            handled_encoded = true;
        } else if (!(raw_dims_ok &&
                     ((uint64_t)img_len == (uint64_t)w * (uint64_t)h * 3ULL ||
                      (uint64_t)img_len == (uint64_t)w * (uint64_t)h))) {
            return jrc;
        }
    } else if (!is_exact_raw_rgba && is_png_magic(img_bytes, img_len)) {
        uint32_t pw = 0u, ph = 0u;
        int prc = q4_ocr_decode_png_mem(img_bytes, img_len, &tmp_rgba, &pw, &ph);
        if (prc != Q4_OCR_OK || !tmp_rgba) return (prc != Q4_OCR_OK) ? prc : Q4_OCR_ERR_FORMAT;
        if (pw == 0u || ph == 0u || pw > Q4_PDF_MAX_DIM || ph > Q4_PDF_MAX_DIM ||
            (uint64_t)pw * (uint64_t)ph > (uint64_t)Q4_PDF_MAX_PIXELS) {
            free(tmp_rgba);
            return Q4_OCR_ERR_FORMAT;
        }
        w = pw;
        h = ph;
        q4_ocr_rgba_composite_white(tmp_rgba, w, h);
        const size_t n_pix = (size_t)w * (size_t)h;
        tmp_rgb = (uint8_t *)malloc(n_pix * 3u);
        if (!tmp_rgb) { free(tmp_rgba); return Q4_OCR_ERR_OOM; }
        for (size_t i = 0u; i < n_pix; i++) {
            tmp_rgb[i * 3u + 0u] = tmp_rgba[i * 4u + 0u];
            tmp_rgb[i * 3u + 1u] = tmp_rgba[i * 4u + 1u];
            tmp_rgb[i * 3u + 2u] = tmp_rgba[i * 4u + 2u];
        }
        free(tmp_rgba); tmp_rgba = NULL;
        int zrc = pdf_zlib_compress(tmp_rgb, n_pix * 3u, 3u, &img_flate);
        free(tmp_rgb); tmp_rgb = NULL;
        if (zrc != Q4_OCR_OK) { pbuf_free(&img_flate); return zrc; }
        img_stream_ptr = img_flate.data;
        img_stream_len = img_flate.len;
        handled_encoded = true;
    }

    if (!handled_encoded) {
        /* Raw pixel buffer: require valid explicit dimensions and exact byte size */
        if (!raw_dims_ok) {
            return Q4_OCR_ERR_ARG;
        }
        const uint64_t npix = (uint64_t)w * (uint64_t)h;
        if ((uint64_t)img_len == npix * 4ULL) {
            tmp_rgb = (uint8_t *)malloc((size_t)(npix * 3ULL));
            if (!tmp_rgb) return Q4_OCR_ERR_OOM;
            for (size_t i = 0u; i < (size_t)npix; i++) {
                const uint32_t a   = img_bytes[i * 4u + 3u];
                const uint32_t inv = 255u - a;
                tmp_rgb[i * 3u + 0u] = (uint8_t)((img_bytes[i * 4u + 0u] * a + 255u * inv + 127u) / 255u);
                tmp_rgb[i * 3u + 1u] = (uint8_t)((img_bytes[i * 4u + 1u] * a + 255u * inv + 127u) / 255u);
                tmp_rgb[i * 3u + 2u] = (uint8_t)((img_bytes[i * 4u + 2u] * a + 255u * inv + 127u) / 255u);
            }
            int zrc = pdf_zlib_compress(tmp_rgb, (size_t)(npix * 3ULL), 3u, &img_flate);
            free(tmp_rgb); tmp_rgb = NULL;
            if (zrc != Q4_OCR_OK) { pbuf_free(&img_flate); return zrc; }
        } else if ((uint64_t)img_len == npix * 3ULL) {
            int zrc = pdf_zlib_compress(img_bytes, img_len, 3u, &img_flate);
            if (zrc != Q4_OCR_OK) { pbuf_free(&img_flate); return zrc; }
        } else if ((uint64_t)img_len == npix) {
            int zrc = pdf_zlib_compress(img_bytes, img_len, 1u, &img_flate);
            if (zrc != Q4_OCR_OK) { pbuf_free(&img_flate); return zrc; }
            color_space = "/DeviceGray";
        } else {
            return Q4_OCR_ERR_ARG;
        }
        img_stream_ptr = img_flate.data;
        img_stream_len = img_flate.len;
    }

    /* 2. Compute upright PDF page dimensions & lossless image orientation matrix */
    const int32_t rot = (res->rotation == 90 || res->rotation == 180 || res->rotation == 270)
                      ? res->rotation : 0;
    const double page_w = (rot == 90 || rot == 270) ? (double)h : (double)w;
    const double page_h = (rot == 90 || rot == 270) ? (double)w : (double)h;

    /* 3. Build dense Unicode CID table & PDF page content stream (3 Tr invisible text) */
    pdf_cid_table_t cids = { NULL, 0u, 0u };
    pdf_buf_t content = { NULL, 0u, 0u, false };

    bool ok = true;
    if (rot == 90) {
        ok = pbuf_appendf(&content, "q 0 %.2f %.2f 0 %.2f 0 cm /Im0 Do Q\n",
                          (double)w, -(double)h, (double)h);
    } else if (rot == 180) {
        ok = pbuf_appendf(&content, "q %.2f 0 0 %.2f %.2f %.2f cm /Im0 Do Q\n",
                          -(double)w, -(double)h, (double)w, (double)h);
    } else if (rot == 270) {
        ok = pbuf_appendf(&content, "q 0 %.2f %.2f 0 0 %.2f cm /Im0 Do Q\n",
                          -(double)w, (double)h, (double)w);
    } else {
        ok = pbuf_appendf(&content, "q %.2f 0 0 %.2f 0 0 cm /Im0 Do Q\n",
                          (double)w, (double)h);
    }

    if (ok && res->lines && res->n_lines > 0u) {
        for (uint32_t i = 0u; i < res->n_lines && ok; i++) {
            const char *txt = res->lines[i].text;
            if (!txt || !txt[0]) continue;
            const size_t tlen = strlen(txt);

            /* Sanitize & clamp line bounding box into upright [0..page_w] x [0..page_h] */
            double x0 = isfinite(res->lines[i].box.x0) ? (double)res->lines[i].box.x0 : 0.0;
            double y0 = isfinite(res->lines[i].box.y0) ? (double)res->lines[i].box.y0 : 0.0;
            double x1 = isfinite(res->lines[i].box.x1) ? (double)res->lines[i].box.x1 : page_w;
            double y1 = isfinite(res->lines[i].box.y1) ? (double)res->lines[i].box.y1 : page_h;
            if (x1 < x0) { double tmp = x0; x0 = x1; x1 = tmp; }
            if (y1 < y0) { double tmp = y0; y0 = y1; y1 = tmp; }
            if (x0 < 0.0) x0 = 0.0;
            if (y0 < 0.0) y0 = 0.0;
            if (x1 > page_w) x1 = page_w;
            if (y1 > page_h) y1 = page_h;

            double box_w = x1 - x0;
            double box_h = y1 - y0;
            if (box_w < 1.0) box_w = 1.0;
            if (box_h < 1.0) box_h = 1.0;

            /* Exact PDF bottom-up baseline transform (#83 §3): with /Ascent 800 /Descent -200
             * and fs = box_h, baseline y_pdf = page_h - y1 + 0.20 * box_h aligns the glyph box
             * [y_pdf - 0.20*fs, y_pdf + 0.80*fs] exactly with [page_h - y1, page_h - y0]. */
            const double x_pdf = x0;
            const double y_pdf = page_h - y1 + 0.20 * box_h;
            const double fs    = box_h;

            /* 1. Validate UTF-8 and build logical /ActualText UTF-16BE + sanitized UTF-8 */
            pdf_buf_t clean_log = { NULL, 0u, 0u, false };
            pdf_buf_t act_hex   = { NULL, 0u, 0u, false };
            pdf_buf_t cid_hex   = { NULL, 0u, 0u, false };
            uint32_t  n_base    = 0u;
            uint32_t  n_cps     = 0u;

            for (size_t p = 0u; p < tlen; ) {
                uint32_t cp = 0u;
                size_t adv = pdf_utf8_next(txt, tlen, p, &cp);
                p += adv;
                if (cp < 0x20u && cp != 0x09u) continue;
                if (cp == 0x09u) cp = 0x20u;
                if (!pbuf_append_utf8_cp(&clean_log, cp)) { ok = false; break; }
                if (!pbuf_append_utf16be_hex(&act_hex, cp)) { ok = false; break; }
                n_cps++;
            }

            /* 2. Reorder into visual LTR cluster order (keeping LTR runs like 2026 LTR and
             *    base + combining marks attached in [base, marks...] order, #89) for Tj! */
            if (ok && n_cps > 0u) {
                if (!pbuf_append_byte(&clean_log, 0u)) {
                    ok = false;
                } else {
                    char *vis_str = q4_ocr_bidi_visual_clusters_from_logical(
                        (const char *)clean_log.data, -1);
                    if (!vis_str) {
                        ok = false;
                    } else {
                        const size_t vlen = strlen(vis_str);
                        for (size_t p = 0u; p < vlen; ) {
                            uint32_t cp = 0u;
                            p += pdf_utf8_next(vis_str, vlen, p, &cp);
                            const uint16_t cid = cid_table_intern(&cids, cp);
                            if (cid == 0u) { ok = false; break; }
                            if (!pbuf_appendf(&cid_hex, "%04X", (unsigned int)cid)) { ok = false; break; }
                            if (!pdf_is_combining_mark(cp)) n_base++;
                        }
                        free(vis_str);
                    }
                }
            }

            if (ok && n_cps > 0u && cid_hex.len > 0u) {
                if (n_base == 0u) n_base = 1u;
                /* Each non-combining glyph has /DW 600 (0.6 em); scale horizontally to match box_w */
                const double unscaled_w = (double)n_base * 0.6 * fs;
                double tz = (unscaled_w > 1e-6) ? (100.0 * box_w / unscaled_w) : 100.0;
                if (tz < 1.0)     tz = 1.0;
                if (tz > 10000.0) tz = 10000.0;

                /* ISO 32000-1 §14.9.4: /ActualText marked-content wraps Tj INSIDE BT ... ET */
                ok = ok && pbuf_appendf(&content,
                                        "BT\n3 Tr\n/F1 %.2f Tf\n%.2f Tz\n1 0 0 1 %.2f %.2f Tm\n",
                                        fs, tz, x_pdf, y_pdf);
                ok = ok && pbuf_append_str(&content, "/Span << /ActualText <FEFF");
                ok = ok && pbuf_append_bytes(&content, act_hex.data, act_hex.len);
                ok = ok && pbuf_append_str(&content, "> >> BDC\n<");
                ok = ok && pbuf_append_bytes(&content, cid_hex.data, cid_hex.len);
                ok = ok && pbuf_append_str(&content, "> Tj\nEMC\nET\n");
            }
            pbuf_free(&clean_log);
            pbuf_free(&cid_hex);
            pbuf_free(&act_hex);
        }
    }

    /* 4. Build /ToUnicode CMap stream & zero-width /W array for combining marks */
    pdf_buf_t cmap = { NULL, 0u, 0u, false };
    pdf_buf_t w_arr = { NULL, 0u, 0u, false };
    if (ok) {
        if (build_tounicode_cmap(&cids, &cmap) != Q4_OCR_OK) ok = false;
    }
    if (ok) {
        ok = pbuf_append_str(&w_arr, "[");
        for (uint32_t i = 0u; i < cids.count && ok; i++) {
            if (pdf_is_combining_mark(cids.cps[i])) {
                ok = pbuf_appendf(&w_arr, "%u [0] ", (unsigned int)(i + 1u));
            }
        }
        ok = ok && pbuf_append_str(&w_arr, "]");
    }

    /* 5. Assemble complete PDF 1.4 document with exact byte offsets for xref */
    pdf_buf_t pdf = { NULL, 0u, 0u, false };
    size_t obj_off[9];
    memset(obj_off, 0, sizeof(obj_off));

    if (ok) {
        static const uint8_t k_pdf_hdr[15] = {
            '%', 'P', 'D', 'F', '-', '1', '.', '4', '\n',
            '%', 0xE2u, 0xE3u, 0xCFu, 0xD3u, '\n'
        };
        ok = pbuf_append_bytes(&pdf, k_pdf_hdr, sizeof(k_pdf_hdr));

        /* Obj 1: Catalog */
        obj_off[1] = pdf.len;
        ok = ok && pbuf_append_str(&pdf,
            "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");

        /* Obj 2: Pages */
        obj_off[2] = pdf.len;
        ok = ok && pbuf_append_str(&pdf,
            "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");

        /* Obj 3: Page */
        obj_off[3] = pdf.len;
        ok = ok && pbuf_appendf(&pdf,
            "3 0 obj\n"
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f]\n"
            "   /Resources << /XObject << /Im0 4 0 R >> /Font << /F1 5 0 R >> >>\n"
            "   /Contents 8 0 R >>\n"
            "endobj\n",
            page_w, page_h);

        /* Obj 4: Scanned Page Image XObject */
        obj_off[4] = pdf.len;
        ok = ok && pbuf_appendf(&pdf,
            "4 0 obj\n"
            "<< /Type /XObject /Subtype /Image /Width %u /Height %u\n"
            "   /ColorSpace %s%s /BitsPerComponent 8 /Filter %s /Length %zu >>\n"
            "stream\n",
            (unsigned int)w, (unsigned int)h, color_space, decode_entry, img_filter, img_stream_len);
        ok = ok && pbuf_append_bytes(&pdf, img_stream_ptr, img_stream_len);
        ok = ok && pbuf_append_str(&pdf, "\nendstream\nendobj\n");

        /* Obj 5: Type0 Composite Font (/Identity-H + /ToUnicode) */
        obj_off[5] = pdf.len;
        ok = ok && pbuf_append_str(&pdf,
            "5 0 obj\n"
            "<< /Type /Font /Subtype /Type0 /BaseFont /HarmonyArabicOCR\n"
            "   /Encoding /Identity-H /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>\n"
            "endobj\n");

        /* Obj 6: CIDFontType2 with /DW 600 and /W zero-width combining marks */
        obj_off[6] = pdf.len;
        ok = ok && pbuf_append_str(&pdf,
            "6 0 obj\n"
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /HarmonyArabicOCR\n"
            "   /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >>\n"
            "   /FontDescriptor << /Type /FontDescriptor /FontName /HarmonyArabicOCR\n"
            "                      /Flags 4 /FontBBox [0 -250 1000 1000] /ItalicAngle 0\n"
            "                      /Ascent 800 /Descent -200 /CapHeight 700 /StemV 80 >>\n"
            "   /DW 600 /W ");
        ok = ok && pbuf_append_bytes(&pdf, w_arr.data, w_arr.len);
        ok = ok && pbuf_append_str(&pdf, " /CIDToGIDMap /Identity >>\nendobj\n");

        /* Obj 7: /ToUnicode CMap */
        obj_off[7] = pdf.len;
        ok = ok && pbuf_appendf(&pdf,
            "7 0 obj\n<< /Length %zu >>\nstream\n", cmap.len);
        ok = ok && pbuf_append_bytes(&pdf, cmap.data, cmap.len);
        ok = ok && pbuf_append_str(&pdf, "endstream\nendobj\n");

        /* Obj 8: Page Content Stream */
        obj_off[8] = pdf.len;
        ok = ok && pbuf_appendf(&pdf,
            "8 0 obj\n<< /Length %zu >>\nstream\n", content.len);
        ok = ok && pbuf_append_bytes(&pdf, content.data, content.len);
        ok = ok && pbuf_append_str(&pdf, "endstream\nendobj\n");

        /* Byte-accurate xref table (exact 20 bytes per entry per PDF 1.4 §3.4.3) */
        const size_t xref_off = pdf.len;
        ok = ok && pbuf_append_str(&pdf, "xref\n0 9\n0000000000 65535 f \n");
        for (int i = 1; i <= 8 && ok; i++) {
            ok = pbuf_appendf(&pdf, "%010zu 00000 n \n", obj_off[i]);
        }
        ok = ok && pbuf_appendf(&pdf,
            "trailer\n<< /Size 9 /Root 1 0 R >>\nstartxref\n%zu\n%%%%EOF\n",
            xref_off);
    }

    cid_table_free(&cids);
    pbuf_free(&content);
    pbuf_free(&cmap);
    pbuf_free(&w_arr);
    pbuf_free(&img_flate);

    if (!ok || pdf.oom) {
        pbuf_free(&pdf);
        return Q4_OCR_ERR_OOM;
    }

    FILE *fp = fopen(out_pdf_path, "wb");
    if (!fp) {
        pbuf_free(&pdf);
        return Q4_OCR_ERR_IO;
    }
    const size_t wrote = fwrite(pdf.data, 1u, pdf.len, fp);
    const int    crc   = fclose(fp);
    const size_t need  = pdf.len;
    pbuf_free(&pdf);
    if (wrote != need || crc != 0) {
        (void)remove(out_pdf_path);
        return Q4_OCR_ERR_IO;
    }
    return Q4_OCR_OK;
}

int q4_ocr_recognize_and_export_pdf(q4_ocr_engine_t *eng,
                                    const uint8_t *img_bytes,
                                    size_t img_len,
                                    bool auto_orient,
                                    const char *out_pdf_path) {
    if (!eng || !img_bytes || img_len == 0u || !out_pdf_path || !out_pdf_path[0]) {
        return Q4_OCR_ERR_ARG;
    }

    uint8_t *rgba = NULL;
    uint32_t w = 0u, h = 0u;
    int rc = Q4_OCR_ERR_FORMAT;
    bool embed_orig_jpeg = false;

    if (is_png_magic(img_bytes, img_len)) {
        rc = q4_ocr_decode_png_mem(img_bytes, img_len, &rgba, &w, &h);
    } else if (is_jpeg_magic(img_bytes, img_len)) {
        rc = q4_ocr_decode_jpeg_mem(img_bytes, img_len, &rgba, &w, &h);
        embed_orig_jpeg = true;
    } else {
        return Q4_OCR_ERR_FORMAT;
    }
    if (rc != Q4_OCR_OK || !rgba) {
        free(rgba);
        return (rc != Q4_OCR_OK) ? rc : Q4_OCR_ERR_FORMAT;
    }

    q4_ocr_page_result_t page;
    memset(&page, 0, sizeof(page));
    rc = q4_ocr_recognize_page_rgba(eng, rgba, w, h, auto_orient, &page);
    if (rc != Q4_OCR_OK) {
        q4_ocr_page_result_free(&page);
        free(rgba);
        return rc;
    }

    /* For JPEG scans, embed original raw JPEG bytes verbatim (/DCTDecode, zero recompression!);
     * for PNG scans, embed already-decoded RGBA directly (avoiding double PNG decode!). */
    if (embed_orig_jpeg) {
        rc = q4_ocr_export_searchable_pdf(&page, img_bytes, img_len, (int)w, (int)h, out_pdf_path);
    } else {
        rc = q4_ocr_export_searchable_pdf(&page, rgba, (size_t)w * (size_t)h * 4u,
                                          (int)w, (int)h, out_pdf_path);
    }

    q4_ocr_page_result_free(&page);
    free(rgba);
    return rc;
}

/* =========================================================================
 * 6. Q4VLOCR Native [0, 1000) Grounding BBox + Markdown/HTML Table Bridge
 *    Self-contained additive bridge into Searchable PDF 1.4 (0 legacy diffs!)
 * ========================================================================= */

static bool vlocr_is_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static bool vlocr_ascii_ieq_n(const char *a, const char *b, size_t n) {
    for (size_t i = 0u; i < n; i++) {
        const unsigned char ca = (unsigned char)a[i];
        const unsigned char cb = (unsigned char)b[i];
        if (ca == 0u || cb == 0u) return ca == cb;
        if (tolower(ca) != tolower(cb)) return false;
    }
    return true;
}

static bool vlocr_sb_append_utf8(pdf_buf_t *b, uint32_t cp) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) cp = 0xFFFDu;
    if (cp < 0x80u) {
        return pbuf_append_byte(b, (uint8_t)cp);
    }
    if (cp < 0x800u) {
        uint8_t tmp[2] = {
            (uint8_t)(0xC0u | (cp >> 6u)),
            (uint8_t)(0x80u | (cp & 0x3Fu))
        };
        return pbuf_append_bytes(b, tmp, 2u);
    }
    if (cp < 0x10000u) {
        uint8_t tmp[3] = {
            (uint8_t)(0xE0u | (cp >> 12u)),
            (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu)),
            (uint8_t)(0x80u | (cp & 0x3Fu))
        };
        return pbuf_append_bytes(b, tmp, 3u);
    }
    uint8_t tmp[4] = {
        (uint8_t)(0xF0u | (cp >> 18u)),
        (uint8_t)(0x80u | ((cp >> 12u) & 0x3Fu)),
        (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu)),
        (uint8_t)(0x80u | (cp & 0x3Fu))
    };
    return pbuf_append_bytes(b, tmp, 4u);
}

static char *vlocr_strdup_trimmed(const char *s, size_t len) {
    size_t a = 0u, e = len;
    while (a < e && vlocr_is_space((unsigned char)s[a])) a++;
    while (e > a && vlocr_is_space((unsigned char)s[e - 1u])) e--;
    const size_t n = e - a;
    char *out = (char *)malloc(n + 1u);
    if (!out) return NULL;
    if (n > 0u) memcpy(out, s + a, n);
    out[n] = '\0';
    return out;
}

/* Decode HTML entity starting at '&'; returns bytes consumed (0 if not recognized) */
static size_t vlocr_decode_html_entity(const char *s, size_t rem, uint32_t *out_cp) {
    if (rem < 3u || s[0] != '&') return 0u;
    size_t semi = 1u;
    while (semi < rem && semi <= 10u && s[semi] != ';') semi++;
    if (semi >= rem || s[semi] != ';') return 0u;
    const size_t elen = semi - 1u;
    const char *ent = s + 1u;
    if (elen == 3u && vlocr_ascii_ieq_n(ent, "amp", 3u))  { *out_cp = '&'; return semi + 1u; }
    if (elen == 2u && vlocr_ascii_ieq_n(ent, "lt", 2u))   { *out_cp = '<'; return semi + 1u; }
    if (elen == 2u && vlocr_ascii_ieq_n(ent, "gt", 2u))   { *out_cp = '>'; return semi + 1u; }
    if (elen == 4u && vlocr_ascii_ieq_n(ent, "quot", 4u)) { *out_cp = '"'; return semi + 1u; }
    if (elen == 4u && vlocr_ascii_ieq_n(ent, "apos", 4u)) { *out_cp = '\''; return semi + 1u; }
    if (elen == 4u && vlocr_ascii_ieq_n(ent, "nbsp", 4u)) { *out_cp = ' '; return semi + 1u; }
    if (elen >= 2u && ent[0] == '#') {
        uint32_t val = 0u;
        size_t i = 1u;
        if (elen >= 3u && (ent[1] == 'x' || ent[1] == 'X')) {
            i = 2u;
            for (; i < elen; i++) {
                const unsigned char ch = (unsigned char)ent[i];
                uint32_t d = 0u;
                if (ch >= '0' && ch <= '9') d = (uint32_t)(ch - '0');
                else if (ch >= 'a' && ch <= 'f') d = 10u + (uint32_t)(ch - 'a');
                else if (ch >= 'A' && ch <= 'F') d = 10u + (uint32_t)(ch - 'A');
                else return 0u;
                val = (val << 4u) | d;
                if (val > 0x10FFFFu) return 0u;
            }
        } else {
            for (; i < elen; i++) {
                if (ent[i] < '0' || ent[i] > '9') return 0u;
                val = val * 10u + (uint32_t)(ent[i] - '0');
                if (val > 0x10FFFFu) return 0u;
            }
        }
        if (val > 0u) {
            *out_cp = val;
            return semi + 1u;
        }
    }
    return 0u;
}

static bool vlocr_is_md_table_sep_line(const char *line, size_t len) {
    bool has_dash = false;
    for (size_t i = 0u; i < len; i++) {
        const unsigned char c = (unsigned char)line[i];
        if (c == '-') { has_dash = true; continue; }
        if (c == '|' || c == ':' || c == ' ' || c == '\t' || c == '\r') continue;
        return false;
    }
    return has_dash;
}

int q4_vlocr_parse_table_to_text(const char *markup_utf8, char **out_plain_utf8) {
    if (out_plain_utf8) *out_plain_utf8 = NULL;
    if (!markup_utf8 || !out_plain_utf8) return Q4_OCR_ERR_ARG;

    const size_t len = strlen(markup_utf8);
    pdf_buf_t out = { NULL, 0u, 0u, false };

    /* Detect HTML tags vs Markdown/plain text */
    bool has_html_table = false;
    for (size_t i = 0u; i + 3u < len; i++) {
        if (markup_utf8[i] == '<' &&
            (vlocr_ascii_ieq_n(markup_utf8 + i + 1u, "tr", 2u) ||
             vlocr_ascii_ieq_n(markup_utf8 + i + 1u, "td", 2u) ||
             vlocr_ascii_ieq_n(markup_utf8 + i + 1u, "th", 2u) ||
             vlocr_ascii_ieq_n(markup_utf8 + i + 1u, "table", 5u))) {
            has_html_table = true;
            break;
        }
    }

    if (has_html_table) {
        bool in_cell = false;
        bool row_has_cell = false;
        for (size_t i = 0u; i < len && !out.oom; ) {
            if (markup_utf8[i] == '<') {
                size_t close = i + 1u;
                while (close < len && markup_utf8[close] != '>') close++;
                if (close < len) {
                    const char *tag = markup_utf8 + i + 1u;
                    const size_t tlen = close - (i + 1u);
                    bool is_end = (tlen > 0u && tag[0] == '/');
                    if (is_end) { tag++; }
                    const size_t nlen = is_end ? (tlen - 1u) : tlen;
                    if (!is_end && nlen >= 2u &&
                        (vlocr_ascii_ieq_n(tag, "td", 2u) || vlocr_ascii_ieq_n(tag, "th", 2u)) &&
                        (nlen == 2u || vlocr_is_space((unsigned char)tag[2]) || tag[2] == '/')) {
                        if (row_has_cell) (void)pbuf_append_byte(&out, '\t');
                        in_cell = true;
                        row_has_cell = true;
                    } else if (is_end && nlen >= 2u &&
                               (vlocr_ascii_ieq_n(tag, "td", 2u) || vlocr_ascii_ieq_n(tag, "th", 2u))) {
                        in_cell = false;
                    } else if (is_end && nlen >= 2u && vlocr_ascii_ieq_n(tag, "tr", 2u)) {
                        if (row_has_cell) (void)pbuf_append_byte(&out, '\n');
                        row_has_cell = false;
                        in_cell = false;
                    } else if (!is_end && nlen >= 2u && vlocr_ascii_ieq_n(tag, "br", 2u)) {
                        (void)pbuf_append_byte(&out, ' ');
                    }
                    i = close + 1u;
                    continue;
                }
            }
            if (!in_cell && vlocr_is_space((unsigned char)markup_utf8[i])) {
                i++;
                continue;
            }
            if (markup_utf8[i] == '&') {
                uint32_t cp = 0u;
                const size_t used = vlocr_decode_html_entity(markup_utf8 + i, len - i, &cp);
                if (used > 0u) {
                    (void)vlocr_sb_append_utf8(&out, cp);
                    i += used;
                    continue;
                }
            }
            const unsigned char c = (unsigned char)markup_utf8[i++];
            if (c == '\r' || c == '\n') {
                if (out.len > 0u && out.data[out.len - 1u] != ' ' && out.data[out.len - 1u] != '\t') {
                    (void)pbuf_append_byte(&out, ' ');
                }
            } else {
                (void)pbuf_append_byte(&out, c);
            }
        }
    } else {
        /* Markdown pipe tables, headings, bold/italic markers, or plain UTF-8 text */
        size_t pos = 0u;
        while (pos < len && !out.oom) {
            size_t nl = pos;
            while (nl < len && markup_utf8[nl] != '\n') nl++;
            size_t llen = nl - pos;
            if (llen > 0u && markup_utf8[pos + llen - 1u] == '\r') llen--;
            const char *line = markup_utf8 + pos;
            pos = (nl < len) ? (nl + 1u) : len;

            size_t a = 0u;
            while (a < llen && vlocr_is_space((unsigned char)line[a])) a++;
            size_t e = llen;
            while (e > a && vlocr_is_space((unsigned char)line[e - 1u])) e--;
            if (a >= e) continue;

            if (vlocr_is_md_table_sep_line(line + a, e - a)) continue;

            /* Strip Markdown heading prefix (# .. ###### ) */
            if (line[a] == '#') {
                size_t h = a;
                while (h < e && line[h] == '#') h++;
                if (h < e && line[h] == ' ') {
                    a = h + 1u;
                    while (a < e && line[a] == ' ') a++;
                }
            }

            if (out.len > 0u) (void)pbuf_append_byte(&out, '\n');

            /* Markdown pipe table row: split cells cleanly with tab */
            if (line[a] == '|' && line[e - 1u] == '|' && e - a >= 2u) {
                size_t cpos = a + 1u;
                size_t cend = e - 1u;
                bool first_cell = true;
                while (cpos <= cend && !out.oom) {
                    size_t bar = cpos;
                    while (bar < cend && line[bar] != '|') bar++;
                    size_t ca = cpos, ce = bar;
                    while (ca < ce && vlocr_is_space((unsigned char)line[ca])) ca++;
                    while (ce > ca && vlocr_is_space((unsigned char)line[ce - 1u])) ce--;
                    if (!first_cell) (void)pbuf_append_byte(&out, '\t');
                    first_cell = false;
                    for (size_t k = ca; k < ce; k++) {
                        if (line[k] == '*' && k + 1u < ce && line[k + 1u] == '*') { k++; continue; }
                        (void)pbuf_append_byte(&out, (uint8_t)line[k]);
                    }
                    if (bar >= cend) break;
                    cpos = bar + 1u;
                }
            } else {
                for (size_t k = a; k < e && !out.oom; k++) {
                    if (line[k] == '*' && k + 1u < e && line[k + 1u] == '*') { k++; continue; }
                    (void)pbuf_append_byte(&out, (uint8_t)line[k]);
                }
            }
        }
    }

    if (out.oom) { pbuf_free(&out); return Q4_OCR_ERR_OOM; }
    char *trimmed = vlocr_strdup_trimmed(out.data ? (const char *)out.data : "", out.len);
    pbuf_free(&out);
    if (!trimmed) return Q4_OCR_ERR_OOM;
    *out_plain_utf8 = trimmed;
    return Q4_OCR_OK;
}

static q4_vlocr_block_type_t vlocr_classify_type(const char *type_str, const char *raw_text) {
    if (type_str && type_str[0]) {
        const size_t n = strlen(type_str);
        if ((n >= 5u && vlocr_ascii_ieq_n(type_str, "title", 5u)) ||
            (n >= 4u && vlocr_ascii_ieq_n(type_str, "head", 4u))) return Q4_VLOCR_BLK_HEADING;
        if (n >= 5u && vlocr_ascii_ieq_n(type_str, "table", 5u)) return Q4_VLOCR_BLK_TABLE;
        if ((n >= 4u && vlocr_ascii_ieq_n(type_str, "form", 4u)) ||
            (n >= 4u && vlocr_ascii_ieq_n(type_str, "math", 4u)) ||
            (n >= 5u && vlocr_ascii_ieq_n(type_str, "equat", 5u))) return Q4_VLOCR_BLK_FORMULA;
        if (n >= 4u && vlocr_ascii_ieq_n(type_str, "list", 4u)) return Q4_VLOCR_BLK_LIST;
        if (n >= 7u && vlocr_ascii_ieq_n(type_str, "caption", 7u)) return Q4_VLOCR_BLK_CAPTION;
    }
    if (raw_text) {
        const size_t rlen = strlen(raw_text);
        if (strstr(raw_text, "<table") != NULL || strstr(raw_text, "<TABLE") != NULL ||
            strstr(raw_text, "|---") != NULL || strstr(raw_text, "| ---") != NULL ||
            (rlen >= 2u && raw_text[0] == '|' && raw_text[rlen - 1u] == '|')) {
            return Q4_VLOCR_BLK_TABLE;
        }
        if (strstr(raw_text, "$$") != NULL || strstr(raw_text, "\\[") != NULL) {
            return Q4_VLOCR_BLK_FORMULA;
        }
        if (raw_text[0] == '#') return Q4_VLOCR_BLK_HEADING;
    }
    return Q4_VLOCR_BLK_TEXT;
}

static int vlocr_doc_push_block_ex(q4_vlocr_doc_t *doc,
                                   uint32_t *cap,
                                   q4_vlocr_block_type_t type,
                                   const float bbox_norm[4],
                                   const char *raw_text,
                                   const char *pre_decoded_plain_opt) {
    if (!raw_text || !raw_text[0]) return Q4_OCR_OK;
    if (doc->n_blocks >= 16384u) return Q4_OCR_ERR_FORMAT;

    char *plain = NULL;
    if (pre_decoded_plain_opt) {
        plain = vlocr_strdup_trimmed(pre_decoded_plain_opt, strlen(pre_decoded_plain_opt));
        if (!plain) return Q4_OCR_ERR_OOM;
    } else {
        int prc = q4_vlocr_parse_table_to_text(raw_text, &plain);
        if (prc != Q4_OCR_OK) return prc;
    }
    if (!plain || !plain[0]) {
        free(plain);
        return Q4_OCR_OK;
    }

    char *raw_dup = vlocr_strdup_trimmed(raw_text, strlen(raw_text));
    if (!raw_dup) { free(plain); return Q4_OCR_ERR_OOM; }

    if (doc->n_blocks >= *cap) {
        const uint32_t ncap = (*cap > 0u) ? (*cap * 2u) : 16u;
        q4_vlocr_block_t *nb = (q4_vlocr_block_t *)realloc(doc->blocks, (size_t)ncap * sizeof(*nb));
        if (!nb) { free(raw_dup); free(plain); return Q4_OCR_ERR_OOM; }
        doc->blocks = nb;
        *cap = ncap;
    }

    /* Sanitize & clamp normalized [0, 1000) bbox and scale to upright pixel coordinates */
    float x0 = isfinite(bbox_norm[0]) ? bbox_norm[0] : 0.0f;
    float y0 = isfinite(bbox_norm[1]) ? bbox_norm[1] : 0.0f;
    float x1 = isfinite(bbox_norm[2]) ? bbox_norm[2] : 1000.0f;
    float y1 = isfinite(bbox_norm[3]) ? bbox_norm[3] : 1000.0f;
    if (x1 < x0) { float t = x0; x0 = x1; x1 = t; }
    if (y1 < y0) { float t = y0; y0 = y1; y1 = t; }
    if (x0 < 0.0f) x0 = 0.0f;
    if (y0 < 0.0f) y0 = 0.0f;
    if (x1 > 1000.0f) x1 = 1000.0f;
    if (y1 > 1000.0f) y1 = 1000.0f;

    q4_vlocr_block_t *blk = &doc->blocks[doc->n_blocks++];
    memset(blk, 0, sizeof(*blk));
    blk->type         = type;
    blk->bbox_norm[0] = x0;
    blk->bbox_norm[1] = y0;
    blk->bbox_norm[2] = x1;
    blk->bbox_norm[3] = y1;
    blk->box_px.x0    = x0 * (float)doc->page_w * 0.001f;
    blk->box_px.y0    = y0 * (float)doc->page_h * 0.001f;
    blk->box_px.x1    = x1 * (float)doc->page_w * 0.001f;
    blk->box_px.y1    = y1 * (float)doc->page_h * 0.001f;
    blk->raw_text     = raw_dup;
    blk->plain_text   = plain;
    return Q4_OCR_OK;
}

static int vlocr_doc_push_block(q4_vlocr_doc_t *doc,
                                uint32_t *cap,
                                q4_vlocr_block_type_t type,
                                const float bbox_norm[4],
                                const char *raw_text) {
    return vlocr_doc_push_block_ex(doc, cap, type, bbox_norm, raw_text, NULL);
}

/* Minimal fail-closed JSON scanner helpers for OvisOCR3 / Nuqta structured output */
static void vlocr_skip_ws(const char *s, size_t len, size_t *pos) {
    while (*pos < len && vlocr_is_space((unsigned char)s[*pos])) (*pos)++;
}

static bool vlocr_parse_hex4(const char *s, uint32_t *out) {
    uint32_t v = 0u;
    for (int i = 0; i < 4; i++) {
        const unsigned char c = (unsigned char)s[i];
        uint32_t d = 0u;
        if (c >= '0' && c <= '9') d = (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = 10u + (uint32_t)(c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10u + (uint32_t)(c - 'A');
        else return false;
        v = (v << 4u) | d;
    }
    *out = v;
    return true;
}

static bool vlocr_json_parse_string(const char *s, size_t len, size_t *pos, char **out_str) {
    *out_str = NULL;
    if (*pos >= len || s[*pos] != '"') return false;
    (*pos)++;
    pdf_buf_t b = { NULL, 0u, 0u, false };
    while (*pos < len && !b.oom) {
        const char ch = s[(*pos)++];
        if (ch == '"') {
            if (!pbuf_append_byte(&b, 0u)) { pbuf_free(&b); return false; }
            *out_str = (char *)b.data;
            return true;
        }
        if (ch == '\\') {
            if (*pos >= len) { pbuf_free(&b); return false; }
            const char esc = s[(*pos)++];
            switch (esc) {
                case '"':  (void)pbuf_append_byte(&b, '"');  break;
                case '\\': (void)pbuf_append_byte(&b, '\\'); break;
                case '/':  (void)pbuf_append_byte(&b, '/');  break;
                case 'b':  (void)pbuf_append_byte(&b, '\b'); break;
                case 'f':  (void)pbuf_append_byte(&b, '\f'); break;
                case 'n':  (void)pbuf_append_byte(&b, '\n'); break;
                case 'r':  (void)pbuf_append_byte(&b, '\r'); break;
                case 't':  (void)pbuf_append_byte(&b, '\t'); break;
                case 'u': {
                    if (*pos + 4u > len) { pbuf_free(&b); return false; }
                    uint32_t cp = 0u;
                    if (!vlocr_parse_hex4(s + *pos, &cp)) { pbuf_free(&b); return false; }
                    *pos += 4u;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && *pos + 6u <= len &&
                        s[*pos] == '\\' && s[*pos + 1u] == 'u') {
                        uint32_t lo = 0u;
                        if (vlocr_parse_hex4(s + *pos + 2u, &lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                            *pos += 6u;
                            cp = 0x10000u + ((cp - 0xD800u) << 10u) + (lo - 0xDC00u);
                        }
                    }
                    (void)vlocr_sb_append_utf8(&b, cp);
                    break;
                }
                default:
                    (void)pbuf_append_byte(&b, (uint8_t)esc);
                    break;
            }
        } else {
            (void)pbuf_append_byte(&b, (uint8_t)ch);
        }
    }
    pbuf_free(&b);
    return false;
}

static bool vlocr_json_parse_number(const char *s, size_t len, size_t *pos, float *out_val) {
    vlocr_skip_ws(s, len, pos);
    if (*pos >= len) return false;
    char tmp[64];
    size_t n = 0u;
    const size_t start = *pos;
    while (*pos < len && n + 1u < sizeof(tmp)) {
        const char c = s[*pos];
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') {
            tmp[n++] = c;
            (*pos)++;
        } else {
            break;
        }
    }
    if (n == 0u) return false;
    tmp[n] = '\0';
    char *ep = NULL;
    double v = strtod(tmp, &ep);
    if (!ep || ep == tmp || !isfinite(v) || !isfinite((float)v)) { *pos = start; return false; }
    *out_val = (float)v;
    return true;
}

static bool vlocr_parse_bbox4(const char *s, size_t len, size_t *pos, float out_box[4]) {
    vlocr_skip_ws(s, len, pos);
    if (*pos >= len || s[*pos] != '[') return false;
    (*pos)++;
    /* Support nested [[x1, y1, x2, y2]] as emitted by some grounded VLM prompts */
    bool nested = false;
    vlocr_skip_ws(s, len, pos);
    if (*pos < len && s[*pos] == '[') {
        nested = true;
        (*pos)++;
    }
    for (int i = 0; i < 4; i++) {
        if (!vlocr_json_parse_number(s, len, pos, &out_box[i])) return false;
        vlocr_skip_ws(s, len, pos);
        if (i < 3) {
            if (*pos >= len || s[*pos] != ',') return false;
            (*pos)++;
        }
    }
    vlocr_skip_ws(s, len, pos);
    if (*pos >= len || s[*pos] != ']') return false;
    (*pos)++;
    if (nested) {
        vlocr_skip_ws(s, len, pos);
        if (*pos < len && s[*pos] == ']') (*pos)++;
    }
    return true;
}

static void vlocr_json_skip_value(const char *s, size_t len, size_t *pos) {
    vlocr_skip_ws(s, len, pos);
    if (*pos >= len) return;
    if (s[*pos] == '"') {
        char *tmp = NULL;
        if (vlocr_json_parse_string(s, len, pos, &tmp)) free(tmp);
        else *pos = len;
        return;
    }
    if (s[*pos] == '[' || s[*pos] == '{') {
        const char open_c = s[*pos];
        const char close_c = (open_c == '[') ? ']' : '}';
        int depth = 1;
        (*pos)++;
        bool in_str = false;
        while (*pos < len && depth > 0) {
            const char c = s[(*pos)++];
            if (in_str) {
                if (c == '\\' && *pos < len) (*pos)++;
                else if (c == '"') in_str = false;
            } else if (c == '"') {
                in_str = true;
            } else if (c == open_c) {
                depth++;
            } else if (c == close_c) {
                depth--;
            }
        }
        return;
    }
    while (*pos < len && s[*pos] != ',' && s[*pos] != '}' && s[*pos] != ']' &&
           !vlocr_is_space((unsigned char)s[*pos])) {
        (*pos)++;
    }
}

static int vlocr_try_parse_json_blocks(const char *s, size_t len, q4_vlocr_doc_t *doc,
                                       uint32_t *cap, bool *out_valid_json_opt) {
    /* Iterate across one or more consecutive whitespace/fence-separated JSON arrays
     * or wrapper objects (e.g., multi-strip Mushaf grounded outputs "[...]\n[...]"). */
    if (out_valid_json_opt) *out_valid_json_opt = false;
    size_t pos = 0u;
    uint32_t parsed = 0u;
    uint32_t containers_closed = 0u;
    bool saw_syntax_err = false;

    while (pos < len) {
        const size_t iter_start = pos;
        vlocr_skip_ws(s, len, &pos);
        if (pos >= len) break;

        /* Skip optional markdown code fences (```json or closing ```) */
        if (pos + 3u <= len && memcmp(s + pos, "```", 3u) == 0) {
            pos += 3u;
            while (pos < len && s[pos] != '\n') pos++;
            continue;
        }
        if (s[pos] != '[' && s[pos] != '{') {
            saw_syntax_err = true;
            break;
        }

        bool in_wrapper_obj = false;
        if (s[pos] == '{') {
            const size_t save = pos;
            pos++;
            vlocr_skip_ws(s, len, &pos);
            bool entered_arr = false;
            while (pos < len && s[pos] == '"') {
                char *k = NULL;
                if (!vlocr_json_parse_string(s, len, &pos, &k)) break;
                vlocr_skip_ws(s, len, &pos);
                if (pos < len && s[pos] == ':') pos++;
                vlocr_skip_ws(s, len, &pos);
                if ((strcmp(k, "blocks") == 0 || strcmp(k, "elements") == 0 ||
                     strcmp(k, "items") == 0 || strcmp(k, "layout") == 0) &&
                    pos < len && s[pos] == '[') {
                    free(k);
                    entered_arr = true;
                    break;
                }
                free(k);
                const size_t before = pos;
                vlocr_json_skip_value(s, len, &pos);
                if (pos == before) break;
                vlocr_skip_ws(s, len, &pos);
                if (pos < len && s[pos] == ',') { pos++; vlocr_skip_ws(s, len, &pos); }
            }
            if (!entered_arr) {
                pos = save;
                saw_syntax_err = true;
                break;
            }
            in_wrapper_obj = true;
        }

        if (pos >= len || s[pos] != '[') {
            saw_syntax_err = true;
            break;
        }
        pos++; /* skip '[' */
        bool saw_close = false;

        while (pos < len) {
            vlocr_skip_ws(s, len, &pos);
            if (pos >= len) break;
            if (s[pos] == ']') {
                pos++;
                saw_close = true;
                break;
            }
            if (s[pos] != '{') {
                saw_syntax_err = true;
                break;
            }
            pos++; /* skip '{' */

            float bbox[4] = { 0.0f, 0.0f, 1000.0f, 1000.0f };
            bool  has_bbox = false;
            bool  saw_elem_close = false;
            char *text_val = NULL;
            char *type_val = NULL;

            while (pos < len) {
                vlocr_skip_ws(s, len, &pos);
                if (pos >= len) break;
                if (s[pos] == '}') {
                    pos++;
                    saw_elem_close = true;
                    break;
                }
                if (s[pos] != '"') {
                    saw_syntax_err = true;
                    break;
                }
                const size_t field_start = pos;
                char *key = NULL;
                if (!vlocr_json_parse_string(s, len, &pos, &key)) {
                    saw_syntax_err = true;
                    break;
                }
                vlocr_skip_ws(s, len, &pos);
                if (pos < len && s[pos] == ':') pos++;
                vlocr_skip_ws(s, len, &pos);

                if (strcmp(key, "bbox") == 0 || strcmp(key, "bbox_2d") == 0 ||
                    strcmp(key, "box") == 0 || strcmp(key, "box_2d") == 0) {
                    const size_t vpos = pos;
                    if (vlocr_parse_bbox4(s, len, &pos, bbox)) {
                        has_bbox = true;
                    } else {
                        pos = vpos;
                        vlocr_json_skip_value(s, len, &pos);
                    }
                } else if (strcmp(key, "text") == 0 || strcmp(key, "content") == 0 ||
                           strcmp(key, "markdown") == 0 || strcmp(key, "html") == 0) {
                    const size_t vpos = pos;
                    char *val = NULL;
                    if (vlocr_json_parse_string(s, len, &pos, &val)) {
                        free(text_val);
                        text_val = val;
                    } else {
                        pos = vpos;
                        vlocr_json_skip_value(s, len, &pos);
                    }
                } else if (strcmp(key, "type") == 0 || strcmp(key, "category") == 0 ||
                           strcmp(key, "label") == 0) {
                    const size_t vpos = pos;
                    char *val = NULL;
                    if (vlocr_json_parse_string(s, len, &pos, &val)) {
                        free(type_val);
                        type_val = val;
                    } else {
                        pos = vpos;
                        vlocr_json_skip_value(s, len, &pos);
                    }
                } else {
                    vlocr_json_skip_value(s, len, &pos);
                }
                free(key);
                if (pos <= field_start) {
                    saw_syntax_err = true;
                    break;
                }
                vlocr_skip_ws(s, len, &pos);
                if (pos < len && s[pos] == ',') pos++;
            }

            if (!saw_elem_close) {
                saw_syntax_err = true;
            }
            if (text_val && text_val[0] && has_bbox) {
                const q4_vlocr_block_type_t bt = vlocr_classify_type(type_val, text_val);
                int rc = vlocr_doc_push_block(doc, cap, bt, bbox, text_val);
                if (rc != Q4_OCR_OK) { free(text_val); free(type_val); return rc; }
                parsed++;
            }
            free(text_val);
            free(type_val);
            if (saw_syntax_err) break;

            vlocr_skip_ws(s, len, &pos);
            if (pos < len && s[pos] == ',') {
                pos++;
                vlocr_skip_ws(s, len, &pos);
                if (pos >= len || s[pos] != '{') {
                    saw_syntax_err = true;
                    break;
                }
            }
        }

        if (!saw_close || saw_syntax_err) {
            saw_syntax_err = true;
            break;
        }

        if (in_wrapper_obj) {
            bool saw_obj_close = false;
            while (pos < len) {
                vlocr_skip_ws(s, len, &pos);
                if (pos >= len) break;
                if (s[pos] == '}') {
                    pos++;
                    saw_obj_close = true;
                    break;
                }
                if (s[pos] == ',') { pos++; continue; }
                if (s[pos] == '"') {
                    char *k = NULL;
                    if (!vlocr_json_parse_string(s, len, &pos, &k)) {
                        saw_syntax_err = true;
                        break;
                    }
                    free(k);
                    vlocr_skip_ws(s, len, &pos);
                    if (pos < len && s[pos] == ':') pos++;
                    const size_t before = pos;
                    vlocr_json_skip_value(s, len, &pos);
                    if (pos == before) {
                        saw_syntax_err = true;
                        break;
                    }
                } else {
                    saw_syntax_err = true;
                    break;
                }
            }
            if (!saw_obj_close || saw_syntax_err) {
                saw_syntax_err = true;
                break;
            }
        }
        containers_closed++;
        if (pos <= iter_start) break;
    }

    if (out_valid_json_opt) {
        *out_valid_json_opt = (!saw_syntax_err && containers_closed > 0u && pos == len);
    }
    return (parsed > 0u) ? 1 : 0;
}

int q4_vlocr_parse_grounded_json_only(const char *vlm_output_utf8,
                                      uint32_t page_w,
                                      uint32_t page_h,
                                      q4_vlocr_doc_t *out_doc) {
    if (out_doc) memset(out_doc, 0, sizeof(*out_doc));
    if (!vlm_output_utf8 || !out_doc || page_w == 0u || page_h == 0u ||
        page_w > Q4_PDF_MAX_DIM || page_h > Q4_PDF_MAX_DIM) {
        return Q4_OCR_ERR_ARG;
    }
    out_doc->page_w = page_w;
    out_doc->page_h = page_h;
    const size_t len = strlen(vlm_output_utf8);
    if (len == 0u) return 0;

    uint32_t cap = 0u;
    bool valid_json_container = false;
    int jrc = vlocr_try_parse_json_blocks(vlm_output_utf8, len, out_doc, &cap,
                                          &valid_json_container);
    if (jrc < 0) {
        q4_vlocr_doc_free(out_doc);
        return jrc;
    }
    if (jrc > 0 || valid_json_container) {
        return 1;
    }
    q4_vlocr_doc_free(out_doc);
    return 0;
}

int q4_vlocr_parse_grounded_output(const char *vlm_output_utf8,
                                   uint32_t page_w,
                                   uint32_t page_h,
                                   q4_vlocr_doc_t *out_doc) {
    if (out_doc) memset(out_doc, 0, sizeof(*out_doc));
    if (!vlm_output_utf8 || !out_doc || page_w == 0u || page_h == 0u ||
        page_w > Q4_PDF_MAX_DIM || page_h > Q4_PDF_MAX_DIM) {
        return Q4_OCR_ERR_ARG;
    }

    out_doc->page_w = page_w;
    out_doc->page_h = page_h;
    const size_t len = strlen(vlm_output_utf8);
    if (len == 0u) return Q4_OCR_OK;

    uint32_t cap = 0u;

    /* Pass 1: OvisOCR3 / Nuqta structured JSON with normalized [0, 1000) bboxes */
    int jrc = vlocr_try_parse_json_blocks(vlm_output_utf8, len, out_doc, &cap, NULL);
    if (jrc < 0) { q4_vlocr_doc_free(out_doc); return jrc; }
    if (jrc > 0) return Q4_OCR_OK;

    /* Pass 2: Inline "[x1, y1, x2, y2] text" or "[[x1,y1,x2,y2]] text" grounded lines */
    {
        size_t pos = 0u;
        uint32_t inline_hits = 0u;
        while (pos < len) {
            size_t nl = pos;
            while (nl < len && vlm_output_utf8[nl] != '\n') nl++;
            size_t lp = pos;
            vlocr_skip_ws(vlm_output_utf8, nl, &lp);
            float box[4];
            if (lp < nl && vlm_output_utf8[lp] == '[' &&
                vlocr_parse_bbox4(vlm_output_utf8, nl, &lp, box)) {
                vlocr_skip_ws(vlm_output_utf8, nl, &lp);
                if (lp < nl) {
                    char *seg = vlocr_strdup_trimmed(vlm_output_utf8 + lp, nl - lp);
                    if (!seg) { q4_vlocr_doc_free(out_doc); return Q4_OCR_ERR_OOM; }
                    const q4_vlocr_block_type_t bt = vlocr_classify_type(NULL, seg);
                    int rc = vlocr_doc_push_block(out_doc, &cap, bt, box, seg);
                    free(seg);
                    if (rc != Q4_OCR_OK) { q4_vlocr_doc_free(out_doc); return rc; }
                    inline_hits++;
                }
            }
            pos = (nl < len) ? (nl + 1u) : len;
        }
        if (inline_hits > 0u) return Q4_OCR_OK;
    }

    /* Pass 3: Ungrounded Markdown / HTML Table / LaTeX fallback -> proportional [0,1000) layout
     * Single-pass decode (zero double-decode!) with per-line block classification. */
    {
        const bool is_html = (strstr(vlm_output_utf8, "<table") != NULL ||
                              strstr(vlm_output_utf8, "<TABLE") != NULL ||
                              strstr(vlm_output_utf8, "<tr") != NULL ||
                              strstr(vlm_output_utf8, "<TR") != NULL ||
                              strstr(vlm_output_utf8, "<td") != NULL ||
                              strstr(vlm_output_utf8, "<TD") != NULL);
        if (is_html) {
            char *clean = NULL;
            int trc = q4_vlocr_parse_table_to_text(vlm_output_utf8, &clean);
            if (trc != Q4_OCR_OK) return trc;
            if (!clean || !clean[0]) { free(clean); return Q4_OCR_OK; }

            const size_t clen = strlen(clean);
            uint32_t n_lines = 0u;
            for (size_t p = 0u; p < clen; ) {
                size_t nl = p;
                while (nl < clen && clean[nl] != '\n') nl++;
                if (nl > p) n_lines++;
                p = (nl < clen) ? (nl + 1u) : clen;
            }
            if (n_lines == 0u) { free(clean); return Q4_OCR_OK; }

            const float step_y = 920.0f / (float)n_lines;
            uint32_t li = 0u;
            for (size_t p = 0u; p < clen; ) {
                size_t nl = p;
                while (nl < clen && clean[nl] != '\n') nl++;
                if (nl > p) {
                    char *seg = vlocr_strdup_trimmed(clean + p, nl - p);
                    if (!seg) { free(clean); q4_vlocr_doc_free(out_doc); return Q4_OCR_ERR_OOM; }
                    float box[4] = {
                        40.0f,
                        40.0f + (float)li * step_y,
                        960.0f,
                        40.0f + (float)(li + 1u) * step_y
                    };
                    /* Pass pre-decoded seg directly so HTML cell text is NEVER double-decoded! */
                    int rc = vlocr_doc_push_block_ex(out_doc, &cap, Q4_VLOCR_BLK_TABLE, box, seg, seg);
                    free(seg);
                    if (rc != Q4_OCR_OK) { free(clean); q4_vlocr_doc_free(out_doc); return rc; }
                    li++;
                }
                p = (nl < clen) ? (nl + 1u) : clen;
            }
            free(clean);
        } else {
            /* Non-HTML Markdown / plain UTF-8: classify & decode each line ONCE! */
            uint32_t n_lines = 0u;
            for (size_t p = 0u; p < len; ) {
                size_t nl = p;
                while (nl < len && vlm_output_utf8[nl] != '\n') nl++;
                size_t a = p, e = nl;
                if (e > a && vlm_output_utf8[e - 1u] == '\r') e--;
                while (a < e && vlocr_is_space((unsigned char)vlm_output_utf8[a])) a++;
                while (e > a && vlocr_is_space((unsigned char)vlm_output_utf8[e - 1u])) e--;
                if (a < e && !vlocr_is_md_table_sep_line(vlm_output_utf8 + a, e - a)) n_lines++;
                p = (nl < len) ? (nl + 1u) : len;
            }
            if (n_lines == 0u) return Q4_OCR_OK;

            const float step_y = 920.0f / (float)n_lines;
            uint32_t li = 0u;
            for (size_t p = 0u; p < len; ) {
                size_t nl = p;
                while (nl < len && vlm_output_utf8[nl] != '\n') nl++;
                size_t a = p, e = nl;
                if (e > a && vlm_output_utf8[e - 1u] == '\r') e--;
                while (a < e && vlocr_is_space((unsigned char)vlm_output_utf8[a])) a++;
                while (e > a && vlocr_is_space((unsigned char)vlm_output_utf8[e - 1u])) e--;
                if (a < e && !vlocr_is_md_table_sep_line(vlm_output_utf8 + a, e - a)) {
                    char *raw_line = vlocr_strdup_trimmed(vlm_output_utf8 + a, e - a);
                    if (!raw_line) { q4_vlocr_doc_free(out_doc); return Q4_OCR_ERR_OOM; }
                    const q4_vlocr_block_type_t bt = vlocr_classify_type(NULL, raw_line);
                    float box[4] = {
                        40.0f,
                        40.0f + (float)li * step_y,
                        960.0f,
                        40.0f + (float)(li + 1u) * step_y
                    };
                    int rc = vlocr_doc_push_block(out_doc, &cap, bt, box, raw_line);
                    free(raw_line);
                    if (rc != Q4_OCR_OK) { q4_vlocr_doc_free(out_doc); return rc; }
                    li++;
                }
                p = (nl < len) ? (nl + 1u) : len;
            }
        }
    }
    return Q4_OCR_OK;
}

void q4_vlocr_doc_free(q4_vlocr_doc_t *doc) {
    if (!doc) return;
    if (doc->blocks) {
        for (uint32_t i = 0u; i < doc->n_blocks; i++) {
            free(doc->blocks[i].raw_text);
            free(doc->blocks[i].plain_text);
        }
        free(doc->blocks);
    }
    memset(doc, 0, sizeof(*doc));
}

int q4_vlocr_doc_to_page_result(const q4_vlocr_doc_t *doc, q4_ocr_page_result_t *out_page) {
    if (out_page) memset(out_page, 0, sizeof(*out_page));
    if (!doc || !out_page) return Q4_OCR_ERR_ARG;

    /* Count total sub-lines across all blocks (expanding multi-line blocks & HTML/MD table rows) */
    uint32_t total_lines = 0u;
    for (uint32_t i = 0u; i < doc->n_blocks; i++) {
        const char *pt = doc->blocks[i].plain_text;
        if (!pt || !pt[0]) continue;
        const size_t n = strlen(pt);
        for (size_t p = 0u; p < n; ) {
            size_t nl = p;
            while (nl < n && pt[nl] != '\n') nl++;
            if (nl > p) total_lines++;
            p = (nl < n) ? (nl + 1u) : n;
        }
    }

    q4_ocr_line_result_t *lines = NULL;
    if (total_lines > 0u) {
        lines = (q4_ocr_line_result_t *)calloc(total_lines, sizeof(*lines));
        if (!lines) return Q4_OCR_ERR_OOM;
    }

    pdf_buf_t joined = { NULL, 0u, 0u, false };
    uint32_t lidx = 0u;

    for (uint32_t i = 0u; i < doc->n_blocks; i++) {
        const q4_vlocr_block_t *blk = &doc->blocks[i];
        const char *pt = blk->plain_text;
        if (!pt || !pt[0]) continue;
        const size_t n = strlen(pt);

        uint32_t sub_cnt = 0u;
        for (size_t p = 0u; p < n; ) {
            size_t nl = p;
            while (nl < n && pt[nl] != '\n') nl++;
            if (nl > p) sub_cnt++;
            p = (nl < n) ? (nl + 1u) : n;
        }
        if (sub_cnt == 0u) continue;

        const float y0 = blk->box_px.y0;
        const float dy = (blk->box_px.y1 - blk->box_px.y0) / (float)sub_cnt;
        uint32_t si = 0u;
        for (size_t p = 0u; p < n; ) {
            size_t nl = p;
            while (nl < n && pt[nl] != '\n') nl++;
            if (nl > p && lidx < total_lines) {
                char *lt = vlocr_strdup_trimmed(pt + p, nl - p);
                if (!lt) {
                    pbuf_free(&joined);
                    for (uint32_t k = 0u; k < lidx; k++) free(lines[k].text);
                    free(lines);
                    return Q4_OCR_ERR_OOM;
                }
                lines[lidx].text   = lt;
                lines[lidx].visual = NULL;
                lines[lidx].conf   = 1.0f;
                lines[lidx].box.x0 = blk->box_px.x0;
                lines[lidx].box.x1 = blk->box_px.x1;
                lines[lidx].box.y0 = y0 + (float)si * dy;
                lines[lidx].box.y1 = y0 + (float)(si + 1u) * dy;
                if (joined.len > 0u) (void)pbuf_append_byte(&joined, '\n');
                (void)pbuf_append_str(&joined, lt);
                lidx++;
                si++;
            }
            p = (nl < n) ? (nl + 1u) : n;
        }
    }

    if (!pbuf_append_byte(&joined, 0u) || joined.oom) {
        pbuf_free(&joined);
        for (uint32_t k = 0u; k < lidx; k++) free(lines[k].text);
        free(lines);
        return Q4_OCR_ERR_OOM;
    }

    out_page->text     = (char *)joined.data;
    out_page->lines    = lines;
    out_page->n_lines  = lidx;
    out_page->rotation = 0;
    out_page->backend  = "q4vlocr";
    return Q4_OCR_OK;
}

int q4_vlocr_export_searchable_pdf(const char *vlm_output_utf8,
                                   const uint8_t *img_bytes,
                                   size_t img_len,
                                   int img_w,
                                   int img_h,
                                   const char *out_pdf_path) {
    if (!vlm_output_utf8 || !img_bytes || img_len == 0u || !out_pdf_path || !out_pdf_path[0]) {
        return Q4_OCR_ERR_ARG;
    }
    if (img_w < 0 || img_h < 0) return Q4_OCR_ERR_ARG;

    uint32_t pw = (uint32_t)img_w;
    uint32_t ph = (uint32_t)img_h;
    if (pw == 0u || ph == 0u) {
        if (is_jpeg_magic(img_bytes, img_len)) {
            uint32_t nc = 0u;
            int jrc = q4_ocr_parse_jpeg_header(img_bytes, img_len, &pw, &ph, &nc);
            if (jrc != Q4_OCR_OK) return jrc;
        } else if (is_png_magic(img_bytes, img_len)) {
            /* Read PNG IHDR width/height directly without decoding twice */
            if (img_len < 24u || memcmp(img_bytes + 12u, "IHDR", 4u) != 0) return Q4_OCR_ERR_FORMAT;
            pw = ((uint32_t)img_bytes[16] << 24u) | ((uint32_t)img_bytes[17] << 16u) |
                 ((uint32_t)img_bytes[18] << 8u)  |  (uint32_t)img_bytes[19];
            ph = ((uint32_t)img_bytes[20] << 24u) | ((uint32_t)img_bytes[21] << 16u) |
                 ((uint32_t)img_bytes[22] << 8u)  |  (uint32_t)img_bytes[23];
        } else {
            return Q4_OCR_ERR_ARG;
        }
    }

    q4_vlocr_doc_t doc;
    int rc = q4_vlocr_parse_grounded_output(vlm_output_utf8, pw, ph, &doc);
    if (rc != Q4_OCR_OK) return rc;

    q4_ocr_page_result_t page;
    rc = q4_vlocr_doc_to_page_result(&doc, &page);
    q4_vlocr_doc_free(&doc);
    if (rc != Q4_OCR_OK) return rc;

    rc = q4_ocr_export_searchable_pdf(&page, img_bytes, img_len, (int)pw, (int)ph, out_pdf_path);
    q4_ocr_page_result_free(&page);
    return rc;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
