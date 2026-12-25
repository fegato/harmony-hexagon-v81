/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * test_fitq2_bridge_c11.c — Standalone C11 0-ULP parity, bounds-safety, and
 * backward-compatibility unit tests for tools/hf_intelligence_eval/q4_dequant_bridge.c.
 *
 * Includes or derived from FITQ 2.0 by Morrowmake (https://github.com/Morrowmake/fitq),
 * Apache-2.0 / CC-BY-4.0 (FORMAT.md sections 1-4).
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "q4_dsp_internal.h"
#include "fitq_ref.h"

#ifndef Q4_LAYOUT_HVX_FITQ2_32
#define Q4_LAYOUT_HVX_FITQ2_32      10u
#endif
#ifndef Q4_FITQ2_MAT_MAGIC
#define Q4_FITQ2_MAT_MAGIC          0x32515446u
#define Q4_FITQ2_MAT_VERSION        2u
#define Q4_FITQ2_FLAG_IN_SIGNS      (1u << 0)
#define Q4_FITQ2_FLAG_OUT_SIGNS     (1u << 1)
#define Q4_FITQ2_FLAG_SROW_FP32     (1u << 2)
#define Q4_FITQ2_FLAG_TILE_INMAJOR  (1u << 3)
#define Q4_FITQ2_FLAG_SIGNED_I8     (1u << 4)
typedef struct q4_fitq2_mat_hdr_s {
    uint32_t magic;
    uint16_t version;
    uint16_t code_id;
    uint16_t flags;
    uint16_t a8_block_size;
    uint16_t rot_in;
    uint16_t rot_out;
    uint32_t n_rows;
    uint32_t n_cols;
    float    unit_f32;
    float    centre_f32;
    uint32_t tile_words;
    uint32_t tiles_off;
    uint32_t srow_off;
    uint32_t insign_off;
    uint32_t outsign_off;
    uint32_t total_bytes;
    uint8_t  reserved[72];
} q4_fitq2_mat_hdr_t;
_Static_assert(sizeof(q4_fitq2_mat_hdr_t) == 128, "q4_fitq2_mat_hdr_t must be 128 bytes");
#endif

/* Exported bridge symbols under test */
extern int q4_bridge_fitq2_code_id_by_name(const char *name);
extern int q4_bridge_fitq2_code_info(
    int code_id, uint32_t *out_v, uint32_t *out_l, uint32_t *out_ksc,
    uint32_t *out_fbits, uint32_t *out_w, float *out_centre, float *out_default_unit);
extern uint32_t q4_bridge_fitq2_ring_words(int code_id, uint32_t ring_vals);
extern int q4_bridge_fitq2_check_pad_bits(int code_id, const uint32_t *words, uint32_t ring_vals);
extern int q4_bridge_fitq2_decode_ring(
    int code_id, const uint32_t *words, uint32_t ring_vals, uint8_t *out_q, int8_t *out_s8);
extern int q4_bridge_fitq2_decode_tile32_lane(
    int code_id, const uint32_t *tile32_words, uint32_t lane, uint8_t *out_q, int8_t *out_s8);
extern int q4_bridge_fitq2_dequant_packed(
    int code_id, int tile_layout, const uint32_t *streams, size_t streams_words,
    const float *s_row_f32, float unit_f32, uint32_t n_rows, uint32_t n_cols,
    uint32_t rot_in, uint32_t rot_out, const uint32_t *in_signs_u32,
    const uint32_t *out_signs_u32, float *out);
extern int q4_bridge_fitq2_dequant_packedrow(
    int code_id, const uint32_t *streams, size_t streams_words,
    const uint16_t *scales_f16, float unit_f32, uint32_t n_rows, uint32_t row_dim, float *out);
extern int q4_bridge_fitq2_dequant_plain8(
    const uint8_t *u8_data, size_t u8_bytes, const float *s_row_f32,
    uint32_t n_rows, uint32_t n_cols, uint32_t rot_in, uint32_t rot_out,
    const uint32_t *in_signs_u32, const uint32_t *out_signs_u32, float *out);
extern int q4_bridge_fitq2_quantize_a8(
    const float *x, uint32_t n_rows, uint32_t n_cols, uint32_t a8_block_size,
    int8_t *a_out, float *scales_out, int32_t *sum_a_out);
extern int q4_bridge_fitq2_dot_row_factored_f32(
    int code_id, const uint8_t *q_u8, const int8_t *a_s8, const float *a_scales,
    const int32_t *a_sums, uint32_t n_cols, uint32_t b_a8, float unit_f32,
    float s_row_f32, float *out_y_u8, float *out_y_s8);
extern int q4_bridge_dequant_matrix_bounded(
    uint16_t qtype, uint8_t layout_mode, uint32_t qmode, int8_t scale_exp_bias,
    const uint8_t *base, size_t max_bytes, const uint32_t *plane_off,
    uint32_t n_rows, uint32_t n_cols, uint16_t fwht_block_size,
    uint32_t sign_mode, uint32_t fwht_seed, float *out);

static uint32_t f32_bits(float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, 4);
    return u;
}

static uint32_t prng_next(uint64_t *st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return (uint32_t)((z ^ (z >> 31)) & 0xFFFFFFFFu);
}

/* Independent bit-by-bit reference decoder matching FORMAT.md section 2-3 verbatim */
typedef struct {
    const char *name;
    int mode_id;
    uint32_t V, L, kS_c, f_bits, sc, delta, W;
    float centre;
    uint32_t unit_u32;
} ref_code_t;

static const uint32_t REF_K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static const uint32_t REF_K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

static const ref_code_t REF_CODES[15] = {
    { "fq0p5",  19, 16u, 32u,  8u, 0u, 1u, 0u,  4u,   1.5f, 0x3F40BFF2u },
    { "fq0p75", 17, 16u, 32u, 12u, 0u, 1u, 0u,  6u,   1.0f, 0x3FA43882u },
    { "fq1",    16,  8u, 32u,  8u, 0u, 1u, 0u,  8u,   7.5f, 0x3E56958Au },
    { "fq1p25",  1,  8u, 32u, 10u, 0u, 1u, 0u, 10u,  15.0f, 0x3E18AD25u },
    { "fq1p5",   1,  8u, 32u, 12u, 0u, 1u, 0u, 12u,  15.0f, 0x3E19EED5u },
    { "fq1p75",  1,  4u, 32u,  7u, 0u, 1u, 0u, 14u,  15.0f, 0x3E24ED9Bu },
    { "fq2",     2,  4u, 32u,  8u, 0u, 1u, 0u, 16u,  22.5f, 0x3E004030u },
    { "fq2p5",   2,  4u, 32u, 10u, 0u, 1u, 0u, 20u,  22.5f, 0x3E05617Au },
    { "fq3",     1,  4u, 32u,  8u, 1u, 1u, 8u, 24u,  19.0f, 0x3E18A01Cu },
    { "fq3p5",   1,  4u, 24u,  6u, 2u, 1u, 4u, 28u,  21.0f, 0x3E14F4B8u },
    { "fq4",     2,  4u, 32u,  8u, 2u, 1u, 4u, 32u,  28.5f, 0x3DF62ACFu },
    { "fq4p5",   2,  4u, 32u, 10u, 2u, 1u, 4u, 36u,  28.5f, 0x3DFCE181u },
    { "fq5",     2,  4u, 32u,  8u, 3u, 4u, 7u, 40u, 114.5f, 0x3D073D59u },
    { "fq5p5",   2,  4u, 24u,  6u, 4u, 3u, 4u, 44u,  97.5f, 0x3D1DDC2Bu },
    { "fq6",     3,  4u, 32u,  8u, 4u, 3u, 4u, 48u, 120.0f, 0x3D116618u },
};

static void ref_word_counts(const ref_code_t *c, uint32_t n_steps, uint32_t *wc, uint32_t *wf) {
    *wc = (n_steps * c->kS_c + 31u) / 32u;
    if (c->f_bits == 0u) *wf = 0u;
    else if (c->f_bits == 1u) *wf = (n_steps + 7u) / 8u;
    else if (c->f_bits == 2u) *wf = n_steps / 4u;
    else if (c->f_bits == 3u) *wf = (3u * n_steps + 7u) / 8u;
    else *wf = n_steps / 2u;
}

static void ref_make_valid_words(const ref_code_t *c, uint32_t ring_vals, uint64_t seed, uint32_t *out_w) {
    const uint32_t n_steps = ring_vals / c->V;
    uint32_t wc = 0u, wf = 0u;
    ref_word_counts(c, n_steps, &wc, &wf);
    uint64_t st = seed;
    for (uint32_t i = 0u; i < wc + wf; ++i) out_w[i] = prng_next(&st);
    const uint32_t cpad = 32u * wc - n_steps * c->kS_c;
    if (cpad > 0u) out_w[wc - 1u] &= ~((1u << cpad) - 1u);
    if (c->f_bits == 1u && (n_steps % 8u) == 4u) out_w[wc + wf - 1u] &= 0x0F0F0F0Fu;
    if (c->f_bits == 3u && (n_steps % 8u) == 4u) {
        out_w[wc + wf - 2u] &= 0x3F3F3F3Fu;
        out_w[wc + wf - 1u] &= 0x3F3F3F3Fu;
    }
}

static void ref_decode_ring(const ref_code_t *c, const uint32_t *w, uint32_t ring_vals, uint8_t *out_q) {
    const uint32_t n_steps = ring_vals / c->V;
    uint32_t wc = 0u, wf = 0u;
    ref_word_counts(c, n_steps, &wc, &wf);
    const uint32_t B = n_steps * c->kS_c;

    uint32_t fw[64];
    memset(fw, 0, sizeof(fw));
    if (c->f_bits > 0u) {
        const uint32_t *pw = w + wc;
        if (c->f_bits == 1u) {
            for (uint32_t t = 0u; t < n_steps; ++t) fw[t] = (pw[t >> 3] >> (t & 7u)) & 0x01010101u;
        } else if (c->f_bits == 2u) {
            for (uint32_t t = 0u; t < n_steps; ++t) fw[t] = (pw[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
        } else if (c->f_bits == 3u) {
            const uint32_t ng = n_steps / 8u;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t u0 = pw[3u * g], u1 = pw[3u * g + 1u], u2 = pw[3u * g + 2u];
                fw[8u * g + 0u] = u0 & 0x07070707u;
                fw[8u * g + 1u] = (u0 >> 3) & 0x07070707u;
                fw[8u * g + 2u] = u1 & 0x07070707u;
                fw[8u * g + 3u] = (u1 >> 3) & 0x07070707u;
                fw[8u * g + 4u] = u2 & 0x07070707u;
                fw[8u * g + 5u] = (u2 >> 3) & 0x07070707u;
                fw[8u * g + 6u] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                fw[8u * g + 7u] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
            if ((n_steps % 8u) == 4u) {
                const uint32_t u0 = pw[3u * ng], u1 = pw[3u * ng + 1u];
                fw[8u * ng + 0u] = u0 & 0x07070707u;
                fw[8u * ng + 1u] = (u0 >> 3) & 0x07070707u;
                fw[8u * ng + 2u] = u1 & 0x07070707u;
                fw[8u * ng + 3u] = (u1 >> 3) & 0x07070707u;
            }
        } else if (c->f_bits == 4u) {
            for (uint32_t t = 0u; t < n_steps; ++t) fw[t] = (pw[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
        }
    }

    for (uint32_t t = 0u; t < n_steps; ++t) {
        const uint32_t end_bit = (t + 1u) * c->kS_c;
        uint32_t st = 0u;
        for (uint32_t i = 0u; i < c->L; ++i) {
            const uint32_t pos = (end_bit + B - c->L + i) % B;
            const uint32_t bit = (w[pos >> 5] >> (31u - (pos & 31u))) & 1u;
            st = (st << 1) | bit;
        }
        const uint32_t ph = t & 3u;
        const uint32_t A = st * REF_K0[ph];
        const uint32_t Bw = st * REF_K1[ph];
        for (uint32_t q = 0u; q < c->V / 4u; ++q) {
            uint32_t cw = 0u;
            if (c->mode_id == 1) {
                const uint32_t X = (q == 0u) ? A : Bw;
                cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
            } else if (c->mode_id == 2) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
            } else if (c->mode_id == 3) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
            } else if (c->mode_id == 16) {
                cw = (q == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
            } else if (c->mode_id == 17) {
                const uint32_t S = A - ((A >> 1) & 0x55555555u);
                cw = (S >> (2u * q)) & 0x03030303u;
            } else if (c->mode_id == 19) {
                cw = (A >> (2u * q)) & 0x03030303u;
            }
            for (uint32_t e = 0u; e < 4u; ++e) {
                const uint32_t v = 4u * q + e;
                const uint32_t cv = (cw >> (8u * e)) & 0xFFu;
                const uint32_t fv = (c->f_bits > 0u && v < 4u) ? ((fw[t] >> (8u * v)) & 0xFFu) : 0u;
                out_q[t * c->V + v] = (uint8_t)(c->sc * cv + c->delta * fv);
            }
        }
    }
}

static int g_fails = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: " msg "\n", ##__VA_ARGS__); \
        g_fails++; \
    } \
} while (0)

static void test_metadata_and_refusals(void) {
    CHECK(q4_bridge_fitq2_code_id_by_name("t2") == -1, "legacy t2 must be refused");
    CHECK(q4_bridge_fitq2_code_id_by_name("t4") == -1, "legacy t4 must be refused");
    CHECK(q4_bridge_fitq2_code_id_by_name("fq7") == -1, "unknown fq7 must be refused");
    CHECK(q4_bridge_fitq2_code_id_by_name("") == -1, "empty name must be refused");
    CHECK(q4_bridge_fitq2_code_id_by_name(NULL) == -1, "NULL name must be refused");

    for (int i = 0; i < 15; ++i) {
        const ref_code_t *r = &REF_CODES[i];
        int cid = q4_bridge_fitq2_code_id_by_name(r->name);
        CHECK(cid == i, "code %s expected id %d got %d", r->name, i, cid);
        uint32_t v = 0, l = 0, ksc = 0, fb = 0, w = 0;
        float centre = 0.0f, unit = 0.0f;
        CHECK(q4_bridge_fitq2_code_info(i, &v, &l, &ksc, &fb, &w, &centre, &unit) == Q4_OK, "code_info %s", r->name);
        CHECK(v == r->V && l == r->L && ksc == r->kS_c && fb == r->f_bits && w == r->W, "meta mismatch %s", r->name);
        CHECK(f32_bits(centre) == f32_bits(r->centre), "centre mismatch %s", r->name);
        CHECK(f32_bits(unit) == r->unit_u32, "unit hex mismatch %s", r->name);
        CHECK(q4_bridge_fitq2_ring_words(i, 256u) == r->W, "ring_words %s", r->name);

        /* All-zero invariant */
        uint32_t z[48] = {0};
        uint8_t q[256];
        int8_t s8[256];
        CHECK(q4_bridge_fitq2_decode_ring(i, z, 256u, q, s8) == Q4_OK, "zero ring decode %s", r->name);
        for (int k = 0; k < 256; ++k) {
            CHECK(q[k] == 0u, "zero ring q[%d] != 0 for %s", k, r->name);
        }
    }

    /* Pad-bit and V=16 refusals matching check_spec_20.py */
    uint32_t b[48] = {0};
    CHECK(q4_bridge_fitq2_check_pad_bits(0, b, 32u) != 0, "fq0p5/32 must fail");
    CHECK(q4_bridge_fitq2_check_pad_bits(0, b, 96u) != 0, "fq0p5/96 must fail");
    b[7] = 1u;
    CHECK(q4_bridge_fitq2_check_pad_bits(7, b, 96u) != 0, "fq2p5/96 coarse pad bit must fail");
    b[7] = 0u; b[5] = 1u;
    CHECK(q4_bridge_fitq2_check_pad_bits(5, b, 96u) != 0, "fq1p75/96 coarse pad bit must fail");
    b[5] = 0u;
    CHECK(q4_bridge_fitq2_check_pad_bits(12, b, 112u) != 0, "fq5/112 invalid width must fail");
    /* Half-group fine pad refusals (fq3 / 48 vals -> n_steps=12 -> rem=4; fq5 / 48 vals -> n_steps=12 -> rem=4) */
    uint32_t bad_f1[16] = {0};
    bad_f1[3 + 2 - 1] = 0x10000000u; /* wc=3 (12*8=96 bits), wf=2 (ceil(12/8)) */
    CHECK(q4_bridge_fitq2_check_pad_bits(8, bad_f1, 48u) != 0, "fq3 half-group fine pad must fail");
    uint32_t bad_f3[16] = {0};
    bad_f3[3 + 5 - 1] = 0x40000000u; /* wc=3, wf=5 (ceil(36/8)) */
    CHECK(q4_bridge_fitq2_check_pad_bits(12, bad_f3, 48u) != 0, "fq5 half-group fine pad must fail");
}

static void test_all_15_codes_and_short_rings_0ulp(void) {
    const struct { int cid; uint32_t rvals; } cases[19] = {
        {0, 256u}, {1, 256u}, {2, 256u}, {3, 256u}, {4, 256u},
        {5, 256u}, {6, 256u}, {7, 256u}, {8, 256u}, {9, 256u},
        {10, 256u}, {11, 256u}, {12, 256u}, {13, 256u}, {14, 256u},
        {0, 64u}, {1, 192u}, {2, 160u}, {13, 128u},
    };
    for (int ci = 0; ci < 19; ++ci) {
        const int cid = cases[ci].cid;
        const uint32_t rvals = cases[ci].rvals;
        const ref_code_t *r = &REF_CODES[cid];
        uint32_t words[48] = {0};
        ref_make_valid_words(r, rvals, 0x123456789ABCDEF0ULL + (uint64_t)ci * 97ULL, words);

        uint8_t q_ref[256] = {0}, q_got[256] = {0};
        int8_t s8_got[256] = {0};
        ref_decode_ring(r, words, rvals, q_ref);
        int rc = q4_bridge_fitq2_decode_ring(cid, words, rvals, q_got, s8_got);
        CHECK(rc == Q4_OK, "decode_ring failed for %s/%u", r->name, rvals);
        for (uint32_t i = 0u; i < rvals; ++i) {
            CHECK(q_got[i] == q_ref[i], "%s/%u q[%u] mismatch: got %u want %u", r->name, rvals, i, q_got[i], q_ref[i]);
            int8_t want_s8 = (r->centre >= 64.0f) ? (int8_t)(q_ref[i] ^ 0x80u) : (int8_t)q_ref[i];
            CHECK(s8_got[i] == want_s8, "%s/%u s8[%u] mismatch", r->name, rvals, i);
        }

        /* Signed-i8 factored-centre dot equivalence via bridge API */
        int8_t a_s8[256];
        for (uint32_t i = 0u; i < rvals; ++i) {
            int v = ((int)i * 7 - 31) % 61;
            if (v == 0) v = 1;
            a_s8[i] = (int8_t)v;
        }
        float a_sc[8] = {
            0.03125f, 0.0625f, 0.046875f, 0.015625f,
            0.0234375f, 0.0546875f, 0.0390625f, 0.0703125f
        };
        float y_u = 0.0f, y_s = 0.0f;
        uint32_t b_a8 = (rvals % 128u == 0u) ? 128u : 32u;
        float unit = 0.0f;
        memcpy(&unit, &r->unit_u32, 4);
        CHECK(q4_bridge_fitq2_dot_row_factored_f32(cid, q_got, a_s8, a_sc, NULL, rvals, b_a8, unit, 0.1375f, &y_u, &y_s) == Q4_OK,
              "dot_row_factored failed %s/%u", r->name, rvals);
        CHECK(f32_bits(y_u) == f32_bits(y_s), "%s/%u signed-i8 factored dot bit mismatch: %g vs %g", r->name, rvals, y_u, y_s);
    }
}

static void test_block128_a8_ties_and_floor(void) {
    float x[256];
    memset(x, 0, sizeof(x));
    /* Block 0: exact ties-to-even with amax = 127.0 -> s_inv = 1.0 exact */
    x[0] =  127.0f;
    x[1] =    0.5f; /* -> 0 */
    x[2] =    1.5f; /* -> 2 */
    x[3] =    2.5f; /* -> 2 */
    x[4] =   -0.5f; /* -> 0 */
    x[5] =   -1.5f; /* -> -2 */
    x[6] =   -2.5f; /* -> -2 */
    x[7] = -127.0f;
    x[8] =    3.5f; /* -> 4 */
    x[9] =   -3.5f; /* -> -4 */
    /* Block 1: all zeros -> exact 1e-8f floor */

    int8_t a_out[256];
    float sc_out[2];
    int32_t sum_a[2];
    CHECK(q4_bridge_fitq2_quantize_a8(x, 1u, 256u, 128u, a_out, sc_out, sum_a) == Q4_OK, "quantize_a8 ok");
    CHECK(a_out[0] == 127 && a_out[1] == 0 && a_out[2] == 2 && a_out[3] == 2, "pos ties failed");
    CHECK(a_out[4] == 0 && a_out[5] == -2 && a_out[6] == -2 && a_out[7] == -127, "neg ties failed");
    CHECK(a_out[8] == 4 && a_out[9] == -4, "3.5 ties failed");
    CHECK(f32_bits(sc_out[0]) == f32_bits(1.0f), "block 0 scale must be 1.0f exact");
    CHECK(f32_bits(sc_out[1]) == f32_bits(1e-8f / 127.0f), "block 1 1e-8 floor scale bit mismatch");
    CHECK(sum_a[0] == 0 && sum_a[1] == 0, "sum_a mismatch: %d %d", sum_a[0], sum_a[1]);

    /* Non-128 K clamping (K=192 -> max_pow2_div=64 -> 3 blocks of 64) */
    float sc3[3];
    CHECK(q4_bridge_fitq2_quantize_a8(x, 1u, 192u, 128u, a_out, sc3, NULL) == Q4_OK, "K=192 clamp ok");
    CHECK(f32_bits(sc3[0]) == f32_bits(1.0f) && f32_bits(sc3[2]) == f32_bits(1e-8f / 127.0f), "K=192 block scales");

    /* Whole-token mode (a8_block_size = 0) */
    float sc1[1];
    CHECK(q4_bridge_fitq2_quantize_a8(x, 1u, 256u, 0u, a_out, sc1, NULL) == Q4_OK, "whole-token A8 ok");
    CHECK(f32_bits(sc1[0]) == f32_bits(1.0f), "whole-token scale");

    /* Invalid a8_block_size refusals */
    CHECK(q4_bridge_fitq2_quantize_a8(x, 1u, 256u, 8u, a_out, sc_out, NULL) != 0, "blk=8 must fail");
    CHECK(q4_bridge_fitq2_quantize_a8(x, 1u, 256u, 48u, a_out, sc_out, NULL) != 0, "blk=48 must fail");
}

static void test_packed_tile32_ftq2_and_ftq1_compat(void) {
    /* Build 32x16 non-square matrix in input_major, TILE32, and self-contained FTQ2 blob;
     * verify all three produce 0-ULP bit-identical FP32 outputs under rot_in=16 + rot_out=16 + signs! */
    const int cid = 10; /* fq4, W=32 */
    const ref_code_t *r = &REF_CODES[cid];
    uint32_t im_streams[1 * 2 * 32]; /* [K/16=1, N/16=2, W=32] */
    ref_make_valid_words(r, 256u, 0xCAFE0001ULL, im_streams + 0u);
    ref_make_valid_words(r, 256u, 0xCAFE0002ULL, im_streams + 32u);

    uint32_t t32_streams[1 * 1 * 32 * 32];
    memset(t32_streams, 0, sizeof(t32_streams));
    for (uint32_t w = 0u; w < 32u; ++w) {
        t32_streams[w * 32u + 0u] = im_streams[0u + w];
        t32_streams[w * 32u + 1u] = im_streams[32u + w];
    }

    float s_row[32];
    for (uint32_t i = 0u; i < 32u; ++i) s_row[i] = 0.05f + 0.005f * (float)i;
    uint32_t in_sig[1]  = { 0x0000A55Au };
    uint32_t out_sig[1] = { 0x5A5AA5A5u };
    float unit = 0.0f;
    memcpy(&unit, &r->unit_u32, 4);

    float out_im[32 * 16], out_t32[32 * 16], out_blob[32 * 16];
    CHECK(q4_bridge_fitq2_dequant_packed(cid, 0, im_streams, 64u, s_row, unit, 32u, 16u, 16u, 16u, in_sig, out_sig, out_im) == Q4_OK, "dequant_packed im");
    CHECK(q4_bridge_fitq2_dequant_packed(cid, 1, t32_streams, 1024u, s_row, unit, 32u, 16u, 16u, 16u, in_sig, out_sig, out_t32) == Q4_OK, "dequant_packed t32");

    /* Build frozen ABI FTQ2 128B-header blob (q4_fitq2_mat_hdr_t, layout=10) */
    const uint32_t tiles_off = 128u;
    const uint32_t srow_off = tiles_off + (uint32_t)sizeof(t32_streams);
    const uint32_t insign_off = srow_off + (uint32_t)sizeof(s_row);
    const uint32_t outsign_off = insign_off + 128u;
    const size_t blob_sz = outsign_off + 128u;
    uint8_t *blob = (uint8_t *)calloc(1u, blob_sz);
    CHECK(blob != NULL, "calloc FTQ2 blob");
    if (blob) {
        q4_fitq2_mat_hdr_t hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.magic = Q4_FITQ2_MAT_MAGIC;
        hdr.version = Q4_FITQ2_MAT_VERSION;
        hdr.code_id = (uint16_t)cid;
        hdr.flags = Q4_FITQ2_FLAG_IN_SIGNS | Q4_FITQ2_FLAG_OUT_SIGNS | Q4_FITQ2_FLAG_SROW_FP32;
        hdr.a8_block_size = 128u;
        hdr.rot_in = 16u;
        hdr.rot_out = 16u;
        hdr.n_rows = 32u;
        hdr.n_cols = 16u;
        hdr.unit_f32 = unit;
        hdr.centre_f32 = r->centre;
        hdr.tile_words = r->W;
        hdr.tiles_off = tiles_off;
        hdr.srow_off = srow_off;
        hdr.insign_off = insign_off;
        hdr.outsign_off = outsign_off;
        hdr.total_bytes = (uint32_t)blob_sz;
        memcpy(blob, &hdr, sizeof(hdr));
        memcpy(blob + tiles_off, t32_streams, sizeof(t32_streams));
        memcpy(blob + srow_off, s_row, sizeof(s_row));
        memcpy(blob + insign_off, in_sig, 4u);
        memcpy(blob + outsign_off, out_sig, 4u);

        CHECK(q4_bridge_dequant_matrix_bounded(90u, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0, blob, blob_sz, NULL, 32u, 16u, 0u, 0u, 0u, out_blob) == Q4_OK, "FTQ2 blob dequant");
        for (int i = 0; i < 32 * 16; ++i) {
            CHECK(f32_bits(out_im[i]) == f32_bits(out_t32[i]), "im vs t32 bit diff at %d", i);
            CHECK(f32_bits(out_im[i]) == f32_bits(out_blob[i]), "im vs FTQ2 blob bit diff at %d", i);
        }
        /* Also test TILE_INMAJOR flag (bit 3) */
        hdr.flags |= Q4_FITQ2_FLAG_TILE_INMAJOR;
        memcpy(blob, &hdr, sizeof(hdr));
        CHECK(q4_bridge_dequant_matrix_bounded(90u, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0, blob, blob_sz, NULL, 32u, 16u, 0u, 0u, 0u, out_blob) == Q4_OK, "FTQ2 blob TILE_INMAJOR dequant");
        for (int i = 0; i < 32 * 16; ++i) {
            CHECK(f32_bits(out_im[i]) == f32_bits(out_blob[i]), "im vs FTQ2 TILE_INMAJOR bit diff at %d", i);
        }
        /* Truncated FTQ2 blob MUST fail closed */
        CHECK(q4_bridge_dequant_matrix_bounded(90u, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0, blob, blob_sz - 1u, NULL, 32u, 16u, 0u, 0u, 0u, out_blob) != Q4_OK, "truncated FTQ2 blob must fail");
        /* Missing mandatory SROW_FP32 flag MUST fail closed */
        hdr.flags &= (uint16_t)(~Q4_FITQ2_FLAG_SROW_FP32);
        memcpy(blob, &hdr, sizeof(hdr));
        CHECK(q4_bridge_dequant_matrix_bounded(90u, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0, blob, blob_sz, NULL, 32u, 16u, 0u, 0u, 0u, out_blob) != Q4_OK, "FTQ2 missing SROW_FP32 must fail");
        free(blob);
    }

    /* FITQ 1.0 FTQ1 backward-compatibility regression check (t2, 16x16) */
    uint32_t v1_t32[16 * 32];
    memset(v1_t32, 0, sizeof(v1_t32));
    for (uint32_t w = 0u; w < 16u; ++w) v1_t32[w * 32u + 0u] = 0x13579BDFu ^ (w * 0x01010101u);
    uint16_t v1_srow[16];
    for (int i = 0; i < 16; ++i) v1_srow[i] = q4_f32_to_f16_bits(0.125f);
    const size_t v1_sz = 128u + sizeof(v1_t32) + sizeof(v1_srow);
    uint8_t *v1_blob = (uint8_t *)calloc(1u, v1_sz);
    CHECK(v1_blob != NULL, "calloc FTQ1 blob");
    if (v1_blob) {
        q4_fitq_mat_hdr_t h1;
        memset(&h1, 0, sizeof(h1));
        h1.magic = Q4_FITQ_MAT_MAGIC;
        h1.code_id = FITQ_CODE_T2;
        h1.rot_in = 1u;
        h1.rot_out = 1u;
        h1.n_rows = 16u;
        h1.n_cols = 16u;
        h1.unit_f32 = FITQ_UNIT_T2_F32;
        h1.c256 = FITQ_SYAV_C256;
        h1.tiles_off = 128u;
        h1.srow_off = 128u + (uint32_t)sizeof(v1_t32);
        memcpy(v1_blob, &h1, sizeof(h1));
        memcpy(v1_blob + h1.tiles_off, v1_t32, sizeof(v1_t32));
        memcpy(v1_blob + h1.srow_off, v1_srow, sizeof(v1_srow));
        float v1_out[256];
        CHECK(q4_bridge_dequant_matrix_bounded(Q4_QT_HVX_FITQ_T2, Q4_LAYOUT_HVX_FITQ32, 0u, 0, v1_blob, v1_sz, NULL, 16u, 16u, 0u, 0u, 0u, v1_out) == Q4_OK, "FTQ1 t2 compat");
        uint8_t q1[256] = {0};
        fitq_decode_tile32_lane(v1_t32, 0u, FITQ_CODE_T2, q1, NULL);
        const float sc = FITQ_UNIT_T2_F32 * q4_f16_to_f32_bits(v1_srow[0]) * (1.0f / 256.0f);
        for (int i = 0; i < 256; ++i) {
            float want = (float)(256 * (int32_t)q1[i] - FITQ_SYAV_C256) * sc;
            CHECK(f32_bits(v1_out[i]) == f32_bits(want), "FTQ1 t2 compat bit diff at %d", i);
        }
        free(v1_blob);
    }

    /* packedrow (row_dim = 256 + 64 = 320 for fq0p5) + plain8 */
    uint32_t pr_words[2 * (4 + 1)]; /* 2 rows, each 1 full tile (4 w) + 64-val tail ring (1 w) */
    ref_make_valid_words(&REF_CODES[0], 256u, 0xAAAA0001ULL, pr_words + 0);
    ref_make_valid_words(&REF_CODES[0], 64u,  0xAAAA0002ULL, pr_words + 4);
    ref_make_valid_words(&REF_CODES[0], 256u, 0xAAAA0003ULL, pr_words + 5);
    ref_make_valid_words(&REF_CODES[0], 64u,  0xAAAA0004ULL, pr_words + 9);
    uint16_t pr_sc[2] = { q4_f32_to_f16_bits(0.25f), q4_f32_to_f16_bits(0.5f) };
    float pr_out[2 * 320];
    float fq0p5_u = 0.0f;
    memcpy(&fq0p5_u, &REF_CODES[0].unit_u32, 4);
    CHECK(q4_bridge_fitq2_dequant_packedrow(0, pr_words, 10u, pr_sc, fq0p5_u, 2u, 320u, pr_out) == Q4_OK, "packedrow ok");

    uint8_t p8_u8[16 * 16];
    for (int i = 0; i < 256; ++i) p8_u8[i] = (uint8_t)i;
    float p8_sr[16], p8_out[256];
    for (int i = 0; i < 16; ++i) p8_sr[i] = 0.01f * (float)(i + 1);
    CHECK(q4_bridge_fitq2_dequant_plain8(p8_u8, 256u, p8_sr, 16u, 16u, 1u, 1u, NULL, NULL, p8_out) == Q4_OK, "plain8 ok");
    for (int r0 = 0; r0 < 16; ++r0) {
        for (int c0 = 0; c0 < 16; ++c0) {
            float want = p8_sr[r0] * (float)((int)p8_u8[r0 * 16 + c0] - 128);
            CHECK(f32_bits(p8_out[r0 * 16 + c0]) == f32_bits(want), "plain8 bit diff (%d,%d)", r0, c0);
        }
    }

    /* FTQ2 blob code_id=15 (plain8, W=64, layout=10): frozen ABI flat row-major uint8_t[n_rows][n_cols]
     * Tested on non-512-row 32x16 matrix with rot_in=16 + in_signs and 128B-aligned offsets */
    uint8_t p8_32x16[32 * 16];
    for (int i = 0; i < 32 * 16; ++i) p8_32x16[i] = (uint8_t)((i * 37 + 11) & 0xFF);
    float p8_sr32[32], p8_ref32[32 * 16], p8_blob_out32[32 * 16];
    for (int i = 0; i < 32; ++i) p8_sr32[i] = 0.01f * (float)(i + 1);
    CHECK(q4_bridge_fitq2_dequant_plain8(p8_32x16, sizeof(p8_32x16), p8_sr32, 32u, 16u, 16u, 1u, in_sig, NULL, p8_ref32) == Q4_OK, "plain8 32x16 rot ok");

    const uint32_t p8_tiles_off = 128u;
    const uint32_t p8_srow_off = (p8_tiles_off + (uint32_t)sizeof(p8_32x16) + 127u) & ~127u; /* 640 */
    const uint32_t p8_insig_off = (p8_srow_off + (uint32_t)sizeof(p8_sr32) + 127u) & ~127u; /* 768 */
    const size_t p8_blob_sz = (size_t)p8_insig_off + 128u;                                   /* 896 */
    uint8_t *p8_blob = (uint8_t *)calloc(1u, p8_blob_sz);
    CHECK(p8_blob != NULL, "calloc FTQ2 plain8 blob");
    if (p8_blob) {
        q4_fitq2_mat_hdr_t hp8;
        memset(&hp8, 0, sizeof(hp8));
        hp8.magic = Q4_FITQ2_MAT_MAGIC;
        hp8.version = Q4_FITQ2_MAT_VERSION;
        hp8.code_id = 15u;
        hp8.flags = Q4_FITQ2_FLAG_SROW_FP32 | Q4_FITQ2_FLAG_SIGNED_I8 | Q4_FITQ2_FLAG_IN_SIGNS;
        hp8.a8_block_size = 128u;
        hp8.rot_in = 16u;
        hp8.rot_out = 1u;
        hp8.n_rows = 32u;
        hp8.n_cols = 16u;
        hp8.unit_f32 = 1.0f;
        hp8.centre_f32 = 128.0f;
        hp8.tile_words = 64u;
        hp8.tiles_off = p8_tiles_off;
        hp8.srow_off = p8_srow_off;
        hp8.insign_off = p8_insig_off;
        hp8.total_bytes = (uint32_t)p8_blob_sz;
        memcpy(p8_blob, &hp8, sizeof(hp8));
        memcpy(p8_blob + hp8.tiles_off, p8_32x16, sizeof(p8_32x16));
        memcpy(p8_blob + hp8.srow_off, p8_sr32, sizeof(p8_sr32));
        memcpy(p8_blob + hp8.insign_off, in_sig, 4u);
        CHECK(q4_bridge_dequant_matrix_bounded(95u, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0, p8_blob, p8_blob_sz, NULL, 32u, 16u, 0u, 0u, 0u, p8_blob_out32) == Q4_OK, "FTQ2 plain8 flat row-major blob dequant");
        for (int i = 0; i < 32 * 16; ++i) {
            CHECK(f32_bits(p8_blob_out32[i]) == f32_bits(p8_ref32[i]), "FTQ2 plain8 32x16 bit diff at %d", i);
        }
        /* Truncated plain8 FTQ2 blob MUST fail closed */
        CHECK(q4_bridge_dequant_matrix_bounded(95u, Q4_LAYOUT_HVX_FITQ2_32, 0u, 0, p8_blob, p8_blob_sz - 1u, NULL, 32u, 16u, 0u, 0u, 0u, p8_blob_out32) != Q4_OK, "truncated FTQ2 plain8 blob must fail");
        free(p8_blob);
    }
}

int main(void) {
    test_metadata_and_refusals();
    test_all_15_codes_and_short_rings_0ulp();
    test_block128_a8_ties_and_floor();
    test_packed_tile32_ftq2_and_ftq1_compat();
    if (g_fails != 0) {
        fprintf(stderr, "FITQ2 C11 BRIDGE UNIT TEST FAILED: %d failure(s)\n", g_fails);
        return 1;
    }
    printf("FITQ2 C11 BRIDGE UNIT TEST PASS (15 codes + 4 short rings + A8 ties/1e-8 + FTQ2/FTQ1 + packedrow/plain8, 0 failures)\n");
    return 0;
}
