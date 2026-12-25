/* SPDX-License-Identifier: Apache-2.0 */
/*
 * fitq2_ref.h — Clean-room ISO C11 bit-exact scalar reference decoders for
 * Harmony V7 x FITQ 2.0.0 unified 15-code trellis ladder (fq0p5..fq6 + plain8),
 * planar fine unpacking (f_bits 0..4), short packedrow rings, factored-centre
 * signed-i8 lowering, normative block-128 dynamic A8 (ties-to-even + 1e-8 floor),
 * and Harmony HVX-lockstep TILE32 pack/unpack helpers.
 *
 * Includes or derived from FITQ by Morrowmake (https://github.com/Morrowmake/fitq),
 * Apache-2.0 / CC-BY-4.0 (FITQ 2.0.0 FORMAT.md §1-§4 & check_spec_20.py).
 *
 * Zero GPL/AGPL/LGPL/OOML/CC-BY-NC code. Zero LUTs. Zero dynamic allocation.
 * Tile geometry: 16x16 weights (256 weights = (256/V) steps x V consecutive lanes).
 * Separate [coarse][fine] circular MSB-first ring layout per FORMAT.md §3.
 */
#ifndef HARMONY_FITQ2_REF_H
#define HARMONY_FITQ2_REF_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Unified 15-Code FITQ 2.0 Trellis Ladder + plain8 (FORMAT.md §2)
 * ========================================================================= */

typedef enum fitq2_code_id_e {
    FITQ2_CODE_FQ0P5  = 0,  /* 0.50 bpw, V16_LIN,  V=16, L=32, kS_c=8,  f=0, W=4  (16 B/tile)  */
    FITQ2_CODE_FQ0P75 = 1,  /* 0.75 bpw, V16_TERN, V=16, L=32, kS_c=12, f=0, W=6  (24 B/tile)  */
    FITQ2_CODE_FQ1    = 2,  /* 1.00 bpw, U4_V8,    V=8,  L=32, kS_c=8,  f=0, W=8  (32 B/tile)  */
    FITQ2_CODE_FQ1P25 = 3,  /* 1.25 bpw, Q2,       V=8,  L=32, kS_c=10, f=0, W=10 (40 B/tile)  */
    FITQ2_CODE_FQ1P5  = 4,  /* 1.50 bpw, Q2,       V=8,  L=32, kS_c=12, f=0, W=12 (48 B/tile)  */
    FITQ2_CODE_FQ1P75 = 5,  /* 1.75 bpw, Q2,       V=4,  L=32, kS_c=7,  f=0, W=14 (56 B/tile)  */
    FITQ2_CODE_FQ2    = 6,  /* 2.00 bpw, Q3,       V=4,  L=32, kS_c=8,  f=0, W=16 (64 B/tile)  */
    FITQ2_CODE_FQ2P5  = 7,  /* 2.50 bpw, Q3,       V=4,  L=32, kS_c=10, f=0, W=20 (80 B/tile)  */
    FITQ2_CODE_FQ3    = 8,  /* 3.00 bpw, Q2+1f,    V=4,  L=32, kS_c=8,  f=1, W=24 (96 B/tile)  */
    FITQ2_CODE_FQ3P5  = 9,  /* 3.50 bpw, Q2+2f,    V=4,  L=24, kS_c=6,  f=2, W=28 (112 B/tile) */
    FITQ2_CODE_FQ4    = 10, /* 4.00 bpw, Q3+2f,    V=4,  L=32, kS_c=8,  f=2, W=32 (128 B/tile) */
    FITQ2_CODE_FQ4P5  = 11, /* 4.50 bpw, Q3+2f,    V=4,  L=32, kS_c=10, f=2, W=36 (144 B/tile) */
    FITQ2_CODE_FQ5    = 12, /* 5.00 bpw, Q3+3f,    V=4,  L=32, kS_c=8,  f=3, W=40 (160 B/tile) */
    FITQ2_CODE_FQ5P5  = 13, /* 5.50 bpw, Q3+4f,    V=4,  L=24, kS_c=6,  f=4, W=44 (176 B/tile) */
    FITQ2_CODE_FQ6    = 14, /* 6.00 bpw, Q4+4f,    V=4,  L=32, kS_c=8,  f=4, W=48 (192 B/tile) */
    FITQ2_CODE_PLAIN8 = 15  /* 8.00 bpw, plain8,   raw u8[N,K], q = u - 128, FP32 s_row        */
} fitq2_code_id_t;

#define FITQ2_N_TRELLIS_CODES  15u
#define FITQ2_MAX_TILE_WORDS   48u
#define FITQ2_A8_DEFAULT_BLOCK 128u
#define FITQ2_A8_FLOOR_F32     1e-8f

/* Exact single-tile (16x16 = 256w) and TILE32 (512x16 = 8192w) byte sizes */
#define FITQ2_TILE_BYTES_FQ0P5   16u
#define FITQ2_TILE_BYTES_FQ0P75  24u
#define FITQ2_TILE_BYTES_FQ1     32u
#define FITQ2_TILE_BYTES_FQ1P25  40u
#define FITQ2_TILE_BYTES_FQ1P5   48u
#define FITQ2_TILE_BYTES_FQ1P75  56u
#define FITQ2_TILE_BYTES_FQ2     64u
#define FITQ2_TILE_BYTES_FQ2P5   80u
#define FITQ2_TILE_BYTES_FQ3     96u
#define FITQ2_TILE_BYTES_FQ3P5   112u
#define FITQ2_TILE_BYTES_FQ4     128u
#define FITQ2_TILE_BYTES_FQ4P5   144u
#define FITQ2_TILE_BYTES_FQ5     160u
#define FITQ2_TILE_BYTES_FQ5P5   176u
#define FITQ2_TILE_BYTES_FQ6     192u

#define FITQ2_TILE32_BYTES_FQ0P5   512u
#define FITQ2_TILE32_BYTES_FQ0P75  768u
#define FITQ2_TILE32_BYTES_FQ1     1024u
#define FITQ2_TILE32_BYTES_FQ1P25  1280u
#define FITQ2_TILE32_BYTES_FQ1P5   1536u
#define FITQ2_TILE32_BYTES_FQ1P75  1792u
#define FITQ2_TILE32_BYTES_FQ2     2048u
#define FITQ2_TILE32_BYTES_FQ2P5   2560u
#define FITQ2_TILE32_BYTES_FQ3     3072u
#define FITQ2_TILE32_BYTES_FQ3P5   3584u
#define FITQ2_TILE32_BYTES_FQ4     4096u
#define FITQ2_TILE32_BYTES_FQ4P5   4608u
#define FITQ2_TILE32_BYTES_FQ5     5120u
#define FITQ2_TILE32_BYTES_FQ5P5   5632u
#define FITQ2_TILE32_BYTES_FQ6     6144u

typedef enum fitq2_mode_id_e {
    FITQ2_MODE_Q2       = 1,
    FITQ2_MODE_Q3       = 2,
    FITQ2_MODE_Q4       = 3,
    FITQ2_MODE_U4_V8    = 16,
    FITQ2_MODE_V16_TERN = 17,
    FITQ2_MODE_V16_LIN  = 19
} fitq2_mode_id_t;

typedef enum fitq2_err_e {
    FITQ2_OK               =  0,
    FITQ2_ERR_INVALID_ARG  = -1,
    FITQ2_ERR_COARSE_PAD   = -2,
    FITQ2_ERR_FINE_PAD     = -3,
    FITQ2_ERR_UNKNOWN_CODE = -4
} fitq2_err_t;

/* Frozen FITQ 2.0 32-bit unsigned hash multipliers (FORMAT.md §2) */
static const uint32_t FITQ2_K0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};

static const uint32_t FITQ2_K1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

typedef struct fitq2_code_s {
    const char *name;
    uint8_t     code_id;      /* FITQ2_CODE_FQ0P5 .. FITQ2_CODE_FQ6 */
    uint8_t     mode_id;      /* fitq2_mode_id_t */
    uint8_t     V;            /* 4, 8, or 16 weights/step */
    uint8_t     L;            /* 24 or 32 circular window bits */
    uint8_t     kS_c;         /* coarse bits/step */
    uint8_t     f_bits;       /* planar fine bits/weight (0..4) */
    uint8_t     sc;           /* coarse Vernier multiplier */
    uint8_t     delta;        /* fine Vernier multiplier */
    uint8_t     W;            /* u32 words per full 256-weight tile */
    uint8_t     q_max;        /* max emitted unsigned code value (<= 240) */
    uint8_t     needs_xor_s8; /* 0 for fq0p5..fq4p5 (q<=57); 1 for fq5/fq5p5/fq6 */
    uint8_t     pad0;
    int32_t     centre_x2;    /* exact 2 * centre integer */
    float       centre;       /* exact mathematical centre */
    uint32_t    unit_u32;     /* informative default FP32 unit bits (FORMAT.md §2) */
} fitq2_code_t;

static const fitq2_code_t FITQ2_CODES[FITQ2_N_TRELLIS_CODES] = {
    { "fq0p5",  FITQ2_CODE_FQ0P5,  FITQ2_MODE_V16_LIN,  16u, 32u,  8u, 0u, 1u, 0u,  4u,   3u, 0u, 0u,   3,   1.5f, 0x3F40BFF2u },
    { "fq0p75", FITQ2_CODE_FQ0P75, FITQ2_MODE_V16_TERN, 16u, 32u, 12u, 0u, 1u, 0u,  6u,   2u, 0u, 0u,   2,   1.0f, 0x3FA43882u },
    { "fq1",    FITQ2_CODE_FQ1,    FITQ2_MODE_U4_V8,     8u, 32u,  8u, 0u, 1u, 0u,  8u,  15u, 0u, 0u,  15,   7.5f, 0x3E56958Au },
    { "fq1p25", FITQ2_CODE_FQ1P25, FITQ2_MODE_Q2,        8u, 32u, 10u, 0u, 1u, 0u, 10u,  30u, 0u, 0u,  30,  15.0f, 0x3E18AD25u },
    { "fq1p5",  FITQ2_CODE_FQ1P5,  FITQ2_MODE_Q2,        8u, 32u, 12u, 0u, 1u, 0u, 12u,  30u, 0u, 0u,  30,  15.0f, 0x3E19EED5u },
    { "fq1p75", FITQ2_CODE_FQ1P75, FITQ2_MODE_Q2,        4u, 32u,  7u, 0u, 1u, 0u, 14u,  30u, 0u, 0u,  30,  15.0f, 0x3E24ED9Bu },
    { "fq2",    FITQ2_CODE_FQ2,    FITQ2_MODE_Q3,        4u, 32u,  8u, 0u, 1u, 0u, 16u,  45u, 0u, 0u,  45,  22.5f, 0x3E004030u },
    { "fq2p5",  FITQ2_CODE_FQ2P5,  FITQ2_MODE_Q3,        4u, 32u, 10u, 0u, 1u, 0u, 20u,  45u, 0u, 0u,  45,  22.5f, 0x3E05617Au },
    { "fq3",    FITQ2_CODE_FQ3,    FITQ2_MODE_Q2,        4u, 32u,  8u, 1u, 1u, 8u, 24u,  38u, 0u, 0u,  38,  19.0f, 0x3E18A01Cu },
    { "fq3p5",  FITQ2_CODE_FQ3P5,  FITQ2_MODE_Q2,        4u, 24u,  6u, 2u, 1u, 4u, 28u,  42u, 0u, 0u,  42,  21.0f, 0x3E14F4B8u },
    { "fq4",    FITQ2_CODE_FQ4,    FITQ2_MODE_Q3,        4u, 32u,  8u, 2u, 1u, 4u, 32u,  57u, 0u, 0u,  57,  28.5f, 0x3DF62ACFu },
    { "fq4p5",  FITQ2_CODE_FQ4P5,  FITQ2_MODE_Q3,        4u, 32u, 10u, 2u, 1u, 4u, 36u,  57u, 0u, 0u,  57,  28.5f, 0x3DFCE181u },
    { "fq5",    FITQ2_CODE_FQ5,    FITQ2_MODE_Q3,        4u, 32u,  8u, 3u, 4u, 7u, 40u, 229u, 1u, 0u, 229, 114.5f, 0x3D073D59u },
    { "fq5p5",  FITQ2_CODE_FQ5P5,  FITQ2_MODE_Q3,        4u, 24u,  6u, 4u, 3u, 4u, 44u, 195u, 1u, 0u, 195,  97.5f, 0x3D1DDC2Bu },
    { "fq6",    FITQ2_CODE_FQ6,    FITQ2_MODE_Q4,        4u, 32u,  8u, 4u, 3u, 4u, 48u, 240u, 1u, 0u, 240, 120.0f, 0x3D116618u }
};

/* =========================================================================
 * Code Lookup & Bit-Exact FP32 Helpers
 * ========================================================================= */

static inline float fitq2_u32_to_f32(uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint32_t fitq2_f32_to_u32(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    return bits;
}

static inline const fitq2_code_t *fitq2_code_by_id(int code_id) {
    if (code_id < 0 || (uint32_t)code_id >= FITQ2_N_TRELLIS_CODES) {
        return NULL;
    }
    return &FITQ2_CODES[code_id];
}

static inline const fitq2_code_t *fitq2_code_by_name(const char *name) {
    if (!name) {
        return NULL;
    }
    for (uint32_t i = 0u; i < FITQ2_N_TRELLIS_CODES; ++i) {
        if (strcmp(FITQ2_CODES[i].name, name) == 0) {
            return &FITQ2_CODES[i];
        }
    }
    return NULL;
}

/* Legacy FITQ 1.0 trellis codes are illegal in Container v2 (FORMAT.md §1.2). */
static inline int fitq2_is_legacy_v1_name(const char *name) {
    if (!name) {
        return 0;
    }
    return (strcmp(name, "t2") == 0   || strcmp(name, "t2p5") == 0 ||
            strcmp(name, "t3") == 0   || strcmp(name, "t3p5") == 0 ||
            strcmp(name, "t4") == 0   || strcmp(name, "t5") == 0   ||
            strcmp(name, "t6") == 0) ? 1 : 0;
}

static inline float fitq2_default_unit_f32(const fitq2_code_t *c) {
    return c ? fitq2_u32_to_f32(c->unit_u32) : 0.0f;
}

static inline uint32_t fitq2_tile_words(int code_id) {
    const fitq2_code_t *c = fitq2_code_by_id(code_id);
    if (c) {
        return (uint32_t)c->W;
    }
    return (code_id == FITQ2_CODE_PLAIN8) ? 64u : 0u;
}

static inline uint32_t fitq2_tile_bytes(int code_id) {
    return fitq2_tile_words(code_id) * 4u;
}

static inline uint32_t fitq2_tile32_bytes(int code_id) {
    return fitq2_tile_words(code_id) * 128u;
}

/* Signed-i8 lowering metadata (FORMAT.md §2.2):
 *   - fq0p5..fq4p5: q in [0..57] <= 127 -> 0 XOR, centre_s8 = centre
 *   - fq5/fq5p5/fq6/plain8: q_s8 = (int8_t)(q ^ 0x80u), centre_s8 = centre - 128.0f */
static inline int fitq2_code_needs_xor_s8(int code_id) {
    if (code_id == FITQ2_CODE_PLAIN8) {
        return 1;
    }
    const fitq2_code_t *c = fitq2_code_by_id(code_id);
    return c ? (int)c->needs_xor_s8 : 0;
}

static inline float fitq2_code_centre(int code_id) {
    if (code_id == FITQ2_CODE_PLAIN8) {
        return 128.0f;
    }
    const fitq2_code_t *c = fitq2_code_by_id(code_id);
    return c ? c->centre : 0.0f;
}

static inline float fitq2_code_centre_s8(int code_id) {
    if (code_id == FITQ2_CODE_PLAIN8) {
        return 0.0f;
    }
    const fitq2_code_t *c = fitq2_code_by_id(code_id);
    if (!c) {
        return 0.0f;
    }
    return c->needs_xor_s8 ? (c->centre - 128.0f) : c->centre;
}

static inline int8_t fitq2_q_to_s8(uint8_t q, int code_id) {
    return fitq2_code_needs_xor_s8(code_id) ? (int8_t)(q ^ 0x80u) : (int8_t)q;
}

/* Exact normative FP32 dequantization chain (FORMAT.md §2):
 *   w_tilde = ((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row) */
static inline float fitq2_dequant_f32(uint8_t q, float centre, float unit_f32, float s_row_f32) {
    const float d = (float)q - centre;
    const float u = d * unit_f32;
    return u * s_row_f32;
}

/* =========================================================================
 * Ring Geometry, Pad-Bit Validation & Stream Decoders (FORMAT.md §2.1 & §3)
 * ========================================================================= */

static inline void fitq2_ring_word_counts(const fitq2_code_t *c, uint32_t n_steps,
                                          uint32_t *w_c_out, uint32_t *w_f_out) {
    const uint32_t wc = (n_steps * (uint32_t)c->kS_c + 31u) / 32u;
    uint32_t wf = 0u;
    if (c->f_bits == 1u) {
        wf = (n_steps + 7u) / 8u;
    } else if (c->f_bits == 2u) {
        wf = n_steps / 4u;
    } else if (c->f_bits == 3u) {
        wf = (3u * n_steps + 7u) / 8u;
    } else if (c->f_bits == 4u) {
        wf = n_steps / 2u;
    }
    if (w_c_out) *w_c_out = wc;
    if (w_f_out) *w_f_out = wf;
}

/* Fail-closed pad-bit and V=16 width validator (FORMAT.md §3).
 * Returns FITQ2_OK (0) if valid, or negative fitq2_err_t on any violation. */
static inline int fitq2_check_pad_bits(const fitq2_code_t *c, const uint32_t *w,
                                       uint32_t ring_vals) {
    if (!c || !w) {
        return FITQ2_ERR_INVALID_ARG;
    }
    if (ring_vals == 0u || ring_vals > 256u || (ring_vals % 32u) != 0u) {
        return FITQ2_ERR_INVALID_ARG;
    }
    if (c->V == 16u && (ring_vals % 64u) != 0u) {
        return FITQ2_ERR_INVALID_ARG;
    }
    const uint32_t n_steps = ring_vals / (uint32_t)c->V;
    if (n_steps * (uint32_t)c->kS_c < (uint32_t)c->L) {
        return FITQ2_ERR_INVALID_ARG;
    }
    if ((n_steps % 4u) != 0u) {
        return FITQ2_ERR_INVALID_ARG;
    }
    uint32_t wc = 0u, wf = 0u;
    fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    const uint32_t cpad = 32u * wc - n_steps * (uint32_t)c->kS_c;
    if (cpad > 0u && (w[wc - 1u] & ((1u << cpad) - 1u)) != 0u) {
        return FITQ2_ERR_COARSE_PAD;
    }
    if (c->f_bits == 1u && (n_steps % 8u) == 4u) {
        if ((w[wc + wf - 1u] & 0xF0F0F0F0u) != 0u) {
            return FITQ2_ERR_FINE_PAD;
        }
    } else if (c->f_bits == 3u && (n_steps % 8u) == 4u) {
        if (((w[wc + wf - 2u] | w[wc + wf - 1u]) & 0xC0C0C0C0u) != 0u) {
            return FITQ2_ERR_FINE_PAD;
        }
    }
    return FITQ2_OK;
}

/* Total u32 stream words for a packedrow of width d (0 if d violates FORMAT.md §3). */
static inline uint32_t fitq2_packedrow_words(const fitq2_code_t *c, uint32_t row_width) {
    if (!c || row_width == 0u || (row_width % 32u) != 0u) {
        return 0u;
    }
    if (c->V == 16u && (row_width % 64u) != 0u) {
        return 0u;
    }
    const uint32_t n_full = row_width / 256u;
    const uint32_t rem    = row_width % 256u;
    uint32_t total = n_full * (uint32_t)c->W;
    if (rem > 0u) {
        const uint32_t n_steps = rem / (uint32_t)c->V;
        if ((n_steps % 4u) != 0u || n_steps * (uint32_t)c->kS_c < (uint32_t)c->L) {
            return 0u;
        }
        uint32_t wc = 0u, wf = 0u;
        fitq2_ring_word_counts(c, n_steps, &wc, &wf);
        total += wc + wf;
    }
    return total;
}

static inline uint32_t fitq2_get_bit_msb(const uint32_t *w, uint32_t bit_pos) {
    return (w[bit_pos >> 5] >> (31u - (bit_pos & 31u))) & 1u;
}

/* Decode one FITQ 2.0 ring (full 256-value tile or valid short packedrow tail ring).
 * Validates geometry and pad bits (fail-closed) before emitting out_q[ring_vals]
 * and optional signed-i8 lowered out_s8[ring_vals]. */
static inline int fitq2_decode_ring_s8(const fitq2_code_t *c, const uint32_t *w,
                                       uint32_t ring_vals, uint8_t *out_q,
                                       int8_t *out_s8) {
    if (!out_q) {
        return FITQ2_ERR_INVALID_ARG;
    }
    const int chk = fitq2_check_pad_bits(c, w, ring_vals);
    if (chk != FITQ2_OK) {
        return chk;
    }

    const uint32_t n_steps = ring_vals / (uint32_t)c->V;
    uint32_t wc = 0u, wf = 0u;
    fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    const uint32_t B = n_steps * (uint32_t)c->kS_c;

    /* Unpack planar fine words into 4-lane per-step fw[0..n_steps-1] (FORMAT.md §3). */
    uint32_t fw[64];
    memset(fw, 0, sizeof(fw));
    if (c->f_bits > 0u) {
        const uint32_t *pw = w + wc;
        if (c->f_bits == 1u) {
            const uint32_t ng  = n_steps / 8u;
            const uint32_t rem = n_steps % 8u;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t u = pw[g];
                for (uint32_t s = 0u; s < 8u; ++s) {
                    fw[8u * g + s] = (u >> s) & 0x01010101u;
                }
            }
            if (rem == 4u) {
                const uint32_t u = pw[ng];
                for (uint32_t s = 0u; s < 4u; ++s) {
                    fw[8u * ng + s] = (u >> s) & 0x01010101u;
                }
            }
        } else if (c->f_bits == 2u) {
            for (uint32_t g = 0u; g < n_steps / 4u; ++g) {
                const uint32_t u = pw[g];
                for (uint32_t s = 0u; s < 4u; ++s) {
                    fw[4u * g + s] = (u >> (2u * s)) & 0x03030303u;
                }
            }
        } else if (c->f_bits == 3u) {
            const uint32_t ng  = n_steps / 8u;
            const uint32_t rem = n_steps % 8u;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t u0 = pw[3u * g + 0u];
                const uint32_t u1 = pw[3u * g + 1u];
                const uint32_t u2 = pw[3u * g + 2u];
                fw[8u * g + 0u] = u0 & 0x07070707u;
                fw[8u * g + 1u] = (u0 >> 3) & 0x07070707u;
                fw[8u * g + 2u] = u1 & 0x07070707u;
                fw[8u * g + 3u] = (u1 >> 3) & 0x07070707u;
                fw[8u * g + 4u] = u2 & 0x07070707u;
                fw[8u * g + 5u] = (u2 >> 3) & 0x07070707u;
                fw[8u * g + 6u] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                fw[8u * g + 7u] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
            if (rem == 4u) {
                const uint32_t u0 = pw[3u * ng + 0u];
                const uint32_t u1 = pw[3u * ng + 1u];
                fw[8u * ng + 0u] = u0 & 0x07070707u;
                fw[8u * ng + 1u] = (u0 >> 3) & 0x07070707u;
                fw[8u * ng + 2u] = u1 & 0x07070707u;
                fw[8u * ng + 3u] = (u1 >> 3) & 0x07070707u;
            }
        } else if (c->f_bits == 4u) {
            for (uint32_t g = 0u; g < n_steps / 2u; ++g) {
                const uint32_t u = pw[g];
                fw[2u * g + 0u] = u & 0x0F0F0F0Fu;
                fw[2u * g + 1u] = (u >> 4) & 0x0F0F0F0Fu;
            }
        }
    }

    const uint32_t nq = (uint32_t)c->V / 4u;
    for (uint32_t t = 0u; t < n_steps; ++t) {
        const uint32_t end_bit = (t + 1u) * (uint32_t)c->kS_c;
        const uint32_t start_bit = (end_bit + B - (uint32_t)c->L) % B;
        uint32_t st = 0u;
        for (uint32_t i = 0u; i < (uint32_t)c->L; ++i) {
            const uint32_t pos = (start_bit + i) % B;
            st = (st << 1) | fitq2_get_bit_msb(w, pos);
        }

        const uint32_t ph = t & 3u;
        const uint32_t A  = st * FITQ2_K0[ph];
        const uint32_t Bw = st * FITQ2_K1[ph];

        for (uint32_t q = 0u; q < nq; ++q) {
            uint32_t cw = 0u;
            if (c->mode_id == FITQ2_MODE_Q2) {
                const uint32_t X = (q == 0u) ? A : Bw;
                cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
            } else if (c->mode_id == FITQ2_MODE_Q3) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
            } else if (c->mode_id == FITQ2_MODE_Q4) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) +
                     (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
            } else if (c->mode_id == FITQ2_MODE_U4_V8) {
                cw = (q == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
            } else if (c->mode_id == FITQ2_MODE_V16_TERN) {
                const uint32_t S = A - ((A >> 1) & 0x55555555u);
                cw = (S >> (2u * q)) & 0x03030303u;
            } else if (c->mode_id == FITQ2_MODE_V16_LIN) {
                cw = (A >> (2u * q)) & 0x03030303u;
            }

            for (uint32_t e = 0u; e < 4u; ++e) {
                const uint32_t v  = 4u * q + e;
                const uint32_t cv = (cw >> (8u * e)) & 0xFFu;
                const uint32_t fv = (c->f_bits > 0u && v < 4u)
                                    ? ((fw[t] >> (8u * v)) & 0xFFu)
                                    : 0u;
                const uint8_t qv = (uint8_t)((uint32_t)c->sc * cv + (uint32_t)c->delta * fv);
                out_q[t * (uint32_t)c->V + v] = qv;
                if (out_s8) {
                    out_s8[t * (uint32_t)c->V + v] = c->needs_xor_s8
                        ? (int8_t)(qv ^ 0x80u)
                        : (int8_t)qv;
                }
            }
        }
    }
    return FITQ2_OK;
}

static inline int fitq2_decode_ring(const fitq2_code_t *c, const uint32_t *w,
                                    uint32_t ring_vals, uint8_t *out_q) {
    return fitq2_decode_ring_s8(c, w, ring_vals, out_q, NULL);
}

static inline int fitq2_decode_tile_16x16(const uint32_t *tile_words, int code_id,
                                          uint8_t *out_u8, int8_t *out_s8) {
    const fitq2_code_t *c = fitq2_code_by_id(code_id);
    if (!c) {
        return FITQ2_ERR_UNKNOWN_CODE;
    }
    return fitq2_decode_ring_s8(c, tile_words, 256u, out_u8, out_s8);
}

/* Decode an entire FITQ 2.0 packedrow (floor(d/256) full rings + optional tail ring). */
static inline int fitq2_decode_packedrow(const fitq2_code_t *c, const uint32_t *row_words,
                                         uint32_t row_width, uint8_t *out_q) {
    if (!c || !row_words || !out_q) {
        return FITQ2_ERR_INVALID_ARG;
    }
    if (fitq2_packedrow_words(c, row_width) == 0u) {
        return FITQ2_ERR_INVALID_ARG;
    }
    const uint32_t n_full = row_width / 256u;
    const uint32_t rem    = row_width % 256u;
    const uint32_t *wp    = row_words;
    for (uint32_t p = 0u; p < n_full; ++p) {
        const int rc = fitq2_decode_ring_s8(c, wp, 256u, out_q + p * 256u, NULL);
        if (rc != FITQ2_OK) {
            return rc;
        }
        wp += c->W;
    }
    if (rem > 0u) {
        const int rc = fitq2_decode_ring_s8(c, wp, rem, out_q + n_full * 256u, NULL);
        if (rc != FITQ2_OK) {
            return rc;
        }
    }
    return FITQ2_OK;
}

static inline int fitq2_dequant_ring_f32(const fitq2_code_t *c, const uint8_t *q,
                                         uint32_t n_vals, float unit_f32,
                                         float s_row_f32, float *out_f32) {
    if (!c || !q || !out_f32) {
        return FITQ2_ERR_INVALID_ARG;
    }
    for (uint32_t i = 0u; i < n_vals; ++i) {
        out_f32[i] = fitq2_dequant_f32(q[i], c->centre, unit_f32, s_row_f32);
    }
    return FITQ2_OK;
}

/* =========================================================================
 * Normative Block-128 Dynamic INT8 Activations (A8, FORMAT.md §4)
 * ========================================================================= */

/* Bit-exact IEEE-754 FP32 round-to-nearest-even + clamp to [-127, 127].
 * Immune to ambient fenv rounding mode and requires zero fesetround/libm calls. */
static inline int8_t fitq2_round_nearest_even_clamp_i8(float v) {
    if (!(v == v)) { /* NaN guard */
        return 0;
    }
    if (v >= 127.0f) {
        return 127;
    }
    if (v <= -127.0f) {
        return -127;
    }
    const float a    = (v < 0.0f) ? -v : v;
    const uint32_t n = (uint32_t)a;       /* exact floor in [0..126] */
    const float frac = a - (float)n;      /* exact by Sterbenz's lemma */
    uint32_t r = n;
    if (frac > 0.5f) {
        r = n + 1u;
    } else if (frac == 0.5f && (n & 1u) != 0u) {
        r = n + 1u;
    }
    const int32_t signed_r = (v < 0.0f) ? -(int32_t)r : (int32_t)r;
    return (int8_t)signed_r;
}

/* Compute b_a8 = min(meta.a8_block_size, largest_pow2_divisor(K)) per FORMAT.md §4.
 * requested_block_size == 0 selects whole-token A8 (returns K). */
static inline uint32_t fitq2_a8_effective_block_size(uint32_t K, uint32_t requested_block_size) {
    if (K == 0u) {
        return 0u;
    }
    if (requested_block_size == 0u) {
        return K;
    }
    if (requested_block_size < 16u ||
        (requested_block_size & (requested_block_size - 1u)) != 0u) {
        return 0u;
    }
    const uint32_t lpow2 = K & (0u - K);
    return (requested_block_size < lpow2) ? requested_block_size : lpow2;
}

/* Normative FP32 operation order (FORMAT.md §4):
 *   amax[j]  = max(max_i |x_rot[j, i]|, 1e-8f)
 *   s_inv[j] = 127.0f / amax[j]
 *   a[j, i]  = clamp(round_nearest_even(x_rot[j, i] * s_inv[j]), -127, 127)
 *   scale[j] = amax[j] / 127.0f
 * Optional sum_a_out[j] records exact sum_i a[j, i] for factored-centre epilogue. */
static inline int fitq2_quantize_a8_blocks(const float *x_rot, uint32_t K,
                                           uint32_t block_size, int8_t *a_out,
                                           float *scale_out, int32_t *sum_a_out) {
    if (!x_rot || !a_out || !scale_out || K == 0u || block_size == 0u ||
        (K % block_size) != 0u) {
        return FITQ2_ERR_INVALID_ARG;
    }
    const uint32_t n_blocks = K / block_size;
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const float *xb = x_rot + (size_t)b * block_size;
        int8_t      *ab = a_out + (size_t)b * block_size;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < block_size; ++i) {
            const float av = fabsf(xb[i]);
            if (av > amax) {
                amax = av;
            }
        }
        if (amax < FITQ2_A8_FLOOR_F32) {
            amax = FITQ2_A8_FLOOR_F32;
        }
        const float s_inv = 127.0f / amax;
        scale_out[b] = amax / 127.0f;
        int32_t sa = 0;
        for (uint32_t i = 0u; i < block_size; ++i) {
            const int8_t qv = fitq2_round_nearest_even_clamp_i8(xb[i] * s_inv);
            ab[i] = qv;
            sa += (int32_t)qv;
        }
        if (sum_a_out) {
            sum_a_out[b] = sa;
        }
    }
    return FITQ2_OK;
}

static inline int fitq2_quantize_a8_block128(const float *x_rot, uint32_t K,
                                             int8_t *a_out, float *scale_out,
                                             int32_t *sum_a_out) {
    return fitq2_quantize_a8_blocks(x_rot, K, FITQ2_A8_DEFAULT_BLOCK, a_out, scale_out, sum_a_out);
}

/* =========================================================================
 * Factored-Centre Epilogue & Signed-i8 Dot Equivalence (FORMAT.md §2.2)
 * ========================================================================= */

/* Computes exact factored-centre block-scaled dot product:
 *   y = s_row * unit * (sum_b scale[b] * acc_{b} - centre * sum_b scale[b] * sum_a[b])
 * in both direct u8 x s8 form (return value) and signed-i8 lowered s8 x s8 form
 * (*out_s8_check, using q^0x80 and centre - 128.0 for fq5/fq5p5/fq6/plain8). */
static inline double fitq2_dot_factored_blocks_f64(
    const uint8_t *q_u8,
    const int8_t  *a_s8,
    const float   *a_scales,
    uint32_t       K,
    uint32_t       block_size,
    int            code_id,
    float          unit_f32,
    float          s_row_f32,
    double        *out_s8_check
) {
    if (!q_u8 || !a_s8 || !a_scales || K == 0u || block_size == 0u ||
        (K % block_size) != 0u) {
        if (out_s8_check) *out_s8_check = 0.0;
        return 0.0;
    }
    const int    needs_xor = fitq2_code_needs_xor_s8(code_id);
    const double centre_u  = (double)fitq2_code_centre(code_id);
    const double centre_s  = (double)fitq2_code_centre_s8(code_id);
    const uint32_t nb      = K / block_size;
    double sum_u = 0.0;
    double sum_s = 0.0;
    double sum_sa = 0.0;

    for (uint32_t b = 0u; b < nb; ++b) {
        const uint8_t *qb = q_u8 + (size_t)b * block_size;
        const int8_t  *ab = a_s8 + (size_t)b * block_size;
        int64_t acc_u = 0;
        int64_t acc_s = 0;
        int64_t sa    = 0;
        for (uint32_t i = 0u; i < block_size; ++i) {
            const int64_t av = (int64_t)ab[i];
            const uint8_t qv = qb[i];
            sa    += av;
            acc_u += (int64_t)qv * av;
            const int8_t qs = needs_xor ? (int8_t)(qv ^ 0x80u) : (int8_t)qv;
            acc_s += (int64_t)qs * av;
        }
        const double sc = (double)a_scales[b];
        sum_u  += sc * (double)acc_u;
        sum_s  += sc * (double)acc_s;
        sum_sa += sc * (double)sa;
    }

    const double row_mul = (double)s_row_f32 * (double)unit_f32;
    if (out_s8_check) {
        *out_s8_check = row_mul * (sum_s - centre_s * sum_sa);
    }
    return row_mul * (sum_u - centre_u * sum_sa);
}

/* =========================================================================
 * Harmony HVX-Lockstep TILE32 Pack / Unpack / Decode Helpers
 *
 * 32 vertically consecutive 16x16 tiles (512 rows x 16 cols) transposed from
 * u32[32][W] into u32[W][32] so HVX lane i (0..31) processes tile i word w
 * in lockstep with shared scalar multipliers FITQ2_K0[t&3] / FITQ2_K1[t&3].
 * ========================================================================= */

static inline int fitq2_pack_tile32(const uint32_t *tiles_32xW, uint32_t W,
                                    uint32_t *out_tile32_Wx32) {
    if (!tiles_32xW || !out_tile32_Wx32 || W == 0u || W > FITQ2_MAX_TILE_WORDS) {
        return FITQ2_ERR_INVALID_ARG;
    }
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t *src = tiles_32xW + (size_t)lane * W;
        for (uint32_t w = 0u; w < W; ++w) {
            out_tile32_Wx32[(size_t)w * 32u + lane] = src[w];
        }
    }
    return FITQ2_OK;
}

static inline int fitq2_unpack_tile32(const uint32_t *tile32_Wx32, uint32_t W,
                                      uint32_t *out_tiles_32xW) {
    if (!tile32_Wx32 || !out_tiles_32xW || W == 0u || W > FITQ2_MAX_TILE_WORDS) {
        return FITQ2_ERR_INVALID_ARG;
    }
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        uint32_t *dst = out_tiles_32xW + (size_t)lane * W;
        for (uint32_t w = 0u; w < W; ++w) {
            dst[w] = tile32_Wx32[(size_t)w * 32u + lane];
        }
    }
    return FITQ2_OK;
}

static inline int fitq2_unpack_tile32_lane(const uint32_t *tile32_Wx32, uint32_t W,
                                           uint32_t lane, uint32_t *out_tile_W) {
    if (!tile32_Wx32 || !out_tile_W || W == 0u || W > FITQ2_MAX_TILE_WORDS || lane >= 32u) {
        return FITQ2_ERR_INVALID_ARG;
    }
    for (uint32_t w = 0u; w < W; ++w) {
        out_tile_W[w] = tile32_Wx32[(size_t)w * 32u + lane];
    }
    return FITQ2_OK;
}

static inline int fitq2_pack_tile32_code(int code_id, const uint32_t *tiles_32xW,
                                         uint32_t *out_tile32_Wx32) {
    const fitq2_code_t *c = fitq2_code_by_id(code_id);
    if (!c) {
        return FITQ2_ERR_UNKNOWN_CODE;
    }
    return fitq2_pack_tile32(tiles_32xW, (uint32_t)c->W, out_tile32_Wx32);
}

static inline int fitq2_unpack_tile32_code(int code_id, const uint32_t *tile32_Wx32,
                                           uint32_t *out_tiles_32xW) {
    const fitq2_code_t *c = fitq2_code_by_id(code_id);
    if (!c) {
        return FITQ2_ERR_UNKNOWN_CODE;
    }
    return fitq2_unpack_tile32(tile32_Wx32, (uint32_t)c->W, out_tiles_32xW);
}

static inline int fitq2_decode_tile32_lane(const uint32_t *tile32_Wx32, uint32_t lane,
                                           int code_id, uint8_t *out_u8,
                                           int8_t *out_s8) {
    const fitq2_code_t *c = fitq2_code_by_id(code_id);
    if (!c) {
        return FITQ2_ERR_UNKNOWN_CODE;
    }
    if (!tile32_Wx32 || lane >= 32u) {
        return FITQ2_ERR_INVALID_ARG;
    }
    uint32_t tmp[FITQ2_MAX_TILE_WORDS];
    for (uint32_t w = 0u; w < (uint32_t)c->W; ++w) {
        tmp[w] = tile32_Wx32[(size_t)w * 32u + lane];
    }
    return fitq2_decode_ring_s8(c, tmp, 256u, out_u8, out_s8);
}

/* Convert FITQ 2.0 on-disk input_major streams u32[K/16][N/16][W] into Harmony
 * FTQ2 TILE32 super-tiles:
 *   tile_inmajor == 0 (default): u32[r_bands][K/16][W][32]  (row-band major, matches FTQ1)
 *   tile_inmajor != 0:           u32[K/16][r_bands][W][32]  (input-tile major)
 * where r_bands = (n_rows + 511) / 512 and any trailing lanes >= (n_rows % 512)/16
 * in the final band are zero-filled (all-zero invariant). */
static inline int fitq2_pack_input_major_to_tile32(
    const uint32_t *inmajor_streams,
    uint32_t        n_rows,
    uint32_t        n_cols,
    int             code_id,
    int             tile_inmajor,
    uint32_t       *out_tile32
) {
    const fitq2_code_t *c = fitq2_code_by_id(code_id);
    if (!c) {
        return FITQ2_ERR_UNKNOWN_CODE;
    }
    if (!inmajor_streams || !out_tile32 ||
        n_rows == 0u || (n_rows & 15u) != 0u ||
        n_cols == 0u || (n_cols & 15u) != 0u) {
        return FITQ2_ERR_INVALID_ARG;
    }
    const uint32_t n_nt    = n_rows >> 4;
    const uint32_t n_kt    = n_cols >> 4;
    const uint32_t r_bands = (n_rows + 511u) >> 9;
    const uint32_t W       = (uint32_t)c->W;

    for (uint32_t band = 0u; band < r_bands; ++band) {
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            const size_t st_idx = tile_inmajor
                ? ((size_t)kt * r_bands + band)
                : ((size_t)band * n_kt + kt);
            uint32_t *dst = out_tile32 + st_idx * W * 32u;
            for (uint32_t w = 0u; w < W; ++w) {
                for (uint32_t lane = 0u; lane < 32u; ++lane) {
                    const uint32_t nt = band * 32u + lane;
                    if (nt < n_nt) {
                        dst[(size_t)w * 32u + lane] =
                            inmajor_streams[((size_t)kt * n_nt + nt) * W + w];
                    } else {
                        dst[(size_t)w * 32u + lane] = 0u;
                    }
                }
            }
        }
    }
    return FITQ2_OK;
}

/* Named per-code TILE32 pack/unpack helpers for the 9 Harmony V7 HVX candidate codes:
 * fq1p5 (48 B), fq1p75 (56 B), fq2 (64 B), fq2p5 (80 B), fq3 (96 B),
 * fq3p5 (112 B), fq4 (128 B), fq5 (160 B), fq6 (192 B). */
#define FITQ2_DEFINE_TILE32_HELPERS(sfx, code_enum, words_w)                            \
    static inline int fitq2_pack_tile32_##sfx(const uint32_t *tiles_32xW,               \
                                              uint32_t *out_tile32) {                   \
        (void)(code_enum);                                                              \
        return fitq2_pack_tile32(tiles_32xW, (words_w), out_tile32);                    \
    }                                                                                   \
    static inline int fitq2_unpack_tile32_##sfx(const uint32_t *tile32,                 \
                                                uint32_t *out_tiles_32xW) {             \
        (void)(code_enum);                                                              \
        return fitq2_unpack_tile32(tile32, (words_w), out_tiles_32xW);                  \
    }

FITQ2_DEFINE_TILE32_HELPERS(fq1p5,  FITQ2_CODE_FQ1P5,  12u)
FITQ2_DEFINE_TILE32_HELPERS(fq1p75, FITQ2_CODE_FQ1P75, 14u)
FITQ2_DEFINE_TILE32_HELPERS(fq2,    FITQ2_CODE_FQ2,    16u)
FITQ2_DEFINE_TILE32_HELPERS(fq2p5,  FITQ2_CODE_FQ2P5,  20u)
FITQ2_DEFINE_TILE32_HELPERS(fq3,    FITQ2_CODE_FQ3,    24u)
FITQ2_DEFINE_TILE32_HELPERS(fq3p5,  FITQ2_CODE_FQ3P5,  28u)
FITQ2_DEFINE_TILE32_HELPERS(fq4,    FITQ2_CODE_FQ4,    32u)
FITQ2_DEFINE_TILE32_HELPERS(fq5,    FITQ2_CODE_FQ5,    40u)
FITQ2_DEFINE_TILE32_HELPERS(fq6,    FITQ2_CODE_FQ6,    48u)

#undef FITQ2_DEFINE_TILE32_HELPERS

#ifdef __cplusplus
}
#endif

#endif /* HARMONY_FITQ2_REF_H */
