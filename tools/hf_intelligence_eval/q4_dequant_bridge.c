/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_dequant_bridge.c — OpenMP-accelerated exact host C11 bridge for dequantizing
 * shipped Harmony .q4rm (TILE32, FITQ32 v1/v2, P12B, GGML, F16/BF16/F32),
 * FITQ 2.0 sharded safetensors streams (fq0p5..fq6, plain8, packedrow, FP32 s_row,
 * block-128 dynamic A8), and .q4e2 (4 KiB super-page Engram Q4/I8) weights into
 * exact unrotated FP32 matrices.
 *
 * Includes or derived from FITQ 2.0 by Morrowmake (https://github.com/Morrowmake/fitq),
 * Apache-2.0 / CC-BY-4.0 (FITQ 2.0 FORMAT.md sections 1-4: unified 15-code fq0p5..fq6
 * trellis ladder, planar fine unpacking, FP32 s_row, FP64 Hadamard unrotation, and
 * normative block-128 dynamic A8 ties-to-even + 1e-8 floor quantization).
 *
 * Compiles directly against verbatim dsp/q4_dequant_ref.c, dsp/q4_iq_tables.c,
 * hw_quant/v4/fitq_ref.h, and hw_quant/engram/engram_page4k_ref.h so evaluation
 * exercises the exact shipped codec mathematics with zero reimplementation.
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "q4_dsp_internal.h"
#include "fitq_ref.h"
#include "engram_page4k_ref.h"

static inline uint16_t bridge_rd_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t bridge_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline float bridge_rd_f32(const uint8_t *p) {
    uint32_t u = bridge_rd_u32(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float bridge_u32_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline int bridge_mul_overflow_sz(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int bridge_is_pow2_u32(uint32_t x) {
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline int bridge_range_within(size_t off, size_t len, size_t limit) {
    return off <= limit && len <= limit - off;
}

/* Exact IEEE-754 binary32 round-to-nearest-even independent of host FENV state. */
static inline float bridge_round_nearest_even_f32(float v) {
    if (!isfinite(v)) return 0.0f;
    const float av = fabsf(v);
    if (av >= 8388608.0f) return v;
    const float fl = floorf(av);
    const float diff = av - fl;
    float r;
    if (diff > 0.5f) {
        r = fl + 1.0f;
    } else if (diff < 0.5f) {
        r = fl;
    } else {
        const uint32_t fi = (uint32_t)fl;
        r = (fi & 1u) ? (fl + 1.0f) : fl;
    }
    return (v < 0.0f) ? -r : r;
}

/* =========================================================================
 * FITQ 2.0 Unified 15-Code Trellis Decoder + FP64 Unrotation + Block-128 A8
 * Normative reference: Morrowmake/fitq v2.0.0 FORMAT.md sections 1-4.
 * ========================================================================= */

#ifndef Q4_LAYOUT_HVX_FITQ2_32
#define Q4_LAYOUT_HVX_FITQ2_32      10u /* Frozen FITQ 2.0 FTQ2 128B header + TILE32 layout */
#endif
#ifndef Q4_FITQ2_MAT_MAGIC
#define Q4_FITQ2_MAT_MAGIC          0x32515446u /* "FTQ2" little-endian */
#define Q4_FITQ2_MAT_VERSION        2u
#define Q4_FITQ2_FLAG_IN_SIGNS      (1u << 0)   /* in_signs at insign_off */
#define Q4_FITQ2_FLAG_OUT_SIGNS     (1u << 1)   /* out_signs at outsign_off */
#define Q4_FITQ2_FLAG_SROW_FP32     (1u << 2)   /* mandatory FP32 s_row[n_rows] */
#define Q4_FITQ2_FLAG_TILE_INMAJOR  (1u << 3)   /* 0=[r_bands][n_kt][W][32], 1=[n_kt][r_bands][W][32] */
#define Q4_FITQ2_FLAG_SIGNED_I8     (1u << 4)   /* q ^ 0x80 for fq5/fq5p5/fq6/plain8 */
typedef struct q4_fitq2_mat_hdr_s {
    uint32_t magic;         /* @0  0x32515446u ("FTQ2") */
    uint16_t version;       /* @4  2 (Q4_FITQ2_MAT_VERSION) */
    uint16_t code_id;       /* @6  0..14 = fq0p5..fq6, 15 = plain8 */
    uint16_t flags;         /* @8  Q4_FITQ2_FLAG_* */
    uint16_t a8_block_size; /* @10 128 default; 0 = whole-token/A16, or pow2 >= 16 */
    uint16_t rot_in;        /* @12 1 = none, else pow2 dividing n_cols */
    uint16_t rot_out;       /* @14 1 = none, else pow2 dividing n_rows */
    uint32_t n_rows;        /* @16 multiple of 16 */
    uint32_t n_cols;        /* @20 multiple of 16 */
    float    unit_f32;      /* @24 stored manifest FP32 unit (1.0f for plain8) */
    float    centre_f32;    /* @28 exact code centre (128.0f for plain8) */
    uint32_t tile_words;    /* @32 W (4..48; 64 for plain8) */
    uint32_t tiles_off;     /* @36 128B-aligned offset to TILE32 stream */
    uint32_t srow_off;      /* @40 128B-aligned offset to FP32 s_row[n_rows] */
    uint32_t insign_off;    /* @44 128B-aligned offset to in_signs (0 if absent) */
    uint32_t outsign_off;   /* @48 128B-aligned offset to out_signs (0 if absent) */
    uint32_t total_bytes;   /* @52 0 or exact 128B-aligned blob size */
    uint8_t  reserved[72];  /* @56..127 zeroed */
} q4_fitq2_mat_hdr_t;
_Static_assert(sizeof(q4_fitq2_mat_hdr_t) == 128, "q4_fitq2_mat_hdr_t must be 128 bytes");
#endif

#define Q4_BRIDGE_FITQ2_CODE_PLAIN8 15u

#define Q4_BRIDGE_FITQ2_LAYOUT_INPUT_MAJOR 0
#define Q4_BRIDGE_FITQ2_LAYOUT_TILE32      1

#define Q4_BRIDGE_FITQ2_MODE_Q2        1u
#define Q4_BRIDGE_FITQ2_MODE_Q3        2u
#define Q4_BRIDGE_FITQ2_MODE_Q4        3u
#define Q4_BRIDGE_FITQ2_MODE_U4_V8    16u
#define Q4_BRIDGE_FITQ2_MODE_V16_TERN 17u
#define Q4_BRIDGE_FITQ2_MODE_V16_LIN  19u

#define Q4_BRIDGE_FITQ2_COUNT         15

static const uint32_t BRIDGE_FITQ2_K0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
static const uint32_t BRIDGE_FITQ2_K1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

typedef struct {
    const char *name;
    uint8_t  mode_id;
    uint8_t  V;
    uint8_t  L;
    uint8_t  kS_c;
    uint8_t  f_bits;
    uint8_t  sc;
    uint8_t  delta;
    uint8_t  W;
    float    centre;
    uint32_t unit_u32;
} bridge_fitq2_code_t;

static const bridge_fitq2_code_t BRIDGE_FITQ2_CODES[Q4_BRIDGE_FITQ2_COUNT] = {
    { "fq0p5",  Q4_BRIDGE_FITQ2_MODE_V16_LIN,  16u, 32u,  8u, 0u, 1u, 0u,  4u,   1.5f, 0x3F40BFF2u },
    { "fq0p75", Q4_BRIDGE_FITQ2_MODE_V16_TERN, 16u, 32u, 12u, 0u, 1u, 0u,  6u,   1.0f, 0x3FA43882u },
    { "fq1",    Q4_BRIDGE_FITQ2_MODE_U4_V8,     8u, 32u,  8u, 0u, 1u, 0u,  8u,   7.5f, 0x3E56958Au },
    { "fq1p25", Q4_BRIDGE_FITQ2_MODE_Q2,        8u, 32u, 10u, 0u, 1u, 0u, 10u,  15.0f, 0x3E18AD25u },
    { "fq1p5",  Q4_BRIDGE_FITQ2_MODE_Q2,        8u, 32u, 12u, 0u, 1u, 0u, 12u,  15.0f, 0x3E19EED5u },
    { "fq1p75", Q4_BRIDGE_FITQ2_MODE_Q2,        4u, 32u,  7u, 0u, 1u, 0u, 14u,  15.0f, 0x3E24ED9Bu },
    { "fq2",    Q4_BRIDGE_FITQ2_MODE_Q3,        4u, 32u,  8u, 0u, 1u, 0u, 16u,  22.5f, 0x3E004030u },
    { "fq2p5",  Q4_BRIDGE_FITQ2_MODE_Q3,        4u, 32u, 10u, 0u, 1u, 0u, 20u,  22.5f, 0x3E05617Au },
    { "fq3",    Q4_BRIDGE_FITQ2_MODE_Q2,        4u, 32u,  8u, 1u, 1u, 8u, 24u,  19.0f, 0x3E18A01Cu },
    { "fq3p5",  Q4_BRIDGE_FITQ2_MODE_Q2,        4u, 24u,  6u, 2u, 1u, 4u, 28u,  21.0f, 0x3E14F4B8u },
    { "fq4",    Q4_BRIDGE_FITQ2_MODE_Q3,        4u, 32u,  8u, 2u, 1u, 4u, 32u,  28.5f, 0x3DF62ACFu },
    { "fq4p5",  Q4_BRIDGE_FITQ2_MODE_Q3,        4u, 32u, 10u, 2u, 1u, 4u, 36u,  28.5f, 0x3DFCE181u },
    { "fq5",    Q4_BRIDGE_FITQ2_MODE_Q3,        4u, 32u,  8u, 3u, 4u, 7u, 40u, 114.5f, 0x3D073D59u },
    { "fq5p5",  Q4_BRIDGE_FITQ2_MODE_Q3,        4u, 24u,  6u, 4u, 3u, 4u, 44u,  97.5f, 0x3D1DDC2Bu },
    { "fq6",    Q4_BRIDGE_FITQ2_MODE_Q4,        4u, 32u,  8u, 4u, 3u, 4u, 48u, 120.0f, 0x3D116618u },
};

static inline const bridge_fitq2_code_t *bridge_fitq2_get_code(int code_id) {
    if (code_id < 0 || code_id >= Q4_BRIDGE_FITQ2_COUNT) return NULL;
    return &BRIDGE_FITQ2_CODES[code_id];
}

static inline void bridge_fitq2_ring_word_counts(
    const bridge_fitq2_code_t *c,
    uint32_t n_steps,
    uint32_t *w_c,
    uint32_t *w_f
) {
    *w_c = (n_steps * (uint32_t)c->kS_c + 31u) / 32u;
    if (c->f_bits == 0u)      *w_f = 0u;
    else if (c->f_bits == 1u) *w_f = (n_steps + 7u) / 8u;
    else if (c->f_bits == 2u) *w_f = n_steps / 4u;
    else if (c->f_bits == 3u) *w_f = (3u * n_steps + 7u) / 8u;
    else                      *w_f = n_steps / 2u;
}

int q4_bridge_fitq2_code_id_by_name(const char *name) {
    if (!name || name[0] == '\0') return -1;
    for (int i = 0; i < Q4_BRIDGE_FITQ2_COUNT; ++i) {
        if (strcmp(BRIDGE_FITQ2_CODES[i].name, name) == 0) return i;
    }
    return -1;
}

int q4_bridge_fitq2_code_info(
    int code_id,
    uint32_t *out_v,
    uint32_t *out_l,
    uint32_t *out_ksc,
    uint32_t *out_fbits,
    uint32_t *out_w,
    float *out_centre,
    float *out_default_unit
) {
    const bridge_fitq2_code_t *c = bridge_fitq2_get_code(code_id);
    if (!c) return Q4_ERR_INVALID_ARG;
    if (out_v)            *out_v = c->V;
    if (out_l)            *out_l = c->L;
    if (out_ksc)          *out_ksc = c->kS_c;
    if (out_fbits)        *out_fbits = c->f_bits;
    if (out_w)            *out_w = c->W;
    if (out_centre)       *out_centre = c->centre;
    if (out_default_unit) *out_default_unit = bridge_u32_to_f32(c->unit_u32);
    return Q4_OK;
}

uint32_t q4_bridge_fitq2_ring_words(int code_id, uint32_t ring_vals) {
    const bridge_fitq2_code_t *c = bridge_fitq2_get_code(code_id);
    if (!c || ring_vals == 0u || ring_vals > 256u || (ring_vals % 32u) != 0u) return 0u;
    if (c->V == 16u && (ring_vals % 64u) != 0u) return 0u;
    const uint32_t n_steps = ring_vals / (uint32_t)c->V;
    if ((n_steps % 4u) != 0u || n_steps * (uint32_t)c->kS_c < (uint32_t)c->L) return 0u;
    uint32_t wc = 0u, wf = 0u;
    bridge_fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    return wc + wf;
}

int q4_bridge_fitq2_check_pad_bits(int code_id, const uint32_t *words, uint32_t ring_vals) {
    const bridge_fitq2_code_t *c = bridge_fitq2_get_code(code_id);
    if (!c || !words) return -1;
    if (ring_vals == 0u || ring_vals > 256u || (ring_vals % 32u) != 0u) return -1;
    if (c->V == 16u && (ring_vals % 64u) != 0u) return -1;
    const uint32_t n_steps = ring_vals / (uint32_t)c->V;
    if ((n_steps % 4u) != 0u) return -1;
    if (n_steps * (uint32_t)c->kS_c < (uint32_t)c->L) return -1;

    uint32_t wc = 0u, wf = 0u;
    bridge_fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    const uint32_t cpad = 32u * wc - n_steps * (uint32_t)c->kS_c;
    if (cpad > 0u && cpad < 32u) {
        if ((words[wc - 1u] & ((1u << cpad) - 1u)) != 0u) return -2;
    }
    if (c->f_bits == 1u && (n_steps % 8u) == 4u) {
        if ((words[wc + wf - 1u] & 0xF0F0F0F0u) != 0u) return -3;
    } else if (c->f_bits == 3u && (n_steps % 8u) == 4u) {
        if (((words[wc + wf - 2u] | words[wc + wf - 1u]) & 0xC0C0C0C0u) != 0u) return -3;
    }
    return 0;
}

static inline uint32_t bridge_fitq2_read_state(
    const uint32_t *w,
    uint32_t total_bits,
    uint32_t end_bit,
    uint32_t L
) {
    if (L == 0u || L > 32u || total_bits < L) return 0u;
    const uint32_t start_bit = (end_bit + total_bits - L) % total_bits;
    if (start_bit + L <= total_bits) {
        const uint32_t wi = start_bit >> 5;
        const uint32_t bo = start_bit & 31u;
        const uint32_t rsh = 32u - L;
        if (bo == 0u) {
            return w[wi] >> rsh;
        }
        if (bo + L <= 32u) {
            return (w[wi] << bo) >> rsh;
        }
        return ((w[wi] << bo) | (w[wi + 1u] >> (32u - bo))) >> rsh;
    }
    uint32_t st = 0u;
    for (uint32_t i = 0u; i < L; ++i) {
        const uint32_t pos = (start_bit + i) % total_bits;
        const uint32_t bit = (w[pos >> 5] >> (31u - (pos & 31u))) & 1u;
        st = (st << 1) | bit;
    }
    return st;
}

int q4_bridge_fitq2_decode_ring(
    int code_id,
    const uint32_t *words,
    uint32_t ring_vals,
    uint8_t *out_q,
    int8_t *out_s8
) {
    if (!out_q) return Q4_ERR_INVALID_ARG;
    const int pad_rc = q4_bridge_fitq2_check_pad_bits(code_id, words, ring_vals);
    if (pad_rc != 0) return Q4_ERR_INVALID_ARG;

    const bridge_fitq2_code_t *c = &BRIDGE_FITQ2_CODES[code_id];
    const uint32_t n_steps = ring_vals / (uint32_t)c->V;
    uint32_t wc = 0u, wf = 0u;
    bridge_fitq2_ring_word_counts(c, n_steps, &wc, &wf);
    const uint32_t total_bits = n_steps * (uint32_t)c->kS_c;

    uint32_t fw[64];
    memset(fw, 0, sizeof(fw));
    if (c->f_bits > 0u) {
        const uint32_t *pw = words + wc;
        if (c->f_bits == 1u) {
            const uint32_t ng = n_steps / 8u;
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
            const uint32_t ng = n_steps / 4u;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t u = pw[g];
                for (uint32_t s = 0u; s < 4u; ++s) {
                    fw[4u * g + s] = (u >> (2u * s)) & 0x03030303u;
                }
            }
        } else if (c->f_bits == 3u) {
            const uint32_t ng = n_steps / 8u;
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
            const uint32_t ng = n_steps / 2u;
            for (uint32_t g = 0u; g < ng; ++g) {
                const uint32_t u = pw[g];
                fw[2u * g + 0u] = u & 0x0F0F0F0Fu;
                fw[2u * g + 1u] = (u >> 4) & 0x0F0F0F0Fu;
            }
        }
    }

    const uint32_t nq = (uint32_t)c->V / 4u;
    const int needs_xor = (c->centre >= 64.0f);
    for (uint32_t t = 0u; t < n_steps; ++t) {
        const uint32_t end_bit = (t + 1u) * (uint32_t)c->kS_c;
        const uint32_t st = bridge_fitq2_read_state(words, total_bits, end_bit, (uint32_t)c->L);
        const uint32_t ph = t & 3u;
        const uint32_t A = st * BRIDGE_FITQ2_K0[ph];
        const uint32_t Bw = st * BRIDGE_FITQ2_K1[ph];

        for (uint32_t q = 0u; q < nq; ++q) {
            uint32_t cw = 0u;
            if (c->mode_id == Q4_BRIDGE_FITQ2_MODE_Q2) {
                const uint32_t X = (q == 0u) ? A : Bw;
                cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu);
            } else if (c->mode_id == Q4_BRIDGE_FITQ2_MODE_Q3) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu);
            } else if (c->mode_id == Q4_BRIDGE_FITQ2_MODE_Q4) {
                cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu))
                   + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu));
            } else if (c->mode_id == Q4_BRIDGE_FITQ2_MODE_U4_V8) {
                cw = (q == 0u) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu);
            } else if (c->mode_id == Q4_BRIDGE_FITQ2_MODE_V16_TERN) {
                const uint32_t S = A - ((A >> 1) & 0x55555555u);
                cw = (S >> (2u * q)) & 0x03030303u;
            } else if (c->mode_id == Q4_BRIDGE_FITQ2_MODE_V16_LIN) {
                cw = (A >> (2u * q)) & 0x03030303u;
            }
            for (uint32_t e = 0u; e < 4u; ++e) {
                const uint32_t v = 4u * q + e;
                const uint32_t cv = (cw >> (8u * e)) & 0xFFu;
                const uint32_t fv = (c->f_bits > 0u && v < 4u)
                    ? ((fw[t] >> (8u * v)) & 0xFFu)
                    : 0u;
                const uint8_t qv = (uint8_t)((uint32_t)c->sc * cv + (uint32_t)c->delta * fv);
                const uint32_t idx = t * (uint32_t)c->V + v;
                out_q[idx] = qv;
                if (out_s8) {
                    out_s8[idx] = needs_xor ? (int8_t)(qv ^ 0x80u) : (int8_t)qv;
                }
            }
        }
    }
    return Q4_OK;
}

int q4_bridge_fitq2_decode_tile32_lane(
    int code_id,
    const uint32_t *tile32_words,
    uint32_t lane,
    uint8_t *out_q,
    int8_t *out_s8
) {
    const bridge_fitq2_code_t *c = bridge_fitq2_get_code(code_id);
    if (!c || !tile32_words || lane >= 32u || !out_q) return Q4_ERR_INVALID_ARG;
    uint32_t tmp[48];
    memset(tmp, 0, sizeof(tmp));
    const uint32_t nw = (uint32_t)c->W;
    for (uint32_t w = 0u; w < nw; ++w) {
        tmp[w] = tile32_words[(size_t)w * 32u + lane];
    }
    return q4_bridge_fitq2_decode_ring(code_id, tmp, 256u, out_q, out_s8);
}

/* Normative FITQ 2.0 FP64 Sylvester Hadamard block transform (FORMAT.md section 1.3). */
static void bridge_fwht_f64_inplace(double *x, uint32_t blk, uint32_t n_blocks) {
    if (blk <= 1u || !bridge_is_pow2_u32(blk)) return;
    const double inv = 1.0 / sqrt((double)blk);
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        double *p = x + (size_t)b * blk;
        for (uint32_t h = 1u; h < blk; h <<= 1) {
            const uint32_t step = h << 1;
            for (uint32_t i = 0u; i + step <= blk; i += step) {
                for (uint32_t j = 0u; j < h; ++j) {
                    const double u = p[i + j];
                    const double v = p[i + j + h];
                    p[i + j]     = u + v;
                    p[i + j + h] = u - v;
                }
            }
        }
        for (uint32_t i = 0u; i < blk; ++i) p[i] *= inv;
    }
}

static inline int bridge_sign_bit_u8(const uint8_t *bits, uint32_t idx) {
    return (int)((bits[idx >> 3] >> (idx & 7u)) & 1u);
}

static inline int bridge_sign_bit_u32(const uint32_t *bits, uint32_t idx) {
    return (int)((bits[idx >> 5] >> (idx & 31u)) & 1u);
}

/* Exact FP64 unrotation rounded once to FP32 per FITQ 2.0 FORMAT.md section 1.3.
 * Supports either u32 sign arrays (safetensors) or u8 byte bitmasks (FTQ2 blobs). */
static int bridge_fitq2_unrotate_f64_to_f32(
    float *out,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t rot_in,
    uint32_t rot_out,
    const uint32_t *in_signs_u32,
    const uint32_t *out_signs_u32,
    const uint8_t *in_signs_u8,
    const uint8_t *out_signs_u8,
    int parallel_inner
) {
    const int has_in_signs = (in_signs_u32 != NULL) || (in_signs_u8 != NULL);
    const int has_out_signs = (out_signs_u32 != NULL) || (out_signs_u8 != NULL);
    (void)parallel_inner;

    if (rot_in <= 1u && rot_out <= 1u) {
        if (!has_in_signs && !has_out_signs) return Q4_OK;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(parallel_inner)
#endif
        for (uint32_t r = 0u; r < n_rows; ++r) {
            float *row = out + (size_t)r * n_cols;
            const int rneg = has_out_signs
                ? (out_signs_u32 ? bridge_sign_bit_u32(out_signs_u32, r) : bridge_sign_bit_u8(out_signs_u8, r))
                : 0;
            if (has_in_signs) {
                for (uint32_t c = 0u; c < n_cols; ++c) {
                    const int cneg = in_signs_u32
                        ? bridge_sign_bit_u32(in_signs_u32, c)
                        : bridge_sign_bit_u8(in_signs_u8, c);
                    if (rneg ^ cneg) row[c] = -row[c];
                }
            } else if (rneg) {
                for (uint32_t c = 0u; c < n_cols; ++c) row[c] = -row[c];
            }
        }
        return Q4_OK;
    }

    if (rot_out <= 1u) {
        /* Independent per-row FP64 FWHT over rot_in blocks, rounded once to FP32. */
        int alloc_err = 0;
#ifdef _OPENMP
        #pragma omp parallel if(parallel_inner) reduction(|:alloc_err)
#endif
        {
            double *blk_buf = (double *)calloc((size_t)rot_in, sizeof(double));
            if (!blk_buf) {
                alloc_err = 1;
            } else {
                const uint32_t n_in_blk = n_cols / rot_in;
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (uint32_t r = 0u; r < n_rows; ++r) {
                    float *row = out + (size_t)r * n_cols;
                    const int rneg = has_out_signs
                        ? (out_signs_u32 ? bridge_sign_bit_u32(out_signs_u32, r) : bridge_sign_bit_u8(out_signs_u8, r))
                        : 0;
                    for (uint32_t b = 0u; b < n_in_blk; ++b) {
                        const uint32_t c0 = b * rot_in;
                        for (uint32_t i = 0u; i < rot_in; ++i) {
                            blk_buf[i] = (double)row[c0 + i];
                        }
                        bridge_fwht_f64_inplace(blk_buf, rot_in, 1u);
                        for (uint32_t i = 0u; i < rot_in; ++i) {
                            double val = blk_buf[i];
                            const int cneg = has_in_signs
                                ? (in_signs_u32 ? bridge_sign_bit_u32(in_signs_u32, c0 + i)
                                                : bridge_sign_bit_u8(in_signs_u8, c0 + i))
                                : 0;
                            if (rneg ^ cneg) val = -val;
                            row[c0 + i] = (float)val;
                        }
                    }
                }
                free(blk_buf);
            }
        }
        return alloc_err ? Q4_ERR_INVALID_ARG : Q4_OK;
    }

    /* rot_out > 1: process each independent rot_out-row slab in FP64, rounding once to FP32. */
    size_t slab_elems = 0u;
    size_t slab_bytes = 0u;
    if (bridge_mul_overflow_sz((size_t)rot_out, (size_t)n_cols, &slab_elems) ||
        bridge_mul_overflow_sz(slab_elems, sizeof(double), &slab_bytes) ||
        slab_bytes == 0u) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t n_out_blk = n_rows / rot_out;
    const double inv_out = 1.0 / sqrt((double)rot_out);
    int alloc_err = 0;

#ifdef _OPENMP
    #pragma omp parallel if(parallel_inner) reduction(|:alloc_err)
#endif
    {
        double *slab = (double *)calloc(slab_elems, sizeof(double));
        if (!slab) {
            alloc_err = 1;
        } else {
            const uint32_t n_in_blk = (rot_in > 1u) ? (n_cols / rot_in) : 0u;
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (uint32_t rb = 0u; rb < n_out_blk; ++rb) {
                const uint32_t r_off = rb * rot_out;
                for (uint32_t i = 0u; i < rot_out; ++i) {
                    const float *src_row = out + (size_t)(r_off + i) * n_cols;
                    double *dst_row = slab + (size_t)i * n_cols;
                    for (uint32_t c = 0u; c < n_cols; ++c) dst_row[c] = (double)src_row[c];
                    if (rot_in > 1u) {
                        bridge_fwht_f64_inplace(dst_row, rot_in, n_in_blk);
                    }
                    if (has_in_signs) {
                        for (uint32_t c = 0u; c < n_cols; ++c) {
                            const int cneg = in_signs_u32
                                ? bridge_sign_bit_u32(in_signs_u32, c)
                                : bridge_sign_bit_u8(in_signs_u8, c);
                            if (cneg) dst_row[c] = -dst_row[c];
                        }
                    }
                }
                for (uint32_t h = 1u; h < rot_out; h <<= 1) {
                    const uint32_t step = h << 1;
                    for (uint32_t i = 0u; i + step <= rot_out; i += step) {
                        for (uint32_t j = 0u; j < h; ++j) {
                            double *ru = slab + (size_t)(i + j) * n_cols;
                            double *rv = slab + (size_t)(i + j + h) * n_cols;
                            for (uint32_t c = 0u; c < n_cols; ++c) {
                                const double u = ru[c];
                                const double v = rv[c];
                                ru[c] = u + v;
                                rv[c] = u - v;
                            }
                        }
                    }
                }
                for (uint32_t i = 0u; i < rot_out; ++i) {
                    const double *src_row = slab + (size_t)i * n_cols;
                    float *dst_row = out + (size_t)(r_off + i) * n_cols;
                    const int rneg = has_out_signs
                        ? (out_signs_u32 ? bridge_sign_bit_u32(out_signs_u32, r_off + i)
                                         : bridge_sign_bit_u8(out_signs_u8, r_off + i))
                        : 0;
                    const double sgn = rneg ? -inv_out : inv_out;
                    for (uint32_t c = 0u; c < n_cols; ++c) {
                        dst_row[c] = (float)(src_row[c] * sgn);
                    }
                }
            }
            free(slab);
        }
    }
    return alloc_err ? Q4_ERR_INVALID_ARG : Q4_OK;
}

int q4_bridge_fitq2_dequant_packed(
    int code_id,
    int tile_layout,
    const uint32_t *streams,
    size_t streams_words,
    const float *s_row_f32,
    float unit_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t rot_in,
    uint32_t rot_out,
    const uint32_t *in_signs_u32,
    const uint32_t *out_signs_u32,
    float *out
) {
    const bridge_fitq2_code_t *c = bridge_fitq2_get_code(code_id);
    if (!c || !streams || !s_row_f32 || !out) return Q4_ERR_INVALID_ARG;
    if (n_rows == 0u || n_cols == 0u || (n_rows & 15u) != 0u || (n_cols & 15u) != 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (!isfinite(unit_f32)) return Q4_ERR_INVALID_ARG;
    if (rot_in > 1u && (!bridge_is_pow2_u32(rot_in) || (n_cols % rot_in) != 0u)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (rot_out > 1u && (!bridge_is_pow2_u32(rot_out) || (n_rows % rot_out) != 0u)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (tile_layout != Q4_BRIDGE_FITQ2_LAYOUT_INPUT_MAJOR &&
        tile_layout != Q4_BRIDGE_FITQ2_LAYOUT_TILE32) {
        return Q4_ERR_INVALID_ARG;
    }
    for (uint32_t r = 0u; r < n_rows; ++r) {
        if (!isfinite(s_row_f32[r])) return Q4_ERR_INVALID_ARG;
    }

    const uint32_t n_nt = n_rows >> 4;
    const uint32_t n_kt = n_cols >> 4;
    const uint32_t nw = (uint32_t)c->W;
    size_t req_words = 0u;
    if (tile_layout == Q4_BRIDGE_FITQ2_LAYOUT_INPUT_MAJOR) {
        size_t n_tiles = 0u;
        if (bridge_mul_overflow_sz((size_t)n_kt, (size_t)n_nt, &n_tiles) ||
            bridge_mul_overflow_sz(n_tiles, (size_t)nw, &req_words)) {
            return Q4_ERR_INVALID_ARG;
        }
    } else {
        const uint32_t n_bands = (n_rows + 511u) >> 9;
        size_t bkt = 0u, bktw = 0u;
        if (bridge_mul_overflow_sz((size_t)n_bands, (size_t)n_kt, &bkt) ||
            bridge_mul_overflow_sz(bkt, (size_t)nw, &bktw) ||
            bridge_mul_overflow_sz(bktw, 32u, &req_words)) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    if (streams_words < req_words) return Q4_ERR_INVALID_ARG;

    const float centre = c->centre;
    int err = 0;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:err)
#endif
    for (uint32_t nt = 0u; nt < n_nt; ++nt) {
        uint8_t tile_q[256] = {0};
        const uint32_t row0 = nt << 4;
        const uint32_t band = nt >> 5;
        const uint32_t lane = nt & 31u;
        const uint32_t *bt = (tile_layout == Q4_BRIDGE_FITQ2_LAYOUT_TILE32)
            ? (streams + (size_t)band * n_kt * nw * 32u)
            : NULL;

        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            int rc;
            if (tile_layout == Q4_BRIDGE_FITQ2_LAYOUT_INPUT_MAJOR) {
                const uint32_t *tw = streams + ((size_t)kt * n_nt + (size_t)nt) * nw;
                rc = q4_bridge_fitq2_decode_ring(code_id, tw, 256u, tile_q, NULL);
            } else {
                rc = q4_bridge_fitq2_decode_tile32_lane(
                    code_id, bt + (size_t)kt * nw * 32u, lane, tile_q, NULL);
            }
            if (rc != Q4_OK) {
                err |= rc;
                continue;
            }
            const uint32_t col0 = kt << 4;
            for (uint32_t r = 0u; r < 16u; ++r) {
                const float sr = s_row_f32[row0 + r];
                float *dst = out + (size_t)(row0 + r) * n_cols + col0;
                const uint8_t *src = tile_q + (size_t)r * 16u;
                for (uint32_t col = 0u; col < 16u; ++col) {
                    const float dq = (float)src[col] - centre;
                    const float su = dq * unit_f32;
                    dst[col] = su * sr;
                }
            }
        }
    }
    if (err != 0) return err;

    return bridge_fitq2_unrotate_f64_to_f32(
        out, n_rows, n_cols, rot_in, rot_out,
        in_signs_u32, out_signs_u32, NULL, NULL, 1);
}

int q4_bridge_fitq2_dequant_packedrow(
    int code_id,
    const uint32_t *streams,
    size_t streams_words,
    const uint16_t *scales_f16,
    float unit_f32,
    uint32_t n_rows,
    uint32_t row_dim,
    float *out
) {
    const bridge_fitq2_code_t *c = bridge_fitq2_get_code(code_id);
    if (!c || !streams || !scales_f16 || !out) return Q4_ERR_INVALID_ARG;
    if (n_rows == 0u || row_dim == 0u || (row_dim % 32u) != 0u) return Q4_ERR_INVALID_ARG;
    if (c->V == 16u && (row_dim % 64u) != 0u) return Q4_ERR_INVALID_ARG;
    if (!isfinite(unit_f32)) return Q4_ERR_INVALID_ARG;

    const uint32_t n_full = row_dim / 256u;
    const uint32_t tail_vals = row_dim % 256u;
    uint32_t tail_words = 0u;
    if (tail_vals > 0u) {
        tail_words = q4_bridge_fitq2_ring_words(code_id, tail_vals);
        if (tail_words == 0u) return Q4_ERR_INVALID_ARG;
    }
    const size_t row_words = (size_t)n_full * (size_t)c->W + (size_t)tail_words;
    size_t req_words = 0u;
    if (bridge_mul_overflow_sz((size_t)n_rows, row_words, &req_words) ||
        streams_words < req_words) {
        return Q4_ERR_INVALID_ARG;
    }

    const float centre = c->centre;
    int err = 0;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:err)
#endif
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const float sr = q4_f16_to_f32_bits(scales_f16[r]);
        if (!isfinite(sr)) {
            err |= Q4_ERR_INVALID_ARG;
            continue;
        }
        const uint32_t *rw = streams + (size_t)r * row_words;
        float *dst = out + (size_t)r * row_dim;
        uint8_t ring_q[256] = {0};

        for (uint32_t p = 0u; p < n_full; ++p) {
            const int rc = q4_bridge_fitq2_decode_ring(
                code_id, rw + (size_t)p * c->W, 256u, ring_q, NULL);
            if (rc != Q4_OK) {
                err |= rc;
                break;
            }
            float *d = dst + (size_t)p * 256u;
            for (uint32_t i = 0u; i < 256u; ++i) {
                const float dq = (float)ring_q[i] - centre;
                const float su = dq * unit_f32;
                d[i] = su * sr;
            }
        }
        if (tail_vals > 0u) {
            const int rc = q4_bridge_fitq2_decode_ring(
                code_id, rw + (size_t)n_full * c->W, tail_vals, ring_q, NULL);
            if (rc != Q4_OK) {
                err |= rc;
            } else {
                float *d = dst + (size_t)n_full * 256u;
                for (uint32_t i = 0u; i < tail_vals; ++i) {
                    const float dq = (float)ring_q[i] - centre;
                    const float su = dq * unit_f32;
                    d[i] = su * sr;
                }
            }
        }
    }
    return err;
}

int q4_bridge_fitq2_dequant_plain8(
    const uint8_t *u8_data,
    size_t u8_bytes,
    const float *s_row_f32,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t rot_in,
    uint32_t rot_out,
    const uint32_t *in_signs_u32,
    const uint32_t *out_signs_u32,
    float *out
) {
    if (!u8_data || !s_row_f32 || !out) return Q4_ERR_INVALID_ARG;
    if (n_rows == 0u || n_cols == 0u || (n_rows & 15u) != 0u || (n_cols & 15u) != 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (rot_in > 1u && (!bridge_is_pow2_u32(rot_in) || (n_cols % rot_in) != 0u)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (rot_out > 1u && (!bridge_is_pow2_u32(rot_out) || (n_rows % rot_out) != 0u)) {
        return Q4_ERR_INVALID_ARG;
    }
    size_t req_bytes = 0u;
    if (bridge_mul_overflow_sz((size_t)n_rows, (size_t)n_cols, &req_bytes) ||
        u8_bytes < req_bytes) {
        return Q4_ERR_INVALID_ARG;
    }
    for (uint32_t r = 0u; r < n_rows; ++r) {
        if (!isfinite(s_row_f32[r])) return Q4_ERR_INVALID_ARG;
    }

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const float sr = s_row_f32[r];
        const uint8_t *src = u8_data + (size_t)r * n_cols;
        float *dst = out + (size_t)r * n_cols;
        for (uint32_t c = 0u; c < n_cols; ++c) {
            dst[c] = sr * (float)((int32_t)src[c] - 128);
        }
    }

    return bridge_fitq2_unrotate_f64_to_f32(
        out, n_rows, n_cols, rot_in, rot_out,
        in_signs_u32, out_signs_u32, NULL, NULL, 1);
}

/* Normative FITQ 2.0 block-128 dynamic INT8 activation quantizer (FORMAT.md section 4).
 * a8_block_size == 0 -> whole-token A8; else power-of-2 >= 16, clamped to largest pow2
 * divisor of n_cols. Ties-to-even rounding with 1e-8f amax zero-floor. */
int q4_bridge_fitq2_quantize_a8(
    const float *x,
    uint32_t n_rows,
    uint32_t n_cols,
    uint32_t a8_block_size,
    int8_t *a_out,
    float *scales_out,
    int32_t *sum_a_out
) {
    if (!x || !a_out || !scales_out || n_rows == 0u || n_cols == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    uint32_t b_a8;
    if (a8_block_size == 0u) {
        b_a8 = n_cols;
    } else {
        if (a8_block_size < 16u || !bridge_is_pow2_u32(a8_block_size)) {
            return Q4_ERR_INVALID_ARG;
        }
        const uint32_t max_pow2_div = n_cols & (~n_cols + 1u);
        b_a8 = (a8_block_size < max_pow2_div) ? a8_block_size : max_pow2_div;
    }
    if (b_a8 == 0u || (n_cols % b_a8) != 0u) return Q4_ERR_INVALID_ARG;
    const uint32_t n_blocks = n_cols / b_a8;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (uint32_t r = 0u; r < n_rows; ++r) {
        const float *x_row = x + (size_t)r * n_cols;
        int8_t *a_row = a_out + (size_t)r * n_cols;
        float *s_row = scales_out + (size_t)r * n_blocks;
        int32_t *sa_row = sum_a_out ? (sum_a_out + (size_t)r * n_blocks) : NULL;

        for (uint32_t j = 0u; j < n_blocks; ++j) {
            const float *xb = x_row + (size_t)j * b_a8;
            int8_t *ab = a_row + (size_t)j * b_a8;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < b_a8; ++i) {
                const float v = fabsf(xb[i]);
                if (v > amax) amax = v;
            }
            if (amax < 1e-8f) amax = 1e-8f;
            const float s_inv = 127.0f / amax;
            s_row[j] = amax / 127.0f;
            int32_t sum_a = 0;
            for (uint32_t i = 0u; i < b_a8; ++i) {
                float rv = bridge_round_nearest_even_f32(xb[i] * s_inv);
                if (rv < -127.0f) rv = -127.0f;
                if (rv > 127.0f)  rv = 127.0f;
                const int8_t qv = (int8_t)((int)rv);
                ab[i] = qv;
                sum_a += (int32_t)qv;
            }
            if (sa_row) sa_row[j] = sum_a;
        }
    }
    return Q4_OK;
}

/* Normative FITQ 2.0 factored-centre block-A8 row dot product (FORMAT.md section 2.2),
 * optionally emitting signed-i8 (q ^ 0x80 for centre >= 64) parity result. */
int q4_bridge_fitq2_dot_row_factored_f32(
    int code_id,
    const uint8_t *q_u8,
    const int8_t *a_s8,
    const float *a_scales,
    const int32_t *a_sums,
    uint32_t n_cols,
    uint32_t b_a8,
    float unit_f32,
    float s_row_f32,
    float *out_y_u8,
    float *out_y_s8
) {
    const bridge_fitq2_code_t *c = bridge_fitq2_get_code(code_id);
    if (!c || !q_u8 || !a_s8 || !a_scales || !out_y_u8) return Q4_ERR_INVALID_ARG;
    if (n_cols == 0u || b_a8 == 0u || (n_cols % b_a8) != 0u) return Q4_ERR_INVALID_ARG;
    if (!isfinite(unit_f32) || !isfinite(s_row_f32)) return Q4_ERR_INVALID_ARG;

    const uint32_t n_blocks = n_cols / b_a8;
    const int needs_xor = (c->centre >= 64.0f);
    const double c_u = (double)c->centre;
    const double c_s = needs_xor ? ((double)c->centre - 128.0) : c_u;

    double acc_u_scaled = 0.0;
    double acc_s_scaled = 0.0;
    double sum_a_scaled = 0.0;

    for (uint32_t b = 0u; b < n_blocks; ++b) {
        const uint32_t off = b * b_a8;
        int64_t dot_u = 0;
        int64_t dot_s = 0;
        int64_t sa = 0;
        for (uint32_t i = 0u; i < b_a8; ++i) {
            const int64_t av = (int64_t)a_s8[off + i];
            const uint8_t qu = q_u8[off + i];
            sa += av;
            dot_u += (int64_t)qu * av;
            if (out_y_s8) {
                const int8_t qs = needs_xor ? (int8_t)(qu ^ 0x80u) : (int8_t)qu;
                dot_s += (int64_t)qs * av;
            }
        }
        const int64_t sa_use = a_sums ? (int64_t)a_sums[b] : sa;
        const double sc = (double)a_scales[b];
        acc_u_scaled += sc * (double)dot_u;
        acc_s_scaled += sc * (double)dot_s;
        sum_a_scaled += sc * (double)sa_use;
    }

    const double factor = (double)s_row_f32 * (double)unit_f32;
    *out_y_u8 = (float)(factor * (acc_u_scaled - c_u * sum_a_scaled));
    if (out_y_s8) {
        *out_y_s8 = (float)(factor * (acc_s_scaled - c_s * sum_a_scaled));
    }
    return Q4_OK;
}

static void bridge_fwht_inplace(float *x, uint32_t blk, uint32_t n_blocks) {
    if (blk <= 1u || !bridge_is_pow2_u32(blk)) return;
    const float inv = 1.0f / sqrtf((float)blk);
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        float *p = x + (size_t)b * blk;
        for (uint32_t h = 1u; h < blk; h <<= 1) {
            for (uint32_t i = 0u; i < blk; i += (h << 1)) {
                for (uint32_t j = 0u; j < h; ++j) {
                    float u = p[i + j];
                    float v = p[i + j + h];
                    p[i + j]     = u + v;
                    p[i + j + h] = u - v;
                }
            }
        }
        for (uint32_t i = 0u; i < blk; ++i) p[i] *= inv;
    }
}

/* Row-contiguous column-wise FWHT on [n_rows, n_cols]:
 * Bit-identical butterfly order to applying bridge_fwht_inplace per column,
 * with zero malloc, zero transpose, and stride-1 SIMD vectorization over n_cols. */
static void bridge_fwht_cols_contiguous(float *out, uint32_t n_rows, uint32_t n_cols, uint32_t blk) {
    if (blk <= 1u || !bridge_is_pow2_u32(blk) || (n_rows % blk) != 0u) return;
    const float inv = 1.0f / sqrtf((float)blk);
    const uint32_t n_blk = n_rows / blk;
    for (uint32_t rb = 0u; rb < n_blk; ++rb) {
        const uint32_t r_off = rb * blk;
        for (uint32_t h = 1u; h < blk; h <<= 1) {
            for (uint32_t i = 0u; i < blk; i += (h << 1)) {
                for (uint32_t j = 0u; j < h; ++j) {
                    float *ru = out + (size_t)(r_off + i + j) * n_cols;
                    float *rv = out + (size_t)(r_off + i + j + h) * n_cols;
                    for (uint32_t c = 0u; c < n_cols; ++c) {
                        float u = ru[c];
                        float v = rv[c];
                        ru[c] = u + v;
                        rv[c] = u - v;
                    }
                }
            }
        }
        for (uint32_t i = 0u; i < blk; ++i) {
            float *r = out + (size_t)(r_off + i) * n_cols;
            for (uint32_t c = 0u; c < n_cols; ++c) r[c] *= inv;
        }
    }
}

static void bridge_apply_bitmask_signs(float *x, const uint8_t *bits, uint32_t n) {
    if (!bits) return;
    uint32_t *xu = (uint32_t *)x;
    for (uint32_t i = 0u; i < n; ++i) {
        if ((bits[i >> 3] >> (i & 7u)) & 1u) {
            xu[i] ^= 0x80000000u;
        }
    }
}

static inline uint64_t bridge_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline float bridge_rudin_shapiro_sign(uint32_t i) {
    return (__builtin_popcount(i & (i >> 1)) & 1) ? -1.0f : 1.0f;
}

/* Exact self-contained FITQ 2.0 ("FTQ2") TILE32 matrix blob dequantizer
 * (128B q4_fitq2_mat_hdr_t with magic="FTQ2", version=2, code_id 0..14 or 15=plain8,
 * mandatory FP32 s_row, TILE32 streams in row-band-major or input-major order,
 * and exact FP64 Hadamard unrotation rounded once to FP32). */
static int dequant_fitq2_blob_impl(
    const uint8_t *base,
    size_t max_bytes,
    uint32_t n_rows,
    uint32_t n_cols,
    float *out,
    int parallel_inner
) {
    if (max_bytes > 0u && max_bytes < sizeof(q4_fitq2_mat_hdr_t)) return Q4_ERR_INVALID_ARG;
    (void)parallel_inner;
    q4_fitq2_mat_hdr_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (hdr.magic != Q4_FITQ2_MAT_MAGIC) return Q4_ERR_BAD_MAGIC;
    if (hdr.version != Q4_FITQ2_MAT_VERSION) return Q4_ERR_INVALID_ARG;
    if ((hdr.flags & Q4_FITQ2_FLAG_SROW_FP32) == 0u) return Q4_ERR_INVALID_ARG;
    if (hdr.n_rows != n_rows || hdr.n_cols != n_cols) return Q4_ERR_INVALID_ARG;
    if (n_rows == 0u || n_cols == 0u || (n_rows & 15u) != 0u || (n_cols & 15u) != 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (hdr.a8_block_size != 0u &&
        (hdr.a8_block_size < 16u || !bridge_is_pow2_u32((uint32_t)hdr.a8_block_size))) {
        return Q4_ERR_INVALID_ARG;
    }
    if (max_bytes > 0u && hdr.total_bytes != 0u && (size_t)hdr.total_bytes > max_bytes) {
        return Q4_ERR_INVALID_ARG;
    }

    const int is_plain8 = (hdr.code_id == Q4_BRIDGE_FITQ2_CODE_PLAIN8);
    const bridge_fitq2_code_t *c = is_plain8 ? NULL : bridge_fitq2_get_code((int)hdr.code_id);
    if (!is_plain8 && !c) return Q4_ERR_INVALID_ARG;
    const uint32_t nw = is_plain8 ? 64u : (uint32_t)c->W;
    if (hdr.tile_words != nw) return Q4_ERR_INVALID_ARG;
    if (!isfinite(hdr.unit_f32) || !isfinite(hdr.centre_f32)) return Q4_ERR_INVALID_ARG;

    if (hdr.rot_in > 1u) {
        if (!bridge_is_pow2_u32((uint32_t)hdr.rot_in) || (n_cols % hdr.rot_in) != 0u) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    if (hdr.rot_out > 1u) {
        if (!bridge_is_pow2_u32((uint32_t)hdr.rot_out) || (n_rows % hdr.rot_out) != 0u) {
            return Q4_ERR_INVALID_ARG;
        }
    }

    const uint32_t n_kt = n_cols >> 4;
    const uint32_t n_rg = n_rows >> 4;
    const uint32_t n_bands = (n_rows + 511u) >> 9;

    size_t tiles_bytes = 0u;
    size_t srow_bytes = 0u;
    if (bridge_mul_overflow_sz((size_t)n_rows, sizeof(float), &srow_bytes)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (is_plain8) {
        /* Frozen FITQ 2.0 ABI (code_id=15 plain8): flat row-major uint8_t[n_rows][n_cols] at tiles_off */
        if (bridge_mul_overflow_sz((size_t)n_rows, (size_t)n_cols, &tiles_bytes)) {
            return Q4_ERR_INVALID_ARG;
        }
    } else {
        size_t bkt = 0u, bktw = 0u, tiles_words = 0u;
        if (bridge_mul_overflow_sz((size_t)n_bands, (size_t)n_kt, &bkt) ||
            bridge_mul_overflow_sz(bkt, (size_t)nw, &bktw) ||
            bridge_mul_overflow_sz(bktw, 32u, &tiles_words) ||
            bridge_mul_overflow_sz(tiles_words, sizeof(uint32_t), &tiles_bytes)) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    const size_t insign_bytes = (((size_t)n_cols + 31u) >> 5) * 4u;
    const size_t outsign_bytes = (((size_t)n_rows + 31u) >> 5) * 4u;

    if (hdr.tiles_off < sizeof(hdr) || (hdr.tiles_off & 3u) != 0u || hdr.srow_off < sizeof(hdr)) {
        return Q4_ERR_INVALID_ARG;
    }
    if ((hdr.flags & Q4_FITQ2_FLAG_IN_SIGNS) && hdr.insign_off < sizeof(hdr)) {
        return Q4_ERR_INVALID_ARG;
    }
    if ((hdr.flags & Q4_FITQ2_FLAG_OUT_SIGNS) && hdr.outsign_off < sizeof(hdr)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (max_bytes > 0u) {
        if (!bridge_range_within((size_t)hdr.tiles_off, tiles_bytes, max_bytes) ||
            !bridge_range_within((size_t)hdr.srow_off, srow_bytes, max_bytes)) {
            return Q4_ERR_INVALID_ARG;
        }
        if ((hdr.flags & Q4_FITQ2_FLAG_IN_SIGNS) &&
            !bridge_range_within((size_t)hdr.insign_off, insign_bytes, max_bytes)) {
            return Q4_ERR_INVALID_ARG;
        }
        if ((hdr.flags & Q4_FITQ2_FLAG_OUT_SIGNS) &&
            !bridge_range_within((size_t)hdr.outsign_off, outsign_bytes, max_bytes)) {
            return Q4_ERR_INVALID_ARG;
        }
    }

    const uint8_t *in_signs  = (hdr.flags & Q4_FITQ2_FLAG_IN_SIGNS)  ? (base + hdr.insign_off)  : NULL;
    const uint8_t *out_signs = (hdr.flags & Q4_FITQ2_FLAG_OUT_SIGNS) ? (base + hdr.outsign_off) : NULL;
    const uint8_t *tiles_bytes_base = base + hdr.tiles_off;
    const uint8_t *srow_base        = base + hdr.srow_off;

    for (uint32_t r = 0u; r < n_rows; ++r) {
        if (!isfinite(bridge_rd_f32(srow_base + (size_t)r * 4u))) {
            return Q4_ERR_INVALID_ARG;
        }
    }

    if (is_plain8) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(parallel_inner)
#endif
        for (uint32_t r = 0u; r < n_rows; ++r) {
            const float srr = bridge_rd_f32(srow_base + (size_t)r * 4u);
            const uint8_t *row_u8 = tiles_bytes_base + (size_t)r * n_cols;
            float *dst = out + (size_t)r * n_cols;
            for (uint32_t col = 0u; col < n_cols; ++col) {
                dst[col] = srr * (float)((int32_t)row_u8[col] - 128);
            }
        }
        return bridge_fitq2_unrotate_f64_to_f32(
            out, n_rows, n_cols, (uint32_t)hdr.rot_in, (uint32_t)hdr.rot_out,
            NULL, NULL, in_signs, out_signs, parallel_inner);
    }

    const int tile_inmajor = (hdr.flags & Q4_FITQ2_FLAG_TILE_INMAJOR) != 0u;
    const float centre     = c->centre;
    const float unit_f32   = hdr.unit_f32;
    const int code_id      = (int)hdr.code_id;

    int err = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:err) if(parallel_inner)
#endif
    for (uint32_t rg = 0u; rg < n_rg; ++rg) {
        const uint32_t row0 = rg << 4;
        const uint32_t band = rg >> 5;
        const uint32_t lane = rg & 31u;

        float sr[16];
        for (uint32_t r = 0u; r < 16u; ++r) {
            sr[r] = bridge_rd_f32(srow_base + (size_t)(row0 + r) * 4u);
        }

        uint8_t tile_q[256] = {0};
        uint32_t tmp[48] = {0};
        const size_t super_tile_bytes = (size_t)nw * 32u * 4u;
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            const size_t st_idx = tile_inmajor
                ? ((size_t)kt * n_bands + (size_t)band)
                : ((size_t)band * n_kt + (size_t)kt);
            const uint8_t *kt_base = tiles_bytes_base + st_idx * super_tile_bytes;
            for (uint32_t w = 0u; w < nw; ++w) {
                tmp[w] = bridge_rd_u32(kt_base + ((size_t)w * 32u + lane) * 4u);
            }
            const int rc = q4_bridge_fitq2_decode_ring(code_id, tmp, 256u, tile_q, NULL);
            if (rc != Q4_OK) {
                err |= rc;
                continue;
            }
            const uint32_t col0 = kt << 4;
            for (uint32_t r = 0u; r < 16u; ++r) {
                float *dst = out + (size_t)(row0 + r) * n_cols + col0;
                const uint8_t *src = tile_q + (size_t)r * 16u;
                const float srr = sr[r];
                for (uint32_t col = 0u; col < 16u; ++col) {
                    const float dq = (float)src[col] - centre;
                    const float su = dq * unit_f32;
                    dst[col] = su * srr;
                }
            }
        }
    }
    if (err != 0) return err;

    return bridge_fitq2_unrotate_f64_to_f32(
        out, n_rows, n_cols, (uint32_t)hdr.rot_in, (uint32_t)hdr.rot_out,
        NULL, NULL, in_signs, out_signs, parallel_inner);
}

/* Exact tile-once FITQ32 matrix dequant (bit-identical to q4_dequant_row_ref).
 * Dispatches "FTQ1" (FITQ 1.0, FP16 s_row) and "FTQ2" (FITQ 2.0, FP32 s_row).
 * If max_bytes > 0, enforces strict bounds checks on header, tiles, srow, and sign masks. */
static int dequant_fitq32_impl(
    const uint8_t *base,
    size_t max_bytes,
    uint32_t n_rows,
    uint32_t n_cols,
    float *out,
    int parallel_inner
) {
    if (max_bytes > 0u && max_bytes < sizeof(q4_fitq_mat_hdr_t)) return Q4_ERR_INVALID_ARG;
    q4_fitq_mat_hdr_t hdr;
    memcpy(&hdr, base, sizeof(hdr));
    if (hdr.magic == Q4_FITQ2_MAT_MAGIC) {
        return dequant_fitq2_blob_impl(base, max_bytes, n_rows, n_cols, out, parallel_inner);
    }
    if (hdr.magic != Q4_FITQ_MAT_MAGIC) return Q4_ERR_BAD_MAGIC;
    if (hdr.n_rows != n_rows || hdr.n_cols != n_cols) return Q4_ERR_INVALID_ARG;
    const uint32_t nw = fitq_tile_words((int)hdr.code_id);
    if (nw == 0u || (n_cols & 15u) != 0u) return Q4_ERR_INVALID_ARG;

    /* FWHT block sizes MUST be 0, 1, or a power of two dividing the dimension */
    if (hdr.rot_in > 1u) {
        if (!bridge_is_pow2_u32(hdr.rot_in) || (n_cols % hdr.rot_in) != 0u) {
            return Q4_ERR_INVALID_ARG;
        }
    }
    if (hdr.rot_out > 1u) {
        if (!bridge_is_pow2_u32(hdr.rot_out) || (n_rows % hdr.rot_out) != 0u) {
            return Q4_ERR_INVALID_ARG;
        }
    }

    const uint32_t n_kt = n_cols >> 4;
    const uint32_t n_rg = (n_rows + 15u) >> 4;
    const uint32_t n_bands = (n_rows + 511u) >> 9;
    const size_t tiles_bytes = (size_t)n_bands * (size_t)n_kt * (size_t)nw * 32u * sizeof(uint32_t);
    const size_t srow_bytes  = (size_t)n_rows * 2u;
    const size_t insign_bytes = ((size_t)n_cols + 7u) >> 3;
    const size_t outsign_bytes = ((size_t)n_rows + 7u) >> 3;

    if (hdr.tiles_off < sizeof(hdr) || (hdr.tiles_off & 3u) != 0u || hdr.srow_off < sizeof(hdr)) {
        return Q4_ERR_INVALID_ARG;
    }
    if ((hdr.flags & Q4_FITQ_FLAG_IN_SIGNS) && hdr.insign_off < sizeof(hdr)) {
        return Q4_ERR_INVALID_ARG;
    }
    if ((hdr.flags & Q4_FITQ_FLAG_OUT_SIGNS) && hdr.outsign_off < sizeof(hdr)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (max_bytes > 0u) {
        if (!bridge_range_within((size_t)hdr.tiles_off, tiles_bytes, max_bytes) ||
            !bridge_range_within((size_t)hdr.srow_off, srow_bytes, max_bytes)) {
            return Q4_ERR_INVALID_ARG;
        }
        if ((hdr.flags & Q4_FITQ_FLAG_IN_SIGNS) &&
            !bridge_range_within((size_t)hdr.insign_off, insign_bytes, max_bytes)) {
            return Q4_ERR_INVALID_ARG;
        }
        if ((hdr.flags & Q4_FITQ_FLAG_OUT_SIGNS) &&
            !bridge_range_within((size_t)hdr.outsign_off, outsign_bytes, max_bytes)) {
            return Q4_ERR_INVALID_ARG;
        }
    }

    const uint8_t *in_signs  = (hdr.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? (base + hdr.insign_off)  : NULL;
    const uint8_t *out_signs = (hdr.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? (base + hdr.outsign_off) : NULL;
    const uint32_t *tiles_base = (const uint32_t *)(base + hdr.tiles_off);
    const uint8_t *srow_base   = base + hdr.srow_off;
    const int32_t c256         = hdr.c256;
    const int code_id          = (int)hdr.code_id;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(parallel_inner)
#endif
    for (uint32_t rg = 0u; rg < n_rg; ++rg) {
        const uint32_t row0 = rg << 4;
        const uint32_t n_r  = (row0 + 16u <= n_rows) ? 16u : (n_rows - row0);
        const uint32_t band = rg >> 5;
        const uint32_t lane = rg & 31u;
        const uint32_t *bt  = tiles_base + (size_t)band * n_kt * nw * 32u;

        float sc[16] = {0};
        for (uint32_t r = 0u; r < n_r; ++r) {
            const float sr = q4_f16_to_f32_bits(bridge_rd_u16(srow_base + (size_t)(row0 + r) * 2u));
            sc[r] = hdr.unit_f32 * sr * (1.0f / 256.0f);
        }

        uint8_t tile_u8[256] = {0};
        for (uint32_t kt = 0u; kt < n_kt; ++kt) {
            fitq_decode_tile32_lane(bt + (size_t)kt * nw * 32u, lane, code_id, tile_u8, NULL);
            const uint32_t col0 = kt << 4;
            for (uint32_t r = 0u; r < n_r; ++r) {
                float *dst = out + (size_t)(row0 + r) * n_cols + col0;
                const uint8_t *src = tile_u8 + (size_t)r * 16u;
                const float scr = sc[r];
                for (uint32_t c = 0u; c < 16u; ++c) {
                    dst[c] = (float)(256 * (int32_t)src[c] - c256) * scr;
                }
            }
        }

        if (hdr.rot_in > 1u && (n_cols % hdr.rot_in) == 0u) {
            const uint32_t n_in_blk = n_cols / hdr.rot_in;
            for (uint32_t r = 0u; r < n_r; ++r) {
                float *row = out + (size_t)(row0 + r) * n_cols;
                bridge_fwht_inplace(row, hdr.rot_in, n_in_blk);
                if (in_signs) bridge_apply_bitmask_signs(row, in_signs, n_cols);
            }
        } else if (in_signs) {
            for (uint32_t r = 0u; r < n_r; ++r) {
                bridge_apply_bitmask_signs(out + (size_t)(row0 + r) * n_cols, in_signs, n_cols);
            }
        }
    }

    if (hdr.rot_out > 1u && (n_rows % hdr.rot_out) == 0u) {
        if (parallel_inner) {
            const uint32_t n_blk = n_rows / hdr.rot_out;
            const float inv = 1.0f / sqrtf((float)hdr.rot_out);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static)
#endif
            for (uint32_t rb = 0u; rb < n_blk; ++rb) {
                const uint32_t r_off = rb * hdr.rot_out;
                for (uint32_t h = 1u; h < hdr.rot_out; h <<= 1) {
                    for (uint32_t i = 0u; i < hdr.rot_out; i += (h << 1)) {
                        for (uint32_t j = 0u; j < h; ++j) {
                            float *ru = out + (size_t)(r_off + i + j) * n_cols;
                            float *rv = out + (size_t)(r_off + i + j + h) * n_cols;
                            for (uint32_t c = 0u; c < n_cols; ++c) {
                                float u = ru[c];
                                float v = rv[c];
                                ru[c] = u + v;
                                rv[c] = u - v;
                            }
                        }
                    }
                }
                for (uint32_t i = 0u; i < hdr.rot_out; ++i) {
                    float *r = out + (size_t)(r_off + i) * n_cols;
                    for (uint32_t c = 0u; c < n_cols; ++c) r[c] *= inv;
                }
            }
        } else {
            bridge_fwht_cols_contiguous(out, n_rows, n_cols, hdr.rot_out);
        }
    }

    if (out_signs) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(parallel_inner)
#endif
        for (uint32_t r = 0u; r < n_rows; ++r) {
            if ((out_signs[r >> 3] >> (r & 7u)) & 1u) {
                float *row = out + (size_t)r * n_cols;
                for (uint32_t c = 0u; c < n_cols; ++c) row[c] = -row[c];
            }
        }
    }
    return Q4_OK;
}

static int dequant_matrix_impl(
    uint16_t qtype,
    uint8_t layout_mode,
    uint32_t qmode,
    int8_t scale_exp_bias,
    const uint8_t *base,
    size_t max_bytes,
    const uint32_t *plane_off,
    uint32_t n_rows,
    uint32_t n_cols,
    uint16_t fwht_block_size,
    uint32_t sign_mode,
    uint32_t fwht_seed,
    float *out,
    int parallel_inner
) {
    if (!base || !out || n_rows == 0u || n_cols == 0u) return Q4_ERR_INVALID_ARG;
    (void)parallel_inner;

    if (layout_mode == Q4_LAYOUT_HVX_FITQ2_32) {
        return dequant_fitq2_blob_impl(base, max_bytes, n_rows, n_cols, out, parallel_inner);
    }
    if (layout_mode == Q4_LAYOUT_HVX_FITQ32) {
        return dequant_fitq32_impl(base, max_bytes, n_rows, n_cols, out, parallel_inner);
    }

    float signs[128];
    int use_signs = 0;
    if (fwht_block_size > 0u) {
        if (fwht_block_size != 32u && fwht_block_size != 64u && fwht_block_size != 128u) {
            return Q4_ERR_INVALID_ARG;
        }
        if ((n_cols % fwht_block_size) != 0u) return Q4_ERR_INVALID_ARG;
        if (sign_mode == 2u) {
            for (uint32_t i = 0u; i < fwht_block_size; ++i) signs[i] = bridge_rudin_shapiro_sign(i);
            use_signs = 1;
        } else if (sign_mode == 1u && fwht_seed == Q4_FWHT_SEED_CANONICAL) {
            for (uint32_t i = 0u; i < fwht_block_size; ++i) {
                uint64_t mask = (i < 64u) ? Q4_FWHT_SIGN_LO : Q4_FWHT_SIGN_HI;
                signs[i] = ((mask >> (i & 63u)) & 1ULL) ? -1.0f : 1.0f;
            }
            use_signs = 1;
        } else if (sign_mode == 1u && fwht_seed != 0u) {
            uint64_t st = (uint64_t)fwht_seed;
            for (uint32_t i = 0u; i < fwht_block_size; ++i) {
                signs[i] = (bridge_splitmix64(&st) & 1ULL) ? -1.0f : 1.0f;
            }
            use_signs = 1;
        }
    }

    int err = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:err) if(parallel_inner)
#endif
    for (uint32_t r = 0u; r < n_rows; ++r) {
        float *row = out + (size_t)r * n_cols;
        int rc = q4_dequant_row_ref(qtype, layout_mode, qmode, scale_exp_bias,
                                    base, plane_off, r, n_cols, row);
        if (rc != Q4_OK) {
            err = rc;
            continue;
        }
        if (fwht_block_size > 0u) {
            bridge_fwht_inplace(row, fwht_block_size, n_cols / fwht_block_size);
            if (use_signs) {
                for (uint32_t off = 0u; off < n_cols; off += fwht_block_size) {
                    for (uint32_t i = 0u; i < fwht_block_size; ++i) {
                        row[off + i] *= signs[i];
                    }
                }
            }
        }
    }
    return err;
}

int q4_bridge_dequant_matrix_bounded(
    uint16_t qtype,
    uint8_t layout_mode,
    uint32_t qmode,
    int8_t scale_exp_bias,
    const uint8_t *base,
    size_t max_bytes,
    const uint32_t *plane_off,
    uint32_t n_rows,
    uint32_t n_cols,
    uint16_t fwht_block_size,
    uint32_t sign_mode,
    uint32_t fwht_seed,
    float *out
) {
    if (max_bytes == 0u) return Q4_ERR_INVALID_ARG;
    return dequant_matrix_impl(qtype, layout_mode, qmode, scale_exp_bias, base, max_bytes,
                               plane_off, n_rows, n_cols, fwht_block_size, sign_mode,
                               fwht_seed, out, 1);
}

int q4_bridge_dequant_matrix(
    uint16_t qtype,
    uint8_t layout_mode,
    uint32_t qmode,
    int8_t scale_exp_bias,
    const uint8_t *base,
    const uint32_t *plane_off,
    uint32_t n_rows,
    uint32_t n_cols,
    uint16_t fwht_block_size,
    uint32_t sign_mode,
    uint32_t fwht_seed,
    float *out
) {
    return dequant_matrix_impl(qtype, layout_mode, qmode, scale_exp_bias, base, 0u, plane_off,
                               n_rows, n_cols, fwht_block_size, sign_mode, fwht_seed, out, 1);
}

typedef struct {
    uint64_t file_offset;
    uint32_t gate_off;
    uint32_t up_off;
    uint32_t down_off;
    uint32_t gate_plane_off[5];
    uint32_t up_plane_off[5];
    uint32_t down_plane_off[5];
    uint32_t flags;
    uint32_t fwht_seed;
    uint16_t gate_qtype;
    uint16_t up_qtype;
    uint16_t down_qtype;
    uint16_t fwht_block_size;
    uint8_t  layout_mode;
    int8_t   scale_exp_bias;
    uint8_t  _pad[2];
} bridge_expert_spec_t;

int q4_bridge_dequant_layer_experts(
    const uint8_t *file_base,
    const bridge_expert_spec_t *specs,
    uint32_t n_experts,
    uint32_t hidden_size,
    uint32_t moe_inter,
    float *gate_up_out,
    float *down_out
) {
    if (!file_base || !specs || !gate_up_out || !down_out || n_experts == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    const size_t gu_stride = (size_t)2u * moe_inter * hidden_size;
    const size_t half_gu   = (size_t)moe_inter * hidden_size;
    const size_t dn_stride = (size_t)hidden_size * moe_inter;

    int err = 0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 2) reduction(|:err)
#endif
    for (uint32_t e = 0u; e < n_experts; ++e) {
        const bridge_expert_spec_t *s = &specs[e];
        const uint8_t *ebase = file_base + s->file_offset;
        const uint32_t qmode = s->flags & Q4_QMODE_MASK;
        uint32_t sign_mode = 0u;
        if (s->flags & Q4_EFLAG_FWHT_RUDIN_SHAPIRO) sign_mode = 2u;
        else if (s->flags & Q4_EFLAG_FWHT_SIGNS)    sign_mode = 1u;
        const uint16_t fwht_gu = (s->flags & Q4_EFLAG_FWHT_GATE_UP) ? s->fwht_block_size : 0u;
        const uint16_t fwht_dn = (s->flags & Q4_EFLAG_FWHT_DOWN)    ? s->fwht_block_size : 0u;

        float *gu_dst = gate_up_out + (size_t)e * gu_stride;
        float *dn_dst = down_out    + (size_t)e * dn_stride;

        int rc1 = dequant_matrix_impl(
            s->gate_qtype, s->layout_mode, qmode, s->scale_exp_bias,
            ebase + s->gate_off, 0u, s->gate_plane_off, moe_inter, hidden_size,
            fwht_gu, sign_mode, s->fwht_seed, gu_dst, 0);
        int rc2 = dequant_matrix_impl(
            s->up_qtype, s->layout_mode, qmode, s->scale_exp_bias,
            ebase + s->up_off, 0u, s->up_plane_off, moe_inter, hidden_size,
            fwht_gu, sign_mode, s->fwht_seed, gu_dst + half_gu, 0);
        int rc3 = dequant_matrix_impl(
            s->down_qtype, s->layout_mode, qmode, s->scale_exp_bias,
            ebase + s->down_off, 0u, s->down_plane_off, hidden_size, moe_inter,
            fwht_dn, sign_mode, s->fwht_seed, dn_dst, 0);
        if (rc1 != Q4_OK) err |= rc1;
        if (rc2 != Q4_OK) err |= rc2;
        if (rc3 != Q4_OK) err |= rc3;
    }
    return err;
}

int q4_bridge_validate_q4e2_hdr(const uint8_t *hdr_bytes) {
    return engram_page4k_validate_header((const q4_engram_page4k_header_t *)hdr_bytes);
}

int q4_bridge_dequant_q4e2_rows(
    int fd,
    const uint8_t *hdr_bytes,
    const uint64_t *row_ids,
    uint32_t n_rows,
    float *out
) {
    if (fd < 0 || !hdr_bytes || !row_ids || !out) return ENGRAM_P4K_ERR_INVALID_ARG;
    const q4_engram_page4k_header_t *hdr = (const q4_engram_page4k_header_t *)hdr_bytes;
    const uint32_t rpp = hdr->rows_per_page;
    int err = 0;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:err)
#endif
    for (uint32_t i = 0u; i < n_rows; ++i) {
        uint8_t page[ENGRAM_PAGE4K_BYTES];
        uint64_t page_idx = 0ULL;
        uint32_t slot = 0u;
        engram_page4k_row_loc(row_ids[i], rpp, &page_idx, &slot);
        uint64_t foff = engram_page4k_page_file_offset(hdr, page_idx);
        ssize_t nread = pread(fd, page, ENGRAM_PAGE4K_BYTES, (off_t)foff);
        if (nread != (ssize_t)ENGRAM_PAGE4K_BYTES) {
            err = ENGRAM_P4K_ERR_INVALID_ARG;
            continue;
        }
        int rc = engram_page4k_dequant_row(hdr, page, slot, out + (size_t)i * ENGRAM_PAGE4K_ROW_DIM);
        if (rc != ENGRAM_P4K_OK) err = rc;
    }
    return err;
}
