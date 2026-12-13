/*
 * engram_page4k_ref.h — Clean-room ISO C11 specification and bit-exact scalar
 * reference decoder for Harmony SM8850 Q4E2 4 KiB-super-page Engram / PLE tables:
 *   - ENGRAM_PAGE4K_I8 (primary, 21.14 GB for Qwen4-35B-A3B):
 *       31 rows/page x 128 B symmetric int8 [-127, 127]  (bytes [0..3967], 128B HVX aligned!)
 *     + 31 x 2 B IEEE-754 FP16 per-row scales            (bytes [3968..4029])
 *     + 66 B zero-padded trailer (bytes [4092..4095] = optional IEEE CRC32)
 *     = EXACT 4,096 B UFS 4.1 O_DIRECT page (0% page straddle, 1 IOPS data+scale!).
 *   - ENGRAM_PAGE4K_Q4 (optional compact tier, 10.57 GB for Qwen4-35B-A3B):
 *       62 rows/page x 64 B 4-bit packed nibbles         (bytes [0..3967], 64B aligned!)
 *     + 62 x 2 B IEEE-754 FP16 norm-restored row scales  (bytes [3968..4091])
 *     + 4 B zero-padded trailer / optional IEEE CRC32    (bytes [4092..4095])
 *     = EXACT 4,096 B UFS 4.1 O_DIRECT page (0% page straddle, 3.57x LRU density!).
 *
 * Header compatibility:
 *   Bytes [0..483] of `q4_engram_page4k_header_t` mirror `q4_engram_header_t`
 *   (include/q4_format.h, Q4E1 "Q4EN") byte-for-byte at identical field offsets.
 *   Uses distinct magic "Q4E2" (0x32453451u) and version 0x00020000u so legacy
 *   flat-row Q4E1 readers fail closed instead of misreading super-pages.
 *   Extension fields occupy bytes [484..607] inside Q4E1's reserved region.
 *
 * Strictly FP_CONTRACT OFF where supported for deterministic IEEE-754 rounding.
 * Zero dynamic allocation. Zero LUTs required for I8 or Q4_SYM.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef HARMONY_ENGRAM_PAGE4K_REF_H
#define HARMONY_ENGRAM_PAGE4K_REF_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define ENGRAM_P4K_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#elif defined(__cplusplus)
#define ENGRAM_P4K_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define ENGRAM_P4K_STATIC_ASSERT(cond, msg) typedef char engram_p4k_sa_##__LINE__[(cond) ? 1 : -1]
#endif

/* Container magic & version */
#define ENGRAM_Q4E1_MAGIC               0x4E453451u /* "Q4EN" (legacy flat-row .q4e) */
#define ENGRAM_Q4E2_MAGIC               0x32453451u /* "Q4E2" (4 KiB super-page .q4e) */
#define ENGRAM_Q4E2_VERSION             0x00020000u /* v2.0 */
#define ENGRAM_Q4E2_HEADER_BYTES        4096u
#define ENGRAM_PAGE4K_BYTES             4096u
#define ENGRAM_PAGE4K_ROW_DIM           128u

/* Non-colliding qtype IDs (include/q4_format.h uses 0..63) */
#define ENGRAM_P4K_QT_I8                70u /* 31 rows/4K: int8[128] + fp16 scale */
#define ENGRAM_P4K_QT_Q4_LLOYD          71u /* 62 rows/4K: u4[128] Lloyd-Max + norm-restored fp16 scale */
#define ENGRAM_P4K_QT_Q4_SYM            72u /* 62 rows/4K: u4[128] mid-riser (2q-15) + norm-restored fp16 scale */

/* Exact 4,096 B super-page geometry constants */
#define ENGRAM_P4K_I8_ROWS_PER_PAGE     31u
#define ENGRAM_P4K_I8_ROW_BYTES         128u
#define ENGRAM_P4K_I8_DATA_OFFSET       0u
#define ENGRAM_P4K_I8_DATA_BYTES        3968u /* 31 * 128 */
#define ENGRAM_P4K_I8_SCALE_OFFSET      3968u
#define ENGRAM_P4K_I8_SCALE_BYTES       62u   /* 31 * 2 */
#define ENGRAM_P4K_I8_TRAILER_OFFSET    4030u
#define ENGRAM_P4K_I8_TRAILER_BYTES     66u   /* 3968 + 62 + 66 == 4096 */

#define ENGRAM_P4K_Q4_ROWS_PER_PAGE     62u
#define ENGRAM_P4K_Q4_ROW_BYTES         64u
#define ENGRAM_P4K_Q4_DATA_OFFSET       0u
#define ENGRAM_P4K_Q4_DATA_BYTES        3968u /* 62 * 64 */
#define ENGRAM_P4K_Q4_SCALE_OFFSET      3968u
#define ENGRAM_P4K_Q4_SCALE_BYTES       124u  /* 62 * 2 */
#define ENGRAM_P4K_Q4_TRAILER_OFFSET    4092u
#define ENGRAM_P4K_Q4_TRAILER_BYTES     4u    /* 3968 + 124 + 4 == 4096 */

/* Header flags (q4_engram_page4k_header_t.flags) */
#define ENGRAM_Q4E2_FLAG_PAGE_CRC32     (1u << 0) /* Last 4 B [4092..4095] of each 4K page hold IEEE CRC32([0..4091]) */
#define ENGRAM_Q4E2_FLAG_HAS_SHA256     (1u << 1) /* payload_sha256[32] is populated and verified */

/* Quantization audit flags (q4_engram_page4k_header_t.quant_flags) */
#define ENGRAM_P4K_QFLAG_NORM_RESTORE   (1u << 0) /* Per-row L2 norm restoration applied (arXiv:2610.21810v3) */
#define ENGRAM_P4K_QFLAG_SCALE_FLOOR_N  (1u << 1) /* Nonzero tiny scales clamped >= FP16 min normal 2^-14 (0 subnormals) */
#define ENGRAM_P4K_QFLAG_SUBNORMAL_OK   (1u << 2) /* Subnormal IEEE-754 FP16 scales allowed (non-FTZ decode required) */

/* Default Qwen4-35B-A3B Layer-1 PLE constants (64-bit odd multipliers — NEVER cast via float!) */
#define ENGRAM_QWEN4_ROWS_ACTIVE        160003086ULL
#define ENGRAM_QWEN4_LAYER_ID           1u
#define ENGRAM_QWEN4_MAX_NGRAM          3u
#define ENGRAM_QWEN4_HEADS_PER_NGRAM    8u
#define ENGRAM_QWEN4_TOTAL_HEADS        16u
#define ENGRAM_QWEN4_EOS_TOKEN_ID       248044u
#define ENGRAM_QWEN4_IMAGE_TOKEN_ID     248056u

/* Error codes returned by validation / decode helpers */
#define ENGRAM_P4K_OK                   0
#define ENGRAM_P4K_ERR_INVALID_ARG      -1
#define ENGRAM_P4K_ERR_BAD_MAGIC        -2
#define ENGRAM_P4K_ERR_BAD_VERSION      -3
#define ENGRAM_P4K_ERR_BAD_CRC          -4
#define ENGRAM_P4K_ERR_BAD_GEOMETRY     -5
#define ENGRAM_P4K_ERR_BAD_AUDIT        -6
#define ENGRAM_P4K_ERR_UNSUPPORTED_QT   -7

/* =========================================================================
 * Q4E2 4,096 B Super-Page Engram Container Header
 * Bytes [0..483] match `q4_engram_header_t` (include/q4_format.h) 1:1.
 * ========================================================================= */
typedef struct q4_engram_page4k_header_s {
    /* [0..31] Identification (32 B) */
    uint32_t magic;                 /* ENGRAM_Q4E2_MAGIC ("Q4E2") */
    uint32_t version;               /* ENGRAM_Q4E2_VERSION (0x00020000) */
    uint32_t header_bytes;          /* 4096 */
    uint32_t flags;                 /* ENGRAM_Q4E2_FLAG_* */
    uint64_t total_file_bytes;      /* data_offset + payload_bytes (multiple of 4096) */
    uint32_t header_crc32;          /* IEEE CRC32 over [0..4095] with this field zeroed */
    uint32_t qtype;                 /* ENGRAM_P4K_QT_I8 (70), Q4_LLOYD (71), or Q4_SYM (72) */

    /* [32..95] Table Layout (64 B) */
    uint64_t data_offset;           /* 4096 (always multiple of 4096 for O_DIRECT) */
    uint64_t payload_bytes;         /* n_pages * 4096 */
    uint64_t n_rows_active;         /* e.g. 160003086 */
    uint64_t n_rows_padded;         /* n_pages * rows_per_page */
    uint32_t row_dim;               /* 128 */
    uint32_t row_bytes;             /* 128 (I8) or 64 (Q4) — packed data bytes per row (scale stored in page scale region) */
    uint32_t rows_per_page;         /* 31 (I8) or 62 (Q4) */
    uint32_t layer_id;              /* 1 */
    uint32_t max_ngram;             /* 3 */
    uint32_t heads_per_ngram;       /* 8 */
    uint32_t eos_token_id;          /* 248044 */
    uint32_t image_token_id;        /* 248056 */

    /* [96..383] Exact 64-bit Hash Tables (288 B) */
    uint64_t multipliers[4];        /* {23703573157769, 20109073645365, 8052911324071, 0} */
    uint64_t head_vocab[16];        /* 16 consecutive primes >= 10,000,000 */
    uint64_t head_offsets[16];      /* Prefix sum of head_vocab */

    /* [384..479] Provenance (96 B) */
    char     source_name[64];       /* Null-terminated source tag (no local paths) */
    uint8_t  payload_sha256[32];    /* SHA-256 of raw payload bytes [data_offset .. total_file_bytes) */

    /* [480..483] Legacy compatibility field (4 B) */
    float    global_scale;          /* 0.0f = unused (per-row FP16 scales live in page scale region) */

    /* [484..543] Q4E2 Super-Page Geometry & Scale Audit Extension (60 B, naturally aligned) */
    uint32_t page_bytes;            /* 4096 */
    uint64_t n_pages;               /* ceil(n_rows_active / rows_per_page) */
    uint32_t data_region_offset;    /* 0 (128B aligned) */
    uint32_t data_region_bytes;     /* 3968 */
    uint32_t scale_region_offset;   /* 3968 */
    uint32_t scale_region_bytes;    /* 62 (I8) or 124 (Q4) */
    uint32_t trailer_offset;        /* 4030 (I8) or 4092 (Q4) */
    uint32_t trailer_bytes;         /* 66 (I8) or 4 (Q4) */
    uint32_t quant_flags;           /* ENGRAM_P4K_QFLAG_* */
    uint32_t scale_audit_nan_inf;   /* MUST be 0 */
    uint32_t scale_audit_subnormal; /* 0 when ENGRAM_P4K_QFLAG_SCALE_FLOOR_N is set */
    uint32_t scale_audit_zero;      /* Count of exact-zero active rows */
    float    scale_audit_min_nz;    /* Minimum nonzero FP16 scale value across active rows */
    float    scale_audit_max;       /* Maximum FP16 scale value across active rows */

    /* [544..607] Optional 16-Level Codebook (64 B; populated for Q4_LLOYD, zeroed otherwise) */
    float    lut16[16];

    /* [608..4095] Zero-filled reserved pad (3,488 B) */
    uint8_t  reserved[4096 - 608];
} q4_engram_page4k_header_t;

ENGRAM_P4K_STATIC_ASSERT(sizeof(q4_engram_page4k_header_t) == 4096, "q4_engram_page4k_header_t must be 4096 bytes");
ENGRAM_P4K_STATIC_ASSERT(offsetof(q4_engram_page4k_header_t, data_offset) == 32, "Q4E1 data_offset parity");
ENGRAM_P4K_STATIC_ASSERT(offsetof(q4_engram_page4k_header_t, multipliers) == 96, "Q4E1 multipliers parity");
ENGRAM_P4K_STATIC_ASSERT(offsetof(q4_engram_page4k_header_t, source_name) == 384, "Q4E1 source_name parity");
ENGRAM_P4K_STATIC_ASSERT(offsetof(q4_engram_page4k_header_t, global_scale) == 480, "Q4E1 global_scale parity");
ENGRAM_P4K_STATIC_ASSERT(offsetof(q4_engram_page4k_header_t, page_bytes) == 484, "Q4E2 page_bytes offset");
ENGRAM_P4K_STATIC_ASSERT(offsetof(q4_engram_page4k_header_t, n_pages) == 488, "Q4E2 n_pages offset");
ENGRAM_P4K_STATIC_ASSERT(offsetof(q4_engram_page4k_header_t, lut16) == 544, "Q4E2 lut16 offset");
ENGRAM_P4K_STATIC_ASSERT(offsetof(q4_engram_page4k_header_t, reserved) == 608, "Q4E2 reserved offset");

/* =========================================================================
 * IEEE-754 Non-FTZ FP16 -> FP32 & IEEE 802.3 CRC32 Helpers
 * ========================================================================= */

static inline uint16_t engram_p4k_rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t engram_p4k_rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Exact IEEE-754 binary16 -> binary32 (non-FTZ safe for all normals, subnormals, zeros, Inf/NaN). */
static inline float engram_page4k_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp5 = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x03FFu;
    uint32_t u;
    if (exp5 == 0x1Fu) {
        u = sign | 0x7F800000u | (man << 13);
    } else if (exp5 == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            /* Subnormal: value = (-1)^s * man * 2^-24 (exact IEEE-754 binary32, no FTZ flush!) */
            const uint32_t two_m24_bits = 0x33800000u;
            float two_m24;
            memcpy(&two_m24, &two_m24_bits, sizeof(two_m24));
            float mag = (float)man * two_m24;
            return sign ? -mag : mag;
        }
    } else {
        u = sign | ((exp5 + 112u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* Bitwise IEEE 802.3 CRC32 (matches zlib.crc32 & tools/pack_engram.c, zero static mutable state). */
static inline uint32_t engram_page4k_crc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c ^= (uint32_t)p[i];
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

/* =========================================================================
 * Super-Page Addressing, Header Validation & Page CRC32 Verification
 * ========================================================================= */

static inline int engram_page4k_row_loc(
    uint64_t row_id,
    uint32_t rows_per_page,
    uint64_t *out_page_idx,
    uint32_t *out_slot
) {
    if (rows_per_page == 0u || !out_page_idx || !out_slot) {
        return ENGRAM_P4K_ERR_INVALID_ARG;
    }
    *out_page_idx = row_id / (uint64_t)rows_per_page;
    *out_slot     = (uint32_t)(row_id % (uint64_t)rows_per_page);
    return ENGRAM_P4K_OK;
}

static inline uint64_t engram_page4k_page_file_offset(
    const q4_engram_page4k_header_t *hdr,
    uint64_t page_idx
) {
    return hdr->data_offset + page_idx * (uint64_t)ENGRAM_PAGE4K_BYTES;
}

static inline int engram_page4k_validate_header(const q4_engram_page4k_header_t *hdr) {
    if (!hdr) return ENGRAM_P4K_ERR_INVALID_ARG;
    if (hdr->magic != ENGRAM_Q4E2_MAGIC) return ENGRAM_P4K_ERR_BAD_MAGIC;
    if (hdr->version != ENGRAM_Q4E2_VERSION) return ENGRAM_P4K_ERR_BAD_VERSION;
    if (hdr->header_bytes != ENGRAM_Q4E2_HEADER_BYTES) return ENGRAM_P4K_ERR_BAD_GEOMETRY;

    /* Verify header CRC32 with header_crc32 field zeroed */
    q4_engram_page4k_header_t tmp;
    memcpy(&tmp, hdr, sizeof(tmp));
    tmp.header_crc32 = 0u;
    if (engram_page4k_crc32(&tmp, sizeof(tmp)) != hdr->header_crc32) {
        return ENGRAM_P4K_ERR_BAD_CRC;
    }

    if (hdr->row_dim != ENGRAM_PAGE4K_ROW_DIM ||
        hdr->page_bytes != ENGRAM_PAGE4K_BYTES ||
        (hdr->data_offset & 4095ULL) != 0ULL ||
        hdr->data_offset < ENGRAM_Q4E2_HEADER_BYTES ||
        hdr->n_rows_active == 0ULL) {
        return ENGRAM_P4K_ERR_BAD_GEOMETRY;
    }

    if (hdr->qtype == ENGRAM_P4K_QT_I8) {
        if (hdr->rows_per_page       != ENGRAM_P4K_I8_ROWS_PER_PAGE ||
            hdr->row_bytes           != ENGRAM_P4K_I8_ROW_BYTES ||
            hdr->data_region_offset  != ENGRAM_P4K_I8_DATA_OFFSET ||
            hdr->data_region_bytes   != ENGRAM_P4K_I8_DATA_BYTES ||
            hdr->scale_region_offset != ENGRAM_P4K_I8_SCALE_OFFSET ||
            hdr->scale_region_bytes  != ENGRAM_P4K_I8_SCALE_BYTES ||
            hdr->trailer_offset      != ENGRAM_P4K_I8_TRAILER_OFFSET ||
            hdr->trailer_bytes       != ENGRAM_P4K_I8_TRAILER_BYTES) {
            return ENGRAM_P4K_ERR_BAD_GEOMETRY;
        }
    } else if (hdr->qtype == ENGRAM_P4K_QT_Q4_LLOYD || hdr->qtype == ENGRAM_P4K_QT_Q4_SYM) {
        if (hdr->rows_per_page       != ENGRAM_P4K_Q4_ROWS_PER_PAGE ||
            hdr->row_bytes           != ENGRAM_P4K_Q4_ROW_BYTES ||
            hdr->data_region_offset  != ENGRAM_P4K_Q4_DATA_OFFSET ||
            hdr->data_region_bytes   != ENGRAM_P4K_Q4_DATA_BYTES ||
            hdr->scale_region_offset != ENGRAM_P4K_Q4_SCALE_OFFSET ||
            hdr->scale_region_bytes  != ENGRAM_P4K_Q4_SCALE_BYTES ||
            hdr->trailer_offset      != ENGRAM_P4K_Q4_TRAILER_OFFSET ||
            hdr->trailer_bytes       != ENGRAM_P4K_Q4_TRAILER_BYTES) {
            return ENGRAM_P4K_ERR_BAD_GEOMETRY;
        }
    } else {
        return ENGRAM_P4K_ERR_UNSUPPORTED_QT;
    }

    const uint64_t expected_pages = (hdr->n_rows_active + (uint64_t)hdr->rows_per_page - 1ULL) /
                                    (uint64_t)hdr->rows_per_page;
    if (hdr->n_pages != expected_pages ||
        hdr->n_rows_padded != hdr->n_pages * (uint64_t)hdr->rows_per_page ||
        hdr->payload_bytes != hdr->n_pages * (uint64_t)ENGRAM_PAGE4K_BYTES ||
        hdr->total_file_bytes != hdr->data_offset + hdr->payload_bytes) {
        return ENGRAM_P4K_ERR_BAD_GEOMETRY;
    }
    if (hdr->scale_audit_nan_inf != 0u) {
        return ENGRAM_P4K_ERR_BAD_AUDIT;
    }
    return ENGRAM_P4K_OK;
}

static inline int engram_page4k_verify_page_crc32(const uint8_t page[ENGRAM_PAGE4K_BYTES]) {
    if (!page) return ENGRAM_P4K_ERR_INVALID_ARG;
    const uint32_t stored = engram_p4k_rd_u32_le(page + (ENGRAM_PAGE4K_BYTES - 4u));
    const uint32_t calc   = engram_page4k_crc32(page, ENGRAM_PAGE4K_BYTES - 4u);
    return (stored == calc) ? ENGRAM_P4K_OK : ENGRAM_P4K_ERR_BAD_CRC;
}

/* =========================================================================
 * Bit-Exact Reference Row Decoders (0 LUT for I8 & Q4_SYM; 16B LUT for Q4_LLOYD)
 * ========================================================================= */

/* Decode slot in [0..30] from a 4,096 B ENGRAM_PAGE4K_I8 super-page into out[128] FP32. */
static inline int engram_page4k_i8_dequant_row(
    const uint8_t page[ENGRAM_PAGE4K_BYTES],
    uint32_t slot,
    float out[ENGRAM_PAGE4K_ROW_DIM]
) {
    if (!page || !out || slot >= ENGRAM_P4K_I8_ROWS_PER_PAGE) {
        return ENGRAM_P4K_ERR_INVALID_ARG;
    }
    const int8_t  *q_row = (const int8_t *)(page + (size_t)slot * ENGRAM_P4K_I8_ROW_BYTES);
    const uint16_t s_u16 = engram_p4k_rd_u16_le(page + ENGRAM_P4K_I8_SCALE_OFFSET + (size_t)slot * 2u);
    const float    scale = engram_page4k_f16_to_f32(s_u16);
    for (uint32_t j = 0u; j < ENGRAM_PAGE4K_ROW_DIM; ++j) {
        out[j] = (float)q_row[j] * scale;
    }
    return ENGRAM_P4K_OK;
}

/* Decode slot in [0..61] from a 4,096 B ENGRAM_PAGE4K_Q4 super-page into out[128] FP32.
 * Nibble order: byte j holds low nibble = col 2*j, high nibble = col 2*j+1 (j in [0..63]). */
static inline int engram_page4k_q4_dequant_row(
    const uint8_t page[ENGRAM_PAGE4K_BYTES],
    uint32_t slot,
    uint32_t qtype,
    const float lut16[16],
    float out[ENGRAM_PAGE4K_ROW_DIM]
) {
    if (!page || !out || slot >= ENGRAM_P4K_Q4_ROWS_PER_PAGE) {
        return ENGRAM_P4K_ERR_INVALID_ARG;
    }
    const uint8_t *q_row = page + (size_t)slot * ENGRAM_P4K_Q4_ROW_BYTES;
    const uint16_t s_u16 = engram_p4k_rd_u16_le(page + ENGRAM_P4K_Q4_SCALE_OFFSET + (size_t)slot * 2u);
    const float    scale = engram_page4k_f16_to_f32(s_u16);
    if (qtype == ENGRAM_P4K_QT_Q4_LLOYD) {
        if (!lut16) return ENGRAM_P4K_ERR_INVALID_ARG;
        for (uint32_t j = 0u; j < ENGRAM_P4K_Q4_ROW_BYTES; ++j) {
            const uint8_t b = q_row[j];
            out[2u * j]      = lut16[b & 0x0Fu] * scale;
            out[2u * j + 1u] = lut16[(b >> 4) & 0x0Fu] * scale;
        }
        return ENGRAM_P4K_OK;
    }
    if (qtype == ENGRAM_P4K_QT_Q4_SYM) {
        for (uint32_t j = 0u; j < ENGRAM_P4K_Q4_ROW_BYTES; ++j) {
            const uint8_t b = q_row[j];
            const int lo = (int)(b & 0x0Fu);
            const int hi = (int)((b >> 4) & 0x0Fu);
            out[2u * j]      = (float)(2 * lo - 15) * scale;
            out[2u * j + 1u] = (float)(2 * hi - 15) * scale;
        }
        return ENGRAM_P4K_OK;
    }
    return ENGRAM_P4K_ERR_UNSUPPORTED_QT;
}

/* Unified dispatcher using validated Q4E2 header metadata. */
static inline int engram_page4k_dequant_row(
    const q4_engram_page4k_header_t *hdr,
    const uint8_t page[ENGRAM_PAGE4K_BYTES],
    uint32_t slot,
    float out[ENGRAM_PAGE4K_ROW_DIM]
) {
    if (!hdr) return ENGRAM_P4K_ERR_INVALID_ARG;
    if (hdr->qtype == ENGRAM_P4K_QT_I8) {
        return engram_page4k_i8_dequant_row(page, slot, out);
    }
    if (hdr->qtype == ENGRAM_P4K_QT_Q4_LLOYD || hdr->qtype == ENGRAM_P4K_QT_Q4_SYM) {
        return engram_page4k_q4_dequant_row(page, slot, hdr->qtype, hdr->lut16, out);
    }
    return ENGRAM_P4K_ERR_UNSUPPORTED_QT;
}

#ifdef __cplusplus
}
#endif

#endif /* HARMONY_ENGRAM_PAGE4K_REF_H */
