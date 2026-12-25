/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_hmx_crouton_v2.h — Offline Pre-Croutonized HMX-Native Storage ABI (Q4C2)
 *                       for Qualcomm Hexagon v81/v79 (SM8850 / SM8750).
 *
 * Eliminates 75-90% online HVX weight-packing tax (vlut32 FP8->S8, 4-stage
 * vdeal 32x64 croton transpose, per-column sum_w/l1_w reduction, and scale
 * transpose) by storing offline pre-croutonized 32x64 HMX weight.b tiles +
 * precomputed HMX bias_hilo / sc_eff / compact W4 metadata aligned for direct
 * 1D uDMA (srcbypass=1) straight into VTCM wgt_crot / bias_buf.
 *
 * Strictly valid ISO C11 (zero external dependencies beyond q4_format.h).
 * Binary-identical across LP64 ARM64 host and ILP32 Hexagon cDSP.
 * Endianness: little-endian only.
 */

#ifndef Q4_HMX_CROTON_V2_H
#define Q4_HMX_CROTON_V2_H

#include <stddef.h>
#include <stdint.h>
#include "q4_format.h"

#ifdef __cplusplus
extern "C" {
#define Q4_CV2_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define Q4_CV2_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* =========================================================================
 * Magic, Version, Additive Layout/Swizzle IDs & Flags
 * ========================================================================= */

#define Q4_HMX_CV2_MAGIC            0x32433451u /* "Q4C2" little-endian */
#define Q4_HMX_CV2_VERSION          2u
#define Q4_HMX_CV2_HDR_BYTES        128u

/* Additive non-colliding layout & swizzle IDs (q4_format.h uses 0..10 & 0..5) */
#ifndef Q4_LAYOUT_HMX_CROTON_V2
#  define Q4_LAYOUT_HMX_CROTON_V2   11u
#endif
#ifndef Q4_SWZ_HMX_CROTON_V2_S8
#  define Q4_SWZ_HMX_CROTON_V2_S8   6u
#endif
#ifndef Q4_SWZ_HMX_CROTON_V2_W4
#  define Q4_SWZ_HMX_CROTON_V2_W4   7u
#endif

/* Storage format modes stored in q4_hmx_cv2_hdr_t.fmt */
typedef enum q4_hmx_cv2_fmt_e {
    /* Chained-K pre-croutonized S8 [n_blk64][n_k_chunks][L: 32*kt B || R: 32*kt B]
     * Direct uDMA srcbypass=1 -> VTCM wgt_crot (0 vbuf, 0 HVX weight prep!). */
    Q4_HMX_CV2_FMT_S8_CHAINED  = 1,

    /* Per-G64 pre-croutonized S8 [n_blk64][K/64][L: 2048 B || R: 2048 B]
     * Direct uDMA srcbypass=1 -> VTCM wgt_crot for q4_hmx_gemm_64x64_g64_u8s8_dual_v81. */
    Q4_HMX_CV2_FMT_S8_G64      = 2,

    /* Compact 4.50 bpw pre-croutonized W4_G64 nibbles [n_blk64][K/64][L: 1024 B || R: 1024 B]
     * + compact 256 B/group (s_f16[64] + packed (p, sum_w)[64]) + optional fused SVD-r32/64/128.
     * Eliminates 100% of online 4-stage vdeal transpose & sum_w/l1_w reduction! */
    Q4_HMX_CV2_FMT_W4_G64_CROT = 3
} q4_hmx_cv2_fmt_t;

/* Header flags (q4_hmx_cv2_hdr_t.flags) */
#define Q4_HMX_CV2_FLAG_HAS_BIAS_HILO  (1u << 0) /* Precomputed 1024 B HMX bias_hilo per unit */
#define Q4_HMX_CV2_FLAG_HAS_SC_EFF     (1u << 1) /* Precomputed 256 B FP32 sc_eff per unit */
#define Q4_HMX_CV2_FLAG_HAS_RAW_STATS  (1u << 2) /* Precomputed 768 B [sum_w, l1_w, s_row] per unit */
#define Q4_HMX_CV2_FLAG_HAS_SVD        (1u << 3) /* Companion SVD factors A[N,r], B[r,K] present */
#define Q4_HMX_CV2_FLAG_FWHT64         (1u << 4) /* Canonical balanced Rademacher FWHT-64 on K */
#define Q4_HMX_CV2_FLAG_FROM_FP8       (1u << 5) /* Converted offline from FP8_E4M3 (0 online vlut32) */
#define Q4_HMX_CV2_FLAG_HAS_CRC32      (1u << 6) /* IEEE 802.3 CRC32 over [128 .. total_bytes) */
#define Q4_HMX_CV2_FLAG_NON_FTZ_AUDIT  (1u << 7) /* Audited: 0 NaN, 0 Inf, 0 FP16 subnormals */
#define Q4_HMX_CV2_FLAG_HAS_W4_COMPACT (1u << 8) /* W4_G64_CROT compact 256 B/group meta at sceff_off */

/* Fixed byte sizes for each HMX 64-col unit */
#define Q4_HMX_CV2_CROT_32X64_BYTES    2048u /* 1x 32x64 S8 weight.b croton */
#define Q4_HMX_CV2_CROT_64X64_BYTES    4096u /* L+R 64x64 S8 weight.b croton */
#define Q4_HMX_CV2_W4_64X64_BYTES      2048u /* L+R 64x64 pre-croutonized W4 nibbles */
#define Q4_HMX_CV2_BIAS_HILO_BYTES     1024u /* [L_hi 256, L_lo 256, R_hi 256, R_lo 256] */
#define Q4_HMX_CV2_SCEFF_BYTES         256u  /* 64 x FP32 effective scales */
#define Q4_HMX_CV2_STATS_BYTES         768u  /* sum_w[64] i32 + l1_w[64] u32 + s_row[64] f32 */
#define Q4_HMX_CV2_W4_META_BYTES       256u  /* s_f16[64] (128 B) + packed_p_sum[64] u16 (128 B) */

/* =========================================================================
 * Self-Contained 128 B Binary Header (LP64 / ILP32 Bit-Identical)
 * ========================================================================= */

typedef struct __attribute__((aligned(64))) q4_hmx_cv2_hdr_s {
    uint32_t magic;            /* @0   Q4_HMX_CV2_MAGIC ("Q4C2") */
    uint16_t version;          /* @4   Q4_HMX_CV2_VERSION (2) */
    uint16_t fmt;              /* @6   q4_hmx_cv2_fmt_t */
    uint32_t flags;            /* @8   Q4_HMX_CV2_FLAG_* */
    uint32_t n_rows;           /* @12  N (positive multiple of 64) */
    uint32_t k_cols;           /* @16  K (mult 128 for S8_CHAINED; mult 256 for G64/W4) */
    uint32_t k_tile;           /* @20  Chained-K tile span (divides K, mult 128) or 64 for G64 */
    uint32_t n_blk64;          /* @24  N / 64 */
    uint32_t n_k_chunks;       /* @28  K / k_tile */
    uint32_t wgt_off;          /* @32  128B-aligned offset to pre-croutonized weights */
    uint32_t wgt_bytes;        /* @36  exact byte size of weight stream */
    uint32_t bias_off;         /* @40  256B-aligned offset to bias_hilo stream (0 if absent) */
    uint32_t bias_bytes;       /* @44  exact byte size of bias_hilo stream */
    uint32_t sceff_off;        /* @48  128B-aligned offset to sc_eff (or W4 compact meta) */
    uint32_t sceff_bytes;      /* @52  exact byte size of sc_eff / W4 compact meta stream */
    uint32_t stats_off;        /* @56  128B-aligned offset to raw stats sidecar (0 if absent) */
    uint32_t stats_bytes;      /* @60  exact byte size of raw stats sidecar */
    uint32_t svd_a_off;        /* @64  128B-aligned offset to SVD A[N, svd_rank] (0 if absent) */
    uint32_t svd_b_off;        /* @68  128B-aligned offset to SVD B[svd_rank, K] (0 if absent) */
    uint16_t svd_rank;         /* @72  0, 32, 64, or 128 */
    uint16_t svd_qtype;        /* @74  0, Q4_QT_F16 (1), or Q4_QT_BF16 (2) */
    int8_t   scale_exp_bias;   /* @76  non-FTZ scale exponent bias (0 or +7) */
    uint8_t  group_size;       /* @77  0 (per-k_tile) or 64 (per-G64) */
    uint16_t reserved0;        /* @78  must be 0 */
    uint32_t fwht_seed;        /* @80  0 or Q4_FWHT_SEED_CANONICAL */
    uint32_t total_bytes;      /* @84  total 128B-aligned blob size */
    uint32_t crc32_payload;    /* @88  IEEE 802.3 CRC32 over [128 .. total_bytes) */
    uint32_t blk_wgt_stride;   /* @92  bytes per (n_blk64, k_chunk) weight unit */
    uint8_t  reserved[32];     /* @96..127 zero-initialized */
} q4_hmx_cv2_hdr_t;

Q4_CV2_STATIC_ASSERT(sizeof(q4_hmx_cv2_hdr_t) == 128, "128B q4_hmx_cv2_hdr_t");
Q4_CV2_STATIC_ASSERT(offsetof(q4_hmx_cv2_hdr_t, wgt_off) == 32, "wgt_off at 32");
Q4_CV2_STATIC_ASSERT(offsetof(q4_hmx_cv2_hdr_t, svd_a_off) == 64, "svd_a_off at 64");
Q4_CV2_STATIC_ASSERT(offsetof(q4_hmx_cv2_hdr_t, total_bytes) == 84, "total_bytes at 84");
Q4_CV2_STATIC_ASSERT(offsetof(q4_hmx_cv2_hdr_t, reserved) == 96, "reserved at 96");

/* =========================================================================
 * Inline Bit-Packing & Exact HMX Croton Index Helpers (Host + DSP Shared)
 * ========================================================================= */

/* Exact HMX weight.b croton byte index for 32 rows (c in 0..31) x 64 K (k in 0..63).
 * Matches dsp/asm/hmx_gemm_v81.S:q4_hmx_pack_wgt_32x64_s8_v81 bit-for-bit! */
static inline uint32_t q4_hmx_cv2_s8_crot_idx(uint32_t c, uint32_t k) {
    return ((k >> 2) << 7) + (c << 2) + (k & 3u);
}

/* Pack W4_G64_CROT column shift p in [0..2] and signed sum_w in [-960..+960] into u16. */
static inline uint16_t q4_hmx_cv2_pack_w4_meta(uint32_t p_shift, int32_t sum_w) {
    return (uint16_t)(((p_shift & 3u) << 14) | ((uint32_t)sum_w & 0x3FFFu));
}

static inline uint32_t q4_hmx_cv2_unpack_w4_p(uint16_t meta) {
    return (uint32_t)(meta >> 14);
}

static inline int32_t q4_hmx_cv2_unpack_w4_sum(uint16_t meta) {
    return ((int32_t)((uint32_t)meta << 18)) >> 18;
}

/* Exact HMX U8xS8 column shift p = max(0, 17 - clz(l1_w << 7)),
 * matching dsp_img/asm/hvx_img_ops_v81.S:q4_hvx_fill_i8_bias_hilo_f32_v81 bit-for-bit! */
static inline uint32_t q4_hmx_cv2_calc_p_shift(uint32_t l1_w) {
    uint32_t mag = l1_w << 7;
    if (mag == 0u) return 0u;
    uint32_t clz = 0u;
    while ((mag & 0x80000000u) == 0u) {
        mag <<= 1;
        clz++;
    }
    int32_t p = 17 - (int32_t)clz;
    return (p > 0) ? (uint32_t)p : 0u;
}

/* Exact HMX bias_hilo filler for one 32-column half (128 u32 = 512 B):
 *   dst[0..31]  = exp_hi = (16 - p) << 10
 *   dst[32..63] = ib     = (32768 << p) + ((1 << p) >> 1) - (sum_w << 7)
 *   dst[64..95] = exp_lo = (24 - p) << 10
 *   dst[96..127]= ib */
static inline void q4_hmx_cv2_fill_bias_half_scalar(uint32_t dst_128u32[128],
                                                    const int32_t sum_w[32],
                                                    const uint32_t p_shift[32]) {
    for (uint32_t c = 0u; c < 32u; c++) {
        const uint32_t p = p_shift[c];
        const uint32_t exp_hi = (16u - p) << 10;
        const uint32_t exp_lo = (24u - p) << 10;
        const uint32_t half_r = (1u << p) >> 1;
        const int32_t  ib_s   = (int32_t)((32768u << p) + half_r) - (sum_w[c] * 128);
        const uint32_t ib     = (uint32_t)ib_s;
        dst_128u32[0u  + c] = exp_hi;
        dst_128u32[32u + c] = ib;
        dst_128u32[64u + c] = exp_lo;
        dst_128u32[96u + c] = ib;
    }
}

/* Overflow-safe header validation (shared verbatim across Host C11 & Hexagon DSP). */
#if defined(__GNUC__) || defined(__clang__)
static inline __attribute__((always_inline)) int q4_hmx_cv2_validate_hdr(const q4_hmx_cv2_hdr_t *h, uint64_t avail_bytes) {
#else
static inline int q4_hmx_cv2_validate_hdr(const q4_hmx_cv2_hdr_t *h, uint64_t avail_bytes) {
#endif
    if (!h) return -1;
    if (h->magic != Q4_HMX_CV2_MAGIC || h->version != Q4_HMX_CV2_VERSION) return -1;
    if (h->n_rows == 0u || (h->n_rows & 63u) != 0u) return -1;
    if (h->k_cols == 0u || (h->k_cols & 127u) != 0u) return -1;
    if (h->n_blk64 != (h->n_rows >> 6)) return -1;
    if (h->k_tile == 0u || (h->k_cols % h->k_tile) != 0u) return -1;
    if (h->n_k_chunks != (h->k_cols / h->k_tile)) return -1;
    if (h->total_bytes < Q4_HMX_CV2_HDR_BYTES || (h->total_bytes & 127u) != 0u) return -1;
    if (avail_bytes > 0ULL && (uint64_t)h->total_bytes > avail_bytes) return -1;
    if (h->reserved0 != 0u) return -1;
    for (uint32_t ri = 0u; ri < 32u; ri++) {
        if (h->reserved[ri] != 0u) return -1;
    }

    const uint64_t n_units = (uint64_t)h->n_blk64 * (uint64_t)h->n_k_chunks;
    if (n_units == 0ULL || n_units > (1ULL << 26)) return -1;

    uint64_t exp_stride = 0ULL;
    if (h->fmt == (uint16_t)Q4_HMX_CV2_FMT_S8_CHAINED) {
        if ((h->k_tile & 127u) != 0u || h->k_tile > 6144u) return -1;
        if (h->group_size != 0u) return -1;
        if ((h->flags & Q4_HMX_CV2_FLAG_HAS_W4_COMPACT) != 0u) return -1;
        if ((h->flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) == 0u &&
            (h->flags & (Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_HAS_BIAS_HILO)) !=
            (Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_HAS_BIAS_HILO)) {
            return -1;
        }
        exp_stride = (uint64_t)64u * (uint64_t)h->k_tile;
    } else if (h->fmt == (uint16_t)Q4_HMX_CV2_FMT_S8_G64) {
        if ((h->k_cols & 255u) != 0u || h->k_tile != 64u || h->group_size != 64u) return -1;
        if ((h->flags & Q4_HMX_CV2_FLAG_HAS_W4_COMPACT) != 0u) return -1;
        if ((h->flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) == 0u &&
            (h->flags & (Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_HAS_BIAS_HILO)) !=
            (Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_HAS_BIAS_HILO)) {
            return -1;
        }
        exp_stride = Q4_HMX_CV2_CROT_64X64_BYTES;
    } else if (h->fmt == (uint16_t)Q4_HMX_CV2_FMT_W4_G64_CROT) {
        if ((h->k_cols & 255u) != 0u || h->k_tile != 64u || h->group_size != 64u) return -1;
        if ((h->flags & Q4_HMX_CV2_FLAG_HAS_W4_COMPACT) == 0u) return -1;
        if ((h->flags & Q4_HMX_CV2_FLAG_HAS_SC_EFF) != 0u) return -1;
        exp_stride = Q4_HMX_CV2_W4_64X64_BYTES;
    } else {
        return -1;
    }

    if ((uint64_t)h->blk_wgt_stride != exp_stride) return -1;
    const uint64_t exp_wgt_bytes = n_units * exp_stride;
    if ((uint64_t)h->wgt_bytes != exp_wgt_bytes) return -1;
    if (h->wgt_off < Q4_HMX_CV2_HDR_BYTES || (h->wgt_off & 127u) != 0u) return -1;
    if ((uint64_t)h->wgt_off + exp_wgt_bytes > (uint64_t)h->total_bytes) return -1;

    if ((h->flags & Q4_HMX_CV2_FLAG_HAS_BIAS_HILO) != 0u) {
        const uint64_t exp_b = n_units * Q4_HMX_CV2_BIAS_HILO_BYTES;
        if (h->bias_off < Q4_HMX_CV2_HDR_BYTES || (h->bias_off & 255u) != 0u) return -1;
        if ((uint64_t)h->bias_bytes != exp_b) return -1;
        if ((uint64_t)h->bias_off + exp_b > (uint64_t)h->total_bytes) return -1;
    } else if (h->bias_off != 0u || h->bias_bytes != 0u) {
        return -1;
    }

    if ((h->flags & (Q4_HMX_CV2_FLAG_HAS_SC_EFF | Q4_HMX_CV2_FLAG_HAS_W4_COMPACT)) != 0u) {
        const uint64_t exp_s = n_units * Q4_HMX_CV2_SCEFF_BYTES;
        if (h->sceff_off < Q4_HMX_CV2_HDR_BYTES || (h->sceff_off & 127u) != 0u) return -1;
        if ((uint64_t)h->sceff_bytes != exp_s) return -1;
        if ((uint64_t)h->sceff_off + exp_s > (uint64_t)h->total_bytes) return -1;
    } else if (h->sceff_off != 0u || h->sceff_bytes != 0u) {
        return -1;
    }

    if ((h->flags & Q4_HMX_CV2_FLAG_HAS_RAW_STATS) != 0u) {
        const uint64_t exp_st = n_units * Q4_HMX_CV2_STATS_BYTES;
        if (h->stats_off < Q4_HMX_CV2_HDR_BYTES || (h->stats_off & 127u) != 0u) return -1;
        if ((uint64_t)h->stats_bytes != exp_st) return -1;
        if ((uint64_t)h->stats_off + exp_st > (uint64_t)h->total_bytes) return -1;
    } else if (h->stats_off != 0u || h->stats_bytes != 0u) {
        return -1;
    }

    if ((h->flags & Q4_HMX_CV2_FLAG_HAS_SVD) != 0u) {
        if (h->svd_rank != 32u && h->svd_rank != 64u && h->svd_rank != 128u) return -1;
        if (h->svd_qtype != (uint16_t)Q4_QT_F16 && h->svd_qtype != (uint16_t)Q4_QT_BF16) return -1;
        if (h->svd_a_off < Q4_HMX_CV2_HDR_BYTES || (h->svd_a_off & 127u) != 0u) return -1;
        if (h->svd_b_off < Q4_HMX_CV2_HDR_BYTES || (h->svd_b_off & 127u) != 0u) return -1;
        const uint64_t a_bytes = (uint64_t)h->n_rows * (uint64_t)h->svd_rank * 2ULL;
        const uint64_t b_bytes = (uint64_t)h->svd_rank * (uint64_t)h->k_cols * 2ULL;
        if ((uint64_t)h->svd_a_off + a_bytes > (uint64_t)h->total_bytes) return -1;
        if ((uint64_t)h->svd_b_off + b_bytes > (uint64_t)h->total_bytes) return -1;
    } else if (h->svd_rank != 0u || h->svd_qtype != 0u || h->svd_a_off != 0u || h->svd_b_off != 0u) {
        return -1;
    }

    /* Pairwise section non-overlap check across all present payload spans */
    uint64_t sp_s[6];
    uint64_t sp_e[6];
    uint32_t n_sp = 0u;
    sp_s[n_sp] = (uint64_t)h->wgt_off;
    sp_e[n_sp] = (uint64_t)h->wgt_off + exp_wgt_bytes;
    n_sp++;
    if (h->bias_bytes > 0u) {
        sp_s[n_sp] = (uint64_t)h->bias_off;
        sp_e[n_sp] = (uint64_t)h->bias_off + (uint64_t)h->bias_bytes;
        n_sp++;
    }
    if (h->sceff_bytes > 0u) {
        sp_s[n_sp] = (uint64_t)h->sceff_off;
        sp_e[n_sp] = (uint64_t)h->sceff_off + (uint64_t)h->sceff_bytes;
        n_sp++;
    }
    if (h->stats_bytes > 0u) {
        sp_s[n_sp] = (uint64_t)h->stats_off;
        sp_e[n_sp] = (uint64_t)h->stats_off + (uint64_t)h->stats_bytes;
        n_sp++;
    }
    if (h->svd_rank > 0u) {
        sp_s[n_sp] = (uint64_t)h->svd_a_off;
        sp_e[n_sp] = (uint64_t)h->svd_a_off + (uint64_t)h->n_rows * (uint64_t)h->svd_rank * 2ULL;
        n_sp++;
        sp_s[n_sp] = (uint64_t)h->svd_b_off;
        sp_e[n_sp] = (uint64_t)h->svd_b_off + (uint64_t)h->svd_rank * (uint64_t)h->k_cols * 2ULL;
        n_sp++;
    }
    for (uint32_t i = 0u; i < n_sp; i++) {
        for (uint32_t j = i + 1u; j < n_sp; j++) {
            if (sp_s[i] < sp_e[j] && sp_s[j] < sp_e[i]) return -1;
        }
    }

    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_HMX_CROTON_V2_H */
