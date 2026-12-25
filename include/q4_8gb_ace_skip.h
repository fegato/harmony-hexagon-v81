/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_8gb_ace_skip.h - Harmony V7 8 GB Cold-Miss-Only ACE + Watch-Your-Norms
 *                     Eq. 4 (`token_alpha`) UFS Accelerator
 *
 * Clean, zero-allocation hot-path ISO C11 module implementing:
 *   1. Exact 20 KiB (40 layers x 256 experts x 2 B FP16/UQ16) Global
 *      Significance Prior (GSP) container (`Q4AC` v1: 256 B header + 20,480 B
 *      payload = 20,736 B total) with fail-closed IEEE 802.3 CRC32, shape,
 *      version, and NaN/Inf/negative validation.
 *   2. Strictly COLD-MISS-ONLY adaptive tail skipping (ACE, arXiv:2609.05228):
 *        - Ranks 0..3 (top-4 routed experts) are ALWAYS kept.
 *        - Any RAM-resident hot expert (`is_cached == true`) is ALWAYS kept
 *          (0% skip / exact 0-ULP invariance on 16 GB or on cache hits).
 *        - High-entropy router distributions (`H(p) > entropy_guard_thresh`),
 *          low top-4 cumulative mass (`< top4_mass_guard_min`), and
 *          Arabic-protected tokens automatically tighten or disable skipping.
 *        - Only uncached rank 4..7 cold UFS misses whose calibrated
 *          contribution score `router_weight * gsp[layer][expert]` falls below
 *          the per-layer threshold (while preserving `kept_mass >= min_kept_mass`
 *          and `n_skipped <= max_skips_per_layer`) are skipped.
 *   3. Exact Watch-Your-Norms Eq. 4 `token_alpha` (arXiv:2612.13386, matching
 *      dsp/moe_fused.c:3854-3982 1:1):
 *        alpha = sum_{i in kept} p_i / max(sum_{j in top_k} p_j, 1e-8)
 *        w_cal[i] = p_i * (r_scale / max(sum_{j in top_k} p_j, 1e-8))
 *      Applied strictly to routed experts only (shared expert untouched!),
 *      preventing renormalization residual norm overshoot on multilingual /
 *      Arabic tokens while preserving exact identity when n_skipped == 0.
 *   4. Lock-free C11 atomic telemetry counters (`total_evals`, `ram_hits`,
 *      `cold_kept`, `cold_skipped`, `ufs_bytes_saved`,
 *      `entropy_guard_overrides`).
 *
 * Endianness: little-endian. Binary-identical across LP64 ARM64 and ILP32 DSP.
 */
#ifndef Q4_8GB_ACE_SKIP_H
#define Q4_8GB_ACE_SKIP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <atomic>
#define Q4_ACE_ATOMIC_U64 std::atomic<uint64_t>
#define Q4_ACE_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
extern "C" {
#else
#include <stdatomic.h>
#define Q4_ACE_ATOMIC_U64 _Atomic uint64_t
#define Q4_ACE_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

/* =========================================================================
 * 1. Q4AC v1 Binary Container Constants & Geometry
 * ========================================================================= */

#define Q4_MAGIC_ACE                      0x43413451u /* "Q4AC" little-endian */
#define Q4_ACE_VERSION_V1                 0x00010000u /* v1.0 */
#define Q4_ACE_HEADER_BYTES               256u        /* 2 x 128 B HVX alignment */

#define Q4_ACE_NUM_LAYERS                 40u         /* Canonical Qwen4-35B-A3B trunk */
#define Q4_ACE_NUM_EXPERTS                256u        /* Canonical 256 routed experts */
#define Q4_ACE_GSP_ENTRIES                (Q4_ACE_NUM_LAYERS * Q4_ACE_NUM_EXPERTS) /* 10,240 */
#define Q4_ACE_GSP_PAYLOAD_BYTES          (Q4_ACE_GSP_ENTRIES * 2u)                /* 20,480 B = 20 KiB */
#define Q4_ACE_FILE_BYTES                 (Q4_ACE_HEADER_BYTES + Q4_ACE_GSP_PAYLOAD_BYTES) /* 20,736 B */

/* Header flags */
#define Q4_ACE_FLAG_HAS_CRC32             (1u << 0)
#define Q4_ACE_FLAG_HAS_LAYER_THRESH      (1u << 1)
#define Q4_ACE_FLAG_GSP_FP16              (1u << 2)
#define Q4_ACE_FLAG_GSP_UQ16              (1u << 3)
#define Q4_ACE_KNOWN_FLAGS                (Q4_ACE_FLAG_HAS_CRC32 |        \
                                           Q4_ACE_FLAG_HAS_LAYER_THRESH | \
                                           Q4_ACE_FLAG_GSP_FP16 |         \
                                           Q4_ACE_FLAG_GSP_UQ16)

/* GSP scalar encoding IDs */
#define Q4_ACE_ENC_FP16                   1u /* IEEE-754 binary16 (non-negative finite) */
#define Q4_ACE_ENC_UQ16                   2u /* Unsigned Q16 scaled by gsp_q16_scale / 65535.0f */

/* =========================================================================
 * 2. Cold-Miss-Only ACE & Watch-Your-Norms Eq. 4 Constants
 * ========================================================================= */

#define Q4_ACE_MAX_TOP_K                  16u         /* Matches Q4_MOE_MAX_TOP_K */
#define Q4_ACE_DEFAULT_TOP_K              8u          /* Canonical Qwen4 top-8 */
#define Q4_ACE_PROTECTED_TOP_R            4u          /* Hard floor: ranks 0..3 ALWAYS kept */
#define Q4_ACE_DEFAULT_MAX_SKIPS          3u          /* Hard default cap: k_eff >= 5 / 8 */
#define Q4_ACE_MAX_ALLOWED_SKIPS          4u          /* Upper bound (ranks 4..7 only) */

/* Exact dsp/moe_fused.c:3975 Watch Your Norms Eq. 4 denominator floor */
#define Q4_ACE_EQ4_DENOM_FLOOR            1.0e-8f

/* Canonical V7 fq1p5 cold expert byte size (592 KiB = 606,208 B) */
#define Q4_ACE_DEFAULT_COLD_EXPERT_BYTES  (592u * 1024u)

/* Default Arabic-safe entropy, top-4 mass, and Eq. 4 kept-mass guardrails */
#define Q4_ACE_DEFAULT_SCORE_THRESH       0.065f      /* Default calibrated w_i * gsp[l][e] cutoff */
#define Q4_ACE_DEFAULT_ENTROPY_GUARD_NATS 1.98f       /* ~0.952 * ln(8): disables skip on flat/uncertain */
#define Q4_ACE_DEFAULT_ENTROPY_TIGHT_NATS 1.88f       /* ~0.904 * ln(8): linear threshold tightening band */
#define Q4_ACE_DEFAULT_TOP4_MASS_MIN      0.65f       /* Cumulative top-4 mass floor (V7_AUDIT_03) */
#define Q4_ACE_DEFAULT_MIN_KEPT_MASS      0.85f       /* Minimum Eq. 4 token_alpha mass retained */
#define Q4_ACE_DEFAULT_TARGET_COLD_SKIP   0.35f       /* Target 35% cold-miss UFS reduction */
#define Q4_ACE_DEFAULT_ARABIC_ENT_SCALE   0.90f       /* Soft-mode entropy tightening multiplier */

/* Per-token protection flags */
#define Q4_ACE_TOK_FLAG_NONE              0u
#define Q4_ACE_TOK_FLAG_ARABIC_PROTECT    (1u << 0)   /* Arabic / low-resource script token */
#define Q4_ACE_TOK_FLAG_NO_SKIP           (1u << 1)   /* Force 0 skips (exact full top-k) */

/* Status codes (aligned with include/q4_ipc.h q4_status_t) */
#define Q4_ACE_OK                         0
#define Q4_ACE_ERR_INVALID_ARG           (-1)
#define Q4_ACE_ERR_NOT_INIT              (-2)
#define Q4_ACE_ERR_BAD_MAGIC             (-3)
#define Q4_ACE_ERR_IO                    (-8)
#define Q4_ACE_ERR_INTERNAL              (-12)

/* =========================================================================
 * 3. On-Disk Q4AC v1 Header (256 Bytes Exact)
 * ========================================================================= */

typedef struct q4_ace_file_hdr {
    uint32_t magic;                  /* @0   Q4_MAGIC_ACE ("Q4AC") */
    uint32_t version;                /* @4   Q4_ACE_VERSION_V1 (0x00010000) */
    uint32_t header_bytes;           /* @8   256 */
    uint32_t flags;                  /* @12  Q4_ACE_FLAG_* */
    uint16_t n_layers;               /* @16  40 */
    uint16_t n_experts;              /* @18  256 */
    uint16_t gsp_encoding;           /* @20  Q4_ACE_ENC_FP16 (1) or Q4_ACE_ENC_UQ16 (2) */
    uint8_t  protected_top_r;        /* @22  4..8 (ranks 0..protected_top_r-1 never skipped) */
    uint8_t  max_skips_per_layer;    /* @23  0..4 (cap on cold misses skipped per token-layer) */
    uint32_t header_crc32;           /* @24  IEEE 802.3 CRC32 over header with bytes [24..27]=0 */
    uint32_t payload_crc32;          /* @28  IEEE 802.3 CRC32 over 20,480 B GSP payload */
    uint32_t payload_bytes;          /* @32  20,480 (40 * 256 * 2) */
    float    default_score_thresh;   /* @36  Global fallback threshold for w_i * gsp[l][e] */
    float    entropy_guard_thresh;   /* @40  Shannon entropy ceiling in nats */
    float    min_kept_mass_ratio;    /* @44  Minimum Eq. 4 token_alpha floor [0.5 .. 1.0] */
    float    target_cold_skip_frac;  /* @48  Calibration target fraction [0.0 .. 0.5] */
    float    gsp_q16_scale;          /* @52  Scale for UQ16 encoding (1.0f for FP16) */
    float    top4_mass_guard_min;    /* @56  Cumulative top-4 mass guard [0.0 .. 1.0] */
    uint32_t reserved0[9];           /* @60  Zero-reserved (36 B -> offset 96) */
    float    layer_thresh[Q4_ACE_NUM_LAYERS]; /* @96 Per-layer calibrated thresholds (160 B) */
} q4_ace_file_hdr_t;

Q4_ACE_STATIC_ASSERT(sizeof(q4_ace_file_hdr_t) == Q4_ACE_HEADER_BYTES,
                     "q4_ace_file_hdr_t must be exactly 256 bytes");
Q4_ACE_STATIC_ASSERT(Q4_ACE_GSP_PAYLOAD_BYTES == 20480u,
                     "Q4AC GSP payload must be exactly 20 KiB (20,480 bytes)");

/* =========================================================================
 * 4. Runtime Configuration, Telemetry, Decision & Context Structs
 * ========================================================================= */

typedef enum q4_ace_guard_reason {
    Q4_ACE_GUARD_NONE              = 0,
    Q4_ACE_GUARD_DISABLED          = 1,
    Q4_ACE_GUARD_RAM_RESIDENT      = 2,
    Q4_ACE_GUARD_ALL_CACHED        = 3,
    Q4_ACE_GUARD_HIGH_ENTROPY      = 4,
    Q4_ACE_GUARD_ENTROPY_TIGHTENED = 5,
    Q4_ACE_GUARD_LOW_TOP4_MASS     = 6,
    Q4_ACE_GUARD_ARABIC_PROTECTED  = 7,
    Q4_ACE_GUARD_INVALID_PROBS     = 8
} q4_ace_guard_reason_t;

typedef struct q4_ace_cfg {
    bool     enabled;                  /* Master enable switch */
    bool     ram_resident_mode;        /* True on 16 GB full-resident -> 0% skip invariant */
    bool     arabic_hard_disable;      /* True: Q4_ACE_TOK_FLAG_ARABIC_PROTECT forces 0 skips */
    uint8_t  protected_top_r;          /* Ranks 0..protected_top_r-1 ALWAYS kept (>= 4) */
    uint8_t  max_skips_per_layer;      /* Max cold misses skipped per token-layer (0..4) */
    uint32_t default_cold_expert_bytes;/* Default cold expert UFS size when expert_bytes==NULL */
    float    default_score_thresh;     /* Fallback threshold when layer_thresh is not set */
    float    entropy_guard_thresh;     /* H(p) > thresh disables skipping completely (nats) */
    float    entropy_tighten_nats;     /* H(p) in (tighten, guard] linearly tightens threshold */
    float    top4_mass_guard_min;      /* sum(p[0..3])/sum(p) < min disables skipping */
    float    min_kept_mass_ratio;      /* Minimum Eq. 4 token_alpha retained [0.5 .. 1.0] */
    float    arabic_entropy_scale;     /* Soft-mode entropy multiplier when !arabic_hard_disable */
} q4_ace_cfg_t;

typedef struct q4_ace_stats {
    uint64_t total_evals;               /* Total token-layer evaluations */
    uint64_t ram_hits;                  /* Total RAM-resident routed experts (100% kept) */
    uint64_t cold_kept;                 /* Total uncached cold-miss experts kept */
    uint64_t cold_skipped;              /* Total uncached cold-miss experts skipped */
    uint64_t ufs_bytes_saved;           /* Total UFS bytes eliminated by cold-miss skipping */
    uint64_t total_cold_bytes_seen;     /* Total UFS bytes across all cold misses (kept+skipped) */
    uint64_t entropy_guard_overrides;   /* Evals tightened or disabled by entropy/mass/Arabic guard */
    uint64_t top4_mass_guard_overrides; /* Subset disabled specifically by low top-4 mass */
    uint64_t arabic_guard_overrides;    /* Subset protected by Arabic / NO_SKIP token flags */
} q4_ace_stats_t;

typedef struct q4_ace_decision {
    uint32_t keep_mask;                          /* Bit i == 1 iff input slot i is KEPT */
    uint32_t skip_mask;                          /* Bit i == 1 iff input slot i is SKIPPED */
    uint32_t n_kept;                             /* Popcount(keep_mask) */
    uint32_t n_skipped;                          /* Popcount(skip_mask); ALWAYS <= max_skips */
    uint32_t n_ram_hits;                         /* Count of input slots with is_cached == true */
    uint32_t n_cold_kept;                        /* Count of uncached input slots kept */
    uint64_t ufs_bytes_saved;                    /* Sum of skipped cold expert byte sizes */
    uint32_t guard_reason;                       /* q4_ace_guard_reason_t */
    float    token_alpha;                        /* Exact Eq. 4 sum_{kept} p_i / max(sum_all, 1e-8) */
    float    router_entropy_nats;                /* Shannon entropy H(q) in nats */
    float    router_entropy_norm;                /* Normalized entropy H(q) / ln(top_k) in [0, 1] */
    float    top4_mass_ratio;                    /* Cumulative probability mass in top-4 ranks */
    float    effective_thresh;                   /* Effective score threshold used on this eval */
    float    l2_norm_ratio;                      /* sqrt(sum_{kept} w^2 / sum_{all} w^2) diagnostic */
    float    calibrated_weights[Q4_ACE_MAX_TOP_K]; /* Aligned with caller input slots (0 if skipped) */
    uint16_t kept_expert_ids[Q4_ACE_MAX_TOP_K];  /* Compacted kept expert IDs (rank descending) */
    float    kept_weights[Q4_ACE_MAX_TOP_K];     /* Compacted Eq. 4 calibrated weights */
} q4_ace_decision_t;

typedef struct q4_ace_ctx {
    bool             initialized;
    uint16_t         n_layers;
    uint16_t         n_experts;
    uint16_t         gsp_encoding;               /* Q4_ACE_ENC_FP16 or Q4_ACE_ENC_UQ16 */
    bool             has_layer_thresh;
    float            gsp_q16_scale;
    float            target_cold_skip_frac;
    q4_ace_cfg_t     cfg;
    float            layer_thresh[Q4_ACE_NUM_LAYERS];
    /* Exact 20 KiB compact GSP table (40 * 256 * 2 B) kept in FP16/UQ16 */
    uint16_t         gsp_raw[Q4_ACE_NUM_LAYERS][Q4_ACE_NUM_EXPERTS];

    /* Lock-free thread-safe telemetry counters */
    Q4_ACE_ATOMIC_U64 st_total_evals;
    Q4_ACE_ATOMIC_U64 st_ram_hits;
    Q4_ACE_ATOMIC_U64 st_cold_kept;
    Q4_ACE_ATOMIC_U64 st_cold_skipped;
    Q4_ACE_ATOMIC_U64 st_ufs_bytes_saved;
    Q4_ACE_ATOMIC_U64 st_total_cold_bytes_seen;
    Q4_ACE_ATOMIC_U64 st_entropy_guard_overrides;
    Q4_ACE_ATOMIC_U64 st_top4_mass_guard_overrides;
    Q4_ACE_ATOMIC_U64 st_arabic_guard_overrides;
} q4_ace_ctx_t;

/* =========================================================================
 * 5. Public C11 API
 * ========================================================================= */

/* Standard IEEE 802.3 CRC32 (matches Python zlib.crc32 byte-for-byte). */
uint32_t q4_ace_crc32_ieee(const uint8_t *data, size_t len);

/* Exact IEEE-754 binary32 <-> binary16 conversions (bit-exact RNE). */
uint16_t q4_ace_f32_to_fp16(float x);
float    q4_ace_fp16_to_f32(uint16_t h);

/* Populate Arabic-safe 8 GB defaults. */
void     q4_ace_cfg_default(q4_ace_cfg_t *cfg);

/* Initialize context with uniform 1.0 GSP table (no external file needed). */
int      q4_ace_ctx_init_uniform(q4_ace_ctx_t *ctx, const q4_ace_cfg_t *cfg);

/* Fail-closed parse of a 20,736-byte Q4AC v1 buffer (256 B hdr + 20 KiB GSP).
 * If cfg_override == NULL, runtime thresholds/guards are loaded from the header. */
int      q4_ace_ctx_load_buf(q4_ace_ctx_t *ctx,
                             const uint8_t *buf, size_t len,
                             const q4_ace_cfg_t *cfg_override);

/* Bounded fail-closed load of a Q4AC v1 file from disk. */
int      q4_ace_ctx_load_file(q4_ace_ctx_t *ctx,
                              const char *path,
                              const q4_ace_cfg_t *cfg_override);

/* Serialize initialized context to a canonical 20,736-byte Q4AC v1 buffer. */
int      q4_ace_ctx_serialize_buf(const q4_ace_ctx_t *ctx,
                                  uint8_t *out_buf, size_t out_cap);

/* Query / set GSP entry or per-layer threshold cleanly. */
float    q4_ace_get_gsp(const q4_ace_ctx_t *ctx,
                        uint32_t layer_id, uint32_t expert_id);
int      q4_ace_set_gsp_f32(q4_ace_ctx_t *ctx,
                            uint32_t layer_id, uint32_t expert_id,
                            float gsp_val);
int      q4_ace_set_layer_thresh(q4_ace_ctx_t *ctx,
                                 uint32_t layer_id, float thresh);

/*
 * Exact Watch-Your-Norms Eq. 4 (`token_alpha`, dsp/moe_fused.c:3854-3982):
 *   denom = max(sum_{j=0..top_k-1} router_probs[j], 1e-8f)
 *   w_cal[i] = (keep_mask & (1u << i)) ? router_probs[i] * (r_scale / denom) : 0.0f
 *   returns token_alpha = sum_{kept} router_probs[i] / denom (1.0f if all kept).
 * Note: applies ONLY to routed experts; never rescales the shared expert.
 */
float    q4_ace_apply_token_alpha(const float *router_probs,
                                  uint32_t top_k,
                                  uint32_t keep_mask,
                                  float r_scale,
                                  float *out_weights);

/*
 * Cold-Miss-Only ACE decision kernel + Eq. 4 token_alpha weight calibration.
 *
 * Guarantees (enforced unconditionally):
 *   1. Top-`protected_top_r` (always >= 4) highest-probability experts are
 *      NEVER skipped, even if uncached.
 *   2. Any RAM-resident expert (`is_cached[i] == true`) is NEVER skipped.
 *   3. High-entropy distributions (`H(p) > entropy_guard_thresh`), low top-4
 *      cumulative mass (`< top4_mass_guard_min`), and Arabic/NO_SKIP protected
 *      tokens automatically tighten or disable skipping.
 *   4. Only uncached rank 4..7 cold misses below effective threshold are
 *      skipped, bounded by `max_skips_per_layer` and `min_kept_mass_ratio`.
 *   5. `r_scale == 0.0f` defaults to `1.0f` (matching dsp/moe_fused.c:3856).
 *   6. `expert_bytes` may be NULL (uses `cfg.default_cold_expert_bytes`).
 */
int      q4_ace_select_cold_misses(q4_ace_ctx_t *ctx,
                                   uint32_t layer_id,
                                   const uint16_t *expert_ids,
                                   const float *router_probs,
                                   const bool *is_cached,
                                   const uint32_t *expert_bytes,
                                   uint32_t top_k,
                                   float r_scale,
                                   uint32_t token_flags,
                                   q4_ace_decision_t *out);

/* Read / reset live atomic telemetry counters. */
void     q4_ace_get_stats(const q4_ace_ctx_t *ctx, q4_ace_stats_t *out);
void     q4_ace_reset_stats(q4_ace_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* Q4_8GB_ACE_SKIP_H */
