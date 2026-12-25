/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_tokcache.h — Token-Selective Edge & Arabic-Typography-Protected
 *                     Residual Caching for Diffusion Transformers (Ming / FLUX.2)
 *
 * Motivation (SM8850 Gate 2A receipt):
 *   Whole-image First-Block Caching (FBCache) drifted gold-foil Arabic glyphs by
 *   up to 231/255 while leaving 96.7% of flat background pixels within <= 5/255.
 *   This module computes a per-patch spatial-gradient + intra-patch contrast +
 *   morphological halo + per-token Block-0 residual delta mask so:
 *     - 100% of text, Arabic glyph/diacritic, sharp-edge, halo, and drifting
 *       tokens ALWAYS execute exact full DiT compute (zero glyph drift),
 *     - ONLY demonstrably converged flat/background tokens reuse TaylorSeer-O1
 *       residuals, AND
 *     - Any dense-edge / non-finite / warmup / tail / unguarded-ref condition
 *       fails CLOSED to 100% exact full DiT compute.
 *
 * Strictly opt-in (`enabled = false` by default). Zero external dependencies.
 */

#ifndef Q4_IMG_TOKCACHE_H
#define Q4_IMG_TOKCACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Per-token execution action */
typedef enum q4_img_tokcache_action_e {
    Q4_IMG_TOKCACHE_COMPUTE = 0, /* Exact full DiT compute (edge/glyph/halo/drifting) */
    Q4_IMG_TOKCACHE_REUSE   = 1  /* Converged flat/background token -> TaylorSeer-O1 reuse */
} q4_img_tokcache_action_t;

/* Bitflags in per-patch edge_mask[hp * wp] */
#define Q4_IMG_TOKCACHE_EDGE_CORE (1u << 0) /* High spatial gradient or intra-patch contrast */
#define Q4_IMG_TOKCACHE_EDGE_HALO (1u << 1) /* Morphological safety halo around core/ROI */
#define Q4_IMG_TOKCACHE_EDGE_ROI  (1u << 2) /* Caller-pinned typography / HarfBuzz ROI */

/* Fail-closed decision codes */
typedef enum q4_img_tokcache_reason_e {
    Q4_IMG_TOKCACHE_REASON_OK_SELECTIVE      = 0,
    Q4_IMG_TOKCACHE_REASON_DISABLED          = 1,
    Q4_IMG_TOKCACHE_REASON_WARMUP            = 2,
    Q4_IMG_TOKCACHE_REASON_TAIL              = 3,
    Q4_IMG_TOKCACHE_REASON_MAX_CONSEC        = 4,
    Q4_IMG_TOKCACHE_REASON_NO_PREV_STATE     = 5,
    Q4_IMG_TOKCACHE_REASON_NONFINITE_INPUT   = 6,
    Q4_IMG_TOKCACHE_REASON_EDGE_RATIO_HIGH   = 7,
    Q4_IMG_TOKCACHE_REASON_LOW_CACHE_RATIO   = 8,
    Q4_IMG_TOKCACHE_REASON_REF_UNPROTECTED   = 9,
    Q4_IMG_TOKCACHE_REASON_BAD_ARGS          = 10
} q4_img_tokcache_reason_t;

typedef struct q4_img_tokcache_cfg {
    bool     enabled;                 /* Default false (strictly opt-in!) */
    uint32_t warmup_steps;            /* Full-compute prefix steps (default 4) */
    uint32_t tail_steps;              /* Full-compute final steps (default 2) */
    uint32_t max_consec_hits;         /* Max consecutive selective steps (default 1) */
    uint32_t halo_radius;             /* Chebyshev halo dilation in patches (0..2, default 1) */
    float    edge_grad_thresh;        /* Relative 8-neighbor patch gradient threshold (default 0.12) */
    float    subpatch_var_thresh;     /* Intra-patch 2x2 sub-pixel contrast threshold (default 0.08) */
    float    tok_rel_l1_thresh;       /* Per-token Block-0 delta rel_L1 threshold (default 0.08) */
    float    max_edge_ratio;          /* Fail closed if protected edge ratio > this (default 0.65) */
    float    min_cache_ratio;         /* Fail closed if cacheable bg ratio < this (default 0.15) */
    bool     allow_ref_edit_with_roi; /* Default false: F=2 ref edits stay full-compute unless opted in */
} q4_img_tokcache_cfg_t;

typedef struct q4_img_tokcache_plan {
    bool                     use_selective;
    q4_img_tokcache_reason_t reason;
    uint32_t                 n_img_tok;
    uint32_t                 n_active;
    uint32_t                 n_reuse;
    uint32_t                 n_edge_core;
    uint32_t                 n_edge_halo;
    uint32_t                 n_roi_protected;
    uint32_t                 n_drift_protected;
    float                    edge_ratio;
    float                    cache_ratio;
    float                    mean_reuse_rel_l1;
    float                    max_reuse_rel_l1;
} q4_img_tokcache_plan_t;

typedef struct q4_img_tokcache_state {
    uint32_t  hp;
    uint32_t  wp;
    uint32_t  n_img_tok;
    uint32_t  dim;
    uint32_t  last_full_step;
    uint32_t  consec_hits;
    uint32_t  hits_total;
    uint64_t  tokens_reused_total;
    uint64_t  tokens_computed_total;
    bool      prev_valid;
    bool      has_deriv;
    float    *prev_delta0;     /* [n_img_tok * dim] Block-0 delta from last full step */
    float    *cached_res1_29;  /* [n_img_tok * dim] Blocks 1..N-1 residual from last full step */
    float    *res1_29_deriv;   /* [n_img_tok * dim] 1st-order TaylorSeer-O1 residual derivative */
    uint8_t  *edge_mask;       /* [n_img_tok] bitmask of Q4_IMG_TOKCACHE_EDGE_* */
    uint8_t  *tok_action;      /* [n_img_tok] Q4_IMG_TOKCACHE_COMPUTE / REUSE */
    uint32_t *active_indices;  /* [n_img_tok] ascending active token indices [0..n_active-1] */
    uint32_t *reuse_indices;   /* [n_img_tok] ascending reuse token indices [0..n_reuse-1] */
    uint32_t  n_active;
    uint32_t  n_reuse;
} q4_img_tokcache_state_t;

void q4_img_tokcache_cfg_default(q4_img_tokcache_cfg_t *cfg);
int  q4_img_tokcache_state_init(q4_img_tokcache_state_t *st,
                                uint32_t hp,
                                uint32_t wp,
                                uint32_t dim);
void q4_img_tokcache_state_reset(q4_img_tokcache_state_t *st);
void q4_img_tokcache_state_free(q4_img_tokcache_state_t *st);

/* Build per-patch edge + intra-patch 2x2 contrast + halo protection mask from
 * [c_lat, h_lat, w_lat] latents (h_lat = 2*hp, w_lat = 2*wp).
 * Sets Q4_IMG_TOKCACHE_EDGE_CORE / HALO / ROI bits in out_edge_mask[hp * wp].
 * If or_into_existing is true, ORs newly detected bits into out_edge_mask. */
int q4_img_tokcache_build_edge_mask_latent(const float *latents_chw,
                                           uint32_t c_lat,
                                           uint32_t h_lat,
                                           uint32_t w_lat,
                                           const uint8_t *caller_roi_patch_mask,
                                           const q4_img_tokcache_cfg_t *cfg,
                                           bool or_into_existing,
                                           uint8_t *out_edge_mask,
                                           uint32_t *out_n_core,
                                           uint32_t *out_n_halo);

/* Build per-patch spatial-gradient + halo protection mask directly from [hp*wp, dim]
 * DiT token features (or RGB/RGBA patch tensors). */
int q4_img_tokcache_build_edge_mask_features(const float *feat_tok_d,
                                             uint32_t hp,
                                             uint32_t wp,
                                             uint32_t dim,
                                             const uint8_t *caller_roi_patch_mask,
                                             const q4_img_tokcache_cfg_t *cfg,
                                             bool or_into_existing,
                                             uint8_t *out_edge_mask,
                                             uint32_t *out_n_core,
                                             uint32_t *out_n_halo);

/* Evaluate all fail-closed safety gates and classify every token in [0..n_img_tok)
 * into COMPUTE (active) vs REUSE (converged flat background). */
int q4_img_tokcache_plan_step(q4_img_tokcache_state_t *st,
                              const q4_img_tokcache_cfg_t *cfg,
                              const float *u_pre0,
                              const float *u_post0,
                              const uint8_t *edge_mask,
                              uint32_t step_idx,
                              uint32_t total_steps,
                              bool has_ref_image,
                              q4_img_tokcache_plan_t *out_plan);

/* Gather compacted active image tokens (padded to mult-32) + caption tokens along
 * with their exact 3D mRoPE (cos, sin) rows and valid masks. */
int q4_img_tokcache_gather_active(const q4_img_tokcache_state_t *st,
                                  const float *u_full,
                                  const float *cos_full,
                                  const float *sin_full,
                                  const uint8_t *mask_full,
                                  uint32_t n_img_pad,
                                  uint32_t n_cap_pad,
                                  uint32_t rope_half_dim,
                                  float *u_compact,
                                  float *cos_compact,
                                  float *sin_compact,
                                  uint8_t *mask_compact,
                                  uint32_t *out_n_active_img_pad,
                                  uint32_t *out_n_compact_tot);

/* Scatter exact computed active tokens verbatim into u_full_out[active_indices]
 * and fill ONLY converged REUSE tokens with TaylorSeer-O1 residual extrapolation. */
int q4_img_tokcache_scatter_and_reuse(q4_img_tokcache_state_t *st,
                                      const float *u_post0,
                                      const float *u_compact_out,
                                      uint32_t step_idx,
                                      float *u_full_out);

/* Reference / exact-KV protected blend: preserves u_exact_full bit-exact (0.0 diff!)
 * on 100% of COMPUTE tokens while applying TaylorSeer-O1 ONLY to REUSE tokens. */
int q4_img_tokcache_apply_protected_blend(q4_img_tokcache_state_t *st,
                                          const float *u_post0,
                                          const float *u_exact_full,
                                          uint32_t step_idx,
                                          float *u_out);

/* Update cached Block-0 delta, Blocks 1..N-1 residual, and TaylorSeer-O1 derivative
 * on full-compute steps (resets consec_hits = 0). */
int q4_img_tokcache_update_full(q4_img_tokcache_state_t *st,
                                const float *u_pre0,
                                const float *u_post0,
                                const float *u_final,
                                uint32_t step_idx);

#ifdef __cplusplus
}
#endif

#endif /* Q4_IMG_TOKCACHE_H */
