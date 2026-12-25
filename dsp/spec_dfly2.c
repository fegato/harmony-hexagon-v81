/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * spec_dfly2.c — Clean-Room On-DSP / Host-Ref Runtime for EG-B5 `Q4DY` DFly2
 * Zero-KV QSA Speculative Drafters on Qualcomm Hexagon v79/v81/v85 & Host-Ref.
 *
 * Implements BOTH verified Q4DY v1.0 variants:
 *   - Variant 2 (Primary):   SHISUIKI_DFLY2_R2_HC3_4L (4L HC3, 99 tensors,
 *                            QSA [23,27,31,35] + L39 block-gated AttentiveCorrection)
 *   - Variant 1 (Secondary): AKTOR_DFLY2_QSA_5L      (5L flat, 73 tensors,
 *                            QSA [23,27,31,35,39] + hoisted HiddenStatesCorrectionQSA
 *                            + ConfidenceHead)
 *
 * Key architecture properties:
 *   - Zero drafter KV RAM (0 B/tok): reads target upper-5 QSA K8V4_G64 + EG-B9 FP16 tail.
 *   - Zero heap overhead when unloaded (lazy arena/sel_cache allocated only on DFLY2_LOAD).
 *   - 1x batched Stage-B C2A W2 top-M shortlist (M=64 default, 32..128) + 7x Stage-C
 *     exact top-M row rerank via target W_full + EG-A5 grammar_mask_vaddr bitmasking.
 *   - All buffers live in ctx->dfly2.arena so every stack frame stays well below 4096 B.
 */
#include "q4_dsp_internal.h"
#include "q4_fitq_v81.h"
#include "q4_spec_wave.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

/* Clean linkage bridge: strong on Hexagon cDSP & build_dsp.sh host-ref; weak on
 * standalone CI host-ref/fuzz TUs that compile spec_dfly2.c without q4_spec_wave.c. */
#if defined(__hexagon__) || defined(Q4_SPEC_WAVE_LINKED)
#define DY_SPEC_WAVE_STRONG_LINK 1
#elif defined(__GNUC__) || defined(__clang__)
#define DY_SPEC_WAVE_STRONG_LINK 0
extern int q4_wave_prune_tree_l0_lut(const q4_wave_dspark_cfg_t *cfg,
                                     const q4_wave_l0_lut_t *l0_lut,
                                     const uint64_t l0_hot_expert_bitmap[4],
                                     int32_t anchor_token_id,
                                     uint32_t n_branches,
                                     const uint32_t *branch_lens,
                                     const int32_t *branch_tokens,
                                     const float *branch_confs,
                                     uint32_t recent_cold_misses,
                                     q4_wave_tree_plan_t *out_plan) __attribute__((weak));
#else
#define DY_SPEC_WAVE_STRONG_LINK 1
#endif

typedef struct {
    uint32_t max_m;
    uint32_t count;
    uint32_t tok[Q4_WAVE_TREE_MAX_BRANCHES];
    float    prob[Q4_WAVE_TREE_MAX_BRANCHES];
} dy_root_topm_t;

/* =========================================================================
 * 1. Small Utility Helpers (Aligned Alloc, Activations, IEEE CRC32)
 * ========================================================================= */

static inline void *dy_alloc128(size_t bytes) {
    if (bytes == 0u) bytes = 128u;
    size_t sz = (bytes + 127u) & ~(size_t)127u;
#ifdef __hexagon__
    void *p = memalign(128u, sz);
    if (p) memset(p, 0, sz);
    return p;
#else
    void *p = NULL;
    if (posix_memalign(&p, 128u, sz) != 0) return NULL;
    memset(p, 0, sz);
    return p;
#endif
}

static inline size_t dy_align32(size_t n_floats) {
    return (n_floats + 31u) & ~(size_t)31u;
}

static inline float dy_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static inline float dy_silu(float x) {
    return x * dy_sigmoid(x);
}

/* Standard IEEE 802.3 CRC32 (matches Python zlib.crc32 byte-for-byte, 0 B table bloat) */
static uint32_t dy_crc32_update(uint32_t crc, const uint8_t *data, size_t len) {
    uint32_t c = ~crc;
    for (size_t i = 0u; i < len; i++) {
        c ^= (uint32_t)data[i];
        for (uint32_t b = 0u; b < 8u; b++) {
            uint32_t mask = (uint32_t)(-(int32_t)(c & 1u));
            c = (c >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~c;
}

static uint32_t dy_header_crc32(const uint8_t *hdr_bytes) {
    static const uint8_t z4[4] = { 0u, 0u, 0u, 0u };
    uint32_t c = 0u;
    c = dy_crc32_update(c, hdr_bytes, 24u);
    c = dy_crc32_update(c, z4, 4u);
    c = dy_crc32_update(c, hdr_bytes + 28u, Q4DY_HEADER_BYTES - 28u);
    return c;
}

/* =========================================================================
 * 2. Tensor Lookup, View Bridging & Projection Wrappers
 * ========================================================================= */

static inline const q4_dfly2_tensor_ref_t *dy_get_global(const q4_dfly2_rt_t *rt, uint32_t tid) {
    if (tid < Q4_DFLY2_TID_BASE || tid >= Q4_DFLY2_TID_BASE + Q4_DFLY2_TID_SLOTS) return NULL;
    const q4_dfly2_tensor_ref_t *r = &rt->global_t[tid - Q4_DFLY2_TID_BASE];
    return r->data ? r : NULL;
}

static inline const q4_dfly2_tensor_ref_t *dy_get_layer(const q4_dfly2_rt_t *rt, uint32_t lid, uint32_t tid) {
    if (lid >= Q4_DFLY2_MAX_LAYERS) return NULL;
    if (tid < Q4_DFLY2_TID_BASE || tid >= Q4_DFLY2_TID_BASE + Q4_DFLY2_TID_SLOTS) return NULL;
    const q4_dfly2_tensor_ref_t *r = &rt->layer_t[lid][tid - Q4_DFLY2_TID_BASE];
    return r->data ? r : NULL;
}

static inline void dy_make_view(const q4_dfly2_tensor_ref_t *r, q4_tensor_view_t *tv) {
    memset(tv, 0, sizeof(*tv));
    tv->data            = r->data;
    tv->k_cols          = r->k_cols;
    tv->n_rows          = r->n_rows;
    tv->flags           = r->flags;
    tv->fwht_seed       = r->fwht_seed;
    tv->qtype           = r->qtype;
    tv->fwht_block_size = r->fwht_block_size;
    tv->layout_mode     = r->layout_mode;
    tv->scale_exp_bias  = r->scale_exp_bias;
}

static inline int dy_is_ctrl_scalar_tid(uint32_t tid) {
    /* True for 1D norms, biases, gates, masks decoded once into ctrl_f32_pool.
     * False for 2D matrix projections (b3_down/up, block_inject_weight, block_gate)
     * which execute directly from BF16/F32 via q4_linear_f32. */
    switch (tid) {
        case Q4_TID_DY_MTP_ENORM:
        case Q4_TID_DY_MTP_HNORM:
        case Q4_TID_DY_MTP_GATE:
        case Q4_TID_DY_PRE_CORR_NORM:
        case Q4_TID_DY_CONF_WEIGHT:
        case Q4_TID_DY_CONF_BIAS:
        case Q4_TID_DY_STAGE_A_PRE_NORM_H:
        case Q4_TID_DY_STAGE_A_PRE_NORM_E:
        case Q4_TID_DY_STAGE_A_SLOT0_GATE:
        case Q4_TID_DY_STAGE_A_MASK_EMB:
        case Q4_TID_DY_STAGE_A_SLOT_GATE:
        case Q4_TID_DY_LAYER_IN_LN:
        case Q4_TID_DY_LAYER_POST_LN:
        case Q4_TID_DY_LAYER_Q_NORM:
        case Q4_TID_DY_LAYER_K_NORM:
        case Q4_TID_DY_LAYER_ATTN_HC_NORM:
        case Q4_TID_DY_LAYER_MLP_HC_NORM:
        case Q4_TID_DY_FINAL_HC_NORM:
        case Q4_TID_DY_FINAL_OUT_NORM:
        case Q4_TID_DY_CORR_EMBED_NORM:
        case Q4_TID_DY_CORR_HIDDEN_NORM:
        case Q4_TID_DY_CORR_HIDDEN_HC_NORM:
        case Q4_TID_DY_CORR_Q_NORM:
        case Q4_TID_DY_CORR_K_NORM:
        case Q4_TID_DY_CORR_BLOCK_GATE_BIAS:
        case Q4_TID_DY_CORR_BLOCK_REL_BIAS:
        case Q4_TID_DY_CORR_BLOCK_SINK:
            return 1;
        default:
            return 0;
    }
}

static void dy_linear(q4_engine_ctx_t *ctx, const q4_dfly2_tensor_ref_t *W,
                      const float *X, uint32_t batch_k, uint32_t step_flags,
                      float *Y, uint32_t y_stride, float *pad_scratch) {
    if (!ctx || !W || !W->data || !X || !Y || batch_k == 0u) return;
    q4_tensor_view_t tv;
    dy_make_view(W, &tv);
    const float *x_in = X;
    if (W->k_cols > W->k_orig && pad_scratch != NULL) {
        const uint32_t ko = W->k_orig;
        const uint32_t kp = W->k_cols;
        for (uint32_t b = 0u; b < batch_k; b++) {
            float *dst = pad_scratch + (size_t)b * kp;
            memcpy(dst, X + (size_t)b * ko, (size_t)ko * sizeof(float));
            memset(dst + ko, 0, (size_t)(kp - ko) * sizeof(float));
        }
        x_in = pad_scratch;
    }
    q4_linear_f32(ctx, &tv, x_in, batch_k, 0u, tv.n_rows, step_flags, Y, y_stride);
}

static void dy_linear_pair(q4_engine_ctx_t *ctx,
                           const q4_dfly2_tensor_ref_t *W0, float *Y0, uint32_t ys0,
                           const q4_dfly2_tensor_ref_t *W1, float *Y1, uint32_t ys1,
                           const float *X, uint32_t batch_k, uint32_t step_flags) {
    if (!ctx || !W0 || !W1 || !X || !Y0 || !Y1 || batch_k == 0u) return;
    q4_tensor_view_t tv0, tv1;
    dy_make_view(W0, &tv0);
    dy_make_view(W1, &tv1);
    q4_linear_pair_shared_x(ctx, &tv0, tv0.n_rows, Y0, ys0,
                            &tv1, tv1.n_rows, Y1, ys1, X, batch_k, step_flags);
}

static void dy_linear_col_slice(q4_engine_ctx_t *ctx, const q4_dfly2_tensor_ref_t *W,
                                const float *X, uint32_t batch_k,
                                uint32_t col_start, uint32_t col_count,
                                uint32_t step_flags, float *Y, int accumulate) {
    if (!ctx || !W || !W->data || !X || !Y || batch_k == 0u || col_count == 0u) return;
    q4_tensor_view_t tv;
    dy_make_view(W, &tv);
    q4_linear_col_slice_f32(ctx, &tv, X, batch_k, col_start, col_count, step_flags, Y, accumulate);
}

/* =========================================================================
 * 3. Target QSA Tap Mapping & Selected-Index Cache Lifecycle
 * ========================================================================= */

static inline int dy_layer_to_tap(const q4_engine_ctx_t *ctx, uint32_t layer_id) {
    if (!ctx || layer_id >= Q4_MAX_LAYERS_TOTAL) return -1;
    int slot = (int)ctx->qsa_slot[layer_id];
    if (slot >= 5 && slot < 10) return slot - 5;
    return -1;
}

/* V8 K<=16 extension for DFly2 pending verification selections (ABI-compatible with
 * q4_dfly2_sel_cache_t at offset 0; guarded by ctx->dfly2.rsv_pad == Q4_DFLY2_SEL_EXT_TAG). */
#define Q4_DFLY2_SEL_MAX_K     16u
#define Q4_DFLY2_SEL_HI_SLOTS  (Q4_DFLY2_SEL_MAX_K - Q4_DFLY2_BLOCK_SIZE) /* 8u */
#define Q4_DFLY2_SEL_EXT_TAG   0x56u

typedef struct {
    q4_dfly2_sel_cache_t base; /* MUST remain at offset 0! */
    uint32_t pending_hi_ids[Q4_DFLY2_QSA_TAPS][Q4_DFLY2_SEL_HI_SLOTS][Q4_DFLY2_MAX_SEL_TOKS];
    uint32_t pending_hi_n[Q4_DFLY2_QSA_TAPS][Q4_DFLY2_SEL_HI_SLOTS];
    uint8_t  pending_hi_valid[Q4_DFLY2_QSA_TAPS][Q4_DFLY2_SEL_HI_SLOTS];
    float    pending_hi_r_trunk[Q4_DFLY2_SEL_HI_SLOTS][4u * Q4_HIDDEN_SIZE];
    float    pending_hi_post_h[Q4_DFLY2_SEL_HI_SLOTS][Q4_HIDDEN_SIZE];
} dy_sel_cache_ext_t;

static inline dy_sel_cache_ext_t *dy_get_sel_ext(q4_engine_ctx_t *ctx) {
    if (!ctx || !ctx->dfly2.sel_cache || ctx->dfly2.rsv_pad != Q4_DFLY2_SEL_EXT_TAG) {
        return NULL;
    }
    return (dy_sel_cache_ext_t *)(void *)ctx->dfly2.sel_cache;
}

void q4_dfly2_reset_state(q4_engine_ctx_t *ctx) {
    if (!ctx || !ctx->dfly2.sel_cache) return;
    dy_sel_cache_ext_t *ext = dy_get_sel_ext(ctx);
    if (ext) {
        memset(ext, 0, sizeof(*ext));
    } else {
        memset(ctx->dfly2.sel_cache, 0, sizeof(*ctx->dfly2.sel_cache));
    }
    ctx->dfly2.last_used_w2  = 0u;
    ctx->dfly2.last_has_conf = 0u;
    memset(ctx->dfly2.last_conf_probs, 0, sizeof(ctx->dfly2.last_conf_probs));
}

void q4_dfly2_record_qsa_sel(q4_engine_ctx_t *ctx, uint32_t layer_id,
                             uint32_t tok_idx, const uint32_t *sel_ids,
                             uint32_t n_sel, int is_nomut) {
    if (!ctx || !ctx->dfly2.loaded || !ctx->dfly2.sel_cache) return;
    int tap = dy_layer_to_tap(ctx, layer_id);
    if (tap < 0 || tap >= (int)Q4_DFLY2_QSA_TAPS) return;
    q4_dfly2_sel_cache_t *sc = ctx->dfly2.sel_cache;
    dy_sel_cache_ext_t *ext  = dy_get_sel_ext(ctx);
    if (n_sel > Q4_DFLY2_MAX_SEL_TOKS) n_sel = Q4_DFLY2_MAX_SEL_TOKS;

    if (!is_nomut) {
        if (sel_ids && n_sel > 0u) {
            memcpy(sc->committed_ids[tap], sel_ids, (size_t)n_sel * sizeof(uint32_t));
            sc->committed_n[tap]     = n_sel;
            sc->committed_valid[tap] = 1u;
        } else {
            sc->committed_n[tap]     = 0u;
            sc->committed_valid[tap] = 0u;
        }
        return;
    }

    if (tok_idx < Q4_DFLY2_BLOCK_SIZE) {
        if (sel_ids && n_sel > 0u) {
            memcpy(sc->pending_ids[tap][tok_idx], sel_ids, (size_t)n_sel * sizeof(uint32_t));
            sc->pending_n[tap][tok_idx]     = n_sel;
            sc->pending_valid[tap][tok_idx] = 1u;
        } else {
            sc->pending_n[tap][tok_idx]     = 0u;
            sc->pending_valid[tap][tok_idx] = 0u;
        }
    } else if (ext && tok_idx < Q4_DFLY2_SEL_MAX_K) {
        const uint32_t hi = tok_idx - Q4_DFLY2_BLOCK_SIZE;
        if (sel_ids && n_sel > 0u) {
            memcpy(ext->pending_hi_ids[tap][hi], sel_ids, (size_t)n_sel * sizeof(uint32_t));
            ext->pending_hi_n[tap][hi]     = n_sel;
            ext->pending_hi_valid[tap][hi] = 1u;
        } else {
            ext->pending_hi_n[tap][hi]     = 0u;
            ext->pending_hi_valid[tap][hi] = 0u;
        }
    }
}

void q4_dfly2_record_r_trunk(q4_engine_ctx_t *ctx, const float *r_4x2048,
                             const float *post_h_2048, uint32_t batch_k, int is_nomut) {
    if (!ctx || !ctx->dfly2.loaded || !ctx->dfly2.sel_cache || batch_k == 0u) return;
    q4_dfly2_sel_cache_t *sc = ctx->dfly2.sel_cache;
    dy_sel_cache_ext_t *ext  = dy_get_sel_ext(ctx);
    const uint32_t H = ctx->dfly2.hdr.hidden_size;
    const uint32_t h_copy = (H <= Q4_HIDDEN_SIZE) ? H : Q4_HIDDEN_SIZE;
    const uint32_t r_copy = 4u * h_copy;

    if (!is_nomut) {
        const uint32_t last = batch_k - 1u;
        if (r_4x2048) {
            memcpy(sc->committed_r_trunk,
                   r_4x2048 + (size_t)last * 4u * Q4_HIDDEN_SIZE,
                   (size_t)r_copy * sizeof(float));
            sc->has_committed_r_trunk = 1u;
        }
        if (post_h_2048) {
            memcpy(sc->committed_post_h,
                   post_h_2048 + (size_t)last * Q4_HIDDEN_SIZE,
                   (size_t)h_copy * sizeof(float));
            sc->has_committed_post_h = 1u;
        }
        return;
    }

    const uint32_t max_slots = ext ? Q4_DFLY2_SEL_MAX_K : Q4_DFLY2_BLOCK_SIZE;
    const uint32_t cap = (batch_k < max_slots) ? batch_k : max_slots;
    for (uint32_t t = 0u; t < cap; t++) {
        float *dst_r = (t < Q4_DFLY2_BLOCK_SIZE)
                     ? sc->pending_r_trunk[t]
                     : ext->pending_hi_r_trunk[t - Q4_DFLY2_BLOCK_SIZE];
        float *dst_h = (t < Q4_DFLY2_BLOCK_SIZE)
                     ? sc->pending_post_h[t]
                     : ext->pending_hi_post_h[t - Q4_DFLY2_BLOCK_SIZE];
        if (r_4x2048) {
            memcpy(dst_r,
                   r_4x2048 + (size_t)t * 4u * Q4_HIDDEN_SIZE,
                   (size_t)r_copy * sizeof(float));
        }
        if (post_h_2048) {
            memcpy(dst_h,
                   post_h_2048 + (size_t)t * Q4_HIDDEN_SIZE,
                   (size_t)h_copy * sizeof(float));
        }
    }
    sc->pending_k = cap;
}

void q4_dfly2_commit_sel(q4_engine_ctx_t *ctx, uint32_t n_keep, const uint8_t *win_path) {
    if (!ctx || !ctx->dfly2.loaded || !ctx->dfly2.sel_cache) return;
    q4_dfly2_sel_cache_t *sc = ctx->dfly2.sel_cache;
    dy_sel_cache_ext_t *ext  = dy_get_sel_ext(ctx);
    const uint32_t max_slots = ext ? Q4_DFLY2_SEL_MAX_K : Q4_DFLY2_BLOCK_SIZE;
    if (n_keep > 0u) {
        const uint32_t last_idx = win_path ? (uint32_t)win_path[n_keep - 1u] : (n_keep - 1u);
        if (last_idx < max_slots) {
            for (uint32_t tap = 0u; tap < Q4_DFLY2_QSA_TAPS; tap++) {
                const uint8_t valid = (last_idx < Q4_DFLY2_BLOCK_SIZE)
                                    ? sc->pending_valid[tap][last_idx]
                                    : ext->pending_hi_valid[tap][last_idx - Q4_DFLY2_BLOCK_SIZE];
                if (valid) {
                    const uint32_t n = (last_idx < Q4_DFLY2_BLOCK_SIZE)
                                     ? sc->pending_n[tap][last_idx]
                                     : ext->pending_hi_n[tap][last_idx - Q4_DFLY2_BLOCK_SIZE];
                    const uint32_t *src_ids = (last_idx < Q4_DFLY2_BLOCK_SIZE)
                                            ? sc->pending_ids[tap][last_idx]
                                            : ext->pending_hi_ids[tap][last_idx - Q4_DFLY2_BLOCK_SIZE];
                    memcpy(sc->committed_ids[tap], src_ids, (size_t)n * sizeof(uint32_t));
                    sc->committed_n[tap]     = n;
                    sc->committed_valid[tap] = 1u;
                } else if (ctx->state && ctx->state->seq_len <= Q4_DFLY2_MAX_SEL_TOKS) {
                    sc->committed_n[tap]     = 0u;
                    sc->committed_valid[tap] = 0u;
                }
            }
            if (last_idx < sc->pending_k) {
                const float *src_r = (last_idx < Q4_DFLY2_BLOCK_SIZE)
                                   ? sc->pending_r_trunk[last_idx]
                                   : ext->pending_hi_r_trunk[last_idx - Q4_DFLY2_BLOCK_SIZE];
                const float *src_h = (last_idx < Q4_DFLY2_BLOCK_SIZE)
                                   ? sc->pending_post_h[last_idx]
                                   : ext->pending_hi_post_h[last_idx - Q4_DFLY2_BLOCK_SIZE];
                memcpy(sc->committed_r_trunk, src_r, sizeof(sc->committed_r_trunk));
                memcpy(sc->committed_post_h, src_h, sizeof(sc->committed_post_h));
                sc->has_committed_r_trunk = 1u;
                sc->has_committed_post_h  = 1u;
            }
        }
    }
    memset(sc->pending_valid, 0, sizeof(sc->pending_valid));
    memset(sc->pending_n, 0, sizeof(sc->pending_n));
    if (ext) {
        memset(ext->pending_hi_valid, 0, sizeof(ext->pending_hi_valid));
        memset(ext->pending_hi_n, 0, sizeof(ext->pending_hi_n));
    }
    sc->pending_k = 0u;
}

/* =========================================================================
 * 4. Q4DY Container Loader & Unloader (Fail-Closed, 0 B When Unloaded)
 * ========================================================================= */

typedef struct {
    float    *hyper_h;      /* [B, hc_dim] */
    float    *normed_hc;    /* [B, hc_dim] */
    float    *w_up_buf;     /* [B, hc_dim] */
    float    *x_mixed;      /* [B, H] */
    float    *h_b;          /* [B, H] */
    float    *z_b;          /* [B, H] */
    float    *q_full;       /* [B, 2 * o_in] */
    float    *q_heads;      /* [B, o_in] */
    float    *k_loc;        /* [B, kv_out] */
    float    *v_loc;        /* [B, kv_out] */
    float    *attn_out;     /* [B, o_in] */
    float    *mlp_g;        /* [B, inter] */
    float    *mlp_u;        /* [B, inter] */
    float    *block_out;    /* [B, H] */
    float    *inj_buf;      /* [B, 4] */
    float    *hc_lo_pad;    /* [B, hc_lr_pad] */
    float    *hoist_g;      /* [B, c_inter] */
    float    *hoist_u;      /* [B, c_inter] */
    float    *hoist_q;      /* [B, o_in] */
    float    *hb_n;         /* [B, H] */
    float    *e_buf;        /* [H] */
    float    *e_n;          /* [H] */
    float    *inp_2h;       /* [2 * H] */
    float    *sc_g;         /* [c_inter] */
    float    *sc_u;         /* [c_inter] */
    float    *sc_q;         /* [o_in] */
    float    *sc_ao;        /* [o_in] */
    float    *sc_delta;     /* [H] */
    float    *sc_z;         /* [H] */
    float    *blk_k;        /* [B, kv_out] */
    float    *blk_v;        /* [B, kv_out] */
    float    *sa_h4_norm;   /* [4 * H] */
    float    *sa_h4_proj;   /* [4 * H] */
    float    *sa_b3_lo;     /* [max(256, sa_rank)] */
    float    *sa_b3_up;     /* [3 * H] */
    float    *sa_e_proj;    /* [H] */
    float    *v_center_buf; /* [kv_out] */
    float    *rope_c;       /* [B, 32] */
    float    *rope_s;       /* [B, 32] */
    uint32_t *sel_tmp;      /* [Q4_DFLY2_MAX_SEL_TOKS] */
    uint32_t *cand_ids;     /* [Q4_DFLY2_MAX_DRAFT * Q4_DFLY2_MAX_SHORTLIST_M] */
    float    *cand_scores;  /* [Q4_DFLY2_MAX_DRAFT * Q4_DFLY2_MAX_SHORTLIST_M] */
    float    *rerank_scores;/* [Q4_DFLY2_MAX_SHORTLIST_M] */
    float    *kv_k_tmp;     /* [hd] */
    float    *kv_v_tmp;     /* [hd] */
    float    *bg_logits;    /* [32] */
    size_t    total_floats;
} dy_arena_ptrs_t;

static inline int dy_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (SIZE_MAX / a)) return 0;
    *out = a * b;
    return 1;
}

static inline int dy_add_size(size_t a, size_t b, size_t *out) {
    if (b > (SIZE_MAX - a)) return 0;
    *out = a + b;
    return 1;
}

static size_t dy_layout_arena(const q4_dfly2_header_t *hdr, float *base, dy_arena_ptrs_t *p) {
    if (hdr->hc_lowrank > 16384u || hdr->stage_a_rank > 16384u ||
        hdr->intermediate_size > 65536u || hdr->correction_inter_size > 65536u) {
        return 0u;
    }
    const size_t B       = Q4_DFLY2_BLOCK_SIZE;
    const size_t H       = hdr->hidden_size;
    const size_t HC      = hdr->hc_count ? hdr->hc_count : 1u;
    const size_t hc_dim  = HC * H;
    const size_t o_in    = (size_t)hdr->n_heads_q * hdr->head_dim;
    const size_t kv_out  = (size_t)hdr->n_heads_kv * hdr->head_dim;
    const size_t inter   = hdr->intermediate_size;
    const size_t c_inter = hdr->correction_inter_size;
    const size_t hc_lr_p = (hdr->hc_lowrank > 0u)
                         ? (size_t)((hdr->hc_lowrank + 255u) & ~255u) : 256u;
    const size_t sa_r    = (hdr->stage_a_rank > 256u) ? (size_t)hdr->stage_a_rank : 256u;
    size_t off = 0u;

#define DY_CARVE(field, type, nfl) do { \
    size_t _al = dy_align32(nfl); \
    if (_al < (nfl) || !dy_add_size(off, _al, &off)) return 0u; \
    if (p) p->field = base ? (type *)(base + (off - _al)) : NULL; \
} while (0)

    DY_CARVE(hyper_h,       float,    B * hc_dim);
    DY_CARVE(normed_hc,     float,    B * hc_dim);
    DY_CARVE(w_up_buf,      float,    B * hc_dim);
    DY_CARVE(x_mixed,       float,    B * H);
    DY_CARVE(h_b,           float,    B * H);
    DY_CARVE(z_b,           float,    B * H);
    DY_CARVE(q_full,        float,    B * 2u * o_in);
    DY_CARVE(q_heads,       float,    B * o_in);
    DY_CARVE(k_loc,         float,    B * kv_out);
    DY_CARVE(v_loc,         float,    B * kv_out);
    DY_CARVE(attn_out,      float,    B * o_in);
    DY_CARVE(mlp_g,         float,    B * inter);
    DY_CARVE(mlp_u,         float,    B * inter);
    DY_CARVE(block_out,     float,    B * H);
    DY_CARVE(inj_buf,       float,    B * 4u);
    DY_CARVE(hc_lo_pad,     float,    B * hc_lr_p);
    DY_CARVE(hoist_g,       float,    B * c_inter);
    DY_CARVE(hoist_u,       float,    B * c_inter);
    DY_CARVE(hoist_q,       float,    B * o_in);
    DY_CARVE(hb_n,          float,    B * H);
    DY_CARVE(e_buf,         float,    H);
    DY_CARVE(e_n,           float,    H);
    DY_CARVE(inp_2h,        float,    2u * H);
    DY_CARVE(sc_g,          float,    c_inter);
    DY_CARVE(sc_u,          float,    c_inter);
    DY_CARVE(sc_q,          float,    o_in);
    DY_CARVE(sc_ao,         float,    o_in);
    DY_CARVE(sc_delta,      float,    H);
    DY_CARVE(sc_z,          float,    H);
    DY_CARVE(blk_k,         float,    B * kv_out);
    DY_CARVE(blk_v,         float,    B * kv_out);
    DY_CARVE(sa_h4_norm,    float,    4u * H);
    DY_CARVE(sa_h4_proj,    float,    4u * H);
    DY_CARVE(sa_b3_lo,      float,    sa_r);
    DY_CARVE(sa_b3_up,      float,    3u * H);
    DY_CARVE(sa_e_proj,     float,    H);
    DY_CARVE(v_center_buf,  float,    kv_out);
    DY_CARVE(rope_c,        float,    B * 32u);
    DY_CARVE(rope_s,        float,    B * 32u);
    DY_CARVE(sel_tmp,       uint32_t, Q4_DFLY2_MAX_SEL_TOKS);
    DY_CARVE(cand_ids,      uint32_t, Q4_DFLY2_MAX_DRAFT * Q4_DFLY2_MAX_SHORTLIST_M);
    DY_CARVE(cand_scores,   float,    Q4_DFLY2_MAX_DRAFT * Q4_DFLY2_MAX_SHORTLIST_M);
    DY_CARVE(rerank_scores, float,    Q4_DFLY2_MAX_SHORTLIST_M);
    DY_CARVE(kv_k_tmp,      float,    (size_t)hdr->head_dim);
    DY_CARVE(kv_v_tmp,      float,    (size_t)hdr->head_dim);
    DY_CARVE(bg_logits,     float,    32u);
#undef DY_CARVE

    if (p) p->total_floats = off;
    return off;
}

void q4_dfly2_unload(q4_engine_ctx_t *ctx) {
    if (!ctx) return;
    free(ctx->dfly2.sel_cache);
    free(ctx->dfly2.arena);
    free(ctx->dfly2.ctrl_f32_pool);
    free(ctx->dfly2.mask_emb_f32);
    memset(&ctx->dfly2, 0, sizeof(ctx->dfly2));
}

static int dy_chk_vec(const q4_dfly2_tensor_ref_t *r, uint32_t exp_elems) {
    return (r != NULL && r->data != NULL && r->n_elems == exp_elems) ? 1 : 0;
}

static int dy_chk_mat(const q4_dfly2_tensor_ref_t *r, uint32_t exp_rows, uint32_t exp_k) {
    return (r != NULL && r->data != NULL && r->n_rows == exp_rows && r->k_orig == exp_k) ? 1 : 0;
}

static int dy_validate_required_tensors(const q4_dfly2_rt_t *rt) {
    const q4_dfly2_header_t *h = &rt->hdr;
    const uint32_t H       = h->hidden_size;
    const uint32_t INTER   = h->intermediate_size;
    const uint32_t C_INTER = h->correction_inter_size;
    const uint32_t NHQ     = h->n_heads_q;
    const uint32_t NHKV    = h->n_heads_kv;
    const uint32_t HD      = h->head_dim;
    const uint32_t OIN     = NHQ * HD;
    const uint32_t QOUT    = 2u * OIN;
    const uint32_t KVOUT   = NHKV * HD;
    const uint32_t B       = Q4_DFLY2_BLOCK_SIZE;

    if (h->variant_id == Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L) {
        const uint32_t HCD  = 3u * H;
        const uint32_t HCLR = h->hc_lowrank;
        const uint32_t B3R  = h->stage_a_rank;
        const uint32_t HCLR_P = (HCLR + 255u) & ~255u;

        if (!dy_chk_vec(dy_get_global(rt, Q4_TID_DY_STAGE_A_PRE_NORM_H), 4u * H) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_STAGE_A_PRE_NORM_E), H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_STAGE_A_FC_HIDDEN), H, H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_STAGE_A_FC_EMBED), H, H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_STAGE_A_B3_DOWN), B3R, H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_STAGE_A_B3_UP), HCD, B3R) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_STAGE_A_SLOT0_GATE), HCD) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_STAGE_A_MASK_EMB), (B - 1u) * HCD) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_STAGE_A_SLOT_GATE), (B - 1u) * HCD) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_FINAL_HC_NORM), HCD) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_FINAL_HC_DOWN), HCLR, HCD) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_FINAL_HC_UP), HCD, HCLR) ||
            dy_get_global(rt, Q4_TID_DY_FINAL_HC_UP)->k_cols > HCLR_P ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_FINAL_OUT_NORM), H) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_CORR_EMBED_NORM), H) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_CORR_HIDDEN_NORM), H) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_CORR_HIDDEN_HC_NORM), HCD) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_GATE_PROJ_H), C_INTER, HCD) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_UP_PROJ_H), C_INTER, HCD) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_GATE_PROJ_E), C_INTER, H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_UP_PROJ_E), C_INTER, H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_DOWN_PROJ), H, C_INTER) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_Q_IN), OIN, 2u * H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_K_IN), KVOUT, 2u * H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_V_IN), KVOUT, 2u * H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_O_PROJ), H, OIN) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_CORR_Q_NORM), HD) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_CORR_K_NORM), HD) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_BLOCK_GATE), NHQ, 2u * H) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_CORR_BLOCK_SINK), NHQ)) {
            return Q4_ERR_INVALID_ARG;
        }
        const q4_dfly2_tensor_ref_t *bgb = dy_get_global(rt, Q4_TID_DY_CORR_BLOCK_GATE_BIAS);
        const q4_dfly2_tensor_ref_t *brb = dy_get_global(rt, Q4_TID_DY_CORR_BLOCK_REL_BIAS);
        if (!bgb || !brb ||
            bgb->n_rows != NHQ || bgb->k_orig < B || (uint64_t)bgb->n_elems < (uint64_t)NHQ * bgb->k_orig ||
            brb->n_rows != NHQ || brb->k_orig < B || (uint64_t)brb->n_elems < (uint64_t)NHQ * brb->k_orig) {
            return Q4_ERR_INVALID_ARG;
        }
        for (uint32_t l = 0u; l < h->n_layers; l++) {
            const q4_dfly2_tensor_ref_t *au = dy_get_layer(rt, l, Q4_TID_DY_LAYER_ATTN_HC_UP);
            const q4_dfly2_tensor_ref_t *mu = dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_HC_UP);
            if (!dy_chk_vec(dy_get_layer(rt, l, Q4_TID_DY_LAYER_ATTN_HC_NORM), HCD) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_ATTN_HC_DOWN), HCLR, HCD) ||
                !dy_chk_mat(au, HCD, HCLR) || au->k_cols > HCLR_P ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_ATTN_HC_INJECT), 3u, HCD) ||
                !dy_chk_vec(dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_HC_NORM), HCD) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_HC_DOWN), HCLR, HCD) ||
                !dy_chk_mat(mu, HCD, HCLR) || mu->k_cols > HCLR_P ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_HC_INJECT), 3u, HCD) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_Q_PROJ), QOUT, H) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_K_PROJ), KVOUT, H) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_V_PROJ), KVOUT, H) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_O_PROJ), H, OIN) ||
                !dy_chk_vec(dy_get_layer(rt, l, Q4_TID_DY_LAYER_Q_NORM), HD) ||
                !dy_chk_vec(dy_get_layer(rt, l, Q4_TID_DY_LAYER_K_NORM), HD) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_GATE), INTER, H) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_UP), INTER, H) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_DOWN), H, INTER)) {
                return Q4_ERR_INVALID_ARG;
            }
        }
        return Q4_OK;
    }

    if (h->variant_id == Q4_DFLY2_VARIANT_AKTOR_5L) {
        if (!dy_chk_mat(dy_get_global(rt, Q4_TID_DY_MTP_EH_PROJ), H, 2u * H) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_MTP_ENORM), H) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_MTP_HNORM), H) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_MTP_GATE), H) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_PRE_CORR_NORM), H) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_CORR_EMBED_NORM), H) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_CORR_HIDDEN_NORM), H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_GATE_PROJ), C_INTER, 2u * H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_UP_PROJ), C_INTER, 2u * H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_DOWN_PROJ), H, C_INTER) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_Q_IN), OIN, 2u * H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_K_IN), KVOUT, H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_V_IN), KVOUT, H) ||
            !dy_chk_mat(dy_get_global(rt, Q4_TID_DY_CORR_O_PROJ), H, OIN) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_CORR_Q_NORM), HD) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_CORR_K_NORM), HD) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_CONF_WEIGHT), H) ||
            !dy_chk_vec(dy_get_global(rt, Q4_TID_DY_CONF_BIAS), 1u)) {
            return Q4_ERR_INVALID_ARG;
        }
        for (uint32_t l = 0u; l < h->n_layers; l++) {
            if (!dy_chk_vec(dy_get_layer(rt, l, Q4_TID_DY_LAYER_IN_LN), H) ||
                !dy_chk_vec(dy_get_layer(rt, l, Q4_TID_DY_LAYER_POST_LN), H) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_Q_PROJ), QOUT, H) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_K_PROJ), KVOUT, H) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_V_PROJ), KVOUT, H) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_O_PROJ), H, OIN) ||
                !dy_chk_vec(dy_get_layer(rt, l, Q4_TID_DY_LAYER_Q_NORM), HD) ||
                !dy_chk_vec(dy_get_layer(rt, l, Q4_TID_DY_LAYER_K_NORM), HD) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_GATE), INTER, H) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_UP), INTER, H) ||
                !dy_chk_mat(dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_DOWN), H, INTER)) {
                return Q4_ERR_INVALID_ARG;
            }
        }
        return Q4_OK;
    }

    return Q4_ERR_INVALID_ARG;
}

int q4_dfly2_load(q4_engine_ctx_t *ctx, const void *q4dy_base,
                  size_t q4dy_bytes, uint64_t load_flags) {
    if (!ctx) return Q4_ERR_INVALID_ARG;
    q4_dfly2_unload(ctx);
    if (!q4dy_base) return Q4_OK; /* Explicit unload -> 0 B resident */
    if (q4dy_bytes < Q4DY_HEADER_BYTES) return Q4_ERR_INVALID_ARG;

    const uint8_t *base = (const uint8_t *)q4dy_base;
    q4_dfly2_rt_t *rt = &ctx->dfly2;
    /* Copy directly into rt->hdr (never onto stack — keeps allocframe << 4096 B!) */
    memcpy(&rt->hdr, base, sizeof(rt->hdr));
    const q4_dfly2_header_t *hdr = &rt->hdr;

    /* 1. Strict fail-closed header validation */
    if (hdr->magic != Q4_MAGIC_DFLY2 ||
        hdr->version != Q4DY_FORMAT_VERSION ||
        hdr->header_bytes != Q4DY_HEADER_BYTES ||
        hdr->total_file_bytes < (uint64_t)Q4DY_HEADER_BYTES ||
        hdr->total_file_bytes > (uint64_t)q4dy_bytes) {
        q4_dfly2_unload(ctx);
        return Q4_ERR_INVALID_ARG;
    }
    if (hdr->variant_id != Q4_DFLY2_VARIANT_AKTOR_5L &&
        hdr->variant_id != Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L) {
        q4_dfly2_unload(ctx);
        return Q4_ERR_INVALID_ARG;
    }
    if (hdr->n_layers == 0u || hdr->n_layers > Q4_DFLY2_MAX_LAYERS ||
        hdr->hidden_size < 64u || hdr->hidden_size > Q4_HIDDEN_SIZE ||
        (hdr->hidden_size & 63u) != 0u ||
        hdr->intermediate_size == 0u || hdr->intermediate_size > 65536u ||
        hdr->correction_inter_size == 0u || hdr->correction_inter_size > 65536u ||
        hdr->hc_lowrank > 16384u || hdr->stage_a_rank > 16384u ||
        hdr->n_heads_q == 0u || hdr->n_heads_q > 16u ||
        hdr->n_heads_kv == 0u || hdr->n_heads_kv > 4u ||
        (hdr->n_heads_q % hdr->n_heads_kv) != 0u ||
        hdr->head_dim < 16u || hdr->head_dim > 256u ||
        hdr->rotary_dim < 2u || hdr->rotary_dim > 64u ||
        (hdr->rotary_dim & 1u) != 0u || hdr->rotary_dim > hdr->head_dim ||
        hdr->block_size != Q4_DFLY2_BLOCK_SIZE ||
        hdr->n_draft_tokens == 0u || hdr->n_draft_tokens > Q4_DFLY2_MAX_DRAFT ||
        hdr->n_qsa_kv_layers != hdr->n_layers ||
        hdr->rope_theta <= 0.0 || !isfinite(hdr->rope_theta) ||
        hdr->rms_norm_eps <= 0.0f || !isfinite(hdr->rms_norm_eps)) {
        q4_dfly2_unload(ctx);
        return Q4_ERR_INVALID_ARG;
    }
    if (hdr->variant_id == Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L &&
        (hdr->hc_count != 3u || hdr->hc_lowrank == 0u || hdr->stage_a_rank == 0u)) {
        q4_dfly2_unload(ctx);
        return Q4_ERR_INVALID_ARG;
    }
    if (hdr->variant_id == Q4_DFLY2_VARIANT_AKTOR_5L && hdr->hc_count != 1u) {
        q4_dfly2_unload(ctx);
        return Q4_ERR_INVALID_ARG;
    }

    /* Non-FTZ ScaleAuditStats hard gate: zero NaN/Inf/Overflow/Subnormal allowed */
    if (hdr->sa_nan != 0u || hdr->sa_inf != 0u ||
        hdr->sa_overflow != 0u || hdr->sa_subnormal != 0u) {
        q4_dfly2_unload(ctx);
        return Q4_ERR_INVALID_ARG;
    }

    /* Fail-closed CRC verification: if Q4_DFLY2_LOAD_VERIFY_CRC is requested,
     * the container MUST declare Q4DY_FLAG_HAS_CRC32 and pass header + payload + tensor CRCs! */
    if ((load_flags & Q4_DFLY2_LOAD_VERIFY_CRC) != 0ULL &&
        (hdr->flags & Q4DY_FLAG_HAS_CRC32) == 0u) {
        q4_dfly2_unload(ctx);
        return Q4_ERR_INVALID_ARG;
    }
    if (hdr->flags & Q4DY_FLAG_HAS_CRC32) {
        uint32_t hcrc = dy_header_crc32(base);
        if (hcrc != hdr->header_crc32) {
            q4_dfly2_unload(ctx);
            return Q4_ERR_INVALID_ARG;
        }
        if (load_flags & Q4_DFLY2_LOAD_VERIFY_CRC) {
            uint32_t pcrc = dy_crc32_update(0u, base + Q4DY_HEADER_BYTES,
                                            (size_t)(hdr->total_file_bytes - Q4DY_HEADER_BYTES));
            if (pcrc != hdr->payload_crc32) {
                q4_dfly2_unload(ctx);
                return Q4_ERR_INVALID_ARG;
            }
        }
    }

    /* Overflow-safe tensor directory bounds */
    if (hdr->tensor_dir_off < (uint64_t)Q4DY_HEADER_BYTES ||
        hdr->tensor_count == 0ULL || hdr->tensor_count > 256ULL ||
        hdr->tensor_dir_off > hdr->total_file_bytes) {
        q4_dfly2_unload(ctx);
        return Q4_ERR_INVALID_ARG;
    }
    const uint64_t dir_bytes = hdr->tensor_count * (uint64_t)sizeof(q4_tensor_desc_t);
    if (dir_bytes > hdr->total_file_bytes - hdr->tensor_dir_off) {
        q4_dfly2_unload(ctx);
        return Q4_ERR_INVALID_ARG;
    }

    rt->base        = base;
    rt->total_bytes = (size_t)hdr->total_file_bytes;

    const q4_tensor_desc_t *dir = (const q4_tensor_desc_t *)(base + hdr->tensor_dir_off);
    size_t decode_floats_need = 0u;

    for (uint64_t i = 0ULL; i < hdr->tensor_count; i++) {
        q4_tensor_desc_t d;
        memcpy(&d, &dir[i], sizeof(d));
        if (d.byte_size == 0ULL || d.file_offset < (uint64_t)Q4DY_HEADER_BYTES ||
            d.file_offset > hdr->total_file_bytes ||
            d.byte_size > hdr->total_file_bytes - d.file_offset) {
            q4_dfly2_unload(ctx);
            return Q4_ERR_INVALID_ARG;
        }
        if (load_flags & Q4_DFLY2_LOAD_VERIFY_CRC) {
            if (d.crc32 == 0u) {
                q4_dfly2_unload(ctx);
                return Q4_ERR_INVALID_ARG;
            }
            uint32_t tcrc = dy_crc32_update(0u, base + d.file_offset, (size_t)d.byte_size);
            if (tcrc != d.crc32) {
                q4_dfly2_unload(ctx);
                return Q4_ERR_INVALID_ARG;
            }
        }
        if (d.tensor_id < Q4_DFLY2_TID_BASE ||
            d.tensor_id >= Q4_DFLY2_TID_BASE + Q4_DFLY2_TID_SLOTS) {
            q4_dfly2_unload(ctx);
            return Q4_ERR_INVALID_ARG;
        }
        q4_dfly2_tensor_ref_t *slot = NULL;
        if (d.layer_id == Q4_LAYER_GLOBAL) {
            slot = &rt->global_t[d.tensor_id - Q4_DFLY2_TID_BASE];
        } else if (d.layer_id < hdr->n_layers) {
            slot = &rt->layer_t[d.layer_id][d.tensor_id - Q4_DFLY2_TID_BASE];
        } else {
            q4_dfly2_unload(ctx);
            return Q4_ERR_INVALID_ARG;
        }
        if (slot->data != NULL) {
            /* Duplicate tensor descriptor -> fail-closed */
            q4_dfly2_unload(ctx);
            return Q4_ERR_INVALID_ARG;
        }

        uint32_t k_orig = (d.dims[0] > 0u) ? d.dims[0] : 1u;
        uint32_t n_rows = (d.n_dims >= 2u && d.dims[1] > 0u) ? d.dims[1] : 1u;
        uint64_t n_el   = (uint64_t)k_orig;
        for (uint32_t ax = 1u; ax < d.n_dims && ax < 4u; ax++) {
            if (d.dims[ax] > 0u) {
                if ((uint64_t)d.dims[ax] > (1ULL << 30) / n_el) {
                    q4_dfly2_unload(ctx);
                    return Q4_ERR_INVALID_ARG;
                }
                n_el *= (uint64_t)d.dims[ax];
            }
        }
        if (n_el == 0ULL || n_el > (1ULL << 30)) {
            q4_dfly2_unload(ctx);
            return Q4_ERR_INVALID_ARG;
        }
        if ((d.flags & Q4_TFLAG_K_ZERO_PADDED_256) && k_orig > 0xFFFFFE00u) {
            q4_dfly2_unload(ctx);
            return Q4_ERR_INVALID_ARG;
        }
        uint32_t k_cols = (d.flags & Q4_TFLAG_K_ZERO_PADDED_256)
                        ? ((k_orig + 255u) & ~255u) : k_orig;

        slot->data            = base + d.file_offset;
        slot->f32_ptr         = NULL;
        slot->n_rows          = n_rows;
        slot->k_cols          = k_cols;
        slot->k_orig          = k_orig;
        slot->n_elems         = (uint32_t)n_el;
        slot->flags           = d.flags;
        slot->fwht_seed       = d.fwht_seed;
        slot->qtype           = d.qtype;
        slot->fwht_block_size = d.fwht_block_size;
        slot->layout_mode     = d.layout_mode;
        slot->group_size      = d.group_size;
        slot->scale_exp_bias  = d.scale_exp_bias;
        slot->swizzle_id      = d.swizzle_id;

        if (dy_is_ctrl_scalar_tid(d.tensor_id)) {
            uint64_t elem_b = 0ULL;
            if (d.qtype == Q4_QT_F32) elem_b = 4ULL;
            else if (d.qtype == Q4_QT_BF16 || d.qtype == Q4_QT_F16) elem_b = 2ULL;
            else {
                q4_dfly2_unload(ctx);
                return Q4_ERR_INVALID_ARG;
            }
            if (d.byte_size < n_el * elem_b) {
                q4_dfly2_unload(ctx);
                return Q4_ERR_INVALID_ARG;
            }
            if (d.qtype == Q4_QT_F32 && (((uintptr_t)slot->data & 3u) == 0u)) {
                slot->f32_ptr = (const float *)slot->data;
            } else {
                const size_t al_ne = dy_align32((size_t)slot->n_elems);
                if (al_ne < (size_t)slot->n_elems ||
                    !dy_add_size(decode_floats_need, al_ne, &decode_floats_need) ||
                    decode_floats_need > (SIZE_MAX / sizeof(float))) {
                    q4_dfly2_unload(ctx);
                    return Q4_ERR_INVALID_ARG;
                }
            }
        } else {
            /* Validate payload byte_size for dense/quantized matrix tensors */
            if (d.layout_mode == Q4_LAYOUT_HVX_TILE32) {
                const size_t tb = q4_tile32_bytes(d.qtype, k_cols);
                const uint64_t nt = ((uint64_t)n_rows + 31ULL) >> 5;
                if (tb == 0u || nt == 0ULL || (uint64_t)tb > d.byte_size / nt) {
                    q4_dfly2_unload(ctx);
                    return Q4_ERR_INVALID_ARG;
                }
            } else if (d.layout_mode == Q4_LAYOUT_HVX_FITQ32) {
                q4_fitq_mat_hdr_t fhdr;
                if (d.byte_size > (uint64_t)UINT32_MAX ||
                    q4_fitq_read_validate_hdr(slot->data, (uint32_t)d.byte_size,
                                              n_rows, k_cols, &fhdr) != Q4_OK) {
                    q4_dfly2_unload(ctx);
                    return Q4_ERR_INVALID_ARG;
                }
            } else if (d.qtype == Q4_QT_HVX_P12_BF16) {
                if (q4_p12_validate_blob(slot->data, n_rows, k_cols, d.byte_size, NULL) != Q4_OK) {
                    q4_dfly2_unload(ctx);
                    return Q4_ERR_INVALID_ARG;
                }
            } else if (d.qtype == Q4_QT_F32) {
                if (d.byte_size < (uint64_t)n_rows * (uint64_t)k_cols * 4ULL) {
                    q4_dfly2_unload(ctx);
                    return Q4_ERR_INVALID_ARG;
                }
            } else if (d.qtype == Q4_QT_BF16 || d.qtype == Q4_QT_F16) {
                if (d.byte_size < (uint64_t)n_rows * (uint64_t)k_cols * 2ULL) {
                    q4_dfly2_unload(ctx);
                    return Q4_ERR_INVALID_ARG;
                }
            }
        }
    }

    if (dy_validate_required_tensors(rt) != Q4_OK) {
        q4_dfly2_unload(ctx);
        return Q4_ERR_INVALID_ARG;
    }

    /* Pre-decode BF16/F16 control & norm tensors once into persistent aligned pool
     * (using memcpy per uint16_t to stay UB-free even on odd d.file_offset). */
    if (decode_floats_need > 0u) {
        size_t pool_bytes = 0u;
        if (!dy_mul_size(decode_floats_need, sizeof(float), &pool_bytes)) {
            q4_dfly2_unload(ctx);
            return Q4_ERR_INVALID_ARG;
        }
        rt->ctrl_f32_pool = (float *)dy_alloc128(pool_bytes);
        if (!rt->ctrl_f32_pool) {
            q4_dfly2_unload(ctx);
            return Q4_ERR_INTERNAL;
        }
        rt->ctrl_f32_floats = decode_floats_need;
        size_t off = 0u;
        for (uint32_t s = 0u; s < Q4_DFLY2_TID_SLOTS; s++) {
            q4_dfly2_tensor_ref_t *r = &rt->global_t[s];
            if (!r->data || r->f32_ptr || !dy_is_ctrl_scalar_tid(Q4_DFLY2_TID_BASE + s)) continue;
            float *dst = rt->ctrl_f32_pool + off;
            if (r->qtype == Q4_QT_BF16) {
                for (uint32_t k = 0u; k < r->n_elems; k++) {
                    uint16_t bits = 0u;
                    memcpy(&bits, r->data + (size_t)k * 2u, 2u);
                    dst[k] = q4_bf16_to_f32_bits(bits);
                }
            } else if (r->qtype == Q4_QT_F16) {
                for (uint32_t k = 0u; k < r->n_elems; k++) {
                    uint16_t bits = 0u;
                    memcpy(&bits, r->data + (size_t)k * 2u, 2u);
                    dst[k] = q4_f16_to_f32_bits(bits);
                }
            } else {
                memcpy(dst, r->data, (size_t)r->n_elems * sizeof(float));
            }
            r->f32_ptr = dst;
            off += dy_align32((size_t)r->n_elems);
        }
        for (uint32_t l = 0u; l < hdr->n_layers; l++) {
            for (uint32_t s = 0u; s < Q4_DFLY2_TID_SLOTS; s++) {
                q4_dfly2_tensor_ref_t *r = &rt->layer_t[l][s];
                if (!r->data || r->f32_ptr || !dy_is_ctrl_scalar_tid(Q4_DFLY2_TID_BASE + s)) continue;
                float *dst = rt->ctrl_f32_pool + off;
                if (r->qtype == Q4_QT_BF16) {
                    for (uint32_t k = 0u; k < r->n_elems; k++) {
                        uint16_t bits = 0u;
                        memcpy(&bits, r->data + (size_t)k * 2u, 2u);
                        dst[k] = q4_bf16_to_f32_bits(bits);
                    }
                } else if (r->qtype == Q4_QT_F16) {
                    for (uint32_t k = 0u; k < r->n_elems; k++) {
                        uint16_t bits = 0u;
                        memcpy(&bits, r->data + (size_t)k * 2u, 2u);
                        dst[k] = q4_f16_to_f32_bits(bits);
                    }
                } else {
                    memcpy(dst, r->data, (size_t)r->n_elems * sizeof(float));
                }
                r->f32_ptr = dst;
                off += dy_align32((size_t)r->n_elems);
            }
        }
    }

    /* Precompute double-precision RoPE inverse frequencies (1M-safe Cody-Waite compatible) */
    const uint32_t half_r = hdr->rotary_dim >> 1;
    for (uint32_t p = 0u; p < half_r && p < 32u; p++) {
        rt->inv_freq[p] = pow(hdr->rope_theta, -(double)(2u * p) / (double)hdr->rotary_dim);
    }

    /* Lazy-allocate persistent sel_cache, arena, and mask embedding cache */
    size_t arena_fl = dy_layout_arena(hdr, NULL, NULL);
    size_t arena_bytes = 0u;
    if (arena_fl == 0u || !dy_mul_size(arena_fl, sizeof(float), &arena_bytes)) {
        q4_dfly2_unload(ctx);
        return Q4_ERR_INVALID_ARG;
    }
    dy_sel_cache_ext_t *sel_ext = (dy_sel_cache_ext_t *)dy_alloc128(sizeof(dy_sel_cache_ext_t));
    rt->sel_cache = sel_ext ? &sel_ext->base : NULL;
    rt->rsv_pad   = sel_ext ? Q4_DFLY2_SEL_EXT_TAG : 0u;
    rt->arena = (float *)dy_alloc128(arena_bytes);
    rt->mask_emb_f32 = (float *)dy_alloc128((size_t)hdr->hidden_size * sizeof(float));
    if (!rt->sel_cache || !rt->arena || !rt->mask_emb_f32) {
        q4_dfly2_unload(ctx);
        return Q4_ERR_INTERNAL;
    }
    rt->arena_floats = arena_fl;
    rt->loaded       = 1;
    return Q4_OK;
}

/* =========================================================================
 * 5. Embedding Loader, Target QSA KV Reader & GQA Cross-Attention
 * ========================================================================= */

static __attribute__((noinline)) int dy_mb_fetch_embd_row(
    q4_engine_ctx_t *ctx, uint32_t tok_id, uint32_t H, float *dst) {
    q4_miss_mailbox_t *mb = ctx ? ctx->miss_mb : NULL;
    if (!mb || H == 0u || H > Q4_HIDDEN_SIZE) return Q4_ERR_NOT_INIT;
    const size_t row_bytes = (size_t)H * sizeof(float);
    if (row_bytes > sizeof(mb->entries)) return Q4_ERR_INVALID_ARG;

    for (uint32_t w = 0u; w < Q4_MISS_BITMAP_WORDS; w++) {
        __atomic_store_n(&mb->host_ready_bitmap[w],   0ULL, __ATOMIC_RELAXED);
        __atomic_store_n(&mb->host_offload_bitmap[w], 0ULL, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&mb->host_err_count, 0u, __ATOMIC_RELAXED);
    q4_dcache_flush_inv(&mb->entries[0], row_bytes);
    q4_dcache_flush_inv(&mb->host_ack_seq, Q4_IPC_CACHELINE);

    mb->layer_id  = tok_id;
    mb->n_misses  = H;
    mb->n_hits    = 0u;
    mb->batch_k   = 1u;
    mb->req_flags = Q4_MB_FLAG_EMBD_FETCH;

    uint64_t req_seq = mb->dsp_req_seq + 1ULL;
    q4_dcache_clean(&mb->dsp_req_seq, Q4_IPC_CACHELINE);
    __atomic_store_n(&mb->dsp_req_seq, req_seq, __ATOMIC_RELEASE);
    q4_dcache_clean(&mb->dsp_req_seq, Q4_IPC_CACHELINE);

    if (ctx->host_kv_mb_fn) {
        int hrc = ctx->host_kv_mb_fn(ctx->host_kv_mb_user, mb);
        if (hrc != Q4_OK) return hrc;
        if (__atomic_load_n(&mb->host_err_count, __ATOMIC_ACQUIRE) > 0u) {
            return Q4_ERR_MISS_IO_FAIL;
        }
        memcpy(dst, &mb->entries[0], row_bytes);
        return Q4_OK;
    }

    const uint64_t wd_limit = q4_session_watchdog_limit(ctx->sess);
    const uint64_t wd_start = q4_read_pcycles();
    uint32_t spins = 0u;
    for (;;) {
        q4_dcache_invalidate(&mb->host_ack_seq, Q4_IPC_CACHELINE);
        if (__atomic_load_n(&mb->host_ack_seq, __ATOMIC_ACQUIRE) == req_seq) {
            break;
        }
        if (__atomic_load_n(&mb->host_err_count, __ATOMIC_ACQUIRE) > 0u) {
            return Q4_ERR_MISS_IO_FAIL;
        }
        if (q4_session_abort_requested(ctx->sess)) {
            return Q4_ERR_WATCHDOG;
        }
        if ((++spins & 0xFFFu) == 0u) {
            uint64_t now = q4_read_pcycles();
            if (now > wd_start && (now - wd_start) > wd_limit) {
                return Q4_ERR_WATCHDOG;
            }
        }
#ifdef __hexagon__
        __asm__ volatile("pause(#32)" ::: "memory");
#endif
    }
    if (__atomic_load_n(&mb->host_err_count, __ATOMIC_ACQUIRE) > 0u) {
        return Q4_ERR_MISS_IO_FAIL;
    }
    q4_dcache_invalidate(&mb->entries[0], row_bytes);
    memcpy(dst, &mb->entries[0], row_bytes);
    return Q4_OK;
}

static int dy_load_embd_row(q4_engine_ctx_t *ctx, uint32_t tok_id, uint32_t H, float *dst) {
    const q4_tensor_view_t *te = &ctx->global_t[Q4_TID_TOKEN_EMBD];
    if (te->data && te->k_cols == H) {
        if (tok_id >= te->n_rows) return Q4_ERR_INVALID_ARG;
        return q4_dequant_row_ref(te->qtype, te->layout_mode, te->flags & Q4_QMODE_MASK,
                                  te->scale_exp_bias, te->data, te->plane_off,
                                  tok_id, H, dst);
    }
    if (ctx->host_row_fn) {
        return ctx->host_row_fn(ctx->host_row_user, Q4_TID_TOKEN_EMBD, tok_id, dst, H);
    }
    if (ctx->miss_mb && H <= Q4_HIDDEN_SIZE) {
        return dy_mb_fetch_embd_row(ctx, tok_id, H, dst);
    }
    return Q4_ERR_NOT_INIT;
}

static uint32_t dy_resolve_qsa_sel(const q4_engine_ctx_t *ctx, uint32_t qsa_layer_id,
                                   uint32_t avail_kv, uint32_t *sel_scratch,
                                   const uint32_t **sel_ids_out) {
    *sel_ids_out = NULL;
    if (avail_kv == 0u) return 0u;

    const q4_dfly2_sel_cache_t *sc = ctx->dfly2.sel_cache;
    const int tap = dy_layer_to_tap(ctx, qsa_layer_id);

    if (tap >= 0 && sc && sc->committed_valid[tap] && sc->committed_n[tap] > 0u) {
        uint32_t cnt = 0u;
        const uint32_t n = sc->committed_n[tap];
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t id = sc->committed_ids[tap][i];
            if (id < avail_kv) sel_scratch[cnt++] = id;
        }
        if (cnt > 0u) {
            *sel_ids_out = sel_scratch;
            return cnt;
        }
    }

    if (avail_kv <= Q4_DFLY2_MAX_SEL_TOKS) {
        *sel_ids_out = NULL; /* Dense contiguous [0 .. avail_kv - 1] */
        return avail_kv;
    }

    /* Fallback if no sparse indices captured yet (e.g. immediately after TWO_PASS prefill):
     * most recent Q4_QSA_TOP_K_TOKENS window [avail_kv - 2048 .. avail_kv - 1]. */
    const uint32_t win = Q4_QSA_TOP_K_TOKENS;
    const uint32_t p0  = avail_kv - win;
    for (uint32_t i = 0u; i < win; i++) sel_scratch[i] = p0 + i;
    *sel_ids_out = sel_scratch;
    return win;
}

/* General-hd portable GQA cross-attention (used when hd != 256 in scaled unit tests;
 * production hd == 256, 16Q/2KV routes straight into 8T HVX q4_qsa_cross_attn_gqa8!). */
static void dy_cross_attn_general(q4_engine_ctx_t *ctx, uint32_t slot,
                                  uint32_t n_hq, uint32_t n_hkv, uint32_t hd,
                                  const float *q_heads, uint32_t q_cnt,
                                  const float *v_center,
                                  const uint32_t *sel_ids, uint32_t n_ctx,
                                  const float *k_local, const float *v_local, uint32_t n_local,
                                  float scale, int use_ref,
                                  float *kv_k_tmp, float *kv_v_tmp,
                                  float *out_heads) {
    if (hd == Q4_QSA_HEAD_DIM && n_hq == Q4_QSA_HEADS_Q && n_hkv == Q4_QSA_HEADS_KV) {
        q4_qsa_cross_attn_gqa8(ctx, slot, q_heads, q_cnt, v_center,
                               sel_ids, n_ctx, k_local, v_local, n_local,
                               scale, use_ref, out_heads);
        return;
    }

    const uint32_t gqa = n_hq / n_hkv;
    const uint32_t o_in = n_hq * hd;
    for (uint32_t q = 0u; q < q_cnt; q++) {
        const float *qb = q_heads + (size_t)q * o_in;
        float       *ob = out_heads + (size_t)q * o_in;
        for (uint32_t h = 0u; h < n_hq; h++) {
            const uint32_t kh = h / gqa;
            const float *qh = qb + (size_t)h * hd;
            float       *oh = ob + (size_t)h * hd;
            memset(oh, 0, (size_t)hd * sizeof(float));
            float m = -FLT_MAX;
            float l = 0.0f;

            /* Target QSA context KV */
            for (uint32_t i = 0u; i < n_ctx; i++) {
                const uint32_t pos = sel_ids ? sel_ids[i] : i;
                if (ctx->host_kv_load_fn) {
                    (void)ctx->host_kv_load_fn(ctx->host_kv_user, slot, pos, kh, kv_k_tmp, kv_v_tmp);
                } else {
                    memset(kv_k_tmp, 0, (size_t)hd * sizeof(float));
                    memset(kv_v_tmp, 0, (size_t)hd * sizeof(float));
                }
                float dot = 0.0f;
                for (uint32_t d = 0u; d < hd; d++) dot += qh[d] * kv_k_tmp[d];
                float s = dot * scale;
                if (s > m) {
                    float ep = (m == -FLT_MAX) ? 0.0f : expf(m - s);
                    l = l * ep + 1.0f;
                    for (uint32_t d = 0u; d < hd; d++) oh[d] = oh[d] * ep + kv_v_tmp[d];
                    m = s;
                } else if (m != -FLT_MAX) {
                    float p = expf(s - m);
                    l += p;
                    for (uint32_t d = 0u; d < hd; d++) oh[d] += p * kv_v_tmp[d];
                }
            }

            /* Local intra-block KV */
            if (k_local && v_local) {
                for (uint32_t i = 0u; i < n_local; i++) {
                    const float *kl = k_local + ((size_t)i * n_hkv + kh) * hd;
                    const float *vl = v_local + ((size_t)i * n_hkv + kh) * hd;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < hd; d++) dot += qh[d] * kl[d];
                    float s = dot * scale;
                    if (s > m) {
                        float ep = (m == -FLT_MAX) ? 0.0f : expf(m - s);
                        l = l * ep + 1.0f;
                        for (uint32_t d = 0u; d < hd; d++) oh[d] = oh[d] * ep + vl[d];
                        m = s;
                    } else if (m != -FLT_MAX) {
                        float p = expf(s - m);
                        l += p;
                        for (uint32_t d = 0u; d < hd; d++) oh[d] += p * vl[d];
                    }
                }
            }

            const float inv_l = (l > 0.0f && isfinite(l)) ? (1.0f / l) : 0.0f;
            for (uint32_t d = 0u; d < hd; d++) oh[d] *= inv_l;
        }
    }
}

static const float *dy_load_v_center(const q4_engine_ctx_t *ctx, uint32_t qsa_layer_id,
                                     uint32_t kv_out, float *v_center_buf) {
    if (!ctx || qsa_layer_id >= Q4_MAX_LAYERS_TOTAL || !v_center_buf) return NULL;
    const q4_tensor_view_t *vc = &ctx->layer_t[qsa_layer_id][Q4_TID_KV_V_CENTER];
    if (!vc->data) return NULL;
    if (q4_tensor_load_f32(vc, v_center_buf, kv_out) == Q4_OK) return v_center_buf;
    return NULL;
}

/* =========================================================================
 * 6. Stage-B Top-M Shortlist & Stage-C Exact Row Rerank + Grammar Mask
 * ========================================================================= */

static void dy_insert_top_m(uint32_t *ids, float *scores, uint32_t *cnt,
                            uint32_t cap, uint32_t vid, float sc) {
    uint32_t n = *cnt;
    if (n < cap) {
        uint32_t pos = n;
        while (pos > 0u &&
               (sc > scores[pos - 1u] || (sc == scores[pos - 1u] && vid < ids[pos - 1u]))) {
            scores[pos] = scores[pos - 1u];
            ids[pos]    = ids[pos - 1u];
            pos--;
        }
        scores[pos] = sc;
        ids[pos]    = vid;
        *cnt        = n + 1u;
        return;
    }
    if (sc < scores[cap - 1u] || (sc == scores[cap - 1u] && vid >= ids[cap - 1u])) return;
    uint32_t pos = cap - 1u;
    while (pos > 0u &&
           (sc > scores[pos - 1u] || (sc == scores[pos - 1u] && vid < ids[pos - 1u]))) {
        scores[pos] = scores[pos - 1u];
        ids[pos]    = ids[pos - 1u];
        pos--;
    }
    scores[pos] = sc;
    ids[pos]    = vid;
}

/* Exact full-vocab top-M fallback when W_2bit is absent or H != 2048. */
static int dy_stage_b_shortlist_exact_fallback(q4_engine_ctx_t *ctx,
                                               const q4_tensor_view_t *w_full,
                                               const float *z_b_draft, uint32_t ndraft,
                                               uint32_t shortlist_m, uint32_t step_flags,
                                               uint32_t *cand_ids_out, float *cand_scores_out,
                                               uint32_t *cand_cnt_out) {
    if (!ctx || !w_full || !w_full->data || !z_b_draft) return Q4_ERR_NOT_INIT;
    const uint32_t V = w_full->n_rows;
    if (V == 0u) return Q4_ERR_INVALID_ARG;
    const uint32_t cap = (shortlist_m < V) ? shortlist_m : V;
    const uint64_t *gmask = ctx->active_grammar_mask;
    const uint8_t   gpos0 = ctx->active_grammar_mask_pos0_only;

    /* Chunk rows in 256-row blocks to keep temporary memory tiny (256 * 7 * 4 = 7 KiB!) */
    float *chunk_y = (float *)dy_alloc128((size_t)ndraft * 256u * sizeof(float));
    if (!chunk_y) return Q4_ERR_INTERNAL;

    for (uint32_t r = 0u; r < ndraft; r++) cand_cnt_out[r] = 0u;

    for (uint32_t v0 = 0u; v0 < V; v0 += 256u) {
        const uint32_t vn = (v0 + 256u <= V) ? 256u : (V - v0);
        q4_linear_f32(ctx, w_full, z_b_draft, ndraft, v0, vn, step_flags, chunk_y, 256u);
        for (uint32_t r = 0u; r < ndraft; r++) {
            const float *yr = chunk_y + (size_t)r * 256u;
            uint32_t *ids_r = cand_ids_out + (size_t)r * shortlist_m;
            float    *scs_r = cand_scores_out + (size_t)r * shortlist_m;
            for (uint32_t j = 0u; j < vn; j++) {
                const uint32_t vid = v0 + j;
                if (!q4_gmask_row_allow(gmask, gpos0, r, vid)) continue;
                dy_insert_top_m(ids_r, scs_r, &cand_cnt_out[r], cap, vid, yr[j]);
            }
        }
    }

    /* EG-A5 zero-mask fail-safe: if any row had all tokens masked out, rerun unmasked! */
    if (gmask != NULL) {
        uint8_t was_empty[Q4_DFLY2_MAX_DRAFT];
        int any_empty = 0;
        for (uint32_t r = 0u; r < ndraft; r++) {
            was_empty[r] = (cand_cnt_out[r] == 0u) ? 1u : 0u;
            if (was_empty[r]) any_empty = 1;
        }
        if (any_empty) {
            for (uint32_t v0 = 0u; v0 < V; v0 += 256u) {
                const uint32_t vn = (v0 + 256u <= V) ? 256u : (V - v0);
                q4_linear_f32(ctx, w_full, z_b_draft, ndraft, v0, vn, step_flags, chunk_y, 256u);
                for (uint32_t r = 0u; r < ndraft; r++) {
                    if (!was_empty[r]) continue;
                    const float *yr = chunk_y + (size_t)r * 256u;
                    uint32_t *ids_r = cand_ids_out + (size_t)r * shortlist_m;
                    float    *scs_r = cand_scores_out + (size_t)r * shortlist_m;
                    for (uint32_t j = 0u; j < vn; j++) {
                        dy_insert_top_m(ids_r, scs_r, &cand_cnt_out[r], cap, v0 + j, yr[j]);
                    }
                }
            }
        }
    }

    free(chunk_y);
    return Q4_OK;
}

/* Compute exact softmax top-1 & top-2 probabilities over the M shortlisted candidates (or exact full V). */
static void dy_pick_top2_from_cands(const uint32_t *ids, const float *scores, uint32_t cnt,
                                    uint32_t *tok1_out, float *p1_out,
                                    uint32_t *tok2_out, float *p2_out) {
    if (cnt == 0u) {
        *tok1_out = 0u; *p1_out = 0.0f;
        *tok2_out = 0u; *p2_out = 0.0f;
        return;
    }
    uint32_t b1_id = ids[0], b2_id = ids[0];
    float    b1_sc = -FLT_MAX, b2_sc = -FLT_MAX;
    for (uint32_t i = 0u; i < cnt; i++) {
        float sc = scores[i];
        uint32_t id = ids[i];
        if (!isfinite(sc)) continue;
        if (sc > b1_sc || (sc == b1_sc && id < b1_id)) {
            b2_sc = b1_sc; b2_id = b1_id;
            b1_sc = sc;    b1_id = id;
        } else if (sc > b2_sc || (sc == b2_sc && id < b2_id)) {
            b2_sc = sc;    b2_id = id;
        }
    }
    if (b1_sc == -FLT_MAX) {
        *tok1_out = ids[0]; *p1_out = 0.0f;
        *tok2_out = ids[0]; *p2_out = 0.0f;
        return;
    }
    float z = 0.0f;
    for (uint32_t i = 0u; i < cnt; i++) {
        float d = scores[i] - b1_sc;
        if (isfinite(d) && d > -88.0f) z += expf(d);
    }
    float inv_z = (z > 0.0f && isfinite(z)) ? (1.0f / z) : 0.0f;
    *tok1_out = b1_id;
    *p1_out   = inv_z;
    *tok2_out = (b2_sc > -FLT_MAX) ? b2_id : b1_id;
    *p2_out   = (b2_sc > -FLT_MAX && (b2_sc - b1_sc) > -88.0f) ? (expf(b2_sc - b1_sc) * inv_z) : 0.0f;
}

/* Extract up to max_m <= 4 distinct top candidates + exact softmax probs for MFD root branching. */
static void dy_pick_topm_from_cands(const uint32_t *ids, const float *scores, uint32_t cnt,
                                    dy_root_topm_t *out) {
    if (!out) return;
    uint32_t m_lim = out->max_m;
    if (m_lim == 0u || m_lim > Q4_WAVE_TREE_MAX_BRANCHES) m_lim = Q4_WAVE_MFD_DEFAULT_BRANCHES;
    out->count = 0u;
    if (!ids || !scores || cnt == 0u) return;

    uint32_t best_id[Q4_WAVE_TREE_MAX_BRANCHES];
    float    best_sc[Q4_WAVE_TREE_MAX_BRANCHES];
    uint32_t n_found = 0u;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const float sc = scores[i];
        const uint32_t id = ids[i];
        if (!isfinite(sc)) continue;
        int dup = 0;
        for (uint32_t k = 0u; k < n_found; ++k) {
            if (best_id[k] == id) { dup = 1; break; }
        }
        if (dup) continue;
        uint32_t pos = n_found;
        while (pos > 0u &&
               (sc > best_sc[pos - 1u] || (sc == best_sc[pos - 1u] && id < best_id[pos - 1u]))) {
            if (pos < m_lim) {
                best_sc[pos] = best_sc[pos - 1u];
                best_id[pos] = best_id[pos - 1u];
            }
            pos--;
        }
        if (pos < m_lim) {
            best_sc[pos] = sc;
            best_id[pos] = id;
            if (n_found < m_lim) n_found++;
        }
    }
    if (n_found == 0u) return;
    float z = 0.0f;
    for (uint32_t i = 0u; i < cnt; ++i) {
        float d = scores[i] - best_sc[0];
        if (isfinite(d) && d > -88.0f) z += expf(d);
    }
    const float inv_z = (z > 0.0f && isfinite(z)) ? (1.0f / z) : 0.0f;
    out->count = n_found;
    for (uint32_t k = 0u; k < n_found; ++k) {
        out->tok[k] = best_id[k];
        float d = best_sc[k] - best_sc[0];
        out->prob[k] = (d > -88.0f) ? (expf(d) * inv_z) : 0.0f;
    }
}

/* Exact full-vocab argmax/top2 (+ optional top-M MFD root seeds) for Q4_DFLY2_DRAFT_EXACT_LMHEAD */
static int dy_exact_lm_head_1slot_ex(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_full,
                                     const float *z_row, uint32_t slot_idx, uint32_t step_flags,
                                     uint32_t *tok1_out, float *p1_out,
                                     uint32_t *tok2_out, float *p2_out,
                                     dy_root_topm_t *topm_out) {
    if (!ctx || !w_full || !w_full->data || !z_row) return Q4_ERR_NOT_INIT;
    const uint32_t V = w_full->n_rows;
    const uint64_t *gmask = ctx->active_grammar_mask;
    const uint8_t   gpos0 = ctx->active_grammar_mask_pos0_only;
    float *chunk_y = (float *)dy_alloc128(256u * sizeof(float));
    if (!chunk_y) return Q4_ERR_INTERNAL;

    uint32_t m_lim = (topm_out && topm_out->max_m > 0u && topm_out->max_m <= Q4_WAVE_TREE_MAX_BRANCHES)
                   ? topm_out->max_m : 2u;
    if (m_lim < 2u) m_lim = 2u;
    uint32_t best_id[Q4_WAVE_TREE_MAX_BRANCHES] = { 0u, 0u, 0u, 0u };
    float    best_sc[Q4_WAVE_TREE_MAX_BRANCHES] = { -FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX };
    uint32_t n_found = 0u;
    uint32_t allowed_cnt = 0u;

    for (uint32_t v0 = 0u; v0 < V; v0 += 256u) {
        const uint32_t vn = (v0 + 256u <= V) ? 256u : (V - v0);
        q4_linear_f32(ctx, w_full, z_row, 1u, v0, vn, step_flags, chunk_y, 256u);
        for (uint32_t j = 0u; j < vn; j++) {
            const uint32_t vid = v0 + j;
            if (!q4_gmask_row_allow(gmask, gpos0, slot_idx, vid)) continue;
            allowed_cnt++;
            const float sc = chunk_y[j];
            if (!isfinite(sc)) continue;
            uint32_t pos = n_found;
            while (pos > 0u &&
                   (sc > best_sc[pos - 1u] || (sc == best_sc[pos - 1u] && vid < best_id[pos - 1u]))) {
                if (pos < m_lim) {
                    best_sc[pos] = best_sc[pos - 1u];
                    best_id[pos] = best_id[pos - 1u];
                }
                pos--;
            }
            if (pos < m_lim) {
                best_sc[pos] = sc;
                best_id[pos] = vid;
                if (n_found < m_lim) n_found++;
            }
        }
    }

    if (allowed_cnt == 0u && gmask != NULL) {
        /* EG-A5 zero-mask fail-safe */
        for (uint32_t v0 = 0u; v0 < V; v0 += 256u) {
            const uint32_t vn = (v0 + 256u <= V) ? 256u : (V - v0);
            q4_linear_f32(ctx, w_full, z_row, 1u, v0, vn, step_flags, chunk_y, 256u);
            for (uint32_t j = 0u; j < vn; j++) {
                const uint32_t vid = v0 + j;
                const float sc = chunk_y[j];
                if (!isfinite(sc)) continue;
                uint32_t pos = n_found;
                while (pos > 0u &&
                       (sc > best_sc[pos - 1u] || (sc == best_sc[pos - 1u] && vid < best_id[pos - 1u]))) {
                    if (pos < m_lim) {
                        best_sc[pos] = best_sc[pos - 1u];
                        best_id[pos] = best_id[pos - 1u];
                    }
                    pos--;
                }
                if (pos < m_lim) {
                    best_sc[pos] = sc;
                    best_id[pos] = vid;
                    if (n_found < m_lim) n_found++;
                }
            }
        }
    }

    /* Second pass for exact softmax normalizer over allowed tokens */
    double z = 0.0;
    const float b1_sc = (n_found > 0u) ? best_sc[0] : -FLT_MAX;
    for (uint32_t v0 = 0u; v0 < V; v0 += 256u) {
        const uint32_t vn = (v0 + 256u <= V) ? 256u : (V - v0);
        q4_linear_f32(ctx, w_full, z_row, 1u, v0, vn, step_flags, chunk_y, 256u);
        for (uint32_t j = 0u; j < vn; j++) {
            const uint32_t vid = v0 + j;
            if (allowed_cnt > 0u && !q4_gmask_row_allow(gmask, gpos0, slot_idx, vid)) continue;
            float d = chunk_y[j] - b1_sc;
            if (isfinite(d) && d > -88.0f) z += (double)expf(d);
        }
    }

    free(chunk_y);
    float inv_z = (z > 0.0 && isfinite(z)) ? (float)(1.0 / z) : 0.0f;
    *tok1_out = (n_found > 0u) ? best_id[0] : 0u;
    *p1_out   = (n_found > 0u) ? inv_z : 0.0f;
    *tok2_out = (n_found > 1u) ? best_id[1] : *tok1_out;
    *p2_out   = (n_found > 1u && (best_sc[1] - b1_sc) > -88.0f) ? (expf(best_sc[1] - b1_sc) * inv_z) : 0.0f;
    if (topm_out) {
        const uint32_t cap = (topm_out->max_m > 0u && topm_out->max_m <= Q4_WAVE_TREE_MAX_BRANCHES)
                           ? topm_out->max_m : Q4_WAVE_MFD_DEFAULT_BRANCHES;
        topm_out->count = (n_found < cap) ? n_found : cap;
        for (uint32_t k = 0u; k < topm_out->count; ++k) {
            topm_out->tok[k] = best_id[k];
            float d = best_sc[k] - b1_sc;
            topm_out->prob[k] = (d > -88.0f) ? (expf(d) * inv_z) : 0.0f;
        }
    }
    return Q4_OK;
}

/* =========================================================================
 * 7. Shared Stage-B Attention & Variant-Specific Forward Passes
 * ========================================================================= */

static void dy_qsa_shared_attn_block(q4_engine_ctx_t *ctx,
                                     const q4_dfly2_rt_t *rt,
                                     const dy_arena_ptrs_t *ap,
                                     uint32_t layer_idx,
                                     const float *x_in,
                                     uint32_t avail_kv,
                                     uint32_t step_flags,
                                     float *block_out) {
    const q4_dfly2_header_t *hdr = &rt->hdr;
    const uint32_t B      = Q4_DFLY2_BLOCK_SIZE;
    const uint32_t H      = hdr->hidden_size;
    const uint32_t n_hq   = hdr->n_heads_q;
    const uint32_t n_hkv  = hdr->n_heads_kv;
    const uint32_t hd     = hdr->head_dim;
    const uint32_t rot_d  = hdr->rotary_dim;
    const uint32_t o_in   = n_hq * hd;
    const uint32_t q_out  = 2u * o_in;
    const uint32_t kv_out = n_hkv * hd;
    const float    eps    = hdr->rms_norm_eps;
    const float    scale  = (hdr->attn_scale > 0.0f) ? hdr->attn_scale : (1.0f / sqrtf((float)hd));
    const int      p1     = (hdr->norms_prefolded_plus_one == 0u) ? 1 : 0;
    const int      use_r  = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;

    const q4_dfly2_tensor_ref_t *wq  = dy_get_layer(rt, layer_idx, Q4_TID_DY_LAYER_Q_PROJ);
    const q4_dfly2_tensor_ref_t *wk  = dy_get_layer(rt, layer_idx, Q4_TID_DY_LAYER_K_PROJ);
    const q4_dfly2_tensor_ref_t *wv  = dy_get_layer(rt, layer_idx, Q4_TID_DY_LAYER_V_PROJ);
    const q4_dfly2_tensor_ref_t *wo  = dy_get_layer(rt, layer_idx, Q4_TID_DY_LAYER_O_PROJ);
    const q4_dfly2_tensor_ref_t *qn  = dy_get_layer(rt, layer_idx, Q4_TID_DY_LAYER_Q_NORM);
    const q4_dfly2_tensor_ref_t *kn  = dy_get_layer(rt, layer_idx, Q4_TID_DY_LAYER_K_NORM);

    /* Q + K + V projections across B=8 tokens */
    dy_linear(ctx, wq, x_in, B, step_flags, ap->q_full, q_out, NULL);
    dy_linear_pair(ctx, wk, ap->k_loc, kv_out, wv, ap->v_loc, kv_out, x_in, B, step_flags);

    /* Split interleaved [q(hd) | gate(hd)] per head, apply q_norm/k_norm + partial RoPE */
    for (uint32_t b = 0u; b < B; b++) {
        const float *qf_b = ap->q_full  + (size_t)b * q_out;
        float       *qh_b = ap->q_heads + (size_t)b * o_in;
        for (uint32_t h = 0u; h < n_hq; h++) {
            q4_rms_norm_f32(qh_b + (size_t)h * hd,
                            qf_b + (size_t)h * 2u * hd,
                            qn->f32_ptr, hd, eps, p1, use_r);
        }
        q4_rope_neox_apply_f32(qh_b, n_hq, hd, rot_d,
                               ap->rope_c + (size_t)b * 32u,
                               ap->rope_s + (size_t)b * 32u, use_r);

        float *kl_b = ap->k_loc + (size_t)b * kv_out;
        for (uint32_t kh = 0u; kh < n_hkv; kh++) {
            q4_rms_norm_f32(kl_b + (size_t)kh * hd,
                            kl_b + (size_t)kh * hd,
                            kn->f32_ptr, hd, eps, p1, use_r);
        }
        q4_rope_neox_apply_f32(kl_b, n_hkv, hd, rot_d,
                               ap->rope_c + (size_t)b * 32u,
                               ap->rope_s + (size_t)b * 32u, use_r);
    }

    /* Cross-attend into target upper-5 QSA KV + 8 bidirectional local intra-block KV pairs */
    const uint32_t qsa_lid = hdr->qsa_kv_layer_ids[layer_idx];
    const int      slot_i  = (qsa_lid < Q4_MAX_LAYERS_TOTAL) ? (int)ctx->qsa_slot[qsa_lid] : -1;
    const uint32_t slot    = (slot_i >= 0) ? (uint32_t)slot_i : 0u;
    const uint32_t *sel_ids = NULL;
    uint32_t n_ctx = (slot_i >= 0) ? dy_resolve_qsa_sel(ctx, qsa_lid, avail_kv, ap->sel_tmp, &sel_ids) : 0u;
    const float *v_center = (slot_i >= 0) ? dy_load_v_center(ctx, qsa_lid, kv_out, ap->v_center_buf) : NULL;

    dy_cross_attn_general(ctx, slot, n_hq, n_hkv, hd,
                          ap->q_heads, B, v_center, sel_ids, n_ctx,
                          ap->k_loc, ap->v_loc, B,
                          scale, use_r, ap->kv_k_tmp, ap->kv_v_tmp, ap->attn_out);

    /* Apply fused Qwen4 sigmoid output gate */
    if (hdr->flags & Q4DY_FLAG_USE_OUTPUT_GATE) {
        for (uint32_t b = 0u; b < B; b++) {
            const float *qf_b = ap->q_full   + (size_t)b * q_out;
            float       *ao_b = ap->attn_out + (size_t)b * o_in;
            for (uint32_t h = 0u; h < n_hq; h++) {
                const float *gt = qf_b + (size_t)(h * 2u + 1u) * hd;
                float       *ah = ao_b + (size_t)h * hd;
#ifdef __hexagon__
                if (!use_r && (hd & 31u) == 0u &&
                    (((uintptr_t)ah | (uintptr_t)gt) & 127u) == 0u) {
                    q4_hvx_sigmoid_mul_f32_v81(ah, ah, gt, hd);
                } else
#endif
                {
                    for (uint32_t d = 0u; d < hd; d++) {
                        ah[d] *= dy_sigmoid(gt[d]);
                    }
                }
            }
        }
    }

    dy_linear(ctx, wo, ap->attn_out, B, step_flags, block_out, H, NULL);
}

/* Shisuiki Native HC3 GatedResidual (exact match to shisuiki_reference_model.py:169-178) */
static void dy_hc3_read(q4_engine_ctx_t *ctx,
                        const q4_dfly2_rt_t *rt,
                        const dy_arena_ptrs_t *ap,
                        const float *hyper_h,
                        const q4_dfly2_tensor_ref_t *w_norm,
                        const q4_dfly2_tensor_ref_t *w_down,
                        const q4_dfly2_tensor_ref_t *w_up,
                        const q4_dfly2_tensor_ref_t *w_inj,
                        uint32_t step_flags,
                        float *mixed_out,
                        float *inj_out) {
    const q4_dfly2_header_t *hdr = &rt->hdr;
    const uint32_t B      = Q4_DFLY2_BLOCK_SIZE;
    const uint32_t H      = hdr->hidden_size;
    const uint32_t hc_dim = 3u * H;
    const uint32_t hc_lr  = w_down->n_rows;
    const float    eps    = hdr->rms_norm_eps;
    const int      p1     = (hdr->norms_prefolded_plus_one == 0u) ? 1 : 0;
    const int      use_r  = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const float    inv3   = 1.0f / 3.0f;

    /* 1. Grouped per-stream RMSNorm over 3 streams */
    for (uint32_t b = 0u; b < B; b++) {
        q4_grouped_rms_norm_f32(ap->normed_hc + (size_t)b * hc_dim,
                                hyper_h       + (size_t)b * hc_dim,
                                w_norm->f32_ptr, 3u, H, eps, p1, use_r);
    }

    /* 2. Low-rank bottleneck: w = silu(hc_down(normed) / 3.0) */
    dy_linear(ctx, w_down, ap->normed_hc, B, step_flags, ap->hc_lo_pad, hc_lr, NULL);
    const uint32_t n_lo = B * hc_lr;
#ifdef __hexagon__
    if (!use_r && (n_lo & 31u) == 0u && ((uintptr_t)ap->hc_lo_pad & 127u) == 0u) {
        q4_hvx_vec_scale_f32_v81(ap->hc_lo_pad, inv3, n_lo);
        q4_hvx_silu_f32_v81(ap->hc_lo_pad, ap->hc_lo_pad, n_lo);
    } else
#endif
    {
        for (uint32_t i = 0u; i < n_lo; i++) {
            ap->hc_lo_pad[i] = dy_silu(ap->hc_lo_pad[i] * inv3);
        }
    }

    /* 3. Up-projection with exact zero-padding when K_ZERO_PADDED_256 (192 -> 256) */
    if (w_up->k_cols > w_up->k_orig) {
        /* Pack padded rows in reverse order in-place inside hc_lo_pad (safe because kp > ko) */
        const uint32_t ko = w_up->k_orig;
        const uint32_t kp = w_up->k_cols;
        for (int b = (int)B - 1; b >= 0; b--) {
            float *dst = ap->hc_lo_pad + (size_t)b * kp;
            memmove(dst, ap->hc_lo_pad + (size_t)b * ko, (size_t)ko * sizeof(float));
            memset(dst + ko, 0, (size_t)(kp - ko) * sizeof(float));
        }
        q4_tensor_view_t tv_up;
        dy_make_view(w_up, &tv_up);
        q4_linear_f32(ctx, &tv_up, ap->hc_lo_pad, B, 0u, tv_up.n_rows,
                      step_flags, ap->w_up_buf, hc_dim);
    } else {
        dy_linear(ctx, w_up, ap->hc_lo_pad, B, step_flags, ap->w_up_buf, hc_dim, NULL);
    }

    /* 4. mixed[b, d] = (1/3) * sum_{c=0..2} sigmoid(w_up[b, c, d]) * normed[b, c, d] */
#ifdef __hexagon__
    if (!use_r && (H & 31u) == 0u &&
        (((uintptr_t)ap->w_up_buf | (uintptr_t)ap->normed_hc | (uintptr_t)mixed_out) & 127u) == 0u) {
        q4_hvx_sigmoid_mul_f32_v81(ap->w_up_buf, ap->normed_hc, ap->w_up_buf, B * hc_dim);
        for (uint32_t b = 0u; b < B; b++) {
            const float *ub = ap->w_up_buf + (size_t)b * hc_dim;
            float       *mb = mixed_out    + (size_t)b * H;
            q4_hvx_vec_add_f32_v81(mb, ub, ub + H, H);
            q4_hvx_vec_add_f32_v81(mb, mb, ub + 2u * H, H);
            q4_hvx_vec_scale_f32_v81(mb, inv3, H);
        }
    } else
#endif
    {
        for (uint32_t b = 0u; b < B; b++) {
            const float *nb = ap->normed_hc + (size_t)b * hc_dim;
            const float *ub = ap->w_up_buf  + (size_t)b * hc_dim;
            float       *mb = mixed_out     + (size_t)b * H;
            for (uint32_t d = 0u; d < H; d++) {
                float s0 = dy_sigmoid(ub[0u * H + d]) * nb[0u * H + d];
                float s1 = dy_sigmoid(ub[1u * H + d]) * nb[1u * H + d];
                float s2 = dy_sigmoid(ub[2u * H + d]) * nb[2u * H + d];
                mb[d] = (s0 + s1 + s2) * inv3;
            }
        }
    }

    /* 5. Optional block_inject_weight: inj[b, c] = 2.0 * sigmoid(raw / 3.0) */
    if (inj_out && w_inj && w_inj->data) {
        dy_linear(ctx, w_inj, ap->normed_hc, B, step_flags, inj_out, 4u, NULL);
        for (uint32_t b = 0u; b < B; b++) {
            float *ij = inj_out + (size_t)b * 4u;
            ij[0] = 2.0f * dy_sigmoid(ij[0] * inv3);
            ij[1] = 2.0f * dy_sigmoid(ij[1] * inv3);
            ij[2] = 2.0f * dy_sigmoid(ij[2] * inv3);
            ij[3] = 0.0f;
        }
    }
}

static void dy_hc3_write(float *hyper_h, const float *block_out, const float *inj,
                         uint32_t H, int use_r) {
    const uint32_t hc_dim = 3u * H;
    (void)use_r;
#ifdef __hexagon__
    if (!use_r && (H & 31u) == 0u &&
        (((uintptr_t)hyper_h | (uintptr_t)block_out) & 127u) == 0u) {
        for (uint32_t b = 0u; b < Q4_DFLY2_BLOCK_SIZE; b++) {
            const float *bo = block_out + (size_t)b * H;
            const float *ij = inj       + (size_t)b * 4u;
            float       *hh = hyper_h   + (size_t)b * hc_dim;
            q4_hvx_vec_axpy_f32_v81(hh + 0u * H, bo, ij[0], H);
            q4_hvx_vec_axpy_f32_v81(hh + 1u * H, bo, ij[1], H);
            q4_hvx_vec_axpy_f32_v81(hh + 2u * H, bo, ij[2], H);
        }
        return;
    }
#endif
    for (uint32_t b = 0u; b < Q4_DFLY2_BLOCK_SIZE; b++) {
        const float *bo = block_out + (size_t)b * H;
        const float *ij = inj       + (size_t)b * 4u;
        float       *hh = hyper_h   + (size_t)b * hc_dim;
        const float g0 = ij[0], g1 = ij[1], g2 = ij[2];
        for (uint32_t d = 0u; d < H; d++) {
            hh[0u * H + d] += bo[d] * g0;
            hh[1u * H + d] += bo[d] * g1;
            hh[2u * H + d] += bo[d] * g2;
        }
    }
}

/* Variant 2: SHISUIKI_DFLY2_R2_HC3_4L full Stage-A -> Stage-B -> Stage-C pass */
static int dy_forward_shisuiki(q4_engine_ctx_t *ctx,
                               const dy_arena_ptrs_t *ap,
                               uint32_t anchor_tok, uint32_t anchor_pos,
                               const float *anchor_emb, const float *prev_h_pre4,
                               uint32_t ndraft, uint32_t shortlist_m,
                               uint32_t step_flags, uint64_t draft_flags,
                               uint32_t *draft_toks_out, float *draft_probs_out,
                               q4_df2_top2_out_t *top2_out,
                               dy_root_topm_t *root_topm_out,
                               float *z_b_out, float *z_c_out) {
    q4_dfly2_rt_t *rt = &ctx->dfly2;
    const q4_dfly2_header_t *hdr = &rt->hdr;
    const uint32_t B       = Q4_DFLY2_BLOCK_SIZE;
    const uint32_t H       = hdr->hidden_size;
    const uint32_t hc_dim  = 3u * H;
    const uint32_t inter   = hdr->intermediate_size;
    const uint32_t c_inter = hdr->correction_inter_size;
    const uint32_t n_hq    = hdr->n_heads_q;
    const uint32_t n_hkv   = hdr->n_heads_kv;
    const uint32_t hd      = hdr->head_dim;
    const uint32_t rot_d   = hdr->rotary_dim;
    const uint32_t o_in    = n_hq * hd;
    const uint32_t kv_out  = n_hkv * hd;
    const uint32_t gqa     = n_hq / n_hkv;
    const float    eps     = hdr->rms_norm_eps;
    const float    scale   = (hdr->attn_scale > 0.0f) ? hdr->attn_scale : (1.0f / sqrtf((float)hd));
    const int      p1      = (hdr->norms_prefolded_plus_one == 0u) ? 1 : 0;
    const int      use_r   = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const uint32_t sb_flags = ((step_flags & Q4_STEP_FLAG_USE_HMX) && !use_r)
                            ? (step_flags | Q4_STEP_FLAG_HMX_DENSE_LOW_M) : step_flags;
    const uint32_t avail_kv = anchor_pos;

    /* Precompute RoPE sin/cos for slots 0..7 at positions anchor_pos + b */
    for (uint32_t b = 0u; b < B; b++) {
        int32_t bp = (int32_t)(anchor_pos + b);
        q4_rope_neox_sincos_f32(rot_d, rt->inv_freq, bp, bp, bp, 0,
                                ap->rope_c + (size_t)b * 32u,
                                ap->rope_s + (size_t)b * 32u, use_r);
    }

    /* ---- STAGE A: 4->3 HC3 Ingress (shisuiki_reference_model.py:252-291) ---- */
    {
        const q4_dfly2_tensor_ref_t *pn_e  = dy_get_global(rt, Q4_TID_DY_STAGE_A_PRE_NORM_E);
        const q4_dfly2_tensor_ref_t *pn_h  = dy_get_global(rt, Q4_TID_DY_STAGE_A_PRE_NORM_H);
        const q4_dfly2_tensor_ref_t *fc_e  = dy_get_global(rt, Q4_TID_DY_STAGE_A_FC_EMBED);
        const q4_dfly2_tensor_ref_t *fc_h  = dy_get_global(rt, Q4_TID_DY_STAGE_A_FC_HIDDEN);
        const q4_dfly2_tensor_ref_t *b3_dn = dy_get_global(rt, Q4_TID_DY_STAGE_A_B3_DOWN);
        const q4_dfly2_tensor_ref_t *b3_up = dy_get_global(rt, Q4_TID_DY_STAGE_A_B3_UP);
        const q4_dfly2_tensor_ref_t *s0_g  = dy_get_global(rt, Q4_TID_DY_STAGE_A_SLOT0_GATE);
        const q4_dfly2_tensor_ref_t *m_emb = dy_get_global(rt, Q4_TID_DY_STAGE_A_MASK_EMB);
        const q4_dfly2_tensor_ref_t *sl_g  = dy_get_global(rt, Q4_TID_DY_STAGE_A_SLOT_GATE);

        q4_rms_norm_f32(ap->e_n, anchor_emb, pn_e->f32_ptr, H, eps, p1, use_r);
        dy_linear(ctx, fc_e, ap->e_n, 1u, step_flags, ap->sa_e_proj, H, NULL);

        q4_grouped_rms_norm_f32(ap->sa_h4_norm, prev_h_pre4, pn_h->f32_ptr, 4u, H, eps, p1, use_r);
        dy_linear(ctx, fc_h, ap->sa_h4_norm, 4u, sb_flags, ap->sa_h4_proj, H, NULL);

        /* b3 low-rank adapter: b3_up(silu(b3_down(h4_proj[3]))) -> [3, H] */
        dy_linear(ctx, b3_dn, ap->sa_h4_proj + 3u * H, 1u, step_flags, ap->sa_b3_lo, b3_dn->n_rows, NULL);
#ifdef __hexagon__
        if (!use_r && (b3_dn->n_rows & 31u) == 0u && ((uintptr_t)ap->sa_b3_lo & 127u) == 0u) {
            q4_hvx_silu_f32_v81(ap->sa_b3_lo, ap->sa_b3_lo, b3_dn->n_rows);
        } else
#endif
        {
            for (uint32_t i = 0u; i < b3_dn->n_rows; i++) ap->sa_b3_lo[i] = dy_silu(ap->sa_b3_lo[i]);
        }
        dy_linear(ctx, b3_up, ap->sa_b3_lo, 1u, step_flags, ap->sa_b3_up, hc_dim, NULL);

        /* h3_proj[c, d] = h4_proj[c, d] + b3_up[c, d] (accumulated into sa_b3_up) */
#ifdef __hexagon__
        if (!use_r && (hc_dim & 31u) == 0u &&
            (((uintptr_t)ap->sa_b3_up | (uintptr_t)ap->sa_h4_proj) & 127u) == 0u) {
            q4_hvx_vec_add_f32_v81(ap->sa_b3_up, ap->sa_b3_up, ap->sa_h4_proj, hc_dim);
        } else
#endif
        {
            for (uint32_t i = 0u; i < hc_dim; i++) {
                ap->sa_b3_up[i] += ap->sa_h4_proj[i];
            }
        }

        /* Slot 0: anchor_emb + slot0_gate[c, d] * (e_proj[d] + h3_proj[c, d]) */
        for (uint32_t c = 0u; c < 3u; c++) {
            for (uint32_t d = 0u; d < H; d++) {
                const uint32_t idx = c * H + d;
                ap->hyper_h[idx] = anchor_emb[d] + s0_g->f32_ptr[idx] * (ap->sa_e_proj[d] + ap->sa_b3_up[idx]);
            }
        }
        /* Slots 1..7: mask_emb[s, c, d] + slot_gate[s, c, d] * h3_proj[c, d] */
        for (uint32_t s = 0u; s < B - 1u; s++) {
            float *dst = ap->hyper_h + (size_t)(s + 1u) * hc_dim;
            const float *me = m_emb->f32_ptr + (size_t)s * hc_dim;
            const float *sg = sl_g->f32_ptr  + (size_t)s * hc_dim;
            for (uint32_t i = 0u; i < hc_dim; i++) {
                dst[i] = me[i] + sg[i] * ap->sa_b3_up[i];
            }
        }
    }

    /* ---- STAGE B: 4 Native HC3 Decoder Layers ---- */
    for (uint32_t l = 0u; l < hdr->n_layers; l++) {
        /* Attn HC3 read -> QSA-shared attn -> HC3 write */
        dy_hc3_read(ctx, rt, ap, ap->hyper_h,
                    dy_get_layer(rt, l, Q4_TID_DY_LAYER_ATTN_HC_NORM),
                    dy_get_layer(rt, l, Q4_TID_DY_LAYER_ATTN_HC_DOWN),
                    dy_get_layer(rt, l, Q4_TID_DY_LAYER_ATTN_HC_UP),
                    dy_get_layer(rt, l, Q4_TID_DY_LAYER_ATTN_HC_INJECT),
                    sb_flags, ap->x_mixed, ap->inj_buf);
        dy_qsa_shared_attn_block(ctx, rt, ap, l, ap->x_mixed, avail_kv, sb_flags, ap->block_out);
        dy_hc3_write(ap->hyper_h, ap->block_out, ap->inj_buf, H, use_r);

        /* MLP HC3 read -> SwiGLU -> HC3 write */
        dy_hc3_read(ctx, rt, ap, ap->hyper_h,
                    dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_HC_NORM),
                    dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_HC_DOWN),
                    dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_HC_UP),
                    dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_HC_INJECT),
                    sb_flags, ap->x_mixed, ap->inj_buf);
        dy_linear_pair(ctx,
                       dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_GATE), ap->mlp_g, inter,
                       dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_UP),   ap->mlp_u, inter,
                       ap->x_mixed, B, sb_flags);
        const uint32_t n_bi = B * inter;
#ifdef __hexagon__
        if (!use_r && (n_bi & 31u) == 0u &&
            (((uintptr_t)ap->mlp_g | (uintptr_t)ap->mlp_u) & 127u) == 0u) {
            q4_hvx_silu_mul_f32_v81(ap->mlp_g, ap->mlp_u, n_bi);
        } else
#endif
        {
            for (uint32_t i = 0u; i < n_bi; i++) {
                ap->mlp_g[i] = dy_silu(ap->mlp_g[i]) * ap->mlp_u[i];
            }
        }
        dy_linear(ctx, dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_DOWN),
                  ap->mlp_g, B, sb_flags, ap->block_out, H, NULL);
        dy_hc3_write(ap->hyper_h, ap->block_out, ap->inj_buf, H, use_r);
    }

    /* Final HC3 collapse (no inject) -> h_B[B, H] & z_B[B, H] = final_out_norm(h_B) */
    dy_hc3_read(ctx, rt, ap, ap->hyper_h,
                dy_get_global(rt, Q4_TID_DY_FINAL_HC_NORM),
                dy_get_global(rt, Q4_TID_DY_FINAL_HC_DOWN),
                dy_get_global(rt, Q4_TID_DY_FINAL_HC_UP),
                NULL, sb_flags, ap->h_b, NULL);

    const q4_dfly2_tensor_ref_t *fout_norm = dy_get_global(rt, Q4_TID_DY_FINAL_OUT_NORM);
    for (uint32_t b = 0u; b < B; b++) {
        q4_rms_norm_f32(ap->z_b + (size_t)b * H,
                        ap->h_b + (size_t)b * H,
                        fout_norm->f32_ptr, H, eps, p1, use_r);
    }
    if (z_b_out) {
        memcpy(z_b_out, ap->z_b + (size_t)H, (size_t)ndraft * H * sizeof(float));
    }

    /* ---- 1x Batched Stage-B Top-M Shortlist across slots 1..ndraft ---- */
    const q4_tensor_view_t *w_full = &ctx->global_t[Q4_TID_OUTPUT_LM_HEAD];
    const q4_tensor_view_t *w_2bit = &ctx->global_t[Q4_TID_LM_HEAD_2BIT];
    const int exact_lm = ((draft_flags & Q4_DFLY2_DRAFT_EXACT_LMHEAD) != 0ULL) ? 1 : 0;
    const int skip_c   = ((draft_flags & Q4_DFLY2_DRAFT_SKIP_STAGE_C) != 0ULL) ? 1 : 0;
    const int have_lm  = (w_full->data != NULL && w_full->k_cols == H) ? 1 : 0;
    uint32_t cand_cnt[Q4_DFLY2_MAX_DRAFT];
    memset(cand_cnt, 0, sizeof(cand_cnt));
    rt->last_used_w2  = 0u;
    rt->last_has_conf = 0u;

    if (have_lm && !exact_lm) {
        int rc_sl = Q4_ERR_NOT_INIT;
        if (H == Q4_HIDDEN_SIZE && w_2bit->data != NULL &&
            w_2bit->qtype == Q4_QT_HVX_W2_LMHEAD &&
            w_2bit->layout_mode == Q4_LAYOUT_HVX_TILE128_W2 &&
            w_2bit->n_rows == w_full->n_rows && (w_full->n_rows & 127u) == 0u) {
            rc_sl = q4_lm_head_w2_shortlist_ids_only(
                ctx, w_2bit, ap->z_b + H, ndraft, step_flags, shortlist_m,
                ap->cand_ids, ap->cand_scores, cand_cnt);
            if (rc_sl == Q4_OK) rt->last_used_w2 = 1u;
        }
        if (rc_sl != Q4_OK) {
            rc_sl = dy_stage_b_shortlist_exact_fallback(
                ctx, w_full, ap->z_b + H, ndraft, shortlist_m, step_flags,
                ap->cand_ids, ap->cand_scores, cand_cnt);
            if (rc_sl != Q4_OK) return rc_sl;
        }
    }

    if (skip_c) {
        if (z_c_out) {
            memcpy(z_c_out, ap->z_b + (size_t)H, (size_t)ndraft * H * sizeof(float));
        }
        if (have_lm && draft_toks_out) {
            for (uint32_t s = 0u; s < ndraft; s++) {
                uint32_t t1 = 0u, t2 = 0u;
                float    p1v = 0.0f, p2v = 0.0f;
                const float *zs = ap->z_b + (size_t)(s + 1u) * H;
                if (exact_lm) {
                    int rce = dy_exact_lm_head_1slot_ex(ctx, w_full, zs, s, step_flags,
                                                        &t1, &p1v, &t2, &p2v,
                                                        (s == 0u) ? root_topm_out : NULL);
                    if (rce != Q4_OK) return rce;
                } else {
                    const uint32_t *cids = ap->cand_ids + (size_t)s * shortlist_m;
                    int rcr = q4_lm_head_rerank_rows_f32(ctx, w_full, zs, cids, cand_cnt[s],
                                                         step_flags, ap->rerank_scores);
                    if (rcr != Q4_OK) return rcr;
                    dy_pick_top2_from_cands(cids, ap->rerank_scores, cand_cnt[s], &t1, &p1v, &t2, &p2v);
                    if (s == 0u && root_topm_out) {
                        dy_pick_topm_from_cands(cids, ap->rerank_scores, cand_cnt[s], root_topm_out);
                    }
                }
                draft_toks_out[s] = t1;
                if (draft_probs_out) draft_probs_out[s] = p1v;
                if (top2_out) { top2_out->tok2[s] = t2; top2_out->p2[s] = p2v; }
            }
        }
        return Q4_OK;
    }

    /* ---- STAGE C: Hoisted Sequential AttentiveCorrection (L39 QSA + Block-Gated) ---- */
    const q4_dfly2_tensor_ref_t *c_enorm   = dy_get_global(rt, Q4_TID_DY_CORR_EMBED_NORM);
    const q4_dfly2_tensor_ref_t *c_hbnorm  = dy_get_global(rt, Q4_TID_DY_CORR_HIDDEN_NORM);
    const q4_dfly2_tensor_ref_t *c_hhnorm  = dy_get_global(rt, Q4_TID_DY_CORR_HIDDEN_HC_NORM);
    const q4_dfly2_tensor_ref_t *c_gh      = dy_get_global(rt, Q4_TID_DY_CORR_GATE_PROJ_H);
    const q4_dfly2_tensor_ref_t *c_uh      = dy_get_global(rt, Q4_TID_DY_CORR_UP_PROJ_H);
    const q4_dfly2_tensor_ref_t *c_ge      = dy_get_global(rt, Q4_TID_DY_CORR_GATE_PROJ_E);
    const q4_dfly2_tensor_ref_t *c_ue      = dy_get_global(rt, Q4_TID_DY_CORR_UP_PROJ_E);
    const q4_dfly2_tensor_ref_t *c_down    = dy_get_global(rt, Q4_TID_DY_CORR_DOWN_PROJ);
    const q4_dfly2_tensor_ref_t *c_qin     = dy_get_global(rt, Q4_TID_DY_CORR_Q_IN);
    const q4_dfly2_tensor_ref_t *c_kin     = dy_get_global(rt, Q4_TID_DY_CORR_K_IN);
    const q4_dfly2_tensor_ref_t *c_vin     = dy_get_global(rt, Q4_TID_DY_CORR_V_IN);
    const q4_dfly2_tensor_ref_t *c_oproj   = dy_get_global(rt, Q4_TID_DY_CORR_O_PROJ);
    const q4_dfly2_tensor_ref_t *c_qnorm   = dy_get_global(rt, Q4_TID_DY_CORR_Q_NORM);
    const q4_dfly2_tensor_ref_t *c_knorm   = dy_get_global(rt, Q4_TID_DY_CORR_K_NORM);
    const q4_dfly2_tensor_ref_t *c_bgate   = dy_get_global(rt, Q4_TID_DY_CORR_BLOCK_GATE);
    const q4_dfly2_tensor_ref_t *c_bgbias  = dy_get_global(rt, Q4_TID_DY_CORR_BLOCK_GATE_BIAS);
    const q4_dfly2_tensor_ref_t *c_brelb   = dy_get_global(rt, Q4_TID_DY_CORR_BLOCK_REL_BIAS);
    const q4_dfly2_tensor_ref_t *c_bsink   = dy_get_global(rt, Q4_TID_DY_CORR_BLOCK_SINK);

    /* Hoist 3-stream FFN projections ONCE across all B=8 slots */
    for (uint32_t b = 0u; b < B; b++) {
        q4_grouped_rms_norm_f32(ap->normed_hc + (size_t)b * hc_dim,
                                ap->hyper_h   + (size_t)b * hc_dim,
                                c_hhnorm->f32_ptr, 3u, H, eps, p1, use_r);
        q4_rms_norm_f32(ap->hb_n + (size_t)b * H,
                        ap->h_b  + (size_t)b * H,
                        c_hbnorm->f32_ptr, H, eps, p1, use_r);
    }
    dy_linear_pair(ctx, c_gh, ap->hoist_g, c_inter, c_uh, ap->hoist_u, c_inter,
                   ap->normed_hc, B, sb_flags);

    /* Resolve target L39 QSA selected indices ONCE for the 7-step loop */
    const uint32_t corr_lid = hdr->correction_kv_layer;
    const int      c_slot_i = (corr_lid < Q4_MAX_LAYERS_TOTAL) ? (int)ctx->qsa_slot[corr_lid] : -1;
    const uint32_t c_slot   = (c_slot_i >= 0) ? (uint32_t)c_slot_i : 0u;
    const uint32_t *c_sel   = NULL;
    const uint32_t c_n_ctx  = (c_slot_i >= 0) ? dy_resolve_qsa_sel(ctx, corr_lid, avail_kv, ap->sel_tmp, &c_sel) : 0u;
    const float *c_vcenter  = (c_slot_i >= 0) ? dy_load_v_center(ctx, corr_lid, kv_out, ap->v_center_buf) : NULL;

    /* Prime slot 0 intra-block (blk_k[0], blk_v[0]) using anchor_emb */
    q4_rms_norm_f32(ap->e_n, anchor_emb, c_enorm->f32_ptr, H, eps, p1, use_r);
    memcpy(ap->inp_2h,     ap->hb_n, (size_t)H * sizeof(float));
    memcpy(ap->inp_2h + H, ap->e_n,  (size_t)H * sizeof(float));
    dy_linear_pair(ctx, c_kin, ap->blk_k, kv_out, c_vin, ap->blk_v, kv_out,
                   ap->inp_2h, 1u, step_flags);
    for (uint32_t kh = 0u; kh < n_hkv; kh++) {
        q4_rms_norm_f32(ap->blk_k + (size_t)kh * hd, ap->blk_k + (size_t)kh * hd,
                        c_knorm->f32_ptr, hd, eps, p1, use_r);
    }
    q4_rope_neox_apply_f32(ap->blk_k, n_hkv, hd, rot_d, ap->rope_c, ap->rope_s, use_r);

    /* Sequential 7-step loop: slot = 1..ndraft */
    uint32_t prev_tok = anchor_tok;
    for (uint32_t slot = 1u; slot <= ndraft; slot++) {
        const float *e_prev_ptr = anchor_emb;
        if (slot > 1u) {
            int rce = dy_load_embd_row(ctx, prev_tok, H, ap->e_buf);
            if (rce != Q4_OK) return rce;
            e_prev_ptr = ap->e_buf;
        }
        q4_rms_norm_f32(ap->e_n, e_prev_ptr, c_enorm->f32_ptr, H, eps, p1, use_r);

        /* SwiGLU delta = down_proj(silu(gate_h[slot] + gate_e(e_n)) * (up_h[slot] + up_e(e_n))) */
        dy_linear_pair(ctx, c_ge, ap->sc_g, c_inter, c_ue, ap->sc_u, c_inter,
                       ap->e_n, 1u, step_flags);
        const float *gh_s = ap->hoist_g + (size_t)slot * c_inter;
        const float *uh_s = ap->hoist_u + (size_t)slot * c_inter;
#ifdef __hexagon__
        if (!use_r && (c_inter & 31u) == 0u &&
            (((uintptr_t)ap->sc_g | (uintptr_t)ap->sc_u |
              (uintptr_t)gh_s | (uintptr_t)uh_s) & 127u) == 0u) {
            q4_hvx_vec_add_f32_v81(ap->sc_g, gh_s, ap->sc_g, c_inter);
            q4_hvx_vec_add_f32_v81(ap->sc_u, uh_s, ap->sc_u, c_inter);
            q4_hvx_silu_mul_f32_v81(ap->sc_g, ap->sc_u, c_inter);
        } else
#endif
        {
            for (uint32_t i = 0u; i < c_inter; i++) {
                ap->sc_g[i] = dy_silu(gh_s[i] + ap->sc_g[i]) * (uh_s[i] + ap->sc_u[i]);
            }
        }
        dy_linear(ctx, c_down, ap->sc_g, 1u, step_flags, ap->sc_delta, H, NULL);

        /* AttentiveCorrection: inp = [hb_n[slot], e_n] */
        memcpy(ap->inp_2h,     ap->hb_n + (size_t)slot * H, (size_t)H * sizeof(float));
        memcpy(ap->inp_2h + H, ap->e_n,                     (size_t)H * sizeof(float));

        dy_linear(ctx, c_qin, ap->inp_2h, 1u, step_flags, ap->sc_q, o_in, NULL);
        for (uint32_t h = 0u; h < n_hq; h++) {
            q4_rms_norm_f32(ap->sc_q + (size_t)h * hd, ap->sc_q + (size_t)h * hd,
                            c_qnorm->f32_ptr, hd, eps, p1, use_r);
        }
        q4_rope_neox_apply_f32(ap->sc_q, n_hq, hd, rot_d,
                               ap->rope_c + (size_t)slot * 32u,
                               ap->rope_s + (size_t)slot * 32u, use_r);

        /* Target L39 QSA context attention (no output gate, no local KV here) */
        dy_cross_attn_general(ctx, c_slot, n_hq, n_hkv, hd,
                              ap->sc_q, 1u, c_vcenter, c_sel, c_n_ctx,
                              NULL, NULL, 0u,
                              scale, use_r, ap->kv_k_tmp, ap->kv_v_tmp, ap->sc_ao);

        /* Update causal intra-block KV cache at index `slot` */
        float *bk_s = ap->blk_k + (size_t)slot * kv_out;
        float *bv_s = ap->blk_v + (size_t)slot * kv_out;
        dy_linear_pair(ctx, c_kin, bk_s, kv_out, c_vin, bv_s, kv_out, ap->inp_2h, 1u, step_flags);
        for (uint32_t kh = 0u; kh < n_hkv; kh++) {
            q4_rms_norm_f32(bk_s + (size_t)kh * hd, bk_s + (size_t)kh * hd,
                            c_knorm->f32_ptr, hd, eps, p1, use_r);
        }
        q4_rope_neox_apply_f32(bk_s, n_hkv, hd, rot_d,
                               ap->rope_c + (size_t)slot * 32u,
                               ap->rope_s + (size_t)slot * 32u, use_r);

        /* Block-gated causal read over j = 0..slot with rel_bias, sink & tanh gate */
        dy_linear(ctx, c_bgate, ap->inp_2h, 1u, step_flags, ap->bg_logits, n_hq, NULL);
        const uint32_t bias_stride = c_brelb->k_orig ? c_brelb->k_orig : 16u;
        const uint32_t gbias_stride = c_bgbias->k_orig ? c_bgbias->k_orig : 16u;
        for (uint32_t h = 0u; h < n_hq; h++) {
            const uint32_t kh = h / gqa;
            const float *qh   = ap->sc_q  + (size_t)h * hd;
            float       *ao_h = ap->sc_ao + (size_t)h * hd;
            float logits_j[Q4_DFLY2_BLOCK_SIZE];
            const float sink_h = c_bsink->f32_ptr[h];
            float mx = sink_h;
            for (uint32_t j = 0u; j <= slot; j++) {
                const float *kj = ap->blk_k + ((size_t)j * n_hkv + kh) * hd;
                float dot = 0.0f;
#ifdef __hexagon__
                if (!use_r && (hd & 31u) == 0u &&
                    (((uintptr_t)qh | (uintptr_t)kj) & 127u) == 0u) {
                    dot = q4_hvx_dot_f32_f32_v81(qh, kj, hd);
                } else
#endif
                {
                    for (uint32_t d = 0u; d < hd; d++) dot += qh[d] * kj[d];
                }
                const uint32_t back = slot - j;
                float lj = dot * scale + c_brelb->f32_ptr[(size_t)h * bias_stride + back];
                logits_j[j] = lj;
                if (lj > mx) mx = lj;
            }
            float denom = expf(sink_h - mx);
            float probs_j[Q4_DFLY2_BLOCK_SIZE];
            for (uint32_t j = 0u; j <= slot; j++) {
                float e = expf(logits_j[j] - mx);
                probs_j[j] = e;
                denom += e;
            }
            const float inv_d = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
            const float gate_h = tanhf(ap->bg_logits[h] +
                                       c_bgbias->f32_ptr[(size_t)h * gbias_stride + slot]);
            const float g_scale = gate_h * inv_d;
            for (uint32_t j = 0u; j <= slot; j++) {
                const float pj = probs_j[j] * g_scale;
                const float *vj = ap->blk_v + ((size_t)j * n_hkv + kh) * hd;
#ifdef __hexagon__
                if (!use_r && (hd & 31u) == 0u &&
                    (((uintptr_t)ao_h | (uintptr_t)vj) & 127u) == 0u) {
                    q4_hvx_vec_axpy_f32_v81(ao_h, vj, pj, hd);
                } else
#endif
                {
                    for (uint32_t d = 0u; d < hd; d++) ao_h[d] += pj * vj[d];
                }
            }
        }

        /* Add o_proj(out) into sc_delta and apply shared final_out_norm(h_B[slot] + delta) */
        dy_linear(ctx, c_oproj, ap->sc_ao, 1u, step_flags, ap->block_out, H, NULL);
        const float *hb_s = ap->h_b + (size_t)slot * H;
#ifdef __hexagon__
        if (!use_r && (H & 31u) == 0u &&
            (((uintptr_t)ap->sc_delta | (uintptr_t)hb_s | (uintptr_t)ap->block_out) & 127u) == 0u) {
            q4_hvx_vec_add_f32_v81(ap->sc_delta, ap->sc_delta, ap->block_out, H);
            q4_hvx_vec_add_f32_v81(ap->sc_delta, ap->sc_delta, hb_s, H);
        } else
#endif
        {
            for (uint32_t d = 0u; d < H; d++) {
                ap->sc_delta[d] = hb_s[d] + ap->sc_delta[d] + ap->block_out[d];
            }
        }
        q4_rms_norm_f32(ap->sc_z, ap->sc_delta, fout_norm->f32_ptr, H, eps, p1, use_r);
        if (z_c_out) {
            memcpy(z_c_out + (size_t)(slot - 1u) * H, ap->sc_z, (size_t)H * sizeof(float));
        }

        /* Exact top-M row rerank (or full exact lm_head if Q4_DFLY2_DRAFT_EXACT_LMHEAD) */
        if (have_lm) {
            uint32_t t1 = 0u, t2 = 0u;
            float    p1v = 0.0f, p2v = 0.0f;
            const uint32_t s_idx = slot - 1u;
            if (exact_lm) {
                int rce = dy_exact_lm_head_1slot_ex(ctx, w_full, ap->sc_z, s_idx, step_flags,
                                                    &t1, &p1v, &t2, &p2v,
                                                    (s_idx == 0u) ? root_topm_out : NULL);
                if (rce != Q4_OK) return rce;
            } else {
                const uint32_t *cids = ap->cand_ids + (size_t)s_idx * shortlist_m;
                int rcr = q4_lm_head_rerank_rows_f32(ctx, w_full, ap->sc_z, cids, cand_cnt[s_idx],
                                                     step_flags, ap->rerank_scores);
                if (rcr != Q4_OK) return rcr;
                dy_pick_top2_from_cands(cids, ap->rerank_scores, cand_cnt[s_idx], &t1, &p1v, &t2, &p2v);
                if (s_idx == 0u && root_topm_out) {
                    dy_pick_topm_from_cands(cids, ap->rerank_scores, cand_cnt[s_idx], root_topm_out);
                }
            }
            if (draft_toks_out)  draft_toks_out[s_idx]  = t1;
            if (draft_probs_out) draft_probs_out[s_idx] = p1v;
            if (top2_out) { top2_out->tok2[s_idx] = t2; top2_out->p2[s_idx] = p2v; }
            prev_tok = t1;
        }
    }

    return Q4_OK;
}

/* Variant 1: AKTOR_DFLY2_QSA_5L full Stage-A -> 5L Stage-B -> Hoisted Stage-C + ConfidenceHead */
static int dy_forward_aktor(q4_engine_ctx_t *ctx,
                            const dy_arena_ptrs_t *ap,
                            uint32_t anchor_tok, uint32_t anchor_pos,
                            const float *anchor_emb, const float *prev_post_h,
                            const float *mask_emb_override,
                            uint32_t ndraft, uint32_t shortlist_m,
                            uint32_t step_flags, uint64_t draft_flags,
                            uint32_t *draft_toks_out, float *draft_probs_out,
                            q4_df2_top2_out_t *top2_out,
                            dy_root_topm_t *root_topm_out,
                            float *z_b_out, float *z_c_out) {
    q4_dfly2_rt_t *rt = &ctx->dfly2;
    const q4_dfly2_header_t *hdr = &rt->hdr;
    const uint32_t B       = Q4_DFLY2_BLOCK_SIZE;
    const uint32_t H       = hdr->hidden_size;
    const uint32_t inter   = hdr->intermediate_size;
    const uint32_t c_inter = hdr->correction_inter_size;
    const uint32_t n_hq    = hdr->n_heads_q;
    const uint32_t n_hkv   = hdr->n_heads_kv;
    const uint32_t hd      = hdr->head_dim;
    const uint32_t rot_d   = hdr->rotary_dim;
    const uint32_t o_in    = n_hq * hd;
    const uint32_t kv_out  = n_hkv * hd;
    const float    eps     = hdr->rms_norm_eps;
    const float    scale   = (hdr->attn_scale > 0.0f) ? hdr->attn_scale : (1.0f / sqrtf((float)hd));
    const int      p1      = (hdr->norms_prefolded_plus_one == 0u) ? 1 : 0;
    const int      use_r   = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const uint32_t sb_flags = ((step_flags & Q4_STEP_FLAG_USE_HMX) && !use_r)
                            ? (step_flags | Q4_STEP_FLAG_HMX_DENSE_LOW_M) : step_flags;
    const uint32_t avail_kv = anchor_pos;

    for (uint32_t b = 0u; b < B; b++) {
        int32_t bp = (int32_t)(anchor_pos + b);
        q4_rope_neox_sincos_f32(rot_d, rt->inv_freq, bp, bp, bp, 0,
                                ap->rope_c + (size_t)b * 32u,
                                ap->rope_s + (size_t)b * 32u, use_r);
    }

    /* ---- STAGE A: Slot0AnchorFusion (`mtp_fusion`) + Mask Embedding Fill ---- */
    {
        const q4_dfly2_tensor_ref_t *m_eh    = dy_get_global(rt, Q4_TID_DY_MTP_EH_PROJ);
        const q4_dfly2_tensor_ref_t *m_enorm = dy_get_global(rt, Q4_TID_DY_MTP_ENORM);
        const q4_dfly2_tensor_ref_t *m_hnorm = dy_get_global(rt, Q4_TID_DY_MTP_HNORM);
        const q4_dfly2_tensor_ref_t *m_gate  = dy_get_global(rt, Q4_TID_DY_MTP_GATE);

        q4_rms_norm_f32(ap->inp_2h,     anchor_emb,  m_enorm->f32_ptr, H, eps, p1, use_r);
        q4_rms_norm_f32(ap->inp_2h + H, prev_post_h, m_hnorm->f32_ptr, H, eps, p1, use_r);
        dy_linear(ctx, m_eh, ap->inp_2h, 1u, step_flags, ap->block_out, H, NULL);
        for (uint32_t d = 0u; d < H; d++) {
            ap->hyper_h[d] = anchor_emb[d] + m_gate->f32_ptr[d] * ap->block_out[d];
        }

        const float *mask_ptr = mask_emb_override;
        if (!mask_ptr) {
            if (!rt->mask_emb_valid || rt->mask_emb_tok != hdr->mask_token_id) {
                int rcm = dy_load_embd_row(ctx, hdr->mask_token_id, H, rt->mask_emb_f32);
                if (rcm != Q4_OK) {
                    /* Graceful zero mask fallback only if token_embd unavailable */
                    memset(rt->mask_emb_f32, 0, (size_t)H * sizeof(float));
                } else {
                    rt->mask_emb_tok   = hdr->mask_token_id;
                    rt->mask_emb_valid = 1u;
                }
            }
            mask_ptr = rt->mask_emb_f32;
        }
        for (uint32_t b = 1u; b < B; b++) {
            memcpy(ap->hyper_h + (size_t)b * H, mask_ptr, (size_t)H * sizeof(float));
        }
    }

    /* ---- STAGE B: 5 Flat QSA-Shared Layers [23, 27, 31, 35, 39] ---- */
    for (uint32_t l = 0u; l < hdr->n_layers; l++) {
        const q4_dfly2_tensor_ref_t *in_ln   = dy_get_layer(rt, l, Q4_TID_DY_LAYER_IN_LN);
        const q4_dfly2_tensor_ref_t *post_ln = dy_get_layer(rt, l, Q4_TID_DY_LAYER_POST_LN);

        for (uint32_t b = 0u; b < B; b++) {
            q4_rms_norm_f32(ap->x_mixed + (size_t)b * H,
                            ap->hyper_h + (size_t)b * H,
                            in_ln->f32_ptr, H, eps, p1, use_r);
        }
        dy_qsa_shared_attn_block(ctx, rt, ap, l, ap->x_mixed, avail_kv, sb_flags, ap->block_out);
#ifdef __hexagon__
        if (!use_r && ((B * H) & 31u) == 0u &&
            (((uintptr_t)ap->hyper_h | (uintptr_t)ap->block_out) & 127u) == 0u) {
            q4_hvx_vec_add_f32_v81(ap->hyper_h, ap->hyper_h, ap->block_out, B * H);
        } else
#endif
        {
            for (uint32_t i = 0u; i < B * H; i++) ap->hyper_h[i] += ap->block_out[i];
        }

        for (uint32_t b = 0u; b < B; b++) {
            q4_rms_norm_f32(ap->x_mixed + (size_t)b * H,
                            ap->hyper_h + (size_t)b * H,
                            post_ln->f32_ptr, H, eps, p1, use_r);
        }
        dy_linear_pair(ctx,
                       dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_GATE), ap->mlp_g, inter,
                       dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_UP),   ap->mlp_u, inter,
                       ap->x_mixed, B, sb_flags);
        const uint32_t n_bi = B * inter;
#ifdef __hexagon__
        if (!use_r && (n_bi & 31u) == 0u &&
            (((uintptr_t)ap->mlp_g | (uintptr_t)ap->mlp_u) & 127u) == 0u) {
            q4_hvx_silu_mul_f32_v81(ap->mlp_g, ap->mlp_u, n_bi);
        } else
#endif
        {
            for (uint32_t i = 0u; i < n_bi; i++) {
                ap->mlp_g[i] = dy_silu(ap->mlp_g[i]) * ap->mlp_u[i];
            }
        }
        dy_linear(ctx, dy_get_layer(rt, l, Q4_TID_DY_LAYER_MLP_DOWN),
                  ap->mlp_g, B, sb_flags, ap->block_out, H, NULL);
#ifdef __hexagon__
        if (!use_r && ((B * H) & 31u) == 0u &&
            (((uintptr_t)ap->hyper_h | (uintptr_t)ap->block_out) & 127u) == 0u) {
            q4_hvx_vec_add_f32_v81(ap->hyper_h, ap->hyper_h, ap->block_out, B * H);
        } else
#endif
        {
            for (uint32_t i = 0u; i < B * H; i++) ap->hyper_h[i] += ap->block_out[i];
        }
    }

    /* Pre-correction RMSNorm -> h_B[B, H] */
    const q4_dfly2_tensor_ref_t *pre_norm = dy_get_global(rt, Q4_TID_DY_PRE_CORR_NORM);
    for (uint32_t b = 0u; b < B; b++) {
        q4_rms_norm_f32(ap->h_b + (size_t)b * H,
                        ap->hyper_h + (size_t)b * H,
                        pre_norm->f32_ptr, H, eps, p1, use_r);
    }
    if (z_b_out) {
        memcpy(z_b_out, ap->h_b + (size_t)H, (size_t)ndraft * H * sizeof(float));
    }

    /* ---- 1x Batched Stage-B Top-M Shortlist across slots 1..ndraft ---- */
    const q4_tensor_view_t *w_full = &ctx->global_t[Q4_TID_OUTPUT_LM_HEAD];
    const q4_tensor_view_t *w_2bit = &ctx->global_t[Q4_TID_LM_HEAD_2BIT];
    const int exact_lm = ((draft_flags & Q4_DFLY2_DRAFT_EXACT_LMHEAD) != 0ULL) ? 1 : 0;
    const int skip_c   = ((draft_flags & Q4_DFLY2_DRAFT_SKIP_STAGE_C) != 0ULL) ? 1 : 0;
    const int have_lm  = (w_full->data != NULL && w_full->k_cols == H) ? 1 : 0;
    uint32_t cand_cnt[Q4_DFLY2_MAX_DRAFT];
    memset(cand_cnt, 0, sizeof(cand_cnt));
    rt->last_used_w2  = 0u;
    rt->last_has_conf = 0u;

    if (have_lm && !exact_lm) {
        int rc_sl = Q4_ERR_NOT_INIT;
        if (H == Q4_HIDDEN_SIZE && w_2bit->data != NULL &&
            w_2bit->qtype == Q4_QT_HVX_W2_LMHEAD &&
            w_2bit->layout_mode == Q4_LAYOUT_HVX_TILE128_W2 &&
            w_2bit->n_rows == w_full->n_rows && (w_full->n_rows & 127u) == 0u) {
            rc_sl = q4_lm_head_w2_shortlist_ids_only(
                ctx, w_2bit, ap->h_b + H, ndraft, step_flags, shortlist_m,
                ap->cand_ids, ap->cand_scores, cand_cnt);
            if (rc_sl == Q4_OK) rt->last_used_w2 = 1u;
        }
        if (rc_sl != Q4_OK) {
            rc_sl = dy_stage_b_shortlist_exact_fallback(
                ctx, w_full, ap->h_b + H, ndraft, shortlist_m, step_flags,
                ap->cand_ids, ap->cand_scores, cand_cnt);
            if (rc_sl != Q4_OK) return rc_sl;
        }
    }

    const q4_dfly2_tensor_ref_t *conf_w = dy_get_global(rt, Q4_TID_DY_CONF_WEIGHT);
    const q4_dfly2_tensor_ref_t *conf_b = dy_get_global(rt, Q4_TID_DY_CONF_BIAS);

    if (skip_c) {
        if (z_c_out) {
            memcpy(z_c_out, ap->h_b + (size_t)H, (size_t)ndraft * H * sizeof(float));
        }
        if (conf_w && conf_b) rt->last_has_conf = 1u;
        for (uint32_t s = 0u; s < ndraft; s++) {
            const float *hs = ap->h_b + (size_t)(s + 1u) * H;
            if (conf_w && conf_b) {
                float acc = conf_b->f32_ptr[0];
                for (uint32_t d = 0u; d < H; d++) acc += conf_w->f32_ptr[d] * hs[d];
                rt->last_conf_probs[s] = dy_sigmoid(acc);
            }
            if (have_lm && draft_toks_out) {
                uint32_t t1 = 0u, t2 = 0u;
                float    p1v = 0.0f, p2v = 0.0f;
                if (exact_lm) {
                    int rce = dy_exact_lm_head_1slot_ex(ctx, w_full, hs, s, step_flags,
                                                        &t1, &p1v, &t2, &p2v,
                                                        (s == 0u) ? root_topm_out : NULL);
                    if (rce != Q4_OK) return rce;
                } else {
                    const uint32_t *cids = ap->cand_ids + (size_t)s * shortlist_m;
                    int rcr = q4_lm_head_rerank_rows_f32(ctx, w_full, hs, cids, cand_cnt[s],
                                                         step_flags, ap->rerank_scores);
                    if (rcr != Q4_OK) return rcr;
                    dy_pick_top2_from_cands(cids, ap->rerank_scores, cand_cnt[s], &t1, &p1v, &t2, &p2v);
                    if (s == 0u && root_topm_out) {
                        dy_pick_topm_from_cands(cids, ap->rerank_scores, cand_cnt[s], root_topm_out);
                    }
                }
                draft_toks_out[s] = t1;
                if (draft_probs_out) draft_probs_out[s] = p1v;
                if (top2_out) { top2_out->tok2[s] = t2; top2_out->p2[s] = p2v; }
            }
        }
        return Q4_OK;
    }

    /* ---- STAGE C: Hoisted `h`-Half HiddenStatesCorrectionQSA (L39) + ConfidenceHead ---- */
    const q4_dfly2_tensor_ref_t *c_enorm = dy_get_global(rt, Q4_TID_DY_CORR_EMBED_NORM);
    const q4_dfly2_tensor_ref_t *c_hnorm = dy_get_global(rt, Q4_TID_DY_CORR_HIDDEN_NORM);
    const q4_dfly2_tensor_ref_t *c_gate  = dy_get_global(rt, Q4_TID_DY_CORR_GATE_PROJ);
    const q4_dfly2_tensor_ref_t *c_up    = dy_get_global(rt, Q4_TID_DY_CORR_UP_PROJ);
    const q4_dfly2_tensor_ref_t *c_down  = dy_get_global(rt, Q4_TID_DY_CORR_DOWN_PROJ);
    const q4_dfly2_tensor_ref_t *c_qin   = dy_get_global(rt, Q4_TID_DY_CORR_Q_IN);
    const q4_dfly2_tensor_ref_t *c_kin   = dy_get_global(rt, Q4_TID_DY_CORR_K_IN);
    const q4_dfly2_tensor_ref_t *c_vin   = dy_get_global(rt, Q4_TID_DY_CORR_V_IN);
    const q4_dfly2_tensor_ref_t *c_oproj = dy_get_global(rt, Q4_TID_DY_CORR_O_PROJ);
    const q4_dfly2_tensor_ref_t *c_qnorm = dy_get_global(rt, Q4_TID_DY_CORR_Q_NORM);
    const q4_dfly2_tensor_ref_t *c_knorm = dy_get_global(rt, Q4_TID_DY_CORR_K_NORM);

    /* Hoist hidden_norm + `h`-half (cols [H..2H)) of gate/up/q_in + ALL blk_k/blk_v ONCE! */
    for (uint32_t b = 0u; b < B; b++) {
        q4_rms_norm_f32(ap->hb_n + (size_t)b * H,
                        ap->h_b  + (size_t)b * H,
                        c_hnorm->f32_ptr, H, eps, p1, use_r);
    }
    dy_linear_col_slice(ctx, c_gate, ap->hb_n, B, H, H, step_flags, ap->hoist_g, 0);
    dy_linear_col_slice(ctx, c_up,   ap->hb_n, B, H, H, step_flags, ap->hoist_u, 0);
    dy_linear_col_slice(ctx, c_qin,  ap->hb_n, B, H, H, step_flags, ap->hoist_q, 0);

    dy_linear_pair(ctx, c_kin, ap->blk_k, kv_out, c_vin, ap->blk_v, kv_out,
                   ap->hb_n, B, sb_flags);
    for (uint32_t b = 0u; b < B; b++) {
        float *kb = ap->blk_k + (size_t)b * kv_out;
        for (uint32_t kh = 0u; kh < n_hkv; kh++) {
            q4_rms_norm_f32(kb + (size_t)kh * hd, kb + (size_t)kh * hd,
                            c_knorm->f32_ptr, hd, eps, p1, use_r);
        }
        q4_rope_neox_apply_f32(kb, n_hkv, hd, rot_d,
                               ap->rope_c + (size_t)b * 32u,
                               ap->rope_s + (size_t)b * 32u, use_r);
    }

    /* Resolve target L39 QSA selected indices ONCE */
    const uint32_t corr_lid = hdr->correction_kv_layer;
    const int      c_slot_i = (corr_lid < Q4_MAX_LAYERS_TOTAL) ? (int)ctx->qsa_slot[corr_lid] : -1;
    const uint32_t c_slot   = (c_slot_i >= 0) ? (uint32_t)c_slot_i : 0u;
    const uint32_t *c_sel   = NULL;
    const uint32_t c_n_ctx  = (c_slot_i >= 0) ? dy_resolve_qsa_sel(ctx, corr_lid, avail_kv, ap->sel_tmp, &c_sel) : 0u;
    const float *c_vcenter  = (c_slot_i >= 0) ? dy_load_v_center(ctx, corr_lid, kv_out, ap->v_center_buf) : NULL;

    if (conf_w && conf_b) rt->last_has_conf = 1u;

    uint32_t prev_tok = anchor_tok;
    for (uint32_t slot = 1u; slot <= ndraft; slot++) {
        const float *e_prev_ptr = anchor_emb;
        if (slot > 1u) {
            int rce = dy_load_embd_row(ctx, prev_tok, H, ap->e_buf);
            if (rce != Q4_OK) return rce;
            e_prev_ptr = ap->e_buf;
        }
        q4_rms_norm_f32(ap->e_n, e_prev_ptr, c_enorm->f32_ptr, H, eps, p1, use_r);

        /* Accumulate `e`-half (cols [0..H)) onto hoisted `h`-half! */
        memcpy(ap->sc_g, ap->hoist_g + (size_t)slot * c_inter, (size_t)c_inter * sizeof(float));
        memcpy(ap->sc_u, ap->hoist_u + (size_t)slot * c_inter, (size_t)c_inter * sizeof(float));
        memcpy(ap->sc_q, ap->hoist_q + (size_t)slot * o_in,    (size_t)o_in    * sizeof(float));
        dy_linear_col_slice(ctx, c_gate, ap->e_n, 1u, 0u, H, step_flags, ap->sc_g, 1);
        dy_linear_col_slice(ctx, c_up,   ap->e_n, 1u, 0u, H, step_flags, ap->sc_u, 1);
        dy_linear_col_slice(ctx, c_qin,  ap->e_n, 1u, 0u, H, step_flags, ap->sc_q, 1);

#ifdef __hexagon__
        if (!use_r && (c_inter & 31u) == 0u &&
            (((uintptr_t)ap->sc_g | (uintptr_t)ap->sc_u) & 127u) == 0u) {
            q4_hvx_silu_mul_f32_v81(ap->sc_g, ap->sc_u, c_inter);
        } else
#endif
        {
            for (uint32_t i = 0u; i < c_inter; i++) {
                ap->sc_g[i] = dy_silu(ap->sc_g[i]) * ap->sc_u[i];
            }
        }
        dy_linear(ctx, c_down, ap->sc_g, 1u, step_flags, ap->sc_delta, H, NULL);

        /* Causal AttentiveCorrectionQSA over [L39 K_sel, blk_k[0..slot]] */
        for (uint32_t h = 0u; h < n_hq; h++) {
            q4_rms_norm_f32(ap->sc_q + (size_t)h * hd, ap->sc_q + (size_t)h * hd,
                            c_qnorm->f32_ptr, hd, eps, p1, use_r);
        }
        q4_rope_neox_apply_f32(ap->sc_q, n_hq, hd, rot_d,
                               ap->rope_c + (size_t)slot * 32u,
                               ap->rope_s + (size_t)slot * 32u, use_r);

        dy_cross_attn_general(ctx, c_slot, n_hq, n_hkv, hd,
                              ap->sc_q, 1u, c_vcenter, c_sel, c_n_ctx,
                              ap->blk_k, ap->blk_v, slot + 1u,
                              scale, use_r, ap->kv_k_tmp, ap->kv_v_tmp, ap->sc_ao);
        dy_linear(ctx, c_oproj, ap->sc_ao, 1u, step_flags, ap->block_out, H, NULL);

        const float *hb_s = ap->h_b + (size_t)slot * H;
#ifdef __hexagon__
        if (!use_r && (H & 31u) == 0u &&
            (((uintptr_t)ap->sc_z | (uintptr_t)hb_s |
              (uintptr_t)ap->sc_delta | (uintptr_t)ap->block_out) & 127u) == 0u) {
            q4_hvx_vec_add_f32_v81(ap->sc_z, hb_s, ap->sc_delta, H);
            q4_hvx_vec_add_f32_v81(ap->sc_z, ap->sc_z, ap->block_out, H);
        } else
#endif
        {
            for (uint32_t d = 0u; d < H; d++) {
                ap->sc_z[d] = hb_s[d] + ap->sc_delta[d] + ap->block_out[d];
            }
        }
        if (z_c_out) {
            memcpy(z_c_out + (size_t)(slot - 1u) * H, ap->sc_z, (size_t)H * sizeof(float));
        }

        /* Detached ConfidenceHead: sigmoid(dot(w, h_C) + b) */
        const uint32_t s_idx = slot - 1u;
        if (conf_w && conf_b) {
            float acc = conf_b->f32_ptr[0];
            for (uint32_t d = 0u; d < H; d++) acc += conf_w->f32_ptr[d] * ap->sc_z[d];
            rt->last_conf_probs[s_idx] = dy_sigmoid(acc);
        }

        /* Exact top-M row rerank (or exact full lm_head) */
        if (have_lm) {
            uint32_t t1 = 0u, t2 = 0u;
            float    p1v = 0.0f, p2v = 0.0f;
            if (exact_lm) {
                int rce = dy_exact_lm_head_1slot_ex(ctx, w_full, ap->sc_z, s_idx, step_flags,
                                                    &t1, &p1v, &t2, &p2v,
                                                    (s_idx == 0u) ? root_topm_out : NULL);
                if (rce != Q4_OK) return rce;
            } else {
                const uint32_t *cids = ap->cand_ids + (size_t)s_idx * shortlist_m;
                int rcr = q4_lm_head_rerank_rows_f32(ctx, w_full, ap->sc_z, cids, cand_cnt[s_idx],
                                                     step_flags, ap->rerank_scores);
                if (rcr != Q4_OK) return rcr;
                dy_pick_top2_from_cands(cids, ap->rerank_scores, cand_cnt[s_idx], &t1, &p1v, &t2, &p2v);
                if (s_idx == 0u && root_topm_out) {
                    dy_pick_topm_from_cands(cids, ap->rerank_scores, cand_cnt[s_idx], root_topm_out);
                }
            }
            if (draft_toks_out)  draft_toks_out[s_idx]  = t1;
            if (draft_probs_out) draft_probs_out[s_idx] = p1v;
            if (top2_out) { top2_out->tok2[s_idx] = t2; top2_out->p2[s_idx] = p2v; }
            prev_tok = t1;
        }
    }

    return Q4_OK;
}

/* =========================================================================
 * 8. Public Block Reference & IPC Command Entrypoints
 * ========================================================================= */

static int dy_draft_block_internal(q4_engine_ctx_t *ctx,
                                   uint32_t anchor_tok, uint32_t anchor_pos,
                                   const float *anchor_emb_opt, const float *prev_h_opt,
                                   uint32_t ndraft, uint32_t shortlist_m,
                                   uint32_t step_flags, uint64_t draft_flags,
                                   uint32_t *draft_toks_out, float *draft_probs_out,
                                   q4_df2_top2_out_t *top2_out,
                                   dy_root_topm_t *root_topm_out,
                                   float *z_b_out, float *z_c_out, q4_prof_t *prof) {
    if (!ctx || !ctx->dfly2.loaded || !ctx->dfly2.arena) return Q4_ERR_NOT_INIT;
    const q4_dfly2_rt_t *rt = &ctx->dfly2;
    const q4_dfly2_header_t *hdr = &rt->hdr;
    const uint32_t H = hdr->hidden_size;

    if (ndraft == 0u) ndraft = hdr->n_draft_tokens;
    if (ndraft == 0u) return Q4_ERR_INVALID_ARG;
    if (ndraft > Q4_DFLY2_MAX_DRAFT) ndraft = Q4_DFLY2_MAX_DRAFT;
    if (shortlist_m == 0u) shortlist_m = Q4_DFLY2_DEFAULT_SHORTLIST_M;
    if (shortlist_m < Q4_DFLY2_MIN_SHORTLIST_M) shortlist_m = Q4_DFLY2_MIN_SHORTLIST_M;
    if (shortlist_m > Q4_DFLY2_MAX_SHORTLIST_M) shortlist_m = Q4_DFLY2_MAX_SHORTLIST_M;

    uint64_t c0 = q4_read_pcycles();
    dy_arena_ptrs_t ap;
    (void)dy_layout_arena(hdr, rt->arena, &ap);

    /* Resolve anchor embedding [H] */
    const float *anchor_emb = anchor_emb_opt;
    if (!anchor_emb) {
        int rce = dy_load_embd_row(ctx, anchor_tok, H, ap.e_buf);
        if (rce != Q4_OK) return rce;
        anchor_emb = ap.e_buf;
    }

    int rc = Q4_ERR_INVALID_ARG;
    if (hdr->variant_id == Q4_DFLY2_VARIANT_SHISUIKI_HC3_4L) {
        const float *ph4 = prev_h_opt;
        if (!ph4) {
            if (rt->sel_cache && rt->sel_cache->has_committed_r_trunk) {
                ph4 = rt->sel_cache->committed_r_trunk;
            } else {
                memset(ap.sa_h4_norm, 0, (size_t)4u * H * sizeof(float));
                ph4 = ap.sa_h4_norm;
            }
        }
        rc = dy_forward_shisuiki(ctx, &ap, anchor_tok, anchor_pos, anchor_emb, ph4,
                                 ndraft, shortlist_m, step_flags, draft_flags,
                                 draft_toks_out, draft_probs_out, top2_out,
                                 root_topm_out, z_b_out, z_c_out);
    } else if (hdr->variant_id == Q4_DFLY2_VARIANT_AKTOR_5L) {
        const float *ph1 = prev_h_opt;
        if (!ph1) {
            if (rt->sel_cache && rt->sel_cache->has_committed_post_h) {
                ph1 = rt->sel_cache->committed_post_h;
            } else {
                memset(ap.sa_h4_norm, 0, (size_t)H * sizeof(float));
                ph1 = ap.sa_h4_norm;
            }
        }
        rc = dy_forward_aktor(ctx, &ap, anchor_tok, anchor_pos, anchor_emb, ph1, NULL,
                              ndraft, shortlist_m, step_flags, draft_flags,
                              draft_toks_out, draft_probs_out, top2_out,
                              root_topm_out, z_b_out, z_c_out);
    }

    if (prof) prof->dflash2_pcycles += q4_read_pcycles() - c0;
    return rc;
}

int q4_dfly2_draft_block_ref(q4_engine_ctx_t *ctx,
                             uint32_t anchor_tok, uint32_t anchor_pos,
                             const float *anchor_emb_opt, const float *prev_h_opt,
                             uint32_t ndraft, uint32_t shortlist_m,
                             uint32_t step_flags, uint64_t draft_flags,
                             uint32_t *draft_toks_out, float *draft_probs_out,
                             q4_df2_top2_out_t *top2_out,
                             float *z_b_out, float *z_c_out, q4_prof_t *prof) {
    return dy_draft_block_internal(ctx, anchor_tok, anchor_pos, anchor_emb_opt, prev_h_opt,
                                   ndraft, shortlist_m, step_flags, draft_flags,
                                   draft_toks_out, draft_probs_out, top2_out, NULL,
                                   z_b_out, z_c_out, prof);
}

static int dy_prune_tree_l0_safe(const q4_wave_dspark_cfg_t *cfg,
                                 const q4_wave_l0_lut_t *l0_lut,
                                 const uint64_t l0_hot_bm[4],
                                 int32_t anchor_tok,
                                 uint32_t n_branches,
                                 const uint32_t *branch_lens,
                                 const int32_t *branch_tokens,
                                 const float *branch_confs,
                                 uint32_t recent_cold_misses,
                                 q4_wave_tree_plan_t *out_plan) {
#if DY_SPEC_WAVE_STRONG_LINK
    return q4_wave_prune_tree_l0_lut(cfg, l0_lut, l0_hot_bm, anchor_tok,
                                     n_branches, branch_lens, branch_tokens,
                                     branch_confs, recent_cold_misses, out_plan);
#else
    typedef int (*prune_fn_t)(const q4_wave_dspark_cfg_t *, const q4_wave_l0_lut_t *,
                              const uint64_t[4], int32_t, uint32_t, const uint32_t *,
                              const int32_t *, const float *, uint32_t, q4_wave_tree_plan_t *);
    prune_fn_t fn = q4_wave_prune_tree_l0_lut;
    if (fn != NULL) {
        return fn(cfg, l0_lut, l0_hot_bm, anchor_tok, n_branches, branch_lens,
                  branch_tokens, branch_confs, recent_cold_misses, out_plan);
    }
    /* Minimal standalone fallback packing when linked without q4_spec_wave.c in CI fuzz */
    memset(out_plan, 0, sizeof(*out_plan));
    out_plan->tokens[0] = anchor_tok;
    out_plan->parent[0] = Q4_WAVE_TREE_NO_PARENT;
    out_plan->branch_id[0] = Q4_WAVE_TREE_NO_PARENT;
    uint32_t idx = 1u;
    uint32_t max_d = 0u;
    uint32_t act_m = 0u;
    for (uint32_t m = 0u; m < n_branches && m < Q4_WAVE_TREE_MAX_BRANCHES; ++m) {
        uint32_t bl = branch_lens[m];
        if (bl > Q4_SPEC_WAVE_MAX_DRAFT) bl = Q4_SPEC_WAVE_MAX_DRAFT;
        uint32_t kept = 0u;
        for (uint32_t r = 0u; r < bl && idx < Q4_SPEC_WAVE_MAX_K; ++r) {
            out_plan->tokens[idx] = branch_tokens[(size_t)m * Q4_SPEC_WAVE_MAX_DRAFT + r];
            out_plan->parent[idx] = (r == 0u) ? 0u : (uint8_t)(idx - 1u);
            out_plan->branch_id[idx] = (uint8_t)m;
            idx++;
            kept++;
        }
        out_plan->kept_lens[m] = kept;
        if (kept > 0u) act_m++;
        if (kept > max_d) max_d = kept;
    }
    out_plan->chosen_m = act_m;
    out_plan->chosen_depth = max_d;
    out_plan->chosen_k = idx;
    return Q4_WAVE_OK;
#endif
}

/* V8 Live M=3 Multi-Future Drafting (1+3x5 -> K=16) Helper on top of DFly2 Zero-KV QSA:
 *   1. Runs primary DFly2 pass for anchor_tok to obtain branch 0 [d tokens] + top-M distinct
 *      root future seeds (r_0..r_{M-1}) with exact softmax probabilities.
 *   2. For each sibling root seed r_m (m = 1..M-1), drafts d-1 continuation tokens from
 *      position anchor_pos + 1 via DFly2 (0 extra KV RAM!).
 *   3. Invokes 2D Expert-Activation Footprint + optional 48 KiB L0 LUT cold-miss pruner
 *      (`q4_wave_prune_tree_l0_lut`) to emit a compact parent-indexed K <= 16 tree ready
 *      for TreeWY GDN verification and exact 0.000% TVD `q4_wave_verify_tree_exact`! */
static __attribute__((noinline)) int dy_draft_mfd_tree_impl(
        q4_engine_ctx_t *ctx,
        uint32_t anchor_tok, uint32_t anchor_pos,
        const float *anchor_emb_opt, const float *prev_h_opt,
        uint32_t n_branches, uint32_t branch_depth,
        uint32_t shortlist_m, uint32_t step_flags, uint64_t draft_flags,
        const q4_wave_dspark_cfg_t *dspark_cfg_opt,
        const q4_wave_l0_lut_t *l0_lut_opt,
        const uint64_t l0_hot_bm_opt[4],
        uint32_t recent_cold_misses,
        q4_wave_tree_plan_t *out_plan,
        q4_prof_t *prof) {
    if (!ctx || !ctx->dfly2.loaded || !ctx->dfly2.arena || !out_plan) {
        return Q4_ERR_INVALID_ARG;
    }
    if (n_branches == 0u) n_branches = Q4_WAVE_MFD_DEFAULT_BRANCHES;
    if (n_branches > Q4_WAVE_TREE_MAX_BRANCHES) n_branches = Q4_WAVE_TREE_MAX_BRANCHES;
    if (branch_depth == 0u) branch_depth = Q4_WAVE_MFD_DEFAULT_DEPTH;
    if (branch_depth > Q4_DFLY2_MAX_DRAFT) branch_depth = Q4_DFLY2_MAX_DRAFT;
    if (branch_depth > (Q4_SPEC_WAVE_MAX_K - 1u) / n_branches) {
        branch_depth = (Q4_SPEC_WAVE_MAX_K - 1u) / n_branches;
    }
    if (branch_depth == 0u) branch_depth = 1u;

    uint32_t b0_toks[Q4_DFLY2_MAX_DRAFT];
    float    b0_probs[Q4_DFLY2_MAX_DRAFT];
    memset(b0_toks, 0, sizeof(b0_toks));
    memset(b0_probs, 0, sizeof(b0_probs));

    dy_root_topm_t root_topm;
    memset(&root_topm, 0, sizeof(root_topm));
    root_topm.max_m = n_branches;

    const uint64_t base_dflags = draft_flags & ~Q4_DFLY2_DRAFT_MFD_TREE;
    int rc = dy_draft_block_internal(ctx, anchor_tok, anchor_pos, anchor_emb_opt, prev_h_opt,
                                     branch_depth, shortlist_m, step_flags, base_dflags,
                                     b0_toks, b0_probs, NULL, &root_topm, NULL, NULL, prof);
    if (rc != Q4_OK) return rc;

    uint32_t active_m = (root_topm.count > 0u) ? root_topm.count : 1u;
    if (active_m > n_branches) active_m = n_branches;

    uint32_t branch_lens[Q4_WAVE_TREE_MAX_BRANCHES];
    int32_t  branch_tokens[Q4_WAVE_TREE_MAX_BRANCHES * Q4_SPEC_WAVE_MAX_DRAFT];
    float    branch_confs[Q4_WAVE_TREE_MAX_BRANCHES * Q4_SPEC_WAVE_MAX_DRAFT];
    memset(branch_lens, 0, sizeof(branch_lens));
    memset(branch_tokens, 0, sizeof(branch_tokens));
    memset(branch_confs, 0, sizeof(branch_confs));

    /* Branch 0: primary future straight from Pass 0 */
    branch_lens[0] = branch_depth;
    for (uint32_t r = 0u; r < branch_depth; ++r) {
        branch_tokens[r] = (int32_t)b0_toks[r];
        branch_confs[r]  = (r == 0u && root_topm.count > 0u) ? root_topm.prob[0] : b0_probs[r];
    }

    /* Sibling futures m = 1..active_m-1: seed from distinct top-M root token r_m.
     * When active_grammar_mask_pos0_only is set, active_grammar_mask constrains ONLY
     * anchor_pos+1 (already applied on Pass 0 to produce root_topm); clear it during
     * sibling continuations so anchor_pos+2 is never falsely constrained by pos+1's mask! */
    const uint64_t *saved_gmask = ctx->active_grammar_mask;
    const uint8_t   saved_gpos0 = ctx->active_grammar_mask_pos0_only;
    if (saved_gpos0 != 0u) {
        ctx->active_grammar_mask           = NULL;
        ctx->active_grammar_mask_pos0_only = 0u;
    }
    for (uint32_t m = 1u; m < active_m; ++m) {
        const size_t base = (size_t)m * Q4_SPEC_WAVE_MAX_DRAFT;
        const uint32_t seed_tok = root_topm.tok[m];
        branch_tokens[base + 0u] = (int32_t)seed_tok;
        branch_confs[base + 0u]  = root_topm.prob[m];
        branch_lens[m]           = 1u;

        if (branch_depth > 1u) {
            uint32_t cont_toks[Q4_DFLY2_MAX_DRAFT];
            float    cont_probs[Q4_DFLY2_MAX_DRAFT];
            memset(cont_toks, 0, sizeof(cont_toks));
            memset(cont_probs, 0, sizeof(cont_probs));
            const uint32_t cont_n = branch_depth - 1u;
            int crc = dy_draft_block_internal(ctx, seed_tok, anchor_pos + 1u, NULL, prev_h_opt,
                                              cont_n, shortlist_m, step_flags, base_dflags,
                                              cont_toks, cont_probs, NULL, NULL, NULL, NULL, prof);
            if (crc == Q4_OK) {
                for (uint32_t r = 0u; r < cont_n; ++r) {
                    branch_tokens[base + 1u + r] = (int32_t)cont_toks[r];
                    branch_confs[base + 1u + r]  = cont_probs[r];
                }
                branch_lens[m] = branch_depth;
            }
        }
    }
    ctx->active_grammar_mask           = saved_gmask;
    ctx->active_grammar_mask_pos0_only = saved_gpos0;

    q4_wave_dspark_cfg_t dcfg;
    if (dspark_cfg_opt) {
        dcfg = *dspark_cfg_opt;
    } else {
        q4_wave_dspark_cfg_default(&dcfg, true);
    }

    int prc = dy_prune_tree_l0_safe(&dcfg, l0_lut_opt, l0_hot_bm_opt, (int32_t)anchor_tok,
                                    active_m, branch_lens, branch_tokens, branch_confs,
                                    recent_cold_misses, out_plan);
    return (prc == Q4_WAVE_OK) ? Q4_OK : Q4_ERR_INVALID_ARG;
}

int q4_dfly2_draft_cmd(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !ctx->state || !cmd) return Q4_ERR_NOT_INIT;
    if (!ctx->dfly2.loaded || !ctx->dfly2.arena) return Q4_ERR_NOT_INIT;

    const q4_dfly2_header_t *hdr = &ctx->dfly2.hdr;
    const uint32_t H = hdr->hidden_size;
    uint32_t ndraft = cmd->draft_steps ? cmd->draft_steps : hdr->n_draft_tokens;
    if (ndraft == 0u) return Q4_ERR_INVALID_ARG;
    if (ndraft > Q4_DFLY2_MAX_DRAFT) ndraft = Q4_DFLY2_MAX_DRAFT;
    uint32_t shortlist_m = (uint32_t)cmd->arg[0];
    if (shortlist_m == 0u) shortlist_m = Q4_DFLY2_DEFAULT_SHORTLIST_M;
    if (shortlist_m < Q4_DFLY2_MIN_SHORTLIST_M) shortlist_m = Q4_DFLY2_MIN_SHORTLIST_M;
    if (shortlist_m > Q4_DFLY2_MAX_SHORTLIST_M) shortlist_m = Q4_DFLY2_MAX_SHORTLIST_M;

    const uint64_t draft_flags = cmd->arg[3];
    const int gpu_lm    = ((cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) != 0u) ? 1 : 0;
    const int want_top2 = (!gpu_lm && (cmd->flags & Q4_STEP_FLAG_TOP16_LOGITS) &&
                           cmd->aux_vaddr != 0ULL) ? 1 : 0;

    dy_arena_ptrs_t ap;
    (void)dy_layout_arena(hdr, ctx->dfly2.arena, &ap);

    /* Optional host-supplied anchor embedding [H] (BF16 or FP32) */
    const float *anchor_emb = NULL;
    if ((cmd->flags & Q4_STEP_FLAG_HAS_EMBD_IN) && cmd->embd_in_vaddr != 0ULL) {
        if (cmd->arg[7] & Q4_DF2_ARG7_EMBD_BF16) {
            const uint16_t *src = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
            for (uint32_t d = 0u; d < H; d++) ap.e_buf[d] = q4_bf16_to_f32_bits(src[d]);
            anchor_emb = ap.e_buf;
        } else {
            anchor_emb = (const float *)(uintptr_t)cmd->embd_in_vaddr;
        }
    }

    /* Optional external prev_h override [4*H] (Shisuiki) or [H] (Aktor) */
    const float *prev_h_opt = (cmd->arg[1] != 0ULL) ? (const float *)(uintptr_t)cmd->arg[1] : NULL;

    /* Optional external Aktor mask embedding override */
    if (hdr->variant_id == Q4_DFLY2_VARIANT_AKTOR_5L && cmd->arg[2] != 0ULL) {
        if (cmd->arg[7] & Q4_DF2_ARG7_EMBD_BF16) {
            const uint16_t *msrc = (const uint16_t *)(uintptr_t)cmd->arg[2];
            for (uint32_t d = 0u; d < H; d++) ctx->dfly2.mask_emb_f32[d] = q4_bf16_to_f32_bits(msrc[d]);
        } else {
            memcpy(ctx->dfly2.mask_emb_f32, (const void *)(uintptr_t)cmd->arg[2], (size_t)H * sizeof(float));
        }
        ctx->dfly2.mask_emb_tok   = hdr->mask_token_id;
        ctx->dfly2.mask_emb_valid = 1u;
    }

    uint32_t          draft_toks[Q4_DFLY2_MAX_DRAFT];
    float             draft_p1[Q4_DFLY2_MAX_DRAFT];
    q4_df2_top2_out_t top2;
    memset(draft_toks, 0, sizeof(draft_toks));
    memset(draft_p1, 0, sizeof(draft_p1));
    memset(&top2, 0, sizeof(top2));

    float *z_c_out = cmd->hidden_out_vaddr ? (float *)(uintptr_t)cmd->hidden_out_vaddr : NULL;

    const uint64_t *prev_gmask = ctx->active_grammar_mask;
    const uint8_t   prev_gpos0 = ctx->active_grammar_mask_pos0_only;
    ctx->active_grammar_mask = (!gpu_lm && cmd->grammar_mask_vaddr != 0ULL)
                             ? (const uint64_t *)(uintptr_t)cmd->grammar_mask_vaddr : NULL;
    ctx->active_grammar_mask_pos0_only = ((cmd->arg[7] & Q4_DF2_ARG7_GMASK_POS0_ONLY) != 0ULL) ? 1u : 0u;

    /* V8 Opt-in M=3 Multi-Future Drafting (1+3x5 -> K=16) path.
     * Legacy V6/V7 single-chain callers leave Q4_DFLY2_DRAFT_MFD_TREE == 0 -> 100% unchanged! */
    if (!gpu_lm && (draft_flags & Q4_DFLY2_DRAFT_MFD_TREE) != 0ULL) {
        uint32_t m_br = 0u, d_br = 0u, cold_m = 0u;
        bool is_16gb = true;
        q4_wave_mfd_unpack_arg4(cmd->arg[4], &m_br, &d_br, &cold_m, &is_16gb);
        q4_wave_dspark_cfg_t dcfg;
        q4_wave_dspark_cfg_default(&dcfg, is_16gb);
        if (!is_16gb) dcfg.max_k = Q4_SPEC_WAVE_MAX_K;
        const q4_wave_l0_lut_t *l0_lut = NULL;
        const uint64_t *l0_bm = NULL;
        if (cmd->arg[6] != 0ULL) {
            if ((cmd->arg[6] & 7ULL) != 0ULL) {
                ctx->active_grammar_mask           = prev_gmask;
                ctx->active_grammar_mask_pos0_only = prev_gpos0;
                return Q4_ERR_INVALID_ARG;
            }
            l0_lut = (const q4_wave_l0_lut_t *)(uintptr_t)cmd->arg[6];
            l0_bm  = (const uint64_t *)((const uint8_t *)l0_lut + sizeof(q4_wave_l0_lut_t));
        }
        q4_wave_tree_plan_t plan;
        memset(&plan, 0, sizeof(plan));
        int mrc = dy_draft_mfd_tree_impl(ctx, cmd->anchor_token_id, cmd->pos_start,
                                         anchor_emb, prev_h_opt, m_br, d_br, shortlist_m,
                                         cmd->flags, draft_flags, &dcfg, l0_lut, l0_bm,
                                         cold_m, &plan, cpl ? &cpl->prof : NULL);
        ctx->active_grammar_mask           = prev_gmask;
        ctx->active_grammar_mask_pos0_only = prev_gpos0;
        if (mrc != Q4_OK) return mrc;

        const uint32_t n_draft_out = (plan.chosen_k > 1u) ? (plan.chosen_k - 1u) : 0u;
        if (cmd->out_tokens_vaddr != 0ULL && n_draft_out > 0u) {
            uint32_t *dst_t = (uint32_t *)(uintptr_t)cmd->out_tokens_vaddr;
            for (uint32_t i = 0u; i < n_draft_out && i < Q4_SPEC_WAVE_MAX_DRAFT; ++i) {
                dst_t[i] = (uint32_t)plan.tokens[1u + i];
            }
        }
        if (cmd->aux_vaddr != 0ULL && cmd->arg[5] >= (uint64_t)sizeof(q4_wave_tree_plan_t)) {
            memcpy((void *)(uintptr_t)cmd->aux_vaddr, &plan, sizeof(plan));
        }
        if (cpl) {
            cpl->n_out           = n_draft_out;
            cpl->out_seq_len     = ctx->state->seq_len;
            cpl->out_mtp_seq_len = ctx->state->mtp_seq_len;
            cpl->out_df_ctx_len  = ctx->state->df_ctx_len;
            cpl->flags          |= Q4_CPL_FLAG_MFD_TREE | Q4_CPL_FLAG_GREEDY_INLINE;
            cpl->out_val[0]      = (uint64_t)(plan.chosen_k & 0xFFu)
                                 | ((uint64_t)(plan.chosen_m & 0xFFu) << 8)
                                 | ((uint64_t)(plan.chosen_depth & 0xFFu) << 16)
                                 | ((uint64_t)(plan.pruned_nodes & 0xFFu) << 24)
                                 | ((uint64_t)hdr->variant_id << 32)
                                 | ((uint64_t)ctx->dfly2.last_used_w2 << 40);
            uint64_t p_lo = 0ULL, p_hi = 0ULL;
            for (uint32_t i = 0u; i < 8u; ++i) {
                p_lo |= ((uint64_t)plan.parent[i]) << (8u * i);
                p_hi |= ((uint64_t)plan.parent[8u + i]) << (8u * i);
            }
            cpl->out_val[1] = p_lo;
            cpl->out_val[2] = p_hi;
            cpl->out_val[3] = (n_draft_out > 0u) ? (uint64_t)(uint32_t)plan.tokens[n_draft_out] : 0ULL;
            for (uint32_t i = 0u; i < 8u && i < n_draft_out; ++i) {
                cpl->greedy_toks[i] = (uint32_t)plan.tokens[1u + i];
            }
        }
        return Q4_OK;
    }

    int rc = q4_dfly2_draft_block_ref(ctx, cmd->anchor_token_id, cmd->pos_start,
                                      anchor_emb, prev_h_opt, ndraft, shortlist_m,
                                      cmd->flags, draft_flags,
                                      gpu_lm ? NULL : draft_toks,
                                      gpu_lm ? NULL : draft_p1,
                                      want_top2 ? &top2 : NULL,
                                      NULL, z_c_out,
                                      cpl ? &cpl->prof : NULL);

    ctx->active_grammar_mask           = prev_gmask;
    ctx->active_grammar_mask_pos0_only = prev_gpos0;
    if (rc != Q4_OK) return rc;

    if (!gpu_lm) {
        if (cmd->out_tokens_vaddr != 0ULL) {
            memcpy((void *)(uintptr_t)cmd->out_tokens_vaddr, draft_toks,
                   (size_t)ndraft * sizeof(uint32_t));
        }
        if (cmd->top16_vals_vaddr != 0ULL) {
            memcpy((void *)(uintptr_t)cmd->top16_vals_vaddr, draft_p1,
                   (size_t)ndraft * sizeof(float));
        }
        if (want_top2) {
            q4_io_ctrl_slab_t *ioc = (q4_io_ctrl_slab_t *)(uintptr_t)cmd->aux_vaddr;
            for (uint32_t i = 0u; i < ndraft; i++) {
                ioc->draft_toks_top1[i] = draft_toks[i];
                ioc->draft_toks_top2[i] = top2.tok2[i];
                ioc->draft_p1_f16[i]    = q4_f32_to_f16_bits(draft_p1[i]);
                ioc->draft_p2_f16[i]    = q4_f32_to_f16_bits(top2.p2[i]);
            }
            for (uint32_t i = ndraft; i < 8u; i++) {
                ioc->draft_toks_top1[i] = 0u;
                ioc->draft_toks_top2[i] = 0u;
                ioc->draft_p1_f16[i]    = 0u;
                ioc->draft_p2_f16[i]    = 0u;
            }
        }
    }

    if (cpl) {
        cpl->n_out           = ndraft;
        cpl->out_seq_len     = ctx->state->seq_len;
        cpl->out_mtp_seq_len = ctx->state->mtp_seq_len;
        cpl->out_df_ctx_len  = ctx->state->df_ctx_len;
        cpl->out_val[0]      = (uint64_t)shortlist_m
                             | ((uint64_t)hdr->variant_id << 32)
                             | ((uint64_t)ctx->dfly2.last_used_w2 << 40);
        uint64_t cpack0 = 0ULL, cpack1 = 0ULL;
        if (ctx->dfly2.last_has_conf) {
            for (uint32_t i = 0u; i < ndraft && i < 4u; i++) {
                cpack0 |= ((uint64_t)q4_f32_to_f16_bits(ctx->dfly2.last_conf_probs[i])) << (i * 16u);
            }
            for (uint32_t i = 4u; i < ndraft && i < 7u; i++) {
                cpack1 |= ((uint64_t)q4_f32_to_f16_bits(ctx->dfly2.last_conf_probs[i])) << ((i - 4u) * 16u);
            }
        }
        cpl->out_val[1] = cpack0;
        cpl->out_val[2] = cpack1;
        if (!gpu_lm) {
            cpl->flags     |= Q4_CPL_FLAG_GREEDY_INLINE;
            cpl->out_val[3] = draft_toks[ndraft - 1u];
            for (uint32_t i = 0u; i < ndraft; i++) {
                cpl->greedy_toks[i]     = draft_toks[i];
                cpl->greedy_top1_f16[i] = q4_f32_to_f16_bits(draft_p1[i]);
            }
            if (want_top2) {
                cpl->flags |= Q4_CPL_FLAG_DRAFT_TOP2;
            }
        }
    }

    return Q4_OK;
}
