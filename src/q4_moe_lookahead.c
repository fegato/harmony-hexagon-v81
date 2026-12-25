/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_moe_lookahead.c - Cross-Layer L+1/L+2 Async MoE Expert Lookahead Predictor,
 *                      Async all_hit Prefetch Dispatcher (MobiInfer#535), and
 *                      Sub-Chunked Multi-Stripe Cold-Miss Reader with Per-Expert
 *                      Atomic miss_ready_mask Publication (MobiInfer#496).
 */
#define _GNU_SOURCE
#include "q4_moe_lookahead.h"
#include "q4_runtime.h"
#include "thermal_guard.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__) && !defined(Q4_NO_ASM)
#include <arm_neon.h>
#define Q4_ML_USE_NEON 1
#else
#define Q4_ML_USE_NEON 0
#endif

/* =========================================================================
 * Internal Predictor Structure (Strictly < 512 KiB Verified at Compile Time)
 * ========================================================================= */

typedef struct q4_ml_pending_router_pred {
    uint32_t layer_id;
    uint32_t token_pos;
    uint32_t num_experts;
    float    logits[Q4_ML_MAX_EXPERTS];
} q4_ml_pending_router_pred_t;

struct q4_moe_lookahead {
    q4_ml_pred_cfg_t            cfg;
    q4_ml_markov_l1_node_t      markov_l1[Q4_ML_MAX_LAYERS][Q4_ML_MAX_EXPERTS]; /* 245,760 B */
    q4_ml_markov_l2_node_t      markov_l2[Q4_ML_MAX_LAYERS][Q4_ML_MAX_EXPERTS]; /*  81,920 B */
    q4_ml_momentum_slot_t       momentum[Q4_ML_MAX_LAYERS][Q4_ML_MOMENTUM_RING];/* 168,960 B */

    /* Pending early router predictions for L+1 residual momentum computation */
    q4_ml_pending_router_pred_t pending_pred[2];

    /* Most recent ground-truth experts per layer (for L-1->L & L-2->L online updates) */
    uint32_t prev_pos[Q4_ML_MAX_LAYERS];
    uint8_t  prev_cnt[Q4_ML_MAX_LAYERS];
    uint8_t  prev_eids[Q4_ML_MAX_LAYERS][Q4_ML_TOP_K];

    /* Last predicted cold/top experts per target layer (for online precision/recall gate) */
    uint32_t pred_pos[Q4_ML_MAX_LAYERS];
    uint8_t  pred_cnt[Q4_ML_MAX_LAYERS];
    uint8_t  pred_eids[Q4_ML_MAX_LAYERS][Q4_ML_TOP_K];

    /* Online adaptive confidence & precision gate */
    float    ema_precision;
    float    ema_recall;
    uint32_t active_depth_cap;
    uint32_t throttle_probe_ctr;

    /* Telemetry counters */
    uint64_t stat_observations;
    uint64_t stat_markov_l1_updates;
    uint64_t stat_markov_l2_updates;
    uint64_t stat_momentum_updates;
    uint64_t stat_predictions_issued;
    uint64_t stat_router_probes_run;
    uint64_t stat_momentum_applied;
    uint64_t stat_cands_emitted_l1;
    uint64_t stat_cands_emitted_l2;
    uint64_t stat_scored_predictions;
    uint64_t stat_scored_hits;
    uint64_t stat_scored_total_emitted;
    uint64_t stat_throttled_calls;

    pthread_mutex_t mu;
    bool            mu_init;
};

Q4_ML_STATIC_ASSERT(sizeof(struct q4_moe_lookahead) < Q4_ML_PREDICTOR_RAM_CAP_B,
                    "q4_moe_lookahead_t must fit strictly under 512 KiB RAM across 40 layers");

/* =========================================================================
 * IEEE-754 Binary16 Decoder & Lightweight Router Dot-Product Helpers
 * ========================================================================= */

static inline float ml_f16_to_f32_scalar(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float ml_dot_i8_f32(const int8_t *w, const float *x, uint32_t n) {
    float acc = 0.0f;
    uint32_t i = 0u;
#if Q4_ML_USE_NEON
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        int8x8_t b8   = vld1_s8(w + i);
        int16x8_t w16 = vmovl_s8(b8);
        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16)));
        float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16)));
        s0 = vfmaq_f32(s0, f0, vld1q_f32(x + i));
        s1 = vfmaq_f32(s1, f1, vld1q_f32(x + i + 4u));
    }
    acc = vaddvq_f32(vaddq_f32(s0, s1));
#endif
    for (; i < n; i++) {
        acc += (float)w[i] * x[i];
    }
    return acc;
}

static float ml_dot_f16_f32(const uint16_t *w, const float *x, uint32_t n) {
    float acc = 0.0f;
    uint32_t i = 0u;
#if Q4_ML_USE_NEON
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        float16x8_t h8 = vreinterpretq_f16_u16(vld1q_u16(w + i));
        s0 = vfmaq_f32(s0, vcvt_f32_f16(vget_low_f16(h8)),  vld1q_f32(x + i));
        s1 = vfmaq_f32(s1, vcvt_f32_f16(vget_high_f16(h8)), vld1q_f32(x + i + 4u));
    }
    acc = vaddvq_f32(vaddq_f32(s0, s1));
#endif
    for (; i < n; i++) {
        acc += ml_f16_to_f32_scalar(w[i]) * x[i];
    }
    return acc;
}

static float ml_dot_f32_f32(const float *w, const float *x, uint32_t n) {
    float acc = 0.0f;
    uint32_t i = 0u;
#if Q4_ML_USE_NEON
    float32x4_t s0 = vdupq_n_f32(0.0f);
    float32x4_t s1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= n; i += 8u) {
        s0 = vfmaq_f32(s0, vld1q_f32(w + i),      vld1q_f32(x + i));
        s1 = vfmaq_f32(s1, vld1q_f32(w + i + 4u), vld1q_f32(x + i + 4u));
    }
    acc = vaddvq_f32(vaddq_f32(s0, s1));
#endif
    for (; i < n; i++) {
        acc += w[i] * x[i];
    }
    return acc;
}

int q4_moe_lookahead_probe_router(const q4_ml_router_weights_t *rw,
                                  const float *h_l,
                                  float *out_logits) {
    if (!rw || !h_l || !out_logits || !rw->weights) return -1;
    if (rw->hidden_dim == 0u || rw->hidden_dim > (1u << 20) ||
        rw->num_experts == 0u || rw->num_experts > Q4_ML_MAX_EXPERTS) {
        return -1;
    }
    if (rw->dtype == Q4_ML_ROUTER_INT8_SYM && !rw->row_scales) return -1;
    if (rw->dtype != Q4_ML_ROUTER_INT8_SYM &&
        rw->dtype != Q4_ML_ROUTER_FP16 &&
        rw->dtype != Q4_ML_ROUTER_FP32) {
        return -1;
    }

    const uint32_t d = rw->hidden_dim;
    const uint32_t e_cnt = rw->num_experts;
    const float *x_in = h_l;
    float stack_norm[4096];
    float *heap_norm = NULL;

    /* Optional FP32-safe pre-router RMSNorm (ai-hub-models#385: never FP16 variance) */
    if (rw->rms_norm_w) {
        float *dst = stack_norm;
        if (d > 4096u) {
            heap_norm = (float *)malloc((size_t)d * sizeof(float));
            if (!heap_norm) return -1;
            dst = heap_norm;
        }
        double ss = 0.0;
        for (uint32_t i = 0u; i < d; i++) {
            float v = h_l[i];
            if (!isfinite(v)) {
                free(heap_norm);
                return -1;
            }
            ss += (double)v * (double)v;
        }
        double eps = (rw->rms_eps > 0.0f && isfinite(rw->rms_eps)) ? (double)rw->rms_eps : 1e-6;
        double inv_rms = 1.0 / sqrt(ss / (double)d + eps);
        if (!isfinite(inv_rms)) {
            free(heap_norm);
            return -1;
        }
        float inv_f = (float)inv_rms;
        for (uint32_t i = 0u; i < d; i++) {
            dst[i] = h_l[i] * inv_f * rw->rms_norm_w[i];
        }
        x_in = dst;
    }

    for (uint32_t e = 0u; e < e_cnt; e++) {
        float val = 0.0f;
        const size_t row_off = (size_t)e * (size_t)d;
        if (rw->dtype == Q4_ML_ROUTER_INT8_SYM) {
            const int8_t *w_row = ((const int8_t *)rw->weights) + row_off;
            float sc = rw->row_scales[e];
            val = isfinite(sc) ? (ml_dot_i8_f32(w_row, x_in, d) * sc) : -INFINITY;
        } else if (rw->dtype == Q4_ML_ROUTER_FP16) {
            const uint16_t *w_row = ((const uint16_t *)rw->weights) + row_off;
            val = ml_dot_f16_f32(w_row, x_in, d);
        } else {
            const float *w_row = ((const float *)rw->weights) + row_off;
            val = ml_dot_f32_f32(w_row, x_in, d);
        }
        if (rw->bias && isfinite(val)) {
            val += rw->bias[e];
        }
        out_logits[e] = isnan(val) ? -INFINITY : val;
    }

    free(heap_norm);
    return 0;
}

/* Exact mathematical top-k selection (mlc-llm#3649 safe: -INFINITY + filled counter) */
int q4_moe_lookahead_router_exact_topk(const float *logits,
                                       uint32_t n_experts,
                                       uint32_t top_k,
                                       uint16_t *out_eids,
                                       float *out_scores) {
    if (!logits || !out_eids || n_experts == 0u || n_experts > Q4_ML_MAX_EXPERTS || top_k == 0u) {
        return -1;
    }
    const uint32_t k = (top_k < n_experts) ? top_k : n_experts;
    uint16_t top_e[Q4_ML_MAX_EXPERTS];
    float    top_v[Q4_ML_MAX_EXPERTS];
    uint32_t filled = 0u;

    for (uint32_t i = 0u; i < k; i++) {
        top_e[i] = 0u;
        top_v[i] = -INFINITY;
    }

    for (uint32_t e = 0u; e < n_experts; e++) {
        float v = isnan(logits[e]) ? -INFINITY : logits[e];
        if (filled < k) {
            uint32_t pos = filled;
            while (pos > 0u &&
                   (v > top_v[pos - 1u] || (v == top_v[pos - 1u] && (uint16_t)e < top_e[pos - 1u]))) {
                top_v[pos] = top_v[pos - 1u];
                top_e[pos] = top_e[pos - 1u];
                pos--;
            }
            top_v[pos] = v;
            top_e[pos] = (uint16_t)e;
            filled++;
        } else if (v > top_v[k - 1u] || (v == top_v[k - 1u] && (uint16_t)e < top_e[k - 1u])) {
            uint32_t pos = k - 1u;
            while (pos > 0u &&
                   (v > top_v[pos - 1u] || (v == top_v[pos - 1u] && (uint16_t)e < top_e[pos - 1u]))) {
                top_v[pos] = top_v[pos - 1u];
                top_e[pos] = top_e[pos - 1u];
                pos--;
            }
            top_v[pos] = v;
            top_e[pos] = (uint16_t)e;
        }
    }

    for (uint32_t i = 0u; i < filled; i++) {
        out_eids[i] = top_e[i];
        if (out_scores) out_scores[i] = top_v[i];
    }
    return (int)filled;
}

/* =========================================================================
 * 1. Cross-Layer L+1 / L+2 Markov + Router + Momentum Predictor
 * ========================================================================= */

void q4_ml_pred_cfg_default(q4_ml_pred_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->num_layers           = Q4_ML_MAX_LAYERS;
    cfg->experts_per_layer    = Q4_ML_MAX_EXPERTS;
    cfg->max_l1_prefetch      = 6u;
    cfg->max_l2_prefetch      = 2u;
    cfg->markov_weight        = 0.45f;
    cfg->router_weight        = 0.55f;
    cfg->momentum_gamma       = 0.35f;
    cfg->min_confidence       = 0.15f;
    cfg->enable_l2_lookahead  = true;
    cfg->enable_adaptive_gate = true;
}

static void ml_reset_locked(q4_moe_lookahead_t *la) {
    memset(la->markov_l1, 0, sizeof(la->markov_l1));
    memset(la->markov_l2, 0, sizeof(la->markov_l2));
    memset(la->momentum,  0, sizeof(la->momentum));
    for (uint32_t l = 0u; l < Q4_ML_MAX_LAYERS; l++) {
        for (uint32_t s = 0u; s < Q4_ML_MOMENTUM_RING; s++) {
            la->momentum[l][s].pos_tag = Q4_ML_EMPTY_POS_TAG;
        }
        la->prev_pos[l] = Q4_ML_EMPTY_POS_TAG;
        la->prev_cnt[l] = 0u;
        la->pred_pos[l] = Q4_ML_EMPTY_POS_TAG;
        la->pred_cnt[l] = 0u;
    }
    for (uint32_t i = 0u; i < 2u; i++) {
        la->pending_pred[i].layer_id    = Q4_ML_MAX_LAYERS;
        la->pending_pred[i].token_pos   = Q4_ML_EMPTY_POS_TAG;
        la->pending_pred[i].num_experts = 0u;
    }
    la->ema_precision             = 0.60f;
    la->ema_recall                = 0.50f;
    la->active_depth_cap          = la->cfg.max_l1_prefetch;
    la->throttle_probe_ctr        = 0u;
    la->stat_observations         = 0ULL;
    la->stat_markov_l1_updates    = 0ULL;
    la->stat_markov_l2_updates    = 0ULL;
    la->stat_momentum_updates     = 0ULL;
    la->stat_predictions_issued   = 0ULL;
    la->stat_router_probes_run    = 0ULL;
    la->stat_momentum_applied     = 0ULL;
    la->stat_cands_emitted_l1     = 0ULL;
    la->stat_cands_emitted_l2     = 0ULL;
    la->stat_scored_predictions   = 0ULL;
    la->stat_scored_hits          = 0ULL;
    la->stat_scored_total_emitted = 0ULL;
    la->stat_throttled_calls      = 0ULL;
}

q4_moe_lookahead_t *q4_moe_lookahead_create(const q4_ml_pred_cfg_t *cfg) {
    q4_moe_lookahead_t *la = (q4_moe_lookahead_t *)calloc(1, sizeof(*la));
    if (!la) return NULL;
    q4_ml_pred_cfg_default(&la->cfg);
    if (cfg) {
        la->cfg = *cfg;
    }
    if (la->cfg.num_layers == 0u || la->cfg.num_layers > Q4_ML_MAX_LAYERS) {
        la->cfg.num_layers = Q4_ML_MAX_LAYERS;
    }
    if (la->cfg.experts_per_layer == 0u || la->cfg.experts_per_layer > Q4_ML_MAX_EXPERTS) {
        la->cfg.experts_per_layer = Q4_ML_MAX_EXPERTS;
    }
    if (la->cfg.max_l1_prefetch > Q4_ML_TOP_K) la->cfg.max_l1_prefetch = Q4_ML_TOP_K;
    if (la->cfg.max_l2_prefetch > Q4_ML_MARKOV_L2_M) la->cfg.max_l2_prefetch = Q4_ML_MARKOV_L2_M;
    if (!isfinite(la->cfg.markov_weight) || la->cfg.markov_weight < 0.0f) la->cfg.markov_weight = 0.45f;
    if (!isfinite(la->cfg.router_weight) || la->cfg.router_weight < 0.0f) la->cfg.router_weight = 0.55f;
    if (!isfinite(la->cfg.momentum_gamma) || la->cfg.momentum_gamma < 0.0f) la->cfg.momentum_gamma = 0.0f;
    if (la->cfg.momentum_gamma > 1.0f) la->cfg.momentum_gamma = 1.0f;
    if (!isfinite(la->cfg.min_confidence) || la->cfg.min_confidence < 0.0f) la->cfg.min_confidence = 0.0f;
    if (la->cfg.min_confidence > 1.0f) la->cfg.min_confidence = 1.0f;

    if (pthread_mutex_init(&la->mu, NULL) != 0) {
        free(la);
        return NULL;
    }
    la->mu_init = true;
    ml_reset_locked(la);
    return la;
}

void q4_moe_lookahead_destroy(q4_moe_lookahead_t *la) {
    if (!la) return;
    if (la->mu_init) {
        pthread_mutex_destroy(&la->mu);
        la->mu_init = false;
    }
    free(la);
}

void q4_moe_lookahead_reset(q4_moe_lookahead_t *la) {
    if (!la) return;
    pthread_mutex_lock(&la->mu);
    ml_reset_locked(la);
    pthread_mutex_unlock(&la->mu);
}

size_t q4_moe_lookahead_memory_bytes(void) {
    return sizeof(struct q4_moe_lookahead);
}

/* Integer-only exponential-aging Space-Saving update for L -> L+1 (M=8, instant domain switch) */
static void ml_update_markov_l1_node(q4_ml_markov_l1_node_t *node,
                                     const uint8_t *dst_eids,
                                     const uint16_t *dst_add_w,
                                     uint32_t n_dst) {
    /* 1. Age all active weights by 0.75x (exact integer shift; half-life ~2.4 visits) */
    for (uint32_t m = 0u; m < Q4_ML_MARKOV_L1_M; m++) {
        uint16_t w = node->weight[m];
        if (w > 0u) {
            uint16_t dec = (uint16_t)(w >> 2);
            if (dec == 0u) dec = 1u;
            node->weight[m] = (uint16_t)(w - dec);
        }
    }

    /* 2. Insert/boost observed L+1 experts */
    for (uint32_t c = 0u; c < n_dst; c++) {
        const uint8_t  de  = dst_eids[c];
        const uint16_t add = dst_add_w[c];
        uint32_t found = Q4_ML_MARKOV_L1_M;
        uint32_t empty = Q4_ML_MARKOV_L1_M;
        uint32_t min_m = 0u;
        uint16_t min_w = UINT16_MAX;

        for (uint32_t m = 0u; m < Q4_ML_MARKOV_L1_M; m++) {
            uint16_t w = node->weight[m];
            if (w == 0u) {
                if (empty == Q4_ML_MARKOV_L1_M) empty = m;
            } else if (node->dst[m] == de) {
                found = m;
                break;
            } else if (w < min_w) {
                min_w = w;
                min_m = m;
            }
        }

        if (found < Q4_ML_MARKOV_L1_M) {
            uint32_t sum = (uint32_t)node->weight[found] + (uint32_t)add;
            node->weight[found] = (sum > 4095u) ? 4095u : (uint16_t)sum;
        } else if (empty < Q4_ML_MARKOV_L1_M) {
            node->dst[empty]    = de;
            node->weight[empty] = add;
        } else if (node->weight[min_m] <= add) {
            node->dst[min_m]    = de;
            node->weight[min_m] = add;
        } else {
            node->weight[min_m] = (uint16_t)(node->weight[min_m] - add);
        }
    }
}

/* Compact 8-byte L -> L+2 direct skip transition node update (M=4) */
static void ml_update_markov_l2_node(q4_ml_markov_l2_node_t *node,
                                     const uint8_t *dst_eids,
                                     const uint8_t *dst_add_w,
                                     uint32_t n_dst) {
    for (uint32_t m = 0u; m < Q4_ML_MARKOV_L2_M; m++) {
        uint8_t w = node->weight[m];
        if (w > 0u) {
            uint8_t dec = (uint8_t)(w >> 2);
            if (dec == 0u) dec = 1u;
            node->weight[m] = (uint8_t)(w - dec);
        }
    }

    const uint32_t lim = (n_dst < Q4_ML_MARKOV_L2_M) ? n_dst : Q4_ML_MARKOV_L2_M;
    for (uint32_t c = 0u; c < lim; c++) {
        const uint8_t de  = dst_eids[c];
        const uint8_t add = dst_add_w[c];
        uint32_t found = Q4_ML_MARKOV_L2_M;
        uint32_t empty = Q4_ML_MARKOV_L2_M;
        uint32_t min_m = 0u;
        uint8_t  min_w = 255u;

        for (uint32_t m = 0u; m < Q4_ML_MARKOV_L2_M; m++) {
            uint8_t w = node->weight[m];
            if (w == 0u) {
                if (empty == Q4_ML_MARKOV_L2_M) empty = m;
            } else if (node->dst[m] == de) {
                found = m;
                break;
            } else if (w < min_w) {
                min_w = w;
                min_m = m;
            }
        }

        if (found < Q4_ML_MARKOV_L2_M) {
            uint32_t sum = (uint32_t)node->weight[found] + (uint32_t)add;
            node->weight[found] = (sum > 255u) ? 255u : (uint8_t)sum;
        } else if (empty < Q4_ML_MARKOV_L2_M) {
            node->dst[empty]    = de;
            node->weight[empty] = add;
        } else if (node->weight[min_m] <= add) {
            node->dst[min_m]    = de;
            node->weight[min_m] = add;
        } else {
            node->weight[min_m] = (uint8_t)(node->weight[min_m] - add);
        }
    }
}

void q4_moe_lookahead_observe_layer(q4_moe_lookahead_t *la,
                                    uint32_t layer_id,
                                    uint32_t token_pos,
                                    const uint16_t *actual_eids,
                                    const float *actual_weights_opt,
                                    uint32_t n_actual,
                                    const float *actual_router_logits_opt) {
    if (!la || !actual_eids || n_actual == 0u) return;

    pthread_mutex_lock(&la->mu);
    if (layer_id >= la->cfg.num_layers) {
        pthread_mutex_unlock(&la->mu);
        return;
    }

    const uint32_t e_lim = la->cfg.experts_per_layer;
    uint8_t  clean_eids[Q4_ML_TOP_K];
    uint16_t add_w1[Q4_ML_TOP_K];
    uint8_t  add_w2[Q4_ML_TOP_K];
    uint32_t n_clean = 0u;
    uint64_t actual_mask[4] = { 0ULL, 0ULL, 0ULL, 0ULL };

    for (uint32_t i = 0u; i < n_actual && n_clean < Q4_ML_TOP_K; i++) {
        uint16_t eid = actual_eids[i];
        if (eid >= e_lim) continue;
        uint64_t bit = 1ULL << (eid & 63u);
        if ((actual_mask[eid >> 6] & bit) != 0ULL) continue;
        actual_mask[eid >> 6] |= bit;

        float w_norm = 0.5f;
        if (actual_weights_opt && isfinite(actual_weights_opt[i])) {
            w_norm = actual_weights_opt[i];
            if (w_norm < 0.0f) w_norm = 0.0f;
            if (w_norm > 1.0f) w_norm = 1.0f;
        }
        clean_eids[n_clean] = (uint8_t)eid;
        add_w1[n_clean]     = (uint16_t)(32u + (uint32_t)(w_norm * 96.0f + 0.5f));
        add_w2[n_clean]     = (uint8_t)(24u + (uint32_t)(w_norm * 40.0f + 0.5f));
        n_clean++;
    }

    if (n_clean == 0u) {
        pthread_mutex_unlock(&la->mu);
        return;
    }

    la->stat_observations++;

    /* 1. Score prior prediction for (layer_id, token_pos) to drive adaptive depth gate */
    if (token_pos != Q4_ML_EMPTY_POS_TAG &&
        la->pred_pos[layer_id] == token_pos && la->pred_cnt[layer_id] > 0u) {
        const uint32_t np = la->pred_cnt[layer_id];
        uint32_t hits = 0u;
        for (uint32_t i = 0u; i < np; i++) {
            uint8_t pe = la->pred_eids[layer_id][i];
            if ((actual_mask[pe >> 6] & (1ULL << (pe & 63u))) != 0ULL) {
                hits++;
            }
        }
        float prec = (float)hits / (float)np;
        float rec  = (float)hits / (float)n_clean;
        const float alpha = 0.15f;
        la->ema_precision = (1.0f - alpha) * la->ema_precision + alpha * prec;
        la->ema_recall    = (1.0f - alpha) * la->ema_recall    + alpha * rec;
        la->stat_scored_predictions++;
        la->stat_scored_hits          += (uint64_t)hits;
        la->stat_scored_total_emitted += (uint64_t)np;
        la->pred_pos[layer_id]         = Q4_ML_EMPTY_POS_TAG;
        la->pred_cnt[layer_id]         = 0u;

        if (la->cfg.enable_adaptive_gate && la->stat_scored_predictions >= 8ULL) {
            if (la->ema_precision < 0.12f) {
                la->active_depth_cap = 0u;
            } else if (la->ema_precision < 0.30f) {
                la->active_depth_cap = (la->cfg.max_l1_prefetch < 2u) ? la->cfg.max_l1_prefetch : 2u;
            } else {
                la->active_depth_cap = la->cfg.max_l1_prefetch;
            }
        }
    }

    /* 2. Update L-1 -> L Markov table when same token_pos ran at layer_id - 1 */
    if (token_pos != Q4_ML_EMPTY_POS_TAG && layer_id >= 1u && la->prev_pos[layer_id - 1u] == token_pos) {
        const uint32_t p_cnt = la->prev_cnt[layer_id - 1u];
        for (uint32_t p = 0u; p < p_cnt; p++) {
            uint8_t src_e = la->prev_eids[layer_id - 1u][p];
            ml_update_markov_l1_node(&la->markov_l1[layer_id - 1u][src_e],
                                     clean_eids, add_w1, n_clean);
        }
        if (p_cnt > 0u) la->stat_markov_l1_updates++;
    }

    /* 3. Update L-2 -> L direct skip Markov table when same token_pos ran at layer_id - 2 */
    if (token_pos != Q4_ML_EMPTY_POS_TAG && layer_id >= 2u && la->prev_pos[layer_id - 2u] == token_pos) {
        const uint32_t p2_cnt = la->prev_cnt[layer_id - 2u];
        for (uint32_t p = 0u; p < p2_cnt; p++) {
            uint8_t src_e = la->prev_eids[layer_id - 2u][p];
            ml_update_markov_l2_node(&la->markov_l2[layer_id - 2u][src_e],
                                     clean_eids, add_w2, n_clean);
        }
        if (p2_cnt > 0u) la->stat_markov_l2_updates++;
    }

    /* 4. Update pos % 16 quantized logit-residual momentum ring if actual logits provided */
    if (actual_router_logits_opt && token_pos != Q4_ML_EMPTY_POS_TAG) {
        q4_ml_pending_router_pred_t *pp = &la->pending_pred[layer_id & 1u];
        if (pp->layer_id == layer_id && pp->token_pos == token_pos) {
            const uint32_t n_log = (pp->num_experts > 0u && pp->num_experts <= e_lim)
                                 ? pp->num_experts : e_lim;
            float res[Q4_ML_MAX_EXPERTS];
            float max_abs = 0.0f;
            for (uint32_t e = 0u; e < n_log; e++) {
                float zt = actual_router_logits_opt[e];
                float zp = pp->logits[e];
                float r  = (isfinite(zt) && isfinite(zp)) ? (zt - zp) : 0.0f;
                res[e] = r;
                float ar = fabsf(r);
                if (ar > max_abs) max_abs = ar;
            }
            q4_ml_momentum_slot_t *ms = &la->momentum[layer_id][token_pos & (Q4_ML_MOMENTUM_RING - 1u)];
            ms->pos_tag = token_pos;
            if (max_abs > 1e-6f && isfinite(max_abs)) {
                float sc = max_abs / 127.0f;
                float inv_sc = 127.0f / max_abs;
                ms->scale = sc;
                for (uint32_t e = 0u; e < n_log; e++) {
                    int32_t q = (int32_t)lroundf(res[e] * inv_sc);
                    if (q < -127) q = -127;
                    if (q >  127) q =  127;
                    ms->res_q[e] = (int8_t)q;
                }
                for (uint32_t e = n_log; e < Q4_ML_MAX_EXPERTS; e++) {
                    ms->res_q[e] = 0;
                }
            } else {
                ms->scale = 0.0f;
                memset(ms->res_q, 0, sizeof(ms->res_q));
            }
            la->stat_momentum_updates++;
        }
    }

    /* 5. Store this layer's active experts for next layer's Markov update */
    la->prev_pos[layer_id] = token_pos;
    la->prev_cnt[layer_id] = (uint8_t)n_clean;
    for (uint32_t i = 0u; i < n_clean; i++) {
        la->prev_eids[layer_id][i] = clean_eids[i];
    }

    pthread_mutex_unlock(&la->mu);
}

static uint32_t ml_select_top_candidates(uint16_t target_layer,
                                         const float *scores,
                                         const uint8_t *src_flags,
                                         const uint8_t *resident_mask_opt,
                                         uint32_t n_experts,
                                         uint32_t max_out,
                                         float min_conf,
                                         q4_ml_candidate_t *out_cands) {
    if (max_out == 0u || n_experts == 0u) return 0u;
    if (max_out > Q4_ML_TOP_K) max_out = Q4_ML_TOP_K;

    uint32_t n_sel = 0u;
    for (uint32_t e = 0u; e < n_experts; e++) {
        if (resident_mask_opt && resident_mask_opt[e] != 0u) continue;
        float sc = scores[e];
        if (!isfinite(sc) || sc < min_conf) continue;

        if (n_sel < max_out) {
            uint32_t pos = n_sel;
            while (pos > 0u &&
                   (sc > out_cands[pos - 1u].score ||
                    (sc == out_cands[pos - 1u].score && (uint16_t)e < out_cands[pos - 1u].expert_id))) {
                out_cands[pos] = out_cands[pos - 1u];
                pos--;
            }
            out_cands[pos].layer_id     = target_layer;
            out_cands[pos].expert_id    = (uint16_t)e;
            out_cands[pos].score        = sc;
            out_cands[pos].source_flags = src_flags[e];
            memset(out_cands[pos].pad, 0, sizeof(out_cands[pos].pad));
            n_sel++;
        } else if (sc > out_cands[max_out - 1u].score ||
                   (sc == out_cands[max_out - 1u].score && (uint16_t)e < out_cands[max_out - 1u].expert_id)) {
            uint32_t pos = max_out - 1u;
            while (pos > 0u &&
                   (sc > out_cands[pos - 1u].score ||
                    (sc == out_cands[pos - 1u].score && (uint16_t)e < out_cands[pos - 1u].expert_id))) {
                out_cands[pos] = out_cands[pos - 1u];
                pos--;
            }
            out_cands[pos].layer_id     = target_layer;
            out_cands[pos].expert_id    = (uint16_t)e;
            out_cands[pos].score        = sc;
            out_cands[pos].source_flags = src_flags[e];
            memset(out_cands[pos].pad, 0, sizeof(out_cands[pos].pad));
        }
    }
    return n_sel;
}

uint32_t q4_moe_lookahead_predict(q4_moe_lookahead_t *la,
                                  uint32_t cur_layer,
                                  uint32_t token_pos,
                                  const uint16_t *cur_eids,
                                  const float *cur_weights_opt,
                                  uint32_t n_cur,
                                  const float *h_l_opt,
                                  const q4_ml_router_weights_t *l1_router_opt,
                                  const uint8_t *resident_mask_l1_opt,
                                  const uint8_t *resident_mask_l2_opt,
                                  q4_ml_pred_result_t *out_res) {
    if (out_res) memset(out_res, 0, sizeof(*out_res));
    if (!la || !out_res) return 0u;

    /* Run stateless router probe outside la->mu to keep critical section minimal */
    float probe_logits[Q4_ML_MAX_EXPERTS];
    bool have_probe = false;
    if (h_l_opt && l1_router_opt) {
        if (q4_moe_lookahead_probe_router(l1_router_opt, h_l_opt, probe_logits) == 0) {
            have_probe = true;
        }
    }

    pthread_mutex_lock(&la->mu);
    if (cur_layer >= la->cfg.num_layers || cur_layer + 1u >= la->cfg.num_layers) {
        pthread_mutex_unlock(&la->mu);
        return 0u;
    }

    const uint32_t l1    = cur_layer + 1u;
    const uint32_t e_cnt = la->cfg.experts_per_layer;
    uint32_t l1_cap = la->cfg.enable_adaptive_gate ? la->active_depth_cap : la->cfg.max_l1_prefetch;
    uint32_t l2_cap = (la->cfg.enable_l2_lookahead && (cur_layer + 2u < la->cfg.num_layers))
                    ? la->cfg.max_l2_prefetch : 0u;

    /* Periodic recovery re-probe when throttled to 0 */
    bool is_recovery_probe = false;
    if (la->cfg.enable_adaptive_gate && l1_cap == 0u) {
        la->throttle_probe_ctr++;
        if (la->throttle_probe_ctr >= 16u) {
            la->throttle_probe_ctr = 0u;
            l1_cap = (la->cfg.max_l1_prefetch >= 2u) ? 2u : la->cfg.max_l1_prefetch;
            l2_cap = 0u;
            is_recovery_probe = true;
        } else {
            out_res->throttled        = true;
            out_res->active_depth_cap = 0u;
            la->stat_throttled_calls++;
            pthread_mutex_unlock(&la->mu);
            return 0u;
        }
    } else if (la->cfg.enable_adaptive_gate && l1_cap < la->cfg.max_l1_prefetch) {
        l2_cap = 0u;
    }

    out_res->active_depth_cap = (uint8_t)l1_cap;

    /* Sanitize cur_eids */
    uint8_t clean_cur[Q4_ML_TOP_K];
    float   clean_w[Q4_ML_TOP_K];
    uint32_t nc = 0u;
    float w_sum = 0.0f;
    if (cur_eids && n_cur > 0u) {
        for (uint32_t i = 0u; i < n_cur && nc < Q4_ML_TOP_K; i++) {
            if (cur_eids[i] >= e_cnt) continue;
            float w = 1.0f;
            if (cur_weights_opt && isfinite(cur_weights_opt[i]) && cur_weights_opt[i] > 0.0f) {
                w = cur_weights_opt[i];
            }
            clean_cur[nc] = (uint8_t)cur_eids[i];
            clean_w[nc]   = w;
            w_sum        += w;
            nc++;
        }
    }
    if (w_sum <= 0.0f) w_sum = 1.0f;

    /* 1. Fast O(1) L -> L+1 Markov lookup */
    float   markov_sc[Q4_ML_MAX_EXPERTS];
    float   router_sc[Q4_ML_MAX_EXPERTS];
    float   blend_sc[Q4_ML_MAX_EXPERTS];
    uint8_t src_l1[Q4_ML_MAX_EXPERTS];
    memset(markov_sc, 0, sizeof(markov_sc));
    memset(router_sc, 0, sizeof(router_sc));
    memset(blend_sc,  0, sizeof(blend_sc));
    memset(src_l1,    0, sizeof(src_l1));

    bool have_markov = false;
    float max_mk = 0.0f;
    for (uint32_t i = 0u; i < nc; i++) {
        const q4_ml_markov_l1_node_t *nd = &la->markov_l1[cur_layer][clean_cur[i]];
        uint32_t row_sum = 0u;
        for (uint32_t m = 0u; m < Q4_ML_MARKOV_L1_M; m++) row_sum += (uint32_t)nd->weight[m];
        if (row_sum == 0u) continue;
        have_markov = true;
        const float src_norm = clean_w[i] / w_sum;
        const float inv_row  = 1.0f / (float)row_sum;
        for (uint32_t m = 0u; m < Q4_ML_MARKOV_L1_M; m++) {
            if (nd->weight[m] == 0u) continue;
            uint8_t dst = nd->dst[m];
            if (dst < e_cnt) {
                markov_sc[dst] += src_norm * ((float)nd->weight[m] * inv_row);
                src_l1[dst]    |= Q4_ML_SRC_MARKOV_L1;
                if (markov_sc[dst] > max_mk) max_mk = markov_sc[dst];
            }
        }
    }
    if (max_mk > 1e-9f) {
        const float inv_mk = 1.0f / max_mk;
        for (uint32_t e = 0u; e < e_cnt; e++) {
            markov_sc[e] *= inv_mk;
        }
    }

    /* 2. Early Residual Speculative Router Probe + pos%16 Logit-Residual Momentum */
    bool used_probe = false;
    bool used_mom = false;
    if (have_probe && l1_router_opt && l1_router_opt->num_experts <= e_cnt) {
        used_probe = true;
        const uint32_t pe_cnt = l1_router_opt->num_experts;
        la->stat_router_probes_run++;
        out_res->used_router_probe = true;

        /* Save raw pre-momentum prediction for residual update when ground-truth L+1 runs */
        q4_ml_pending_router_pred_t *pp = &la->pending_pred[l1 & 1u];
        pp->layer_id    = l1;
        pp->token_pos   = token_pos;
        pp->num_experts = pe_cnt;
        for (uint32_t e = 0u; e < pe_cnt; e++) pp->logits[e] = probe_logits[e];
        for (uint32_t e = pe_cnt; e < Q4_ML_MAX_EXPERTS; e++) pp->logits[e] = -INFINITY;

        float z_adj[Q4_ML_MAX_EXPERTS];
        for (uint32_t e = 0u; e < pe_cnt; e++) z_adj[e] = probe_logits[e];

        if (la->cfg.momentum_gamma > 0.0f && token_pos > 0u && token_pos != Q4_ML_EMPTY_POS_TAG) {
            const uint32_t prev_t = token_pos - 1u;
            const q4_ml_momentum_slot_t *ms = &la->momentum[l1][prev_t & (Q4_ML_MOMENTUM_RING - 1u)];
            if (ms->pos_tag != Q4_ML_EMPTY_POS_TAG && ms->pos_tag == prev_t && ms->scale > 0.0f) {
                const float gsc = la->cfg.momentum_gamma * ms->scale;
                for (uint32_t e = 0u; e < pe_cnt; e++) {
                    if (isfinite(z_adj[e])) {
                        z_adj[e] += gsc * (float)ms->res_q[e];
                    }
                }
                used_mom = true;
                out_res->used_momentum = true;
                la->stat_momentum_applied++;
            }
        }

        /* Rank top-12 from z_adj into normalized [0..1] router confidence */
        uint16_t rk_e[12];
        float    rk_v[12];
        uint32_t top_m = (pe_cnt < 12u) ? pe_cnt : 12u;
        int n_rk = q4_moe_lookahead_router_exact_topk(z_adj, pe_cnt, top_m, rk_e, rk_v);
        if (n_rk > 0) {
            float max_z = rk_v[0];
            float probs[12];
            float sum_p = 0.0f;
            for (int r = 0; r < n_rk; r++) {
                float dz = (isfinite(rk_v[r]) && isfinite(max_z)) ? (rk_v[r] - max_z) : -30.0f;
                if (dz < -30.0f) dz = -30.0f;
                probs[r] = expf(dz);
                sum_p += probs[r];
            }
            float max_p = (sum_p > 0.0f) ? (probs[0] / sum_p) : 1.0f;
            if (max_p <= 1e-9f) max_p = 1.0f;
            for (int r = 0; r < n_rk; r++) {
                uint16_t eid = rk_e[r];
                float p_rel = (sum_p > 0.0f) ? ((probs[r] / sum_p) / max_p) : 0.0f;
                /* Strong confidence for top-8 (0.55..1.0), tapering for borderline ranks 8..11 */
                float conf = (r < (int)Q4_ML_TOP_K)
                           ? (0.55f + 0.45f * p_rel)
                           : (0.20f + 0.25f * p_rel);
                router_sc[eid] = conf;
                src_l1[eid] |= Q4_ML_SRC_ROUTER_PROBE;
                if (used_mom) src_l1[eid] |= Q4_ML_SRC_MOMENTUM;
            }
        }
    }

    /* 3. Blend Markov + Router signals cleanly */
    if (used_probe && have_markov) {
        float rw = la->cfg.router_weight;
        float mw = la->cfg.markov_weight;
        float s  = rw + mw;
        if (s <= 1e-9f) { rw = 0.55f; mw = 0.45f; s = 1.0f; }
        rw /= s;
        mw /= s;
        for (uint32_t e = 0u; e < e_cnt; e++) {
            blend_sc[e] = rw * router_sc[e] + mw * markov_sc[e];
        }
    } else if (used_probe) {
        memcpy(blend_sc, router_sc, (size_t)e_cnt * sizeof(float));
    } else if (have_markov) {
        memcpy(blend_sc, markov_sc, (size_t)e_cnt * sizeof(float));
    }

    /* Record overall top-K predicted L+1 experts (unfiltered) for online precision/recall gate */
    {
        q4_ml_candidate_t all_top[Q4_ML_TOP_K];
        uint32_t track_k = (l1_cap > 0u) ? l1_cap : 2u;
        uint32_t nt = ml_select_top_candidates((uint16_t)l1, blend_sc, src_l1, NULL,
                                               e_cnt, track_k, la->cfg.min_confidence, all_top);
        if (nt > 0u) {
            la->pred_pos[l1] = token_pos;
            la->pred_cnt[l1] = (uint8_t)nt;
            for (uint32_t i = 0u; i < nt; i++) {
                la->pred_eids[l1][i] = (uint8_t)all_top[i].expert_id;
            }
        }
    }

    /* Select strictly UNCACHED cold candidates for L+1 */
    out_res->n_l1 = ml_select_top_candidates((uint16_t)l1, blend_sc, src_l1,
                                             resident_mask_l1_opt, e_cnt,
                                             l1_cap, la->cfg.min_confidence,
                                             out_res->l1_cands);

    /* 4. Optional L+2 lookahead (direct L->L+2 skip Markov + 2-hop L->L+1->L+2) */
    if (l2_cap > 0u && !is_recovery_probe && (cur_layer + 2u < la->cfg.num_layers)) {
        const uint32_t l2 = cur_layer + 2u;
        float   sc_l2[Q4_ML_MAX_EXPERTS];
        uint8_t src_l2[Q4_ML_MAX_EXPERTS];
        memset(sc_l2,  0, sizeof(sc_l2));
        memset(src_l2, 0, sizeof(src_l2));

        /* 4a. Direct L -> L+2 skip Markov (weight 0.60) */
        for (uint32_t i = 0u; i < nc; i++) {
            const q4_ml_markov_l2_node_t *nd2 = &la->markov_l2[cur_layer][clean_cur[i]];
            uint32_t rsum = 0u;
            for (uint32_t m = 0u; m < Q4_ML_MARKOV_L2_M; m++) rsum += (uint32_t)nd2->weight[m];
            if (rsum == 0u) continue;
            const float sn = 0.60f * (clean_w[i] / w_sum) / (float)rsum;
            for (uint32_t m = 0u; m < Q4_ML_MARKOV_L2_M; m++) {
                if (nd2->weight[m] == 0u) continue;
                uint8_t dst = nd2->dst[m];
                if (dst < e_cnt) {
                    sc_l2[dst]  += sn * (float)nd2->weight[m];
                    src_l2[dst] |= Q4_ML_SRC_MARKOV_L2;
                }
            }
        }

        /* 4b. 2-hop propagation through top-4 L+1 predicted experts -> markov_l1[L+1] (weight 0.40) */
        q4_ml_candidate_t l1_hubs[4];
        uint32_t n_hubs = ml_select_top_candidates((uint16_t)l1, blend_sc, src_l1, NULL,
                                                   e_cnt, 4u, 0.10f, l1_hubs);
        float hub_sum = 0.0f;
        for (uint32_t h = 0u; h < n_hubs; h++) hub_sum += l1_hubs[h].score;
        if (hub_sum > 1e-9f) {
            for (uint32_t h = 0u; h < n_hubs; h++) {
                const q4_ml_markov_l1_node_t *nd1 = &la->markov_l1[l1][l1_hubs[h].expert_id];
                uint32_t rsum = 0u;
                for (uint32_t m = 0u; m < Q4_ML_MARKOV_L1_M; m++) rsum += (uint32_t)nd1->weight[m];
                if (rsum == 0u) continue;
                const float hn = 0.40f * (l1_hubs[h].score / hub_sum) / (float)rsum;
                for (uint32_t m = 0u; m < Q4_ML_MARKOV_L1_M; m++) {
                    if (nd1->weight[m] == 0u) continue;
                    uint8_t dst = nd1->dst[m];
                    if (dst < e_cnt) {
                        sc_l2[dst]  += hn * (float)nd1->weight[m];
                        src_l2[dst] |= Q4_ML_SRC_MARKOV_2HOP;
                    }
                }
            }
        }

        float max_l2 = 0.0f;
        for (uint32_t e = 0u; e < e_cnt; e++) {
            if (sc_l2[e] > max_l2) max_l2 = sc_l2[e];
        }
        if (max_l2 > 1e-9f) {
            const float inv_l2 = 1.0f / max_l2;
            for (uint32_t e = 0u; e < e_cnt; e++) sc_l2[e] *= inv_l2;
        }

        out_res->n_l2 = ml_select_top_candidates((uint16_t)l2, sc_l2, src_l2,
                                                 resident_mask_l2_opt, e_cnt,
                                                 l2_cap, la->cfg.min_confidence,
                                                 out_res->l2_cands);
    }

    la->stat_predictions_issued++;
    la->stat_cands_emitted_l1 += (uint64_t)out_res->n_l1;
    la->stat_cands_emitted_l2 += (uint64_t)out_res->n_l2;
    const uint32_t total = out_res->n_l1 + out_res->n_l2;
    pthread_mutex_unlock(&la->mu);
    return total;
}

void q4_moe_lookahead_get_stats(const q4_moe_lookahead_t *la,
                                q4_ml_pred_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->memory_bytes = sizeof(struct q4_moe_lookahead);
    if (!la) return;

    q4_moe_lookahead_t *mla = (q4_moe_lookahead_t *)la;
    pthread_mutex_lock(&mla->mu);
    out->observations         = mla->stat_observations;
    out->markov_l1_updates    = mla->stat_markov_l1_updates;
    out->markov_l2_updates    = mla->stat_markov_l2_updates;
    out->momentum_updates     = mla->stat_momentum_updates;
    out->predictions_issued   = mla->stat_predictions_issued;
    out->router_probes_run    = mla->stat_router_probes_run;
    out->momentum_applied     = mla->stat_momentum_applied;
    out->cands_emitted_l1     = mla->stat_cands_emitted_l1;
    out->cands_emitted_l2     = mla->stat_cands_emitted_l2;
    out->scored_predictions   = mla->stat_scored_predictions;
    out->scored_hits          = mla->stat_scored_hits;
    out->scored_total_emitted = mla->stat_scored_total_emitted;
    out->throttled_calls      = mla->stat_throttled_calls;
    out->ema_precision        = mla->ema_precision;
    out->ema_recall           = mla->ema_recall;
    out->active_depth_cap     = mla->active_depth_cap;
    pthread_mutex_unlock(&mla->mu);
}

/* =========================================================================
 * 2. Deterministic Cold-Miss Sub-Chunked Stripe & #154 preadv Run Planner
 * ========================================================================= */

int q4_ml_plan_cold_wave(const q4_ml_miss_req_t *reqs,
                         uint32_t n_reqs,
                         uint32_t num_workers,
                         uint32_t max_stripes_per_expert,
                         uint32_t min_stripe_bytes,
                         bool o_direct,
                         bool prefer_subchunk_low_latency,
                         q4_ml_wave_plan_t *out_plan) {
    if (!reqs || !out_plan || n_reqs == 0u || n_reqs > Q4_ML_MAX_WAVE_MISSES) {
        return -1;
    }
    memset(out_plan, 0, sizeof(*out_plan));

    if (num_workers == 0u) num_workers = 1u;
    if (num_workers > Q4_ML_MAX_WORKERS) num_workers = Q4_ML_MAX_WORKERS;
    if (max_stripes_per_expert == 0u) max_stripes_per_expert = 1u;
    if (max_stripes_per_expert > Q4_ML_MAX_STRIPES) max_stripes_per_expert = Q4_ML_MAX_STRIPES;

    const uint32_t stripe_align = o_direct
                                ? Q4_ML_ODIRECT_ALIGN
                                : ((min_stripe_bytes >= Q4_ML_ODIRECT_ALIGN) ? Q4_ML_ODIRECT_ALIGN : 64u);
    uint32_t eff_min_stripe = (min_stripe_bytes > 0u) ? min_stripe_bytes : Q4_ML_MIN_STRIPE_BYTES_DEF;
    if (eff_min_stripe < stripe_align) eff_min_stripe = stripe_align;

    /* Convert into #154 q4_8gb_io_req_t and run fail-closed sort + contiguous run-merger */
    q4_8gb_io_req_t io_reqs[Q4_ML_MAX_WAVE_MISSES];
    for (uint32_t i = 0u; i < n_reqs; i++) {
        if (!reqs[i].dst_ptr || reqs[i].byte_len == 0u ||
            reqs[i].byte_len > Q4_8GB_MAX_RUN_BYTES_CAP) {
            return -1;
        }
        if (reqs[i].file_offset > (uint64_t)INT64_MAX - (uint64_t)reqs[i].byte_len) {
            return -1;
        }
        io_reqs[i].file_offset = reqs[i].file_offset;
        io_reqs[i].byte_len    = reqs[i].byte_len;
        io_reqs[i].req_id      = i;
        io_reqs[i].dst_ptr     = reqs[i].dst_ptr;
        io_reqs[i].is_dmabuf   = reqs[i].is_dmabuf;
        if (o_direct && !q4_8gb_io_req_is_4k_aligned(&io_reqs[i])) {
            return -1;
        }
    }

    int n_runs = q4_8gb_plan_preadv_runs(io_reqs, n_reqs, Q4_8GB_DEFAULT_MAX_RUN_BYTES,
                                         o_direct, out_plan->sorted_order,
                                         out_plan->runs, Q4_ML_MAX_WAVE_MISSES);
    if (n_runs <= 0) return -1;

    out_plan->n_reqs        = n_reqs;
    out_plan->n_preadv_runs = (uint32_t)n_runs;

    for (uint32_t r = 0u; r < (uint32_t)n_runs; r++) {
        const q4_8gb_preadv_run_t *run = &out_plan->runs[r];
        if (run->count >= 2u) {
            /* Coalesced contiguous run (#154 preadv): preserves 2 MiB sequential UFS burst */
            if (out_plan->n_ops >= Q4_ML_MAX_WAVE_OPS) return -1;
            q4_ml_stripe_op_t *op = &out_plan->ops[out_plan->n_ops++];
            memset(op, 0, sizeof(*op));
            op->kind        = Q4_ML_OP_PREADV_RUN;
            op->run_idx     = r;
            op->file_offset = run->file_offset;
            op->byte_len    = run->total_bytes;
            op->is_dmabuf   = run->any_dmabuf;

            for (uint32_t k = 0u; k < run->count; k++) {
                uint32_t eidx = out_plan->sorted_order[run->first_sorted + k];
                out_plan->stripes_per_req[eidx] = 1u;
            }
            out_plan->n_merged_experts += run->count;
            continue;
        }

        /* Single isolated cold expert: sub-chunk into 2..4 parallel aligned worker stripes */
        const uint32_t eidx = out_plan->sorted_order[run->first_sorted];
        const q4_ml_miss_req_t *rq = &reqs[eidx];
        uint32_t s = 1u;
        if (max_stripes_per_expert >= 2u && num_workers >= 2u &&
            (uint64_t)rq->byte_len >= 2ULL * (uint64_t)eff_min_stripe &&
            n_reqs <= 8u) {
            if (n_reqs <= 2u) {
                s = (num_workers < max_stripes_per_expert) ? num_workers : max_stripes_per_expert;
            } else if (prefer_subchunk_low_latency) {
                s = (max_stripes_per_expert >= 2u) ? 2u : 1u;
            } else if ((uint32_t)n_runs < num_workers) {
                uint32_t share = num_workers / (uint32_t)n_runs;
                if (share > max_stripes_per_expert) share = max_stripes_per_expert;
                s = (share >= 2u) ? share : 1u;
            }
            uint32_t max_by_sz = rq->byte_len / eff_min_stripe;
            if (s > max_by_sz) s = max_by_sz;
            uint32_t units = rq->byte_len / stripe_align;
            if (s > units) s = units;
            if (s < 1u) s = 1u;
        }
        if (out_plan->n_ops + s > Q4_ML_MAX_WAVE_OPS) {
            s = 1u;
            if (out_plan->n_ops + 1u > Q4_ML_MAX_WAVE_OPS) return -1;
        }

        out_plan->stripes_per_req[eidx] = s;
        if (s > 1u) out_plan->n_subchunked_experts++;

        const uint32_t units  = rq->byte_len / stripe_align;
        const uint32_t base_u = units / s;
        const uint32_t rem_u  = units % s;
        uint32_t cur_off = 0u;
        for (uint32_t k = 0u; k < s; k++) {
            uint32_t clen = (k + 1u == s)
                          ? (rq->byte_len - cur_off)
                          : ((base_u + ((k < rem_u) ? 1u : 0u)) * stripe_align);
            q4_ml_stripe_op_t *op = &out_plan->ops[out_plan->n_ops++];
            memset(op, 0, sizeof(*op));
            op->kind        = Q4_ML_OP_STRIPE_READ;
            op->expert_idx  = eidx;
            op->stripe_idx  = k;
            op->file_offset = rq->file_offset + (uint64_t)cur_off;
            op->byte_len    = clen;
            op->dst_ptr     = rq->dst_ptr + cur_off;
            op->is_dmabuf   = rq->is_dmabuf;
            cur_off        += clen;
        }
    }

    return 0;
}

/* =========================================================================
 * 3. Async all_hit Staging + Multi-Stripe Worker Pool (q4_ml_streamer_t)
 * ========================================================================= */

#define ML_STG_FREE      0u
#define ML_STG_PENDING   1u
#define ML_STG_READING   2u
#define ML_STG_READY     3u
#define ML_STG_PROMOTING 4u
#define ML_STG_CANCELLED 5u

static inline uint64_t ml_stg_pack(uint32_t gen, uint32_t state) {
    return ((uint64_t)gen << 32) | (uint64_t)state;
}
static inline uint32_t ml_stg_gen(uint64_t sg)   { return (uint32_t)(sg >> 32); }
static inline uint32_t ml_stg_state(uint64_t sg) { return (uint32_t)(sg & 0xFFFFFFFFu); }

static inline uint64_t ml_vmem_key(uint16_t layer_id, uint16_t expert_id) {
    return (0x4D4CULL << 32) | ((uint64_t)layer_id << 16) | (uint64_t)expert_id;
}

typedef struct ml_stg_slot {
    uint32_t         slot_id;
    uint8_t         *buf;
    uint32_t         stride_bytes;
    bool             owns_buf;
    bool             is_dmabuf;

    /* Protected by st->stg_mu; state_gen mirrored atomically for fast reads */
    _Atomic uint64_t state_gen;
    uint32_t         gen;
    uint32_t         state;
    uint16_t         layer_id;
    uint16_t         expert_id;
    uint64_t         file_offset;
    uint32_t         byte_len;
    bool             expire_after_read;
    bool             vmem_tracked;
    uint64_t         vmem_key;

    /* Optional in-flight wave promotion handoff (protected by st->stg_mu) */
    q4_ml_wave_t    *attached_wave;
    uint32_t         attached_wave_idx;
    uint8_t         *attached_dst_ptr;
} ml_stg_slot_t;

typedef enum ml_work_kind {
    ML_WORK_DEMAND_STRIPE = 0,
    ML_WORK_DEMAND_PREADV = 1,
    ML_WORK_LOOKAHEAD_RUN = 2
} ml_work_kind_t;

typedef struct ml_work_item {
    ml_work_kind_t kind;
    /* Demand stripe / preadv fields */
    q4_ml_wave_t  *wave;
    uint32_t       op_idx;
    /* Lookahead run fields (supports #154 contiguous preadv across multiple staging slots) */
    uint32_t       n_stg;
    uint32_t       stg_ids[Q4_ML_MAX_STAGING_SLOTS];
    uint32_t       stg_gens[Q4_ML_MAX_STAGING_SLOTS];
} ml_work_item_t;

#define ML_DEMAND_Q_CAP 512u
#define ML_PF_Q_CAP     128u

struct q4_ml_streamer {
    int                       fd;
    bool                      o_direct;
    uint32_t                  num_workers;
    uint32_t                  max_stripes_per_expert;
    uint32_t                  min_stripe_bytes;
    bool                      prefer_subchunk_low_latency;
    uint32_t                  artificial_io_delay_us;
    q4_vmem_policy_t         *vmem_policy; /* Non-owning, guarded by stg_mu */

    q4_demand_priority_gate_t demand_gate;

    /* Dedicated non-evicting lookahead staging slots */
    ml_stg_slot_t             stg[Q4_ML_MAX_STAGING_SLOTS];
    uint32_t                  n_stg_slots;
    uint32_t                  stg_stride_bytes;
    pthread_mutex_t           stg_mu;
    pthread_cond_t            stg_cv;
    bool                      stg_sync_init;

    /* 2-lane priority work queues (demand_q strictly preempts pf_q) */
    ml_work_item_t            demand_q[ML_DEMAND_Q_CAP];
    uint32_t                  dq_head, dq_tail, dq_count;
    ml_work_item_t            pf_q[ML_PF_Q_CAP];
    uint32_t                  pq_head, pq_tail, pq_count;
    uint32_t                  pf_in_flight; /* Queued + running lookahead work items (under q_mu) */
    bool                      stop;
    pthread_mutex_t           q_mu;
    pthread_cond_t            q_cv;
    pthread_cond_t            drain_cv;
    bool                      q_sync_init;

    pthread_t                 workers[Q4_ML_MAX_WORKERS];
    uint32_t                  workers_started;

    /* Lock-free atomic telemetry counters */
    _Atomic uint64_t          stat_all_hit_dispatches;
    _Atomic uint64_t          stat_all_hit_deferred_demand;
    _Atomic uint64_t          stat_lookahead_enqueued;
    _Atomic uint64_t          stat_lookahead_preadv_runs;
    _Atomic uint64_t          stat_lookahead_completed;
    _Atomic uint64_t          stat_lookahead_cancelled;
    _Atomic uint64_t          stat_lookahead_expired;
    _Atomic uint64_t          stat_lookahead_hits_ready;
    _Atomic uint64_t          stat_lookahead_hits_inflight;
    _Atomic uint64_t          stat_lookahead_promoted_pending;
    _Atomic uint64_t          stat_cold_waves_submitted;
    _Atomic uint64_t          stat_cold_experts_demanded;
    _Atomic uint64_t          stat_cold_stripes_executed;
    _Atomic uint64_t          stat_cold_preadv_runs_executed;
    _Atomic uint64_t          stat_cold_bytes_read;
    _Atomic uint64_t          stat_lookahead_bytes_read;
    _Atomic uint64_t          stat_io_errors;
    _Atomic uint64_t          stat_vmem_spec_admits;
    _Atomic uint64_t          stat_vmem_spec_promotions;
    _Atomic uint64_t          stat_vmem_spec_discards;
};

static int ml_ensure_worker_bounce(uint8_t **io_bounce, size_t *io_cap, size_t need_bytes) {
    size_t align = q4_page_align_bytes();
    if (align < Q4_ML_ODIRECT_ALIGN) align = Q4_ML_ODIRECT_ALIGN;
    size_t sz = (need_bytes + (size_t)(Q4_ML_ODIRECT_ALIGN - 1u))
              & ~(size_t)(Q4_ML_ODIRECT_ALIGN - 1u);
    if (sz < Q4_ML_ODIRECT_ALIGN) sz = Q4_ML_ODIRECT_ALIGN;
    if (*io_bounce && *io_cap >= sz) return 0;
    void *p = NULL;
    if (posix_memalign(&p, align, sz) != 0 || !p) return -1;
    free(*io_bounce);
    *io_bounce = (uint8_t *)p;
    *io_cap    = sz;
    return 0;
}

static int ml_pread_exact(int fd, uint8_t *dst, size_t len, uint64_t off, bool o_direct, int *out_err) {
    if (out_err) *out_err = 0;
    size_t done = 0u;
    while (done < len) {
        ssize_t r = pread(fd, dst + done, len - done, (off_t)(off + (uint64_t)done));
        if (r < 0) {
            int e = errno;
            if (e == EINTR) continue;
            if (out_err) *out_err = e;
            return -1;
        }
        if (r == 0) {
            if (out_err) *out_err = EIO;
            return -1;
        }
        done += (size_t)r;
    }
    if (!o_direct && done > 0u) {
        (void)q4_fadvise_dontneed(fd, off, (uint64_t)done);
    }
    return 0;
}

static int ml_read_chunk_safe(int fd, bool o_direct, uint8_t *dst, uint32_t len,
                              uint64_t off, bool is_dmabuf,
                              uint8_t **io_bounce, size_t *io_bounce_cap) {
    if (!dst || len == 0u || fd < 0) return -1;
    const bool dst_unaligned = o_direct && ((((uintptr_t)dst) & (Q4_ML_ODIRECT_ALIGN - 1u)) != 0u);
    if (o_direct && (is_dmabuf || dst_unaligned)) {
        if (ml_ensure_worker_bounce(io_bounce, io_bounce_cap, (size_t)len) != 0) return -1;
        if (ml_pread_exact(fd, *io_bounce, (size_t)len, off, o_direct, NULL) != 0) return -1;
        memcpy(dst, *io_bounce, (size_t)len);
        return 0;
    }
    int err = 0;
    if (ml_pread_exact(fd, dst, (size_t)len, off, o_direct, &err) == 0) {
        return 0;
    }
    if (o_direct && (err == EFAULT || err == EINVAL)) {
        if (ml_ensure_worker_bounce(io_bounce, io_bounce_cap, (size_t)len) != 0) return -1;
        if (ml_pread_exact(fd, *io_bounce, (size_t)len, off, o_direct, NULL) != 0) return -1;
        memcpy(dst, *io_bounce, (size_t)len);
        return 0;
    }
    return -1;
}

static void ml_maybe_sleep_us(uint32_t delay_us) {
    if (delay_us == 0u) return;
    struct timespec ts;
    ts.tv_sec  = (time_t)(delay_us / 1000000u);
    ts.tv_nsec = (long)((delay_us % 1000000u) * 1000u);
    while (nanosleep(&ts, &ts) == -1 && errno == EINTR) {
        /* retry remaining sleep */
    }
}

/* Idempotently release demand priority gate and wake any waiting lookahead workers */
static void ml_wave_release_gate_once(q4_ml_streamer_t *st, q4_ml_wave_t *wave) {
    if (!st || !wave) return;
    if (!atomic_exchange_explicit(&wave->gate_released, true, memory_order_acq_rel)) {
        q4_demand_gate_exit(&st->demand_gate);
        pthread_mutex_lock(&st->q_mu);
        if (st->pq_count > 0u) {
            pthread_cond_broadcast(&st->q_cv);
        }
        pthread_mutex_unlock(&st->q_mu);
    }
}

/* Complete 1 stripe of expert_idx and decrement wave->ops_remaining under wait_mu
 * so wave teardown can NEVER race with the last worker unlocking wait_mu! */
static void ml_wave_finish_stripe_op(q4_ml_streamer_t *st,
                                     q4_ml_wave_t *wave,
                                     uint32_t expert_idx,
                                     bool ok) {
    if (!ok) {
        atomic_fetch_or_explicit(&wave->expert_err[expert_idx], 1u, memory_order_release);
        atomic_fetch_add_explicit(&st->stat_io_errors, 1ULL, memory_order_relaxed);
    }

    uint32_t prev = atomic_fetch_sub_explicit(&wave->stripes_rem[expert_idx], 1u, memory_order_acq_rel);
    bool expert_finished = (prev == 1u);
    bool wave_experts_all_done = false;
    if (expert_finished) {
        uint32_t err = atomic_load_explicit(&wave->expert_err[expert_idx], memory_order_acquire);
        atomic_store_explicit(&wave->ready_ts_ns[expert_idx], q4_now_ns(), memory_order_relaxed);
        const uint64_t bit = 1ULL << expert_idx;
        if (err == 0u) {
            atomic_fetch_or_explicit(&wave->miss_ready_mask, bit, memory_order_release);
        } else {
            atomic_fetch_or_explicit(&wave->miss_error_mask, bit, memory_order_release);
        }
        uint32_t done = atomic_fetch_add_explicit(&wave->experts_done, 1u, memory_order_acq_rel) + 1u;
        if (done == wave->n_reqs) {
            wave_experts_all_done = true;
        }
    }

    if (wave_experts_all_done) {
        ml_wave_release_gate_once(st, wave);
    }

    /* Final worker synchronization: decrement ops_remaining UNDER wait_mu before broadcast */
    pthread_mutex_lock(&wave->wait_mu);
    uint32_t prev_ops = atomic_fetch_sub_explicit(&wave->ops_remaining, 1u, memory_order_acq_rel);
    if (expert_finished || prev_ops == 1u) {
        pthread_cond_broadcast(&wave->wait_cv);
    }
    pthread_mutex_unlock(&wave->wait_mu);
}

/* Complete a multi-expert #154 preadv run op and flip ALL expert bits in that run */
static void ml_wave_finish_preadv_op(q4_ml_streamer_t *st,
                                     q4_ml_wave_t *wave,
                                     uint32_t run_idx,
                                     bool ok) {
    const q4_8gb_preadv_run_t *run = &wave->plan.runs[run_idx];
    uint64_t run_mask = 0ULL;
    const uint64_t now_ts = q4_now_ns();
    for (uint32_t k = 0u; k < run->count; k++) {
        uint32_t eidx = wave->plan.sorted_order[run->first_sorted + k];
        run_mask |= (1ULL << eidx);
        atomic_store_explicit(&wave->ready_ts_ns[eidx], now_ts, memory_order_relaxed);
        atomic_store_explicit(&wave->stripes_rem[eidx], 0u, memory_order_release);
        if (!ok) {
            atomic_fetch_or_explicit(&wave->expert_err[eidx], 1u, memory_order_release);
        }
    }

    if (ok) {
        atomic_fetch_or_explicit(&wave->miss_ready_mask, run_mask, memory_order_release);
    } else {
        atomic_fetch_or_explicit(&wave->miss_error_mask, run_mask, memory_order_release);
        atomic_fetch_add_explicit(&st->stat_io_errors, (uint64_t)run->count, memory_order_relaxed);
    }

    uint32_t done = atomic_fetch_add_explicit(&wave->experts_done, run->count, memory_order_acq_rel) + run->count;
    if (done == wave->n_reqs) {
        ml_wave_release_gate_once(st, wave);
    }

    pthread_mutex_lock(&wave->wait_mu);
    atomic_fetch_sub_explicit(&wave->ops_remaining, 1u, memory_order_acq_rel);
    pthread_cond_broadcast(&wave->wait_cv);
    pthread_mutex_unlock(&wave->wait_mu);
}

/* Optional #152 anti-Belady tracking: admit speculative slot cleanly (never evict PINNED/HOT) */
static void ml_vmem_admit_speculative_locked(q4_ml_streamer_t *st, ml_stg_slot_t *s) {
    if (!st->vmem_policy || s->vmem_tracked) return;
    q4_vmem_policy_t *vp = st->vmem_policy;
    uint64_t key = ml_vmem_key(s->layer_id, s->expert_id);
    if (q4_vmem_policy_contains(vp, key, NULL, NULL)) {
        /* Already tracked/promoted in VMEM policy: do NOT claim speculative ownership
         * so expiring this staging slot can NEVER remove an existing hot/demanded entry! */
        return;
    }
    /* Only evict non-hot speculative/cyclic Tier-0/Tier-1 victims if VMEM policy is full;
     * NEVER evict Tier-2 Hot (Arabic/Code core), Tier-3 Small, Tier-4 Huge, or PINNED! */
    if (vp->capacity_bytes > 0ULL && vp->mapped_bytes + (uint64_t)s->byte_len > vp->capacity_bytes) {
        q4_vmem_tier_t vtier = Q4_VMEM_TIER_DETACHED;
        uint64_t vkey = 0ULL;
        uint64_t vsz  = 0ULL;
        while (vp->mapped_bytes + (uint64_t)s->byte_len > vp->capacity_bytes &&
               q4_vmem_policy_peek_victim(vp, &vkey, &vsz, &vtier)) {
            if (vtier != Q4_VMEM_TIER_CYCLIC_MRU && vtier != Q4_VMEM_TIER_YOUNG_MEDIUM_LRU) {
                /* Stop: never let an unused speculative prefetch evict hot/protected core experts! */
                return;
            }
            (void)q4_vmem_policy_evict_one(vp, NULL, NULL, NULL);
        }
    }
    if (vp->capacity_bytes == 0ULL || vp->mapped_bytes + (uint64_t)s->byte_len <= vp->capacity_bytes) {
        if (q4_vmem_policy_insert(vp, key, (uint64_t)s->byte_len, 0u)) {
            s->vmem_tracked = true;
            s->vmem_key     = key;
            atomic_fetch_add_explicit(&st->stat_vmem_spec_admits, 1ULL, memory_order_relaxed);
        }
    }
}

static void ml_vmem_discard_speculative_locked(q4_ml_streamer_t *st, ml_stg_slot_t *s) {
    if (!st->vmem_policy || !s->vmem_tracked) return;
    if (q4_vmem_policy_remove(st->vmem_policy, s->vmem_key)) {
        atomic_fetch_add_explicit(&st->stat_vmem_spec_discards, 1ULL, memory_order_relaxed);
    }
    s->vmem_tracked = false;
    s->vmem_key     = 0ULL;
}

static void ml_vmem_promote_demanded_locked(q4_ml_streamer_t *st, ml_stg_slot_t *s) {
    if (!st->vmem_policy || !s->vmem_tracked) return;
    (void)q4_vmem_policy_touch(st->vmem_policy, s->vmem_key);
    atomic_fetch_add_explicit(&st->stat_vmem_spec_promotions, 1ULL, memory_order_relaxed);
    s->vmem_tracked = false;
    s->vmem_key     = 0ULL;
}

static void ml_exec_lookahead_run(q4_ml_streamer_t *st,
                                  const ml_work_item_t *item,
                                  uint8_t **io_bounce,
                                  size_t *io_bounce_cap) {
    uint32_t active_ids[Q4_ML_MAX_STAGING_SLOTS];
    uint32_t active_gens[Q4_ML_MAX_STAGING_SLOTS];
    q4_8gb_io_req_t io_reqs[Q4_ML_MAX_STAGING_SLOTS];
    uint32_t n_act = 0u;

    /* 1. Transition still-valid PENDING staging slots -> READING under stg_mu */
    pthread_mutex_lock(&st->stg_mu);
    for (uint32_t i = 0u; i < item->n_stg && i < Q4_ML_MAX_STAGING_SLOTS; i++) {
        uint32_t sid = item->stg_ids[i];
        uint32_t gen = item->stg_gens[i];
        if (sid >= st->n_stg_slots) continue;
        ml_stg_slot_t *s = &st->stg[sid];
        if (s->state != ML_STG_PENDING || s->gen != gen) continue;
        s->state = ML_STG_READING;
        atomic_store_explicit(&s->state_gen, ml_stg_pack(s->gen, ML_STG_READING), memory_order_release);

        io_reqs[n_act].file_offset = s->file_offset;
        io_reqs[n_act].byte_len    = s->byte_len;
        io_reqs[n_act].req_id      = n_act;
        io_reqs[n_act].dst_ptr     = s->buf;
        io_reqs[n_act].is_dmabuf   = s->is_dmabuf;
        active_ids[n_act]          = sid;
        active_gens[n_act]         = gen;
        n_act++;
    }
    pthread_mutex_unlock(&st->stg_mu);

    if (n_act == 0u) return;

    if (st->artificial_io_delay_us > 0u) {
        ml_maybe_sleep_us(st->artificial_io_delay_us);
    }

    /* 2. Execute UFS I/O outside stg_mu (coalesced #154 preadv when >=2 contiguous!) */
    bool slot_ok[Q4_ML_MAX_STAGING_SLOTS];
    memset(slot_ok, 0, sizeof(slot_ok));
    uint64_t bytes_done = 0ULL;

    if (n_act >= 2u) {
        uint32_t order[Q4_ML_MAX_STAGING_SLOTS];
        q4_8gb_preadv_run_t runs[Q4_ML_MAX_STAGING_SLOTS];
        int nr = q4_8gb_plan_preadv_runs(io_reqs, n_act, Q4_8GB_DEFAULT_MAX_RUN_BYTES,
                                         st->o_direct, order, runs, Q4_ML_MAX_STAGING_SLOTS);
        if (nr > 0) {
            q4_8gb_preadv_stats_t pstats;
            if (q4_8gb_exec_preadv_runs(st->fd, st->o_direct, io_reqs, n_act,
                                        order, runs, (uint32_t)nr, &pstats) == 0) {
                for (uint32_t i = 0u; i < n_act; i++) slot_ok[i] = true;
                bytes_done = pstats.bytes_read;
                atomic_fetch_add_explicit(&st->stat_lookahead_preadv_runs, (uint64_t)nr, memory_order_relaxed);
            } else {
                /* Per-slot fallback if any slot in run failed */
                for (uint32_t i = 0u; i < n_act; i++) {
                    if (ml_read_chunk_safe(st->fd, st->o_direct, io_reqs[i].dst_ptr,
                                           io_reqs[i].byte_len, io_reqs[i].file_offset,
                                           io_reqs[i].is_dmabuf, io_bounce, io_bounce_cap) == 0) {
                        slot_ok[i] = true;
                        bytes_done += (uint64_t)io_reqs[i].byte_len;
                    }
                }
            }
        } else {
            for (uint32_t i = 0u; i < n_act; i++) {
                if (ml_read_chunk_safe(st->fd, st->o_direct, io_reqs[i].dst_ptr,
                                       io_reqs[i].byte_len, io_reqs[i].file_offset,
                                       io_reqs[i].is_dmabuf, io_bounce, io_bounce_cap) == 0) {
                    slot_ok[i] = true;
                    bytes_done += (uint64_t)io_reqs[i].byte_len;
                }
            }
        }
    } else {
        if (ml_read_chunk_safe(st->fd, st->o_direct, io_reqs[0].dst_ptr,
                               io_reqs[0].byte_len, io_reqs[0].file_offset,
                               io_reqs[0].is_dmabuf, io_bounce, io_bounce_cap) == 0) {
            slot_ok[0] = true;
            bytes_done = (uint64_t)io_reqs[0].byte_len;
        }
    }

    if (bytes_done > 0ULL) {
        atomic_fetch_add_explicit(&st->stat_lookahead_bytes_read, bytes_done, memory_order_relaxed);
    }

    /* 3. Publish READY, handle attached in-flight wave promotion (0 duplicate UFS!), or expire */
    typedef struct ml_prom_handoff {
        uint32_t      sid;
        uint32_t      gen;
        uint32_t      byte_len;
        uint8_t      *src_buf;
        q4_ml_wave_t *wave;
        uint32_t      wave_idx;
        uint8_t      *dst_ptr;
        bool          ok;
    } ml_prom_handoff_t;
    ml_prom_handoff_t promos[Q4_ML_MAX_STAGING_SLOTS];
    uint32_t n_promos = 0u;

    pthread_mutex_lock(&st->stg_mu);
    for (uint32_t i = 0u; i < n_act; i++) {
        ml_stg_slot_t *s = &st->stg[active_ids[i]];
        if (s->gen != active_gens[i] || s->state != ML_STG_READING) continue;

        if (s->attached_wave != NULL) {
            /* Move to private PROMOTING state so memcpy runs outside stg_mu with 0 data races */
            promos[n_promos].sid      = s->slot_id;
            promos[n_promos].gen      = s->gen;
            promos[n_promos].byte_len = s->byte_len;
            promos[n_promos].src_buf  = s->buf;
            promos[n_promos].wave     = s->attached_wave;
            promos[n_promos].wave_idx = s->attached_wave_idx;
            promos[n_promos].dst_ptr  = s->attached_dst_ptr;
            promos[n_promos].ok       = slot_ok[i];
            n_promos++;

            s->attached_wave     = NULL;
            s->attached_wave_idx = 0u;
            s->attached_dst_ptr  = NULL;
            s->state             = ML_STG_PROMOTING;
            atomic_store_explicit(&s->state_gen, ml_stg_pack(s->gen, ML_STG_PROMOTING), memory_order_release);
            if (slot_ok[i]) {
                ml_vmem_admit_speculative_locked(st, s);
                ml_vmem_promote_demanded_locked(st, s);
                atomic_fetch_add_explicit(&st->stat_lookahead_completed, 1ULL, memory_order_relaxed);
            } else {
                ml_vmem_discard_speculative_locked(st, s);
            }
        } else if (!slot_ok[i] || s->expire_after_read) {
            ml_vmem_discard_speculative_locked(st, s);
            s->expire_after_read = false;
            s->state             = ML_STG_FREE;
            atomic_store_explicit(&s->state_gen, ml_stg_pack(s->gen, ML_STG_FREE), memory_order_release);
            if (!slot_ok[i]) {
                atomic_fetch_add_explicit(&st->stat_io_errors, 1ULL, memory_order_relaxed);
            }
        } else {
            s->state = ML_STG_READY;
            atomic_store_explicit(&s->state_gen, ml_stg_pack(s->gen, ML_STG_READY), memory_order_release);
            ml_vmem_admit_speculative_locked(st, s);
            atomic_fetch_add_explicit(&st->stat_lookahead_completed, 1ULL, memory_order_relaxed);
        }
    }
    pthread_cond_broadcast(&st->stg_cv);
    pthread_mutex_unlock(&st->stg_mu);

    /* Copy promoted payloads outside stg_mu, release slots to FREE, and flip miss_ready_mask */
    for (uint32_t p = 0u; p < n_promos; p++) {
        if (promos[p].ok && promos[p].dst_ptr && promos[p].src_buf) {
            memcpy(promos[p].dst_ptr, promos[p].src_buf, (size_t)promos[p].byte_len);
        }
        pthread_mutex_lock(&st->stg_mu);
        ml_stg_slot_t *s = &st->stg[promos[p].sid];
        if (s->gen == promos[p].gen && s->state == ML_STG_PROMOTING) {
            s->expire_after_read = false;
            s->state             = ML_STG_FREE;
            atomic_store_explicit(&s->state_gen, ml_stg_pack(s->gen, ML_STG_FREE), memory_order_release);
            pthread_cond_broadcast(&st->stg_cv);
        }
        pthread_mutex_unlock(&st->stg_mu);

        ml_wave_finish_stripe_op(st, promos[p].wave, promos[p].wave_idx, promos[p].ok);
    }
}

static void *ml_worker_main(void *arg) {
    q4_ml_streamer_t *st = (q4_ml_streamer_t *)arg;
    (void)q4_thread_pin_non_prime(true);
    uint8_t *bounce = NULL;
    size_t   bounce_cap = 0u;

    for (;;) {
        ml_work_item_t item;
        bool from_pf = false;

        pthread_mutex_lock(&st->q_mu);
        for (;;) {
            if (st->dq_count > 0u) {
                const bool was_full = (st->dq_count >= ML_DEMAND_Q_CAP);
                item = st->demand_q[st->dq_head];
                st->dq_head = (st->dq_head + 1u) % ML_DEMAND_Q_CAP;
                st->dq_count--;
                if (was_full) pthread_cond_broadcast(&st->q_cv);
                from_pf = false;
                break;
            }
            if (!st->stop && st->pq_count > 0u && !q4_demand_gate_has_demand(&st->demand_gate)) {
                item = st->pf_q[st->pq_head];
                st->pq_head = (st->pq_head + 1u) % ML_PF_Q_CAP;
                st->pq_count--;
                from_pf = true;
                break;
            }
            if (st->stop) {
                /* On shutdown, drain queued pf_q accounting cleanly so nothing hangs */
                if (st->pq_count > 0u) {
                    st->pf_in_flight = (st->pf_in_flight >= st->pq_count)
                                     ? (st->pf_in_flight - st->pq_count) : 0u;
                    st->pq_count = 0u;
                    st->pq_head  = 0u;
                    st->pq_tail  = 0u;
                    pthread_cond_broadcast(&st->drain_cv);
                }
                pthread_mutex_unlock(&st->q_mu);
                free(bounce);
                return NULL;
            }
            pthread_cond_wait(&st->q_cv, &st->q_mu);
        }
        pthread_mutex_unlock(&st->q_mu);

        if (item.kind == ML_WORK_DEMAND_STRIPE) {
            const q4_ml_stripe_op_t *op = &item.wave->plan.ops[item.op_idx];
            if (st->artificial_io_delay_us > 0u) {
                ml_maybe_sleep_us(st->artificial_io_delay_us);
            }
            bool ok = (ml_read_chunk_safe(st->fd, st->o_direct, op->dst_ptr, op->byte_len,
                                          op->file_offset, op->is_dmabuf,
                                          &bounce, &bounce_cap) == 0);
            if (ok) {
                atomic_fetch_add_explicit(&st->stat_cold_bytes_read, (uint64_t)op->byte_len,
                                          memory_order_relaxed);
            }
            atomic_fetch_add_explicit(&st->stat_cold_stripes_executed, 1ULL, memory_order_relaxed);
            ml_wave_finish_stripe_op(st, item.wave, op->expert_idx, ok);
        } else if (item.kind == ML_WORK_DEMAND_PREADV) {
            const q4_ml_stripe_op_t *op = &item.wave->plan.ops[item.op_idx];
            const q4_8gb_preadv_run_t *run = &item.wave->plan.runs[op->run_idx];
            if (st->artificial_io_delay_us > 0u) {
                ml_maybe_sleep_us(st->artificial_io_delay_us);
            }
            q4_8gb_io_req_t sub_reqs[Q4_ML_MAX_WAVE_MISSES];
            uint32_t sub_order[Q4_ML_MAX_WAVE_MISSES];
            q4_8gb_preadv_run_t single_run = *run;
            single_run.first_sorted = 0u;
            for (uint32_t k = 0u; k < run->count; k++) {
                uint32_t eidx = item.wave->plan.sorted_order[run->first_sorted + k];
                const q4_ml_miss_req_t *rq = &item.wave->reqs[eidx];
                sub_reqs[k].file_offset = rq->file_offset;
                sub_reqs[k].byte_len    = rq->byte_len;
                sub_reqs[k].req_id      = eidx;
                sub_reqs[k].dst_ptr     = rq->dst_ptr;
                sub_reqs[k].is_dmabuf   = rq->is_dmabuf;
                sub_order[k]            = k;
            }
            q4_8gb_preadv_stats_t pstats;
            bool ok = (q4_8gb_exec_preadv_runs(st->fd, st->o_direct, sub_reqs, run->count,
                                               sub_order, &single_run, 1u, &pstats) == 0);
            if (ok) {
                atomic_fetch_add_explicit(&st->stat_cold_bytes_read, pstats.bytes_read,
                                          memory_order_relaxed);
            }
            atomic_fetch_add_explicit(&st->stat_cold_preadv_runs_executed, 1ULL, memory_order_relaxed);
            ml_wave_finish_preadv_op(st, item.wave, op->run_idx, ok);
        } else if (item.kind == ML_WORK_LOOKAHEAD_RUN) {
            ml_exec_lookahead_run(st, &item, &bounce, &bounce_cap);
            if (from_pf) {
                pthread_mutex_lock(&st->q_mu);
                if (st->pf_in_flight > 0u) st->pf_in_flight--;
                if (st->pf_in_flight == 0u) {
                    pthread_cond_broadcast(&st->drain_cv);
                }
                pthread_mutex_unlock(&st->q_mu);
            }
        }
    }
}

void q4_ml_streamer_cfg_default(q4_ml_streamer_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->fd                         = -1;
    cfg->o_direct                   = false;
    cfg->num_workers                = Q4_ML_DEFAULT_WORKERS;
    cfg->max_stripes_per_expert     = Q4_ML_MAX_STRIPES;
    cfg->min_stripe_bytes           = Q4_ML_MIN_STRIPE_BYTES_DEF;
    cfg->num_staging_slots          = 8u;
    cfg->staging_slot_bytes         = 1280u * 1024u; /* Covers fq1p5 (592K)..t4 (1184K+) */
    cfg->prefer_subchunk_low_latency = true;
}

q4_ml_streamer_t *q4_ml_streamer_create(const q4_ml_streamer_cfg_t *cfg) {
    if (!cfg || cfg->fd < 0) return NULL;
    q4_ml_streamer_t *st = (q4_ml_streamer_t *)calloc(1, sizeof(*st));
    if (!st) return NULL;

    st->fd                         = cfg->fd;
    st->o_direct                   = cfg->o_direct;
    st->num_workers                = (cfg->num_workers >= 1u && cfg->num_workers <= Q4_ML_MAX_WORKERS)
                                   ? cfg->num_workers : Q4_ML_DEFAULT_WORKERS;
    st->max_stripes_per_expert     = (cfg->max_stripes_per_expert >= 1u && cfg->max_stripes_per_expert <= Q4_ML_MAX_STRIPES)
                                   ? cfg->max_stripes_per_expert : Q4_ML_MAX_STRIPES;
    st->min_stripe_bytes           = (cfg->min_stripe_bytes > 0u) ? cfg->min_stripe_bytes : Q4_ML_MIN_STRIPE_BYTES_DEF;
    if (st->o_direct && st->min_stripe_bytes < Q4_ML_ODIRECT_ALIGN) {
        st->min_stripe_bytes = Q4_ML_ODIRECT_ALIGN;
    }
    st->prefer_subchunk_low_latency = cfg->prefer_subchunk_low_latency;
    st->artificial_io_delay_us      = cfg->artificial_io_delay_us;
    st->vmem_policy                 = cfg->vmem_policy;

    q4_demand_gate_init(&st->demand_gate);

    if (pthread_mutex_init(&st->stg_mu, NULL) != 0) {
        q4_ml_streamer_destroy(st);
        return NULL;
    }
    if (pthread_cond_init(&st->stg_cv, NULL) != 0) {
        pthread_mutex_destroy(&st->stg_mu);
        q4_ml_streamer_destroy(st);
        return NULL;
    }
    st->stg_sync_init = true;

    if (pthread_mutex_init(&st->q_mu, NULL) != 0) {
        q4_ml_streamer_destroy(st);
        return NULL;
    }
    if (pthread_cond_init(&st->q_cv, NULL) != 0) {
        pthread_mutex_destroy(&st->q_mu);
        q4_ml_streamer_destroy(st);
        return NULL;
    }
    if (pthread_cond_init(&st->drain_cv, NULL) != 0) {
        pthread_cond_destroy(&st->q_cv);
        pthread_mutex_destroy(&st->q_mu);
        q4_ml_streamer_destroy(st);
        return NULL;
    }
    st->q_sync_init = true;

    /* Allocate or bind dedicated non-evicting lookahead staging slots */
    uint32_t n_stg = cfg->num_staging_slots;
    if (n_stg > Q4_ML_MAX_STAGING_SLOTS) n_stg = Q4_ML_MAX_STAGING_SLOTS;
    uint32_t stride = cfg->staging_slot_bytes;
    if (n_stg > 0u && stride > Q4_8GB_MAX_RUN_BYTES_CAP) {
        q4_ml_streamer_destroy(st);
        return NULL;
    }
    if (n_stg > 0u && stride > 0u) {
        if (st->o_direct) {
            stride = (stride + (Q4_ML_ODIRECT_ALIGN - 1u)) & ~(Q4_ML_ODIRECT_ALIGN - 1u);
        }
        size_t palign = q4_page_align_bytes();
        if (palign < Q4_ML_ODIRECT_ALIGN) palign = Q4_ML_ODIRECT_ALIGN;
        st->n_stg_slots      = n_stg;
        st->stg_stride_bytes = stride;
        for (uint32_t i = 0u; i < n_stg; i++) {
            ml_stg_slot_t *s = &st->stg[i];
            s->slot_id      = i;
            s->stride_bytes = stride;
            s->gen          = 1u;
            s->state        = ML_STG_FREE;
            atomic_init(&s->state_gen, ml_stg_pack(1u, ML_STG_FREE));
            if (cfg->ext_staging_ptrs && cfg->ext_staging_ptrs[i]) {
                s->buf       = cfg->ext_staging_ptrs[i];
                s->owns_buf  = false;
                s->is_dmabuf = cfg->ext_staging_is_dmabuf;
            } else {
                void *mem = NULL;
                if (posix_memalign(&mem, palign, (size_t)stride) != 0 || !mem) {
                    q4_ml_streamer_destroy(st);
                    return NULL;
                }
                s->buf       = (uint8_t *)mem;
                s->owns_buf  = true;
                s->is_dmabuf = false;
            }
        }
    }

    for (uint32_t t = 0u; t < st->num_workers; t++) {
        if (pthread_create(&st->workers[t], NULL, ml_worker_main, st) != 0) {
            q4_ml_streamer_destroy(st);
            return NULL;
        }
        st->workers_started++;
    }

    return st;
}

void q4_ml_streamer_destroy(q4_ml_streamer_t *st) {
    if (!st) return;
    if (st->q_sync_init) {
        pthread_mutex_lock(&st->q_mu);
        st->stop = true;
        pthread_cond_broadcast(&st->q_cv);
        pthread_mutex_unlock(&st->q_mu);
        for (uint32_t t = 0u; t < st->workers_started; t++) {
            (void)pthread_join(st->workers[t], NULL);
        }
        st->workers_started = 0u;
    }
    if (st->stg_sync_init) {
        pthread_mutex_lock(&st->stg_mu);
        for (uint32_t i = 0u; i < st->n_stg_slots; i++) {
            ml_vmem_discard_speculative_locked(st, &st->stg[i]);
            if (st->stg[i].owns_buf) {
                free(st->stg[i].buf);
                st->stg[i].buf      = NULL;
                st->stg[i].owns_buf = false;
            }
        }
        pthread_mutex_unlock(&st->stg_mu);
        pthread_cond_destroy(&st->stg_cv);
        pthread_mutex_destroy(&st->stg_mu);
        st->stg_sync_init = false;
    } else {
        for (uint32_t i = 0u; i < st->n_stg_slots; i++) {
            if (st->stg[i].owns_buf) {
                free(st->stg[i].buf);
                st->stg[i].buf      = NULL;
                st->stg[i].owns_buf = false;
            }
        }
    }
    if (st->q_sync_init) {
        pthread_cond_destroy(&st->drain_cv);
        pthread_cond_destroy(&st->q_cv);
        pthread_mutex_destroy(&st->q_mu);
        st->q_sync_init = false;
    }
    q4_demand_gate_destroy(&st->demand_gate);
    free(st);
}

uint32_t q4_ml_streamer_dispatch_all_hit(q4_ml_streamer_t *st,
                                         const q4_ml_io_desc_t *cands,
                                         uint32_t n_cands) {
    if (!st || !cands || n_cands == 0u || st->n_stg_slots == 0u) return 0u;

    /* #154 Non-spinning atomic demand priority gate (~0.5 ns relaxed check) */
    if (q4_demand_gate_has_demand(&st->demand_gate)) {
        atomic_fetch_add_explicit(&st->stat_all_hit_deferred_demand, 1ULL, memory_order_relaxed);
        return 0u;
    }

    uint32_t assigned_ids[Q4_ML_MAX_STAGING_SLOTS];
    uint32_t assigned_gens[Q4_ML_MAX_STAGING_SLOTS];
    q4_8gb_io_req_t plan_reqs[Q4_ML_MAX_STAGING_SLOTS];
    uint32_t n_asgn = 0u;

    pthread_mutex_lock(&st->stg_mu);
    for (uint32_t c = 0u; c < n_cands && n_asgn < st->n_stg_slots; c++) {
        const q4_ml_io_desc_t *cd = &cands[c];
        if (cd->byte_len == 0u || cd->byte_len > st->stg_stride_bytes) continue;
        if (cd->file_offset > (uint64_t)INT64_MAX - (uint64_t)cd->byte_len) continue;
        if (st->o_direct &&
            ((cd->file_offset & (uint64_t)(Q4_ML_ODIRECT_ALIGN - 1u)) != 0ULL ||
             (cd->byte_len & (Q4_ML_ODIRECT_ALIGN - 1u)) != 0u)) {
            continue;
        }

        /* Deduplicate against active PENDING / READING / READY staging slots */
        bool dup = false;
        uint32_t free_idx   = Q4_ML_MAX_STAGING_SLOTS;
        uint32_t stale_idx  = Q4_ML_MAX_STAGING_SLOTS;
        uint32_t stale_gen  = UINT32_MAX;

        for (uint32_t i = 0u; i < st->n_stg_slots; i++) {
            const ml_stg_slot_t *s = &st->stg[i];
            if ((s->state == ML_STG_PENDING || s->state == ML_STG_READING || s->state == ML_STG_READY) &&
                s->layer_id == cd->layer_id && s->expert_id == cd->expert_id) {
                dup = true;
                break;
            }
            if (s->state == ML_STG_FREE && free_idx == Q4_ML_MAX_STAGING_SLOTS) {
                free_idx = i;
            } else if (s->state == ML_STG_READY && s->layer_id < cd->layer_id && s->gen < stale_gen) {
                stale_gen = s->gen;
                stale_idx = i;
            }
        }
        if (dup) continue;

        uint32_t pick = (free_idx < st->n_stg_slots) ? free_idx : stale_idx;
        if (pick >= st->n_stg_slots) break;

        ml_stg_slot_t *s = &st->stg[pick];
        if (s->state == ML_STG_READY) {
            ml_vmem_discard_speculative_locked(st, s);
            atomic_fetch_add_explicit(&st->stat_lookahead_expired, 1ULL, memory_order_relaxed);
        }
        s->gen++;
        if (s->gen == 0u) s->gen = 1u;
        s->state             = ML_STG_PENDING;
        s->layer_id          = cd->layer_id;
        s->expert_id         = cd->expert_id;
        s->file_offset       = cd->file_offset;
        s->byte_len          = cd->byte_len;
        s->expire_after_read = false;
        s->attached_wave     = NULL;
        s->attached_wave_idx = 0u;
        s->attached_dst_ptr  = NULL;
        atomic_store_explicit(&s->state_gen, ml_stg_pack(s->gen, ML_STG_PENDING), memory_order_release);

        assigned_ids[n_asgn]         = pick;
        assigned_gens[n_asgn]        = s->gen;
        plan_reqs[n_asgn].file_offset = cd->file_offset;
        plan_reqs[n_asgn].byte_len    = cd->byte_len;
        plan_reqs[n_asgn].req_id      = n_asgn;
        plan_reqs[n_asgn].dst_ptr     = s->buf;
        plan_reqs[n_asgn].is_dmabuf   = s->is_dmabuf;
        n_asgn++;
    }
    pthread_mutex_unlock(&st->stg_mu);

    if (n_asgn == 0u) return 0u;

    /* Group contiguous lookahead candidates into #154 preadv runs before enqueueing to pf_q */
    uint32_t sorted_ord[Q4_ML_MAX_STAGING_SLOTS];
    q4_8gb_preadv_run_t runs[Q4_ML_MAX_STAGING_SLOTS];
    int n_runs = q4_8gb_plan_preadv_runs(plan_reqs, n_asgn, Q4_8GB_DEFAULT_MAX_RUN_BYTES,
                                         st->o_direct, sorted_ord, runs, Q4_ML_MAX_STAGING_SLOTS);

    ml_work_item_t items[Q4_ML_MAX_STAGING_SLOTS];
    uint32_t n_items = 0u;
    if (n_runs > 0) {
        for (int r = 0; r < n_runs; r++) {
            ml_work_item_t *it = &items[n_items++];
            memset(it, 0, sizeof(*it));
            it->kind  = ML_WORK_LOOKAHEAD_RUN;
            it->n_stg = runs[r].count;
            for (uint32_t k = 0u; k < runs[r].count; k++) {
                uint32_t aidx = sorted_ord[runs[r].first_sorted + k];
                it->stg_ids[k]  = assigned_ids[aidx];
                it->stg_gens[k] = assigned_gens[aidx];
            }
        }
    } else {
        for (uint32_t i = 0u; i < n_asgn; i++) {
            ml_work_item_t *it = &items[n_items++];
            memset(it, 0, sizeof(*it));
            it->kind        = ML_WORK_LOOKAHEAD_RUN;
            it->n_stg       = 1u;
            it->stg_ids[0]  = assigned_ids[i];
            it->stg_gens[0] = assigned_gens[i];
        }
    }

    uint32_t enqueued_experts = 0u;
    uint32_t rejected_ids[Q4_ML_MAX_STAGING_SLOTS];
    uint32_t rejected_gens[Q4_ML_MAX_STAGING_SLOTS];
    uint32_t n_rej = 0u;

    pthread_mutex_lock(&st->q_mu);
    if (!st->stop) {
        for (uint32_t i = 0u; i < n_items; i++) {
            if (st->pq_count < ML_PF_Q_CAP) {
                st->pf_q[st->pq_tail] = items[i];
                st->pq_tail = (st->pq_tail + 1u) % ML_PF_Q_CAP;
                st->pq_count++;
                st->pf_in_flight++;
                enqueued_experts += items[i].n_stg;
            } else {
                for (uint32_t k = 0u; k < items[i].n_stg && n_rej < Q4_ML_MAX_STAGING_SLOTS; k++) {
                    rejected_ids[n_rej]  = items[i].stg_ids[k];
                    rejected_gens[n_rej] = items[i].stg_gens[k];
                    n_rej++;
                }
            }
        }
        if (enqueued_experts > 0u) {
            pthread_cond_broadcast(&st->q_cv);
        }
    } else {
        for (uint32_t i = 0u; i < n_asgn; i++) {
            rejected_ids[n_rej]  = assigned_ids[i];
            rejected_gens[n_rej] = assigned_gens[i];
            n_rej++;
        }
    }
    pthread_mutex_unlock(&st->q_mu);

    if (n_rej > 0u) {
        pthread_mutex_lock(&st->stg_mu);
        for (uint32_t i = 0u; i < n_rej; i++) {
            ml_stg_slot_t *s = &st->stg[rejected_ids[i]];
            if (s->gen == rejected_gens[i] && s->state == ML_STG_PENDING) {
                s->state = ML_STG_FREE;
                atomic_store_explicit(&s->state_gen, ml_stg_pack(s->gen, ML_STG_FREE), memory_order_release);
            }
        }
        pthread_mutex_unlock(&st->stg_mu);
    }

    if (enqueued_experts > 0u) {
        atomic_fetch_add_explicit(&st->stat_all_hit_dispatches, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&st->stat_lookahead_enqueued, (uint64_t)enqueued_experts,
                                  memory_order_relaxed);
    }
    return enqueued_experts;
}

uint32_t q4_ml_streamer_expire_staging(q4_ml_streamer_t *st,
                                       uint32_t min_keep_layer_id,
                                       bool expire_all) {
    if (!st || st->n_stg_slots == 0u) return 0u;
    uint32_t expired = 0u;

    pthread_mutex_lock(&st->stg_mu);
    for (uint32_t i = 0u; i < st->n_stg_slots; i++) {
        ml_stg_slot_t *s = &st->stg[i];
        if (s->state == ML_STG_FREE || s->state == ML_STG_PROMOTING) continue;
        if (!expire_all && (uint32_t)s->layer_id >= min_keep_layer_id) continue;

        if (s->state == ML_STG_PENDING) {
            s->gen++;
            if (s->gen == 0u) s->gen = 1u;
            s->state = ML_STG_FREE;
            atomic_store_explicit(&s->state_gen, ml_stg_pack(s->gen, ML_STG_FREE), memory_order_release);
            atomic_fetch_add_explicit(&st->stat_lookahead_cancelled, 1ULL, memory_order_relaxed);
            expired++;
        } else if (s->state == ML_STG_READY) {
            ml_vmem_discard_speculative_locked(st, s);
            s->state = ML_STG_FREE;
            atomic_store_explicit(&s->state_gen, ml_stg_pack(s->gen, ML_STG_FREE), memory_order_release);
            atomic_fetch_add_explicit(&st->stat_lookahead_expired, 1ULL, memory_order_relaxed);
            expired++;
        } else if (s->state == ML_STG_READING && s->attached_wave == NULL) {
            if (!s->expire_after_read) {
                s->expire_after_read = true;
                atomic_fetch_add_explicit(&st->stat_lookahead_expired, 1ULL, memory_order_relaxed);
                expired++;
            }
        }
    }
    pthread_mutex_unlock(&st->stg_mu);
    return expired;
}

void q4_ml_streamer_drain_lookahead(q4_ml_streamer_t *st) {
    if (!st || !st->q_sync_init) return;
    pthread_mutex_lock(&st->q_mu);
    while (st->pf_in_flight > 0u && !st->stop) {
        if (st->pq_count > 0u && !q4_demand_gate_has_demand(&st->demand_gate)) {
            pthread_cond_broadcast(&st->q_cv);
        }
        pthread_cond_wait(&st->drain_cv, &st->q_mu);
    }
    pthread_mutex_unlock(&st->q_mu);
}

bool q4_ml_streamer_staging_has_ready(q4_ml_streamer_t *st,
                                      uint16_t layer_id,
                                      uint16_t expert_id) {
    if (!st || st->n_stg_slots == 0u) return false;
    bool found = false;
    pthread_mutex_lock(&st->stg_mu);
    for (uint32_t i = 0u; i < st->n_stg_slots; i++) {
        const ml_stg_slot_t *s = &st->stg[i];
        if (s->state == ML_STG_READY && s->layer_id == layer_id && s->expert_id == expert_id) {
            found = true;
            break;
        }
    }
    pthread_mutex_unlock(&st->stg_mu);
    return found;
}

int q4_ml_streamer_submit_cold_wave(q4_ml_streamer_t *st,
                                    const q4_ml_miss_req_t *reqs,
                                    uint32_t n_reqs,
                                    q4_ml_wave_t *out_wave) {
    if (!st || !reqs || !out_wave || n_reqs == 0u || n_reqs > Q4_ML_MAX_WAVE_MISSES) {
        return -1;
    }

    /* Validate all requests & non-overlapping ranges up front before touching staging */
    {
        q4_8gb_io_req_t val_reqs[Q4_ML_MAX_WAVE_MISSES];
        uint32_t val_ord[Q4_ML_MAX_WAVE_MISSES];
        q4_8gb_preadv_run_t val_runs[Q4_ML_MAX_WAVE_MISSES];
        for (uint32_t i = 0u; i < n_reqs; i++) {
            if (!reqs[i].dst_ptr || reqs[i].byte_len == 0u ||
                reqs[i].byte_len > Q4_8GB_MAX_RUN_BYTES_CAP) {
                return -1;
            }
            if (reqs[i].file_offset > (uint64_t)INT64_MAX - (uint64_t)reqs[i].byte_len) {
                return -1;
            }
            if (st->o_direct &&
                ((reqs[i].file_offset & (uint64_t)(Q4_ML_ODIRECT_ALIGN - 1u)) != 0ULL ||
                 (reqs[i].byte_len & (Q4_ML_ODIRECT_ALIGN - 1u)) != 0u)) {
                return -1;
            }
            val_reqs[i].file_offset = reqs[i].file_offset;
            val_reqs[i].byte_len    = reqs[i].byte_len;
            val_reqs[i].req_id      = i;
            val_reqs[i].dst_ptr     = reqs[i].dst_ptr;
            val_reqs[i].is_dmabuf   = reqs[i].is_dmabuf;
        }
        if (q4_8gb_plan_preadv_runs(val_reqs, n_reqs, Q4_8GB_DEFAULT_MAX_RUN_BYTES,
                                    st->o_direct, val_ord, val_runs, Q4_ML_MAX_WAVE_MISSES) <= 0) {
            return -1;
        }
    }

    memset(out_wave, 0, sizeof(*out_wave));
    atomic_init(&out_wave->miss_ready_mask, 0ULL);
    atomic_init(&out_wave->miss_error_mask, 0ULL);
    atomic_init(&out_wave->experts_done,    0u);
    atomic_init(&out_wave->ops_remaining,   0u);
    atomic_init(&out_wave->gate_released,   false);
    for (uint32_t i = 0u; i < Q4_ML_MAX_WAVE_MISSES; i++) {
        atomic_init(&out_wave->stripes_rem[i], 0u);
        atomic_init(&out_wave->expert_err[i],  0u);
        atomic_init(&out_wave->ready_ts_ns[i], 0ULL);
    }

    if (pthread_mutex_init(&out_wave->wait_mu, NULL) != 0) return -1;
    pthread_condattr_t attr;
    bool mono = false;
    int cv_rc = -1;
    if (pthread_condattr_init(&attr) == 0) {
#if defined(CLOCK_MONOTONIC)
        if (pthread_condattr_setclock(&attr, CLOCK_MONOTONIC) == 0) mono = true;
#endif
        cv_rc = pthread_cond_init(&out_wave->wait_cv, &attr);
        pthread_condattr_destroy(&attr);
    } else {
        cv_rc = pthread_cond_init(&out_wave->wait_cv, NULL);
    }
    if (cv_rc != 0) {
        pthread_mutex_destroy(&out_wave->wait_mu);
        return -1;
    }

    out_wave->sync_init        = true;
    out_wave->use_monotonic_cv = mono;
    out_wave->n_reqs           = n_reqs;
    out_wave->submit_ts_ns     = q4_now_ns();
    out_wave->owner            = st;
    memcpy(out_wave->reqs, reqs, (size_t)n_reqs * sizeof(q4_ml_miss_req_t));

    /* Enter non-spinning demand priority gate immediately (preempts background prefetch) */
    q4_demand_gate_enter(&st->demand_gate);
    atomic_fetch_add_explicit(&st->stat_cold_waves_submitted, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&st->stat_cold_experts_demanded, (uint64_t)n_reqs, memory_order_relaxed);

    /* Phase 1: Satisfy STG_READY hits (0 UFS), attach to STG_READING hits (0 duplicate UFS),
     * and cancel STG_PENDING slots (elevate to high-priority demand stripes!) */
    typedef struct ml_ready_copy {
        uint32_t wave_idx;
        uint32_t stg_id;
        uint32_t stg_gen;
        uint8_t *src_buf;
        uint8_t *dst_ptr;
        uint32_t byte_len;
    } ml_ready_copy_t;
    ml_ready_copy_t ready_copies[Q4_ML_MAX_STAGING_SLOTS];
    uint32_t n_ready_copies = 0u;

    q4_ml_miss_req_t cold_reqs[Q4_ML_MAX_WAVE_MISSES];
    uint32_t         cold_wave_map[Q4_ML_MAX_WAVE_MISSES];
    uint32_t         n_cold = 0u;
    uint32_t         n_attached = 0u;

    if (st->n_stg_slots > 0u) {
        pthread_mutex_lock(&st->stg_mu);
        for (uint32_t i = 0u; i < n_reqs; i++) {
            const q4_ml_miss_req_t *rq = &reqs[i];
            bool handled = false;
            for (uint32_t g = 0u; g < st->n_stg_slots; g++) {
                ml_stg_slot_t *s = &st->stg[g];
                if (s->layer_id != rq->layer_id || s->expert_id != rq->expert_id) continue;
                if (s->byte_len != rq->byte_len || s->file_offset != rq->file_offset) continue;

                if (s->state == ML_STG_READY && n_ready_copies < Q4_ML_MAX_STAGING_SLOTS) {
                    s->state = ML_STG_PROMOTING;
                    atomic_store_explicit(&s->state_gen, ml_stg_pack(s->gen, ML_STG_PROMOTING),
                                          memory_order_release);
                    ml_vmem_promote_demanded_locked(st, s);
                    ready_copies[n_ready_copies].wave_idx = i;
                    ready_copies[n_ready_copies].stg_id   = g;
                    ready_copies[n_ready_copies].stg_gen  = s->gen;
                    ready_copies[n_ready_copies].src_buf  = s->buf;
                    ready_copies[n_ready_copies].dst_ptr  = rq->dst_ptr;
                    ready_copies[n_ready_copies].byte_len = rq->byte_len;
                    n_ready_copies++;
                    handled = true;
                    break;
                }
                if (s->state == ML_STG_READING && s->attached_wave == NULL) {
                    /* Attach directly to the active lookahead worker: 0 duplicate UFS! */
                    atomic_store_explicit(&out_wave->stripes_rem[i], 1u, memory_order_release);
                    atomic_fetch_add_explicit(&out_wave->ops_remaining, 1u, memory_order_acq_rel);
                    s->attached_wave     = out_wave;
                    s->attached_wave_idx = i;
                    s->attached_dst_ptr  = rq->dst_ptr;
                    s->expire_after_read = false;
                    n_attached++;
                    handled = true;
                    break;
                }
                if (s->state == ML_STG_PENDING) {
                    /* Cancel queued lookahead at 0 B UFS and promote to high-priority demand */
                    s->gen++;
                    if (s->gen == 0u) s->gen = 1u;
                    s->state = ML_STG_FREE;
                    atomic_store_explicit(&s->state_gen, ml_stg_pack(s->gen, ML_STG_FREE),
                                          memory_order_release);
                    atomic_fetch_add_explicit(&st->stat_lookahead_promoted_pending, 1ULL,
                                              memory_order_relaxed);
                    break;
                }
            }
            if (!handled) {
                cold_reqs[n_cold]     = *rq;
                cold_wave_map[n_cold] = i;
                n_cold++;
            }
        }
        pthread_mutex_unlock(&st->stg_mu);
    } else {
        for (uint32_t i = 0u; i < n_reqs; i++) {
            cold_reqs[n_cold]     = reqs[i];
            cold_wave_map[n_cold] = i;
            n_cold++;
        }
    }

    out_wave->n_staging_hits_ready    = n_ready_copies;
    out_wave->n_staging_hits_inflight = n_attached;
    if (n_ready_copies > 0u) {
        atomic_fetch_add_explicit(&st->stat_lookahead_hits_ready, (uint64_t)n_ready_copies,
                                  memory_order_relaxed);
    }
    if (n_attached > 0u) {
        atomic_fetch_add_explicit(&st->stat_lookahead_hits_inflight, (uint64_t)n_attached,
                                  memory_order_relaxed);
    }

    /* Phase 2: Plan & enqueue remaining truly cold misses onto high-priority demand_q */
    if (n_cold > 0u) {
        q4_ml_wave_plan_t cold_plan;
        if (q4_ml_plan_cold_wave(cold_reqs, n_cold, st->num_workers,
                                 st->max_stripes_per_expert, st->min_stripe_bytes,
                                 st->o_direct, st->prefer_subchunk_low_latency,
                                 &cold_plan) != 0) {
            /* Fail cleanly: finish ready copies, wait for any attached workers, release gate */
            for (uint32_t c = 0u; c < n_ready_copies; c++) {
                pthread_mutex_lock(&st->stg_mu);
                ml_stg_slot_t *s = &st->stg[ready_copies[c].stg_id];
                if (s->gen == ready_copies[c].stg_gen && s->state == ML_STG_PROMOTING) {
                    s->state = ML_STG_FREE;
                    atomic_store_explicit(&s->state_gen, ml_stg_pack(s->gen, ML_STG_FREE),
                                          memory_order_release);
                }
                pthread_mutex_unlock(&st->stg_mu);
            }
            ml_wave_release_gate_once(st, out_wave);
            q4_ml_wave_destroy(out_wave);
            return -1;
        }

        /* Remap cold_plan indices into wave-level expert indices [0..n_reqs-1] */
        out_wave->plan = cold_plan;
        for (uint32_t i = 0u; i < n_cold; i++) {
            uint32_t widx = cold_wave_map[cold_plan.sorted_order[i]];
            out_wave->plan.sorted_order[i] = widx;
            uint32_t orig_widx = cold_wave_map[i];
            atomic_store_explicit(&out_wave->stripes_rem[orig_widx],
                                  cold_plan.stripes_per_req[i], memory_order_release);
        }
        for (uint32_t o = 0u; o < cold_plan.n_ops; o++) {
            if (out_wave->plan.ops[o].kind == Q4_ML_OP_STRIPE_READ) {
                out_wave->plan.ops[o].expert_idx = cold_wave_map[cold_plan.ops[o].expert_idx];
            }
        }
        out_wave->n_subchunked_experts = cold_plan.n_subchunked_experts;
        out_wave->n_preadv_runs        = cold_plan.n_preadv_runs;

        /* Pre-account all demand worker ops before enqueueing */
        atomic_fetch_add_explicit(&out_wave->ops_remaining, cold_plan.n_ops, memory_order_acq_rel);

        uint32_t enq = 0u;
        pthread_mutex_lock(&st->q_mu);
        for (uint32_t o = 0u; o < cold_plan.n_ops; o++) {
            while (st->dq_count >= ML_DEMAND_Q_CAP && !st->stop) {
                pthread_cond_wait(&st->q_cv, &st->q_mu);
            }
            if (st->stop) break;
            ml_work_item_t *it = &st->demand_q[st->dq_tail];
            memset(it, 0, sizeof(*it));
            it->kind   = (out_wave->plan.ops[o].kind == Q4_ML_OP_PREADV_RUN)
                       ? ML_WORK_DEMAND_PREADV : ML_WORK_DEMAND_STRIPE;
            it->wave   = out_wave;
            it->op_idx = o;
            st->dq_tail = (st->dq_tail + 1u) % ML_DEMAND_Q_CAP;
            st->dq_count++;
            enq++;
        }
        if (enq > 0u) {
            pthread_cond_broadcast(&st->q_cv);
        }
        pthread_mutex_unlock(&st->q_mu);

        /* Handle unlikely mid-shutdown partial enqueue cleanly without hanging */
        for (uint32_t o = enq; o < cold_plan.n_ops; o++) {
            const q4_ml_stripe_op_t *op = &out_wave->plan.ops[o];
            if (op->kind == Q4_ML_OP_PREADV_RUN) {
                ml_wave_finish_preadv_op(st, out_wave, op->run_idx, false);
            } else {
                ml_wave_finish_stripe_op(st, out_wave, op->expert_idx, false);
            }
        }
    }

    /* Phase 3: Complete STG_READY copies outside stg_mu and immediately flip miss_ready_mask bits! */
    if (n_ready_copies > 0u) {
        uint64_t imm_mask = 0ULL;
        const uint64_t now_ts = q4_now_ns();
        for (uint32_t c = 0u; c < n_ready_copies; c++) {
            memcpy(ready_copies[c].dst_ptr, ready_copies[c].src_buf, (size_t)ready_copies[c].byte_len);
            imm_mask |= (1ULL << ready_copies[c].wave_idx);
            atomic_store_explicit(&out_wave->ready_ts_ns[ready_copies[c].wave_idx],
                                  now_ts, memory_order_relaxed);
            pthread_mutex_lock(&st->stg_mu);
            ml_stg_slot_t *s = &st->stg[ready_copies[c].stg_id];
            if (s->gen == ready_copies[c].stg_gen && s->state == ML_STG_PROMOTING) {
                s->state = ML_STG_FREE;
                atomic_store_explicit(&s->state_gen, ml_stg_pack(s->gen, ML_STG_FREE),
                                      memory_order_release);
            }
            pthread_mutex_unlock(&st->stg_mu);
        }

        atomic_fetch_or_explicit(&out_wave->miss_ready_mask, imm_mask, memory_order_release);
        uint32_t done = atomic_fetch_add_explicit(&out_wave->experts_done, n_ready_copies,
                                                  memory_order_acq_rel) + n_ready_copies;
        if (done == n_reqs) {
            ml_wave_release_gate_once(st, out_wave);
        }
        pthread_mutex_lock(&out_wave->wait_mu);
        pthread_cond_broadcast(&out_wave->wait_cv);
        pthread_mutex_unlock(&out_wave->wait_mu);
    }

    return 0;
}

uint64_t q4_ml_wave_poll_ready(const q4_ml_wave_t *wave) {
    if (!wave) return 0ULL;
    return atomic_load_explicit(&wave->miss_ready_mask, memory_order_acquire);
}

uint64_t q4_ml_wave_poll_errors(const q4_ml_wave_t *wave) {
    if (!wave) return 0ULL;
    return atomic_load_explicit(&wave->miss_error_mask, memory_order_acquire);
}

uint64_t q4_ml_wave_wait_any(q4_ml_wave_t *wave,
                             uint64_t consumed_mask,
                             uint64_t timeout_ns) {
    if (!wave || !wave->sync_init) return 0ULL;

    /* Lock-free fast path: new ready bit already visible */
    uint64_t ready = atomic_load_explicit(&wave->miss_ready_mask, memory_order_acquire);
    uint64_t avail = ready & ~consumed_mask;
    if (avail != 0ULL) return avail;
    if (atomic_load_explicit(&wave->experts_done, memory_order_acquire) >= wave->n_reqs) {
        return atomic_load_explicit(&wave->miss_ready_mask, memory_order_acquire) & ~consumed_mask;
    }

    struct timespec deadline;
    bool has_timeout = (timeout_ns > 0ULL);
    if (has_timeout) {
#if defined(CLOCK_MONOTONIC)
        clockid_t clk = wave->use_monotonic_cv ? CLOCK_MONOTONIC : CLOCK_REALTIME;
#else
        clockid_t clk = CLOCK_REALTIME;
#endif
        if (clock_gettime(clk, &deadline) != 0) {
            has_timeout = false;
        } else {
            uint64_t capped_ns = (timeout_ns > 60000000000ULL) ? 60000000000ULL : timeout_ns;
            uint64_t add_sec   = capped_ns / 1000000000ULL;
            uint64_t rem_ns    = capped_ns % 1000000000ULL;
            uint64_t tot_ns    = (uint64_t)deadline.tv_nsec + rem_ns;
            deadline.tv_sec   += (time_t)(add_sec + (tot_ns / 1000000000ULL));
            deadline.tv_nsec   = (long)(tot_ns % 1000000000ULL);
        }
    }

    pthread_mutex_lock(&wave->wait_mu);
    for (;;) {
        ready = atomic_load_explicit(&wave->miss_ready_mask, memory_order_acquire);
        avail = ready & ~consumed_mask;
        if (avail != 0ULL) break;
        if (atomic_load_explicit(&wave->experts_done, memory_order_acquire) >= wave->n_reqs) break;
        if (has_timeout) {
            int wrc = pthread_cond_timedwait(&wave->wait_cv, &wave->wait_mu, &deadline);
            if (wrc == ETIMEDOUT) break;
        } else {
            (void)pthread_cond_wait(&wave->wait_cv, &wave->wait_mu);
        }
    }
    pthread_mutex_unlock(&wave->wait_mu);

    return atomic_load_explicit(&wave->miss_ready_mask, memory_order_acquire) & ~consumed_mask;
}

int q4_ml_wave_wait_all(q4_ml_wave_t *wave) {
    if (!wave || !wave->sync_init) return -1;

    /* ALWAYS synchronize under wait_mu until ops_remaining == 0 so no worker
     * can possibly still touch wave after wait_all returns! */
    pthread_mutex_lock(&wave->wait_mu);
    while (atomic_load_explicit(&wave->ops_remaining, memory_order_acquire) > 0u ||
           atomic_load_explicit(&wave->experts_done, memory_order_acquire) < wave->n_reqs) {
        pthread_cond_wait(&wave->wait_cv, &wave->wait_mu);
    }
    pthread_mutex_unlock(&wave->wait_mu);

    if (wave->owner) {
        ml_wave_release_gate_once(wave->owner, wave);
    }

    const uint64_t expected_mask = (wave->n_reqs >= 64u) ? UINT64_MAX : ((1ULL << wave->n_reqs) - 1ULL);
    const uint64_t ready_mask    = atomic_load_explicit(&wave->miss_ready_mask, memory_order_acquire);
    const uint64_t err_mask      = atomic_load_explicit(&wave->miss_error_mask, memory_order_acquire);
    return (err_mask == 0ULL && (ready_mask & expected_mask) == expected_mask) ? 0 : -1;
}

void q4_ml_wave_destroy(q4_ml_wave_t *wave) {
    if (!wave || !wave->sync_init) return;
    /* Drain all active worker references strictly before destroying wait_mu / wait_cv */
    pthread_mutex_lock(&wave->wait_mu);
    while (atomic_load_explicit(&wave->ops_remaining, memory_order_acquire) > 0u) {
        pthread_cond_wait(&wave->wait_cv, &wave->wait_mu);
    }
    pthread_mutex_unlock(&wave->wait_mu);

    if (wave->owner) {
        ml_wave_release_gate_once(wave->owner, wave);
    }
    pthread_cond_destroy(&wave->wait_cv);
    pthread_mutex_destroy(&wave->wait_mu);
    wave->sync_init = false;
    wave->owner     = NULL;
}

void q4_ml_streamer_get_stats(const q4_ml_streamer_t *st,
                              q4_ml_streamer_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!st) return;

    out->all_hit_dispatches         = atomic_load_explicit(&st->stat_all_hit_dispatches, memory_order_relaxed);
    out->all_hit_deferred_demand    = atomic_load_explicit(&st->stat_all_hit_deferred_demand, memory_order_relaxed);
    out->lookahead_enqueued         = atomic_load_explicit(&st->stat_lookahead_enqueued, memory_order_relaxed);
    out->lookahead_preadv_runs      = atomic_load_explicit(&st->stat_lookahead_preadv_runs, memory_order_relaxed);
    out->lookahead_completed        = atomic_load_explicit(&st->stat_lookahead_completed, memory_order_relaxed);
    out->lookahead_cancelled        = atomic_load_explicit(&st->stat_lookahead_cancelled, memory_order_relaxed);
    out->lookahead_expired          = atomic_load_explicit(&st->stat_lookahead_expired, memory_order_relaxed);
    out->lookahead_hits_ready       = atomic_load_explicit(&st->stat_lookahead_hits_ready, memory_order_relaxed);
    out->lookahead_hits_inflight    = atomic_load_explicit(&st->stat_lookahead_hits_inflight, memory_order_relaxed);
    out->lookahead_promoted_pending = atomic_load_explicit(&st->stat_lookahead_promoted_pending, memory_order_relaxed);
    out->cold_waves_submitted       = atomic_load_explicit(&st->stat_cold_waves_submitted, memory_order_relaxed);
    out->cold_experts_demanded      = atomic_load_explicit(&st->stat_cold_experts_demanded, memory_order_relaxed);
    out->cold_stripes_executed      = atomic_load_explicit(&st->stat_cold_stripes_executed, memory_order_relaxed);
    out->cold_preadv_runs_executed  = atomic_load_explicit(&st->stat_cold_preadv_runs_executed, memory_order_relaxed);
    out->cold_bytes_read            = atomic_load_explicit(&st->stat_cold_bytes_read, memory_order_relaxed);
    out->lookahead_bytes_read       = atomic_load_explicit(&st->stat_lookahead_bytes_read, memory_order_relaxed);
    out->io_errors                  = atomic_load_explicit(&st->stat_io_errors, memory_order_relaxed);
    out->vmem_spec_admits           = atomic_load_explicit(&st->stat_vmem_spec_admits, memory_order_relaxed);
    out->vmem_spec_promotions       = atomic_load_explicit(&st->stat_vmem_spec_promotions, memory_order_relaxed);
    out->vmem_spec_discards         = atomic_load_explicit(&st->stat_vmem_spec_discards, memory_order_relaxed);
    q4_demand_gate_get_stats(&st->demand_gate, &out->demand_gate);
}
