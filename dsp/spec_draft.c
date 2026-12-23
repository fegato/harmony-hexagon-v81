/* SPDX-License-Identifier: Apache-2.0 */
/* spec_draft.c - Full on-NPU / host-ref speculative drafters:
 *   1. Dec 7 2026 MTP (blk.40):
 *        - eh_proj [4096, 2048] column split (cols [0:2048] emb, [2048:4096] hid)
 *          OR pre-split EH_PROJ_E / EH_PROJ_H tensors
 *        - Flat 8192-dim nextn.hnorm default + per-stream 4x2048 toggle
 *          (Q4_MODEL_FLAG_MTP_HNORM_PER_STR | Q4_STEP_FLAG_MTP_HNORM_STREAM)
 *        - Full QSA (slot 10) + MoE (256 Q4_K experts) + nextn.hc_head + shared lm_head
 *   2. RadixArk DFlash2:
 *        - fc [10240, 2048] + hidden_norm -> 5-layer KV sliding ring (kRing=2064, W=2048)
 *        - 8-token bidirectional block forward (1 anchor + 7 masks)
 *        - Exact 2-sided GroupedDynamicCausalConv (K=2, G=16, groups=128, dyn_stride=512)
 *        - Full NeoX RoPE-128 (1M-safe Cody-Waite double modular reduction!)
 *        - Post-lm_head top-16 rank-256 CandidateSelector sequential Markov walk
 *          (supports both mapped codebooks and 0-RAM O_DIRECT host_row_fn callbacks!)
 */
#include "q4_dsp_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#ifdef __hexagon__
static inline void *sp_alloc128(size_t bytes) {
    return memalign(128u, (bytes + 127u) & ~(size_t)127u);
}
#else
static inline void *sp_alloc128(size_t bytes) {
    return malloc(bytes);
}
#endif

static inline float sp_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static inline float sp_silu(float x) {
    return x * sp_sigmoid(x);
}

static int sp_load_embd_row(q4_engine_ctx_t *ctx, uint32_t tok_id, float *dst) {
    const q4_tensor_view_t *te = &ctx->global_t[Q4_TID_TOKEN_EMBD];
    if (te->data) {
        if (tok_id >= te->n_rows) return Q4_ERR_INVALID_ARG;
        return q4_dequant_row_ref(te->qtype, te->layout_mode, te->flags & Q4_QMODE_MASK,
                                  te->scale_exp_bias, te->data, te->plane_off,
                                  tok_id, Q4_HIDDEN_SIZE, dst);
    }
    if (ctx->host_row_fn) {
        return ctx->host_row_fn(ctx->host_row_user, Q4_TID_TOKEN_EMBD, tok_id, dst, Q4_HIDDEN_SIZE);
    }
    return Q4_ERR_NOT_INIT;
}

/* =========================================================================
 * 1. Dec 7 2026 Multi-Token Prediction — MTP (blk.40)
 * ========================================================================= */

static int sp_mtp_step_impl(q4_engine_ctx_t *ctx, const float *R_in, const float *embd_next,
                            uint32_t pos, const int32_t *pos_3d_1tok, uint32_t step_flags,
                            float *R_out, float *x_head_out, float *logits_out, q4_prof_t *prof) {
    if (!ctx || !ctx->ready || !R_in || !embd_next) return Q4_ERR_INVALID_ARG;
    const uint32_t L = Q4_MTP_LAYER_ID;
    const q4_tensor_view_t *w_enorm = &ctx->layer_t[L][Q4_TID_NEXTN_ENORM];
    const q4_tensor_view_t *w_hnorm = &ctx->layer_t[L][Q4_TID_NEXTN_HNORM];
    const q4_tensor_view_t *w_eh    = &ctx->layer_t[L][Q4_TID_NEXTN_EH_PROJ];
    const q4_tensor_view_t *w_ehe   = &ctx->layer_t[L][Q4_TID_NEXTN_EH_PROJ_E];
    const q4_tensor_view_t *w_ehh   = &ctx->layer_t[L][Q4_TID_NEXTN_EH_PROJ_H];
    if (!w_enorm->data || !w_hnorm->data || (!w_eh->data && (!w_ehe->data || !w_ehh->data))) {
        return Q4_ERR_NOT_INIT;
    }

    uint64_t c0 = q4_read_pcycles();
    const float eps     = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const int   use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const int   p1_e    = ((w_enorm->flags & Q4_TFLAG_NORM_PLUS_ONE) ||
                           (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
    const int   p1_h    = ((w_hnorm->flags & Q4_TFLAG_NORM_PLUS_ONE) ||
                           (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
    const int   per_str = ((step_flags & Q4_STEP_FLAG_MTP_HNORM_STREAM) ||
                           (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_MTP_HNORM_PER_STR))) ? 1 : 0;

    float *mtp_arena = (float *)sp_alloc128((8192u + 8192u + 2048u + 2048u) * sizeof(float));
    if (!mtp_arena) return Q4_ERR_INTERNAL;
    float *r_m    = mtp_arena;
    float *h_norm = r_m    + 8192u;
    float *e_norm = h_norm + 8192u;
    float *e2     = e_norm + 2048u;

    const float *enw = (w_enorm->qtype == Q4_QT_F32) ? (const float *)w_enorm->data : NULL;
    const float *hnw = (w_hnorm->qtype == Q4_QT_F32) ? (const float *)w_hnorm->data : NULL;
    float *enw_tmp = NULL, *hnw_tmp = NULL;
    if (!enw) {
        enw_tmp = (float *)malloc(2048u * sizeof(float));
        if (!enw_tmp) {
            free(mtp_arena);
            return Q4_ERR_INTERNAL;
        }
        q4_tensor_load_f32(w_enorm, enw_tmp, 2048u);
        enw = enw_tmp;
    }
    if (!hnw) {
        hnw_tmp = (float *)malloc(8192u * sizeof(float));
        if (!hnw_tmp) {
            free(enw_tmp);
            free(mtp_arena);
            return Q4_ERR_INTERNAL;
        }
        q4_tensor_load_f32(w_hnorm, hnw_tmp, 8192u);
        hnw = hnw_tmp;
    }

    /* 1. Embedding branch: e_norm = rms_norm(emb, enorm, 2048), e2 = fc_emb @ e_norm */
    q4_rms_norm_f32(e_norm, embd_next, enw, 2048u, eps, p1_e, use_ref);

    /* 2. Hidden branch: flat 8192 RMSNorm (default) OR per-stream 4x2048 RMSNorm */
    if (per_str) {
        q4_grouped_rms_norm_f32(h_norm, R_in, hnw, 4u, 2048u, eps, p1_h, use_ref);
    } else {
        q4_rms_norm_f32(h_norm, R_in, hnw, 8192u, eps, p1_h, use_ref);
    }
    free(enw_tmp);
    free(hnw_tmp);

    if (w_ehe->data && w_ehh->data) {
        q4_linear_f32(ctx, w_ehe, e_norm, 1u, 0u, 2048u, step_flags, e2,  2048u);
        q4_linear_f32(ctx, w_ehh, h_norm, 4u, 0u, 2048u, step_flags, r_m, 2048u);
    } else {
        /* Fused [4096, 2048]: cols [0:2048] = fc_embedding, cols [2048:4096] = fc_hidden */
        q4_linear_col_slice_f32(ctx, w_eh, e_norm, 1u, 0u,    2048u, step_flags, e2,  0);
        q4_linear_col_slice_f32(ctx, w_eh, h_norm, 4u, 2048u, 2048u, step_flags, r_m, 0);
    }
    for (uint32_t c = 0u; c < 4u; c++) {
        float *rc = r_m + (size_t)c * 2048u;
#ifdef __hexagon__
        if (!use_ref) { q4_hvx_vec_add_f32_v81(rc, rc, e2, 2048u); continue; }
#endif
        for (uint32_t d = 0u; d < 2048u; d++) rc[d] += e2[d];
    }

    /* 3. Transformer layer (blk.40 QSA + blk.40 MoE) */
    uint32_t inner_flags = step_flags & ~Q4_STEP_FLAG_VERIFY_NOMUT;
    float inj[4];
    q4_hc_read(ctx, r_m, 1u,
               &ctx->layer_t[L][Q4_TID_HC_ATTN_NORM],
               &ctx->layer_t[L][Q4_TID_HC_ATTN_DOWN_INJECT],
               &ctx->layer_t[L][Q4_TID_HC_ATTN_DOWN],
               &ctx->layer_t[L][Q4_TID_HC_ATTN_INJECT],
               &ctx->layer_t[L][Q4_TID_HC_ATTN_UP],
               inner_flags, ctx->buf_mixed, inj);

    int rc = q4_qsa_layer_forward(ctx, L, ctx->buf_mixed, 1u, pos, pos_3d_1tok,
                                  inner_flags, ctx->buf_out, NULL);
    if (rc != Q4_OK) { free(mtp_arena); return rc; }
    q4_hc_write_ctx(ctx, r_m, ctx->buf_out, inj, 1u, use_ref);

    q4_hc_read(ctx, r_m, 1u,
               &ctx->layer_t[L][Q4_TID_HC_FFN_NORM],
               &ctx->layer_t[L][Q4_TID_HC_FFN_DOWN_INJECT],
               &ctx->layer_t[L][Q4_TID_HC_FFN_DOWN],
               &ctx->layer_t[L][Q4_TID_HC_FFN_INJECT],
               &ctx->layer_t[L][Q4_TID_HC_FFN_UP],
               inner_flags, ctx->buf_mixed, inj);

    rc = q4_moe_layer_forward(ctx, L, ctx->buf_mixed, 1u, inner_flags, ctx->buf_out, NULL);
    if (rc != Q4_OK) { free(mtp_arena); return rc; }
    q4_hc_write_ctx(ctx, r_m, ctx->buf_out, inj, 1u, use_ref);

    memcpy(ctx->buf_r_mtp, r_m, 8192u * sizeof(float));
    if (R_out) memcpy(R_out, r_m, 8192u * sizeof(float));

    /* 4. Final MTP hc_head (no inject!) -> x_head [2048] */
    if (x_head_out || logits_out) {
        float *xh = x_head_out ? x_head_out : ctx->buf_mixed;
        q4_hc_read(ctx, r_m, 1u,
                   &ctx->layer_t[L][Q4_TID_NEXTN_HC_HEAD_NORM],
                   NULL,
                   &ctx->layer_t[L][Q4_TID_NEXTN_HC_HEAD_DOWN],
                   NULL,
                   &ctx->layer_t[L][Q4_TID_NEXTN_HC_HEAD_UP],
                   inner_flags, xh, NULL);
        if (logits_out) {
            rc = q4_engine_lm_head(ctx, xh, 1u, inner_flags, logits_out, NULL, NULL, NULL, NULL);
            if (rc != Q4_OK) { free(mtp_arena); return rc; }
        }
    }

    free(mtp_arena);
    ctx->state->mtp_seq_len = pos + 1u;
    if (prof) prof->mtp_pcycles += q4_read_pcycles() - c0;
    return Q4_OK;
}

int q4_spec_mtp_step_ref(q4_engine_ctx_t *ctx, const float *R_in, const float *embd_next,
                         uint32_t pos, uint32_t step_flags, float *R_out,
                         float *x_head_out, float *logits_out, q4_prof_t *prof) {
    return sp_mtp_step_impl(ctx, R_in, embd_next, pos, NULL, step_flags,
                            R_out, x_head_out, logits_out, prof);
}

/* Wave-8 P0-1: Batched K<=64 MTP (blk.40) catchup — 161.3 GB -> 10.3 GB DDR (14-20x)! */
static int sp_mtp_catchup_batch(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd,
                                const float *R_seq, const uint32_t *toks,
                                const float *embs, int emb_bf16, int emb_f16,
                                const int32_t *pos_3d, q4_prof_t *prof) {
    const uint32_t K = cmd->batch_k;
    const uint32_t L = Q4_MTP_LAYER_ID;
    const q4_tensor_view_t *w_enorm = &ctx->layer_t[L][Q4_TID_NEXTN_ENORM];
    const q4_tensor_view_t *w_hnorm = &ctx->layer_t[L][Q4_TID_NEXTN_HNORM];
    const q4_tensor_view_t *w_eh    = &ctx->layer_t[L][Q4_TID_NEXTN_EH_PROJ];
    const q4_tensor_view_t *w_ehe   = &ctx->layer_t[L][Q4_TID_NEXTN_EH_PROJ_E];
    const q4_tensor_view_t *w_ehh   = &ctx->layer_t[L][Q4_TID_NEXTN_EH_PROJ_H];
    if (!w_enorm->data || !w_hnorm->data || (!w_eh->data && (!w_ehe->data || !w_ehh->data))) {
        return Q4_ERR_NOT_INIT;
    }

    const uint64_t c0 = q4_read_pcycles();
    const uint32_t step_flags  = cmd->flags;
    const uint32_t inner_flags = step_flags & ~Q4_STEP_FLAG_VERIFY_NOMUT;
    const float    eps     = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const int      use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const int      p1_e    = ((w_enorm->flags & Q4_TFLAG_NORM_PLUS_ONE) ||
                              (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
    const int      p1_h    = ((w_hnorm->flags & Q4_TFLAG_NORM_PLUS_ONE) ||
                              (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
    const int      per_str = ((step_flags & Q4_STEP_FLAG_MTP_HNORM_STREAM) ||
                              (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_MTP_HNORM_PER_STR))) ? 1 : 0;

    uint32_t max_cb = (ctx->max_batch_k > 0u && ctx->max_batch_k <= Q4_MAX_BATCH_K)
                    ? ctx->max_batch_k : Q4_MAX_BATCH_K;
    if (max_cb > 64u) max_cb = 64u; /* Arm 28a (B6): buf_hn capped at 2 x 64; keeps MTP arena <= 3 MiB! */
    if (max_cb > K) max_cb = K;

    const uint32_t hn_cap = ctx->buf_hn_cap_k ? ctx->buf_hn_cap_k : 64u;
    const int reuse_hn = (ctx->buf_hn && max_cb <= hn_cap) ? 1 : 0;
    const size_t n_rm_el  = (size_t)max_cb * 8192u;
    const size_t n_hn_el  = reuse_hn ? 0u : ((size_t)max_cb * 8192u);
    const size_t n_en_el  = (size_t)max_cb * 2048u;
    const size_t n_e2_el  = (size_t)max_cb * 2048u;
    const size_t n_inj_el = ((size_t)max_cb * 4u + 31u) & ~(size_t)31u;
    const size_t n_er_el  = 2048u;
    float *arena = (float *)sp_alloc128((n_rm_el + n_hn_el + n_en_el + n_e2_el + n_inj_el + n_er_el) * sizeof(float));
    if (!arena) return Q4_ERR_INTERNAL;
    float *r_m     = arena;
    float *h_norm  = reuse_hn ? ctx->buf_hn : (r_m + n_rm_el);
    float *e_norm  = (reuse_hn ? (r_m + n_rm_el) : (h_norm + n_hn_el));
    float *e2      = e_norm + n_en_el;
    float *inj_buf = e2 + n_e2_el;
    float *emb_row = inj_buf + n_inj_el;

    const float *enw = (w_enorm->qtype == Q4_QT_F32) ? (const float *)w_enorm->data : NULL;
    const float *hnw = (w_hnorm->qtype == Q4_QT_F32) ? (const float *)w_hnorm->data : NULL;
    float *enw_tmp = NULL, *hnw_tmp = NULL;
    if (!enw) {
        enw_tmp = (float *)malloc(2048u * sizeof(float));
        if (!enw_tmp) { free(arena); return Q4_ERR_INTERNAL; }
        q4_tensor_load_f32(w_enorm, enw_tmp, 2048u);
        enw = enw_tmp;
    }
    if (!hnw) {
        hnw_tmp = (float *)malloc(8192u * sizeof(float));
        if (!hnw_tmp) { free(enw_tmp); free(arena); return Q4_ERR_INTERNAL; }
        q4_tensor_load_f32(w_hnorm, hnw_tmp, 8192u);
        hnw = hnw_tmp;
    }

    int rc = Q4_OK;
    for (uint32_t t0 = 0u; t0 < K; ) {
        const uint32_t cb = (K - t0 > max_cb) ? max_cb : (K - t0);

        /* 1. Norm embedding & trunk hidden streams for chunk [t0 .. t0+cb) */
        for (uint32_t t = 0u; t < cb; t++) {
            const uint32_t tg = t0 + t;
            const float *et = NULL;
            if (embs) {
                if (emb_f16) {
                    const uint16_t *h16 = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr + (size_t)tg * 2048u;
                    for (uint32_t d = 0u; d < 2048u; d++) emb_row[d] = q4_f16_to_f32_bits(h16[d]);
                    et = emb_row;
                } else if (emb_bf16) {
                    const uint16_t *b = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr + (size_t)tg * 2048u;
                    for (uint32_t d = 0u; d < 2048u; d++) emb_row[d] = q4_bf16_to_f32_bits(b[d]);
                    et = emb_row;
                } else {
                    et = embs + (size_t)tg * 2048u;
                }
            } else if (toks) {
                rc = sp_load_embd_row(ctx, toks[tg], emb_row);
                if (rc != Q4_OK) break;
                et = emb_row;
            } else {
                rc = Q4_ERR_INVALID_ARG;
                break;
            }
            q4_rms_norm_f32(e_norm + (size_t)t * 2048u, et, enw, 2048u, eps, p1_e, use_ref);
            const float *rt_in = R_seq + (size_t)tg * 8192u;
            float *ht_out = h_norm + (size_t)t * 8192u;
            if (per_str) {
                q4_grouped_rms_norm_f32(ht_out, rt_in, hnw, 4u, 2048u, eps, p1_h, use_ref);
            } else {
                q4_rms_norm_f32(ht_out, rt_in, hnw, 8192u, eps, p1_h, use_ref);
            }
        }
        if (rc != Q4_OK) break;

        /* 2. Batched eh_proj (e_norm [cb,2048] + h_norm [4*cb,2048] in <=max_cb strips) */
        if (w_ehe->data && w_ehh->data) {
            q4_linear_f32(ctx, w_ehe, e_norm, cb, 0u, 2048u, step_flags, e2, 2048u);
            for (uint32_t s = 0u; s < 4u * cb; ) {
                const uint32_t sc = (4u * cb - s > max_cb) ? max_cb : (4u * cb - s);
                q4_linear_f32(ctx, w_ehh, h_norm + (size_t)s * 2048u, sc, 0u, 2048u,
                              step_flags, r_m + (size_t)s * 2048u, 2048u);
                s += sc;
            }
        } else {
            q4_linear_col_slice_f32(ctx, w_eh, e_norm, cb, 0u, 2048u, step_flags, e2, 0);
            for (uint32_t s = 0u; s < 4u * cb; ) {
                const uint32_t sc = (4u * cb - s > max_cb) ? max_cb : (4u * cb - s);
                q4_linear_col_slice_f32(ctx, w_eh, h_norm + (size_t)s * 2048u, sc, 2048u, 2048u,
                                        step_flags, r_m + (size_t)s * 2048u, 0);
                s += sc;
            }
        }
        for (uint32_t t = 0u; t < cb; t++) {
            const float *e2t = e2 + (size_t)t * 2048u;
            for (uint32_t c = 0u; c < 4u; c++) {
                float *rc_p = r_m + ((size_t)t * 4u + c) * 2048u;
#ifdef __hexagon__
                if (!use_ref) { q4_hvx_vec_add_f32_v81(rc_p, rc_p, e2t, 2048u); continue; }
#endif
                for (uint32_t d = 0u; d < 2048u; d++) rc_p[d] += e2t[d];
            }
        }

        /* 3. Batched blk.40 QSA + MoE (reuses full batch_k<=64 HMX + FITQ k4 paths!) */
        q4_hc_read(ctx, r_m, cb,
                   &ctx->layer_t[L][Q4_TID_HC_ATTN_NORM],
                   &ctx->layer_t[L][Q4_TID_HC_ATTN_DOWN_INJECT],
                   &ctx->layer_t[L][Q4_TID_HC_ATTN_DOWN],
                   &ctx->layer_t[L][Q4_TID_HC_ATTN_INJECT],
                   &ctx->layer_t[L][Q4_TID_HC_ATTN_UP],
                   inner_flags, ctx->buf_mixed, inj_buf);

        rc = q4_qsa_layer_forward(ctx, L, ctx->buf_mixed, cb, cmd->pos_start + t0,
                                  pos_3d ? (pos_3d + (size_t)t0 * 3u) : NULL,
                                  inner_flags, ctx->buf_out, NULL);
        if (rc != Q4_OK) break;

        q4_hc_write_read_fused_ex(ctx, r_m, cb, ctx->buf_out, inj_buf,
                                  &ctx->layer_t[L][Q4_TID_HC_FFN_NORM],
                                  &ctx->layer_t[L][Q4_TID_HC_FFN_DOWN_INJECT],
                                  &ctx->layer_t[L][Q4_TID_HC_FFN_DOWN],
                                  &ctx->layer_t[L][Q4_TID_HC_FFN_INJECT],
                                  &ctx->layer_t[L][Q4_TID_HC_FFN_UP],
                                  NULL, 0u, inner_flags, ctx->buf_mixed, inj_buf);

        rc = q4_moe_layer_forward(ctx, L, ctx->buf_mixed, cb, inner_flags, ctx->buf_out, NULL);
        if (rc != Q4_OK) break;
        q4_hc_write_ctx(ctx, r_m, ctx->buf_out, inj_buf, cb, use_ref);

        ctx->state->mtp_seq_len = cmd->pos_start + t0 + cb;
        if (t0 + cb == K) {
            memcpy(ctx->buf_r_mtp, r_m + (size_t)(cb - 1u) * 8192u, 8192u * sizeof(float));
        }
        t0 += cb;
    }

    free(enw_tmp);
    free(hnw_tmp);
    free(arena);
    if (prof) prof->mtp_pcycles += q4_read_pcycles() - c0;
    return rc;
}

int q4_spec_mtp_catchup(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd) return Q4_ERR_NOT_INIT;
    const uint32_t K = cmd->batch_k;
    if (K == 0u) return Q4_OK;
    const float *R_seq = cmd->aux_vaddr
                       ? (const float *)(uintptr_t)cmd->aux_vaddr
                       : (const float *)(uintptr_t)ctx->state->r_trunk_save_vaddr;
    if (!R_seq) return Q4_ERR_INVALID_ARG;

    const uint32_t *toks = cmd->tokens_vaddr ? (const uint32_t *)(uintptr_t)cmd->tokens_vaddr : NULL;
    const uint32_t emb_mask = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE;
    const float    *embs = ((cmd->flags & emb_mask) && cmd->embd_in_vaddr)
                         ? (const float *)(uintptr_t)cmd->embd_in_vaddr : NULL;
    const int emb_bf16   = ((cmd->arg[7] & 1ULL) != 0ULL);
    const int emb_f16    = (((cmd->flags & Q4_STEP_FLAG_EMBD_OVERRIDE) != 0u) &&
                            ((cmd->arg[7] & 4ULL) != 0ULL));
    const int32_t *pos_3d = ((cmd->mrope_mode || (cmd->flags & Q4_STEP_FLAG_MROPE_3D)) &&
                             cmd->pos_3d_vaddr)
                          ? (const int32_t *)(uintptr_t)cmd->pos_3d_vaddr : NULL;

    if (K > 1u) {
        return sp_mtp_catchup_batch(ctx, cmd, R_seq, toks, embs, emb_bf16, emb_f16,
                                    pos_3d, cpl ? &cpl->prof : NULL);
    }

    float *emb_row = (float *)malloc(Q4_HIDDEN_SIZE * sizeof(float));
    if (!emb_row) return Q4_ERR_INTERNAL;
    const float *et = NULL;
    if (embs) {
        if (emb_f16) {
            const uint16_t *h16 = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
            for (uint32_t d = 0u; d < 2048u; d++) emb_row[d] = q4_f16_to_f32_bits(h16[d]);
            et = emb_row;
        } else if (emb_bf16) {
            const uint16_t *b = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
            for (uint32_t d = 0u; d < 2048u; d++) emb_row[d] = q4_bf16_to_f32_bits(b[d]);
            et = emb_row;
        } else {
            et = embs;
        }
    } else if (toks) {
        int rc = sp_load_embd_row(ctx, toks[0], emb_row);
        if (rc != Q4_OK) { free(emb_row); return rc; }
        et = emb_row;
    } else {
        free(emb_row);
        return Q4_ERR_INVALID_ARG;
    }
    int rc = sp_mtp_step_impl(ctx, R_seq, et, cmd->pos_start, pos_3d,
                              cmd->flags, NULL, NULL, NULL, cpl ? &cpl->prof : NULL);
    free(emb_row);
    return rc;
}

int q4_spec_mtp_draft(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd) return Q4_ERR_NOT_INIT;
    uint32_t steps = cmd->draft_steps ? cmd->draft_steps : 1u;
    if (steps > 8u) steps = 8u;

    /* aux_vaddr == 0xFFFFFFFFULL chains directly from ctx->buf_r_mtp (MTP-2/3 on live DSP!). */
    const float *r_cur = NULL;
    if (cmd->aux_vaddr == 0xFFFFFFFFULL) {
        r_cur = ctx->buf_r_mtp;
    } else if (cmd->aux_vaddr != 0ULL) {
        r_cur = (const float *)(uintptr_t)cmd->aux_vaddr;
    } else {
        r_cur = (const float *)(uintptr_t)ctx->state->r_trunk_save_vaddr;
    }
    if (!r_cur) return Q4_ERR_INVALID_ARG;

    const uint32_t V = ctx->global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
    uint32_t *out_toks = cmd->out_tokens_vaddr ? (uint32_t *)(uintptr_t)cmd->out_tokens_vaddr : NULL;
    float *hidden_out  = cmd->hidden_out_vaddr ? (float *)(uintptr_t)cmd->hidden_out_vaddr : NULL;
    float *logits_out  = cmd->logits_out_vaddr ? (float *)(uintptr_t)cmd->logits_out_vaddr : NULL;
    float *logits_tmp  = NULL;
    if (!logits_out && V > 0u) {
        logits_tmp = (float *)malloc((size_t)V * sizeof(float));
        if (!logits_tmp) return Q4_ERR_INTERNAL;
    }

    float *ex_buf = (float *)malloc(2u * Q4_HIDDEN_SIZE * sizeof(float));
    if (!ex_buf) { free(logits_tmp); return Q4_ERR_INTERNAL; }
    float *emb_row = ex_buf;
    float *x_head  = ex_buf + Q4_HIDDEN_SIZE;
    uint32_t tok_cur = cmd->anchor_token_id;
    const int emb_bf16 = ((cmd->arg[7] & 1ULL) != 0ULL);
    const int emb_f16  = (((cmd->flags & Q4_STEP_FLAG_EMBD_OVERRIDE) != 0u) &&
                          ((cmd->arg[7] & 4ULL) != 0ULL));
    const uint32_t emb_mask = Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE;
    const int32_t *pos_3d = ((cmd->mrope_mode || (cmd->flags & Q4_STEP_FLAG_MROPE_3D)) &&
                             cmd->pos_3d_vaddr)
                          ? (const int32_t *)(uintptr_t)cmd->pos_3d_vaddr : NULL;

    for (uint32_t s = 0u; s < steps; s++) {
        const float *et = emb_row;
        if (s == 0u && (cmd->flags & emb_mask) && cmd->embd_in_vaddr) {
            if (emb_f16) {
                const uint16_t *h16 = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
                for (uint32_t d = 0u; d < 2048u; d++) emb_row[d] = q4_f16_to_f32_bits(h16[d]);
            } else if (emb_bf16) {
                const uint16_t *b = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
                for (uint32_t d = 0u; d < 2048u; d++) emb_row[d] = q4_bf16_to_f32_bits(b[d]);
            } else {
                et = (const float *)(uintptr_t)cmd->embd_in_vaddr;
            }
        } else {
            int rc = sp_load_embd_row(ctx, tok_cur, emb_row);
            if (rc != Q4_OK) { free(ex_buf); free(logits_tmp); return rc; }
        }
        float *l_dst = logits_out ? (logits_out + (size_t)s * V) : logits_tmp;
        float *h_dst = hidden_out ? (hidden_out + (size_t)s * 2048u) : x_head;
        /* sp_mtp_step_impl writes post-MoE residual to ctx->buf_r_mtp after reading r_cur. */
        int rc = sp_mtp_step_impl(ctx, r_cur, et, cmd->pos_start + s,
                                  pos_3d ? (pos_3d + (size_t)s * 3u) : NULL, cmd->flags,
                                  NULL, h_dst,
                                  (cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) ? NULL : l_dst,
                                  cpl ? &cpl->prof : NULL);
        if (rc != Q4_OK) { free(ex_buf); free(logits_tmp); return rc; }

        if (!(cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) && l_dst && V > 0u) {
            float bv = -FLT_MAX;
            uint32_t bi = 0u;
            for (uint32_t v = 0u; v < V; v++) {
                if (l_dst[v] > bv) { bv = l_dst[v]; bi = v; }
            }
            tok_cur = bi;
            if (out_toks) out_toks[s] = bi;
        }
        r_cur = ctx->buf_r_mtp;
    }

    if ((cmd->flags & Q4_STEP_FLAG_SAVE_R_TRUNK) && ctx->state->r_trunk_save_vaddr != 0ULL) {
        void *dst = (void *)(uintptr_t)ctx->state->r_trunk_save_vaddr;
        memcpy(dst, ctx->buf_r_mtp, 8192u * sizeof(float));
        q4_dcache_clean(dst, 8192u * sizeof(float));
    }

    if (cpl) {
        cpl->n_out = steps;
        cpl->out_val[3] = tok_cur;
    }
    free(ex_buf);
    free(logits_tmp);
    return Q4_OK;
}

/* =========================================================================
 * 2. RadixArk DFlash2 Parallel Block-Diffusion Drafter
 * ========================================================================= */

static inline const q4_tensor_view_t *df_glob(const q4_engine_ctx_t *ctx, uint32_t tid) {
    return &ctx->df_global_t[tid - 100u];
}

static inline const q4_tensor_view_t *df_lay(const q4_engine_ctx_t *ctx, uint32_t l, uint32_t tid) {
    return &ctx->df_layer_t[l][tid - 100u];
}

/* Exact 2-sided GroupedDynamicCausalConv (K=2, G=16, groups=128, dyn_stride=512).
 * Zero-pads before row 0 of the 8-token block! */
static void df_conv2(const float *X, const float *dyn, uint32_t dyn_col_off,
                     const float *base_2x2048, const float *res, float *out, uint32_t blk_sz) {
    if (blk_sz == 0u) return; /* B3: safe for arbitrary short blocks L in [0..8] */
    for (uint32_t b = 0u; b < blk_sz; b++) {
        const float *db = dyn + (size_t)b * 512u + dyn_col_off;
        float *ob = out + (size_t)b * 2048u;
        const float *rb = res ? (res + (size_t)b * 2048u) : NULL;
        const float *x0 = X + (size_t)b * 2048u;
        const float *x1 = (b >= 1u) ? (X + (size_t)(b - 1u) * 2048u) : NULL;
        const float *b0 = base_2x2048;
        const float *b1 = base_2x2048 + 2048u;
        const float *d0 = db;
        const float *d1 = db + 128u;
        for (uint32_t c = 0u; c < 2048u; c++) {
            uint32_t g = c >> 4;
            float acc = (b0[c] + d0[g]) * x0[c];
            if (x1) acc += (b1[c] + d1[g]) * x1[c];
            ob[c] = rb ? (rb[c] + acc) : acc;
        }
    }
}

/* Ring layout: [5, 2 (0=K,1=V), 2064 (slot), 2 (kh), 128 (d)] FP16 */
static inline uint16_t *df_ring_ptr(const q4_state_desc_t *st, uint32_t l, uint32_t is_v,
                                    uint32_t slot, uint32_t kh) {
    uint64_t idx = ((((uint64_t)l * 2ULL + (uint64_t)is_v) * Q4_DF_RING_SIZE + (uint64_t)slot)
                    * Q4_DF_HEADS_KV + (uint64_t)kh) * Q4_DF_HEAD_DIM;
    return (uint16_t *)(uintptr_t)st->df_kv_ring_vaddr + idx;
}

typedef struct {
    float       *dst;
    const float *src;
    const float *w;
    uint32_t     n_rows;
    uint32_t     d;
    float        eps;
    int          p1;
    int          use_r;
} df_rmsnorm_job_t;

static void df_rmsnorm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const df_rmsnorm_job_t *j = (const df_rmsnorm_job_t *)arg;
    for (uint32_t b = wid; b < j->n_rows; b += nw) {
        q4_rms_norm_f32(j->dst + (size_t)b * j->d,
                        j->src + (size_t)b * j->d,
                        j->w, j->d, j->eps, j->p1, j->use_r);
    }
}

/* Wave 1K/150 D2b Part 1: Fused df_conv2_finish + residual add into H + next RMSNorm
 * per row b while H[b, 0..2047] (8 KiB) stays hot in L1D! Eliminates 10 pool barriers
 * and 10 [8x2048] DDR round-trips per 5-layer draft step (0-ULP bit-exact!). */
typedef struct {
    const float *X;
    const float *dyn;
    const float *base_w;
    float       *H;
    float       *norm_dst;    /* may alias H for final layer norm */
    const float *lnw;
    uint32_t     dyn_col_off;
    uint32_t     blk_sz;
    float        eps;
    int          p1;
    int          use_r;
} df_conv2_rmsnorm_job_t;

static void df_conv2_rmsnorm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const df_conv2_rmsnorm_job_t *j = (const df_conv2_rmsnorm_job_t *)arg;
    for (uint32_t b = wid; b < j->blk_sz; b += nw) {
        const float *db = j->dyn + (size_t)b * 512u + j->dyn_col_off;
        float       *hb = j->H   + (size_t)b * 2048u;
        const float *x0 = j->X   + (size_t)b * 2048u;
        const float *x1 = (b >= 1u) ? (j->X + (size_t)(b - 1u) * 2048u) : NULL;
#ifdef __hexagon__
        if (!j->use_r) {
            const float *const ptrs[5] = { x0, x1, j->base_w, j->base_w + 2048u, hb };
            q4_hvx_df_conv2_f32_v81(hb, ptrs, db, db + 128u);
        } else
#endif
        {
            const float *b0 = j->base_w;
            const float *b1 = j->base_w + 2048u;
            const float *d0 = db;
            const float *d1 = db + 128u;
            for (uint32_t c = 0u; c < 2048u; c++) {
                uint32_t g = c >> 4;
                float acc = (b0[c] + d0[g]) * x0[c];
                if (x1) acc += (b1[c] + d1[g]) * x1[c];
                hb[c] += acc;
            }
        }
        q4_rms_norm_f32(j->norm_dst + (size_t)b * 2048u, hb, j->lnw, 2048u, j->eps, j->p1, j->use_r);
    }
}

int q4_spec_dflash2_ingest_ref(q4_engine_ctx_t *ctx, const float *taps_flat,
                               const uint32_t *positions, uint32_t n_toks,
                               uint32_t step_flags) {
    if (!ctx || !ctx->ready || !ctx->df_hdr || !ctx->state->df_kv_ring_vaddr) {
        return Q4_ERR_NOT_INIT;
    }
    if (!taps_flat || !positions || n_toks == 0u) return Q4_OK;

    const float eps   = (ctx->df_hdr->rms_norm_eps > 0.0f) ? ctx->df_hdr->rms_norm_eps : 1e-6f;
    const int   p1    = (ctx->df_hdr->flags & Q4_DF_FLAG_NORM_PLUS_ONE) ? 1 : 0;
    const int   use_r = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const uint32_t n_layers = ctx->df_hdr->n_layers ? ctx->df_hdr->n_layers : Q4_DF_LAYERS;
    if (ctx->state->df_epoch == 0u) ctx->state->df_epoch = 1u;
    const uint64_t ep_hi = (uint64_t)ctx->state->df_epoch << 32;

    const size_t n_hctx = (size_t)n_toks * 2048u;
    const size_t n_kv   = (size_t)n_toks * 256u;
    float *ing_arena = (float *)sp_alloc128((n_hctx + 2u * n_kv + 2048u) * sizeof(float));
    if (!ing_arena) return Q4_ERR_INTERNAL;
    float *h_ctx = ing_arena;
    float *kc    = h_ctx + n_hctx;
    float *vc    = kc    + n_kv;
    float *hnw   = vc    + n_kv;

    /* h_ctx = rms_norm(fc @ taps, hidden_norm, 2048, eps) */
    q4_linear_f32(ctx, df_glob(ctx, Q4_TID_DF_FC), taps_flat, n_toks, 0u, 2048u,
                  step_flags, h_ctx, 2048u);
    q4_tensor_load_f32(df_glob(ctx, Q4_TID_DF_HIDDEN_NORM), hnw, 2048u);
    if (!use_r && n_toks > 1u && q4_session_n_workers(ctx->sess) > 1u) {
        df_rmsnorm_job_t nj = { h_ctx, h_ctx, hnw, n_toks, 2048u, eps, p1, 0 };
        q4_pool_dispatch(ctx->sess, df_rmsnorm_worker, &nj);
    } else {
        for (uint32_t r = 0u; r < n_toks; r++) {
            q4_rms_norm_f32(h_ctx + (size_t)r * 2048u, h_ctx + (size_t)r * 2048u,
                            hnw, 2048u, eps, p1, use_r);
        }
    }

    float knw[128] __attribute__((aligned(128)));
    for (uint32_t l = 0u; l < n_layers; l++) {
        q4_linear_pair_shared_x(ctx,
                                df_lay(ctx, l, Q4_TID_DF_K_PROJ), 256u, kc, 256u,
                                df_lay(ctx, l, Q4_TID_DF_V_PROJ), 256u, vc, 256u,
                                h_ctx, n_toks, step_flags);
        q4_tensor_load_f32(df_lay(ctx, l, Q4_TID_DF_K_NORM), knw, 128u);

        float df_ic[64] __attribute__((aligned(128)));
        float df_is[64] __attribute__((aligned(128)));
        for (uint32_t r = 0u; r < n_toks; r++) {
            uint32_t pos  = positions[r];
            uint32_t slot = pos % Q4_DF_RING_SIZE;
            float *krow = kc + (size_t)r * 256u;
            q4_rope_neox_sincos_f32(Q4_DF_ROTARY_DIM, ctx->df_inv_freq,
                                    (int32_t)pos, (int32_t)pos, (int32_t)pos, 0,
                                    df_ic, df_is, use_r);
            for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; kh++) {
                float *kr = krow + kh * 128u;
                q4_rms_norm_f32(kr, kr, knw, 128u, eps, p1, use_r);
            }
            q4_rope_neox_apply_f32(krow, Q4_DF_HEADS_KV, 128u, Q4_DF_ROTARY_DIM,
                                   df_ic, df_is, use_r);
            for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; kh++) {
                const float *kr = krow + kh * 128u;
                const float *vr = vc + (size_t)r * 256u + kh * 128u;
                uint16_t *kd = df_ring_ptr(ctx->state, l, 0u, slot, kh);
                uint16_t *vd = df_ring_ptr(ctx->state, l, 1u, slot, kh);
                for (uint32_t d = 0u; d < 128u; d++) {
                    kd[d] = q4_f32_to_f16_bits(kr[d]);
                    vd[d] = q4_f32_to_f16_bits(vr[d]);
                }
            }
            if (l == 0u) {
                ctx->df_ring_tags[slot] = ep_hi | (uint64_t)pos;
                if (pos + 1u > ctx->state->df_ctx_len) ctx->state->df_ctx_len = pos + 1u;
            }
        }
    }

    free(ing_arena);
    return Q4_OK;
}

typedef struct {
    const double *df_inv_freq;
    float        *q_blk;
    float        *k_blk;
    const float  *qnw;
    const float  *knw;
    uint32_t      B;
    uint32_t      anchor_pos;
    float         eps;
    int           p1;
    int           use_r;
} df_qk_norm_rope_job_t;

static void df_qk_norm_rope_worker(void *arg, uint32_t wid, uint32_t nw) {
    const df_qk_norm_rope_job_t *j = (const df_qk_norm_rope_job_t *)arg;
    float df_c[64] __attribute__((aligned(128)));
    float df_s[64] __attribute__((aligned(128)));
    for (uint32_t b = wid; b < j->B; b += nw) {
        int32_t bp = (int32_t)(j->anchor_pos + b);
        q4_rope_neox_sincos_f32(Q4_DF_ROTARY_DIM, j->df_inv_freq, bp, bp, bp, 0,
                                df_c, df_s, j->use_r);
        float *qb = j->q_blk + (size_t)b * 2048u;
        for (uint32_t h = 0u; h < Q4_DF_HEADS_Q; h++) {
            float *qh = qb + (size_t)h * 128u;
            q4_rms_norm_f32(qh, qh, j->qnw, 128u, j->eps, j->p1, j->use_r);
        }
        q4_rope_neox_apply_f32(qb, Q4_DF_HEADS_Q, 128u, Q4_DF_ROTARY_DIM, df_c, df_s, j->use_r);
        float *kb = j->k_blk + (size_t)b * 256u;
        for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; kh++) {
            float *khp = kb + (size_t)kh * 128u;
            q4_rms_norm_f32(khp, khp, j->knw, 128u, j->eps, j->p1, j->use_r);
        }
        q4_rope_neox_apply_f32(kb, Q4_DF_HEADS_KV, 128u, Q4_DF_ROTARY_DIM, df_c, df_s, j->use_r);
    }
}

static float *df_ensure_arena(q4_engine_ctx_t *ctx, size_t need_floats) {
    if (ctx->buf_df_arena && ctx->buf_df_arena_floats >= need_floats) {
        return ctx->buf_df_arena;
    }
    free(ctx->buf_df_arena);
    ctx->buf_df_arena = (float *)sp_alloc128(need_floats * sizeof(float));
    if (ctx->buf_df_arena) memset(ctx->buf_df_arena, 0, need_floats * sizeof(float));
    ctx->buf_df_arena_floats = ctx->buf_df_arena ? need_floats : 0u;
    return ctx->buf_df_arena;
}

#ifdef __hexagon__
/* Arm 10: 8-thread parallel HVX DFlash2 helpers (conv2, SwiGLU, GQA-8 SWA attention). */
typedef struct {
    const float *X, *dyn, *base_w, *res;
    float       *out;
    uint32_t     dyn_col_off, blk_sz;
} df_conv2_job_t;

static void df_conv2_worker(void *arg, uint32_t wid, uint32_t nw) {
    const df_conv2_job_t *j = (const df_conv2_job_t *)arg;
    for (uint32_t b = wid; b < j->blk_sz; b += nw) {
        const float *db = j->dyn + (size_t)b * 512u + j->dyn_col_off;
        float *ob       = j->out + (size_t)b * 2048u;
        const float *rb = j->res ? (j->res + (size_t)b * 2048u) : NULL;
        const float *x0 = j->X + (size_t)b * 2048u;
        const float *x1 = (b >= 1u) ? (j->X + (size_t)(b - 1u) * 2048u) : NULL;
        const float *const ptrs[5] = { x0, x1, j->base_w, j->base_w + 2048u, rb };
        q4_hvx_df_conv2_f32_v81(ob, ptrs, db, db + 128u);
    }
}

typedef struct {
    float       *mg;
    const float *mu;
    uint32_t     n_elems;
} df_silu_job_t;

static void df_silu_mul_worker(void *arg, uint32_t wid, uint32_t nw) {
    const df_silu_job_t *j = (const df_silu_job_t *)arg;
    const uint32_t chunk = (((j->n_elems + nw - 1u) / nw) + 31u) & ~31u;
    const uint32_t i0 = wid * chunk;
    if (i0 >= j->n_elems) return;
    const uint32_t i1 = (i0 + chunk < j->n_elems) ? (i0 + chunk) : j->n_elems;
#ifdef __hexagon__
    uint32_t ia = (i0 + 31u) & ~31u;
    if (ia > i1) ia = i1;
    uint32_t ib = i1 & ~31u;
    if (ib < ia) ib = ia;
    for (uint32_t i = i0; i < ia; i++) j->mg[i] = sp_silu(j->mg[i]) * j->mu[i];
    if (ib > ia && ((uintptr_t)(j->mg + ia) & 127u) == 0u &&
        ((uintptr_t)(j->mu + ia) & 127u) == 0u) {
        q4_hvx_silu_mul_f32_v81(j->mg + ia, j->mu + ia, ib - ia);
    } else {
        for (uint32_t i = ia; i < ib; i++) j->mg[i] = sp_silu(j->mg[i]) * j->mu[i];
    }
    for (uint32_t i = ib; i < i1; i++) j->mg[i] = sp_silu(j->mg[i]) * j->mu[i];
#else
    for (uint32_t i = i0; i < i1; i++) j->mg[i] = sp_silu(j->mg[i]) * j->mu[i];
#endif
}

typedef struct {
    const q4_engine_ctx_t *ctx;
    uint32_t               layer;
    uint32_t               B;
    int64_t                s, j_lo, win;
    uint64_t               ep_hi;
    float                  scale;
    const float           *q_blk; /* [B, 2048] 128B aligned */
    const float           *k_blk; /* [B, 256]  128B aligned */
    const float           *v_blk; /* [B, 256]  128B aligned */
    float                 *ao;    /* [B, 2048] 128B aligned */
    q4_submk_barrier_t     bar;
} df_swa_job_t;

/* Wave 3A (P3): Shared-KV across B=8 tokens + 8T Flash-Decoding across 2 KV heads x 4 chunks.
 * Loads every (kh, slot) K/V vector ONCE from DDR into L1D and reuses it across all B=8 queries
 * (8x KV ring DDR reduction!), while keeping all 8 Hexagon threads 100% busy.
 * Per-worker scratch in worker_dq[wid*12288]: acc[8][8][128] (32 KiB) + mm[8][32] (1 KiB) + ls[8][32] (1 KiB) = 34 KiB <= 48 KiB. */
static void df_swa_gqa8_worker(void *arg, uint32_t wid, uint32_t nw) {
    df_swa_job_t *j = (df_swa_job_t *)arg;
    const uint32_t B = (j->B <= Q4_DF_BLOCK_SIZE) ? j->B : Q4_DF_BLOCK_SIZE;
    int64_t min_j_b[Q4_DF_BLOCK_SIZE];
    for (uint32_t b = 0u; b < B; b++) {
        int64_t mj = j->s + (int64_t)b - j->win + 1;
        min_j_b[b] = (mj < j->j_lo) ? j->j_lo : mj;
    }

    if (nw < 2u) {
        /* 1T path: still shares each (kh, jj) KV load across all B=8 tokens! */
        float *wbase  = j->ctx->worker_dq;
        float *acc    = wbase;
        float *mm_vec = wbase + 8192u;
        float *ls_vec = wbase + 8448u;
        for (uint32_t kh = 0u; kh < Q4_DF_HEADS_KV; kh++) {
            for (uint32_t b = 0u; b < B; b++) {
                float *mb = mm_vec + (size_t)b * 32u;
                float *lb = ls_vec + (size_t)b * 32u;
                for (uint32_t g = 0u; g < 32u; g++) { mb[g] = -FLT_MAX; lb[g] = 0.0f; }
            }
            memset(acc, 0, (size_t)B * 1024u * sizeof(float));
            for (int64_t jj = j->j_lo; jj < j->s; jj++) {
                uint32_t slot = (uint32_t)((uint64_t)jj % Q4_DF_RING_SIZE);
                if (j->ctx->df_ring_tags[slot] != (j->ep_hi | (uint64_t)jj)) continue;
                const uint16_t *kp = df_ring_ptr(j->ctx->state, j->layer, 0u, slot, kh);
                const uint16_t *vp = df_ring_ptr(j->ctx->state, j->layer, 1u, slot, kh);
                for (uint32_t b = 0u; b < B; b++) {
                    if (jj < min_j_b[b]) break;
                    const float *qb = j->q_blk + (size_t)b * 2048u + (size_t)kh * 8u * 128u;
                    q4_hvx_gqa8_step_d128_f16kv_v81(qb, kp, vp, j->scale,
                                                    acc + (size_t)b * 1024u,
                                                    mm_vec + (size_t)b * 32u,
                                                    ls_vec + (size_t)b * 32u);
                }
            }
            for (uint32_t bk = 0u; bk < B; bk++) {
                const float *kp = j->k_blk + (size_t)bk * 256u + kh * 128u;
                const float *vp = j->v_blk + (size_t)bk * 256u + kh * 128u;
                for (uint32_t b = 0u; b < B; b++) {
                    const float *qb = j->q_blk + (size_t)b * 2048u + (size_t)kh * 8u * 128u;
                    q4_hvx_gqa8_step_d128_f32_v81(qb, kp, vp, j->scale,
                                                  acc + (size_t)b * 1024u,
                                                  mm_vec + (size_t)b * 32u,
                                                  ls_vec + (size_t)b * 32u);
                }
            }
            for (uint32_t b = 0u; b < B; b++) {
                float *ab = j->ao + (size_t)b * 2048u + (size_t)kh * 8u * 128u;
                const float *lb = ls_vec + (size_t)b * 32u;
                for (uint32_t g = 0u; g < 8u; g++) {
                    float ls = lb[g];
                    float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
                    float *ag = acc + (size_t)b * 1024u + (size_t)g * 128u;
                    q4_hvx_vec_scale_f32_v81(ag, inv_l, 128u);
                    memcpy(ab + (size_t)g * 128u, ag, 128u * sizeof(float));
                }
            }
        }
        return;
    }

    /* Multi-thread path (nw >= 2): 2 KV heads x n_chunks time bands (8T -> 2 x 4 chunks). */
    const uint32_t n_chunks = nw >> 1; /* >= 1 */
    const uint32_t active_w = n_chunks << 1;
    if (wid < active_w) {
        const uint32_t kh = wid & 1u;
        const uint32_t ci = wid >> 1;
        float *wbase  = j->ctx->worker_dq + (size_t)wid * 12288u;
        float *acc    = wbase;          /* [B][8][128] = 32 KiB */
        float *mm_vec = wbase + 8192u;  /* [B][32]     =  1 KiB */
        float *ls_vec = wbase + 8448u;  /* [B][32]     =  1 KiB */
        for (uint32_t b = 0u; b < B; b++) {
            float *mb = mm_vec + (size_t)b * 32u;
            float *lb = ls_vec + (size_t)b * 32u;
            for (uint32_t g = 0u; g < 32u; g++) { mb[g] = -FLT_MAX; lb[g] = 0.0f; }
        }
        memset(acc, 0, (size_t)B * 1024u * sizeof(float));

        const uint64_t n_ctx = (j->s > j->j_lo) ? (uint64_t)(j->s - j->j_lo) : 0ULL;
        const uint64_t per   = (n_ctx + (uint64_t)n_chunks - 1ULL) / (uint64_t)n_chunks;
        int64_t c_lo = j->j_lo + (int64_t)((uint64_t)ci * per);
        int64_t c_hi = c_lo + (int64_t)per;
        if (c_lo > j->s) c_lo = j->s;
        if (c_hi > j->s) c_hi = j->s;

        for (int64_t jj = c_lo; jj < c_hi; jj++) {
            uint32_t slot = (uint32_t)((uint64_t)jj % Q4_DF_RING_SIZE);
            if (j->ctx->df_ring_tags[slot] != (j->ep_hi | (uint64_t)jj)) continue;
            const uint16_t *kp = df_ring_ptr(j->ctx->state, j->layer, 0u, slot, kh);
            const uint16_t *vp = df_ring_ptr(j->ctx->state, j->layer, 1u, slot, kh);
            for (uint32_t b = 0u; b < B; b++) {
                if (jj < min_j_b[b]) break;
                const float *qb = j->q_blk + (size_t)b * 2048u + (size_t)kh * 8u * 128u;
                q4_hvx_gqa8_step_d128_f16kv_v81(qb, kp, vp, j->scale,
                                                acc + (size_t)b * 1024u,
                                                mm_vec + (size_t)b * 32u,
                                                ls_vec + (size_t)b * 32u);
            }
        }
        if (ci == 0u) {
            for (uint32_t bk = 0u; bk < B; bk++) {
                const float *kp = j->k_blk + (size_t)bk * 256u + kh * 128u;
                const float *vp = j->v_blk + (size_t)bk * 256u + kh * 128u;
                for (uint32_t b = 0u; b < B; b++) {
                    const float *qb = j->q_blk + (size_t)b * 2048u + (size_t)kh * 8u * 128u;
                    q4_hvx_gqa8_step_d128_f32_v81(qb, kp, vp, j->scale,
                                                  acc + (size_t)b * 1024u,
                                                  mm_vec + (size_t)b * 32u,
                                                  ls_vec + (size_t)b * 32u);
                }
            }
        }
        if (n_chunks == 1u) {
            for (uint32_t b = 0u; b < B; b++) {
                float *ab = j->ao + (size_t)b * 2048u + (size_t)kh * 8u * 128u;
                const float *lb = ls_vec + (size_t)b * 32u;
                for (uint32_t g = 0u; g < 8u; g++) {
                    float ls = lb[g];
                    float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
                    float *ag = acc + (size_t)b * 1024u + (size_t)g * 128u;
                    q4_hvx_vec_scale_f32_v81(ag, inv_l, 128u);
                    memcpy(ab + (size_t)g * 128u, ag, 128u * sizeof(float));
                }
            }
            return;
        }
    }
    if (n_chunks == 1u) return;

    uint32_t seq = 0u;
    if (q4_submk_barrier(&j->bar, wid, nw - 1u, &seq) != Q4_OK) return;

    /* Phase 2: All nw workers merge the B*2 = 16 (b, kh) outputs across n_chunks partial states. */
    const uint32_t n_units = B * Q4_DF_HEADS_KV;
    for (uint32_t u = wid; u < n_units; u += nw) {
        const uint32_t b  = u >> 1;
        const uint32_t kh = u & 1u;
        float *ab = j->ao + (size_t)b * 2048u + (size_t)kh * 8u * 128u;
        for (uint32_t g = 0u; g < 8u; g++) {
            float m_tot = -FLT_MAX;
            for (uint32_t ci = 0u; ci < n_chunks; ci++) {
                const uint32_t sw = (ci << 1) | kh;
                const float *sw_base = j->ctx->worker_dq + (size_t)sw * 12288u;
                float lc = sw_base[8448u + (size_t)b * 32u + g];
                if (lc > 0.0f) {
                    float mc = sw_base[8192u + (size_t)b * 32u + g];
                    if (mc > m_tot) m_tot = mc;
                }
            }
            float *dst = ab + (size_t)g * 128u;
            memset(dst, 0, 128u * sizeof(float));
            float l_tot = 0.0f;
            if (m_tot > -FLT_MAX) {
                for (uint32_t ci = 0u; ci < n_chunks; ci++) {
                    const uint32_t sw = (ci << 1) | kh;
                    const float *sw_base = j->ctx->worker_dq + (size_t)sw * 12288u;
                    float lc = sw_base[8448u + (size_t)b * 32u + g];
                    if (lc <= 0.0f) continue;
                    float mc = sw_base[8192u + (size_t)b * 32u + g];
                    float wc = expf(mc - m_tot);
                    l_tot += lc * wc;
                    const float *src_acc = sw_base + (size_t)b * 1024u + (size_t)g * 128u;
                    q4_hvx_vec_axpy_f32_v81(dst, src_acc, wc, 128u);
                }
            }
            float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
            q4_hvx_vec_scale_f32_v81(dst, inv_l, 128u);
        }
    }
}
#endif

typedef struct {
    const q4_tensor_view_t *cb_s;
    const uint32_t         *t16_ids;
    float                  *succ_all; /* [n_succ * Q4_DF_SEL_RANK] */
    uint32_t                n_succ;
    int32_t                 err;
} df_sel_succ_job_t;

/* Wave 3A (P3): 8T parallel CandidateSelector SUCC_CB dequant (0-ULP bit-exact!).
 * All ndraft * 16 <= 112 candidate IDs are known before the Markov loop starts. */
static void df_sel_succ_worker(void *arg, uint32_t wid, uint32_t nw) {
    df_sel_succ_job_t *j = (df_sel_succ_job_t *)arg;
    const q4_tensor_view_t *cb = j->cb_s;
    const uint32_t qmode = cb->flags & Q4_QMODE_MASK;
    for (uint32_t idx = wid; idx < j->n_succ; idx += nw) {
        const uint32_t cid = j->t16_ids[idx];
        if (cid >= cb->n_rows) {
            memset(j->succ_all + (size_t)idx * Q4_DF_SEL_RANK, 0,
                   (size_t)Q4_DF_SEL_RANK * sizeof(float));
            continue;
        }
        int rc = q4_dequant_row_ref(cb->qtype, cb->layout_mode, qmode,
                                    cb->scale_exp_bias, cb->data, cb->plane_off,
                                    cid, Q4_DF_SEL_RANK,
                                    j->succ_all + (size_t)idx * Q4_DF_SEL_RANK);
        if (rc != Q4_OK) {
            int32_t zero = 0;
            (void)__atomic_compare_exchange_n(&j->err, &zero, rc, 0,
                                              __ATOMIC_RELEASE, __ATOMIC_RELAXED);
            return;
        }
    }
}

static int df_load_codebook_row(q4_engine_ctx_t *ctx, uint32_t tid, uint32_t row_id, float *dst_256) {
    const q4_tensor_view_t *cb = df_glob(ctx, tid);
    if (cb->data) {
        if (row_id >= cb->n_rows) return Q4_ERR_INVALID_ARG;
        return q4_dequant_row_ref(cb->qtype, cb->layout_mode, cb->flags & Q4_QMODE_MASK,
                                  cb->scale_exp_bias, cb->data, cb->plane_off,
                                  row_id, Q4_DF_SEL_RANK, dst_256);
    }
    if (ctx->host_row_fn) {
        return ctx->host_row_fn(ctx->host_row_user, tid, row_id, dst_256, Q4_DF_SEL_RANK);
    }
    return Q4_ERR_NOT_INIT;
}

static inline size_t df_arena_floats(const q4_engine_ctx_t *ctx) {
    const uint32_t inter = (ctx && ctx->df_hdr && ctx->df_hdr->intermediate_size)
                         ? ctx->df_hdr->intermediate_size : Q4_DF_INTER_SIZE;
    const size_t n_b2k   = (size_t)Q4_DF_BLOCK_SIZE * Q4_HIDDEN_SIZE;
    const size_t n_bint  = ((size_t)Q4_DF_BLOCK_SIZE * inter + 31u) & ~(size_t)31u;
    return 6u * n_b2k + (size_t)Q4_DF_BLOCK_SIZE * 512u
         + 2u * (size_t)Q4_DF_BLOCK_SIZE * 256u + 2u * n_bint + 8192u + 2048u
         + 512u + (size_t)Q4_DF_MAX_DRAFT * Q4_DF_SEL_RANK + 896u + n_b2k;
}

/* Wave 1K/150 D4a (CHONK_DFLASH2_BELLMAN):
 * Exact backward Bellman DP over [ndraft][16][16] CandidateSelector transition table:
 *   V[ndraft][k] = 0.0f
 *   V[i][p]      = max_k P[i][p][k] * (1.0f + V[i + 1][k])   for i = ndraft-1 .. 1
 * Computes optimal expected future accepted draft tokens for every predecessor state
 * (~1,792 FMAs < 5 us, 0 B extra RAM, 0.0 TV distance). */
void q4_df2_bellman_dp_solve(const float *p_trans, uint32_t ndraft, float *v_dp) {
    const uint32_t K = Q4_DF_SEL_TOP_K;
    if (!p_trans || !v_dp || ndraft == 0u || ndraft > Q4_DF_MAX_DRAFT) return;
    for (uint32_t k = 0u; k < K; k++) {
        v_dp[(size_t)ndraft * K + k] = 0.0f;
    }
    for (uint32_t step = ndraft; step > 1u; step--) {
        const uint32_t i = step - 1u; /* i = ndraft-1 .. 1 */
        const float *v_nxt = v_dp + (size_t)(i + 1u) * K;
        float       *v_cur = v_dp + (size_t)i * K;
        for (uint32_t p = 0u; p < K; p++) {
            const float *p_row = p_trans + ((size_t)i * K + p) * K;
            float best_q = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                const float pk = p_row[k];
                if (pk > 0.0f) {
                    const float qv = pk * (1.0f + v_nxt[k]);
                    if (qv > best_q) best_q = qv;
                }
            }
            v_cur[p] = best_q;
        }
    }
}

static int df_bellman_row_prob(q4_engine_ctx_t *ctx, uint32_t slot, uint32_t prev_tok,
                               uint32_t V_lm, int has_cb, int use_r,
                               const uint32_t *t16_ids, const float *t16_vals,
                               const float *hp, const float *succ_all,
                               float *pred_row, float *succ_row, float *vp,
                               float *p_out_16) {
    const uint32_t K = Q4_DF_SEL_TOP_K;
    if (has_cb) {
        int rc = df_load_codebook_row(ctx, Q4_TID_DF_SEL_PRED_CB, prev_tok, pred_row);
        if (rc != Q4_OK) return rc;
        const float *hps = hp + (size_t)slot * Q4_DF_SEL_RANK;
        for (uint32_t r = 0u; r < Q4_DF_SEL_RANK; r++) vp[r] = pred_row[r] * hps[r];
    }
    float sc[Q4_DF_SEL_TOP_K];
    uint8_t valid[Q4_DF_SEL_TOP_K];
    float max_sc = -FLT_MAX;
    uint32_t nv = 0u;
    for (uint32_t j = 0u; j < K; j++) {
        const uint32_t idx  = slot * K + j;
        const uint32_t cand = t16_ids[idx];
        if (cand >= V_lm || !isfinite(t16_vals[idx]) || t16_vals[idx] <= -FLT_MAX) {
            sc[j] = -FLT_MAX;
            valid[j] = 0u;
            p_out_16[j] = 0.0f;
            continue;
        }
        float bi = 0.0f;
        if (has_cb) {
            const float *srow;
            if (succ_all) {
                srow = succ_all + (size_t)idx * Q4_DF_SEL_RANK;
            } else {
                int rc = df_load_codebook_row(ctx, Q4_TID_DF_SEL_SUCC_CB, cand, succ_row);
                if (rc != Q4_OK) return rc;
                srow = succ_row;
            }
#ifdef __hexagon__
            if (!use_r) {
                bi = q4_hvx_dot_f32_f32_v81(srow, vp, Q4_DF_SEL_RANK);
            } else
#endif
            {
                for (uint32_t r = 0u; r < Q4_DF_SEL_RANK; r++) bi += srow[r] * vp[r];
            }
        }
        sc[j] = t16_vals[idx] + bi;
        valid[j] = 1u;
        if (nv == 0u || sc[j] > max_sc) max_sc = sc[j];
        nv++;
    }
    if (nv > 0u) {
        float z = 0.0f;
        for (uint32_t j = 0u; j < K; j++) {
            if (valid[j]) {
                p_out_16[j] = expf(sc[j] - max_sc);
                z += p_out_16[j];
            }
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        for (uint32_t j = 0u; j < K; j++) {
            if (valid[j]) p_out_16[j] *= inv_z;
        }
    }
    return Q4_OK;
}

typedef struct {
    q4_engine_ctx_t        *ctx;
    const q4_tensor_view_t *cb_p;
    const uint32_t         *t16_ids;
    const float            *t16_vals;
    const float            *hp;
    const float            *succ_all;
    float                  *p_trans;
    uint32_t                ndraft;
    uint32_t                V_lm;
    int                     use_r;
    int32_t                 err;
} df_bellman_trans_job_t;

static void df_bellman_trans_worker(void *arg, uint32_t wid, uint32_t nw) {
    df_bellman_trans_job_t *j = (df_bellman_trans_job_t *)arg;
    const uint32_t K = Q4_DF_SEL_TOP_K;
    const uint32_t n_tasks = (j->ndraft > 1u) ? ((j->ndraft - 1u) * K) : 0u;
    float *wbase    = j->ctx->worker_dq + (size_t)wid * 12288u;
    float *pred_row = wbase;
    float *vp       = wbase + Q4_DF_SEL_RANK;
    const uint32_t qmode = j->cb_p->flags & Q4_QMODE_MASK;

    for (uint32_t task = wid; task < n_tasks; task += nw) {
        const uint32_t slot = 1u + (task / K);
        const uint32_t p    = task % K;
        float *p_out = j->p_trans + ((size_t)slot * K + p) * K;
        const uint32_t prev_idx = (slot - 1u) * K + p;
        const uint32_t prev_tok = j->t16_ids[prev_idx];
        if (!j->cb_p || !j->cb_p->data || prev_tok >= j->V_lm || prev_tok >= j->cb_p->n_rows ||
            !isfinite(j->t16_vals[prev_idx]) || j->t16_vals[prev_idx] <= -FLT_MAX) {
            memset(p_out, 0, (size_t)K * sizeof(float));
            continue;
        }
        int rc = q4_dequant_row_ref(j->cb_p->qtype, j->cb_p->layout_mode, qmode,
                                    j->cb_p->scale_exp_bias, j->cb_p->data, j->cb_p->plane_off,
                                    prev_tok, Q4_DF_SEL_RANK, pred_row);
        if (rc != Q4_OK) {
            int32_t zero = 0;
            (void)__atomic_compare_exchange_n(&j->err, &zero, rc, 0,
                                              __ATOMIC_RELEASE, __ATOMIC_RELAXED);
            return;
        }
        const float *hps = j->hp + (size_t)slot * Q4_DF_SEL_RANK;
        for (uint32_t r = 0u; r < Q4_DF_SEL_RANK; r++) vp[r] = pred_row[r] * hps[r];

        float sc[Q4_DF_SEL_TOP_K];
        uint8_t valid[Q4_DF_SEL_TOP_K];
        float max_sc = -FLT_MAX;
        uint32_t nv = 0u;
        for (uint32_t k = 0u; k < K; k++) {
            const uint32_t idx  = slot * K + k;
            const uint32_t cand = j->t16_ids[idx];
            if (cand >= j->V_lm || !isfinite(j->t16_vals[idx]) || j->t16_vals[idx] <= -FLT_MAX) {
                sc[k] = -FLT_MAX;
                valid[k] = 0u;
                p_out[k] = 0.0f;
                continue;
            }
            const float *srow = j->succ_all + (size_t)idx * Q4_DF_SEL_RANK;
            float bi;
#ifdef __hexagon__
            if (!j->use_r) {
                bi = q4_hvx_dot_f32_f32_v81(srow, vp, Q4_DF_SEL_RANK);
            } else
#endif
            {
                bi = 0.0f;
                for (uint32_t r = 0u; r < Q4_DF_SEL_RANK; r++) bi += srow[r] * vp[r];
            }
            sc[k] = j->t16_vals[idx] + bi;
            valid[k] = 1u;
            if (nv == 0u || sc[k] > max_sc) max_sc = sc[k];
            nv++;
        }
        if (nv > 0u) {
            float z = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                if (valid[k]) {
                    p_out[k] = expf(sc[k] - max_sc);
                    z += p_out[k];
                }
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                if (valid[k]) p_out[k] *= inv_z;
            }
        }
    }
}

static __attribute__((noinline)) int df_bellman_build_tables(
    q4_engine_ctx_t *ctx, uint32_t anchor_tok, uint32_t ndraft, uint32_t V_lm,
    int has_cb, int use_r, uint32_t nw,
    const uint32_t *t16_ids, const float *t16_vals,
    const float *hp, const float *succ_all,
    float *pred_row, float *succ_row, float *vp,
    float *p_trans, float *v_dp) {
    const uint32_t K = Q4_DF_SEL_TOP_K;
    if (ndraft == 0u) return Q4_OK;

    /* Slot 0: single predecessor p=0 (anchor_tok) */
    int rc = df_bellman_row_prob(ctx, 0u, anchor_tok, V_lm, has_cb, use_r,
                                 t16_ids, t16_vals, hp, succ_all,
                                 pred_row, succ_row, vp, p_trans);
    if (rc != Q4_OK) return rc;

    if (ndraft > 1u) {
        const q4_tensor_view_t *cb_p = df_glob(ctx, Q4_TID_DF_SEL_PRED_CB);
        if (!has_cb) {
            /* Unary-only: transition probs independent of predecessor p */
            for (uint32_t slot = 1u; slot < ndraft; slot++) {
                float row0[Q4_DF_SEL_TOP_K];
                memset(row0, 0, sizeof(row0));
                rc = df_bellman_row_prob(ctx, slot, 0u, V_lm, 0, use_r,
                                         t16_ids, t16_vals, hp, succ_all,
                                         pred_row, succ_row, vp, row0);
                if (rc != Q4_OK) return rc;
                for (uint32_t p = 0u; p < K; p++) {
                    const uint32_t pidx = (slot - 1u) * K + p;
                    float *dst = p_trans + ((size_t)slot * K + p) * K;
                    if (t16_ids[pidx] < V_lm && isfinite(t16_vals[pidx]) && t16_vals[pidx] > -FLT_MAX) {
                        memcpy(dst, row0, (size_t)K * sizeof(float));
                    } else {
                        memset(dst, 0, (size_t)K * sizeof(float));
                    }
                }
            }
        } else if (!use_r && nw > 1u && cb_p->data && succ_all && ctx->worker_dq) {
            df_bellman_trans_job_t tj;
            tj.ctx      = ctx;
            tj.cb_p     = cb_p;
            tj.t16_ids  = t16_ids;
            tj.t16_vals = t16_vals;
            tj.hp       = hp;
            tj.succ_all = succ_all;
            tj.p_trans  = p_trans;
            tj.ndraft   = ndraft;
            tj.V_lm     = V_lm;
            tj.use_r    = use_r;
            tj.err      = Q4_OK;
            q4_pool_dispatch(ctx->sess, df_bellman_trans_worker, &tj);
            if (tj.err != Q4_OK) return tj.err;
        } else {
            for (uint32_t slot = 1u; slot < ndraft; slot++) {
                for (uint32_t p = 0u; p < K; p++) {
                    const uint32_t pidx = (slot - 1u) * K + p;
                    const uint32_t ptok = t16_ids[pidx];
                    float *dst = p_trans + ((size_t)slot * K + p) * K;
                    if (ptok >= V_lm || !isfinite(t16_vals[pidx]) || t16_vals[pidx] <= -FLT_MAX) {
                        memset(dst, 0, (size_t)K * sizeof(float));
                        continue;
                    }
                    int reused = 0;
                    for (uint32_t p0 = 0u; p0 < p; p0++) {
                        const uint32_t pidx0 = (slot - 1u) * K + p0;
                        if (t16_ids[pidx0] == ptok && isfinite(t16_vals[pidx0]) && t16_vals[pidx0] > -FLT_MAX) {
                            memcpy(dst, p_trans + ((size_t)slot * K + p0) * K, (size_t)K * sizeof(float));
                            reused = 1;
                            break;
                        }
                    }
                    if (!reused) {
                        rc = df_bellman_row_prob(ctx, slot, ptok, V_lm, 1, use_r,
                                                 t16_ids, t16_vals, hp, succ_all,
                                                 pred_row, succ_row, vp, dst);
                        if (rc != Q4_OK) return rc;
                    }
                }
            }
        }
    }

    q4_df2_bellman_dp_solve(p_trans, ndraft, v_dp);
    return Q4_OK;
}

/* EG-B3 + Wave 1K/150 D4a: Exact ancestor-closed K<=8 Astra-Tree continuation-weighted
 * Bellman expansion: priority = reach_prob[u] * P(u->k) * (1 + V[d+1][k])!
 * Max expansions <= 7, max branch <= 8 -> <= 56 frontier entries (~1.5 KiB stack, 0 B heap). */
typedef struct {
    float    ev_score;
    float    reach_prob;
    float    edge_prob;
    uint32_t token_id;
    uint8_t  depth;
    uint8_t  parent_id;
    uint8_t  cand_rank;
    uint8_t  used;
} df_astra_cand_t;

static inline uint64_t df_pack_u8x8(const uint8_t v[8]) {
    uint64_t r = 0ULL;
    for (uint32_t i = 0u; i < 8u; i++) r |= ((uint64_t)v[i]) << (8u * i);
    return r;
}

static __attribute__((noinline)) int df_build_astra_tree(
    uint32_t anchor_tok, uint32_t ndraft, uint32_t V_lm,
    const uint32_t *t16_ids, const float *t16_vals,
    const float *p_trans, const float *v_dp,
    q4_df2_astra_tree_t *out) {
    memset(out, 0, sizeof(*out));
    for (uint32_t i = 0u; i < 8u; i++) out->parent[i] = 0xFFu;
    out->n_nodes       = 1u;
    out->token_id[0]   = anchor_tok;
    out->parent[0]     = 0xFFu;
    out->depth[0]      = 0u;
    out->reach_prob[0] = 1.0f;
    out->edge_prob[0]  = 1.0f;

    uint32_t k_lim = 1u + ndraft;
    if (k_lim > 8u) k_lim = 8u;
    if (ndraft == 0u || k_lim <= 1u) return Q4_OK;

    const uint32_t K = Q4_DF_SEL_TOP_K;
    const uint32_t b_lim = 8u; /* Matches max_branch=8 in build_astra_tree */
    df_astra_cand_t front[64];
    uint8_t node_cand[8];
    memset(node_cand, 0, sizeof(node_cand));
    uint32_t n_front = 0u;
    uint32_t expand_u = 0u;
    int need_expand = 1;

    while (1) {
        if (need_expand) {
            const uint32_t slot = (uint32_t)out->depth[expand_u];
            if (slot < ndraft) {
                const uint32_t p_idx = (slot == 0u) ? 0u : (uint32_t)node_cand[expand_u];
                const float *pr      = p_trans + ((size_t)slot * K + p_idx) * K;
                const float *v_nxt   = v_dp    + (size_t)(slot + 1u) * K;
                float   ev[Q4_DF_SEL_TOP_K];
                uint8_t ord[Q4_DF_SEL_TOP_K];
                uint32_t nv = 0u;
                for (uint32_t j = 0u; j < K; j++) {
                    const uint32_t idx  = slot * K + j;
                    const uint32_t cand = t16_ids[idx];
                    if (cand >= V_lm || !isfinite(t16_vals[idx]) || t16_vals[idx] <= -FLT_MAX) {
                        ev[j] = -1.0f;
                        continue;
                    }
                    ev[j] = out->reach_prob[expand_u] * pr[j] * (1.0f + v_nxt[j]);
                    ord[nv++] = (uint8_t)j;
                }
                if (nv > 0u) {
                    /* Stable descending sort by Bellman continuation EV (tie-break: pr[j], smaller j) */
                    for (uint32_t i = 1u; i < nv; i++) {
                        const uint8_t key = ord[i];
                        uint32_t pos = i;
                        while (pos > 0u &&
                               (ev[ord[pos - 1u]] < ev[key] ||
                                (ev[ord[pos - 1u]] == ev[key] && pr[ord[pos - 1u]] < pr[key]))) {
                            ord[pos] = ord[pos - 1u];
                            pos--;
                        }
                        ord[pos] = key;
                    }

                    uint32_t seen[8];
                    uint32_t n_seen = 0u;
                    const uint32_t lim = (nv < b_lim) ? nv : b_lim;
                    for (uint32_t oi = 0u; oi < lim && n_front < 64u; oi++) {
                        const uint32_t j   = (uint32_t)ord[oi];
                        const uint32_t tok = t16_ids[slot * K + j];
                        int dup = 0;
                        for (uint32_t si = 0u; si < n_seen; si++) {
                            if (seen[si] == tok) { dup = 1; break; }
                        }
                        if (dup) continue;
                        if (n_seen < 8u) seen[n_seen++] = tok;
                        df_astra_cand_t *fc = &front[n_front++];
                        fc->ev_score   = ev[j];
                        fc->edge_prob  = pr[j];
                        fc->reach_prob = out->reach_prob[expand_u] * pr[j];
                        fc->token_id   = tok;
                        fc->depth      = (uint8_t)(slot + 1u);
                        fc->parent_id  = (uint8_t)expand_u;
                        fc->cand_rank  = (uint8_t)j;
                        fc->used       = 0u;
                    }
                }
            }
            need_expand = 0;
        }

        if (out->n_nodes >= k_lim) break;

        /* Continuation-weighted best-first pop: key = (-ev_score, -reach_prob, depth, parent_id, cand_rank) */
        int best_i = -1;
        for (uint32_t fi = 0u; fi < n_front; fi++) {
            if (front[fi].used) continue;
            if (best_i < 0) {
                best_i = (int)fi;
            } else {
                const df_astra_cand_t *a = &front[fi];
                const df_astra_cand_t *b = &front[best_i];
                int better = 0;
                if (a->ev_score > b->ev_score) {
                    better = 1;
                } else if (a->ev_score == b->ev_score) {
                    if (a->reach_prob > b->reach_prob) {
                        better = 1;
                    } else if (a->reach_prob == b->reach_prob) {
                        if (a->depth < b->depth) better = 1;
                        else if (a->depth == b->depth) {
                            if (a->parent_id < b->parent_id) better = 1;
                            else if (a->parent_id == b->parent_id && a->cand_rank < b->cand_rank) better = 1;
                        }
                    }
                }
                if (better) best_i = (int)fi;
            }
        }
        if (best_i < 0) break;

        df_astra_cand_t *pick = &front[best_i];
        pick->used = 1u;
        const uint32_t nid = out->n_nodes++;
        out->token_id[nid]   = pick->token_id;
        out->parent[nid]     = pick->parent_id;
        out->depth[nid]      = pick->depth;
        out->reach_prob[nid] = pick->reach_prob;
        out->edge_prob[nid]  = pick->edge_prob;
        node_cand[nid]       = pick->cand_rank;

        if (out->n_nodes < k_lim && (uint32_t)pick->depth < ndraft) {
            expand_u    = nid;
            need_expand = 1;
        }
    }
    return Q4_OK;
}

static void sp_write_astra_outputs(const q4_cmd_t *cmd, q4_cpl_t *cpl,
                                   const q4_df2_astra_tree_t *astra, uint32_t ndraft) {
    const uint32_t k_tree = (astra->n_nodes >= 1u && astra->n_nodes <= 8u) ? astra->n_nodes : 1u;
    const uint32_t n_out  = k_tree - 1u;

    if (cmd->out_tokens_vaddr != 0ULL) {
        uint32_t *dst = (uint32_t *)(uintptr_t)cmd->out_tokens_vaddr;
        for (uint32_t i = 0u; i < ndraft; i++) {
            dst[i] = (i < n_out) ? astra->token_id[i + 1u] : 0u;
        }
    }
    if (cmd->top16_vals_vaddr != 0ULL) {
        float *dst = (float *)(uintptr_t)cmd->top16_vals_vaddr;
        for (uint32_t i = 0u; i < ndraft; i++) {
            dst[i] = (i < n_out) ? astra->reach_prob[i + 1u] : 0.0f;
        }
    }
    if (cmd->aux_vaddr != 0ULL) {
        q4_io_ctrl_slab_t *ioc = (q4_io_ctrl_slab_t *)(uintptr_t)cmd->aux_vaddr;
        ioc->hdr.flags      |= Q4_IO_CTRL_FLAG_ASTRA_TREE;
        ioc->hdr.draft_n_out = k_tree;
        for (uint32_t i = 0u; i < 8u; i++) {
            if (i < k_tree) {
                ioc->hdr.tree_parent[i] = astra->parent[i];
                ioc->hdr.tree_depth[i]  = astra->depth[i];
                ioc->tokens_in[i]       = astra->token_id[i];
                ioc->draft_toks_top1[i] = astra->token_id[i];
                ioc->draft_toks_top2[i] = 0u;
                ioc->draft_p1_f16[i]    = q4_f32_to_f16_bits(astra->reach_prob[i]);
                ioc->draft_p2_f16[i]    = q4_f32_to_f16_bits(astra->edge_prob[i]);
            } else {
                ioc->hdr.tree_parent[i] = 0xFFu;
                ioc->hdr.tree_depth[i]  = 0u;
                ioc->tokens_in[i]       = 0u;
                ioc->draft_toks_top1[i] = 0u;
                ioc->draft_toks_top2[i] = 0u;
                ioc->draft_p1_f16[i]    = 0u;
                ioc->draft_p2_f16[i]    = 0u;
            }
        }
    }
    if (cpl) {
        cpl->n_out       = n_out;
        cpl->flags      |= Q4_CPL_FLAG_GREEDY_INLINE | Q4_CPL_FLAG_ASTRA_TREE;
        cpl->out_val[0]  = df_pack_u8x8(astra->parent);
        cpl->out_val[1]  = df_pack_u8x8(astra->depth);
        cpl->out_val[2]  = (uint64_t)k_tree;
        cpl->out_val[3]  = (n_out > 0u) ? (uint64_t)astra->token_id[n_out]
                                        : (uint64_t)astra->token_id[0];
        for (uint32_t i = 0u; i < 8u; i++) {
            if (i < n_out) {
                cpl->greedy_toks[i]     = astra->token_id[i + 1u];
                cpl->greedy_top1_f16[i] = q4_f32_to_f16_bits(astra->reach_prob[i + 1u]);
            } else {
                cpl->greedy_toks[i]     = 0u;
                cpl->greedy_top1_f16[i] = 0u;
            }
        }
    }
}

int q4_spec_dflash2_block_ref_ex2(q4_engine_ctx_t *ctx, const float *blk_embd,
                                  uint32_t anchor_pos, uint32_t anchor_tok,
                                  uint32_t ndraft, uint32_t step_flags,
                                  float *fn_out, uint32_t *draft_toks_out,
                                  float *draft_probs_out, q4_df2_top2_out_t *top2_out,
                                  q4_df2_astra_tree_t *astra_out,
                                  float *unary_logits_out) {
    if (!ctx || !ctx->ready || !ctx->df_hdr || !ctx->state->df_kv_ring_vaddr || !blk_embd) {
        return Q4_ERR_NOT_INIT;
    }
    const uint32_t B = Q4_DF_BLOCK_SIZE; /* 8 */
    if (ndraft == 0u) ndraft = Q4_DF_MAX_DRAFT;
    if (ndraft > Q4_DF_MAX_DRAFT) ndraft = Q4_DF_MAX_DRAFT;

    const float eps   = (ctx->df_hdr->rms_norm_eps > 0.0f) ? ctx->df_hdr->rms_norm_eps : 1e-6f;
    const float scale = (ctx->df_hdr->attn_scale > 0.0f) ? ctx->df_hdr->attn_scale : 0.08838834764831845f;
    const float omul  = (ctx->df_hdr->output_multiplier > 0.0f) ? ctx->df_hdr->output_multiplier : 1.0f;
    const int   p1    = (ctx->df_hdr->flags & Q4_DF_FLAG_NORM_PLUS_ONE) ? 1 : 0;
    const int   use_r = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const uint32_t n_layers = ctx->df_hdr->n_layers ? ctx->df_hdr->n_layers : Q4_DF_LAYERS;
    const uint32_t inter    = ctx->df_hdr->intermediate_size ? ctx->df_hdr->intermediate_size : Q4_DF_INTER_SIZE;
    const int64_t  win      = (int64_t)(ctx->df_hdr->sliding_window ? ctx->df_hdr->sliding_window : Q4_DF_SLIDING_WINDOW);
    const uint64_t ep_hi    = (uint64_t)ctx->state->df_epoch << 32;

    /* Arm 21b: Single reusable 128B-aligned arena in ctx->buf_df_arena (0 per-step malloc/free
     * AND shrinks q4_spec_dflash2_block_ref stack frame from 5,760 B -> < 600 B!). */
    const size_t n_b2k   = (size_t)B * 2048u;
    const size_t n_b512  = (size_t)B * 512u;
    const size_t n_b256  = (size_t)B * 256u;
    const size_t n_bint  = ((size_t)B * inter + 31u) & ~(size_t)31u;
    const size_t n_hp    = (size_t)Q4_DF_MAX_DRAFT * Q4_DF_SEL_RANK;
    const size_t tot_fl  = df_arena_floats(ctx);
    float *df_arena = df_ensure_arena(ctx, tot_fl);
    if (!df_arena) return Q4_ERR_INTERNAL;
    float    *H        = df_arena;
    float    *xn       = H        + n_b2k;
    float    *xc       = xn       + n_b2k;
    float    *q_blk    = xc       + n_b2k;
    float    *ao       = q_blk    + n_b2k;
    float    *o_proj   = ao       + n_b2k;
    float    *dyn      = o_proj   + n_b2k;
    float    *k_blk    = dyn      + n_b512;
    float    *v_blk    = k_blk    + n_b256;
    float    *mg       = v_blk    + n_b256;
    float    *mu       = mg       + n_bint;
    float    *base_w   = mu       + n_bint;
    float    *lnw      = base_w   + 8192u;
    float    *qnw      = lnw      + 2048u;
    float    *knw      = qnw      + 128u;
    uint32_t *t16_ids  = (uint32_t *)(knw + 128u);
    float    *t16_vals = (float *)(t16_ids + 128u);
    float    *hp       = t16_vals + 128u;
    float    *pred_row = hp       + n_hp;
    float    *succ_row = pred_row + 256u;
    float    *vp       = succ_row + 256u;
    float    *acc_ref  = vp       + 256u;

    if (H != blk_embd) {
        memmove(H, blk_embd, (size_t)B * 2048u * sizeof(float));
    }

    const uint32_t nw = q4_session_n_workers(ctx->sess);
    const int64_t s = (int64_t)anchor_pos;
    const int64_t j_lo = (s - (win - 1) > 0) ? (s - (win - 1)) : 0;

    /* Layer 0 input_layernorm (subsequent layers + final norm are fused into prior conv2_finish!) */
    if (n_layers > 0u) {
        q4_tensor_load_f32(df_lay(ctx, 0u, Q4_TID_DF_INPUT_LN), lnw, 2048u);
        if (!use_r && nw > 1u) {
            df_rmsnorm_job_t nj = { xn, H, lnw, B, 2048u, eps, p1, 0 };
            q4_pool_dispatch(ctx->sess, df_rmsnorm_worker, &nj);
        } else {
            for (uint32_t b = 0u; b < B; b++) {
                q4_rms_norm_f32(xn + (size_t)b * 2048u, H + (size_t)b * 2048u, lnw, 2048u, eps, p1, use_r);
            }
        }
    }

    for (uint32_t l = 0u; l < n_layers; l++) {
        /* 2. attention_conv prepare */
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_ATTN_CONV_PROJ), xn, B, 0u, 512u, step_flags, dyn, 512u);
        q4_tensor_load_f32(df_lay(ctx, l, Q4_TID_DF_ATTN_CONV_BASE), base_w, 8192u);
#ifdef __hexagon__
        if (!use_r) {
            df_conv2_job_t cj = { xn, dyn, base_w, NULL, xc, 0u, B };
            if (nw > 1u) {
                q4_pool_dispatch(ctx->sess, df_conv2_worker, &cj);
            } else {
                df_conv2_worker(&cj, 0u, 1u);
            }
        } else
#endif
        {
            df_conv2(xn, dyn, 0u, base_w, NULL, xc, B);
        }

        /* 3. Q, K, V projections (shared FWHT-64 + single Q8_G64 quant across Q+K+V!) + QK norm + full RoPE-128 */
        const q4_tensor_view_t *w_q = df_lay(ctx, l, Q4_TID_DF_Q_PROJ);
        const q4_tensor_view_t *w_k = df_lay(ctx, l, Q4_TID_DF_K_PROJ);
        const q4_tensor_view_t *w_v = df_lay(ctx, l, Q4_TID_DF_V_PROJ);
#ifdef __hexagon__
        if (!use_r && !ctx->dma_busy_moe && B <= ctx->act_q8_cap_k && ctx->act_q8_buf &&
            w_q->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
            w_k->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
            w_v->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
            w_q->k_cols == 2048u && w_k->k_cols == 2048u && w_v->k_cols == 2048u &&
            w_q->fwht_block_size == w_k->fwht_block_size &&
            w_q->fwht_block_size == w_v->fwht_block_size &&
            w_q->fwht_seed == w_k->fwht_seed && w_q->fwht_seed == w_v->fwht_seed &&
            (w_q->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) ==
                (w_k->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) &&
            (w_q->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) ==
                (w_v->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO))) {
            const int8_t *xq = NULL; const float *xd = NULL; const int32_t *xs = NULL;
            q4_prepare_act_t32_g64(ctx, w_q, xc, B, step_flags, &xq, &xd, &xs, 0);
            q4_linear_t32_prequant_f32(ctx, w_q, 0u, 2048u, xq, xd, xs, B, step_flags, q_blk, 2048u);
            q4_linear_t32_prequant_f32(ctx, w_k, 0u, 256u,  xq, xd, xs, B, step_flags, k_blk, 256u);
            q4_linear_t32_prequant_f32(ctx, w_v, 0u, 256u,  xq, xd, xs, B, step_flags, v_blk, 256u);
        } else
#endif
        {
            q4_linear_f32(ctx, w_q, xc, B, 0u, 2048u, step_flags, q_blk, 2048u);
            q4_linear_pair_shared_x(ctx,
                                    w_k, 256u, k_blk, 256u,
                                    w_v, 256u, v_blk, 256u,
                                    xc, B, step_flags);
        }
        q4_tensor_load_f32(df_lay(ctx, l, Q4_TID_DF_Q_NORM), qnw, 128u);
        q4_tensor_load_f32(df_lay(ctx, l, Q4_TID_DF_K_NORM), knw, 128u);

        if (!use_r && nw > 1u) {
            df_qk_norm_rope_job_t qrj = { ctx->df_inv_freq, q_blk, k_blk, qnw, knw, B, anchor_pos, eps, p1, 0 };
            q4_pool_dispatch(ctx->sess, df_qk_norm_rope_worker, &qrj);
        } else {
            df_qk_norm_rope_job_t qrj = { ctx->df_inv_freq, q_blk, k_blk, qnw, knw, B, anchor_pos, eps, p1, use_r };
            df_qk_norm_rope_worker(&qrj, 0u, 1u);
        }

        /* 4. Sliding-window context + bidirectional 8-row block attention (online softmax) */
#ifdef __hexagon__
        if (!use_r && ctx->worker_dq) {
            df_swa_job_t swj;
            swj.ctx   = ctx;
            swj.layer = l;
            swj.B     = B;
            swj.s     = s;
            swj.j_lo  = j_lo;
            swj.win   = win;
            swj.ep_hi = ep_hi;
            swj.scale = scale;
            swj.q_blk = q_blk;
            swj.k_blk = k_blk;
            swj.v_blk = v_blk;
            swj.ao    = ao;
            q4_submk_barrier_init(&swj.bar);
            q4_pool_dispatch(ctx->sess, df_swa_gqa8_worker, &swj);
        } else
#endif
        for (uint32_t b = 0u; b < B; b++) {
            int64_t min_j = s + (int64_t)b - win + 1; /* strictly j > s + b - 2048 */
            if (min_j < j_lo) min_j = j_lo;
            for (uint32_t h = 0u; h < Q4_DF_HEADS_Q; h++) {
                uint32_t kh = h >> 3;
                const float *qh = q_blk + (size_t)b * 2048u + h * 128u;
                float m_max = -FLT_MAX, l_sum = 0.0f;
                memset(acc_ref, 0, 128u * sizeof(float));

                /* Valid context keys j in [min_j .. s-1] */
                for (int64_t j = min_j; j < s; j++) {
                    uint32_t slot = (uint32_t)((uint64_t)j % Q4_DF_RING_SIZE);
                    if (ctx->df_ring_tags[slot] != (ep_hi | (uint64_t)j)) continue;
                    const uint16_t *kp = df_ring_ptr(ctx->state, l, 0u, slot, kh);
                    const uint16_t *vp_kv = df_ring_ptr(ctx->state, l, 1u, slot, kh);
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < 128u; d++) dot += qh[d] * q4_f16_to_f32_bits(kp[d]);
                    float sc = dot * scale;
                    if (sc > m_max) {
                        float ep = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - sc);
                        l_sum = l_sum * ep + 1.0f;
                        for (uint32_t d = 0u; d < 128u; d++) {
                            acc_ref[d] = acc_ref[d] * ep + q4_f16_to_f32_bits(vp_kv[d]);
                        }
                        m_max = sc;
                    } else {
                        float p = expf(sc - m_max);
                        l_sum += p;
                        for (uint32_t d = 0u; d < 128u; d++) {
                            acc_ref[d] += p * q4_f16_to_f32_bits(vp_kv[d]);
                        }
                    }
                }
                /* All 8 block keys (bidirectional!) */
                for (uint32_t bk = 0u; bk < B; bk++) {
                    const float *kp = k_blk + (size_t)bk * 256u + kh * 128u;
                    const float *vp_kv = v_blk + (size_t)bk * 256u + kh * 128u;
                    float dot = 0.0f;
                    for (uint32_t d = 0u; d < 128u; d++) dot += qh[d] * kp[d];
                    float sc = dot * scale;
                    if (sc > m_max) {
                        float ep = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - sc);
                        l_sum = l_sum * ep + 1.0f;
                        for (uint32_t d = 0u; d < 128u; d++) acc_ref[d] = acc_ref[d] * ep + vp_kv[d];
                        m_max = sc;
                    } else {
                        float p = expf(sc - m_max);
                        l_sum += p;
                        for (uint32_t d = 0u; d < 128u; d++) acc_ref[d] += p * vp_kv[d];
                    }
                }
                float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                float *dst = ao + (size_t)b * 2048u + h * 128u;
                for (uint32_t d = 0u; d < 128u; d++) dst[d] = acc_ref[d] * inv_l;
            }
        }

        /* 5+6. Wave 1K/150 D2b: o_proj + FUSED (attention_conv finish + residual H + post_attention_layernorm -> xn)! */
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_O_PROJ), ao, B, 0u, 2048u, step_flags, o_proj, 2048u);
        q4_tensor_load_f32(df_lay(ctx, l, Q4_TID_DF_POST_ATTN_LN), lnw, 2048u);
        {
            df_conv2_rmsnorm_job_t fj = { o_proj, dyn, base_w + 4096u, H, xn, lnw, 256u, B, eps, p1, use_r };
            if (!use_r && nw > 1u) {
                q4_pool_dispatch(ctx->sess, df_conv2_rmsnorm_worker, &fj);
            } else {
                df_conv2_rmsnorm_worker(&fj, 0u, 1u);
            }
        }
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_MLP_CONV_PROJ), xn, B, 0u, 512u, step_flags, dyn, 512u);
        q4_tensor_load_f32(df_lay(ctx, l, Q4_TID_DF_MLP_CONV_BASE), base_w, 8192u);
#ifdef __hexagon__
        if (!use_r) {
            df_conv2_job_t cj = { xn, dyn, base_w, NULL, xc, 0u, B };
            if (nw > 1u) {
                q4_pool_dispatch(ctx->sess, df_conv2_worker, &cj);
            } else {
                df_conv2_worker(&cj, 0u, 1u);
            }
        } else
#endif
        {
            df_conv2(xn, dyn, 0u, base_w, NULL, xc, B);
        }

        /* 7. SwiGLU MLP (shared FWHT-64 + single Q8 quant across gate+up, 8T parallel SiLU!) + mlp_conv finish */
        q4_linear_pair_shared_x(ctx,
                                df_lay(ctx, l, Q4_TID_DF_GATE_PROJ), inter, mg, inter,
                                df_lay(ctx, l, Q4_TID_DF_UP_PROJ),   inter, mu, inter,
                                xc, B, step_flags);
#ifdef __hexagon__
        if (!use_r && nw > 1u) {
            df_silu_job_t sj = { mg, mu, B * inter };
            q4_pool_dispatch(ctx->sess, df_silu_mul_worker, &sj);
        } else if (!use_r && ((B * inter) & 31u) == 0u &&
                   ((uintptr_t)mg & 127u) == 0u && ((uintptr_t)mu & 127u) == 0u) {
            q4_hvx_silu_mul_f32_v81(mg, mu, B * inter);
        } else
#endif
        {
            for (size_t i = 0; i < (size_t)B * inter; i++) mg[i] = sp_silu(mg[i]) * mu[i];
        }
        q4_linear_f32(ctx, df_lay(ctx, l, Q4_TID_DF_DOWN_PROJ), mg, B, 0u, 2048u, step_flags, o_proj, 2048u);
        /* Wave 1K/150 D2b: FUSED (mlp_conv finish + residual H + next input_layernorm / final DF_NORM)! */
        {
            const int is_last_layer = (l + 1u == n_layers) ? 1 : 0;
            q4_tensor_load_f32(is_last_layer ? df_glob(ctx, Q4_TID_DF_NORM)
                                             : df_lay(ctx, l + 1u, Q4_TID_DF_INPUT_LN),
                               lnw, 2048u);
            df_conv2_rmsnorm_job_t fj = {
                o_proj, dyn, base_w + 4096u, H, is_last_layer ? H : xn,
                lnw, 256u, B, eps, p1, use_r
            };
            if (!use_r && nw > 1u) {
                q4_pool_dispatch(ctx->sess, df_conv2_rmsnorm_worker, &fj);
            } else {
                df_conv2_rmsnorm_worker(&fj, 0u, 1u);
            }
        }
    }
    if (n_layers == 0u) {
        q4_tensor_load_f32(df_glob(ctx, Q4_TID_DF_NORM), lnw, 2048u);
        for (uint32_t b = 0u; b < B; b++) {
            q4_rms_norm_f32(H + (size_t)b * 2048u, H + (size_t)b * 2048u, lnw, 2048u, eps, p1, use_r);
        }
    }
    if (fn_out) memcpy(fn_out, H, (size_t)B * 2048u * sizeof(float));
    q4_dbg_emit(ctx, Q4_DBG_DFLASH2_HIDDEN, Q4_LAYER_GLOBAL, "dflash2_hidden",
                H, (size_t)B * 2048u * sizeof(float));

    /* Post-lm_head top-16 + rank-256 CandidateSelector sequential Markov walk.
     * Arm 21b (qwenling LmMode::Q1) + Arm 22a (Strata Df2VocabBand [0,131072) U [248044,V)):
     * auto-enable 1-bit shortlist + banded W1 scan (-47.1% W1 DDR) with 100% automatic
     * full-vocab fallback whenever any mid-band token [131072, 248044) is seen! */
    int rc = Q4_OK;
    q4_df2_observe_tok(ctx, anchor_tok);
    if (draft_toks_out || astra_out || unary_logits_out) {
        const float *fn_draft = H + 2048u; /* rows 1..ndraft */
        uint32_t lm_flags = step_flags;
        if (!unary_logits_out && !use_r &&
            (ctx->global_t[Q4_TID_LM_HEAD_2BIT].data != NULL ||
             ctx->global_t[Q4_TID_LM_HEAD_1BIT].data != NULL)) {
            lm_flags |= Q4_STEP_FLAG_LM_HEAD_SHORTLIST;
        }
        /* Wave 3A (P3): Draft-only top_m=128 (use_vband=1: vband+top128, use_vband=2: full-vocab+top128).
         * Target model verification calls q4_engine_lm_head (use_df2_vband=0) and ALWAYS keeps full 512/1024/248K! */
        const int use_vband = (!unary_logits_out && !use_r)
                            ? (ctx->df2_mid_vocab_seen ? 2 : 1)
                            : 0;
        rc = q4_engine_lm_head_ex(ctx, fn_draft, ndraft, lm_flags,
                                  unary_logits_out, NULL, t16_ids, t16_vals, NULL, use_vband);
        const uint32_t V_lm = ctx->global_t[Q4_TID_OUTPUT_LM_HEAD].n_rows;
        if (rc == Q4_OK && omul != 1.0f) {
            for (uint32_t i = 0u; i < ndraft * Q4_DF_SEL_TOP_K; i++) {
                if (t16_ids[i] < V_lm && isfinite(t16_vals[i])) t16_vals[i] *= omul;
            }
            if (unary_logits_out) {
                for (size_t i = 0; i < (size_t)ndraft * V_lm; i++) {
                    if (isfinite(unary_logits_out[i])) unary_logits_out[i] *= omul;
                }
            }
        }
        if (rc == Q4_OK && (draft_toks_out || astra_out)) {
            const q4_tensor_view_t *w_hp = df_glob(ctx, Q4_TID_DF_SEL_HIDDEN_PROJ);
            const q4_tensor_view_t *cb_p = df_glob(ctx, Q4_TID_DF_SEL_PRED_CB);
            const q4_tensor_view_t *cb_s = df_glob(ctx, Q4_TID_DF_SEL_SUCC_CB);
            const int has_cb = (w_hp->data && ((cb_p->data && cb_s->data) || ctx->host_row_fn)) ? 1 : 0;
            float *succ_all = NULL;
            if (has_cb) {
                q4_linear_f32(ctx, w_hp, fn_draft, ndraft, 0u, Q4_DF_SEL_RANK,
                              step_flags, hp, Q4_DF_SEL_RANK);
                /* Wave 3A (P3) + D4a: Pre-dequant all ndraft*16 <= 112 SUCC_CB rows into dead
                 * xn+xc region of df_arena (32,768 floats >= 28,672 needed, 128B aligned, 0 aliasing!). */
                const uint32_t n_succ = ndraft * Q4_DF_SEL_TOP_K;
                if (cb_s->data && (size_t)n_succ * Q4_DF_SEL_RANK <= 2u * n_b2k) {
                    df_sel_succ_job_t sj = { cb_s, t16_ids, xn, n_succ, Q4_OK };
                    if (!use_r && nw > 1u) {
                        q4_pool_dispatch(ctx->sess, df_sel_succ_worker, &sj);
                    } else {
                        df_sel_succ_worker(&sj, 0u, 1u);
                    }
                    if (sj.err != Q4_OK) {
                        rc = sj.err;
                    } else {
                        succ_all = xn;
                    }
                }
            }
            /* Wave 1K/150 D4a (CHONK_DFLASH2_BELLMAN): Place P[7][16][16] (1,792f) + V[8][16] (128f)
             * inside dead q_blk region of df_arena (16,384f, disjoint from xn+xc succ_all -> 0 B RAM/stack!). */
            float *p_trans = q_blk;
            float *v_dp    = q_blk + (size_t)Q4_DF_MAX_DRAFT * Q4_DF_SEL_TOP_K * Q4_DF_SEL_TOP_K;
            if (rc == Q4_OK && (astra_out != NULL || has_cb)) {
                rc = df_bellman_build_tables(ctx, anchor_tok, ndraft, V_lm, has_cb, use_r, nw,
                                             t16_ids, t16_vals, hp, succ_all,
                                             pred_row, succ_row, vp, p_trans, v_dp);
            }
            if (rc == Q4_OK && astra_out != NULL) {
                rc = df_build_astra_tree(anchor_tok, ndraft, V_lm,
                                         t16_ids, t16_vals, p_trans, v_dp, astra_out);
                if (rc == Q4_OK) {
                    const uint32_t n_out = (astra_out->n_nodes > 0u) ? (astra_out->n_nodes - 1u) : 0u;
                    if (draft_toks_out) {
                        for (uint32_t i = 0u; i < ndraft; i++) {
                            draft_toks_out[i] = (i < n_out) ? astra_out->token_id[i + 1u] : 0u;
                        }
                    }
                    if (draft_probs_out) {
                        for (uint32_t i = 0u; i < ndraft; i++) {
                            draft_probs_out[i] = (i < n_out) ? astra_out->reach_prob[i + 1u] : 0.0f;
                        }
                    }
                    if (q4_df2_should_observe(ctx)) {
                        for (uint32_t i = 0u; i < n_out; i++) {
                            q4_df2_observe_tok(ctx, astra_out->token_id[i + 1u]);
                            if (!q4_df2_should_observe(ctx)) break;
                        }
                    }
                }
            } else if (rc == Q4_OK && draft_toks_out && has_cb) {
                const uint32_t K = Q4_DF_SEL_TOP_K;
                uint32_t p_idx = 0u;
                int prev_fallback_zero = 0;
                for (uint32_t i = 0u; rc == Q4_OK && i < ndraft; i++) {
                    float fb_row[Q4_DF_SEL_TOP_K];
                    const float *p_row;
                    if (prev_fallback_zero) {
                        memset(fb_row, 0, sizeof(fb_row));
                        rc = df_bellman_row_prob(ctx, i, 0u, V_lm, 1, use_r,
                                                 t16_ids, t16_vals, hp, succ_all,
                                                 pred_row, succ_row, vp, fb_row);
                        if (rc != Q4_OK) break;
                        p_row = fb_row;
                    } else {
                        p_row = p_trans + ((size_t)i * K + p_idx) * K;
                    }
                    const float *v_nxt = v_dp + (size_t)(i + 1u) * K;
                    float best_ev = -1.0f;
                    float best_p  = -1.0f;
                    uint32_t best_j = 0u;
                    int has_valid = 0;
                    for (uint32_t j = 0u; j < K; j++) {
                        const uint32_t idx  = i * K + j;
                        const uint32_t cand = t16_ids[idx];
                        if (cand >= V_lm || !isfinite(t16_vals[idx]) || t16_vals[idx] <= -FLT_MAX) {
                            continue;
                        }
                        const float pj = p_row[j];
                        const float ev = pj * (1.0f + v_nxt[j]);
                        if (!has_valid || ev > best_ev || (ev == best_ev && pj > best_p)) {
                            best_ev = ev;
                            best_p  = pj;
                            best_j  = j;
                            has_valid = 1;
                        }
                    }
                    if (!has_valid) {
                        /* All-zero grammar mask fail-safe: never emit 0xFFFFFFFFu or OOB token ID. */
                        draft_toks_out[i] = 0u;
                        if (draft_probs_out) draft_probs_out[i] = 0.0f;
                        if (top2_out) { top2_out->tok2[i] = 0u; top2_out->p2[i] = 0.0f; }
                        prev_fallback_zero = 1;
                        continue;
                    }
                    prev_fallback_zero = 0;
                    uint32_t sec_j = best_j;
                    float sec_ev = -1.0f;
                    float sec_p  = -1.0f;
                    int has_sec = 0;
                    if (top2_out) {
                        for (uint32_t j = 0u; j < K; j++) {
                            const uint32_t idx = i * K + j;
                            if (j != best_j && t16_ids[idx] < V_lm && isfinite(t16_vals[idx]) &&
                                t16_vals[idx] > -FLT_MAX) {
                                const float pj = p_row[j];
                                const float ev = pj * (1.0f + v_nxt[j]);
                                if (!has_sec || ev > sec_ev || (ev == sec_ev && pj > sec_p)) {
                                    sec_ev = ev;
                                    sec_p  = pj;
                                    sec_j  = j;
                                    has_sec = 1;
                                }
                            }
                        }
                    }
                    draft_toks_out[i] = t16_ids[i * K + best_j];
                    if (draft_probs_out) draft_probs_out[i] = p_row[best_j];
                    if (top2_out) {
                        top2_out->tok2[i] = has_sec ? t16_ids[i * K + sec_j] : draft_toks_out[i];
                        top2_out->p2[i]   = has_sec ? p_row[sec_j] : 0.0f;
                    }
                    p_idx = best_j;
                }
            } else if (rc == Q4_OK && draft_toks_out) {
                /* Fallback if codebooks absent: pure unary argmax */
                for (uint32_t i = 0u; i < ndraft; i++) {
                    const uint32_t id0 = t16_ids[i * Q4_DF_SEL_TOP_K];
                    if (id0 >= V_lm) {
                        draft_toks_out[i] = 0u;
                        if (draft_probs_out) draft_probs_out[i] = 0.0f;
                        if (top2_out) { top2_out->tok2[i] = 0u; top2_out->p2[i] = 0.0f; }
                        continue;
                    }
                    draft_toks_out[i] = id0;
                    if (draft_probs_out) draft_probs_out[i] = 1.0f;
                    if (top2_out) {
                        const uint32_t id1 = t16_ids[i * Q4_DF_SEL_TOP_K + 1u];
                        const float v0 = t16_vals[i * Q4_DF_SEL_TOP_K];
                        const float v1 = t16_vals[i * Q4_DF_SEL_TOP_K + 1u];
                        float z  = 0.0f;
                        for (uint32_t j = 0u; j < Q4_DF_SEL_TOP_K; j++) {
                            if (t16_ids[i * Q4_DF_SEL_TOP_K + j] < V_lm &&
                                isfinite(t16_vals[i * Q4_DF_SEL_TOP_K + j]) &&
                                t16_vals[i * Q4_DF_SEL_TOP_K + j] > -FLT_MAX) {
                                z += expf(t16_vals[i * Q4_DF_SEL_TOP_K + j] - v0);
                            }
                        }
                        if (id1 < V_lm && isfinite(v1) && v1 > -FLT_MAX) {
                            top2_out->tok2[i] = id1;
                            top2_out->p2[i]   = (z > 0.0f) ? (expf(v1 - v0) / z) : 0.0f;
                        } else {
                            top2_out->tok2[i] = id0;
                            top2_out->p2[i]   = 0.0f;
                        }
                    }
                }
            }
            if (rc == Q4_OK && !astra_out && draft_toks_out && q4_df2_should_observe(ctx)) {
                for (uint32_t i = 0u; i < ndraft; i++) {
                    q4_df2_observe_tok(ctx, draft_toks_out[i]);
                    if (!q4_df2_should_observe(ctx)) break;
                }
            }
        }
    }

    return rc;
}

int q4_spec_dflash2_block_ref_ex(q4_engine_ctx_t *ctx, const float *blk_embd,
                                 uint32_t anchor_pos, uint32_t anchor_tok,
                                 uint32_t ndraft, uint32_t step_flags,
                                 float *fn_out, uint32_t *draft_toks_out,
                                 float *draft_probs_out, q4_df2_top2_out_t *top2_out,
                                 float *unary_logits_out) {
    return q4_spec_dflash2_block_ref_ex2(ctx, blk_embd, anchor_pos, anchor_tok,
                                         ndraft, step_flags, fn_out, draft_toks_out,
                                         draft_probs_out, top2_out, NULL, unary_logits_out);
}

int q4_spec_dflash2_block_ref(q4_engine_ctx_t *ctx, const float *blk_embd,
                              uint32_t anchor_pos, uint32_t anchor_tok,
                              uint32_t ndraft, uint32_t step_flags,
                              float *fn_out, uint32_t *draft_toks_out,
                              float *draft_probs_out, float *unary_logits_out) {
    return q4_spec_dflash2_block_ref_ex(ctx, blk_embd, anchor_pos, anchor_tok,
                                        ndraft, step_flags, fn_out, draft_toks_out,
                                        draft_probs_out, NULL, unary_logits_out);
}

int q4_spec_dflash2_context(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd) return Q4_ERR_NOT_INIT;
    uint64_t c0 = q4_read_pcycles();
    const uint32_t K = cmd->batch_k;
    if (K == 0u || K > Q4_MAX_BATCH_K) return Q4_ERR_INVALID_ARG;
    const float *taps = cmd->aux_vaddr
                      ? (const float *)(uintptr_t)cmd->aux_vaddr
                      : (const float *)(uintptr_t)ctx->state->df_taps_vaddr;
    if (!taps) return Q4_ERR_INVALID_ARG;
    uint32_t positions[Q4_MAX_BATCH_K];
    for (uint32_t i = 0u; i < K; i++) positions[i] = cmd->pos_start + i;
    int rc = q4_spec_dflash2_ingest_ref(ctx, taps, positions, K, cmd->flags);
    if (cpl) cpl->prof.dflash2_pcycles += q4_read_pcycles() - c0;
    return rc;
}

static int sp_ensure_mask_embd(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd);

int q4_spec_dflash2_draft(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !cmd) return Q4_ERR_NOT_INIT;
    uint64_t c0 = q4_read_pcycles();
    uint32_t ndraft = cmd->draft_steps ? cmd->draft_steps : Q4_DF_MAX_DRAFT;
    if (ndraft > Q4_DF_MAX_DRAFT) ndraft = Q4_DF_MAX_DRAFT;

    const size_t n_b2k   = (size_t)Q4_DF_BLOCK_SIZE * Q4_HIDDEN_SIZE;
    const size_t need_fl = df_arena_floats(ctx);
    float *arena = df_ensure_arena(ctx, need_fl);
    if (!arena) return Q4_ERR_INTERNAL;
    float *blk_embd = arena + (need_fl - n_b2k);
    const size_t blk_bytes = n_b2k * sizeof(float);
    const int gpu_lm     = ((cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) != 0u);
    const int want_astra = (!gpu_lm && ((cmd->arg[7] & Q4_DF2_ARG7_ASTRA_TREE_K8) != 0ULL));
    const int want_top2  = (!gpu_lm && !want_astra && (cmd->flags & Q4_STEP_FLAG_TOP16_LOGITS) &&
                            cmd->aux_vaddr != 0ULL);
    const int single_row = (want_top2 || (want_astra && cmd->arg[1] != 0ULL));

    if (single_row) {
        /* Wave-14C-2 / EG-B3 standalone draft via 128 KiB Q4_RGN_IO_CTRL (1 anchor row + mask row). */
        if ((cmd->flags & (Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE)) &&
            cmd->embd_in_vaddr != 0ULL) {
            if ((cmd->arg[7] & 1ULL) != 0ULL) {
                const uint16_t *src = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
                for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; d++) {
                    blk_embd[d] = q4_bf16_to_f32_bits(src[d]);
                }
            } else {
                memcpy(blk_embd, (const void *)(uintptr_t)cmd->embd_in_vaddr,
                       (size_t)Q4_HIDDEN_SIZE * sizeof(float));
            }
        } else {
            int rc_a = sp_load_embd_row(ctx, cmd->anchor_token_id, blk_embd);
            if (rc_a != Q4_OK) return rc_a;
        }
        int rc_m = sp_ensure_mask_embd(ctx, cmd);
        if (rc_m != Q4_OK) return rc_m;
        for (uint32_t b = 1u; b < Q4_DF_BLOCK_SIZE; b++) {
            memcpy(blk_embd + (size_t)b * Q4_HIDDEN_SIZE,
                   ctx->df_mask_embd_f32, (size_t)Q4_HIDDEN_SIZE * sizeof(float));
        }
    } else if ((cmd->flags & (Q4_STEP_FLAG_HAS_EMBD_IN | Q4_STEP_FLAG_EMBD_OVERRIDE)) && cmd->embd_in_vaddr) {
        if ((cmd->arg[7] & 1ULL) != 0ULL) {
            const uint16_t *src = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
            for (size_t i = 0; i < Q4_DF_BLOCK_SIZE * Q4_HIDDEN_SIZE; i++) {
                blk_embd[i] = q4_bf16_to_f32_bits(src[i]);
            }
        } else {
            memcpy(blk_embd, (const void *)(uintptr_t)cmd->embd_in_vaddr, blk_bytes);
        }
    } else {
        uint32_t mask_id = (ctx->df_hdr && ctx->df_hdr->mask_token_id)
                         ? ctx->df_hdr->mask_token_id : Q4_TOK_DFLASH_MASK;
        int rc = sp_load_embd_row(ctx, cmd->anchor_token_id, blk_embd);
        if (rc != Q4_OK) return rc;
        rc = sp_load_embd_row(ctx, mask_id, blk_embd + Q4_HIDDEN_SIZE);
        if (rc != Q4_OK) return rc;
        for (uint32_t b = 2u; b < Q4_DF_BLOCK_SIZE; b++) {
            memcpy(blk_embd + (size_t)b * Q4_HIDDEN_SIZE,
                   blk_embd + Q4_HIDDEN_SIZE, Q4_HIDDEN_SIZE * sizeof(float));
        }
    }

    float    *fn_out   = cmd->hidden_out_vaddr ? (float *)(uintptr_t)cmd->hidden_out_vaddr : NULL;
    float    *logits   = gpu_lm ? NULL
                       : (cmd->logits_out_vaddr ? (float *)(uintptr_t)cmd->logits_out_vaddr : NULL);
    uint32_t  draft_toks[Q4_DF_MAX_DRAFT];
    float     draft_p1[Q4_DF_MAX_DRAFT];
    q4_df2_top2_out_t   top2;
    q4_df2_astra_tree_t astra;
    memset(draft_toks, 0, sizeof(draft_toks));
    memset(draft_p1, 0, sizeof(draft_p1));
    memset(&top2, 0, sizeof(top2));
    memset(&astra, 0, sizeof(astra));

    uint32_t *tok_dst = gpu_lm ? NULL
                      : ((want_top2 || want_astra) ? draft_toks
                                                   : (cmd->out_tokens_vaddr ? (uint32_t *)(uintptr_t)cmd->out_tokens_vaddr : NULL));
    float    *p1_dst  = gpu_lm ? NULL
                      : ((want_top2 || want_astra) ? draft_p1
                                                   : (cmd->top16_vals_vaddr ? (float *)(uintptr_t)cmd->top16_vals_vaddr : NULL));

    const uint64_t *prev_gmask = ctx->active_grammar_mask;
    const uint8_t   prev_gpos0 = ctx->active_grammar_mask_pos0_only;
    ctx->active_grammar_mask = (!gpu_lm && cmd->grammar_mask_vaddr != 0ULL)
                             ? (const uint64_t *)(uintptr_t)cmd->grammar_mask_vaddr : NULL;
    ctx->active_grammar_mask_pos0_only = ((cmd->arg[7] & Q4_DF2_ARG7_GMASK_POS0_ONLY) != 0ULL) ? 1u : 0u;
    int rc = q4_spec_dflash2_block_ref_ex2(ctx, blk_embd, cmd->pos_start, cmd->anchor_token_id,
                                           ndraft, cmd->flags, fn_out, tok_dst, p1_dst,
                                           want_top2 ? &top2 : NULL,
                                           want_astra ? &astra : NULL, logits);
    ctx->active_grammar_mask           = prev_gmask;
    ctx->active_grammar_mask_pos0_only = prev_gpos0;
    if (rc != Q4_OK) return rc;

    if (want_astra) {
        sp_write_astra_outputs(cmd, cpl, &astra, ndraft);
        if (cpl) cpl->prof.dflash2_pcycles += q4_read_pcycles() - c0;
        return Q4_OK;
    }

    if (want_top2) {
        if (cmd->out_tokens_vaddr != 0ULL) {
            memcpy((void *)(uintptr_t)cmd->out_tokens_vaddr, draft_toks,
                   (size_t)ndraft * sizeof(uint32_t));
        }
        if (cmd->top16_vals_vaddr != 0ULL) {
            memcpy((void *)(uintptr_t)cmd->top16_vals_vaddr, draft_p1,
                   (size_t)ndraft * sizeof(float));
        }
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
    if (cpl) {
        cpl->n_out = ndraft;
        if (want_top2) {
            cpl->flags     |= Q4_CPL_FLAG_GREEDY_INLINE | Q4_CPL_FLAG_DRAFT_TOP2;
            cpl->out_val[3] = draft_toks[ndraft - 1u];
            for (uint32_t i = 0u; i < ndraft; i++) {
                cpl->greedy_toks[i]     = draft_toks[i];
                cpl->greedy_top1_f16[i] = q4_f32_to_f16_bits(draft_p1[i]);
            }
        }
        cpl->prof.dflash2_pcycles += q4_read_pcycles() - c0;
    }
    return Q4_OK;
}

static inline int sp_abort_requested(const q4_engine_ctx_t *ctx) {
    if (!ctx) return 0;
#ifndef __hexagon__
    if (__atomic_load_n(&ctx->host_abort_req, __ATOMIC_ACQUIRE)) return 1;
#endif
    return q4_session_abort_requested(ctx->sess);
}

static int sp_ensure_mask_embd(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd) {
    if (!ctx->df_mask_embd_f32) {
        ctx->df_mask_embd_f32 = (float *)sp_alloc128((size_t)Q4_HIDDEN_SIZE * sizeof(float));
        if (!ctx->df_mask_embd_f32) return Q4_ERR_INTERNAL;
        ctx->df_mask_embd_valid = 0u;
    }
    const int is_bf16 = ((cmd->arg[7] & 1ULL) != 0ULL);
    if (cmd->arg[1] != 0ULL) {
        const uint8_t want_mode = is_bf16 ? 2u : 1u;
        if (ctx->df_mask_embd_valid != want_mode || ctx->df_mask_embd_va != cmd->arg[1]) {
            if (is_bf16) {
                const uint16_t *src = (const uint16_t *)(uintptr_t)cmd->arg[1];
                for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; d++) {
                    ctx->df_mask_embd_f32[d] = q4_bf16_to_f32_bits(src[d]);
                }
            } else {
                memcpy(ctx->df_mask_embd_f32, (const void *)(uintptr_t)cmd->arg[1],
                       (size_t)Q4_HIDDEN_SIZE * sizeof(float));
            }
            ctx->df_mask_embd_va    = cmd->arg[1];
            ctx->df_mask_embd_valid = want_mode;
        }
        return Q4_OK;
    }
    if (ctx->df_mask_embd_valid != 0u) {
        if (ctx->df_mask_embd_valid != 3u) return Q4_OK;
        uint32_t mask_id = (ctx->df_hdr && ctx->df_hdr->mask_token_id)
                         ? ctx->df_hdr->mask_token_id : Q4_TOK_DFLASH_MASK;
        if (ctx->df_mask_embd_id == mask_id) return Q4_OK;
    }
    uint32_t mask_id = (ctx->df_hdr && ctx->df_hdr->mask_token_id)
                     ? ctx->df_hdr->mask_token_id : Q4_TOK_DFLASH_MASK;
    int rc = sp_load_embd_row(ctx, mask_id, ctx->df_mask_embd_f32);
    if (rc != Q4_OK) return rc;
    ctx->df_mask_embd_va    = 0ULL;
    ctx->df_mask_embd_id    = mask_id;
    ctx->df_mask_embd_valid = 3u;
    return Q4_OK;
}

/* Wave-15A-2 + Wave-14C-2: Fused COMMIT_STATE (+ optional tree compaction) + DFLASH2_CONTEXT + DFLASH2_DRAFT (1 FastRPC RTT!). */
int q4_engine_spec_commit_and_draft(q4_engine_ctx_t *ctx, const q4_cmd_t *cmd, q4_cpl_t *cpl) {
    if (!ctx || !ctx->ready || !ctx->state || !cmd) return Q4_ERR_NOT_INIT;
    if (!ctx->df_hdr || !ctx->state->df_kv_ring_vaddr) return Q4_ERR_NOT_INIT;
    if (cmd->n_keep > Q4_MAX_BATCH_K || cmd->draft_steps > Q4_DF_MAX_DRAFT) {
        return Q4_ERR_INVALID_ARG;
    }
    if (!ctx->shadow.active || cmd->n_keep > ctx->shadow.batch_k) {
        return Q4_ERR_INVALID_ARG;
    }
    if (cmd->n_keep > 0u && ctx->state->df_taps_vaddr == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }

    const int is_tree = (cmd->flags & Q4_STEP_FLAG_TREE_VERIFY) ? 1 : 0;
    uint8_t win_path[8];
    memset(win_path, 0, sizeof(win_path));
    if (is_tree) {
        int wrc = q4_tree_validate_win_path(ctx, cmd->n_keep, cmd->arg[0], win_path);
        if (wrc != Q4_OK) return wrc;
    }
    const uint8_t had_cap_taps = ctx->shadow.captured_taps;

    const uint64_t c0 = q4_read_pcycles();

    /* 1. Commit verified tokens (+ in-place QSA KV / taps compaction if tree; fail-closed!). */
    int rc = q4_engine_commit_state_ex(ctx, cmd->n_keep, is_tree ? win_path : NULL);
    if (rc != Q4_OK) return rc;

    /* 2. DFlash2 context ingest for [pos_start .. pos_start + n_keep - 1]. */
    if (cmd->n_keep > 0u) {
        float *taps_mut = (float *)(uintptr_t)ctx->state->df_taps_vaddr;
        if (is_tree && !had_cap_taps) {
            /* Defensive compaction if caller populated df_taps externally without CAPTURE_TAPS. */
            for (uint32_t i = 0u; i < cmd->n_keep; i++) {
                const uint32_t src = (uint32_t)win_path[i];
                if (src != i) {
                    memcpy(taps_mut + (size_t)i * 10240u,
                           taps_mut + (size_t)src * 10240u,
                           10240u * sizeof(float));
                }
            }
        }
        uint32_t positions[Q4_MAX_BATCH_K];
        for (uint32_t i = 0u; i < cmd->n_keep; i++) {
            positions[i] = cmd->pos_start + i;
        }
        rc = q4_spec_dflash2_ingest_ref(ctx, taps_mut, positions, cmd->n_keep, cmd->flags);
        if (rc != Q4_OK) return rc;
    }

    /* 3. Graceful mid-op abort check or commit+ingest-only request (draft_steps == 0). */
    if (cmd->draft_steps == 0u || sp_abort_requested(ctx)) {
        if (cpl) {
            cpl->n_out          = 0u;
            cpl->out_seq_len    = ctx->state->seq_len;
            cpl->out_mtp_seq_len = ctx->state->mtp_seq_len;
            cpl->out_df_ctx_len = ctx->state->df_ctx_len;
            cpl->prof.dflash2_pcycles += q4_read_pcycles() - c0;
        }
        return Q4_OK;
    }

    /* 4. DFlash2 parallel block draft at draft_pos = pos_start + n_keep. */
    const uint32_t ndraft    = cmd->draft_steps;
    const uint32_t draft_pos = cmd->pos_start + cmd->n_keep;
    const size_t   n_b2k     = (size_t)Q4_DF_BLOCK_SIZE * Q4_HIDDEN_SIZE;
    const size_t   need_fl   = df_arena_floats(ctx);
    float *arena = df_ensure_arena(ctx, need_fl);
    if (!arena) return Q4_ERR_INTERNAL;
    float *blk_embd = arena + (need_fl - n_b2k);

    if (cmd->embd_in_vaddr != 0ULL) {
        if ((cmd->arg[7] & 1ULL) != 0ULL) {
            const uint16_t *src = (const uint16_t *)(uintptr_t)cmd->embd_in_vaddr;
            for (uint32_t d = 0u; d < Q4_HIDDEN_SIZE; d++) {
                blk_embd[d] = q4_bf16_to_f32_bits(src[d]);
            }
        } else {
            memcpy(blk_embd, (const void *)(uintptr_t)cmd->embd_in_vaddr,
                   (size_t)Q4_HIDDEN_SIZE * sizeof(float));
        }
    } else {
        rc = sp_load_embd_row(ctx, cmd->anchor_token_id, blk_embd);
        if (rc != Q4_OK) return rc;
    }

    rc = sp_ensure_mask_embd(ctx, cmd);
    if (rc != Q4_OK) return rc;
    for (uint32_t b = 1u; b < Q4_DF_BLOCK_SIZE; b++) {
        memcpy(blk_embd + (size_t)b * Q4_HIDDEN_SIZE,
               ctx->df_mask_embd_f32, (size_t)Q4_HIDDEN_SIZE * sizeof(float));
    }

    float    *fn_out = cmd->hidden_out_vaddr ? (float *)(uintptr_t)cmd->hidden_out_vaddr : NULL;
    float    *logits = (cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) ? NULL
                     : (cmd->logits_out_vaddr ? (float *)(uintptr_t)cmd->logits_out_vaddr : NULL);
    const int gpu_lm     = ((cmd->accel_mask & Q4_ACCEL_GPU_LM_HEAD) != 0u);
    const int want_astra = (!gpu_lm && ((cmd->arg[7] & Q4_DF2_ARG7_ASTRA_TREE_K8) != 0ULL));
    const int want_top2  = (!gpu_lm && !want_astra && (cmd->flags & Q4_STEP_FLAG_TOP16_LOGITS) &&
                            cmd->aux_vaddr != 0ULL);

    uint32_t            draft_toks[Q4_DF_MAX_DRAFT];
    float               draft_p1[Q4_DF_MAX_DRAFT];
    q4_df2_top2_out_t   top2;
    q4_df2_astra_tree_t astra;
    memset(draft_toks, 0, sizeof(draft_toks));
    memset(draft_p1, 0, sizeof(draft_p1));
    memset(&top2, 0, sizeof(top2));
    memset(&astra, 0, sizeof(astra));

    const uint64_t *prev_gmask = ctx->active_grammar_mask;
    const uint8_t   prev_gpos0 = ctx->active_grammar_mask_pos0_only;
    ctx->active_grammar_mask = (!gpu_lm && cmd->grammar_mask_vaddr != 0ULL)
                             ? (const uint64_t *)(uintptr_t)cmd->grammar_mask_vaddr : NULL;
    ctx->active_grammar_mask_pos0_only = ((cmd->arg[7] & Q4_DF2_ARG7_GMASK_POS0_ONLY) != 0ULL) ? 1u : 0u;
    rc = q4_spec_dflash2_block_ref_ex2(ctx, blk_embd, draft_pos, cmd->anchor_token_id,
                                       ndraft, cmd->flags, fn_out,
                                       gpu_lm ? NULL : draft_toks,
                                       gpu_lm ? NULL : draft_p1,
                                       want_top2 ? &top2 : NULL,
                                       want_astra ? &astra : NULL,
                                       logits);
    ctx->active_grammar_mask           = prev_gmask;
    ctx->active_grammar_mask_pos0_only = prev_gpos0;
    if (rc != Q4_OK) return rc;

    if (want_astra) {
        sp_write_astra_outputs(cmd, cpl, &astra, ndraft);
        if (cpl) {
            cpl->out_seq_len     = ctx->state->seq_len;
            cpl->out_mtp_seq_len = ctx->state->mtp_seq_len;
            cpl->out_df_ctx_len  = ctx->state->df_ctx_len;
            cpl->prof.dflash2_pcycles += q4_read_pcycles() - c0;
        }
        return Q4_OK;
    }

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
        cpl->prof.dflash2_pcycles += q4_read_pcycles() - c0;
    }
    return Q4_OK;
}
