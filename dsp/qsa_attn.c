/* qsa_attn.c - Exact Qwen Sparse Attention (QSA) for 10 trunk layers (L % 4 == 3)
 * plus Dec 7 2026 MTP block (L == 40, slot 10).
 *
 * Features & 1M-Context Safety (#41):
 *   - Interleaved attn_q [16, 2, 256] (per-head Q | gate, sigmoid output gate)
 *   - Partial IMRoPE (N_ROT=64, theta=1e7, Cody-Waite double modular angle reduction!)
 *   - 64-bit byte offsets everywhere (zero 32-bit overflow past 4 GiB at 1M ctx!)
 *   - All 4 KV cache formats:
 *       Q4_KV_FMT_FP16     (0): FP16 K & V
 *       Q4_KV_FMT_INT8_SYM (1): INT8 g=64 K & V + FP16 scales
 *       Q4_KV_FMT_BF16     (2): BF16 K & V
 *       Q4_KV_FMT_K8V4_G64 (3): K=INT8 g=64 (RoPE[0..63] isolated!), V=INT4 g=64
 *                               mid-riser centered by optional Q4_TID_KV_V_CENTER[512]
 *   - Optional host_kv_store_fn / host_kv_load_fn hooks for dynamic paged KV + UFS spill
 *   - Lazy-growing R=4 block indexer (ix_pooled grows on demand up to 1M/4+1 blocks),
 *     FP16-rounded incoming ki, ix_dead at pos=0, +1e9f unfinished tail priority,
 *     width = min(n_kv, 2048 + (n_kv % 4)), lowest-index tie-break
 *   - Parallel 16-head Flash online softmax (GQA 8:1, scale = 0.0625f)
 */
#include "q4_dsp_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

static inline float qsa_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static inline int qsa_norm_p1(const q4_engine_ctx_t *ctx, const q4_tensor_view_t *tv) {
    return ((tv && (tv->flags & Q4_TFLAG_NORM_PLUS_ONE)) ||
            (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
}

static inline int32_t qsa_clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

/* =========================================================================
 * KV Cache Store / Load (64-bit offsets; all 4 formats + paged-KV hooks)
 * ========================================================================= */

static void qsa_kv_ptrs(const q4_state_desc_t *st, uint32_t slot,
                        uint64_t *k_base, uint64_t *v_base, uint64_t *s_base,
                        uint32_t *layer_off_idx) {
    if (slot == Q4_QSA_LAYERS) {
        *k_base = st->mtp_k_vaddr;
        *v_base = st->mtp_v_vaddr;
        *s_base = st->mtp_kv_scale_vaddr;
        *layer_off_idx = 0u;
    } else {
        *k_base = st->qsa_k_vaddr;
        *v_base = st->qsa_v_vaddr;
        *s_base = st->qsa_kv_scale_vaddr;
        *layer_off_idx = slot;
    }
}

static int qsa_kv_store(q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
                        const float *k_512, const float *v_512, const float *v_center,
                        int use_ref) {
    (void)use_ref;
    if (ctx->host_kv_store_fn) {
        return ctx->host_kv_store_fn(ctx->host_kv_user, slot, pos, k_512, v_512);
    }
    const q4_state_desc_t *st = ctx->state;
    if (pos >= st->max_ctx_len) return Q4_ERR_CTX_OVERFLOW;

    uint64_t kb, vb, sb;
    uint32_t lidx;
    qsa_kv_ptrs(st, slot, &kb, &vb, &sb, &lidx);
    if (!kb || !vb) return Q4_ERR_NOT_INIT;

    const uint64_t tok_idx = (uint64_t)lidx * (uint64_t)st->max_ctx_len + (uint64_t)pos;
    if (st->kv_format == Q4_KV_FMT_FP16) {
        uint16_t *kd = (uint16_t *)(uintptr_t)(kb + tok_idx * 512ULL * 2ULL);
        uint16_t *vd = (uint16_t *)(uintptr_t)(vb + tok_idx * 512ULL * 2ULL);
        for (uint32_t i = 0u; i < 512u; i++) {
            kd[i] = q4_f32_to_f16_bits(k_512[i]);
            vd[i] = q4_f32_to_f16_bits(v_512[i]);
        }
    } else if (st->kv_format == Q4_KV_FMT_BF16) {
        uint16_t *kd = (uint16_t *)(uintptr_t)(kb + tok_idx * 512ULL * 2ULL);
        uint16_t *vd = (uint16_t *)(uintptr_t)(vb + tok_idx * 512ULL * 2ULL);
#ifdef __hexagon__
        if (!use_ref) {
            q4_hvx_f32_to_bf16_512_v81(k_512, kd);
            q4_hvx_f32_to_bf16_512_v81(v_512, vd);
        } else
#endif
        for (uint32_t i = 0u; i < 512u; i++) {
            kd[i] = q4_f32_to_bf16_bits(k_512[i]);
            vd[i] = q4_f32_to_bf16_bits(v_512[i]);
        }
    } else if (st->kv_format == Q4_KV_FMT_INT8_SYM) {
        if (!sb) return Q4_ERR_NOT_INIT;
        int8_t   *kd = (int8_t   *)(uintptr_t)(kb + tok_idx * 512ULL);
        int8_t   *vd = (int8_t   *)(uintptr_t)(vb + tok_idx * 512ULL);
        uint16_t *sd = (uint16_t *)(uintptr_t)(sb + tok_idx * 16ULL * 2ULL); /* [0..7]=K, [8..15]=V */
#ifdef __hexagon__
        if (!use_ref) {
            float ak8[8] __attribute__((aligned(8)));
            float av8[8] __attribute__((aligned(8)));
            float sk8[8] __attribute__((aligned(8)));
            float sv8[8] __attribute__((aligned(8)));
            q4_hvx_kv_amax8_f32_v81(k_512, NULL, NULL, ak8);
            q4_hvx_kv_amax8_f32_v81(v_512, NULL, NULL, av8);
            for (uint32_t g = 0u; g < 8u; g++) {
                uint16_t sk16 = q4_f32_to_f16_bits(ak8[g] / 127.0f);
                uint16_t sv16 = q4_f32_to_f16_bits(av8[g] / 127.0f);
                sd[g]      = sk16;
                sd[8u + g] = sv16;
                sk8[g] = q4_f16_to_f32_bits(sk16);
                sv8[g] = q4_f16_to_f32_bits(sv16);
            }
            q4_hvx_kv_quant_k8_512_v81(k_512, sk8, kd);
            q4_hvx_kv_quant_k8_512_v81(v_512, sv8, vd);
        } else
#endif
        for (uint32_t g = 0u; g < 8u; g++) {
            float ak = 0.0f, av = 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                float fk = fabsf(k_512[g * 64u + i]);
                float fv = fabsf(v_512[g * 64u + i]);
                if (fk > ak) ak = fk;
                if (fv > av) av = fv;
            }
            uint16_t sk16 = q4_f32_to_f16_bits(ak / 127.0f);
            uint16_t sv16 = q4_f32_to_f16_bits(av / 127.0f);
            sd[g]      = sk16;
            sd[8u + g] = sv16;
            float sk = q4_f16_to_f32_bits(sk16);
            float sv = q4_f16_to_f32_bits(sv16);
            float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
            float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                kd[g * 64u + i] = (int8_t)qsa_clamp_i32((int32_t)lrintf(k_512[g * 64u + i] * ik), -127, 127);
                vd[g * 64u + i] = (int8_t)qsa_clamp_i32((int32_t)lrintf(v_512[g * 64u + i] * iv), -127, 127);
            }
        }
    } else if (st->kv_format == Q4_KV_FMT_K8V4_G64) {
        /* 1M-context K8V4_G64: K=INT8 g=64 (group 0 = RoPE[0..63] isolated!),
         * V=INT4 g=64 mid-riser (2q-15)*(s/2) centered by optional kv_v_center[512]. */
        if (!sb) return Q4_ERR_NOT_INIT;
        int8_t   *kd = (int8_t   *)(uintptr_t)(kb + tok_idx * 512ULL);
        uint8_t  *vd = (uint8_t  *)(uintptr_t)(vb + tok_idx * 256ULL);
        uint16_t *sd = (uint16_t *)(uintptr_t)(sb + tok_idx * 16ULL * 2ULL);
#ifdef __hexagon__
        if (!use_ref) {
            /* Issue #81: direct v_center in HVX registers -> 0 B vc_tmp[512] stack alloc! */
            float ak8[8] __attribute__((aligned(8)));
            float av8[8] __attribute__((aligned(8)));
            float sk8[8] __attribute__((aligned(8)));
            float sv8[8] __attribute__((aligned(8)));
            q4_hvx_kv_amax8_f32_v81(k_512, NULL, NULL, ak8);
            q4_hvx_kv_amax8_f32_v81(v_512, v_center, NULL, av8);
            for (uint32_t g = 0u; g < 8u; g++) {
                uint16_t sk16 = q4_f32_to_f16_bits(ak8[g] / 127.0f);
                uint16_t sv16 = q4_f32_to_f16_bits(av8[g] / 7.5f);
                sd[g]      = sk16;
                sd[8u + g] = sv16;
                sk8[g] = q4_f16_to_f32_bits(sk16);
                sv8[g] = q4_f16_to_f32_bits(sv16);
            }
            q4_hvx_kv_quant_k8_512_v81(k_512, sk8, kd);
            q4_hvx_kv_quant_v4_512_v81(v_512, v_center, sv8, vd);
        } else
#endif
        for (uint32_t g = 0u; g < 8u; g++) {
            float ak = 0.0f, av = 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                uint32_t idx = g * 64u + i;
                float fk = fabsf(k_512[idx]);
                float vc = v_512[idx] - (v_center ? v_center[idx] : 0.0f);
                float fv = fabsf(vc);
                if (fk > ak) ak = fk;
                if (fv > av) av = fv;
            }
            uint16_t sk16 = q4_f32_to_f16_bits(ak / 127.0f);
            uint16_t sv16 = q4_f32_to_f16_bits(av / 7.5f);
            sd[g]      = sk16;
            sd[8u + g] = sv16;
            float sk = q4_f16_to_f32_bits(sk16);
            float sv = q4_f16_to_f32_bits(sv16);
            float ik = (sk > 0.0f) ? (1.0f / sk) : 0.0f;
            float iv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
            for (uint32_t i = 0u; i < 64u; i++) {
                kd[g * 64u + i] = (int8_t)qsa_clamp_i32((int32_t)lrintf(k_512[g * 64u + i] * ik), -127, 127);
            }
            for (uint32_t i = 0u; i < 32u; i++) {
                uint32_t i0 = g * 64u + 2u * i;
                uint32_t i1 = i0 + 1u;
                float v0 = v_512[i0] - (v_center ? v_center[i0] : 0.0f);
                float v1 = v_512[i1] - (v_center ? v_center[i1] : 0.0f);
                uint8_t q0 = (uint8_t)qsa_clamp_i32((int32_t)lrintf(v0 * iv + 7.5f), 0, 15);
                uint8_t q1 = (uint8_t)qsa_clamp_i32((int32_t)lrintf(v1 * iv + 7.5f), 0, 15);
                vd[g * 32u + i] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    } else {
        return Q4_ERR_UNSUPPORTED_QT;
    }
    return Q4_OK;
}

static void qsa_kv_load_head(const q4_engine_ctx_t *ctx, uint32_t slot, uint32_t pos,
                             uint32_t kh, const float *v_center,
                             float *k_out, float *v_out, int use_ref) {
    (void)use_ref;
    if (ctx->host_kv_load_fn) {
        (void)ctx->host_kv_load_fn(ctx->host_kv_user, slot, pos, kh, k_out, v_out);
        return;
    }
    const q4_state_desc_t *st = ctx->state;
    uint64_t kb, vb, sb;
    uint32_t lidx;
    qsa_kv_ptrs(st, slot, &kb, &vb, &sb, &lidx);
    const uint64_t tok_idx = (uint64_t)lidx * (uint64_t)st->max_ctx_len + (uint64_t)pos;
    const uint32_t hoff = kh * 256u;

    if (st->kv_format == Q4_KV_FMT_FP16) {
        const uint16_t *ks = (const uint16_t *)(uintptr_t)(kb + tok_idx * 512ULL * 2ULL) + hoff;
        const uint16_t *vs = (const uint16_t *)(uintptr_t)(vb + tok_idx * 512ULL * 2ULL) + hoff;
        for (uint32_t i = 0u; i < 256u; i++) {
            k_out[i] = q4_f16_to_f32_bits(ks[i]);
            v_out[i] = q4_f16_to_f32_bits(vs[i]);
        }
    } else if (st->kv_format == Q4_KV_FMT_BF16) {
        const uint16_t *ks = (const uint16_t *)(uintptr_t)(kb + tok_idx * 512ULL * 2ULL) + hoff;
        const uint16_t *vs = (const uint16_t *)(uintptr_t)(vb + tok_idx * 512ULL * 2ULL) + hoff;
#ifdef __hexagon__
        if (!use_ref) {
            q4_hvx_bf16_to_f32_256_v81(ks, k_out);
            q4_hvx_bf16_to_f32_256_v81(vs, v_out);
            return;
        }
#endif
        for (uint32_t i = 0u; i < 256u; i++) {
            k_out[i] = q4_bf16_to_f32_bits(ks[i]);
            v_out[i] = q4_bf16_to_f32_bits(vs[i]);
        }
    } else if (st->kv_format == Q4_KV_FMT_INT8_SYM) {
        const int8_t   *ks = (const int8_t   *)(uintptr_t)(kb + tok_idx * 512ULL) + hoff;
        const int8_t   *vs = (const int8_t   *)(uintptr_t)(vb + tok_idx * 512ULL) + hoff;
        const uint16_t *ss = (const uint16_t *)(uintptr_t)(sb + tok_idx * 16ULL * 2ULL);
#ifdef __hexagon__
        if (!use_ref && ((uintptr_t)k_out & 127u) == 0u && ((uintptr_t)v_out & 127u) == 0u) {
            float sk4[4], sv4[4];
            for (uint32_t g = 0u; g < 4u; g++) {
                sk4[g] = q4_f16_to_f32_bits(ss[kh * 4u + g]);
                sv4[g] = q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
            }
            q4_hvx_dequant_i8_g64_256_v81(ks, sk4, k_out);
            q4_hvx_dequant_i8_g64_256_v81(vs, sv4, v_out);
            return;
        }
#endif
        for (uint32_t g = 0u; g < 4u; g++) {
            float sk = q4_f16_to_f32_bits(ss[kh * 4u + g]);
            float sv = q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
            for (uint32_t i = 0u; i < 64u; i++) {
                k_out[g * 64u + i] = (float)ks[g * 64u + i] * sk;
                v_out[g * 64u + i] = (float)vs[g * 64u + i] * sv;
            }
        }
    } else if (st->kv_format == Q4_KV_FMT_K8V4_G64) {
        const int8_t   *ks = (const int8_t   *)(uintptr_t)(kb + tok_idx * 512ULL) + hoff;
        const uint8_t  *vs = (const uint8_t  *)(uintptr_t)(vb + tok_idx * 256ULL) + kh * 128u;
        const uint16_t *ss = (const uint16_t *)(uintptr_t)(sb + tok_idx * 16ULL * 2ULL);
        const float    *vc = v_center ? (v_center + hoff) : NULL;
#ifdef __hexagon__
        if (!use_ref && ((uintptr_t)k_out & 127u) == 0u && ((uintptr_t)v_out & 127u) == 0u) {
            float sk4[4], svh4[4];
            for (uint32_t g = 0u; g < 4u; g++) {
                sk4[g]  = q4_f16_to_f32_bits(ss[kh * 4u + g]);
                svh4[g] = 0.5f * q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
            }
            q4_hvx_dequant_i8_g64_256_v81(ks, sk4, k_out);
            q4_hvx_dequant_v4_g64_256_v81(vs, svh4, vc, v_out);
            return;
        }
#endif
        for (uint32_t g = 0u; g < 4u; g++) {
            float sk = q4_f16_to_f32_bits(ss[kh * 4u + g]);
            float sv_half = 0.5f * q4_f16_to_f32_bits(ss[8u + kh * 4u + g]);
            for (uint32_t i = 0u; i < 64u; i++) {
                k_out[g * 64u + i] = (float)ks[g * 64u + i] * sk;
            }
            for (uint32_t i = 0u; i < 32u; i++) {
                uint8_t b = vs[g * 32u + i];
                int32_t q0 = (int32_t)(b & 0x0Fu);
                int32_t q1 = (int32_t)(b >> 4);
                uint32_t i0 = g * 64u + 2u * i;
                v_out[i0]      = (float)(2 * q0 - 15) * sv_half + (vc ? vc[i0]      : 0.0f);
                v_out[i0 + 1u] = (float)(2 * q1 - 15) * sv_half + (vc ? vc[i0 + 1u] : 0.0f);
            }
        }
    }
}

#ifdef __hexagon__
static inline void qsa_kv_prefetch_head(const q4_engine_ctx_t *ctx, uint32_t slot,
                                        uint32_t pos, uint32_t kh) {
    if (ctx->host_kv_load_fn) return;
    const q4_state_desc_t *st = ctx->state;
    uint64_t kb, vb, sb;
    uint32_t lidx;
    qsa_kv_ptrs(st, slot, &kb, &vb, &sb, &lidx);
    const uint64_t tok_idx = (uint64_t)lidx * (uint64_t)st->max_ctx_len + (uint64_t)pos;
    if (st->kv_format == Q4_KV_FMT_K8V4_G64) {
        q4_dma_l2fetch_1d((const void *)(uintptr_t)(kb + tok_idx * 512ULL + kh * 256ULL), 256u);
        q4_dma_l2fetch_1d((const void *)(uintptr_t)(vb + tok_idx * 256ULL + kh * 128ULL), 128u);
    } else if (st->kv_format == Q4_KV_FMT_INT8_SYM) {
        q4_dma_l2fetch_1d((const void *)(uintptr_t)(kb + tok_idx * 512ULL + kh * 256ULL), 256u);
        q4_dma_l2fetch_1d((const void *)(uintptr_t)(vb + tok_idx * 512ULL + kh * 256ULL), 256u);
    }
}
#endif

/* =========================================================================
 * R=4 Block Indexer (lazy-growing pool up to 1M/4+1 = 262,145 blocks)
 * ========================================================================= */

static int qsa_idx_ensure_cap(q4_qsa_idx_state_t *ix, uint32_t need_blocks) {
    if (need_blocks <= ix->ix_cap_blocks) return Q4_OK;
    if (!ix->owns_pooled) return Q4_ERR_CTX_OVERFLOW;
    uint32_t cap = ix->ix_cap_blocks ? ix->ix_cap_blocks : 64u;
    while (cap < need_blocks) cap <<= 1;
    float *np = (float *)realloc(ix->ix_pooled, (size_t)cap * Q4_QSA_IDX_DIM * sizeof(float));
    if (!np) return Q4_ERR_INTERNAL;
    memset(np + (size_t)ix->ix_cap_blocks * Q4_QSA_IDX_DIM, 0,
           (size_t)(cap - ix->ix_cap_blocks) * Q4_QSA_IDX_DIM * sizeof(float));
    ix->ix_pooled     = np;
    ix->ix_cap_blocks = cap;
    return Q4_OK;
}

static int qsa_idx_append(q4_qsa_idx_state_t *ix, uint32_t pos, const float *incoming_f16r,
                          const float *ik_norm, float eps, int np1,
                          const double *inv_freq, int32_t pt, int32_t ph, int32_t pw, int is_mr) {
    uint32_t rem = pos & 3u;
    uint32_t blk = pos >> 2;
    int rc = qsa_idx_ensure_cap(ix, blk + 2u);
    if (rc != Q4_OK) return rc;

    if (rem < 3u) {
        memcpy(ix->ix_tail + (size_t)rem * Q4_QSA_IDX_DIM, incoming_f16r,
               Q4_QSA_IDX_DIM * sizeof(float));
    }
    if (pos == 0u) {
        float y[Q4_QSA_IDX_DIM];
        q4_rms_norm_f32(y, incoming_f16r, ik_norm, Q4_QSA_IDX_DIM, eps, np1, 1);
        q4_rope_neox_f32(y, Q4_QSA_ROTARY_DIM, inv_freq, pt, ph, pw, is_mr);
        memcpy(ix->ix_dead, y, sizeof(y));
        memcpy(ix->ix_pooled, y, sizeof(y));
    }
    if (rem == 3u) {
        float mean[Q4_QSA_IDX_DIM];
        const float *t0 = ix->ix_tail;
        const float *t1 = ix->ix_tail + Q4_QSA_IDX_DIM;
        const float *t2 = ix->ix_tail + 2u * Q4_QSA_IDX_DIM;
        for (uint32_t d = 0u; d < Q4_QSA_IDX_DIM; d++) {
            mean[d] = 0.25f * (((t0[d] + t1[d]) + t2[d]) + incoming_f16r[d]);
        }
        float *dst = ix->ix_pooled + (size_t)blk * Q4_QSA_IDX_DIM;
        q4_rms_norm_f32(dst, mean, ik_norm, Q4_QSA_IDX_DIM, eps, np1, 1);
        /* Pooled block mean RoPE'd at 4 * b (for 1D text, pt - 3 == 4 * blk) */
        int32_t bpos = (int32_t)(4u * blk);
        q4_rope_neox_f32(dst, Q4_QSA_ROTARY_DIM, inv_freq,
                         is_mr ? (pt - 3) : bpos,
                         is_mr ? ph : bpos,
                         is_mr ? pw : bpos, is_mr);
        memcpy(ix->ix_pooled + (size_t)(blk + 1u) * Q4_QSA_IDX_DIM,
               ix->ix_dead, Q4_QSA_IDX_DIM * sizeof(float));
    }
    ix->ix_len = pos + 1u;
    return Q4_OK;
}

typedef struct {
    float    score;
    uint32_t blk;
} qsa_bscore_t;

static int qsa_cmp_bscore_desc(const void *a, const void *b) {
    const qsa_bscore_t *pa = (const qsa_bscore_t *)a;
    const qsa_bscore_t *pb = (const qsa_bscore_t *)b;
    if (pa->score > pb->score) return -1;
    if (pa->score < pb->score) return  1;
    return (pa->blk < pb->blk) ? -1 : ((pa->blk > pb->blk) ? 1 : 0);
}

/* Min-heap comparator for QSA B7c (#155): returns 1 iff `a` ranks WORSE than `b`
 * under qsa_cmp_bscore_desc (smaller score, or equal score with larger blk index).
 * Heap root heap[0] is the worst block retained in top-K -> 100% bit-exact to qsort! */
static inline int qsa_bscore_worse(qsa_bscore_t a, qsa_bscore_t b) {
    return (a.score < b.score) || (a.score == b.score && a.blk > b.blk);
}

static inline void qsa_heap_push_or_replace(qsa_bscore_t *heap, uint32_t *hsz,
                                            uint32_t k_cap, qsa_bscore_t cand) {
    uint32_t n = *hsz;
    if (n < k_cap) {
        uint32_t i = n++;
        while (i > 0u) {
            uint32_t p = (i - 1u) >> 1;
            if (!qsa_bscore_worse(cand, heap[p])) break;
            heap[i] = heap[p];
            i = p;
        }
        heap[i] = cand;
        *hsz = n;
        return;
    }
    if (!qsa_bscore_worse(heap[0], cand)) return; /* fast reject (1 float compare at 1M ctx!) */
    uint32_t i = 0u;
    for (;;) {
        uint32_t l = (i << 1) + 1u;
        if (l >= n) break;
        uint32_t r = l + 1u;
        uint32_t w = (r < n && qsa_bscore_worse(heap[r], heap[l])) ? r : l;
        if (!qsa_bscore_worse(heap[w], cand)) break;
        heap[i] = heap[w];
        i = w;
    }
    heap[i] = cand;
}

static int qsa_cmp_u32_asc(const void *a, const void *b) {
    uint32_t ua = *(const uint32_t *)a;
    uint32_t ub = *(const uint32_t *)b;
    return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
}

/* =========================================================================
 * Parallel 16-Head Sparse Flash Online Softmax Worker
 * ========================================================================= */

typedef struct {
    const q4_engine_ctx_t *ctx;
    uint32_t               slot;
    const float           *q_heads;   /* [16, 256] normed + RoPE'd */
    const float           *q_full;    /* [16, 512] (gate at +256) */
    const float           *v_center;  /* optional [512] */
    const uint32_t        *sel_ids;   /* NULL => dense [0 .. n_sel - 1] */
    uint32_t               n_sel;
    float                  scale;
    float                 *gated_out; /* [16, 256] */
    int                    use_ref;
} qsa_attn_job_t;

/* Arm 6: GQA 8:1 shared KV decode + HVX online softmax over cell slice [m0, m1).
 * Decodes each (K, V) cell ONCE and updates all 8 Q heads (kh*8 .. kh*8+7)! */
static void qsa_gqa8_scan_slice(const q4_engine_ctx_t *ctx, uint32_t slot, uint32_t kh,
                                const float *q_kh8, const float *v_center,
                                const uint32_t *sel_ids, uint32_t m0, uint32_t m1,
                                float scale, float *acc_8x256, float *m_max_8, float *l_sum_8) {
    float k_tmp[256] __attribute__((aligned(128)));
    float v_tmp[256] __attribute__((aligned(128)));
    float ml_buf[64] __attribute__((aligned(128)));
    memset(ml_buf, 0, sizeof(ml_buf));
    for (uint32_t j = 0u; j < 8u; j++) {
        m_max_8[j] = -FLT_MAX;
        l_sum_8[j] = 0.0f;
        ml_buf[j]       = -FLT_MAX;
        ml_buf[8u + j]  = 0.0f;
    }
    memset(acc_8x256, 0, 8u * 256u * sizeof(float));
#ifdef __hexagon__
    const int use_fused_gqa8 = ((((uintptr_t)q_kh8 | (uintptr_t)acc_8x256) & 127u) == 0u);
#endif

    for (uint32_t m = m0; m < m1; m++) {
        uint32_t cell = sel_ids ? sel_ids[m] : m;
#ifdef __hexagon__
        if (m + 4u < m1) {
            uint32_t pcell = sel_ids ? sel_ids[m + 4u] : (m + 4u);
            qsa_kv_prefetch_head(ctx, slot, pcell, kh);
        }
#endif
        qsa_kv_load_head(ctx, slot, cell, kh, v_center, k_tmp, v_tmp, 0);
#ifdef __hexagon__
        if (use_fused_gqa8) {
            q4_hvx_qsa_gqa8_online_step_f32_v81(q_kh8, k_tmp, v_tmp, scale, ml_buf, acc_8x256);
            continue;
        }
#endif
        for (uint32_t j = 0u; j < 8u; j++) {
            const float *qh = q_kh8 + (size_t)j * 256u;
            float dot = 0.0f;
#ifdef __hexagon__
            if (((uintptr_t)qh & 127u) == 0u) {
                dot = q4_hvx_dot_f32_f32_v81(qh, k_tmp, 256u);
            } else
#endif
            {
                for (uint32_t d = 0u; d < 256u; d++) dot += qh[d] * k_tmp[d];
            }
            float s = dot * scale;
            if (isnan(s)) continue;
            float *ac = acc_8x256 + (size_t)j * 256u;
            float mm = m_max_8[j];
            if (s > mm) {
                float e_prev = (mm == -FLT_MAX) ? 0.0f : expf(mm - s);
                l_sum_8[j] = l_sum_8[j] * e_prev + 1.0f;
#ifdef __hexagon__
                q4_hvx_vec_scale_axpy_f32_v81(ac, v_tmp, e_prev, 1.0f, 256u);
#else
                for (uint32_t d = 0u; d < 256u; d++) ac[d] = ac[d] * e_prev + v_tmp[d];
#endif
                m_max_8[j] = s;
            } else if (mm != -FLT_MAX) {
                float p = expf(s - mm);
                l_sum_8[j] += p;
#ifdef __hexagon__
                q4_hvx_vec_axpy_f32_v81(ac, v_tmp, p, 256u);
#else
                for (uint32_t d = 0u; d < 256u; d++) ac[d] += p * v_tmp[d];
#endif
            }
        }
    }
#ifdef __hexagon__
    if (use_fused_gqa8) {
        for (uint32_t j = 0u; j < 8u; j++) {
            m_max_8[j] = ml_buf[j];
            l_sum_8[j] = ml_buf[8u + j];
        }
    }
#endif
}

/* Split-K worker: 2 KV heads x nw_per_kh cell-chunks (all 8 HVX workers busy at K=1!).
 * Stores partials into 128B-aligned ctx->worker_dq[wid * 12288] (8.1 KiB / 48 KiB). */
typedef struct {
    const q4_engine_ctx_t *ctx;
    uint32_t               slot;
    const float           *q_heads;
    const float           *v_center;
    const uint32_t        *sel_ids;
    uint32_t               n_sel;
    float                  scale;
    uint32_t               nw_per_kh;
} qsa_attn_split_job_t;

static void qsa_attn_split_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_attn_split_job_t *j = (const qsa_attn_split_job_t *)arg;
    const uint32_t active = 2u * j->nw_per_kh;
    if (wid >= active || wid >= nw) return;
    const uint32_t kh  = wid / j->nw_per_kh;
    const uint32_t sub = wid % j->nw_per_kh;
    const uint32_t per = (j->n_sel + j->nw_per_kh - 1u) / j->nw_per_kh;
    const uint32_t m0  = sub * per;
    const uint32_t m1  = (m0 < j->n_sel)
                       ? ((m0 + per < j->n_sel) ? (m0 + per) : j->n_sel)
                       : m0;
    float *pw = j->ctx->worker_dq + (size_t)wid * 12288u;
    float *acc8 = pw;
    float *mm8  = pw + 2048u;
    float *ls8  = pw + 2056u;
    qsa_gqa8_scan_slice(j->ctx, j->slot, kh, j->q_heads + (size_t)kh * 8u * 256u,
                        j->v_center, j->sel_ids, m0, m1, j->scale, acc8, mm8, ls8);
}

static inline void qsa_apply_gate_256(float *dst, const float *ac, const float *gh, float inv_l) {
#ifdef __hexagon__
    q4_hvx_qsa_gated_out_f32_v81(dst, ac, gh, inv_l, 256u);
#else
    for (uint32_t d = 0u; d < 256u; d++) {
        dst[d] = (ac[d] * inv_l) * qsa_sigmoid(gh[d]);
    }
#endif
}

/* Batched dense causal prefill worker: single q4_pool_dispatch across (t, kh)! */
typedef struct {
    const q4_engine_ctx_t *ctx;
    uint32_t               slot;
    const float           *q_heads;
    const float           *q_full;
    const float           *v_center;
    uint32_t               pos_start;
    uint32_t               batch_k;
    float                  scale;
    float                 *gated_all;
} qsa_attn_batch_job_t;

static void qsa_attn_batch_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_attn_batch_job_t *j = (const qsa_attn_batch_job_t *)arg;
    const uint32_t total = j->batch_k * 2u;
    float *pw   = j->ctx->worker_dq + (size_t)wid * 12288u;
    float *acc8 = pw;
    float *mm8  = pw + 2048u;
    float *ls8  = pw + 2056u;
    for (uint32_t task = wid; task < total; task += nw) {
        const uint32_t t    = task >> 1;
        const uint32_t kh   = task & 1u;
        const uint32_t n_kv = j->pos_start + t + 1u;
        const float *qht = j->q_heads + (size_t)t * 4096u + (size_t)kh * 8u * 256u;
        const float *qft = j->q_full  + (size_t)t * 8192u + (size_t)kh * 8u * 512u;
        float *gout = j->gated_all + (size_t)t * 4096u + (size_t)kh * 8u * 256u;
        qsa_gqa8_scan_slice(j->ctx, j->slot, kh, qht, j->v_center, NULL, 0u, n_kv,
                            j->scale, acc8, mm8, ls8);
        for (uint32_t h = 0u; h < 8u; h++) {
            float ls = ls8[h];
            float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
            float *dst = gout + (size_t)h * 256u;
            if (inv_l == 0.0f) {
                memset(dst, 0, 256u * sizeof(float));
            } else {
                const float *ac = acc8 + (size_t)h * 256u;
                const float *gh = qft  + (size_t)h * 512u + 256u;
                qsa_apply_gate_256(dst, ac, gh, inv_l);
            }
        }
    }
}

static void qsa_attn_dispatch_fast(q4_engine_ctx_t *ctx, uint32_t slot,
                                   const float *q_heads, const float *q_full,
                                   const float *v_center, const uint32_t *sel_ids,
                                   uint32_t n_sel, float scale, float *gated_out) {
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    uint32_t nw_per_kh = 1u;
    if (nw >= 4u && n_sel >= 16u) {
        nw_per_kh = nw >> 1;
        if (nw_per_kh > 4u) nw_per_kh = 4u;
        if (nw_per_kh > (n_sel >> 3)) nw_per_kh = (n_sel >= 16u) ? (n_sel >> 3) : 1u;
        if (nw_per_kh < 1u) nw_per_kh = 1u;
    }
    qsa_attn_split_job_t sj;
    sj.ctx = ctx; sj.slot = slot; sj.q_heads = q_heads; sj.v_center = v_center;
    sj.sel_ids = sel_ids; sj.n_sel = n_sel; sj.scale = scale; sj.nw_per_kh = nw_per_kh;
    q4_pool_dispatch(ctx->sess, qsa_attn_split_worker, &sj);

    /* Exact associative online-softmax merge across nw_per_kh chunks per head. */
    float merged[256] __attribute__((aligned(128)));
    for (uint32_t kh = 0u; kh < 2u; kh++) {
        for (uint32_t j = 0u; j < 8u; j++) {
            const uint32_t h = kh * 8u + j;
            const float *gh = q_full + (size_t)h * 512u + 256u;
            float *dst = gated_out + (size_t)h * 256u;
            if (nw_per_kh == 1u) {
                const float *pw = ctx->worker_dq + (size_t)kh * 12288u;
                float ls = pw[2056u + j];
                float inv_l = (ls > 0.0f && isfinite(ls)) ? (1.0f / ls) : 0.0f;
                if (inv_l == 0.0f) {
                    memset(dst, 0, 256u * sizeof(float));
                } else {
                    const float *ac = pw + (size_t)j * 256u;
                    qsa_apply_gate_256(dst, ac, gh, inv_l);
                }
                continue;
            }
            float gm = -FLT_MAX;
            for (uint32_t sub = 0u; sub < nw_per_kh; sub++) {
                const float *pw = ctx->worker_dq + (size_t)(kh * nw_per_kh + sub) * 12288u;
                float mm = pw[2048u + j];
                float ls = pw[2056u + j];
                if (ls > 0.0f && mm > gm) gm = mm;
            }
            if (gm == -FLT_MAX) {
                memset(dst, 0, 256u * sizeof(float));
                continue;
            }
            float gl = 0.0f;
            memset(merged, 0, sizeof(merged));
            for (uint32_t sub = 0u; sub < nw_per_kh; sub++) {
                const float *pw = ctx->worker_dq + (size_t)(kh * nw_per_kh + sub) * 12288u;
                float mm = pw[2048u + j];
                float ls = pw[2056u + j];
                if (ls <= 0.0f || mm == -FLT_MAX) continue;
                float w = (mm == gm) ? 1.0f : expf(mm - gm);
                gl += ls * w;
                const float *ac = pw + (size_t)j * 256u;
#ifdef __hexagon__
                q4_hvx_vec_axpy_f32_v81(merged, ac, w, 256u);
#else
                for (uint32_t d = 0u; d < 256u; d++) merged[d] += w * ac[d];
#endif
            }
            float inv_l = (gl > 0.0f && isfinite(gl)) ? (1.0f / gl) : 0.0f;
            if (inv_l == 0.0f) {
                memset(dst, 0, 256u * sizeof(float));
            } else {
                qsa_apply_gate_256(dst, merged, gh, inv_l);
            }
        }
    }
}

static void qsa_attn_worker(void *arg, uint32_t wid, uint32_t nw) {
    const qsa_attn_job_t *j = (const qsa_attn_job_t *)arg;
    const uint32_t per = (Q4_QSA_HEADS_Q + nw - 1u) / nw;
    const uint32_t h0 = wid * per;
    if (h0 >= Q4_QSA_HEADS_Q) return;
    const uint32_t h1 = (h0 + per < Q4_QSA_HEADS_Q) ? (h0 + per) : Q4_QSA_HEADS_Q;

    float k_tmp[256] __attribute__((aligned(128)));
    float v_tmp[256] __attribute__((aligned(128)));
    float acc[256]   __attribute__((aligned(128)));

    for (uint32_t h = h0; h < h1; h++) {
        const uint32_t kh = h >> 3; /* GQA 8:1 */
        const float *qh = j->q_heads + (size_t)h * 256u;
        const float *gh = j->q_full  + (size_t)h * 512u + 256u;
        float m_max = -FLT_MAX;
        float l_sum = 0.0f;
        memset(acc, 0, sizeof(acc));

        for (uint32_t m = 0u; m < j->n_sel; m++) {
            uint32_t cell = j->sel_ids ? j->sel_ids[m] : m;
            qsa_kv_load_head(j->ctx, j->slot, cell, kh, j->v_center, k_tmp, v_tmp, j->use_ref);
            float dot = 0.0f;
#ifdef __hexagon__
            if (!j->use_ref && ((uintptr_t)qh & 127u) == 0u) {
                dot = q4_hvx_dot_f32_f32_v81(qh, k_tmp, 256u);
            } else
#endif
            {
                for (uint32_t d = 0u; d < 256u; d++) dot += qh[d] * k_tmp[d];
            }
            float s = dot * j->scale;
            if (isnan(s)) continue; /* B4: skip NaN tile score instead of poisoning softmax */
            if (s > m_max) {
                float e_prev = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - s);
                l_sum = l_sum * e_prev + 1.0f;
                for (uint32_t d = 0u; d < 256u; d++) acc[d] = acc[d] * e_prev + v_tmp[d];
                m_max = s;
            } else if (m_max != -FLT_MAX) {
                float p = expf(s - m_max);
                l_sum += p;
                for (uint32_t d = 0u; d < 256u; d++) acc[d] += p * v_tmp[d];
            }
        }
        /* B4: guard empty-tile / zero / non-finite denominator against 0/0 NaN */
        float inv_l = (j->n_sel > 0u && l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
        float *dst = j->gated_out + (size_t)h * 256u;
        if (inv_l == 0.0f) {
            memset(dst, 0, 256u * sizeof(float));
        } else {
#ifdef __hexagon__
            if (!j->use_ref) {
                q4_hvx_qsa_gated_out_f32_v81(dst, acc, gh, inv_l, 256u);
            } else
#endif
            for (uint32_t d = 0u; d < 256u; d++) {
                dst[d] = (acc[d] * inv_l) * qsa_sigmoid(gh[d]);
            }
        }
    }
}

/* =========================================================================
 * QSA Layer Forward (Trunk layers 3,7,..,39 & MTP layer 40)
 * ========================================================================= */

int q4_qsa_layer_forward(q4_engine_ctx_t *ctx, uint32_t layer_id,
                         const float *x_in, uint32_t batch_k,
                         uint32_t pos_start, const int32_t *pos_3d,
                         uint32_t step_flags, float *y_out, q4_prof_t *prof) {
    if (!ctx || !ctx->state || layer_id >= Q4_MAX_LAYERS_TOTAL) return Q4_ERR_INVALID_ARG;
    int8_t slot_i = ctx->qsa_slot[layer_id];
    if (slot_i < 0) return Q4_ERR_INVALID_ARG;
    const uint32_t slot = (uint32_t)slot_i;

    const q4_tensor_view_t *w_q   = &ctx->layer_t[layer_id][Q4_TID_ATTN_Q];
    const q4_tensor_view_t *w_k   = &ctx->layer_t[layer_id][Q4_TID_ATTN_K];
    const q4_tensor_view_t *w_v   = &ctx->layer_t[layer_id][Q4_TID_ATTN_V];
    const q4_tensor_view_t *w_qn  = &ctx->layer_t[layer_id][Q4_TID_ATTN_Q_NORM];
    const q4_tensor_view_t *w_kn  = &ctx->layer_t[layer_id][Q4_TID_ATTN_K_NORM];
    const q4_tensor_view_t *w_o   = &ctx->layer_t[layer_id][Q4_TID_ATTN_OUTPUT];
    const q4_tensor_view_t *w_iq  = &ctx->layer_t[layer_id][Q4_TID_INDEXER_Q_PROJ];
    const q4_tensor_view_t *w_ik  = &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_PROJ];
    const q4_tensor_view_t *w_iqn = &ctx->layer_t[layer_id][Q4_TID_INDEXER_Q_NORM];
    const q4_tensor_view_t *w_ikn = &ctx->layer_t[layer_id][Q4_TID_INDEXER_K_NORM];
    const q4_tensor_view_t *w_vc  = &ctx->layer_t[layer_id][Q4_TID_KV_V_CENTER];

    if (!w_q->data || !w_k->data || !w_v->data || !w_o->data || !ctx->buf_hc_u) return Q4_ERR_NOT_INIT;

    q4_dbg_emit(ctx, 0u, layer_id, "qsa_in",
                x_in + (size_t)(batch_k - 1u) * Q4_HIDDEN_SIZE,
                Q4_HIDDEN_SIZE * sizeof(float));

    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const int nomut   = ((step_flags & Q4_STEP_FLAG_VERIFY_NOMUT) && slot < Q4_QSA_LAYERS) ? 1 : 0;
    const float eps   = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const float scale = (ctx->rm_hdr && ctx->rm_hdr->qsa_attn_scale > 0.0f)
                      ? ctx->rm_hdr->qsa_attn_scale : 0.0625f;
    const uint32_t budget = (ctx->rm_hdr && ctx->rm_hdr->qsa_top_k_tokens > 0u)
                          ? ctx->rm_hdr->qsa_top_k_tokens : Q4_QSA_TOP_K_TOKENS;
    const int is_mr = (pos_3d != NULL);

    /* 1. Projections: q_full[K, 8192], k[K, 512], v[K, 512] */
    uint64_t c0 = q4_read_pcycles();
    float *q_full = ctx->buf_qkvz;  /* [K, 8192] */
    float *k_raw  = ctx->buf_tmp_a; /* [K, 512] */
    float *v_raw  = ctx->buf_tmp_a + (size_t)batch_k * 512u; /* [K, 512] */
    float *iq_raw = ctx->buf_tmp_a + (size_t)batch_k * 1024u; /* [K, 512] */
    float *ik_raw = ctx->buf_tmp_a + (size_t)batch_k * 1536u; /* [K, 128] */

#ifdef __hexagon__
    /* Arm 6: Share FWHT+Q8(x_in) across w_q/w_k/w_v and overlap whole-tensor uDMA of w_k/w_v! */
    int did_qkv_fast = 0;
    if (!use_ref && !ctx->dma_busy_moe && batch_k < 16u &&
        batch_k <= ctx->act_q8_cap_k && ctx->act_q8_buf &&
        w_q->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        w_k->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        w_v->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        ((uintptr_t)w_k->data & 127u) == 0u &&
        ((uintptr_t)w_v->data & 127u) == 0u &&
        w_q->fwht_block_size == w_k->fwht_block_size &&
        w_q->fwht_block_size == w_v->fwht_block_size &&
        w_q->fwht_seed == w_k->fwht_seed && w_q->fwht_seed == w_v->fwht_seed &&
        (w_q->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) ==
            (w_k->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) &&
        (w_q->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) ==
            (w_v->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO))) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        size_t kb = ((512u + 31u) >> 5) * q4_tile32_bytes(w_k->qtype, w_k->k_cols);
        size_t vb = ((512u + 31u) >> 5) * q4_tile32_bytes(w_v->qtype, w_v->k_cols);
        if (vtcm && dma && dma->udma_enabled &&
            vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1] &&
            kb > 0u && kb <= (size_t)vtcm->moe.expert_buf_bytes &&
            vb > 0u && vb <= (size_t)vtcm->moe.expert_buf_bytes) {
            /* Arm 9: Stage xq/xd/xs in L1D-cached DDR (stage_vtcm=0 -> 0 scalar-VTCM stalls!). */
            const int8_t *xq = NULL; const float *xd = NULL; const int32_t *xs = NULL;
            q4_linear_f32(ctx, w_q, x_in, batch_k, 0u, 8192u, step_flags, q_full, 8192u);
            /* Kick whole-tensor w_k uDMA into slot 0 while reusing/preparing x_in Q8 */
            if (q4_dma_copy_async_1d(dma, 0u, vtcm->moe.expert_buf[0], w_k->data, (uint32_t)kb, 1) == Q4_OK) {
                q4_prepare_act_t32_g64(ctx, w_k, x_in, batch_k, step_flags, &xq, &xd, &xs, 0);
                (void)q4_dma_wait_all(dma);
                int v_ok = (q4_dma_copy_async_1d(dma, 1u, vtcm->moe.expert_buf[1], w_v->data, (uint32_t)vb, 1) == Q4_OK);
                q4_linear_vtcm_t32_prequant(ctx, w_k, vtcm->moe.expert_buf[0], 512u, xq, xd, xs, batch_k, step_flags, k_raw, 512u);
                if (v_ok) {
                    (void)q4_dma_wait_all(dma);
                    q4_linear_vtcm_t32_prequant(ctx, w_v, vtcm->moe.expert_buf[1], 512u, xq, xd, xs, batch_k, step_flags, v_raw, 512u);
                } else {
                    q4_linear_vtcm_t32_prequant(ctx, w_v, w_v->data, 512u, xq, xd, xs, batch_k, step_flags, v_raw, 512u);
                }
                did_qkv_fast = 1;
            }
        }
    }
    if (!did_qkv_fast)
#endif
    {
        q4_linear_f32(ctx, w_q, x_in, batch_k, 0u, 8192u, step_flags, q_full, 8192u);
        q4_linear_f32(ctx, w_k, x_in, batch_k, 0u, 512u,  step_flags, k_raw,  512u);
        q4_linear_f32(ctx, w_v, x_in, batch_k, 0u, 512u,  step_flags, v_raw,  512u);
    }

    /* #363: Carve 128B-aligned scratch from dead ctx->buf_hc_u (>= 32 KiB, 128B-aligned)
     * instead of allocating 7.7 KiB of local arrays on the FastRPC ring thread stack!
     * Bonus: qnw[256] & knw[256] become 128B-aligned, unlocking fast HVX RMSNorm. */
    float *qsa_scr     = ctx->buf_hc_u;
    float *qnw         = qsa_scr +    0u; /* [256]   1024 B */
    float *knw         = qsa_scr +  256u; /* [256]   1024 B */
    float *iqnw        = qsa_scr +  512u; /* [128]    512 B */
    float *iknw        = qsa_scr +  640u; /* [128]    512 B */
    float *vcenter_buf = qsa_scr +  768u; /* [512]   2048 B */
    float *qi_buf      = qsa_scr + 1280u; /* [4*128] 2048 B */
    float *sc_chunk    = qsa_scr + 1792u; /* [64]     256 B */
    float *rope_c      = qsa_scr + 1856u; /* [32]     128 B */
    float *rope_s      = qsa_scr + 1888u; /* [32]     128 B (total 1920 f32 = 7680 B <= 32768 B) */
    (void)sc_chunk;
    const float *v_center = NULL;
    q4_tensor_load_f32(w_qn, qnw, 256u);
    q4_tensor_load_f32(w_kn, knw, 256u);
    if (w_vc->data) {
        q4_tensor_load_f32(w_vc, vcenter_buf, 512u);
        v_center = vcenter_buf;
    }

    int qnp1 = qsa_norm_p1(ctx, w_qn);
    int knp1 = qsa_norm_p1(ctx, w_kn);
    float *q_heads = ctx->buf_tmp_b; /* [K, 4096] */

    for (uint32_t t = 0u; t < batch_k; t++) {
        uint32_t pos = pos_start + t;
        int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
        int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
        int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;

        const float *qft = q_full + (size_t)t * 8192u;
        float *qht = q_heads + (size_t)t * 4096u;
        q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, ctx->qsa_inv_freq, pt, ph, pw, is_mr,
                                rope_c, rope_s, use_ref);
        for (uint32_t h = 0u; h < Q4_QSA_HEADS_Q; h++) {
            float *dst = qht + (size_t)h * 256u;
            q4_rms_norm_f32(dst, qft + (size_t)h * 512u, qnw, 256u, eps, qnp1, use_ref);
        }
        q4_rope_neox_apply_f32(qht, Q4_QSA_HEADS_Q, 256u, Q4_QSA_ROTARY_DIM, rope_c, rope_s, use_ref);
        float *kt = k_raw + (size_t)t * 512u;
        for (uint32_t kh = 0u; kh < Q4_QSA_HEADS_KV; kh++) {
            float *dk = kt + (size_t)kh * 256u;
            q4_rms_norm_f32(dk, dk, knw, 256u, eps, knp1, use_ref);
        }
        q4_rope_neox_apply_f32(kt, Q4_QSA_HEADS_KV, 256u, Q4_QSA_ROTARY_DIM, rope_c, rope_s, use_ref);
        int rc = qsa_kv_store(ctx, slot, pos, kt, v_raw + (size_t)t * 512u, v_center, use_ref);
        if (rc != Q4_OK) return rc;
    }
    if (prof) prof->qsa_proj_pcycles += q4_read_pcycles() - c0;

    /* 2. R=4 Block Indexer append (+ snapshot if non-mutating verify) */
    c0 = q4_read_pcycles();
    q4_qsa_idx_state_t *ix = &ctx->qsa_idx[slot];
    const int has_idx = (w_iq->data && w_ik->data && w_iqn->data && w_ikn->data);
    int iqnp1 = 0, iknp1 = 0;
    uint32_t max_n_kv = pos_start + batch_k;
    int need_scores = (max_n_kv > budget) || (ctx->dbg.on_tensor != NULL) ||
                      (ctx->dbg.buf && ctx->dbg.point == Q4_DBG_QSA_IDX_TOPK);

    if (has_idx) {
        q4_tensor_load_f32(w_iqn, iqnw, Q4_QSA_IDX_DIM);
        q4_tensor_load_f32(w_ikn, iknw, Q4_QSA_IDX_DIM);
        iqnp1 = qsa_norm_p1(ctx, w_iqn);
        iknp1 = qsa_norm_p1(ctx, w_ikn);
#ifdef __hexagon__
        if (did_qkv_fast && w_ik->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
            w_ik->k_cols == w_k->k_cols &&
            w_ik->fwht_block_size == w_k->fwht_block_size &&
            w_ik->fwht_seed == w_k->fwht_seed &&
            (w_ik->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) ==
                (w_k->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) &&
            ((uintptr_t)w_ik->data & 127u) == 0u && ctx->act_q8_buf) {
            q4_linear_vtcm_t32_prequant(ctx, w_ik, w_ik->data, Q4_QSA_IDX_DIM,
                                        ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf,
                                        batch_k, step_flags, ik_raw, Q4_QSA_IDX_DIM);
        } else
#endif
        {
            q4_linear_f32(ctx, w_ik, x_in, batch_k, 0u, Q4_QSA_IDX_DIM, step_flags, ik_raw, Q4_QSA_IDX_DIM);
        }
        if (need_scores) {
            q4_linear_f32(ctx, w_iq, x_in, batch_k, 0u, 512u, step_flags, iq_raw, 512u);
        }
        if (nomut) {
            memcpy(ix->snap_tail, ix->ix_tail, sizeof(ix->ix_tail));
            memcpy(ix->snap_dead, ix->ix_dead, sizeof(ix->ix_dead));
            ix->snap_len = ix->ix_len;
        }
        for (uint32_t t = 0u; t < batch_k; t++) {
            float *ki = ik_raw + (size_t)t * Q4_QSA_IDX_DIM;
            for (uint32_t d = 0u; d < Q4_QSA_IDX_DIM; d++) {
                ki[d] = q4_f16_to_f32_bits(q4_f32_to_f16_bits(ki[d]));
            }
            if (nomut && ctx->shadow.qsa_ki) {
                memcpy(ctx->shadow.qsa_ki
                           + ((size_t)slot * ctx->shadow.max_k + t) * Q4_QSA_IDX_DIM,
                       ki, Q4_QSA_IDX_DIM * sizeof(float));
            }
        }
    }
    if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - c0;

    /* 3. Per-token causal indexer append + sparse selection + 16-head Flash online softmax */
    float *gated_all = ctx->buf_tmp_c; /* [K, 4096] */
    uint32_t *sel_buf = (has_idx && max_n_kv > budget)
                      ? (uint32_t *)malloc(2052u * sizeof(uint32_t)) : NULL;
    /* Reused fixed-size O(1) top-K min-heap (<= 514 blocks = 4,112 B, B7c #155: eliminates
     * 2.00 MiB/tok malloc + O(n log n) full qsort at 1M ctx!). */
    qsa_bscore_t *heap_buf = (has_idx && max_n_kv > budget)
                           ? (qsa_bscore_t *)malloc(516u * sizeof(qsa_bscore_t)) : NULL;
    if (has_idx && max_n_kv > budget && (!sel_buf || !heap_buf)) {
        free(sel_buf);
        free(heap_buf);
        return Q4_ERR_INTERNAL;
    }
    /* Arm 6: Single-dispatch batched GQA-8 dense causal attention during prefill (batch_k >= 4)! */
    const int use_fast_batch_attn = (!use_ref && batch_k >= 4u && max_n_kv <= budget &&
                                     !need_scores && ctx->worker_dq != NULL &&
                                     q4_session_n_workers(ctx->sess) >= 2u);
    if (use_fast_batch_attn) {
        if (has_idx) {
            for (uint32_t t = 0u; t < batch_k; t++) {
                uint32_t pos = pos_start + t;
                int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
                int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
                int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
                int rc = qsa_idx_append(ix, pos, ik_raw + (size_t)t * Q4_QSA_IDX_DIM,
                                        iknw, eps, iknp1, ctx->qsa_inv_freq, pt, ph, pw, is_mr);
                if (rc != Q4_OK) { free(sel_buf); free(heap_buf); return rc; }
            }
        }
        uint64_t ac0 = q4_read_pcycles();
        qsa_attn_batch_job_t bjob;
        bjob.ctx = ctx; bjob.slot = slot; bjob.q_heads = q_heads; bjob.q_full = q_full;
        bjob.v_center = v_center; bjob.pos_start = pos_start; bjob.batch_k = batch_k;
        bjob.scale = scale; bjob.gated_all = gated_all;
        q4_pool_dispatch(ctx->sess, qsa_attn_batch_worker, &bjob);
        if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - ac0;
    } else
    for (uint32_t t = 0u; t < batch_k; t++) {
        uint32_t pos   = pos_start + t;
        uint32_t n_kv  = pos + 1u;
        uint32_t width = budget + (n_kv & 3u);
        if (width > n_kv) width = n_kv;
        if (width > 2052u) width = 2052u;

        if (has_idx) {
            int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
            int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
            int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
            int rc = qsa_idx_append(ix, pos, ik_raw + (size_t)t * Q4_QSA_IDX_DIM,
                                    iknw, eps, iknp1, ctx->qsa_inv_freq, pt, ph, pw, is_mr);
            if (rc != Q4_OK) { free(sel_buf); free(heap_buf); return rc; }
        }

        const uint32_t *sel_ids = NULL;
        uint32_t n_sel = n_kv;

        if (has_idx && (n_kv > width || (t + 1u == batch_k && need_scores))) {
            uint64_t ic0 = q4_read_pcycles();
            int32_t pt = is_mr ? pos_3d[t * 3u + 0u] : (int32_t)pos;
            int32_t ph = is_mr ? pos_3d[t * 3u + 1u] : (int32_t)pos;
            int32_t pw = is_mr ? pos_3d[t * 3u + 2u] : (int32_t)pos;
            float (*qi)[Q4_QSA_IDX_DIM] = (float (*)[Q4_QSA_IDX_DIM])qi_buf;
            const float *iq_t = iq_raw + (size_t)t * 512u;
            q4_rope_neox_sincos_f32(Q4_QSA_ROTARY_DIM, ctx->qsa_inv_freq, pt, ph, pw, is_mr,
                                    rope_c, rope_s, use_ref);
            for (uint32_t ih = 0u; ih < 4u; ih++) {
                q4_rms_norm_f32(qi[ih], iq_t + ih * Q4_QSA_IDX_DIM, iqnw, Q4_QSA_IDX_DIM, eps, iqnp1, 1);
            }
            q4_rope_neox_apply_f32(&qi[0][0], 4u, Q4_QSA_IDX_DIM, Q4_QSA_ROTARY_DIM,
                                   rope_c, rope_s, use_ref);
            uint32_t n_bid = n_kv >> 2;
            uint32_t tail  = n_kv & 3u;
            uint32_t n_blks = n_bid + (tail ? 1u : 0u);
            if (n_blks == 0u) {
                sel_ids = NULL;
                n_sel   = 0u;
                goto qsa_idx_done;
            }
            if (n_kv > width) {
                /* O(n_blks) streaming fixed-K min-heap (K <= 514 blocks for width <= 2052). */
                uint32_t k_cap = ((width + 3u) >> 2) + 1u;
                if (k_cap > 516u) k_cap = 516u;
                if (k_cap > n_blks) k_cap = n_blks;
                uint32_t hsz = 0u;
#ifdef __hexagon__
                if (!use_ref && n_bid > 0u) {
                    /* ROADMAP C3: 4-head register-resident HVX indexer (vmemu, 0 unaligned fallback!) */
                    for (uint32_t b0 = 0u; b0 < n_bid; b0 += 64u) {
                        uint32_t nb = (b0 + 64u <= n_bid) ? 64u : (n_bid - b0);
                        q4_hvx_qsa_idx_score_4h_f32_v81(qi[0],
                            ix->ix_pooled + (size_t)b0 * Q4_QSA_IDX_DIM, nb, sc_chunk);
                        for (uint32_t i = 0u; i < nb; i++) {
                            qsa_bscore_t cand = { sc_chunk[i], b0 + i };
                            qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, cand);
                        }
                    }
                    if (tail != 0u) {
                        float sc_dead = 0.0f;
                        q4_hvx_qsa_idx_score_4h_f32_v81(qi[0], ix->ix_dead, 1u, &sc_dead);
                        qsa_bscore_t cand = { sc_dead + 1e9f, n_bid };
                        qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, cand);
                    }
                } else
#endif
                for (uint32_t b = 0u; b < n_blks; b++) {
                    const float *kb = (b == n_bid) ? ix->ix_dead
                                    : (ix->ix_pooled + (size_t)b * Q4_QSA_IDX_DIM);
                    float sc = 0.0f;
                    for (uint32_t ih = 0u; ih < 4u; ih++) {
                        float d = 0.0f;
                        for (uint32_t k = 0u; k < Q4_QSA_IDX_DIM; k++) d += qi[ih][k] * kb[k];
                        if (isfinite(d) && d > 0.0f) sc += d; /* ReLU, NO 1/sqrt(128)! B4 NaN guard */
                    }
                    if (b == n_bid && tail != 0u) sc += 1e9f;
                    qsa_bscore_t cand = { sc, b };
                    qsa_heap_push_or_replace(heap_buf, &hsz, k_cap, cand);
                }
                qsort(heap_buf, hsz, sizeof(qsa_bscore_t), qsa_cmp_bscore_desc);
                uint32_t out_n = 0u;
                for (uint32_t bi = 0u; bi < hsz && out_n < width; bi++) {
                    uint32_t b = heap_buf[bi].blk;
                    uint32_t start = b * 4u;
                    uint32_t cnt   = (b == n_bid) ? tail : 4u;
                    for (uint32_t c = 0u; c < cnt && out_n < width; c++) {
                        sel_buf[out_n++] = start + c;
                    }
                }
                if (out_n > 1u) {
                    qsort(sel_buf, out_n, sizeof(uint32_t), qsa_cmp_u32_asc);
                }
                sel_ids = (out_n > 0u) ? sel_buf : NULL;
                n_sel   = out_n;
            } else if (t + 1u == batch_k && (ctx->dbg.on_tensor || ctx->dbg.buf)) {
                /* Debug emit path (n_kv <= width <= 2052 -> n_blks <= 513). */
                float   *dbg_sc = (float *)malloc((size_t)n_kv * sizeof(float));
                int32_t *dbg_ix = (int32_t *)malloc((size_t)n_kv * sizeof(int32_t));
                if (dbg_sc && dbg_ix) {
                    for (uint32_t b = 0u; b < n_blks; b++) {
                        const float *kb = (b == n_bid) ? ix->ix_dead
                                        : (ix->ix_pooled + (size_t)b * Q4_QSA_IDX_DIM);
                        float sc = 0.0f;
                        for (uint32_t ih = 0u; ih < 4u; ih++) {
                            float d = 0.0f;
                            for (uint32_t k = 0u; k < Q4_QSA_IDX_DIM; k++) d += qi[ih][k] * kb[k];
                            if (isfinite(d) && d > 0.0f) sc += d;
                        }
                        if (b == n_bid && tail != 0u) sc += 1e9f;
                        uint32_t start = b * 4u;
                        uint32_t cnt   = (b == n_bid && tail != 0u) ? tail : 4u;
                        for (uint32_t c = 0u; c < cnt && start + c < n_kv; c++) {
                            dbg_sc[start + c] = sc;
                            dbg_ix[start + c] = (int32_t)(start + c);
                        }
                    }
                    q4_dbg_emit(ctx, 0u, layer_id, "qsa_indexer_scores",
                                dbg_sc, (size_t)n_kv * sizeof(float));
                    q4_dbg_emit(ctx, Q4_DBG_QSA_IDX_TOPK, layer_id, "qsa_indexer_idx",
                                dbg_ix, (size_t)n_kv * sizeof(int32_t));
                }
                free(dbg_sc);
                free(dbg_ix);
            }
            if (prof) prof->qsa_idx_pcycles += q4_read_pcycles() - ic0;
        }
qsa_idx_done: ;

        uint64_t ac0 = q4_read_pcycles();
        if (!use_ref && ctx->worker_dq != NULL && q4_session_n_workers(ctx->sess) >= 2u) {
            qsa_attn_dispatch_fast(ctx, slot,
                                   q_heads + (size_t)t * 4096u,
                                   q_full  + (size_t)t * 8192u,
                                   v_center, sel_ids, n_sel, scale,
                                   gated_all + (size_t)t * 4096u);
        } else {
            qsa_attn_job_t ajob;
            ajob.ctx       = ctx;
            ajob.slot      = slot;
            ajob.q_heads   = q_heads + (size_t)t * 4096u;
            ajob.q_full    = q_full  + (size_t)t * 8192u;
            ajob.v_center  = v_center;
            ajob.sel_ids   = sel_ids;
            ajob.n_sel     = n_sel;
            ajob.scale     = scale;
            ajob.gated_out = gated_all + (size_t)t * 4096u;
            ajob.use_ref   = use_ref;
            q4_pool_dispatch(ctx->sess, qsa_attn_worker, &ajob);
        }
        if (prof) prof->qsa_attn_pcycles += q4_read_pcycles() - ac0;
    }
    free(heap_buf);
    free(sel_buf);

    /* Restore indexer snapshot on non-mutating verify */
    if (nomut && has_idx) {
        memcpy(ix->ix_tail, ix->snap_tail, sizeof(ix->ix_tail));
        memcpy(ix->ix_dead, ix->snap_dead, sizeof(ix->ix_dead));
        ix->ix_len = ix->snap_len;
    }

    /* 4. Output projection: y_out[K, 2048] = attn_output @ gated_attn_flat */
    c0 = q4_read_pcycles();
    q4_linear_f32(ctx, w_o, gated_all, batch_k, 0u, Q4_HIDDEN_SIZE, step_flags, y_out, Q4_HIDDEN_SIZE);
    if (prof) prof->qsa_proj_pcycles += q4_read_pcycles() - c0;

    q4_dbg_emit(ctx, Q4_DBG_POST_QSA, layer_id, "qsa_out",
                y_out + (size_t)(batch_k - 1u) * Q4_HIDDEN_SIZE,
                Q4_HIDDEN_SIZE * sizeof(float));
    return Q4_OK;
}

int q4_qsa_commit(q4_engine_ctx_t *ctx, uint32_t n_keep) {
    if (!ctx || !ctx->shadow.active || n_keep > ctx->shadow.batch_k) return Q4_ERR_INVALID_ARG;
    const float eps = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const uint64_t qmask = ctx->rm_hdr ? ctx->rm_hdr->qsa_layer_mask : Q4_QSA_LAYER_MASK_DEF;

    for (uint32_t l = 0u; l < Q4_TRUNK_LAYERS; l++) {
        if (!q4_layer_is_qsa(qmask, l)) continue;
        uint32_t slot = (uint32_t)ctx->qsa_slot[l];
        const q4_tensor_view_t *w_ikn = &ctx->layer_t[l][Q4_TID_INDEXER_K_NORM];
        if (!w_ikn->data) continue;
        float iknw[Q4_QSA_IDX_DIM];
        q4_tensor_load_f32(w_ikn, iknw, Q4_QSA_IDX_DIM);
        int iknp1 = qsa_norm_p1(ctx, w_ikn);
        for (uint32_t t = 0u; t < n_keep; t++) {
            uint32_t pos = ctx->shadow.pos_start + t;
            const float *ki = ctx->shadow.qsa_ki
                              + ((size_t)slot * ctx->shadow.max_k + t) * Q4_QSA_IDX_DIM;
            int rc = qsa_idx_append(&ctx->qsa_idx[slot], pos, ki, iknw, eps, iknp1,
                                    ctx->qsa_inv_freq, (int32_t)pos, (int32_t)pos, (int32_t)pos, 0);
            if (rc != Q4_OK) return rc;
        }
    }
    return Q4_OK;
}
