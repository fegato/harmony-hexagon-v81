/* SPDX-License-Identifier: Apache-2.0
 *
 * img_s3_block.c — Fused Ming-Image-0.2-Design / Z-Image S3-DiT Block on
 *                  Hexagon v81/v79 (1 FastRPC call per transformer block).
 *
 * Implements the exact Sandwich-RMSNorm + 4-chunk tanh-gated AdaLN graph:
 *   - Supports BOTH has_adaln == 0 (context_refiner) and has_adaln == 1
 *     (noise_refiner & 30 main S3-DiT layers).
 *   - Strict FP32 modulation: s_* = 1 + scale_*, g_* = tanhf(gate_*)
 *     (fused into pre/post RMSNorm weights once per block -> 0 extra token pass!).
 *   - Supports FP8_E4M3, Q8_G64, W6_G64, W4_G64, BF16 weights, sd.cpp#2074
 *     1/16 o_proj prescaling (zero heap alloc via in-place o_buf/q_buf scaling),
 *     3D interleaved mRoPE, FlashAttention & SageAttention v1 (w/ optional
 *     kv_mask for padded tokens), and split SwiGLU (w1, w3, w2).
 *   - 2-phase scratch arena reuse + automatic QKV/FFN token chunking keeps
 *     peak T1 scratch <= 280 MiB even at 1024x1024 (N_tot = 4352)!
 */

#include "q4_img_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    uint8_t *base;
    size_t   cap;
    size_t   off;
} s3_arena_t;

static float *s3_arena_alloc_f32(s3_arena_t *a, size_t n_floats) {
    size_t bytes = n_floats * sizeof(float);
    size_t off   = (a->off + 127u) & ~(size_t)127u;
    if (off + bytes > a->cap) return NULL;
    float *p = (float *)(a->base + off);
    a->off = off + bytes;
    return p;
}

/* Prepare strict-FP32 effective pre/post norm weights (fused w/ 1+scale & tanh(gate)). */
typedef struct {
    const float *mod;
    const float *attn_norm1;
    const float *attn_norm2;
    const float *ffn_norm1;
    const float *ffn_norm2;
    float       *eff_attn_w1;
    float       *eff_attn_w2;
    float       *eff_ffn_w1;
    float       *eff_ffn_w2;
    uint32_t     H;
    int          has_adaln;
    int          mod_preact;
    int          norm_p1;
} s3_prep_mod_job_t;

static void s3_prep_mod_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_prep_mod_job_t *j = (const s3_prep_mod_job_t *)arg;
    const uint32_t H = j->H;
    for (uint32_t d = wid; d < H; d += nw) {
        float s_msa = 1.0f, g_msa = 1.0f, s_mlp = 1.0f, g_mlp = 1.0f;
        if (j->has_adaln) {
            float m0 = j->mod[0u * H + d];
            float m1 = j->mod[1u * H + d];
            float m2 = j->mod[2u * H + d];
            float m3 = j->mod[3u * H + d];
            if (j->mod_preact) {
                s_msa = m0;
                g_msa = m1;
                s_mlp = m2;
                g_mlp = m3;
            } else {
                s_msa = 1.0f + m0;
                g_msa = tanhf(m1);
                s_mlp = 1.0f + m2;
                g_mlp = tanhf(m3);
            }
        }
        float an1 = j->norm_p1 ? (1.0f + j->attn_norm1[d]) : j->attn_norm1[d];
        float fn1 = j->norm_p1 ? (1.0f + j->ffn_norm1[d])  : j->ffn_norm1[d];
        j->eff_attn_w1[d] = an1 * s_msa;
        j->eff_ffn_w1[d]  = fn1 * s_mlp;
        if (j->attn_norm2) {
            float an2 = j->norm_p1 ? (1.0f + j->attn_norm2[d]) : j->attn_norm2[d];
            j->eff_attn_w2[d] = an2 * g_msa;
        } else {
            j->eff_attn_w2[d] = g_msa;
        }
        if (j->ffn_norm2) {
            float fn2 = j->norm_p1 ? (1.0f + j->ffn_norm2[d]) : j->ffn_norm2[d];
            j->eff_ffn_w2[d] = fn2 * g_mlp;
        } else {
            j->eff_ffn_w2[d] = g_mlp;
        }
    }
}

typedef struct {
    float       *dst;
    const float *src;
    const float *w;
    uint32_t     n_rows;
    uint32_t     d;
    float        eps;
    int          plus_one;
    int          use_ref;
} s3_rmsnorm_job_t;

static void s3_rmsnorm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_rmsnorm_job_t *j = (const s3_rmsnorm_job_t *)arg;
    const float inv_d = 1.0f / (float)j->d;
    for (uint32_t r = wid; r < j->n_rows; r += nw) {
        float       *dr = j->dst + (size_t)r * j->d;
        const float *sr = j->src + (size_t)r * j->d;
#ifdef __hexagon__
        if (!j->use_ref && j->d >= 64u && (j->d & 31u) == 0u &&
            (((uintptr_t)dr | (uintptr_t)sr | (uintptr_t)j->w) & 127u) == 0u) {
            if (j->plus_one) q4_hvx_rmsnorm_p1_f32_v81(dr, sr, j->w, j->d, inv_d, j->eps);
            else             q4_hvx_rmsnorm_f32_v81(dr, sr, j->w, j->d, inv_d, j->eps);
            continue;
        }
#endif
        double ss = 0.0;
        for (uint32_t i = 0u; i < j->d; i++) ss += (double)sr[i] * (double)sr[i];
        float inv = 1.0f / sqrtf((float)(ss / (double)j->d) + j->eps);
        for (uint32_t i = 0u; i < j->d; i++) {
            float wi = j->plus_one ? (1.0f + j->w[i]) : j->w[i];
            dr[i] = sr[i] * inv * wi;
        }
    }
}

typedef struct {
    const float *qkv;
    float       *q;
    float       *k;
    float       *v;
    uint32_t     n_tok;
    uint32_t     H;
} s3_split_qkv_job_t;

static void s3_split_qkv_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_split_qkv_job_t *j = (const s3_split_qkv_job_t *)arg;
    const size_t hb = (size_t)j->H * sizeof(float);
    for (uint32_t t = wid; t < j->n_tok; t += nw) {
        const float *src = j->qkv + (size_t)t * 3u * j->H;
        memcpy(j->q + (size_t)t * j->H, src + 0u * j->H, hb);
        memcpy(j->k + (size_t)t * j->H, src + 1u * j->H, hb);
        memcpy(j->v + (size_t)t * j->H, src + 2u * j->H, hb);
    }
}

typedef struct {
    float       *h1;
    const float *h3;
    uint32_t     n_tok;
    uint32_t     mlp_dim;
    int          use_ref;
} s3_silu_mul_job_t;

static void s3_silu_mul_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_silu_mul_job_t *j = (const s3_silu_mul_job_t *)arg;
    for (uint32_t t = wid; t < j->n_tok; t += nw) {
        float       *g = j->h1 + (size_t)t * j->mlp_dim;
        const float *u = j->h3 + (size_t)t * j->mlp_dim;
#ifdef __hexagon__
        if (!j->use_ref && (j->mlp_dim & 31u) == 0u &&
            (((uintptr_t)g | (uintptr_t)u) & 127u) == 0u) {
            q4_hvx_silu_mul_f32_v81(g, u, j->mlp_dim);
            continue;
        }
#endif
        for (uint32_t i = 0u; i < j->mlp_dim; i++) {
            float gv = g[i];
            g[i] = (gv / (1.0f + expf(-gv))) * u[i];
        }
    }
}

typedef struct {
    float       *acc;
    const float *add;
    uint32_t     n_elems;
    int          use_ref;
} s3_vec_add_job_t;

static void s3_vec_add_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_vec_add_job_t *j = (const s3_vec_add_job_t *)arg;
    uint32_t chunk = ((j->n_elems + nw - 1u) / nw + 31u) & ~31u;
    uint32_t i0 = wid * chunk;
    if (i0 >= j->n_elems) return;
    uint32_t i1 = (i0 + chunk < j->n_elems) ? (i0 + chunk) : j->n_elems;
    uint32_t n  = i1 - i0;
#ifdef __hexagon__
    if (!j->use_ref && (n & 31u) == 0u &&
        (((uintptr_t)(j->acc + i0) | (uintptr_t)(j->add + i0)) & 127u) == 0u) {
        q4_hvx_vec_add_f32_v81(j->acc + i0, j->acc + i0, j->add + i0, n);
        return;
    }
#endif
    for (uint32_t i = i0; i < i1; i++) j->acc[i] += j->add[i];
}

typedef struct {
    float       *buf;
    float        alpha;
    uint32_t     n_elems;
    int          use_ref;
} s3_scale_inplace_job_t;

static void s3_scale_inplace_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_scale_inplace_job_t *j = (const s3_scale_inplace_job_t *)arg;
    uint32_t chunk = ((j->n_elems + nw - 1u) / nw + 31u) & ~31u;
    uint32_t i0 = wid * chunk;
    if (i0 >= j->n_elems) return;
    uint32_t i1 = (i0 + chunk < j->n_elems) ? (i0 + chunk) : j->n_elems;
    uint32_t n  = i1 - i0;
#ifdef __hexagon__
    if (!j->use_ref && (n & 31u) == 0u) {
        q4_hvx_vec_scale_copy_f32_v81(j->buf + i0, j->buf + i0, j->alpha, n);
        return;
    }
#endif
    for (uint32_t i = i0; i < i1; i++) j->buf[i] *= j->alpha;
}

typedef struct {
    float       *Y;
    const float *bias;
    uint32_t     M;
    uint32_t     N;
    int          use_ref;
} s3_bias_add_job_t;

static void s3_bias_add_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_bias_add_job_t *j = (const s3_bias_add_job_t *)arg;
    for (uint32_t m = wid; m < j->M; m += nw) {
        float *ym = j->Y + (size_t)m * j->N;
#ifdef __hexagon__
        if (!j->use_ref && (j->N & 31u) == 0u &&
            (((uintptr_t)ym | (uintptr_t)j->bias) & 127u) == 0u) {
            q4_hvx_vec_add_f32_v81(ym, ym, j->bias, j->N);
            continue;
        }
#endif
        for (uint32_t n = 0u; n < j->N; n++) ym[n] += j->bias[n];
    }
}

typedef struct {
    float       *acc;
    const float *gate;
    const float *y;
    uint32_t     n_tok;
    uint32_t     H;
    int          use_ref;
} s3_gate_res_job_t;

static void s3_gate_res_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_gate_res_job_t *j = (const s3_gate_res_job_t *)arg;
    for (uint32_t t = wid; t < j->n_tok; t += nw) {
        float       *ar = j->acc + (size_t)t * j->H;
        const float *yr = j->y   + (size_t)t * j->H;
#ifdef __hexagon__
        if (!j->use_ref && (j->H & 31u) == 0u) {
            q4_hvx_gate_res_add_f32_v81(ar, j->gate, yr, j->H);
            continue;
        }
#endif
        for (uint32_t d = 0u; d < j->H; d++) ar[d] += j->gate[d] * yr[d];
    }
}

static int s3_run_gemm(q4_img_session_t *sess, const q4_img_weight_ref_t *w,
                       const float *x, float *y, uint32_t m, uint32_t flags) {
    q4_img_gemm_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.w        = *w;
    gp.x_va     = (uint64_t)(uintptr_t)x;
    gp.y_va     = (uint64_t)(uintptr_t)y;
    gp.m_tokens = m;
    gp.y_stride = w->n_rows;
    gp.flags    = flags;
    return q4_img_gemm_run(sess, &gp);
}

int q4_img_s3_block_run(q4_img_session_t *sess, const q4_img_s3_block_params_t *p) {
    if (!sess || !p) return Q4_ERR_INVALID_ARG;
    const uint32_t H     = p->hidden_size;
    const uint32_t M_mlp = p->mlp_dim;
    const uint32_t n_tot = p->n_tot;
    if (H == 0u || (H & 31u) != 0u || M_mlp == 0u || (M_mlp & 31u) != 0u ||
        n_tot == 0u || p->head_dim != 128u || p->n_heads * 128u != H ||
        p->x_va == 0ULL || p->scratch_va == 0ULL ||
        p->attn_norm1_va == 0ULL || p->ffn_norm1_va == 0ULL ||
        (p->has_adaln != 0u && p->mod_va == 0ULL) ||
        p->attn_mode > Q4_IMG_ATTN_PREFIX_KV ||
        p->w_qkv.n_rows != 3u * H || p->w_qkv.k_cols != H ||
        p->w_o.n_rows != H || p->w_o.k_cols != H ||
        p->w_w1.n_rows != M_mlp || p->w_w1.k_cols != H ||
        p->w_w3.n_rows != M_mlp || p->w_w3.k_cols != H ||
        p->w_w2.n_rows != H || p->w_w2.k_cols != M_mlp) {
        return Q4_ERR_INVALID_ARG;
    }

    const float    eps        = (p->norm_eps > 0.0f) ? p->norm_eps : 1.0e-5f;
    const int      use_ref    = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    const int      norm_p1    = (p->flags & Q4_IMG_OP_FLAG_NORM_P1) ? 1 : 0;
    const int      mod_preact = (p->flags & Q4_IMG_S3_FLAG_MOD_PREACT) ? 1 : 0;
    const uint32_t op_f       = use_ref ? Q4_IMG_OP_FLAG_REF_C : 0u;
    const uint32_t attn_f     = op_f | (p->flags & IMG_ATTN_FLAG_SAGE_INT8_QK);

    /* Permanent modulation header inside scratch arena (4 * H floats = 60 KiB at H=3840) */
    s3_arena_t ar = { (uint8_t *)(uintptr_t)p->scratch_va, (size_t)p->scratch_bytes, 0u };
    float *eff_attn_w1 = s3_arena_alloc_f32(&ar, H);
    float *eff_attn_w2 = s3_arena_alloc_f32(&ar, H);
    float *eff_ffn_w1  = s3_arena_alloc_f32(&ar, H);
    float *eff_ffn_w2  = s3_arena_alloc_f32(&ar, H);
    if (!eff_attn_w1 || !eff_attn_w2 || !eff_ffn_w1 || !eff_ffn_w2) {
        return Q4_ERR_INVALID_ARG;
    }
    const size_t phase_base = ar.off;

    s3_prep_mod_job_t pmj;
    pmj.mod         = (const float *)(uintptr_t)p->mod_va;
    pmj.attn_norm1  = (const float *)(uintptr_t)p->attn_norm1_va;
    pmj.attn_norm2  = (const float *)(uintptr_t)p->attn_norm2_va;
    pmj.ffn_norm1   = (const float *)(uintptr_t)p->ffn_norm1_va;
    pmj.ffn_norm2   = (const float *)(uintptr_t)p->ffn_norm2_va;
    pmj.eff_attn_w1 = eff_attn_w1;
    pmj.eff_attn_w2 = eff_attn_w2;
    pmj.eff_ffn_w1  = eff_ffn_w1;
    pmj.eff_ffn_w2  = eff_ffn_w2;
    pmj.H           = H;
    pmj.has_adaln   = (p->has_adaln != 0u) ? 1 : 0;
    pmj.mod_preact  = mod_preact;
    pmj.norm_p1     = norm_p1;
    q4_img_pool_dispatch(sess, s3_prep_mod_worker, &pmj);

    float         *x       = (float         *)(uintptr_t)p->x_va;
    const uint8_t *kv_mask = (const uint8_t *)(uintptr_t)p->kv_mask_va;
    int rc = Q4_OK;

    /* =====================================================================
     * Phase A: Sandwich Pre-Norm -> QKV -> QK-Norm -> 3D mRoPE -> Attention
     *          -> o_proj (1/16 in-place) -> Sandwich Post-Norm + Residual
     * ===================================================================== */
    {
        float *q_buf = s3_arena_alloc_f32(&ar, (size_t)n_tot * H);
        float *k_buf = s3_arena_alloc_f32(&ar, (size_t)n_tot * H);
        float *v_buf = s3_arena_alloc_f32(&ar, (size_t)n_tot * H);
        float *o_buf = s3_arena_alloc_f32(&ar, (size_t)n_tot * H);
        if (!q_buf || !k_buf || !v_buf || !o_buf) return Q4_ERR_INVALID_ARG;

        const size_t qkv_tok_b = (size_t)3u * H * sizeof(float);
        const size_t rem_a     = (ar.cap > ar.off + 128u) ? (ar.cap - ar.off - 128u) : 0u;
        const size_t qkv_cap   = rem_a / qkv_tok_b;
        if (qkv_cap == 0u) return Q4_ERR_INVALID_ARG;
        uint32_t qkv_chunk = (qkv_cap >= (size_t)n_tot) ? n_tot
                           : ((qkv_cap >= 64u) ? (uint32_t)(qkv_cap & ~(size_t)63u)
                                               : (uint32_t)qkv_cap);
        float *qkv_tmp = s3_arena_alloc_f32(&ar, (size_t)qkv_chunk * 3u * H);
        if (!qkv_tmp) return Q4_ERR_INVALID_ARG;

        /* A1. o_buf = RMSNorm(x, attn_norm1 * (1 + scale_msa), eps) */
        s3_rmsnorm_job_t rn = { o_buf, x, eff_attn_w1, n_tot, H, eps, 0, use_ref };
        q4_img_pool_dispatch(sess, s3_rmsnorm_worker, &rn);

        /* A2. QKV GEMM + split into contiguous Q, K, V */
        for (uint32_t t0 = 0u; t0 < n_tot; t0 += qkv_chunk) {
            uint32_t tc = (t0 + qkv_chunk <= n_tot) ? qkv_chunk : (n_tot - t0);
            rc = s3_run_gemm(sess, &p->w_qkv, o_buf + (size_t)t0 * H, qkv_tmp, tc, op_f);
            if (rc != Q4_OK) return rc;
            s3_split_qkv_job_t sj = {
                qkv_tmp,
                q_buf + (size_t)t0 * H,
                k_buf + (size_t)t0 * H,
                v_buf + (size_t)t0 * H,
                tc, H
            };
            q4_img_pool_dispatch(sess, s3_split_qkv_worker, &sj);
        }

        /* A3. QK-RMSNorm (head_dim = 128) */
        if (p->q_norm_va) {
            s3_rmsnorm_job_t qn = {
                q_buf, q_buf, (const float *)(uintptr_t)p->q_norm_va,
                n_tot * p->n_heads, 128u, eps, norm_p1, use_ref
            };
            q4_img_pool_dispatch(sess, s3_rmsnorm_worker, &qn);
        }
        if (p->k_norm_va) {
            s3_rmsnorm_job_t kn = {
                k_buf, k_buf, (const float *)(uintptr_t)p->k_norm_va,
                n_tot * p->n_heads, 128u, eps, norm_p1, use_ref
            };
            q4_img_pool_dispatch(sess, s3_rmsnorm_worker, &kn);
        }

        /* A4. 3D Interleaved mRoPE on Q and K */
        if (p->cos_va && p->sin_va) {
            q4_img_mrope_params_t mp;
            memset(&mp, 0, sizeof(mp));
            mp.cos_va  = p->cos_va;
            mp.sin_va  = p->sin_va;
            mp.n_tok   = n_tot;
            mp.n_heads = p->n_heads;
            mp.is_neox = 0u;
            mp.flags   = op_f;
            mp.x_va    = (uint64_t)(uintptr_t)q_buf;
            rc = q4_img_mrope_run(sess, &mp);
            if (rc != Q4_OK) return rc;
            mp.x_va    = (uint64_t)(uintptr_t)k_buf;
            rc = q4_img_mrope_run(sess, &mp);
            if (rc != Q4_OK) return rc;
        }

        /* A5. FlashAttention / SageAttention v1 (with optional pad kv_mask) */
        q4_img_attn_params_t att;
        memset(&att, 0, sizeof(att));
        att.q_va       = (uint64_t)(uintptr_t)q_buf;
        att.k_va       = (uint64_t)(uintptr_t)k_buf;
        att.v_va       = (uint64_t)(uintptr_t)v_buf;
        att.o_va       = (uint64_t)(uintptr_t)o_buf;
        att.n_q        = n_tot;
        att.n_kv       = n_tot;
        att.n_heads    = p->n_heads;
        att.n_kv_heads = p->n_heads;
        att.head_dim   = 128u;
        att.mode       = p->attn_mode;
        att.flags      = attn_f;
        rc = q4_img_attn_run_masked(sess, &att, kv_mask);
        if (rc != Q4_OK) return rc;

        /* A6. Output proj o_buf -> q_buf (in-place 1/16 prescale avoids cDSP heap alloc!) */
        if ((p->w_o.flags & Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16) != 0u) {
            s3_scale_inplace_job_t sc_in = { o_buf, 0.0625f, n_tot * H, use_ref };
            q4_img_pool_dispatch(sess, s3_scale_inplace_worker, &sc_in);
            q4_img_weight_ref_t w_o_loc = p->w_o;
            w_o_loc.flags     &= ~Q4_IMG_TFLAG_OPROJ_PRESCALE_1_16;
            w_o_loc.bias_va64  = 0ULL;
            rc = s3_run_gemm(sess, &w_o_loc, o_buf, q_buf, n_tot, op_f);
            if (rc != Q4_OK) return rc;
            s3_scale_inplace_job_t sc_out = { q_buf, 16.0f, n_tot * H, use_ref };
            q4_img_pool_dispatch(sess, s3_scale_inplace_worker, &sc_out);
            if (p->w_o.bias_va64 != 0ULL) {
                s3_bias_add_job_t bj = {
                    q_buf, (const float *)(uintptr_t)p->w_o.bias_va64, n_tot, H, use_ref
                };
                q4_img_pool_dispatch(sess, s3_bias_add_worker, &bj);
            }
        } else {
            rc = s3_run_gemm(sess, &p->w_o, o_buf, q_buf, n_tot, op_f);
            if (rc != Q4_OK) return rc;
        }

        /* A7. Sandwich post-norm + gated residual: x += tanh(gate_msa) * RMSNorm(to_out, attn_norm2) */
        if (p->attn_norm2_va != 0ULL) {
            s3_rmsnorm_job_t rn2 = { q_buf, q_buf, eff_attn_w2, n_tot, H, eps, 0, use_ref };
            q4_img_pool_dispatch(sess, s3_rmsnorm_worker, &rn2);
            s3_vec_add_job_t aj = { x, q_buf, n_tot * H, use_ref };
            q4_img_pool_dispatch(sess, s3_vec_add_worker, &aj);
        } else if (p->has_adaln != 0u) {
            s3_gate_res_job_t gj = { x, eff_attn_w2, q_buf, n_tot, H, use_ref };
            q4_img_pool_dispatch(sess, s3_gate_res_worker, &gj);
        } else {
            s3_vec_add_job_t aj = { x, q_buf, n_tot * H, use_ref };
            q4_img_pool_dispatch(sess, s3_vec_add_worker, &aj);
        }
    }

    /* =====================================================================
     * Phase B: Sandwich Pre-Norm -> Split SwiGLU (w1, w3, w2)
     *          -> Sandwich Post-Norm + Residual (reuses full scratch arena!)
     * ===================================================================== */
    {
        ar.off = phase_base;
        const size_t ffn_tok_b = (size_t)(H + 2u * M_mlp) * sizeof(float);
        const size_t rem_b     = (ar.cap > ar.off + 512u) ? (ar.cap - ar.off - 512u) : 0u;
        const size_t ffn_cap   = rem_b / ffn_tok_b;
        if (ffn_cap == 0u) return Q4_ERR_INVALID_ARG;
        uint32_t ffn_chunk = (ffn_cap >= (size_t)n_tot) ? n_tot
                           : ((ffn_cap >= 64u) ? (uint32_t)(ffn_cap & ~(size_t)63u)
                                               : (uint32_t)ffn_cap);

        float *ffn_buf = s3_arena_alloc_f32(&ar, (size_t)ffn_chunk * H);
        float *h1      = s3_arena_alloc_f32(&ar, (size_t)ffn_chunk * M_mlp);
        float *h3      = s3_arena_alloc_f32(&ar, (size_t)ffn_chunk * M_mlp);
        if (!ffn_buf || !h1 || !h3) return Q4_ERR_INVALID_ARG;

        for (uint32_t t0 = 0u; t0 < n_tot; t0 += ffn_chunk) {
            uint32_t tc = (t0 + ffn_chunk <= n_tot) ? ffn_chunk : (n_tot - t0);
            float   *xt = x + (size_t)t0 * H;

            /* B1. ffn_buf = RMSNorm(x, ffn_norm1 * (1 + scale_mlp), eps) */
            s3_rmsnorm_job_t rn1 = { ffn_buf, xt, eff_ffn_w1, tc, H, eps, 0, use_ref };
            q4_img_pool_dispatch(sess, s3_rmsnorm_worker, &rn1);

            /* B2-B3. Split w1 (gate) & w3 (up) projections */
            rc = s3_run_gemm(sess, &p->w_w1, ffn_buf, h1, tc, op_f);
            if (rc != Q4_OK) return rc;
            rc = s3_run_gemm(sess, &p->w_w3, ffn_buf, h3, tc, op_f);
            if (rc != Q4_OK) return rc;

            /* B4. h1 = SiLU(h1) * h3 */
            s3_silu_mul_job_t smj = { h1, h3, tc, M_mlp, use_ref };
            q4_img_pool_dispatch(sess, s3_silu_mul_worker, &smj);

            /* B5. ffn_buf = w2(h1) */
            rc = s3_run_gemm(sess, &p->w_w2, h1, ffn_buf, tc, op_f);
            if (rc != Q4_OK) return rc;

            /* B6. Sandwich post-norm + gated residual: x += tanh(gate_mlp) * RMSNorm(ffn_out, ffn_norm2) */
            if (p->ffn_norm2_va != 0ULL) {
                s3_rmsnorm_job_t rn2 = { ffn_buf, ffn_buf, eff_ffn_w2, tc, H, eps, 0, use_ref };
                q4_img_pool_dispatch(sess, s3_rmsnorm_worker, &rn2);
                s3_vec_add_job_t aj = { xt, ffn_buf, tc * H, use_ref };
                q4_img_pool_dispatch(sess, s3_vec_add_worker, &aj);
            } else if (p->has_adaln != 0u) {
                s3_gate_res_job_t gj = { xt, eff_ffn_w2, ffn_buf, tc, H, use_ref };
                q4_img_pool_dispatch(sess, s3_gate_res_worker, &gj);
            } else {
                s3_vec_add_job_t aj = { xt, ffn_buf, tc * H, use_ref };
                q4_img_pool_dispatch(sess, s3_vec_add_worker, &aj);
            }
        }
    }

    return Q4_OK;
}
