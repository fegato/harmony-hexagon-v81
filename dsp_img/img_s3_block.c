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
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
extern void *memalign(size_t alignment, size_t size);
_Static_assert(offsetof(q4_img_rnres_out_arg_t, dst)      == 0u,  "rnres dst offset");
_Static_assert(offsetof(q4_img_rnres_out_arg_t, x_in)     == 4u,  "rnres x_in offset");
_Static_assert(offsetof(q4_img_rnres_out_arg_t, y_in)     == 8u,  "rnres y_in offset");
_Static_assert(offsetof(q4_img_rnres_out_arg_t, eff_w)    == 12u, "rnres eff_w offset");
_Static_assert(offsetof(q4_img_rnres_out_arg_t, d_mult32) == 16u, "rnres d_mult32 offset");
_Static_assert(offsetof(q4_img_rnres_out_arg_t, inv_d)    == 20u, "rnres inv_d offset");
_Static_assert(offsetof(q4_img_rnres_out_arg_t, eps)      == 24u, "rnres eps offset");
#endif

static void *s3_alloc_aligned(size_t align, size_t bytes) {
    if (align == 0u || (align & (align - 1u)) != 0u) return NULL;
    if (bytes == 0u) bytes = align;
    size_t sz = 0u;
    if (!q4_img_align_size(bytes, align, &sz)) return NULL;
#ifdef __hexagon__
    void *p = memalign(align, sz);
    return p;
#else
    void *p = NULL;
    if (posix_memalign(&p, align, sz) != 0) return NULL;
    return p;
#endif
}

typedef struct {
    uint8_t *base;
    size_t   cap;
    size_t   off;
} s3_arena_t;

static float *s3_arena_alloc_f32(s3_arena_t *a, size_t n_floats) {
    size_t bytes = 0u, off = 0u;
    if (!a || !q4_img_mul_size(n_floats, sizeof(float), &bytes)) return NULL;
    if (!q4_img_align_size(a->off, 128u, &off)) return NULL;
    if (off > a->cap || bytes > a->cap - off) return NULL;
    float *p = (float *)(a->base + off);
    a->off = off + bytes;
    return p;
}

static float *s3_arena_alloc_f32_2d(s3_arena_t *a, size_t n_a, size_t n_b) {
    size_t ne = 0u;
    if (!q4_img_mul_size(n_a, n_b, &ne)) return NULL;
    return s3_arena_alloc_f32(a, ne);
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
#ifdef __hexagon__
    const float inv_d = 1.0f / (float)j->d;
#endif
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
    float       *dst;
    const float *x_in;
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
#ifdef __hexagon__
    uint32_t n  = i1 - i0;
    if (!j->use_ref && (n & 31u) == 0u &&
        (((uintptr_t)(j->dst + i0) | (uintptr_t)(j->x_in + i0) |
          (uintptr_t)(j->add + i0)) & 127u) == 0u) {
        q4_hvx_vec_add_f32_v81(j->dst + i0, j->x_in + i0, j->add + i0, n);
        return;
    }
#endif
    for (uint32_t i = i0; i < i1; i++) j->dst[i] = j->x_in[i] + j->add[i];
}

typedef struct {
    float       *dst;
    const float *src;
    uint32_t     n_elems;
    int          use_ref;
} s3_copy_f32_job_t;

static void s3_copy_f32_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_copy_f32_job_t *j = (const s3_copy_f32_job_t *)arg;
    uint32_t chunk = ((j->n_elems + nw - 1u) / nw + 31u) & ~31u;
    uint32_t i0 = wid * chunk;
    if (i0 >= j->n_elems) return;
    uint32_t i1 = (i0 + chunk < j->n_elems) ? (i0 + chunk) : j->n_elems;
    uint32_t n  = i1 - i0;
#ifdef __hexagon__
    if (!j->use_ref && (n & 31u) == 0u) {
        q4_img_hvx_copy_f32_v81(j->dst + i0, j->src + i0, n);
        return;
    }
#endif
    memcpy(j->dst + i0, j->src + i0, (size_t)n * sizeof(float));
}

typedef struct {
    float    *dst;
    uint32_t  n_elems;
    int       use_ref;
} s3_zero_f32_job_t;

static void s3_zero_f32_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_zero_f32_job_t *j = (const s3_zero_f32_job_t *)arg;
    uint32_t chunk = ((j->n_elems + nw - 1u) / nw + 31u) & ~31u;
    uint32_t i0 = wid * chunk;
    if (i0 >= j->n_elems) return;
    uint32_t i1 = (i0 + chunk < j->n_elems) ? (i0 + chunk) : j->n_elems;
    uint32_t n  = i1 - i0;
#ifdef __hexagon__
    if (!j->use_ref && (n & 31u) == 0u) {
        q4_img_hvx_zero_f32_v81(j->dst + i0, n);
        return;
    }
#endif
    memset(j->dst + i0, 0, (size_t)n * sizeof(float));
}

typedef struct {
    float         *x;
    const uint8_t *kv_mask;
    uint32_t       n_tot;
    uint32_t       H;
    int            use_ref;
} s3_zero_masked_job_t;

static void s3_zero_masked_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_zero_masked_job_t *j = (const s3_zero_masked_job_t *)arg;
    for (uint32_t t = wid; t < j->n_tot; t += nw) {
        if (j->kv_mask[t]) continue;
        float *xt = j->x + (size_t)t * j->H;
#ifdef __hexagon__
        if (!j->use_ref && (j->H & 31u) == 0u) {
            q4_img_hvx_zero_f32_v81(xt, j->H);
            continue;
        }
#endif
        memset(xt, 0, (size_t)j->H * sizeof(float));
    }
}

typedef struct {
    float       *x;
    const float *w;
    uint32_t     n_heads;
    float        eps;
    uint32_t     plus_one;
    int          use_ref;
} s3_qk_norm_job_t;

static void s3_qk_norm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_qk_norm_job_t *j = (const s3_qk_norm_job_t *)arg;
    const uint32_t hpw = (j->n_heads + nw - 1u) / nw;
    const uint32_t h0  = wid * hpw;
    if (h0 >= j->n_heads) return;
    const uint32_t h1  = (h0 + hpw < j->n_heads) ? (h0 + hpw) : j->n_heads;
#ifdef __hexagon__
    const uint32_t cnt = h1 - h0;
    if (!j->use_ref) {
        q4_img_hvx_qk_rmsnorm_hd128_f32_v81(j->x + (size_t)h0 * 128u, j->w,
                                            cnt, j->eps, j->plus_one);
        return;
    }
#endif
    for (uint32_t h = h0; h < h1; h++) {
        float *xr = j->x + (size_t)h * 128u;
        double ss = 0.0;
        for (uint32_t i = 0u; i < 128u; i++) ss += (double)xr[i] * (double)xr[i];
        float inv = 1.0f / sqrtf((float)(ss / 128.0) + j->eps);
        for (uint32_t i = 0u; i < 128u; i++) {
            float wi = j->plus_one ? (1.0f + j->w[i]) : j->w[i];
            xr[i] = xr[i] * inv * wi;
        }
    }
}

typedef struct {
    float       *dst;
    const float *x_in;
    const float *y_in;
    const float *eff_w;
    uint32_t     n_rows;
    uint32_t     d;
    float        eps;
    int          use_ref;
} s3_rmsnorm_res_job_t;

static void s3_rmsnorm_res_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_rmsnorm_res_job_t *j = (const s3_rmsnorm_res_job_t *)arg;
#ifdef __hexagon__
    const float inv_d = 1.0f / (float)j->d;
#endif
    for (uint32_t r = wid; r < j->n_rows; r += nw) {
        float       *dr = j->dst  + (size_t)r * j->d;
        const float *xr = j->x_in + (size_t)r * j->d;
        const float *yr = j->y_in + (size_t)r * j->d;
#ifdef __hexagon__
        if (!j->use_ref && j->d >= 32u && (j->d & 31u) == 0u) {
            if (dr == xr) {
                q4_img_hvx_rmsnorm_res_add_f32_v81(dr, yr, j->eff_w, j->d, inv_d, j->eps);
            } else {
                q4_img_rnres_out_arg_t ra = { dr, xr, yr, j->eff_w, j->d, inv_d, j->eps };
                q4_img_hvx_rmsnorm_res_add_out_f32_v81(&ra);
            }
            continue;
        }
#endif
        double ss = 0.0;
        for (uint32_t i = 0u; i < j->d; i++) ss += (double)yr[i] * (double)yr[i];
        float inv = 1.0f / sqrtf((float)(ss / (double)j->d) + j->eps);
        for (uint32_t i = 0u; i < j->d; i++) dr[i] = xr[i] + yr[i] * inv * j->eff_w[i];
    }
}

typedef struct {
    float       *dst;
    const float *x_in;
    const float *gate;
    const float *y;
    uint32_t     n_tok;
    uint32_t     H;
    int          use_ref;
} s3_gate_res_job_t;

static void s3_gate_res_worker(void *arg, uint32_t wid, uint32_t nw) {
    const s3_gate_res_job_t *j = (const s3_gate_res_job_t *)arg;
    for (uint32_t t = wid; t < j->n_tok; t += nw) {
        float       *dr = j->dst  + (size_t)t * j->H;
        const float *xr = j->x_in + (size_t)t * j->H;
        const float *yr = j->y    + (size_t)t * j->H;
#ifdef __hexagon__
        if (!j->use_ref && (j->H & 31u) == 0u) {
            if (dr == xr) {
                q4_hvx_gate_res_add_f32_v81(dr, j->gate, yr, j->H);
            } else {
                q4_img_hvx_gate_res_add_out_f32_v81(dr, xr, j->gate, yr, j->H);
            }
            continue;
        }
#endif
        for (uint32_t d = 0u; d < j->H; d++) dr[d] = xr[d] + j->gate[d] * yr[d];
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

static int s3_run_gemm_split3(q4_img_session_t *sess, const q4_img_weight_ref_t *w,
                              const float *x, float *y0, float *y1, float *y2,
                              uint32_t seg_n, uint32_t m, uint32_t flags) {
    q4_img_gemm_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.w        = *w;
    gp.x_va     = (uint64_t)(uintptr_t)x;
    gp.m_tokens = m;
    gp.y_stride = w->n_rows;
    gp.flags    = flags;
    return q4_img_gemm_run_split3(sess, &gp, y0, y1, y2, seg_n);
}

int q4_img_s3_block_run(q4_img_session_t *sess, const q4_img_s3_block_params_t *p) {
    if (!sess || !p) return Q4_ERR_INVALID_ARG;
    if (__builtin_expect(q4_img_session_is_yielded(sess) != 0, 0)) return Q4_ERR_OOM_VTCM;
    const uint32_t H     = p->hidden_size;
    const uint32_t M_mlp = p->mlp_dim;
    const uint32_t n_tot = p->n_tot;
    if (H == 0u || (H & 31u) != 0u || M_mlp == 0u || (M_mlp & 31u) != 0u ||
        n_tot == 0u || p->head_dim != 128u ||
        (uint64_t)p->n_heads * 128ULL != (uint64_t)H ||
        n_tot > UINT32_MAX / H || n_tot > UINT32_MAX / p->n_heads ||
        p->x_va == 0ULL || p->scratch_va == 0ULL ||
        p->attn_norm1_va == 0ULL || p->ffn_norm1_va == 0ULL ||
        (p->has_adaln != 0u && p->mod_va == 0ULL) ||
        p->attn_mode > Q4_IMG_ATTN_PREFIX_KV ||
        (uint64_t)p->w_qkv.n_rows != 3ULL * (uint64_t)H || p->w_qkv.k_cols != H ||
        p->w_o.n_rows != H || p->w_o.k_cols != H ||
        p->w_w1.n_rows != M_mlp || p->w_w1.k_cols != H ||
        p->w_w3.n_rows != M_mlp || p->w_w3.k_cols != H ||
        p->w_w2.n_rows != H || p->w_w2.k_cols != M_mlp) {
        return Q4_ERR_INVALID_ARG;
    }
    size_t x_bytes = 0u;
    if (!q4_img_f32_bytes(n_tot, H, &x_bytes)) {
        return Q4_ERR_INVALID_ARG;
    }

    const float    eps        = (p->norm_eps > 0.0f) ? p->norm_eps : 1.0e-5f;
    const int      use_ref    = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    const int      norm_p1    = (p->flags & Q4_IMG_OP_FLAG_NORM_P1) ? 1 : 0;
    const int      mod_preact = (p->flags & Q4_IMG_S3_FLAG_MOD_PREACT) ? 1 : 0;
    const uint32_t op_f       = use_ref ? Q4_IMG_OP_FLAG_REF_C : 0u;
    const uint32_t attn_f     = op_f | (p->flags & IMG_ATTN_FLAG_SAGE_INT8_QK);

    /* Permanent modulation header inside scratch arena (4 * H floats = 60 KiB at H=3840) */
    const size_t scr_cap = ((uint64_t)p->scratch_bytes > (uint64_t)SIZE_MAX)
                         ? SIZE_MAX : (size_t)p->scratch_bytes;
    s3_arena_t ar = { (uint8_t *)(uintptr_t)p->scratch_va, scr_cap, 0u };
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

    float         *x           = (float         *)(uintptr_t)p->x_va;
    const uint8_t *kv_mask     = (const uint8_t *)(uintptr_t)p->kv_mask_va;
    float         *x_work      = NULL;
    float         *x_work_heap = NULL;
    size_t         phase_b_off;
    int            rc          = Q4_OK;

    const int fuse_swiglu = ((p->w_w3.qtype == Q4_IMG_QT_FP8_E4M3 ||
                              p->w_w3.qtype == Q4_QT_HVX_Q8_G64   ||
                              p->w_w3.qtype == Q4_QT_BF16         ||
                              p->w_w3.qtype == Q4_QT_F32) &&
                             !(p->w_w3.flags & Q4_IMG_TFLAG_HAS_SVD_LOWRANK)) ? 1 : 0;
    size_t ffn_tok_floats = 0u, ffn_tok_b = 0u;
    if (!q4_img_mul_size(fuse_swiglu ? 1u : 2u, (size_t)M_mlp, &ffn_tok_floats) ||
        !q4_img_add_size((size_t)H, ffn_tok_floats, &ffn_tok_floats) ||
        !q4_img_mul_size(ffn_tok_floats, sizeof(float), &ffn_tok_b) ||
        ffn_tok_b == 0u) {
        return Q4_ERR_INVALID_ARG;
    }

    /* =====================================================================
     * Phase A: Sandwich Pre-Norm -> QKV -> QK-Norm -> 3D mRoPE -> Attention
     *          -> o_proj (1/16 in-place) -> Sandwich Post-Norm + Residual
     *
     * Allocate k_buf first at phase_base so once A6 finishes (k_buf dead,
     * q_buf holds o_proj), k_buf can serve as atomic x_work across Phase B
     * (0 extra scratch bytes; aligned heap fallback only if scratch is too tight).
     * ===================================================================== */
    if (__builtin_expect(q4_img_session_should_yield(sess) != 0, 0)) {
        return Q4_IMG_ERR_PREEMPTED;
    }
    {
        float *k_buf = s3_arena_alloc_f32_2d(&ar, (size_t)n_tot, (size_t)H);
        const size_t after_k_off = ar.off;
        float *v_buf = s3_arena_alloc_f32_2d(&ar, (size_t)n_tot, (size_t)H);
        float *o_buf = s3_arena_alloc_f32_2d(&ar, (size_t)n_tot, (size_t)H);
        float *q_buf = s3_arena_alloc_f32_2d(&ar, (size_t)n_tot, (size_t)H);
        if (!k_buf || !v_buf || !o_buf || !q_buf) return Q4_ERR_INVALID_ARG;

        /* A1. o_buf = RMSNorm(x, attn_norm1 * (1 + scale_msa), eps) */
        s3_rmsnorm_job_t rn = { o_buf, x, eff_attn_w1, n_tot, H, eps, 0, use_ref };
        q4_img_pool_dispatch(sess, s3_rmsnorm_worker, &rn);

        /* A2. Zero-temp fused QKV GEMM directly into contiguous Q, K, V */
        rc = s3_run_gemm_split3(sess, &p->w_qkv, o_buf, q_buf, k_buf, v_buf, H, n_tot, op_f);
        if (rc != Q4_OK) return rc;

        /* A3. Batched 128-dim QK-RMSNorm (hoists w[0..127] once in HVX regs!) */
        if (p->q_norm_va) {
            s3_qk_norm_job_t qn = {
                q_buf, (const float *)(uintptr_t)p->q_norm_va,
                n_tot * p->n_heads, eps, (uint32_t)norm_p1, use_ref
            };
            q4_img_pool_dispatch(sess, s3_qk_norm_worker, &qn);
        }
        if (p->k_norm_va) {
            s3_qk_norm_job_t kn = {
                k_buf, (const float *)(uintptr_t)p->k_norm_va,
                n_tot * p->n_heads, eps, (uint32_t)norm_p1, use_ref
            };
            q4_img_pool_dispatch(sess, s3_qk_norm_worker, &kn);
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
        if (__builtin_expect(q4_img_session_should_yield(sess) != 0, 0)) {
            return Q4_IMG_ERR_PREEMPTED;
        }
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

        /* A6. Output proj o_buf -> q_buf (1/16 prescale, *16 & bias ALL L1D-fused in img_gemm!) */
        rc = s3_run_gemm(sess, &p->w_o, o_buf, q_buf, n_tot, op_f);
        if (rc != Q4_OK) return rc;

        /* Stage atomic x_work (k_buf is dead & disjoint from q_buf and x). */
        const size_t rem_after_k = (ar.cap > after_k_off && ar.cap - after_k_off > 512u)
                                 ? (ar.cap - after_k_off - 512u) : 0u;
        if (rem_after_k >= ffn_tok_b) {
            x_work      = k_buf;
            phase_b_off = after_k_off;
        } else {
            x_work_heap = (float *)s3_alloc_aligned(128u, x_bytes);
            if (!x_work_heap) return Q4_ERR_INTERNAL;
            x_work      = x_work_heap;
            phase_b_off = phase_base;
        }

        /* A7. Out-of-place fused Sandwich post-norm + gated residual (x_work = x + delta):
         *     Eliminates 1st 18.75..63.75 MiB single-threaded scalar memcpy(x_work, x)
         *     while keeping caller x 100% untouched on preemption or error! */
        if (p->attn_norm2_va != 0ULL) {
            s3_rmsnorm_res_job_t rr = { x_work, x, q_buf, eff_attn_w2, n_tot, H, eps, use_ref };
            q4_img_pool_dispatch(sess, s3_rmsnorm_res_worker, &rr);
        } else if (p->has_adaln != 0u) {
            s3_gate_res_job_t gj = { x_work, x, eff_attn_w2, q_buf, n_tot, H, use_ref };
            q4_img_pool_dispatch(sess, s3_gate_res_worker, &gj);
        } else {
            s3_vec_add_job_t aj = { x_work, x, q_buf, n_tot * H, use_ref };
            q4_img_pool_dispatch(sess, s3_vec_add_worker, &aj);
        }
    }

    /* =====================================================================
     * Phase B: Sandwich Pre-Norm -> Fused In-Place SwiGLU (w1, w3, w2)
     *          -> Fused Sandwich Post-Norm + Residual
     *
     * On single-chunk Phase B (ffn_chunk >= n_tot, 100% of 512x512 blocks),
     * B6 has zero error/yield paths after B5 returns Q4_OK, so B6 writes
     * directly out-of-place from x_work into x (eliminating 2nd memcpy too!).
     * On multi-chunk Phase B (1024x1024), B6 updates x_work and commits via
     * 8-thread HVX vector copy only after ALL chunks complete with Q4_OK.
     * ===================================================================== */
    int committed_direct = 0;
    {
        ar.off = phase_b_off;
        const size_t rem_b   = (ar.cap > ar.off && ar.cap - ar.off > 512u)
                             ? (ar.cap - ar.off - 512u) : 0u;
        const size_t ffn_cap = rem_b / ffn_tok_b;
        if (ffn_cap == 0u) {
            free(x_work_heap);
            return Q4_ERR_INVALID_ARG;
        }
        uint32_t ffn_chunk;
        if (ffn_cap >= (size_t)n_tot) {
            ffn_chunk = n_tot;
        } else {
            uint32_t n_c = (uint32_t)(((size_t)n_tot + ffn_cap - 1u) / ffn_cap);
            uint32_t bal = (n_tot + n_c - 1u) / n_c;
            bal = (bal + 31u) & ~31u;
            if ((size_t)bal > ffn_cap) {
                bal = (ffn_cap >= 32u) ? (uint32_t)(ffn_cap & ~(size_t)31u)
                                       : (uint32_t)ffn_cap;
            }
            ffn_chunk = bal;
        }
        const int single_chunk_b = (ffn_chunk >= n_tot) ? 1 : 0;

        float *ffn_buf = s3_arena_alloc_f32_2d(&ar, (size_t)ffn_chunk, (size_t)H);
        float *h1      = s3_arena_alloc_f32_2d(&ar, (size_t)ffn_chunk, (size_t)M_mlp);
        float *h3      = fuse_swiglu ? NULL : s3_arena_alloc_f32_2d(&ar, (size_t)ffn_chunk, (size_t)M_mlp);
        if (!ffn_buf || !h1 || (!fuse_swiglu && !h3)) {
            free(x_work_heap);
            return Q4_ERR_INVALID_ARG;
        }

        for (uint32_t t0 = 0u; t0 < n_tot; t0 += ffn_chunk) {
            if (__builtin_expect(q4_img_session_should_yield(sess) != 0, 0)) {
                free(x_work_heap);
                return Q4_IMG_ERR_PREEMPTED;
            }
            uint32_t tc = (t0 + ffn_chunk <= n_tot) ? ffn_chunk : (n_tot - t0);
            float   *xt = x_work + (size_t)t0 * H;

            /* B1. ffn_buf = RMSNorm(x_work, ffn_norm1 * (1 + scale_mlp), eps) */
            s3_rmsnorm_job_t rn1 = { ffn_buf, xt, eff_ffn_w1, tc, H, eps, 0, use_ref };
            q4_img_pool_dispatch(sess, s3_rmsnorm_worker, &rn1);

            /* B2-B4. Shared-activation Gate (w1) + Up*SiLU(gate) (w3) via q4_img_gemm_run_multi! */
            {
                q4_img_gemm_multi_out_t ffn_outs[2];
                memset(ffn_outs, 0, sizeof(ffn_outs));
                ffn_outs[0].w              = p->w_w1;
                ffn_outs[0].y              = h1;
                ffn_outs[0].y_stride       = M_mlp;
                ffn_outs[0].epilogue_mul   = 1.0f;
                ffn_outs[1].w              = p->w_w3;
                ffn_outs[1].y              = fuse_swiglu ? h1 : h3;
                ffn_outs[1].y_stride       = M_mlp;
                ffn_outs[1].swiglu_inplace = fuse_swiglu;
                ffn_outs[1].epilogue_mul   = 1.0f;
                rc = q4_img_gemm_run_multi(sess, ffn_buf, tc, ffn_outs, 2u, op_f);
                if (rc != Q4_OK) {
                    free(x_work_heap);
                    return rc;
                }
                if (!fuse_swiglu) {
                    s3_silu_mul_job_t smj = { h1, h3, tc, M_mlp, use_ref };
                    q4_img_pool_dispatch(sess, s3_silu_mul_worker, &smj);
                }
            }

            /* B5. ffn_buf = w2(h1) */
            rc = s3_run_gemm(sess, &p->w_w2, h1, ffn_buf, tc, op_f);
            if (rc != Q4_OK) {
                free(x_work_heap);
                return rc;
            }

            /* B6. Fused Sandwich post-norm + gated residual */
            float *b6_dst = single_chunk_b ? (x + (size_t)t0 * H) : xt;
            if (p->ffn_norm2_va != 0ULL) {
                s3_rmsnorm_res_job_t rr = { b6_dst, xt, ffn_buf, eff_ffn_w2, tc, H, eps, use_ref };
                q4_img_pool_dispatch(sess, s3_rmsnorm_res_worker, &rr);
            } else if (p->has_adaln != 0u) {
                s3_gate_res_job_t gj = { b6_dst, xt, eff_ffn_w2, ffn_buf, tc, H, use_ref };
                q4_img_pool_dispatch(sess, s3_gate_res_worker, &gj);
            } else {
                s3_vec_add_job_t aj = { b6_dst, xt, ffn_buf, tc * H, use_ref };
                q4_img_pool_dispatch(sess, s3_vec_add_worker, &aj);
            }
        }
        committed_direct = single_chunk_b;
    }

    /* Atomic multi-chunk commit via 8-thread HVX vector copy when Phase B used >1 chunk. */
    if (!committed_direct) {
        s3_copy_f32_job_t cj = { x, x_work, n_tot * H, use_ref };
        q4_img_pool_dispatch(sess, s3_copy_f32_worker, &cj);
    }
    /* Optional DSP-side masked-row zeroing (avoids host<->DSP L2 ping-pong between layers!). */
    if ((p->flags & Q4_IMG_BLK_FLAG_ZERO_MASKED_X) != 0u && kv_mask != NULL) {
        s3_zero_masked_job_t zj = { x, kv_mask, n_tot, H, use_ref };
        q4_img_pool_dispatch(sess, s3_zero_masked_worker, &zj);
    }
    free(x_work_heap);
    return Q4_OK;
}

/* =========================================================================
 * Wave v1.5.2 (#1179) Fused Contiguous MoE Super-Chunk (Ming BailingMoeV2 TE)
 * ========================================================================= */

typedef struct {
    const float    *x;
    float          *batch_x;
    const uint32_t *tok_idx;
    uint32_t        tc;
    uint32_t        H;
    int             use_ref;
} moe_gather_job_t;

static void moe_gather_worker(void *arg, uint32_t wid, uint32_t nw) {
    const moe_gather_job_t *j = (const moe_gather_job_t *)arg;
    for (uint32_t i = wid; i < j->tc; i += nw) {
        const uint32_t tidx = j->tok_idx[i];
        float       *dst = j->batch_x + (size_t)i * j->H;
        const float *src = j->x       + (size_t)tidx * j->H;
#ifdef __hexagon__
        if (!j->use_ref && (j->H & 31u) == 0u) {
            q4_img_hvx_copy_f32_v81(dst, src, j->H);
            continue;
        }
#endif
        memcpy(dst, src, (size_t)j->H * sizeof(float));
    }
}

typedef struct {
    float          *y;
    const float    *ey;
    const uint32_t *tok_idx;
    const float    *tok_w;
    uint32_t        tc;
    uint32_t        H;
    int             use_ref;
} moe_scatter_job_t;

/* Split along output dim H (mult-32): 100% race-free even with duplicate tok_idx! */
static void moe_scatter_worker(void *arg, uint32_t wid, uint32_t nw) {
    const moe_scatter_job_t *j = (const moe_scatter_job_t *)arg;
    const uint32_t chunk = ((j->H + nw - 1u) / nw + 31u) & ~31u;
    const uint32_t d0 = wid * chunk;
    if (d0 >= j->H) return;
    const uint32_t d1   = (d0 + chunk < j->H) ? (d0 + chunk) : j->H;
    const uint32_t dcnt = d1 - d0;
    for (uint32_t i = 0u; i < j->tc; i++) {
        float       *yt = j->y  + (size_t)j->tok_idx[i] * j->H + d0;
        const float *er = j->ey + (size_t)i * j->H + d0;
        const float  wi = j->tok_w[i];
#ifdef __hexagon__
        if (!j->use_ref && (dcnt & 31u) == 0u &&
            (((uintptr_t)yt | (uintptr_t)er) & 127u) == 0u) {
            q4_hvx_vec_axpy_f32_v81(yt, er, wi, dcnt);
            continue;
        }
#endif
        for (uint32_t d = 0u; d < dcnt; d++) yt[d] += wi * er[d];
    }
}

int q4_img_moe_chunk_run(q4_img_session_t *sess, const q4_img_moe_chunk_params_t *p) {
    if (!sess || !p || p->n_tok == 0u || p->hidden_size == 0u || (p->hidden_size & 31u) != 0u ||
        p->inter_dim == 0u || (p->inter_dim & 31u) != 0u ||
        p->n_experts == 0u || p->n_experts > 256u ||
        p->x_va == 0ULL || p->y_va == 0ULL || p->slab_va64 == 0ULL ||
        p->exp_meta_va == 0ULL || p->scratch_va == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }
    if (__builtin_expect(q4_img_session_is_yielded(sess) != 0, 0)) return Q4_ERR_OOM_VTCM;

    const uint32_t H       = p->hidden_size;
    const uint32_t I       = p->inter_dim;
    const int      use_ref = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    const uint32_t op_f    = use_ref ? Q4_IMG_OP_FLAG_REF_C : 0u;

    const float                 *x       = (const float                 *)(uintptr_t)p->x_va;
    float                       *y       = (float                       *)(uintptr_t)p->y_va;
    const q4_img_moe_exp_desc_t *em      = (const q4_img_moe_exp_desc_t *)(uintptr_t)p->exp_meta_va;
    const uint32_t              *tok_idx = (const uint32_t              *)(uintptr_t)p->tok_idx_va;
    const float                 *tok_w   = (const float                 *)(uintptr_t)p->tok_w_va;

    size_t xy_bytes = 0u;
    if (!q4_img_f32_bytes(p->n_tok, H, &xy_bytes)) {
        return Q4_ERR_INVALID_ARG;
    }

    if (p->total_pairs == 0u) {
        if ((p->flags & Q4_IMG_OP_FLAG_ACCUM_Y) == 0u) {
            memset(y, 0, xy_bytes);
        }
        return Q4_OK;
    }
    if (!tok_idx || !tok_w) return Q4_ERR_INVALID_ARG;

    uint32_t max_pc = 0u;
    for (uint32_t e = 0u; e < p->n_experts; e++) {
        if (em[e].pair_count == 0u) continue;
        if (em[e].pair_offset > p->total_pairs ||
            em[e].pair_count  > p->total_pairs - em[e].pair_offset) {
            return Q4_ERR_INVALID_ARG;
        }
        if (em[e].pair_count > max_pc) max_pc = em[e].pair_count;
    }
    if (max_pc == 0u) {
        if ((p->flags & Q4_IMG_OP_FLAG_ACCUM_Y) == 0u) {
            memset(y, 0, xy_bytes);
        }
        return Q4_OK;
    }
    for (uint32_t i = 0u; i < p->total_pairs; i++) {
        if (tok_idx[i] >= p->n_tok) return Q4_ERR_INVALID_ARG;
    }

    const int fuse_swiglu = (p->qtype == Q4_IMG_QT_FP8_E4M3 ||
                             (p->qtype == Q4_QT_HVX_Q8_G64 && p->layout_mode == Q4_LAYOUT_ROW_MAJOR) ||
                             p->qtype == Q4_QT_BF16         ||
                             p->qtype == Q4_QT_F32) ? 1 : 0;
    /* ey reuses batch_x after gate+up finish -> needs ONLY (H + (1 or 2)*I)*4 B per token! */
    size_t tok_floats = 0u, tok_bytes = 0u;
    if (!q4_img_mul_size(fuse_swiglu ? 1u : 2u, (size_t)I, &tok_floats) ||
        !q4_img_add_size((size_t)H, tok_floats, &tok_floats) ||
        !q4_img_mul_size(tok_floats, sizeof(float), &tok_bytes) ||
        tok_bytes == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    const size_t scr_cap = ((uint64_t)p->scratch_bytes > (uint64_t)SIZE_MAX)
                         ? SIZE_MAX : (size_t)p->scratch_bytes;
    s3_arena_t ar = { (uint8_t *)(uintptr_t)p->scratch_va, scr_cap, 0u };

    /* Atomic scratch-then-commit accumulator y_work: never mutate caller y until all
     * experts complete with Q4_OK (prevents double-accumulation on mid-chunk preemption). */
    float *y_work      = NULL;
    float *y_work_heap = NULL;
    size_t xy_aligned  = 0u, need_with_y = 0u;
    if (q4_img_align_size(xy_bytes, 128u, &xy_aligned) &&
        q4_img_add_size(xy_aligned, tok_bytes, &need_with_y) &&
        q4_img_add_size(need_with_y, 512u, &need_with_y) &&
        ar.cap >= need_with_y) {
        y_work = s3_arena_alloc_f32_2d(&ar, (size_t)p->n_tok, (size_t)H);
    }
    if (!y_work) {
        y_work_heap = (float *)s3_alloc_aligned(128u, xy_bytes);
        if (!y_work_heap) return Q4_ERR_INTERNAL;
        y_work = y_work_heap;
    }

    const size_t avail_b = (ar.cap > ar.off && ar.cap - ar.off > 512u)
                         ? (ar.cap - ar.off - 512u) : 0u;
    size_t chunk_cap = avail_b / tok_bytes;
    if (chunk_cap == 0u) {
        free(y_work_heap);
        return Q4_ERR_INVALID_ARG;
    }
    uint32_t chunk_pc = (chunk_cap >= (size_t)max_pc) ? max_pc : (uint32_t)chunk_cap;

    float *batch_x = s3_arena_alloc_f32_2d(&ar, (size_t)chunk_pc, (size_t)H);
    float *eg      = s3_arena_alloc_f32_2d(&ar, (size_t)chunk_pc, (size_t)I);
    float *eu      = fuse_swiglu ? NULL : s3_arena_alloc_f32_2d(&ar, (size_t)chunk_pc, (size_t)I);
    if (!batch_x || !eg || (!fuse_swiglu && !eu)) {
        free(y_work_heap);
        return Q4_ERR_INVALID_ARG;
    }

    if ((p->flags & Q4_IMG_OP_FLAG_ACCUM_Y) != 0u) {
        s3_copy_f32_job_t cj = { y_work, y, p->n_tok * H, use_ref };
        q4_img_pool_dispatch(sess, s3_copy_f32_worker, &cj);
    } else {
        s3_zero_f32_job_t zj = { y_work, p->n_tok * H, use_ref };
        q4_img_pool_dispatch(sess, s3_zero_f32_worker, &zj);
    }

    for (uint32_t e = 0u; e < p->n_experts; e++) {
        const uint32_t pc = em[e].pair_count;
        if (pc == 0u) continue;
        if (__builtin_expect(q4_img_session_should_yield(sess) != 0, 0)) {
            free(y_work_heap);
            return Q4_IMG_ERR_PREEMPTED;
        }
        const uint32_t po = em[e].pair_offset;

        q4_img_weight_ref_t w_gate, w_up, w_down;
        memset(&w_gate, 0, sizeof(w_gate));
        w_gate.base_va64      = p->slab_va64 + (uint64_t)em[e].gate_rel_off;
        w_gate.n_rows         = I;
        w_gate.k_cols         = H;
        w_gate.qtype          = p->qtype;
        w_gate.layout_mode    = p->layout_mode;
        w_gate.scale_exp_bias = em[e].gate_bias;
        w_gate.flags          = em[e].tflags;
        w_gate.fwht_seed      = em[e].fwht_seed;
        w_gate.is_va40        = p->is_va40;

        w_up                  = w_gate;
        w_up.base_va64        = p->slab_va64 + (uint64_t)em[e].up_rel_off;
        w_up.scale_exp_bias   = em[e].up_bias;

        w_down                = w_gate;
        w_down.base_va64      = p->slab_va64 + (uint64_t)em[e].down_rel_off;
        w_down.n_rows         = H;
        w_down.k_cols         = I;
        w_down.scale_exp_bias = em[e].down_bias;

        for (uint32_t p0 = 0u; p0 < pc; p0 += chunk_pc) {
            const uint32_t tc = (p0 + chunk_pc <= pc) ? chunk_pc : (pc - p0);
            const uint32_t *tidx_p = tok_idx + po + p0;
            const float    *tw_p   = tok_w   + po + p0;

            moe_gather_job_t gj = { x, batch_x, tidx_p, tc, H, use_ref };
            q4_img_pool_dispatch(sess, moe_gather_worker, &gj);

            /* Shared-activation w_gate + w_up (packs VTCM act_crot ONCE per expert!) */
            q4_img_gemm_multi_out_t moe_outs[2];
            memset(moe_outs, 0, sizeof(moe_outs));
            moe_outs[0].w              = w_gate;
            moe_outs[0].y              = eg;
            moe_outs[0].y_stride       = I;
            moe_outs[0].epilogue_mul   = 1.0f;
            moe_outs[1].w              = w_up;
            moe_outs[1].y              = fuse_swiglu ? eg : eu;
            moe_outs[1].y_stride       = I;
            moe_outs[1].swiglu_inplace = fuse_swiglu;
            moe_outs[1].epilogue_mul   = 1.0f;
            int rc = q4_img_gemm_run_multi(sess, batch_x, tc, moe_outs, 2u, op_f);
            if (rc != Q4_OK) {
                free(y_work_heap);
                return rc;
            }
            if (!fuse_swiglu) {
                s3_silu_mul_job_t smj = { eg, eu, tc, I, use_ref };
                q4_img_pool_dispatch(sess, s3_silu_mul_worker, &smj);
            }

            /* Reuse batch_x as ey (batch_x is dead after gate & up finish!) */
            rc = s3_run_gemm(sess, &w_down, eg, batch_x, tc, op_f);
            if (rc != Q4_OK) {
                free(y_work_heap);
                return rc;
            }

            moe_scatter_job_t sj = { y_work, batch_x, tidx_p, tw_p, tc, H, use_ref };
            q4_img_pool_dispatch(sess, moe_scatter_worker, &sj);
        }
    }

    {
        s3_copy_f32_job_t cj = { y, y_work, p->n_tok * H, use_ref };
        q4_img_pool_dispatch(sess, s3_copy_f32_worker, &cj);
    }
    free(y_work_heap);
    return Q4_OK;
}
