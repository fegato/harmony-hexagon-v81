/* SPDX-License-Identifier: Apache-2.0
 *
 * img_video_dit.c — Phase 2 Video DiT Kernels for Hexagon v81/v79:
 *   1. HVX 3D-RoPE (Temporal x Height x Width, head_dim=64 interleaved & split-half)
 *   2. Preemptible LTX-Video-2B DiT Block:
 *        - Strict FP32/QF32 AdaLN-Zero (6-chunk: shift/scale/gate x msa/mlp)
 *        - Shared-activation W4_G64 U8xS8 HMX QKV (q4_img_gemm_run_multi)
 *        - QK-RMSNorm (per-head hd=64/128 OR full-D LTX-Video-2B)
 *        - 3D-RoPE on Q & K
 *        - XAttention Antidiagonal Block-Sparse VTCM SageAttention / FP16 MHA
 *        - Cross-Attention (text conditioning w/ optional ctx_mask)
 *        - W4_G64 FFN w/ L1D-fused gelu_approx epilogue & gated residuals
 *        - Step-boundary preemption (< 1 ms) before Self-Attn, Cross-Attn, and FFN!
 *
 * Hard invariants:
 *   - Fail-closed on q4_img_session_is_yielded() -> Q4_ERR_OOM_VTCM.
 *   - Yields cleanly on q4_img_session_should_yield() -> Q4_IMG_ERR_PREEMPTED (-14).
 *   - Zero HVX inside any Thread-9 HMX callback (reuses pure-HMX GEMM/Attn CBs).
 *   - Zero large heap allocations (carves all activations from caller scratch_va).
 */

#include "q4_img_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline size_t vid_align128(size_t v) {
    return (v + 127u) & ~(size_t)127u;
}

/* =========================================================================
 * 1. 3D-RoPE (Temporal x Height x Width) Grid Table Builder & HVX Dispatch
 * ========================================================================= */

void q4_img_rope3d_build_grid_tables(float *cos_out, float *sin_out,
                                     uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                                     uint32_t head_dim, const uint32_t axis_pairs_opt[3],
                                     float theta) {
    if (!cos_out || !sin_out || grid_t == 0u || grid_h == 0u || grid_w == 0u ||
        head_dim < 2u || (head_dim & 1u) != 0u || head_dim > 256u) {
        return;
    }
    const uint32_t n_pairs = head_dim >> 1; /* strictly <= 128u */
    size_t g_th = 0u, g_tot = 0u, out_bytes = 0u;
    if (!q4_img_mul_size((size_t)grid_t, (size_t)grid_h, &g_th) ||
        !q4_img_mul_size(g_th, (size_t)grid_w, &g_tot) ||
        !q4_img_f32_bytes(g_tot, (size_t)n_pairs, &out_bytes)) {
        return;
    }
    const float th = (theta > 0.0f) ? theta : 10000.0f;

    uint32_t pt = 0u, ph = 0u, pw = 0u;
    if (axis_pairs_opt &&
        (axis_pairs_opt[0] != 0u || axis_pairs_opt[1] != 0u || axis_pairs_opt[2] != 0u)) {
        if (axis_pairs_opt[0] > n_pairs ||
            axis_pairs_opt[1] > n_pairs ||
            axis_pairs_opt[2] > n_pairs ||
            ((uint64_t)axis_pairs_opt[0] + (uint64_t)axis_pairs_opt[1] +
             (uint64_t)axis_pairs_opt[2] != (uint64_t)n_pairs)) {
            return;
        }
        pt = axis_pairs_opt[0];
        ph = axis_pairs_opt[1];
        pw = axis_pairs_opt[2];
    } else {
        /* Balanced 3D split (e.g. hd=64 -> 32 pairs -> 10 + 11 + 11; hd=128 -> 20 + 22 + 22) */
        pt = n_pairs / 3u;
        const uint32_t rem = n_pairs - pt;
        ph = rem >> 1;
        pw = rem - ph;
    }

    float inv_freq[128];
    for (uint32_t i = 0u; i < pt; i++) {
        inv_freq[i] = powf(th, -2.0f * (float)i / (float)(2u * pt));
    }
    for (uint32_t i = 0u; i < ph; i++) {
        inv_freq[pt + i] = powf(th, -2.0f * (float)i / (float)(2u * ph));
    }
    for (uint32_t i = 0u; i < pw; i++) {
        inv_freq[pt + ph + i] = powf(th, -2.0f * (float)i / (float)(2u * pw));
    }

    size_t tok = 0u;
    for (uint32_t t = 0u; t < grid_t; t++) {
        const float ft = (float)t;
        for (uint32_t y = 0u; y < grid_h; y++) {
            const float fy = (float)y;
            for (uint32_t x = 0u; x < grid_w; x++, tok++) {
                const float fx = (float)x;
                float *cp = cos_out + tok * (size_t)n_pairs;
                float *sp = sin_out + tok * (size_t)n_pairs;
                for (uint32_t i = 0u; i < pt; i++) {
                    const float a = ft * inv_freq[i];
                    cp[i] = cosf(a);
                    sp[i] = sinf(a);
                }
                for (uint32_t i = 0u; i < ph; i++) {
                    const float a = fy * inv_freq[pt + i];
                    cp[pt + i] = cosf(a);
                    sp[pt + i] = sinf(a);
                }
                for (uint32_t i = 0u; i < pw; i++) {
                    const float a = fx * inv_freq[pt + ph + i];
                    cp[pt + ph + i] = cosf(a);
                    sp[pt + ph + i] = sinf(a);
                }
            }
        }
    }
}

typedef struct {
    float       *x;
    const float *cos_tab;
    const float *sin_tab;
    uint32_t     n_tok;
    uint32_t     n_heads;
    int          is_splithalf;
    int          use_ref;
} vid_rope3d_job_t;

static void vid_rope3d_hd64_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vid_rope3d_job_t *j = (const vid_rope3d_job_t *)arg;
    const uint32_t chunk = (j->n_tok + nw - 1u) / nw;
    const uint32_t t0    = wid * chunk;
    if (t0 >= j->n_tok) return;
    const uint32_t t1    = (t0 + chunk < j->n_tok) ? (t0 + chunk) : j->n_tok;
    const uint32_t nt    = t1 - t0;

#ifdef __hexagon__
    if (!j->use_ref) {
        float       *x_ptr = j->x       + (size_t)t0 * j->n_heads * 64u;
        const float *c_ptr = j->cos_tab + (size_t)t0 * 32u;
        const float *s_ptr = j->sin_tab + (size_t)t0 * 32u;
        if (j->is_splithalf) {
            q4_hvx_rope3d_splithalf_hd64_f32_v81(x_ptr, c_ptr, s_ptr, nt, j->n_heads);
        } else {
            q4_hvx_rope3d_interleaved_hd64_f32_v81(x_ptr, c_ptr, s_ptr, nt, j->n_heads);
        }
        return;
    }
#endif

    for (uint32_t t = t0; t < t1; t++) {
        const float *c = j->cos_tab + (size_t)t * 32u;
        const float *s = j->sin_tab + (size_t)t * 32u;
        for (uint32_t h = 0u; h < j->n_heads; h++) {
            float *xh = j->x + ((size_t)t * j->n_heads + h) * 64u;
            if (j->is_splithalf) {
                for (uint32_t p = 0u; p < 32u; p++) {
                    const float a = xh[p], b = xh[p + 32u];
                    xh[p]       = a * c[p] - b * s[p];
                    xh[p + 32u] = a * s[p] + b * c[p];
                }
            } else {
                for (uint32_t p = 0u; p < 32u; p++) {
                    const float a = xh[2u * p], b = xh[2u * p + 1u];
                    xh[2u * p]      = a * c[p] - b * s[p];
                    xh[2u * p + 1u] = a * s[p] + b * c[p];
                }
            }
        }
    }
}

int q4_img_rope3d_hd64_apply(q4_img_session_t *sess, float *x, const float *cos_tab,
                             const float *sin_tab, uint32_t n_tok, uint32_t n_heads,
                             int is_splithalf, int use_ref) {
    if (!sess || !x || !cos_tab || !sin_tab || n_tok == 0u || n_heads == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    vid_rope3d_job_t rj = { x, cos_tab, sin_tab, n_tok, n_heads, is_splithalf, use_ref };
    q4_img_pool_dispatch(sess, vid_rope3d_hd64_worker, &rj);
    return Q4_OK;
}

/* =========================================================================
 * 2. Parallel QK-RMSNorm (per-head hd=64/128 OR full-D), LN, & Residual Add
 * ========================================================================= */

typedef struct {
    float       *x;
    const float *w;
    uint32_t     n_rows;
    uint32_t     row_dim;
    float        eps;
    uint32_t     plus_one;
    int          use_ref;
} vid_qknorm_job_t;

static void vid_qknorm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vid_qknorm_job_t *j = (const vid_qknorm_job_t *)arg;
    const uint32_t chunk = (j->n_rows + nw - 1u) / nw;
    const uint32_t r0    = wid * chunk;
    if (r0 >= j->n_rows) return;
    const uint32_t r1    = (r0 + chunk < j->n_rows) ? (r0 + chunk) : j->n_rows;
    const uint32_t nr    = r1 - r0;
    const uint32_t D     = j->row_dim;

#ifdef __hexagon__
    if (!j->use_ref && D == 64u) {
        q4_img_hvx_qk_rmsnorm_hd64_f32_v81(j->x + (size_t)r0 * 64u, j->w, nr, j->eps, j->plus_one);
        return;
    }
    if (!j->use_ref && D == 128u) {
        q4_img_hvx_qk_rmsnorm_hd128_f32_v81(j->x + (size_t)r0 * 128u, j->w, nr, j->eps, j->plus_one);
        return;
    }
    if (!j->use_ref && D >= 64u && (D & 31u) == 0u && (((uintptr_t)j->w) & 127u) == 0u) {
        const float inv_d = 1.0f / (float)D;
        for (uint32_t r = r0; r < r1; r++) {
            float *xr = j->x + (size_t)r * D;
            if ((((uintptr_t)xr) & 127u) == 0u) {
                if (j->plus_one) q4_hvx_rmsnorm_p1_f32_v81(xr, xr, j->w, D, inv_d, j->eps);
                else             q4_hvx_rmsnorm_f32_v81(xr, xr, j->w, D, inv_d, j->eps);
                continue;
            }
            double ss = 0.0;
            for (uint32_t i = 0u; i < D; i++) ss += (double)xr[i] * (double)xr[i];
            const float inv = 1.0f / sqrtf((float)(ss / (double)D) + j->eps);
            for (uint32_t i = 0u; i < D; i++) {
                xr[i] *= inv * (j->plus_one ? (1.0f + j->w[i]) : j->w[i]);
            }
        }
        return;
    }
#endif

    for (uint32_t r = r0; r < r1; r++) {
        float *xr = j->x + (size_t)r * D;
        double ss = 0.0;
        for (uint32_t i = 0u; i < D; i++) ss += (double)xr[i] * (double)xr[i];
        const float inv = 1.0f / sqrtf((float)(ss / (double)D) + j->eps);
        for (uint32_t i = 0u; i < D; i++) {
            xr[i] *= inv * (j->plus_one ? (1.0f + j->w[i]) : j->w[i]);
        }
    }
}

typedef struct {
    float       *acc;
    const float *add;
    size_t       n_elems;
    int          use_ref;
} vid_vadd_job_t;

static void vid_vadd_worker(void *arg, uint32_t wid, uint32_t nw) {
    const vid_vadd_job_t *j = (const vid_vadd_job_t *)arg;
    const size_t chunk = (((j->n_elems + nw - 1u) / nw) + 31u) & ~(size_t)31u;
    const size_t i0    = (size_t)wid * chunk;
    if (i0 >= j->n_elems) return;
    const size_t i1    = (i0 + chunk < j->n_elems) ? (i0 + chunk) : j->n_elems;
    const size_t n     = i1 - i0;
#ifdef __hexagon__
    if (!j->use_ref && (n & 31u) == 0u &&
        ((((uintptr_t)(j->acc + i0) | (uintptr_t)(j->add + i0)) & 127u) == 0u)) {
        q4_hvx_vec_add_f32_v81(j->acc + i0, j->acc + i0, j->add + i0, (uint32_t)n);
        return;
    }
#endif
    for (size_t i = i0; i < i1; i++) j->acc[i] += j->add[i];
}

static int vid_run_adaln(q4_img_session_t *sess, float *dst, const float *x,
                         const float *shift, const float *scale, const float *gate,
                         uint32_t n_tok, uint32_t hidden, float eps,
                         uint32_t op_kind, uint32_t op_f) {
    q4_img_adaln_params_t ap;
    memset(&ap, 0, sizeof(ap));
    ap.dst_va      = (uint64_t)(uintptr_t)dst;
    ap.x_va        = (uint64_t)(uintptr_t)x;
    ap.shift_va    = (uint64_t)(uintptr_t)shift;
    ap.scale_va    = (uint64_t)(uintptr_t)scale;
    ap.gate_va     = (uint64_t)(uintptr_t)gate;
    ap.n_tok       = n_tok;
    ap.hidden_size = hidden;
    ap.eps         = eps;
    ap.op_kind     = op_kind;
    ap.per_tok_mod = 0u;
    ap.flags       = op_f;
    return q4_img_adaln_run(sess, &ap);
}

/* =========================================================================
 * 3. Scratch Sizing & Main Entry Point: q4_img_video_dit_block_run()
 * ========================================================================= */

size_t q4_img_video_dit_scratch_bytes(uint32_t n_vid, uint32_t n_ctx, uint32_t hidden_size,
                                      uint32_t ffn_dim, uint32_t head_dim, int synth_rope) {
    if (n_vid == 0u || hidden_size == 0u || ffn_dim == 0u || head_dim < 2u || head_dim > 256u) {
        return 0u;
    }
    size_t raw_x = 0u, raw_ctx = 0u, raw_ff = 0u, raw_d = 0u;
    size_t x_b = 0u, ctx_b = 0u, ff_b = 0u, d_b = 0u;
    if (!q4_img_f32_bytes(n_vid, hidden_size, &raw_x) ||
        !q4_img_align_size(raw_x, 128u, &x_b) ||
        !q4_img_f32_bytes(n_ctx, hidden_size, &raw_ctx) ||
        !q4_img_align_size(raw_ctx, 128u, &ctx_b) ||
        !q4_img_f32_bytes(n_vid, ffn_dim, &raw_ff) ||
        !q4_img_align_size(raw_ff, 128u, &ff_b) ||
        !q4_img_mul_size(hidden_size, sizeof(float), &raw_d) ||
        !q4_img_align_size(raw_d, 128u, &d_b)) {
        return 0u;
    }
    size_t r_b = 0u;
    if (synth_rope) {
        size_t raw_r = 0u, r1 = 0u;
        if (!q4_img_f32_bytes(n_vid, head_dim >> 1, &raw_r) ||
            !q4_img_align_size(raw_r, 128u, &r1) ||
            !q4_img_mul_size(2u, r1, &r_b)) {
            return 0u;
        }
    }
    /* Persistent region: x_work + x_mod + ca_gm1 + optional synthesized 3D-RoPE tables */
    size_t persist = 0u, t0 = 0u;
    if (!q4_img_mul_size(2u, x_b, &t0) ||
        !q4_img_add_size(t0, r_b, &t0) ||
        !q4_img_add_size(t0, d_b, &persist)) {
        return 0u;
    }
    size_t phase1 = 0u, phase2_a = 0u, phase2_b = 0u, phase2 = 0u;
    if (!q4_img_mul_size(4u, x_b, &phase1) ||
        !q4_img_mul_size(2u, x_b, &phase2_a) ||
        !q4_img_mul_size(2u, ctx_b, &phase2_b) ||
        !q4_img_add_size(phase2_a, phase2_b, &phase2)) {
        return 0u;
    }
    const size_t phase3 = ff_b;
    size_t ovl = phase1;
    if (phase2 > ovl) ovl = phase2;
    if (phase3 > ovl) ovl = phase3;

    size_t total = 0u;
    if (!q4_img_add_size(persist, ovl, &total) ||
        !q4_img_add_size(total, 1024u, &total)) {
        return 0u;
    }
    return total;
}

int q4_img_video_dit_block_run(q4_img_session_t *sess, const q4_img_video_dit_params_t *p) {
    if (!sess || !p || p->n_vid == 0u || p->hidden_size == 0u || (p->hidden_size & 63u) != 0u ||
        p->n_heads == 0u || (p->head_dim != 64u && p->head_dim != 128u) ||
        (uint64_t)p->n_heads * (uint64_t)p->head_dim != (uint64_t)p->hidden_size ||
        p->ffn_dim == 0u || (p->ffn_dim & 63u) != 0u ||
        p->x_va == 0ULL || p->mod_va == 0ULL || p->scratch_va == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }
    if (__builtin_expect(q4_img_session_is_yielded(sess) != 0, 0)) {
        return Q4_ERR_OOM_VTCM;
    }

    const uint32_t S         = p->n_vid;
    const uint32_t C         = p->n_ctx;
    const uint32_t D         = p->hidden_size;
    const uint32_t FFN       = p->ffn_dim;
    const uint32_t nh        = p->n_heads;
    const uint32_t hd        = p->head_dim;
    const float    eps       = (p->norm_eps > 0.0f) ? p->norm_eps : 1.0e-6f;
    const int      use_ref   = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    const int      use_sage  = (p->flags & Q4_IMG_OP_FLAG_SAGE_INT8_QK) ? 1 : 0;
    const int      norm_p1   = (p->flags & Q4_IMG_OP_FLAG_NORM_P1) ? 1 : 0;
    const int      split_rp  = (p->flags & Q4_IMG_VID_FLAG_ROPE_SPLITHALF) ? 1 : 0;
    const int      full_qkn  = (p->flags & Q4_IMG_VID_FLAG_FULL_D_QKNORM) ? 1 : 0;
    const int      do_cross  = (C > 0u && !(p->flags & Q4_IMG_VID_FLAG_SKIP_CROSS_ATTN) &&
                                p->ctx_va != 0ULL) ? 1 : 0;
    const int      synth_rp  = (p->cos_va == 0ULL && p->sin_va == 0ULL &&
                                p->grid_t > 0u && p->grid_h > 0u && p->grid_w > 0u &&
                                (uint64_t)p->grid_t * p->grid_h <= (uint64_t)S &&
                                (uint64_t)p->grid_t * p->grid_h * p->grid_w == (uint64_t)S) ? 1 : 0;
    const uint32_t op_f      = use_ref ? Q4_IMG_OP_FLAG_REF_C : 0u;

    if (S > UINT32_MAX / nh || (do_cross && C > UINT32_MAX / nh)) {
        return Q4_ERR_INVALID_ARG;
    }

    const size_t min_scr = q4_img_video_dit_scratch_bytes(S, do_cross ? C : 0u, D, FFN, hd, synth_rp);
    if (min_scr == 0u || (uint64_t)p->scratch_bytes < (uint64_t)min_scr) {
        return Q4_ERR_INVALID_ARG;
    }

    uint8_t *scr  = (uint8_t *)(uintptr_t)p->scratch_va;
    size_t   off  = 0u;
    const size_t x_raw = (size_t)S * (size_t)D * sizeof(float);
    const size_t x_b   = vid_align128(x_raw);
    const size_t ctx_b = do_cross ? vid_align128((size_t)C * (size_t)D * sizeof(float)) : 0u;
    float *x_work  = (float *)(scr + off); off += x_b;
    float *x_mod   = (float *)(scr + off); off += x_b;
    float *ca_gm1  = (float *)(scr + off); off += vid_align128((size_t)D * sizeof(float));
    float *cos_syn = NULL;
    float *sin_syn = NULL;
    if (synth_rp) {
        const size_t rb = vid_align128((size_t)S * (size_t)(hd >> 1) * sizeof(float));
        cos_syn = (float *)(scr + off); off += rb;
        sin_syn = (float *)(scr + off); off += rb;
    }
    const size_t off_ovl = off;

    /* Overlaid Phase 1 (Self-Attn), Phase 2 (Cross-Attn), Phase 3 (FFN) */
    float *q_buf  = (float *)(scr + off_ovl + 0u * x_b);
    float *k_buf  = (float *)(scr + off_ovl + 1u * x_b);
    float *v_buf  = (float *)(scr + off_ovl + 2u * x_b);
    float *o_buf  = (float *)(scr + off_ovl + 3u * x_b);
    float *ca_q   = (float *)(scr + off_ovl + 0u * x_b);
    float *ca_o   = (float *)(scr + off_ovl + 1u * x_b);
    float *ca_k   = (float *)(scr + off_ovl + 2u * x_b);
    float *ca_v   = (float *)(scr + off_ovl + 2u * x_b + ctx_b);
    float *ff_buf = (float *)(scr + off_ovl);

    float       *x   = (float       *)(uintptr_t)p->x_va;
    const float *mod = (const float *)(uintptr_t)p->mod_va;
    int rc = Q4_OK;
    uint32_t blks_kept = 0u, blks_tot = 0u;
    int have_xattn_stats = 0;

    /* =====================================================================
     * Preempt Check #1 + Stage 1: AdaLN-Zero(1) + 3D-RoPE + XAttention Self-Attn
     * Operate strictly on x_work in scratch; commit x + xattn_stats ONLY on Q4_OK
     * so mid-block preemption never leaves partial in-place mutations in x.
     * ===================================================================== */
    if (__builtin_expect(q4_img_session_should_yield(sess) != 0, 0)) return Q4_IMG_ERR_PREEMPTED;
    memcpy(x_work, x, x_raw);

    rc = vid_run_adaln(sess, x_mod, x_work, mod + 0u * D, mod + 1u * D, NULL, S, D, eps, 0u, op_f);
    if (rc != Q4_OK) return rc;

    /* Shared-activation W4_G64 / Q8 / FP8 / BF16 QKV projection (saves -67% act_pack & FWHT!) */
    {
        q4_img_gemm_multi_out_t qkv[3];
        memset(qkv, 0, sizeof(qkv));
        qkv[0].w = p->w_sa_q; qkv[0].y = q_buf; qkv[0].y_stride = D; qkv[0].epilogue_mul = 1.0f;
        qkv[1].w = p->w_sa_k; qkv[1].y = k_buf; qkv[1].y_stride = D; qkv[1].epilogue_mul = 1.0f;
        qkv[2].w = p->w_sa_v; qkv[2].y = v_buf; qkv[2].y_stride = D; qkv[2].epilogue_mul = 1.0f;
        rc = q4_img_gemm_run_multi(sess, x_mod, S, qkv, 3u, op_f);
        if (rc != Q4_OK) return rc;
    }

    if (p->sa_q_norm_va) {
        vid_qknorm_job_t qn = {
            q_buf, (const float *)(uintptr_t)p->sa_q_norm_va,
            full_qkn ? S : (S * nh), full_qkn ? D : hd, eps, (uint32_t)norm_p1, use_ref
        };
        q4_img_pool_dispatch(sess, vid_qknorm_worker, &qn);
    }
    if (p->sa_k_norm_va) {
        vid_qknorm_job_t kn = {
            k_buf, (const float *)(uintptr_t)p->sa_k_norm_va,
            full_qkn ? S : (S * nh), full_qkn ? D : hd, eps, (uint32_t)norm_p1, use_ref
        };
        q4_img_pool_dispatch(sess, vid_qknorm_worker, &kn);
    }

    /* Apply HVX 3D-RoPE (precomputed tables OR synthesized (T, H, W) grid) */
    const float *cos_p = p->cos_va ? (const float *)(uintptr_t)p->cos_va : cos_syn;
    const float *sin_p = p->sin_va ? (const float *)(uintptr_t)p->sin_va : sin_syn;
    if (synth_rp) {
        q4_img_rope3d_build_grid_tables(cos_syn, sin_syn, p->grid_t, p->grid_h, p->grid_w,
                                        hd, p->axis_pairs, p->rope_theta);
    }
    if (cos_p && sin_p) {
        if (hd == 64u) {
            rc = q4_img_rope3d_hd64_apply(sess, q_buf, cos_p, sin_p, S, nh, split_rp, use_ref);
            if (rc != Q4_OK) return rc;
            rc = q4_img_rope3d_hd64_apply(sess, k_buf, cos_p, sin_p, S, nh, split_rp, use_ref);
            if (rc != Q4_OK) return rc;
        } else {
            q4_img_mrope_params_t mp;
            memset(&mp, 0, sizeof(mp));
            mp.cos_va  = (uint64_t)(uintptr_t)cos_p;
            mp.sin_va  = (uint64_t)(uintptr_t)sin_p;
            mp.n_tok   = S;
            mp.n_heads = nh;
            mp.is_neox = split_rp ? 1u : 0u;
            mp.flags   = op_f;
            mp.x_va    = (uint64_t)(uintptr_t)q_buf;
            rc = q4_img_mrope_run(sess, &mp);
            if (rc != Q4_OK) return rc;
            mp.x_va    = (uint64_t)(uintptr_t)k_buf;
            rc = q4_img_mrope_run(sess, &mp);
            if (rc != Q4_OK) return rc;
        }
    }

    /* XAttention Antidiagonal Block-Sparse VTCM SageAttention / FP16 Self-Attention */
    {
        q4_img_attn_params_t att;
        memset(&att, 0, sizeof(att));
        att.q_va       = (uint64_t)(uintptr_t)q_buf;
        att.k_va       = (uint64_t)(uintptr_t)k_buf;
        att.v_va       = (uint64_t)(uintptr_t)v_buf;
        att.o_va       = (uint64_t)(uintptr_t)o_buf;
        att.n_q        = S;
        att.n_kv       = S;
        att.n_heads    = nh;
        att.n_kv_heads = nh;
        att.head_dim   = hd;
        att.mode       = Q4_IMG_ATTN_FULL;
        att.attn_scale = 1.0f / sqrtf((float)hd);
        att.flags      = op_f | (use_sage ? Q4_IMG_OP_FLAG_SAGE_INT8_QK : 0u);

        q4_img_xattn_cfg_t xc;
        memset(&xc, 0, sizeof(xc));
        xc.threshold     = p->xattn_threshold;
        xc.keep_ratio    = p->xattn_keep_ratio;
        xc.min_keep_blks = p->xattn_min_keep;
        xc.flags         = (p->flags & Q4_IMG_VID_FLAG_XATTN_FORCE_SD)
                         ? Q4_IMG_XATTN_FLAG_FORCE_DIAG_SINK : 0u;
        const int has_xattn = ((xc.keep_ratio > 0.0f && xc.keep_ratio < 0.9999f) ||
                               (xc.threshold  > 0.0f && xc.threshold  < 0.9999f)) ? 1 : 0;
        rc = q4_img_attn_run_xattn(sess, &att, NULL, D, has_xattn ? &xc : NULL,
                                   &blks_kept, &blks_tot);
        if (rc != Q4_OK) return rc;
        have_xattn_stats = 1;
    }

    /* Self-Attn output proj + gated residual (x_work += gate_msa * o_proj) */
    {
        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w        = p->w_sa_o;
        gp.x_va     = (uint64_t)(uintptr_t)o_buf;
        gp.y_va     = (uint64_t)(uintptr_t)x_mod;
        gp.m_tokens = S;
        gp.y_stride = D;
        gp.flags    = op_f;
        rc = q4_img_gemm_run(sess, &gp);
        if (rc != Q4_OK) return rc;
    }
    rc = vid_run_adaln(sess, x_work, x_mod, NULL, NULL, mod + 2u * D, S, D, eps, 1u, op_f);
    if (rc != Q4_OK) return rc;

    /* =====================================================================
     * Preempt Check #2 + Stage 2: Cross-Attention (Text Conditioning)
     * ===================================================================== */
    if (__builtin_expect(q4_img_session_should_yield(sess) != 0, 0)) return Q4_IMG_ERR_PREEMPTED;

    if (do_cross) {
        const float *ca_q_in = x_work;
        if ((p->flags & Q4_IMG_VID_FLAG_CROSS_PRE_LN) != 0u) {
            const float *cw = p->ca_norm_w_va ? (const float *)(uintptr_t)p->ca_norm_w_va : NULL;
            const float *cb = p->ca_norm_b_va ? (const float *)(uintptr_t)p->ca_norm_b_va : NULL;
            if (cw) {
                for (uint32_t d = 0u; d < D; d++) ca_gm1[d] = cw[d] - 1.0f;
            }
            rc = vid_run_adaln(sess, x_mod, x_work, cb, cw ? ca_gm1 : NULL, NULL, S, D, eps, 0u, op_f);
            if (rc != Q4_OK) return rc;
            ca_q_in = x_mod;
        }
        {
            q4_img_gemm_params_t gp;
            memset(&gp, 0, sizeof(gp));
            gp.w        = p->w_ca_q;
            gp.x_va     = (uint64_t)(uintptr_t)ca_q_in;
            gp.y_va     = (uint64_t)(uintptr_t)ca_q;
            gp.m_tokens = S;
            gp.y_stride = D;
            gp.flags    = op_f;
            rc = q4_img_gemm_run(sess, &gp);
            if (rc != Q4_OK) return rc;
        }
        {
            q4_img_gemm_multi_out_t kv[2];
            memset(kv, 0, sizeof(kv));
            kv[0].w = p->w_ca_k; kv[0].y = ca_k; kv[0].y_stride = D; kv[0].epilogue_mul = 1.0f;
            kv[1].w = p->w_ca_v; kv[1].y = ca_v; kv[1].y_stride = D; kv[1].epilogue_mul = 1.0f;
            rc = q4_img_gemm_run_multi(sess, (const float *)(uintptr_t)p->ctx_va, C, kv, 2u, op_f);
            if (rc != Q4_OK) return rc;
        }
        if (p->ca_q_norm_va) {
            vid_qknorm_job_t qn = {
                ca_q, (const float *)(uintptr_t)p->ca_q_norm_va,
                full_qkn ? S : (S * nh), full_qkn ? D : hd, eps, (uint32_t)norm_p1, use_ref
            };
            q4_img_pool_dispatch(sess, vid_qknorm_worker, &qn);
        }
        if (p->ca_k_norm_va) {
            vid_qknorm_job_t kn = {
                ca_k, (const float *)(uintptr_t)p->ca_k_norm_va,
                full_qkn ? C : (C * nh), full_qkn ? D : hd, eps, (uint32_t)norm_p1, use_ref
            };
            q4_img_pool_dispatch(sess, vid_qknorm_worker, &kn);
        }

        q4_img_attn_params_t att;
        memset(&att, 0, sizeof(att));
        att.q_va       = (uint64_t)(uintptr_t)ca_q;
        att.k_va       = (uint64_t)(uintptr_t)ca_k;
        att.v_va       = (uint64_t)(uintptr_t)ca_v;
        att.o_va       = (uint64_t)(uintptr_t)ca_o;
        att.n_q        = S;
        att.n_kv       = C;
        att.n_heads    = nh;
        att.n_kv_heads = nh;
        att.head_dim   = hd;
        att.mode       = Q4_IMG_ATTN_FULL;
        att.attn_scale = 1.0f / sqrtf((float)hd);
        att.flags      = op_f | (use_sage ? Q4_IMG_OP_FLAG_SAGE_INT8_QK : 0u);
        const uint8_t *cm = p->ctx_mask_va ? (const uint8_t *)(uintptr_t)p->ctx_mask_va : NULL;
        rc = q4_img_attn_run_ex(sess, &att, cm, D);
        if (rc != Q4_OK) return rc;

        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w        = p->w_ca_o;
        gp.x_va     = (uint64_t)(uintptr_t)ca_o;
        gp.y_va     = (uint64_t)(uintptr_t)x_mod;
        gp.m_tokens = S;
        gp.y_stride = D;
        gp.flags    = op_f;
        rc = q4_img_gemm_run(sess, &gp);
        if (rc != Q4_OK) return rc;

        vid_vadd_job_t aj = { x_work, x_mod, (size_t)S * (size_t)D, use_ref };
        q4_img_pool_dispatch(sess, vid_vadd_worker, &aj);
    }

    /* =====================================================================
     * Preempt Check #3 + Stage 3: AdaLN-Zero(2) + W4_G64 Fused-GELU FFN
     * ===================================================================== */
    if (__builtin_expect(q4_img_session_should_yield(sess) != 0, 0)) return Q4_IMG_ERR_PREEMPTED;

    rc = vid_run_adaln(sess, x_mod, x_work, mod + 3u * D, mod + 4u * D, NULL, S, D, eps, 0u, op_f);
    if (rc != Q4_OK) return rc;

    {
        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w        = p->w_ff_in;
        gp.x_va     = (uint64_t)(uintptr_t)x_mod;
        gp.y_va     = (uint64_t)(uintptr_t)ff_buf;
        gp.m_tokens = S;
        gp.y_stride = FFN;
        gp.flags    = op_f | Q4_IMG_OP_FLAG_GELU_APPROX;
        rc = q4_img_gemm_run(sess, &gp);
        if (rc != Q4_OK) return rc;
    }
    {
        q4_img_gemm_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.w        = p->w_ff_out;
        gp.x_va     = (uint64_t)(uintptr_t)ff_buf;
        gp.y_va     = (uint64_t)(uintptr_t)x_mod;
        gp.m_tokens = S;
        gp.y_stride = D;
        gp.flags    = op_f;
        rc = q4_img_gemm_run(sess, &gp);
        if (rc != Q4_OK) return rc;
    }
    rc = vid_run_adaln(sess, x_work, x_mod, NULL, NULL, mod + 5u * D, S, D, eps, 1u, op_f);
    if (rc != Q4_OK) return rc;

    /* Atomic commit: only write caller x + xattn_stats after all 3 stages succeed. */
    memcpy(x, x_work, x_raw);
    if (have_xattn_stats && p->xattn_stats_va != 0ULL) {
        uint32_t *st = (uint32_t *)(uintptr_t)p->xattn_stats_va;
        st[0] = blks_kept;
        st[1] = blks_tot;
    }
    return Q4_OK;
}
