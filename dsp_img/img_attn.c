/* SPDX-License-Identifier: Apache-2.0
 *
 * img_attn.c — Bare-metal Hexagon v81/v79 head_dim=128 HMX FlashAttention
 *              (B_q=64 x B_kv=64 in < 512 KiB VTCM, 0 N x N DDR matrix, strict
 *              FP32 online softmax) plus N-axis mRoPE & FP32 AdaLN-Zero dispatch.
 *
 * Supported attention modes:
 *   - Q4_IMG_ATTN_FULL      (FLUX.2-klein-4B / Z-Image-Turbo joint bidirectional)
 *   - Q4_IMG_ATTN_CAUSAL    (Qwen3-4B / Qwen3-VL-8B TE with GQA 32/8)
 *   - Q4_IMG_ATTN_PREFIX_KV (Qwen-Image-2.1 static prefix KV cache + dynamic KV)
 *
 * Hard invariants:
 *   - Enforces SM8850 #894 4 MiB VTCM TLB page rule (+8 KiB tail guard on every
 *     HMX operand section) via q4_img_attn_plan_vtcm().
 *   - Zero scalar VTCM accesses; zero HVX instructions inside Thread-9 HMX
 *     callbacks; all stack frames <= 512 B.
 */

#include "q4_img_internal.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef __hexagon__
extern void *memalign(size_t alignment, size_t size);
#endif

static void *attn_alloc_aligned(size_t align, size_t bytes) {
    if (bytes == 0u) bytes = align;
    size_t sz = (bytes + align - 1u) & ~(align - 1u);
#ifdef __hexagon__
    void *p = memalign(align, sz);
    if (p) memset(p, 0, sz);
    return p;
#else
    void *p = NULL;
    if (posix_memalign(&p, align, sz) != 0) return NULL;
    memset(p, 0, sz);
    return p;
#endif
}

/* =========================================================================
 * 1. #894 4 MiB VTCM TLB Page-Safe Planner for head_dim=128 FlashAttention
 *    Total VTCM <= 122 KiB (well under the 512 KiB budget and 1 MiB sim VTCM).
 * ========================================================================= */

int q4_img_attn_plan_vtcm(q4_img_attn_vtcm_layout_t *L,
                          uintptr_t base_va, size_t budget_bytes) {
    if (!L) return 0;
    q4_img_attn_vtcm_layout_t t;
    memset(&t, 0, sizeof(t));
    const size_t guard = Q4_IMG_VTCM_HMX_GUARD_BYTES;
    size_t off = 0u;

    /* Q crotons: 2 halves x (32 x 128 x 2B) = 16 KiB */
    off = q4_img_vtcm_sec_off(off, 16384u, 4096u, guard, base_va);
    t.off_q_crot = off;
    off += 16384u;

    /* Ping-pong K^T weight crotons: 2 slots x 16 KiB = 32 KiB */
    for (uint32_t s = 0u; s < 2u; s++) {
        off = q4_img_vtcm_sec_off(off, 16384u, 4096u, guard, base_va);
        t.off_k_crot[s] = off;
        off += 16384u;
    }

    /* Ping-pong V weight crotons: 2 slots x 16 KiB = 32 KiB */
    for (uint32_t s = 0u; s < 2u; s++) {
        off = q4_img_vtcm_sec_off(off, 16384u, 4096u, guard, base_va);
        t.off_v_crot[s] = off;
        off += 16384u;
    }

    /* S = Q * K^T output crotons: FP16 8 KiB OR SageAttention U8xS8 (ng=2) 16 KiB */
    off = q4_img_vtcm_sec_off(off, 16384u, 2048u, guard, base_va);
    t.off_s_crot = off;
    off += 16384u;

    /* P = softmax(S) activation crotons: 2 halves x (32 x 64 x 2B) = 8 KiB */
    off = q4_img_vtcm_sec_off(off, 8192u, 4096u, guard, base_va);
    t.off_p_crot = off;
    off += 8192u;

    /* O = P * V output crotons: 2 halves x (32 x 128 x 2B) = 16 KiB */
    off = q4_img_vtcm_sec_off(off, 16384u, 2048u, guard, base_va);
    t.off_o_crot = off;
    off += 16384u;

    /* Identity FP16 bias block: 256 B padded to 2 KiB */
    off = q4_img_vtcm_sec_off(off, 2048u, 2048u, guard, base_va);
    t.off_bias_id = off;
    off += 2048u;

    /* SageAttention U8xS8 hilo bias block (ng=2 x 2 halves x 512 B = 2 KiB) */
    off = q4_img_vtcm_sec_off(off, 2048u, 2048u, guard, base_va);
    t.off_bias_i8 = off;
    off += 2048u;

    t.hmx_end     = off + guard;
    t.total_bytes = t.hmx_end;
    if (t.total_bytes > budget_bytes) {
        memset(L, 0, sizeof(*L));
        return 0;
    }
    t.valid = 1;
    *L = t;
    return 1;
}

/* =========================================================================
 * 2. Exact Scalar FP32 Reference FlashAttention (0 N x N Matrix)
 * ========================================================================= */

static inline const float *attn_kv_row_ptr(const float *pref, const float *dyn,
                                           uint32_t n_prefix, uint32_t n_kv_heads,
                                           uint32_t head_dim, uint32_t kh, uint32_t idx) {
    if (idx < n_prefix) {
        return pref + ((size_t)idx * n_kv_heads + kh) * head_dim;
    }
    uint32_t d_idx = idx - n_prefix;
    return dyn + ((size_t)d_idx * n_kv_heads + kh) * head_dim;
}

typedef struct {
    const float *Q;
    const float *K;
    const float *V;
    const float *K_pre;
    const float *V_pre;
    float       *O;
    uint32_t     n_q;
    uint32_t     n_kv;
    uint32_t     n_prefix;
    uint32_t     n_heads;
    uint32_t     n_kv_heads;
    uint32_t     head_dim;
    uint32_t       mode;
    int32_t        causal_offset;
    float          scale;
    const uint8_t *kv_mask;
} img_attn_ref_job_t;

static void img_attn_ref_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_attn_ref_job_t *j = (const img_attn_ref_job_t *)arg;
    const uint32_t D        = j->head_dim;
    const uint32_t gqa      = j->n_heads / j->n_kv_heads;
    const uint32_t total_kv = (j->mode == Q4_IMG_ATTN_PREFIX_KV) ? (j->n_prefix + j->n_kv) : j->n_kv;
    const uint32_t np       = (j->mode == Q4_IMG_ATTN_PREFIX_KV) ? j->n_prefix : 0u;
    float o_acc[256]; /* D <= 256 (1024 B stack, well under 4 KiB) */

    for (uint32_t h = wid; h < j->n_heads; h += nw) {
        const uint32_t kh = h / gqa;
        for (uint32_t qi = 0u; qi < j->n_q; qi++) {
            const float *qr = j->Q + ((size_t)qi * j->n_heads + h) * D;
            float m_max = -FLT_MAX;
            float l_sum = 0.0f;
            memset(o_acc, 0, (size_t)D * sizeof(float));

            uint32_t kv_end = total_kv;
            if (j->mode == Q4_IMG_ATTN_CAUSAL) {
                int64_t lim = (int64_t)qi + (int64_t)j->causal_offset + 1;
                if (lim <= 0) {
                    kv_end = 0u;
                } else if ((uint64_t)lim < (uint64_t)kv_end) {
                    kv_end = (uint32_t)lim;
                }
            }

            for (uint32_t ki = 0u; ki < kv_end; ki++) {
                if (j->kv_mask && j->kv_mask[ki] == 0u) continue;
                const float *kr = attn_kv_row_ptr(j->K_pre, j->K, np, j->n_kv_heads, D, kh, ki);
                const float *vr = attn_kv_row_ptr(j->V_pre, j->V, np, j->n_kv_heads, D, kh, ki);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                uint32_t d = 0u;
                for (; d + 4u <= D; d += 4u) {
                    d0 += qr[d + 0u] * kr[d + 0u];
                    d1 += qr[d + 1u] * kr[d + 1u];
                    d2 += qr[d + 2u] * kr[d + 2u];
                    d3 += qr[d + 3u] * kr[d + 3u];
                }
                float dot = (d0 + d1) + (d2 + d3);
                for (; d < D; d++) dot += qr[d] * kr[d];
                float s = dot * j->scale;
                if (s > m_max) {
                    float alpha = (m_max > -1.0e29f) ? expf(m_max - s) : 0.0f;
                    for (uint32_t d = 0u; d < D; d++) o_acc[d] = o_acc[d] * alpha + vr[d];
                    l_sum = l_sum * alpha + 1.0f;
                    m_max = s;
                } else {
                    float p = expf(s - m_max);
                    for (uint32_t d = 0u; d < D; d++) o_acc[d] += p * vr[d];
                    l_sum += p;
                }
            }

            float *dst = j->O + ((size_t)qi * j->n_heads + h) * D;
            if (l_sum > 0.0f && isfinite(l_sum)) {
                float inv_l = 1.0f / l_sum;
                for (uint32_t d = 0u; d < D; d++) dst[d] = o_acc[d] * inv_l;
            } else {
                memset(dst, 0, (size_t)D * sizeof(float));
            }
        }
    }
}

/* =========================================================================
 * 3. Hexagon v81/v79 head_dim=128 HMX FlashAttention (B_q=64 x B_kv=64)
 * ========================================================================= */

#ifdef __hexagon__

typedef struct {
    const uint8_t  *q_crot;
    const uint8_t  *k_crot;
    const uint8_t  *v_crot;
    uint8_t        *s_crot;
    const uint8_t  *p_crot;
    uint8_t        *o_crot;
    const uint32_t *bias_id;
    const uint32_t *bias_i8;
    uint32_t        n_halves; /* 1 if qv <= 32, 2 if qv > 32 */
} img_attn_hmx_arg_t;

/* Pure-HMX Thread-9 callback: FP16 Q * K^T ([32x128] * [128x64] per half, ZERO HVX!). */
static __attribute__((noinline)) void img_attn_hmx_qk_cb(void *arg) {
    const img_attn_hmx_arg_t *a = (const img_attn_hmx_arg_t *)arg;
    for (uint32_t half = 0u; half < a->n_halves; half++) {
        const uint8_t *qc = a->q_crot + (size_t)half * 8192u;
        uint8_t       *sc = a->s_crot + (size_t)half * 4096u;
        Q4_IMG_HMX_GEMM_32XK_HF(qc, a->k_crot +    0u, sc +    0u, a->bias_id, 128u);
        Q4_IMG_HMX_GEMM_32XK_HF(qc, a->k_crot + 8192u, sc + 2048u, a->bias_id, 128u);
    }
}

/* Pure-HMX Thread-9 callback: SageAttention v1 U8xS8 Q * K_c^T ([64x128] * [128x64], ZERO HVX!). */
static __attribute__((noinline)) void img_attn_hmx_sage_qk_cb(void *arg) {
    const img_attn_hmx_arg_t *a = (const img_attn_hmx_arg_t *)arg;
    q4_hmx_gemm_64x64_g64_u8s8_dual_v81(a->q_crot, a->k_crot, a->s_crot, a->bias_i8, 2u);
}

/* Pure-HMX Thread-9 callback: P * V ([32x64] * [64x128] per half, ZERO HVX!). */
static __attribute__((noinline)) void img_attn_hmx_pv_cb(void *arg) {
    const img_attn_hmx_arg_t *a = (const img_attn_hmx_arg_t *)arg;
    for (uint32_t half = 0u; half < a->n_halves; half++) {
        const uint8_t *pc = a->p_crot + (size_t)half * 4096u;
        uint8_t       *oc = a->o_crot + (size_t)half * 8192u;
        for (uint32_t c = 0u; c < 2u; c++) {
            const uint8_t *vc = a->v_crot + (size_t)c * 8192u;
            uint8_t       *od = oc + (size_t)c * 4096u;
            Q4_IMG_HMX_GEMM_32XK_HF(pc, vc +    0u, od +    0u, a->bias_id, 64u);
            Q4_IMG_HMX_GEMM_32XK_HF(pc, vc + 4096u, od + 2048u, a->bias_id, 64u);
        }
    }
}

/* DDR workspace for one B_q=64 x B_kv=64 FlashAttention / SageAttention pass (~144 KiB L2 DDR) */
typedef struct {
    float    q_f32[64][128]  __attribute__((aligned(128))); /* 32 KiB */
    float    k_f32[64][128]  __attribute__((aligned(128))); /* 32 KiB */
    float    v_f32[64][128]  __attribute__((aligned(128))); /* 32 KiB */
    float    o_acc[64][128]  __attribute__((aligned(128))); /* 32 KiB */
    uint16_t q_f16[64][128]  __attribute__((aligned(128))); /* 16 KiB */
    uint16_t k_f16[64][128]  __attribute__((aligned(128))); /* 16 KiB */
    uint16_t v_f16[64][128]  __attribute__((aligned(128))); /* 16 KiB */
    uint16_t s_f16[64][64]   __attribute__((aligned(128))); /*  8 KiB */
    uint16_t p_f16[64][64]   __attribute__((aligned(128))); /*  8 KiB */
    uint16_t o_f16[64][128]  __attribute__((aligned(128))); /* 16 KiB */
    float    scores[64][64]  __attribute__((aligned(128))); /* 16 KiB */
    uint8_t  q_u8[64][128]   __attribute__((aligned(128))); /*  8 KiB (Sage Q U8) */
    int8_t   k_s8[64][128]   __attribute__((aligned(128))); /*  8 KiB (Sage K_c S8) */
    float    k_mean[128]     __attribute__((aligned(128))); /* 512 B  (Sage channel mean) */
    float    sc_k_eff[128]   __attribute__((aligned(128))); /* 512 B  (Sage U8xS8 scales) */
    float    sq_i8[64][2];   /* 512 B */
    float    sk_i8[2][64]    __attribute__((aligned(128))); /* 512 B: contiguous [g][r] for HVX! */
    float    sq[64];         /* 256 B */
    float    sk[64];         /* 256 B */
    float    sc_v[128];      /* 512 B */
    float    m_state[64];    /* 256 B */
    float    l_state[64];    /* 256 B */
    float    alpha[64];      /* 256 B */
    float    beta[64];       /* 256 B */
} img_attn_ddr_ws_t;

/* Pre-packed O(N_kv) SageAttention K block cache (10.5 KiB per 64 keys, 0 N x N!). */
typedef struct {
    uint8_t  k_crot[8192]  __attribute__((aligned(128)));
    uint32_t bias_i8[512]  __attribute__((aligned(128)));
    float    sc_k_eff[128] __attribute__((aligned(128)));
} img_attn_sage_kblk_t;

typedef struct {
    q4_img_session_t *sess;
    img_attn_ddr_ws_t *ws;
    const float *K;
    const float *V;
    const float *K_pre;
    const float *V_pre;
    uint8_t     *k_crot;
    uint8_t     *v_crot;
    uint32_t    *bias_i8;
    float       *sc_k_out;
    const img_attn_sage_kblk_t *sage_cached_blk;
    uint32_t     n_prefix;
    uint32_t     n_kv_heads;
    uint32_t     kh;
    uint32_t     kb;
    uint32_t     kv;
    int          use_sage;
    int          k_only;
    float        scale;
} img_attn_kv_prep_job_t;

static void img_attn_kv_gather_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_attn_kv_prep_job_t *j = (const img_attn_kv_prep_job_t *)arg;
    int32_t dummy_sum[4];
    float   sk_pair[2];
    const int do_k = (j->k_only || !j->sage_cached_blk) ? 1 : 0;
    const int do_v = (!j->k_only) ? 1 : 0;
    for (uint32_t r = wid; r < 64u; r += nw) {
        if (r < j->kv) {
            if (do_k) {
                const float *kr = attn_kv_row_ptr(j->K_pre, j->K, j->n_prefix, j->n_kv_heads,
                                                  128u, j->kh, j->kb + r);
                memcpy(j->ws->k_f32[r], kr, 128u * sizeof(float));
                if (j->use_sage) {
                    q4_hvx_vec_axpy_f32_v81(j->ws->k_f32[r], j->ws->k_mean, -1.0f, 128u);
                    q4_hvx_quant_q8_g64_v81(j->ws->k_f32[r], 128u,
                                            j->ws->k_s8[r], sk_pair, dummy_sum);
                    j->ws->sk_i8[0][r] = sk_pair[0];
                    j->ws->sk_i8[1][r] = sk_pair[1];
                }
            }
            if (do_v) {
                const float *vr = attn_kv_row_ptr(j->V_pre, j->V, j->n_prefix, j->n_kv_heads,
                                                  128u, j->kh, j->kb + r);
                memcpy(j->ws->v_f32[r], vr, 128u * sizeof(float));
            }
        } else {
            if (do_k) {
                if (j->use_sage) {
                    memset(j->ws->k_s8[r], 0, 128u);
                    j->ws->sk_i8[0][r] = 0.0f;
                    j->ws->sk_i8[1][r] = 0.0f;
                } else {
                    memset(j->ws->k_f32[r], 0, 128u * sizeof(float));
                }
            }
            if (do_v) memset(j->ws->v_f32[r], 0, 128u * sizeof(float));
        }
    }
}

static void img_attn_kv_pack_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_attn_kv_prep_job_t *j = (const img_attn_kv_prep_job_t *)arg;
    uint8_t *scr = q4_img_session_worker_scr(j->sess, wid);
    if (j->k_only) {
        /* Pre-pack SageAttention K block (4 tasks: 2 groups x 2 halves) -> O(N_kv) cache! */
        for (uint32_t t = wid; t < 4u; t += nw) {
            const uint32_t g    = t >> 1;
            const uint32_t half = t & 1u;
            int32_t  *sum_tmp = (int32_t  *)(scr +   0u);
            uint32_t *l1_tmp  = (uint32_t *)(scr + 128u);
            const int8_t *src_k = &j->ws->k_s8[half * 32u][g * 64u];
            uint8_t  *dst_w  = j->k_crot   + (size_t)g * 4096u + (size_t)half * 2048u;
            uint32_t *dst_b  = j->bias_i8  + (size_t)g * 256u  + (size_t)half * 128u;
            float    *dst_sc = j->sc_k_out + (size_t)g * 64u   + (size_t)half * 32u;
            q4_hmx_pack_wgt_32x64_s8_strided_v81(src_k, 128u, dst_w, sum_tmp, l1_tmp);
            q4_hvx_fill_i8_bias_hilo_f32_v81(dst_b, sum_tmp, l1_tmp, dst_sc,
                                             &j->ws->sk_i8[g][half * 32u], j->scale);
        }
        return;
    }
    if (j->sage_cached_blk) {
        /* Ultra-fast cached Sage path: 2 V pack tasks + 2 HVX VTCM copy tasks (k_crot & bias) */
        for (uint32_t t = wid; t < 4u; t += nw) {
            if (t == 0u) {
                q4_hvx_copy_vecs_v81(j->k_crot, j->sage_cached_blk->k_crot, 64u);
            } else if (t == 1u) {
                q4_hvx_copy_vecs_v81(j->bias_i8, j->sage_cached_blk->bias_i8, 16u);
            } else {
                const uint32_t c = t - 2u;
                q4_hmx_pack_col_Kx64_hf_v81(&j->ws->v_f16[0][c * 64u],
                                            j->v_crot + (size_t)c * 8192u, 64u, 128u);
            }
        }
        return;
    }
    /* 6 parallel tasks: 0..3 pack K (FP16 or uncached Sage S8 + hilo bias), 4..5 pack FP16 V */
    for (uint32_t t = wid; t < 6u; t += nw) {
        if (t < 4u) {
            if (j->use_sage) {
                const uint32_t g    = t >> 1;
                const uint32_t half = t & 1u;
                int32_t  *sum_tmp = (int32_t  *)(scr +   0u);
                uint32_t *l1_tmp  = (uint32_t *)(scr + 128u);
                const int8_t *src_k = &j->ws->k_s8[half * 32u][g * 64u];
                uint8_t  *dst_w  = j->k_crot   + (size_t)g * 4096u + (size_t)half * 2048u;
                uint32_t *dst_b  = j->bias_i8  + (size_t)g * 256u  + (size_t)half * 128u;
                float    *dst_sc = j->sc_k_out + (size_t)g * 64u   + (size_t)half * 32u;
                q4_hmx_pack_wgt_32x64_s8_strided_v81(src_k, 128u, dst_w, sum_tmp, l1_tmp);
                q4_hvx_fill_i8_bias_hilo_f32_v81(dst_b, sum_tmp, l1_tmp, dst_sc,
                                                 &j->ws->sk_i8[g][half * 32u], j->scale);
            } else {
                const uint32_t half = t >> 1;
                const uint32_t kc   = t & 1u;
                const uint16_t *src = &j->ws->k_f16[half * 32u][kc * 64u];
                uint8_t *dst0 = j->k_crot + (size_t)half * 8192u + (size_t)kc * 4096u;
                q4_hvx_pack_kt_32x64_crot_v81(src, 128u * 2u, dst0, dst0 + 2048u, (void *)scr);
            }
        } else {
            const uint32_t c = t - 4u;
            q4_hmx_pack_col_Kx64_hf_v81(&j->ws->v_f16[0][c * 64u],
                                        j->v_crot + (size_t)c * 8192u, 64u, 128u);
        }
    }
}

typedef struct {
    img_attn_ddr_ws_t *ws;
    const uint8_t     *s_crot;
    const float       *sc_k_eff;
    uint32_t           qb;
    uint32_t           qv;
    uint32_t           kb;
    uint32_t           kv;
    uint32_t           mode;
    int32_t            causal_offset;
    float              scale;
    int                use_sage;
    const uint8_t     *kv_mask;
} img_attn_sm_job_t;

static void img_attn_sage_epi_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_attn_sm_job_t *j = (const img_attn_sm_job_t *)arg;
    img_attn_ddr_ws_t *ws = j->ws;
    const uint32_t n_quads = (j->qv + 3u) >> 2;
    for (uint32_t q = wid; q < n_quads; q += nw) {
        const uint32_t r0 = q * 4u;
        const float *sx_ptrs[4] = {
            ws->sq_i8[r0 + 0u], ws->sq_i8[r0 + 1u],
            ws->sq_i8[r0 + 2u], ws->sq_i8[r0 + 3u]
        };
        float *yL[4] = { &ws->scores[r0 + 0u][0],  &ws->scores[r0 + 1u][0],
                         &ws->scores[r0 + 2u][0],  &ws->scores[r0 + 3u][0] };
        float *yR[4] = { &ws->scores[r0 + 0u][32], &ws->scores[r0 + 1u][32],
                         &ws->scores[r0 + 2u][32], &ws->scores[r0 + 3u][32] };
        q4_hmx_epi_u8s8_quad_half_f32_v81(j->s_crot + (size_t)q * 128u,         j->sc_k_eff,
                                          sx_ptrs, yL, 2u);
        q4_hmx_epi_u8s8_quad_half_f32_v81(j->s_crot + 4096u + (size_t)q * 128u, j->sc_k_eff + 32u,
                                          sx_ptrs, yR, 2u);
    }
}

static void img_attn_sm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_attn_sm_job_t *j = (const img_attn_sm_job_t *)arg;
    img_attn_ddr_ws_t *ws = j->ws;
    for (uint32_t r = wid; r < j->qv; r += nw) {
        uint32_t vc = j->kv;
        if (j->mode == Q4_IMG_ATTN_CAUSAL) {
            int64_t lim = (int64_t)(j->qb + r) + (int64_t)j->causal_offset - (int64_t)j->kb + 1;
            if (lim <= 0) {
                vc = 0u;
            } else if ((uint64_t)lim < (uint64_t)vc) {
                vc = (uint32_t)lim;
            }
        }
        if (vc == 0u) {
            ws->alpha[r] = 1.0f;
            ws->beta[r]  = 0.0f;
            memset(ws->p_f16[r], 0, 64u * sizeof(uint16_t));
            continue;
        }
        if (!j->use_sage) {
            q4_hvx_f16_unscale_64_v81(ws->scores[r], ws->s_f16[r], ws->sk,
                                      ws->sq[r] * j->scale, 0u);
        }
        if (vc < 64u) {
            for (uint32_t k = vc; k < 64u; k++) ws->scores[r][k] = -1.0e30f;
        }
        if (j->kv_mask) {
            const uint8_t *km = j->kv_mask + j->kb;
            for (uint32_t k = 0u; k < vc; k++) {
                if (km[k] == 0u) ws->scores[r][k] = -1.0e30f;
            }
        }
        float mb = q4_hvx_max64_f32_v81(ws->scores[r]);
        float l_blk = 0.0f;
        if (mb > -1.0e29f) {
            l_blk = q4_hvx_exp_sub_max_64_to_f16_sum_v81(ws->scores[r], mb, ws->p_f16[r]);
            if (vc < 64u) {
                memset(&ws->p_f16[r][vc], 0, (size_t)(64u - vc) * sizeof(uint16_t));
            }
            if (j->kv_mask) {
                const uint8_t *km = j->kv_mask + j->kb;
                for (uint32_t k = 0u; k < vc; k++) {
                    if (km[k] == 0u) ws->p_f16[r][k] = 0u;
                }
            }
        } else {
            memset(ws->p_f16[r], 0, 64u * sizeof(uint16_t));
            ws->alpha[r] = 1.0f;
            ws->beta[r]  = 0.0f;
            continue;
        }
        float mo = ws->m_state[r];
        float mn, a, b;
        if (mb > mo) {
            mn = mb;
            a  = (mo > -1.0e29f) ? expf(mo - mb) : 0.0f;
            b  = 1.0f;
        } else {
            mn = mo;
            a  = 1.0f;
            b  = expf(mb - mo);
        }
        ws->m_state[r] = mn;
        ws->l_state[r] = ws->l_state[r] * a + b * l_blk;
        ws->alpha[r]   = a;
        ws->beta[r]    = b;
    }
}

typedef struct {
    img_attn_ddr_ws_t *ws;
    uint32_t           qv;
} img_attn_oacc_job_t;

static void img_attn_oacc_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_attn_oacc_job_t *j = (const img_attn_oacc_job_t *)arg;
    img_attn_ddr_ws_t *ws = j->ws;
    for (uint32_t r = wid; r < j->qv; r += nw) {
        const float a = ws->alpha[r];
        const float b = ws->beta[r];
        if (a == 1.0f && b == 0.0f) continue;
        float *orow = ws->o_acc[r];
        if (a == 0.0f) {
            memset(orow, 0, 128u * sizeof(float));
        } else if (a != 1.0f) {
            q4_hvx_vec_scale_f32_v81(orow, a, 128u);
        }
        if (b != 0.0f) {
            q4_hvx_f16_unscale_64_v81(orow +  0u, &ws->o_f16[r][0],  ws->sc_v +  0u, b, 1u);
            q4_hvx_f16_unscale_64_v81(orow + 64u, &ws->o_f16[r][64], ws->sc_v + 64u, b, 1u);
        }
    }
}

static int img_attn_hd128_hmx(q4_img_session_t *sess, const q4_img_attn_params_t *p,
                              float scale, const uint8_t *kv_mask) {
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    if (!vtcm || !vtcm->overlay_base || !q4_img_session_hmx_available(sess)) {
        return Q4_ERR_HMX_LOCK;
    }
    q4_img_attn_vtcm_layout_t vlay;
    if (!q4_img_attn_plan_vtcm(&vlay, (uintptr_t)vtcm->overlay_base, vtcm->overlay_bytes)) {
        return Q4_ERR_OOM_VTCM;
    }

    img_attn_ddr_ws_t *ws = (img_attn_ddr_ws_t *)attn_alloc_aligned(128u, sizeof(*ws));
    if (!ws) return Q4_ERR_INTERNAL;

    /* Initialize 256B FP16 identity bias in DDR and HVX-copy to VTCM (0 scalar VTCM!) */
    uint32_t bias_id_ddr[64] __attribute__((aligned(128)));
    for (uint32_t i = 0u; i < 32u; i++) bias_id_ddr[i] = 0x00003C00u;
    for (uint32_t i = 32u; i < 64u; i++) bias_id_ddr[i] = 0u;
    uint32_t *bias_id_vtcm = (uint32_t *)(vtcm->overlay_base + vlay.off_bias_id);
    uint32_t *bias_i8_vtcm = (uint32_t *)(vtcm->overlay_base + vlay.off_bias_i8);
    q4_hvx_copy_vecs_v81(bias_id_vtcm, bias_id_ddr, 2u);

    uint8_t *q_crot = vtcm->overlay_base + vlay.off_q_crot;
    uint8_t *k_crot[2] = {
        vtcm->overlay_base + vlay.off_k_crot[0],
        vtcm->overlay_base + vlay.off_k_crot[1]
    };
    uint8_t *v_crot[2] = {
        vtcm->overlay_base + vlay.off_v_crot[0],
        vtcm->overlay_base + vlay.off_v_crot[1]
    };
    uint8_t *s_crot = vtcm->overlay_base + vlay.off_s_crot;
    uint8_t *p_crot = vtcm->overlay_base + vlay.off_p_crot;
    uint8_t *o_crot = vtcm->overlay_base + vlay.off_o_crot;

    const float *Q     = (const float *)(uintptr_t)p->q_va;
    const float *K     = (const float *)(uintptr_t)p->k_va;
    const float *V     = (const float *)(uintptr_t)p->v_va;
    const float *K_pre = (const float *)(uintptr_t)p->k_prefix_va;
    const float *V_pre = (const float *)(uintptr_t)p->v_prefix_va;
    float       *O     = (float       *)(uintptr_t)p->o_va;

    const uint32_t n_q        = p->n_q;
    const uint32_t n_heads    = p->n_heads;
    const uint32_t n_kv_heads = p->n_kv_heads;
    const uint32_t gqa        = n_heads / n_kv_heads;
    const uint32_t np         = (p->mode == Q4_IMG_ATTN_PREFIX_KV) ? p->n_prefix : 0u;
    const uint32_t total_kv   = np + p->n_kv;
    const int      use_sage   = ((p->flags & IMG_ATTN_FLAG_SAGE_INT8_QK) != 0u) ? 1 : 0;
    const uint32_t n_kblk     = (total_kv + 63u) >> 6;
    img_attn_sage_kblk_t *sage_k_cache = NULL;
    if (use_sage && total_kv > 0u && total_kv <= 4096u) {
        sage_k_cache = (img_attn_sage_kblk_t *)attn_alloc_aligned(128u,
                                               (size_t)n_kblk * sizeof(*sage_k_cache));
    }

    int rc = Q4_OK;
    for (uint32_t kh = 0u; kh < n_kv_heads && rc == Q4_OK; kh++) {
        /* SageAttention v1: channel-wise K mean-centering + O(N_kv) pre-packed S8 crotons
         * (computed ONCE per KV head — shared across all GQA query heads & all B_q blocks!). */
        if (use_sage) {
            memset(ws->k_mean, 0, sizeof(ws->k_mean));
            if (total_kv > 0u) {
                uint32_t n_valid = 0u;
                for (uint32_t ki = 0u; ki < total_kv; ki++) {
                    if (kv_mask && kv_mask[ki] == 0u) continue;
                    const float *kr = attn_kv_row_ptr(K_pre, K, np, n_kv_heads, 128u, kh, ki);
                    if ((((uintptr_t)kr) & 127u) == 0u) {
                        q4_hvx_vec_add_f32_v81(ws->k_mean, ws->k_mean, kr, 128u);
                    } else {
                        for (uint32_t d = 0u; d < 128u; d++) ws->k_mean[d] += kr[d];
                    }
                    n_valid++;
                }
                if (n_valid > 0u) {
                    q4_hvx_vec_scale_f32_v81(ws->k_mean, 1.0f / (float)n_valid, 128u);
                }
            }
            if (sage_k_cache) {
                for (uint32_t blk = 0u; blk < n_kblk; blk++) {
                    uint32_t kb = blk << 6;
                    uint32_t kv = (kb + 64u <= total_kv) ? 64u : (total_kv - kb);
                    img_attn_kv_prep_job_t kpj;
                    memset(&kpj, 0, sizeof(kpj));
                    kpj.sess       = sess;
                    kpj.ws         = ws;
                    kpj.K          = K;
                    kpj.K_pre      = K_pre;
                    kpj.k_crot     = sage_k_cache[blk].k_crot;
                    kpj.bias_i8    = sage_k_cache[blk].bias_i8;
                    kpj.sc_k_out   = sage_k_cache[blk].sc_k_eff;
                    kpj.n_prefix   = np;
                    kpj.n_kv_heads = n_kv_heads;
                    kpj.kh         = kh;
                    kpj.kb         = kb;
                    kpj.kv         = kv;
                    kpj.use_sage   = 1;
                    kpj.k_only     = 1;
                    kpj.scale      = scale;
                    q4_img_pool_dispatch(sess, img_attn_kv_gather_worker, &kpj);
                    q4_img_pool_dispatch(sess, img_attn_kv_pack_worker, &kpj);
                }
            }
        }

        for (uint32_t h_off = 0u; h_off < gqa && rc == Q4_OK; h_off++) {
            const uint32_t h = kh * gqa + h_off;
            for (uint32_t qb = 0u; qb < n_q && rc == Q4_OK; qb += 64u) {
                const uint32_t qv = (qb + 64u <= n_q) ? 64u : (n_q - qb);
                const uint32_t n_halves = (qv > 32u) ? 2u : 1u;

                /* 1. Gather Q[qb..qb+qv-1, h, 0..127] -> FP16 or Sage U8 -> VTCM q_crot */
                for (uint32_t r = 0u; r < qv; r++) {
                    const float *qr = Q + ((size_t)(qb + r) * n_heads + h) * 128u;
                    memcpy(ws->q_f32[r], qr, 128u * sizeof(float));
                    ws->m_state[r] = -FLT_MAX;
                    ws->l_state[r] = 0.0f;
                }
                if (qv < 64u) {
                    memset(ws->q_f32[qv], 0, (size_t)(64u - qv) * 128u * sizeof(float));
                }
                memset(ws->o_acc, 0, (size_t)qv * 128u * sizeof(float));

                if (use_sage) {
                    for (uint32_t r = 0u; r < 64u; r++) {
                        q4_hmx_quant_act_u8_row_v81((r < qv) ? ws->q_f32[r] : NULL,
                                                    2u, ws->q_u8[r], ws->sq_i8[r]);
                    }
                    q4_hmx_pack_act_64xK_u8_v81(&ws->q_u8[0][0], q_crot, 128u);
                } else {
                    q4_hvx_f32_to_f16_perrow_128_v81(&ws->q_f32[0][0], &ws->q_f16[0][0], ws->sq, 64u);
                    q4_hmx_pack_row_32xK_hf_v81(&ws->q_f16[0][0], q_crot, 128u);
                    if (n_halves > 1u) {
                        q4_hmx_pack_row_32xK_hf_v81(&ws->q_f16[32][0], q_crot + 8192u, 128u);
                    }
                }

                /* 2. Stream B_kv=64 blocks through HMX Q*K^T -> FP32 online softmax -> HMX P*V */
                for (uint32_t kb = 0u; kb < total_kv && rc == Q4_OK; kb += 64u) {
                    if (p->mode == Q4_IMG_ATTN_CAUSAL) {
                        int64_t q_max = (int64_t)(qb + qv - 1u) + (int64_t)p->causal_offset;
                        if ((int64_t)kb > q_max) break;
                    }
                    const uint32_t blk  = kb >> 6;
                    const uint32_t kv   = (kb + 64u <= total_kv) ? 64u : (total_kv - kb);
                    const uint32_t slot = blk & 1u;
                    const img_attn_sage_kblk_t *cblk = (use_sage && sage_k_cache) ? &sage_k_cache[blk] : NULL;

                    /* 2a. Gather & quantize/scale K (or reuse cached Sage K) and V (FP16), pack VTCM */
                    img_attn_kv_prep_job_t kvj;
                    memset(&kvj, 0, sizeof(kvj));
                    kvj.sess            = sess;
                    kvj.ws              = ws;
                    kvj.K               = K;
                    kvj.V               = V;
                    kvj.K_pre           = K_pre;
                    kvj.V_pre           = V_pre;
                    kvj.k_crot          = k_crot[slot];
                    kvj.v_crot          = v_crot[slot];
                    kvj.bias_i8         = bias_i8_vtcm;
                    kvj.sc_k_out        = ws->sc_k_eff;
                    kvj.sage_cached_blk = cblk;
                    kvj.n_prefix        = np;
                    kvj.n_kv_heads      = n_kv_heads;
                    kvj.kh              = kh;
                    kvj.kb              = kb;
                    kvj.kv              = kv;
                    kvj.use_sage        = use_sage;
                    kvj.k_only          = 0;
                    kvj.scale           = scale;
                    q4_img_pool_dispatch(sess, img_attn_kv_gather_worker, &kvj);

                    if (!use_sage) {
                        q4_hvx_f32_to_f16_perrow_128_v81(&ws->k_f32[0][0], &ws->k_f16[0][0], ws->sk, 64u);
                    }
                    q4_hvx_f32_to_f16_percol_128_v81(&ws->v_f32[0][0], &ws->v_f16[0][0], ws->sc_v, 64u);
                    q4_img_pool_dispatch(sess, img_attn_kv_pack_worker, &kvj);

                    /* 2b. Pure-HMX Q * K^T on Thread 9 (FP16 OR 2x-throughput Sage U8xS8!) */
                    img_attn_hmx_arg_t ha;
                    ha.q_crot   = q_crot;
                    ha.k_crot   = k_crot[slot];
                    ha.v_crot   = v_crot[slot];
                    ha.s_crot   = s_crot;
                    ha.p_crot   = p_crot;
                    ha.o_crot   = o_crot;
                    ha.bias_id  = bias_id_vtcm;
                    ha.bias_i8  = bias_i8_vtcm;
                    ha.n_halves = n_halves;

                    rc = q4_img_session_hmx_submit(sess,
                             use_sage ? img_attn_hmx_sage_qk_cb : img_attn_hmx_qk_cb, &ha);
                    if (rc == Q4_OK) rc = q4_img_session_hmx_wait(sess);
                    if (rc != Q4_OK) break;

                    /* 2c. Epilogue -> strict FP32 online softmax -> pack FP16 P */
                    img_attn_sm_job_t smj;
                    smj.ws            = ws;
                    smj.s_crot        = s_crot;
                    smj.sc_k_eff      = cblk ? cblk->sc_k_eff : ws->sc_k_eff;
                    smj.qb            = qb;
                    smj.qv            = qv;
                    smj.kb            = kb;
                    smj.kv            = kv;
                    smj.mode          = p->mode;
                    smj.causal_offset = p->causal_offset;
                    smj.scale         = scale;
                    smj.use_sage      = use_sage;
                    smj.kv_mask       = kv_mask;
                    if (use_sage) {
                        q4_img_pool_dispatch(sess, img_attn_sage_epi_worker, &smj);
                    } else {
                        q4_hmx_unpack_out_32x64_hf_v81(s_crot, &ws->s_f16[0][0], 64u);
                        if (n_halves > 1u) {
                            q4_hmx_unpack_out_32x64_hf_v81(s_crot + 4096u, &ws->s_f16[32][0], 64u);
                        }
                    }
                    q4_img_pool_dispatch(sess, img_attn_sm_worker, &smj);

                    if (qv < 64u) {
                        memset(ws->p_f16[qv], 0, (size_t)(64u - qv) * 64u * sizeof(uint16_t));
                    }
                    q4_hmx_pack_row_32xK_hf_v81(&ws->p_f16[0][0], p_crot, 64u);
                    if (n_halves > 1u) {
                        q4_hmx_pack_row_32xK_hf_v81(&ws->p_f16[32][0], p_crot + 4096u, 64u);
                    }

                    /* 2d. Pure-HMX FP16 P * V on Thread 9 */
                    rc = q4_img_session_hmx_submit(sess, img_attn_hmx_pv_cb, &ha);
                    if (rc == Q4_OK) rc = q4_img_session_hmx_wait(sess);
                    if (rc != Q4_OK) break;

                    /* 2e. Unpack O_f16 -> strict FP32 online rescale & accumulate */
                    for (uint32_t half = 0u; half < n_halves; half++) {
                        q4_hmx_unpack_out_32x64_hf_v81(o_crot + (size_t)half * 8192u +    0u,
                                                       &ws->o_f16[half * 32u][0],  128u);
                        q4_hmx_unpack_out_32x64_hf_v81(o_crot + (size_t)half * 8192u + 4096u,
                                                       &ws->o_f16[half * 32u][64], 128u);
                    }
                    img_attn_oacc_job_t oaj = { ws, qv };
                    q4_img_pool_dispatch(sess, img_attn_oacc_worker, &oaj);
                }

                if (rc != Q4_OK) break;

                /* 3. Final 1 / l_state normalization -> O[qb..qb+qv-1, h, 0..127] */
                for (uint32_t r = 0u; r < qv; r++) {
                    float *dst = O + ((size_t)(qb + r) * n_heads + h) * 128u;
                    float ls = ws->l_state[r];
                    if (ls > 0.0f && isfinite(ls)) {
                        float inv_l = 1.0f / ls;
                        q4_hvx_vec_scale_f32_v81(ws->o_acc[r], inv_l, 128u);
                        memcpy(dst, ws->o_acc[r], 128u * sizeof(float));
                    } else {
                        memset(dst, 0, 128u * sizeof(float));
                    }
                }
            }
        }
    }

    free(sage_k_cache);
    free(ws);
    return rc;
}
#endif /* __hexagon__ */

int q4_img_attn_run_masked(q4_img_session_t *sess, const q4_img_attn_params_t *p,
                           const uint8_t *kv_mask) {
    if (!sess || !p || p->n_q == 0u || p->n_heads == 0u || p->n_kv_heads == 0u ||
        p->head_dim == 0u || p->head_dim > 256u || (p->n_heads % p->n_kv_heads) != 0u ||
        p->q_va == 0ULL || p->o_va == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }
    if (p->n_kv > 0u && (p->k_va == 0ULL || p->v_va == 0ULL)) return Q4_ERR_INVALID_ARG;
    if (p->mode == Q4_IMG_ATTN_PREFIX_KV && p->n_prefix > 0u &&
        (p->k_prefix_va == 0ULL || p->v_prefix_va == 0ULL)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (p->mode > Q4_IMG_ATTN_PREFIX_KV) return Q4_ERR_INVALID_ARG;

    const float scale = (p->attn_scale != 0.0f) ? p->attn_scale
                                               : (1.0f / sqrtf((float)p->head_dim));
    const int use_ref = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;

#ifdef __hexagon__
    if (!use_ref && p->head_dim == 128u && q4_img_session_hmx_available(sess)) {
        int rc = img_attn_hd128_hmx(sess, p, scale, kv_mask);
        if (rc == Q4_OK) return Q4_OK;
        if (rc != Q4_ERR_HMX_LOCK && rc != Q4_ERR_OOM_VTCM) return rc;
    }
#endif

    img_attn_ref_job_t rj;
    rj.Q             = (const float *)(uintptr_t)p->q_va;
    rj.K             = (const float *)(uintptr_t)p->k_va;
    rj.V             = (const float *)(uintptr_t)p->v_va;
    rj.K_pre         = (const float *)(uintptr_t)p->k_prefix_va;
    rj.V_pre         = (const float *)(uintptr_t)p->v_prefix_va;
    rj.O             = (float       *)(uintptr_t)p->o_va;
    rj.n_q           = p->n_q;
    rj.n_kv          = p->n_kv;
    rj.n_prefix      = p->n_prefix;
    rj.n_heads       = p->n_heads;
    rj.n_kv_heads    = p->n_kv_heads;
    rj.head_dim      = p->head_dim;
    rj.mode          = p->mode;
    rj.causal_offset = p->causal_offset;
    rj.scale         = scale;
    rj.kv_mask       = kv_mask;
    q4_img_pool_dispatch(sess, img_attn_ref_worker, &rj);
    return Q4_OK;
}

int q4_img_attn_run(q4_img_session_t *sess, const q4_img_attn_params_t *p) {
    return q4_img_attn_run_masked(sess, p, NULL);
}

/* =========================================================================
 * 4. N-Axis mRoPE & 1D NeoX RoPE Dispatcher (q4_img_mrope_run)
 * ========================================================================= */

typedef struct {
    float       *x;
    const float *cos_tab;
    const float *sin_tab;
    uint32_t     n_tok;
    uint32_t     n_heads;
    uint32_t     is_neox;
    int          use_ref;
} img_mrope_job_t;

static void img_mrope_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_mrope_job_t *j = (const img_mrope_job_t *)arg;
    const uint32_t chunk = (j->n_tok + nw - 1u) / nw;
    const uint32_t t0    = wid * chunk;
    if (t0 >= j->n_tok) return;
    const uint32_t t1    = (t0 + chunk < j->n_tok) ? (t0 + chunk) : j->n_tok;
    const uint32_t nt    = t1 - t0;

#ifdef __hexagon__
    if (!j->use_ref && j->is_neox == 0u) {
        q4_hvx_mrope_naxis_hd128_f32_v81(
            j->x + (size_t)t0 * j->n_heads * 128u,
            j->cos_tab + (size_t)t0 * 64u,
            j->sin_tab + (size_t)t0 * 64u,
            nt, j->n_heads);
        return;
    }
    if (!j->use_ref && j->is_neox == 1u) {
        for (uint32_t t = t0; t < t1; t++) {
            const float *c = j->cos_tab + (size_t)t * 64u;
            const float *s = j->sin_tab + (size_t)t * 64u;
            if ((((uintptr_t)c | (uintptr_t)s) & 127u) == 0u) {
                q4_hvx_rope_neox128_f32_v81(j->x + (size_t)t * j->n_heads * 128u,
                                            j->n_heads, 128u * sizeof(float), c, s);
                continue;
            }
            for (uint32_t h = 0u; h < j->n_heads; h++) {
                float *xh = j->x + ((size_t)t * j->n_heads + h) * 128u;
                for (uint32_t p = 0u; p < 64u; p++) {
                    float a = xh[p], b = xh[p + 64u];
                    xh[p]       = a * c[p] - b * s[p];
                    xh[p + 64u] = b * c[p] + a * s[p];
                }
            }
        }
        return;
    }
    if (!j->use_ref && j->is_neox == 2u) {
        for (uint32_t t = t0; t < t1; t++) {
            const float *c = j->cos_tab + (size_t)t * 64u;
            const float *s = j->sin_tab + (size_t)t * 64u;
            if ((((uintptr_t)c | (uintptr_t)s) & 127u) == 0u) {
                q4_hvx_rope_neox64_f32_v81(j->x + (size_t)t * j->n_heads * 128u,
                                           j->n_heads, 128u * sizeof(float), c, s);
                continue;
            }
            for (uint32_t h = 0u; h < j->n_heads; h++) {
                float *xh = j->x + ((size_t)t * j->n_heads + h) * 128u;
                for (uint32_t p = 0u; p < 32u; p++) {
                    float a = xh[p], b = xh[p + 32u];
                    xh[p]       = a * c[p] - b * s[p];
                    xh[p + 32u] = b * c[p] + a * s[p];
                }
            }
        }
        return;
    }
#endif

    for (uint32_t t = t0; t < t1; t++) {
        const float *c = j->cos_tab + (size_t)t * 64u;
        const float *s = j->sin_tab + (size_t)t * 64u;
        for (uint32_t h = 0u; h < j->n_heads; h++) {
            float *xh = j->x + ((size_t)t * j->n_heads + h) * 128u;
            if (j->is_neox == 2u) {
                for (uint32_t p = 0u; p < 32u; p++) {
                    float a = xh[p], b = xh[p + 32u];
                    xh[p]       = a * c[p] - b * s[p];
                    xh[p + 32u] = b * c[p] + a * s[p];
                }
            } else if (j->is_neox == 1u) {
                for (uint32_t p = 0u; p < 64u; p++) {
                    float a = xh[p], b = xh[p + 64u];
                    xh[p]       = a * c[p] - b * s[p];
                    xh[p + 64u] = b * c[p] + a * s[p];
                }
            } else {
                for (uint32_t p = 0u; p < 64u; p++) {
                    float a = xh[2u * p], b = xh[2u * p + 1u];
                    xh[2u * p]      = a * c[p] - b * s[p];
                    xh[2u * p + 1u] = a * s[p] + b * c[p];
                }
            }
        }
    }
}

int q4_img_mrope_run(q4_img_session_t *sess, const q4_img_mrope_params_t *p) {
    if (!sess || !p || p->n_tok == 0u || p->n_heads == 0u || p->is_neox > 2u ||
        p->x_va == 0ULL || p->cos_va == 0ULL || p->sin_va == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }
    img_mrope_job_t mj;
    mj.x       = (float       *)(uintptr_t)p->x_va;
    mj.cos_tab = (const float *)(uintptr_t)p->cos_va;
    mj.sin_tab = (const float *)(uintptr_t)p->sin_va;
    mj.n_tok   = p->n_tok;
    mj.n_heads = p->n_heads;
    mj.is_neox = p->is_neox;
    mj.use_ref = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    q4_img_pool_dispatch(sess, img_mrope_worker, &mj);
    return Q4_OK;
}

/* =========================================================================
 * 5. Strict FP32/QF32 AdaLN-Zero & Gated Residual Dispatcher (q4_img_adaln_run)
 * ========================================================================= */

typedef struct {
    float       *dst;
    const float *x;
    const float *shift;
    const float *scale;
    const float *gate;
    uint32_t     n_tok;
    uint32_t     hidden;
    float        eps;
    uint32_t     op_kind;
    uint32_t     per_tok_mod;
    int          use_ref;
} img_adaln_job_t;

static void img_adaln_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_adaln_job_t *j = (const img_adaln_job_t *)arg;
    const uint32_t D = j->hidden;
    for (uint32_t t = wid; t < j->n_tok; t += nw) {
        float       *dr = j->dst + (size_t)t * D;
        const float *xr = j->x   + (size_t)t * D;
        if (j->op_kind == 1u) {
            const float *gr = j->per_tok_mod ? (j->gate + (size_t)t * D) : j->gate;
#ifdef __hexagon__
            if (!j->use_ref && (D & 31u) == 0u) {
                q4_hvx_gate_res_add_f32_v81(dr, gr, xr, D);
                continue;
            }
#endif
            for (uint32_t d = 0u; d < D; d++) dr[d] += gr[d] * xr[d];
        } else {
            const float *sh = (j->shift && j->per_tok_mod) ? (j->shift + (size_t)t * D) : j->shift;
            const float *sc = (j->scale && j->per_tok_mod) ? (j->scale + (size_t)t * D) : j->scale;
#ifdef __hexagon__
            if (!j->use_ref && (D & 31u) == 0u) {
                q4_hvx_adaln_mod_f32_v81(dr, xr, sh, sc, D, j->eps);
                continue;
            }
#endif
            double sum = 0.0;
            for (uint32_t d = 0u; d < D; d++) sum += (double)xr[d];
            double mean = sum / (double)D;
            double vs = 0.0;
            for (uint32_t d = 0u; d < D; d++) {
                double df = (double)xr[d] - mean;
                vs += df * df;
            }
            float inv = 1.0f / sqrtf((float)(vs / (double)D) + j->eps);
            for (uint32_t d = 0u; d < D; d++) {
                float v = (float)((double)xr[d] - mean) * inv;
                if (sc) v *= (1.0f + sc[d]);
                if (sh) v += sh[d];
                dr[d] = v;
            }
        }
    }
}

int q4_img_adaln_run(q4_img_session_t *sess, const q4_img_adaln_params_t *p) {
    if (!sess || !p || p->n_tok == 0u || p->hidden_size == 0u ||
        p->dst_va == 0ULL || p->x_va == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }
    if (p->op_kind == 1u && p->gate_va == 0ULL) return Q4_ERR_INVALID_ARG;
    if (p->op_kind > 1u) return Q4_ERR_INVALID_ARG;

    img_adaln_job_t aj;
    aj.dst         = (float       *)(uintptr_t)p->dst_va;
    aj.x           = (const float *)(uintptr_t)p->x_va;
    aj.shift       = (const float *)(uintptr_t)p->shift_va;
    aj.scale       = (const float *)(uintptr_t)p->scale_va;
    aj.gate        = (const float *)(uintptr_t)p->gate_va;
    aj.n_tok       = p->n_tok;
    aj.hidden      = p->hidden_size;
    aj.eps         = (p->eps > 0.0f) ? p->eps : 1.0e-6f;
    aj.op_kind     = p->op_kind;
    aj.per_tok_mod = p->per_tok_mod;
    aj.use_ref     = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    q4_img_pool_dispatch(sess, img_adaln_worker, &aj);
    return Q4_OK;
}
