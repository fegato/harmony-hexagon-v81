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

int q4_img_attn_plan_vtcm_resident_g(q4_img_attn_res_vtcm_t *L,
                                     uintptr_t base_va, size_t budget_bytes,
                                     uint32_t n_kblk, uint32_t batch_g, int use_sage) {
    if (!L || n_kblk == 0u || n_kblk > Q4_IMG_ATTN_MAX_RES_BLKS ||
        batch_g == 0u || batch_g > Q4_IMG_ATTN_MAX_BATCH_G) {
        if (L) memset(L, 0, sizeof(*L));
        return 0;
    }
    memset(L, 0, sizeof(*L));
    const size_t guard = Q4_IMG_VTCM_HMX_GUARD_BYTES;
    const size_t kb_sz = use_sage ? 8192u : 16384u;
    const size_t qb_sz = use_sage ? 8192u : 16384u;
    size_t off = 0u;

    /* Resident Q crotons: 8 KiB (Sage U8) or 16 KiB (FP16) */
    off = q4_img_vtcm_sec_off(off, qb_sz, 4096u, guard, base_va);
    L->off_q_crot = off;
    off += qb_sz;

    /* Batched double-buffered S = Q * K^T crotons: 2 x batch_g x 8 KiB (Sage G=128 & FP16!) */
    for (uint32_t s = 0u; s < 2u; s++) {
        for (uint32_t gi = 0u; gi < batch_g; gi++) {
            off = q4_img_vtcm_sec_off(off, 8192u, 2048u, guard, base_va);
            L->off_s_crot[s][gi] = off;
            off += 8192u;
        }
    }

    /* Batched double-buffered P = softmax(S) crotons: 2 x batch_g x 8 KiB */
    for (uint32_t s = 0u; s < 2u; s++) {
        for (uint32_t gi = 0u; gi < batch_g; gi++) {
            off = q4_img_vtcm_sec_off(off, 8192u, 4096u, guard, base_va);
            L->off_p_crot[s][gi] = off;
            off += 8192u;
        }
    }

    /* Batched double-buffered O = P * V crotons: 2 x batch_g x 16 KiB */
    for (uint32_t s = 0u; s < 2u; s++) {
        for (uint32_t gi = 0u; gi < batch_g; gi++) {
            off = q4_img_vtcm_sec_off(off, 16384u, 2048u, guard, base_va);
            L->off_o_crot[s][gi] = off;
            off += 16384u;
        }
    }

    /* Identity FP16 bias block: 2 KiB */
    off = q4_img_vtcm_sec_off(off, 2048u, 2048u, guard, base_va);
    L->off_bias_id = off;
    off += 2048u;

    /* All O(N_kv) pre-packed K, optional Sage i8 bias, and V crotons resident in VTCM */
    for (uint32_t blk = 0u; blk < n_kblk; blk++) {
        off = q4_img_vtcm_sec_off(off, kb_sz, 4096u, guard, base_va);
        L->off_k_blk[blk] = off;
        off += kb_sz;

        if (use_sage) {
            off = q4_img_vtcm_sec_off(off, 2048u, 2048u, guard, base_va);
            L->off_b_blk[blk] = off;
            off += 2048u;
        }

        off = q4_img_vtcm_sec_off(off, 16384u, 4096u, guard, base_va);
        L->off_v_blk[blk] = off;
        off += 16384u;

        if (off + guard > budget_bytes) {
            memset(L, 0, sizeof(*L));
            return 0;
        }
    }

    L->k_blk_bytes = kb_sz;
    L->n_kblk      = n_kblk;
    L->batch_g     = batch_g;
    L->use_sage    = use_sage ? 1 : 0;
    L->hmx_end     = off + guard;
    L->total_bytes = L->hmx_end;
    L->valid       = 1;
    return 1;
}

int q4_img_attn_plan_vtcm_resident(q4_img_attn_res_vtcm_t *L,
                                   uintptr_t base_va, size_t budget_bytes,
                                   uint32_t n_kblk, int use_sage) {
    return q4_img_attn_plan_vtcm_resident_g(L, base_va, budget_bytes, n_kblk, 1u, use_sage);
}

/* v2.1 #894 4 MiB VTCM TLB Page-Safe Planner for head_dim=64 VTCM-Resident Attention.
 * Packs Q + 2*bg*(S+P+O) + bias_id, then K_blk[0..n-1] (4K Sage / 8K FP16), V_blk[0..n-1] (8K),
 * and B_blk[0..n-1] (2K Sage) with zero 4K alignment gaps (~0.95-1.15 MiB at S=3,510 LTX-Video!). */
int q4_img_attn_plan_vtcm_resident_hd64_g(q4_img_attn_res_vtcm_t *L,
                                          uintptr_t base_va, size_t budget_bytes,
                                          uint32_t n_kblk, uint32_t batch_g, int use_sage) {
    if (!L || n_kblk == 0u || n_kblk > Q4_IMG_ATTN_MAX_RES_BLKS ||
        batch_g == 0u || batch_g > Q4_IMG_ATTN_MAX_BATCH_G) {
        if (L) memset(L, 0, sizeof(*L));
        return 0;
    }
    memset(L, 0, sizeof(*L));
    const size_t guard = Q4_IMG_VTCM_HMX_GUARD_BYTES;
    const size_t qb_sz = use_sage ? 4096u : 8192u;
    const size_t kb_sz = use_sage ? 4096u : 8192u;
    size_t off = 0u;

    /* Resident Q crotons: 4 KiB (Sage 64x64 U8) or 8 KiB (FP16 64x64) */
    off = q4_img_vtcm_sec_off(off, qb_sz, 4096u, guard, base_va);
    L->off_q_crot = off;
    off += qb_sz;

    /* Batched double-buffered S = Q * K^T crotons: 2 x batch_g x 8 KiB */
    for (uint32_t s = 0u; s < 2u; s++) {
        for (uint32_t gi = 0u; gi < batch_g; gi++) {
            off = q4_img_vtcm_sec_off(off, 8192u, 2048u, guard, base_va);
            L->off_s_crot[s][gi] = off;
            off += 8192u;
        }
    }

    /* Batched double-buffered P = softmax(S) crotons: 2 x batch_g x 8 KiB */
    for (uint32_t s = 0u; s < 2u; s++) {
        for (uint32_t gi = 0u; gi < batch_g; gi++) {
            off = q4_img_vtcm_sec_off(off, 8192u, 4096u, guard, base_va);
            L->off_p_crot[s][gi] = off;
            off += 8192u;
        }
    }

    /* Batched double-buffered O = P * V crotons: 2 x batch_g x 8 KiB (64x64 FP16!) */
    for (uint32_t s = 0u; s < 2u; s++) {
        for (uint32_t gi = 0u; gi < batch_g; gi++) {
            off = q4_img_vtcm_sec_off(off, 8192u, 2048u, guard, base_va);
            L->off_o_crot[s][gi] = off;
            off += 8192u;
        }
    }

    /* Identity FP16 bias block: 2 KiB */
    off = q4_img_vtcm_sec_off(off, 2048u, 2048u, guard, base_va);
    L->off_bias_id = off;
    off += 2048u;

    /* Contiguous K blocks (4K Sage / 8K FP16), then V blocks (8K), then Sage B blocks (2K). */
    for (uint32_t blk = 0u; blk < n_kblk; blk++) {
        off = q4_img_vtcm_sec_off(off, kb_sz, 4096u, guard, base_va);
        L->off_k_blk[blk] = off;
        off += kb_sz;
        if (off + guard > budget_bytes) {
            memset(L, 0, sizeof(*L));
            return 0;
        }
    }
    for (uint32_t blk = 0u; blk < n_kblk; blk++) {
        off = q4_img_vtcm_sec_off(off, 8192u, 4096u, guard, base_va);
        L->off_v_blk[blk] = off;
        off += 8192u;
        if (off + guard > budget_bytes) {
            memset(L, 0, sizeof(*L));
            return 0;
        }
    }
    if (use_sage) {
        for (uint32_t blk = 0u; blk < n_kblk; blk++) {
            off = q4_img_vtcm_sec_off(off, 2048u, 2048u, guard, base_va);
            L->off_b_blk[blk] = off;
            off += 2048u;
            if (off + guard > budget_bytes) {
                memset(L, 0, sizeof(*L));
                return 0;
            }
        }
    }

    L->k_blk_bytes = kb_sz;
    L->n_kblk      = n_kblk;
    L->batch_g     = batch_g;
    L->use_sage    = use_sage ? 1 : 0;
    L->hmx_end     = off + guard;
    L->total_bytes = L->hmx_end;
    L->valid       = 1;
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
    uint32_t     o_tok_stride;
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

            float *dst = j->O + (size_t)qi * j->o_tok_stride + (size_t)h * D;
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
    Q4_IMG_HMX_GEMM_GRID_HF(a->q_crot, a->k_crot, a->s_crot, a->bias_id,
                            a->n_halves | (2u << 8) | (4u << 16),
                            2u | (1u << 8));
}

/* Pure-HMX Thread-9 callback: SageAttention v1 G=128 U8xS8 Q * K_c^T ([64x128]*[128x64], 0 HVX!). */
static __attribute__((noinline)) void img_attn_hmx_sage_qk_cb(void *arg) {
    const img_attn_hmx_arg_t *a = (const img_attn_hmx_arg_t *)arg;
    q4_img_hmx_gemm_64x64_k_u8s8_dual_v81(a->q_crot, a->k_crot, a->s_crot, a->bias_i8, 128u);
}

/* Pure-HMX Thread-9 callback: P * V ([32x64] * [64x128] per half, ZERO HVX!). */
static __attribute__((noinline)) void img_attn_hmx_pv_cb(void *arg) {
    const img_attn_hmx_arg_t *a = (const img_attn_hmx_arg_t *)arg;
    Q4_IMG_HMX_GEMM_GRID_HF(a->p_crot, a->v_crot, a->o_crot, a->bias_id,
                            a->n_halves | (4u << 8) | (2u << 16),
                            4u | (1u << 8));
}

/* Wave v1.5.2 Batched Pure-HMX Thread-9 Callbacks (ZERO HVX instructions!). */
typedef struct {
    const uint8_t  *q_crot;
    const uint8_t  *k_crot[Q4_IMG_ATTN_MAX_BATCH_G];
    const uint8_t  *v_crot[Q4_IMG_ATTN_MAX_BATCH_G];
    uint8_t        *s_crot[Q4_IMG_ATTN_MAX_BATCH_G];
    const uint8_t  *p_crot[Q4_IMG_ATTN_MAX_BATCH_G];
    uint8_t        *o_crot[Q4_IMG_ATTN_MAX_BATCH_G];
    const uint32_t *bias_id;
    const uint32_t *bias_i8[Q4_IMG_ATTN_MAX_BATCH_G];
    uint32_t        n_halves;
    uint32_t        n_g;
} img_attn_hmx_batch_arg_t;

static __attribute__((noinline)) void img_attn_hmx_qk_batch_cb(void *arg) {
    const img_attn_hmx_batch_arg_t *a = (const img_attn_hmx_batch_arg_t *)arg;
    const uint32_t dims = a->n_halves | (2u << 8) | (4u << 16);
    for (uint32_t gi = 0u; gi < a->n_g; gi++) {
        Q4_IMG_HMX_GEMM_GRID_HF(a->q_crot, a->k_crot[gi], a->s_crot[gi], a->bias_id,
                                dims, 2u | (1u << 8));
    }
}

static __attribute__((noinline)) void img_attn_hmx_sage_qk_batch_cb(void *arg) {
    const img_attn_hmx_batch_arg_t *a = (const img_attn_hmx_batch_arg_t *)arg;
    for (uint32_t gi = 0u; gi < a->n_g; gi++) {
        q4_img_hmx_gemm_64x64_k_u8s8_dual_v81(a->q_crot, a->k_crot[gi],
                                              a->s_crot[gi], a->bias_i8[gi], 128u);
    }
}

static __attribute__((noinline)) void img_attn_hmx_pv_batch_cb(void *arg) {
    const img_attn_hmx_batch_arg_t *a = (const img_attn_hmx_batch_arg_t *)arg;
    const uint32_t dims = a->n_halves | (4u << 8) | (2u << 16);
    for (uint32_t gi = 0u; gi < a->n_g; gi++) {
        Q4_IMG_HMX_GEMM_GRID_HF(a->p_crot[gi], a->v_crot[gi], a->o_crot[gi], a->bias_id,
                                dims, 4u | (1u << 8));
    }
}

/* v2.1 Native head_dim=64 Pure-HMX Thread-9 Callbacks (ZERO HVX instructions!). */
static __attribute__((noinline)) void img_attn_hmx_hd64_qk_batch_cb(void *arg) {
    const img_attn_hmx_batch_arg_t *a = (const img_attn_hmx_batch_arg_t *)arg;
    const uint32_t dims = a->n_halves | (2u << 8) | (2u << 16);
    for (uint32_t gi = 0u; gi < a->n_g; gi++) {
        Q4_IMG_HMX_GEMM_GRID_HF(a->q_crot, a->k_crot[gi], a->s_crot[gi], a->bias_id,
                                dims, 2u | (1u << 8));
    }
}

static __attribute__((noinline)) void img_attn_hmx_hd64_sage_qk_batch_cb(void *arg) {
    const img_attn_hmx_batch_arg_t *a = (const img_attn_hmx_batch_arg_t *)arg;
    for (uint32_t gi = 0u; gi < a->n_g; gi++) {
        q4_img_hmx_gemm_64x64_k_u8s8_dual_v81(a->q_crot, a->k_crot[gi],
                                              a->s_crot[gi], a->bias_i8[gi], 64u);
    }
}

static __attribute__((noinline)) void img_attn_hmx_hd64_pv_batch_cb(void *arg) {
    const img_attn_hmx_batch_arg_t *a = (const img_attn_hmx_batch_arg_t *)arg;
    const uint32_t dims = a->n_halves | (2u << 8) | (2u << 16);
    for (uint32_t gi = 0u; gi < a->n_g; gi++) {
        Q4_IMG_HMX_GEMM_GRID_HF(a->p_crot[gi], a->v_crot[gi], a->o_crot[gi], a->bias_id,
                                dims, 2u | (1u << 8));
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

#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

static void img_attn_kv_gather_worker(void *arg, uint32_t wid, uint32_t nw) {
    const img_attn_kv_prep_job_t *j = (const img_attn_kv_prep_job_t *)arg;
    const int do_k = (j->k_only || !j->sage_cached_blk) ? 1 : 0;
    const int do_v = (!j->k_only) ? 1 : 0;
    for (uint32_t r = wid; r < 64u; r += nw) {
        if (r < j->kv) {
            if (do_k) {
                const float *kr = attn_kv_row_ptr(j->K_pre, j->K, j->n_prefix, j->n_kv_heads,
                                                  128u, j->kh, j->kb + r);
                if (j->use_sage) {
                    q4_img_hvx_kblk_center_quant_s8_v81(kr, 0u, j->ws->k_mean,
                                                        j->ws->k_s8[r], &j->ws->sk_i8[0][r], 1u);
                } else {
                    memcpy(j->ws->k_f32[r], kr, 128u * sizeof(float));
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
        /* Pre-pack SageAttention G=128 K block (2 halves: L keys 0..31, R keys 32..63) */
        for (uint32_t half = wid; half < 2u; half += nw) {
            int32_t  *sum0 = (int32_t  *)(scr +   0u);
            uint32_t *l1_0 = (uint32_t *)(scr + 128u);
            int32_t  *sum1 = (int32_t  *)(scr + 256u);
            uint32_t *l1_1 = (uint32_t *)(scr + 384u);
            const int8_t *src_h = &j->ws->k_s8[half * 32u][0];
            uint8_t  *dst_w  = j->k_crot   + (size_t)half * 4096u;
            uint32_t *dst_b  = j->bias_i8  + (size_t)half * 128u;
            float    *dst_sc = j->sc_k_out + (size_t)half * 32u;
            q4_hmx_pack_wgt_32x64_s8_strided_v81(src_h +  0u, 128u, dst_w +    0u, sum0, l1_0);
            q4_hmx_pack_wgt_32x64_s8_strided_v81(src_h + 64u, 128u, dst_w + 2048u, sum1, l1_1);
            *(HVX_Vector *)(void *)sum0 = Q6_Vw_vadd_VwVw(*(const HVX_Vector *)(const void *)sum0,
                                                          *(const HVX_Vector *)(const void *)sum1);
            *(HVX_Vector *)(void *)l1_0 = Q6_Vw_vadd_VwVw(*(const HVX_Vector *)(const void *)l1_0,
                                                          *(const HVX_Vector *)(const void *)l1_1);
            q4_hvx_fill_i8_bias_hilo_f32_v81(dst_b, sum0, l1_0, dst_sc,
                                             &j->ws->sk_i8[0][half * 32u], j->scale);
        }
        return;
    }
    if (j->sage_cached_blk) {
        /* Ultra-fast cached Sage path: 2 V pack tasks + 2 HVX VTCM copy tasks (k_crot & bias) */
        for (uint32_t t = wid; t < 4u; t += nw) {
            if (t == 0u) {
                q4_hvx_copy_vecs_v81(j->k_crot, j->sage_cached_blk->k_crot, 64u);
            } else if (t == 1u) {
                q4_hvx_copy_vecs_v81(j->bias_i8, j->sage_cached_blk->bias_i8, 8u);
            } else {
                const uint32_t c = t - 2u;
                q4_hmx_pack_col_Kx64_hf_v81(&j->ws->v_f16[0][c * 64u],
                                            j->v_crot + (size_t)c * 8192u, 64u, 128u);
            }
        }
        return;
    }
    /* Parallel pack K (FP16 or uncached Sage G=128 S8 + hilo bias) & FP16 V */
    const uint32_t n_ktasks = j->use_sage ? 2u : 4u;
    const uint32_t n_tot_t  = n_ktasks + 2u;
    for (uint32_t t = wid; t < n_tot_t; t += nw) {
        if (t < n_ktasks) {
            if (j->use_sage) {
                const uint32_t half = t;
                int32_t  *sum0 = (int32_t  *)(scr +   0u);
                uint32_t *l1_0 = (uint32_t *)(scr + 128u);
                int32_t  *sum1 = (int32_t  *)(scr + 256u);
                uint32_t *l1_1 = (uint32_t *)(scr + 384u);
                const int8_t *src_h = &j->ws->k_s8[half * 32u][0];
                uint8_t  *dst_w  = j->k_crot   + (size_t)half * 4096u;
                uint32_t *dst_b  = j->bias_i8  + (size_t)half * 128u;
                float    *dst_sc = j->sc_k_out + (size_t)half * 32u;
                q4_hmx_pack_wgt_32x64_s8_strided_v81(src_h +  0u, 128u, dst_w +    0u, sum0, l1_0);
                q4_hmx_pack_wgt_32x64_s8_strided_v81(src_h + 64u, 128u, dst_w + 2048u, sum1, l1_1);
                *(HVX_Vector *)(void *)sum0 = Q6_Vw_vadd_VwVw(*(const HVX_Vector *)(const void *)sum0,
                                                              *(const HVX_Vector *)(const void *)sum1);
                *(HVX_Vector *)(void *)l1_0 = Q6_Vw_vadd_VwVw(*(const HVX_Vector *)(const void *)l1_0,
                                                              *(const HVX_Vector *)(const void *)l1_1);
                q4_hvx_fill_i8_bias_hilo_f32_v81(dst_b, sum0, l1_0, dst_sc,
                                                 &j->ws->sk_i8[0][half * 32u], j->scale);
            } else {
                const uint32_t half = t >> 1;
                const uint32_t kc   = t & 1u;
                const uint16_t *src = &j->ws->k_f16[half * 32u][kc * 64u];
                uint8_t *dst0 = j->k_crot + (size_t)half * 8192u + (size_t)kc * 4096u;
                q4_hvx_pack_kt_32x64_crot_v81(src, 128u * 2u, dst0, dst0 + 2048u, (void *)scr);
            }
        } else {
            const uint32_t c = t - n_ktasks;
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
            &ws->sq[r0 + 0u], &ws->sq[r0 + 1u],
            &ws->sq[r0 + 2u], &ws->sq[r0 + 3u]
        };
        float *yL[4] = { &ws->scores[r0 + 0u][0],  &ws->scores[r0 + 1u][0],
                         &ws->scores[r0 + 2u][0],  &ws->scores[r0 + 3u][0] };
        float *yR[4] = { &ws->scores[r0 + 0u][32], &ws->scores[r0 + 1u][32],
                         &ws->scores[r0 + 2u][32], &ws->scores[r0 + 3u][32] };
        q4_hmx_epi_u8s8_quad_half_f32_v81(j->s_crot + (size_t)q * 128u,         j->sc_k_eff,
                                          sx_ptrs, yL, 1u);
        q4_hmx_epi_u8s8_quad_half_f32_v81(j->s_crot + 4096u + (size_t)q * 128u, j->sc_k_eff + 32u,
                                          sx_ptrs, yR, 1u);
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

/* =========================================================================
 * 3b. Turbo Wave Fix #1: 8x-Batched VTCM-Resident O(N_kv) Attention
 *     - 1a: Direct-VTCM q4_img_hvx_attn_oacc_slice_v81 (kills 4x unpack + 8 KiB scratch!)
 *     - 1b: Fused 4-row q4_img_hvx_attn_sm4_packp_{sage,fp16}_v81 + G=128 Sage (8 KiB s_crot!)
 *     - 1c: 8T k_mean + 1 pool_dispatch per KV head (fuses prepack + h_off + qb!) + o_tok_stride
 * ========================================================================= */

typedef struct {
    float    o_acc[64][128]               __attribute__((aligned(128))); /* 32 KiB */
    float    k_mean[128]                  __attribute__((aligned(128))); /* 512 B */
    float    k_mean_neg[64]               __attribute__((aligned(128))); /* 256 B (hd64 Sage -mean) */
    float    k_mean_part[Q4_IMG_MAX_WORKERS][128] __attribute__((aligned(128))); /* 4 KiB */
    uint32_t valid_part[Q4_IMG_MAX_WORKERS] __attribute__((aligned(64)));
    float    sq_1[64]                     __attribute__((aligned(128))); /* 256 B (Sage sq_i8 or FP16 sq*scale) */
    float    m_state[64]                  __attribute__((aligned(128))); /* 256 B */
    float    l_state[64]                  __attribute__((aligned(128))); /* 256 B */
    float    alpha[2][Q4_IMG_ATTN_MAX_BATCH_G][64] __attribute__((aligned(128))); /* 4 KiB */
    float    beta[2][Q4_IMG_ATTN_MAX_BATCH_G][64]  __attribute__((aligned(128))); /* 4 KiB */
    /* v2.2 XAttention antidiagonal 15-probe workspace (128B aligned, 0 stack!) */
    float    xattn_q_pool[8u * 128u]      __attribute__((aligned(128))); /* 4 KiB contiguous [8][hd] */
    float    xattn_s15[Q4_IMG_ATTN_MAX_RES_BLKS][16] __attribute__((aligned(128))); /* 8 KiB */
    float    xattn_blk_max[Q4_IMG_ATTN_MAX_RES_BLKS] __attribute__((aligned(64)));  /* 512 B */
    float    xattn_mass[Q4_IMG_ATTN_MAX_RES_BLKS]    __attribute__((aligned(64)));  /* 512 B */
    uint32_t xattn_ord[Q4_IMG_ATTN_MAX_RES_BLKS]     __attribute__((aligned(64)));  /* 512 B */
    uint8_t  xattn_keep[Q4_IMG_ATTN_MAX_RES_BLKS]    __attribute__((aligned(64)));  /* 128 B */
} img_attn_res_ws_t;

typedef struct __attribute__((aligned(64))) {
    q4_img_session_t             *sess;
    const q4_img_attn_res_vtcm_t *vlay;
    uint8_t                      *vtcm_base;
    img_attn_res_ws_t            *ws;
    const float                  *Q;
    const float                  *K;
    const float                  *V;
    const float                  *K_pre;
    const float                  *V_pre;
    float                        *O;
    float                        *sc_k_all;      /* [n_kblk][64] */
    float                        *sc_v_all;      /* [n_kblk][128] */
    const uint8_t                *kv_mask;
    const uint8_t                *blk_mask_kind; /* 0=all_valid, 1=partial, 2=all_masked */
    uint32_t                      all_active_blks[Q4_IMG_ATTN_MAX_RES_BLKS];
    uint32_t                      cur_active_blks[Q4_IMG_ATTN_MAX_RES_BLKS];
    const uint32_t               *active_blks_ptr;
    uint32_t                      n_all_active;
    uint32_t                      cur_n_act;
    uint32_t                      batch_g;
    uint8_t                      *q_crot;
    uint8_t                      *s_crot[2][Q4_IMG_ATTN_MAX_BATCH_G];
    uint8_t                      *p_crot[2][Q4_IMG_ATTN_MAX_BATCH_G];
    uint8_t                      *o_crot[2][Q4_IMG_ATTN_MAX_BATCH_G];
    const uint32_t               *bias_id;
    uint32_t                      n_q;
    uint32_t                      n_prefix;
    uint32_t                      total_kv;
    uint32_t                      n_kblk;
    uint32_t                      n_heads;
    uint32_t                      n_kv_heads;
    uint32_t                      gqa;
    uint32_t                      kh;
    uint32_t                      o_tok_stride;
    uint32_t                      mode;
    int32_t                       causal_offset;
    int                           use_sage;
    float                         scale;
    /* v2.2 XAttention Antidiagonal Block-Sparse fields */
    int                           use_xattn;
    q4_img_xattn_cfg_t            xattn_cfg;
    float                        *k_pool_all;    /* [n_kblk][8][hd] when use_xattn */
    uint32_t                      xattn_kept_sum;
    uint32_t                      xattn_tot_sum;
    int                           hmx_err;
    img_attn_hmx_batch_arg_t      ha_qk;
    img_attn_hmx_batch_arg_t      ha_pv;
    q4_submk_barrier_t            bar;
} img_attn_res_kh_job_t;

static inline int attn_xattn_is_active(const q4_img_xattn_cfg_t *xc) {
    if (!xc) return 0;
    const int has_ratio = (xc->keep_ratio > 0.0f && xc->keep_ratio < 0.9999f) ? 1 : 0;
    const int has_thr   = (xc->threshold  > 0.0f && xc->threshold  < 0.9999f) ? 1 : 0;
    return (has_ratio || has_thr) ? 1 : 0;
}

/* Compute 8-token pooled summaries [8][hd] for one B_kv=64 K block (respecting kv_mask). */
static void attn_xattn_pool_kblk(float *dst_8xhd, const img_attn_res_kh_job_t *j,
                                 uint32_t blk, uint32_t hd, float *tmp_128b) {
    const uint32_t kb = blk << 6;
    const uint32_t kv = (kb + 64u <= j->total_kv) ? 64u : (j->total_kv - kb);
    for (uint32_t g = 0u; g < 8u; g++) {
        float *acc = dst_8xhd + (size_t)g * hd;
        memset(acc, 0, (size_t)hd * sizeof(float));
        const uint32_t r0 = g * 8u;
        const uint32_t r1 = (r0 + 8u <= kv) ? (r0 + 8u) : kv;
        uint32_t cnt = 0u;
        for (uint32_t r = r0; r < r1; r++) {
            const uint32_t ki = kb + r;
            if (j->kv_mask && j->kv_mask[ki] == 0u) continue;
            const float *kr = attn_kv_row_ptr(j->K_pre, j->K, j->n_prefix, j->n_kv_heads,
                                              hd, j->kh, ki);
            if ((((uintptr_t)kr) & 127u) == 0u) {
                q4_hvx_vec_add_f32_v81(acc, acc, kr, hd);
            } else {
                memcpy(tmp_128b, kr, (size_t)hd * sizeof(float));
                q4_hvx_vec_add_f32_v81(acc, acc, tmp_128b, hd);
            }
            cnt++;
        }
        if (cnt > 1u) {
            q4_hvx_vec_scale_f32_v81(acc, 1.0f / (float)cnt, hd);
        }
    }
}

/* Parallel 8-token pooled summaries [8][hd] for one B_q=64 Q block. */
static void attn_xattn_pool_qblk(const img_attn_res_kh_job_t *j, uint32_t h,
                                 uint32_t qb, uint32_t qv, uint32_t hd,
                                 uint32_t wid, uint32_t nw, float *tmp_128b) {
    for (uint32_t g = wid; g < 8u; g += nw) {
        float *acc = j->ws->xattn_q_pool + (size_t)g * hd;
        memset(acc, 0, (size_t)hd * sizeof(float));
        const uint32_t r0 = g * 8u;
        const uint32_t r1 = (r0 + 8u <= qv) ? (r0 + 8u) : qv;
        uint32_t cnt = 0u;
        for (uint32_t r = r0; r < r1; r++) {
            const float *qr = j->Q + ((size_t)(qb + r) * j->n_heads + h) * hd;
            if ((((uintptr_t)qr) & 127u) == 0u) {
                q4_hvx_vec_add_f32_v81(acc, acc, qr, hd);
            } else {
                memcpy(tmp_128b, qr, (size_t)hd * sizeof(float));
                q4_hvx_vec_add_f32_v81(acc, acc, tmp_128b, hd);
            }
            cnt++;
        }
        if (cnt > 1u) {
            q4_hvx_vec_scale_f32_v81(acc, 1.0f / (float)cnt, hd);
        }
    }
}

/* Worker-parallel XAttention antidiagonal 15-probe scoring + top-p/top-k block selection. */
static void attn_xattn_select_worker(img_attn_res_kh_job_t *j, uint32_t qb_idx,
                                     uint32_t n_cand, uint32_t hd,
                                     uint32_t wid, uint32_t nw, uint32_t n_other,
                                     uint32_t *seq_io) {
    img_attn_res_ws_t *ws = j->ws;
    const float *q_pool = ws->xattn_q_pool;
    for (uint32_t ai = wid; ai < n_cand; ai += nw) {
        const uint32_t blk = j->all_active_blks[ai];
        const float *k_pool = j->k_pool_all + (size_t)blk * 8u * hd;
        float *s15 = ws->xattn_s15[ai];
        q4_img_hvx_xattn_antidiag15_v81(q_pool, k_pool, s15, hd, j->scale);
        float bmax = s15[0];
        for (uint32_t u = 1u; u < 15u; u++) {
            if (s15[u] > bmax) bmax = s15[u];
        }
        ws->xattn_blk_max[ai] = bmax;
    }
    if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, seq_io) != Q4_OK) return;

    if (wid == 0u) {
        float gmax = ws->xattn_blk_max[0];
        for (uint32_t ai = 1u; ai < n_cand; ai++) {
            if (ws->xattn_blk_max[ai] > gmax) gmax = ws->xattn_blk_max[ai];
        }
        float    *mass = ws->xattn_mass;
        uint32_t *ord  = ws->xattn_ord;
        uint8_t  *keep = ws->xattn_keep;
        float    tot_mass = 0.0f;
        for (uint32_t ai = 0u; ai < n_cand; ai++) {
            const float *s15 = ws->xattn_s15[ai];
            float m = 0.0f;
            for (uint32_t u = 0u; u < 15u; u++) {
                float d = s15[u] - gmax;
                if (d > -80.0f) m += expf(d);
            }
            mass[ai] = m;
            tot_mass += m;
            ord[ai]  = ai;
            keep[ai] = 0u;
        }
        /* Insertion sort descending by antidiagonal softmax mass (n_cand <= 128) */
        for (uint32_t i = 1u; i < n_cand; i++) {
            const uint32_t key = ord[i];
            const float    km  = mass[key];
            uint32_t p = i;
            while (p > 0u && mass[ord[p - 1u]] < km) {
                ord[p] = ord[p - 1u];
                p--;
            }
            ord[p] = key;
        }

        const q4_img_xattn_cfg_t *xc = &j->xattn_cfg;
        uint32_t max_keep = n_cand;
        if (xc->keep_ratio > 0.0f && xc->keep_ratio < 0.9999f) {
            max_keep = (uint32_t)ceilf(xc->keep_ratio * (float)n_cand);
            if (max_keep < 1u) max_keep = 1u;
            if (max_keep > n_cand) max_keep = n_cand;
        }
        uint32_t min_keep = xc->min_keep_blks ? xc->min_keep_blks : 1u;
        if (min_keep > max_keep) min_keep = max_keep;

        uint32_t n_kept = 0u;
        float    acc_m  = 0.0f;
        if ((xc->flags & Q4_IMG_XATTN_FLAG_FORCE_DIAG_SINK) != 0u) {
            for (uint32_t ai = 0u; ai < n_cand; ai++) {
                const uint32_t blk = j->all_active_blks[ai];
                if ((blk == 0u || blk == qb_idx) && !keep[ai]) {
                    keep[ai] = 1u;
                    acc_m   += mass[ai];
                    n_kept++;
                }
            }
        }
        const int   use_thr   = (xc->threshold > 0.0f && xc->threshold < 0.9999f) ? 1 : 0;
        const float thr_mass  = use_thr ? (xc->threshold * tot_mass) : 0.0f;
        for (uint32_t i = 0u; i < n_cand; i++) {
            if (n_kept >= max_keep) break;
            if (use_thr && n_kept >= min_keep && acc_m >= thr_mass) break;
            const uint32_t ai = ord[i];
            if (keep[ai]) continue;
            keep[ai] = 1u;
            acc_m   += mass[ai];
            n_kept++;
        }
        uint32_t out_n = 0u;
        for (uint32_t ai = 0u; ai < n_cand; ai++) {
            if (keep[ai]) j->cur_active_blks[out_n++] = j->all_active_blks[ai];
        }
        if (out_n == 0u) {
            j->cur_active_blks[0] = j->all_active_blks[0];
            out_n = 1u;
        }
        j->cur_n_act       = out_n;
        j->active_blks_ptr = j->cur_active_blks;
        j->xattn_kept_sum += out_n;
        j->xattn_tot_sum  += n_cand;
    }
    if (n_other > 0u) (void)q4_submk_barrier(&j->bar, wid, n_other, seq_io);
}

/* Batched (n_g <= 8) fused 4-row softmax + direct VTCM p_crot[slot][gi] pack (0 L1D bounce!) */
static inline void img_attn_res_sm_packp_batch(const img_attn_res_kh_job_t *j,
                                               uint32_t qb, uint32_t qv,
                                               uint32_t g0, uint32_t n_g, uint32_t slot,
                                               uint32_t wid, uint32_t nw) {
    const uint32_t qpw = (16u + nw - 1u) / nw;
    const uint32_t q0  = wid * qpw;
    if (q0 >= 16u) return;
    const uint32_t q1  = (q0 + qpw < 16u) ? (q0 + qpw) : 16u;
    const uint32_t nq  = q1 - q0;

    img_attn_res_ws_t *ws = j->ws;
    uint8_t *scr = q4_img_session_worker_scr(j->sess, wid);
    const int partial_q_slice = (q1 * 4u > qv) ? 1 : 0;

    for (uint32_t gi = 0u; gi < n_g; gi++) {
        const uint32_t blk   = j->active_blks_ptr[g0 + gi];
        const uint32_t kb    = blk << 6;
        const uint32_t kv    = (kb + 64u <= j->total_kv) ? 64u : (j->total_kv - kb);
        const uint32_t mkind = j->blk_mask_kind ? j->blk_mask_kind[blk] : 0u;

        int need_mask = (kv < 64u || mkind == 1u || partial_q_slice) ? 1 : 0;
        if (!need_mask && j->mode == Q4_IMG_ATTN_CAUSAL) {
            /* Causal masks only if the earliest row in [q0*4 .. q1*4-1] cannot see kb+63 */
            int64_t min_lim = (int64_t)(qb + q0 * 4u) + (int64_t)j->causal_offset - (int64_t)kb + 1;
            if (min_lim < 64) need_mask = 1;
        }

        const uint32_t *mask_ptr = NULL;
        if (need_mask) {
            uint32_t *mbuf = (uint32_t *)scr; /* nq * 4 * 64 * 4 B <= 16 KiB L1D */
            const uint8_t *km = (mkind == 1u && j->kv_mask) ? (j->kv_mask + kb) : NULL;
            for (uint32_t qi = 0u; qi < nq; qi++) {
                const uint32_t r_base = (q0 + qi) * 4u;
                for (uint32_t i = 0u; i < 4u; i++) {
                    const uint32_t r = r_base + i;
                    uint32_t *mrow = mbuf + (size_t)(qi * 4u + i) * 64u;
                    if (r >= qv) {
                        memset(mrow, 0xFF, 64u * sizeof(uint32_t));
                        continue;
                    }
                    uint32_t vc = kv;
                    if (j->mode == Q4_IMG_ATTN_CAUSAL) {
                        int64_t lim = (int64_t)(qb + r) + (int64_t)j->causal_offset - (int64_t)kb + 1;
                        if (lim <= 0) vc = 0u;
                        else if ((uint64_t)lim < (uint64_t)vc) vc = (uint32_t)lim;
                    }
                    if (vc == 0u) {
                        memset(mrow, 0xFF, 64u * sizeof(uint32_t));
                    } else if (!km) {
                        memset(mrow, 0, (size_t)vc * sizeof(uint32_t));
                        if (vc < 64u) memset(mrow + vc, 0xFF, (size_t)(64u - vc) * sizeof(uint32_t));
                    } else {
                        for (uint32_t k = 0u; k < vc; k++) mrow[k] = km[k] ? 0u : 0xFFFFFFFFu;
                        if (vc < 64u) memset(mrow + vc, 0xFF, (size_t)(64u - vc) * sizeof(uint32_t));
                    }
                }
            }
            mask_ptr = mbuf;
        }

        q4_img_attn_sm_arg_t sma;
        sma.s_crot         = j->s_crot[slot][gi];
        sma.p_crot         = j->p_crot[slot][gi];
        sma.sc_k_64        = j->sc_k_all + (size_t)blk * 64u;
        sma.sq_64          = ws->sq_1;
        sma.m_state        = ws->m_state;
        sma.l_state        = ws->l_state;
        sma.alpha          = ws->alpha[slot][gi];
        sma.beta           = ws->beta[slot][gi];
        sma.mask_bits_4x64 = mask_ptr;
        sma.q0             = q0;
        sma.n_quads        = nq;
        sma.qv             = qv;
        if (j->use_sage) q4_img_hvx_attn_sm4_packp_sage_v81(&sma);
        else             q4_img_hvx_attn_sm4_packp_fp16_v81(&sma);
    }
}

/* Batched (n_g <= 8) Direct-VTCM 8-row O_crot slice + fused o_acc + optional 1/l store to O! */
static inline void img_attn_res_oacc_batch(const img_attn_res_kh_job_t *j,
                                           uint32_t h, uint32_t qb, uint32_t qv,
                                           uint32_t g0, uint32_t n_g, uint32_t slot, int is_final,
                                           uint32_t wid, uint32_t nw) {
    const uint32_t n_rp     = (qv + 1u) >> 1;
    const uint32_t rppw     = (n_rp + nw - 1u) / nw;
    const uint32_t rp_start = wid * rppw;
    if (rp_start >= n_rp) return;
    const uint32_t rp_end   = (rp_start + rppw < n_rp) ? (rp_start + rppw) : n_rp;

    img_attn_res_ws_t *ws = j->ws;
    const uint32_t o_str_b = j->o_tok_stride * (uint32_t)sizeof(float);

    for (uint32_t gi = 0u; gi < n_g; gi++) {
        const uint32_t blk     = j->active_blks_ptr[g0 + gi];
        const float   *alp     = ws->alpha[slot][gi];
        const float   *bet     = ws->beta[slot][gi];
        const float   *sc_v    = j->sc_v_all + (size_t)blk * 128u;
        const uint8_t *oc_vtm  = j->o_crot[slot][gi];
        const int      fin_now = (is_final && gi + 1u == n_g) ? 1 : 0;

        /* Half 0 (row pairs 0..15 -> rows 0..31) */
        if (rp_start < 16u) {
            const uint32_t h_end_rp = (rp_end < 16u) ? rp_end : 16u;
            const uint32_t r0       = rp_start * 2u;
            const uint32_t r1_raw   = h_end_rp * 2u;
            const uint32_t r1       = (r1_raw < qv) ? r1_raw : qv;
            if (r1 > r0) {
                float *o_dst = fin_now
                             ? (j->O + (size_t)(qb + r0) * j->o_tok_stride + (size_t)h * 128u)
                             : NULL;
                q4_img_hvx_attn_oacc_slice_v81(oc_vtm + (size_t)rp_start * 128u, sc_v,
                                               alp + r0, bet + r0, ws->o_acc[r0], r1 - r0,
                                               fin_now ? (ws->l_state + r0) : NULL, o_dst, o_str_b);
            }
        }
        /* Half 1 (row pairs 16..31 -> rows 32..63) */
        if (rp_end > 16u) {
            const uint32_t h_beg_rp = (rp_start > 16u) ? (rp_start - 16u) : 0u;
            const uint32_t h_end_rp = rp_end - 16u;
            const uint32_t r0       = 32u + h_beg_rp * 2u;
            const uint32_t r1_raw   = 32u + h_end_rp * 2u;
            const uint32_t r1       = (r1_raw < qv) ? r1_raw : qv;
            if (r1 > r0) {
                float *o_dst = fin_now
                             ? (j->O + (size_t)(qb + r0) * j->o_tok_stride + (size_t)h * 128u)
                             : NULL;
                q4_img_hvx_attn_oacc_slice_v81(oc_vtm + 8192u + (size_t)h_beg_rp * 128u, sc_v,
                                               alp + r0, bet + r0, ws->o_acc[r0], r1 - r0,
                                               fin_now ? (ws->l_state + r0) : NULL, o_dst, o_str_b);
            }
        }
    }
}

static inline void img_attn_fill_qk_batch(img_attn_res_kh_job_t *j,
                                          uint32_t n_halves,
                                          uint32_t g0, uint32_t n_g, uint32_t slot) {
    j->ha_qk.q_crot   = j->q_crot;
    j->ha_qk.bias_id  = j->bias_id;
    j->ha_qk.n_halves = n_halves;
    j->ha_qk.n_g      = n_g;
    for (uint32_t gi = 0u; gi < n_g; gi++) {
        uint32_t blk = j->active_blks_ptr[g0 + gi];
        j->ha_qk.k_crot[gi]  = j->vtcm_base + j->vlay->off_k_blk[blk];
        j->ha_qk.bias_i8[gi] = j->use_sage
                             ? (const uint32_t *)(j->vtcm_base + j->vlay->off_b_blk[blk]) : NULL;
        j->ha_qk.s_crot[gi]  = j->s_crot[slot][gi];
    }
}

static inline void img_attn_fill_pv_batch(img_attn_res_kh_job_t *j,
                                          uint32_t n_halves,
                                          uint32_t g0, uint32_t n_g, uint32_t slot) {
    j->ha_pv.bias_id  = j->bias_id;
    j->ha_pv.n_halves = n_halves;
    j->ha_pv.n_g      = n_g;
    for (uint32_t gi = 0u; gi < n_g; gi++) {
        uint32_t blk = j->active_blks_ptr[g0 + gi];
        j->ha_pv.p_crot[gi] = j->p_crot[slot][gi];
        j->ha_pv.v_crot[gi] = j->vtcm_base + j->vlay->off_v_blk[blk];
        j->ha_pv.o_crot[gi] = j->o_crot[slot][gi];
    }
}

/* Single-dispatch per KV head: 8T k_mean + 8T K/V VTCM prepack + all (h_off, qb) tiles! */
static void img_attn_res_kh_worker(void *arg, uint32_t wid, uint32_t nw) {
    img_attn_res_kh_job_t *j  = (img_attn_res_kh_job_t *)arg;
    img_attn_res_ws_t     *ws = j->ws;
    uint8_t               *scr = q4_img_session_worker_scr(j->sess, wid);
    const uint32_t n_other     = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t bg          = j->batch_g;
    const uint32_t kv_stride_b = j->n_kv_heads * 128u * (uint32_t)sizeof(float);
    uint32_t seq = 0u;

    /* Phase 0 (Sage only): 8T block-partitioned k_mean (L2-hot for immediate K prepack!) */
    if (j->use_sage) {
        float *km_loc = ws->k_mean_part[wid];
        float *k_tmp  = (float *)scr; /* 512 B aligned L1D stage for unaligned rows */
        memset(km_loc, 0, 128u * sizeof(float));
        uint32_t vcnt = 0u;
        for (uint32_t blk = wid; blk < j->n_kblk; blk += nw) {
            if (j->blk_mask_kind && j->blk_mask_kind[blk] == 2u) continue;
            const uint32_t kb = blk << 6;
            const uint32_t kv = (kb + 64u <= j->total_kv) ? 64u : (j->total_kv - kb);
            for (uint32_t r = 0u; r < kv; r++) {
                const uint32_t ki = kb + r;
                if (j->kv_mask && j->kv_mask[ki] == 0u) continue;
                const float *kr = attn_kv_row_ptr(j->K_pre, j->K, j->n_prefix, j->n_kv_heads,
                                                  128u, j->kh, ki);
                if ((((uintptr_t)kr) & 127u) == 0u) {
                    q4_hvx_vec_add_f32_v81(km_loc, km_loc, kr, 128u);
                } else {
                    memcpy(k_tmp, kr, 128u * sizeof(float));
                    q4_hvx_vec_add_f32_v81(km_loc, km_loc, k_tmp, 128u);
                }
                vcnt++;
            }
        }
        ws->valid_part[wid] = vcnt;
        if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
        if (wid == 0u) {
            memset(ws->k_mean, 0, 128u * sizeof(float));
            uint32_t tot_v = 0u;
            for (uint32_t w = 0u; w < nw; w++) {
                q4_hvx_vec_add_f32_v81(ws->k_mean, ws->k_mean, ws->k_mean_part[w], 128u);
                tot_v += ws->valid_part[w];
            }
            if (tot_v > 0u) {
                q4_hvx_vec_scale_f32_v81(ws->k_mean, 1.0f / (float)tot_v, 128u);
            }
        }
        if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
    }

    /* Phase 1: 8T O(N_kv) pre-pack of active K (+ Sage G=128 bias_i8) and V into VTCM */
    for (uint32_t blk = wid; blk < j->n_kblk; blk += nw) {
        if (j->blk_mask_kind && j->blk_mask_kind[blk] == 2u) continue;
        const uint32_t kb = blk << 6;
        const uint32_t kv = (kb + 64u <= j->total_kv) ? 64u : (j->total_kv - kb);
        uint8_t *k_dst_v  = j->vtcm_base + j->vlay->off_k_blk[blk];
        float   *sc_k     = j->sc_k_all  + (size_t)blk * 64u;

        if (j->use_sage) {
            /* Zero-k_f32-bounce direct register-resident center + S8 quant (G=128)! */
            int8_t   *k_s8    = (int8_t   *)(scr +     0u); /*  8 KiB */
            float    *sk_i8   = (float    *)(scr +  8192u); /* 256 B  */
            int32_t  *sum0    = (int32_t  *)(scr +  8448u); /* 128 B  */
            uint32_t *l1_0    = (uint32_t *)(scr +  8576u); /* 128 B  */
            int32_t  *sum1    = (int32_t  *)(scr +  8704u); /* 128 B  */
            uint32_t *l1_1    = (uint32_t *)(scr +  8832u); /* 128 B  */
            uint32_t *b_dst_v = (uint32_t *)(j->vtcm_base + j->vlay->off_b_blk[blk]);

            if (j->n_prefix == 0u || kb >= j->n_prefix) {
                const float *k0 = j->K + ((size_t)(kb - j->n_prefix) * j->n_kv_heads + j->kh) * 128u;
                q4_img_hvx_kblk_center_quant_s8_v81(k0, kv_stride_b, ws->k_mean, k_s8, sk_i8, kv);
            } else if (kb + kv <= j->n_prefix) {
                const float *k0 = j->K_pre + ((size_t)kb * j->n_kv_heads + j->kh) * 128u;
                q4_img_hvx_kblk_center_quant_s8_v81(k0, kv_stride_b, ws->k_mean, k_s8, sk_i8, kv);
            } else {
                const uint32_t n0 = j->n_prefix - kb;
                const uint32_t n1 = kv - n0;
                const float *kp0 = j->K_pre + ((size_t)kb * j->n_kv_heads + j->kh) * 128u;
                const float *kd0 = j->K     + (size_t)j->kh * 128u;
                q4_img_hvx_kblk_center_quant_s8_v81(kp0, kv_stride_b, ws->k_mean, k_s8, sk_i8, n0);
                q4_img_hvx_kblk_center_quant_s8_v81(kd0, kv_stride_b, ws->k_mean,
                                                    k_s8 + (size_t)n0 * 128u, sk_i8 + n0, n1);
            }
            if (kv < 64u) {
                memset(k_s8 + (size_t)kv * 128u, 0, (size_t)(64u - kv) * 128u);
                memset(sk_i8 + kv, 0, (size_t)(64u - kv) * sizeof(float));
            }
            for (uint32_t half = 0u; half < 2u; half++) {
                const int8_t *src_h = k_s8 + (size_t)(half * 32u) * 128u;
                uint8_t  *dst_w  = k_dst_v + (size_t)half * 4096u;
                uint32_t *dst_b  = b_dst_v + (size_t)half * 128u;
                float    *dst_sc = sc_k    + (size_t)half * 32u;
                q4_hmx_pack_wgt_32x64_s8_strided_v81(src_h +  0u, 128u, dst_w +    0u, sum0, l1_0);
                q4_hmx_pack_wgt_32x64_s8_strided_v81(src_h + 64u, 128u, dst_w + 2048u, sum1, l1_1);
                *(HVX_Vector *)(void *)sum0 = Q6_Vw_vadd_VwVw(*(const HVX_Vector *)(const void *)sum0,
                                                              *(const HVX_Vector *)(const void *)sum1);
                *(HVX_Vector *)(void *)l1_0 = Q6_Vw_vadd_VwVw(*(const HVX_Vector *)(const void *)l1_0,
                                                              *(const HVX_Vector *)(const void *)l1_1);
                q4_hvx_fill_i8_bias_hilo_f32_v81(dst_b, sum0, l1_0, dst_sc,
                                                 sk_i8 + (size_t)half * 32u, j->scale);
            }
        } else {
            float    *k_f32  = (float    *)(scr +     0u); /* 32 KiB */
            uint16_t *k_f16  = (uint16_t *)(scr + 32768u); /* 16 KiB */
            void     *kt_tmp = (void     *)(scr + 49152u); /*  2 KiB */
            for (uint32_t r = 0u; r < kv; r++) {
                const float *kr = attn_kv_row_ptr(j->K_pre, j->K, j->n_prefix, j->n_kv_heads,
                                                  128u, j->kh, kb + r);
                memcpy(k_f32 + (size_t)r * 128u, kr, 128u * sizeof(float));
            }
            if (kv < 64u) {
                memset(k_f32 + (size_t)kv * 128u, 0, (size_t)(64u - kv) * 128u * sizeof(float));
            }
            q4_hvx_f32_to_f16_perrow_128_v81(k_f32, k_f16, sc_k, 64u);
            for (uint32_t half = 0u; half < 2u; half++) {
                for (uint32_t kc = 0u; kc < 2u; kc++) {
                    const uint16_t *src = k_f16 + (size_t)(half * 32u) * 128u + (size_t)kc * 64u;
                    uint8_t *dst0 = k_dst_v + (size_t)half * 8192u + (size_t)kc * 4096u;
                    q4_hvx_pack_kt_32x64_crot_v81(src, 128u * 2u, dst0, dst0 + 2048u, kt_tmp);
                }
            }
        }

        /* Step B: Gather, per-column scale & pack V into VTCM off_v_blk[blk] */
        float    *v_f32 = (float    *)(scr +     0u); /* 32 KiB */
        uint16_t *v_f16 = (uint16_t *)(scr + 32768u); /* 16 KiB */
        uint8_t  *v_dst = j->vtcm_base + j->vlay->off_v_blk[blk];
        for (uint32_t r = 0u; r < kv; r++) {
            const float *vr = attn_kv_row_ptr(j->V_pre, j->V, j->n_prefix, j->n_kv_heads,
                                              128u, j->kh, kb + r);
            memcpy(v_f32 + (size_t)r * 128u, vr, 128u * sizeof(float));
        }
        if (kv < 64u) {
            memset(v_f32 + (size_t)kv * 128u, 0, (size_t)(64u - kv) * 128u * sizeof(float));
        }
        q4_hvx_f32_to_f16_percol_128_v81(v_f32, v_f16, j->sc_v_all + (size_t)blk * 128u, 64u);
        for (uint32_t c = 0u; c < 2u; c++) {
            q4_hmx_pack_col_Kx64_hf_v81(v_f16 + (size_t)c * 64u,
                                        v_dst + (size_t)c * 8192u, 64u, 128u);
        }
        if (j->use_xattn && j->k_pool_all) {
            attn_xattn_pool_kblk(j->k_pool_all + (size_t)blk * 8u * 128u, j, blk, 128u, (float *)scr);
        }
    }
    if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;

    /* Phase 2: Fused loop over ALL GQA heads & Q blocks inside this 1 single dispatch! */
    for (uint32_t h_off = 0u; h_off < j->gqa; h_off++) {
        const uint32_t h = j->kh * j->gqa + h_off;
        for (uint32_t qb = 0u; qb < j->n_q; qb += 64u) {
            if (__atomic_load_n(&j->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            const uint32_t qv       = (qb + 64u <= j->n_q) ? 64u : (j->n_q - qb);
            const uint32_t n_halves = (qv > 32u) ? 2u : 1u;

            uint32_t n_act = j->n_all_active;
            if (j->mode == Q4_IMG_ATTN_CAUSAL) {
                int64_t q_max = (int64_t)(qb + qv - 1u) + (int64_t)j->causal_offset;
                if (q_max < 0) {
                    n_act = 0u;
                } else {
                    uint64_t max_kv   = (uint64_t)q_max + 1ULL;
                    uint32_t n_kblk_q = (max_kv < (uint64_t)j->total_kv)
                                      ? (uint32_t)((max_kv + 63ULL) >> 6) : j->n_kblk;
                    uint32_t cnt = 0u;
                    while (cnt < n_act && j->all_active_blks[cnt] < n_kblk_q) cnt++;
                    n_act = cnt;
                }
            }
            if (n_act == 0u) {
                for (uint32_t r = wid; r < qv; r += nw) {
                    memset(j->O + (size_t)(qb + r) * j->o_tok_stride + (size_t)h * 128u,
                           0, 128u * sizeof(float));
                }
                continue;
            }

            /* Step 0: Parallel 8T Q quant+pack (0 extra barrier!) & state init */
            for (uint32_t r = wid; r < qv; r += nw) {
                ws->m_state[r] = -FLT_MAX;
                ws->l_state[r] = 0.0f;
                memset(ws->o_acc[r], 0, 128u * sizeof(float));
            }
            if (j->use_sage) {
                uint8_t *quad_u8 = scr; /* 4 x 128 B = 512 B L1D */
                for (uint32_t q = wid; q < 16u; q += nw) {
                    for (uint32_t sub = 0u; sub < 4u; sub++) {
                        const uint32_t r = q * 4u + sub;
                        if (r < qv) {
                            const float *qr = j->Q + ((size_t)(qb + r) * j->n_heads + h) * 128u;
                            ws->sq_1[r] = q4_img_hvx_quant_act_u8_tile_v81(qr, quad_u8 + (size_t)sub * 128u, 128u);
                        } else {
                            memset(quad_u8 + (size_t)sub * 128u, 0x80, 128u);
                            ws->sq_1[r] = 0.0f;
                        }
                    }
                    q4_img_hmx_pack_act_64xK_u8_quad_v81(quad_u8, j->q_crot + (size_t)q * 128u, 128u);
                }
            } else {
                float    *pair_f32 = (float    *)(scr +    0u);
                uint16_t *pair_f16 = (uint16_t *)(scr + 1024u);
                float     sq_pair[2];
                for (uint32_t rp = wid; rp < 32u; rp += nw) {
                    const uint32_t half = rp >> 4;
                    if (half >= n_halves) continue;
                    const uint32_t hrp = rp & 15u;
                    for (uint32_t sub = 0u; sub < 2u; sub++) {
                        const uint32_t r = rp * 2u + sub;
                        float *dst_r = pair_f32 + (size_t)sub * 128u;
                        if (r < qv) {
                            const float *qr = j->Q + ((size_t)(qb + r) * j->n_heads + h) * 128u;
                            memcpy(dst_r, qr, 128u * sizeof(float));
                        } else {
                            memset(dst_r, 0, 128u * sizeof(float));
                        }
                    }
                    q4_hvx_f32_to_f16_perrow_128_v81(pair_f32, pair_f16, sq_pair, 2u);
                    ws->sq_1[rp * 2u + 0u] = sq_pair[0] * j->scale;
                    ws->sq_1[rp * 2u + 1u] = sq_pair[1] * j->scale;
                    q4_hmx_pack_row_32xK_hf_pairs_v81(pair_f16,
                                                      j->q_crot + (size_t)half * 8192u + (size_t)hrp * 128u,
                                                      128u, 1u);
                }
            }
            if (j->use_xattn) {
                attn_xattn_pool_qblk(j, h, qb, qv, 128u, wid, nw, (float *)(scr + 2048u));
            }
            if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
            if (j->use_xattn) {
                attn_xattn_select_worker(j, qb >> 6, n_act, 128u, wid, nw, n_other, &seq);
                n_act = j->cur_n_act;
            }

            /* Step 1: Prime batch 0 HMX Q * K^T -> s_crot[0][0..ng0-1] */
            const uint32_t n_groups = (n_act + bg - 1u) / bg;
            const uint32_t ng0      = (bg <= n_act) ? bg : n_act;
            if (wid == 0u) {
                img_attn_fill_qk_batch(j, n_halves, 0u, ng0, 0u);
                int hrc = q4_img_session_hmx_submit(j->sess,
                              j->use_sage ? img_attn_hmx_sage_qk_batch_cb : img_attn_hmx_qk_batch_cb,
                              &j->ha_qk);
                if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(j->sess);
                if (hrc != Q4_OK) __atomic_store_n(&j->hmx_err, hrc, __ATOMIC_RELEASE);
            }
            if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&j->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;

            /* Step 2: Batched (8x) overlapped HMX/HVX pipeline across grp = 0 .. n_groups - 1 */
            for (uint32_t grp = 0u; grp < n_groups; grp++) {
                const uint32_t cur = grp & 1u;
                const uint32_t nxt = cur ^ 1u;
                const uint32_t g0  = grp * bg;
                const uint32_t n_g = (g0 + bg <= n_act) ? bg : (n_act - g0);
                int sub_rc = Q4_OK;

                /* Half-Step A: HMX QK^T(grp+1) || HVX fused sm4+packp(grp) */
                if (wid == 0u && grp + 1u < n_groups) {
                    const uint32_t ng0_n = (grp + 1u) * bg;
                    const uint32_t n_gn  = (ng0_n + bg <= n_act) ? bg : (n_act - ng0_n);
                    img_attn_fill_qk_batch(j, n_halves, ng0_n, n_gn, nxt);
                    sub_rc = q4_img_session_hmx_submit(j->sess,
                                 j->use_sage ? img_attn_hmx_sage_qk_batch_cb : img_attn_hmx_qk_batch_cb,
                                 &j->ha_qk);
                }
                img_attn_res_sm_packp_batch(j, qb, qv, g0, n_g, cur, wid, nw);
                if (wid == 0u && grp + 1u < n_groups) {
                    int wrc = (sub_rc == Q4_OK) ? q4_img_session_hmx_wait(j->sess) : sub_rc;
                    if (wrc != Q4_OK) __atomic_store_n(&j->hmx_err, wrc, __ATOMIC_RELEASE);
                }
                if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
                if (__atomic_load_n(&j->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;

                /* Half-Step B: HMX PV(grp) || HVX fused direct-VTCM oacc_slice(grp-1) */
                sub_rc = Q4_OK;
                if (wid == 0u) {
                    img_attn_fill_pv_batch(j, n_halves, g0, n_g, cur);
                    sub_rc = q4_img_session_hmx_submit(j->sess, img_attn_hmx_pv_batch_cb, &j->ha_pv);
                }
                if (grp > 0u) {
                    const uint32_t g0_p = (grp - 1u) * bg;
                    img_attn_res_oacc_batch(j, h, qb, qv, g0_p, bg, nxt, 0, wid, nw);
                }
                if (wid == 0u) {
                    int wrc = (sub_rc == Q4_OK) ? q4_img_session_hmx_wait(j->sess) : sub_rc;
                    if (wrc != Q4_OK) __atomic_store_n(&j->hmx_err, wrc, __ATOMIC_RELEASE);
                }
                if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
                if (__atomic_load_n(&j->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            }

            /* Step 3: Drain final oacc(n_groups - 1) + fused 1/l normalize & store to O */
            const uint32_t last_grp = n_groups - 1u;
            const uint32_t last_g0  = last_grp * bg;
            const uint32_t last_ng  = n_act - last_g0;
            img_attn_res_oacc_batch(j, h, qb, qv, last_g0, last_ng, last_grp & 1u, 1, wid, nw);
            if (n_other > 0u && (qb + 64u < j->n_q || h_off + 1u < j->gqa)) {
                if (q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
            }
        }
    }
}

static int img_attn_hd128_hmx_resident(q4_img_session_t *sess, const q4_img_attn_params_t *p,
                                       float scale, const uint8_t *kv_mask, uint32_t o_tok_stride,
                                       const q4_img_xattn_cfg_t *xattn,
                                       uint32_t *out_kept, uint32_t *out_tot) {
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    const uint32_t np       = (p->mode == Q4_IMG_ATTN_PREFIX_KV) ? p->n_prefix : 0u;
    const uint32_t total_kv = np + p->n_kv;
    const uint32_t n_kblk   = (total_kv + 63u) >> 6;
    const int      use_sage = ((p->flags & IMG_ATTN_FLAG_SAGE_INT8_QK) != 0u) ? 1 : 0;
    if (total_kv == 0u || n_kblk == 0u || n_kblk > Q4_IMG_ATTN_MAX_RES_BLKS) {
        return Q4_ERR_OOM_VTCM;
    }

    /* Precompute per-block mask classification (0=all_valid, 1=partial, 2=all_masked)
     * BEFORE VTCM batch_g planning so adaptive target_bg minimizes un-overlapped bubble! */
    uint8_t  blk_mask_kind[Q4_IMG_ATTN_MAX_RES_BLKS];
    uint32_t all_active_blks[Q4_IMG_ATTN_MAX_RES_BLKS];
    uint32_t n_all_active = 0u;
    for (uint32_t blk = 0u; blk < n_kblk; blk++) {
        if (!kv_mask) {
            blk_mask_kind[blk] = 0u;
        } else {
            const uint32_t kb = blk << 6;
            const uint32_t kv = (kb + 64u <= total_kv) ? 64u : (total_kv - kb);
            uint32_t valid_cnt = 0u;
            for (uint32_t k = 0u; k < kv; k++) {
                if (kv_mask[kb + k] != 0u) valid_cnt++;
            }
            blk_mask_kind[blk] = (valid_cnt == 0u) ? 2u : ((valid_cnt == kv) ? 0u : 1u);
        }
        if (blk_mask_kind[blk] != 2u) {
            all_active_blks[n_all_active++] = blk;
        }
    }

    /* Turbo Wave 2 Fix #2: Adaptive batch_g (2 for <=32 active blks, 4 for <=64, 8 for >64)
     * cuts un-overlapped prime/drain bubble 47%->11.8% (Ming) & 33%->8.3% (FLUX.2) + shrinks s/p/o! */
    q4_img_attn_res_vtcm_t *vlay =
        (q4_img_attn_res_vtcm_t *)attn_alloc_aligned(64u, sizeof(*vlay));
    if (!vlay) return Q4_ERR_INTERNAL;
    const uint32_t eff_act   = (n_all_active > 0u) ? n_all_active : 1u;
    const uint32_t target_bg = (eff_act <= 32u) ? 2u : ((eff_act <= 64u) ? 4u : 8u);
    const uint32_t bg_cands[4] = { 8u, 4u, 2u, 1u };
    int planned = 0;
    for (int bi = 0; bi < 4 && !planned; bi++) {
        uint32_t try_g = bg_cands[bi];
        if (try_g > target_bg) continue;
        if (try_g > n_kblk) try_g = n_kblk;
        if (try_g == 0u) try_g = 1u;
        if (q4_img_attn_plan_vtcm_resident_g(vlay, (uintptr_t)vtcm->overlay_base,
                                             vtcm->overlay_bytes, n_kblk, try_g, use_sage)) {
            planned = 1;
        }
    }
    if (!planned) {
        free(vlay);
        return Q4_ERR_OOM_VTCM;
    }

    const int use_xattn = attn_xattn_is_active(xattn);
    img_attn_res_ws_t     *ws         = (img_attn_res_ws_t     *)attn_alloc_aligned(128u, sizeof(*ws));
    img_attn_res_kh_job_t *khj        = (img_attn_res_kh_job_t *)attn_alloc_aligned(64u, sizeof(*khj));
    float                 *sc_k_all   = (float *)attn_alloc_aligned(128u, (size_t)n_kblk * 64u  * sizeof(float));
    float                 *sc_v_all   = (float *)attn_alloc_aligned(128u, (size_t)n_kblk * 128u * sizeof(float));
    float                 *k_pool_all = use_xattn
                                      ? (float *)attn_alloc_aligned(128u, (size_t)n_kblk * 8u * 128u * sizeof(float))
                                      : NULL;
    if (!ws || !khj || !sc_k_all || !sc_v_all || (use_xattn && !k_pool_all)) {
        free(k_pool_all); free(sc_v_all); free(sc_k_all); free(khj); free(ws); free(vlay);
        return Q4_ERR_INTERNAL;
    }

    /* Initialize 256B FP16 identity bias in DDR and HVX-copy to VTCM (0 scalar VTCM!) */
    uint32_t bias_id_ddr[64] __attribute__((aligned(128)));
    for (uint32_t i = 0u; i < 32u; i++) bias_id_ddr[i] = 0x00003C00u;
    for (uint32_t i = 32u; i < 64u; i++) bias_id_ddr[i] = 0u;
    uint32_t *bias_id_vtcm = (uint32_t *)(vtcm->overlay_base + vlay->off_bias_id);
    q4_hvx_copy_vecs_v81(bias_id_vtcm, bias_id_ddr, 2u);

    const uint32_t n_heads    = p->n_heads;
    const uint32_t n_kv_heads = p->n_kv_heads;
    const uint32_t gqa        = n_heads / n_kv_heads;
    const uint32_t batch_g    = vlay->batch_g;

    memset(khj, 0, sizeof(*khj));
    khj->sess          = sess;
    khj->vlay          = vlay;
    khj->vtcm_base     = vtcm->overlay_base;
    khj->ws            = ws;
    khj->Q             = (const float *)(uintptr_t)p->q_va;
    khj->K             = (const float *)(uintptr_t)p->k_va;
    khj->V             = (const float *)(uintptr_t)p->v_va;
    khj->K_pre         = (const float *)(uintptr_t)p->k_prefix_va;
    khj->V_pre         = (const float *)(uintptr_t)p->v_prefix_va;
    khj->O             = (float       *)(uintptr_t)p->o_va;
    khj->sc_k_all      = sc_k_all;
    khj->sc_v_all      = sc_v_all;
    khj->kv_mask       = kv_mask;
    khj->blk_mask_kind = blk_mask_kind;
    memcpy(khj->all_active_blks, all_active_blks, (size_t)n_all_active * sizeof(uint32_t));
    khj->active_blks_ptr = khj->all_active_blks;
    khj->n_all_active    = n_all_active;
    khj->batch_g         = batch_g;
    khj->use_xattn       = use_xattn;
    if (use_xattn) khj->xattn_cfg = *xattn;
    khj->k_pool_all      = k_pool_all;
    khj->q_crot          = vtcm->overlay_base + vlay->off_q_crot;
    for (uint32_t s = 0u; s < 2u; s++) {
        for (uint32_t gi = 0u; gi < batch_g; gi++) {
            khj->s_crot[s][gi] = vtcm->overlay_base + vlay->off_s_crot[s][gi];
            khj->p_crot[s][gi] = vtcm->overlay_base + vlay->off_p_crot[s][gi];
            khj->o_crot[s][gi] = vtcm->overlay_base + vlay->off_o_crot[s][gi];
        }
    }
    khj->bias_id       = bias_id_vtcm;
    khj->n_q           = p->n_q;
    khj->n_prefix      = np;
    khj->total_kv      = total_kv;
    khj->n_kblk        = n_kblk;
    khj->n_heads       = n_heads;
    khj->n_kv_heads    = n_kv_heads;
    khj->gqa           = gqa;
    khj->o_tok_stride  = o_tok_stride;
    khj->mode          = p->mode;
    khj->causal_offset = p->causal_offset;
    khj->use_sage      = use_sage;
    khj->scale         = scale;

    int rc = Q4_OK;
    for (uint32_t kh = 0u; kh < n_kv_heads && rc == Q4_OK; kh++) {
        khj->kh      = kh;
        khj->hmx_err = Q4_OK;
        q4_submk_barrier_init(&khj->bar);
        q4_img_pool_dispatch(sess, img_attn_res_kh_worker, khj);
        if (khj->hmx_err != Q4_OK) rc = khj->hmx_err;
    }

    if (out_kept) *out_kept = use_xattn ? khj->xattn_kept_sum
                                        : (n_heads * ((p->n_q + 63u) >> 6) * n_all_active);
    if (out_tot)  *out_tot  = use_xattn ? khj->xattn_tot_sum
                                        : (n_heads * ((p->n_q + 63u) >> 6) * n_all_active);
    free(k_pool_all);
    free(sc_v_all);
    free(sc_k_all);
    free(khj);
    free(ws);
    free(vlay);
    return rc;
}

/* =========================================================================
 * 3c. v2.1 Native head_dim=64 VTCM-Resident SageAttention & FP16 FlashAttention
 *     Shared by LTX-Video-2B (32x64, S=3,510 -> ~1.0 MiB VTCM) & Waraqa 6L (6x64).
 *     Reuses exact hd128 Stage-2 sm4+packp HVX kernels & pure-HMX Thread-9 CBs.
 * ========================================================================= */

static inline void img_attn_hd64_res_oacc_batch(const img_attn_res_kh_job_t *j,
                                                uint32_t h, uint32_t qb, uint32_t qv,
                                                uint32_t g0, uint32_t n_g, uint32_t slot,
                                                int is_final, uint32_t wid, uint32_t nw) {
    const uint32_t rpw     = (qv + nw - 1u) / nw;
    const uint32_t r_start = wid * rpw;
    if (r_start >= qv) return;
    const uint32_t r_end   = (r_start + rpw < qv) ? (r_start + rpw) : qv;

    img_attn_res_ws_t *ws    = j->ws;
    uint16_t          *o_loc = (uint16_t *)q4_img_session_worker_scr(j->sess, wid); /* 4 KiB L1D */

    for (uint32_t gi = 0u; gi < n_g; gi++) {
        const uint32_t blk     = j->active_blks_ptr[g0 + gi];
        const float   *alp     = ws->alpha[slot][gi];
        const float   *bet     = ws->beta[slot][gi];
        const float   *sc_v    = j->sc_v_all + (size_t)blk * 64u;
        const uint8_t *oc_vtm  = j->o_crot[slot][gi];
        const int      fin_now = (is_final && gi + 1u == n_g) ? 1 : 0;

        for (uint32_t half = 0u; half < 2u; half++) {
            const uint32_t hr0 = half * 32u;
            const uint32_t hr1 = hr0 + 32u;
            const uint32_t s0  = (r_start > hr0) ? r_start : hr0;
            const uint32_t s1  = (r_end < hr1)   ? r_end   : hr1;
            if (s0 >= s1) continue;

            q4_hmx_unpack_out_32x64_hf_v81(oc_vtm + (size_t)half * 4096u, o_loc, 64u);
            for (uint32_t r = s0; r < s1; r++) {
                float       *orow = ws->o_acc[r]; /* 128B aligned; first 64 floats active */
                const float  a    = alp[r];
                const float  b    = bet[r];
                if (a == 0.0f) {
                    memset(orow, 0, 64u * sizeof(float));
                } else if (a != 1.0f) {
                    q4_hvx_vec_scale_f32_v81(orow, a, 64u);
                }
                if (b != 0.0f) {
                    q4_hvx_f16_unscale_64_v81(orow, o_loc + (size_t)(r - hr0) * 64u, sc_v, b, 1u);
                }
                if (fin_now) {
                    const float l_val = ws->l_state[r];
                    const float inv_l = (l_val > 0.0f && isfinite(l_val)) ? (1.0f / l_val) : 0.0f;
                    float *o_dst = j->O + (size_t)(qb + r) * j->o_tok_stride + (size_t)h * 64u;
                    if ((((uintptr_t)o_dst) & 127u) == 0u) {
                        q4_hvx_vec_scale_copy_f32_v81(o_dst, orow, inv_l, 64u);
                    } else {
                        q4_hvx_vec_scale_f32_v81(orow, inv_l, 64u);
                        memcpy(o_dst, orow, 64u * sizeof(float));
                    }
                }
            }
        }
    }
}

static void img_attn_hd64_res_kh_worker(void *arg, uint32_t wid, uint32_t nw) {
    img_attn_res_kh_job_t *j   = (img_attn_res_kh_job_t *)arg;
    img_attn_res_ws_t     *ws  = j->ws;
    uint8_t               *scr = q4_img_session_worker_scr(j->sess, wid);
    const uint32_t n_other     = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t bg          = j->batch_g;
    uint32_t seq = 0u;

    /* Phase 0 (Sage only): 8T block-partitioned k_mean[64] */
    if (j->use_sage) {
        float *km_loc = ws->k_mean_part[wid];
        float *k_tmp  = (float *)scr; /* 256 B aligned L1D stage for unaligned rows */
        memset(km_loc, 0, 64u * sizeof(float));
        uint32_t vcnt = 0u;
        for (uint32_t blk = wid; blk < j->n_kblk; blk += nw) {
            if (j->blk_mask_kind && j->blk_mask_kind[blk] == 2u) continue;
            const uint32_t kb = blk << 6;
            const uint32_t kv = (kb + 64u <= j->total_kv) ? 64u : (j->total_kv - kb);
            for (uint32_t r = 0u; r < kv; r++) {
                const uint32_t ki = kb + r;
                if (j->kv_mask && j->kv_mask[ki] == 0u) continue;
                const float *kr = attn_kv_row_ptr(j->K_pre, j->K, j->n_prefix, j->n_kv_heads,
                                                  64u, j->kh, ki);
                if ((((uintptr_t)kr) & 127u) == 0u) {
                    q4_hvx_vec_add_f32_v81(km_loc, km_loc, kr, 64u);
                } else {
                    memcpy(k_tmp, kr, 64u * sizeof(float));
                    q4_hvx_vec_add_f32_v81(km_loc, km_loc, k_tmp, 64u);
                }
                vcnt++;
            }
        }
        ws->valid_part[wid] = vcnt;
        if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
        if (wid == 0u) {
            memset(ws->k_mean, 0, 64u * sizeof(float));
            uint32_t tot_v = 0u;
            for (uint32_t w = 0u; w < nw; w++) {
                q4_hvx_vec_add_f32_v81(ws->k_mean, ws->k_mean, ws->k_mean_part[w], 64u);
                tot_v += ws->valid_part[w];
            }
            if (tot_v > 0u) {
                q4_hvx_vec_scale_f32_v81(ws->k_mean, 1.0f / (float)tot_v, 64u);
            }
            q4_hvx_vec_scale_copy_f32_v81(ws->k_mean_neg, ws->k_mean, -1.0f, 64u);
        }
        if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
    }

    /* Phase 1: 8T O(N_kv) pre-pack of active K (+ Sage G=64 bias_i8) and V into VTCM */
    for (uint32_t blk = wid; blk < j->n_kblk; blk += nw) {
        if (j->blk_mask_kind && j->blk_mask_kind[blk] == 2u) continue;
        const uint32_t kb = blk << 6;
        const uint32_t kv = (kb + 64u <= j->total_kv) ? 64u : (j->total_kv - kb);
        uint8_t *k_dst_v  = j->vtcm_base + j->vlay->off_k_blk[blk];
        float   *sc_k     = j->sc_k_all  + (size_t)blk * 64u;

        if (j->use_sage) {
            int8_t   *k_s8    = (int8_t   *)(scr +    0u); /* 4 KiB [64][64] */
            float    *sk_i8   = (float    *)(scr + 4096u); /* 256 B [64] */
            float    *k_row   = (float    *)(scr + 4352u); /* 512 B [128] (hi 64 = 0) */
            uint8_t  *u8_row  =             (scr + 4864u); /* 128 B [128] */
            int32_t  *sum0    = (int32_t  *)(scr + 4992u); /* 128 B */
            uint32_t *l1_0    = (uint32_t *)(scr + 5120u); /* 128 B */
            uint32_t *b_dst_v = (uint32_t *)(j->vtcm_base + j->vlay->off_b_blk[blk]);

            memset(k_row + 64u, 0, 64u * sizeof(float));
            for (uint32_t r = 0u; r < kv; r++) {
                const float *kr = attn_kv_row_ptr(j->K_pre, j->K, j->n_prefix, j->n_kv_heads,
                                                  64u, j->kh, kb + r);
                if ((((uintptr_t)kr) & 127u) == 0u) {
                    q4_hvx_vec_add_f32_v81(k_row, kr, ws->k_mean_neg, 64u);
                } else {
                    memcpy(k_row, kr, 64u * sizeof(float));
                    q4_hvx_vec_add_f32_v81(k_row, k_row, ws->k_mean_neg, 64u);
                }
                sk_i8[r] = q4_img_hvx_quant_act_u8_tile_v81(k_row, u8_row, 128u);
                q4_img_hvx_xor80_copy64_v81(k_s8 + (size_t)r * 64u, u8_row);
            }
            if (kv < 64u) {
                memset(k_s8 + (size_t)kv * 64u, 0, (size_t)(64u - kv) * 64u);
                memset(sk_i8 + kv, 0, (size_t)(64u - kv) * sizeof(float));
            }
            for (uint32_t half = 0u; half < 2u; half++) {
                const int8_t *src_h = k_s8 + (size_t)(half * 32u) * 64u;
                uint8_t  *dst_w  = k_dst_v + (size_t)half * 2048u;
                uint32_t *dst_b  = b_dst_v + (size_t)half * 128u;
                float    *dst_sc = sc_k    + (size_t)half * 32u;
                q4_hmx_pack_wgt_32x64_s8_v81(src_h, dst_w, sum0, l1_0);
                q4_hvx_fill_i8_bias_hilo_f32_v81(dst_b, sum0, l1_0, dst_sc,
                                                 sk_i8 + (size_t)half * 32u, j->scale);
            }
        } else {
            float    *k_f32  = (float    *)(scr +     0u); /* 32 KiB [64][128] (hi 64 = 0) */
            uint16_t *k_f16  = (uint16_t *)(scr + 32768u); /* 16 KiB [64][128] */
            void     *kt_tmp = (void     *)(scr + 49152u); /*  2 KiB */
            for (uint32_t r = 0u; r < kv; r++) {
                const float *kr = attn_kv_row_ptr(j->K_pre, j->K, j->n_prefix, j->n_kv_heads,
                                                  64u, j->kh, kb + r);
                float *dst_r = k_f32 + (size_t)r * 128u;
                memcpy(dst_r, kr, 64u * sizeof(float));
                memset(dst_r + 64u, 0, 64u * sizeof(float));
            }
            if (kv < 64u) {
                memset(k_f32 + (size_t)kv * 128u, 0, (size_t)(64u - kv) * 128u * sizeof(float));
            }
            q4_hvx_f32_to_f16_perrow_128_v81(k_f32, k_f16, sc_k, 64u);
            for (uint32_t half = 0u; half < 2u; half++) {
                const uint16_t *src = k_f16 + (size_t)(half * 32u) * 128u;
                uint8_t *dst0 = k_dst_v + (size_t)half * 4096u;
                q4_hvx_pack_kt_32x64_crot_v81(src, 128u * 2u, dst0, dst0 + 2048u, kt_tmp);
            }
        }

        /* Step B: Gather, per-column scale & pack V [64 x 64] FP16 into 8 KiB VTCM off_v_blk[blk] */
        float    *v_f32    = (float    *)(scr +     0u); /* 32 KiB [64][128] (hi 64 = 0) */
        uint16_t *v_f16    = (uint16_t *)(scr + 32768u); /* 16 KiB [64][128] */
        float    *sc_v_tmp = (float    *)(scr + 49152u); /* 512 B  [128] */
        uint8_t  *v_dst    = j->vtcm_base + j->vlay->off_v_blk[blk];
        for (uint32_t r = 0u; r < kv; r++) {
            const float *vr = attn_kv_row_ptr(j->V_pre, j->V, j->n_prefix, j->n_kv_heads,
                                              64u, j->kh, kb + r);
            float *dst_r = v_f32 + (size_t)r * 128u;
            memcpy(dst_r, vr, 64u * sizeof(float));
            memset(dst_r + 64u, 0, 64u * sizeof(float));
        }
        if (kv < 64u) {
            memset(v_f32 + (size_t)kv * 128u, 0, (size_t)(64u - kv) * 128u * sizeof(float));
        }
        q4_hvx_f32_to_f16_percol_128_v81(v_f32, v_f16, sc_v_tmp, 64u);
        memcpy(j->sc_v_all + (size_t)blk * 64u, sc_v_tmp, 64u * sizeof(float));
        q4_hmx_pack_col_Kx64_hf_v81(v_f16, v_dst, 64u, 128u);
        if (j->use_xattn && j->k_pool_all) {
            attn_xattn_pool_kblk(j->k_pool_all + (size_t)blk * 8u * 64u, j, blk, 64u, (float *)scr);
        }
    }
    if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;

    /* Phase 2: Fused loop over ALL GQA heads & Q blocks inside this 1 single dispatch! */
    for (uint32_t h_off = 0u; h_off < j->gqa; h_off++) {
        const uint32_t h = j->kh * j->gqa + h_off;
        for (uint32_t qb = 0u; qb < j->n_q; qb += 64u) {
            if (__atomic_load_n(&j->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            const uint32_t qv       = (qb + 64u <= j->n_q) ? 64u : (j->n_q - qb);
            const uint32_t n_halves = (qv > 32u) ? 2u : 1u;

            uint32_t n_act = j->n_all_active;
            if (j->mode == Q4_IMG_ATTN_CAUSAL) {
                int64_t q_max = (int64_t)(qb + qv - 1u) + (int64_t)j->causal_offset;
                if (q_max < 0) {
                    n_act = 0u;
                } else {
                    uint64_t max_kv   = (uint64_t)q_max + 1ULL;
                    uint32_t n_kblk_q = (max_kv < (uint64_t)j->total_kv)
                                      ? (uint32_t)((max_kv + 63ULL) >> 6) : j->n_kblk;
                    uint32_t cnt = 0u;
                    while (cnt < n_act && j->all_active_blks[cnt] < n_kblk_q) cnt++;
                    n_act = cnt;
                }
            }
            if (n_act == 0u) {
                for (uint32_t r = wid; r < qv; r += nw) {
                    memset(j->O + (size_t)(qb + r) * j->o_tok_stride + (size_t)h * 64u,
                           0, 64u * sizeof(float));
                }
                continue;
            }

            /* Step 0: Parallel 8T Q quant+pack into VTCM q_crot (4 KiB Sage / 8 KiB FP16) */
            for (uint32_t r = wid; r < qv; r += nw) {
                ws->m_state[r] = -FLT_MAX;
                ws->l_state[r] = 0.0f;
                memset(ws->o_acc[r], 0, 64u * sizeof(float));
            }
            if (j->use_sage) {
                uint8_t *quad_u8 =             (scr +   0u); /* 4 x 128 B = 512 B L1D */
                float   *q_row   = (float    *)(scr + 512u); /* 128 floats (hi 64 = 0) */
                memset(q_row + 64u, 0, 64u * sizeof(float));
                for (uint32_t q = wid; q < 16u; q += nw) {
                    for (uint32_t sub = 0u; sub < 4u; sub++) {
                        const uint32_t r = q * 4u + sub;
                        if (r < qv) {
                            const float *qr = j->Q + ((size_t)(qb + r) * j->n_heads + h) * 64u;
                            memcpy(q_row, qr, 64u * sizeof(float));
                            ws->sq_1[r] = q4_img_hvx_quant_act_u8_tile_v81(
                                              q_row, quad_u8 + (size_t)sub * 128u, 128u);
                        } else {
                            memset(quad_u8 + (size_t)sub * 128u, 0x80, 128u);
                            ws->sq_1[r] = 0.0f;
                        }
                    }
                    /* Pack low 64 cols of [4][128] u8 into 2 crotons (+0, +2048) in 4 KiB VTCM! */
                    q4_img_hvx_pack_hd64_q_quad_u8_v81(quad_u8, j->q_crot + (size_t)q * 128u);
                }
            } else {
                float    *pair_f32 = (float    *)(scr +    0u); /* 2 x 128 floats = 1 KiB */
                uint16_t *pair_f16 = (uint16_t *)(scr + 1024u); /* 2 x 128 u16    = 512 B */
                float     sq_pair[2];
                for (uint32_t rp = wid; rp < 32u; rp += nw) {
                    const uint32_t half = rp >> 4;
                    if (half >= n_halves) continue;
                    const uint32_t hrp = rp & 15u;
                    for (uint32_t sub = 0u; sub < 2u; sub++) {
                        const uint32_t r = rp * 2u + sub;
                        float *dst_r = pair_f32 + (size_t)sub * 128u;
                        if (r < qv) {
                            const float *qr = j->Q + ((size_t)(qb + r) * j->n_heads + h) * 64u;
                            memcpy(dst_r, qr, 64u * sizeof(float));
                            memset(dst_r + 64u, 0, 64u * sizeof(float));
                        } else {
                            memset(dst_r, 0, 128u * sizeof(float));
                        }
                    }
                    q4_hvx_f32_to_f16_perrow_128_v81(pair_f32, pair_f16, sq_pair, 2u);
                    ws->sq_1[rp * 2u + 0u] = sq_pair[0] * j->scale;
                    ws->sq_1[rp * 2u + 1u] = sq_pair[1] * j->scale;
                    /* Compact row 1 from offset 128 -> offset 64 for 64-col pack_row_pairs! */
                    memcpy(pair_f16 + 64u, pair_f16 + 128u, 128u);
                    q4_hmx_pack_row_32xK_hf_pairs_v81(pair_f16,
                                                      j->q_crot + (size_t)half * 4096u + (size_t)hrp * 128u,
                                                      64u, 1u);
                }
            }
            if (j->use_xattn) {
                attn_xattn_pool_qblk(j, h, qb, qv, 64u, wid, nw, (float *)(scr + 2048u));
            }
            if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
            if (j->use_xattn) {
                attn_xattn_select_worker(j, qb >> 6, n_act, 64u, wid, nw, n_other, &seq);
                n_act = j->cur_n_act;
            }

            /* Step 1: Prime batch 0 HMX Q * K^T -> s_crot[0][0..ng0-1] */
            const uint32_t n_groups = (n_act + bg - 1u) / bg;
            const uint32_t ng0      = (bg <= n_act) ? bg : n_act;
            q4_hmx_job_fn_t qk_cb   = j->use_sage
                                    ? img_attn_hmx_hd64_sage_qk_batch_cb
                                    : img_attn_hmx_hd64_qk_batch_cb;
            if (wid == 0u) {
                img_attn_fill_qk_batch(j, n_halves, 0u, ng0, 0u);
                int hrc = q4_img_session_hmx_submit(j->sess, qk_cb, &j->ha_qk);
                if (hrc == Q4_OK) hrc = q4_img_session_hmx_wait(j->sess);
                if (hrc != Q4_OK) __atomic_store_n(&j->hmx_err, hrc, __ATOMIC_RELEASE);
            }
            if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&j->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;

            /* Step 2: Batched overlapped HMX/HVX pipeline across grp = 0 .. n_groups - 1 */
            for (uint32_t grp = 0u; grp < n_groups; grp++) {
                const uint32_t cur = grp & 1u;
                const uint32_t nxt = cur ^ 1u;
                const uint32_t g0  = grp * bg;
                const uint32_t n_g = (g0 + bg <= n_act) ? bg : (n_act - g0);
                int sub_rc = Q4_OK;

                /* Half-Step A: HMX QK^T(grp+1) || HVX fused sm4+packp(grp) */
                if (wid == 0u && grp + 1u < n_groups) {
                    const uint32_t ng0_n = (grp + 1u) * bg;
                    const uint32_t n_gn  = (ng0_n + bg <= n_act) ? bg : (n_act - ng0_n);
                    img_attn_fill_qk_batch(j, n_halves, ng0_n, n_gn, nxt);
                    sub_rc = q4_img_session_hmx_submit(j->sess, qk_cb, &j->ha_qk);
                }
                img_attn_res_sm_packp_batch(j, qb, qv, g0, n_g, cur, wid, nw);
                if (wid == 0u && grp + 1u < n_groups) {
                    int wrc = (sub_rc == Q4_OK) ? q4_img_session_hmx_wait(j->sess) : sub_rc;
                    if (wrc != Q4_OK) __atomic_store_n(&j->hmx_err, wrc, __ATOMIC_RELEASE);
                }
                if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
                if (__atomic_load_n(&j->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;

                /* Half-Step B: HMX PV(grp) || HVX oacc(grp-1) */
                sub_rc = Q4_OK;
                if (wid == 0u) {
                    img_attn_fill_pv_batch(j, n_halves, g0, n_g, cur);
                    sub_rc = q4_img_session_hmx_submit(j->sess, img_attn_hmx_hd64_pv_batch_cb,
                                                       &j->ha_pv);
                }
                if (grp > 0u) {
                    const uint32_t g0_p = (grp - 1u) * bg;
                    img_attn_hd64_res_oacc_batch(j, h, qb, qv, g0_p, bg, nxt, 0, wid, nw);
                }
                if (wid == 0u) {
                    int wrc = (sub_rc == Q4_OK) ? q4_img_session_hmx_wait(j->sess) : sub_rc;
                    if (wrc != Q4_OK) __atomic_store_n(&j->hmx_err, wrc, __ATOMIC_RELEASE);
                }
                if (n_other > 0u && q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
                if (__atomic_load_n(&j->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            }

            /* Step 3: Drain final oacc(n_groups - 1) + fused 1/l normalize & store to O */
            const uint32_t last_grp = n_groups - 1u;
            const uint32_t last_g0  = last_grp * bg;
            const uint32_t last_ng  = n_act - last_g0;
            img_attn_hd64_res_oacc_batch(j, h, qb, qv, last_g0, last_ng, last_grp & 1u, 1, wid, nw);
            if (n_other > 0u && (qb + 64u < j->n_q || h_off + 1u < j->gqa)) {
                if (q4_submk_barrier(&j->bar, wid, n_other, &seq) != Q4_OK) return;
            }
        }
    }
}

static int img_attn_hd64_hmx_resident(q4_img_session_t *sess, const q4_img_attn_params_t *p,
                                      float scale, const uint8_t *kv_mask, uint32_t o_tok_stride,
                                      const q4_img_xattn_cfg_t *xattn,
                                      uint32_t *out_kept, uint32_t *out_tot) {
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    if (!vtcm || !vtcm->overlay_base || !q4_img_session_hmx_available(sess)) {
        return Q4_ERR_HMX_LOCK;
    }
    const uint32_t np       = (p->mode == Q4_IMG_ATTN_PREFIX_KV) ? p->n_prefix : 0u;
    const uint32_t total_kv = np + p->n_kv;
    const uint32_t n_kblk   = (total_kv + 63u) >> 6;
    const int      use_sage = ((p->flags & IMG_ATTN_FLAG_SAGE_INT8_QK) != 0u) ? 1 : 0;
    if (total_kv == 0u || n_kblk == 0u || n_kblk > Q4_IMG_ATTN_MAX_RES_BLKS) {
        return Q4_ERR_OOM_VTCM;
    }

    uint8_t  blk_mask_kind[Q4_IMG_ATTN_MAX_RES_BLKS];
    uint32_t all_active_blks[Q4_IMG_ATTN_MAX_RES_BLKS];
    uint32_t n_all_active = 0u;
    for (uint32_t blk = 0u; blk < n_kblk; blk++) {
        if (!kv_mask) {
            blk_mask_kind[blk] = 0u;
        } else {
            const uint32_t kb = blk << 6;
            const uint32_t kv = (kb + 64u <= total_kv) ? 64u : (total_kv - kb);
            uint32_t valid_cnt = 0u;
            for (uint32_t k = 0u; k < kv; k++) {
                if (kv_mask[kb + k] != 0u) valid_cnt++;
            }
            blk_mask_kind[blk] = (valid_cnt == 0u) ? 2u : ((valid_cnt == kv) ? 0u : 1u);
        }
        if (blk_mask_kind[blk] != 2u) {
            all_active_blks[n_all_active++] = blk;
        }
    }

    q4_img_attn_res_vtcm_t *vlay =
        (q4_img_attn_res_vtcm_t *)attn_alloc_aligned(64u, sizeof(*vlay));
    if (!vlay) return Q4_ERR_INTERNAL;
    const uint32_t eff_act     = (n_all_active > 0u) ? n_all_active : 1u;
    const uint32_t target_bg   = (eff_act <= 32u) ? 2u : ((eff_act <= 64u) ? 4u : 8u);
    const uint32_t bg_cands[4] = { 8u, 4u, 2u, 1u };
    int planned = 0;
    for (int bi = 0; bi < 4 && !planned; bi++) {
        uint32_t try_g = bg_cands[bi];
        if (try_g > target_bg) continue;
        if (try_g > n_kblk) try_g = n_kblk;
        if (try_g == 0u) try_g = 1u;
        if (q4_img_attn_plan_vtcm_resident_hd64_g(vlay, (uintptr_t)vtcm->overlay_base,
                                                  vtcm->overlay_bytes, n_kblk, try_g, use_sage)) {
            planned = 1;
        }
    }
    if (!planned) {
        free(vlay);
        return Q4_ERR_OOM_VTCM;
    }

    const int use_xattn = attn_xattn_is_active(xattn);
    img_attn_res_ws_t     *ws         = (img_attn_res_ws_t     *)attn_alloc_aligned(128u, sizeof(*ws));
    img_attn_res_kh_job_t *khj        = (img_attn_res_kh_job_t *)attn_alloc_aligned(64u, sizeof(*khj));
    float                 *sc_k_all   = (float *)attn_alloc_aligned(128u, (size_t)n_kblk * 64u * sizeof(float));
    float                 *sc_v_all   = (float *)attn_alloc_aligned(128u, (size_t)n_kblk * 64u * sizeof(float));
    float                 *k_pool_all = use_xattn
                                      ? (float *)attn_alloc_aligned(128u, (size_t)n_kblk * 8u * 64u * sizeof(float))
                                      : NULL;
    if (!ws || !khj || !sc_k_all || !sc_v_all || (use_xattn && !k_pool_all)) {
        free(k_pool_all); free(sc_v_all); free(sc_k_all); free(khj); free(ws); free(vlay);
        return Q4_ERR_INTERNAL;
    }

    uint32_t bias_id_ddr[64] __attribute__((aligned(128)));
    for (uint32_t i = 0u; i < 32u; i++) bias_id_ddr[i] = 0x00003C00u;
    for (uint32_t i = 32u; i < 64u; i++) bias_id_ddr[i] = 0u;
    uint32_t *bias_id_vtcm = (uint32_t *)(vtcm->overlay_base + vlay->off_bias_id);
    q4_hvx_copy_vecs_v81(bias_id_vtcm, bias_id_ddr, 2u);

    const uint32_t n_heads    = p->n_heads;
    const uint32_t n_kv_heads = p->n_kv_heads;
    const uint32_t gqa        = n_heads / n_kv_heads;
    const uint32_t batch_g    = vlay->batch_g;

    memset(khj, 0, sizeof(*khj));
    khj->sess          = sess;
    khj->vlay          = vlay;
    khj->vtcm_base     = vtcm->overlay_base;
    khj->ws            = ws;
    khj->Q             = (const float *)(uintptr_t)p->q_va;
    khj->K             = (const float *)(uintptr_t)p->k_va;
    khj->V             = (const float *)(uintptr_t)p->v_va;
    khj->K_pre         = (const float *)(uintptr_t)p->k_prefix_va;
    khj->V_pre         = (const float *)(uintptr_t)p->v_prefix_va;
    khj->O             = (float       *)(uintptr_t)p->o_va;
    khj->sc_k_all      = sc_k_all;
    khj->sc_v_all      = sc_v_all;
    khj->kv_mask       = kv_mask;
    khj->blk_mask_kind = blk_mask_kind;
    memcpy(khj->all_active_blks, all_active_blks, (size_t)n_all_active * sizeof(uint32_t));
    khj->active_blks_ptr = khj->all_active_blks;
    khj->n_all_active    = n_all_active;
    khj->batch_g         = batch_g;
    khj->use_xattn       = use_xattn;
    if (use_xattn) khj->xattn_cfg = *xattn;
    khj->k_pool_all      = k_pool_all;
    khj->q_crot          = vtcm->overlay_base + vlay->off_q_crot;
    for (uint32_t s = 0u; s < 2u; s++) {
        for (uint32_t gi = 0u; gi < batch_g; gi++) {
            khj->s_crot[s][gi] = vtcm->overlay_base + vlay->off_s_crot[s][gi];
            khj->p_crot[s][gi] = vtcm->overlay_base + vlay->off_p_crot[s][gi];
            khj->o_crot[s][gi] = vtcm->overlay_base + vlay->off_o_crot[s][gi];
        }
    }
    khj->bias_id       = bias_id_vtcm;
    khj->n_q           = p->n_q;
    khj->n_prefix      = np;
    khj->total_kv      = total_kv;
    khj->n_kblk        = n_kblk;
    khj->n_heads       = n_heads;
    khj->n_kv_heads    = n_kv_heads;
    khj->gqa           = gqa;
    khj->o_tok_stride  = o_tok_stride;
    khj->mode          = p->mode;
    khj->causal_offset = p->causal_offset;
    khj->use_sage      = use_sage;
    khj->scale         = scale;

    int rc = Q4_OK;
    for (uint32_t kh = 0u; kh < n_kv_heads && rc == Q4_OK; kh++) {
        khj->kh      = kh;
        khj->hmx_err = Q4_OK;
        q4_submk_barrier_init(&khj->bar);
        q4_img_pool_dispatch(sess, img_attn_hd64_res_kh_worker, khj);
        if (khj->hmx_err != Q4_OK) rc = khj->hmx_err;
    }

    if (out_kept) *out_kept = use_xattn ? khj->xattn_kept_sum
                                        : (n_heads * ((p->n_q + 63u) >> 6) * n_all_active);
    if (out_tot)  *out_tot  = use_xattn ? khj->xattn_tot_sum
                                        : (n_heads * ((p->n_q + 63u) >> 6) * n_all_active);
    free(k_pool_all);
    free(sc_v_all);
    free(sc_k_all);
    free(khj);
    free(ws);
    free(vlay);
    return rc;
}

static int img_attn_hd128_hmx(q4_img_session_t *sess, const q4_img_attn_params_t *p,
                              float scale, const uint8_t *kv_mask, uint32_t o_tok_stride,
                              const q4_img_xattn_cfg_t *xattn,
                              uint32_t *out_kept, uint32_t *out_tot) {
    q4_vtcm_arena_t *vtcm = q4_img_session_vtcm(sess);
    if (!vtcm || !vtcm->overlay_base || !q4_img_session_hmx_available(sess)) {
        return Q4_ERR_HMX_LOCK;
    }

    /* Turbo Wave fast path: VTCM-resident O(N_kv) pre-packed K+V + 8x-batched fused HMX/HVX */
    {
        int rrc = img_attn_hd128_hmx_resident(sess, p, scale, kv_mask, o_tok_stride,
                                              xattn, out_kept, out_tot);
        if (rrc == Q4_OK) return Q4_OK;
        if (rrc != Q4_ERR_OOM_VTCM) return rrc;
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
                        if (r < qv) {
                            ws->sq[r] = q4_img_hvx_quant_act_u8_tile_v81(ws->q_f32[r], ws->q_u8[r], 128u);
                        } else {
                            memset(ws->q_u8[r], 0x80, 128u);
                            ws->sq[r] = 0.0f;
                        }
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
                    float *dst = O + (size_t)(qb + r) * o_tok_stride + (size_t)h * 128u;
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

int q4_img_attn_run_xattn(q4_img_session_t *sess, const q4_img_attn_params_t *p,
                          const uint8_t *kv_mask, uint32_t o_tok_stride,
                          const q4_img_xattn_cfg_t *xattn,
                          uint32_t *out_blocks_kept, uint32_t *out_blocks_total) {
    if (out_blocks_kept)  *out_blocks_kept  = 0u;
    if (out_blocks_total) *out_blocks_total = 0u;
    if (!sess || !p || p->n_q == 0u || p->n_heads == 0u || p->n_kv_heads == 0u ||
        p->head_dim == 0u || p->head_dim > 256u || (p->n_heads % p->n_kv_heads) != 0u ||
        p->q_va == 0ULL || p->o_va == 0ULL) {
        return Q4_ERR_INVALID_ARG;
    }
    if (__builtin_expect(q4_img_session_is_yielded(sess) != 0, 0)) {
        return Q4_ERR_OOM_VTCM;
    }
    const uint32_t min_o_str = p->n_heads * p->head_dim;
    const uint32_t eff_o_str = (o_tok_stride != 0u) ? o_tok_stride : min_o_str;
    if (eff_o_str < min_o_str) return Q4_ERR_INVALID_ARG;
    if (p->n_kv > 0u && (p->k_va == 0ULL || p->v_va == 0ULL)) return Q4_ERR_INVALID_ARG;
    if (p->mode == Q4_IMG_ATTN_PREFIX_KV && p->n_prefix > 0u &&
        (p->k_prefix_va == 0ULL || p->v_prefix_va == 0ULL)) {
        return Q4_ERR_INVALID_ARG;
    }
    if (p->mode > Q4_IMG_ATTN_PREFIX_KV) return Q4_ERR_INVALID_ARG;

    const float scale = (p->attn_scale != 0.0f) ? p->attn_scale
                                               : (1.0f / sqrtf((float)p->head_dim));

#ifdef __hexagon__
    const int use_ref = (p->flags & Q4_IMG_OP_FLAG_REF_C) ? 1 : 0;
    if (!use_ref && p->head_dim == 128u && q4_img_session_hmx_available(sess)) {
        int rc = img_attn_hd128_hmx(sess, p, scale, kv_mask, eff_o_str,
                                    xattn, out_blocks_kept, out_blocks_total);
        if (rc == Q4_OK) return Q4_OK;
        if (rc != Q4_ERR_HMX_LOCK && rc != Q4_ERR_OOM_VTCM) return rc;
    } else if (!use_ref && p->head_dim == 64u && q4_img_session_hmx_available(sess)) {
        int rc = img_attn_hd64_hmx_resident(sess, p, scale, kv_mask, eff_o_str,
                                            xattn, out_blocks_kept, out_blocks_total);
        if (rc == Q4_OK) return Q4_OK;
        if (rc != Q4_ERR_HMX_LOCK && rc != Q4_ERR_OOM_VTCM) return rc;
    }
#else
    (void)xattn;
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
    rj.o_tok_stride  = eff_o_str;
    rj.mode          = p->mode;
    rj.causal_offset = p->causal_offset;
    rj.scale         = scale;
    rj.kv_mask       = kv_mask;
    q4_img_pool_dispatch(sess, img_attn_ref_worker, &rj);
    const uint32_t np = (p->mode == Q4_IMG_ATTN_PREFIX_KV) ? p->n_prefix : 0u;
    const uint32_t tot_blks = p->n_heads * ((p->n_q + 63u) >> 6) * (((np + p->n_kv) + 63u) >> 6);
    if (out_blocks_kept)  *out_blocks_kept  = tot_blks;
    if (out_blocks_total) *out_blocks_total = tot_blks;
    return Q4_OK;
}

int q4_img_attn_run_ex(q4_img_session_t *sess, const q4_img_attn_params_t *p,
                       const uint8_t *kv_mask, uint32_t o_tok_stride) {
    return q4_img_attn_run_xattn(sess, p, kv_mask, o_tok_stride, NULL, NULL, NULL);
}

int q4_img_attn_run_masked(q4_img_session_t *sess, const q4_img_attn_params_t *p,
                           const uint8_t *kv_mask) {
    return q4_img_attn_run_ex(sess, p, kv_mask, 0u);
}

int q4_img_attn_run(q4_img_session_t *sess, const q4_img_attn_params_t *p) {
    return q4_img_attn_run_ex(sess, p, NULL, 0u);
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

#ifdef __hexagon__
    const uint32_t nt    = t1 - t0;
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
