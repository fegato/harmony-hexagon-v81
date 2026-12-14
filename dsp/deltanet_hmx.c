/* deltanet_hmx.c - Exact Gated DeltaNet (30 linear-attention layers, 32x128x128 state):
 *   - 8-thread parallel exact FP32 recurrent step (decode K=1 & verify K=2..8)
 *   - Chunk-parallel WY formulation (BT=32) for prefill (batch_k >= 16, USE_HMX)
 *     with FP32 inter-chunk S_mat accumulation (zero long-context decay drift!)
 *   - Non-mutating verify replay (Q4_STEP_FLAG_VERIFY_NOMUT + q4_deltanet_commit)
 *   - Exact 0-byte-diff state checkpoint/restore & FNV-1a 64-bit state hash
 *
 * Math invariants (docs/QWEN4_MATH_SPEC.md Section 5):
 *   - ssm_beta_alpha[2048, 64]: rows [0:32] = beta, rows [32:64] = alpha
 *   - ssm_a is pre-negated when Q4_MODEL_FLAG_SSM_A_NEGATED is set (GGUF default)
 *   - Head pairing: grouped (vh >> 1) if Q4_MODEL_FLAG_GDN_PAIR_GROUPED, else tiled (vh & 15)
 *   - q and k get L2 norm (eps=1e-6); v is NOT normalized
 *   - Output o = (S_updated^T q) * rsqrt(128), then rms_norm(o, ssm_norm, 128, 1e-6) * sigmoid(z)
 *   - conv_hist is stored time-major [30, 3, 8192] FP32 (slot 0 oldest t-3, slot 2 newest t-1)
 */
#include "q4_dsp_internal.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

static inline float dn_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static inline float dn_silu(float x) {
    return x * dn_sigmoid(x);
}

static inline float dn_softplus(float x) {
    /* Arm 12 (overflow-free FP32 softplus): relu(x) + log1p(exp(-|x|)). */
    float ax = fabsf(x);
    float rx = (x > 0.0f) ? x : 0.0f;
    return rx + log1pf(expf(-ax));
}

/* =========================================================================
 * Checkpoint Save / Restore / FNV-1a 64-bit Hash (0-byte-diff rollback!)
 * ========================================================================= */

static size_t q4_gdn_ssm_bytes(const q4_state_desc_t *st) {
    size_t el = (st && st->gdn_state_dtype == 1u) ? 2u : 4u;
    return (size_t)Q4_GDN_LAYERS * Q4_GDN_HEADS_V * Q4_GDN_HEAD_DIM * Q4_GDN_HEAD_DIM * el;
}

static size_t q4_gdn_conv_bytes(void) {
    return (size_t)Q4_GDN_LAYERS * (Q4_GDN_CONV_KERNEL - 1u) * Q4_GDN_QKV_DIM * sizeof(float);
}

static size_t q4_ple_conv_bytes(void) {
    return (size_t)Q4_PLE_CONV_HIST * Q4_GDN_QKV_DIM * sizeof(float);
}

int q4_deltanet_state_save(const q4_state_desc_t *st, void *ckpt_dst) {
    if (!st || !ckpt_dst) return Q4_ERR_INVALID_ARG;
    uint8_t *dst = (uint8_t *)ckpt_dst;
    size_t ssm_b  = q4_gdn_ssm_bytes(st);
    size_t conv_b = q4_gdn_conv_bytes();
    size_t ple_b  = q4_ple_conv_bytes();
    if (st->gdn_s_vaddr) {
        memcpy(dst, (const void *)(uintptr_t)st->gdn_s_vaddr, ssm_b);
        dst += ssm_b;
    }
    if (st->gdn_conv_vaddr) {
        memcpy(dst, (const void *)(uintptr_t)st->gdn_conv_vaddr, conv_b);
        dst += conv_b;
    }
    if (st->ple_conv_hist_vaddr) {
        memcpy(dst, (const void *)(uintptr_t)st->ple_conv_hist_vaddr, ple_b);
        dst += ple_b;
    }
    memcpy(dst, &st->seq_len, sizeof(uint32_t));
    return Q4_OK;
}

int q4_deltanet_state_restore(q4_state_desc_t *st, const void *ckpt_src) {
    if (!st || !ckpt_src) return Q4_ERR_INVALID_ARG;
    const uint8_t *src = (const uint8_t *)ckpt_src;
    size_t ssm_b  = q4_gdn_ssm_bytes(st);
    size_t conv_b = q4_gdn_conv_bytes();
    size_t ple_b  = q4_ple_conv_bytes();
    if (st->gdn_s_vaddr) {
        memcpy((void *)(uintptr_t)st->gdn_s_vaddr, src, ssm_b);
        src += ssm_b;
    }
    if (st->gdn_conv_vaddr) {
        memcpy((void *)(uintptr_t)st->gdn_conv_vaddr, src, conv_b);
        src += conv_b;
    }
    if (st->ple_conv_hist_vaddr) {
        memcpy((void *)(uintptr_t)st->ple_conv_hist_vaddr, src, ple_b);
        src += ple_b;
    }
    memcpy(&st->seq_len, src, sizeof(uint32_t));
    st->pending_verify_k = 0u;
    return Q4_OK;
}

static uint64_t fnv1a_update(uint64_t h, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

uint64_t q4_deltanet_state_hash(const q4_state_desc_t *st) {
    uint64_t h = 14695981039346656037ULL;
    if (!st) return h;
    if (st->gdn_s_vaddr) {
        h = fnv1a_update(h, (const uint8_t *)(uintptr_t)st->gdn_s_vaddr, q4_gdn_ssm_bytes(st));
    }
    if (st->gdn_conv_vaddr) {
        h = fnv1a_update(h, (const uint8_t *)(uintptr_t)st->gdn_conv_vaddr, q4_gdn_conv_bytes());
    }
    if (st->ple_conv_hist_vaddr) {
        h = fnv1a_update(h, (const uint8_t *)(uintptr_t)st->ple_conv_hist_vaddr, q4_ple_conv_bytes());
    }
    return h;
}

/* =========================================================================
 * Helper: load/store head state S[128, 128] (supports F32 default & F16)
 * ========================================================================= */
static void dn_load_head_s(const q4_state_desc_t *st, uint32_t gslot, uint32_t vh, float *dst) {
    const size_t head_elems = 128u * 128u;
    const size_t idx = ((size_t)gslot * Q4_GDN_HEADS_V + vh) * head_elems;
    if (st->gdn_state_dtype == 1u) {
        const uint16_t *p = (const uint16_t *)(uintptr_t)st->gdn_s_vaddr + idx;
        for (size_t i = 0; i < head_elems; i++) dst[i] = q4_f16_to_f32_bits(p[i]);
    } else {
        const float *p = (const float *)(uintptr_t)st->gdn_s_vaddr + idx;
        memcpy(dst, p, head_elems * sizeof(float));
    }
}

static void dn_store_head_s(const q4_state_desc_t *st, uint32_t gslot, uint32_t vh, const float *src) {
    const size_t head_elems = 128u * 128u;
    const size_t idx = ((size_t)gslot * Q4_GDN_HEADS_V + vh) * head_elems;
    if (st->gdn_state_dtype == 1u) {
        uint16_t *p = (uint16_t *)(uintptr_t)st->gdn_s_vaddr + idx;
        for (size_t i = 0; i < head_elems; i++) p[i] = q4_f32_to_f16_bits(src[i]);
    } else {
        float *p = (float *)(uintptr_t)st->gdn_s_vaddr + idx;
        memcpy(p, src, head_elems * sizeof(float));
    }
}

static void dn_commit_conv_hist(float *chist, const float *qkv, uint32_t n_keep) {
    const uint32_t C = Q4_GDN_QKV_DIM; /* 8192 */
    if (!chist || !qkv || n_keep == 0u) return;
    if (n_keep >= 3u) {
        memcpy(chist, qkv + (size_t)(n_keep - 3u) * C, (size_t)3u * C * sizeof(float));
    } else {
        uint32_t keep = 3u - n_keep;
        memmove(chist, chist + (size_t)n_keep * C, (size_t)keep * C * sizeof(float));
        memcpy(chist + (size_t)keep * C, qkv, (size_t)n_keep * C * sizeof(float));
    }
}

static void dn_commit_conv_hist_path(float *chist, const float *qkv,
                                     uint32_t n_keep, const uint8_t *win_path) {
    if (!win_path) {
        dn_commit_conv_hist(chist, qkv, n_keep);
        return;
    }
    if (n_keep == 0u) return;
    const uint32_t C = Q4_GDN_QKV_DIM;
    if (n_keep >= 3u) {
        const uint32_t off = n_keep - 3u;
        for (uint32_t i = 0u; i < 3u; i++) {
            memcpy(chist + (size_t)i * C, qkv + (size_t)win_path[off + i] * C, C * sizeof(float));
        }
    } else {
        const uint32_t keep = 3u - n_keep;
        memmove(chist, chist + (size_t)n_keep * C, (size_t)keep * C * sizeof(float));
        for (uint32_t i = 0u; i < n_keep; i++) {
            memcpy(chist + (size_t)(keep + i) * C, qkv + (size_t)win_path[i] * C, C * sizeof(float));
        }
    }
}

/* =========================================================================
 * Parallel Per-Head Recurrence (Exact) & WY Chunk-Parallel Solver (BT=32)
 * ========================================================================= */

typedef struct {
    q4_engine_ctx_t *ctx;
    uint32_t         gslot;
    uint32_t         batch_k;
    const float     *h_norm;   /* [K, 8192]: q[0:2048], k[2048:4096], v[4096:8192] */
    const float     *gate_log; /* [K, 32] log decay (<= 0) */
    const float     *g_exp;    /* [K, 32] exp(gate_log) */
    const float     *beta;     /* [K, 32] sigmoid(b) */
    float           *o_out;    /* [K, 4096] unnormalized output */
    int              grouped;
    int              nomut;
    int              use_wy;
    int              use_ref;
    float           *s_tmp_pool;  /* [nw, (1 or 2)*128*128] scratch for nomut / f16 state */
    float           *s_vtcm_pool; /* [nw, 2*128*128] optional 128B-aligned VTCM S pair (HVX vmem only!) */
    float           *wy_pool;     /* [nw, Q4_DN_WY_SCALAR_FLOATS] persistent L1D/L2-hot DDR scalar WY ws */
    float           *wy_hvx_pool; /* [nw, Q4_DN_WY_HVX_FLOATS] VTCM wy_scratch (or DDR fallback; HVX vmem only when VTCM!) */
    float           *s_override;  /* Wave-6 P1: optional read-only FP32 Core GDN snapshot S */
    const q4_tree_verify_t *tree; /* Wave-14C-2: non-NULL during K<=8 spine-tree verify */
} dn_rec_job_t;

static void dn_head_step_f32(float *S, const float *q, const float *k, const float *v,
                             float g, float beta, float *o, int use_ref) {
    const float scale = 0.08838834764831845f; /* 1 / sqrt(128) */
    float kv[128] __attribute__((aligned(128)));
    float delta[128] __attribute__((aligned(128)));
#ifdef __hexagon__
    if (!use_ref && ((uintptr_t)S & 127u) == 0u &&
        (o == NULL || ((uintptr_t)o & 127u) == 0u)) {
        /* 0-ULP C-exact resident-HVX pass 1 + delta + pass 2 (exact FP32 state #113!). */
        q4_hvx_gdn_kv_f32_v81(S, k, kv);
        if (((uintptr_t)v & 127u) == 0u) {
            q4_hvx_vec_scale_axpy_f32_v81(kv, v, -g, 1.0f, 128u);
            q4_hvx_vec_scale_f32_v81(kv, beta, 128u);
            q4_hvx_gdn_state_step_f32_v81(S, q, k, kv, g, o);
            return;
        }
        for (uint32_t c = 0u; c < 128u; c++) {
            delta[c] = (v[c] - g * kv[c]) * beta;
        }
        q4_hvx_gdn_state_step_f32_v81(S, q, k, delta, g, o);
        return;
    }
#endif
    float o_acc[128] __attribute__((aligned(128)));
    memset(kv, 0, sizeof(kv));

    /* kv[col] = sum_r S[r, col] * k[r] */
    for (uint32_t r = 0u; r < 128u; r++) {
        float kr = k[r];
        const float *sr = S + (size_t)r * 128u;
        for (uint32_t c = 0u; c < 128u; c++) kv[c] += sr[c] * kr;
    }

    for (uint32_t c = 0u; c < 128u; c++) {
        delta[c] = (v[c] - g * kv[c]) * beta;
        o_acc[c] = 0.0f;
    }

    /* S[r, col] = g * S[r, col] + k[r] * delta[col]; o[col] += S[r, col] * q[r] */
    for (uint32_t r = 0u; r < 128u; r++) {
        float kr = k[r];
        float qr = q ? q[r] : 0.0f;
        float *sr = S + (size_t)r * 128u;
        for (uint32_t c = 0u; c < 128u; c++) {
            float sv = g * sr[c] + kr * delta[c];
            sr[c] = sv;
            o_acc[c] += sv * qr;
        }
    }
    if (o) {
        for (uint32_t c = 0u; c < 128u; c++) o[c] = o_acc[c] * scale;
    }
    (void)use_ref;
}

static void dn_head_step_seq_f32(float *S, uint32_t batch_k,
                                 const float *h_norm, size_t tok_stride,
                                 uint32_t q_off, uint32_t k_off, uint32_t v_off,
                                 const float *g_exp, uint32_t g_stride, uint32_t g_off,
                                 const float *beta, uint32_t b_stride, uint32_t b_off,
                                 float *o_out, size_t o_stride, uint32_t o_off,
                                 int use_ref) {
    if (batch_k == 0u) return;
#ifdef __hexagon__
    if (!use_ref && batch_k > 1u && ((uintptr_t)S & 127u) == 0u &&
        (o_out == NULL || ((((uintptr_t)(o_out + o_off) | (o_stride * sizeof(float))) & 127u) == 0u))) {
        /* B5/C1 fused dual-dot multi-token recurrence:
         * 1 initial kv pass + (batch_k - 1) dual-dot steps + 1 final step,
         * eliminating (batch_k - 1) full 64 KiB S sweeps! */
        float kv[128]    __attribute__((aligned(128)));
        float delta[128] __attribute__((aligned(128)));
        const float *k0 = h_norm + k_off;
        q4_hvx_gdn_kv_f32_v81(S, k0, kv);
        for (uint32_t t = 0u; t < batch_k; t++) {
            const float *ht = h_norm + (size_t)t * tok_stride;
            const float *q  = o_out ? (ht + q_off) : NULL;
            const float *k  = ht + k_off;
            const float *v  = ht + v_off;
            const float  gt = g_exp[(size_t)t * g_stride + g_off];
            const float  bt = beta[(size_t)t * b_stride + b_off];
            float       *ot = o_out ? (o_out + (size_t)t * o_stride + o_off) : NULL;
            if (((uintptr_t)v & 127u) == 0u) {
                memcpy(delta, kv, sizeof(delta));
                q4_hvx_vec_scale_axpy_f32_v81(delta, v, -gt, 1.0f, 128u);
                q4_hvx_vec_scale_f32_v81(delta, bt, 128u);
            } else {
                for (uint32_t c = 0u; c < 128u; c++) {
                    delta[c] = (v[c] - gt * kv[c]) * bt;
                }
            }
            if (t + 1u < batch_k) {
                const float *k_next = h_norm + (size_t)(t + 1u) * tok_stride + k_off;
                q4_hvx_gdn_state_step_dual_f32_v81(S, q, k, delta, gt, ot, k_next, kv);
            } else {
                q4_hvx_gdn_state_step_f32_v81(S, q, k, delta, gt, ot);
            }
        }
        return;
    }
#endif
    for (uint32_t t = 0u; t < batch_k; t++) {
        const float *ht = h_norm + (size_t)t * tok_stride;
        const float *q  = o_out ? (ht + q_off) : NULL;
        const float *k  = ht + k_off;
        const float *v  = ht + v_off;
        float       *ot = o_out ? (o_out + (size_t)t * o_stride + o_off) : NULL;
        dn_head_step_f32(S, q, k, v,
                         g_exp[(size_t)t * g_stride + g_off],
                         beta[(size_t)t * b_stride + b_off],
                         ot, use_ref);
    }
}

/* Wave-14C-2: Exact LIFO DFS spine-tree per-head recurrence (0-2 forks, 0-ULP linear parity!). */
static void dn_head_step_tree_f32(float *S, float *fork_s0, float *fork_s1,
                                  const q4_tree_verify_t *tr,
                                  const float *h_norm, size_t tok_stride,
                                  uint32_t q_off, uint32_t k_off, uint32_t v_off,
                                  const float *g_exp, uint32_t g_stride, uint32_t g_off,
                                  const float *beta, uint32_t b_stride, uint32_t b_off,
                                  float *o_out, size_t o_stride, uint32_t o_off,
                                  int use_ref) {
    if (!tr || tr->k == 0u) return;
    if (tr->n_forks == 0u) {
        dn_head_step_seq_f32(S, tr->k, h_norm, tok_stride, q_off, k_off, v_off,
                             g_exp, g_stride, g_off, beta, b_stride, b_off,
                             o_out, o_stride, o_off, use_ref);
        return;
    }
    float   *f_buf[2] = { fork_s0, fork_s1 };
    uint8_t  f_node[2] = { 0u, 0u };
    uint8_t  f_rem[2]  = { 0u, 0u };
    uint32_t sp = 0u;
    const uint32_t K = tr->k;
    for (uint32_t t = 0u; t < K; t++) {
        if (t > 0u && tr->parent[t] != (uint8_t)(t - 1u)) {
            if (sp == 0u || f_node[sp - 1u] != tr->parent[t]) return;
            float *src_f = f_buf[sp - 1u];
#ifdef __hexagon__
            if (!use_ref && (((uintptr_t)S | (uintptr_t)src_f) & 127u) == 0u) {
                q4_hvx_copy_64k_v81(S, src_f);
            } else
#endif
            {
                memcpy(S, src_f, 128u * 128u * sizeof(float));
            }
            if (--f_rem[sp - 1u] == 0u) sp--;
        }
        const float *ht = h_norm + (size_t)t * tok_stride;
        const float *q  = o_out ? (ht + q_off) : NULL;
        const float *k  = ht + k_off;
        const float *v  = ht + v_off;
        float       *ot = o_out ? (o_out + (size_t)t * o_stride + o_off) : NULL;
        dn_head_step_f32(S, q, k, v,
                         g_exp[(size_t)t * g_stride + g_off],
                         beta[(size_t)t * b_stride + b_off],
                         ot, use_ref);
        if (tr->out_deg[t] >= 2u && sp < 2u) {
            float *dst_f = f_buf[sp];
#ifdef __hexagon__
            if (!use_ref && (((uintptr_t)dst_f | (uintptr_t)S) & 127u) == 0u) {
                q4_hvx_copy_64k_v81(dst_f, S);
            } else
#endif
            {
                memcpy(dst_f, S, 128u * 128u * sizeof(float));
            }
            f_node[sp] = (uint8_t)t;
            f_rem[sp]  = (uint8_t)(tr->out_deg[t] - 1u);
            sp++;
        }
    }
}

/* Wave-14C-2: Exact winning-path replay step sequence for GDN tree commit. */
static void dn_head_step_path_f32(float *S, uint32_t n_keep, const uint8_t *win_path,
                                  const float *h_norm, size_t tok_stride,
                                  uint32_t k_off, uint32_t v_off,
                                  const float *g_exp, uint32_t g_stride, uint32_t g_off,
                                  const float *beta, uint32_t b_stride, uint32_t b_off,
                                  int use_ref) {
    if (n_keep == 0u) return;
    if (!win_path) {
        dn_head_step_seq_f32(S, n_keep, h_norm, tok_stride, 0u, k_off, v_off,
                             g_exp, g_stride, g_off, beta, b_stride, b_off,
                             NULL, 0u, 0u, use_ref);
        return;
    }
#ifdef __hexagon__
    if (!use_ref && n_keep > 1u && ((uintptr_t)S & 127u) == 0u) {
        float kv[128]    __attribute__((aligned(128)));
        float delta[128] __attribute__((aligned(128)));
        const float *k0 = h_norm + (size_t)win_path[0] * tok_stride + k_off;
        q4_hvx_gdn_kv_f32_v81(S, k0, kv);
        for (uint32_t s = 0u; s < n_keep; s++) {
            const uint32_t ti = (uint32_t)win_path[s];
            const float *ht = h_norm + (size_t)ti * tok_stride;
            const float *k  = ht + k_off;
            const float *v  = ht + v_off;
            const float  gt = g_exp[(size_t)ti * g_stride + g_off];
            const float  bt = beta[(size_t)ti * b_stride + b_off];
            if (((uintptr_t)v & 127u) == 0u) {
                memcpy(delta, kv, sizeof(delta));
                q4_hvx_vec_scale_axpy_f32_v81(delta, v, -gt, 1.0f, 128u);
                q4_hvx_vec_scale_f32_v81(delta, bt, 128u);
            } else {
                for (uint32_t c = 0u; c < 128u; c++) {
                    delta[c] = (v[c] - gt * kv[c]) * bt;
                }
            }
            if (s + 1u < n_keep) {
                const float *k_next = h_norm + (size_t)win_path[s + 1u] * tok_stride + k_off;
                q4_hvx_gdn_state_step_dual_f32_v81(S, NULL, k, delta, gt, NULL, k_next, kv);
            } else {
                q4_hvx_gdn_state_step_f32_v81(S, NULL, k, delta, gt, NULL);
            }
        }
        return;
    }
#endif
    for (uint32_t s = 0u; s < n_keep; s++) {
        const uint32_t ti = (uint32_t)win_path[s];
        const float *ht = h_norm + (size_t)ti * tok_stride;
        dn_head_step_f32(S, NULL, ht + k_off, ht + v_off,
                         g_exp[(size_t)ti * g_stride + g_off],
                         beta[(size_t)ti * b_stride + b_off],
                         NULL, use_ref);
    }
}

/* Arm 12 (GDN_FAST=1): Exact closed-form 3-step factored Neumann inverse for an 8x8
 * strictly lower-triangular matrix N (N^8 == 0): (I + N)^-1 = (I - N)(I + N^2)(I + N^4). */
static __attribute__((noinline)) void dn_inv_unit_lower_8x8_f32(const float N[8][8],
                                                                float D[8][8]) {
    float N2[8][8];
    float N4[8][8];
    float Q[8][8];
    memset(N2, 0, sizeof(N2));
    memset(N4, 0, sizeof(N4));

    #pragma clang loop unroll(disable) vectorize(disable)
    for (uint32_t i = 2u; i < 8u; i++) {
        for (uint32_t j = 0u; j <= i - 2u; j++) {
            float s = 0.0f;
            for (uint32_t m = j + 1u; m < i; m++) s += N[i][m] * N[m][j];
            N2[i][j] = s;
        }
    }
    #pragma clang loop unroll(disable) vectorize(disable)
    for (uint32_t i = 4u; i < 8u; i++) {
        for (uint32_t j = 0u; j <= i - 4u; j++) {
            float s = 0.0f;
            for (uint32_t m = j + 2u; m <= i - 2u; m++) s += N2[i][m] * N2[m][j];
            N4[i][j] = s;
        }
    }
    /* Q = (I - N)(I + N^2) = I - N + N^2 - N * N^2 */
    #pragma clang loop unroll(disable) vectorize(disable)
    for (uint32_t i = 0u; i < 8u; i++) {
        for (uint32_t j = 0u; j < 8u; j++) {
            Q[i][j] = (i == j) ? 1.0f : ((i > j) ? (N2[i][j] - N[i][j]) : 0.0f);
        }
    }
    #pragma clang loop unroll(disable) vectorize(disable)
    for (uint32_t i = 3u; i < 8u; i++) {
        for (uint32_t j = 0u; j <= i - 3u; j++) {
            float s = 0.0f;
            for (uint32_t m = j + 2u; m < i; m++) s += N[i][m] * N2[m][j];
            Q[i][j] -= s;
        }
    }
    /* D = Q * (I + N^4) = Q + N^4 + (Q - I) * N^4 */
    #pragma clang loop unroll(disable) vectorize(disable)
    for (uint32_t i = 0u; i < 8u; i++) {
        for (uint32_t j = 0u; j < 8u; j++) {
            D[i][j] = Q[i][j] + N4[i][j];
        }
    }
    #pragma clang loop unroll(disable) vectorize(disable)
    for (uint32_t i = 5u; i < 8u; i++) {
        for (uint32_t j = 0u; j <= i - 5u; j++) {
            float s = 0.0f;
            for (uint32_t m = j + 4u; m < i; m++) s += Q[i][m] * N4[m][j];
            D[i][j] += s;
        }
    }
}

/* Invert unit lower-triangular (I + A) for bt <= 32 via exact 8x8 factored diagonal
 * blocks D_b = (I + A_bb)^-1 and block forward solve T_bc = -D_b * sum_{k=c}^{b-1} A_bk T_kc. */
void q4_gdn_wy_inv_factored8_f32(const float *A_32x32, float *T_32x32, uint32_t bt) {
    if (!A_32x32 || !T_32x32 || bt == 0u || bt > 32u) return;
    const float (*A)[32] = (const float (*)[32])A_32x32;
    float (*T)[32]       = (float (*)[32])T_32x32;
    float N[8][8];
    float D[8][8];
    float B[8][8];
    for (uint32_t i = 0u; i < bt; i++) {
        memset(T[i], 0, (size_t)bt * sizeof(float));
    }
    const uint32_t nb = (bt + 7u) >> 3;
    #pragma clang loop unroll(disable) vectorize(disable)
    for (uint32_t b = 0u; b < nb; b++) {
        const uint32_t r0 = b << 3;
        const uint32_t mr = (bt - r0 > 8u) ? 8u : (bt - r0);
        memset(N, 0, sizeof(N));
        for (uint32_t r = 1u; r < mr; r++) {
            for (uint32_t c = 0u; c < r; c++) {
                N[r][c] = A[r0 + r][r0 + c];
            }
        }
        dn_inv_unit_lower_8x8_f32(N, D);
        for (uint32_t r = 0u; r < mr; r++) {
            for (uint32_t c = 0u; c <= r; c++) {
                T[r0 + r][r0 + c] = D[r][c];
            }
        }
        for (uint32_t cb = 0u; cb < b; cb++) {
            const uint32_t c0 = cb << 3;
            for (uint32_t r = 0u; r < mr; r++) {
                const float *ar = A[r0 + r];
                for (uint32_t c = 0u; c < 8u; c++) {
                    float s = 0.0f;
                    const uint32_t m_start = c0 + c;
                    for (uint32_t m = m_start; m < r0; m++) {
                        s += ar[m] * T[m][c0 + c];
                    }
                    B[r][c] = s;
                }
            }
            for (uint32_t r = 0u; r < mr; r++) {
                for (uint32_t c = 0u; c < 8u; c++) {
                    float s = B[r][c];
                    for (uint32_t m = 0u; m < r; m++) {
                        s += D[r][m] * B[m][c];
                    }
                    T[r0 + r][c0 + c] = -s;
                }
            }
        }
    }
}

/* Arm 23a: Invert unit lower-triangular (I + A) for bt <= 64 (stride 64) via exact
 * 8x8 factored diagonal blocks D_b = (I + A_bb)^-1 and block forward substitution. */
void q4_gdn_wy_inv_factored8_64_f32(const float *A_64x64, float *T_64x64, uint32_t bt) {
    if (!A_64x64 || !T_64x64 || bt == 0u || bt > 64u) return;
    const float (*A)[64] = (const float (*)[64])A_64x64;
    float (*T)[64]       = (float (*)[64])T_64x64;
    float N[8][8];
    float D[8][8];
    float B[8][8];
    for (uint32_t i = 0u; i < bt; i++) {
        memset(T[i], 0, (size_t)bt * sizeof(float));
    }
    const uint32_t nb = (bt + 7u) >> 3;
    #pragma clang loop unroll(disable) vectorize(disable)
    for (uint32_t b = 0u; b < nb; b++) {
        const uint32_t r0 = b << 3;
        const uint32_t mr = (bt - r0 > 8u) ? 8u : (bt - r0);
        memset(N, 0, sizeof(N));
        for (uint32_t r = 1u; r < mr; r++) {
            for (uint32_t c = 0u; c < r; c++) {
                N[r][c] = A[r0 + r][r0 + c];
            }
        }
        dn_inv_unit_lower_8x8_f32(N, D);
        for (uint32_t r = 0u; r < mr; r++) {
            for (uint32_t c = 0u; c <= r; c++) {
                T[r0 + r][r0 + c] = D[r][c];
            }
        }
        for (uint32_t cb = 0u; cb < b; cb++) {
            const uint32_t c0 = cb << 3;
            for (uint32_t r = 0u; r < mr; r++) {
                const float *ar = A[r0 + r];
                for (uint32_t c = 0u; c < 8u; c++) {
                    float s = 0.0f;
                    const uint32_t m_start = c0 + c;
                    for (uint32_t m = m_start; m < r0; m++) {
                        s += ar[m] * T[m][c0 + c];
                    }
                    B[r][c] = s;
                }
            }
            for (uint32_t r = 0u; r < mr; r++) {
                for (uint32_t c = 0u; c < 8u; c++) {
                    float s = B[r][c];
                    for (uint32_t m = 0u; m < r; m++) {
                        s += D[r][m] * B[m][c];
                    }
                    T[r0 + r][c0 + c] = -s;
                }
            }
        }
    }
}

/* Wave-8 P1: Split BT=32 Chunkwise WY DeltaNet scratch (0 per-layer memalign/free, 0 scalar VTCM!):
 *   - wy_scalar (L1D/L2-hot DDR, 25,088 floats = 98 KiB/worker -> 784 KiB @ 8T <= 1 MiB L2!):
 *       A, T, KK, QK, dec_ij, M_tri [6 x 32 x 64] + W, Q_blk, K_blk [3 x 32 x 128] + G/b/exp [512].
 *   - wy_hvx (vtcm->gdn.wy_scratch when use_hvx, 13,312 floats = 52 KiB/worker -> 416 KiB @ 8T <= 1 MiB VTCM!):
 *       V_blk, U, Vnew [3 x 32 x 128] + ws_tmp [8 x 128] — 100% pure 128B HVX vmem ONLY (0 scalar VTCM!). */
#define Q4_DN_WY_SCALAR_FLOATS (32u * 64u * 6u + 32u * 128u * 3u + 512u)
#define Q4_DN_WY_HVX_FLOATS    (32u * 128u * 3u + 8u * 128u)

#ifdef __hexagon__
static const float q4_dn_zero_128f[128] __attribute__((aligned(128))) = { 0.0f };
#endif

static __attribute__((noinline)) void dn_head_wy_from_qk_f32(
        float *S,
        const float (*Q_blk)[128], const float (*K_blk)[128],
        const float (*KK)[64], const float (*QK)[64],
        const float *h_norm, const float *gate_log, const float *beta,
        uint32_t t0, uint32_t bt, uint32_t bt_pad, uint32_t vh,
        float *o_out, float *wy_scalar, float *wy_hvx, int use_hvx) {
    const float scale = 0.08838834764831845f;
    float (*A)[64]      = (float (*)[64])wy_scalar;                    /*     0..2047 */
    float (*T)[64]      = (float (*)[64])(wy_scalar +  2048u);         /*  2048..4095 */
    /* KK @ 4096, QK @ 6144 (owned by caller pair!) */
    float (*dec_ij)[64] = (float (*)[64])(wy_scalar +  8192u);         /*  8192..10239 */
    float (*M_tri)[64]  = (float (*)[64])(wy_scalar + 10240u);         /* 10240..12287 */
    float (*W)[128]     = (float (*)[128])(wy_scalar + 12288u);        /* 12288..16383 */
    /* Q_blk @ 16384, K_blk @ 20480 (owned by caller pair!) */
    float *G            = wy_scalar + 24576u;
    float *b_vec        = G +  64u;
    float *exp_g        = G + 128u;
    float *inv_exp_g    = G + 192u;
    float *b_eg         = G + 256u;

    float (*V_blk)[128] = (float (*)[128])wy_hvx;                      /*     0..4095 */
    float (*U)[128]     = (float (*)[128])(wy_hvx +  4096u);           /*  4096..8191 */
    float (*Vnew)[128]  = (float (*)[128])(wy_hvx +  8192u);           /*  8192..12287 */
    float (*ws_tmp)[128]= (float (*)[128])(wy_hvx + 12288u);           /* 12288..13311 */
#ifndef __hexagon__
    (void)bt_pad;
    (void)ws_tmp;
    (void)use_hvx;
    (void)M_tri;
    (void)V_blk;
#endif

    double G64[64];
    double gsum = 0.0, g_min = 0.0, g_max = 0.0;
    for (uint32_t i = 0u; i < bt; i++) {
        gsum += (double)gate_log[(size_t)(t0 + i) * 32u + vh];
        G64[i]   = gsum;
        G[i]     = (float)gsum;
        b_vec[i] = beta[(size_t)(t0 + i) * 32u + vh];
        if (i == 0u || gsum < g_min) g_min = gsum;
        if (i == 0u || gsum > g_max) g_max = gsum;
    }

    /* Strictly overflow-safe: only use exp(G[i])*exp(-G[j]) when exp(-G[j]) cannot overflow;
     * otherwise compute expf((float)(G64[i] - G64[j])) directly (0 cancellation, in (0, 1] for G<=0!). */
    const int fast_exp = (g_min > -80.0 && g_max < 80.0 && (g_max - g_min) < 80.0);
    for (uint32_t i = 0u; i < bt; i++) {
        float eg = expf(G[i]);
        exp_g[i] = eg;
        b_eg[i]  = b_vec[i] * eg;
        if (fast_exp) inv_exp_g[i] = expf(-G[i]);
    }

    /* Reuse shared KK[i][j] and precompute lower-triangular dec_ij[i][j] = exp(G[i] - G[j]). */
    for (uint32_t i = 0u; i < bt; i++) {
        const float egi = exp_g[i];
        const float bi  = b_vec[i];
        for (uint32_t j = 0u; j < i; j++) {
            float dec = fast_exp ? (egi * inv_exp_g[j]) : expf((float)(G64[i] - G64[j]));
            dec_ij[i][j] = dec;
            A[i][j]      = bi * dec * KK[i][j];
        }
        dec_ij[i][i] = 1.0f;
        for (uint32_t j = i; j < bt; j++) {
            A[i][j] = 0.0f;
        }
    }

    /* Exact 8x8 factored block WY inverse T = (I + A)^-1 for bt <= 64 */
    q4_gdn_wy_inv_factored8_64_f32(&A[0][0], &T[0][0], bt);

    /* W = T @ (diag(beta * exp(G)) @ K_blk), U = T @ (diag(beta) @ V) */
#ifdef __hexagon__
    if (use_hvx) {
        for (uint32_t i = 0u; i < bt; i++) {
            q4_hvx_copy_vecs_v81(V_blk[i],
                                 h_norm + (size_t)(t0 + i) * 8192u + 4096u + (size_t)vh * 128u, 4u);
            for (uint32_t j = 0u; j <= i; j++) M_tri[i][j] = T[i][j] * b_eg[j];
            if (i + 1u < bt_pad) memset(&M_tri[i][i + 1u], 0, (size_t)(bt_pad - (i + 1u)) * sizeof(float));
        }
        if (bt < bt_pad) {
            memset(M_tri[bt], 0, (size_t)(bt_pad - bt) * 64u * sizeof(float));
            for (uint32_t i = bt; i < bt_pad; i++) q4_hvx_copy_vecs_v81(V_blk[i], q4_dn_zero_128f, 4u);
        }
        for (uint32_t i0 = 0u; i0 < bt_pad; i0 += 8u) {
            const uint32_t kl = (i0 + 8u <= bt) ? (i0 + 8u) : bt;
            q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&K_blk[0][0],       M_tri[i0], W[i0],       512u, kl);
            q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&K_blk[0][0] + 64u, M_tri[i0], W[i0] + 64u, 512u, kl);
        }
        for (uint32_t i = 0u; i < bt; i++) {
            for (uint32_t j = 0u; j <= i; j++) M_tri[i][j] = T[i][j] * b_vec[j];
        }
        for (uint32_t i0 = 0u; i0 < bt_pad; i0 += 8u) {
            const uint32_t kl = (i0 + 8u <= bt) ? (i0 + 8u) : bt;
            q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&V_blk[0][0],       M_tri[i0], U[i0],       512u, kl);
            q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&V_blk[0][0] + 64u, M_tri[i0], U[i0] + 64u, 512u, kl);
        }
        if (bt < bt_pad) {
            memset(W[bt], 0, (size_t)(bt_pad - bt) * 128u * sizeof(float));
        }
    } else
#endif
    {
        for (uint32_t i = 0u; i < bt; i++) {
            memset(W[i], 0, 128u * sizeof(float));
            memset(U[i], 0, 128u * sizeof(float));
            for (uint32_t j = 0u; j <= i; j++) {
                const float tij = T[i][j];
                const float sw  = tij * b_eg[j];
                const float su  = tij * b_vec[j];
                const float *kj = K_blk[j];
                const float *vj = h_norm + (size_t)(t0 + j) * 8192u + 4096u + (size_t)vh * 128u;
                for (uint32_t d = 0u; d < 128u; d++) {
                    W[i][d] += sw * kj[d];
                    U[i][d] += su * vj[d];
                }
            }
        }
    }

    /* Vnew = U - W @ S_prev (8-token x 64-col HVX dual-vector tiles) */
#ifdef __hexagon__
    if (use_hvx) {
        for (uint32_t i0 = 0u; i0 < bt_pad; i0 += 8u) {
            q4_hvx_gdn_gemm_8x64_f32_v81(S,       W[i0], ws_tmp[0],       128u * sizeof(float));
            q4_hvx_gdn_gemm_8x64_f32_v81(S + 64u, W[i0], ws_tmp[0] + 64u, 128u * sizeof(float));
            const uint32_t cnt = (bt - i0 > 8u) ? 8u : (bt - i0);
            for (uint32_t ii = 0u; ii < cnt; ii++) {
                q4_hvx_copy_vecs_v81(Vnew[i0 + ii], U[i0 + ii], 4u);
                q4_hvx_vec_axpy_f32_v81(Vnew[i0 + ii], ws_tmp[ii], -1.0f, 128u);
            }
        }
        if (bt < bt_pad) {
            for (uint32_t i = bt; i < bt_pad; i++) q4_hvx_copy_vecs_v81(Vnew[i], q4_dn_zero_128f, 4u);
        }
    } else
#endif
    {
        for (uint32_t i = 0u; i < bt; i++) {
            for (uint32_t c = 0u; c < 128u; c++) Vnew[i][c] = U[i][c];
            for (uint32_t r = 0u; r < 128u; r++) {
                float wir = W[i][r];
                const float *sr = S + (size_t)r * 128u;
                for (uint32_t c = 0u; c < 128u; c++) Vnew[i][c] -= wir * sr[c];
            }
        }
    }

    /* O = ((diag(exp(G)) @ Q_blk) @ S_prev + (QK * dec_ij) @ Vnew) * rsqrt(128) */
#ifdef __hexagon__
    if (use_hvx) {
        for (uint32_t i = 0u; i < bt; i++) {
            for (uint32_t j = 0u; j <= i; j++) M_tri[i][j] = QK[i][j] * dec_ij[i][j] * scale;
            if (i + 1u < bt_pad) memset(&M_tri[i][i + 1u], 0, (size_t)(bt_pad - (i + 1u)) * sizeof(float));
        }
        if (bt < bt_pad) memset(M_tri[bt], 0, (size_t)(bt_pad - bt) * 64u * sizeof(float));
        for (uint32_t i0 = 0u; i0 < bt_pad; i0 += 8u) {
            const uint32_t cnt = (bt - i0 > 8u) ? 8u : (bt - i0);
            const uint32_t kl  = (i0 + 8u <= bt) ? (i0 + 8u) : bt;
            if (cnt == 8u) {
                float *ob = o_out + (size_t)(t0 + i0) * 4096u + (size_t)vh * 128u;
                q4_hvx_gdn_gemm_8x64_f32_v81(S,       Q_blk[i0], ob,       4096u * sizeof(float));
                q4_hvx_gdn_gemm_8x64_f32_v81(S + 64u, Q_blk[i0], ob + 64u, 4096u * sizeof(float));
                for (uint32_t ii = 0u; ii < 8u; ii++) {
                    q4_hvx_vec_scale_f32_v81(ob + (size_t)ii * 4096u, exp_g[i0 + ii] * scale, 128u);
                }
                q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&Vnew[0][0],       M_tri[i0], ob,       4096u * sizeof(float), kl | 0x80000000u);
                q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&Vnew[0][0] + 64u, M_tri[i0], ob + 64u, 4096u * sizeof(float), kl | 0x80000000u);
            } else {
                q4_hvx_gdn_gemm_8x64_f32_v81(S,       Q_blk[i0], ws_tmp[0],       128u * sizeof(float));
                q4_hvx_gdn_gemm_8x64_f32_v81(S + 64u, Q_blk[i0], ws_tmp[0] + 64u, 128u * sizeof(float));
                for (uint32_t ii = 0u; ii < cnt; ii++) {
                    q4_hvx_vec_scale_f32_v81(ws_tmp[ii], exp_g[i0 + ii] * scale, 128u);
                }
                q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&Vnew[0][0],       M_tri[i0], ws_tmp[0],       512u, kl | 0x80000000u);
                q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&Vnew[0][0] + 64u, M_tri[i0], ws_tmp[0] + 64u, 512u, kl | 0x80000000u);
                for (uint32_t ii = 0u; ii < cnt; ii++) {
                    q4_hvx_copy_vecs_v81(o_out + (size_t)(t0 + i0 + ii) * 4096u + (size_t)vh * 128u,
                                         ws_tmp[ii], 4u);
                }
            }
        }
    } else
#endif
    {
        for (uint32_t i = 0u; i < bt; i++) {
            const float *qi = Q_blk[i];
            float *oi = o_out + (size_t)(t0 + i) * 4096u + (size_t)vh * 128u;
            const float egi = exp_g[i];
            for (uint32_t c = 0u; c < 128u; c++) oi[c] = 0.0f;
            for (uint32_t r = 0u; r < 128u; r++) {
                float qsc = egi * qi[r];
                const float *sr = S + (size_t)r * 128u;
                for (uint32_t c = 0u; c < 128u; c++) oi[c] += qsc * sr[c];
            }
            for (uint32_t j = 0u; j <= i; j++) {
                float w = QK[i][j] * dec_ij[i][j];
                for (uint32_t c = 0u; c < 128u; c++) oi[c] += w * Vnew[j][c];
            }
            for (uint32_t c = 0u; c < 128u; c++) oi[c] *= scale;
        }
    }

    /* S_next = exp(G[bt-1]) * S_prev + (diag(dec_ij[bt-1, :]) @ K_blk)^T @ Vnew */
    const float decay_end = exp_g[bt - 1u];
#ifdef __hexagon__
    if (use_hvx) {
        for (uint32_t j = 0u; j < bt; j++) {
            q4_hvx_vec_scale_f32_v81(Vnew[j], dec_ij[bt - 1u][j], 128u);
        }
        if (bt < bt_pad) {
            for (uint32_t i = bt; i < bt_pad; i++) q4_hvx_copy_vecs_v81(Vnew[i], q4_dn_zero_128f, 4u);
        }
        for (uint32_t j0 = 0u; j0 < bt_pad; j0 += 8u) {
            const float dec = (j0 == 0u) ? decay_end : 1.0f;
            q4_hvx_gdn_rank8_update_f32_v81(S,       K_blk[j0], Vnew[j0],       dec);
            q4_hvx_gdn_rank8_update_f32_v81(S + 64u, K_blk[j0], Vnew[j0] + 64u, dec);
        }
    } else
#endif
    {
        for (size_t idx = 0; idx < 128u * 128u; idx++) S[idx] *= decay_end;
        for (uint32_t j = 0u; j < bt; j++) {
            const float wj = dec_ij[bt - 1u][j];
            const float *kj = K_blk[j];
            for (uint32_t r = 0u; r < 128u; r++) {
                float kr = wj * kj[r];
                float *sr = S + (size_t)r * 128u;
                for (uint32_t c = 0u; c < 128u; c++) sr[c] += kr * Vnew[j][c];
            }
        }
    }
}

static void dn_head_wy_pair_chunk_f32(float *S0, float *S1, const float *h_norm,
                                      const float *gate_log, const float *beta,
                                      uint32_t t0, uint32_t bt, uint32_t qh,
                                      uint32_t vh0, uint32_t vh1,
                                      float *o_out, float *wy_scalar, float *wy_hvx, int use_ref) {
    float (*KK)[64]     = (float (*)[64])(wy_scalar +  4096u);
    float (*QK)[64]     = (float (*)[64])(wy_scalar +  6144u);
    float (*Q_blk)[128] = (float (*)[128])(wy_scalar + 16384u);
    float (*K_blk)[128] = (float (*)[128])(wy_scalar + 20480u);
    const uint32_t bt_pad = (bt + 7u) & ~7u;
    int use_hvx_qk = 0;
#ifdef __hexagon__
    use_hvx_qk = (!use_ref && ((((uintptr_t)wy_scalar | (uintptr_t)wy_hvx) & 127u) == 0u));
#else
    (void)use_ref;
    (void)use_hvx_qk;
#endif

    for (uint32_t i = 0u; i < bt; i++) {
        const float *ht = h_norm + (size_t)(t0 + i) * 8192u;
        memcpy(Q_blk[i], ht + (size_t)qh * 128u,         128u * sizeof(float));
        memcpy(K_blk[i], ht + 2048u + (size_t)qh * 128u, 128u * sizeof(float));
    }
    if (bt < bt_pad) {
        const size_t pad_b = (size_t)(bt_pad - bt) * 128u * sizeof(float);
        memset(Q_blk[bt], 0, pad_b);
        memset(K_blk[bt], 0, pad_b);
    }

    /* Share KK and QK Gram triangles across both value heads vh0 and vh1! */
    for (uint32_t i = 0u; i < bt; i++) {
        const float *qi = Q_blk[i];
        const float *ki = K_blk[i];
        for (uint32_t j = 0u; j <= i; j++) {
            const float *kj = K_blk[j];
            float dqk = 0.0f, dkk = 0.0f;
#ifdef __hexagon__
            if (use_hvx_qk) {
                dqk = q4_hvx_dot_f32_f32_v81(qi, kj, 128u);
                if (j < i) dkk = q4_hvx_dot_f32_f32_v81(ki, kj, 128u);
            } else
#endif
            {
                for (uint32_t r = 0u; r < 128u; r++) dqk += qi[r] * kj[r];
                if (j < i) {
                    for (uint32_t r = 0u; r < 128u; r++) dkk += ki[r] * kj[r];
                }
            }
            QK[i][j] = dqk;
            if (j < i) KK[i][j] = dkk;
        }
    }

    int use_hvx0 = 0, use_hvx1 = 0;
#ifdef __hexagon__
    if (use_hvx_qk && ((((uintptr_t)h_norm | (uintptr_t)o_out) & 127u) == 0u)) {
        use_hvx0 = (((uintptr_t)S0 & 127u) == 0u);
        use_hvx1 = (((uintptr_t)S1 & 127u) == 0u);
    }
#endif
    dn_head_wy_from_qk_f32(S0, (const float (*)[128])Q_blk, (const float (*)[128])K_blk,
                           (const float (*)[64])KK, (const float (*)[64])QK,
                           h_norm, gate_log, beta, t0, bt, bt_pad, vh0, o_out,
                           wy_scalar, wy_hvx, use_hvx0);
    dn_head_wy_from_qk_f32(S1, (const float (*)[128])Q_blk, (const float (*)[128])K_blk,
                           (const float (*)[64])KK, (const float (*)[64])QK,
                           h_norm, gate_log, beta, t0, bt, bt_pad, vh1, o_out,
                           wy_scalar, wy_hvx, use_hvx1);
}

static void dn_rec_worker(void *arg, uint32_t wid, uint32_t nw) {
    const dn_rec_job_t *j = (const dn_rec_job_t *)arg;
    const q4_state_desc_t *st = j->ctx->state;
    const int in_place = (!j->nomut && !j->s_override && st->gdn_state_dtype == 0u);

    if (j->use_wy && j->wy_pool && j->wy_hvx_pool && j->batch_k >= 16u) {
        const uint32_t ppw = (16u + nw - 1u) / nw;
        const uint32_t p0  = wid * ppw;
        if (p0 >= 16u) return;
        const uint32_t p1  = (p0 + ppw < 16u) ? (p0 + ppw) : 16u;
        float *wy_s = j->wy_pool     + (size_t)wid * Q4_DN_WY_SCALAR_FLOATS;
        float *wy_v = j->wy_hvx_pool + (size_t)wid * Q4_DN_WY_HVX_FLOATS;
        float *s_base = j->s_override
                      ? j->s_override
                      : ((float *)(uintptr_t)st->gdn_s_vaddr
                         + (size_t)j->gslot * Q4_GDN_HEADS_V * (128u * 128u));
        const size_t h_el = 128u * 128u;
        for (uint32_t p = p0; p < p1; p++) {
            const uint32_t qh  = p;
            const uint32_t vh0 = j->grouped ? (p << 1)        : p;
            const uint32_t vh1 = j->grouped ? ((p << 1) + 1u) : (p + 16u);
            float *S0 = NULL;
            float *S1 = NULL;
            int used_vtcm = 0;
#ifdef __hexagon__
            if (!j->use_ref && (j->s_override != NULL || st->gdn_state_dtype == 0u) && j->s_vtcm_pool &&
                (((uintptr_t)(s_base + (size_t)vh0 * h_el) |
                  (uintptr_t)(s_base + (size_t)vh1 * h_el)) & 127u) == 0u) {
                S0 = j->s_vtcm_pool + (size_t)wid * 2u * h_el;
                S1 = S0 + h_el;
                q4_hvx_copy_64k_v81(S0, s_base + (size_t)vh0 * h_el);
                q4_hvx_copy_64k_v81(S1, s_base + (size_t)vh1 * h_el);
                used_vtcm = 1;
            } else
#endif
            if (in_place) {
                S0 = s_base + (size_t)vh0 * h_el;
                S1 = s_base + (size_t)vh1 * h_el;
            } else {
                S0 = j->s_tmp_pool + (size_t)wid * 2u * h_el;
                S1 = S0 + h_el;
                if (j->s_override) {
                    memcpy(S0, s_base + (size_t)vh0 * h_el, h_el * sizeof(float));
                    memcpy(S1, s_base + (size_t)vh1 * h_el, h_el * sizeof(float));
                } else {
                    dn_load_head_s(st, j->gslot, vh0, S0);
                    dn_load_head_s(st, j->gslot, vh1, S1);
                }
            }
            /* Arm 23b + Wave-8 P1: Lock-free 8T HVX BT=32 WY (vtcm->gdn.wy_scratch + persistent DDR!). */
            for (uint32_t t0 = 0u; t0 < j->batch_k; t0 += 32u) {
                uint32_t bt = (j->batch_k - t0 > 32u) ? 32u : (j->batch_k - t0);
                dn_head_wy_pair_chunk_f32(S0, S1, j->h_norm, j->gate_log, j->beta,
                                          t0, bt, qh, vh0, vh1, j->o_out, wy_s, wy_v, j->use_ref);
            }
#ifdef __hexagon__
            if (used_vtcm) {
                if (!j->nomut) {
                    q4_hvx_copy_64k_v81(s_base + (size_t)vh0 * h_el, S0);
                    q4_hvx_copy_64k_v81(s_base + (size_t)vh1 * h_el, S1);
                }
                continue;
            }
#endif
            (void)used_vtcm;
            if (!in_place && !j->nomut) {
                dn_store_head_s(st, j->gslot, vh0, S0);
                dn_store_head_s(st, j->gslot, vh1, S1);
            }
        }
        return;
    }

    const uint32_t per = (Q4_GDN_HEADS_V + nw - 1u) / nw;
    const uint32_t h0 = wid * per;
    if (h0 >= Q4_GDN_HEADS_V) return;
    const uint32_t h1 = (h0 + per < Q4_GDN_HEADS_V) ? (h0 + per) : Q4_GDN_HEADS_V;
    const size_t s_stride_w = (j->tree != NULL) ? (3u * 128u * 128u) : (128u * 128u);
    float *s_local = j->s_tmp_pool ? (j->s_tmp_pool + (size_t)wid * s_stride_w) : NULL;

    for (uint32_t vh = h0; vh < h1; vh++) {
        uint32_t qh = j->grouped ? (vh >> 1) : (vh & 15u);
        float *S = NULL;
        if (in_place) {
            S = (float *)(uintptr_t)st->gdn_s_vaddr
                + ((size_t)j->gslot * Q4_GDN_HEADS_V + vh) * (128u * 128u);
#ifdef __hexagon__
            if (!j->use_ref && vh + 1u < h1) {
                q4_dma_l2fetch_1d(S + 128u * 128u, 65536u);
            }
#endif
        } else {
            S = s_local;
            if (j->s_override) {
                memcpy(S, j->s_override + (size_t)vh * (128u * 128u), 128u * 128u * sizeof(float));
            } else {
                dn_load_head_s(st, j->gslot, vh, S);
            }
        }

        if (j->tree != NULL) {
            dn_head_step_tree_f32(S, s_local + 128u * 128u, s_local + 2u * 128u * 128u, j->tree,
                                  j->h_norm, 8192u, qh * 128u, 2048u + qh * 128u, 4096u + vh * 128u,
                                  j->g_exp, 32u, vh, j->beta, 32u, vh,
                                  j->o_out, 4096u, vh * 128u, j->use_ref);
        } else {
            dn_head_step_seq_f32(S, j->batch_k,
                                 j->h_norm, 8192u, qh * 128u, 2048u + qh * 128u, 4096u + vh * 128u,
                                 j->g_exp, 32u, vh, j->beta, 32u, vh,
                                 j->o_out, 4096u, vh * 128u, j->use_ref);
        }

        if (!in_place && !j->nomut) {
            dn_store_head_s(st, j->gslot, vh, S);
        }
    }
}

#ifdef __hexagon__
/* 8-thread parallel VTCM wave worker (8 heads = 512 KiB resident in vtcm->gdn.s_tile!). */
typedef struct {
    float       *s_wave_vtcm; /* [8, 128, 128] 128B-aligned VTCM slot (512 KiB) */
    uint32_t     h_base;      /* 0, 8, 16, or 24 */
    uint32_t     batch_k;
    const float *h_norm;
    const float *g_exp;
    const float *beta;
    float       *o_out;
    int          grouped;
} dn_wave_job_t;

static void dn_rec_wave_worker(void *arg, uint32_t wid, uint32_t nw) {
    const dn_wave_job_t *j = (const dn_wave_job_t *)arg;
    for (uint32_t hi = wid; hi < 8u; hi += nw) {
        const uint32_t vh = j->h_base + hi;
        const uint32_t qh = j->grouped ? (vh >> 1) : (vh & 15u);
        float *S = j->s_wave_vtcm + (size_t)hi * (128u * 128u);
        dn_head_step_seq_f32(S, j->batch_k,
                             j->h_norm, 8192u, qh * 128u, 2048u + qh * 128u, 4096u + vh * 128u,
                             j->g_exp, 32u, vh, j->beta, 32u, vh,
                             j->o_out, 4096u, vh * 128u, 0);
    }
}

/* Arm 9: Persistent single-dispatch 4-wave dmlink GDN recurrence ring (saves 90 8T barriers/tok!). */
typedef struct __attribute__((aligned(64))) {
    q4_dma_ctx_t           *dma;
    uint8_t                *vslot[3];
    uint8_t                *fork_slot[2]; /* Wave-14C-2: vtcm->gdn.s_tile + [2*wb, 3*wb] when tree!=NULL */
    uint8_t                *layer_s_ptr;
    uint32_t                wave_bytes;
    uint32_t                batch_k;
    const float            *h_norm;
    const float            *g_exp;
    const float            *beta;
    float                  *o_out;
    const q4_tree_verify_t *tree;
    int                     grouped;
    int                     nomut;
    int                     defer_wb3;
    int                     wb3_inflight;
    uint64_t                dma_wait_cyc;
    uint32_t                go_seq   __attribute__((aligned(64)));
    uint32_t                done_cnt __attribute__((aligned(64)));
} dn_wave_pipe_t;

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 81)
#define Q4_DN_WAVE_HEADS   6u /* v79 (6 HVX): 6-head waves -> 6 passes/layer instead of 8! */
#define Q4_DN_N_WAVES      6u
#define Q4_DN_COMMIT_HEADS 6u /* 960 / 6 = 160 exact zero-tail 384 KiB waves! */
#else
#define Q4_DN_WAVE_HEADS   8u /* v81 (8 HVX): 8-head waves -> 4 exact 512 KiB waves! */
#define Q4_DN_N_WAVES      4u
#define Q4_DN_COMMIT_HEADS 8u /* 960 / 8 = 120 exact 512 KiB waves! */
#endif

static inline uint32_t dn_wave_heads(uint32_t w) {
    const uint32_t h0 = w * Q4_DN_WAVE_HEADS;
    return (h0 + Q4_DN_WAVE_HEADS <= Q4_GDN_HEADS_V) ? Q4_DN_WAVE_HEADS : (Q4_GDN_HEADS_V - h0);
}

static void dn_rec_wave_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    dn_wave_pipe_t *p = (dn_wave_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t wb = p->wave_bytes;
    const uint32_t head_b = 128u * 128u * (uint32_t)sizeof(float);
    (void)dn_rec_wave_worker;

    const int is_tree = (p->tree != NULL);
    for (uint32_t w = 0u; w < Q4_DN_N_WAVES; w++) {
        const uint32_t seq = w + 1u;
        const uint32_t cur_slot = is_tree ? (w & 1u) : (w % 3u);
        const uint32_t nxt_slot = is_tree ? ((w + 1u) & 1u) : ((w + 1u) % 3u);
        if (wid == 0u) {
            uint64_t dw0 = q4_read_pcycles();
            (void)q4_dma_wait_all(p->dma);
            p->dma_wait_cyc += q4_read_pcycles() - dw0;

            const int do_wr = (w > 0u && !p->nomut && !is_tree);
            const int do_rd = (w + 1u < Q4_DN_N_WAVES);
            const uint32_t wr_b = do_wr ? (dn_wave_heads(w - 1u) * head_b) : 0u;
            const uint32_t rd_b = do_rd ? (dn_wave_heads(w + 1u) * head_b) : 0u;
            if (do_wr && do_rd) {
                (void)q4_dma_copy_async_1d(p->dma, 0u,
                                           p->layer_s_ptr + (size_t)(w - 1u) * wb,
                                           p->vslot[(w - 1u) % 3u], wr_b, 1);
                (void)q4_dma_link_1d(p->dma, 0u, 1u,
                                     p->vslot[nxt_slot],
                                     p->layer_s_ptr + (size_t)(w + 1u) * wb,
                                     rd_b, 1);
            } else if (do_wr) {
                (void)q4_dma_copy_async_1d(p->dma, 0u,
                                           p->layer_s_ptr + (size_t)(w - 1u) * wb,
                                           p->vslot[(w - 1u) % 3u], wr_b, 1);
            } else if (do_rd) {
                (void)q4_dma_copy_async_1d(p->dma, 1u,
                                           p->vslot[nxt_slot],
                                           p->layer_s_ptr + (size_t)(w + 1u) * wb,
                                           rd_b, 1);
            }
            if (n_other > 0u) {
                __atomic_store_n(&p->go_seq, seq, __ATOMIC_RELEASE);
            }
        } else {
            while (__atomic_load_n(&p->go_seq, __ATOMIC_ACQUIRE) < seq) {
                __asm__ volatile("pause(#4)" ::: "memory");
            }
        }

        float *s_wave = (float *)p->vslot[cur_slot];
        const uint32_t h_base = w * Q4_DN_WAVE_HEADS;
        const uint32_t h_cnt  = dn_wave_heads(w);
        for (uint32_t hi = wid; hi < h_cnt; hi += nw) {
            const uint32_t vh = h_base + hi;
            const uint32_t qh = p->grouped ? (vh >> 1) : (vh & 15u);
            float *S = s_wave + (size_t)hi * (128u * 128u);
            if (is_tree) {
                float *fs0 = (float *)p->fork_slot[0] + (size_t)hi * (128u * 128u);
                float *fs1 = (float *)p->fork_slot[1] + (size_t)hi * (128u * 128u);
                dn_head_step_tree_f32(S, fs0, fs1, p->tree,
                                      p->h_norm, 8192u, qh * 128u, 2048u + qh * 128u, 4096u + vh * 128u,
                                      p->g_exp, 32u, vh, p->beta, 32u, vh,
                                      p->o_out, 4096u, vh * 128u, 0);
            } else {
                dn_head_step_seq_f32(S, p->batch_k,
                                     p->h_norm, 8192u, qh * 128u, 2048u + qh * 128u, 4096u + vh * 128u,
                                     p->g_exp, 32u, vh, p->beta, 32u, vh,
                                     p->o_out, 4096u, vh * 128u, 0);
            }
        }

        if (n_other > 0u) {
            if (wid == 0u) {
                const uint32_t need = seq * n_other;
                while (__atomic_load_n(&p->done_cnt, __ATOMIC_ACQUIRE) < need) {
                    __asm__ volatile("pause(#4)" ::: "memory");
                }
            } else {
                (void)__atomic_fetch_add(&p->done_cnt, 1u, __ATOMIC_RELEASE);
            }
        }
    }

    if (wid == 0u && !p->nomut) {
        uint64_t dw0 = q4_read_pcycles();
        (void)q4_dma_wait_all(p->dma);
        const uint32_t last_w = Q4_DN_N_WAVES - 1u;
        int wrc = q4_dma_copy_async_1d(p->dma, 0u,
                                       p->layer_s_ptr + (size_t)last_w * wb,
                                       p->vslot[last_w % 3u],
                                       dn_wave_heads(last_w) * head_b, 1);
        if (wrc == Q4_OK && p->defer_wb3) {
            /* Arm 21b (§3.1): Leave final S-wave WB in flight across gnorm+sigglu+quant! */
            p->wb3_inflight = 1;
        } else {
            (void)q4_dma_wait_all(p->dma);
        }
        p->dma_wait_cyc += q4_read_pcycles() - dw0;
    }
}

/* Arm 9: Fused single-dispatch w_beta + w_alp projection (64 x 2048 F16/BF16, saves 30 barriers/tok!). */
typedef struct {
    const uint16_t *wb;
    const uint16_t *wa;
    const float    *x_in;
    float          *ba_out;
    uint32_t        batch_k;
    uint16_t        qt_b;
    uint16_t        qt_a;
    float           inv_sh_b;
    float           inv_sh_a;
} dn_ba_f16_job_t;

static void dn_ba_f16_worker(void *arg, uint32_t wid, uint32_t nw) {
    const dn_ba_f16_job_t *j = (const dn_ba_f16_job_t *)arg;
    const uint32_t rpw = (64u + nw - 1u) / nw;
    const uint32_t r0  = wid * rpw;
    if (r0 >= 64u) return;
    const uint32_t r1  = (r0 + rpw < 64u) ? (r0 + rpw) : 64u;
    for (uint32_t r = r0; r < r1; r++) {
        const int is_a = (r >= 32u);
        const uint32_t lr = is_a ? (r - 32u) : r;
        const uint16_t *wr = (is_a ? j->wa : j->wb) + (size_t)lr * 2048u;
        const uint16_t qt  = is_a ? j->qt_a : j->qt_b;
        const float    ish = is_a ? j->inv_sh_a : j->inv_sh_b;
        for (uint32_t t = 0u; t < j->batch_k; t++) {
            const float *xt = j->x_in + (size_t)t * 2048u;
            float d = (qt == Q4_QT_F16) ? q4_hvx_dot_f16_f32_v81(wr, xt, 2048u)
                                        : q4_hvx_dot_bf16_f32_v81(wr, xt, 2048u);
            j->ba_out[(size_t)t * 64u + r] = d * ish;
        }
    }
}

/* =========================================================================
 * Arm 23a: Chunkwise WY Gated DeltaNet (C=64, overflow-safe G[t]<=0, strictly-FP32 S)
 * mapped onto Hexagon v81 Deep-HMX FP16 inside vtcm->gdn.hmx_crotons (768 <= 784 KiB)!
 *   - 0 scalar f32<->f16 loops (pure HVX per-row/per-col quant + non-FTZ Sterbenz epi!)
 *   - 0 scalar K^T transpose (pure HVX 4-stage 16x32 vshuff -> HMX crotons!)
 *   - 0 l2fetch (NG-HW-08 clean), 0 -mhvx-ieee-fp (NG-ISA-01 clean)
 *   - Pure-HMX Thread 9 callback dn_wy_hmx64_cb (qurt_hvx=0, hvx_vec=0!) overlapped
 *     with 8 HVX workers packing KT_crot (Stage 1) and computing O += P@Vnew (Stage 2)!
 * ========================================================================= */

typedef struct {
    const uint8_t  *q_crot;     /* [4][16 KiB] (64 KiB) */
    const uint8_t  *kt_crot;    /* [4][16 KiB] (64 KiB) */
    const uint8_t  *s_crot;     /* [8][32 KiB] (256 KiB) */
    const uint8_t  *wv_crot;    /* [8][16 KiB] (128 KiB): W in stage 1, Vnew in stage 2 */
    uint8_t        *out_crot;   /* [8][32 KiB] (256 KiB): WS+QS in stage 1, dS in stage 2 */
    const uint32_t *bias_id;
    uint32_t        stage;      /* 1 = W@S + Q@S; 2 = K^T @ Vnew_sc */
    uint32_t        n_m32;      /* 1 (bt<=32) or 2 (bt=33..64) */
    uint32_t        k_dS;       /* 32 (bt<=32) or 64 (bt=33..64) */
    uint8_t         head_s_nz[8];
    uint8_t         head_w_nz[8];
    uint8_t         head_v_nz[8];
    int             use_nop;
} dn_wy_hmx64_cb_arg_t;

/* Pure-HMX callback on dedicated hardware Thread 9: ZERO HVX locks, ZERO HVX vector ops! */
static __attribute__((noinline)) void dn_wy_hmx64_cb(void *arg) {
    const dn_wy_hmx64_cb_arg_t *a = (const dn_wy_hmx64_cb_arg_t *)arg;
    if (a->stage == 1u) {
        for (uint32_t hi = 0u; hi < 8u; hi++) {
            if (!a->head_s_nz[hi]) continue;
            const uint32_t pi = hi >> 1;
            const uint8_t *sc = a->s_crot + (size_t)hi * 32768u;
            const uint8_t *wc = a->wv_crot + (size_t)hi * 16384u;
            const uint8_t *qc = a->q_crot  + (size_t)pi * 16384u;
            uint8_t *out_ws   = a->out_crot + (size_t)hi * 32768u;
            uint8_t *out_qs   = out_ws + 16384u;
            if (a->head_w_nz[hi]) {
                for (uint32_t mi = 0u; mi < a->n_m32; mi++) {
                    const uint8_t *ap = wc + (size_t)mi * 8192u;
                    for (uint32_t ci = 0u; ci < 4u; ci++) {
                        uint8_t *op = out_ws + (size_t)(mi * 4u + ci) * 2048u;
                        if (a->use_nop) q4_hmx_gemm_32xK_hf_nop_v81(ap, sc + (size_t)ci * 8192u, op, a->bias_id, 128u);
                        else            q4_hmx_gemm_32xK_hf_v81(ap, sc + (size_t)ci * 8192u, op, a->bias_id, 128u);
                    }
                }
            }
            for (uint32_t mi = 0u; mi < a->n_m32; mi++) {
                const uint8_t *ap = qc + (size_t)mi * 8192u;
                for (uint32_t ci = 0u; ci < 4u; ci++) {
                    uint8_t *op = out_qs + (size_t)(mi * 4u + ci) * 2048u;
                    if (a->use_nop) q4_hmx_gemm_32xK_hf_nop_v81(ap, sc + (size_t)ci * 8192u, op, a->bias_id, 128u);
                    else            q4_hmx_gemm_32xK_hf_v81(ap, sc + (size_t)ci * 8192u, op, a->bias_id, 128u);
                }
            }
        }
    } else {
        const uint32_t kd = a->k_dS;
        const size_t vn_col_stride = (size_t)kd * 64u;
        for (uint32_t hi = 0u; hi < 8u; hi++) {
            if (!a->head_v_nz[hi]) continue;
            const uint32_t pi = hi >> 1;
            const uint8_t *kt = a->kt_crot + (size_t)pi * 16384u;
            const uint8_t *vn = a->wv_crot + (size_t)hi * 16384u;
            uint8_t *out_ds   = a->out_crot + (size_t)hi * 32768u;
            for (uint32_t rb = 0u; rb < 4u; rb++) {
                const uint8_t *ap = kt + (size_t)rb * 4096u;
                for (uint32_t ci = 0u; ci < 4u; ci++) {
                    uint8_t *op = out_ds + (size_t)(rb * 4u + ci) * 2048u;
                    if (a->use_nop) q4_hmx_gemm_32xK_hf_nop_v81(ap, vn + (size_t)ci * vn_col_stride, op, a->bias_id, kd);
                    else            q4_hmx_gemm_32xK_hf_v81(ap, vn + (size_t)ci * vn_col_stride, op, a->bias_id, kd);
                }
            }
        }
    }
}

/* 128B-aligned DDR workspace for 1 wave = 4 Q/K pairs + 8 V heads (allocated once per call). */
typedef struct __attribute__((aligned(128))) {
    float    Q_blk[64][128];
    float    K_blk[64][128];
    float    KK[64][64];
    float    QK[64][64];
    uint16_t qk_f16[64 * 128];  /* reused: Q_f16 in prep, K_f16 in KT pack */
    uint8_t  kt_tmp[2048];
    float    sc_q[64];
    float    sc_kt[128];
} dn_wy64_pair_ws_t;

typedef struct __attribute__((aligned(128))) {
    float    A[64][64];
    float    T[64][64];
    float    dec_ij[64][64];
    float    M_tri[64][64];     /* T_w, T_u, then P = QK*dec*scale */
    float    U[64][128];
    float    Vnew[64][128];
    float    W_or_V[64][128];   /* V_blk during U, W during prep, Vnew_sc during stage 2 */
    float    tmp_o[8][128];     /* tail pad scratch for bt%8!=0 (keeps dn_wy64_out_head frame < 256 B) */
    uint16_t f16_buf[128 * 128];/* 32 KiB: S_f16 -> [WS_f16, QS_f16] -> Vn_f16 -> dS_f16 */
    float    sc_s[128];
    float    sc_v[128];
    float    sc_w[64];
    float    row_sc_o[64];      /* exp(G[i]) * scale * sc_q[i] */
    float    G[64];
    float    b_vec[64];
    float    exp_g[64];
    float    inv_exp_g[64];
    float    b_eg[64];
    float    decay_end;
} dn_wy64_head_ws_t;

typedef struct __attribute__((aligned(128))) {
    dn_wy64_pair_ws_t pair[4];
    dn_wy64_head_ws_t head[8];
} dn_wy64_wave_ws_t;

typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t   *ctx;
    float             *layer_s_f32;
    const float       *h_norm;
    const float       *gate_log;
    const float       *beta;
    float             *o_out;
    dn_wy64_wave_ws_t *ws;
    uint8_t           *hmx_vtcm;   /* vtcm->gdn.hmx_crotons (784 KiB, 2048B aligned) */
    const uint32_t    *bias_id;
    uint32_t           batch_k;
    int                grouped;
    int                use_nop;
    int                hmx_err;
    dn_wy_hmx64_cb_arg_t cb_arg;
    q4_submk_barrier_t   bar;
} dn_wy_hmx64_job_t;

static __attribute__((noinline)) void dn_wy64_prep_pair(dn_wy_hmx64_job_t *p, uint32_t pi,
                                                        uint32_t qh, uint32_t t0,
                                                        uint32_t bt, uint32_t bt_pad,
                                                        uint32_t n_m32) {
    dn_wy64_pair_ws_t *pw = &p->ws->pair[pi];
    for (uint32_t i = 0u; i < bt; i++) {
        const float *ht = p->h_norm + (size_t)(t0 + i) * 8192u;
        memcpy(pw->Q_blk[i], ht + (size_t)qh * 128u,         128u * sizeof(float));
        memcpy(pw->K_blk[i], ht + 2048u + (size_t)qh * 128u, 128u * sizeof(float));
    }
    const uint32_t q_pad = n_m32 * 32u;
    if (bt < q_pad) {
        const size_t pb = (size_t)(q_pad - bt) * 128u * sizeof(float);
        memset(pw->Q_blk[bt], 0, pb);
        memset(pw->K_blk[bt], 0, pb);
    }
    (void)bt_pad;
    for (uint32_t i = 0u; i < bt; i++) {
        const float *qi = pw->Q_blk[i];
        const float *ki = pw->K_blk[i];
        for (uint32_t j = 0u; j <= i; j++) {
            const float *kj = pw->K_blk[j];
            pw->QK[i][j] = q4_hvx_dot_f32_f32_v81(qi, kj, 128u);
            if (j < i) pw->KK[i][j] = q4_hvx_dot_f32_f32_v81(ki, kj, 128u);
        }
    }
    /* Quantize Q_blk [q_pad x 128] -> Q_f16 + per-row sc_q and pack Q_crot in VTCM! */
    q4_hvx_f32_to_f16_perrow_128_v81(&pw->Q_blk[0][0], pw->qk_f16, pw->sc_q, q_pad);
    uint8_t *q_crot = p->hmx_vtcm + (size_t)pi * 16384u;
    for (uint32_t mi = 0u; mi < n_m32; mi++) {
        q4_hmx_pack_row_32xK_hf_v81(pw->qk_f16 + (size_t)mi * 32u * 128u,
                                    q_crot + (size_t)mi * 8192u, 128u);
    }
}

static __attribute__((noinline)) void dn_wy64_pack_kt_pair(dn_wy_hmx64_job_t *p, uint32_t pi,
                                                           uint32_t n_m32) {
    dn_wy64_pair_ws_t *pw = &p->ws->pair[pi];
    const uint32_t k_pad = n_m32 * 32u;
    /* Per-column scale of K_blk [k_pad x 128] == exact per-row scale of K^T [128 x k_pad]! */
    q4_hvx_f32_to_f16_percol_128_v81(&pw->K_blk[0][0], pw->qk_f16, pw->sc_kt, k_pad);
    uint8_t *kt_crot = p->hmx_vtcm + 65536u + (size_t)pi * 16384u;
    for (uint32_t mi = 0u; mi < n_m32; mi++) {
        const uint16_t *ks = pw->qk_f16 + (size_t)mi * 32u * 128u;
        const size_t koff = (size_t)mi * 2048u;
        q4_hvx_pack_kt_32x64_crot_v81(ks,       256u, kt_crot +    0u + koff, kt_crot +  4096u + koff, pw->kt_tmp);
        q4_hvx_pack_kt_32x64_crot_v81(ks + 64u, 256u, kt_crot + 8192u + koff, kt_crot + 12288u + koff, pw->kt_tmp);
    }
}

static __attribute__((noinline)) void dn_wy64_prep_head(dn_wy_hmx64_job_t *p, uint32_t hi,
                                                        uint32_t vh, uint32_t t0,
                                                        uint32_t bt, uint32_t bt_pad,
                                                        uint32_t n_m32) {
    const uint32_t pi = hi >> 1;
    const dn_wy64_pair_ws_t *pw = &p->ws->pair[pi];
    dn_wy64_head_ws_t *hw = &p->ws->head[hi];
    const float *S = p->layer_s_f32 + (size_t)vh * (128u * 128u);

    double G64[64];
    double gsum = 0.0, g_min = 0.0, g_max = 0.0;
    for (uint32_t i = 0u; i < bt; i++) {
        gsum += (double)p->gate_log[(size_t)(t0 + i) * 32u + vh];
        G64[i]       = gsum;
        hw->G[i]     = (float)gsum;
        hw->b_vec[i] = p->beta[(size_t)(t0 + i) * 32u + vh];
        if (i == 0u || gsum < g_min) g_min = gsum;
        if (i == 0u || gsum > g_max) g_max = gsum;
    }
    const int fast_exp = (g_min > -80.0 && g_max < 80.0 && (g_max - g_min) < 80.0);
    for (uint32_t i = 0u; i < bt; i++) {
        float eg = expf(hw->G[i]);
        hw->exp_g[i] = eg;
        hw->b_eg[i]  = hw->b_vec[i] * eg;
        if (fast_exp) hw->inv_exp_g[i] = expf(-hw->G[i]);
    }
    hw->decay_end = hw->exp_g[bt - 1u];

    for (uint32_t i = 0u; i < bt; i++) {
        const float egi = hw->exp_g[i];
        const float bi  = hw->b_vec[i];
        for (uint32_t j = 0u; j < i; j++) {
            float dec = fast_exp ? (egi * hw->inv_exp_g[j]) : expf((float)(G64[i] - G64[j]));
            hw->dec_ij[i][j] = dec;
            hw->A[i][j]      = bi * dec * pw->KK[i][j];
        }
        hw->dec_ij[i][i] = 1.0f;
        for (uint32_t j = i; j < bt; j++) hw->A[i][j] = 0.0f;
    }
    q4_gdn_wy_inv_factored8_64_f32(&hw->A[0][0], &hw->T[0][0], bt);

    /* U = T_u @ V_blk (exact FP32 HVX tri64!) */
    for (uint32_t i = 0u; i < bt; i++) {
        memcpy(hw->W_or_V[i], p->h_norm + (size_t)(t0 + i) * 8192u + 4096u + (size_t)vh * 128u,
               128u * sizeof(float));
        for (uint32_t j = 0u; j <= i; j++) hw->M_tri[i][j] = hw->T[i][j] * hw->b_vec[j];
        if (i + 1u < bt_pad) memset(&hw->M_tri[i][i + 1u], 0, (size_t)(bt_pad - (i + 1u)) * sizeof(float));
    }
    if (bt < bt_pad) {
        memset(hw->M_tri[bt],  0, (size_t)(bt_pad - bt) *  64u * sizeof(float));
        memset(hw->W_or_V[bt], 0, (size_t)(bt_pad - bt) * 128u * sizeof(float));
    }
    for (uint32_t i0 = 0u; i0 < bt_pad; i0 += 8u) {
        const uint32_t kl = (i0 + 8u <= bt) ? (i0 + 8u) : bt;
        q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&hw->W_or_V[0][0],       hw->M_tri[i0], hw->U[i0],       512u, kl);
        q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&hw->W_or_V[0][0] + 64u, hw->M_tri[i0], hw->U[i0] + 64u, 512u, kl);
    }

    /* Per-column quantize S [128x128] -> S_f16 + sc_s[128] */
    q4_hvx_f32_to_f16_percol_128_v81(S, hw->f16_buf, hw->sc_s, 128u);
    int s_nz = 0;
    for (uint32_t c = 0u; c < 128u; c++) {
        if (hw->sc_s[c] > 0.0f) { s_nz = 1; break; }
    }
    p->cb_arg.head_s_nz[hi] = (uint8_t)s_nz;
    if (!s_nz) {
        p->cb_arg.head_w_nz[hi] = 0u;
        return;
    }

    /* Pack S_crot [32 KiB] into VTCM */
    uint8_t *s_crot = p->hmx_vtcm + 131072u + (size_t)hi * 32768u;
    q4_hmx_pack_col_Kx64_hf_v81(hw->f16_buf,       s_crot,          128u, 128u);
    q4_hmx_pack_col_Kx64_hf_v81(hw->f16_buf + 64u, s_crot + 16384u, 128u, 128u);

    /* W = T_w @ K_blk (exact FP32 HVX tri64!) -> W_or_V, then per-row quant + pack W_crot */
    const uint32_t q_pad = n_m32 * 32u;
    for (uint32_t i = 0u; i < bt; i++) {
        for (uint32_t j = 0u; j <= i; j++) hw->M_tri[i][j] = hw->T[i][j] * hw->b_eg[j];
    }
    for (uint32_t i0 = 0u; i0 < bt_pad; i0 += 8u) {
        const uint32_t kl = (i0 + 8u <= bt) ? (i0 + 8u) : bt;
        q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&pw->K_blk[0][0],       hw->M_tri[i0], hw->W_or_V[i0],       512u, kl);
        q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&pw->K_blk[0][0] + 64u, hw->M_tri[i0], hw->W_or_V[i0] + 64u, 512u, kl);
    }
    if (bt < q_pad) memset(hw->W_or_V[bt], 0, (size_t)(q_pad - bt) * 128u * sizeof(float));
    q4_hvx_f32_to_f16_perrow_128_v81(&hw->W_or_V[0][0], hw->f16_buf, hw->sc_w, q_pad);
    int w_nz = 0;
    for (uint32_t i = 0u; i < bt; i++) {
        if (hw->sc_w[i] > 0.0f) { w_nz = 1; break; }
    }
    p->cb_arg.head_w_nz[hi] = (uint8_t)w_nz;
    if (w_nz) {
        uint8_t *w_crot = p->hmx_vtcm + 393216u + (size_t)hi * 16384u;
        for (uint32_t mi = 0u; mi < n_m32; mi++) {
            q4_hmx_pack_row_32xK_hf_v81(hw->f16_buf + (size_t)mi * 32u * 128u,
                                        w_crot + (size_t)mi * 8192u, 128u);
        }
    }
}

static __attribute__((noinline)) void dn_wy64_prep_p_head(dn_wy_hmx64_job_t *p, uint32_t hi,
                                                          uint32_t bt, uint32_t bt_pad) {
    const float scale = 0.08838834764831845f;
    const uint32_t pi = hi >> 1;
    const dn_wy64_pair_ws_t *pw = &p->ws->pair[pi];
    dn_wy64_head_ws_t *hw = &p->ws->head[hi];
    for (uint32_t i = 0u; i < bt; i++) {
        hw->row_sc_o[i] = hw->exp_g[i] * scale * pw->sc_q[i];
        for (uint32_t j = 0u; j <= i; j++) {
            hw->M_tri[i][j] = pw->QK[i][j] * hw->dec_ij[i][j] * scale;
        }
        if (i + 1u < bt_pad) memset(&hw->M_tri[i][i + 1u], 0, (size_t)(bt_pad - (i + 1u)) * sizeof(float));
    }
    if (bt < bt_pad) memset(hw->M_tri[bt], 0, (size_t)(bt_pad - bt) * 64u * sizeof(float));
}

static __attribute__((noinline)) void dn_wy64_mid_vnew_head(dn_wy_hmx64_job_t *p, uint32_t hi,
                                                            uint32_t bt, uint32_t bt_pad,
                                                            uint32_t n_m32) {
    dn_wy64_head_ws_t *hw = &p->ws->head[hi];
    const uint8_t *out_ws = p->hmx_vtcm + 524288u + (size_t)hi * 32768u;
    const uint8_t *out_qs = out_ws + 16384u;
    uint16_t *ws_f16 = hw->f16_buf;          /* [64x128] = 8192 u16 */
    uint16_t *qs_f16 = hw->f16_buf + 8192u;  /* [64x128] = 8192 u16 */

    if (p->cb_arg.head_s_nz[hi]) {
        for (uint32_t mi = 0u; mi < n_m32; mi++) {
            q4_hmx_unpack_out_32x64_hf_v81(out_qs + (size_t)(mi * 4u + 0u) * 2048u, qs_f16 + (size_t)mi * 32u * 128u,       128u);
            q4_hmx_unpack_out_32x64_hf_v81(out_qs + (size_t)(mi * 4u + 2u) * 2048u, qs_f16 + (size_t)mi * 32u * 128u + 64u, 128u);
        }
        if (p->cb_arg.head_w_nz[hi]) {
            for (uint32_t mi = 0u; mi < n_m32; mi++) {
                q4_hmx_unpack_out_32x64_hf_v81(out_ws + (size_t)(mi * 4u + 0u) * 2048u, ws_f16 + (size_t)mi * 32u * 128u,       128u);
                q4_hmx_unpack_out_32x64_hf_v81(out_ws + (size_t)(mi * 4u + 2u) * 2048u, ws_f16 + (size_t)mi * 32u * 128u + 64u, 128u);
            }
            q4_gdn_f16_epi_args_t ea;
            ea.dst = &hw->Vnew[0][0]; ea.src = &hw->U[0][0]; ea.hmx_f16 = ws_f16;
            ea.row_sc = hw->sc_w; ea.col_sc = hw->sc_s;
            ea.dst_stride_bytes = 512u; ea.n_rows = bt; ea.mode = 1u;
            ea.decay_f32 = 0.0f; ea.const_row_sc_f32 = 0.0f;
            q4_hvx_gdn_f16_epi_128_v81(&ea);
        } else {
            memcpy(hw->Vnew, hw->U, (size_t)bt * 128u * sizeof(float));
        }
    } else {
        memcpy(hw->Vnew, hw->U, (size_t)bt * 128u * sizeof(float));
    }
    if (bt < bt_pad) memset(hw->Vnew[bt], 0, (size_t)(bt_pad - bt) * 128u * sizeof(float));

    /* Scale Vnew_sc[j] = dec_ij[bt-1][j] * Vnew[j] into W_or_V, quantize per-col, pack Vnew_crot! */
    const uint32_t k_pad = n_m32 * 32u;
    for (uint32_t j = 0u; j < bt; j++) {
        memcpy(hw->W_or_V[j], hw->Vnew[j], 128u * sizeof(float));
        q4_hvx_vec_scale_f32_v81(hw->W_or_V[j], hw->dec_ij[bt - 1u][j], 128u);
    }
    if (bt < k_pad) memset(hw->W_or_V[bt], 0, (size_t)(k_pad - bt) * 128u * sizeof(float));
    /* Reuse ws_f16 (now dead!) for Vn_f16 [k_pad x 128], keeping qs_f16 intact for O_init! */
    q4_hvx_f32_to_f16_percol_128_v81(&hw->W_or_V[0][0], ws_f16, hw->sc_v, k_pad);
    int v_nz = 0;
    for (uint32_t c = 0u; c < 128u; c++) {
        if (hw->sc_v[c] > 0.0f) { v_nz = 1; break; }
    }
    p->cb_arg.head_v_nz[hi] = (uint8_t)v_nz;
    if (v_nz) {
        uint8_t *vn_crot = p->hmx_vtcm + 393216u + (size_t)hi * 16384u;
        q4_hmx_pack_col_Kx64_hf_v81(ws_f16,       vn_crot,                     k_pad, 128u);
        q4_hmx_pack_col_Kx64_hf_v81(ws_f16 + 64u, vn_crot + (size_t)k_pad * 128u, k_pad, 128u);
    }
}

static __attribute__((noinline)) void dn_wy64_out_head(dn_wy_hmx64_job_t *p, uint32_t hi,
                                                       uint32_t vh, uint32_t t0,
                                                       uint32_t bt, uint32_t bt_pad) {
    dn_wy64_head_ws_t *hw = &p->ws->head[hi];
    const uint16_t *qs_f16 = hw->f16_buf + 8192u;
    float *o_base = p->o_out + (size_t)t0 * 4096u + (size_t)vh * 128u;
    if (p->cb_arg.head_s_nz[hi]) {
        q4_gdn_f16_epi_args_t ea;
        ea.dst = o_base; ea.src = NULL; ea.hmx_f16 = qs_f16;
        ea.row_sc = hw->row_sc_o; ea.col_sc = hw->sc_s;
        ea.dst_stride_bytes = 4096u * (uint32_t)sizeof(float);
        ea.n_rows = bt; ea.mode = 0u;
        ea.decay_f32 = 0.0f; ea.const_row_sc_f32 = 0.0f;
        q4_hvx_gdn_f16_epi_128_v81(&ea);
    } else {
        for (uint32_t i = 0u; i < bt; i++) {
            memset(o_base + (size_t)i * 4096u, 0, 128u * sizeof(float));
        }
    }
    /* Exact FP32 HVX intra-chunk O += P @ Vnew (overlapped with Stage 2 HMX on Thread 9!) */
    for (uint32_t i0 = 0u; i0 < bt_pad; i0 += 8u) {
        const uint32_t cnt = (bt - i0 > 8u) ? 8u : (bt - i0);
        const uint32_t kl  = (i0 + 8u <= bt) ? (i0 + 8u) : bt;
        if (cnt == 8u) {
            float *ob = o_base + (size_t)i0 * 4096u;
            q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&hw->Vnew[0][0],       hw->M_tri[i0], ob,       4096u * sizeof(float), kl | 0x80000000u);
            q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&hw->Vnew[0][0] + 64u, hw->M_tri[i0], ob + 64u, 4096u * sizeof(float), kl | 0x80000000u);
        } else {
            for (uint32_t ii = 0u; ii < cnt; ii++) memcpy(hw->tmp_o[ii], o_base + (size_t)(i0 + ii) * 4096u, 128u * sizeof(float));
            if (cnt < 8u) memset(hw->tmp_o[cnt], 0, (size_t)(8u - cnt) * 128u * sizeof(float));
            q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&hw->Vnew[0][0],       hw->M_tri[i0], hw->tmp_o[0],       512u, kl | 0x80000000u);
            q4_hvx_gdn_gemm_8x64_tri64_f32_v81(&hw->Vnew[0][0] + 64u, hw->M_tri[i0], hw->tmp_o[0] + 64u, 512u, kl | 0x80000000u);
            for (uint32_t ii = 0u; ii < cnt; ii++) memcpy(o_base + (size_t)(i0 + ii) * 4096u, hw->tmp_o[ii], 128u * sizeof(float));
        }
    }
}

static __attribute__((noinline)) void dn_wy64_fin_s_head(dn_wy_hmx64_job_t *p, uint32_t hi,
                                                         uint32_t vh) {
    const uint32_t pi = hi >> 1;
    const dn_wy64_pair_ws_t *pw = &p->ws->pair[pi];
    dn_wy64_head_ws_t *hw = &p->ws->head[hi];
    float *S = p->layer_s_f32 + (size_t)vh * (128u * 128u);
    if (p->cb_arg.head_v_nz[hi]) {
        const uint8_t *out_ds = p->hmx_vtcm + 524288u + (size_t)hi * 32768u;
        for (uint32_t rb = 0u; rb < 4u; rb++) {
            uint16_t *dr = hw->f16_buf + (size_t)rb * 32u * 128u;
            q4_hmx_unpack_out_32x64_hf_v81(out_ds + (size_t)(rb * 4u + 0u) * 2048u, dr,       128u);
            q4_hmx_unpack_out_32x64_hf_v81(out_ds + (size_t)(rb * 4u + 2u) * 2048u, dr + 64u, 128u);
        }
        q4_gdn_f16_epi_args_t ea;
        ea.dst = S; ea.src = NULL; ea.hmx_f16 = hw->f16_buf;
        ea.row_sc = pw->sc_kt; ea.col_sc = hw->sc_v;
        ea.dst_stride_bytes = 512u; ea.n_rows = 128u; ea.mode = 2u;
        ea.decay_f32 = hw->decay_end; ea.const_row_sc_f32 = 0.0f;
        q4_hvx_gdn_f16_epi_128_v81(&ea);
    } else {
        q4_hvx_vec_scale_f32_v81(S, hw->decay_end, 128u * 128u);
    }
}

static void dn_wy_hmx64_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    dn_wy_hmx64_job_t *p = (dn_wy_hmx64_job_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;

    for (uint32_t w = 0u; w < 4u; w++) {
        const uint32_t p_base = w * 4u;
        for (uint32_t t0 = 0u; t0 < p->batch_k; t0 += 64u) {
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            const uint32_t bt     = (p->batch_k - t0 > 64u) ? 64u : (p->batch_k - t0);
            const uint32_t bt_pad = (bt + 7u) & ~7u;
            const uint32_t n_m32  = (bt > 32u) ? 2u : 1u;

            /* 1a. Shared Q/K pair prep (4 pairs across workers) */
            for (uint32_t pi = wid; pi < 4u; pi += nw) {
                dn_wy64_prep_pair(p, pi, p_base + pi, t0, bt, bt_pad, n_m32);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

            /* 1b. Per-head WY factors + U + S_crot + W_crot (8 heads across 8 workers!) */
            for (uint32_t hi = wid; hi < 8u; hi += nw) {
                const uint32_t pair_idx = p_base + (hi >> 1);
                const uint32_t vh = p->grouped ? ((pair_idx << 1) + (hi & 1u))
                                               : (pair_idx + ((hi & 1u) ? 16u : 0u));
                dn_wy64_prep_head(p, hi, vh, t0, bt, bt_pad, n_m32);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

            /* 2. Submit HMX Stage 1 (W@S + Q@S) on pure-HMX Thread 9,
             *    OVERLAPPED with HVX packing KT_crot + precomputing P_tri! */
            int sub1 = Q4_OK;
            if (wid == 0u) {
                p->cb_arg.stage = 1u;
                p->cb_arg.n_m32 = n_m32;
                p->cb_arg.k_dS  = n_m32 * 32u;
                sub1 = q4_session_hmx_submit(p->ctx->sess, dn_wy_hmx64_cb, &p->cb_arg);
            }
            for (uint32_t pi = wid; pi < 4u; pi += nw) {
                dn_wy64_pack_kt_pair(p, pi, n_m32);
            }
            for (uint32_t hi = wid; hi < 8u; hi += nw) {
                dn_wy64_prep_p_head(p, hi, bt, bt_pad);
            }
            if (wid == 0u) {
                int wrc = (sub1 == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub1;
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;

            /* 3. Unpack WS+QS -> compute Vnew -> quant & pack Vnew_crot (8 heads parallel!) */
            for (uint32_t hi = wid; hi < 8u; hi += nw) {
                dn_wy64_mid_vnew_head(p, hi, bt, bt_pad, n_m32);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

            /* 4. Submit HMX Stage 2 (dS = K^T @ Vnew_sc) on pure-HMX Thread 9,
             *    OVERLAPPED with HVX computing O = QS_sc + P @ Vnew! */
            int sub2 = Q4_OK;
            if (wid == 0u) {
                p->cb_arg.stage = 2u;
                sub2 = q4_session_hmx_submit(p->ctx->sess, dn_wy_hmx64_cb, &p->cb_arg);
            }
            for (uint32_t hi = wid; hi < 8u; hi += nw) {
                const uint32_t pair_idx = p_base + (hi >> 1);
                const uint32_t vh = p->grouped ? ((pair_idx << 1) + (hi & 1u))
                                               : (pair_idx + ((hi & 1u) ? 16u : 0u));
                dn_wy64_out_head(p, hi, vh, t0, bt, bt_pad);
            }
            if (wid == 0u) {
                int wrc = (sub2 == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub2;
                if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;

            /* 5. Unpack dS -> strictly-FP32 persistent state update S = dec*S + dS_sc! */
            for (uint32_t hi = wid; hi < 8u; hi += nw) {
                const uint32_t pair_idx = p_base + (hi >> 1);
                const uint32_t vh = p->grouped ? ((pair_idx << 1) + (hi & 1u))
                                               : (pair_idx + ((hi & 1u) ? 16u : 0u));
                dn_wy64_fin_s_head(p, hi, vh);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        }
    }
}

/* 8-thread bit-exact parallel depthwise causal conv1d + SiLU + fused L1D-hot L2 norm on q/k! */
typedef struct {
    const float *chist;
    const float *qkv;
    const float *cw;
    float       *h;
    uint32_t     batch_k;
    float        eps;
    int          do_l2_norm;
} dn_conv_job_t;

static void dn_conv_worker(void *arg, uint32_t wid, uint32_t nw) {
    const dn_conv_job_t *j = (const dn_conv_job_t *)arg;
    /* #363 / Pillar 3: Round cpw up to a multiple of 128 floats (512 B = 4 HVX vecs = 8 L1D lines).
     * Eliminates nw=6 cross-thread cacheline races, guarantees 0 scalar tail iterations
     * (100% NG-HW-VTCM-SCALAR safe for Mode B VTCM!), and enables 1-pass register-fused
     * q4_hvx_conv1d4_silu_l2norm_f32_v81 on q[0:2048] & k[2048:4096]! */
    const uint32_t cpw = (((8192u + nw - 1u) / nw) + 127u) & ~127u;
    const uint32_t c0  = wid * cpw;
    if (c0 >= 8192u) return;
    const uint32_t c1  = (c0 + cpw < 8192u) ? (c0 + cpw) : 8192u;
    for (uint32_t t = 0u; t < j->batch_k; t++) {
        const float *t0 = (t >= 3u) ? (j->qkv + (size_t)(t - 3u) * 8192u) : (j->chist + (size_t)t * 8192u);
        const float *t1 = (t >= 2u) ? (j->qkv + (size_t)(t - 2u) * 8192u) : (j->chist + (size_t)(t + 1u) * 8192u);
        const float *t2 = (t >= 1u) ? (j->qkv + (size_t)(t - 1u) * 8192u) : (j->chist + (size_t)(t + 2u) * 8192u);
        const float *t3 = j->qkv + (size_t)t * 8192u;
        float *ht       = j->h   + (size_t)t * 8192u;

        /* Pillar 3 (llama.cpp#34506): 1-pass register-fused conv1d4+SiLU+L2Norm on q/k [0..4096)! */
        uint32_t cur = c0;
        if (j->do_l2_norm && cur < 4096u) {
            const uint32_t qk_end = (c1 < 4096u) ? c1 : 4096u;
            const uint32_t n_qk   = qk_end - cur;
            const float *taps_qk[4] = { t0 + cur, t1 + cur, t2 + cur, t3 + cur };
            const float *cw_qk      = j->cw + (size_t)cur * 4u;
            const uintptr_t align_or = (uintptr_t)(ht + cur) | (uintptr_t)taps_qk[0] |
                                       (uintptr_t)taps_qk[1] | (uintptr_t)taps_qk[2] |
                                       (uintptr_t)taps_qk[3] | (uintptr_t)cw_qk;
            if ((n_qk & 127u) == 0u && (align_or & 127u) == 0u) {
                q4_hvx_conv1d4_silu_l2norm_f32_v81(ht + cur, taps_qk, cw_qk, n_qk >> 7, j->eps);
            } else {
                const uint32_t n64 = n_qk & ~63u;
                if (n64 > 0u) {
                    q4_hvx_conv1d4_silu_f32_v81(ht + cur, taps_qk[0], taps_qk[1],
                                                taps_qk[2], taps_qk[3], cw_qk, n64);
                }
                for (uint32_t c = cur + n64; c < qk_end; c++) {
                    const float *wc = j->cw + (size_t)c * 4u;
                    float sum = wc[0] * t0[c] + wc[1] * t1[c] + wc[2] * t2[c] + wc[3] * t3[c];
                    ht[c] = dn_silu(sum);
                }
                for (uint32_t ch = cur; ch < qk_end; ch += 128u) {
                    q4_l2_norm_f32(ht + ch, ht + ch, 128u, j->eps, 0);
                }
            }
            cur = qk_end;
        }
        /* Remaining channels (v [4096..8192), or all channels if !do_l2_norm): conv1d4 + SiLU only */
        if (cur < c1) {
            const uint32_t n_rem = c1 - cur;
            const uint32_t n64   = n_rem & ~63u;
            if (n64 > 0u) {
                q4_hvx_conv1d4_silu_f32_v81(ht + cur, t0 + cur, t1 + cur, t2 + cur, t3 + cur,
                                            j->cw + (size_t)cur * 4u, n64);
            }
            for (uint32_t c = cur + n64; c < c1; c++) {
                const float *wc = j->cw + (size_t)c * 4u;
                float sum = wc[0] * t0[c] + wc[1] * t1[c] + wc[2] * t2[c] + wc[3] * t3[c];
                ht[c] = dn_silu(sum);
            }
        }
    }
}

/* Arm 21b (§3.1): 8-thread fused per-head gated RMSNorm + sigmoid_mul + head-local
 * FWHT-64 + Q8_G64 activation quantizer for w_out (overlapped behind S-wave-3 WB uDMA!). */
typedef struct {
    float       *o_buf;
    const float *z;
    const float *ssm_nw;
    uint32_t     batch_k;
    float        eps;
    int          np1;
    int          use_ref;
    int          do_quant_wout;
    uint16_t     wout_fwht_blk;
    uint32_t     wout_tflags;
    uint32_t     wout_fwht_seed;
    int8_t      *xq;
    float       *xd;
    int32_t     *xs;
} dn_gnorm_job_t;

static void dn_gnorm_worker(void *arg, uint32_t wid, uint32_t nw) {
    const dn_gnorm_job_t *j = (const dn_gnorm_job_t *)arg;
    const uint32_t hpw = (32u + nw - 1u) / nw;
    const uint32_t h0  = wid * hpw;
    if (h0 >= 32u) return;
    const uint32_t h1  = (h0 + hpw < 32u) ? (h0 + hpw) : 32u;
    for (uint32_t t = 0u; t < j->batch_k; t++) {
        for (uint32_t vh = h0; vh < h1; vh++) {
            float *oh       = j->o_buf + (size_t)t * 4096u + (size_t)vh * 128u;
            const float *zh = j->z     + (size_t)t * 4096u + (size_t)vh * 128u;
            q4_rms_norm_f32(oh, oh, j->ssm_nw, 128u, j->eps, j->np1, j->use_ref);
            if (!j->use_ref && ((uintptr_t)oh & 127u) == 0u && ((uintptr_t)zh & 127u) == 0u) {
                q4_hvx_sigmoid_mul_f32_v81(oh, oh, zh, 128u);
            } else {
                for (uint32_t d = 0u; d < 128u; d++) oh[d] *= dn_sigmoid(zh[d]);
            }
            if (j->do_quant_wout) {
                if (j->wout_fwht_blk == 64u) {
                    q4_fwht64_apply_hvx(oh, 128u, j->wout_tflags, j->wout_fwht_seed);
                }
                const uint32_t g_idx = t * 64u + vh * 2u;
                q4_hvx_quant_q8_g64_v81(oh, 128u,
                                        j->xq + (size_t)g_idx * 64u,
                                        j->xd + g_idx,
                                        j->xs + g_idx);
            }
        }
    }
}
#endif

/* =========================================================================
 * Gated DeltaNet Layer Forward
 * ========================================================================= */

static int q4_deltanet_layer_impl(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                  const float *x_in,
                                  const float *pre_qkv, const float *pre_aux_4160,
                                  uint32_t batch_k, uint32_t step_flags,
                                  float *y_out, float *o_gated_out, q4_prof_t *prof) {
    if (!ctx || !ctx->state || layer_id >= Q4_TRUNK_LAYERS || batch_k == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    if (pre_qkv != NULL) {
        if (!pre_aux_4160 || !o_gated_out || batch_k > ctx->max_batch_k) {
            return Q4_ERR_INVALID_ARG;
        }
    } else if (!x_in || !y_out) {
        return Q4_ERR_INVALID_ARG;
    }
    int8_t gslot_i = ctx->gdn_slot[layer_id];
    if (gslot_i < 0) return Q4_ERR_INVALID_ARG;
    const uint32_t gslot = (uint32_t)gslot_i;
    if (!ctx->state->gdn_s_vaddr || !ctx->state->gdn_conv_vaddr) return Q4_ERR_NOT_INIT;

    const q4_tensor_view_t *w_qkvz = &ctx->layer_t[layer_id][Q4_TID_ATTN_QKV_GATE];
    const q4_tensor_view_t *w_qkv  = &ctx->layer_t[layer_id][Q4_TID_GDN_QKV];
    const q4_tensor_view_t *w_gate = &ctx->layer_t[layer_id][Q4_TID_GDN_GATE];
    const q4_tensor_view_t *w_ba   = &ctx->layer_t[layer_id][Q4_TID_SSM_BETA_ALPHA];
    const q4_tensor_view_t *w_beta = &ctx->layer_t[layer_id][Q4_TID_SSM_BETA];
    const q4_tensor_view_t *w_alp  = &ctx->layer_t[layer_id][Q4_TID_SSM_ALPHA];
    const q4_tensor_view_t *w_a    = &ctx->layer_t[layer_id][Q4_TID_SSM_A];
    const q4_tensor_view_t *w_dt   = &ctx->layer_t[layer_id][Q4_TID_SSM_DT_BIAS];
    const q4_tensor_view_t *w_conv = &ctx->layer_t[layer_id][Q4_TID_SSM_CONV1D];
    const q4_tensor_view_t *w_norm = &ctx->layer_t[layer_id][Q4_TID_SSM_NORM];
    const q4_tensor_view_t *w_out  = &ctx->layer_t[layer_id][Q4_TID_SSM_OUT];

    if (x_in) {
        q4_dbg_emit(ctx, 0u, layer_id, "deltanet_in",
                    x_in + (size_t)(batch_k - 1u) * Q4_HIDDEN_SIZE,
                    Q4_HIDDEN_SIZE * sizeof(float));
    }

    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    const int nomut   = (step_flags & Q4_STEP_FLAG_VERIFY_NOMUT) ? 1 : 0;
    const int loop_ro = (ctx->loop_extra_pass != 0u &&
                         ctx->loop_core_s_override != NULL &&
                         ctx->loop_core_conv_override != NULL) ? 1 : 0;
    const int eff_nomut = (nomut || loop_ro) ? 1 : 0;
    const float eps   = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const int a_neg   = (!ctx->rm_hdr || (ctx->rm_hdr->flags & Q4_MODEL_FLAG_SSM_A_NEGATED)) ? 1 : 0;
    const int grouped = (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_GDN_PAIR_GROUPED)) ? 1 : 0;

    /* 1. Input projections (or Wave-13C pre-projected copy/de-interleave into local scratch,
     * 100% aliasing-safe even when o_gated_out aliases pre_qkv at sub_off==0!) */
    uint64_t c0 = q4_read_pcycles();
    float *qkv = ctx->buf_tmp_a; /* [K, 8192] */
    float *z   = ctx->buf_tmp_c; /* [K, 4096] */
    if (!pre_qkv) {
        if (w_qkv->data && w_gate->data) {
            /* Arm 6: Share FWHT-64 rotation of x_in across GDN_QKV & GDN_GATE (30x fewer FWHT/tok!). */
            q4_linear_pair_shared_x(ctx, w_qkv, 8192u, qkv, 8192u,
                                    w_gate, 4096u, z, 4096u, x_in, batch_k, step_flags);
        } else if (w_qkvz->data) {
            float *qkvz = ctx->buf_qkvz; /* [K, 12288] */
            q4_linear_f32(ctx, w_qkvz, x_in, batch_k, 0u, 12288u, step_flags, qkvz, 12288u);
            for (uint32_t t = 0u; t < batch_k; t++) {
                const float *src = qkvz + (size_t)t * 12288u;
                memcpy(qkv + (size_t)t * 8192u, src,         8192u * sizeof(float));
                memcpy(z   + (size_t)t * 4096u, src + 8192u, 4096u * sizeof(float));
            }
        } else {
            return Q4_ERR_NOT_INIT;
        }
    }

    /* Reuse pre-allocated ctx->buf_gdn_gb (zero per-layer malloc/free on hot decode path!). */
    int gb_owned = 0;
    float *gb_alloc = (ctx->buf_gdn_gb && batch_k <= ctx->max_batch_k)
                    ? ctx->buf_gdn_gb : NULL;
    if (!gb_alloc) {
        gb_alloc = (float *)malloc((size_t)batch_k * 160u * sizeof(float));
        if (!gb_alloc) return Q4_ERR_INTERNAL;
        gb_owned = 1;
    }
    float *ba_buf   = gb_alloc;
    float *gate_log = ba_buf   + (size_t)batch_k * 64u;
    float *g_exp    = gate_log + (size_t)batch_k * 32u;
    float *beta_v   = g_exp    + (size_t)batch_k * 32u;
    /* Arm 21b (§3.1): Pre-compute S-wave-0 descriptor state so we can kick 512 KiB uDMA
     * ABOVE dn_ba_f16_worker (overlapping w_beta/w_alp + beta/gate_log + conv1d+SiLU+L2)! */
    const int want_wy_early = (!use_ref && (step_flags & Q4_STEP_FLAG_USE_HMX) && batch_k >= 16u) ? 1 : 0;
    const uint32_t gbit_early = (gslot < 32u) ? (1u << gslot) : 0u;
    const size_t layer_s_bytes = (size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(float); /* 2 MiB */
    uint8_t *layer_s_ptr = loop_ro
                         ? (uint8_t *)ctx->loop_core_s_override
                         : ((uint8_t *)(uintptr_t)ctx->state->gdn_s_vaddr + (size_t)gslot * layer_s_bytes);
    int s_wave0_primed = 0;

    if (pre_qkv) {
        /* Copy pre_qkv [K, 8192] & de-interleave pre_aux_4160 [K, 4160] (z[4096] + ba[64]).
         * After this loop, pre_qkv & pre_aux_4160 are never read again! */
        memcpy(qkv, pre_qkv, (size_t)batch_k * 8192u * sizeof(float));
        for (uint32_t t = 0u; t < batch_k; ++t) {
            const float *at = pre_aux_4160 + (size_t)t * 4160u;
            memcpy(z      + (size_t)t * 4096u, at,         4096u * sizeof(float));
            memcpy(ba_buf + (size_t)t * 64u,   at + 4096u,   64u * sizeof(float));
        }
    } else if (w_beta->data && w_alp->data) {
#ifdef __hexagon__
        if (!use_ref && batch_k < 16u &&
            (w_beta->qtype == Q4_QT_F16 || w_beta->qtype == Q4_QT_BF16) &&
            (w_alp->qtype  == Q4_QT_F16 || w_alp->qtype  == Q4_QT_BF16) &&
            w_beta->layout_mode == Q4_LAYOUT_ROW_MAJOR &&
            w_alp->layout_mode  == Q4_LAYOUT_ROW_MAJOR &&
            w_beta->fwht_block_size == 0u && w_alp->fwht_block_size == 0u &&
            w_beta->k_cols == 2048u && w_alp->k_cols == 2048u &&
            ((uintptr_t)w_beta->data & 127u) == 0u &&
            ((uintptr_t)w_alp->data  & 127u) == 0u &&
            ((uintptr_t)x_in & 127u) == 0u) {
            /* Kick S-wave-0 512 KiB uDMA NOW (dn_ba_f16_worker uses 0 uDMA!). */
            if (!want_wy_early && !ctx->dma_busy_moe && (loop_ro || ctx->state->gdn_state_dtype == 0u)) {
                q4_vtcm_arena_t *vtcm_e = q4_session_vtcm(ctx->sess);
                q4_dma_ctx_t    *dma_e  = q4_session_dma(ctx->sess);
                const uint32_t wb_e = Q4_DN_WAVE_HEADS * 128u * 128u * (uint32_t)sizeof(float);
                if (vtcm_e && dma_e && dma_e->udma_enabled && vtcm_e->gdn.s_tile &&
                    vtcm_e->gdn.s_tile_bytes >= 3u * wb_e &&
                    ((uintptr_t)vtcm_e->gdn.s_tile & 127u) == 0u &&
                    ((uintptr_t)layer_s_ptr & 63u) == 0u) {
                    if (!loop_ro && (ctx->gdn_s_l2_dirty & gbit_early)) {
                        q4_dcache_flush_inv(layer_s_ptr, layer_s_bytes);
                        ctx->gdn_s_l2_dirty &= ~gbit_early;
                    }
                    if (q4_dma_copy_async_1d(dma_e, 0u, vtcm_e->gdn.s_tile, layer_s_ptr, wb_e, 1) == Q4_OK) {
                        s_wave0_primed = 1;
                    }
                }
            }
            dn_ba_f16_job_t bj;
            bj.wb       = (const uint16_t *)w_beta->data;
            bj.wa       = (const uint16_t *)w_alp->data;
            bj.x_in     = x_in;
            bj.ba_out   = ba_buf;
            bj.batch_k  = batch_k;
            bj.qt_b     = w_beta->qtype;
            bj.qt_a     = w_alp->qtype;
            bj.inv_sh_b = (w_beta->scale_exp_bias == 0) ? 1.0f : ldexpf(1.0f, -(int)w_beta->scale_exp_bias);
            bj.inv_sh_a = (w_alp->scale_exp_bias  == 0) ? 1.0f : ldexpf(1.0f, -(int)w_alp->scale_exp_bias);
            q4_pool_dispatch(ctx->sess, dn_ba_f16_worker, &bj);
        } else
#endif
        {
            q4_linear_f32(ctx, w_beta, x_in, batch_k, 0u, 32u, step_flags, ba_buf, 64u);
            q4_linear_f32(ctx, w_alp,  x_in, batch_k, 0u, 32u, step_flags, ba_buf + 32u, 64u);
        }
    } else if (w_ba->data) {
        q4_linear_f32(ctx, w_ba, x_in, batch_k, 0u, 64u, step_flags, ba_buf, 64u);
    } else {
        if (gb_owned) free(gb_alloc);
        return Q4_ERR_NOT_INIT;
    }
    if (prof) prof->gdn_proj_pcycles += q4_read_pcycles() - c0;

    /* 2. Decay gate & step size (rows [0:32] beta, rows [32:64] alpha!) */
    float ssm_a_v[32], ssm_dt_v[32];
    q4_tensor_load_f32(w_a,  ssm_a_v,  32u);
    q4_tensor_load_f32(w_dt, ssm_dt_v, 32u);
    for (uint32_t vh = 0u; vh < 32u; vh++) {
        if (!a_neg) ssm_a_v[vh] = -expf(ssm_a_v[vh]);
    }
    for (uint32_t t = 0u; t < batch_k; t++) {
        const float *bt = ba_buf + (size_t)t * 64u;
        const float *at = bt + 32u;
        float *b_dst = beta_v + (size_t)t * 32u;
        for (uint32_t vh = 0u; vh < 32u; vh++) {
            float gl = ssm_a_v[vh] * dn_softplus(at[vh] + ssm_dt_v[vh]);
            gate_log[(size_t)t * 32u + vh] = gl;
            g_exp[(size_t)t * 32u + vh]    = expf(gl);
        }
#ifdef __hexagon__
        if (!use_ref && ((uintptr_t)bt & 127u) == 0u && ((uintptr_t)b_dst & 127u) == 0u) {
            q4_hvx_sigmoid_f32_v81(b_dst, bt, 32u);
        } else
#endif
        for (uint32_t vh = 0u; vh < 32u; vh++) {
            b_dst[vh] = dn_sigmoid(bt[vh]);
        }
    }
    q4_dbg_emit(ctx, 0u, layer_id, "deltanet_beta",
                beta_v + (size_t)(batch_k - 1u) * 32u, 32u * sizeof(float));
    q4_dbg_emit(ctx, 0u, layer_id, "deltanet_gate",
                gate_log + (size_t)(batch_k - 1u) * 32u, 32u * sizeof(float));

    /* Fallback S-wave-0 prime if ba took q4_linear_f32 instead of dn_ba_f16_worker. */
#ifdef __hexagon__
    if (!s_wave0_primed && !use_ref && !want_wy_early && !ctx->dma_busy_moe &&
        (loop_ro || ctx->state->gdn_state_dtype == 0u)) {
        q4_vtcm_arena_t *vtcm_e = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma_e  = q4_session_dma(ctx->sess);
        const uint32_t wb_e = 8u * 128u * 128u * (uint32_t)sizeof(float);
        if (vtcm_e && dma_e && dma_e->udma_enabled && vtcm_e->gdn.s_tile &&
            vtcm_e->gdn.s_tile_bytes >= 3u * wb_e &&
            ((uintptr_t)vtcm_e->gdn.s_tile & 127u) == 0u &&
            ((uintptr_t)layer_s_ptr & 63u) == 0u) {
            if (!loop_ro && (ctx->gdn_s_l2_dirty & gbit_early)) {
                q4_dcache_flush_inv(layer_s_ptr, layer_s_bytes);
                ctx->gdn_s_l2_dirty &= ~gbit_early;
            }
            if (q4_dma_copy_async_1d(dma_e, 0u, vtcm_e->gdn.s_tile, layer_s_ptr, wb_e, 1) == Q4_OK) {
                s_wave0_primed = 1;
            }
        }
    }
#endif

    /* 3. Depthwise causal conv1d (kernel=4, dilation=1) + SiLU */
    c0 = q4_read_pcycles();
    float *chist = loop_ro
                 ? ctx->loop_core_conv_override
                 : ((float *)(uintptr_t)ctx->state->gdn_conv_vaddr
                    + (size_t)gslot * 3u * Q4_GDN_QKV_DIM);
    const float *cw = (w_conv->data && w_conv->qtype == Q4_QT_F32)
                    ? (const float *)w_conv->data : NULL;
    float *cw_alloc = NULL;
    if (!cw && w_conv->data) {
        cw_alloc = (float *)malloc(4u * Q4_GDN_QKV_DIM * sizeof(float));
        if (cw_alloc) {
            q4_tensor_load_f32(w_conv, cw_alloc, 4u * Q4_GDN_QKV_DIM);
            cw = cw_alloc;
        }
    }
    float *h = ctx->buf_tmp_b; /* [K, 8192] */
    const int tree_active = (ctx->tree.active && eff_nomut && !loop_ro &&
                             batch_k == (uint32_t)ctx->tree.k && batch_k <= 8u) ? 1 : 0;
    int did_fused_l2 = 0;
#ifdef __hexagon__
    if (!tree_active && !use_ref && cw && q4_session_n_workers(ctx->sess) > 1u) {
        const uint32_t cnw = q4_session_n_workers(ctx->sess);
        const uint32_t cpw = (((8192u + cnw - 1u) / cnw) + 127u) & ~127u;
        const int can_l2 = ((cpw & 127u) == 0u) ? 1 : 0;

        /* Pillar 3 (llama.cpp#34506): Mode B VTCM double-buffered conv staging for prefill
         * (batch_k >= 8 when uDMA is idle): stages cw[128 KiB] + chist[96 KiB] + ping-pong
         * 11-tok overlapping qkv strips (2 x 352 KiB <= 1,024 KiB act_scratch) via uDMA,
         * consumed 100% via 128B HVX vmem() with ZERO scalar VTCM accesses! */
        q4_vtcm_arena_t *vtcm_c = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma_c  = q4_session_dma(ctx->sess);
        const uint32_t cw_bytes = 4u * Q4_GDN_QKV_DIM * (uint32_t)sizeof(float); /* 128 KiB */
        const uint32_t ch_bytes = 3u * Q4_GDN_QKV_DIM * (uint32_t)sizeof(float); /*  96 KiB */
        const int use_vtcm_conv = (!s_wave0_primed && !ctx->dma_busy_moe &&
                                   batch_k >= 8u && can_l2 &&
                                   vtcm_c && dma_c && dma_c->udma_enabled &&
                                   vtcm_c->gdn.act_scratch &&
                                   vtcm_c->gdn.act_bytes >= 832u * 1024u &&
                                   vtcm_c->gdn.conv_hist &&
                                   ((((uintptr_t)cw | (uintptr_t)chist | (uintptr_t)qkv) & 63u) == 0u) &&
                                   ((((uintptr_t)vtcm_c->gdn.act_scratch |
                                      (uintptr_t)vtcm_c->gdn.conv_hist) & 127u) == 0u));
        int ran_vtcm_conv = 0;
        if (use_vtcm_conv) {
            float *vtcm_cw    = (float *)vtcm_c->gdn.act_scratch;                        /* +0..128 KiB */
            float *vtcm_q0    = (float *)(vtcm_c->gdn.act_scratch + 128u * 1024u);       /* +128..480 KiB (11 toks) */
            float *vtcm_q1    = (float *)(vtcm_c->gdn.act_scratch + 480u * 1024u);       /* +480..832 KiB (11 toks) */
            float *vtcm_chist = (float *)vtcm_c->gdn.conv_hist;                          /* 96 KiB */
            float *vtcm_qbuf[2] = { vtcm_q0, vtcm_q1 };
            const uint32_t tok_bytes = Q4_GDN_QKV_DIM * (uint32_t)sizeof(float);         /* 32 KiB */

            q4_dcache_clean(chist, ch_bytes);
            q4_dcache_clean(qkv, (size_t)batch_k * tok_bytes);
            if (cw_alloc) q4_dcache_clean(cw, cw_bytes);

            uint32_t n0 = (batch_k < 8u) ? batch_k : 8u;
            int dma_ok = (q4_dma_copy_async_1d(dma_c, 0u, vtcm_cw, cw, cw_bytes, 1) == Q4_OK);
            if (dma_ok) {
                (void)q4_dma_wait_all(dma_c);
                dma_ok = (q4_dma_copy_async_1d(dma_c, 0u, vtcm_chist, chist, ch_bytes, 1) == Q4_OK);
            }
            if (dma_ok) {
                (void)q4_dma_wait_all(dma_c);
                dma_ok = (q4_dma_copy_async_1d(dma_c, 0u, vtcm_qbuf[0], qkv, n0 * tok_bytes, 1) == Q4_OK);
            }
            if (dma_ok) {
                uint32_t strip_idx = 0u;
                for (uint32_t ts = 0u; ts < batch_k; ts += 8u, strip_idx++) {
                    const uint32_t cur = strip_idx & 1u;
                    const uint32_t nxt = cur ^ 1u;
                    const uint32_t cnt = (ts + 8u <= batch_k) ? 8u : (batch_k - ts);
                    (void)q4_dma_wait_all(dma_c);

                    /* Overlap next strip (3 history toks + next <=8 toks = <=11 toks) uDMA! */
                    const uint32_t nxt_ts = ts + 8u;
                    if (nxt_ts < batch_k) {
                        const uint32_t nxt_cnt = (nxt_ts + 8u <= batch_k) ? 8u : (batch_k - nxt_ts);
                        const float *src_nxt   = qkv + (size_t)(nxt_ts - 3u) * Q4_GDN_QKV_DIM;
                        const uint32_t nbytes  = (3u + nxt_cnt) * tok_bytes;
                        (void)q4_dma_copy_async_1d(dma_c, nxt, vtcm_qbuf[nxt], src_nxt, nbytes, 1);
                    }

                    const float *strip_ch  = (ts == 0u) ? vtcm_chist : vtcm_qbuf[cur];
                    const float *strip_qkv = (ts == 0u) ? vtcm_qbuf[cur] : (vtcm_qbuf[cur] + 3u * Q4_GDN_QKV_DIM);
                    dn_conv_job_t cj = {
                        strip_ch, strip_qkv, vtcm_cw,
                        h + (size_t)ts * Q4_GDN_QKV_DIM, cnt, eps, 1
                    };
                    q4_pool_dispatch(ctx->sess, dn_conv_worker, &cj);
                }
                ran_vtcm_conv = 1;
                did_fused_l2  = 1;
            }
        }
        if (!ran_vtcm_conv) {
            dn_conv_job_t cj = { chist, qkv, cw, h, batch_k, eps, can_l2 };
            q4_pool_dispatch(ctx->sess, dn_conv_worker, &cj);
            did_fused_l2 = can_l2;
        }
    } else
#endif
    {
        for (uint32_t t = 0u; t < batch_k; t++) {
            const float *t0, *t1, *t2;
            const float *t3 = qkv + (size_t)t * 8192u;
            if (tree_active) {
                const int8_t a2 = ctx->tree.anc[t][2];
                const int8_t a1 = ctx->tree.anc[t][1];
                const int8_t a0 = ctx->tree.anc[t][0];
                t0 = (a2 >= 0) ? (qkv + (size_t)a2 * 8192u) : (chist + (size_t)(3 + a2) * 8192u);
                t1 = (a1 >= 0) ? (qkv + (size_t)a1 * 8192u) : (chist + (size_t)(3 + a1) * 8192u);
                t2 = (a0 >= 0) ? (qkv + (size_t)a0 * 8192u) : (chist + (size_t)(3 + a0) * 8192u);
            } else {
                t0 = (t >= 3u) ? (qkv + (size_t)(t - 3u) * 8192u) : (chist + (size_t)t * 8192u);
                t1 = (t >= 2u) ? (qkv + (size_t)(t - 2u) * 8192u) : (chist + (size_t)(t + 1u) * 8192u);
                t2 = (t >= 1u) ? (qkv + (size_t)(t - 1u) * 8192u) : (chist + (size_t)(t + 2u) * 8192u);
            }
            float *ht = h + (size_t)t * 8192u;
#ifdef __hexagon__
            if (!use_ref && cw) {
                const float *taps_qk[4] = { t0, t1, t2, t3 };
                const uintptr_t align_or = (uintptr_t)ht | (uintptr_t)t0 | (uintptr_t)t1 |
                                           (uintptr_t)t2 | (uintptr_t)t3 | (uintptr_t)cw;
                if ((align_or & 127u) == 0u) {
                    q4_hvx_conv1d4_silu_l2norm_f32_v81(ht, taps_qk, cw, 32u, eps);
                    q4_hvx_conv1d4_silu_f32_v81(ht + 4096u, t0 + 4096u, t1 + 4096u,
                                                t2 + 4096u, t3 + 4096u, cw + 4096u * 4u, 4096u);
                } else {
                    q4_hvx_conv1d4_silu_f32_v81(ht, t0, t1, t2, t3, cw, 8192u);
                    for (uint32_t ch = 0u; ch < 4096u; ch += 128u) {
                        q4_l2_norm_f32(ht + ch, ht + ch, 128u, eps, 0);
                    }
                }
                did_fused_l2 = 1;
            } else
#endif
            for (uint32_t c = 0u; c < 8192u; c++) {
                const float *wc = cw + (size_t)c * 4u;
                float sum = wc[0] * t0[c] + wc[1] * t1[c] + wc[2] * t2[c] + wc[3] * t3[c];
                ht[c] = dn_silu(sum);
            }
        }
    }
    free(cw_alloc);
    if (prof) prof->gdn_conv_pcycles += q4_read_pcycles() - c0;

    /* 4. Per-head L2 norm on q[0:2048] and k[2048:4096] ONLY (v is NOT normalized!) */
    if (!did_fused_l2) {
        c0 = q4_read_pcycles();
        for (uint32_t t = 0u; t < batch_k; t++) {
            float *ht = h + (size_t)t * 8192u;
            for (uint32_t qh = 0u; qh < 16u; qh++) {
                q4_l2_norm_f32(ht + (size_t)qh * 128u,         ht + (size_t)qh * 128u,         128u, eps, use_ref);
                q4_l2_norm_f32(ht + 2048u + (size_t)qh * 128u, ht + 2048u + (size_t)qh * 128u, 128u, eps, use_ref);
            }
        }
        if (prof) prof->gdn_norm_gate_pcycles += q4_read_pcycles() - c0;
    }

    /* Save minimal shadow inputs if non-mutating verify (never during Q4LP extra pass!). */
    if (nomut && !loop_ro && ctx->shadow.gdn_qkv) {
        size_t qkv_off = (size_t)gslot * ctx->shadow.max_k * 8192u;
        size_t kv_off  = (size_t)gslot * ctx->shadow.max_k * 6144u;
        size_t gb_off  = (size_t)gslot * ctx->shadow.max_k * 64u;
        memcpy(ctx->shadow.gdn_qkv + qkv_off, qkv, (size_t)batch_k * 8192u * sizeof(float));
        for (uint32_t t = 0u; t < batch_k; t++) {
            memcpy(ctx->shadow.gdn_kv_norm + kv_off + (size_t)t * 6144u,
                   h + (size_t)t * 8192u + 2048u, 6144u * sizeof(float));
            memcpy(ctx->shadow.gdn_gb + gb_off + (size_t)t * 64u,
                   g_exp + (size_t)t * 32u, 32u * sizeof(float));
            memcpy(ctx->shadow.gdn_gb + gb_off + (size_t)t * 64u + 32u,
                   beta_v + (size_t)t * 32u, 32u * sizeof(float));
        }
    } else if (!eff_nomut) {
        dn_commit_conv_hist(chist, qkv, batch_k);
    }

    /* 5. Delta-rule recurrence across 32 value heads (parallel!) */
    c0 = q4_read_pcycles();
    float *o_buf = ctx->buf_qkvz; /* [K, 4096] (reuse buf_qkvz) */
    const uint32_t nw = q4_session_n_workers(ctx->sess);
    const int want_wy = want_wy_early;
    const uint32_t gbit = gbit_early;
    int did_vtcm_dma = 0;
    int wb3_inflight = 0;
    q4_dma_ctx_t *dma_wb3 = NULL;

#ifdef __hexagon__
    if (!use_ref && !want_wy && (loop_ro || ctx->state->gdn_state_dtype == 0u)) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        const uint32_t wave_bytes = Q4_DN_WAVE_HEADS * 128u * 128u * (uint32_t)sizeof(float);
        const uint32_t need_slots = tree_active ? 4u : 3u;
        if (vtcm && dma && dma->udma_enabled && vtcm->gdn.s_tile &&
            vtcm->gdn.s_tile_bytes >= need_slots * wave_bytes &&
            ((uintptr_t)vtcm->gdn.s_tile & 127u) == 0u &&
            ((uintptr_t)layer_s_ptr & 63u) == 0u) {
            uint8_t *vslot[3] = {
                vtcm->gdn.s_tile,
                vtcm->gdn.s_tile + wave_bytes,
                vtcm->gdn.s_tile + 2u * wave_bytes
            };
            if (!s_wave0_primed) {
                if (!loop_ro && (ctx->gdn_s_l2_dirty & gbit)) {
                    q4_dcache_flush_inv(layer_s_ptr, layer_s_bytes);
                    ctx->gdn_s_l2_dirty &= ~gbit;
                }
                (void)q4_dma_copy_async_1d(dma, 0u, vslot[0], layer_s_ptr, wave_bytes, 1);
            }
            dn_wave_pipe_t wp;
            wp.dma          = dma;
            wp.vslot[0]     = vslot[0];
            wp.vslot[1]     = vslot[1];
            wp.vslot[2]     = vslot[2];
            wp.fork_slot[0] = tree_active ? (vtcm->gdn.s_tile + 2u * wave_bytes) : NULL;
            wp.fork_slot[1] = tree_active ? (vtcm->gdn.s_tile + 3u * wave_bytes) : NULL;
            wp.layer_s_ptr  = layer_s_ptr;
            wp.wave_bytes   = wave_bytes;
            wp.batch_k      = batch_k;
            wp.h_norm       = h;
            wp.g_exp        = g_exp;
            wp.beta         = beta_v;
            wp.o_out        = o_buf;
            wp.tree         = tree_active ? &ctx->tree : NULL;
            wp.grouped      = grouped;
            wp.nomut        = eff_nomut;
            wp.defer_wb3    = (!eff_nomut && !ctx->dbg.on_tensor && !ctx->dbg.buf) ? 1 : 0;
            wp.wb3_inflight = 0;
            wp.dma_wait_cyc = 0ULL;
            wp.go_seq       = 0u;
            wp.done_cnt     = 0u;
            q4_pool_dispatch(ctx->sess, dn_rec_wave_pipe_worker, &wp);
            if (prof) prof->dma_wait_pcycles += wp.dma_wait_cyc;
            if (wp.wb3_inflight) {
                wb3_inflight = 1;
                dma_wb3      = dma;
            }
            if (!eff_nomut) {
                ctx->gdn_s_dma_written |= gbit;
            }
            did_vtcm_dma = 1;
        } else if (s_wave0_primed && dma) {
            (void)q4_dma_wait_all(dma);
        }
    }
    /* Arm 23b (#469): Gate C=64 Thread-9 HMX WY behind opt-in debug bit (1u<<30);
     * live 8T SM8850 A/B proved lock-free 8T HVX BT=32 WY beats Thread-9 serialization by 2.83-5.0s! */
    const int optin_wy_hmx = ((step_flags & (1u << 30)) != 0u) ? 1 : 0;
    if (!did_vtcm_dma && !use_ref && want_wy && optin_wy_hmx && !eff_nomut && batch_k >= 32u &&
        ctx->state->gdn_state_dtype == 0u && q4_session_hmx_available(ctx->sess) &&
        (((uintptr_t)layer_s_ptr | (uintptr_t)h | (uintptr_t)o_buf) & 127u) == 0u) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        if (vtcm && vtcm->gdn.hmx_crotons && vtcm->gdn.heads_per_tile >= 32u &&
            vtcm->hmx_bias_id && ((uintptr_t)vtcm->gdn.hmx_crotons & 2047u) == 0u) {
            dn_wy64_wave_ws_t *ws64 = (dn_wy64_wave_ws_t *)memalign(128u, sizeof(dn_wy64_wave_ws_t));
            if (ws64) {
                if (ctx->gdn_s_dma_written & gbit) {
                    q4_dcache_invalidate(layer_s_ptr, layer_s_bytes);
                    ctx->gdn_s_dma_written &= ~gbit;
                }
                dn_wy_hmx64_job_t hj;
                memset(&hj, 0, sizeof(hj));
                hj.ctx         = ctx;
                hj.layer_s_f32 = (float *)layer_s_ptr;
                hj.h_norm      = h;
                hj.gate_log    = gate_log;
                hj.beta        = beta_v;
                hj.o_out       = o_buf;
                hj.ws          = ws64;
                hj.hmx_vtcm    = vtcm->gdn.hmx_crotons;
                hj.bias_id     = vtcm->hmx_bias_id;
                hj.batch_k     = batch_k;
                hj.grouped     = grouped;
                hj.use_nop     = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
                hj.hmx_err     = Q4_OK;
                hj.cb_arg.q_crot   = vtcm->gdn.hmx_crotons +   0u * 1024u;
                hj.cb_arg.kt_crot  = vtcm->gdn.hmx_crotons +  64u * 1024u;
                hj.cb_arg.s_crot   = vtcm->gdn.hmx_crotons + 128u * 1024u;
                hj.cb_arg.wv_crot  = vtcm->gdn.hmx_crotons + 384u * 1024u;
                hj.cb_arg.out_crot = vtcm->gdn.hmx_crotons + 512u * 1024u;
                hj.cb_arg.bias_id  = vtcm->hmx_bias_id;
                hj.cb_arg.use_nop  = hj.use_nop;
                q4_submk_barrier_init(&hj.bar);
                q4_pool_dispatch(ctx->sess, dn_wy_hmx64_pipe_worker, &hj);
                free(ws64);
                if (hj.hmx_err == Q4_OK) {
                    ctx->gdn_s_l2_dirty |= gbit;
                    did_vtcm_dma = 1;
                }
            }
        }
    }
#endif

    if (!did_vtcm_dma) {
        if (!loop_ro && ctx->state->gdn_state_dtype == 0u && (ctx->gdn_s_dma_written & gbit)) {
            q4_dcache_invalidate(layer_s_ptr, layer_s_bytes);
            ctx->gdn_s_dma_written &= ~gbit;
        }
        float *s_tmp_pool  = NULL;
        float *s_vtcm_pool = NULL;
        float *wy_pool     = NULL;
        float *wy_hvx_pool = NULL;
        if (want_wy) {
            const size_t scalar_b = (size_t)nw * Q4_DN_WY_SCALAR_FLOATS * sizeof(float);
            const size_t hvx_b    = (size_t)nw * Q4_DN_WY_HVX_FLOATS    * sizeof(float);
            const size_t need_ddr = scalar_b + hvx_b;
            if (!ctx->buf_gdn_wy_scalar || ctx->buf_gdn_wy_scalar_bytes < need_ddr) {
                free(ctx->buf_gdn_wy_scalar);
#ifdef __hexagon__
                ctx->buf_gdn_wy_scalar = (float *)memalign(128u, need_ddr);
#else
                ctx->buf_gdn_wy_scalar = (float *)malloc(need_ddr);
#endif
                ctx->buf_gdn_wy_scalar_bytes = ctx->buf_gdn_wy_scalar ? need_ddr : 0u;
            }
            wy_pool = ctx->buf_gdn_wy_scalar;
            if (wy_pool) {
                wy_hvx_pool = wy_pool + (size_t)nw * Q4_DN_WY_SCALAR_FLOATS;
#ifdef __hexagon__
                if (!use_ref && (loop_ro || ctx->state->gdn_state_dtype == 0u)) {
                    q4_vtcm_arena_t *vtcm_w = q4_session_vtcm(ctx->sess);
                    const size_t need_s = (size_t)nw * 2u * 128u * 128u * sizeof(float); /* 1 MiB @ 8T */
                    if (vtcm_w && vtcm_w->gdn.s_tile && vtcm_w->gdn.s_tile_bytes >= need_s &&
                        ((uintptr_t)vtcm_w->gdn.s_tile & 127u) == 0u) {
                        s_vtcm_pool = (float *)vtcm_w->gdn.s_tile;
                    }
                    /* Wire unused vtcm->gdn.wy_scratch (1 MiB) strictly when ALL arrays use 128B HVX vmem! */
                    const int s_aligned = (s_vtcm_pool != NULL) ||
                                          ((!eff_nomut && !loop_ro && ctx->state->gdn_state_dtype == 0u) &&
                                           ((uintptr_t)layer_s_ptr & 127u) == 0u);
                    if (s_aligned && (((uintptr_t)h | (uintptr_t)o_buf) & 127u) == 0u &&
                        vtcm_w && vtcm_w->gdn.wy_scratch && vtcm_w->gdn.wy_bytes >= hvx_b &&
                        ((uintptr_t)vtcm_w->gdn.wy_scratch & 127u) == 0u) {
                        wy_hvx_pool = (float *)vtcm_w->gdn.wy_scratch;
                    }
                }
#endif
            }
            /* If OOM on WY scratch, gracefully fall back to exact step recurrence. */
        }
        const int use_wy_now = (!tree_active && want_wy && wy_pool != NULL && wy_hvx_pool != NULL) ? 1 : 0;
        if (eff_nomut || ctx->state->gdn_state_dtype == 1u) {
            const size_t heads_per_w = tree_active ? 3u : (use_wy_now ? 2u : 1u);
#ifdef __hexagon__
            if (!s_vtcm_pool) {
                s_tmp_pool = (float *)memalign(128u, (size_t)nw * heads_per_w * 128u * 128u * sizeof(float));
                if (!s_tmp_pool) { if (gb_owned) free(gb_alloc); return Q4_ERR_INTERNAL; }
            }
#else
            s_tmp_pool = (float *)malloc((size_t)nw * heads_per_w * 128u * 128u * sizeof(float));
            if (!s_tmp_pool) { if (gb_owned) free(gb_alloc); return Q4_ERR_INTERNAL; }
#endif
        }

        dn_rec_job_t rjob;
        rjob.ctx         = ctx;
        rjob.gslot       = gslot;
        rjob.batch_k     = batch_k;
        rjob.h_norm      = h;
        rjob.gate_log    = gate_log;
        rjob.g_exp       = g_exp;
        rjob.beta        = beta_v;
        rjob.o_out       = o_buf;
        rjob.grouped     = grouped;
        rjob.nomut       = eff_nomut;
        rjob.use_wy      = use_wy_now;
        rjob.use_ref     = use_ref;
        rjob.s_tmp_pool  = s_tmp_pool;
        rjob.s_vtcm_pool = s_vtcm_pool;
        rjob.wy_pool     = wy_pool;
        rjob.wy_hvx_pool = wy_hvx_pool;
        rjob.s_override  = loop_ro ? ctx->loop_core_s_override : NULL;
        rjob.tree        = tree_active ? &ctx->tree : NULL;
        q4_pool_dispatch(ctx->sess, dn_rec_worker, &rjob);
        free(s_tmp_pool);
        if (!eff_nomut && ctx->state->gdn_state_dtype == 0u) {
            ctx->gdn_s_l2_dirty |= gbit;
        }
    }
    if (gb_owned) free(gb_alloc);
    (void)s_wave0_primed;
    if (prof) prof->gdn_rec_pcycles += q4_read_pcycles() - c0;

    q4_dbg_emit(ctx, 0u, layer_id, "deltanet_o",
                o_buf + (size_t)(batch_k - 1u) * 4096u, 4096u * sizeof(float));
    if (!nomut && ctx->state->gdn_state_dtype == 0u) {
        q4_dbg_emit(ctx, 0u, layer_id, "deltanet_conv_state", chist, 3u * 8192u * sizeof(float));
        if (ctx->dbg.on_tensor || ctx->dbg.buf) {
            if (ctx->gdn_s_dma_written & gbit) {
                q4_dcache_invalidate(layer_s_ptr, 128u * 128u * sizeof(float));
            }
            q4_dbg_emit(ctx, 0u, layer_id, "deltanet_state_h0",
                        layer_s_ptr, 128u * 128u * sizeof(float));
        }
    }

    /* 6. Gated per-head RMSNorm (SIGMOID(z), NOT SiLU!) + Arm 21b fused head-local w_out quant */
    c0 = q4_read_pcycles();
    float ssm_nw[128] __attribute__((aligned(128)));
    q4_tensor_load_f32(w_norm, ssm_nw, 128u);
    int np1 = ((w_norm->flags & Q4_TFLAG_NORM_PLUS_ONE) ||
               (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
    int wout_prequant = 0;
#ifdef __hexagon__
    if (!use_ref && nw > 1u) {
        const int fuse_q8 = (!o_gated_out && batch_k < 16u && batch_k <= ctx->act_q8_cap_k &&
                             ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf &&
                             w_out->data && w_out->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
                             w_out->k_cols == 4096u &&
                             (w_out->fwht_block_size == 0u || w_out->fwht_block_size == 64u) &&
                             ((uintptr_t)o_buf & 127u) == 0u && ((uintptr_t)z & 127u) == 0u) ? 1 : 0;
        dn_gnorm_job_t gj;
        gj.o_buf          = o_buf;
        gj.z              = z;
        gj.ssm_nw         = ssm_nw;
        gj.batch_k        = batch_k;
        gj.eps            = eps;
        gj.np1            = np1;
        gj.use_ref        = use_ref;
        gj.do_quant_wout  = fuse_q8;
        gj.wout_fwht_blk  = w_out->fwht_block_size;
        gj.wout_tflags    = w_out->flags;
        gj.wout_fwht_seed = w_out->fwht_seed;
        gj.xq             = ctx->act_q8_buf;
        gj.xd             = ctx->act_d_buf;
        gj.xs             = ctx->act_sum_buf;
        q4_pool_dispatch(ctx->sess, dn_gnorm_worker, &gj);
        wout_prequant = fuse_q8;
    } else
#endif
    {
        for (uint32_t t = 0u; t < batch_k; t++) {
            for (uint32_t vh = 0u; vh < 32u; vh++) {
                float *oh = o_buf + (size_t)t * 4096u + (size_t)vh * 128u;
                const float *zh = z + (size_t)t * 4096u + (size_t)vh * 128u;
                q4_rms_norm_f32(oh, oh, ssm_nw, 128u, eps, np1, use_ref);
#ifdef __hexagon__
                if (!use_ref && ((uintptr_t)oh & 127u) == 0u && ((uintptr_t)zh & 127u) == 0u) {
                    q4_hvx_sigmoid_mul_f32_v81(oh, oh, zh, 128u);
                } else
#endif
                for (uint32_t d = 0u; d < 128u; d++) oh[d] *= dn_sigmoid(zh[d]);
            }
        }
    }
    if (prof) prof->gdn_norm_gate_pcycles += q4_read_pcycles() - c0;

    /* Drain deferred S-wave-3 write-back uDMA BEFORE w_out uses VTCM/uDMA! */
    if (wb3_inflight && dma_wb3) {
        uint64_t dw0 = q4_read_pcycles();
        (void)q4_dma_wait_all(dma_wb3);
        if (prof) prof->dma_wait_pcycles += q4_read_pcycles() - dw0;
        wb3_inflight = 0;
    }

    /* Wave-13C causal-only return: write o_gated_out [K, 4096] & skip w_out (aliasing-safe!). */
    if (o_gated_out != NULL) {
        memcpy(o_gated_out, o_buf, (size_t)batch_k * 4096u * sizeof(float));
        return Q4_OK;
    }

    /* 7. Output projection: y_out[K, 2048] = ssm_out @ y_norm */
    c0 = q4_read_pcycles();
    if (wout_prequant) {
        q4_linear_t32_prequant_f32(ctx, w_out, 0u, Q4_HIDDEN_SIZE,
                                   ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf,
                                   batch_k, step_flags, y_out, Q4_HIDDEN_SIZE);
    } else {
        q4_linear_f32(ctx, w_out, o_buf, batch_k, 0u, Q4_HIDDEN_SIZE, step_flags, y_out, Q4_HIDDEN_SIZE);
    }
    if (prof) prof->gdn_proj_pcycles += q4_read_pcycles() - c0;

    q4_dbg_emit(ctx, Q4_DBG_POST_GDN, layer_id, "deltanet_out",
                y_out + (size_t)(batch_k - 1u) * Q4_HIDDEN_SIZE,
                Q4_HIDDEN_SIZE * sizeof(float));
    return Q4_OK;
}

int q4_deltanet_layer_forward(q4_engine_ctx_t *ctx, uint32_t layer_id,
                              const float *x_in, uint32_t batch_k,
                              uint32_t step_flags, float *y_out, q4_prof_t *prof) {
    return q4_deltanet_layer_impl(ctx, layer_id, x_in, NULL, NULL,
                                  batch_k, step_flags, y_out, NULL, prof);
}

int q4_deltanet_layer_causal_batched(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                     const float *pre_qkv, const float *pre_aux_4160,
                                     uint32_t batch_k, uint32_t step_flags,
                                     float *o_gated_out, q4_prof_t *prof) {
    return q4_deltanet_layer_impl(ctx, layer_id, NULL, pre_qkv, pre_aux_4160,
                                  batch_k, step_flags, NULL, o_gated_out, prof);
}

/* =========================================================================
 * Exact Replay Commit for Non-Mutating Speculative Verification
 * ========================================================================= */

typedef struct {
    q4_engine_ctx_t *ctx;
    uint32_t         gslot;
    uint32_t         n_keep;
    const uint8_t   *win_path;
    int              grouped;
    float           *s_tmp_pool; /* [nw, 128*128] only when gdn_state_dtype == 1 (FP16) */
} dn_commit_job_t;

static void dn_commit_worker(void *arg, uint32_t wid, uint32_t nw) {
    const dn_commit_job_t *j = (const dn_commit_job_t *)arg;
    const uint32_t per = (Q4_GDN_HEADS_V + nw - 1u) / nw;
    const uint32_t h0 = wid * per;
    if (h0 >= Q4_GDN_HEADS_V) return;
    const uint32_t h1 = (h0 + per < Q4_GDN_HEADS_V) ? (h0 + per) : Q4_GDN_HEADS_V;
    const q4_state_desc_t *st = j->ctx->state;
    const size_t kv_base = (size_t)j->gslot * j->ctx->shadow.max_k * 6144u;
    const size_t gb_base = (size_t)j->gslot * j->ctx->shadow.max_k * 64u;
    float *s_loc = j->s_tmp_pool ? (j->s_tmp_pool + (size_t)wid * 128u * 128u) : NULL;

    for (uint32_t vh = h0; vh < h1; vh++) {
        uint32_t qh = j->grouped ? (vh >> 1) : (vh & 15u);
        float *S = (st->gdn_state_dtype == 0u)
                 ? ((float *)(uintptr_t)st->gdn_s_vaddr
                    + ((size_t)j->gslot * Q4_GDN_HEADS_V + vh) * (128u * 128u))
                 : s_loc;
        if (!S) return;
#ifdef __hexagon__
        const int commit_use_ref = j->ctx->shadow_was_ref ? 1 : 0; /* --ref-c exact scalar replay */
#else
        const int commit_use_ref = 1;
#endif
        if (st->gdn_state_dtype == 1u) dn_load_head_s(st, j->gslot, vh, S);
        dn_head_step_path_f32(S, j->n_keep, j->win_path,
                              j->ctx->shadow.gdn_kv_norm + kv_base, 6144u,
                              qh * 128u, 2048u + vh * 128u,
                              j->ctx->shadow.gdn_gb + gb_base, 64u, vh,
                              j->ctx->shadow.gdn_gb + gb_base, 64u, 32u + vh,
                              commit_use_ref);
        if (st->gdn_state_dtype == 1u) dn_store_head_s(st, j->gslot, vh, S);
    }
}

#ifdef __hexagon__
/* Wave-8 P0-3: Single-dispatch 120-wave (30L x 4) uDMA srcbypass=1 3-slot VTCM ring
 * for q4_deltanet_commit! Eliminates 60 MiB L2 thrash, 0 l2fetch, 0 next-step 60 MiB
 * dcache_flush_inv, and collapses 30 pool dispatches -> 1 persistent dispatch! */
typedef struct __attribute__((aligned(64))) {
    q4_dma_ctx_t   *dma;
    uint8_t        *vslot[3];
    uint8_t        *gdn_s_base;
    const float    *kv_norm;
    const float    *gb;
    const uint8_t  *win_path;
    uint32_t        max_k;
    uint32_t        n_keep;
    uint32_t        wave_bytes;
    uint32_t        n_waves;
    int             grouped;
    uint32_t        go_seq   __attribute__((aligned(64)));
    uint32_t        done_cnt __attribute__((aligned(64)));
} dn_commit_pipe_t;

static void dn_commit_wave_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    dn_commit_pipe_t *p = (dn_commit_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t wb      = p->wave_bytes;
    const uint32_t nw_tot  = p->n_waves;

    for (uint32_t wi = 0u; wi < nw_tot; wi++) {
        const uint32_t seq = wi + 1u;
        if (wid == 0u) {
            (void)q4_dma_wait_all(p->dma);
            const int do_wr = (wi > 0u);
            const int do_rd = (wi + 1u < nw_tot);
            if (do_wr && do_rd) {
                (void)q4_dma_copy_async_1d(p->dma, 0u,
                                           p->gdn_s_base + (size_t)(wi - 1u) * wb,
                                           p->vslot[(wi - 1u) % 3u], wb, 1);
                (void)q4_dma_link_1d(p->dma, 0u, 1u,
                                     p->vslot[(wi + 1u) % 3u],
                                     p->gdn_s_base + (size_t)(wi + 1u) * wb,
                                     wb, 1);
            } else if (do_wr) {
                (void)q4_dma_copy_async_1d(p->dma, 0u,
                                           p->gdn_s_base + (size_t)(wi - 1u) * wb,
                                           p->vslot[(wi - 1u) % 3u], wb, 1);
            } else if (do_rd) {
                (void)q4_dma_copy_async_1d(p->dma, 1u,
                                           p->vslot[(wi + 1u) % 3u],
                                           p->gdn_s_base + (size_t)(wi + 1u) * wb,
                                           wb, 1);
            }
            if (n_other > 0u) {
                __atomic_store_n(&p->go_seq, seq, __ATOMIC_RELEASE);
            }
        } else {
            while (__atomic_load_n(&p->go_seq, __ATOMIC_ACQUIRE) < seq) {
                __asm__ volatile("pause(#4)" ::: "memory");
            }
        }

        const uint32_t gh_base = wi * Q4_DN_COMMIT_HEADS;
        float *s_wave = (float *)p->vslot[wi % 3u];
        for (uint32_t hi = wid; hi < Q4_DN_COMMIT_HEADS; hi += nw) {
            const uint32_t gh      = gh_base + hi;
            const uint32_t gslot   = gh >> 5;
            const uint32_t vh      = gh & 31u;
            const uint32_t qh      = p->grouped ? (vh >> 1) : (vh & 15u);
            const size_t   kv_base = (size_t)gslot * p->max_k * 6144u;
            const size_t   gb_base = (size_t)gslot * p->max_k * 64u;
            float *S = s_wave + (size_t)hi * (128u * 128u);
            dn_head_step_path_f32(S, p->n_keep, p->win_path,
                                  p->kv_norm + kv_base, 6144u,
                                  qh * 128u, 2048u + vh * 128u,
                                  p->gb + gb_base, 64u, vh,
                                  p->gb + gb_base, 64u, 32u + vh, 0);
        }

        if (n_other > 0u) {
            if (wid == 0u) {
                const uint32_t need = seq * n_other;
                while (__atomic_load_n(&p->done_cnt, __ATOMIC_ACQUIRE) < need) {
                    __asm__ volatile("pause(#4)" ::: "memory");
                }
            } else {
                (void)__atomic_fetch_add(&p->done_cnt, 1u, __ATOMIC_RELEASE);
            }
        }
    }

    if (wid == 0u) {
        (void)q4_dma_wait_all(p->dma);
        (void)q4_dma_copy_async_1d(p->dma, 0u,
                                   p->gdn_s_base + (size_t)(nw_tot - 1u) * wb,
                                   p->vslot[(nw_tot - 1u) % 3u], wb, 1);
        (void)q4_dma_wait_all(p->dma);
    }
}
#endif

int q4_deltanet_commit_ex(q4_engine_ctx_t *ctx, uint32_t n_keep, const uint8_t *win_path) {
    if (!ctx || !ctx->state || !ctx->shadow.active || n_keep > ctx->shadow.batch_k) {
        return Q4_ERR_INVALID_ARG;
    }
    if (n_keep == 0u) return Q4_OK;
    const int grouped = (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_GDN_PAIR_GROUPED)) ? 1 : 0;
    const size_t layer_s_bytes = (size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(float);

#ifdef __hexagon__
    if (ctx->state->gdn_state_dtype == 0u && !ctx->shadow_was_ref && !ctx->dma_busy_moe &&
        ctx->state->gdn_s_vaddr != 0ULL && ctx->shadow.gdn_kv_norm && ctx->shadow.gdn_gb) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        const uint32_t wave_bytes = Q4_DN_COMMIT_HEADS * 128u * 128u * (uint32_t)sizeof(float);
        uint8_t *gdn_s_base = (uint8_t *)(uintptr_t)ctx->state->gdn_s_vaddr;
        if (vtcm && dma && dma->udma_enabled && vtcm->gdn.s_tile &&
            vtcm->gdn.s_tile_bytes >= 3u * wave_bytes &&
            ((uintptr_t)vtcm->gdn.s_tile & 127u) == 0u &&
            ((uintptr_t)gdn_s_base & 127u) == 0u) {
            q4_vtcm_preload_drain(ctx);
            for (uint32_t gslot = 0u; gslot < Q4_GDN_LAYERS; gslot++) {
                const uint32_t gbit = 1u << gslot;
                if (ctx->gdn_s_l2_dirty & gbit) {
                    q4_dcache_flush_inv(gdn_s_base + (size_t)gslot * layer_s_bytes, layer_s_bytes);
                    ctx->gdn_s_l2_dirty &= ~gbit;
                }
                float *chist = (float *)(uintptr_t)ctx->state->gdn_conv_vaddr
                               + (size_t)gslot * 3u * Q4_GDN_QKV_DIM;
                const float *qkv = ctx->shadow.gdn_qkv + (size_t)gslot * ctx->shadow.max_k * 8192u;
                dn_commit_conv_hist_path(chist, qkv, n_keep, win_path);
            }
            if (q4_dma_copy_async_1d(dma, 0u, vtcm->gdn.s_tile, gdn_s_base, wave_bytes, 1) == Q4_OK) {
                dn_commit_pipe_t cp;
                cp.dma        = dma;
                cp.vslot[0]   = vtcm->gdn.s_tile;
                cp.vslot[1]   = vtcm->gdn.s_tile + wave_bytes;
                cp.vslot[2]   = vtcm->gdn.s_tile + 2u * wave_bytes;
                cp.gdn_s_base = gdn_s_base;
                cp.kv_norm    = ctx->shadow.gdn_kv_norm;
                cp.gb         = ctx->shadow.gdn_gb;
                cp.win_path   = win_path;
                cp.max_k      = ctx->shadow.max_k;
                cp.n_keep     = n_keep;
                cp.wave_bytes = wave_bytes;
                cp.n_waves    = (Q4_GDN_LAYERS * Q4_GDN_HEADS_V) / Q4_DN_COMMIT_HEADS; /* 120 (v81) or 160 (v79) */
                cp.grouped    = grouped;
                cp.go_seq     = 0u;
                cp.done_cnt   = 0u;
                q4_pool_dispatch(ctx->sess, dn_commit_wave_pipe_worker, &cp);
                ctx->gdn_s_dma_written |= ((1u << Q4_GDN_LAYERS) - 1u);
                return Q4_OK;
            }
        }
    }
#endif

    float *s_tmp_pool = NULL;
    if (ctx->state->gdn_state_dtype == 1u) {
        uint32_t nw = q4_session_n_workers(ctx->sess);
        s_tmp_pool = (float *)malloc((size_t)nw * 128u * 128u * sizeof(float));
        if (!s_tmp_pool) return Q4_ERR_INTERNAL;
    }
    for (uint32_t gslot = 0u; gslot < Q4_GDN_LAYERS; gslot++) {
        const uint32_t gbit = 1u << gslot;
        if (ctx->state->gdn_state_dtype == 0u && (ctx->gdn_s_dma_written & gbit)) {
            uint8_t *lp = (uint8_t *)(uintptr_t)ctx->state->gdn_s_vaddr + (size_t)gslot * layer_s_bytes;
            q4_dcache_invalidate(lp, layer_s_bytes);
            ctx->gdn_s_dma_written &= ~gbit;
        }
        float *chist = (float *)(uintptr_t)ctx->state->gdn_conv_vaddr
                       + (size_t)gslot * 3u * Q4_GDN_QKV_DIM;
        const float *qkv = ctx->shadow.gdn_qkv + (size_t)gslot * ctx->shadow.max_k * 8192u;
        dn_commit_conv_hist_path(chist, qkv, n_keep, win_path);

        dn_commit_job_t cj = { ctx, gslot, n_keep, win_path, grouped, s_tmp_pool };
        q4_pool_dispatch(ctx->sess, dn_commit_worker, &cj);
        if (ctx->state->gdn_state_dtype == 0u) {
            ctx->gdn_s_l2_dirty |= gbit;
        }
    }
    free(s_tmp_pool);
    return Q4_OK;
}

int q4_deltanet_commit(q4_engine_ctx_t *ctx, uint32_t n_keep) {
    return q4_deltanet_commit_ex(ctx, n_keep, NULL);
}

/* Wave-6 P1: Advance one Core GDN layer's pre-step FP32 snapshot by 1 token from ctx->shadow
 * (used for VERIFY_NOMUT K=2..8 per-token extra-pass replay under commit_p1!). */
typedef struct {
    float       *snap_s;
    const float *kv_tok; /* [6144]: k_norm[0..2047], v_silu[2048..6143] */
    const float *gb_tok; /* [64]: g_exp[0..31], beta[32..63] */
    int          grouped;
    int          use_ref;
} dn_adv1_job_t;

static void dn_adv1_worker(void *arg, uint32_t wid, uint32_t nw) {
    const dn_adv1_job_t *j = (const dn_adv1_job_t *)arg;
    const uint32_t per = (Q4_GDN_HEADS_V + nw - 1u) / nw;
    const uint32_t h0  = wid * per;
    if (h0 >= Q4_GDN_HEADS_V) return;
    const uint32_t h1  = (h0 + per < Q4_GDN_HEADS_V) ? (h0 + per) : Q4_GDN_HEADS_V;
    for (uint32_t vh = h0; vh < h1; vh++) {
        uint32_t qh = j->grouped ? (vh >> 1) : (vh & 15u);
        float *S = j->snap_s + (size_t)vh * (128u * 128u);
        dn_head_step_f32(S, NULL,
                         j->kv_tok + (size_t)qh * 128u,
                         j->kv_tok + 2048u + (size_t)vh * 128u,
                         j->gb_tok[vh], j->gb_tok[32u + vh], NULL, j->use_ref);
    }
}

void q4_deltanet_advance_snap_1tok(q4_engine_ctx_t *ctx, uint32_t layer_id, uint32_t tok_idx,
                                   float *snap_s, float *snap_conv, int use_ref) {
    if (!ctx || !snap_s || !snap_conv || layer_id >= Q4_TRUNK_LAYERS) return;
    int8_t gslot_i = ctx->gdn_slot[layer_id];
    if (gslot_i < 0 || !ctx->shadow.active || tok_idx >= ctx->shadow.batch_k) return;
    const uint32_t gslot = (uint32_t)gslot_i;
    const int grouped = (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_GDN_PAIR_GROUPED)) ? 1 : 0;

    const float *qkv_tok = ctx->shadow.gdn_qkv
                           + ((size_t)gslot * ctx->shadow.max_k + tok_idx) * 8192u;
    dn_commit_conv_hist(snap_conv, qkv_tok, 1u);

    dn_adv1_job_t aj;
    aj.snap_s  = snap_s;
    aj.kv_tok  = ctx->shadow.gdn_kv_norm + ((size_t)gslot * ctx->shadow.max_k + tok_idx) * 6144u;
    aj.gb_tok  = ctx->shadow.gdn_gb      + ((size_t)gslot * ctx->shadow.max_k + tok_idx) * 64u;
    aj.grouped = grouped;
    aj.use_ref = use_ref;
    q4_pool_dispatch(ctx->sess, dn_adv1_worker, &aj);
}
