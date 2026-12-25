/* SPDX-License-Identifier: Apache-2.0 */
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
#include "q4_fitq_v81.h"
#include "q4_treewy_gdn.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef __hexagon__
#include <hexagon_types.h>
#include <hexagon_protos.h>
#ifndef Q4_SIM_BENCH
#include <HAP_perf.h>
#endif
#endif

/* Clean linkage bridge: strong on Hexagon cDSP and full host-ref builds; weak on
 * standalone CI host-ref/fuzz TUs that link deltanet_hmx.c without q4_treewy_gdn.c. */
#if defined(__hexagon__) || defined(Q4_TREEWY_LINKED)
#define DN_TREEWY_STRONG_LINK 1
#elif defined(__GNUC__) || defined(__clang__)
#define DN_TREEWY_STRONG_LINK 0
extern int q4_treewy_build_topo(const uint8_t *parent, uint32_t k,
                                q4_treewy_topo_t *out_topo) __attribute__((weak));
extern int q4_treewy_build_linear_topo(uint32_t k,
                                       q4_treewy_topo_t *out_topo) __attribute__((weak));
extern int q4_treewy_verify_head_f32(const float *S0, const q4_treewy_topo_t *topo,
                                     const float *q, uint32_t q_stride,
                                     const float *k, uint32_t k_stride,
                                     const float *v, uint32_t v_stride,
                                     const float *g_exp, uint32_t g_stride,
                                     const float *beta, uint32_t b_stride,
                                     float out_scale, float *o_out, uint32_t o_stride,
                                     float *v_tilde_out, q4_treewy_scratch_t *scratch,
                                     q4_treewy_stats_t *out_stats) __attribute__((weak));
#else
#define DN_TREEWY_STRONG_LINK 1
#endif

static inline int dn_treewy_is_linked(void) {
#if DN_TREEWY_STRONG_LINK
    return 1;
#else
    typedef int (*tw_verify_fn_t)(const float *, const q4_treewy_topo_t *,
                                  const float *, uint32_t, const float *, uint32_t,
                                  const float *, uint32_t, const float *, uint32_t,
                                  const float *, uint32_t, float, float *, uint32_t,
                                  float *, q4_treewy_scratch_t *, q4_treewy_stats_t *);
    tw_verify_fn_t fn_v = q4_treewy_verify_head_f32;
    return (fn_v != NULL) ? 1 : 0;
#endif
}

static int dn_treewy_build_topo_safe(const uint8_t *parent, uint32_t k,
                                     q4_treewy_topo_t *out_topo) {
#if DN_TREEWY_STRONG_LINK
    return q4_treewy_build_topo(parent, k, out_topo);
#else
    typedef int (*tw_topo_fn_t)(const uint8_t *, uint32_t, q4_treewy_topo_t *);
    tw_topo_fn_t fn_t = q4_treewy_build_topo;
    return fn_t ? fn_t(parent, k, out_topo) : Q4_TREEWY_ERR_BAD_TREE;
#endif
}

static int dn_treewy_build_linear_safe(uint32_t k, q4_treewy_topo_t *out_topo) {
#if DN_TREEWY_STRONG_LINK
    return q4_treewy_build_linear_topo(k, out_topo);
#else
    typedef int (*tw_lin_fn_t)(uint32_t, q4_treewy_topo_t *);
    tw_lin_fn_t fn_l = q4_treewy_build_linear_topo;
    return fn_l ? fn_l(k, out_topo) : Q4_TREEWY_ERR_BAD_TREE;
#endif
}

static int dn_treewy_verify_head_safe(const float *S0, const q4_treewy_topo_t *topo,
                                      const float *q, uint32_t q_stride,
                                      const float *k, uint32_t k_stride,
                                      const float *v, uint32_t v_stride,
                                      const float *g_exp, uint32_t g_stride,
                                      const float *beta, uint32_t b_stride,
                                      float out_scale, float *o_out, uint32_t o_stride,
                                      float *v_tilde_out, q4_treewy_scratch_t *scratch,
                                      q4_treewy_stats_t *out_stats) {
#if DN_TREEWY_STRONG_LINK
    return q4_treewy_verify_head_f32(S0, topo, q, q_stride, k, k_stride, v, v_stride,
                                     g_exp, g_stride, beta, b_stride, out_scale,
                                     o_out, o_stride, v_tilde_out, scratch, out_stats);
#else
    typedef int (*tw_verify_fn_t)(const float *, const q4_treewy_topo_t *,
                                  const float *, uint32_t, const float *, uint32_t,
                                  const float *, uint32_t, const float *, uint32_t,
                                  const float *, uint32_t, float, float *, uint32_t,
                                  float *, q4_treewy_scratch_t *, q4_treewy_stats_t *);
    tw_verify_fn_t fn_v = q4_treewy_verify_head_f32;
    return fn_v ? fn_v(S0, topo, q, q_stride, k, k_stride, v, v_stride,
                       g_exp, g_stride, beta, b_stride, out_scale,
                       o_out, o_stride, v_tilde_out, scratch, out_stats)
                : Q4_TREEWY_ERR_INVALID_ARG;
#endif
}

static void *dn_alloc_aligned_128(size_t bytes) {
    if (bytes == 0u) bytes = 128u;
    size_t sz = (bytes + 127u) & ~(size_t)127u;
#ifdef __hexagon__
    return memalign(128u, sz);
#else
    void *p = NULL;
    if (posix_memalign(&p, 128u, sz) != 0) return NULL;
    return p;
#endif
}

static size_t dn_treewy_scratch_stride_bytes(void) {
    return (sizeof(q4_treewy_scratch_t) + 127u) & ~(size_t)127u;
}

static inline uint64_t dn_read_time_us(void) {
#if defined(__hexagon__) && !defined(Q4_SIM_BENCH)
    return HAP_perf_get_time_us();
#else
    return 0ULL;
#endif
}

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
#ifdef __hexagon__
        if ((((uintptr_t)p | (uintptr_t)dst) & 127u) == 0u) {
            q4_hvx_f16_to_f32_v81(p, dst, (uint32_t)head_elems);
            return;
        }
#endif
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
#ifdef __hexagon__
        if ((((uintptr_t)src | (uintptr_t)p) & 127u) == 0u) {
            (void)q4_hvx_f32_to_f16_clamp_maxabs_v81(src, p, (uint32_t)head_elems);
            return;
        }
#endif
        for (size_t i = 0; i < head_elems; i++) p[i] = q4_f32_to_f16_bits(src[i]);
    } else {
        float *p = (float *)(uintptr_t)st->gdn_s_vaddr + idx;
        memcpy(p, src, head_elems * sizeof(float));
    }
}

/* Wave 3C-2 (D1a): Zero-malloc in-place FP16 [0..1 MiB) -> FP32 [0..2 MiB) expansion for
 * transparent Hexagon gdn_s_f16_packed layers before export / fallback / debug / overflow. */
void q4_deltanet_materialize_s_f32(q4_engine_ctx_t *ctx, uint32_t layer_mask) {
    if (!ctx || !ctx->state || ctx->state->gdn_state_dtype != 0u || !ctx->state->gdn_s_vaddr) return;
    const uint32_t todo = ctx->gdn_s_f16_packed & layer_mask;
    if (todo == 0u) return;

    const size_t head_elems = 128u * 128u;
    const size_t f16_bytes  = (size_t)Q4_GDN_HEADS_V * head_elems * sizeof(uint16_t);
    const size_t f32_bytes  = (size_t)Q4_GDN_HEADS_V * head_elems * sizeof(float);
    uint8_t *base = (uint8_t *)(uintptr_t)ctx->state->gdn_s_vaddr;

    for (uint32_t g = 0u; g < Q4_GDN_LAYERS; ++g) {
        const uint32_t gbit = 1u << g;
        if ((todo & gbit) == 0u) continue;
        uint8_t  *lp  = base + (size_t)g * f32_bytes;
        uint16_t *p16 = (uint16_t *)lp;
        float    *p32 = (float *)lp;
        if (ctx->gdn_s_dma_written & gbit) {
            q4_dcache_invalidate(lp, f16_bytes);
            ctx->gdn_s_dma_written &= ~gbit;
        }
#ifdef __hexagon__
        if (((uintptr_t)lp & 127u) == 0u) {
            /* Heads 31..1: [h*32KiB..(h+1)*32KiB) -> [h*64KiB..(h+1)*64KiB), strictly disjoint! */
            for (uint32_t vh = Q4_GDN_HEADS_V; vh > 1u; --vh) {
                const uint32_t h = vh - 1u;
                q4_hvx_f16_to_f32_v81(p16 + (size_t)h * head_elems,
                                      p32 + (size_t)h * head_elems,
                                      (uint32_t)head_elems);
            }
            /* Head 0: binary-halve [8192..16384), [4096..8192), ..., [64..128) (all disjoint & 128B aligned!). */
            for (uint32_t off = 8192u; off >= 64u; off >>= 1) {
                q4_hvx_f16_to_f32_v81(p16 + off, p32 + off, off);
            }
            uint16_t h0_lo[64] __attribute__((aligned(128)));
            memcpy(h0_lo, p16, sizeof(h0_lo));
            q4_hvx_f16_to_f32_v81(h0_lo, p32, 64u);
        } else
#endif
        {
            const size_t total_el = (size_t)Q4_GDN_HEADS_V * head_elems;
            for (size_t i = total_el; i > 0u; --i) {
                p32[i - 1u] = q4_f16_to_f32_bits(p16[i - 1u]);
            }
        }
        ctx->gdn_s_f16_packed &= ~gbit;
        ctx->gdn_s_l2_dirty   |=  gbit;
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

static void dn_commit_conv_hist_f16(float *chist, const uint16_t *qkv_f16,
                                    uint32_t qkv_stride_h, uint32_t n_keep) {
    const uint32_t C = Q4_GDN_QKV_DIM; /* 8192 */
    if (!chist || !qkv_f16 || n_keep == 0u) return;
    uint32_t src_off = 0u, dst_off = 0u, cnt = 3u;
    if (n_keep >= 3u) {
        src_off = n_keep - 3u;
        dst_off = 0u;
        cnt     = 3u;
    } else {
        const uint32_t keep = 3u - n_keep;
        memmove(chist, chist + (size_t)n_keep * C, (size_t)keep * C * sizeof(float));
        src_off = 0u;
        dst_off = keep;
        cnt     = n_keep;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint16_t *src = qkv_f16 + (size_t)(src_off + i) * qkv_stride_h;
        float          *dst = chist   + (size_t)(dst_off + i) * C;
#ifdef __hexagon__
        q4_hvx_f16_to_f32_v81(src, dst, C);
#else
        for (uint32_t d = 0u; d < C; ++d) dst[d] = q4_f16_to_f32_bits(src[d]);
#endif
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
    const q4_treewy_topo_t *tw_topo;       /* V8 TreeWY: non-NULL during K=2..16 non-mutating verify */
    uint8_t                *tw_scratch_pool;/* [tw_scratch_slots, tw_scratch_stride] 128B-aligned */
    uint32_t                tw_scratch_stride;
    uint32_t                tw_scratch_slots;
    int32_t                 tw_err;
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

/* Wave-14C-2 + v2.0 + EG-B3: Exact general ancestor-closed K<=8 tree per-head recurrence
 * (0-ULP linear parity for ANY rooted tree via light-first DFS schedule tr->dfs_ord[], proven
 * fork-stack depth <= 2 for all K <= 14 -> 0 extra VTCM!). Uses fused dual-dot S steps along
 * non-leaf tree edges and zero-write read-only S shortcuts on leaf nodes! */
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
#ifdef __hexagon__
    if (!use_ref && ((uintptr_t)S & 127u) == 0u &&
        (!fork_s0 || ((uintptr_t)fork_s0 & 127u) == 0u) &&
        (!fork_s1 || ((uintptr_t)fork_s1 & 127u) == 0u) &&
        (o_out == NULL || ((((uintptr_t)(o_out + o_off) | (o_stride * sizeof(float))) & 127u) == 0u))) {
        const float scale = 1.0f / sqrtf(128.0f);
        float kv[128]    __attribute__((aligned(128)));
        float delta[128] __attribute__((aligned(128)));
        float sq[128]    __attribute__((aligned(128)));
        int kv_valid = 0;
        uint8_t cur_state_node = 0xFFu;
        for (uint32_t step = 0u; step < K; step++) {
            const uint32_t t = (uint32_t)tr->dfs_ord[step];
            const float *ht = h_norm + (size_t)t * tok_stride;
            const float *q  = o_out ? (ht + q_off) : NULL;
            const float *k  = ht + k_off;
            const float *v  = ht + v_off;
            const float  gt = g_exp[(size_t)t * g_stride + g_off];
            const float  bt = beta[(size_t)t * b_stride + b_off];
            float       *ot = o_out ? (o_out + (size_t)t * o_stride + o_off) : NULL;
            const int is_leaf = (tr->out_deg[t] == 0u) ? 1 : 0;
            float *S_use = S;

            if (step > 0u && tr->parent[t] != cur_state_node) {
                if (sp == 0u || f_node[sp - 1u] != tr->parent[t]) return;
                float *src_f = f_buf[sp - 1u];
                if (is_leaf) {
                    /* Read-only leaf directly from fork buffer (0 64 KiB restore copy!). */
                    S_use = src_f;
                } else {
                    q4_hvx_copy_64k_v81(S, src_f);
                    cur_state_node = tr->parent[t];
                }
                if (--f_rem[sp - 1u] == 0u) sp--;
                kv_valid = 0;
            }

            if (!kv_valid) {
                q4_hvx_gdn_kv_f32_v81(S_use, k, kv);
            }
            if (((uintptr_t)v & 127u) == 0u) {
                memcpy(delta, kv, sizeof(delta));
                q4_hvx_vec_scale_axpy_f32_v81(delta, v, -gt, 1.0f, 128u);
                q4_hvx_vec_scale_f32_v81(delta, bt, 128u);
            } else {
                for (uint32_t c = 0u; c < 128u; c++) {
                    delta[c] = (v[c] - gt * kv[c]) * bt;
                }
            }

            if (is_leaf) {
                /* Leaf node in non-mutating tree verify: skip S writeback completely! */
                if (ot && q) {
                    q4_hvx_gdn_kv_f32_v81(S_use, q, sq);
                    float kq = (((uintptr_t)k | (uintptr_t)q) & 127u) == 0u
                             ? q4_hvx_dot_f32_f32_v81(k, q, 128u) : 0.0f;
                    if ((((uintptr_t)k | (uintptr_t)q) & 127u) != 0u) {
                        for (uint32_t d = 0u; d < 128u; d++) kq += k[d] * q[d];
                    }
                    q4_hvx_vec_scale_axpy_f32_v81(sq, delta, gt, kq, 128u);
                    q4_hvx_vec_scale_f32_v81(sq, scale, 128u);
                    memcpy(ot, sq, sizeof(sq));
                }
                /* Force next sibling/backtrack to pop parent's fork slot and keep f_rem in sync. */
                cur_state_node = 0xFEu;
                kv_valid = 0;
            } else {
                const uint32_t next_t = (step + 1u < K) ? (uint32_t)tr->dfs_ord[step + 1u] : 0u;
                const int next_is_child = (step + 1u < K && tr->parent[next_t] == (uint8_t)t) ? 1 : 0;
                if (next_is_child) {
                    const float *k_next = h_norm + (size_t)next_t * tok_stride + k_off;
                    q4_hvx_gdn_state_step_dual_f32_v81(S, q, k, delta, gt, ot, k_next, kv);
                    kv_valid = 1;
                } else {
                    q4_hvx_gdn_state_step_f32_v81(S, q, k, delta, gt, ot);
                    kv_valid = 0;
                }
                cur_state_node = (uint8_t)t;
                if (tr->out_deg[t] >= 2u && sp < 2u) {
                    q4_hvx_copy_64k_v81(f_buf[sp], S);
                    f_node[sp] = (uint8_t)t;
                    f_rem[sp]  = (uint8_t)(tr->out_deg[t] - 1u);
                    sp++;
                }
            }
        }
        return;
    }
#endif
    uint8_t cur_state_node = 0xFFu;
    for (uint32_t step = 0u; step < K; step++) {
        const uint32_t t = (uint32_t)tr->dfs_ord[step];
        if (step > 0u && tr->parent[t] != cur_state_node) {
            if (sp == 0u || f_node[sp - 1u] != tr->parent[t]) return;
            float *src_f = f_buf[sp - 1u];
            memcpy(S, src_f, 128u * 128u * sizeof(float));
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
        cur_state_node = (uint8_t)t;
        if (tr->out_deg[t] >= 2u && sp < 2u) {
            float *dst_f = f_buf[sp];
            memcpy(dst_f, S, 128u * 128u * sizeof(float));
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

/* V8 TreeWY Fail-Closed Sequential Fallback:
 * Exact non-mutating sequential GDN replay for ANY valid rooted tree topology K in [1..16]
 * (linear chain OR branching MFD 1+3x5 tree). Uses at most ONE 64 KiB temporary state copy
 * `S_cur` (never mutates `S0`, requires 0 fork_slot VTCM, and uses 128B HVX copy on Hexagon
 * so VTCM->DDR staging incurs 0 scalar-VTCM stalls!). */
static __attribute__((noinline)) int dn_head_verify_topo_seq_fallback_f32(
        const float *S0, float *S_cur_opt,
        const q4_treewy_topo_t *topo,
        const float *h_norm, size_t tok_stride,
        uint32_t q_off, uint32_t k_off, uint32_t v_off,
        const float *g_exp, uint32_t g_stride, uint32_t g_off,
        const float *beta, uint32_t b_stride, uint32_t b_off,
        float *o_out, size_t o_stride, uint32_t o_off,
        int use_ref) {
    if (!S0 || !topo || topo->k == 0u || topo->k > Q4_TREEWY_MAX_K) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t K = (uint32_t)topo->k;
    float *S_cur = S_cur_opt;
    int owns_s = 0;
    if (!S_cur) {
        S_cur = (float *)dn_alloc_aligned_128(128u * 128u * sizeof(float));
        if (!S_cur) return Q4_ERR_INTERNAL;
        owns_s = 1;
    }

    if (topo->n_forks == 0u) {
#ifdef __hexagon__
        if ((((uintptr_t)S_cur | (uintptr_t)S0) & 127u) == 0u) {
            q4_hvx_copy_64k_v81(S_cur, S0);
        } else
#endif
        {
            memcpy(S_cur, S0, 128u * 128u * sizeof(float));
        }
        dn_head_step_seq_f32(S_cur, K, h_norm, tok_stride, q_off, k_off, v_off,
                             g_exp, g_stride, g_off, beta, b_stride, b_off,
                             o_out, o_stride, o_off, use_ref);
        if (owns_s) free(S_cur);
        return Q4_OK;
    }

    uint8_t computed[Q4_TREEWY_MAX_K];
    uint8_t rev_path[Q4_TREEWY_MAX_K];
    memset(computed, 0, sizeof(computed));
    for (uint32_t leaf = 0u; leaf < K; ++leaf) {
        if (topo->out_deg[leaf] != 0u) continue;
        uint32_t plen = 0u;
        uint8_t cur = (uint8_t)leaf;
        while (cur != Q4_TREEWY_NO_PARENT && plen < Q4_TREEWY_MAX_K) {
            rev_path[plen++] = cur;
            if (cur == 0u) break;
            if (topo->parent[cur] >= cur) {
                if (owns_s) free(S_cur);
                return Q4_ERR_INVALID_ARG;
            }
            cur = topo->parent[cur];
        }
        if (plen == 0u || rev_path[plen - 1u] != 0u) {
            if (owns_s) free(S_cur);
            return Q4_ERR_INVALID_ARG;
        }
#ifdef __hexagon__
        if ((((uintptr_t)S_cur | (uintptr_t)S0) & 127u) == 0u) {
            q4_hvx_copy_64k_v81(S_cur, S0);
        } else
#endif
        {
            memcpy(S_cur, S0, 128u * 128u * sizeof(float));
        }
        for (uint32_t s = 0u; s < plen; ++s) {
            const uint32_t t = (uint32_t)rev_path[plen - 1u - s];
            const float *ht = h_norm + (size_t)t * tok_stride;
            const int need_o = (o_out != NULL && computed[t] == 0u) ? 1 : 0;
            float *ot = need_o ? (o_out + (size_t)t * o_stride + o_off) : NULL;
            dn_head_step_f32(S_cur, need_o ? (ht + q_off) : NULL, ht + k_off, ht + v_off,
                             g_exp[(size_t)t * g_stride + g_off],
                             beta[(size_t)t * b_stride + b_off],
                             ot, use_ref);
            computed[t] = 1u;
        }
    }
    if (owns_s) free(S_cur);
    return Q4_OK;
}

/* V8 Live TreeWY Single-Head Verifier with Strict Alignment, Budget & NaN/Inf Fail-Closed Guard:
 *   1. Verifies scratch != NULL, 128B-aligned, and scratch_bytes >= sizeof(q4_treewy_scratch_t).
 *   2. Verifies pre-call finiteness of q, k, v, beta and exact decay domain g in [0, 1]
 *      (prevents silent NaN/Inf clamping in TreeWY and matches dn_head_step_f32 verbatim).
 *   3. Calls q4_treewy_verify_head_f32 (1 read / 0 writes of S0, <= 8 KiB/head V_tilde).
 *   4. Verifies post-call finiteness of ALL outputs and V_tilde (catches NaN/Inf in S0 or
 *      triangular solve overflow).
 *   5. On ANY check failure (or use_ref != 0), fails closed cleanly to exact sequential
 *      deltanet_hmx (`dn_head_verify_topo_seq_fallback_f32`) with S0 100% untouched. */
static __attribute__((noinline)) int dn_head_verify_treewy_checked_f32(
        const float *S0, float *S_cur_opt,
        const q4_treewy_topo_t *topo,
        const float *h_norm, size_t tok_stride,
        uint32_t q_off, uint32_t k_off, uint32_t v_off,
        const float *g_exp, uint32_t g_stride, uint32_t g_off,
        const float *beta, uint32_t b_stride, uint32_t b_off,
        float *o_out, size_t o_stride, uint32_t o_off,
        q4_treewy_scratch_t *scratch, size_t scratch_bytes,
        int use_ref, q4_deltanet_treewy_diag_t *diag) {
    if (!S0 || !topo || !h_norm || !g_exp || !beta ||
        topo->k == 0u || topo->k > Q4_TREEWY_MAX_K) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t K = (uint32_t)topo->k;

    if (use_ref || K < 2u || !dn_treewy_is_linked()) {
        if (diag) diag->heads_fallback++;
        return dn_head_verify_topo_seq_fallback_f32(
            S0, S_cur_opt, topo, h_norm, tok_stride, q_off, k_off, v_off,
            g_exp, g_stride, g_off, beta, b_stride, b_off,
            o_out, o_stride, o_off, use_ref);
    }

    /* Strict scratch alignment & byte budget check (fail-closed, never risk HVX vmem masking!). */
    if (!scratch || scratch_bytes < sizeof(q4_treewy_scratch_t) ||
        (((uintptr_t)scratch & 127u) != 0u)) {
        if (diag) {
            diag->scratch_reject++;
            diag->heads_fallback++;
        }
        return dn_head_verify_topo_seq_fallback_f32(
            S0, S_cur_opt, topo, h_norm, tok_stride, q_off, k_off, v_off,
            g_exp, g_stride, g_off, beta, b_stride, b_off,
            o_out, o_stride, o_off, use_ref);
    }

    /* Pre-call fail-closed NaN/Inf & decay-domain validation (zero silent NaN->0 clamping!). */
    int inputs_ok = 1;
    for (uint32_t t = 0u; t < K && inputs_ok; ++t) {
        const float gt = g_exp[(size_t)t * g_stride + g_off];
        const float bt = beta[(size_t)t * b_stride + b_off];
        if (!isfinite(gt) || gt < 0.0f || gt > 1.0f || !isfinite(bt)) {
            inputs_ok = 0;
            break;
        }
        const float *ht = h_norm + (size_t)t * tok_stride;
        const float *qt = o_out ? (ht + q_off) : NULL;
        const float *kt = ht + k_off;
        const float *vt = ht + v_off;
        for (uint32_t d = 0u; d < 128u; ++d) {
            if (!isfinite(kt[d]) || !isfinite(vt[d]) || (qt && !isfinite(qt[d]))) {
                inputs_ok = 0;
                break;
            }
        }
    }
    if (!inputs_ok) {
        if (diag) {
            diag->nonfinite_in++;
            diag->heads_fallback++;
        }
        return dn_head_verify_topo_seq_fallback_f32(
            S0, S_cur_opt, topo, h_norm, tok_stride, q_off, k_off, v_off,
            g_exp, g_stride, g_off, beta, b_stride, b_off,
            o_out, o_stride, o_off, 1);
    }

    int tw_rc = dn_treewy_verify_head_safe(
        S0, topo,
        o_out ? (h_norm + q_off) : NULL, (uint32_t)tok_stride,
        h_norm + k_off, (uint32_t)tok_stride,
        h_norm + v_off, (uint32_t)tok_stride,
        g_exp + g_off, g_stride,
        beta + b_off, b_stride,
        0.0f,
        o_out ? (o_out + o_off) : NULL, o_out ? (uint32_t)o_stride : 0u,
        NULL, scratch, NULL);

    int outputs_ok = (tw_rc == Q4_TREEWY_OK) ? 1 : 0;
    if (outputs_ok) {
        for (uint32_t t = 0u; t < K && outputs_ok; ++t) {
            const float *vtr = scratch->v_tilde[t];
            const float *otr = o_out ? (o_out + (size_t)t * o_stride + o_off) : NULL;
            for (uint32_t d = 0u; d < 128u; ++d) {
                if (!isfinite(vtr[d]) || (otr && !isfinite(otr[d]))) {
                    outputs_ok = 0;
                    break;
                }
            }
        }
    }
    if (!outputs_ok) {
        if (diag) {
            if (tw_rc == Q4_TREEWY_OK) diag->nonfinite_out++;
            diag->heads_fallback++;
        }
        return dn_head_verify_topo_seq_fallback_f32(
            S0, S_cur_opt, topo, h_norm, tok_stride, q_off, k_off, v_off,
            g_exp, g_stride, g_off, beta, b_stride, b_off,
            o_out, o_stride, o_off, 1);
    }

    if (diag) {
        diag->heads_treewy++;
        diag->scratch_bytes = (uint32_t)dn_treewy_scratch_stride_bytes();
    }
    return Q4_OK;
}

int q4_deltanet_treewy_verify_heads_f32(const float *S_heads,
                                        uint32_t n_heads_v,
                                        int grouped_heads,
                                        const q4_treewy_topo_t *topo,
                                        const float *h_norm,
                                        uint32_t tok_stride,
                                        const float *g_exp,
                                        uint32_t g_stride,
                                        const float *beta,
                                        uint32_t b_stride,
                                        float *o_out,
                                        uint32_t o_stride,
                                        q4_treewy_scratch_t *scratch,
                                        size_t scratch_bytes,
                                        int use_ref,
                                        q4_deltanet_treewy_diag_t *out_diag) {
    if (out_diag) memset(out_diag, 0, sizeof(*out_diag));
    if (!S_heads || !topo || !h_norm || !g_exp || !beta ||
        n_heads_v == 0u || n_heads_v > Q4_GDN_HEADS_V ||
        topo->k == 0u || topo->k > Q4_TREEWY_MAX_K ||
        tok_stride < 4096u + n_heads_v * 128u ||
        g_stride < n_heads_v || b_stride < n_heads_v ||
        (o_out != NULL && o_stride < n_heads_v * 128u)) {
        return Q4_ERR_INVALID_ARG;
    }
    q4_deltanet_treewy_diag_t local_diag;
    memset(&local_diag, 0, sizeof(local_diag));
    float *s_fallback_tmp = NULL;
    int rc = Q4_OK;
    for (uint32_t vh = 0u; vh < n_heads_v; ++vh) {
        const uint32_t qh = grouped_heads ? (vh >> 1) : (vh & 15u);
        const float *S0 = S_heads + (size_t)vh * (128u * 128u);
        /* Lazily allocate ONE reusable 64 KiB fallback buffer only if needed. */
        if ((use_ref || !scratch || scratch_bytes < sizeof(q4_treewy_scratch_t) ||
             (((uintptr_t)scratch & 127u) != 0u)) && !s_fallback_tmp) {
            s_fallback_tmp = (float *)dn_alloc_aligned_128(128u * 128u * sizeof(float));
        }
        int hrc = dn_head_verify_treewy_checked_f32(
            S0, s_fallback_tmp, topo,
            h_norm, tok_stride,
            qh * 128u, 2048u + qh * 128u, 4096u + vh * 128u,
            g_exp, g_stride, vh,
            beta, b_stride, vh,
            o_out, o_stride, vh * 128u,
            scratch, scratch_bytes, use_ref, &local_diag);
        if (hrc != Q4_OK) {
            rc = hrc;
            break;
        }
    }
    free(s_fallback_tmp);
    if (out_diag) *out_diag = local_diag;
    return rc;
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
    dn_rec_job_t *j = (dn_rec_job_t *)arg;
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

    /* V8 Live TreeWY path (non-mutating K=2..16 tree or linear chain): reads S0 directly
     * with 0 writes and 0 fork_slot copies; fails closed cleanly on NaN/Inf/bad scratch. */
    if (j->tw_topo != NULL && j->nomut) {
        q4_treewy_scratch_t *tw_sc = (j->tw_scratch_pool && wid < j->tw_scratch_slots)
                                   ? (q4_treewy_scratch_t *)(void *)(j->tw_scratch_pool
                                         + (size_t)wid * j->tw_scratch_stride)
                                   : NULL;
        float *s_dec = j->s_tmp_pool ? (j->s_tmp_pool + (size_t)wid * (128u * 128u)) : NULL;
        for (uint32_t vh = h0; vh < h1; vh++) {
            const uint32_t qh = j->grouped ? (vh >> 1) : (vh & 15u);
            const float *S0 = NULL;
            if (j->s_override) {
                S0 = j->s_override + (size_t)vh * (128u * 128u);
            } else if (st->gdn_state_dtype == 0u) {
                S0 = (const float *)(uintptr_t)st->gdn_s_vaddr
                     + ((size_t)j->gslot * Q4_GDN_HEADS_V + vh) * (128u * 128u);
            } else {
                if (!s_dec) {
                    __atomic_store_n(&j->tw_err, Q4_ERR_INTERNAL, __ATOMIC_RELEASE);
                    return;
                }
                dn_load_head_s(st, j->gslot, vh, s_dec);
                S0 = s_dec;
            }
            int tw_rc = dn_head_verify_treewy_checked_f32(
                S0, NULL, j->tw_topo,
                j->h_norm, 8192u, qh * 128u, 2048u + qh * 128u, 4096u + vh * 128u,
                j->g_exp, 32u, vh, j->beta, 32u, vh,
                j->o_out, 4096u, vh * 128u,
                tw_sc, tw_sc ? j->tw_scratch_stride : 0u, j->use_ref, NULL);
            if (tw_rc != Q4_OK) {
                __atomic_store_n(&j->tw_err, tw_rc, __ATOMIC_RELEASE);
                return;
            }
        }
        return;
    }

    const size_t s_stride_w = (j->tree != NULL) ? (3u * 128u * 128u) : (128u * 128u);
    float *s_local = j->s_tmp_pool ? (j->s_tmp_pool + (size_t)wid * s_stride_w) : NULL;
    if ((!in_place || j->tree != NULL) && !s_local) return;

    for (uint32_t vh = h0; vh < h1; vh++) {
        uint32_t qh = j->grouped ? (vh >> 1) : (vh & 15u);
        float *S = NULL;
        if (in_place) {
            S = (float *)(uintptr_t)st->gdn_s_vaddr
                + ((size_t)j->gslot * Q4_GDN_HEADS_V + vh) * (128u * 128u);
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
    uint8_t                *vslot_rd[3];   /* Wave 3C-2 (D1a): 3-slot ring or 2-slot ping-pong read buffers */
    uint8_t                *vslot_wr[3];   /* Same as vslot_rd for F32->F32 & F16->F16; separate for F32->F16 */
    uint8_t                *s_f32_work;    /* [Q4_DN_WAVE_HEADS, 64 KiB] VTCM FP32 work when in_f16!=0 */
    uint8_t                *fork_slot[2];  /* Wave-14C-2: vtcm->gdn.s_tile + fork slots when tree!=NULL */
    uint8_t                *layer_s_ptr;
    uint32_t                in_wave_bytes;
    uint32_t                out_wave_bytes;
    uint32_t                in_head_bytes;
    uint32_t                out_head_bytes;
    uint32_t                batch_k;
    const float            *h_norm;
    const float            *g_exp;
    const float            *beta;
    float                  *o_out;
    const q4_tree_verify_t *tree;
    const q4_treewy_topo_t *tw_topo;
    uint8_t                *tw_scratch_pool; /* 128B-aligned L1D/L2-hot DDR (0 scalar VTCM!) */
    uint32_t                tw_scratch_stride;
    uint32_t                tw_scratch_slots;
    int                     use_treewy;
    int                     grouped;
    int                     nomut;
    int                     in_f16;
    int                     out_f16;
    int                     check_overflow;
    int                     defer_wb3;
    int                     wb3_inflight;
    int32_t                 tw_err;
    uint32_t                f16_overflow;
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
    const uint32_t in_wb   = p->in_wave_bytes;
    const uint32_t out_wb  = p->out_wave_bytes;
    const uint32_t in_hb   = p->in_head_bytes;
    const uint32_t out_hb  = p->out_head_bytes;
    (void)dn_rec_wave_worker;

    const int is_tree = (p->tree != NULL);
    const int is_tw   = (p->use_treewy != 0 && p->tw_topo != NULL);
    const int use_2slot = (is_tw || is_tree || (!p->in_f16 && p->out_f16 && !p->nomut)) ? 1 : 0;
    for (uint32_t w = 0u; w < Q4_DN_N_WAVES; w++) {
        const uint32_t seq      = w + 1u;
        const uint32_t cur_slot = use_2slot ? (w & 1u) : (w % 3u);
        const uint32_t nxt_slot = use_2slot ? ((w + 1u) & 1u) : ((w + 1u) % 3u);
        if (wid == 0u) {
            uint64_t dw0 = q4_read_pcycles();
            (void)q4_dma_wait_all(p->dma);
            p->dma_wait_cyc += q4_read_pcycles() - dw0;

            const int do_wr = (w > 0u && !p->nomut && !is_tree && !is_tw);
            const int do_rd = (w + 1u < Q4_DN_N_WAVES);
            const uint32_t prev_slot = use_2slot ? ((w - 1u) & 1u) : ((w - 1u) % 3u);
            const uint32_t wr_b = do_wr ? (dn_wave_heads(w - 1u) * out_hb) : 0u;
            const uint32_t rd_b = do_rd ? (dn_wave_heads(w + 1u) * in_hb) : 0u;
            if (do_wr && do_rd) {
                (void)q4_dma_copy_async_1d(p->dma, 0u,
                                           p->layer_s_ptr + (size_t)(w - 1u) * out_wb,
                                           p->vslot_wr[prev_slot], wr_b, 1);
                (void)q4_dma_link_1d(p->dma, 0u, 1u,
                                     p->vslot_rd[nxt_slot],
                                     p->layer_s_ptr + (size_t)(w + 1u) * in_wb,
                                     rd_b, 1);
            } else if (do_wr) {
                (void)q4_dma_copy_async_1d(p->dma, 0u,
                                           p->layer_s_ptr + (size_t)(w - 1u) * out_wb,
                                           p->vslot_wr[prev_slot], wr_b, 1);
            } else if (do_rd) {
                (void)q4_dma_copy_async_1d(p->dma, 1u,
                                           p->vslot_rd[nxt_slot],
                                           p->layer_s_ptr + (size_t)(w + 1u) * in_wb,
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

        const uint32_t h_base = w * Q4_DN_WAVE_HEADS;
        const uint32_t h_cnt  = dn_wave_heads(w);
        for (uint32_t hi = wid; hi < h_cnt; hi += nw) {
            const uint32_t vh = h_base + hi;
            const uint32_t qh = p->grouped ? (vh >> 1) : (vh & 15u);
            float *S;
            if (p->in_f16) {
                S = (float *)p->s_f32_work + (size_t)hi * (128u * 128u);
                q4_hvx_f16_to_f32_v81((const uint16_t *)p->vslot_rd[cur_slot] + (size_t)hi * (128u * 128u),
                                      S, 128u * 128u);
            } else {
                S = (float *)p->vslot_rd[cur_slot] + (size_t)hi * (128u * 128u);
            }
            if (is_tw) {
                if (__atomic_load_n(&p->tw_err, __ATOMIC_ACQUIRE) != Q4_OK) break;
                q4_treewy_scratch_t *tw_sc = (p->tw_scratch_pool && wid < p->tw_scratch_slots)
                                           ? (q4_treewy_scratch_t *)(void *)(p->tw_scratch_pool
                                                 + (size_t)wid * p->tw_scratch_stride)
                                           : NULL;
                int tw_rc = dn_head_verify_treewy_checked_f32(
                    S, NULL, p->tw_topo,
                    p->h_norm, 8192u, qh * 128u, 2048u + qh * 128u, 4096u + vh * 128u,
                    p->g_exp, 32u, vh, p->beta, 32u, vh,
                    p->o_out, 4096u, vh * 128u,
                    tw_sc, tw_sc ? p->tw_scratch_stride : 0u, 0, NULL);
                if (tw_rc != Q4_OK) {
                    __atomic_store_n(&p->tw_err, tw_rc, __ATOMIC_RELEASE);
                    break;
                }
            } else if (is_tree) {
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
                if (!p->nomut && p->out_f16) {
                    uint16_t *dst16 = (uint16_t *)p->vslot_wr[cur_slot] + (size_t)hi * (128u * 128u);
                    float amax = q4_hvx_f32_to_f16_clamp_maxabs_v81(S, dst16, 128u * 128u);
                    if (p->check_overflow && !(amax <= 32768.0f)) {
                        __atomic_store_n(&p->f16_overflow, 1u, __ATOMIC_RELAXED);
                    }
                }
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
        const uint32_t last_w    = Q4_DN_N_WAVES - 1u;
        const uint32_t last_slot = use_2slot ? (last_w & 1u) : (last_w % 3u);
        int wrc = q4_dma_copy_async_1d(p->dma, 0u,
                                       p->layer_s_ptr + (size_t)last_w * out_wb,
                                       p->vslot_wr[last_slot],
                                       dn_wave_heads(last_w) * out_hb, 1);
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
    uint32_t r = r0;
    while (r < r1) {
        const int is_a = (r >= 32u);
        const uint32_t lr = is_a ? (r - 32u) : r;
        const uint16_t *wr = (is_a ? j->wa : j->wb) + (size_t)lr * 2048u;
        const uint16_t qt  = is_a ? j->qt_a : j->qt_b;
        const float    ish = is_a ? j->inv_sh_a : j->inv_sh_b;
        /* Engine v1.1.0 Upgrade A: 4-row fused native vmpy.hf GEMV (3.6x faster, 4x less x L1D!) */
        if (qt == Q4_QT_F16 && (lr + 4u) <= 32u && (r + 4u) <= r1 &&
            (((uintptr_t)wr | (uintptr_t)j->x_in) & 127u) == 0u) {
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                const float *xt = j->x_in + (size_t)t * 2048u;
                float d4[4];
                q4_hvx_dot4_f16_f32_v81(wr, xt, 2048u, d4);
                float *dst = j->ba_out + (size_t)t * 64u + r;
                dst[0] = d4[0] * ish;
                dst[1] = d4[1] * ish;
                dst[2] = d4[2] * ish;
                dst[3] = d4[3] * ish;
            }
            r += 4u;
        } else {
            for (uint32_t t = 0u; t < j->batch_k; t++) {
                const float *xt = j->x_in + (size_t)t * 2048u;
                float d = (qt == Q4_QT_F16) ? q4_hvx_dot_f16_f32_v81(wr, xt, 2048u)
                                            : q4_hvx_dot_bf16_f32_v81(wr, xt, 2048u);
                j->ba_out[(size_t)t * 64u + r] = d * ish;
            }
            r += 1u;
        }
    }
}

/* (Old serial Arm 23a dn_wy_hmx64_pipe_worker replaced by Engine v1.1.0 Upgrade B
 *  2-Group Ping-Pong HMX FP16 Chunkwise GDN below #endif so BOTH Hexagon v81/v79
 *  and host-ref exercise the exact same 2-group ping-pong state machine!) */

/* G3: Token-parallel single-dispatch fused w_beta + w_alp F16/BF16 WS projection (1x x_attn read!). */
typedef struct {
    const uint16_t *wb;
    const uint16_t *wa;
    const float    *x_in;
    float          *ba_out;
    uint32_t        s_tok;
    uint32_t        out_stride;
    uint16_t        qt_b;
    uint16_t        qt_a;
    float           inv_sh_b;
    float           inv_sh_a;
} dn_ba_ws_f16_job_t;

static void dn_ba_ws_f16_worker(void *arg, uint32_t wid, uint32_t nw) {
    const dn_ba_ws_f16_job_t *j = (const dn_ba_ws_f16_job_t *)arg;
    const uint32_t tpw = (j->s_tok + nw - 1u) / nw;
    const uint32_t t0  = wid * tpw;
    if (t0 >= j->s_tok) return;
    const uint32_t t1  = (t0 + tpw < j->s_tok) ? (t0 + tpw) : j->s_tok;
    const int b_f16 = (j->qt_b == Q4_QT_F16);
    const int a_f16 = (j->qt_a == Q4_QT_F16);
    for (uint32_t t = t0; t < t1; t++) {
        const float *xt = j->x_in + (size_t)t * 2048u;
        float       *ot = j->ba_out + (size_t)t * j->out_stride;
        if (b_f16) {
            for (uint32_t r = 0u; r < 32u; r += 4u) {
                float d4[4];
                q4_hvx_dot4_f16_f32_v81(j->wb + (size_t)r * 2048u, xt, 2048u, d4);
                ot[r + 0u] = d4[0] * j->inv_sh_b;
                ot[r + 1u] = d4[1] * j->inv_sh_b;
                ot[r + 2u] = d4[2] * j->inv_sh_b;
                ot[r + 3u] = d4[3] * j->inv_sh_b;
            }
        } else {
            for (uint32_t r = 0u; r < 32u; r++) {
                ot[r] = q4_hvx_dot_bf16_f32_v81(j->wb + (size_t)r * 2048u, xt, 2048u) * j->inv_sh_b;
            }
        }
        if (a_f16) {
            for (uint32_t r = 0u; r < 32u; r += 4u) {
                float d4[4];
                q4_hvx_dot4_f16_f32_v81(j->wa + (size_t)r * 2048u, xt, 2048u, d4);
                ot[32u + r + 0u] = d4[0] * j->inv_sh_a;
                ot[32u + r + 1u] = d4[1] * j->inv_sh_a;
                ot[32u + r + 2u] = d4[2] * j->inv_sh_a;
                ot[32u + r + 3u] = d4[3] * j->inv_sh_a;
            }
        } else {
            for (uint32_t r = 0u; r < 32u; r++) {
                ot[32u + r] = q4_hvx_dot_bf16_f32_v81(j->wa + (size_t)r * 2048u, xt, 2048u) * j->inv_sh_a;
            }
        }
    }
}

/* 8-thread bit-exact parallel depthwise causal conv1d + SiLU + fused L1D-hot L2 norm on q/k! */
typedef struct {
    const float            *chist;
    const float            *qkv;
    const float            *cw;
    float                  *h;
    uint32_t                batch_k;
    float                   eps;
    int                     do_l2_norm;
    const int8_t          (*tree_anc3)[3];   /* K<=16 ancestor lags (0..2) for tree-causal conv1d */
    float                  *shadow_qkv;      /* Wave 3C-2 (D1c): optional [batch_k, 8192] */
    float                  *shadow_kv_norm;  /* Wave 3C-2 (D1c): optional [batch_k, 6144] */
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
        const float *t0, *t1, *t2;
        if (j->tree_anc3 != NULL) {
            const int8_t a2 = j->tree_anc3[t][2];
            const int8_t a1 = j->tree_anc3[t][1];
            const int8_t a0 = j->tree_anc3[t][0];
            t0 = (a2 >= 0) ? (j->qkv + (size_t)a2 * 8192u) : (j->chist + (size_t)(3 + a2) * 8192u);
            t1 = (a1 >= 0) ? (j->qkv + (size_t)a1 * 8192u) : (j->chist + (size_t)(3 + a1) * 8192u);
            t2 = (a0 >= 0) ? (j->qkv + (size_t)a0 * 8192u) : (j->chist + (size_t)(3 + a0) * 8192u);
        } else {
            t0 = (t >= 3u) ? (j->qkv + (size_t)(t - 3u) * 8192u) : (j->chist + (size_t)t * 8192u);
            t1 = (t >= 2u) ? (j->qkv + (size_t)(t - 2u) * 8192u) : (j->chist + (size_t)(t + 1u) * 8192u);
            t2 = (t >= 1u) ? (j->qkv + (size_t)(t - 1u) * 8192u) : (j->chist + (size_t)(t + 2u) * 8192u);
        }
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
        /* Wave 3C-2 (D1c): Fuse 1T shadow gdn_qkv & gdn_kv_norm copies into 8T L1D-hot pass! */
        if (j->shadow_qkv) {
            const float   *sq_src = t3 + c0;
            float         *sq_dst = j->shadow_qkv + (size_t)t * 8192u + c0;
            const uint32_t sq_b   = (c1 - c0) * (uint32_t)sizeof(float);
            if ((((uintptr_t)sq_src | (uintptr_t)sq_dst) & 127u) == 0u && (sq_b & 127u) == 0u) {
                q4_hvx_copy_vecs_v81(sq_dst, sq_src, sq_b >> 7);
            } else {
                memcpy(sq_dst, sq_src, sq_b);
            }
        }
        if (j->shadow_kv_norm && c1 > 2048u) {
            const uint32_t lo     = (c0 > 2048u) ? c0 : 2048u;
            const float   *sk_src = ht + lo;
            float         *sk_dst = j->shadow_kv_norm + (size_t)t * 6144u + (lo - 2048u);
            const uint32_t sk_b   = (c1 - lo) * (uint32_t)sizeof(float);
            if ((((uintptr_t)sk_src | (uintptr_t)sk_dst) & 127u) == 0u && (sk_b & 127u) == 0u) {
                q4_hvx_copy_vecs_v81(sk_dst, sk_src, sk_b >> 7);
            } else {
                memcpy(sk_dst, sk_src, sk_b);
            }
        }
    }
}

/* Arm 21b (§3.1): 8-thread fused per-head gated RMSNorm + sigmoid_mul + head-local
 * FWHT-64 + Q8_G64 activation quantizer for w_out (overlapped behind S-wave-3 WB uDMA!). */
typedef struct {
    const float *o_buf;
    float       *o_dst;
    const float *z;
    uint32_t     z_stride;
    const float *ssm_nw;
    const float *nw_eff;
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
    const int can_fuse_ns = (!j->use_ref && j->nw_eff != NULL &&
                             ((uintptr_t)j->nw_eff & 127u) == 0u) ? 1 : 0;
    for (uint32_t t = 0u; t < j->batch_k; t++) {
        for (uint32_t vh = h0; vh < h1; vh++) {
            const float *oh = j->o_buf + (size_t)t * 4096u + (size_t)vh * 128u;
            float       *od = j->o_dst + (size_t)t * 4096u + (size_t)vh * 128u;
            const float *zh = j->z     + (size_t)t * j->z_stride + (size_t)vh * 128u;
            if (can_fuse_ns && ((uintptr_t)oh & 127u) == 0u) {
                /* K5 (llama.cpp#34453): single-pass register-resident RMSNorm + paired sigmoid(z)*o
                 * eliminates 960 separate calls + 960 L1D roundtrips per decode token! */
                q4_hvx_gdn_norm_sigmul_f32_128_v81(od, oh, zh, j->nw_eff, j->eps);
            } else {
                q4_rms_norm_f32(od, oh, j->ssm_nw, 128u, j->eps, j->np1, j->use_ref);
                if (!j->use_ref && ((uintptr_t)od & 127u) == 0u && ((uintptr_t)zh & 127u) == 0u) {
                    q4_hvx_sigmoid_mul_f32_v81(od, od, zh, 128u);
                } else {
                    for (uint32_t d = 0u; d < 128u; d++) od[d] *= dn_sigmoid(zh[d]);
                }
            }
            if (j->do_quant_wout) {
                if (j->wout_fwht_blk == 64u) {
                    q4_fwht64_apply_hvx(od, 128u, j->wout_tflags, j->wout_fwht_seed);
                }
                const uint32_t g_idx = t * 64u + vh * 2u;
                q4_hvx_quant_q8_g64_v81(od, 128u,
                                        j->xq + (size_t)g_idx * 64u,
                                        j->xd + g_idx,
                                        j->xs + g_idx);
            }
        }
    }
}
#endif

/* =========================================================================
 * Engine v1.1.0 Upgrade B v2 (#34660-Grade): 2-Group Ping-Pong HMX FP16
 * Chunkwise Gated DeltaNet (C=64, ALL 6 Matmuls on Deep-HMX, FP32 State S!)
 *
 * Architecture (eliminates every bottleneck found in live SM8850 #831):
 *   1. Exact #34660 algebraic reformulation eliminates W and replaces U/W/O_intra
 *      with 3 balanced chained Deep-HMX batches (H1, H2, H3) via hand-scheduled
 *      q4_hmx_gemm_grid_hf_v81 (Qualcomm v73+/v81 mandatory mxclracc.hf +
 *      activation.hf:deep + bias=mxmem2 + cvt.hf=acc(#2) + mxmem=cvt):
 *        - H1: KK = K@K^T, V_inter = K'@S, QK = Q@K^T, O_inter[:,0:32] = Q'@S
 *        - H2: A10 = -A11@(L10@A00), Delta = inv_L@V', O_intra = A_row@Delta,
 *              O_inter[:,32:128] = Q'@S
 *        - H3: dS = K^T @ (decay_last * Delta)   (ZERO Phase-4 transpose!)
 *   2. Pure HVX VTCM phases overlapping opposite-group HMX on Thread 9:
 *        - Prologue/Phase 6: zero-shuff f32<->f16 direct S[128,128] <-> s_col_tiles
 *        - Phase 1a/1b: zero-shuff K/Q pack + 8x8 vshuff K^T (dual col+row store)
 *          + FP32 prefix scan + FP32->FP16 exp2_neg_f16 decay_a (immune to G<-120!)
 *        - Phase 2: pure HVX 32x32 block lower-tri inverse (NG-ISA-11 &
 *          --strict-qf32-phi clean!) + L10/-A11 for 2-tile HMX off-diagonal
 *        - Phase 3: V' = beta*(V - V_inter) + A_row = QK * decay_a in VTCM
 *        - Phase 4/5: in-place Delta *= decay_last (0 transpose!) + direct croton
 *          f16->f32 O = (O_inter + O_intra) * scale -> DDR o_out (0 vdeal!)
 *        - Phase 6: exact FP32 S = decay_end * S + f16_to_f32(dS) in VTCM!
 *   3. Odd vector (+128 B) & odd HMX tile (+2048 B) VTCM strides eliminate bank
 *      aliasing; solves G=8 (5.49 MiB in 8 MiB v81) & G=6 (4.12 MiB in 6 MiB v79)
 *      with +0 B ABI change and only 34 KiB L1D-hot DDR spad (vs 3.8 MiB prior!).
 *   4. Portable host-ref parity path executes the identical 3-stage algorithm &
 *      2-group ping-pong schedule for test_golden_host (UNIT-34 @ 8T/6T/1T).
 * ========================================================================= */

#define Q4_GDN_HMX_TILE_ELMS  1024u
#define Q4_GDN_HMX_TILE_BYTES 2048u

/* Asymmetric L2-cached master-worker barrier (zero syncht, bounded pause(#4) spin). */
typedef q4_submk_barrier_t gdn_barrier_t;

static inline void gdn_barrier_init(gdn_barrier_t *b) { q4_submk_barrier_init(b); }
static inline int  gdn_barrier_sync(gdn_barrier_t *b, uint32_t wid,
                                    uint32_t n_other, uint32_t *seq_io) {
    return q4_submk_barrier(b, wid, n_other, seq_io);
}

enum dn_pp_hmx_op {
    DN_HMX_OP_H1_FULL = 0u,
    DN_HMX_OP_H1      = 1u,
    DN_HMX_OP_H2      = 2u,
    DN_HMX_OP_H3      = 3u,
    DN_HMX_OP_H3_NEXT = 4u
};

typedef struct {
    float    *s_state;             /* [128, 128] FP32 in VTCM (64 KiB) */
    uint16_t *s_col_tiles;         /* [4][4] HMX crotons (32 KiB) */
    uint16_t *s_update_tiles;      /* [4][4] HMX crotons (32 KiB) */
    uint16_t *k_f16;               /* [64, 128] linear FP16 temp (16 KiB) */
    uint16_t *k_row_tiles;         /* [2][4] HMX crotons (16 KiB) */
    uint16_t *k_prime_row_tiles;   /* [2][4] HMX crotons (16 KiB, aliases o_intra!) */
    uint16_t *k_col_tiles;         /* [2][4] K^T col-major for KK/QK (16 KiB) */
    uint16_t *kt_row_tiles[2];     /* [4][2] K^T row-major for dS, double-buffered (2x16 KiB) */
    uint16_t *q_row_tiles;         /* [2][4] HMX crotons (16 KiB, aliases v_prime!) */
    uint16_t *q_prime_row_tiles;   /* [2][4] HMX crotons (16 KiB) */
    uint16_t *v_inter_tiles;       /* [2][4] HMX crotons (16 KiB, aliases delta!) */
    uint16_t *o_inter_tiles;       /* [2][4] HMX crotons (16 KiB) */
    uint16_t *o_intra_tiles;       /* alias -> k_prime_row_tiles */
    uint16_t *v_prime_col_tiles;   /* alias -> q_row_tiles */
    uint16_t *delta_tiles;         /* alias -> v_inter_tiles */
    uint16_t *kk_tiles;            /* [2][2] HMX crotons (8 KiB, aliases a_row!) */
    uint16_t *qk_tiles;            /* [2][2] HMX crotons (8 KiB) */
    uint16_t *inv_row_tiles;       /* [2][2] HMX crotons (8 KiB) */
    uint16_t *a_row_tiles;         /* alias -> kk_tiles */
    uint16_t *vtcm_m;              /* 2 x 2 KiB: [0]=L10, [1]=-A11 */
    uint16_t *vtcm_tmp;            /* 1 x 2 KiB: L10 @ A00 */
    uint16_t *decay_a;             /* [64][64] FP16 (8 KiB) */
    float    *gamma_f32;           /* [64] FP32 (256 B) */
    float    *b_f32;               /* [64] FP32 (256 B) */
    uint16_t *lam_f16;             /* [64] FP16 (128 B) */
    uint16_t *b_f16;               /* [64] FP16 (128 B, fits in 768 B scalar_sz!) */
    float     decay_end[2];        /* double-buffered exp(G[bt-1]) in DDR struct */
    uint32_t  vh;
    uint32_t  qh;
    int       qk_owner;            /* G3: 1 => owns shared Q/K tiles & KK/QK HMX for 2:1 GQA pair */
} dn_pp_head_t;

typedef struct {
    size_t off_s_state;
    size_t off_s_col_tiles;
    size_t off_s_update_tiles;
    size_t off_k_f16;
    size_t off_k_row_tiles;
    size_t off_k_prime_row_tiles;
    size_t off_k_col_tiles;
    size_t off_kt_row_tiles[2];
    size_t off_q_row_tiles;
    size_t off_q_prime_row_tiles;
    size_t off_v_inter_tiles;
    size_t off_o_inter_tiles;
    size_t off_v_prime_col_tiles;
    size_t off_kk_tiles;
    size_t off_qk_tiles;
    size_t off_a_row_tiles;
    size_t off_inv_row_tiles;
    size_t off_vtcm_m;
    size_t off_decay_a;
    size_t off_scalars;
    size_t state_f32_sz;
    size_t state_tiles_sz;
    size_t k_f16_sz;
    size_t tile_64x128_sz;
    size_t tile_64x64_sz;
    size_t vtcm_m_sz;
    size_t decay_sz;
    size_t scalar_sz;
    size_t hmx_group_pad_8k;
    size_t hmx_group_pad_4k;
    size_t hmx_group_pad_2k;
    size_t total_bytes;
    int    dedup_qk;
    int    resident_s32;
} dn_pp_vtcm_layout_t;

static inline size_t dn_pp_align_up(size_t x, size_t a) {
    return (x + (a - 1u)) & ~(a - 1u);
}

/* SM8850 v81 HMX VTCM 4 MiB TLB + act_ctrl=(nd<<11)|0x7C guard (#875 / #886):
 *   8 MiB VTCM is mapped as 2 x 4 MiB TLB pages; mxmem:deep does a single TLB lookup on base.
 *   Crucially, activation.hf = mxmem(r0, (nd<<11)|0x7C):deep hardware bounds-checks
 *   [r0 .. r0 + nd*2048 + 0x7C] (+124 B past the last tile!), so even a 4 KiB-aligned
 *   activation ending flush at 4 MiB (e.g. r0=0x3ff000, nd=2 -> 0x40007c) traps 0x26!
 *   Align every nd=4/2/1 section & stride to 8K/4K/2K AND skip any HMX section past a 4 MiB
 *   VA boundary whenever (va_end + 8 KiB) would cross or touch it (+ 8 KiB tail guard). */
static inline size_t dn_pp_hmx_sec_off(size_t off, size_t sec_bytes, size_t align,
                                       uintptr_t base_va) {
    const uintptr_t page_sz = (uintptr_t)(4u * 1024u * 1024u);
    const size_t    guard   = 8192u;
    off = dn_pp_align_up(off, align);
    if (base_va != 0u && sec_bytes + guard <= (size_t)page_sz) {
        const uintptr_t va_start = base_va + (uintptr_t)off;
        const uintptr_t page_off = va_start & (page_sz - 1u);
        if (page_off + (uintptr_t)sec_bytes + (uintptr_t)guard > page_sz) {
            off += (size_t)(page_sz - page_off);
            off = dn_pp_align_up(off, align);
        }
    }
    return off;
}

static void dn_pp_layout_build(dn_pp_vtcm_layout_t *L, uint32_t n_group_heads,
                               uint32_t n_groups, int pad_banks, uintptr_t base_va,
                               int dedup_qk, int resident_s32) {
    memset(L, 0, sizeof(*L));
    const size_t total_h  = (size_t)n_group_heads * (size_t)n_groups;
    const int    use_dd   = (dedup_qk && (n_group_heads & 1u) == 0u) ? 1 : 0;
    const size_t n_q_h    = use_dd ? (total_h >> 1) : total_h;
    const size_t n_s_h    = resident_s32 ? 32u : total_h;
    const size_t pad_8k   = pad_banks ? 8192u : 0u;
    const size_t pad_4k   = pad_banks ? 4096u : 0u;
    const size_t pad_2k   = pad_banks ? 2048u : 0u;
    const size_t gp_8k    = (pad_banks && n_groups >= 2u) ? 8192u : 0u;
    const size_t gp_4k    = (pad_banks && n_groups >= 2u) ? 4096u : 0u;
    const size_t gp_2k    = (pad_banks && n_groups >= 2u) ? 2048u : 0u;
    const size_t gp_8k_s  = resident_s32 ? 0u : gp_8k;
    const size_t hvx_pad  = pad_banks ? 128u : 0u;

    L->state_f32_sz      = 128u * 128u * sizeof(float) + hvx_pad;
    L->state_tiles_sz    = 16u * Q4_GDN_HMX_TILE_BYTES + pad_8k; /* 32 or 40 KiB (mult 8 KiB!) */
    L->k_f16_sz          = 64u * 128u * sizeof(uint16_t) + hvx_pad;
    L->tile_64x128_sz    = 8u  * Q4_GDN_HMX_TILE_BYTES + pad_8k; /* 16 or 24 KiB (mult 8 KiB!) */
    L->tile_64x64_sz     = 4u  * Q4_GDN_HMX_TILE_BYTES + pad_4k; /*  8 or 12 KiB (mult 4 KiB!) */
    L->vtcm_m_sz         = 3u  * Q4_GDN_HMX_TILE_BYTES + pad_2k; /*  6 or  8 KiB (mult 2 KiB!) */
    L->decay_sz          = 64u * 64u * sizeof(uint16_t) + hvx_pad;
    L->scalar_sz         = 768u + hvx_pad; /* gamma[256B] + b[256B] + lam[128B] + b_f16[128B] + pad */
    L->hmx_group_pad_8k  = gp_8k;
    L->hmx_group_pad_4k  = gp_4k;
    L->hmx_group_pad_2k  = gp_2k;
    L->dedup_qk          = use_dd;
    L->resident_s32      = resident_s32 ? 1 : 0;

    const size_t sc_sec   = n_s_h   * L->state_tiles_sz + gp_8k_s;
    const size_t su_sec   = total_h * L->state_tiles_sz + gp_8k;
    const size_t t128_sc  = total_h * L->tile_64x128_sz + gp_8k;
    const size_t q128_sc  = n_q_h   * L->tile_64x128_sz + gp_8k;
    const size_t t64_sc   = total_h * L->tile_64x64_sz  + gp_4k;
    const size_t q64_sc   = n_q_h   * L->tile_64x64_sz  + gp_4k;
    const size_t vm_sec   = total_h * L->vtcm_m_sz      + gp_2k;

    /* Place ALL HMX-accessed sections first (100% #894 4 MiB TLB page-safe with 8 KiB guard!);
     * HVX-only sections (s_state, k_f16, decay_a, scalars) follow after HMX tail guard. */
    size_t off = 0u;
    off = dn_pp_hmx_sec_off(off, sc_sec, 8192u, base_va);
    L->off_s_col_tiles       = off; off += sc_sec;
    off = dn_pp_hmx_sec_off(off, su_sec, 8192u, base_va);
    L->off_s_update_tiles    = off; off += su_sec;
    off = dn_pp_hmx_sec_off(off, q128_sc, 8192u, base_va);
    L->off_k_row_tiles       = off; off += q128_sc;
    off = dn_pp_hmx_sec_off(off, t128_sc, 8192u, base_va);
    L->off_k_prime_row_tiles = off; off += t128_sc;
    off = dn_pp_hmx_sec_off(off, q128_sc, 8192u, base_va);
    L->off_k_col_tiles       = off; off += q128_sc;
    off = dn_pp_hmx_sec_off(off, q128_sc, 8192u, base_va);
    L->off_kt_row_tiles[0]   = off; off += q128_sc;
    if (!resident_s32) {
        off = dn_pp_hmx_sec_off(off, q128_sc, 8192u, base_va);
        L->off_kt_row_tiles[1] = off; off += q128_sc;
    } else {
        L->off_kt_row_tiles[1] = L->off_kt_row_tiles[0];
    }
    off = dn_pp_hmx_sec_off(off, q128_sc, 8192u, base_va);
    L->off_q_row_tiles       = off; off += q128_sc;
    off = dn_pp_hmx_sec_off(off, t128_sc, 8192u, base_va);
    L->off_q_prime_row_tiles = off; off += t128_sc;
    off = dn_pp_hmx_sec_off(off, t128_sc, 8192u, base_va);
    L->off_v_inter_tiles     = off; off += t128_sc;
    off = dn_pp_hmx_sec_off(off, t128_sc, 8192u, base_va);
    L->off_o_inter_tiles     = off; off += t128_sc;
    if (use_dd) {
        off = dn_pp_hmx_sec_off(off, t128_sc, 8192u, base_va);
        L->off_v_prime_col_tiles = off; off += t128_sc;
    } else {
        L->off_v_prime_col_tiles = L->off_q_row_tiles;
    }
    off = dn_pp_hmx_sec_off(off, q64_sc, 4096u, base_va);
    L->off_kk_tiles          = off; off += q64_sc;
    off = dn_pp_hmx_sec_off(off, q64_sc, 4096u, base_va);
    L->off_qk_tiles          = off; off += q64_sc;
    if (use_dd) {
        off = dn_pp_hmx_sec_off(off, t64_sc, 4096u, base_va);
        L->off_a_row_tiles = off; off += t64_sc;
    } else {
        L->off_a_row_tiles = L->off_kk_tiles;
    }
    off = dn_pp_hmx_sec_off(off, t64_sc, 4096u, base_va);
    L->off_inv_row_tiles     = off; off += t64_sc;
    off = dn_pp_hmx_sec_off(off, vm_sec, 2048u, base_va);
    L->off_vtcm_m            = off; off += vm_sec;
    /* Reserve >= 8 KiB tail guard after final HMX section so act_ctrl +0x7C never hits VTCM/page end */
    off = dn_pp_align_up(off + 8192u, 128u);

    /* HVX-only sections (never accessed by HMX mxmem:deep) */
    L->off_s_state           = off; off += n_s_h   * L->state_f32_sz;
    off = dn_pp_align_up(off, 128u);
    L->off_k_f16             = off; off += n_q_h   * L->k_f16_sz;
    off = dn_pp_align_up(off, 128u);
    L->off_decay_a           = off; off += total_h * L->decay_sz;
    off = dn_pp_align_up(off, 128u);
    L->off_scalars           = off; off += total_h * L->scalar_sz;
    off = dn_pp_align_up(off, 128u);
    L->total_bytes = off;
}

#ifdef __hexagon__
static int dn_pp_solve_layout(dn_pp_vtcm_layout_t *L_out, size_t vtcm_budget,
                              uintptr_t base_va, uint32_t nw,
                              int want_dedup, int resident_s32,
                              uint32_t *gs_out, uint32_t *ng_out) {
    static const uint32_t cands[5] = { 8u, 6u, 4u, 2u, 1u };
    const uint32_t min_gs = resident_s32 ? 2u : 1u;
    const uint32_t min_ng = resident_s32 ? 2u : 1u;
    for (uint32_t ng = 2u; ng >= min_ng; ng--) {
        uint32_t max_g = (nw > 8u) ? 8u : (nw ? nw : 1u);
        if (max_g > 32u / ng) max_g = 32u / ng;
        for (uint32_t ci = 0u; ci < 5u; ci++) {
            uint32_t gs = cands[ci];
            if (gs > max_g || gs < min_gs) continue;
            const int dd = (want_dedup && (gs & 1u) == 0u) ? 1 : 0;
            for (int pad = 1; pad >= 0; pad--) {
                dn_pp_vtcm_layout_t L;
                dn_pp_layout_build(&L, gs, ng, pad, base_va, dd, resident_s32);
                if (L.total_bytes <= vtcm_budget) {
                    *L_out  = L;
                    *gs_out = gs;
                    *ng_out = ng;
                    return 1;
                }
            }
        }
    }
    return 0;
}
#endif

static void dn_pp_init_head(dn_pp_head_t *h, const dn_pp_vtcm_layout_t *L,
                            uint8_t *base, uint32_t slot, uint32_t gidx,
                            uint32_t vh, int grouped) {
    const size_t gp8   = (size_t)gidx * L->hmx_group_pad_8k;
    const size_t gp4   = (size_t)gidx * L->hmx_group_pad_4k;
    const size_t gp2   = (size_t)gidx * L->hmx_group_pad_2k;
    const size_t s_idx = L->resident_s32 ? (size_t)vh : (size_t)slot;
    const size_t gp8_s = L->resident_s32 ? 0u : gp8;
    const size_t q_idx = L->dedup_qk ? (size_t)(slot >> 1) : (size_t)slot;
    h->s_state           = (float    *)(base + L->off_s_state           + s_idx        * L->state_f32_sz);
    h->s_col_tiles       = (uint16_t *)(base + L->off_s_col_tiles       + s_idx        * L->state_tiles_sz + gp8_s);
    h->s_update_tiles    = (uint16_t *)(base + L->off_s_update_tiles    + (size_t)slot * L->state_tiles_sz + gp8);
    h->k_f16             = (uint16_t *)(base + L->off_k_f16             + q_idx        * L->k_f16_sz);
    h->k_row_tiles       = (uint16_t *)(base + L->off_k_row_tiles       + q_idx        * L->tile_64x128_sz + gp8);
    h->k_prime_row_tiles = (uint16_t *)(base + L->off_k_prime_row_tiles + (size_t)slot * L->tile_64x128_sz + gp8);
    h->k_col_tiles       = (uint16_t *)(base + L->off_k_col_tiles       + q_idx        * L->tile_64x128_sz + gp8);
    h->kt_row_tiles[0]   = (uint16_t *)(base + L->off_kt_row_tiles[0]   + q_idx        * L->tile_64x128_sz + gp8);
    h->kt_row_tiles[1]   = (uint16_t *)(base + L->off_kt_row_tiles[1]   + q_idx        * L->tile_64x128_sz + gp8);
    h->q_row_tiles       = (uint16_t *)(base + L->off_q_row_tiles       + q_idx        * L->tile_64x128_sz + gp8);
    h->q_prime_row_tiles = (uint16_t *)(base + L->off_q_prime_row_tiles + (size_t)slot * L->tile_64x128_sz + gp8);
    h->v_inter_tiles     = (uint16_t *)(base + L->off_v_inter_tiles     + (size_t)slot * L->tile_64x128_sz + gp8);
    h->o_inter_tiles     = (uint16_t *)(base + L->off_o_inter_tiles     + (size_t)slot * L->tile_64x128_sz + gp8);
    h->o_intra_tiles     = h->k_prime_row_tiles;
    h->v_prime_col_tiles = L->dedup_qk
                         ? (uint16_t *)(base + L->off_v_prime_col_tiles + (size_t)slot * L->tile_64x128_sz + gp8)
                         : h->q_row_tiles;
    h->delta_tiles       = h->v_inter_tiles;
    h->kk_tiles          = (uint16_t *)(base + L->off_kk_tiles          + q_idx        * L->tile_64x64_sz + gp4);
    h->qk_tiles          = (uint16_t *)(base + L->off_qk_tiles          + q_idx        * L->tile_64x64_sz + gp4);
    h->inv_row_tiles     = (uint16_t *)(base + L->off_inv_row_tiles     + (size_t)slot * L->tile_64x64_sz + gp4);
    h->a_row_tiles       = L->dedup_qk
                         ? (uint16_t *)(base + L->off_a_row_tiles       + (size_t)slot * L->tile_64x64_sz + gp4)
                         : h->kk_tiles;
    h->vtcm_m            = (uint16_t *)(base + L->off_vtcm_m            + (size_t)slot * L->vtcm_m_sz + gp2);
    h->vtcm_tmp          = h->vtcm_m + 2u * Q4_GDN_HMX_TILE_ELMS;
    h->decay_a           = (uint16_t *)(base + L->off_decay_a           + (size_t)slot * L->decay_sz);
    uint8_t *sc_p        = base + L->off_scalars + (size_t)slot * L->scalar_sz;
    h->gamma_f32         = (float    *)(sc_p + 0u);
    h->b_f32             = (float    *)(sc_p + 256u);
    h->lam_f16           = (uint16_t *)(sc_p + 512u);
    h->b_f16             = (uint16_t *)(sc_p + 640u);
    h->decay_end[0]      = 1.0f;
    h->decay_end[1]      = 1.0f;
    h->vh                = vh;
    h->qh                = grouped ? (vh >> 1) : (vh & 15u);
    h->qk_owner          = (!L->dedup_qk || ((slot & 1u) == 0u)) ? 1 : 0;
}

typedef struct {
    const dn_pp_head_t *heads;
    uint32_t            n_batch;
    uint32_t            op;
    uint32_t            buf_idx;
    const uint32_t     *scales_1;  /* vtcm->hmx_bias_id: 32 x 0x00003C00 + 32 x 0 */
    q4_dsp_session_t   *diag_sess; /* non-NULL only on h_seq==0 H1_FULL for 0x106/0x107 breadcrumb */
    int                 use_nop;
} dn_pp_hmx_task_t;

#ifdef __hexagon__
static inline uint32_t dn_pp_hmx_dims(uint32_t nr, uint32_t nc, uint32_t nd) {
    return (nr & 0xFFu) | ((nc & 0xFFu) << 8) | ((nd & 0xFFu) << 16);
}
static inline uint32_t dn_pp_hmx_outp(uint32_t rs, uint32_t cs, int use_nop) {
    return (rs & 0xFFu) | ((cs & 0xFFu) << 8) | ((use_nop ? 1u : 0u) << 16);
}
#else
static void dn_pp_host_tile_gemm(const uint16_t *row_tiles,
                                 const uint16_t *col_tiles,
                                 uint16_t *out_tiles,
                                 uint32_t n_row_tiles,
                                 uint32_t n_col_tiles,
                                 uint32_t n_dot_tiles,
                                 int out_col_major) {
    const size_t dot_stride = (size_t)n_dot_tiles * Q4_GDN_HMX_TILE_ELMS;
    for (uint32_t r = 0u; r < n_row_tiles; r++) {
        for (uint32_t c = 0u; c < n_col_tiles; c++) {
            uint16_t *ot = out_tiles + (size_t)(out_col_major ? (c * n_row_tiles + r)
                                                              : (r * n_col_tiles + c)) * Q4_GDN_HMX_TILE_ELMS;
            float acc[32][32];
            memset(acc, 0, sizeof(acc));
            for (uint32_t k = 0u; k < n_dot_tiles; k++) {
                const uint16_t *at = row_tiles + (size_t)r * dot_stride + (size_t)k * Q4_GDN_HMX_TILE_ELMS;
                const uint16_t *bt = col_tiles + (size_t)c * dot_stride + (size_t)k * Q4_GDN_HMX_TILE_ELMS;
                float bf[32][32];
                for (uint32_t kk = 0u; kk < 32u; kk++) {
                    for (uint32_t j = 0u; j < 32u; j++) {
                        bf[kk][j] = q4_f16_to_f32_bits(bt[kk * 32u + j]);
                    }
                }
                for (uint32_t i = 0u; i < 32u; i++) {
                    for (uint32_t kk = 0u; kk < 32u; kk++) {
                        const float av = q4_f16_to_f32_bits(at[i * 32u + kk]);
                        const float *br = bf[kk];
                        for (uint32_t j = 0u; j < 32u; j++) {
                            acc[i][j] += av * br[j];
                        }
                    }
                }
            }
            for (uint32_t i = 0u; i < 32u; i++) {
                for (uint32_t j = 0u; j < 32u; j++) {
                    ot[i * 32u + j] = q4_f32_to_f16_bits(acc[i][j]);
                }
            }
        }
    }
}
#endif

/* Pure-HMX callback on dedicated hardware Thread 9: ZERO HVX instructions, 100% :deep! */
static __attribute__((noinline)) void dn_wy_pp_hmx_cb(void *arg) {
    const dn_pp_hmx_task_t *t = (const dn_pp_hmx_task_t *)arg;
    const dn_pp_head_t *heads = t->heads;
    const uint32_t n_batch    = t->n_batch;
    const uint32_t buf        = t->buf_idx;
#ifdef __hexagon__
    const int nop = t->use_nop;
    const uint32_t *sc = t->scales_1;
    const uint32_t op = t->op;

    if (op == DN_HMX_OP_H1_FULL) {
        if (t->diag_sess) q4_session_set_diag_stage(t->diag_sess, 0x106u);
        for (uint32_t h = 0u; h < n_batch; h++) {
            if (heads[h].qk_owner) {
                q4_hmx_gemm_grid_hf_v81(heads[h].k_row_tiles,   heads[h].k_col_tiles, heads[h].kk_tiles,      sc, dn_pp_hmx_dims(2u, 2u, 4u), dn_pp_hmx_outp(2u, 1u, nop));
            }
            if (h == 0u && t->diag_sess) q4_session_set_diag_stage(t->diag_sess, 0x107u);
            q4_hmx_gemm_grid_hf_v81(heads[h].k_prime_row_tiles, heads[h].s_col_tiles, heads[h].v_inter_tiles, sc, dn_pp_hmx_dims(2u, 4u, 4u), dn_pp_hmx_outp(4u, 1u, nop));
            if (heads[h].qk_owner) {
                q4_hmx_gemm_grid_hf_v81(heads[h].q_row_tiles,   heads[h].k_col_tiles, heads[h].qk_tiles,      sc, dn_pp_hmx_dims(2u, 2u, 4u), dn_pp_hmx_outp(2u, 1u, nop));
            }
            q4_hmx_gemm_grid_hf_v81(heads[h].q_prime_row_tiles, heads[h].s_col_tiles, heads[h].o_inter_tiles, sc, dn_pp_hmx_dims(2u, 1u, 4u), dn_pp_hmx_outp(4u, 1u, nop));
        }
        if (t->diag_sess) q4_session_set_diag_stage(t->diag_sess, 0x201u);
    } else if (op == DN_HMX_OP_H1) {
        for (uint32_t h = 0u; h < n_batch; h++) {
            q4_hmx_gemm_grid_hf_v81(heads[h].k_prime_row_tiles, heads[h].s_col_tiles, heads[h].v_inter_tiles, sc, dn_pp_hmx_dims(2u, 4u, 4u), dn_pp_hmx_outp(4u, 1u, nop));
            if (heads[h].qk_owner) {
                q4_hmx_gemm_grid_hf_v81(heads[h].q_row_tiles,   heads[h].k_col_tiles, heads[h].qk_tiles,      sc, dn_pp_hmx_dims(2u, 2u, 4u), dn_pp_hmx_outp(2u, 1u, nop));
            }
            q4_hmx_gemm_grid_hf_v81(heads[h].q_prime_row_tiles, heads[h].s_col_tiles, heads[h].o_inter_tiles, sc, dn_pp_hmx_dims(2u, 1u, 4u), dn_pp_hmx_outp(4u, 1u, nop));
        }
    } else if (op == DN_HMX_OP_H2) {
        if (t->diag_sess) q4_session_set_diag_stage(t->diag_sess, 0x202u);
        for (uint32_t h = 0u; h < n_batch; h++) {
            /* 2-tile off-diagonal block inverse: A10 = (-A11) @ (L10 @ A00) */
            q4_hmx_gemm_grid_hf_v81(heads[h].vtcm_m,                        heads[h].inv_row_tiles, heads[h].vtcm_tmp,                               sc, dn_pp_hmx_dims(1u, 1u, 1u), dn_pp_hmx_outp(1u, 1u, nop));
            q4_hmx_gemm_grid_hf_v81(heads[h].vtcm_m + Q4_GDN_HMX_TILE_ELMS, heads[h].vtcm_tmp,      heads[h].inv_row_tiles + 2u * Q4_GDN_HMX_TILE_ELMS, sc, dn_pp_hmx_dims(1u, 1u, 1u), dn_pp_hmx_outp(1u, 1u, nop));
            /* Delta = inv_L @ V', stored in col-major tile order [c][r] (out_rs=1, out_cs=2) */
            q4_hmx_gemm_grid_hf_v81(heads[h].inv_row_tiles, heads[h].v_prime_col_tiles, heads[h].delta_tiles,   sc, dn_pp_hmx_dims(2u, 4u, 2u), dn_pp_hmx_outp(1u, 2u, nop));
            /* O_intra = A_row @ Delta */
            q4_hmx_gemm_grid_hf_v81(heads[h].a_row_tiles,   heads[h].delta_tiles,       heads[h].o_intra_tiles, sc, dn_pp_hmx_dims(2u, 4u, 2u), dn_pp_hmx_outp(4u, 1u, nop));
            /* O_inter cols 1..3 = Q' @ S[:, 32:128] */
            q4_hmx_gemm_grid_hf_v81(heads[h].q_prime_row_tiles, heads[h].s_col_tiles + 4u * Q4_GDN_HMX_TILE_ELMS,
                                    heads[h].o_inter_tiles + Q4_GDN_HMX_TILE_ELMS, sc, dn_pp_hmx_dims(2u, 3u, 4u), dn_pp_hmx_outp(4u, 1u, nop));
        }
        if (t->diag_sess) q4_session_set_diag_stage(t->diag_sess, 0x203u);
    } else if (op == DN_HMX_OP_H3) {
        if (t->diag_sess) q4_session_set_diag_stage(t->diag_sess, 0x204u);
        for (uint32_t h = 0u; h < n_batch; h++) {
            q4_hmx_gemm_grid_hf_v81(heads[h].kt_row_tiles[buf], heads[h].delta_tiles, heads[h].s_update_tiles, sc, dn_pp_hmx_dims(4u, 4u, 2u), dn_pp_hmx_outp(4u, 1u, nop));
        }
        if (t->diag_sess) q4_session_set_diag_stage(t->diag_sess, 0x205u);
    } else if (op == DN_HMX_OP_H3_NEXT) {
        if (t->diag_sess) q4_session_set_diag_stage(t->diag_sess, 0x204u);
        for (uint32_t h = 0u; h < n_batch; h++) {
            q4_hmx_gemm_grid_hf_v81(heads[h].kt_row_tiles[buf], heads[h].delta_tiles, heads[h].s_update_tiles, sc, dn_pp_hmx_dims(4u, 4u, 2u), dn_pp_hmx_outp(4u, 1u, nop));
            if (heads[h].qk_owner) {
                q4_hmx_gemm_grid_hf_v81(heads[h].k_row_tiles,   heads[h].k_col_tiles, heads[h].kk_tiles,       sc, dn_pp_hmx_dims(2u, 2u, 4u), dn_pp_hmx_outp(2u, 1u, nop));
            }
        }
        if (t->diag_sess) q4_session_set_diag_stage(t->diag_sess, 0x205u);
    }
#else
    switch (t->op) {
        case DN_HMX_OP_H1_FULL:
            for (uint32_t h = 0u; h < n_batch; h++) {
                if (heads[h].qk_owner) {
                    dn_pp_host_tile_gemm(heads[h].k_row_tiles,   heads[h].k_col_tiles, heads[h].kk_tiles,      2u, 2u, 4u, 0);
                }
                dn_pp_host_tile_gemm(heads[h].k_prime_row_tiles, heads[h].s_col_tiles, heads[h].v_inter_tiles, 2u, 4u, 4u, 0);
                if (heads[h].qk_owner) {
                    dn_pp_host_tile_gemm(heads[h].q_row_tiles,   heads[h].k_col_tiles, heads[h].qk_tiles,      2u, 2u, 4u, 0);
                }
                dn_pp_host_tile_gemm(heads[h].q_prime_row_tiles, heads[h].s_col_tiles, heads[h].o_inter_tiles, 2u, 4u, 4u, 0);
            }
            break;
        case DN_HMX_OP_H1:
            for (uint32_t h = 0u; h < n_batch; h++) {
                dn_pp_host_tile_gemm(heads[h].k_prime_row_tiles, heads[h].s_col_tiles, heads[h].v_inter_tiles, 2u, 4u, 4u, 0);
                if (heads[h].qk_owner) {
                    dn_pp_host_tile_gemm(heads[h].q_row_tiles,   heads[h].k_col_tiles, heads[h].qk_tiles,      2u, 2u, 4u, 0);
                }
                dn_pp_host_tile_gemm(heads[h].q_prime_row_tiles, heads[h].s_col_tiles, heads[h].o_inter_tiles, 2u, 4u, 4u, 0);
            }
            break;
        case DN_HMX_OP_H2:
            for (uint32_t h = 0u; h < n_batch; h++) {
                dn_pp_host_tile_gemm(heads[h].vtcm_m,                        heads[h].inv_row_tiles, heads[h].vtcm_tmp,                           1u, 1u, 1u, 0);
                dn_pp_host_tile_gemm(heads[h].vtcm_m + Q4_GDN_HMX_TILE_ELMS, heads[h].vtcm_tmp,      heads[h].inv_row_tiles + 2u * Q4_GDN_HMX_TILE_ELMS, 1u, 1u, 1u, 0);
                dn_pp_host_tile_gemm(heads[h].inv_row_tiles, heads[h].v_prime_col_tiles, heads[h].delta_tiles,   2u, 4u, 2u, 1);
                dn_pp_host_tile_gemm(heads[h].a_row_tiles,   heads[h].delta_tiles,       heads[h].o_intra_tiles, 2u, 4u, 2u, 0);
            }
            break;
        case DN_HMX_OP_H3:
            for (uint32_t h = 0u; h < n_batch; h++) {
                dn_pp_host_tile_gemm(heads[h].kt_row_tiles[buf], heads[h].delta_tiles, heads[h].s_update_tiles, 4u, 4u, 2u, 0);
            }
            break;
        case DN_HMX_OP_H3_NEXT:
            for (uint32_t h = 0u; h < n_batch; h++) {
                dn_pp_host_tile_gemm(heads[h].kt_row_tiles[buf], heads[h].delta_tiles, heads[h].s_update_tiles, 4u, 4u, 2u, 0);
                if (heads[h].qk_owner) {
                    dn_pp_host_tile_gemm(heads[h].k_row_tiles,   heads[h].k_col_tiles, heads[h].kk_tiles,       2u, 2u, 4u, 0);
                }
            }
            break;
        default:
            break;
    }
#endif
}

#ifdef __hexagon__
extern void q4_hvx_gdn_invert_32x32_v81(uint16_t *dst_tile, uint16_t *neg_tile,
                                        const uint16_t *l_l2, uint16_t *a_l1,
                                        uint32_t write_neg);
static const float dn_zero_row_128[128] __attribute__((aligned(128))) = { 0.0f };

/* =========================================================================
 * Pure HVX Intrinsics Helpers (NG-ISA-01 / NG-ISA-11 / --strict-qf32-phi clean!)
 * ========================================================================= */
static inline HVX_Vector dn_vsplat_f32(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return Q6_V_vsplat_R((int32_t)u);
}

static inline HVX_Vector dn_vadd_f32(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}

static inline HVX_Vector dn_vsub_f32(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}

static inline HVX_Vector dn_vmul_f32(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

static inline HVX_Vector dn_vclamp_f32(HVX_Vector v, HVX_Vector lo, HVX_Vector hi) {
    v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(v, hi), hi, v);
    v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(lo, v), lo, v);
    return v;
}

/* Converts (v0, v1) FP32 directly into interleaved FP16 HMX croton order (ZERO vshuff!).
 * Uses SM8850-proven v68+ vadd.qf32(v, 0) (NEVER v81-only Q6_Vqf32_equals_Vsf). */
static inline HVX_Vector dn_f32_to_f16_shuff(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(v0, z);
    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(v1, z);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
}

static inline HVX_Vector dn_f32_to_f16(HVX_Vector v0, HVX_Vector v1) {
    return Q6_Vh_vdeal_Vh(dn_f32_to_f16_shuff(v0, v1));
}

/* EG-A4 (llama.cpp#34902): Exact Wqf32 widening multiply (0 Vqf16 truncation/underflow, 0-ULP binary16 RNE!). */
static inline HVX_Vector dn_vmul_f16(HVX_Vector a, HVX_Vector b) {
    return Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(a, b));
}

/* Wave 4E (W4E-2) + Wave 2B-1 (llama.cpp#34660): Exact Wqf32 / Q6_Wsf_vmpyacc_WsfVhfVhf
 * widening helpers + native vmin/vmax.hf clamp (0 Vqf16 truncation/overflow, 0 live qf32 across branches!). */
static inline HVX_Vector dn_vadd_hf_wqf32_scale_sf(HVX_Vector a_hf, HVX_Vector b_hf,
                                                   HVX_Vector v_one_hf, HVX_Vector v_scale_f32,
                                                   HVX_Vector *odd_out) {
    const HVX_VectorPair pa = Q6_Wqf32_vmpy_VhfVhf(a_hf, v_one_hf);
    const HVX_VectorPair pb = Q6_Wqf32_vmpy_VhfVhf(b_hf, v_one_hf);
    const HVX_Vector ev = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pa), Q6_V_lo_W(pb)));
    const HVX_Vector od = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(pa), Q6_V_hi_W(pb)));
    *odd_out = dn_vmul_f32(od, v_scale_f32);
    return dn_vmul_f32(ev, v_scale_f32);
}

static inline HVX_Vector dn_vsub_hf_wqf32_mul_b_f16(HVX_Vector a_hf, HVX_Vector b_hf,
                                                    HVX_Vector v_one_hf,
                                                    HVX_Vector vb_e_f32, HVX_Vector vb_o_f32,
                                                    HVX_Vector vmin_hf, HVX_Vector vmax_hf) {
    const HVX_Vector vzero  = Q6_V_vzero();
    const HVX_VectorPair pa = Q6_Wqf32_vmpy_VhfVhf(a_hf, v_one_hf);
    const HVX_VectorPair pb = Q6_Wqf32_vmpy_VhfVhf(b_hf, v_one_hf);
    const HVX_Vector be_qf  = Q6_Vqf32_vadd_VsfVsf(vb_e_f32, vzero);
    const HVX_Vector bo_qf  = Q6_Vqf32_vadd_VsfVsf(vb_o_f32, vzero);
    const HVX_Vector pe     = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(pa), Q6_V_lo_W(pb)), be_qf);
    const HVX_Vector po     = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_hi_W(pa), Q6_V_hi_W(pb)), bo_qf);
    const HVX_Vector r      = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(po, pe));
    return Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(r, vmax_hf), vmin_hf);
}

static inline HVX_Vector dn_vsub_sf_hf_wqf32_mul_b_f16(HVX_Vector va_e_f32, HVX_Vector va_o_f32,
                                                       HVX_Vector b_hf, HVX_Vector v_neg1_hf,
                                                       HVX_Vector vb_e_f32, HVX_Vector vb_o_f32,
                                                       HVX_Vector vmin_hf, HVX_Vector vmax_hf) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 79)
    /* v73/v75 fallback: V6_vmpy_sf_hf_acc_128B (Q6_Wsf_vmpyacc_WsfVhfVhf) requires Hexagon v79+. */
    const HVX_VectorPair pb = Q6_Wqf32_vmpy_VhfVhf(b_hf, v_neg1_hf);
    const HVX_Vector de     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(pb), va_e_f32));
    const HVX_Vector do_    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(pb), va_o_f32));
    const HVX_Vector pe     = Q6_Vqf32_vmpy_VsfVsf(de, vb_e_f32);
    const HVX_Vector po     = Q6_Vqf32_vmpy_VsfVsf(do_, vb_o_f32);
#else
    /* Wave 2B-1 (llama.cpp#34660): Native v79+ Q6_Wsf_vmpyacc_WsfVhfVhf fused subtract! */
    const HVX_VectorPair diff = Q6_Wsf_vmpyacc_WsfVhfVhf(
        Q6_W_vcombine_VV(va_o_f32, va_e_f32), b_hf, v_neg1_hf);
    const HVX_Vector pe = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(diff), vb_e_f32);
    const HVX_Vector po = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(diff), vb_o_f32);
#endif
    const HVX_Vector r  = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(po, pe));
    return Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmin_VhfVhf(r, vmax_hf), vmin_hf);
}

static inline HVX_Vector dn_vmul3_hf_wqf32_f32(HVX_Vector a_hf, HVX_Vector b_hf, HVX_Vector c_f32) {
    const HVX_VectorPair ab = Q6_Wqf32_vmpy_VhfVhf(a_hf, b_hf);
    const HVX_Vector c_qf   = Q6_Vqf32_vadd_VsfVsf(c_f32, Q6_V_vzero());
    const HVX_Vector ev     = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(ab), c_qf);
    const HVX_Vector od     = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(ab), c_qf);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(od, ev));
}

/* Exact HVX FP32 exp(x) for x <= 0 (immune to G < -120, returns exact 0.0f for x <= -87.3f).
 * K5 (llama.cpp#33166): uses Q6_Vw_equals_Vsf(z - 0.5f) instead of +1.5*2^23 (0x4B400000)
 * after Q6_Vsf_equals_Vqf32 so rounding is 100% arch-invariant across Hexagon v73..v85! */
static inline HVX_Vector dn_exp_neg_f32(HVX_Vector x) {
    const HVX_Vector v_lo    = dn_vsplat_f32(-87.3f);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_half  = dn_vsplat_f32(0.5f);
    const HVX_VectorPred qok = Q6_Q_vcmp_gt_VsfVsf(x, v_lo);
    const HVX_Vector xc      = dn_vclamp_f32(x, v_lo, v_zero);
    const HVX_Vector z       = dn_vmul_f32(xc, dn_vsplat_f32(1.4426950408889634f));
    const HVX_Vector ki      = Q6_Vw_equals_Vsf(dn_vsub_f32(z, v_half));
    const HVX_Vector kf      = Q6_Vsf_equals_Vw(ki);
    const HVX_Vector f       = dn_vmul_f32(dn_vsub_f32(z, kf), dn_vsplat_f32(0.6931471805599453f));
    HVX_Vector p             = dn_vadd_f32(dn_vmul_f32(f, dn_vsplat_f32(0.0083333338f)), dn_vsplat_f32(0.041666668f));
    p                        = dn_vadd_f32(dn_vmul_f32(p, f), dn_vsplat_f32(0.16666667f));
    p                        = dn_vadd_f32(dn_vmul_f32(p, f), v_half);
    p                        = dn_vadd_f32(dn_vmul_f32(p, f), dn_vsplat_f32(1.0f));
    p                        = dn_vadd_f32(dn_vmul_f32(p, f), dn_vsplat_f32(1.0f));
    const HVX_Vector ki_c    = Q6_Vw_vmax_VwVw(ki, Q6_V_vsplat_R(-126));
    const HVX_Vector ebits   = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ki_c, Q6_V_vsplat_R(127)), 23);
    return Q6_V_vmux_QVV(qok, dn_vmul_f32(p, ebits), v_zero);
}

/* Degree-6 HVX FP32 exp(x) for x <= 0 (max abs err < 3e-7 on [-87.3, 0], exact 0 for x <= -87.3f).
 * K5 (llama.cpp#33166): uses Q6_Vw_equals_Vsf(z - 0.5f) instead of +1.5*2^23 (0x4B400000)
 * after Q6_Vsf_equals_Vqf32 so rounding is 100% arch-invariant across Hexagon v73..v85! */
static inline HVX_Vector dn_exp_neg_f32_deg6(HVX_Vector x) {
    const HVX_Vector v_lo    = dn_vsplat_f32(-87.3f);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_half  = dn_vsplat_f32(0.5f);
    const HVX_VectorPred qok = Q6_Q_vcmp_gt_VsfVsf(x, v_lo);
    const HVX_Vector xc      = dn_vclamp_f32(x, v_lo, v_zero);
    const HVX_Vector z       = dn_vmul_f32(xc, dn_vsplat_f32(1.4426950408889634f));
    const HVX_Vector ki      = Q6_Vw_equals_Vsf(dn_vsub_f32(z, v_half));
    const HVX_Vector kf      = Q6_Vsf_equals_Vw(ki);
    const HVX_Vector f       = dn_vmul_f32(dn_vsub_f32(z, kf), dn_vsplat_f32(0.6931471805599453f));
    HVX_Vector p             = dn_vadd_f32(dn_vmul_f32(f, dn_vsplat_f32(0.0013888889f)), dn_vsplat_f32(0.0083333338f));
    p                        = dn_vadd_f32(dn_vmul_f32(p, f), dn_vsplat_f32(0.041666668f));
    p                        = dn_vadd_f32(dn_vmul_f32(p, f), dn_vsplat_f32(0.16666667f));
    p                        = dn_vadd_f32(dn_vmul_f32(p, f), v_half);
    p                        = dn_vadd_f32(dn_vmul_f32(p, f), dn_vsplat_f32(1.0f));
    p                        = dn_vadd_f32(dn_vmul_f32(p, f), dn_vsplat_f32(1.0f));
    const HVX_Vector ki_c    = Q6_Vw_vmax_VwVw(ki, Q6_V_vsplat_R(-126));
    const HVX_Vector ebits   = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(ki_c, Q6_V_vsplat_R(127)), 23);
    return Q6_V_vmux_QVV(qok, dn_vmul_f32(p, ebits), v_zero);
}

/* Overflow-free HVX FP32 softplus(x) = relu(x) + log1p(exp(-|x|)) (deg-8 Chebyshev minimax). */
static inline HVX_Vector dn_softplus_f32_hvx(HVX_Vector x) {
    const HVX_Vector v_sign  = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector neg_ax  = Q6_V_vor_VV(x, v_sign); /* -|x| <= 0 */
    const HVX_Vector rx      = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, v_zero), x, v_zero);
    const HVX_Vector u       = dn_exp_neg_f32_deg6(neg_ax); /* u in [0, 1] */
    HVX_Vector p = dn_vadd_f32(dn_vmul_f32(u, dn_vsplat_f32( 0.0073592081f)), dn_vsplat_f32(-0.0377273485f));
    p            = dn_vadd_f32(dn_vmul_f32(p, u), dn_vsplat_f32( 0.0910542905f));
    p            = dn_vadd_f32(dn_vmul_f32(p, u), dn_vsplat_f32(-0.1469612122f));
    p            = dn_vadd_f32(dn_vmul_f32(p, u), dn_vsplat_f32( 0.1956101059f));
    p            = dn_vadd_f32(dn_vmul_f32(p, u), dn_vsplat_f32(-0.2494988889f));
    p            = dn_vadd_f32(dn_vmul_f32(p, u), dn_vsplat_f32( 0.3333109617f));
    p            = dn_vadd_f32(dn_vmul_f32(p, u), dn_vsplat_f32(-0.4999998212f));
    p            = dn_vadd_f32(dn_vmul_f32(p, u), dn_vsplat_f32( 1.0f));
    return dn_vadd_f32(rx, dn_vmul_f32(u, p));
}

/* Branch-free, loop-free 1-vector (32 heads) GDN gate_log = a * softplus(at + dt).
 * noinline prevents Clang from hoisting qf32 temps across caller loop branches (#34016). */
static __attribute__((noinline)) void dn_hvx_gate_log_vec32(
    float * restrict gl_dst, const float * restrict at,
    const float * restrict dt, const float * restrict a) {
    const HVX_Vector v_at = *(const HVX_Vector *)at;
    const HVX_Vector v_dt = *(const HVX_Vector *)dt;
    const HVX_Vector v_a  = *(const HVX_Vector *)a;
    const HVX_Vector sp   = dn_softplus_f32_hvx(dn_vadd_f32(v_at, v_dt));
    *(HVX_Vector *)gl_dst = dn_vmul_f32(v_a, sp);
}

/* Branch-free, loop-free 1-vector (32 heads) GDN gate_log + g_exp = exp(gate_log) (a <= 0).
 * noinline prevents Clang from hoisting qf32 temps across caller loop branches (#34016). */
static __attribute__((noinline)) void dn_hvx_gate_log_exp_vec32(
    float * restrict gl_dst, float * restrict ge_dst,
    const float * restrict at, const float * restrict dt, const float * restrict a) {
    const HVX_Vector v_at = *(const HVX_Vector *)at;
    const HVX_Vector v_dt = *(const HVX_Vector *)dt;
    const HVX_Vector v_a  = *(const HVX_Vector *)a;
    const HVX_Vector sp   = dn_softplus_f32_hvx(dn_vadd_f32(v_at, v_dt));
    const HVX_Vector gl   = dn_vmul_f32(v_a, sp);
    *(HVX_Vector *)gl_dst = gl;
    *(HVX_Vector *)ge_dst = dn_exp_neg_f32_deg6(gl);
}

static inline HVX_Vector dn_prefix_scan_f32(HVX_Vector v, HVX_Vector carry_in) {
    const HVX_Vector zero = Q6_V_vzero();
    v = dn_vadd_f32(v, Q6_V_vlalign_VVR(v, zero,  4));
    v = dn_vadd_f32(v, Q6_V_vlalign_VVR(v, zero,  8));
    v = dn_vadd_f32(v, Q6_V_vlalign_VVR(v, zero, 16));
    v = dn_vadd_f32(v, Q6_V_vlalign_VVR(v, zero, 32));
    v = dn_vadd_f32(v, Q6_V_vlalign_VVR(v, zero, 64));
    return dn_vadd_f32(v, carry_in);
}

static inline void dn_transpose_stage1_8rows(HVX_Vector * restrict t0,
                                             HVX_Vector * restrict t1,
                                             uint32_t g,
                                             HVX_Vector r0, HVX_Vector r1,
                                             HVX_Vector r2, HVX_Vector r3,
                                             HVX_Vector r4, HVX_Vector r5,
                                             HVX_Vector r6, HVX_Vector r7) {
    HVX_VectorPair p01 = Q6_W_vshuff_VVR(r1, r0, -4);
    HVX_VectorPair p23 = Q6_W_vshuff_VVR(r3, r2, -4);
    HVX_VectorPair p45 = Q6_W_vshuff_VVR(r5, r4, -4);
    HVX_VectorPair p67 = Q6_W_vshuff_VVR(r7, r6, -4);
    r0 = Q6_V_lo_W(p01); r1 = Q6_V_hi_W(p01);
    r2 = Q6_V_lo_W(p23); r3 = Q6_V_hi_W(p23);
    r4 = Q6_V_lo_W(p45); r5 = Q6_V_hi_W(p45);
    r6 = Q6_V_lo_W(p67); r7 = Q6_V_hi_W(p67);

    HVX_VectorPair p02 = Q6_W_vshuff_VVR(r2, r0, -8);
    HVX_VectorPair p13 = Q6_W_vshuff_VVR(r3, r1, -8);
    HVX_VectorPair p46 = Q6_W_vshuff_VVR(r6, r4, -8);
    HVX_VectorPair p57 = Q6_W_vshuff_VVR(r7, r5, -8);
    r0 = Q6_V_lo_W(p02); r2 = Q6_V_hi_W(p02);
    r1 = Q6_V_lo_W(p13); r3 = Q6_V_hi_W(p13);
    r4 = Q6_V_lo_W(p46); r6 = Q6_V_hi_W(p46);
    r5 = Q6_V_lo_W(p57); r7 = Q6_V_hi_W(p57);

    HVX_VectorPair p04 = Q6_W_vshuff_VVR(r4, r0, -16);
    HVX_VectorPair p15 = Q6_W_vshuff_VVR(r5, r1, -16);
    HVX_VectorPair p26 = Q6_W_vshuff_VVR(r6, r2, -16);
    HVX_VectorPair p37 = Q6_W_vshuff_VVR(r7, r3, -16);

    t0[ 0 + g] = Q6_V_lo_W(p04); t0[ 4 + g] = Q6_V_hi_W(p04);
    t1[ 0 + g] = Q6_V_lo_W(p15); t1[ 4 + g] = Q6_V_hi_W(p15);
    t0[ 8 + g] = Q6_V_lo_W(p26); t0[12 + g] = Q6_V_hi_W(p26);
    t1[ 8 + g] = Q6_V_lo_W(p37); t1[12 + g] = Q6_V_hi_W(p37);
}

/* Transposes K[64, 128] FP16 -> BOTH k_col_tiles[2][4] AND kt_row_tiles[4][2] in ONE pass! */
static __attribute__((noinline)) void dn_pp_transpose_k_both(uint16_t * restrict k_col_tiles,
                                                             uint16_t * restrict kt_row_tiles,
                                                             const uint16_t * restrict k_f16) {
    const size_t rstride = 128u * sizeof(uint16_t);
    for (uint32_t ct = 0u; ct < 2u; ct++) {
        const uint8_t *row_src = (const uint8_t *)(k_f16 + (size_t)ct * 32u * 128u);
        for (uint32_t i = 0u; i < 2u; i++) {
            HVX_Vector * restrict c0 = (HVX_Vector *)(k_col_tiles  + (size_t)(ct * 4u + 2u * i + 0u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict c1 = (HVX_Vector *)(k_col_tiles  + (size_t)(ct * 4u + 2u * i + 1u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict r0 = (HVX_Vector *)(kt_row_tiles + (size_t)((2u * i + 0u) * 2u + ct) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict r1 = (HVX_Vector *)(kt_row_tiles + (size_t)((2u * i + 1u) * 2u + ct) * Q4_GDN_HMX_TILE_ELMS);
            const uint8_t *src_col = row_src + (size_t)i * 128u;
            for (uint32_t g = 0u; g < 4u; g++) {
                const uint8_t *p = src_col + (size_t)(8u * g) * rstride;
                HVX_Vector v0 = *(const HVX_Vector *)p; p += rstride;
                HVX_Vector v1 = *(const HVX_Vector *)p; p += rstride;
                HVX_Vector v2 = *(const HVX_Vector *)p; p += rstride;
                HVX_Vector v3 = *(const HVX_Vector *)p; p += rstride;
                HVX_Vector v4 = *(const HVX_Vector *)p; p += rstride;
                HVX_Vector v5 = *(const HVX_Vector *)p; p += rstride;
                HVX_Vector v6 = *(const HVX_Vector *)p; p += rstride;
                HVX_Vector v7 = *(const HVX_Vector *)p;
                dn_transpose_stage1_8rows(c0, c1, g, v0, v1, v2, v3, v4, v5, v6, v7);
            }
            for (uint32_t t = 0u; t < 2u; t++) {
                HVX_Vector *dst_c = t ? c1 : c0;
                HVX_Vector *dst_r = t ? r1 : r0;
                for (uint32_t p0 = 0u; p0 < 16u; p0 += 4u) {
                    HVX_Vector a = dst_c[p0 + 0u];
                    HVX_Vector b = dst_c[p0 + 1u];
                    HVX_Vector c = dst_c[p0 + 2u];
                    HVX_Vector d = dst_c[p0 + 3u];
                    HVX_VectorPair pab  = Q6_W_vshuff_VVR(b, a, -32);
                    HVX_VectorPair pcd  = Q6_W_vshuff_VVR(d, c, -32);
                    HVX_VectorPair out0 = Q6_W_vshuff_VVR(Q6_V_lo_W(pcd), Q6_V_lo_W(pab), -64);
                    HVX_VectorPair out1 = Q6_W_vshuff_VVR(Q6_V_hi_W(pcd), Q6_V_hi_W(pab), -64);
                    HVX_Vector y0 = Q6_V_lo_W(out0), y1 = Q6_V_hi_W(out0);
                    HVX_Vector y2 = Q6_V_lo_W(out1), y3 = Q6_V_hi_W(out1);
                    dst_c[p0 + 0u] = y0; dst_r[p0 + 0u] = y0;
                    dst_c[p0 + 1u] = y1; dst_r[p0 + 1u] = y1;
                    dst_c[p0 + 2u] = y2; dst_r[p0 + 2u] = y2;
                    dst_c[p0 + 3u] = y3; dst_r[p0 + 3u] = y3;
                }
            }
        }
    }
}

/* Fused DDR S (FP32 or FP16) [128,128] -> VTCM s_state (FP32) + VTCM s_col_tiles (FP16, ZERO vshuff!) */
static __attribute__((noinline)) void dn_pp_hvx_load_s(dn_pp_head_t *h, const void *layer_s_ddr,
                                                       int s_in_f16) {
    float * restrict st = h->s_state;
    if (s_in_f16) {
        const uint16_t *src16 = (const uint16_t *)layer_s_ddr + (size_t)h->vh * (128u * 128u);
        q4_hvx_f16_to_f32_v81(src16, st, 128u * 128u);
        /* Materialize clamp constants AFTER call so Clang emits 0 HVX stack spills! */
        const HVX_Vector vmax = dn_vsplat_f32(65504.0f);
        const HVX_Vector vmin = dn_vsplat_f32(-65504.0f);
        for (uint32_t r0 = 0u; r0 < 4u; r0++) {
            HVX_Vector * restrict tc0 = (HVX_Vector *)(h->s_col_tiles + (size_t)(0u * 4u + r0) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict tc1 = (HVX_Vector *)(h->s_col_tiles + (size_t)(1u * 4u + r0) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict tc2 = (HVX_Vector *)(h->s_col_tiles + (size_t)(2u * 4u + r0) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict tc3 = (HVX_Vector *)(h->s_col_tiles + (size_t)(3u * 4u + r0) * Q4_GDN_HMX_TILE_ELMS);
            const HVX_Vector *sp = (const HVX_Vector *)(st + (size_t)r0 * 32u * 128u);
            #pragma nounroll
            for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                const HVX_Vector a0 = sp[0], a1 = sp[1], a2 = sp[2], a3 = sp[3];
                const HVX_Vector b0 = sp[4], b1 = sp[5], b2 = sp[6], b3 = sp[7];
                sp += 8;
                tc0[r1] = dn_f32_to_f16_shuff(dn_vclamp_f32(a0, vmin, vmax), dn_vclamp_f32(b0, vmin, vmax));
                tc1[r1] = dn_f32_to_f16_shuff(dn_vclamp_f32(a1, vmin, vmax), dn_vclamp_f32(b1, vmin, vmax));
                tc2[r1] = dn_f32_to_f16_shuff(dn_vclamp_f32(a2, vmin, vmax), dn_vclamp_f32(b2, vmin, vmax));
                tc3[r1] = dn_f32_to_f16_shuff(dn_vclamp_f32(a3, vmin, vmax), dn_vclamp_f32(b3, vmin, vmax));
            }
        }
        return;
    }
    const HVX_Vector vmax = dn_vsplat_f32(65504.0f);
    const HVX_Vector vmin = dn_vsplat_f32(-65504.0f);
    const float *src = (const float *)layer_s_ddr + (size_t)h->vh * (128u * 128u);
    for (uint32_t r0 = 0u; r0 < 4u; r0++) {
        HVX_Vector * restrict tc0 = (HVX_Vector *)(h->s_col_tiles + (size_t)(0u * 4u + r0) * Q4_GDN_HMX_TILE_ELMS);
        HVX_Vector * restrict tc1 = (HVX_Vector *)(h->s_col_tiles + (size_t)(1u * 4u + r0) * Q4_GDN_HMX_TILE_ELMS);
        HVX_Vector * restrict tc2 = (HVX_Vector *)(h->s_col_tiles + (size_t)(2u * 4u + r0) * Q4_GDN_HMX_TILE_ELMS);
        HVX_Vector * restrict tc3 = (HVX_Vector *)(h->s_col_tiles + (size_t)(3u * 4u + r0) * Q4_GDN_HMX_TILE_ELMS);
        const HVX_Vector *sp = (const HVX_Vector *)(src + (size_t)r0 * 32u * 128u);
        HVX_Vector *dp       = (HVX_Vector *)(st  + (size_t)r0 * 32u * 128u);
        #pragma nounroll
        for (uint32_t r1 = 0u; r1 < 16u; r1++) {
            const HVX_Vector a0 = sp[0], a1 = sp[1], a2 = sp[2], a3 = sp[3];
            const HVX_Vector b0 = sp[4], b1 = sp[5], b2 = sp[6], b3 = sp[7];
            sp += 8;
            dp[0] = a0; dp[1] = a1; dp[2] = a2; dp[3] = a3;
            dp[4] = b0; dp[5] = b1; dp[6] = b2; dp[7] = b3;
            dp += 8;
            tc0[r1] = dn_f32_to_f16_shuff(dn_vclamp_f32(a0, vmin, vmax), dn_vclamp_f32(b0, vmin, vmax));
            tc1[r1] = dn_f32_to_f16_shuff(dn_vclamp_f32(a1, vmin, vmax), dn_vclamp_f32(b1, vmin, vmax));
            tc2[r1] = dn_f32_to_f16_shuff(dn_vclamp_f32(a2, vmin, vmax), dn_vclamp_f32(b2, vmin, vmax));
            tc3[r1] = dn_f32_to_f16_shuff(dn_vclamp_f32(a3, vmin, vmax), dn_vclamp_f32(b3, vmin, vmax));
        }
    }
}

/* Phase 1a gate/decay helper (noinline so qf32 liveness ends cleanly before qk_owner branch!). */
static __attribute__((noinline)) void dn_pp_hvx_phase1a_gates(dn_pp_head_t *h,
                                                              const float *gate_log,
                                                              const float *beta,
                                                              uint32_t t0, uint32_t bt,
                                                              uint32_t buf_idx,
                                                              uint32_t *lam_pairs_out) {
    float g_l1[64] __attribute__((aligned(128)));
    float b_l1[64] __attribute__((aligned(128)));
    const uint32_t vh = h->vh;
    for (uint32_t t = 0u; t < bt; t++) {
        g_l1[t] = gate_log[(size_t)(t0 + t) * 32u + vh];
        b_l1[t] = beta[(size_t)(t0 + t) * 32u + vh];
    }
    for (uint32_t t = bt; t < 64u; t++) {
        g_l1[t] = 0.0f;
        b_l1[t] = 0.0f;
    }
    ((HVX_Vector *)h->b_f32)[0] = ((const HVX_Vector *)b_l1)[0];
    ((HVX_Vector *)h->b_f32)[1] = ((const HVX_Vector *)b_l1)[1];

    const HVX_Vector v_g0  = ((const HVX_Vector *)g_l1)[0];
    const HVX_Vector v_g1  = ((const HVX_Vector *)g_l1)[1];
    const HVX_Vector v_gm0 = dn_prefix_scan_f32(v_g0, Q6_V_vzero());
    const HVX_Vector v_car = Q6_V_vror_VR(v_gm0, 124);
    /* Broadcast lane 0 of v_car (which was lane 31 of v_gm0) via L1D scalar splat */
    ((HVX_Vector *)g_l1)[0] = v_car;
    const HVX_Vector v_gm1 = dn_prefix_scan_f32(v_g1, dn_vsplat_f32(g_l1[0]));
    ((HVX_Vector *)h->gamma_f32)[0] = v_gm0;
    ((HVX_Vector *)h->gamma_f32)[1] = v_gm1;

    const HVX_Vector v_l0 = dn_exp_neg_f32(v_gm0);
    const HVX_Vector v_l1 = dn_exp_neg_f32(v_gm1);
    ((HVX_Vector *)g_l1)[1] = v_l1;
    h->decay_end[buf_idx] = g_l1[63]; /* exact exp(G[bt-1]) since g[bt..63]==0! */

    const HVX_Vector v_lhf = dn_f32_to_f16(v_l0, v_l1);
    *(HVX_Vector *)h->lam_f16    = v_lhf;
    *(HVX_Vector *)lam_pairs_out = v_lhf;
    *(HVX_Vector *)h->b_f16      = dn_f32_to_f16(((const HVX_Vector *)b_l1)[0], ((const HVX_Vector *)b_l1)[1]);
}

/* Phase 1a: prefix scan g -> gamma/lambda + K DDR/L2 -> (k_row, k_prime, k_col, kt_row[buf])
 * G3: when !h->qk_owner (odd head of 2:1 GQA pair), skips k_row/k_f16 & dn_pp_transpose_k_both! */
static __attribute__((noinline)) void dn_pp_hvx_phase1a(dn_pp_head_t *h,
                                                        const float *h_norm,
                                                        const float *gate_log,
                                                        const float *beta,
                                                        uint32_t t0, uint32_t bt,
                                                        uint32_t buf_idx,
                                                        int h_is_hc) {
    uint32_t lam_pairs[32] __attribute__((aligned(128)));
    dn_pp_hvx_phase1a_gates(h, gate_log, beta, t0, bt, buf_idx, lam_pairs);
    const uint32_t qh = h->qh;
    const int is_owner = h->qk_owner;

    const HVX_Vector *k_f16_base = (h_is_hc == 2)
        ? ((const HVX_Vector *)h_norm + (size_t)(16u + qh) * 128u) : NULL;
    const float *k_base = (h_is_hc == 1) ? (h_norm + 131072u + (size_t)qh * (64u * 128u))
                                         : (h_norm + (size_t)t0 * 8192u + 2048u + (size_t)qh * 128u);
    const size_t k_tstr = (h_is_hc == 1) ? 128u : 8192u;

    if (is_owner) {
        #pragma unroll
        for (uint32_t r0 = 0u; r0 < 2u; r0++) {
            HVX_Vector * restrict kr0 = (HVX_Vector *)(h->k_row_tiles       + (size_t)(r0 * 4u + 0u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict kr1 = (HVX_Vector *)(h->k_row_tiles       + (size_t)(r0 * 4u + 1u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict kr2 = (HVX_Vector *)(h->k_row_tiles       + (size_t)(r0 * 4u + 2u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict kr3 = (HVX_Vector *)(h->k_row_tiles       + (size_t)(r0 * 4u + 3u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict kp0 = (HVX_Vector *)(h->k_prime_row_tiles + (size_t)(r0 * 4u + 0u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict kp1 = (HVX_Vector *)(h->k_prime_row_tiles + (size_t)(r0 * 4u + 1u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict kp2 = (HVX_Vector *)(h->k_prime_row_tiles + (size_t)(r0 * 4u + 2u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict kp3 = (HVX_Vector *)(h->k_prime_row_tiles + (size_t)(r0 * 4u + 3u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict kf  = (HVX_Vector *)(h->k_f16 + (size_t)r0 * 32u * 128u);
            const uint32_t *lp        = lam_pairs + r0 * 16u;

            if (k_f16_base) {
                const HVX_Vector *cp = k_f16_base + (size_t)r0 * 64u;
                #pragma nounroll
                for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                    const HVX_Vector c0 = cp[0], c1 = cp[1], c2 = cp[2], c3 = cp[3];
                    cp += 4;
                    const HVX_Vector vl = Q6_V_vsplat_R((int32_t)lp[r1]);
                    kr0[r1] = c0; kr1[r1] = c1; kr2[r1] = c2; kr3[r1] = c3;
                    kp0[r1] = dn_vmul_f16(c0, vl);
                    kp1[r1] = dn_vmul_f16(c1, vl);
                    kp2[r1] = dn_vmul_f16(c2, vl);
                    kp3[r1] = dn_vmul_f16(c3, vl);
                    const HVX_VectorPair d01 = Q6_W_vdeal_VVR(c1, c0, -2);
                    const HVX_VectorPair d23 = Q6_W_vdeal_VVR(c3, c2, -2);
                    kf[0] = Q6_V_lo_W(d01); kf[1] = Q6_V_lo_W(d23);
                    kf[2] = Q6_V_hi_W(d01); kf[3] = Q6_V_hi_W(d23);
                    kf += 4;
                }
            } else {
                #pragma nounroll
                for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                    const uint32_t t_even = r0 * 32u + 2u * r1;
                    const uint32_t t_odd  = t_even + 1u;
                    const HVX_Vector *pa = (t_even < bt)
                        ? (const HVX_Vector *)(k_base + (size_t)t_even * k_tstr)
                        : (const HVX_Vector *)dn_zero_row_128;
                    const HVX_Vector *pb = (t_odd < bt)
                        ? (const HVX_Vector *)(k_base + (size_t)t_odd * k_tstr)
                        : (const HVX_Vector *)dn_zero_row_128;
                    const HVX_Vector c0 = dn_f32_to_f16_shuff(pa[0], pb[0]);
                    const HVX_Vector c1 = dn_f32_to_f16_shuff(pa[1], pb[1]);
                    const HVX_Vector c2 = dn_f32_to_f16_shuff(pa[2], pb[2]);
                    const HVX_Vector c3 = dn_f32_to_f16_shuff(pa[3], pb[3]);
                    const HVX_Vector vl = Q6_V_vsplat_R((int32_t)lp[r1]);
                    kr0[r1] = c0; kr1[r1] = c1; kr2[r1] = c2; kr3[r1] = c3;
                    kp0[r1] = dn_vmul_f16(c0, vl);
                    kp1[r1] = dn_vmul_f16(c1, vl);
                    kp2[r1] = dn_vmul_f16(c2, vl);
                    kp3[r1] = dn_vmul_f16(c3, vl);
                    const HVX_VectorPair d01 = Q6_W_vdeal_VVR(c1, c0, -2);
                    const HVX_VectorPair d23 = Q6_W_vdeal_VVR(c3, c2, -2);
                    kf[0] = Q6_V_lo_W(d01); kf[1] = Q6_V_lo_W(d23);
                    kf[2] = Q6_V_hi_W(d01); kf[3] = Q6_V_hi_W(d23);
                    kf += 4;
                }
            }
        }
        dn_pp_transpose_k_both(h->k_col_tiles, h->kt_row_tiles[buf_idx], h->k_f16);
    } else {
        #pragma unroll
        for (uint32_t r0 = 0u; r0 < 2u; r0++) {
            HVX_Vector * restrict kp0 = (HVX_Vector *)(h->k_prime_row_tiles + (size_t)(r0 * 4u + 0u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict kp1 = (HVX_Vector *)(h->k_prime_row_tiles + (size_t)(r0 * 4u + 1u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict kp2 = (HVX_Vector *)(h->k_prime_row_tiles + (size_t)(r0 * 4u + 2u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict kp3 = (HVX_Vector *)(h->k_prime_row_tiles + (size_t)(r0 * 4u + 3u) * Q4_GDN_HMX_TILE_ELMS);
            const uint32_t *lp        = lam_pairs + r0 * 16u;

            if (k_f16_base) {
                const HVX_Vector *cp = k_f16_base + (size_t)r0 * 64u;
                #pragma nounroll
                for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                    const HVX_Vector vl = Q6_V_vsplat_R((int32_t)lp[r1]);
                    kp0[r1] = dn_vmul_f16(cp[0], vl);
                    kp1[r1] = dn_vmul_f16(cp[1], vl);
                    kp2[r1] = dn_vmul_f16(cp[2], vl);
                    kp3[r1] = dn_vmul_f16(cp[3], vl);
                    cp += 4;
                }
            } else {
                #pragma nounroll
                for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                    const uint32_t t_even = r0 * 32u + 2u * r1;
                    const uint32_t t_odd  = t_even + 1u;
                    const HVX_Vector *pa = (t_even < bt)
                        ? (const HVX_Vector *)(k_base + (size_t)t_even * k_tstr)
                        : (const HVX_Vector *)dn_zero_row_128;
                    const HVX_Vector *pb = (t_odd < bt)
                        ? (const HVX_Vector *)(k_base + (size_t)t_odd * k_tstr)
                        : (const HVX_Vector *)dn_zero_row_128;
                    const HVX_Vector c0 = dn_f32_to_f16_shuff(pa[0], pb[0]);
                    const HVX_Vector c1 = dn_f32_to_f16_shuff(pa[1], pb[1]);
                    const HVX_Vector c2 = dn_f32_to_f16_shuff(pa[2], pb[2]);
                    const HVX_Vector c3 = dn_f32_to_f16_shuff(pa[3], pb[3]);
                    const HVX_Vector vl = Q6_V_vsplat_R((int32_t)lp[r1]);
                    kp0[r1] = dn_vmul_f16(c0, vl);
                    kp1[r1] = dn_vmul_f16(c1, vl);
                    kp2[r1] = dn_vmul_f16(c2, vl);
                    kp3[r1] = dn_vmul_f16(c3, vl);
                }
            }
        }
    }
}

/* Phase 1b: Q DDR/L2 -> (q_row, q_prime) + exact FP32-diff -> exp2_neg_f16 decay_a[64][64] */
static __attribute__((noinline)) void dn_pp_hvx_phase1b(dn_pp_head_t *h,
                                                        const float *h_norm,
                                                        uint32_t t0, uint32_t bt,
                                                        int h_is_hc) {
    uint32_t lam_pairs[32] __attribute__((aligned(128)));
    *(HVX_Vector *)lam_pairs = *(const HVX_Vector *)h->lam_f16;
    const uint32_t qh = h->qh;
    const int is_owner = h->qk_owner;
    const HVX_Vector *q_f16_base = (h_is_hc == 2)
        ? ((const HVX_Vector *)h_norm + (size_t)qh * 128u) : NULL;
    const float *q_base = (h_is_hc == 1) ? (h_norm + (size_t)qh * (64u * 128u))
                                         : (h_norm + (size_t)t0 * 8192u + (size_t)qh * 128u);
    const size_t q_tstr = (h_is_hc == 1) ? 128u : 8192u;

    if (is_owner) {
        #pragma unroll
        for (uint32_t r0 = 0u; r0 < 2u; r0++) {
            HVX_Vector * restrict qr0 = (HVX_Vector *)(h->q_row_tiles       + (size_t)(r0 * 4u + 0u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict qr1 = (HVX_Vector *)(h->q_row_tiles       + (size_t)(r0 * 4u + 1u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict qr2 = (HVX_Vector *)(h->q_row_tiles       + (size_t)(r0 * 4u + 2u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict qr3 = (HVX_Vector *)(h->q_row_tiles       + (size_t)(r0 * 4u + 3u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict qp0 = (HVX_Vector *)(h->q_prime_row_tiles + (size_t)(r0 * 4u + 0u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict qp1 = (HVX_Vector *)(h->q_prime_row_tiles + (size_t)(r0 * 4u + 1u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict qp2 = (HVX_Vector *)(h->q_prime_row_tiles + (size_t)(r0 * 4u + 2u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict qp3 = (HVX_Vector *)(h->q_prime_row_tiles + (size_t)(r0 * 4u + 3u) * Q4_GDN_HMX_TILE_ELMS);
            const uint32_t *lp        = lam_pairs + r0 * 16u;

            if (q_f16_base) {
                const HVX_Vector *cp = q_f16_base + (size_t)r0 * 64u;
                #pragma nounroll
                for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                    const HVX_Vector c0 = cp[0], c1 = cp[1], c2 = cp[2], c3 = cp[3];
                    cp += 4;
                    const HVX_Vector vl = Q6_V_vsplat_R((int32_t)lp[r1]);
                    qr0[r1] = c0; qr1[r1] = c1; qr2[r1] = c2; qr3[r1] = c3;
                    qp0[r1] = dn_vmul_f16(c0, vl);
                    qp1[r1] = dn_vmul_f16(c1, vl);
                    qp2[r1] = dn_vmul_f16(c2, vl);
                    qp3[r1] = dn_vmul_f16(c3, vl);
                }
            } else {
                #pragma nounroll
                for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                    const uint32_t t_even = r0 * 32u + 2u * r1;
                    const uint32_t t_odd  = t_even + 1u;
                    const HVX_Vector *pa = (t_even < bt)
                        ? (const HVX_Vector *)(q_base + (size_t)t_even * q_tstr)
                        : (const HVX_Vector *)dn_zero_row_128;
                    const HVX_Vector *pb = (t_odd < bt)
                        ? (const HVX_Vector *)(q_base + (size_t)t_odd * q_tstr)
                        : (const HVX_Vector *)dn_zero_row_128;
                    const HVX_Vector c0 = dn_f32_to_f16_shuff(pa[0], pb[0]);
                    const HVX_Vector c1 = dn_f32_to_f16_shuff(pa[1], pb[1]);
                    const HVX_Vector c2 = dn_f32_to_f16_shuff(pa[2], pb[2]);
                    const HVX_Vector c3 = dn_f32_to_f16_shuff(pa[3], pb[3]);
                    const HVX_Vector vl = Q6_V_vsplat_R((int32_t)lp[r1]);
                    qr0[r1] = c0; qr1[r1] = c1; qr2[r1] = c2; qr3[r1] = c3;
                    qp0[r1] = dn_vmul_f16(c0, vl);
                    qp1[r1] = dn_vmul_f16(c1, vl);
                    qp2[r1] = dn_vmul_f16(c2, vl);
                    qp3[r1] = dn_vmul_f16(c3, vl);
                }
            }
        }
    } else {
        #pragma unroll
        for (uint32_t r0 = 0u; r0 < 2u; r0++) {
            HVX_Vector * restrict qp0 = (HVX_Vector *)(h->q_prime_row_tiles + (size_t)(r0 * 4u + 0u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict qp1 = (HVX_Vector *)(h->q_prime_row_tiles + (size_t)(r0 * 4u + 1u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict qp2 = (HVX_Vector *)(h->q_prime_row_tiles + (size_t)(r0 * 4u + 2u) * Q4_GDN_HMX_TILE_ELMS);
            HVX_Vector * restrict qp3 = (HVX_Vector *)(h->q_prime_row_tiles + (size_t)(r0 * 4u + 3u) * Q4_GDN_HMX_TILE_ELMS);
            const uint32_t *lp        = lam_pairs + r0 * 16u;

            if (q_f16_base) {
                const HVX_Vector *cp = q_f16_base + (size_t)r0 * 64u;
                #pragma nounroll
                for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                    const HVX_Vector vl = Q6_V_vsplat_R((int32_t)lp[r1]);
                    qp0[r1] = dn_vmul_f16(cp[0], vl);
                    qp1[r1] = dn_vmul_f16(cp[1], vl);
                    qp2[r1] = dn_vmul_f16(cp[2], vl);
                    qp3[r1] = dn_vmul_f16(cp[3], vl);
                    cp += 4;
                }
            } else {
                #pragma nounroll
                for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                    const uint32_t t_even = r0 * 32u + 2u * r1;
                    const uint32_t t_odd  = t_even + 1u;
                    const HVX_Vector *pa = (t_even < bt)
                        ? (const HVX_Vector *)(q_base + (size_t)t_even * q_tstr)
                        : (const HVX_Vector *)dn_zero_row_128;
                    const HVX_Vector *pb = (t_odd < bt)
                        ? (const HVX_Vector *)(q_base + (size_t)t_odd * q_tstr)
                        : (const HVX_Vector *)dn_zero_row_128;
                    const HVX_Vector c0 = dn_f32_to_f16_shuff(pa[0], pb[0]);
                    const HVX_Vector c1 = dn_f32_to_f16_shuff(pa[1], pb[1]);
                    const HVX_Vector c2 = dn_f32_to_f16_shuff(pa[2], pb[2]);
                    const HVX_Vector c3 = dn_f32_to_f16_shuff(pa[3], pb[3]);
                    const HVX_Vector vl = Q6_V_vsplat_R((int32_t)lp[r1]);
                    qp0[r1] = dn_vmul_f16(c0, vl);
                    qp1[r1] = dn_vmul_f16(c1, vl);
                    qp2[r1] = dn_vmul_f16(c2, vl);
                    qp3[r1] = dn_vmul_f16(c3, vl);
                }
            }
        }
    }

    /* Wave 4C (W4C-G2): 4-row interleaved bare-metal ASM exact FP32->FP16 lower-triangular decay_a! */
    q4_hvx_gdn_decay_a_64x64_v81(h->decay_a, h->gamma_f32);
}

/* Phase 2: Build L00/L10/L11 from HMX kk_tiles -> Wave 2B-1 (MobiInfer#213) lockstep dual
 * 32x32 .S triangular solve A00, A11, -A11 in ONE pass (0 qf32 live across calls!). */
static __attribute__((noinline)) void dn_pp_hvx_phase2(dn_pp_head_t *h, uint16_t * restrict l_l2_buf) {
    HVX_Vector * restrict p_l0_blk   = (HVX_Vector *)(l_l2_buf + 0u);
    HVX_Vector * restrict p_l1_blk   = (HVX_Vector *)(l_l2_buf + 1088u);
    HVX_Vector * restrict p_l10_tile = (HVX_Vector *)(h->vtcm_m);

    const HVX_Vector *kk00 = (const HVX_Vector *)(h->kk_tiles + 0u * Q4_GDN_HMX_TILE_ELMS);
    const HVX_Vector *kk01 = (const HVX_Vector *)(h->kk_tiles + 1u * Q4_GDN_HMX_TILE_ELMS);
    const HVX_Vector *kk10 = (const HVX_Vector *)(h->kk_tiles + 2u * Q4_GDN_HMX_TILE_ELMS);
    const HVX_Vector *kk11 = (const HVX_Vector *)(h->kk_tiles + 3u * Q4_GDN_HMX_TILE_ELMS);
    HVX_Vector * restrict tile01 = (HVX_Vector *)(h->inv_row_tiles + 1u * Q4_GDN_HMX_TILE_ELMS);

    float b_l1[64] __attribute__((aligned(128)));
    ((HVX_Vector *)b_l1)[0] = ((const HVX_Vector *)h->b_f32)[0];
    ((HVX_Vector *)b_l1)[1] = ((const HVX_Vector *)h->b_f32)[1];
    #pragma nounroll
    for (uint32_t r = 0u; r < 16u; r++) tile01[r] = Q6_V_vzero();

    const HVX_Vector *p_dec = (const HVX_Vector *)h->decay_a;
    const HVX_VectorPred q64 = Q6_Q_vsetq2_R(64);
    #pragma nounroll
    for (uint32_t r = 0u; r < 16u; r++) {
        const uint32_t t0 = 2u * r, t1 = t0 + 1u;
        const HVX_VectorPair kk_p = Q6_W_vdeal_VVR(kk01[r], kk00[r], -2);
        const HVX_Vector vb0 = dn_vsplat_f32(b_l1[t0]);
        const HVX_Vector vb1 = dn_vsplat_f32(b_l1[t1]);
        const HVX_Vector r0  = dn_vmul3_hf_wqf32_f32(Q6_V_lo_W(kk_p), p_dec[t0], vb0);
        const HVX_Vector r1  = dn_vmul3_hf_wqf32_f32(Q6_V_hi_W(kk_p), p_dec[t1], vb1);
        p_l0_blk[r] = Q6_V_vmux_QVV(q64, r0, Q6_V_vror_VR(r1, 64));
    }
    #pragma nounroll
    for (uint32_t r = 0u; r < 16u; r++) {
        const uint32_t t0 = 32u + 2u * r, t1 = t0 + 1u;
        const HVX_VectorPair kk_p = Q6_W_vdeal_VVR(kk11[r], kk10[r], -2);
        const HVX_Vector vb0 = dn_vsplat_f32(b_l1[t0]);
        const HVX_Vector vb1 = dn_vsplat_f32(b_l1[t1]);
        const HVX_Vector r0  = dn_vmul3_hf_wqf32_f32(Q6_V_lo_W(kk_p), p_dec[t0], vb0);
        const HVX_Vector r1  = dn_vmul3_hf_wqf32_f32(Q6_V_hi_W(kk_p), p_dec[t1], vb1);
        const HVX_VectorPair vp_l10 = Q6_W_vshuff_VVR(r1, r0, -2);
        p_l10_tile[r] = Q6_V_lo_W(vp_l10);
        p_l1_blk[r]   = Q6_V_vmux_QVV(q64, Q6_V_vror_VR(r0, 64), r1);
    }
    q4_hvx_gdn_invert_dual32x32_v81(h->inv_row_tiles + 0u * Q4_GDN_HMX_TILE_ELMS,
                                    h->inv_row_tiles + 3u * Q4_GDN_HMX_TILE_ELMS,
                                    h->vtcm_m + Q4_GDN_HMX_TILE_ELMS,
                                    l_l2_buf);
}

/* Phase 3: V' = beta*(V_ddr/L2 - V_inter) -> v_prime_col_tiles + A_row = QK * decay_a
 * Wave 2B-1 (llama.cpp#34660): Exact Wqf32 / Q6_Wsf_vmpyacc_WsfVhfVhf + native FP16 clamp! */
static __attribute__((noinline)) void dn_pp_hvx_phase3(dn_pp_head_t *h,
                                                       const float *h_norm,
                                                       uint32_t t0, uint32_t bt,
                                                       int h_is_hc) {
    float b_l1[64] __attribute__((aligned(128)));
    ((HVX_Vector *)b_l1)[0] = ((const HVX_Vector *)h->b_f32)[0];
    ((HVX_Vector *)b_l1)[1] = ((const HVX_Vector *)h->b_f32)[1];
    const HVX_Vector v_one_hf  = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector v_neg1_hf = Q6_Vh_vsplat_R((int32_t)(uint32_t)0xBC00u);
    const HVX_Vector vmin_hf   = Q6_Vh_vsplat_R((int32_t)(uint32_t)0xFBFFu);
    const HVX_Vector vmax_hf   = Q6_Vh_vsplat_R(0x7BFF);
    const uint32_t vh = h->vh;
    const HVX_Vector *v_f16_base = (h_is_hc == 2)
        ? ((const HVX_Vector *)h_norm + (size_t)(32u + vh) * 128u) : NULL;
    const float *v_base = (h_is_hc == 1) ? (h_norm + 262144u + (size_t)vh * (64u * 128u))
                                         : (h_norm + (size_t)t0 * 8192u + 4096u + (size_t)vh * 128u);
    const size_t v_tstr = (h_is_hc == 1) ? 128u : 8192u;

    #pragma unroll
    for (uint32_t r0 = 0u; r0 < 2u; r0++) {
        const HVX_Vector * restrict vi0 = (const HVX_Vector *)(h->v_inter_tiles     + (size_t)(r0 * 4u + 0u) * Q4_GDN_HMX_TILE_ELMS);
        const HVX_Vector * restrict vi1 = (const HVX_Vector *)(h->v_inter_tiles     + (size_t)(r0 * 4u + 1u) * Q4_GDN_HMX_TILE_ELMS);
        const HVX_Vector * restrict vi2 = (const HVX_Vector *)(h->v_inter_tiles     + (size_t)(r0 * 4u + 2u) * Q4_GDN_HMX_TILE_ELMS);
        const HVX_Vector * restrict vi3 = (const HVX_Vector *)(h->v_inter_tiles     + (size_t)(r0 * 4u + 3u) * Q4_GDN_HMX_TILE_ELMS);
        HVX_Vector * restrict       vp0 = (HVX_Vector *)(h->v_prime_col_tiles       + (size_t)(0u * 2u + r0) * Q4_GDN_HMX_TILE_ELMS);
        HVX_Vector * restrict       vp1 = (HVX_Vector *)(h->v_prime_col_tiles       + (size_t)(1u * 2u + r0) * Q4_GDN_HMX_TILE_ELMS);
        HVX_Vector * restrict       vp2 = (HVX_Vector *)(h->v_prime_col_tiles       + (size_t)(2u * 2u + r0) * Q4_GDN_HMX_TILE_ELMS);
        HVX_Vector * restrict       vp3 = (HVX_Vector *)(h->v_prime_col_tiles       + (size_t)(3u * 2u + r0) * Q4_GDN_HMX_TILE_ELMS);

        if (v_f16_base) {
            const HVX_Vector *cp = v_f16_base + (size_t)r0 * 64u;
            #pragma nounroll
            for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                const uint32_t te = r0 * 32u + 2u * r1;
                const HVX_Vector vbe = dn_vsplat_f32(b_l1[te]);
                const HVX_Vector vbo = dn_vsplat_f32(b_l1[te + 1u]);
                vp0[r1] = dn_vsub_hf_wqf32_mul_b_f16(cp[0], vi0[r1], v_one_hf, vbe, vbo, vmin_hf, vmax_hf);
                vp1[r1] = dn_vsub_hf_wqf32_mul_b_f16(cp[1], vi1[r1], v_one_hf, vbe, vbo, vmin_hf, vmax_hf);
                vp2[r1] = dn_vsub_hf_wqf32_mul_b_f16(cp[2], vi2[r1], v_one_hf, vbe, vbo, vmin_hf, vmax_hf);
                vp3[r1] = dn_vsub_hf_wqf32_mul_b_f16(cp[3], vi3[r1], v_one_hf, vbe, vbo, vmin_hf, vmax_hf);
                cp += 4;
            }
        } else {
            #pragma nounroll
            for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                const uint32_t t_even = r0 * 32u + 2u * r1;
                const uint32_t t_odd  = t_even + 1u;
                const HVX_Vector *pa = (t_even < bt)
                    ? (const HVX_Vector *)(v_base + (size_t)t_even * v_tstr)
                    : (const HVX_Vector *)dn_zero_row_128;
                const HVX_Vector *pb = (t_odd < bt)
                    ? (const HVX_Vector *)(v_base + (size_t)t_odd * v_tstr)
                    : (const HVX_Vector *)dn_zero_row_128;
                const HVX_Vector vbe = dn_vsplat_f32(b_l1[t_even]);
                const HVX_Vector vbo = dn_vsplat_f32(b_l1[t_odd]);
                vp0[r1] = dn_vsub_sf_hf_wqf32_mul_b_f16(pa[0], pb[0], vi0[r1], v_neg1_hf, vbe, vbo, vmin_hf, vmax_hf);
                vp1[r1] = dn_vsub_sf_hf_wqf32_mul_b_f16(pa[1], pb[1], vi1[r1], v_neg1_hf, vbe, vbo, vmin_hf, vmax_hf);
                vp2[r1] = dn_vsub_sf_hf_wqf32_mul_b_f16(pa[2], pb[2], vi2[r1], v_neg1_hf, vbe, vbo, vmin_hf, vmax_hf);
                vp3[r1] = dn_vsub_sf_hf_wqf32_mul_b_f16(pa[3], pb[3], vi3[r1], v_neg1_hf, vbe, vbo, vmin_hf, vmax_hf);
            }
        }
    }

    const HVX_Vector *p_dec = (const HVX_Vector *)h->decay_a;
    const HVX_Vector *qk00  = (const HVX_Vector *)(h->qk_tiles    + 0u * Q4_GDN_HMX_TILE_ELMS);
    const HVX_Vector *qk01  = (const HVX_Vector *)(h->qk_tiles    + 1u * Q4_GDN_HMX_TILE_ELMS);
    const HVX_Vector *qk10  = (const HVX_Vector *)(h->qk_tiles    + 2u * Q4_GDN_HMX_TILE_ELMS);
    const HVX_Vector *qk11  = (const HVX_Vector *)(h->qk_tiles    + 3u * Q4_GDN_HMX_TILE_ELMS);
    HVX_Vector * restrict a00 = (HVX_Vector *)(h->a_row_tiles + 0u * Q4_GDN_HMX_TILE_ELMS);
    HVX_Vector * restrict a01 = (HVX_Vector *)(h->a_row_tiles + 1u * Q4_GDN_HMX_TILE_ELMS);
    HVX_Vector * restrict a10 = (HVX_Vector *)(h->a_row_tiles + 2u * Q4_GDN_HMX_TILE_ELMS);
    HVX_Vector * restrict a11 = (HVX_Vector *)(h->a_row_tiles + 3u * Q4_GDN_HMX_TILE_ELMS);
    #pragma nounroll
    for (uint32_t r = 0u; r < 16u; r++) {
        const HVX_VectorPair ds = Q6_W_vshuff_VVR(p_dec[2u * r + 1u], p_dec[2u * r], -2);
        a00[r] = dn_vmul_f16(qk00[r], Q6_V_lo_W(ds));
        a01[r] = dn_vmul_f16(qk01[r], Q6_V_hi_W(ds));
    }
    #pragma nounroll
    for (uint32_t r = 0u; r < 16u; r++) {
        const HVX_VectorPair ds = Q6_W_vshuff_VVR(p_dec[32u + 2u * r + 1u], p_dec[32u + 2u * r], -2);
        a10[r] = dn_vmul_f16(qk10[r], Q6_V_lo_W(ds));
        a11[r] = dn_vmul_f16(qk11[r], Q6_V_hi_W(ds));
    }
}

/* Phase 4+5: In-place Delta *= decay_last (ZERO transpose!) + direct croton O -> o_out (ZERO vdeal!)
 * G2 + Wave 3C-2 (G-IN/G-FUSE): Supports FP32 or FP16 z_aux and L2-hot o_chunk_l2 (o_t0=0, o_stride=4128)! */
static __attribute__((noinline)) void dn_pp_hvx_phase4_5(dn_pp_head_t *h,
                                                         float *o_out,
                                                         uint32_t o_t0, uint32_t o_stride,
                                                         uint32_t z_t0, uint32_t bt,
                                                         const float *z_aux,
                                                         const uint16_t *z_aux_f16,
                                                         uint32_t z_stride,
                                                         const float *ssm_nw, float eps, int np1) {
    /* Phase 4: scale delta_tiles[c][r0] IN-PLACE by decay_a[63] = D[bt-1, 0..63] */
    uint32_t dl_l1[32] __attribute__((aligned(128)));
    *(HVX_Vector *)dl_l1 = ((const HVX_Vector *)h->decay_a)[63];
    for (uint32_t c = 0u; c < 4u; c++) {
        for (uint32_t r0 = 0u; r0 < 2u; r0++) {
            HVX_Vector * restrict dt = (HVX_Vector *)(h->delta_tiles + (size_t)(c * 2u + r0) * Q4_GDN_HMX_TILE_ELMS);
            const uint32_t *dl = dl_l1 + r0 * 16u;
            #pragma nounroll
            for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                dt[r1] = dn_vmul_f16(dt[r1], Q6_V_vsplat_R((int32_t)dl[r1]));
            }
        }
    }

    /* Phase 5: O = (O_inter + O_intra) * (1/sqrt(128)) [Wave 3E: 1-call fused RMSNorm*sigmoid(z)!] */
    const uint32_t vh = h->vh;
    const int has_z   = (z_aux != NULL || z_aux_f16 != NULL) ? 1 : 0;
    float o_l1[256] __attribute__((aligned(128))); /* even [0..127], odd [128..255]: 0 HVX spills across calls! */
    float nw_l1[128] __attribute__((aligned(128)));
    const float *nw_eff = ssm_nw;
    if (has_z) {
        if (ssm_nw && np1) {
            const HVX_Vector v_one = dn_vsplat_f32(1.0f);
            const HVX_Vector *sw = (const HVX_Vector *)ssm_nw;
            HVX_Vector *dw = (HVX_Vector *)nw_l1;
            dw[0] = dn_vadd_f32(sw[0], v_one); dw[1] = dn_vadd_f32(sw[1], v_one);
            dw[2] = dn_vadd_f32(sw[2], v_one); dw[3] = dn_vadd_f32(sw[3], v_one);
            nw_eff = nw_l1;
        } else if (!ssm_nw) {
            const HVX_Vector v_one = dn_vsplat_f32(1.0f);
            HVX_Vector *dw = (HVX_Vector *)nw_l1;
            dw[0] = v_one; dw[1] = v_one; dw[2] = v_one; dw[3] = v_one;
            nw_eff = nw_l1;
        }
        /* Wave 4A (W4A-2B): Single-call per-head fused VTCM O_inter+O_intra + RMSNorm + FP16-sigmoid(z)! */
        if (z_aux_f16 && bt > 0u) {
            q4_gdn_p5_f16z_arg_t pa;
            pa.o_dst         = o_out + (size_t)o_t0 * o_stride + (size_t)vh * 128u;
            pa.o_inter_tiles = h->o_inter_tiles;
            pa.o_intra_tiles = h->o_intra_tiles;
            pa.z_f16         = z_aux_f16 + (size_t)z_t0 * z_stride + (size_t)vh * 128u;
            pa.nw_eff128     = nw_eff;
            pa.o_stride_b    = o_stride * 4u;
            pa.z_stride_b    = z_stride * 2u;
            pa.bt            = bt;
            pa.eps           = eps;
            q4_hvx_gdn_phase5_norm_sigmul_chunk_f16z_v81(&pa);
            return;
        }
        /* Split has_z (FP32 z_aux) path: materialize HVX constants per-iter & store both
         * even/odd vectors into o_l1[0..255] BEFORE calling norm_sigmul (0 spills, 0 <v81 .cur->.qf32!). */
        for (uint32_t r0 = 0u; r0 < 2u; r0++) {
            const HVX_Vector * restrict oi0 = (const HVX_Vector *)(h->o_inter_tiles + (size_t)(r0 * 4u + 0u) * Q4_GDN_HMX_TILE_ELMS);
            const HVX_Vector * restrict oi1 = (const HVX_Vector *)(h->o_inter_tiles + (size_t)(r0 * 4u + 1u) * Q4_GDN_HMX_TILE_ELMS);
            const HVX_Vector * restrict oi2 = (const HVX_Vector *)(h->o_inter_tiles + (size_t)(r0 * 4u + 2u) * Q4_GDN_HMX_TILE_ELMS);
            const HVX_Vector * restrict oi3 = (const HVX_Vector *)(h->o_inter_tiles + (size_t)(r0 * 4u + 3u) * Q4_GDN_HMX_TILE_ELMS);
            const HVX_Vector * restrict oa0 = (const HVX_Vector *)(h->o_intra_tiles + (size_t)(r0 * 4u + 0u) * Q4_GDN_HMX_TILE_ELMS);
            const HVX_Vector * restrict oa1 = (const HVX_Vector *)(h->o_intra_tiles + (size_t)(r0 * 4u + 1u) * Q4_GDN_HMX_TILE_ELMS);
            const HVX_Vector * restrict oa2 = (const HVX_Vector *)(h->o_intra_tiles + (size_t)(r0 * 4u + 2u) * Q4_GDN_HMX_TILE_ELMS);
            const HVX_Vector * restrict oa3 = (const HVX_Vector *)(h->o_intra_tiles + (size_t)(r0 * 4u + 3u) * Q4_GDN_HMX_TILE_ELMS);
            #pragma nounroll
            for (uint32_t r1 = 0u; r1 < 16u; r1++) {
                const uint32_t t_even = r0 * 32u + 2u * r1;
                const uint32_t t_odd  = t_even + 1u;
                if (t_even >= bt) break;
                const HVX_Vector v_one_hf    = Q6_Vh_vsplat_R(0x3C00);
                const HVX_Vector v_scale_f32 = dn_vsplat_f32(0.08838834764831845f);
                HVX_Vector o0, o1, o2, o3;
                const HVX_Vector e0 = dn_vadd_hf_wqf32_scale_sf(oi0[r1], oa0[r1], v_one_hf, v_scale_f32, &o0);
                const HVX_Vector e1 = dn_vadd_hf_wqf32_scale_sf(oi1[r1], oa1[r1], v_one_hf, v_scale_f32, &o1);
                const HVX_Vector e2 = dn_vadd_hf_wqf32_scale_sf(oi2[r1], oa2[r1], v_one_hf, v_scale_f32, &o2);
                const HVX_Vector e3 = dn_vadd_hf_wqf32_scale_sf(oi3[r1], oa3[r1], v_one_hf, v_scale_f32, &o3);
                HVX_Vector *ol = (HVX_Vector *)o_l1;
                ol[0] = e0; ol[1] = e1; ol[2] = e2; ol[3] = e3;
                ol[4] = o0; ol[5] = o1; ol[6] = o2; ol[7] = o3;
                float *f0 = o_out + (size_t)(o_t0 + t_even) * o_stride + (size_t)vh * 128u;
                q4_hvx_gdn_norm_sigmul_f32_128_v81(
                    f0, o_l1, z_aux + (size_t)(z_t0 + t_even) * z_stride + (size_t)vh * 128u,
                    nw_eff, eps);
                if (t_odd < bt) {
                    float *f1 = o_out + (size_t)(o_t0 + t_odd) * o_stride + (size_t)vh * 128u;
                    q4_hvx_gdn_norm_sigmul_f32_128_v81(
                        f1, o_l1 + 128u, z_aux + (size_t)(z_t0 + t_odd) * z_stride + (size_t)vh * 128u,
                        nw_eff, eps);
                }
            }
        }
        return;
    }
    /* Call-free !has_z fast path: v_one_hf & v_scale_f32 stay pinned in registers (0 spills!). */
    const HVX_Vector v_one_hf    = Q6_Vh_vsplat_R(0x3C00);
    const HVX_Vector v_scale_f32 = dn_vsplat_f32(0.08838834764831845f);
    for (uint32_t r0 = 0u; r0 < 2u; r0++) {
        const HVX_Vector * restrict oi0 = (const HVX_Vector *)(h->o_inter_tiles + (size_t)(r0 * 4u + 0u) * Q4_GDN_HMX_TILE_ELMS);
        const HVX_Vector * restrict oi1 = (const HVX_Vector *)(h->o_inter_tiles + (size_t)(r0 * 4u + 1u) * Q4_GDN_HMX_TILE_ELMS);
        const HVX_Vector * restrict oi2 = (const HVX_Vector *)(h->o_inter_tiles + (size_t)(r0 * 4u + 2u) * Q4_GDN_HMX_TILE_ELMS);
        const HVX_Vector * restrict oi3 = (const HVX_Vector *)(h->o_inter_tiles + (size_t)(r0 * 4u + 3u) * Q4_GDN_HMX_TILE_ELMS);
        const HVX_Vector * restrict oa0 = (const HVX_Vector *)(h->o_intra_tiles + (size_t)(r0 * 4u + 0u) * Q4_GDN_HMX_TILE_ELMS);
        const HVX_Vector * restrict oa1 = (const HVX_Vector *)(h->o_intra_tiles + (size_t)(r0 * 4u + 1u) * Q4_GDN_HMX_TILE_ELMS);
        const HVX_Vector * restrict oa2 = (const HVX_Vector *)(h->o_intra_tiles + (size_t)(r0 * 4u + 2u) * Q4_GDN_HMX_TILE_ELMS);
        const HVX_Vector * restrict oa3 = (const HVX_Vector *)(h->o_intra_tiles + (size_t)(r0 * 4u + 3u) * Q4_GDN_HMX_TILE_ELMS);

        #pragma nounroll
        for (uint32_t r1 = 0u; r1 < 16u; r1++) {
            const uint32_t t_even = r0 * 32u + 2u * r1;
            const uint32_t t_odd  = t_even + 1u;
            if (t_even >= bt) break;
            HVX_Vector o0, o1, o2, o3;
            const HVX_Vector e0 = dn_vadd_hf_wqf32_scale_sf(oi0[r1], oa0[r1], v_one_hf, v_scale_f32, &o0);
            const HVX_Vector e1 = dn_vadd_hf_wqf32_scale_sf(oi1[r1], oa1[r1], v_one_hf, v_scale_f32, &o1);
            const HVX_Vector e2 = dn_vadd_hf_wqf32_scale_sf(oi2[r1], oa2[r1], v_one_hf, v_scale_f32, &o2);
            const HVX_Vector e3 = dn_vadd_hf_wqf32_scale_sf(oi3[r1], oa3[r1], v_one_hf, v_scale_f32, &o3);
            HVX_Vector *d0 = (HVX_Vector *)(o_out + (size_t)(o_t0 + t_even) * o_stride + (size_t)vh * 128u);
            d0[0] = e0; d0[1] = e1; d0[2] = e2; d0[3] = e3;
            if (t_odd < bt) {
                HVX_Vector *d1 = (HVX_Vector *)(o_out + (size_t)(o_t0 + t_odd) * o_stride + (size_t)vh * 128u);
                d1[0] = o0; d1[1] = o1; d1[2] = o2; d1[3] = o3;
            }
        }
    }
}

/* Phase 6: Strictly-FP32 S = decay_end * S + f16_to_f32(dS);
 *   Wave 2B-1: Hand-scheduled ASM q4_hvx_gdn_phase6_update_s_v81 keeping S strictly FP32
 *   + direct clamped FP16 s_col_tiles repack (0 vadd(x,0), 0 FP32 clamp!). */
static __attribute__((noinline)) void dn_pp_hvx_phase6(dn_pp_head_t *h,
                                                       float *dst_f32,
                                                       uint32_t curr_buf,
                                                       int pack_next) {
    q4_hvx_gdn_phase6_update_s_v81(h->s_state,
                                   pack_next ? h->s_state : dst_f32,
                                   pack_next ? h->s_col_tiles : NULL,
                                   h->s_update_tiles,
                                   h->decay_end[curr_buf]);
}

static __attribute__((noinline)) void dn_pp_hvx_store_s_f16(const dn_pp_head_t *h,
                                                            void *layer_s_ddr,
                                                            uint32_t *overflow_flag) {
    uint16_t *dst16 = (uint16_t *)layer_s_ddr + (size_t)h->vh * (128u * 128u);
    float amax = q4_hvx_f32_to_f16_clamp_maxabs_v81(h->s_state, dst16, 128u * 128u);
    if (overflow_flag && !(amax <= 32768.0f)) {
        __atomic_store_n(overflow_flag, 1u, __ATOMIC_RELAXED);
    }
}
#else /* !__hexagon__: exact portable host-ref parity of the 3-stage FP16 HMX tile algorithm! */
static inline float dn_pp_clamp_f16(float x) {
    if (x >  65504.0f) return  65504.0f;
    if (x < -65504.0f) return -65504.0f;
    return x;
}

static void dn_pp_hvx_load_s(dn_pp_head_t *h, const void *layer_s_ddr, int s_in_f16) {
    if (s_in_f16) {
        const uint16_t *src16 = (const uint16_t *)layer_s_ddr + (size_t)h->vh * (128u * 128u);
        for (size_t i = 0u; i < 128u * 128u; ++i) h->s_state[i] = q4_f16_to_f32_bits(src16[i]);
    } else {
        const float *src = (const float *)layer_s_ddr + (size_t)h->vh * (128u * 128u);
        memcpy(h->s_state, src, 128u * 128u * sizeof(float));
    }
    const float *st = h->s_state;
    for (uint32_t r0 = 0u; r0 < 4u; r0++) {
        for (uint32_t c = 0u; c < 4u; c++) {
            uint16_t *dst = h->s_col_tiles + (size_t)(c * 4u + r0) * Q4_GDN_HMX_TILE_ELMS;
            for (uint32_t i = 0u; i < 32u; i++) {
                for (uint32_t j = 0u; j < 32u; j++) {
                    dst[i * 32u + j] = q4_f32_to_f16_bits(dn_pp_clamp_f16(st[(r0 * 32u + i) * 128u + c * 32u + j]));
                }
            }
        }
    }
}

static void dn_pp_hvx_phase1a(dn_pp_head_t *h, const float *h_norm,
                              const float *gate_log, const float *beta,
                              uint32_t t0, uint32_t bt, uint32_t buf_idx,
                              int h_is_hc) {
    double gs = 0.0;
    for (uint32_t t = 0u; t < 64u; t++) {
        float g = (t < bt) ? gate_log[(size_t)(t0 + t) * 32u + h->vh] : 0.0f;
        float b = (t < bt) ? beta[(size_t)(t0 + t) * 32u + h->vh] : 0.0f;
        gs += (double)g;
        h->gamma_f32[t] = (float)gs;
        h->b_f32[t]     = b;
        float lam       = (gs > -87.3) ? expf((float)gs) : 0.0f;
        h->lam_f16[t]   = q4_f32_to_f16_bits(lam);
    }
    h->decay_end[buf_idx] = (h->gamma_f32[63] > -87.3f) ? expf(h->gamma_f32[63]) : 0.0f;
    const float *k_base = h_is_hc ? (h_norm + 131072u + (size_t)h->qh * (64u * 128u))
                                  : (h_norm + (size_t)t0 * 8192u + 2048u + (size_t)h->qh * 128u);
    const size_t k_tstr = h_is_hc ? 128u : 8192u;
    const int is_owner  = h->qk_owner;

    for (uint32_t t = 0u; t < 64u; t++) {
        const float *ks = (t < bt) ? (k_base + (size_t)t * k_tstr) : NULL;
        float lam = q4_f16_to_f32_bits(h->lam_f16[t]);
        const uint32_t r0 = t >> 5, ri = t & 31u;
        for (uint32_t d = 0u; d < 128u; d++) {
            const uint32_t c = d >> 5, ci = d & 31u;
            uint16_t kh = ks ? q4_f32_to_f16_bits(ks[d]) : 0u;
            uint16_t kp = q4_f32_to_f16_bits(q4_f16_to_f32_bits(kh) * lam);
            h->k_prime_row_tiles[(size_t)(r0 * 4u + c) * 1024u + ri * 32u + ci] = kp;
            if (is_owner) {
                h->k_row_tiles[(size_t)(r0 * 4u + c) * 1024u + ri * 32u + ci]             = kh;
                /* K^T[d, t]: tile (c, r0) row ci col ri */
                h->k_col_tiles[(size_t)(r0 * 4u + c) * 1024u + ci * 32u + ri]             = kh;
                h->kt_row_tiles[buf_idx][(size_t)(c * 2u + r0) * 1024u + ci * 32u + ri]   = kh;
            }
        }
    }
}

static void dn_pp_hvx_phase1b(dn_pp_head_t *h, const float *h_norm,
                              uint32_t t0, uint32_t bt, int h_is_hc) {
    const float *q_base = h_is_hc ? (h_norm + (size_t)h->qh * (64u * 128u))
                                  : (h_norm + (size_t)t0 * 8192u + (size_t)h->qh * 128u);
    const size_t q_tstr = h_is_hc ? 128u : 8192u;
    const int is_owner  = h->qk_owner;
    for (uint32_t t = 0u; t < 64u; t++) {
        const float *qs = (t < bt) ? (q_base + (size_t)t * q_tstr) : NULL;
        float lam = q4_f16_to_f32_bits(h->lam_f16[t]);
        const uint32_t r0 = t >> 5, ri = t & 31u;
        for (uint32_t d = 0u; d < 128u; d++) {
            const uint32_t c = d >> 5, ci = d & 31u;
            uint16_t qh = qs ? q4_f32_to_f16_bits(qs[d]) : 0u;
            uint16_t qp = q4_f32_to_f16_bits(q4_f16_to_f32_bits(qh) * lam);
            h->q_prime_row_tiles[(size_t)(r0 * 4u + c) * 1024u + ri * 32u + ci] = qp;
            if (is_owner) {
                h->q_row_tiles[(size_t)(r0 * 4u + c) * 1024u + ri * 32u + ci]   = qh;
            }
        }
    }
    for (uint32_t t = 0u; t < 64u; t++) {
        for (uint32_t s = 0u; s < 64u; s++) {
            if (s > t) h->decay_a[t * 64u + s] = 0u;
            else if (s == t) h->decay_a[t * 64u + s] = 0x3C00u;
            else {
                float d = (h->gamma_f32[t] - h->gamma_f32[s]) * 1.4426950408889634f;
                if (d < -24.0f) d = -24.0f;
                if (d >   0.0f) d =   0.0f;
                h->decay_a[t * 64u + s] = q4_f32_to_f16_bits(exp2f(d));
            }
        }
    }
}

static void dn_pp_host_inv32(uint16_t *dst_tile, uint16_t *neg_tile, const uint16_t L[32][32]) {
    float A[32][32];
    memset(A, 0, sizeof(A));
    for (uint32_t i = 0u; i < 32u; i++) {
        A[i][i] = 1.0f;
        for (uint32_t j = 0u; j < i; j++) {
            float acc = 0.0f;
            for (uint32_t k = j; k < i; k++) {
                acc -= q4_f16_to_f32_bits(L[i][k]) * q4_f16_to_f32_bits(q4_f32_to_f16_bits(A[k][j]));
            }
            A[i][j] = acc;
        }
    }
    for (uint32_t i = 0u; i < 32u; i++) {
        for (uint32_t j = 0u; j < 32u; j++) {
            uint16_t h = q4_f32_to_f16_bits(A[i][j]);
            dst_tile[i * 32u + j] = h;
            if (neg_tile) neg_tile[i * 32u + j] = q4_f32_to_f16_bits(-q4_f16_to_f32_bits(h));
        }
    }
}

static void dn_pp_hvx_phase2(dn_pp_head_t *h, uint16_t * restrict l_l2_buf) {
    (void)l_l2_buf;
    memset(h->inv_row_tiles + 1024u, 0, 1024u * sizeof(uint16_t));
    uint16_t L00[32][32], L11[32][32];
    uint16_t *L10 = h->vtcm_m;
    uint16_t *negA11 = h->vtcm_m + 1024u;
    for (uint32_t i = 0u; i < 32u; i++) {
        float bi = q4_f16_to_f32_bits(q4_f32_to_f16_bits(h->b_f32[i]));
        for (uint32_t j = 0u; j < 32u; j++) {
            float kk = q4_f16_to_f32_bits(h->kk_tiles[0u * 1024u + i * 32u + j]);
            float dc = q4_f16_to_f32_bits(h->decay_a[i * 64u + j]);
            L00[i][j] = (j < i) ? q4_f32_to_f16_bits(kk * dc * bi) : 0u;
        }
    }
    dn_pp_host_inv32(h->inv_row_tiles + 0u, NULL, L00);
    for (uint32_t i = 0u; i < 32u; i++) {
        float bi = q4_f16_to_f32_bits(q4_f32_to_f16_bits(h->b_f32[32u + i]));
        for (uint32_t j = 0u; j < 32u; j++) {
            float kk10 = q4_f16_to_f32_bits(h->kk_tiles[2u * 1024u + i * 32u + j]);
            float dc10 = q4_f16_to_f32_bits(h->decay_a[(32u + i) * 64u + j]);
            L10[i * 32u + j] = q4_f32_to_f16_bits(kk10 * dc10 * bi);
            float kk11 = q4_f16_to_f32_bits(h->kk_tiles[3u * 1024u + i * 32u + j]);
            float dc11 = q4_f16_to_f32_bits(h->decay_a[(32u + i) * 64u + 32u + j]);
            L11[i][j] = (j < i) ? q4_f32_to_f16_bits(kk11 * dc11 * bi) : 0u;
        }
    }
    dn_pp_host_inv32(h->inv_row_tiles + 3u * 1024u, negA11, L11);
}

static void dn_pp_hvx_phase3(dn_pp_head_t *h, const float *h_norm,
                             uint32_t t0, uint32_t bt, int h_is_hc) {
    const float *v_base = h_is_hc ? (h_norm + 262144u + (size_t)h->vh * (64u * 128u))
                                  : (h_norm + (size_t)t0 * 8192u + 4096u + (size_t)h->vh * 128u);
    const size_t v_tstr = h_is_hc ? 128u : 8192u;
    for (uint32_t t = 0u; t < 64u; t++) {
        const float *vs = (t < bt) ? (v_base + (size_t)t * v_tstr) : NULL;
        float bf = q4_f16_to_f32_bits(q4_f32_to_f16_bits(h->b_f32[t]));
        const uint32_t r0 = t >> 5, ri = t & 31u;
        for (uint32_t d = 0u; d < 128u; d++) {
            const uint32_t c = d >> 5, ci = d & 31u;
            float v  = vs ? q4_f16_to_f32_bits(q4_f32_to_f16_bits(vs[d])) : 0.0f;
            float vi = q4_f16_to_f32_bits(h->v_inter_tiles[(size_t)(r0 * 4u + c) * 1024u + ri * 32u + ci]);
            h->v_prime_col_tiles[(size_t)(c * 2u + r0) * 1024u + ri * 32u + ci] = q4_f32_to_f16_bits((v - vi) * bf);
        }
    }
    for (uint32_t r0 = 0u; r0 < 2u; r0++) {
        for (uint32_t c0 = 0u; c0 < 2u; c0++) {
            const uint16_t *qk = h->qk_tiles    + (size_t)(r0 * 2u + c0) * 1024u;
            uint16_t       *ar = h->a_row_tiles + (size_t)(r0 * 2u + c0) * 1024u;
            for (uint32_t i = 0u; i < 32u; i++) {
                for (uint32_t j = 0u; j < 32u; j++) {
                    float v = q4_f16_to_f32_bits(qk[i * 32u + j]) *
                              q4_f16_to_f32_bits(h->decay_a[(r0 * 32u + i) * 64u + c0 * 32u + j]);
                    ar[i * 32u + j] = q4_f32_to_f16_bits(v);
                }
            }
        }
    }
}

static void dn_pp_hvx_phase4_5(dn_pp_head_t *h, float *o_out,
                               uint32_t o_t0, uint32_t o_stride,
                               uint32_t z_t0, uint32_t bt,
                               const float *z_aux, const uint16_t *z_aux_f16,
                               uint32_t z_stride,
                               const float *ssm_nw, float eps, int np1) {
    for (uint32_t c = 0u; c < 4u; c++) {
        for (uint32_t r0 = 0u; r0 < 2u; r0++) {
            uint16_t *dt = h->delta_tiles + (size_t)(c * 2u + r0) * 1024u;
            for (uint32_t i = 0u; i < 32u; i++) {
                float dl = q4_f16_to_f32_bits(h->decay_a[63u * 64u + r0 * 32u + i]);
                for (uint32_t j = 0u; j < 32u; j++) {
                    dt[i * 32u + j] = q4_f32_to_f16_bits(q4_f16_to_f32_bits(dt[i * 32u + j]) * dl);
                }
            }
        }
    }
    const float scale = 0.08838834764831845f;
    const int has_z   = (z_aux != NULL || z_aux_f16 != NULL) ? 1 : 0;
    float o_tmp[128];
    for (uint32_t t = 0u; t < bt; t++) {
        const uint32_t r0 = t >> 5, ri = t & 31u;
        float *dst = o_out + (size_t)(o_t0 + t) * o_stride + (size_t)h->vh * 128u;
        float *wr  = has_z ? o_tmp : dst;
        for (uint32_t c = 0u; c < 4u; c++) {
            const uint16_t *oi = h->o_inter_tiles + (size_t)(r0 * 4u + c) * 1024u + ri * 32u;
            const uint16_t *oa = h->o_intra_tiles + (size_t)(r0 * 4u + c) * 1024u + ri * 32u;
            for (uint32_t j = 0u; j < 32u; j++) {
                /* K5 (llama.cpp#34902): widen o_inter + o_intra directly in FP32 before scaling
                 * to match Hexagon Wqf32 dn_vadd_hf_wqf32_scale_sf (zero FP16 >65504 overflow!). */
                float s = q4_f16_to_f32_bits(oi[j]) + q4_f16_to_f32_bits(oa[j]);
                wr[c * 32u + j] = s * scale;
            }
        }
        if (has_z) {
            q4_rms_norm_f32(dst, o_tmp, ssm_nw, 128u, eps, np1, 0);
            if (z_aux_f16) {
                const uint16_t *zh16 = z_aux_f16 + (size_t)(z_t0 + t) * z_stride + (size_t)h->vh * 128u;
                for (uint32_t d = 0u; d < 128u; d++) dst[d] *= dn_sigmoid(q4_f16_to_f32_bits(zh16[d]));
            } else {
                const float *zh = z_aux + (size_t)(z_t0 + t) * z_stride + (size_t)h->vh * 128u;
                for (uint32_t d = 0u; d < 128u; d++) dst[d] *= dn_sigmoid(zh[d]);
            }
        }
    }
}

static void dn_pp_hvx_phase6(dn_pp_head_t *h, float *dst_f32, uint32_t curr_buf,
                             int pack_next) {
    const float dec = h->decay_end[curr_buf];
    for (uint32_t r0 = 0u; r0 < 4u; r0++) {
        for (uint32_t c = 0u; c < 4u; c++) {
            const uint16_t *u = h->s_update_tiles + (size_t)(r0 * 4u + c) * 1024u;
            uint16_t *sc = h->s_col_tiles + (size_t)(c * 4u + r0) * 1024u;
            for (uint32_t i = 0u; i < 32u; i++) {
                const size_t row = (size_t)(r0 * 32u + i) * 128u + (size_t)c * 32u;
                for (uint32_t j = 0u; j < 32u; j++) {
                    float nv = h->s_state[row + j] * dec + q4_f16_to_f32_bits(u[i * 32u + j]);
                    if (pack_next) {
                        h->s_state[row + j] = nv;
                        sc[i * 32u + j]     = q4_f32_to_f16_bits(dn_pp_clamp_f16(nv));
                    } else {
                        dst_f32[row + j] = nv;
                    }
                }
            }
        }
    }
}

static void dn_pp_hvx_store_s_f16(const dn_pp_head_t *h, void *layer_s_ddr,
                                  uint32_t *overflow_flag) {
    uint16_t *s_ddr16 = (uint16_t *)layer_s_ddr + (size_t)h->vh * (128u * 128u);
    float amax = 0.0f;
    for (uint32_t i = 0u; i < 128u * 128u; ++i) {
        const float nv = h->s_state[i];
        const float a = fabsf(nv);
        if (!(a <= amax)) amax = a;
        s_ddr16[i] = q4_f32_to_f16_bits(dn_pp_clamp_f16(nv));
    }
    if (overflow_flag && !(amax <= 32768.0f)) {
        __atomic_store_n(overflow_flag, 1u, __ATOMIC_RELAXED);
    }
}
#endif /* __hexagon__ */

typedef struct __attribute__((aligned(64))) {
    q4_engine_ctx_t     *ctx;
    dn_pp_vtcm_layout_t  L;
    uint8_t             *vtcm_base;
    uint16_t            *ddr_spad;    /* nw * 4352 u16 (L1D-hot dual l0/l1 + a0/a1 spad!) */
    const uint32_t      *scales_1;    /* vtcm->hmx_bias_id */
    void                *layer_s_ddr;
    const float         *h_norm;
    const float         *gate_log;
    const float         *beta;
    float               *o_out;
    uint32_t             batch_k;
    uint32_t             n_chunks;
    uint32_t             n_heads_group;
    uint32_t             n_groups;
    int                  grouped;
    int                  use_nop;
    int                  s_in_f16;
    int                  s_out_f16;
    int                  s_check_overflow;
    uint32_t             s_f16_overflow;
    int                  hmx_err;
    dn_pp_head_t         heads_a[8];
    dn_pp_head_t         heads_b[8];
    dn_pp_hmx_task_t     tasks[2];
    gdn_barrier_t        bar;
} dn_wy_pp_job_t;

static inline int dn_wy_pp_submit_hmx(dn_wy_pp_job_t *p, uint32_t slot,
                                      const dn_pp_head_t *heads, uint32_t n_batch,
                                      uint32_t op, uint32_t buf_idx, int with_diag) {
    dn_pp_hmx_task_t *tk = &p->tasks[slot];
    tk->heads     = heads;
    tk->n_batch   = n_batch;
    tk->op        = op;
    tk->buf_idx   = buf_idx;
    tk->scales_1  = p->scales_1;
    tk->diag_sess = with_diag ? p->ctx->sess : NULL;
    tk->use_nop   = p->use_nop;
#ifdef __hexagon__
    return q4_session_hmx_submit(p->ctx->sess, dn_wy_pp_hmx_cb, tk);
#else
    dn_wy_pp_hmx_cb(tk);
    return Q4_OK;
#endif
}

static inline void dn_wy_pp_wait_hmx(dn_wy_pp_job_t *p, int sub_rc) {
#ifdef __hexagon__
    int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
    if (wrc != Q4_OK) __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
#else
    (void)p; (void)sub_rc;
#endif
}

/* #34660-grade 2-Group Ping-Pong Worker (6 barriers/chunk, ZERO HVX matmuls, ZERO DDR thrash!) */
static void dn_wy_pp_worker(void *arg, uint32_t wid, uint32_t nw) {
    dn_wy_pp_job_t *p = (dn_wy_pp_job_t *)arg;
    const uint32_t n_other  = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t n_chunks = p->n_chunks;
    const uint32_t max_g    = p->n_heads_group;
    const uint32_t n_groups = p->n_groups;
    if (nw == 0u || wid >= nw || max_g == 0u || max_g > 8u) return;
    uint16_t * const l_l2   = p->ddr_spad + (size_t)wid * 4352u;
    uint32_t seq = 0u;

    for (uint32_t h_seq = 0u; h_seq < 32u; ) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
        const uint32_t rem   = 32u - h_seq;
        const uint32_t cur_a = (rem > max_g) ? max_g : rem;
        const uint32_t cur_b = (n_groups >= 2u && rem > cur_a)
                             ? ((rem - cur_a > max_g) ? max_g : (rem - cur_a)) : 0u;
        const uint32_t bt0   = (p->batch_k > 64u) ? 64u : p->batch_k;
        const int      diag0 = (wid == 0u && h_seq == 0u) ? 1 : 0;

        /* Prologue A: load S + Phase1a + Phase1b -> submit H1_FULL(A, 0) */
        for (uint32_t h = wid; h < cur_a; h += nw) {
            dn_pp_init_head(&p->heads_a[h], &p->L, p->vtcm_base, h, 0u, h_seq + h, p->grouped);
            if (diag0 && h == 0u) q4_session_set_diag_stage(p->ctx->sess, 0x102u);
            dn_pp_hvx_load_s(&p->heads_a[h], p->layer_s_ddr, p->s_in_f16);
            if (diag0 && h == 0u) q4_session_set_diag_stage(p->ctx->sess, 0x103u);
            dn_pp_hvx_phase1a(&p->heads_a[h], p->h_norm, p->gate_log, p->beta, 0u, bt0, 0u, 0);
            if (diag0 && h == 0u) q4_session_set_diag_stage(p->ctx->sess, 0x104u);
            dn_pp_hvx_phase1b(&p->heads_a[h], p->h_norm, 0u, bt0, 0);
        }
        if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        int sub_a = Q4_OK, sub_b = Q4_OK;
        if (wid == 0u) {
            if (diag0) q4_session_set_diag_stage(p->ctx->sess, 0x105u);
            sub_a = dn_wy_pp_submit_hmx(p, 0u, p->heads_a, cur_a, DN_HMX_OP_H1_FULL, 0u, diag0);
        }

        /* Prologue B (overlaps H1_FULL(A, 0)!): load S + Phase1a + Phase1b */
        for (uint32_t h = wid; h < cur_b; h += nw) {
            dn_pp_init_head(&p->heads_b[h], &p->L, p->vtcm_base, max_g + h, 1u, h_seq + cur_a + h, p->grouped);
            dn_pp_hvx_load_s(&p->heads_b[h], p->layer_s_ddr, p->s_in_f16);
            dn_pp_hvx_phase1a(&p->heads_b[h], p->h_norm, p->gate_log, p->beta, 0u, bt0, 0u, 0);
            dn_pp_hvx_phase1b(&p->heads_b[h], p->h_norm, 0u, bt0, 0);
        }
        if (wid == 0u) dn_wy_pp_wait_hmx(p, sub_a);
        if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
        if (wid == 0u && cur_b > 0u) sub_b = dn_wy_pp_submit_hmx(p, 1u, p->heads_b, cur_b, DN_HMX_OP_H1_FULL, 0u, 0);

        /* Steady-state 2-Group Ping-Pong across all chunks (ZERO pipeline drains!) */
        for (uint32_t c = 0u; c < n_chunks; c++) {
            const uint32_t curr_buf = c & 1u;
            const uint32_t next_buf = (c + 1u) & 1u;
            const uint32_t t0       = c * 64u;
            const uint32_t bt       = (p->batch_k - t0 > 64u) ? 64u : (p->batch_k - t0);
            const int      has_next = (c + 1u < n_chunks) ? 1 : 0;
            const uint32_t t0_next  = (c + 1u) * 64u;
            const uint32_t bt_next  = has_next ? ((p->batch_k - t0_next > 64u) ? 64u : (p->batch_k - t0_next)) : 0u;
            const int      diag_c0  = (diag0 && c == 0u) ? 1 : 0;

            /* Step 1: HVX Phase2+3(A, c) || HMX H1(B, c) */
            for (uint32_t h = wid; h < cur_a; h += nw) {
                if (diag_c0 && h == 0u) q4_session_set_diag_stage(p->ctx->sess, 0x108u);
                dn_pp_hvx_phase2(&p->heads_a[h], l_l2);
                if (diag_c0 && h == 0u) q4_session_set_diag_stage(p->ctx->sess, 0x109u);
                dn_pp_hvx_phase3(&p->heads_a[h], p->h_norm, t0, bt, 0);
            }
            if (wid == 0u && diag_c0) q4_session_set_diag_stage(p->ctx->sess, 0x191u);
            if (wid == 0u && cur_b > 0u) dn_wy_pp_wait_hmx(p, sub_b);
            if (wid == 0u && diag_c0) q4_session_set_diag_stage(p->ctx->sess, 0x192u);
            if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            if (wid == 0u) {
                if (diag_c0) q4_session_set_diag_stage(p->ctx->sess, 0x10Au);
                sub_a = dn_wy_pp_submit_hmx(p, 0u, p->heads_a, cur_a, DN_HMX_OP_H2, curr_buf, diag_c0);
            }

            /* Step 2: HVX Phase2+3(B, c) || HMX H2(A, c) */
            for (uint32_t h = wid; h < cur_b; h += nw) {
                dn_pp_hvx_phase2(&p->heads_b[h], l_l2);
                dn_pp_hvx_phase3(&p->heads_b[h], p->h_norm, t0, bt, 0);
            }
            if (wid == 0u) dn_wy_pp_wait_hmx(p, sub_a);
            if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            if (wid == 0u && cur_b > 0u) {
                if (diag_c0) q4_session_set_diag_stage(p->ctx->sess, 0x207u);
                sub_b = dn_wy_pp_submit_hmx(p, 1u, p->heads_b, cur_b, DN_HMX_OP_H2, curr_buf, 0);
            }

            /* Step 3: HVX Phase4+5(A, c) [+ Phase1a(A, c+1)] || HMX H2(B, c) */
            for (uint32_t h = wid; h < cur_a; h += nw) {
                if (diag_c0 && h == 0u) q4_session_set_diag_stage(p->ctx->sess, 0x10Bu);
                dn_pp_hvx_phase4_5(&p->heads_a[h], p->o_out, t0, 4096u, t0, bt,
                                   NULL, NULL, 0u, NULL, 0.0f, 0);
                if (has_next) {
                    dn_pp_hvx_phase1a(&p->heads_a[h], p->h_norm, p->gate_log, p->beta, t0_next, bt_next, next_buf, 0);
                }
            }
            if (wid == 0u && cur_b > 0u) dn_wy_pp_wait_hmx(p, sub_b);
            if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            if (wid == 0u) {
                if (diag_c0) q4_session_set_diag_stage(p->ctx->sess, 0x10Cu);
                sub_a = dn_wy_pp_submit_hmx(p, 0u, p->heads_a, cur_a,
                                            has_next ? DN_HMX_OP_H3_NEXT : DN_HMX_OP_H3, curr_buf, diag_c0);
            }

            /* Step 4: HVX Phase4+5(B, c) [+ Phase1a(B, c+1)] || HMX H3(A, c) */
            for (uint32_t h = wid; h < cur_b; h += nw) {
                dn_pp_hvx_phase4_5(&p->heads_b[h], p->o_out, t0, 4096u, t0, bt,
                                   NULL, NULL, 0u, NULL, 0.0f, 0);
                if (has_next) {
                    dn_pp_hvx_phase1a(&p->heads_b[h], p->h_norm, p->gate_log, p->beta, t0_next, bt_next, next_buf, 0);
                }
            }
            if (wid == 0u) dn_wy_pp_wait_hmx(p, sub_a);
            if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            if (wid == 0u && cur_b > 0u) {
                if (diag_c0) q4_session_set_diag_stage(p->ctx->sess, 0x208u);
                sub_b = dn_wy_pp_submit_hmx(p, 1u, p->heads_b, cur_b,
                                            has_next ? DN_HMX_OP_H3_NEXT : DN_HMX_OP_H3, curr_buf, 0);
            }

            /* Step 5: HVX Phase6(A, c) [+ Phase1b(A, c+1)] || HMX H3(B, c) */
            for (uint32_t h = wid; h < cur_a; h += nw) {
                if (diag_c0 && h == 0u) q4_session_set_diag_stage(p->ctx->sess, 0x10Du);
                dn_pp_hvx_phase6(&p->heads_a[h], (float *)p->layer_s_ddr + (size_t)p->heads_a[h].vh * (128u * 128u), curr_buf, has_next);
                if (has_next) dn_pp_hvx_phase1b(&p->heads_a[h], p->h_norm, t0_next, bt_next, 0);
            }
            if (wid == 0u && diag_c0) q4_session_set_diag_stage(p->ctx->sess, 0x206u);
            if (wid == 0u && cur_b > 0u) dn_wy_pp_wait_hmx(p, sub_b);
            if (wid == 0u && diag_c0) q4_session_set_diag_stage(p->ctx->sess, 0x209u);
            if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            if (wid == 0u && has_next) sub_a = dn_wy_pp_submit_hmx(p, 0u, p->heads_a, cur_a, DN_HMX_OP_H1, next_buf, 0);

            /* Step 6: HVX Phase6(B, c) [+ Phase1b(B, c+1)] || HMX H1(A, c+1) */
            for (uint32_t h = wid; h < cur_b; h += nw) {
                dn_pp_hvx_phase6(&p->heads_b[h], (float *)p->layer_s_ddr + (size_t)p->heads_b[h].vh * (128u * 128u), curr_buf, has_next);
                if (has_next) dn_pp_hvx_phase1b(&p->heads_b[h], p->h_norm, t0_next, bt_next, 0);
            }
            if (wid == 0u && has_next) dn_wy_pp_wait_hmx(p, sub_a);
            if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            if (wid == 0u && diag_c0) q4_session_set_diag_stage(p->ctx->sess, 0x10Eu);
            if (wid == 0u && has_next && cur_b > 0u) sub_b = dn_wy_pp_submit_hmx(p, 1u, p->heads_b, cur_b, DN_HMX_OP_H1, next_buf, 0);
        }
        h_seq += cur_a + cur_b;
    }
}

int q4_deltanet_hmx_pp_run(q4_engine_ctx_t *ctx, float *layer_s_f32,
                           const float *h_norm, const float *gate_log,
                           const float *beta, float *o_out,
                           uint32_t batch_k, int grouped, int use_nop,
                           uint32_t gbit, int defer_wb,
                           int *wb_inflight_out, q4_dma_ctx_t **dma_wb_out) {
    (void)defer_wb;
    if (wb_inflight_out) *wb_inflight_out = 0;
    if (dma_wb_out)      *dma_wb_out      = NULL;
    if (!ctx || !layer_s_f32 || !h_norm || !gate_log || !beta || !o_out || batch_k < 16u) {
        return Q4_ERR_INVALID_ARG;
    }

    const uint32_t nw = q4_session_n_workers(ctx->sess);
    dn_wy_pp_job_t pj;
    memset(&pj, 0, sizeof(pj));
    pj.ctx         = ctx;
    pj.layer_s_ddr = layer_s_f32;
    pj.h_norm      = h_norm;
    pj.gate_log    = gate_log;
    pj.beta        = beta;
    pj.o_out       = o_out;
    pj.batch_k     = batch_k;
    pj.n_chunks    = (batch_k + 63u) >> 6;
    pj.grouped     = grouped;
    pj.use_nop     = use_nop;
    pj.hmx_err     = Q4_OK;

    const size_t spad_bytes = (size_t)(nw ? nw : 1u) * 4352u * sizeof(uint16_t);
#ifdef __hexagon__
    if (!q4_session_hmx_available(ctx->sess)) return Q4_ERR_HMX_LOCK;
    if ((((uintptr_t)layer_s_f32 | (uintptr_t)h_norm | (uintptr_t)o_out) & 127u) != 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->overlay_base || !vtcm->hmx_bias_id ||
        ((uintptr_t)vtcm->overlay_base & 2047u) != 0u) {
        return Q4_ERR_INTERNAL;
    }
    /* Align VTCM base to 8 KiB VA so NO <=8 KiB mxmem:deep fetch can EVER cross a 4 MiB TLB page! */
    const uintptr_t ov_raw  = (uintptr_t)vtcm->overlay_base;
    const uintptr_t ov_8k   = q4_align_up_ptr(ov_raw, 8192u);
    const size_t    ov_loss = (size_t)(ov_8k - ov_raw);
    if (vtcm->overlay_bytes <= ov_loss) return Q4_ERR_OOM_VTCM;
    if (!dn_pp_solve_layout(&pj.L, vtcm->overlay_bytes - ov_loss, ov_8k, nw,
                            grouped, 0, &pj.n_heads_group, &pj.n_groups)) {
        return Q4_ERR_OOM_VTCM;
    }
    if (!ctx->buf_gdn_wy_hmx || ctx->buf_gdn_wy_hmx_bytes < spad_bytes) {
        free(ctx->buf_gdn_wy_hmx);
        ctx->buf_gdn_wy_hmx = memalign(128u, spad_bytes);
        ctx->buf_gdn_wy_hmx_bytes = ctx->buf_gdn_wy_hmx ? spad_bytes : 0u;
    }
    if (!ctx->buf_gdn_wy_hmx) return Q4_ERR_INTERNAL;
    pj.vtcm_base = (uint8_t *)ov_8k;
    pj.scales_1  = vtcm->hmx_bias_id;
    pj.ddr_spad  = (uint16_t *)ctx->buf_gdn_wy_hmx;
    q4_vtcm_preload_drain(ctx);
    /* Keep layer_s_ddr 100% L2-coherent (0 dcache_clean/invalidate on normal path!) */
    if (ctx->gdn_s_dma_written & gbit) {
        q4_dcache_invalidate(layer_s_f32, 32u * 128u * 128u * sizeof(float));
        ctx->gdn_s_dma_written &= ~gbit;
    }
#else
    (void)gbit;
    const uint32_t h_gs = (nw > 8u) ? 8u : (nw ? nw : 1u);
    dn_pp_layout_build(&pj.L, h_gs, 2u, 0, 0u, grouped, 0);
    pj.n_heads_group = h_gs;
    pj.n_groups      = 2u;
    const size_t total_need = dn_pp_align_up(spad_bytes, 2048u) + pj.L.total_bytes + 2048u;
    if (!ctx->buf_gdn_wy_hmx || ctx->buf_gdn_wy_hmx_bytes < total_need) {
        free(ctx->buf_gdn_wy_hmx);
        ctx->buf_gdn_wy_hmx = malloc(total_need);
        ctx->buf_gdn_wy_hmx_bytes = ctx->buf_gdn_wy_hmx ? total_need : 0u;
    }
    if (!ctx->buf_gdn_wy_hmx) return Q4_ERR_INTERNAL;
    pj.ddr_spad  = (uint16_t *)ctx->buf_gdn_wy_hmx;
    pj.vtcm_base = (uint8_t *)q4_align_up_ptr((uintptr_t)ctx->buf_gdn_wy_hmx + dn_pp_align_up(spad_bytes, 2048u), 2048u);
    pj.scales_1  = NULL;
#endif

    gdn_barrier_init(&pj.bar);
    q4_session_set_diag_stage(ctx->sess, 0x101u);
    q4_pool_dispatch(ctx->sess, dn_wy_pp_worker, &pj);
#ifdef __hexagon__
    (void)q4_session_hmx_wait(ctx->sess);
#endif
    q4_session_set_diag_stage(ctx->sess, 0u);
    if (pj.hmx_err != Q4_OK) return pj.hmx_err;
#ifdef __hexagon__
    ctx->gdn_s_l2_dirty |= gbit;
#endif
    return Q4_OK;
}

/* =========================================================================
 * G2 + G3 Full-s_tok (<= 2048) 32-Head VTCM-Resident Streaming Causal GDN:
 *   - 1x FP32 S[32,128,128] DDR load + 1x store per layer (vs 16x on sk=128!)
 *   - Per-chunk (C=64) 8T conv1d+SiLU+L2Norm straight into L2-hot head-contiguous
 *     h_chunk[2 MiB] (ctx->buf_tmp_b; kills 32 KiB L1D set-conflict gathers!)
 *   - 2:1 GQA Q/K dedup (2x less K^T transpose & KK/QK HMX!)
 *   - Fused Phase-5 gated RMSNorm + sigmoid(pre_aux_4160) -> o_gated_out directly
 *     (kills o_buf DDR + dn_gnorm_worker + 100% o_gated_out == pre_qkv alias-safe!)
 * ========================================================================= */
typedef struct __attribute__((aligned(128))) {
    dn_wy_pp_job_t  pp;          /* Embedded base job (reuses dn_wy_pp_submit_hmx / wait / bar!) */
    const float    *pre_qkv;     /* [batch_k, 8192] FP32 (NULL when pre_qkv_f16 != NULL) */
    const uint16_t *pre_qkv_f16; /* Wave 3C-2 (G-IN): [batch_k, qkv_stride_h] FP16 */
    const float    *pre_aux;     /* [batch_k, 4160] FP32 (NULL when pre_aux_f16 != NULL) */
    const uint16_t *pre_aux_f16; /* Wave 3C-2 (G-IN): [batch_k, aux_stride_h] (z f16 + ba f32@+4096) */
    uint32_t        qkv_stride_h;
    uint32_t        aux_stride_h;
    const float    *cw;          /* [8192, 4] */
    float          *chist;       /* [3, 8192] updated per C=64 chunk before Phase-5 writes o_gated! */
    float          *h_chunk;     /* [64*8192] head-contiguous Q[16][64][128]+K[16][64][128]+V[32][64][128] */
    float          *gate_log_wr; /* [batch_k, 32] */
    float          *beta_wr;     /* [batch_k, 32] */
    /* Wave 3C-2 + Wave 4C (G-FUSE): L2-hot o_chunk_l2 [64, 4128] -> prepacked TILE32 or FITQ-t4 act_u8! */
    float          *o_chunk_l2;
    uint8_t        *act_u8_ddr;
    float          *sx_ddr;
    float          *dc_ddr;        /* FITQ-t4 dc_tok [2048] at buf_fwht_rot + 200 KiB */
    const uint8_t  *fitq_in_signs; /* FITQ-t4 W->data + hdr.insign_off */
    float           fitq_dc_coeff; /* 29.0f - c256 / 256.0f */
    uint32_t        wout_fwht_flags;
    uint32_t        wout_fwht_seed;
    uint16_t        wout_fwht_blk;
    uint16_t        fitq_rot_in;
    uint16_t        fitq_c256;
    uint8_t         fitq_has_in_signs;
    uint8_t         fuse_u8;
    uint8_t         fuse_fitq;
    uint8_t         clean_act_u8;
    uint8_t         h_is_f16;
    const uint32_t *wout_sign_mask;
    float           w_max_l2_a[16];
    float           ssm_a[32]    __attribute__((aligned(128)));
    float           ssm_dt[32]   __attribute__((aligned(128)));
    float           ssm_nw[128]  __attribute__((aligned(128)));
    float           eps;
    int             np1;
} dn_wy_pp_stream_job_t;

static void dn_conv_chunk_hc_slice(const float *chist, const float *qkv_c,
                                   const uint16_t *qkv_c_f16, uint32_t qkv_stride_h,
                                   const float *cw, float *h_chunk, float *l1_scr,
                                   int h_is_f16, uint32_t bt, float eps,
                                   uint32_t wid, uint32_t nw) {
    if (!cw || !chist || !h_chunk || nw == 0u) return;
    const uint32_t hpw = (64u + nw - 1u) / nw;
    const uint32_t hb0 = wid * hpw;
    if (hb0 >= 64u) return;
    const uint32_t hb1 = (hb0 + hpw < 64u) ? (hb0 + hpw) : 64u;

    if (qkv_c_f16) {
#ifdef __hexagon__
        if (h_is_f16 && l1_scr) {
            /* Wave 4A (W4A-2A): Single-call per-head Conv1d-4 + SiLU [+ L2Norm] -> 1 MiB paired croton FP16! */
            for (uint32_t hb = hb0; hb < hb1; hb++) {
                q4_gdn_conv_f16_arg_t ca;
                ca.dst_f16_pairs = (uint16_t *)h_chunk + (size_t)hb * (32u * 4u * 64u);
                ca.qkv_f16_h     = qkv_c_f16 + (size_t)hb * 128u;
                ca.chist_h       = chist + (size_t)hb * 128u;
                ca.cw_h          = cw + (size_t)hb * 512u;
                ca.l1_tmp        = l1_scr;
                ca.qkv_stride_b  = qkv_stride_h * 2u;
                ca.bt            = bt;
                ca.do_l2norm     = (hb < 32u) ? 1u : 0u;
                ca.eps           = eps;
                q4_hvx_gdn_conv1d4_silu_chunk_f16in_v81(&ca);
            }
            return;
        }
#else
        (void)l1_scr; (void)h_is_f16;
#endif
        /* Wave 3C-2 (G-IN): hb-outer + 2 KiB L1D 4-row ring buffer!
         * Reads each FP16 qkv element ONCE (4x fewer DDR tap reads!) and writes h_chunk sequentially! */
        float ring[4][128] __attribute__((aligned(128)));
        for (uint32_t hb = hb0; hb < hb1; hb++) {
            const uint32_t ch  = hb * 128u;
            const float   *cwp = cw + (size_t)ch * 4u;
            memcpy(ring[0], chist + (size_t)0u * 8192u + ch, 128u * sizeof(float));
            memcpy(ring[1], chist + (size_t)1u * 8192u + ch, 128u * sizeof(float));
            memcpy(ring[2], chist + (size_t)2u * 8192u + ch, 128u * sizeof(float));
            for (uint32_t t = 0u; t < bt; t++) {
                const uint32_t  s3  = (t + 3u) & 3u;
                const uint16_t *s16 = qkv_c_f16 + (size_t)t * qkv_stride_h + ch;
                float          *dst = h_chunk + ((size_t)hb * 64u + t) * 128u;
#ifdef __hexagon__
                q4_hvx_f16_to_f32_v81(s16, ring[s3], 128u);
                const float *taps[4] = {
                    ring[(t + 0u) & 3u], ring[(t + 1u) & 3u],
                    ring[(t + 2u) & 3u], ring[s3]
                };
                const uintptr_t aor = (uintptr_t)dst | (uintptr_t)cwp;
                if (hb < 32u) {
                    if ((aor & 127u) == 0u) {
                        q4_hvx_conv1d4_silu_l2norm_f32_v81(dst, taps, cwp, 1u, eps);
                    } else {
                        q4_hvx_conv1d4_silu_f32_v81(dst, taps[0], taps[1], taps[2], taps[3], cwp, 128u);
                        q4_l2_norm_f32(dst, dst, 128u, eps, 0);
                    }
                } else {
                    q4_hvx_conv1d4_silu_f32_v81(dst, taps[0], taps[1], taps[2], taps[3], cwp, 128u);
                }
#else
                for (uint32_t d = 0u; d < 128u; d++) ring[s3][d] = q4_f16_to_f32_bits(s16[d]);
                const float *t0 = ring[(t + 0u) & 3u];
                const float *t1 = ring[(t + 1u) & 3u];
                const float *t2 = ring[(t + 2u) & 3u];
                const float *t3 = ring[s3];
                for (uint32_t d = 0u; d < 128u; d++) {
                    const float *wc = cwp + (size_t)d * 4u;
                    float sum = wc[0] * t0[d] + wc[1] * t1[d] + wc[2] * t2[d] + wc[3] * t3[d];
                    dst[d] = dn_silu(sum);
                }
                if (hb < 32u) {
                    q4_l2_norm_f32(dst, dst, 128u, eps, 0);
                }
#endif
            }
        }
        return;
    }

    if (!qkv_c) return;

#ifdef __hexagon__
    if (h_is_f16 && l1_scr) {
        /* Wave 2B-1 (llama.cpp#34453): FP32-input Conv1d-4 + SiLU [+ L2Norm] -> 1 MiB croton FP16! */
        for (uint32_t hb = hb0; hb < hb1; hb++) {
            q4_gdn_conv_f16_arg_t ca;
            ca.dst_f16_pairs = (uint16_t *)h_chunk + (size_t)hb * (32u * 4u * 64u);
            ca.qkv_f16_h     = (const uint16_t *)(qkv_c + (size_t)hb * 128u);
            ca.chist_h       = chist + (size_t)hb * 128u;
            ca.cw_h          = cw + (size_t)hb * 512u;
            ca.l1_tmp        = l1_scr;
            ca.qkv_stride_b  = 8192u * 4u;
            ca.bt            = bt;
            ca.do_l2norm     = (hb < 32u) ? 1u : 0u;
            ca.eps           = eps;
            q4_hvx_gdn_conv1d4_silu_chunk_f32in_v81(&ca);
        }
        return;
    }
#endif
    for (uint32_t t = 0u; t < bt; t++) {
        const float *t0 = (t >= 3u) ? (qkv_c + (size_t)(t - 3u) * 8192u) : (chist + (size_t)t * 8192u);
        const float *t1 = (t >= 2u) ? (qkv_c + (size_t)(t - 2u) * 8192u) : (chist + (size_t)(t + 1u) * 8192u);
        const float *t2 = (t >= 1u) ? (qkv_c + (size_t)(t - 1u) * 8192u) : (chist + (size_t)(t + 2u) * 8192u);
        const float *t3 = qkv_c + (size_t)t * 8192u;
        for (uint32_t hb = hb0; hb < hb1; hb++) {
            const uint32_t ch = hb * 128u;
            float *dst = h_chunk + ((size_t)hb * 64u + t) * 128u;
#ifdef __hexagon__
            const float *taps[4] = { t0 + ch, t1 + ch, t2 + ch, t3 + ch };
            const float *cwp     = cw + (size_t)ch * 4u;
            const uintptr_t aor  = (uintptr_t)dst | (uintptr_t)taps[0] | (uintptr_t)taps[1] |
                                   (uintptr_t)taps[2] | (uintptr_t)taps[3] | (uintptr_t)cwp;
            if (hb < 32u) {
                if ((aor & 127u) == 0u) {
                    q4_hvx_conv1d4_silu_l2norm_f32_v81(dst, taps, cwp, 1u, eps);
                } else {
                    q4_hvx_conv1d4_silu_f32_v81(dst, taps[0], taps[1], taps[2], taps[3], cwp, 128u);
                    q4_l2_norm_f32(dst, dst, 128u, eps, 0);
                }
            } else {
                q4_hvx_conv1d4_silu_f32_v81(dst, taps[0], taps[1], taps[2], taps[3], cwp, 128u);
            }
#else
            for (uint32_t d = 0u; d < 128u; d++) {
                const uint32_t c = ch + d;
                const float *wc  = cw + (size_t)c * 4u;
                float sum = wc[0] * t0[c] + wc[1] * t1[c] + wc[2] * t2[c] + wc[3] * t3[c];
                dst[d] = dn_silu(sum);
            }
            if (hb < 32u) {
                q4_l2_norm_f32(dst, dst, 128u, eps, 0);
            }
#endif
        }
    }
}

/* Wave 3C-2 (G-FUSE): Pack L2-hot o_chunk_l2[bt, 4128] -> pre-packed SSM_OUT act_u8_ddr + sx_ddr!
 * Matches q4_t32_ws_u8_act_worker (Hexagon) and q4_linear_ws_tile32_hmx_u8s8 (host-ref) 0-ULP! */
static void dn_gfuse_pack_chunk_u8(const dn_wy_pp_stream_job_t *sj,
                                   uint32_t mi64, uint32_t t0, uint32_t bt,
                                   uint32_t wid, uint32_t nw) {
    const uint32_t n_m64   = sj->pp.n_chunks;
    const int      do_fw64 = (sj->wout_fwht_blk == 64u) ? 1 : 0;
#ifdef __hexagon__
    uint8_t *wbase   = (uint8_t *)(sj->pp.ctx->worker_dq + (size_t)wid * 12288u); /* 48 KiB L1D */
    uint8_t *u8_q4   = wbase;                                                     /* 8 KiB [4][2048] */
    float   *f32_tmp = (float *)(wbase + 8192u);                                  /* 8 KiB [2048] */
    for (uint32_t task = wid; task < 32u; task += nw) {
        const uint32_t kt = task >> 4;
        const uint32_t q  = task & 15u;
        const uint32_t r0 = q * 4u;
        uint8_t *act_slab = sj->act_u8_ddr + (size_t)n_m64 * 64u * (kt * 2048u)
                          + (size_t)mi64 * 64u * 2048u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            const uint32_t lr = r0 + k;
            const uint32_t t  = t0 + lr;
            uint8_t *dst_u    = u8_q4 + (size_t)k * 2048u;
            float   *dst_sx   = sj->sx_ddr + (size_t)t * 2u + kt;
            if (lr < bt) {
                const float *src = sj->o_chunk_l2 + (size_t)lr * 4128u + (size_t)kt * 2048u;
                if (do_fw64) {
                    const float amax = q4_hvx_fwht64_sign_maxabs_f32_v81(
                        f32_tmp, src, sj->wout_sign_mask, 32u);
                    q4_hmx_quant_act_u8_given_amax_v81(f32_tmp, 2048u, dst_u, dst_sx, amax);
                } else {
                    q4_hmx_quant_act_u8_nosum_v81(src, 2048u, dst_u, dst_sx);
                }
            } else {
                memset(dst_u, 0x80, 2048u);
                *dst_sx = 0.0f;
            }
        }
        q4_hmx_pack_act_quad_u8_v81(u8_q4, act_slab + (size_t)q * 128u, 2048u);
    }
#else
    (void)mi64; (void)n_m64;
    float *row_tmp = sj->pp.ctx->worker_dq + (size_t)wid * 12288u;
    for (uint32_t lr = wid; lr < bt; lr += nw) {
        const uint32_t t = t0 + lr;
        memcpy(row_tmp, sj->o_chunk_l2 + (size_t)lr * 4128u, 4096u * sizeof(float));
        if (do_fw64) {
            (void)q4_fwht_apply_ref(row_tmp, 4096u, 64u, sj->wout_fwht_flags, sj->wout_fwht_seed);
        }
        uint8_t *dst_u  = sj->act_u8_ddr + (size_t)t * 4096u;
        float   *dst_sx = sj->sx_ddr     + (size_t)t * 2u;
        for (uint32_t bk = 0u; bk < 2u; ++bk) {
            const float *xg = row_tmp + (size_t)bk * 2048u;
            float amax = 0.0f;
            for (uint32_t i = 0u; i < 2048u; ++i) {
                float a = fabsf(xg[i]);
                if (a > amax) amax = a;
            }
            const float sx  = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            dst_sx[bk] = sx;
            for (uint32_t i = 0u; i < 2048u; ++i) {
                int q = (int)lrintf(xg[i] * inv);
                if (q < -127) q = -127;
                if (q >  127) q =  127;
                dst_u[(size_t)bk * 2048u + i] = (uint8_t)(q + 128);
            }
        }
    }
#endif
}

#ifndef __hexagon__
/* Exact host-ref mirror of q4_fitq_hmx_quant_act_u8_host (q4_matmul.c) for FITQ-t4 G-FUSE parity! */
static void dn_fitq_quant_act_u8_host(const float *src_f32, uint32_t k_cols,
                                      uint8_t *dst_u8, float *sx_out,
                                      int32_t *sum_a8_out, float *l2_a_out) {
    float amax = 0.0f;
    for (uint32_t c = 0u; c < k_cols; ++c) {
        float a = fabsf(src_f32[c]);
        if (a > amax) amax = a;
    }
    *sx_out = amax * (1.0f / 127.0f);
    if (!(amax > 0.0f)) {
        memset(dst_u8, 0x80, k_cols);
        *sum_a8_out = 0;
        *l2_a_out = 0.0f;
        return;
    }
    const float inv = 127.0f / amax;
    int32_t sum_a = 0, l2_i = 0;
    for (uint32_t c = 0u; c < k_cols; ++c) {
        int32_t q = (int32_t)nearbyintf(src_f32[c] * inv);
        if (q >  127) q =  127;
        if (q < -127) q = -127;
        dst_u8[c] = (uint8_t)((uint32_t)q ^ 0x80u);
        sum_a += q;
        l2_i  += q * q;
    }
    *sum_a8_out = sum_a;
    *l2_a_out   = (float)l2_i;
}
#endif

/* Wave 4C (W4C-G1): Pack L2-hot o_chunk_l2[bt, 4128] -> FITQ-t4 W8A8 act_crot_ddr [mi64][64*4096]
 * + sx_tok/dc_tok in buf_fwht_rot! Matches q4_fitq_hmx_ws_pipe_worker (Hexagon & host-ref) 0-ULP! */
static void dn_gfuse_pack_chunk_fitq(const dn_wy_pp_stream_job_t *sj,
                                     uint32_t mi64, uint32_t t0, uint32_t bt,
                                     uint32_t wid, uint32_t nw,
                                     float *io_max_l2) {
    uint8_t *mi_dst  = sj->act_u8_ddr + (size_t)mi64 * 262144u;        /* 64 * 4096 B */
    float   *l1_xrot = sj->pp.ctx->worker_dq + (size_t)wid * 12288u;   /* 16 KiB [4096] */
    uint8_t *l1_u8   = (uint8_t *)(l1_xrot + 4096u);                   /* 16 KiB [4][4096] */
    float    max_l2  = *io_max_l2;
    for (uint32_t lq = wid; lq < 16u; lq += nw) {
        const uint32_t r0 = lq * 4u;
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint32_t lr = r0 + s;
            const uint32_t t  = t0 + lr;
            uint8_t *u8_dst = l1_u8 + (size_t)s * 4096u;
            if (lr < bt) {
                const float *src = sj->o_chunk_l2 + (size_t)lr * 4128u;
#ifdef __hexagon__
                q4_hvx_memcpy_128b_v81(l1_xrot, src, 128u);
#else
                memcpy(l1_xrot, src, 4096u * sizeof(float));
#endif
                q4_fitq_rot_in_inplace(l1_xrot, 4096u, sj->fitq_rot_in, sj->fitq_in_signs);
                int32_t sum_a8 = 0;
                float   l2_a   = 0.0f;
#ifdef __hexagon__
                q4_hmx_quant_act_u8_full_v81(l1_xrot, 4096u, u8_dst,
                                             &sj->sx_ddr[t], &sum_a8, &l2_a);
#else
                dn_fitq_quant_act_u8_host(l1_xrot, 4096u, u8_dst,
                                          &sj->sx_ddr[t], &sum_a8, &l2_a);
#endif
                sj->dc_ddr[t] = sj->fitq_dc_coeff * (float)sum_a8;
                if (l2_a > max_l2) max_l2 = l2_a;
            } else {
                memset(u8_dst, 0x80, 4096u);
                sj->sx_ddr[t] = 0.0f;
                sj->dc_ddr[t] = 0.0f;
            }
        }
#ifdef __hexagon__
        q4_hmx_pack_act_quad_u8_v81(l1_u8, mi_dst + (size_t)lq * 128u, 4096u);
#else
        memcpy(mi_dst + (size_t)(lq * 4u) * 4096u, l1_u8, (size_t)4u * 4096u);
#endif
    }
    *io_max_l2 = max_l2;
}

static void dn_wy_pp_stream_worker(void *arg, uint32_t wid, uint32_t nw) {
    dn_wy_pp_stream_job_t *sj = (dn_wy_pp_stream_job_t *)arg;
    dn_wy_pp_job_t *p = &sj->pp;
    const uint32_t n_other  = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t n_chunks = p->n_chunks;
    const uint32_t max_g    = p->n_heads_group;
    const uint32_t n_groups = p->n_groups;
    if (nw == 0u || wid >= nw || max_g == 0u || max_g > 8u) return;
    uint16_t * const l_l2   = p->ddr_spad + (size_t)wid * 4352u;
    uint32_t seq = 0u;

    /* 1. Parallel gate_log + beta from pre_aux (FP32 or FP16-z+FP32-ba) AND 1x load all 32 heads of S -> VTCM! */
    for (uint32_t t = wid; t < p->batch_k; t += nw) {
        const float *bt = sj->pre_aux_f16
                        ? (const float *)(sj->pre_aux_f16 + (size_t)t * sj->aux_stride_h + 4096u)
                        : (sj->pre_aux + (size_t)t * 4160u + 4096u);
        const float *at = bt + 32u;
        float *gl_dst   = sj->gate_log_wr + (size_t)t * 32u;
        float *b_dst    = sj->beta_wr     + (size_t)t * 32u;
#ifdef __hexagon__
        if ((((uintptr_t)at | (uintptr_t)gl_dst | (uintptr_t)sj->ssm_dt | (uintptr_t)sj->ssm_a) & 127u) == 0u) {
            dn_hvx_gate_log_vec32(gl_dst, at, sj->ssm_dt, sj->ssm_a);
        } else
#endif
        for (uint32_t vh = 0u; vh < 32u; vh++) {
            gl_dst[vh] = sj->ssm_a[vh] * dn_softplus(at[vh] + sj->ssm_dt[vh]);
        }
#ifdef __hexagon__
        if ((((uintptr_t)bt | (uintptr_t)b_dst) & 127u) == 0u) {
            q4_hvx_sigmoid_f32_v81(b_dst, bt, 32u);
        } else
#endif
        for (uint32_t vh = 0u; vh < 32u; vh++) {
            b_dst[vh] = dn_sigmoid(bt[vh]);
        }
    }
    for (uint32_t vh = wid; vh < 32u; vh += nw) {
        dn_pp_head_t htmp;
        htmp.s_state     = (float    *)(p->vtcm_base + p->L.off_s_state     + (size_t)vh * p->L.state_f32_sz);
        htmp.s_col_tiles = (uint16_t *)(p->vtcm_base + p->L.off_s_col_tiles + (size_t)vh * p->L.state_tiles_sz);
        htmp.vh          = vh;
        dn_pp_hvx_load_s(&htmp, p->layer_s_ddr, p->s_in_f16);
    }
    if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;

    const uint32_t z_str_use = sj->pre_aux_f16 ? sj->aux_stride_h : 4160u;
    const int      fuse_any  = (sj->fuse_u8 || sj->fuse_fitq) ? 1 : 0;
    float          local_max_l2 = 0.0f;

    /* 2. Chunk-outer C=64 streaming across all 32 heads (0 alias hazard when o_gated == pre_qkv!) */
    for (uint32_t c = 0u; c < n_chunks; c++) {
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
        const uint32_t t0      = c * 64u;
        const uint32_t bt      = (p->batch_k - t0 > 64u) ? 64u : (p->batch_k - t0);
        const int      is_last = (c + 1u == n_chunks) ? 1 : 0;

        /* Step C0: 8T conv1d+SiLU+L2Norm -> head-contiguous L2-hot h_chunk[1 MiB f16 / 2 MiB f32], then commit chist */
        float *conv_l1 = (p->ctx && p->ctx->worker_dq)
            ? (float *)(((uintptr_t)(p->ctx->worker_dq + (size_t)wid * 12288u) + 127u) & ~(uintptr_t)127u)
            : NULL;
        dn_conv_chunk_hc_slice(sj->chist,
                               sj->pre_qkv     ? (sj->pre_qkv     + (size_t)t0 * 8192u)            : NULL,
                               sj->pre_qkv_f16 ? (sj->pre_qkv_f16 + (size_t)t0 * sj->qkv_stride_h) : NULL,
                               sj->qkv_stride_h, sj->cw, sj->h_chunk, conv_l1, (int)sj->h_is_f16,
                               bt, sj->eps, wid, nw);
        if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (wid == 0u) {
            if (sj->pre_qkv_f16) {
                dn_commit_conv_hist_f16(sj->chist,
                                        sj->pre_qkv_f16 + (size_t)t0 * sj->qkv_stride_h,
                                        sj->qkv_stride_h, bt);
            } else if (sj->pre_qkv) {
                dn_commit_conv_hist(sj->chist, sj->pre_qkv + (size_t)t0 * 8192u, bt);
            }
        }

        /* Step C1: Continuous 2-group ping-pong across all 32 heads (0 bubble between head waves!) */
        uint32_t h_seq = 0u;
        uint32_t cur_a = (32u > max_g) ? max_g : 32u;
        uint32_t cur_b = (n_groups >= 2u && 32u > cur_a)
                       ? ((32u - cur_a > max_g) ? max_g : (32u - cur_a)) : 0u;
        float         *o_dst_c  = fuse_any ? sj->o_chunk_l2 : p->o_out;
        const uint32_t o_t0_c   = fuse_any ? 0u             : t0;
        const uint32_t o_str_c  = fuse_any ? 4128u          : 4096u;
        const int      h_mode   = sj->h_is_f16 ? 2 : 1;

        /* Wave-0 Prologue A */
        for (uint32_t h = wid; h < cur_a && h < 8u; h += nw) {
            dn_pp_init_head(&p->heads_a[h], &p->L, p->vtcm_base, h, 0u, h, p->grouped);
            dn_pp_hvx_phase1a(&p->heads_a[h], sj->h_chunk, p->gate_log, p->beta, t0, bt, 0u, h_mode);
            dn_pp_hvx_phase1b(&p->heads_a[h], sj->h_chunk, t0, bt, h_mode);
        }
        if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        int sub_a = Q4_OK, sub_b = Q4_OK;
        if (wid == 0u) {
            sub_a = dn_wy_pp_submit_hmx(p, 0u, p->heads_a, cur_a, DN_HMX_OP_H1_FULL, 0u, 0);
        }

        /* Wave-0 Prologue B || H1_FULL(A) */
        for (uint32_t h = wid; h < cur_b && h < 8u; h += nw) {
            dn_pp_init_head(&p->heads_b[h], &p->L, p->vtcm_base, max_g + h, 1u, cur_a + h, p->grouped);
            dn_pp_hvx_phase1a(&p->heads_b[h], sj->h_chunk, p->gate_log, p->beta, t0, bt, 0u, h_mode);
            dn_pp_hvx_phase1b(&p->heads_b[h], sj->h_chunk, t0, bt, h_mode);
        }
        if (wid == 0u) dn_wy_pp_wait_hmx(p, sub_a);
        if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
        if (wid == 0u && cur_b > 0u) {
            sub_b = dn_wy_pp_submit_hmx(p, 1u, p->heads_b, cur_b, DN_HMX_OP_H1_FULL, 0u, 0);
        }

        while (h_seq < 32u) {
            const uint32_t next_h_seq = h_seq + cur_a + cur_b;
            const int      has_nw     = (next_h_seq < 32u) ? 1 : 0;
            const uint32_t rem_n      = has_nw ? (32u - next_h_seq) : 0u;
            const uint32_t cur_a_n    = has_nw ? ((rem_n > max_g) ? max_g : rem_n) : 0u;
            const uint32_t cur_b_n    = (has_nw && n_groups >= 2u && rem_n > cur_a_n)
                                      ? ((rem_n - cur_a_n > max_g) ? max_g : (rem_n - cur_a_n)) : 0u;

            /* Step 1: HVX Phase2+3(A) || HMX H1_FULL(B) */
            for (uint32_t h = wid; h < cur_a && h < 8u; h += nw) {
                dn_pp_hvx_phase2(&p->heads_a[h], l_l2);
                dn_pp_hvx_phase3(&p->heads_a[h], sj->h_chunk, t0, bt, h_mode);
            }
            if (wid == 0u && cur_b > 0u) dn_wy_pp_wait_hmx(p, sub_b);
            if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            if (wid == 0u) sub_a = dn_wy_pp_submit_hmx(p, 0u, p->heads_a, cur_a, DN_HMX_OP_H2, 0u, 0);

            /* Step 2: HVX Phase2+3(B) || HMX H2(A) */
            for (uint32_t h = wid; h < cur_b && h < 8u; h += nw) {
                dn_pp_hvx_phase2(&p->heads_b[h], l_l2);
                dn_pp_hvx_phase3(&p->heads_b[h], sj->h_chunk, t0, bt, h_mode);
            }
            if (wid == 0u) dn_wy_pp_wait_hmx(p, sub_a);
            if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            if (wid == 0u && cur_b > 0u) sub_b = dn_wy_pp_submit_hmx(p, 1u, p->heads_b, cur_b, DN_HMX_OP_H2, 0u, 0);

            /* Step 3: HVX Phase4+5+FusedGnorm(A -> o_chunk_l2 or o_gated_out) || HMX H2(B) */
            for (uint32_t h = wid; h < cur_a && h < 8u; h += nw) {
                dn_pp_hvx_phase4_5(&p->heads_a[h], o_dst_c, o_t0_c, o_str_c, t0, bt,
                                   sj->pre_aux, sj->pre_aux_f16, z_str_use,
                                   sj->ssm_nw, sj->eps, sj->np1);
            }
            if (wid == 0u && cur_b > 0u) dn_wy_pp_wait_hmx(p, sub_b);
            if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            if (wid == 0u) sub_a = dn_wy_pp_submit_hmx(p, 0u, p->heads_a, cur_a, DN_HMX_OP_H3, 0u, 0);

            /* Step 4: HVX Phase4+5+FusedGnorm(B -> o_chunk_l2 or o_gated_out) || HMX H3(A) */
            for (uint32_t h = wid; h < cur_b && h < 8u; h += nw) {
                dn_pp_hvx_phase4_5(&p->heads_b[h], o_dst_c, o_t0_c, o_str_c, t0, bt,
                                   sj->pre_aux, sj->pre_aux_f16, z_str_use,
                                   sj->ssm_nw, sj->eps, sj->np1);
            }
            if (wid == 0u) dn_wy_pp_wait_hmx(p, sub_a);
            if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            if (wid == 0u && cur_b > 0u) sub_b = dn_wy_pp_submit_hmx(p, 1u, p->heads_b, cur_b, DN_HMX_OP_H3, 0u, 0);

            /* Step 5: HVX Phase6(A) [+ Phase1a/1b(A_next_wave)] || HMX H3(B) */
            uint32_t *ov_ptr = p->s_check_overflow ? &p->s_f16_overflow : NULL;
            for (uint32_t h = wid; h < cur_a && h < 8u; h += nw) {
                float *dst_h = p->s_out_f16
                    ? p->heads_a[h].s_state
                    : ((float *)p->layer_s_ddr + (size_t)p->heads_a[h].vh * (128u * 128u));
                dn_pp_hvx_phase6(&p->heads_a[h], dst_h, 0u, !is_last);
                if (is_last && p->s_out_f16) dn_pp_hvx_store_s_f16(&p->heads_a[h], p->layer_s_ddr, ov_ptr);
            }
            if (has_nw) {
                for (uint32_t h = wid; h < cur_a_n && h < 8u; h += nw) {
                    dn_pp_init_head(&p->heads_a[h], &p->L, p->vtcm_base, h, 0u, next_h_seq + h, p->grouped);
                    dn_pp_hvx_phase1a(&p->heads_a[h], sj->h_chunk, p->gate_log, p->beta, t0, bt, 0u, h_mode);
                    dn_pp_hvx_phase1b(&p->heads_a[h], sj->h_chunk, t0, bt, h_mode);
                }
            }
            if (wid == 0u && cur_b > 0u) dn_wy_pp_wait_hmx(p, sub_b);
            if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            if (wid == 0u && has_nw) {
                sub_a = dn_wy_pp_submit_hmx(p, 0u, p->heads_a, cur_a_n, DN_HMX_OP_H1_FULL, 0u, 0);
            }

            /* Step 6: HVX Phase6(B) [+ Phase1a/1b(B_next_wave)] || HMX H1_FULL(A_next_wave) */
            for (uint32_t h = wid; h < cur_b && h < 8u; h += nw) {
                float *dst_h = p->s_out_f16
                    ? p->heads_b[h].s_state
                    : ((float *)p->layer_s_ddr + (size_t)p->heads_b[h].vh * (128u * 128u));
                dn_pp_hvx_phase6(&p->heads_b[h], dst_h, 0u, !is_last);
                if (is_last && p->s_out_f16) dn_pp_hvx_store_s_f16(&p->heads_b[h], p->layer_s_ddr, ov_ptr);
            }
            if (has_nw) {
                for (uint32_t h = wid; h < cur_b_n && h < 8u; h += nw) {
                    dn_pp_init_head(&p->heads_b[h], &p->L, p->vtcm_base, max_g + h, 1u, next_h_seq + cur_a_n + h, p->grouped);
                    dn_pp_hvx_phase1a(&p->heads_b[h], sj->h_chunk, p->gate_log, p->beta, t0, bt, 0u, h_mode);
                    dn_pp_hvx_phase1b(&p->heads_b[h], sj->h_chunk, t0, bt, h_mode);
                }
                if (wid == 0u) dn_wy_pp_wait_hmx(p, sub_a);
            }
            if (has_nw || !is_last) {
                if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
                if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return;
            }
            if (wid == 0u && has_nw && cur_b_n > 0u) {
                sub_b = dn_wy_pp_submit_hmx(p, 1u, p->heads_b, cur_b_n, DN_HMX_OP_H1_FULL, 0u, 0);
            }

            h_seq = next_h_seq;
            cur_a = cur_a_n;
            cur_b = cur_b_n;
        }

        /* Wave 3C-2 + Wave 4C (G-FUSE): Pack L2-hot o_chunk_l2 -> SSM_OUT TILE32 or FITQ-t4 act_u8 & clean! */
        if (sj->fuse_u8) {
            dn_gfuse_pack_chunk_u8(sj, c, t0, bt, wid, nw);
#ifdef __hexagon__
            if (sj->clean_act_u8) {
                if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
                /* Clean chunk c's 2 x 128 KiB act_u8 slabs in parallel across nw workers while L2-hot! */
                const uint32_t lines_per_slab = 1024u; /* 128 KiB / 128 B */
                const uint32_t tot_lines      = 2u * lines_per_slab;
                const uint32_t lpw            = (tot_lines + nw - 1u) / nw;
                const uint32_t l0             = wid * lpw;
                const uint32_t l1             = (l0 + lpw < tot_lines) ? (l0 + lpw) : tot_lines;
                if (l0 < l1) {
                    if (l0 < lines_per_slab) {
                        const uint32_t e0 = (l1 < lines_per_slab) ? l1 : lines_per_slab;
                        uint8_t *s0 = sj->act_u8_ddr + (size_t)c * 131072u + (size_t)l0 * 128u;
                        q4_dcache_clean(s0, (size_t)(e0 - l0) * 128u);
                    }
                    if (l1 > lines_per_slab) {
                        const uint32_t s1_i = (l0 > lines_per_slab) ? (l0 - lines_per_slab) : 0u;
                        const uint32_t e1_i = l1 - lines_per_slab;
                        uint8_t *s1 = sj->act_u8_ddr + (size_t)n_chunks * 131072u
                                    + (size_t)c * 131072u + (size_t)s1_i * 128u;
                        q4_dcache_clean(s1, (size_t)(e1_i - s1_i) * 128u);
                    }
                }
            }
#endif
        } else if (sj->fuse_fitq) {
            dn_gfuse_pack_chunk_fitq(sj, c, t0, bt, wid, nw, &local_max_l2);
#ifdef __hexagon__
            if (sj->clean_act_u8) {
                if (gdn_barrier_sync(&p->bar, wid, n_other, &seq) != Q4_OK) return;
                /* Clean chunk c's contiguous 256 KiB FITQ-t4 act_crot_ddr slab in parallel while L2-hot! */
                const uint32_t tot_lines = 2048u; /* 256 KiB / 128 B */
                const uint32_t lpw       = (tot_lines + nw - 1u) / nw;
                const uint32_t l0        = wid * lpw;
                const uint32_t l1        = (l0 + lpw < tot_lines) ? (l0 + lpw) : tot_lines;
                if (l0 < l1) {
                    uint8_t *s0 = sj->act_u8_ddr + (size_t)c * 262144u + (size_t)l0 * 128u;
                    q4_dcache_clean(s0, (size_t)(l1 - l0) * 128u);
                }
            }
#endif
        }
    }
    if (sj->fuse_fitq && wid < 16u) {
        sj->w_max_l2_a[wid] = local_max_l2;
    }
}

static int q4_deltanet_hmx_pp_stream_run(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                         const float *pre_qkv, const uint16_t *pre_qkv_f16,
                                         uint32_t qkv_stride_h,
                                         const float *pre_aux_4160, const uint16_t *pre_aux_f16,
                                         uint32_t aux_stride_h,
                                         uint32_t batch_k, uint32_t sub_off, uint32_t total_s_tok,
                                         uint32_t step_flags,
                                         float *o_gated_out, q4_prof_t *prof) {
    if (!ctx || !ctx->state || (!pre_qkv && !pre_qkv_f16) ||
        (!pre_aux_4160 && !pre_aux_f16) || !o_gated_out) return Q4_ERR_INVALID_ARG;
    if (layer_id >= Q4_TRUNK_LAYERS || batch_k < 32u || batch_k > Q4_TWO_PASS_MAX_STOK) return Q4_ERR_INVALID_ARG;
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || (step_flags & Q4_STEP_FLAG_VERIFY_NOMUT)) return Q4_ERR_INVALID_ARG;
    if (!(step_flags & Q4_STEP_FLAG_USE_HMX)) return Q4_ERR_INVALID_ARG;
    if (((step_flags | q4_session_flags(ctx->sess)) & Q4_STEP_FLAG_GDN_HMX_PP) == 0u) return Q4_ERR_INVALID_ARG;
    if (ctx->loop_extra_pass != 0u || ctx->dbg.on_tensor || ctx->dbg.buf) return Q4_ERR_INVALID_ARG;
    if (ctx->state->gdn_state_dtype > 1u || !ctx->state->gdn_s_vaddr || !ctx->state->gdn_conv_vaddr) return Q4_ERR_INVALID_ARG;
    if (!ctx->buf_tmp_a || !ctx->buf_tmp_b || ctx->max_batch_k < 64u) return Q4_ERR_INVALID_ARG;

    /* Guard: o_gated_out may alias pre_qkv (proven safe for both FP32 & FP16!), never pre_aux! */
    const uintptr_t og_lo = (uintptr_t)o_gated_out;
    const uintptr_t og_hi = og_lo + (size_t)batch_k * 4096u * sizeof(float);
    const uintptr_t ax_lo = pre_aux_f16 ? (uintptr_t)pre_aux_f16 : (uintptr_t)pre_aux_4160;
    const uintptr_t ax_hi = ax_lo + (pre_aux_f16 ? ((size_t)batch_k * aux_stride_h * sizeof(uint16_t))
                                                 : ((size_t)batch_k * 4160u * sizeof(float)));
    if (!(og_hi <= ax_lo || og_lo >= ax_hi)) return Q4_ERR_INVALID_ARG;

    int8_t gslot_i = ctx->gdn_slot[layer_id];
    if (gslot_i < 0) return Q4_ERR_INVALID_ARG;
    const uint32_t gslot = (uint32_t)gslot_i;
    const uint32_t gbit  = (gslot < 32u) ? (1u << gslot) : 0u;

    const q4_tensor_view_t *w_a    = &ctx->layer_t[layer_id][Q4_TID_SSM_A];
    const q4_tensor_view_t *w_dt   = &ctx->layer_t[layer_id][Q4_TID_SSM_DT_BIAS];
    const q4_tensor_view_t *w_conv = &ctx->layer_t[layer_id][Q4_TID_SSM_CONV1D];
    const q4_tensor_view_t *w_norm = &ctx->layer_t[layer_id][Q4_TID_SSM_NORM];
    const q4_tensor_view_t *w_out  = &ctx->layer_t[layer_id][Q4_TID_SSM_OUT];
    if (!w_a->data || !w_dt->data || !w_conv->data || !w_norm->data) return Q4_ERR_NOT_INIT;

    const size_t layer_stride_b = (ctx->state->gdn_state_dtype == 1u)
                                ? ((size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(uint16_t))
                                : ((size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(float));
    uint8_t *layer_s_ptr = (uint8_t *)(uintptr_t)ctx->state->gdn_s_vaddr + (size_t)gslot * layer_stride_b;
    const int s_in_f16   = (ctx->state->gdn_state_dtype == 1u || ((ctx->gdn_s_f16_packed & gbit) != 0u)) ? 1 : 0;
    /* Wave 3E (W3E-3): Keep D1a transparent FP16 GDN state OFF for dtype==0u (prefill writes S once;
     * decode B<=8 keeps FP32 where 512 KiB uDMA is already 100% hidden -> saves -6 ms conversion!). */
    const int s_out_f16  = (ctx->state->gdn_state_dtype == 1u) ? 1 : 0;
    const size_t in_s_bytes = s_in_f16
                            ? ((size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(uint16_t))
                            : ((size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(float));
    float *chist       = (float *)(uintptr_t)ctx->state->gdn_conv_vaddr + (size_t)gslot * 3u * Q4_GDN_QKV_DIM;
    const int grouped  = (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_GDN_PAIR_GROUPED)) ? 1 : 0;
    const int a_neg    = (!ctx->rm_hdr || (ctx->rm_hdr->flags & Q4_MODEL_FLAG_SSM_A_NEGATED)) ? 1 : 0;
    const int np1      = ((w_norm->flags & Q4_TFLAG_NORM_PLUS_ONE) ||
                          (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
    const float eps    = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const uint32_t nw  = q4_session_n_workers(ctx->sess);
    const size_t spad_bytes  = ((size_t)(nw ? nw : 1u) * 4352u * sizeof(uint16_t) + 127u) & ~(size_t)127u;
    const size_t sj_off      = spad_bytes + 256u;
    const size_t sj_bytes    = (sizeof(dn_wy_pp_stream_job_t) + 127u) & ~(size_t)127u;
    const size_t wy_hmx_need = sj_off + sj_bytes;

    /* Wave 3C-2 + Wave 4C (W4C-G1 G-FUSE): Strict fail-closed eligibility to fuse L2 o_chunk ->
     * SSM_OUT TILE32 OR FITQ-t4 W8A8 act_u8 (eliminates 1.92 GB o_gated DDR R/W across 30 layers!). */
    int fuse_u8      = 0;
    int fuse_fitq    = 0;
    int clean_act_u8 = 0;
    q4_fitq_mat_hdr_t fhdr;
    memset(&fhdr, 0, sizeof(fhdr));
    const uint32_t n_m64   = (batch_k + 63u) >> 6;
    const size_t   act_b   = (size_t)n_m64 * 64u * 4096u;
    const size_t   sx_off  = (act_b + 127u) & ~(size_t)127u;
    const size_t   ochk_off = 8519680u; /* +8.125 MiB (strictly > max sx_end = 8,404,992 B!) */
    const size_t   ochk_end = ochk_off + (size_t)64u * 4128u * sizeof(float); /* 9,576,448 B <= 10 MiB */
    if (sub_off == 0u && batch_k == total_s_tok && batch_k >= 64u &&
        w_out->data != NULL && w_out->k_cols == 4096u && w_out->n_rows == Q4_HIDDEN_SIZE &&
        ctx->buf_qkvz != NULL && ctx->buf_tmp_c != NULL && ctx->worker_dq != NULL &&
        ctx->buf_qkvz_pool_elems * sizeof(float) >= ochk_end) {
        /* Guard: pre_qkv / pre_aux / o_gated must not alias ctx->buf_qkvz! */
        const uintptr_t q0 = (uintptr_t)ctx->buf_qkvz;
        const uintptr_t q1 = q0 + ctx->buf_qkvz_pool_elems * sizeof(float);
        const uintptr_t p0 = pre_qkv_f16 ? (uintptr_t)pre_qkv_f16 : (uintptr_t)pre_qkv;
        const uintptr_t p1 = p0 + (pre_qkv_f16 ? ((size_t)batch_k * qkv_stride_h * sizeof(uint16_t))
                                               : ((size_t)batch_k * 8192u * sizeof(float)));
        if ((p1 <= q0 || p0 >= q1) && (ax_hi <= q0 || ax_lo >= q1) && (og_hi <= q0 || og_lo >= q1)) {
            if (w_out->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
                (w_out->fwht_block_size == 0u || w_out->fwht_block_size == 64u) &&
                (w_out->qtype == Q4_QT_HVX_Q8_G64 || w_out->qtype == Q4_QT_HVX_W4_G64 ||
                 w_out->qtype == Q4_QT_HVX_W6_G64 || w_out->qtype == Q4_QT_HVX_W3_G64 ||
                 w_out->qtype == Q4_QT_HVX_W2_G64)) {
                const size_t pair_b = 2u * q4_tile32_bytes(w_out->qtype, 4096u);
                q4_t32_ws_u8_vtcm_layout_t t32_vlay;
#ifdef __hexagon__
                q4_vtcm_arena_t *vtcm_c = q4_session_vtcm(ctx->sess);
                q4_dma_ctx_t    *dma_c  = q4_session_dma(ctx->sess);
                if (ctx->hmx_i8_verified == 1 && vtcm_c && vtcm_c->overlay_base &&
                    vtcm_c->overlay_bytes > 0u && ((uintptr_t)w_out->data & 127u) == 0u) {
                    const int w_ddr  = (((uintptr_t)w_out->data < (uintptr_t)vtcm_c->base) ||
                                        ((uintptr_t)w_out->data >= (uintptr_t)(vtcm_c->base + vtcm_c->usable_size))) ? 1 : 0;
                    const int want_u = (!ctx->dma_busy_moe && dma_c && dma_c->udma_enabled &&
                                        w_ddr && (pair_b & 127u) == 0u) ? 1 : 0;
                    if (q4_t32_ws_u8_plan_vtcm(&t32_vlay, (uintptr_t)vtcm_c->overlay_base,
                                               vtcm_c->overlay_bytes, 2048u, Q4_HIDDEN_SIZE >> 6,
                                               pair_b, want_u)) {
                        fuse_u8      = 1;
                        clean_act_u8 = (!ctx->dma_busy_moe && dma_c && dma_c->udma_enabled) ? 1 : 0;
                    }
                }
#else
                if (q4_t32_ws_u8_plan_vtcm(&t32_vlay, (uintptr_t)0x00018000u, 8096u * 1024u,
                                           2048u, Q4_HIDDEN_SIZE >> 6, pair_b, 1)) {
                    fuse_u8 = 1;
                }
#endif
            } else if (w_out->layout_mode == Q4_LAYOUT_HVX_FITQ32 &&
                       w_out->qtype == Q4_QT_HVX_FITQ_T4 &&
                       batch_k > Q4_MAX_BATCH_K && n_m64 >= 2u &&
                       ctx->buf_fwht_rot != NULL && ctx->buf_fwht_cap_elems >= 81920u) {
                const uint32_t fcap = (w_out->desc && w_out->desc->byte_size > 0ULL &&
                                       w_out->desc->byte_size <= 0x7FFFFFFFULL)
                                    ? (uint32_t)w_out->desc->byte_size : 0x40000000u;
                if (q4_fitq_read_validate_hdr(w_out->data, fcap, w_out->n_rows, w_out->k_cols, &fhdr) == Q4_OK &&
                    fhdr.code_id == 3u && fhdr.rot_out <= 512u &&
                    (((uintptr_t)(w_out->data + fhdr.tiles_off)) & 127u) == 0u) {
                    q4_fitq_hmx_vtcm_layout_t fvlay;
                    const uint32_t raw_sub_b = (4096u >> 4) * 4096u; /* 1,048,576 B */
#ifdef __hexagon__
                    q4_vtcm_arena_t *vtcm_c = q4_session_vtcm(ctx->sess);
                    q4_dma_ctx_t    *dma_c  = q4_session_dma(ctx->sess);
                    if (ctx->hmx_i8_verified == 1 && vtcm_c && vtcm_c->overlay_base &&
                        vtcm_c->overlay_bytes > 0u) {
                        const int w_ddr = (((uintptr_t)w_out->data < (uintptr_t)vtcm_c->base) ||
                                           ((uintptr_t)w_out->data >= (uintptr_t)(vtcm_c->base + vtcm_c->usable_size))) ? 1 : 0;
                        const int q_ddr = (((uintptr_t)ctx->buf_qkvz < (uintptr_t)vtcm_c->base) ||
                                           ((uintptr_t)ctx->buf_qkvz >= (uintptr_t)(vtcm_c->base + vtcm_c->usable_size))) ? 1 : 0;
                        const int want_u = (!ctx->dma_busy_moe && dma_c && dma_c->udma_enabled) ? 1 : 0;
                        if (w_ddr && q_ddr &&
                            q4_fitq_hmx_plan_vtcm_ex(&fvlay, (uintptr_t)vtcm_c->overlay_base,
                                                     vtcm_c->overlay_bytes, 4096u, 2u,
                                                     262144u, 65536u, 8192u, raw_sub_b, want_u)) {
                            fuse_fitq    = 1;
                            clean_act_u8 = want_u;
                        }
                    }
#else
                    if (q4_fitq_hmx_plan_vtcm_ex(&fvlay, 0u, 8096u * 1024u, 4096u, 2u,
                                                 262144u, 65536u, 8192u, 0u, 0)) {
                        fuse_fitq = 1;
                    }
                    (void)raw_sub_b;
#endif
                }
            }
        }
    }

    /* CRITICAL: When fuse_u8 or fuse_fitq == 1, buf_qkvz [0..9.13 MiB) holds act_u8+o_chunk_l2 (which
     * overlaps buf_tmp_a at +6 MiB!), so place gate_log & beta (512 KiB) in idle ctx->buf_tmp_c (>= 1 MiB)! */
    float *gb_buf = (fuse_u8 || fuse_fitq) ? ctx->buf_tmp_c : ctx->buf_tmp_a;

    /* Keep dn_wy_pp_stream_job_t (~3.5 KiB) in ctx->buf_gdn_wy_hmx (NOT on QuRT stack -> frame < 1 KiB!). */
    dn_pp_vtcm_layout_t L_solved;
    memset(&L_solved, 0, sizeof(L_solved));
    uint32_t nh_grp = 8u, n_grp = 2u;
    dn_wy_pp_stream_job_t *sj = NULL;
#ifdef __hexagon__
    if (!q4_session_hmx_available(ctx->sess)) return Q4_ERR_HMX_LOCK;
    if ((((uintptr_t)layer_s_ptr | (uintptr_t)ctx->buf_tmp_b | (uintptr_t)o_gated_out) & 127u) != 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    if (!vtcm || !vtcm->overlay_base || !vtcm->hmx_bias_id ||
        ((uintptr_t)vtcm->overlay_base & 2047u) != 0u) {
        return Q4_ERR_INTERNAL;
    }
    const uintptr_t ov_raw  = (uintptr_t)vtcm->overlay_base;
    const uintptr_t ov_8k   = q4_align_up_ptr(ov_raw, 8192u);
    const size_t    ov_loss = (size_t)(ov_8k - ov_raw);
    if (vtcm->overlay_bytes <= ov_loss) return Q4_ERR_OOM_VTCM;
    if (!dn_pp_solve_layout(&L_solved, vtcm->overlay_bytes - ov_loss, ov_8k, nw,
                            grouped, 1, &nh_grp, &n_grp)) {
        return Q4_ERR_OOM_VTCM;
    }
    if (!ctx->buf_gdn_wy_hmx || ctx->buf_gdn_wy_hmx_bytes < wy_hmx_need) {
        free(ctx->buf_gdn_wy_hmx);
        ctx->buf_gdn_wy_hmx = memalign(128u, wy_hmx_need);
        ctx->buf_gdn_wy_hmx_bytes = ctx->buf_gdn_wy_hmx ? wy_hmx_need : 0u;
    }
    if (!ctx->buf_gdn_wy_hmx) return Q4_ERR_INTERNAL;
    sj = (dn_wy_pp_stream_job_t *)((uint8_t *)ctx->buf_gdn_wy_hmx + sj_off);
    memset(sj, 0, sizeof(*sj));
    sj->pp.L             = L_solved;
    sj->pp.n_heads_group = nh_grp;
    sj->pp.n_groups      = n_grp;
    sj->pp.vtcm_base     = (uint8_t *)ov_8k;
    sj->pp.scales_1      = vtcm->hmx_bias_id;
    sj->pp.ddr_spad      = (uint16_t *)ctx->buf_gdn_wy_hmx;
    q4_vtcm_preload_drain(ctx);
    if (ctx->gdn_s_dma_written & gbit) {
        q4_dcache_invalidate(layer_s_ptr, in_s_bytes);
        ctx->gdn_s_dma_written &= ~gbit;
    }
#else
    (void)gbit;
    (void)in_s_bytes;
    dn_pp_layout_build(&L_solved, 8u, 2u, 0, 0u, grouped, 1);
    const size_t vtcm_off   = dn_pp_align_up(wy_hmx_need, 2048u);
    const size_t total_need = 128u + vtcm_off + L_solved.total_bytes + 2048u;
    if (!ctx->buf_gdn_wy_hmx || ctx->buf_gdn_wy_hmx_bytes < total_need) {
        free(ctx->buf_gdn_wy_hmx);
        ctx->buf_gdn_wy_hmx = malloc(total_need);
        ctx->buf_gdn_wy_hmx_bytes = ctx->buf_gdn_wy_hmx ? total_need : 0u;
    }
    if (!ctx->buf_gdn_wy_hmx) return Q4_ERR_INTERNAL;
    const uintptr_t base_a = q4_align_up_ptr((uintptr_t)ctx->buf_gdn_wy_hmx, 128u);
    sj = (dn_wy_pp_stream_job_t *)(base_a + sj_off);
    memset(sj, 0, sizeof(*sj));
    sj->pp.L             = L_solved;
    sj->pp.n_heads_group = nh_grp;
    sj->pp.n_groups      = n_grp;
    sj->pp.ddr_spad      = (uint16_t *)base_a;
    sj->pp.vtcm_base     = (uint8_t *)q4_align_up_ptr(base_a + vtcm_off, 2048u);
    sj->pp.scales_1      = NULL;
#endif

    sj->pp.ctx              = ctx;
    sj->pp.layer_s_ddr      = layer_s_ptr;
    sj->pp.h_norm           = ctx->buf_tmp_b;
    sj->pp.gate_log         = gb_buf;
    sj->pp.beta             = gb_buf + (size_t)batch_k * 32u;
    sj->pp.o_out            = o_gated_out;
    sj->pp.batch_k          = batch_k;
    sj->pp.n_chunks         = n_m64;
    sj->pp.grouped          = grouped;
    sj->pp.use_nop          = (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0;
    sj->pp.s_in_f16         = s_in_f16;
    sj->pp.s_out_f16        = s_out_f16;
    sj->pp.s_check_overflow = (s_out_f16 && ctx->state->gdn_state_dtype == 0u) ? 1 : 0;
    sj->pp.s_f16_overflow   = 0u;
    sj->pp.hmx_err          = Q4_OK;
    sj->pre_qkv        = pre_qkv;
    sj->pre_qkv_f16    = pre_qkv_f16;
    sj->pre_aux        = pre_aux_4160;
    sj->pre_aux_f16    = pre_aux_f16;
    sj->qkv_stride_h   = qkv_stride_h;
    sj->aux_stride_h   = aux_stride_h;
    sj->chist          = chist;
    sj->h_chunk        = ctx->buf_tmp_b;
    sj->gate_log_wr    = gb_buf;
    sj->beta_wr        = gb_buf + (size_t)batch_k * 32u;
    if (fuse_u8) {
        uint8_t *qb         = (uint8_t *)ctx->buf_qkvz;
        sj->act_u8_ddr      = qb;
        sj->sx_ddr          = (float *)(qb + sx_off);
        sj->o_chunk_l2      = (float *)(qb + ochk_off);
        sj->wout_fwht_flags = w_out->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO);
        sj->wout_fwht_seed  = w_out->fwht_seed;
        sj->wout_fwht_blk   = w_out->fwht_block_size;
        sj->fuse_u8         = 1u;
        sj->clean_act_u8    = (uint8_t)clean_act_u8;
#ifdef __hexagon__
        if (w_out->fwht_block_size == 64u) {
            sj->wout_sign_mask = q4_fwht64_fill_sign_mask(
                sj->wout_fwht_flags, sj->wout_fwht_seed,
                (uint32_t *)((uint8_t *)ctx->buf_gdn_wy_hmx + spad_bytes));
        }
#endif
    } else if (fuse_fitq) {
        uint8_t *qb           = (uint8_t *)ctx->buf_qkvz;
        uint8_t *dp           = (uint8_t *)ctx->buf_fwht_rot;
        sj->act_u8_ddr        = qb;                       /* [n_m64][64*4096] <= 8.0 MiB */
        sj->sx_ddr            = (float *)(dp + 196608u);  /* +192 KiB in buf_fwht_rot (FIXED!) */
        sj->dc_ddr            = (float *)(dp + 204800u);  /* +200 KiB in buf_fwht_rot (FIXED!) */
        sj->o_chunk_l2        = (float *)(qb + ochk_off); /* +8.125 MiB in buf_qkvz (0 overlap!) */
        sj->fitq_in_signs     = (fhdr.flags & Q4_FITQ_FLAG_IN_SIGNS) ? (w_out->data + fhdr.insign_off) : NULL;
        sj->fitq_dc_coeff     = 29.0f - (float)fhdr.c256 * (1.0f / 256.0f);
        sj->fitq_rot_in       = fhdr.rot_in;
        sj->fitq_c256         = fhdr.c256;
        sj->fitq_has_in_signs = sj->fitq_in_signs ? 1u : 0u;
        sj->fuse_fitq         = 1u;
        sj->clean_act_u8      = (uint8_t)clean_act_u8;
    }
#ifdef __hexagon__
    sj->h_is_f16       = (ctx->worker_dq != NULL) ? 1u : 0u;
#endif
    sj->eps            = eps;
    sj->np1            = np1;

    q4_tensor_load_f32(w_a,    sj->ssm_a,  32u);
    q4_tensor_load_f32(w_dt,   sj->ssm_dt, 32u);
    q4_tensor_load_f32(w_norm, sj->ssm_nw, 128u);
    for (uint32_t vh = 0u; vh < 32u; vh++) {
        if (!a_neg) sj->ssm_a[vh] = -expf(sj->ssm_a[vh]);
    }
    float *cw_alloc = NULL;
    sj->cw = (w_conv->qtype == Q4_QT_F32) ? (const float *)w_conv->data : NULL;
    if (!sj->cw) {
        cw_alloc = (float *)malloc(4u * Q4_GDN_QKV_DIM * sizeof(float));
        if (!cw_alloc) return Q4_ERR_INTERNAL;
        q4_tensor_load_f32(w_conv, cw_alloc, 4u * Q4_GDN_QKV_DIM);
        sj->cw = cw_alloc;
    }

    const uint64_t c0 = q4_read_pcycles();
    gdn_barrier_init(&sj->pp.bar);
    q4_pool_dispatch(ctx->sess, dn_wy_pp_stream_worker, sj);
#ifdef __hexagon__
    (void)q4_session_hmx_wait(ctx->sess);
#endif
    free(cw_alloc);
    if (prof) prof->gdn_rec_pcycles += q4_read_pcycles() - c0;
    if (sj->pp.hmx_err != Q4_OK) return sj->pp.hmx_err;
    if (ctx->state->gdn_state_dtype == 0u) {
        if (s_out_f16) {
            if (sj->pp.s_f16_overflow != 0u) {
                /* Fail-closed: copy exact FP32 s_state[0..31] from VTCM -> DDR and stay FP32! */
                for (uint32_t vh = 0u; vh < 32u; ++vh) {
                    const void *v_src = sj->pp.vtcm_base + sj->pp.L.off_s_state + (size_t)vh * sj->pp.L.state_f32_sz;
                    void       *d_dst = layer_s_ptr + (size_t)vh * (128u * 128u * sizeof(float));
#ifdef __hexagon__
                    q4_hvx_copy_64k_v81(d_dst, v_src);
#else
                    memcpy(d_dst, v_src, 128u * 128u * sizeof(float));
#endif
                }
                ctx->gdn_s_f16_packed &= ~gbit;
                ctx->gdn_s_f16_banned |=  gbit;
            } else {
                ctx->gdn_s_f16_packed |=  gbit;
            }
        } else {
            ctx->gdn_s_f16_packed &= ~gbit;
        }
    }
    if (sj->fuse_u8) {
        ctx->tp_gdn_u8.o_gated_base = o_gated_out;
        ctx->tp_gdn_u8.layer_id     = layer_id;
        ctx->tp_gdn_u8.s_tok        = batch_k;
        ctx->tp_gdn_u8.k_cols       = 4096u;
        ctx->tp_gdn_u8.k_acc        = 2048u;
        ctx->tp_gdn_u8.fwht_flags   = sj->wout_fwht_flags;
        ctx->tp_gdn_u8.fwht_seed    = sj->wout_fwht_seed;
        ctx->tp_gdn_u8.fwht_blk     = sj->wout_fwht_blk;
        ctx->tp_gdn_u8.act_cleaned  = sj->clean_act_u8;
        ctx->tp_gdn_u8.is_fitq      = 0u;
        ctx->tp_gdn_u8.valid        = 1u;
    } else if (sj->fuse_fitq) {
        float max_l2 = 0.0f;
        const uint32_t nw_r = (nw > 0u && nw <= 16u) ? nw : 16u;
        for (uint32_t w = 0u; w < nw_r; ++w) {
            if (sj->w_max_l2_a[w] > max_l2) max_l2 = sj->w_max_l2_a[w];
        }
        ctx->tp_gdn_u8.o_gated_base      = o_gated_out;
        ctx->tp_gdn_u8.fitq_in_signs     = sj->fitq_in_signs;
        ctx->tp_gdn_u8.fitq_max_norm_a   = sqrtf(max_l2);
        ctx->tp_gdn_u8.layer_id          = layer_id;
        ctx->tp_gdn_u8.s_tok             = batch_k;
        ctx->tp_gdn_u8.k_cols            = 4096u;
        ctx->tp_gdn_u8.k_acc             = 4096u;
        ctx->tp_gdn_u8.fitq_rot_in       = sj->fitq_rot_in;
        ctx->tp_gdn_u8.fitq_c256         = sj->fitq_c256;
        ctx->tp_gdn_u8.fitq_has_in_signs = sj->fitq_has_in_signs;
        ctx->tp_gdn_u8.act_cleaned       = sj->clean_act_u8;
        ctx->tp_gdn_u8.is_fitq           = 1u;
        ctx->tp_gdn_u8.valid             = 1u;
    } else {
        ctx->tp_gdn_u8.valid             = 0u;
    }
#ifdef __hexagon__
    ctx->gdn_s_l2_dirty |= gbit;
#endif
    return Q4_OK;
}

/* Live-silicon / host-ref A/B benchmark & parity gate (kernel_id=12):
 *   mode == 0: times ONLY warmed 8T HVX bt32 WY baseline (pcycles + usec);
 *   mode != 0: times ONLY warmed 2-Group Ping-Pong HMX FP16 GDN + checks cos >= 0.9999! */
int q4_deltanet_hmx_pp_bench(q4_dsp_session_t *sess, uint32_t batch_k,
                             uint32_t mode, uint64_t *pcycles_out,
                             uint64_t *usec_out, float *cos_out) {
    if (batch_k < 16u || batch_k > 128u) batch_k = 64u;
    const size_t s_floats = 32u * 128u * 128u;
    const size_t h_floats = (size_t)batch_k * 8192u;
    const size_t o_floats = (size_t)batch_k * 4096u;
    const size_t g_floats = (size_t)batch_k * 32u;

#ifdef __hexagon__
    float *s0 = (float *)memalign(128u, s_floats * sizeof(float));
    float *s1 = (float *)memalign(128u, s_floats * sizeof(float));
    float *hn = (float *)memalign(128u, h_floats * sizeof(float));
    float *o0 = (float *)memalign(128u, o_floats * sizeof(float));
    float *o1 = (float *)memalign(128u, o_floats * sizeof(float));
    float *gl = (float *)memalign(128u, g_floats * sizeof(float));
    float *ge = (float *)memalign(128u, g_floats * sizeof(float));
    float *bv = (float *)memalign(128u, g_floats * sizeof(float));
#else
    float *s0 = (float *)malloc(s_floats * sizeof(float));
    float *s1 = (float *)malloc(s_floats * sizeof(float));
    float *hn = (float *)malloc(h_floats * sizeof(float));
    float *o0 = (float *)malloc(o_floats * sizeof(float));
    float *o1 = (float *)malloc(o_floats * sizeof(float));
    float *gl = (float *)malloc(g_floats * sizeof(float));
    float *ge = (float *)malloc(g_floats * sizeof(float));
    float *bv = (float *)malloc(g_floats * sizeof(float));
#endif
    q4_engine_ctx_t *ctx = (q4_engine_ctx_t *)calloc(1u, sizeof(q4_engine_ctx_t));
    q4_state_desc_t  st;
    memset(&st, 0, sizeof(st));
    if (!s0 || !s1 || !hn || !o0 || !o1 || !gl || !ge || !bv || !ctx) {
        free(s0); free(s1); free(hn); free(o0); free(o1); free(gl); free(ge); free(bv); free(ctx);
        return Q4_ERR_INTERNAL;
    }

    uint32_t sd = 0x110B6D4Eu;
    for (size_t i = 0u; i < s_floats; i++) {
        sd = sd * 1664525u + 1013904223u;
        s0[i] = ((float)(int16_t)(sd >> 16)) * (1.0f / 65536.0f);
    }
    for (uint32_t t = 0u; t < batch_k; t++) {
        float *ht = hn + (size_t)t * 8192u;
        for (uint32_t i = 0u; i < 8192u; i++) {
            sd = sd * 1664525u + 1013904223u;
            ht[i] = ((float)(int16_t)(sd >> 16)) * (1.0f / 16384.0f);
        }
        for (uint32_t qh = 0u; qh < 32u; qh++) {
            float *hp = ht + (size_t)qh * 128u;
            float ss = 1e-6f;
            for (uint32_t d = 0u; d < 128u; d++) ss += hp[d] * hp[d];
            float inv = 1.0f / sqrtf(ss);
            for (uint32_t d = 0u; d < 128u; d++) hp[d] *= inv;
        }
        for (uint32_t vh = 0u; vh < 32u; vh++) {
            sd = sd * 1664525u + 1013904223u;
            float g = -0.02f - 0.15f * ((float)(sd >> 24) * (1.0f / 255.0f));
            gl[(size_t)t * 32u + vh] = g;
            ge[(size_t)t * 32u + vh] = expf(g);
            sd = sd * 1664525u + 1013904223u;
            bv[(size_t)t * 32u + vh] = 0.05f + 0.65f * ((float)(sd >> 24) * (1.0f / 255.0f));
        }
    }
    memcpy(s1, s0, s_floats * sizeof(float));

    st.gdn_s_vaddr     = (uint64_t)(uintptr_t)s0;
    st.gdn_state_dtype = 0u;
    ctx->sess          = sess;
    ctx->state         = &st;
    const uint32_t nw  = q4_session_n_workers(sess);

    const size_t scalar_b = (size_t)nw * Q4_DN_WY_SCALAR_FLOATS * sizeof(float);
    const size_t hvx_b    = (size_t)nw * Q4_DN_WY_HVX_FLOATS    * sizeof(float);
#ifdef __hexagon__
    ctx->buf_gdn_wy_scalar = (float *)memalign(128u, scalar_b + hvx_b);
#else
    ctx->buf_gdn_wy_scalar = (float *)malloc(scalar_b + hvx_b);
#endif
    ctx->buf_gdn_wy_scalar_bytes = ctx->buf_gdn_wy_scalar ? (scalar_b + hvx_b) : 0u;

    dn_rec_job_t rj;
    memset(&rj, 0, sizeof(rj));
    rj.ctx         = ctx;
    rj.gslot       = 0u;
    rj.batch_k     = batch_k;
    rj.h_norm      = hn;
    rj.gate_log    = gl;
    rj.g_exp       = ge;
    rj.beta        = bv;
    rj.o_out       = o0;
    rj.grouped     = 1;
    rj.nomut       = 0;
    rj.use_wy      = (ctx->buf_gdn_wy_scalar != NULL) ? 1 : 0;
    rj.use_ref     = 0;
    rj.wy_pool     = ctx->buf_gdn_wy_scalar;
    rj.wy_hvx_pool = ctx->buf_gdn_wy_scalar ? (ctx->buf_gdn_wy_scalar + (size_t)nw * Q4_DN_WY_SCALAR_FLOATS) : NULL;
#ifdef __hexagon__
    {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(sess);
        const size_t need_s = (size_t)nw * 2u * 128u * 128u * sizeof(float);
        if (vtcm && vtcm->gdn.s_tile && vtcm->gdn.s_tile_bytes >= need_s) {
            rj.s_vtcm_pool = (float *)vtcm->gdn.s_tile;
        }
        if (vtcm && vtcm->gdn.wy_scratch && vtcm->gdn.wy_bytes >= hvx_b) {
            rj.wy_hvx_pool = (float *)vtcm->gdn.wy_scratch;
        }
    }
#endif
    /* Warmup ref once, then reset s0 and time ONLY the single baseline pass! */
    q4_pool_dispatch(sess, dn_rec_worker, &rj);
    memcpy(s0, s1, s_floats * sizeof(float));
    uint64_t u0_ref = dn_read_time_us();
    uint64_t c0_ref = q4_read_pcycles();
    q4_pool_dispatch(sess, dn_rec_worker, &rj);
    uint64_t cyc_hvx  = q4_read_pcycles() - c0_ref;
    uint64_t usec_hvx = dn_read_time_us() - u0_ref;

    int rc = Q4_OK;
    if (mode == 0u) {
        if (pcycles_out) *pcycles_out = cyc_hvx;
        if (usec_out)    *usec_out    = usec_hvx;
        if (cos_out)     *cos_out     = 1.0f;
    } else {
        /* Warmup persistent spad + Thread 9 HMX lock, then reset s1 and time ONLY the single HMX PP pass! */
        rc = q4_deltanet_hmx_pp_run(ctx, s1, hn, gl, bv, o1, batch_k, 1, 0, 1u, 0, NULL, NULL);
        if (rc == Q4_OK) {
            uint32_t sd2 = 0x110B6D4Eu;
            for (size_t i = 0u; i < s_floats; i++) {
                sd2 = sd2 * 1664525u + 1013904223u;
                s1[i] = ((float)(int16_t)(sd2 >> 16)) * (1.0f / 65536.0f);
            }
            uint64_t u0_hmx = dn_read_time_us();
            uint64_t c0_hmx = q4_read_pcycles();
            rc = q4_deltanet_hmx_pp_run(ctx, s1, hn, gl, bv, o1, batch_k, 1, 0, 1u, 0, NULL, NULL);
            uint64_t cyc_hmx  = q4_read_pcycles() - c0_hmx;
            uint64_t usec_hmx = dn_read_time_us() - u0_hmx;
            if (pcycles_out) *pcycles_out = cyc_hmx;
            if (usec_out)    *usec_out    = usec_hmx;

            double d_o = 0.0, na_o = 0.0, nb_o = 0.0;
            for (size_t i = 0u; i < o_floats; i++) {
                d_o  += (double)o0[i] * (double)o1[i];
                na_o += (double)o0[i] * (double)o0[i];
                nb_o += (double)o1[i] * (double)o1[i];
            }
            double d_s = 0.0, na_s = 0.0, nb_s = 0.0;
            for (size_t i = 0u; i < s_floats; i++) {
                d_s  += (double)s0[i] * (double)s1[i];
                na_s += (double)s0[i] * (double)s0[i];
                nb_s += (double)s1[i] * (double)s1[i];
            }
            double cos_o = d_o / (sqrt(na_o * nb_o) + 1e-18);
            double cos_s = d_s / (sqrt(na_s * nb_s) + 1e-18);
            float min_cos = (float)((cos_o < cos_s) ? cos_o : cos_s);
            if (cos_out) *cos_out = min_cos;
            if (rc == Q4_OK && min_cos < 0.9999f) rc = Q4_ERR_INTERNAL;
        }
    }

    free(ctx->buf_gdn_wy_scalar);
    free(ctx->buf_gdn_wy_hmx);
    free(ctx);
    free(s0); free(s1); free(hn); free(o0); free(o1); free(gl); free(ge); free(bv);
    return rc;
}
/* G3: Fused single-dispatch WS w_beta + w_alp F16/BF16 projection (1x x_attn read, 4-row vmpy.hf!). */
int q4_deltanet_proj_ba_ws_f16(q4_engine_ctx_t *ctx,
                               const q4_tensor_view_t *w_beta,
                               const q4_tensor_view_t *w_alp,
                               const float *x_in, uint32_t s_tok,
                               uint32_t step_flags,
                               float *ba_out, uint32_t out_stride) {
#ifdef __hexagon__
    if (!ctx || !w_beta || !w_alp || !w_beta->data || !w_alp->data || !x_in || !ba_out || s_tok == 0u) {
        return 0;
    }
    if ((step_flags & Q4_STEP_FLAG_REF_C_KERNELS) || out_stride < 64u) return 0;
    if ((w_beta->qtype != Q4_QT_F16 && w_beta->qtype != Q4_QT_BF16) ||
        (w_alp->qtype  != Q4_QT_F16 && w_alp->qtype  != Q4_QT_BF16) ||
        w_beta->layout_mode != Q4_LAYOUT_ROW_MAJOR ||
        w_alp->layout_mode  != Q4_LAYOUT_ROW_MAJOR ||
        w_beta->fwht_block_size != 0u || w_alp->fwht_block_size != 0u ||
        w_beta->k_cols != 2048u || w_alp->k_cols != 2048u ||
        w_beta->n_rows < 32u || w_alp->n_rows < 32u ||
        (((uintptr_t)w_beta->data | (uintptr_t)w_alp->data | (uintptr_t)x_in) & 127u) != 0u) {
        return 0;
    }
    dn_ba_ws_f16_job_t bj;
    bj.wb         = (const uint16_t *)w_beta->data;
    bj.wa         = (const uint16_t *)w_alp->data;
    bj.x_in       = x_in;
    bj.ba_out     = ba_out;
    bj.s_tok      = s_tok;
    bj.out_stride = out_stride;
    bj.qt_b       = w_beta->qtype;
    bj.qt_a       = w_alp->qtype;
    bj.inv_sh_b   = (w_beta->scale_exp_bias == 0) ? 1.0f : ldexpf(1.0f, -(int)w_beta->scale_exp_bias);
    bj.inv_sh_a   = (w_alp->scale_exp_bias  == 0) ? 1.0f : ldexpf(1.0f, -(int)w_alp->scale_exp_bias);
    if (s_tok > 1u && q4_session_n_workers(ctx->sess) > 1u) {
        q4_pool_dispatch(ctx->sess, dn_ba_ws_f16_worker, &bj);
    } else {
        dn_ba_ws_f16_worker(&bj, 0u, 1u);
    }
    return 1;
#else
    (void)ctx; (void)w_beta; (void)w_alp; (void)x_in; (void)s_tok;
    (void)step_flags; (void)ba_out; (void)out_stride;
    return 0;
#endif
}

/* =========================================================================
 * Gated DeltaNet Layer Forward
 * ========================================================================= */

static int q4_deltanet_layer_impl(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                  const float *x_in,
                                  const float *pre_qkv, const float *pre_aux_4160,
                                  uint32_t batch_k, uint32_t step_flags,
                                  const q4_treewy_topo_t *ext_topo,
                                  float *y_out, float *o_gated_out, q4_prof_t *prof) {
    if (!ctx || !ctx->state || layer_id >= Q4_TRUNK_LAYERS ||
        batch_k == 0u || batch_k > ctx->max_batch_k) {
        return Q4_ERR_INVALID_ARG;
    }
    if (pre_qkv != NULL) {
        if (!pre_aux_4160 || !o_gated_out) {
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
    if (nomut && !loop_ro && ctx->shadow.active && batch_k > ctx->shadow.max_k) {
        return Q4_ERR_INVALID_ARG;
    }
    const int eff_nomut = (nomut || loop_ro) ? 1 : 0;
    const float eps   = ctx->rm_hdr ? ctx->rm_hdr->rms_norm_eps : 1e-6f;
    const int a_neg   = (!ctx->rm_hdr || (ctx->rm_hdr->flags & Q4_MODEL_FLAG_SSM_A_NEGATED)) ? 1 : 0;
    const int grouped = (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_GDN_PAIR_GROUPED)) ? 1 : 0;

    /* 1. Input projections (or Wave-13C/G2 zero-copy direct pre_qkv/pre_aux_4160 read:
     * pre_qkv is dead after conv1d+chist, long before Step 6 writes o_gated_out -> 0 aliasing!) */
    uint64_t c0 = q4_read_pcycles();
    float *qkv = ctx->buf_tmp_a; /* [K, 8192] */
    float *z   = ctx->buf_tmp_c; /* [K, 4096] */
    const float *qkv_rd   = pre_qkv ? pre_qkv : qkv;
    const float *z_rd     = pre_qkv ? pre_aux_4160 : z;
    const uint32_t z_str  = pre_qkv ? 4160u : 4096u;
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
    /* Arm 21b (§3.1) + Wave 3C-2 (D1a) + V8 TreeWY:
     * Build TreeWY K=2..16 topology for non-mutating speculative verify (external K<=16 tree,
     * ctx->tree K<=8 tree, or linear chain K=2..16). TreeWY eliminates fork_slot[0..1]
     * (saving 1.0 MiB VTCM!) and performs 1R/0W of S_0 with fail-closed sequential fallback. */
    const int tree_early = (ext_topo == NULL && ctx->tree.active && eff_nomut && !loop_ro &&
                            batch_k == (uint32_t)ctx->tree.k && batch_k <= 8u) ? 1 : 0;
    q4_treewy_topo_t tw_topo_local;
    memset(&tw_topo_local, 0, sizeof(tw_topo_local));
    int has_tw_topo = 0;
    int has_branch_conv_anc = 0;
    int8_t tree_anc3[Q4_TREEWY_MAX_K][3];
#ifdef __hexagon__
    const int allow_implicit_treewy = (!use_ref) ? 1 : 0;
#else
    /* On host-ref (#ifndef __hexagon__), legacy test_golden_host.c asserts strict 0-ULP
     * memcmp equality against M=1 serial when Q4_STEP_FLAG_USE_HMX is unset (matching
     * want_wy_early below). Explicit q4_deltanet_layer_verify_treewy() (ext_topo != NULL),
     * q4_deltanet_treewy_verify_heads_f32(), and HMX-flagged host calls always dispatch TreeWY. */
    const int allow_implicit_treewy = (!use_ref && (step_flags & Q4_STEP_FLAG_USE_HMX)) ? 1 : 0;
#endif
    if (ext_topo != NULL) {
        if (!eff_nomut || loop_ro || batch_k != (uint32_t)ext_topo->k ||
            batch_k < 2u || batch_k > Q4_TREEWY_MAX_K ||
            dn_treewy_build_topo_safe(ext_topo->parent, batch_k, &tw_topo_local) != Q4_TREEWY_OK) {
            if (gb_owned) free(gb_alloc);
            return Q4_ERR_INVALID_ARG;
        }
        has_tw_topo = 1;
        has_branch_conv_anc = 1;
        for (uint32_t t = 0u; t < batch_k; ++t) {
            uint8_t cur_a = tw_topo_local.parent[t];
            int8_t hlag = -1;
            for (uint32_t d = 0u; d < 3u; ++d) {
                if (cur_a != Q4_TREEWY_NO_PARENT) {
                    tree_anc3[t][d] = (int8_t)cur_a;
                    cur_a = tw_topo_local.parent[cur_a];
                } else {
                    tree_anc3[t][d] = hlag--;
                }
            }
        }
    } else if (tree_early) {
        has_branch_conv_anc = 1;
        for (uint32_t t = 0u; t < batch_k; ++t) {
            tree_anc3[t][0] = ctx->tree.anc[t][0];
            tree_anc3[t][1] = ctx->tree.anc[t][1];
            tree_anc3[t][2] = ctx->tree.anc[t][2];
        }
        if (allow_implicit_treewy && batch_k >= 2u && dn_treewy_is_linked() &&
            dn_treewy_build_topo_safe(ctx->tree.parent, batch_k, &tw_topo_local) == Q4_TREEWY_OK) {
            has_tw_topo = 1;
        }
    } else if (allow_implicit_treewy && eff_nomut && !loop_ro &&
               batch_k >= 2u && batch_k <= Q4_TREEWY_MAX_K && dn_treewy_is_linked()) {
        if (dn_treewy_build_linear_safe(batch_k, &tw_topo_local) == Q4_TREEWY_OK) {
            has_tw_topo = 1;
        }
    }
    const int use_treewy_early = (!use_ref && has_tw_topo && eff_nomut && !loop_ro &&
                                  batch_k >= 2u && batch_k <= Q4_TREEWY_MAX_K) ? 1 : 0;
    const int want_wy_early = (!use_ref && !use_treewy_early && !ext_topo &&
                               (step_flags & Q4_STEP_FLAG_USE_HMX) && batch_k >= 16u) ? 1 : 0;
    const uint32_t gbit_early = (gslot < 32u) ? (1u << gslot) : 0u;
    if (!loop_ro && (use_ref || ctx->dbg.on_tensor || ctx->dbg.buf) &&
        (ctx->gdn_s_f16_packed & gbit_early)) {
        q4_deltanet_materialize_s_f32(ctx, gbit_early);
    }
    const int in_f16_early = (!loop_ro && (ctx->state->gdn_state_dtype == 1u ||
                                           ((ctx->gdn_s_f16_packed & gbit_early) != 0u))) ? 1 : 0;
    /* Wave 3E (W3E-3): Keep D1a transparent FP16 GDN state OFF when dtype==0u (pure FP32)! */
    const int out_f16_early = (!loop_ro && !eff_nomut && ctx->state->gdn_state_dtype == 1u) ? 1 : 0;
    const size_t layer_stride_b = (ctx->state->gdn_state_dtype == 1u)
                                ? ((size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(uint16_t))
                                : ((size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(float));
    const size_t active_in_s_b  = in_f16_early
                                ? ((size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(uint16_t))
                                : ((size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(float));
    uint8_t *layer_s_ptr = loop_ro
                         ? (uint8_t *)ctx->loop_core_s_override
                         : ((uint8_t *)(uintptr_t)ctx->state->gdn_s_vaddr + (size_t)gslot * layer_stride_b);
    int s_wave0_primed = 0;

    if (pre_qkv) {
        /* G2: Extract ONLY ba[K, 64] (32 KiB vs 8.89 GB pre_qkv+z copy eliminated!). */
        for (uint32_t t = 0u; t < batch_k; t++) {
            memcpy(ba_buf + (size_t)t * 64u,
                   pre_aux_4160 + (size_t)t * 4160u + 4096u,
                   64u * sizeof(float));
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
            /* Kick S-wave-0 uDMA NOW (dn_ba_f16_worker uses 0 uDMA!). */
            if (!want_wy_early && !ctx->dma_busy_moe && (loop_ro || ctx->state->gdn_state_dtype <= 1u)) {
                q4_vtcm_arena_t *vtcm_e = q4_session_vtcm(ctx->sess);
                q4_dma_ctx_t    *dma_e  = q4_session_dma(ctx->sess);
                const uint32_t f32_wb_e = Q4_DN_WAVE_HEADS * 128u * 128u * 4u;
                const uint32_t in_wb_e  = Q4_DN_WAVE_HEADS * 128u * 128u * (in_f16_early ? 2u : 4u);
                const uint32_t out_wb_e = Q4_DN_WAVE_HEADS * 128u * 128u * ((!eff_nomut && out_f16_early) ? 2u : 4u);
                const uint32_t need_b_e = use_treewy_early
                                        ? (in_f16_early ? (2u * in_wb_e + f32_wb_e) : (2u * f32_wb_e))
                                        : (tree_early
                                           ? (in_f16_early ? (2u * in_wb_e + 3u * f32_wb_e) : (4u * f32_wb_e))
                                           : ((!in_f16_early && !eff_nomut && out_f16_early)
                                              ? (2u * in_wb_e + 2u * out_wb_e)
                                              : (in_f16_early ? (3u * in_wb_e + f32_wb_e) : (3u * f32_wb_e))));
                const uintptr_t s_align_mask = (in_f16_early || out_f16_early) ? 127u : 63u;
                if (vtcm_e && dma_e && dma_e->udma_enabled && vtcm_e->gdn.s_tile &&
                    vtcm_e->gdn.s_tile_bytes >= need_b_e &&
                    ((uintptr_t)vtcm_e->gdn.s_tile & 127u) == 0u &&
                    ((uintptr_t)layer_s_ptr & s_align_mask) == 0u) {
                    if (!loop_ro && (ctx->gdn_s_l2_dirty & gbit_early)) {
                        q4_dcache_flush_inv(layer_s_ptr, active_in_s_b);
                        ctx->gdn_s_l2_dirty &= ~gbit_early;
                    }
                    if (q4_dma_copy_async_1d(dma_e, 0u, vtcm_e->gdn.s_tile, layer_s_ptr, in_wb_e, 1) == Q4_OK) {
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

    /* 2. Decay gate & step size (rows [0:32] beta, rows [32:64] alpha!)
     * Store 128B-aligned ssm_a/ssm_dt in dead ctx->buf_hc_u (0 stack vector spills on HVX!). */
    float ssm_a_stk[32], ssm_dt_stk[32];
    const int has_hcu_a = (ctx->buf_hc_u != NULL && ((uintptr_t)ctx->buf_hc_u & 127u) == 0u);
    float *ssm_a_v  = has_hcu_a ? (ctx->buf_hc_u +  0u) : ssm_a_stk;
    float *ssm_dt_v = has_hcu_a ? (ctx->buf_hc_u + 32u) : ssm_dt_stk;
    q4_tensor_load_f32(w_a,  ssm_a_v,  32u);
    q4_tensor_load_f32(w_dt, ssm_dt_v, 32u);
    int all_a_nonpos = 1;
    for (uint32_t vh = 0u; vh < 32u; vh++) {
        if (!a_neg) ssm_a_v[vh] = -expf(ssm_a_v[vh]);
        if (!(ssm_a_v[vh] <= 0.0f)) all_a_nonpos = 0;
    }
    (void)all_a_nonpos;
    for (uint32_t t = 0u; t < batch_k; t++) {
        const float *bt = ba_buf + (size_t)t * 64u;
        const float *at = bt + 32u;
        float *gl_dst   = gate_log + (size_t)t * 32u;
        float *ge_dst   = g_exp    + (size_t)t * 32u;
        float *b_dst    = beta_v   + (size_t)t * 32u;
#ifdef __hexagon__
        if (!use_ref && all_a_nonpos && has_hcu_a &&
            (((uintptr_t)at | (uintptr_t)gl_dst | (uintptr_t)ge_dst) & 127u) == 0u) {
            dn_hvx_gate_log_exp_vec32(gl_dst, ge_dst, at, ctx->buf_hc_u + 32u, ctx->buf_hc_u);
        } else
#endif
        for (uint32_t vh = 0u; vh < 32u; vh++) {
            float gl = ssm_a_v[vh] * dn_softplus(at[vh] + ssm_dt_v[vh]);
            gl_dst[vh] = gl;
            ge_dst[vh] = expf(gl);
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
        (loop_ro || ctx->state->gdn_state_dtype <= 1u)) {
        q4_vtcm_arena_t *vtcm_e = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma_e  = q4_session_dma(ctx->sess);
        const uint32_t f32_wb_e = Q4_DN_WAVE_HEADS * 128u * 128u * 4u;
        const uint32_t in_wb_e  = Q4_DN_WAVE_HEADS * 128u * 128u * (in_f16_early ? 2u : 4u);
        const uint32_t out_wb_e = Q4_DN_WAVE_HEADS * 128u * 128u * ((!eff_nomut && out_f16_early) ? 2u : 4u);
        const uint32_t need_b_e = use_treewy_early
                                ? (in_f16_early ? (2u * in_wb_e + f32_wb_e) : (2u * f32_wb_e))
                                : (tree_early
                                   ? (in_f16_early ? (2u * in_wb_e + 3u * f32_wb_e) : (4u * f32_wb_e))
                                   : ((!in_f16_early && !eff_nomut && out_f16_early)
                                      ? (2u * in_wb_e + 2u * out_wb_e)
                                      : (in_f16_early ? (3u * in_wb_e + f32_wb_e) : (3u * f32_wb_e))));
        const uintptr_t s_align_mask = (in_f16_early || out_f16_early) ? 127u : 63u;
        if (vtcm_e && dma_e && dma_e->udma_enabled && vtcm_e->gdn.s_tile &&
            vtcm_e->gdn.s_tile_bytes >= need_b_e &&
            ((uintptr_t)vtcm_e->gdn.s_tile & 127u) == 0u &&
            ((uintptr_t)layer_s_ptr & s_align_mask) == 0u) {
            if (!loop_ro && (ctx->gdn_s_l2_dirty & gbit_early)) {
                q4_dcache_flush_inv(layer_s_ptr, active_in_s_b);
                ctx->gdn_s_l2_dirty &= ~gbit_early;
            }
            if (q4_dma_copy_async_1d(dma_e, 0u, vtcm_e->gdn.s_tile, layer_s_ptr, in_wb_e, 1) == Q4_OK) {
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
    const int tree_active = tree_early;
    int did_fused_l2 = 0;
    int shadow_fused = 0;
#ifdef __hexagon__
    if (!use_ref && cw && q4_session_n_workers(ctx->sess) > 1u) {
        const uint32_t cnw = q4_session_n_workers(ctx->sess);
        const uint32_t cpw = (((8192u + cnw - 1u) / cnw) + 127u) & ~127u;
        const int can_l2 = ((cpw & 127u) == 0u) ? 1 : 0;
        const int want_fuse_shadow = (nomut && !loop_ro && ctx->shadow.gdn_qkv &&
                                      ctx->shadow.gdn_kv_norm && ctx->shadow.gdn_gb &&
                                      batch_k <= ctx->shadow.max_k && can_l2) ? 1 : 0;
        float *sh_qkv_base = want_fuse_shadow
                           ? (ctx->shadow.gdn_qkv + (size_t)gslot * ctx->shadow.max_k * 8192u) : NULL;
        float *sh_kv_base  = want_fuse_shadow
                           ? (ctx->shadow.gdn_kv_norm + (size_t)gslot * ctx->shadow.max_k * 6144u) : NULL;

        /* G2: Skip VTCM conv staging on pre_qkv (kills 1.92 GB dcache_clean + 7,680 8-tok dispatches!)
         * and on tree_active (parallel 8T dn_conv_worker handles exact ancestor lags directly!). */
        q4_vtcm_arena_t *vtcm_c = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma_c  = q4_session_dma(ctx->sess);
        const uint32_t cw_bytes = 4u * Q4_GDN_QKV_DIM * (uint32_t)sizeof(float); /* 128 KiB */
        const uint32_t ch_bytes = 3u * Q4_GDN_QKV_DIM * (uint32_t)sizeof(float); /*  96 KiB */
        const int use_vtcm_conv = (!has_branch_conv_anc && !pre_qkv && !s_wave0_primed && !ctx->dma_busy_moe &&
                                   batch_k >= 8u && can_l2 &&
                                   vtcm_c && dma_c && dma_c->udma_enabled &&
                                   vtcm_c->gdn.act_scratch &&
                                   vtcm_c->gdn.act_bytes >= 832u * 1024u &&
                                   vtcm_c->gdn.conv_hist &&
                                   ((((uintptr_t)cw | (uintptr_t)chist | (uintptr_t)qkv_rd) & 63u) == 0u) &&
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
            q4_dcache_clean(qkv_rd, (size_t)batch_k * tok_bytes);
            if (cw_alloc) q4_dcache_clean(cw, cw_bytes);

            uint32_t n0 = (batch_k < 8u) ? batch_k : 8u;
            int dma_ok = (q4_dma_copy_async_1d(dma_c, 0u, vtcm_cw, cw, cw_bytes, 1) == Q4_OK);
            if (dma_ok) {
                (void)q4_dma_wait_all(dma_c);
                dma_ok = (q4_dma_copy_async_1d(dma_c, 0u, vtcm_chist, chist, ch_bytes, 1) == Q4_OK);
            }
            if (dma_ok) {
                (void)q4_dma_wait_all(dma_c);
                dma_ok = (q4_dma_copy_async_1d(dma_c, 0u, vtcm_qbuf[0], qkv_rd, n0 * tok_bytes, 1) == Q4_OK);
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
                        const float *src_nxt   = qkv_rd + (size_t)(nxt_ts - 3u) * Q4_GDN_QKV_DIM;
                        const uint32_t nbytes  = (3u + nxt_cnt) * tok_bytes;
                        (void)q4_dma_copy_async_1d(dma_c, nxt, vtcm_qbuf[nxt], src_nxt, nbytes, 1);
                    }

                    const float *strip_ch  = (ts == 0u) ? vtcm_chist : vtcm_qbuf[cur];
                    const float *strip_qkv = (ts == 0u) ? vtcm_qbuf[cur] : (vtcm_qbuf[cur] + 3u * Q4_GDN_QKV_DIM);
                    dn_conv_job_t cj = {
                        strip_ch, strip_qkv, vtcm_cw,
                        h + (size_t)ts * Q4_GDN_QKV_DIM, cnt, eps, 1, NULL,
                        sh_qkv_base ? (sh_qkv_base + (size_t)ts * 8192u) : NULL,
                        sh_kv_base  ? (sh_kv_base  + (size_t)ts * 6144u) : NULL
                    };
                    q4_pool_dispatch(ctx->sess, dn_conv_worker, &cj);
                }
                ran_vtcm_conv = 1;
                did_fused_l2  = 1;
                shadow_fused  = want_fuse_shadow;
            }
        }
        if (!ran_vtcm_conv) {
            dn_conv_job_t cj = { chist, qkv_rd, cw, h, batch_k, eps, can_l2,
                                 has_branch_conv_anc ? (const int8_t (*)[3])tree_anc3 : NULL,
                                 sh_qkv_base, sh_kv_base };
            q4_pool_dispatch(ctx->sess, dn_conv_worker, &cj);
            did_fused_l2 = can_l2;
            shadow_fused = want_fuse_shadow;
        }
    } else
#endif
    {
        for (uint32_t t = 0u; t < batch_k; t++) {
            const float *t0, *t1, *t2;
            const float *t3 = qkv_rd + (size_t)t * 8192u;
            if (has_branch_conv_anc) {
                const int8_t a2 = tree_anc3[t][2];
                const int8_t a1 = tree_anc3[t][1];
                const int8_t a0 = tree_anc3[t][0];
                t0 = (a2 >= 0) ? (qkv_rd + (size_t)a2 * 8192u) : (chist + (size_t)(3 + a2) * 8192u);
                t1 = (a1 >= 0) ? (qkv_rd + (size_t)a1 * 8192u) : (chist + (size_t)(3 + a1) * 8192u);
                t2 = (a0 >= 0) ? (qkv_rd + (size_t)a0 * 8192u) : (chist + (size_t)(3 + a0) * 8192u);
            } else {
                t0 = (t >= 3u) ? (qkv_rd + (size_t)(t - 3u) * 8192u) : (chist + (size_t)t * 8192u);
                t1 = (t >= 2u) ? (qkv_rd + (size_t)(t - 2u) * 8192u) : (chist + (size_t)(t + 1u) * 8192u);
                t2 = (t >= 1u) ? (qkv_rd + (size_t)(t - 1u) * 8192u) : (chist + (size_t)(t + 2u) * 8192u);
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
    if (nomut && !loop_ro && ctx->shadow.gdn_qkv &&
        ctx->shadow.gdn_kv_norm && ctx->shadow.gdn_gb &&
        batch_k <= ctx->shadow.max_k) {
        size_t gb_off  = (size_t)gslot * ctx->shadow.max_k * 64u;
        if (!shadow_fused) {
            size_t qkv_off = (size_t)gslot * ctx->shadow.max_k * 8192u;
            size_t kv_off  = (size_t)gslot * ctx->shadow.max_k * 6144u;
            memcpy(ctx->shadow.gdn_qkv + qkv_off, qkv_rd, (size_t)batch_k * 8192u * sizeof(float));
            for (uint32_t t = 0u; t < batch_k; t++) {
                memcpy(ctx->shadow.gdn_kv_norm + kv_off + (size_t)t * 6144u,
                       h + (size_t)t * 8192u + 2048u, 6144u * sizeof(float));
            }
        }
        for (uint32_t t = 0u; t < batch_k; t++) {
            memcpy(ctx->shadow.gdn_gb + gb_off + (size_t)t * 64u,
                   g_exp + (size_t)t * 32u, 32u * sizeof(float));
            memcpy(ctx->shadow.gdn_gb + gb_off + (size_t)t * 64u + 32u,
                   beta_v + (size_t)t * 32u, 32u * sizeof(float));
        }
    } else if (!eff_nomut) {
        dn_commit_conv_hist(chist, qkv_rd, batch_k);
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

    /* Prepare persistent 128B-aligned L1D/L2-hot DDR TreeWY per-worker scratch pool
     * (reuses ctx->buf_gdn_wy_scalar -> 0 per-layer malloc/free, 0 scalar-VTCM stalls,
     * and eliminates 1.0 MiB fork_slot[0..1] VTCM!). */
    const uint32_t tw_stride = (uint32_t)dn_treewy_scratch_stride_bytes();
    uint32_t tw_slots = (nw > 0u) ? nw : 1u;
    uint8_t *tw_scratch_pool = NULL;
    if (use_treewy_early) {
        const size_t need_tw = (size_t)tw_slots * tw_stride;
        if (!ctx->buf_gdn_wy_scalar ||
            ctx->buf_gdn_wy_scalar_bytes < need_tw ||
            (((uintptr_t)ctx->buf_gdn_wy_scalar & 127u) != 0u)) {
            free(ctx->buf_gdn_wy_scalar);
            ctx->buf_gdn_wy_scalar = (float *)dn_alloc_aligned_128(need_tw);
            ctx->buf_gdn_wy_scalar_bytes = ctx->buf_gdn_wy_scalar ? need_tw : 0u;
        }
        if (ctx->buf_gdn_wy_scalar &&
            ctx->buf_gdn_wy_scalar_bytes >= need_tw &&
            (((uintptr_t)ctx->buf_gdn_wy_scalar & 127u) == 0u)) {
            tw_scratch_pool = (uint8_t *)ctx->buf_gdn_wy_scalar;
        }
    }
    const int use_treewy_now = (use_treewy_early && tw_scratch_pool != NULL) ? 1 : 0;

#ifdef __hexagon__
    if (!use_ref && !want_wy && (loop_ro || ctx->state->gdn_state_dtype <= 1u)) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        const uint32_t f32_wb = Q4_DN_WAVE_HEADS * 128u * 128u * 4u;
        const uint32_t in_hb  = in_f16_early ? (128u * 128u * 2u) : (128u * 128u * 4u);
        const uint32_t out_hb = (!eff_nomut && out_f16_early) ? (128u * 128u * 2u) : (128u * 128u * 4u);
        const uint32_t in_wb  = Q4_DN_WAVE_HEADS * in_hb;
        const uint32_t out_wb = Q4_DN_WAVE_HEADS * out_hb;
        const int is_migrate  = (!use_treewy_now && !tree_active && !in_f16_early && !eff_nomut && out_f16_early) ? 1 : 0;
        const uint32_t need_b = use_treewy_now
                              ? (in_f16_early ? (2u * in_wb + f32_wb) : (2u * f32_wb))
                              : (tree_active
                                 ? (in_f16_early ? (2u * in_wb + 3u * f32_wb) : (4u * f32_wb))
                                 : (is_migrate ? (2u * in_wb + 2u * out_wb)
                                               : (in_f16_early ? (3u * in_wb + f32_wb) : (3u * f32_wb))));
        const uintptr_t s_align_mask = (in_f16_early || out_f16_early) ? 127u : 63u;
        if (vtcm && dma && dma->udma_enabled && vtcm->gdn.s_tile &&
            vtcm->gdn.s_tile_bytes >= need_b &&
            ((uintptr_t)vtcm->gdn.s_tile & 127u) == 0u &&
            ((uintptr_t)layer_s_ptr & s_align_mask) == 0u &&
            (use_treewy_now || ext_topo == NULL)) {
            uint8_t *st_base = vtcm->gdn.s_tile;
            dn_wave_pipe_t wp;
            memset(&wp, 0, sizeof(wp));
            wp.dma = dma;
            if (use_treewy_now && in_f16_early) {
                wp.vslot_rd[0]       = st_base;
                wp.vslot_rd[1]       = st_base + in_wb;
                wp.vslot_rd[2]       = st_base;
                wp.s_f32_work        = st_base + 2u * in_wb;
                wp.use_treewy        = 1;
                wp.tw_topo           = &tw_topo_local;
                wp.tw_scratch_pool   = tw_scratch_pool;
                wp.tw_scratch_stride = tw_stride;
                wp.tw_scratch_slots  = tw_slots;
            } else if (use_treewy_now) {
                /* TreeWY saves 1.0 MiB VTCM: 0 fork_slot[0..1] buffers needed! */
                wp.vslot_rd[0]       = st_base;
                wp.vslot_rd[1]       = st_base + f32_wb;
                wp.vslot_rd[2]       = st_base;
                wp.use_treewy        = 1;
                wp.tw_topo           = &tw_topo_local;
                wp.tw_scratch_pool   = tw_scratch_pool;
                wp.tw_scratch_stride = tw_stride;
                wp.tw_scratch_slots  = tw_slots;
            } else if (tree_active && in_f16_early) {
                wp.vslot_rd[0]  = st_base;
                wp.vslot_rd[1]  = st_base + in_wb;
                wp.vslot_rd[2]  = st_base;
                wp.s_f32_work   = st_base + 2u * in_wb;
                wp.fork_slot[0] = wp.s_f32_work + f32_wb;
                wp.fork_slot[1] = wp.fork_slot[0] + f32_wb;
            } else if (tree_active) {
                wp.vslot_rd[0]  = st_base;
                wp.vslot_rd[1]  = st_base + f32_wb;
                wp.vslot_rd[2]  = st_base;
                wp.fork_slot[0] = st_base + 2u * f32_wb;
                wp.fork_slot[1] = st_base + 3u * f32_wb;
            } else if (is_migrate) {
                wp.vslot_rd[0]  = st_base;
                wp.vslot_rd[1]  = st_base + in_wb;
                wp.vslot_rd[2]  = st_base;
                wp.vslot_wr[0]  = st_base + 2u * in_wb;
                wp.vslot_wr[1]  = wp.vslot_wr[0] + out_wb;
                wp.vslot_wr[2]  = wp.vslot_wr[0];
            } else if (in_f16_early) {
                wp.vslot_rd[0]  = st_base;
                wp.vslot_rd[1]  = st_base + in_wb;
                wp.vslot_rd[2]  = st_base + 2u * in_wb;
                wp.vslot_wr[0]  = wp.vslot_rd[0];
                wp.vslot_wr[1]  = wp.vslot_rd[1];
                wp.vslot_wr[2]  = wp.vslot_rd[2];
                wp.s_f32_work   = st_base + 3u * in_wb;
            } else {
                wp.vslot_rd[0]  = st_base;
                wp.vslot_rd[1]  = st_base + f32_wb;
                wp.vslot_rd[2]  = st_base + 2u * f32_wb;
                wp.vslot_wr[0]  = wp.vslot_rd[0];
                wp.vslot_wr[1]  = wp.vslot_rd[1];
                wp.vslot_wr[2]  = wp.vslot_rd[2];
            }
            if (!s_wave0_primed) {
                if (!loop_ro && (ctx->gdn_s_l2_dirty & gbit)) {
                    q4_dcache_flush_inv(layer_s_ptr, active_in_s_b);
                    ctx->gdn_s_l2_dirty &= ~gbit;
                }
                (void)q4_dma_copy_async_1d(dma, 0u, wp.vslot_rd[0], layer_s_ptr, in_wb, 1);
            }
            wp.layer_s_ptr    = layer_s_ptr;
            wp.in_wave_bytes  = in_wb;
            wp.out_wave_bytes = out_wb;
            wp.in_head_bytes  = in_hb;
            wp.out_head_bytes = out_hb;
            wp.batch_k        = batch_k;
            wp.h_norm         = h;
            wp.g_exp          = g_exp;
            wp.beta           = beta_v;
            wp.o_out          = o_buf;
            wp.tree           = tree_active ? &ctx->tree : NULL;
            wp.grouped        = grouped;
            wp.nomut          = eff_nomut;
            wp.in_f16         = in_f16_early;
            wp.out_f16        = out_f16_early;
            wp.check_overflow = (!loop_ro && !eff_nomut && out_f16_early && ctx->state->gdn_state_dtype == 0u) ? 1 : 0;
            wp.defer_wb3      = (!eff_nomut && !ctx->dbg.on_tensor && !ctx->dbg.buf) ? 1 : 0;
            q4_pool_dispatch(ctx->sess, dn_rec_wave_pipe_worker, &wp);
            if (prof) prof->dma_wait_pcycles += wp.dma_wait_cyc;
            if (wp.wb3_inflight) {
                wb3_inflight = 1;
                dma_wb3      = dma;
            }
            if (wp.tw_err != Q4_OK) {
                if (wb3_inflight && dma_wb3) {
                    (void)q4_dma_wait_all(dma_wb3);
                    wb3_inflight = 0;
                }
                if (gb_owned) free(gb_alloc);
                return wp.tw_err;
            }
            if (!eff_nomut) {
                ctx->gdn_s_dma_written |= gbit;
                if (ctx->state->gdn_state_dtype == 0u) {
                    if (out_f16_early) {
                        ctx->gdn_s_f16_packed |= gbit;
                        if (wp.f16_overflow != 0u) {
                            if (wb3_inflight && dma_wb3) {
                                (void)q4_dma_wait_all(dma_wb3);
                                wb3_inflight = 0;
                            }
                            q4_deltanet_materialize_s_f32(ctx, gbit);
                            ctx->gdn_s_f16_banned |= gbit;
                        }
                    } else {
                        ctx->gdn_s_f16_packed &= ~gbit;
                    }
                }
            }
            did_vtcm_dma = 1;
        } else if (s_wave0_primed && dma) {
            (void)q4_dma_wait_all(dma);
        }
    }
#endif
    /* Engine v1.1.0 Upgrade B (#34660): 2-Group Ping-Pong HMX FP16 Chunkwise GDN (C=64)!
     * Gated behind Q4_STEP_FLAG_GDN_HMX_PP (1u<<30) on step_flags or session_flags for live
     * SM8850 A/B speed + needle_2600 parity verification before making default. */
    const int optin_wy_hmx = (((step_flags | q4_session_flags(ctx->sess)) & Q4_STEP_FLAG_GDN_HMX_PP) != 0u) ? 1 : 0;
    if (!did_vtcm_dma && !use_ref && want_wy && optin_wy_hmx && !eff_nomut && !loop_ro &&
        batch_k >= 32u && ctx->state->gdn_state_dtype == 0u) {
        if (ctx->gdn_s_f16_packed & gbit) {
            q4_deltanet_materialize_s_f32(ctx, gbit);
        }
        const int defer_wb = (!ctx->dbg.on_tensor && !ctx->dbg.buf) ? 1 : 0;
        int pp_rc = q4_deltanet_hmx_pp_run(
            ctx, (float *)layer_s_ptr, h, gate_log, beta_v, o_buf,
            batch_k, grouped, (step_flags & Q4_STEP_FLAG_NOP_PERTURB) ? 1 : 0,
            gbit, defer_wb, &wb3_inflight, &dma_wb3);
        if (pp_rc == Q4_OK) {
            did_vtcm_dma = 1;
        }
    }

    if (!did_vtcm_dma) {
        if (!loop_ro && (ctx->gdn_s_f16_packed & gbit)) {
            q4_deltanet_materialize_s_f32(ctx, gbit);
        }
        if (!loop_ro && ctx->state->gdn_state_dtype <= 1u && (ctx->gdn_s_dma_written & gbit)) {
            q4_dcache_invalidate(layer_s_ptr, layer_stride_b);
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
            if (!ctx->buf_gdn_wy_scalar ||
                ctx->buf_gdn_wy_scalar_bytes < need_ddr ||
                (((uintptr_t)ctx->buf_gdn_wy_scalar & 127u) != 0u)) {
                free(ctx->buf_gdn_wy_scalar);
                ctx->buf_gdn_wy_scalar = (float *)dn_alloc_aligned_128(need_ddr);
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
        const int use_wy_now = (!tree_active && !has_tw_topo && want_wy && wy_pool != NULL && wy_hvx_pool != NULL) ? 1 : 0;
        const int rjob_tw_active = (has_tw_topo && eff_nomut && !loop_ro) ? 1 : 0;
        if (rjob_tw_active) {
            /* TreeWY reads FP32 S0 directly (0 copy!); only FP16 state needs 1 head/worker decode buf. */
            if (ctx->state->gdn_state_dtype == 1u) {
                s_tmp_pool = (float *)dn_alloc_aligned_128((size_t)nw * 128u * 128u * sizeof(float));
                if (!s_tmp_pool) { if (gb_owned) free(gb_alloc); return Q4_ERR_INTERNAL; }
            }
        } else if (eff_nomut || ctx->state->gdn_state_dtype == 1u) {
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
        memset(&rjob, 0, sizeof(rjob));
        rjob.ctx               = ctx;
        rjob.gslot             = gslot;
        rjob.batch_k           = batch_k;
        rjob.h_norm            = h;
        rjob.gate_log          = gate_log;
        rjob.g_exp             = g_exp;
        rjob.beta              = beta_v;
        rjob.o_out             = o_buf;
        rjob.grouped           = grouped;
        rjob.nomut             = eff_nomut;
        rjob.use_wy            = use_wy_now;
        rjob.use_ref           = use_ref;
        rjob.s_tmp_pool        = s_tmp_pool;
        rjob.s_vtcm_pool       = s_vtcm_pool;
        rjob.wy_pool           = wy_pool;
        rjob.wy_hvx_pool       = wy_hvx_pool;
        rjob.s_override        = loop_ro ? ctx->loop_core_s_override : NULL;
        rjob.tree              = tree_active ? &ctx->tree : NULL;
        rjob.tw_topo           = rjob_tw_active ? &tw_topo_local : NULL;
        rjob.tw_scratch_pool   = use_treewy_now ? tw_scratch_pool : NULL;
        rjob.tw_scratch_stride = tw_stride;
        rjob.tw_scratch_slots  = tw_slots;
        q4_pool_dispatch(ctx->sess, dn_rec_worker, &rjob);
        free(s_tmp_pool);
        if (rjob.tw_err != Q4_OK) {
            if (gb_owned) free(gb_alloc);
            return rjob.tw_err;
        }
        if (!eff_nomut && ctx->state->gdn_state_dtype <= 1u) {
            ctx->gdn_s_l2_dirty |= gbit;
        }
    }
    if (gb_owned) free(gb_alloc);
    (void)s_wave0_primed;
    (void)active_in_s_b;
    (void)out_f16_early;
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

    /* 6. Gated per-head RMSNorm (SIGMOID(z), NOT SiLU!) + Arm 21b fused head-local w_out quant
     *    + G2 direct write to o_gated_out (kills 0.96 GB 1-thread memcpy wall time!). */
    c0 = q4_read_pcycles();
    float ssm_nw[128] __attribute__((aligned(128)));
    q4_tensor_load_f32(w_norm, ssm_nw, 128u);
    int np1 = ((w_norm->flags & Q4_TFLAG_NORM_PLUS_ONE) ||
               (ctx->rm_hdr && (ctx->rm_hdr->flags & Q4_MODEL_FLAG_NORM_PLUS_ONE))) ? 1 : 0;
#ifdef __hexagon__
    float nw_eff[128] __attribute__((aligned(128)));
    if (!use_ref) {
        for (uint32_t d = 0u; d < 128u; d++) nw_eff[d] = np1 ? (1.0f + ssm_nw[d]) : ssm_nw[d];
    }
#endif
    const uintptr_t og_lo = (uintptr_t)o_gated_out;
    const uintptr_t og_hi = og_lo + (size_t)batch_k * 4096u * sizeof(float);
    const uintptr_t zr_lo = (uintptr_t)z_rd;
    const uintptr_t zr_hi = zr_lo + (size_t)batch_k * z_str * sizeof(float);
    const int direct_out  = (o_gated_out != NULL && (og_hi <= zr_lo || og_lo >= zr_hi)) ? 1 : 0;
    float *o_dst          = direct_out ? o_gated_out : o_buf;
    int wout_prequant = 0;
#ifdef __hexagon__
    if (!use_ref && nw > 1u) {
        const int fuse_q8 = (!o_gated_out && batch_k < 16u && batch_k <= ctx->act_q8_cap_k &&
                             ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf &&
                             w_out->data && w_out->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
                             w_out->k_cols == 4096u &&
                             (w_out->fwht_block_size == 0u || w_out->fwht_block_size == 64u) &&
                             ((uintptr_t)o_dst & 127u) == 0u && ((uintptr_t)z_rd & 127u) == 0u) ? 1 : 0;
        dn_gnorm_job_t gj;
        gj.o_buf          = o_buf;
        gj.o_dst          = o_dst;
        gj.z              = z_rd;
        gj.z_stride       = z_str;
        gj.ssm_nw         = ssm_nw;
        gj.nw_eff         = nw_eff;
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
                const float *oh = o_buf + (size_t)t * 4096u + (size_t)vh * 128u;
                float       *od = o_dst + (size_t)t * 4096u + (size_t)vh * 128u;
                const float *zh = z_rd  + (size_t)t * z_str + (size_t)vh * 128u;
#ifdef __hexagon__
                if (!use_ref && (((uintptr_t)oh | (uintptr_t)nw_eff) & 127u) == 0u) {
                    q4_hvx_gdn_norm_sigmul_f32_128_v81(od, oh, zh, nw_eff, eps);
                    continue;
                }
#endif
                q4_rms_norm_f32(od, oh, ssm_nw, 128u, eps, np1, use_ref);
#ifdef __hexagon__
                if (!use_ref && ((uintptr_t)od & 127u) == 0u && ((uintptr_t)zh & 127u) == 0u) {
                    q4_hvx_sigmoid_mul_f32_v81(od, od, zh, 128u);
                } else
#endif
                for (uint32_t d = 0u; d < 128u; d++) od[d] *= dn_sigmoid(zh[d]);
            }
        }
    }
    if (prof) prof->gdn_norm_gate_pcycles += q4_read_pcycles() - c0;

    /* Drain deferred S-wave-3 write-back uDMA BEFORE w_out uses VTCM/uDMA! */
#ifdef __hexagon__
    if (wb3_inflight && dma_wb3) {
        uint64_t dw0 = q4_read_pcycles();
        (void)q4_dma_wait_all(dma_wb3);
        if (prof) prof->dma_wait_pcycles += q4_read_pcycles() - dw0;
        wb3_inflight = 0;
    }
#else
    (void)wb3_inflight;
    (void)dma_wb3;
#endif

    /* Wave-13C/G2 causal-only return: direct write into o_gated_out (copy only if aliased w/ z_rd!). */
    if (o_gated_out != NULL) {
        if (o_dst != o_gated_out) {
            memcpy(o_gated_out, o_dst, (size_t)batch_k * 4096u * sizeof(float));
        }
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
                                  batch_k, step_flags, NULL, y_out, NULL, prof);
}

/* V8 TreeWY Full-Layer K<=16 Non-Mutating Tree Verification Entrypoint (supports 1+3x5 MFD!). */
int q4_deltanet_layer_verify_treewy(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                    const float *x_in, const q4_treewy_topo_t *topo,
                                    uint32_t step_flags, float *y_out, q4_prof_t *prof) {
    if (!ctx || !ctx->state || !x_in || !y_out || !topo ||
        topo->k < 2u || topo->k > Q4_TREEWY_MAX_K ||
        (uint32_t)topo->k > ctx->max_batch_k) {
        return Q4_ERR_INVALID_ARG;
    }
    return q4_deltanet_layer_impl(ctx, layer_id, x_in, NULL, NULL,
                                  (uint32_t)topo->k,
                                  step_flags | Q4_STEP_FLAG_VERIFY_NOMUT,
                                  topo, y_out, NULL, prof);
}

int q4_deltanet_layer_causal_batched_ex(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                        const float *pre_qkv, const float *pre_aux_4160,
                                        uint32_t batch_k, uint32_t sub_off,
                                        uint32_t total_s_tok, uint32_t step_flags,
                                        float *o_gated_out, q4_prof_t *prof) {
    if (!ctx || !pre_qkv || !pre_aux_4160 || !o_gated_out ||
        batch_k == 0u || batch_k > Q4_TWO_PASS_MAX_STOK) {
        return Q4_ERR_INVALID_ARG;
    }
    ctx->tp_gdn_u8.valid = 0u;

    /* Wave 3C-2 (G-IN): Detect FP16 dense_qkv/aux produced by OP=25 (supports full & sub-chunk calls!). */
    const int use_f16_in = (ctx->tp_gdn_f16.valid &&
                            ctx->tp_gdn_f16.layer_id == layer_id &&
                            sub_off + batch_k <= ctx->tp_gdn_f16.s_tok &&
                            pre_qkv == ctx->tp_gdn_f16.qkv_base + (size_t)sub_off * 8192u &&
                            pre_aux_4160 == ctx->tp_gdn_f16.aux_base + (size_t)sub_off * 4160u) ? 1 : 0;
    const uint16_t *qkv_f16 = use_f16_in
                            ? ((const uint16_t *)ctx->tp_gdn_f16.qkv_base + (size_t)sub_off * ctx->tp_gdn_f16.qkv_stride_h)
                            : NULL;
    const uint16_t *aux_f16 = use_f16_in
                            ? ((const uint16_t *)ctx->tp_gdn_f16.aux_base + (size_t)sub_off * ctx->tp_gdn_f16.aux_stride_h)
                            : NULL;
    const uint32_t qkv_sh = use_f16_in ? ctx->tp_gdn_f16.qkv_stride_h : 0u;
    const uint32_t aux_sh = use_f16_in ? ctx->tp_gdn_f16.aux_stride_h : 0u;

    /* G2+G3+G-FUSE: Full-s_tok (<= 2048) 32-head VTCM-resident streaming causal GDN (1x S load/store,
     * FP16 qkv/aux consumer, head-contiguous h_chunk, 2:1 Q/K dedup, fused L2 o_chunk -> act_u8!). */
    if (batch_k >= 32u) {
        int src = q4_deltanet_hmx_pp_stream_run(ctx, layer_id,
                                                use_f16_in ? NULL : pre_qkv, qkv_f16, qkv_sh,
                                                use_f16_in ? NULL : pre_aux_4160, aux_f16, aux_sh,
                                                batch_k, sub_off, total_s_tok,
                                                step_flags, o_gated_out, prof);
        if (src == Q4_OK) return Q4_OK;
    }

    /* Alias-safe <= max_batch_k sub-chunk fallback (v79 4 MiB VTCM, --ref-c, < 32 tok, or dbg):
     * pre_qkv advances 32 KiB/tok (or 16.5 KiB FP16) vs o_gated_out 16 KiB/tok -> write never overtakes read! */
    const uint32_t max_ck = (ctx->max_batch_k > 0u) ? ctx->max_batch_k : Q4_MAX_BATCH_K;
    float *qkv_exp = NULL;
    float *aux_exp = NULL;
    if (use_f16_in) {
        const uint32_t alloc_k = (batch_k < max_ck) ? batch_k : max_ck;
#ifdef __hexagon__
        qkv_exp = (float *)memalign(128u, (size_t)alloc_k * 8192u * sizeof(float));
        aux_exp = (float *)memalign(128u, (size_t)alloc_k * 4160u * sizeof(float));
#else
        qkv_exp = (float *)malloc((size_t)alloc_k * 8192u * sizeof(float));
        aux_exp = (float *)malloc((size_t)alloc_k * 4160u * sizeof(float));
#endif
        if (!qkv_exp || !aux_exp) {
            free(qkv_exp);
            free(aux_exp);
            return Q4_ERR_INTERNAL;
        }
    }
    int rc_out = Q4_OK;
    for (uint32_t off = 0u; off < batch_k; off += max_ck) {
        const uint32_t cur_k = (batch_k - off > max_ck) ? max_ck : (batch_k - off);
        const float *qkv_in;
        const float *aux_in;
        if (use_f16_in) {
            for (uint32_t t = 0u; t < cur_k; ++t) {
                const uint16_t *sq = qkv_f16 + (size_t)(off + t) * qkv_sh;
                const uint16_t *sa = aux_f16 + (size_t)(off + t) * aux_sh;
                float          *dq = qkv_exp + (size_t)t * 8192u;
                float          *da = aux_exp + (size_t)t * 4160u;
#ifdef __hexagon__
                q4_hvx_f16_to_f32_v81(sq, dq, 8192u);
                q4_hvx_f16_to_f32_v81(sa, da, 4096u);
#else
                for (uint32_t d = 0u; d < 8192u; ++d) dq[d] = q4_f16_to_f32_bits(sq[d]);
                for (uint32_t d = 0u; d < 4096u; ++d) da[d] = q4_f16_to_f32_bits(sa[d]);
#endif
                memcpy(da + 4096u, (const float *)(sa + 4096u), 64u * sizeof(float));
            }
            qkv_in = qkv_exp;
            aux_in = aux_exp;
        } else {
            qkv_in = pre_qkv      + (size_t)off * 8192u;
            aux_in = pre_aux_4160 + (size_t)off * 4160u;
        }
        int rc = q4_deltanet_layer_impl(ctx, layer_id, NULL, qkv_in, aux_in,
                                        cur_k, step_flags, NULL, NULL,
                                        o_gated_out + (size_t)off * 4096u, prof);
        if (rc != Q4_OK) { rc_out = rc; break; }
    }
    free(qkv_exp);
    free(aux_exp);
    return rc_out;
}

int q4_deltanet_layer_causal_batched(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                     const float *pre_qkv, const float *pre_aux_4160,
                                     uint32_t batch_k, uint32_t step_flags,
                                     float *o_gated_out, q4_prof_t *prof) {
    return q4_deltanet_layer_causal_batched_ex(ctx, layer_id, pre_qkv, pre_aux_4160,
                                               batch_k, 0u, batch_k, step_flags,
                                               o_gated_out, prof);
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
/* Wave-8 P0-3 + Wave 3C-2 (D1a): Single-dispatch uDMA srcbypass=1 VTCM pipe for q4_deltanet_commit!
 * Supports pure FP32 (original 6/8-head waves), steady-state FP16 (8-head v81 / 4-head v79, 2x less
 * DDR traffic!), and mixed FP32->FP16 migration (4-head 2-slot ping-pong, 0 aliasing across gaps!). */
typedef struct __attribute__((aligned(64))) {
    q4_dma_ctx_t   *dma;
    uint8_t        *vslot_rd[3];
    uint8_t        *vslot_wr[3];
    uint8_t        *s_f32_work;
    uint8_t        *gdn_s_base;
    const float    *kv_norm;
    const float    *gb;
    const uint8_t  *win_path;
    size_t          layer_stride_b;
    uint32_t        max_k;
    uint32_t        n_keep;
    uint32_t        commit_heads;
    uint32_t        waves_per_layer; /* 0 => legacy flat contiguous FP32 waves (v79 6-head cross-layer) */
    uint32_t        n_waves;
    uint32_t        in_f16_mask;
    uint32_t        out_f16_mask;
    int             use_2slot;
    int             check_overflow;
    int             grouped;
    uint32_t        overflow_mask __attribute__((aligned(64)));
    uint32_t        go_seq        __attribute__((aligned(64)));
    uint32_t        done_cnt      __attribute__((aligned(64)));
} dn_commit_pipe_t;

static inline void dn_commit_wave_span(const dn_commit_pipe_t *p, uint32_t wi, int is_wr,
                                       uint8_t **addr_out, uint32_t *bytes_out) {
    if (p->waves_per_layer == 0u) {
        const uint32_t wb = p->commit_heads * 128u * 128u * 4u;
        *addr_out  = p->gdn_s_base + (size_t)wi * wb;
        *bytes_out = wb;
        return;
    }
    const uint32_t gslot  = wi / p->waves_per_layer;
    const uint32_t vh0    = (wi % p->waves_per_layer) * p->commit_heads;
    const uint32_t mask   = is_wr ? p->out_f16_mask : p->in_f16_mask;
    const uint32_t hb     = ((mask >> gslot) & 1u) ? (128u * 128u * 2u) : (128u * 128u * 4u);
    *addr_out  = p->gdn_s_base + (size_t)gslot * p->layer_stride_b + (size_t)vh0 * hb;
    *bytes_out = p->commit_heads * hb;
}

static void dn_commit_wave_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    dn_commit_pipe_t *p = (dn_commit_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    const uint32_t nw_tot  = p->n_waves;
    const uint32_t ch      = p->commit_heads;
    const int      u2      = p->use_2slot;

    for (uint32_t wi = 0u; wi < nw_tot; wi++) {
        const uint32_t seq      = wi + 1u;
        const uint32_t cur_slot = u2 ? (wi & 1u) : (wi % 3u);
        const uint32_t nxt_slot = u2 ? ((wi + 1u) & 1u) : ((wi + 1u) % 3u);
        if (wid == 0u) {
            (void)q4_dma_wait_all(p->dma);
            const int do_wr = (wi > 0u);
            const int do_rd = (wi + 1u < nw_tot);
            const uint32_t prev_slot = u2 ? ((wi - 1u) & 1u) : ((wi - 1u) % 3u);
            uint8_t *wr_addr = NULL, *rd_addr = NULL;
            uint32_t wr_b = 0u, rd_b = 0u;
            if (do_wr) dn_commit_wave_span(p, wi - 1u, 1, &wr_addr, &wr_b);
            if (do_rd) dn_commit_wave_span(p, wi + 1u, 0, &rd_addr, &rd_b);
            if (do_wr && do_rd) {
                (void)q4_dma_copy_async_1d(p->dma, 0u, wr_addr, p->vslot_wr[prev_slot], wr_b, 1);
                (void)q4_dma_link_1d(p->dma, 0u, 1u, p->vslot_rd[nxt_slot], rd_addr, rd_b, 1);
            } else if (do_wr) {
                (void)q4_dma_copy_async_1d(p->dma, 0u, wr_addr, p->vslot_wr[prev_slot], wr_b, 1);
            } else if (do_rd) {
                (void)q4_dma_copy_async_1d(p->dma, 1u, p->vslot_rd[nxt_slot], rd_addr, rd_b, 1);
            }
            if (n_other > 0u) {
                __atomic_store_n(&p->go_seq, seq, __ATOMIC_RELEASE);
            }
        } else {
            while (__atomic_load_n(&p->go_seq, __ATOMIC_ACQUIRE) < seq) {
                __asm__ volatile("pause(#4)" ::: "memory");
            }
        }

        const uint32_t gh_base = wi * ch;
        for (uint32_t hi = wid; hi < ch; hi += nw) {
            const uint32_t gh      = gh_base + hi;
            const uint32_t gslot   = gh >> 5;
            const uint32_t vh      = gh & 31u;
            const uint32_t qh      = p->grouped ? (vh >> 1) : (vh & 15u);
            const size_t   kv_base = (size_t)gslot * p->max_k * 6144u;
            const size_t   gb_base = (size_t)gslot * p->max_k * 64u;
            const int      in_f16  = (p->waves_per_layer != 0u && ((p->in_f16_mask  >> gslot) & 1u) != 0u) ? 1 : 0;
            const int      out_f16 = (p->waves_per_layer != 0u && ((p->out_f16_mask >> gslot) & 1u) != 0u) ? 1 : 0;
            float *S;
            if (in_f16) {
                S = (float *)p->s_f32_work + (size_t)hi * (128u * 128u);
                q4_hvx_f16_to_f32_v81((const uint16_t *)p->vslot_rd[cur_slot] + (size_t)hi * (128u * 128u),
                                      S, 128u * 128u);
            } else if (u2 && !out_f16) {
                S = (float *)p->vslot_wr[cur_slot] + (size_t)hi * (128u * 128u);
                q4_hvx_copy_64k_v81(S, (const float *)p->vslot_rd[cur_slot] + (size_t)hi * (128u * 128u));
            } else {
                S = (float *)p->vslot_rd[cur_slot] + (size_t)hi * (128u * 128u);
            }
            dn_head_step_path_f32(S, p->n_keep, p->win_path,
                                  p->kv_norm + kv_base, 6144u,
                                  qh * 128u, 2048u + vh * 128u,
                                  p->gb + gb_base, 64u, vh,
                                  p->gb + gb_base, 64u, 32u + vh, 0);
            if (out_f16) {
                uint16_t *dst16 = (uint16_t *)p->vslot_wr[cur_slot] + (size_t)hi * (128u * 128u);
                float amax = q4_hvx_f32_to_f16_clamp_maxabs_v81(S, dst16, 128u * 128u);
                if (p->check_overflow && !(amax <= 32768.0f)) {
                    (void)__atomic_fetch_or(&p->overflow_mask, (1u << gslot), __ATOMIC_RELAXED);
                }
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

    if (wid == 0u) {
        (void)q4_dma_wait_all(p->dma);
        const uint32_t last_w    = nw_tot - 1u;
        const uint32_t last_slot = u2 ? (last_w & 1u) : (last_w % 3u);
        uint8_t *wr_addr = NULL;
        uint32_t wr_b    = 0u;
        dn_commit_wave_span(p, last_w, 1, &wr_addr, &wr_b);
        (void)q4_dma_copy_async_1d(p->dma, 0u, wr_addr, p->vslot_wr[last_slot], wr_b, 1);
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
    const size_t layer_stride_b = (ctx->state->gdn_state_dtype == 1u)
                                ? ((size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(uint16_t))
                                : ((size_t)Q4_GDN_HEADS_V * 128u * 128u * sizeof(float));

#ifdef __hexagon__
    if (ctx->state->gdn_state_dtype <= 1u && !ctx->shadow_was_ref && !ctx->dma_busy_moe &&
        ctx->state->gdn_s_vaddr != 0ULL && ctx->shadow.gdn_kv_norm && ctx->shadow.gdn_gb) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        uint8_t *gdn_s_base   = (uint8_t *)(uintptr_t)ctx->state->gdn_s_vaddr;
        const uint32_t all_mask = (1u << Q4_GDN_LAYERS) - 1u;
        const uint32_t in_mask  = (ctx->state->gdn_state_dtype == 1u) ? all_mask : ctx->gdn_s_f16_packed;
        /* Wave 3E (W3E-3): Keep commit_from_shadow (B<=8 decode) pure FP32 when dtype==0u! */
        const uint32_t out_mask = (ctx->state->gdn_state_dtype == 1u) ? all_mask : 0u;

        dn_commit_pipe_t cp;
        memset(&cp, 0, sizeof(cp));
        uint32_t need_vtcm = 0u;
        if (in_mask == 0u && out_mask == 0u) {
            /* Legacy pure-FP32 contiguous waves (6 heads on v79 / 8 heads on v81). */
            cp.commit_heads    = Q4_DN_COMMIT_HEADS;
            cp.waves_per_layer = 0u;
            cp.n_waves         = (Q4_GDN_LAYERS * Q4_GDN_HEADS_V) / Q4_DN_COMMIT_HEADS;
            const uint32_t wb  = cp.commit_heads * 128u * 128u * 4u;
            need_vtcm          = 3u * wb;
        } else if (in_mask == all_mask && out_mask == all_mask) {
            /* Steady-state all-FP16 waves (8 heads on v81 / 4 heads on v79 -> 1,280 / 640 KiB!). */
            cp.commit_heads    = (32u % Q4_DN_COMMIT_HEADS == 0u) ? Q4_DN_COMMIT_HEADS : 4u;
            cp.waves_per_layer = 32u / cp.commit_heads;
            cp.n_waves         = Q4_GDN_LAYERS * cp.waves_per_layer;
            const uint32_t wb16 = cp.commit_heads * 128u * 128u * 2u;
            const uint32_t wb32 = cp.commit_heads * 128u * 128u * 4u;
            need_vtcm          = 3u * wb16 + wb32;
        } else {
            /* Mixed FP32/FP16 layers (1-time migration or partial overflow): 4-head 2-slot ping-pong (1,280 KiB). */
            cp.commit_heads    = 4u;
            cp.waves_per_layer = 8u;
            cp.n_waves         = Q4_GDN_LAYERS * 8u;
            cp.use_2slot       = 1;
            const uint32_t wb32 = 4u * 128u * 128u * 4u; /* 256 KiB */
            need_vtcm          = 5u * wb32;              /* 1,280 KiB */
        }

        if (vtcm && dma && dma->udma_enabled && vtcm->gdn.s_tile &&
            vtcm->gdn.s_tile_bytes >= need_vtcm &&
            ((uintptr_t)vtcm->gdn.s_tile & 127u) == 0u &&
            ((uintptr_t)gdn_s_base & 127u) == 0u) {
            q4_vtcm_preload_drain(ctx);
            for (uint32_t gslot = 0u; gslot < Q4_GDN_LAYERS; gslot++) {
                const uint32_t gbit = 1u << gslot;
                if (ctx->gdn_s_l2_dirty & gbit) {
                    const size_t fl_b = ((in_mask & gbit) != 0u)
                                      ? ((size_t)Q4_GDN_HEADS_V * 128u * 128u * 2u)
                                      : ((size_t)Q4_GDN_HEADS_V * 128u * 128u * 4u);
                    q4_dcache_flush_inv(gdn_s_base + (size_t)gslot * layer_stride_b, fl_b);
                    ctx->gdn_s_l2_dirty &= ~gbit;
                }
                float *chist = (float *)(uintptr_t)ctx->state->gdn_conv_vaddr
                               + (size_t)gslot * 3u * Q4_GDN_QKV_DIM;
                const float *qkv = ctx->shadow.gdn_qkv + (size_t)gslot * ctx->shadow.max_k * 8192u;
                dn_commit_conv_hist_path(chist, qkv, n_keep, win_path);
            }
            uint8_t *st_base = vtcm->gdn.s_tile;
            if (cp.waves_per_layer == 0u) {
                const uint32_t wb = cp.commit_heads * 128u * 128u * 4u;
                cp.vslot_rd[0] = cp.vslot_wr[0] = st_base;
                cp.vslot_rd[1] = cp.vslot_wr[1] = st_base + wb;
                cp.vslot_rd[2] = cp.vslot_wr[2] = st_base + 2u * wb;
            } else if (!cp.use_2slot) {
                const uint32_t wb16 = cp.commit_heads * 128u * 128u * 2u;
                cp.vslot_rd[0] = cp.vslot_wr[0] = st_base;
                cp.vslot_rd[1] = cp.vslot_wr[1] = st_base + wb16;
                cp.vslot_rd[2] = cp.vslot_wr[2] = st_base + 2u * wb16;
                cp.s_f32_work  = st_base + 3u * wb16;
            } else {
                const uint32_t wb32 = cp.commit_heads * 128u * 128u * 4u;
                cp.vslot_rd[0] = st_base;
                cp.vslot_rd[1] = st_base + wb32;
                cp.vslot_rd[2] = st_base;
                cp.vslot_wr[0] = st_base + 2u * wb32;
                cp.vslot_wr[1] = st_base + 3u * wb32;
                cp.vslot_wr[2] = cp.vslot_wr[0];
                cp.s_f32_work  = st_base + 4u * wb32;
            }
            cp.dma            = dma;
            cp.gdn_s_base     = gdn_s_base;
            cp.kv_norm        = ctx->shadow.gdn_kv_norm;
            cp.gb             = ctx->shadow.gdn_gb;
            cp.win_path       = win_path;
            cp.layer_stride_b = layer_stride_b;
            cp.max_k          = ctx->shadow.max_k;
            cp.n_keep         = n_keep;
            cp.in_f16_mask    = in_mask;
            cp.out_f16_mask   = out_mask;
            cp.check_overflow = (ctx->state->gdn_state_dtype == 0u && out_mask != 0u) ? 1 : 0;
            cp.grouped        = grouped;

            uint8_t *w0_addr = NULL;
            uint32_t w0_b    = 0u;
            dn_commit_wave_span(&cp, 0u, 0, &w0_addr, &w0_b);
            if (q4_dma_copy_async_1d(dma, 0u, cp.vslot_rd[0], w0_addr, w0_b, 1) == Q4_OK) {
                q4_pool_dispatch(ctx->sess, dn_commit_wave_pipe_worker, &cp);
                ctx->gdn_s_dma_written |= all_mask;
                if (ctx->state->gdn_state_dtype == 0u) {
                    ctx->gdn_s_f16_packed = out_mask;
                    if (cp.overflow_mask != 0u) {
                        q4_deltanet_materialize_s_f32(ctx, cp.overflow_mask);
                        ctx->gdn_s_f16_banned |= cp.overflow_mask;
                    }
                }
                return Q4_OK;
            }
        }
    }
#endif

    if (ctx->gdn_s_f16_packed != 0u) {
        q4_deltanet_materialize_s_f32(ctx, 0x3FFFFFFFu);
    }
    float *s_tmp_pool = NULL;
    if (ctx->state->gdn_state_dtype == 1u) {
        uint32_t nw = q4_session_n_workers(ctx->sess);
#ifdef __hexagon__
        s_tmp_pool = (float *)memalign(128u, (size_t)nw * 128u * 128u * sizeof(float));
#else
        s_tmp_pool = (float *)malloc((size_t)nw * 128u * 128u * sizeof(float));
#endif
        if (!s_tmp_pool) return Q4_ERR_INTERNAL;
    }
    for (uint32_t gslot = 0u; gslot < Q4_GDN_LAYERS; gslot++) {
        const uint32_t gbit = 1u << gslot;
        if (ctx->state->gdn_state_dtype <= 1u && (ctx->gdn_s_dma_written & gbit)) {
            uint8_t *lp = (uint8_t *)(uintptr_t)ctx->state->gdn_s_vaddr + (size_t)gslot * layer_stride_b;
            q4_dcache_invalidate(lp, layer_stride_b);
            ctx->gdn_s_dma_written &= ~gbit;
        }
        float *chist = (float *)(uintptr_t)ctx->state->gdn_conv_vaddr
                       + (size_t)gslot * 3u * Q4_GDN_QKV_DIM;
        const float *qkv = ctx->shadow.gdn_qkv + (size_t)gslot * ctx->shadow.max_k * 8192u;
        dn_commit_conv_hist_path(chist, qkv, n_keep, win_path);

        dn_commit_job_t cj = { ctx, gslot, n_keep, win_path, grouped, s_tmp_pool };
        q4_pool_dispatch(ctx->sess, dn_commit_worker, &cj);
        if (ctx->state->gdn_state_dtype <= 1u) {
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
