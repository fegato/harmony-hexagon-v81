/* SPDX-License-Identifier: Apache-2.0 */
/* moe_fused.c - Whole active MoE layer fused inside 8 MB VTCM (256 routed experts,
 * top-8 softmax + 1 gated shared expert, layers 0..39 + MTP blk.40).
 *
 * Features:
 *   - NaN-safe softmax top-8 router (lowest expert ID wins ties, floor 2^-14)
 *   - Token grouping across batch_k (each unique expert read ONCE per batch!)
 *   - Hit-first / incremental 256-bit host_ready_bitmap miss-overlap protocol
 *     via q4_miss_mailbox_t (shared expert + hits overlap host O_DIRECT preads!)
 *   - Hardware pcycle watchdog (0xfff-masked, <1s clean exit with Q4_ERR_WATCHDOG)
 *     + host emergency abort_miss_wait escape (#23 Law 3e)
 *   - Double-buffered DDR-descriptor uDMA srcbypass=1 (75.36 GB/s) into 2x2,176 KiB
 *     VTCM ping-pong slots (falls back cleanly to DDR read if expert > slot size)
 *   - Explicit EFLAG -> TFLAG translation for FWHT signs / Rudin-Shapiro bits
 *   - Host-ref on-demand expert loader callback (host_exp_fn) for 0-bloat parity tests
 */
#include "q4_dsp_internal.h"
#include "q4_fitq_v81.h"
#ifndef __hexagon__
#include "../hw_quant/v4/fitq_ref.h"
#endif
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#ifdef __hexagon__
#include <hexagon_types.h>
#include <hexagon_protos.h>

static inline HVX_Vector q4_vsf_f2v(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    return Q6_V_vsplat_R((int32_t)v.u);
}
static inline HVX_Vector q4_vsf_mul(HVX_Vector a, HVX_Vector b) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

/* Arm 14 + Wave 2B-3B (MobiInfer#217): 32-wide HVX non-temporal streaming scale-copy
 * dst[i] = w * src[i] (0-ULP vs .qf32; vmem:nt avoids RFO DDR reads on y_slots!). */
static void q4_hvx_scale_copy_f32(float *dst, const float *src, float w, uint32_t n) {
    if ((((uintptr_t)dst | (uintptr_t)src) & 127u) == 0u && (n & 31u) == 0u) {
        q4_hvx_scale_copy_nt_f32_v81(dst, src, w, n);
        return;
    }
    const HVX_Vector vw = q4_vsf_f2v(w);
    HVX_Vector *vd = (HVX_Vector *)dst;
    const HVX_Vector *vs = (const HVX_Vector *)src;
    const uint32_t nv = n >> 5;
    for (uint32_t i = 0u; i < nv; i++) {
        vd[i] = q4_vsf_mul(vs[i], vw);
    }
}
#endif

static inline float moe_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static inline float moe_silu(float x) {
    return x * moe_sigmoid(x);
}

/* Convert q4_expert_desc_t.flags bits into q4_tensor_desc_t.flags bits for q4_linear_raw_f32. */
static inline uint32_t moe_eflags_to_tflags(uint32_t eflags) {
    uint32_t tf = eflags & Q4_QMODE_MASK;
    if (eflags & Q4_EFLAG_FWHT_SIGNS)         tf |= Q4_TFLAG_FWHT_SIGNS;
    if (eflags & Q4_EFLAG_FWHT_RUDIN_SHAPIRO) tf |= Q4_TFLAG_FWHT_RUDIN_SHAPIRO;
    return tf;
}

typedef struct {
    uint16_t expert_id;
    uint16_t n_toks;
    uint32_t cache_slot;        /* Q4_SLOT_INVALID if miss / uncached */
    uint64_t ddr_va;            /* Full 64-bit DSP VA (supports 40-bit sid=13 via uDMA desc_type=10!) */
    const uint8_t *ddr_ptr;     /* Direct pointer iff 32-bit VA on Hexagon (or any host ptr) */
    uint8_t  is_pinned;         /* Arm 21a (§1.4): 1 iff Q4_SLOT_PINNED (0 ref_count / 0 flush_inv!) */
    uint8_t  pad_g[3];
    uint8_t  tok_idx[Q4_MAX_BATCH_K];
    uint8_t  tok_slot[Q4_MAX_BATCH_K]; /* Canonical 0..top_k-1 rank sorted by expert_id ascending */
    float    tok_w[Q4_MAX_BATCH_K];
} moe_group_t;

static void *moe_alloc_aligned_128(size_t bytes) {
    if (bytes == 0u) return NULL;
    size_t sz = (bytes + 127u) & ~(size_t)127u;
#ifdef __hexagon__
    return memalign(128u, sz);
#else
    void *p = NULL;
    return (posix_memalign(&p, 128u, sz) == 0) ? p : NULL;
#endif
}

/* Arm 8 / Arm 16: Layer-shared pre-quantized FNT-i8 or FITQ32 gate/up activation cache
 * (15/16 fewer FWHT+quant calls per layer; all allocations live under single pointer xp). */
typedef struct {
    uint32_t *xp;       /* [batch_k, dim/4] in L1D-cached DDR heap (owns backing buffer) */
    float    *xd;       /* [batch_k, dim/512] */
    uint32_t  tflags;
    uint32_t  fwht_seed;
    uint16_t  fwht_blk;
    uint32_t  batch_k;
    int       valid;
    int       is_fitq;
    int8_t            *fq_x;         /* [batch_k, dim] rotated symmetric int8 activations */
    float             *fq_sc;        /* [batch_k] per-token activation scales */
    int32_t           *fq_sum;       /* [batch_k] exact per-token int32 sum_a */
    q4_fitq_scratch_t *fq_ws;        /* 128B-aligned ~80 KiB DDR workspace (0 stack bloat!) */
    uint8_t           *fq_gather;    /* gathered [batch_k] slice when nt > 1 */
    uint8_t           *fq_signs;     /* 256 B cached in_signs_gu bitmask (in heap buf) */
    uint16_t           fq_has_signs;
    uint16_t           fq_rot_in;
    /* Harmony V7 Phase-D: FTQ2 (Q4_LAYOUT_HVX_FITQ2_32 = 10) additive cache state */
    int                 is_fitq2;
    q4_fitq2_scratch_t *fq2_ws;      /* 128B-aligned FTQ2 workspace (owned by xp) */
    uint32_t            fq2_b_a8;    /* effective A8 block size (128 or dim) */
    uint32_t            fq2_n_blk;   /* dim / fq2_b_a8 */
    uint32_t            fq2_max_blk; /* allocated block stride capacity */
} moe_fnt_xcache_t;

static __attribute__((noinline)) int moe_fitq2_prepare_gu_cache(
    moe_fnt_xcache_t *fxc, const float *x_in,
    uint32_t batch_k, uint32_t dim,
    const uint8_t *gate_base, uint32_t gate_cap, uint16_t gate_qt,
    const uint8_t *up_base, uint32_t up_cap, uint16_t up_qt,
    int use_ref,
    const int8_t **out_xq, const float **out_sc,
    const int32_t **out_sum, uint32_t *out_b_a8,
    const moe_group_t *grp) {
    if (!fxc || dim != Q4_HIDDEN_SIZE || gate_cap < 128u || up_cap < 128u) return 0;
    const uint32_t max_blk = dim >> 4; /* 128 blocks max (b_a8 >= 16) */
    const size_t xq_b = ((size_t)batch_k * dim + 127u) & ~(size_t)127u;
    const size_t sc_b = ((size_t)batch_k * max_blk * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t sm_b = ((size_t)batch_k * max_blk * sizeof(int32_t) + 127u) & ~(size_t)127u;
    const size_t ws_b = (sizeof(q4_fitq2_scratch_t) + 127u) & ~(size_t)127u;
    if (!fxc->xp) {
        const size_t tot = ws_b + 256u + 2u * (xq_b + sc_b + sm_b);
        uint8_t *buf = (uint8_t *)moe_alloc_aligned_128(tot);
        if (!buf) return 0;
        fxc->xp          = (uint32_t *)buf;
        fxc->fq2_ws      = (q4_fitq2_scratch_t *)buf;
        fxc->fq_signs    = buf + ws_b;
        fxc->fq_x        = (int8_t *)(buf + ws_b + 256u);
        fxc->fq_sc       = (float *)(buf + ws_b + 256u + xq_b);
        fxc->fq_sum      = (int32_t *)(buf + ws_b + 256u + xq_b + sc_b);
        fxc->fq_gather   = buf + ws_b + 256u + xq_b + sc_b + sm_b;
        fxc->batch_k     = batch_k;
        fxc->is_fitq2    = 1;
        fxc->fq2_max_blk = max_blk;
        fxc->valid       = 0;
    }
    if (!fxc->is_fitq2 || !fxc->fq2_ws || fxc->batch_k < batch_k) return 0;
    q4_fitq2_scratch_t *ws = fxc->fq2_ws;
    q4_fitq2_mat_hdr_t *hg = (q4_fitq2_mat_hdr_t *)ws->hdr0;
    q4_fitq2_mat_hdr_t *hu = (q4_fitq2_mat_hdr_t *)ws->hdr1;
    if (q4_fitq2_read_validate_hdr(gate_base, gate_cap, gate_qt, 0u, dim, hg) != Q4_OK) return 0;
    if (q4_fitq2_read_validate_hdr(up_base,   up_cap,   up_qt,   0u, dim, hu) != Q4_OK) return 0;
    const uint32_t b_a8_g = q4_fitq2_eff_a8_block(dim, hg->a8_block_size);
    const uint32_t b_a8_u = q4_fitq2_eff_a8_block(dim, hu->a8_block_size);
    if (b_a8_g == 0u || b_a8_g != b_a8_u || hg->rot_in != hu->rot_in) return 0;
    const uint32_t n_blk = dim / b_a8_g;
    if (n_blk == 0u || n_blk > fxc->fq2_max_blk) return 0;
    const uint16_t hsg = (hg->flags & Q4_FITQ2_FLAG_IN_SIGNS) ? 1u : 0u;
    const uint16_t hsu = (hu->flags & Q4_FITQ2_FLAG_IN_SIGNS) ? 1u : 0u;
    if (hsg != hsu) return 0;
    const uint32_t g_cap = (hg->total_bytes != 0u) ? hg->total_bytes : gate_cap;
    const uint32_t u_cap = (hu->total_bytes != 0u) ? hu->total_bytes : up_cap;
    if (hsg) {
        if (hg->insign_off < 128u || hg->insign_off + 256u > g_cap ||
            hu->insign_off < 128u || hu->insign_off + 256u > u_cap) return 0;
        q4_fitq_copy_section_safe(ws->insign0, gate_base, hg->insign_off, 256u, g_cap);
        q4_fitq_copy_section_safe(ws->insign1, up_base,   hu->insign_off, 256u, u_cap);
        if (memcmp(ws->insign0, ws->insign1, 256u) != 0) return 0;
    }
    const int hit = (fxc->valid && fxc->fq_rot_in == hg->rot_in &&
                     fxc->fq_has_signs == hsg && fxc->fq2_b_a8 == b_a8_g &&
                     (!hsg || memcmp(fxc->fq_signs, ws->insign0, 256u) == 0));
    if (!hit) {
        const int use_hvx = !use_ref;
        for (uint32_t t = 0u; t < batch_k; ++t) {
            const float *xt = x_in + (size_t)t * dim;
#ifdef __hexagon__
            if (use_hvx && b_a8_g == dim && hg->rot_in == 512u && (dim & 511u) == 0u &&
                (((uintptr_t)xt | (uintptr_t)ws->xrot | (uintptr_t)(fxc->fq_x + (size_t)t * dim)) & 127u) == 0u) {
                q4_hvx_fwht512_quant_i8_sum_v81(xt, hsg ? ws->insign0 : NULL, dim >> 9, ws->xrot,
                                                fxc->fq_x + (size_t)t * dim,
                                                &fxc->fq_sc[t], &fxc->fq_sum[t]);
                continue;
            }
#endif
            memcpy(ws->xrot, xt, (size_t)dim * sizeof(float));
            if (hg->rot_in > 1u || hsg) {
                q4_fitq_rot_in_inplace(ws->xrot, dim, hg->rot_in, hsg ? ws->insign0 : NULL);
            }
            q4_fitq2_quant_a8_blocks(ws->xrot, dim, b_a8_g,
                                     fxc->fq_x + (size_t)t * dim,
                                     fxc->fq_sc + (size_t)t * n_blk,
                                     fxc->fq_sum + (size_t)t * n_blk, use_hvx);
        }
        if (hsg) memcpy(fxc->fq_signs, ws->insign0, 256u);
        fxc->fq_has_signs = hsg;
        fxc->fq_rot_in    = hg->rot_in;
        fxc->fq2_b_a8     = b_a8_g;
        fxc->fq2_n_blk    = n_blk;
        fxc->valid        = 1;
    }
    const uint32_t nt = grp->n_toks;
    if (nt == 1u) {
        const uint32_t t0 = grp->tok_idx[0];
        *out_xq   = fxc->fq_x   + (size_t)t0 * dim;
        *out_sc   = fxc->fq_sc  + (size_t)t0 * n_blk;
        *out_sum  = fxc->fq_sum + (size_t)t0 * n_blk;
    } else {
        uint8_t *gb  = fxc->fq_gather;
        int8_t  *gxq = (int8_t *)gb;
        float   *gsc = (float *)(gb + xq_b);
        int32_t *gsm = (int32_t *)(gb + xq_b + sc_b);
        for (uint32_t i = 0u; i < nt; ++i) {
            const uint32_t ti = grp->tok_idx[i];
            memcpy(gxq + (size_t)i * dim,   fxc->fq_x   + (size_t)ti * dim, dim);
            memcpy(gsc + (size_t)i * n_blk, fxc->fq_sc  + (size_t)ti * n_blk, (size_t)n_blk * sizeof(float));
            memcpy(gsm + (size_t)i * n_blk, fxc->fq_sum + (size_t)ti * n_blk, (size_t)n_blk * sizeof(int32_t));
        }
        *out_xq  = gxq;
        *out_sc  = gsc;
        *out_sum = gsm;
    }
    *out_b_a8 = b_a8_g;
    return 1;
}

static __attribute__((noinline)) int moe_fitq_prepare_gu_cache(moe_fnt_xcache_t *fxc, const float *x_in,
                                     uint32_t batch_k, uint32_t dim,
                                     const uint8_t *gate_base, uint32_t gate_cap,
                                     const uint8_t *up_base, uint32_t up_cap,
                                     const int8_t **out_xq, const float **out_sc,
                                     const int32_t **out_sum, const moe_group_t *grp) {
    if (!fxc || dim != Q4_HIDDEN_SIZE || gate_cap < 128u || up_cap < 128u) return 0;
    const size_t xq_b  = ((size_t)batch_k * dim + 127u) & ~(size_t)127u;
    const size_t sc_b  = ((size_t)batch_k * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t sm_b  = ((size_t)batch_k * sizeof(int32_t) + 127u) & ~(size_t)127u;
    const size_t ws_b  = (sizeof(q4_fitq_scratch_t) + 127u) & ~(size_t)127u;
    if (!fxc->xp) {
        const size_t tot = ws_b + 256u + 2u * (xq_b + sc_b + sm_b);
        uint8_t *buf = (uint8_t *)moe_alloc_aligned_128(tot);
        if (!buf) return 0;
        fxc->xp        = (uint32_t *)buf;
        fxc->fq_ws     = (q4_fitq_scratch_t *)buf;
        fxc->fq_signs  = buf + ws_b;
        fxc->fq_x      = (int8_t *)(buf + ws_b + 256u);
        fxc->fq_sc     = (float *)(buf + ws_b + 256u + xq_b);
        fxc->fq_sum    = (int32_t *)(buf + ws_b + 256u + xq_b + sc_b);
        fxc->fq_gather = buf + ws_b + 256u + xq_b + sc_b + sm_b;
        fxc->batch_k   = batch_k;
        fxc->is_fitq   = 1;
        fxc->valid     = 0;
    }
    if (!fxc->is_fitq || !fxc->fq_ws || gate_cap < 128u || up_cap < 128u) return 0;
    q4_fitq_scratch_t *ws = fxc->fq_ws;
    q4_fitq_mat_hdr_t *hg = (q4_fitq_mat_hdr_t *)ws->hdr0;
    q4_fitq_mat_hdr_t *hu = (q4_fitq_mat_hdr_t *)ws->hdr1;
    q4_fitq_copy_128b(hg, gate_base, 128u);
    q4_fitq_copy_128b(hu, up_base, 128u);
    if (hg->magic != Q4_FITQ_MAT_MAGIC || hu->magic != Q4_FITQ_MAT_MAGIC) return 0;
    if (hg->rot_in != hu->rot_in || hg->n_cols != dim || hu->n_cols != dim) return 0;
    const uint16_t hsg = (hg->flags & Q4_FITQ_FLAG_IN_SIGNS) ? 1u : 0u;
    const uint16_t hsu = (hu->flags & Q4_FITQ_FLAG_IN_SIGNS) ? 1u : 0u;
    if (hsg != hsu) return 0;
    if (hsg) {
        if (hg->insign_off < 128u || hg->insign_off + 256u > gate_cap ||
            hu->insign_off < 128u || hu->insign_off + 256u > up_cap) return 0;
        q4_fitq_copy_128b(ws->insign0, gate_base + hg->insign_off, 256u);
        q4_fitq_copy_128b(ws->insign1, up_base + hu->insign_off, 256u);
        if (memcmp(ws->insign0, ws->insign1, 256u) != 0) return 0;
    }
    const int hit = (fxc->valid && fxc->fq_rot_in == hg->rot_in &&
                     fxc->fq_has_signs == hsg &&
                     (!hsg || memcmp(fxc->fq_signs, ws->insign0, 256u) == 0));
    if (!hit) {
        for (uint32_t t = 0u; t < batch_k; ++t) {
            const float *xt = x_in + (size_t)t * dim;
#ifdef __hexagon__
            if (hg->rot_in == 512u && (dim & 511u) == 0u &&
                (((uintptr_t)xt | (uintptr_t)ws->xrot | (uintptr_t)(fxc->fq_x + (size_t)t * dim)) & 127u) == 0u) {
                q4_hvx_fwht512_quant_i8_sum_v81(xt, hsg ? ws->insign0 : NULL, dim >> 9, ws->xrot,
                                                fxc->fq_x + (size_t)t * dim,
                                                &fxc->fq_sc[t], &fxc->fq_sum[t]);
                continue;
            }
#endif
            memcpy(ws->xrot, xt, dim * sizeof(float));
            if (hg->rot_in == 512u) {
                q4_hvx_fwht512_presign_f32_v81(ws->xrot, hsg ? ws->insign0 : NULL, dim >> 9);
            } else if (hg->rot_in == 128u) {
                q4_hvx_fwht128_presign_f32_v81(ws->xrot, hsg ? ws->insign0 : NULL, dim >> 7);
            } else {
                return 0;
            }
            q4_hvx_quant_vec_i8_sum(ws->xrot, dim, fxc->fq_x + (size_t)t * dim,
                                    &fxc->fq_sc[t], &fxc->fq_sum[t]);
        }
        if (hsg) memcpy(fxc->fq_signs, ws->insign0, 256u);
        fxc->fq_has_signs = hsg;
        fxc->fq_rot_in    = hg->rot_in;
        fxc->valid        = 1;
    }
    const uint32_t nt = grp->n_toks;
    if (nt == 1u) {
        uint32_t t0 = grp->tok_idx[0];
        *out_xq  = fxc->fq_x + (size_t)t0 * dim;
        *out_sc  = &fxc->fq_sc[t0];
        *out_sum = &fxc->fq_sum[t0];
    } else {
        uint8_t *gb  = fxc->fq_gather;
        int8_t  *gxq = (int8_t *)gb;
        float   *gsc = (float *)(gb + xq_b);
        int32_t *gsm = (int32_t *)(gb + xq_b + sc_b);
        for (uint32_t i = 0u; i < nt; ++i) {
            uint32_t ti = grp->tok_idx[i];
            memcpy(gxq + (size_t)i * dim, fxc->fq_x + (size_t)ti * dim, dim);
            gsc[i] = fxc->fq_sc[ti];
            gsm[i] = fxc->fq_sum[ti];
        }
        *out_xq  = gxq;
        *out_sc  = gsc;
        *out_sum = gsm;
    }
    return 1;
}

/* Compute gate + up + SwiGLU + down for a single expert on grouped batch tokens.
 * When y_slots != NULL, stores w * y_e into canonical slot (tok * top_k + tok_slot[i])
 * so final FP32 reduction runs in strict expert_id ascending order (bit-exact regardless
 * of hit/miss DMA completion order — #133 #3!). */
static void moe_eval_expert(q4_engine_ctx_t *ctx, const q4_expert_desc_t *ed,
                            const uint8_t *ebase, const float *x_in,
                            const moe_group_t *grp, uint32_t step_flags,
                            float *y_routed, float *y_slots,
                            uint16_t *slot_mask, uint32_t top_k,
                            moe_fnt_xcache_t *fxc) {
    const uint32_t nt = grp->n_toks;
    if (!ebase || !ed || nt == 0u) return;

    const uint32_t inter = ctx->rm_hdr ? ctx->rm_hdr->expert_inter_size : Q4_EXPERT_INTER;
    const uint32_t dim   = Q4_HIDDEN_SIZE;

    const float *x_sub = x_in + (size_t)grp->tok_idx[0] * dim;
    if (nt > 1u) {
        /* Arm 28a (B3): When y_slots aliases dead buf_qkvz[0..max_k*16384), place xg[nt,2048]
         * in the disjoint tail [max_k*16384 .. max_k*20480) of the contiguous pool! */
        float *xg = (y_slots == ctx->buf_qkvz &&
                     ctx->buf_qkvz_pool_elems >= (size_t)ctx->max_batch_k * 18432u)
                  ? (ctx->buf_qkvz + (size_t)ctx->max_batch_k * 16384u)
                  : ctx->buf_tmp_a; /* [nt, 2048] */
        for (uint32_t i = 0u; i < nt; i++) {
            memcpy(xg + (size_t)i * dim, x_in + (size_t)grp->tok_idx[i] * dim,
                   dim * sizeof(float));
        }
        x_sub = xg;
    }

    /* Arm 13: Keep [nt, 512] gate/up/SwiGLU intermediates in 128B-aligned L1D-cached DDR
     * (ctx->buf_moe_g / buf_moe_u) — placing them in vtcm->moe.inter hit NG-HW-VTCM-SCALAR
     * on scalar memset/memcpy, moe_silu()*u_buf, and down_proj activation FWHT/quant! */
    float *g_buf = ctx->buf_moe_g;
    float *u_buf = ctx->buf_moe_u;
    float *y_buf = ctx->buf_moe_y;

    const uint32_t tflags  = moe_eflags_to_tflags(ed->flags);
    const uint16_t fwht_gu = (ed->flags & Q4_EFLAG_FWHT_GATE_UP) ? ed->fwht_block_size : 0u;
    const uint16_t fwht_dn = (ed->flags & Q4_EFLAG_FWHT_DOWN)    ? ed->fwht_block_size : 0u;
    /* Arm 7 mixed-layout V3 experts: outlier Q8_G64 down_proj uses TILE32 even when gate/up are TRELLIS32! */
    const uint8_t lm_g = q4_qtype_is_fnt_trellis(ed->gate_qtype) ? ed->layout_mode
                       : ((ed->layout_mode == Q4_LAYOUT_HVX_TRELLIS32) ? Q4_LAYOUT_HVX_TILE32 : ed->layout_mode);
    const uint8_t lm_u = q4_qtype_is_fnt_trellis(ed->up_qtype) ? ed->layout_mode
                       : ((ed->layout_mode == Q4_LAYOUT_HVX_TRELLIS32) ? Q4_LAYOUT_HVX_TILE32 : ed->layout_mode);
    const uint8_t lm_d = q4_qtype_is_fnt_trellis(ed->down_qtype) ? ed->layout_mode
                       : ((ed->layout_mode == Q4_LAYOUT_HVX_TRELLIS32) ? Q4_LAYOUT_HVX_TILE32 : ed->layout_mode);

    /* Arm 16: Harmony Quant v4 FITQ 1.0 (Q4_LAYOUT_HVX_FITQ32 = 7, qtype 60..63).
     * V7 Phase-D: Harmony Quant v7 FITQ 2.0.0 (Q4_LAYOUT_HVX_FITQ2_32 = 10, qtype 80..95). */
    const int is_fitq  = (ed->layout_mode == Q4_LAYOUT_HVX_FITQ32);
    const int is_fitq2 = (ed->layout_mode == Q4_LAYOUT_HVX_FITQ2_32);
    const int use_ref  = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    int did_fnt_gu = 0;
    if (is_fitq) {
        const uint32_t g_cap = (ed->gate_off < ed->total_bytes) ? (ed->total_bytes - ed->gate_off) : 0u;
        const uint32_t u_cap = (ed->up_off   < ed->total_bytes) ? (ed->total_bytes - ed->up_off)   : 0u;
        const uint32_t bk = (fxc && fxc->batch_k > 0u) ? fxc->batch_k : nt;
        const int8_t *fxq = NULL;
        const float *fsc = NULL;
        const int32_t *fsum = NULL;
        if (fxc && moe_fitq_prepare_gu_cache(fxc, x_in, bk, dim,
                                             ebase + ed->gate_off, g_cap,
                                             ebase + ed->up_off, u_cap,
                                             &fxq, &fsc, &fsum, grp)) {
            (void)q4_fitq_gate_up_forward_f32(ctx->sess,
                                              ebase + ed->gate_off, g_cap,
                                              ebase + ed->up_off, u_cap,
                                              inter, dim, fxq, fsc, fsum, nt,
                                              use_ref, fxc->fq_ws, g_buf, u_buf);
        } else {
            q4_fitq_scratch_t *ws = (fxc && fxc->is_fitq) ? fxc->fq_ws : NULL;
            (void)q4_fitq_mat_forward_f32(ctx->sess, ebase + ed->gate_off, g_cap,
                                          inter, dim, x_sub, NULL, NULL, NULL, nt, use_ref, ws, g_buf);
            (void)q4_fitq_mat_forward_f32(ctx->sess, ebase + ed->up_off, u_cap,
                                          inter, dim, x_sub, NULL, NULL, NULL, nt, use_ref, ws, u_buf);
        }
        did_fnt_gu = 1;
    } else if (is_fitq2) {
        const uint32_t g_cap = (ed->gate_off < ed->total_bytes) ? (ed->total_bytes - ed->gate_off) : 0u;
        const uint32_t u_cap = (ed->up_off   < ed->total_bytes) ? (ed->total_bytes - ed->up_off)   : 0u;
        const uint32_t bk = (fxc && fxc->batch_k > 0u) ? fxc->batch_k : nt;
        const int8_t  *fxq  = NULL;
        const float   *fsc  = NULL;
        const int32_t *fsum = NULL;
        uint32_t fb_a8 = 0u;
        if (fxc && moe_fitq2_prepare_gu_cache(fxc, x_in, bk, dim,
                                              ebase + ed->gate_off, g_cap, ed->gate_qtype,
                                              ebase + ed->up_off,   u_cap, ed->up_qtype,
                                              use_ref, &fxq, &fsc, &fsum, &fb_a8, grp)) {
            (void)q4_fitq2_gate_up_forward_f32(ctx->sess,
                                               ebase + ed->gate_off, g_cap, ed->gate_qtype,
                                               ebase + ed->up_off,   u_cap, ed->up_qtype,
                                               inter, dim, fxq, fsc, fsum, fb_a8, nt,
                                               use_ref, fxc->fq2_ws, g_buf, u_buf);
        } else {
            q4_fitq2_scratch_t *ws2 = (fxc && fxc->is_fitq2) ? fxc->fq2_ws : NULL;
            (void)q4_fitq2_mat_forward_f32(ctx->sess, ebase + ed->gate_off, g_cap, ed->gate_qtype,
                                           inter, dim, x_sub, NULL, NULL, NULL, 0u, nt, use_ref, ws2, g_buf);
            (void)q4_fitq2_mat_forward_f32(ctx->sess, ebase + ed->up_off, u_cap, ed->up_qtype,
                                           inter, dim, x_sub, NULL, NULL, NULL, 0u, nt, use_ref, ws2, u_buf);
        }
        did_fnt_gu = 1;
    }
#ifdef __hexagon__
    if (!did_fnt_gu && !use_ref && fxc && fxc->valid && !fxc->is_fitq && !fxc->is_fitq2 &&
        !((step_flags & Q4_STEP_FLAG_USE_HMX) && nt >= 16u) &&
        nt <= ctx->max_batch_k && (dim & 511u) == 0u &&
        lm_g == Q4_LAYOUT_HVX_TRELLIS32 && lm_u == Q4_LAYOUT_HVX_TRELLIS32 &&
        q4_qtype_is_fnt_i8(ed->gate_qtype) && q4_qtype_is_fnt_i8(ed->up_qtype) &&
        fxc->fwht_blk == fwht_gu && fxc->fwht_seed == ed->fwht_seed &&
        (fxc->tflags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) ==
            (tflags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) &&
        (((uintptr_t)(ebase + ed->gate_off) & 63u) == 0u) &&
        (((uintptr_t)(ebase + ed->up_off)   & 63u) == 0u)) {
        const uint32_t ng512 = dim >> 9;
        const uint32_t *xp_use = NULL;
        const float    *xd_use = NULL;
        if (nt == 1u) {
            uint32_t t0 = grp->tok_idx[0];
            xp_use = fxc->xp + (size_t)t0 * ng512 * 128u;
            xd_use = fxc->xd + (size_t)t0 * ng512;
        } else if (ctx->act_q8_buf && ctx->act_d_buf && nt <= ctx->act_q8_cap_k) {
            uint32_t *xpd = (uint32_t *)ctx->act_q8_buf;
            float    *xdd = ctx->act_d_buf;
            for (uint32_t i = 0u; i < nt; i++) {
                uint32_t ti = grp->tok_idx[i];
                memcpy(xpd + (size_t)i * ng512 * 128u, fxc->xp + (size_t)ti * ng512 * 128u, dim);
                memcpy(xdd + (size_t)i * ng512, fxc->xd + (size_t)ti * ng512, ng512 * sizeof(float));
            }
            xp_use = xpd;
            xd_use = xdd;
        }
        if (xp_use && xd_use) {
            q4_linear_fnti8_gate_up_prequant(ctx, ed->gate_qtype, ed->up_qtype,
                                             ed->scale_exp_bias,
                                             ebase + ed->gate_off, ebase + ed->up_off,
                                             dim, inter, xp_use, xd_use, nt, g_buf, u_buf);
            did_fnt_gu = 1;
        }
    }
#else
    (void)fxc;
#endif
    if (!did_fnt_gu) {
        q4_linear_raw_f32(ctx, ed->gate_qtype, lm_g, tflags, fwht_gu, ed->fwht_seed,
                          ed->scale_exp_bias, ebase + ed->gate_off, ed->gate_plane_off,
                          dim, inter, x_sub, nt, step_flags, g_buf, inter);
        q4_linear_raw_f32(ctx, ed->up_qtype, lm_u, tflags, fwht_gu, ed->fwht_seed,
                          ed->scale_exp_bias, ebase + ed->up_off, ed->up_plane_off,
                          dim, inter, x_sub, nt, step_flags, u_buf, inter);
    }

    /* ROADMAP C2 / Arm 21a (§1.1): 100% register-resident fused SwiGLU + FWHT-512 + quant_i8_sum
     * directly onto ws->xq for 512-wide FITQ down_proj across ALL nt = 1..64 via t0 += step strip loop! */
    int did_fused_fitq_dn = 0;
#ifdef __hexagon__
    if (is_fitq && !use_ref && inter == 512u && nt > 0u &&
        fxc && fxc->is_fitq && fxc->fq_ws &&
        (((uintptr_t)g_buf | (uintptr_t)u_buf) & 127u) == 0u) {
        const uint32_t d_cap = (ed->down_off < ed->total_bytes) ? (ed->total_bytes - ed->down_off) : 0u;
        if (d_cap >= 128u) {
            q4_fitq_scratch_t *ws = fxc->fq_ws;
            const uint8_t *dn_base = ebase + ed->down_off;
            q4_fitq_copy_128b(ws->hdr0, dn_base, 128u);
            const q4_fitq_mat_hdr_t *hd = (const q4_fitq_mat_hdr_t *)ws->hdr0;
            if (hd->magic == Q4_FITQ_MAT_MAGIC &&
                hd->rot_in == 512u && hd->n_rows == dim && hd->n_cols == inter) {
                const uint8_t *dn_insign = NULL;
                int ok_sgn = 1;
                if (hd->flags & Q4_FITQ_FLAG_IN_SIGNS) {
                    /* q4_fitq_copy_128b performs a 128B HVX vmem read when aligned -> guard +128u! */
                    if (hd->insign_off >= 128u && hd->insign_off + 128u <= d_cap) {
                        q4_fitq_copy_128b(ws->insign0, dn_base + hd->insign_off, 64u);
                        dn_insign = ws->insign0;
                    } else {
                        ok_sgn = 0;
                    }
                }
                if (ok_sgn) {
                    float dn_sc[4];
                    int32_t dn_sum[4];
                    for (uint32_t t0 = 0u; t0 < nt; ) {
                        const uint32_t rem  = nt - t0;
                        const uint32_t step = (rem >= 4u) ? 4u : ((rem == 3u) ? 3u : ((rem >= 2u) ? 2u : 1u));
                        for (uint32_t s = 0u; s < step; ++s) {
                            q4_hvx_swiglu_fwht512_quant_i8_sum_v81(
                                g_buf + (size_t)(t0 + s) * 512u,
                                u_buf + (size_t)(t0 + s) * 512u,
                                dn_insign,
                                ws->xq + (size_t)s * 512u,
                                &dn_sc[s], &dn_sum[s]);
                        }
                        (void)q4_fitq_mat_forward_f32(ctx->sess, dn_base, d_cap,
                                                      dim, inter, NULL, ws->xq, dn_sc, dn_sum,
                                                      step, use_ref, ws,
                                                      y_buf + (size_t)t0 * dim);
                        t0 += step;
                    }
                    did_fused_fitq_dn = 1;
                }
            }
        }
    }
#endif

    if (!did_fused_fitq_dn) {
        const uint32_t n_act = nt * inter;
#ifdef __hexagon__
        if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && (n_act & 31u) == 0u &&
            ((uintptr_t)g_buf & 127u) == 0u && ((uintptr_t)u_buf & 127u) == 0u) {
            q4_hvx_silu_mul_f32_v81(g_buf, u_buf, n_act);
        } else
#endif
        for (uint32_t i = 0u; i < n_act; i++) {
            g_buf[i] = moe_silu(g_buf[i]) * u_buf[i];
        }

        if (is_fitq) {
            const uint32_t d_cap = (ed->down_off < ed->total_bytes) ? (ed->total_bytes - ed->down_off) : 0u;
            q4_fitq_scratch_t *ws = (fxc && fxc->is_fitq) ? fxc->fq_ws : NULL;
            (void)q4_fitq_mat_forward_f32(ctx->sess, ebase + ed->down_off, d_cap,
                                          dim, inter, g_buf, NULL, NULL, NULL, nt, use_ref, ws, y_buf);
        } else if (is_fitq2) {
            const uint32_t d_cap = (ed->down_off < ed->total_bytes) ? (ed->total_bytes - ed->down_off) : 0u;
            q4_fitq2_scratch_t *ws2 = (fxc && fxc->is_fitq2) ? fxc->fq2_ws : NULL;
            (void)q4_fitq2_mat_forward_f32(ctx->sess, ebase + ed->down_off, d_cap, ed->down_qtype,
                                           dim, inter, g_buf, NULL, NULL, NULL, 0u, nt, use_ref, ws2, y_buf);
        } else {
            q4_linear_raw_f32(ctx, ed->down_qtype, lm_d, tflags, fwht_dn, ed->fwht_seed,
                              ed->scale_exp_bias, ebase + ed->down_off, ed->down_plane_off,
                              inter, dim, g_buf, nt, step_flags, y_buf, dim);
        }
    }

    for (uint32_t i = 0u; i < nt; i++) {
        const uint32_t tok = grp->tok_idx[i];
        const float w = grp->tok_w[i];
        const float *src = y_buf + (size_t)i * dim;
        if (y_slots && slot_mask && grp->tok_slot[i] < top_k && top_k <= Q4_MOE_MAX_TOP_K) {
            const uint32_t sl = grp->tok_slot[i];
            float *dst = y_slots + ((size_t)tok * top_k + sl) * dim;
#ifdef __hexagon__
            if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && (dim & 31u) == 0u &&
                ((uintptr_t)dst & 127u) == 0u && ((uintptr_t)src & 127u) == 0u) {
                q4_hvx_scale_copy_f32(dst, src, w, dim);
            } else
#endif
            for (uint32_t d = 0u; d < dim; d++) dst[d] = w * src[d];
            slot_mask[tok] |= (uint16_t)(1u << sl);
            continue;
        }
        float *dst = y_routed + (size_t)tok * dim;
#ifdef __hexagon__
        if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
            ((uintptr_t)dst & 127u) == 0u && ((uintptr_t)src & 127u) == 0u) {
            q4_hvx_vec_axpy_f32_v81(dst, src, w, dim);
            continue;
        }
#endif
        for (uint32_t d = 0u; d < dim; d++) dst[d] += w * src[d];
    }
}

static uint64_t moe_find_static_region_va(const q4_mem_region_t *regions,
                                          uint64_t file_off, uint32_t total_bytes) {
    if (!regions) return 0ULL;
    for (uint32_t i = 0u; i < Q4_MAX_MEM_REGIONS; i++) {
        const q4_mem_region_t *r = &regions[i];
        if (!(r->flags & Q4_RGN_FLAG_VALID) || r->dsp_vaddr == 0ULL) continue;
        if (r->kind != Q4_RGN_EXPERT_CACHE && r->kind != Q4_RGN_MTP_DENSE) continue;
        if (r->file_base_off > 0ULL && file_off >= r->file_base_off &&
            (file_off - r->file_base_off) + (uint64_t)total_bytes <= r->size_bytes) {
            return r->dsp_vaddr + (file_off - r->file_base_off);
        }
    }
    return 0ULL;
}

#ifdef __hexagon__
/* Arm 22a (#431, nefon PR #9): Per-token L1D-hot fused shared_expert SwiGLU + FWHT-64 + INT8 quant!
 * Keeps each token's 2 KiB intermediate row hot in L1D across all 3 stages (0 buf_fwht_rot copy,
 * 0 extra barrier for K=1, 8T parallel across tokens for K>=2, 100% bit-exact seeded FWHT-64!). */
typedef struct {
    float       *g_buf;
    const float *u_buf;
    int8_t      *xq;
    float       *xd;
    int32_t     *xs;
    uint32_t     batch_k;
    uint32_t     inter;
    uint32_t     fwht_blk;
    uint32_t     tflags;
    uint32_t     fwht_seed;
} moe_sh_swiglu_q8_job_t;

static void moe_sh_swiglu_q8_worker(void *arg, uint32_t wid, uint32_t nw) {
    const moe_sh_swiglu_q8_job_t *j = (const moe_sh_swiglu_q8_job_t *)arg;
    const uint32_t inter = j->inter;
    const uint32_t ng    = inter >> 6;
    for (uint32_t t = wid; t < j->batch_k; t += nw) {
        float       *gt = j->g_buf + (size_t)t * inter;
        const float *ut = j->u_buf + (size_t)t * inter;
        q4_hvx_silu_mul_f32_v81(gt, ut, inter);
        if (j->fwht_blk == 64u) {
            q4_fwht64_apply_hvx(gt, inter, j->tflags, j->fwht_seed);
        }
        q4_hvx_quant_q8_g64_v81(gt, inter,
                                j->xq + (size_t)t * inter,
                                j->xd + (size_t)t * ng,
                                j->xs + (size_t)t * ng);
    }
}

static inline int moe_sh_can_fuse_swiglu_q8(const q4_engine_ctx_t *ctx,
                                            const q4_tensor_view_t *w_down,
                                            const float *g_buf, const float *u_buf,
                                            uint32_t batch_k, uint32_t inter, int use_ref) {
    return (!use_ref && ctx->act_q8_buf && ctx->act_d_buf && ctx->act_sum_buf &&
            batch_k <= ctx->act_q8_cap_k &&
            w_down->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
            w_down->k_cols == inter &&
            (inter & 127u) == 0u &&
            (w_down->fwht_block_size == 0u || w_down->fwht_block_size == 64u) &&
            (((uintptr_t)g_buf | (uintptr_t)u_buf) & 127u) == 0u);
}

static void moe_sh_fuse_swiglu_q8_run(q4_engine_ctx_t *ctx, const q4_tensor_view_t *w_down,
                                      float *g_buf, const float *u_buf,
                                      uint32_t batch_k, uint32_t inter) {
    moe_sh_swiglu_q8_job_t sj;
    sj.g_buf     = g_buf;
    sj.u_buf     = u_buf;
    sj.xq        = ctx->act_q8_buf;
    sj.xd        = ctx->act_d_buf;
    sj.xs        = ctx->act_sum_buf;
    sj.batch_k   = batch_k;
    sj.inter     = inter;
    sj.fwht_blk  = w_down->fwht_block_size;
    sj.tflags    = w_down->flags;
    sj.fwht_seed = w_down->fwht_seed;
    if (batch_k >= 2u && q4_session_n_workers(ctx->sess) > 1u) {
        q4_pool_dispatch(ctx->sess, moe_sh_swiglu_q8_worker, &sj);
    } else {
        moe_sh_swiglu_q8_worker(&sj, 0u, 1u);
    }
}
#endif

/* Arm 29a (Wave-11B): 8T-parallel shared-expert SwiGLU & sigmoid gate tail for K>=16 prefill.
 * Splits contiguous token ranges [t0, t1) across all workers (100% bit-exact vs 1T!). */
typedef struct {
    float       *g_buf;
    const float *u_buf;
    uint32_t     batch_k;
    uint32_t     inter;
    int          use_hvx;
} moe_sh_silu_mul_job_t;

static void moe_sh_silu_mul_worker(void *arg, uint32_t wid, uint32_t nw) {
    const moe_sh_silu_mul_job_t *j = (const moe_sh_silu_mul_job_t *)arg;
    if (nw == 0u || wid >= nw) return;
    const uint32_t tpw = (j->batch_k + nw - 1u) / nw;
    const uint32_t t0  = wid * tpw;
    if (t0 >= j->batch_k) return;
    const uint32_t t1 = (t0 + tpw < j->batch_k) ? (t0 + tpw) : j->batch_k;
    const uint32_t n  = (t1 - t0) * j->inter;
    float       *g = j->g_buf + (size_t)t0 * j->inter;
    const float *u = j->u_buf + (size_t)t0 * j->inter;
#ifdef __hexagon__
    if (j->use_hvx) {
        q4_hvx_silu_mul_f32_v81(g, u, n);
        return;
    }
#else
    (void)j->use_hvx;
#endif
    for (uint32_t i = 0u; i < n; i++) g[i] = moe_silu(g[i]) * u[i];
}

typedef struct {
    const void  *w_ptr;
    const float *x_in;
    float       *y_sh;
    uint32_t     batch_k;
    uint32_t     dim;
    uint8_t      mode;    /* 0=F32, 1=F16_HVX, 2=BF16_HVX */
    uint8_t      use_hvx; /* 1 when !use_ref && (dim & 31u) == 0u */
} moe_sh_gate_job_t;

static void moe_sh_gate_worker(void *arg, uint32_t wid, uint32_t nw) {
    const moe_sh_gate_job_t *j = (const moe_sh_gate_job_t *)arg;
    if (nw == 0u || wid >= nw) return;
    const uint32_t tpw = (j->batch_k + nw - 1u) / nw;
    const uint32_t t0  = wid * tpw;
    if (t0 >= j->batch_k) return;
    const uint32_t t1  = (t0 + tpw < j->batch_k) ? (t0 + tpw) : j->batch_k;
    const uint32_t dim = j->dim;
#ifdef __hexagon__
    if (j->mode == 1u || j->mode == 2u) {
        const uint16_t *wh = (const uint16_t *)j->w_ptr;
        for (uint32_t t = t0; t < t1; t++) {
            const float *xt = j->x_in + (size_t)t * dim;
            float       *yt = j->y_sh + (size_t)t * dim;
            float dot = (j->mode == 1u)
                      ? q4_hvx_dot_f16_f32_v81(wh, xt, dim)
                      : q4_hvx_dot_bf16_f32_v81(wh, xt, dim);
            float sg = moe_sigmoid(dot);
            if (((uintptr_t)yt & 127u) == 0u) q4_hvx_vec_scale_f32_v81(yt, sg, dim);
            else for (uint32_t d = 0u; d < dim; d++) yt[d] *= sg;
        }
        return;
    }
#endif
    const float *sgw = (const float *)j->w_ptr;
    for (uint32_t t = t0; t < t1; t++) {
        const float *xt = j->x_in + (size_t)t * dim;
        float       *yt = j->y_sh + (size_t)t * dim;
        float dot = 0.0f;
#ifdef __hexagon__
        if (j->use_hvx && ((uintptr_t)sgw & 127u) == 0u && ((uintptr_t)xt & 127u) == 0u) {
            dot = q4_hvx_dot_f32_f32_v81(sgw, xt, dim);
        } else
#endif
        {
            for (uint32_t d = 0u; d < dim; d++) dot += sgw[d] * xt[d];
        }
        float sg = moe_sigmoid(dot);
#ifdef __hexagon__
        if (j->use_hvx && ((uintptr_t)yt & 127u) == 0u) {
            q4_hvx_vec_scale_f32_v81(yt, sg, dim);
        } else
#endif
        {
            for (uint32_t d = 0u; d < dim; d++) yt[d] *= sg;
        }
    }
}

static void moe_eval_shared_expert(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                   const float *x_in, uint32_t batch_k,
                                   uint32_t step_flags, float *y_sh) {
    const q4_tensor_view_t *w_sg   = &ctx->layer_t[layer_id][Q4_TID_FFN_GATE_INP_SHEXP];
    const q4_tensor_view_t *w_gate = &ctx->layer_t[layer_id][Q4_TID_FFN_GATE_SHEXP];
    const q4_tensor_view_t *w_up   = &ctx->layer_t[layer_id][Q4_TID_FFN_UP_SHEXP];
    const q4_tensor_view_t *w_down = &ctx->layer_t[layer_id][Q4_TID_FFN_DOWN_SHEXP];
    const uint32_t dim   = Q4_HIDDEN_SIZE;
    const uint32_t inter = ctx->rm_hdr ? ctx->rm_hdr->shared_inter_size : Q4_SHARED_INTER;

    if (!w_gate->data || !w_up->data || !w_down->data) {
        memset(y_sh, 0, (size_t)batch_k * dim * sizeof(float));
        return;
    }

    float *g_buf = ctx->buf_moe_g;
    float *u_buf = ctx->buf_moe_u;
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    (void)use_ref;
    int did_fast_sh = 0;

#ifdef __hexagon__
    /* Arm 6: Whole-tensor overlapped srcbypass=1 VTCM uDMA for shared expert!
     * Each matrix (1,056 KiB) fits 100% WHOLE in 2,176 KiB expert_buf[0/1]; shares FWHT+Q8(x_in)
     * across gate & up and overlaps every DMA transfer with active HVX compute! */
    if (!use_ref && !ctx->dma_busy_moe && batch_k < 16u &&
        batch_k <= ctx->act_q8_cap_k && ctx->act_q8_buf &&
        w_gate->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        w_up->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        w_down->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
        w_gate->k_cols == dim && w_up->k_cols == dim && w_down->k_cols == inter &&
        w_gate->fwht_block_size == w_up->fwht_block_size &&
        w_gate->fwht_seed == w_up->fwht_seed &&
        (w_gate->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) ==
            (w_up->flags & (Q4_TFLAG_FWHT_SIGNS | Q4_TFLAG_FWHT_RUDIN_SHAPIRO)) &&
        ((uintptr_t)w_gate->data & 127u) == 0u &&
        ((uintptr_t)w_up->data & 127u) == 0u &&
        ((uintptr_t)w_down->data & 127u) == 0u) {
        q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
        const size_t gb = ((inter + 31u) >> 5) * q4_tile32_bytes(w_gate->qtype, dim);
        const size_t ub = ((inter + 31u) >> 5) * q4_tile32_bytes(w_up->qtype,   dim);
        const size_t db = ((dim   + 31u) >> 5) * q4_tile32_bytes(w_down->qtype, inter);
        if (vtcm && dma && dma->udma_enabled &&
            vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1] &&
            gb > 0u && gb <= (size_t)vtcm->moe.expert_buf_bytes &&
            ub > 0u && ub <= (size_t)vtcm->moe.expert_buf_bytes &&
            db > 0u && db <= (size_t)vtcm->moe.expert_buf_bytes) {
            int gate_dma_ok = 0;
            if (ctx->vtcm_preload.inflight &&
                ctx->vtcm_preload.src_ptr == w_gate->data &&
                ctx->vtcm_preload.vslot_idx == 0u &&
                ctx->vtcm_preload.bytes == (uint32_t)gb) {
                ctx->vtcm_preload.inflight = 0u;
                gate_dma_ok = 1;
            } else {
                q4_vtcm_preload_drain(ctx);
                gate_dma_ok = (q4_dma_copy_async_1d(dma, 0u, vtcm->moe.expert_buf[0],
                                                    w_gate->data, (uint32_t)gb, 1) == Q4_OK);
            }
            if (gate_dma_ok) {
                /* Arm 9: Keep xq/xd/xs in L1D-cached DDR (stage_vtcm=0 -> kills NG-HW-VTCM-SCALAR!),
                 * and w_down [2048x512 Q8_G64] uses fused q4_hvx_gemv_t32_q8_k512_32rows_v81! */
                const int8_t *xq_x = NULL; const float *xd_x = NULL; const int32_t *xs_x = NULL;
                q4_prepare_act_t32_g64(ctx, w_gate, x_in, batch_k, step_flags, &xq_x, &xd_x, &xs_x, 0);
                (void)q4_dma_wait_all(dma);
                int up_ok = (q4_dma_copy_async_1d(dma, 1u, vtcm->moe.expert_buf[1],
                                                  w_up->data, (uint32_t)ub, 1) == Q4_OK);
                q4_linear_vtcm_t32_prequant(ctx, w_gate, vtcm->moe.expert_buf[0], inter,
                                            xq_x, xd_x, xs_x, batch_k, step_flags, g_buf, inter);
                const uint8_t *up_ptr = w_up->data;
                if (up_ok) {
                    (void)q4_dma_wait_all(dma);
                    up_ptr = vtcm->moe.expert_buf[1];
                }
                int dn_ok = (q4_dma_copy_async_1d(dma, 0u, vtcm->moe.expert_buf[0],
                                                  w_down->data, (uint32_t)db, 1) == Q4_OK);
                q4_linear_vtcm_t32_prequant(ctx, w_up, up_ptr, inter,
                                            xq_x, xd_x, xs_x, batch_k, step_flags, u_buf, inter);
                const int8_t *xq_g = NULL; const float *xd_g = NULL; const int32_t *xs_g = NULL;
                if (moe_sh_can_fuse_swiglu_q8(ctx, w_down, g_buf, u_buf, batch_k, inter, use_ref)) {
                    /* Arm 22a: L1D-hot fused SwiGLU + FWHT-64 + Q8_G64 overlapped behind w_down uDMA! */
                    moe_sh_fuse_swiglu_q8_run(ctx, w_down, g_buf, u_buf, batch_k, inter);
                    xq_g = ctx->act_q8_buf;
                    xd_g = ctx->act_d_buf;
                    xs_g = ctx->act_sum_buf;
                } else {
                    const uint32_t n_act = batch_k * inter;
                    if (!use_ref && (n_act & 31u) == 0u &&
                        ((uintptr_t)g_buf & 127u) == 0u && ((uintptr_t)u_buf & 127u) == 0u) {
                        q4_hvx_silu_mul_f32_v81(g_buf, u_buf, n_act);
                    } else {
                        for (uint32_t i = 0u; i < n_act; i++) g_buf[i] = moe_silu(g_buf[i]) * u_buf[i];
                    }
                    q4_prepare_act_t32_g64(ctx, w_down, g_buf, batch_k, step_flags, &xq_g, &xd_g, &xs_g, 0);
                }
                const uint8_t *dn_ptr = w_down->data;
                if (dn_ok) {
                    (void)q4_dma_wait_all(dma);
                    dn_ptr = vtcm->moe.expert_buf[0];
                }
                q4_linear_vtcm_t32_prequant(ctx, w_down, dn_ptr, dim,
                                            xq_g, xd_g, xs_g, batch_k, step_flags, y_sh, dim);
                did_fast_sh = 1;
            }
        }
    }
    if (!did_fast_sh) q4_vtcm_preload_drain(ctx);
#endif
    if (!did_fast_sh) {
        q4_linear_pair_shared_x(ctx, w_gate, inter, g_buf, inter,
                                w_up, inter, u_buf, inter, x_in, batch_k, step_flags);
#ifdef __hexagon__
        if (!((step_flags & Q4_STEP_FLAG_USE_HMX) && batch_k >= 16u) &&
            ((uintptr_t)w_down->data & 127u) == 0u &&
            moe_sh_can_fuse_swiglu_q8(ctx, w_down, g_buf, u_buf, batch_k, inter, use_ref)) {
            moe_sh_fuse_swiglu_q8_run(ctx, w_down, g_buf, u_buf, batch_k, inter);
            q4_linear_t32_prequant_f32(ctx, w_down, 0u, dim,
                                       ctx->act_q8_buf, ctx->act_d_buf, ctx->act_sum_buf,
                                       batch_k, step_flags, y_sh, dim);
        } else
#endif
        {
            const uint32_t n_act = batch_k * inter;
            const int hvx_sm_ok = (!use_ref && (inter & 31u) == 0u &&
                                   ((uintptr_t)g_buf & 127u) == 0u &&
                                   ((uintptr_t)u_buf & 127u) == 0u) ? 1 : 0;
            if (batch_k >= 8u && q4_session_n_workers(ctx->sess) > 1u) {
                moe_sh_silu_mul_job_t smj = { g_buf, u_buf, batch_k, inter, hvx_sm_ok };
                q4_pool_dispatch(ctx->sess, moe_sh_silu_mul_worker, &smj);
            } else {
#ifdef __hexagon__
                if (hvx_sm_ok) {
                    q4_hvx_silu_mul_f32_v81(g_buf, u_buf, n_act);
                } else
#endif
                for (uint32_t i = 0u; i < n_act; i++) g_buf[i] = moe_silu(g_buf[i]) * u_buf[i];
            }
            q4_linear_f32(ctx, w_down, g_buf, batch_k, 0u, dim, step_flags, y_sh, dim);
        }
    }

    if (w_sg->data) {
#ifdef __hexagon__
        if (!use_ref && w_sg->fwht_block_size == 0u && w_sg->scale_exp_bias == 0 &&
            (dim & 31u) == 0u &&
            ((uintptr_t)w_sg->data & 127u) == 0u && ((uintptr_t)x_in & 127u) == 0u &&
            (w_sg->qtype == Q4_QT_F16 || w_sg->qtype == Q4_QT_BF16)) {
            moe_sh_gate_job_t gj;
            gj.w_ptr   = w_sg->data;
            gj.x_in    = x_in;
            gj.y_sh    = y_sh;
            gj.batch_k = batch_k;
            gj.dim     = dim;
            gj.mode    = (w_sg->qtype == Q4_QT_F16) ? 1u : 2u;
            gj.use_hvx = 1u;
            if (batch_k >= 4u && q4_session_n_workers(ctx->sess) > 1u) {
                q4_pool_dispatch(ctx->sess, moe_sh_gate_worker, &gj);
            } else {
                moe_sh_gate_worker(&gj, 0u, 1u);
            }
            return;
        }
#endif
        const float *sgw = (w_sg->qtype == Q4_QT_F32) ? (const float *)w_sg->data : NULL;
        float *sgw_tmp = NULL;
        if (!sgw) {
            sgw_tmp = (float *)moe_alloc_aligned_128((size_t)dim * sizeof(float));
            if (sgw_tmp) {
                q4_tensor_load_f32(w_sg, sgw_tmp, dim);
                sgw = sgw_tmp;
            }
        }
        if (sgw) {
            moe_sh_gate_job_t gj;
            gj.w_ptr   = sgw;
            gj.x_in    = x_in;
            gj.y_sh    = y_sh;
            gj.batch_k = batch_k;
            gj.dim     = dim;
            gj.mode    = 0u;
            gj.use_hvx = (!use_ref && (dim & 31u) == 0u) ? 1u : 0u;
            if (batch_k >= 4u && q4_session_n_workers(ctx->sess) > 1u) {
                q4_pool_dispatch(ctx->sess, moe_sh_gate_worker, &gj);
            } else {
                moe_sh_gate_worker(&gj, 0u, 1u);
            }
        }
        free(sgw_tmp);
    }
}

/* ============================================================================
 * Arm 21a (§1): Persistent Layer-MoE FITQ Sub-Megakernel (moe_fitq_layer_pipe_worker)
 *   - Collapses ALL hit FITQ experts of layer L into ONE q4_pool_dispatch (40/step:
 *     -600 barriers @ K=1, -3,800 @ K=8 verify!).
 *   - 4-stage zero-bubble schedule: 8T gate+up -> parallel reduce/epilogue + down meta
 *     copy -> parallel SwiGLU+FWHT512+quant (ALL nt=1..64 via t0+=step!) -> 8T down ->
 *     4-way parallel band epilogue+rot_out-128+y_slots store overlapped with wid==0
 *     early hi+2 uDMA kick into dead vslot[cur] & hi+1 meta pre-copy!
 *   - 0 extra VTCM bytes (uses existing 2 x 2,176 KiB expert_buf[0/1]); 0 scalar VTCM;
 *     0 per-layer malloc/free (lives in pre-allocated ctx->buf_fitq_pipe_ws).
 * ========================================================================== */
typedef struct __attribute__((aligned(128))) moe_fitq_meta_s {
    q4_fitq_mat_hdr_t hg;                      /* 128 B */
    q4_fitq_mat_hdr_t hu;                      /* 128 B */
    q4_fitq_mat_hdr_t hd;                      /* 128 B */
    uint16_t          gsrow[512];              /* 1,024 B (128B aligned) */
    uint16_t          usrow[512];              /* 1,024 B (128B aligned) */
    uint16_t          dsrow[2048];             /* 4,096 B (128B aligned) */
    uint8_t           g_insign[256];           /* 256 B (128B aligned) */
    uint8_t           u_insign[256];           /* 256 B (128B aligned) */
    uint8_t           gos[128];                /* 128 B (64 B payload, 128B aligned) */
    uint8_t           uos[128];                /* 128 B (64 B payload, 128B aligned) */
    uint8_t           d_insign[128];           /* 128 B (64 B payload, 128B aligned) */
    uint8_t           d_outsign[256];          /* 256 B (128B aligned) */
    uint32_t          g_nw, u_nw, d_nw;
    uint8_t           has_g_in, has_gos, has_uos, has_d_in, has_d_out;
    uint8_t           gu_ok, dn_ok, gu_cache_match, u8_cache_match;
    uint8_t           pad_m[107];
} moe_fitq_meta_t;

/* Wave 3B (M1 + M2): 1x/layer pre-FWHT-512 + U8 activation cache in idle ctx->buf_qkvz
 * (<= 4.02 MiB for s_tok <= 2048; persisted across hit + miss waves in q4_moe_layer_pass_b_csr_ex)
 * plus stationary down activation scratch (<= 1.02 MiB for nt > 64!). */
typedef struct {
    uint8_t      *u8_all;       /* [s_tok, 2048] U8 activations (128B aligned) */
    float        *sx_all;       /* [s_tok] FP32 scale */
    int32_t      *sum_all;      /* [s_tok] int32 sum_a8 */
    float        *l2_all;       /* [s_tok] FP32 l2_a */
    uint8_t      *dn_u8_all;    /* [s_tok, 512] U8 down activations for M2 stationary nt > 64 */
    float        *dn_sx_all;    /* [s_tok] FP32 down scale */
    float        *dn_dc_all;    /* [s_tok] FP32 down dc */
    uint32_t      dn_cap_toks;  /* max tokens supported in dn_u8_all */
    uint32_t      s_tok;
    const float  *x_in_ptr;
    uint16_t      rot_in;
    uint16_t      has_signs;
    uint8_t       in_signs[256];
    int           valid;        /* 1 once populated for current layer */
    int           can_populate; /* 1 if buf_qkvz slice is valid & non-aliasing */
    int           persist_layer;/* 1 inside q4_moe_layer_pass_b_csr_ex across miss waves */
} moe_layer_u8_cache_t;

typedef struct moe_fitq_layer_pipe_s moe_fitq_layer_pipe_t;
typedef struct {
    const moe_fitq_layer_pipe_t *p;
    const uint8_t               *act_base;
    const uint8_t               *wgt_base;
    uint8_t                     *out_base;
    const uint32_t              *bias_base;
    uint32_t                     n_m32;
    uint32_t                     k_cols;
    uint32_t                     n_bands;        /* 1 (gate/up) or 4 (batched down!) */
    size_t                       wgt_tile_bytes;
    int                          use_w8a8;
} moe_fitq_hmx_arg_t;

struct __attribute__((aligned(128))) moe_fitq_layer_pipe_s {
    q4_engine_ctx_t        *ctx;
    q4_dma_ctx_t           *dma;
    uint8_t                *vslot[2];
    uint32_t                vslot_bytes;
    const q4_expert_desc_t *layer_ed;
    const moe_group_t      *groups;
    const uint16_t         *hit_list;
    uint32_t                n_hits;
    const float            *x_in;
    uint32_t                batch_k;
    uint32_t                top_k;
    int                     can_udma;
    int                     use_hvx_base;
    /* Pre-allocated DDR buffers inside moe_fitq_pipe_ws_t (0 scalar VTCM!) */
    q4_fitq_scratch_t      *fq_ws;
    moe_fitq_meta_t        *meta;              /* meta[2] */
    float                  *tmp_band;          /* [4, 512] f32 */
    int8_t                 *gu_xq_all;         /* [Q4_MAX_BATCH_K, 2048] i8 */
    float                  *gu_sc_all;         /* [Q4_MAX_BATCH_K] f32 */
    int32_t                *gu_sum_all;        /* [Q4_MAX_BATCH_K] i32 */
    int8_t                 *gu_xq_strip;       /* [4, 2048] i8 */
    uint8_t                *cached_gu_signs;   /* [256] */
    uint8_t                *fallback_mask;     /* [Q4_NUM_EXPERTS] */
    float                  *g_buf;             /* ctx->buf_moe_g */
    float                  *u_buf;             /* ctx->buf_moe_u */
    float                  *y_routed;
    float                  *y_slots;
    uint16_t               *slot_mask;
    float                   gu_sc_strip[4];
    int32_t                 gu_sum_strip[4];
    float                   dn_sc_strip[4];
    int32_t                 dn_sum_strip[4];
    uint16_t                cached_rot_in;
    uint16_t                cached_has_signs;
    int                     cached_valid;
    int                     need_layer_quant;
    int                     cur_in_vtcm[2];
    uint64_t                dma_wait_cyc;
    uint64_t                ddr_bytes;
    /* Wave-13 (Arm 31a, Harmony V5-B) + Wave 3B (M1 + M2): Zero-Transpose FITQ -> W8A8/W8A16
     * Deep-HMX (M >= 6, W8A8 >= 17, stationary weights for nt > 64, 8 barriers/chunk!).
     * VTCM region lives in vtcm->moe.x_moe (+4,352..+6,792 KiB = 2,440 KiB, 100% disjoint
     * from vslot[0..1]); DDR scratch lives inside ctx->buf_fwht_rot (< 88 KiB, 0 malloc!). */
    int                     use_hmx_moe;
    int                     has_w8a8_expert;
    int                     need_u8_layer_quant;
    moe_layer_u8_cache_t   *u8c;
    uint8_t                *hmx_act_crot[2];   /* 2 x 128 KiB */
    uint8_t                *hmx_wgt_crot[2];   /* 2 x 1,024 KiB (slot 1 also holds down bias+out!) */
    uint8_t                *hmx_out_crot[2];   /* 2 x 64 KiB */
    uint32_t               *hmx_bias_buf[2];   /* 2 x 8 KiB */
    int32_t                *hmx_sum_w_part[2]; /* 2 x [8, 512] i32 */
    uint32_t               *hmx_l2_w_part[2];  /* 2 x [8, 512] u32 */
    float                  *hmx_sc_dc[4];      /* 4 x [16, 64] f32 (gate/up or 4 down bands!) */
    uint32_t               *hmx_srow_h32_w;    /* [8, 32] u32 */
    float                  *hmx_sx_m[2];       /* 2 x [64] f32 ping-pong */
    int32_t                *hmx_sum_a_m[2];    /* 2 x [64] i32 ping-pong */
    float                  *hmx_dc_g[2];       /* 2 x [64] f32 ping-pong */
    float                  *hmx_dc_u[2];       /* 2 x [64] f32 ping-pong */
    float                  *hmx_dc_d[2];       /* 2 x [64] f32 ping-pong */
    float                  *hmx_w_max_l2;      /* [16] f32 */
    int                     hmx_err;
    moe_fitq_hmx_arg_t      hmx_args[2];
    /* Wave-13B (Arm 31b, Two-Pass Pass B): Flat uint16_t CSR (s_tok = 1..2048, 0 u8 overflow!) */
    int                     csr_mode;
    const uint32_t         *csr_off;      /* [n_exp + 1] prefix sums */
    const uint16_t         *csr_tok_idx;  /* [total_pairs] token IDs in [0..s_tok-1] */
    const float            *csr_w;        /* [total_pairs] routing weights */
    /* Wave 2B-3B (MobiInfer#217): Cache-line-isolated dynamic tile-stealing cursors (M >= 16) */
    struct __attribute__((aligned(64))) { uint32_t v; } dyn_gate[2];
    struct __attribute__((aligned(64))) { uint32_t v; } dyn_up[2];
    struct __attribute__((aligned(64))) { uint32_t v; } dyn_dn[2];
    q4_submk_barrier_t      bar;
};

static inline uint32_t moe_pipe_grp_nt(const moe_fitq_layer_pipe_t *p, const moe_group_t *grp) {
    return p->csr_mode
         ? (p->csr_off[grp->expert_id + 1u] - p->csr_off[grp->expert_id])
         : (uint32_t)grp->n_toks;
}

static inline uint32_t moe_pipe_grp_tok(const moe_fitq_layer_pipe_t *p,
                                        const moe_group_t *grp, uint32_t idx) {
    return p->csr_mode
         ? (uint32_t)p->csr_tok_idx[p->csr_off[grp->expert_id] + idx]
         : (uint32_t)grp->tok_idx[idx];
}

static inline float moe_pipe_grp_w(const moe_fitq_layer_pipe_t *p,
                                   const moe_group_t *grp, uint32_t idx) {
    return p->csr_mode
         ? p->csr_w[p->csr_off[grp->expert_id] + idx]
         : grp->tok_w[idx];
}

typedef struct __attribute__((aligned(128))) moe_fitq_pipe_ws_s {
    moe_fitq_layer_pipe_t pipe;
    moe_layer_u8_cache_t  u8c;
    q4_fitq_scratch_t     fq_ws;
    moe_fitq_meta_t       meta[2];
    float                 tmp_band[4u * 512u];
    int8_t                gu_xq_strip[4u * 2048u];
    uint8_t               cached_gu_signs[256u];
    uint8_t               fallback_mask[Q4_NUM_EXPERTS];
    int8_t                gu_xq_all[Q4_MAX_BATCH_K * 2048u];
    float                 gu_sc_all[Q4_MAX_BATCH_K];
    int32_t               gu_sum_all[Q4_MAX_BATCH_K];
} moe_fitq_pipe_ws_t;

static void moe_fitq_load_gu_meta(const uint8_t *ebase, const q4_expert_desc_t *ed,
                                  const moe_fitq_layer_pipe_t *p, moe_fitq_meta_t *m) {
    m->gu_ok = 0u;
    m->dn_ok = 0u;
    m->gu_cache_match = 0u;
    m->u8_cache_match = 0u;
    if (!ebase || !ed || ed->gate_off >= ed->total_bytes || ed->up_off >= ed->total_bytes) return;
    const uint32_t g_cap = ed->total_bytes - ed->gate_off;
    const uint32_t u_cap = ed->total_bytes - ed->up_off;
    const uint8_t *g_base = ebase + ed->gate_off;
    const uint8_t *u_base = ebase + ed->up_off;
    if (q4_fitq_read_validate_hdr(g_base, g_cap, 512u, 2048u, &m->hg) != Q4_OK) return;
    if (q4_fitq_read_validate_hdr(u_base, u_cap, 512u, 2048u, &m->hu) != Q4_OK) return;
    if (m->hg.rot_in != m->hu.rot_in || (m->hg.rot_in != 512u && m->hg.rot_in != 128u)) return;
    const uint8_t hsg = (m->hg.flags & Q4_FITQ_FLAG_IN_SIGNS) ? 1u : 0u;
    const uint8_t hsu = (m->hu.flags & Q4_FITQ_FLAG_IN_SIGNS) ? 1u : 0u;
    if (hsg != hsu) return;
    m->has_g_in = hsg;
    if (hsg) {
        q4_fitq_copy_section_safe(m->g_insign, g_base, m->hg.insign_off, 256u, g_cap);
        q4_fitq_copy_section_safe(m->u_insign, u_base, m->hu.insign_off, 256u, u_cap);
        if (memcmp(m->g_insign, m->u_insign, 256u) != 0) return;
    }
    q4_fitq_copy_section_safe(m->gsrow, g_base, m->hg.srow_off, 1024u, g_cap);
    q4_fitq_copy_section_safe(m->usrow, u_base, m->hu.srow_off, 1024u, u_cap);
    m->has_gos = (m->hg.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? 1u : 0u;
    m->has_uos = (m->hu.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? 1u : 0u;
    if (m->has_gos) q4_fitq_copy_section_safe(m->gos, g_base, m->hg.outsign_off, 64u, g_cap);
    if (m->has_uos) q4_fitq_copy_section_safe(m->uos, u_base, m->hu.outsign_off, 64u, u_cap);
    m->g_nw = q4_fitq_tile_words_u32(m->hg.code_id);
    m->u_nw = q4_fitq_tile_words_u32(m->hu.code_id);
    if (m->g_nw == 0u || m->u_nw == 0u) return;
    m->gu_ok = 1u;
    if (p->cached_valid && p->cached_rot_in == m->hg.rot_in &&
        p->cached_has_signs == (uint16_t)hsg &&
        (!hsg || memcmp(p->cached_gu_signs, m->g_insign, 256u) == 0)) {
        m->gu_cache_match = 1u;
    }
    /* Wave 3B (M1): Dynamic runtime memcmp check against layer-cached U8 in_signs! */
    if (p->u8c && p->u8c->valid && p->u8c->rot_in == m->hg.rot_in &&
        p->u8c->has_signs == (uint16_t)hsg &&
        (!hsg || memcmp(p->u8c->in_signs, m->g_insign, 256u) == 0)) {
        m->u8_cache_match = 1u;
    }
}

static void moe_fitq_load_dn_meta(const uint8_t *ebase, const q4_expert_desc_t *ed,
                                  moe_fitq_meta_t *m) {
    m->dn_ok = 0u;
    if (!ebase || !ed || ed->down_off >= ed->total_bytes) return;
    const uint32_t d_cap = ed->total_bytes - ed->down_off;
    const uint8_t *d_base = ebase + ed->down_off;
    if (q4_fitq_read_validate_hdr(d_base, d_cap, 2048u, 512u, &m->hd) != Q4_OK) return;
    /* Band-local rot_out requires rot_out <= 512 (Q4 FITQ uses 128 or 1). */
    if (m->hd.rot_out > 512u) return;
    m->d_nw = q4_fitq_tile_words_u32(m->hd.code_id);
    if (m->d_nw == 0u) return;
    q4_fitq_copy_section_safe(m->dsrow, d_base, m->hd.srow_off, 4096u, d_cap);
    m->has_d_in  = (m->hd.flags & Q4_FITQ_FLAG_IN_SIGNS)  ? 1u : 0u;
    m->has_d_out = (m->hd.flags & Q4_FITQ_FLAG_OUT_SIGNS) ? 1u : 0u;
    if (m->has_d_in)  q4_fitq_copy_section_safe(m->d_insign,  d_base, m->hd.insign_off,   64u, d_cap);
    if (m->has_d_out) q4_fitq_copy_section_safe(m->d_outsign, d_base, m->hd.outsign_off, 256u, d_cap);
    m->dn_ok = 1u;
}

static inline void moe_fitq_quant_one_tok(const float *xt, uint16_t rot_in,
                                          const uint8_t *in_signs, float *xrot_tmp,
                                          int8_t *xq_dst, float *sc_dst, int32_t *sum_dst,
                                          int use_hvx) {
#ifdef __hexagon__
    if (use_hvx && rot_in == 512u &&
        (((uintptr_t)xt | (uintptr_t)xrot_tmp | (uintptr_t)xq_dst) & 127u) == 0u) {
        q4_hvx_fwht512_quant_i8_sum_v81(xt, in_signs, 4u, xrot_tmp, xq_dst, sc_dst, sum_dst);
        return;
    }
#else
    (void)use_hvx;
#endif
    memcpy(xrot_tmp, xt, 2048u * sizeof(float));
    q4_fitq_rot_in_inplace(xrot_tmp, 2048u, rot_in, in_signs);
    q4_hvx_quant_vec_i8_sum(xrot_tmp, 2048u, xq_dst, sc_dst, sum_dst);
}

static inline void moe_fitq_handoff_next(moe_fitq_layer_pipe_t *p, uint32_t hi,
                                         uint32_t cur, uint32_t nxt) {
    if (hi + 1u >= p->n_hits) return;
#ifdef __hexagon__
    /* Wave 1K/150 2A-2: vslot[cur] is 100% dead post-Barrier D — dmlink g[hi+2] onto
     * in-flight slot[nxt] BEFORE waiting ONLY for slot[nxt] (continuous 75 GB/s stream!). */
    const int nxt_inflight = p->cur_in_vtcm[nxt];
    p->cur_in_vtcm[cur] = 0;
    if (hi + 2u < p->n_hits && p->dma && p->can_udma) {
        const moe_group_t *g2 = &p->groups[p->hit_list[hi + 2u]];
        const q4_expert_desc_t *ed2 = &p->layer_ed[g2->expert_id];
        if (g2->ddr_va != 0ULL && ed2->total_bytes <= p->vslot_bytes) {
            int lrc = nxt_inflight
                ? q4_dma_link_1d_va64(p->dma, nxt, cur, p->vslot[cur],
                                      g2->ddr_va, ed2->total_bytes, 1)
                : q4_dma_copy_async_1d_va64(p->dma, cur, p->vslot[cur],
                                            g2->ddr_va, ed2->total_bytes, 1);
            if (lrc == Q4_OK) {
                p->cur_in_vtcm[cur] = 1;
            } else if (q4_va_is_ext40(g2->ddr_va)) {
                q4_submk_barrier_set_err(&p->bar, Q4_ERR_MISS_IO_FAIL);
                return;
            }
        }
    }
    if (nxt_inflight && p->dma) {
        uint64_t dw0 = q4_read_pcycles();
        (void)q4_dma_wait_slot(p->dma, nxt);
        p->dma_wait_cyc += q4_read_pcycles() - dw0;
    }
#endif
    const moe_group_t *g1 = &p->groups[p->hit_list[hi + 1u]];
    const q4_expert_desc_t *ed1 = &p->layer_ed[g1->expert_id];
    const uint8_t *eb1 = p->cur_in_vtcm[nxt] ? p->vslot[nxt] : g1->ddr_ptr;
    if (!eb1) {
        q4_submk_barrier_set_err(&p->bar, Q4_ERR_MISS_IO_FAIL);
        return;
    }
    moe_fitq_load_gu_meta(eb1, ed1, p, &p->meta[nxt]);
}

/* ============================================================================
 * Wave-13 (Arm 31a, Harmony V5-B): Zero-Transpose FITQ -> W8A16 Deep-HMX MoE
 *   - Handles ALL 4 FITQ expert codes (t2=0, t2p5=1, t3=2, t4=3) including mixed
 *     gate/up/down code combinations inside the same expert!
 *   - Triggered strictly at prefill (batch_k >= 16, USE_HMX, !REF_C) for experts
 *     with nt >= 5 tokens (nt <= 4 & all decode batch_k < 16 stay on HVX k4 ->
 *     0.0% decode regression!).
 *   - VTCM: [4,352 .. 6,792 KiB) = 2,440 KiB inside vtcm->moe.x_moe (100% disjoint
 *     from ping-pong uDMA40 expert_buf[0..1] at [0 .. 4,352 KiB)!).
 *   - DDR: 192 KiB inside existing ctx->buf_fwht_rot (>= 512 KiB @ K >= 16),
 *     plus ctx->buf_moe_g and ctx->worker_dq (0 extra CDSP heap, 0 per-layer malloc!).
 * ============================================================================ */
static inline float moe_fitq_hmx_dc_coeff(const q4_fitq_mat_hdr_t *h) {
    const float q_center = (h->code_id == 3u) ? 29.0f : 128.0f;
    return (q_center - (float)h->c256 * (1.0f / 256.0f)) * (1.0f / 256.0f);
}

#ifndef __hexagon__
static void moe_fitq_hmx_quant_act_u16_host(const float *src_f32, uint32_t k_cols,
                                            uint16_t *dst_u16, float *sx_out,
                                            int32_t *sum_a16_out, float *l2_a_out) {
    float amax = 0.0f;
    for (uint32_t c = 0u; c < k_cols; ++c) {
        float a = fabsf(src_f32[c]);
        if (a > amax) amax = a;
    }
    *sx_out = amax * (256.0f / 32767.0f);
    if (!(amax > 0.0f)) {
        for (uint32_t c = 0u; c < k_cols; ++c) dst_u16[c] = 0x8000u;
        *sum_a16_out = 0;
        *l2_a_out = 0.0f;
        return;
    }
    const float inv = 32767.0f / amax;
    int32_t sum_a = 0;
    float l2_a = 0.0f;
    for (uint32_t c = 0u; c < k_cols; ++c) {
        int32_t q = (int32_t)nearbyintf(src_f32[c] * inv);
        if (q >  32767) q =  32767;
        if (q < -32767) q = -32767;
        dst_u16[c] = (uint16_t)((uint32_t)q ^ 0x8000u);
        sum_a += q;
        float qf = (float)q * (1.0f / 256.0f);
        l2_a += qf * qf;
    }
    *sum_a16_out = sum_a;
    *l2_a_out = l2_a;
}

static void moe_fitq_hmx_unpack_crot_host(const uint32_t *tiles_slice,
                                          uint8_t code_id, uint32_t nw_tile,
                                          int8_t *wgt_base,
                                          uint32_t kt0, uint32_t kt_cnt, uint32_t n_kt_tot,
                                          int32_t *sum_w_512, uint32_t *l2_w_512) {
    const uint32_t k_cols = n_kt_tot << 4;
    const int32_t  q_center = (code_id == 3u) ? 29 : 128;
    const size_t   kt_u32 = (size_t)nw_tile * 32u;
    memset(sum_w_512, 0, 512u * sizeof(int32_t));
    memset(l2_w_512, 0, 512u * sizeof(uint32_t));
    uint8_t tile_u8[256] = {0};
    for (uint32_t kt = 0u; kt < kt_cnt; ++kt) {
        const uint32_t *tk = tiles_slice + (size_t)kt * kt_u32;
        const uint32_t c0  = (kt0 + kt) << 4;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            if (fitq_decode_tile32_lane(tk, lane, (fitq_code_id_t)code_id, tile_u8, NULL) != 0) {
                for (uint32_t zi = 0u; zi < 256u; ++zi) tile_u8[zi] = 0u;
            }
            for (uint32_t tr = 0u; tr < 16u; ++tr) {
                int8_t *dst = wgt_base + ((size_t)tr * 32u + lane) * k_cols + c0;
                int32_t sw = 0;
                uint32_t l2 = 0u;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    int32_t qs = (int32_t)tile_u8[tr * 16u + c] - q_center;
                    dst[c] = (int8_t)qs;
                    sw += qs;
                    l2 += (uint32_t)(qs * qs);
                }
                sum_w_512[tr * 32u + lane] += sw;
                l2_w_512[tr * 32u + lane]  += l2;
            }
        }
    }
}

static void moe_fitq_hmx_build_bias_w8a16_host(uint32_t *bias_64,
                                               const int32_t *sum_w_32,
                                               const uint32_t *l2_w_32,
                                               const uint32_t *srow_h32,
                                               float *sc_dc_64,
                                               const float *params_2) {
    const float c_norm = params_2[0];
    const float unit   = params_2[1];
    for (uint32_t c = 0u; c < 32u; ++c) {
        float sqrt_l2 = (l2_w_32[c] > 0u) ? sqrtf((float)l2_w_32[c]) : 0.0f;
        float f = c_norm * sqrt_l2 + 6.0f;
        uint32_t fb;
        memcpy(&fb, &f, 4);
        int32_t p = (int32_t)(fb >> 23) - 141;
        if (p < 0)  p = 0;
        if (p > 15) p = 15;
        uint32_t pu = (uint32_t)p;
        bias_64[c] = (16u - pu) << 10;
        int32_t half_r = (int32_t)((1u << pu) >> 1);
        uint32_t ub = (32768u << pu) + (uint32_t)half_r - ((uint32_t)sum_w_32[c] << 7);
        bias_64[32u + c] = ub;
        float sr = q4_f16_to_f32_bits((uint16_t)(srow_h32[c] & 0xFFFFu));
        float dc_eff = sr * unit;
        sc_dc_64[c]       = dc_eff * (float)(1u << pu);
        sc_dc_64[32u + c] = dc_eff;
    }
}

static void moe_fitq_hmx_gemm_32xK_w8a16_host(const uint16_t *act_32xK,
                                              const int8_t *wgt_32xK,
                                              uint16_t *out_u16_2k,
                                              const uint32_t *bias_64,
                                              uint32_t k_cols) {
    for (uint32_t r = 0u; r < 32u; ++r) {
        const uint16_t *ar = act_32xK + (size_t)r * k_cols;
        const uint32_t rp  = r >> 1;
        const uint32_t odd = r & 1u;
        for (uint32_t c = 0u; c < 32u; ++c) {
            const int8_t *wc = wgt_32xK + (size_t)c * k_cols;
            int64_t acc = 0;
            for (uint32_t k = 0u; k < k_cols; ++k) {
                acc += (int64_t)ar[k] * (int64_t)wc[k];
            }
            const uint32_t p  = 16u - (bias_64[c] >> 10);
            const int32_t  ib = (int32_t)bias_64[32u + c];
            int64_t v = (acc >> 8) + (int64_t)ib;
            int64_t q = v >> p;
            if (q < 0)     q = 0;
            if (q > 65535) q = 65535;
            out_u16_2k[rp * 64u + c * 2u + odd] = (uint16_t)q;
        }
    }
}

static void moe_fitq_hmx_epi_w8a16_rowpair_host(const uint16_t *out_rp_tr0,
                                                const float *sc_dc_band,
                                                const float *sx_pair,
                                                const float *dc_pair,
                                                float *dst_swz_2) {
    for (uint32_t tr = 0u; tr < 16u; ++tr) {
        const uint16_t *op     = out_rp_tr0 + (size_t)tr * 1024u;
        const float    *sc_eff = sc_dc_band + (size_t)tr * 64u;
        const float    *dc_eff = sc_eff + 32u;
        float          *d0     = dst_swz_2 + (size_t)tr * 32u;
        float          *d1     = dst_swz_2 + 512u + (size_t)tr * 32u;
        for (uint32_t c = 0u; c < 32u; ++c) {
            float v0 = (float)((int32_t)op[c * 2u + 0u] - 32768);
            float v1 = (float)((int32_t)op[c * 2u + 1u] - 32768);
            d0[c] = (v0 * sc_eff[c] + dc_pair[0] * dc_eff[c]) * sx_pair[0];
            d1[c] = (v1 * sc_eff[c] + dc_pair[1] * dc_eff[c]) * sx_pair[1];
        }
    }
}

static void moe_fitq_hmx_quant_act_u8_host(const float *src_f32, uint32_t k_cols,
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
        *l2_a_out   = 0.0f;
        return;
    }
    const float inv = 127.0f / amax;
    int32_t sum_a = 0;
    int32_t l2_i  = 0;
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

static void moe_fitq_hmx_build_bias_w8a8_host(uint32_t *bias_512b, const int32_t *sum_w_32,
                                              const uint32_t *l2_w_32, const uint32_t *srow_h32,
                                              float *sc_dc_64, const float *params_2) {
    const float c_norm = params_2[0];
    const float unit   = params_2[1];
    for (uint32_t c = 0u; c < 32u; ++c) {
        float sqrt_l2 = (l2_w_32[c] > 0u) ? sqrtf((float)l2_w_32[c]) : 0.0f;
        float f = c_norm * sqrt_l2 + 6.0f;
        uint32_t fb;
        memcpy(&fb, &f, 4);
        int32_t p = (int32_t)(fb >> 23) - 141;
        if (p < 0)  p = 0;
        if (p > 15) p = 15;
        uint32_t pu = (uint32_t)p;
        uint32_t half_r = (1u << pu) >> 1;
        uint32_t ub = (32768u << pu) + half_r - ((uint32_t)sum_w_32[c] << 7);
        bias_512b[0u  + c] = (16u - pu) << 10;
        bias_512b[32u + c] = ub;
        bias_512b[64u + c] = (24u - pu) << 10;
        bias_512b[96u + c] = ub;
        float sr = q4_f16_to_f32_bits((uint16_t)(srow_h32[c] & 0xFFFFu));
        float dc_eff = sr * unit;
        sc_dc_64[c]       = dc_eff * (float)(1u << pu);
        sc_dc_64[32u + c] = dc_eff;
    }
}

static void moe_fitq_hmx_gemm_64x64_k_u8s8_dual_host(const uint8_t *act_64xK,
                                                     const int8_t *wgt_Kx64,
                                                     uint8_t *out_8k,
                                                     const uint32_t *bias_1k,
                                                     uint32_t k_cols) {
    for (uint32_t half = 0u; half < 2u; ++half) {
        const int8_t   *wgt = wgt_Kx64 + (size_t)half * 32u * k_cols;
        const uint32_t *bh  = bias_1k  + (size_t)half * 128u;
        uint8_t        *ohi = out_8k   + (size_t)half * 4096u;
        uint8_t        *olo = ohi + 2048u;
        for (uint32_t r = 0u; r < 64u; ++r) {
            const uint8_t *ar = act_64xK + (size_t)r * k_cols;
            const uint32_t q  = r >> 2;
            const uint32_t s  = r & 3u;
            for (uint32_t c = 0u; c < 32u; ++c) {
                const int8_t *wc = wgt + (size_t)c * k_cols;
                int32_t acc = 0;
                for (uint32_t k = 0u; k < k_cols; ++k) {
                    acc += (int32_t)ar[k] * (int32_t)wc[k];
                }
                const uint32_t p  = 16u - (bh[c] >> 10);
                const int32_t  ib = (int32_t)bh[32u + c];
                int64_t v = ((int64_t)acc + (int64_t)ib) >> p;
                if (v < 0)     v = 0;
                if (v > 65535) v = 65535;
                ohi[q * 128u + s * 32u + c] = (uint8_t)((uint32_t)v >> 8);
                olo[q * 128u + s * 32u + c] = (uint8_t)((uint32_t)v & 0xFFu);
            }
        }
    }
}

static void moe_fitq_hmx_epi_w8a8_quad_host(const uint8_t *out_q_tr0,
                                            const float *sc_dc_band,
                                            const float *sx_quad,
                                            const float *dc_quad,
                                            float *dst_swz_4) {
    for (uint32_t tr = 0u; tr < 16u; ++tr) {
        const uint8_t *ohi    = out_q_tr0 + (size_t)tr * 4096u;
        const uint8_t *olo    = ohi + 2048u;
        const float   *sc_eff = sc_dc_band + (size_t)tr * 64u;
        const float   *dc_eff = sc_eff + 32u;
        for (uint32_t s = 0u; s < 4u; ++s) {
            float *d = dst_swz_4 + (size_t)s * 512u + (size_t)tr * 32u;
            for (uint32_t c = 0u; c < 32u; ++c) {
                uint32_t u16 = ((uint32_t)ohi[s * 32u + c] << 8) | (uint32_t)olo[s * 32u + c];
                float v = (float)((int32_t)u16 - 32768);
                d[c] = (v * sc_eff[c] + dc_quad[s] * dc_eff[c]) * sx_quad[s];
            }
        }
    }
}

static void moe_fitq_hvx_deswizzle_512_host(const float *src_swz, float *dst_512) {
    for (uint32_t r = 0u; r < 16u; ++r) {
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            dst_512[lane * 16u + r] = src_swz[r * 32u + lane];
        }
    }
}
#endif

#ifdef __hexagon__
static void moe_fitq_hmx_cb(void *arg) {
    const moe_fitq_hmx_arg_t *ha = (const moe_fitq_hmx_arg_t *)arg;
    const uint32_t n_m32          = ha->n_m32;
    const uint32_t k_cols         = ha->k_cols;
    const uint32_t n_bands        = ha->n_bands;
    const size_t   wgt_tile_bytes = ha->wgt_tile_bytes;
    const uint8_t *ac0            = ha->act_base;
    if (ha->use_w8a8) {
        for (uint32_t b = 0u; b < n_bands; ++b) {
            const uint8_t  *wb = ha->wgt_base  + (size_t)b * 262144u;
            uint8_t        *ob = ha->out_base  + (size_t)b * 65536u;
            const uint32_t *bb = ha->bias_base + (size_t)b * 2048u;
            for (uint32_t mi = 0u; mi < n_m32; ++mi) {
                const uint8_t *ac = (mi == 0u) ? ac0 : ha->p->hmx_act_crot[mi];
                uint8_t *om = ob + (size_t)mi * 65536u;
                for (uint32_t tp = 0u; tp < 8u; ++tp) {
                    q4_hmx_gemm_64x64_k_u8s8_dual_v81(
                        ac,
                        wb + (size_t)(tp * 2u) * wgt_tile_bytes,
                        om + (size_t)tp * 8192u,
                        bb + (size_t)tp * 256u,
                        k_cols);
                }
            }
        }
        return;
    }
    for (uint32_t b = 0u; b < n_bands; ++b) {
        const uint8_t  *wb = ha->wgt_base  + (size_t)b * 262144u;
        uint8_t        *ob = ha->out_base  + (size_t)b * 65536u;
        const uint32_t *bb = ha->bias_base + (size_t)b * 2048u;
        for (uint32_t mi = 0u; mi < n_m32; ++mi) {
            const uint8_t *ac = (mi == 0u) ? ac0 : ha->p->hmx_act_crot[mi];
            uint8_t *om = ob + (size_t)mi * 16u * 2048u;
            for (uint32_t tr = 0u; tr < 16u; ++tr) {
                q4_hmx_gemm_32xK_w8a16_v81(
                    ac,
                    wb + (size_t)tr * wgt_tile_bytes,
                    om + (size_t)tr * 2048u,
                    bb + (size_t)tr * 64u,
                    k_cols);
            }
        }
    }
}
#else
static void moe_fitq_hmx_run_host(const moe_fitq_hmx_arg_t *ha) {
    const uint32_t n_m32          = ha->n_m32;
    const uint32_t k_cols         = ha->k_cols;
    const uint32_t n_bands        = ha->n_bands;
    const size_t   wgt_tile_bytes = ha->wgt_tile_bytes;
    const uint8_t *ac0            = ha->act_base;
    if (ha->use_w8a8) {
        for (uint32_t b = 0u; b < n_bands; ++b) {
            const uint8_t  *wb = ha->wgt_base  + (size_t)b * 262144u;
            uint8_t        *ob = ha->out_base  + (size_t)b * 65536u;
            const uint32_t *bb = ha->bias_base + (size_t)b * 2048u;
            for (uint32_t mi = 0u; mi < n_m32; ++mi) {
                const uint8_t *ac = (mi == 0u) ? ac0 : ha->p->hmx_act_crot[mi];
                uint8_t *om = ob + (size_t)mi * 65536u;
                for (uint32_t tp = 0u; tp < 8u; ++tp) {
                    moe_fitq_hmx_gemm_64x64_k_u8s8_dual_host(
                        ac,
                        (const int8_t *)(wb + (size_t)(tp * 2u) * wgt_tile_bytes),
                        om + (size_t)tp * 8192u,
                        bb + (size_t)tp * 256u,
                        k_cols);
                }
            }
        }
        return;
    }
    for (uint32_t b = 0u; b < n_bands; ++b) {
        const uint8_t  *wb = ha->wgt_base  + (size_t)b * 262144u;
        uint8_t        *ob = ha->out_base  + (size_t)b * 65536u;
        const uint32_t *bb = ha->bias_base + (size_t)b * 2048u;
        for (uint32_t mi = 0u; mi < n_m32; ++mi) {
            const uint16_t *ac = (const uint16_t *)((mi == 0u) ? ac0 : ha->p->hmx_act_crot[mi]);
            uint16_t *om = (uint16_t *)(ob + (size_t)mi * 16u * 2048u);
            for (uint32_t tr = 0u; tr < 16u; ++tr) {
                moe_fitq_hmx_gemm_32xK_w8a16_host(
                    ac,
                    (const int8_t *)(wb + (size_t)tr * wgt_tile_bytes),
                    om + (size_t)tr * 1024u,
                    bb + (size_t)tr * 64u,
                    k_cols);
            }
        }
    }
}
#endif

static inline int moe_fitq_hmx_submit_ex(moe_fitq_layer_pipe_t *p, uint32_t arg_slot,
                                         const uint8_t *act_base, const uint8_t *wgt_base,
                                         uint8_t *out_base, const uint32_t *bias_base,
                                         uint32_t n_m32, uint32_t k_cols, uint32_t n_bands,
                                         int use_w8a8) {
    moe_fitq_hmx_arg_t *ha = &p->hmx_args[arg_slot];
    ha->p              = p;
    ha->act_base       = act_base;
    ha->wgt_base       = wgt_base;
    ha->out_base       = out_base;
    ha->bias_base      = bias_base;
    ha->n_m32          = n_m32;
    ha->k_cols         = k_cols;
    ha->n_bands        = n_bands;
    ha->wgt_tile_bytes = (size_t)32u * k_cols;
    ha->use_w8a8       = use_w8a8;
#ifdef __hexagon__
    return q4_session_hmx_submit(p->ctx->sess, moe_fitq_hmx_cb, ha);
#else
    moe_fitq_hmx_run_host(ha);
    return Q4_OK;
#endif
}

static inline void moe_fitq_hmx_wait(moe_fitq_layer_pipe_t *p, int sub_rc) {
#ifdef __hexagon__
    int wrc = (sub_rc == Q4_OK) ? q4_session_hmx_wait(p->ctx->sess) : sub_rc;
    if (wrc != Q4_OK) {
        __atomic_store_n(&p->hmx_err, wrc, __ATOMIC_RELEASE);
        q4_submk_barrier_set_err(&p->bar, wrc);
    }
#else
    (void)p; (void)sub_rc;
#endif
}

static inline void moe_fitq_hmx_prep1_slot(const moe_fitq_layer_pipe_t *p,
                                           const uint32_t *tiles, uint8_t code_id,
                                           uint32_t nw_tile, uint32_t n_kt,
                                           uint32_t wgt_slot, uint32_t part_slot,
                                           uint32_t wid, uint32_t unpack_nw) {
    if (wid >= unpack_nw) return;
    const uint32_t kt0    = (n_kt * wid) / unpack_nw;
    const uint32_t kt1    = (n_kt * (wid + 1u)) / unpack_nw;
    const uint32_t kt_cnt = kt1 - kt0;
    const uint32_t *src_slice = tiles + (size_t)kt0 * nw_tile * 32u;
    int32_t  *sw_dst = p->hmx_sum_w_part[part_slot] + (size_t)wid * 512u;
    uint32_t *l2_dst = p->hmx_l2_w_part[part_slot]  + (size_t)wid * 512u;
#ifdef __hexagon__
    const uint32_t n_kt_packed = kt_cnt | (n_kt << 16);
    uint8_t *wgt_dst = p->hmx_wgt_crot[wgt_slot] + (size_t)kt0 * 512u;
    switch (code_id) {
    case 0u:
        q4_hvx_fitq_t2_unpack_crot_s8_v81(src_slice, wgt_dst, n_kt_packed, sw_dst, l2_dst);
        break;
    case 1u:
        q4_hvx_fitq_t2p5_unpack_crot_s8_v81(src_slice, wgt_dst, n_kt_packed, sw_dst, l2_dst);
        break;
    case 2u:
        q4_hvx_fitq_t3_unpack_crot_s8_v81(src_slice, wgt_dst, n_kt_packed, sw_dst, l2_dst);
        break;
    default: /* 3u = FITQ-t4 */
        q4_hvx_fitq_t4_unpack_crot_sym_v81(src_slice, wgt_dst, n_kt_packed, sw_dst, l2_dst);
        break;
    }
#else
    moe_fitq_hmx_unpack_crot_host(src_slice, code_id, nw_tile,
                                  (int8_t *)p->hmx_wgt_crot[wgt_slot],
                                  kt0, kt_cnt, n_kt, sw_dst, l2_dst);
#endif
}

static inline void moe_fitq_hmx_prep2_slot(const moe_fitq_layer_pipe_t *p,
                                           const uint16_t *srow_512,
                                           uint32_t wgt_slot, uint32_t part_slot,
                                           uint32_t sc_slot, const float *bias_params,
                                           int use_w8a8, uint32_t wid, uint32_t nw,
                                           uint32_t unpack_nw) {
    uint32_t *srow_h32 = p->hmx_srow_h32_w + (size_t)wid * 32u;
    int32_t  *sw_base  = p->hmx_sum_w_part[part_slot];
    uint32_t *l2_base  = p->hmx_l2_w_part[part_slot];
    for (uint32_t tr = wid; tr < 16u; tr += nw) {
        int32_t  *sw0 = sw_base + (size_t)tr * 32u;
        uint32_t *l20 = l2_base + (size_t)tr * 32u;
        if (unpack_nw > 1u) {
#ifdef __hexagon__
            HVX_Vector vsw = *(const HVX_Vector *)sw0;
            HVX_Vector vl2 = *(const HVX_Vector *)l20;
            for (uint32_t w = 1u; w < unpack_nw; ++w) {
                vsw = Q6_Vw_vadd_VwVw(vsw, *(const HVX_Vector *)(sw_base + (size_t)w * 512u + (size_t)tr * 32u));
                vl2 = Q6_Vw_vadd_VwVw(vl2, *(const HVX_Vector *)(l2_base + (size_t)w * 512u + (size_t)tr * 32u));
            }
            *(HVX_Vector *)sw0 = vsw;
            *(HVX_Vector *)l20 = vl2;
#else
            for (uint32_t w = 1u; w < unpack_nw; ++w) {
                const int32_t  *sww = sw_base + (size_t)w * 512u + (size_t)tr * 32u;
                const uint32_t *l2w = l2_base + (size_t)w * 512u + (size_t)tr * 32u;
                for (uint32_t c = 0u; c < 32u; ++c) {
                    sw0[c] += sww[c];
                    l20[c] += l2w[c];
                }
            }
#endif
        }
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            srow_h32[lane] = (uint32_t)srow_512[lane * 16u + tr];
        }
        if (use_w8a8) {
#ifdef __hexagon__
            q4_hmx_build_fitq_bias_w8a8_v81(p->hmx_bias_buf[wgt_slot] + (size_t)tr * 128u,
                                            sw0, l20, srow_h32,
                                            p->hmx_sc_dc[sc_slot] + (size_t)tr * 64u,
                                            bias_params);
#else
            moe_fitq_hmx_build_bias_w8a8_host(p->hmx_bias_buf[wgt_slot] + (size_t)tr * 128u,
                                              sw0, l20, srow_h32,
                                              p->hmx_sc_dc[sc_slot] + (size_t)tr * 64u,
                                              bias_params);
#endif
        } else {
#ifdef __hexagon__
            q4_hmx_build_fitq_bias_w8a16_v81(p->hmx_bias_buf[wgt_slot] + (size_t)tr * 64u,
                                             sw0, l20, srow_h32,
                                             p->hmx_sc_dc[sc_slot] + (size_t)tr * 64u,
                                             bias_params);
#else
            moe_fitq_hmx_build_bias_w8a16_host(p->hmx_bias_buf[wgt_slot] + (size_t)tr * 64u,
                                               sw0, l20, srow_h32,
                                               p->hmx_sc_dc[sc_slot] + (size_t)tr * 64u,
                                               bias_params);
#endif
        }
    }
}

/* Wave 3B (M2): Unpack ALL 4 down bands (4 x 256 KiB = 1,024 KiB) into wgt_crot[0] in ONE pass!
 * 8 tasks (4 bands x 2 splits of 16 K-tiles) -> exact 1:1 on 8T, 8/6 on v79, 8 on 1T! */
static inline void moe_fitq_hmx_prep1_dn4(const moe_fitq_layer_pipe_t *p,
                                          const uint32_t *d_tiles, const moe_fitq_meta_t *m,
                                          uint32_t part_slot, uint32_t wid, uint32_t nw) {
    const size_t band_u32 = (size_t)32u * m->d_nw * 32u;
    for (uint32_t task = wid; task < 8u; task += nw) {
        const uint32_t b   = task >> 1;
        const uint32_t sp  = task & 1u;
        const uint32_t kt0 = sp * 16u;
        const uint32_t *src_slice = d_tiles + (size_t)b * band_u32 + (size_t)kt0 * m->d_nw * 32u;
        int32_t  *sw_dst = p->hmx_sum_w_part[part_slot] + (size_t)task * 512u;
        uint32_t *l2_dst = p->hmx_l2_w_part[part_slot]  + (size_t)task * 512u;
        uint8_t  *w_band = p->hmx_wgt_crot[0] + (size_t)b * 262144u;
#ifdef __hexagon__
        const uint32_t n_kt_packed = 16u | (32u << 16);
        uint8_t *wgt_dst = w_band + (size_t)kt0 * 512u;
        switch (m->hd.code_id) {
        case 0u:
            q4_hvx_fitq_t2_unpack_crot_s8_v81(src_slice, wgt_dst, n_kt_packed, sw_dst, l2_dst);
            break;
        case 1u:
            q4_hvx_fitq_t2p5_unpack_crot_s8_v81(src_slice, wgt_dst, n_kt_packed, sw_dst, l2_dst);
            break;
        case 2u:
            q4_hvx_fitq_t3_unpack_crot_s8_v81(src_slice, wgt_dst, n_kt_packed, sw_dst, l2_dst);
            break;
        default:
            q4_hvx_fitq_t4_unpack_crot_sym_v81(src_slice, wgt_dst, n_kt_packed, sw_dst, l2_dst);
            break;
        }
#else
        moe_fitq_hmx_unpack_crot_host(src_slice, m->hd.code_id, m->d_nw,
                                      (int8_t *)w_band, kt0, 16u, 32u, sw_dst, l2_dst);
#endif
    }
}

/* Wave 3B (M2): Build ALL 4 down band biases into wgt_crot[1]+0..32K + sc_dc[0..3] in ONE pass! */
static inline void moe_fitq_hmx_prep2_dn4(const moe_fitq_layer_pipe_t *p,
                                          const moe_fitq_meta_t *m, uint32_t part_slot,
                                          const float *bias_params_d, int use_w8a8,
                                          uint32_t wid, uint32_t nw) {
    uint32_t *srow_h32   = p->hmx_srow_h32_w + (size_t)wid * 32u;
    int32_t  *sw_base    = p->hmx_sum_w_part[part_slot];
    uint32_t *l2_base    = p->hmx_l2_w_part[part_slot];
    uint32_t *bias_dn_b0 = (uint32_t *)p->hmx_wgt_crot[1]; /* 4 bands x 8 KiB = 32 KiB in dead slot 1! */
    for (uint32_t task = wid; task < 64u; task += nw) {
        const uint32_t b  = task >> 4;
        const uint32_t tr = task & 15u;
        int32_t  *sw0 = sw_base + (size_t)(2u * b) * 512u + (size_t)tr * 32u;
        int32_t  *sw1 = sw_base + (size_t)(2u * b + 1u) * 512u + (size_t)tr * 32u;
        uint32_t *l20 = l2_base + (size_t)(2u * b) * 512u + (size_t)tr * 32u;
        uint32_t *l21 = l2_base + (size_t)(2u * b + 1u) * 512u + (size_t)tr * 32u;
#ifdef __hexagon__
        *(HVX_Vector *)sw0 = Q6_Vw_vadd_VwVw(*(const HVX_Vector *)sw0, *(const HVX_Vector *)sw1);
        *(HVX_Vector *)l20 = Q6_Vw_vadd_VwVw(*(const HVX_Vector *)l20, *(const HVX_Vector *)l21);
#else
        for (uint32_t c = 0u; c < 32u; ++c) {
            sw0[c] += sw1[c];
            l20[c] += l21[c];
        }
#endif
        const uint16_t *srow_b = m->dsrow + (size_t)b * 512u;
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            srow_h32[lane] = (uint32_t)srow_b[lane * 16u + tr];
        }
        uint32_t *bias_b = bias_dn_b0 + (size_t)b * 2048u; /* 8 KiB stride */
        if (use_w8a8) {
#ifdef __hexagon__
            q4_hmx_build_fitq_bias_w8a8_v81(bias_b + (size_t)tr * 128u,
                                            sw0, l20, srow_h32,
                                            p->hmx_sc_dc[b] + (size_t)tr * 64u,
                                            bias_params_d);
#else
            moe_fitq_hmx_build_bias_w8a8_host(bias_b + (size_t)tr * 128u,
                                              sw0, l20, srow_h32,
                                              p->hmx_sc_dc[b] + (size_t)tr * 64u,
                                              bias_params_d);
#endif
        } else {
#ifdef __hexagon__
            q4_hmx_build_fitq_bias_w8a16_v81(bias_b + (size_t)tr * 64u,
                                             sw0, l20, srow_h32,
                                             p->hmx_sc_dc[b] + (size_t)tr * 64u,
                                             bias_params_d);
#else
            moe_fitq_hmx_build_bias_w8a16_host(bias_b + (size_t)tr * 64u,
                                               sw0, l20, srow_h32,
                                               p->hmx_sc_dc[b] + (size_t)tr * 64u,
                                               bias_params_d);
#endif
        }
    }
}

/* C4/M3 + Wave 2B-3B (MobiInfer#217): 1-pass L1D fused gate epilogue -> p->g_buf
 * with optional dynamic atomic tile stealing (cm >= 16 && nw > 1)! */
static inline void moe_fitq_hmx_epi_gate_fused(const moe_fitq_layer_pipe_t *p,
                                               uint32_t out_slot, uint32_t sc_slot,
                                               uint32_t act_slot,
                                               uint32_t cm, int use_w8a8,
                                               const moe_fitq_meta_t *m,
                                               uint32_t wid, uint32_t nw,
                                               uint32_t *dyn_cur) {
    const int      has_grot = (m->hg.rot_out > 1u || m->has_gos) ? 1 : 0;
    const uint8_t *gos      = m->has_gos ? m->gos : NULL;
    float *l1_swz           = p->ctx->worker_dq + (size_t)wid * 12288u;
    const float *sc_dc_b    = p->hmx_sc_dc[sc_slot];
    const float *sx_m       = p->hmx_sx_m[act_slot];
    const float *dc_g       = p->hmx_dc_g[act_slot];

    if (use_w8a8) {
        const uint32_t tot_q = (cm + 3u) >> 2;
        uint32_t q = dyn_cur ? __atomic_fetch_add(dyn_cur, 1u, __ATOMIC_RELAXED) : wid;
        for (; q < tot_q;
             q = dyn_cur ? __atomic_fetch_add(dyn_cur, 1u, __ATOMIC_RELAXED) : (q + nw)) {
            const uint32_t mi = q >> 4;
            const uint32_t lq = q & 15u;
            const uint32_t t0 = q * 4u;
            const uint8_t *out_q = p->hmx_out_crot[out_slot] + (size_t)mi * 65536u + (size_t)lq * 128u;
#ifdef __hexagon__
            q4_hmx_epi_fitq_w8a8_quad_v81(out_q, sc_dc_b, sx_m + t0, dc_g + t0, l1_swz);
#else
            moe_fitq_hmx_epi_w8a8_quad_host(out_q, sc_dc_b, sx_m + t0, dc_g + t0, l1_swz);
#endif
            const uint32_t rem = cm - t0;
            const uint32_t n_valid = (rem >= 4u) ? 4u : rem;
            for (uint32_t s = 0u; s < n_valid; ++s) {
                float *gy = p->g_buf + (size_t)(t0 + s) * 512u;
#ifdef __hexagon__
                q4_hvx_deswizzle_512_f32_v81(l1_swz + (size_t)s * 512u, gy);
#else
                moe_fitq_hvx_deswizzle_512_host(l1_swz + (size_t)s * 512u, gy);
#endif
                if (has_grot) q4_fitq_rot_out_inplace(gy, 512u, m->hg.rot_out, gos);
            }
        }
        return;
    }

    const uint32_t tot_rp = (cm + 1u) >> 1;
    uint32_t rp = dyn_cur ? __atomic_fetch_add(dyn_cur, 1u, __ATOMIC_RELAXED) : wid;
    for (; rp < tot_rp;
         rp = dyn_cur ? __atomic_fetch_add(dyn_cur, 1u, __ATOMIC_RELAXED) : (rp + nw)) {
        const uint32_t mi    = rp >> 4;
        const uint32_t lpair = rp & 15u;
        const uint32_t t0    = rp * 2u;
        const uint16_t *out_rp = (const uint16_t *)(
            p->hmx_out_crot[out_slot] + (size_t)mi * 16u * 2048u + (size_t)lpair * 128u);
#ifdef __hexagon__
        q4_hmx_epi_fitq_w8a16_rowpair_v81(out_rp, sc_dc_b, sx_m + t0, dc_g + t0, l1_swz);
#else
        moe_fitq_hmx_epi_w8a16_rowpair_host(out_rp, sc_dc_b, sx_m + t0, dc_g + t0, l1_swz);
#endif
        const uint32_t n_valid = (t0 + 1u < cm) ? 2u : 1u;
        for (uint32_t s = 0u; s < n_valid; ++s) {
            float *gy = p->g_buf + (size_t)(t0 + s) * 512u;
#ifdef __hexagon__
            q4_hvx_deswizzle_512_f32_v81(l1_swz + (size_t)s * 512u, gy);
#else
            moe_fitq_hvx_deswizzle_512_host(l1_swz + (size_t)s * 512u, gy);
#endif
            if (has_grot) q4_fitq_rot_out_inplace(gy, 512u, m->hg.rot_out, gos);
        }
    }
}

/* Wave 3B (M2) + Wave 2B-3B (MobiInfer#217): 4-band parallel 1-pass L1D fused down epilogue
 * with dynamic atomic tile stealing + deferred quad-batched non-temporal scatter -> y_slots/y_routed! */
static inline void moe_fitq_hmx_epi_down4_fused(const moe_fitq_layer_pipe_t *p,
                                                uint32_t wid, uint32_t nw,
                                                const uint8_t *out_base_4b,
                                                const float *sx_dn, const float *dc_dn,
                                                uint32_t m0, uint32_t cm, int use_w8a8,
                                                const moe_group_t *grp, const moe_fitq_meta_t *m,
                                                uint32_t *dyn_cur) {
    const int      has_rot = (m->hd.rot_out > 1u || m->has_d_out) ? 1 : 0;
    float *l1_swz          = p->ctx->worker_dq + (size_t)wid * 12288u; /* 8 KiB [4][512] */
    float *l1_y4           = l1_swz + 2048u;                           /* 8 KiB [4][512] deferred quad L1D */
    const uint32_t step_g  = use_w8a8 ? 4u : 2u;
    const uint32_t tot_g   = (cm + step_g - 1u) / step_g;
    const uint32_t tot_all = 4u * tot_g;

    uint32_t task = dyn_cur ? __atomic_fetch_add(dyn_cur, 1u, __ATOMIC_RELAXED) : wid;
    for (; task < tot_all;
         task = dyn_cur ? __atomic_fetch_add(dyn_cur, 1u, __ATOMIC_RELAXED) : (task + nw)) {
        const uint32_t band  = task / tot_g;
        const uint32_t g     = task - band * tot_g;
        const uint32_t mi    = g >> 4;
        const uint32_t lg    = g & 15u;
        const uint32_t t0    = g * step_g;
        const float *sc_dc_b = p->hmx_sc_dc[band];
        const uint8_t *ob    = out_base_4b + (size_t)band * 65536u;
        const uint8_t *os    = m->has_d_out ? (m->d_outsign + (size_t)band * 64u) : NULL;
        if (use_w8a8) {
            const uint8_t *out_q = ob + (size_t)mi * 65536u + (size_t)lg * 128u;
#ifdef __hexagon__
            q4_hmx_epi_fitq_w8a8_quad_v81(out_q, sc_dc_b, sx_dn + t0, dc_dn + t0, l1_swz);
#else
            moe_fitq_hmx_epi_w8a8_quad_host(out_q, sc_dc_b, sx_dn + t0, dc_dn + t0, l1_swz);
#endif
        } else {
            const uint16_t *out_rp = (const uint16_t *)(ob + (size_t)mi * 16u * 2048u + (size_t)lg * 128u);
#ifdef __hexagon__
            q4_hmx_epi_fitq_w8a16_rowpair_v81(out_rp, sc_dc_b, sx_dn + t0, dc_dn + t0, l1_swz);
#else
            moe_fitq_hmx_epi_w8a16_rowpair_host(out_rp, sc_dc_b, sx_dn + t0, dc_dn + t0, l1_swz);
#endif
        }
        const uint32_t rem = cm - t0;
        const uint32_t n_valid = (rem >= step_g) ? step_g : rem;
        /* Phase 1: Keep all deswizzle + out-rotation L1D-hot across the whole quad before scatter! */
        for (uint32_t s = 0u; s < n_valid; ++s) {
            float *l1_ys = l1_y4 + (size_t)s * 512u;
#ifdef __hexagon__
            q4_hvx_deswizzle_512_f32_v81(l1_swz + (size_t)s * 512u, l1_ys);
#else
            moe_fitq_hvx_deswizzle_512_host(l1_swz + (size_t)s * 512u, l1_ys);
#endif
            if (has_rot) {
                q4_fitq_rot_out_inplace(l1_ys, 512u, m->hd.rot_out, os);
            }
        }
        /* Phase 2: Deferred quad burst non-temporal scatter (0 RFO DDR reads on y_slots!). */
        for (uint32_t s = 0u; s < n_valid; ++s) {
            const uint32_t t = t0 + s;
            const float *l1_ys = l1_y4 + (size_t)s * 512u;
            const uint32_t tok = moe_pipe_grp_tok(p, grp, m0 + t);
            const float    w   = moe_pipe_grp_w(p, grp, m0 + t);
            if (!p->csr_mode && p->y_slots && p->slot_mask && grp->tok_slot[m0 + t] < p->top_k &&
                p->top_k <= Q4_MOE_MAX_TOP_K) {
                const uint32_t sl = grp->tok_slot[m0 + t];
                float *dst = p->y_slots + ((size_t)tok * p->top_k + sl) * 2048u + (size_t)band * 512u;
#ifdef __hexagon__
                q4_hvx_scale_copy_f32(dst, l1_ys, w, 512u);
#else
                for (uint32_t d = 0u; d < 512u; ++d) dst[d] = w * l1_ys[d];
#endif
                if (band == 0u) {
                    __atomic_fetch_or(&p->slot_mask[tok], (uint16_t)(1u << sl), __ATOMIC_RELAXED);
                }
            } else {
                float *dst = p->y_routed + (size_t)tok * 2048u + (size_t)band * 512u;
#ifdef __hexagon__
                if (((uintptr_t)dst & 127u) == 0u) {
                    q4_hvx_vec_axpy_f32_v81(dst, l1_ys, w, 512u);
                } else
#endif
                {
                    for (uint32_t d = 0u; d < 512u; ++d) dst[d] += w * l1_ys[d];
                }
            }
        }
    }
}

/* Wave 3B (M1): Pack K=2048 gate/up activation chunk into hmx_act_crot[act_slot]
 * (reuses 1x/layer pre-FWHT+U8 u8c on cache hit; falls back cleanly per-expert on mismatch!). */
static inline float moe_fitq_hmx_pack_gu_act_chunk(const moe_fitq_layer_pipe_t *p,
                                                   const moe_group_t *grp,
                                                   const moe_fitq_meta_t *m,
                                                   uint32_t m0, uint32_t cm,
                                                   uint32_t act_slot, int use_w8a8,
                                                   uint32_t wid, uint32_t nw) {
    float *l1_xrot    = p->ctx->worker_dq + (size_t)wid * 12288u; /* 8 KiB */
    const uint8_t *sg = m->has_g_in ? m->g_insign : NULL;
    float *sx_m       = p->hmx_sx_m[act_slot];
    float *dc_g_arr   = p->hmx_dc_g[act_slot];
    float *dc_u_arr   = p->hmx_dc_u[act_slot];
    const float dc_mul = use_w8a8 ? 256.0f : 1.0f;
    const float dc_g   = moe_fitq_hmx_dc_coeff(&m->hg) * dc_mul;
    const float dc_u   = moe_fitq_hmx_dc_coeff(&m->hu) * dc_mul;
    float local_max_l2 = 0.0f;

    if (use_w8a8) {
        const int u8_hit = (m->u8_cache_match && p->u8c && p->u8c->valid &&
                            p->u8c->u8_all != NULL) ? 1 : 0;
        uint8_t *l1_u8 = (uint8_t *)(l1_xrot + 2048u); /* 8 KiB (4 x 2048) */
        for (uint32_t q = wid; q < 16u; q += nw) {
            const uint32_t t0_c = q * 4u;
            for (uint32_t s = 0u; s < 4u; ++s) {
                const uint32_t t = t0_c + s;
                uint8_t *u8_dst = l1_u8 + (size_t)s * 2048u;
                if (t < cm) {
                    const uint32_t tok = moe_pipe_grp_tok(p, grp, m0 + t);
                    int32_t sum_a8 = 0;
                    float   l2_a   = 0.0f;
                    if (u8_hit) {
                        const uint8_t *src_u8 = p->u8c->u8_all + (size_t)tok * 2048u;
#ifdef __hexagon__
                        q4_hvx_memcpy_128b_v81(u8_dst, src_u8, 16u);
#else
                        memcpy(u8_dst, src_u8, 2048u);
#endif
                        sx_m[t] = p->u8c->sx_all[tok];
                        sum_a8  = p->u8c->sum_all[tok];
                        l2_a    = p->u8c->l2_all[tok];
                    } else {
                        memcpy(l1_xrot, p->x_in + (size_t)tok * 2048u, 2048u * sizeof(float));
                        q4_fitq_rot_in_inplace(l1_xrot, 2048u, m->hg.rot_in, sg);
#ifdef __hexagon__
                        q4_hmx_quant_act_u8_full_v81(l1_xrot, 2048u, u8_dst, &sx_m[t], &sum_a8, &l2_a);
#else
                        moe_fitq_hmx_quant_act_u8_host(l1_xrot, 2048u, u8_dst, &sx_m[t], &sum_a8, &l2_a);
#endif
                    }
                    dc_g_arr[t] = dc_g * (float)sum_a8;
                    dc_u_arr[t] = dc_u * (float)sum_a8;
                    if (l2_a > local_max_l2) local_max_l2 = l2_a;
                } else {
                    memset(u8_dst, 0x80, 2048u);
                    sx_m[t]     = 0.0f;
                    dc_g_arr[t] = 0.0f;
                    dc_u_arr[t] = 0.0f;
                }
            }
#ifdef __hexagon__
            q4_hmx_pack_act_quad_u8_v81(l1_u8, p->hmx_act_crot[act_slot] + (size_t)q * 128u, 2048u);
#else
            memcpy(p->hmx_act_crot[act_slot] + (size_t)(q * 4u) * 2048u, l1_u8, 4u * 2048u);
#endif
        }
        return local_max_l2;
    }

    uint16_t *l1_u16 = (uint16_t *)(l1_xrot + 2048u); /* 8 KiB (2 x 2048) */
    for (uint32_t rp = wid; rp < 16u; rp += nw) {
        const uint32_t t0_c = rp * 2u;
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t t = t0_c + s;
            uint16_t *u16_dst = l1_u16 + (size_t)s * 2048u;
            if (t < cm) {
                const uint32_t tok = moe_pipe_grp_tok(p, grp, m0 + t);
                memcpy(l1_xrot, p->x_in + (size_t)tok * 2048u, 2048u * sizeof(float));
                q4_fitq_rot_in_inplace(l1_xrot, 2048u, m->hg.rot_in, sg);
                int32_t sum_a16 = 0;
                float   l2_a    = 0.0f;
#ifdef __hexagon__
                q4_hmx_quant_act_u16_full_v81(l1_xrot, 2048u, u16_dst, &sx_m[t], &sum_a16, &l2_a);
#else
                moe_fitq_hmx_quant_act_u16_host(l1_xrot, 2048u, u16_dst, &sx_m[t], &sum_a16, &l2_a);
#endif
                dc_g_arr[t] = dc_g * (float)sum_a16;
                dc_u_arr[t] = dc_u * (float)sum_a16;
                if (l2_a > local_max_l2) local_max_l2 = l2_a;
            } else {
                for (uint32_t c = 0u; c < 2048u; ++c) u16_dst[c] = 0x8000u;
                sx_m[t]     = 0.0f;
                dc_g_arr[t] = 0.0f;
                dc_u_arr[t] = 0.0f;
            }
        }
#ifdef __hexagon__
        q4_hmx_pack_row_32xK_hf_pairs_v81(l1_u16, p->hmx_act_crot[act_slot] + (size_t)rp * 128u,
                                          2048u, 1u);
#else
        memcpy((uint16_t *)p->hmx_act_crot[act_slot] + (size_t)(rp * 2u) * 2048u,
               l1_u16, 2u * 2048u * sizeof(uint16_t));
#endif
    }
    return local_max_l2;
}

/* Wave 3B (M2): Fused Epi(up) + SwiGLU + FWHT-512 + U8-quant -> dn_u8_all[m0..m0+cm) for stationary nt>64! */
static inline float moe_fitq_hmx_h4_store_chunk(const moe_fitq_layer_pipe_t *p,
                                                const moe_fitq_meta_t *m,
                                                uint32_t act_slot,
                                                uint32_t m0, uint32_t cm,
                                                uint32_t wid, uint32_t nw,
                                                uint32_t *dyn_cur) {
    float *l1_swz = p->ctx->worker_dq + (size_t)wid * 12288u; /* 8 KiB [4][512] */
    float *l1_u   = l1_swz + 2048u;                           /* 2 KiB [512] */
    const int has_urot = (m->hu.rot_out > 1u || m->has_uos) ? 1 : 0;
    const uint8_t *uos = m->has_uos ? m->uos : NULL;
    const uint8_t *dsg = m->has_d_in ? m->d_insign : NULL;
    const float dc_d   = moe_fitq_hmx_dc_coeff(&m->hd) * 256.0f;
    const float *sc_u  = p->hmx_sc_dc[1];
    const float *sx_u  = p->hmx_sx_m[act_slot];
    const float *dc_u  = p->hmx_dc_u[act_slot];
    uint8_t *dn_u8     = p->u8c->dn_u8_all + (size_t)m0 * 512u;
    float   *dn_sx     = p->u8c->dn_sx_all + m0;
    float   *dn_dc     = p->u8c->dn_dc_all + m0;
    const uint32_t tot_q = (cm + 3u) >> 2;
    float local_max_l2 = 0.0f;

    uint32_t q = dyn_cur ? __atomic_fetch_add(dyn_cur, 1u, __ATOMIC_RELAXED) : wid;
    for (; q < tot_q;
         q = dyn_cur ? __atomic_fetch_add(dyn_cur, 1u, __ATOMIC_RELAXED) : (q + nw)) {
        const uint32_t t0_c = q * 4u;
        const uint8_t *out_q = p->hmx_out_crot[1] + (size_t)q * 128u;
#ifdef __hexagon__
        q4_hmx_epi_fitq_w8a8_quad_v81(out_q, sc_u, sx_u + t0_c, dc_u + t0_c, l1_swz);
#else
        moe_fitq_hmx_epi_w8a8_quad_host(out_q, sc_u, sx_u + t0_c, dc_u + t0_c, l1_swz);
#endif
        const uint32_t rem = cm - t0_c;
        const uint32_t n_valid = (rem >= 4u) ? 4u : rem;
        for (uint32_t s = 0u; s < n_valid; ++s) {
            const uint32_t t = t0_c + s;
            float *gs = p->g_buf + (size_t)t * 512u;
#ifdef __hexagon__
            q4_hvx_deswizzle_512_f32_v81(l1_swz + (size_t)s * 512u, l1_u);
#else
            moe_fitq_hvx_deswizzle_512_host(l1_swz + (size_t)s * 512u, l1_u);
#endif
            if (has_urot) q4_fitq_rot_out_inplace(l1_u, 512u, m->hu.rot_out, uos);
#ifdef __hexagon__
            if (p->use_hvx_base && (((uintptr_t)gs | (uintptr_t)l1_u) & 127u) == 0u) {
                q4_hvx_silu_mul_f32_v81(gs, l1_u, 512u);
            } else
#endif
            {
                for (uint32_t i = 0u; i < 512u; ++i) gs[i] = moe_silu(gs[i]) * l1_u[i];
            }
            q4_fitq_rot_in_inplace(gs, 512u, m->hd.rot_in, dsg);
            int32_t sum_a8 = 0;
            float   l2_a   = 0.0f;
#ifdef __hexagon__
            q4_hmx_quant_act_u8_full_v81(gs, 512u, dn_u8 + (size_t)t * 512u, &dn_sx[t], &sum_a8, &l2_a);
#else
            moe_fitq_hmx_quant_act_u8_host(gs, 512u, dn_u8 + (size_t)t * 512u, &dn_sx[t], &sum_a8, &l2_a);
#endif
            dn_dc[t] = dc_d * (float)sum_a8;
            if (l2_a > local_max_l2) local_max_l2 = l2_a;
        }
    }
    return local_max_l2;
}

/* Wave 3B (M2): Pack K=512 U8 down activation chunk from dn_u8_all[m0..m0+cm) -> act_crot[act_slot]! */
static inline void moe_fitq_hmx_pack_dn_u8_chunk(const moe_fitq_layer_pipe_t *p,
                                                 uint32_t m0, uint32_t cm,
                                                 uint32_t act_slot,
                                                 uint32_t wid, uint32_t nw) {
    uint8_t *l1_u8 = (uint8_t *)(p->ctx->worker_dq + (size_t)wid * 12288u) + 10240u; /* 2 KiB after epi tmp */
    const uint8_t *src_base = p->u8c->dn_u8_all + (size_t)m0 * 512u;
    for (uint32_t q = wid; q < 16u; q += nw) {
        const uint32_t t0_c = q * 4u;
        if (t0_c + 4u <= cm) {
#ifdef __hexagon__
            q4_hmx_pack_act_quad_u8_v81(src_base + (size_t)t0_c * 512u,
                                        p->hmx_act_crot[act_slot] + (size_t)q * 128u, 512u);
#else
            memcpy(p->hmx_act_crot[act_slot] + (size_t)t0_c * 512u,
                   src_base + (size_t)t0_c * 512u, 4u * 512u);
#endif
        } else {
            for (uint32_t s = 0u; s < 4u; ++s) {
                if (t0_c + s < cm) {
                    memcpy(l1_u8 + (size_t)s * 512u, src_base + (size_t)(t0_c + s) * 512u, 512u);
                } else {
                    memset(l1_u8 + (size_t)s * 512u, 0x80, 512u);
                }
            }
#ifdef __hexagon__
            q4_hmx_pack_act_quad_u8_v81(l1_u8, p->hmx_act_crot[act_slot] + (size_t)q * 128u, 512u);
#else
            memcpy(p->hmx_act_crot[act_slot] + (size_t)t0_c * 512u, l1_u8, 4u * 512u);
#endif
        }
    }
}

/* Wave 3B (M2): 2-Phase Stationary-Weights W8A8 Engine for hot experts (nt > 64)!
 * Unpacks gate, up, AND all 4 down bands ONCE per expert across ALL ceil(nt/64) chunks! */
static __attribute__((noinline)) int moe_fitq_hmx_run_expert_stationary(
        moe_fitq_layer_pipe_t *p, uint32_t wid, uint32_t nw, uint32_t n_other,
        uint32_t hi, uint32_t cur, uint32_t nxt,
        const moe_group_t *grp, const q4_expert_desc_t *ed,
        const uint8_t *ebase, moe_fitq_meta_t *m, uint32_t *seq) {
    const uint32_t nt = moe_pipe_grp_nt(p, grp);
    const uint32_t n_chunks = (nt + 63u) >> 6;
    const uint32_t unpack_nw_gu = (nw < 128u) ? nw : 128u;
    const uint8_t *g_base = ebase + ed->gate_off;
    const uint8_t *u_base = ebase + ed->up_off;
    const uint8_t *d_base = ebase + ed->down_off;
    const uint32_t *g_tiles = (const uint32_t *)(g_base + m->hg.tiles_off);
    const uint32_t *u_tiles = (const uint32_t *)(u_base + m->hu.tiles_off);

    /* Global max_l2_gu known immediately from M1 u8c->l2_all! */
    float max_l2_gu = 0.0f;
    for (uint32_t i = 0u; i < nt; ++i) {
        const float v = p->u8c->l2_all[moe_pipe_grp_tok(p, grp, i)];
        if (v > max_l2_gu) max_l2_gu = v;
    }
    const float c_norm_gu = 1.0001f * sqrtf(max_l2_gu);
    const float bp_g[2] = { c_norm_gu, m->hg.unit_f32 };
    const float bp_u[2] = { c_norm_gu, m->hu.unit_f32 };

    /* Work A0: Unpack gate(wgt[0], part[0]) + up(wgt[1], part[1]) + pack chunk 0 act + dn_meta */
    moe_fitq_hmx_prep1_slot(p, g_tiles, m->hg.code_id, m->g_nw, 128u, 0u, 0u, wid, unpack_nw_gu);
    moe_fitq_hmx_prep1_slot(p, u_tiles, m->hu.code_id, m->u_nw, 128u, 1u, 1u, wid, unpack_nw_gu);
    (void)moe_fitq_hmx_pack_gu_act_chunk(p, grp, m, 0u, 64u, 0u, 1, wid, nw);
    if (wid == 0u) {
        moe_fitq_load_dn_meta(ebase, ed, m);
        p->hmx_err = Q4_OK;
    }
    if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1;

    const uint32_t *d_tiles = m->dn_ok ? (const uint32_t *)(d_base + m->hd.tiles_off) : NULL;
    int dn_hmx_ok = (m->dn_ok && m->hd.code_id <= 3u && m->hd.rot_out <= 512u && d_tiles != NULL) ? 1 : 0;
#ifdef __hexagon__
    if (dn_hmx_ok && (((uintptr_t)d_tiles & 127u) != 0u)) dn_hmx_ok = 0;
#endif
    if (!dn_hmx_ok) {
        if (wid == 0u) {
            p->fallback_mask[hi] = 1u;
            moe_fitq_handoff_next(p, hi, cur, nxt);
        }
        if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1;
        return Q4_OK;
    }
    if (wid == 0u) p->ctx->moe_hmx_experts_run++;

    /* Work A1: Build BOTH gate & up biases ONCE for all chunks! */
    moe_fitq_hmx_prep2_slot(p, m->gsrow, 0u, 0u, 0u, bp_g, 1, wid, nw, unpack_nw_gu);
    moe_fitq_hmx_prep2_slot(p, m->usrow, 1u, 1u, 1u, bp_u, 1, wid, nw, unpack_nw_gu);
    if (wid == 0u) {
        __atomic_store_n(&p->dyn_gate[0].v, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&p->dyn_gate[1].v, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&p->dyn_up[0].v,   0u, __ATOMIC_RELAXED);
        __atomic_store_n(&p->dyn_up[1].v,   0u, __ATOMIC_RELAXED);
    }
    if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1;

    /* Phase A Chunk Loop: Stationary gate + up across ALL chunks with ping-pong act_crot[c&1]! */
    float local_max_l2_dn = 0.0f;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t cs = c & 1u;
        const uint32_t ns = cs ^ 1u;
        const uint32_t m0 = c * 64u;
        const uint32_t cm = (nt - m0 > 64u) ? 64u : (nt - m0);

        /* Step c.1: HMX(gate, chunk c) [T9] || H4_store(chunk c-1 -> dn_u8_all) [8T] */
        int sub_rc = Q4_OK;
        if (wid == 0u) {
            __atomic_store_n(&p->dyn_gate[cs].v, 0u, __ATOMIC_RELAXED);
            sub_rc = moe_fitq_hmx_submit_ex(p, 0u, p->hmx_act_crot[cs], p->hmx_wgt_crot[0],
                                            p->hmx_out_crot[0], p->hmx_bias_buf[0],
                                            1u, 2048u, 1u, 1);
        }
        if (c > 0u) {
            float l2c = moe_fitq_hmx_h4_store_chunk(p, m, ns, (c - 1u) * 64u, 64u, wid, nw,
                                                    (nw > 1u) ? &p->dyn_up[ns].v : NULL);
            if (l2c > local_max_l2_dn) local_max_l2_dn = l2c;
        }
        if (wid == 0u) moe_fitq_hmx_wait(p, sub_rc);
        if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return -1;

        /* Step c.2: HMX(up, chunk c) [T9] || Epi(gate, chunk c) + pack_act(chunk c+1) [8T] */
        sub_rc = Q4_OK;
        if (wid == 0u) {
            __atomic_store_n(&p->dyn_up[cs].v, 0u, __ATOMIC_RELAXED);
            sub_rc = moe_fitq_hmx_submit_ex(p, 1u, p->hmx_act_crot[cs], p->hmx_wgt_crot[1],
                                            p->hmx_out_crot[1], p->hmx_bias_buf[1],
                                            1u, 2048u, 1u, 1);
        }
        moe_fitq_hmx_epi_gate_fused(p, 0u, 0u, cs, cm, 1, m, wid, nw,
                                    (cm >= 16u && nw > 1u) ? &p->dyn_gate[cs].v : NULL);
        if (c + 1u < n_chunks) {
            const uint32_t nm0 = (c + 1u) * 64u;
            const uint32_t ncm = (nt - nm0 > 64u) ? 64u : (nt - nm0);
            (void)moe_fitq_hmx_pack_gu_act_chunk(p, grp, m, nm0, ncm, ns, 1, wid, nw);
        }
        if (wid == 0u) moe_fitq_hmx_wait(p, sub_rc);
        if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return -1;
    }

    /* Work A_end: Drain final chunk H4_store + unpack ALL 4 down bands ONCE into wgt_crot[0]! */
    {
        const uint32_t last_c  = n_chunks - 1u;
        const uint32_t last_m0 = last_c * 64u;
        const uint32_t last_cm = nt - last_m0;
        float l2c = moe_fitq_hmx_h4_store_chunk(p, m, last_c & 1u, last_m0, last_cm, wid, nw,
                                                (last_cm >= 16u && nw > 1u) ? &p->dyn_up[last_c & 1u].v : NULL);
        if (l2c > local_max_l2_dn) local_max_l2_dn = l2c;
        p->hmx_w_max_l2[wid] = local_max_l2_dn;
    }
    moe_fitq_hmx_prep1_dn4(p, d_tiles, m, 0u, wid, nw);
    if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1;

    /* Work B0: Build ALL 4 down band biases ONCE + pack chunk 0 down act + handoff_next! */
    float max_l2_dn = 0.0f;
    for (uint32_t w = 0u; w < nw; ++w) {
        if (p->hmx_w_max_l2[w] > max_l2_dn) max_l2_dn = p->hmx_w_max_l2[w];
    }
    const float bp_d[2] = { 1.0001f * sqrtf(max_l2_dn), m->hd.unit_f32 };
    moe_fitq_hmx_prep2_dn4(p, m, 0u, bp_d, 1, wid, nw);
    moe_fitq_hmx_pack_dn_u8_chunk(p, 0u, 64u, 0u, wid, nw);
    if (wid == 0u) {
        __atomic_store_n(&p->dyn_dn[0].v, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&p->dyn_dn[1].v, 0u, __ATOMIC_RELAXED);
        p->ddr_bytes += ed->total_bytes;
        moe_fitq_handoff_next(p, hi, cur, nxt);
    }
    if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1;

    /* Phase B Chunk Loop: Stationary 4-band down across ALL chunks with ping-pong act & out! */
    const uint32_t *dn_bias_4b = (const uint32_t *)p->hmx_wgt_crot[1];
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t cs = c & 1u;
        const uint32_t ns = cs ^ 1u;
        uint8_t *dn_out_cur = p->hmx_wgt_crot[1] + 32768u + (size_t)cs * 262144u;
        uint8_t *dn_out_prv = p->hmx_wgt_crot[1] + 32768u + (size_t)ns * 262144u;
        int sub_rc = Q4_OK;
        if (wid == 0u) {
            __atomic_store_n(&p->dyn_dn[cs].v, 0u, __ATOMIC_RELAXED);
            sub_rc = moe_fitq_hmx_submit_ex(p, 0u, p->hmx_act_crot[cs], p->hmx_wgt_crot[0],
                                            dn_out_cur, dn_bias_4b, 1u, 512u, 4u, 1);
        }
        if (c > 0u) {
            const uint32_t pm0 = (c - 1u) * 64u;
            moe_fitq_hmx_epi_down4_fused(p, wid, nw, dn_out_prv,
                                         p->u8c->dn_sx_all + pm0, p->u8c->dn_dc_all + pm0,
                                         pm0, 64u, 1, grp, m,
                                         (nw > 1u) ? &p->dyn_dn[ns].v : NULL);
        }
        if (c + 1u < n_chunks) {
            const uint32_t nm0 = (c + 1u) * 64u;
            const uint32_t ncm = (nt - nm0 > 64u) ? 64u : (nt - nm0);
            moe_fitq_hmx_pack_dn_u8_chunk(p, nm0, ncm, ns, wid, nw);
        }
        if (wid == 0u) moe_fitq_hmx_wait(p, sub_rc);
        if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1;
        if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return -1;
    }

    /* Work B_end: Drain final chunk 4-band down epilogue! */
    {
        const uint32_t last_c  = n_chunks - 1u;
        const uint32_t last_m0 = last_c * 64u;
        const uint32_t last_cm = nt - last_m0;
        const uint8_t *dn_out_last = p->hmx_wgt_crot[1] + 32768u + (size_t)(last_c & 1u) * 262144u;
        moe_fitq_hmx_epi_down4_fused(p, wid, nw, dn_out_last,
                                     p->u8c->dn_sx_all + last_m0, p->u8c->dn_dc_all + last_m0,
                                     last_m0, last_cm, 1, grp, m,
                                     (last_cm >= 16u && nw > 1u) ? &p->dyn_dn[last_c & 1u].v : NULL);
    }
    if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1;
    return Q4_OK;
}

/* Wave 3B (M1 + M2): 8-barrier expert engine (down from 17 barriers!), W8A8 gate lowered to
 * cm >= 17, 1x/layer M1 U8 cache hit, and stationary weights dispatch for nt > 64!
 * Out-of-line so moe_fitq_layer_pipe_worker / q4_moe_layer_forward stack stays <= 3,648 B! */
static __attribute__((noinline)) int moe_fitq_hmx_run_expert(
        moe_fitq_layer_pipe_t *p, uint32_t wid, uint32_t nw, uint32_t n_other,
        uint32_t hi, uint32_t cur, uint32_t nxt,
        const moe_group_t *grp, const q4_expert_desc_t *ed,
        const uint8_t *ebase, moe_fitq_meta_t *m, uint32_t *seq) {
    const uint32_t nt = moe_pipe_grp_nt(p, grp);
    const uint32_t hmx_chunk_cap = (p->ctx->max_batch_k >= 64u) ? 64u
                                 : ((p->ctx->max_batch_k > 0u) ? p->ctx->max_batch_k : 1u);

    /* Hot expert stationary-weights 2-phase W8A8 path (nt > 64 -> 1x gate/up/down unpack!). */
    if (nt > 64u && hmx_chunk_cap >= 64u && m->u8_cache_match &&
        p->u8c && p->u8c->valid && p->u8c->dn_u8_all != NULL && p->u8c->dn_cap_toks >= nt) {
        return moe_fitq_hmx_run_expert_stationary(p, wid, nw, n_other, hi, cur, nxt,
                                                  grp, ed, ebase, m, seq);
    }

    const uint32_t unpack_nw_gu = (nw < 128u) ? nw : 128u;
    const uint8_t *g_base = ebase + ed->gate_off;
    const uint8_t *u_base = ebase + ed->up_off;
    const uint8_t *d_base = ebase + ed->down_off;
    const uint32_t *g_tiles = (const uint32_t *)(g_base + m->hg.tiles_off);
    const uint32_t *u_tiles = (const uint32_t *)(u_base + m->hu.tiles_off);

    for (uint32_t m0 = 0u; m0 < nt; m0 += hmx_chunk_cap) {
        const uint32_t cm = ((nt - m0) > hmx_chunk_cap) ? hmx_chunk_cap : (nt - m0);
        const int use_w8a8 = (cm >= 17u) ? 1 : 0; /* Wave 3B (M2): lowered from 33 -> 17! */
        const uint32_t n_m32 = use_w8a8 ? ((cm + 63u) >> 6) : ((cm + 31u) >> 5);
        const int is_last_chunk = (m0 + cm >= nt) ? 1 : 0;

        /* Work 0: Fused H0 (M1 U8 cache hit or quant -> act_crot[0]) + gate prep1(wgt[0], part[0]) + dn_meta */
        p->hmx_w_max_l2[wid] = moe_fitq_hmx_pack_gu_act_chunk(p, grp, m, m0, cm, 0u, use_w8a8, wid, nw);
        moe_fitq_hmx_prep1_slot(p, g_tiles, m->hg.code_id, m->g_nw, 128u, 0u, 0u, wid, unpack_nw_gu);
        if (wid == 0u) {
            if (m0 == 0u) moe_fitq_load_dn_meta(ebase, ed, m);
            p->hmx_err = Q4_OK;
            __atomic_store_n(&p->dyn_gate[0].v, 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&p->dyn_up[0].v,   0u, __ATOMIC_RELAXED);
            __atomic_store_n(&p->dyn_dn[0].v,   0u, __ATOMIC_RELAXED);
        }
        if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1; /* BARRIER 1 */

        const uint32_t *d_tiles = m->dn_ok ? (const uint32_t *)(d_base + m->hd.tiles_off) : NULL;
        int dn_hmx_ok = (m->dn_ok && m->hd.code_id <= 3u && m->hd.rot_out <= 512u && d_tiles != NULL) ? 1 : 0;
#ifdef __hexagon__
        if (dn_hmx_ok && (((uintptr_t)d_tiles & 127u) != 0u)) dn_hmx_ok = 0;
#endif
        if (!dn_hmx_ok) {
            if (wid == 0u) {
                p->fallback_mask[hi] = 1u;
                moe_fitq_handoff_next(p, hi, cur, nxt);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1;
            return Q4_OK;
        }
        if (wid == 0u && m0 == 0u) p->ctx->moe_hmx_experts_run++;

        float max_l2_gu = 0.0f;
        for (uint32_t w = 0u; w < nw; ++w) {
            if (p->hmx_w_max_l2[w] > max_l2_gu) max_l2_gu = p->hmx_w_max_l2[w];
        }
        const float c_norm_gu = 1.0001f * sqrtf(max_l2_gu);
        const float bp_g[2] = { c_norm_gu, m->hg.unit_f32 };
        const float bp_u[2] = { c_norm_gu, m->hu.unit_f32 };

        /* Work 1: gate prep2(part[0] -> bias[0], sc_dc[0]) + up prep1(wgt[1], part[1]) */
        moe_fitq_hmx_prep2_slot(p, m->gsrow, 0u, 0u, 0u, bp_g, use_w8a8, wid, nw, unpack_nw_gu);
        moe_fitq_hmx_prep1_slot(p, u_tiles, m->hu.code_id, m->u_nw, 128u, 1u, 1u, wid, unpack_nw_gu);
        if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1; /* BARRIER 2 */

        /* Work 2: Thread-9 HMX(gate -> out_crot[0]) || 8T up prep2(part[1] -> bias[1], sc_dc[1]) */
        {
            int sub_rc = Q4_OK;
            if (wid == 0u) {
                sub_rc = moe_fitq_hmx_submit_ex(p, 0u, p->hmx_act_crot[0], p->hmx_wgt_crot[0],
                                                p->hmx_out_crot[0], p->hmx_bias_buf[0],
                                                n_m32, 2048u, 1u, use_w8a8);
            }
            moe_fitq_hmx_prep2_slot(p, m->usrow, 1u, 1u, 1u, bp_u, use_w8a8, wid, nw, unpack_nw_gu);
            if (wid == 0u) moe_fitq_hmx_wait(p, sub_rc);
            if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1; /* BARRIER 3 */
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return -1;
        }

        /* Work 3: Thread-9 HMX(up -> out_crot[1]) || 8T Epi(gate -> g_buf) + down prep1(ALL 4 bands -> wgt[0], part[0]) */
        {
            int sub_rc = Q4_OK;
            if (wid == 0u) {
                sub_rc = moe_fitq_hmx_submit_ex(p, 1u, p->hmx_act_crot[0], p->hmx_wgt_crot[1],
                                                p->hmx_out_crot[1], p->hmx_bias_buf[1],
                                                n_m32, 2048u, 1u, use_w8a8);
            }
            moe_fitq_hmx_epi_gate_fused(p, 0u, 0u, 0u, cm, use_w8a8, m, wid, nw,
                                        (cm >= 16u && nw > 1u) ? &p->dyn_gate[0].v : NULL);
            moe_fitq_hmx_prep1_dn4(p, d_tiles, m, 0u, wid, nw);
            if (wid == 0u) moe_fitq_hmx_wait(p, sub_rc);
            if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1; /* BARRIER 4 */
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return -1;
        }

        /* Work 4: 1-Pass L1D Fused Epi(up) + SwiGLU + FWHT-512 + Quant/Pack(K=512 -> act_crot[0], sx_m[1], dc_d[1]) */
        {
            float *l1_swz = p->ctx->worker_dq + (size_t)wid * 12288u; /* <= 8 KiB [4][512] */
            float *l1_u   = l1_swz + 2048u;                           /* 2 KiB [512] */
            const int has_urot = (m->hu.rot_out > 1u || m->has_uos) ? 1 : 0;
            const uint8_t *uos = m->has_uos ? m->uos : NULL;
            const uint8_t *dsg = m->has_d_in ? m->d_insign : NULL;
            const float dc_d   = moe_fitq_hmx_dc_coeff(&m->hd) * (use_w8a8 ? 256.0f : 1.0f);
            const float *sc_u  = p->hmx_sc_dc[1];
            const float *sx_u  = p->hmx_sx_m[0];
            const float *dc_u  = p->hmx_dc_u[0];
            float *sx_dn       = p->hmx_sx_m[1];
            float *dc_dn       = p->hmx_dc_d[1];
            float local_max_l2 = 0.0f;

            uint32_t *dyn_up_cur = (cm >= 16u && nw > 1u) ? &p->dyn_up[0].v : NULL;
            if (use_w8a8) {
                uint8_t *l1_u8 = (uint8_t *)(l1_u + 512u); /* 2 KiB (4 x 512) */
                const uint32_t tot_q = n_m32 * 16u;
                uint32_t q = dyn_up_cur ? __atomic_fetch_add(dyn_up_cur, 1u, __ATOMIC_RELAXED) : wid;
                for (; q < tot_q;
                     q = dyn_up_cur ? __atomic_fetch_add(dyn_up_cur, 1u, __ATOMIC_RELAXED) : (q + nw)) {
                    const uint32_t mi   = q >> 4;
                    const uint32_t lq   = q & 15u;
                    const uint32_t t0_c = mi * 64u + lq * 4u;
                    if (t0_c < cm) {
                        const uint8_t *out_q = p->hmx_out_crot[1] + (size_t)mi * 65536u + (size_t)lq * 128u;
#ifdef __hexagon__
                        q4_hmx_epi_fitq_w8a8_quad_v81(out_q, sc_u, sx_u + t0_c, dc_u + t0_c, l1_swz);
#else
                        moe_fitq_hmx_epi_w8a8_quad_host(out_q, sc_u, sx_u + t0_c, dc_u + t0_c, l1_swz);
#endif
                    }
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        const uint32_t t = t0_c + s;
                        uint8_t *u8_dst = l1_u8 + (size_t)s * 512u;
                        if (t < cm) {
                            float *gs = p->g_buf + (size_t)t * 512u;
#ifdef __hexagon__
                            q4_hvx_deswizzle_512_f32_v81(l1_swz + (size_t)s * 512u, l1_u);
#else
                            moe_fitq_hvx_deswizzle_512_host(l1_swz + (size_t)s * 512u, l1_u);
#endif
                            if (has_urot) q4_fitq_rot_out_inplace(l1_u, 512u, m->hu.rot_out, uos);
#ifdef __hexagon__
                            if (p->use_hvx_base && (((uintptr_t)gs | (uintptr_t)l1_u) & 127u) == 0u) {
                                q4_hvx_silu_mul_f32_v81(gs, l1_u, 512u);
                            } else
#endif
                            {
                                for (uint32_t i = 0u; i < 512u; ++i) gs[i] = moe_silu(gs[i]) * l1_u[i];
                            }
                            q4_fitq_rot_in_inplace(gs, 512u, m->hd.rot_in, dsg);
                            int32_t sum_a8 = 0;
                            float l2_a = 0.0f;
#ifdef __hexagon__
                            q4_hmx_quant_act_u8_full_v81(gs, 512u, u8_dst, &sx_dn[t], &sum_a8, &l2_a);
#else
                            moe_fitq_hmx_quant_act_u8_host(gs, 512u, u8_dst, &sx_dn[t], &sum_a8, &l2_a);
#endif
                            dc_dn[t] = dc_d * (float)sum_a8;
                            if (l2_a > local_max_l2) local_max_l2 = l2_a;
                        } else {
                            memset(u8_dst, 0x80, 512u);
                            sx_dn[t] = 0.0f;
                            dc_dn[t] = 0.0f;
                        }
                    }
#ifdef __hexagon__
                    q4_hmx_pack_act_quad_u8_v81(l1_u8, p->hmx_act_crot[mi] + (size_t)lq * 128u, 512u);
#else
                    memcpy(p->hmx_act_crot[mi] + (size_t)(lq * 4u) * 512u, l1_u8, 4u * 512u);
#endif
                }
            } else {
                uint16_t *l1_u16 = (uint16_t *)(l1_u + 512u); /* 2 KiB (2 x 512) */
                const uint32_t tot_rp = n_m32 * 16u;
                uint32_t rp = dyn_up_cur ? __atomic_fetch_add(dyn_up_cur, 1u, __ATOMIC_RELAXED) : wid;
                for (; rp < tot_rp;
                     rp = dyn_up_cur ? __atomic_fetch_add(dyn_up_cur, 1u, __ATOMIC_RELAXED) : (rp + nw)) {
                    const uint32_t mi    = rp >> 4;
                    const uint32_t lpair = rp & 15u;
                    const uint32_t t0_c  = mi * 32u + lpair * 2u;
                    if (t0_c < cm) {
                        const uint16_t *out_rp = (const uint16_t *)(
                            p->hmx_out_crot[1] + (size_t)mi * 16u * 2048u + (size_t)lpair * 128u);
#ifdef __hexagon__
                        q4_hmx_epi_fitq_w8a16_rowpair_v81(out_rp, sc_u, sx_u + t0_c, dc_u + t0_c, l1_swz);
#else
                        moe_fitq_hmx_epi_w8a16_rowpair_host(out_rp, sc_u, sx_u + t0_c, dc_u + t0_c, l1_swz);
#endif
                    }
                    for (uint32_t s = 0u; s < 2u; ++s) {
                        const uint32_t t = t0_c + s;
                        uint16_t *u16_dst = l1_u16 + (size_t)s * 512u;
                        if (t < cm) {
                            float *gs = p->g_buf + (size_t)t * 512u;
#ifdef __hexagon__
                            q4_hvx_deswizzle_512_f32_v81(l1_swz + (size_t)s * 512u, l1_u);
#else
                            moe_fitq_hvx_deswizzle_512_host(l1_swz + (size_t)s * 512u, l1_u);
#endif
                            if (has_urot) q4_fitq_rot_out_inplace(l1_u, 512u, m->hu.rot_out, uos);
#ifdef __hexagon__
                            if (p->use_hvx_base && (((uintptr_t)gs | (uintptr_t)l1_u) & 127u) == 0u) {
                                q4_hvx_silu_mul_f32_v81(gs, l1_u, 512u);
                            } else
#endif
                            {
                                for (uint32_t i = 0u; i < 512u; ++i) gs[i] = moe_silu(gs[i]) * l1_u[i];
                            }
                            q4_fitq_rot_in_inplace(gs, 512u, m->hd.rot_in, dsg);
                            int32_t sum_a16 = 0;
                            float l2_a = 0.0f;
#ifdef __hexagon__
                            q4_hmx_quant_act_u16_full_v81(gs, 512u, u16_dst, &sx_dn[t], &sum_a16, &l2_a);
#else
                            moe_fitq_hmx_quant_act_u16_host(gs, 512u, u16_dst, &sx_dn[t], &sum_a16, &l2_a);
#endif
                            dc_dn[t] = dc_d * (float)sum_a16;
                            if (l2_a > local_max_l2) local_max_l2 = l2_a;
                        } else {
                            for (uint32_t c = 0u; c < 512u; ++c) u16_dst[c] = 0x8000u;
                            sx_dn[t] = 0.0f;
                            dc_dn[t] = 0.0f;
                        }
                    }
#ifdef __hexagon__
                    q4_hmx_pack_row_32xK_hf_pairs_v81(l1_u16, p->hmx_act_crot[mi] + (size_t)lpair * 128u,
                                                      512u, 1u);
#else
                    memcpy((uint16_t *)p->hmx_act_crot[mi] + (size_t)(lpair * 2u) * 512u,
                           l1_u16, 2u * 512u * sizeof(uint16_t));
#endif
                }
            }
            p->hmx_w_max_l2[wid] = local_max_l2;
        }
        if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1; /* BARRIER 5 */

        /* Work 5: Build ALL 4 down band biases -> wgt_crot[1]+0..32K & sc_dc[0..3]! */
        float max_l2_dn = 0.0f;
        for (uint32_t w = 0u; w < nw; ++w) {
            if (p->hmx_w_max_l2[w] > max_l2_dn) max_l2_dn = p->hmx_w_max_l2[w];
        }
        const float bp_d[2] = { 1.0001f * sqrtf(max_l2_dn), m->hd.unit_f32 };
        moe_fitq_hmx_prep2_dn4(p, m, 0u, bp_d, use_w8a8, wid, nw);
        if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1; /* BARRIER 6 */

        /* Work 6: Thread-9 batched 4-band HMX(down b=0..3 -> wgt_crot[1]+32K..288K) || wid==0 handoff_next! */
        {
            const uint32_t *dn_bias_4b = (const uint32_t *)p->hmx_wgt_crot[1];
            uint8_t        *dn_out_4b  = p->hmx_wgt_crot[1] + 32768u;
            int sub_rc = Q4_OK;
            if (wid == 0u) {
                sub_rc = moe_fitq_hmx_submit_ex(p, 0u, p->hmx_act_crot[0], p->hmx_wgt_crot[0],
                                                dn_out_4b, dn_bias_4b, n_m32, 512u, 4u, use_w8a8);
                if (is_last_chunk) {
                    p->ddr_bytes += ed->total_bytes;
                    moe_fitq_handoff_next(p, hi, cur, nxt);
                }
                moe_fitq_hmx_wait(p, sub_rc);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1; /* BARRIER 7 */
            if (__atomic_load_n(&p->hmx_err, __ATOMIC_ACQUIRE) != Q4_OK) return -1;
        }

        /* Work 7: All 4 down bands 1-pass L1D fused epilogue -> deferred NT scatter to y_slots/y_routed! */
        moe_fitq_hmx_epi_down4_fused(p, wid, nw, p->hmx_wgt_crot[1] + 32768u,
                                     p->hmx_sx_m[1], p->hmx_dc_d[1],
                                     m0, cm, use_w8a8, grp, m,
                                     (cm >= 16u && nw > 1u) ? &p->dyn_dn[0].v : NULL);
        if (q4_submk_barrier(&p->bar, wid, n_other, seq) != Q4_OK) return -1; /* BARRIER 8 */
    }
    return Q4_OK;
}

static void moe_fitq_layer_pipe_worker(void *arg, uint32_t wid, uint32_t nw) {
    moe_fitq_layer_pipe_t *p = (moe_fitq_layer_pipe_t *)arg;
    const uint32_t n_other = (nw > 1u) ? (nw - 1u) : 0u;
    uint32_t seq = 0u;
    int32_t *acc_pool = p->fq_ws->acc;
    float *my_xrot = p->ctx->worker_dq + (size_t)wid * 12288u;

    /* Prologue: wid==0 dmlinks hi=1 into vslot[1], then waits ONLY on slot 0 and loads meta[0] */
    if (wid == 0u) {
#ifdef __hexagon__
        const int g0_inflight = p->cur_in_vtcm[0];
        p->cur_in_vtcm[1] = 0;
        if (p->n_hits > 1u && p->dma && p->can_udma) {
            const moe_group_t *g1 = &p->groups[p->hit_list[1]];
            const q4_expert_desc_t *ed1 = &p->layer_ed[g1->expert_id];
            if (g1->ddr_va != 0ULL && ed1->total_bytes <= p->vslot_bytes) {
                int lrc = g0_inflight
                    ? q4_dma_link_1d_va64(p->dma, 0u, 1u, p->vslot[1],
                                          g1->ddr_va, ed1->total_bytes, 1)
                    : q4_dma_copy_async_1d_va64(p->dma, 1u, p->vslot[1],
                                                g1->ddr_va, ed1->total_bytes, 1);
                if (lrc == Q4_OK) {
                    p->cur_in_vtcm[1] = 1;
                } else if (q4_va_is_ext40(g1->ddr_va)) {
                    q4_submk_barrier_set_err(&p->bar, Q4_ERR_MISS_IO_FAIL);
                }
            }
        }
        if (g0_inflight && p->dma) {
            uint64_t dw0 = q4_read_pcycles();
            (void)q4_dma_wait_slot(p->dma, 0u);
            p->dma_wait_cyc += q4_read_pcycles() - dw0;
        }
#endif
        const moe_group_t *g0 = &p->groups[p->hit_list[0]];
        const q4_expert_desc_t *ed0 = &p->layer_ed[g0->expert_id];
        const uint8_t *eb0 = p->cur_in_vtcm[0] ? p->vslot[0] : g0->ddr_ptr;
        if (!eb0) {
            q4_submk_barrier_set_err(&p->bar, Q4_ERR_MISS_IO_FAIL);
        } else {
            moe_fitq_load_gu_meta(eb0, ed0, p, &p->meta[0]);
            if (p->meta[0].gu_ok && p->batch_k <= Q4_MAX_BATCH_K) {
                p->need_layer_quant = 1;
                p->meta[0].gu_cache_match = 1u;
            }
            /* Wave 3B (M1): Populate 1x/layer pre-FWHT-512 + U8 activation cache in idle buf_qkvz! */
            if (p->meta[0].gu_ok && p->use_hmx_moe && p->has_w8a8_expert &&
                p->u8c != NULL && p->u8c->can_populate && !p->u8c->valid &&
                p->u8c->u8_all != NULL && p->u8c->s_tok == p->batch_k) {
                p->need_u8_layer_quant = 1;
                p->meta[0].u8_cache_match = 1u;
            }
        }
    }
    if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

    /* Parallel layer-shared x_in[0..batch_k-1] FWHT+quant ONCE for all hit FITQ experts!
     * Note: read need_layer_quant / need_u8_layer_quant as immutable barrier-guarded flags. */
    if (p->need_layer_quant || p->need_u8_layer_quant) {
        const moe_fitq_meta_t *m0 = &p->meta[0];
        const uint8_t *sg0 = m0->has_g_in ? m0->g_insign : NULL;
        if (p->need_layer_quant) {
            for (uint32_t t = wid; t < p->batch_k; t += nw) {
                moe_fitq_quant_one_tok(p->x_in + (size_t)t * 2048u, m0->hg.rot_in, sg0,
                                       my_xrot, p->gu_xq_all + (size_t)t * 2048u,
                                       &p->gu_sc_all[t], &p->gu_sum_all[t], p->use_hvx_base);
            }
            if (wid == 0u) {
                p->cached_rot_in    = m0->hg.rot_in;
                p->cached_has_signs = (uint16_t)m0->has_g_in;
                if (m0->has_g_in) memcpy(p->cached_gu_signs, m0->g_insign, 256u);
                p->cached_valid     = 1;
            }
        }
        if (p->need_u8_layer_quant) {
            moe_layer_u8_cache_t *u8c = p->u8c;
            for (uint32_t t = wid; t < p->batch_k; t += nw) {
                memcpy(my_xrot, p->x_in + (size_t)t * 2048u, 2048u * sizeof(float));
                q4_fitq_rot_in_inplace(my_xrot, 2048u, m0->hg.rot_in, sg0);
#ifdef __hexagon__
                q4_hmx_quant_act_u8_full_v81(my_xrot, 2048u, u8c->u8_all + (size_t)t * 2048u,
                                             &u8c->sx_all[t], &u8c->sum_all[t], &u8c->l2_all[t]);
#else
                moe_fitq_hmx_quant_act_u8_host(my_xrot, 2048u, u8c->u8_all + (size_t)t * 2048u,
                                               &u8c->sx_all[t], &u8c->sum_all[t], &u8c->l2_all[t]);
#endif
            }
            if (wid == 0u) {
                u8c->rot_in    = m0->hg.rot_in;
                u8c->has_signs = (uint16_t)m0->has_g_in;
                if (m0->has_g_in) memcpy(u8c->in_signs, m0->g_insign, 256u);
                u8c->valid     = 1;
            }
        }
        if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
    }

    for (uint32_t hi = 0u; hi < p->n_hits; hi++) {
        const uint32_t cur = hi & 1u;
        const uint32_t nxt = cur ^ 1u;
        const moe_group_t *grp = &p->groups[p->hit_list[hi]];
        const q4_expert_desc_t *ed = &p->layer_ed[grp->expert_id];
        const uint8_t *ebase = p->cur_in_vtcm[cur] ? p->vslot[cur] : grp->ddr_ptr;
        moe_fitq_meta_t *m = &p->meta[cur];
        const uint32_t nt = moe_pipe_grp_nt(p, grp);

        if (!m->gu_ok || !ebase || nt == 0u) {
            if (wid == 0u) {
                p->fallback_mask[hi] = 1u;
                moe_fitq_handoff_next(p, hi, cur, nxt);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            continue;
        }

        const uint8_t *g_base = ebase + ed->gate_off;
        const uint8_t *u_base = ebase + ed->up_off;
        const uint8_t *d_base = ebase + ed->down_off;
        const uint32_t *g_tiles = (const uint32_t *)(g_base + m->hg.tiles_off);
        const uint32_t *u_tiles = (const uint32_t *)(u_base + m->hu.tiles_off);
        const int use_hvx_gu = (p->use_hvx_base &&
                                ((((uintptr_t)g_tiles | (uintptr_t)u_tiles) & 127u) == 0u));

        /* Wave 3A (P3): Raise HMX gate M >= 6 so DFlash2 B=8 verify cold experts (M=1..5) stay on HVX! */
        if (p->use_hmx_moe && nt >= 6u &&
            m->hg.code_id <= 3u && m->hu.code_id <= 3u &&
            m->hg.rot_out <= 512u && m->hu.rot_out <= 512u
#ifdef __hexagon__
            && use_hvx_gu
#endif
            ) {
            if (moe_fitq_hmx_run_expert(p, wid, nw, n_other, hi, cur, nxt,
                                        grp, ed, ebase, m, &seq) != Q4_OK) {
                return;
            }
            continue;
        }

        for (uint32_t t0 = 0u; t0 < nt; ) {
            const uint32_t rem       = nt - t0;
            /* Arm 27b: rem == 3 padded to single k4 pass (0-ULP exact, 33%-60% faster than k2+k1!). */
            const uint32_t step_real = (rem >= 4u) ? 4u : ((rem == 3u) ? 3u : ((rem >= 2u) ? 2u : 1u));
            const uint32_t step      = (step_real == 3u) ? 4u : step_real;
            const int is_last_strip  = (t0 + step_real >= nt) ? 1 : 0;

            /* Activation strip gather or per-expert fallback quant (0 copy when step==1 & hit!) */
            const int8_t *cur_xq;
            if (step == 1u && m->gu_cache_match) {
                cur_xq = p->gu_xq_all + (size_t)moe_pipe_grp_tok(p, grp, t0) * 2048u;
            } else {
                if (m->gu_cache_match) {
                    for (uint32_t s = wid; s < step_real; s += nw) {
                        uint32_t tok = moe_pipe_grp_tok(p, grp, t0 + s);
                        memcpy(p->gu_xq_strip + (size_t)s * 2048u,
                               p->gu_xq_all + (size_t)tok * 2048u, 2048u);
                        p->gu_sc_strip[s]  = p->gu_sc_all[tok];
                        p->gu_sum_strip[s] = p->gu_sum_all[tok];
                    }
                } else {
                    const uint8_t *sg = m->has_g_in ? m->g_insign : NULL;
                    for (uint32_t s = wid; s < step_real; s += nw) {
                        uint32_t tok = moe_pipe_grp_tok(p, grp, t0 + s);
                        moe_fitq_quant_one_tok(p->x_in + (size_t)tok * 2048u, m->hg.rot_in, sg,
                                               my_xrot, p->gu_xq_strip + (size_t)s * 2048u,
                                               &p->gu_sc_strip[s], &p->gu_sum_strip[s],
                                               p->use_hvx_base);
                    }
                }
                if (step_real == 3u && wid == ((nw > 3u) ? 3u : 0u)) {
                    memset(p->gu_xq_strip + 3u * 2048u, 0, 2048u);
                    p->gu_sc_strip[3]  = 0.0f;
                    p->gu_sum_strip[3] = 0;
                }
                if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
                cur_xq = p->gu_xq_strip;
            }

            /* STAGE 1: Gate + Up GEMV (all 8 HVX workers on v81, all 6 HVX workers on v79; 0 scalar VTCM) */
            if (nw == 8u) {
                const int is_u     = (wid >= 4u) ? 1 : 0;
                const uint32_t sp  = is_u ? (wid - 4u) : wid;
                const uint32_t kt0 = sp * 32u;
                const uint32_t nw_m = is_u ? m->u_nw : m->g_nw;
                const uint32_t *tp = (is_u ? u_tiles : g_tiles) + (size_t)kt0 * nw_m * 32u;
                q4_fitq_run_slice(tp, is_u ? m->hu.code_id : m->hg.code_id,
                                  cur_xq + (size_t)kt0 * 16u, 2048u,
                                  acc_pool + (size_t)wid * step * 512u, 32u, step, use_hvx_gu);
            } else if (nw == 6u) {
                static const uint32_t k6_off[3] = { 0u, 44u, 86u };
                static const uint32_t k6_cnt[3] = { 44u, 42u, 42u };
                const int is_u     = (wid >= 3u) ? 1 : 0;
                const uint32_t sp  = is_u ? (wid - 3u) : wid;
                const uint32_t kt0 = k6_off[sp];
                const uint32_t ktc = k6_cnt[sp];
                const uint32_t nw_m = is_u ? m->u_nw : m->g_nw;
                const uint32_t *tp = (is_u ? u_tiles : g_tiles) + (size_t)kt0 * nw_m * 32u;
                q4_fitq_run_slice(tp, is_u ? m->hu.code_id : m->hg.code_id,
                                  cur_xq + (size_t)kt0 * 16u, 2048u,
                                  acc_pool + (size_t)wid * step * 512u, ktc, step, use_hvx_gu);
            } else {
                for (uint32_t tid = 0u; tid < 8u; tid++) {
                    const int is_u     = (tid >= 4u) ? 1 : 0;
                    const uint32_t sp  = is_u ? (tid - 4u) : tid;
                    const uint32_t kt0 = sp * 32u;
                    const uint32_t nw_m = is_u ? m->u_nw : m->g_nw;
                    const uint32_t *tp = (is_u ? u_tiles : g_tiles) + (size_t)kt0 * nw_m * 32u;
                    q4_fitq_run_slice(tp, is_u ? m->hu.code_id : m->hg.code_id,
                                      cur_xq + (size_t)kt0 * 16u, 2048u,
                                      acc_pool + (size_t)tid * step * 512u, 32u, step, use_hvx_gu);
                }
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

            /* STAGE 2A: Parallel Gate/Up Reduce + Epilogue + Down Meta Copy (0 idle workers!) */
            if (nw == 8u) {
                if (step == 1u) {
                    const uint32_t tok = moe_pipe_grp_tok(p, grp, t0);
                    const float sc0   = m->gu_cache_match ? p->gu_sc_all[tok]  : p->gu_sc_strip[0];
                    const int32_t sm0 = m->gu_cache_match ? p->gu_sum_all[tok] : p->gu_sum_strip[0];
                    if (wid == 0u) {
                        int32_t *ga = acc_pool;
                        q4_fitq_acc_add_512(ga, acc_pool + 512u);
                        q4_fitq_acc_add_512(ga, acc_pool + 1024u);
                        q4_fitq_acc_add_512(ga, acc_pool + 1536u);
                        q4_hvx_fitq_epilogue_512_v81(ga, m->gsrow, sc0 * m->hg.unit_f32, sm0,
                                                     m->hg.c256, p->g_buf);
                        if (m->hg.rot_out > 1u || m->has_gos) {
                            q4_fitq_rot_out_inplace(p->g_buf, 512u, m->hg.rot_out,
                                                    m->has_gos ? m->gos : NULL);
                        }
                    } else if (wid == 1u) {
                        int32_t *ua = acc_pool + 4u * 512u;
                        q4_fitq_acc_add_512(ua, acc_pool + 5u * 512u);
                        q4_fitq_acc_add_512(ua, acc_pool + 6u * 512u);
                        q4_fitq_acc_add_512(ua, acc_pool + 7u * 512u);
                        q4_hvx_fitq_epilogue_512_v81(ua, m->usrow, sc0 * m->hu.unit_f32, sm0,
                                                     m->hu.c256, p->u_buf);
                        if (m->hu.rot_out > 1u || m->has_uos) {
                            q4_fitq_rot_out_inplace(p->u_buf, 512u, m->hu.rot_out,
                                                    m->has_uos ? m->uos : NULL);
                        }
                    } else if (wid == 2u && t0 == 0u) {
                        moe_fitq_load_dn_meta(ebase, ed, m);
                    }
                } else { /* step == 2 or 4 (step_real in {2, 3, 4}) */
                    if (wid < step_real) {
                        const uint32_t s = wid;
                        int32_t *ga = acc_pool + (size_t)s * 512u;
                        q4_fitq_acc_add_512(ga, acc_pool + ((size_t)1u * step + s) * 512u);
                        q4_fitq_acc_add_512(ga, acc_pool + ((size_t)2u * step + s) * 512u);
                        q4_fitq_acc_add_512(ga, acc_pool + ((size_t)3u * step + s) * 512u);
                        float *gy = p->g_buf + (size_t)s * 512u;
                        q4_hvx_fitq_epilogue_512_v81(ga, m->gsrow, p->gu_sc_strip[s] * m->hg.unit_f32,
                                                     p->gu_sum_strip[s], m->hg.c256, gy);
                        if (m->hg.rot_out > 1u || m->has_gos) {
                            q4_fitq_rot_out_inplace(gy, 512u, m->hg.rot_out,
                                                    m->has_gos ? m->gos : NULL);
                        }
                        if (step_real == 4u && wid == 0u && t0 == 0u) {
                            moe_fitq_load_dn_meta(ebase, ed, m);
                        }
                    } else if (wid >= 4u && (wid - 4u) < step_real) {
                        const uint32_t s = wid - 4u;
                        int32_t *ua = acc_pool + ((size_t)4u * step + s) * 512u;
                        q4_fitq_acc_add_512(ua, acc_pool + ((size_t)5u * step + s) * 512u);
                        q4_fitq_acc_add_512(ua, acc_pool + ((size_t)6u * step + s) * 512u);
                        q4_fitq_acc_add_512(ua, acc_pool + ((size_t)7u * step + s) * 512u);
                        float *uy = p->u_buf + (size_t)s * 512u;
                        q4_hvx_fitq_epilogue_512_v81(ua, m->usrow, p->gu_sc_strip[s] * m->hu.unit_f32,
                                                     p->gu_sum_strip[s], m->hu.c256, uy);
                        if (m->hu.rot_out > 1u || m->has_uos) {
                            q4_fitq_rot_out_inplace(uy, 512u, m->hu.rot_out,
                                                    m->has_uos ? m->uos : NULL);
                        }
                    } else if (t0 == 0u && ((step_real == 2u && wid == 2u) || (step_real == 3u && wid == 3u))) {
                        moe_fitq_load_dn_meta(ebase, ed, m);
                    }
                }
            } else if (nw == 6u) {
                if (step == 1u) {
                    const uint32_t tok = moe_pipe_grp_tok(p, grp, t0);
                    const float sc0   = m->gu_cache_match ? p->gu_sc_all[tok]  : p->gu_sc_strip[0];
                    const int32_t sm0 = m->gu_cache_match ? p->gu_sum_all[tok] : p->gu_sum_strip[0];
                    if (wid == 0u) {
                        int32_t *ga = acc_pool;
                        q4_fitq_acc_add_512(ga, acc_pool + 512u);
                        q4_fitq_acc_add_512(ga, acc_pool + 1024u);
                        q4_hvx_fitq_epilogue_512_v81(ga, m->gsrow, sc0 * m->hg.unit_f32, sm0,
                                                     m->hg.c256, p->g_buf);
                        if (m->hg.rot_out > 1u || m->has_gos) {
                            q4_fitq_rot_out_inplace(p->g_buf, 512u, m->hg.rot_out,
                                                    m->has_gos ? m->gos : NULL);
                        }
                    } else if (wid == 1u) {
                        int32_t *ua = acc_pool + 3u * 512u;
                        q4_fitq_acc_add_512(ua, acc_pool + 4u * 512u);
                        q4_fitq_acc_add_512(ua, acc_pool + 5u * 512u);
                        q4_hvx_fitq_epilogue_512_v81(ua, m->usrow, sc0 * m->hu.unit_f32, sm0,
                                                     m->hu.c256, p->u_buf);
                        if (m->hu.rot_out > 1u || m->has_uos) {
                            q4_fitq_rot_out_inplace(p->u_buf, 512u, m->hu.rot_out,
                                                    m->has_uos ? m->uos : NULL);
                        }
                    } else if (wid == 2u && t0 == 0u) {
                        moe_fitq_load_dn_meta(ebase, ed, m);
                    }
                } else { /* step == 2 or 4 (step_real in {2, 3, 4}) on nw == 6 */
                    const uint32_t total_gu = 2u * step_real;
                    for (uint32_t ti = wid; ti < total_gu; ti += 6u) {
                        if (ti < step_real) {
                            const uint32_t s = ti;
                            int32_t *ga = acc_pool + (size_t)s * 512u;
                            q4_fitq_acc_add_512(ga, acc_pool + ((size_t)1u * step + s) * 512u);
                            q4_fitq_acc_add_512(ga, acc_pool + ((size_t)2u * step + s) * 512u);
                            float *gy = p->g_buf + (size_t)s * 512u;
                            q4_hvx_fitq_epilogue_512_v81(ga, m->gsrow, p->gu_sc_strip[s] * m->hg.unit_f32,
                                                         p->gu_sum_strip[s], m->hg.c256, gy);
                            if (m->hg.rot_out > 1u || m->has_gos) {
                                q4_fitq_rot_out_inplace(gy, 512u, m->hg.rot_out,
                                                        m->has_gos ? m->gos : NULL);
                            }
                        } else {
                            const uint32_t s = ti - step_real;
                            int32_t *ua = acc_pool + ((size_t)3u * step + s) * 512u;
                            q4_fitq_acc_add_512(ua, acc_pool + ((size_t)4u * step + s) * 512u);
                            q4_fitq_acc_add_512(ua, acc_pool + ((size_t)5u * step + s) * 512u);
                            float *uy = p->u_buf + (size_t)s * 512u;
                            q4_hvx_fitq_epilogue_512_v81(ua, m->usrow, p->gu_sc_strip[s] * m->hu.unit_f32,
                                                         p->gu_sum_strip[s], m->hu.c256, uy);
                            if (m->hu.rot_out > 1u || m->has_uos) {
                                q4_fitq_rot_out_inplace(uy, 512u, m->hu.rot_out,
                                                        m->has_uos ? m->uos : NULL);
                            }
                        }
                    }
                    /* wid==4 (step==2) or wid==2 (step==4, 1 epilogue vs 2 on wid 0..1) loads dn_meta */
                    if (t0 == 0u && ((step == 2u && wid == 4u) || (step == 4u && wid == 2u))) {
                        moe_fitq_load_dn_meta(ebase, ed, m);
                    }
                }
            } else { /* nw == 1 portable check */
                for (uint32_t s = 0u; s < step_real; s++) {
                    const uint32_t tok = moe_pipe_grp_tok(p, grp, t0 + s);
                    const float sc_s   = (step == 1u && m->gu_cache_match) ? p->gu_sc_all[tok]  : p->gu_sc_strip[s];
                    const int32_t sm_s = (step == 1u && m->gu_cache_match) ? p->gu_sum_all[tok] : p->gu_sum_strip[s];
                    int32_t *ga = acc_pool + (size_t)s * 512u;
                    int32_t *ua = acc_pool + ((size_t)4u * step + s) * 512u;
                    for (uint32_t sp = 1u; sp < 4u; sp++) {
                        q4_fitq_acc_add_512(ga, acc_pool + ((size_t)sp * step + s) * 512u);
                        q4_fitq_acc_add_512(ua, acc_pool + ((size_t)(4u + sp) * step + s) * 512u);
                    }
                    float *gy = p->g_buf + (size_t)s * 512u;
                    float *uy = p->u_buf + (size_t)s * 512u;
                    q4_hvx_fitq_epilogue_512_v81(ga, m->gsrow, sc_s * m->hg.unit_f32, sm_s, m->hg.c256, gy);
                    q4_hvx_fitq_epilogue_512_v81(ua, m->usrow, sc_s * m->hu.unit_f32, sm_s, m->hu.c256, uy);
                    if (m->hg.rot_out > 1u || m->has_gos) q4_fitq_rot_out_inplace(gy, 512u, m->hg.rot_out, m->has_gos ? m->gos : NULL);
                    if (m->hu.rot_out > 1u || m->has_uos) q4_fitq_rot_out_inplace(uy, 512u, m->hu.rot_out, m->has_uos ? m->uos : NULL);
                }
                if (t0 == 0u) moe_fitq_load_dn_meta(ebase, ed, m);
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

            if (!m->dn_ok) {
                if (wid == 0u) {
                    p->fallback_mask[hi] = 1u;
                    moe_fitq_handoff_next(p, hi, cur, nxt);
                }
                if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
                break;
            }

            /* STAGE 2B: Parallel Fused SwiGLU + FWHT-512 + INT8 Quant (ALL nt=1..64 via strip!) */
            for (uint32_t s = wid; s < step_real; s += nw) {
                float *gs = p->g_buf + (size_t)s * 512u;
                float *us = p->u_buf + (size_t)s * 512u;
                int8_t *dq = p->fq_ws->xq + (size_t)s * 512u;
                const uint8_t *dsg = m->has_d_in ? m->d_insign : NULL;
#ifdef __hexagon__
                if (p->use_hvx_base && m->hd.rot_in == 512u &&
                    (((uintptr_t)gs | (uintptr_t)us | (uintptr_t)dq) & 127u) == 0u) {
                    q4_hvx_swiglu_fwht512_quant_i8_sum_v81(gs, us, dsg, dq,
                                                           &p->dn_sc_strip[s], &p->dn_sum_strip[s]);
                    continue;
                }
                if (p->use_hvx_base && (((uintptr_t)gs | (uintptr_t)us) & 127u) == 0u) {
                    q4_hvx_silu_mul_f32_v81(gs, us, 512u);
                } else
#endif
                {
                    for (uint32_t i = 0u; i < 512u; i++) gs[i] = moe_silu(gs[i]) * us[i];
                }
                q4_fitq_rot_in_inplace(gs, 512u, m->hd.rot_in, dsg);
                q4_hvx_quant_vec_i8_sum(gs, 512u, dq, &p->dn_sc_strip[s], &p->dn_sum_strip[s]);
            }
            if (step_real == 3u && wid == ((nw > 3u) ? 3u : 0u)) {
                memset(p->fq_ws->xq + 3u * 512u, 0, 512u);
                p->dn_sc_strip[3]  = 0.0f;
                p->dn_sum_strip[3] = 0;
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

            /* STAGE 3: Down GEMV [2048, 512] (all 8 HVX workers: band=wid>>1, split=wid&1) */
            const uint32_t *d_tiles = (const uint32_t *)(d_base + m->hd.tiles_off);
            const int use_hvx_dn = (p->use_hvx_base && (((uintptr_t)d_tiles & 127u) == 0u));
            if (nw == 8u) {
                const uint32_t band = wid >> 1u;
                const uint32_t sp   = wid & 1u;
                const uint32_t kt0  = sp * 16u;
                const uint32_t *tp  = d_tiles + ((size_t)band * 32u + kt0) * m->d_nw * 32u;
                q4_fitq_run_slice(tp, m->hd.code_id, p->fq_ws->xq + (size_t)kt0 * 16u, 512u,
                                  acc_pool + (size_t)wid * step * 512u, 16u, step, use_hvx_dn);
            } else if (nw == 6u) {
                /* SM8750 (v79) 6-HVX: 4 bands x 3 splits = 12 tasks -> exact 2 tasks/worker! */
                static const uint32_t d6_off[3] = { 0u, 11u, 22u };
                static const uint32_t d6_cnt[3] = { 11u, 11u, 10u };
                for (uint32_t task = wid; task < 12u; task += 6u) {
                    const uint32_t band = task / 3u;
                    const uint32_t sp   = task - band * 3u;
                    const uint32_t kt0  = d6_off[sp];
                    const uint32_t ktc  = d6_cnt[sp];
                    const uint32_t *tp  = d_tiles + ((size_t)band * 32u + kt0) * m->d_nw * 32u;
                    q4_fitq_run_slice(tp, m->hd.code_id, p->fq_ws->xq + (size_t)kt0 * 16u, 512u,
                                      acc_pool + (size_t)task * step * 512u, ktc, step, use_hvx_dn);
                }
            } else {
                for (uint32_t tid = 0u; tid < 8u; tid++) {
                    const uint32_t band = tid >> 1u;
                    const uint32_t sp   = tid & 1u;
                    const uint32_t kt0  = sp * 16u;
                    const uint32_t *tp  = d_tiles + ((size_t)band * 32u + kt0) * m->d_nw * 32u;
                    q4_fitq_run_slice(tp, m->hd.code_id, p->fq_ws->xq + (size_t)kt0 * 16u, 512u,
                                      acc_pool + (size_t)tid * step * 512u, 16u, step, use_hvx_dn);
                }
            }
            /* BARRIER D: vslot[cur] is 100% DEAD from this point onward on the final strip! */
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;

            /* STAGE 4 (Wave 2A-2b): 7-worker (v81) / 5-worker (v79) parallel (band, s)
             * epilogue + band-local rot_out-128 + direct y_slots/y_routed store OVERLAPPED
             * with wid==0 early hi+2 dmlink handoff & hi+1 meta! Uses per-worker my_xrot
             * (128B aligned, dead in Stage 4) as tmp_b for zero extra RAM. */
            if (nw == 8u) {
                if (wid >= 1u) {
                    const uint32_t total_dn = 4u * step_real;
                    float *tmp_b = my_xrot;
                    for (uint32_t ti = wid - 1u; ti < total_dn; ti += 7u) {
                        const uint32_t b = ti & 3u;
                        const uint32_t s = ti >> 2u;
                        int32_t *acc0 = acc_pool + ((size_t)(2u * b) * step + s) * 512u;
                        int32_t *acc1 = acc_pool + ((size_t)(2u * b + 1u) * step + s) * 512u;
                        q4_fitq_acc_add_512(acc0, acc1);
                        q4_hvx_fitq_epilogue_512_v81(acc0, m->dsrow + (size_t)b * 512u,
                                                     p->dn_sc_strip[s] * m->hd.unit_f32,
                                                     p->dn_sum_strip[s], m->hd.c256, tmp_b);
                        if (m->hd.rot_out > 1u || m->has_d_out) {
                            q4_fitq_rot_out_inplace(tmp_b, 512u, m->hd.rot_out,
                                                    m->has_d_out ? (m->d_outsign + (size_t)b * 64u) : NULL);
                        }
                        const uint32_t tok = moe_pipe_grp_tok(p, grp, t0 + s);
                        const float    w   = moe_pipe_grp_w(p, grp, t0 + s);
                        if (!p->csr_mode && p->y_slots && p->slot_mask && grp->tok_slot[t0 + s] < p->top_k &&
                            p->top_k <= Q4_MOE_MAX_TOP_K) {
                            const uint32_t sl = grp->tok_slot[t0 + s];
                            float *dst = p->y_slots + ((size_t)tok * p->top_k + sl) * 2048u + (size_t)b * 512u;
#ifdef __hexagon__
                            q4_hvx_scale_copy_f32(dst, tmp_b, w, 512u);
#else
                            for (uint32_t d = 0u; d < 512u; d++) dst[d] = w * tmp_b[d];
#endif
                            if (b == 0u) {
                                __atomic_fetch_or(&p->slot_mask[tok], (uint16_t)(1u << sl), __ATOMIC_RELAXED);
                            }
                        } else {
                            float *dst = p->y_routed + (size_t)tok * 2048u + (size_t)b * 512u;
#ifdef __hexagon__
                            if ((((uintptr_t)dst | (uintptr_t)tmp_b) & 127u) == 0u) {
                                q4_hvx_vec_axpy_f32_v81(dst, tmp_b, w, 512u);
                            } else
#endif
                            {
                                for (uint32_t d = 0u; d < 512u; d++) dst[d] += w * tmp_b[d];
                            }
                        }
                    }
                } else if (wid == 0u && is_last_strip) {
                    p->ddr_bytes += ed->total_bytes;
                    moe_fitq_handoff_next(p, hi, cur, nxt);
                }
            } else if (nw == 6u) {
                if (wid >= 1u) {
                    const uint32_t total_dn = 4u * step_real;
                    float *tmp_b = my_xrot;
                    for (uint32_t ti = wid - 1u; ti < total_dn; ti += 5u) {
                        const uint32_t b = ti & 3u;
                        const uint32_t s = ti >> 2u;
                        int32_t *acc0 = acc_pool + ((size_t)(3u * b + 0u) * step + s) * 512u;
                        int32_t *acc1 = acc_pool + ((size_t)(3u * b + 1u) * step + s) * 512u;
                        int32_t *acc2 = acc_pool + ((size_t)(3u * b + 2u) * step + s) * 512u;
                        q4_fitq_acc_add_512(acc0, acc1);
                        q4_fitq_acc_add_512(acc0, acc2);
                        q4_hvx_fitq_epilogue_512_v81(acc0, m->dsrow + (size_t)b * 512u,
                                                     p->dn_sc_strip[s] * m->hd.unit_f32,
                                                     p->dn_sum_strip[s], m->hd.c256, tmp_b);
                        if (m->hd.rot_out > 1u || m->has_d_out) {
                            q4_fitq_rot_out_inplace(tmp_b, 512u, m->hd.rot_out,
                                                    m->has_d_out ? (m->d_outsign + (size_t)b * 64u) : NULL);
                        }
                        const uint32_t tok = moe_pipe_grp_tok(p, grp, t0 + s);
                        const float    w   = moe_pipe_grp_w(p, grp, t0 + s);
                        if (!p->csr_mode && p->y_slots && p->slot_mask && grp->tok_slot[t0 + s] < p->top_k &&
                            p->top_k <= Q4_MOE_MAX_TOP_K) {
                            const uint32_t sl = grp->tok_slot[t0 + s];
                            float *dst = p->y_slots + ((size_t)tok * p->top_k + sl) * 2048u + (size_t)b * 512u;
#ifdef __hexagon__
                            q4_hvx_scale_copy_f32(dst, tmp_b, w, 512u);
#else
                            for (uint32_t d = 0u; d < 512u; d++) dst[d] = w * tmp_b[d];
#endif
                            if (b == 0u) {
                                __atomic_fetch_or(&p->slot_mask[tok], (uint16_t)(1u << sl), __ATOMIC_RELAXED);
                            }
                        } else {
                            float *dst = p->y_routed + (size_t)tok * 2048u + (size_t)b * 512u;
#ifdef __hexagon__
                            if ((((uintptr_t)dst | (uintptr_t)tmp_b) & 127u) == 0u) {
                                q4_hvx_vec_axpy_f32_v81(dst, tmp_b, w, 512u);
                            } else
#endif
                            {
                                for (uint32_t d = 0u; d < 512u; d++) dst[d] += w * tmp_b[d];
                            }
                        }
                    }
                } else if (wid == 0u && is_last_strip) {
                    p->ddr_bytes += ed->total_bytes;
                    moe_fitq_handoff_next(p, hi, cur, nxt);
                }
            } else { /* nw == 1 portable verification path */
                for (uint32_t b = 0u; b < 4u; b++) {
                    float *tmp_b = p->tmp_band + (size_t)b * 512u;
                    for (uint32_t s = 0u; s < step_real; s++) {
                        int32_t *acc0 = acc_pool + ((size_t)(2u * b) * step + s) * 512u;
                        int32_t *acc1 = acc_pool + ((size_t)(2u * b + 1u) * step + s) * 512u;
                        q4_fitq_acc_add_512(acc0, acc1);
                        q4_hvx_fitq_epilogue_512_v81(acc0, m->dsrow + (size_t)b * 512u,
                                                     p->dn_sc_strip[s] * m->hd.unit_f32,
                                                     p->dn_sum_strip[s], m->hd.c256, tmp_b);
                        if (m->hd.rot_out > 1u || m->has_d_out) {
                            q4_fitq_rot_out_inplace(tmp_b, 512u, m->hd.rot_out,
                                                    m->has_d_out ? (m->d_outsign + (size_t)b * 64u) : NULL);
                        }
                        const uint32_t tok = moe_pipe_grp_tok(p, grp, t0 + s);
                        const float    w   = moe_pipe_grp_w(p, grp, t0 + s);
                        if (!p->csr_mode && p->y_slots && p->slot_mask && grp->tok_slot[t0 + s] < p->top_k &&
                            p->top_k <= Q4_MOE_MAX_TOP_K) {
                            const uint32_t sl = grp->tok_slot[t0 + s];
                            float *dst = p->y_slots + ((size_t)tok * p->top_k + sl) * 2048u + (size_t)b * 512u;
                            for (uint32_t d = 0u; d < 512u; d++) dst[d] = w * tmp_b[d];
                            if (b == 0u) p->slot_mask[tok] |= (uint16_t)(1u << sl);
                        } else {
                            float *dst = p->y_routed + (size_t)tok * 2048u + (size_t)b * 512u;
                            for (uint32_t d = 0u; d < 512u; d++) dst[d] += w * tmp_b[d];
                        }
                    }
                }
                if (is_last_strip) {
                    p->ddr_bytes += ed->total_bytes;
                    moe_fitq_handoff_next(p, hi, cur, nxt);
                }
            }
            if (q4_submk_barrier(&p->bar, wid, n_other, &seq) != Q4_OK) return;
            t0 += step_real;
        }
    }
}

static __attribute__((noinline)) void moe_eval_expert_csr(
        q4_engine_ctx_t *ctx, const q4_expert_desc_t *ed, const uint8_t *ebase,
        const float *x_in, uint32_t expert_id, const uint32_t *csr_off,
        const uint16_t *csr_tok_idx, const float *csr_w,
        uint32_t step_flags, float *y_routed);

/* Wave 3B (M1 + M2): Carve 1x/layer U8 cache (<= 4.02 MiB) + stationary down scratch (<= 1.02 MiB)
 * from idle ctx->buf_qkvz with strict byte-interval aliasing guards against x_in/y_routed/y_slots. */
static void moe_u8_cache_setup(q4_engine_ctx_t *ctx, moe_layer_u8_cache_t *u8c,
                               const float *x_in, uint32_t s_tok, uint32_t top_k,
                               const float *y_routed, const float *y_slots, int persist_layer) {
    memset(u8c, 0, sizeof(*u8c));
    u8c->x_in_ptr      = x_in;
    u8c->s_tok         = s_tok;
    u8c->persist_layer = persist_layer;
    if (!ctx || !ctx->buf_qkvz || s_tok == 0u || s_tok > Q4_TWO_PASS_MAX_STOK) return;
    const size_t pool_b = ctx->buf_qkvz_pool_elems * sizeof(float);
    const size_t u8_b   = (size_t)s_tok * 2048u;
    const size_t arr_b  = ((size_t)s_tok * sizeof(float) + 127u) & ~(size_t)127u;
    const size_t core_b = u8_b + 3u * arr_b;
    size_t start_off    = 0u;
    if (y_slots != NULL) {
        const size_t ys_b  = (size_t)s_tok * (top_k > 0u ? top_k : Q4_TOP_K_EXPERTS) * 2048u * sizeof(float);
        const uintptr_t s0 = (uintptr_t)y_slots;
        const uintptr_t s1 = s0 + ys_b;
        const uintptr_t p0 = (uintptr_t)ctx->buf_qkvz;
        const uintptr_t p1 = p0 + pool_b;
        if (s0 >= p0 && s1 <= p1) {
            /* y_slots lives in buf_qkvz[0..ys_b): place u8c cleanly in the unused tail! */
            start_off = ((size_t)(s1 - p0) + 127u) & ~(size_t)127u;
        }
    }
    if (start_off + core_b > pool_b) return;
    const size_t avail_b = pool_b - start_off;
    const size_t dn_u8_b = (size_t)s_tok * 512u;
    const size_t dn_b    = dn_u8_b + 2u * arr_b;
    const size_t tot_b   = (core_b + dn_b <= avail_b) ? (core_b + dn_b) : core_b;

    uint8_t *base      = ((uint8_t *)ctx->buf_qkvz) + start_off;
    const uintptr_t q0 = (uintptr_t)base;
    const uintptr_t q1 = q0 + tot_b;
    const uintptr_t x0 = (uintptr_t)x_in;
    const uintptr_t x1 = x0 + (size_t)s_tok * 2048u * sizeof(float);
    const uintptr_t y0 = (uintptr_t)y_routed;
    const uintptr_t y1 = y0 + (size_t)s_tok * 2048u * sizeof(float);
    if ((q0 < x1 && x0 < q1) || (q0 < y1 && y0 < q1)) return;
    if (y_slots != NULL) {
        const size_t ys_b  = (size_t)s_tok * (top_k > 0u ? top_k : Q4_TOP_K_EXPERTS) * 2048u * sizeof(float);
        const uintptr_t s0 = (uintptr_t)y_slots;
        const uintptr_t s1 = s0 + ys_b;
        if (q0 < s1 && s0 < q1) return;
    }

    u8c->u8_all     = base;
    u8c->sx_all     = (float   *)(base + u8_b);
    u8c->sum_all    = (int32_t *)(base + u8_b + arr_b);
    u8c->l2_all     = (float   *)(base + u8_b + 2u * arr_b);
    if (core_b + dn_b <= pool_b) {
        uint8_t *db      = base + core_b;
        u8c->dn_u8_all   = db;
        u8c->dn_sx_all   = (float *)(db + dn_u8_b);
        u8c->dn_dc_all   = (float *)(db + dn_u8_b + arr_b);
        u8c->dn_cap_toks = s_tok;
    }
    u8c->can_populate = 1;
}

static __attribute__((noinline)) int moe_run_fitq_hit_pipe_ex(
        q4_engine_ctx_t *ctx, q4_vtcm_arena_t *vtcm, q4_dma_ctx_t *dma,
        int can_udma, const q4_expert_desc_t *layer_ed, const moe_group_t *groups,
        const uint16_t *fitq_hits, uint32_t n_fitq_hits,
        const float *x_in, uint32_t batch_k, uint32_t top_k,
        uint32_t step_flags, float *y_routed, float *y_slots, uint16_t *slot_mask,
        moe_fnt_xcache_t *fxc, q4_prof_t *prof,
        int csr_mode, const uint32_t *csr_off, const uint16_t *csr_tok_idx,
        const float *csr_w) {
    if (n_fitq_hits == 0u) return Q4_OK;
    if (ctx->buf_fitq_pipe_ws_bytes < sizeof(moe_fitq_pipe_ws_t) || !ctx->buf_fitq_pipe_ws) {
        free(ctx->buf_fitq_pipe_ws);
        ctx->buf_fitq_pipe_ws = moe_alloc_aligned_128(sizeof(moe_fitq_pipe_ws_t));
        ctx->buf_fitq_pipe_ws_bytes = ctx->buf_fitq_pipe_ws ? sizeof(moe_fitq_pipe_ws_t) : 0u;
        if (ctx->buf_fitq_pipe_ws) {
            memset(&((moe_fitq_pipe_ws_t *)ctx->buf_fitq_pipe_ws)->u8c, 0, sizeof(moe_layer_u8_cache_t));
        }
    }
    if (!ctx->buf_fitq_pipe_ws) return Q4_ERR_INTERNAL;
    moe_fitq_pipe_ws_t *ws = (moe_fitq_pipe_ws_t *)ctx->buf_fitq_pipe_ws;
    moe_fitq_layer_pipe_t *p = &ws->pipe;
    memset(p, 0, sizeof(*p));
    memset(ws->fallback_mask, 0, n_fitq_hits);

    p->ctx             = ctx;
    p->dma             = dma;
    p->vslot[0]        = vtcm ? vtcm->moe.expert_buf[0] : NULL;
    p->vslot[1]        = vtcm ? vtcm->moe.expert_buf[1] : NULL;
    p->vslot_bytes     = vtcm ? vtcm->moe.expert_buf_bytes : 0u;
    p->layer_ed        = layer_ed;
    p->groups          = groups;
    p->hit_list        = fitq_hits;
    p->n_hits          = n_fitq_hits;
    p->x_in            = x_in;
    p->batch_k         = batch_k;
    p->top_k           = top_k;
    p->can_udma        = can_udma;
    p->csr_mode        = csr_mode;
    p->csr_off         = csr_off;
    p->csr_tok_idx     = csr_tok_idx;
    p->csr_w           = csr_w;
#ifdef __hexagon__
    p->use_hvx_base    = 1;
#else
    p->use_hvx_base    = 0;
#endif
    p->fq_ws           = &ws->fq_ws;
    p->meta            = ws->meta;
    p->tmp_band        = ws->tmp_band;
    p->gu_xq_all       = ws->gu_xq_all;
    p->gu_sc_all       = ws->gu_sc_all;
    p->gu_sum_all      = ws->gu_sum_all;
    p->gu_xq_strip     = ws->gu_xq_strip;
    p->cached_gu_signs = ws->cached_gu_signs;
    p->fallback_mask   = ws->fallback_mask;
    p->g_buf           = ctx->buf_moe_g;
    p->u_buf           = ctx->buf_moe_u;
    p->y_routed        = y_routed;
    p->y_slots         = y_slots;
    p->slot_mask       = slot_mask;
    q4_submk_barrier_init(&p->bar);

    /* Wave 3A (P3) + Wave 3B (M1 + M2): Enable M >= 6 Deep-HMX (W8A8 >= 17, stationary > 64). */
    int want_hmx_moe = 0;
    int has_w8a8_exp = 0;
    if ((batch_k >= 6u || csr_mode) &&
        (step_flags & Q4_STEP_FLAG_USE_HMX) != 0u &&
        !(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
        ctx->buf_fwht_rot != NULL && ctx->buf_fwht_cap_elems >= 22528u &&
        ctx->buf_moe_g != NULL && ctx->worker_dq != NULL) {
        for (uint32_t hi = 0u; hi < n_fitq_hits; ++hi) {
            const uint32_t nt_h = moe_pipe_grp_nt(p, &groups[fitq_hits[hi]]);
            if (nt_h >= 6u) want_hmx_moe = 1;
            if (nt_h >= 17u) {
                has_w8a8_exp = 1;
                break;
            }
        }
    }
    p->has_w8a8_expert = has_w8a8_exp;

    /* Hook up layer-scoped M1 U8 cache (persists across hit+miss waves in CSR mode!). */
    if (!ws->u8c.persist_layer || ws->u8c.x_in_ptr != x_in || ws->u8c.s_tok != batch_k) {
        moe_u8_cache_setup(ctx, &ws->u8c, x_in, batch_k, top_k, y_routed, y_slots, 0);
    }
    p->u8c = &ws->u8c;

#ifndef __hexagon__
    uint8_t *hmx_host_arena = NULL;
#endif
    if (want_hmx_moe) {
        q4_fitq_hmx_vtcm_layout_t mlay;
        memset(&mlay, 0, sizeof(mlay));
        uint8_t *hmx_arena = NULL;
#ifdef __hexagon__
        if (ctx->hmx_i8_verified >= 0 &&
            q4_session_hmx_available(ctx->sess) &&
            vtcm != NULL && vtcm->overlay_base != NULL && vtcm->moe.x_moe != NULL &&
            vtcm->moe.x_moe >= vtcm->overlay_base) {
            const size_t x_off = (size_t)(vtcm->moe.x_moe - vtcm->overlay_base);
            const size_t moe_hmx_budget = (vtcm->overlay_bytes > x_off) ? (vtcm->overlay_bytes - x_off) : 0u;
            if (q4_fitq_hmx_plan_vtcm_ex(&mlay, (uintptr_t)vtcm->moe.x_moe, moe_hmx_budget,
                                         2048u, 2u, 128u * 1024u, 64u * 1024u, 8192u, 0u, 0)) {
                if (ctx->hmx_i8_verified == 0) {
                    float me = 0.0f;
                    uint32_t fm = 0u;
                    q4_vtcm_preload_drain(ctx);
                    int src = q4_hmx_i8_selftest_sess(ctx->sess, vtcm, &me, &fm);
                    if (src == Q4_OK && fm == 0u) {
                        ctx->hmx_i8_verified = 1;
                    } else {
                        ctx->hmx_i8_verified = -1;
                    }
                }
                if (ctx->hmx_i8_verified > 0) {
                    hmx_arena = vtcm->moe.x_moe; /* disjoint from vslot[0..1], 4 MiB TLB safe! */
                }
            }
        }
#else
        if (q4_fitq_hmx_plan_vtcm_ex(&mlay, 0u, 2464u * 1024u,
                                     2048u, 2u, 128u * 1024u, 64u * 1024u, 8192u, 0u, 0)) {
            hmx_host_arena = (uint8_t *)moe_alloc_aligned_128(mlay.total_bytes);
            hmx_arena = hmx_host_arena;
        }
#endif
        if (hmx_arena != NULL && mlay.valid) {
            p->use_hmx_moe      = 1;
            p->hmx_act_crot[0]  = hmx_arena + mlay.off_act[0];
            p->hmx_act_crot[1]  = hmx_arena + mlay.off_act[1];
            p->hmx_wgt_crot[0]  = hmx_arena + mlay.off_wgt[0];
            p->hmx_wgt_crot[1]  = hmx_arena + mlay.off_wgt[1];
            p->hmx_out_crot[0]  = hmx_arena + mlay.off_out[0];
            p->hmx_out_crot[1]  = hmx_arena + mlay.off_out[1];
            p->hmx_bias_buf[0]  = (uint32_t *)(hmx_arena + mlay.off_bias[0]);
            p->hmx_bias_buf[1]  = (uint32_t *)(hmx_arena + mlay.off_bias[1]);

            uint8_t *ddr_ws = (uint8_t *)ctx->buf_fwht_rot;
            p->hmx_sum_w_part[0] = (int32_t  *)(ddr_ws +     0u); /* + 0 KiB: 16 KiB (8 x 512 i32) */
            p->hmx_l2_w_part[0]  = (uint32_t *)(ddr_ws + 16384u); /* +16 KiB: 16 KiB (8 x 512 u32) */
            p->hmx_sum_w_part[1] = (int32_t  *)(ddr_ws + 32768u); /* +32 KiB: 16 KiB (8 x 512 i32) */
            p->hmx_l2_w_part[1]  = (uint32_t *)(ddr_ws + 49152u); /* +48 KiB: 16 KiB (8 x 512 u32) */
            p->hmx_sc_dc[0]      = (float    *)(ddr_ws + 65536u); /* +64 KiB:  4 KiB */
            p->hmx_sc_dc[1]      = (float    *)(ddr_ws + 69632u); /* +68 KiB:  4 KiB */
            p->hmx_sc_dc[2]      = (float    *)(ddr_ws + 73728u); /* +72 KiB:  4 KiB */
            p->hmx_sc_dc[3]      = (float    *)(ddr_ws + 77824u); /* +76 KiB:  4 KiB */
            p->hmx_srow_h32_w    = (uint32_t *)(ddr_ws + 81920u); /* +80 KiB:  1 KiB (8 x 32 u32) */
            p->hmx_sx_m[0]       = (float    *)(ddr_ws + 82944u); /* 256 B */
            p->hmx_sx_m[1]       = (float    *)(ddr_ws + 83200u); /* 256 B */
            p->hmx_sum_a_m[0]    = (int32_t  *)(ddr_ws + 83456u); /* 256 B */
            p->hmx_sum_a_m[1]    = (int32_t  *)(ddr_ws + 83712u); /* 256 B */
            p->hmx_dc_g[0]       = (float    *)(ddr_ws + 83968u); /* 256 B */
            p->hmx_dc_g[1]       = (float    *)(ddr_ws + 84224u); /* 256 B */
            p->hmx_dc_u[0]       = (float    *)(ddr_ws + 84480u); /* 256 B */
            p->hmx_dc_u[1]       = (float    *)(ddr_ws + 84736u); /* 256 B */
            p->hmx_dc_d[0]       = (float    *)(ddr_ws + 84992u); /* 256 B */
            p->hmx_dc_d[1]       = (float    *)(ddr_ws + 85248u); /* 256 B */
            p->hmx_w_max_l2      = (float    *)(ddr_ws + 85504u); /*  64 B (total <= 86 KiB!) */
        }
    }

#ifdef __hexagon__
    if (can_udma && dma && p->vslot[0]) {
        const moe_group_t *g0 = &groups[fitq_hits[0]];
        const q4_expert_desc_t *ed0 = &layer_ed[g0->expert_id];
        if (g0->ddr_va != 0ULL && ed0->total_bytes <= p->vslot_bytes) {
            if (q4_dma_copy_async_1d_va64(dma, 0u, p->vslot[0],
                                          g0->ddr_va, ed0->total_bytes, 1) == Q4_OK) {
                p->cur_in_vtcm[0] = 1;
            } else if (q4_va_is_ext40(g0->ddr_va)) {
                return Q4_ERR_MISS_IO_FAIL;
            }
        }
    }
#endif
    /* Single q4_pool_dispatch across ALL hit FITQ experts of layer L!
     * Fixed 8-worker split (v81) or 6-worker split (v79: 3+3 gate/up, 4x3=12 down);
     * other worker counts execute the portable nw==1 path directly. */
    const uint32_t pipe_nw = q4_session_n_workers(ctx->sess);
    if (pipe_nw == 8u || pipe_nw == 6u) {
        q4_pool_dispatch(ctx->sess, moe_fitq_layer_pipe_worker, p);
    } else {
        moe_fitq_layer_pipe_worker(p, 0u, 1u);
    }
#ifndef __hexagon__
    free(hmx_host_arena);
#else
    if (dma && can_udma) (void)q4_dma_wait_all(dma);
#endif
    if (prof) {
        prof->dma_wait_pcycles += p->dma_wait_cyc;
        prof->ddr_bytes_read   += p->ddr_bytes;
    }
    int err = __atomic_load_n(&p->bar.err_code, __ATOMIC_ACQUIRE);
    if (err != Q4_OK) return err;

    /* Seamless fallback for any non-standard FTQ1 expert flagged in fallback_mask */
    for (uint32_t hi = 0u; hi < n_fitq_hits; hi++) {
        if (!ws->fallback_mask[hi]) continue;
        const moe_group_t *gc = &groups[fitq_hits[hi]];
        const q4_expert_desc_t *edc = &layer_ed[gc->expert_id];
        const uint8_t *ebase = gc->ddr_ptr;
#ifdef __hexagon__
        if (can_udma && dma && p->vslot[0] && gc->ddr_va != 0ULL &&
            edc->total_bytes <= p->vslot_bytes) {
            if (q4_dma_copy_async_1d_va64(dma, 0u, p->vslot[0],
                                          gc->ddr_va, edc->total_bytes, 1) == Q4_OK) {
                (void)q4_dma_wait_all(dma);
                ebase = p->vslot[0];
            } else if (q4_va_is_ext40(gc->ddr_va)) {
                return Q4_ERR_MISS_IO_FAIL;
            }
        }
#endif
        if (!ebase) return Q4_ERR_MISS_IO_FAIL;
        if (csr_mode) {
            moe_eval_expert_csr(ctx, edc, ebase, x_in, gc->expert_id,
                                csr_off, csr_tok_idx, csr_w, step_flags, y_routed);
        } else {
            moe_eval_expert(ctx, edc, ebase, x_in, gc, step_flags,
                            y_routed, y_slots, slot_mask, top_k, fxc);
        }
        if (prof) prof->ddr_bytes_read += edc->total_bytes;
    }
    return Q4_OK;
}

static int moe_run_fitq_hit_pipe(
        q4_engine_ctx_t *ctx, q4_vtcm_arena_t *vtcm, q4_dma_ctx_t *dma,
        int can_udma, const q4_expert_desc_t *layer_ed, const moe_group_t *groups,
        const uint16_t *fitq_hits, uint32_t n_fitq_hits,
        const float *x_in, uint32_t batch_k, uint32_t top_k,
        uint32_t step_flags, float *y_routed, float *y_slots, uint16_t *slot_mask,
        moe_fnt_xcache_t *fxc, q4_prof_t *prof) {
    return moe_run_fitq_hit_pipe_ex(ctx, vtcm, dma, can_udma, layer_ed, groups,
                                    fitq_hits, n_fitq_hits, x_in, batch_k, top_k,
                                    step_flags, y_routed, y_slots, slot_mask,
                                    fxc, prof, 0, NULL, NULL, NULL);
}

/* Flush deferred expert-slot ref_count decrements with full FLUSH_INVALIDATE
 * (NG-ISA-10 / #74 rule #3: 2x 32B q4_exp_slot_t share a 64B Hexagon cacheline!). */
static void moe_flush_unpins(q4_exp_slot_t *slots, uint32_t max_slots,
                             const uint32_t *unpin_list, uint32_t *io_n_unpin) {
    if (!slots || !unpin_list || !io_n_unpin) return;
    uint32_t n = *io_n_unpin;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t si = unpin_list[i];
        if (si >= max_slots) continue;
        q4_exp_slot_t *sl = &slots[si];
        q4_dcache_flush_inv(sl, sizeof(*sl));
        uint32_t rc_cur = __atomic_load_n(&sl->ref_count, __ATOMIC_ACQUIRE);
        if (rc_cur > 0u) {
            __atomic_fetch_sub(&sl->ref_count, 1u, __ATOMIC_RELEASE);
            q4_dcache_flush_inv(sl, sizeof(*sl));
        }
    }
    *io_n_unpin = 0u;
}

/* Post one bounded wave miss_list[w_start .. w_start + w_cnt) to q4_miss_mailbox_t
 * (NG-ISA-10 / #74 rule #2 strict ping-pong + Path-3 hybrid CPU Tier-2 offload).
 * Sets mb->n_hits ONLY on wave 0 so host ec->stat_t1_hits is never double-counted. */
static inline int moe_is_fitq32_qtype(uint16_t qt) {
    return (qt == Q4_QT_HVX_FITQ_T2   || qt == Q4_QT_HVX_FITQ_T2P5 ||
            qt == Q4_QT_HVX_FITQ_T3   || qt == Q4_QT_HVX_FITQ_T4) ? 1 : 0;
}

static inline int moe_is_fitq32_expert(const q4_expert_desc_t *ed) {
    return (ed && ed->layout_mode == Q4_LAYOUT_HVX_FITQ32 &&
            moe_is_fitq32_qtype(ed->gate_qtype) &&
            moe_is_fitq32_qtype(ed->up_qtype) &&
            moe_is_fitq32_qtype(ed->down_qtype) &&
            ed->gate_off < ed->total_bytes &&
            ed->up_off   < ed->total_bytes &&
            ed->down_off < ed->total_bytes) ? 1 : 0;
}

static inline int moe_is_t2_dma40_hit(const q4_engine_ctx_t *ctx,
                                      const q4_exp_slot_t *slots,
                                      uint32_t max_slots,
                                      const moe_group_t *grp) {
    if (!grp || grp->ddr_va == 0ULL) return 0;
#ifdef __hexagon__
    if (q4_va_is_ext40(grp->ddr_va)) return 1;
#endif
    if (slots && ctx && ctx->regions && grp->cache_slot < max_slots) {
        uint32_t rid = slots[grp->cache_slot].region_id;
        if (rid < Q4_MAX_MEM_REGIONS &&
            (ctx->regions[rid].flags & Q4_RGN_FLAG_EXT_VA40) != 0u) {
            return 1;
        }
    }
    return 0;
}

/* Wave-10 True Harmony V5: Peel up to (n_uniq * pct) / 100 active Tier-2 dma40 FITQ32 hits
 * from hit_list[] to the FRONT of miss_list[] so Adreno 840v2 GPU computes them strictly
 * concurrently with Hexagon v81 shared + remaining hit experts.
 * Prefers highest n_toks (best GPU GEMM batching) with ascending expert_id tie-break;
 * real UFS misses already in miss_list[] are NEVER dropped; dynamic peeled slots are
 * unpinned immediately while host is still quiescent. Out-of-line to keep caller stack <4K. */
static __attribute__((noinline)) uint32_t moe_peel_t2_gpu_hits(
    const q4_engine_ctx_t *ctx,
    const q4_expert_desc_t *layer_ed,
    const moe_group_t *groups,
    q4_exp_slot_t *slots, uint32_t max_slots,
    uint32_t n_uniq, uint32_t pct_raw,
    int slots_already_pinned,
    uint16_t *hit_list, uint32_t *io_n_hits, uint32_t *io_n_hits_dyn,
    uint16_t *miss_list, uint32_t *io_n_misses) {
    const uint32_t n_hits   = *io_n_hits;
    const uint32_t n_misses = *io_n_misses;
    if (n_hits == 0u || pct_raw == 0u || n_misses >= Q4_MAX_MISSES_PER_LAYER) return 0u;
    const uint32_t pct  = (pct_raw > 80u) ? 80u : pct_raw;
    uint32_t target     = (n_uniq * pct) / 100u;
    const uint32_t room = Q4_MAX_MISSES_PER_LAYER - n_misses;
    if (target > room) target = room;
    if (target == 0u) return 0u;

    uint16_t elig_hi[Q4_NUM_EXPERTS];
    uint32_t n_elig = 0u;
    for (uint32_t hi = 0u; hi < n_hits; hi++) {
        const moe_group_t *gh = &groups[hit_list[hi]];
        const q4_expert_desc_t *ed = &layer_ed[gh->expert_id];
        if (moe_is_t2_dma40_hit(ctx, slots, max_slots, gh) && moe_is_fitq32_expert(ed)) {
            elig_hi[n_elig++] = (uint16_t)hi;
        }
    }
    if (n_elig == 0u) return 0u;
    if (target > n_elig) target = n_elig;

    uint8_t  peeled_hi[Q4_NUM_EXPERTS];
    uint16_t peeled_grp[Q4_NUM_EXPERTS];
    memset(peeled_hi, 0, n_hits);
    for (uint32_t p = 0u; p < target; p++) {
        uint32_t best = p;
        const moe_group_t *gb = &groups[hit_list[elig_hi[best]]];
        for (uint32_t j = p + 1u; j < n_elig; j++) {
            const moe_group_t *gj = &groups[hit_list[elig_hi[j]]];
            if (gj->n_toks > gb->n_toks ||
                (gj->n_toks == gb->n_toks && gj->expert_id < gb->expert_id)) {
                best = j;
                gb   = gj;
            }
        }
        if (best != p) {
            uint16_t tmp  = elig_hi[p];
            elig_hi[p]    = elig_hi[best];
            elig_hi[best] = tmp;
        }
        uint32_t hi   = elig_hi[p];
        peeled_hi[hi] = 1u;
        peeled_grp[p] = hit_list[hi];
    }

    /* Sort peeled_grp[0..target-1] by ascending expert_id for deterministic GPU accumulation */
    for (uint32_t i = 1u; i < target; i++) {
        uint16_t kg = peeled_grp[i];
        uint16_t ke = groups[kg].expert_id;
        uint32_t j  = i;
        while (j > 0u && groups[peeled_grp[j - 1u]].expert_id > ke) {
            peeled_grp[j] = peeled_grp[j - 1u];
            j--;
        }
        peeled_grp[j] = kg;
    }

    /* Release dynamic ref_counts on peeled non-pinned T2 slots while host is still quiescent */
    if (slots) {
        for (uint32_t p = 0u; p < target; p++) {
            const moe_group_t *gp = &groups[peeled_grp[p]];
            if (!gp->is_pinned && gp->cache_slot < max_slots) {
                if (slots_already_pinned) {
                    q4_exp_slot_t *sl = &slots[gp->cache_slot];
                    q4_dcache_flush_inv(sl, sizeof(*sl));
                    __atomic_fetch_sub(&sl->ref_count, 1u, __ATOMIC_RELEASE);
                    q4_dcache_flush_inv(sl, sizeof(*sl));
                }
                if (*io_n_hits_dyn > 0u) (*io_n_hits_dyn)--;
            }
        }
    }

    uint32_t dst = 0u;
    for (uint32_t hi = 0u; hi < n_hits; hi++) {
        if (!peeled_hi[hi]) hit_list[dst++] = hit_list[hi];
    }
    *io_n_hits = dst;

    if (n_misses > 0u) {
        memmove(&miss_list[target], &miss_list[0], (size_t)n_misses * sizeof(uint16_t));
    }
    memcpy(&miss_list[0], peeled_grp, (size_t)target * sizeof(uint16_t));
    *io_n_misses = n_misses + target;
    return target;
}

static uint64_t moe_post_miss_wave(q4_miss_mailbox_t *mb, uint32_t layer_id,
                                   uint32_t batch_k, uint32_t dim,
                                   const float *x_in,
                                   const q4_expert_desc_t *layer_ed,
                                   const moe_group_t *groups,
                                   const uint16_t *miss_list,
                                   uint32_t w_start, uint32_t w_cnt,
                                   uint32_t report_n_hits,
                                   int is_prefill_gpu,
                                   int *out_allow_cpu_offload) {
    for (uint32_t m = 0u; m < w_cnt; m++) {
        const moe_group_t *grp = &groups[miss_list[w_start + m]];
        const q4_expert_desc_t *ed = &layer_ed[grp->expert_id];
        q4_miss_entry_t *me = &mb->entries[m];
        me->layer_id       = (uint16_t)layer_id;
        me->expert_id      = grp->expert_id;
        uint32_t tmask = 0u;
        for (uint32_t ti = 0u; ti < grp->n_toks; ti++) {
            if (grp->tok_idx[ti] < 32u) tmask |= (1u << grp->tok_idx[ti]);
        }
        me->token_mask_lo  = tmask;
        me->file_offset    = ed->file_offset;
        me->slot_dsp_vaddr = 0ULL;
        me->total_bytes    = ed->total_bytes;
        me->assigned_slot  = Q4_SLOT_INVALID;
    }
    for (uint32_t w = 0u; w < Q4_MISS_BITMAP_WORDS; w++) {
        __atomic_store_n(&mb->host_ready_bitmap[w],   0ULL, __ATOMIC_RELAXED);
        __atomic_store_n(&mb->host_offload_bitmap[w], 0ULL, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&mb->host_err_count, 0u, __ATOMIC_RELAXED);
    /* Strict ping-pong (NG-ISA-10 / #74 rule #2): flush+inv entries[] & cleared line 1
     * BEFORE publishing dsp_req_seq; DSP never writes them again during this wave! */
    q4_dcache_flush_inv(&mb->entries[0], (size_t)w_cnt * sizeof(q4_miss_entry_t));
    q4_dcache_flush_inv(&mb->host_ack_seq, Q4_IPC_CACHELINE);

    mb->layer_id = layer_id;
    mb->n_misses = w_cnt;
    mb->n_hits   = report_n_hits;
    mb->batch_k  = batch_k;
    uint32_t rflags = (layer_id == Q4_MTP_LAYER_ID) ? Q4_MB_FLAG_MTP_LAYER : 0u;
    int allow_off = 0;
    const uint32_t max_off_k = is_prefill_gpu ? Q4_MAX_BATCH_K : 32u;
    /* Path 3 Hybrid Tier-2 (#62/#64/#66) & Wave-10 Prefill GPU Peel (#567):
     * publish x_in[K,2048] (once on wave 0) + per-wave cw[w_cnt,K] so pinned Oryon /
     * Adreno GPU evaluates Tier-2 experts in-place strictly concurrently with DSP! */
    if (mb->cpu_x_moe_dsp_vaddr != 0ULL && mb->cpu_y_out_dsp_vaddr != 0ULL &&
        batch_k <= max_off_k && w_cnt <= Q4_MAX_MISSES_PER_LAYER) {
        float *cx = (float *)(uintptr_t)mb->cpu_x_moe_dsp_vaddr;
        const size_t x_elems = (size_t)batch_k * dim;
        const size_t w_elems = (size_t)w_cnt * batch_k;
        float *cw = cx + x_elems;
        if (w_start == 0u) {
            memcpy(cx, x_in, x_elems * sizeof(float));
        }
        memset(cw, 0, w_elems * sizeof(float));
        for (uint32_t m = 0u; m < w_cnt; m++) {
            const moe_group_t *grp = &groups[miss_list[w_start + m]];
            for (uint32_t ti = 0u; ti < grp->n_toks; ti++) {
                if (grp->tok_idx[ti] < batch_k) {
                    cw[(size_t)m * batch_k + grp->tok_idx[ti]] = grp->tok_w[ti];
                }
            }
        }
        if (w_start == 0u) {
            q4_dcache_clean(cx, (x_elems + w_elems) * sizeof(float));
        } else {
            q4_dcache_clean(cw, w_elems * sizeof(float));
        }
        rflags |= Q4_MB_FLAG_CPU_SME;
        if (is_prefill_gpu) rflags |= Q4_MB_FLAG_PREFILL_GPU;
        allow_off = 1;
    }
    mb->req_flags = rflags;
    uint64_t req_seq = mb->dsp_req_seq + 1ULL;
    /* Commit metadata fields to DDR before bumping dsp_req_seq so host never sees
     * the new sequence number ahead of layer_id / n_misses / req_flags / entries[]. */
    q4_dcache_clean(&mb->dsp_req_seq, Q4_IPC_CACHELINE);
    __atomic_store_n(&mb->dsp_req_seq, req_seq, __ATOMIC_RELEASE);
    q4_dcache_clean(&mb->dsp_req_seq, Q4_IPC_CACHELINE);
    if (out_allow_cpu_offload) *out_allow_cpu_offload = allow_off;
    return req_seq;
}

/* Grand Finale v1.0.0 (#746 Part A): Execute ready miss batch via moe_run_fitq_hit_pipe_ex
 * (W8A16 Deep-HMX for nt>=5 + 8T/6T HVX k4 for nt<=4, ping-pong uDMA40, +0 B VTCM/heap/stack
 * on q4_moe_layer_forward!). Non-FITQ misses cleanly fall through to moe_eval_expert. */
static __attribute__((noinline)) int moe_exec_ready_misses_chunked(
        q4_engine_ctx_t *ctx, const q4_expert_desc_t *layer_ed,
        moe_group_t *groups, const uint16_t *miss_list, uint32_t w_start,
        const uint16_t *rdy_mi, uint32_t n_rdy,
        const float *x_in, uint32_t batch_k, uint32_t top_k, uint32_t inter_exp,
        uint32_t step_flags, float *y_routed, float *y_slots, uint16_t *slot_mask,
        moe_fnt_xcache_t *fxc, q4_miss_mailbox_t *mb,
        q4_exp_slot_t *slots, uint32_t max_slots,
        uint32_t *unpin_slots, uint32_t *io_n_unpin,
        q4_vtcm_arena_t *vtcm, q4_dma_ctx_t *dma,
        int can_udma_hw, int can_udma, q4_prof_t *prof) {
    uint16_t fitq_g[Q4_MAX_MISSES_PER_LAYER];
    uint16_t other_r[Q4_MAX_MISSES_PER_LAYER];
    uint32_t n_fitq = 0u, n_other = 0u;
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
#ifdef __hexagon__
    const uint32_t pipe_nw = q4_session_n_workers(ctx->sess);
    const int can_fitq_pipe = (!use_ref && can_udma_hw && (pipe_nw == 8u || pipe_nw == 6u) &&
                               inter_exp == 512u && !ctx->host_exp_fn);
#else
    (void)vtcm; (void)dma; (void)can_udma_hw; (void)can_udma;
    const int can_fitq_pipe = (!use_ref && inter_exp == 512u && !ctx->host_exp_fn);
#endif

    for (uint32_t ri = 0u; ri < n_rdy; ri++) {
        const uint32_t mi = rdy_mi[ri];
        const q4_miss_entry_t *me = &mb->entries[mi];
        const uint16_t gidx = miss_list[w_start + mi];
        moe_group_t *gm = &groups[gidx];
        const q4_expert_desc_t *edm = &layer_ed[gm->expert_id];
        if (slots && me->assigned_slot < max_slots && *io_n_unpin < Q4_NUM_EXPERTS) {
            unpin_slots[(*io_n_unpin)++] = me->assigned_slot;
        }
        const uint64_t mva = me->slot_dsp_vaddr;
        if (mva == 0ULL) {
            for (uint32_t rj = ri + 1u; rj < n_rdy; rj++) {
                const q4_miss_entry_t *mej = &mb->entries[rdy_mi[rj]];
                if (slots && mej->assigned_slot < max_slots && *io_n_unpin < Q4_NUM_EXPERTS) {
                    unpin_slots[(*io_n_unpin)++] = mej->assigned_slot;
                }
            }
            return Q4_ERR_MISS_IO_FAIL;
        }
        gm->ddr_va  = mva;
#ifdef __hexagon__
        gm->ddr_ptr = q4_va_is_ext40(mva) ? NULL : (const uint8_t *)(uintptr_t)mva;
#else
        gm->ddr_ptr = (const uint8_t *)(uintptr_t)mva;
#endif
        int is_fitq = (can_fitq_pipe &&
                       edm->layout_mode == Q4_LAYOUT_HVX_FITQ32 &&
                       edm->gate_off < edm->total_bytes &&
                       edm->up_off   < edm->total_bytes &&
                       edm->down_off < edm->total_bytes);
#ifdef __hexagon__
        if (is_fitq && edm->total_bytes > vtcm->moe.expert_buf_bytes) is_fitq = 0;
#else
        if (is_fitq && gm->ddr_ptr == NULL) is_fitq = 0;
#endif
        if (is_fitq) {
            fitq_g[n_fitq++] = gidx;
        } else {
            other_r[n_other++] = (uint16_t)ri;
        }
    }

    if (n_fitq > 0u) {
#ifdef __hexagon__
        ctx->dma_busy_moe = 1;
        int prc = moe_run_fitq_hit_pipe_ex(ctx, vtcm, dma, 1, layer_ed, groups,
                                           fitq_g, n_fitq, x_in, batch_k, top_k,
                                           step_flags, y_routed, y_slots, slot_mask,
                                           fxc, prof, 0, NULL, NULL, NULL);
        ctx->dma_busy_moe = 0;
#else
        int prc = moe_run_fitq_hit_pipe_ex(ctx, NULL, NULL, 0, layer_ed, groups,
                                           fitq_g, n_fitq, x_in, batch_k, top_k,
                                           step_flags, y_routed, y_slots, slot_mask,
                                           fxc, prof, 0, NULL, NULL, NULL);
#endif
        if (prc != Q4_OK) return prc;
    }

    if (n_other > 0u) {
#ifdef __hexagon__
        int cur_in_vtcm = 0;
        if (can_udma_hw) {
            ctx->dma_busy_moe = 1;
            const moe_group_t *gm0 = &groups[miss_list[w_start + rdy_mi[other_r[0]]]];
            const q4_expert_desc_t *edm0 = &layer_ed[gm0->expert_id];
            if ((can_udma || q4_va_is_ext40(gm0->ddr_va)) &&
                edm0->total_bytes <= vtcm->moe.expert_buf_bytes) {
                if (q4_dma_copy_async_1d_va64(dma, 0u, vtcm->moe.expert_buf[0],
                                              gm0->ddr_va, edm0->total_bytes, 1) == Q4_OK) {
                    cur_in_vtcm = 1;
                }
            }
        }
#endif
        for (uint32_t oi = 0u; oi < n_other; oi++) {
            const uint32_t mi = rdy_mi[other_r[oi]];
            const moe_group_t *gm = &groups[miss_list[w_start + mi]];
            const q4_expert_desc_t *edm = &layer_ed[gm->expert_id];
            const uint64_t mva = gm->ddr_va;
#ifdef __hexagon__
            const uint32_t cur_buf = oi & 1u;
            const uint32_t nxt_buf = cur_buf ^ 1u;
            if (!cur_in_vtcm && q4_va_is_ext40(mva)) {
                if (can_udma_hw) (void)q4_dma_wait_all(dma);
                ctx->dma_busy_moe = 0;
                return Q4_ERR_MISS_IO_FAIL;
            }
            int nxt_in_vtcm = 0;
            if (can_udma_hw && oi + 1u < n_other) {
                const moe_group_t *gmn = &groups[miss_list[w_start + rdy_mi[other_r[oi + 1u]]]];
                const q4_expert_desc_t *edmn = &layer_ed[gmn->expert_id];
                if ((can_udma || q4_va_is_ext40(gmn->ddr_va)) &&
                    edmn->total_bytes <= vtcm->moe.expert_buf_bytes) {
                    int lrc = cur_in_vtcm
                        ? q4_dma_link_1d_va64(dma, cur_buf, nxt_buf, vtcm->moe.expert_buf[nxt_buf],
                                              gmn->ddr_va, edmn->total_bytes, 1)
                        : q4_dma_copy_async_1d_va64(dma, nxt_buf, vtcm->moe.expert_buf[nxt_buf],
                                                    gmn->ddr_va, edmn->total_bytes, 1);
                    if (lrc == Q4_OK) {
                        nxt_in_vtcm = 1;
                    }
                }
            }
            if (cur_in_vtcm) {
                uint64_t dw0 = q4_read_pcycles();
                (void)q4_dma_wait_slot(dma, cur_buf);
                if (prof) prof->dma_wait_pcycles += q4_read_pcycles() - dw0;
            }
            const uint8_t *ebase = cur_in_vtcm
                                 ? vtcm->moe.expert_buf[cur_buf]
                                 : (const uint8_t *)(uintptr_t)mva;
            if (!cur_in_vtcm) {
                q4_dcache_invalidate(ebase, edm->total_bytes);
            }
            moe_eval_expert(ctx, edm, ebase, x_in, gm, step_flags,
                            y_routed, y_slots, slot_mask, top_k, fxc);
            cur_in_vtcm = nxt_in_vtcm;
#else
            moe_eval_expert(ctx, edm, (const uint8_t *)(uintptr_t)mva, x_in, gm, step_flags,
                            y_routed, y_slots, slot_mask, top_k, fxc);
#endif
            if (prof) prof->ddr_bytes_read += edm->total_bytes;
        }
#ifdef __hexagon__
        if (can_udma_hw) (void)q4_dma_wait_all(dma);
        ctx->dma_busy_moe = 0;
#endif
    }
    return Q4_OK;
}

int q4_moe_layer_forward(q4_engine_ctx_t *ctx, uint32_t layer_id,
                         const float *x_in, uint32_t batch_k,
                         uint32_t step_flags, float *y_out, q4_prof_t *prof) {
    if (!ctx || !ctx->state || layer_id >= Q4_MAX_LAYERS_TOTAL) return Q4_ERR_INVALID_ARG;
    const uint32_t dim       = Q4_HIDDEN_SIZE;
    const uint32_t n_exp     = ctx->rm_hdr ? ctx->rm_hdr->n_experts      : Q4_NUM_EXPERTS;
    const uint32_t hdr_top_k = (ctx->rm_hdr && ctx->rm_hdr->n_experts_used > 0u)
                             ? ctx->rm_hdr->n_experts_used : Q4_TOP_K_EXPERTS;
    const uint32_t k_train   = ctx->moe_k_train_override
                             ? (uint32_t)ctx->moe_k_train_override : hdr_top_k;
    const uint32_t top_k     = ctx->moe_top_k_override
                             ? (uint32_t)ctx->moe_top_k_override : hdr_top_k;
    const uint32_t moe_cal   = (uint32_t)ctx->moe_norm_cal;
    if (top_k == 0u || top_k > Q4_MOE_MAX_TOP_K || top_k > n_exp ||
        k_train == 0u || k_train > Q4_MOE_MAX_TOP_K || k_train > n_exp ||
        moe_cal > Q4_MOE_CAL_TOKEN_ALPHA) {
        return Q4_ERR_INVALID_ARG;
    }
    /* Watch Your Norms Eq. 4 (sglang#57122): exact identity when cal==OFF or top_k==k_train! */
    const int      use_eq4_cal = (moe_cal == Q4_MOE_CAL_TOKEN_ALPHA && top_k != k_train) ? 1 : 0;
    const uint32_t k_sel       = (use_eq4_cal && k_train > top_k) ? k_train : top_k;
    const float    r_scale   = (ctx->rm_hdr && ctx->rm_hdr->router_scale > 0.0f)
                             ? ctx->rm_hdr->router_scale : 1.0f;
    const q4_tensor_view_t *w_router = &ctx->layer_t[layer_id][Q4_TID_FFN_GATE_INP];
    if (!w_router->data || !ctx->expert_dir) return Q4_ERR_NOT_INIT;

    q4_dbg_emit(ctx, 0u, layer_id, "moe_in",
                x_in + (size_t)(batch_k - 1u) * dim, dim * sizeof(float));

    /* 1. Router matmul + NaN-safe softmax + top-k_sel (lowest ID breaks ties) + Eq. 4 renorm */
    uint64_t c0 = q4_read_pcycles();
    float *r_logits = ctx->buf_qkvz; /* [batch_k, 256] (fits trivially in 12288*K) */
    /* Reuse tail of 128B-aligned ctx->buf_qkvz for probs[256] (saves 1 KiB + align off stack!) */
    const size_t rl_used = ((size_t)batch_k * n_exp + 31u) & ~(size_t)31u;
    float *probs = r_logits + rl_used;
    q4_linear_f32(ctx, w_router, x_in, batch_k, 0u, n_exp, step_flags, r_logits, n_exp);
    q4_d05_on_real_router(ctx, layer_id, r_logits, batch_k, n_exp, step_flags);
    q4_dbg_emit(ctx, 0u, layer_id, "moe_router_logits",
                r_logits + (size_t)(batch_k - 1u) * n_exp, n_exp * sizeof(float));

#ifdef __hexagon__
    /* Arm 21a (§2.3): Pre-kick shared expert w_gate_shexp into VTCM expert_buf[0]
     * while router softmax + top-k + slot lookup execute on scalar/HVX! */
    if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && !ctx->dma_busy_moe && batch_k < 16u) {
        const q4_tensor_view_t *wg_sh = &ctx->layer_t[layer_id][Q4_TID_FFN_GATE_SHEXP];
        const uint32_t sh_inter = ctx->rm_hdr ? ctx->rm_hdr->shared_inter_size : Q4_SHARED_INTER;
        q4_vtcm_arena_t *vtcm_p = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma_p  = q4_session_dma(ctx->sess);
        if (wg_sh->data && wg_sh->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
            wg_sh->k_cols == dim && ((uintptr_t)wg_sh->data & 127u) == 0u &&
            vtcm_p && dma_p && dma_p->udma_enabled && vtcm_p->moe.expert_buf[0]) {
            const size_t gb = ((sh_inter + 31u) >> 5) * q4_tile32_bytes(wg_sh->qtype, dim);
            if (gb >= 512u * 1024u && gb <= (size_t)vtcm_p->moe.expert_buf_bytes) {
                q4_vtcm_preload_drain(ctx);
                if (q4_dma_copy_async_1d(dma_p, 0u, vtcm_p->moe.expert_buf[0],
                                         wg_sh->data, (uint32_t)gb, 1) == Q4_OK) {
                    ctx->vtcm_preload.src_ptr   = wg_sh->data;
                    ctx->vtcm_preload.src_va64  = 0ULL;
                    ctx->vtcm_preload.vslot_idx = 0u;
                    ctx->vtcm_preload.bytes     = (uint32_t)gb;
                    ctx->vtcm_preload.inflight  = 1u;
                }
            }
        }
    }
#endif

    int16_t exp_to_grp[Q4_NUM_EXPERTS];
    for (uint32_t e = 0u; e < Q4_NUM_EXPERTS; e++) exp_to_grp[e] = -1;
    /* Arm 21a (§1.1): Pre-allocate ctx->buf_moe_grp ONCE (0 malloc/free per layer!). */
    const size_t need_grp_b = (size_t)Q4_NUM_EXPERTS * sizeof(moe_group_t);
    if (!ctx->buf_moe_grp || ctx->buf_moe_grp_bytes < need_grp_b) {
        free(ctx->buf_moe_grp);
        ctx->buf_moe_grp = moe_alloc_aligned_128(need_grp_b);
        ctx->buf_moe_grp_bytes = ctx->buf_moe_grp ? need_grp_b : 0u;
    }
    moe_group_t *groups = (moe_group_t *)ctx->buf_moe_grp;
    if (!groups) { q4_vtcm_preload_drain(ctx); return Q4_ERR_INTERNAL; }
    uint32_t n_uniq = 0u;

    int32_t last_ids[Q4_MOE_MAX_TOP_K];
    float   last_w[Q4_MOE_MAX_TOP_K];

    for (uint32_t t = 0u; t < batch_k; t++) {
        const float *rl = r_logits + (size_t)t * n_exp;
        uint32_t best_id[Q4_MOE_MAX_TOP_K];
        float    best_w[Q4_MOE_MAX_TOP_K];
#ifdef __hexagon__
        if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && n_exp == 256u &&
            ((uintptr_t)rl & 127u) == 0u) {
            uint16_t top_i16[Q4_MOE_MAX_TOP_K];
            q4_moe_router_topk_from_logits_256_hvx(rl, top_k, k_train, k_sel,
                                                   use_eq4_cal, r_scale,
                                                   top_i16, best_w);
            for (uint32_t k = 0u; k < top_k; ++k) best_id[k] = (uint32_t)top_i16[k];
        } else
#endif
        {
#ifdef __hexagon__
            if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && (n_exp & 31u) == 0u && n_exp >= 32u) {
                q4_hvx_softmax_f32_v81(rl, probs, n_exp);
            } else
#endif
            {
                float rmax = -FLT_MAX;
                for (uint32_t e = 0u; e < n_exp; e++) {
                    float v = isfinite(rl[e]) ? rl[e] : -FLT_MAX; /* PolyStrata#675: guard NaN & +/-Inf */
                    probs[e] = v;
                    if (v > rmax) rmax = v;
                }
                float psum = 0.0f;
                for (uint32_t e = 0u; e < n_exp; e++) {
                    float pe = (probs[e] == -FLT_MAX) ? 0.0f : expf(probs[e] - rmax);
                    probs[e] = pe;
                    psum += pe;
                }
                float inv_z = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
                for (uint32_t e = 0u; e < n_exp; e++) probs[e] *= inv_z;
            }

            float best_p[Q4_MOE_MAX_TOP_K];
            for (uint32_t k = 0u; k < k_sel; k++) { best_id[k] = 0xFFFFFFFFu; best_p[k] = -1.0f; }
            for (uint32_t e = 0u; e < n_exp; e++) {
                float pe = probs[e];
                if (pe > best_p[k_sel - 1u] ||
                    (pe == best_p[k_sel - 1u] && e < best_id[k_sel - 1u])) {
                    uint32_t pos = k_sel - 1u;
                    while (pos > 0u &&
                           (pe > best_p[pos - 1u] || (pe == best_p[pos - 1u] && e < best_id[pos - 1u]))) {
                        best_p[pos]  = best_p[pos - 1u];
                        best_id[pos] = best_id[pos - 1u];
                        pos--;
                    }
                    best_p[pos]  = pe;
                    best_id[pos] = e;
                }
            }
            float wsum = 0.0f;
            if (use_eq4_cal) {
                for (uint32_t k = 0u; k < k_train; k++) wsum += best_p[k];
                if (wsum < 1.0e-8f) wsum = 1.0e-8f; /* Watch Your Norms Eq. 4 floor */
            } else {
                for (uint32_t k = 0u; k < top_k; k++) wsum += best_p[k];
                if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f; /* exact 2^-14 legacy floor */
            }
            float inv_w = r_scale / wsum;
            for (uint32_t k = 0u; k < top_k; k++) best_w[k] = best_p[k] * inv_w;
        }

        for (uint32_t k = 0u; k < top_k; k++) {
            uint32_t eid = best_id[k];
            float    wt  = best_w[k];
            if (t + 1u == batch_k) {
                last_ids[k] = (int32_t)eid;
                last_w[k]   = wt;
            }
            /* Canonical rank 0..top_k-1 sorted by expert_id ascending (#133 #3). */
            uint8_t canon_rank = 0u;
            for (uint32_t j = 0u; j < top_k; j++) {
                if (best_id[j] < eid) canon_rank++;
            }
            int16_t gi = exp_to_grp[eid];
            if (gi < 0) {
                gi = (int16_t)n_uniq++;
                exp_to_grp[eid] = gi;
                groups[gi].expert_id  = (uint16_t)eid;
                groups[gi].n_toks     = 0u;
                groups[gi].cache_slot = Q4_SLOT_INVALID;
                groups[gi].ddr_va     = 0ULL;
                groups[gi].ddr_ptr    = NULL;
                groups[gi].is_pinned  = 0u;
            }
            uint16_t slot_t = groups[gi].n_toks++;
            groups[gi].tok_idx[slot_t]  = (uint8_t)t;
            groups[gi].tok_slot[slot_t] = canon_rank;
            groups[gi].tok_w[slot_t]    = wt;
        }
    }
    if (prof) {
        prof->moe_router_pcycles += q4_read_pcycles() - c0;
        prof->exp_unique_total   += n_uniq;
    }

    q4_dbg_emit(ctx, Q4_DBG_ROUTER_TOPK, layer_id, "moe_topk_idx",
                last_ids, top_k * sizeof(int32_t));
    q4_dbg_emit(ctx, 0u, layer_id, "moe_topk_weights",
                last_w, top_k * sizeof(float));

    const q4_expert_desc_t *layer_ed = ctx->expert_dir + (size_t)layer_id * n_exp;
    float *y_routed = ctx->buf_tmp_b; /* [batch_k, 2048] */
    float *y_shared = ctx->buf_tmp_c; /* [batch_k, 2048] */
    memset(y_routed, 0, (size_t)batch_k * dim * sizeof(float));

    /* Arm 28a (B3+B4): Alias canonical y_slots[batch_k, top_k, dim] (<= 8 MiB for top_k<=8)
     * zero-cost over dead contiguous buf_qkvz+buf_tmp_a pool (-8.00 MiB CDSP heap at K=128!),
     * with lazy malloc fallback ONLY when top_k > 8. Move slot_mask to ctx (-256 B stack!). */
    float *y_slots = NULL;
    if (!ctx->moe_disable_y_slots && top_k > 0u && top_k <= Q4_MOE_MAX_TOP_K &&
        batch_k <= Q4_MAX_BATCH_K) {
        const size_t need_ys_el = (size_t)batch_k * top_k * dim;
        const size_t need_ys_b  = need_ys_el * sizeof(float);
        if (top_k <= 8u && ctx->buf_qkvz &&
            need_ys_el <= (size_t)ctx->max_batch_k * 16384u &&
            ctx->buf_qkvz_pool_elems >= (size_t)ctx->max_batch_k * 18432u) {
            y_slots = ctx->buf_qkvz;
        } else {
            if (!ctx->buf_moe_y_slots || ctx->buf_moe_y_slots_bytes < need_ys_b) {
                free(ctx->buf_moe_y_slots);
                ctx->buf_moe_y_slots = (float *)moe_alloc_aligned_128(need_ys_b);
                ctx->buf_moe_y_slots_bytes = ctx->buf_moe_y_slots ? need_ys_b : 0u;
            }
            y_slots = ctx->buf_moe_y_slots;
        }
    }
    uint16_t *slot_mask = ctx->moe_slot_mask;
    memset(slot_mask, 0, (size_t)batch_k * sizeof(uint16_t));
    int any_cpu_offload_layer = 0;
#ifdef __hexagon__
    int err_rc = Q4_OK;
#endif

    /* 2. Partition unique experts into hits vs misses (host is quiescent before dsp_req_seq++!). */
    uint16_t hit_list[Q4_NUM_EXPERTS];
    uint16_t miss_list[Q4_NUM_EXPERTS];
    uint32_t unpin_slots[Q4_NUM_EXPERTS];
    uint32_t n_hits = 0u, n_hits_dyn = 0u, n_misses = 0u, n_unpin = 0u;

    q4_exp_cache_hdr_t *chdr = ctx->state->exp_cache_hdr_vaddr
                             ? (q4_exp_cache_hdr_t *)(uintptr_t)ctx->state->exp_cache_hdr_vaddr : NULL;
    if (chdr) q4_dcache_invalidate(chdr, sizeof(*chdr));
    const uint32_t max_slots = (chdr && chdr->magic == 0x43584534u) ? chdr->max_slots : 0u;
    uint32_t *lookup = (chdr && chdr->magic == 0x43584534u)
                     ? (uint32_t *)((uint8_t *)chdr + chdr->lookup_table_off) : NULL;
    q4_exp_slot_t *slots = (chdr && chdr->magic == 0x43584534u)
                         ? (q4_exp_slot_t *)((uint8_t *)chdr + chdr->slots_off) : NULL;

    /* Arm 21a (§1.4): Static/pinned-slot fast-path (V4_fitq_ram10g: 0 eviction possible!).
     * Kills 1,280 (K=1) / ~7,680 (K=8) redundant q4_dcache_flush_inv(sl) + ref_count RMWs! */
    const uint32_t n_layers_tot = ctx->rm_hdr ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    const int all_slots_pinned = (lookup && slots && !ctx->host_exp_fn &&
                                  max_slots > 0u &&
                                  chdr->n_pinned_slots >= max_slots &&
                                  max_slots >= n_layers_tot * n_exp) ? 1 : 0;
    if (all_slots_pinned) {
        if (ctx->exp_cache_pinned_chdr != (const void *)chdr ||
            ctx->exp_cache_pinned_slots != max_slots) {
            q4_dcache_invalidate(lookup, (size_t)n_layers_tot * n_exp * sizeof(uint32_t));
            q4_dcache_invalidate(slots,  (size_t)max_slots * sizeof(q4_exp_slot_t));
            ctx->exp_cache_pinned_chdr  = (const void *)chdr;
            ctx->exp_cache_pinned_slots = max_slots;
        }
    } else if (lookup && slots && !ctx->host_exp_fn) {
        /* Host-only lookup row [layer_id * n_exp .. +n_exp-1] (1024 B, 128B-aligned). */
        q4_dcache_invalidate(&lookup[layer_id * n_exp], (size_t)n_exp * sizeof(uint32_t));
    }

    for (uint32_t g = 0u; g < n_uniq; g++) {
        uint32_t eid = groups[g].expert_id;
        const q4_expert_desc_t *ed = &layer_ed[eid];

        if (ctx->host_exp_fn) {
            hit_list[n_hits++] = (uint16_t)g;
            continue;
        }
        if (lookup && slots) {
            uint32_t sidx = __atomic_load_n(&lookup[layer_id * n_exp + eid], __ATOMIC_ACQUIRE);
            if (sidx < max_slots) {
                q4_exp_slot_t *sl = &slots[sidx];
                if (!all_slots_pinned) {
                    q4_dcache_invalidate(sl, sizeof(*sl));
                }
                uint32_t st = __atomic_load_n(&sl->state, __ATOMIC_ACQUIRE);
                if (st == Q4_SLOT_PINNED) {
                    /* Immutable pinned RAM slot: ZERO ref_count RMW, ZERO flush_inv! */
                    uint32_t key_now = __atomic_load_n(&sl->packed_key, __ATOMIC_ACQUIRE);
                    if (key_now == q4_pack_expert_key((uint16_t)layer_id, (uint16_t)eid) &&
                        sl->dsp_vaddr != 0ULL) {
                        groups[g].cache_slot = sidx;
                        groups[g].ddr_va     = sl->dsp_vaddr;
                        groups[g].is_pinned  = 1u;
#ifdef __hexagon__
                        groups[g].ddr_ptr    = q4_va_is_ext40(sl->dsp_vaddr)
                                             ? NULL : (const uint8_t *)(uintptr_t)sl->dsp_vaddr;
#else
                        groups[g].ddr_ptr    = (const uint8_t *)(uintptr_t)sl->dsp_vaddr;
#endif
                        hit_list[n_hits++]   = (uint16_t)g;
                        continue;
                    }
                } else if (st == Q4_SLOT_READY) {
                    /* Wave 3C-2 (D3): Host is 100% quiescent before dsp_req_seq++! Defer ref_count++
                     * & 3x dcache_flush_inv(sl) until if (n_misses > 0u) -> ZERO flush_inv on 0-miss! */
                    uint32_t key_now = __atomic_load_n(&sl->packed_key, __ATOMIC_ACQUIRE);
                    if (key_now == q4_pack_expert_key((uint16_t)layer_id, (uint16_t)eid) &&
                        sl->dsp_vaddr != 0ULL) {
                        groups[g].cache_slot = sidx;
                        groups[g].ddr_va     = sl->dsp_vaddr;
                        groups[g].is_pinned  = 0u;
#ifdef __hexagon__
                        groups[g].ddr_ptr    = q4_va_is_ext40(sl->dsp_vaddr)
                                             ? NULL : (const uint8_t *)(uintptr_t)sl->dsp_vaddr;
#else
                        groups[g].ddr_ptr    = (const uint8_t *)(uintptr_t)sl->dsp_vaddr;
#endif
                        hit_list[n_hits++]   = (uint16_t)g;
                        n_hits_dyn++;
                        continue;
                    }
                }
            }
            miss_list[n_misses++] = (uint16_t)g;
            continue;
        }
        uint64_t sva = moe_find_static_region_va(ctx->regions, ed->file_offset, ed->total_bytes);
        if (sva != 0ULL) {
            groups[g].ddr_va   = sva;
#ifdef __hexagon__
            groups[g].ddr_ptr  = q4_va_is_ext40(sva) ? NULL : (const uint8_t *)(uintptr_t)sva;
#else
            groups[g].ddr_ptr  = (const uint8_t *)(uintptr_t)sva;
#endif
            hit_list[n_hits++] = (uint16_t)g;
        } else {
            miss_list[n_misses++] = (uint16_t)g;
        }
    }

    const uint32_t n_real_misses = n_misses;
    uint32_t n_peeled = 0u;
    q4_miss_mailbox_t *mb = ctx->miss_mb;
    /* Wave-10 True Harmony V5 (#567): Strictly K >= 16 prefill Tier-2 dma40 FITQ32 peel.
     * STRICT DECODE GUARD: batch_k < 16u NEVER peels (0.0% decode/verify regression!). */
    if (batch_k >= 16u && batch_k <= Q4_MAX_BATCH_K &&
        layer_id < Q4_TRUNK_LAYERS &&
        (ctx->moe_accel_mask & Q4_ACCEL_GPU_PREFILL_MOE) != 0u &&
        ctx->moe_prefill_gpu_pct > 0u &&
        mb != NULL &&
        mb->cpu_x_moe_dsp_vaddr != 0ULL &&
        mb->cpu_y_out_dsp_vaddr != 0ULL &&
        !(step_flags & (Q4_STEP_FLAG_REF_C_KERNELS | Q4_STEP_FLAG_SYNC_ONLY_MISS)) &&
        !ctx->host_exp_fn) {
        n_peeled = moe_peel_t2_gpu_hits(ctx, layer_ed, groups, slots, max_slots,
                                        n_uniq, (uint32_t)ctx->moe_prefill_gpu_pct, 0,
                                        hit_list, &n_hits, &n_hits_dyn,
                                        miss_list, &n_misses);
    }

    if (prof) {
        prof->exp_hits   += n_hits;
        prof->exp_misses += n_real_misses;
    }
    q4_d05_on_layer_misses(ctx, layer_id, batch_k, n_real_misses, step_flags);
    if (chdr) {
        __atomic_fetch_add(&chdr->total_hits,   n_hits,        __ATOMIC_RELAXED);
        __atomic_fetch_add(&chdr->total_misses, n_real_misses, __ATOMIC_RELAXED);
        q4_dcache_flush_inv(chdr, sizeof(*chdr));
    }

    uint64_t req_seq = 0ULL;
    int allow_cpu_offload = 0;
    int dyn_hits_pinned   = 0;
    /* Wave-Partitional Prefill (llama.cpp#25294 / #72 / #84 / #895):
     * When batch_k > 1 and n_real_misses exceeds dynamic Tier-1 staging capacity, partition
     * unique cold experts into bounded waves <= wave_cap (up to Q4_MAX_MISSES_PER_LAYER=256
     * matching the 4x64b ready bitmap so cold layers launch in 1 wave instead of 5-8!).
     * Peeled Tier-2 GPU experts consume zero Tier-1 staging slots and launch together on
     * wave 0 BEFORE shared expert + DSP hits for maximum Tri-Silicon overlap! */
    uint32_t base_wave_cap = (n_misses > Q4_MAX_MISSES_PER_LAYER) ? Q4_MAX_MISSES_PER_LAYER : n_misses;
    uint32_t w0_cnt        = base_wave_cap;
    if (n_misses > 0u) {
        if (!mb || (step_flags & Q4_STEP_FLAG_SYNC_ONLY_MISS)) {
            if (mb && (step_flags & Q4_STEP_FLAG_SYNC_ONLY_MISS)) {
                /* Record first cold (layer_id, expert_id) locally for synchronous callers
                 * (e.g. Q4_OP_AUTONOMOUS_SPEC_WAVE) without bumping dsp_req_seq or waking Host. */
                const moe_group_t *g0 = &groups[miss_list[0]];
                mb->layer_id             = layer_id;
                mb->n_misses             = w0_cnt;
                mb->entries[0].layer_id  = (uint16_t)layer_id;
                mb->entries[0].expert_id = g0->expert_id;
            }
            q4_vtcm_preload_drain(ctx);
            return Q4_ERR_MISS_IO_FAIL;
        }
        /* Wave 3C-2 (D3): Pin dynamic hit slots NOW (strictly before dsp_req_seq++ wakes host!). */
        if (slots && n_hits_dyn > 0u) {
            for (uint32_t hi = 0u; hi < n_hits; hi++) {
                const moe_group_t *gh = &groups[hit_list[hi]];
                if (!gh->is_pinned && gh->cache_slot != Q4_SLOT_INVALID) {
                    q4_exp_slot_t *sl = &slots[gh->cache_slot];
                    __atomic_fetch_add(&sl->ref_count, 1u, __ATOMIC_ACQ_REL);
                    q4_dcache_flush_inv(sl, sizeof(*sl));
                }
            }
            dyn_hits_pinned = 1;
        }
        if (n_real_misses > 0u && batch_k > 1u && chdr && max_slots >= 4u) {
            uint32_t pinned_n = (chdr->n_pinned_slots < max_slots) ? chdr->n_pinned_slots : 0u;
            uint32_t dyn_tot  = max_slots - pinned_n;
            uint32_t cap = dyn_tot >> 1;
            if (cap < 4u) cap = (dyn_tot >= 4u) ? 4u : dyn_tot;
            if (cap > Q4_MAX_MISSES_PER_LAYER) cap = Q4_MAX_MISSES_PER_LAYER;
            if (cap > 0u) {
                uint32_t dyn_free = (dyn_tot > n_hits_dyn) ? (dyn_tot - n_hits_dyn) : 1u;
                uint32_t w0_cap   = (dyn_free < cap) ? dyn_free : cap;
                if (n_real_misses > cap || n_real_misses > w0_cap) {
                    base_wave_cap = cap;
                    uint32_t w0_real = (n_real_misses < w0_cap) ? n_real_misses : w0_cap;
                    w0_cnt = n_peeled + w0_real;
                    if (w0_cnt > Q4_MAX_MISSES_PER_LAYER) w0_cnt = Q4_MAX_MISSES_PER_LAYER;
                }
            }
        }
        /* Immediately post wave 0 so host GPU/UFS DMA overlaps shared expert + DSP hits! */
        req_seq = moe_post_miss_wave(mb, layer_id, batch_k, dim, x_in, layer_ed,
                                     groups, miss_list, 0u, w0_cnt, n_hits,
                                     (n_peeled > 0u) ? 1 : 0, &allow_cpu_offload);
    }

    /* 3. Compute gated shared expert IMMEDIATELY (overlaps host UFS miss I/O!) */
    c0 = q4_read_pcycles();
    moe_eval_shared_expert(ctx, layer_id, x_in, batch_k, step_flags, y_shared);
    if (prof) prof->moe_shared_pcycles += q4_read_pcycles() - c0;

    /* Arm 8: Pre-rotate & quantize x_in ONCE per layer for TRELLIS32 FNT-i8 gate/up!
     * Stored in L1D-cached DDR heap (NOT uncacheable VTCM!) -> 15/16 fewer FWHT+quant calls! */
    moe_fnt_xcache_t fxc;
    memset(&fxc, 0, sizeof(fxc));
    fxc.batch_k = batch_k;
#ifdef __hexagon__
    if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && (n_hits + n_misses) > 0u && (dim & 511u) == 0u) {
        const uint32_t g_first = (n_hits > 0u) ? (uint32_t)hit_list[0] : (uint32_t)miss_list[0];
        const q4_expert_desc_t *ed_ref = &layer_ed[groups[g_first].expert_id];
        if (ed_ref->layout_mode == Q4_LAYOUT_HVX_TRELLIS32 &&
            q4_qtype_is_fnt_i8(ed_ref->gate_qtype)) {
            const uint32_t ng512 = dim >> 9;
            const size_t xp_b = ((size_t)batch_k * dim + 127u) & ~(size_t)127u;
            const size_t xd_b = ((size_t)batch_k * ng512 * sizeof(float) + 127u) & ~(size_t)127u;
            uint8_t *buf = (uint8_t *)moe_alloc_aligned_128(xp_b + xd_b);
            if (buf) {
                fxc.xp        = (uint32_t *)buf;
                fxc.xd        = (float *)(buf + xp_b);
                fxc.tflags    = moe_eflags_to_tflags(ed_ref->flags);
                fxc.fwht_seed = ed_ref->fwht_seed;
                fxc.fwht_blk  = (ed_ref->flags & Q4_EFLAG_FWHT_GATE_UP) ? ed_ref->fwht_block_size : 0u;
                fxc.batch_k   = batch_k;
                q4_prepare_act_fnti8_g512(ctx, x_in, batch_k, dim, fxc.fwht_blk,
                                          fxc.tflags, fxc.fwht_seed, step_flags, fxc.xp, fxc.xd);
                fxc.valid = 1;
            }
        }
    }
#endif

    /* 4. Compute ALL hit routed experts!
     *    Arm 21a (§1): In-place partition hit_list[0..n_fitq) = FITQ hits -> ONE persistent
     *    sub-megakernel dispatch across ALL hit FITQ experts of layer L; hit_list[n_fitq..n_hits)
     *    uses the existing ping-pong VTCM uDMA / scalar path cleanly! */
    c0 = q4_read_pcycles();
    const uint32_t inter_exp = ctx->rm_hdr ? ctx->rm_hdr->expert_inter_size : Q4_EXPERT_INTER;
    uint32_t hit_start = 0u;
#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
    const int can_udma_hw = (vtcm && dma && dma->udma_enabled &&
                             vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1]);
    const int can_udma    = can_udma_hw && !(step_flags & Q4_STEP_FLAG_REF_C_KERNELS);
    const uint32_t moe_nw = q4_session_n_workers(ctx->sess);
    if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && can_udma && n_hits > 0u &&
        inter_exp == 512u && dim == 2048u &&
        (moe_nw == 8u || moe_nw == 6u || moe_nw == 4u || moe_nw == 1u) &&
        !ctx->host_exp_fn) {
        uint32_t n_fitq = 0u;
        for (uint32_t hi = 0u; hi < n_hits; hi++) {
            const moe_group_t *gc = &groups[hit_list[hi]];
            const q4_expert_desc_t *edc = &layer_ed[gc->expert_id];
            if (edc->layout_mode == Q4_LAYOUT_HVX_FITQ32 &&
                gc->ddr_va != 0ULL && edc->total_bytes <= vtcm->moe.expert_buf_bytes &&
                edc->gate_off < edc->total_bytes && edc->up_off < edc->total_bytes &&
                edc->down_off < edc->total_bytes) {
                uint16_t tmp = hit_list[n_fitq];
                hit_list[n_fitq] = hit_list[hi];
                hit_list[hi] = tmp;
                n_fitq++;
            }
        }
        if (n_fitq > 0u) {
            ctx->dma_busy_moe = 1;
            err_rc = moe_run_fitq_hit_pipe(ctx, vtcm, dma, 1, layer_ed, groups,
                                           hit_list, n_fitq, x_in, batch_k, top_k,
                                           step_flags, y_routed, y_slots, slot_mask,
                                           &fxc, prof);
            ctx->dma_busy_moe = 0;
            if (err_rc != Q4_OK) {
                if (slots && dyn_hits_pinned) {
                    for (uint32_t hi = 0u; hi < n_hits; hi++) {
                        const moe_group_t *gh = &groups[hit_list[hi]];
                        if (!gh->is_pinned && gh->cache_slot != Q4_SLOT_INVALID &&
                            n_unpin < Q4_NUM_EXPERTS) {
                            unpin_slots[n_unpin++] = gh->cache_slot;
                        }
                    }
                    moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                }
                free(fxc.xp);
                return err_rc;
            }
            if (slots && dyn_hits_pinned) {
                for (uint32_t hi = 0u; hi < n_fitq; hi++) {
                    const moe_group_t *gc = &groups[hit_list[hi]];
                    if (!gc->is_pinned && gc->cache_slot != Q4_SLOT_INVALID &&
                        n_unpin < Q4_NUM_EXPERTS) {
                        unpin_slots[n_unpin++] = gc->cache_slot;
                    }
                }
            }
            hit_start = n_fitq;
        }
    }
    if (can_udma_hw) {
        if (hit_start < n_hits) {
        ctx->dma_busy_moe = 1;
        /* Prime first remaining hit expert into VTCM slot 0 (always stage 40-bit VA via desc_type=10!). */
        const moe_group_t *g0 = &groups[hit_list[hit_start]];
        const q4_expert_desc_t *ed0 = &layer_ed[g0->expert_id];
        int want0 = can_udma || q4_va_is_ext40(g0->ddr_va);
        int cur_in_vtcm = (want0 && g0->ddr_va != 0ULL &&
                           ed0->total_bytes <= vtcm->moe.expert_buf_bytes);
        if (cur_in_vtcm) {
            if (q4_dma_copy_async_1d_va64(dma, 0u, vtcm->moe.expert_buf[0],
                                          g0->ddr_va, ed0->total_bytes, 1) != Q4_OK) {
                cur_in_vtcm = 0;
            }
        }
        uint32_t fail_hi = n_hits;
        for (uint32_t hi = hit_start; hi < n_hits; hi++) {
            uint32_t cur_buf = (hi - hit_start) & 1u;
            uint32_t nxt_buf = cur_buf ^ 1u;
            const moe_group_t *gc = &groups[hit_list[hi]];
            const q4_expert_desc_t *edc = &layer_ed[gc->expert_id];

            if (!cur_in_vtcm && q4_va_is_ext40(gc->ddr_va)) {
                err_rc  = Q4_ERR_MISS_IO_FAIL;
                fail_hi = hi;
                break;
            }
            int nxt_in_vtcm = 0;
            if (hi + 1u < n_hits) {
                const moe_group_t *gn = &groups[hit_list[hi + 1u]];
                const q4_expert_desc_t *edn = &layer_ed[gn->expert_id];
                int want_n = can_udma || q4_va_is_ext40(gn->ddr_va);
                if (want_n && gn->ddr_va != 0ULL &&
                    edn->total_bytes <= vtcm->moe.expert_buf_bytes) {
                    int lrc = cur_in_vtcm
                        ? q4_dma_link_1d_va64(dma, cur_buf, nxt_buf, vtcm->moe.expert_buf[nxt_buf],
                                              gn->ddr_va, edn->total_bytes, 1)
                        : q4_dma_copy_async_1d_va64(dma, nxt_buf, vtcm->moe.expert_buf[nxt_buf],
                                                    gn->ddr_va, edn->total_bytes, 1);
                    if (lrc == Q4_OK) {
                        nxt_in_vtcm = 1;
                    }
                }
            }
            if (cur_in_vtcm) {
                uint64_t dw0 = q4_read_pcycles();
                (void)q4_dma_wait_slot(dma, cur_buf);
                if (prof) prof->dma_wait_pcycles += q4_read_pcycles() - dw0;
            }
            const uint8_t *ebase = cur_in_vtcm ? vtcm->moe.expert_buf[cur_buf] : gc->ddr_ptr;
            if (!cur_in_vtcm && ebase) {
                q4_dcache_invalidate(ebase, edc->total_bytes);
            }
            moe_eval_expert(ctx, edc, ebase, x_in, gc, step_flags,
                            y_routed, y_slots, slot_mask, top_k, &fxc);
            if (prof) prof->ddr_bytes_read += edc->total_bytes;
            if (slots && dyn_hits_pinned && !gc->is_pinned && gc->cache_slot != Q4_SLOT_INVALID &&
                n_unpin < Q4_NUM_EXPERTS) {
                unpin_slots[n_unpin++] = gc->cache_slot;
            }
            cur_in_vtcm = nxt_in_vtcm;
        }
        (void)q4_dma_wait_all(dma);
        ctx->dma_busy_moe = 0;
        if (err_rc != Q4_OK) {
            if (slots && dyn_hits_pinned) {
                /* Only push remaining [fail_hi..n_hits) slots; [hit_start..fail_hi) already pushed! */
                for (uint32_t hi = fail_hi; hi < n_hits; hi++) {
                    const moe_group_t *gh = &groups[hit_list[hi]];
                    if (!gh->is_pinned && gh->cache_slot != Q4_SLOT_INVALID &&
                        n_unpin < Q4_NUM_EXPERTS) {
                        unpin_slots[n_unpin++] = gh->cache_slot;
                    }
                }
                moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
            }
            free(fxc.xp);
            return err_rc;
        }
        } /* hit_start < n_hits */
    } else
#endif
    {
#ifndef __hexagon__
        /* Host-ref portable exercise of moe_run_fitq_hit_pipe when !use_ref & direct ddr_ptr! */
        if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && hit_start < n_hits &&
            inter_exp == 512u && dim == 2048u && !ctx->host_exp_fn) {
            uint32_t n_fitq = 0u;
            for (uint32_t hi = hit_start; hi < n_hits; hi++) {
                const moe_group_t *gc = &groups[hit_list[hi]];
                const q4_expert_desc_t *edc = &layer_ed[gc->expert_id];
                if (edc->layout_mode == Q4_LAYOUT_HVX_FITQ32 && gc->ddr_ptr != NULL &&
                    edc->gate_off < edc->total_bytes && edc->up_off < edc->total_bytes &&
                    edc->down_off < edc->total_bytes) {
                    uint16_t tmp = hit_list[hit_start + n_fitq];
                    hit_list[hit_start + n_fitq] = hit_list[hi];
                    hit_list[hi] = tmp;
                    n_fitq++;
                }
            }
            if (n_fitq > 0u) {
                int prc = moe_run_fitq_hit_pipe(ctx, NULL, NULL, 0, layer_ed, groups,
                                                hit_list + hit_start, n_fitq, x_in, batch_k, top_k,
                                                step_flags, y_routed, y_slots, slot_mask,
                                                &fxc, prof);
                if (prc != Q4_OK) {
                    if (slots && dyn_hits_pinned) {
                        for (uint32_t hi = hit_start; hi < n_hits; hi++) {
                            const moe_group_t *gh = &groups[hit_list[hi]];
                            if (!gh->is_pinned && gh->cache_slot != Q4_SLOT_INVALID &&
                                n_unpin < Q4_NUM_EXPERTS) {
                                unpin_slots[n_unpin++] = gh->cache_slot;
                            }
                        }
                        moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                    }
                    free(fxc.xp);
                    return prc;
                }
                if (slots && dyn_hits_pinned) {
                    for (uint32_t hi = 0u; hi < n_fitq; hi++) {
                        const moe_group_t *gc = &groups[hit_list[hit_start + hi]];
                        if (!gc->is_pinned && gc->cache_slot != Q4_SLOT_INVALID &&
                            n_unpin < Q4_NUM_EXPERTS) {
                            unpin_slots[n_unpin++] = gc->cache_slot;
                        }
                    }
                }
                hit_start += n_fitq;
            }
        }
#endif
        for (uint32_t hi = hit_start; hi < n_hits; hi++) {
            const moe_group_t *gc = &groups[hit_list[hi]];
            const q4_expert_desc_t *edc = &layer_ed[gc->expert_id];
            const uint8_t *ebase = gc->ddr_ptr;
            if (ctx->host_exp_fn) {
                if (ctx->host_exp_cap < edc->total_bytes) {
                    size_t ncap = edc->total_bytes;
                    if (ncap < 2304u * 1024u) ncap = 2304u * 1024u;
                    free(ctx->host_exp_scratch[0]);
                    ctx->host_exp_scratch[0] = (uint8_t *)malloc(ncap);
                    ctx->host_exp_cap = ctx->host_exp_scratch[0] ? ncap : 0u;
                }
                ebase = ctx->host_exp_fn(ctx->host_exp_user, layer_id, gc->expert_id, edc,
                                         ctx->host_exp_scratch[0], ctx->host_exp_cap);
                if (!ebase) {
                    if (slots && dyn_hits_pinned) {
                        for (uint32_t rhi = hi; rhi < n_hits; rhi++) {
                            const moe_group_t *gh = &groups[hit_list[rhi]];
                            if (!gh->is_pinned && gh->cache_slot != Q4_SLOT_INVALID &&
                                n_unpin < Q4_NUM_EXPERTS) {
                                unpin_slots[n_unpin++] = gh->cache_slot;
                            }
                        }
                        moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                    }
                    free(fxc.xp);
                    return Q4_ERR_MISS_IO_FAIL;
                }
            } else {
#ifdef __hexagon__
                if (q4_va_is_ext40(gc->ddr_va)) {
                    if (slots && dyn_hits_pinned) {
                        for (uint32_t rhi = hi; rhi < n_hits; rhi++) {
                            const moe_group_t *gh = &groups[hit_list[rhi]];
                            if (!gh->is_pinned && gh->cache_slot != Q4_SLOT_INVALID &&
                                n_unpin < Q4_NUM_EXPERTS) {
                                unpin_slots[n_unpin++] = gh->cache_slot;
                            }
                        }
                        moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                    }
                    free(fxc.xp);
                    return Q4_ERR_MISS_IO_FAIL;
                }
#endif
                if (ebase) q4_dcache_invalidate(ebase, edc->total_bytes);
            }
            moe_eval_expert(ctx, edc, ebase, x_in, gc, step_flags,
                            y_routed, y_slots, slot_mask, top_k, &fxc);
            if (prof) prof->ddr_bytes_read += edc->total_bytes;
            if (slots && dyn_hits_pinned && !gc->is_pinned && gc->cache_slot != Q4_SLOT_INVALID &&
                n_unpin < Q4_NUM_EXPERTS) {
                unpin_slots[n_unpin++] = gc->cache_slot;
            }
        }
    }
    if (prof) prof->moe_routed_hit_pcycles += q4_read_pcycles() - c0;

    /* 5. Incrementally drain miss experts in bounded staging-safe waves! */
    if (n_misses > 0u) {
        const uint64_t wd_limit = q4_session_watchdog_limit(ctx->sess);
        uint32_t w_start = 0u;
        uint32_t w_cnt   = w0_cnt;

        while (w_start < n_misses) {
            if (w_start > 0u) {
                uint32_t rem_all = n_misses - w_start;
                w_cnt = (rem_all < base_wave_cap) ? rem_all : base_wave_cap;
                /* report_n_hits = 0 on subsequent waves so host stat_t1_hits is exact! */
                req_seq = moe_post_miss_wave(mb, layer_id, batch_k, dim, x_in, layer_ed,
                                             groups, miss_list, w_start, w_cnt, 0u, 0,
                                             &allow_cpu_offload);
            }

            uint64_t done_mask[Q4_MISS_BITMAP_WORDS] = {0, 0, 0, 0};
            uint32_t remaining = w_cnt;
            uint32_t spins = 0u;
            int any_offloaded = 0;
            uint64_t wd_start = q4_read_pcycles();
            uint64_t drain_t0 = wd_start;
            uint64_t drain_work_pcycles = 0ULL;

            while (remaining > 0u) {
                /* Refresh host-only miss_mb cacheline 1 [host_ack_seq, bitmaps, err_count, io_bytes]. */
                q4_dcache_invalidate(&mb->host_ack_seq, Q4_IPC_CACHELINE);
                int found = 0;
                /* Batch-collect all currently ready miss bits so warm Tier-2 dma40 (desc_type=10)
                 * and UFS bursts ping-pong overlap uDMA with 8-thread HVX compute! */
                uint16_t rdy_mi[Q4_MAX_MISSES_PER_LAYER];
                uint32_t n_rdy = 0u;
                for (uint32_t w = 0u; w < Q4_MISS_BITMAP_WORDS; w++) {
                    uint64_t rdy = __atomic_load_n(&mb->host_ready_bitmap[w], __ATOMIC_ACQUIRE);
                    uint64_t off = __atomic_load_n(&mb->host_offload_bitmap[w], __ATOMIC_ACQUIRE);
                    uint64_t avail = (rdy | off) & ~done_mask[w];
                    while (avail != 0ULL) {
                        uint32_t bit = (uint32_t)__builtin_ctzll(avail);
                        uint32_t mi  = (w << 6) | bit;
                        avail        &= (avail - 1ULL);
                        done_mask[w] |= (1ULL << bit);
                        if (mi >= w_cnt) continue;
                        found = 1;
                        remaining--;
                        if ((off >> bit) & 1ULL) {
                            any_offloaded = 1;
                            if (prof) prof->exp_sme_offloaded++;
                            wd_start = q4_read_pcycles();
                            spins = 0u;
                            continue;
                        }
                        q4_dcache_invalidate(&mb->entries[mi], sizeof(q4_miss_entry_t));
                        rdy_mi[n_rdy++] = (uint16_t)mi;
                    }
                }
                if (n_rdy > 0u) {
                    uint64_t mc0 = q4_read_pcycles();
                    int mrc = moe_exec_ready_misses_chunked(
                        ctx, layer_ed, groups, miss_list, w_start, rdy_mi, n_rdy,
                        x_in, batch_k, top_k, inter_exp, step_flags,
                        y_routed, y_slots, slot_mask, &fxc, mb,
                        slots, max_slots, unpin_slots, &n_unpin,
#ifdef __hexagon__
                        vtcm, dma, can_udma_hw, can_udma,
#else
                        NULL, NULL, 0, 0,
#endif
                        prof);
                    if (mrc != Q4_OK) {
                        moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                        free(fxc.xp);
                        return mrc;
                    }
                    {
                        uint64_t mc_dt = q4_read_pcycles() - mc0;
                        drain_work_pcycles += mc_dt;
                        if (prof) prof->moe_routed_miss_pcycles += mc_dt;
                    }
                    wd_start = q4_read_pcycles();
                    spins = 0u;
                }
                if (found) continue;

                if (__atomic_load_n(&mb->host_err_count, __ATOMIC_ACQUIRE) > 0u) {
                    moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                    free(fxc.xp);
                    return Q4_ERR_MISS_IO_FAIL;
                }
                if (q4_session_abort_requested(ctx->sess)) {
                    moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                    free(fxc.xp);
                    return Q4_ERR_WATCHDOG;
                }
                /* Anti-deadlock for tight Tier-1 staging: if host stalls mid-wave,
                 * release completed ref_counts so host eviction retry can proceed. */
                if (slots && n_unpin > 0u && spins == 64u) {
                    moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                }
                /* 0xfff-masked hardware pcycle watchdog check (<1s clean abort!) */
                if ((++spins & 0xFFFu) == 0u) {
                    uint64_t now = q4_read_pcycles();
                    if (now > wd_start && (now - wd_start) > wd_limit) {
                        if (prof) prof->moe_miss_wait_pcycles += (now - wd_start);
                        moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                        free(fxc.xp);
                        return Q4_ERR_WATCHDOG;
                    }
                }
#ifdef __hexagon__
                __asm__ volatile("pause(#32)" ::: "memory");
#endif
            }

            /* ALWAYS synchronize on host_ack_seq == req_seq at the end of EVERY miss wave
             * before unpinning shared 32B slots[], reading cpu_y_out, OR letting the next
             * wave/layer call moe_post_miss_wave() and overwrite mb->entries[]! */
            {
                uint32_t asp = 0u;
                uint64_t aw0 = q4_read_pcycles();
                q4_dcache_invalidate(&mb->host_ack_seq, Q4_IPC_CACHELINE);
                while (__atomic_load_n(&mb->host_ack_seq, __ATOMIC_ACQUIRE) != req_seq) {
                    if (q4_session_abort_requested(ctx->sess)) {
                        moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                        free(fxc.xp);
                        return Q4_ERR_WATCHDOG;
                    }
                    if ((++asp & 0xFFFu) == 0u) {
                        uint64_t now = q4_read_pcycles();
                        if (now > aw0 && (now - aw0) > wd_limit) {
                            if (prof) prof->moe_miss_wait_pcycles += (now - aw0);
                            moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                            free(fxc.xp);
                            return Q4_ERR_WATCHDOG;
                        }
                    }
#ifdef __hexagon__
                    __asm__ volatile("pause(#16)" ::: "memory");
#endif
                    q4_dcache_invalidate(&mb->host_ack_seq, Q4_IPC_CACHELINE);
                }
                if (slots && n_unpin > 0u) {
                    moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                }
            }
            if (prof) {
                uint64_t drain_tot = q4_read_pcycles() - drain_t0;
                if (drain_tot > drain_work_pcycles) {
                    prof->moe_miss_wait_pcycles += (drain_tot - drain_work_pcycles);
                }
            }
            if (any_offloaded && allow_cpu_offload) {
                any_cpu_offload_layer = 1;
                const float *cy = (const float *)(uintptr_t)mb->cpu_y_out_dsp_vaddr;
                const uint32_t total_f = batch_k * dim;
                q4_dcache_invalidate(cy, (size_t)total_f * sizeof(float));
#ifdef __hexagon__
                if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                    ((uintptr_t)y_routed & 127u) == 0u && ((uintptr_t)cy & 127u) == 0u) {
                    q4_hvx_vec_add_f32_v81(y_routed, y_routed, cy, total_f);
                } else
#endif
                {
                    for (uint32_t i = 0u; i < total_f; i++) y_routed[i] += cy[i];
                }
            }
            if (prof) {
                q4_dcache_invalidate(&mb->host_ack_seq, Q4_IPC_CACHELINE);
                prof->ufs_bytes_read += __atomic_load_n(&mb->host_io_bytes, __ATOMIC_ACQUIRE);
            }
            w_start += w_cnt;
        }
    }

    /* 6. Canonical ascending expert_id FP32 sum of y_slots (#133 #3: bit-exact
     * rollback & --nop-perturb-check invariance regardless of DMA/miss order!). */
    if (y_slots) {
        for (uint32_t t = 0u; t < batch_k; t++) {
            uint16_t mask = slot_mask[t];
            float *yr = y_routed + (size_t)t * dim;
            if (!any_cpu_offload_layer) {
                /* y_routed is already zeroed; sum strictly in slot order 0..top_k-1. */
                for (uint32_t s = 0u; s < top_k; s++) {
                    if (!((mask >> s) & 1u)) continue;
                    const float *ys = y_slots + ((size_t)t * top_k + s) * dim;
#ifdef __hexagon__
                    if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                        ((uintptr_t)yr & 127u) == 0u && ((uintptr_t)ys & 127u) == 0u) {
                        q4_hvx_vec_add_f32_v81(yr, yr, ys, dim);
                        continue;
                    }
#endif
                    for (uint32_t d = 0u; d < dim; d++) yr[d] += ys[d];
                }
            } else {
                /* Preserve deterministic DSP slot sum before adding hybrid-CPU cy in yr. */
                float *acc_t = y_out + (size_t)t * dim;
                memset(acc_t, 0, (size_t)dim * sizeof(float));
                for (uint32_t s = 0u; s < top_k; s++) {
                    if (!((mask >> s) & 1u)) continue;
                    const float *ys = y_slots + ((size_t)t * top_k + s) * dim;
#ifdef __hexagon__
                    if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                        ((uintptr_t)acc_t & 127u) == 0u && ((uintptr_t)ys & 127u) == 0u) {
                        q4_hvx_vec_add_f32_v81(acc_t, acc_t, ys, dim);
                        continue;
                    }
#endif
                    for (uint32_t d = 0u; d < dim; d++) acc_t[d] += ys[d];
                }
#ifdef __hexagon__
                if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                    ((uintptr_t)yr & 127u) == 0u && ((uintptr_t)acc_t & 127u) == 0u) {
                    q4_hvx_vec_add_f32_v81(yr, acc_t, yr, dim);
                } else
#endif
                for (uint32_t d = 0u; d < dim; d++) yr[d] = acc_t[d] + yr[d];
            }
        }
    }

    free(fxc.xp);

    /* 7. Combine: y_out = y_shared + y_routed */
    const size_t total_elems = (size_t)batch_k * dim;
    for (size_t i = 0; i < total_elems; i++) {
        y_out[i] = y_shared[i] + y_routed[i];
    }

    q4_dbg_emit(ctx, 0u, layer_id, "moe_routed_out",
                y_routed + (size_t)(batch_k - 1u) * dim, dim * sizeof(float));
    q4_dbg_emit(ctx, 0u, layer_id, "moe_shared_out",
                y_shared + (size_t)(batch_k - 1u) * dim, dim * sizeof(float));
    q4_dbg_emit(ctx, Q4_DBG_POST_MOE, layer_id, "moe_out",
                y_out + (size_t)(batch_k - 1u) * dim, dim * sizeof(float));
    return Q4_OK;
}

/* ============================================================================
 * Wave-13B (Arm 31b): Two-Pass Layer-Major MoE Helpers
 *   1. moe_eval_expert_csr: chunked <= min(64, max_batch_k) fallback/non-FITQ/REF_C
 *      evaluation on flat uint16_t CSR (s_tok = 1..2048, 0 extra malloc, 0 u8 overflow).
 *   2. q4_moe_eval_shared_and_router: Pass A router top-k (w/ Eq. 4 cal) + shared expert.
 *   3. q4_moe_layer_pass_b_csr: Pass B pooled routed MoE over flat uint16_t CSR,
 *      routing EVERY FITQ hit with nt >= 5 through W8A16 Deep-HMX (<=64-tok tiling).
 * ============================================================================ */

static __attribute__((noinline)) void moe_eval_expert_csr(
        q4_engine_ctx_t *ctx, const q4_expert_desc_t *ed, const uint8_t *ebase,
        const float *x_in, uint32_t expert_id, const uint32_t *csr_off,
        const uint16_t *csr_tok_idx, const float *csr_w,
        uint32_t step_flags, float *y_routed) {
    if (!ctx || !ed || !ebase || !x_in || !csr_off || !csr_tok_idx || !csr_w || !y_routed) return;
    /* Invalidate M1 U8 cache before touching ctx->buf_qkvz for non-FITQ fallback experts! */
    if (ctx->buf_fitq_pipe_ws && ctx->buf_fitq_pipe_ws_bytes >= sizeof(moe_fitq_pipe_ws_t)) {
        ((moe_fitq_pipe_ws_t *)ctx->buf_fitq_pipe_ws)->u8c.valid = 0;
    }
    const uint32_t off0 = csr_off[expert_id];
    const uint32_t nt   = csr_off[expert_id + 1u] - off0;
    if (nt == 0u) return;

    const uint32_t dim = Q4_HIDDEN_SIZE;
    uint32_t chunk_cap = (ctx->max_batch_k < 64u) ? ctx->max_batch_k : 64u;
    if (chunk_cap == 0u) chunk_cap = 1u;

    /* Disjoint from ctx->buf_tmp_a (at buf_qkvz + max_batch_k * 12288) and buf_moe_{g,u,y}! */
    float *x_chunk = ctx->buf_qkvz;
    float *y_chunk = ctx->buf_qkvz + (size_t)chunk_cap * dim;
    moe_group_t g_sub;
    memset(&g_sub, 0, sizeof(g_sub));
    g_sub.expert_id  = (uint16_t)expert_id;
    g_sub.cache_slot = Q4_SLOT_INVALID;
    moe_fnt_xcache_t fxc_csr;
    memset(&fxc_csr, 0, sizeof(fxc_csr));
    moe_fnt_xcache_t *fxc_ptr = (ed->layout_mode == Q4_LAYOUT_HVX_FITQ2_32) ? &fxc_csr : NULL;

    for (uint32_t i0 = 0u; i0 < nt; i0 += chunk_cap) {
        const uint32_t ck = ((nt - i0) > chunk_cap) ? chunk_cap : (nt - i0);
        g_sub.n_toks = (uint16_t)ck;
        for (uint32_t j = 0u; j < ck; ++j) {
            const uint32_t tok = (uint32_t)csr_tok_idx[off0 + i0 + j];
            memcpy(x_chunk + (size_t)j * dim, x_in + (size_t)tok * dim, (size_t)dim * sizeof(float));
            g_sub.tok_idx[j]  = (uint8_t)j;
            g_sub.tok_slot[j] = 0u;
            g_sub.tok_w[j]    = 1.0f;
        }
        memset(y_chunk, 0, (size_t)ck * dim * sizeof(float));
        if (fxc_ptr) {
            fxc_ptr->batch_k = ck;
            fxc_ptr->valid   = 0; /* x_chunk holds a fresh chunk of ck tokens each iteration */
        }
        moe_eval_expert(ctx, ed, ebase, x_chunk, &g_sub, step_flags,
                        y_chunk, NULL, NULL, 0u, fxc_ptr);
        for (uint32_t j = 0u; j < ck; ++j) {
            const uint32_t tok = (uint32_t)csr_tok_idx[off0 + i0 + j];
            const float    w   = csr_w[off0 + i0 + j];
            const float   *src = y_chunk + (size_t)j * dim;
            float         *dst = y_routed + (size_t)tok * dim;
#ifdef __hexagon__
            if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                (((uintptr_t)dst | (uintptr_t)src) & 127u) == 0u) {
                q4_hvx_vec_axpy_f32_v81(dst, src, w, dim);
                continue;
            }
#endif
            for (uint32_t d = 0u; d < dim; ++d) dst[d] += w * src[d];
        }
    }
    free(fxc_csr.xp);
}

static __attribute__((noinline)) uint64_t moe_post_miss_wave_csr(
        q4_miss_mailbox_t *mb, uint32_t layer_id, uint32_t s_tok,
        const q4_expert_desc_t *layer_ed, const moe_group_t *groups,
        const uint16_t *miss_list, uint32_t w_start, uint32_t w_cnt,
        uint32_t report_n_hits, const uint32_t *csr_off,
        const uint16_t *csr_tok_idx) {
    for (uint32_t m = 0u; m < w_cnt; ++m) {
        const moe_group_t *grp = &groups[miss_list[w_start + m]];
        const q4_expert_desc_t *ed = &layer_ed[grp->expert_id];
        q4_miss_entry_t *me = &mb->entries[m];
        me->layer_id       = (uint16_t)layer_id;
        me->expert_id      = grp->expert_id;
        uint32_t tmask = 0u;
        const uint32_t off0 = csr_off[grp->expert_id];
        const uint32_t off1 = csr_off[grp->expert_id + 1u];
        for (uint32_t ti = off0; ti < off1; ++ti) {
            uint32_t tok = (uint32_t)csr_tok_idx[ti];
            if (tok < 32u) tmask |= (1u << tok);
        }
        me->token_mask_lo  = tmask;
        me->file_offset    = ed->file_offset;
        me->slot_dsp_vaddr = 0ULL;
        me->total_bytes    = ed->total_bytes;
        me->assigned_slot  = Q4_SLOT_INVALID;
    }
    for (uint32_t w = 0u; w < Q4_MISS_BITMAP_WORDS; ++w) {
        __atomic_store_n(&mb->host_ready_bitmap[w],   0ULL, __ATOMIC_RELAXED);
        __atomic_store_n(&mb->host_offload_bitmap[w], 0ULL, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&mb->host_err_count, 0u, __ATOMIC_RELAXED);
    q4_dcache_flush_inv(&mb->entries[0], (size_t)w_cnt * sizeof(q4_miss_entry_t));
    q4_dcache_flush_inv(&mb->host_ack_seq, Q4_IPC_CACHELINE);

    mb->layer_id  = layer_id;
    mb->n_misses  = w_cnt;
    mb->n_hits    = report_n_hits;
    mb->batch_k   = s_tok;
    mb->req_flags = (layer_id == Q4_MTP_LAYER_ID) ? Q4_MB_FLAG_MTP_LAYER : 0u;
    uint64_t req_seq = mb->dsp_req_seq + 1ULL;
    q4_dcache_clean(&mb->dsp_req_seq, Q4_IPC_CACHELINE);
    __atomic_store_n(&mb->dsp_req_seq, req_seq, __ATOMIC_RELEASE);
    q4_dcache_clean(&mb->dsp_req_seq, Q4_IPC_CACHELINE);
    return req_seq;
}

/* Grand Finale v1.0.0 (#746 Part A): Route ready FITQ32 CSR miss batches in Two-Pass Pass B
 * through moe_run_fitq_hit_pipe_ex (W8A16 Deep-HMX for nt>=5 + 8T/6T HVX k4 for nt<=4)! */
static __attribute__((noinline)) int moe_exec_ready_misses_csr(
        q4_engine_ctx_t *ctx, uint32_t s_tok, const float *x_moe,
        const q4_expert_desc_t *layer_ed, moe_group_t *groups,
        const uint16_t *miss_list, uint32_t w_start,
        const uint16_t *rdy_mi, uint32_t n_rdy,
        q4_miss_mailbox_t *mb, q4_exp_slot_t *slots, uint32_t max_slots,
        uint32_t *unpin_slots, uint32_t *io_n_unpin,
        const uint32_t *csr_off, const uint16_t *csr_tok_idx,
        const float *csr_w, uint32_t step_flags, float *y_routed,
        q4_vtcm_arena_t *vtcm, q4_dma_ctx_t *dma,
        int can_udma_hw, int can_udma, q4_prof_t *prof) {
    uint16_t fitq_g[Q4_MAX_MISSES_PER_LAYER];
    uint16_t other_r[Q4_MAX_MISSES_PER_LAYER];
    uint32_t n_fitq = 0u, n_other = 0u;
    const uint32_t inter_exp = ctx->rm_hdr ? ctx->rm_hdr->expert_inter_size : Q4_EXPERT_INTER;
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
#ifdef __hexagon__
    const uint32_t pipe_nw = q4_session_n_workers(ctx->sess);
    const int can_fitq_pipe = (!use_ref && can_udma_hw && (pipe_nw == 8u || pipe_nw == 6u) &&
                               inter_exp == 512u && !ctx->host_exp_fn);
#else
    (void)vtcm; (void)dma; (void)can_udma_hw; (void)can_udma;
    const int can_fitq_pipe = (!use_ref && inter_exp == 512u && !ctx->host_exp_fn);
#endif

    for (uint32_t ri = 0u; ri < n_rdy; ++ri) {
        const uint32_t mi = rdy_mi[ri];
        const q4_miss_entry_t *me = &mb->entries[mi];
        const uint16_t gidx = miss_list[w_start + mi];
        moe_group_t *gm = &groups[gidx];
        const q4_expert_desc_t *edm = &layer_ed[gm->expert_id];
        if (slots && me->assigned_slot < max_slots && *io_n_unpin < Q4_NUM_EXPERTS) {
            unpin_slots[(*io_n_unpin)++] = me->assigned_slot;
        }
        const uint64_t mva = me->slot_dsp_vaddr;
        if (mva == 0ULL) {
            for (uint32_t rj = ri + 1u; rj < n_rdy; ++rj) {
                const q4_miss_entry_t *mej = &mb->entries[rdy_mi[rj]];
                if (slots && mej->assigned_slot < max_slots && *io_n_unpin < Q4_NUM_EXPERTS) {
                    unpin_slots[(*io_n_unpin)++] = mej->assigned_slot;
                }
            }
            return Q4_ERR_MISS_IO_FAIL;
        }
        gm->ddr_va  = mva;
#ifdef __hexagon__
        gm->ddr_ptr = q4_va_is_ext40(mva) ? NULL : (const uint8_t *)(uintptr_t)mva;
#else
        gm->ddr_ptr = (const uint8_t *)(uintptr_t)mva;
#endif
        int is_fitq = (can_fitq_pipe &&
                       edm->layout_mode == Q4_LAYOUT_HVX_FITQ32 &&
                       edm->gate_off < edm->total_bytes &&
                       edm->up_off   < edm->total_bytes &&
                       edm->down_off < edm->total_bytes);
#ifdef __hexagon__
        if (is_fitq && edm->total_bytes > vtcm->moe.expert_buf_bytes) is_fitq = 0;
#else
        if (is_fitq && gm->ddr_ptr == NULL) is_fitq = 0;
#endif
        if (is_fitq) {
            fitq_g[n_fitq++] = gidx;
        } else {
            other_r[n_other++] = (uint16_t)ri;
        }
    }

    if (n_fitq > 0u) {
#ifdef __hexagon__
        ctx->dma_busy_moe = 1;
        int prc = moe_run_fitq_hit_pipe_ex(ctx, vtcm, dma, 1, layer_ed, groups,
                                           fitq_g, n_fitq, x_moe, s_tok, 0u,
                                           step_flags, y_routed, NULL, NULL,
                                           NULL, prof, 1, csr_off, csr_tok_idx, csr_w);
        ctx->dma_busy_moe = 0;
#else
        int prc = moe_run_fitq_hit_pipe_ex(ctx, NULL, NULL, 0, layer_ed, groups,
                                           fitq_g, n_fitq, x_moe, s_tok, 0u,
                                           step_flags, y_routed, NULL, NULL,
                                           NULL, prof, 1, csr_off, csr_tok_idx, csr_w);
#endif
        if (prc != Q4_OK) return prc;
    }

    if (n_other > 0u) {
#ifdef __hexagon__
        int cur_in_vtcm = 0;
        if (can_udma_hw) {
            ctx->dma_busy_moe = 1;
            const moe_group_t *gm0 = &groups[miss_list[w_start + rdy_mi[other_r[0]]]];
            const q4_expert_desc_t *edm0 = &layer_ed[gm0->expert_id];
            if ((can_udma || q4_va_is_ext40(gm0->ddr_va)) &&
                edm0->total_bytes <= vtcm->moe.expert_buf_bytes) {
                if (q4_dma_copy_async_1d_va64(dma, 0u, vtcm->moe.expert_buf[0],
                                              gm0->ddr_va, edm0->total_bytes, 1) == Q4_OK) {
                    cur_in_vtcm = 1;
                }
            }
        }
#endif
        for (uint32_t oi = 0u; oi < n_other; ++oi) {
            const uint32_t mi = rdy_mi[other_r[oi]];
            const moe_group_t *gm = &groups[miss_list[w_start + mi]];
            const q4_expert_desc_t *edm = &layer_ed[gm->expert_id];
            const uint64_t mva = gm->ddr_va;
#ifdef __hexagon__
            const uint32_t cur_buf = oi & 1u;
            const uint32_t nxt_buf = cur_buf ^ 1u;
            if (!cur_in_vtcm && q4_va_is_ext40(mva)) {
                if (can_udma_hw) (void)q4_dma_wait_all(dma);
                ctx->dma_busy_moe = 0;
                return Q4_ERR_MISS_IO_FAIL;
            }
            int nxt_in_vtcm = 0;
            if (can_udma_hw && oi + 1u < n_other) {
                const moe_group_t *gmn = &groups[miss_list[w_start + rdy_mi[other_r[oi + 1u]]]];
                const q4_expert_desc_t *edmn = &layer_ed[gmn->expert_id];
                if ((can_udma || q4_va_is_ext40(gmn->ddr_va)) &&
                    edmn->total_bytes <= vtcm->moe.expert_buf_bytes) {
                    int lrc = cur_in_vtcm
                        ? q4_dma_link_1d_va64(dma, cur_buf, nxt_buf, vtcm->moe.expert_buf[nxt_buf],
                                              gmn->ddr_va, edmn->total_bytes, 1)
                        : q4_dma_copy_async_1d_va64(dma, nxt_buf, vtcm->moe.expert_buf[nxt_buf],
                                                    gmn->ddr_va, edmn->total_bytes, 1);
                    if (lrc == Q4_OK) {
                        nxt_in_vtcm = 1;
                    }
                }
            }
            if (cur_in_vtcm) {
                uint64_t dw0 = q4_read_pcycles();
                (void)q4_dma_wait_slot(dma, cur_buf);
                if (prof) prof->dma_wait_pcycles += q4_read_pcycles() - dw0;
            }
            const uint8_t *ebase = cur_in_vtcm
                                 ? vtcm->moe.expert_buf[cur_buf]
                                 : (const uint8_t *)(uintptr_t)mva;
            if (!cur_in_vtcm) q4_dcache_invalidate(ebase, edm->total_bytes);
            moe_eval_expert_csr(ctx, edm, ebase, x_moe, gm->expert_id,
                                csr_off, csr_tok_idx, csr_w, step_flags, y_routed);
            cur_in_vtcm = nxt_in_vtcm;
#else
            moe_eval_expert_csr(ctx, edm, (const uint8_t *)(uintptr_t)mva, x_moe, gm->expert_id,
                                csr_off, csr_tok_idx, csr_w, step_flags, y_routed);
#endif
            if (prof) prof->ddr_bytes_read += edm->total_bytes;
        }
#ifdef __hexagon__
        if (can_udma_hw) (void)q4_dma_wait_all(dma);
        ctx->dma_busy_moe = 0;
#endif
    }
    return Q4_OK;
}

static __attribute__((noinline)) int moe_pass_b_drain_misses(
        q4_engine_ctx_t *ctx, uint32_t layer_id, uint32_t s_tok,
        const float *x_moe, const q4_expert_desc_t *layer_ed,
        moe_group_t *groups, const uint16_t *miss_list,
        uint32_t n_misses, uint32_t w0_cnt, uint32_t base_wave_cap,
        uint64_t req_seq, q4_miss_mailbox_t *mb,
        q4_exp_slot_t *slots, uint32_t max_slots,
        uint32_t *unpin_slots, uint32_t *io_n_unpin,
        const uint32_t *csr_off, const uint16_t *csr_tok_idx,
        const float *csr_w, uint32_t step_flags, float *y_routed,
        q4_prof_t *prof) {
    const uint64_t wd_limit = q4_session_watchdog_limit(ctx->sess);
#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
    const int can_udma_hw = (vtcm && dma && dma->udma_enabled &&
                             vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1]);
    const int can_udma    = can_udma_hw && !(step_flags & Q4_STEP_FLAG_REF_C_KERNELS);
#endif
    uint32_t w_start = 0u;
    uint32_t w_cnt   = w0_cnt;

    while (w_start < n_misses) {
        if (w_start > 0u) {
            uint32_t rem_all = n_misses - w_start;
            w_cnt = (rem_all < base_wave_cap) ? rem_all : base_wave_cap;
            req_seq = moe_post_miss_wave_csr(mb, layer_id, s_tok, layer_ed, groups,
                                             miss_list, w_start, w_cnt, 0u,
                                             csr_off, csr_tok_idx);
        }

        uint64_t done_mask[Q4_MISS_BITMAP_WORDS] = {0, 0, 0, 0};
        uint32_t remaining = w_cnt;
        uint32_t spins = 0u;
        uint64_t wd_start = q4_read_pcycles();
        uint64_t drain_t0 = wd_start;
        uint64_t drain_work_pcycles = 0ULL;

        while (remaining > 0u) {
            q4_dcache_invalidate(&mb->host_ack_seq, Q4_IPC_CACHELINE);
            int found = 0;
            uint16_t rdy_mi[Q4_MAX_MISSES_PER_LAYER];
            uint32_t n_rdy = 0u;
            for (uint32_t w = 0u; w < Q4_MISS_BITMAP_WORDS; ++w) {
                uint64_t rdy   = __atomic_load_n(&mb->host_ready_bitmap[w], __ATOMIC_ACQUIRE);
                uint64_t avail = rdy & ~done_mask[w];
                while (avail != 0ULL) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(avail);
                    uint32_t mi  = (w << 6) | bit;
                    avail        &= (avail - 1ULL);
                    done_mask[w] |= (1ULL << bit);
                    if (mi >= w_cnt) continue;
                    found = 1;
                    remaining--;
                    q4_dcache_invalidate(&mb->entries[mi], sizeof(q4_miss_entry_t));
                    rdy_mi[n_rdy++] = (uint16_t)mi;
                }
            }
            if (n_rdy > 0u) {
                uint64_t mc0 = q4_read_pcycles();
                int mrc = moe_exec_ready_misses_csr(
                    ctx, s_tok, x_moe, layer_ed, groups, miss_list, w_start, rdy_mi, n_rdy,
                    mb, slots, max_slots, unpin_slots, io_n_unpin,
                    csr_off, csr_tok_idx, csr_w, step_flags, y_routed,
#ifdef __hexagon__
                    vtcm, dma, can_udma_hw, can_udma,
#else
                    NULL, NULL, 0, 0,
#endif
                    prof);
                if (mrc != Q4_OK) {
                    moe_flush_unpins(slots, max_slots, unpin_slots, io_n_unpin);
                    return mrc;
                }
                uint64_t mc_dt = q4_read_pcycles() - mc0;
                drain_work_pcycles += mc_dt;
                if (prof) prof->moe_routed_miss_pcycles += mc_dt;
                wd_start = q4_read_pcycles();
                spins = 0u;
            }
            if (found) continue;

            if (__atomic_load_n(&mb->host_err_count, __ATOMIC_ACQUIRE) > 0u) {
                moe_flush_unpins(slots, max_slots, unpin_slots, io_n_unpin);
                return Q4_ERR_MISS_IO_FAIL;
            }
            if (q4_session_abort_requested(ctx->sess)) {
                moe_flush_unpins(slots, max_slots, unpin_slots, io_n_unpin);
                return Q4_ERR_WATCHDOG;
            }
            if (slots && *io_n_unpin > 0u && spins == 64u) {
                moe_flush_unpins(slots, max_slots, unpin_slots, io_n_unpin);
            }
            if ((++spins & 0xFFFu) == 0u) {
                uint64_t now = q4_read_pcycles();
                if (now > wd_start && (now - wd_start) > wd_limit) {
                    if (prof) prof->moe_miss_wait_pcycles += (now - wd_start);
                    moe_flush_unpins(slots, max_slots, unpin_slots, io_n_unpin);
                    return Q4_ERR_WATCHDOG;
                }
            }
#ifdef __hexagon__
            __asm__ volatile("pause(#32)" ::: "memory");
#endif
        }

        /* ALWAYS synchronize host_ack_seq == req_seq before reusing miss_mb on next wave/layer. */
        {
            uint32_t asp = 0u;
            uint64_t aw0 = q4_read_pcycles();
            q4_dcache_invalidate(&mb->host_ack_seq, Q4_IPC_CACHELINE);
            while (__atomic_load_n(&mb->host_ack_seq, __ATOMIC_ACQUIRE) != req_seq) {
                if (q4_session_abort_requested(ctx->sess)) {
                    moe_flush_unpins(slots, max_slots, unpin_slots, io_n_unpin);
                    return Q4_ERR_WATCHDOG;
                }
                if ((++asp & 0xFFFu) == 0u) {
                    uint64_t now = q4_read_pcycles();
                    if (now > aw0 && (now - aw0) > wd_limit) {
                        if (prof) prof->moe_miss_wait_pcycles += (now - aw0);
                        moe_flush_unpins(slots, max_slots, unpin_slots, io_n_unpin);
                        return Q4_ERR_WATCHDOG;
                    }
                }
#ifdef __hexagon__
                __asm__ volatile("pause(#16)" ::: "memory");
#endif
                q4_dcache_invalidate(&mb->host_ack_seq, Q4_IPC_CACHELINE);
            }
            if (slots && *io_n_unpin > 0u) {
                moe_flush_unpins(slots, max_slots, unpin_slots, io_n_unpin);
            }
        }
        if (prof) {
            uint64_t drain_tot = q4_read_pcycles() - drain_t0;
            if (drain_tot > drain_work_pcycles) {
                prof->moe_miss_wait_pcycles += (drain_tot - drain_work_pcycles);
            }
            q4_dcache_invalidate(&mb->host_ack_seq, Q4_IPC_CACHELINE);
            prof->ufs_bytes_read += __atomic_load_n(&mb->host_io_bytes, __ATOMIC_ACQUIRE);
        }
        w_start += w_cnt;
    }
    return Q4_OK;
}

typedef struct {
    q4_engine_ctx_t *ctx;
    const float     *r_logits;
    uint16_t        *router_idx_out;
    float           *router_w_out;
    uint32_t         batch_k;
    uint32_t         n_exp;
    uint32_t         top_k;
    uint32_t         k_train;
    uint32_t         k_sel;
    int              use_eq4_cal;
    float            r_scale;
    int              use_ref;
} moe_router_topk_job_t;

static inline void moe_router_softmax_topk_row(const float *rl, float *probs,
                                               uint32_t n_exp, uint32_t top_k,
                                               uint32_t k_train, uint32_t k_sel,
                                               int use_eq4_cal, float r_scale,
                                               int use_ref,
                                               uint16_t *idx_dst, float *w_dst) {
#ifdef __hexagon__
    if (!use_ref && n_exp == 256u && k_sel <= Q4_MOE_MAX_TOP_K) {
        q4_moe_router_topk_from_logits_256_hvx(rl, top_k, k_train, k_sel,
                                               use_eq4_cal, r_scale, idx_dst, w_dst);
        return;
    }
    if (!use_ref && (n_exp & 31u) == 0u && n_exp >= 32u) {
        q4_hvx_softmax_f32_v81(rl, probs, n_exp);
    } else
#else
    (void)use_ref;
#endif
    {
        float rmax = -FLT_MAX;
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const float v = isfinite(rl[e]) ? rl[e] : -FLT_MAX;
            probs[e] = v;
            if (v > rmax) rmax = v;
        }
        float psum = 0.0f;
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const float pe = (probs[e] == -FLT_MAX) ? 0.0f : expf(probs[e] - rmax);
            probs[e] = pe;
            psum += pe;
        }
        const float inv_z = (psum > 0.0f) ? (1.0f / psum) : 0.0f;
        for (uint32_t e = 0u; e < n_exp; ++e) probs[e] *= inv_z;
    }
    q4_moe_router_topk_from_probs(probs, n_exp, top_k, k_train, k_sel,
                                  use_eq4_cal, r_scale, idx_dst, w_dst);
}

static void moe_router_topk_worker(void *arg, uint32_t wid, uint32_t nw) {
    const moe_router_topk_job_t *j = (const moe_router_topk_job_t *)arg;
    float *probs = j->ctx->worker_dq + (size_t)wid * 12288u;
    for (uint32_t t = wid; t < j->batch_k; t += nw) {
        moe_router_softmax_topk_row(j->r_logits + (size_t)t * j->n_exp, probs,
                                    j->n_exp, j->top_k, j->k_train, j->k_sel,
                                    j->use_eq4_cal, j->r_scale, j->use_ref,
                                    j->router_idx_out + (size_t)t * j->top_k,
                                    j->router_w_out   + (size_t)t * j->top_k);
    }
}

static int moe_eval_router_chunk(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                 const float *x_in, uint32_t batch_k,
                                 uint32_t step_flags, int preload_shared_gate,
                                 uint16_t *router_idx_out, float *router_w_out,
                                 q4_prof_t *prof) {
    if (!ctx || !ctx->state || !x_in || !router_idx_out || !router_w_out) {
        return Q4_ERR_INVALID_ARG;
    }
    if (layer_id >= Q4_MAX_LAYERS_TOTAL || batch_k == 0u || batch_k > ctx->max_batch_k) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t dim       = Q4_HIDDEN_SIZE;
    const uint32_t n_exp     = ctx->rm_hdr ? ctx->rm_hdr->n_experts      : Q4_NUM_EXPERTS;
    const uint32_t hdr_top_k = (ctx->rm_hdr && ctx->rm_hdr->n_experts_used > 0u)
                             ? ctx->rm_hdr->n_experts_used : Q4_TOP_K_EXPERTS;
    const uint32_t k_train   = ctx->moe_k_train_override
                             ? (uint32_t)ctx->moe_k_train_override : hdr_top_k;
    const uint32_t top_k     = ctx->moe_top_k_override
                             ? (uint32_t)ctx->moe_top_k_override : hdr_top_k;
    const uint32_t moe_cal   = (uint32_t)ctx->moe_norm_cal;
    if (n_exp == 0u || n_exp > Q4_NUM_EXPERTS ||
        top_k == 0u || top_k > Q4_MOE_MAX_TOP_K || top_k > n_exp ||
        k_train == 0u || k_train > Q4_MOE_MAX_TOP_K || k_train > n_exp ||
        moe_cal > Q4_MOE_CAL_TOKEN_ALPHA) {
        return Q4_ERR_INVALID_ARG;
    }
    const int      use_eq4_cal = (moe_cal == Q4_MOE_CAL_TOKEN_ALPHA && top_k != k_train) ? 1 : 0;
    const uint32_t k_sel       = (use_eq4_cal && k_train > top_k) ? k_train : top_k;
    const float    r_scale     = (ctx->rm_hdr && ctx->rm_hdr->router_scale > 0.0f)
                               ? ctx->rm_hdr->router_scale : 1.0f;
    const q4_tensor_view_t *w_router = &ctx->layer_t[layer_id][Q4_TID_FFN_GATE_INP];
    if (!w_router->data) return Q4_ERR_NOT_INIT;

    uint64_t c0 = q4_read_pcycles();
    float *r_logits = ctx->buf_qkvz;
    const size_t rl_used = ((size_t)batch_k * n_exp + 31u) & ~(size_t)31u;
    float *probs = r_logits + rl_used;
    q4_linear_f32(ctx, w_router, x_in, batch_k, 0u, n_exp, step_flags, r_logits, n_exp);

#ifdef __hexagon__
    if (preload_shared_gate && !(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
        !ctx->dma_busy_moe && batch_k < 16u) {
        const q4_tensor_view_t *wg_sh = &ctx->layer_t[layer_id][Q4_TID_FFN_GATE_SHEXP];
        const uint32_t sh_inter = ctx->rm_hdr ? ctx->rm_hdr->shared_inter_size : Q4_SHARED_INTER;
        q4_vtcm_arena_t *vtcm_p = q4_session_vtcm(ctx->sess);
        q4_dma_ctx_t    *dma_p  = q4_session_dma(ctx->sess);
        if (wg_sh->data && wg_sh->layout_mode == Q4_LAYOUT_HVX_TILE32 &&
            wg_sh->k_cols == dim && ((uintptr_t)wg_sh->data & 127u) == 0u &&
            vtcm_p && dma_p && dma_p->udma_enabled && vtcm_p->moe.expert_buf[0]) {
            const size_t gb = ((sh_inter + 31u) >> 5) * q4_tile32_bytes(wg_sh->qtype, dim);
            if (gb >= 512u * 1024u && gb <= (size_t)vtcm_p->moe.expert_buf_bytes) {
                q4_vtcm_preload_drain(ctx);
                if (q4_dma_copy_async_1d(dma_p, 0u, vtcm_p->moe.expert_buf[0],
                                         wg_sh->data, (uint32_t)gb, 1) == Q4_OK) {
                    ctx->vtcm_preload.src_ptr   = wg_sh->data;
                    ctx->vtcm_preload.src_va64  = 0ULL;
                    ctx->vtcm_preload.vslot_idx = 0u;
                    ctx->vtcm_preload.bytes     = (uint32_t)gb;
                    ctx->vtcm_preload.inflight  = 1u;
                }
            }
        }
    }
#else
    (void)dim;
    (void)preload_shared_gate;
#endif

    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    if (batch_k >= 8u && ctx->worker_dq && q4_session_n_workers(ctx->sess) > 1u) {
        moe_router_topk_job_t rj;
        rj.ctx            = ctx;
        rj.r_logits       = r_logits;
        rj.router_idx_out = router_idx_out;
        rj.router_w_out   = router_w_out;
        rj.batch_k        = batch_k;
        rj.n_exp          = n_exp;
        rj.top_k          = top_k;
        rj.k_train        = k_train;
        rj.k_sel          = k_sel;
        rj.use_eq4_cal    = use_eq4_cal;
        rj.r_scale        = r_scale;
        rj.use_ref        = use_ref;
        q4_pool_dispatch(ctx->sess, moe_router_topk_worker, &rj);
    } else {
        for (uint32_t t = 0u; t < batch_k; ++t) {
            moe_router_softmax_topk_row(r_logits + (size_t)t * n_exp, probs,
                                        n_exp, top_k, k_train, k_sel,
                                        use_eq4_cal, r_scale, use_ref,
                                        router_idx_out + (size_t)t * top_k,
                                        router_w_out   + (size_t)t * top_k);
        }
    }
    if (prof) prof->moe_router_pcycles += q4_read_pcycles() - c0;
    return Q4_OK;
}

int q4_moe_eval_shared_and_router(q4_engine_ctx_t *ctx, uint32_t layer_id,
                                  const float *x_in, uint32_t batch_k,
                                  uint32_t step_flags, float *y_shared_out,
                                  uint16_t *router_idx_out, float *router_w_out,
                                  q4_prof_t *prof) {
    if (!y_shared_out) return Q4_ERR_INVALID_ARG;
    int rc = moe_eval_router_chunk(ctx, layer_id, x_in, batch_k, step_flags, 1,
                                   router_idx_out, router_w_out, prof);
    if (rc != Q4_OK) return rc;

    uint64_t c0 = q4_read_pcycles();
    moe_eval_shared_expert(ctx, layer_id, x_in, batch_k, step_flags, y_shared_out);
    if (prof) prof->moe_shared_pcycles += q4_read_pcycles() - c0;
    return Q4_OK;
}

int q4_moe_eval_router_only(q4_engine_ctx_t *ctx, uint32_t layer_id,
                            const float *x_in, uint32_t s_tok,
                            uint32_t step_flags,
                            uint16_t *router_idx_out, float *router_w_out,
                            q4_prof_t *prof) {
    if (!ctx || !ctx->state || !x_in || !router_idx_out || !router_w_out ||
        layer_id >= Q4_MAX_LAYERS_TOTAL || s_tok == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t n_exp     = ctx->rm_hdr ? ctx->rm_hdr->n_experts : Q4_NUM_EXPERTS;
    const uint32_t hdr_top_k = (ctx->rm_hdr && ctx->rm_hdr->n_experts_used > 0u)
                             ? ctx->rm_hdr->n_experts_used : Q4_TOP_K_EXPERTS;
    const uint32_t top_k     = ctx->moe_top_k_override
                             ? (uint32_t)ctx->moe_top_k_override : hdr_top_k;
    const uint32_t k_train   = ctx->moe_k_train_override
                             ? (uint32_t)ctx->moe_k_train_override : hdr_top_k;
    const uint32_t moe_cal   = (uint32_t)ctx->moe_norm_cal;
    if (n_exp == 0u || n_exp > Q4_NUM_EXPERTS ||
        top_k == 0u || top_k > Q4_MOE_MAX_TOP_K || top_k > n_exp ||
        k_train == 0u || k_train > Q4_MOE_MAX_TOP_K || k_train > n_exp ||
        moe_cal > Q4_MOE_CAL_TOKEN_ALPHA) {
        return Q4_ERR_INVALID_ARG;
    }
    const int      use_eq4_cal = (moe_cal == Q4_MOE_CAL_TOKEN_ALPHA && top_k != k_train) ? 1 : 0;
    const uint32_t k_sel       = (use_eq4_cal && k_train > top_k) ? k_train : top_k;
    const float    r_scale     = (ctx->rm_hdr && ctx->rm_hdr->router_scale > 0.0f)
                               ? ctx->rm_hdr->router_scale : 1.0f;
    const q4_tensor_view_t *w_router = &ctx->layer_t[layer_id][Q4_TID_FFN_GATE_INP];
    if (!w_router->data) return Q4_ERR_NOT_INIT;

    /* Wave 3A (R1 + R2): 1x VTCM-resident WS P12_BF16/BF16 HMX + fused 8T L1D softmax & Top-K! */
    if (s_tok > 64u && s_tok <= Q4_TWO_PASS_MAX_STOK && w_router->n_rows == n_exp) {
        uint64_t c0 = q4_read_pcycles();
        if (q4_moe_router_ws_p12_hmx(ctx, w_router, x_in, s_tok, top_k, k_train, k_sel,
                                     use_eq4_cal, r_scale, step_flags,
                                     router_idx_out, router_w_out)) {
            if (prof) prof->moe_router_pcycles += q4_read_pcycles() - c0;
            return Q4_OK;
        }
    }

    const uint32_t max_ck = (ctx->max_batch_k > 0u && ctx->max_batch_k <= Q4_MAX_BATCH_K)
                          ? ctx->max_batch_k : Q4_MAX_BATCH_K;
    for (uint32_t off = 0u; off < s_tok; off += max_ck) {
        const uint32_t st = (s_tok - off > max_ck) ? max_ck : (s_tok - off);
        int rc = moe_eval_router_chunk(ctx, layer_id,
                                       x_in + (size_t)off * Q4_HIDDEN_SIZE, st,
                                       step_flags, 0,
                                       router_idx_out + (size_t)off * top_k,
                                       router_w_out   + (size_t)off * top_k,
                                       prof);
        if (rc != Q4_OK) return rc;
    }
    return Q4_OK;
}

int q4_moe_eval_shared_ws(q4_engine_ctx_t *ctx, uint32_t layer_id,
                          const float *x_in, uint32_t s_tok,
                          uint32_t step_flags, float *scratch_3072_per_tok,
                          float *y_shared_out, q4_prof_t *prof) {
    if (!ctx || !ctx->state || !x_in || !y_shared_out ||
        layer_id >= Q4_MAX_LAYERS_TOTAL || s_tok == 0u) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t dim    = Q4_HIDDEN_SIZE;
    const uint32_t inter  = ctx->rm_hdr ? ctx->rm_hdr->shared_inter_size : Q4_SHARED_INTER;
    const uint32_t max_ck = (ctx->max_batch_k > 0u && ctx->max_batch_k <= Q4_MAX_BATCH_K)
                          ? ctx->max_batch_k : Q4_MAX_BATCH_K;
    uint64_t c0 = q4_read_pcycles();

    if (s_tok <= max_ck || !scratch_3072_per_tok || inter > 512u) {
        for (uint32_t off = 0u; off < s_tok; off += max_ck) {
            const uint32_t st = (s_tok - off > max_ck) ? max_ck : (s_tok - off);
            moe_eval_shared_expert(ctx, layer_id, x_in + (size_t)off * dim, st,
                                   step_flags, y_shared_out + (size_t)off * dim);
        }
        if (prof) prof->moe_shared_pcycles += q4_read_pcycles() - c0;
        return Q4_OK;
    }

    const q4_tensor_view_t *w_sg   = &ctx->layer_t[layer_id][Q4_TID_FFN_GATE_INP_SHEXP];
    const q4_tensor_view_t *w_gate = &ctx->layer_t[layer_id][Q4_TID_FFN_GATE_SHEXP];
    const q4_tensor_view_t *w_up   = &ctx->layer_t[layer_id][Q4_TID_FFN_UP_SHEXP];
    const q4_tensor_view_t *w_down = &ctx->layer_t[layer_id][Q4_TID_FFN_DOWN_SHEXP];
    if (!w_gate->data || !w_up->data || !w_down->data) {
        memset(y_shared_out, 0, (size_t)s_tok * dim * sizeof(float));
        if (prof) prof->moe_shared_pcycles += q4_read_pcycles() - c0;
        return Q4_OK;
    }

    /* Wave 3A (S2): Fused Dual-VTCM W8A8 (54.8 TOPS) Shared Expert (all 3 mats resident 1x,
     * L2-hot g_slab/u_slab, folded w_sg scale into w_down -> eliminates 2.52 GB DDR!). */
    if (dim == 2048u && inter == 512u &&
        q4_moe_eval_shared_ws_fused_w8a8(ctx, w_sg, w_gate, w_up, w_down,
                                         x_in, s_tok, step_flags, y_shared_out)) {
        if (prof) prof->moe_shared_pcycles += q4_read_pcycles() - c0;
        return Q4_OK;
    }

    /* Zero-extra-heap scratch carved from dead o_gated [s_tok, 4096]:
     * g_buf = [0 .. s_tok*512), u_buf = [s_tok*512 .. s_tok*1024). */
    float *g_buf = scratch_3072_per_tok;
    float *u_buf = scratch_3072_per_tok + (size_t)s_tok * inter;
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;

    q4_linear_pair_ws_f32(ctx, w_gate, inter, g_buf, inter,
                          w_up, inter, u_buf, inter, x_in, s_tok, step_flags);

    const int hvx_sm_ok = (!use_ref && (inter & 31u) == 0u &&
                           ((uintptr_t)g_buf & 127u) == 0u &&
                           ((uintptr_t)u_buf & 127u) == 0u) ? 1 : 0;
    if (q4_session_n_workers(ctx->sess) > 1u) {
        moe_sh_silu_mul_job_t smj = { g_buf, u_buf, s_tok, inter, hvx_sm_ok };
        q4_pool_dispatch(ctx->sess, moe_sh_silu_mul_worker, &smj);
    } else {
        const uint32_t n_act = s_tok * inter;
#ifdef __hexagon__
        if (hvx_sm_ok) {
            q4_hvx_silu_mul_f32_v81(g_buf, u_buf, n_act);
        } else
#endif
        for (uint32_t i = 0u; i < n_act; ++i) g_buf[i] = moe_silu(g_buf[i]) * u_buf[i];
    }

    q4_linear_ws_f32(ctx, w_down, g_buf, s_tok, 0u, dim, step_flags, y_shared_out, dim);

    if (w_sg->data) {
#ifdef __hexagon__
        if (!use_ref && w_sg->fwht_block_size == 0u && w_sg->scale_exp_bias == 0 &&
            (dim & 31u) == 0u &&
            ((uintptr_t)w_sg->data & 127u) == 0u && ((uintptr_t)x_in & 127u) == 0u &&
            (w_sg->qtype == Q4_QT_F16 || w_sg->qtype == Q4_QT_BF16)) {
            moe_sh_gate_job_t gj;
            gj.w_ptr   = w_sg->data;
            gj.x_in    = x_in;
            gj.y_sh    = y_shared_out;
            gj.batch_k = s_tok;
            gj.dim     = dim;
            gj.mode    = (w_sg->qtype == Q4_QT_F16) ? 1u : 2u;
            gj.use_hvx = 1u;
            if (q4_session_n_workers(ctx->sess) > 1u) {
                q4_pool_dispatch(ctx->sess, moe_sh_gate_worker, &gj);
            } else {
                moe_sh_gate_worker(&gj, 0u, 1u);
            }
            if (prof) prof->moe_shared_pcycles += q4_read_pcycles() - c0;
            return Q4_OK;
        }
#endif
        const float *sgw = (w_sg->qtype == Q4_QT_F32) ? (const float *)w_sg->data : NULL;
        float *sgw_tmp = NULL;
        if (!sgw) {
            sgw_tmp = (float *)moe_alloc_aligned_128((size_t)dim * sizeof(float));
            if (sgw_tmp) {
                q4_tensor_load_f32(w_sg, sgw_tmp, dim);
                sgw = sgw_tmp;
            }
        }
        if (sgw) {
            moe_sh_gate_job_t gj;
            gj.w_ptr   = sgw;
            gj.x_in    = x_in;
            gj.y_sh    = y_shared_out;
            gj.batch_k = s_tok;
            gj.dim     = dim;
            gj.mode    = 0u;
            gj.use_hvx = (!use_ref && (dim & 31u) == 0u) ? 1u : 0u;
            if (q4_session_n_workers(ctx->sess) > 1u) {
                q4_pool_dispatch(ctx->sess, moe_sh_gate_worker, &gj);
            } else {
                moe_sh_gate_worker(&gj, 0u, 1u);
            }
        }
        free(sgw_tmp);
    }

    if (prof) prof->moe_shared_pcycles += q4_read_pcycles() - c0;
    return Q4_OK;
}

typedef struct {
    float       *dst;
    const float *src;
    uint32_t     s_tok;
    uint32_t     dim;
    int          use_hvx;
} moe_y_seed_copy_job_t;

static void moe_y_seed_copy_worker(void *arg, uint32_t wid, uint32_t nw) {
    const moe_y_seed_copy_job_t *j = (const moe_y_seed_copy_job_t *)arg;
    const uint32_t tpw = (j->s_tok + nw - 1u) / nw;
    const uint32_t t0  = wid * tpw;
    if (t0 >= j->s_tok) return;
    const uint32_t t1  = (t0 + tpw < j->s_tok) ? (t0 + tpw) : j->s_tok;
    const size_t   off = (size_t)t0 * j->dim;
    const size_t   cnt = (size_t)(t1 - t0) * j->dim;
#ifdef __hexagon__
    if (j->use_hvx) {
        q4_hvx_memcpy_128b_v81(j->dst + off, j->src + off, (uint32_t)(cnt >> 5));
        return;
    }
#endif
    memcpy(j->dst + off, j->src + off, cnt * sizeof(float));
}

int q4_moe_layer_pass_b_csr_ex(q4_engine_ctx_t *ctx, uint32_t layer_id,
                               const float *x_moe, uint32_t s_tok,
                               const uint32_t *csr_off, const uint16_t *csr_tok_idx,
                               const float *csr_w, uint32_t step_flags,
                               const float *y_seed, float *y_routed, q4_prof_t *prof) {
    if (!ctx || !ctx->state || !x_moe || !csr_off || !csr_tok_idx || !csr_w || !y_routed) {
        return Q4_ERR_INVALID_ARG;
    }
    if (layer_id >= Q4_MAX_LAYERS_TOTAL || s_tok == 0u || s_tok > Q4_TWO_PASS_MAX_STOK) {
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t dim   = Q4_HIDDEN_SIZE;
    const uint32_t n_exp = ctx->rm_hdr ? ctx->rm_hdr->n_experts : Q4_NUM_EXPERTS;
    if (n_exp == 0u || n_exp > Q4_NUM_EXPERTS) return Q4_ERR_INVALID_ARG;
    if (!ctx->expert_dir) return Q4_ERR_NOT_INIT;

    if (csr_off[0] != 0u) return Q4_ERR_INVALID_ARG;
    const uint32_t total_pairs = csr_off[n_exp];
    if (total_pairs > s_tok * Q4_MOE_MAX_TOP_K) return Q4_ERR_INVALID_ARG;

    /* Wave 3A (H2): Seed y_routed from deferred OP=26 y_shared (8T HVX copy) instead of zeroing
     * + sweeping 128 MiB R_all in OP=26, or zero y_routed when y_seed == NULL. */
    if (y_seed) {
        if (y_seed != y_routed) {
            const int use_hvx = (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) &&
                                 (dim & 31u) == 0u &&
                                 (((uintptr_t)y_routed | (uintptr_t)y_seed) & 127u) == 0u) ? 1 : 0;
            if (s_tok >= 8u && q4_session_n_workers(ctx->sess) > 1u) {
                moe_y_seed_copy_job_t cj = { y_routed, y_seed, s_tok, dim, use_hvx };
                q4_pool_dispatch(ctx->sess, moe_y_seed_copy_worker, &cj);
            } else {
                moe_y_seed_copy_job_t cj = { y_routed, y_seed, s_tok, dim, use_hvx };
                moe_y_seed_copy_worker(&cj, 0u, 1u);
            }
        }
    } else {
        memset(y_routed, 0, (size_t)s_tok * dim * sizeof(float));
    }

    const size_t need_grp_b = (size_t)Q4_NUM_EXPERTS * sizeof(moe_group_t);
    if (!ctx->buf_moe_grp || ctx->buf_moe_grp_bytes < need_grp_b) {
        free(ctx->buf_moe_grp);
        ctx->buf_moe_grp = moe_alloc_aligned_128(need_grp_b);
        ctx->buf_moe_grp_bytes = ctx->buf_moe_grp ? need_grp_b : 0u;
    }
    moe_group_t *groups = (moe_group_t *)ctx->buf_moe_grp;
    if (!groups) return Q4_ERR_INTERNAL;

    /* Build groups[] in strictly ascending expert_id order & validate CSR invariants. */
    uint32_t n_uniq = 0u;
    for (uint32_t e = 0u; e < n_exp; ++e) {
        const uint32_t o0 = csr_off[e];
        const uint32_t o1 = csr_off[e + 1u];
        if (o1 < o0 || o1 > total_pairs) return Q4_ERR_INVALID_ARG;
        const uint32_t nt = o1 - o0;
        if (nt == 0u) continue;
        if (nt > s_tok) return Q4_ERR_INVALID_ARG;
        for (uint32_t i = o0; i < o1; ++i) {
            if ((uint32_t)csr_tok_idx[i] >= s_tok) return Q4_ERR_INVALID_ARG;
        }
        moe_group_t *g = &groups[n_uniq++];
        g->expert_id  = (uint16_t)e;
        g->n_toks     = (uint16_t)nt;
        g->cache_slot = Q4_SLOT_INVALID;
        g->ddr_va     = 0ULL;
        g->ddr_ptr    = NULL;
        g->is_pinned  = 0u;
    }
    if (prof) prof->exp_unique_total += n_uniq;
    if (n_uniq == 0u) return Q4_OK;

    const q4_expert_desc_t *layer_ed = ctx->expert_dir + (size_t)layer_id * n_exp;
    uint16_t hit_list[Q4_NUM_EXPERTS];
    uint16_t miss_list[Q4_NUM_EXPERTS];
    uint32_t unpin_slots[Q4_NUM_EXPERTS];
    uint32_t n_hits = 0u, n_hits_dyn = 0u, n_misses = 0u, n_unpin = 0u;

    q4_exp_cache_hdr_t *chdr = ctx->state->exp_cache_hdr_vaddr
                             ? (q4_exp_cache_hdr_t *)(uintptr_t)ctx->state->exp_cache_hdr_vaddr : NULL;
    if (chdr) q4_dcache_invalidate(chdr, sizeof(*chdr));
    const uint32_t max_slots = (chdr && chdr->magic == 0x43584534u) ? chdr->max_slots : 0u;
    uint32_t *lookup = (chdr && chdr->magic == 0x43584534u)
                     ? (uint32_t *)((uint8_t *)chdr + chdr->lookup_table_off) : NULL;
    q4_exp_slot_t *slots = (chdr && chdr->magic == 0x43584534u)
                         ? (q4_exp_slot_t *)((uint8_t *)chdr + chdr->slots_off) : NULL;

    const uint32_t n_layers_tot = ctx->rm_hdr ? ctx->rm_hdr->n_layers : Q4_TRUNK_LAYERS;
    const int all_slots_pinned = (lookup && slots && !ctx->host_exp_fn &&
                                  max_slots > 0u &&
                                  chdr->n_pinned_slots >= max_slots &&
                                  max_slots >= n_layers_tot * n_exp) ? 1 : 0;
    if (all_slots_pinned) {
        if (ctx->exp_cache_pinned_chdr != (const void *)chdr ||
            ctx->exp_cache_pinned_slots != max_slots) {
            q4_dcache_invalidate(lookup, (size_t)n_layers_tot * n_exp * sizeof(uint32_t));
            q4_dcache_invalidate(slots,  (size_t)max_slots * sizeof(q4_exp_slot_t));
            ctx->exp_cache_pinned_chdr  = (const void *)chdr;
            ctx->exp_cache_pinned_slots = max_slots;
        }
    } else if (lookup && slots && !ctx->host_exp_fn) {
        q4_dcache_invalidate(&lookup[layer_id * n_exp], (size_t)n_exp * sizeof(uint32_t));
    }

    for (uint32_t g = 0u; g < n_uniq; ++g) {
        uint32_t eid = groups[g].expert_id;
        const q4_expert_desc_t *ed = &layer_ed[eid];

        if (ctx->host_exp_fn) {
            hit_list[n_hits++] = (uint16_t)g;
            continue;
        }
        if (lookup && slots) {
            uint32_t sidx = __atomic_load_n(&lookup[layer_id * n_exp + eid], __ATOMIC_ACQUIRE);
            if (sidx < max_slots) {
                q4_exp_slot_t *sl = &slots[sidx];
                if (!all_slots_pinned) q4_dcache_invalidate(sl, sizeof(*sl));
                uint32_t st = __atomic_load_n(&sl->state, __ATOMIC_ACQUIRE);
                if (st == Q4_SLOT_PINNED) {
                    uint32_t key_now = __atomic_load_n(&sl->packed_key, __ATOMIC_ACQUIRE);
                    if (key_now == q4_pack_expert_key((uint16_t)layer_id, (uint16_t)eid) &&
                        sl->dsp_vaddr != 0ULL) {
                        groups[g].cache_slot = sidx;
                        groups[g].ddr_va     = sl->dsp_vaddr;
                        groups[g].is_pinned  = 1u;
#ifdef __hexagon__
                        groups[g].ddr_ptr    = q4_va_is_ext40(sl->dsp_vaddr)
                                             ? NULL : (const uint8_t *)(uintptr_t)sl->dsp_vaddr;
#else
                        groups[g].ddr_ptr    = (const uint8_t *)(uintptr_t)sl->dsp_vaddr;
#endif
                        hit_list[n_hits++]   = (uint16_t)g;
                        continue;
                    }
                } else if (st == Q4_SLOT_READY) {
                    /* Wave 3C-2 (D3): Defer ref_count++ & flush_inv until if (n_misses > 0u)! */
                    uint32_t key_now = __atomic_load_n(&sl->packed_key, __ATOMIC_ACQUIRE);
                    if (key_now == q4_pack_expert_key((uint16_t)layer_id, (uint16_t)eid) &&
                        sl->dsp_vaddr != 0ULL) {
                        groups[g].cache_slot = sidx;
                        groups[g].ddr_va     = sl->dsp_vaddr;
                        groups[g].is_pinned  = 0u;
#ifdef __hexagon__
                        groups[g].ddr_ptr    = q4_va_is_ext40(sl->dsp_vaddr)
                                             ? NULL : (const uint8_t *)(uintptr_t)sl->dsp_vaddr;
#else
                        groups[g].ddr_ptr    = (const uint8_t *)(uintptr_t)sl->dsp_vaddr;
#endif
                        hit_list[n_hits++]   = (uint16_t)g;
                        n_hits_dyn++;
                        continue;
                    }
                }
            }
            miss_list[n_misses++] = (uint16_t)g;
            continue;
        }
        uint64_t sva = moe_find_static_region_va(ctx->regions, ed->file_offset, ed->total_bytes);
        if (sva != 0ULL) {
            groups[g].ddr_va   = sva;
#ifdef __hexagon__
            groups[g].ddr_ptr  = q4_va_is_ext40(sva) ? NULL : (const uint8_t *)(uintptr_t)sva;
#else
            groups[g].ddr_ptr  = (const uint8_t *)(uintptr_t)sva;
#endif
            hit_list[n_hits++] = (uint16_t)g;
        } else {
            miss_list[n_misses++] = (uint16_t)g;
        }
    }

    if (prof) {
        prof->exp_hits   += n_hits;
        prof->exp_misses += n_misses;
    }
    if (chdr) {
        __atomic_fetch_add(&chdr->total_hits,   n_hits,   __ATOMIC_RELAXED);
        __atomic_fetch_add(&chdr->total_misses, n_misses, __ATOMIC_RELAXED);
        q4_dcache_flush_inv(chdr, sizeof(*chdr));
    }

    q4_miss_mailbox_t *mb = ctx->miss_mb;
    uint64_t req_seq       = 0ULL;
    int dyn_hits_pinned    = 0;
    uint32_t base_wave_cap = (n_misses > Q4_MAX_MISSES_PER_LAYER) ? Q4_MAX_MISSES_PER_LAYER : n_misses;
    uint32_t w0_cnt        = base_wave_cap;
    if (n_misses > 0u) {
        if (!mb || (step_flags & Q4_STEP_FLAG_SYNC_ONLY_MISS)) {
            return Q4_ERR_MISS_IO_FAIL;
        }
        if (slots && n_hits_dyn > 0u) {
            for (uint32_t hi = 0u; hi < n_hits; ++hi) {
                const moe_group_t *gh = &groups[hit_list[hi]];
                if (!gh->is_pinned && gh->cache_slot != Q4_SLOT_INVALID) {
                    q4_exp_slot_t *sl = &slots[gh->cache_slot];
                    __atomic_fetch_add(&sl->ref_count, 1u, __ATOMIC_ACQ_REL);
                    q4_dcache_flush_inv(sl, sizeof(*sl));
                }
            }
            dyn_hits_pinned = 1;
        }
        if (chdr && max_slots >= 4u) {
            uint32_t pinned_n = (chdr->n_pinned_slots < max_slots) ? chdr->n_pinned_slots : 0u;
            uint32_t dyn_tot  = max_slots - pinned_n;
            uint32_t cap = dyn_tot >> 1;
            if (cap < 4u) cap = (dyn_tot >= 4u) ? 4u : dyn_tot;
            if (cap > Q4_MAX_MISSES_PER_LAYER) cap = Q4_MAX_MISSES_PER_LAYER;
            if (cap > 0u) {
                uint32_t dyn_free = (dyn_tot > n_hits_dyn) ? (dyn_tot - n_hits_dyn) : 1u;
                uint32_t w0_cap   = (dyn_free < cap) ? dyn_free : cap;
                if (n_misses > cap || n_misses > w0_cap) {
                    base_wave_cap = cap;
                    w0_cnt = (n_misses < w0_cap) ? n_misses : w0_cap;
                }
            }
        }
        req_seq = moe_post_miss_wave_csr(mb, layer_id, s_tok, layer_ed, groups,
                                         miss_list, 0u, w0_cnt, n_hits,
                                         csr_off, csr_tok_idx);
    }

    /* Execute ALL hit routed experts (FITQ hits -> Wave 3B M1+M2 1x-FWHT + stationary W8A8 HMX!). */
    /* Prepare persistent layer-scoped M1 U8 cache across BOTH hit & miss waves! */
    if (ctx->buf_fitq_pipe_ws_bytes < sizeof(moe_fitq_pipe_ws_t) || !ctx->buf_fitq_pipe_ws) {
        free(ctx->buf_fitq_pipe_ws);
        ctx->buf_fitq_pipe_ws = moe_alloc_aligned_128(sizeof(moe_fitq_pipe_ws_t));
        ctx->buf_fitq_pipe_ws_bytes = ctx->buf_fitq_pipe_ws ? sizeof(moe_fitq_pipe_ws_t) : 0u;
    }
    if (ctx->buf_fitq_pipe_ws) {
        moe_u8_cache_setup(ctx, &((moe_fitq_pipe_ws_t *)ctx->buf_fitq_pipe_ws)->u8c,
                           x_moe, s_tok, 0u, y_routed, NULL, 1);
    }
    uint64_t c0 = q4_read_pcycles();
    const uint32_t inter_exp = ctx->rm_hdr ? ctx->rm_hdr->expert_inter_size : Q4_EXPERT_INTER;
    uint32_t hit_start = 0u;
#ifdef __hexagon__
    int err_rc = Q4_OK;
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
    const int can_udma_hw = (vtcm && dma && dma->udma_enabled &&
                             vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1]);
    const int can_udma    = can_udma_hw && !(step_flags & Q4_STEP_FLAG_REF_C_KERNELS);
    const uint32_t moe_nw = q4_session_n_workers(ctx->sess);
    if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && can_udma && n_hits > 0u &&
        inter_exp == 512u && dim == 2048u &&
        (moe_nw == 8u || moe_nw == 6u || moe_nw == 4u || moe_nw == 1u) &&
        !ctx->host_exp_fn) {
        /* Stable partition preserving ascending expert_id order within FITQ & non-FITQ partitions. */
        uint32_t n_fitq = 0u;
        for (uint32_t hi = 0u; hi < n_hits; ++hi) {
            const moe_group_t *gc = &groups[hit_list[hi]];
            const q4_expert_desc_t *edc = &layer_ed[gc->expert_id];
            if (edc->layout_mode == Q4_LAYOUT_HVX_FITQ32 &&
                gc->ddr_va != 0ULL && edc->total_bytes <= vtcm->moe.expert_buf_bytes &&
                edc->gate_off < edc->total_bytes && edc->up_off < edc->total_bytes &&
                edc->down_off < edc->total_bytes) {
                uint16_t val = hit_list[hi];
                if (hi > n_fitq) {
                    memmove(&hit_list[n_fitq + 1u], &hit_list[n_fitq],
                            (size_t)(hi - n_fitq) * sizeof(uint16_t));
                }
                hit_list[n_fitq++] = val;
            }
        }
        if (n_fitq > 0u) {
            ctx->dma_busy_moe = 1;
            err_rc = moe_run_fitq_hit_pipe_ex(ctx, vtcm, dma, 1, layer_ed, groups,
                                              hit_list, n_fitq, x_moe, s_tok, 0u,
                                              step_flags, y_routed, NULL, NULL,
                                              NULL, prof, 1, csr_off, csr_tok_idx, csr_w);
            ctx->dma_busy_moe = 0;
            if (err_rc != Q4_OK) {
                if (slots && dyn_hits_pinned) {
                    for (uint32_t hi = 0u; hi < n_hits; ++hi) {
                        const moe_group_t *gh = &groups[hit_list[hi]];
                        if (!gh->is_pinned && gh->cache_slot != Q4_SLOT_INVALID &&
                            n_unpin < Q4_NUM_EXPERTS) {
                            unpin_slots[n_unpin++] = gh->cache_slot;
                        }
                    }
                    moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                }
                return err_rc;
            }
            if (slots && dyn_hits_pinned) {
                for (uint32_t hi = 0u; hi < n_fitq; ++hi) {
                    const moe_group_t *gc = &groups[hit_list[hi]];
                    if (!gc->is_pinned && gc->cache_slot != Q4_SLOT_INVALID &&
                        n_unpin < Q4_NUM_EXPERTS) {
                        unpin_slots[n_unpin++] = gc->cache_slot;
                    }
                }
            }
            hit_start = n_fitq;
        }
    }
    if (can_udma_hw) {
        if (hit_start < n_hits) {
            ctx->dma_busy_moe = 1;
            const moe_group_t *g0 = &groups[hit_list[hit_start]];
            const q4_expert_desc_t *ed0 = &layer_ed[g0->expert_id];
            int want0 = can_udma || q4_va_is_ext40(g0->ddr_va);
            int cur_in_vtcm = (want0 && g0->ddr_va != 0ULL &&
                               ed0->total_bytes <= vtcm->moe.expert_buf_bytes);
            if (cur_in_vtcm) {
                if (q4_dma_copy_async_1d_va64(dma, 0u, vtcm->moe.expert_buf[0],
                                              g0->ddr_va, ed0->total_bytes, 1) != Q4_OK) {
                    cur_in_vtcm = 0;
                }
            }
            uint32_t fail_hi = n_hits;
            for (uint32_t hi = hit_start; hi < n_hits; ++hi) {
                uint32_t cur_buf = (hi - hit_start) & 1u;
                uint32_t nxt_buf = cur_buf ^ 1u;
                const moe_group_t *gc = &groups[hit_list[hi]];
                const q4_expert_desc_t *edc = &layer_ed[gc->expert_id];
                if (!cur_in_vtcm && q4_va_is_ext40(gc->ddr_va)) {
                    err_rc  = Q4_ERR_MISS_IO_FAIL;
                    fail_hi = hi;
                    break;
                }
                int nxt_in_vtcm = 0;
                if (hi + 1u < n_hits) {
                    const moe_group_t *gn = &groups[hit_list[hi + 1u]];
                    const q4_expert_desc_t *edn = &layer_ed[gn->expert_id];
                    int want_n = can_udma || q4_va_is_ext40(gn->ddr_va);
                    if (want_n && gn->ddr_va != 0ULL &&
                        edn->total_bytes <= vtcm->moe.expert_buf_bytes) {
                        int lrc = cur_in_vtcm
                            ? q4_dma_link_1d_va64(dma, cur_buf, nxt_buf, vtcm->moe.expert_buf[nxt_buf],
                                                  gn->ddr_va, edn->total_bytes, 1)
                            : q4_dma_copy_async_1d_va64(dma, nxt_buf, vtcm->moe.expert_buf[nxt_buf],
                                                        gn->ddr_va, edn->total_bytes, 1);
                        if (lrc == Q4_OK) {
                            nxt_in_vtcm = 1;
                        }
                    }
                }
                if (cur_in_vtcm) {
                    uint64_t dw0 = q4_read_pcycles();
                    (void)q4_dma_wait_slot(dma, cur_buf);
                    if (prof) prof->dma_wait_pcycles += q4_read_pcycles() - dw0;
                }
                const uint8_t *ebase = cur_in_vtcm ? vtcm->moe.expert_buf[cur_buf] : gc->ddr_ptr;
                if (!cur_in_vtcm && ebase) q4_dcache_invalidate(ebase, edc->total_bytes);
                moe_eval_expert_csr(ctx, edc, ebase, x_moe, gc->expert_id,
                                    csr_off, csr_tok_idx, csr_w, step_flags, y_routed);
                if (prof) prof->ddr_bytes_read += edc->total_bytes;
                if (slots && dyn_hits_pinned && !gc->is_pinned && gc->cache_slot != Q4_SLOT_INVALID &&
                    n_unpin < Q4_NUM_EXPERTS) {
                    unpin_slots[n_unpin++] = gc->cache_slot;
                }
                cur_in_vtcm = nxt_in_vtcm;
            }
            (void)q4_dma_wait_all(dma);
            ctx->dma_busy_moe = 0;
            if (err_rc != Q4_OK) {
                if (slots && dyn_hits_pinned) {
                    for (uint32_t hi = fail_hi; hi < n_hits; ++hi) {
                        const moe_group_t *gh = &groups[hit_list[hi]];
                        if (!gh->is_pinned && gh->cache_slot != Q4_SLOT_INVALID &&
                            n_unpin < Q4_NUM_EXPERTS) {
                            unpin_slots[n_unpin++] = gh->cache_slot;
                        }
                    }
                    moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                }
                return err_rc;
            }
        }
    } else
#endif
    {
#ifndef __hexagon__
        if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && hit_start < n_hits &&
            inter_exp == 512u && dim == 2048u && !ctx->host_exp_fn) {
            uint32_t n_fitq = 0u;
            for (uint32_t hi = hit_start; hi < n_hits; ++hi) {
                const moe_group_t *gc = &groups[hit_list[hi]];
                const q4_expert_desc_t *edc = &layer_ed[gc->expert_id];
                if (edc->layout_mode == Q4_LAYOUT_HVX_FITQ32 && gc->ddr_ptr != NULL &&
                    edc->gate_off < edc->total_bytes && edc->up_off < edc->total_bytes &&
                    edc->down_off < edc->total_bytes) {
                    uint16_t val = hit_list[hi];
                    if (hi > hit_start + n_fitq) {
                        memmove(&hit_list[hit_start + n_fitq + 1u], &hit_list[hit_start + n_fitq],
                                (size_t)(hi - (hit_start + n_fitq)) * sizeof(uint16_t));
                    }
                    hit_list[hit_start + n_fitq++] = val;
                }
            }
            if (n_fitq > 0u) {
                int prc = moe_run_fitq_hit_pipe_ex(ctx, NULL, NULL, 0, layer_ed, groups,
                                                   hit_list + hit_start, n_fitq, x_moe, s_tok, 0u,
                                                   step_flags, y_routed, NULL, NULL,
                                                   NULL, prof, 1, csr_off, csr_tok_idx, csr_w);
                if (prc != Q4_OK) {
                    if (slots && dyn_hits_pinned) {
                        for (uint32_t hi = hit_start; hi < n_hits; ++hi) {
                            const moe_group_t *gh = &groups[hit_list[hi]];
                            if (!gh->is_pinned && gh->cache_slot != Q4_SLOT_INVALID &&
                                n_unpin < Q4_NUM_EXPERTS) {
                                unpin_slots[n_unpin++] = gh->cache_slot;
                            }
                        }
                        moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                    }
                    return prc;
                }
                if (slots && dyn_hits_pinned) {
                    for (uint32_t hi = 0u; hi < n_fitq; ++hi) {
                        const moe_group_t *gc = &groups[hit_list[hit_start + hi]];
                        if (!gc->is_pinned && gc->cache_slot != Q4_SLOT_INVALID &&
                            n_unpin < Q4_NUM_EXPERTS) {
                            unpin_slots[n_unpin++] = gc->cache_slot;
                        }
                    }
                }
                hit_start += n_fitq;
            }
        }
#endif
        for (uint32_t hi = hit_start; hi < n_hits; ++hi) {
            const moe_group_t *gc = &groups[hit_list[hi]];
            const q4_expert_desc_t *edc = &layer_ed[gc->expert_id];
            const uint8_t *ebase = gc->ddr_ptr;
            if (ctx->host_exp_fn) {
                if (ctx->host_exp_cap < edc->total_bytes) {
                    size_t ncap = edc->total_bytes;
                    if (ncap < 2304u * 1024u) ncap = 2304u * 1024u;
                    free(ctx->host_exp_scratch[0]);
                    ctx->host_exp_scratch[0] = (uint8_t *)malloc(ncap);
                    ctx->host_exp_cap = ctx->host_exp_scratch[0] ? ncap : 0u;
                }
                ebase = ctx->host_exp_fn(ctx->host_exp_user, layer_id, gc->expert_id, edc,
                                         ctx->host_exp_scratch[0], ctx->host_exp_cap);
                if (!ebase) return Q4_ERR_MISS_IO_FAIL;
            } else {
#ifdef __hexagon__
                if (q4_va_is_ext40(gc->ddr_va)) {
                    moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                    return Q4_ERR_MISS_IO_FAIL;
                }
#endif
                if (ebase) q4_dcache_invalidate(ebase, edc->total_bytes);
            }
            moe_eval_expert_csr(ctx, edc, ebase, x_moe, gc->expert_id,
                                csr_off, csr_tok_idx, csr_w, step_flags, y_routed);
            if (prof) prof->ddr_bytes_read += edc->total_bytes;
            if (slots && dyn_hits_pinned && !gc->is_pinned && gc->cache_slot != Q4_SLOT_INVALID &&
                n_unpin < Q4_NUM_EXPERTS) {
                unpin_slots[n_unpin++] = gc->cache_slot;
            }
        }
    }
    if (prof) prof->moe_routed_hit_pcycles += q4_read_pcycles() - c0;

    if (n_misses > 0u) {
        int mrc = moe_pass_b_drain_misses(ctx, layer_id, s_tok, x_moe, layer_ed,
                                          groups, miss_list, n_misses, w0_cnt,
                                          base_wave_cap, req_seq, mb, slots, max_slots,
                                          unpin_slots, &n_unpin, csr_off, csr_tok_idx,
                                          csr_w, step_flags, y_routed, prof);
        if (ctx->buf_fitq_pipe_ws && ctx->buf_fitq_pipe_ws_bytes >= sizeof(moe_fitq_pipe_ws_t)) {
            ((moe_fitq_pipe_ws_t *)ctx->buf_fitq_pipe_ws)->u8c.persist_layer = 0;
            ((moe_fitq_pipe_ws_t *)ctx->buf_fitq_pipe_ws)->u8c.valid = 0;
        }
        if (mrc != Q4_OK) return mrc;
    }
    if (ctx->buf_fitq_pipe_ws && ctx->buf_fitq_pipe_ws_bytes >= sizeof(moe_fitq_pipe_ws_t)) {
        ((moe_fitq_pipe_ws_t *)ctx->buf_fitq_pipe_ws)->u8c.persist_layer = 0;
        ((moe_fitq_pipe_ws_t *)ctx->buf_fitq_pipe_ws)->u8c.valid = 0;
    }
    return Q4_OK;
}

int q4_moe_layer_pass_b_csr(q4_engine_ctx_t *ctx, uint32_t layer_id,
                            const float *x_moe, uint32_t s_tok,
                            const uint32_t *csr_off, const uint16_t *csr_tok_idx,
                            const float *csr_w, uint32_t step_flags,
                            float *y_routed, q4_prof_t *prof) {
    return q4_moe_layer_pass_b_csr_ex(ctx, layer_id, x_moe, s_tok,
                                      csr_off, csr_tok_idx, csr_w, step_flags,
                                      NULL, y_routed, prof);
}
