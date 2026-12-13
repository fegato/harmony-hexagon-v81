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

/* Arm 14: single-pass 32-wide HVX dst[i] = w * src[i] (0-ULP vs .qf32). */
static void q4_hvx_scale_copy_f32(float *dst, const float *src, float w, uint32_t n) {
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
} moe_fnt_xcache_t;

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
    if (!fxc->is_fitq || !fxc->fq_ws) return 0;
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
                            uint8_t *slot_mask, uint32_t top_k,
                            moe_fnt_xcache_t *fxc) {
    const uint32_t nt = grp->n_toks;
    if (!ebase || !ed || nt == 0u) return;

    const uint32_t inter = ctx->rm_hdr ? ctx->rm_hdr->expert_inter_size : Q4_EXPERT_INTER;
    const uint32_t dim   = Q4_HIDDEN_SIZE;

    const float *x_sub = x_in + (size_t)grp->tok_idx[0] * dim;
    if (nt > 1u) {
        float *xg = ctx->buf_tmp_a; /* [nt, 2048] */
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

    /* Arm 16: Harmony Quant v4 FITQ 1.0 (Q4_LAYOUT_HVX_FITQ32 = 7, qtype 60..63). */
    const int is_fitq = (ed->layout_mode == Q4_LAYOUT_HVX_FITQ32);
    const int use_ref = (step_flags & Q4_STEP_FLAG_REF_C_KERNELS) ? 1 : 0;
    int did_fnt_gu = 0;
    if (is_fitq) {
        const uint32_t g_cap = (ed->gate_off < ed->total_bytes) ? (ed->total_bytes - ed->gate_off) : 0u;
        const uint32_t u_cap = (ed->up_off   < ed->total_bytes) ? (ed->total_bytes - ed->up_off)   : 0u;
        const uint32_t bk = (fxc && fxc->batch_k > 0u) ? fxc->batch_k : nt;
        const int8_t *fxq = NULL;
        const float *fsc = NULL;
        const int32_t *fsum = NULL;
        if (moe_fitq_prepare_gu_cache(fxc, x_in, bk, dim,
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
    }
#ifdef __hexagon__
    if (!did_fnt_gu && !use_ref && fxc && fxc->valid && !fxc->is_fitq &&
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

    /* ROADMAP C2: 100% register-resident fused SwiGLU + FWHT-512 + quant_i8_sum
     * directly onto ws->xq for 512-wide FITQ down_proj (eliminates g_buf/u_buf/xrot
     * intermediate memory bounce across all 8 routed experts x 40 layers!). */
    int did_fused_fitq_dn = 0;
#ifdef __hexagon__
    if (is_fitq && !use_ref && inter == 512u && nt > 0u && nt <= 4u &&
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
                    for (uint32_t t = 0u; t < nt; ++t) {
                        q4_hvx_swiglu_fwht512_quant_i8_sum_v81(
                            g_buf + (size_t)t * 512u,
                            u_buf + (size_t)t * 512u,
                            dn_insign,
                            ws->xq + (size_t)t * 512u,
                            &dn_sc[t], &dn_sum[t]);
                    }
                    (void)q4_fitq_mat_forward_f32(ctx->sess, dn_base, d_cap,
                                                  dim, inter, NULL, ws->xq, dn_sc, dn_sum,
                                                  nt, use_ref, ws, y_buf);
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
        if (y_slots && slot_mask && grp->tok_slot[i] < top_k && top_k <= 8u) {
            const uint32_t sl = grp->tok_slot[i];
            float *dst = y_slots + ((size_t)tok * top_k + sl) * dim;
#ifdef __hexagon__
            if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && (dim & 31u) == 0u &&
                ((uintptr_t)dst & 127u) == 0u && ((uintptr_t)src & 127u) == 0u) {
                q4_hvx_scale_copy_f32(dst, src, w, dim);
            } else
#endif
            for (uint32_t d = 0u; d < dim; d++) dst[d] = w * src[d];
            slot_mask[tok] |= (uint8_t)(1u << sl);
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
            db > 0u && db <= (size_t)vtcm->moe.expert_buf_bytes &&
            q4_dma_copy_async_1d(dma, 0u, vtcm->moe.expert_buf[0],
                                 w_gate->data, (uint32_t)gb, 1) == Q4_OK) {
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
            const uint32_t n_act = batch_k * inter;
#ifdef __hexagon__
            if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && (n_act & 31u) == 0u &&
                ((uintptr_t)g_buf & 127u) == 0u && ((uintptr_t)u_buf & 127u) == 0u) {
                q4_hvx_silu_mul_f32_v81(g_buf, u_buf, n_act);
            } else
#endif
            for (uint32_t i = 0u; i < n_act; i++) g_buf[i] = moe_silu(g_buf[i]) * u_buf[i];
            const int8_t *xq_g = NULL; const float *xd_g = NULL; const int32_t *xs_g = NULL;
            q4_prepare_act_t32_g64(ctx, w_down, g_buf, batch_k, step_flags, &xq_g, &xd_g, &xs_g, 0);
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
#endif
    if (!did_fast_sh) {
        q4_linear_pair_shared_x(ctx, w_gate, inter, g_buf, inter,
                                w_up, inter, u_buf, inter, x_in, batch_k, step_flags);
        const uint32_t n_act = batch_k * inter;
#ifdef __hexagon__
        if (!(step_flags & Q4_STEP_FLAG_REF_C_KERNELS) && (n_act & 31u) == 0u &&
            ((uintptr_t)g_buf & 127u) == 0u && ((uintptr_t)u_buf & 127u) == 0u) {
            q4_hvx_silu_mul_f32_v81(g_buf, u_buf, n_act);
        } else
#endif
        for (uint32_t i = 0u; i < n_act; i++) g_buf[i] = moe_silu(g_buf[i]) * u_buf[i];
        q4_linear_f32(ctx, w_down, g_buf, batch_k, 0u, dim, step_flags, y_sh, dim);
    }

    if (w_sg->data) {
#ifdef __hexagon__
        if (!use_ref && w_sg->fwht_block_size == 0u && w_sg->scale_exp_bias == 0 &&
            ((uintptr_t)w_sg->data & 127u) == 0u && ((uintptr_t)x_in & 127u) == 0u &&
            (w_sg->qtype == Q4_QT_F16 || w_sg->qtype == Q4_QT_BF16)) {
            const uint16_t *wh = (const uint16_t *)w_sg->data;
            for (uint32_t t = 0u; t < batch_k; t++) {
                const float *xt = x_in + (size_t)t * dim;
                float dot = (w_sg->qtype == Q4_QT_F16)
                          ? q4_hvx_dot_f16_f32_v81(wh, xt, dim)
                          : q4_hvx_dot_bf16_f32_v81(wh, xt, dim);
                float sg = moe_sigmoid(dot);
                float *yt = y_sh + (size_t)t * dim;
                if (((uintptr_t)yt & 127u) == 0u) q4_hvx_vec_scale_f32_v81(yt, sg, dim);
                else for (uint32_t d = 0u; d < dim; d++) yt[d] *= sg;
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
            for (uint32_t t = 0u; t < batch_k; t++) {
                const float *xt = x_in + (size_t)t * dim;
                float dot = 0.0f;
#ifdef __hexagon__
                if (!use_ref && ((uintptr_t)sgw & 127u) == 0u && ((uintptr_t)xt & 127u) == 0u) {
                    dot = q4_hvx_dot_f32_f32_v81(sgw, xt, dim);
                } else
#endif
                {
                    for (uint32_t d = 0u; d < dim; d++) dot += sgw[d] * xt[d];
                }
                float sg = moe_sigmoid(dot);
                float *yt = y_sh + (size_t)t * dim;
#ifdef __hexagon__
                if (!use_ref && ((uintptr_t)yt & 127u) == 0u) {
                    q4_hvx_vec_scale_f32_v81(yt, sg, dim);
                } else
#endif
                {
                    for (uint32_t d = 0u; d < dim; d++) yt[d] *= sg;
                }
            }
        }
        free(sgw_tmp);
    }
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
static uint64_t moe_post_miss_wave(q4_miss_mailbox_t *mb, uint32_t layer_id,
                                   uint32_t batch_k, uint32_t dim,
                                   const float *x_in,
                                   const q4_expert_desc_t *layer_ed,
                                   const moe_group_t *groups,
                                   const uint16_t *miss_list,
                                   uint32_t w_start, uint32_t w_cnt,
                                   uint32_t report_n_hits,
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
    uint32_t rflags = (layer_id == Q4_MTP_LAYER_ID) ? 1u : 0u;
    int allow_off = 0;
    /* Path 3 Hybrid Tier-2 (#62/#64/#66): publish x_in[K,2048] (once on wave 0) +
     * per-wave cw[w_cnt,K] so pinned Oryon 6T NEON evaluates Tier-2 experts in-place! */
    if (mb->cpu_x_moe_dsp_vaddr != 0ULL && mb->cpu_y_out_dsp_vaddr != 0ULL &&
        batch_k <= 32u && w_cnt <= Q4_MAX_MISSES_PER_LAYER) {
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
        rflags |= (1u << 1);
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

int q4_moe_layer_forward(q4_engine_ctx_t *ctx, uint32_t layer_id,
                         const float *x_in, uint32_t batch_k,
                         uint32_t step_flags, float *y_out, q4_prof_t *prof) {
    if (!ctx || !ctx->state || layer_id >= Q4_MAX_LAYERS_TOTAL) return Q4_ERR_INVALID_ARG;
    const uint32_t dim       = Q4_HIDDEN_SIZE;
    const uint32_t n_exp     = ctx->rm_hdr ? ctx->rm_hdr->n_experts      : Q4_NUM_EXPERTS;
    const uint32_t top_k     = ctx->rm_hdr ? ctx->rm_hdr->n_experts_used : Q4_TOP_K_EXPERTS;
    const float    r_scale   = (ctx->rm_hdr && ctx->rm_hdr->router_scale > 0.0f)
                             ? ctx->rm_hdr->router_scale : 1.0f;
    const q4_tensor_view_t *w_router = &ctx->layer_t[layer_id][Q4_TID_FFN_GATE_INP];
    if (!w_router->data || !ctx->expert_dir) return Q4_ERR_NOT_INIT;

    q4_dbg_emit(ctx, 0u, layer_id, "moe_in",
                x_in + (size_t)(batch_k - 1u) * dim, dim * sizeof(float));

    /* 1. Router matmul + NaN-safe softmax + top-8 (lowest ID breaks ties) + renorm */
    uint64_t c0 = q4_read_pcycles();
    float *r_logits = ctx->buf_qkvz; /* [batch_k, 256] (fits trivially in 12288*K) */
    q4_linear_f32(ctx, w_router, x_in, batch_k, 0u, n_exp, step_flags, r_logits, n_exp);
    q4_dbg_emit(ctx, 0u, layer_id, "moe_router_logits",
                r_logits + (size_t)(batch_k - 1u) * n_exp, n_exp * sizeof(float));

    int16_t exp_to_grp[Q4_NUM_EXPERTS];
    for (uint32_t e = 0u; e < Q4_NUM_EXPERTS; e++) exp_to_grp[e] = -1;
    /* Heap-allocate groups[256] (~85 KiB) to stay safe on QuRT FastRPC thread stacks! */
    moe_group_t *groups = (moe_group_t *)malloc((size_t)Q4_NUM_EXPERTS * sizeof(moe_group_t));
    if (!groups) return Q4_ERR_INTERNAL;
    uint32_t n_uniq = 0u;

    int32_t last_ids[Q4_TOP_K_EXPERTS];
    float   last_w[Q4_TOP_K_EXPERTS];

    for (uint32_t t = 0u; t < batch_k; t++) {
        const float *rl = r_logits + (size_t)t * n_exp;
        float probs[Q4_NUM_EXPERTS] __attribute__((aligned(128)));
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

        uint32_t best_id[Q4_TOP_K_EXPERTS];
        float    best_p[Q4_TOP_K_EXPERTS];
        for (uint32_t k = 0u; k < top_k; k++) { best_id[k] = 0xFFFFFFFFu; best_p[k] = -1.0f; }
        for (uint32_t e = 0u; e < n_exp; e++) {
            float pe = probs[e];
            if (pe > best_p[top_k - 1u] ||
                (pe == best_p[top_k - 1u] && e < best_id[top_k - 1u])) {
                uint32_t pos = top_k - 1u;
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
        for (uint32_t k = 0u; k < top_k; k++) wsum += best_p[k];
        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f; /* exact 2^-14 floor */
        float inv_w = r_scale / wsum;

        for (uint32_t k = 0u; k < top_k; k++) {
            uint32_t eid = best_id[k];
            float    wt  = best_p[k] * inv_w;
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

    /* Per-token canonical partial buffers y_slots[batch_k, top_k, dim] (128B aligned,
     * 64 KiB @ K=1, 512 KiB @ K=8). Keeps DMA 100% overlapped while making FP32 sum
     * strictly invariant to hit/miss/poll completion order (#133 #3)! */
    float *y_slots = (top_k > 0u && top_k <= 8u && batch_k <= Q4_MAX_BATCH_K)
                   ? (float *)moe_alloc_aligned_128((size_t)batch_k * top_k * dim * sizeof(float))
                   : NULL;
    uint8_t slot_mask[Q4_MAX_BATCH_K];
    memset(slot_mask, 0, sizeof(slot_mask));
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

    if (lookup && slots && !ctx->host_exp_fn) {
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
                q4_dcache_flush_inv(sl, sizeof(*sl));
                uint32_t st = __atomic_load_n(&sl->state, __ATOMIC_ACQUIRE);
                if (st == Q4_SLOT_READY || st == Q4_SLOT_PINNED) {
                    __atomic_fetch_add(&sl->ref_count, 1u, __ATOMIC_ACQ_REL);
                    q4_dcache_flush_inv(sl, sizeof(*sl));
                    uint32_t key_now = __atomic_load_n(&sl->packed_key, __ATOMIC_ACQUIRE);
                    uint32_t st_now  = __atomic_load_n(&sl->state, __ATOMIC_ACQUIRE);
                    if (key_now == q4_pack_expert_key((uint16_t)layer_id, (uint16_t)eid) &&
                        (st_now == Q4_SLOT_READY || st_now == Q4_SLOT_PINNED) &&
                        sl->dsp_vaddr != 0ULL) {
                        groups[g].cache_slot = sidx;
                        groups[g].ddr_va     = sl->dsp_vaddr;
#ifdef __hexagon__
                        groups[g].ddr_ptr    = q4_va_is_ext40(sl->dsp_vaddr)
                                             ? NULL : (const uint8_t *)(uintptr_t)sl->dsp_vaddr;
#else
                        groups[g].ddr_ptr    = (const uint8_t *)(uintptr_t)sl->dsp_vaddr;
#endif
                        hit_list[n_hits++]   = (uint16_t)g;
                        if (st_now != Q4_SLOT_PINNED) n_hits_dyn++;
                        continue;
                    }
                    __atomic_fetch_sub(&sl->ref_count, 1u, __ATOMIC_RELEASE);
                    q4_dcache_flush_inv(sl, sizeof(*sl));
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
    uint64_t req_seq = 0ULL;
    int allow_cpu_offload = 0;
    /* Wave-Partitional Prefill (llama.cpp#25294 / #72 / #84):
     * When batch_k > 1 and n_misses exceeds dynamic Tier-1 staging capacity, partition
     * unique cold experts into bounded waves <= wave_cap (capped at 32 experts so every
     * wave fits cleanly inside the 96 MiB staging ring while saturating UFS 4.1 QD8!).
     * Each unique cold expert is fetched from UFS at most 1x per prefill chunk, with
     * bit-exact accumulation order and zero ABI change. */
    uint32_t base_wave_cap = n_misses;
    uint32_t w0_cnt        = n_misses;
    if (n_misses > 0u) {
        if (!mb || (step_flags & Q4_STEP_FLAG_SYNC_ONLY_MISS)) {
            /* Release any pinned hit ref_counts before error return */
            if (slots) {
                for (uint32_t hi = 0u; hi < n_hits; hi++) {
                    uint32_t si = groups[hit_list[hi]].cache_slot;
                    if (si != Q4_SLOT_INVALID) unpin_slots[n_unpin++] = si;
                }
                moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
            }
            free(y_slots);
            free(groups);
            return Q4_ERR_MISS_IO_FAIL;
        }
        if (batch_k > 1u && chdr && max_slots >= 4u) {
            uint32_t pinned_n = (chdr->n_pinned_slots < max_slots) ? chdr->n_pinned_slots : 0u;
            uint32_t dyn_tot  = max_slots - pinned_n;
            uint32_t cap = dyn_tot >> 1;
            if (cap < 4u) cap = (dyn_tot >= 4u) ? 4u : dyn_tot;
            if (cap > 32u) cap = 32u;
            if (cap > 0u && n_misses > cap) {
                base_wave_cap = cap;
                uint32_t dyn_free = (dyn_tot > n_hits_dyn) ? (dyn_tot - n_hits_dyn) : 1u;
                uint32_t w0_cap   = (dyn_free < cap) ? dyn_free : cap;
                w0_cnt = (n_misses < w0_cap) ? n_misses : w0_cap;
            }
        }
        /* Immediately post wave 0 so host UFS DMA overlaps shared expert + Tier-1 hits! */
        req_seq = moe_post_miss_wave(mb, layer_id, batch_k, dim, x_in, layer_ed,
                                     groups, miss_list, 0u, w0_cnt, n_hits, &allow_cpu_offload);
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

    /* 4. Compute ALL hit routed experts via ping-pong VTCM uDMA srcbypass=1! */
    c0 = q4_read_pcycles();
#ifdef __hexagon__
    q4_vtcm_arena_t *vtcm = q4_session_vtcm(ctx->sess);
    q4_dma_ctx_t    *dma  = q4_session_dma(ctx->sess);
    const int can_udma_hw = (vtcm && dma && dma->udma_enabled &&
                             vtcm->moe.expert_buf[0] && vtcm->moe.expert_buf[1]);
    const int can_udma    = can_udma_hw && !(step_flags & Q4_STEP_FLAG_REF_C_KERNELS);
    if (can_udma_hw && n_hits > 0u) {
        ctx->dma_busy_moe = 1;
        /* Prime first hit expert into VTCM slot 0 (always stage 40-bit VA via desc_type=10!). */
        const moe_group_t *g0 = &groups[hit_list[0]];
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
        for (uint32_t hi = 0u; hi < n_hits; hi++) {
            uint32_t cur_buf = hi & 1u;
            uint32_t nxt_buf = cur_buf ^ 1u;
            const moe_group_t *gc = &groups[hit_list[hi]];
            const q4_expert_desc_t *edc = &layer_ed[gc->expert_id];

            if (cur_in_vtcm) {
                uint64_t dw0 = q4_read_pcycles();
                (void)q4_dma_wait_all(dma);
                if (prof) prof->dma_wait_pcycles += q4_read_pcycles() - dw0;
            } else if (q4_va_is_ext40(gc->ddr_va)) {
                err_rc = Q4_ERR_MISS_IO_FAIL;
                break;
            }
            int nxt_in_vtcm = 0;
            if (hi + 1u < n_hits) {
                const moe_group_t *gn = &groups[hit_list[hi + 1u]];
                const q4_expert_desc_t *edn = &layer_ed[gn->expert_id];
                int want_n = can_udma || q4_va_is_ext40(gn->ddr_va);
                if (want_n && gn->ddr_va != 0ULL &&
                    edn->total_bytes <= vtcm->moe.expert_buf_bytes) {
                    if (q4_dma_copy_async_1d_va64(dma, nxt_buf, vtcm->moe.expert_buf[nxt_buf],
                                                  gn->ddr_va, edn->total_bytes, 1) == Q4_OK) {
                        nxt_in_vtcm = 1;
                    }
                }
            }
            const uint8_t *ebase = cur_in_vtcm ? vtcm->moe.expert_buf[cur_buf] : gc->ddr_ptr;
            if (!cur_in_vtcm && ebase) {
                q4_dcache_invalidate(ebase, edc->total_bytes);
            }
            moe_eval_expert(ctx, edc, ebase, x_in, gc, step_flags,
                            y_routed, y_slots, slot_mask, top_k, &fxc);
            if (prof) prof->ddr_bytes_read += edc->total_bytes;
            if (slots && gc->cache_slot != Q4_SLOT_INVALID) {
                if (n_misses == 0u) {
                    q4_exp_slot_t *sl = &slots[gc->cache_slot];
                    q4_dcache_flush_inv(sl, sizeof(*sl));
                    __atomic_fetch_sub(&sl->ref_count, 1u, __ATOMIC_RELEASE);
                    q4_dcache_flush_inv(sl, sizeof(*sl));
                } else {
                    unpin_slots[n_unpin++] = gc->cache_slot;
                }
            }
            cur_in_vtcm = nxt_in_vtcm;
        }
        ctx->dma_busy_moe = 0;
        if (err_rc != Q4_OK) {
            if (slots) {
                for (uint32_t hi = 0u; hi < n_hits; hi++) {
                    uint32_t si = groups[hit_list[hi]].cache_slot;
                    if (si != Q4_SLOT_INVALID && n_unpin < Q4_NUM_EXPERTS) unpin_slots[n_unpin++] = si;
                }
                moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
            }
            free(fxc.xp);
            free(y_slots);
            free(groups);
            return err_rc;
        }
    } else
#endif
    {
        for (uint32_t hi = 0u; hi < n_hits; hi++) {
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
                if (!ebase) { free(fxc.xp); free(y_slots); free(groups); return Q4_ERR_MISS_IO_FAIL; }
            } else {
#ifdef __hexagon__
                if (q4_va_is_ext40(gc->ddr_va)) {
                    moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                    free(fxc.xp);
                    free(y_slots);
                    free(groups);
                    return Q4_ERR_MISS_IO_FAIL;
                }
#endif
                if (ebase) q4_dcache_invalidate(ebase, edc->total_bytes);
            }
            moe_eval_expert(ctx, edc, ebase, x_in, gc, step_flags,
                            y_routed, y_slots, slot_mask, top_k, &fxc);
            if (prof) prof->ddr_bytes_read += edc->total_bytes;
            if (slots && gc->cache_slot != Q4_SLOT_INVALID) {
                if (n_misses == 0u) {
                    q4_exp_slot_t *sl = &slots[gc->cache_slot];
                    q4_dcache_flush_inv(sl, sizeof(*sl));
                    __atomic_fetch_sub(&sl->ref_count, 1u, __ATOMIC_RELEASE);
                    q4_dcache_flush_inv(sl, sizeof(*sl));
                } else {
                    unpin_slots[n_unpin++] = gc->cache_slot;
                }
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
                                             groups, miss_list, w_start, w_cnt, 0u,
                                             &allow_cpu_offload);
            }

            uint64_t done_mask[Q4_MISS_BITMAP_WORDS] = {0, 0, 0, 0};
            uint32_t remaining = w_cnt;
            uint32_t spins = 0u;
            int any_offloaded = 0;
            uint64_t wd_start = q4_read_pcycles();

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
#ifdef __hexagon__
                    int cur_in_vtcm = 0;
                    if (can_udma_hw) {
                        ctx->dma_busy_moe = 1;
                        const q4_miss_entry_t *me0 = &mb->entries[rdy_mi[0]];
                        const moe_group_t *gm0 = &groups[miss_list[w_start + rdy_mi[0]]];
                        const q4_expert_desc_t *edm0 = &layer_ed[gm0->expert_id];
                        uint64_t mva0 = me0->slot_dsp_vaddr;
                        if (mva0 == 0ULL) {
                            ctx->dma_busy_moe = 0;
                            moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                            free(fxc.xp);
                            free(y_slots);
                            free(groups);
                            return Q4_ERR_MISS_IO_FAIL;
                        }
                        if ((can_udma || q4_va_is_ext40(mva0)) &&
                            edm0->total_bytes <= vtcm->moe.expert_buf_bytes) {
                            if (q4_dma_copy_async_1d_va64(dma, 0u, vtcm->moe.expert_buf[0],
                                                          mva0, edm0->total_bytes, 1) == Q4_OK) {
                                cur_in_vtcm = 1;
                            }
                        }
                    }
#endif
                    for (uint32_t ri = 0u; ri < n_rdy; ri++) {
                        uint32_t mi = rdy_mi[ri];
                        const q4_miss_entry_t *me = &mb->entries[mi];
                        const moe_group_t *gm = &groups[miss_list[w_start + mi]];
                        const q4_expert_desc_t *edm = &layer_ed[gm->expert_id];
                        uint64_t mva = me->slot_dsp_vaddr;
                        if (mva == 0ULL) {
                            ctx->dma_busy_moe = 0;
                            moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                            free(fxc.xp);
                            free(y_slots);
                            free(groups);
                            return Q4_ERR_MISS_IO_FAIL;
                        }
#ifdef __hexagon__
                        uint32_t cur_buf = ri & 1u;
                        uint32_t nxt_buf = cur_buf ^ 1u;
                        if (cur_in_vtcm) {
                            uint64_t dw0 = q4_read_pcycles();
                            (void)q4_dma_wait_all(dma);
                            if (prof) prof->dma_wait_pcycles += q4_read_pcycles() - dw0;
                        } else if (q4_va_is_ext40(mva)) {
                            ctx->dma_busy_moe = 0;
                            moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                            free(fxc.xp);
                            free(y_slots);
                            free(groups);
                            return Q4_ERR_MISS_IO_FAIL;
                        }
                        int nxt_in_vtcm = 0;
                        if (can_udma_hw && ri + 1u < n_rdy) {
                            uint32_t nmi = rdy_mi[ri + 1u];
                            const q4_miss_entry_t *men = &mb->entries[nmi];
                            const moe_group_t *gmn = &groups[miss_list[w_start + nmi]];
                            const q4_expert_desc_t *edmn = &layer_ed[gmn->expert_id];
                            uint64_t mvan = men->slot_dsp_vaddr;
                            if (mvan != 0ULL && (can_udma || q4_va_is_ext40(mvan)) &&
                                edmn->total_bytes <= vtcm->moe.expert_buf_bytes) {
                                if (q4_dma_copy_async_1d_va64(dma, nxt_buf,
                                                              vtcm->moe.expert_buf[nxt_buf],
                                                              mvan, edmn->total_bytes, 1) == Q4_OK) {
                                    nxt_in_vtcm = 1;
                                }
                            }
                        }
                        const uint8_t *ebase = cur_in_vtcm
                                             ? vtcm->moe.expert_buf[cur_buf]
                                             : (const uint8_t *)(uintptr_t)mva;
                        if (!cur_in_vtcm) {
                            q4_dcache_invalidate(ebase, edm->total_bytes);
                        }
                        moe_eval_expert(ctx, edm, ebase, x_in, gm, step_flags,
                                        y_routed, y_slots, slot_mask, top_k, &fxc);
                        cur_in_vtcm = nxt_in_vtcm;
#else
                        const uint8_t *mptr = (const uint8_t *)(uintptr_t)mva;
                        moe_eval_expert(ctx, edm, mptr, x_in, gm, step_flags,
                                        y_routed, y_slots, slot_mask, top_k, &fxc);
#endif
                        if (prof) prof->ddr_bytes_read += edm->total_bytes;
                        if (slots && me->assigned_slot < max_slots && n_unpin < Q4_NUM_EXPERTS) {
                            unpin_slots[n_unpin++] = me->assigned_slot;
                        }
                    }
#ifdef __hexagon__
                    ctx->dma_busy_moe = 0;
#endif
                    if (prof) prof->moe_routed_miss_pcycles += q4_read_pcycles() - mc0;
                    wd_start = q4_read_pcycles();
                    spins = 0u;
                }
                if (found) continue;

                if (__atomic_load_n(&mb->host_err_count, __ATOMIC_ACQUIRE) > 0u) {
                    moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                    free(fxc.xp);
                    free(y_slots);
                    free(groups);
                    return Q4_ERR_MISS_IO_FAIL;
                }
                if (q4_session_abort_requested(ctx->sess)) {
                    moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                    free(fxc.xp);
                    free(y_slots);
                    free(groups);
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
                        free(y_slots);
                        free(groups);
                        return Q4_ERR_WATCHDOG;
                    }
                }
#ifdef __hexagon__
                __asm__ volatile("pause(#32)" ::: "memory");
#endif
            }

            const int more_waves = (w_start + w_cnt < n_misses);
            /* Synchronize on host_ack_seq == req_seq before unpinning shared 32B slots[]
             * OR reusing miss_mb for the next wave (guarantees host quiescence!). */
            if ((slots && n_unpin > 0u) || more_waves) {
                uint32_t asp = 0u;
                uint64_t aw0 = q4_read_pcycles();
                q4_dcache_invalidate(&mb->host_ack_seq, Q4_IPC_CACHELINE);
                while (__atomic_load_n(&mb->host_ack_seq, __ATOMIC_ACQUIRE) != req_seq) {
                    if (q4_session_abort_requested(ctx->sess)) {
                        moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                        free(fxc.xp);
                        free(y_slots);
                        free(groups);
                        return Q4_ERR_WATCHDOG;
                    }
                    if ((++asp & 0xFFFu) == 0u) {
                        uint64_t now = q4_read_pcycles();
                        if (now > aw0 && (now - aw0) > wd_limit) {
                            moe_flush_unpins(slots, max_slots, unpin_slots, &n_unpin);
                            free(fxc.xp);
                            free(y_slots);
                            free(groups);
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
            uint8_t mask = slot_mask[t];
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
                for (uint32_t d = 0u; d < dim; d++) yr[d] = acc_t[d] + yr[d];
            }
        }
        free(y_slots);
    }

    free(fxc.xp);
    free(groups);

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
