/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_internal.h — Internal runtime, VTCM layout, and assembly interfaces for
 *                     libq4_img_skel.so (Hexagon v81 & v79 bare-metal image DSP).
 *
 * Reuses dsp/q4_dsp_internal.h, dsp/vtcm_mgr.c, dsp/dma_engine.c, dsp/q4_iq_tables.c,
 * and dsp/asm/{hmx_gemm_v81,hvx_elem_v81,hvx_dequant_iq}.S read-only.
 */

#ifndef Q4_IMG_INTERNAL_H
#define Q4_IMG_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include "q4_dsp_internal.h"
#include "q4_img_format.h"
#include "q4_img_ocr.h"
#include "q4_img_video.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Overflow-safe size_t arithmetic helpers (ILP32 Hexagon cDSP & LP64 host-ref). */
static inline int q4_img_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (SIZE_MAX / a)) return 0;
    *out = a * b;
    return 1;
}

static inline int q4_img_add_size(size_t a, size_t b, size_t *out) {
    if (b > (SIZE_MAX - a)) return 0;
    *out = a + b;
    return 1;
}

static inline int q4_img_align_size(size_t v, size_t align, size_t *out) {
    if (align == 0u || (align & (align - 1u)) != 0u) return 0;
    if (v > SIZE_MAX - (align - 1u)) return 0;
    *out = (v + (align - 1u)) & ~(align - 1u);
    return 1;
}

static inline int q4_img_f32_bytes(size_t n_a, size_t n_b, size_t *out_bytes) {
    size_t ne = 0u;
    if (!q4_img_mul_size(n_a, n_b, &ne)) return 0;
    return q4_img_mul_size(ne, sizeof(float), out_bytes);
}

#define Q4_IMG_MAX_WORKERS          8u
#define Q4_IMG_WORKER_SCR_BYTES     (64u * 1024u) /* 64 KiB 128B-aligned L1D/L2 DDR scratch/worker */
#define Q4_IMG_MAX_EXT_MAPS         32u
#define Q4_IMG_VTCM_PAGE_BYTES      (4u * 1024u * 1024u)
#define Q4_IMG_VTCM_HMX_GUARD_BYTES 8192u

/* Dynamic runtime VTCM capacity tiers (Hexagon v85 12 MiB / v81 8 MiB / v79 4 MiB / 1 MiB) */
#define Q4_IMG_VTCM_TIER_1M         0u
#define Q4_IMG_VTCM_TIER_4M         1u
#define Q4_IMG_VTCM_TIER_8M         2u
#define Q4_IMG_VTCM_TIER_12M        3u

static inline uint32_t q4_img_vtcm_tier(size_t overlay_bytes) {
    if (overlay_bytes >= (size_t)11u * 1024u * 1024u) return Q4_IMG_VTCM_TIER_12M;
    if (overlay_bytes >= (size_t) 7u * 1024u * 1024u) return Q4_IMG_VTCM_TIER_8M;
    if (overlay_bytes >= (size_t) 3u * 1024u * 1024u) return Q4_IMG_VTCM_TIER_4M;
    return Q4_IMG_VTCM_TIER_1M;
}

/* v2.1 Step-boundary preemption & VTCM yield contract (distinct from q4_ipc.h -1..-13). */
#define Q4_IMG_ERR_PREEMPTED              (-14)
#define Q4_IMG_PREEMPT_CANCEL             (1u << 0)  /* Abort at next outer sub-stage boundary */
#define Q4_IMG_PREEMPT_AUTO_YIELD         (1u << 1)  /* Auto-call yield_vtcm on preemption exit */
#define Q4_IMG_PREEMPT_KEEP_CTRL_VA       (1u << 31) /* set_preempt_ctrl: preserve existing ctrl_va */
#define Q4_IMG_YIELD_FLAG_FORCE_CANCEL    (1u << 0)  /* Latch cancel if an RPC is currently in flight */
#define Q4_IMG_YIELD_FLAG_POWER_DOWN_COPR (1u << 1)  /* Also vote HVX/HMX power_up=FALSE on yield */

/* v2.1 Shared GEMM epilogue flag (uses free bit 5 in q4_img_gemm_params_t.flags). */
#define Q4_IMG_OP_FLAG_GELU_APPROX        (1u << 5)  /* L1D-fused tanh-approx GELU epilogue */

/* v3.0.2 Inter-layer DSP L2 residency & DSP-side mask zeroing flags (free bits 12..15
 * across s3_block, double_block, single_block, and te_layer params.flags; strictly
 * disjoint from Q4_IMG_OP_FLAG_* [0..5], Q4_IMG_S3_FLAG_MOD_PREACT [8],
 * Q4_IMG_TE_FLAG_BIDIRECTIONAL [9], and Q4_IMG_TE_VALID_KV_MASK [16..31]). */
#define Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT  (1u << 12) /* Input x/img/txt already coherent in DSP L2 */
#define Q4_IMG_BLK_FLAG_X_OUT_DSP_RESIDENT (1u << 13) /* Keep output x/img/txt in DSP L2 on Q4_OK */
#define Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT  (1u << 14) /* cos/sin/kv_mask unchanged in DSP L2 */
#define Q4_IMG_BLK_FLAG_ZERO_MASKED_X      (1u << 15) /* S3-DiT: zero rows where kv_mask[t]==0 on DSP */

#define Q4_IMG_BLK_FLAGS_ALL \
    (Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT  | \
     Q4_IMG_BLK_FLAG_X_OUT_DSP_RESIDENT | \
     Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT  | \
     Q4_IMG_BLK_FLAG_ZERO_MASKED_X)

Q4_IMG_STATIC_ASSERT(
    (Q4_IMG_BLK_FLAGS_ALL &
     (Q4_IMG_OP_FLAG_REF_C | Q4_IMG_OP_FLAG_ACCUM_Y | Q4_IMG_OP_FLAG_SWIGLU |
      Q4_IMG_OP_FLAG_NORM_P1 | Q4_IMG_OP_FLAG_SAGE_INT8_QK | Q4_IMG_OP_FLAG_GELU_APPROX |
      Q4_IMG_S3_FLAG_MOD_PREACT | Q4_IMG_TE_FLAG_BIDIRECTIONAL |
      Q4_IMG_TE_VALID_KV_MASK)) == 0u,
    "Q4_IMG_BLK_FLAG_* must not collide with any q4_img_format.h or DSP op flag");
Q4_IMG_STATIC_ASSERT(
    Q4_IMG_BLK_FLAGS_ALL ==
    (Q4_IMG_BLK_FLAG_X_IN_DSP_RESIDENT  +
     Q4_IMG_BLK_FLAG_X_OUT_DSP_RESIDENT +
     Q4_IMG_BLK_FLAG_ROPE_DSP_RESIDENT  +
     Q4_IMG_BLK_FLAG_ZERO_MASKED_X),
    "Q4_IMG_BLK_FLAG_* bits must be mutually distinct");

typedef struct q4_img_session_s q4_img_session_t;

/* Session runtime hooks (implemented in q4_img_dsp_main.c on cDSP, shimmed in tests_sim) */
void             q4_img_pool_dispatch(q4_img_session_t *sess, q4_work_fn_t fn, void *arg);
uint32_t         q4_img_session_n_workers(const q4_img_session_t *sess);
q4_vtcm_arena_t *q4_img_session_vtcm(q4_img_session_t *sess);
q4_dma_ctx_t    *q4_img_session_dma(q4_img_session_t *sess);
int              q4_img_session_hmx_available(const q4_img_session_t *sess);
int              q4_img_session_hmx_submit(q4_img_session_t *sess, q4_hmx_job_fn_t fn, void *arg);
int              q4_img_session_hmx_wait(q4_img_session_t *sess);
uint8_t         *q4_img_session_worker_scr(q4_img_session_t *sess, uint32_t wid);
uint32_t         q4_img_session_worker_scr_bytes(const q4_img_session_t *sess);
int              q4_img_session_should_yield(q4_img_session_t *sess);
int              q4_img_session_is_yielded(const q4_img_session_t *sess);
int              q4_img_session_yield_vtcm(q4_img_session_t *sess, uint32_t flags,
                                           uint32_t *out_released_bytes);
int              q4_img_session_resume_vtcm(q4_img_session_t *sess, uint32_t flags,
                                            uint32_t *out_locked_bytes, int32_t *out_hmx_rc);

/* =========================================================================
 * #894 4 MiB VTCM TLB Page-Safe Alignment Helpers
 * ========================================================================= */

static inline size_t q4_img_vtcm_align_va(size_t off, size_t align, uintptr_t base_va) {
    if (base_va != 0u) {
        const size_t rem = (size_t)((base_va + (uintptr_t)off) & (uintptr_t)(align - 1u));
        if (rem != 0u) off += (align - rem);
        return off;
    }
    return (off + (align - 1u)) & ~(align - 1u);
}

/* Place an HMX section of `sec_bytes` (+ `guard` bytes tail guard) strictly inside one
 * 4 MiB VTCM TLB page. Never crosses (va >> 22)! */
static inline size_t q4_img_vtcm_sec_off(size_t off, size_t sec_bytes,
                                         size_t align, size_t guard,
                                         uintptr_t base_va) {
    const uintptr_t page_sz = (uintptr_t)Q4_IMG_VTCM_PAGE_BYTES;
    off = q4_img_vtcm_align_va(off, align, base_va);
    if (base_va != 0u && sec_bytes + guard <= (size_t)page_sz) {
        const uintptr_t va_start = base_va + (uintptr_t)off;
        const uintptr_t page_off = va_start & (page_sz - 1u);
        if (page_off + (uintptr_t)sec_bytes + (uintptr_t)guard > page_sz) {
            off += (size_t)(page_sz - page_off);
            off = q4_img_vtcm_align_va(off, align, base_va);
        }
    }
    return off;
}

/* =========================================================================
 * 4 MiB TLB Page-Safe VTCM Layout Planners (Gate-2 Randomized Stress Tested)
 * ========================================================================= */

#define Q4_IMG_GEMM_MAX_M_SLOTS    48u /* up to 3072 W8A8 / 1536 BF16 tokens/batch in 12 MiB v85 VTCM */
#define Q4_IMG_GEMM_MAX_W8_M_SLOTS  8u /* up to  256 tokens/batch in 8/12 MiB VTCM (W8A16) */
#define Q4_IMG_GEMM_MAX_K_TILES    16u /* up to K=16,384 resident across full-K weight-stationary */
#define Q4_IMG_GEMM_MAX_ACT_SLOTS 192u /* max (n_k_tiles * n_m_slots) resident act crotons (v85 12 MiB) */
#define Q4_IMG_ATTN_MAX_RES_BLKS  192u /* up to 12,288 KV tokens pre-packed resident in 12 MiB v85 VTCM */

typedef struct q4_img_gemm_vtcm_layout_s {
    size_t   off_act[Q4_IMG_GEMM_MAX_ACT_SLOTS]; /* [ki * n_m_slots + mi] (4 KiB align, 8 KiB guard) */
    size_t   off_wgt[2];                         /* ping-pong HMX weight croton bank */
    size_t   off_out[2];                         /* ping-pong HMX output croton bank (n_m * 4 KiB) */
    size_t   off_bias[2];                        /* ping-pong HMX bias bank */
    size_t   off_svd_z[Q4_IMG_GEMM_MAX_W8_M_SLOTS]; /* optional fused SVD Z=X@B^T crotons */
    size_t   off_svd_a[2];                       /* optional fused SVD ping-pong A crotons */
    size_t   off_svd_out[2];                     /* optional fused SVD ping-pong Z@A^T out */
    size_t   off_svd_bias;                       /* optional fused SVD 2 KiB FP16 identity bias */
    size_t   off_vbuf[2];                        /* optional uDMA raw weight ping-pong (128B align) */
    size_t   act_slot_bytes;
    size_t   wgt_slot_bytes;
    size_t   out_slot_bytes;
    size_t   bias_slot_bytes;
    size_t   svd_z_bytes;
    size_t   svd_a_bytes;
    size_t   svd_out_bytes;
    size_t   vbuf_slot_bytes;
    uint32_t n_m_slots;        /* 1..32 (BF16/FP8) or 1..8 (W8A16) */
    uint32_t n_k_tiles;        /* 1..16 (full-K resident count for ci-outer/k0-inner) */
    uint32_t k_tile;           /* 32..2048 */
    int      use_udma;
    int      has_svd;
    size_t   hmx_end;
    size_t   total_bytes;
    int      valid;
} q4_img_gemm_vtcm_layout_t;

int q4_img_gemm_plan_vtcm_k(q4_img_gemm_vtcm_layout_t *L,
                            uintptr_t base_va, size_t budget_bytes,
                            uint32_t k_tile, uint32_t n_m_slots, uint32_t n_k_tiles,
                            int is_bf16_hf, size_t raw_slot_bytes, int want_udma,
                            uint32_t svd_rank);

int q4_img_gemm_plan_vtcm_svd(q4_img_gemm_vtcm_layout_t *L,
                              uintptr_t base_va, size_t budget_bytes,
                              uint32_t k_tile, uint32_t n_m_slots,
                              int is_bf16_hf, size_t raw_slot_bytes, int want_udma,
                              uint32_t svd_rank);

int q4_img_gemm_plan_vtcm(q4_img_gemm_vtcm_layout_t *L,
                          uintptr_t base_va, size_t budget_bytes,
                          uint32_t k_tile, uint32_t n_m_slots,
                          int is_bf16_hf, size_t raw_slot_bytes, int want_udma);

typedef struct q4_img_attn_vtcm_layout_s {
    size_t off_q_crot;         /* 2 x 8 KiB = 16 KiB  (B_q=64, head_dim=128; FP16 or U8) */
    size_t off_k_crot[2];      /* 2 x 16 KiB = 32 KiB (ping-pong B_kv=64 K^T; FP16 or S8) */
    size_t off_v_crot[2];      /* 2 x 16 KiB = 32 KiB (ping-pong B_kv=64 V FP16) */
    size_t off_s_crot;         /* 16 KiB              (FP16 8 KiB OR Sage U8xS8 16 KiB) */
    size_t off_p_crot;         /* 2 x 4 KiB = 8 KiB   (B_q=64 x B_kv=64 FP16 probs) */
    size_t off_o_crot;         /* 2 x 8 KiB = 16 KiB  (B_q=64 x head_dim=128 FP16 P*V) */
    size_t off_bias_id;        /* 2 KiB               (256 B FP16 identity bias block) */
    size_t off_bias_i8;        /* 2 KiB               (SageAttention ng=2 U8xS8 hilo bias) */
    size_t hmx_end;
    size_t total_bytes;
    int    valid;
} q4_img_attn_vtcm_layout_t;

int q4_img_attn_plan_vtcm(q4_img_attn_vtcm_layout_t *L,
                          uintptr_t base_va, size_t budget_bytes);

/* VTCM-resident O(N_kv) pre-packed K+V layout with batched double-buffered S/P/O for
 * fully overlapped HMX/HVX FlashAttention & SageAttention (<= 8,192 tokens). */
#define Q4_IMG_ATTN_MAX_BATCH_G 8u

typedef struct q4_img_attn_res_vtcm_s {
    size_t   off_q_crot;
    size_t   off_s_crot[2][Q4_IMG_ATTN_MAX_BATCH_G];
    size_t   off_p_crot[2][Q4_IMG_ATTN_MAX_BATCH_G];
    size_t   off_o_crot[2][Q4_IMG_ATTN_MAX_BATCH_G];
    size_t   off_bias_id;
    size_t   off_k_blk[Q4_IMG_ATTN_MAX_RES_BLKS];
    size_t   off_b_blk[Q4_IMG_ATTN_MAX_RES_BLKS]; /* Sage U8xS8 hilo bias (0 if !use_sage) */
    size_t   off_v_blk[Q4_IMG_ATTN_MAX_RES_BLKS];
    size_t   k_blk_bytes; /* 8192 (Sage S8) or 16384 (FP16) */
    uint32_t n_kblk;
    uint32_t batch_g;     /* 1..8 active K/V blocks per batched HMX submit */
    int      use_sage;
    size_t   hmx_end;
    size_t   total_bytes;
    int      valid;
} q4_img_attn_res_vtcm_t;

int q4_img_attn_plan_vtcm_resident(q4_img_attn_res_vtcm_t *L,
                                   uintptr_t base_va, size_t budget_bytes,
                                   uint32_t n_kblk, int use_sage);
int q4_img_attn_plan_vtcm_resident_g(q4_img_attn_res_vtcm_t *L,
                                     uintptr_t base_va, size_t budget_bytes,
                                     uint32_t n_kblk, uint32_t batch_g, int use_sage);
int q4_img_attn_plan_vtcm_resident_hd64_g(q4_img_attn_res_vtcm_t *L,
                                          uintptr_t base_va, size_t budget_bytes,
                                          uint32_t n_kblk, uint32_t batch_g, int use_sage);

/* =========================================================================
 * Core Image Engine Operations (img_gemm.c & img_attn.c)
 * ========================================================================= */

typedef struct q4_img_gemm_multi_out_s {
    q4_img_weight_ref_t w;
    uint64_t            override_scales_va64; /* 0 = compute default trailing scales VA */
    float              *y;
    uint32_t            y_stride;
    float              *y_split[3];
    uint32_t            y_split_stride;
    int                 swiglu_inplace;
    int                 gelu_approx;
    int                 accum;
    float               epilogue_mul;
} q4_img_gemm_multi_out_t;

int q4_img_gemm_run(q4_img_session_t *sess, const q4_img_gemm_params_t *p);
int q4_img_gemm_run_ex(q4_img_session_t *sess, const q4_img_gemm_params_t *p,
                       float extra_epilogue_mul);
int q4_img_gemm_run_swiglu_inplace(q4_img_session_t *sess, const q4_img_gemm_params_t *p);
int q4_img_gemm_run_gelu(q4_img_session_t *sess, const q4_img_gemm_params_t *p);
int q4_img_gemm_run_ovsc(q4_img_session_t *sess, const q4_img_gemm_params_t *p,
                         float *const y_split[3], uint32_t y_split_stride,
                         uint64_t override_scales_va64);
int q4_img_gemm_run_split3(q4_img_session_t *sess, const q4_img_gemm_params_t *p,
                           float *y0, float *y1, float *y2, uint32_t seg_n);
int q4_img_gemm_run_rowslice(q4_img_session_t *sess, const q4_img_gemm_params_t *p,
                             uint32_t row_start, uint32_t row_count,
                             float *const y_split[3], uint32_t y_split_stride,
                             int swiglu_inplace);
int q4_img_gemm_prep_rowslice_out(const q4_img_weight_ref_t *w_full,
                                  uint32_t row_start, uint32_t row_count,
                                  q4_img_gemm_multi_out_t *out);
int q4_img_gemm_run_multi(q4_img_session_t *sess, const float *X, uint32_t M,
                          const q4_img_gemm_multi_out_t *outs, uint32_t n_outs,
                          uint32_t op_flags);
int q4_img_gemm_plan_vtcm_w8a8(q4_img_gemm_vtcm_layout_t *L,
                               uintptr_t base_va, size_t budget_bytes,
                               uint32_t k_tile, uint32_t n_m64_slots, uint32_t n_k_tiles,
                               int is_g64_q8, size_t raw_slot_bytes, int want_udma);
int q4_img_gemm_select_fp8_w8a8_plan(q4_img_gemm_vtcm_layout_t *vlay,
                                     uintptr_t base_va, size_t budget_bytes,
                                     uint32_t M, uint32_t max_n_blk64, uint32_t K,
                                     int want_udma, int any_va40, int any_unaligned128,
                                     int any_swiglu, uint32_t *out_chkb,
                                     size_t *out_vbuf_blk64_bytes);
uint32_t q4_img_ocr_select_conv_m64(uintptr_t base_va, size_t budget_bytes,
                                    uint32_t k_pad128, uint32_t n_pairs, uint32_t sp_out,
                                    size_t *out_total_bytes);
int q4_img_attn_run(q4_img_session_t *sess, const q4_img_attn_params_t *p);
int q4_img_attn_run_masked(q4_img_session_t *sess, const q4_img_attn_params_t *p,
                           const uint8_t *kv_mask);
int q4_img_attn_run_ex(q4_img_session_t *sess, const q4_img_attn_params_t *p,
                       const uint8_t *kv_mask, uint32_t o_tok_stride);
int q4_img_attn_run_xattn(q4_img_session_t *sess, const q4_img_attn_params_t *p,
                          const uint8_t *kv_mask, uint32_t o_tok_stride,
                          const q4_img_xattn_cfg_t *xattn,
                          uint32_t *out_blocks_kept, uint32_t *out_blocks_total);
int q4_img_mrope_run(q4_img_session_t *sess, const q4_img_mrope_params_t *p);
int q4_img_adaln_run(q4_img_session_t *sess, const q4_img_adaln_params_t *p);
int q4_img_s3_block_run(q4_img_session_t *sess, const q4_img_s3_block_params_t *p);
int q4_img_moe_chunk_run(q4_img_session_t *sess, const q4_img_moe_chunk_params_t *p);
int q4_img_ocr_reader_run(q4_img_session_t *sess, const q4_img_ocr_reader_params_t *p);
int q4_img_video_dit_block_run(q4_img_session_t *sess, const q4_img_video_dit_params_t *p);
void q4_img_rope3d_build_grid_tables(float *cos_out, float *sin_out,
                                     uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                                     uint32_t head_dim, const uint32_t axis_pairs_opt[3],
                                     float theta);
int q4_img_rope3d_hd64_apply(q4_img_session_t *sess, float *x, const float *cos_tab,
                             const float *sin_tab, uint32_t n_tok, uint32_t n_heads,
                             int is_splithalf, int use_ref);

/* =========================================================================
 * Hand-Scheduled Hexagon v81/v79 VLIW Assembly Prototypes (hvx_img_ops_v81.S)
 * ========================================================================= */

#ifdef __hexagon__
void q4_hvx_mrope_naxis_hd128_f32_v81(float *x_f32, const float *cos_tab,
                                      const float *sin_tab, uint32_t n_tok,
                                      uint32_t n_heads);
void q4_hvx_adaln_mod_f32_v81(float *dst, const float *x,
                              const float *shift, const float *scale,
                              uint32_t d_mult32, float eps);
void q4_hvx_gate_res_add_f32_v81(float *acc, const float *gate,
                                 const float *y, uint32_t d_mult32);
void q4_hvx_fp8_e4m3_to_f16_div256_v81(const uint8_t *src_fp8,
                                       uint16_t *dst_f16,
                                       uint32_t n_elems_mult64);
void q4_hvx_vec_scale_copy_f32_v81(float *dst, const float *src,
                                   float alpha, uint32_t n_mult32);
void q4_hvx_fill_i8_bias_hilo_f32_v81(uint32_t *dst_512b, const int32_t *sum_w_32,
                                      const uint32_t *l1_w_32, float *sc_eff_32,
                                      const float *sk_f32_32, float scale_f32);
void q4_img_hmx_gemm_64x64_k_u8s8_dual_v81(const void *act_64xK_u8_vtcm,
                                           const void *wgt_Kx64_s8_vtcm,
                                           void *out_8k_vtcm,
                                           const void *bias_1k_vtcm,
                                           uint32_t k_dim);
void q4_img_hvx_fp8_e4m3_to_s8_v81(const uint8_t *src_fp8, int8_t *dst_s8,
                                   uint32_t n_elems_mult128, const uint8_t *lut_256b);
void q4_img_hvx_fp8_to_wgt_32x64_s8_v81(const uint8_t *src_r0_c0_64b,
                                        uint32_t row_stride_128b,
                                        void *dst_2k_128b,
                                        int32_t *sum_32_128b,
                                        uint32_t *l1_32_128b,
                                        const uint8_t *lut_256b);
float q4_img_hvx_quant_act_u8_tile_v81(const float *src_f32, uint8_t *dst_u8,
                                       uint32_t k_tile_mult128);
void q4_img_hmx_pack_act_64xK_u8_quad_v81(const uint8_t *src_4xK_u8,
                                          void *dst_vtcm_q,
                                          uint32_t k_dim_mult128);
void q4_img_hvx_sum_u32_vecs_v81(void *dst_128b, const void *src_base, uint32_t n_vecs);
typedef struct q4_img_attn_sm_arg_s {
    const uint8_t  *s_crot;        /* +0:  VTCM s_crot (8 KiB for Sage G=128 & FP16) */
    uint8_t        *p_crot;        /* +4:  VTCM p_crot (8 KiB) */
    const float    *sc_k_64;       /* +8:  DDR [64] FP32 key scales (128B aligned) */
    const float    *sq_64;         /* +12: DDR [64] FP32 query scales (Sage: sq_i8, FP16: sq*scale) */
    float          *m_state;       /* +16: DDR [64] FP32 online row max */
    float          *l_state;       /* +20: DDR [64] FP32 online row sum */
    float          *alpha;         /* +24: DDR [64] FP32 rescale old o_acc */
    float          *beta;          /* +28: DDR [64] FP32 scale new pv */
    const uint32_t *mask_bits_4x64;/* +32: NULL (fast path) or [n_quads*4][64] (0=valid, ~0=masked) */
    uint32_t        q0;            /* +36: starting quad index (0..15) */
    uint32_t        n_quads;       /* +40: number of quads for this worker (1..16) */
    uint32_t        qv;            /* +44: valid Q rows in this B_q=64 tile (1..64) */
} q4_img_attn_sm_arg_t;

typedef struct q4_img_rnres_out_arg_s {
    float       *dst;       /* +0:  output [d_mult32] FP32 (may alias x_in or be disjoint) */
    const float *x_in;      /* +4:  residual base [d_mult32] FP32 */
    const float *y_in;      /* +8:  post-proj input [d_mult32] FP32 */
    const float *eff_w;     /* +12: effective norm2 * tanh(gate) [d_mult32] FP32 */
    uint32_t     d_mult32;  /* +16: multiple of 32 (>= 32) */
    float        inv_d;     /* +20: 1.0f / d_mult32 */
    float        eps;       /* +24: norm epsilon */
} q4_img_rnres_out_arg_t;

void q4_img_hvx_rmsnorm_res_add_f32_v81(float *x_inout, const float *y_in,
                                        const float *eff_w, uint32_t d_mult32,
                                        float inv_d, float eps);
void q4_img_hvx_rmsnorm_res_add_out_f32_v81(const q4_img_rnres_out_arg_t *arg);
void q4_img_hvx_gate_res_add_out_f32_v81(float *dst, const float *x_in,
                                         const float *gate, const float *y,
                                         uint32_t d_mult32);
void q4_img_hvx_copy_f32_v81(float *dst, const float *src, uint32_t n_mult32);
void q4_img_hvx_zero_f32_v81(float *dst, uint32_t n_mult32);
void q4_img_hvx_qk_rmsnorm_hd128_f32_v81(float *x_inout, const float *w_128,
                                         uint32_t n_heads, float eps, uint32_t plus_one);
void q4_img_hvx_kblk_center_quant_s8_v81(const float *k_base, uint32_t k_stride_b,
                                         const float *k_mean_128, int8_t *dst_s8_64x128,
                                         float *dst_sk_64, uint32_t kv);
void q4_img_hvx_attn_oacc_slice_v81(const void *oc_half_rp0, const float *sc_v_128,
                                    const float *alpha_rows, const float *beta_rows,
                                    float *o_acc_rows, uint32_t n_rows,
                                    const float *l_state_rows, float *o_dst_base,
                                    uint32_t o_dst_stride_b);
void q4_img_hvx_attn_sm4_packp_sage_v81(const q4_img_attn_sm_arg_t *arg);
void q4_img_hvx_attn_sm4_packp_fp16_v81(const q4_img_attn_sm_arg_t *arg);
void q4_img_hvx_exp2_f16_le0_x2_v81(const uint16_t *x0_64, const uint16_t *x1_64,
                                    uint16_t *p0_64, uint16_t *p1_64);
void q4_img_hvx_fp8_sanitize_scales_f32_v81(float *dst, const float *src,
                                            float mul, uint32_t n_mult32);
float q4_img_hvx_fwht64_sign_quant_u8_v81(const float *src_f32, uint8_t *dst_u8,
                                          float *l1_tmp_f32,
                                          const uint32_t *sign_masks_64_or_null,
                                          uint32_t k_tile_mult128);
void q4_img_hvx_fwht64_sign_f32_v81(float *dst_128b, const float *src_f32,
                                    const uint32_t *sign_masks_64_or_null,
                                    uint32_t n_blocks64);
void q4_img_hvx_silu_mul_quad64_v81(float *dst_r0, uint32_t dst_stride_b,
                                    const float *up_4x64,
                                    const float *bias_64_or_null,
                                    uint32_t n_rows);
void q4_img_hmx_epi_u8s8_quad64_f32_nt_v81(const void *om_q, const float *sc_w_64,
                                           const float *sx_4, float *y_r0,
                                           uint32_t y_stride_b, uint32_t n_rows_and_flags,
                                           const float *bias_64_or_null);
void q4_img_hmx_pack_wgt_32x128_s8_strided_v81(const int8_t *src_128b,
                                               uint32_t row_stride_128b,
                                               void *dst_4k_vtcm,
                                               int32_t *sum_32_inout,
                                               uint32_t *l1_32_inout,
                                               void *l1_stage_2k_128b);
void q4_img_hvx_copy_row64_nt_v81(float *dst_128b, const float *src_128b);
void q4_hvx_rope3d_interleaved_hd64_f32_v81(float *x_f32, const float *cos_32,
                                            const float *sin_32, uint32_t n_tok,
                                            uint32_t n_heads);
void q4_hvx_rope3d_splithalf_hd64_f32_v81(float *x_f32, const float *cos_32,
                                          const float *sin_32, uint32_t n_tok,
                                          uint32_t n_heads);
void q4_img_hvx_qk_rmsnorm_hd64_f32_v81(float *x_inout, const float *w_64,
                                        uint32_t n_heads, float eps, uint32_t plus_one);
void q4_img_hvx_xattn_antidiag15_v81(const float *q_pool_8xhd, const float *k_pool_8xhd,
                                     float *out_15_f32, uint32_t hd_64_or_128, float scale);
void q4_img_hvx_gelu_approx_f32_v81(float *dst, const float *src, uint32_t n_mult32);
void q4_img_hvx_ocr_stem0_pix32_v81(float *dst32, const uint32_t *x9_bits,
                                    const float *w9x32, const float *b32);
void q4_img_hvx_ocr_dw1d_tap9_vec32_v81(float *dst32, const float *x_cur32, const float *b32,
                                        const float *const *xp9, const float *w_9c_c,
                                        uint32_t D_bytes);
void q4_img_hvx_add_i32x32_v81(void *dst_inout_128b, const void *src_128b);
void q4_img_hvx_xor80_copy64_v81(int8_t *dst64, uint8_t *src128_inout);
void q4_img_hvx_pack_hd64_q_quad_u8_v81(const uint8_t *quad_u8, uint8_t *q_crot_q);
void q4_img_fp8_s8_lut_ptr(const uint8_t **out_lut_256b);
#ifdef Q4_IMG_SIM_BUILD
void q4_img_sim_hmx_hf_32xK(const void *act_vtcm, const void *wgt_vtcm,
                            void *out_vtcm, const void *bias_vtcm, uint32_t k_dim);
void q4_img_sim_hmx_grid_hf(const void *row_tiles, const void *col_tiles,
                            void *out_tiles, const void *scales_1,
                            uint32_t dims_pack, uint32_t out_pack);
#define Q4_IMG_HMX_GEMM_32XK_HF(a, w, o, b, k) q4_img_sim_hmx_hf_32xK((a), (w), (o), (b), (k))
#define Q4_IMG_HMX_GEMM_GRID_HF(a, w, o, b, dp, op) \
    q4_img_sim_hmx_grid_hf((a), (w), (o), (b), (dp), (op))
#else
#define Q4_IMG_HMX_GEMM_32XK_HF(a, w, o, b, k) q4_hmx_gemm_32xK_hf_v81((a), (w), (o), (b), (k))
#define Q4_IMG_HMX_GEMM_GRID_HF(a, w, o, b, dp, op) \
    q4_hmx_gemm_grid_hf_v81((a), (w), (o), (b), (dp), (op))
#endif
#endif

#ifdef __cplusplus
}
#endif

#endif /* Q4_IMG_INTERNAL_H */
