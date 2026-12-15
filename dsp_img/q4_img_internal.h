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

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_IMG_MAX_WORKERS          8u
#define Q4_IMG_WORKER_SCR_BYTES     (64u * 1024u) /* 64 KiB 128B-aligned L1D/L2 DDR scratch/worker */
#define Q4_IMG_MAX_EXT_MAPS         32u
#define Q4_IMG_VTCM_PAGE_BYTES      (4u * 1024u * 1024u)
#define Q4_IMG_VTCM_HMX_GUARD_BYTES 8192u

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

typedef struct q4_img_gemm_vtcm_layout_s {
    size_t   off_act[2];       /* up to 2 M-tiles of 32 tokens (4 KiB align, 8 KiB guard) */
    size_t   off_wgt[2];       /* ping-pong HMX weight croton bank (4 KiB align, 8 KiB guard) */
    size_t   off_out[2];       /* ping-pong HMX output croton bank (2 KiB align, 8 KiB guard) */
    size_t   off_bias[2];      /* ping-pong HMX bias bank (2 KiB align, 8 KiB guard) */
    size_t   off_svd_z[2];     /* optional fused SVD Z=X@B^T crotons (4 KiB align, 8 KiB guard) */
    size_t   off_svd_a[2];     /* optional fused SVD ping-pong A crotons (4 KiB align, 8 KiB guard) */
    size_t   off_svd_out[2];   /* optional fused SVD ping-pong Z@A^T out (2 KiB align, 8 KiB guard) */
    size_t   off_svd_bias;     /* optional fused SVD 2 KiB FP16 identity bias */
    size_t   off_vbuf[2];      /* optional uDMA raw weight ping-pong (128B align) */
    size_t   act_slot_bytes;
    size_t   wgt_slot_bytes;
    size_t   out_slot_bytes;
    size_t   bias_slot_bytes;
    size_t   svd_z_bytes;
    size_t   svd_a_bytes;
    size_t   svd_out_bytes;
    size_t   vbuf_slot_bytes;
    uint32_t n_m_slots;        /* 1 or 2 */
    uint32_t k_tile;           /* 64..2048 */
    int      use_udma;
    int      has_svd;
    size_t   hmx_end;
    size_t   total_bytes;
    int      valid;
} q4_img_gemm_vtcm_layout_t;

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

/* =========================================================================
 * Core Image Engine Operations (img_gemm.c & img_attn.c)
 * ========================================================================= */

int q4_img_gemm_run(q4_img_session_t *sess, const q4_img_gemm_params_t *p);
int q4_img_attn_run(q4_img_session_t *sess, const q4_img_attn_params_t *p);
int q4_img_attn_run_masked(q4_img_session_t *sess, const q4_img_attn_params_t *p,
                           const uint8_t *kv_mask);
int q4_img_mrope_run(q4_img_session_t *sess, const q4_img_mrope_params_t *p);
int q4_img_adaln_run(q4_img_session_t *sess, const q4_img_adaln_params_t *p);
int q4_img_s3_block_run(q4_img_session_t *sess, const q4_img_s3_block_params_t *p);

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
#ifdef Q4_IMG_SIM_BUILD
void q4_img_sim_hmx_hf_32xK(const void *act_vtcm, const void *wgt_vtcm,
                            void *out_vtcm, const void *bias_vtcm, uint32_t k_dim);
#define Q4_IMG_HMX_GEMM_32XK_HF(a, w, o, b, k) q4_img_sim_hmx_hf_32xK((a), (w), (o), (b), (k))
#else
#define Q4_IMG_HMX_GEMM_32XK_HF(a, w, o, b, k) q4_hmx_gemm_32xK_hf_v81((a), (w), (o), (b), (k))
#endif
#endif

#ifdef __cplusplus
}
#endif

#endif /* Q4_IMG_INTERNAL_H */
