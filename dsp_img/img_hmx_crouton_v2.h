/* SPDX-License-Identifier: Apache-2.0
 *
 * img_hmx_crouton_v2.h — Hexagon v81/v79 Direct uDMA -> VTCM wgt_crot HMX GEMM
 *                        Interface for Q4_HMX_CROTON_V2 (Q4C2) Weights.
 *
 * Zero-vbuf VTCM planner (doubles M-tile 64 -> 128+ vs legacy vbuf staging!),
 * zero HVX weight-pack cycles for S8_CHAINED / S8_G64, and zero-transpose
 * pre-croutonized W4_G64_CROT + fused SVD-r32/64/128 low-rank branch.
 */

#ifndef IMG_HMX_CROTON_V2_H
#define IMG_HMX_CROTON_V2_H

#include <stddef.h>
#include <stdint.h>
#include "q4_hmx_crouton_v2.h"
#include "q4_img_internal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Direct-uDMA Zero-vbuf #894 4 MiB TLB Page-Safe VTCM Layout for Q4_HMX_CROTON_V2.
 * Notice: NO off_vbuf[2] needed for S8_CHAINED / S8_G64 because uDMA writes
 * directly into off_wgt[0..1] and off_bias[0..1], freeing up to 2 MiB VTCM
 * and doubling the resident M-tile (64 -> 128+)! */
typedef struct q4_img_cv2_vtcm_layout_s {
    size_t   off_act[Q4_IMG_GEMM_MAX_ACT_SLOTS]; /* [ki * n_m64 + mi], 4 KiB align, 8 KiB guard */
    size_t   off_wgt[2];                         /* ping-pong HMX wgt_crot (direct uDMA target!) */
    size_t   off_out[2];                         /* ping-pong HMX out_crot (n_m64 * ng * 8 KiB) */
    size_t   off_bias[2];                        /* ping-pong HMX bias_buf (direct uDMA target!) */
    size_t   off_w4_raw[2];                      /* optional W4_G64_CROT 2 KiB/group nibble buffer */
    size_t   act_slot_bytes;
    size_t   wgt_slot_bytes;
    size_t   out_slot_bytes;
    size_t   bias_slot_bytes;
    size_t   w4_raw_slot_bytes;
    uint32_t n_m64_slots;                        /* 1..48 (each slot = 64 rows; M_tile = n_m64 * 64) */
    uint32_t n_k_tiles;                          /* 1..16 */
    uint32_t k_tile;                             /* 128..6144 (S8_CHAINED) or 256..1024 (G64/W4) */
    int      zero_vbuf;                          /* 1 when direct uDMA -> wgt_crot (0 vbuf!) */
    size_t   hmx_end;
    size_t   total_bytes;
    int      valid;
} q4_img_cv2_vtcm_layout_t;

/* Execution parameters for q4_img_crouton_v2_gemm_run() */
typedef struct q4_img_cv2_gemm_params_s {
    uint64_t blob_va64;       /* 128B-aligned VA of Q4C2 blob (32-bit T1 or 40-bit dma40) */
    uint64_t blob_bytes;      /* total valid byte capacity at blob_va64 */
    uint64_t bias_ddr_va64;   /* optional FP32 additive bias[N] (0 if none, 32-bit T1 VA) */
    uint64_t x_va;            /* input  FP32 [M, K] (128B aligned, 32-bit T1 VA) */
    uint64_t y_va;            /* output FP32 [M, y_stride] (128B aligned, 32-bit T1 VA) */
    uint32_t m_tokens;        /* M >= 1 */
    uint32_t y_stride;        /* >= N (0 => N) */
    uint32_t is_va40;         /* 1 = blob_va64 uses 40-bit dma40 uDMA, 0 = 32-bit VA */
    uint32_t op_flags;        /* Q4_IMG_OP_FLAG_REF_C | Q4_IMG_OP_FLAG_ACCUM_Y */
    float    epilogue_mul;    /* 0.0f or 1.0f => identity; else scale factor */
} q4_img_cv2_gemm_params_t;

/* Runtime diagnostics returned optionally by q4_img_crouton_v2_gemm_run() */
typedef struct q4_img_cv2_stats_s {
    uint32_t m_tile_rows;     /* Resident M-tile rows (= n_m64_slots * 64) */
    uint32_t k_tile_cols;     /* Active K-tile width */
    uint32_t vbuf_bytes;      /* 0 for direct uDMA -> wgt_crot! */
    uint32_t vtcm_used_bytes; /* Total VTCM footprint */
    uint32_t dma_transfers;   /* Count of direct uDMA weight transfers */
    uint32_t used_direct_dma; /* 1 when uDMA wrote straight to wgt_crot */
} q4_img_cv2_stats_t;

int q4_img_cv2_plan_vtcm(q4_img_cv2_vtcm_layout_t *L,
                         uintptr_t base_va, size_t budget_bytes,
                         uint32_t fmt, uint32_t k_tile,
                         uint32_t n_m64_slots, uint32_t n_k_tiles);

int q4_img_cv2_select_plan(q4_img_cv2_vtcm_layout_t *L,
                           uintptr_t base_va, size_t budget_bytes,
                           uint32_t fmt, uint32_t M, uint32_t K, uint32_t hdr_k_tile);

int q4_img_crouton_v2_gemm_run(q4_img_session_t *sess,
                               const q4_img_cv2_gemm_params_t *p,
                               q4_img_cv2_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* IMG_HMX_CROTON_V2_H */
