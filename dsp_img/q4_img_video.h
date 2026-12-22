/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_video.h — LP64/ILP32-identical ABI for Phase 2 Video DiT Kernels on
 *                  Hexagon v81/v79:
 *                    - HVX 3D-RoPE (Temporal x Height x Width, hd=64)
 *                    - XAttention Antidiagonal Block-Sparse Attention (hd=64/128)
 *                    - Preemptible LTX-Video-2B DiT Block (W4_G64 U8xS8 HMX +
 *                      SageAttention/XAttention + Cross-Attn + Fused GELU FFN)
 *
 * Passed via FastRPC q4_img_dsp_video_dit_block_run() `in sequence<octet> params`.
 * Endianness: little-endian only.
 */

#ifndef Q4_IMG_VIDEO_H
#define Q4_IMG_VIDEO_H

#include <stddef.h>
#include <stdint.h>
#include "q4_img_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Additive Video DiT op flags (combined with Q4_IMG_OP_FLAG_REF_C / _SAGE_INT8_QK / _NORM_P1). */
#define Q4_IMG_VID_FLAG_ROPE_SPLITHALF   (1u << 8)  /* 3D-RoPE split-half (0 = interleaved pairs) */
#define Q4_IMG_VID_FLAG_FULL_D_QKNORM    (1u << 9)  /* Apply QK-RMSNorm across full D (LTX-Video-2B) */
#define Q4_IMG_VID_FLAG_CROSS_PRE_LN     (1u << 10) /* Apply affine/plain LayerNorm before Cross-Attn */
#define Q4_IMG_VID_FLAG_SKIP_CROSS_ATTN  (1u << 11) /* Skip Cross-Attn even if n_ctx > 0 */
#define Q4_IMG_VID_FLAG_XATTN_FORCE_SD   (1u << 12) /* Force-keep self-diagonal (kb==qb) + sink (kb==0) */

/* XAttention Antidiagonal Block-Sparse Attention configuration (internal & C API). */
typedef struct q4_img_xattn_cfg_s {
    float    threshold;      /* cumulative antidiag softmax mass threshold (e.g. 0.90f; <=0 => keep_ratio) */
    float    keep_ratio;     /* fraction of active KV blocks kept in (0, 1] (>=1.0 => dense exact) */
    uint32_t min_keep_blks;  /* minimum blocks kept per query block (0 => 1) */
    uint32_t flags;          /* bit 0: force-keep diagonal (kb==qb) + sink (kb==0) */
} q4_img_xattn_cfg_t;

#define Q4_IMG_XATTN_FLAG_FORCE_DIAG_SINK (1u << 0)

/* Parameters for q4_img_dsp_video_dit_block_run() (688 B exact, LP64/ILP32 identical). */
typedef struct q4_img_video_dit_params_s {
    /* 16 x uint64_t = 128 B */
    uint64_t            x_va;            /* Video tokens FP32 [n_vid, D] in/out (128B aligned) */
    uint64_t            ctx_va;          /* Optional text conditioning FP32 [n_ctx, ctx_dim] */
    uint64_t            ctx_mask_va;     /* Optional uint8_t[n_ctx] (1=valid, 0=pad) */
    uint64_t            mod_va;          /* 6-chunk FP32 AdaLN-Zero [6, D]: shift/scale/gate x (msa,mlp) */
    uint64_t            cos_va;          /* Optional precomputed 3D-RoPE cos FP32 [n_vid, hd/2] */
    uint64_t            sin_va;          /* Optional precomputed 3D-RoPE sin FP32 [n_vid, hd/2] */
    uint64_t            scratch_va;      /* Caller-provided 128B-aligned 32-bit T1 scratch arena */
    uint64_t            scratch_bytes;
    uint64_t            sa_q_norm_va;    /* Optional Self-Attn Q RMSNorm weight ([hd] or [D]) */
    uint64_t            sa_k_norm_va;    /* Optional Self-Attn K RMSNorm weight ([hd] or [D]) */
    uint64_t            ca_q_norm_va;    /* Optional Cross-Attn Q RMSNorm weight ([hd] or [D]) */
    uint64_t            ca_k_norm_va;    /* Optional Cross-Attn K RMSNorm weight ([hd] or [D]) */
    uint64_t            ca_norm_w_va;    /* Optional Cross-Attn pre-LN weight FP32 [D] */
    uint64_t            ca_norm_b_va;    /* Optional Cross-Attn pre-LN bias   FP32 [D] */
    uint64_t            xattn_stats_va;  /* Optional uint32_t[2] out: {blocks_kept, blocks_total} */
    uint64_t            reserved_va0;

    /* 10 x q4_img_weight_ref_t (48 B each) = 480 B */
    q4_img_weight_ref_t w_sa_q;          /* [D, D] (W4_G64 / Q8_G64 / Q8_ROW / FP8 / BF16 / F32) */
    q4_img_weight_ref_t w_sa_k;          /* [D, D] */
    q4_img_weight_ref_t w_sa_v;          /* [D, D] */
    q4_img_weight_ref_t w_sa_o;          /* [D, D] */
    q4_img_weight_ref_t w_ca_q;          /* [D, D] */
    q4_img_weight_ref_t w_ca_k;          /* [D, ctx_dim] */
    q4_img_weight_ref_t w_ca_v;          /* [D, ctx_dim] */
    q4_img_weight_ref_t w_ca_o;          /* [D, D] */
    q4_img_weight_ref_t w_ff_in;         /* [ffn_dim, D] (executed w/ L1D-fused gelu_approx!) */
    q4_img_weight_ref_t w_ff_out;        /* [D, ffn_dim] */

    /* 20 x 4 B = 80 B */
    uint32_t            n_vid;           /* Video token count S (e.g. 3,510 for 480p 65f) */
    uint32_t            n_ctx;           /* Text token count (0 => skip cross-attention) */
    uint32_t            hidden_size;     /* D (2048 for LTX-Video-2B; mult of 64) */
    uint32_t            ctx_dim;         /* Cross-attn K/V input dim (0 => hidden_size) */
    uint32_t            n_heads;         /* 32 for LTX-Video-2B (D / head_dim) */
    uint32_t            head_dim;        /* 64 (LTX-Video-2B) or 128 */
    uint32_t            ffn_dim;         /* 8192 for LTX-Video-2B (mult of 64) */
    uint32_t            grid_t;          /* 3D-RoPE temporal patches (used if cos_va == 0) */
    uint32_t            grid_h;          /* 3D-RoPE height patches   (used if cos_va == 0) */
    uint32_t            grid_w;          /* 3D-RoPE width patches    (used if cos_va == 0) */
    uint32_t            axis_pairs[3];   /* Pairs for (T, H, W); 0 => default balanced split */
    float               rope_theta;      /* <= 0 => 10000.0f */
    float               norm_eps;        /* <= 0 => 1e-6f */
    float               xattn_threshold; /* <= 0 => use xattn_keep_ratio */
    float               xattn_keep_ratio;/* <= 0 or >= 1.0 => dense; (0,1) => XAttention sparse */
    uint32_t            xattn_min_keep;  /* min KV blocks kept per query block (0 => 1) */
    uint32_t            flags;           /* Q4_IMG_OP_FLAG_* | Q4_IMG_VID_FLAG_* */
    uint32_t            reserved_u32;
} q4_img_video_dit_params_t;

Q4_IMG_STATIC_ASSERT(sizeof(q4_img_video_dit_params_t) == 688, "688B q4_img_video_dit_params_t");

/* Minimum 128B-aligned scratch arena size required for q4_img_video_dit_block_run(). */
size_t q4_img_video_dit_scratch_bytes(uint32_t n_vid, uint32_t n_ctx, uint32_t hidden_size,
                                      uint32_t ffn_dim, uint32_t head_dim, int synth_rope);

#ifdef __cplusplus
}
#endif

#endif /* Q4_IMG_VIDEO_H */
