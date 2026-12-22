/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_ocr.h — LP64/ILP32-identical ABI for the Hybrid Hexagon v81/v79 HMX
 *                Waraqa v1 Arabic OCR Reader (8-conv Q8 CNN stem + 6L Q8
 *                Pre-LN Transformer [D=384, FFN=1536, 6x64] + CTC head).
 *
 * Passed via FastRPC q4_img_dsp_ocr_reader_run() `in sequence<octet> params`.
 * Endianness: little-endian only.
 */

#ifndef Q4_IMG_OCR_H
#define Q4_IMG_OCR_H

#include <stddef.h>
#include <stdint.h>
#include "q4_img_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Additive OCR Reader op flags (combined with Q4_IMG_OP_FLAG_REF_C / _SAGE_INT8_QK). */
#define Q4_IMG_OCR_FLAG_POS_W_9C   (1u << 8)  /* pos_w_va is pre-transposed [9, D] FP32 */
#define Q4_IMG_OCR_FLAG_SKIP_STEM  (1u << 9)  /* ink_va already holds [B*T, fdim] post-stem */
#define Q4_IMG_OCR_FLAG_SKIP_HEAD  (1u << 10) /* Stop after final LayerNorm (writes [B*T, D] to logits_va) */

#define Q4_IMG_OCR_MAX_LAYERS      16u
#define Q4_IMG_OCR_STEM_CONVS      8u

/* Per-layer Pre-LN Transformer weights (256 B exact, LP64/ILP32 identical). */
typedef struct q4_img_ocr_enc_layer_s {
    uint64_t            norm1_w_va;      /* FP32 [D] */
    uint64_t            norm1_b_va;      /* FP32 [D] */
    uint64_t            norm2_w_va;      /* FP32 [D] */
    uint64_t            norm2_b_va;      /* FP32 [D] */
    q4_img_weight_ref_t w_in_proj;       /* Q8_ROW [3*D, D] (bias_va64 = in_proj.b) */
    uint64_t            in_proj_sc_va;   /* optional separate FP32 scales [3*D] (0 = trailing) */
    q4_img_weight_ref_t w_out_proj;      /* Q8_ROW [D, D] */
    uint64_t            out_proj_sc_va;  /* optional separate FP32 scales [D] (0 = trailing) */
    q4_img_weight_ref_t w_lin1;          /* Q8_ROW [FFN, D] */
    uint64_t            lin1_sc_va;      /* optional separate FP32 scales [FFN] (0 = trailing) */
    q4_img_weight_ref_t w_lin2;          /* Q8_ROW [D, FFN] */
    uint64_t            lin2_sc_va;      /* optional separate FP32 scales [D] (0 = trailing) */
} q4_img_ocr_enc_layer_t;

Q4_IMG_STATIC_ASSERT(sizeof(q4_img_ocr_enc_layer_t) == 256, "256B q4_img_ocr_enc_layer_t");

/* Parameters for q4_img_dsp_ocr_reader_run() (456 B exact, LP64/ILP32 identical). */
typedef struct q4_img_ocr_reader_params_s {
    uint64_t            ink_va;          /* Input FP32 [B, H, W_pad] (or [B*T, fdim] if SKIP_STEM) */
    uint64_t            valid_lens_va;   /* uint32_t [B], each in [1 .. W_pad/4] (0 => all T valid) */
    uint64_t            logits_va;       /* Output FP32 [B, W_pad/4, n_classes] (128B aligned) */
    uint64_t            scratch_va;      /* Caller-provided 128B-aligned 32-bit T1 scratch arena */
    uint64_t            scratch_bytes;
    uint64_t            stem_w_va[8];    /* [0]: FP32 [c0, 9]; [1..7]: int8 [c_out, c_in, 3, 3] */
    uint64_t            stem_sc_va[8];   /* [0]: 0; [1..7]: FP32 [c_out] */
    uint64_t            stem_b_va[8];    /* [0..7]: FP32 [c_out] */
    q4_img_weight_ref_t w_proj;          /* Q8_ROW [D, fdim] (fdim = c7 * (H/8)) */
    uint64_t            proj_sc_va;      /* optional separate FP32 scales [D] (0 = trailing) */
    uint64_t            pos_w_va;        /* FP32 [D, 9] (or [9, D] if Q4_IMG_OCR_FLAG_POS_W_9C) */
    uint64_t            pos_b_va;        /* FP32 [D] */
    uint64_t            layers_va;       /* q4_img_ocr_enc_layer_t[n_layers] */
    uint64_t            norm_w_va;       /* Final LayerNorm weight FP32 [D] */
    uint64_t            norm_b_va;       /* Final LayerNorm bias   FP32 [D] */
    q4_img_weight_ref_t w_head;          /* Q8_ROW or F32 [n_classes, D] */
    uint64_t            head_sc_va;      /* optional separate FP32 scales [n_classes] (0 = trailing) */
    uint32_t            batch_lines;     /* B >= 1 */
    uint32_t            line_height;     /* H (default 64; mult of 8) */
    uint32_t            w_pad;           /* W_pad (mult of 4; T = W_pad / 4) */
    uint32_t            d_model;         /* D (384; mult of 128) */
    uint32_t            n_heads;         /* 6 (D / n_heads == 64 or 128) */
    uint32_t            n_layers;        /* 6 (1 .. Q4_IMG_OCR_MAX_LAYERS) */
    uint32_t            ffn_dim;         /* 1536 (mult of 64) */
    uint32_t            n_classes;       /* CTC vocab size >= 1 */
    uint32_t            stem_c[8];       /* 0 => canonical {32, 64, 96, 96, 96, 128, 128, 128} */
    float               ln_eps;          /* <= 0 => 1e-5f */
    uint32_t            flags;           /* Q4_IMG_OP_FLAG_* | Q4_IMG_OCR_FLAG_* */
} q4_img_ocr_reader_params_t;

Q4_IMG_STATIC_ASSERT(sizeof(q4_img_ocr_reader_params_t) == 456, "456B q4_img_ocr_reader_params_t");

/* Compute minimum 128B-aligned scratch arena size required for q4_img_ocr_reader_run(). */
size_t q4_img_ocr_reader_scratch_bytes(uint32_t batch_lines, uint32_t line_height,
                                       uint32_t w_pad, uint32_t d_model, uint32_t ffn_dim,
                                       const uint32_t stem_c_opt[8]);

#ifdef __cplusplus
}
#endif

#endif /* Q4_IMG_OCR_H */
