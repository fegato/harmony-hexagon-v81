/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr_dsp.h — Internal Host Bridge Interface to Hybrid Hexagon v81/v79 HMX
 *                Waraqa OCR Reader (libq4_img_skel.so / libq4_img_skel_v79.so).
 */

#ifndef Q4_OCR_DSP_H
#define Q4_OCR_DSP_H

#include "q4_ocr.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_ocr_dsp_ctx q4_ocr_dsp_ctx_t;

/* Non-owning read-only view of raw Reader weights inside a loaded .q4ocr file */
typedef struct q4_ocr_dsp_tensor {
    const void *data;
    const float *scales;  /* Non-NULL for Q8_ROW */
    bool        is_q8;
    uint32_t    n_rows;
    uint32_t    k_cols;
} q4_ocr_dsp_tensor_t;

typedef struct q4_ocr_dsp_enc_layer {
    const float        *norm1_w;
    const float        *norm1_b;
    const float        *norm2_w;
    const float        *norm2_b;
    q4_ocr_dsp_tensor_t in_proj_w;
    const float        *in_proj_b;
    q4_ocr_dsp_tensor_t out_proj_w;
    const float        *out_proj_b;
    q4_ocr_dsp_tensor_t lin1_w;
    const float        *lin1_b;
    q4_ocr_dsp_tensor_t lin2_w;
    const float        *lin2_b;
} q4_ocr_dsp_enc_layer_t;

typedef struct q4_ocr_dsp_model_view {
    uint32_t                     line_height;
    uint32_t                     d_model;
    uint32_t                     n_heads;
    uint32_t                     n_layers;
    uint32_t                     ffn_dim;
    uint32_t                     n_classes;
    float                        ln_eps;
    uint32_t                     stem_c[8];
    const float                 *stem0_w;
    const float                 *stem0_b;
    const int8_t                *stem_q_w[8];   /* indices 1..7 */
    const float                 *stem_q_sc[8];  /* indices 1..7 */
    const float                 *stem_q_b[8];   /* indices 1..7 */
    q4_ocr_dsp_tensor_t          proj_w;
    const float                 *proj_b;
    const float                 *pos_w_9c;      /* pre-transposed [9, D] FP32 */
    const float                 *pos_b;
    const q4_ocr_dsp_enc_layer_t *layers;       /* array of n_layers */
    const float                 *norm_w;
    const float                 *norm_b;
    q4_ocr_dsp_tensor_t          head_w;
    const float                 *head_b;
} q4_ocr_dsp_model_view_t;

q4_ocr_dsp_ctx_t *q4_ocr_dsp_create(const q4_ocr_opts_t *opts);
void              q4_ocr_dsp_destroy(q4_ocr_dsp_ctx_t *dsp);

void              q4_ocr_dsp_set_mock(q4_ocr_dsp_ctx_t *dsp,
                                      q4_ocr_dsp_mock_fn fn,
                                      void *ctx,
                                      const char *mock_backend_name);

/* Lazily open Hexagon FastRPC session and upload Reader weights once.
 * Returns true if DSP (or test mock) is ready to execute a Reader bucket. */
bool              q4_ocr_dsp_prepare(q4_ocr_dsp_ctx_t *dsp,
                                     const q4_ocr_dsp_model_view_t *model);

const char       *q4_ocr_dsp_backend_name(const q4_ocr_dsp_ctx_t *dsp);

/* Hexagon architecture normalization, fail-closed >= v79 check, v85/v81/v79 label,
 * arch-ordered FastRPC URI selection, and non-latching DSP library path configuration. */
uint32_t          q4_ocr_dsp_normalize_arch_hex(uint32_t arch_raw);
bool              q4_ocr_dsp_arch_supported(uint32_t arch_raw);
const char       *q4_ocr_dsp_arch_backend_label(uint32_t arch_raw);
size_t            q4_ocr_dsp_select_uris(uint32_t probed_arch, const char *out_uris[4]);
void              q4_ocr_dsp_configure_paths(const char *dsp_lib_dir);

typedef struct q4_ocr_dsp_io_layout {
    size_t ink_off;
    size_t ink_bytes;
    size_t vl_off;
    size_t vl_bytes;
    size_t log_off;
    size_t log_bytes;
    size_t scr_off;
    size_t scr_bytes;
    size_t total_need;
} q4_ocr_dsp_io_layout_t;

/* Compute 128B-aligned io_arena sub-buffer offsets for one DSP Reader bucket */
bool              q4_ocr_dsp_plan_io_layout(uint32_t batch_lines,
                                            uint32_t line_height,
                                            uint32_t w_pad,
                                            uint32_t d_model,
                                            uint32_t ffn_dim,
                                            uint32_t n_classes,
                                            const uint32_t stem_c_opt[8],
                                            q4_ocr_dsp_io_layout_t *out_layout);

/* Execute one width-bucketed batch on Hexagon HMX (or test mock).
 * Copies padded inks[order[0..B-1]] into reusable RPCMEM IO+scratch arena,
 * runs q4_img_dsp_ocr_reader_run(), and returns pointer to host-readable logits
 * [B, w_pad/4, n_classes] (valid until next call or destroy) plus valid_lens[B]. */
int               q4_ocr_dsp_run_bucket(q4_ocr_dsp_ctx_t *dsp,
                                        float *const *inks,
                                        const uint32_t *widths,
                                        const uint32_t *bucket_ids,
                                        uint32_t batch_lines,
                                        uint32_t w_pad,
                                        const float **out_logits,
                                        uint32_t *out_valid_lens,
                                        uint64_t *out_pcycles);

#ifdef __cplusplus
}
#endif

#endif /* Q4_OCR_DSP_H */
