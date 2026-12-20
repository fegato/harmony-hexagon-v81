/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_ocr.h — Bare-Metal ARM64 I8MM/SDOT/NEON Waraqa v1 Arabic OCR Engine
 *
 * Zero external runtime dependencies (no onnxruntime, no OpenCV, no pyclipper).
 * Runs entirely on Oryon/ARM64 CPU (< 40 MB RSS) so Hexagon NPU LLM sessions
 * stay resident without unloading.
 */

#ifndef Q4_OCR_H
#define Q4_OCR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Status Codes & CPU Backend Flags
 * ========================================================================= */

#define Q4_OCR_OK          0
#define Q4_OCR_ERR_ARG    -1
#define Q4_OCR_ERR_IO     -2
#define Q4_OCR_ERR_FORMAT -3
#define Q4_OCR_ERR_OOM    -4
#define Q4_OCR_ERR_UNSUP  -5

typedef enum q4_ocr_backend {
    Q4_OCR_BACKEND_SCALAR     = 0,
    Q4_OCR_BACKEND_ARM64_SDOT = 1,
    Q4_OCR_BACKEND_ARM64_I8MM = 2
} q4_ocr_backend_t;

typedef struct q4_ocr_box {
    float x0;
    float y0;
    float x1;
    float y1;
} q4_ocr_box_t;

typedef struct q4_ocr_line_result {
    char        *text;       /* heap UTF-8 logical reading order (caller/destroy frees) */
    char        *visual;     /* heap UTF-8 visual order */
    float        conf;       /* mean peak character probability [0..1] */
    q4_ocr_box_t box;        /* axis-aligned box in original page pixels */
} q4_ocr_line_result_t;

typedef struct q4_ocr_page_result {
    char                 *text;       /* newline-joined logical page text */
    q4_ocr_line_result_t *lines;      /* ordered line array */
    uint32_t              n_lines;
    int32_t               rotation;   /* applied CCW rotation in degrees (0, 90, 270) */
    double                elapsed_ms;
    const char           *backend;    /* "arm64_i8mm", "arm64_sdot", "cpu_scalar" */
} q4_ocr_page_result_t;

typedef struct q4_ocr_profile {
    double   init_sha_ms;
    double   init_pack_ms;
    double   db_ms;
    double   db_post_ms;
    double   cc_ms;
    double   stem_ms;
    double   xformer_ms;
    uint32_t n_lines;
} q4_ocr_profile_t;

typedef enum q4_ocr_act {
    Q4_OCR_ACT_NONE             = 0,
    Q4_OCR_ACT_RELU             = 1,
    Q4_OCR_ACT_SIGMOID          = 2,
    Q4_OCR_ACT_HARDSIGMOID      = 3,
    Q4_OCR_ACT_HARDSWISH_AFFINE = 4,
    Q4_OCR_ACT_GELU             = 5
} q4_ocr_act_t;

typedef struct q4_ocr_engine q4_ocr_engine_t;

/* =========================================================================
 * Public Engine Lifecycle & Recognition API
 * ========================================================================= */

int  q4_ocr_init(const char *q4ocr_path, int32_t num_threads, q4_ocr_engine_t **out_eng);
void q4_ocr_destroy(q4_ocr_engine_t *eng);
void q4_ocr_get_last_profile(const q4_ocr_engine_t *eng, q4_ocr_profile_t *out_prof);
const char *q4_ocr_backend_name(q4_ocr_backend_t b);
q4_ocr_backend_t q4_ocr_detect_cpu_backend(void);

int  q4_ocr_recognize_page_rgba(q4_ocr_engine_t *eng,
                                const uint8_t *rgba,
                                uint32_t width,
                                uint32_t height,
                                bool auto_orient,
                                q4_ocr_page_result_t *out_page);

int  q4_ocr_recognize_line_rgba(q4_ocr_engine_t *eng,
                                const uint8_t *rgba,
                                uint32_t width,
                                uint32_t height,
                                q4_ocr_line_result_t *out_line,
                                double *out_elapsed_ms);

void q4_ocr_page_result_free(q4_ocr_page_result_t *res);
void q4_ocr_line_result_free(q4_ocr_line_result_t *res);

/* JSON formatters matching frozen JNI WaraqaNativeBridge contract */
char *q4_ocr_format_page_json(const q4_ocr_page_result_t *page);
char *q4_ocr_format_line_json(const q4_ocr_line_result_t *line,
                              double elapsed_ms,
                              const char *backend);

/* =========================================================================
 * Thread Pool & Timing (q4_ocr_math.c)
 * ========================================================================= */

typedef struct q4_ocr_tpool q4_ocr_tpool_t;
typedef void (*q4_ocr_par_fn)(void *arg, uint32_t tid, uint32_t n_threads);
typedef void (*q4_ocr_dyn_fn)(void *arg, uint32_t task_idx);

q4_ocr_tpool_t *q4_ocr_tpool_create(uint32_t num_threads);
void            q4_ocr_tpool_destroy(q4_ocr_tpool_t *pool);
uint32_t        q4_ocr_tpool_size(const q4_ocr_tpool_t *pool);
void            q4_ocr_tpool_run(q4_ocr_tpool_t *pool, uint32_t n_tasks, q4_ocr_par_fn fn, void *arg);
void            q4_ocr_tpool_run_dyn(q4_ocr_tpool_t *pool, uint32_t n_tasks, q4_ocr_dyn_fn fn, void *arg);
uint64_t        q4_ocr_now_ns(void);

/* =========================================================================
 * Hand-Written ARM64 Assembly Microkernels (asm/ocr_gemm_aarch64.S)
 * ========================================================================= */

#if defined(__aarch64__)
void q4ocr_gemm_i8_smmla_aarch64(const int8_t *a_pack,
                                 const int8_t *b_pack,
                                 float *c_out,
                                 uint32_t k_blocks8,
                                 size_t ldc_floats,
                                 const float *a_scales,
                                 const float *b_scales,
                                 const float *bias_opt);

void q4ocr_gemm_i8_sdot_aarch64(const int8_t *a_pack,
                                const int8_t *b_pack,
                                float *c_out,
                                uint32_t k_blocks4,
                                size_t ldc_floats,
                                const float *a_scales,
                                const float *b_scales,
                                const float *bias_opt);

void q4ocr_sha256_blocks_arm64(uint32_t state[8],
                               const uint8_t *data,
                               size_t nblocks,
                               const uint32_t k_tbl[64]);
#endif

/* =========================================================================
 * Core Math & Neural Ops (q4_ocr_math.c)
 * ========================================================================= */

/* Pre-pack Q8_ROW [N, K] weight matrix once at init for zero-repack SMMLA/SDOT */
size_t q4_ocr_q8_packed_bytes(q4_ocr_backend_t backend, uint32_t N, uint32_t K);
void   q4_ocr_q8_pack_weights(q4_ocr_backend_t backend,
                              const int8_t *B_i8,
                              uint32_t N,
                              uint32_t K,
                              int8_t *dst_packed);

/* Extended Q8_ROW GEMM with pre-packed B, reusable scratch, fused act & residual add */
int  q4_ocr_gemm_i8_f32_ex(q4_ocr_tpool_t *pool,
                           q4_ocr_backend_t backend,
                           const float *A_f32,
                           const int8_t *B_i8,
                           const int8_t *B_packed_opt,
                           const float *b_scales,
                           const float *b_scales_pad_opt,
                           const float *bias_opt,
                           float *C_f32,
                           uint32_t M,
                           uint32_t N,
                           uint32_t K,
                           size_t ldc,
                           q4_ocr_act_t act,
                           bool add_to_c,
                           int8_t *a_scratch_opt,
                           size_t a_scratch_bytes,
                           float *asc_scratch_opt,
                           uint32_t asc_scratch_cap);

/* Dynamic per-row FP32->INT8 quantization + Q8_ROW GEMM:
 *   C[m, n] = sum_k A_f32[m, k] * (B_i8[n, k] * b_scales[n]) + bias[n] */
int  q4_ocr_gemm_i8_f32(q4_ocr_tpool_t *pool,
                        q4_ocr_backend_t backend,
                        const float *A_f32,
                        const int8_t *B_i8,
                        const float *b_scales,
                        const float *bias_opt,
                        float *C_f32,
                        uint32_t M,
                        uint32_t N,
                        uint32_t K,
                        size_t ldc);

/* Exact FP32 GEMM: C[m, n] = sum_k A[m, k] * B[n, k] + bias[n] */
void q4_ocr_gemm_f32(q4_ocr_tpool_t *pool,
                     const float *A,
                     const float *B,
                     const float *bias_opt,
                     float *C,
                     uint32_t M,
                     uint32_t N,
                     uint32_t K,
                     size_t ldc);

/* Fused multi-threaded NCHW Conv2d with optional pre-packed Q8 weights, act & residual add */
int  q4_ocr_conv2d_ex(q4_ocr_tpool_t *pool,
                      q4_ocr_backend_t backend,
                      const float *in_nchw,
                      uint32_t C_in, uint32_t H_in, uint32_t W_in,
                      const void *w_data, bool w_is_q8,
                      const int8_t *w_packed_opt,
                      const float *w_scales_opt,
                      const float *w_scales_pad_opt,
                      const float *bias_opt,
                      uint32_t C_out, uint32_t kH, uint32_t kW,
                      uint32_t stride_h, uint32_t stride_w,
                      uint32_t pad_h, uint32_t pad_w,
                      uint32_t groups,
                      q4_ocr_act_t act, float act_p0, float act_p1,
                      const float *res_add_opt,
                      float *out_nchw,
                      uint32_t *out_H, uint32_t *out_W);

/* General NCHW Conv2d (groups >= 1, stride_h/w, pad_h/w, Q8_ROW or FP32 weights) */
int  q4_ocr_conv2d(q4_ocr_tpool_t *pool,
                   q4_ocr_backend_t backend,
                   const float *in_nchw,
                   uint32_t C_in, uint32_t H_in, uint32_t W_in,
                   const void *w_data, bool w_is_q8,
                   const float *w_scales_opt,
                   const float *bias_opt,
                   uint32_t C_out, uint32_t kH, uint32_t kW,
                   uint32_t stride_h, uint32_t stride_w,
                   uint32_t pad_h, uint32_t pad_w,
                   uint32_t groups,
                   float *out_nchw,
                   uint32_t *out_H, uint32_t *out_W);

/* Multi-threaded NEON ConvTranspose2d with fused activation */
int  q4_ocr_conv_transpose2d_ex(q4_ocr_tpool_t *pool,
                                const float *in_nchw,
                                uint32_t C_in, uint32_t H_in, uint32_t W_in,
                                const void *w_data, bool w_is_q8,
                                const float *w_scales_opt,
                                const float *bias_opt,
                                uint32_t C_out, uint32_t kH, uint32_t kW,
                                uint32_t stride_h, uint32_t stride_w,
                                uint32_t pad_h, uint32_t pad_w,
                                q4_ocr_act_t act, float act_p0, float act_p1,
                                float *out_nchw,
                                uint32_t *out_H, uint32_t *out_W);

/* General NCHW ConvTranspose2d (for DBNet upsampling heads, stride=2 k=2) */
int  q4_ocr_conv_transpose2d(const float *in_nchw,
                             uint32_t C_in, uint32_t H_in, uint32_t W_in,
                             const void *w_data, bool w_is_q8,
                             const float *w_scales_opt,
                             const float *bias_opt,
                             uint32_t C_out, uint32_t kH, uint32_t kW,
                             uint32_t stride_h, uint32_t stride_w,
                             uint32_t pad_h, uint32_t pad_w,
                             float *out_nchw,
                             uint32_t *out_H, uint32_t *out_W);

/* Depthwise Conv1d over [T, C] row-major (e.g. Waraqa pos Conv1d k=9 pad=4) */
void q4_ocr_dw_conv1d_k9_add(const float *x_tc,
                             const float *w_c9,
                             const float *b_c,
                             float *y_tc,
                             uint32_t T,
                             uint32_t C);

/* Multi-threaded contiguous-NEON Depthwise Conv1d over pre-transposed w_9c[9, C] */
void q4_ocr_dw_conv1d_k9_add_fast(q4_ocr_tpool_t *pool,
                                  const float *x_tc,
                                  const float *w_9c,
                                  const float *b_c,
                                  float *y_tc,
                                  uint32_t T,
                                  uint32_t C);

/* Vectorized & multi-threaded activations & normalizations */
void q4_ocr_gelu_inplace(float *x, size_t n);
void q4_ocr_gelu_inplace_par(q4_ocr_tpool_t *pool, float *x, size_t n);
void q4_ocr_apply_act_inplace(float *x, size_t n, q4_ocr_act_t act, float p0, float p1);
void q4_ocr_apply_act_par(q4_ocr_tpool_t *pool, float *x, size_t n, q4_ocr_act_t act, float p0, float p1);
void q4_ocr_relu_inplace(float *x, size_t n);
void q4_ocr_hardsigmoid_inplace(float *x, size_t n);
void q4_ocr_hardswish_inplace(float *x, size_t n);
void q4_ocr_sigmoid_inplace(float *x, size_t n);
void q4_ocr_layernorm_rows(const float *x,
                           const float *gamma,
                           const float *beta,
                           float *y,
                           uint32_t rows,
                           uint32_t dim,
                           float eps);
void q4_ocr_layernorm_rows_par(q4_ocr_tpool_t *pool,
                               const float *x,
                               const float *gamma,
                               const float *beta,
                               float *y,
                               uint32_t rows,
                               uint32_t dim,
                               float eps);
void q4_ocr_fast_exp_vec(const float *in, float *out, size_t n);
void q4_ocr_softmax_rows(float *x, uint32_t rows, uint32_t cols);
void q4_ocr_global_avg_pool_nchw(const float *x, float *y, uint32_t C, uint32_t H, uint32_t W);
void q4_ocr_channel_scale_nchw(float *x, const float *scale, uint32_t C, uint32_t H, uint32_t W);
void q4_ocr_resize_nearest_2x_nchw(const float *in_nchw,
                                   float *out_nchw,
                                   uint32_t C,
                                   uint32_t H,
                                   uint32_t W,
                                   uint32_t out_H,
                                   uint32_t out_W);
void q4_ocr_batchnorm_nchw(float *x,
                           const float *gamma,
                           const float *beta,
                           const float *mean,
                           const float *var,
                           uint32_t C,
                           uint32_t H,
                           uint32_t W,
                           float eps);

/* SHA-256 verification helper */
void q4_ocr_sha256(const uint8_t *data, size_t len, uint8_t out_digest[32]);

/* =========================================================================
 * BiDi Visual-to-Logical Reconstruction (q4_ocr_bidi.c, exact bidi.py port)
 * ========================================================================= */

char *q4_ocr_bidi_logical_from_visual(const char *visual_utf8);
char *q4_ocr_bidi_visual_from_logical(const char *logical_utf8, int base_level);

/* =========================================================================
 * RTL / Two-Page Spread / Multi-Column Line Ordering (q4_ocr_order.c)
 * ========================================================================= */

int q4_ocr_order_lines(const q4_ocr_box_t *boxes,
                       uint32_t n_boxes,
                       float page_w,
                       float page_h,
                       uint32_t *out_order);

/* =========================================================================
 * Image Processing & Zero-Dep PNG Decoder (q4_ocr_img.c)
 * ========================================================================= */

int  q4_ocr_decode_png_mem(const uint8_t *png_bytes,
                           size_t png_len,
                           uint8_t **out_rgba,
                           uint32_t *out_w,
                           uint32_t *out_h);
int  q4_ocr_decode_png_file(const char *path,
                            uint8_t **out_rgba,
                            uint32_t *out_w,
                            uint32_t *out_h);

void q4_ocr_rgba_to_gray(const uint8_t *rgba, uint32_t w, uint32_t h, uint8_t *out_gray);
void q4_ocr_rotate_gray_90ccw(const uint8_t *src, uint32_t w, uint32_t h, uint8_t *dst);
void q4_ocr_rotate_gray_90cw(const uint8_t *src, uint32_t w, uint32_t h, uint8_t *dst);
void q4_ocr_resize_u8_linear(const uint8_t *src, uint32_t sw, uint32_t sh,
                             uint8_t *dst, uint32_t dw, uint32_t dh);
void q4_ocr_resize_u8_cubic(const uint8_t *src, uint32_t sw, uint32_t sh,
                            uint8_t *dst, uint32_t dw, uint32_t dh);
void q4_ocr_resize_u8_area(const uint8_t *src, uint32_t sw, uint32_t sh,
                           uint8_t *dst, uint32_t dw, uint32_t dh);

int  q4_ocr_normalize_contrast(const uint8_t *gray, uint32_t w, uint32_t h,
                               bool gentle, uint8_t *out_gray);
int  q4_ocr_scale_to_height(const uint8_t *gray, uint32_t w, uint32_t h,
                            uint32_t line_height, uint32_t max_width,
                            float **out_ink_f32, uint32_t *out_w);

/* Line cropping from a single-line or multi-line grayscale image (exact ocr.py) */
typedef struct q4_ocr_gray_crop {
    uint8_t     *gray;
    uint32_t     w;
    uint32_t     h;
    q4_ocr_box_t box;
} q4_ocr_gray_crop_t;

int  q4_ocr_extract_line_crops(const uint8_t *gray, uint32_t w, uint32_t h,
                               bool split,
                               const q4_ocr_box_t *finder_boxes, uint32_t n_finder_boxes,
                               q4_ocr_gray_crop_t **out_crops, uint32_t *out_n_crops);
void q4_ocr_free_gray_crops(q4_ocr_gray_crop_t *crops, uint32_t n_crops);

/* =========================================================================
 * DBNet Probability Map Post-Processing (q4_ocr_dbnet.c)
 * ========================================================================= */

typedef struct q4_ocr_db_settings {
    uint32_t long_side;
    float    threshold;
    float    box_threshold;
    float    unclip_ratio;
    uint32_t max_candidates;
    float    min_size;
} q4_ocr_db_settings_t;

void q4_ocr_db_settings_default(q4_ocr_db_settings_t *s);
int  q4_ocr_db_boxes_from_map(const float *prob,
                              uint32_t map_w,
                              uint32_t map_h,
                              uint32_t orig_w,
                              uint32_t orig_h,
                              const q4_ocr_db_settings_t *settings,
                              q4_ocr_box_t **out_boxes,
                              uint32_t *out_n_boxes);

#ifdef __cplusplus
}
#endif

#endif /* Q4_OCR_H */
