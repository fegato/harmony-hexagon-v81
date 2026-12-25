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

#include "q4_ocr_charlm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Status Codes & CPU Backend Flags
 * ========================================================================= */

#define Q4_OCR_OK             0
#define Q4_OCR_ERR_ARG       -1
#define Q4_OCR_ERR_IO        -2
#define Q4_OCR_ERR_FORMAT    -3
#define Q4_OCR_ERR_OOM       -4
#define Q4_OCR_ERR_UNSUP     -5
#define Q4_OCR_ERR_PREEMPTED (-14) /* Matches dsp_img Q4_IMG_ERR_PREEMPTED */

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
    int32_t               rotation;   /* applied CCW rotation in degrees (0, 90, 180, 270) */
    double                elapsed_ms;
    const char           *backend;    /* "arm64_i8mm", "arm64_sdot", "cpu_scalar" */
} q4_ocr_page_result_t;

typedef enum q4_ocr_dsp_mode {
    Q4_OCR_DSP_AUTO = 0, /* Route Reader to Hexagon HMX when available & n_lines >= dsp_min_lines */
    Q4_OCR_DSP_ON   = 1, /* Always prefer Hexagon HMX (fail-closed fallback to CPU on error/preempt) */
    Q4_OCR_DSP_OFF  = 2  /* Force ARM64 I8MM/SDOT CPU Reader */
} q4_ocr_dsp_mode_t;

typedef struct q4_ocr_opts {
    int32_t           num_threads;       /* CPU worker threads (<= 0 => 4) */
    q4_ocr_dsp_mode_t dsp_mode;          /* Default Q4_OCR_DSP_AUTO */
    uint32_t          dsp_min_lines;     /* Auto-routing line threshold (default 4) */
    bool              dsp_use_fp16_attn; /* false => SageAttention INT8 QK; true => FP16 FlashAttn */
    const char       *dsp_lib_dir;       /* Optional dir holding libq4_img_skel[_v79].so */
    bool              normalize_uthmani; /* Opt-in Uthmani -> Imla'i normalizer (default false!) */
    bool              enable_charlm;     /* Opt-in Phase-2 CharLM6 beam search (default false!) */
    const char       *charlm_path;       /* Optional standalone Q4CLM601 trailer file path */
    float             charlm_alpha;      /* CharLM6 shallow-fusion weight (default 0.09f; <0 => trailer default) */
    float             charlm_beta;       /* Character insertion bonus (default 0.0f) */
    uint32_t          charlm_beam_width; /* CTC prefix beam width B (default 8, 1..32) */
    uint32_t          charlm_top_k;      /* Top-K non-blank CTC candidates per frame (default 8, 1..32) */
    float             charlm_conf_mean_thr; /* Gate: skip beam when greedy mean>=thr & min>=min_thr (default 0.96f; >=1 always run) */
    float             charlm_conf_min_thr;  /* Gate: min-char conf threshold (default 0.78f) */
} q4_ocr_opts_t;

typedef struct q4_ocr_profile {
    double      init_sha_ms;
    double      init_pack_ms;
    double      db_ms;
    double      db_post_ms;
    double      cc_ms;
    double      stem_ms;
    double      xformer_ms;
    uint32_t    n_lines;
    uint64_t    dsp_pcycles;
    const char *read_backend;
    uint32_t    n_dsp_buckets;
    uint32_t    n_dsp_fallbacks;
    int32_t     last_dsp_rc;
} q4_ocr_profile_t;

typedef struct q4_ocr_stats {
    const char *read_backend;     /* "hexagon_v85_hmx", "hexagon_v81_hmx", "hexagon_v79_hmx", "arm64_i8mm", "arm64_sdot", "cpu_scalar" */
    uint64_t    dsp_pcycles;      /* Hexagon cDSP pcycles across Reader buckets (0 if CPU) */
    double      detect_ms;        /* DBNet + post-processing ms */
    double      read_ms;          /* Reader (stem + Transformer + CTC) ms */
    uint32_t    n_lines;          /* Recognized lines on last page/snippet */
    uint32_t    n_dsp_buckets;    /* Number of DSP buckets executed on last call */
    uint32_t    n_dsp_fallbacks;  /* Number of buckets that fell back to CPU */
    int32_t     last_dsp_rc;      /* 0 on success, -14 on Q4_OCR_ERR_PREEMPTED, etc. */
} q4_ocr_stats_t;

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
 * Q4OCR001 Binary Container ABI & Pure Header/Descriptor Validators
 * ========================================================================= */

#define Q4OCR_MAGIC_STR          "Q4OCR001"
#define Q4OCR_VERSION_1          1u
#define Q4OCR_FLAG_HAS_READER    (1u << 0)
#define Q4OCR_FLAG_HAS_DBNET     (1u << 1)
#define Q4OCR_FLAG_HAS_SHA256    (1u << 2)
#define Q4OCR_FLAG_HAS_CHARLM6   (1u << 3)
#define Q4OCR_SHA256_BYTES       32u

#define Q4OCR_DTYPE_FP32         0u
#define Q4OCR_DTYPE_Q8_ROW       1u

#define Q4OCR_DB_CONV2D          1u
#define Q4OCR_DB_CONV_TRANSPOSE  2u
#define Q4OCR_DB_GAP             3u
#define Q4OCR_DB_MUL_CH          4u
#define Q4OCR_DB_ADD             5u
#define Q4OCR_DB_RESIZE_NEAREST  6u
#define Q4OCR_DB_CONCAT          7u

typedef struct q4ocr_header {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t total_file_bytes;

    uint32_t line_height;
    uint32_t max_width;
    uint32_t pad_right;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t n_layers;
    uint32_t ffn_dim;
    uint32_t n_classes;
    uint32_t pos_kernel;
    float    ln_eps;

    uint32_t db_long_side;
    float    db_threshold;
    float    db_box_threshold;
    float    db_unclip_ratio;
    uint32_t db_min_size;
    uint32_t db_max_candidates;
    float    db_mean[3];
    float    db_std[3];
    uint32_t db_num_slots;
    uint32_t db_output_slot;

    uint64_t alphabet_offset;
    uint32_t alphabet_bytes;
    uint32_t alphabet_count;

    uint64_t tensors_offset;
    uint32_t tensor_count;
    uint32_t reserved0;

    uint64_t db_ops_offset;
    uint32_t db_op_count;
    uint32_t reserved1;

    uint64_t payload_offset;
    uint64_t payload_bytes;

    char     model_version[32];
    uint64_t charlm6_offset;
    uint64_t charlm6_bytes;
    uint8_t  reserved2[24];
} q4ocr_header_t;

typedef struct q4ocr_tensor_desc {
    char     name[64];
    uint32_t dtype;
    uint32_t ndim;
    uint32_t shape[4];
    uint64_t data_off;
    uint64_t data_bytes;
    uint64_t scale_off;
    uint64_t scale_bytes;
    uint32_t reserved[2];
} q4ocr_tensor_desc_t;

typedef struct q4ocr_db_op {
    uint8_t  opcode;
    uint8_t  act;
    uint8_t  n_inputs;
    uint8_t  scale;
    uint16_t out_slot;
    uint16_t groups;
    uint16_t in_slots[4];
    int32_t  w_idx;
    int32_t  b_idx;
    uint16_t kh;
    uint16_t kw;
    uint16_t sh;
    uint16_t sw;
    uint16_t pad_h;
    uint16_t pad_w;
    uint16_t in_c;
    uint16_t out_c;
    float    act_p0;
    float    act_p1;
    uint32_t free_mask;
    uint32_t reserved[3];
} q4ocr_db_op_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(q4ocr_header_t) == 256, "q4ocr_header_t must be 256 bytes");
_Static_assert(sizeof(q4ocr_tensor_desc_t) == 128, "q4ocr_tensor_desc_t must be 128 bytes");
_Static_assert(sizeof(q4ocr_db_op_t) == 64, "q4ocr_db_op_t must be 64 bytes");
#endif

int q4_ocr_validate_header(const q4ocr_header_t *hdr, uint64_t file_size);
int q4_ocr_validate_tensor_desc(const q4ocr_tensor_desc_t *td, uint64_t body_end);
int q4_ocr_validate_db_op(const q4ocr_db_op_t *op, uint32_t db_num_slots, uint32_t n_tensors);

/* =========================================================================
 * Public Engine Lifecycle & Recognition API
 * ========================================================================= */

void q4_ocr_opts_default(q4_ocr_opts_t *opts);
int  q4_ocr_init(const char *q4ocr_path, int32_t num_threads, q4_ocr_engine_t **out_eng);
int  q4_ocr_init_ex(const char *q4ocr_path, const q4_ocr_opts_t *opts, q4_ocr_engine_t **out_eng);
void q4_ocr_destroy(q4_ocr_engine_t *eng);
void q4_ocr_get_last_profile(const q4_ocr_engine_t *eng, q4_ocr_profile_t *out_prof);
void q4_ocr_get_last_stats(const q4_ocr_engine_t *eng, q4_ocr_stats_t *out_stats);
void q4_ocr_set_uthmani_normalize(q4_ocr_engine_t *eng, bool enable);
bool q4_ocr_get_uthmani_normalize(const q4_ocr_engine_t *eng);
bool q4_ocr_has_charlm6(const q4_ocr_engine_t *eng);
void q4_ocr_set_charlm_enabled(q4_ocr_engine_t *eng, bool enable);
bool q4_ocr_get_charlm_enabled(const q4_ocr_engine_t *eng);
const char *q4_ocr_backend_name(q4_ocr_backend_t b);
q4_ocr_backend_t q4_ocr_detect_cpu_backend(void);

/* =========================================================================
 * Hybrid Hexagon HMX Reader Width-Bucketing, Scratch Parity & CLI Config
 * ========================================================================= */

#define Q4_OCR_DSP_DEFAULT_MIN_LINES  4u
#define Q4_OCR_DSP_MAX_SCRATCH_BYTES  (24u * 1024u * 1024u)

typedef struct q4_ocr_width_bucket {
    uint32_t start;         /* Starting index inside sorted order[] */
    uint32_t count;         /* Number of lines in this bucket (B >= 1) */
    uint32_t w_pad;         /* Padded bucket width (multiple of 4) */
    size_t   scratch_bytes; /* Exact DSP scratch arena bytes required */
} q4_ocr_width_bucket_t;

/* Exact mirror of dsp_img/img_ocr_reader.c q4_img_ocr_reader_scratch_bytes() */
size_t   q4_ocr_dsp_scratch_bytes(uint32_t batch_lines, uint32_t line_height,
                                  uint32_t w_pad, uint32_t d_model, uint32_t ffn_dim,
                                  const uint32_t stem_c_opt[8]);

/* Sort lines by padded width and partition into scratch-bounded tight buckets */
uint32_t q4_ocr_plan_width_buckets(const uint32_t *widths, uint32_t n_lines,
                                   uint32_t pad_right, uint32_t line_height,
                                   uint32_t d_model, uint32_t ffn_dim,
                                   const uint32_t stem_c_opt[8],
                                   size_t max_scratch_bytes,
                                   uint32_t *out_order,
                                   q4_ocr_width_bucket_t *out_buckets,
                                   uint32_t max_buckets);

/* Optional mock DSP runner hook for deterministic host x86_64 unit testing */
typedef int (*q4_ocr_dsp_mock_fn)(void *ctx,
                                  const float *ink_bhw,
                                  const uint32_t *valid_lens,
                                  uint32_t batch_lines,
                                  uint32_t line_height,
                                  uint32_t w_pad,
                                  uint32_t n_classes,
                                  float *out_logits,
                                  uint64_t *out_pcycles);
void q4_ocr_dsp_set_mock_runner(q4_ocr_engine_t *eng,
                                q4_ocr_dsp_mock_fn fn,
                                void *ctx,
                                const char *mock_backend_name);

/* Shared CLI argument configuration & parser (used by q4_ocr_cli.c & unit tests) */
typedef struct q4_ocr_cli_cfg {
    const char       *model_path;
    const char       *image_path;
    int32_t           threads;
    int32_t           runs;
    bool              line_mode;
    bool              auto_orient;
    bool              json_out;
    bool              show_help;
    q4_ocr_dsp_mode_t dsp_mode;
    uint32_t          dsp_min_lines;
    bool              dsp_use_fp16_attn;
    const char       *dsp_lib_dir;
    bool              normalize_uthmani;
    const char       *pdf_out_path;
    bool              enable_charlm;
    const char       *charlm_path;
    float             charlm_alpha;
    float             charlm_beta;
    uint32_t          charlm_beam_width;
    uint32_t          charlm_top_k;
    bool              charlm_always;
    /* Q4VLOCR v1 ("Q4VO") CLI options (Nuqta-0.8B / OvisOCR3 / Mushaf strip-tiling) */
    bool              tile_mushaf;
    bool              auto_tile;
    uint32_t          max_tokens;
    bool              verify_crc32;
    bool              bench_mode;
    uint32_t          rgba_width;
    uint32_t          rgba_height;
    uint32_t          max_pixels;
    uint32_t          max_ctx;
} q4_ocr_cli_cfg_t;

int q4_ocr_parse_cli_args(int argc, char **argv, q4_ocr_cli_cfg_t *out_cfg);

/* Resolve Android JNI init options (nativeInit & nativeInitEx) honoring explicit
 * dsp_lib_dir and optional HARMONY_OCR_DSP_* / ADSP_LIBRARY_PATH environment overrides. */
void q4_ocr_resolve_jni_opts(int32_t num_threads,
                             const char *dsp_lib_dir_opt,
                             bool explicit_ex,
                             q4_ocr_opts_t *out_opts);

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

/* Searchable stacked-diacritic Arabic PDF 1.4 export (q4_ocr_pdf.c, waraqa#26) */
int  q4_ocr_export_searchable_pdf(const q4_ocr_page_result_t *res,
                                  const uint8_t *img_bytes,
                                  size_t img_len,
                                  int img_w,
                                  int img_h,
                                  const char *out_pdf_path);
int  q4_ocr_recognize_and_export_pdf(q4_ocr_engine_t *eng,
                                     const uint8_t *img_bytes,
                                     size_t img_len,
                                     bool auto_orient,
                                     const char *out_pdf_path);
int  q4_ocr_parse_jpeg_header(const uint8_t *jpg_bytes,
                              size_t jpg_len,
                              uint32_t *out_w,
                              uint32_t *out_h,
                              uint32_t *out_n_comp);
int  q4_ocr_decode_jpeg_mem(const uint8_t *jpg_bytes,
                            size_t jpg_len,
                            uint8_t **out_rgba,
                            uint32_t *out_w,
                            uint32_t *out_h);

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
char *q4_ocr_bidi_visual_clusters_from_logical(const char *logical_utf8, int base_level);
void  q4_ocr_normalize_arabic_decimals(char *utf8_inplace);

/* Opt-in Uthmani -> Imla'i Arabic script normalizer (nuqta-ocr#6, default OFF).
 * Returns heap-allocated UTF-8 string (caller frees), or NULL on error. */
char *q4_ocr_normalize_uthmani_to_imlai(const char *utf8);

/* 3-margin crop consensus & isolated-dash helpers (waraqa#21-#24) */
bool q4_ocr_is_isolated_dash(const char *utf8);
bool q4_ocr_text_needs_margin_reread(const char *utf8, float conf);
int  q4_ocr_select_3margin_consensus(const char *texts[3],
                                     const float confs[3],
                                     int *out_best_idx,
                                     bool *out_drop_dash);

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

/* Maximum long-side resolution for DBNet layout analysis on mobile camera photos */
#define Q4_OCR_MAX_ANALYSIS_SIDE 2200u

int  q4_ocr_decode_png_mem(const uint8_t *png_bytes,
                           size_t png_len,
                           uint8_t **out_rgba,
                           uint32_t *out_w,
                           uint32_t *out_h);
int  q4_ocr_decode_png_file(const char *path,
                            uint8_t **out_rgba,
                            uint32_t *out_w,
                            uint32_t *out_h);

void q4_ocr_rgba_composite_white(uint8_t *rgba, uint32_t w, uint32_t h);
void q4_ocr_rgba_to_gray(const uint8_t *rgba, uint32_t w, uint32_t h, uint8_t *out_gray);
void q4_ocr_rotate_gray_90ccw(const uint8_t *src, uint32_t w, uint32_t h, uint8_t *dst);
void q4_ocr_rotate_gray_90cw(const uint8_t *src, uint32_t w, uint32_t h, uint8_t *dst);
void q4_ocr_rotate_gray_180(const uint8_t *src, uint32_t w, uint32_t h, uint8_t *dst);
void q4_ocr_rotate_gray_deg(const uint8_t *src, uint32_t w, uint32_t h,
                            float angle_deg_ccw, uint8_t fill_val, uint8_t *dst);
int  q4_ocr_rotate_gray_deg_expand(const uint8_t *src, uint32_t w, uint32_t h,
                                   float angle_deg_ccw, uint8_t fill_val,
                                   uint8_t **out_dst, uint32_t *out_w, uint32_t *out_h);
void q4_ocr_compute_analysis_dims(uint32_t w, uint32_t h, uint32_t max_side,
                                  uint32_t *out_w, uint32_t *out_h);
void q4_ocr_scale_boxes(q4_ocr_box_t *boxes, uint32_t n_boxes,
                        float sx, float sy, float max_w, float max_h);
void q4_ocr_resize_u8_linear(const uint8_t *src, uint32_t sw, uint32_t sh,
                             uint8_t *dst, uint32_t dw, uint32_t dh);
void q4_ocr_resize_u8_cubic(const uint8_t *src, uint32_t sw, uint32_t sh,
                            uint8_t *dst, uint32_t dw, uint32_t dh);
void q4_ocr_resize_u8_area(const uint8_t *src, uint32_t sw, uint32_t sh,
                           uint8_t *dst, uint32_t dw, uint32_t dh);

int  q4_ocr_normalize_contrast(const uint8_t *gray, uint32_t w, uint32_t h,
                               bool gentle, uint8_t *out_gray);

/* Zero-binarization scan border cleaner, nuqat-preserving despeckle & Bulaq
 * double-rule border frame splitter (waraqa#37). */
int  q4_ocr_clean_scan_borders(const uint8_t *gray, uint32_t w, uint32_t h,
                               uint8_t *out_gray);
int  q4_ocr_despeckle_preserve_nuqat(const uint8_t *gray, uint32_t w, uint32_t h,
                                     uint8_t *out_gray);
int  q4_ocr_split_bulaq_frame(const uint8_t *gray, uint32_t w, uint32_t h,
                              q4_ocr_box_t *out_inner_box,
                              bool *out_has_frame,
                              uint8_t *out_cleaned_opt);

/* Dense merged-line midpoint split retry (waraqa#31) */
int  q4_ocr_try_split_box_midpoint(const uint8_t *gray, uint32_t w, uint32_t h,
                                   q4_ocr_box_t box, float ref_line_h,
                                   q4_ocr_box_t out_pair[2],
                                   bool *out_did_split);
int  q4_ocr_split_dense_lines(const uint8_t *gray, uint32_t w, uint32_t h,
                              const q4_ocr_box_t *in_boxes, uint32_t n_in,
                              q4_ocr_box_t **out_boxes, uint32_t *out_n_out);

/* Low-RAM page-level contrast model for >2200 px mobile photos (avoids full-page morph buffers) */
typedef struct q4_ocr_page_norm {
    bool     invert_dark;
    bool     flatten_bg;
    bool     stretch;
    float    stretch_lo;
    float    stretch_scale;
    uint8_t *bg_map;
    uint32_t bg_w;
    uint32_t bg_h;
    uint32_t page_w;
    uint32_t page_h;
} q4_ocr_page_norm_t;

int  q4_ocr_page_norm_init(const uint8_t *gray, uint32_t w, uint32_t h,
                           bool gentle, q4_ocr_page_norm_t *out_pn);
void q4_ocr_page_norm_apply_crop(const q4_ocr_page_norm_t *pn,
                                 const uint8_t *page_gray,
                                 uint32_t x0, uint32_t y0,
                                 uint32_t cw, uint32_t ch,
                                 uint8_t *out_crop);
void q4_ocr_page_norm_free(q4_ocr_page_norm_t *pn);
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
int  q4_ocr_db_boxes_from_map_ex(const float *prob,
                                 uint32_t map_w,
                                 uint32_t map_h,
                                 uint32_t orig_w,
                                 uint32_t orig_h,
                                 const q4_ocr_db_settings_t *settings,
                                 q4_ocr_box_t **out_boxes,
                                 uint32_t *out_n_boxes,
                                 float *out_skew_deg);

/* Weak-contour reflected line recovery (waraqa#34): recovers faint/short lines
 * above prob threshold whose mean score sits just below strict box_threshold
 * without duplicating strong detections. */
int  q4_ocr_db_recover_weak_lines(const float *prob,
                                  uint32_t map_w,
                                  uint32_t map_h,
                                  uint32_t orig_w,
                                  uint32_t orig_h,
                                  const q4_ocr_db_settings_t *settings,
                                  const q4_ocr_box_t *strong_boxes,
                                  uint32_t n_strong,
                                  q4_ocr_box_t **out_recovered,
                                  uint32_t *out_n_recovered);

#ifdef __cplusplus
}
#endif

#endif /* Q4_OCR_H */
