/*
 * vision_enc.h - Zero-dependency Qwen4-35B-A3B multimodal vision encoder API
 *                (Q4V1 container, PNG/JPEG/BMP/PPM decode, Keys bicubic resize,
 *                 27L ViT on Oryon NEON 6T + optional Adreno OpenCL FP16,
 *                 interleaved 3D M-RoPE position builder).
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Text-only RAM overhead: 0 bytes (lazy mmap + per-block MADV_DONTNEED +
 * munmap/close immediately after producing [M, 2048] FP32 embeddings).
 */

#ifndef Q4_VISION_ENC_H
#define Q4_VISION_ENC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_vision.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Safe anti-bomb limits for image decoding & HTTP multimodal requests */
#define Q4_VIS_MAX_FILE_BYTES     (32u * 1024u * 1024u) /* 32 MiB compressed cap */
#define Q4_VIS_MAX_IMG_DIM        8192u                 /* max width or height */
#define Q4_VIS_MAX_DECODED_PIXELS (32u * 1024u * 1024u) /* 32 MP (~96 MiB RGB) */
#define Q4_VIS_MOBILE_MAX_PIXELS       1048576u              /* 1024 merged toks default mobile cap */
#define Q4_VIS_MOBILE_VID_MAX_PIXELS   4194304u              /* 4096 merged video toks mobile cap */
#define Q4_VIS_MAX_IMAGES_PER_REQ      16u
#define Q4_VIS_MAX_TOTAL_SPANS         1024u                 /* Dynamic cap across images + video pairs */
#define Q4_VIS_DEFAULT_VIDEO_FPS       2.0
#define Q4_VIS_DEFAULT_VIDEO_MAX_FRAMES 64u
#define Q4_VIS_HARD_MAX_FRAMES         768u
#define Q4_VIS_MAX_VIDEO_FILE_BYTES    (32u * 1024u * 1024u) /* 32 MiB compressed video container cap */

typedef enum q4_vis_backend_e {
    Q4_VIS_BACKEND_AUTO = 0, /* Auto: Hexagon v81 NPU on Q8_0 when DSP active, else Oryon NEON 6T */
    Q4_VIS_BACKEND_GPU  = 1, /* Explicit Adreno OpenCL dlopen, fallback to NEON 6T if absent */
    Q4_VIS_BACKEND_CPU  = 2, /* Force Oryon NEON 6T / scalar C11 CPU path */
    Q4_VIS_BACKEND_NPU  = 3  /* Hexagon v81 Mode D INT8 Deep-HMX (Q4_OP_VISION_VIT_ENCODE=24), CPU fallback */
} q4_vis_backend_t;

const char *q4_vis_backend_to_str(q4_vis_backend_t b);
bool        q4_vis_backend_from_str(const char *s, q4_vis_backend_t *out);

typedef struct q4_vis_image_s {
    uint8_t *rgb;   /* tightly packed RGB24 [h * w * 3] */
    uint32_t w;
    uint32_t h;
} q4_vis_image_t;

typedef struct q4_vis_emb_s {
    float   *data;             /* [n_tokens * out_dim] FP32 embeddings */
    uint32_t n_tokens;         /* M = grid_t * grid_y * grid_x */
    uint32_t grid_t;           /* 1 for still image */
    uint32_t grid_y;           /* ny = resized_h / 32 */
    uint32_t grid_x;           /* nx = resized_w / 32 */
    uint32_t out_dim;          /* 2048 for Qwen4-35B-A3B */
    uint32_t src_w;
    uint32_t src_h;
    uint32_t resized_w;
    uint32_t resized_h;
    double   encode_ms;        /* wall-clock ViT encode duration */
    char     backend_used[16]; /* "opencl" or "neon-cpu" / "cpu" */
} q4_vis_emb_t;

typedef struct q4_vis_encode_opts_s {
    q4_vis_backend_t backend;
    uint32_t         min_pixels;          /* used if override_min_pixels else header default */
    uint32_t         max_pixels;          /* 0 -> Q4_VIS_MOBILE_MAX_PIXELS (clamped <= header) */
    uint64_t         vid_max_pixels;      /* v47: 0 -> Q4_VIS_MOBILE_VID_MAX_PIXELS */
    uint32_t         video_max_chunk_nt;  /* v47: 0 -> auto floor(4096/N_sp), >0 explicit cap */
    uint32_t         n_threads;           /* 0 -> auto (6 big/prime cores on Android, <=6 host) */
    bool             override_min_pixels; /* true allows min_pixels=0 (e.g. 224x224 golden!) */
    bool             verify_crc;          /* verify header+dir CRC (default true via defaults) */
    bool             verify_tensor_crc;   /* additionally verify all 333 tensor CRCs */
    bool             merger_gelu_tanh;    /* #383: use gelu_pytorch_tanh in merger on CPU & NPU (default false = exact erf GELU) */
    bool             dsp_ref_c;           /* #383: set Q4_STEP_FLAG_REF_C_KERNELS on NPU ViT */
    bool             cpu_ref_mode;        /* #383: disable NPU dispatch (force CPU ref) */
    bool             verbose;
} q4_vis_encode_opts_t;

void q4_vis_encode_opts_default(q4_vis_encode_opts_t *opts);
void q4_vis_image_free(q4_vis_image_t *img);
void q4_vis_emb_free(q4_vis_emb_t *emb);

/* IEEE 802.3 CRC32 (poly 0xEDB88320, init ~0u, xorout ~0u) */
uint32_t q4_vis_crc32(const void *data, size_t len);

/* Base64 decoder & strict data:image/<mime>;base64,... URI decoder (rejects local/http URLs) */
int q4_vis_base64_decode(const char *b64, size_t b64_len,
                         uint8_t **out_buf, size_t *out_len, size_t max_out);
int q4_vis_decode_data_uri(const char *uri, size_t max_bytes, q4_vis_image_t *out);

/* Zero-dep image decoders: PNG, baseline JPEG (SOF0), BMP, PPM/PGM (P2/P3/P5/P6) */
int q4_vis_decode_mem(const uint8_t *buf, size_t len, q4_vis_image_t *out);
int q4_vis_decode_file(const char *path, q4_vis_image_t *out);

/* Preprocessing per docs/QWEN4_VISION_SPEC.md Section 2 */
int  q4_vis_smart_resize(uint32_t w, uint32_t h, uint32_t align,
                         uint32_t min_pixels, uint32_t max_pixels,
                         uint32_t *out_w, uint32_t *out_h);
int  q4_vis_resize_bicubic_rgb(const uint8_t *src, uint32_t sw, uint32_t sh,
                               uint8_t *dst, uint32_t dw, uint32_t dh);
void q4_vis_normalize_chw(const uint8_t *rgb, uint32_t w, uint32_t h,
                          const float mean[3], const float std[3], float *out_chw);

/* Low-level row dot product supporting F32/F16/BF16/Q8_0 (incl. K%32!=0 tail zpad)/Q8_ROW */
float q4_vis_dot_row_f32(uint32_t dtype, const void *w_row, const float *x, uint32_t K);

/* Prepared normalized still-image patches in 2x2 spatial-merge order [N, 768] FP32
 * matching docs/QWEN4_VISION_SPEC.md §4.1-4.2 and Q4_OP_VISION_VIT_ENCODE ABI. */
typedef struct q4_vis_patches_s {
    float          *patches;   /* [n_patches * patch_dim] FP32 (768 still / 1536 video) */
    uint32_t        n_patches; /* N = grid_t * pw * ph */
    uint32_t        patch_dim; /* 3 * P * P (768 still) or 3 * 2 * P * P (1536 video) */
    uint32_t        grid_t;    /* 1 for still image; nt >= 1 for video */
    uint32_t        pw;        /* resized_w / patch_size (even) */
    uint32_t        ph;        /* resized_h / patch_size (even) */
    uint32_t        nx;        /* pw / 2 */
    uint32_t        ny;        /* ph / 2 */
    uint32_t        n_tokens;  /* M = grid_t * nx * ny */
    uint32_t        src_w;
    uint32_t        src_h;
    uint32_t        resized_w;
    uint32_t        resized_h;
    q4_vis_header_t hdr;       /* validated Q4V1 container header */
} q4_vis_patches_t;

void q4_vis_patches_free(q4_vis_patches_t *p);

/* Q4V1 archive validator, patch preprocessor & lazy zero-retained-RAM encoders */
int q4_vis_validate_q4v(const char *q4v_path, bool verify_tensor_crc, q4_vis_header_t *out_hdr);
int q4_vis_prepare_still_patches(const char *q4v_path, const uint8_t *rgb, uint32_t w, uint32_t h,
                                 const q4_vis_encode_opts_t *opts, q4_vis_patches_t *out);
int q4_vis_encode_rgb(const char *q4v_path, const uint8_t *rgb, uint32_t w, uint32_t h,
                      const q4_vis_encode_opts_t *opts, q4_vis_emb_t *out);
int q4_vis_encode_file(const char *q4v_path, const char *img_path,
                       const q4_vis_encode_opts_t *opts, q4_vis_emb_t *out);

/* Q4VE serialized visual embedding I/O (64-byte header + FP32 payload + CRC32) */
int q4_vis_save_q4ve(const char *path, const q4_vis_emb_t *emb);
int q4_vis_load_q4ve(const char *path, q4_vis_emb_t *out);

/* Text-side 3D M-RoPE position builder (docs/QWEN4_VISION_SPEC.md Section 5.2) */
typedef struct q4_vis_span_s {
    uint32_t     grid_t; /* 1 for still image */
    uint32_t     grid_y; /* ny */
    uint32_t     grid_x; /* nx */
    const float *emb;    /* [grid_t * grid_y * grid_x, 2048] FP32 (optional for pos3d-only) */
} q4_vis_span_t;

/*
 * Options for q4_vis_build_pos3d_ex() / q4_vis_map_prompt_embs_ex() matching
 * Qwen4 official 3D M-RoPE semantics (dual image/video queues, <|vision_start|>
 * enforcement, whole-run and timestamp-delimited per-temporal-patch video runs).
 */
typedef struct q4_vis_mrope_opts_s {
    int32_t  tok_vision_start;   /* default Q4_VIS_TOK_VISION_START (248053) */
    int32_t  tok_image_pad;      /* default Q4_VIS_TOK_IMAGE_PAD    (248056) */
    int32_t  tok_video_pad;      /* default Q4_VIS_TOK_VIDEO_PAD    (248057) */
    uint32_t out_dim;            /* embedding row stride in floats; 0 -> Q4_VIS_OUT_HIDDEN_SIZE */
    bool     allow_trailing_pad; /* false enforces QWEN4_VISION_SPEC §5.2 (no trailing pad) */
} q4_vis_mrope_opts_t;

void q4_vis_mrope_opts_default(q4_vis_mrope_opts_t *opts);

/*
 * Populate `out_pos3d[n_tok * 3]` ({t, h, w} per token) and `*out_mrope_delta` (= p_end - n_tok).
 * Supports both <|image_pad|> (248056) and <|video_pad|> (248057), whole-run (grid_t > 1) and
 * timestamp-delimited per-temporal-patch video runs, enforces <|vision_start|> before every
 * visual run, rejects interrupted video runs, and rejects prompts ending in a pad token.
 * Returns 0 on success, -1 on error.
 */
int q4_vis_build_pos3d(const int32_t *tokens, uint32_t n_tok,
                       const q4_vis_span_t *spans, uint32_t n_spans,
                       int32_t *out_pos3d, int32_t *out_mrope_delta);

/*
 * Extended 3D M-RoPE position builder with independent image_spans[] and video_spans[] queues
 * (safe for arbitrarily interleaved image + video prompts, whole-run & timestamped video runs,
 * custom token IDs, and optional trailing-pad handling via `opts`). Returns 0 on success, -1 on error.
 */
int q4_vis_build_pos3d_ex(const int32_t *tokens, uint32_t n_tok,
                          const q4_vis_span_t *image_spans, uint32_t n_image_spans,
                          const q4_vis_span_t *video_spans, uint32_t n_video_spans,
                          const q4_vis_mrope_opts_t *opts,
                          int32_t *out_pos3d, int32_t *out_mrope_delta);

/*
 * Build flat per-prompt override array for prefill: maps each prompt index `i` where
 * `tokens[i]` is <|image_pad|> or <|video_pad|> to the matching row pointer in `spans[s].emb`,
 * supporting both whole-run and timestamp-delimited per-temporal-patch video runs and
 * leaving text positions NULL. Returns total visual tokens matched, or -1 on mismatch.
 */
int q4_vis_map_prompt_embs(const int32_t *tokens, uint32_t n_tok,
                           const q4_vis_span_t *spans, uint32_t n_spans,
                           const float **out_row_ptrs);

/*
 * Extended per-prompt embedding mapper paired with q4_vis_build_pos3d_ex(): consumes independent
 * image_spans[] and video_spans[] queues in placeholder order, supports unexpanded grid_t > 1
 * video spans across both whole-run and timestamped runs, and uses `opts->out_dim` stride.
 * Returns total visual tokens matched, or -1 on error/mismatch.
 */
int q4_vis_map_prompt_embs_ex(const int32_t *tokens, uint32_t n_tok,
                              const q4_vis_span_t *image_spans, uint32_t n_image_spans,
                              const q4_vis_span_t *video_spans, uint32_t n_video_spans,
                              const q4_vis_mrope_opts_t *opts,
                              const float **out_row_ptrs);

/*
 * Qwen4 interleaved 3D M-RoPE phase & head rotation (rotary_dim=64, section=[11,11,10],
 * theta=10,000,000.0): pair%3==0 -> pos_t (11), pair%3==1 -> pos_h (11), pair%3==2 -> pos_w (10).
 * q4_vis_mrope_rotate_head() applies NeoX split-half rotation to head[0..63], leaving [64..head_dim)
 * untouched. Rejects negative coordinates or head_dim < 64. Returns 0 on success, -1 on error.
 */
int q4_vis_mrope_phase(int32_t pos_t, int32_t pos_h, int32_t pos_w,
                       float out_cos[32], float out_sin[32]);
int q4_vis_mrope_rotate_head(float *head, uint32_t head_dim,
                             int32_t pos_t, int32_t pos_h, int32_t pos_w);

/* ============================================================================
 * Native Video Encoding & Zero-DT_NEEDED Frame Extraction (v47)
 * ============================================================================ */
typedef struct q4_vis_video_frames_s {
    q4_vis_image_t *frames;     /* [n_frames] RGB24 frames */
    uint32_t        n_frames;
    uint32_t       *indices;    /* [n_frames] 0-based source frame indices */
    double          meta_fps;   /* source or effective FPS for midpoint timestamps */
    uint32_t        src_w;
    uint32_t        src_h;
} q4_vis_video_frames_t;

void q4_vis_video_frames_free(q4_vis_video_frames_t *vf);

/* Exact Qwen3VLVideoProcessor.sample_frames + midpoint timestamps + video smart_resize */
int  q4_vis_sample_frame_indices(uint32_t total_num_frames, double src_fps,
                                 double target_fps, uint32_t target_num_frames,
                                 uint32_t min_frames, uint32_t max_frames,
                                 uint32_t *out_indices, uint32_t *out_count);
int  q4_vis_compute_timestamps(const uint32_t *indices, uint32_t n_frames,
                               double meta_fps,
                               double *out_timestamps, uint32_t *out_nt);
int  q4_vis_smart_resize_video(uint32_t n_frames, uint32_t w, uint32_t h,
                               uint32_t align, uint32_t temporal_factor,
                               uint64_t min_pixels, uint64_t max_pixels,
                               uint32_t *out_w, uint32_t *out_h);

/* Expand one image (grid_t=1) or video (grid_t=nt) into grid_t per-pair M-RoPE spans */
int  q4_vis_expand_emb_to_spans(const q4_vis_emb_t *emb,
                                q4_vis_span_t *out_spans, uint32_t out_cap);

/* Streaming 2-frame Conv3D[2,16,16] patch packing & CPU i8mm/NEON video ViT encoder */
int  q4_vis_prepare_video_patches(const char *q4v_path,
                                  const q4_vis_image_t *frames, uint32_t n_frames,
                                  const q4_vis_encode_opts_t *opts,
                                  q4_vis_patches_t *out);
int  q4_vis_encode_video_patches(const char *q4v_path,
                                 const q4_vis_patches_t *vp,
                                 const q4_vis_encode_opts_t *opts,
                                 q4_vis_emb_t *out);
int  q4_vis_encode_video_frames(const char *q4v_path,
                                const q4_vis_image_t *frames, uint32_t n_frames,
                                const q4_vis_encode_opts_t *opts,
                                q4_vis_emb_t *out);

/* Zero-DT_NEEDED video loaders: frame-list, directory, and Android libmediandk / ffmpeg pipe */
int  q4_vis_load_video_frame_list(const char *const *paths, uint32_t n_paths,
                                  double fps, uint32_t max_frames,
                                  q4_vis_video_frames_t *out);
int  q4_vis_load_video_dir(const char *dir_path, double fps, uint32_t max_frames,
                           q4_vis_video_frames_t *out);
int  q4_vis_decode_video_file(const char *video_path, double target_fps,
                              uint32_t max_frames, uint64_t max_pixels,
                              q4_vis_video_frames_t *out,
                              char *err_buf, size_t err_cap);
int  q4_vis_decode_video_mem(const uint8_t *data, size_t len, double target_fps,
                             uint32_t max_frames, uint64_t max_pixels,
                             q4_vis_video_frames_t *out,
                             char *err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* Q4_VISION_ENC_H */
