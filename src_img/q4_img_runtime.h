/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_runtime.h — Standalone Bare-Metal Host Image Engine Public & Internal API
 *
 * Zero-dependency ISO C11 host runtime for Hexagon v81/v79 + ARM64 image generation
 * and editing (FLUX.2-klein-4B, Z-Image-Turbo, Ming-Image-0.2-Design,
 * FireRed-Image-Edit-1.1, Qwen-Image-2512, and BYOM .q4img containers).
 */

#ifndef Q4_IMG_RUNTIME_H
#define Q4_IMG_RUNTIME_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_img_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Return Codes
 * ========================================================================= */

typedef enum q4_img_rc_e {
    Q4_IMG_OK            =  0,
    Q4_IMG_ERR_ARG       = -1,
    Q4_IMG_ERR_IO        = -2,
    Q4_IMG_ERR_FORMAT    = -3,
    Q4_IMG_ERR_SHA256    = -4,
    Q4_IMG_ERR_LICENSE   = -5,
    Q4_IMG_ERR_OOM       = -6,
    Q4_IMG_ERR_CANCELLED = -7,
    Q4_IMG_ERR_DSP       = -8,
    Q4_IMG_ERR_ENCODE    = -9
} q4_img_rc_t;

/* Default 2-buffer async O_DIRECT block streaming chunk size (ComfyUI-GGUF#489) */
#define Q4_IMG_STREAM_CHUNK_BYTES   (8u * 1024u * 1024u)
#define Q4_IMG_STREAM_ALIGN_BYTES   4096u
#define Q4_IMG_STREAM_MAX_RAM_BYTES (1800ULL * 1024ULL * 1024ULL)

/* =========================================================================
 * FIPS 180-4 SHA-256, IEEE 802.3 CRC32 & BF16/FP32 Conversion Helpers
 * ========================================================================= */

typedef struct q4_img_sha256_ctx {
    uint32_t state[8];
    uint64_t total_bytes;
    uint8_t  buf[64];
    size_t   buf_len;
} q4_img_sha256_ctx_t;

void     q4_img_sha256_init(q4_img_sha256_ctx_t *ctx);
void     q4_img_sha256_update(q4_img_sha256_ctx_t *ctx, const void *data, size_t len);
void     q4_img_sha256_final(q4_img_sha256_ctx_t *ctx, uint8_t out_digest[32]);
void     q4_img_sha256_buf(const void *data, size_t len, uint8_t out_digest[32]);
uint32_t q4_img_crc32(uint32_t crc_init, const uint8_t *data, size_t len);
float    q4_img_bf16_to_f32(uint16_t b);
uint16_t q4_img_f32_to_bf16(float f);
float    q4_img_fp16_to_f32(uint16_t h);
float    q4_img_fp8_e4m3_to_f32(uint8_t code);
uint32_t q4_img_num_cpu_threads(void);
uint64_t q4_img_now_ns(void);
uint64_t q4_img_mem_available_bytes(void);

/* =========================================================================
 * 1. Q4IM Container Loader & Commercial License Guard (q4_img_loader.c)
 * ========================================================================= */

typedef struct q4_img_file {
    char                  path[512];
    int                   fd;
    int                   odirect_fd;
    bool                  odirect_ok;
    uint64_t              file_size;
    q4_img_header_t       hdr;
    q4_img_tensor_desc_t *tensors;
    uint32_t              tensor_count;
    float                *preview_proj;      /* optional calibrated x0->RGB matrix */
    uint32_t              preview_proj_floats;
    float                *vae_bn_mean;       /* optional FP32 running_mean[vae_bn_channels] */
    float                *vae_bn_var;        /* optional FP32 running_var[vae_bn_channels] */
    bool                  sha256_verified;
    bool                  commercial_ok;
} q4_img_file_t;

bool q4_img_license_is_commercial(const q4_img_header_t *hdr);
int  q4_img_file_open(const char *path,
                      bool verify_sha256,
                      bool allow_byom,
                      q4_img_file_t **out_file,
                      char *err_buf,
                      size_t err_cap);
void q4_img_file_close(q4_img_file_t *f);
int  q4_img_file_verify_payload_sha256(const q4_img_file_t *f);
const q4_img_tensor_desc_t *q4_img_file_find_tensor(const q4_img_file_t *f,
                                                    uint32_t role_id,
                                                    int16_t block_id);
int  q4_img_file_read_exact(const q4_img_file_t *f,
                            uint64_t offset,
                            void *dst,
                            size_t bytes);
int  q4_img_file_read_direct(const q4_img_file_t *f,
                             uint64_t offset,
                             void *dst,
                             size_t bytes);

/* =========================================================================
 * 2. 2-Buffer Async O_DIRECT Block Streamer (q4_img_stream.c)
 * ========================================================================= */

typedef struct q4_img_fastrpc q4_img_fastrpc_t;
typedef struct q4_img_stream  q4_img_stream_t;

typedef struct q4_img_stream_buf {
    uint8_t *host_ptr;     /* 4096B-aligned host VA (rpcmem DMA-BUF or posix_memalign) */
    uint64_t dsp_va;       /* mapped cDSP VA (40-bit dma40 on v81, 32-bit T1 on v79, 0 CPU) */
    int32_t  dmabuf_fd;    /* DMA-BUF fd (-1 in CPU fallback) */
    size_t   cap_bytes;    /* allocated slot capacity (4096B aligned) */
    size_t   valid_bytes;  /* exact payload bytes in this segment */
    uint64_t file_offset;  /* file offset loaded */
    bool     is_va40;
    int      slot_idx;     /* 0 or 1 */
} q4_img_stream_buf_t;

typedef struct q4_img_stream_stats {
    uint64_t bytes_read;
    uint64_t chunks_read;
    uint64_t async_hits;
    uint64_t peak_staging_bytes;
    uint64_t active_staging_bytes;
    bool     odirect_active;
    bool     dma40_active;
} q4_img_stream_stats_t;

q4_img_stream_t *q4_img_stream_create(q4_img_fastrpc_t *rpc,
                                      size_t slot_bytes,
                                      size_t chunk_bytes);
void             q4_img_stream_destroy(q4_img_stream_t *st);
int              q4_img_stream_prefetch(q4_img_stream_t *st,
                                        const q4_img_file_t *file,
                                        uint64_t file_offset,
                                        size_t byte_size,
                                        int slot_idx);
int              q4_img_stream_wait(q4_img_stream_t *st,
                                    int slot_idx,
                                    q4_img_stream_buf_t *out_buf);
void             q4_img_stream_release_slot(q4_img_stream_t *st, int slot_idx);
void             q4_img_stream_release_all(q4_img_stream_t *st);
void             q4_img_stream_get_stats(const q4_img_stream_t *st,
                                         q4_img_stream_stats_t *out);

/* =========================================================================
 * 3. FlowMatchEuler Scheduler, NAG, N-Axis mRoPE & HexAnima Preview
 *    (q4_img_scheduler.c)
 * ========================================================================= */

typedef enum q4_img_shift_mode_e {
    Q4_IMG_SHIFT_NONE      = 0, /* linear sigmas [1..0] */
    Q4_IMG_SHIFT_EMPIRICAL = 1, /* FLUX.2 exp(mu)/(exp(mu) + 1/t - 1) */
    Q4_IMG_SHIFT_LINEAR    = 2  /* Ming/FireRed/Qwen (s*t)/(1 + (s-1)*t) */
} q4_img_shift_mode_t;

typedef struct q4_img_sched_cfg {
    uint32_t            num_steps;
    q4_img_shift_mode_t shift_mode;
    float               shift;          /* e.g. 6.0f Ming, 3.0f FireRed/Qwen */
    float               base_shift;     /* e.g. 0.5f FLUX.2 */
    float               max_shift;      /* e.g. 1.15f FLUX.2 */
    uint32_t            img_seq_len;    /* latent tokens for empirical mu */
    float               cfg_scale;      /* 1.0f for distilled/Lightning */
    bool                use_cfg_zero_star;
    bool                use_nag;
    float               nag_phi;        /* extrapolation scale (default 4.0f) */
    float               nag_tau;        /* norm cap ratio (default 2.5f) */
    float               nag_alpha;      /* blend factor (default 0.25f) */
} q4_img_sched_cfg_t;

typedef struct q4_img_sched_state {
    q4_img_sched_cfg_t cfg;
    float              sigmas[65];      /* [0..num_steps], sigmas[num_steps] == 0.0f */
    float              mu;
} q4_img_sched_state_t;

void q4_img_sched_cfg_for_arch(uint32_t arch_id,
                               uint32_t steps,
                               uint32_t img_seq_len,
                               float flow_base_shift,
                               float default_cfg,
                               q4_img_sched_cfg_t *out_cfg);
int  q4_img_sched_init(q4_img_sched_state_t *st, const q4_img_sched_cfg_t *cfg);
int  q4_img_sched_step(const q4_img_sched_state_t *st,
                       uint32_t step_idx,
                       float *latents_io,
                       const float *v_cond,
                       const float *v_uncond,
                       size_t n_elems,
                       float *out_x0_hat);
void q4_img_nag_apply(const float *z_pos,
                      const float *z_neg,
                      float *z_out,
                      size_t n_elems,
                      float phi,
                      float tau,
                      float alpha);

/* N-axis mRoPE host (cos, sin) table builder ([n_tok, head_dim/2] FP32) */
int  q4_img_build_mrope_tables(uint32_t n_axes,
                               const uint32_t axes_dims[4],
                               float rope_theta,
                               const float *positions, /* [n_tok, n_axes] */
                               uint32_t n_tok,
                               uint32_t head_dim,
                               float *out_cos,         /* [n_tok, head_dim/2] */
                               float *out_sin);        /* [n_tok, head_dim/2] */

/* HexAnima < 5 ms linear-map x0 -> RGB live step preview */
int  q4_img_preview_x0_to_rgb(const float *x0_latents, /* [h_lat, w_lat, channels] */
                              uint32_t w_lat,
                              uint32_t h_lat,
                              uint32_t channels,
                              const float *proj_mat,   /* optional [channels, 3] or [128, 12] */
                              uint32_t proj_floats,
                              uint8_t *out_rgb,        /* [out_h * out_w * 3] */
                              uint32_t *out_w,
                              uint32_t *out_h);

/* =========================================================================
 * 4. 2D-Tap Still-Image WanVAE, Flux2 VAE, Feathered Tiling & PNG I/O
 *    (q4_img_vae.c)
 * ========================================================================= */

typedef struct q4_img_vae_tile_params {
    uint32_t tile_px;      /* e.g. 256 */
    uint32_t overlap_px;   /* e.g. 32 */
    uint32_t scale_factor; /* spatial upsampling factor (8 for WanVAE / Flux2 2x2->16) */
} q4_img_vae_tile_params_t;

/* Strict FP32 two-pass GroupNorm (sd.cpp#2043 white-square overflow guard) */
int  q4_img_fp32_groupnorm(const float *x,      /* [C, H, W] */
                           float *y,            /* [C, H, W] */
                           uint32_t c,
                           uint32_t h,
                           uint32_t w,
                           uint32_t num_groups,
                           const float *gamma,  /* optional [C] */
                           const float *beta,   /* optional [C] */
                           float eps);

/* sd.cpp#2600: 2D last-temporal-tap conv for T=1 still-image WanVAE (0 approximation!) */
int  q4_img_wan_conv2d_last_tap(const float *x,          /* [C_in, H, W] */
                                const float *w_3d,       /* [C_out, C_in, k_t, k_h, k_w] */
                                const float *bias,       /* optional [C_out] */
                                const float *residual,   /* optional [C_out, H, W] FP32 residual */
                                float *y,                /* [C_out, H, W] */
                                uint32_t c_in,
                                uint32_t c_out,
                                uint32_t h,
                                uint32_t w,
                                uint32_t k_t,
                                uint32_t k_h,
                                uint32_t k_w,
                                uint32_t pad_h,
                                uint32_t pad_w);

/* Naive 3D causal conv reference (T=1 with k_t-1 causal zero prefix) for parity testing */
int  q4_img_wan_conv3d_causal_ref(const float *x,
                                  const float *w_3d,
                                  const float *bias,
                                  const float *residual,
                                  float *y,
                                  uint32_t c_in,
                                  uint32_t c_out,
                                  uint32_t h,
                                  uint32_t w,
                                  uint32_t k_t,
                                  uint32_t k_h,
                                  uint32_t k_w,
                                  uint32_t pad_h,
                                  uint32_t pad_w);

/* AutoencoderKLFlux2 128-ch FP32 BN denormalize + 2x2 unpatchify -> [32, 2*H, 2*W] */
int  q4_img_flux2_bn_unpatchify(const float *x_128,      /* [128, H, W] */
                                const float *bn_mean,    /* optional [128] */
                                const float *bn_var,     /* optional [128] */
                                float eps,
                                uint32_t h,
                                uint32_t w,
                                float *out_32);          /* [32, 2*H, 2*W] */

/* Per-tile decode callback used by feathered 256x256 tile stitcher */
typedef int (*q4_img_vae_tile_fn)(const float *tile_lat,  /* [C, lh, lw] */
                                  uint32_t c,
                                  uint32_t lh,
                                  uint32_t lw,
                                  float *tile_rgb_f32,    /* [3, oh, ow] */
                                  uint32_t oh,
                                  uint32_t ow,
                                  void *user);

int  q4_img_vae_decode_tiled(const float *latents_chw,    /* [C, h_lat, w_lat] */
                             uint32_t c,
                             uint32_t h_lat,
                             uint32_t w_lat,
                             const q4_img_vae_tile_params_t *tp,
                             q4_img_vae_tile_fn tile_fn,
                             void *user,
                             float *out_rgb_f32);         /* [3, out_h, out_w] */

/* Built-in VAE decode (AutoencoderKLQwenImage 2D-tap WanVAE / AutoencoderKLFlux2) -> RGB u8 */
int  q4_img_vae_decode_image(const q4_img_file_t *vae_file,
                             const float *latents_hwc,    /* [h_lat, w_lat, C] */
                             uint32_t w_lat,
                             uint32_t h_lat,
                             uint32_t c_lat,
                             uint32_t out_w,
                             uint32_t out_h,
                             uint8_t *out_rgb_u8);        /* [out_h * out_w * 3] */

/* Real 110-tensor AutoencoderKLQwenImage (WanVAE) FP32 RGBA [4, H*8, W*8] decoder (Gate P3) */
typedef struct q4_img_vae_timing {
    double im2col_ms;
    double gemm_ms;
    double other_ms;
} q4_img_vae_timing_t;

int  q4_img_wan_vae_decode_rgba_f32_ex(const q4_img_file_t *vae_file,
                                       q4_img_fastrpc_t *rpc,
                                       const float *latents_chw,  /* [16, h_lat, w_lat] */
                                       uint32_t h_lat,
                                       uint32_t w_lat,
                                       bool divide_by_scaling_factor,
                                       bool clamp_neg1_pos1,
                                       float *out_rgba_f32,       /* [4, h_lat*8, w_lat*8] */
                                       q4_img_vae_timing_t *out_timing);
int  q4_img_wan_vae_decode_ocl_f32(const q4_img_file_t *vae_file,
                                   const float *latents_chw,      /* [16, h_lat, w_lat] */
                                   uint32_t h_lat,
                                   uint32_t w_lat,
                                   bool divide_by_scaling_factor,
                                   bool clamp_neg1_pos1,
                                   float *out_rgba_f32,           /* [4, h_lat*8, w_lat*8] */
                                   q4_img_vae_timing_t *out_timing);
int  q4_img_wan_vae_decode_rgba_f32(const q4_img_file_t *vae_file,
                                    q4_img_fastrpc_t *rpc,
                                    const float *latents_chw,  /* [16, h_lat, w_lat] */
                                    uint32_t h_lat,
                                    uint32_t w_lat,
                                    bool divide_by_scaling_factor,
                                    bool clamp_neg1_pos1,
                                    float *out_rgba_f32);      /* [4, h_lat*8, w_lat*8] */

/* Real AutoencoderKLFlux2 FP32 RGB [3, H, W] decoder (supports BOTH full [128,256,512,512]
 * and FLUX.2-small-decoder [96,192,384,384] via dynamic shape dispatch!) */
typedef struct q4_img_flux2_vae_resnet_idx {
    uint32_t conv1_b, conv1_w;
    uint32_t conv2_b, conv2_w;
    bool     has_shortcut;
    uint32_t sc_b, sc_w;
    uint32_t norm1_b, norm1_w;
    uint32_t norm2_b, norm2_w;
    uint32_t c_in, c_out;
} q4_img_flux2_vae_resnet_idx_t;

typedef struct q4_img_flux2_vae_layout {
    uint32_t                      c_stage[4]; /* [C0, C1, C2, C3] e.g. [96,192,384,384] or [128,256,512,512] */
    uint32_t                      n_resnets;  /* resnets per up_block (2 or 3) */
    bool                          has_post_quant;
    uint32_t                      post_q_b, post_q_w;
    uint32_t                      conv_in_b, conv_in_w;
    uint32_t                      norm_out_b, norm_out_w;
    uint32_t                      conv_out_b, conv_out_w;
    /* mid_block.attentions.0 (alphabetical: gn, to_k, to_out.0, to_q, to_v) */
    uint32_t                      mid_gn_b, mid_gn_w;
    uint32_t                      mid_k_b, mid_k_w;
    uint32_t                      mid_out_b, mid_out_w;
    uint32_t                      mid_q_b, mid_q_w;
    uint32_t                      mid_v_b, mid_v_w;
    q4_img_flux2_vae_resnet_idx_t mid_r[2];
    q4_img_flux2_vae_resnet_idx_t up_r[4][4];
    uint32_t                      up_conv_b[3], up_conv_w[3];
} q4_img_flux2_vae_layout_t;

bool q4_img_flux2_vae_parse_layout(const q4_img_file_t *vae_file,
                                   q4_img_flux2_vae_layout_t *out);
bool q4_img_flux2_vae_file_valid(const q4_img_file_t *vae_file);
int  q4_img_flux2_vae_decode_rgb_f32_ex(const q4_img_file_t *vae_file,
                                        q4_img_fastrpc_t *rpc,
                                        const float *latents_chw,  /* [128, h, w] if unpatch else [32, h, w] */
                                        uint32_t h_lat,
                                        uint32_t w_lat,
                                        bool apply_bn_unpatchify,
                                        bool clamp_neg1_pos1,
                                        float *out_rgb_f32,        /* [3, H_out, W_out] */
                                        q4_img_vae_timing_t *out_timing);
int  q4_img_flux2_vae_decode_ocl_f32(const q4_img_file_t *vae_file,
                                     const float *latents_chw,     /* [128, h, w] if unpatch else [32, h, w] */
                                     uint32_t h_lat,
                                     uint32_t w_lat,
                                     bool apply_bn_unpatchify,
                                     bool clamp_neg1_pos1,
                                     float *out_rgb_f32,           /* [3, H_out, W_out] */
                                     q4_img_vae_timing_t *out_timing);

/* Persistent Adreno OpenCL v6 VAE weight/program cache (~1.6 ms warm init!) */
typedef struct q4_img_vae_ocl_cache q4_img_vae_ocl_cache_t;
q4_img_vae_ocl_cache_t *q4_img_vae_ocl_cache_create(void);
void q4_img_vae_ocl_cache_destroy(q4_img_vae_ocl_cache_t *cache);
int  q4_img_wan_vae_decode_ocl_cached(q4_img_vae_ocl_cache_t *cache,
                                      const q4_img_file_t *vae_file,
                                      const float *latents_chw,
                                      uint32_t h_lat,
                                      uint32_t w_lat,
                                      bool divide_by_scaling_factor,
                                      bool clamp_neg1_pos1,
                                      float *out_rgba_f32,
                                      q4_img_vae_timing_t *out_timing);
int  q4_img_flux2_vae_decode_ocl_cached(q4_img_vae_ocl_cache_t *cache,
                                        const q4_img_file_t *vae_file,
                                        const float *latents_chw,
                                        uint32_t h_lat,
                                        uint32_t w_lat,
                                        bool apply_bn_unpatchify,
                                        bool clamp_neg1_pos1,
                                        float *out_rgb_f32,
                                        q4_img_vae_timing_t *out_timing);
/* Exact Winograd F(2x2, 3x3) host filter transform U = G g G^T (also unit-tested in CPU CI) */
void q4_img_wino2x2_filter_transform_f32(const float g3x3[9], float u4x4[16]);

/* Extended VAE decode accepting optional Hexagon FastRPC handle */
int  q4_img_vae_decode_image_ex(const q4_img_file_t *vae_file,
                                q4_img_fastrpc_t *rpc,
                                const float *latents_hwc,
                                uint32_t w_lat,
                                uint32_t h_lat,
                                uint32_t c_lat,
                                uint32_t out_w,
                                uint32_t out_h,
                                uint8_t *out_rgb_u8);

/* Shared multi-threaded CPU/NEON & Hexagon HMX math primitives (q4_img_math.c) */
typedef void (*q4_img_par_fn)(void *arg, uint32_t tid, uint32_t n_threads);
void q4_img_parallel_run(uint32_t n_tasks, q4_img_par_fn fn, void *arg);
void q4_img_dequant_weight_row(const q4_img_tensor_desc_t *td,
                               const uint8_t *w_bytes,
                               uint32_t row,
                               float *out_row);
void q4_img_gemm_f32_mt(const float *X,
                        const float *W,
                        const float *bias,
                        float *Y,
                        uint32_t M,
                        uint32_t N,
                        uint32_t K,
                        uint32_t y_stride,
                        bool accum);
int  q4_img_linear_q(q4_img_fastrpc_t *rpc,
                     const q4_img_tensor_desc_t *td,
                     const uint8_t *w_host,
                     uint64_t w_dsp_va,
                     bool w_is_va40,
                     const float *bias_f32,
                     const float *X,
                     float *Y,
                     uint32_t M,
                     uint32_t y_stride,
                     bool accum,
                     uint64_t *io_pcycles);
void q4_img_rmsnorm_rows(const float *x,
                         const float *gamma,
                         float *y,
                         uint32_t n_rows,
                         uint32_t dim,
                         float eps);
void q4_img_layernorm_noaffine_rows(const float *x,
                                    float *y,
                                    uint32_t n_rows,
                                    uint32_t dim,
                                    float eps);
void q4_img_silu_inplace(float *x, size_t n);

/* Hand-scheduled ARM64 NEON/FP16 assembly kernels (src_img/asm/arm64_img_neon.S
 * on __aarch64__, portable C11 fallbacks in q4_img_math.c on non-aarch64 hosts) */
void  q4_arm64_wan_rmsnorm_chw_f32(const float *x,
                                   const float *gamma,
                                   float *y,
                                   uint32_t C,
                                   size_t sp,
                                   size_t p_begin,
                                   size_t p_end);
void  q4_arm64_silu_f32(float *x, size_t n);
void  q4_arm64_im2col_3x3_f32(const float *r0,
                              const float *r1,
                              const float *r2,
                              float *dst,
                              size_t dst_stride_floats,
                              uint32_t count);
void  q4_arm64_im2col_3x3_f32_to_bf16(const float *r0,
                                      const float *r1,
                                      const float *r2,
                                      uint16_t *dst,
                                      size_t dst_stride_u16,
                                      uint32_t count);
void  q4_arm64_scatter_add_f32(const float *y_blk,
                               const float *res_chw,
                               float *y_chw,
                               size_t y_blk_stride,
                               size_t chw_stride,
                               uint32_t c_count,
                               uint32_t m_count);
float q4_arm64_dequant_w4g64_dot_f32(const uint8_t *qr,
                                     const uint16_t *sr_fp16,
                                     const float *x,
                                     uint32_t K,
                                     float inv_sh);
void  q4_arm64_fp8_e4m3_unpack_f32(const uint8_t *src_fp8,
                                   float *dst_f32,
                                   uint32_t n,
                                   float scale);
void  q4_arm64_bf16_matvec_f32(const uint16_t *w_bf16,
                               const float *x,
                               const float *bias_opt,
                               float *y,
                               uint32_t n_rows,
                               uint32_t K,
                               uint32_t accum);
void q4_img_apply_rope_interleaved(float *x,
                                   const float *cos_tab,
                                   const float *sin_tab,
                                   uint32_t n_tok,
                                   uint32_t n_heads,
                                   uint32_t head_dim);
void q4_img_apply_rope_neox_partial(float *x,
                                    uint32_t n_tok,
                                    uint32_t n_heads,
                                    uint32_t head_dim,
                                    uint32_t rot_dim,
                                    float rope_theta);
int  q4_img_gqa_attention(q4_img_fastrpc_t *rpc,
                          const float *Q,
                          const float *K,
                          const float *V,
                          float *O,
                          const uint8_t *kv_mask,
                          uint32_t n_q,
                          uint32_t n_kv,
                          uint32_t n_heads,
                          uint32_t n_kv_heads,
                          uint32_t head_dim,
                          bool causal,
                          bool use_sage_int8,
                          uint64_t *io_pcycles);

/* Built-in VAE encode for reference photo edit -> latents_hwc */
int  q4_img_vae_encode_image(const q4_img_file_t *vae_file,
                             const uint8_t *rgb_u8,
                             uint32_t in_w,
                             uint32_t in_h,
                             uint32_t w_lat,
                             uint32_t h_lat,
                             uint32_t c_lat,
                             float *out_latents_hwc);

/* Minimal zero-dep RFC 2083 PNG encoder (CRC32 + optional IPTC trainedAlgorithmicMedia iTXt) */
int  q4_img_write_png_rgb(const char *path,
                          const uint8_t *rgb_u8,
                          uint32_t width,
                          uint32_t height,
                          const char *model_label_opt);

/* Minimal zero-dep PNG decoder (8-bit RGB/RGBA stored/non-compressed or raw verification) */
int  q4_img_read_png_rgb(const char *path,
                         uint8_t **out_rgb_u8,
                         uint32_t *out_w,
                         uint32_t *out_h);

/* =========================================================================
 * 5. Hexagon FastRPC Transport Bridge (q4_img_fastrpc.c / q4_img_fastrpc_dl.c)
 * ========================================================================= */

typedef struct q4_img_dsp_caps {
    bool     dsp_active;
    bool     dma40_supported;
    uint32_t abi_version;
    uint32_t arch_rev;
    uint32_t hw_threads;
    uint32_t hvx_128b_units;
    uint32_t hmx_units;
    uint32_t vtcm_locked_bytes;
    uint32_t core_clk_mhz;
    char     backend_name[32];
} q4_img_dsp_caps_t;

bool              q4_img_fastrpc_dl_available(void);
q4_img_fastrpc_t *q4_img_fastrpc_open(const char *dsp_lib_dir, q4_img_dsp_caps_t *out_caps);
void              q4_img_fastrpc_close(q4_img_fastrpc_t *rpc);
void              q4_img_fastrpc_get_caps(const q4_img_fastrpc_t *rpc, q4_img_dsp_caps_t *out_caps);
int               q4_img_fastrpc_alloc_buf(q4_img_fastrpc_t *rpc,
                                           size_t bytes,
                                           bool prefer_va40,
                                           void **out_host_ptr,
                                           int32_t *out_fd,
                                           uint64_t *out_dsp_va,
                                           bool *out_is_va40);
int               q4_img_fastrpc_alloc_host_dmabuf(q4_img_fastrpc_t *rpc,
                                                   size_t bytes,
                                                   void **out_host_ptr,
                                                   int32_t *out_fd);
int               q4_img_fastrpc_map_dmabuf(q4_img_fastrpc_t *rpc,
                                            void *host_ptr,
                                            int32_t fd,
                                            size_t bytes,
                                            bool prefer_va40,
                                            uint64_t *out_dsp_va,
                                            bool *out_is_va40);
void              q4_img_fastrpc_free_host_dmabuf(q4_img_fastrpc_t *rpc,
                                                  void *host_ptr,
                                                  int32_t fd);
void              q4_img_fastrpc_sync_dmabuf_write(int32_t fd);
void              q4_img_fastrpc_free_buf(q4_img_fastrpc_t *rpc,
                                          void *host_ptr,
                                          int32_t fd,
                                          size_t bytes,
                                          bool is_va40);
#define Q4_IMG_RPC_SCRATCH_ACT    0
#define Q4_IMG_RPC_SCRATCH_WEIGHT 1
int               q4_img_fastrpc_get_scratch(q4_img_fastrpc_t *rpc,
                                             int slot,
                                             size_t min_bytes,
                                             bool prefer_va40,
                                             void **out_host_ptr,
                                             uint64_t *out_dsp_va,
                                             bool *out_is_va40);
void              q4_img_fastrpc_release_scratch(q4_img_fastrpc_t *rpc);
int               q4_img_fastrpc_gemm(q4_img_fastrpc_t *rpc,
                                      const q4_img_gemm_params_t *p,
                                      uint64_t *out_pcycles);
int               q4_img_fastrpc_attn(q4_img_fastrpc_t *rpc,
                                      const q4_img_attn_params_t *p,
                                      uint64_t *out_pcycles);
int               q4_img_fastrpc_mrope(q4_img_fastrpc_t *rpc,
                                       const q4_img_mrope_params_t *p,
                                       uint64_t *out_pcycles);
int               q4_img_fastrpc_adaln(q4_img_fastrpc_t *rpc,
                                       const q4_img_adaln_params_t *p,
                                       uint64_t *out_pcycles);
int               q4_img_fastrpc_double_block(q4_img_fastrpc_t *rpc,
                                              const q4_img_double_block_params_t *p,
                                              uint64_t *out_pcycles);
int               q4_img_fastrpc_single_block(q4_img_fastrpc_t *rpc,
                                              const q4_img_single_block_params_t *p,
                                              uint64_t *out_pcycles);
int               q4_img_fastrpc_te_layer(q4_img_fastrpc_t *rpc,
                                          const q4_img_te_layer_params_t *p,
                                          uint64_t *out_pcycles);
int               q4_img_fastrpc_s3_block(q4_img_fastrpc_t *rpc,
                                          const q4_img_s3_block_params_t *p,
                                          uint64_t *out_pcycles);
int               q4_img_fastrpc_moe_chunk(q4_img_fastrpc_t *rpc,
                                           const q4_img_moe_chunk_params_t *p,
                                           uint64_t *out_pcycles);

/* =========================================================================
 * 5b. Real Ming-Image-0.2-Design S3-DiT & BailingMoeV2 TE Forward Passes
 *     (q4_img_dit_ming.c / q4_img_te_ming.c)
 * ========================================================================= */

typedef struct q4_img_ming_dit q4_img_ming_dit_t;

bool q4_img_ming_dit_file_valid(const q4_img_file_t *dit_file);
int  q4_img_ming_dit_create(const q4_img_file_t *dit_file,
                            q4_img_fastrpc_t *rpc,
                            q4_img_ming_dit_t **out_dit);
void q4_img_ming_dit_destroy(q4_img_ming_dit_t *d);
int  q4_img_ming_dit_prepare_caption(q4_img_ming_dit_t *d,
                                     const float *scale_embeds,  /* [n_scale=256, 2560] */
                                     uint32_t n_scale,
                                     const float *cap_feats_2,   /* [n_direct, 3840] */
                                     uint32_t n_direct,
                                     uint64_t *io_pcycles);
int  q4_img_ming_dit_step_vpred_ex(q4_img_ming_dit_t *d,
                                   const float *latents_chw,        /* [16, h_lat, w_lat] */
                                   uint32_t h_lat,
                                   uint32_t w_lat,
                                   float sigma,
                                   uint32_t step_idx,
                                   uint32_t total_steps,
                                   float *out_vpred_chw,            /* [16, h_lat, w_lat] */
                                   uint64_t *io_pcycles);
int  q4_img_ming_dit_step_vpred(q4_img_ming_dit_t *d,
                                const float *latents_chw,        /* [16, h_lat, w_lat] */
                                uint32_t h_lat,
                                uint32_t w_lat,
                                float sigma,
                                float *out_vpred_chw,            /* [16, h_lat, w_lat] */
                                uint64_t *io_pcycles);
int  q4_img_ming_dit_run_single_block_test(q4_img_ming_dit_t *d,
                                           int16_t blk_id,
                                           float *X_io,
                                           uint32_t n_tok,
                                           float sigma,
                                           const float *pos_3,
                                           const uint8_t *mask,
                                           uint64_t *io_pcycles);
typedef struct q4_img_dit_timing {
    double   io_ms;
    double   dsp_ms;
    double   glue_ms;
    uint32_t cached_blocks;
    uint32_t fbcache_hits;
} q4_img_dit_timing_t;

typedef struct q4_img_te_timing {
    double   io_ms;
    double   compute_ms;
} q4_img_te_timing_t;

void q4_img_ming_dit_set_cache_budget_mb(q4_img_ming_dit_t *d, int32_t budget_mb);
void q4_img_ming_dit_set_fbcache_thresh(q4_img_ming_dit_t *d, float thresh);
void q4_img_ming_dit_get_timing(const q4_img_ming_dit_t *d, q4_img_dit_timing_t *out);
void q4_img_ming_dit_get_stream_stats(const q4_img_ming_dit_t *d,
                                      q4_img_stream_stats_t *out);

void q4_img_ming_build_expert_lex_rank(uint16_t out_rank[256]);
int  q4_img_bpe_encode_ex(const char *tokenizer_json_path,
                          const char *prompt,
                          bool qwen_ws_nl_regex,
                          int32_t *out_ids,
                          uint32_t max_ids,
                          uint32_t *out_count);
int  q4_img_ming_bpe_encode(const char *tokenizer_json_path,
                            const char *prompt,
                            int32_t *out_ids,
                            uint32_t max_ids,
                            uint32_t *out_count);
bool q4_img_ming_te_file_valid(const q4_img_file_t *te_file);
int  q4_img_ming_te_encode_ex(const q4_img_file_t *te_file,
                              q4_img_fastrpc_t *rpc,
                              const int32_t *prompt_ids,
                              uint32_t n_prompt,
                              float **out_scale_embeds,  /* caller free: [256, 2560] */
                              float **out_cap_feats_2,   /* caller free: [n_prompt, 3840] */
                              uint64_t *io_pcycles,
                              q4_img_te_timing_t *out_timing);
int  q4_img_ming_te_encode(const q4_img_file_t *te_file,
                           q4_img_fastrpc_t *rpc,
                           const int32_t *prompt_ids,
                           uint32_t n_prompt,
                           float **out_scale_embeds,  /* caller free: [256, 2560] */
                           float **out_cap_feats_2,   /* caller free: [n_prompt, 3840] */
                           uint64_t *io_pcycles);

/* =========================================================================
 * 5c. Real FLUX.2-klein-4B DiT & Qwen3-4B 27L Text Encoder
 *     (q4_img_te_qwen3.c / q4_img_dit_flux2.c)
 * ========================================================================= */

#define Q4_IMG_QWEN3_MAX_SEQ_LEN   512u
#define Q4_IMG_QWEN3_PAD_TOKEN_ID  151643
#define Q4_IMG_QWEN3_EOS_TOKEN_ID  151645

int  q4_img_qwen3_format_prompt(const char *prompt, char *out_buf, size_t out_cap);
int  q4_img_qwen3_bpe_encode_padded(const char *tokenizer_json_path,
                                    const char *prompt,
                                    int32_t out_ids[Q4_IMG_QWEN3_MAX_SEQ_LEN],
                                    uint32_t *out_n_valid);
bool q4_img_qwen3_te_file_valid(const q4_img_file_t *te_file);
int  q4_img_qwen3_te_encode_ex(const q4_img_file_t *te_file,
                               q4_img_fastrpc_t *rpc,
                               const int32_t *token_ids,
                               uint32_t n_tok,
                               uint32_t n_valid,
                               float **out_prompt_embeds, /* caller free: [n_tok, 7680] */
                               uint64_t *io_pcycles,
                               q4_img_te_timing_t *out_timing);

typedef struct q4_img_flux2_dit q4_img_flux2_dit_t;

bool q4_img_flux2_dit_file_valid(const q4_img_file_t *dit_file);
int  q4_img_flux2_dit_create(const q4_img_file_t *dit_file,
                             q4_img_fastrpc_t *rpc,
                             q4_img_flux2_dit_t **out_dit);
void q4_img_flux2_dit_destroy(q4_img_flux2_dit_t *d);
void q4_img_flux2_dit_set_cache_budget_mb(q4_img_flux2_dit_t *d, int32_t budget_mb);
void q4_img_flux2_dit_get_timing(const q4_img_flux2_dit_t *d, q4_img_dit_timing_t *out);
void q4_img_flux2_dit_get_stream_stats(const q4_img_flux2_dit_t *d,
                                       q4_img_stream_stats_t *out);
int  q4_img_flux2_dit_prepare_caption(q4_img_flux2_dit_t *d,
                                      const float *prompt_embeds, /* [n_txt, 7680] */
                                      uint32_t n_txt,
                                      uint64_t *io_pcycles);
int  q4_img_flux2_dit_precompute_mods(q4_img_flux2_dit_t *d,
                                      const float *sigmas,
                                      uint32_t n_steps);
int  q4_img_flux2_dit_export_pre_mods(const q4_img_flux2_dit_t *d,
                                      float **out_buf,
                                      size_t *out_floats);
int  q4_img_flux2_dit_import_pre_mods(q4_img_flux2_dit_t *d,
                                      const float *sigmas,
                                      uint32_t n_steps,
                                      const float *buf,
                                      size_t n_floats);
int  q4_img_flux2_dit_set_ref_latents(q4_img_flux2_dit_t *d,
                                      const float *const *ref_128_chw_list,
                                      const uint32_t *ref_h_list,
                                      const uint32_t *ref_w_list,
                                      uint32_t n_refs);
int  q4_img_flux2_dit_step_vpred(q4_img_flux2_dit_t *d,
                                 const float *latents_128_chw, /* [128, h_lat, w_lat] */
                                 uint32_t h_lat,
                                 uint32_t w_lat,
                                 float sigma,
                                 float *out_vpred_128_chw,     /* [128, h_lat, w_lat] */
                                 uint64_t *io_pcycles);
void q4_img_flux2_adaln_continuous_f32(const float *x,
                                       const float *emb_2d,    /* [scale (0..dim), shift (dim..2*dim)] */
                                       float *y,
                                       uint32_t n_tok,
                                       uint32_t dim,
                                       float eps);

/* =========================================================================
 * 6. End-to-End 3-Stage Heterogeneous Image Runtime (q4_img_runtime.c)
 * ========================================================================= */

typedef struct q4_img_engine q4_img_engine_t;

typedef bool (*q4_img_progress_cb)(uint32_t step,
                                   uint32_t total_steps,
                                   const uint8_t *preview_rgb,
                                   uint32_t preview_w,
                                   uint32_t preview_h,
                                   void *user);

typedef struct q4_img_open_cfg {
    const char *dit_path;
    const char *te_path;
    const char *vae_path;
    const char *dsp_lib_dir;
    bool        verify_sha256;
    bool        allow_byom;
    bool        force_cpu_ref;
    size_t      stream_slot_bytes; /* 0 => default 16 MiB */
} q4_img_open_cfg_t;

typedef struct q4_img_gen_req {
    const char        *prompt;
    const char        *ref_image_path; /* optional photo-edit input PNG */
    uint32_t           width;          /* 256..1536, multiple of 16 */
    uint32_t           height;         /* 256..1536, multiple of 16 */
    uint32_t           steps;          /* 0 => header default_steps */
    int64_t            seed;
    const char        *out_png_path;
    const char        *model_label;    /* optional IPTC provenance model label */
    q4_img_progress_cb progress_cb;
    void              *progress_user;
    /* Additive v1.5.0 parity & tokenizer hooks (all optional, NULL = default) */
    const char        *tokenizer_json_path; /* optional mllm_tokenizer.json path */
    const char        *token_ids_csv;       /* optional explicit CSV token IDs */
    const char        *dump_stage_dir;      /* optional dir to dump stage f32 bins */
    const char        *load_stage_dir;      /* optional dir to load stage f32 bins */
    /* Additive v1.5.1/v1.5.2 speed controls (0=safe default) */
    int32_t            dit_cache_mb;    /* <=0: Path A 2-slab default, >0: Path B MiB cap */
    float              fbcache_thresh;  /* 0.0f: default 0.08f, <0: off, >0: explicit thresh */
    bool               disable_gpu_vae; /* false: try Adreno OpenCL WanVAE w/ DSP/CPU fallback */
} q4_img_gen_req_t;

typedef struct q4_img_gen_stats {
    double                stage1_te_ms;
    double                stage2_dit_ms;
    double                stage3_vae_ms;
    double                total_ms;
    uint32_t              steps_completed;
    uint32_t              preview_frames_emitted;
    uint64_t              dsp_pcycles;
    q4_img_stream_stats_t stream;
    bool                  used_dsp;
    bool                  cancelled;
    /* Additive v1.5.1/v1.5.2 per-phase breakdown timers */
    double                te_io_ms;
    double                te_compute_ms;
    double                dit_io_ms;
    double                dit_dsp_ms;
    double                dit_glue_ms;
    uint32_t              dit_cached_blocks;
    uint32_t              fbcache_hits;
    double                vae_im2col_ms;
    double                vae_gemm_ms;
    double                vae_other_ms;
    bool                  vae_used_gpu;
} q4_img_gen_stats_t;

void             q4_img_open_cfg_default(q4_img_open_cfg_t *cfg);
int              q4_img_engine_open(const q4_img_open_cfg_t *cfg,
                                    q4_img_engine_t **out_eng,
                                    char *err_buf,
                                    size_t err_cap);
int              q4_img_engine_generate(q4_img_engine_t *eng,
                                        const q4_img_gen_req_t *req,
                                        q4_img_gen_stats_t *out_stats);
void             q4_img_engine_cancel(q4_img_engine_t *eng);
void             q4_img_engine_close(q4_img_engine_t *eng);
const char      *q4_img_engine_last_error(const q4_img_engine_t *eng);
void             q4_img_engine_get_caps(const q4_img_engine_t *eng,
                                        q4_img_dsp_caps_t *out_caps);

#ifdef __cplusplus
}
#endif

#endif /* Q4_IMG_RUNTIME_H */
