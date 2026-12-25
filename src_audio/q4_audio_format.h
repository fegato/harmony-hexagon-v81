/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_audio_format.h — Canonical Q4AU v1 Binary Format & Public C11 API
 *                     for Harmony Offline Bilingual (AR+EN) Audio Engine
 *
 * Supports:
 *   - model_kind = 1 (Q4_AUD_MODEL_QWEN3_ASR_06B):
 *       Qwen/Qwen3-ASR-0.6B (Apache-2.0) — 128-bin log-Mel @ 16 kHz,
 *       18L AuT Conv2D+Transformer Encoder + 28L Qwen3-0.6B GQA/RoPE Decoder.
 *   - model_kind = 2 (Q4_AUD_MODEL_SILMA_TTS_V1_VOCOS):
 *       SILMA TTS v1 (Apache-2.0, 18L F5-TTS DiT) + Vocos 24 kHz (MIT, 8L ConvNeXt
 *       + ISTFTHead, 100-bin Mel @ 24 kHz).
 *
 * Zero external runtime dependencies, 100% pure C11 + ARM64 NEON/SDOT.
 */

#ifndef Q4_AUDIO_FORMAT_H
#define Q4_AUDIO_FORMAT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Error Codes
 * ========================================================================= */

#define Q4_AUD_OK             0
#define Q4_AUD_ERR_ARG       -1
#define Q4_AUD_ERR_IO        -2
#define Q4_AUD_ERR_FORMAT    -3
#define Q4_AUD_ERR_SHA256    -4
#define Q4_AUD_ERR_OOM       -5
#define Q4_AUD_ERR_NOTFOUND  -6
#define Q4_AUD_ERR_UNSUP     -7
#define Q4_AUD_ERR_INTERNAL  -8
#define Q4_AUD_ERR_ABORT     -9

/* =========================================================================
 * 2. Canonical Q4AU v1 Binary Container Layout (Exact 128 B Header + 128 B Entries)
 * ========================================================================= */

#define Q4_AUD_MAGIC_0           'Q'
#define Q4_AUD_MAGIC_1           '4'
#define Q4_AUD_MAGIC_2           'A'
#define Q4_AUD_MAGIC_3           'U'
#define Q4_AUD_FORMAT_VERSION    1u
#define Q4_AUD_HEADER_BYTES      128u
#define Q4_AUD_TENSOR_ENTRY_SIZE 128u
#define Q4_AUD_DATA_ALIGN        64u
#define Q4_AUD_MAX_TENSORS       16384u
#define Q4_AUD_MAX_META_BYTES    (16u * 1024u * 1024u)
#define Q4_AUD_MAX_VOCAB_BYTES   (64u * 1024u * 1024u)

typedef enum q4_audio_model_kind_e {
    Q4_AUD_MODEL_UNKNOWN            = 0,
    Q4_AUD_MODEL_QWEN3_ASR_06B      = 1, /* Qwen/Qwen3-ASR-0.6B (Apache-2.0) */
    Q4_AUD_MODEL_SILMA_TTS_V1_VOCOS = 2, /* SILMA TTS v1 (Apache-2.0) + Vocos 24kHz (MIT) */
    Q4_AUD_MODEL_COHERE_ASR2        = 3, /* CohereLabs/cohere-transcribe-2.0[-nano] (Apache-2.0) */
    Q4_AUD_MODEL_AUDAR_TTS_NEUCODEC = 4, /* Audar-TTS-V1-Flash (AudarAI Open v1.0) + NeuCodec (Apache-2.0) */
    Q4_AUD_MODEL_SUPERTONIC3        = 5  /* Supertone/supertonic-3 44.1 kHz 5-step Flow-Matching TTS (Open RAIL-M) */
} q4_audio_model_kind_t;
#define Q4_AUD_MODEL_SUPERTONIC3 Q4_AUD_MODEL_SUPERTONIC3

typedef enum q4_audio_qtype_e {
    Q4_AUD_QT_F32      = 0, /* IEEE-754 float32 (4 B/elem) */
    Q4_AUD_QT_F16      = 1, /* IEEE-754 float16 (2 B/elem) */
    Q4_AUD_QT_Q8_0_G32 = 2, /* 34 B/block: fp16 scale d + int8_t qs[32] */
    Q4_AUD_QT_Q4_0_G32 = 3, /* 18 B/block: fp16 scale d + uint8_t qs[16] (lo4=0..15, hi4=16..31, zp=8) */
    Q4_AUD_QT_BF16     = 4, /* bfloat16 (2 B/elem) */
    Q4_AUD_QT_Q5_0_G32 = 5, /* 22 B/block: fp16 scale d + uint8_t qh[4] + uint8_t qs[16] (5-bit sym [-16..+15]) */
    Q4_AUD_QT_Q5_0_4X4 = 6  /* 88 B/4-row x 32-elem superblock: fp16 d[4] + uint8_t qh[16] + uint8_t qs[64] */
} q4_audio_qtype_t;

/* Header flags bitmask */
#define Q4_AUD_FLAG_HAS_SHA256       (1u << 0) /* sha256[32] covers [128 .. file_size) */
#define Q4_AUD_FLAG_COMMERCIAL_OK    (1u << 1) /* Apache-2.0 / MIT commercial-safe pack */
#define Q4_AUD_FLAG_HAS_VOCOS        (1u << 2) /* Unified TTS pack includes Vocos 24kHz weights */
#define Q4_AUD_FLAG_BILINGUAL_AR_EN  (1u << 3) /* Supports Arabic + English */

/* Exact 128-byte little-endian file header (Python struct: "<4s9I5Q32s16s") */
typedef struct q4_audio_header_s {
    uint8_t  magic[4];          /* [0..3]   "Q4AU" */
    uint32_t version;           /* [4..7]   1 */
    uint32_t model_kind;        /* [8..11]  1=QWEN3_ASR_06B, 2=SILMA_TTS_V1_VOCOS */
    uint32_t flags;             /* [12..15] Q4_AUD_FLAG_* bitmask */
    uint32_t n_tensors;         /* [16..19] number of 128 B tensor entries */
    uint32_t sample_rate;       /* [20..23] 16000 (ASR) or 24000 (TTS/Vocos) */
    uint32_t n_mel_bins;        /* [24..27] 128 (ASR) or 100 (TTS/Vocos) */
    uint32_t n_fft;             /* [28..31] 400 (ASR) or 1024 (TTS/Vocos) */
    uint32_t hop_length;        /* [32..35] 160 (ASR) or 256 (TTS/Vocos) */
    uint32_t reserved0;         /* [36..39] explicit alignment pad (must be 0) */
    uint64_t meta_json_off;     /* [40..47] offset of UTF-8 JSON metadata (0 if absent) */
    uint64_t meta_json_len;     /* [48..55] byte length of metadata JSON */
    uint64_t vocab_off;         /* [56..63] offset of UTF-8 vocab blob (0 if absent) */
    uint64_t vocab_len;         /* [64..71] byte length of vocab blob */
    uint64_t tensor_table_off;  /* [72..79] offset of n_tensors * 128 B table */
    uint8_t  sha256[32];        /* [80..111] FIPS 180-4 SHA-256 over [128 .. file_size) */
    uint8_t  reserved[16];      /* [112..127] zero-filled */
} q4_audio_header_t;

/* Exact 128-byte little-endian tensor table entry (Python struct: "<64s6I2Q24s") */
typedef struct q4_audio_tensor_entry_s {
    char     name[64];          /* [0..63]  NUL-terminated canonical UTF-8 tensor name */
    uint32_t qtype;             /* [64..67] q4_audio_qtype_t (0..4) */
    uint32_t n_dims;            /* [68..71] 1..4 */
    uint32_t dims[4];           /* [72..87] shape [d0, d1, d2, d3] (unused dims = 0 or 1) */
    uint64_t data_off;          /* [88..95] 64-byte aligned payload offset in file */
    uint64_t byte_size;         /* [96..103] exact payload byte size */
    uint8_t  reserved[24];      /* [104..127] zero-filled */
} q4_audio_tensor_entry_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(q4_audio_header_t) == 128u, "q4_audio_header_t must be 128 bytes");
_Static_assert(offsetof(q4_audio_header_t, meta_json_off) == 40u, "meta_json_off at 40");
_Static_assert(offsetof(q4_audio_header_t, tensor_table_off) == 72u, "tensor_table_off at 72");
_Static_assert(offsetof(q4_audio_header_t, sha256) == 80u, "sha256 at 80");
_Static_assert(sizeof(q4_audio_tensor_entry_t) == 128u, "q4_audio_tensor_entry_t must be 128 bytes");
_Static_assert(offsetof(q4_audio_tensor_entry_t, qtype) == 64u, "qtype at 64");
_Static_assert(offsetof(q4_audio_tensor_entry_t, data_off) == 88u, "data_off at 88");
_Static_assert(offsetof(q4_audio_tensor_entry_t, reserved) == 104u, "reserved at 104");
#endif

/* Quantization block definitions (group size = 32) */
#define Q4_AUD_Q8_BLOCK_ELEMS     32u
#define Q4_AUD_Q8_BLOCK_BYTES     34u
#define Q4_AUD_Q4_BLOCK_ELEMS     32u
#define Q4_AUD_Q4_BLOCK_BYTES     18u
#define Q4_AUD_Q5_BLOCK_ELEMS     32u
#define Q4_AUD_Q5_BLOCK_BYTES     22u
#define Q4_AUD_Q5_4X4_ROWS         4u
#define Q4_AUD_Q5_4X4_BLOCK_BYTES 88u

/* =========================================================================
 * 3. Loader, SHA-256, Quantization & NEON Math Primitives (q4_audio_loader.c)
 * ========================================================================= */

typedef struct q4_audio_file_s {
    int                      fd;
    uint8_t                 *map_base;
    size_t                   file_size;
    bool                     is_mmap;
    q4_audio_header_t        hdr;
    q4_audio_tensor_entry_t *tensors;
    char                    *meta_json; /* NUL-terminated copy (or NULL) */
    uint8_t                 *vocab_buf; /* NUL-terminated heap copy (or NULL) */
    size_t                   vocab_len;
    bool                     sha256_verified;
    char                    *file_path; /* heap copy of opened path (or NULL) */
} q4_audio_file_t;

typedef struct q4_aud_sha256_ctx_s {
    uint32_t state[8];
    uint64_t total_len;
    uint8_t  buf[64];
    size_t   buf_len;
} q4_aud_sha256_ctx_t;

void     q4_aud_sha256_init(q4_aud_sha256_ctx_t *ctx);
void     q4_aud_sha256_update(q4_aud_sha256_ctx_t *ctx, const void *data, size_t len);
void     q4_aud_sha256_final(q4_aud_sha256_ctx_t *ctx, uint8_t out32[32]);
void     q4_aud_sha256(const uint8_t *data, size_t len, uint8_t out32[32]);
uint64_t q4_aud_now_ns(void);

int      q4_aud_validate_header(const q4_audio_header_t *hdr,
                                uint64_t file_size,
                                char *err_buf,
                                size_t err_cap);
int      q4_aud_validate_tensor_entry(const q4_audio_tensor_entry_t *te,
                                      uint64_t file_size,
                                      char *err_buf,
                                      size_t err_cap);
int      q4_aud_file_open(const char *path,
                          bool verify_sha256,
                          q4_audio_file_t **out_file,
                          char *err_buf,
                          size_t err_cap);
void     q4_aud_file_close(q4_audio_file_t *f);
/* 12 GB RAM coexistence trim: hint OS to reclaim read-only mmap pages via madvise(MADV_DONTNEED) */
void     q4_aud_file_advise_dontneed(q4_audio_file_t *f);

const q4_audio_tensor_entry_t *q4_aud_find_tensor(const q4_audio_file_t *f, const char *name);
const uint8_t *q4_aud_tensor_data(const q4_audio_file_t *f,
                                  const q4_audio_tensor_entry_t *te);
size_t   q4_aud_expected_bytes(uint32_t qtype, uint32_t n_dims, const uint32_t dims[4]);

/* Minimal zero-dep JSON metadata helpers */
bool     q4_aud_meta_get_u32(const char *json, const char *key, uint32_t *out_val);
bool     q4_aud_meta_get_f32(const char *json, const char *key, float *out_val);
bool     q4_aud_meta_get_str(const char *json, const char *key, char *out_buf, size_t cap);

/* IEEE-754 FP16 / BF16 helpers */
float    q4_aud_fp16_to_f32(uint16_t h);
uint16_t q4_aud_f32_to_fp16(float f);
float    q4_aud_bf16_to_f32(uint16_t b);
uint16_t q4_aud_f32_to_bf16(float f);

/* Quantize/dequantize row helpers (useful for tests & converters) */
void     q4_aud_quantize_q8_0(const float *src, uint8_t *dst, size_t n_elems);
void     q4_aud_dequantize_q8_0(const uint8_t *src, float *dst, size_t n_elems);
void     q4_aud_quantize_q4_0(const float *src, uint8_t *dst, size_t n_elems);
void     q4_aud_dequantize_q4_0(const uint8_t *src, float *dst, size_t n_elems);
void     q4_aud_quantize_q5_0(const float *src, uint8_t *dst, size_t n_elems);
void     q4_aud_dequantize_q5_0(const uint8_t *src, float *dst, size_t n_elems);
void     q4_aud_repack_q5_0_to_4x4(const uint8_t *src_q5_rows,
                                   uint8_t *dst_4x4,
                                   uint32_t N,
                                   uint32_t K);
void     q4_aud_dequantize_q5_0_4x4_row(const uint8_t *src_4x4,
                                        uint32_t row,
                                        uint32_t K,
                                        float *dst);
int      q4_aud_tensor_to_f32(const q4_audio_file_t *f,
                              const q4_audio_tensor_entry_t *te,
                              float *out_f32,
                              size_t max_elems);
int      q4_aud_tensor_row_to_f32(const q4_audio_file_t *f,
                                  const q4_audio_tensor_entry_t *te,
                                  uint32_t row,
                                  float *out_row,
                                  uint32_t k_cols);

/* Reusable GEMM scratch release (0 MB idle audio RAM on close) & disjoint worker pools */
typedef void (*q4_aud_par_fn_t)(void *ctx, int tid, int nt);
void     q4_aud_thread_set_pool(int pool_id); /* 0 = primary (LLM/ASR), 1 = disjoint secondary (NeuCodec) */
void     q4_aud_parallel_for(q4_aud_par_fn_t fn, void *ctx, int n_threads);
void     q4_aud_scratch_release(void);

/* ARM64 NEON SDOT / FMA (or scalar C11) GEMV & Tiled M-Batched GEMM:
 *   Y[m, n] = bias[n] + sum_k X[m, k] * W[n, k]  (W is [N, K] in any q4_audio_qtype_t) */
void     q4_aud_gemv(const uint8_t *w_data,
                     uint32_t qtype,
                     uint32_t N,
                     uint32_t K,
                     const float *bias_opt,
                     const float *x,
                     float *y,
                     int n_threads);
/* Fused 3-way GEMV sharing input x (1 activation quantize + 1 thread-pool barrier; Q+K+V) */
void     q4_aud_gemv_multi3(const uint8_t *w0, uint32_t qt0, uint32_t N0, const float *b0_opt, float *y0,
                            const uint8_t *w1, uint32_t qt1, uint32_t N1, const float *b1_opt, float *y1,
                            const uint8_t *w2, uint32_t qt2, uint32_t N2, const float *b2_opt, float *y2,
                            uint32_t K, const float *x, int n_threads);
/* Fused SwiGLU GEMV: y_out[n] = silu(dot(w_gate[n], x) + b_gate) * (dot(w_up[n], x) + b_up)
 * (1 activation quantize + 1 thread-pool barrier + zero up[] DRAM write/read!) */
void     q4_aud_gemv_swiglu(const uint8_t *w_gate, uint32_t qt_gate, const float *b_gate_opt,
                            const uint8_t *w_up,   uint32_t qt_up,   const float *b_up_opt,
                            uint32_t N, uint32_t K, const float *x, float *y_out, int n_threads);
void     q4_aud_gemm_q8_0(const uint8_t *w_data,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K,
                          const float *bias_opt,
                          const float *X,
                          float *Y,
                          int n_threads);
void     q4_aud_gemm_q4_0(const uint8_t *w_data,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K,
                          const float *bias_opt,
                          const float *X,
                          float *Y,
                          int n_threads);
void     q4_aud_gemm_q5_0(const uint8_t *w_data,
                          uint32_t M,
                          uint32_t N,
                          uint32_t K,
                          const float *bias_opt,
                          const float *X,
                          float *Y,
                          int n_threads);
void     q4_aud_gemm_q5_0_4x4(const uint8_t *w_data,
                              uint32_t M,
                              uint32_t N,
                              uint32_t K,
                              const float *bias_opt,
                              const float *X,
                              float *Y,
                              int n_threads);
void     q4_aud_gemm(const uint8_t *w_data,
                     uint32_t qtype,
                     uint32_t M,
                     uint32_t N,
                     uint32_t K,
                     const float *bias_opt,
                     const float *X,
                     float *Y,
                     int n_threads);
/* Shared-A multi-projection GEMM: packs A once for n_proj (1..3) projections sharing X */
void     q4_aud_gemm_multi(uint32_t n_proj,
                           const uint8_t *const *w_ptrs,
                           const uint32_t *qtypes,
                           const uint32_t *Ns,
                           const float *const *biases_opt,
                           float *const *Ys,
                           uint32_t M,
                           uint32_t K,
                           const float *X,
                           int n_threads);
int      q4_aud_linear_tensor(const q4_audio_file_t *f,
                              const q4_audio_tensor_entry_t *w_te,
                              const q4_audio_tensor_entry_t *b_te_opt,
                              const float *X,
                              float *Y,
                              uint32_t M,
                              int n_threads);

/* Neural math primitives */
void     q4_aud_rmsnorm(const float *x, const float *gamma, float *y,
                        uint32_t n_rows, uint32_t dim, float eps);
void     q4_aud_layernorm(const float *x, const float *gamma, const float *beta,
                          float *y, uint32_t n_rows, uint32_t dim, float eps);
void     q4_aud_groupnorm(const float *x, const float *gamma, const float *beta,
                          float *y, uint32_t T, uint32_t C, uint32_t n_groups, float eps);
void     q4_aud_gelu_inplace(float *x, size_t n);
void     q4_aud_silu_inplace(float *x, size_t n);
void     q4_aud_softmax_inplace(float *x, uint32_t n);
void     q4_aud_apply_rope_neox(float *x, uint32_t n_tok, uint32_t pos_offset,
                                uint32_t n_heads, uint32_t head_dim, float theta);
void     q4_aud_apply_rope_interleaved(float *x, uint32_t n_tok, uint32_t pos_offset,
                                       uint32_t n_heads, uint32_t head_dim, float theta);

/* =========================================================================
 * 4. Pure-C Audio DSP Front-End & Vocoder Primitives (q4_audio_dsp.c)
 * ========================================================================= */

typedef struct q4_aud_wav_s {
    float   *samples;     /* mono FP32 in [-1.0, +1.0], caller frees via free() */
    size_t   n_samples;
    uint32_t sample_rate;
} q4_aud_wav_t;

int  q4_aud_wav_read_mono(const char *path, q4_aud_wav_t *out_wav);
int  q4_aud_wav_write_pcm16(const char *path,
                            const float *samples,
                            size_t n_samples,
                            uint32_t sample_rate);
int  q4_aud_resample_linear(const float *in,
                            size_t n_in,
                            uint32_t sr_in,
                            uint32_t sr_out,
                            float **out_samples,
                            size_t *out_n);

/* Arbitrary-length FFT/IFFT (Radix-2 for powers of 2, Bluestein Chirp-Z for general N like 400) */
int  q4_aud_fft_c2c(float *re, float *im, uint32_t n, bool inverse);

/* STFT & ISTFT (periodic Hann window, center reflect padding, overlap-add normalization)
 *   stft output layout: [n_frames, n_fft/2 + 1] for both out_re and out_im */
int  q4_aud_stft(const float *pcm,
                 size_t n_samples,
                 uint32_t n_fft,
                 uint32_t hop_length,
                 bool center_reflect,
                 float **out_re,
                 float **out_im,
                 uint32_t *out_n_frames);
int  q4_aud_istft(const float *spec_re,
                  const float *spec_im,
                  uint32_t n_frames,
                  uint32_t n_fft,
                  uint32_t hop_length,
                  bool center_trimmed,
                  size_t target_len, /* 0 => full (n_frames-1)*hop or trimmed length */
                  float **out_pcm,
                  size_t *out_n_samples);
/* Exact NeuCodec/Vocos "same" padding ISTFT (pad = (n_fft - hop_length) / 2, output = n_frames * hop_length) */
int  q4_aud_istft_same(const float *spec_re,
                       const float *spec_im,
                       uint32_t n_frames,
                       uint32_t n_fft,
                       uint32_t hop_length,
                       float **out_pcm,
                       size_t *out_n_samples);

/* True 50 Hz (20 ms) streaming PCM16 chunk callback:
 *   - pcm16:       fixed 20 ms chunk (sample_rate / 50 samples: 480 @ 24 kHz, 320 @ 16 kHz;
 *                  final tail chunk may be <= chunk_samples)
 *   - n_samples:   number of int16 samples in this chunk (> 0)
 *   - sample_rate: output sample rate (e.g. 24000 or 16000)
 *   - is_final:    true on the final chunk of the utterance
 *   - user:        opaque caller context
 *   Returns true to continue streaming, or false for immediate barge-in abort (<= 20 ms). */
typedef bool (*q4_pcm_chunk_cb_t)(const int16_t *pcm16,
                                  size_t n_samples,
                                  uint32_t sample_rate,
                                  bool is_final,
                                  void *user);

/* Incremental streaming NeuCodec "same"-padding ISTFT emitting exact 50 Hz (20 ms) PCM16
 * chunks during overlap-add (checking cb every chunk for <= 20 ms barge-in abort) with
 * 0-ULP bit-exact concatenation parity vs q4_aud_istft_same + q4_aud_resample_linear. */
int  q4_aud_istft_same_stream_pcm16(const float *spec_re,
                                    const float *spec_im,
                                    uint32_t n_frames,
                                    uint32_t n_fft,
                                    uint32_t hop_length,
                                    uint32_t src_sample_rate,
                                    uint32_t target_sample_rate,
                                    q4_pcm_chunk_cb_t cb,
                                    void *user,
                                    size_t *out_emitted_samples,
                                    uint32_t *out_final_sr,
                                    bool *out_cancelled);

/* Stream FP32 waveform as exact 50 Hz (20 ms) PCM16 chunks with 0-ULP parity vs batch */
int  q4_aud_stream_f32_pcm16_50hz(const float *pcm_f32,
                                  size_t n_in,
                                  uint32_t src_sample_rate,
                                  uint32_t target_sample_rate,
                                  q4_pcm_chunk_cb_t cb,
                                  void *user,
                                  size_t *out_emitted_samples,
                                  uint32_t *out_final_sr,
                                  bool *out_cancelled);

/* Stateful O(1)-RAM incremental 50 Hz PCM16 resampler/chunker for multi-chunk streaming TTS */
typedef struct q4_aud_inc_streamer_s q4_aud_inc_streamer_t;
q4_aud_inc_streamer_t *q4_aud_inc_streamer_create(uint32_t src_sample_rate,
                                                  uint32_t target_sample_rate,
                                                  q4_pcm_chunk_cb_t cb,
                                                  void *user);
int  q4_aud_inc_streamer_push(q4_aud_inc_streamer_t *st,
                              const float *pcm_f32,
                              size_t n_samples,
                              bool is_final);
void q4_aud_inc_streamer_stats(const q4_aud_inc_streamer_t *st,
                               size_t *out_emitted_samples,
                               uint32_t *out_final_sr,
                               bool *out_cancelled);
void q4_aud_inc_streamer_destroy(q4_aud_inc_streamer_t *st);

/* 128-bin Whisper/Qwen3 log-Mel spectrogram (16 kHz, n_fft=400, hop=160)
 * Output shape: [n_mel_bins, n_frames] row-major (mel bin outer, time frame inner). */
int  q4_aud_mel_whisper_128(const float *pcm_16k,
                            size_t n_samples,
                            uint32_t sample_rate,
                            uint32_t n_fft,
                            uint32_t hop_length,
                            uint32_t n_mel_bins,
                            float **out_mel,
                            uint32_t *out_n_frames);

/* 128-bin Cohere Transcribe 2.0 log-Mel spectrogram (16 kHz, preemph=0.97, n_fft=512,
 * win_length=400, hop=160, constant zero-pad, log(x + 2^-24), per-feature z-score norm).
 * Output shape: [n_frames, n_mel_bins] row-major (time outer, mel inner). */
int  q4_aud_mel_cohere_128(const float *pcm_16k,
                           size_t n_samples,
                           uint32_t sample_rate,
                           uint32_t n_fft,
                           uint32_t win_length,
                           uint32_t hop_length,
                           uint32_t n_mel_bins,
                           float preemphasis,
                           const float *fb_opt,
                           const float *window_opt,
                           float **out_mel_tm,
                           uint32_t *out_n_frames);

/* Incremental streaming Cohere 128-bin raw log-Mel front-end (0-ULP exact vs q4_aud_mel_cohere_128) */
typedef struct q4_aud_mel_cohere_stream_s q4_aud_mel_cohere_stream_t;
q4_aud_mel_cohere_stream_t *q4_aud_mel_cohere_stream_create(uint32_t sample_rate,
                                                            uint32_t n_fft,
                                                            uint32_t win_length,
                                                            uint32_t hop_length,
                                                            uint32_t n_mel_bins,
                                                            float preemphasis,
                                                            const float *fb_opt,
                                                            const float *window_opt);
int  q4_aud_mel_cohere_stream_feed_f32(q4_aud_mel_cohere_stream_t *ms,
                                       const float *pcm_16k,
                                       size_t n_samples,
                                       uint32_t *out_total_frames);
int  q4_aud_mel_cohere_stream_finish(q4_aud_mel_cohere_stream_t *ms,
                                     uint32_t *out_total_frames);
const float *q4_aud_mel_cohere_stream_raw_mel(const q4_aud_mel_cohere_stream_t *ms,
                                              uint32_t *out_n_frames,
                                              uint32_t *out_n_mels);
int  q4_aud_mel_cohere_stream_copy_norm_slice(const q4_aud_mel_cohere_stream_t *ms,
                                              uint32_t start_frame,
                                              uint32_t n_frames,
                                              float *out_norm_tm);
void q4_aud_mel_cohere_stream_destroy(q4_aud_mel_cohere_stream_t *ms);

/* 100-bin Vocos log-Mel spectrogram (24 kHz, n_fft=1024, hop=256, Slaney/log(clamp(x, 1e-7)))
 * Output shape: [n_mel_bins, n_frames] row-major. */
int  q4_aud_mel_vocos_100(const float *pcm_24k,
                          size_t n_samples,
                          uint32_t sample_rate,
                          uint32_t n_fft,
                          uint32_t hop_length,
                          uint32_t n_mel_bins,
                          float **out_mel,
                          uint32_t *out_n_frames);

/* =========================================================================
 * 4b. Real-Time Zero-Alloc Dual-Band Spectral+Energy VAD (q4_audio_vad.c)
 * ========================================================================= */

typedef struct q4_aud_vad_state_s {
    float    noise_floor_rms;    /* adaptive EMA noise-floor RMS (linear) */
    float    noise_floor_speech; /* adaptive speech-band RMS EMA */
    float    smooth_prob;        /* smoothed speech probability 0.0f..1.0f */
    float    dc_x1;              /* DC-blocker previous input sample */
    float    dc_y1;              /* DC-blocker previous output sample */
    float    hp_z1;              /* 300 Hz 2nd-order Butterworth HPF state */
    float    hp_z2;
    float    lp_z1;              /* 3400 Hz 2nd-order Butterworth LPF state */
    float    lp_z2;
    uint32_t sample_rate_cached;
    float    hp_b0, hp_b1, hp_b2, hp_a1, hp_a2;
    float    lp_b0, lp_b1, lp_b2, lp_a1, lp_a2;
    uint32_t speech_onset_ms;    /* sustained candidate speech counter (ms) */
    uint32_t silence_hang_ms;    /* hangover countdown (ms) */
    uint32_t frame_count;        /* frames observed since reset */
    float    env_mean;           /* EMA of speech-band frame RMS for stationarity tracking */
    float    env_var;            /* EMA of squared deviation from env_mean */
    float    min_win_rms;        /* running minimum speech-band RMS in 1.5 s window */
    uint32_t min_win_ms;         /* elapsed ms in current minimum-statistics window */
    uint32_t stationary_ms;      /* sustained flat-envelope stationary duration (ms) */
    bool     in_speech;          /* latched hysteresis state */
    bool     initialized;
} q4_aud_vad_state_t;

void  q4_vad_init(q4_aud_vad_state_t *st);
void  q4_vad_reset(q4_aud_vad_state_t *st);
float q4_vad_step(q4_aud_vad_state_t *st,
                  const int16_t *pcm16,
                  size_t n_samples,
                  uint32_t sample_rate);

/* =========================================================================
 * 5. Offline Bilingual ASR (Qwen3-ASR-0.6B) & TTS (SILMA v1 + Vocos 24kHz)
 * ========================================================================= */

typedef struct q4_asr_ctx_s         q4_asr_ctx_t;
typedef struct q4_asr_cohere2_ctx_s q4_asr_cohere2_ctx_t;
typedef struct q4_tts_ctx_s         q4_tts_ctx_t;
typedef struct q4_tts_audar_ctx_s   q4_tts_audar_ctx_t;

typedef struct q4_asr_segment_s {
    char    *text;      /* UTF-8 word/phrase segment (freed by q4_asr_result_free) */
    uint32_t start_ms;  /* monotonic: 0 <= start_ms <= end_ms <= duration_ms */
    uint32_t end_ms;
    float    conf;      /* alignment confidence in [0.0f, 1.0f] */
} q4_asr_segment_t;

typedef struct q4_asr_result_s {
    char             *text;          /* UTF-8 Arabic/English transcript, caller free() via q4_asr_result_free */
    char              language[16];  /* detected/hinted language tag ("ar", "en", "ar-en", "auto") */
    double            audio_sec;     /* input audio duration in seconds */
    double            elapsed_ms;    /* wall-clock transcription time in ms */
    double            rtf;           /* real-time factor = (elapsed_ms/1000) / audio_sec */
    uint32_t          n_tokens;      /* decoded text token count */
    q4_asr_segment_t *segments;      /* monotonic word/phrase timestamps (freed by q4_asr_result_free) */
    uint32_t          n_segments;    /* count of timestamped segments */
} q4_asr_result_t;

typedef struct q4_asr_cohere2_geom_s {
    uint32_t enc_layers;
    uint32_t enc_dim;
    uint32_t enc_heads;
    uint32_t enc_ffn_dim;
    uint32_t dec_layers;
    uint32_t dec_dim;
    uint32_t dec_heads;
    uint32_t dec_kv_heads;
    uint32_t dec_ca_kv_heads;
    uint32_t dec_head_dim;
    uint32_t dec_ffn_dim;
    uint32_t vocab_size;
    uint32_t subsampling_factor;
    bool     has_aux_ctc;
} q4_asr_cohere2_geom_t;

typedef struct q4_tts_stats_s {
    double   audio_sec;    /* synthesized audio duration in seconds */
    double   elapsed_ms;   /* wall-clock synthesis time in ms */
    double   rtf;          /* real-time factor */
    uint32_t n_frames;     /* generated mel frame count */
    uint32_t n_steps;      /* ODE solver steps executed */
    uint32_t sample_rate;  /* output sample rate (24000) */
} q4_tts_stats_t;

int  q4_asr_open(const char *q4aud_path, bool verify_sha256, int n_threads,
                 q4_asr_ctx_t **out_ctx, char *err_buf, size_t err_cap);
void q4_asr_close(q4_asr_ctx_t *ctx);
int  q4_asr_transcribe_wav(q4_asr_ctx_t *ctx,
                           const char *wav_path,
                           const char *lang_hint_opt,
                           q4_asr_result_t *out_res);
int  q4_asr_transcribe_pcm16(q4_asr_ctx_t *ctx,
                             const int16_t *pcm16,
                             size_t n_samples,
                             uint32_t sample_rate,
                             const char *lang_hint_opt,
                             q4_asr_result_t *out_res);
void q4_asr_result_free(q4_asr_result_t *res);
const char *q4_asr_model_name(const q4_asr_ctx_t *ctx);
bool q4_asr_get_cohere2_geom(const q4_asr_ctx_t *ctx, q4_asr_cohere2_geom_t *out_geom);
int  q4_asr_build_vad_segments(const float *pcm,
                               size_t n_samples,
                               uint32_t sample_rate,
                               uint32_t offset_ms,
                               const char *text,
                               q4_asr_segment_t **out_segments,
                               uint32_t *out_n_segments);

/* Incremental Chunked Streaming ASR Session API (additive, zero JNI break):
 *   - Q4_ASR_STREAM_MODE_EXACT:   computes STFT + log-Mel + running stats during speech;
 *                                 runs single exact encoder pass on finish (0-ULP vs offline!).
 *   - Q4_ASR_STREAM_MODE_CHUNKED: incrementally computes Mel + overlapped FastConformer
 *                                 + Decoder Cross-Attention K/V chunks while the user speaks,
 *                                 slashing post-VAD finish() latency to ~20-50 ms! */
typedef enum q4_asr_stream_mode_e {
    Q4_ASR_STREAM_MODE_EXACT   = 0,
    Q4_ASR_STREAM_MODE_CHUNKED = 1
} q4_asr_stream_mode_t;

typedef struct q4_asr_stream_cfg_s {
    uint32_t             sample_rate;   /* input PCM16 sample rate (0 => 16000 Hz) */
    q4_asr_stream_mode_t mode;          /* CHUNKED (default) or EXACT */
    uint32_t             chunk_ms;      /* CHUNKED core window in ms (default 1600 ms) */
    uint32_t             left_ctx_ms;   /* CHUNKED left overlap context in ms (default 320 ms) */
    uint32_t             right_ctx_ms;  /* CHUNKED right lookahead context in ms (default 160 ms) */
    const char          *lang_hint_opt; /* optional language hint ("ar", "en", "auto", "auto:ar", ...) */
} q4_asr_stream_cfg_t;

typedef struct q4_asr_stream_stats_s {
    size_t   samples_fed;
    uint32_t mel_frames_computed;
    uint32_t chunks_encoded_online;
    uint32_t enc_frames_online;
    uint32_t enc_frames_finish;
    double   feed_compute_ms;
    double   finish_latency_ms;
} q4_asr_stream_stats_t;

typedef struct q4_asr_stream_s         q4_asr_stream_t;
typedef struct q4_asr_cohere2_stream_s q4_asr_cohere2_stream_t;

void q4_asr_stream_cfg_default(q4_asr_stream_cfg_t *cfg);
int  q4_asr_stream_begin(q4_asr_ctx_t *ctx,
                         const q4_asr_stream_cfg_t *cfg_opt,
                         q4_asr_stream_t **out_stream);
int  q4_asr_stream_feed_pcm16(q4_asr_stream_t *st,
                              const int16_t *pcm16,
                              size_t n_samples);
int  q4_asr_stream_finish(q4_asr_stream_t *st,
                          q4_asr_result_t *out_res,
                          q4_asr_stream_stats_t *out_stats_opt);
void q4_asr_stream_destroy(q4_asr_stream_t *st);

/* Internal Cohere Transcribe 2.0 (model_kind=3) dispatch hooks (q4_asr_cohere2.c) */
int  q4_asr_cohere2_open_from_file(q4_audio_file_t *f, int n_threads,
                                   q4_asr_cohere2_ctx_t **out_ctx,
                                   char *err_buf, size_t err_cap);
void q4_asr_cohere2_close(q4_asr_cohere2_ctx_t *ctx);
int  q4_asr_cohere2_transcribe_f32(q4_asr_cohere2_ctx_t *ctx,
                                   const float *pcm_16k,
                                   size_t n_samples,
                                   const char *lang_hint_opt,
                                   uint64_t t0_ns,
                                   q4_asr_result_t *out_res);
int  q4_asr_cohere2_stream_begin(q4_asr_cohere2_ctx_t *ctx,
                                 const q4_asr_stream_cfg_t *cfg_opt,
                                 q4_asr_cohere2_stream_t **out_stream);
int  q4_asr_cohere2_stream_feed_f32(q4_asr_cohere2_stream_t *st,
                                    const float *pcm_16k,
                                    size_t n_samples);
int  q4_asr_cohere2_stream_finish(q4_asr_cohere2_stream_t *st,
                                  q4_asr_result_t *out_res,
                                  q4_asr_stream_stats_t *out_stats_opt);
void q4_asr_cohere2_stream_destroy(q4_asr_cohere2_stream_t *st);
const char *q4_asr_cohere2_model_name(const q4_asr_cohere2_ctx_t *ctx);
bool q4_asr_cohere2_get_geom(const q4_asr_cohere2_ctx_t *ctx, q4_asr_cohere2_geom_t *out_geom);

/* F5-TTS Sway Sampling ODE time warping (default sway_coef = -1.0f, monotone 0 -> 1) */
#define Q4_AUD_TTS_CONV_DEFAULT_STEPS 10u
#define Q4_AUD_TTS_SWAY_COEF          (-1.0f)
float q4_tts_sway_time(float t, float sway_coef);

int  q4_tts_open(const char *q4aud_path, bool verify_sha256, int n_threads,
                 q4_tts_ctx_t **out_ctx, char *err_buf, size_t err_cap);
void q4_tts_close(q4_tts_ctx_t *ctx);
int  q4_tts_synthesize_to_wav(q4_tts_ctx_t *ctx,
                              const char *utf8_text,
                              const char *lang_hint_opt,
                              const char *out_wav_path,
                              float speed,
                              uint32_t ode_steps, /* 0 => default 10-step Sway */
                              bool use_midpoint,
                              q4_tts_stats_t *out_stats);
int  q4_tts_synthesize_pcm16(q4_tts_ctx_t *ctx,
                             const char *utf8_text,
                             const char *lang_hint_opt,
                             float speed,
                             uint32_t ode_steps,          /* 0 => default 10-step conversational Euler Sway */
                             bool use_midpoint,
                             uint32_t target_sample_rate, /* 0 or 24000 => native 24kHz; 16000 => AEC 3:2 resampled */
                             int16_t **out_pcm16,         /* caller frees via free() */
                             size_t *out_n_samples,
                             uint32_t *out_sample_rate,
                             q4_tts_stats_t *out_stats);
int  q4_tts_synthesize_pcm16_stream(q4_tts_ctx_t *ctx,
                                    const char *utf8_text,
                                    const char *lang_hint_opt,
                                    float speed,
                                    uint32_t ode_steps,
                                    bool use_midpoint,
                                    uint32_t target_sample_rate,
                                    q4_pcm_chunk_cb_t cb,
                                    void *user,
                                    q4_tts_stats_t *out_stats);
const char *q4_tts_model_name(const q4_tts_ctx_t *ctx);
uint32_t    q4_tts_get_model_kind(const q4_tts_ctx_t *ctx);
uint32_t    q4_tts_get_sample_rate(const q4_tts_ctx_t *ctx);

/* Thread-safe atomic barge-in abort (checked every LLM / ODE / codec step for <= 20 ms stop) */
void q4_tts_request_abort(q4_tts_ctx_t *ctx);
void q4_tts_audar_request_abort(q4_tts_audar_ctx_t *ctx);

/* Optional per-token step observer & last-stream diagnostics (TTFA / incremental flushes / abort) */
typedef bool (*q4_tts_step_hook_t)(uint32_t step_idx, uint32_t n_codes_so_far, void *user);
void q4_tts_set_step_hook(q4_tts_ctx_t *ctx, q4_tts_step_hook_t hook, void *user);
void q4_tts_audar_set_step_hook(q4_tts_audar_ctx_t *ctx, q4_tts_step_hook_t hook, void *user);
/* Toggle ASYNC (disjoint consumer pipeline, default when n_threads >= 2) vs SYNC (0-ULP parity fallback) */
void q4_tts_set_stream_async(q4_tts_ctx_t *ctx, bool enable_async);
void q4_tts_audar_set_stream_async(q4_tts_audar_ctx_t *ctx, bool enable_async);
bool q4_tts_get_last_stream_info(const q4_tts_ctx_t *ctx,
                                 uint32_t *out_ttfa_codes,
                                 uint32_t *out_total_codes,
                                 uint32_t *out_n_flushes,
                                 bool *out_aborted);
bool q4_tts_audar_get_last_stream_info(const q4_tts_audar_ctx_t *ctx,
                                       uint32_t *out_ttfa_codes,
                                       uint32_t *out_total_codes,
                                       uint32_t *out_n_flushes,
                                       bool *out_aborted);

/* Internal Audar-TTS-V1-Flash + NeuCodec (model_kind=4) dispatch hooks (q4_tts_audar.c) */
int  q4_tts_audar_open_from_file(q4_audio_file_t *f, int n_threads,
                                 q4_tts_audar_ctx_t **out_ctx,
                                 char *err_buf, size_t err_cap);
void q4_tts_audar_close(q4_tts_audar_ctx_t *ctx);
void q4_tts_audar_clear_prefix_cache(q4_tts_audar_ctx_t *ctx);
/* Atomic, SHA-256-verified on-disk voice-prefix KV cache (.q4vkv v1, bounded size, fail-closed) */
#define Q4_AUD_PREFIX_SRC_MISS     0
#define Q4_AUD_PREFIX_SRC_RAM_HIT  1
#define Q4_AUD_PREFIX_SRC_DISK_HIT 2
void q4_tts_set_prefix_cache_dir(q4_tts_ctx_t *ctx, const char *dir_or_null);
void q4_tts_audar_set_prefix_cache_dir(q4_tts_audar_ctx_t *ctx, const char *dir_or_null);
void q4_tts_audar_set_prefix_cache_max_bytes(q4_tts_audar_ctx_t *ctx, size_t max_bytes);
bool q4_tts_get_last_prefix_source(const q4_tts_ctx_t *ctx, int *out_source);
bool q4_tts_audar_get_last_prefix_source(const q4_tts_audar_ctx_t *ctx, int *out_source);
int  q4_tts_audar_synthesize_f32(q4_tts_audar_ctx_t *ctx,
                                 const char *utf8_text,
                                 const char *lang_hint_opt,
                                 float speed,
                                 uint32_t max_tokens_opt,
                                 bool deterministic_opt,
                                 float **out_pcm_f32,
                                 size_t *out_n_pcm,
                                 uint32_t *out_sr,
                                 uint32_t *out_frames,
                                 uint32_t *out_steps);
int  q4_tts_audar_synthesize_stream(q4_tts_audar_ctx_t *ctx,
                                    const char *utf8_text,
                                    const char *lang_hint_opt,
                                    float speed,
                                    uint32_t max_tokens_opt,
                                    bool deterministic_opt,
                                    uint32_t target_sample_rate,
                                    q4_pcm_chunk_cb_t cb,
                                    void *user,
                                    size_t *out_emitted_samples,
                                    uint32_t *out_sr,
                                    uint32_t *out_frames,
                                    uint32_t *out_steps,
                                    bool *out_cancelled);
int  q4_tts_audar_decode_codes(const q4_tts_audar_ctx_t *ctx,
                               const uint32_t *codes,
                               uint32_t n_codes,
                               float **out_pcm_f32,
                               size_t *out_n_pcm);

/* Unified Engine Context used by JNI & CLI (includes per-session VAD state) */
typedef struct q4_audio_engine_s {
    q4_asr_ctx_t      *asr;
    q4_tts_ctx_t      *tts;
    int                n_threads;
    q4_aud_vad_state_t vad;
    void              *vad_mutex; /* opaque pthread_mutex_t* allocated on open */
} q4_audio_engine_t;

float q4_audio_engine_vad_step(q4_audio_engine_t *eng,
                               const int16_t *pcm16,
                               size_t n_samples,
                               uint32_t sample_rate);
void  q4_audio_engine_vad_reset(q4_audio_engine_t *eng);
void  q4_audio_engine_tts_abort(q4_audio_engine_t *eng);

int  q4_audio_engine_open(const char *asr_path_opt,
                          const char *tts_path_opt,
                          bool verify_sha256,
                          int n_threads,
                          q4_audio_engine_t **out_eng,
                          char *err_buf,
                          size_t err_cap);
void q4_audio_engine_close(q4_audio_engine_t *eng);
int  q4_audio_engine_get_capabilities_json(const q4_audio_engine_t *eng,
                                           char *out_json,
                                           size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* Q4_AUDIO_FORMAT_H */
