/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_tts_supertonic3.h — Self-Contained Pure-C11 Supertone/supertonic-3 TTS Engine
 *                        (Q4AU v1 model_kind = 5, Zero ONNXRuntime!)
 *
 * Replaces legacy SILMA-TTS (`model_kind = 2`) with ~99.2M-param non-autoregressive
 * 2-5 step ConvNeXt Flow-Matching + Duration Predictor + 25.3M Causal ConvNeXt
 * Autoencoder Vocoder:
 *   - 44.1 kHz studio PCM16/FP32 output (with optional target SR resampling)
 *   - 31 languages (incl. Arabic & English) + "na" language-agnostic fallback
 *   - 10 preset speaker styles (`M1`..`M5`, `F1`..`F5`)
 *   - 10 inline expressive tags (`<laugh>`, `<breath>`, `<sigh>`, `<cough>`,
 *     `<yawn>`, `<gasp>`, `<scream>`, `<throatclear>`, `<surprise>`, `<sad>`)
 *   - BigScience Open RAIL-M License metadata & Attachment A notice introspection
 *   - Fail-closed mmap container parser with FIPS 180-4 SHA-256 verification
 *   - ARMv8.0-A base NEON Conv1d/GEMM fast paths (`PER_TU_ARM64_BASE_C_ISA_LEAKS=0`)
 */

#ifndef Q4_TTS_SUPERTONIC3_H
#define Q4_TTS_SUPERTONIC3_H

#include "q4_audio_format.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Canonical Q4AU v1 model_kind assigned to Supertone/supertonic-3 */
#ifndef Q4_AUD_MODEL_SUPERTONIC3
#define Q4_AUD_MODEL_SUPERTONIC3 5u
#endif

#define Q4_ST3_SAMPLE_RATE       44100u
#define Q4_ST3_NUM_VOICES        10u
#define Q4_ST3_NUM_LANGS         31u
#define Q4_ST3_NUM_EXPR_TAGS     10u
#define Q4_ST3_DEFAULT_STEPS     5u
#define Q4_ST3_DEFAULT_SPEED     1.05f
#define Q4_ST3_DEFAULT_SILENCE_S 0.30f
#define Q4_ST3_MIN_SPEED         0.70f
#define Q4_ST3_MAX_SPEED         2.00f
#define Q4_ST3_MAX_STEPS         32u

typedef struct q4_tts_st3_ctx_s q4_tts_st3_ctx_t;

typedef struct q4_tts_st3_params_s {
    const char *voice;              /* "M1".."M5", "F1".."F5", or NULL => "M1" */
    const char *lang;               /* 31 ISO codes or "na" (NULL/"" => "na") */
    float       speed;              /* 0.7..2.0 (<= 0 => default 1.05f) */
    uint32_t    steps;              /* 1..32 ODE steps (0 => pack default, typically 5) */
    uint64_t    seed;               /* 0 => default deterministic seed; nonzero => exact seed */
    uint32_t    target_sample_rate; /* 0 or 44100 => native 44.1 kHz; e.g. 16000/24000 resampled */
    float       silence_sec;        /* silence inserted between text chunks (< 0 => 0.30f) */
} q4_tts_st3_params_t;

typedef struct q4_tts_st3_geom_s {
    uint32_t sample_rate;
    uint32_t base_chunk_size;
    uint32_t chunk_compress_factor;
    uint32_t latent_dim;
    uint32_t vocab_size;
    uint32_t dp_dim;
    uint32_t te_dim;
    uint32_t ve_dim;
    uint32_t ve_n_blocks;
    uint32_t voc_dim;
    uint32_t voc_conv_layers;
    uint32_t n_voices;
    uint32_t default_steps;
    float    normalizer_scale;
    float    cfg_scale;
    bool     has_open_rail_m_notice;
    bool     sha256_verified;
    size_t   file_size;
} q4_tts_st3_geom_t;

/* Default synthesis parameters initializer */
void q4_tts_supertonic3_default_params(q4_tts_st3_params_t *out_params);

/* Open / close / 8 GB RAM coexistence trim */
int  q4_tts_supertonic3_open(const char *q4aud_path,
                             bool verify_sha256,
                             int n_threads,
                             q4_tts_st3_ctx_t **out_ctx,
                             char *err_buf,
                             size_t err_cap);
void q4_tts_supertonic3_close(q4_tts_st3_ctx_t *ctx);
void q4_tts_supertonic3_advise_dontneed(q4_tts_st3_ctx_t *ctx);

/* Introspection & compliance helpers */
bool        q4_tts_supertonic3_get_geom(const q4_tts_st3_ctx_t *ctx, q4_tts_st3_geom_t *out_geom);
const char *q4_tts_supertonic3_model_name(const q4_tts_st3_ctx_t *ctx);
const char *q4_tts_supertonic3_license_notice(const q4_tts_st3_ctx_t *ctx);
uint32_t    q4_tts_supertonic3_list_voices(const q4_tts_st3_ctx_t *ctx,
                                           const char **out_names,
                                           uint32_t max_voices);
bool        q4_tts_supertonic3_is_lang_supported(const char *lang);
bool        q4_tts_supertonic3_is_expr_tag_supported(const char *tag);

/* Multilingual (31-lang + Arabic/Tashkeel + 10 `<tag>` expressions) normalizer & char-id mapper */
int  q4_tts_supertonic3_normalize_text(const char *utf8_in,
                                       const char *lang_opt,
                                       char *out_buf,
                                       size_t out_cap);
int  q4_tts_supertonic3_encode_text(const q4_tts_st3_ctx_t *ctx,
                                    const char *utf8_in,
                                    const char *lang_opt,
                                    uint32_t *out_ids,
                                    size_t max_ids,
                                    size_t *out_len);

/* Lock-free atomic barge-in abort (checked every ODE step & streaming chunk) */
void q4_tts_supertonic3_request_abort(q4_tts_st3_ctx_t *ctx);

/* Full synthesis APIs (FP32, PCM16, 44.1 kHz RIFF/WAV file, and 50 Hz streaming callback) */
int  q4_tts_supertonic3_synthesize_f32(q4_tts_st3_ctx_t *ctx,
                                       const char *utf8_text,
                                       const q4_tts_st3_params_t *params_opt,
                                       float **out_pcm_f32,
                                       size_t *out_n_samples,
                                       uint32_t *out_sample_rate,
                                       q4_tts_stats_t *out_stats);

int  q4_tts_supertonic3_synthesize_pcm16(q4_tts_st3_ctx_t *ctx,
                                         const char *utf8_text,
                                         const q4_tts_st3_params_t *params_opt,
                                         int16_t **out_pcm16,
                                         size_t *out_n_samples,
                                         uint32_t *out_sample_rate,
                                         q4_tts_stats_t *out_stats);

int  q4_tts_supertonic3_synthesize_to_wav(q4_tts_st3_ctx_t *ctx,
                                          const char *utf8_text,
                                          const q4_tts_st3_params_t *params_opt,
                                          const char *out_wav_path,
                                          q4_tts_stats_t *out_stats);

int  q4_tts_supertonic3_synthesize_stream(q4_tts_st3_ctx_t *ctx,
                                          const char *utf8_text,
                                          const q4_tts_st3_params_t *params_opt,
                                          q4_pcm_chunk_cb_t cb,
                                          void *user,
                                          q4_tts_stats_t *out_stats);

/* Deterministic exact-parity hook: runs DP + TextEnc + VE(from explicit z0) + Vocoder */
int  q4_tts_supertonic3_forward_parity(q4_tts_st3_ctx_t *ctx,
                                       const uint32_t *text_ids,
                                       size_t n_text_ids,
                                       const char *voice,
                                       float speed,
                                       uint32_t steps,
                                       const float *z0_tl_clat,
                                       uint32_t t_lat,
                                       float *out_duration_sec,
                                       float *out_latent_opt,
                                       float **out_pcm_f32,
                                       size_t *out_n_samples);

#ifdef __cplusplus
}
#endif

#endif /* Q4_TTS_SUPERTONIC3_H */
