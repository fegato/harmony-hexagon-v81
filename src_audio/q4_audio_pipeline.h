/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_audio_pipeline.h — Zero-Stall Async Pipelined Streaming NeuCodec Worker
 *
 * Decouples autoregressive acoustic-token generation (e.g., Audar-TTS-V1-Flash
 * at 50 Hz) from chunked neural vocoder synthesis (NeuCodec 16/25-token windows)
 * via a lock-safe, bounded ring-buffer producer/consumer pipeline with:
 *   - Configurable causal left context (default 4 tokens = 80 ms) and
 *     symmetric right lookahead (default 2 tokens = 40 ms) to eliminate
 *     bidirectional RoFormer/Conv1d boundary artifacts while trimming recompute.
 *   - Phase-aligned raised-cosine Hann overlap-add crossfade (default 48 samples
 *     = 2.0 ms @ 24 kHz) for zero clicks/pops and exact sample count preservation.
 *   - Dual execution modes:
 *       * Q4_AUD_PIPE_MODE_ASYNC: dedicated consumer worker thread with optional
 *         disjoint CPU affinity mask / Hexagon HTP backend hint (preventing
 *         contention on shared LLM thread pools per Rule-2 cost accounting).
 *       * Q4_AUD_PIPE_MODE_SYNC: deterministic chunk-interleaved inline mode
 *         guaranteed 0-ULP bit-identical to ASYNC mode.
 *   - Lock-free atomic <= 20 ms barge-in abort (internal + optional external
 *     _Atomic bool flag) waking blocked producer and consumer immediately.
 */

#ifndef Q4_AUDIO_PIPELINE_H
#define Q4_AUDIO_PIPELINE_H

#include "q4_audio_format.h"

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Default streaming parameters calibrated on real Audar-TTS + NeuCodec silicon/CUDA audits */
#define Q4_AUD_PIPE_DEFAULT_SAMPLE_RATE       24000u
#define Q4_AUD_PIPE_DEFAULT_HOP_SAMPLES       480u   /* 20 ms @ 24 kHz (50 Hz FSQ tokens) */
#define Q4_AUD_PIPE_DEFAULT_FIRST_CHUNK_TOKS  16u    /* 320 ms initial TTFA payload */
#define Q4_AUD_PIPE_DEFAULT_STEADY_CHUNK_TOKS 25u    /* 500 ms steady-state chunk */
#define Q4_AUD_PIPE_DEFAULT_LEFT_CTX_TOKS     4u     /* 80 ms causal lookback */
#define Q4_AUD_PIPE_DEFAULT_RIGHT_CTX_TOKS    2u     /* 40 ms future lookahead */
#define Q4_AUD_PIPE_DEFAULT_XFADE_SAMPLES     48u    /* 2.0 ms Hann overlap-add @ 24 kHz */
#define Q4_AUD_PIPE_DEFAULT_RING_CAPACITY     8u     /* bounded O(1) chunk slots */
#define Q4_AUD_PIPE_MAX_RING_CAPACITY         64u

typedef enum q4_aud_pipe_exec_mode_e {
    Q4_AUD_PIPE_MODE_ASYNC = 0, /* Dedicated consumer worker thread + bounded ring */
    Q4_AUD_PIPE_MODE_SYNC  = 1  /* Zero-contention inline chunk-interleaved mode */
} q4_aud_pipe_exec_mode_t;

typedef enum q4_aud_pipe_backend_e {
    Q4_AUD_PIPE_BACKEND_CPU_DISJOINT = 0, /* Disjoint CPU cores (no LLM pool lock clash) */
    Q4_AUD_PIPE_BACKEND_HEXAGON_HTP  = 1  /* Future Hexagon HTP/HMX vocoder offload */
} q4_aud_pipe_backend_t;

/* Chunk vocoder callback:
 *   - codes[0 .. n_codes-1]: window [ctx_left + new_toks + ctx_right] FSQ tokens
 *   - ctx_left / ctx_right:  number of leading/trailing context tokens in `codes`
 *   - abort_flag:            lock-free atomic abort flag polled by vocoder layers
 *   - out_pcm_f32 / out_n_pcm: heap-allocated FP32 waveform of length >= n_codes * hop_samples
 *                              (pipeline takes ownership and free()s *out_pcm_f32)
 *   Returns Q4_AUD_OK (may set *out_pcm_f32 = NULL if aborted cleanly), or Q4_AUD_ERR_*. */
typedef int (*q4_aud_pipe_decode_fn_t)(const uint32_t *codes,
                                       uint32_t n_codes,
                                       uint32_t ctx_left,
                                       uint32_t ctx_right,
                                       const _Atomic bool *abort_flag,
                                       float **out_pcm_f32,
                                       size_t *out_n_pcm,
                                       void *user);

/* Optional FP32 emitted audio sink (returns true to continue, false for immediate abort) */
typedef bool (*q4_aud_pipe_pcm_f32_cb_t)(const float *pcm_f32,
                                         size_t n_samples,
                                         uint32_t sample_rate,
                                         bool is_final,
                                         void *user);

typedef struct q4_aud_pipe_cfg_s {
    uint32_t                 sample_rate;       /* e.g. 24000 Hz */
    uint32_t                 hop_samples;       /* e.g. 480 samples/token */
    uint32_t                 first_chunk_toks;  /* e.g. 16 tokens */
    uint32_t                 steady_chunk_toks; /* e.g. 25 tokens */
    uint32_t                 left_ctx_toks;     /* e.g. 4 tokens */
    uint32_t                 right_ctx_toks;    /* e.g. 2 tokens */
    uint32_t                 xfade_samples;     /* e.g. 48 samples (<= hop_samples) */
    uint32_t                 ring_capacity;     /* 1..64 bounded chunk slots */
    q4_aud_pipe_exec_mode_t  exec_mode;         /* ASYNC or SYNC */
    q4_aud_pipe_backend_t    backend;           /* CPU_DISJOINT or HEXAGON_HTP */
    int                      vocoder_threads;   /* advisory thread budget for disjoint backend */
    uint64_t                 vocoder_cpu_mask;  /* optional Linux/Android affinity mask (0 = OS default) */
    q4_aud_pipe_decode_fn_t  decode_fn;         /* required vocoder chunk decoder */
    q4_pcm_chunk_cb_t        pcm16_cb;          /* optional 50 Hz (20 ms) PCM16 sink */
    q4_aud_pipe_pcm_f32_cb_t pcm_f32_cb;        /* optional FP32 sink (at least one sink required) */
    const _Atomic bool      *external_abort;    /* optional caller-owned atomic barge-in flag */
    void                    *user;              /* opaque caller context passed to callbacks */
} q4_aud_pipe_cfg_t;

typedef struct q4_aud_pipe_stats_s {
    uint32_t tokens_pushed;
    uint32_t tokens_decoded;      /* total window tokens passed to decode_fn (incl. ctx) */
    uint32_t chunks_dispatched;
    uint32_t chunks_completed;
    uint32_t ttfa_tokens;         /* tokens pushed when first audio chunk emitted */
    uint32_t ring_high_water;     /* peak queued chunks observed in bounded ring */
    size_t   pcm_samples_emitted; /* total samples delivered to sink */
    double   ttfa_ms;             /* ms from pipeline create to first emitted audio */
    double   producer_wait_ms;    /* time producer spent blocked on full ring */
    double   vocoder_ms;          /* cumulative time inside decode_fn */
    double   wall_ms;             /* total create -> finish/abort wall duration */
    double   vocoder_overlap_pct; /* estimated % of vocoder time hidden behind producer */
    double   abort_latency_ms;    /* ms from abort request to pipeline stop (<= 20 ms) */
    bool     aborted;
    int      last_error;
} q4_aud_pipe_stats_t;

typedef struct q4_audio_pipeline_s q4_audio_pipeline_t;

/* Populate config with real-data calibrated Harmony NeuCodec defaults */
void q4_aud_pipe_cfg_default(q4_aud_pipe_cfg_t *cfg);

/* Create & start pipeline (spawns consumer worker in ASYNC mode). Returns Q4_AUD_OK or Q4_AUD_ERR_*. */
int  q4_aud_pipe_create(const q4_aud_pipe_cfg_t *cfg, q4_audio_pipeline_t **out_pipe);

/* Push a single acoustic token (or batch) from the LLM producer loop.
 * Returns Q4_AUD_OK (even after graceful barge-in abort — inspect stats.aborted), or Q4_AUD_ERR_*. */
int  q4_aud_pipe_push_code(q4_audio_pipeline_t *pipe, uint32_t code);
int  q4_aud_pipe_push_codes(q4_audio_pipeline_t *pipe, const uint32_t *codes, size_t n_codes);

/* Signal end-of-utterance, dispatch final tail chunk (right_ctx=0), and join consumer cleanly. */
int  q4_aud_pipe_finish(q4_audio_pipeline_t *pipe);

/* Lock-free atomic <= 20 ms barge-in abort; safe to call from any thread at any time. */
void q4_aud_pipe_request_abort(q4_audio_pipeline_t *pipe);

/* Lock-free atomic check returning true if internal or external barge-in abort is active. */
bool q4_aud_pipe_is_aborted(const q4_audio_pipeline_t *pipe);

/* Snapshot deterministic runtime telemetry (thread-safe during or after finish/abort). */
void q4_aud_pipe_get_stats(const q4_audio_pipeline_t *pipe, q4_aud_pipe_stats_t *out_stats);

/* Deterministically abort (if still running), join worker, free all buffers, and destroy handle. */
void q4_aud_pipe_destroy(q4_audio_pipeline_t *pipe);

#ifdef __cplusplus
}
#endif

#endif /* Q4_AUDIO_PIPELINE_H */
