/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_eager_duplex.h — Harmony V8 Eager Full-Duplex Voice Turn-Taking Engine
 *                     (Pure C11, Zero ONNXRuntime, Zero External Dependencies)
 *
 * Implements the 3-stage Eager Pre-Endpoint Turn-Taking architecture targeting
 * ~350-550 ms voice-to-voice latency with 0.000% LLM intelligence loss:
 *   1. Ultra-lightweight 16 kHz frame-level Energy + Spectral-Flatness /
 *      TEN-VAD-compatible VAD (10 ms hops, < 0.05 ms/frame, configurable
 *      Arabic/English pause tolerance + optional pluggable TEN-VAD callback).
 *   2. Pure-C11 Smart Turn v3 INT8 endpoint probability scorer (~8 MB Q4ST v1
 *      footprint, 8 s sliding ring buffer, exact Whisper 80-mel frontend,
 *      Whisper-tiny encoder + attention pooling + 3-layer MLP, 0 ONNXRuntime).
 *   3. Deterministic Eager Full-Duplex Speculative State Machine:
 *        IDLE -> SPEAKING -> PAUSE_SPECULATE -> COMMIT_SPEAK | CANCEL_CONTINUE -> BARGE_IN
 *      Emits epoch-fenced SPEC_ASR_TRIGGER, SPEC_LLM_PREFILL_TRIGGER,
 *      SPEC_TTS_CLAUSE1_HOLD, COMMIT_PLAYBACK, CANCEL_SPECULATION, and
 *      INSTANT_BARGE_IN_ABORT (<= 10 ms) callbacks with exact false-start
 *      rollback and zero audio leakage.
 */

#ifndef Q4_EAGER_DUPLEX_H
#define Q4_EAGER_DUPLEX_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Error Codes
 * ========================================================================= */

#define Q4_DUPLEX_OK            0
#define Q4_DUPLEX_ERR_ARG      -1
#define Q4_DUPLEX_ERR_IO       -2
#define Q4_DUPLEX_ERR_FORMAT   -3
#define Q4_DUPLEX_ERR_SHA256   -4
#define Q4_DUPLEX_ERR_OOM      -5
#define Q4_DUPLEX_ERR_STALE_GEN -6
#define Q4_DUPLEX_ERR_INTERNAL -7
#define Q4_DUPLEX_ERR_ABORT    -8

/* =========================================================================
 * 2. Canonical Q4ST v1 Binary Container Layout (Exact 128 B Header + 128 B Entries)
 * ========================================================================= */

#define Q4_ST_MAGIC_0            'Q'
#define Q4_ST_MAGIC_1            '4'
#define Q4_ST_MAGIC_2            'S'
#define Q4_ST_MAGIC_3            'T'
#define Q4_ST_FORMAT_VERSION     1u
#define Q4_ST_MODEL_SMART_TURN_V3 1u
#define Q4_ST_HEADER_BYTES       128u
#define Q4_ST_TENSOR_ENTRY_SIZE  128u
#define Q4_ST_DATA_ALIGN         64u
#define Q4_ST_MAX_TENSORS        256u
#define Q4_ST_MAX_META_BYTES     (4u * 1024u * 1024u)

#define Q4_ST_FLAG_HAS_SHA256      (1u << 0) /* FIPS 180-4 SHA-256 over [128 .. EOF) */
#define Q4_ST_FLAG_COMMERCIAL_OK   (1u << 1) /* BSD-2-Clause commercial-safe pack */
#define Q4_ST_FLAG_MULTILINGUAL_23 (1u << 2) /* 23 languages incl. Arabic & English */
#define Q4_ST_FLAG_DO_NORMALIZE    (1u << 3) /* WhisperFeatureExtractor do_normalize=True */

typedef enum q4_st_qtype_e {
    Q4_ST_QT_F32        = 0, /* IEEE-754 float32 (4 B/elem) */
    Q4_ST_QT_F16        = 1, /* IEEE-754 float16 (2 B/elem) */
    Q4_ST_QT_Q8_0_G32   = 2, /* 34 B / 32 elems: fp16 scale + int8 qs[32] */
    Q4_ST_QT_I8_PER_ROW = 3  /* per-row symmetric int8: float32 scale + int8 qs[K] (4B-padded) */
} q4_st_qtype_t;

/* Exact 128-byte little-endian header (Python struct: "<4s9I5Q32s16s") */
typedef struct q4_st_header_s {
    uint8_t  magic[4];         /* [0..3]   "Q4ST" */
    uint32_t version;          /* [4..7]   1 */
    uint32_t model_kind;       /* [8..11]  1 = Q4_ST_MODEL_SMART_TURN_V3 */
    uint32_t flags;            /* [12..15] Q4_ST_FLAG_* bitmask */
    uint32_t n_tensors;        /* [16..19] 1..256 */
    uint32_t sample_rate;      /* [20..23] 16000 */
    uint32_t n_mel_bins;       /* [24..27] 80 */
    uint32_t n_fft;            /* [28..31] 400 */
    uint32_t hop_length;       /* [32..35] 160 */
    uint32_t max_audio_sec;    /* [36..39] 8 (or 1..30) */
    uint64_t meta_json_off;    /* [40..47] offset of UTF-8 JSON metadata */
    uint64_t meta_json_len;    /* [48..55] byte length of metadata JSON */
    uint64_t reserved_u64_0;   /* [56..63] must be 0 */
    uint64_t reserved_u64_1;   /* [64..71] must be 0 */
    uint64_t tensor_table_off; /* [72..79] 64B-aligned offset of n_tensors * 128 B table */
    uint8_t  sha256[32];       /* [80..111] FIPS 180-4 SHA-256 over [128 .. file_size) */
    uint8_t  reserved[16];     /* [112..127] zero-filled */
} q4_st_header_t;

/* Exact 128-byte little-endian tensor entry (Python struct: "<64s6I2Q24s") */
typedef struct q4_st_tensor_entry_s {
    char     name[64];         /* [0..63]  NUL-terminated UTF-8 canonical name */
    uint32_t qtype;            /* [64..67] q4_st_qtype_t (0..3) */
    uint32_t n_dims;           /* [68..71] 1..4 */
    uint32_t dims[4];          /* [72..87] shape [d0, d1, d2, d3] */
    uint64_t data_off;         /* [88..95] 64-byte aligned payload offset */
    uint64_t byte_size;        /* [96..103] exact payload byte size */
    uint8_t  reserved[24];     /* [104..127] zero-filled */
} q4_st_tensor_entry_t;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(q4_st_header_t) == 128u, "q4_st_header_t must be 128 bytes");
_Static_assert(offsetof(q4_st_header_t, meta_json_off) == 40u, "meta_json_off at 40");
_Static_assert(offsetof(q4_st_header_t, tensor_table_off) == 72u, "tensor_table_off at 72");
_Static_assert(offsetof(q4_st_header_t, sha256) == 80u, "sha256 at 80");
_Static_assert(sizeof(q4_st_tensor_entry_t) == 128u, "q4_st_tensor_entry_t must be 128 bytes");
_Static_assert(offsetof(q4_st_tensor_entry_t, qtype) == 64u, "qtype at 64");
_Static_assert(offsetof(q4_st_tensor_entry_t, data_off) == 88u, "data_off at 88");
_Static_assert(offsetof(q4_st_tensor_entry_t, reserved) == 104u, "reserved at 104");
#endif

/* =========================================================================
 * 3. Component 1: Ultra-Lightweight 16 kHz Energy + Spectral-Flatness /
 *    TEN-VAD-Compatible Frame VAD (10 ms hops, < 0.05 ms/frame, 0 allocs)
 * ========================================================================= */

typedef enum q4_duplex_lang_profile_e {
    Q4_DUPLEX_LANG_DEFAULT = 0, /* Bilingual AR+EN balanced defaults */
    Q4_DUPLEX_LANG_ARABIC  = 1, /* Higher pause tolerance for MSA/Gulf/EGY/LEV prosody */
    Q4_DUPLEX_LANG_ENGLISH = 2  /* Tight conversational endpointing */
} q4_duplex_lang_profile_t;

/* Optional external TEN-VAD-compatible per-frame probability hook:
 * Returns speech probability in [0.0f, 1.0f] for a 10 ms / 16 ms PCM16 frame. */
typedef float (*q4_duplex_ext_vad_fn_t)(const int16_t *pcm16,
                                        size_t n_samples,
                                        uint32_t sample_rate,
                                        void *user);

typedef struct q4_duplex_vad_cfg_s {
    uint32_t               sample_rate;         /* default 16000 Hz */
    uint32_t               hop_ms;              /* default 10 ms (160 samples @ 16 kHz) */
    uint32_t               onset_ms;            /* sustained speech onset (default 50 ms) */
    uint32_t               hangover_ms;         /* intra-utterance bridge (AR 200 ms, EN 160 ms) */
    float                  speech_prob_thresh;  /* speech latch threshold (default 0.50f) */
    float                  sfm_max_speech;      /* max spectral flatness for harmonic speech (0.72f) */
    float                  min_rms_floor;       /* quiet noise-floor guard (default 0.007f) */
    q4_duplex_ext_vad_fn_t ext_vad_fn;          /* optional TEN-VAD external callback */
    void                  *ext_vad_user;        /* opaque context for ext_vad_fn */
} q4_duplex_vad_cfg_t;

typedef struct q4_duplex_vad_state_s {
    q4_duplex_vad_cfg_t cfg;
    float    dc_x1;
    float    dc_y1;
    float    hp_z1, hp_z2;
    float    lp_z1, lp_z2;
    float    hp_b0, hp_b1, hp_b2, hp_a1, hp_a2;
    float    lp_b0, lp_b1, lp_b2, lp_a1, lp_a2;
    uint32_t sr_cached;
    float    noise_floor_rms;
    float    noise_floor_speech;
    float    sub_pwr_ema[8];
    float    env_mean;
    float    env_var;
    float    min_win_rms;
    uint32_t min_win_ms;
    uint32_t stationary_ms;
    uint32_t onset_acc_ms;
    uint32_t hang_rem_ms;
    uint32_t frame_count;
    float    last_prob;
    float    last_sfm;
    float    last_snr_db;
    bool     in_speech;
    bool     initialized;
} q4_duplex_vad_state_t;

void  q4_duplex_vad_cfg_default(q4_duplex_vad_cfg_t *cfg, q4_duplex_lang_profile_t lang);
void  q4_duplex_vad_init(q4_duplex_vad_state_t *st, const q4_duplex_vad_cfg_t *cfg_opt);
void  q4_duplex_vad_reset(q4_duplex_vad_state_t *st);

/* Process one frame (e.g., 160 samples = 10 ms @ 16 kHz). Zero heap allocations.
 * Returns speech probability in [0.0f, 1.0f]; sets *out_is_speech if non-NULL. */
float q4_duplex_vad_step_pcm16(q4_duplex_vad_state_t *st,
                               const int16_t *pcm16,
                               size_t n_samples,
                               uint32_t sample_rate,
                               bool *out_is_speech);
float q4_duplex_vad_step_f32(q4_duplex_vad_state_t *st,
                             const float *pcm_f32,
                             size_t n_samples,
                             uint32_t sample_rate,
                             bool *out_is_speech);

/* =========================================================================
 * 4. Component 2: Pure-C11 Smart Turn v3 INT8 Endpoint Scorer (0 ONNXRuntime)
 * ========================================================================= */

typedef struct q4_smart_turn_geom_s {
    uint32_t sample_rate;
    uint32_t n_mel_bins;
    uint32_t n_fft;
    uint32_t hop_length;
    uint32_t max_audio_sec;
    uint32_t max_mel_frames;
    uint32_t max_source_pos;
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t ffn_dim;
    uint32_t pool_hidden;
    uint32_t cls_h1;
    uint32_t cls_h2;
    float    layer_norm_eps;
    bool     do_normalize;
} q4_smart_turn_geom_t;

typedef struct q4_smart_turn_result_s {
    float    eot_prob;      /* sigmoid probability in [0.0f, 1.0f] (1 = turn complete) */
    bool     is_complete;   /* eot_prob >= threshold */
    double   mel_ms;        /* Whisper log-mel frontend time (ms) */
    double   infer_ms;      /* neural encoder + head time (ms) */
    double   total_ms;      /* total wall time (ms) */
    uint32_t frames_used;   /* mel frames evaluated */
} q4_smart_turn_result_t;

typedef struct q4_smart_turn_ctx_s q4_smart_turn_ctx_t;

/* Fail-closed Q4ST header & tensor table validators (also exposed for fuzzing) */
int    q4_smart_turn_validate_header(const q4_st_header_t *hdr,
                                     uint64_t file_size,
                                     char *err_buf,
                                     size_t err_cap);
int    q4_smart_turn_validate_tensor(const q4_st_tensor_entry_t *te,
                                     uint64_t file_size,
                                     char *err_buf,
                                     size_t err_cap);
size_t q4_smart_turn_expected_bytes(uint32_t qtype, uint32_t n_dims, const uint32_t dims[4]);

/* Open Smart Turn v3 Q4ST container from file (mmap) or memory buffer (fuzz/embed). */
int  q4_smart_turn_open(const char *q4st_path,
                        bool verify_sha256,
                        int n_threads,
                        q4_smart_turn_ctx_t **out_ctx,
                        char *err_buf,
                        size_t err_cap);
int  q4_smart_turn_open_buffer(const uint8_t *buf,
                               size_t buf_len,
                               bool verify_sha256,
                               int n_threads,
                               q4_smart_turn_ctx_t **out_ctx,
                               char *err_buf,
                               size_t err_cap);
void q4_smart_turn_close(q4_smart_turn_ctx_t *ctx);
bool q4_smart_turn_get_geom(const q4_smart_turn_ctx_t *ctx, q4_smart_turn_geom_t *out_geom);

/* Score an audio buffer (<= 8 s; left-zero-padded or right-truncated to max_audio_sec).
 * Thread-safe across concurrent callers via internal context mutex. */
int  q4_smart_turn_score_f32(q4_smart_turn_ctx_t *ctx,
                             const float *pcm_16k,
                             size_t n_samples,
                             float threshold,
                             q4_smart_turn_result_t *out_res);
int  q4_smart_turn_score_pcm16(q4_smart_turn_ctx_t *ctx,
                               const int16_t *pcm16_16k,
                               size_t n_samples,
                               float threshold,
                               q4_smart_turn_result_t *out_res);

/* =========================================================================
 * 5. Component 3: Deterministic Eager Full-Duplex Speculative State Machine
 * ========================================================================= */

typedef enum q4_duplex_state_e {
    Q4_DUPLEX_STATE_IDLE            = 0,
    Q4_DUPLEX_STATE_SPEAKING        = 1,
    Q4_DUPLEX_STATE_PAUSE_SPECULATE = 2,
    Q4_DUPLEX_STATE_COMMIT_SPEAK    = 3,
    Q4_DUPLEX_STATE_CANCEL_CONTINUE = 4,
    Q4_DUPLEX_STATE_BARGE_IN        = 5
} q4_duplex_state_t;

typedef enum q4_duplex_event_kind_e {
    Q4_DUPLEX_EVT_STATE_CHANGE             = 0,
    Q4_DUPLEX_EVT_SPEC_ASR_TRIGGER         = 1,
    Q4_DUPLEX_EVT_SPEC_LLM_PREFILL_TRIGGER = 2,
    Q4_DUPLEX_EVT_SPEC_TTS_CLAUSE1_HOLD    = 3,
    Q4_DUPLEX_EVT_COMMIT_PLAYBACK          = 4,
    Q4_DUPLEX_EVT_CANCEL_SPECULATION       = 5,
    Q4_DUPLEX_EVT_INSTANT_BARGE_IN_ABORT   = 6
} q4_duplex_event_kind_t;

typedef struct q4_duplex_event_s {
    q4_duplex_event_kind_t kind;
    q4_duplex_state_t      prev_state;
    q4_duplex_state_t      new_state;
    uint64_t               generation_id;      /* epoch fence for rollback/barge-in */
    float                  eot_prob;           /* Smart Turn v3 endpoint probability */
    float                  vad_prob;           /* frame VAD probability */
    size_t                 turn_audio_samples; /* active turn samples in 8 s ring */
    size_t                 held_pcm16_samples; /* Clause-1 PCM16 samples held/committed */
    double                 barge_in_latency_ms;/* measured abort latency on BARGE_IN */
    uint64_t               timestamp_ns;       /* monotonic clock timestamp */
    const char            *text_opt;           /* optional transcript / clause-1 text */
} q4_duplex_event_t;

/* State-machine event callback (invoked with internal mutex unlocked -> deadlock-free). */
typedef void (*q4_duplex_event_cb_t)(const q4_duplex_event_t *evt, void *user);

/* Speaker playback sink: ONLY invoked in COMMIT_SPEAK (NEVER during PAUSE_SPECULATE!). */
typedef void (*q4_duplex_playback_cb_t)(const int16_t *pcm16,
                                        size_t n_samples,
                                        uint32_t sample_rate,
                                        uint64_t generation_id,
                                        bool is_final,
                                        void *user);

/* Optional custom endpoint probability scorer (overrides smart_turn_ctx when set). */
typedef int (*q4_duplex_eot_scorer_fn_t)(const float *pcm_16k,
                                         size_t n_samples,
                                         float *out_prob,
                                         void *user);

typedef struct q4_duplex_cfg_s {
    q4_duplex_lang_profile_t  lang_profile;
    q4_duplex_vad_cfg_t       vad_cfg;
    uint32_t                  sample_rate;           /* capture rate (default 16000 Hz) */
    uint32_t                  playback_sample_rate;  /* TTS playback rate (default 24000 Hz) */
    uint32_t                  ring_seconds;          /* sliding turn buffer (default 8 s) */
    uint32_t                  pause_speculate_ms;    /* silence before eager speculation (180-220 ms) */
    uint32_t                  commit_confirm_ms;     /* confirm silence after speculate (160-200 ms) */
    uint32_t                  max_pause_commit_ms;   /* hard silence ceiling fallback (700-900 ms) */
    uint32_t                  barge_in_onset_ms;     /* sustained user speech to barge-in (80-120 ms) */
    uint32_t                  backchannel_max_ms;    /* ignore brief backchannels <= this (default 60 ms) */
    float                     speculate_eot_thresh;  /* Smart Turn p_eot to trigger spec (default 0.35f) */
    float                     commit_eot_thresh;     /* Smart Turn p_eot for fast commit (AR 0.58f, EN 0.50f) */
    size_t                    max_hold_pcm16_samples;/* bounded Clause-1 hold buffer cap (default 96000 = 4s @ 24k) */
    bool                      auto_cascade_spec;     /* if true, emit LLM+TTS_HOLD right after ASR trigger */
    q4_smart_turn_ctx_t      *smart_turn_ctx;        /* optional borrowed Smart Turn v3 context */
    q4_duplex_eot_scorer_fn_t eot_scorer_fn;         /* optional custom/mock scorer */
    void                     *eot_scorer_user;
    q4_duplex_event_cb_t      event_cb;              /* optional event observer/dispatcher */
    q4_duplex_playback_cb_t   playback_cb;           /* optional speaker playback sink */
    void                     *user;
} q4_duplex_cfg_t;

typedef struct q4_duplex_stats_s {
    q4_duplex_state_t state;
    uint64_t          generation_id;
    uint64_t          frames_processed;
    uint64_t          spec_triggers;
    uint64_t          spec_llm_triggers;
    uint64_t          spec_tts_holds;
    uint64_t          commits;
    uint64_t          cancellations;
    uint64_t          barge_ins;
    uint64_t          stale_drops;
    uint64_t          backchannels_ignored;
    size_t            held_samples_discarded;
    size_t            playback_samples_emitted;
    float             last_eot_prob;
    float             last_vad_prob;
    double            last_vad_frame_ms;
    double            max_vad_frame_ms;
    double            last_smart_turn_ms;
    double            last_barge_in_latency_ms;
    double            max_barge_in_latency_ms;
    bool              aborted;
} q4_duplex_stats_t;

typedef struct q4_duplex_engine_s q4_duplex_engine_t;

void q4_duplex_cfg_default(q4_duplex_cfg_t *cfg, q4_duplex_lang_profile_t lang);
int  q4_duplex_create(const q4_duplex_cfg_t *cfg, q4_duplex_engine_t **out_eng);
void q4_duplex_destroy(q4_duplex_engine_t *eng);
void q4_duplex_reset(q4_duplex_engine_t *eng);

/* Feed microphone capture audio (10 ms / 160-sample hops recommended @ 16 kHz). */
int  q4_duplex_push_audio_pcm16(q4_duplex_engine_t *eng,
                                const int16_t *pcm16,
                                size_t n_samples,
                                uint32_t sample_rate);
int  q4_duplex_push_audio_f32(q4_duplex_engine_t *eng,
                              const float *pcm_f32,
                              size_t n_samples,
                              uint32_t sample_rate);

/* Copy chronological active-turn audio from the 8 s sliding ring buffer (thread-safe). */
int  q4_duplex_copy_turn_audio_f32(q4_duplex_engine_t *eng,
                                   float *out_buf,
                                   size_t max_samples,
                                   size_t *out_copied);

/* Epoch-fenced speculative pipeline progression (returns Q4_DUPLEX_ERR_STALE_GEN if rolled back). */
int  q4_duplex_notify_spec_asr_ready(q4_duplex_engine_t *eng,
                                     uint64_t generation_id,
                                     const char *transcript_utf8);
int  q4_duplex_notify_spec_llm_clause1_ready(q4_duplex_engine_t *eng,
                                             uint64_t generation_id,
                                             const char *clause1_utf8);

/* Push synthesized TTS Clause-1 / continuation PCM16:
 *   - In PAUSE_SPECULATE: buffered silently in hold_buf (ZERO audio leakage!).
 *   - In COMMIT_SPEAK:    forwarded directly to playback_cb if generation matches.
 *   - Stale generation / cancelled / barged-in: dropped cleanly (Q4_DUPLEX_ERR_STALE_GEN). */
int  q4_duplex_push_held_tts_pcm16(q4_duplex_engine_t *eng,
                                   uint64_t generation_id,
                                   const int16_t *pcm16,
                                   size_t n_samples,
                                   bool is_final);

/* Notify that assistant playback finished cleanly (COMMIT_SPEAK -> IDLE). */
int  q4_duplex_notify_playback_complete(q4_duplex_engine_t *eng,
                                        uint64_t generation_id);

/* Instant cross-thread barge-in abort (<= 10 ms; sets atomic abort flag immediately). */
int  q4_duplex_trigger_barge_in(q4_duplex_engine_t *eng);

/* Lock-free atomic state/generation/abort accessors (safe inside callbacks & any thread). */
bool                 q4_duplex_is_aborted(const q4_duplex_engine_t *eng);
const _Atomic bool  *q4_duplex_abort_flag_ptr(const q4_duplex_engine_t *eng);
q4_duplex_state_t    q4_duplex_get_state(const q4_duplex_engine_t *eng);
uint64_t             q4_duplex_get_generation(const q4_duplex_engine_t *eng);
void                 q4_duplex_get_stats(const q4_duplex_engine_t *eng,
                                         q4_duplex_stats_t *out_stats);

const char *q4_duplex_state_name(q4_duplex_state_t st);
const char *q4_duplex_event_name(q4_duplex_event_kind_t evt);

#ifdef __cplusplus
}
#endif

#endif /* Q4_EAGER_DUPLEX_H */
