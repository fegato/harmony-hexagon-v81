/* SPDX-License-Identifier: Apache-2.0
 *
 * test_audio_pipeline.c — Standalone C11 Unit, Concurrency, Hann Crossfade,
 *                         and <= 20 ms Barge-In Abort Suite for
 *                         src_audio/q4_audio_pipeline.{h,c}
 */

#define _POSIX_C_SOURCE 200809L

#include "q4_audio_pipeline.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (cond) {                                                           \
            g_pass++;                                                         \
        } else {                                                              \
            g_fail++;                                                         \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        }                                                                     \
    } while (0)

static void sleep_ms(uint32_t ms) {
    struct timespec ts;
    ts.tv_sec  = (time_t)(ms / 1000u);
    ts.tv_nsec = (long)((ms % 1000u) * 1000000u);
    (void)nanosleep(&ts, NULL);
}

static uint64_t mono_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* =========================================================================
 * Deterministic Mock Vocoder & Collectors
 * ========================================================================= */

typedef struct window_log_s {
    uint32_t n_codes;
    uint32_t ctx_left;
    uint32_t ctx_right;
    uint32_t first_code;
    uint32_t last_code;
} window_log_t;

typedef struct mock_voc_s {
    uint32_t      hop;
    uint32_t      sample_rate;
    uint32_t      decode_delay_ms;
    int           fail_on_call;      /* 1-based call index to return OOM, 0 = never */
    int           call_count;
    bool          add_seam_step;     /* inject chunk-dependent DC offset to test Hann crossfade */
    bool          sine_mode;         /* continuous global-phase sine using code == token_idx */
    bool          truncate_out;      /* return too-short buffer to verify fail-closed guard */
    window_log_t  logs[64];
    uint32_t      n_logs;
    /* Collected PCM16 */
    int16_t      *pcm16;
    size_t        pcm16_len;
    size_t        pcm16_cap;
    uint32_t      pcm16_callbacks;
    uint32_t      pcm16_final_count;
    bool          pcm16_chunk_sizes_ok;
    int           cb_abort_after;    /* return false after N callbacks (0 = never) */
    /* Collected FP32 */
    float        *pcm_f32;
    size_t        f32_len;
    size_t        f32_cap;
    uint32_t      f32_final_count;
    bool          f32_nonzero_ok;
} mock_voc_t;

static void mock_voc_free(mock_voc_t *m) {
    free(m->pcm16);
    free(m->pcm_f32);
    memset(m, 0, sizeof(*m));
}

static int mock_decode_fn(const uint32_t *codes,
                          uint32_t n_codes,
                          uint32_t ctx_left,
                          uint32_t ctx_right,
                          const _Atomic bool *abort_flag,
                          float **out_pcm_f32,
                          size_t *out_n_pcm,
                          void *user) {
    mock_voc_t *m = (mock_voc_t *)user;
    *out_pcm_f32 = NULL;
    *out_n_pcm   = 0u;
    m->call_count++;

    if (m->fail_on_call > 0 && m->call_count == m->fail_on_call) {
        return Q4_AUD_ERR_OOM;
    }
    if (m->n_logs < 64u) {
        m->logs[m->n_logs].n_codes    = n_codes;
        m->logs[m->n_logs].ctx_left   = ctx_left;
        m->logs[m->n_logs].ctx_right  = ctx_right;
        m->logs[m->n_logs].first_code = (n_codes > 0u) ? codes[0] : 0u;
        m->logs[m->n_logs].last_code  = (n_codes > 0u) ? codes[n_codes - 1u] : 0u;
        m->n_logs++;
    }

    /* Sleep in 1 ms increments polling abort_flag to mimic NeuCodec per-layer abort check */
    uint32_t slept = 0u;
    while (slept < m->decode_delay_ms) {
        if (abort_flag && atomic_load_explicit(abort_flag, memory_order_acquire)) {
            return Q4_AUD_OK;
        }
        sleep_ms(1u);
        slept += 1u;
    }
    if (abort_flag && atomic_load_explicit(abort_flag, memory_order_acquire)) {
        return Q4_AUD_OK;
    }

    size_t n_samps = (size_t)n_codes * (size_t)m->hop;
    if (m->truncate_out && n_samps > 16u) n_samps -= 16u;
    float *buf = (float *)malloc(n_samps * sizeof(float));
    if (!buf) return Q4_AUD_ERR_OOM;

    const float chunk_bias = m->add_seam_step ? ((m->call_count & 1) ? 0.35f : -0.35f) : 0.0f;
    for (uint32_t t = 0u; t < n_codes; t++) {
        const uint32_t tok = codes[t];
        for (uint32_t s = 0u; s < m->hop; s++) {
            const size_t idx = (size_t)t * m->hop + s;
            if (idx >= n_samps) break;
            if (m->sine_mode) {
                const double g_idx = (double)tok * (double)m->hop + (double)s;
                buf[idx] = 0.5f * sinf((float)(2.0 * M_PI * 440.0 * g_idx / (double)m->sample_rate)) + chunk_bias;
            } else {
                /* Deterministic per-token + per-sample signature in [-0.75, +0.75] */
                const float base = ((float)((tok * 37u + s) % 200u) - 100.0f) / 160.0f;
                buf[idx] = base + chunk_bias;
            }
        }
    }
    *out_pcm_f32 = buf;
    *out_n_pcm   = n_samps;
    return Q4_AUD_OK;
}

static bool mock_pcm16_cb(const int16_t *pcm16,
                          size_t n_samples,
                          uint32_t sample_rate,
                          bool is_final,
                          void *user) {
    mock_voc_t *m = (mock_voc_t *)user;
    const size_t expected_chunk = (size_t)(sample_rate / 50u);
    m->pcm16_callbacks++;
    if (is_final) {
        m->pcm16_final_count++;
        if (n_samples == 0u || n_samples > expected_chunk) m->pcm16_chunk_sizes_ok = false;
    } else {
        if (n_samples != expected_chunk) m->pcm16_chunk_sizes_ok = false;
    }
    if (m->pcm16_len + n_samples > m->pcm16_cap) {
        size_t nc = (m->pcm16_cap > 0u) ? (m->pcm16_cap * 2u) : 4096u;
        while (nc < m->pcm16_len + n_samples) nc *= 2u;
        int16_t *nb = (int16_t *)realloc(m->pcm16, nc * sizeof(int16_t));
        if (!nb) return false;
        m->pcm16 = nb;
        m->pcm16_cap = nc;
    }
    memcpy(m->pcm16 + m->pcm16_len, pcm16, n_samples * sizeof(int16_t));
    m->pcm16_len += n_samples;
    if (m->cb_abort_after > 0 && (int)m->pcm16_callbacks >= m->cb_abort_after) {
        return false;
    }
    return true;
}

static bool mock_f32_cb(const float *pcm_f32,
                        size_t n_samples,
                        uint32_t sample_rate,
                        bool is_final,
                        void *user) {
    (void)sample_rate;
    mock_voc_t *m = (mock_voc_t *)user;
    if (n_samples == 0u) m->f32_nonzero_ok = false;
    if (is_final) m->f32_final_count++;
    if (m->f32_len + n_samples > m->f32_cap) {
        size_t nc = (m->f32_cap > 0u) ? (m->f32_cap * 2u) : 4096u;
        while (nc < m->f32_len + n_samples) nc *= 2u;
        float *nb = (float *)realloc(m->pcm_f32, nc * sizeof(float));
        if (!nb) return false;
        m->pcm_f32 = nb;
        m->f32_cap = nc;
    }
    memcpy(m->pcm_f32 + m->f32_len, pcm_f32, n_samples * sizeof(float));
    m->f32_len += n_samples;
    return true;
}

/* =========================================================================
 * Test 1: Fail-Closed Configuration Validation
 * ========================================================================= */
static void test_01_config_validation(void) {
    q4_aud_pipe_cfg_t cfg;
    q4_audio_pipeline_t *p = NULL;
    q4_aud_pipe_cfg_default(&cfg);

    CHECK(q4_aud_pipe_create(NULL, &p) == Q4_AUD_ERR_ARG, "reject NULL cfg");
    CHECK(q4_aud_pipe_create(&cfg, NULL) == Q4_AUD_ERR_ARG, "reject NULL out_pipe");
    CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_ERR_ARG && p == NULL, "reject missing decode_fn");

    cfg.decode_fn = mock_decode_fn;
    CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_ERR_ARG && p == NULL, "reject missing output callbacks");

    cfg.pcm16_cb = mock_pcm16_cb;
    cfg.hop_samples = 0u;
    CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_ERR_ARG, "reject hop_samples == 0");

    q4_aud_pipe_cfg_default(&cfg);
    cfg.decode_fn = mock_decode_fn;
    cfg.pcm16_cb = mock_pcm16_cb;
    cfg.xfade_samples = cfg.hop_samples + 1u;
    CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_ERR_ARG, "reject xfade > hop_samples");

    q4_aud_pipe_cfg_default(&cfg);
    cfg.decode_fn = mock_decode_fn;
    cfg.pcm16_cb = mock_pcm16_cb;
    cfg.ring_capacity = 0u;
    CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_ERR_ARG, "reject ring_capacity == 0");

    cfg.ring_capacity = Q4_AUD_PIPE_MAX_RING_CAPACITY + 1u;
    CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_ERR_ARG, "reject ring_capacity > MAX");

    cfg.ring_capacity = 4u;
    cfg.first_chunk_toks = 0u;
    CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_ERR_ARG, "reject first_chunk_toks == 0");
}

/* =========================================================================
 * Test 2: Exact 0-ULP SYNC vs ASYNC Parity & Window Geometry (L=4, R=2)
 * ========================================================================= */
static void test_02_sync_vs_async_exact_parity_and_geometry(void) {
    static const uint32_t k_lengths[] = { 0u, 1u, 15u, 16u, 18u, 41u, 66u, 120u, 250u };
    for (size_t li = 0u; li < sizeof(k_lengths) / sizeof(k_lengths[0]); li++) {
        const uint32_t N = k_lengths[li];
        mock_voc_t m_sync, m_async;
        memset(&m_sync, 0, sizeof(m_sync));
        memset(&m_async, 0, sizeof(m_async));
        m_sync.hop = 480u;  m_sync.sample_rate = 24000u;  m_sync.pcm16_chunk_sizes_ok = true;
        m_async.hop = 480u; m_async.sample_rate = 24000u; m_async.pcm16_chunk_sizes_ok = true;

        q4_aud_pipe_cfg_t c_sync, c_async;
        q4_aud_pipe_cfg_default(&c_sync);
        c_sync.exec_mode  = Q4_AUD_PIPE_MODE_SYNC;
        c_sync.decode_fn  = mock_decode_fn;
        c_sync.pcm16_cb   = mock_pcm16_cb;
        c_sync.pcm_f32_cb = mock_f32_cb;
        c_sync.user       = &m_sync;

        c_async = c_sync;
        c_async.exec_mode = Q4_AUD_PIPE_MODE_ASYNC;
        c_async.user      = &m_async;

        q4_audio_pipeline_t *ps = NULL, *pa = NULL;
        CHECK(q4_aud_pipe_create(&c_sync, &ps) == Q4_AUD_OK, "create sync pipe");
        CHECK(q4_aud_pipe_create(&c_async, &pa) == Q4_AUD_OK, "create async pipe");

        for (uint32_t t = 0u; t < N; t++) {
            CHECK(q4_aud_pipe_push_code(ps, t) == Q4_AUD_OK, "sync push_code");
            CHECK(q4_aud_pipe_push_code(pa, t) == Q4_AUD_OK, "async push_code");
        }
        CHECK(q4_aud_pipe_finish(ps) == Q4_AUD_OK, "sync finish");
        CHECK(q4_aud_pipe_finish(pa) == Q4_AUD_OK, "async finish");

        q4_aud_pipe_stats_t ss, sa;
        q4_aud_pipe_get_stats(ps, &ss);
        q4_aud_pipe_get_stats(pa, &sa);

        const size_t exp_samps = (size_t)N * 480u;
        CHECK(m_sync.pcm16_len == exp_samps && m_async.pcm16_len == exp_samps, "exact total PCM16 samples");
        CHECK(m_sync.f32_len == exp_samps && m_async.f32_len == exp_samps, "exact total FP32 samples");
        CHECK(ss.pcm_samples_emitted == exp_samps && sa.pcm_samples_emitted == exp_samps, "stats sample count");
        CHECK(m_sync.pcm16_chunk_sizes_ok && m_async.pcm16_chunk_sizes_ok, "strict 50 Hz (480-sample) chunk sizes");
        if (N > 0u) {
            CHECK(m_sync.pcm16_final_count == 1u && m_async.pcm16_final_count == 1u, "exactly one is_final=true callback");
            CHECK(memcmp(m_sync.pcm16, m_async.pcm16, exp_samps * sizeof(int16_t)) == 0, "0-ULP bit-exact SYNC vs ASYNC PCM16");
            CHECK(memcmp(m_sync.pcm_f32, m_async.pcm_f32, exp_samps * sizeof(float)) == 0, "0-ULP bit-exact SYNC vs ASYNC FP32");
        } else {
            CHECK(m_sync.pcm16_final_count == 0u && m_async.pcm16_final_count == 0u, "0 callbacks on empty utterance");
        }

        /* Verify exact L=4 / R=2 window geometry for N=120:
         *   chunk 0: [0..16),  L=0, R=2 -> codes [0..17],  len=18
         *   chunk 1: [16..41), L=4, R=2 -> codes [12..42], len=31
         *   chunk 2: [41..66), L=4, R=2 -> codes [37..67], len=31
         *   chunk 3: [66..91), L=4, R=2 -> codes [62..92], len=31
         *   chunk 4: [91..116),L=4, R=2 -> codes [87..117],len=31
         *   chunk 5: [116..120),L=4,R=0 -> codes [112..119],len=8 (EOF) */
        if (N == 120u) {
            CHECK(m_async.n_logs == 6u, "N=120 dispatches exactly 6 chunks");
            CHECK(m_async.logs[0].ctx_left == 0u && m_async.logs[0].ctx_right == 2u &&
                  m_async.logs[0].n_codes == 18u && m_async.logs[0].first_code == 0u && m_async.logs[0].last_code == 17u,
                  "chunk 0 geometry L=0 R=2 [0..17]");
            CHECK(m_async.logs[1].ctx_left == 4u && m_async.logs[1].ctx_right == 2u &&
                  m_async.logs[1].n_codes == 31u && m_async.logs[1].first_code == 12u && m_async.logs[1].last_code == 42u,
                  "chunk 1 geometry L=4 R=2 [12..42]");
            CHECK(m_async.logs[5].ctx_left == 4u && m_async.logs[5].ctx_right == 0u &&
                  m_async.logs[5].n_codes == 8u && m_async.logs[5].first_code == 112u && m_async.logs[5].last_code == 119u,
                  "final EOF chunk geometry L=4 R=0 [112..119]");
            CHECK(sa.ttfa_tokens == 18u, "TTFA triggered at first_chunk(16) + right_ctx(2) = 18 tokens");
        }

        q4_aud_pipe_destroy(ps);
        q4_aud_pipe_destroy(pa);
        mock_voc_free(&m_sync);
        mock_voc_free(&m_async);
    }

    /* 2b. Exact chunk-boundary EOF regression: R=0, xfade=0 on N={1,16,41,66} MUST emit
     *     is_final=true exactly once on BOTH pcm16_cb and pcm_f32_cb with n_samples > 0! */
    const uint32_t boundary_lens[] = { 1u, 16u, 41u, 66u };
    for (size_t bi = 0u; bi < sizeof(boundary_lens) / sizeof(boundary_lens[0]); bi++) {
        const uint32_t N = boundary_lens[bi];
        mock_voc_t ms, ma;
        memset(&ms, 0, sizeof(ms));
        memset(&ma, 0, sizeof(ma));
        ms.hop = 480u; ms.sample_rate = 24000u; ms.pcm16_chunk_sizes_ok = true; ms.f32_nonzero_ok = true;
        ma.hop = 480u; ma.sample_rate = 24000u; ma.pcm16_chunk_sizes_ok = true; ma.f32_nonzero_ok = true;

        q4_aud_pipe_cfg_t cs, ca;
        q4_aud_pipe_cfg_default(&cs);
        cs.first_chunk_toks = (N == 1u) ? 1u : 16u;
        cs.right_ctx_toks   = 0u;
        cs.xfade_samples    = 0u;
        cs.exec_mode        = Q4_AUD_PIPE_MODE_SYNC;
        cs.decode_fn        = mock_decode_fn;
        cs.pcm16_cb         = mock_pcm16_cb;
        cs.pcm_f32_cb       = mock_f32_cb;
        cs.user             = &ms;

        ca = cs;
        ca.exec_mode = Q4_AUD_PIPE_MODE_ASYNC;
        ca.user      = &ma;

        q4_audio_pipeline_t *ps = NULL, *pa = NULL;
        CHECK(q4_aud_pipe_create(&cs, &ps) == Q4_AUD_OK, "create R=0 XF=0 SYNC pipe");
        CHECK(q4_aud_pipe_create(&ca, &pa) == Q4_AUD_OK, "create R=0 XF=0 ASYNC pipe");
        for (uint32_t t = 0u; t < N; t++) {
            CHECK(q4_aud_pipe_push_code(ps, t) == Q4_AUD_OK, "push R=0 XF=0 SYNC");
            CHECK(q4_aud_pipe_push_code(pa, t) == Q4_AUD_OK, "push R=0 XF=0 ASYNC");
        }
        CHECK(q4_aud_pipe_finish(ps) == Q4_AUD_OK, "finish R=0 XF=0 SYNC");
        CHECK(q4_aud_pipe_finish(pa) == Q4_AUD_OK, "finish R=0 XF=0 ASYNC");

        const size_t exp = (size_t)N * 480u;
        CHECK(ms.pcm16_len == exp && ma.pcm16_len == exp, "R=0 XF=0 exact PCM16 sample count");
        CHECK(ms.f32_len == exp && ma.f32_len == exp, "R=0 XF=0 exact FP32 sample count");
        CHECK(ms.pcm16_final_count == 1u && ma.pcm16_final_count == 1u, "R=0 XF=0 exact 1 PCM16 is_final=true");
        CHECK(ms.f32_final_count == 1u && ma.f32_final_count == 1u, "R=0 XF=0 exact 1 FP32 is_final=true");
        CHECK(ms.pcm16_chunk_sizes_ok && ma.pcm16_chunk_sizes_ok, "R=0 XF=0 valid PCM16 chunk sizes (>0)");
        CHECK(ms.f32_nonzero_ok && ma.f32_nonzero_ok, "R=0 XF=0 valid FP32 chunk sizes (>0)");
        CHECK(memcmp(ms.pcm16, ma.pcm16, exp * sizeof(int16_t)) == 0, "R=0 XF=0 0-ULP PCM16 SYNC==ASYNC");
        CHECK(memcmp(ms.pcm_f32, ma.pcm_f32, exp * sizeof(float)) == 0, "R=0 XF=0 0-ULP FP32 SYNC==ASYNC");

        q4_aud_pipe_destroy(ps);
        q4_aud_pipe_destroy(pa);
        mock_voc_free(&ms);
        mock_voc_free(&ma);
    }
}

/* =========================================================================
 * Test 3: Hann Overlap-Add Crossfade Exactness & Click Elimination
 * ========================================================================= */
static void test_03_hann_crossfade_identity_and_click_suppression(void) {
    const uint32_t N = 90u;
    const uint32_t hop = 480u;

    /* 3a. Continuous sine wave -> exact identity across every seam (max err < 1e-6) */
    mock_voc_t m_sine;
    memset(&m_sine, 0, sizeof(m_sine));
    m_sine.hop = hop; m_sine.sample_rate = 24000u; m_sine.sine_mode = true; m_sine.pcm16_chunk_sizes_ok = true;

    q4_aud_pipe_cfg_t cfg;
    q4_aud_pipe_cfg_default(&cfg);
    cfg.decode_fn  = mock_decode_fn;
    cfg.pcm_f32_cb = mock_f32_cb;
    cfg.user       = &m_sine;

    q4_audio_pipeline_t *p = NULL;
    CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_OK, "create sine pipe");
    for (uint32_t t = 0u; t < N; t++) (void)q4_aud_pipe_push_code(p, t);
    CHECK(q4_aud_pipe_finish(p) == Q4_AUD_OK, "finish sine pipe");

    float max_err = 0.0f;
    for (size_t i = 0u; i < m_sine.f32_len; i++) {
        const float ref = 0.5f * sinf((float)(2.0 * M_PI * 440.0 * (double)i / 24000.0));
        const float e = fabsf(m_sine.pcm_f32[i] - ref);
        if (e > max_err) max_err = e;
    }
    CHECK(m_sine.f32_len == (size_t)N * hop && max_err < 1e-5f,
          "Hann crossfade preserves continuous sine wave with <1e-5 error across all seams");
    q4_aud_pipe_destroy(p);
    mock_voc_free(&m_sine);

    /* 3b. Hard +/-0.35 DC step perturbation at seams: xfade=48 cuts max seam jump >10x vs xfade=0! */
    float max_jump_no_xf = 0.0f, max_jump_xf48 = 0.0f;
    for (int mode = 0; mode < 2; mode++) {
        mock_voc_t ms;
        memset(&ms, 0, sizeof(ms));
        ms.hop = hop; ms.sample_rate = 24000u; ms.sine_mode = true; ms.add_seam_step = true;
        q4_aud_pipe_cfg_t cs;
        q4_aud_pipe_cfg_default(&cs);
        cs.exec_mode     = Q4_AUD_PIPE_MODE_SYNC;
        cs.xfade_samples = (mode == 0) ? 0u : 48u;
        cs.decode_fn     = mock_decode_fn;
        cs.pcm_f32_cb    = mock_f32_cb;
        cs.user          = &ms;

        q4_audio_pipeline_t *ps = NULL;
        CHECK(q4_aud_pipe_create(&cs, &ps) == Q4_AUD_OK, "create seam-step pipe");
        for (uint32_t t = 0u; t < N; t++) (void)q4_aud_pipe_push_code(ps, t);
        CHECK(q4_aud_pipe_finish(ps) == Q4_AUD_OK, "finish seam-step pipe");

        const size_t seam_idx = 16u * hop; /* exact boundary between chunk 0 and chunk 1 */
        float mj = 0.0f;
        for (size_t j = seam_idx - 64u; j < seam_idx + 16u; j++) {
            const float d = fabsf(ms.pcm_f32[j] - ms.pcm_f32[j - 1u]);
            if (d > mj) mj = d;
        }
        if (mode == 0) max_jump_no_xf = mj;
        else           max_jump_xf48  = mj;

        q4_aud_pipe_destroy(ps);
        mock_voc_free(&ms);
    }
    printf("  [XFADE] seam max_step: no_xfade=%.4f -> hann_xfade48=%.4f (%.1fx smoother)\n",
           max_jump_no_xf, max_jump_xf48, max_jump_no_xf / (max_jump_xf48 + 1e-9f));
    CHECK(max_jump_no_xf > 0.60f && max_jump_xf48 < 0.08f,
          "48-sample Hann crossfade suppresses 0.70 seam click by >8x");
}

/* =========================================================================
 * Test 4: Real Async Concurrency Hiding >= 80% Vocoder Wall Time + Backpressure
 * ========================================================================= */
static void test_04_async_latency_hiding_and_bounded_backpressure(void) {
    /* Producer generates 68 tokens @ 4 ms/tok = ~272 ms; vocoder takes 45 ms per chunk (3 chunks = ~135 ms).
     * Serial SYNC takes ~272 + 135 = ~407 ms; ASYNC overlaps chunks 0 & 1 behind producer! */
    const uint32_t N = 68u;
    double wall_sync = 0.0, wall_async = 0.0, overlap_pct = 0.0;

    for (int m = 0; m < 2; m++) {
        mock_voc_t mv;
        memset(&mv, 0, sizeof(mv));
        mv.hop = 480u; mv.sample_rate = 24000u; mv.decode_delay_ms = 45u; mv.pcm16_chunk_sizes_ok = true;

        q4_aud_pipe_cfg_t cfg;
        q4_aud_pipe_cfg_default(&cfg);
        cfg.exec_mode     = (m == 0) ? Q4_AUD_PIPE_MODE_SYNC : Q4_AUD_PIPE_MODE_ASYNC;
        cfg.ring_capacity = 2u; /* deliberately tight ring to exercise backpressure safety! */
        cfg.decode_fn     = mock_decode_fn;
        cfg.pcm16_cb      = mock_pcm16_cb;
        cfg.user          = &mv;

        q4_audio_pipeline_t *p = NULL;
        CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_OK, "create overlap bench pipe");
        for (uint32_t t = 0u; t < N; t++) {
            sleep_ms(4u);
            CHECK(q4_aud_pipe_push_code(p, t) == Q4_AUD_OK, "overlap push_code");
        }
        CHECK(q4_aud_pipe_finish(p) == Q4_AUD_OK, "overlap finish");

        q4_aud_pipe_stats_t st;
        q4_aud_pipe_get_stats(p, &st);
        CHECK(st.pcm_samples_emitted == (size_t)N * 480u, "overlap exact sample count");
        if (m == 0) {
            wall_sync = st.wall_ms;
        } else {
            wall_async  = st.wall_ms;
            overlap_pct = st.vocoder_overlap_pct;
        }
        q4_aud_pipe_destroy(p);
        mock_voc_free(&mv);
    }
    printf("  [OVERLAP] SYNC=%.1fms vs ASYNC=%.1fms (saved=%.1fms, hidden=%.1f%%)\n",
           wall_sync, wall_async, wall_sync - wall_async, overlap_pct);
    CHECK(wall_async < wall_sync * 0.88 && overlap_pct >= 80.0,
          "ASYNC pipeline hides >=80% vocoder latency behind producer token generation");
}

/* =========================================================================
 * Test 5: <= 20 ms Atomic Barge-In Abort (Internal, External, Callback, Full-Ring)
 * ========================================================================= */
typedef struct barge_arg_s {
    q4_audio_pipeline_t *pipe;
    _Atomic bool        *ext_flag;
    uint32_t             delay_ms;
    _Atomic uint64_t     fired_ns;
} barge_arg_t;

static void *barge_thread_fn(void *arg) {
    barge_arg_t *b = (barge_arg_t *)arg;
    sleep_ms(b->delay_ms);
    atomic_store_explicit(&b->fired_ns, mono_now_ns(), memory_order_release);
    if (b->ext_flag) {
        atomic_store_explicit(b->ext_flag, true, memory_order_release);
    } else if (b->pipe) {
        q4_aud_pipe_request_abort(b->pipe);
    }
    return NULL;
}

static void test_05_atomic_barge_in_abort_under_20ms(void) {
    /* 5a. Internal q4_aud_pipe_request_abort() from concurrent thread while ring is saturated! */
    {
        mock_voc_t mv;
        memset(&mv, 0, sizeof(mv));
        mv.hop = 480u; mv.sample_rate = 24000u; mv.decode_delay_ms = 60u; mv.pcm16_chunk_sizes_ok = true;

        q4_aud_pipe_cfg_t cfg;
        q4_aud_pipe_cfg_default(&cfg);
        cfg.ring_capacity = 2u; /* will block producer quickly -> abort MUST wake it < 20 ms! */
        cfg.decode_fn     = mock_decode_fn;
        cfg.pcm16_cb      = mock_pcm16_cb;
        cfg.user          = &mv;

        q4_audio_pipeline_t *p = NULL;
        CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_OK, "create barge-in pipe");

        barge_arg_t ba;
        ba.pipe = p; ba.ext_flag = NULL; ba.delay_ms = 25u;
        atomic_init(&ba.fired_ns, 0ULL);
        pthread_t bt;
        CHECK(pthread_create(&bt, NULL, barge_thread_fn, &ba) == 0, "spawn barge-in thread");

        for (uint32_t t = 0u; t < 400u; t++) {
            (void)q4_aud_pipe_push_code(p, t);
            if (q4_aud_pipe_is_aborted(p)) break;
        }
        CHECK(q4_aud_pipe_finish(p) == Q4_AUD_OK, "finish after internal barge-in");
        const uint64_t stopped_ns = mono_now_ns();
        (void)pthread_join(bt, NULL);

        q4_aud_pipe_stats_t st;
        q4_aud_pipe_get_stats(p, &st);
        const uint64_t fired_ns = atomic_load_explicit(&ba.fired_ns, memory_order_acquire);
        const double wall_abort_ms = (fired_ns > 0ULL && stopped_ns >= fired_ns)
                                   ? ((double)(stopped_ns - fired_ns) * 1e-6) : 999.0;
        printf("  [BARGE-IN internal] stop_latency=%.2fms (stats=%.2fms, chunks=%u/%u)\n",
               wall_abort_ms, st.abort_latency_ms, st.chunks_completed, st.chunks_dispatched);
        CHECK(st.aborted && wall_abort_ms <= 20.0, "internal atomic barge-in stops in <= 20 ms");
        q4_aud_pipe_destroy(p);
        mock_voc_free(&mv);
    }

    /* 5b. External _Atomic bool flag (like Audar ctx->abort_requested) */
    {
        _Atomic bool ext_abort = false;
        mock_voc_t mv;
        memset(&mv, 0, sizeof(mv));
        mv.hop = 480u; mv.sample_rate = 24000u; mv.decode_delay_ms = 60u; mv.pcm16_chunk_sizes_ok = true;

        q4_aud_pipe_cfg_t cfg;
        q4_aud_pipe_cfg_default(&cfg);
        cfg.ring_capacity  = 2u;
        cfg.decode_fn      = mock_decode_fn;
        cfg.pcm16_cb       = mock_pcm16_cb;
        cfg.external_abort = &ext_abort;
        cfg.user           = &mv;

        q4_audio_pipeline_t *p = NULL;
        CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_OK, "create external-abort pipe");
        barge_arg_t ba;
        ba.pipe = p; ba.ext_flag = &ext_abort; ba.delay_ms = 20u;
        atomic_init(&ba.fired_ns, 0ULL);
        pthread_t bt;
        CHECK(pthread_create(&bt, NULL, barge_thread_fn, &ba) == 0, "spawn ext-abort thread");

        for (uint32_t t = 0u; t < 400u; t++) {
            (void)q4_aud_pipe_push_code(p, t);
            if (q4_aud_pipe_is_aborted(p)) break;
        }
        CHECK(q4_aud_pipe_finish(p) == Q4_AUD_OK, "finish after external abort");
        const uint64_t stopped_ns = mono_now_ns();
        (void)pthread_join(bt, NULL);

        q4_aud_pipe_stats_t st;
        q4_aud_pipe_get_stats(p, &st);
        const uint64_t fired_ns = atomic_load_explicit(&ba.fired_ns, memory_order_acquire);
        const double wall_abort_ms = (fired_ns > 0ULL && stopped_ns >= fired_ns)
                                   ? ((double)(stopped_ns - fired_ns) * 1e-6) : 999.0;
        printf("  [BARGE-IN external] stop_latency=%.2fms\n", wall_abort_ms);
        CHECK(st.aborted && wall_abort_ms <= 20.0, "external _Atomic bool barge-in stops in <= 20 ms");
        q4_aud_pipe_destroy(p);
        mock_voc_free(&mv);
    }

    /* 5c. Callback returning false stops pipeline immediately */
    {
        mock_voc_t mv;
        memset(&mv, 0, sizeof(mv));
        mv.hop = 480u; mv.sample_rate = 24000u; mv.pcm16_chunk_sizes_ok = true; mv.cb_abort_after = 5;

        q4_aud_pipe_cfg_t cfg;
        q4_aud_pipe_cfg_default(&cfg);
        cfg.decode_fn = mock_decode_fn;
        cfg.pcm16_cb  = mock_pcm16_cb;
        cfg.user      = &mv;

        q4_audio_pipeline_t *p = NULL;
        CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_OK, "create cb-abort pipe");
        for (uint32_t t = 0u; t < 150u; t++) {
            (void)q4_aud_pipe_push_code(p, t);
        }
        CHECK(q4_aud_pipe_finish(p) == Q4_AUD_OK, "finish after cb abort");
        q4_aud_pipe_stats_t st;
        q4_aud_pipe_get_stats(p, &st);
        CHECK(st.aborted && mv.pcm16_callbacks == 5u, "pcm16_cb=false stops cleanly at callback 5");
        q4_aud_pipe_destroy(p);
        mock_voc_free(&mv);
    }

    /* 5d. Concurrent q4_aud_pipe_request_abort() & q4_aud_pipe_destroy() mid-decode_fn (80 ms)
     *     when external_abort != NULL MUST both stop decode_fn in <= 20 ms! */
    for (int mode = 0; mode < 2; mode++) {
        _Atomic bool ext_abort = false;
        mock_voc_t mv;
        memset(&mv, 0, sizeof(mv));
        mv.hop = 480u; mv.sample_rate = 24000u; mv.decode_delay_ms = 80u; mv.pcm16_chunk_sizes_ok = true;

        q4_aud_pipe_cfg_t cfg;
        q4_aud_pipe_cfg_default(&cfg);
        cfg.ring_capacity  = 2u;
        cfg.decode_fn      = mock_decode_fn;
        cfg.pcm16_cb       = mock_pcm16_cb;
        cfg.external_abort = &ext_abort;
        cfg.user           = &mv;

        q4_audio_pipeline_t *p = NULL;
        CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_OK, "create ext-configured internal-abort pipe");

        for (uint32_t t = 0u; t < 20u; t++) {
            (void)q4_aud_pipe_push_code(p, t);
        }
        sleep_ms(10u); /* let worker enter 80 ms mock_decode_fn */

        if (mode == 0) {
            const uint64_t t0 = mono_now_ns();
            q4_aud_pipe_request_abort(p);
            CHECK(q4_aud_pipe_finish(p) == Q4_AUD_OK, "finish after request_abort with external_abort set");
            const double dt_ms = (double)(mono_now_ns() - t0) * 1e-6;
            printf("  [BARGE-IN ext+req_abort] stop_latency=%.2fms\n", dt_ms);
            CHECK(dt_ms <= 20.0, "request_abort stops mid-decode_fn in <= 20 ms even when external_abort != NULL");
            q4_aud_pipe_destroy(p);
        } else {
            const uint64_t t0 = mono_now_ns();
            q4_aud_pipe_destroy(p);
            const double dt_ms = (double)(mono_now_ns() - t0) * 1e-6;
            printf("  [BARGE-IN ext+destroy] stop_latency=%.2fms\n", dt_ms);
            CHECK(dt_ms <= 20.0, "destroy stops mid-decode_fn in <= 20 ms even when external_abort != NULL");
        }
        mock_voc_free(&mv);
    }
}

/* =========================================================================
 * Test 6: Fail-Closed Error Propagation & Repeated Lifecycle Stress (0 Leaks)
 * ========================================================================= */
static void test_06_error_propagation_and_lifecycle_stress(void) {
    /* 6a. Vocoder OOM error propagates cleanly to finish() with zero leaks */
    {
        mock_voc_t mv;
        memset(&mv, 0, sizeof(mv));
        mv.hop = 480u; mv.sample_rate = 24000u; mv.fail_on_call = 2; mv.pcm16_chunk_sizes_ok = true;

        q4_aud_pipe_cfg_t cfg;
        q4_aud_pipe_cfg_default(&cfg);
        cfg.decode_fn = mock_decode_fn;
        cfg.pcm16_cb  = mock_pcm16_cb;
        cfg.user      = &mv;

        q4_audio_pipeline_t *p = NULL;
        CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_OK, "create error-prop pipe");
        for (uint32_t t = 0u; t < 80u; t++) {
            int rc = q4_aud_pipe_push_code(p, t);
            if (rc != Q4_AUD_OK) break;
        }
        int frc = q4_aud_pipe_finish(p);
        CHECK(frc == Q4_AUD_ERR_OOM, "vocoder OOM propagates through finish()");
        q4_aud_pipe_destroy(p);
        mock_voc_free(&mv);
    }

    /* 6b. Truncated vocoder buffer fails closed with Q4_AUD_ERR_INTERNAL */
    {
        mock_voc_t mv;
        memset(&mv, 0, sizeof(mv));
        mv.hop = 480u; mv.sample_rate = 24000u; mv.truncate_out = true; mv.pcm16_chunk_sizes_ok = true;

        q4_aud_pipe_cfg_t cfg;
        q4_aud_pipe_cfg_default(&cfg);
        cfg.exec_mode = Q4_AUD_PIPE_MODE_SYNC;
        cfg.decode_fn = mock_decode_fn;
        cfg.pcm16_cb  = mock_pcm16_cb;
        cfg.user      = &mv;

        q4_audio_pipeline_t *p = NULL;
        CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_OK, "create trunc pipe");
        for (uint32_t t = 0u; t < 20u; t++) {
            int rc = q4_aud_pipe_push_code(p, t);
            if (rc != Q4_AUD_OK) break;
        }
        CHECK(q4_aud_pipe_finish(p) == Q4_AUD_ERR_INTERNAL, "truncated vocoder output rejected fail-closed");
        q4_aud_pipe_destroy(p);
        mock_voc_free(&mv);
    }

    /* 6c. 24-iteration destroy-without-finish & mixed-length stress (zero ASan/LSan leaks!) */
    for (uint32_t iter = 0u; iter < 24u; iter++) {
        mock_voc_t mv;
        memset(&mv, 0, sizeof(mv));
        mv.hop = 480u; mv.sample_rate = 24000u; mv.pcm16_chunk_sizes_ok = true;
        q4_aud_pipe_cfg_t cfg;
        q4_aud_pipe_cfg_default(&cfg);
        cfg.ring_capacity = 1u + (iter % 4u);
        cfg.left_ctx_toks = iter % 5u;
        cfg.right_ctx_toks = iter % 3u;
        cfg.xfade_samples = (iter % 2u == 0u) ? 48u : 0u;
        cfg.decode_fn = mock_decode_fn;
        cfg.pcm16_cb  = mock_pcm16_cb;
        cfg.user      = &mv;

        q4_audio_pipeline_t *p = NULL;
        CHECK(q4_aud_pipe_create(&cfg, &p) == Q4_AUD_OK, "stress create");
        const uint32_t len = 10u + (iter * 7u) % 70u;
        for (uint32_t t = 0u; t < len; t++) (void)q4_aud_pipe_push_code(p, t);
        if ((iter % 3u) != 0u) {
            CHECK(q4_aud_pipe_finish(p) == Q4_AUD_OK, "stress finish");
        }
        /* Every 3rd iter destroys directly without calling finish() -> must drain & join cleanly! */
        q4_aud_pipe_destroy(p);
        mock_voc_free(&mv);
    }
}

int main(void) {
    printf("=== q4_audio_pipeline standalone C11 async streaming & barge-in tests ===\n");
    test_01_config_validation();
    test_02_sync_vs_async_exact_parity_and_geometry();
    test_03_hann_crossfade_identity_and_click_suppression();
    test_04_async_latency_hiding_and_bounded_backpressure();
    test_05_atomic_barge_in_abort_under_20ms();
    test_06_error_propagation_and_lifecycle_stress();
    printf("RESULT: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
