/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_eager_duplex.c — Harmony V8 Eager Full-Duplex Voice Turn-Taking Engine
 *                     (Pure ISO C11, Zero ONNXRuntime, Zero External Deps)
 *
 * Components:
 *   1. 16 kHz Energy + 8-Subband Spectral-Flatness / TEN-VAD-compatible VAD
 *      (10 ms hops, < 0.05 ms/frame, 0 heap allocs, Arabic/English profiles).
 *   2. Pure-C11 Smart Turn v3 INT8 endpoint probability scorer:
 *      - Fail-closed mmap Q4ST v1 loader + FIPS 180-4 SHA-256 verification.
 *      - Exact Whisper 80-bin Slaney log-Mel frontend (cached Bluestein FFT).
 *      - Whisper-tiny encoder (Conv1d x2 + GELU + pos_embed + N layers MHA/FFN)
 *        + attention pooling + 3-layer MLP classifier + sigmoid.
 *      - Base ARMv8.0-A NEON (zero dotprod/i8mm/fp16 base-C ISA leaks).
 *   3. Thread-safe, TSan-clean Eager Full-Duplex Speculative State Machine:
 *        IDLE -> SPEAKING -> PAUSE_SPECULATE -> COMMIT_SPEAK | CANCEL_CONTINUE -> BARGE_IN
 *      with epoch-fenced rollback, zero audio leakage, and <= 10 ms barge-in abort.
 */

#define _GNU_SOURCE
#include "q4_eager_duplex.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define Q4_ST_MAX_FILE_BYTES   (64u * 1024u * 1024u)
#define Q4_ST_MAX_LAYERS       12u
#define Q4_ST_MAX_D_MODEL      768u
#define Q4_ST_MAX_HEADS        16u
#define Q4_ST_MAX_FFN          3072u
#define Q4_ST_MAX_SOURCE_POS   1500u
#define Q4_ST_MAX_MEL_BINS     128u
#define Q4_ST_MAX_HEAD_HIDDEN  512u
#define Q4_ST_Q8_BLOCK_ELEMS   32u
#define Q4_ST_Q8_BLOCK_BYTES   34u

/* =========================================================================
 * 0. Utilities: Monotonic Clock, Overflow Checks, FP16, SHA-256, Minimal JSON
 * ========================================================================= */

static uint64_t duplex_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void duplex_set_err(char *buf, size_t cap, const char *msg) {
    if (buf && cap > 0u) {
        (void)snprintf(buf, cap, "%s", msg ? msg : "unknown error");
    }
}

static bool duplex_mul_size(size_t a, size_t b, size_t *out) {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return true;
    }
    if (b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static float duplex_fp16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)(h >> 15)) << 31;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t man = (uint32_t)(h & 0x03FFu);
    uint32_t bits = 0u;

    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((man & 0x0400u) == 0u) {
                man <<= 1;
                exp--;
            }
            man &= 0x03FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (man << 13);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint32_t sha_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static const uint32_t k_st_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static void st_sha256_block(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)blk[i * 4 + 0] << 24) |
               ((uint32_t)blk[i * 4 + 1] << 16) |
               ((uint32_t)blk[i * 4 + 2] << 8)  |
               ((uint32_t)blk[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        const uint32_t s0 = sha_rotr32(w[i - 15], 7u) ^ sha_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
        const uint32_t s1 = sha_rotr32(w[i - 2], 17u) ^ sha_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; i++) {
        const uint32_t S1  = sha_rotr32(e, 6u) ^ sha_rotr32(e, 11u) ^ sha_rotr32(e, 25u);
        const uint32_t ch  = (e & f) ^ ((~e) & g);
        const uint32_t t1  = h + S1 + ch + k_st_sha256_k[i] + w[i];
        const uint32_t S0  = sha_rotr32(a, 2u) ^ sha_rotr32(a, 13u) ^ sha_rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2  = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void st_sha256(const uint8_t *data, size_t len, uint8_t out32[32]) {
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    const size_t full_blocks = len >> 6;
    for (size_t i = 0u; i < full_blocks; i++) {
        st_sha256_block(st, data + (i << 6));
    }
    uint8_t tail[64];
    memset(tail, 0, sizeof(tail));
    const size_t rem = len & 63u;
    if (rem > 0u) memcpy(tail, data + (full_blocks << 6), rem);
    tail[rem] = 0x80u;
    if (rem >= 56u) {
        st_sha256_block(st, tail);
        memset(tail, 0, sizeof(tail));
    }
    const uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; i++) {
        tail[56 + i] = (uint8_t)((bit_len >> (56 - 8 * i)) & 0xFFu);
    }
    st_sha256_block(st, tail);
    for (int i = 0; i < 8; i++) {
        out32[i * 4 + 0] = (uint8_t)((st[i] >> 24) & 0xFFu);
        out32[i * 4 + 1] = (uint8_t)((st[i] >> 16) & 0xFFu);
        out32[i * 4 + 2] = (uint8_t)((st[i] >> 8) & 0xFFu);
        out32[i * 4 + 3] = (uint8_t)(st[i] & 0xFFu);
    }
}

static const char *st_json_find_value(const char *json, const char *key) {
    if (!json || !key || !key[0]) return NULL;
    char pat[80];
    int n = snprintf(pat, sizeof(pat), "\"%s\"", key);
    if (n <= 0 || (size_t)n >= sizeof(pat)) return NULL;
    const char *p = json;
    while ((p = strstr(p, pat)) != NULL) {
        p += (size_t)n;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == ':') {
            p++;
            while (*p && isspace((unsigned char)*p)) p++;
            return p;
        }
    }
    return NULL;
}

static bool st_meta_get_u32(const char *json, const char *key, uint32_t *out_val) {
    const char *v = st_json_find_value(json, key);
    if (!v || !out_val) return false;
    if (!isdigit((unsigned char)*v)) return false;
    char *end = NULL;
    errno = 0;
    unsigned long ul = strtoul(v, &end, 10);
    if (errno != 0 || end == v || ul > (unsigned long)UINT32_MAX) return false;
    *out_val = (uint32_t)ul;
    return true;
}

static bool st_meta_get_f32(const char *json, const char *key, float *out_val) {
    const char *v = st_json_find_value(json, key);
    if (!v || !out_val) return false;
    char *end = NULL;
    errno = 0;
    float fv = strtof(v, &end);
    if (errno != 0 || end == v || !isfinite(fv)) return false;
    *out_val = fv;
    return true;
}

/* =========================================================================
 * 1. Component 1: 16 kHz Energy + 8-Band Spectral-Flatness / TEN-VAD Frontend
 * ========================================================================= */

static void vad_update_biquads(q4_duplex_vad_state_t *st, uint32_t sr) {
    if (sr < 8000u) sr = 16000u;
    if (sr > 48000u) sr = 48000u;
    if (st->sr_cached == sr) return;

    const double fs = (double)sr;
    const double q  = 0.7071067811865475; /* Butterworth 1/sqrt(2) */

    /* 2nd-order Butterworth HPF @ 250 Hz */
    {
        const double w0 = 2.0 * M_PI * 250.0 / fs;
        const double cw = cos(w0);
        const double sw = sin(w0);
        const double al = sw / (2.0 * q);
        const double a0 = 1.0 + al;
        st->hp_b0 = (float)(((1.0 + cw) * 0.5) / a0);
        st->hp_b1 = (float)(-(1.0 + cw) / a0);
        st->hp_b2 = (float)(((1.0 + cw) * 0.5) / a0);
        st->hp_a1 = (float)((-2.0 * cw) / a0);
        st->hp_a2 = (float)((1.0 - al) / a0);
    }

    /* 2nd-order Butterworth LPF @ min(3600 Hz, 0.42 * fs) */
    {
        double fc = 3600.0;
        if (fc > 0.42 * fs) fc = 0.42 * fs;
        const double w0 = 2.0 * M_PI * fc / fs;
        const double cw = cos(w0);
        const double sw = sin(w0);
        const double al = sw / (2.0 * q);
        const double a0 = 1.0 + al;
        st->lp_b0 = (float)(((1.0 - cw) * 0.5) / a0);
        st->lp_b1 = (float)((1.0 - cw) / a0);
        st->lp_b2 = (float)(((1.0 - cw) * 0.5) / a0);
        st->lp_a1 = (float)((-2.0 * cw) / a0);
        st->lp_a2 = (float)((1.0 - al) / a0);
    }

    st->hp_z1 = st->hp_z2 = 0.0f;
    st->lp_z1 = st->lp_z2 = 0.0f;
    st->sr_cached = sr;
}

void q4_duplex_vad_cfg_default(q4_duplex_vad_cfg_t *cfg, q4_duplex_lang_profile_t lang) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->sample_rate        = 16000u;
    cfg->hop_ms             = 10u;
    cfg->onset_ms           = 40u;
    cfg->speech_prob_thresh = 0.50f;
    cfg->sfm_max_speech     = 0.72f;
    cfg->min_rms_floor      = 0.007f;
    if (lang == Q4_DUPLEX_LANG_ARABIC) {
        cfg->hangover_ms = 200u;
    } else if (lang == Q4_DUPLEX_LANG_ENGLISH) {
        cfg->hangover_ms = 140u;
    } else {
        cfg->hangover_ms = 170u;
    }
}

void q4_duplex_vad_init(q4_duplex_vad_state_t *st, const q4_duplex_vad_cfg_t *cfg_opt) {
    if (!st) return;
    q4_duplex_vad_cfg_t cfg;
    if (cfg_opt) {
        cfg = *cfg_opt;
    } else {
        q4_duplex_vad_cfg_default(&cfg, Q4_DUPLEX_LANG_DEFAULT);
    }
    if (cfg.sample_rate < 8000u || cfg.sample_rate > 48000u) cfg.sample_rate = 16000u;
    if (cfg.hop_ms == 0u) cfg.hop_ms = 10u;
    if (cfg.onset_ms == 0u) cfg.onset_ms = 40u;
    if (cfg.hangover_ms == 0u) cfg.hangover_ms = 160u;
    if (!(cfg.speech_prob_thresh > 0.05f && cfg.speech_prob_thresh < 0.95f)) {
        cfg.speech_prob_thresh = 0.50f;
    }
    if (!(cfg.sfm_max_speech > 0.1f && cfg.sfm_max_speech <= 1.0f)) {
        cfg.sfm_max_speech = 0.72f;
    }
    if (!(cfg.min_rms_floor > 0.0005f && cfg.min_rms_floor < 0.2f)) {
        cfg.min_rms_floor = 0.007f;
    }

    memset(st, 0, sizeof(*st));
    st->cfg                = cfg;
    st->noise_floor_rms    = 0.0035f;
    st->noise_floor_speech = 0.0025f;
    st->min_win_rms        = 1.0f;
    st->initialized        = true;
    vad_update_biquads(st, cfg.sample_rate);
}

void q4_duplex_vad_reset(q4_duplex_vad_state_t *st) {
    if (!st) return;
    const q4_duplex_vad_cfg_t saved = st->cfg;
    q4_duplex_vad_init(st, &saved);
}

static float vad_step_core(q4_duplex_vad_state_t *st,
                           const float *pcm_f32,
                           const int16_t *pcm16_opt,
                           size_t n_samples,
                           uint32_t sample_rate,
                           bool *out_is_speech) {
    if (!st || n_samples == 0u || (!pcm_f32 && !pcm16_opt)) {
        if (out_is_speech) *out_is_speech = false;
        return 0.0f;
    }
    if (!st->initialized) q4_duplex_vad_init(st, NULL);
    if (sample_rate < 8000u) sample_rate = st->cfg.sample_rate;
    if (sample_rate > 48000u) sample_rate = 48000u;
    vad_update_biquads(st, sample_rate);

    uint32_t frame_ms = (uint32_t)(((uint64_t)n_samples * 1000ULL) / (uint64_t)sample_rate);
    if (frame_ms == 0u) frame_ms = 1u;

    /* Fast path: if an external TEN-VAD-compatible frame hook is attached, use its probability */
    if (st->cfg.ext_vad_fn != NULL) {
        int16_t tmp_s16[320];
        const int16_t *s16_ptr = pcm16_opt;
        size_t s16_n = n_samples;
        if (!s16_ptr) {
            if (s16_n > 320u) s16_n = 320u;
            for (size_t i = 0u; i < s16_n; i++) {
                float v = pcm_f32[i];
                if (!isfinite(v)) v = 0.0f;
                if (v > 1.0f) v = 1.0f;
                else if (v < -1.0f) v = -1.0f;
                tmp_s16[i] = (int16_t)lrintf(v * 32767.0f);
            }
            s16_ptr = tmp_s16;
        }
        float p = st->cfg.ext_vad_fn(s16_ptr, s16_n, sample_rate, st->cfg.ext_vad_user);
        if (!isfinite(p) || p < 0.0f) p = 0.0f;
        if (p > 1.0f) p = 1.0f;
        st->frame_count++;
        const bool cand = (p >= st->cfg.speech_prob_thresh);
        if (cand) {
            st->onset_acc_ms += frame_ms;
            if (st->onset_acc_ms >= st->cfg.onset_ms || st->in_speech) {
                st->in_speech   = true;
                st->hang_rem_ms = st->cfg.hangover_ms;
            }
        } else {
            if (!st->in_speech) {
                st->onset_acc_ms = 0u;
            } else if (st->hang_rem_ms > frame_ms) {
                st->hang_rem_ms -= frame_ms;
            } else {
                st->hang_rem_ms  = 0u;
                st->in_speech    = false;
                st->onset_acc_ms = 0u;
            }
        }
        st->last_prob = p;
        if (out_is_speech) *out_is_speech = st->in_speech;
        return p;
    }

    /* Built-in pure-C11 Energy + 8-Subband Goertzel Spectral-Flatness VAD (< 0.02 ms / 10 ms frame) */
    static const float k_sub_hz[8] = {
        320.0f, 520.0f, 780.0f, 1100.0f, 1500.0f, 1950.0f, 2450.0f, 3050.0f
    };
    float g_coeff[8];
    float g_s1[8] = { 0 };
    float g_s2[8] = { 0 };
    const float inv_sr = 1.0f / (float)sample_rate;
    for (int b = 0; b < 8; b++) {
        g_coeff[b] = 2.0f * cosf(2.0f * (float)M_PI * k_sub_hz[b] * inv_sr);
    }

    const float inv_s16 = 1.0f / 32768.0f;
    float dc_x1 = st->dc_x1, dc_y1 = st->dc_y1;
    float hp_z1 = st->hp_z1, hp_z2 = st->hp_z2;
    float lp_z1 = st->lp_z1, lp_z2 = st->lp_z2;
    const float hb0 = st->hp_b0, hb1 = st->hp_b1, hb2 = st->hp_b2, ha1 = st->hp_a1, ha2 = st->hp_a2;
    const float lb0 = st->lp_b0, lb1 = st->lp_b1, lb2 = st->lp_b2, la1 = st->lp_a1, la2 = st->lp_a2;

    double e_tot    = 0.0;
    double e_speech = 0.0;
    float  peak_abs = 0.0f;
    uint32_t zc_cnt = 0u;
    float prev_dc   = dc_y1;

    for (size_t i = 0u; i < n_samples; i++) {
        float x = pcm16_opt ? ((float)pcm16_opt[i] * inv_s16) : pcm_f32[i];
        if (!isfinite(x)) x = 0.0f;

        const float x_dc = x - dc_x1 + 0.995f * dc_y1;
        dc_x1 = x;
        dc_y1 = x_dc;

        const float ax = fabsf(x_dc);
        if (ax > peak_abs) peak_abs = ax;
        if ((x_dc >= 0.0f) != (prev_dc >= 0.0f)) zc_cnt++;
        prev_dc = x_dc;
        e_tot += (double)x_dc * (double)x_dc;

        /* Anti-denormal dither (-360 dB) keeps x86_64 IIR strictly subnormal-free */
        const float x_bp = x_dc + (((i & 4u) != 0u) ? 1e-18f : -1e-18f);
        const float y_hp = hb0 * x_bp + hp_z1;
        hp_z1 = hb1 * x_bp - ha1 * y_hp + hp_z2;
        hp_z2 = hb2 * x_bp - ha2 * y_hp;

        const float y_bp = lb0 * y_hp + lp_z1;
        lp_z1 = lb1 * y_hp - la1 * y_bp + lp_z2;
        lp_z2 = lb2 * y_hp - la2 * y_bp;
        e_speech += (double)y_bp * (double)y_bp;

        /* 8-subband Goertzel update on bandpassed speech signal */
        for (int b = 0; b < 8; b++) {
            const float s0 = y_bp + g_coeff[b] * g_s1[b] - g_s2[b];
            g_s2[b] = g_s1[b];
            g_s1[b] = s0;
        }
    }

    if (fabsf(dc_y1) < 1e-20f) dc_y1 = 0.0f;
    if (fabsf(hp_z1) < 1e-16f) hp_z1 = 0.0f;
    if (fabsf(hp_z2) < 1e-16f) hp_z2 = 0.0f;
    if (fabsf(lp_z1) < 1e-16f) lp_z1 = 0.0f;
    if (fabsf(lp_z2) < 1e-16f) lp_z2 = 0.0f;
    st->dc_x1 = dc_x1; st->dc_y1 = dc_y1;
    st->hp_z1 = hp_z1; st->hp_z2 = hp_z2;
    st->lp_z1 = lp_z1; st->lp_z2 = lp_z2;

    /* Compute 8-subband EMA-smoothed Wiener Spectral Flatness Measure (SFM = GM / AM).
     * Smoothing subband powers across ~30 ms lifts wideband white-noise SFM from ~0.56
     * (single-frame chi2_2) to ~0.82+, cleanly separating harmonic speech (SFM < 0.45). */
    double log_sum = 0.0;
    double lin_sum = 0.0;
    const double eps_p = 1e-9;
    const bool first_f = (st->frame_count == 0u);
    for (int b = 0; b < 8; b++) {
        double pwr = (double)g_s1[b] * (double)g_s1[b] + (double)g_s2[b] * (double)g_s2[b]
                   - (double)g_coeff[b] * (double)g_s1[b] * (double)g_s2[b];
        if (pwr < 0.0) pwr = 0.0;
        const float pf = (float)pwr;
        const float sm = first_f ? pf : (0.65f * st->sub_pwr_ema[b] + 0.35f * pf);
        st->sub_pwr_ema[b] = sm;
        const double spwr = (double)sm + eps_p;
        log_sum += log(spwr);
        lin_sum += spwr;
    }
    const double geom_mean  = exp(log_sum * 0.125);
    const double arith_mean = lin_sum * 0.125;
    float sfm = (float)(geom_mean / (arith_mean + 1e-12));
    if (sfm < 0.0f) sfm = 0.0f;
    if (sfm > 1.0f) sfm = 1.0f;

    const float inv_n      = 1.0f / (float)n_samples;
    const float rms_tot    = sqrtf((float)(e_tot * (double)inv_n));
    const float rms_speech = sqrtf((float)(e_speech * (double)inv_n));
    const float band_ratio = (float)(e_speech / (e_tot + 1e-10));
    const float crest      = peak_abs / (rms_tot + 1e-7f);
    const float zcr_hz     = 0.5f * ((float)zc_cnt * inv_n) * (float)sample_rate;

    st->frame_count++;
    if (st->frame_count == 1u) {
        st->env_mean      = rms_speech;
        st->env_var       = 0.0f;
        st->min_win_rms   = rms_speech;
        st->min_win_ms    = frame_ms;
        st->stationary_ms = 0u;
    } else {
        const float diff = rms_speech - st->env_mean;
        st->env_mean += 0.10f * diff;
        st->env_var   = 0.90f * st->env_var + 0.10f * (diff * diff);
        const float env_cv = sqrtf(st->env_var) / (st->env_mean + 1e-6f);
        if (rms_speech > st->noise_floor_speech && env_cv < 0.20f && sfm > 0.65f) {
            st->stationary_ms += frame_ms;
        } else if (st->stationary_ms > frame_ms * 2u) {
            st->stationary_ms -= frame_ms * 2u;
        } else {
            st->stationary_ms = 0u;
        }

        if (rms_speech < st->min_win_rms) st->min_win_rms = rms_speech;
        st->min_win_ms += frame_ms;
        if (st->min_win_ms >= 1500u) {
            if (st->min_win_rms > st->noise_floor_speech && sfm > 0.55f) {
                st->noise_floor_speech = 0.70f * st->noise_floor_speech + 0.30f * st->min_win_rms;
                if (st->noise_floor_speech > 0.15f) st->noise_floor_speech = 0.15f;
            }
            st->min_win_rms = rms_speech;
            st->min_win_ms  = 0u;
        }
        if (st->stationary_ms >= 1200u) {
            st->noise_floor_speech = 0.92f * st->noise_floor_speech + 0.08f * rms_speech;
            st->noise_floor_rms    = 0.92f * st->noise_floor_rms    + 0.08f * rms_tot;
        }
    }

    const float snr_thresh = fmaxf(st->cfg.min_rms_floor, st->noise_floor_speech * 2.5f);
    const float snr_ratio  = rms_speech / fmaxf(st->noise_floor_speech, 0.002f);
    const float snr_db     = 20.0f * log10f(fmaxf(snr_ratio, 1.0f));

    /* Speech candidate: in-band speech energy + harmonic SFM + non-impulsive crest + vocal ZCR */
    const bool is_candidate = (rms_speech > snr_thresh) &&
                              (band_ratio >= 0.30f) &&
                              (sfm <= st->cfg.sfm_max_speech) &&
                              (crest < 8.5f) &&
                              (zcr_hz >= 40.0f && zcr_hz <= 3400.0f);

    if (!is_candidate && !st->in_speech) {
        const float alpha = (rms_speech < st->noise_floor_speech) ? 0.15f : 0.04f;
        st->noise_floor_rms    = (1.0f - alpha) * st->noise_floor_rms    + alpha * rms_tot;
        st->noise_floor_speech = (1.0f - alpha) * st->noise_floor_speech + alpha * rms_speech;
        if (st->noise_floor_rms < 0.001f)    st->noise_floor_rms    = 0.001f;
        if (st->noise_floor_speech < 0.001f) st->noise_floor_speech = 0.001f;
        if (st->noise_floor_rms > 0.20f)     st->noise_floor_rms    = 0.20f;
        if (st->noise_floor_speech > 0.15f)  st->noise_floor_speech = 0.15f;
    }

    if (is_candidate) {
        st->onset_acc_ms += frame_ms;
        if (st->onset_acc_ms >= st->cfg.onset_ms || st->in_speech) {
            st->in_speech   = true;
            st->hang_rem_ms = st->cfg.hangover_ms;
        }
    } else {
        if (!st->in_speech) {
            st->onset_acc_ms = 0u;
        } else if (st->hang_rem_ms > frame_ms) {
            st->hang_rem_ms -= frame_ms;
        } else {
            st->hang_rem_ms  = 0u;
            st->in_speech    = false;
            st->onset_acc_ms = 0u;
        }
    }

    float target_prob = 0.0f;
    if (st->in_speech) {
        if (is_candidate) {
            const float harmonic_bonus = 0.12f * fmaxf(0.0f, 1.0f - sfm / st->cfg.sfm_max_speech);
            float p = 0.62f + 0.28f * fminf(snr_db / 24.0f, 1.0f) + harmonic_bonus;
            target_prob = fminf(fmaxf(p, 0.60f), 0.99f);
        } else {
            const float frac = (float)st->hang_rem_ms / (float)st->cfg.hangover_ms;
            target_prob = 0.51f + 0.18f * frac;
        }
        st->last_prob = 0.35f * st->last_prob + 0.65f * target_prob;
        if (st->last_prob < 0.51f) st->last_prob = 0.51f;
    } else {
        if (is_candidate && st->onset_acc_ms > 0u) {
            const float ramp = (float)st->onset_acc_ms / (float)st->cfg.onset_ms;
            target_prob = 0.38f * fminf(ramp, 1.0f);
        } else {
            target_prob = 0.0f;
        }
        st->last_prob = 0.45f * st->last_prob + 0.55f * target_prob;
        if (st->last_prob > 0.44f) st->last_prob = 0.44f;
    }

    if (st->last_prob < 0.0f) st->last_prob = 0.0f;
    if (st->last_prob > 1.0f) st->last_prob = 1.0f;
    st->last_sfm    = sfm;
    st->last_snr_db = snr_db;
    if (out_is_speech) *out_is_speech = st->in_speech;
    return st->last_prob;
}

float q4_duplex_vad_step_pcm16(q4_duplex_vad_state_t *st,
                               const int16_t *pcm16,
                               size_t n_samples,
                               uint32_t sample_rate,
                               bool *out_is_speech) {
    return vad_step_core(st, NULL, pcm16, n_samples, sample_rate, out_is_speech);
}

float q4_duplex_vad_step_f32(q4_duplex_vad_state_t *st,
                             const float *pcm_f32,
                             size_t n_samples,
                             uint32_t sample_rate,
                             bool *out_is_speech) {
    return vad_step_core(st, pcm_f32, NULL, n_samples, sample_rate, out_is_speech);
}

/* =========================================================================
 * 2. Component 2: Q4ST v1 Fail-Closed Loader & Pure-C11 Smart Turn v3 Scorer
 * ========================================================================= */

static size_t st_row_byte_stride(uint32_t qtype, uint32_t k) {
    if (k == 0u) return 0u;
    size_t out = 0u;
    switch (qtype) {
        case Q4_ST_QT_F32:
            return duplex_mul_size((size_t)k, 4u, &out) ? out : 0u;
        case Q4_ST_QT_F16:
            return duplex_mul_size((size_t)k, 2u, &out) ? out : 0u;
        case Q4_ST_QT_Q8_0_G32: {
            const uint64_t nb = ((uint64_t)k + 31ULL) >> 5;
            if (nb > (uint64_t)SIZE_MAX) return 0u;
            return duplex_mul_size((size_t)nb, (size_t)Q4_ST_Q8_BLOCK_BYTES, &out) ? out : 0u;
        }
        case Q4_ST_QT_I8_PER_ROW: {
            const uint64_t k_pad = ((uint64_t)k + 3ULL) & ~3ULL;
            if (k_pad > (uint64_t)(SIZE_MAX - 4u)) return 0u;
            return (size_t)(4ULL + k_pad);
        }
        default:
            return 0u;
    }
}

size_t q4_smart_turn_expected_bytes(uint32_t qtype, uint32_t n_dims, const uint32_t dims[4]) {
    if (!dims || n_dims == 0u || n_dims > 4u) return 0u;
    for (uint32_t i = 0u; i < n_dims; i++) {
        if (dims[i] == 0u) return 0u;
    }
    size_t rows = 1u;
    size_t k    = 1u;
    if (n_dims == 1u) {
        k = (size_t)dims[0];
    } else {
        rows = (size_t)dims[0];
        for (uint32_t i = 1u; i < n_dims; i++) {
            if (!duplex_mul_size(k, (size_t)dims[i], &k)) return 0u;
        }
    }
    if (k > (size_t)UINT32_MAX) return 0u;
    const size_t stride = st_row_byte_stride(qtype, (uint32_t)k);
    if (stride == 0u) return 0u;
    size_t total = 0u;
    if (!duplex_mul_size(rows, stride, &total)) return 0u;
    return total;
}

int q4_smart_turn_validate_header(const q4_st_header_t *hdr,
                                  uint64_t file_size,
                                  char *err_buf,
                                  size_t err_cap) {
    if (!hdr) {
        duplex_set_err(err_buf, err_cap, "q4_smart_turn_validate_header: NULL header");
        return Q4_DUPLEX_ERR_ARG;
    }
    if (file_size < (uint64_t)Q4_ST_HEADER_BYTES || file_size > (uint64_t)Q4_ST_MAX_FILE_BYTES) {
        duplex_set_err(err_buf, err_cap, "Q4ST file size out of safe bounds");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    if (hdr->magic[0] != Q4_ST_MAGIC_0 || hdr->magic[1] != Q4_ST_MAGIC_1 ||
        hdr->magic[2] != Q4_ST_MAGIC_2 || hdr->magic[3] != Q4_ST_MAGIC_3) {
        duplex_set_err(err_buf, err_cap, "bad Q4ST magic");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    if (hdr->version != Q4_ST_FORMAT_VERSION) {
        duplex_set_err(err_buf, err_cap, "unsupported Q4ST version");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    if (hdr->model_kind != Q4_ST_MODEL_SMART_TURN_V3) {
        duplex_set_err(err_buf, err_cap, "unsupported Q4ST model_kind");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    if (hdr->reserved_u64_0 != 0ULL || hdr->reserved_u64_1 != 0ULL) {
        duplex_set_err(err_buf, err_cap, "non-zero reserved header u64");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    for (size_t i = 0u; i < sizeof(hdr->reserved); i++) {
        if (hdr->reserved[i] != 0u) {
            duplex_set_err(err_buf, err_cap, "non-zero reserved header tail");
            return Q4_DUPLEX_ERR_FORMAT;
        }
    }
    if (hdr->n_tensors == 0u || hdr->n_tensors > Q4_ST_MAX_TENSORS) {
        duplex_set_err(err_buf, err_cap, "n_tensors out of range");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    if (hdr->sample_rate < 8000u || hdr->sample_rate > 48000u ||
        hdr->n_mel_bins < 16u || hdr->n_mel_bins > Q4_ST_MAX_MEL_BINS ||
        hdr->n_fft < 64u || hdr->n_fft > 2048u || (hdr->n_fft & 1u) != 0u ||
        hdr->hop_length < 16u || hdr->hop_length > hdr->n_fft ||
        hdr->max_audio_sec == 0u || hdr->max_audio_sec > 30u) {
        duplex_set_err(err_buf, err_cap, "invalid Q4ST audio frontend parameters");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    if (hdr->meta_json_len < 2ULL || hdr->meta_json_len > (uint64_t)Q4_ST_MAX_META_BYTES ||
        hdr->meta_json_off < (uint64_t)Q4_ST_HEADER_BYTES ||
        hdr->meta_json_off > file_size ||
        hdr->meta_json_len > file_size - hdr->meta_json_off) {
        duplex_set_err(err_buf, err_cap, "meta_json out of bounds");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    const uint64_t tbl_bytes = (uint64_t)hdr->n_tensors * (uint64_t)Q4_ST_TENSOR_ENTRY_SIZE;
    if (hdr->tensor_table_off < (uint64_t)Q4_ST_HEADER_BYTES ||
        (hdr->tensor_table_off % (uint64_t)Q4_ST_DATA_ALIGN) != 0ULL ||
        hdr->tensor_table_off > file_size ||
        tbl_bytes > file_size - hdr->tensor_table_off) {
        duplex_set_err(err_buf, err_cap, "tensor_table out of bounds or misaligned");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    return Q4_DUPLEX_OK;
}

int q4_smart_turn_validate_tensor(const q4_st_tensor_entry_t *te,
                                  uint64_t file_size,
                                  char *err_buf,
                                  size_t err_cap) {
    if (!te) {
        duplex_set_err(err_buf, err_cap, "NULL tensor entry");
        return Q4_DUPLEX_ERR_ARG;
    }
    for (size_t i = 0u; i < sizeof(te->reserved); i++) {
        if (te->reserved[i] != 0u) {
            duplex_set_err(err_buf, err_cap, "non-zero reserved bytes in tensor entry");
            return Q4_DUPLEX_ERR_FORMAT;
        }
    }
    size_t nul_pos = sizeof(te->name);
    for (size_t i = 0u; i < sizeof(te->name); i++) {
        if (te->name[i] == '\0') {
            nul_pos = i;
            break;
        }
    }
    if (nul_pos == 0u || nul_pos >= sizeof(te->name)) {
        duplex_set_err(err_buf, err_cap, "invalid or unterminated tensor name");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    for (size_t i = nul_pos + 1u; i < sizeof(te->name); i++) {
        if (te->name[i] != '\0') {
            duplex_set_err(err_buf, err_cap, "non-zero trailing padding in tensor name");
            return Q4_DUPLEX_ERR_FORMAT;
        }
    }
    if (te->qtype > (uint32_t)Q4_ST_QT_I8_PER_ROW) {
        duplex_set_err(err_buf, err_cap, "unsupported tensor qtype");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    if (te->n_dims == 0u || te->n_dims > 4u) {
        duplex_set_err(err_buf, err_cap, "invalid tensor n_dims");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    for (uint32_t d = te->n_dims; d < 4u; d++) {
        if (te->dims[d] != 0u) {
            duplex_set_err(err_buf, err_cap, "non-zero unused tensor dims");
            return Q4_DUPLEX_ERR_FORMAT;
        }
    }
    const size_t exp_b = q4_smart_turn_expected_bytes(te->qtype, te->n_dims, te->dims);
    if (exp_b == 0u || te->byte_size != (uint64_t)exp_b) {
        duplex_set_err(err_buf, err_cap, "tensor byte_size mismatch or overflow");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    if (te->data_off < (uint64_t)Q4_ST_HEADER_BYTES ||
        (te->data_off % (uint64_t)Q4_ST_DATA_ALIGN) != 0ULL ||
        te->data_off > file_size ||
        te->byte_size > file_size - te->data_off) {
        duplex_set_err(err_buf, err_cap, "tensor data_off misaligned or out of bounds");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    return Q4_DUPLEX_OK;
}

/* Cached Whisper STFT FFT plan: exact 16x25 Cooley-Tukey fast path for N=400
 * (< 5 ms for 800 frames), with general Bluestein Chirp-Z fallback for any N. */
typedef struct st_fft_plan_s {
    uint32_t n;
    uint32_t m; /* power-of-2 >= 2*n - 1 */
    bool     is_400;
    float    ct25_re[13][25];
    float    ct25_im[13][25];
    float    tw400_re[16][25];
    float    tw400_im[16][25];
    float    tw16_re[8];
    float    tw16_im[8];
    float   *chirp_re;
    float   *chirp_im;
    float   *bfft_re;
    float   *bfft_im;
    float   *tw_re;
    float   *tw_im;
    float   *work_a_re;
    float   *work_a_im;
} st_fft_plan_t;

static void st_radix2_fft(float *re, float *im, uint32_t m, bool inverse,
                          const float *tw_re, const float *tw_im) {
    for (uint32_t i = 1u, j = 0u; i < m; i++) {
        uint32_t bit = m >> 1;
        while ((j & bit) != 0u) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (uint32_t len = 2u; len <= m; len <<= 1) {
        const uint32_t half = len >> 1;
        const uint32_t step = m / len;
        for (uint32_t i = 0u; i < m; i += len) {
            for (uint32_t j = 0u; j < half; j++) {
                const uint32_t ti = j * step;
                const float wr = tw_re[ti];
                const float wi = inverse ? -tw_im[ti] : tw_im[ti];
                const uint32_t u = i + j;
                const uint32_t v = u + half;
                const float vr = re[v] * wr - im[v] * wi;
                const float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
            }
        }
    }
    if (inverse) {
        const float inv_m = 1.0f / (float)m;
        for (uint32_t i = 0u; i < m; i++) {
            re[i] *= inv_m;
            im[i] *= inv_m;
        }
    }
}

static void st_fft_plan_free(st_fft_plan_t *pl) {
    if (!pl) return;
    free(pl->chirp_re);
    free(pl->chirp_im);
    free(pl->bfft_re);
    free(pl->bfft_im);
    free(pl->tw_re);
    free(pl->tw_im);
    free(pl->work_a_re);
    free(pl->work_a_im);
    memset(pl, 0, sizeof(*pl));
}

static int st_fft_plan_init(st_fft_plan_t *pl, uint32_t n) {
    memset(pl, 0, sizeof(*pl));
    if (n < 2u || n > 4096u) return Q4_DUPLEX_ERR_ARG;
    uint32_t m = 1u;
    while (m < 2u * n - 1u) m <<= 1;
    if (m < 2u * n - 1u || m > 16384u) return Q4_DUPLEX_ERR_ARG;

    pl->n = n;
    pl->m = m;
    if (n == 400u) {
        pl->is_400 = true;
        for (int k2 = 0; k2 < 13; k2++) {
            for (int n2 = 0; n2 < 25; n2++) {
                const double ang = -2.0 * M_PI * (double)(k2 * n2) / 25.0;
                pl->ct25_re[k2][n2] = (float)cos(ang);
                pl->ct25_im[k2][n2] = (float)sin(ang);
            }
        }
        for (int n1 = 0; n1 < 16; n1++) {
            for (int k2 = 0; k2 < 25; k2++) {
                const double ang = -2.0 * M_PI * (double)(n1 * k2) / 400.0;
                pl->tw400_re[n1][k2] = (float)cos(ang);
                pl->tw400_im[n1][k2] = (float)sin(ang);
            }
        }
        for (int j = 0; j < 8; j++) {
            const double ang = -2.0 * M_PI * (double)j / 16.0;
            pl->tw16_re[j] = (float)cos(ang);
            pl->tw16_im[j] = (float)sin(ang);
        }
        return Q4_DUPLEX_OK;
    }

    pl->chirp_re  = (float *)calloc(n, sizeof(float));
    pl->chirp_im  = (float *)calloc(n, sizeof(float));
    pl->bfft_re   = (float *)calloc(m, sizeof(float));
    pl->bfft_im   = (float *)calloc(m, sizeof(float));
    pl->tw_re     = (float *)calloc(m / 2u, sizeof(float));
    pl->tw_im     = (float *)calloc(m / 2u, sizeof(float));
    pl->work_a_re = (float *)calloc(m, sizeof(float));
    pl->work_a_im = (float *)calloc(m, sizeof(float));
    if (!pl->chirp_re || !pl->chirp_im || !pl->bfft_re || !pl->bfft_im ||
        !pl->tw_re || !pl->tw_im || !pl->work_a_re || !pl->work_a_im) {
        st_fft_plan_free(pl);
        return Q4_DUPLEX_ERR_OOM;
    }

    for (uint32_t j = 0u; j < m / 2u; j++) {
        const double ang = -2.0 * M_PI * (double)j / (double)m;
        pl->tw_re[j] = (float)cos(ang);
        pl->tw_im[j] = (float)sin(ang);
    }

    for (uint32_t k = 0u; k < n && k < m; k++) {
        const double ang = M_PI * (double)((uint64_t)k * (uint64_t)k) / (double)n;
        const float cr = (float)cos(ang);
        const float ci = (float)sin(ang);
        pl->chirp_re[k] = cr;
        pl->chirp_im[k] = -ci; /* exp(-i * pi * k^2 / N) */
        pl->bfft_re[k]  = cr;
        pl->bfft_im[k]  = ci;  /* exp(+i * pi * k^2 / N) */
        if (k > 0u && k < m) {
            pl->bfft_re[m - k] = cr;
            pl->bfft_im[m - k] = ci;
        }
    }
    st_radix2_fft(pl->bfft_re, pl->bfft_im, m, false, pl->tw_re, pl->tw_im);
    return Q4_DUPLEX_OK;
}

static void st_fft_real_power(st_fft_plan_t *pl, const float *restrict x_win, float *restrict out_pwr) {
    if (pl->is_400) {
        /* Exact Cooley-Tukey 400 = 16 x 25 real-input FFT:
         *   n = 16*n2 + n1 (n1=0..15, n2=0..24), k = 25*k1 + k2 (k1=0..15, k2=0..24). */
        float stage_re[25][16];
        float stage_im[25][16];
        for (int n1 = 0; n1 < 16; n1++) {
            float xr[25];
            for (int n2 = 0; n2 < 25; n2++) xr[n2] = x_win[16 * n2 + n1];
            /* k2 = 0 (real DC) */
            float dc = 0.0f;
            for (int n2 = 0; n2 < 25; n2++) dc += xr[n2];
            stage_re[0][n1] = dc;
            stage_im[0][n1] = 0.0f;
            /* k2 = 1..12 + Hermitian conjugate mirror 25-k2 */
            for (int k2 = 1; k2 <= 12; k2++) {
                float sr = 0.0f, si = 0.0f;
                const float *restrict cr = pl->ct25_re[k2];
                const float *restrict ci = pl->ct25_im[k2];
                for (int n2 = 0; n2 < 25; n2++) {
                    sr += xr[n2] * cr[n2];
                    si += xr[n2] * ci[n2];
                }
                const float tr1 = pl->tw400_re[n1][k2];
                const float ti1 = pl->tw400_im[n1][k2];
                stage_re[k2][n1] = sr * tr1 - si * ti1;
                stage_im[k2][n1] = sr * ti1 + si * tr1;

                const int km = 25 - k2;
                const float tr2 = pl->tw400_re[n1][km];
                const float ti2 = pl->tw400_im[n1][km];
                /* conjugate of (sr, si) is (sr, -si) */
                stage_re[km][n1] = sr * tr2 + si * ti2;
                stage_im[km][n1] = sr * ti2 - si * tr2;
            }
        }
        /* 25 x 16-point radix-2 FFTs writing power for bins k = 25*k1 + k2 <= 200 */
        for (int k2 = 0; k2 < 25; k2++) {
            float re[16], im[16];
            memcpy(re, stage_re[k2], sizeof(re));
            memcpy(im, stage_im[k2], sizeof(im));
            st_radix2_fft(re, im, 16u, false, pl->tw16_re, pl->tw16_im);
            const int k1_lim = (k2 == 0) ? 9 : 8;
            for (int k1 = 0; k1 < k1_lim; k1++) {
                const int k = 25 * k1 + k2;
                out_pwr[k] = re[k1] * re[k1] + im[k1] * im[k1];
            }
        }
        return;
    }

    const uint32_t n = pl->n;
    const uint32_t m = pl->m;
    float *ar = pl->work_a_re;
    float *ai = pl->work_a_im;

    for (uint32_t k = 0u; k < n; k++) {
        ar[k] = x_win[k] * pl->chirp_re[k];
        ai[k] = x_win[k] * pl->chirp_im[k];
    }
    memset(ar + n, 0, (size_t)(m - n) * sizeof(float));
    memset(ai + n, 0, (size_t)(m - n) * sizeof(float));

    st_radix2_fft(ar, ai, m, false, pl->tw_re, pl->tw_im);
    for (uint32_t k = 0u; k < m; k++) {
        const float tr = ar[k] * pl->bfft_re[k] - ai[k] * pl->bfft_im[k];
        const float ti = ar[k] * pl->bfft_im[k] + ai[k] * pl->bfft_re[k];
        ar[k] = tr;
        ai[k] = ti;
    }
    st_radix2_fft(ar, ai, m, true, pl->tw_re, pl->tw_im);

    const uint32_t n_bins = n / 2u + 1u;
    for (uint32_t k = 0u; k < n_bins; k++) {
        const float rr = ar[k] * pl->chirp_re[k] - ai[k] * pl->chirp_im[k];
        const float ri = ar[k] * pl->chirp_im[k] + ai[k] * pl->chirp_re[k];
        out_pwr[k] = rr * rr + ri * ri;
    }
}

/* Tensor handle pointing into mmap/buffer */
typedef struct st_tref_s {
    const uint8_t *data;
    uint32_t       qtype;
    uint32_t       rows;
    uint32_t       k;
} st_tref_t;

typedef struct st_layer_refs_s {
    const float *sa_ln_w;
    const float *sa_ln_b;
    st_tref_t    q_w;
    const float *q_b;
    st_tref_t    k_w;
    st_tref_t    v_w;
    const float *v_b;
    st_tref_t    o_w;
    const float *o_b;
    const float *ff_ln_w;
    const float *ff_ln_b;
    st_tref_t    fc1_w;
    const float *fc1_b;
    st_tref_t    fc2_w;
    const float *fc2_b;
} st_layer_refs_t;

struct q4_smart_turn_ctx_s {
    /* Backing storage (either mmap or heap copy from open_buffer) */
    int                      fd;
    uint8_t                 *base;
    size_t                   file_size;
    bool                     is_mmap;
    q4_st_header_t           hdr;
    q4_smart_turn_geom_t     geom;
    int                      n_threads;

    /* Resolved model weights */
    st_tref_t                conv1_w;
    const float             *conv1_b;
    st_tref_t                conv2_w;
    const float             *conv2_b;
    float                   *pos_embed_f32; /* unpacked [max_source_pos, d_model] */
    st_layer_refs_t          layers[Q4_ST_MAX_LAYERS];
    const float             *enc_ln_w;
    const float             *enc_ln_b;
    st_tref_t                pool_fc1_w;
    const float             *pool_fc1_b;
    st_tref_t                pool_fc2_w;
    const float             *pool_fc2_b;
    st_tref_t                cls_fc1_w;
    const float             *cls_fc1_b;
    const float             *cls_ln_w;
    const float             *cls_ln_b;
    st_tref_t                cls_fc2_w;
    const float             *cls_fc2_b;
    st_tref_t                cls_fc3_w;
    const float             *cls_fc3_b;

    /* Cached Whisper mel frontend tables */
    st_fft_plan_t            fft_plan;
    float                   *hann_win;
    float                   *mel_fb;     /* [n_mel_bins, n_fft/2 + 1] */
    uint32_t                *mel_k_lo;
    uint32_t                *mel_k_hi;

    /* Pre-allocated reusable inference scratch arena (protected by score_mu) */
    pthread_mutex_t          score_mu;
    bool                     score_mu_init;
    float                   *pcm_pad;    /* [max_samples + n_fft] */
    float                   *fft_win;    /* [n_fft] */
    float                   *fft_pwr;    /* [n_fft/2 + 1] */
    float                   *mel_buf;    /* [n_mel_bins * max_mel_frames] */
    float                   *im2col;     /* [max_mel_frames * max(n_mels*3, d_model*3)] */
    float                   *conv_tmp;   /* [max_mel_frames * d_model] */
    float                   *h_buf;      /* [max_source_pos * d_model] */
    float                   *hn_buf;     /* [max_source_pos * d_model] */
    float                   *q_buf;      /* [max_source_pos * d_model] */
    float                   *k_buf;      /* [max_source_pos * d_model] */
    float                   *v_buf;      /* [max_source_pos * d_model] */
    float                   *attn_out;   /* [max_source_pos * d_model] */
    float                   *ff_buf;     /* [max_source_pos * ffn_dim] */
    float                   *attn_sc;    /* [max_source_pos] */
    float                   *pool_h;     /* [max_source_pos * pool_hidden] */
    float                   *pool_w;     /* [max_source_pos] */
    int8_t                  *act_q;      /* [max_mel_frames * max_k_pad] */
    float                   *act_s;      /* [max_mel_frames * max_nb64] */
    size_t                   act_q_cap;
    size_t                   act_s_cap;
    uint32_t                 max_nb64;
};

static double st_hz_to_mel_slaney(double hz) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz  = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep     = log(6.4) / 27.0;
    if (hz >= min_log_hz) return min_log_mel + log(hz / min_log_hz) / logstep;
    return hz / f_sp;
}

static double st_mel_to_hz_slaney(double mel) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz  = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep     = log(6.4) / 27.0;
    if (mel >= min_log_mel) return min_log_hz * exp(logstep * (mel - min_log_mel));
    return mel * f_sp;
}

static inline int32_t st_dot_i8(const int8_t *restrict a, const int8_t *restrict b, uint32_t k) {
    uint32_t i = 0u;
    int32_t acc = 0;
#if defined(__aarch64__)
    int32x4_t vsum0 = vdupq_n_s32(0);
    int32x4_t vsum1 = vdupq_n_s32(0);
    for (; i + 16u <= k; i += 16u) {
        const int8x16_t va = vld1q_s8(a + i);
        const int8x16_t vb = vld1q_s8(b + i);
        const int16x8_t p0 = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        const int16x8_t p1 = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        vsum0 = vpadalq_s16(vsum0, p0);
        vsum1 = vpadalq_s16(vsum1, p1);
    }
    acc = vaddvq_s32(vaddq_s32(vsum0, vsum1));
#endif
    for (; i < k; i++) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    return acc;
}

static inline float st_dot_f32(const float *restrict a, const float *restrict b, uint32_t k) {
    uint32_t i = 0u;
    float acc = 0.0f;
#if defined(__aarch64__)
    float32x4_t v0 = vdupq_n_f32(0.0f);
    float32x4_t v1 = vdupq_n_f32(0.0f);
    for (; i + 8u <= k; i += 8u) {
        v0 = vfmaq_f32(v0, vld1q_f32(a + i),      vld1q_f32(b + i));
        v1 = vfmaq_f32(v1, vld1q_f32(a + i + 4u), vld1q_f32(b + i + 4u));
    }
    acc = vaddvq_f32(vaddq_f32(v0, v1));
#endif
    for (; i < k; i++) {
        acc += a[i] * b[i];
    }
    return acc;
}

#define Q4_ST_ACT_BLK 64u

typedef struct st_gemm_task_s {
    const st_tref_t *w;
    const float     *bias;
    const float     *X;
    const int8_t    *xq;
    const float     *xs;
    float           *Y;
    uint32_t         M;
    uint32_t         N;
    uint32_t         K;
    uint32_t         k_pad;
    uint32_t         nb_act;
    uint32_t         n_start;
    uint32_t         n_end;
} st_gemm_task_t;

static void st_gemm_exec_slice(const st_gemm_task_t *t) {
    const uint32_t M      = t->M;
    const uint32_t N      = t->N;
    const uint32_t K      = t->K;
    const uint32_t nb_act = t->nb_act;

    if (t->w->qtype == Q4_ST_QT_I8_PER_ROW) {
        /* Cache-tiled N-outer (4 weight rows resident in L1/L2) x M-inner (4 activation rows)
         * with per-64-element block activation scaling for high numerical fidelity! */
        const size_t rstride = (size_t)(4u + ((K + 3u) & ~3u));
        uint32_t n = t->n_start;
        for (; n + 4u <= t->n_end; n += 4u) {
            const uint8_t *r0 = t->w->data + (size_t)(n + 0u) * rstride;
            const uint8_t *r1 = t->w->data + (size_t)(n + 1u) * rstride;
            const uint8_t *r2 = t->w->data + (size_t)(n + 2u) * rstride;
            const uint8_t *r3 = t->w->data + (size_t)(n + 3u) * rstride;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            memcpy(&s0, r0, 4u);
            memcpy(&s1, r1, 4u);
            memcpy(&s2, r2, 4u);
            memcpy(&s3, r3, 4u);
            const int8_t *w0 = (const int8_t *)(r0 + 4u);
            const int8_t *w1 = (const int8_t *)(r1 + 4u);
            const int8_t *w2 = (const int8_t *)(r2 + 4u);
            const int8_t *w3 = (const int8_t *)(r3 + 4u);
            const float b0 = t->bias ? t->bias[n + 0u] : 0.0f;
            const float b1 = t->bias ? t->bias[n + 1u] : 0.0f;
            const float b2 = t->bias ? t->bias[n + 2u] : 0.0f;
            const float b3 = t->bias ? t->bias[n + 3u] : 0.0f;

            uint32_t m = 0u;
            for (; m + 4u <= M; m += 4u) {
                const int8_t *x0 = t->xq + (size_t)(m + 0u) * t->k_pad;
                const int8_t *x1 = t->xq + (size_t)(m + 1u) * t->k_pad;
                const int8_t *x2 = t->xq + (size_t)(m + 2u) * t->k_pad;
                const int8_t *x3 = t->xq + (size_t)(m + 3u) * t->k_pad;
                const float  *as0 = t->xs + (size_t)(m + 0u) * nb_act;
                const float  *as1 = t->xs + (size_t)(m + 1u) * nb_act;
                const float  *as2 = t->xs + (size_t)(m + 2u) * nb_act;
                const float  *as3 = t->xs + (size_t)(m + 3u) * nb_act;

                float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
                float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
                float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
                float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

                for (uint32_t b = 0u; b < nb_act; b++) {
                    const uint32_t off = b * Q4_ST_ACT_BLK;
                    const uint32_t len = (off + Q4_ST_ACT_BLK <= K) ? Q4_ST_ACT_BLK : (K - off);
                    const float sc0 = as0[b], sc1 = as1[b], sc2 = as2[b], sc3 = as3[b];
                    const int8_t *wb0 = w0 + off, *wb1 = w1 + off, *wb2 = w2 + off, *wb3 = w3 + off;
                    const int8_t *xb0 = x0 + off, *xb1 = x1 + off, *xb2 = x2 + off, *xb3 = x3 + off;

                    a00 += (float)st_dot_i8(xb0, wb0, len) * sc0;
                    a01 += (float)st_dot_i8(xb0, wb1, len) * sc0;
                    a02 += (float)st_dot_i8(xb0, wb2, len) * sc0;
                    a03 += (float)st_dot_i8(xb0, wb3, len) * sc0;

                    a10 += (float)st_dot_i8(xb1, wb0, len) * sc1;
                    a11 += (float)st_dot_i8(xb1, wb1, len) * sc1;
                    a12 += (float)st_dot_i8(xb1, wb2, len) * sc1;
                    a13 += (float)st_dot_i8(xb1, wb3, len) * sc1;

                    a20 += (float)st_dot_i8(xb2, wb0, len) * sc2;
                    a21 += (float)st_dot_i8(xb2, wb1, len) * sc2;
                    a22 += (float)st_dot_i8(xb2, wb2, len) * sc2;
                    a23 += (float)st_dot_i8(xb2, wb3, len) * sc2;

                    a30 += (float)st_dot_i8(xb3, wb0, len) * sc3;
                    a31 += (float)st_dot_i8(xb3, wb1, len) * sc3;
                    a32 += (float)st_dot_i8(xb3, wb2, len) * sc3;
                    a33 += (float)st_dot_i8(xb3, wb3, len) * sc3;
                }

                float *y0 = t->Y + (size_t)(m + 0u) * N + n;
                float *y1 = t->Y + (size_t)(m + 1u) * N + n;
                float *y2 = t->Y + (size_t)(m + 2u) * N + n;
                float *y3 = t->Y + (size_t)(m + 3u) * N + n;
                y0[0] = a00 * s0 + b0; y0[1] = a01 * s1 + b1; y0[2] = a02 * s2 + b2; y0[3] = a03 * s3 + b3;
                y1[0] = a10 * s0 + b0; y1[1] = a11 * s1 + b1; y1[2] = a12 * s2 + b2; y1[3] = a13 * s3 + b3;
                y2[0] = a20 * s0 + b0; y2[1] = a21 * s1 + b1; y2[2] = a22 * s2 + b2; y2[3] = a23 * s3 + b3;
                y3[0] = a30 * s0 + b0; y3[1] = a31 * s1 + b1; y3[2] = a32 * s2 + b2; y3[3] = a33 * s3 + b3;
            }
            for (; m < M; m++) {
                const int8_t *xm = t->xq + (size_t)m * t->k_pad;
                const float  *as = t->xs + (size_t)m * nb_act;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (uint32_t b = 0u; b < nb_act; b++) {
                    const uint32_t off = b * Q4_ST_ACT_BLK;
                    const uint32_t len = (off + Q4_ST_ACT_BLK <= K) ? Q4_ST_ACT_BLK : (K - off);
                    const float sc = as[b];
                    a0 += (float)st_dot_i8(xm + off, w0 + off, len) * sc;
                    a1 += (float)st_dot_i8(xm + off, w1 + off, len) * sc;
                    a2 += (float)st_dot_i8(xm + off, w2 + off, len) * sc;
                    a3 += (float)st_dot_i8(xm + off, w3 + off, len) * sc;
                }
                float *ym = t->Y + (size_t)m * N + n;
                ym[0] = a0 * s0 + b0; ym[1] = a1 * s1 + b1; ym[2] = a2 * s2 + b2; ym[3] = a3 * s3 + b3;
            }
        }
        for (; n < t->n_end; n++) {
            const uint8_t *rn = t->w->data + (size_t)n * rstride;
            float sn = 0.0f;
            memcpy(&sn, rn, 4u);
            const int8_t *wn = (const int8_t *)(rn + 4u);
            const float bn = t->bias ? t->bias[n] : 0.0f;
            for (uint32_t m = 0u; m < M; m++) {
                const int8_t *xm = t->xq + (size_t)m * t->k_pad;
                const float  *as = t->xs + (size_t)m * nb_act;
                float acc = 0.0f;
                for (uint32_t b = 0u; b < nb_act; b++) {
                    const uint32_t off = b * Q4_ST_ACT_BLK;
                    const uint32_t len = (off + Q4_ST_ACT_BLK <= K) ? Q4_ST_ACT_BLK : (K - off);
                    acc += (float)st_dot_i8(xm + off, wn + off, len) * as[b];
                }
                t->Y[(size_t)m * N + n] = acc * sn + bn;
            }
        }
        return;
    }

    if (t->w->qtype == Q4_ST_QT_Q8_0_G32) {
        const uint32_t nb = (K + 31u) >> 5;
        const size_t rstride = (size_t)nb * Q4_ST_Q8_BLOCK_BYTES;
        for (uint32_t n = t->n_start; n < t->n_end; n++) {
            const uint8_t *rn = t->w->data + (size_t)n * rstride;
            const float bn = t->bias ? t->bias[n] : 0.0f;
            for (uint32_t m = 0u; m < M; m++) {
                const float *xm = t->X + (size_t)m * K;
                float sum = bn;
                for (uint32_t b = 0u; b < nb; b++) {
                    const uint8_t *blk = rn + (size_t)b * Q4_ST_Q8_BLOCK_BYTES;
                    uint16_t dh = 0u;
                    memcpy(&dh, blk, 2u);
                    const float d = duplex_fp16_to_f32(dh);
                    const int8_t *qs = (const int8_t *)(blk + 2u);
                    const uint32_t base = b * 32u;
                    const uint32_t lim  = (base + 32u <= K) ? 32u : (K - base);
                    float bacc = 0.0f;
                    for (uint32_t j = 0u; j < lim; j++) bacc += xm[base + j] * (float)qs[j];
                    sum += d * bacc;
                }
                t->Y[(size_t)m * N + n] = sum;
            }
        }
        return;
    }

    if (t->w->qtype == Q4_ST_QT_F16) {
        for (uint32_t n = t->n_start; n < t->n_end; n++) {
            const uint8_t *rn = t->w->data + (size_t)n * (size_t)K * 2u;
            const float bn = t->bias ? t->bias[n] : 0.0f;
            for (uint32_t m = 0u; m < M; m++) {
                const float *xm = t->X + (size_t)m * K;
                float sum = bn;
                for (uint32_t k = 0u; k < K; k++) {
                    uint16_t h = 0u;
                    memcpy(&h, rn + (size_t)k * 2u, 2u);
                    sum += xm[k] * duplex_fp16_to_f32(h);
                }
                t->Y[(size_t)m * N + n] = sum;
            }
        }
        return;
    }

    /* F32 */
    for (uint32_t n = t->n_start; n < t->n_end; n++) {
        const float *wn = (const float *)(t->w->data + (size_t)n * (size_t)K * sizeof(float));
        const float bn = t->bias ? t->bias[n] : 0.0f;
        for (uint32_t m = 0u; m < M; m++) {
            const float *xm = t->X + (size_t)m * K;
            t->Y[(size_t)m * N + n] = st_dot_f32(xm, wn, K) + bn;
        }
    }
}

static void *st_gemm_worker(void *arg) {
    st_gemm_exec_slice((const st_gemm_task_t *)arg);
    return NULL;
}

static void st_linear(q4_smart_turn_ctx_t *ctx,
                      const st_tref_t *w,
                      const float *bias_opt,
                      const float *X,
                      float *Y,
                      uint32_t M) {
    const uint32_t N      = w->rows;
    const uint32_t K      = w->k;
    const uint32_t nb_act = (K + Q4_ST_ACT_BLK - 1u) / Q4_ST_ACT_BLK;
    const uint32_t k_pad  = nb_act * Q4_ST_ACT_BLK;

    /* Per-64-element block dynamic activation quantization for I8_PER_ROW weights */
    if (w->qtype == Q4_ST_QT_I8_PER_ROW) {
        const size_t req_q = (size_t)M * (size_t)k_pad;
        const size_t req_s = (size_t)M * (size_t)nb_act;
        if (req_q > ctx->act_q_cap || req_s > ctx->act_s_cap) {
            memset(Y, 0, (size_t)M * (size_t)N * sizeof(float));
            return;
        }
        for (uint32_t m = 0u; m < M; m++) {
            const float *xm = X + (size_t)m * K;
            int8_t      *qm = ctx->act_q + (size_t)m * k_pad;
            float       *sm = ctx->act_s + (size_t)m * nb_act;
            for (uint32_t b = 0u; b < nb_act; b++) {
                const uint32_t off = b * Q4_ST_ACT_BLK;
                const uint32_t len = (off + Q4_ST_ACT_BLK <= K) ? Q4_ST_ACT_BLK : (K - off);
                float amax = 0.0f;
                for (uint32_t j = 0u; j < len; j++) {
                    const float av = fabsf(xm[off + j]);
                    if (av > amax) amax = av;
                }
                const float sc    = amax / 127.0f;
                const float inv_s = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
                sm[b] = sc;
                for (uint32_t j = 0u; j < len; j++) {
                    int q = (int)lrintf(xm[off + j] * inv_s);
                    if (q < -127) q = -127;
                    else if (q > 127) q = 127;
                    qm[off + j] = (int8_t)q;
                }
                if (len < Q4_ST_ACT_BLK) {
                    memset(qm + off + len, 0, (size_t)(Q4_ST_ACT_BLK - len));
                }
            }
        }
    }

    int nt = ctx->n_threads;
    if (nt > 8) nt = 8;
    if (nt < 1 || N < 16u || (uint64_t)M * (uint64_t)N * (uint64_t)K < 524288ULL) {
        nt = 1;
    }

    st_gemm_task_t tasks[8];
    pthread_t      tids[8];
    if (nt == 1) {
        tasks[0].w       = w;
        tasks[0].bias    = bias_opt;
        tasks[0].X       = X;
        tasks[0].xq      = ctx->act_q;
        tasks[0].xs      = ctx->act_s;
        tasks[0].Y       = Y;
        tasks[0].M       = M;
        tasks[0].N       = N;
        tasks[0].K       = K;
        tasks[0].k_pad   = k_pad;
        tasks[0].nb_act  = nb_act;
        tasks[0].n_start = 0u;
        tasks[0].n_end   = N;
        st_gemm_exec_slice(&tasks[0]);
        return;
    }

    uint32_t chunk = (N + (uint32_t)nt - 1u) / (uint32_t)nt;
    chunk = (chunk + 3u) & ~3u;
    bool created[8] = { false };
    for (int t = 0; t < nt; t++) {
        const uint32_t ns = (uint32_t)t * chunk;
        uint32_t ne = ns + chunk;
        if (ns >= N) break;
        if (ne > N) ne = N;
        tasks[t].w       = w;
        tasks[t].bias    = bias_opt;
        tasks[t].X       = X;
        tasks[t].xq      = ctx->act_q;
        tasks[t].xs      = ctx->act_s;
        tasks[t].Y       = Y;
        tasks[t].M       = M;
        tasks[t].N       = N;
        tasks[t].K       = K;
        tasks[t].k_pad   = k_pad;
        tasks[t].nb_act  = nb_act;
        tasks[t].n_start = ns;
        tasks[t].n_end   = ne;
        if (t > 0) {
            if (pthread_create(&tids[t], NULL, st_gemm_worker, &tasks[t]) == 0) {
                created[t] = true;
            } else {
                st_gemm_exec_slice(&tasks[t]);
            }
        }
    }
    st_gemm_exec_slice(&tasks[0]);
    for (int t = 1; t < nt; t++) {
        if (created[t]) {
            (void)pthread_join(tids[t], NULL);
        }
    }
}

typedef struct st_attn_head_task_s {
    const float *q_buf;
    const float *k_buf;
    const float *v_buf;
    float       *attn_out;
    uint32_t     T;
    uint32_t     D;
    uint32_t     HD;
    uint32_t     h_start;
    uint32_t     h_end;
    float        inv_sqrt_hd;
} st_attn_head_task_t;

static void st_attn_exec_heads(const st_attn_head_task_t *at) {
    const uint32_t T  = at->T;
    const uint32_t D  = at->D;
    const uint32_t HD = at->HD;
    float scores[Q4_ST_MAX_SOURCE_POS];

    for (uint32_t h = at->h_start; h < at->h_end; h++) {
        const size_t h_off = (size_t)h * HD;
        for (uint32_t tq = 0u; tq < T; tq++) {
            const float *restrict qvec = at->q_buf + (size_t)tq * D + h_off;
            float mx = -1e30f;
            for (uint32_t tk = 0u; tk < T; tk++) {
                const float *restrict kvec = at->k_buf + (size_t)tk * D + h_off;
                const float s = st_dot_f32(qvec, kvec, HD) * at->inv_sqrt_hd;
                scores[tk] = s;
                if (s > mx) mx = s;
            }
            float denom = 0.0f;
            for (uint32_t tk = 0u; tk < T; tk++) {
                const float e = expf(scores[tk] - mx);
                scores[tk] = e;
                denom += e;
            }
            const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            float *restrict ovec = at->attn_out + (size_t)tq * D + h_off;
            memset(ovec, 0, (size_t)HD * sizeof(float));
            for (uint32_t tk = 0u; tk < T; tk++) {
                const float p = scores[tk] * inv_d;
                const float *restrict vvec = at->v_buf + (size_t)tk * D + h_off;
                for (uint32_t d = 0u; d < HD; d++) ovec[d] += p * vvec[d];
            }
        }
    }
}

static void *st_attn_worker(void *arg) {
    st_attn_exec_heads((const st_attn_head_task_t *)arg);
    return NULL;
}

static void st_layernorm(const float *x, const float *w, const float *b,
                         float *y, uint32_t rows, uint32_t dim, float eps) {
    for (uint32_t r = 0u; r < rows; r++) {
        const float *xr = x + (size_t)r * dim;
        float       *yr = y + (size_t)r * dim;
        double mean = 0.0;
        for (uint32_t j = 0u; j < dim; j++) mean += (double)xr[j];
        mean /= (double)dim;
        double var = 0.0;
        for (uint32_t j = 0u; j < dim; j++) {
            const double d = (double)xr[j] - mean;
            var += d * d;
        }
        var /= (double)dim;
        const float inv_std = (float)(1.0 / sqrt(var + (double)eps));
        for (uint32_t j = 0u; j < dim; j++) {
            yr[j] = ((xr[j] - (float)mean) * inv_std) * w[j] + b[j];
        }
    }
}

static void st_gelu_exact_inplace(float *x, size_t n) {
    const float inv_sqrt2 = 0.7071067811865475244f;
    for (size_t i = 0u; i < n; i++) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * inv_sqrt2));
    }
}

static const q4_st_tensor_entry_t *st_find_entry(const q4_st_tensor_entry_t *tbl,
                                                 uint32_t n_tensors,
                                                 const char *name) {
    for (uint32_t i = 0u; i < n_tensors; i++) {
        if (strcmp(tbl[i].name, name) == 0) return &tbl[i];
    }
    return NULL;
}

static bool st_bind_f32_1d(const q4_smart_turn_ctx_t *ctx,
                           const q4_st_tensor_entry_t *tbl,
                           uint32_t n_tensors,
                           const char *name,
                           uint32_t expected_len,
                           const float **out_ptr) {
    const q4_st_tensor_entry_t *te = st_find_entry(tbl, n_tensors, name);
    if (!te || te->qtype != Q4_ST_QT_F32 || te->n_dims != 1u || te->dims[0] != expected_len) {
        return false;
    }
    const float *fp = (const float *)(ctx->base + te->data_off);
    for (uint32_t i = 0u; i < expected_len; i++) {
        if (!isfinite(fp[i])) return false;
    }
    *out_ptr = fp;
    return true;
}

static bool st_bind_weight(const q4_smart_turn_ctx_t *ctx,
                           const q4_st_tensor_entry_t *tbl,
                           uint32_t n_tensors,
                           const char *name,
                           uint32_t exp_rows,
                           uint32_t exp_k,
                           uint32_t exp_ndims,
                           st_tref_t *out_ref) {
    const q4_st_tensor_entry_t *te = st_find_entry(tbl, n_tensors, name);
    if (!te || te->n_dims != exp_ndims || te->dims[0] != exp_rows) return false;
    size_t k_prod = 1u;
    for (uint32_t d = 1u; d < te->n_dims; d++) {
        if (!duplex_mul_size(k_prod, (size_t)te->dims[d], &k_prod)) return false;
    }
    if (k_prod != (size_t)exp_k) return false;

    const uint8_t *ptr = ctx->base + te->data_off;
    /* Validate finiteness of scales / FP16 / FP32 weights on load (fail-closed) */
    if (te->qtype == Q4_ST_QT_I8_PER_ROW) {
        const size_t stride = (size_t)(4u + ((exp_k + 3u) & ~3u));
        for (uint32_t r = 0u; r < exp_rows; r++) {
            float sc = 0.0f;
            memcpy(&sc, ptr + (size_t)r * stride, 4u);
            if (!isfinite(sc)) return false;
        }
    } else if (te->qtype == Q4_ST_QT_Q8_0_G32) {
        const uint32_t nb = (exp_k + 31u) >> 5;
        const size_t rstride = (size_t)nb * Q4_ST_Q8_BLOCK_BYTES;
        for (uint32_t r = 0u; r < exp_rows; r++) {
            for (uint32_t b = 0u; b < nb; b++) {
                uint16_t dh = 0u;
                memcpy(&dh, ptr + (size_t)r * rstride + (size_t)b * Q4_ST_Q8_BLOCK_BYTES, 2u);
                if (!isfinite(duplex_fp16_to_f32(dh))) return false;
            }
        }
    } else if (te->qtype == Q4_ST_QT_F16) {
        const size_t tot = (size_t)exp_rows * (size_t)exp_k;
        for (size_t i = 0u; i < tot; i++) {
            uint16_t h = 0u;
            memcpy(&h, ptr + i * 2u, 2u);
            if (!isfinite(duplex_fp16_to_f32(h))) return false;
        }
    } else if (te->qtype == Q4_ST_QT_F32) {
        const float *fp = (const float *)ptr;
        const size_t tot = (size_t)exp_rows * (size_t)exp_k;
        for (size_t i = 0u; i < tot; i++) {
            if (!isfinite(fp[i])) return false;
        }
    }
    out_ref->data  = ptr;
    out_ref->qtype = te->qtype;
    out_ref->rows  = exp_rows;
    out_ref->k     = exp_k;
    return true;
}

static int st_ctx_init_from_memory(uint8_t *base,
                                   size_t file_size,
                                   int fd,
                                   bool is_mmap,
                                   bool verify_sha256,
                                   int n_threads,
                                   q4_smart_turn_ctx_t **out_ctx,
                                   char *err_buf,
                                   size_t err_cap) {
    if (!base || !out_ctx) {
        duplex_set_err(err_buf, err_cap, "invalid arguments");
        return Q4_DUPLEX_ERR_ARG;
    }
    *out_ctx = NULL;

    q4_st_header_t hdr;
    if (file_size < sizeof(hdr)) {
        duplex_set_err(err_buf, err_cap, "Q4ST buffer smaller than 128 B header");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    memcpy(&hdr, base, sizeof(hdr));
    int rc = q4_smart_turn_validate_header(&hdr, (uint64_t)file_size, err_buf, err_cap);
    if (rc != Q4_DUPLEX_OK) return rc;

    if (verify_sha256) {
        if ((hdr.flags & Q4_ST_FLAG_HAS_SHA256) == 0u) {
            duplex_set_err(err_buf, err_cap, "Q4ST missing mandatory SHA-256 flag");
            return Q4_DUPLEX_ERR_SHA256;
        }
        uint8_t digest[32];
        st_sha256(base + Q4_ST_HEADER_BYTES, file_size - Q4_ST_HEADER_BYTES, digest);
        if (memcmp(digest, hdr.sha256, 32u) != 0) {
            duplex_set_err(err_buf, err_cap, "Q4ST SHA-256 integrity mismatch");
            return Q4_DUPLEX_ERR_SHA256;
        }
    }

    /* Validate non-overlapping meta_json / tensor_table / payload layout and reject duplicates */
    const uint64_t tbl_bytes = (uint64_t)hdr.n_tensors * (uint64_t)Q4_ST_TENSOR_ENTRY_SIZE;
    const uint64_t tbl_end   = hdr.tensor_table_off + tbl_bytes;
    if (hdr.meta_json_off + hdr.meta_json_len > hdr.tensor_table_off) {
        duplex_set_err(err_buf, err_cap, "meta_json overlaps tensor_table");
        return Q4_DUPLEX_ERR_FORMAT;
    }

    q4_st_tensor_entry_t *tbl = (q4_st_tensor_entry_t *)malloc((size_t)hdr.n_tensors * sizeof(*tbl));
    if (!tbl) {
        duplex_set_err(err_buf, err_cap, "OOM allocating tensor table");
        return Q4_DUPLEX_ERR_OOM;
    }
    memcpy(tbl, base + hdr.tensor_table_off, (size_t)hdr.n_tensors * sizeof(*tbl));
    for (uint32_t i = 0u; i < hdr.n_tensors; i++) {
        rc = q4_smart_turn_validate_tensor(&tbl[i], (uint64_t)file_size, err_buf, err_cap);
        if (rc != Q4_DUPLEX_OK) {
            free(tbl);
            return rc;
        }
        if (tbl[i].data_off < tbl_end) {
            free(tbl);
            duplex_set_err(err_buf, err_cap, "tensor payload overlaps header/table");
            return Q4_DUPLEX_ERR_FORMAT;
        }
        const uint64_t a0 = tbl[i].data_off;
        const uint64_t a1 = a0 + tbl[i].byte_size;
        for (uint32_t j = 0u; j < i; j++) {
            if (strcmp(tbl[i].name, tbl[j].name) == 0) {
                free(tbl);
                duplex_set_err(err_buf, err_cap, "duplicate tensor name in Q4ST");
                return Q4_DUPLEX_ERR_FORMAT;
            }
            const uint64_t b0 = tbl[j].data_off;
            const uint64_t b1 = b0 + tbl[j].byte_size;
            if (a0 < b1 && b0 < a1) {
                free(tbl);
                duplex_set_err(err_buf, err_cap, "overlapping tensor payload spans in Q4ST");
                return Q4_DUPLEX_ERR_FORMAT;
            }
        }
    }

    /* Copy NUL-terminated metadata JSON */
    char *meta = (char *)malloc((size_t)hdr.meta_json_len + 1u);
    if (!meta) {
        free(tbl);
        duplex_set_err(err_buf, err_cap, "OOM allocating meta_json");
        return Q4_DUPLEX_ERR_OOM;
    }
    memcpy(meta, base + hdr.meta_json_off, (size_t)hdr.meta_json_len);
    meta[hdr.meta_json_len] = '\0';

    q4_smart_turn_geom_t g;
    memset(&g, 0, sizeof(g));
    g.sample_rate    = hdr.sample_rate;
    g.n_mel_bins     = hdr.n_mel_bins;
    g.n_fft          = hdr.n_fft;
    g.hop_length     = hdr.hop_length;
    g.max_audio_sec  = hdr.max_audio_sec;
    g.max_mel_frames = (uint32_t)(((uint64_t)hdr.max_audio_sec * (uint64_t)hdr.sample_rate) / (uint64_t)hdr.hop_length);
    g.max_source_pos = g.max_mel_frames / 2u;
    g.layer_norm_eps = 1e-5f;
    g.do_normalize   = ((hdr.flags & Q4_ST_FLAG_DO_NORMALIZE) != 0u);

    uint32_t tmp_pos = 0u;
    if (st_meta_get_u32(meta, "max_source_pos", &tmp_pos) && tmp_pos > 0u) g.max_source_pos = tmp_pos;
    if (!st_meta_get_u32(meta, "n_layers", &g.n_layers) ||
        !st_meta_get_u32(meta, "d_model", &g.d_model) ||
        !st_meta_get_u32(meta, "n_heads", &g.n_heads) ||
        !st_meta_get_u32(meta, "ffn_dim", &g.ffn_dim) ||
        !st_meta_get_u32(meta, "pool_hidden", &g.pool_hidden) ||
        !st_meta_get_u32(meta, "cls_h1", &g.cls_h1) ||
        !st_meta_get_u32(meta, "cls_h2", &g.cls_h2)) {
        free(meta);
        free(tbl);
        duplex_set_err(err_buf, err_cap, "missing required Smart Turn v3 geometry keys in meta_json");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    (void)st_meta_get_f32(meta, "layer_norm_eps", &g.layer_norm_eps);
    free(meta);

    if (g.n_layers == 0u || g.n_layers > Q4_ST_MAX_LAYERS ||
        g.d_model < 8u || g.d_model > Q4_ST_MAX_D_MODEL ||
        g.n_heads == 0u || g.n_heads > Q4_ST_MAX_HEADS || (g.d_model % g.n_heads) != 0u ||
        g.ffn_dim < 8u || g.ffn_dim > Q4_ST_MAX_FFN ||
        g.max_mel_frames < 4u || g.max_source_pos < 2u || g.max_source_pos > Q4_ST_MAX_SOURCE_POS ||
        g.max_source_pos != g.max_mel_frames / 2u ||
        g.pool_hidden < 4u || g.pool_hidden > Q4_ST_MAX_HEAD_HIDDEN ||
        g.cls_h1 < 4u || g.cls_h1 > Q4_ST_MAX_HEAD_HIDDEN ||
        g.cls_h2 < 4u || g.cls_h2 > Q4_ST_MAX_HEAD_HIDDEN ||
        !(g.layer_norm_eps > 0.0f && g.layer_norm_eps < 0.1f)) {
        free(tbl);
        duplex_set_err(err_buf, err_cap, "Smart Turn v3 geometry outside safe bounds");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    g.head_dim = g.d_model / g.n_heads;

    q4_smart_turn_ctx_t *ctx = (q4_smart_turn_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        free(tbl);
        duplex_set_err(err_buf, err_cap, "OOM allocating q4_smart_turn_ctx_t");
        return Q4_DUPLEX_ERR_OOM;
    }
    ctx->fd        = fd;
    ctx->base      = base;
    ctx->file_size = file_size;
    ctx->is_mmap   = is_mmap;
    ctx->hdr       = hdr;
    ctx->geom      = g;
    ctx->n_threads = (n_threads > 0) ? n_threads : 1;

    if (pthread_mutex_init(&ctx->score_mu, NULL) != 0) {
        free(tbl);
        free(ctx);
        duplex_set_err(err_buf, err_cap, "pthread_mutex_init failed");
        return Q4_DUPLEX_ERR_INTERNAL;
    }
    ctx->score_mu_init = true;

    /* Bind all required model tensors */
    bool ok = true;
    ok = ok && st_bind_weight(ctx, tbl, hdr.n_tensors, "enc.conv1.w", g.d_model, g.n_mel_bins * 3u, 3u, &ctx->conv1_w);
    ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, "enc.conv1.b", g.d_model, &ctx->conv1_b);
    ok = ok && st_bind_weight(ctx, tbl, hdr.n_tensors, "enc.conv2.w", g.d_model, g.d_model * 3u, 3u, &ctx->conv2_w);
    ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, "enc.conv2.b", g.d_model, &ctx->conv2_b);

    /* Unpack pos_embed (F16 or F32) */
    const q4_st_tensor_entry_t *pos_te = st_find_entry(tbl, hdr.n_tensors, "enc.pos_embed");
    if (!pos_te || pos_te->n_dims != 2u ||
        pos_te->dims[0] != g.max_source_pos || pos_te->dims[1] != g.d_model ||
        (pos_te->qtype != Q4_ST_QT_F16 && pos_te->qtype != Q4_ST_QT_F32)) {
        ok = false;
    } else {
        const size_t n_pos = (size_t)g.max_source_pos * (size_t)g.d_model;
        ctx->pos_embed_f32 = (float *)malloc(n_pos * sizeof(float));
        if (!ctx->pos_embed_f32) {
            free(tbl);
            /* detach ownership before failing so caller frees base */
            ctx->base = NULL; ctx->fd = -1; ctx->is_mmap = false;
            q4_smart_turn_close(ctx);
            duplex_set_err(err_buf, err_cap, "OOM unpacking pos_embed");
            return Q4_DUPLEX_ERR_OOM;
        }
        if (pos_te->qtype == Q4_ST_QT_F32) {
            memcpy(ctx->pos_embed_f32, base + pos_te->data_off, n_pos * sizeof(float));
        } else {
            const uint8_t *p16 = base + pos_te->data_off;
            for (size_t i = 0u; i < n_pos; i++) {
                uint16_t h = 0u;
                memcpy(&h, p16 + i * 2u, 2u);
                ctx->pos_embed_f32[i] = duplex_fp16_to_f32(h);
            }
        }
        for (size_t i = 0u; i < n_pos; i++) {
            if (!isfinite(ctx->pos_embed_f32[i])) {
                ok = false;
                break;
            }
        }
    }

    for (uint32_t l = 0u; l < g.n_layers && ok; l++) {
        char nm[64];
        st_layer_refs_t *lr = &ctx->layers[l];
        snprintf(nm, sizeof(nm), "enc.L%u.sa_ln.w", l); ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, nm, g.d_model, &lr->sa_ln_w);
        snprintf(nm, sizeof(nm), "enc.L%u.sa_ln.b", l); ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, nm, g.d_model, &lr->sa_ln_b);
        snprintf(nm, sizeof(nm), "enc.L%u.q.w", l);     ok = ok && st_bind_weight(ctx, tbl, hdr.n_tensors, nm, g.d_model, g.d_model, 2u, &lr->q_w);
        snprintf(nm, sizeof(nm), "enc.L%u.q.b", l);     ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, nm, g.d_model, &lr->q_b);
        snprintf(nm, sizeof(nm), "enc.L%u.k.w", l);     ok = ok && st_bind_weight(ctx, tbl, hdr.n_tensors, nm, g.d_model, g.d_model, 2u, &lr->k_w);
        snprintf(nm, sizeof(nm), "enc.L%u.v.w", l);     ok = ok && st_bind_weight(ctx, tbl, hdr.n_tensors, nm, g.d_model, g.d_model, 2u, &lr->v_w);
        snprintf(nm, sizeof(nm), "enc.L%u.v.b", l);     ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, nm, g.d_model, &lr->v_b);
        snprintf(nm, sizeof(nm), "enc.L%u.o.w", l);     ok = ok && st_bind_weight(ctx, tbl, hdr.n_tensors, nm, g.d_model, g.d_model, 2u, &lr->o_w);
        snprintf(nm, sizeof(nm), "enc.L%u.o.b", l);     ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, nm, g.d_model, &lr->o_b);
        snprintf(nm, sizeof(nm), "enc.L%u.ff_ln.w", l); ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, nm, g.d_model, &lr->ff_ln_w);
        snprintf(nm, sizeof(nm), "enc.L%u.ff_ln.b", l); ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, nm, g.d_model, &lr->ff_ln_b);
        snprintf(nm, sizeof(nm), "enc.L%u.fc1.w", l);   ok = ok && st_bind_weight(ctx, tbl, hdr.n_tensors, nm, g.ffn_dim, g.d_model, 2u, &lr->fc1_w);
        snprintf(nm, sizeof(nm), "enc.L%u.fc1.b", l);   ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, nm, g.ffn_dim, &lr->fc1_b);
        snprintf(nm, sizeof(nm), "enc.L%u.fc2.w", l);   ok = ok && st_bind_weight(ctx, tbl, hdr.n_tensors, nm, g.d_model, g.ffn_dim, 2u, &lr->fc2_w);
        snprintf(nm, sizeof(nm), "enc.L%u.fc2.b", l);   ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, nm, g.d_model, &lr->fc2_b);
    }

    ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, "enc.ln.w", g.d_model, &ctx->enc_ln_w);
    ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, "enc.ln.b", g.d_model, &ctx->enc_ln_b);
    ok = ok && st_bind_weight(ctx, tbl, hdr.n_tensors, "pool.fc1.w", g.pool_hidden, g.d_model, 2u, &ctx->pool_fc1_w);
    ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, "pool.fc1.b", g.pool_hidden, &ctx->pool_fc1_b);
    ok = ok && st_bind_weight(ctx, tbl, hdr.n_tensors, "pool.fc2.w", 1u, g.pool_hidden, 2u, &ctx->pool_fc2_w);
    ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, "pool.fc2.b", 1u, &ctx->pool_fc2_b);
    ok = ok && st_bind_weight(ctx, tbl, hdr.n_tensors, "cls.fc1.w", g.cls_h1, g.d_model, 2u, &ctx->cls_fc1_w);
    ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, "cls.fc1.b", g.cls_h1, &ctx->cls_fc1_b);
    ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, "cls.ln.w", g.cls_h1, &ctx->cls_ln_w);
    ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, "cls.ln.b", g.cls_h1, &ctx->cls_ln_b);
    ok = ok && st_bind_weight(ctx, tbl, hdr.n_tensors, "cls.fc2.w", g.cls_h2, g.cls_h1, 2u, &ctx->cls_fc2_w);
    ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, "cls.fc2.b", g.cls_h2, &ctx->cls_fc2_b);
    ok = ok && st_bind_weight(ctx, tbl, hdr.n_tensors, "cls.fc3.w", 1u, g.cls_h2, 2u, &ctx->cls_fc3_w);
    ok = ok && st_bind_f32_1d(ctx, tbl, hdr.n_tensors, "cls.fc3.b", 1u, &ctx->cls_fc3_b);
    free(tbl);

    if (!ok) {
        ctx->base = NULL; ctx->fd = -1; ctx->is_mmap = false;
        q4_smart_turn_close(ctx);
        duplex_set_err(err_buf, err_cap, "missing or mismatched Smart Turn v3 tensor shapes");
        return Q4_DUPLEX_ERR_FORMAT;
    }

    /* Precompute Whisper STFT FFT plan, periodic Hann window & Slaney Mel filterbank */
    rc = st_fft_plan_init(&ctx->fft_plan, g.n_fft);
    if (rc != Q4_DUPLEX_OK) {
        ctx->base = NULL; ctx->fd = -1; ctx->is_mmap = false;
        q4_smart_turn_close(ctx);
        duplex_set_err(err_buf, err_cap, "OOM initializing Whisper FFT plan");
        return rc;
    }

    const uint32_t n_bins = g.n_fft / 2u + 1u;
    ctx->hann_win = (float *)malloc((size_t)g.n_fft * sizeof(float));
    ctx->mel_fb   = (float *)calloc((size_t)g.n_mel_bins * n_bins, sizeof(float));
    ctx->mel_k_lo = (uint32_t *)calloc(g.n_mel_bins, sizeof(uint32_t));
    ctx->mel_k_hi = (uint32_t *)calloc(g.n_mel_bins, sizeof(uint32_t));
    double *pts   = (double *)calloc((size_t)g.n_mel_bins + 2u, sizeof(double));
    if (!ctx->hann_win || !ctx->mel_fb || !ctx->mel_k_lo || !ctx->mel_k_hi || !pts) {
        free(pts);
        ctx->base = NULL; ctx->fd = -1; ctx->is_mmap = false;
        q4_smart_turn_close(ctx);
        duplex_set_err(err_buf, err_cap, "OOM allocating Mel tables");
        return Q4_DUPLEX_ERR_OOM;
    }

    for (uint32_t i = 0u; i < g.n_fft; i++) {
        ctx->hann_win[i] = (float)(0.5 * (1.0 - cos(2.0 * M_PI * (double)i / (double)g.n_fft)));
    }
    const double mel_min = st_hz_to_mel_slaney(0.0);
    const double mel_max = st_hz_to_mel_slaney(0.5 * (double)g.sample_rate);
    for (uint32_t i = 0u; i < g.n_mel_bins + 2u; i++) {
        const double m = mel_min + (mel_max - mel_min) * (double)i / (double)(g.n_mel_bins + 1u);
        pts[i] = st_mel_to_hz_slaney(m);
    }
    for (uint32_t m = 0u; m < g.n_mel_bins; m++) {
        const double fl = pts[m], fc = pts[m + 1u], fr = pts[m + 2u];
        const double enorm = (fr > fl) ? (2.0 / (fr - fl)) : 1.0;
        float *row = ctx->mel_fb + (size_t)m * n_bins;
        for (uint32_t k = 0u; k < n_bins; k++) {
            const double fk = (double)k * (double)g.sample_rate / (double)g.n_fft;
            double w = 0.0;
            if (fk >= fl && fk <= fc && fc > fl)      w = (fk - fl) / (fc - fl);
            else if (fk > fc && fk <= fr && fr > fc)  w = (fr - fk) / (fr - fc);
            row[k] = (float)(w * enorm);
        }
        uint32_t klo = 0u, khi = n_bins;
        while (klo < n_bins && row[klo] == 0.0f) klo++;
        while (khi > klo && row[khi - 1u] == 0.0f) khi--;
        ctx->mel_k_lo[m] = klo;
        ctx->mel_k_hi[m] = khi;
    }
    free(pts);

    /* Pre-allocate reusable scratch arena (0 mallocs during score()) */
    const size_t max_samples = (size_t)g.max_audio_sec * (size_t)g.sample_rate;
    const uint32_t max_k_conv = (g.d_model * 3u > g.n_mel_bins * 3u) ? (g.d_model * 3u) : (g.n_mel_bins * 3u);
    uint32_t max_k = max_k_conv;
    if (g.ffn_dim > max_k)     max_k = g.ffn_dim;
    if (g.d_model > max_k)     max_k = g.d_model;
    if (g.pool_hidden > max_k) max_k = g.pool_hidden;
    if (g.cls_h1 > max_k)      max_k = g.cls_h1;
    if (g.cls_h2 > max_k)      max_k = g.cls_h2;
    const uint32_t max_nb64  = (max_k + Q4_ST_ACT_BLK - 1u) / Q4_ST_ACT_BLK;
    const uint32_t max_k_pad = max_nb64 * Q4_ST_ACT_BLK;
    ctx->max_nb64 = max_nb64;

    ctx->pcm_pad  = (float *)calloc(max_samples + (size_t)g.n_fft, sizeof(float));
    ctx->fft_win  = (float *)calloc((size_t)g.n_fft, sizeof(float));
    ctx->fft_pwr  = (float *)calloc((size_t)n_bins, sizeof(float));
    ctx->mel_buf  = (float *)calloc((size_t)g.n_mel_bins * (size_t)g.max_mel_frames, sizeof(float));
    ctx->im2col   = (float *)calloc((size_t)g.max_mel_frames * (size_t)max_k_conv, sizeof(float));
    ctx->conv_tmp = (float *)calloc((size_t)g.max_mel_frames * (size_t)g.d_model, sizeof(float));
    ctx->h_buf    = (float *)calloc((size_t)g.max_source_pos * (size_t)g.d_model, sizeof(float));
    ctx->hn_buf   = (float *)calloc((size_t)g.max_source_pos * (size_t)g.d_model, sizeof(float));
    ctx->q_buf    = (float *)calloc((size_t)g.max_source_pos * (size_t)g.d_model, sizeof(float));
    ctx->k_buf    = (float *)calloc((size_t)g.max_source_pos * (size_t)g.d_model, sizeof(float));
    ctx->v_buf    = (float *)calloc((size_t)g.max_source_pos * (size_t)g.d_model, sizeof(float));
    ctx->attn_out = (float *)calloc((size_t)g.max_source_pos * (size_t)g.d_model, sizeof(float));
    ctx->ff_buf   = (float *)calloc((size_t)g.max_source_pos * (size_t)g.ffn_dim, sizeof(float));
    ctx->attn_sc  = (float *)calloc((size_t)g.max_source_pos, sizeof(float));
    ctx->pool_h   = (float *)calloc((size_t)g.max_source_pos * (size_t)g.pool_hidden, sizeof(float));
    ctx->pool_w   = (float *)calloc((size_t)g.max_source_pos, sizeof(float));
    ctx->act_q_cap = (size_t)g.max_mel_frames * (size_t)max_k_pad;
    ctx->act_s_cap = (size_t)g.max_mel_frames * (size_t)max_nb64;
    ctx->act_q    = (int8_t *)calloc(ctx->act_q_cap, sizeof(int8_t));
    ctx->act_s    = (float *)calloc(ctx->act_s_cap, sizeof(float));

    if (!ctx->pcm_pad || !ctx->fft_win || !ctx->fft_pwr || !ctx->mel_buf ||
        !ctx->im2col || !ctx->conv_tmp || !ctx->h_buf || !ctx->hn_buf ||
        !ctx->q_buf || !ctx->k_buf || !ctx->v_buf || !ctx->attn_out ||
        !ctx->ff_buf || !ctx->attn_sc || !ctx->pool_h || !ctx->pool_w ||
        !ctx->act_q || !ctx->act_s) {
        ctx->base = NULL; ctx->fd = -1; ctx->is_mmap = false;
        q4_smart_turn_close(ctx);
        duplex_set_err(err_buf, err_cap, "OOM allocating Smart Turn v3 scratch arena");
        return Q4_DUPLEX_ERR_OOM;
    }

    *out_ctx = ctx;
    return Q4_DUPLEX_OK;
}

int q4_smart_turn_open(const char *q4st_path,
                       bool verify_sha256,
                       int n_threads,
                       q4_smart_turn_ctx_t **out_ctx,
                       char *err_buf,
                       size_t err_cap) {
    if (!q4st_path || !q4st_path[0] || !out_ctx) {
        duplex_set_err(err_buf, err_cap, "q4_smart_turn_open: invalid args");
        return Q4_DUPLEX_ERR_ARG;
    }
    *out_ctx = NULL;
    int fd = open(q4st_path, O_RDONLY);
    if (fd < 0) {
        duplex_set_err(err_buf, err_cap, "failed to open Q4ST file");
        return Q4_DUPLEX_ERR_IO;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)Q4_ST_HEADER_BYTES ||
        (uint64_t)st.st_size > (uint64_t)Q4_ST_MAX_FILE_BYTES) {
        close(fd);
        duplex_set_err(err_buf, err_cap, "Q4ST file size invalid");
        return Q4_DUPLEX_ERR_FORMAT;
    }
    const size_t fsz = (size_t)st.st_size;
    void *mapped = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        duplex_set_err(err_buf, err_cap, "mmap failed on Q4ST file");
        return Q4_DUPLEX_ERR_IO;
    }
    int rc = st_ctx_init_from_memory((uint8_t *)mapped, fsz, fd, true, verify_sha256,
                                     n_threads, out_ctx, err_buf, err_cap);
    if (rc != Q4_DUPLEX_OK) {
        (void)munmap(mapped, fsz);
        close(fd);
    }
    return rc;
}

int q4_smart_turn_open_buffer(const uint8_t *buf,
                              size_t buf_len,
                              bool verify_sha256,
                              int n_threads,
                              q4_smart_turn_ctx_t **out_ctx,
                              char *err_buf,
                              size_t err_cap) {
    if (!buf || buf_len < Q4_ST_HEADER_BYTES || buf_len > Q4_ST_MAX_FILE_BYTES || !out_ctx) {
        duplex_set_err(err_buf, err_cap, "q4_smart_turn_open_buffer: invalid args or size");
        return (!out_ctx || !buf) ? Q4_DUPLEX_ERR_ARG : Q4_DUPLEX_ERR_FORMAT;
    }
    *out_ctx = NULL;
    /* Copy into 64-byte-safe heap buffer so ctx owns its lifetime safely */
    uint8_t *cp = (uint8_t *)malloc(buf_len);
    if (!cp) {
        duplex_set_err(err_buf, err_cap, "OOM copying Q4ST buffer");
        return Q4_DUPLEX_ERR_OOM;
    }
    memcpy(cp, buf, buf_len);
    int rc = st_ctx_init_from_memory(cp, buf_len, -1, false, verify_sha256,
                                     n_threads, out_ctx, err_buf, err_cap);
    if (rc != Q4_DUPLEX_OK) free(cp);
    return rc;
}

void q4_smart_turn_close(q4_smart_turn_ctx_t *ctx) {
    if (!ctx) return;
    if (ctx->score_mu_init) (void)pthread_mutex_destroy(&ctx->score_mu);
    st_fft_plan_free(&ctx->fft_plan);
    free(ctx->pos_embed_f32);
    free(ctx->hann_win);
    free(ctx->mel_fb);
    free(ctx->mel_k_lo);
    free(ctx->mel_k_hi);
    free(ctx->pcm_pad);
    free(ctx->fft_win);
    free(ctx->fft_pwr);
    free(ctx->mel_buf);
    free(ctx->im2col);
    free(ctx->conv_tmp);
    free(ctx->h_buf);
    free(ctx->hn_buf);
    free(ctx->q_buf);
    free(ctx->k_buf);
    free(ctx->v_buf);
    free(ctx->attn_out);
    free(ctx->ff_buf);
    free(ctx->attn_sc);
    free(ctx->pool_h);
    free(ctx->pool_w);
    free(ctx->act_q);
    free(ctx->act_s);
    if (ctx->base) {
        if (ctx->is_mmap) (void)munmap(ctx->base, ctx->file_size);
        else free(ctx->base);
    }
    if (ctx->fd >= 0) close(ctx->fd);
    free(ctx);
}

bool q4_smart_turn_get_geom(const q4_smart_turn_ctx_t *ctx, q4_smart_turn_geom_t *out_geom) {
    if (!ctx || !out_geom) return false;
    *out_geom = ctx->geom;
    return true;
}

static void st_compute_whisper_mel_locked(q4_smart_turn_ctx_t *ctx,
                                          const float *pcm_16k,
                                          size_t n_samples) {
    const q4_smart_turn_geom_t *g = &ctx->geom;
    const size_t max_samples = (size_t)g->max_audio_sec * (size_t)g->sample_rate;
    const size_t pad = (size_t)(g->n_fft / 2u);
    float *x = ctx->pcm_pad + pad;

    /* Exact pipecat-ai/smart-turn windowing: keep last max_samples or left-pad with zeros */
    if (n_samples >= max_samples) {
        memcpy(x, pcm_16k + (n_samples - max_samples), max_samples * sizeof(float));
    } else {
        const size_t zpad = max_samples - n_samples;
        if (zpad > 0u) memset(x, 0, zpad * sizeof(float));
        if (n_samples > 0u) memcpy(x + zpad, pcm_16k, n_samples * sizeof(float));
    }
    for (size_t i = 0u; i < max_samples; i++) {
        if (!isfinite(x[i])) x[i] = 0.0f;
    }

    if (g->do_normalize) {
        double mean = 0.0;
        for (size_t i = 0u; i < max_samples; i++) mean += (double)x[i];
        mean /= (double)max_samples;
        double var = 0.0;
        for (size_t i = 0u; i < max_samples; i++) {
            const double d = (double)x[i] - mean;
            var += d * d;
        }
        var /= (double)max_samples;
        const float inv_sd = (float)(1.0 / sqrt(var + 1e-7));
        const float fmean  = (float)mean;
        for (size_t i = 0u; i < max_samples; i++) {
            x[i] = (x[i] - fmean) * inv_sd;
        }
    }

    /* Center reflect padding matching WhisperFeatureExtractor */
    for (size_t i = 0u; i < pad; i++) {
        const size_t li = (pad - i < max_samples) ? (pad - i) : (max_samples - 1u);
        const size_t ri = (max_samples > 1u + i) ? (max_samples - 2u - i) : 0u;
        ctx->pcm_pad[i] = x[li];
        x[max_samples + i] = x[ri];
    }

    const uint32_t n_frames = g->max_mel_frames;
    const uint32_t n_bins   = g->n_fft / 2u + 1u;
    float max_log = -1e30f;

    for (uint32_t t = 0u; t < n_frames; t++) {
        const float *frame = ctx->pcm_pad + (size_t)t * (size_t)g->hop_length;
        for (uint32_t i = 0u; i < g->n_fft; i++) {
            ctx->fft_win[i] = frame[i] * ctx->hann_win[i];
        }
        st_fft_real_power(&ctx->fft_plan, ctx->fft_win, ctx->fft_pwr);

        for (uint32_t m = 0u; m < g->n_mel_bins; m++) {
            const float *fb_m = ctx->mel_fb + (size_t)m * n_bins;
            const uint32_t klo = ctx->mel_k_lo[m];
            const uint32_t khi = ctx->mel_k_hi[m];
            double acc = 0.0;
            for (uint32_t k = klo; k < khi; k++) {
                acc += (double)fb_m[k] * (double)ctx->fft_pwr[k];
            }
            if (acc < 1e-10) acc = 1e-10;
            const float lv = (float)log10(acc);
            ctx->mel_buf[(size_t)m * n_frames + t] = lv;
            if (lv > max_log) max_log = lv;
        }
    }

    const float floor_v = max_log - 8.0f;
    const size_t total_mel = (size_t)g->n_mel_bins * (size_t)n_frames;
    for (size_t i = 0u; i < total_mel; i++) {
        float v = ctx->mel_buf[i];
        if (v < floor_v) v = floor_v;
        ctx->mel_buf[i] = (v + 4.0f) * 0.25f;
    }
}

static float st_forward_locked(q4_smart_turn_ctx_t *ctx) {
    const q4_smart_turn_geom_t *g = &ctx->geom;
    const uint32_t T_mel = g->max_mel_frames;
    const uint32_t T     = g->max_source_pos;
    const uint32_t D     = g->d_model;
    const uint32_t H     = g->n_heads;
    const uint32_t HD    = g->head_dim;
    if (T_mel == 0u || T == 0u || D == 0u || D > Q4_ST_MAX_D_MODEL || H == 0u || HD == 0u) {
        return 0.5f;
    }

    /* 1. Conv1d #1 (pad=1, stride=1, k=3): mel[M, T_mel] -> conv_tmp[T_mel, D] + GELU */
    {
        const uint32_t K1 = g->n_mel_bins * 3u;
        for (uint32_t t = 0u; t < T_mel; t++) {
            float *col = ctx->im2col + (size_t)t * K1;
            for (uint32_t c = 0u; c < g->n_mel_bins; c++) {
                const float *mc = ctx->mel_buf + (size_t)c * T_mel;
                col[c * 3u + 0u] = (t > 0u) ? mc[t - 1u] : 0.0f;
                col[c * 3u + 1u] = mc[t];
                col[c * 3u + 2u] = (t + 1u < T_mel) ? mc[t + 1u] : 0.0f;
            }
        }
        st_linear(ctx, &ctx->conv1_w, ctx->conv1_b, ctx->im2col, ctx->conv_tmp, T_mel);
        st_gelu_exact_inplace(ctx->conv_tmp, (size_t)T_mel * D);
    }

    /* 2. Conv1d #2 (pad=1, stride=2, k=3): conv_tmp[T_mel, D] -> h_buf[T, D] + GELU + pos_embed */
    {
        const uint32_t K2 = D * 3u;
        for (uint32_t t = 0u; t < T; t++) {
            const uint32_t s = t * 2u;
            float *col = ctx->im2col + (size_t)t * K2;
            const float *p0 = (s > 0u) ? (ctx->conv_tmp + (size_t)(s - 1u) * D) : NULL;
            const float *p1 = (s < T_mel) ? (ctx->conv_tmp + (size_t)s * D) : NULL;
            const float *p2 = (s + 1u < T_mel) ? (ctx->conv_tmp + (size_t)(s + 1u) * D) : NULL;
            for (uint32_t c = 0u; c < D; c++) {
                col[c * 3u + 0u] = p0 ? p0[c] : 0.0f;
                col[c * 3u + 1u] = p1 ? p1[c] : 0.0f;
                col[c * 3u + 2u] = p2 ? p2[c] : 0.0f;
            }
        }
        st_linear(ctx, &ctx->conv2_w, ctx->conv2_b, ctx->im2col, ctx->h_buf, T);
        st_gelu_exact_inplace(ctx->h_buf, (size_t)T * D);
        const size_t n_td = (size_t)T * D;
        for (size_t i = 0u; i < n_td; i++) {
            ctx->h_buf[i] += ctx->pos_embed_f32[i];
        }
    }

    /* 3. Whisper Encoder Transformer Layers (Pre-LN bidirectional MHA + Pre-LN GELU FFN) */
    const float inv_sqrt_hd = 1.0f / sqrtf((float)HD);
    for (uint32_t l = 0u; l < g->n_layers; l++) {
        const st_layer_refs_t *lr = &ctx->layers[l];

        st_layernorm(ctx->h_buf, lr->sa_ln_w, lr->sa_ln_b, ctx->hn_buf, T, D, g->layer_norm_eps);
        st_linear(ctx, &lr->q_w, lr->q_b, ctx->hn_buf, ctx->q_buf, T);
        st_linear(ctx, &lr->k_w, NULL,    ctx->hn_buf, ctx->k_buf, T);
        st_linear(ctx, &lr->v_w, lr->v_b, ctx->hn_buf, ctx->v_buf, T);

        int nt_h = ctx->n_threads;
        if (nt_h > (int)H) nt_h = (int)H;
        if (nt_h > 8) nt_h = 8;
        if (nt_h < 1 || T < 64u) nt_h = 1;
        if (nt_h == 1) {
            st_attn_head_task_t at;
            at.q_buf = ctx->q_buf; at.k_buf = ctx->k_buf; at.v_buf = ctx->v_buf;
            at.attn_out = ctx->attn_out;
            at.T = T; at.D = D; at.HD = HD;
            at.h_start = 0u; at.h_end = H;
            at.inv_sqrt_hd = inv_sqrt_hd;
            st_attn_exec_heads(&at);
        } else {
            st_attn_head_task_t at[8];
            pthread_t htids[8];
            const uint32_t hchunk = (H + (uint32_t)nt_h - 1u) / (uint32_t)nt_h;
            bool hcreated[8] = { false };
            for (int t = 0; t < nt_h; t++) {
                const uint32_t hs = (uint32_t)t * hchunk;
                uint32_t he = hs + hchunk;
                if (hs >= H) break;
                if (he > H) he = H;
                at[t].q_buf = ctx->q_buf; at[t].k_buf = ctx->k_buf; at[t].v_buf = ctx->v_buf;
                at[t].attn_out = ctx->attn_out;
                at[t].T = T; at[t].D = D; at[t].HD = HD;
                at[t].h_start = hs; at[t].h_end = he;
                at[t].inv_sqrt_hd = inv_sqrt_hd;
                if (t > 0) {
                    if (pthread_create(&htids[t], NULL, st_attn_worker, &at[t]) == 0) {
                        hcreated[t] = true;
                    } else {
                        st_attn_exec_heads(&at[t]);
                    }
                }
            }
            st_attn_exec_heads(&at[0]);
            for (int t = 1; t < nt_h; t++) {
                if (hcreated[t]) {
                    (void)pthread_join(htids[t], NULL);
                }
            }
        }

        st_linear(ctx, &lr->o_w, lr->o_b, ctx->attn_out, ctx->hn_buf, T);
        const size_t n_td = (size_t)T * D;
        for (size_t i = 0u; i < n_td; i++) ctx->h_buf[i] += ctx->hn_buf[i];

        st_layernorm(ctx->h_buf, lr->ff_ln_w, lr->ff_ln_b, ctx->hn_buf, T, D, g->layer_norm_eps);
        st_linear(ctx, &lr->fc1_w, lr->fc1_b, ctx->hn_buf, ctx->ff_buf, T);
        st_gelu_exact_inplace(ctx->ff_buf, (size_t)T * g->ffn_dim);
        st_linear(ctx, &lr->fc2_w, lr->fc2_b, ctx->ff_buf, ctx->hn_buf, T);
        for (size_t i = 0u; i < n_td; i++) ctx->h_buf[i] += ctx->hn_buf[i];
    }

    /* 4. Final Encoder LayerNorm */
    st_layernorm(ctx->h_buf, ctx->enc_ln_w, ctx->enc_ln_b, ctx->hn_buf, T, D, g->layer_norm_eps);

    /* 5. Attention Pooling Head */
    st_linear(ctx, &ctx->pool_fc1_w, ctx->pool_fc1_b, ctx->hn_buf, ctx->pool_h, T);
    const size_t n_tp = (size_t)T * g->pool_hidden;
    for (size_t i = 0u; i < n_tp; i++) ctx->pool_h[i] = tanhf(ctx->pool_h[i]);
    st_linear(ctx, &ctx->pool_fc2_w, ctx->pool_fc2_b, ctx->pool_h, ctx->pool_w, T);

    float mx = -1e30f;
    for (uint32_t t = 0u; t < T; t++) {
        if (ctx->pool_w[t] > mx) mx = ctx->pool_w[t];
    }
    double wsum = 0.0;
    for (uint32_t t = 0u; t < T; t++) {
        const float e = expf(ctx->pool_w[t] - mx);
        ctx->pool_w[t] = e;
        wsum += (double)e;
    }
    const float inv_wsum = (wsum > 0.0) ? (float)(1.0 / wsum) : 0.0f;

    float pooled[Q4_ST_MAX_D_MODEL];
    memset(pooled, 0, (size_t)D * sizeof(float));
    for (uint32_t t = 0u; t < T; t++) {
        const float wt = ctx->pool_w[t] * inv_wsum;
        const float *ht = ctx->hn_buf + (size_t)t * D;
        for (uint32_t d = 0u; d < D; d++) pooled[d] += wt * ht[d];
    }

    /* 6. 3-Layer Classifier MLP -> Sigmoid */
    float c1[Q4_ST_MAX_HEAD_HIDDEN]  = { 0 };
    float c1n[Q4_ST_MAX_HEAD_HIDDEN] = { 0 };
    float c2[Q4_ST_MAX_HEAD_HIDDEN]  = { 0 };
    float logit = 0.0f;

    st_linear(ctx, &ctx->cls_fc1_w, ctx->cls_fc1_b, pooled, c1, 1u);
    st_layernorm(c1, ctx->cls_ln_w, ctx->cls_ln_b, c1n, 1u, g->cls_h1, g->layer_norm_eps);
    st_gelu_exact_inplace(c1n, g->cls_h1);
    st_linear(ctx, &ctx->cls_fc2_w, ctx->cls_fc2_b, c1n, c2, 1u);
    st_gelu_exact_inplace(c2, g->cls_h2);
    st_linear(ctx, &ctx->cls_fc3_w, ctx->cls_fc3_b, c2, &logit, 1u);

    if (!isfinite(logit)) return 0.5f;
    if (logit > 60.0f) return 1.0f;
    if (logit < -60.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-logit));
}

int q4_smart_turn_score_f32(q4_smart_turn_ctx_t *ctx,
                            const float *pcm_16k,
                            size_t n_samples,
                            float threshold,
                            q4_smart_turn_result_t *out_res) {
    if (!ctx || !out_res || (n_samples > 0u && !pcm_16k)) return Q4_DUPLEX_ERR_ARG;
    if (!(threshold > 0.0f && threshold < 1.0f)) threshold = 0.5f;
    memset(out_res, 0, sizeof(*out_res));

    pthread_mutex_lock(&ctx->score_mu);
    const uint64_t t0 = duplex_now_ns();
    st_compute_whisper_mel_locked(ctx, pcm_16k, n_samples);
    const uint64_t t1 = duplex_now_ns();
    const float prob = st_forward_locked(ctx);
    const uint64_t t2 = duplex_now_ns();
    const uint32_t frames = ctx->geom.max_mel_frames;
    pthread_mutex_unlock(&ctx->score_mu);

    out_res->eot_prob    = prob;
    out_res->is_complete = (prob >= threshold);
    out_res->mel_ms      = (double)(t1 - t0) * 1e-6;
    out_res->infer_ms    = (double)(t2 - t1) * 1e-6;
    out_res->total_ms    = (double)(t2 - t0) * 1e-6;
    out_res->frames_used = frames;
    return Q4_DUPLEX_OK;
}

int q4_smart_turn_score_pcm16(q4_smart_turn_ctx_t *ctx,
                              const int16_t *pcm16_16k,
                              size_t n_samples,
                              float threshold,
                              q4_smart_turn_result_t *out_res) {
    if (!ctx || !out_res || (n_samples > 0u && !pcm16_16k)) return Q4_DUPLEX_ERR_ARG;
    const size_t max_samples = (size_t)ctx->geom.max_audio_sec * (size_t)ctx->geom.sample_rate;
    const size_t take = (n_samples > max_samples) ? max_samples : n_samples;
    const int16_t *src = (n_samples > max_samples) ? (pcm16_16k + (n_samples - max_samples)) : pcm16_16k;

    float *fbuf = NULL;
    if (take > 0u) {
        fbuf = (float *)malloc(take * sizeof(float));
        if (!fbuf) return Q4_DUPLEX_ERR_OOM;
        const float inv = 1.0f / 32768.0f;
        for (size_t i = 0u; i < take; i++) fbuf[i] = (float)src[i] * inv;
    }
    int rc = q4_smart_turn_score_f32(ctx, fbuf, take, threshold, out_res);
    free(fbuf);
    return rc;
}

/* =========================================================================
 * 3. Component 3: Deterministic Eager Full-Duplex Speculative State Machine
 * ========================================================================= */

#define DUPLEX_MAX_QUEUED_EVENTS 8u

typedef struct duplex_pb_chunk_s {
    struct duplex_pb_chunk_s *next;
    int16_t                  *pcm;
    size_t                    n_samples;
    uint64_t                  gen;
    bool                      is_final;
} duplex_pb_chunk_t;

struct q4_duplex_engine_s {
    q4_duplex_cfg_t       cfg;
    q4_duplex_vad_state_t vad;

    pthread_mutex_t       mu;
    bool                  mu_init;

    /* Lock-free atomic mirrors for deadlock-free queries & cross-thread abort */
    _Atomic uint32_t      state_atomic;
    _Atomic uint64_t      gen_atomic;
    _Atomic bool          abort_flag;

    /* State-machine fields (protected by mu) */
    q4_duplex_state_t     state;
    uint64_t              generation_id;
    uint32_t              silence_ms;
    uint32_t              spec_elapsed_ms;
    uint32_t              rescore_acc_ms;
    uint32_t              speak_rescore_acc_ms;
    bool                  speak_scored_initial;
    uint32_t              barge_speech_ms;
    uint32_t              barge_silence_ms;
    bool                  spec_asr_done;
    bool                  spec_llm_done;

    /* 8-second sliding circular turn audio ring buffer (FP32 @ 16 kHz) */
    float                *ring_buf;
    size_t                ring_cap;
    size_t                ring_write;
    size_t                ring_len;

    /* Muted Clause-1 TTS hold buffer (ZERO audio leakage during PAUSE_SPECULATE) */
    int16_t              *hold_buf;
    size_t                hold_cap;
    size_t                hold_len;
    bool                  hold_is_final;

    /* Strict FIFO committed-playback queue (serialized single-drainer, protected by mu) */
    duplex_pb_chunk_t    *pb_head;
    duplex_pb_chunk_t    *pb_tail;
    bool                  pb_draining;

    /* Telemetry stats (protected by mu) */
    q4_duplex_stats_t     stats;
};

void q4_duplex_cfg_default(q4_duplex_cfg_t *cfg, q4_duplex_lang_profile_t lang) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->lang_profile           = lang;
    q4_duplex_vad_cfg_default(&cfg->vad_cfg, lang);
    cfg->sample_rate            = 16000u;
    cfg->playback_sample_rate   = 24000u;
    cfg->ring_seconds           = 8u;
    cfg->barge_in_onset_ms      = 80u;
    cfg->backchannel_max_ms     = 60u;
    cfg->speculate_eot_thresh   = 0.35f;
    cfg->max_hold_pcm16_samples = 96000u; /* 4.0 s @ 24 kHz bounded cap */
    cfg->auto_cascade_spec      = false;

    if (lang == Q4_DUPLEX_LANG_ARABIC) {
        cfg->pause_speculate_ms  = 220u;
        cfg->commit_confirm_ms   = 200u;
        cfg->max_pause_commit_ms = 850u;
        cfg->commit_eot_thresh   = 0.58f;
    } else if (lang == Q4_DUPLEX_LANG_ENGLISH) {
        cfg->pause_speculate_ms  = 180u;
        cfg->commit_confirm_ms   = 160u;
        cfg->max_pause_commit_ms = 700u;
        cfg->commit_eot_thresh   = 0.50f;
    } else {
        cfg->pause_speculate_ms  = 200u;
        cfg->commit_confirm_ms   = 180u;
        cfg->max_pause_commit_ms = 780u;
        cfg->commit_eot_thresh   = 0.52f;
    }
}

static void duplex_ring_clear_locked(q4_duplex_engine_t *eng) {
    eng->ring_write = 0u;
    eng->ring_len   = 0u;
}

static void duplex_ring_push_f32_locked(q4_duplex_engine_t *eng, const float *src, size_t n) {
    if (!src || n == 0u || eng->ring_cap == 0u) return;
    if (n >= eng->ring_cap) {
        memcpy(eng->ring_buf, src + (n - eng->ring_cap), eng->ring_cap * sizeof(float));
        eng->ring_write = 0u;
        eng->ring_len   = eng->ring_cap;
        return;
    }
    const size_t first = eng->ring_cap - eng->ring_write;
    if (n <= first) {
        memcpy(eng->ring_buf + eng->ring_write, src, n * sizeof(float));
        eng->ring_write += n;
        if (eng->ring_write == eng->ring_cap) eng->ring_write = 0u;
    } else {
        memcpy(eng->ring_buf + eng->ring_write, src, first * sizeof(float));
        const size_t rem = n - first;
        memcpy(eng->ring_buf, src + first, rem * sizeof(float));
        eng->ring_write = rem;
    }
    eng->ring_len += n;
    if (eng->ring_len > eng->ring_cap) eng->ring_len = eng->ring_cap;
}

static void duplex_ring_push_pcm16_locked(q4_duplex_engine_t *eng, const int16_t *src, size_t n) {
    if (!src || n == 0u || eng->ring_cap == 0u) return;
    const float inv = 1.0f / 32768.0f;
    size_t start = 0u;
    if (n > eng->ring_cap) {
        start = n - eng->ring_cap;
        eng->ring_write = 0u;
        eng->ring_len   = 0u;
    }
    for (size_t i = start; i < n; i++) {
        eng->ring_buf[eng->ring_write++] = (float)src[i] * inv;
        if (eng->ring_write == eng->ring_cap) eng->ring_write = 0u;
        if (eng->ring_len < eng->ring_cap) eng->ring_len++;
    }
}

static size_t duplex_ring_copy_locked(const q4_duplex_engine_t *eng, float *dst, size_t max_n) {
    if (!dst || max_n == 0u || eng->ring_len == 0u) return 0u;
    const size_t take = (eng->ring_len < max_n) ? eng->ring_len : max_n;
    const size_t skip = eng->ring_len - take;
    size_t start = (eng->ring_len == eng->ring_cap) ? eng->ring_write : 0u;
    start = (start + skip) % eng->ring_cap;
    const size_t first = eng->ring_cap - start;
    if (take <= first) {
        memcpy(dst, eng->ring_buf + start, take * sizeof(float));
    } else {
        memcpy(dst, eng->ring_buf + start, first * sizeof(float));
        memcpy(dst + first, eng->ring_buf, (take - first) * sizeof(float));
    }
    return take;
}

static void duplex_hold_clear_locked(q4_duplex_engine_t *eng) {
    if (eng->hold_buf && eng->hold_len > 0u) {
        memset(eng->hold_buf, 0, eng->hold_len * sizeof(int16_t));
    }
    eng->hold_len      = 0u;
    eng->hold_is_final = false;
}

static void duplex_pb_clear_locked(q4_duplex_engine_t *eng) {
    duplex_pb_chunk_t *cur = eng->pb_head;
    eng->pb_head = NULL;
    eng->pb_tail = NULL;
    while (cur != NULL) {
        duplex_pb_chunk_t *next = cur->next;
        free(cur->pcm);
        free(cur);
        cur = next;
    }
}

static int duplex_pb_enqueue_locked(q4_duplex_engine_t *eng,
                                    uint64_t gen,
                                    const int16_t *pcm,
                                    size_t n_samples,
                                    bool is_final) {
    if (!pcm || n_samples == 0u) return Q4_DUPLEX_OK;
    duplex_pb_chunk_t *ch = (duplex_pb_chunk_t *)calloc(1u, sizeof(*ch));
    if (!ch) return Q4_DUPLEX_ERR_OOM;
    ch->pcm = (int16_t *)malloc(n_samples * sizeof(int16_t));
    if (!ch->pcm) {
        free(ch);
        return Q4_DUPLEX_ERR_OOM;
    }
    memcpy(ch->pcm, pcm, n_samples * sizeof(int16_t));
    ch->n_samples = n_samples;
    ch->gen       = gen;
    ch->is_final  = is_final;
    ch->next      = NULL;
    if (eng->pb_tail != NULL) {
        eng->pb_tail->next = ch;
    } else {
        eng->pb_head = ch;
    }
    eng->pb_tail = ch;
    return Q4_DUPLEX_OK;
}

/* Single-drainer strict-FIFO committed playback dispatch (zero overlap, zero lock held in callback) */
static void duplex_drain_pb_fifo_owned(q4_duplex_engine_t *eng) {
    for (;;) {
        pthread_mutex_lock(&eng->mu);
        duplex_pb_chunk_t *ch = eng->pb_head;
        if (ch == NULL) {
            eng->pb_draining = false;
            pthread_mutex_unlock(&eng->mu);
            return;
        }
        eng->pb_head = ch->next;
        if (eng->pb_head == NULL) eng->pb_tail = NULL;

        const bool valid =
            (eng->cfg.playback_cb != NULL) &&
            (eng->state == Q4_DUPLEX_STATE_COMMIT_SPEAK) &&
            (ch->gen == eng->generation_id) &&
            !atomic_load_explicit(&eng->abort_flag, memory_order_acquire);
        if (valid) {
            eng->stats.playback_samples_emitted += ch->n_samples;
        }
        const uint32_t          pb_sr = eng->cfg.playback_sample_rate;
        q4_duplex_playback_cb_t pb_cb = eng->cfg.playback_cb;
        void                   *user  = eng->cfg.user;
        pthread_mutex_unlock(&eng->mu);

        if (valid) {
            pb_cb(ch->pcm, ch->n_samples, pb_sr, ch->gen, ch->is_final, user);
        }
        free(ch->pcm);
        free(ch);
    }
}

static void duplex_set_state_locked(q4_duplex_engine_t *eng, q4_duplex_state_t ns) {
    eng->state       = ns;
    eng->stats.state = ns;
    atomic_store_explicit(&eng->state_atomic, (uint32_t)ns, memory_order_release);
}

static uint64_t duplex_bump_gen_locked(q4_duplex_engine_t *eng) {
    eng->generation_id++;
    eng->stats.generation_id = eng->generation_id;
    atomic_store_explicit(&eng->gen_atomic, eng->generation_id, memory_order_release);
    return eng->generation_id;
}

static void duplex_queue_evt(q4_duplex_event_t *evts,
                             uint32_t *n_evts,
                             q4_duplex_event_kind_t kind,
                             q4_duplex_state_t prev_st,
                             q4_duplex_state_t new_st,
                             uint64_t gen,
                             float eot_prob,
                             float vad_prob,
                             size_t turn_samps,
                             size_t held_samps,
                             double barge_ms,
                             const char *text_opt) {
    if (*n_evts >= DUPLEX_MAX_QUEUED_EVENTS) return;
    q4_duplex_event_t *e = &evts[(*n_evts)++];
    memset(e, 0, sizeof(*e));
    e->kind                = kind;
    e->prev_state          = prev_st;
    e->new_state           = new_st;
    e->generation_id       = gen;
    e->eot_prob            = eot_prob;
    e->vad_prob            = vad_prob;
    e->turn_audio_samples  = turn_samps;
    e->held_pcm16_samples  = held_samps;
    e->barge_in_latency_ms = barge_ms;
    e->timestamp_ns        = duplex_now_ns();
    e->text_opt            = text_opt;
}

static void duplex_dispatch_evts_unlocked(const q4_duplex_engine_t *eng,
                                          const q4_duplex_event_t *evts,
                                          uint32_t n_evts) {
    if (!eng->cfg.event_cb) return;
    for (uint32_t i = 0u; i < n_evts; i++) {
        eng->cfg.event_cb(&evts[i], eng->cfg.user);
    }
}

int q4_duplex_create(const q4_duplex_cfg_t *cfg, q4_duplex_engine_t **out_eng) {
    if (!out_eng) return Q4_DUPLEX_ERR_ARG;
    *out_eng = NULL;

    q4_duplex_cfg_t eff;
    if (cfg) {
        eff = *cfg;
    } else {
        q4_duplex_cfg_default(&eff, Q4_DUPLEX_LANG_DEFAULT);
    }
    if (eff.sample_rate < 8000u || eff.sample_rate > 48000u) return Q4_DUPLEX_ERR_ARG;
    if (eff.playback_sample_rate < 8000u || eff.playback_sample_rate > 48000u) return Q4_DUPLEX_ERR_ARG;
    if (eff.ring_seconds == 0u || eff.ring_seconds > 30u) return Q4_DUPLEX_ERR_ARG;
    if (eff.pause_speculate_ms == 0u || eff.max_pause_commit_ms < eff.pause_speculate_ms ||
        eff.barge_in_onset_ms == 0u) {
        return Q4_DUPLEX_ERR_ARG;
    }
    if (eff.max_hold_pcm16_samples == 0u || eff.max_hold_pcm16_samples > 480000u) {
        return Q4_DUPLEX_ERR_ARG;
    }
    if (!(eff.speculate_eot_thresh >= 0.0f && eff.speculate_eot_thresh <= 1.0f) ||
        !(eff.commit_eot_thresh >= 0.0f && eff.commit_eot_thresh <= 1.0f)) {
        return Q4_DUPLEX_ERR_ARG;
    }

    q4_duplex_engine_t *eng = (q4_duplex_engine_t *)calloc(1u, sizeof(*eng));
    if (!eng) return Q4_DUPLEX_ERR_OOM;

    eng->cfg = eff;
    q4_duplex_vad_init(&eng->vad, &eff.vad_cfg);

    if (pthread_mutex_init(&eng->mu, NULL) != 0) {
        free(eng);
        return Q4_DUPLEX_ERR_INTERNAL;
    }
    eng->mu_init = true;

    eng->ring_cap = (size_t)eff.ring_seconds * (size_t)eff.sample_rate;
    eng->ring_buf = (float *)calloc(eng->ring_cap, sizeof(float));
    eng->hold_cap = eff.max_hold_pcm16_samples;
    eng->hold_buf = (int16_t *)calloc(eng->hold_cap, sizeof(int16_t));
    if (!eng->ring_buf || !eng->hold_buf) {
        q4_duplex_destroy(eng);
        return Q4_DUPLEX_ERR_OOM;
    }

    eng->state         = Q4_DUPLEX_STATE_IDLE;
    eng->generation_id = 1ULL;
    eng->stats.state   = Q4_DUPLEX_STATE_IDLE;
    eng->stats.generation_id = 1ULL;
    atomic_init(&eng->state_atomic, (uint32_t)Q4_DUPLEX_STATE_IDLE);
    atomic_init(&eng->gen_atomic, 1ULL);
    atomic_init(&eng->abort_flag, false);

    *out_eng = eng;
    return Q4_DUPLEX_OK;
}

void q4_duplex_destroy(q4_duplex_engine_t *eng) {
    if (!eng) return;
    duplex_pb_clear_locked(eng);
    if (eng->mu_init) (void)pthread_mutex_destroy(&eng->mu);
    free(eng->ring_buf);
    free(eng->hold_buf);
    free(eng);
}

void q4_duplex_reset(q4_duplex_engine_t *eng) {
    if (!eng) return;
    pthread_mutex_lock(&eng->mu);
    q4_duplex_vad_reset(&eng->vad);
    duplex_ring_clear_locked(eng);
    duplex_hold_clear_locked(eng);
    duplex_pb_clear_locked(eng);
    eng->silence_ms           = 0u;
    eng->spec_elapsed_ms      = 0u;
    eng->rescore_acc_ms       = 0u;
    eng->speak_rescore_acc_ms = 0u;
    eng->speak_scored_initial = false;
    eng->barge_speech_ms      = 0u;
    eng->barge_silence_ms     = 0u;
    eng->spec_asr_done        = false;
    eng->spec_llm_done        = false;
    eng->stats.last_eot_prob  = 0.0f;
    atomic_store_explicit(&eng->abort_flag, false, memory_order_release);
    eng->stats.aborted = false;
    (void)duplex_bump_gen_locked(eng);
    duplex_set_state_locked(eng, Q4_DUPLEX_STATE_IDLE);
    pthread_mutex_unlock(&eng->mu);
}

static int duplex_run_scorer_unlocked(const q4_duplex_cfg_t *cfg,
                                      const float *snap,
                                      size_t snap_len,
                                      uint32_t silence_ms,
                                      float *out_prob,
                                      double *out_ms) {
    const uint64_t t0 = duplex_now_ns();
    float p = 0.5f;
    int rc = Q4_DUPLEX_OK;
    if (cfg->eot_scorer_fn != NULL) {
        rc = cfg->eot_scorer_fn(snap, snap_len, &p, cfg->eot_scorer_user);
    } else if (cfg->smart_turn_ctx != NULL) {
        q4_smart_turn_result_t res;
        rc = q4_smart_turn_score_f32(cfg->smart_turn_ctx, snap, snap_len, cfg->commit_eot_thresh, &res);
        if (rc == Q4_DUPLEX_OK) p = res.eot_prob;
    } else {
        /* Calibrated VAD-only fallback when no Q4ST model is attached */
        const float ratio = (float)silence_ms / (float)(cfg->max_pause_commit_ms > 0u ? cfg->max_pause_commit_ms : 750u);
        p = 0.35f + 0.60f * fminf(fmaxf(ratio, 0.0f), 1.0f);
    }
    const uint64_t t1 = duplex_now_ns();
    if (!isfinite(p) || p < 0.0f) p = 0.0f;
    if (p > 1.0f) p = 1.0f;
    *out_prob = p;
    *out_ms   = (double)(t1 - t0) * 1e-6;
    return rc;
}

static int duplex_push_audio_core(q4_duplex_engine_t *eng,
                                  const int16_t *pcm16_opt,
                                  const float *pcm_f32_opt,
                                  size_t n_samples,
                                  uint32_t sample_rate) {
    if (!eng || n_samples == 0u || (!pcm16_opt && !pcm_f32_opt)) return Q4_DUPLEX_ERR_ARG;
    if (sample_rate == 0u) sample_rate = eng->cfg.sample_rate;
    if (sample_rate != eng->cfg.sample_rate) return Q4_DUPLEX_ERR_ARG;

    uint32_t frame_ms = (uint32_t)(((uint64_t)n_samples * 1000ULL) / (uint64_t)sample_rate);
    if (frame_ms == 0u) frame_ms = 1u;

    q4_duplex_event_t evts[DUPLEX_MAX_QUEUED_EVENTS];
    uint32_t          n_evts = 0u;
    bool              own_pb_drain = false;

    /* Step 1: Run VAD & update ring buffer under lock; determine if Smart Turn v3 scoring is needed */
    bool     need_score    = false;
    bool     score_for_spec = false;
    float   *score_snap    = NULL;
    size_t   score_len     = 0u;
    uint64_t score_gen_chk = 0ULL;
    uint32_t score_sil_ms  = 0u;

    pthread_mutex_lock(&eng->mu);

    const uint64_t vt0 = duplex_now_ns();
    bool is_speech = false;
    const float vad_prob = pcm16_opt
        ? q4_duplex_vad_step_pcm16(&eng->vad, pcm16_opt, n_samples, sample_rate, &is_speech)
        : q4_duplex_vad_step_f32(&eng->vad, pcm_f32_opt, n_samples, sample_rate, &is_speech);
    const double vad_ms = (double)(duplex_now_ns() - vt0) * 1e-6;

    eng->stats.frames_processed++;
    eng->stats.last_vad_prob     = vad_prob;
    eng->stats.last_vad_frame_ms = vad_ms;
    if (vad_ms > eng->stats.max_vad_frame_ms) eng->stats.max_vad_frame_ms = vad_ms;

    if (eng->state == Q4_DUPLEX_STATE_IDLE) {
        if (is_speech) {
            atomic_store_explicit(&eng->abort_flag, false, memory_order_release);
            eng->stats.aborted = false;
            duplex_ring_clear_locked(eng);
            duplex_hold_clear_locked(eng);
            duplex_pb_clear_locked(eng);
            if (pcm16_opt) duplex_ring_push_pcm16_locked(eng, pcm16_opt, n_samples);
            else           duplex_ring_push_f32_locked(eng, pcm_f32_opt, n_samples);
            eng->silence_ms           = 0u;
            eng->spec_elapsed_ms      = 0u;
            eng->rescore_acc_ms       = 0u;
            eng->speak_rescore_acc_ms = 0u;
            eng->speak_scored_initial = false;
            eng->stats.last_eot_prob  = 0.0f;
            duplex_set_state_locked(eng, Q4_DUPLEX_STATE_SPEAKING);
            duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_STATE_CHANGE,
                             Q4_DUPLEX_STATE_IDLE, Q4_DUPLEX_STATE_SPEAKING,
                             eng->generation_id, eng->stats.last_eot_prob, vad_prob,
                             eng->ring_len, 0u, 0.0, NULL);
        }
    } else if (eng->state == Q4_DUPLEX_STATE_SPEAKING) {
        if (pcm16_opt) duplex_ring_push_pcm16_locked(eng, pcm16_opt, n_samples);
        else           duplex_ring_push_f32_locked(eng, pcm_f32_opt, n_samples);

        if (is_speech) {
            eng->silence_ms           = 0u;
            eng->speak_rescore_acc_ms = 0u;
            eng->speak_scored_initial = false;
        } else {
            eng->silence_ms += frame_ms;
            if (eng->silence_ms >= eng->cfg.pause_speculate_ms) {
                if (!eng->speak_scored_initial) {
                    eng->speak_scored_initial = true;
                    eng->speak_rescore_acc_ms = 0u;
                    need_score     = true;
                    score_for_spec = true;
                    score_gen_chk  = eng->generation_id;
                    score_sil_ms   = eng->silence_ms;
                } else {
                    eng->speak_rescore_acc_ms += frame_ms;
                    if (eng->speak_rescore_acc_ms >= 80u ||
                        eng->silence_ms >= eng->cfg.max_pause_commit_ms) {
                        eng->speak_rescore_acc_ms = 0u;
                        need_score     = true;
                        score_for_spec = true;
                        score_gen_chk  = eng->generation_id;
                        score_sil_ms   = eng->silence_ms;
                    }
                }
            }
        }
    } else if (eng->state == Q4_DUPLEX_STATE_PAUSE_SPECULATE) {
        if (pcm16_opt) duplex_ring_push_pcm16_locked(eng, pcm16_opt, n_samples);
        else           duplex_ring_push_f32_locked(eng, pcm_f32_opt, n_samples);

        if (is_speech) {
            /* FALSE-PAUSE CONTINUATION ROLLBACK — ZERO AUDIO LEAKAGE! */
            const uint64_t cancelled_gen = eng->generation_id;
            const size_t   discarded     = eng->hold_len;
            const float    prev_eot      = eng->stats.last_eot_prob;
            duplex_hold_clear_locked(eng);
            duplex_pb_clear_locked(eng);
            (void)duplex_bump_gen_locked(eng);
            eng->silence_ms           = 0u;
            eng->spec_elapsed_ms      = 0u;
            eng->rescore_acc_ms       = 0u;
            eng->speak_rescore_acc_ms = 0u;
            eng->speak_scored_initial = false;
            eng->spec_asr_done        = false;
            eng->spec_llm_done        = false;
            eng->stats.last_eot_prob  = 0.0f;
            eng->stats.cancellations++;
            eng->stats.held_samples_discarded += discarded;

            duplex_set_state_locked(eng, Q4_DUPLEX_STATE_CANCEL_CONTINUE);
            duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_STATE_CHANGE,
                             Q4_DUPLEX_STATE_PAUSE_SPECULATE, Q4_DUPLEX_STATE_CANCEL_CONTINUE,
                             cancelled_gen, prev_eot, vad_prob,
                             eng->ring_len, discarded, 0.0, NULL);
            duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_CANCEL_SPECULATION,
                             Q4_DUPLEX_STATE_PAUSE_SPECULATE, Q4_DUPLEX_STATE_CANCEL_CONTINUE,
                             cancelled_gen, prev_eot, vad_prob,
                             eng->ring_len, discarded, 0.0, NULL);
            duplex_set_state_locked(eng, Q4_DUPLEX_STATE_SPEAKING);
            duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_STATE_CHANGE,
                             Q4_DUPLEX_STATE_CANCEL_CONTINUE, Q4_DUPLEX_STATE_SPEAKING,
                             eng->generation_id, 0.0f, vad_prob,
                             eng->ring_len, 0u, 0.0, NULL);
        } else {
            eng->silence_ms      += frame_ms;
            eng->spec_elapsed_ms += frame_ms;
            eng->rescore_acc_ms  += frame_ms;
            if (eng->stats.last_eot_prob < eng->cfg.commit_eot_thresh && eng->rescore_acc_ms >= 80u) {
                eng->rescore_acc_ms = 0u;
                need_score     = true;
                score_for_spec = false;
                score_gen_chk  = eng->generation_id;
                score_sil_ms   = eng->silence_ms;
            }
        }
    } else if (eng->state == Q4_DUPLEX_STATE_COMMIT_SPEAK) {
        if (is_speech) {
            if (eng->barge_speech_ms == 0u) duplex_ring_clear_locked(eng);
            if (pcm16_opt) duplex_ring_push_pcm16_locked(eng, pcm16_opt, n_samples);
            else           duplex_ring_push_f32_locked(eng, pcm_f32_opt, n_samples);

            eng->barge_speech_ms += frame_ms;
            eng->barge_silence_ms = 0u;

            if (eng->barge_speech_ms >= eng->cfg.barge_in_onset_ms) {
                /* INSTANT BARGE-IN ABORT (<= 10 ms!)
                 * Keep abort_flag latched true across event dispatch and while capturing
                 * the interrupting turn so polling LLM/TTS workers reliably observe it;
                 * cleared only when a fresh speculative/commit cycle begins or on reset(). */
                const uint64_t bt0 = duplex_now_ns();
                atomic_store_explicit(&eng->abort_flag, true, memory_order_release);
                eng->stats.aborted = true;
                const uint64_t aborted_gen = eng->generation_id;
                const size_t   discarded   = eng->hold_len;
                const float    prev_eot    = eng->stats.last_eot_prob;
                duplex_hold_clear_locked(eng);
                duplex_pb_clear_locked(eng);
                (void)duplex_bump_gen_locked(eng);
                eng->barge_speech_ms      = 0u;
                eng->barge_silence_ms     = 0u;
                eng->silence_ms           = 0u;
                eng->spec_elapsed_ms      = 0u;
                eng->rescore_acc_ms       = 0u;
                eng->speak_rescore_acc_ms = 0u;
                eng->speak_scored_initial = false;
                eng->stats.last_eot_prob  = 0.0f;
                eng->stats.barge_ins++;
                eng->stats.held_samples_discarded += discarded;

                const double barge_ms = (double)(duplex_now_ns() - bt0) * 1e-6;
                eng->stats.last_barge_in_latency_ms = barge_ms;
                if (barge_ms > eng->stats.max_barge_in_latency_ms) {
                    eng->stats.max_barge_in_latency_ms = barge_ms;
                }

                duplex_set_state_locked(eng, Q4_DUPLEX_STATE_BARGE_IN);
                duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_STATE_CHANGE,
                                 Q4_DUPLEX_STATE_COMMIT_SPEAK, Q4_DUPLEX_STATE_BARGE_IN,
                                 aborted_gen, prev_eot, vad_prob,
                                 eng->ring_len, discarded, barge_ms, NULL);
                duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_INSTANT_BARGE_IN_ABORT,
                                 Q4_DUPLEX_STATE_COMMIT_SPEAK, Q4_DUPLEX_STATE_BARGE_IN,
                                 aborted_gen, prev_eot, vad_prob,
                                 eng->ring_len, discarded, barge_ms, NULL);

                /* Resume immediately capturing user's interrupting turn (abort_flag stays true) */
                duplex_set_state_locked(eng, Q4_DUPLEX_STATE_SPEAKING);
                duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_STATE_CHANGE,
                                 Q4_DUPLEX_STATE_BARGE_IN, Q4_DUPLEX_STATE_SPEAKING,
                                 eng->generation_id, 0.0f, vad_prob,
                                 eng->ring_len, 0u, 0.0, NULL);
            }
        } else {
            if (eng->barge_speech_ms > 0u) {
                eng->barge_silence_ms += frame_ms;
                if (eng->barge_silence_ms >= 30u) {
                    if (eng->barge_speech_ms <= eng->cfg.backchannel_max_ms) {
                        eng->stats.backchannels_ignored++;
                    }
                    eng->barge_speech_ms  = 0u;
                    eng->barge_silence_ms = 0u;
                    duplex_ring_clear_locked(eng);
                }
            }
        }
    }

    if (need_score && eng->ring_len > 0u) {
        score_snap = (float *)malloc(eng->ring_len * sizeof(float));
        if (score_snap) {
            score_len = duplex_ring_copy_locked(eng, score_snap, eng->ring_len);
        } else {
            need_score = false;
        }
    } else if (need_score) {
        need_score = false;
    }

    pthread_mutex_unlock(&eng->mu);

    /* Step 2: Run Smart Turn v3 scorer outside lock (keeps barge-in abort non-blocking!) */
    if (need_score) {
        float eot_prob = 0.0f;
        double eot_ms  = 0.0;
        (void)duplex_run_scorer_unlocked(&eng->cfg, score_snap, score_len, score_sil_ms, &eot_prob, &eot_ms);
        free(score_snap);
        score_snap = NULL;

        pthread_mutex_lock(&eng->mu);
        if (eng->generation_id == score_gen_chk &&
            (eng->state == Q4_DUPLEX_STATE_SPEAKING || eng->state == Q4_DUPLEX_STATE_PAUSE_SPECULATE)) {
            eng->stats.last_eot_prob      = eot_prob;
            eng->stats.last_smart_turn_ms = eot_ms;

            if (score_for_spec && eng->state == Q4_DUPLEX_STATE_SPEAKING) {
                if (eot_prob >= eng->cfg.speculate_eot_thresh ||
                    eng->silence_ms >= eng->cfg.max_pause_commit_ms) {
                    const uint64_t sgen = duplex_bump_gen_locked(eng);
                    duplex_hold_clear_locked(eng);
                    duplex_pb_clear_locked(eng);
                    atomic_store_explicit(&eng->abort_flag, false, memory_order_release);
                    eng->stats.aborted        = false;
                    eng->spec_elapsed_ms      = 0u;
                    eng->rescore_acc_ms       = 0u;
                    eng->speak_rescore_acc_ms = 0u;
                    eng->speak_scored_initial = false;
                    eng->spec_asr_done        = false;
                    eng->spec_llm_done        = false;
                    eng->stats.spec_triggers++;
                    duplex_set_state_locked(eng, Q4_DUPLEX_STATE_PAUSE_SPECULATE);
                    duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_STATE_CHANGE,
                                     Q4_DUPLEX_STATE_SPEAKING, Q4_DUPLEX_STATE_PAUSE_SPECULATE,
                                     sgen, eot_prob, vad_prob, eng->ring_len, 0u, 0.0, NULL);
                    duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_SPEC_ASR_TRIGGER,
                                     Q4_DUPLEX_STATE_SPEAKING, Q4_DUPLEX_STATE_PAUSE_SPECULATE,
                                     sgen, eot_prob, vad_prob, eng->ring_len, 0u, 0.0, NULL);
                    if (eng->cfg.auto_cascade_spec) {
                        eng->spec_asr_done = true;
                        eng->spec_llm_done = true;
                        eng->stats.spec_llm_triggers++;
                        eng->stats.spec_tts_holds++;
                        duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_SPEC_LLM_PREFILL_TRIGGER,
                                         Q4_DUPLEX_STATE_PAUSE_SPECULATE, Q4_DUPLEX_STATE_PAUSE_SPECULATE,
                                         sgen, eot_prob, vad_prob, eng->ring_len, 0u, 0.0, NULL);
                        duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_SPEC_TTS_CLAUSE1_HOLD,
                                         Q4_DUPLEX_STATE_PAUSE_SPECULATE, Q4_DUPLEX_STATE_PAUSE_SPECULATE,
                                         sgen, eot_prob, vad_prob, eng->ring_len, 0u, 0.0, NULL);
                    }
                }
            }
        }
        pthread_mutex_unlock(&eng->mu);
    }

    /* Step 3: Check PAUSE_SPECULATE -> COMMIT_SPEAK confirmation under lock */
    pthread_mutex_lock(&eng->mu);
    if (eng->state == Q4_DUPLEX_STATE_PAUSE_SPECULATE) {
        const bool fast_confirm = (eng->stats.last_eot_prob >= eng->cfg.commit_eot_thresh) &&
                                  (eng->spec_elapsed_ms >= eng->cfg.commit_confirm_ms);
        const bool hard_ceiling = (eng->silence_ms >= eng->cfg.max_pause_commit_ms);
        if (fast_confirm || hard_ceiling) {
            const uint64_t commit_gen = eng->generation_id;
            size_t         commit_len = eng->hold_len;
            duplex_pb_clear_locked(eng);
            if (commit_len > 0u && eng->cfg.playback_cb != NULL) {
                if (duplex_pb_enqueue_locked(eng, commit_gen, eng->hold_buf,
                                             commit_len, eng->hold_is_final) != Q4_DUPLEX_OK) {
                    commit_len = 0u;
                }
            }
            duplex_hold_clear_locked(eng);
            duplex_ring_clear_locked(eng);
            eng->silence_ms           = 0u;
            eng->spec_elapsed_ms      = 0u;
            eng->rescore_acc_ms       = 0u;
            eng->speak_rescore_acc_ms = 0u;
            eng->speak_scored_initial = false;
            eng->barge_speech_ms      = 0u;
            eng->barge_silence_ms     = 0u;
            eng->stats.commits++;
            atomic_store_explicit(&eng->abort_flag, false, memory_order_release);
            eng->stats.aborted = false;

            duplex_set_state_locked(eng, Q4_DUPLEX_STATE_COMMIT_SPEAK);
            /* Claim playback drain ownership BEFORE unlocking so COMMIT_PLAYBACK event
             * strictly precedes playback_cb and Clause-1 strictly precedes concurrent Clause-2. */
            if (eng->cfg.playback_cb != NULL && !eng->pb_draining) {
                eng->pb_draining = true;
                own_pb_drain     = true;
            }
            duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_STATE_CHANGE,
                             Q4_DUPLEX_STATE_PAUSE_SPECULATE, Q4_DUPLEX_STATE_COMMIT_SPEAK,
                             commit_gen, eng->stats.last_eot_prob, vad_prob,
                             0u, commit_len, 0.0, NULL);
            duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_COMMIT_PLAYBACK,
                             Q4_DUPLEX_STATE_PAUSE_SPECULATE, Q4_DUPLEX_STATE_COMMIT_SPEAK,
                             commit_gen, eng->stats.last_eot_prob, vad_prob,
                             0u, commit_len, 0.0, NULL);
        }
    }
    pthread_mutex_unlock(&eng->mu);

    /* Step 4: Dispatch all events & drain committed FIFO playback outside lock */
    duplex_dispatch_evts_unlocked(eng, evts, n_evts);
    if (own_pb_drain) {
        duplex_drain_pb_fifo_owned(eng);
    }

    return Q4_DUPLEX_OK;
}

int q4_duplex_push_audio_pcm16(q4_duplex_engine_t *eng,
                               const int16_t *pcm16,
                               size_t n_samples,
                               uint32_t sample_rate) {
    return duplex_push_audio_core(eng, pcm16, NULL, n_samples, sample_rate);
}

int q4_duplex_push_audio_f32(q4_duplex_engine_t *eng,
                             const float *pcm_f32,
                             size_t n_samples,
                             uint32_t sample_rate) {
    return duplex_push_audio_core(eng, NULL, pcm_f32, n_samples, sample_rate);
}

int q4_duplex_copy_turn_audio_f32(q4_duplex_engine_t *eng,
                                  float *out_buf,
                                  size_t max_samples,
                                  size_t *out_copied) {
    if (!eng || !out_copied || (max_samples > 0u && !out_buf)) return Q4_DUPLEX_ERR_ARG;
    pthread_mutex_lock(&eng->mu);
    *out_copied = duplex_ring_copy_locked(eng, out_buf, max_samples);
    pthread_mutex_unlock(&eng->mu);
    return Q4_DUPLEX_OK;
}

int q4_duplex_notify_spec_asr_ready(q4_duplex_engine_t *eng,
                                    uint64_t generation_id,
                                    const char *transcript_utf8) {
    if (!eng) return Q4_DUPLEX_ERR_ARG;
    q4_duplex_event_t evts[2];
    uint32_t n_evts = 0u;

    pthread_mutex_lock(&eng->mu);
    if (generation_id != eng->generation_id ||
        eng->state != Q4_DUPLEX_STATE_PAUSE_SPECULATE ||
        atomic_load_explicit(&eng->abort_flag, memory_order_acquire)) {
        eng->stats.stale_drops++;
        pthread_mutex_unlock(&eng->mu);
        return Q4_DUPLEX_ERR_STALE_GEN;
    }
    eng->spec_asr_done = true;
    eng->stats.spec_llm_triggers++;
    duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_SPEC_LLM_PREFILL_TRIGGER,
                     eng->state, eng->state, generation_id,
                     eng->stats.last_eot_prob, eng->stats.last_vad_prob,
                     eng->ring_len, eng->hold_len, 0.0, transcript_utf8);
    pthread_mutex_unlock(&eng->mu);

    duplex_dispatch_evts_unlocked(eng, evts, n_evts);
    return Q4_DUPLEX_OK;
}

int q4_duplex_notify_spec_llm_clause1_ready(q4_duplex_engine_t *eng,
                                            uint64_t generation_id,
                                            const char *clause1_utf8) {
    if (!eng) return Q4_DUPLEX_ERR_ARG;
    q4_duplex_event_t evts[2];
    uint32_t n_evts = 0u;

    pthread_mutex_lock(&eng->mu);
    if (generation_id != eng->generation_id ||
        eng->state != Q4_DUPLEX_STATE_PAUSE_SPECULATE ||
        atomic_load_explicit(&eng->abort_flag, memory_order_acquire)) {
        eng->stats.stale_drops++;
        pthread_mutex_unlock(&eng->mu);
        return Q4_DUPLEX_ERR_STALE_GEN;
    }
    eng->spec_llm_done = true;
    eng->stats.spec_tts_holds++;
    duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_SPEC_TTS_CLAUSE1_HOLD,
                     eng->state, eng->state, generation_id,
                     eng->stats.last_eot_prob, eng->stats.last_vad_prob,
                     eng->ring_len, eng->hold_len, 0.0, clause1_utf8);
    pthread_mutex_unlock(&eng->mu);

    duplex_dispatch_evts_unlocked(eng, evts, n_evts);
    return Q4_DUPLEX_OK;
}

int q4_duplex_push_held_tts_pcm16(q4_duplex_engine_t *eng,
                                  uint64_t generation_id,
                                  const int16_t *pcm16,
                                  size_t n_samples,
                                  bool is_final) {
    if (!eng || (n_samples > 0u && !pcm16)) return Q4_DUPLEX_ERR_ARG;

    pthread_mutex_lock(&eng->mu);
    if (generation_id != eng->generation_id ||
        atomic_load_explicit(&eng->abort_flag, memory_order_acquire)) {
        eng->stats.stale_drops++;
        pthread_mutex_unlock(&eng->mu);
        return Q4_DUPLEX_ERR_STALE_GEN;
    }

    if (eng->state == Q4_DUPLEX_STATE_PAUSE_SPECULATE) {
        /* Strictly hold silently — ZERO audio leakage prior to COMMIT_SPEAK! */
        if (n_samples > 0u && eng->hold_len < eng->hold_cap) {
            const size_t avail = eng->hold_cap - eng->hold_len;
            const size_t copy_n = (n_samples < avail) ? n_samples : avail;
            memcpy(eng->hold_buf + eng->hold_len, pcm16, copy_n * sizeof(int16_t));
            eng->hold_len += copy_n;
        }
        if (is_final) eng->hold_is_final = true;
        pthread_mutex_unlock(&eng->mu);
        return Q4_DUPLEX_OK;
    }

    if (eng->state == Q4_DUPLEX_STATE_COMMIT_SPEAK) {
        bool own_drain = false;
        if (n_samples > 0u && eng->cfg.playback_cb != NULL) {
            const int rc = duplex_pb_enqueue_locked(eng, generation_id, pcm16, n_samples, is_final);
            if (rc != Q4_DUPLEX_OK) {
                pthread_mutex_unlock(&eng->mu);
                return rc;
            }
            if (!eng->pb_draining) {
                eng->pb_draining = true;
                own_drain        = true;
            }
        }
        pthread_mutex_unlock(&eng->mu);

        if (own_drain) {
            duplex_drain_pb_fifo_owned(eng);
        }
        return Q4_DUPLEX_OK;
    }

    eng->stats.stale_drops++;
    pthread_mutex_unlock(&eng->mu);
    return Q4_DUPLEX_ERR_STALE_GEN;
}

int q4_duplex_notify_playback_complete(q4_duplex_engine_t *eng, uint64_t generation_id) {
    if (!eng) return Q4_DUPLEX_ERR_ARG;
    q4_duplex_event_t evts[2];
    uint32_t n_evts = 0u;

    pthread_mutex_lock(&eng->mu);
    if (generation_id != eng->generation_id || eng->state != Q4_DUPLEX_STATE_COMMIT_SPEAK) {
        eng->stats.stale_drops++;
        pthread_mutex_unlock(&eng->mu);
        return Q4_DUPLEX_ERR_STALE_GEN;
    }
    const float prev_eot = eng->stats.last_eot_prob;
    duplex_hold_clear_locked(eng);
    duplex_pb_clear_locked(eng);
    duplex_ring_clear_locked(eng);
    eng->barge_speech_ms      = 0u;
    eng->barge_silence_ms     = 0u;
    eng->speak_rescore_acc_ms = 0u;
    eng->speak_scored_initial = false;
    eng->stats.last_eot_prob  = 0.0f;
    duplex_set_state_locked(eng, Q4_DUPLEX_STATE_IDLE);
    duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_STATE_CHANGE,
                     Q4_DUPLEX_STATE_COMMIT_SPEAK, Q4_DUPLEX_STATE_IDLE,
                     generation_id, prev_eot, eng->stats.last_vad_prob,
                     0u, 0u, 0.0, NULL);
    pthread_mutex_unlock(&eng->mu);

    duplex_dispatch_evts_unlocked(eng, evts, n_evts);
    return Q4_DUPLEX_OK;
}

int q4_duplex_trigger_barge_in(q4_duplex_engine_t *eng) {
    if (!eng) return Q4_DUPLEX_ERR_ARG;

    /* Set atomic abort flag IMMEDIATELY before acquiring mutex (sub-microsecond visibility!) */
    const uint64_t t0 = duplex_now_ns();
    atomic_store_explicit(&eng->abort_flag, true, memory_order_release);

    q4_duplex_event_t evts[4];
    uint32_t n_evts = 0u;

    pthread_mutex_lock(&eng->mu);
    const q4_duplex_state_t prev = eng->state;
    const uint64_t aborted_gen   = eng->generation_id;
    const size_t   discarded     = eng->hold_len;
    const float    prev_eot      = eng->stats.last_eot_prob;
    duplex_hold_clear_locked(eng);
    duplex_pb_clear_locked(eng);
    (void)duplex_bump_gen_locked(eng);
    eng->silence_ms           = 0u;
    eng->spec_elapsed_ms      = 0u;
    eng->rescore_acc_ms       = 0u;
    eng->speak_rescore_acc_ms = 0u;
    eng->speak_scored_initial = false;
    eng->barge_speech_ms      = 0u;
    eng->barge_silence_ms     = 0u;
    eng->spec_asr_done        = false;
    eng->spec_llm_done        = false;
    eng->stats.last_eot_prob  = 0.0f;
    eng->stats.aborted        = true;
    eng->stats.barge_ins++;
    eng->stats.held_samples_discarded += discarded;

    const double barge_ms = (double)(duplex_now_ns() - t0) * 1e-6;
    eng->stats.last_barge_in_latency_ms = barge_ms;
    if (barge_ms > eng->stats.max_barge_in_latency_ms) {
        eng->stats.max_barge_in_latency_ms = barge_ms;
    }

    duplex_set_state_locked(eng, Q4_DUPLEX_STATE_BARGE_IN);
    duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_STATE_CHANGE,
                     prev, Q4_DUPLEX_STATE_BARGE_IN, aborted_gen,
                     prev_eot, eng->stats.last_vad_prob,
                     eng->ring_len, discarded, barge_ms, NULL);
    duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_INSTANT_BARGE_IN_ABORT,
                     prev, Q4_DUPLEX_STATE_BARGE_IN, aborted_gen,
                     prev_eot, eng->stats.last_vad_prob,
                     eng->ring_len, discarded, barge_ms, NULL);

    duplex_set_state_locked(eng, Q4_DUPLEX_STATE_IDLE);
    duplex_queue_evt(evts, &n_evts, Q4_DUPLEX_EVT_STATE_CHANGE,
                     Q4_DUPLEX_STATE_BARGE_IN, Q4_DUPLEX_STATE_IDLE, eng->generation_id,
                     0.0f, eng->stats.last_vad_prob,
                     0u, 0u, 0.0, NULL);
    pthread_mutex_unlock(&eng->mu);

    duplex_dispatch_evts_unlocked(eng, evts, n_evts);
    return Q4_DUPLEX_OK;
}

bool q4_duplex_is_aborted(const q4_duplex_engine_t *eng) {
    if (!eng) return false;
    return atomic_load_explicit(&eng->abort_flag, memory_order_acquire);
}

const _Atomic bool *q4_duplex_abort_flag_ptr(const q4_duplex_engine_t *eng) {
    return eng ? &eng->abort_flag : NULL;
}

q4_duplex_state_t q4_duplex_get_state(const q4_duplex_engine_t *eng) {
    if (!eng) return Q4_DUPLEX_STATE_IDLE;
    return (q4_duplex_state_t)atomic_load_explicit(&eng->state_atomic, memory_order_acquire);
}

uint64_t q4_duplex_get_generation(const q4_duplex_engine_t *eng) {
    if (!eng) return 0ULL;
    return atomic_load_explicit(&eng->gen_atomic, memory_order_acquire);
}

void q4_duplex_get_stats(const q4_duplex_engine_t *eng, q4_duplex_stats_t *out_stats) {
    if (!eng || !out_stats) return;
    /* Safe mutex lock via const-cast for read snapshot */
    q4_duplex_engine_t *m = (q4_duplex_engine_t *)eng;
    pthread_mutex_lock(&m->mu);
    *out_stats = m->stats;
    out_stats->aborted = atomic_load_explicit(&m->abort_flag, memory_order_acquire);
    pthread_mutex_unlock(&m->mu);
}

const char *q4_duplex_state_name(q4_duplex_state_t st) {
    switch (st) {
        case Q4_DUPLEX_STATE_IDLE:            return "IDLE";
        case Q4_DUPLEX_STATE_SPEAKING:        return "SPEAKING";
        case Q4_DUPLEX_STATE_PAUSE_SPECULATE: return "PAUSE_SPECULATE";
        case Q4_DUPLEX_STATE_COMMIT_SPEAK:    return "COMMIT_SPEAK";
        case Q4_DUPLEX_STATE_CANCEL_CONTINUE: return "CANCEL_CONTINUE";
        case Q4_DUPLEX_STATE_BARGE_IN:        return "BARGE_IN";
        default:                              return "UNKNOWN";
    }
}

const char *q4_duplex_event_name(q4_duplex_event_kind_t evt) {
    switch (evt) {
        case Q4_DUPLEX_EVT_STATE_CHANGE:             return "STATE_CHANGE";
        case Q4_DUPLEX_EVT_SPEC_ASR_TRIGGER:         return "SPEC_ASR_TRIGGER";
        case Q4_DUPLEX_EVT_SPEC_LLM_PREFILL_TRIGGER: return "SPEC_LLM_PREFILL_TRIGGER";
        case Q4_DUPLEX_EVT_SPEC_TTS_CLAUSE1_HOLD:    return "SPEC_TTS_CLAUSE1_HOLD";
        case Q4_DUPLEX_EVT_COMMIT_PLAYBACK:          return "COMMIT_PLAYBACK";
        case Q4_DUPLEX_EVT_CANCEL_SPECULATION:       return "CANCEL_SPECULATION";
        case Q4_DUPLEX_EVT_INSTANT_BARGE_IN_ABORT:   return "INSTANT_BARGE_IN_ABORT";
        default:                                     return "UNKNOWN";
    }
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
