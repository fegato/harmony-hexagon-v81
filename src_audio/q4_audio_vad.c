/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_audio_vad.c — Real-Time Zero-Allocation Dual-Band Spectral+Energy VAD
 *                  for Full-Duplex Barge-In (< 0.1 ms per 20 ms frame @ 16 kHz)
 *
 * Signal features per frame (single pass, 0 heap allocations):
 *   1. 1-pole DC blocker (removes microphone DC bias)
 *   2. 2nd-order Butterworth 300 Hz HPF + 3400 Hz LPF speech-formant bandpass
 *      -> dual-band energy ratio (in-band 300-3400 Hz vs total energy)
 *   3. Zero-crossing rate (rejects wideband static hiss / ultrasonic tones)
 *   4. Crest-factor + sustained onset hysteresis (~100 ms onset / ~240 ms hangover)
 *      -> rejects impulsive 1-2 frame mechanical clicks & coughs while triggering
 *         fast < 120 ms barge-in on real Arabic/English speech!
 *   5. Adaptive EMA noise-floor tracker with fast downward / slow upward tracking.
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"

#include <math.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void vad_update_biquads(q4_aud_vad_state_t *st, uint32_t sr) {
    if (sr < 8000u) sr = 16000u;
    if (sr > 96000u) sr = 48000u;
    if (st->sample_rate_cached == sr) return;

    const double fs = (double)sr;
    const double q  = 0.7071067811865475; /* 1 / sqrt(2) Butterworth */

    /* 2nd-order Butterworth High-Pass at 300 Hz */
    {
        const double fc = 300.0;
        const double w0 = 2.0 * M_PI * fc / fs;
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

    /* 2nd-order Butterworth Low-Pass at min(3400 Hz, 0.42 * fs) */
    {
        double fc = 3400.0;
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
    st->sample_rate_cached = sr;
}

void q4_vad_init(q4_aud_vad_state_t *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->noise_floor_rms    = 0.004f;
    st->noise_floor_speech = 0.003f;
    st->min_win_rms        = 1.0f;
    st->initialized        = true;
    vad_update_biquads(st, 16000u);
}

void q4_vad_reset(q4_aud_vad_state_t *st) {
    if (!st) return;
    const uint32_t prev_sr = st->sample_rate_cached;
    q4_vad_init(st);
    if (prev_sr >= 8000u) vad_update_biquads(st, prev_sr);
}

float q4_vad_step(q4_aud_vad_state_t *st,
                  const int16_t *pcm16,
                  size_t n_samples,
                  uint32_t sample_rate) {
    if (!st || !pcm16 || n_samples == 0u) return 0.0f;
    if (!st->initialized) q4_vad_init(st);
    if (sample_rate < 8000u) sample_rate = 16000u;
    if (sample_rate > 96000u) sample_rate = 48000u;
    vad_update_biquads(st, sample_rate);

    const float inv_s16 = 1.0f / 32768.0f;
    float dc_x1 = st->dc_x1;
    float dc_y1 = st->dc_y1;
    float hp_z1 = st->hp_z1, hp_z2 = st->hp_z2;
    float lp_z1 = st->lp_z1, lp_z2 = st->lp_z2;

    const float hb0 = st->hp_b0, hb1 = st->hp_b1, hb2 = st->hp_b2, ha1 = st->hp_a1, ha2 = st->hp_a2;
    const float lb0 = st->lp_b0, lb1 = st->lp_b1, lb2 = st->lp_b2, la1 = st->lp_a1, la2 = st->lp_a2;

    double e_tot    = 0.0;
    double e_speech = 0.0;
    double e_diff   = 0.0;
    float  peak_abs = 0.0f;
    uint32_t zc_cnt = 0u;
    float prev_dc   = dc_y1;

    /* Single zero-alloc pass over frame samples */
    for (size_t i = 0u; i < n_samples; i++) {
        const float x = (float)pcm16[i] * inv_s16;
        /* 1-pole DC blocker */
        const float x_dc = x - dc_x1 + 0.995f * dc_y1;
        dc_x1 = x;
        dc_y1 = x_dc;

        const float ax = fabsf(x_dc);
        if (ax > peak_abs) peak_abs = ax;
        if ((x_dc >= 0.0f) != (prev_dc >= 0.0f)) zc_cnt++;
        const float dx = x_dc - prev_dc;
        prev_dc = x_dc;

        e_tot  += (double)x_dc * (double)x_dc;
        e_diff += (double)dx * (double)dx;

        /* Direct Form II transposed: 300 Hz HPF -> 3400 Hz LPF
         * Inject -360 dB (1e-18) 2 kHz in-band anti-denormal offset into the IIR chain
         * so x86_64 CPUs without FTZ never hit subnormal microcode-assist stalls on silence. */
        const float x_bp = x_dc + (((i & 4u) != 0u) ? 1e-18f : -1e-18f);
        const float y_hp = hb0 * x_bp + hp_z1;
        hp_z1 = hb1 * x_bp - ha1 * y_hp + hp_z2;
        hp_z2 = hb2 * x_bp - ha2 * y_hp;

        const float y_bp = lb0 * y_hp + lp_z1;
        lp_z1 = lb1 * y_hp - la1 * y_bp + lp_z2;
        lp_z2 = lb2 * y_hp - la2 * y_bp;

        e_speech += (double)y_bp * (double)y_bp;
    }

    if (fabsf(dc_y1) < 1e-20f) dc_y1 = 0.0f;
    if (fabsf(hp_z1) < 1e-16f) hp_z1 = 0.0f;
    if (fabsf(hp_z2) < 1e-16f) hp_z2 = 0.0f;
    if (fabsf(lp_z1) < 1e-16f) lp_z1 = 0.0f;
    if (fabsf(lp_z2) < 1e-16f) lp_z2 = 0.0f;
    st->dc_x1 = dc_x1; st->dc_y1 = dc_y1;
    st->hp_z1 = hp_z1; st->hp_z2 = hp_z2;
    st->lp_z1 = lp_z1; st->lp_z2 = lp_z2;

    const float inv_n      = 1.0f / (float)n_samples;
    const float rms_tot    = sqrtf((float)(e_tot * (double)inv_n));
    const float rms_speech = sqrtf((float)(e_speech * (double)inv_n));
    const float band_ratio = (float)(e_speech / (e_tot + 1e-10));
    const float crest      = peak_abs / (rms_tot + 1e-7f);
    const float zcr_hz     = 0.5f * ((float)zc_cnt * inv_n) * (float)sample_rate;
    /* Spectral-flatness proxy: high-frequency roughness ratio (diff energy / total energy) */
    const float hf_rough   = (float)(e_diff / (e_tot + 1e-10));

    uint32_t frame_ms = (uint32_t)(((uint64_t)n_samples * 1000ULL) / (uint64_t)sample_rate);
    if (frame_ms == 0u) frame_ms = 1u;
    st->frame_count++;

    /* Stationary-floor & minimum-statistics tracker (prevents permanent speech latch
     * in steady > -42 dBFS ambient noise while preserving fast 100 ms speech onset). */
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
        if (rms_speech > st->noise_floor_speech && env_cv < 0.22f) {
            st->stationary_ms += frame_ms;
        } else if (st->stationary_ms > frame_ms * 2u) {
            st->stationary_ms -= frame_ms * 2u;
        } else {
            st->stationary_ms = 0u;
        }

        if (rms_speech < st->min_win_rms) st->min_win_rms = rms_speech;
        st->min_win_ms += frame_ms;
        if (st->min_win_ms >= 1500u) {
            if (st->min_win_rms > st->noise_floor_speech) {
                st->noise_floor_speech = 0.65f * st->noise_floor_speech + 0.35f * st->min_win_rms;
                if (st->noise_floor_speech > 0.15f) st->noise_floor_speech = 0.15f;
            }
            if (st->min_win_rms > st->noise_floor_rms) {
                st->noise_floor_rms = 0.65f * st->noise_floor_rms + 0.35f * st->min_win_rms;
                if (st->noise_floor_rms > 0.20f) st->noise_floor_rms = 0.20f;
            }
            st->min_win_rms = rms_speech;
            st->min_win_ms  = 0u;
        }

        if (st->stationary_ms >= 1400u) {
            st->noise_floor_speech = 0.94f * st->noise_floor_speech + 0.06f * rms_speech;
            st->noise_floor_rms    = 0.94f * st->noise_floor_rms    + 0.06f * rms_tot;
            if (st->noise_floor_speech > 0.15f) st->noise_floor_speech = 0.15f;
            if (st->noise_floor_rms > 0.20f)    st->noise_floor_rms    = 0.20f;
        }
    }

    /* Dynamic threshold above adaptive noise floor with quiet floor guard (-44 dBFS) */
    const float abs_min_rms = 0.008f;
    const float snr_thresh  = fmaxf(abs_min_rms, st->noise_floor_speech * 2.6f);
    const float snr_ratio   = rms_speech / (fmaxf(st->noise_floor_speech, 0.0025f));

    /* Frame speech candidate:
     *   - strong in-band 300-3400 Hz energy above adaptive noise floor
     *   - speech formant band concentration >= 0.30 (rejects 60 Hz hum & >4 kHz hiss)
     *   - crest < 8.5 (rejects sharp impulsive mechanical clicks/taps)
     *   - ZCR <= 4200 Hz & bounded high-freq roughness (rejects wideband static) */
    const bool is_candidate = (rms_speech > snr_thresh) &&
                              (band_ratio >= 0.30f) &&
                              (crest < 8.5f) &&
                              (zcr_hz >= 40.0f && zcr_hz <= 4200.0f) &&
                              (hf_rough < 2.2f);

    /* Update adaptive noise floor cleanly on non-speech frames (or very quiet frames) */
    if (!is_candidate && !st->in_speech) {
        const float alpha = (rms_speech < st->noise_floor_speech) ? 0.15f : 0.04f;
        st->noise_floor_rms    = (1.0f - alpha) * st->noise_floor_rms    + alpha * rms_tot;
        st->noise_floor_speech = (1.0f - alpha) * st->noise_floor_speech + alpha * rms_speech;
        if (st->noise_floor_rms < 0.001f)    st->noise_floor_rms    = 0.001f;
        if (st->noise_floor_speech < 0.001f) st->noise_floor_speech = 0.001f;
        if (st->noise_floor_rms > 0.20f)     st->noise_floor_rms    = 0.20f;
        if (st->noise_floor_speech > 0.15f)  st->noise_floor_speech = 0.15f;
    }

    /* Asymmetric hysteresis:
     *   - Onset: >= 100 ms sustained candidate speech -> latch in_speech = true (fast barge-in,
     *            immune to 20-60 ms impulsive clicks/coughs!)
     *   - Hangover: 240 ms smooth bridge across brief intra-word plosive gaps */
    const uint32_t k_onset_ms    = 100u;
    const uint32_t k_hangover_ms = 240u;

    if (is_candidate) {
        st->speech_onset_ms += frame_ms;
        if (st->speech_onset_ms >= k_onset_ms) {
            st->in_speech       = true;
            st->silence_hang_ms = k_hangover_ms;
        } else if (st->in_speech) {
            st->silence_hang_ms = k_hangover_ms;
        }
    } else {
        if (!st->in_speech) {
            /* Reset onset accumulator immediately on non-speech so isolated clicks never sum up */
            st->speech_onset_ms = 0u;
        } else {
            if (st->silence_hang_ms > frame_ms) {
                st->silence_hang_ms -= frame_ms;
            } else {
                st->silence_hang_ms = 0u;
                st->in_speech       = false;
                st->speech_onset_ms = 0u;
            }
        }
    }

    /* Map to well-calibrated probability in [0.0f, 1.0f] (>= 0.5f iff latched in_speech) */
    float target_prob = 0.0f;
    if (st->in_speech) {
        if (is_candidate) {
            float snr_db = 20.0f * log10f(fmaxf(snr_ratio, 1.0f));
            float p = 0.65f + 0.34f * fminf(snr_db / 24.0f, 1.0f);
            target_prob = fminf(fmaxf(p, 0.65f), 0.99f);
        } else {
            /* Smoothly decay within [0.52..0.72] during hangover */
            float frac = (float)st->silence_hang_ms / (float)k_hangover_ms;
            target_prob = 0.52f + 0.20f * frac;
        }
        st->smooth_prob = 0.35f * st->smooth_prob + 0.65f * target_prob;
        if (st->smooth_prob < 0.52f) st->smooth_prob = 0.52f;
    } else {
        if (is_candidate && st->speech_onset_ms > 0u) {
            float ramp = (float)st->speech_onset_ms / (float)k_onset_ms;
            target_prob = 0.38f * fminf(ramp, 1.0f);
        } else {
            target_prob = 0.0f;
        }
        st->smooth_prob = 0.45f * st->smooth_prob + 0.55f * target_prob;
        if (st->smooth_prob > 0.42f) st->smooth_prob = 0.42f;
    }

    if (st->smooth_prob < 0.0f) st->smooth_prob = 0.0f;
    if (st->smooth_prob > 1.0f) st->smooth_prob = 1.0f;
    return st->smooth_prob;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
