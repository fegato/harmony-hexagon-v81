/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_audio_cli.c — Standalone CLI for Harmony V8 Bare-Metal Offline Audio Superstack
 *                  (Qwen3-ASR / Cohere-ASR2 + Supertonic-3 44.1 kHz / Audar / SILMA TTS
 *                   + Smart Turn v3 INT8 + Eager Full-Duplex Turn-Taking)
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"
#include "q4_tts_supertonic3.h"
#include "q4_eager_duplex.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage:\n"
        "  %s --asr <asr.q4aud> --wav <in.wav> [--lang auto|ar|en] [--threads N]\n"
        "  %s --tts <tts.q4aud> --text <utf8> (--out|--out-wav) <out.wav>\n"
        "       [--tts-lang <lang>] [--tts-style <M1..M5|F1..F5>] [--tts-steps <N>] [--tts-speed <f>]\n"
        "       [--out-sr <Hz>] [--stream] [--text2 <utf8> --out2 <out2.wav> [--lang2 <hint>]]\n"
        "       [--lang <hint>] [--speed <f>] [--steps <N>] [--midpoint] [--threads N]\n"
        "  %s --smart-turn <model.q4st> --wav <in.wav> [--eot-thresh 0.50] [--threads N]\n"
        "  %s --duplex-sim [--smart-turn <model.q4st>] [--wav <in.wav>] [--lang auto|ar|en] [--threads N]\n"
        "  %s --caps [--asr <model>] [--tts <model>] [--smart-turn <model>]\n",
        prog, prog, prog, prog, prog);
}

typedef struct cli_stream_acc_s {
    int16_t *pcm;
    size_t   len;
    size_t   cap;
    uint32_t chunks;
    uint32_t sr;
} cli_stream_acc_t;

static bool cli_stream_cb(const int16_t *pcm16,
                          size_t n_samples,
                          uint32_t sample_rate,
                          bool is_final,
                          void *user) {
    (void)is_final;
    cli_stream_acc_t *acc = (cli_stream_acc_t *)user;
    acc->chunks++;
    acc->sr = sample_rate;
    if (acc->len + n_samples > acc->cap) {
        size_t ncap = (acc->cap == 0u) ? 8192u : acc->cap * 2u;
        while (ncap < acc->len + n_samples) ncap *= 2u;
        int16_t *nb = (int16_t *)realloc(acc->pcm, ncap * sizeof(int16_t));
        if (!nb) return false;
        acc->pcm = nb;
        acc->cap = ncap;
    }
    memcpy(acc->pcm + acc->len, pcm16, n_samples * sizeof(int16_t));
    acc->len += n_samples;
    return true;
}

static void cli_build_tts_hint(const char *lang, const char *style, char *out, size_t cap) {
    const char *l = (lang && lang[0]) ? lang : "auto";
    if (style && style[0] && strstr(l, "voice=") == NULL && strstr(l, "style=") == NULL) {
        snprintf(out, cap, "%s;style=%s", l, style);
    } else {
        snprintf(out, cap, "%s", l);
    }
}

static int cli_write_pcm16_wav(const char *path, const int16_t *pcm16, size_t n_samples, uint32_t sr) {
    if (!path || !pcm16 || n_samples == 0u || sr == 0u) return Q4_AUD_ERR_ARG;
    float *f = (float *)malloc(n_samples * sizeof(float));
    if (!f) return Q4_AUD_ERR_OOM;
    const float inv = 1.0f / 32768.0f;
    for (size_t i = 0u; i < n_samples; i++) f[i] = (float)pcm16[i] * inv;
    int rc = q4_aud_wav_write_pcm16(path, f, n_samples, sr);
    free(f);
    return rc;
}

typedef struct cli_duplex_obs_s {
    q4_duplex_engine_t *eng;
    uint64_t            events;
    uint64_t            spec_triggers;
    uint64_t            commits;
    uint64_t            cancels;
    uint64_t            barge_ins;
    size_t              playback_samples;
    bool                auto_feed_spec;
} cli_duplex_obs_t;

static void cli_duplex_event_cb(const q4_duplex_event_t *evt, void *user) {
    cli_duplex_obs_t *obs = (cli_duplex_obs_t *)user;
    if (!obs || !evt) return;
    obs->events++;
    if (evt->kind == Q4_DUPLEX_EVT_SPEC_ASR_TRIGGER)       obs->spec_triggers++;
    if (evt->kind == Q4_DUPLEX_EVT_COMMIT_PLAYBACK)        obs->commits++;
    if (evt->kind == Q4_DUPLEX_EVT_CANCEL_SPECULATION)     obs->cancels++;
    if (evt->kind == Q4_DUPLEX_EVT_INSTANT_BARGE_IN_ABORT) obs->barge_ins++;
    printf("[duplex-evt] kind=%s state=%s->%s gen=%llu eot=%.3f vad=%.3f turn_samp=%zu held=%zu barge_ms=%.2f\n",
           q4_duplex_event_name(evt->kind),
           q4_duplex_state_name(evt->prev_state),
           q4_duplex_state_name(evt->new_state),
           (unsigned long long)evt->generation_id,
           evt->eot_prob,
           evt->vad_prob,
           evt->turn_audio_samples,
           evt->held_pcm16_samples,
           evt->barge_in_latency_ms);
}

static void cli_duplex_playback_cb(const int16_t *pcm16,
                                   size_t n_samples,
                                   uint32_t sample_rate,
                                   uint64_t generation_id,
                                   bool is_final,
                                   void *user) {
    (void)pcm16;
    (void)sample_rate;
    (void)generation_id;
    (void)is_final;
    cli_duplex_obs_t *obs = (cli_duplex_obs_t *)user;
    if (obs) obs->playback_samples += n_samples;
}

static void cli_gen_speech_10ms(int16_t *dst, size_t n, uint64_t offset) {
    for (size_t i = 0u; i < n; i++) {
        const double t = (double)(offset + i) / 16000.0;
        const double v = 0.35 * (0.50 * sin(2.0 * M_PI * 300.0 * t)
                               + 0.30 * sin(2.0 * M_PI * 760.0 * t)
                               + 0.20 * sin(2.0 * M_PI * 1480.0 * t));
        long q = lrint(v * 32767.0);
        if (q >  32767L) q =  32767L;
        if (q < -32768L) q = -32768L;
        dst[i] = (int16_t)q;
    }
}

static int cli_run_duplex_sim(q4_smart_turn_ctx_t *st_ctx,
                              const char *wav_in,
                              const char *lang_hint) {
    q4_duplex_lang_profile_t lp = Q4_DUPLEX_LANG_DEFAULT;
    if (lang_hint && strncmp(lang_hint, "ar", 2) == 0)      lp = Q4_DUPLEX_LANG_ARABIC;
    else if (lang_hint && strncmp(lang_hint, "en", 2) == 0) lp = Q4_DUPLEX_LANG_ENGLISH;

    cli_duplex_obs_t obs;
    memset(&obs, 0, sizeof(obs));

    q4_duplex_cfg_t dcfg;
    q4_duplex_cfg_default(&dcfg, lp);
    dcfg.smart_turn_ctx     = st_ctx;
    dcfg.auto_cascade_spec  = true;
    dcfg.event_cb           = cli_duplex_event_cb;
    dcfg.playback_cb        = cli_duplex_playback_cb;
    dcfg.user               = &obs;

    q4_duplex_engine_t *deng = NULL;
    int rc = q4_duplex_create(&dcfg, &deng);
    if (rc != Q4_DUPLEX_OK || !deng) {
        fprintf(stderr, "[q4-audio] q4_duplex_create failed (rc=%d)\n", rc);
        return 1;
    }
    obs.eng = deng;

    if (wav_in && wav_in[0]) {
        q4_aud_wav_t wav;
        int wrc = q4_aud_wav_read_mono(wav_in, &wav);
        if (wrc != Q4_AUD_OK || !wav.samples) {
            fprintf(stderr, "[q4-audio] failed reading --wav %s (rc=%d)\n", wav_in, wrc);
            q4_duplex_destroy(deng);
            return 1;
        }
        float *pcm16k = wav.samples;
        size_t n16k   = wav.n_samples;
        if (wav.sample_rate != 16000u) {
            float *rs = NULL;
            size_t rn = 0u;
            int rrc = q4_aud_resample_linear(wav.samples, wav.n_samples, wav.sample_rate, 16000u, &rs, &rn);
            free(wav.samples);
            if (rrc != Q4_AUD_OK || !rs) {
                fprintf(stderr, "[q4-audio] resample to 16 kHz failed (rc=%d)\n", rrc);
                q4_duplex_destroy(deng);
                return 1;
            }
            pcm16k = rs;
            n16k   = rn;
        }
        const size_t hop = 160u; /* 10 ms @ 16 kHz */
        for (size_t off = 0u; off < n16k; off += hop) {
            const size_t take = (n16k - off < hop) ? (n16k - off) : hop;
            (void)q4_duplex_push_audio_f32(deng, pcm16k + off, take, 16000u);
        }
        free(pcm16k);
    } else {
        /* Deterministic 2-scenario eager full-duplex simulation:
         *   A: speech (400 ms) -> pause (240 ms) -> eager speculate -> resume speech (160 ms) -> cancel
         *   B: silence (950 ms) -> commit -> simulated held playback -> user barge-in (180 ms) */
        int16_t sp[160];
        int16_t sil[160];
        memset(sil, 0, sizeof(sil));
        uint64_t samp_off = 0u;

        /* Scenario A: speech -> pause speculate -> hold Clause-1 -> resume speech cancel */
        for (int f = 0; f < 40; f++) {
            cli_gen_speech_10ms(sp, 160u, samp_off);
            samp_off += 160u;
            (void)q4_duplex_push_audio_pcm16(deng, sp, 160u, 16000u);
        }
        for (int f = 0; f < 60 && q4_duplex_get_state(deng) != Q4_DUPLEX_STATE_PAUSE_SPECULATE; f++) {
            (void)q4_duplex_push_audio_pcm16(deng, sil, 160u, 16000u);
        }
        if (q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_PAUSE_SPECULATE) {
            const uint64_t g = q4_duplex_get_generation(deng);
            int16_t clause1[480];
            for (size_t i = 0u; i < 480u; i++) clause1[i] = (int16_t)(1000 * ((i & 1u) ? 1 : -1));
            (void)q4_duplex_push_held_tts_pcm16(deng, g, clause1, 480u, false);
        }
        /* Resume user speech => triggers CANCEL_SPECULATION with zero audio leakage */
        for (int f = 0; f < 20; f++) {
            cli_gen_speech_10ms(sp, 160u, samp_off);
            samp_off += 160u;
            (void)q4_duplex_push_audio_pcm16(deng, sp, 160u, 16000u);
        }
        /* Scenario B: sustained pause -> COMMIT_SPEAK -> playback -> barge-in abort */
        for (int f = 0; f < 95; f++) {
            (void)q4_duplex_push_audio_pcm16(deng, sil, 160u, 16000u);
            if (q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_COMMIT_SPEAK) break;
        }
        if (q4_duplex_get_state(deng) == Q4_DUPLEX_STATE_COMMIT_SPEAK) {
            const uint64_t g = q4_duplex_get_generation(deng);
            int16_t chunk[480];
            for (size_t i = 0u; i < 480u; i++) chunk[i] = (int16_t)(1200 * ((i & 1u) ? 1 : -1));
            (void)q4_duplex_push_held_tts_pcm16(deng, g, chunk, 480u, false);
        }
        for (int f = 0; f < 20; f++) {
            cli_gen_speech_10ms(sp, 160u, samp_off);
            samp_off += 160u;
            (void)q4_duplex_push_audio_pcm16(deng, sp, 160u, 16000u);
        }
    }

    q4_duplex_stats_t dst;
    q4_duplex_get_stats(deng, &dst);
    printf("duplex_sim ok state=%s gen=%llu frames=%llu spec=%llu commits=%llu cancels=%llu "
           "barge_ins=%llu discarded=%zu playback=%zu last_eot=%.3f smart_turn=%s\n",
           q4_duplex_state_name(dst.state),
           (unsigned long long)dst.generation_id,
           (unsigned long long)dst.frames_processed,
           (unsigned long long)dst.spec_triggers,
           (unsigned long long)dst.commits,
           (unsigned long long)dst.cancellations,
           (unsigned long long)dst.barge_ins,
           dst.held_samples_discarded,
           dst.playback_samples_emitted,
           dst.last_eot_prob,
           st_ctx ? "live_q4st" : "vad_fallback");

    q4_duplex_destroy(deng);
    return 0;
}

int main(int argc, char **argv) {
    const char *asr_path        = NULL;
    const char *tts_path        = NULL;
    const char *smart_turn_path = NULL;
    const char *wav_in          = NULL;
    const char *text_in         = NULL;
    const char *wav_out         = NULL;
    const char *text_in2        = NULL;
    const char *wav_out2        = NULL;
    const char *lang_hint       = "auto";
    const char *lang_hint2      = NULL;
    const char *tts_style       = NULL;
    float       speed           = 1.0f;
    bool        speed_set       = false;
    uint32_t    steps           = 16u;
    bool        steps_set       = false;
    uint32_t    out_sr          = 0u;
    float       eot_thresh      = 0.50f;
    int         threads         = 4;
    bool        verify          = true;
    bool        midpoint        = false;
    bool        stream_mode     = false;
    bool        duplex_sim      = false;
    bool        show_caps       = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--asr") == 0 && i + 1 < argc) {
            asr_path = argv[++i];
        } else if (strcmp(argv[i], "--tts") == 0 && i + 1 < argc) {
            tts_path = argv[++i];
        } else if (strcmp(argv[i], "--smart-turn") == 0 && i + 1 < argc) {
            smart_turn_path = argv[++i];
        } else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) {
            wav_in = argv[++i];
        } else if (strcmp(argv[i], "--text") == 0 && i + 1 < argc) {
            text_in = argv[++i];
        } else if ((strcmp(argv[i], "--out") == 0 || strcmp(argv[i], "--out-wav") == 0) && i + 1 < argc) {
            wav_out = argv[++i];
        } else if (strcmp(argv[i], "--text2") == 0 && i + 1 < argc) {
            text_in2 = argv[++i];
        } else if (strcmp(argv[i], "--out2") == 0 && i + 1 < argc) {
            wav_out2 = argv[++i];
        } else if ((strcmp(argv[i], "--lang") == 0 || strcmp(argv[i], "--tts-lang") == 0) && i + 1 < argc) {
            lang_hint = argv[++i];
        } else if (strcmp(argv[i], "--lang2") == 0 && i + 1 < argc) {
            lang_hint2 = argv[++i];
        } else if ((strcmp(argv[i], "--tts-style") == 0 || strcmp(argv[i], "--tts-voice") == 0) && i + 1 < argc) {
            tts_style = argv[++i];
        } else if ((strcmp(argv[i], "--speed") == 0 || strcmp(argv[i], "--tts-speed") == 0) && i + 1 < argc) {
            speed = strtof(argv[++i], NULL);
            speed_set = true;
        } else if ((strcmp(argv[i], "--steps") == 0 || strcmp(argv[i], "--tts-steps") == 0) && i + 1 < argc) {
            steps = (uint32_t)strtoul(argv[++i], NULL, 10);
            steps_set = true;
        } else if (strcmp(argv[i], "--out-sr") == 0 && i + 1 < argc) {
            out_sr = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--eot-thresh") == 0 && i + 1 < argc) {
            eot_thresh = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--midpoint") == 0) {
            midpoint = true;
        } else if (strcmp(argv[i], "--stream") == 0) {
            stream_mode = true;
        } else if (strcmp(argv[i], "--duplex-sim") == 0) {
            duplex_sim = true;
        } else if (strcmp(argv[i], "--no-verify") == 0) {
            verify = false;
        } else if (strcmp(argv[i], "--caps") == 0) {
            show_caps = true;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (!show_caps && !asr_path && !tts_path && !smart_turn_path && !duplex_sim) {
        print_usage(argv[0]);
        return 2;
    }

    q4_smart_turn_ctx_t *st_ctx = NULL;
    char err[256] = {0};
    if (smart_turn_path && smart_turn_path[0]) {
        int strc = q4_smart_turn_open(smart_turn_path, verify, threads, &st_ctx, err, sizeof(err));
        if (strc != Q4_DUPLEX_OK || !st_ctx) {
            fprintf(stderr, "[q4-audio] smart-turn open failed (rc=%d): %s\n", strc, err);
            return 1;
        }
    }

    q4_audio_engine_t *eng = NULL;
    if (show_caps || asr_path || tts_path) {
        int rc = q4_audio_engine_open(asr_path, tts_path, verify, threads, &eng, err, sizeof(err));
        if (rc != Q4_AUD_OK) {
            fprintf(stderr, "[q4-audio] open failed (rc=%d): %s\n", rc, err);
            q4_smart_turn_close(st_ctx);
            return 1;
        }
    }

    if (show_caps && eng) {
        char caps[1536];
        if (q4_audio_engine_get_capabilities_json(eng, caps, sizeof(caps)) == Q4_AUD_OK) {
            printf("%s\n", caps);
        }
        if (st_ctx) {
            q4_smart_turn_geom_t sg;
            if (q4_smart_turn_get_geom(st_ctx, &sg)) {
                printf("{\"smart_turn_loaded\":true,\"sample_rate\":%u,\"n_mel_bins\":%u,"
                       "\"n_layers\":%u,\"d_model\":%u,\"max_audio_sec\":%u}\n",
                       sg.sample_rate, sg.n_mel_bins, sg.n_layers, sg.d_model, sg.max_audio_sec);
            }
        }
    }

    if (asr_path && wav_in && eng) {
        q4_asr_result_t res;
        int rc = q4_asr_transcribe_wav(eng->asr, wav_in, lang_hint, &res);
        if (rc != Q4_AUD_OK) {
            fprintf(stderr, "[q4-audio] transcribe failed (rc=%d)\n", rc);
            q4_audio_engine_close(eng);
            q4_smart_turn_close(st_ctx);
            return 1;
        }
        printf("language=%s audio_sec=%.3f elapsed_ms=%.2f rtf=%.4f tokens=%u segments=%u\n%s\n",
               res.language, res.audio_sec, res.elapsed_ms, res.rtf, res.n_tokens,
               res.n_segments, res.text ? res.text : "");
        q4_asr_result_free(&res);
    }

    if (tts_path && text_in && eng && eng->tts) {
        const bool is_st3 = (q4_tts_get_model_kind(eng->tts) == (uint32_t)Q4_AUD_MODEL_SUPERTONIC3);
        const uint32_t eff_steps = steps_set ? steps : (is_st3 ? 0u : 16u);
        const float    eff_speed = speed_set ? speed : (is_st3 ? 0.0f : 1.0f);
        char hint[128];
        cli_build_tts_hint(lang_hint, tts_style, hint, sizeof(hint));
        q4_tts_stats_t st;
        memset(&st, 0, sizeof(st));
        int rc = Q4_AUD_OK;

        if (stream_mode) {
            cli_stream_acc_t acc;
            memset(&acc, 0, sizeof(acc));
            rc = q4_tts_synthesize_pcm16_stream(eng->tts, text_in, hint, eff_speed,
                                                eff_steps, midpoint, out_sr,
                                                cli_stream_cb, &acc, &st);
            if (rc == Q4_AUD_OK && wav_out && acc.pcm && acc.len > 0u) {
                rc = cli_write_pcm16_wav(wav_out, acc.pcm, acc.len, acc.sr ? acc.sr : st.sample_rate);
            }
            if (rc != Q4_AUD_OK) {
                free(acc.pcm);
                fprintf(stderr, "[q4-audio] stream synthesize failed (rc=%d)\n", rc);
                q4_audio_engine_close(eng);
                q4_smart_turn_close(st_ctx);
                return 1;
            }
            printf("ok_stream model=%s out=%s sr=%u chunks=%u samples=%zu steps=%u audio_sec=%.3f elapsed_ms=%.2f rtf=%.4f\n",
                   q4_tts_model_name(eng->tts), wav_out ? wav_out : "(none)",
                   acc.sr ? acc.sr : st.sample_rate, acc.chunks, acc.len,
                   st.n_steps, st.audio_sec, st.elapsed_ms, st.rtf);
            free(acc.pcm);
        } else if (wav_out && out_sr >= 8000u) {
            int16_t *pcm16 = NULL;
            size_t n_pcm = 0u;
            uint32_t actual_sr = 0u;
            rc = q4_tts_synthesize_pcm16(eng->tts, text_in, hint, eff_speed,
                                         eff_steps, midpoint, out_sr,
                                         &pcm16, &n_pcm, &actual_sr, &st);
            if (rc == Q4_AUD_OK) {
                rc = cli_write_pcm16_wav(wav_out, pcm16, n_pcm, actual_sr);
            }
            free(pcm16);
            if (rc != Q4_AUD_OK) {
                fprintf(stderr, "[q4-audio] synthesize failed (rc=%d)\n", rc);
                q4_audio_engine_close(eng);
                q4_smart_turn_close(st_ctx);
                return 1;
            }
            printf("ok out=%s model=%s sr=%u frames=%u steps=%u audio_sec=%.3f elapsed_ms=%.2f rtf=%.4f\n",
                   wav_out, q4_tts_model_name(eng->tts), st.sample_rate, st.n_frames, st.n_steps,
                   st.audio_sec, st.elapsed_ms, st.rtf);
        } else if (wav_out) {
            rc = q4_tts_synthesize_to_wav(eng->tts, text_in, hint, wav_out,
                                          eff_speed, eff_steps, midpoint, &st);
            if (rc != Q4_AUD_OK) {
                fprintf(stderr, "[q4-audio] synthesize failed (rc=%d)\n", rc);
                q4_audio_engine_close(eng);
                q4_smart_turn_close(st_ctx);
                return 1;
            }
            printf("ok out=%s model=%s sr=%u frames=%u steps=%u audio_sec=%.3f elapsed_ms=%.2f rtf=%.4f\n",
                   wav_out, q4_tts_model_name(eng->tts), st.sample_rate, st.n_frames, st.n_steps,
                   st.audio_sec, st.elapsed_ms, st.rtf);
        }
    }

    if (tts_path && text_in2 && wav_out2 && eng && eng->tts) {
        const bool is_st3 = (q4_tts_get_model_kind(eng->tts) == (uint32_t)Q4_AUD_MODEL_SUPERTONIC3);
        const uint32_t eff_steps = steps_set ? steps : (is_st3 ? 0u : 16u);
        const float    eff_speed = speed_set ? speed : (is_st3 ? 0.0f : 1.0f);
        char hint2[128];
        cli_build_tts_hint(lang_hint2 ? lang_hint2 : lang_hint, tts_style, hint2, sizeof(hint2));
        q4_tts_stats_t st2;
        int rc = q4_tts_synthesize_to_wav(eng->tts, text_in2, hint2, wav_out2,
                                          eff_speed, eff_steps, midpoint, &st2);
        if (rc != Q4_AUD_OK) {
            fprintf(stderr, "[q4-audio] synthesize2 failed (rc=%d)\n", rc);
            q4_audio_engine_close(eng);
            q4_smart_turn_close(st_ctx);
            return 1;
        }
        printf("ok2 out=%s model=%s sr=%u frames=%u steps=%u audio_sec=%.3f elapsed_ms=%.2f rtf=%.4f\n",
               wav_out2, q4_tts_model_name(eng->tts), st2.sample_rate, st2.n_frames, st2.n_steps,
               st2.audio_sec, st2.elapsed_ms, st2.rtf);
    }

    if (st_ctx && wav_in && !duplex_sim) {
        q4_aud_wav_t wav;
        int wrc = q4_aud_wav_read_mono(wav_in, &wav);
        if (wrc != Q4_AUD_OK || !wav.samples) {
            fprintf(stderr, "[q4-audio] smart-turn read wav failed (rc=%d)\n", wrc);
            q4_audio_engine_close(eng);
            q4_smart_turn_close(st_ctx);
            return 1;
        }
        float *pcm16k = wav.samples;
        size_t n16k   = wav.n_samples;
        if (wav.sample_rate != 16000u) {
            float *rs = NULL;
            size_t rn = 0u;
            int rrc = q4_aud_resample_linear(wav.samples, wav.n_samples, wav.sample_rate, 16000u, &rs, &rn);
            free(wav.samples);
            if (rrc != Q4_AUD_OK || !rs) {
                fprintf(stderr, "[q4-audio] smart-turn resample failed (rc=%d)\n", rrc);
                q4_audio_engine_close(eng);
                q4_smart_turn_close(st_ctx);
                return 1;
            }
            pcm16k = rs;
            n16k   = rn;
        }
        q4_smart_turn_result_t sres;
        int src = q4_smart_turn_score_f32(st_ctx, pcm16k, n16k, eot_thresh, &sres);
        free(pcm16k);
        if (src != Q4_DUPLEX_OK) {
            fprintf(stderr, "[q4-audio] smart-turn predict failed (rc=%d)\n", src);
            q4_audio_engine_close(eng);
            q4_smart_turn_close(st_ctx);
            return 1;
        }
        printf("smart_turn eot_prob=%.6f is_complete=%d thresh=%.2f frames=%u mel_ms=%.2f infer_ms=%.2f total_ms=%.2f\n",
               sres.eot_prob, sres.is_complete ? 1 : 0, eot_thresh,
               sres.frames_used, sres.mel_ms, sres.infer_ms, sres.total_ms);
    }

    int exit_rc = 0;
    if (duplex_sim) {
        exit_rc = cli_run_duplex_sim(st_ctx, wav_in, lang_hint);
    }

    q4_audio_engine_close(eng);
    q4_smart_turn_close(st_ctx);
    return exit_rc;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
