/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_audio_cli.c — Standalone CLI for Harmony Bare-Metal Offline Bilingual Audio Engine
 *                  (Qwen3-ASR-0.6B + SILMA TTS v1 + Vocos 24 kHz)
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage:\n"
        "  %s --asr <asr.q4aud> --wav <in.wav> [--lang auto|ar|en] [--threads N]\n"
        "  %s --tts <tts.q4aud> --text <utf8> --out <out.wav> [--text2 <utf8> --out2 <out2.wav> [--lang2 <hint>]] [--speed 1.0] [--steps 16] [--midpoint]\n"
        "  %s --caps [--asr <model>] [--tts <model>]\n",
        prog, prog, prog);
}

int main(int argc, char **argv) {
    const char *asr_path   = NULL;
    const char *tts_path   = NULL;
    const char *wav_in     = NULL;
    const char *text_in    = NULL;
    const char *wav_out    = NULL;
    const char *text_in2   = NULL;
    const char *wav_out2   = NULL;
    const char *lang_hint  = "auto";
    const char *lang_hint2 = NULL;
    float       speed      = 1.0f;
    uint32_t    steps      = 16u;
    int         threads    = 4;
    bool        verify     = true;
    bool        midpoint   = false;
    bool        show_caps  = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--asr") == 0 && i + 1 < argc) {
            asr_path = argv[++i];
        } else if (strcmp(argv[i], "--tts") == 0 && i + 1 < argc) {
            tts_path = argv[++i];
        } else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) {
            wav_in = argv[++i];
        } else if (strcmp(argv[i], "--text") == 0 && i + 1 < argc) {
            text_in = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            wav_out = argv[++i];
        } else if (strcmp(argv[i], "--text2") == 0 && i + 1 < argc) {
            text_in2 = argv[++i];
        } else if (strcmp(argv[i], "--out2") == 0 && i + 1 < argc) {
            wav_out2 = argv[++i];
        } else if (strcmp(argv[i], "--lang") == 0 && i + 1 < argc) {
            lang_hint = argv[++i];
        } else if (strcmp(argv[i], "--lang2") == 0 && i + 1 < argc) {
            lang_hint2 = argv[++i];
        } else if (strcmp(argv[i], "--speed") == 0 && i + 1 < argc) {
            speed = strtof(argv[++i], NULL);
        } else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            steps = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--midpoint") == 0) {
            midpoint = true;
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

    if (!show_caps && !asr_path && !tts_path) {
        print_usage(argv[0]);
        return 2;
    }

    q4_audio_engine_t *eng = NULL;
    char err[256] = {0};
    int rc = q4_audio_engine_open(asr_path, tts_path, verify, threads, &eng, err, sizeof(err));
    if (rc != Q4_AUD_OK) {
        fprintf(stderr, "[q4-audio] open failed (rc=%d): %s\n", rc, err);
        return 1;
    }

    if (show_caps) {
        char caps[1024];
        if (q4_audio_engine_get_capabilities_json(eng, caps, sizeof(caps)) == Q4_AUD_OK) {
            printf("%s\n", caps);
        }
    }

    if (asr_path && wav_in) {
        q4_asr_result_t res;
        rc = q4_asr_transcribe_wav(eng->asr, wav_in, lang_hint, &res);
        if (rc != Q4_AUD_OK) {
            fprintf(stderr, "[q4-audio] transcribe failed (rc=%d)\n", rc);
            q4_audio_engine_close(eng);
            return 1;
        }
        printf("language=%s audio_sec=%.3f elapsed_ms=%.2f rtf=%.4f tokens=%u segments=%u\n%s\n",
               res.language, res.audio_sec, res.elapsed_ms, res.rtf, res.n_tokens,
               res.n_segments, res.text ? res.text : "");
        q4_asr_result_free(&res);
    }

    if (tts_path && text_in && wav_out) {
        q4_tts_stats_t st;
        rc = q4_tts_synthesize_to_wav(eng->tts, text_in, lang_hint, wav_out,
                                      speed, steps, midpoint, &st);
        if (rc != Q4_AUD_OK) {
            fprintf(stderr, "[q4-audio] synthesize failed (rc=%d)\n", rc);
            q4_audio_engine_close(eng);
            return 1;
        }
        printf("ok out=%s sr=%u frames=%u steps=%u audio_sec=%.3f elapsed_ms=%.2f rtf=%.4f\n",
               wav_out, st.sample_rate, st.n_frames, st.n_steps,
               st.audio_sec, st.elapsed_ms, st.rtf);
    }

    if (tts_path && text_in2 && wav_out2) {
        q4_tts_stats_t st2;
        const char *lh2 = lang_hint2 ? lang_hint2 : lang_hint;
        rc = q4_tts_synthesize_to_wav(eng->tts, text_in2, lh2, wav_out2,
                                      speed, steps, midpoint, &st2);
        if (rc != Q4_AUD_OK) {
            fprintf(stderr, "[q4-audio] synthesize2 failed (rc=%d)\n", rc);
            q4_audio_engine_close(eng);
            return 1;
        }
        printf("ok2 out=%s sr=%u frames=%u steps=%u audio_sec=%.3f elapsed_ms=%.2f rtf=%.4f\n",
               wav_out2, st2.sample_rate, st2.n_frames, st2.n_steps,
               st2.audio_sec, st2.elapsed_ms, st2.rtf);
    }

    q4_audio_engine_close(eng);
    return 0;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
