/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_audio_jni.c — Android 16 (API 35, 16 KB PT_LOAD) Full-Duplex Play JNI Bridge
 *                  for libharmony_audio_engine.so
 *
 * Exact 11 frozen legacy JNI exports (`LEGACY_JNI_SIG_DIFF=0`) + 3 additive V8 Smart Turn v3
 * exports (14 total) for com.harmony.qwen4.service.HarmonyAudioNative:
 *   1.  nativeOpen(asrModelPath, ttsModelPath, nThreads): Long  [auto-detects Supertonic-3 kind=5, Audar=4, SILMA=2]
 *   2.  nativeClose(handle): Unit
 *   3.  nativeTranscribeWav(handle, wavPath, langHint): String (UTF-8 JSON)
 *   4.  nativeSynthesizeToWav(handle, text, langHint, outWavPath, speed): Int
 *   5.  nativeGetCapabilities(handle): String (UTF-8 JSON)
 *   6.  nativeVadStep(handle, pcm16, sampleRate): Float
 *   7.  nativeVadReset(handle): Unit
 *   8.  nativeTranscribePcm16(handle, pcm16, sampleRate, langHint): String (UTF-8 JSON)
 *   9.  nativeSynthesizePcm16(handle, text, langHint, speed, odeSteps, useMidpoint, outSampleRate): ShortArray?
 *   10. nativeSynthesizePcm16Streaming(handle, text, langHint, speed, odeSteps, useMidpoint, outSampleRate, callback): Int
 *   11. nativeTtsAbort(handle): Unit
 *   12. nativeSmartTurnLoad(modelPath, nThreads): Long          [V8 additive Smart Turn v3 Q4ST]
 *   13. nativeSmartTurnPredict(handle, pcm16, sampleRate, threshold): Float
 *   14. nativeSmartTurnUnload(handle): Unit
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"
#include "q4_eager_duplex.h"

#include <jni.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ANDROID__)
#include <android/log.h>
#define AUD_LOGI(...) __android_log_print(ANDROID_LOG_INFO,  "HarmonyAudio", __VA_ARGS__)
#define AUD_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "HarmonyAudio", __VA_ARGS__)
#else
#define AUD_LOGI(...) ((void)0)
#define AUD_LOGE(...) ((void)0)
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* Fallback static mutex-guarded VAD state when handle == 0 (pre-model-load barge-in VAD) */
static pthread_mutex_t    g_fallback_vad_mu = PTHREAD_MUTEX_INITIALIZER;
static q4_aud_vad_state_t g_fallback_vad;

/* Convert RFC 3629 UTF-8 -> UTF-16 jstring (handles 4-byte supplementary codepoints as
 * proper UTF-16 surrogate pairs and replaces invalid UTF-8 bytes with U+FFFD; avoids
 * JNI NewStringUTF Modified-UTF-8 crashes on emojis/supplementary characters). */
static jstring new_jstr_from_utf8(JNIEnv *env, const char *utf8) {
    if (!env) return NULL;
    if (!utf8 || utf8[0] == '\0') {
        jchar empty = 0;
        return (*env)->NewString(env, &empty, 0);
    }
    const uint8_t *s = (const uint8_t *)utf8;
    const size_t slen = strlen(utf8);
    jchar stack_u16[512];
    jchar *u16 = (slen <= 512u) ? stack_u16 : (jchar *)malloc(slen * sizeof(jchar));
    if (!u16) return NULL;

    size_t u16_len = 0u;
    size_t i = 0u;
    while (i < slen) {
        uint32_t cp = 0xFFFDu;
        const uint8_t c0 = s[i];
        if (c0 < 0x80u) {
            cp = c0;
            i += 1u;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1u < slen && (s[i + 1u] & 0xC0u) == 0x80u) {
            uint32_t v = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)(s[i + 1u] & 0x3Fu);
            if (v >= 0x80u) { cp = v; i += 2u; } else { i += 1u; }
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2u < slen &&
                   (s[i + 1u] & 0xC0u) == 0x80u && (s[i + 2u] & 0xC0u) == 0x80u) {
            uint32_t v = ((uint32_t)(c0 & 0x0Fu) << 12) |
                         ((uint32_t)(s[i + 1u] & 0x3Fu) << 6) |
                         (uint32_t)(s[i + 2u] & 0x3Fu);
            if (v >= 0x800u && !(v >= 0xD800u && v <= 0xDFFFu)) { cp = v; i += 3u; } else { i += 1u; }
        } else if ((c0 & 0xF8u) == 0xF0u && i + 3u < slen &&
                   (s[i + 1u] & 0xC0u) == 0x80u && (s[i + 2u] & 0xC0u) == 0x80u &&
                   (s[i + 3u] & 0xC0u) == 0x80u) {
            uint32_t v = ((uint32_t)(c0 & 0x07u) << 18) |
                         ((uint32_t)(s[i + 1u] & 0x3Fu) << 12) |
                         ((uint32_t)(s[i + 2u] & 0x3Fu) << 6) |
                         (uint32_t)(s[i + 3u] & 0x3Fu);
            if (v >= 0x10000u && v <= 0x10FFFFu) { cp = v; i += 4u; } else { i += 1u; }
        } else {
            i += 1u;
        }

        if (cp <= 0xFFFFu) {
            u16[u16_len++] = (jchar)cp;
        } else {
            const uint32_t u = cp - 0x10000u;
            u16[u16_len++] = (jchar)(0xD800u | (u >> 10));
            u16[u16_len++] = (jchar)(0xDC00u | (u & 0x3FFu));
        }
    }

    jstring jout = (*env)->NewString(env, u16, (jsize)u16_len);
    if (u16 != stack_u16) free(u16);
    return jout;
}

/* Convert Java UTF-16 jstring -> standard RFC 3629 UTF-8 (never produces Modified UTF-8
 * CESU-8 surrogates for incoming emojis/supplementary text). */
static char *dup_jstr_opt(JNIEnv *env, jstring js) {
    if (!env || !js) return NULL;
    const jsize u16_len = (*env)->GetStringLength(env, js);
    if (u16_len <= 0) return NULL;
    const jchar *u16 = (*env)->GetStringChars(env, js, NULL);
    if (!u16) return NULL;

    const size_t cap = (size_t)u16_len * 3u + 1u;
    char *out = (char *)malloc(cap);
    if (!out) {
        (*env)->ReleaseStringChars(env, js, u16);
        return NULL;
    }

    size_t n = 0u;
    for (jsize i = 0; i < u16_len; i++) {
        uint32_t cp = (uint32_t)u16[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (i + 1 < u16_len && u16[i + 1] >= 0xDC00u && u16[i + 1] <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10) | ((uint32_t)u16[i + 1] - 0xDC00u));
                i++;
            } else {
                cp = 0xFFFDu;
            }
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
        }

        if (cp < 0x80u) {
            out[n++] = (char)cp;
        } else if (cp < 0x800u) {
            out[n++] = (char)(0xC0u | (cp >> 6));
            out[n++] = (char)(0x80u | (cp & 0x3Fu));
        } else if (cp < 0x10000u) {
            out[n++] = (char)(0xE0u | (cp >> 12));
            out[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            out[n++] = (char)(0x80u | (cp & 0x3Fu));
        } else {
            out[n++] = (char)(0xF0u | (cp >> 18));
            out[n++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
            out[n++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            out[n++] = (char)(0x80u | (cp & 0x3Fu));
        }
    }
    out[n] = '\0';
    (*env)->ReleaseStringChars(env, js, u16);
    if (n == 0u) { free(out); return NULL; }
    return out;
}

static size_t json_escape_str(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0u) return 0u;
    size_t n = 0u;
    if (!src) { dst[0] = '\0'; return 0u; }
    for (const uint8_t *p = (const uint8_t *)src; *p && n + 7u < cap; p++) {
        if (*p == '"' || *p == '\\') {
            dst[n++] = '\\';
            dst[n++] = (char)(*p);
        } else if (*p == '\n') {
            dst[n++] = '\\'; dst[n++] = 'n';
        } else if (*p == '\r') {
            dst[n++] = '\\'; dst[n++] = 'r';
        } else if (*p == '\t') {
            dst[n++] = '\\'; dst[n++] = 't';
        } else if (*p == '\b') {
            dst[n++] = '\\'; dst[n++] = 'b';
        } else if (*p == '\f') {
            dst[n++] = '\\'; dst[n++] = 'f';
        } else if (*p < 0x20u) {
            n += (size_t)snprintf(dst + n, cap - n, "\\u%04x", (unsigned int)(*p));
        } else {
            dst[n++] = (char)(*p);
        }
    }
    dst[n] = '\0';
    return n;
}

static bool jbuf_append(char **buf, size_t *len, size_t *cap, const char *s, size_t n) {
    if (*len + n + 1u > *cap) {
        size_t ncap = (*cap > 0u) ? (*cap * 2u) : 256u;
        while (ncap < *len + n + 1u) ncap *= 2u;
        char *nb = (char *)realloc(*buf, ncap);
        if (!nb) return false;
        *buf = nb;
        *cap = ncap;
    }
    memcpy(*buf + *len, s, n);
    *len += n;
    (*buf)[*len] = '\0';
    return true;
}

static jstring build_asr_result_jstr(JNIEnv *env, const q4_asr_result_t *res) {
    const size_t tlen = (res && res->text) ? strlen(res->text) : 0u;
    const size_t ecap = tlen * 6u + 32u;
    char *esc = (char *)malloc(ecap);
    char lang_esc[128];
    size_t jcap = ecap + 512u;
    size_t jlen = 0u;
    char *json = (char *)malloc(jcap);
    if (!esc || !json) {
        free(esc); free(json);
        return new_jstr_from_utf8(env, "{\"ok\":false,\"error\":\"oom\"}");
    }
    json_escape_str((res && res->text) ? res->text : "", esc, ecap);
    json_escape_str((res && res->language[0]) ? res->language : "auto", lang_esc, sizeof(lang_esc));
    const double audio_sec  = (res && isfinite(res->audio_sec))  ? res->audio_sec  : 0.0;
    const double elapsed_ms = (res && isfinite(res->elapsed_ms)) ? res->elapsed_ms : 0.0;
    const double rtf        = (res && isfinite(res->rtf))        ? res->rtf        : 0.0;
    const long long dur_ms  = (long long)(audio_sec * 1000.0 + 0.5);
    int head_n = snprintf(json, jcap,
                          "{\"ok\":true,\"text\":\"%s\",\"language\":\"%s\","
                          "\"duration_ms\":%lld,\"audio_sec\":%.3f,\"elapsed_ms\":%.2f,"
                          "\"rtf\":%.4f,\"tokens\":%u,\"segments\":[",
                          esc, lang_esc, dur_ms,
                          audio_sec, elapsed_ms, rtf, res ? res->n_tokens : 0u);
    free(esc);
    esc = NULL;
    if (head_n < 0 || (size_t)head_n >= jcap) {
        free(json);
        return new_jstr_from_utf8(env, "{\"ok\":false,\"error\":\"json_format\"}");
    }
    jlen = (size_t)head_n;

    bool ok = true;
    if (res && res->segments && res->n_segments > 0u) {
        for (uint32_t i = 0u; i < res->n_segments && ok; i++) {
            const q4_asr_segment_t *sg = &res->segments[i];
            const char *stxt = sg->text ? sg->text : "";
            const size_t scap = strlen(stxt) * 6u + 16u;
            char *sesc = (char *)malloc(scap);
            if (!sesc) { ok = false; break; }
            json_escape_str(stxt, sesc, scap);
            const size_t item_cap = strlen(sesc) + 96u;
            char *item = (char *)malloc(item_cap);
            if (!item) { free(sesc); ok = false; break; }
            const double conf = isfinite(sg->conf) ? (double)sg->conf : 0.0;
            int in = snprintf(item, item_cap,
                              "%s{\"text\":\"%s\",\"start_ms\":%u,\"end_ms\":%u,\"conf\":%.2f}",
                              (i > 0u) ? "," : "", sesc, sg->start_ms, sg->end_ms, conf);
            free(sesc);
            if (in > 0 && (size_t)in < item_cap) {
                ok = jbuf_append(&json, &jlen, &jcap, item, (size_t)in);
            }
            free(item);
        }
    }
    if (ok) ok = jbuf_append(&json, &jlen, &jcap, "]}", 2u);

    jstring jout = ok
                 ? new_jstr_from_utf8(env, json)
                 : new_jstr_from_utf8(env, "{\"ok\":false,\"error\":\"oom\"}");
    free(json);
    return jout;
}

JNIEXPORT jlong JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeOpen(
    JNIEnv *env,
    jclass  clazz,
    jstring jAsrPath,
    jstring jTtsPath,
    jint    nThreads) {
    (void)clazz;
    char *asr_path = dup_jstr_opt(env, jAsrPath);
    char *tts_path = dup_jstr_opt(env, jTtsPath);

    q4_audio_engine_t *eng = NULL;
    char err[256] = {0};
    int rc = q4_audio_engine_open(asr_path, tts_path, true, (int)nThreads, &eng, err, sizeof(err));
    free(asr_path);
    free(tts_path);
    if (rc != Q4_AUD_OK || !eng) {
        AUD_LOGE("nativeOpen failed (rc=%d): %s", rc, err);
        return (jlong)0;
    }
    AUD_LOGI("nativeOpen ok (asr=%d tts=%d threads=%d)",
             eng->asr != NULL ? 1 : 0, eng->tts != NULL ? 1 : 0, eng->n_threads);
    return (jlong)(intptr_t)eng;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeClose(
    JNIEnv *env,
    jclass  clazz,
    jlong   handle) {
    (void)env;
    (void)clazz;
    if (handle == 0) return;
    q4_audio_engine_t *eng = (q4_audio_engine_t *)(intptr_t)handle;
    q4_audio_engine_close(eng);
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeTranscribeWav(
    JNIEnv *env,
    jclass  clazz,
    jlong   handle,
    jstring jWavPath,
    jstring jLangHint) {
    (void)clazz;
    if (!env) return NULL;
    q4_audio_engine_t *eng = (handle != 0) ? (q4_audio_engine_t *)(intptr_t)handle : NULL;
    char *wav_path  = dup_jstr_opt(env, jWavPath);
    char *lang_hint = dup_jstr_opt(env, jLangHint);

    if (!eng || !eng->asr || !wav_path) {
        free(wav_path);
        free(lang_hint);
        return new_jstr_from_utf8(env, "{\"ok\":false,\"error\":\"asr_not_loaded_or_bad_arg\"}");
    }

    q4_asr_result_t res;
    int rc = q4_asr_transcribe_wav(eng->asr, wav_path, lang_hint, &res);
    free(wav_path);
    free(lang_hint);

    if (rc != Q4_AUD_OK) {
        char ebuf[160];
        snprintf(ebuf, sizeof(ebuf), "{\"ok\":false,\"error\":\"transcribe_failed\",\"rc\":%d}", rc);
        return new_jstr_from_utf8(env, ebuf);
    }

    jstring jout = build_asr_result_jstr(env, &res);
    q4_asr_result_free(&res);
    return jout;
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeSynthesizeToWav(
    JNIEnv *env,
    jclass  clazz,
    jlong   handle,
    jstring jText,
    jstring jLangHint,
    jstring jOutWavPath,
    jfloat  speed) {
    (void)clazz;
    if (!env) return (jint)Q4_AUD_ERR_ARG;
    q4_audio_engine_t *eng = (handle != 0) ? (q4_audio_engine_t *)(intptr_t)handle : NULL;
    char *text     = dup_jstr_opt(env, jText);
    char *lang     = dup_jstr_opt(env, jLangHint);
    char *out_path = dup_jstr_opt(env, jOutWavPath);

    if (!eng || !eng->tts || !text || !out_path) {
        free(text); free(lang); free(out_path);
        return (jint)Q4_AUD_ERR_ARG;
    }

    q4_tts_stats_t st;
    int rc = q4_tts_synthesize_to_wav(eng->tts, text, lang, out_path,
                                      (float)speed, 0u, false, &st);
    free(text); free(lang); free(out_path);
    return (jint)rc;
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeGetCapabilities(
    JNIEnv *env,
    jclass  clazz,
    jlong   handle) {
    (void)clazz;
    if (!env) return NULL;
    const q4_audio_engine_t *eng = (handle != 0) ? (const q4_audio_engine_t *)(intptr_t)handle : NULL;
    char buf[1024];
    if (q4_audio_engine_get_capabilities_json(eng, buf, sizeof(buf)) != Q4_AUD_OK) {
        return new_jstr_from_utf8(env, "{\"engine\":\"harmony-audio\",\"ok\":false}");
    }
    return new_jstr_from_utf8(env, buf);
}

JNIEXPORT jfloat JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeVadStep(
    JNIEnv     *env,
    jclass      clazz,
    jlong       handle,
    jshortArray jPcm16,
    jint        sampleRate) {
    (void)clazz;
    if (!env || !jPcm16) return 0.0f;
    const jsize n = (*env)->GetArrayLength(env, jPcm16);
    if (n <= 0) return 0.0f;
    const uint32_t sr = (sampleRate >= 8000) ? (uint32_t)sampleRate : 16000u;

    /* Zero-alloc fast path for standard 10..128 ms VAD frames (<= 2048 samples) */
    int16_t stack_buf[2048];
    const int16_t *pcm_ptr = NULL;
    jshort *heap_elems = NULL;
    if (n <= 2048) {
        (*env)->GetShortArrayRegion(env, jPcm16, 0, n, (jshort *)stack_buf);
        if ((*env)->ExceptionCheck(env)) { (*env)->ExceptionClear(env); return 0.0f; }
        pcm_ptr = stack_buf;
    } else {
        heap_elems = (*env)->GetShortArrayElements(env, jPcm16, NULL);
        if (!heap_elems) return 0.0f;
        pcm_ptr = (const int16_t *)heap_elems;
    }

    float prob = 0.0f;
    if (handle != 0) {
        q4_audio_engine_t *eng = (q4_audio_engine_t *)(intptr_t)handle;
        prob = q4_audio_engine_vad_step(eng, pcm_ptr, (size_t)n, sr);
    } else {
        pthread_mutex_lock(&g_fallback_vad_mu);
        prob = q4_vad_step(&g_fallback_vad, pcm_ptr, (size_t)n, sr);
        pthread_mutex_unlock(&g_fallback_vad_mu);
    }

    if (heap_elems) {
        (*env)->ReleaseShortArrayElements(env, jPcm16, heap_elems, JNI_ABORT);
    }
    return (jfloat)prob;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeVadReset(
    JNIEnv *env,
    jclass  clazz,
    jlong   handle) {
    (void)env;
    (void)clazz;
    if (handle != 0) {
        q4_audio_engine_t *eng = (q4_audio_engine_t *)(intptr_t)handle;
        q4_audio_engine_vad_reset(eng);
    } else {
        pthread_mutex_lock(&g_fallback_vad_mu);
        q4_vad_reset(&g_fallback_vad);
        pthread_mutex_unlock(&g_fallback_vad_mu);
    }
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeTranscribePcm16(
    JNIEnv     *env,
    jclass      clazz,
    jlong       handle,
    jshortArray jPcm16,
    jint        sampleRate,
    jstring     jLangHint) {
    (void)clazz;
    if (!env) return NULL;
    q4_audio_engine_t *eng = (handle != 0) ? (q4_audio_engine_t *)(intptr_t)handle : NULL;
    char *lang_hint = dup_jstr_opt(env, jLangHint);

    if (!eng || !eng->asr || !jPcm16) {
        free(lang_hint);
        return new_jstr_from_utf8(env, "{\"ok\":false,\"error\":\"asr_not_loaded_or_bad_arg\"}");
    }
    const jsize n = (*env)->GetArrayLength(env, jPcm16);
    if (n <= 0) {
        free(lang_hint);
        return new_jstr_from_utf8(env, "{\"ok\":false,\"error\":\"empty_pcm16\"}");
    }
    jshort *elems = (*env)->GetShortArrayElements(env, jPcm16, NULL);
    if (!elems) {
        free(lang_hint);
        return new_jstr_from_utf8(env, "{\"ok\":false,\"error\":\"pcm16_copy_failed\"}");
    }
    const uint32_t sr = (sampleRate >= 4000) ? (uint32_t)sampleRate : 16000u;
    q4_asr_result_t res;
    int rc = q4_asr_transcribe_pcm16(eng->asr, (const int16_t *)elems, (size_t)n, sr, lang_hint, &res);
    (*env)->ReleaseShortArrayElements(env, jPcm16, elems, JNI_ABORT);
    free(lang_hint);

    if (rc != Q4_AUD_OK) {
        char ebuf[160];
        snprintf(ebuf, sizeof(ebuf), "{\"ok\":false,\"error\":\"transcribe_pcm16_failed\",\"rc\":%d}", rc);
        return new_jstr_from_utf8(env, ebuf);
    }

    jstring jout = build_asr_result_jstr(env, &res);
    q4_asr_result_free(&res);
    return jout;
}

JNIEXPORT jshortArray JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeSynthesizePcm16(
    JNIEnv  *env,
    jclass   clazz,
    jlong    handle,
    jstring  jText,
    jstring  jLangHint,
    jfloat   speed,
    jint     odeSteps,
    jboolean useMidpoint,
    jint     outSampleRate) {
    (void)clazz;
    if (!env || handle == 0 || !jText) return NULL;
    q4_audio_engine_t *eng = (q4_audio_engine_t *)(intptr_t)handle;
    if (!eng->tts) return NULL;

    char *text = dup_jstr_opt(env, jText);
    char *lang = dup_jstr_opt(env, jLangHint);
    if (!text) { free(lang); return NULL; }

    /* When odeSteps <= 0: Supertonic-3 uses proven 5-step default (0u), SILMA uses 10-step Sway */
    const uint32_t default_steps =
        (q4_tts_get_model_kind(eng->tts) == (uint32_t)Q4_AUD_MODEL_SUPERTONIC3)
            ? 0u
            : Q4_AUD_TTS_CONV_DEFAULT_STEPS;
    const uint32_t steps    = (odeSteps > 0) ? (uint32_t)odeSteps : default_steps;
    const bool     midpoint = (odeSteps > 0) ? (useMidpoint == JNI_TRUE) : false;
    const uint32_t out_sr   = (outSampleRate > 0) ? (uint32_t)outSampleRate : 0u;

    int16_t *pcm16 = NULL;
    size_t   n_pcm = 0u;
    uint32_t actual_sr = 0u;
    q4_tts_stats_t st;
    int rc = q4_tts_synthesize_pcm16(eng->tts, text, lang, (float)speed,
                                     steps, midpoint, out_sr,
                                     &pcm16, &n_pcm, &actual_sr, &st);
    free(text);
    free(lang);
    if (rc != Q4_AUD_OK || !pcm16 || n_pcm == 0u || n_pcm > (size_t)INT32_MAX) {
        free(pcm16);
        return NULL;
    }

    jshortArray jarr = (*env)->NewShortArray(env, (jsize)n_pcm);
    if (jarr) {
        (*env)->SetShortArrayRegion(env, jarr, 0, (jsize)n_pcm, (const jshort *)pcm16);
    }
    free(pcm16);
    return jarr;
}

/* Automatic ART/JVM thread detach for async NeuCodec consumer pthread */
static pthread_once_t g_jni_detach_once   = PTHREAD_ONCE_INIT;
static pthread_key_t  g_jni_detach_key;
static bool           g_jni_detach_key_ok = false;

static void jni_thread_detach_dtor(void *arg) {
    JavaVM *vm = (JavaVM *)arg;
    if (vm) {
        (void)(*vm)->DetachCurrentThread(vm);
    }
}

static void jni_init_detach_key(void) {
    if (pthread_key_create(&g_jni_detach_key, jni_thread_detach_dtor) == 0) {
        g_jni_detach_key_ok = true;
    }
}

typedef struct jni_pcm_stream_ctx_s {
    JavaVM       *vm;
    JNIEnv       *caller_env;
    pthread_t     caller_tid;
    jobject       j_callback;   /* GlobalRef so safe from async consumer pthread */
    jmethodID     mid_on_chunk;
    _Atomic bool  java_exception;
} jni_pcm_stream_ctx_t;

static bool jni_pcm_chunk_trampoline(const int16_t *pcm16,
                                     size_t n_samples,
                                     uint32_t sample_rate,
                                     bool is_final,
                                     void *user) {
    jni_pcm_stream_ctx_t *jctx = (jni_pcm_stream_ctx_t *)user;
    if (!jctx || !jctx->j_callback || !jctx->mid_on_chunk || !pcm16 || n_samples == 0u) {
        return false;
    }
    if (n_samples > (size_t)INT32_MAX) return false;

    JNIEnv *env = NULL;
    bool detach_after = false;
    if (pthread_equal(pthread_self(), jctx->caller_tid)) {
        env = jctx->caller_env;
    } else if (jctx->vm) {
        jint gst = (*jctx->vm)->GetEnv(jctx->vm, (void **)&env, JNI_VERSION_1_6);
        if (gst == JNI_EDETACHED) {
#if defined(__ANDROID__)
            if ((*jctx->vm)->AttachCurrentThread(jctx->vm, &env, NULL) != JNI_OK || !env) {
                return false;
            }
#else
            if ((*jctx->vm)->AttachCurrentThread(jctx->vm, (void **)&env, NULL) != JNI_OK || !env) {
                return false;
            }
#endif
            if (g_jni_detach_key_ok) {
                (void)pthread_setspecific(g_jni_detach_key, jctx->vm);
            } else {
                detach_after = true;
            }
        } else if (gst != JNI_OK || !env) {
            return false;
        }
    }
    if (!env) return false;

    jshortArray jarr = (*env)->NewShortArray(env, (jsize)n_samples);
    if (!jarr) {
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
            atomic_store_explicit(&jctx->java_exception, true, memory_order_release);
        }
        if (detach_after && jctx->vm) (void)(*jctx->vm)->DetachCurrentThread(jctx->vm);
        return false;
    }
    (*env)->SetShortArrayRegion(env, jarr, 0, (jsize)n_samples, (const jshort *)pcm16);
    jboolean keep = (*env)->CallBooleanMethod(env, jctx->j_callback, jctx->mid_on_chunk,
                                              jarr, (jint)sample_rate,
                                              is_final ? JNI_TRUE : JNI_FALSE);
    /* Mandatory DeleteLocalRef per chunk: zero local-ref overflow even on 5-min syntheses */
    (*env)->DeleteLocalRef(env, jarr);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        atomic_store_explicit(&jctx->java_exception, true, memory_order_release);
        if (detach_after && jctx->vm) (void)(*jctx->vm)->DetachCurrentThread(jctx->vm);
        return false;
    }
    if (detach_after && jctx->vm) (void)(*jctx->vm)->DetachCurrentThread(jctx->vm);
    return (keep == JNI_TRUE);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeSynthesizePcm16Streaming(
    JNIEnv  *env,
    jclass   clazz,
    jlong    handle,
    jstring  jText,
    jstring  jLangHint,
    jfloat   speed,
    jint     odeSteps,
    jboolean useMidpoint,
    jint     outSampleRate,
    jobject  jCallback) {
    (void)clazz;
    if (!env || handle == 0 || !jText || !jCallback) return (jint)Q4_AUD_ERR_ARG;
    q4_audio_engine_t *eng = (q4_audio_engine_t *)(intptr_t)handle;
    if (!eng->tts) return (jint)Q4_AUD_ERR_ARG;

    pthread_once(&g_jni_detach_once, jni_init_detach_key);

    jclass cb_cls = (*env)->GetObjectClass(env, jCallback);
    if (!cb_cls) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        return (jint)Q4_AUD_ERR_ARG;
    }
    jmethodID mid = (*env)->GetMethodID(env, cb_cls, "onPcmChunk", "([SIZ)Z");
    (*env)->DeleteLocalRef(env, cb_cls);
    if (!mid || (*env)->ExceptionCheck(env)) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        return (jint)Q4_AUD_ERR_ARG;
    }

    JavaVM *vm = NULL;
    if ((*env)->GetJavaVM(env, &vm) != JNI_OK) vm = NULL;
    jobject g_cb = (*env)->NewGlobalRef(env, jCallback);
    if (!g_cb) {
        if ((*env)->ExceptionCheck(env)) (*env)->ExceptionClear(env);
        return (jint)Q4_AUD_ERR_OOM;
    }

    char *text = dup_jstr_opt(env, jText);
    char *lang = dup_jstr_opt(env, jLangHint);
    if (!text) {
        free(lang);
        (*env)->DeleteGlobalRef(env, g_cb);
        return (jint)Q4_AUD_ERR_ARG;
    }

    const uint32_t default_steps =
        (q4_tts_get_model_kind(eng->tts) == (uint32_t)Q4_AUD_MODEL_SUPERTONIC3)
            ? 0u
            : Q4_AUD_TTS_CONV_DEFAULT_STEPS;
    const uint32_t steps    = (odeSteps > 0) ? (uint32_t)odeSteps : default_steps;
    const bool     midpoint = (odeSteps > 0) ? (useMidpoint == JNI_TRUE) : false;
    const uint32_t out_sr   = (outSampleRate > 0) ? (uint32_t)outSampleRate : 0u;

    jni_pcm_stream_ctx_t jctx;
    jctx.vm           = vm;
    jctx.caller_env   = env;
    jctx.caller_tid   = pthread_self();
    jctx.j_callback   = g_cb;
    jctx.mid_on_chunk = mid;
    atomic_init(&jctx.java_exception, false);

    q4_tts_stats_t st;
    int rc = q4_tts_synthesize_pcm16_stream(eng->tts, text, lang, (float)speed,
                                            steps, midpoint, out_sr,
                                            jni_pcm_chunk_trampoline, &jctx, &st);
    (*env)->DeleteGlobalRef(env, g_cb);
    free(text);
    free(lang);
    if (atomic_load_explicit(&jctx.java_exception, memory_order_acquire)) {
        return (jint)Q4_AUD_ERR_INTERNAL;
    }
    return (jint)rc;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeTtsAbort(
    JNIEnv *env,
    jclass  clazz,
    jlong   handle) {
    (void)env;
    (void)clazz;
    if (handle == 0) return;
    q4_audio_engine_t *eng = (q4_audio_engine_t *)(intptr_t)handle;
    q4_audio_engine_tts_abort(eng);
}

/* =========================================================================
 * Additive V8 Smart Turn v3 JNI Bindings (Q4ST v1, Pure C11, Zero ORT)
 * ========================================================================= */

JNIEXPORT jlong JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeSmartTurnLoad(
    JNIEnv *env,
    jclass  clazz,
    jstring jModelPath,
    jint    nThreads) {
    (void)clazz;
    char *model_path = dup_jstr_opt(env, jModelPath);
    if (!model_path) return (jlong)0;

    q4_smart_turn_ctx_t *ctx = NULL;
    char err[256] = {0};
    const int nt = (nThreads > 0) ? (int)nThreads : 2;
    int rc = q4_smart_turn_open(model_path, true, nt, &ctx, err, sizeof(err));
    free(model_path);
    if (rc != Q4_DUPLEX_OK || !ctx) {
        AUD_LOGE("nativeSmartTurnLoad failed (rc=%d): %s", rc, err);
        return (jlong)0;
    }
    AUD_LOGI("nativeSmartTurnLoad ok (threads=%d)", nt);
    return (jlong)(intptr_t)ctx;
}

JNIEXPORT jfloat JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeSmartTurnPredict(
    JNIEnv     *env,
    jclass      clazz,
    jlong       handle,
    jshortArray jPcm16,
    jint        sampleRate,
    jfloat      threshold) {
    (void)clazz;
    if (!env || handle == 0 || !jPcm16) return (jfloat)-1.0f;
    q4_smart_turn_ctx_t *ctx = (q4_smart_turn_ctx_t *)(intptr_t)handle;

    const jsize n = (*env)->GetArrayLength(env, jPcm16);
    if (n <= 0) return (jfloat)-1.0f;
    jshort *elems = (*env)->GetShortArrayElements(env, jPcm16, NULL);
    if (!elems) return (jfloat)-1.0f;

    const uint32_t sr = (sampleRate >= 8000 && sampleRate <= 192000) ? (uint32_t)sampleRate : 16000u;
    const float thresh = (isfinite((float)threshold) && (float)threshold > 0.0f && (float)threshold < 1.0f)
                       ? (float)threshold
                       : 0.50f;
    q4_smart_turn_result_t res;
    int rc = Q4_DUPLEX_OK;

    if (sr == 16000u) {
        rc = q4_smart_turn_score_pcm16(ctx, (const int16_t *)elems, (size_t)n, thresh, &res);
    } else {
        /* Smart Turn v3 scores at most the last 30 s (default 8 s); tail-slice to bound RAM */
        const size_t max_in = (size_t)sr * 30u;
        const size_t take   = ((size_t)n > max_in) ? max_in : (size_t)n;
        const jshort *src   = elems + ((size_t)n - take);
        float *f_in = (float *)malloc(take * sizeof(float));
        if (!f_in) {
            (*env)->ReleaseShortArrayElements(env, jPcm16, elems, JNI_ABORT);
            return (jfloat)-1.0f;
        }
        const float inv = 1.0f / 32768.0f;
        for (size_t i = 0u; i < take; i++) f_in[i] = (float)src[i] * inv;
        float *f_16k = NULL;
        size_t n_16k = 0u;
        int rrc = q4_aud_resample_linear(f_in, take, sr, 16000u, &f_16k, &n_16k);
        free(f_in);
        if (rrc != Q4_AUD_OK || !f_16k) {
            free(f_16k);
            (*env)->ReleaseShortArrayElements(env, jPcm16, elems, JNI_ABORT);
            return (jfloat)-1.0f;
        }
        rc = q4_smart_turn_score_f32(ctx, f_16k, n_16k, thresh, &res);
        free(f_16k);
    }
    (*env)->ReleaseShortArrayElements(env, jPcm16, elems, JNI_ABORT);
    if (rc != Q4_DUPLEX_OK || !isfinite(res.eot_prob)) return (jfloat)-1.0f;
    return (jfloat)res.eot_prob;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_service_HarmonyAudioNative_nativeSmartTurnUnload(
    JNIEnv *env,
    jclass  clazz,
    jlong   handle) {
    (void)env;
    (void)clazz;
    if (handle == 0) return;
    q4_smart_turn_ctx_t *ctx = (q4_smart_turn_ctx_t *)(intptr_t)handle;
    q4_smart_turn_close(ctx);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
