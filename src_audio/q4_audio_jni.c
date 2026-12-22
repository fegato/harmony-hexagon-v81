/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_audio_jni.c — Android 16 (API 35, 16 KB PT_LOAD) Full-Duplex Play JNI Bridge
 *                  for libharmony_audio_engine.so
 *
 * Exact 10 frozen JNI exports + 1 additive <=20ms barge-in abort export (11 total) for
 * com.harmony.qwen4.service.HarmonyAudioNative:
 *   1.  nativeOpen(asrModelPath, ttsModelPath, nThreads): Long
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
 */

#define _GNU_SOURCE
#include "q4_audio_format.h"

#include <jni.h>
#include <pthread.h>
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

/* Fallback static mutex-guarded VAD state when handle == 0 (pre-model-load barge-in VAD) */
static pthread_mutex_t    g_fallback_vad_mu = PTHREAD_MUTEX_INITIALIZER;
static q4_aud_vad_state_t g_fallback_vad;

static char *dup_jstr_opt(JNIEnv *env, jstring js) {
    if (!env || !js) return NULL;
    const char *utf = (*env)->GetStringUTFChars(env, js, NULL);
    if (!utf) return NULL;
    char *copy = (utf[0] != '\0') ? strdup(utf) : NULL;
    (*env)->ReleaseStringUTFChars(env, js, utf);
    return copy;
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
    size_t jcap = ecap + 384u;
    size_t jlen = 0u;
    char *json = (char *)malloc(jcap);
    if (!esc || !json) {
        free(esc); free(json);
        return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"oom\"}");
    }
    json_escape_str((res && res->text) ? res->text : "", esc, ecap);
    const long long dur_ms = (long long)((res ? res->audio_sec : 0.0) * 1000.0 + 0.5);
    int head_n = snprintf(json, jcap,
                          "{\"ok\":true,\"text\":\"%s\",\"language\":\"%s\","
                          "\"duration_ms\":%lld,\"audio_sec\":%.3f,\"elapsed_ms\":%.2f,"
                          "\"rtf\":%.4f,\"tokens\":%u,\"segments\":[",
                          esc, res ? res->language : "auto", dur_ms,
                          res ? res->audio_sec : 0.0, res ? res->elapsed_ms : 0.0,
                          res ? res->rtf : 0.0, res ? res->n_tokens : 0u);
    free(esc);
    esc = NULL;
    if (head_n < 0 || (size_t)head_n >= jcap) {
        free(json);
        return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"json_format\"}");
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
            int in = snprintf(item, item_cap,
                              "%s{\"text\":\"%s\",\"start_ms\":%u,\"end_ms\":%u,\"conf\":%.2f}",
                              (i > 0u) ? "," : "", sesc, sg->start_ms, sg->end_ms, (double)sg->conf);
            free(sesc);
            if (in > 0 && (size_t)in < item_cap) {
                ok = jbuf_append(&json, &jlen, &jcap, item, (size_t)in);
            }
            free(item);
        }
    }
    if (ok) ok = jbuf_append(&json, &jlen, &jcap, "]}", 2u);

    jstring jout = ok
                 ? (*env)->NewStringUTF(env, json)
                 : (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"oom\"}");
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
        return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"asr_not_loaded_or_bad_arg\"}");
    }

    q4_asr_result_t res;
    int rc = q4_asr_transcribe_wav(eng->asr, wav_path, lang_hint, &res);
    free(wav_path);
    free(lang_hint);

    if (rc != Q4_AUD_OK) {
        char ebuf[160];
        snprintf(ebuf, sizeof(ebuf), "{\"ok\":false,\"error\":\"transcribe_failed\",\"rc\":%d}", rc);
        return (*env)->NewStringUTF(env, ebuf);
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
        return (*env)->NewStringUTF(env, "{\"engine\":\"harmony-audio\",\"ok\":false}");
    }
    return (*env)->NewStringUTF(env, buf);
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
        return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"asr_not_loaded_or_bad_arg\"}");
    }
    const jsize n = (*env)->GetArrayLength(env, jPcm16);
    if (n <= 0) {
        free(lang_hint);
        return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"empty_pcm16\"}");
    }
    jshort *elems = (*env)->GetShortArrayElements(env, jPcm16, NULL);
    if (!elems) {
        free(lang_hint);
        return (*env)->NewStringUTF(env, "{\"ok\":false,\"error\":\"pcm16_copy_failed\"}");
    }
    const uint32_t sr = (sampleRate >= 4000) ? (uint32_t)sampleRate : 16000u;
    q4_asr_result_t res;
    int rc = q4_asr_transcribe_pcm16(eng->asr, (const int16_t *)elems, (size_t)n, sr, lang_hint, &res);
    (*env)->ReleaseShortArrayElements(env, jPcm16, elems, JNI_ABORT);
    free(lang_hint);

    if (rc != Q4_AUD_OK) {
        char ebuf[160];
        snprintf(ebuf, sizeof(ebuf), "{\"ok\":false,\"error\":\"transcribe_pcm16_failed\",\"rc\":%d}", rc);
        return (*env)->NewStringUTF(env, ebuf);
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

    /* When odeSteps <= 0, default strictly to 10-step conversational Euler Sway Sampling */
    const uint32_t steps    = (odeSteps > 0) ? (uint32_t)odeSteps : Q4_AUD_TTS_CONV_DEFAULT_STEPS;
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

typedef struct jni_pcm_stream_ctx_s {
    JNIEnv   *env;
    jobject   j_callback;
    jmethodID mid_on_chunk;
    bool      java_exception;
} jni_pcm_stream_ctx_t;

static bool jni_pcm_chunk_trampoline(const int16_t *pcm16,
                                     size_t n_samples,
                                     uint32_t sample_rate,
                                     bool is_final,
                                     void *user) {
    jni_pcm_stream_ctx_t *jctx = (jni_pcm_stream_ctx_t *)user;
    if (!jctx || !jctx->env || !jctx->j_callback || !jctx->mid_on_chunk || !pcm16 || n_samples == 0u) {
        return false;
    }
    if (n_samples > (size_t)INT32_MAX) return false;

    JNIEnv *env = jctx->env;
    jshortArray jarr = (*env)->NewShortArray(env, (jsize)n_samples);
    if (!jarr) {
        if ((*env)->ExceptionCheck(env)) {
            (*env)->ExceptionClear(env);
            jctx->java_exception = true;
        }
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
        jctx->java_exception = true;
        return false;
    }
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

    char *text = dup_jstr_opt(env, jText);
    char *lang = dup_jstr_opt(env, jLangHint);
    if (!text) { free(lang); return (jint)Q4_AUD_ERR_ARG; }

    const uint32_t steps    = (odeSteps > 0) ? (uint32_t)odeSteps : Q4_AUD_TTS_CONV_DEFAULT_STEPS;
    const bool     midpoint = (odeSteps > 0) ? (useMidpoint == JNI_TRUE) : false;
    const uint32_t out_sr   = (outSampleRate > 0) ? (uint32_t)outSampleRate : 0u;

    jni_pcm_stream_ctx_t jctx;
    jctx.env            = env;
    jctx.j_callback     = jCallback;
    jctx.mid_on_chunk   = mid;
    jctx.java_exception = false;

    q4_tts_stats_t st;
    int rc = q4_tts_synthesize_pcm16_stream(eng->tts, text, lang, (float)speed,
                                            steps, midpoint, out_sr,
                                            jni_pcm_chunk_trampoline, &jctx, &st);
    free(text);
    free(lang);
    if (jctx.java_exception) return (jint)Q4_AUD_ERR_INTERNAL;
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
