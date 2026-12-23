/* SPDX-License-Identifier: Apache-2.0
 *
 * harmony_reflex_jni.c — JNI Bridge for Tier-0 Reflex Runtime (17 Methods)
 *
 * Matches com.harmony.qwen4.reflex.ReflexNativeBridge 1:1 (all 10 original methods preserved verbatim):
 *   - nativeOpen(q4rfPath, numThreads, maxCtx, coreMask, busPaceMaxTokS, verifySha256) -> handle
 *   - nativeReset(handle)
 *   - nativeSetBusPace(handle, maxTokS) -> rc
 *   - nativeSetCoreAffinity(handle, coreMask) -> appliedMask
 *   - nativeCancel(handle)
 *   - nativePrefill(handle, tokenIds) -> rc
 *   - nativeStep(handle, tokenId, temperature, topK, topP, seed) -> nextCanonicalTokenId (or < 0 rc)
 *   - nativeGenerate(handle, promptIds, maxNewTokens, temperature, topK, topP, seed) -> int[]
 *   - nativeGetStatsJson(handle) -> String
 *   - nativeClose(handle)
 * Multi-slot / dynamic pacing / atomic cancel / zero-alloc intent router extensions:
 *   - nativeSlotCreate(handle) -> slotId (0..3) or < 0 rc
 *   - nativeSlotReset(handle, slotId) -> rc
 *   - nativeSlotSelect(handle, slotId) -> rc
 *   - nativeSlotDestroy(handle, slotId) -> rc
 *   - nativeSetTpsCap(handle, maxTps) -> rc
 *   - nativeClearCancel(handle)
 *   - nativeRouteIntentJson(handle, promptIds, routeTokenIds, handleTokenIds, enforceNoneForLocal) -> String
 */

#include "q4_reflex.h"

#include <jni.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* =========================================================================
 * 1. RFC 3629 UTF-8 <-> UTF-16 JNI String Helpers
 *    Avoids Modified UTF-8 corruption and ART CheckJNI aborts on supplementary
 *    Unicode code points (U+10000..U+10FFFF, emojis, CJK ext).
 * ========================================================================= */

static char *rf_jstring_to_utf8(JNIEnv *env, jstring jstr) {
    if (!env || !jstr) return NULL;
    const jsize u16_len = (*env)->GetStringLength(env, jstr);
    if (u16_len < 0) return NULL;
    if (u16_len == 0) {
        char *empty = (char *)malloc(1u);
        if (empty) empty[0] = '\0';
        return empty;
    }

    const size_t n = (size_t)u16_len;
    if (n > (SIZE_MAX - 1u) / 3u) return NULL;

    const jchar *chars = (*env)->GetStringChars(env, jstr, NULL);
    if (!chars) return NULL;

    char *out = (char *)malloc(n * 3u + 1u);
    if (!out) {
        (*env)->ReleaseStringChars(env, jstr, chars);
        return NULL;
    }

    size_t o = 0u;
    for (size_t i = 0u; i < n; i++) {
        uint32_t cp = (uint32_t)chars[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (i + 1u < n) {
                const uint32_t lo = (uint32_t)chars[i + 1u];
                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                    cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
                    i++;
                } else {
                    cp = 0xFFFDu;
                }
            } else {
                cp = 0xFFFDu;
            }
        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            cp = 0xFFFDu;
        }

        if (cp < 0x80u) {
            out[o++] = (char)cp;
        } else if (cp < 0x800u) {
            out[o++] = (char)(0xC0u | (cp >> 6u));
            out[o++] = (char)(0x80u | (cp & 0x3Fu));
        } else if (cp < 0x10000u) {
            out[o++] = (char)(0xE0u | (cp >> 12u));
            out[o++] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
            out[o++] = (char)(0x80u | (cp & 0x3Fu));
        } else {
            out[o++] = (char)(0xF0u | (cp >> 18u));
            out[o++] = (char)(0x80u | ((cp >> 12u) & 0x3Fu));
            out[o++] = (char)(0x80u | ((cp >> 6u) & 0x3Fu));
            out[o++] = (char)(0x80u | (cp & 0x3Fu));
        }
    }
    out[o] = '\0';
    (*env)->ReleaseStringChars(env, jstr, chars);
    return out;
}

static jstring rf_utf8_to_jstring(JNIEnv *env, const char *utf8) {
    if (!env || !utf8) return NULL;
    const size_t len = strlen(utf8);
    if (len == 0u) {
        const jchar empty_ch = 0u;
        return (*env)->NewString(env, &empty_ch, 0);
    }
    if (len > (size_t)INT32_MAX || len > (SIZE_MAX / sizeof(jchar))) return NULL;

    jchar *u16 = (jchar *)malloc(len * sizeof(jchar));
    if (!u16) return NULL;

    const uint8_t *s = (const uint8_t *)utf8;
    size_t i = 0u;
    size_t o = 0u;
    while (i < len) {
        const uint8_t b0 = s[i];
        uint32_t cp = 0xFFFDu;
        size_t adv = 1u;

        if (b0 < 0x80u) {
            cp = (uint32_t)b0;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u < len && (s[i + 1u] & 0xC0u) == 0x80u) {
                cp  = ((uint32_t)(b0 & 0x1Fu) << 6u) | (uint32_t)(s[i + 1u] & 0x3Fu);
                adv = 2u;
            }
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u < len &&
                (s[i + 1u] & 0xC0u) == 0x80u &&
                (s[i + 2u] & 0xC0u) == 0x80u) {
                const uint32_t cand = ((uint32_t)(b0 & 0x0Fu) << 12u) |
                                      ((uint32_t)(s[i + 1u] & 0x3Fu) << 6u) |
                                      (uint32_t)(s[i + 2u] & 0x3Fu);
                if (cand >= 0x800u && (cand < 0xD800u || cand > 0xDFFFu)) {
                    cp  = cand;
                    adv = 3u;
                }
            }
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u < len &&
                (s[i + 1u] & 0xC0u) == 0x80u &&
                (s[i + 2u] & 0xC0u) == 0x80u &&
                (s[i + 3u] & 0xC0u) == 0x80u) {
                const uint32_t cand = ((uint32_t)(b0 & 0x07u) << 18u) |
                                      ((uint32_t)(s[i + 1u] & 0x3Fu) << 12u) |
                                      ((uint32_t)(s[i + 2u] & 0x3Fu) << 6u) |
                                      (uint32_t)(s[i + 3u] & 0x3Fu);
                if (cand >= 0x10000u && cand <= 0x10FFFFu) {
                    cp  = cand;
                    adv = 4u;
                }
            }
        }

        if (cp <= 0xFFFFu) {
            u16[o++] = (jchar)cp;
        } else {
            const uint32_t v = cp - 0x10000u;
            u16[o++] = (jchar)(0xD800u + (v >> 10u));
            u16[o++] = (jchar)(0xDC00u + (v & 0x3FFu));
        }
        i += adv;
    }

    jstring jstr = (*env)->NewString(env, u16, (jsize)o);
    free(u16);
    return jstr;
}

/* =========================================================================
 * 2. Thread-Safe Handle Registry (Eliminates nativeClose() UAF & Raw Casts)
 * ========================================================================= */

#define RF_JNI_MAX_HANDLES 64u

typedef struct rf_jni_handle_entry {
    jlong               id;
    q4_reflex_engine_t *eng;
    uint32_t            active_calls;
    bool                closing;
    bool                in_use;
} rf_jni_handle_entry_t;

static pthread_mutex_t       g_jni_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t        g_jni_cv = PTHREAD_COND_INITIALIZER;
static rf_jni_handle_entry_t g_jni_handles[RF_JNI_MAX_HANDLES];
static jlong                 g_jni_next_id = 1;

static rf_jni_handle_entry_t *rf_jni_find_locked(jlong handle) {
    if (handle <= 0) return NULL;
    for (uint32_t i = 0u; i < RF_JNI_MAX_HANDLES; i++) {
        if (g_jni_handles[i].in_use && g_jni_handles[i].id == handle) {
            return &g_jni_handles[i];
        }
    }
    return NULL;
}

static jlong rf_jni_register(q4_reflex_engine_t *eng) {
    if (!eng) return (jlong)0;
    pthread_mutex_lock(&g_jni_mu);

    rf_jni_handle_entry_t *slot = NULL;
    for (uint32_t i = 0u; i < RF_JNI_MAX_HANDLES; i++) {
        if (!g_jni_handles[i].in_use) {
            slot = &g_jni_handles[i];
            break;
        }
    }
    if (!slot) {
        pthread_mutex_unlock(&g_jni_mu);
        return (jlong)0;
    }

    jlong id = 0;
    do {
        if (g_jni_next_id <= 0 || g_jni_next_id == INT64_MAX) {
            g_jni_next_id = 1;
        }
        id = g_jni_next_id++;
    } while (rf_jni_find_locked(id) != NULL);

    slot->id           = id;
    slot->eng          = eng;
    slot->active_calls = 0u;
    slot->closing      = false;
    slot->in_use       = true;

    pthread_mutex_unlock(&g_jni_mu);
    return id;
}

static q4_reflex_engine_t *rf_jni_acquire(jlong handle) {
    if (handle <= 0) return NULL;
    pthread_mutex_lock(&g_jni_mu);
    rf_jni_handle_entry_t *slot = rf_jni_find_locked(handle);
    if (!slot || slot->closing || !slot->eng) {
        pthread_mutex_unlock(&g_jni_mu);
        return NULL;
    }
    slot->active_calls++;
    q4_reflex_engine_t *eng = slot->eng;
    pthread_mutex_unlock(&g_jni_mu);
    return eng;
}

static void rf_jni_release(jlong handle) {
    pthread_mutex_lock(&g_jni_mu);
    rf_jni_handle_entry_t *slot = rf_jni_find_locked(handle);
    if (slot && slot->active_calls > 0u) {
        slot->active_calls--;
        if (slot->active_calls == 0u && slot->closing) {
            pthread_cond_broadcast(&g_jni_cv);
        }
    }
    pthread_mutex_unlock(&g_jni_mu);
}

static void rf_jni_close(jlong handle) {
    if (handle <= 0) return;
    pthread_mutex_lock(&g_jni_mu);
    rf_jni_handle_entry_t *slot = rf_jni_find_locked(handle);
    if (!slot || slot->closing) {
        pthread_mutex_unlock(&g_jni_mu);
        return;
    }

    slot->closing = true;
    q4_reflex_engine_t *eng = slot->eng;
    if (eng) {
        q4_reflex_cancel(eng);
    }
    while (slot->active_calls > 0u) {
        pthread_cond_wait(&g_jni_cv, &g_jni_mu);
    }

    memset(slot, 0, sizeof(*slot));
    pthread_mutex_unlock(&g_jni_mu);

    if (eng) {
        q4_reflex_close(eng);
    }
}

/* =========================================================================
 * 3. JNI Exports (17 Methods + JNI_OnLoad / JNI_OnUnload)
 * ========================================================================= */

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *reserved) {
    (void)vm;
    (void)reserved;
    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM *vm, void *reserved) {
    (void)vm;
    (void)reserved;
}

JNIEXPORT jlong JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeOpen(
    JNIEnv *env, jclass clazz,
    jstring q4rfPath, jint numThreads, jint maxCtx,
    jlong coreMask, jfloat busPaceMaxTokS, jboolean verifySha256) {
    (void)clazz;
    if (!env || !q4rfPath) return (jlong)0;
    char *path = rf_jstring_to_utf8(env, q4rfPath);
    if (!path) return (jlong)0;

    q4_reflex_cfg_t cfg;
    q4_reflex_cfg_default(&cfg);
    if (numThreads > 0) cfg.num_threads = (uint32_t)numThreads;
    if (maxCtx > 0)     cfg.max_context_len = (uint32_t)maxCtx;
    cfg.core_affinity_mask = (uint64_t)coreMask;
    cfg.bus_pace_max_tok_s = (float)busPaceMaxTokS;
    cfg.verify_sha256      = (verifySha256 != JNI_FALSE);

    q4_reflex_engine_t *eng = NULL;
    char err[256];
    int rc = q4_reflex_open(path, &cfg, &eng, err, sizeof(err));
    free(path);
    if (rc != Q4_RF_OK || !eng) return (jlong)0;

    const jlong handle = rf_jni_register(eng);
    if (handle == (jlong)0) {
        q4_reflex_close(eng);
        return (jlong)0;
    }
    return handle;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeReset(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return;
    q4_reflex_reset(eng);
    rf_jni_release(handle);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSetBusPace(
    JNIEnv *env, jclass clazz, jlong handle, jfloat maxTokS) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return (jint)Q4_RF_ERR_ARG;
    const int rc = q4_reflex_set_bus_pace(eng, (float)maxTokS);
    rf_jni_release(handle);
    return (jint)rc;
}

JNIEXPORT jlong JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSetCoreAffinity(
    JNIEnv *env, jclass clazz, jlong handle, jlong coreMask) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return (jlong)0;
    uint64_t applied = 0ULL;
    const int rc = q4_reflex_set_core_affinity(eng, (uint64_t)coreMask, &applied);
    rf_jni_release(handle);
    if (rc != Q4_RF_OK) return (jlong)0;
    return (jlong)applied;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeCancel(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return;
    q4_reflex_cancel(eng);
    rf_jni_release(handle);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativePrefill(
    JNIEnv *env, jclass clazz, jlong handle, jintArray tokenIds) {
    (void)clazz;
    if (!env || !tokenIds) return (jint)Q4_RF_ERR_ARG;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return (jint)Q4_RF_ERR_ARG;

    const jsize n = (*env)->GetArrayLength(env, tokenIds);
    if (n <= 0) {
        rf_jni_release(handle);
        return (jint)Q4_RF_ERR_ARG;
    }
    jint *elems = (*env)->GetIntArrayElements(env, tokenIds, NULL);
    if (!elems) {
        rf_jni_release(handle);
        return (jint)Q4_RF_ERR_OOM;
    }

    int rc = q4_reflex_prefill(eng, (const int32_t *)elems, (uint32_t)n, NULL, 0u);
    (*env)->ReleaseIntArrayElements(env, tokenIds, elems, JNI_ABORT);
    rf_jni_release(handle);
    return (jint)rc;
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeStep(
    JNIEnv *env, jclass clazz, jlong handle,
    jint tokenId, jfloat temperature, jint topK, jfloat topP, jlong seed) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return (jint)Q4_RF_ERR_ARG;

    q4_reflex_sample_cfg_t scfg;
    q4_reflex_sample_cfg_default(&scfg);
    scfg.temperature = (float)temperature;
    scfg.top_k       = (topK > 0) ? (uint32_t)topK : 0u;
    scfg.top_p       = (float)topP;
    scfg.seed        = (uint64_t)seed;

    int32_t next_tok = -1;
    int rc = q4_reflex_step(eng, (int32_t)tokenId, &scfg, NULL, 0u, &next_tok);
    rf_jni_release(handle);
    if (rc != Q4_RF_OK) return (jint)rc;
    return (jint)next_tok;
}

JNIEXPORT jintArray JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeGenerate(
    JNIEnv *env, jclass clazz, jlong handle,
    jintArray promptIds, jint maxNewTokens,
    jfloat temperature, jint topK, jfloat topP, jlong seed) {
    (void)clazz;
    if (!env || !promptIds || maxNewTokens < 0) return NULL;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return NULL;

    const jsize n_prompt = (*env)->GetArrayLength(env, promptIds);
    if (n_prompt <= 0) {
        rf_jni_release(handle);
        return NULL;
    }

    jint *pe = (*env)->GetIntArrayElements(env, promptIds, NULL);
    if (!pe) {
        rf_jni_release(handle);
        return NULL;
    }

    const uint32_t cap = (uint32_t)maxNewTokens;
    int32_t *out_buf = (cap > 0u) ? (int32_t *)malloc((size_t)cap * sizeof(int32_t)) : NULL;
    if (cap > 0u && !out_buf) {
        (*env)->ReleaseIntArrayElements(env, promptIds, pe, JNI_ABORT);
        rf_jni_release(handle);
        return NULL;
    }

    q4_reflex_sample_cfg_t scfg;
    q4_reflex_sample_cfg_default(&scfg);
    scfg.temperature = (float)temperature;
    scfg.top_k       = (topK > 0) ? (uint32_t)topK : 0u;
    scfg.top_p       = (float)topP;
    scfg.seed        = (uint64_t)seed;

    uint32_t n_gen = 0u;
    int rc = q4_reflex_generate(eng, (const int32_t *)pe, (uint32_t)n_prompt, cap,
                                &scfg, NULL, NULL, out_buf, &n_gen);
    (*env)->ReleaseIntArrayElements(env, promptIds, pe, JNI_ABORT);
    rf_jni_release(handle);

    if (rc != Q4_RF_OK && rc != Q4_RF_ERR_CANCEL) {
        free(out_buf);
        return NULL;
    }

    jintArray jout = (*env)->NewIntArray(env, (jsize)n_gen);
    if (jout && n_gen > 0u) {
        (*env)->SetIntArrayRegion(env, jout, 0, (jsize)n_gen, (const jint *)out_buf);
    }
    free(out_buf);
    return jout;
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeGetStatsJson(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)clazz;
    if (!env) return NULL;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return rf_utf8_to_jstring(env, "{}");
    char *json = q4_reflex_format_stats_json(eng);
    rf_jni_release(handle);
    if (!json) return rf_utf8_to_jstring(env, "{}");
    jstring jstr = rf_utf8_to_jstring(env, json);
    free(json);
    return jstr;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeClose(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    rf_jni_close(handle);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSlotCreate(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return (jint)Q4_RF_ERR_ARG;
    int32_t slot_id = -1;
    int rc = q4_reflex_slot_create(eng, &slot_id);
    rf_jni_release(handle);
    if (rc != Q4_RF_OK) return (jint)rc;
    return (jint)slot_id;
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSlotReset(
    JNIEnv *env, jclass clazz, jlong handle, jint slotId) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return (jint)Q4_RF_ERR_ARG;
    const int rc = q4_reflex_slot_reset(eng, (int32_t)slotId);
    rf_jni_release(handle);
    return (jint)rc;
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSlotSelect(
    JNIEnv *env, jclass clazz, jlong handle, jint slotId) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return (jint)Q4_RF_ERR_ARG;
    const int rc = q4_reflex_slot_select(eng, (int32_t)slotId);
    rf_jni_release(handle);
    return (jint)rc;
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSlotDestroy(
    JNIEnv *env, jclass clazz, jlong handle, jint slotId) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return (jint)Q4_RF_ERR_ARG;
    const int rc = q4_reflex_slot_destroy(eng, (int32_t)slotId);
    rf_jni_release(handle);
    return (jint)rc;
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSetTpsCap(
    JNIEnv *env, jclass clazz, jlong handle, jfloat maxTps) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return (jint)Q4_RF_ERR_ARG;
    const int rc = q4_reflex_set_tps_cap(eng, (float)maxTps);
    rf_jni_release(handle);
    return (jint)rc;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeClearCancel(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return;
    q4_reflex_clear_cancel(eng);
    rf_jni_release(handle);
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeRouteIntentJson(
    JNIEnv *env, jclass clazz, jlong handle,
    jintArray promptIds, jintArray routeTokenIds, jintArray handleTokenIds,
    jboolean enforceNoneForLocal) {
    (void)clazz;
    if (!env || !promptIds || !routeTokenIds || !handleTokenIds) return NULL;
    q4_reflex_engine_t *eng = rf_jni_acquire(handle);
    if (!eng) return NULL;

    const jsize n_prompt = (*env)->GetArrayLength(env, promptIds);
    const jsize n_route  = (*env)->GetArrayLength(env, routeTokenIds);
    const jsize n_handle = (*env)->GetArrayLength(env, handleTokenIds);
    if (n_prompt <= 0 || n_route != Q4_RF_ROUTE_COUNT || n_handle != Q4_RF_HANDLE_COUNT) {
        rf_jni_release(handle);
        return NULL;
    }

    int32_t rtoks[Q4_RF_ROUTE_COUNT];
    int32_t htoks[Q4_RF_HANDLE_COUNT];
    (*env)->GetIntArrayRegion(env, routeTokenIds,  0, Q4_RF_ROUTE_COUNT,  (jint *)rtoks);
    (*env)->GetIntArrayRegion(env, handleTokenIds, 0, Q4_RF_HANDLE_COUNT, (jint *)htoks);

    jint *pe = (*env)->GetIntArrayElements(env, promptIds, NULL);
    if (!pe) {
        rf_jni_release(handle);
        return NULL;
    }

    q4_rf_route_result_t res;
    int rc = q4_reflex_route_intent(eng,
                                    (const int32_t *)pe,
                                    (uint32_t)n_prompt,
                                    rtoks,
                                    htoks,
                                    enforceNoneForLocal != JNI_FALSE,
                                    &res);
    (*env)->ReleaseIntArrayElements(env, promptIds, pe, JNI_ABORT);
    rf_jni_release(handle);
    if (rc != Q4_RF_OK) return NULL;
    return rf_utf8_to_jstring(env, res.json);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
