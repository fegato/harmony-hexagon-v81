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
#include <stdint.h>
#include <stdlib.h>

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
    const char *path = (*env)->GetStringUTFChars(env, q4rfPath, NULL);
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
    (*env)->ReleaseStringUTFChars(env, q4rfPath, path);
    if (rc != Q4_RF_OK || !eng) return (jlong)0;
    return (jlong)(uintptr_t)eng;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeReset(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    if (eng) q4_reflex_reset(eng);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSetBusPace(
    JNIEnv *env, jclass clazz, jlong handle, jfloat maxTokS) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    return (jint)q4_reflex_set_bus_pace(eng, (float)maxTokS);
}

JNIEXPORT jlong JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSetCoreAffinity(
    JNIEnv *env, jclass clazz, jlong handle, jlong coreMask) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    uint64_t applied = 0ULL;
    if (q4_reflex_set_core_affinity(eng, (uint64_t)coreMask, &applied) != Q4_RF_OK) {
        return (jlong)0;
    }
    return (jlong)applied;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeCancel(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    if (eng) q4_reflex_cancel(eng);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativePrefill(
    JNIEnv *env, jclass clazz, jlong handle, jintArray tokenIds) {
    (void)clazz;
    if (!env || !tokenIds) return (jint)Q4_RF_ERR_ARG;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    if (!eng) return (jint)Q4_RF_ERR_ARG;

    const jsize n = (*env)->GetArrayLength(env, tokenIds);
    if (n <= 0) return (jint)Q4_RF_ERR_ARG;
    jint *elems = (*env)->GetIntArrayElements(env, tokenIds, NULL);
    if (!elems) return (jint)Q4_RF_ERR_OOM;

    int rc = q4_reflex_prefill(eng, (const int32_t *)elems, (uint32_t)n, NULL, 0u);
    (*env)->ReleaseIntArrayElements(env, tokenIds, elems, JNI_ABORT);
    return (jint)rc;
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeStep(
    JNIEnv *env, jclass clazz, jlong handle,
    jint tokenId, jfloat temperature, jint topK, jfloat topP, jlong seed) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    if (!eng) return (jint)Q4_RF_ERR_ARG;

    q4_reflex_sample_cfg_t scfg;
    q4_reflex_sample_cfg_default(&scfg);
    scfg.temperature = (float)temperature;
    scfg.top_k       = (topK > 0) ? (uint32_t)topK : 0u;
    scfg.top_p       = (float)topP;
    scfg.seed        = (uint64_t)seed;

    int32_t next_tok = -1;
    int rc = q4_reflex_step(eng, (int32_t)tokenId, &scfg, NULL, 0u, &next_tok);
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
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    if (!eng) return NULL;

    const jsize n_prompt = (*env)->GetArrayLength(env, promptIds);
    if (n_prompt <= 0) return NULL;

    jint *pe = (*env)->GetIntArrayElements(env, promptIds, NULL);
    if (!pe) return NULL;

    const uint32_t cap = (uint32_t)maxNewTokens;
    int32_t *out_buf = (cap > 0u) ? (int32_t *)malloc((size_t)cap * sizeof(int32_t)) : NULL;
    if (cap > 0u && !out_buf) {
        (*env)->ReleaseIntArrayElements(env, promptIds, pe, JNI_ABORT);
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
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    char *json = q4_reflex_format_stats_json(eng);
    if (!json) return (*env)->NewStringUTF(env, "{}");
    jstring jstr = (*env)->NewStringUTF(env, json);
    free(json);
    return jstr;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeClose(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    if (eng) q4_reflex_close(eng);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSlotCreate(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    int32_t slot_id = -1;
    int rc = q4_reflex_slot_create(eng, &slot_id);
    if (rc != Q4_RF_OK) return (jint)rc;
    return (jint)slot_id;
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSlotReset(
    JNIEnv *env, jclass clazz, jlong handle, jint slotId) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    return (jint)q4_reflex_slot_reset(eng, (int32_t)slotId);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSlotSelect(
    JNIEnv *env, jclass clazz, jlong handle, jint slotId) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    return (jint)q4_reflex_slot_select(eng, (int32_t)slotId);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSlotDestroy(
    JNIEnv *env, jclass clazz, jlong handle, jint slotId) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    return (jint)q4_reflex_slot_destroy(eng, (int32_t)slotId);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeSetTpsCap(
    JNIEnv *env, jclass clazz, jlong handle, jfloat maxTps) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    return (jint)q4_reflex_set_tps_cap(eng, (float)maxTps);
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeClearCancel(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    if (eng) q4_reflex_clear_cancel(eng);
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_reflex_ReflexNativeBridge_nativeRouteIntentJson(
    JNIEnv *env, jclass clazz, jlong handle,
    jintArray promptIds, jintArray routeTokenIds, jintArray handleTokenIds,
    jboolean enforceNoneForLocal) {
    (void)clazz;
    if (!env || !promptIds || !routeTokenIds || !handleTokenIds) return NULL;
    q4_reflex_engine_t *eng = (q4_reflex_engine_t *)(uintptr_t)handle;
    if (!eng) return NULL;

    const jsize n_prompt = (*env)->GetArrayLength(env, promptIds);
    const jsize n_route  = (*env)->GetArrayLength(env, routeTokenIds);
    const jsize n_handle = (*env)->GetArrayLength(env, handleTokenIds);
    if (n_prompt <= 0 || n_route != Q4_RF_ROUTE_COUNT || n_handle != Q4_RF_HANDLE_COUNT) {
        return NULL;
    }

    int32_t rtoks[Q4_RF_ROUTE_COUNT];
    int32_t htoks[Q4_RF_HANDLE_COUNT];
    (*env)->GetIntArrayRegion(env, routeTokenIds,  0, Q4_RF_ROUTE_COUNT,  (jint *)rtoks);
    (*env)->GetIntArrayRegion(env, handleTokenIds, 0, Q4_RF_HANDLE_COUNT, (jint *)htoks);

    jint *pe = (*env)->GetIntArrayElements(env, promptIds, NULL);
    if (!pe) return NULL;

    q4_rf_route_result_t res;
    int rc = q4_reflex_route_intent(eng,
                                    (const int32_t *)pe,
                                    (uint32_t)n_prompt,
                                    rtoks,
                                    htoks,
                                    enforceNoneForLocal != JNI_FALSE,
                                    &res);
    (*env)->ReleaseIntArrayElements(env, promptIds, pe, JNI_ABORT);
    if (rc != Q4_RF_OK) return NULL;
    return (*env)->NewStringUTF(env, res.json);
}
