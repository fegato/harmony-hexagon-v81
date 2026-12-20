/* SPDX-License-Identifier: Apache-2.0
 *
 * harmony_ocr_jni.c — Frozen 4-Method JNI Bridge for Harmony Day-One Arabic OCR
 *
 * Matches com.harmony.qwen4.ocr.WaraqaNativeBridge 1:1:
 *   - nativeInit(q4ocrPath, numThreads) -> handle
 *   - nativeRecognizePageRgba(handle, rgbaBytes, width, height, autoOrient) -> JSON
 *   - nativeRecognizeLineRgba(handle, rgbaBytes, width, height) -> JSON
 *   - nativeDestroy(handle)
 */

#include "q4_ocr.h"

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
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeInit(
    JNIEnv *env, jclass clazz, jstring q4ocrPath, jint numThreads) {
    (void)clazz;
    if (!env || !q4ocrPath) return (jlong)0;
    const char *path = (*env)->GetStringUTFChars(env, q4ocrPath, NULL);
    if (!path) return (jlong)0;

    q4_ocr_engine_t *eng = NULL;
    int rc = q4_ocr_init(path, (int32_t)numThreads, &eng);
    (*env)->ReleaseStringUTFChars(env, q4ocrPath, path);
    if (rc != Q4_OCR_OK || !eng) return (jlong)0;
    return (jlong)(uintptr_t)eng;
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeRecognizePageRgba(
    JNIEnv *env, jclass clazz, jlong handle, jbyteArray rgbaBytes,
    jint width, jint height, jboolean autoOrient) {
    (void)clazz;
    if (!env) return NULL;
    q4_ocr_engine_t *eng = (q4_ocr_engine_t *)(uintptr_t)handle;
    if (!eng || !rgbaBytes || width <= 0 || height <= 0) {
        return (*env)->NewStringUTF(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"invalid arguments\"}");
    }

    const jsize arr_len = (*env)->GetArrayLength(env, rgbaBytes);
    const size_t need = (size_t)(uint32_t)width * (size_t)(uint32_t)height * 4u;
    if (arr_len < 0 || (size_t)arr_len < need) {
        return (*env)->NewStringUTF(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"rgba buffer too small\"}");
    }

    jbyte *ptr = (*env)->GetByteArrayElements(env, rgbaBytes, NULL);
    if (!ptr) {
        return (*env)->NewStringUTF(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"oom\"}");
    }

    q4_ocr_page_result_t res;
    int rc = q4_ocr_recognize_page_rgba(eng, (const uint8_t *)ptr,
                                        (uint32_t)width, (uint32_t)height,
                                        (autoOrient != JNI_FALSE), &res);
    (*env)->ReleaseByteArrayElements(env, rgbaBytes, ptr, JNI_ABORT);

    if (rc != Q4_OCR_OK) {
        q4_ocr_page_result_free(&res);
        return (*env)->NewStringUTF(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"ocr page recognition failed\"}");
    }

    char *json = q4_ocr_format_page_json(&res);
    q4_ocr_page_result_free(&res);
    if (!json) {
        return (*env)->NewStringUTF(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"json oom\"}");
    }
    jstring jout = (*env)->NewStringUTF(env, json);
    free(json);
    return jout;
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeRecognizeLineRgba(
    JNIEnv *env, jclass clazz, jlong handle, jbyteArray rgbaBytes,
    jint width, jint height) {
    (void)clazz;
    if (!env) return NULL;
    q4_ocr_engine_t *eng = (q4_ocr_engine_t *)(uintptr_t)handle;
    if (!eng || !rgbaBytes || width <= 0 || height <= 0) {
        return (*env)->NewStringUTF(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"invalid arguments\"}");
    }

    const jsize arr_len = (*env)->GetArrayLength(env, rgbaBytes);
    const size_t need = (size_t)(uint32_t)width * (size_t)(uint32_t)height * 4u;
    if (arr_len < 0 || (size_t)arr_len < need) {
        return (*env)->NewStringUTF(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"rgba buffer too small\"}");
    }

    jbyte *ptr = (*env)->GetByteArrayElements(env, rgbaBytes, NULL);
    if (!ptr) {
        return (*env)->NewStringUTF(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"oom\"}");
    }

    q4_ocr_line_result_t line;
    double elapsed_ms = 0.0;
    int rc = q4_ocr_recognize_line_rgba(eng, (const uint8_t *)ptr,
                                        (uint32_t)width, (uint32_t)height,
                                        &line, &elapsed_ms);
    (*env)->ReleaseByteArrayElements(env, rgbaBytes, ptr, JNI_ABORT);

    if (rc != Q4_OCR_OK) {
        q4_ocr_line_result_free(&line);
        return (*env)->NewStringUTF(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"ocr line recognition failed\"}");
    }

    char *json = q4_ocr_format_line_json(&line, elapsed_ms,
                                         q4_ocr_backend_name(q4_ocr_detect_cpu_backend()));
    q4_ocr_line_result_free(&line);
    if (!json) {
        return (*env)->NewStringUTF(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"json oom\"}");
    }
    jstring jout = (*env)->NewStringUTF(env, json);
    free(json);
    return jout;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeDestroy(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    q4_ocr_engine_t *eng = (q4_ocr_engine_t *)(uintptr_t)handle;
    if (eng) q4_ocr_destroy(eng);
}
