/* SPDX-License-Identifier: Apache-2.0
 *
 * harmony_ocr_jni.c — JNI Bridge for Harmony Day-One Arabic OCR
 *
 * Matches com.harmony.qwen4.ocr.WaraqaNativeBridge 1:1 (preserving all 8 existing
 * ABI exports while adding searchable Arabic PDF export nativeExportSearchablePdf;
 * keep com.harmony.qwen4.ocr.WaraqaNativeBridge { native <methods>; } in R8):
 *   - nativeInit(q4ocrPath, numThreads) -> handle
 *   - nativeInitEx(q4ocrPath, numThreads, dspLibDir) -> handle
 *   - nativeRecognizePageRgba(handle, rgbaBytes, width, height, autoOrient) -> JSON
 *   - nativeRecognizeLineRgba(handle, rgbaBytes, width, height) -> JSON
 *   - nativeSetUthmaniNormalize(handle, enable) -> void (nuqta-ocr#6 toggle)
 *   - nativeExportSearchablePdf(handle, imageBytes, outputPdfPath) -> Int (waraqa#26 PDF)
 *   - nativeDestroy(handle)
 */

#include "q4_ocr.h"

#include <jni.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

/* Convert RFC 3629 UTF-8 -> UTF-16 (jchar) and create a Java String via NewString(),
 * avoiding ART Modified-UTF-8 CheckJNI aborts on supplementary codepoints (>= U+10000)
 * or malformed UTF-8 sequences. */
static size_t jni_utf8_next_valid(const uint8_t *s, size_t len, size_t pos, uint32_t *out_cp) {
    const uint8_t b0 = s[pos];
    if (b0 < 0x80u) {
        *out_cp = b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 2u <= len) {
        const uint8_t b1 = s[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x1Fu)) << 6) | (uint32_t)(b1 & 0x3Fu);
            if (cp >= 0x80u) { *out_cp = cp; return 2u; }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 3u <= len) {
        const uint8_t b1 = s[pos + 1u];
        const uint8_t b2 = s[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x0Fu)) << 12) |
                                (((uint32_t)(b1 & 0x3Fu)) << 6)  |
                                (uint32_t)(b2 & 0x3Fu);
            if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu)) { *out_cp = cp; return 3u; }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 4u <= len) {
        const uint8_t b1 = s[pos + 1u];
        const uint8_t b2 = s[pos + 2u];
        const uint8_t b3 = s[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t cp = (((uint32_t)(b0 & 0x07u)) << 18) |
                                (((uint32_t)(b1 & 0x3Fu)) << 12) |
                                (((uint32_t)(b2 & 0x3Fu)) << 6)  |
                                (uint32_t)(b3 & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) { *out_cp = cp; return 4u; }
        }
    }
    *out_cp = 0xFFFDu;
    return 1u;
}

static jstring jni_new_string_utf8(JNIEnv *env, const char *utf8) {
    if (!env) return NULL;
    if (!utf8 || !utf8[0]) {
        const jchar empty = 0;
        return (*env)->NewString(env, &empty, 0);
    }
    const uint8_t *src = (const uint8_t *)utf8;
    const size_t   len = strlen(utf8);
    if (len > (size_t)(INT32_MAX / 2)) return NULL;

    /* At most 1 jchar per input byte (1->1, 2->1, 3->1, 4->2, invalid 1->1). */
    jchar *u16 = (jchar *)malloc((len + 1u) * sizeof(jchar));
    if (!u16) return NULL;

    size_t ulen = 0u;
    for (size_t p = 0u; p < len; ) {
        uint32_t cp = 0u;
        p += jni_utf8_next_valid(src, len, p, &cp);
        if (cp <= 0xFFFFu) {
            u16[ulen++] = (jchar)cp;
        } else {
            const uint32_t u = cp - 0x10000u;
            u16[ulen++] = (jchar)(0xD800u + (u >> 10));
            u16[ulen++] = (jchar)(0xDC00u + (u & 0x3FFu));
        }
    }
    jstring jout = (*env)->NewString(env, u16, (jsize)ulen);
    free(u16);
    return jout;
}

/* Convert incoming jstring via UTF-16 GetStringChars() -> RFC 3629 UTF-8 heap buffer
 * so non-BMP paths (e.g. emoji directory names) are valid POSIX UTF-8 instead of CESU-8. */
static char *jni_get_string_utf8(JNIEnv *env, jstring jstr) {
    if (!env || !jstr) return NULL;
    const jsize u16_len = (*env)->GetStringLength(env, jstr);
    if (u16_len < 0) return NULL;
    const jchar *u16 = (*env)->GetStringChars(env, jstr, NULL);
    if (!u16) return NULL;

    const size_t n = (size_t)u16_len;
    if (n > ((size_t)-1 - 1u) / 3u) {
        (*env)->ReleaseStringChars(env, jstr, u16);
        return NULL;
    }
    /* Each UTF-16 code unit produces at most 3 UTF-8 bytes (surrogate pair: 2 units -> 4 bytes). */
    char *out = (char *)malloc(n * 3u + 1u);
    if (!out) {
        (*env)->ReleaseStringChars(env, jstr, u16);
        return NULL;
    }

    size_t pos = 0u;
    for (size_t i = 0u; i < n; i++) {
        uint32_t cp = (uint32_t)u16[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (i + 1u < n) {
                const uint32_t lo = (uint32_t)u16[i + 1u];
                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                    cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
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
            out[pos++] = (char)cp;
        } else if (cp < 0x800u) {
            out[pos++] = (char)(0xC0u | (cp >> 6));
            out[pos++] = (char)(0x80u | (cp & 0x3Fu));
        } else if (cp < 0x10000u) {
            out[pos++] = (char)(0xE0u | (cp >> 12));
            out[pos++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            out[pos++] = (char)(0x80u | (cp & 0x3Fu));
        } else {
            out[pos++] = (char)(0xF0u | (cp >> 18));
            out[pos++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
            out[pos++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            out[pos++] = (char)(0x80u | (cp & 0x3Fu));
        }
    }
    out[pos] = '\0';
    (*env)->ReleaseStringChars(env, jstr, u16);
    return out;
}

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
    char *path = jni_get_string_utf8(env, q4ocrPath);
    if (!path) return (jlong)0;

    q4_ocr_opts_t opts;
    q4_ocr_resolve_jni_opts((int32_t)numThreads, NULL, false, &opts);

    q4_ocr_engine_t *eng = NULL;
    int rc = q4_ocr_init_ex(path, &opts, &eng);
    free(path);
    if (rc != Q4_OCR_OK || !eng) return (jlong)0;
    return (jlong)(uintptr_t)eng;
}

JNIEXPORT jlong JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeInitEx(
    JNIEnv *env, jclass clazz, jstring q4ocrPath, jint numThreads, jstring dspLibDir) {
    (void)clazz;
    if (!env || !q4ocrPath) return (jlong)0;
    char *path = jni_get_string_utf8(env, q4ocrPath);
    if (!path) return (jlong)0;

    char *dsp_dir = NULL;
    if (dspLibDir) {
        dsp_dir = jni_get_string_utf8(env, dspLibDir);
        if (!dsp_dir) {
            free(path);
            return (jlong)0;
        }
    }

    q4_ocr_opts_t opts;
    q4_ocr_resolve_jni_opts((int32_t)numThreads, dsp_dir, true, &opts);

    q4_ocr_engine_t *eng = NULL;
    int rc = q4_ocr_init_ex(path, &opts, &eng);

    free(dsp_dir);
    free(path);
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
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"invalid arguments\"}");
    }

    const jsize arr_len = (*env)->GetArrayLength(env, rgbaBytes);
    const uint64_t need = (uint64_t)(uint32_t)width * (uint64_t)(uint32_t)height * 4ULL;
    if (arr_len < 0 || (uint64_t)arr_len < need) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"rgba buffer too small\"}");
    }

    jbyte *ptr = (*env)->GetByteArrayElements(env, rgbaBytes, NULL);
    if (!ptr) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"oom\"}");
    }

    q4_ocr_page_result_t res;
    int rc = q4_ocr_recognize_page_rgba(eng, (const uint8_t *)ptr,
                                        (uint32_t)width, (uint32_t)height,
                                        (autoOrient != JNI_FALSE), &res);
    (*env)->ReleaseByteArrayElements(env, rgbaBytes, ptr, JNI_ABORT);

    if (rc != Q4_OCR_OK) {
        q4_ocr_page_result_free(&res);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"ocr page recognition failed\"}");
    }

    char *json = q4_ocr_format_page_json(&res);
    q4_ocr_page_result_free(&res);
    if (!json) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"json oom\"}");
    }
    jstring jout = jni_new_string_utf8(env, json);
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
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"invalid arguments\"}");
    }

    const jsize arr_len = (*env)->GetArrayLength(env, rgbaBytes);
    const uint64_t need = (uint64_t)(uint32_t)width * (uint64_t)(uint32_t)height * 4ULL;
    if (arr_len < 0 || (uint64_t)arr_len < need) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"rgba buffer too small\"}");
    }

    jbyte *ptr = (*env)->GetByteArrayElements(env, rgbaBytes, NULL);
    if (!ptr) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"oom\"}");
    }

    q4_ocr_line_result_t line;
    double elapsed_ms = 0.0;
    int rc = q4_ocr_recognize_line_rgba(eng, (const uint8_t *)ptr,
                                        (uint32_t)width, (uint32_t)height,
                                        &line, &elapsed_ms);
    (*env)->ReleaseByteArrayElements(env, rgbaBytes, ptr, JNI_ABORT);

    if (rc != Q4_OCR_OK) {
        q4_ocr_line_result_free(&line);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"ocr line recognition failed\"}");
    }

    q4_ocr_stats_t stats;
    q4_ocr_get_last_stats(eng, &stats);
    const char *backend = (stats.read_backend && stats.read_backend[0])
                        ? stats.read_backend
                        : q4_ocr_backend_name(q4_ocr_detect_cpu_backend());
    char *json = q4_ocr_format_line_json(&line, elapsed_ms, backend);
    q4_ocr_line_result_free(&line);
    if (!json) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"json oom\"}");
    }
    jstring jout = jni_new_string_utf8(env, json);
    free(json);
    return jout;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeSetUthmaniNormalize(
    JNIEnv *env, jclass clazz, jlong handle, jboolean enable) {
    (void)env;
    (void)clazz;
    q4_ocr_engine_t *eng = (q4_ocr_engine_t *)(uintptr_t)handle;
    if (eng) q4_ocr_set_uthmani_normalize(eng, enable != JNI_FALSE);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeExportSearchablePdf(
    JNIEnv *env, jclass clazz, jlong handle, jbyteArray imageBytes, jstring outputPdfPath) {
    (void)clazz;
    if (!env || !imageBytes || !outputPdfPath) return (jint)Q4_OCR_ERR_ARG;
    q4_ocr_engine_t *eng = (q4_ocr_engine_t *)(uintptr_t)handle;
    if (!eng) return (jint)Q4_OCR_ERR_ARG;

    const jsize arr_len = (*env)->GetArrayLength(env, imageBytes);
    if (arr_len <= 0) return (jint)Q4_OCR_ERR_ARG;

    char *out_path = jni_get_string_utf8(env, outputPdfPath);
    if (!out_path) return (jint)Q4_OCR_ERR_OOM;

    jbyte *ptr = (*env)->GetByteArrayElements(env, imageBytes, NULL);
    if (!ptr) {
        free(out_path);
        return (jint)Q4_OCR_ERR_OOM;
    }

    int rc = q4_ocr_recognize_and_export_pdf(eng, (const uint8_t *)ptr, (size_t)arr_len,
                                             true, out_path);

    (*env)->ReleaseByteArrayElements(env, imageBytes, ptr, JNI_ABORT);
    free(out_path);
    return (jint)rc;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeDestroy(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    q4_ocr_engine_t *eng = (q4_ocr_engine_t *)(uintptr_t)handle;
    if (eng) q4_ocr_destroy(eng);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
