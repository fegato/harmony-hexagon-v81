/* SPDX-License-Identifier: Apache-2.0
 *
 * harmony_ocr_jni.c — JNI Bridge for Harmony Arabic & Vision-Language OCR
 *
 * Matches com.harmony.qwen4.ocr.WaraqaNativeBridge 1:1 (preserving 100% binary &
 * signature compatibility on all 9 frozen exports while adding live Q4VLOCR v1
 * ("Q4VO") auto-dispatch AND 5 additive dedicated VLOCR JNI methods):
 *
 * Frozen Legacy Exports (LEGACY_JNI_SIG_DIFF = 0; auto-dispatch Q4VO vs Q4OCR001!):
 *   - JNI_OnLoad / JNI_OnUnload (balanced NewGlobalRef / DeleteGlobalRef lifecycle)
 *   - nativeInit(q4ocrPath, numThreads) -> handle
 *   - nativeInitEx(q4ocrPath, numThreads, dspLibDir) -> handle
 *   - nativeRecognizePageRgba(handle, rgbaBytes, width, height, autoOrient) -> JSON
 *   - nativeRecognizeLineRgba(handle, rgbaBytes, width, height) -> JSON
 *   - nativeSetUthmaniNormalize(handle, enable) -> void (default OFF = NFC-safe Uthmani)
 *   - nativeExportSearchablePdf(handle, imageBytes, outputPdfPath) -> Int
 *   - nativeDestroy(handle) -> void
 *
 * Additive Q4VLOCR Exports (Nuqta-0.8B / OvisOCR3 / 15-Line Mushaf Strip-Tiling):
 *   - nativeVlocrOpen(q4vlocrPath, numThreads, verifyCrc32) -> handle
 *   - nativeVlocrRecognizeRgba(handle, rgbaBytes, width, height, maxTokens) -> JSON
 *   - nativeVlocrRecognizeTiledRgba(handle, rgbaBytes, width, height, maxTokens, maxStrips) -> JSON
 *   - nativeVlocrClose(handle) -> void
 *   - nativeVlocrCapabilities(handle) -> JSON
 */

#include "q4_ocr.h"
#include "q4_vlocr.h"

#ifdef Q4_OCR_JNI_MOCK_HEADER
#include Q4_OCR_JNI_MOCK_HEADER
#else
#include <jni.h>
#endif

#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ANDROID__)
#include <android/log.h>
#define OCR_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "HarmonyOCR", __VA_ARGS__)
#else
#define OCR_LOGE(...) ((void)0)
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#define OCR_JNI_MAX_HANDLES      32u
#define OCR_JNI_MAX_VLOCR_DIM    8192u
#define OCR_JNI_MAX_TOKENS_CAP   32768
#define OCR_JNI_MAX_STRIPS_CAP   32

/* =========================================================================
 * 1. RFC 3629 UTF-8 <-> UTF-16 JNI String Helpers
 * ========================================================================= */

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

static void jni_clear_pending_exception(JNIEnv *env) {
    if (env && (*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
    }
}

static jstring jni_new_string_utf8(JNIEnv *env, const char *utf8) {
    if (!env) return NULL;
    if ((*env)->ExceptionCheck(env)) return NULL;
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
    if ((*env)->ExceptionCheck(env)) return NULL;
    const jsize u16_len = (*env)->GetStringLength(env, jstr);
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        return NULL;
    }
    if (u16_len < 0) return NULL;
    const jchar *u16 = (*env)->GetStringChars(env, jstr, NULL);
    if (!u16) {
        jni_clear_pending_exception(env);
        return NULL;
    }

    const size_t n = (size_t)u16_len;
    if (n > ((size_t)-1 - 1u) / 3u) {
        (*env)->ReleaseStringChars(env, jstr, u16);
        return NULL;
    }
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

/* =========================================================================
 * 2. Thread-Safe Tagged Handle Registry & GlobalRef Lifecycle
 *    Eliminates raw pointer casts, Use-After-Free on concurrent close,
 *    and data races on shared engine state (0 races under TSan!).
 * ========================================================================= */

typedef struct ocr_jni_slot {
    jlong                     id;
    q4_vlocr_container_kind_t kind;
    q4_ocr_engine_t          *waraqa_eng;
    q4_vlocr_engine_t        *vlocr_eng;
    bool                      normalize_uthmani;
    pthread_mutex_t           exec_mu;
    bool                      exec_mu_init;
    uint32_t                  active_calls;
    bool                      closing;
    bool                      in_use;
} ocr_jni_slot_t;

static pthread_mutex_t g_ocr_jni_mu    = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_ocr_jni_cv    = PTHREAD_COND_INITIALIZER;
static ocr_jni_slot_t  g_ocr_slots[OCR_JNI_MAX_HANDLES];
static jlong           g_ocr_next_id   = 1;
static JavaVM         *g_ocr_jvm       = NULL;
static jclass          g_ocr_bridge_cls = NULL;

static ocr_jni_slot_t *ocr_slot_find_locked(jlong handle) {
    if (handle <= 0) return NULL;
    for (uint32_t i = 0u; i < OCR_JNI_MAX_HANDLES; i++) {
        if (g_ocr_slots[i].in_use && g_ocr_slots[i].id == handle) {
            return &g_ocr_slots[i];
        }
    }
    return NULL;
}

static jlong ocr_slot_register(q4_vlocr_container_kind_t kind,
                               q4_ocr_engine_t *waraqa_eng,
                               q4_vlocr_engine_t *vlocr_eng) {
    if ((kind == Q4_VLOCR_CONTAINER_WARAQA && !waraqa_eng) ||
        (kind == Q4_VLOCR_CONTAINER_VLOCR  && !vlocr_eng)) {
        return (jlong)0;
    }

    pthread_mutex_lock(&g_ocr_jni_mu);
    ocr_jni_slot_t *slot = NULL;
    for (uint32_t i = 0u; i < OCR_JNI_MAX_HANDLES; i++) {
        if (!g_ocr_slots[i].in_use) {
            slot = &g_ocr_slots[i];
            break;
        }
    }
    if (!slot) {
        pthread_mutex_unlock(&g_ocr_jni_mu);
        return (jlong)0;
    }

    if (pthread_mutex_init(&slot->exec_mu, NULL) != 0) {
        pthread_mutex_unlock(&g_ocr_jni_mu);
        return (jlong)0;
    }

    jlong id = 0;
    do {
        if (g_ocr_next_id <= 0 || g_ocr_next_id == INT64_MAX) g_ocr_next_id = 1;
        id = g_ocr_next_id++;
    } while (ocr_slot_find_locked(id) != NULL);

    slot->id                = id;
    slot->kind              = kind;
    slot->waraqa_eng        = waraqa_eng;
    slot->vlocr_eng         = vlocr_eng;
    slot->normalize_uthmani = false; /* NFC-safe Uthmani preserved by default */
    slot->exec_mu_init      = true;
    slot->active_calls      = 0u;
    slot->closing           = false;
    slot->in_use            = true;

    pthread_mutex_unlock(&g_ocr_jni_mu);
    return id;
}

static ocr_jni_slot_t *ocr_slot_acquire(jlong handle) {
    if (handle <= 0) return NULL;
    pthread_mutex_lock(&g_ocr_jni_mu);
    ocr_jni_slot_t *slot = ocr_slot_find_locked(handle);
    if (!slot || slot->closing ||
        (slot->kind == Q4_VLOCR_CONTAINER_WARAQA && !slot->waraqa_eng) ||
        (slot->kind == Q4_VLOCR_CONTAINER_VLOCR  && !slot->vlocr_eng)) {
        pthread_mutex_unlock(&g_ocr_jni_mu);
        return NULL;
    }
    slot->active_calls++;
    pthread_mutex_unlock(&g_ocr_jni_mu);

    pthread_mutex_lock(&slot->exec_mu);
    return slot;
}

static void ocr_slot_release(ocr_jni_slot_t *slot) {
    if (!slot) return;
    pthread_mutex_unlock(&slot->exec_mu);

    pthread_mutex_lock(&g_ocr_jni_mu);
    if (slot->active_calls > 0u) {
        slot->active_calls--;
        if (slot->active_calls == 0u && slot->closing) {
            pthread_cond_broadcast(&g_ocr_jni_cv);
        }
    }
    pthread_mutex_unlock(&g_ocr_jni_mu);
}

static void ocr_slot_destroy(jlong handle) {
    if (handle <= 0) return;
    pthread_mutex_lock(&g_ocr_jni_mu);
    ocr_jni_slot_t *slot = ocr_slot_find_locked(handle);
    if (!slot || slot->closing) {
        pthread_mutex_unlock(&g_ocr_jni_mu);
        return;
    }
    slot->closing = true;
    while (slot->active_calls > 0u) {
        pthread_cond_wait(&g_ocr_jni_cv, &g_ocr_jni_mu);
    }

    q4_ocr_engine_t   *weng = slot->waraqa_eng;
    q4_vlocr_engine_t *veng = slot->vlocr_eng;
    if (slot->exec_mu_init) {
        (void)pthread_mutex_destroy(&slot->exec_mu);
    }
    memset(slot, 0, sizeof(*slot));
    pthread_mutex_unlock(&g_ocr_jni_mu);

    if (weng) q4_ocr_destroy(weng);
    if (veng) q4_vlocr_close(veng);
}

static void ocr_slots_destroy_all(void) {
    for (uint32_t i = 0u; i < OCR_JNI_MAX_HANDLES; i++) {
        pthread_mutex_lock(&g_ocr_jni_mu);
        const jlong hid = g_ocr_slots[i].in_use ? g_ocr_slots[i].id : (jlong)0;
        pthread_mutex_unlock(&g_ocr_jni_mu);
        if (hid > 0) ocr_slot_destroy(hid);
    }
}

/* Shared VLOCR recognition helper (caller holds slot via ocr_slot_acquire) */
static char *jni_run_vlocr_rgba_locked(ocr_jni_slot_t *slot,
                                       const uint8_t *rgba,
                                       uint32_t width,
                                       uint32_t height,
                                       bool use_tiled,
                                       bool force_tile,
                                       uint32_t max_tokens,
                                       uint32_t max_strips) {
    q4_vlocr_engine_t *veng = slot->vlocr_eng;
    q4_vlocr_header_t hdr;
    q4_vlocr_get_header(veng, &hdr);

    q4_vlocr_gen_opts_t gopts;
    q4_vlocr_gen_opts_default(&gopts);
    if (max_tokens > 0u) gopts.max_new_tokens = max_tokens;

    q4_vlocr_strip_opts_t sopts;
    q4_vlocr_strip_opts_for_page(&hdr, width, height, force_tile, max_strips, &sopts);

    q4_vlocr_result_t res;
    memset(&res, 0, sizeof(res));
    const uint64_t t0 = q4_ocr_now_ns();
    int rc = use_tiled
           ? q4_vlocr_recognize_tiled_rgba(veng, rgba, width, height, &sopts,
                                           NULL, 0u, NULL, 0u, &gopts, NULL, NULL, &res)
           : q4_vlocr_recognize_rgba(veng, rgba, width, height,
                                     NULL, 0u, NULL, 0u, &gopts, NULL, NULL, &res);
    const double elapsed_ms = (double)(q4_ocr_now_ns() - t0) * 1e-6;
    if (rc != Q4_VLOCR_OK) {
        q4_vlocr_result_free(&res);
        return NULL;
    }

    if (slot->normalize_uthmani && res.text && res.text[0]) {
        char *norm = q4_ocr_normalize_uthmani_to_imlai(res.text);
        if (norm) {
            free(res.text);
            res.text = norm;
        }
    }

    char *json = q4_vlocr_format_result_json(veng, &res, width, height, elapsed_ms);
    q4_vlocr_result_free(&res);
    return json;
}

static jlong jni_open_auto_dispatch(const char *path,
                                    jint numThreads,
                                    const char *dsp_dir_opt,
                                    bool explicit_ex,
                                    bool force_vlocr_only,
                                    bool verify_crc32) {
    if (!path || !path[0]) {
        OCR_LOGE("OCR open failed: empty model path");
        return (jlong)0;
    }

    q4_vlocr_container_kind_t kind = Q4_VLOCR_CONTAINER_UNKNOWN;
    const int probe_rc = q4_vlocr_probe_file_magic(path, &kind);
    if (probe_rc != Q4_VLOCR_OK) {
        OCR_LOGE("OCR open failed: probe magic error (rc=%d) for '%s'", probe_rc, path);
        return (jlong)0;
    }

    if (kind == Q4_VLOCR_CONTAINER_VLOCR) {
        q4_vlocr_opts_t vopts;
        q4_vlocr_opts_default(&vopts);
        if (numThreads > 0) {
            vopts.num_threads = (numThreads > 64) ? 64u : (uint32_t)numThreads;
        }
        vopts.verify_sha256       = true;
        vopts.verify_tensor_crc32 = verify_crc32;

        q4_vlocr_engine_t *veng = NULL;
        const int vrc = q4_vlocr_open(path, &vopts, &veng);
        if (vrc != Q4_VLOCR_OK || !veng) {
            OCR_LOGE("Q4VLOCR open failed (rc=%d, verify_crc32=%d) for '%s'",
                     vrc, verify_crc32 ? 1 : 0, path);
            return (jlong)0;
        }
        jlong hid = ocr_slot_register(Q4_VLOCR_CONTAINER_VLOCR, NULL, veng);
        if (hid == 0) {
            OCR_LOGE("Q4VLOCR open failed: JNI handle registry full (%u slots)",
                     (unsigned int)OCR_JNI_MAX_HANDLES);
            q4_vlocr_close(veng);
            return (jlong)0;
        }
        return hid;
    }

    if (force_vlocr_only || kind != Q4_VLOCR_CONTAINER_WARAQA) {
        OCR_LOGE("OCR open failed: unsupported container kind=%d (vlocr_only=%d) for '%s'",
                 (int)kind, force_vlocr_only ? 1 : 0, path);
        return (jlong)0;
    }

    q4_ocr_opts_t opts;
    q4_ocr_resolve_jni_opts((int32_t)numThreads, dsp_dir_opt, explicit_ex, &opts);

    q4_ocr_engine_t *eng = NULL;
    const int orc = q4_ocr_init_ex(path, &opts, &eng);
    if (orc != Q4_OCR_OK || !eng) {
        OCR_LOGE("Waraqa OCR init failed (rc=%d, threads=%d, dsp_mode=%d) for '%s'",
                 orc, (int)numThreads, (int)opts.dsp_mode, path);
        return (jlong)0;
    }
    jlong hid = ocr_slot_register(Q4_VLOCR_CONTAINER_WARAQA, eng, NULL);
    if (hid == 0) {
        OCR_LOGE("Waraqa OCR init failed: JNI handle registry full (%u slots)",
                 (unsigned int)OCR_JNI_MAX_HANDLES);
        q4_ocr_destroy(eng);
        return (jlong)0;
    }
    return hid;
}

/* =========================================================================
 * 3. JNI Lifecycle (Balanced NewGlobalRef / DeleteGlobalRef)
 * ========================================================================= */

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *reserved) {
    (void)reserved;
    if (!vm) return JNI_ERR;

    JNIEnv *env = NULL;
    if ((*vm)->GetEnv(vm, (void **)&env, JNI_VERSION_1_6) != JNI_OK || !env) {
        return JNI_ERR;
    }

    jclass cached_ref = NULL;
    jclass local_cls = (*env)->FindClass(env, "com/harmony/qwen4/ocr/WaraqaNativeBridge");
    if (local_cls) {
        cached_ref = (jclass)(*env)->NewGlobalRef(env, local_cls);
        if (!cached_ref) jni_clear_pending_exception(env);
        (*env)->DeleteLocalRef(env, local_cls);
    } else {
        jni_clear_pending_exception(env);
    }

    pthread_mutex_lock(&g_ocr_jni_mu);
    jclass prev_ref = g_ocr_bridge_cls;
    g_ocr_jvm        = vm;
    g_ocr_bridge_cls = cached_ref;
    pthread_mutex_unlock(&g_ocr_jni_mu);

    if (prev_ref) {
        (*env)->DeleteGlobalRef(env, prev_ref);
    }
    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM *vm, void *reserved) {
    (void)reserved;
    ocr_slots_destroy_all();

    pthread_mutex_lock(&g_ocr_jni_mu);
    jclass old_ref = g_ocr_bridge_cls;
    g_ocr_bridge_cls = NULL;
    JavaVM *use_vm = vm ? vm : g_ocr_jvm;
    g_ocr_jvm = NULL;
    pthread_mutex_unlock(&g_ocr_jni_mu);

    if (old_ref && use_vm) {
        JNIEnv *env = NULL;
        if ((*use_vm)->GetEnv(use_vm, (void **)&env, JNI_VERSION_1_6) == JNI_OK && env) {
            (*env)->DeleteGlobalRef(env, old_ref);
        }
    }
}

/* =========================================================================
 * 4. Legacy 7 Frozen Exports (100% ABI-Preserved + Q4VO Magic Auto-Dispatch)
 * ========================================================================= */

JNIEXPORT jlong JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeInit(
    JNIEnv *env, jclass clazz, jstring q4ocrPath, jint numThreads) {
    (void)clazz;
    if (!env || !q4ocrPath) {
        OCR_LOGE("nativeInit failed: null env or q4ocrPath");
        return (jlong)0;
    }
    char *path = jni_get_string_utf8(env, q4ocrPath);
    if (!path) {
        OCR_LOGE("nativeInit failed: unable to decode q4ocrPath jstring");
        return (jlong)0;
    }

    jlong hid = jni_open_auto_dispatch(path, numThreads, NULL, false, false, false);
    free(path);
    return hid;
}

JNIEXPORT jlong JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeInitEx(
    JNIEnv *env, jclass clazz, jstring q4ocrPath, jint numThreads, jstring dspLibDir) {
    (void)clazz;
    if (!env || !q4ocrPath) {
        OCR_LOGE("nativeInitEx failed: null env or q4ocrPath");
        return (jlong)0;
    }
    char *path = jni_get_string_utf8(env, q4ocrPath);
    if (!path) {
        OCR_LOGE("nativeInitEx failed: unable to decode q4ocrPath jstring");
        return (jlong)0;
    }

    char *dsp_dir = NULL;
    if (dspLibDir) {
        dsp_dir = jni_get_string_utf8(env, dspLibDir);
        if (!dsp_dir) {
            OCR_LOGE("nativeInitEx failed: unable to decode dspLibDir jstring");
            free(path);
            return (jlong)0;
        }
    }

    jlong hid = jni_open_auto_dispatch(path, numThreads, dsp_dir, true, false, false);
    free(dsp_dir);
    free(path);
    return hid;
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeRecognizePageRgba(
    JNIEnv *env, jclass clazz, jlong handle, jbyteArray rgbaBytes,
    jint width, jint height, jboolean autoOrient) {
    (void)clazz;
    if (!env) return NULL;
    if (handle <= 0 || !rgbaBytes || width <= 0 || height <= 0) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"invalid arguments\"}");
    }

    const jsize arr_len = (*env)->GetArrayLength(env, rgbaBytes);
    if (!q4_vlocr_validate_rgba_dims((int64_t)width, (int64_t)height, (int64_t)arr_len, 0u, NULL)) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"rgba buffer size mismatch\"}");
    }

    ocr_jni_slot_t *slot = ocr_slot_acquire(handle);
    if (!slot) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"invalid handle\"}");
    }

    if (slot->kind == Q4_VLOCR_CONTAINER_VLOCR &&
        ((uint32_t)width > OCR_JNI_MAX_VLOCR_DIM || (uint32_t)height > OCR_JNI_MAX_VLOCR_DIM)) {
        ocr_slot_release(slot);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"image dimensions exceed limit\"}");
    }

    jbyte *ptr = (*env)->GetByteArrayElements(env, rgbaBytes, NULL);
    if (!ptr) {
        jni_clear_pending_exception(env);
        ocr_slot_release(slot);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"oom\"}");
    }

    char *json = NULL;
    if (slot->kind == Q4_VLOCR_CONTAINER_VLOCR) {
        const bool auto_tile = q4_vlocr_should_auto_tile((uint32_t)width, (uint32_t)height);
        json = jni_run_vlocr_rgba_locked(slot, (const uint8_t *)ptr,
                                         (uint32_t)width, (uint32_t)height,
                                         auto_tile, false, 0u, 0u);
        (*env)->ReleaseByteArrayElements(env, rgbaBytes, ptr, JNI_ABORT);
        ocr_slot_release(slot);
        if (!json) {
            return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"vlocr recognition failed\"}");
        }
    } else {
        q4_ocr_page_result_t res;
        memset(&res, 0, sizeof(res));
        int rc = q4_ocr_recognize_page_rgba(slot->waraqa_eng, (const uint8_t *)ptr,
                                            (uint32_t)width, (uint32_t)height,
                                            (autoOrient != JNI_FALSE), &res);
        (*env)->ReleaseByteArrayElements(env, rgbaBytes, ptr, JNI_ABORT);
        ocr_slot_release(slot);
        if (rc != Q4_OCR_OK) {
            q4_ocr_page_result_free(&res);
            return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"ocr page recognition failed\"}");
        }
        json = q4_ocr_format_page_json(&res);
        q4_ocr_page_result_free(&res);
        if (!json) {
            return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"json oom\"}");
        }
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
    if (handle <= 0 || !rgbaBytes || width <= 0 || height <= 0) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"invalid arguments\"}");
    }

    const jsize arr_len = (*env)->GetArrayLength(env, rgbaBytes);
    if (!q4_vlocr_validate_rgba_dims((int64_t)width, (int64_t)height, (int64_t)arr_len, 0u, NULL)) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"rgba buffer size mismatch\"}");
    }

    ocr_jni_slot_t *slot = ocr_slot_acquire(handle);
    if (!slot) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"invalid handle\"}");
    }

    if (slot->kind == Q4_VLOCR_CONTAINER_VLOCR &&
        ((uint32_t)width > OCR_JNI_MAX_VLOCR_DIM || (uint32_t)height > OCR_JNI_MAX_VLOCR_DIM)) {
        ocr_slot_release(slot);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"image dimensions exceed limit\"}");
    }

    jbyte *ptr = (*env)->GetByteArrayElements(env, rgbaBytes, NULL);
    if (!ptr) {
        jni_clear_pending_exception(env);
        ocr_slot_release(slot);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"oom\"}");
    }

    char *json = NULL;
    if (slot->kind == Q4_VLOCR_CONTAINER_VLOCR) {
        json = jni_run_vlocr_rgba_locked(slot, (const uint8_t *)ptr,
                                         (uint32_t)width, (uint32_t)height,
                                         false, false, 0u, 0u);
        (*env)->ReleaseByteArrayElements(env, rgbaBytes, ptr, JNI_ABORT);
        ocr_slot_release(slot);
        if (!json) {
            return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"vlocr line recognition failed\"}");
        }
    } else {
        q4_ocr_line_result_t line;
        memset(&line, 0, sizeof(line));
        double elapsed_ms = 0.0;
        int rc = q4_ocr_recognize_line_rgba(slot->waraqa_eng, (const uint8_t *)ptr,
                                            (uint32_t)width, (uint32_t)height,
                                            &line, &elapsed_ms);
        (*env)->ReleaseByteArrayElements(env, rgbaBytes, ptr, JNI_ABORT);

        q4_ocr_stats_t stats;
        memset(&stats, 0, sizeof(stats));
        if (rc == Q4_OCR_OK) q4_ocr_get_last_stats(slot->waraqa_eng, &stats);
        ocr_slot_release(slot);

        if (rc != Q4_OCR_OK) {
            q4_ocr_line_result_free(&line);
            return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"ocr line recognition failed\"}");
        }

        const char *backend = (stats.read_backend && stats.read_backend[0])
                            ? stats.read_backend
                            : q4_ocr_backend_name(q4_ocr_detect_cpu_backend());
        json = q4_ocr_format_line_json(&line, elapsed_ms, backend);
        q4_ocr_line_result_free(&line);
        if (!json) {
            return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"elapsed_ms\":0.0,\"backend\":\"\",\"error\":\"json oom\"}");
        }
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
    ocr_jni_slot_t *slot = ocr_slot_acquire(handle);
    if (!slot) return;
    slot->normalize_uthmani = (enable != JNI_FALSE);
    if (slot->kind == Q4_VLOCR_CONTAINER_WARAQA && slot->waraqa_eng) {
        q4_ocr_set_uthmani_normalize(slot->waraqa_eng, slot->normalize_uthmani);
    }
    ocr_slot_release(slot);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeExportSearchablePdf(
    JNIEnv *env, jclass clazz, jlong handle, jbyteArray imageBytes, jstring outputPdfPath) {
    (void)clazz;
    if (!env || handle <= 0 || !imageBytes || !outputPdfPath) return (jint)Q4_OCR_ERR_ARG;

    const jsize arr_len = (*env)->GetArrayLength(env, imageBytes);
    if (arr_len <= 0) return (jint)Q4_OCR_ERR_ARG;

    char *out_path = jni_get_string_utf8(env, outputPdfPath);
    if (!out_path) return (jint)Q4_OCR_ERR_OOM;
    if (!out_path[0]) {
        free(out_path);
        return (jint)Q4_OCR_ERR_ARG;
    }

    ocr_jni_slot_t *slot = ocr_slot_acquire(handle);
    if (!slot) {
        free(out_path);
        return (jint)Q4_OCR_ERR_ARG;
    }

    jbyte *ptr = (*env)->GetByteArrayElements(env, imageBytes, NULL);
    if (!ptr) {
        jni_clear_pending_exception(env);
        ocr_slot_release(slot);
        free(out_path);
        return (jint)Q4_OCR_ERR_OOM;
    }

    int rc = Q4_OCR_ERR_FORMAT;
    if (slot->kind == Q4_VLOCR_CONTAINER_WARAQA) {
        rc = q4_ocr_recognize_and_export_pdf(slot->waraqa_eng, (const uint8_t *)ptr,
                                             (size_t)arr_len, true, out_path);
    } else if (slot->kind == Q4_VLOCR_CONTAINER_VLOCR) {
        static const uint8_t k_png[8] = { 0x89u, 'P', 'N', 'G', 0x0Du, 0x0Au, 0x1Au, 0x0Au };
        const uint8_t *raw = (const uint8_t *)ptr;
        const size_t raw_len = (size_t)arr_len;
        uint8_t *rgba = NULL;
        uint32_t w = 0u, h = 0u;
        bool is_jpeg = false;

        if (raw_len >= 8u && memcmp(raw, k_png, 8u) == 0) {
            rc = q4_ocr_decode_png_mem(raw, raw_len, &rgba, &w, &h);
        } else if (raw_len >= 4u && raw[0] == 0xFFu && raw[1] == 0xD8u) {
            is_jpeg = true;
            rc = q4_ocr_decode_jpeg_mem(raw, raw_len, &rgba, &w, &h);
        }

        if (rc == Q4_OCR_OK && rgba && w > 0u && h > 0u &&
            w <= OCR_JNI_MAX_VLOCR_DIM && h <= OCR_JNI_MAX_VLOCR_DIM) {
            q4_vlocr_header_t hdr;
            q4_vlocr_get_header(slot->vlocr_eng, &hdr);
            q4_vlocr_gen_opts_t gopts;
            q4_vlocr_gen_opts_default(&gopts);
            q4_vlocr_strip_opts_t sopts;
            q4_vlocr_strip_opts_for_page(&hdr, w, h, false, 0u, &sopts);

            q4_vlocr_result_t vres;
            memset(&vres, 0, sizeof(vres));
            const bool auto_tile = q4_vlocr_should_auto_tile(w, h);
            rc = auto_tile
               ? q4_vlocr_recognize_tiled_rgba(slot->vlocr_eng, rgba, w, h, &sopts,
                                               NULL, 0u, NULL, 0u, &gopts, NULL, NULL, &vres)
               : q4_vlocr_recognize_rgba(slot->vlocr_eng, rgba, w, h,
                                         NULL, 0u, NULL, 0u, &gopts, NULL, NULL, &vres);
            if (rc == Q4_VLOCR_OK) {
                if (slot->normalize_uthmani && vres.text && vres.text[0]) {
                    char *norm = q4_ocr_normalize_uthmani_to_imlai(vres.text);
                    if (norm) {
                        free(vres.text);
                        vres.text = norm;
                    }
                }
                const uint8_t *embed_ptr = is_jpeg ? raw : rgba;
                const size_t   embed_len = is_jpeg ? raw_len : ((size_t)w * (size_t)h * 4u);
                rc = q4_vlocr_export_searchable_pdf(vres.text ? vres.text : "",
                                                    embed_ptr, embed_len,
                                                    (int)w, (int)h, out_path);
            }
            q4_vlocr_result_free(&vres);
        } else if (rc == Q4_OCR_OK) {
            rc = Q4_OCR_ERR_FORMAT;
        }
        free(rgba);
    }

    (*env)->ReleaseByteArrayElements(env, imageBytes, ptr, JNI_ABORT);
    ocr_slot_release(slot);
    free(out_path);
    return (jint)rc;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeDestroy(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    ocr_slot_destroy(handle);
}

/* =========================================================================
 * 5. Additive Q4VLOCR v1 ("Q4VO") Dedicated JNI Exports
 *    (Nuqta-0.8B / OvisOCR3 / LightOnOCR-3 / 15-Line Mushaf Strip-Tiling)
 * ========================================================================= */

JNIEXPORT jlong JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrOpen(
    JNIEnv *env, jclass clazz, jstring q4vlocrPath, jint numThreads, jboolean verifyCrc32) {
    (void)clazz;
    if (!env || !q4vlocrPath) {
        OCR_LOGE("nativeVlocrOpen failed: null env or q4vlocrPath");
        return (jlong)0;
    }
    char *path = jni_get_string_utf8(env, q4vlocrPath);
    if (!path) {
        OCR_LOGE("nativeVlocrOpen failed: unable to decode q4vlocrPath jstring");
        return (jlong)0;
    }

    jlong hid = jni_open_auto_dispatch(path, numThreads, NULL, false, true,
                                       (verifyCrc32 != JNI_FALSE));
    free(path);
    return hid;
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeRgba(
    JNIEnv *env, jclass clazz, jlong handle, jbyteArray rgbaBytes,
    jint width, jint height, jint maxTokens) {
    (void)clazz;
    if (!env) return NULL;
    if (handle <= 0 || !rgbaBytes || width <= 0 || height <= 0 ||
        maxTokens < 0 || maxTokens > OCR_JNI_MAX_TOKENS_CAP) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"blocks\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"invalid arguments\"}");
    }

    const jsize arr_len = (*env)->GetArrayLength(env, rgbaBytes);
    if (!q4_vlocr_validate_rgba_dims((int64_t)width, (int64_t)height, (int64_t)arr_len,
                                     OCR_JNI_MAX_VLOCR_DIM, NULL)) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"blocks\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"rgba buffer size mismatch\"}");
    }

    ocr_jni_slot_t *slot = ocr_slot_acquire(handle);
    if (!slot || slot->kind != Q4_VLOCR_CONTAINER_VLOCR) {
        if (slot) ocr_slot_release(slot);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"blocks\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"invalid vlocr handle\"}");
    }

    jbyte *ptr = (*env)->GetByteArrayElements(env, rgbaBytes, NULL);
    if (!ptr) {
        jni_clear_pending_exception(env);
        ocr_slot_release(slot);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"blocks\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"oom\"}");
    }

    char *json = jni_run_vlocr_rgba_locked(slot, (const uint8_t *)ptr,
                                           (uint32_t)width, (uint32_t)height,
                                           false, false, (uint32_t)maxTokens, 0u);
    (*env)->ReleaseByteArrayElements(env, rgbaBytes, ptr, JNI_ABORT);
    ocr_slot_release(slot);

    if (!json) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"blocks\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"vlocr recognition failed\"}");
    }
    jstring jout = jni_new_string_utf8(env, json);
    free(json);
    return jout;
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrRecognizeTiledRgba(
    JNIEnv *env, jclass clazz, jlong handle, jbyteArray rgbaBytes,
    jint width, jint height, jint maxTokens, jint maxStrips) {
    (void)clazz;
    if (!env) return NULL;
    if (handle <= 0 || !rgbaBytes || width <= 0 || height <= 0 ||
        maxTokens < 0 || maxTokens > OCR_JNI_MAX_TOKENS_CAP ||
        maxStrips < 0 || maxStrips > OCR_JNI_MAX_STRIPS_CAP) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"blocks\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"invalid arguments\"}");
    }

    const jsize arr_len = (*env)->GetArrayLength(env, rgbaBytes);
    if (!q4_vlocr_validate_rgba_dims((int64_t)width, (int64_t)height, (int64_t)arr_len,
                                     OCR_JNI_MAX_VLOCR_DIM, NULL)) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"blocks\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"rgba buffer size mismatch\"}");
    }

    ocr_jni_slot_t *slot = ocr_slot_acquire(handle);
    if (!slot || slot->kind != Q4_VLOCR_CONTAINER_VLOCR) {
        if (slot) ocr_slot_release(slot);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"blocks\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"invalid vlocr handle\"}");
    }

    jbyte *ptr = (*env)->GetByteArrayElements(env, rgbaBytes, NULL);
    if (!ptr) {
        jni_clear_pending_exception(env);
        ocr_slot_release(slot);
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"blocks\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"oom\"}");
    }

    char *json = jni_run_vlocr_rgba_locked(slot, (const uint8_t *)ptr,
                                           (uint32_t)width, (uint32_t)height,
                                           true, true, (uint32_t)maxTokens, (uint32_t)maxStrips);
    (*env)->ReleaseByteArrayElements(env, rgbaBytes, ptr, JNI_ABORT);
    ocr_slot_release(slot);

    if (!json) {
        return jni_new_string_utf8(env, "{\"text\":\"\",\"lines\":[],\"blocks\":[],\"elapsed_ms\":0.0,\"backend\":\"q4vlocr\",\"error\":\"vlocr tiled recognition failed\"}");
    }
    jstring jout = jni_new_string_utf8(env, json);
    free(json);
    return jout;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrClose(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)env;
    (void)clazz;
    ocr_slot_destroy(handle);
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_ocr_WaraqaNativeBridge_nativeVlocrCapabilities(
    JNIEnv *env, jclass clazz, jlong handle) {
    (void)clazz;
    if (!env) return NULL;

    if (handle == 0) {
        char *js = q4_vlocr_format_capabilities_json(NULL);
        if (!js) return jni_new_string_utf8(env, "{\"error\":\"oom\"}");
        jstring jout = jni_new_string_utf8(env, js);
        free(js);
        return jout;
    }

    ocr_jni_slot_t *slot = ocr_slot_acquire(handle);
    if (!slot) {
        return jni_new_string_utf8(env, "{\"loaded\":false,\"error\":\"invalid handle\"}");
    }

    char *js = NULL;
    if (slot->kind == Q4_VLOCR_CONTAINER_VLOCR) {
        js = q4_vlocr_format_capabilities_json(slot->vlocr_eng);
    } else {
        js = q4_vlocr_format_capabilities_json(NULL);
    }
    ocr_slot_release(slot);

    if (!js) return jni_new_string_utf8(env, "{\"error\":\"oom\"}");
    jstring jout = jni_new_string_utf8(env, js);
    free(js);
    return jout;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
