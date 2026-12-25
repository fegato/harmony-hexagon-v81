/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_jni.c — Android 16 JNI Bridge for libharmony_image_engine.so
 *
 * Exact JNI ABI matching com.harmony.qwen4.service.HarmonyImageNative:
 *   - nativeImageOpen(ditPath, tePath, vaePath, dspLibDir): Int
 *   - nativeImageGenerate(prompt, refImagePath, width, height, steps, seed,
 *                         outPngPath, callback): Int
 *   - nativeImageCancel(): Unit
 *   - nativeImageClose(): Unit
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <jni.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ANDROID__)
#include <android/log.h>
#define IMG_LOGI(...) __android_log_print(ANDROID_LOG_INFO,  "HarmonyImage", __VA_ARGS__)
#define IMG_LOGW(...) __android_log_print(ANDROID_LOG_WARN,  "HarmonyImage", __VA_ARGS__)
#define IMG_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "HarmonyImage", __VA_ARGS__)
#else
#define IMG_LOGI(...) ((void)0)
#define IMG_LOGW(...) ((void)0)
#define IMG_LOGE(...) ((void)0)
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

static pthread_mutex_t  g_img_mu         = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t   g_img_cv         = PTHREAD_COND_INITIALIZER;
static q4_img_engine_t *g_img_eng        = NULL;
static bool             g_img_opening    = false;
static bool             g_img_generating = false;
static bool             g_img_closing    = false;

static char *dup_jstr_opt(JNIEnv *env, jstring js) {
    if (!env || !js) return NULL;
    const jsize u16_len = (*env)->GetStringLength(env, js);
    if (u16_len <= 0) return NULL;
    const jchar *u16 = (*env)->GetStringChars(env, js, NULL);
    if (!u16) return NULL;
    size_t utf8_len = 0u;
    int rc = q4_img_utf16_to_utf8((const uint16_t *)u16, (size_t)u16_len, NULL, 0u, &utf8_len);
    char *copy = NULL;
    if (rc == Q4_IMG_OK && utf8_len > 0u) {
        copy = (char *)malloc(utf8_len + 1u);
        if (copy) {
            size_t written = 0u;
            if (q4_img_utf16_to_utf8((const uint16_t *)u16, (size_t)u16_len,
                                     copy, utf8_len + 1u, &written) != Q4_IMG_OK ||
                written == 0u) {
                free(copy);
                copy = NULL;
            }
        }
    }
    (*env)->ReleaseStringChars(env, js, u16);
    return copy;
}

typedef struct jni_progress_ctx {
    JNIEnv   *env;
    jobject   callback;
    jmethodID on_step_mid;
} jni_progress_ctx_t;

static bool jni_progress_trampoline(uint32_t step,
                                    uint32_t total_steps,
                                    const uint8_t *preview_rgb,
                                    uint32_t preview_w,
                                    uint32_t preview_h,
                                    void *user) {
    jni_progress_ctx_t *jc = (jni_progress_ctx_t *)user;
    if (!jc || !jc->env || !jc->callback || !jc->on_step_mid) return true;

    JNIEnv *env = jc->env;
    jbyteArray jarr = NULL;
    if (preview_rgb && preview_w > 0u && preview_h > 0u) {
        jsize nbytes = (jsize)((size_t)preview_w * (size_t)preview_h * 3u);
        jarr = (*env)->NewByteArray(env, nbytes);
        if (jarr) {
            (*env)->SetByteArrayRegion(env, jarr, 0, nbytes, (const jbyte *)preview_rgb);
        }
    }

    jboolean keep = (*env)->CallBooleanMethod(env, jc->callback, jc->on_step_mid,
                                              (jint)step, (jint)total_steps,
                                              jarr, (jint)preview_w, (jint)preview_h);
    if (jarr) {
        (*env)->DeleteLocalRef(env, jarr);
    }
    if ((*env)->ExceptionCheck(env)) {
        (*env)->ExceptionClear(env);
        return false;
    }
    return (keep == JNI_TRUE);
}

static void close_image_engine_internal_ex(bool caller_holds_opening) {
    pthread_mutex_lock(&g_img_mu);
    if (g_img_eng) {
        q4_img_engine_cancel(g_img_eng);
    }
    while (g_img_generating || g_img_closing || (!caller_holds_opening && g_img_opening)) {
        pthread_cond_wait(&g_img_cv, &g_img_mu);
    }
    g_img_closing = true;
    q4_img_engine_t *eng = g_img_eng;
    g_img_eng = NULL;
    pthread_mutex_unlock(&g_img_mu);

    if (eng) {
        q4_img_engine_close(eng);
    }

    pthread_mutex_lock(&g_img_mu);
    g_img_closing = false;
    pthread_cond_broadcast(&g_img_cv);
    pthread_mutex_unlock(&g_img_mu);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_service_HarmonyImageNative_nativeImageOpen(
    JNIEnv *env,
    jclass  clazz,
    jstring jDitPath,
    jstring jTePath,
    jstring jVaePath,
    jstring jDspLibDir) {
    (void)clazz;

    pthread_mutex_lock(&g_img_mu);
    if (g_img_opening || g_img_generating || g_img_closing) {
        pthread_mutex_unlock(&g_img_mu);
        IMG_LOGW("nativeImageOpen rejected: open/generate/close already in progress");
        return (jint)Q4_IMG_ERR_ARG;
    }
    g_img_opening = true;
    pthread_mutex_unlock(&g_img_mu);

    close_image_engine_internal_ex(true);

    char *dit_path = dup_jstr_opt(env, jDitPath);
    char *te_path  = dup_jstr_opt(env, jTePath);
    char *vae_path = dup_jstr_opt(env, jVaePath);
    char *dsp_dir  = dup_jstr_opt(env, jDspLibDir);

    if (!dit_path) {
        free(te_path); free(vae_path); free(dsp_dir);
        pthread_mutex_lock(&g_img_mu);
        g_img_opening = false;
        pthread_cond_broadcast(&g_img_cv);
        pthread_mutex_unlock(&g_img_mu);
        IMG_LOGE("nativeImageOpen: ditPath is empty");
        return (jint)Q4_IMG_ERR_ARG;
    }

    q4_img_open_cfg_t cfg;
    q4_img_open_cfg_default(&cfg);
    cfg.dit_path      = dit_path;
    cfg.te_path       = te_path;
    cfg.vae_path      = vae_path;
    cfg.dsp_lib_dir   = dsp_dir;
    /* Commercial Guard enforced by default; explicit BYOM opt-in via HARMONY_IMAGE_ALLOW_BYOM=1 */
    const char *byom_env = getenv("HARMONY_IMAGE_ALLOW_BYOM");
    cfg.allow_byom = (byom_env && byom_env[0] == '1');

    /* App-private verified-pack stamp cache (#83): skips full 16 GiB SHA-256 re-hash across
     * ephemeral :image respawns ONLY when (dev, ino, size, mtime, 4096B-header-SHA256) match
     * a 0600 uid-owned stamp in a verified app-private directory (never /tmp). */
    char verify_cache_dir[512];
    const bool has_verify_cache = q4_img_verify_cache_resolve_dir(
        dit_path, verify_cache_dir, sizeof(verify_cache_dir), true);
    bool all_stamps_valid = false;
    if (has_verify_cache) {
        all_stamps_valid = q4_img_verify_cache_check(verify_cache_dir, dit_path);
        if (all_stamps_valid && te_path) {
            all_stamps_valid = q4_img_verify_cache_check(verify_cache_dir, te_path);
        }
        if (all_stamps_valid && vae_path) {
            all_stamps_valid = q4_img_verify_cache_check(verify_cache_dir, vae_path);
        }
    }
    cfg.verify_sha256 = !all_stamps_valid;

    q4_img_engine_t *eng = NULL;
    char err[256] = {0};
    int rc = q4_img_engine_open(&cfg, &eng, err, sizeof(err));

    if (rc == Q4_IMG_OK && eng && has_verify_cache && cfg.verify_sha256) {
        (void)q4_img_verify_cache_record(verify_cache_dir, dit_path);
        if (te_path)  (void)q4_img_verify_cache_record(verify_cache_dir, te_path);
        if (vae_path) (void)q4_img_verify_cache_record(verify_cache_dir, vae_path);
    }

    free(dit_path);
    free(te_path);
    free(vae_path);
    free(dsp_dir);

    if (rc != Q4_IMG_OK || !eng) {
        pthread_mutex_lock(&g_img_mu);
        g_img_opening = false;
        pthread_cond_broadcast(&g_img_cv);
        pthread_mutex_unlock(&g_img_mu);
        IMG_LOGE("nativeImageOpen failed (rc=%d): %s", rc, err);
        return (jint)(rc != 0 ? rc : Q4_IMG_ERR_IO);
    }

    q4_img_dsp_caps_t caps;
    q4_img_engine_get_caps(eng, &caps);

    pthread_mutex_lock(&g_img_mu);
    g_img_eng     = eng;
    g_img_opening = false;
    pthread_cond_broadcast(&g_img_cv);
    pthread_mutex_unlock(&g_img_mu);

    IMG_LOGI("nativeImageOpen OK: backend=%s dma40=%d verify_cache=%s",
             caps.backend_name, caps.dma40_supported ? 1 : 0,
             all_stamps_valid ? "hit" : (has_verify_cache ? "miss-recorded" : "disabled"));
    return 0;
}

static jint jni_image_generate_impl(JNIEnv  *env,
                                    jstring  jPrompt,
                                    jstring  jRefImagePath,
                                    jint     width,
                                    jint     height,
                                    jint     steps,
                                    jlong    seed,
                                    jint     layerCount,
                                    jboolean outputRgba,
                                    jstring  jOutPngPath,
                                    jobject  jCallback) {
    if (layerCount < 0 || (uint32_t)layerCount > Q4_IMG_MING_MAX_LAYERS) {
        return (jint)Q4_IMG_ERR_ARG;
    }

    pthread_mutex_lock(&g_img_mu);
    if (!g_img_eng || g_img_opening || g_img_generating || g_img_closing) {
        pthread_mutex_unlock(&g_img_mu);
        return (jint)Q4_IMG_ERR_ARG;
    }
    q4_img_engine_t *eng = g_img_eng;
    g_img_generating = true;
    pthread_mutex_unlock(&g_img_mu);

    char *prompt   = dup_jstr_opt(env, jPrompt);
    char *ref_path = dup_jstr_opt(env, jRefImagePath);
    char *out_path = dup_jstr_opt(env, jOutPngPath);

    jni_progress_ctx_t jctx;
    memset(&jctx, 0, sizeof(jctx));
    bool has_cb = false;
    if (jCallback) {
        jclass cb_cls = (*env)->GetObjectClass(env, jCallback);
        if (cb_cls) {
            jmethodID mid = (*env)->GetMethodID(env, cb_cls, "onStepProgress", "(II[BII)Z");
            (*env)->DeleteLocalRef(env, cb_cls);
            if ((*env)->ExceptionCheck(env)) {
                (*env)->ExceptionClear(env);
            } else if (mid) {
                jctx.env         = env;
                jctx.callback    = jCallback;
                jctx.on_step_mid = mid;
                has_cb           = true;
            }
        }
    }

    q4_img_gen_req_t req;
    memset(&req, 0, sizeof(req));
    req.prompt         = prompt ? prompt : "";
    req.ref_image_path = ref_path;
    req.width          = (width  > 0) ? (uint32_t)width  : 1024u;
    req.height         = (height > 0) ? (uint32_t)height : 1024u;
    req.steps          = (steps  > 0) ? (uint32_t)steps  : 0u;
    req.seed           = (int64_t)seed;
    req.layer_count    = (layerCount > 0) ? (uint32_t)layerCount : 1u;
    req.output_rgba    = (outputRgba == JNI_TRUE) || (req.layer_count > 1u);
    req.out_png_path   = out_path;
    req.progress_cb    = has_cb ? jni_progress_trampoline : NULL;
    req.progress_user  = has_cb ? &jctx : NULL;
    /* Honor Android 8 GB / memory-tier env overrides (HARMONY_IMG_DIT_CACHE_MB,
     * HARMONY_IMG_DISABLE_GPU_VAE) end-to-end while keeping auto-detect fallback. */
    q4_img_gen_req_apply_env_overrides(&req);

    q4_img_gen_stats_t stats;
    int rc = q4_img_engine_generate(eng, &req, &stats);

    free(prompt);
    free(ref_path);
    free(out_path);

    pthread_mutex_lock(&g_img_mu);
    g_img_generating = false;
    pthread_cond_broadcast(&g_img_cv);
    pthread_mutex_unlock(&g_img_mu);

    IMG_LOGI("nativeImageGenerate rc=%d steps=%u layers=%u vis=%d cache_mb=%d no_gpu_vae=%d total=%.1f ms (te=%.1f dit=%.1f vae=%.1f)",
             rc, stats.steps_completed,
             (stats.layers_generated > 0u) ? stats.layers_generated : 1u,
             stats.te_used_vision ? 1 : 0,
             (int)req.dit_cache_mb, req.disable_gpu_vae ? 1 : 0,
             stats.total_ms, stats.stage1_te_ms, stats.stage2_dit_ms, stats.stage3_vae_ms);
    return (jint)rc;
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_service_HarmonyImageNative_nativeImageGenerate(
    JNIEnv *env,
    jclass  clazz,
    jstring jPrompt,
    jstring jRefImagePath,
    jint    width,
    jint    height,
    jint    steps,
    jlong   seed,
    jstring jOutPngPath,
    jobject jCallback) {
    (void)clazz;
    return jni_image_generate_impl(env, jPrompt, jRefImagePath, width, height, steps, seed,
                                   1, JNI_FALSE, jOutPngPath, jCallback);
}

/* Additive v3.1 optional JNI entry for Ming-Image-0.2-Design-Layer (g_cnt=1..8 RGBA layers).
 * All 4 frozen Play JNI exports above/below stay 100% signature-untouched. */
JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_service_HarmonyImageNative_nativeImageGenerateLayered(
    JNIEnv  *env,
    jclass   clazz,
    jstring  jPrompt,
    jstring  jRefImagePath,
    jint     width,
    jint     height,
    jint     steps,
    jlong    seed,
    jint     layerCount,
    jboolean outputRgba,
    jstring  jOutPngPath,
    jobject  jCallback) {
    (void)clazz;
    return jni_image_generate_impl(env, jPrompt, jRefImagePath, width, height, steps, seed,
                                   layerCount, outputRgba, jOutPngPath, jCallback);
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_service_HarmonyImageNative_nativeImageCancel(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    pthread_mutex_lock(&g_img_mu);
    if (g_img_eng) {
        q4_img_engine_cancel(g_img_eng);
    }
    pthread_mutex_unlock(&g_img_mu);
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_service_HarmonyImageNative_nativeImageClose(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    close_image_engine_internal_ex(false);
}

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *reserved) {
    (void)vm;
    (void)reserved;
    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM *vm, void *reserved) {
    (void)vm;
    (void)reserved;
    close_image_engine_internal_ex(false);
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
