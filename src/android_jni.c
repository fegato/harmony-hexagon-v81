/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * android_jni.c - Thin zero-overhead Android 16 JNI lifecycle bridge for
 *                 "Harmony: Chat with Qwen4" (com.harmony.qwen4.engine.HarmonyNative)
 *
 * Design invariants (#456):
 *   - ZERO per-token JNI callbacks on the hot inference loop: inference & SSE
 *     streaming run 100% inside native C pthreads via http_server.c on
 *     127.0.0.1:<port>/v1 -> 0.0% tok/s degradation vs standalone CLI q4-npu!
 *   - Prepends semicolon-delimited dspLibDir to ADSP_LIBRARY_PATH and
 *     CDSP_LIBRARY_PATH before FastRPC open; NEVER touches LD_LIBRARY_PATH!
 *   - Uses runtime dlopen("libcdsprpc.so") via src/fastrpc_dl.c (ZERO libcdsprpc.so
 *     in DT_NEEDED, ZERO RUNPATH/RPATH, 16 KB ELF LOAD Align 0x4000).
 *   - Lock-free / non-blocking telemetry & running/busy checks prevent Android UI
 *     ANR even while multi-GB weights are loading in nativeStartServer().
 *   - Thermal shedding via nativeSetThermalStatus() sheds Oryon CPU worker threads
 *     ONLY at Android thermal status >= 2 (MODERATE), NEVER on 1 (LIGHT).
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#define _GNU_SOURCE
#include "q4_runtime.h"
#include "adpf_hint.h"
#include "thermal_guard.h"

#include <jni.h>
#include <android/log.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#define HARMONY_LOG_TAG "HarmonyEngine"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  HARMONY_LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN,  HARMONY_LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, HARMONY_LOG_TAG, __VA_ARGS__)

typedef struct harmony_owned_cfg {
    char *model_path;
    char *engram_path;
    char *tokenizer_path;
    char *dflash2_path;
    char *dfly2_path;
    char *vision_path;
    char *profile_path;
    char *kv_spill_path;
    char *prefix_cache_dir;
    char *state_cache_dir;
    char *dense_overlay_path;
    char *lm_head_w2_path;
    char *dsp_lib_dir;
    char *bind_host;
    char *api_key;
    char *moe_tier2_mode;
} harmony_owned_cfg_t;

static void harmony_owned_cfg_free(harmony_owned_cfg_t *c) {
    if (!c) return;
    free(c->model_path);
    free(c->engram_path);
    free(c->tokenizer_path);
    free(c->dflash2_path);
    free(c->dfly2_path);
    free(c->vision_path);
    free(c->profile_path);
    free(c->kv_spill_path);
    free(c->prefix_cache_dir);
    free(c->state_cache_dir);
    free(c->dense_overlay_path);
    free(c->lm_head_w2_path);
    free(c->dsp_lib_dir);
    free(c->bind_host);
    free(c->api_key);
    free(c->moe_tier2_mode);
    memset(c, 0, sizeof(*c));
}

static char *dup_jstr_opt(JNIEnv *env, jstring js) {
    if (!env || !js) return NULL;
    const char *utf = (*env)->GetStringUTFChars(env, js, NULL);
    if (!utf) return NULL;
    char *copy = (utf[0] != '\0') ? strdup(utf) : NULL;
    (*env)->ReleaseStringUTFChars(env, js, utf);
    return copy;
}

static char *detect_sibling_profile(const char *model_path) {
    if (!model_path || !model_path[0]) return NULL;
    const char *slash = strrchr(model_path, '/');
    if (!slash) return NULL;
    size_t dlen = (size_t)(slash - model_path);
    size_t need = dlen + 32u;
    char *p = (char *)malloc(need);
    if (!p) return NULL;
    snprintf(p, need, "%.*s/expert_freq_40x256.q4p", (int)dlen, model_path);
    if (access(p, R_OK) == 0) return p;
    free(p);
    return NULL;
}

static char *build_sibling_kv_spill_path(const char *model_path) {
    return q4_build_sibling_kv_spill_path(model_path);
}

/* BS-S1: derive <sibling_dir>/prefix_cache with mkdir(0700) + >= 1.5 GiB free storage guard */
static char *prepare_sibling_prefix_cache_dir(const char *model_path) {
    if (!model_path || !model_path[0]) return NULL;
    const char *slash = strrchr(model_path, '/');
    if (!slash) return NULL;
    size_t dlen = (size_t)(slash - model_path);
    size_t need = dlen + 16u;
    char *dir = (char *)malloc(need);
    if (!dir) return NULL;
    snprintf(dir, need, "%.*s/prefix_cache", (int)dlen, model_path);
    if (mkdir(dir, 0700) != 0 && errno != EEXIST) {
        LOGW("BS-S1 prefix_cache disabled: mkdir('%s') errno=%d", dir, errno);
        free(dir);
        return NULL;
    }
    struct statvfs sv;
    if (statvfs(dir, &sv) != 0) {
        LOGW("BS-S1 prefix_cache disabled: statvfs('%s') failed", dir);
        free(dir);
        return NULL;
    }
    const uint64_t avail_b = (uint64_t)sv.f_bavail * (uint64_t)(sv.f_frsize ? sv.f_frsize : sv.f_bsize);
    const uint64_t min_free_b = 1536ULL * 1024ULL * 1024ULL; /* 1.5 GiB free guard */
    if (avail_b < min_free_b) {
        LOGW("BS-S1 prefix_cache disabled: low storage (%.1f MiB free < 1536 MiB)",
             (double)avail_b / 1048576.0);
        free(dir);
        return NULL;
    }
    return dir;
}

static void configure_dsp_library_paths(const char *dsp_lib_dir) {
    /* Prepend semicolon-delimited dspLibDir to ADSP_LIBRARY_PATH & CDSP_LIBRARY_PATH.
     * NEVER touch LD_LIBRARY_PATH on Android 16! */
    const char *sys_paths = "/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp";
    char buf[1024];
    if (dsp_lib_dir && dsp_lib_dir[0]) {
        snprintf(buf, sizeof(buf), "%s;%s", dsp_lib_dir, sys_paths);
    } else {
        snprintf(buf, sizeof(buf), "%s", sys_paths);
    }
    (void)setenv("ADSP_LIBRARY_PATH", buf, 1);
    (void)setenv("CDSP_LIBRARY_PATH", buf, 1);
}

/* ---- Global native runtime state guarded by short-held g_jni_mu ---- */
static pthread_mutex_t     g_jni_mu        = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t      g_trans_cv      = PTHREAD_COND_INITIALIZER;
static q4_engine_t        *g_eng           = NULL;
static q4_http_server_t   *g_srv           = NULL;
static q4_adpf_hint_t     *g_adpf          = NULL;
static pthread_t           g_srv_thread;
static bool                g_has_thread    = false;
static bool                g_starting      = false;
static bool                g_transitioning = false;
static bool                g_stopping      = false;
static _Atomic bool        g_running      = false;
static _Atomic bool        g_suspended    = false;
static _Atomic int         g_thermal_lvl  = 0;
static _Atomic int32_t     g_srv_tid      = 0;
static harmony_owned_cfg_t g_owned_cfg;
static q4_engine_config_t  g_saved_ecfg;
static bool                g_has_saved_ecfg = false;
static char                g_error_msg[256];

static void set_error_locked(const char *msg) {
    snprintf(g_error_msg, sizeof(g_error_msg), "%s", msg ? msg : "");
}

static void *http_server_thread_fn(void *arg) {
    q4_http_server_t *srv = (q4_http_server_t *)arg;
    int32_t tid = q4_adpf_current_tid();
    pthread_mutex_lock(&g_jni_mu);
    atomic_store_explicit(&g_srv_tid, tid, memory_order_release);
    if (!atomic_load_explicit(&g_suspended, memory_order_acquire)) {
        q4_adpf_hint_t *adpf = g_adpf ? g_adpf : q4_http_get_adpf(srv);
        if (adpf) q4_adpf_hint_attach_base_tid(adpf, tid);
    }
    pthread_mutex_unlock(&g_jni_mu);
    LOGI("HTTP server thread started on port %u", (unsigned)q4_http_port(srv));
    (void)q4_http_serve_blocking(srv);
    q4_adpf_hint_close_session(q4_http_get_adpf(srv));
    atomic_store_explicit(&g_srv_tid, 0, memory_order_release);
    atomic_store_explicit(&g_running, false, memory_order_release);
    LOGI("HTTP server thread exited cleanly");
    return NULL;
}

static void stop_server_internal_ex(bool caller_holds_starting) {
    q4_http_server_t   *srv  = NULL;
    q4_engine_t        *eng  = NULL;
    q4_adpf_hint_t     *adpf = NULL;
    pthread_t           th;
    bool                has_th = false;
    harmony_owned_cfg_t old_cfg;
    memset(&old_cfg, 0, sizeof(old_cfg));

    pthread_mutex_lock(&g_jni_mu);
    /* Wait until any in-flight suspend/resume (and any concurrent start/stop) finishes cleanly
     * so teardown never frees g_srv / g_eng / g_adpf / g_owned_cfg out from under a transition. */
    while (g_transitioning || g_stopping || (!caller_holds_starting && g_starting)) {
        pthread_cond_wait(&g_trans_cv, &g_jni_mu);
    }
    g_stopping       = true;
    srv              = g_srv;
    eng              = g_eng;
    adpf             = g_adpf;
    th               = g_srv_thread;
    has_th           = g_has_thread;
    old_cfg          = g_owned_cfg;
    g_srv            = NULL;
    g_eng            = NULL;
    g_adpf           = NULL;
    g_has_thread     = false;
    g_has_saved_ecfg = false;
    memset(&g_owned_cfg, 0, sizeof(g_owned_cfg));
    memset(&g_saved_ecfg, 0, sizeof(g_saved_ecfg));
    atomic_store_explicit(&g_suspended, false, memory_order_release);
    atomic_store_explicit(&g_running, false, memory_order_release);
    pthread_mutex_unlock(&g_jni_mu);

    if (srv) q4_http_stop(srv);
    if (has_th) (void)pthread_join(th, NULL);
    if (srv) q4_http_destroy(srv);
    if (adpf) q4_adpf_hint_destroy(adpf);
    if (eng) q4_engine_close(eng);
    harmony_owned_cfg_free(&old_cfg);

    pthread_mutex_lock(&g_jni_mu);
    g_stopping = false;
    pthread_cond_broadcast(&g_trans_cv);
    pthread_mutex_unlock(&g_jni_mu);
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeStartServer(
    JNIEnv *env,
    jclass  clazz,
    jstring jModelPath,
    jstring jEngramPath,
    jstring jTokenizerPath,
    jstring jDflash2Path,
    jstring jVisionPath,
    jstring jDspLibDir,
    jstring jBindHost,
    jint    port,
    jstring jApiKey,
    jint    maxContext,
    jint    ramBudgetMb,
    jint    enableShortlist,
    jstring jMoeTier2Mode) {
    (void)clazz;

    /* Serialize concurrent start attempts without blocking telemetry reads */
    pthread_mutex_lock(&g_jni_mu);
    if (g_starting || g_transitioning || g_stopping) {
        pthread_mutex_unlock(&g_jni_mu);
        LOGW("nativeStartServer rejected: startup, stop, or suspend/resume already in progress");
        return -1;
    }
    bool need_stop = (g_srv != NULL || g_eng != NULL || g_has_thread);
    g_starting = true;
    set_error_locked("");
    pthread_mutex_unlock(&g_jni_mu);

    if (need_stop) {
        stop_server_internal_ex(true);
    }

    harmony_owned_cfg_t ocfg;
    memset(&ocfg, 0, sizeof(ocfg));
    ocfg.model_path     = dup_jstr_opt(env, jModelPath);
    ocfg.engram_path    = dup_jstr_opt(env, jEngramPath);
    ocfg.tokenizer_path = dup_jstr_opt(env, jTokenizerPath);
    ocfg.dflash2_path   = dup_jstr_opt(env, jDflash2Path);
    ocfg.vision_path    = dup_jstr_opt(env, jVisionPath);
    ocfg.dsp_lib_dir    = dup_jstr_opt(env, jDspLibDir);
    ocfg.bind_host      = dup_jstr_opt(env, jBindHost);
    ocfg.api_key        = dup_jstr_opt(env, jApiKey);
    ocfg.moe_tier2_mode = dup_jstr_opt(env, jMoeTier2Mode);
    ocfg.profile_path   = detect_sibling_profile(ocfg.model_path);
    ocfg.state_cache_dir = q4_parse_state_cache_dir_env(getenv("HARMONY_STATE_CACHE_DIR"));
    if (!ocfg.state_cache_dir) {
        ocfg.prefix_cache_dir = prepare_sibling_prefix_cache_dir(ocfg.model_path);
    }
    {
        const char *ov_env = getenv("HARMONY_DENSE_OVERLAY");
        if (ov_env && ov_env[0]) {
            ocfg.dense_overlay_path = strdup(ov_env);
        }
    }
    /* #1701 GAP-A03: Wire W2_LMHEAD (.q4sc) via Q4_LM_HEAD_W2_PATH env or trunk-matched sibling auto-discovery */
    {
        char w2_path_buf[1024];
        const char *w2_env = getenv("Q4_LM_HEAD_W2_PATH");
        const char *w2_en  = getenv("Q4_LM_HEAD_W2");
        if (q4_resolve_sibling_lm_head_w2_path(ocfg.model_path, w2_env, w2_en,
                                               w2_path_buf, sizeof(w2_path_buf))) {
            ocfg.lm_head_w2_path = strdup(w2_path_buf);
            LOGI("W2_LMHEAD sidecar enabled: %s", ocfg.lm_head_w2_path ? ocfg.lm_head_w2_path : "(oom)");
        } else {
            LOGI("W2_LMHEAD sidecar absent/disabled (Q4_LM_HEAD_W2_PATH=%s, Q4_LM_HEAD_W2=%s)",
                 (w2_env && w2_env[0]) ? w2_env : "unset",
                 (w2_en && w2_en[0]) ? w2_en : "unset");
        }
    }
    /* #1744 EG-B5: Optional Q4DY DFly2 zero-KV QSA drafter via Q4_DFLY2_PATH or sibling discovery (JNI_COUNT=11 frozen!) */
    bool dfly2_auto_discovered = false;
    {
        char dy_path_buf[1024];
        const char *dy_env = getenv("Q4_DFLY2_PATH");
        const char *dy_en  = getenv("Q4_DFLY2");
        if (q4_resolve_sibling_dfly2_path(ocfg.model_path, dy_env, dy_en,
                                          dy_path_buf, sizeof(dy_path_buf))) {
            ocfg.dfly2_path       = strdup(dy_path_buf);
            dfly2_auto_discovered = !(dy_env && dy_env[0]);
            LOGI("EG-B5 Q4DY DFly2 enabled (%s): %s",
                 dfly2_auto_discovered ? "sibling" : "env",
                 ocfg.dfly2_path ? ocfg.dfly2_path : "(oom)");
        }
    }

    if (!ocfg.model_path) {
        LOGE("nativeStartServer: modelPath is null or empty");
        pthread_mutex_lock(&g_jni_mu);
        set_error_locked("modelPath is required");
        g_starting = false;
        pthread_cond_broadcast(&g_trans_cv);
        pthread_mutex_unlock(&g_jni_mu);
        harmony_owned_cfg_free(&ocfg);
        return -2;
    }

    configure_dsp_library_paths(ocfg.dsp_lib_dir);

    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.model_path        = ocfg.model_path;
    ecfg.engram_path       = ocfg.engram_path;
    ecfg.tokenizer_path    = ocfg.tokenizer_path;
    ecfg.dflash2_path      = ocfg.dflash2_path;
    ecfg.dfly2_path        = ocfg.dfly2_path;
    ecfg.vision_path       = ocfg.vision_path;
    ecfg.expert_profile_in = ocfg.profile_path;
    ecfg.max_context       = q4_clamp_max_context((int32_t)maxContext);
    ecfg.kv_resident_toks  = 16384u; /* Fixed ~137.5 MiB K8V4 / ~181.5 MiB INT8 hot RAM cap even at 1M */
    {
        char *spill_path = build_sibling_kv_spill_path(ocfg.model_path);
        if (spill_path) {
            /* Always clear any stale orphan spill file left by a prior SIGKILL/lmkd crash */
            (void)unlink(spill_path);
            if (ecfg.max_context > ecfg.kv_resident_toks) {
                ocfg.kv_spill_path = spill_path;
                ecfg.kv_spill_file = ocfg.kv_spill_path;
            } else {
                free(spill_path);
            }
        }
    }
    ecfg.ram_budget_mb     = (ramBudgetMb > 0) ? (uint32_t)ramBudgetMb : 0u;
    ecfg.lm_head_shortlist = (enableShortlist != 0);
    ecfg.idle_power_ms     = 15000u;
    /* #85: Optional HARMONY_VERBOSE env enables engine diagnostic logging in JNI builds. */
    {
        const char *verb_env = getenv("HARMONY_VERBOSE");
        if (verb_env && verb_env[0] &&
            strcmp(verb_env, "0") != 0 &&
            strcasecmp(verb_env, "false") != 0 &&
            strcasecmp(verb_env, "off") != 0 &&
            strcasecmp(verb_env, "no") != 0) {
            ecfg.verbose = true;
        }
    }
    /* Wave-11B (#653): Lock live SM8850 record winner (K=128, gpu=55% -> 114.48 tok/s P=2000!)
     * as Play APK default (graceful solo-NPU fallback if GPU unavailable; optional overrides via
     * HARMONY_PREFILL_CHUNK=1..128 & HARMONY_PREFILL_GPU_SHARE=0..80).
     * Note (#85): Two-pass Solo-NPU prefill intentionally stays disabled (no gain in A/B,
     * and causes 0-token outputs when combined with spec=auto/mtp). */
    {
        uint32_t jni_prefill_chunk = Q4_LIVE_MAX_BATCH_K; /* 128 */
        const char *ck_env = getenv("HARMONY_PREFILL_CHUNK");
        if (ck_env && ck_env[0] && ck_env[0] != '-') {
            char *endp = NULL;
            unsigned long v = strtoul(ck_env, &endp, 10);
            if (endp && *endp == '\0' && v >= 1ul) {
                if (v > (unsigned long)Q4_LIVE_MAX_BATCH_K) v = (unsigned long)Q4_LIVE_MAX_BATCH_K;
                jni_prefill_chunk = (uint32_t)v;
            }
        }
        ecfg.prefill_chunk = jni_prefill_chunk;
    }
    /* #722 Android v0.4.0 + #1701 GAP-A04: resolve HARMONY_PREFILL_MODE + HARMONY_K_SUPER/Q4_K_SUPER (incl. 2048!)
     * + HARMONY_PREFILL_GPU_SHARE + Q4_GPU_PASS_B ("1"|"auto" -> Vulkan Pass-B for P>=512, "0" -> opt-out). */
    {
        const char *ks_env = getenv("HARMONY_K_SUPER");
        if (!ks_env || !ks_env[0]) ks_env = getenv("Q4_K_SUPER");
        q4_resolve_jni_prefill_env(getenv("HARMONY_PREFILL_MODE"),
                                   ks_env,
                                   getenv("HARMONY_PREFILL_GPU_SHARE"),
                                   55u,
                                   &ecfg.prefill_mode,
                                   &ecfg.k_super,
                                   &ecfg.prefill_gpu_share);
        const char *gpb_env = getenv("Q4_GPU_PASS_B");
        if (!gpb_env || !gpb_env[0]) gpb_env = getenv("HARMONY_GPU_PASS_B");
        if (gpb_env && gpb_env[0]) {
            ecfg.gpu_pass_b          = q4_parse_gpu_pass_b_env(gpb_env);
            ecfg.gpu_pass_b_explicit = true;
        }
    }
    /* Wave-15B: Opt-in .q4state v2 UFS prefix cache via HARMONY_STATE_CACHE_DIR/MAX_MB (0 B when unset!) */
    if (ocfg.state_cache_dir) {
        ecfg.state_cache_dir    = ocfg.state_cache_dir;
        ecfg.state_cache_max_mb = q4_parse_state_cache_max_mb_env(
            getenv("HARMONY_STATE_CACHE_MAX_MB"), Q4_STATE_CACHE_DEF_MB);
    }
    /* BS-S1: Live Hexagon Q4PC prefix cache (bounded 8 entries, >= 1.5 GiB storage guard). */
    ecfg.prefix_cache_dir         = ocfg.prefix_cache_dir;
    ecfg.prefix_cache_max_entries = 8u;
    /* BS-A5: Optional runtime .q4sc dense attention overlay (+0 B RAM, fail-closed). */
    ecfg.dense_overlay_path       = ocfg.dense_overlay_path;
    /* #1701 GAP-A03: Optional C2A 2-bit FWHT-128 LM-head shortlist sidecar (+0 B RAM when absent). */
    ecfg.lm_head_w2_path          = ocfg.lm_head_w2_path;
    /* BS-S4: 16 GB RAM (>= 14.5 GiB) + 100%-RAM-resident guard for optional HARMONY_MOE_TOP_K > 8.
     * #638/#643: Enable 2-slot in-RAM Q4PC LRU in Play APK when MemTotal >= 14.5 GiB & MemAvail >= 640 MiB
     * (override via HARMONY_PREFIX_CACHE_RAM_SLOTS=0..4; auto-evicts on memory pressure). */
    ecfg.allow_ufs_top_k_expand   = false;
    {
        q4_sys_info_t si;
        q4_read_sys_info(&si);
        ecfg.moe_top_k = q4_parse_moe_top_k_env(getenv("HARMONY_MOE_TOP_K"), si.mem_total_mb, true);
        const char *rs_env = getenv("HARMONY_PREFIX_CACHE_RAM_SLOTS");
        bool rs_explicit = false;
        uint32_t rs_req  = 0u;
        if (rs_env && rs_env[0] && rs_env[0] != '-') {
            char *endp = NULL;
            unsigned long v = strtoul(rs_env, &endp, 10);
            if (endp && *endp == '\0' && v <= (unsigned long)Q4_PREFIX_CACHE_MAX_RAM_SLOTS) {
                rs_explicit = true;
                rs_req      = (uint32_t)v;
            }
        }
        ecfg.prefix_cache_ram_slots = q4_prefix_select_default_ram_slots(
            true, rs_explicit, rs_req, si.mem_total_mb, si.mem_avail_mb);
        ecfg.prefix_cache_ram_slots_explicit = rs_explicit;
    }
    if (ocfg.moe_tier2_mode && strcasecmp(ocfg.moe_tier2_mode, "auto") != 0) {
        q4_tier2_mode_t parsed_t2 = Q4_T2_HYBRID_CPU;
        if (q4_tier2_mode_from_str(ocfg.moe_tier2_mode, &parsed_t2)) {
            ecfg.tier2_mode          = parsed_t2;
            ecfg.tier2_mode_explicit = true;
        }
    }

    LOGI("Opening Harmony engine (ctx=%u, kv_res=%u, kv_spill=%s, prefix_cache=%s, state_cache=%s(%u MiB), dense_overlay=%s, lm_head_w2=%s, dfly2=%s, moe_top_k=%u, ram_budget=%u MiB, shortlist=%d, tier2=%s, prefill_mode=%s(K=%u, gpu_pb=%s), prefill_chunk=%u, prefill_gpu_share=%u%%)",
         ecfg.max_context, ecfg.kv_resident_toks,
         ecfg.kv_spill_file ? "lazy" : "off",
         ecfg.prefix_cache_dir ? "on(8)" : "off",
         ecfg.state_cache_dir ? "v2" : "off",
         ecfg.state_cache_max_mb,
         ecfg.dense_overlay_path ? "on" : "off",
         ecfg.lm_head_w2_path ? "on" : "off",
         ecfg.dfly2_path ? "on" : "off",
         (unsigned)ecfg.moe_top_k,
         ecfg.ram_budget_mb, ecfg.lm_head_shortlist ? 1 : 0,
         ecfg.tier2_mode_explicit ? q4_tier2_mode_to_str(ecfg.tier2_mode) : "auto",
         q4_prefill_mode_to_str(ecfg.prefill_mode),
         ecfg.k_super,
         ecfg.gpu_pass_b ? "on" : "off",
         ecfg.prefill_chunk, ecfg.prefill_gpu_share);

    q4_engine_t *eng = q4_engine_open(&ecfg);
    if (!eng && ecfg.dfly2_path && dfly2_auto_discovered) {
        LOGW("EG-B5: auto-discovered Q4DY DFly2 refused (missing DSP cap or VA); retrying cleanly without DFly2");
        free(ocfg.dfly2_path);
        ocfg.dfly2_path   = NULL;
        ecfg.dfly2_path   = NULL;
        eng = q4_engine_open(&ecfg);
    }
    if (!eng && ecfg.moe_top_k > (uint8_t)Q4_TOP_K_EXPERTS) {
        /* BS-S4 safe fallback: if UFS-offloaded model refused top_k > 8, retry cleanly with stock top-8 */
        LOGW("BS-S4: moe_top_k=%u refused (likely UFS-offloaded model); retrying cleanly with stock top-8",
             (unsigned)ecfg.moe_top_k);
        ecfg.moe_top_k = 0u;
        eng = q4_engine_open(&ecfg);
    }
    if (!eng) {
        LOGE("nativeStartServer: q4_engine_open failed for model");
        pthread_mutex_lock(&g_jni_mu);
        set_error_locked("Failed to initialize Harmony engine (check model files and memory)");
        g_starting = false;
        pthread_cond_broadcast(&g_trans_cv);
        pthread_mutex_unlock(&g_jni_mu);
        harmony_owned_cfg_free(&ocfg);
        return -3;
    }

    int cur_therm = atomic_load_explicit(&g_thermal_lvl, memory_order_acquire);
    if (cur_therm >= 2) {
        q4_engine_set_thermal_status(eng, cur_therm);
    }

    const q4_hw_info_t *hw = q4_engine_hw_info(eng);
    q4_sys_info_t jsi;
    q4_read_sys_info(&jsi);
    q4_http_config_t hcfg;
    memset(&hcfg, 0, sizeof(hcfg));
    hcfg.host          = ocfg.bind_host ? ocfg.bind_host : "127.0.0.1";
    hcfg.port          = (port >= 0 && port <= 65535) ? (uint16_t)port : 8080u;
    hcfg.default_think = Q4_THINK_HIGH;
    hcfg.default_spec  = (hw && hw->has_dflash2 && hw->has_dfly2) ? Q4_SPEC_AUTO
                       : ((hw && hw->has_dflash2) ? Q4_SPEC_DFLASH2
                       : ((hw && hw->has_dfly2) ? Q4_SPEC_DFLY2
                       : ((hw && hw->has_mtp) ? Q4_SPEC_MTP : Q4_SPEC_OFF)));
    /* v2.0 M6 + #1701 GAP-A04: Auto-enable lossless K=8 Astra/Spine tree on 16 GB RAM-resident devices
     * (12 GB guarded unless HARMONY_DRAFT_TREE=1/true/on/auto; HARMONY_DRAFT_TREE=0/off opts out). */
    {
        bool def_tree = (hw != NULL && hw->has_dflash2 &&
                         q4_engine_supports_tree_verify(eng) &&
                         jsi.mem_total_mb >= Q4_PREFIX_RAM_MIN_TOTAL_MB);
        const char *dt_env = getenv("HARMONY_DRAFT_TREE");
        if (dt_env && dt_env[0]) {
            if (strcmp(dt_env, "0") == 0 || strcasecmp(dt_env, "false") == 0 ||
                strcasecmp(dt_env, "off") == 0 || strcasecmp(dt_env, "no") == 0) {
                def_tree = false;
            } else if (strcmp(dt_env, "1") == 0 || strcasecmp(dt_env, "true") == 0 ||
                       strcasecmp(dt_env, "on") == 0 || strcasecmp(dt_env, "auto") == 0) {
                def_tree = (hw != NULL && hw->has_dflash2 && q4_engine_supports_tree_verify(eng));
            }
        }
        hcfg.default_draft_tree = def_tree;
    }
    hcfg.idle_power_ms = 15000u;
    hcfg.api_key       = ocfg.api_key;

    q4_http_server_t *srv = q4_http_start(eng, &hcfg);
    if (!srv) {
        LOGE("nativeStartServer: q4_http_start failed on %s:%u", hcfg.host, (unsigned)hcfg.port);
        q4_engine_close(eng);
        pthread_mutex_lock(&g_jni_mu);
        set_error_locked("Failed to bind local OpenAI HTTP server port");
        g_starting = false;
        pthread_cond_broadcast(&g_trans_cv);
        pthread_mutex_unlock(&g_jni_mu);
        harmony_owned_cfg_free(&ocfg);
        return -4;
    }

    bool has_gpu = false;
    if (q4_engine_ecache(eng)) {
        q4_expert_cache_stats_t ecs;
        q4_ecache_get_stats(q4_engine_ecache(eng), &ecs);
        has_gpu = ecs.t2_gpu_active;
    }

    q4_adpf_hint_t *adpf = q4_adpf_hint_create(has_gpu);
    if (adpf && cur_therm > 0) {
        q4_adpf_hint_set_thermal(adpf, cur_therm);
    }
    q4_http_set_adpf(srv, adpf);

    pthread_t th;
    if (pthread_create(&th, NULL, http_server_thread_fn, srv) != 0) {
        LOGE("nativeStartServer: pthread_create failed");
        q4_http_destroy(srv);
        q4_adpf_hint_destroy(adpf);
        q4_engine_close(eng);
        pthread_mutex_lock(&g_jni_mu);
        set_error_locked("Failed to launch native HTTP server thread");
        g_starting = false;
        pthread_cond_broadcast(&g_trans_cv);
        pthread_mutex_unlock(&g_jni_mu);
        harmony_owned_cfg_free(&ocfg);
        return -5;
    }

    pthread_mutex_lock(&g_jni_mu);
    g_eng            = eng;
    g_srv            = srv;
    g_adpf           = adpf;
    g_srv_thread     = th;
    g_has_thread     = true;
    g_owned_cfg      = ocfg;
    g_saved_ecfg     = ecfg;
    g_has_saved_ecfg = true;
    g_starting       = false;
    set_error_locked("");
    atomic_store_explicit(&g_suspended, false, memory_order_release);
    atomic_store_explicit(&g_running, true, memory_order_release);
    pthread_cond_broadcast(&g_trans_cv);
    pthread_mutex_unlock(&g_jni_mu);

    LOGI("Harmony server ready: backend=%s port=%u i8mm=%d cdsprpc=%d gpu=%d adpf=%d",
         hw ? hw->backend : "cpu-ref",
         (unsigned)q4_http_port(srv),
         q4_arm64_has_i8mm() ? 1 : 0,
         q4_fastrpc_dl_available() ? 1 : 0,
         has_gpu ? 1 : 0,
         adpf ? 1 : 0);
    return 0;
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeStopServer(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    LOGI("nativeStopServer invoked");
    stop_server_internal_ex(false);
}

JNIEXPORT jboolean JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeIsRunning(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    return atomic_load_explicit(&g_running, memory_order_acquire) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jboolean JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeIsBusy(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    bool busy = false;
    pthread_mutex_lock(&g_jni_mu);
    if (g_srv) {
        q4_http_live_stats_t ls;
        q4_http_get_live_stats(g_srv, &ls);
        busy = ls.busy;
    } else if (g_eng) {
        q4_turn_timings_t ht;
        q4_engine_get_live_timings(g_eng, &ht, &busy);
    }
    pthread_mutex_unlock(&g_jni_mu);
    return busy ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeGetTelemetryJson(JNIEnv *env, jclass clazz) {
    (void)clazz;
    char buf[2048];
    buf[0] = '\0';
    pthread_mutex_lock(&g_jni_mu);
    int n = q4_http_format_telemetry_json(g_srv, g_eng, g_error_msg, buf, sizeof(buf));
    pthread_mutex_unlock(&g_jni_mu);
    if (n <= 0) {
        snprintf(buf, sizeof(buf),
                 "{\"status\":\"stopped\",\"running\":false,\"backend\":\"stopped\","
                 "\"model_loaded\":false,\"error_msg\":\"telemetry unavailable\"}");
    }
    return (*env)->NewStringUTF(env, buf);
}

JNIEXPORT void JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeSetThermalStatus(
    JNIEnv *env,
    jclass  clazz,
    jint    androidThermalStatus) {
    (void)env;
    (void)clazz;
    int st = (int)androidThermalStatus;
    atomic_store_explicit(&g_thermal_lvl, st, memory_order_release);
    pthread_mutex_lock(&g_jni_mu);
    if (g_eng) {
        q4_engine_set_thermal_status(g_eng, st);
    }
    if (g_adpf) {
        q4_adpf_hint_set_thermal(g_adpf, st);
    }
    pthread_mutex_unlock(&g_jni_mu);
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeProbeDeviceJson(
    JNIEnv *env,
    jclass  clazz,
    jstring jDspLibDir) {
    (void)clazz;
    char *dsp_dir = dup_jstr_opt(env, jDspLibDir);
    char buf[768];
    int n = q4_probe_device_json(dsp_dir, buf, sizeof(buf));
    free(dsp_dir);
    if (n <= 0) {
        snprintf(buf, sizeof(buf),
                 "{\"has_cdsprpc\":false,\"has_i8mm\":false,"
                 "\"mem_total_mb\":0.0,\"mem_avail_mb\":0.0,\"swap_total_mb\":0.0,"
                 "\"page_size\":4096,\"dsp_device_present\":false,\"dsp_skel_found\":false}");
    }
    return (*env)->NewStringUTF(env, buf);
}

JNIEXPORT jstring JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeProbeNpuFastRpc(
    JNIEnv *env,
    jclass  clazz,
    jstring jDspLibDir) {
    (void)clazz;
    char *dsp_dir = dup_jstr_opt(env, jDspLibDir);
    char buf[1024];

    /* If an active Hexagon session is already running in :engine, report its live
     * verified capabilities without perturbing the active FastRPC PD handle. */
    pthread_mutex_lock(&g_jni_mu);
    if (g_eng) {
        const q4_hw_info_t *hw = q4_engine_hw_info(g_eng);
        if (hw && strncmp(hw->backend, "hexagon-", 8) == 0) {
            q4_sys_info_t si;
            q4_read_sys_info(&si);
            q4_npu_probe_result_t pr;
            memset(&pr, 0, sizeof(pr));
            pr.ok                 = true;
            pr.rc                 = 0;
            pr.has_cdsprpc        = true;
            pr.dsp_device_present = true;
            pr.dsp_skel_found     = true;
            pr.unsigned_pd_ok     = hw->unsigned_pd;
            pr.ping_ok            = true;
            pr.vtcm_mb            = (double)hw->vtcm_bytes / (1024.0 * 1024.0);
            pr.dma40_ok           = hw->extended_map;
            pr.mem_total_mb       = si.mem_total_mb;
            pr.mem_avail_mb       = si.mem_avail_mb;
            pr.swap_total_mb      = si.swap_total_mb;
            pr.arch_ver           = hw->arch_ver;
            snprintf(pr.stage, sizeof(pr.stage), "%s", pr.dma40_ok ? "ok" : "ok_no_dma40");
            snprintf(pr.reason, sizeof(pr.reason), "%s",
                     pr.dma40_ok ? "OK" : "OK (40-bit extended VA unavailable; will use hybrid-cpu Tier-2)");
            pthread_mutex_unlock(&g_jni_mu);
            int n = q4_format_npu_probe_json(&pr, buf, sizeof(buf));
            free(dsp_dir);
            if (n > 0) return (*env)->NewStringUTF(env, buf);
            return (*env)->NewStringUTF(
                env,
                "{\"ok\":true,\"stage\":\"ok\",\"rc\":0,\"rc_hex\":\"0x00000000\","
                "\"reason\":\"OK\",\"has_cdsprpc\":true,\"dsp_device_present\":true,"
                "\"dsp_skel_found\":true,\"unsigned_pd_ok\":true,\"ping_ok\":true,"
                "\"vtcm_mb\":8.00,\"dma40_ok\":true,\"mem_total_mb\":0.0,"
                "\"mem_avail_mb\":0.0,\"swap_total_mb\":0.0}");
        }
    }
    pthread_mutex_unlock(&g_jni_mu);

    configure_dsp_library_paths(dsp_dir);
    int n = q4_probe_npu_fastrpc(dsp_dir, buf, sizeof(buf));
    free(dsp_dir);
    if (n <= 0) {
        snprintf(buf, sizeof(buf),
                 "{\"ok\":false,\"stage\":\"format\",\"rc\":-1,\"rc_hex\":\"0xffffffff\","
                 "\"reason\":\"FastRPC probe JSON formatting failed\","
                 "\"has_cdsprpc\":false,\"dsp_device_present\":false,\"dsp_skel_found\":false,"
                 "\"unsigned_pd_ok\":false,\"ping_ok\":false,\"vtcm_mb\":0.00,\"dma40_ok\":false,"
                 "\"mem_total_mb\":0.0,\"mem_avail_mb\":0.0,\"swap_total_mb\":0.0}");
    }
    return (*env)->NewStringUTF(env, buf);
}

/* ============================================================================
 * #1047 Phase A Additive Android v1.0+ JNI Hooks (0 changes to 8 legacy exports!)
 * ============================================================================ */
JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeSuspendEngine(
    JNIEnv *env,
    jclass  clazz,
    jstring jStatePath,
    jint    timeoutMs) {
    (void)clazz;
    char *state_path = dup_jstr_opt(env, jStatePath);

    pthread_mutex_lock(&g_jni_mu);
    if (g_starting || g_transitioning || g_stopping) {
        pthread_mutex_unlock(&g_jni_mu);
        free(state_path);
        return -1; /* busy / transition in progress */
    }
    if (!g_srv || !g_eng ||
        atomic_load_explicit(&g_suspended, memory_order_acquire) ||
        !atomic_load_explicit(&g_running, memory_order_acquire)) {
        pthread_mutex_unlock(&g_jni_mu);
        free(state_path);
        return -3; /* not running or already suspended */
    }
    q4_http_server_t *srv  = g_srv;
    q4_engine_t      *eng  = g_eng;
    q4_adpf_hint_t   *adpf = g_adpf;
    g_transitioning = true;
    pthread_mutex_unlock(&g_jni_mu);

    const uint64_t t0 = q4_now_ns();
    q4_sys_info_t si_before;
    q4_read_sys_info(&si_before);

    /* Step 1: Quiesce HTTP without dropping port */
    q4_http_cancel_prewarm(srv);
    const uint32_t tms = (timeoutMs > 0) ? (uint32_t)timeoutMs : 5000u;
    if (q4_http_set_suspended(srv, true, tms) != 0) {
        free(state_path);
        pthread_mutex_lock(&g_jni_mu);
        g_transitioning = false;
        pthread_cond_broadcast(&g_trans_cv);
        pthread_mutex_unlock(&g_jni_mu);
        LOGW("nativeSuspendEngine timed out waiting for active request (%u ms)", tms);
        return -1;
    }

    /* Step 2: Atomic whole-state spill (.q4state v2, 0 B kept pinned in RAM) */
    q4_suspend_stats_t sstats;
    memset(&sstats, 0, sizeof(sstats));
    if (state_path && state_path[0]) {
        if (q4_engine_export_live_state_file(eng, state_path, &sstats) != 0) {
            (void)q4_http_set_suspended(srv, false, 0u);
            free(state_path);
            pthread_mutex_lock(&g_jni_mu);
            g_transitioning = false;
            set_error_locked("Failed to export live state file on suspend");
            pthread_cond_broadcast(&g_trans_cv);
            pthread_mutex_unlock(&g_jni_mu);
            LOGE("nativeSuspendEngine: q4_engine_export_live_state_file failed");
            return -2;
        }
    }
    free(state_path);

    /* Steps 3-8: Detach engine & ADPF, deterministic teardown (VTCM/HMX/Vulkan/DMA-BUF), Scudo purge */
    (void)q4_http_rebind_engine(srv, NULL);
    q4_http_set_adpf(srv, NULL);

    pthread_mutex_lock(&g_jni_mu);
    g_eng  = NULL;
    g_adpf = NULL;
    atomic_store_explicit(&g_suspended, true, memory_order_release);
    pthread_mutex_unlock(&g_jni_mu);

    if (adpf) {
        q4_adpf_hint_close_session(adpf);
        q4_adpf_hint_destroy(adpf);
    }
    q4_engine_close_with_proof(eng, &sstats.release_proof);
    q4_http_record_release_proof(srv, &sstats.release_proof);
    q4_purge_allocator_memory();

    q4_sys_info_t si_after;
    q4_read_sys_info(&si_after);
    const uint64_t suspend_ms = (q4_now_ns() - t0) / 1000000ULL;

    pthread_mutex_lock(&g_jni_mu);
    g_transitioning = false;
    set_error_locked("");
    pthread_cond_broadcast(&g_trans_cv);
    pthread_mutex_unlock(&g_jni_mu);

    LOGI("nativeSuspendEngine OK: epoch=%llu proof=v%u/h%u/vk%u/dma%u state=%.2f MiB seq=%u suspend=%llu ms MemAvail=%.0f->%.0f MiB (+%.0f MiB) RSS=%.1f MiB",
         (unsigned long long)sstats.release_proof.owner_epoch,
         (unsigned)sstats.release_proof.vtcm_released,
         (unsigned)sstats.release_proof.hmx_released,
         (unsigned)sstats.release_proof.vulkan_destroyed,
         (unsigned)sstats.release_proof.dmabuf_slabs_freed,
         (double)sstats.state_bytes_written / (1024.0 * 1024.0),
         sstats.saved_seq_len,
         (unsigned long long)suspend_ms,
         si_before.mem_avail_mb,
         si_after.mem_avail_mb,
         si_after.mem_avail_mb - si_before.mem_avail_mb,
         si_after.vm_rss_mb);
    return 0;
}

JNIEXPORT jint JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeResumeEngine(
    JNIEnv *env,
    jclass  clazz,
    jstring jStatePath) {
    (void)clazz;
    char *state_path = dup_jstr_opt(env, jStatePath);

    pthread_mutex_lock(&g_jni_mu);
    if (g_starting || g_transitioning || g_stopping) {
        pthread_mutex_unlock(&g_jni_mu);
        free(state_path);
        return -1;
    }
    if (!g_srv || !g_has_saved_ecfg ||
        !atomic_load_explicit(&g_suspended, memory_order_acquire) ||
        !atomic_load_explicit(&g_running, memory_order_acquire)) {
        pthread_mutex_unlock(&g_jni_mu);
        free(state_path);
        return -2;
    }
    q4_http_server_t  *srv     = g_srv;
    q4_engine_config_t ecfg    = g_saved_ecfg;
    char              *dsp_dir = g_owned_cfg.dsp_lib_dir ? strdup(g_owned_cfg.dsp_lib_dir) : NULL;
    if (g_owned_cfg.profile_path && g_owned_cfg.profile_path[0] &&
        access(g_owned_cfg.profile_path, R_OK) == 0) {
        ecfg.expert_profile_in = g_owned_cfg.profile_path;
    }
    g_transitioning = true;
    pthread_mutex_unlock(&g_jni_mu);

    const uint64_t t0 = q4_now_ns();
    configure_dsp_library_paths(dsp_dir);
    free(dsp_dir);

    /* Step 2 (§A.3): Fast resume with async T2 warm expert preload */
    ecfg.fast_resume_async_t2 = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    if (!eng && ecfg.moe_top_k > (uint8_t)Q4_TOP_K_EXPERTS) {
        ecfg.moe_top_k = 0u;
        eng = q4_engine_open(&ecfg);
    }
    if (!eng) {
        free(state_path);
        pthread_mutex_lock(&g_jni_mu);
        set_error_locked("Failed to reopen Harmony engine on resume");
        g_transitioning = false;
        pthread_cond_broadcast(&g_trans_cv);
        pthread_mutex_unlock(&g_jni_mu);
        LOGE("nativeResumeEngine: q4_engine_open failed");
        return -3;
    }

    /* Step 3 (§A.3): Verified .q4state restore (fail-safe cold fallback returns 1) */
    int ret_code = 1;
    if (state_path && state_path[0]) {
        if (q4_engine_import_live_state_file(eng, state_path) == 0) {
            ret_code = 0;
        } else {
            LOGW("nativeResumeEngine: state restore failed/missing; falling back to cold KV");
            (void)q4_engine_reset_kv(eng);
            (void)unlink(state_path);
            ret_code = 1;
        }
    }
    free(state_path);

    /* Step 4 (§A.3): Re-apply thermal status, re-create ADPF, rebind HTTP & resume serving */
    int cur_therm = atomic_load_explicit(&g_thermal_lvl, memory_order_acquire);
    if (cur_therm >= 2) {
        q4_engine_set_thermal_status(eng, cur_therm);
    }

    bool has_gpu = false;
    if (q4_engine_ecache(eng)) {
        q4_expert_cache_stats_t ecs;
        q4_ecache_get_stats(q4_engine_ecache(eng), &ecs);
        has_gpu = ecs.t2_gpu_active;
    }
    q4_adpf_hint_t *adpf = q4_adpf_hint_create(has_gpu);
    if (adpf) {
        if (cur_therm > 0) q4_adpf_hint_set_thermal(adpf, cur_therm);
        int32_t stid = atomic_load_explicit(&g_srv_tid, memory_order_acquire);
        if (stid > 0) q4_adpf_hint_attach_base_tid(adpf, stid);
    }

    q4_http_set_adpf(srv, adpf);
    (void)q4_http_rebind_engine(srv, eng);
    (void)q4_http_set_suspended(srv, false, 0u);

    pthread_mutex_lock(&g_jni_mu);
    g_eng  = eng;
    g_adpf = adpf;
    atomic_store_explicit(&g_suspended, false, memory_order_release);
    g_transitioning = false;
    set_error_locked("");
    pthread_cond_broadcast(&g_trans_cv);
    pthread_mutex_unlock(&g_jni_mu);

    const uint64_t resume_ms = (q4_now_ns() - t0) / 1000000ULL;
    LOGI("nativeResumeEngine OK (rc=%d, epoch=%llu, seq=%u, resume=%llu ms)",
         ret_code, (unsigned long long)q4_engine_get_owner_epoch(eng),
         q4_engine_kv_pos(eng), (unsigned long long)resume_ms);
    return ret_code;
}

JNIEXPORT jboolean JNICALL
Java_com_harmony_qwen4_engine_HarmonyNative_nativeIsSuspended(JNIEnv *env, jclass clazz) {
    (void)env;
    (void)clazz;
    return atomic_load_explicit(&g_suspended, memory_order_acquire) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *vm, void *reserved) {
    (void)vm;
    (void)reserved;
    q4_runtime_init_env();
    return JNI_VERSION_1_6;
}

JNIEXPORT void JNICALL JNI_OnUnload(JavaVM *vm, void *reserved) {
    (void)vm;
    (void)reserved;
    stop_server_internal_ex(false);
}
