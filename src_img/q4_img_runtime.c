/* SPDX-License-Identifier: Apache-2.0
 *
 * q4_img_runtime.c — Standalone 3-Stage Heterogeneous Image Generation Runtime
 *
 * Implements strict phased memory lifecycle:
 *   Stage 1: Text Encoder conditioning + optional reference photo VAE encode
 *            -> immediately release TE staging buffers (sd.cpp#2553)
 *   Stage 2: DiT FlowMatchEuler denoising with 2-buffer async O_DIRECT block
 *            streaming (ComfyUI-GGUF#489), Hexagon HMX / CPU-ref dispatch,
 *            < 5 ms HexAnima x0 -> RGB live preview & cooperative cancellation
 *            -> immediately free ALL DiT scratch before Stage 3 (iris.c#46)
 *   Stage 3: Lazy 2D-tap FP32-safe WanVAE / Flux2 VAE tiled decode -> atomic
 *            PNG write with IPTC trainedAlgorithmicMedia iTXt -> Scudo purge.
 */

#define _GNU_SOURCE
#include "q4_img_runtime.h"

#include <ctype.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#if defined(__ANDROID__)
#include <malloc.h>
#ifndef M_PURGE_ALL
#  define M_PURGE_ALL (-104)
#endif
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

typedef struct flux2_mod_cache {
    char     dit_path[512];
    uint64_t dit_file_size;
    uint32_t n_steps;
    float    sigmas[64];
    float   *buf;
    size_t   n_floats;
} flux2_mod_cache_t;

/* I2 (MNN#5325): Bit-exact SHA-256 Stage-1 TE prompt-embedding RAM cache (<=24 MiB).
 * Skips 100% of repeat 48L Ming / 27L Qwen3-4B TE work on seed/resolution/step iterations;
 * strictly disabled & cleared when MemAvailable < 4.5 GiB (0 B overhead on 8-10 GB phones). */
#define Q4_IMG_TE_CACHE_MAX_BYTES (24u * 1024u * 1024u)

typedef struct te_prompt_cache {
    bool     valid;
    uint32_t arch_id;
    uint8_t  key_sha256[32];
    bool     used_vision;
    uint32_t n_a;
    uint32_t n_b;
    float   *buf_a;
    size_t   floats_a;
    float   *buf_b;
    size_t   floats_b;
} te_prompt_cache_t;

struct q4_img_engine {
    q4_img_file_t          *dit;
    q4_img_file_t          *te;
    q4_img_file_t          *vae;
    q4_img_fastrpc_t       *rpc;
    q4_img_stream_t        *stream;
    q4_img_vae_ocl_cache_t *vae_ocl_cache;
    flux2_mod_cache_t       f2_mod_cache;
    te_prompt_cache_t       te_cache;
    q4_img_dsp_caps_t       caps;
    _Atomic bool            cancel_flag;
    _Atomic bool            cancel_armed_preempt;
    _Atomic bool            local_yielded;
    _Atomic uint32_t        local_preempt_flags;
    uint64_t                local_preempt_ctrl_va;
    char                    last_err[256];
};

static void eng_set_err(q4_img_engine_t *eng, const char *msg) {
    if (!eng) return;
    snprintf(eng->last_err, sizeof(eng->last_err), "%s", msg ? msg : "");
}

void q4_img_gen_req_apply_env_overrides(q4_img_gen_req_t *req) {
    if (!req) return;
    const char *cache_env = getenv("HARMONY_IMG_DIT_CACHE_MB");
    if (cache_env && cache_env[0] != '\0') {
        char *endp = NULL;
        long v = strtol(cache_env, &endp, 10);
        if (endp != cache_env && *endp == '\0' && v >= -1L && v <= 65536L) {
            req->dit_cache_mb = (int32_t)v;
        }
    }
    const char *gpu_env = getenv("HARMONY_IMG_DISABLE_GPU_VAE");
    if (gpu_env && gpu_env[0] != '\0') {
        if (strcmp(gpu_env, "1") == 0 || strcmp(gpu_env, "true") == 0 ||
            strcmp(gpu_env, "TRUE") == 0) {
            req->disable_gpu_vae = true;
        } else if (strcmp(gpu_env, "0") == 0 || strcmp(gpu_env, "false") == 0 ||
                   strcmp(gpu_env, "FALSE") == 0) {
            req->disable_gpu_vae = false;
        }
    }
}

void q4_img_te_cache_compute_key(uint32_t arch_id,
                                 const uint8_t te_sha256[32],
                                 uint64_t te_file_bytes,
                                 const int32_t *token_ids,
                                 uint32_t n_tok,
                                 uint32_t n_valid,
                                 const uint8_t *ref_rgba_opt,
                                 uint32_t ref_w,
                                 uint32_t ref_h,
                                 uint8_t out_key[32]) {
    if (!out_key) return;
    static const char k_tag[18] = "Q4IMG_TE_CACHE_V1";
    q4_img_sha256_ctx_t ctx;
    q4_img_sha256_init(&ctx);
    q4_img_sha256_update(&ctx, k_tag, sizeof(k_tag));
    q4_img_sha256_update(&ctx, &arch_id, sizeof(arch_id));
    if (te_sha256) {
        q4_img_sha256_update(&ctx, te_sha256, 32u);
    } else {
        uint8_t z32[32];
        memset(z32, 0, sizeof(z32));
        q4_img_sha256_update(&ctx, z32, 32u);
    }
    q4_img_sha256_update(&ctx, &te_file_bytes, sizeof(te_file_bytes));
    q4_img_sha256_update(&ctx, &n_tok, sizeof(n_tok));
    q4_img_sha256_update(&ctx, &n_valid, sizeof(n_valid));
    if (token_ids && n_tok > 0u) {
        q4_img_sha256_update(&ctx, token_ids, (size_t)n_tok * sizeof(int32_t));
    }
    const uint8_t has_ref = (ref_rgba_opt && ref_w > 0u && ref_h > 0u) ? 1u : 0u;
    q4_img_sha256_update(&ctx, &has_ref, sizeof(has_ref));
    if (has_ref) {
        q4_img_sha256_update(&ctx, &ref_w, sizeof(ref_w));
        q4_img_sha256_update(&ctx, &ref_h, sizeof(ref_h));
        const size_t nbytes = (size_t)ref_w * (size_t)ref_h * 4u;
        q4_img_sha256_update(&ctx, ref_rgba_opt, nbytes);
    }
    q4_img_sha256_final(&ctx, out_key);
}

static void te_prompt_cache_clear(te_prompt_cache_t *c) {
    if (!c) return;
    free(c->buf_a);
    free(c->buf_b);
    memset(c, 0, sizeof(*c));
}

static bool te_prompt_cache_lookup(const te_prompt_cache_t *c,
                                   uint32_t arch_id,
                                   const uint8_t key[32],
                                   float **out_a,
                                   uint32_t *out_na,
                                   float **out_b,
                                   uint32_t *out_nb,
                                   bool *out_used_vision) {
    if (!c || !c->valid || c->arch_id != arch_id || !c->buf_a || c->floats_a == 0u) return false;
    if (memcmp(c->key_sha256, key, 32u) != 0) return false;
    float *copy_a = (float *)malloc(c->floats_a * sizeof(float));
    if (!copy_a) return false;
    float *copy_b = NULL;
    if (out_b && c->buf_b && c->floats_b > 0u) {
        copy_b = (float *)malloc(c->floats_b * sizeof(float));
        if (!copy_b) { free(copy_a); return false; }
        memcpy(copy_b, c->buf_b, c->floats_b * sizeof(float));
    }
    memcpy(copy_a, c->buf_a, c->floats_a * sizeof(float));
    if (out_a)           *out_a           = copy_a;
    else                 free(copy_a);
    if (out_na)          *out_na          = c->n_a;
    if (out_b)           *out_b           = copy_b;
    else                 free(copy_b);
    if (out_nb)          *out_nb          = c->n_b;
    if (out_used_vision) *out_used_vision = c->used_vision;
    return true;
}

static void te_prompt_cache_store(te_prompt_cache_t *c,
                                  uint32_t arch_id,
                                  const uint8_t key[32],
                                  bool used_vision,
                                  const float *a,
                                  size_t floats_a,
                                  uint32_t n_a,
                                  const float *b,
                                  size_t floats_b,
                                  uint32_t n_b) {
    if (!c) return;
    te_prompt_cache_clear(c);
    if (!a || floats_a == 0u) return;
    if (q4_img_is_low_ram_device()) return;
    if (floats_a > (size_t)Q4_IMG_TE_CACHE_MAX_BYTES / sizeof(float)) return;
    if (floats_b > (size_t)Q4_IMG_TE_CACHE_MAX_BYTES / sizeof(float) - floats_a) return;
    float *ca = (float *)malloc(floats_a * sizeof(float));
    if (!ca) return;
    float *cb = NULL;
    if (b && floats_b > 0u) {
        cb = (float *)malloc(floats_b * sizeof(float));
        if (!cb) { free(ca); return; }
        memcpy(cb, b, floats_b * sizeof(float));
    }
    memcpy(ca, a, floats_a * sizeof(float));
    c->valid       = true;
    c->arch_id     = arch_id;
    memcpy(c->key_sha256, key, 32u);
    c->used_vision = used_vision;
    c->n_a         = n_a;
    c->n_b         = n_b;
    c->buf_a       = ca;
    c->floats_a    = floats_a;
    c->buf_b       = cb;
    c->floats_b    = floats_b;
}

static void purge_host_allocator(void) {
#if defined(__ANDROID__)
    (void)mallopt(M_PURGE_ALL, 0);
#endif
}

/* Deterministic SplitMix64 + Box-Muller Gaussian latent noise initializer */
static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31u);
}

static float splitmix_u01(uint64_t *state) {
    uint64_t r = splitmix64_next(state) >> 11u;
    float u = (float)((double)r * (1.0 / 9007199254740992.0));
    if (u < 1e-7f) u = 1e-7f;
    if (u > 1.0f - 1e-7f) u = 1.0f - 1e-7f;
    return u;
}

static void init_gaussian_latents(float *latents, size_t n, uint64_t seed) {
    uint64_t st = seed ^ 0x517CC1B727220A95ULL;
    const float two_pi = 6.28318530717958647692f;
    for (size_t i = 0u; i < n; i += 2u) {
        float u1 = splitmix_u01(&st);
        float u2 = splitmix_u01(&st);
        float mag = sqrtf(-2.0f * logf(u1));
        latents[i] = mag * cosf(two_pi * u2);
        if (i + 1u < n) {
            latents[i + 1u] = mag * sinf(two_pi * u2);
        }
    }
}

void q4_img_open_cfg_default(q4_img_open_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->verify_sha256     = true;
    cfg->allow_byom        = false;
    cfg->force_cpu_ref     = false;
    cfg->stream_slot_bytes = 16u * 1024u * 1024u;
}

int q4_img_engine_open(const q4_img_open_cfg_t *cfg,
                       q4_img_engine_t **out_eng,
                       char *err_buf,
                       size_t err_cap) {
    if (out_eng) *out_eng = NULL;
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!cfg || !out_eng || !cfg->dit_path || !cfg->dit_path[0]) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "q4_img_engine_open: dit_path is required");
        return Q4_IMG_ERR_ARG;
    }

    q4_img_engine_t *eng = (q4_img_engine_t *)calloc(1u, sizeof(*eng));
    if (!eng) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "q4_img_engine_open: OOM");
        return Q4_IMG_ERR_OOM;
    }
    atomic_init(&eng->cancel_flag, false);
    atomic_init(&eng->cancel_armed_preempt, false);
    atomic_init(&eng->local_yielded, false);
    atomic_init(&eng->local_preempt_flags, 0u);
    eng->local_preempt_ctrl_va = 0ULL;

    int rc = q4_img_file_open(cfg->dit_path, cfg->verify_sha256, cfg->allow_byom,
                              &eng->dit, eng->last_err, sizeof(eng->last_err));
    if (rc != Q4_IMG_OK) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "%s", eng->last_err);
        q4_img_engine_close(eng);
        return rc;
    }

    if (cfg->te_path && cfg->te_path[0]) {
        rc = q4_img_file_open(cfg->te_path, cfg->verify_sha256, cfg->allow_byom,
                              &eng->te, eng->last_err, sizeof(eng->last_err));
        if (rc != Q4_IMG_OK) {
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "%s", eng->last_err);
            q4_img_engine_close(eng);
            return rc;
        }
    }

    if (cfg->vae_path && cfg->vae_path[0]) {
        rc = q4_img_file_open(cfg->vae_path, cfg->verify_sha256, cfg->allow_byom,
                              &eng->vae, eng->last_err, sizeof(eng->last_err));
        if (rc != Q4_IMG_OK) {
            if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "%s", eng->last_err);
            q4_img_engine_close(eng);
            return rc;
        }
    }

    if (!cfg->force_cpu_ref) {
        eng->rpc = q4_img_fastrpc_open(cfg->dsp_lib_dir, &eng->caps);
        if (eng->vae) {
            eng->vae_ocl_cache = q4_img_vae_ocl_cache_create();
        }
    } else {
        snprintf(eng->caps.backend_name, sizeof(eng->caps.backend_name), "cpu-ref");
    }

    eng->stream = q4_img_stream_create(eng->rpc,
                                       cfg->stream_slot_bytes ? cfg->stream_slot_bytes : (16u * 1024u * 1024u),
                                       Q4_IMG_STREAM_CHUNK_BYTES);
    if (!eng->stream) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "q4_img_engine_open: stream init failed");
        q4_img_engine_close(eng);
        return Q4_IMG_ERR_OOM;
    }

    *out_eng = eng;
    return Q4_IMG_OK;
}

void q4_img_engine_cancel(q4_img_engine_t *eng) {
    if (!eng) return;
    atomic_store_explicit(&eng->cancel_flag, true, memory_order_release);
    if (eng->rpc && eng->caps.dsp_active) {
        atomic_store_explicit(&eng->cancel_armed_preempt, true, memory_order_release);
        (void)q4_img_fastrpc_request_preempt(eng->rpc, false);
    }
}

static bool eng_is_preempt_requested(const q4_img_engine_t *eng) {
    if (!eng) return false;
    if (eng->rpc) return q4_img_fastrpc_is_preempt_requested(eng->rpc);
    return (atomic_load_explicit(&eng->local_preempt_flags, memory_order_acquire) &
            Q4_IMG_PREEMPT_CANCEL) != 0u;
}

static bool eng_auto_yield_requested(const q4_img_engine_t *eng) {
    if (!eng) return false;
    if (eng->rpc) return q4_img_fastrpc_auto_yield_requested(eng->rpc);
    return (atomic_load_explicit(&eng->local_preempt_flags, memory_order_acquire) &
            Q4_IMG_PREEMPT_AUTO_YIELD) != 0u;
}

static void eng_clear_cancel_preempt_latch(q4_img_engine_t *eng) {
    if (!eng) return;
    if (atomic_exchange_explicit(&eng->cancel_armed_preempt, false, memory_order_acq_rel)) {
        (void)q4_img_engine_clear_preempt(eng);
    }
}

int q4_img_engine_yield_vtcm(q4_img_engine_t *eng,
                             uint32_t flags,
                             uint32_t *out_released_bytes) {
    if (out_released_bytes) *out_released_bytes = 0u;
    if (!eng) return Q4_IMG_ERR_ARG;
    if (eng->rpc) {
        int rc = q4_img_fastrpc_yield_vtcm(eng->rpc, flags, out_released_bytes);
        q4_img_fastrpc_get_caps(eng->rpc, &eng->caps);
        return rc;
    }
    if ((flags & Q4_IMG_YIELD_FLAG_FORCE_CANCEL) != 0u) {
        atomic_fetch_or_explicit(&eng->local_preempt_flags,
                                 Q4_IMG_PREEMPT_CANCEL,
                                 memory_order_acq_rel);
    }
    atomic_store_explicit(&eng->local_yielded, true, memory_order_release);
    eng->caps.vtcm_yielded      = true;
    eng->caps.vtcm_locked_bytes = 0u;
    return Q4_IMG_OK;
}

int q4_img_engine_resume_vtcm(q4_img_engine_t *eng,
                              uint32_t flags,
                              uint32_t *out_locked_bytes,
                              int32_t *out_hmx_lock_rc) {
    if (out_locked_bytes) *out_locked_bytes = 0u;
    if (out_hmx_lock_rc)  *out_hmx_lock_rc  = 0;
    if (!eng) return Q4_IMG_ERR_ARG;
    if (eng->rpc) {
        int rc = q4_img_fastrpc_resume_vtcm(eng->rpc, flags, out_locked_bytes, out_hmx_lock_rc);
        q4_img_fastrpc_get_caps(eng->rpc, &eng->caps);
        return rc;
    }
    (void)flags;
    uint32_t f = atomic_load_explicit(&eng->local_preempt_flags, memory_order_acquire);
    f &= ~(Q4_IMG_PREEMPT_CANCEL | Q4_IMG_PREEMPT_AUTO_YIELD);
    atomic_store_explicit(&eng->local_preempt_flags, f, memory_order_release);
    atomic_store_explicit(&eng->local_yielded, false, memory_order_release);
    eng->caps.vtcm_yielded = false;
    return Q4_IMG_OK;
}

int q4_img_engine_set_preempt_ctrl(q4_img_engine_t *eng,
                                   uint64_t ctrl_va,
                                   uint32_t ctrl_flags,
                                   uint32_t *out_prev_flags) {
    if (out_prev_flags) *out_prev_flags = 0u;
    if (!eng) return Q4_IMG_ERR_ARG;
    if (eng->rpc) {
        return q4_img_fastrpc_set_preempt_ctrl(eng->rpc, ctrl_va, ctrl_flags, out_prev_flags);
    }
    const bool keep_va = ((ctrl_flags & Q4_IMG_PREEMPT_KEEP_CTRL_VA) != 0u);
    if (!keep_va && ctrl_va != 0ULL &&
        (((ctrl_va >> 32) != 0ULL) || ((ctrl_va & 3ULL) != 0ULL))) {
        if (out_prev_flags) {
            *out_prev_flags = atomic_load_explicit(&eng->local_preempt_flags, memory_order_acquire);
        }
        return Q4_IMG_ERR_ARG;
    }
    const uint32_t clean_flags = ctrl_flags & ~Q4_IMG_PREEMPT_KEEP_CTRL_VA;
    uint32_t prev = atomic_exchange_explicit(&eng->local_preempt_flags, clean_flags,
                                             memory_order_acq_rel);
    if (!keep_va) eng->local_preempt_ctrl_va = ctrl_va;
    if (out_prev_flags) *out_prev_flags = prev;
    return Q4_IMG_OK;
}

int q4_img_engine_request_preempt(q4_img_engine_t *eng, bool auto_yield) {
    if (!eng) return Q4_IMG_ERR_ARG;
    if (eng->rpc) return q4_img_fastrpc_request_preempt(eng->rpc, auto_yield);
    const uint32_t flags = Q4_IMG_PREEMPT_CANCEL |
                           (auto_yield ? Q4_IMG_PREEMPT_AUTO_YIELD : 0u);
    atomic_store_explicit(&eng->local_preempt_flags, flags, memory_order_release);
    return Q4_IMG_OK;
}

int q4_img_engine_clear_preempt(q4_img_engine_t *eng) {
    if (!eng) return Q4_IMG_ERR_ARG;
    if (eng->rpc) return q4_img_fastrpc_clear_preempt(eng->rpc);
    atomic_store_explicit(&eng->local_preempt_flags, 0u, memory_order_release);
    return Q4_IMG_OK;
}

bool q4_img_engine_is_yielded(const q4_img_engine_t *eng) {
    if (!eng) return false;
    if (eng->rpc) return q4_img_fastrpc_is_yielded(eng->rpc);
    return atomic_load_explicit(&eng->local_yielded, memory_order_acquire);
}

static void eng_maybe_yield_on_preempt(q4_img_engine_t *eng,
                                       const q4_img_gen_req_t *req,
                                       uint32_t *io_yield_count,
                                       double *io_yield_ms) {
    if (!eng || !req) return;
    if (!req->yield_on_preempt && !eng_auto_yield_requested(eng)) return;
    if (q4_img_engine_is_yielded(eng)) return;
    const uint64_t ty0 = q4_img_now_ns();
    if (q4_img_engine_yield_vtcm(eng, req->yield_flags, NULL) == Q4_IMG_OK) {
        if (io_yield_count) (*io_yield_count)++;
        if (io_yield_ms)    *io_yield_ms += (double)(q4_img_now_ns() - ty0) * 1e-6;
    }
}

static int eng_handle_step_boundary(q4_img_engine_t *eng,
                                    const q4_img_gen_req_t *req,
                                    uint32_t step_completed,
                                    uint32_t total_steps,
                                    float sigma_next,
                                    const float *latents_z,
                                    size_t latents_elems,
                                    uint32_t latents_c,
                                    uint32_t latents_h,
                                    uint32_t latents_w,
                                    uint32_t *io_yield_count,
                                    double *io_yield_ms) {
    if (atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
        return Q4_IMG_ERR_CANCELLED;
    }
    if (eng_is_preempt_requested(eng)) {
        eng_maybe_yield_on_preempt(eng, req, io_yield_count, io_yield_ms);
        return Q4_IMG_ERR_PREEMPTED;
    }
    if (!req->step_boundary_cb) return Q4_IMG_OK;

    q4_img_step_boundary_info_t info;
    info.step_completed = step_completed;
    info.total_steps    = total_steps;
    info.sigma_next     = sigma_next;
    info.latents_z      = latents_z;
    info.latents_elems  = latents_elems;
    info.latents_c      = latents_c;
    info.latents_h      = latents_h;
    info.latents_w      = latents_w;

    const q4_img_step_action_t act = req->step_boundary_cb(&info, req->step_boundary_user);
    if (act == Q4_IMG_STEP_CONTINUE) {
        if (atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
            return Q4_IMG_ERR_CANCELLED;
        }
        if (eng_is_preempt_requested(eng)) {
            eng_maybe_yield_on_preempt(eng, req, io_yield_count, io_yield_ms);
            return Q4_IMG_ERR_PREEMPTED;
        }
        if (q4_img_engine_is_yielded(eng)) {
            return Q4_IMG_ERR_YIELDED;
        }
        return Q4_IMG_OK;
    }
    if (act == Q4_IMG_STEP_PREEMPT) {
        eng_maybe_yield_on_preempt(eng, req, io_yield_count, io_yield_ms);
        return Q4_IMG_ERR_PREEMPTED;
    }
    if (act == Q4_IMG_STEP_YIELD_RESUME) {
        const uint64_t ty0 = q4_img_now_ns();
        uint32_t released = 0u;
        int yrc = q4_img_engine_yield_vtcm(eng, req->yield_flags, &released);
        if (yrc != Q4_IMG_OK) return yrc;
        if (io_yield_count) (*io_yield_count)++;

        bool keep_going = true;
        if (req->on_yielded_cb) {
            keep_going = req->on_yielded_cb(&info, released, req->step_boundary_user);
        }
        if (io_yield_ms) *io_yield_ms += (double)(q4_img_now_ns() - ty0) * 1e-6;

        if (!keep_going) {
            return Q4_IMG_ERR_PREEMPTED;
        }
        if (atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
            return Q4_IMG_ERR_CANCELLED;
        }

        const uint64_t tr0 = q4_img_now_ns();
        int rrc = q4_img_engine_resume_vtcm(eng, 0u, NULL, NULL);
        if (io_yield_ms) *io_yield_ms += (double)(q4_img_now_ns() - tr0) * 1e-6;
        return rrc;
    }
    return Q4_IMG_ERR_ARG;
}

void q4_img_engine_close(q4_img_engine_t *eng) {
    if (!eng) return;
    atomic_store_explicit(&eng->cancel_flag, true, memory_order_release);
    /* Free persistent GPU VAE cache, TE prompt cache & tiny FLUX.2 modulation cache BEFORE closing files! */
    te_prompt_cache_clear(&eng->te_cache);
    free(eng->f2_mod_cache.buf);
    memset(&eng->f2_mod_cache, 0, sizeof(eng->f2_mod_cache));
    q4_img_vae_ocl_cache_destroy(eng->vae_ocl_cache);
    eng->vae_ocl_cache = NULL;
    q4_img_stream_destroy(eng->stream);
    eng->stream = NULL;
    q4_img_fastrpc_close(eng->rpc);
    eng->rpc = NULL;
    q4_img_file_close(eng->vae);
    q4_img_file_close(eng->te);
    q4_img_file_close(eng->dit);
    free(eng);
    purge_host_allocator();
}

const char *q4_img_engine_last_error(const q4_img_engine_t *eng) {
    return eng ? eng->last_err : "";
}

void q4_img_engine_get_caps(const q4_img_engine_t *eng, q4_img_dsp_caps_t *out_caps) {
    if (!out_caps) return;
    memset(out_caps, 0, sizeof(*out_caps));
    if (!eng) {
        snprintf(out_caps->backend_name, sizeof(out_caps->backend_name), "cpu-ref");
        return;
    }
    if (eng->rpc) {
        q4_img_fastrpc_get_caps(eng->rpc, out_caps);
        return;
    }
    *out_caps = eng->caps;
    out_caps->vtcm_yielded = atomic_load_explicit(&eng->local_yielded, memory_order_acquire);
    if (out_caps->vtcm_yielded) {
        out_caps->vtcm_locked_bytes = 0u;
    }
}

/* =========================================================================
 * Helpers for Stage-Bin Dump/Load & Ming-Image-0.2-Design Real Forward Pass
 * ========================================================================= */

static int write_f32_stage_bin(const char *dir, const char *name, const float *buf, size_t count) {
    if (!dir || !dir[0] || !name || !buf || count == 0u) return Q4_IMG_OK;
    (void)mkdir(dir, 0755);
    char path[768];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *fp = fopen(path, "wb");
    if (!fp) return Q4_IMG_ERR_IO;
    const size_t nw = fwrite(buf, sizeof(float), count, fp);
    fclose(fp);
    return (nw == count) ? Q4_IMG_OK : Q4_IMG_ERR_IO;
}

static int read_f32_stage_bin(const char *dir, const char *name, float **out_buf, size_t *out_count) {
    if (out_buf)   *out_buf   = NULL;
    if (out_count) *out_count = 0u;
    if (!dir || !dir[0] || !name || !out_buf || !out_count) return Q4_IMG_ERR_ARG;
    char path[768];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *fp = fopen(path, "rb");
    if (!fp) return Q4_IMG_ERR_IO;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return Q4_IMG_ERR_IO; }
    long sz = ftell(fp);
    if (sz <= 0L || (sz % (long)sizeof(float)) != 0L) { fclose(fp); return Q4_IMG_ERR_FORMAT; }
    if (fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return Q4_IMG_ERR_IO; }
    const size_t n = (size_t)sz / sizeof(float);
    float *buf = (float *)malloc((size_t)sz);
    if (!buf) { fclose(fp); return Q4_IMG_ERR_OOM; }
    if (fread(buf, sizeof(float), n, fp) != n) { free(buf); fclose(fp); return Q4_IMG_ERR_IO; }
    fclose(fp);
    *out_buf   = buf;
    *out_count = n;
    return Q4_IMG_OK;
}

static uint32_t parse_token_ids_csv(const char *csv, int32_t *out_ids, uint32_t max_ids) {
    if (!csv || !out_ids || max_ids == 0u) return 0u;
    uint32_t n = 0u;
    const char *p = csv;
    while (*p && n < max_ids) {
        while (*p && (*p == ',' || isspace((unsigned char)*p))) p++;
        if (!*p) break;
        char *ep = NULL;
        long v = strtol(p, &ep, 10);
        if (!ep || ep == p) break;
        out_ids[n++] = (int32_t)v;
        p = ep;
    }
    return n;
}

static bool probe_sibling_tokenizer(const char *model_path, char *out_path, size_t cap) {
    if (!model_path || !model_path[0] || !out_path || cap == 0u) return false;
    const char *slash = strrchr(model_path, '/');
    if (slash) {
        const size_t dlen = (size_t)(slash - model_path);
        if (dlen + 24u < cap) {
            snprintf(out_path, cap, "%.*s/mllm_tokenizer.json", (int)dlen, model_path);
            FILE *fp = fopen(out_path, "rb");
            if (fp) { fclose(fp); return true; }
        }
    }
    return false;
}

static bool probe_sibling_flux2_tokenizer(const char *model_path, char *out_path, size_t cap) {
    if (!model_path || !model_path[0] || !out_path || cap == 0u) return false;
    const char *slash = strrchr(model_path, '/');
    if (!slash) return false;
    const size_t dlen = (size_t)(slash - model_path);
    static const char *const k_names[2] = { "flux2_qwen3_tokenizer.json", "tokenizer.json" };
    for (int i = 0; i < 2; i++) {
        if (dlen + 2u + strlen(k_names[i]) < cap) {
            snprintf(out_path, cap, "%.*s/%s", (int)dlen, model_path, k_names[i]);
            FILE *fp = fopen(out_path, "rb");
            if (fp) { fclose(fp); return true; }
        }
    }
    return false;
}

static uint8_t f32_to_u8_px(float v) {
    if (!isfinite(v)) return 0u;
    float s = (v * 0.5f + 0.5f) * 255.0f;
    if (s <= 0.0f) return 0u;
    if (s >= 255.0f) return 255u;
    return (uint8_t)(s + 0.5f);
}

static void build_layer_png_path(const char *base_png, uint32_t layer_idx, char *out, size_t cap) {
    if (!base_png || !out || cap == 0u) return;
    size_t len = strlen(base_png);
    if (len >= 4u &&
        (strcmp(base_png + len - 4u, ".png") == 0 || strcmp(base_png + len - 4u, ".PNG") == 0)) {
        len -= 4u;
    }
    snprintf(out, cap, "%.*s_layer%u.png", (int)len, base_png, layer_idx);
}

static void composite_rgba_over(uint8_t *dst_rgba, const uint8_t *src_rgba, size_t n_px) {
    for (size_t p = 0u; p < n_px; p++) {
        const float sa = (float)src_rgba[p * 4u + 3u] * (1.0f / 255.0f);
        const float da = (float)dst_rgba[p * 4u + 3u] * (1.0f / 255.0f);
        const float oa = sa + da * (1.0f - sa);
        if (oa <= 1e-6f) {
            dst_rgba[p * 4u + 0u] = 0u;
            dst_rgba[p * 4u + 1u] = 0u;
            dst_rgba[p * 4u + 2u] = 0u;
            dst_rgba[p * 4u + 3u] = 0u;
            continue;
        }
        const float inv_oa = 1.0f / oa;
        for (uint32_t c = 0u; c < 3u; c++) {
            const float sc = (float)src_rgba[p * 4u + c];
            const float dc = (float)dst_rgba[p * 4u + c];
            float oc = (sc * sa + dc * da * (1.0f - sa)) * inv_oa;
            if (oc < 0.0f) oc = 0.0f;
            if (oc > 255.0f) oc = 255.0f;
            dst_rgba[p * 4u + c] = (uint8_t)(oc + 0.5f);
        }
        float a8 = oa * 255.0f;
        if (a8 > 255.0f) a8 = 255.0f;
        dst_rgba[p * 4u + 3u] = (uint8_t)(a8 + 0.5f);
    }
}

/* Real end-to-end 3-stage Ming-Image-0.2-Design / Design-Layer neural execution:
 *   Stage 1: BailingMoeV2 20L MoE TE (+ optional Stage-1 Qwen2_5_VisionTransformer) + 28L Connector
 *   Stage 2: 34-block FP8_E4M3 S3-DiT FlowMatchEuler denoising (g_cnt=1..8 RGBA layers)
 *   Stage 3: 110-tensor AutoencoderKLQwenImage 2D-tap WanVAE -> 4-ch RGBA IPTC PNG(s) */
static int run_ming_image_02_generate(q4_img_engine_t *eng,
                                      const q4_img_gen_req_t *req,
                                      uint32_t width,
                                      uint32_t height,
                                      uint32_t steps,
                                      uint64_t t_total0,
                                      q4_img_gen_stats_t *out_stats) {
    const q4_img_header_t *dh = &eng->dit->hdr;
    const uint32_t g_cnt   = (req->layer_count == 0u) ? 1u : req->layer_count;
    if (g_cnt > Q4_IMG_MING_MAX_LAYERS) {
        eng_set_err(eng, "Ming-Image layer_count exceeds maximum (8)");
        return Q4_IMG_ERR_ARG;
    }
    const uint32_t c_lat           = 16u;
    const uint32_t w_lat           = (width  / 8u >= 2u) ? (width  / 8u) : 2u;
    const uint32_t h_lat           = (height / 8u >= 2u) ? (height / 8u) : 2u;
    const uint32_t n_patch         = (w_lat / 2u) * (h_lat / 2u);
    const size_t   n_lat_per_layer = (size_t)c_lat * (size_t)h_lat * (size_t)w_lat;
    const size_t   n_lat_el        = (size_t)g_cnt * n_lat_per_layer;
    uint64_t total_pcycles         = 0ULL;

    /* Release generic engine stream slots before Stage 1 so stages stay strictly phased */
    q4_img_stream_release_all(eng->stream);

    /* =====================================================================
     * STAGE 1: BailingMoeV2 TE (+ Optional Stage-1 Vision) + 28L Connector
     * ===================================================================== */
    const uint64_t t_s1_0 = q4_img_now_ns();
    q4_img_te_timing_t  te_tm  = {0};
    q4_img_dit_timing_t dit_tm = {0};
    q4_img_vae_timing_t vae_tm = {0};
    float   *scale_embeds  = NULL;
    float   *cap_feats_2   = NULL;
    uint32_t n_scale       = 256u;
    uint32_t n_direct      = 0u;
    bool     te_used_vision = false;
    uint8_t *ref_rgba_pre  = NULL;
    uint32_t ref_rgba_w    = 0u;
    uint32_t ref_rgba_h    = 0u;
    const bool has_ref_image = (req->ref_image_path && req->ref_image_path[0]);
    int      rc            = Q4_IMG_OK;

    if (req->load_stage_dir && req->load_stage_dir[0]) {
        size_t sc_cnt = 0u, cf_cnt = 0u;
        if (read_f32_stage_bin(req->load_stage_dir, "scale_embeds.bin", &scale_embeds, &sc_cnt) == Q4_IMG_OK &&
            read_f32_stage_bin(req->load_stage_dir, "cap_feats_2.bin",  &cap_feats_2,  &cf_cnt) == Q4_IMG_OK &&
            (sc_cnt % 2560u) == 0u && (cf_cnt % 3840u) == 0u && sc_cnt > 0u) {
            n_scale  = (uint32_t)(sc_cnt / 2560u);
            n_direct = (uint32_t)(cf_cnt / 3840u);
        } else {
            free(scale_embeds); scale_embeds = NULL;
            free(cap_feats_2);  cap_feats_2  = NULL;
        }
    }

    if (!scale_embeds) {
        if (!q4_img_ming_te_file_valid(eng->te)) {
            eng_set_err(eng, "Ming-Image-0.2 requires valid --te ming_bailing_te_w4g64.q4img or --load-stage-bin");
            return Q4_IMG_ERR_ARG;
        }
        int32_t *prompt_ids = (int32_t *)malloc(Q4_IMG_MING_MAX_PROMPT_TOKENS * sizeof(int32_t));
        if (!prompt_ids) {
            eng_set_err(eng, "Stage 1 TE prompt_ids allocation failed");
            return Q4_IMG_ERR_OOM;
        }
        uint32_t n_ids = 0u;
        if (req->token_ids_csv && req->token_ids_csv[0]) {
            n_ids = parse_token_ids_csv(req->token_ids_csv, prompt_ids, Q4_IMG_MING_MAX_PROMPT_TOKENS);
            if (n_ids == 0u) {
                free(prompt_ids);
                eng_set_err(eng, "Stage 1 Ming TE --token-ids produced 0 tokens");
                return Q4_IMG_ERR_ARG;
            }
        } else {
            const char *tok_path = (req->tokenizer_json_path && req->tokenizer_json_path[0])
                                 ? req->tokenizer_json_path : NULL;
            char probed_tok[640];
            if (!tok_path && probe_sibling_tokenizer(eng->te->path, probed_tok, sizeof(probed_tok))) {
                tok_path = probed_tok;
            }
            if (!tok_path && probe_sibling_tokenizer(eng->dit->path, probed_tok, sizeof(probed_tok))) {
                tok_path = probed_tok;
            }
            if (!tok_path || !tok_path[0]) {
                free(prompt_ids);
                eng_set_err(eng, "Stage 1 Ming TE requires mllm_tokenizer.json (--tokenizer or sibling file)");
                return Q4_IMG_ERR_ARG;
            }
            const char *pstr = (req->prompt && req->prompt[0]) ? req->prompt : "A sunlit stone courtyard";
            const char *enc_str = pstr;
            char *fmt_buf = NULL;
            if (!req->ming_raw_prompt) {
                const size_t fmt_cap = strlen(pstr) + 256u;
                fmt_buf = (char *)malloc(fmt_cap);
                if (!fmt_buf) {
                    free(prompt_ids);
                    eng_set_err(eng, "Stage 1 Ming TE chat prompt allocation failed");
                    return Q4_IMG_ERR_OOM;
                }
                if (q4_img_ming_format_chat_prompt(pstr, fmt_buf, fmt_cap) == Q4_IMG_OK) {
                    enc_str = fmt_buf;
                }
            }
            int trc = q4_img_ming_bpe_encode(tok_path, enc_str, prompt_ids,
                                             Q4_IMG_MING_MAX_PROMPT_TOKENS, &n_ids);
            free(fmt_buf);
            if (trc != Q4_IMG_OK || n_ids == 0u) {
                free(prompt_ids);
                eng_set_err(eng, "Stage 1 Ming TE BPE tokenization failed");
                return (trc != Q4_IMG_OK) ? trc : Q4_IMG_ERR_ARG;
            }
        }

        bool want_vis = (has_ref_image && q4_img_ming_te_has_vision(eng->te));
        if (want_vis) {
            rc = q4_img_read_png_rgba(req->ref_image_path, &ref_rgba_pre, &ref_rgba_w, &ref_rgba_h, NULL);
            if (rc != Q4_IMG_OK || !ref_rgba_pre) {
                free(prompt_ids);
                free(ref_rgba_pre);
                eng_set_err(eng, "failed to read --ref-image PNG/RGBA for Stage 1 vision");
                return (rc != Q4_IMG_OK) ? rc : Q4_IMG_ERR_FORMAT;
            }
        }

        uint8_t te_key[32];
        q4_img_te_cache_compute_key(dh->arch_id, eng->te->hdr.payload_sha256, eng->te->file_size,
                                    prompt_ids, n_ids, n_ids,
                                    want_vis ? ref_rgba_pre : NULL,
                                    want_vis ? ref_rgba_w : 0u,
                                    want_vis ? ref_rgba_h : 0u,
                                    te_key);
        const bool te_cache_hit = te_prompt_cache_lookup(&eng->te_cache, dh->arch_id, te_key,
                                                         &scale_embeds, &n_scale,
                                                         &cap_feats_2, &n_direct,
                                                         &te_used_vision);
        if (!te_cache_hit) {
            if (want_vis) {
                rc = q4_img_ming_te_encode_with_image_ex(eng->te, eng->rpc, prompt_ids, n_ids,
                                                         ref_rgba_pre, ref_rgba_w, ref_rgba_h,
                                                         &scale_embeds, &cap_feats_2, &n_direct,
                                                         &total_pcycles, &te_tm);
                if (rc == Q4_IMG_OK) te_used_vision = true;
            } else {
                rc = q4_img_ming_te_encode_ex(eng->te, eng->rpc, prompt_ids, n_ids,
                                              &scale_embeds, &cap_feats_2, &total_pcycles, &te_tm);
                n_direct = n_ids;
            }
        }
        free(prompt_ids);
        if (rc != Q4_IMG_OK) {
            free(ref_rgba_pre);
            const double s1_ms = (double)(q4_img_now_ns() - t_s1_0) * 1e-6;
            if (rc == Q4_IMG_ERR_PREEMPTED &&
                atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
                eng_clear_cancel_preempt_latch(eng);
                if (out_stats) {
                    out_stats->stage1_te_ms = s1_ms;
                    out_stats->total_ms     = (double)(q4_img_now_ns() - t_total0) * 1e-6;
                    out_stats->used_dsp     = eng->caps.dsp_active;
                    out_stats->cancelled    = true;
                }
                eng_set_err(eng, "cancelled during Stage 1 BailingMoeV2 TE");
                return Q4_IMG_ERR_CANCELLED;
            }
            if (rc == Q4_IMG_ERR_PREEMPTED) {
                uint32_t yc = 0u; double yms = 0.0;
                eng_maybe_yield_on_preempt(eng, req, &yc, &yms);
                if (out_stats) {
                    out_stats->stage1_te_ms     = s1_ms;
                    out_stats->total_ms         = (double)(q4_img_now_ns() - t_total0) * 1e-6;
                    out_stats->used_dsp         = eng->caps.dsp_active;
                    out_stats->preempted        = true;
                    out_stats->vtcm_yield_count = yc;
                    out_stats->vtcm_yield_ms    = yms;
                }
                eng_set_err(eng, "preempted during Stage 1 BailingMoeV2 TE");
                return Q4_IMG_ERR_PREEMPTED;
            }
            eng_set_err(eng, "Stage 1 BailingMoeV2 TE forward failed");
            return rc;
        }
        n_scale = 256u;
        if (!te_cache_hit && scale_embeds) {
            te_prompt_cache_store(&eng->te_cache, dh->arch_id, te_key, te_used_vision,
                                  scale_embeds, (size_t)n_scale * 2560u, n_scale,
                                  cap_feats_2, (cap_feats_2 && n_direct > 0u) ? ((size_t)n_direct * 3840u) : 0u,
                                  n_direct);
        }
    }

    if (req->dump_stage_dir && req->dump_stage_dir[0]) {
        (void)write_f32_stage_bin(req->dump_stage_dir, "scale_embeds.bin",
                                  scale_embeds, (size_t)n_scale * 2560u);
        if (cap_feats_2 && n_direct > 0u) {
            (void)write_f32_stage_bin(req->dump_stage_dir, "cap_feats_2.bin",
                                      cap_feats_2, (size_t)n_direct * 3840u);
        }
    }
    q4_img_fastrpc_release_scratch(eng->rpc);
    purge_host_allocator();
    const double stage1_ms = (double)(q4_img_now_ns() - t_s1_0) * 1e-6;

    if (atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
        eng_clear_cancel_preempt_latch(eng);
        free(ref_rgba_pre); free(scale_embeds); free(cap_feats_2);
        if (out_stats) {
            out_stats->stage1_te_ms = stage1_ms;
            out_stats->total_ms     = (double)(q4_img_now_ns() - t_total0) * 1e-6;
            out_stats->cancelled    = true;
        }
        eng_set_err(eng, "cancelled after Stage 1 TE");
        return Q4_IMG_ERR_CANCELLED;
    }
    if (eng_is_preempt_requested(eng)) {
        uint32_t yc = 0u; double yms = 0.0;
        eng_maybe_yield_on_preempt(eng, req, &yc, &yms);
        free(ref_rgba_pre); free(scale_embeds); free(cap_feats_2);
        if (out_stats) {
            out_stats->stage1_te_ms     = stage1_ms;
            out_stats->total_ms         = (double)(q4_img_now_ns() - t_total0) * 1e-6;
            out_stats->used_dsp         = eng->caps.dsp_active;
            out_stats->preempted        = true;
            out_stats->vtcm_yield_count = yc;
            out_stats->vtcm_yield_ms    = yms;
        }
        eng_set_err(eng, "preempted after Stage 1 TE");
        return Q4_IMG_ERR_PREEMPTED;
    }

    /* =====================================================================
     * STAGE 2: Real 34-Block Ming-Image-0.2-Design S3-DiT FlowMatchEuler
     * ===================================================================== */
    if (q4_img_is_low_ram_device()) {
        te_prompt_cache_clear(&eng->te_cache);
        q4_img_vae_ocl_cache_trim_weights(eng->vae_ocl_cache);
    }
    const uint64_t t_s2_0 = q4_img_now_ns();
    q4_img_sched_cfg_t scfg;
    q4_img_sched_cfg_for_arch(dh->arch_id, steps, n_patch,
                              (dh->flow_base_shift > 0.0f) ? dh->flow_base_shift : 6.0f,
                              dh->default_cfg, &scfg);
    if (req->ming_sched_mode == 0u || req->ming_sched_mode == 1u) {
        scfg.shift_mode = Q4_IMG_SHIFT_MING_DYNAMIC;
    } else if (req->ming_sched_mode == 2u) {
        scfg.shift_mode = Q4_IMG_SHIFT_MING_DYN_FULL;
    } else if (req->ming_sched_mode == 3u) {
        scfg.shift_mode = Q4_IMG_SHIFT_LINEAR;
    }
    q4_img_sched_state_t sched;
    rc = q4_img_sched_init(&sched, &scfg);
    if (rc != Q4_IMG_OK) {
        free(ref_rgba_pre); free(scale_embeds); free(cap_feats_2);
        eng_set_err(eng, "FlowMatchEuler scheduler init failed");
        return rc;
    }

    /* Optional P1-1 Reference Image Encode via real 4-ch WanVAE Encoder for F=2 Image Edit / Layer Decomp */
    float *ref_latents_chw = NULL;
    if (has_ref_image) {
        uint8_t *ref_rgba = ref_rgba_pre;
        uint32_t rw = ref_rgba_w, rh = ref_rgba_h;
        ref_rgba_pre = NULL;
        if (!ref_rgba) {
            rc = q4_img_read_png_rgba(req->ref_image_path, &ref_rgba, &rw, &rh, NULL);
            if (rc != Q4_IMG_OK || !ref_rgba) {
                free(scale_embeds); free(cap_feats_2);
                eng_set_err(eng, "failed to read --ref-image PNG/RGBA");
                return (rc != Q4_IMG_OK) ? rc : Q4_IMG_ERR_FORMAT;
            }
        }
        ref_latents_chw = (float *)malloc(n_lat_per_layer * sizeof(float));
        if (!ref_latents_chw) {
            free(ref_rgba); free(scale_embeds); free(cap_feats_2);
            eng_set_err(eng, "OOM allocating ref_latents_chw");
            return Q4_IMG_ERR_OOM;
        }
        rc = q4_img_vae_encode_rgba_u8(eng->vae, eng->rpc, ref_rgba, rw, rh,
                                       w_lat, h_lat, ref_latents_chw, NULL);
        free(ref_rgba);
        if (rc != Q4_IMG_OK) {
            free(ref_latents_chw); free(scale_embeds); free(cap_feats_2);
            eng_set_err(eng, "failed to encode --ref-image via 4-ch WanVAE Encoder");
            return rc;
        }
    } else {
        free(ref_rgba_pre);
        ref_rgba_pre = NULL;
    }

    float   *latents_chw = (float   *)malloc(n_lat_el * sizeof(float));
    float   *v_pred_chw  = (float   *)malloc(n_lat_el * sizeof(float));
    float   *x0_hat_chw  = (float   *)malloc(n_lat_el * sizeof(float));
    float   *x0_hwc      = req->progress_cb ? (float *)malloc(n_lat_per_layer * sizeof(float)) : NULL;
    uint8_t *prev_rgb    = req->progress_cb ? (uint8_t *)malloc((size_t)(w_lat * 2u) * (size_t)(h_lat * 2u) * 3u) : NULL;
    if (!latents_chw || !v_pred_chw || !x0_hat_chw || (req->progress_cb && (!x0_hwc || !prev_rgb))) {
        free(latents_chw); free(v_pred_chw); free(x0_hat_chw); free(x0_hwc); free(prev_rgb);
        free(ref_latents_chw); free(scale_embeds); free(cap_feats_2);
        eng_set_err(eng, "Stage 2 Ming S3-DiT buffer allocation failed");
        return Q4_IMG_ERR_OOM;
    }

    /* Initialize starting latent noise x_1 (or load exact seed tensor from load_stage_dir).
     * vLLM-Omni #11200 safety: perturb seed when editing a reference image so reusing
     * a generated image's original seed never triggers streaking/posterization! */
    bool loaded_init_lat = false;
    if (req->load_stage_dir && req->load_stage_dir[0]) {
        float *li = NULL;
        size_t li_cnt = 0u;
        if (read_f32_stage_bin(req->load_stage_dir, "latents_init.bin", &li, &li_cnt) == Q4_IMG_OK) {
            if (li_cnt == n_lat_el) {
                memcpy(latents_chw, li, n_lat_el * sizeof(float));
                loaded_init_lat = true;
            }
            free(li);
        }
    }
    if (!loaded_init_lat) {
        const uint64_t eff_seed = has_ref_image
                                ? ((uint64_t)req->seed ^ 0x9E3779B97F4A7C15ULL)
                                : (uint64_t)req->seed;
        init_gaussian_latents(latents_chw, n_lat_el, eff_seed);
    }

    q4_img_ming_dit_t *mdit = NULL;
    rc = q4_img_ming_dit_create(eng->dit, eng->rpc, &mdit);
    if (rc == Q4_IMG_OK) {
        rc = q4_img_ming_dit_set_layer_count(mdit, g_cnt);
    }
    if (rc == Q4_IMG_OK && ref_latents_chw) {
        rc = q4_img_ming_dit_set_ref_latent(mdit, ref_latents_chw, h_lat, w_lat);
    }
    free(ref_latents_chw);
    ref_latents_chw = NULL;
    if (rc == Q4_IMG_OK) {
        q4_img_ming_dit_set_cache_budget_mb(mdit, req->dit_cache_mb);
        q4_img_ming_dit_set_fbcache_thresh(mdit, req->fbcache_thresh);
        rc = q4_img_ming_dit_prepare_caption(mdit, scale_embeds, n_scale, cap_feats_2, n_direct, &total_pcycles);
    }
    /* Free Stage 1 conditioning buffers right after 2L context_refiner caches them */
    free(scale_embeds); scale_embeds = NULL;
    free(cap_feats_2);  cap_feats_2  = NULL;

    uint32_t steps_done       = 0u;
    uint32_t prev_emitted     = 0u;
    uint32_t vtcm_yield_count = 0u;
    double   vtcm_yield_ms    = 0.0;
    bool     cancelled        = false;
    bool     preempted        = false;

    if (rc == Q4_IMG_ERR_PREEMPTED) {
        if (atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
            cancelled = true;
        } else {
            eng_maybe_yield_on_preempt(eng, req, &vtcm_yield_count, &vtcm_yield_ms);
            preempted = true;
        }
    }

    const uint32_t total_active_steps = (sched.active_steps > 0u) ? sched.active_steps : steps;
    for (uint32_t step = 0u; step < steps && rc == Q4_IMG_OK; step++) {
        /* Skip degenerate dt==0 trailing steps (e.g. step 12 in upstream linspace(1,0,12)) */
        if (fabsf(sched.sigmas[step + 1u] - sched.sigmas[step]) < 1e-7f) {
            continue;
        }
        if (atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
            cancelled = true;
            break;
        }
        if (eng_is_preempt_requested(eng)) {
            eng_maybe_yield_on_preempt(eng, req, &vtcm_yield_count, &vtcm_yield_ms);
            preempted = true;
            rc = Q4_IMG_ERR_PREEMPTED;
            break;
        }
        rc = q4_img_ming_dit_step_vpred_layers(mdit, latents_chw, g_cnt, h_lat, w_lat,
                                               sched.sigmas[step], steps_done, total_active_steps,
                                               v_pred_chw, &total_pcycles);
        if (rc != Q4_IMG_OK) {
            if (rc == Q4_IMG_ERR_PREEMPTED) {
                if (atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
                    cancelled = true;
                } else {
                    eng_maybe_yield_on_preempt(eng, req, &vtcm_yield_count, &vtcm_yield_ms);
                    preempted = true;
                }
            }
            break;
        }

        if (step == 0u && req->dump_stage_dir && req->dump_stage_dir[0]) {
            (void)write_f32_stage_bin(req->dump_stage_dir, "vpred_step0.bin", v_pred_chw, n_lat_el);
        }

        rc = q4_img_sched_step(&sched, step, latents_chw, v_pred_chw, NULL, n_lat_el, x0_hat_chw);
        if (rc != Q4_IMG_OK) break;
        steps_done++;

        if (req->progress_cb) {
            const size_t sp = (size_t)h_lat * (size_t)w_lat;
            for (size_t pos = 0u; pos < sp; pos++) {
                float *dst = x0_hwc + pos * c_lat;
                for (uint32_t c = 0u; c < c_lat; c++) dst[c] = x0_hat_chw[(size_t)c * sp + pos];
            }
            uint32_t pw = 0u, ph = 0u;
            const uint8_t *pptr = NULL;
            if (q4_img_preview_x0_to_rgb(x0_hwc, w_lat, h_lat, c_lat,
                                         eng->dit->preview_proj, eng->dit->preview_proj_floats,
                                         prev_rgb, &pw, &ph) == Q4_IMG_OK) {
                pptr = prev_rgb;
                prev_emitted++;
            }
            if (!req->progress_cb(steps_done, total_active_steps, pptr, pw, ph, req->progress_user)) {
                atomic_store_explicit(&eng->cancel_flag, true, memory_order_release);
                cancelled = true;
                break;
            }
        }

        const float sigma_next = (step + 1u < steps) ? sched.sigmas[step + 1u] : 0.0f;
        int brc = eng_handle_step_boundary(eng, req, steps_done, total_active_steps, sigma_next,
                                           latents_chw, n_lat_el, c_lat, h_lat, w_lat,
                                           &vtcm_yield_count, &vtcm_yield_ms);
        if (brc == Q4_IMG_ERR_CANCELLED) {
            cancelled = true;
            break;
        }
        if (brc == Q4_IMG_ERR_PREEMPTED) {
            preempted = true;
            rc = Q4_IMG_ERR_PREEMPTED;
            break;
        }
        if (brc != Q4_IMG_OK) {
            rc = brc;
            break;
        }
    }

    q4_img_stream_stats_t dit_st;
    q4_img_ming_dit_get_stream_stats(mdit, &dit_st);
    q4_img_ming_dit_get_timing(mdit, &dit_tm);
    q4_img_ming_dit_destroy(mdit);
    free(v_pred_chw);
    free(x0_hat_chw);
    free(x0_hwc);
    free(prev_rgb);
    q4_img_fastrpc_release_scratch(eng->rpc);
    purge_host_allocator();
    const double stage2_ms = (double)(q4_img_now_ns() - t_s2_0) * 1e-6;

    if (cancelled) {
        eng_clear_cancel_preempt_latch(eng);
        free(latents_chw);
        if (out_stats) {
            out_stats->stage1_te_ms           = stage1_ms;
            out_stats->stage2_dit_ms          = stage2_ms;
            out_stats->total_ms               = (double)(q4_img_now_ns() - t_total0) * 1e-6;
            out_stats->steps_completed        = steps_done;
            out_stats->preview_frames_emitted = prev_emitted;
            out_stats->dsp_pcycles            = total_pcycles;
            out_stats->stream                 = dit_st;
            out_stats->used_dsp               = eng->caps.dsp_active;
            out_stats->cancelled              = true;
            out_stats->vtcm_yield_count       = vtcm_yield_count;
            out_stats->vtcm_yield_ms          = vtcm_yield_ms;
        }
        eng_set_err(eng, "image generation cancelled");
        return Q4_IMG_ERR_CANCELLED;
    }
    if (preempted || rc == Q4_IMG_ERR_PREEMPTED) {
        free(latents_chw);
        if (out_stats) {
            out_stats->stage1_te_ms           = stage1_ms;
            out_stats->stage2_dit_ms          = stage2_ms;
            out_stats->total_ms               = (double)(q4_img_now_ns() - t_total0) * 1e-6;
            out_stats->steps_completed        = steps_done;
            out_stats->preview_frames_emitted = prev_emitted;
            out_stats->dsp_pcycles            = total_pcycles;
            out_stats->stream                 = dit_st;
            out_stats->used_dsp               = eng->caps.dsp_active;
            out_stats->preempted              = true;
            out_stats->vtcm_yield_count       = vtcm_yield_count;
            out_stats->vtcm_yield_ms          = vtcm_yield_ms;
        }
        eng_set_err(eng, "image generation preempted");
        return Q4_IMG_ERR_PREEMPTED;
    }
    if (rc != Q4_IMG_OK) {
        free(latents_chw);
        eng_set_err(eng, "Stage 2 Ming S3-DiT denoising failed");
        return rc;
    }

    if (req->dump_stage_dir && req->dump_stage_dir[0]) {
        (void)write_f32_stage_bin(req->dump_stage_dir, "latents_x0.bin", latents_chw, n_lat_el);
    }

    /* =====================================================================
     * STAGE 3: Real 110-Tensor AutoencoderKLQwenImage 2D-Tap WanVAE -> PNG
     *   Emits native 4-ch RGBA PNG (color_type=6) whenever req->output_rgba
     *   is set OR decoded alpha drops below 0.98f (true transparent cutout!).
     * ===================================================================== */
    const uint64_t t_s3_0 = q4_img_now_ns();
    const uint32_t dec_w = w_lat * 8u;
    const uint32_t dec_h = h_lat * 8u;
    uint8_t *final_rgb  = NULL;
    uint8_t *final_rgba = NULL;
    bool     emit_rgba  = false;
    bool     vae_used_gpu = false;

    if (eng->vae && eng->vae->hdr.arch_id == (uint32_t)Q4_IMG_ARCH_VAE_QWEN_WAN &&
        eng->vae->tensor_count >= 146u) {
        const size_t sp_out = (size_t)dec_h * (size_t)dec_w;
        float *rgba_f32 = (float *)malloc(4u * sp_out * sizeof(float));
        if (!rgba_f32) {
            free(latents_chw);
            eng_set_err(eng, "Stage 3 WanVAE RGBA allocation failed");
            return Q4_IMG_ERR_OOM;
        }
        const char *lbl = (req->model_label && req->model_label[0])
                        ? req->model_label
                        : (dh->quant_profile[0] ? dh->quant_profile
                                                : (g_cnt > 1u ? "Ming-Image-0.2-Design-Layer"
                                                              : "Ming-Image-0.2-Design"));
        if (g_cnt == 1u) {
            rc = Q4_IMG_ERR_DSP;
            if (!req->disable_gpu_vae) {
                rc = q4_img_wan_vae_decode_ocl_cached(eng->vae_ocl_cache, eng->vae, latents_chw,
                                                      h_lat, w_lat, true, true, rgba_f32, &vae_tm);
                if (rc == Q4_IMG_OK) vae_used_gpu = true;
            }
            if (rc != Q4_IMG_OK) {
                rc = q4_img_wan_vae_decode_rgba_f32_ex(eng->vae, eng->rpc, latents_chw,
                                                       h_lat, w_lat, true, true, rgba_f32, &vae_tm);
            }
            free(latents_chw);
            latents_chw = NULL;
            if (rc == Q4_IMG_OK) {
                if (req->dump_stage_dir && req->dump_stage_dir[0]) {
                    (void)write_f32_stage_bin(req->dump_stage_dir, "vae_rgba_f32.bin",
                                              rgba_f32, 4u * sp_out);
                }
                float min_alpha = 1.0f;
                for (size_t p = 0u; p < sp_out; p++) {
                    float a01 = rgba_f32[3u * sp_out + p] * 0.5f + 0.5f;
                    if (a01 < min_alpha) min_alpha = a01;
                }
                emit_rgba = req->output_rgba || (min_alpha < 0.98f);
                if (emit_rgba) {
                    final_rgba = (uint8_t *)malloc(sp_out * 4u);
                    if (!final_rgba) {
                        free(rgba_f32);
                        eng_set_err(eng, "Stage 3 VAE output RGBA allocation failed");
                        return Q4_IMG_ERR_OOM;
                    }
                    for (size_t p = 0u; p < sp_out; p++) {
                        final_rgba[p * 4u + 0u] = f32_to_u8_px(rgba_f32[0u * sp_out + p]);
                        final_rgba[p * 4u + 1u] = f32_to_u8_px(rgba_f32[1u * sp_out + p]);
                        final_rgba[p * 4u + 2u] = f32_to_u8_px(rgba_f32[2u * sp_out + p]);
                        final_rgba[p * 4u + 3u] = f32_to_u8_px(rgba_f32[3u * sp_out + p]);
                    }
                } else {
                    final_rgb = (uint8_t *)malloc(sp_out * 3u);
                    if (!final_rgb) {
                        free(rgba_f32);
                        eng_set_err(eng, "Stage 3 VAE output RGB allocation failed");
                        return Q4_IMG_ERR_OOM;
                    }
                    for (size_t p = 0u; p < sp_out; p++) {
                        final_rgb[p * 3u + 0u] = f32_to_u8_px(rgba_f32[0u * sp_out + p]);
                        final_rgb[p * 3u + 1u] = f32_to_u8_px(rgba_f32[1u * sp_out + p]);
                        final_rgb[p * 3u + 2u] = f32_to_u8_px(rgba_f32[2u * sp_out + p]);
                    }
                }
            }
        } else {
            /* Ming-Image-0.2-Design-Layer multi-layer RGBA decomposition (g_cnt = 2..8):
             * Decode each layer to <stem>_layer{g}.png and alpha-composite to out_png_path. */
            emit_rgba = true;
            final_rgba = (uint8_t *)calloc(sp_out * 4u, 1u);
            uint8_t *layer_rgba = (uint8_t *)malloc(sp_out * 4u);
            if (!final_rgba || !layer_rgba) {
                free(layer_rgba); free(final_rgba); free(rgba_f32); free(latents_chw);
                eng_set_err(eng, "Stage 3 Design-Layer RGBA buffer allocation failed");
                return Q4_IMG_ERR_OOM;
            }
            for (uint32_t g = 0u; g < g_cnt && rc == Q4_IMG_OK; g++) {
                const float *g_lat = latents_chw + (size_t)g * n_lat_per_layer;
                q4_img_vae_timing_t gtm = {0};
                rc = Q4_IMG_ERR_DSP;
                if (!req->disable_gpu_vae) {
                    rc = q4_img_wan_vae_decode_ocl_cached(eng->vae_ocl_cache, eng->vae, g_lat,
                                                          h_lat, w_lat, true, true, rgba_f32, &gtm);
                    if (rc == Q4_IMG_OK) vae_used_gpu = true;
                }
                if (rc != Q4_IMG_OK) {
                    rc = q4_img_wan_vae_decode_rgba_f32_ex(eng->vae, eng->rpc, g_lat,
                                                           h_lat, w_lat, true, true, rgba_f32, &gtm);
                }
                vae_tm.im2col_ms += gtm.im2col_ms;
                vae_tm.gemm_ms   += gtm.gemm_ms;
                vae_tm.other_ms  += gtm.other_ms;
                if (rc != Q4_IMG_OK) break;

                for (size_t p = 0u; p < sp_out; p++) {
                    layer_rgba[p * 4u + 0u] = f32_to_u8_px(rgba_f32[0u * sp_out + p]);
                    layer_rgba[p * 4u + 1u] = f32_to_u8_px(rgba_f32[1u * sp_out + p]);
                    layer_rgba[p * 4u + 2u] = f32_to_u8_px(rgba_f32[2u * sp_out + p]);
                    layer_rgba[p * 4u + 3u] = f32_to_u8_px(rgba_f32[3u * sp_out + p]);
                }
                char lpath[768];
                build_layer_png_path(req->out_png_path, g, lpath, sizeof(lpath));
                rc = q4_img_write_png_rgba(lpath, layer_rgba, dec_w, dec_h, lbl);
                if (rc == Q4_IMG_OK) {
                    composite_rgba_over(final_rgba, layer_rgba, sp_out);
                }
            }
            free(layer_rgba);
            free(latents_chw);
            latents_chw = NULL;
        }
        free(rgba_f32);
    } else {
        /* Fallback when no WanVAE file is supplied alongside Ming DiT */
        final_rgb = (uint8_t *)malloc((size_t)dec_w * (size_t)dec_h * 3u);
        const size_t sp = (size_t)h_lat * (size_t)w_lat;
        float *lat_hwc = (float *)malloc(n_lat_per_layer * sizeof(float));
        if (!final_rgb || !lat_hwc) {
            free(latents_chw); free(final_rgb); free(lat_hwc);
            return Q4_IMG_ERR_OOM;
        }
        for (size_t pos = 0u; pos < sp; pos++) {
            float *dst = lat_hwc + pos * c_lat;
            for (uint32_t c = 0u; c < c_lat; c++) dst[c] = latents_chw[(size_t)c * sp + pos];
        }
        free(latents_chw);
        latents_chw = NULL;
        rc = q4_img_vae_decode_image_ex(eng->vae, eng->rpc, lat_hwc,
                                        w_lat, h_lat, c_lat, dec_w, dec_h, final_rgb);
        free(lat_hwc);
    }

    if (rc == Q4_IMG_OK) {
        const char *lbl = (req->model_label && req->model_label[0])
                        ? req->model_label
                        : (dh->quant_profile[0] ? dh->quant_profile
                                                : (g_cnt > 1u ? "Ming-Image-0.2-Design-Layer"
                                                              : "Ming-Image-0.2-Design"));
        if (emit_rgba && final_rgba) {
            rc = q4_img_write_png_rgba(req->out_png_path, final_rgba, dec_w, dec_h, lbl);
        } else if (final_rgb) {
            rc = q4_img_write_png_rgb(req->out_png_path, final_rgb, dec_w, dec_h, lbl);
        } else {
            rc = Q4_IMG_ERR_ENCODE;
        }
    }
    free(final_rgb);
    free(final_rgba);
    q4_img_fastrpc_release_scratch(eng->rpc);
    purge_host_allocator();
    const double stage3_ms = (double)(q4_img_now_ns() - t_s3_0) * 1e-6;

    if (out_stats) {
        out_stats->stage1_te_ms           = stage1_ms;
        out_stats->stage2_dit_ms          = stage2_ms;
        out_stats->stage3_vae_ms          = stage3_ms;
        out_stats->total_ms               = (double)(q4_img_now_ns() - t_total0) * 1e-6;
        out_stats->steps_completed        = steps_done;
        out_stats->preview_frames_emitted = prev_emitted;
        out_stats->dsp_pcycles            = total_pcycles;
        out_stats->stream                 = dit_st;
        out_stats->used_dsp               = eng->caps.dsp_active;
        out_stats->cancelled              = false;
        out_stats->te_io_ms               = te_tm.io_ms;
        out_stats->te_compute_ms          = te_tm.compute_ms;
        out_stats->dit_io_ms              = dit_tm.io_ms;
        out_stats->dit_dsp_ms             = dit_tm.dsp_ms;
        out_stats->dit_glue_ms            = dit_tm.glue_ms;
        out_stats->dit_cached_blocks      = dit_tm.cached_blocks;
        out_stats->fbcache_hits           = dit_tm.fbcache_hits;
        out_stats->vae_im2col_ms          = vae_tm.im2col_ms;
        out_stats->vae_gemm_ms            = vae_tm.gemm_ms;
        out_stats->vae_other_ms           = vae_tm.other_ms;
        out_stats->vae_used_gpu           = vae_used_gpu;
        out_stats->preempted              = (rc == Q4_IMG_ERR_PREEMPTED);
        out_stats->vtcm_yield_count       = vtcm_yield_count;
        out_stats->vtcm_yield_ms          = vtcm_yield_ms;
        out_stats->output_is_rgba         = emit_rgba;
        out_stats->sched_active_steps     = sched.active_steps;
        out_stats->te_used_vision         = te_used_vision;
        out_stats->layers_generated       = (rc == Q4_IMG_OK) ? g_cnt : 0u;
    }
    if (rc == Q4_IMG_ERR_PREEMPTED &&
        atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
        eng_clear_cancel_preempt_latch(eng);
        if (out_stats) { out_stats->preempted = false; out_stats->cancelled = true; }
        eng_set_err(eng, "cancelled during Stage 3 WanVAE");
        return Q4_IMG_ERR_CANCELLED;
    }
    if (rc != Q4_IMG_OK) {
        eng_set_err(eng, (rc == Q4_IMG_ERR_PREEMPTED)
                         ? "preempted during Stage 3 WanVAE"
                         : "Stage 3 WanVAE decode or PNG write failed");
    }
    return rc;
}

/* Real end-to-end 3-stage Apache-2.0 FLUX.2-klein-4B neural execution:
 *   Stage 1: Qwen3-4B 27L Causal TE (taps 9, 18, 27 -> [512, 7680], #1182 masked)
 *   Stage 2: 25-block FLUX.2-klein-4B DiT (5 Double + 20 Single, 4-step empirical mu)
 *   Stage 3: AutoencoderKLFlux2 / FLUX.2-small-decoder (Adreno OpenCL + Hexagon/CPU) */
static int run_flux2_klein_4b_generate(q4_img_engine_t *eng,
                                       const q4_img_gen_req_t *req,
                                       uint32_t width,
                                       uint32_t height,
                                       uint32_t steps,
                                       uint64_t t_total0,
                                       q4_img_gen_stats_t *out_stats) {
    const q4_img_header_t *dh = &eng->dit->hdr;
    const uint32_t c_lat     = 128u;
    const uint32_t w_lat     = (width  / 16u >= 1u) ? (width  / 16u) : 1u;
    const uint32_t h_lat     = (height / 16u >= 1u) ? (height / 16u) : 1u;
    const uint32_t n_img_tok = w_lat * h_lat;
    const size_t   n_lat_el  = (size_t)c_lat * (size_t)n_img_tok;
    uint64_t total_pcycles   = 0ULL;

    q4_img_stream_release_all(eng->stream);

    /* =====================================================================
     * STAGE 1: Qwen3-4B 27L Text Encoder -> [512, 7680] FP32
     * ===================================================================== */
    const uint64_t t_s1_0 = q4_img_now_ns();
    q4_img_te_timing_t  te_tm  = {0};
    q4_img_dit_timing_t dit_tm = {0};
    q4_img_vae_timing_t vae_tm = {0};
    float   *prompt_embeds = NULL;
    uint32_t n_txt         = Q4_IMG_QWEN3_MAX_SEQ_LEN;
    int      rc            = Q4_IMG_OK;

    if (req->load_stage_dir && req->load_stage_dir[0]) {
        size_t pe_cnt = 0u;
        if (read_f32_stage_bin(req->load_stage_dir, "prompt_embeds.bin", &prompt_embeds, &pe_cnt) == Q4_IMG_OK &&
            pe_cnt > 0u && (pe_cnt % 7680u) == 0u) {
            n_txt = (uint32_t)(pe_cnt / 7680u);
        } else {
            free(prompt_embeds); prompt_embeds = NULL;
        }
    }

    if (!prompt_embeds) {
        if (!q4_img_qwen3_te_file_valid(eng->te)) {
            eng_set_err(eng, "FLUX.2-klein-4B requires valid --te qwen3_4b_te27_q8.q4img or --load-stage-bin");
            return Q4_IMG_ERR_ARG;
        }
        int32_t  token_ids[Q4_IMG_QWEN3_MAX_SEQ_LEN];
        uint32_t n_valid = 0u;
        if (req->token_ids_csv && req->token_ids_csv[0]) {
            n_valid = parse_token_ids_csv(req->token_ids_csv, token_ids, Q4_IMG_QWEN3_MAX_SEQ_LEN);
            if (n_valid == 0u) {
                eng_set_err(eng, "Stage 1 Qwen3 TE --token-ids produced 0 tokens");
                return Q4_IMG_ERR_ARG;
            }
            for (uint32_t i = n_valid; i < Q4_IMG_QWEN3_MAX_SEQ_LEN; i++) {
                token_ids[i] = Q4_IMG_QWEN3_PAD_TOKEN_ID;
            }
        } else {
            const char *tok_path = (req->tokenizer_json_path && req->tokenizer_json_path[0])
                                 ? req->tokenizer_json_path : NULL;
            char probed_tok[640];
            if (!tok_path && probe_sibling_flux2_tokenizer(eng->te->path, probed_tok, sizeof(probed_tok))) {
                tok_path = probed_tok;
            }
            if (!tok_path && probe_sibling_flux2_tokenizer(eng->dit->path, probed_tok, sizeof(probed_tok))) {
                tok_path = probed_tok;
            }
            if (!tok_path || !tok_path[0]) {
                eng_set_err(eng, "Stage 1 Qwen3 TE requires flux2_qwen3_tokenizer.json (--tokenizer or sibling file)");
                return Q4_IMG_ERR_ARG;
            }
            const char *pstr = (req->prompt && req->prompt[0]) ? req->prompt : "A sunlit stone courtyard";
            rc = q4_img_qwen3_bpe_encode_padded(tok_path, pstr, token_ids, &n_valid);
            if (rc != Q4_IMG_OK || n_valid == 0u) {
                eng_set_err(eng, "Stage 1 Qwen3 TE prompt tokenization failed");
                return (rc != Q4_IMG_OK) ? rc : Q4_IMG_ERR_ARG;
            }
        }
        n_txt = Q4_IMG_QWEN3_MAX_SEQ_LEN;
        uint8_t te_key[32];
        q4_img_te_cache_compute_key(dh->arch_id, eng->te->hdr.payload_sha256, eng->te->file_size,
                                    token_ids, n_txt, n_valid, NULL, 0u, 0u, te_key);
        const bool te_cache_hit = te_prompt_cache_lookup(&eng->te_cache, dh->arch_id, te_key,
                                                         &prompt_embeds, &n_txt,
                                                         NULL, NULL, NULL);
        if (!te_cache_hit) {
            rc = q4_img_qwen3_te_encode_ex(eng->te, eng->rpc, token_ids, n_txt, n_valid,
                                           &prompt_embeds, &total_pcycles, &te_tm);
        }
        if (rc != Q4_IMG_OK) {
            const double s1_ms = (double)(q4_img_now_ns() - t_s1_0) * 1e-6;
            if (rc == Q4_IMG_ERR_PREEMPTED &&
                atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
                eng_clear_cancel_preempt_latch(eng);
                if (out_stats) {
                    out_stats->stage1_te_ms = s1_ms;
                    out_stats->total_ms     = (double)(q4_img_now_ns() - t_total0) * 1e-6;
                    out_stats->used_dsp     = eng->caps.dsp_active;
                    out_stats->cancelled    = true;
                }
                eng_set_err(eng, "cancelled during Stage 1 Qwen3-4B TE");
                return Q4_IMG_ERR_CANCELLED;
            }
            if (rc == Q4_IMG_ERR_PREEMPTED) {
                uint32_t yc = 0u; double yms = 0.0;
                eng_maybe_yield_on_preempt(eng, req, &yc, &yms);
                if (out_stats) {
                    out_stats->stage1_te_ms     = s1_ms;
                    out_stats->total_ms         = (double)(q4_img_now_ns() - t_total0) * 1e-6;
                    out_stats->used_dsp         = eng->caps.dsp_active;
                    out_stats->preempted        = true;
                    out_stats->vtcm_yield_count = yc;
                    out_stats->vtcm_yield_ms    = yms;
                }
                eng_set_err(eng, "preempted during Stage 1 Qwen3-4B TE");
                return Q4_IMG_ERR_PREEMPTED;
            }
            eng_set_err(eng, "Stage 1 Qwen3-4B 27L TE forward failed");
            return rc;
        }
        if (!te_cache_hit && prompt_embeds) {
            te_prompt_cache_store(&eng->te_cache, dh->arch_id, te_key, false,
                                  prompt_embeds, (size_t)n_txt * 7680u, n_txt,
                                  NULL, 0u, 0u);
        }
    }

    if (req->dump_stage_dir && req->dump_stage_dir[0]) {
        (void)write_f32_stage_bin(req->dump_stage_dir, "prompt_embeds.bin",
                                  prompt_embeds, (size_t)n_txt * 7680u);
    }
    q4_img_fastrpc_release_scratch(eng->rpc);
    purge_host_allocator();
    const double stage1_ms = (double)(q4_img_now_ns() - t_s1_0) * 1e-6;

    if (atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
        eng_clear_cancel_preempt_latch(eng);
        free(prompt_embeds);
        if (out_stats) {
            out_stats->stage1_te_ms = stage1_ms;
            out_stats->total_ms     = (double)(q4_img_now_ns() - t_total0) * 1e-6;
            out_stats->cancelled    = true;
        }
        eng_set_err(eng, "cancelled after Stage 1 Qwen3-4B TE");
        return Q4_IMG_ERR_CANCELLED;
    }
    if (eng_is_preempt_requested(eng)) {
        uint32_t yc = 0u; double yms = 0.0;
        eng_maybe_yield_on_preempt(eng, req, &yc, &yms);
        free(prompt_embeds);
        if (out_stats) {
            out_stats->stage1_te_ms     = stage1_ms;
            out_stats->total_ms         = (double)(q4_img_now_ns() - t_total0) * 1e-6;
            out_stats->used_dsp         = eng->caps.dsp_active;
            out_stats->preempted        = true;
            out_stats->vtcm_yield_count = yc;
            out_stats->vtcm_yield_ms    = yms;
        }
        eng_set_err(eng, "preempted after Stage 1 Qwen3-4B TE");
        return Q4_IMG_ERR_PREEMPTED;
    }

    /* =====================================================================
     * STAGE 2: FLUX.2-klein-4B 25-Block DiT (4-Step Empirical Mu, FBCache OFF)
     * ===================================================================== */
    if (q4_img_is_low_ram_device()) {
        te_prompt_cache_clear(&eng->te_cache);
        q4_img_vae_ocl_cache_trim_weights(eng->vae_ocl_cache);
    }
    const uint64_t t_s2_0 = q4_img_now_ns();
    q4_img_sched_cfg_t scfg;
    q4_img_sched_cfg_for_arch(dh->arch_id, steps, n_img_tok, dh->flow_base_shift, dh->default_cfg, &scfg);
    q4_img_sched_state_t sched;
    rc = q4_img_sched_init(&sched, &scfg);
    if (rc != Q4_IMG_OK) {
        free(prompt_embeds);
        eng_set_err(eng, "FLUX.2 FlowMatchEuler scheduler init failed");
        return rc;
    }

    float   *latents_chw = (float   *)malloc(n_lat_el * sizeof(float));
    float   *v_pred_chw  = (float   *)malloc(n_lat_el * sizeof(float));
    float   *x0_hat_chw  = (float   *)malloc(n_lat_el * sizeof(float));
    float   *x0_hwc      = req->progress_cb ? (float *)malloc(n_lat_el * sizeof(float)) : NULL;
    uint8_t *prev_rgb    = req->progress_cb ? (uint8_t *)malloc((size_t)(w_lat * 2u) * (size_t)(h_lat * 2u) * 3u) : NULL;
    if (!latents_chw || !v_pred_chw || !x0_hat_chw || (req->progress_cb && (!x0_hwc || !prev_rgb))) {
        free(latents_chw); free(v_pred_chw); free(x0_hat_chw); free(x0_hwc); free(prev_rgb);
        free(prompt_embeds);
        eng_set_err(eng, "Stage 2 FLUX.2 DiT buffer allocation failed");
        return Q4_IMG_ERR_OOM;
    }

    bool loaded_init_lat = false;
    if (req->load_stage_dir && req->load_stage_dir[0]) {
        float *li = NULL;
        size_t li_cnt = 0u;
        if (read_f32_stage_bin(req->load_stage_dir, "latents_init.bin", &li, &li_cnt) == Q4_IMG_OK) {
            if (li_cnt == n_lat_el) {
                memcpy(latents_chw, li, n_lat_el * sizeof(float));
                loaded_init_lat = true;
            }
            free(li);
        }
    }
    if (!loaded_init_lat) {
        init_gaussian_latents(latents_chw, n_lat_el, (uint64_t)req->seed);
    }

    q4_img_flux2_dit_t *fdit = NULL;
    rc = q4_img_flux2_dit_create(eng->dit, eng->rpc, &fdit);
    if (rc == Q4_IMG_OK) {
        q4_img_flux2_dit_set_cache_budget_mb(fdit, req->dit_cache_mb);
        rc = q4_img_flux2_dit_prepare_caption(fdit, prompt_embeds, n_txt, &total_pcycles);
    }
    free(prompt_embeds);
    prompt_embeds = NULL;

    /* Precompute (or import cached 816 KiB) per-step modulations once across all steps! */
    if (rc == Q4_IMG_OK && sched.cfg.num_steps > 0u && sched.cfg.num_steps <= 64u) {
        bool hit = (eng->f2_mod_cache.buf != NULL &&
                    eng->f2_mod_cache.dit_file_size == eng->dit->file_size &&
                    eng->f2_mod_cache.n_steps == sched.cfg.num_steps &&
                    strcmp(eng->f2_mod_cache.dit_path, eng->dit->path) == 0);
        for (uint32_t s = 0u; hit && s < sched.cfg.num_steps; s++) {
            if (fabsf(eng->f2_mod_cache.sigmas[s] - sched.sigmas[s]) > 1e-6f) hit = false;
        }
        if (hit) {
            rc = q4_img_flux2_dit_import_pre_mods(fdit, sched.sigmas, sched.cfg.num_steps,
                                                  eng->f2_mod_cache.buf, eng->f2_mod_cache.n_floats);
        } else {
            rc = q4_img_flux2_dit_precompute_mods(fdit, sched.sigmas, sched.cfg.num_steps);
            if (rc == Q4_IMG_OK) {
                float *exp_buf = NULL;
                size_t exp_nf  = 0u;
                if (q4_img_flux2_dit_export_pre_mods(fdit, &exp_buf, &exp_nf) == Q4_IMG_OK && exp_buf) {
                    free(eng->f2_mod_cache.buf);
                    snprintf(eng->f2_mod_cache.dit_path, sizeof(eng->f2_mod_cache.dit_path),
                             "%s", eng->dit->path);
                    eng->f2_mod_cache.dit_file_size = eng->dit->file_size;
                    eng->f2_mod_cache.n_steps       = sched.cfg.num_steps;
                    for (uint32_t s = 0u; s < sched.cfg.num_steps; s++) {
                        eng->f2_mod_cache.sigmas[s] = sched.sigmas[s];
                    }
                    eng->f2_mod_cache.buf      = exp_buf;
                    eng->f2_mod_cache.n_floats = exp_nf;
                }
            }
        }
    }

    uint32_t steps_done       = 0u;
    uint32_t prev_emitted     = 0u;
    uint32_t vtcm_yield_count = 0u;
    double   vtcm_yield_ms    = 0.0;
    bool     cancelled        = false;
    bool     preempted        = false;

    if (rc == Q4_IMG_ERR_PREEMPTED) {
        if (atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
            cancelled = true;
        } else {
            eng_maybe_yield_on_preempt(eng, req, &vtcm_yield_count, &vtcm_yield_ms);
            preempted = true;
        }
    }

    const uint32_t total_active_steps = (sched.active_steps > 0u) ? sched.active_steps : sched.cfg.num_steps;
    for (uint32_t step = 0u; step < sched.cfg.num_steps && rc == Q4_IMG_OK; step++) {
        if (fabsf(sched.sigmas[step + 1u] - sched.sigmas[step]) < 1e-7f) {
            continue;
        }
        if (atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
            cancelled = true;
            break;
        }
        if (eng_is_preempt_requested(eng)) {
            eng_maybe_yield_on_preempt(eng, req, &vtcm_yield_count, &vtcm_yield_ms);
            preempted = true;
            rc = Q4_IMG_ERR_PREEMPTED;
            break;
        }
        rc = q4_img_flux2_dit_step_vpred(fdit, latents_chw, h_lat, w_lat,
                                         sched.sigmas[step], v_pred_chw, &total_pcycles);
        if (rc != Q4_IMG_OK) {
            if (rc == Q4_IMG_ERR_PREEMPTED) {
                if (atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
                    cancelled = true;
                } else {
                    eng_maybe_yield_on_preempt(eng, req, &vtcm_yield_count, &vtcm_yield_ms);
                    preempted = true;
                }
            }
            break;
        }

        if (step == 0u && req->dump_stage_dir && req->dump_stage_dir[0]) {
            (void)write_f32_stage_bin(req->dump_stage_dir, "vpred_step0.bin", v_pred_chw, n_lat_el);
        }

        rc = q4_img_sched_step(&sched, step, latents_chw, v_pred_chw, NULL, n_lat_el, x0_hat_chw);
        if (rc != Q4_IMG_OK) break;
        steps_done++;

        if (req->progress_cb) {
            const size_t sp = (size_t)n_img_tok;
            for (size_t pos = 0u; pos < sp; pos++) {
                float *dst = x0_hwc + pos * c_lat;
                for (uint32_t c = 0u; c < c_lat; c++) dst[c] = x0_hat_chw[(size_t)c * sp + pos];
            }
            uint32_t pw = 0u, ph = 0u;
            const uint8_t *pptr = NULL;
            if (q4_img_preview_x0_to_rgb(x0_hwc, w_lat, h_lat, c_lat,
                                         eng->dit->preview_proj, eng->dit->preview_proj_floats,
                                         prev_rgb, &pw, &ph) == Q4_IMG_OK) {
                pptr = prev_rgb;
                prev_emitted++;
            }
            if (!req->progress_cb(steps_done, total_active_steps, pptr, pw, ph, req->progress_user)) {
                atomic_store_explicit(&eng->cancel_flag, true, memory_order_release);
                cancelled = true;
                break;
            }
        }

        const float sigma_next = (step + 1u < sched.cfg.num_steps) ? sched.sigmas[step + 1u] : 0.0f;
        int brc = eng_handle_step_boundary(eng, req, steps_done, total_active_steps, sigma_next,
                                           latents_chw, n_lat_el, c_lat, h_lat, w_lat,
                                           &vtcm_yield_count, &vtcm_yield_ms);
        if (brc == Q4_IMG_ERR_CANCELLED) {
            cancelled = true;
            break;
        }
        if (brc == Q4_IMG_ERR_PREEMPTED) {
            preempted = true;
            rc = Q4_IMG_ERR_PREEMPTED;
            break;
        }
        if (brc != Q4_IMG_OK) {
            rc = brc;
            break;
        }
    }

    q4_img_stream_stats_t dit_st;
    q4_img_flux2_dit_get_stream_stats(fdit, &dit_st);
    q4_img_flux2_dit_get_timing(fdit, &dit_tm);
    q4_img_flux2_dit_destroy(fdit);
    free(v_pred_chw);
    free(x0_hat_chw);
    free(x0_hwc);
    free(prev_rgb);
    q4_img_fastrpc_release_scratch(eng->rpc);
    purge_host_allocator();
    const double stage2_ms = (double)(q4_img_now_ns() - t_s2_0) * 1e-6;

    if (cancelled) {
        eng_clear_cancel_preempt_latch(eng);
        free(latents_chw);
        if (out_stats) {
            out_stats->stage1_te_ms           = stage1_ms;
            out_stats->stage2_dit_ms          = stage2_ms;
            out_stats->total_ms               = (double)(q4_img_now_ns() - t_total0) * 1e-6;
            out_stats->steps_completed        = steps_done;
            out_stats->preview_frames_emitted = prev_emitted;
            out_stats->dsp_pcycles            = total_pcycles;
            out_stats->stream                 = dit_st;
            out_stats->used_dsp               = eng->caps.dsp_active;
            out_stats->cancelled              = true;
            out_stats->vtcm_yield_count       = vtcm_yield_count;
            out_stats->vtcm_yield_ms          = vtcm_yield_ms;
        }
        eng_set_err(eng, "image generation cancelled");
        return Q4_IMG_ERR_CANCELLED;
    }
    if (preempted || rc == Q4_IMG_ERR_PREEMPTED) {
        free(latents_chw);
        if (out_stats) {
            out_stats->stage1_te_ms           = stage1_ms;
            out_stats->stage2_dit_ms          = stage2_ms;
            out_stats->total_ms               = (double)(q4_img_now_ns() - t_total0) * 1e-6;
            out_stats->steps_completed        = steps_done;
            out_stats->preview_frames_emitted = prev_emitted;
            out_stats->dsp_pcycles            = total_pcycles;
            out_stats->stream                 = dit_st;
            out_stats->used_dsp               = eng->caps.dsp_active;
            out_stats->preempted              = true;
            out_stats->vtcm_yield_count       = vtcm_yield_count;
            out_stats->vtcm_yield_ms          = vtcm_yield_ms;
        }
        eng_set_err(eng, "image generation preempted");
        return Q4_IMG_ERR_PREEMPTED;
    }
    if (rc != Q4_IMG_OK) {
        free(latents_chw);
        eng_set_err(eng, "Stage 2 FLUX.2-klein-4B DiT denoising failed");
        return rc;
    }

    if (req->dump_stage_dir && req->dump_stage_dir[0]) {
        (void)write_f32_stage_bin(req->dump_stage_dir, "latents_x0.bin", latents_chw, n_lat_el);
    }

    /* =====================================================================
     * STAGE 3: AutoencoderKLFlux2 / FLUX.2-small-decoder -> PNG
     * ===================================================================== */
    const uint64_t t_s3_0 = q4_img_now_ns();
    const uint32_t dec_w = w_lat * 16u;
    const uint32_t dec_h = h_lat * 16u;
    const size_t   sp_out = (size_t)dec_w * (size_t)dec_h;
    uint8_t *final_rgb = (uint8_t *)malloc(sp_out * 3u);
    if (!final_rgb) {
        free(latents_chw);
        eng_set_err(eng, "Stage 3 FLUX.2 VAE RGB allocation failed");
        return Q4_IMG_ERR_OOM;
    }

    bool vae_used_gpu = false;
    if (q4_img_flux2_vae_file_valid(eng->vae)) {
        float *rgb_f32 = (float *)malloc(3u * sp_out * sizeof(float));
        if (!rgb_f32) {
            free(latents_chw); free(final_rgb);
            eng_set_err(eng, "Stage 3 FLUX.2 VAE FP32 RGB allocation failed");
            return Q4_IMG_ERR_OOM;
        }
        rc = Q4_IMG_ERR_DSP;
        if (!req->disable_gpu_vae) {
            rc = q4_img_flux2_vae_decode_ocl_cached(eng->vae_ocl_cache, eng->vae, latents_chw,
                                                    h_lat, w_lat, true, true, rgb_f32, &vae_tm);
            if (rc == Q4_IMG_OK) vae_used_gpu = true;
        }
        if (rc != Q4_IMG_OK) {
            rc = q4_img_flux2_vae_decode_rgb_f32_ex(eng->vae, eng->rpc, latents_chw,
                                                    h_lat, w_lat, true, true, rgb_f32, &vae_tm);
        }
        free(latents_chw);
        latents_chw = NULL;
        if (rc == Q4_IMG_OK) {
            if (req->dump_stage_dir && req->dump_stage_dir[0]) {
                (void)write_f32_stage_bin(req->dump_stage_dir, "vae_rgb_f32.bin",
                                          rgb_f32, 3u * sp_out);
            }
            for (size_t p = 0u; p < sp_out; p++) {
                final_rgb[p * 3u + 0u] = f32_to_u8_px(rgb_f32[0u * sp_out + p]);
                final_rgb[p * 3u + 1u] = f32_to_u8_px(rgb_f32[1u * sp_out + p]);
                final_rgb[p * 3u + 2u] = f32_to_u8_px(rgb_f32[2u * sp_out + p]);
            }
        }
        free(rgb_f32);
    } else {
        float *lat_hwc = (float *)malloc(n_lat_el * sizeof(float));
        if (!lat_hwc) { free(latents_chw); free(final_rgb); return Q4_IMG_ERR_OOM; }
        for (size_t pos = 0u; pos < (size_t)n_img_tok; pos++) {
            float *dst = lat_hwc + pos * c_lat;
            for (uint32_t c = 0u; c < c_lat; c++) dst[c] = latents_chw[(size_t)c * n_img_tok + pos];
        }
        free(latents_chw);
        latents_chw = NULL;
        rc = q4_img_vae_decode_image_ex(eng->vae, eng->rpc, lat_hwc,
                                        w_lat, h_lat, c_lat, dec_w, dec_h, final_rgb);
        free(lat_hwc);
    }

    if (rc == Q4_IMG_OK) {
        const char *lbl = (req->model_label && req->model_label[0])
                        ? req->model_label
                        : (dh->quant_profile[0] ? dh->quant_profile : "FLUX.2-klein-4B");
        rc = q4_img_write_png_rgb(req->out_png_path, final_rgb, dec_w, dec_h, lbl);
    }
    free(final_rgb);
    q4_img_fastrpc_release_scratch(eng->rpc);
    purge_host_allocator();
    const double stage3_ms = (double)(q4_img_now_ns() - t_s3_0) * 1e-6;

    if (out_stats) {
        out_stats->stage1_te_ms           = stage1_ms;
        out_stats->stage2_dit_ms          = stage2_ms;
        out_stats->stage3_vae_ms          = stage3_ms;
        out_stats->total_ms               = (double)(q4_img_now_ns() - t_total0) * 1e-6;
        out_stats->steps_completed        = steps_done;
        out_stats->preview_frames_emitted = prev_emitted;
        out_stats->dsp_pcycles            = total_pcycles;
        out_stats->stream                 = dit_st;
        out_stats->used_dsp               = eng->caps.dsp_active;
        out_stats->cancelled              = false;
        out_stats->te_io_ms               = te_tm.io_ms;
        out_stats->te_compute_ms          = te_tm.compute_ms;
        out_stats->dit_io_ms              = dit_tm.io_ms;
        out_stats->dit_dsp_ms             = dit_tm.dsp_ms;
        out_stats->dit_glue_ms            = dit_tm.glue_ms;
        out_stats->dit_cached_blocks      = dit_tm.cached_blocks;
        out_stats->fbcache_hits           = 0u;
        out_stats->vae_im2col_ms          = vae_tm.im2col_ms;
        out_stats->vae_gemm_ms            = vae_tm.gemm_ms;
        out_stats->vae_other_ms           = vae_tm.other_ms;
        out_stats->vae_used_gpu           = vae_used_gpu;
        out_stats->preempted              = (rc == Q4_IMG_ERR_PREEMPTED);
        out_stats->vtcm_yield_count       = vtcm_yield_count;
        out_stats->vtcm_yield_ms          = vtcm_yield_ms;
        out_stats->output_is_rgba         = false;
        out_stats->sched_active_steps     = sched.active_steps;
    }
    if (rc == Q4_IMG_ERR_PREEMPTED &&
        atomic_load_explicit(&eng->cancel_flag, memory_order_acquire)) {
        eng_clear_cancel_preempt_latch(eng);
        if (out_stats) { out_stats->preempted = false; out_stats->cancelled = true; }
        eng_set_err(eng, "cancelled during Stage 3 FLUX.2 VAE");
        return Q4_IMG_ERR_CANCELLED;
    }
    if (rc != Q4_IMG_OK) {
        eng_set_err(eng, (rc == Q4_IMG_ERR_PREEMPTED)
                         ? "preempted during Stage 3 FLUX.2 VAE"
                         : "Stage 3 FLUX.2 VAE decode or PNG write failed");
    }
    return rc;
}

int q4_img_engine_generate(q4_img_engine_t *eng,
                           const q4_img_gen_req_t *req,
                           q4_img_gen_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!eng || !eng->dit || !req || !req->out_png_path || !req->out_png_path[0]) {
        if (eng) eng_set_err(eng, "q4_img_engine_generate: invalid arguments");
        return Q4_IMG_ERR_ARG;
    }

    if (q4_img_engine_is_yielded(eng)) {
        eng_set_err(eng, "compute rejected while VTCM is yielded (call resume_vtcm first)");
        return Q4_IMG_ERR_YIELDED;
    }

    const uint64_t t_total0 = q4_img_now_ns();
    eng_clear_cancel_preempt_latch(eng);
    atomic_store_explicit(&eng->cancel_flag, false, memory_order_release);
    eng_set_err(eng, "");

    if (eng_is_preempt_requested(eng)) {
        uint32_t yc = 0u;
        double   yms = 0.0;
        eng_maybe_yield_on_preempt(eng, req, &yc, &yms);
        if (out_stats) {
            out_stats->total_ms         = (double)(q4_img_now_ns() - t_total0) * 1e-6;
            out_stats->used_dsp         = eng->caps.dsp_active;
            out_stats->preempted        = true;
            out_stats->vtcm_yield_count = yc;
            out_stats->vtcm_yield_ms    = yms;
        }
        eng_set_err(eng, "image generation preempted before start");
        return Q4_IMG_ERR_PREEMPTED;
    }

    uint32_t width  = (req->width  >= 64u && req->width  <= 2048u) ? req->width  : 512u;
    uint32_t height = (req->height >= 64u && req->height <= 2048u) ? req->height : 512u;
    width  = (width  + 15u) & ~15u;
    height = (height + 15u) & ~15u;

    const q4_img_header_t *dh = &eng->dit->hdr;
    uint32_t steps = (req->steps > 0u) ? req->steps : (dh->default_steps ? dh->default_steps : 8u);
    if (steps > 64u) steps = 64u;

    /* Real 3-stage Ming-Image-0.2-Design & FLUX.2-klein-4B neural execution (ZERO stand-in!) */
    if (q4_img_ming_dit_file_valid(eng->dit)) {
        return run_ming_image_02_generate(eng, req, width, height, steps, t_total0, out_stats);
    }
    if (q4_img_flux2_dit_file_valid(eng->dit)) {
        return run_flux2_klein_4b_generate(eng, req, width, height, steps, t_total0, out_stats);
    }

    /* Fail closed (#100): never emit silent synthetic stand-in gradients */
    eng_set_err(eng,
                "unsupported or incomplete .q4img DiT container: requires valid "
                "Ming-Image-0.2-Design or FLUX.2-klein-4B neural weights");
    return Q4_IMG_ERR_FORMAT;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
