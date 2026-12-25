/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_v8_orchestrator.c - Harmony V8 Live Server Intelligence & Fast-Path Orchestrator
 *
 * Unifies:
 *   - Stage A (#188): Fail-closed < 1 ms bilingual deterministic Tier-0 Reflex solver
 *   - Stage B (#190): 3.1 us EN + Arabic fail-upward `reasoning_effort` router
 *   - Stage C (#183): Thread-safe Spec-Turbo Radix Prefix + PLD+ hooks & telemetry
 *
 * Locking & concurrency discipline (TSan-clean):
 *   - `cfg_rwlock` is a tiny leaf rwlock guarding config snapshots/updates ONLY
 *     (never held while running Stage A/B or acquiring `spec_mu`).
 *   - `spec_mu` is a leaf mutex guarding `spec_turbo` radix/PLD operations ONLY
 *     (never nested with `cfg_rwlock`).
 *   - All telemetry counters are lock-free `_Atomic uint64_t` (relaxed/acq_rel).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute push(__attribute__((target("no-dotprod,no-i8mm,no-fullfp16"))), apply_to = function)
#elif defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC target("arch=armv8-a")
#endif

#include "q4_v8_orchestrator.h"
#include "../src_reflex/q4_reflex.h"

#include <ctype.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* =========================================================================
 * 0. Embedded Zero-Collision Reuse of Merged #188 Tier-0 Reflex Fast-Path
 *
 * Reuses `src_reflex/q4_reflex_fastpath.c` verbatim under a private `q4_v8_rf_*`
 * symbol namespace so:
 *   1. 100.000% identical logic to #188 with zero code duplication or drift.
 *   2. Zero undefined symbols when `src/` builds without `src_reflex/`
 *      (`q4-npu`, `libharmony_engine.so`, `test_host_unit`, ASan host suite).
 *   3. Zero duplicate-symbol link collisions when `src/` and `src_reflex/` are
 *      linked together (e.g. `tests/fuzz/fuzz_containers_and_http.c`).
 * ========================================================================= */

static uint64_t q4_v8_rf_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static const char *q4_v8_rf_route_name(q4_rf_route_t route) {
    switch (route) {
        case Q4_RF_ROUTE_TIER0: return "tier0";
        case Q4_RF_ROUTE_TIER1: return "tier1";
        case Q4_RF_ROUTE_MCP:   return "mcp";
        case Q4_RF_ROUTE_MEDIA: return "media";
        default:                return "tier1";
    }
}

static const char *q4_v8_rf_handle_name(q4_rf_handle_t handle) {
    switch (handle) {
        case Q4_RF_HANDLE_PC:   return "@pc";
        case Q4_RF_HANDLE_ME:   return "@me";
        case Q4_RF_HANDLE_NONE:
        default:                return "none";
    }
}

q4_rf_fp_status_t q4_v8_rf_fastpath_eval(const char *utf8_query,
                                         size_t query_len,
                                         q4_rf_fastpath_result_t *out_res);
q4_rf_fp_status_t q4_v8_rf_fastpath_eval_cstr(const char *utf8_query,
                                              q4_rf_fastpath_result_t *out_res);
bool q4_v8_rf_cal_greg_is_valid(int32_t y, int32_t m, int32_t d);
bool q4_v8_rf_cal_hijri_is_valid(int32_t y, int32_t m, int32_t d);
bool q4_v8_rf_cal_greg_to_hijri_tabular(int32_t gy, int32_t gm, int32_t gd,
                                        int32_t *out_hy, int32_t *out_hm, int32_t *out_hd);
bool q4_v8_rf_cal_hijri_tabular_to_greg(int32_t hy, int32_t hm, int32_t hd,
                                        int32_t *out_gy, int32_t *out_gm, int32_t *out_gd);
int  q4_v8_rf_cal_greg_weekday(int32_t gy, int32_t gm, int32_t gd);

#undef _GNU_SOURCE
#define q4_reflex_now_ns                q4_v8_rf_now_ns
#define q4_reflex_route_name            q4_v8_rf_route_name
#define q4_reflex_handle_name           q4_v8_rf_handle_name
#define q4_reflex_fastpath_eval         q4_v8_rf_fastpath_eval
#define q4_reflex_fastpath_eval_cstr    q4_v8_rf_fastpath_eval_cstr
#define q4_rf_cal_greg_is_valid         q4_v8_rf_cal_greg_is_valid
#define q4_rf_cal_hijri_is_valid        q4_v8_rf_cal_hijri_is_valid
#define q4_rf_cal_greg_to_hijri_tabular q4_v8_rf_cal_greg_to_hijri_tabular
#define q4_rf_cal_hijri_tabular_to_greg q4_v8_rf_cal_hijri_tabular_to_greg
#define q4_rf_cal_greg_weekday          q4_v8_rf_cal_greg_weekday

#include "../src_reflex/q4_reflex_fastpath.c"

#undef q4_reflex_now_ns
#undef q4_reflex_route_name
#undef q4_reflex_handle_name
#undef q4_reflex_fastpath_eval
#undef q4_reflex_fastpath_eval_cstr
#undef q4_rf_cal_greg_is_valid
#undef q4_rf_cal_hijri_is_valid
#undef q4_rf_cal_greg_to_hijri_tabular
#undef q4_rf_cal_hijri_tabular_to_greg
#undef q4_rf_cal_greg_weekday

/* =========================================================================
 * 1. Internal Helpers & Orchestrator Struct
 * ========================================================================= */

struct q4_v8_orchestrator {
    pthread_rwlock_t cfg_rwlock;
    q4_v8_orch_cfg_t cfg;

    /* Immutable backing flags captured once in create() (0 lock nesting with spec_mu) */
    bool             has_radix_backing;
    bool             has_pld_backing;

    pthread_mutex_t  spec_mu;
    q4_spec_turbo_t *spec_turbo;

    /* Stage A lock-free telemetry */
    _Atomic uint64_t reflex_solved;
    _Atomic uint64_t reflex_bypassed;
    _Atomic uint64_t reflex_tool_hints;
    _Atomic uint64_t reflex_kind_counts[4];
    _Atomic uint64_t reflex_total_ns;
    _Atomic uint64_t reflex_max_ns;

    /* Stage B lock-free telemetry */
    _Atomic uint64_t effort_auto_routed;
    _Atomic uint64_t effort_explicit_overrides;
    _Atomic uint64_t effort_tier_counts[4];
    _Atomic uint64_t effort_failed_upward;
    _Atomic uint64_t effort_arabic_queries;
    _Atomic uint64_t effort_bilingual_queries;
    _Atomic uint64_t effort_total_ns;
    _Atomic uint64_t effort_max_ns;
    _Atomic uint64_t effort_est_think_routed;
    _Atomic uint64_t effort_est_think_always_high;

    /* Stage C lock-free telemetry */
    _Atomic uint64_t radix_lookups;
    _Atomic uint64_t radix_prefix_hits;
    _Atomic uint64_t radix_tokens_saved;
    _Atomic uint64_t radix_inserts;
    _Atomic uint64_t pld_ingested_tokens;
    _Atomic uint64_t pld_draft_calls;
    _Atomic uint64_t pld_draft_hits;
    _Atomic uint64_t pld_draft_tokens;
};

static void v8_atomic_max_u64(_Atomic uint64_t *dst, uint64_t val) {
    uint64_t cur = atomic_load_explicit(dst, memory_order_relaxed);
    while (val > cur &&
           !atomic_compare_exchange_weak_explicit(dst, &cur, val,
                                                  memory_order_relaxed,
                                                  memory_order_relaxed)) {
    }
}

static bool v8_parse_env_bool(const char *val, bool *out) {
    if (!val || !val[0] || !out) return false;
    if (strcmp(val, "1") == 0 || strcasecmp(val, "true") == 0 ||
        strcasecmp(val, "on") == 0 || strcasecmp(val, "yes") == 0) {
        *out = true;
        return true;
    }
    if (strcmp(val, "0") == 0 || strcasecmp(val, "false") == 0 ||
        strcasecmp(val, "off") == 0 || strcasecmp(val, "no") == 0) {
        *out = false;
        return true;
    }
    return false;
}

static q4_effort_tier_t v8_sanitize_tier(q4_effort_tier_t t) {
    switch (t) {
        case Q4_EFFORT_OFF:
        case Q4_EFFORT_LOW:
        case Q4_EFFORT_HIGH:
        case Q4_EFFORT_XHIGH:
            return t;
        default:
            /* Fail-upward invariant: invalid enum -> HIGH (NEVER "medium") */
            return Q4_EFFORT_HIGH;
    }
}

/* Bounded fixed-buffer writer for zero-leak RFC 8259 + RFC 3629 JSON/SSE formatting */
typedef struct v8_buf {
    char  *ptr;
    size_t len;
    size_t cap;
    bool   overflow;
} v8_buf_t;

static void v8_buf_init(v8_buf_t *b, char *out, size_t cap) {
    b->ptr      = out;
    b->len      = 0u;
    b->cap      = cap;
    b->overflow = (out == NULL || cap == 0u);
    if (!b->overflow) b->ptr[0] = '\0';
}

static void v8_buf_append(v8_buf_t *b, const char *s, size_t n) {
    if (b->overflow || n == 0u) return;
    if (n >= b->cap - b->len) {
        b->overflow = true;
        return;
    }
    memcpy(b->ptr + b->len, s, n);
    b->len += n;
    b->ptr[b->len] = '\0';
}

static void v8_buf_puts(v8_buf_t *b, const char *s) {
    if (s) v8_buf_append(b, s, strlen(s));
}

static void v8_buf_json_utf8_str(v8_buf_t *b, const char *s, size_t n) {
    const uint8_t *u = (const uint8_t *)(s ? s : "");
    v8_buf_append(b, "\"", 1u);
    size_t i = 0u;
    while (i < n && !b->overflow) {
        const uint8_t c = u[i];
        if (c < 0x80u) {
            switch (c) {
                case '"':  v8_buf_append(b, "\\\"", 2u); break;
                case '\\': v8_buf_append(b, "\\\\", 2u); break;
                case '\b': v8_buf_append(b, "\\b", 2u);  break;
                case '\f': v8_buf_append(b, "\\f", 2u);  break;
                case '\n': v8_buf_append(b, "\\n", 2u);  break;
                case '\r': v8_buf_append(b, "\\r", 2u);  break;
                case '\t': v8_buf_append(b, "\\t", 2u);  break;
                default:
                    if (c < 0x20u) {
                        char esc[8];
                        int en = snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
                        if (en == 6) v8_buf_append(b, esc, 6u);
                    } else {
                        v8_buf_append(b, (const char *)&c, 1u);
                    }
                    break;
            }
            i += 1u;
        } else if (c >= 0xC2u && c <= 0xDFu) {
            if (i + 1u < n && (u[i + 1u] & 0xC0u) == 0x80u) {
                v8_buf_append(b, (const char *)(u + i), 2u);
                i += 2u;
            } else {
                v8_buf_append(b, "\\ufffd", 6u);
                i += 1u;
            }
        } else if (c >= 0xE0u && c <= 0xEFu) {
            if (i + 2u < n &&
                (u[i + 1u] & 0xC0u) == 0x80u && (u[i + 2u] & 0xC0u) == 0x80u &&
                !(c == 0xE0u && u[i + 1u] < 0xA0u) &&
                !(c == 0xEDu && u[i + 1u] >= 0xA0u)) {
                v8_buf_append(b, (const char *)(u + i), 3u);
                i += 3u;
            } else {
                v8_buf_append(b, "\\ufffd", 6u);
                i += 1u;
            }
        } else if (c >= 0xF0u && c <= 0xF4u) {
            if (i + 3u < n &&
                (u[i + 1u] & 0xC0u) == 0x80u && (u[i + 2u] & 0xC0u) == 0x80u &&
                (u[i + 3u] & 0xC0u) == 0x80u &&
                !(c == 0xF0u && u[i + 1u] < 0x90u) &&
                !(c == 0xF4u && u[i + 1u] >= 0x90u)) {
                v8_buf_append(b, (const char *)(u + i), 4u);
                i += 4u;
            } else {
                v8_buf_append(b, "\\ufffd", 6u);
                i += 1u;
            }
        } else {
            v8_buf_append(b, "\\ufffd", 6u);
            i += 1u;
        }
    }
    v8_buf_append(b, "\"", 1u);
}

/* =========================================================================
 * 2. Lifecycle & Configuration
 * ========================================================================= */

void q4_v8_orch_cfg_default(q4_v8_orch_cfg_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enable_reflex_fastpath  = false; /* Strict opt-in by default */
    cfg->enable_auto_effort      = false; /* Always honored on "reasoning_effort":"auto" */
    cfg->enable_radix_prefix     = true;
    cfg->enable_pld_turbo        = true;
    cfg->radix_max_nodes         = Q4_V8_DEFAULT_RADIX_NODES;
    cfg->radix_max_cached_tokens = Q4_V8_DEFAULT_RADIX_TOKS;
    cfg->pld_ring_cap            = Q4_V8_DEFAULT_PLD_RING_CAP;
    q4_effort_router_cfg_default(&cfg->effort_cfg);
}

void q4_v8_orch_cfg_apply_env(q4_v8_orch_cfg_t *cfg) {
    if (!cfg) return;
    bool v = false;
    const char *env_rf = getenv("HARMONY_V8_REFLEX_FASTPATH");
    if (v8_parse_env_bool(env_rf, &v)) {
        cfg->enable_reflex_fastpath = v;
    }
    const char *env_ae = getenv("HARMONY_V8_AUTO_EFFORT");
    if (v8_parse_env_bool(env_ae, &v)) {
        cfg->enable_auto_effort = v;
    }
}

static void v8_sanitize_cfg(q4_v8_orch_cfg_t *cfg) {
    if (cfg->radix_max_nodes == 0u) cfg->radix_max_nodes = Q4_V8_DEFAULT_RADIX_NODES;
    if (cfg->radix_max_cached_tokens == 0u) cfg->radix_max_cached_tokens = Q4_V8_DEFAULT_RADIX_TOKS;
    if (cfg->pld_ring_cap < 1024u) cfg->pld_ring_cap = Q4_V8_DEFAULT_PLD_RING_CAP;
    if (cfg->pld_ring_cap > Q4_SPEC_TURBO_PLD_DEFAULT_RING_CAP) {
        cfg->pld_ring_cap = Q4_SPEC_TURBO_PLD_DEFAULT_RING_CAP;
    }
    cfg->effort_cfg.min_tier       = v8_sanitize_tier(cfg->effort_cfg.min_tier);
    cfg->effort_cfg.max_tier       = v8_sanitize_tier(cfg->effort_cfg.max_tier);
    cfg->effort_cfg.ambiguity_tier = v8_sanitize_tier(cfg->effort_cfg.ambiguity_tier);
    if (cfg->effort_cfg.strict_fail_upward && cfg->effort_cfg.ambiguity_tier < Q4_EFFORT_HIGH) {
        cfg->effort_cfg.ambiguity_tier = Q4_EFFORT_HIGH;
    }
    if (cfg->effort_cfg.min_tier > cfg->effort_cfg.max_tier) {
        cfg->effort_cfg.min_tier = cfg->effort_cfg.max_tier;
    }
}

q4_v8_orchestrator_t *q4_v8_orchestrator_create(const q4_v8_orch_cfg_t *cfg) {
    q4_v8_orchestrator_t *orch = (q4_v8_orchestrator_t *)calloc(1u, sizeof(*orch));
    if (!orch) return NULL;

    if (cfg) {
        orch->cfg = *cfg;
    } else {
        q4_v8_orch_cfg_default(&orch->cfg);
    }
    v8_sanitize_cfg(&orch->cfg);

    if (pthread_rwlock_init(&orch->cfg_rwlock, NULL) != 0) {
        free(orch);
        return NULL;
    }
    if (pthread_mutex_init(&orch->spec_mu, NULL) != 0) {
        pthread_rwlock_destroy(&orch->cfg_rwlock);
        free(orch);
        return NULL;
    }

    atomic_init(&orch->reflex_solved, 0ULL);
    atomic_init(&orch->reflex_bypassed, 0ULL);
    atomic_init(&orch->reflex_tool_hints, 0ULL);
    for (int i = 0; i < 4; i++) {
        atomic_init(&orch->reflex_kind_counts[i], 0ULL);
        atomic_init(&orch->effort_tier_counts[i], 0ULL);
    }
    atomic_init(&orch->reflex_total_ns, 0ULL);
    atomic_init(&orch->reflex_max_ns, 0ULL);
    atomic_init(&orch->effort_auto_routed, 0ULL);
    atomic_init(&orch->effort_explicit_overrides, 0ULL);
    atomic_init(&orch->effort_failed_upward, 0ULL);
    atomic_init(&orch->effort_arabic_queries, 0ULL);
    atomic_init(&orch->effort_bilingual_queries, 0ULL);
    atomic_init(&orch->effort_total_ns, 0ULL);
    atomic_init(&orch->effort_max_ns, 0ULL);
    atomic_init(&orch->effort_est_think_routed, 0ULL);
    atomic_init(&orch->effort_est_think_always_high, 0ULL);
    atomic_init(&orch->radix_lookups, 0ULL);
    atomic_init(&orch->radix_prefix_hits, 0ULL);
    atomic_init(&orch->radix_tokens_saved, 0ULL);
    atomic_init(&orch->radix_inserts, 0ULL);
    atomic_init(&orch->pld_ingested_tokens, 0ULL);
    atomic_init(&orch->pld_draft_calls, 0ULL);
    atomic_init(&orch->pld_draft_hits, 0ULL);
    atomic_init(&orch->pld_draft_tokens, 0ULL);

    if (orch->cfg.enable_radix_prefix || orch->cfg.enable_pld_turbo) {
        q4_spec_turbo_cfg_t scfg;
        q4_spec_turbo_cfg_default(&scfg);
        scfg.enable_grammar          = false; /* Server tracks radix + PLD+ here */
        scfg.enable_pld              = orch->cfg.enable_pld_turbo;
        scfg.enable_radix            = orch->cfg.enable_radix_prefix;
        scfg.pld.ring_cap            = orch->cfg.pld_ring_cap;
        scfg.radix.max_nodes         = orch->cfg.radix_max_nodes;
        scfg.radix.max_cached_tokens = orch->cfg.radix_max_cached_tokens;
        orch->spec_turbo = q4_spec_turbo_create(&scfg);
        if (!orch->spec_turbo) {
            pthread_mutex_destroy(&orch->spec_mu);
            pthread_rwlock_destroy(&orch->cfg_rwlock);
            free(orch);
            return NULL;
        }
        orch->has_radix_backing = (q4_spec_turbo_get_radix(orch->spec_turbo) != NULL);
        orch->has_pld_backing   = (q4_spec_turbo_get_pld(orch->spec_turbo) != NULL);
    }
    orch->cfg.enable_radix_prefix = orch->cfg.enable_radix_prefix && orch->has_radix_backing;
    orch->cfg.enable_pld_turbo    = orch->cfg.enable_pld_turbo && orch->has_pld_backing;

    return orch;
}

void q4_v8_orchestrator_destroy(q4_v8_orchestrator_t *orch) {
    if (!orch) return;
    if (orch->spec_turbo) {
        q4_spec_turbo_destroy(orch->spec_turbo);
        orch->spec_turbo = NULL;
    }
    pthread_mutex_destroy(&orch->spec_mu);
    pthread_rwlock_destroy(&orch->cfg_rwlock);
    free(orch);
}

int q4_v8_orchestrator_set_config(q4_v8_orchestrator_t *orch,
                                  const q4_v8_orch_cfg_t *cfg) {
    if (!orch || !cfg) return -1;
    q4_v8_orch_cfg_t next = *cfg;
    v8_sanitize_cfg(&next);
    pthread_rwlock_wrlock(&orch->cfg_rwlock);
    /* Preserve allocation-bound capacities & immutable backing flags of existing spec_turbo */
    next.enable_radix_prefix     = next.enable_radix_prefix && orch->has_radix_backing;
    next.enable_pld_turbo        = next.enable_pld_turbo && orch->has_pld_backing;
    next.radix_max_nodes         = orch->cfg.radix_max_nodes;
    next.radix_max_cached_tokens = orch->cfg.radix_max_cached_tokens;
    next.pld_ring_cap            = orch->cfg.pld_ring_cap;
    orch->cfg                    = next;
    pthread_rwlock_unlock(&orch->cfg_rwlock);
    return 0;
}

void q4_v8_orchestrator_get_config(const q4_v8_orchestrator_t *orch,
                                   q4_v8_orch_cfg_t *out_cfg) {
    if (!out_cfg) return;
    if (!orch) {
        q4_v8_orch_cfg_default(out_cfg);
        return;
    }
    q4_v8_orchestrator_t *m = (q4_v8_orchestrator_t *)orch;
    pthread_rwlock_rdlock(&m->cfg_rwlock);
    *out_cfg = m->cfg;
    pthread_rwlock_unlock(&m->cfg_rwlock);
}

void q4_v8_orchestrator_reset_session(q4_v8_orchestrator_t *orch) {
    if (!orch) return;
    pthread_mutex_lock(&orch->spec_mu);
    if (orch->spec_turbo) {
        q4_spec_turbo_reset_session(orch->spec_turbo);
        q4_spec_turbo_radix_t *rt = q4_spec_turbo_get_radix(orch->spec_turbo);
        if (rt) q4_spec_turbo_radix_reset(rt);
    }
    pthread_mutex_unlock(&orch->spec_mu);
}

/* =========================================================================
 * 3. Stage A — Tier-0 Bilingual Deterministic Reflex Bypass (#188)
 * ========================================================================= */

const char *q4_v8_reflex_kind_to_str(q4_v8_reflex_kind_t kind) {
    switch (kind) {
        case Q4_V8_REFLEX_KIND_ARITHMETIC:   return "arithmetic";
        case Q4_V8_REFLEX_KIND_UNIT_CONVERT: return "unit_convert";
        case Q4_V8_REFLEX_KIND_CALENDAR:     return "calendar";
        case Q4_V8_REFLEX_KIND_NONE:
        default:                             return "none";
    }
}

bool q4_v8_orchestrator_try_reflex(q4_v8_orchestrator_t *orch,
                                   const q4_v8_reflex_req_t *req,
                                   q4_v8_reflex_decision_t *out) {
    if (out) {
        memset(out, 0, sizeof(*out));
        out->bypass_reason = "invalid_request";
    }
    if (!req || !out) return false;

    bool cfg_enabled = false;
    if (orch) {
        pthread_rwlock_rdlock(&orch->cfg_rwlock);
        cfg_enabled = orch->cfg.enable_reflex_fastpath;
        pthread_rwlock_unlock(&orch->cfg_rwlock);
    }

    const bool active = !req->force_disable_for_req && (req->force_enable_for_req || cfg_enabled);
    if (!active) {
        out->bypass_reason = "disabled";
        if (orch) atomic_fetch_add_explicit(&orch->reflex_bypassed, 1ULL, memory_order_relaxed);
        return false;
    }

    /* Strictly fail-closed eligibility gates (0.000% false-positive risk!) */
    if (req->has_system_override) {
        out->bypass_reason = "system_override";
        if (orch) atomic_fetch_add_explicit(&orch->reflex_bypassed, 1ULL, memory_order_relaxed);
        return false;
    }
    if (req->n_tools > 0u) {
        out->bypass_reason = "has_tools";
        if (orch) atomic_fetch_add_explicit(&orch->reflex_bypassed, 1ULL, memory_order_relaxed);
        return false;
    }
    if (req->n_images > 0u || req->n_videos > 0u) {
        out->bypass_reason = "has_media";
        if (orch) atomic_fetch_add_explicit(&orch->reflex_bypassed, 1ULL, memory_order_relaxed);
        return false;
    }
    if (req->n_messages != 1u || req->n_user_messages != 1u) {
        out->bypass_reason = "multi_turn";
        if (orch) atomic_fetch_add_explicit(&orch->reflex_bypassed, 1ULL, memory_order_relaxed);
        return false;
    }
    if (req->n_content_parts > 1u) {
        out->bypass_reason = "multi_part";
        if (orch) atomic_fetch_add_explicit(&orch->reflex_bypassed, 1ULL, memory_order_relaxed);
        return false;
    }
    if (req->has_grammar_constraint || req->want_logprobs) {
        out->bypass_reason = "grammar_or_logprobs";
        if (orch) atomic_fetch_add_explicit(&orch->reflex_bypassed, 1ULL, memory_order_relaxed);
        return false;
    }
    if (!req->user_prompt || req->user_prompt[0] == '\0') {
        out->bypass_reason = "empty_prompt";
        if (orch) atomic_fetch_add_explicit(&orch->reflex_bypassed, 1ULL, memory_order_relaxed);
        return false;
    }

    size_t plen = req->user_prompt_len;
    if (plen == 0u) {
        /* Bounded strlen matching #188 Q4_RF_FP_MAX_QUERY_BYTES ceiling */
        while (plen <= Q4_RF_FP_MAX_QUERY_BYTES && req->user_prompt[plen] != '\0') plen++;
    }
    if (plen == 0u || plen > Q4_RF_FP_MAX_QUERY_BYTES) {
        out->bypass_reason = "prompt_too_long";
        if (orch) atomic_fetch_add_explicit(&orch->reflex_bypassed, 1ULL, memory_order_relaxed);
        return false;
    }

    q4_rf_fastpath_result_t fp;
    q4_rf_fp_status_t st = q4_v8_rf_fastpath_eval(req->user_prompt, plen, &fp);
    out->elapsed_ns = fp.elapsed_ns;
    out->is_arabic  = (fp.lang == Q4_RF_FP_LANG_AR);

    if (st == Q4_RF_FP_TOOL_HINT) {
        out->is_tool_hint  = true;
        out->bypass_reason = "tool_hint_only";
        if (orch) {
            atomic_fetch_add_explicit(&orch->reflex_tool_hints, 1ULL, memory_order_relaxed);
            atomic_fetch_add_explicit(&orch->reflex_bypassed, 1ULL, memory_order_relaxed);
        }
        return false;
    }

    if (st != Q4_RF_FP_SOLVED || fp.answer[0] == '\0') {
        out->bypass_reason = "no_match";
        if (orch) atomic_fetch_add_explicit(&orch->reflex_bypassed, 1ULL, memory_order_relaxed);
        return false;
    }

    q4_v8_reflex_kind_t kind = Q4_V8_REFLEX_KIND_NONE;
    if (fp.kind == Q4_RF_FP_KIND_ARITHMETIC)        kind = Q4_V8_REFLEX_KIND_ARITHMETIC;
    else if (fp.kind == Q4_RF_FP_KIND_UNIT_CONVERT) kind = Q4_V8_REFLEX_KIND_UNIT_CONVERT;
    else if (fp.kind == Q4_RF_FP_KIND_CALENDAR)     kind = Q4_V8_REFLEX_KIND_CALENDAR;
    else {
        out->bypass_reason = "unsupported_kind";
        if (orch) atomic_fetch_add_explicit(&orch->reflex_bypassed, 1ULL, memory_order_relaxed);
        return false;
    }

    out->solved        = true;
    out->kind          = kind;
    out->has_exact_i64 = fp.has_exact_i64;
    out->exact_i64     = fp.exact_i64;
    out->numeric_value = fp.numeric_value;
    out->bypass_reason = "solved";
    snprintf(out->answer_en, sizeof(out->answer_en), "%s", fp.answer);
    snprintf(out->answer_ar, sizeof(out->answer_ar), "%s", fp.answer_ar);
    const char *primary = (fp.lang == Q4_RF_FP_LANG_AR && fp.answer_ar[0] != '\0')
                        ? fp.answer_ar : fp.answer;
    snprintf(out->answer, sizeof(out->answer), "%s", primary);

    if (orch) {
        atomic_fetch_add_explicit(&orch->reflex_solved, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&orch->reflex_kind_counts[(int)kind], 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&orch->reflex_total_ns, fp.elapsed_ns, memory_order_relaxed);
        v8_atomic_max_u64(&orch->reflex_max_ns, fp.elapsed_ns);
    }
    return true;
}

int q4_v8_format_reflex_completion_json(const char *completion_id,
                                        long created_epoch,
                                        const char *model_name,
                                        const q4_v8_reflex_decision_t *dec,
                                        char *out,
                                        size_t out_cap) {
    if (!dec || !dec->solved || !out || out_cap < 64u) return -1;
    const char *cid   = (completion_id && completion_id[0]) ? completion_id : "chatcmpl-v8-reflex";
    const char *model = (model_name && model_name[0]) ? model_name : "qwen4-35b-a3b";
    const char *kstr  = q4_v8_reflex_kind_to_str(dec->kind);
    const double el_us = (double)dec->elapsed_ns * 1e-3;

    v8_buf_t b;
    v8_buf_init(&b, out, out_cap);

    v8_buf_puts(&b, "{\"id\":");
    v8_buf_json_utf8_str(&b, cid, strlen(cid));
    char meta[192];
    int mn = snprintf(meta, sizeof(meta),
                      ",\"object\":\"chat.completion\",\"created\":%ld,\"model\":",
                      created_epoch);
    if (mn <= 0 || (size_t)mn >= sizeof(meta)) return -1;
    v8_buf_append(&b, meta, (size_t)mn);
    v8_buf_json_utf8_str(&b, model, strlen(model));
    v8_buf_puts(&b, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    v8_buf_json_utf8_str(&b, dec->answer, strlen(dec->answer));
    v8_buf_puts(&b, "},\"finish_reason\":\"stop\"}]");

    char tail[384];
    int tn = snprintf(tail, sizeof(tail),
                      ",\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":1,\"total_tokens\":1}"
                      ",\"harmony_fastpath\":\"tier0_reflex\""
                      ",\"harmony_fastpath_kind\":\"%s\""
                      ",\"harmony_fastpath_elapsed_us\":%.2f"
                      ",\"timings\":{\"prompt_tokens\":0,\"gen_tokens\":1,"
                      "\"npu_cycles\":0,\"fastpath_us\":%.2f,"
                      "\"harmony_fastpath\":\"tier0_reflex\"}}",
                      kstr, el_us, el_us);
    if (tn <= 0 || (size_t)tn >= sizeof(tail)) return -1;
    v8_buf_append(&b, tail, (size_t)tn);

    if (b.overflow || b.len > (size_t)INT_MAX) return -1;
    return (int)b.len;
}

int q4_v8_format_reflex_completion_sse(const char *completion_id,
                                       long created_epoch,
                                       const char *model_name,
                                       const q4_v8_reflex_decision_t *dec,
                                       bool include_usage,
                                       char *out,
                                       size_t out_cap) {
    if (!dec || !dec->solved || !out || out_cap < 128u) return -1;
    const char *cid   = (completion_id && completion_id[0]) ? completion_id : "chatcmpl-v8-reflex";
    const char *model = (model_name && model_name[0]) ? model_name : "qwen4-35b-a3b";
    const char *kstr  = q4_v8_reflex_kind_to_str(dec->kind);
    const double el_us = (double)dec->elapsed_ns * 1e-3;

    v8_buf_t b;
    v8_buf_init(&b, out, out_cap);

    /* Chunk 1: assistant role + exact deterministic content delta */
    v8_buf_puts(&b, "data: {\"id\":");
    v8_buf_json_utf8_str(&b, cid, strlen(cid));
    char hdr[192];
    int hn = snprintf(hdr, sizeof(hdr),
                      ",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
                      created_epoch);
    if (hn <= 0 || (size_t)hn >= sizeof(hdr)) return -1;
    v8_buf_append(&b, hdr, (size_t)hn);
    v8_buf_json_utf8_str(&b, model, strlen(model));
    v8_buf_puts(&b, ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":");
    v8_buf_json_utf8_str(&b, dec->answer, strlen(dec->answer));
    char c1_tail[192];
    int c1n = snprintf(c1_tail, sizeof(c1_tail),
                       "},\"finish_reason\":null}],\"harmony_fastpath\":\"tier0_reflex\","
                       "\"harmony_fastpath_kind\":\"%s\",\"harmony_fastpath_elapsed_us\":%.2f}\n\n",
                       kstr, el_us);
    if (c1n <= 0 || (size_t)c1n >= sizeof(c1_tail)) return -1;
    v8_buf_append(&b, c1_tail, (size_t)c1n);

    /* Chunk 2: stop finish chunk (+ optional dedicated OpenAI usage chunk) */
    v8_buf_puts(&b, "data: {\"id\":");
    v8_buf_json_utf8_str(&b, cid, strlen(cid));
    v8_buf_append(&b, hdr, (size_t)hn);
    v8_buf_json_utf8_str(&b, model, strlen(model));
    if (include_usage) {
        char c2_tail[256];
        int c2n = snprintf(c2_tail, sizeof(c2_tail),
                           ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],"
                           "\"usage\":null,\"harmony_fastpath\":\"tier0_reflex\","
                           "\"timings\":{\"prompt_tokens\":0,\"gen_tokens\":1,\"npu_cycles\":0,"
                           "\"fastpath_us\":%.2f,\"harmony_fastpath\":\"tier0_reflex\"}}\n\n",
                           el_us);
        if (c2n <= 0 || (size_t)c2n >= sizeof(c2_tail)) return -1;
        v8_buf_append(&b, c2_tail, (size_t)c2n);

        v8_buf_puts(&b, "data: {\"id\":");
        v8_buf_json_utf8_str(&b, cid, strlen(cid));
        v8_buf_append(&b, hdr, (size_t)hn);
        v8_buf_json_utf8_str(&b, model, strlen(model));
        v8_buf_puts(&b, ",\"choices\":[],\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":1,"
                        "\"total_tokens\":1},\"harmony_fastpath\":\"tier0_reflex\"}\n\n");
    } else {
        char c2_tail[288];
        int c2n = snprintf(c2_tail, sizeof(c2_tail),
                           ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],"
                           "\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":1,\"total_tokens\":1},"
                           "\"harmony_fastpath\":\"tier0_reflex\","
                           "\"timings\":{\"prompt_tokens\":0,\"gen_tokens\":1,\"npu_cycles\":0,"
                           "\"fastpath_us\":%.2f,\"harmony_fastpath\":\"tier0_reflex\"}}\n\n",
                           el_us);
        if (c2n <= 0 || (size_t)c2n >= sizeof(c2_tail)) return -1;
        v8_buf_append(&b, c2_tail, (size_t)c2n);
    }

    v8_buf_puts(&b, "data: [DONE]\n\n");
    if (b.overflow || b.len > (size_t)INT_MAX) return -1;
    return (int)b.len;
}

/* =========================================================================
 * 4. Stage B — Automatic `reasoning_effort: "auto"` Bilingual Router (#190)
 * ========================================================================= */

static int v8_route_effort_core(const q4_effort_router_cfg_t *ecfg,
                                bool server_auto_default,
                                const q4_v8_effort_req_t *req,
                                q4_v8_effort_decision_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
    out->tier     = Q4_EFFORT_HIGH;
    out->tier_str = q4_effort_tier_to_str(Q4_EFFORT_HIGH);

    if (!req) {
        out->failed_upward = true;
        return 0;
    }

    /* 1. Explicit user override ALWAYS wins (never downgraded, never "medium"). */
    if (req->has_explicit_override) {
        q4_effort_tier_t t = v8_sanitize_tier(req->explicit_effort);
        out->tier            = t;
        out->tier_str        = q4_effort_tier_to_str(t);
        out->was_auto_routed = false;
        out->failed_upward   = false;
        out->router_detail.tier             = t;
        out->router_detail.tier_str         = out->tier_str;
        out->router_detail.reason           = Q4_EFFORT_REASON_EXPLICIT_OVERRIDE;
        out->router_detail.est_think_tokens = q4_effort_est_think_tokens(t);
        out->router_detail.est_speedup_vs_high = q4_effort_est_speedup_vs_high(t);
        return 0;
    }

    /* 2. If auto-routing is disabled or inactive for this request, preserve default tier. */
    const bool auto_active = !req->force_disable_auto && (req->auto_requested || server_auto_default);
    if (!auto_active) {
        q4_effort_tier_t t = v8_sanitize_tier(req->explicit_effort);
        out->tier            = t;
        out->tier_str        = q4_effort_tier_to_str(t);
        out->was_auto_routed = false;
        out->failed_upward   = false;
        out->router_detail.tier             = t;
        out->router_detail.tier_str         = out->tier_str;
        out->router_detail.est_think_tokens = q4_effort_est_think_tokens(t);
        out->router_detail.est_speedup_vs_high = q4_effort_est_speedup_vs_high(t);
        return 0;
    }

    /* 3. Invoke #190 bilingual fail-upward EN+AR router. */
    q4_effort_query_t q;
    q4_effort_query_init(&q, req->user_prompt, req->user_prompt_len);
    q.n_tools_available       = req->n_tools;
    q.n_images                = req->n_images + req->n_videos;
    q.context_tokens          = req->context_tokens;
    q.turn_index              = req->turn_index;
    q.has_system_code_or_math = req->has_system_code_or_math;
    q.is_agent_loop_step      = req->is_agent_loop_step;
    q.has_explicit_override   = false;

    const uint64_t t0 = q4_v8_rf_now_ns();
    q4_effort_decision_t dec;
    int rc = q4_effort_route(ecfg, &q, &dec);
    const uint64_t elapsed_ns = q4_v8_rf_now_ns() - t0;

    if (rc != 0) {
        out->tier          = Q4_EFFORT_HIGH;
        out->tier_str      = q4_effort_tier_to_str(Q4_EFFORT_HIGH);
        out->failed_upward = true;
        out->elapsed_ns    = elapsed_ns;
        return 0;
    }

    q4_effort_tier_t chosen = v8_sanitize_tier(dec.tier);
    if (req->require_thinking_enabled && chosen == Q4_EFFORT_OFF) {
        chosen               = Q4_EFFORT_LOW;
        dec.tier             = Q4_EFFORT_LOW;
        dec.tier_str         = q4_effort_tier_to_str(Q4_EFFORT_LOW);
        dec.failed_upward    = true;
        dec.est_think_tokens = q4_effort_est_think_tokens(Q4_EFFORT_LOW);
        dec.est_speedup_vs_high = q4_effort_est_speedup_vs_high(Q4_EFFORT_LOW);
    }

    out->tier            = chosen;
    out->tier_str        = q4_effort_tier_to_str(chosen); /* Guaranteed off|low|high|xhigh */
    out->was_auto_routed = true;
    out->failed_upward   = dec.failed_upward;
    out->elapsed_ns      = elapsed_ns;
    out->router_detail   = dec;
    return 0;
}

int q4_v8_route_effort_stateless(const q4_effort_router_cfg_t *cfg_opt,
                                 const q4_v8_effort_req_t *req,
                                 q4_v8_effort_decision_t *out) {
    q4_effort_router_cfg_t def_cfg;
    if (!cfg_opt) {
        q4_effort_router_cfg_default(&def_cfg);
        cfg_opt = &def_cfg;
    }
    return v8_route_effort_core(cfg_opt, false, req, out);
}

int q4_v8_orchestrator_route_effort(q4_v8_orchestrator_t *orch,
                                    const q4_v8_effort_req_t *req,
                                    q4_v8_effort_decision_t *out) {
    if (!out) return -1;

    q4_effort_router_cfg_t ecfg;
    bool auto_def = false;
    if (orch) {
        pthread_rwlock_rdlock(&orch->cfg_rwlock);
        ecfg     = orch->cfg.effort_cfg;
        auto_def = orch->cfg.enable_auto_effort;
        pthread_rwlock_unlock(&orch->cfg_rwlock);
    } else {
        q4_effort_router_cfg_default(&ecfg);
    }

    int rc = v8_route_effort_core(&ecfg, auto_def, req, out);
    if (rc != 0 || !orch) return rc;

    const int ti = (int)v8_sanitize_tier(out->tier);
    if (req && req->has_explicit_override) {
        atomic_fetch_add_explicit(&orch->effort_explicit_overrides, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&orch->effort_tier_counts[ti], 1ULL, memory_order_relaxed);
    } else if (out->was_auto_routed) {
        atomic_fetch_add_explicit(&orch->effort_auto_routed, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&orch->effort_tier_counts[ti], 1ULL, memory_order_relaxed);
        if (out->failed_upward) {
            atomic_fetch_add_explicit(&orch->effort_failed_upward, 1ULL, memory_order_relaxed);
        }
        if (out->router_detail.is_arabic) {
            atomic_fetch_add_explicit(&orch->effort_arabic_queries, 1ULL, memory_order_relaxed);
        }
        if (out->router_detail.is_bilingual) {
            atomic_fetch_add_explicit(&orch->effort_bilingual_queries, 1ULL, memory_order_relaxed);
        }
        atomic_fetch_add_explicit(&orch->effort_total_ns, out->elapsed_ns, memory_order_relaxed);
        v8_atomic_max_u64(&orch->effort_max_ns, out->elapsed_ns);
        atomic_fetch_add_explicit(&orch->effort_est_think_routed,
                                  (uint64_t)out->router_detail.est_think_tokens,
                                  memory_order_relaxed);
        atomic_fetch_add_explicit(&orch->effort_est_think_always_high,
                                  (uint64_t)Q4_EFFORT_EST_THINK_HIGH,
                                  memory_order_relaxed);
    }
    return 0;
}

/* =========================================================================
 * 5. Stage C — Thread-Safe Spec-Turbo Radix Prefix + PLD+ Hooks (#183)
 * ========================================================================= */

int q4_v8_orchestrator_radix_match(q4_v8_orchestrator_t *orch,
                                   const int32_t *tokens,
                                   uint32_t n_tokens,
                                   uint32_t *out_kv_slots,
                                   uint32_t out_kv_cap,
                                   q4_spec_turbo_radix_match_t *out_match) {
    if (out_match) memset(out_match, 0, sizeof(*out_match));
    if (!orch || (!tokens && n_tokens > 0u)) return Q4_SPEC_TURBO_ERR_INVALID_ARG;

    bool enabled = false;
    pthread_rwlock_rdlock(&orch->cfg_rwlock);
    enabled = orch->cfg.enable_radix_prefix;
    pthread_rwlock_unlock(&orch->cfg_rwlock);
    if (!enabled) return Q4_SPEC_TURBO_OK;

    q4_spec_turbo_radix_match_t local_m;
    memset(&local_m, 0, sizeof(local_m));
    int rc = Q4_SPEC_TURBO_OK;

    pthread_mutex_lock(&orch->spec_mu);
    q4_spec_turbo_radix_t *rt = orch->spec_turbo ? q4_spec_turbo_get_radix(orch->spec_turbo) : NULL;
    if (rt) {
        rc = q4_spec_turbo_radix_match(rt, tokens, n_tokens, out_kv_slots, out_kv_cap, &local_m);
    }
    pthread_mutex_unlock(&orch->spec_mu);

    if (rc == Q4_SPEC_TURBO_OK && rt != NULL) {
        atomic_fetch_add_explicit(&orch->radix_lookups, 1ULL, memory_order_relaxed);
        if (local_m.matched_tokens > 0u) {
            atomic_fetch_add_explicit(&orch->radix_prefix_hits, 1ULL, memory_order_relaxed);
            atomic_fetch_add_explicit(&orch->radix_tokens_saved,
                                      (uint64_t)local_m.matched_tokens,
                                      memory_order_relaxed);
        }
    }
    if (out_match) *out_match = local_m;
    return rc;
}

int q4_v8_orchestrator_radix_insert(q4_v8_orchestrator_t *orch,
                                    const int32_t *tokens,
                                    const uint32_t *kv_slots,
                                    uint32_t n_tokens,
                                    uint64_t state_ckpt_id,
                                    uint32_t *out_node_id) {
    if (out_node_id) *out_node_id = 0u;
    if (!orch || (!tokens && n_tokens > 0u)) return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    if (n_tokens == 0u) return Q4_SPEC_TURBO_OK;

    bool enabled = false;
    uint32_t max_toks = 0u;
    pthread_rwlock_rdlock(&orch->cfg_rwlock);
    enabled  = orch->cfg.enable_radix_prefix;
    max_toks = orch->cfg.radix_max_cached_tokens;
    pthread_rwlock_unlock(&orch->cfg_rwlock);
    if (!enabled) return Q4_SPEC_TURBO_OK;
    if (n_tokens > max_toks) return Q4_SPEC_TURBO_ERR_FULL;

    uint32_t stack_slots[512];
    uint32_t *heap_slots = NULL;
    const uint32_t *use_slots = kv_slots;
    if (!use_slots) {
        if (n_tokens <= 512u) {
            for (uint32_t i = 0u; i < n_tokens; i++) stack_slots[i] = i;
            use_slots = stack_slots;
        } else {
            heap_slots = (uint32_t *)malloc((size_t)n_tokens * sizeof(uint32_t));
            if (!heap_slots) return Q4_SPEC_TURBO_ERR_NOMEM;
            for (uint32_t i = 0u; i < n_tokens; i++) heap_slots[i] = i;
            use_slots = heap_slots;
        }
    }

    int rc = Q4_SPEC_TURBO_OK;
    pthread_mutex_lock(&orch->spec_mu);
    q4_spec_turbo_radix_t *rt = orch->spec_turbo ? q4_spec_turbo_get_radix(orch->spec_turbo) : NULL;
    if (rt) {
        rc = q4_spec_turbo_radix_insert(rt, tokens, use_slots, n_tokens, state_ckpt_id, out_node_id);
    }
    pthread_mutex_unlock(&orch->spec_mu);

    free(heap_slots);
    if (rc == Q4_SPEC_TURBO_OK && rt != NULL) {
        atomic_fetch_add_explicit(&orch->radix_inserts, 1ULL, memory_order_relaxed);
    }
    return rc;
}

int q4_v8_orchestrator_radix_pin(q4_v8_orchestrator_t *orch, uint32_t node_id) {
    if (!orch) return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    int rc = Q4_SPEC_TURBO_ERR_NOT_FOUND;
    pthread_mutex_lock(&orch->spec_mu);
    q4_spec_turbo_radix_t *rt = orch->spec_turbo ? q4_spec_turbo_get_radix(orch->spec_turbo) : NULL;
    if (rt) rc = q4_spec_turbo_radix_pin(rt, node_id);
    pthread_mutex_unlock(&orch->spec_mu);
    return rc;
}

int q4_v8_orchestrator_radix_unpin(q4_v8_orchestrator_t *orch, uint32_t node_id) {
    if (!orch) return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    int rc = Q4_SPEC_TURBO_ERR_NOT_FOUND;
    pthread_mutex_lock(&orch->spec_mu);
    q4_spec_turbo_radix_t *rt = orch->spec_turbo ? q4_spec_turbo_get_radix(orch->spec_turbo) : NULL;
    if (rt) rc = q4_spec_turbo_radix_unpin(rt, node_id);
    pthread_mutex_unlock(&orch->spec_mu);
    return rc;
}

uint32_t q4_v8_orchestrator_radix_evict(q4_v8_orchestrator_t *orch, uint32_t target_tokens) {
    if (!orch) return 0u;
    uint32_t evicted = 0u;
    pthread_mutex_lock(&orch->spec_mu);
    q4_spec_turbo_radix_t *rt = orch->spec_turbo ? q4_spec_turbo_get_radix(orch->spec_turbo) : NULL;
    if (rt) evicted = q4_spec_turbo_radix_evict(rt, target_tokens);
    pthread_mutex_unlock(&orch->spec_mu);
    return evicted;
}

int q4_v8_orchestrator_pld_ingest(q4_v8_orchestrator_t *orch,
                                  const int32_t *tokens,
                                  size_t n_tokens,
                                  q4_spec_turbo_src_tag_t src_tag,
                                  uint16_t doc_id) {
    if (!orch || (!tokens && n_tokens > 0u)) return Q4_SPEC_TURBO_ERR_INVALID_ARG;
    if (n_tokens == 0u) return Q4_SPEC_TURBO_OK;

    bool enabled = false;
    pthread_rwlock_rdlock(&orch->cfg_rwlock);
    enabled = orch->cfg.enable_pld_turbo;
    pthread_rwlock_unlock(&orch->cfg_rwlock);
    if (!enabled) return Q4_SPEC_TURBO_OK;

    int rc = Q4_SPEC_TURBO_OK;
    bool did_ingest = false;
    pthread_mutex_lock(&orch->spec_mu);
    q4_spec_turbo_pld_t *pld = orch->spec_turbo ? q4_spec_turbo_get_pld(orch->spec_turbo) : NULL;
    if (pld) {
        rc = q4_spec_turbo_ingest_context(orch->spec_turbo, tokens, n_tokens, src_tag, doc_id);
        did_ingest = (rc == Q4_SPEC_TURBO_OK);
    }
    pthread_mutex_unlock(&orch->spec_mu);

    if (did_ingest) {
        atomic_fetch_add_explicit(&orch->pld_ingested_tokens, (uint64_t)n_tokens, memory_order_relaxed);
    }
    return rc;
}

uint32_t q4_v8_orchestrator_pld_draft(q4_v8_orchestrator_t *orch,
                                      const int32_t *query_tail,
                                      size_t query_len,
                                      uint32_t max_k,
                                      q4_spec_turbo_pld_match_t *out_match) {
    if (out_match) memset(out_match, 0, sizeof(*out_match));
    if (!orch || !out_match) return 0u;

    bool enabled = false;
    pthread_rwlock_rdlock(&orch->cfg_rwlock);
    enabled = orch->cfg.enable_pld_turbo;
    pthread_rwlock_unlock(&orch->cfg_rwlock);
    if (!enabled) return 0u;

    uint32_t drafted = 0u;
    bool had_pld = false;
    pthread_mutex_lock(&orch->spec_mu);
    q4_spec_turbo_pld_t *pld = orch->spec_turbo ? q4_spec_turbo_get_pld(orch->spec_turbo) : NULL;
    if (pld) {
        had_pld = true;
        drafted = q4_spec_turbo_pld_draft(pld, query_tail, query_len, max_k, out_match);
    }
    pthread_mutex_unlock(&orch->spec_mu);

    if (had_pld) {
        atomic_fetch_add_explicit(&orch->pld_draft_calls, 1ULL, memory_order_relaxed);
        if (drafted > 0u) {
            atomic_fetch_add_explicit(&orch->pld_draft_hits, 1ULL, memory_order_relaxed);
            atomic_fetch_add_explicit(&orch->pld_draft_tokens, (uint64_t)drafted, memory_order_relaxed);
        }
    }
    return drafted;
}

/* =========================================================================
 * 6. Thread-Safe Telemetry & `GET /v1/harmony/v8-status` JSON Serializer
 * ========================================================================= */

void q4_v8_orchestrator_get_stats(const q4_v8_orchestrator_t *orch,
                                  q4_v8_orch_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!orch) {
        out->strict_fail_upward = true;
        return;
    }

    q4_v8_orchestrator_t *m = (q4_v8_orchestrator_t *)orch;

    pthread_rwlock_rdlock(&m->cfg_rwlock);
    out->reflex_fastpath_enabled = m->cfg.enable_reflex_fastpath;
    out->auto_effort_enabled     = m->cfg.enable_auto_effort;
    out->radix_prefix_enabled    = m->cfg.enable_radix_prefix;
    out->pld_turbo_enabled       = m->cfg.enable_pld_turbo;
    out->strict_fail_upward      = m->cfg.effort_cfg.strict_fail_upward;
    pthread_rwlock_unlock(&m->cfg_rwlock);

    out->reflex_solved     = atomic_load_explicit(&orch->reflex_solved, memory_order_relaxed);
    out->reflex_bypassed   = atomic_load_explicit(&orch->reflex_bypassed, memory_order_relaxed);
    out->reflex_tool_hints = atomic_load_explicit(&orch->reflex_tool_hints, memory_order_relaxed);
    for (int i = 0; i < 4; i++) {
        out->reflex_kind_counts[i] = atomic_load_explicit(&orch->reflex_kind_counts[i], memory_order_relaxed);
        out->effort_tier_counts[i] = atomic_load_explicit(&orch->effort_tier_counts[i], memory_order_relaxed);
    }
    out->reflex_total_ns              = atomic_load_explicit(&orch->reflex_total_ns, memory_order_relaxed);
    out->reflex_max_ns                = atomic_load_explicit(&orch->reflex_max_ns, memory_order_relaxed);
    out->effort_auto_routed           = atomic_load_explicit(&orch->effort_auto_routed, memory_order_relaxed);
    out->effort_explicit_overrides    = atomic_load_explicit(&orch->effort_explicit_overrides, memory_order_relaxed);
    out->effort_failed_upward         = atomic_load_explicit(&orch->effort_failed_upward, memory_order_relaxed);
    out->effort_arabic_queries        = atomic_load_explicit(&orch->effort_arabic_queries, memory_order_relaxed);
    out->effort_bilingual_queries     = atomic_load_explicit(&orch->effort_bilingual_queries, memory_order_relaxed);
    out->effort_total_ns              = atomic_load_explicit(&orch->effort_total_ns, memory_order_relaxed);
    out->effort_max_ns                = atomic_load_explicit(&orch->effort_max_ns, memory_order_relaxed);
    out->effort_est_think_routed      = atomic_load_explicit(&orch->effort_est_think_routed, memory_order_relaxed);
    out->effort_est_think_always_high = atomic_load_explicit(&orch->effort_est_think_always_high, memory_order_relaxed);

    out->radix_lookups       = atomic_load_explicit(&orch->radix_lookups, memory_order_relaxed);
    out->radix_prefix_hits   = atomic_load_explicit(&orch->radix_prefix_hits, memory_order_relaxed);
    out->radix_tokens_saved  = atomic_load_explicit(&orch->radix_tokens_saved, memory_order_relaxed);
    out->radix_inserts       = atomic_load_explicit(&orch->radix_inserts, memory_order_relaxed);
    out->pld_ingested_tokens = atomic_load_explicit(&orch->pld_ingested_tokens, memory_order_relaxed);
    out->pld_draft_calls     = atomic_load_explicit(&orch->pld_draft_calls, memory_order_relaxed);
    out->pld_draft_hits      = atomic_load_explicit(&orch->pld_draft_hits, memory_order_relaxed);
    out->pld_draft_tokens    = atomic_load_explicit(&orch->pld_draft_tokens, memory_order_relaxed);

    pthread_mutex_lock(&m->spec_mu);
    if (m->spec_turbo) {
        q4_spec_turbo_stats_t sts;
        q4_spec_turbo_get_stats(m->spec_turbo, &sts);
        out->pld_mem_bytes              = sts.pld_mem_bytes;
        out->radix_mem_bytes            = sts.radix_mem_bytes;
        out->spec_turbo_total_mem_bytes = sts.total_mem_bytes;

        q4_spec_turbo_radix_t *rt = q4_spec_turbo_get_radix(m->spec_turbo);
        if (rt) {
            q4_spec_turbo_radix_stats_t rts;
            q4_spec_turbo_radix_get_stats(rt, &rts);
            out->radix_active_nodes  = rts.active_nodes;
            out->radix_active_tokens = rts.active_tokens;
        }
    }
    pthread_mutex_unlock(&m->spec_mu);
}

int q4_v8_orchestrator_format_status_json(const q4_v8_orchestrator_t *orch,
                                          char *out,
                                          size_t out_cap) {
    if (!out || out_cap < 128u) return -1;
    q4_v8_orch_stats_t st;
    q4_v8_orchestrator_get_stats(orch, &st);

    const double reflex_avg_us = (st.reflex_solved > 0ULL)
        ? ((double)st.reflex_total_ns * 1e-3 / (double)st.reflex_solved) : 0.0;
    const double reflex_max_us = (double)st.reflex_max_ns * 1e-3;

    const double effort_avg_us = (st.effort_auto_routed > 0ULL)
        ? ((double)st.effort_total_ns * 1e-3 / (double)st.effort_auto_routed) : 0.0;
    const double effort_max_us = (double)st.effort_max_ns * 1e-3;

    double think_red_pct = 0.0;
    if (st.effort_est_think_always_high > 0ULL &&
        st.effort_est_think_always_high >= st.effort_est_think_routed) {
        think_red_pct = 100.0 *
            (double)(st.effort_est_think_always_high - st.effort_est_think_routed) /
            (double)st.effort_est_think_always_high;
    }

    int n = snprintf(
        out, out_cap,
        "{\"status\":\"ok\",\"version\":\"v8\","
        "\"config\":{\"reflex_fastpath_enabled\":%s,\"auto_effort_enabled\":%s,"
        "\"radix_prefix_enabled\":%s,\"pld_turbo_enabled\":%s,\"strict_fail_upward\":%s},"
        "\"reflex_solved\":%llu,\"reflex_bypassed\":%llu,\"reflex_tool_hints\":%llu,"
        "\"reflex_kind_counts\":{\"arithmetic\":%llu,\"unit_convert\":%llu,\"calendar\":%llu},"
        "\"reflex_avg_us\":%.2f,\"reflex_max_us\":%.2f,"
        "\"effort_auto_routed\":%llu,\"effort_explicit_overrides\":%llu,"
        "\"effort_tier_counts\":[%llu,%llu,%llu,%llu],"
        "\"effort_tiers\":{\"off\":%llu,\"low\":%llu,\"high\":%llu,\"xhigh\":%llu},"
        "\"effort_failed_upward\":%llu,\"effort_arabic_queries\":%llu,"
        "\"effort_bilingual_queries\":%llu,\"effort_avg_us\":%.2f,\"effort_max_us\":%.2f,"
        "\"effort_think_reduction_pct\":%.2f,"
        "\"radix_lookups\":%llu,\"radix_prefix_hits\":%llu,\"radix_tokens_saved\":%llu,"
        "\"radix_inserts\":%llu,\"radix_active_nodes\":%u,\"radix_active_tokens\":%u,"
        "\"pld_ingested_tokens\":%llu,\"pld_draft_calls\":%llu,"
        "\"pld_draft_hits\":%llu,\"pld_draft_tokens\":%llu,"
        "\"pld_mem_bytes\":%zu,\"radix_mem_bytes\":%zu,\"spec_turbo_total_mem_bytes\":%zu}",
        st.reflex_fastpath_enabled ? "true" : "false",
        st.auto_effort_enabled ? "true" : "false",
        st.radix_prefix_enabled ? "true" : "false",
        st.pld_turbo_enabled ? "true" : "false",
        st.strict_fail_upward ? "true" : "false",
        (unsigned long long)st.reflex_solved,
        (unsigned long long)st.reflex_bypassed,
        (unsigned long long)st.reflex_tool_hints,
        (unsigned long long)st.reflex_kind_counts[Q4_V8_REFLEX_KIND_ARITHMETIC],
        (unsigned long long)st.reflex_kind_counts[Q4_V8_REFLEX_KIND_UNIT_CONVERT],
        (unsigned long long)st.reflex_kind_counts[Q4_V8_REFLEX_KIND_CALENDAR],
        reflex_avg_us, reflex_max_us,
        (unsigned long long)st.effort_auto_routed,
        (unsigned long long)st.effort_explicit_overrides,
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_OFF],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_LOW],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_HIGH],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_XHIGH],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_OFF],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_LOW],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_HIGH],
        (unsigned long long)st.effort_tier_counts[Q4_EFFORT_XHIGH],
        (unsigned long long)st.effort_failed_upward,
        (unsigned long long)st.effort_arabic_queries,
        (unsigned long long)st.effort_bilingual_queries,
        effort_avg_us, effort_max_us, think_red_pct,
        (unsigned long long)st.radix_lookups,
        (unsigned long long)st.radix_prefix_hits,
        (unsigned long long)st.radix_tokens_saved,
        (unsigned long long)st.radix_inserts,
        st.radix_active_nodes, st.radix_active_tokens,
        (unsigned long long)st.pld_ingested_tokens,
        (unsigned long long)st.pld_draft_calls,
        (unsigned long long)st.pld_draft_hits,
        (unsigned long long)st.pld_draft_tokens,
        st.pld_mem_bytes, st.radix_mem_bytes, st.spec_turbo_total_mem_bytes);

    if (n <= 0 || (size_t)n >= out_cap) return -1;
    return n;
}

#if defined(__aarch64__) && defined(__clang__)
#pragma clang attribute pop
#endif
