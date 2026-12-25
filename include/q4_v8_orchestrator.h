/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_v8_orchestrator.h - Harmony V8 Live Server Intelligence & Fast-Path Orchestrator
 *
 * Connects all three Harmony V8 LLM fast-path subsystems cleanly behind a
 * single thread-safe, zero-intelligence-loss C11 server orchestrator:
 *
 *   Stage A — Tier-0 Bilingual Deterministic Reflex Bypass (#188):
 *     Strictly fail-closed (< 1 ms, 0 NPU cycles) exact solver for pure
 *     single-turn EN + Arabic + Eastern-Arabic arithmetic, SI/metric/IEC/time/
 *     temperature unit conversions, and tabular Hijri <-> Gregorian calendar
 *     queries with zero tools, zero images/videos, zero system-prompt override,
 *     and zero grammar/logprob constraints. Emits OpenAI-compatible JSON and
 *     SSE responses with `"harmony_fastpath": "tier0_reflex"` telemetry.
 *     Anything ambiguous, multi-turn, non-exact (e.g., `1 / 3`), or multimodal
 *     falls straight through to Qwen4-35B untouched (0.000% false-positive risk).
 *
 *   Stage B — Automatic `reasoning_effort: "auto"` Bilingual Router (#190):
 *     3.1 us EN + Arabic fail-upward complexity classifier mapping cleanly onto
 *     Qwen4's four native effort tiers ("off", "low", "high", "xhigh" — NEVER
 *     "medium"). Explicit user overrides ALWAYS win.
 *
 *   Stage C — Zero-Loss Spec-Turbo Radix Prefix + PLD+ Hooks & Telemetry (#183):
 *     Thread-safe session radix prefix matching/insertion and bounded (< 2 MiB)
 *     PLD+/REST suffix-automaton ingestion with live counters exported via
 *     `GET /v1/harmony/v8-status`.
 */
#ifndef Q4_V8_ORCHESTRATOR_H
#define Q4_V8_ORCHESTRATOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_effort_router.h"
#include "q4_spec_turbo.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Configuration & Opaque Orchestrator Handle
 * ========================================================================= */

#define Q4_V8_REFLEX_ANSWER_CAP       256u
#define Q4_V8_DEFAULT_RADIX_NODES     1024u
#define Q4_V8_DEFAULT_RADIX_TOKS      32768u
#define Q4_V8_DEFAULT_PLD_RING_CAP    16384u

typedef struct q4_v8_orch_cfg {
    bool                   enable_reflex_fastpath; /* Default false (opt-in via config/env/header/JSON) */
    bool                   enable_auto_effort;     /* Default false (always active for "auto" or header) */
    bool                   enable_radix_prefix;    /* Default true */
    bool                   enable_pld_turbo;       /* Default true */
    uint32_t               radix_max_nodes;        /* Default Q4_V8_DEFAULT_RADIX_NODES */
    uint32_t               radix_max_cached_tokens;/* Default Q4_V8_DEFAULT_RADIX_TOKS */
    uint32_t               pld_ring_cap;           /* Default Q4_V8_DEFAULT_PLD_RING_CAP (power of 2) */
    q4_effort_router_cfg_t effort_cfg;             /* Default strict fail-upward EN+AR config */
} q4_v8_orch_cfg_t;

typedef struct q4_v8_orchestrator q4_v8_orchestrator_t;

/* Initialize safe fail-closed / fail-upward defaults. */
void q4_v8_orch_cfg_default(q4_v8_orch_cfg_t *cfg);

/* Apply optional runtime environment toggles:
 *   HARMONY_V8_REFLEX_FASTPATH=1|true|on|0|false|off
 *   HARMONY_V8_AUTO_EFFORT=1|true|on|0|false|off */
void q4_v8_orch_cfg_apply_env(q4_v8_orch_cfg_t *cfg);

/* Create / destroy / reconfigure a thread-safe V8 server orchestrator. */
q4_v8_orchestrator_t *q4_v8_orchestrator_create(const q4_v8_orch_cfg_t *cfg);
void                  q4_v8_orchestrator_destroy(q4_v8_orchestrator_t *orch);
int                   q4_v8_orchestrator_set_config(q4_v8_orchestrator_t *orch,
                                                    const q4_v8_orch_cfg_t *cfg);
void                  q4_v8_orchestrator_get_config(const q4_v8_orchestrator_t *orch,
                                                    q4_v8_orch_cfg_t *out_cfg);

/* Reset transient session radix prefix tree & PLD ring (preserves cumulative telemetry). */
void                  q4_v8_orchestrator_reset_session(q4_v8_orchestrator_t *orch);

/* =========================================================================
 * 2. Stage A — Tier-0 Bilingual Deterministic Reflex Bypass (#188)
 * ========================================================================= */

typedef enum q4_v8_reflex_kind {
    Q4_V8_REFLEX_KIND_NONE         = 0,
    Q4_V8_REFLEX_KIND_ARITHMETIC   = 1,
    Q4_V8_REFLEX_KIND_UNIT_CONVERT = 2,
    Q4_V8_REFLEX_KIND_CALENDAR     = 3
} q4_v8_reflex_kind_t;

typedef struct q4_v8_reflex_req {
    const char *user_prompt;
    size_t      user_prompt_len;
    uint32_t    n_messages;             /* Must be 1 for fail-closed bypass */
    uint32_t    n_user_messages;        /* Must be 1 for fail-closed bypass */
    uint32_t    n_content_parts;        /* Must be <= 1 (0 = plain string, 1 = single text part) */
    uint32_t    n_tools;                /* Must be 0 */
    uint32_t    n_images;               /* Must be 0 */
    uint32_t    n_videos;               /* Must be 0 */
    bool        has_system_override;    /* Must be false */
    bool        has_grammar_constraint; /* Must be false */
    bool        want_logprobs;          /* Must be false */
    bool        force_enable_for_req;   /* Per-request opt-in header/JSON flag */
    bool        force_disable_for_req;  /* Per-request explicit opt-out flag (wins over enable) */
} q4_v8_reflex_req_t;

typedef struct q4_v8_reflex_decision {
    bool                solved;       /* True ONLY on exact deterministic SOLVED hit */
    bool                is_tool_hint; /* True if #188 emitted tool hint (still falls through!) */
    bool                is_arabic;
    bool                has_exact_i64;
    q4_v8_reflex_kind_t kind;
    int64_t             exact_i64;
    double              numeric_value;
    uint64_t            elapsed_ns;
    const char         *bypass_reason;
    char                answer[Q4_V8_REFLEX_ANSWER_CAP];    /* Localized primary UTF-8 answer */
    char                answer_en[Q4_V8_REFLEX_ANSWER_CAP]; /* Canonical EN/Western answer */
    char                answer_ar[Q4_V8_REFLEX_ANSWER_CAP]; /* Arabic/Eastern-Arabic answer if any */
} q4_v8_reflex_decision_t;

const char *q4_v8_reflex_kind_to_str(q4_v8_reflex_kind_t kind);

/* Thread-safe fail-closed Tier-0 Reflex evaluation.
 * Returns true iff `out->solved == true` (caller can reply directly with 0 NPU cycles).
 * Returns false on ANY ambiguity, disabled flag, multi-turn/multimodal/tool/system-override,
 * non-exact fraction, or tool-hint -> caller falls straight through to Qwen4-35B. */
bool q4_v8_orchestrator_try_reflex(q4_v8_orchestrator_t *orch,
                                   const q4_v8_reflex_req_t *req,
                                   q4_v8_reflex_decision_t *out);

/* Format OpenAI-compatible non-streaming JSON chat completion for a Stage-A Tier-0 hit.
 * Includes `"harmony_fastpath":"tier0_reflex"`, `"usage"`, and zero-NPU-cycle `"timings"`.
 * Returns bytes written (excluding NUL), or -1 on error / insufficient capacity. */
int q4_v8_format_reflex_completion_json(const char *completion_id,
                                        long created_epoch,
                                        const char *model_name,
                                        const q4_v8_reflex_decision_t *dec,
                                        char *out,
                                        size_t out_cap);

/* Format OpenAI-compatible streaming SSE payload (`data: ...\n\n...data: [DONE]\n\n`)
 * for a Stage-A Tier-0 hit. Supports `stream_options.include_usage`.
 * Returns bytes written (excluding NUL), or -1 on error / insufficient capacity. */
int q4_v8_format_reflex_completion_sse(const char *completion_id,
                                       long created_epoch,
                                       const char *model_name,
                                       const q4_v8_reflex_decision_t *dec,
                                       bool include_usage,
                                       char *out,
                                       size_t out_cap);

/* =========================================================================
 * 3. Stage B — Automatic `reasoning_effort: "auto"` Bilingual Router (#190)
 * ========================================================================= */

typedef struct q4_v8_effort_req {
    const char      *user_prompt;
    size_t           user_prompt_len;
    uint32_t         n_tools;
    uint32_t         n_images;
    uint32_t         n_videos;
    uint32_t         context_tokens;
    uint32_t         turn_index;
    bool             has_system_code_or_math;
    bool             is_agent_loop_step;
    bool             has_explicit_override;    /* Explicit user tier ALWAYS wins */
    q4_effort_tier_t explicit_effort;          /* Used when has_explicit_override or auto inactive */
    bool             require_thinking_enabled; /* True when enable_thinking=true + effort="auto" */
    bool             auto_requested;           /* True on "reasoning_effort":"auto" or opt-in header */
    bool             force_disable_auto;       /* True on per-request opt-out (e.g. X-Harmony-Auto-Effort: 0) */
} q4_v8_effort_req_t;

typedef struct q4_v8_effort_decision {
    q4_effort_tier_t     tier;            /* Guaranteed OFF|LOW|HIGH|XHIGH (NEVER "medium") */
    const char          *tier_str;        /* Guaranteed "off"|"low"|"high"|"xhigh" */
    bool                 was_auto_routed; /* True iff #190 router selected the tier */
    bool                 failed_upward;
    uint64_t             elapsed_ns;
    q4_effort_decision_t router_detail;
} q4_v8_effort_decision_t;

/* Thread-safe Stage-B effort routing with strict fail-upward invariant & explicit override preservation.
 * Returns 0 on success, -1 only if `out` is NULL. */
int q4_v8_orchestrator_route_effort(q4_v8_orchestrator_t *orch,
                                    const q4_v8_effort_req_t *req,
                                    q4_v8_effort_decision_t *out);

/* Stateless helper (no telemetry mutation) for request control parsing tests. */
int q4_v8_route_effort_stateless(const q4_effort_router_cfg_t *cfg_opt,
                                 const q4_v8_effort_req_t *req,
                                 q4_v8_effort_decision_t *out);

/* =========================================================================
 * 4. Stage C — Thread-Safe Spec-Turbo Radix Prefix + PLD+ Hooks (#183)
 * ========================================================================= */

int      q4_v8_orchestrator_radix_match(q4_v8_orchestrator_t *orch,
                                        const int32_t *tokens,
                                        uint32_t n_tokens,
                                        uint32_t *out_kv_slots,
                                        uint32_t out_kv_cap,
                                        q4_spec_turbo_radix_match_t *out_match);

int      q4_v8_orchestrator_radix_insert(q4_v8_orchestrator_t *orch,
                                         const int32_t *tokens,
                                         const uint32_t *kv_slots,
                                         uint32_t n_tokens,
                                         uint64_t state_ckpt_id,
                                         uint32_t *out_node_id);

int      q4_v8_orchestrator_radix_pin(q4_v8_orchestrator_t *orch, uint32_t node_id);
int      q4_v8_orchestrator_radix_unpin(q4_v8_orchestrator_t *orch, uint32_t node_id);
uint32_t q4_v8_orchestrator_radix_evict(q4_v8_orchestrator_t *orch, uint32_t target_tokens);

int      q4_v8_orchestrator_pld_ingest(q4_v8_orchestrator_t *orch,
                                       const int32_t *tokens,
                                       size_t n_tokens,
                                       q4_spec_turbo_src_tag_t src_tag,
                                       uint16_t doc_id);

uint32_t q4_v8_orchestrator_pld_draft(q4_v8_orchestrator_t *orch,
                                      const int32_t *query_tail,
                                      size_t query_len,
                                      uint32_t max_k,
                                      q4_spec_turbo_pld_match_t *out_match);

/* =========================================================================
 * 5. Thread-Safe Telemetry & `GET /v1/harmony/v8-status` JSON Serializer
 * ========================================================================= */

typedef struct q4_v8_orch_stats {
    /* Active configuration flags */
    bool     reflex_fastpath_enabled;
    bool     auto_effort_enabled;
    bool     radix_prefix_enabled;
    bool     pld_turbo_enabled;
    bool     strict_fail_upward;

    /* Stage A: Tier-0 Reflex telemetry */
    uint64_t reflex_solved;
    uint64_t reflex_bypassed;
    uint64_t reflex_tool_hints;
    uint64_t reflex_kind_counts[4]; /* Indexed by q4_v8_reflex_kind_t */
    uint64_t reflex_total_ns;
    uint64_t reflex_max_ns;

    /* Stage B: Bilingual reasoning_effort router telemetry */
    uint64_t effort_auto_routed;
    uint64_t effort_explicit_overrides;
    uint64_t effort_tier_counts[4]; /* [0]=off, [1]=low, [2]=high, [3]=xhigh */
    uint64_t effort_failed_upward;
    uint64_t effort_arabic_queries;
    uint64_t effort_bilingual_queries;
    uint64_t effort_total_ns;
    uint64_t effort_max_ns;
    uint64_t effort_est_think_routed;
    uint64_t effort_est_think_always_high;

    /* Stage C: Radix Prefix + PLD+ Spec-Turbo telemetry */
    uint64_t radix_lookups;
    uint64_t radix_prefix_hits;
    uint64_t radix_tokens_saved;
    uint64_t radix_inserts;
    uint32_t radix_active_nodes;
    uint32_t radix_active_tokens;
    uint64_t pld_ingested_tokens;
    uint64_t pld_draft_calls;
    uint64_t pld_draft_hits;
    uint64_t pld_draft_tokens;
    size_t   pld_mem_bytes;
    size_t   radix_mem_bytes;
    size_t   spec_turbo_total_mem_bytes;
} q4_v8_orch_stats_t;

void q4_v8_orchestrator_get_stats(const q4_v8_orchestrator_t *orch,
                                  q4_v8_orch_stats_t *out);

/* Serialize full `/v1/harmony/v8-status` JSON document (handles `orch == NULL` safely).
 * Returns bytes written (excluding NUL), or -1 on error / insufficient buffer. */
int  q4_v8_orchestrator_format_status_json(const q4_v8_orchestrator_t *orch,
                                           char *out,
                                           size_t out_cap);

/* =========================================================================
 * 6. HTTP Server Integration Accessors (implemented in src/http_server.c)
 * ========================================================================= */

struct q4_http_server;
q4_v8_orchestrator_t *q4_http_v8_orchestrator(struct q4_http_server *srv);
int                   q4_http_v8_set_config(struct q4_http_server *srv,
                                            const q4_v8_orch_cfg_t *cfg);

#ifdef __cplusplus
}
#endif

#endif /* Q4_V8_ORCHESTRATOR_H */
