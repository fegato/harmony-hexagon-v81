/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_v8_endpoints.h - Harmony V8 Live Core Engine HTTP Endpoints & Chat Hooks
 *
 * Wires Harmony V8's three pure-C11 core engines cleanly into `q4-npu --serve`
 * with zero overhead when unconfigured and strict fail-closed validation:
 *
 *   1. Quran Tajweed & Waqf Annotator (#201, q4_quran_tajweed):
 *        - POST /v1/harmony/quran/tajweed
 *        - Runs deterministic Uthmani Hafs 'an 'Asim analysis + bounded
 *          <quran_tajweed_analysis> context block formatting (0 NFC collapse).
 *
 *   2. Editable Bilingual User Notes (#204, q4_notes_mem):
 *        - GET    /v1/harmony/notes             (stats + live list; optional ?id=<N>)
 *        - POST   /v1/harmony/notes             (add / upsert EN+AR note)
 *        - PUT    /v1/harmony/notes             (edit by id)
 *        - DELETE /v1/harmony/notes?id=<N>      (true zero-scrubbing erase +
 *                                                atomic mode-0600 disk compaction)
 *        - POST   /v1/harmony/notes/query       (top-K EN+AR BM25+IDF + <user_notes>)
 *        - Opt-in chat <user_notes> auto-injection (X-Harmony-Use-Notes: 1 or --auto-notes)
 *        - Lazily initialized via --notes-db <path> or HARMONY_NOTES_DB env (0 overhead
 *          when unconfigured).
 *
 *   3. Regime-3 Ambient Noise Gate & O(1) Salient KV (#208, q4_salient_kv):
 *        - POST /v1/harmony/salient/scan        (chunks_total, chunks_shed, shed_ratio,
 *                                                budget_bytes, active_spans)
 *        - Opt-in chat prefill noise compaction (X-Harmony-Noise-Gate: 1 or --v8-noise-gate)
 *          stripping sustained random/base64/hex/log floods with 0.00% false shedding on
 *          EN/AR/Quran/Code.
 *
 *   4. Extended GET /v1/harmony/v8-status telemetry:
 *        - Adds tajweed_ready, notes_ready, notes_count, noise_gate_enabled,
 *          noise_chunks_shed (plus per-feature counters) cleanly onto the V8 status JSON.
 */
#ifndef Q4_V8_ENDPOINTS_H
#define Q4_V8_ENDPOINTS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Constants & Configuration
 * ========================================================================= */

#define Q4_V8_EP_DEFAULT_TAJWEED_MAX_BYTES 4096u
#define Q4_V8_EP_MIN_TAJWEED_MAX_BYTES     192u
#define Q4_V8_EP_MAX_TAJWEED_MAX_BYTES     65536u

#define Q4_V8_EP_DEFAULT_NOTES_TOP_K       5u
#define Q4_V8_EP_MAX_NOTES_TOP_K           64u
#define Q4_V8_EP_DEFAULT_NOTES_MAX_BYTES   2048u
#define Q4_V8_EP_MIN_NOTES_MAX_BYTES       64u
#define Q4_V8_EP_MAX_NOTES_MAX_BYTES       32768u
#define Q4_V8_EP_NOTES_PATH_MAX            1024u

typedef struct q4_v8_ep_cfg {
    const char *notes_db_path;        /* NULL/empty = unconfigured (0 RAM, 0 disk!) */
    bool        notes_in_memory;      /* Opt-in in-memory notes store (unit tests; def false) */
    bool        enable_auto_notes;    /* Default false (opt-in via --auto-notes / header) */
    bool        enable_noise_gate;    /* Default false (opt-in via --v8-noise-gate / header) */
    size_t      auto_notes_top_k;     /* Default Q4_V8_EP_DEFAULT_NOTES_TOP_K (5) */
    size_t      auto_notes_max_bytes; /* Default Q4_V8_EP_DEFAULT_NOTES_MAX_BYTES (2048) */
} q4_v8_ep_cfg_t;

typedef struct q4_v8_endpoints q4_v8_endpoints_t;

/* Initialize safe backward-compatible defaults (all opt-in features OFF). */
void q4_v8_ep_cfg_default(q4_v8_ep_cfg_t *cfg);

/* Apply optional runtime environment variables:
 *   HARMONY_NOTES_DB=<path>
 *   HARMONY_AUTO_NOTES=1|true|on|0|false|off
 *   HARMONY_V8_NOISE_GATE=1|true|on|0|false|off */
void q4_v8_ep_cfg_apply_env(q4_v8_ep_cfg_t *cfg);

/* Create / destroy / reconfigure a thread-safe V8 endpoint controller.
 * Notes DB is NOT opened eagerly at create time (lazy initialization on first use;
 * strictly 0 overhead when unconfigured). */
q4_v8_endpoints_t *q4_v8_endpoints_create(const q4_v8_ep_cfg_t *cfg);
void               q4_v8_endpoints_destroy(q4_v8_endpoints_t *ep);
int                q4_v8_endpoints_set_config(q4_v8_endpoints_t *ep,
                                              const q4_v8_ep_cfg_t *cfg);
void               q4_v8_endpoints_get_config(const q4_v8_endpoints_t *ep,
                                              q4_v8_ep_cfg_t *out_cfg,
                                              char *path_buf,
                                              size_t path_cap);

/* =========================================================================
 * 2. HTTP JSON Endpoint Handlers (RFC 8259 + RFC 3629 UTF-8 Safe)
 * ========================================================================= */

typedef struct q4_v8_ep_resp {
    int         http_status; /* HTTP status code (200, 400, 404, 413, 500, 503) */
    const char *status_text; /* Static HTTP reason phrase ("OK", "Bad Request", ...) */
    char       *body;        /* Heap-allocated NUL-terminated JSON payload */
    size_t      body_len;    /* Byte length excluding NUL */
} q4_v8_ep_resp_t;

/* Scrubs & frees heap response body cleanly. Safe on zeroed or already-freed structs. */
void q4_v8_ep_resp_free(q4_v8_ep_resp_t *resp);

/* POST /v1/harmony/quran/tajweed
 * Input JSON: {"text": "<uthmani utf8>", "max_bytes": 4096}
 * Output JSON: words, waqf, rules, context_block (<quran_tajweed_analysis>). */
int q4_v8_ep_handle_quran_tajweed(q4_v8_endpoints_t *ep,
                                  const char *req_body,
                                  size_t req_len,
                                  q4_v8_ep_resp_t *out);

/* GET /v1/harmony/notes (optional ?id=<N> or ?limit=<K>&offset=<O>) */
int q4_v8_ep_handle_notes_get(q4_v8_endpoints_t *ep,
                              const char *query_str,
                              q4_v8_ep_resp_t *out);

/* POST /v1/harmony/notes
 * Input JSON: {"subject": "...", "body": "...", "tags": "..."} */
int q4_v8_ep_handle_notes_post(q4_v8_endpoints_t *ep,
                               const char *req_body,
                               size_t req_len,
                               q4_v8_ep_resp_t *out);

/* PUT /v1/harmony/notes (optional ?id=<N> fallback when "id" omitted in JSON)
 * Input JSON: {"id": <N>, "subject": "...", "body": "...", "tags": "..."} */
int q4_v8_ep_handle_notes_put(q4_v8_endpoints_t *ep,
                              const char *query_str,
                              const char *req_body,
                              size_t req_len,
                              q4_v8_ep_resp_t *out);

/* DELETE /v1/harmony/notes?id=<N> (also accepts JSON {"id": <N>} fallback)
 * Performs volatile-zero RAM scrub + atomic mode-0600 journal compaction. */
int q4_v8_ep_handle_notes_delete(q4_v8_endpoints_t *ep,
                                 const char *query_str,
                                 const char *req_body,
                                 size_t req_len,
                                 q4_v8_ep_resp_t *out);

/* POST /v1/harmony/notes/query
 * Input JSON: {"query": "<en/ar text>", "top_k": 5, "max_bytes": 2048} */
int q4_v8_ep_handle_notes_query(q4_v8_endpoints_t *ep,
                                const char *req_body,
                                size_t req_len,
                                q4_v8_ep_resp_t *out);

/* POST /v1/harmony/salient/scan
 * Input JSON: {"text": "...", "max_salient_tokens": 2048, "chunk_bytes": 64,
 *              "context_len_toks": 4096, "include_compacted": false}
 * Output JSON: chunks_total, chunks_shed, shed_ratio, budget_bytes, active_spans. */
int q4_v8_ep_handle_salient_scan(q4_v8_endpoints_t *ep,
                                 const char *req_body,
                                 size_t req_len,
                                 q4_v8_ep_resp_t *out);

/* =========================================================================
 * 3. Opt-In Chat Completions Hooks (Auto-Notes & Prefill Noise Gate)
 * ========================================================================= */

bool q4_v8_ep_is_noise_gate_active(const q4_v8_endpoints_t *ep,
                                   bool has_req_hdr,
                                   bool req_hdr_val);

bool q4_v8_ep_is_auto_notes_active(const q4_v8_endpoints_t *ep,
                                   bool has_req_hdr,
                                   bool req_hdr_val);

/* Compact sustained Regime-3 random/base64/hex/log floods before NPU prefill.
 * Preserves EN/AR/Quran/Code with 0.00% false shedding and never splits UTF-8.
 * Returns:
 *   1 if >= 1 chunk was shed (*out_compacted is newly malloc'd NUL-term string)
 *   0 if 0 chunks were shed (*out_compacted == NULL; caller keeps original untouched)
 *  -1 on error */
int q4_v8_ep_compact_noise_for_prefill(q4_v8_endpoints_t *ep,
                                       const char *text,
                                       size_t text_len,
                                       char **out_compacted,
                                       size_t *out_len,
                                       uint32_t *out_chunks_shed,
                                       size_t *out_bytes_shed);

/* Query notes store for user_query and build bounded "<user_notes>...</user_notes>"
 * prompt block for chat system-prompt injection.
 * Returns:
 *   1 if >= 1 relevant note packed (*out_block is newly malloc'd NUL-term string)
 *   0 if unconfigured or 0 notes matched (*out_block == NULL, *out_len == 0)
 *  -1 on error */
int q4_v8_ep_build_notes_prompt_block(q4_v8_endpoints_t *ep,
                                      const char *user_query,
                                      size_t query_len,
                                      size_t top_k_override,
                                      size_t max_bytes_override,
                                      char **out_block,
                                      size_t *out_len);

/* =========================================================================
 * 4. Telemetry & Extended `/v1/harmony/v8-status` Merger
 * ========================================================================= */

typedef struct q4_v8_ep_stats {
    bool     tajweed_ready;
    bool     notes_configured;
    bool     notes_ready;
    uint32_t notes_count;
    bool     auto_notes_enabled;
    bool     noise_gate_enabled;
    uint64_t tajweed_requests;
    uint64_t tajweed_words_analyzed;
    uint64_t tajweed_rules_found;
    uint64_t notes_queries;
    uint64_t notes_chat_injections;
    uint64_t salient_scans;
    uint64_t noise_chunks_shed;
    uint64_t noise_bytes_shed;
    uint64_t noise_gate_compactions;
} q4_v8_ep_stats_t;

void q4_v8_endpoints_get_stats(q4_v8_endpoints_t *ep, q4_v8_ep_stats_t *out);

/* Merges V8 endpoint fields (`tajweed_ready`, `notes_ready`, `notes_count`,
 * `noise_gate_enabled`, `noise_chunks_shed`, etc.) cleanly into the base JSON
 * returned by q4_v8_orchestrator_format_status_json().
 * Returns bytes written (excluding NUL), or -1 on error / insufficient capacity. */
int q4_v8_endpoints_merge_status_json(q4_v8_endpoints_t *ep,
                                      const char *base_status_json,
                                      char *out,
                                      size_t out_cap);

/* =========================================================================
 * 5. HTTP Server Integration Accessors (implemented in src/http_server.c)
 * ========================================================================= */

struct q4_http_server;
q4_v8_endpoints_t *q4_http_v8_endpoints(struct q4_http_server *srv);
int                q4_http_v8_endpoints_init(struct q4_http_server *srv,
                                             const q4_v8_ep_cfg_t *cfg);

#ifdef __cplusplus
}
#endif

#endif /* Q4_V8_ENDPOINTS_H */
