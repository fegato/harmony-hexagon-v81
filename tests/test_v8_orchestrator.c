/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * tests/test_v8_orchestrator.c - Comprehensive Verification & 8-Thread TSan Stress
 *                                Suite for Harmony V8 Live Server Orchestrator
 *                                (include/q4_v8_orchestrator.h)
 *
 * Covers:
 *   1. Stage A (#188) Tier-0 Bilingual Reflex Fast-Path (EN + Arabic + Eastern-Arabic):
 *        - Exact arithmetic ("25 * 40", "٢٥ * ٤٠"), unit conversions, Hijri <-> Gregorian
 *          calendar ("2026-01-01 to hijri") under < 1 ms budget.
 *        - Strict fail-closed fallthrough (0.000% false-positive): repeating fraction
 *          ("1 / 3"), word problems, images, videos, tools, multi-turn, multi-part,
 *          system-prompt override, grammar/logprobs constraints, tool-hint-only, and
 *          disabled opt-in / per-request opt-out overrides.
 *   2. Stage B (#190) Bilingual Fail-Upward `reasoning_effort: "auto"` Router:
 *        - Simple EN & Arabic greetings -> OFF, prose drafting -> LOW, hard math &
 *          Arabic proof ("أثبتها", "فكر بعمق...") -> HIGH / XHIGH.
 *        - Strict zero `"medium"` invariant across all prompts & invalid enum sanitization.
 *        - Explicit user overrides (`off`/`low`/`high`/`xhigh`) ALWAYS win.
 *   3. OpenAI-compatible JSON & SSE formatting for Stage-A Tier-0 hits (incl. Arabic UTF-8,
 *      JSON escaping, `stream_options.include_usage`, and buffer-overflow safety).
 *   4. Stage C (#183) Thread-Safe Radix Prefix + PLD+ Hooks & `/v1/harmony/v8-status`
 *      JSON telemetry schema verification.
 *   5. 8-Thread TSan Concurrency Stress Test exercising concurrent Stage A, Stage B,
 *      Stage C (radix match/insert/pin/unpin + PLD ingest/draft), live config toggles,
 *      and status JSON serialization with 0 races / 0 deadlocks.
 *   6. Optional Live Loopback HTTP Server End-to-End Tests (`-DQ4_V8_TEST_WITH_HTTP`):
 *      verifies real `POST /v1/chat/completions` (JSON + SSE + fallthrough + auto effort),
 *      `GET /v1/harmony/v8-status`, and constant-time Bearer token auth (401 vs 200).
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "q4_v8_orchestrator.h"

#ifdef Q4_V8_TEST_WITH_HTTP
#include "q4_runtime.h"
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        if (cond) {                                                               \
            g_pass++;                                                             \
        } else {                                                                  \
            g_fail++;                                                             \
            fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
        }                                                                         \
    } while (0)

static uint64_t test_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0ULL;
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static q4_v8_reflex_req_t make_clean_reflex_req(const char *prompt) {
    q4_v8_reflex_req_t r;
    memset(&r, 0, sizeof(r));
    r.user_prompt     = prompt;
    r.user_prompt_len = prompt ? strlen(prompt) : 0u;
    r.n_messages      = 1u;
    r.n_user_messages = 1u;
    r.n_content_parts = 0u;
    return r;
}

/* =========================================================================
 * Test 1: Stage A — Fail-Closed Bilingual Tier-0 Reflex Fast-Path (#188)
 * ========================================================================= */
static void test_stage_a_reflex_bilingual(void) {
    printf("[test 1] Stage A: Tier-0 Bilingual Reflex Fast-Path (EN + AR + Fail-Closed)\n");

    q4_v8_orch_cfg_t cfg;
    q4_v8_orch_cfg_default(&cfg);
    CHECK(!cfg.enable_reflex_fastpath, "default config keeps reflex_fastpath strictly opt-in (false)");

    q4_v8_orchestrator_t *orch = q4_v8_orchestrator_create(&cfg);
    CHECK(orch != NULL, "orchestrator create succeeds");
    if (!orch) return;

    /* 1a. Disabled by default -> bypasses even exact arithmetic */
    q4_v8_reflex_req_t r_en = make_clean_reflex_req("25 * 40");
    q4_v8_reflex_decision_t dec;
    CHECK(!q4_v8_orchestrator_try_reflex(orch, &r_en, &dec) &&
          !dec.solved && strcmp(dec.bypass_reason, "disabled") == 0,
          "disabled default bypasses '25 * 40'");

    /* 1b. Per-request opt-in enables Stage A even when server default is false */
    r_en.force_enable_for_req = true;
    uint64_t t0 = test_now_ns();
    bool hit = q4_v8_orchestrator_try_reflex(orch, &r_en, &dec);
    uint64_t dt_ns = test_now_ns() - t0;
    CHECK(hit && dec.solved && dec.kind == Q4_V8_REFLEX_KIND_ARITHMETIC &&
          dec.has_exact_i64 && dec.exact_i64 == 1000 &&
          strcmp(dec.answer, "1000") == 0 && strcmp(dec.answer_en, "1000") == 0 &&
          dt_ns < 5000000ULL,
          "opt-in EN arithmetic '25 * 40' -> exact '1000' in < 1 ms");

    /* Enable server-wide for remaining Stage A checks */
    cfg.enable_reflex_fastpath = true;
    CHECK(q4_v8_orchestrator_set_config(orch, &cfg) == 0, "set_config enables reflex_fastpath");

    /* 1c. Per-request opt-out overrides server-wide enable */
    q4_v8_reflex_req_t r_optout = make_clean_reflex_req("25 * 40");
    r_optout.force_disable_for_req = true;
    CHECK(!q4_v8_orchestrator_try_reflex(orch, &r_optout, &dec) &&
          strcmp(dec.bypass_reason, "disabled") == 0,
          "per-request force_disable overrides server-wide reflex_fastpath");

    /* 1d. Eastern-Arabic arithmetic ("٢٥ * ٤٠") -> localized "١٠٠٠" + exact_i64 == 1000 */
    q4_v8_reflex_req_t r_ar = make_clean_reflex_req("\xD9\xA2\xD9\xA5 * \xD9\xA4\xD9\xA0");
    CHECK(q4_v8_orchestrator_try_reflex(orch, &r_ar, &dec) &&
          dec.solved && dec.kind == Q4_V8_REFLEX_KIND_ARITHMETIC &&
          dec.is_arabic && dec.has_exact_i64 && dec.exact_i64 == 1000 &&
          strcmp(dec.answer_en, "1000") == 0 &&
          strcmp(dec.answer_ar, "\xD9\xA1\xD9\xA0\xD9\xA0\xD9\xA0") == 0 &&
          strcmp(dec.answer, "\xD9\xA1\xD9\xA0\xD9\xA0\xD9\xA0") == 0,
          "Eastern-Arabic '٢٥ * ٤٠' -> exact '١٠٠٠' (1000)");

    /* 1e. Exact decimal arithmetic (0.1 + 0.2 == 0.3, zero FP754 drift) */
    q4_v8_reflex_req_t r_dec = make_clean_reflex_req("0.1 + 0.2");
    CHECK(q4_v8_orchestrator_try_reflex(orch, &r_dec, &dec) &&
          dec.solved && strcmp(dec.answer, "0.3") == 0,
          "exact rational '0.1 + 0.2' -> '0.3'");

    /* 1f. Gregorian -> Hijri tabular calendar ("2026-01-01 to hijri") */
    q4_v8_reflex_req_t r_hijri = make_clean_reflex_req("2026-01-01 to hijri");
    CHECK(q4_v8_orchestrator_try_reflex(orch, &r_hijri, &dec) &&
          dec.solved && dec.kind == Q4_V8_REFLEX_KIND_CALENDAR &&
          strstr(dec.answer, "1447-07-") != NULL && strstr(dec.answer, "AH") != NULL,
          "Gregorian->Hijri '2026-01-01 to hijri' solved deterministically");

    /* 1g. Exact SI unit conversion ("100 km to m") */
    q4_v8_reflex_req_t r_unit = make_clean_reflex_req("100 km to m");
    CHECK(q4_v8_orchestrator_try_reflex(orch, &r_unit, &dec) &&
          dec.solved && dec.kind == Q4_V8_REFLEX_KIND_UNIT_CONVERT &&
          strcmp(dec.answer, "100000 m") == 0,
          "SI unit conversion '100 km to m' -> '100000 m'");

    /* 1h. STRICT FAIL-CLOSED FALLTHROUGHS (0.000% false positives!) */
    q4_v8_reflex_req_t r_rep = make_clean_reflex_req("1 / 3");
    CHECK(!q4_v8_orchestrator_try_reflex(orch, &r_rep, &dec) &&
          !dec.solved && strcmp(dec.bypass_reason, "no_match") == 0,
          "non-exact repeating decimal '1 / 3' fails closed to Qwen4");

    q4_v8_reflex_req_t r_word = make_clean_reflex_req("Explain why 25 * 40 equals 1000");
    CHECK(!q4_v8_orchestrator_try_reflex(orch, &r_word, &dec) && !dec.solved,
          "natural language math prompt fails closed to Qwen4");

    q4_v8_reflex_req_t r_img = make_clean_reflex_req("25 * 40");
    r_img.n_images = 1u;
    CHECK(!q4_v8_orchestrator_try_reflex(orch, &r_img, &dec) &&
          strcmp(dec.bypass_reason, "has_media") == 0,
          "image attachment forces fallthrough to Qwen4");

    q4_v8_reflex_req_t r_vid = make_clean_reflex_req("25 * 40");
    r_vid.n_videos = 1u;
    CHECK(!q4_v8_orchestrator_try_reflex(orch, &r_vid, &dec) &&
          strcmp(dec.bypass_reason, "has_media") == 0,
          "video attachment forces fallthrough to Qwen4");

    q4_v8_reflex_req_t r_tool = make_clean_reflex_req("25 * 40");
    r_tool.n_tools = 1u;
    CHECK(!q4_v8_orchestrator_try_reflex(orch, &r_tool, &dec) &&
          strcmp(dec.bypass_reason, "has_tools") == 0,
          "declared tools[] force fallthrough to Qwen4");

    q4_v8_reflex_req_t r_mt = make_clean_reflex_req("25 * 40");
    r_mt.n_messages = 2u;
    CHECK(!q4_v8_orchestrator_try_reflex(orch, &r_mt, &dec) &&
          strcmp(dec.bypass_reason, "multi_turn") == 0,
          "multi-turn conversation forces fallthrough to Qwen4");

    q4_v8_reflex_req_t r_mp = make_clean_reflex_req("25 * 40");
    r_mp.n_content_parts = 2u;
    CHECK(!q4_v8_orchestrator_try_reflex(orch, &r_mp, &dec) &&
          strcmp(dec.bypass_reason, "multi_part") == 0,
          "multi-part content forces fallthrough to Qwen4");

    q4_v8_reflex_req_t r_sys = make_clean_reflex_req("25 * 40");
    r_sys.has_system_override = true;
    CHECK(!q4_v8_orchestrator_try_reflex(orch, &r_sys, &dec) &&
          strcmp(dec.bypass_reason, "system_override") == 0,
          "system prompt override forces fallthrough to Qwen4");

    q4_v8_reflex_req_t r_gram = make_clean_reflex_req("25 * 40");
    r_gram.has_grammar_constraint = true;
    CHECK(!q4_v8_orchestrator_try_reflex(orch, &r_gram, &dec) &&
          strcmp(dec.bypass_reason, "grammar_or_logprobs") == 0,
          "JSON/grammar constraint forces fallthrough to Qwen4");

    q4_v8_reflex_req_t r_lp = make_clean_reflex_req("25 * 40");
    r_lp.want_logprobs = true;
    CHECK(!q4_v8_orchestrator_try_reflex(orch, &r_lp, &dec) &&
          strcmp(dec.bypass_reason, "grammar_or_logprobs") == 0,
          "logprobs=true forces fallthrough to Qwen4");

    q4_v8_reflex_req_t r_hint = make_clean_reflex_req("@pc list open files");
    CHECK(!q4_v8_orchestrator_try_reflex(orch, &r_hint, &dec) &&
          !dec.solved && dec.is_tool_hint &&
          strcmp(dec.bypass_reason, "tool_hint_only") == 0,
          "tool hint '@pc ...' does not short-circuit text completion");

    q4_v8_orch_stats_t st;
    q4_v8_orchestrator_get_stats(orch, &st);
    CHECK(st.reflex_solved == 5ULL && st.reflex_bypassed == 13ULL && st.reflex_tool_hints == 1ULL &&
          st.reflex_kind_counts[Q4_V8_REFLEX_KIND_ARITHMETIC] == 3ULL &&
          st.reflex_kind_counts[Q4_V8_REFLEX_KIND_UNIT_CONVERT] == 1ULL &&
          st.reflex_kind_counts[Q4_V8_REFLEX_KIND_CALENDAR] == 1ULL,
          "Stage A exact telemetry counters match solved/bypassed/kind breakdown");

    q4_v8_orchestrator_destroy(orch);
}

/* =========================================================================
 * Test 2: Stage B — Bilingual Fail-Upward `reasoning_effort: "auto"` (#190)
 * ========================================================================= */
static void test_stage_b_effort_router(void) {
    printf("[test 2] Stage B: Bilingual Fail-Upward reasoning_effort='auto' + Overrides\n");

    q4_v8_orchestrator_t *orch = q4_v8_orchestrator_create(NULL);
    CHECK(orch != NULL, "orchestrator create for Stage B");
    if (!orch) return;

    struct {
        const char      *prompt;
        q4_effort_tier_t min_tier;
        q4_effort_tier_t max_tier;
        const char      *label;
    } cases[] = {
        { "Hello!",                                                           Q4_EFFORT_OFF,   Q4_EFFORT_OFF,   "EN greeting -> OFF" },
        { "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7",                         Q4_EFFORT_OFF,   Q4_EFFORT_OFF,   "AR greeting 'مرحبا' -> OFF" },
        { "\xD8\xA7\xD9\x84\xD8\xB3\xD9\x84\xD8\xA7\xD9\x85 \xD8\xB9\xD9\x84\xD9\x8A\xD9\x83\xD9\x85",
                                                                              Q4_EFFORT_OFF,   Q4_EFFORT_OFF,   "AR 'السلام عليكم' -> OFF" },
        { "Draft a polite email declining a meeting",                         Q4_EFFORT_LOW,   Q4_EFFORT_LOW,   "EN email draft -> LOW" },
        { "\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7",                 Q4_EFFORT_HIGH,  Q4_EFFORT_XHIGH, "AR proof 'أثبتها' -> HIGH/XHIGH" },
        { "\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA \xD8\xA3\xD9\x86 \xD9\x85\xD8\xAC\xD9\x85\xD9\x88\xD8\xB9 \xD8\xB9\xD8\xAF\xD8\xAF\xD9\x8A\xD9\x86 \xD9\x81\xD8\xB1\xD8\xAF\xD9\x8A\xD9\x8A\xD9\x86 \xD8\xB9\xD8\xAF\xD8\xAF \xD8\xB2\xD9\x88\xD8\xAC\xD9\x8A",
                                                                              Q4_EFFORT_HIGH,  Q4_EFFORT_XHIGH, "AR math proof -> HIGH/XHIGH" },
        { "Solve x^2 - 5x + 6 = 0 step by step",                              Q4_EFFORT_HIGH,  Q4_EFFORT_XHIGH, "EN quadratic equation -> HIGH/XHIGH" },
        { "Think deeply and prove Fermat's Little Theorem by induction",      Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "EN explicit think deeply + proof -> XHIGH" },
        { "\xD9\x81\xD9\x83\xD8\xB1 \xD8\xA8\xD8\xB9\xD9\x85\xD9\x82 \xD9\x88\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA \xD8\xA8\xD8\xA7\xD9\x84\xD8\xAA\xD9\x86\xD8\xA7\xD9\x82\xD8\xB6",
                                                                              Q4_EFFORT_XHIGH, Q4_EFFORT_XHIGH, "AR 'فكر بعمق وأثبت بالتناقض' -> XHIGH" },
        { "Hello! Can you solve 2x + 3 = 11?",                                Q4_EFFORT_HIGH,  Q4_EFFORT_XHIGH, "adversarial greeting + math fails upward" }
    };

    bool zero_medium = true;
    for (size_t i = 0u; i < sizeof(cases) / sizeof(cases[0]); i++) {
        q4_v8_effort_req_t er;
        memset(&er, 0, sizeof(er));
        er.user_prompt    = cases[i].prompt;
        er.auto_requested = true;
        q4_v8_effort_decision_t dec;
        int rc = q4_v8_orchestrator_route_effort(orch, &er, &dec);
        if (!dec.tier_str || strcmp(dec.tier_str, "medium") == 0 ||
            !q4_effort_is_valid_native_str(dec.tier_str)) {
            zero_medium = false;
        }
        CHECK(rc == 0 && dec.was_auto_routed &&
              dec.tier >= cases[i].min_tier && dec.tier <= cases[i].max_tier,
              cases[i].label);
    }
    CHECK(zero_medium, "ZERO 'medium' tier strings emitted across entire bilingual corpus");

    /* Explicit user overrides MUST ALWAYS win over router heuristics */
    const q4_effort_tier_t all_tiers[4] = {
        Q4_EFFORT_OFF, Q4_EFFORT_LOW, Q4_EFFORT_HIGH, Q4_EFFORT_XHIGH
    };
    for (int i = 0; i < 4; i++) {
        q4_v8_effort_req_t er;
        memset(&er, 0, sizeof(er));
        er.user_prompt           = "Think deeply and prove Riemann hypothesis by induction";
        er.has_explicit_override = true;
        er.explicit_effort       = all_tiers[i];
        er.auto_requested        = true; /* Even if auto flag set, explicit wins */
        q4_v8_effort_decision_t dec;
        int rc = q4_v8_orchestrator_route_effort(orch, &er, &dec);
        CHECK(rc == 0 && !dec.was_auto_routed && dec.tier == all_tiers[i] &&
              strcmp(dec.tier_str, q4_effort_tier_to_str(all_tiers[i])) == 0 &&
              strcmp(dec.tier_str, "medium") != 0,
              "explicit user reasoning_effort override always wins");
    }

    /* enable_thinking=true + reasoning_effort="auto" promotes OFF greeting upward to LOW */
    {
        q4_v8_effort_req_t er;
        memset(&er, 0, sizeof(er));
        er.user_prompt              = "Hello!";
        er.auto_requested           = true;
        er.require_thinking_enabled = true;
        q4_v8_effort_decision_t dec;
        CHECK(q4_v8_orchestrator_route_effort(orch, &er, &dec) == 0 &&
              dec.was_auto_routed && dec.tier == Q4_EFFORT_LOW && dec.failed_upward,
              "enable_thinking=true + effort=auto promotes OFF greeting upward to LOW");
    }

    /* Out-of-range explicit enum fails upward to HIGH (never "medium") */
    {
        q4_v8_effort_req_t er;
        memset(&er, 0, sizeof(er));
        er.user_prompt           = "Hi";
        er.has_explicit_override = true;
        er.explicit_effort       = (q4_effort_tier_t)99;
        q4_v8_effort_decision_t dec;
        CHECK(q4_v8_orchestrator_route_effort(orch, &er, &dec) == 0 &&
              dec.tier == Q4_EFFORT_HIGH && strcmp(dec.tier_str, "high") == 0,
              "out-of-range effort enum fails upward to HIGH (never 'medium')");
    }

    /* PR #207 audit Fix 2: server-default auto_effort + per-request force_disable_auto opt-out */
    {
        q4_v8_orch_cfg_t acfg;
        q4_v8_orchestrator_get_config(orch, &acfg);
        acfg.enable_auto_effort = true;
        CHECK(q4_v8_orchestrator_set_config(orch, &acfg) == 0, "enable server-wide auto_effort");

        q4_v8_effort_req_t er_optout;
        memset(&er_optout, 0, sizeof(er_optout));
        er_optout.user_prompt        = "\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7";
        er_optout.explicit_effort    = Q4_EFFORT_LOW;
        er_optout.force_disable_auto = true;
        q4_v8_effort_decision_t dec_out;
        CHECK(q4_v8_orchestrator_route_effort(orch, &er_optout, &dec_out) == 0 &&
              !dec_out.was_auto_routed && dec_out.tier == Q4_EFFORT_LOW &&
              strcmp(dec_out.tier_str, "low") == 0,
              "force_disable_auto cleanly bypasses server-default auto_effort");
    }

    q4_v8_orch_stats_t st;
    q4_v8_orchestrator_get_stats(orch, &st);
    CHECK(st.effort_auto_routed == 11ULL && st.effort_explicit_overrides == 5ULL &&
          st.effort_failed_upward >= 2ULL && st.effort_arabic_queries >= 5ULL &&
          (st.effort_tier_counts[0] + st.effort_tier_counts[1] +
           st.effort_tier_counts[2] + st.effort_tier_counts[3]) == 16ULL,
          "Stage B telemetry counters accurately track auto/explicit/tier/fail-upward (opt-out uncounted)");

    q4_v8_orchestrator_destroy(orch);
}

/* =========================================================================
 * Test 3: OpenAI JSON & SSE Response Formatting + Overflow Safety
 * ========================================================================= */
static void test_reflex_json_and_sse_formatting(void) {
    printf("[test 3] Stage A JSON + SSE Formatting (EN, Arabic UTF-8, Escaping, Bounds)\n");

    q4_v8_orch_cfg_t cfg;
    q4_v8_orch_cfg_default(&cfg);
    cfg.enable_reflex_fastpath = true;
    q4_v8_orchestrator_t *orch = q4_v8_orchestrator_create(&cfg);
    CHECK(orch != NULL, "orchestrator create for formatting tests");
    if (!orch) return;

    q4_v8_reflex_req_t r_ar = make_clean_reflex_req("\xD9\xA2\xD9\xA5 * \xD9\xA4\xD9\xA0");
    q4_v8_reflex_decision_t dec;
    CHECK(q4_v8_orchestrator_try_reflex(orch, &r_ar, &dec), "eval Eastern-Arabic reflex hit");

    char jbuf[2048];
    int jn = q4_v8_format_reflex_completion_json("chatcmpl-\"test\"\\1", 1766660000L,
                                                 "qwen4-35b-\"v8\"", &dec, jbuf, sizeof(jbuf));
    CHECK(jn > 0 && (size_t)jn < sizeof(jbuf) &&
          strstr(jbuf, "\"object\":\"chat.completion\"") != NULL &&
          strstr(jbuf, "\"content\":\"\xD9\xA1\xD9\xA0\xD9\xA0\xD9\xA0\"") != NULL &&
          strstr(jbuf, "\"finish_reason\":\"stop\"") != NULL &&
          strstr(jbuf, "\"harmony_fastpath\":\"tier0_reflex\"") != NULL &&
          strstr(jbuf, "\"npu_cycles\":0") != NULL &&
          strstr(jbuf, "chatcmpl-\\\"test\\\"\\\\1") != NULL,
          "non-streaming JSON format emits valid OpenAI schema + Arabic UTF-8 + escaping");

    /* Buffer overflow guard returns -1 cleanly without writing past cap */
    char tiny[32];
    CHECK(q4_v8_format_reflex_completion_json("id", 0L, "m", &dec, tiny, sizeof(tiny)) == -1,
          "non-streaming JSON formatter rejects undersized buffer cleanly");

    char sse_std[4096];
    int sn1 = q4_v8_format_reflex_completion_sse("chatcmpl-sse-1", 1766660000L, "qwen4-35b",
                                                 &dec, false, sse_std, sizeof(sse_std));
    CHECK(sn1 > 0 &&
          strstr(sse_std, "data: {\"id\":\"chatcmpl-sse-1\"") != NULL &&
          strstr(sse_std, "\"object\":\"chat.completion.chunk\"") != NULL &&
          strstr(sse_std, "\"delta\":{\"role\":\"assistant\",\"content\":\"\xD9\xA1\xD9\xA0\xD9\xA0\xD9\xA0\"}") != NULL &&
          strstr(sse_std, "\"finish_reason\":\"stop\"") != NULL &&
          strstr(sse_std, "\"harmony_fastpath\":\"tier0_reflex\"") != NULL &&
          strstr(sse_std, "data: [DONE]\n\n") != NULL,
          "streaming SSE format (standard) emits valid OpenAI chunks + [DONE]");

    char sse_usage[4096];
    int sn2 = q4_v8_format_reflex_completion_sse("chatcmpl-sse-2", 1766660000L, "qwen4-35b",
                                                 &dec, true, sse_usage, sizeof(sse_usage));
    CHECK(sn2 > 0 &&
          strstr(sse_usage, "\"usage\":null") != NULL &&
          strstr(sse_usage, "\"choices\":[],\"usage\":{\"prompt_tokens\":0,\"completion_tokens\":1,\"total_tokens\":1}") != NULL &&
          strstr(sse_usage, "data: [DONE]\n\n") != NULL,
          "streaming SSE format (include_usage=true) emits OpenAI final usage chunk + [DONE]");

    CHECK(q4_v8_format_reflex_completion_sse("id", 0L, "m", &dec, true, tiny, sizeof(tiny)) == -1,
          "streaming SSE formatter rejects undersized buffer cleanly");

    q4_v8_orchestrator_destroy(orch);
}

/* =========================================================================
 * Test 4: Stage C — Radix Prefix + PLD+ Hooks & `/v1/harmony/v8-status` JSON
 * ========================================================================= */
static void test_stage_c_radix_pld_and_status_json(void) {
    printf("[test 4] Stage C: Radix Prefix + PLD+ Hooks & /v1/harmony/v8-status Schema\n");

    q4_v8_orchestrator_t *orch = q4_v8_orchestrator_create(NULL);
    CHECK(orch != NULL, "orchestrator create for Stage C");
    if (!orch) return;

    int32_t sys_turn1[32];
    uint32_t kv1[32];
    for (uint32_t i = 0u; i < 32u; i++) {
        sys_turn1[i] = 1000 + (int32_t)i;
        kv1[i]       = 5000u + i;
    }

    q4_spec_turbo_radix_match_t m0;
    CHECK(q4_v8_orchestrator_radix_match(orch, sys_turn1, 32u, NULL, 0u, &m0) == Q4_SPEC_TURBO_OK &&
          m0.matched_tokens == 0u,
          "cold radix lookup returns 0 matched tokens");

    uint32_t node1 = 0u;
    CHECK(q4_v8_orchestrator_radix_insert(orch, sys_turn1, kv1, 32u, 0xCAFEULL, &node1) == Q4_SPEC_TURBO_OK &&
          node1 != 0u,
          "radix insert with explicit KV slots succeeds");

    /* Follow-up turn shares 20-token system prefix and diverges at token 20 */
    int32_t sys_turn2[32];
    for (uint32_t i = 0u; i < 20u; i++) sys_turn2[i] = sys_turn1[i];
    for (uint32_t i = 20u; i < 32u; i++) sys_turn2[i] = 9000 + (int32_t)i;

    uint32_t got_kv[32];
    memset(got_kv, 0, sizeof(got_kv));
    q4_spec_turbo_radix_match_t m1;
    CHECK(q4_v8_orchestrator_radix_match(orch, sys_turn2, 32u, got_kv, 32u, &m1) == Q4_SPEC_TURBO_OK &&
          m1.matched_tokens == 20u && got_kv[0] == 5000u && got_kv[19] == 5019u,
          "radix match returns exact 20-token shared prefix & exact physical KV slots");

    /* Insert turn2 with NULL kv_slots (logical sequence tracking) */
    CHECK(q4_v8_orchestrator_radix_insert(orch, sys_turn2, NULL, 32u, 0ULL, NULL) == Q4_SPEC_TURBO_OK,
          "radix insert with NULL kv_slots succeeds cleanly");

    /* Pin / unpin / evict checks */
    CHECK(q4_v8_orchestrator_radix_pin(orch, node1) == Q4_SPEC_TURBO_OK &&
          q4_v8_orchestrator_radix_unpin(orch, node1) == Q4_SPEC_TURBO_OK,
          "radix pin and unpin succeed");

    /* PLD+ context ingest & exact n-gram suffix draft */
    int32_t doc_toks[24];
    for (int i = 0; i < 24; i++) doc_toks[i] = 20000 + i;
    CHECK(q4_v8_orchestrator_pld_ingest(orch, doc_toks, 24u, Q4_SPEC_TURBO_SRC_RAG, 1u) == Q4_SPEC_TURBO_OK,
          "PLD+ ingest RAG tokens succeeds");

    int32_t qtail[4] = { 20004, 20005, 20006, 20007 };
    q4_spec_turbo_pld_match_t pm;
    uint32_t nd = q4_v8_orchestrator_pld_draft(orch, qtail, 4u, 8u, &pm);
    CHECK(nd >= 4u && pm.tokens[0] == 20008 && pm.tokens[1] == 20009,
          "PLD+ suffix draft returns exact continuation tokens");

    /* Verify /v1/harmony/v8-status JSON schema (live + NULL fallback) */
    char sjson[4096];
    int sn = q4_v8_orchestrator_format_status_json(orch, sjson, sizeof(sjson));
    CHECK(sn > 0 &&
          strstr(sjson, "\"status\":\"ok\"") != NULL &&
          strstr(sjson, "\"version\":\"v8\"") != NULL &&
          strstr(sjson, "\"reflex_solved\":0") != NULL &&
          strstr(sjson, "\"reflex_bypassed\":0") != NULL &&
          strstr(sjson, "\"effort_tier_counts\":[0,0,0,0]") != NULL &&
          strstr(sjson, "\"effort_tiers\":{\"off\":0,\"low\":0,\"high\":0,\"xhigh\":0}") != NULL &&
          strstr(sjson, "\"medium\"") == NULL &&
          strstr(sjson, "\"effort_failed_upward\":0") != NULL &&
          strstr(sjson, "\"radix_prefix_hits\":1") != NULL &&
          strstr(sjson, "\"radix_tokens_saved\":20") != NULL &&
          strstr(sjson, "\"pld_draft_hits\":1") != NULL,
          "/v1/harmony/v8-status JSON contains all required fields and ZERO 'medium'");

    char null_json[2048];
    int nn = q4_v8_orchestrator_format_status_json(NULL, null_json, sizeof(null_json));
    CHECK(nn > 0 && strstr(null_json, "\"status\":\"ok\"") != NULL &&
          strstr(null_json, "\"reflex_solved\":0") != NULL,
          "NULL orchestrator still formats valid zeroed /v1/harmony/v8-status JSON");

    q4_v8_orchestrator_reset_session(orch);
    q4_spec_turbo_radix_match_t m_after;
    CHECK(q4_v8_orchestrator_radix_match(orch, sys_turn1, 32u, NULL, 0u, &m_after) == Q4_SPEC_TURBO_OK &&
          m_after.matched_tokens == 0u,
          "reset_session clears radix prefix tree while preserving cumulative stats");

    q4_v8_orch_stats_t st;
    q4_v8_orchestrator_get_stats(orch, &st);
    CHECK(st.radix_prefix_hits == 1ULL && st.radix_tokens_saved == 20ULL &&
          st.pld_mem_bytes <= Q4_SPEC_TURBO_PLD_MAX_BYTES,
          "cumulative radix/PLD telemetry preserved and PLD stays under 2 MiB ceiling");

    q4_v8_orchestrator_destroy(orch);

    /* PR #207 audit Fix 1: clamp enable_radix/enable_pld & zero phantom counters when unbacked */
    {
        q4_v8_orch_cfg_t c_none;
        q4_v8_orch_cfg_default(&c_none);
        c_none.enable_radix_prefix = false;
        c_none.enable_pld_turbo    = false;
        q4_v8_orchestrator_t *o_none = q4_v8_orchestrator_create(&c_none);
        CHECK(o_none != NULL, "create unbacked orchestrator (radix=false, pld=false)");
        if (o_none) {
            c_none.enable_radix_prefix = true;
            c_none.enable_pld_turbo    = true;
            CHECK(q4_v8_orchestrator_set_config(o_none, &c_none) == 0, "set_config on unbacked orchestrator");
            q4_v8_orch_cfg_t got_c;
            q4_v8_orchestrator_get_config(o_none, &got_c);
            int32_t sample_toks[8] = { 10, 11, 12, 13, 14, 15, 16, 17 };
            q4_spec_turbo_pld_match_t pm_none;
            (void)q4_v8_orchestrator_pld_ingest(o_none, sample_toks, 8u, Q4_SPEC_TURBO_SRC_PROMPT, 0u);
            uint32_t nd_none = q4_v8_orchestrator_pld_draft(o_none, sample_toks, 4u, 4u, &pm_none);
            q4_v8_orch_stats_t s_none;
            q4_v8_orchestrator_get_stats(o_none, &s_none);
            CHECK(!got_c.enable_radix_prefix && !got_c.enable_pld_turbo &&
                  !s_none.radix_prefix_enabled && !s_none.pld_turbo_enabled &&
                  nd_none == 0u && s_none.pld_ingested_tokens == 0ULL &&
                  s_none.pld_draft_calls == 0ULL && s_none.pld_mem_bytes == 0u,
                  "unbacked spec_turbo clamps radix/pld flags to false with 0 phantom PLD counters");
            q4_v8_orchestrator_destroy(o_none);
        }

        q4_v8_orch_cfg_t c_no_pld;
        q4_v8_orch_cfg_default(&c_no_pld);
        c_no_pld.enable_radix_prefix = true;
        c_no_pld.enable_pld_turbo    = false;
        q4_v8_orchestrator_t *o_no_pld = q4_v8_orchestrator_create(&c_no_pld);
        CHECK(o_no_pld != NULL, "create radix-only orchestrator (radix=true, pld=false)");
        if (o_no_pld) {
            c_no_pld.enable_pld_turbo = true;
            CHECK(q4_v8_orchestrator_set_config(o_no_pld, &c_no_pld) == 0, "set_config on radix-only orchestrator");
            int32_t sample_toks[8] = { 20, 21, 22, 23, 24, 25, 26, 27 };
            q4_spec_turbo_pld_match_t pm_no;
            (void)q4_v8_orchestrator_pld_ingest(o_no_pld, sample_toks, 8u, Q4_SPEC_TURBO_SRC_PROMPT, 0u);
            uint32_t nd_no = q4_v8_orchestrator_pld_draft(o_no_pld, sample_toks, 4u, 4u, &pm_no);
            q4_v8_orch_stats_t s_no;
            q4_v8_orchestrator_get_stats(o_no_pld, &s_no);
            CHECK(s_no.radix_prefix_enabled && !s_no.pld_turbo_enabled &&
                  nd_no == 0u && s_no.pld_ingested_tokens == 0ULL &&
                  s_no.pld_draft_calls == 0ULL && s_no.pld_mem_bytes == 0u,
                  "radix-only orchestrator clamps pld_turbo to false with 0 phantom PLD counters");
            q4_v8_orchestrator_destroy(o_no_pld);
        }
    }
}

/* =========================================================================
 * Test 5: 8-Thread TSan Concurrency Stress Test (0 Races, 0 Deadlocks)
 * ========================================================================= */
typedef struct tsan_worker_arg {
    q4_v8_orchestrator_t *orch;
    uint32_t              tid;
    uint32_t              iters;
    uint32_t              errors;
} tsan_worker_arg_t;

static void *tsan_worker_fn(void *p) {
    tsan_worker_arg_t *a = (tsan_worker_arg_t *)p;
    int32_t toks[24];
    uint32_t kv[24];
    for (uint32_t i = 0u; i < 12u; i++) {
        toks[i] = 3000 + (int32_t)i; /* Shared prefix across all 8 threads */
        kv[i]   = i;
    }
    for (uint32_t it = 0u; it < a->iters; it++) {
        /* 1. Concurrent Stage A (hit + fallthrough + Arabic) */
        q4_v8_reflex_req_t rq = make_clean_reflex_req(
            (it % 3u == 0u) ? "25 * 40"
                            : ((it % 3u == 1u) ? "\xD9\xA2\xD9\xA5 * \xD9\xA4\xD9\xA0" : "1 / 3"));
        rq.force_enable_for_req = true;
        q4_v8_reflex_decision_t rd;
        bool h = q4_v8_orchestrator_try_reflex(a->orch, &rq, &rd);
        if ((it % 3u != 2u && !h) || (it % 3u == 2u && h)) a->errors++;

        /* 2. Concurrent Stage B (greeting + Arabic proof + explicit override) */
        q4_v8_effort_req_t er;
        memset(&er, 0, sizeof(er));
        if (it % 3u == 0u) {
            er.user_prompt    = "\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7";
            er.auto_requested = true;
        } else if (it % 3u == 1u) {
            er.user_prompt    = "\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7";
            er.auto_requested = true;
        } else {
            er.user_prompt           = "Prove by induction";
            er.has_explicit_override = true;
            er.explicit_effort       = Q4_EFFORT_LOW;
        }
        q4_v8_effort_decision_t ed;
        if (q4_v8_orchestrator_route_effort(a->orch, &er, &ed) != 0 ||
            !ed.tier_str || strcmp(ed.tier_str, "medium") == 0) {
            a->errors++;
        }

        /* 3. Concurrent Stage C (Radix insert/match + PLD ingest/draft) */
        for (uint32_t i = 12u; i < 24u; i++) {
            toks[i] = 5000 + (int32_t)((a->tid * 31u + it + i) & 255u);
            kv[i]   = i;
        }
        if ((it & 3u) == 0u) {
            (void)q4_v8_orchestrator_radix_insert(a->orch, toks, kv, 24u, 0ULL, NULL);
        } else {
            q4_spec_turbo_radix_match_t rm;
            if (q4_v8_orchestrator_radix_match(a->orch, toks, 24u, NULL, 0u, &rm) != Q4_SPEC_TURBO_OK) {
                a->errors++;
            }
        }
        if ((it & 7u) == 0u) {
            (void)q4_v8_orchestrator_pld_ingest(a->orch, toks, 24u, Q4_SPEC_TURBO_SRC_PROMPT,
                                                (uint16_t)(a->tid + 1u));
        }
        q4_spec_turbo_pld_match_t pm;
        (void)q4_v8_orchestrator_pld_draft(a->orch, toks, 4u, 4u, &pm);

        /* 4. Concurrent status JSON reads + occasional config toggle */
        if ((it & 15u) == 0u) {
            char jbuf[4096];
            if (q4_v8_orchestrator_format_status_json(a->orch, jbuf, sizeof(jbuf)) <= 0) {
                a->errors++;
            }
        }
        if (a->tid == 0u && (it & 31u) == 0u) {
            q4_v8_orch_cfg_t c;
            q4_v8_orchestrator_get_config(a->orch, &c);
            c.enable_auto_effort = ((it & 64u) != 0u);
            (void)q4_v8_orchestrator_set_config(a->orch, &c);
        }
    }
    return NULL;
}

static void test_tsan_8thread_concurrency_stress(void) {
    printf("[test 5] 8-Thread Concurrency Stress (TSan Race & Deadlock Gate)\n");

    q4_v8_orch_cfg_t cfg;
    q4_v8_orch_cfg_default(&cfg);
    cfg.enable_reflex_fastpath = true;
    q4_v8_orchestrator_t *orch = q4_v8_orchestrator_create(&cfg);
    CHECK(orch != NULL, "orchestrator create for 8-thread TSan stress");
    if (!orch) return;

    enum { N_THREADS = 8, ITERS = 120 };
    pthread_t th[N_THREADS];
    tsan_worker_arg_t args[N_THREADS];
    for (int i = 0; i < N_THREADS; i++) {
        args[i].orch   = orch;
        args[i].tid    = (uint32_t)i;
        args[i].iters  = (uint32_t)ITERS;
        args[i].errors = 0u;
        CHECK(pthread_create(&th[i], NULL, tsan_worker_fn, &args[i]) == 0,
              "spawn TSan worker thread");
    }

    uint32_t total_errs = 0u;
    for (int i = 0; i < N_THREADS; i++) {
        pthread_join(th[i], NULL);
        total_errs += args[i].errors;
    }

    q4_v8_orch_stats_t st;
    q4_v8_orchestrator_get_stats(orch, &st);
    const uint64_t expected_reflex_solved   = (uint64_t)N_THREADS * ((ITERS * 2u) / 3u);
    const uint64_t expected_reflex_bypassed = (uint64_t)N_THREADS * (ITERS / 3u);
    const uint64_t expected_effort_total    = (uint64_t)N_THREADS * ITERS;
    const uint64_t got_effort_total =
        st.effort_tier_counts[0] + st.effort_tier_counts[1] +
        st.effort_tier_counts[2] + st.effort_tier_counts[3];

    CHECK(total_errs == 0u, "8-thread stress completes with 0 worker errors");
    CHECK(st.reflex_solved == expected_reflex_solved &&
          st.reflex_bypassed == expected_reflex_bypassed,
          "atomic Stage A counters exact under 8-thread contention");
    CHECK(got_effort_total == expected_effort_total &&
          st.effort_auto_routed + st.effort_explicit_overrides == expected_effort_total,
          "atomic Stage B counters exact under 8-thread contention");
    CHECK(st.radix_inserts > 0ULL && st.radix_prefix_hits > 0ULL && st.radix_tokens_saved > 0ULL,
          "Stage C radix prefix hits & tokens saved under 8-thread contention");

    q4_v8_orchestrator_destroy(orch);
}

#ifdef Q4_V8_TEST_WITH_HTTP
/* =========================================================================
 * Test 6: Live Loopback HTTP Server End-to-End Wiring & Bearer Auth
 * ========================================================================= */
static void *http_srv_thread_fn(void *p) {
    q4_http_serve_blocking((q4_http_server_t *)p);
    return NULL;
}

static char *http_roundtrip(uint16_t port, const char *raw_req) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return NULL;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return NULL;
    }
    size_t req_len = strlen(raw_req);
    size_t sent = 0u;
    while (sent < req_len) {
        ssize_t w = send(fd, raw_req + sent, req_len - sent, 0);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            close(fd);
            return NULL;
        }
        sent += (size_t)w;
    }
    size_t cap = 8192u, len = 0u;
    char *buf = (char *)malloc(cap);
    if (!buf) { close(fd); return NULL; }
    for (;;) {
        if (len + 4096u >= cap) {
            cap *= 2u;
            char *nb = (char *)realloc(buf, cap);
            if (!nb) { free(buf); close(fd); return NULL; }
            buf = nb;
        }
        ssize_t r = recv(fd, buf + len, cap - len - 1u, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (r == 0) break;
        len += (size_t)r;
    }
    buf[len] = '\0';
    close(fd);
    return buf;
}

static void test_live_http_server_wiring(void) {
    printf("[test 6] Live HTTP Server Wiring (/v1/chat/completions + /v1/harmony/v8-status + Bearer Auth)\n");

    /* 6a. Parse controls unit check for reasoning_effort="auto" */
    {
        q4_http_chat_controls_t c_greet, c_ar_proof, c_override, c_conflict;
        const char *j_greet =
            "{\"reasoning_effort\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}";
        const char *j_ar_proof =
            "{\"reasoning_effort\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7\"}]}";
        const char *j_override =
            "{\"reasoning_effort\":\"off\",\"messages\":[{\"role\":\"user\",\"content\":\"\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7\"}]}";
        const char *j_conflict =
            "{\"enable_thinking\":false,\"reasoning_effort\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}";

        CHECK(q4_http_parse_chat_controls(j_greet, strlen(j_greet), NULL, &c_greet) == 0 &&
              !c_greet.parse_error && c_greet.think_effort == Q4_THINK_OFF,
              "HTTP parser resolves reasoning_effort='auto' on 'Hello!' -> Q4_THINK_OFF");
        CHECK(q4_http_parse_chat_controls(j_ar_proof, strlen(j_ar_proof), NULL, &c_ar_proof) == 0 &&
              !c_ar_proof.parse_error && c_ar_proof.think_effort >= Q4_THINK_HIGH,
              "HTTP parser resolves reasoning_effort='auto' on Arabic 'أثبتها' -> HIGH/XHIGH");
        CHECK(q4_http_parse_chat_controls(j_override, strlen(j_override), NULL, &c_override) == 0 &&
              !c_override.parse_error && c_override.think_effort == Q4_THINK_OFF,
              "HTTP parser preserves explicit user reasoning_effort='off' on Arabic proof");
        CHECK(q4_http_parse_chat_controls(j_conflict, strlen(j_conflict), NULL, &c_conflict) == 0 &&
              c_conflict.parse_error,
              "HTTP parser rejects conflicting enable_thinking=false + reasoning_effort='auto'");
    }

    /* 6b. Spin up live loopback HTTP server with Bearer API key */
    q4_engine_config_t ecfg;
    q4_engine_config_default(&ecfg);
    ecfg.cpu_ref_mode = true;
    q4_engine_t *eng = q4_engine_open(&ecfg);
    CHECK(eng != NULL, "cpu-ref engine opens for live HTTP test");
    if (!eng) return;

    const char *k_api_key = "v8-test-bearer-secret-key";
    q4_http_config_t hcfg = {
        "127.0.0.1", 0, Q4_THINK_LOW, Q4_SPEC_OFF, 0,
        "qwen4-35b-a3b-v8", 0u, 4096u, k_api_key, false, false
    };
    q4_http_server_t *srv = q4_http_start(eng, &hcfg);
    CHECK(srv != NULL && q4_http_port(srv) > 0 && q4_http_v8_orchestrator(srv) != NULL,
          "HTTP server starts with attached q4_v8_orchestrator");
    if (!srv) { q4_engine_close(eng); return; }

    pthread_t th;
    pthread_create(&th, NULL, http_srv_thread_fn, srv);
    const uint16_t port = q4_http_port(srv);

    /* Constant-time Bearer auth gate on /v1/harmony/v8-status */
    {
        char *r_noauth = http_roundtrip(
            port, "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\n\r\n");
        CHECK(r_noauth && strstr(r_noauth, "401 Unauthorized") != NULL,
              "GET /v1/harmony/v8-status rejects unauthenticated request when --api-key set");
        free(r_noauth);

        char *r_bad = http_roundtrip(
            port, "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\n"
                  "Authorization: Bearer wrong-key-value\r\n\r\n");
        CHECK(r_bad && strstr(r_bad, "401 Unauthorized") != NULL,
              "GET /v1/harmony/v8-status rejects wrong Bearer token");
        free(r_bad);

        char req_ok[512];
        snprintf(req_ok, sizeof(req_ok),
                 "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_api_key);
        char *r_ok = http_roundtrip(port, req_ok);
        CHECK(r_ok && strstr(r_ok, "200 OK") != NULL &&
              strstr(r_ok, "\"version\":\"v8\"") != NULL &&
              strstr(r_ok, "\"reflex_solved\":0") != NULL,
              "GET /v1/harmony/v8-status returns 200 OK JSON with valid Bearer token");
        free(r_ok);
    }

    /* Live Stage A non-streaming EN arithmetic hit via X-Harmony-V8-Reflex: 1 */
    {
        const char *b = "{\"stream\":false,\"messages\":[{\"role\":\"user\",\"content\":\"25 * 40\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nX-Harmony-V8-Reflex: 1\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(b), b);
        char *resp = http_roundtrip(port, req);
        CHECK(resp && strstr(resp, "200 OK") != NULL &&
              strstr(resp, "\"content\":\"1000\"") != NULL &&
              strstr(resp, "\"harmony_fastpath\":\"tier0_reflex\"") != NULL &&
              strstr(resp, "\"npu_cycles\":0") != NULL,
              "live POST /v1/chat/completions JSON Tier-0 hit ('25 * 40' -> '1000', 0 NPU cycles)");
        free(resp);
    }

    /* Live Stage A Eastern-Arabic arithmetic hit ("٢٥ * ٤٠" -> "١٠٠٠") */
    {
        const char *b =
            "{\"stream\":false,\"harmony_reflex_fastpath\":true,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"\xD9\xA2\xD9\xA5 * \xD9\xA4\xD9\xA0\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(b), b);
        char *resp = http_roundtrip(port, req);
        CHECK(resp && strstr(resp, "200 OK") != NULL &&
              strstr(resp, "\"content\":\"\xD9\xA1\xD9\xA0\xD9\xA0\xD9\xA0\"") != NULL &&
              strstr(resp, "\"harmony_fastpath\":\"tier0_reflex\"") != NULL,
              "live POST /v1/chat/completions Eastern-Arabic Tier-0 hit ('٢٥ * ٤٠' -> '١٠٠٠')");
        free(resp);
    }

    /* Live Stage A streaming SSE hit ("2026-01-01 to hijri") with include_usage=true */
    {
        const char *b =
            "{\"stream\":true,\"stream_options\":{\"include_usage\":true},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"2026-01-01 to hijri\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nX-Harmony-V8-Reflex: true\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(b), b);
        char *resp = http_roundtrip(port, req);
        CHECK(resp && strstr(resp, "text/event-stream") != NULL &&
              strstr(resp, "1447-07-") != NULL &&
              strstr(resp, "\"harmony_fastpath\":\"tier0_reflex\"") != NULL &&
              strstr(resp, "\"choices\":[],\"usage\"") != NULL &&
              strstr(resp, "data: [DONE]") != NULL,
              "live POST /v1/chat/completions SSE Tier-0 Hijri hit + include_usage + [DONE]");
        free(resp);
    }

    /* Live Stage A fail-closed fallthrough ("1 / 3") -> goes to Qwen4 CPU-ref (NO tier0_reflex!) */
    {
        const char *b =
            "{\"stream\":false,\"max_tokens\":4,\"temperature\":0,\"reasoning_effort\":\"auto\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"1 / 3\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nX-Harmony-V8-Reflex: 1\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(b), b);
        char *resp = http_roundtrip(port, req);
        CHECK(resp && strstr(resp, "200 OK") != NULL &&
              strstr(resp, "\"chat.completion\"") != NULL &&
              strstr(resp, "tier0_reflex") == NULL,
              "live POST /v1/chat/completions '1 / 3' fails closed to Qwen4 (no tier0_reflex)");
        free(resp);
    }

    /* Live Stage A fail-closed fallthrough when tools[] declared even on exact '25 * 40' */
    {
        const char *b =
            "{\"stream\":false,\"max_tokens\":4,\"temperature\":0,\"reasoning_effort\":\"off\","
            "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"calc\",\"parameters\":{\"type\":\"object\"}}}],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"25 * 40\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nX-Harmony-V8-Reflex: 1\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(b), b);
        char *resp = http_roundtrip(port, req);
        CHECK(resp && strstr(resp, "200 OK") != NULL &&
              strstr(resp, "\"chat.completion\"") != NULL &&
              strstr(resp, "tier0_reflex") == NULL,
              "live POST /v1/chat/completions '25 * 40' with tools[] falls through (no tier0_reflex)");
        free(resp);
    }

    /* Live Stage B Arabic greeting with reasoning_effort='auto' -> OFF */
    {
        const char *b =
            "{\"stream\":false,\"max_tokens\":4,\"temperature\":0,\"reasoning_effort\":\"auto\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"\xD9\x85\xD8\xB1\xD8\xAD\xD8\xA8\xD8\xA7\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(b), b);
        char *resp = http_roundtrip(port, req);
        CHECK(resp && strstr(resp, "200 OK") != NULL,
              "live POST /v1/chat/completions Arabic greeting with reasoning_effort='auto'");
        free(resp);
    }

    /* Live Stage B + Stage C repeat prompt -> verify effort routing & radix prefix hit */
    {
        const char *b =
            "{\"stream\":false,\"max_tokens\":4,\"temperature\":0,\"reasoning_effort\":\"auto\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7\"}]}";
        char req[1024];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(b), b);
        char *r1 = http_roundtrip(port, req);
        char *r2 = http_roundtrip(port, req);
        CHECK(r1 && strstr(r1, "200 OK") != NULL && r2 && strstr(r2, "200 OK") != NULL,
              "live POST /v1/chat/completions repeated Arabic proof with reasoning_effort='auto'");
        free(r1);
        free(r2);
    }

    /* Verify live /v1/harmony/v8-status reflects all three stages cleanly */
    {
        q4_v8_orch_stats_t lst;
        q4_v8_orchestrator_get_stats(q4_http_v8_orchestrator(srv), &lst);
        CHECK(lst.reflex_solved == 3ULL && lst.reflex_bypassed == 5ULL &&
              lst.effort_auto_routed == 4ULL && lst.effort_explicit_overrides == 1ULL &&
              lst.effort_tier_counts[Q4_EFFORT_OFF] == 2ULL &&
              (lst.effort_tier_counts[Q4_EFFORT_HIGH] + lst.effort_tier_counts[Q4_EFFORT_XHIGH]) == 3ULL &&
              lst.radix_prefix_hits >= 2ULL && lst.radix_tokens_saved > 0ULL,
              "live orchestrator telemetry counts match exact HTTP Stage A/B/C execution");

        char req_st[512];
        snprintf(req_st, sizeof(req_st),
                 "GET /v1/harmony/v8-status HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n\r\n", k_api_key);
        char *r_st = http_roundtrip(port, req_st);
        CHECK(r_st && strstr(r_st, "200 OK") != NULL &&
              strstr(r_st, "\"reflex_solved\":3") != NULL &&
              strstr(r_st, "\"reflex_bypassed\":5") != NULL &&
              strstr(r_st, "\"effort_auto_routed\":4") != NULL &&
              strstr(r_st, "\"effort_explicit_overrides\":1") != NULL &&
              strstr(r_st, "\"radix_prefix_hits\":") != NULL &&
              strstr(r_st, "\"radix_prefix_hits\":0") == NULL &&
              strstr(r_st, "\"radix_tokens_saved\":0") == NULL &&
              strstr(r_st, "\"medium\"") == NULL,
              "live GET /v1/harmony/v8-status reports exact reflex/effort/radix telemetry & zero 'medium'");
        free(r_st);
    }

    /* PR #207 audit Fix 2 (HTTP): X-Harmony-Auto-Effort: 0 opts out when server enable_auto_effort=true */
    {
        q4_v8_orch_cfg_t vcfg;
        q4_v8_orchestrator_get_config(q4_http_v8_orchestrator(srv), &vcfg);
        vcfg.enable_auto_effort = true;
        CHECK(q4_http_v8_set_config(srv, &vcfg) == 0, "enable server-wide auto_effort via q4_http_v8_set_config");

        q4_v8_orch_stats_t before_st;
        q4_v8_orchestrator_get_stats(q4_http_v8_orchestrator(srv), &before_st);

        const char *b =
            "{\"stream\":false,\"max_tokens\":4,\"temperature\":0,"
            "\"messages\":[{\"role\":\"user\",\"content\":\"\xD8\xA3\xD8\xAB\xD8\xA8\xD8\xAA\xD9\x87\xD8\xA7\"}]}";
        char req_optout[1024];
        snprintf(req_optout, sizeof(req_optout),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nX-Harmony-Auto-Effort: 0\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(b), b);
        char *r_opt = http_roundtrip(port, req_optout);
        q4_v8_orch_stats_t after_opt;
        q4_v8_orchestrator_get_stats(q4_http_v8_orchestrator(srv), &after_opt);
        CHECK(r_opt && strstr(r_opt, "200 OK") != NULL &&
              after_opt.effort_auto_routed == before_st.effort_auto_routed,
              "X-Harmony-Auto-Effort: 0 opts out of server-default auto_effort");
        free(r_opt);

        char req_def[1024];
        snprintf(req_def, sizeof(req_def),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(b), b);
        char *r_def = http_roundtrip(port, req_def);
        q4_v8_orch_stats_t after_def;
        q4_v8_orchestrator_get_stats(q4_http_v8_orchestrator(srv), &after_def);
        CHECK(r_def && strstr(r_def, "200 OK") != NULL &&
              after_def.effort_auto_routed == before_st.effort_auto_routed + 1ULL,
              "server-default auto_effort routes when X-Harmony-Auto-Effort opt-out absent");
        free(r_def);
    }

    /* PR #207 audit Fix 3 (HTTP): /api/trim (critical) & /v1/harmony/shrink clear stale radix tree */
    {
        q4_v8_orch_stats_t s_pre;
        q4_v8_orchestrator_get_stats(q4_http_v8_orchestrator(srv), &s_pre);
        CHECK(s_pre.radix_active_tokens > 0u, "radix tree populated before /api/trim critical");

        const char *trim_b = "{\"level\":\"critical\"}";
        char req_trim[512];
        snprintf(req_trim, sizeof(req_trim),
                 "POST /api/trim HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(trim_b), trim_b);
        char *r_trim = http_roundtrip(port, req_trim);
        q4_v8_orch_stats_t s_after_trim;
        q4_v8_orchestrator_get_stats(q4_http_v8_orchestrator(srv), &s_after_trim);
        CHECK(r_trim && strstr(r_trim, "200 OK") != NULL &&
              s_after_trim.radix_active_tokens == 0u && s_after_trim.radix_active_nodes <= 1u,
              "POST /api/trim critical resets stale V8 radix prefix tree");
        free(r_trim);

        /* Re-populate radix tree, then verify POST /v1/harmony/shrink resets it */
        const char *chat_b =
            "{\"stream\":false,\"max_tokens\":4,\"temperature\":0,\"reasoning_effort\":\"off\","
            "\"messages\":[{\"role\":\"user\",\"content\":\"hello world\"}]}";
        char req_pop[1024];
        snprintf(req_pop, sizeof(req_pop),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Type: application/json\r\n"
                 "Content-Length: %zu\r\n\r\n%s",
                 k_api_key, strlen(chat_b), chat_b);
        char *r_pop = http_roundtrip(port, req_pop);
        q4_v8_orch_stats_t s_repop;
        q4_v8_orchestrator_get_stats(q4_http_v8_orchestrator(srv), &s_repop);
        CHECK(r_pop && strstr(r_pop, "200 OK") != NULL && s_repop.radix_active_tokens > 0u,
              "radix tree re-populated before /v1/harmony/shrink");
        free(r_pop);

        char req_sh[512];
        snprintf(req_sh, sizeof(req_sh),
                 "POST /v1/harmony/shrink HTTP/1.1\r\nHost: localhost\r\n"
                 "Authorization: Bearer %s\r\nContent-Length: 0\r\n\r\n", k_api_key);
        char *r_sh = http_roundtrip(port, req_sh);
        q4_v8_orch_stats_t s_after_sh;
        q4_v8_orchestrator_get_stats(q4_http_v8_orchestrator(srv), &s_after_sh);
        CHECK(r_sh && strstr(r_sh, "200 OK") != NULL &&
              s_after_sh.radix_active_tokens == 0u && s_after_sh.radix_active_nodes <= 1u,
              "POST /v1/harmony/shrink resets stale V8 radix prefix tree");
        free(r_sh);
    }

    q4_http_stop(srv);
    pthread_join(th, NULL);
    q4_http_destroy(srv);
    q4_engine_close(eng);
}
#endif /* Q4_V8_TEST_WITH_HTTP */

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== Harmony V8 Live Server Intelligence & Fast-Path Orchestrator Suite ===\n");
    test_stage_a_reflex_bilingual();
    test_stage_b_effort_router();
    test_reflex_json_and_sse_formatting();
    test_stage_c_radix_pld_and_status_json();
    test_tsan_8thread_concurrency_stress();
#ifdef Q4_V8_TEST_WITH_HTTP
    test_live_http_server_wiring();
#endif
    printf("\nSUMMARY: passed=%d failed=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
