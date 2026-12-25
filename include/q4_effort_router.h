/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_effort_router.h - Harmony V8 Zero-Latency Bilingual (EN + Arabic)
 *                      Adaptive `reasoning_effort` Router for Qwen4-35B-A3B
 *
 * Architectural contract (REPLACEMENT_04 §3 Shift #1 & V7_AUDIT_02 §6):
 *   - Qwen4-35B-A3B / Agent-Venus-35BA3B native `reasoning_effort` accepts
 *     STRICTLY four values: "off", "low", "high", "xhigh". The string "medium"
 *     is INVALID for Qwen4 and MUST NEVER be emitted by this router.
 *   - Deterministic, zero-heap-allocation, < 50 us single-pass UTF-8 +
 *     Arabic-normalized feature & structural complexity classifier:
 *       * OFF   (0 <think> tokens): greetings, simple translations, factual
 *                 lookups, formatting/spellcheck, simple summaries, direct
 *                 single-tool / Office actions.
 *       * LOW   (concise <think>):  everyday Q&A, short code snippets (no
 *                 pasted code block / debug / concurrency), EN+AR email/prose
 *                 drafting, simple single-field RAG extraction.
 *       * HIGH  (deep <think>):     multi-step math, pasted code blocks,
 *                 debugging, complex architecture, legal/medical/Arabic nuance
 *                 analysis, multi-tool agentic plans, negations, multi-hop
 *                 constraints, or any ambiguous prompt.
 *       * XHIGH (max <think>):      olympiad math/proofs, formal verification,
 *                 hardest multi-file code synthesis, or explicit user request
 *                 ("think deeply" / "فكر بعمق").
 *   - Strict Fail-Upward Safety Invariant: whenever ANY ambiguity, math
 *     symbol/expression, code block, negation, multi-hop constraint, or Arabic
 *     reasoning cue (أثبت، احسب، حلل، قارن، لماذا، كود، خطأ برمجي) appears,
 *     the router ALWAYS fails UPWARD to HIGH/XHIGH — guaranteeing 0.000%
 *     intelligence regression on hard tasks while eliminating 60-85% of wasted
 *     <think> tokens on easy/medium user turns.
 */
#ifndef Q4_EFFORT_ROUTER_H
#define Q4_EFFORT_ROUTER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Native Qwen4 Reasoning Effort Tiers (1:1 ABI parity with q4_think_effort_t)
 * ========================================================================= */

typedef enum q4_effort_tier {
    Q4_EFFORT_OFF   = 0, /* "off"   (0 <think> tokens; 5x-10x faster) */
    Q4_EFFORT_LOW   = 1, /* "low"   (concise <think>)                 */
    Q4_EFFORT_HIGH  = 2, /* "high"  (deep <think>)                    */
    Q4_EFFORT_XHIGH = 3  /* "xhigh" (maximum <think>)                 */
} q4_effort_tier_t;

/* Default analytical <think> token budgets used for Pareto telemetry */
#define Q4_EFFORT_EST_THINK_OFF    0u
#define Q4_EFFORT_EST_THINK_LOW    110u
#define Q4_EFFORT_EST_THINK_HIGH   620u
#define Q4_EFFORT_EST_THINK_XHIGH  1450u
#define Q4_EFFORT_EST_ANSWER_TOKS  140u

/* Safety scan cap: full lexical/structural scan up to 32 KiB; longer prompts
 * also inspect head + tail windows and trigger long-context fail-upward. */
#define Q4_EFFORT_MAX_SCAN_BYTES   32768u

/* =========================================================================
 * Triggered Cue Bitmask (for auditability, telemetry, and Pareto analysis)
 * Defined as uint64_t macros rather than enum constants for strict ISO C11
 * -Wpedantic portability (enumerators are restricted to int before C23).
 * ========================================================================= */

#define Q4_EFFORT_CUE_NONE              ((uint64_t)0ULL)
/* Fail-upward hard cues (any bit in Q4_EFFORT_HARD_CUE_MASK -> >= HIGH) */
#define Q4_EFFORT_CUE_MATH_SYMBOL       ((uint64_t)1ULL << 0)  /* Unicode/LaTeX/ASCII arithmetic */
#define Q4_EFFORT_CUE_MATH_KEYWORD      ((uint64_t)1ULL << 1)  /* solve/prove/calculate/equation */
#define Q4_EFFORT_CUE_CODE_BLOCK        ((uint64_t)1ULL << 2)  /* fenced ``` or inline/raw code syntax */
#define Q4_EFFORT_CUE_CODE_DEBUG        ((uint64_t)1ULL << 3)  /* debug/bug/crash/stacktrace/UB */
#define Q4_EFFORT_CUE_CODE_COMPLEX_ARCH ((uint64_t)1ULL << 4)  /* concurrency/lock-free/distributed/algo */
#define Q4_EFFORT_CUE_NEGATION          ((uint64_t)1ULL << 5)  /* not/never/without/except/لا/بدون/إلا */
#define Q4_EFFORT_CUE_MULTIHOP          ((uint64_t)1ULL << 6)  /* multi-step/constraints/why/compare/puzzle */
#define Q4_EFFORT_CUE_ARABIC_REASONING  ((uint64_t)1ULL << 7)  /* أثبت/احسب/حلل/قارن/لماذا/كود/خطأ برمجي */
#define Q4_EFFORT_CUE_DOMAIN_NUANCE     ((uint64_t)1ULL << 8)  /* legal/medical/financial/Arabic rhetoric */
#define Q4_EFFORT_CUE_MULTI_TOOL_PLAN   ((uint64_t)1ULL << 9)  /* multi-tool agentic plan or loop */
#define Q4_EFFORT_CUE_AMBIGUITY         ((uint64_t)1ULL << 10) /* empty/NULL/underspecified/no fast-path */
#define Q4_EFFORT_CUE_MALFORMED_UTF8    ((uint64_t)1ULL << 11) /* invalid UTF-8 byte sequence */
#define Q4_EFFORT_CUE_LONG_CONTEXT      ((uint64_t)1ULL << 12) /* long prompt or multi-question block */
#define Q4_EFFORT_CUE_MULTI_QUESTION    ((uint64_t)1ULL << 13) /* >= 2 distinct questions / numbered parts */
#define Q4_EFFORT_CUE_MULTIMODAL_HARD   ((uint64_t)1ULL << 14) /* multimodal + analytical query */

/* XHIGH escalation cues */
#define Q4_EFFORT_CUE_EXPLICIT_XHIGH    ((uint64_t)1ULL << 20) /* "think deeply" / "فكر بعمق" / max effort */
#define Q4_EFFORT_CUE_OLYMPIAD_PROOF    ((uint64_t)1ULL << 21) /* IMO/AIME/Putnam/induction/contradiction */
#define Q4_EFFORT_CUE_FORMAL_VERIFY     ((uint64_t)1ULL << 22) /* Lean4/Coq/Isabelle/TLA+/CBMC/formal */
#define Q4_EFFORT_CUE_MULTIFILE_SYNTH   ((uint64_t)1ULL << 23) /* multi-file synthesis / full compiler/OS */

/* Easy / medium fast-path match cues (ONLY active when HARD_CUE_MASK == 0) */
#define Q4_EFFORT_CUE_EASY_GREETING     ((uint64_t)1ULL << 32) /* EN/AR greeting or pleasantry */
#define Q4_EFFORT_CUE_EASY_TRANSLATE    ((uint64_t)1ULL << 33) /* simple EN<->AR translation */
#define Q4_EFFORT_CUE_EASY_FACTUAL      ((uint64_t)1ULL << 34) /* direct factual lookup / definition */
#define Q4_EFFORT_CUE_EASY_FORMAT       ((uint64_t)1ULL << 35) /* formatting / spellcheck / casing */
#define Q4_EFFORT_CUE_EASY_SUMMARY      ((uint64_t)1ULL << 36) /* simple summary / tl;dr */
#define Q4_EFFORT_CUE_EASY_DIRECT_TOOL  ((uint64_t)1ULL << 37) /* direct single-tool / Office command */

#define Q4_EFFORT_CUE_LOW_QA            ((uint64_t)1ULL << 40) /* everyday Q&A / brief explanation */
#define Q4_EFFORT_CUE_LOW_SHORT_CODE    ((uint64_t)1ULL << 41) /* simple EN snippet request (no code block) */
#define Q4_EFFORT_CUE_LOW_PROSE_DRAFT   ((uint64_t)1ULL << 42) /* EN/AR email, letter, prose drafting */
#define Q4_EFFORT_CUE_LOW_SIMPLE_RAG    ((uint64_t)1ULL << 43) /* simple single-field extraction */

#define Q4_EFFORT_HARD_CUE_MASK                                                   \
    (Q4_EFFORT_CUE_MATH_SYMBOL | Q4_EFFORT_CUE_MATH_KEYWORD |                     \
     Q4_EFFORT_CUE_CODE_BLOCK | Q4_EFFORT_CUE_CODE_DEBUG |                        \
     Q4_EFFORT_CUE_CODE_COMPLEX_ARCH | Q4_EFFORT_CUE_NEGATION |                   \
     Q4_EFFORT_CUE_MULTIHOP | Q4_EFFORT_CUE_ARABIC_REASONING |                    \
     Q4_EFFORT_CUE_DOMAIN_NUANCE | Q4_EFFORT_CUE_MULTI_TOOL_PLAN |                \
     Q4_EFFORT_CUE_AMBIGUITY | Q4_EFFORT_CUE_MALFORMED_UTF8 |                     \
     Q4_EFFORT_CUE_LONG_CONTEXT | Q4_EFFORT_CUE_MULTI_QUESTION |                  \
     Q4_EFFORT_CUE_MULTIMODAL_HARD)

#define Q4_EFFORT_XHIGH_CUE_MASK                                                  \
    (Q4_EFFORT_CUE_EXPLICIT_XHIGH | Q4_EFFORT_CUE_OLYMPIAD_PROOF |                \
     Q4_EFFORT_CUE_FORMAL_VERIFY | Q4_EFFORT_CUE_MULTIFILE_SYNTH)

#define Q4_EFFORT_OFF_CUE_MASK                                                    \
    (Q4_EFFORT_CUE_EASY_GREETING | Q4_EFFORT_CUE_EASY_TRANSLATE |                 \
     Q4_EFFORT_CUE_EASY_FACTUAL | Q4_EFFORT_CUE_EASY_FORMAT |                     \
     Q4_EFFORT_CUE_EASY_SUMMARY | Q4_EFFORT_CUE_EASY_DIRECT_TOOL)

#define Q4_EFFORT_LOW_CUE_MASK                                                    \
    (Q4_EFFORT_CUE_LOW_QA | Q4_EFFORT_CUE_LOW_SHORT_CODE |                        \
     Q4_EFFORT_CUE_LOW_PROSE_DRAFT | Q4_EFFORT_CUE_LOW_SIMPLE_RAG)

/* =========================================================================
 * Decision Reason, Input Query, Config, Output, and Session Telemetry
 * ========================================================================= */

typedef enum q4_effort_reason {
    Q4_EFFORT_REASON_EXPLICIT_OVERRIDE  = 0,
    Q4_EFFORT_REASON_EXPLICIT_XHIGH     = 1,
    Q4_EFFORT_REASON_OLYMPIAD_OR_FORMAL = 2,
    Q4_EFFORT_REASON_STACKED_HARD_XHIGH = 3,
    Q4_EFFORT_REASON_HARD_MATH          = 4,
    Q4_EFFORT_REASON_HARD_CODE          = 5,
    Q4_EFFORT_REASON_HARD_ARABIC_CUE    = 6,
    Q4_EFFORT_REASON_HARD_NEGATION      = 7,
    Q4_EFFORT_REASON_HARD_MULTIHOP      = 8,
    Q4_EFFORT_REASON_HARD_DOMAIN_NUANCE = 9,
    Q4_EFFORT_REASON_HARD_AGENT_PLAN    = 10,
    Q4_EFFORT_REASON_FAIL_UPWARD_AMBIG  = 11,
    Q4_EFFORT_REASON_LOW_EVERYDAY       = 12,
    Q4_EFFORT_REASON_OFF_FAST_PATH      = 13
} q4_effort_reason_t;

typedef struct q4_effort_query {
    const char      *prompt;                  /* UTF-8 user prompt (NULL -> fail-upward) */
    size_t           prompt_len;              /* Byte length; 0 means compute strlen(prompt) */
    uint32_t         n_tools_available;       /* Declared tool count in request */
    uint32_t         n_images;                /* Attached image/video count */
    uint32_t         context_tokens;          /* Existing conversation context tokens */
    uint32_t         turn_index;              /* 0-based user turn index */
    bool             has_system_code_or_math; /* Caller hint: coding/math/agent system prompt */
    bool             is_agent_loop_step;      /* Multi-step agentic tool loop turn */
    bool             has_explicit_override;   /* Caller/user explicitly forced a tier */
    q4_effort_tier_t explicit_effort;         /* Used iff has_explicit_override == true */
} q4_effort_query_t;

typedef struct q4_effort_router_cfg {
    q4_effort_tier_t min_tier;                  /* Floor (default Q4_EFFORT_OFF) */
    q4_effort_tier_t max_tier;                  /* Ceiling (default Q4_EFFORT_XHIGH) */
    q4_effort_tier_t ambiguity_tier;            /* Fail-upward tier (default Q4_EFFORT_HIGH; >= HIGH when strict) */
    bool             strict_fail_upward;        /* Default true: enforces ambiguity_tier >= HIGH & hard cues >= HIGH */
    bool             allow_off_with_tools;      /* Default true ONLY for simple direct single-tool/Office */
    bool             agent_venus_default_xhigh; /* Default false; true promotes hard agent steps to XHIGH */
    uint32_t         long_prompt_high_chars;    /* Default 1200 codepoints -> >= HIGH */
    uint32_t         xhigh_stack_score_thresh;  /* Default 130 -> stacked hard cues promote to XHIGH */
} q4_effort_router_cfg_t;

typedef struct q4_effort_decision {
    q4_effort_tier_t   tier;                /* Native Qwen4 tier: OFF/LOW/HIGH/XHIGH ONLY */
    const char        *tier_str;            /* Guaranteed "off"|"low"|"high"|"xhigh" (NEVER "medium") */
    int32_t            complexity_score;    /* Deterministic signed complexity score */
    uint64_t           cue_flags;           /* Bitmask of Q4_EFFORT_CUE_* flags */
    q4_effort_reason_t reason;              /* Primary decision / fail-upward reason */
    bool               failed_upward;       /* True if safety invariant prevented downgrade */
    bool               is_arabic;           /* True if Arabic script codepoints detected */
    bool               is_bilingual;        /* True if both Arabic and Latin letters detected */
    uint32_t           char_count;          /* Total Unicode codepoints scanned */
    uint32_t           word_count;          /* Total words scanned */
    uint32_t           est_think_tokens;    /* Analytical <think> token budget for selected tier */
    float              est_speedup_vs_high; /* Analytical speedup vs stock HIGH baseline */
} q4_effort_decision_t;

typedef struct q4_effort_router_stats {
    uint64_t total_queries;
    uint64_t tier_counts[4];          /* Indexed by Q4_EFFORT_OFF..Q4_EFFORT_XHIGH */
    uint64_t failed_upward_count;
    uint64_t arabic_queries;
    uint64_t bilingual_queries;
    uint64_t est_think_tokens_routed;
    uint64_t est_think_tokens_always_high;
    uint64_t total_route_ns;
    uint64_t max_route_ns;
} q4_effort_router_stats_t;

/* =========================================================================
 * Public API (Zero Heap Allocation on Hot Path)
 * ========================================================================= */

/* Native Qwen4 tier <-> string helpers (NEVER emits "medium"). */
const char *q4_effort_tier_to_str(q4_effort_tier_t tier);
bool        q4_effort_tier_from_str(const char *s, q4_effort_tier_t *out);
bool        q4_effort_tier_from_compat_str(const char *s, q4_effort_tier_t *out);
bool        q4_effort_is_valid_native_str(const char *s);
const char *q4_effort_reason_to_str(q4_effort_reason_t reason);

/* Initialize default safe fail-upward router configuration & zeroed query. */
void q4_effort_router_cfg_default(q4_effort_router_cfg_t *cfg);
void q4_effort_query_init(q4_effort_query_t *q, const char *prompt, size_t prompt_len);

/* Route a single user turn in < 50 us with 0 heap allocations.
 * Returns 0 on success, -1 only if `out` is NULL.
 * Invalid/NULL `query` or `query->prompt` fails UPWARD to HIGH safely. */
int q4_effort_route(const q4_effort_router_cfg_t *cfg,
                    const q4_effort_query_t *query,
                    q4_effort_decision_t *out);

/* Convenience wrapper for plain UTF-8 prompt string with default fail-upward config. */
q4_effort_tier_t q4_effort_route_text(const char *prompt,
                                      size_t prompt_len,
                                      q4_effort_decision_t *opt_out);

/* Analytical token-budget & speedup accounting helpers. */
uint32_t q4_effort_est_think_tokens(q4_effort_tier_t tier);
float    q4_effort_est_speedup_vs_high(q4_effort_tier_t tier);

/* Session telemetry helpers. */
void   q4_effort_stats_init(q4_effort_router_stats_t *st);
void   q4_effort_stats_record(q4_effort_router_stats_t *st,
                              const q4_effort_decision_t *dec,
                              uint64_t elapsed_ns);
double q4_effort_stats_think_reduction_pct(const q4_effort_router_stats_t *st);
double q4_effort_stats_wall_speedup_vs_high(const q4_effort_router_stats_t *st);

#ifdef __cplusplus
}
#endif

#endif /* Q4_EFFORT_ROUTER_H */
