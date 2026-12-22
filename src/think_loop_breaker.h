/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * think_loop_breaker.h - Qwen4 <think>...</think> Reasoning Loop-Breaker
 *
 * Detects sustained periodic cycles (period 4..64 repeating >= 4 consecutive times)
 * and sliding-window reasoning stagnation strictly while inside <think> spans,
 * without ever firing on normal final-answer lists, JSON arrays, or tables.
 *
 * When triggered inside <think> and think_end_id is known (default Q4_TOK_THINK_CLOSE
 * or model-configured </think> ID), the decode loop injects </think> cleanly, marks
 * think_loop_broken = true in request metrics, and continues generating the final answer.
 */
#ifndef Q4_THINK_LOOP_BREAKER_H
#define Q4_THINK_LOOP_BREAKER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_TLB_WINDOW_CAP         512u
#define Q4_TLB_MIN_PERIOD         4u
#define Q4_TLB_MAX_PERIOD         64u
#define Q4_TLB_MIN_CYCLES         4u
#define Q4_TLB_STAGNATION_GRAM    32u
#define Q4_TLB_STAGNATION_MIN_TOK 288u
#define Q4_TLB_COLLAPSE_WINDOW    128u
#define Q4_TLB_COLLAPSE_MAX_UNIQ  8u

typedef enum q4_tlb_reason {
    Q4_TLB_NONE              = 0,
    Q4_TLB_PERIODIC_CYCLE    = 1, /* period p in [4..64] repeated >= 4 consecutive cycles */
    Q4_TLB_GRAM_STAGNATION   = 2, /* 32-gram repeated >= 3 times inside trailing 384 think toks */
    Q4_TLB_VOCAB_COLLAPSE    = 3  /* <= 8 unique tokens across trailing 128 think tokens */
} q4_tlb_reason_t;

typedef struct q4_think_loop_breaker {
    int32_t         think_end_id;     /* </think> token ID (e.g. 248069 / 151668) */
    bool            enabled;
    bool            in_think;
    bool            triggered;        /* true once loop detected inside <think> */
    bool            broken;           /* true once </think> was force-injected */
    q4_tlb_reason_t reason;
    uint32_t        detected_period;  /* detected cycle period (for diagnostics) */
    uint32_t        total_think_toks; /* total committed thought tokens observed */
    uint32_t        win_len;          /* valid tokens currently stored in win[] */
    int32_t         win[Q4_TLB_WINDOW_CAP];
} q4_think_loop_breaker_t;

/* Initialize loop-breaker state.
 * `think_end_id` < 0 disables forced </think> injection (detection still records). */
void q4_tlb_init(q4_think_loop_breaker_t *lb,
                 int32_t think_end_id,
                 bool start_in_think,
                 bool enabled);

/* Reset for a new turn while preserving think_end_id and enabled flag. */
void q4_tlb_reset(q4_think_loop_breaker_t *lb, bool start_in_think);

/* Observe ONE committed token (called per verified token, including inside DFlash2/SAM
 * speculative verify batches so runaway drafts cannot bypass the detector).
 * `stream_kind`: 0 = control/special, 1 = inside <think>, 2 = visible final answer.
 * Returns true if the loop-breaker is currently triggered and waiting to inject </think>. */
bool q4_tlb_push_token(q4_think_loop_breaker_t *lb, int32_t token_id, int stream_kind);

/* True iff loop was triggered inside <think>, think_end_id is valid, and </think> has not yet been injected. */
bool q4_tlb_should_inject_close(const q4_think_loop_breaker_t *lb);

/* Mark that </think> was force-injected cleanly; transitions out of <think> and sets broken = true. */
void q4_tlb_mark_injected(q4_think_loop_breaker_t *lb);

/* Human-readable reason string for telemetry/logs. */
const char *q4_tlb_reason_name(q4_tlb_reason_t r);

#ifdef __cplusplus
}
#endif

#endif /* Q4_THINK_LOOP_BREAKER_H */
