/* SPDX-License-Identifier: Apache-2.0 */
/*
 * q4_engram_async.h - Zero-Contention CPU<->NPU Async Overlap Engine
 *
 * Eliminates serial CPU<->Hexagon DSP stalls between layers and tokens while
 * preserving 0-ULP / 0.000% intelligence-loss mathematical identity:
 *
 *   1. Lock-Free Bounded Async Engram PLE Lookahead Worker (`q4_engram_async_t`):
 *        - Pre-allocated ring of bounded lookahead slots (0 malloc/free on hot
 *          submit/collect path, strictly L2/L3-resident working set with 0 bulk
 *          LPDDR5X contention against Hexagon DSP!).
 *        - Immediately starts hashing, deduplicating, batched `preadv()` 4 KiB
 *          page coalescing, and ARMv8.0 NEON Q4/INT8 dequantizing Layer-1 PLE
 *          rows for draft/next tokens while Hexagon DSP executes Layers 2..39.
 *        - ABA-free 60-bit monotonic ticket + 4-bit state atomic ownership handoff
 *          (0 TSan data races, O(1) prefix match & instant cancel on mispredict).
 *
 *   2. Pure ARMv8.0 Base NEON Flat & 4K Super-Page Dequantizers
 *      (`PER_TU_ARM64_BASE_C_ISA_LEAKS=0`, 0-ULP non-FTZ IEEE-754 parity):
 *        - Q4E2 ENGRAM_P4K_I8 (70), ENGRAM_P4K_Q4_SYM (72), ENGRAM_P4K_Q4_LLOYD (71)
 *        - Q4E1 / flat row Q8_0, Q4_0, HVX_Q8_G64, BF16, F16, F32, IQ4_NL, FP8_E4M3
 *        - Batched flat-row gather-dequant (`q4_engram_dequant_flat_rows_neon`).
 *
 *   3. Batched `preadv()` Contiguous & Small-Gap 4 KiB Page Coalescing:
 *        - Coalesces ascending 4 KiB pages into minimal `O_DIRECT`-aligned
 *          `preadv()` syscalls with zero bounce copy of target pages, zero
 *          iovec aliasing, `EINTR` + short-read completion, and `DONTNEED`
 *          page-cache hygiene when buffered.
 *
 *   4. Zero-Bubble Async Post-Decode Token Pipeline (`q4_hetero_token_pipe_t`):
 *        - Lock-free bounded SPSC ring overlapping UTF-8 / Arabic Bidi streaming
 *          detokenization (`q4_think_stream_push`) and speculative Layer-1 PLE
 *          lookahead submission on an idle CPU worker while Hexagon DSP starts
 *          the next forward step.
 */
#ifndef Q4_ENGRAM_ASYNC_H
#define Q4_ENGRAM_ASYNC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Forward declarations (collision-free with src/q4_runtime.h in any include order) */
struct q4_engram_ctx;
struct q4_tokenizer;
struct q4_think_stream;
struct q4_sample_params;
struct q4_rng;

/* =========================================================================
 * 1. Configuration Constants & Status Codes
 * ========================================================================= */

#define Q4_ENGRAM_ASYNC_OK               0
#define Q4_ENGRAM_ASYNC_ERR_INVALID     (-1)
#define Q4_ENGRAM_ASYNC_ERR_FULL        (-2)
#define Q4_ENGRAM_ASYNC_ERR_NOT_FOUND   (-3)
#define Q4_ENGRAM_ASYNC_ERR_IO          (-4)
#define Q4_ENGRAM_ASYNC_ERR_NOMEM       (-5)
#define Q4_ENGRAM_ASYNC_ERR_CANCELLED   (-6)

#define Q4_ENGRAM_ASYNC_DEFAULT_SLOTS    8u
#define Q4_ENGRAM_ASYNC_MAX_SLOTS        32u
#define Q4_ENGRAM_ASYNC_DEFAULT_MAX_TOK  16u
#define Q4_ENGRAM_ASYNC_MAX_TOK          32u
#define Q4_ENGRAM_ASYNC_DEFAULT_WORKERS  2u
#define Q4_ENGRAM_ASYNC_MAX_WORKERS      4u

#define Q4_ENGRAM_PREADV_PAGE_BYTES      4096u
#define Q4_ENGRAM_PREADV_MAX_IOV         64u
#define Q4_ENGRAM_PREADV_DEFAULT_GAP     4u   /* <= 16 KiB gap coalescing */
#define Q4_ENGRAM_PREADV_DEFAULT_SPAN    32u  /* <= 128 KiB coalesced span */

#define Q4_HETERO_PIPE_DEFAULT_CAP       64u
#define Q4_HETERO_PIPE_MAX_CAP           256u
#define Q4_HETERO_PIPE_TEXT_BUF          128u

/* =========================================================================
 * 2. Read-Only Engram I/O Descriptor & Thread-Safe Cache Bridge (engram_ufs.c)
 * ========================================================================= */

typedef struct q4_engram_io_desc {
    int      fd;
    bool     o_direct;
    bool     is_q4e2;
    bool     q4e2_page_crc32;
    uint64_t data_offset;
    uint64_t n_rows_max;
    uint32_t qtype;
    uint32_t row_dim;
    uint32_t row_bytes;
    uint32_t rows_per_page;
    uint32_t scale_region_offset;
    float    global_scale;
    float    lut16[16];
} q4_engram_io_desc_t;

bool q4_engram_get_io_desc(const struct q4_engram_ctx *ctx, q4_engram_io_desc_t *out);
bool q4_engram_cache_probe_row(struct q4_engram_ctx *ctx, uint64_t row_id,
                               uint8_t *dst_raw, uint32_t dst_cap,
                               uint16_t *out_scale_f16);
void q4_engram_cache_insert_row(struct q4_engram_ctx *ctx, uint64_t row_id,
                                const uint8_t *src_raw, uint16_t scale_f16,
                                uint32_t row_bytes);

/* =========================================================================
 * 3. Pure ARMv8.0 Base NEON Flat & 4K Super-Page Dequantizers (0-ULP Exact)
 * ========================================================================= */

/* Exact non-FTZ IEEE-754 binary16 -> binary32 (normals, all 2046 subnormals, +-0, Inf/NaN). */
float q4_engram_fp16_to_fp32_exact(uint16_t h);

/* Q4E2 128-dim super-page row dequantizers (ARMv8.0 base NEON + exact C fallback). */
void q4_engram_dequant_p4k_i8_neon(const int8_t *q128, uint16_t scale_f16, float *dst_f32);
void q4_engram_dequant_p4k_q4_sym_neon(const uint8_t *q64, uint16_t scale_f16, float *dst_f32);
void q4_engram_dequant_p4k_q4_lloyd_neon(const uint8_t *q64, uint16_t scale_f16,
                                         const float lut16[16], float *dst_f32);

/* Q4E1 / flat-row dequantizers (ARMv8.0 base NEON + exact C fallback). */
void q4_engram_dequant_q8_0_neon(const uint8_t *src, uint32_t dim, float *dst_f32);
void q4_engram_dequant_q4_0_neon(const uint8_t *src, uint32_t dim, float *dst_f32);
void q4_engram_dequant_hvx_q8_g64_neon(const uint8_t *src, uint32_t dim,
                                       float global_scale, float *dst_f32);

/* Flat batch row dequantizer across Q4E2 (scales_f16 != NULL) and Q4E1 formats. */
void q4_engram_dequant_flat_rows_neon(const uint8_t *src_rows,
                                      uint32_t row_stride_bytes,
                                      const uint16_t *scales_f16,
                                      size_t n_rows,
                                      uint32_t qtype,
                                      uint32_t dim,
                                      float global_scale,
                                      const float *lut16,
                                      float *dst_fp32);

/* =========================================================================
 * 4. Batched `preadv()` Contiguous & Small-Gap 4 KiB Page Coalescing
 * ========================================================================= */

typedef struct q4_engram_preadv_stats {
    uint64_t syscalls;
    uint64_t pages_requested;
    uint64_t pages_coalesced;
    uint64_t gap_pages_read;
    uint64_t bytes_read;
} q4_engram_preadv_stats_t;

/* Reads `n_pages` strictly-ascending 4 KiB super-pages into `page_bufs[0..n_pages-1]`
 * (each 4 KiB-aligned, >= 4096 B) using batched `preadv()`. Adjacent pages with gap <=
 * `max_gap_pages` and total span <= `max_span_pages` merge into a single `preadv()`
 * syscall with zero bounce copies of target pages and disjoint gap scratch slices. */
int q4_engram_preadv_pages(int fd,
                           bool o_direct,
                           uint64_t data_offset,
                           const uint64_t *sorted_pages,
                           size_t n_pages,
                           uint8_t *const *page_bufs,
                           uint8_t *gap_scratch,
                           size_t gap_scratch_bytes,
                           uint32_t max_gap_pages,
                           uint32_t max_span_pages,
                           q4_engram_preadv_stats_t *out_stats);

/* =========================================================================
 * 5. Lock-Free Bounded Async Engram PLE Lookahead Worker
 * ========================================================================= */

typedef struct q4_engram_async q4_engram_async_t;

typedef struct q4_engram_async_cfg {
    uint32_t ring_slots;         /* [2..32], default 8 */
    uint32_t max_tokens_per_job; /* [1..32], default 16 */
    uint32_t num_workers;        /* [0..4], default 2 (0 = inline work-steal only) */
    uint32_t max_gap_pages;      /* [0..8], default 4 (16 KiB) */
    uint32_t max_span_pages;     /* [1..32], default 32 (128 KiB) */
    bool     use_engram_cache;   /* default true: probe/populate engram_ufs.c cache */
    bool     pin_non_prime;      /* default true: avoid prime/NPU-driver core contention */
} q4_engram_async_cfg_t;

typedef struct q4_engram_async_stats {
    uint64_t submitted_jobs;
    uint64_t completed_jobs;
    uint64_t collected_jobs;
    uint64_t prefix_hits;
    uint64_t prefix_misses;
    uint64_t cancelled_jobs;
    uint64_t inline_stolen_jobs;
    uint64_t total_tokens;
    uint64_t total_rows;
    uint64_t rows_deduped;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t preadv_syscalls;
    uint64_t pages_requested;
    uint64_t pages_coalesced;
    uint64_t gap_pages_read;
    uint64_t bytes_read;
    uint64_t total_work_ns;
    uint64_t total_collect_wait_ns;
    uint64_t overlap_hidden_ns;
    size_t   bounded_ram_bytes;  /* Exact fixed memory footprint (0 hot-path allocs) */
} q4_engram_async_stats_t;

void q4_engram_async_cfg_default(q4_engram_async_cfg_t *cfg);
q4_engram_async_t *q4_engram_async_create(struct q4_engram_ctx *engram,
                                          const q4_engram_async_cfg_t *cfg);
void q4_engram_async_destroy(q4_engram_async_t *a);

/* Non-blocking lock-free submission of Layer-1 PLE prefetch + NEON dequant for
 * `hist_tokens[start_idx .. start_idx + n_tok - 1]`. Returns Q4_ENGRAM_ASYNC_OK (0)
 * and writes a unique non-zero 60-bit ticket to `*out_ticket`. */
int q4_engram_async_submit_tokens(q4_engram_async_t *a,
                                  const int32_t *hist_tokens,
                                  size_t hist_len,
                                  size_t start_idx,
                                  size_t n_tok,
                                  uint64_t *out_ticket);

/* Convenience non-blocking speculative lookahead submit for `(t_m2, t_m1, draft_tokens[0..n_draft-1])`. */
int q4_engram_async_submit_speculative(q4_engram_async_t *a,
                                       int32_t t_m2,
                                       int32_t t_m1,
                                       const int32_t *draft_tokens,
                                       size_t n_draft,
                                       uint64_t *out_ticket);

/* Non-blocking poll: returns 1 if READY (copied to out_fp32 and slot released),
 * 0 if still in flight, or < 0 on error/invalid/cancelled ticket. */
int q4_engram_async_try_collect(q4_engram_async_t *a,
                                uint64_t ticket,
                                float *out_fp32,
                                size_t out_floats);

/* Collects completed PLE FP32 rows (`n_tok * 16 * row_dim` floats) into `out_fp32`.
 * When DSP layers 2..39 already overlapped the worker, returns with ~0 ns stall.
 * Returns Q4_ENGRAM_ASYNC_OK (0) or < 0 on error. */
int q4_engram_async_collect(q4_engram_async_t *a,
                            uint64_t ticket,
                            float *out_fp32,
                            size_t out_floats);

/* Prefix-matched speculative collect: if an active/ready slot matches `(t_m2, t_m1,
 * tokens[0..n_tok-1])` (as exact match or prefix of a longer draft submission),
 * waits if still in-flight, copies the first `n_tok` PLE rows into `out_fp32`,
 * releases the slot, and returns 1. Returns 0 on miss, < 0 on error. */
int q4_engram_async_collect_prefix(q4_engram_async_t *a,
                                   int32_t t_m2,
                                   int32_t t_m1,
                                   const int32_t *tokens,
                                   size_t n_tok,
                                   float *out_fp32,
                                   size_t out_floats);

/* Cancel a pending/ready speculative submission (safe even while worker is running). */
int  q4_engram_async_cancel(q4_engram_async_t *a, uint64_t ticket);
void q4_engram_async_cancel_all(q4_engram_async_t *a);

void q4_engram_async_get_stats(const q4_engram_async_t *a, q4_engram_async_stats_t *out);
void q4_engram_async_reset_stats(q4_engram_async_t *a);

/* =========================================================================
 * 6. Zero-Bubble Async Post-Decode Token Pipeline (Detok + Lookahead Overlap)
 * ========================================================================= */

typedef struct q4_hetero_token_pipe q4_hetero_token_pipe_t;

/* Callback invoked on the background consumer thread for each decoded UTF-8 chunk:
 *   kind == 1: reasoning (<think>) UTF-8 bytes
 *   kind == 2: assistant content UTF-8 bytes (including <tool_call> tags when enabled) */
typedef void (*q4_hetero_text_cb_t)(void *user, int kind, const char *utf8, size_t len);

typedef struct q4_hetero_pipe_cfg {
    uint32_t            ring_cap;      /* Power of 2 in [8..256], default 64 */
    int                 think_effort;  /* q4_think_effort_t value (0=off..3=xhigh) */
    bool                auto_close_think_on_tool;
    bool                pin_non_prime; /* default true */
    q4_hetero_text_cb_t on_text;       /* Optional streaming UTF-8 callback */
    void               *on_text_user;
} q4_hetero_pipe_cfg_t;

typedef struct q4_hetero_pipe_stats {
    uint64_t tokens_pushed;
    uint64_t tokens_processed;
    uint64_t text_chunks_emitted;
    uint64_t utf8_bytes_emitted;
    uint64_t ple_lookaheads_fired;
    uint64_t ring_full_waits;
} q4_hetero_pipe_stats_t;

void q4_hetero_pipe_cfg_default(q4_hetero_pipe_cfg_t *cfg);
q4_hetero_token_pipe_t *q4_hetero_pipe_create(const struct q4_tokenizer *tok,
                                              q4_engram_async_t *engram_async,
                                              const q4_hetero_pipe_cfg_t *cfg);
void q4_hetero_pipe_destroy(q4_hetero_token_pipe_t *pipe);

/* Lock-free SPSC push of newly sampled token `token_id` (plus optional lookahead
 * history `t_m2, t_m1` and optional ticket out-pointer if `trigger_ple_lookahead` is true).
 * Returns 0 on success, < 0 on invalid/stopped. */
int q4_hetero_pipe_push_token(q4_hetero_token_pipe_t *pipe,
                              int32_t token_id,
                              int32_t t_m2,
                              int32_t t_m1,
                              bool trigger_ple_lookahead);

/* Drains all queued tokens and flushes any trailing partial UTF-8 bytes to `on_text`. */
int q4_hetero_pipe_flush(q4_hetero_token_pipe_t *pipe);

/* Retrieves the latest PLE lookahead ticket triggered by the consumer thread (0 if none). */
uint64_t q4_hetero_pipe_last_ple_ticket(const q4_hetero_token_pipe_t *pipe);
void q4_hetero_pipe_get_stats(const q4_hetero_token_pipe_t *pipe, q4_hetero_pipe_stats_t *out);

/* Async overlapped logits sampling helper: runs exact `q4_sample_token_masked()`
 * and optionally triggers immediate PLE lookahead + streaming detok push with
 * 100% bit-exact parity vs synchronous sampling. */
int32_t q4_hetero_sample_and_overlap(const float *logits,
                                     size_t vocab,
                                     const uint64_t *allowed_mask,
                                     const struct q4_sample_params *params,
                                     const int32_t *recent,
                                     size_t n_recent,
                                     struct q4_rng *rng,
                                     int32_t t_m2,
                                     int32_t t_m1,
                                     q4_engram_async_t *engram_async,
                                     uint64_t *out_ple_ticket,
                                     q4_hetero_token_pipe_t *pipe);

#ifdef __cplusplus
}
#endif

#endif /* Q4_ENGRAM_ASYNC_H */
