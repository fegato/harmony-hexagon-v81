/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_kv_streamer.h - 3:1 cadence double-buffered 128K QSA KV streamer
 *
 * Clean-room C11 architecture tailored to Qwen4-35B-A3B (30 GDN : 10 Full-Attn QSA
 * at layers L = 3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
 *   - 2-slot double-buffered Full-Attn KV staging pool (only 2 of 10 QSA layers
 *     staged in RAM at any time -> exact 80% lower Full-Attn KV RAM at 64K-128K!).
 *   - Asynchronous mt_pread background worker pool (pinned off Prime cores + nice(+4))
 *     using 4 KiB-aligned private host bounce buffers (NEVER O_DIRECT into ION/DMA-BUF,
 *     NEVER io_uring!).
 *   - block_tokens = 8 aligned to R=4 QSA sparse gather (each 8-tok storage block holds
 *     2 contiguous R=4 blocks), capping sparse gather I/O at O(1) beyond n_kv > 2048.
 *   - Inline-bitset KV cell metadata (3 bits/8-tok block = 60 KiB total across all 10
 *     QSA layers at 128K -> -85%+ metadata RSS vs per-cell struct arrays!).
 *   - Elastic RAM trim (<10 ms release of staging slots via madvise/free).
 */
#ifndef Q4_KV_STREAMER_H
#define Q4_KV_STREAMER_H

#include "q4_runtime.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_KV_STREAMER_QSA_LAYERS     10u     /* Qwen4 layers 3,7,11,...,39 (3:1 GDN:QSA) */
#define Q4_KV_STREAMER_STAGE_SLOTS    2u      /* Double-buffered ping-pong staging pool */
#define Q4_KV_STREAMER_BLOCK_TOKENS   8u      /* 2 x R=4 QSA indexer blocks */
#define Q4_KV_STREAMER_MAX_GATHER_R4  512u    /* QSA top_k=2048 tokens => <=512 R=4 blocks (O(1)!) */
#define Q4_KV_STREAMER_DEFAULT_CTX    131072u /* 128K native streaming context */
#define Q4_KV_STREAMER_MAX_WORKERS    4u

typedef struct q4_kv_streamer q4_kv_streamer_t;

typedef struct q4_kv_streamer_config {
    const char *backing_path;    /* Backing file path (NULL -> /tmp/q4_kv_stream_<pid>.bin) */
    uint32_t    n_qsa_layers;    /* Default Q4_KV_STREAMER_QSA_LAYERS (10) */
    uint32_t    max_ctx;         /* Default Q4_KV_STREAMER_DEFAULT_CTX (131072) */
    uint32_t    kv_format;       /* Q4_KV_FMT_K8V4_G64 / INT8_SYM / FP16 */
    uint32_t    n_workers;       /* Background mt_pread threads (1..4, default 2) */
    uint32_t    stage_cap_tokens;/* Per-slot staging cap (default 2048 for O(1) sparse, or full ctx) */
    bool        use_o_direct;    /* Use O_DIRECT on backing file ONLY into private host bounce bufs */
    bool        unlink_on_open;  /* P0-2: Unlink backing file immediately after open (0 B crash orphans) */
} q4_kv_streamer_config_t;

typedef struct q4_kv_streamer_stats {
    uint32_t n_qsa_layers;
    uint32_t stage_slots;              /* Always 2 (double-buffered) */
    uint32_t block_tokens;             /* Always 8 (2 x R=4) */
    uint32_t blocks_per_layer;
    uint32_t block_disk_bytes;         /* 4 KiB-aligned disk block size */
    uint64_t metadata_bitset_bytes;    /* Exact inline-bitset metadata bytes in RAM */
    uint64_t naive_cell_meta_bytes;    /* Baseline 16 B/token metadata bytes for comparison */
    uint64_t staging_ram_bytes;        /* Live RAM of 2 staging slots */
    uint64_t full_10layer_ram_bytes;   /* Equivalent 10-layer resident RAM (staging is 20% = -80%!) */
    uint64_t async_prefetches;
    uint64_t sparse_gathers;
    uint64_t blocks_written;
    uint64_t blocks_read;
    uint64_t disk_bytes_read;
    uint64_t disk_bytes_written;
    uint64_t trims_performed;
    uint64_t trim_bytes_reclaimed;
    bool     o_direct_bounce_active;
    bool     unlinked_on_open;         /* P0-2: true iff backing file was unlinked on open */
} q4_kv_streamer_stats_t;

void q4_kv_streamer_config_default(q4_kv_streamer_config_t *cfg);

/* Map trunk layer index L (0..39) to QSA index 0..9, or -1 if L is a GDN layer. */
int32_t q4_kv_streamer_layer_to_qsa_idx(uint32_t trunk_layer);

/* Given trunk layer L (0..39), returns the upcoming QSA index (0..9) to prefetch
 * during the 3-layer GDN compute window (L = 4*q, 4*q+1, 4*q+2 -> prefetch QSA q).
 * Returns -1 if L is itself a QSA layer or out of range. */
int32_t q4_kv_streamer_prefetch_target_for_gdn(uint32_t trunk_layer);

q4_kv_streamer_t *q4_kv_streamer_create(const q4_kv_streamer_config_t *cfg);
void              q4_kv_streamer_destroy(q4_kv_streamer_t *ks);

/* Write one 8-token block (block_idx = tok_pos / 8) for QSA layer qsa_idx (0..n_qsa_layers-1).
 * payload must contain `8 * bytes_per_tok` bytes (or `valid_tokens * bytes_per_tok` zero-padded). */
int q4_kv_streamer_write_block(q4_kv_streamer_t *ks,
                               uint32_t qsa_idx,
                               uint32_t blk8_idx,
                               const uint8_t *payload,
                               uint32_t valid_tokens);

/* Enqueue asynchronous double-buffered sparse gather for QSA layer qsa_idx into staging
 * slot (qsa_idx & 1u) using background mt_pread + 4 KiB-aligned private bounce buffers.
 * r4_blk_ids[0..n_r4_blocks-1] are QSA R=4 block IDs (capped to Q4_KV_STREAMER_MAX_GATHER_R4 = 512
 * so I/O is strictly O(1) beyond n_kv > 2048!). */
int q4_kv_streamer_prefetch_async(q4_kv_streamer_t *ks,
                                  uint32_t qsa_idx,
                                  const uint32_t *r4_blk_ids,
                                  uint32_t n_r4_blocks);

/* #1541 V2.2-1: 3:1 GDN:QSA cadence prefetch hint for trunk layer L (0..39).
 * No-op when n_kv_tokens <= 2048 (fully resident window) or L is not the lead GDN layer
 * of a 3-GDN window (L = 4*q -> prefetches upcoming QSA layer q into slot (q & 1u)).
 * Returns 1 if an async prefetch was launched, 0 if skipped/no-op, -1 on error. */
int q4_kv_streamer_hint_gdn_layer(q4_kv_streamer_t *ks,
                                  uint32_t trunk_layer,
                                  uint32_t n_kv_tokens,
                                  const uint32_t *r4_blk_ids,
                                  uint32_t n_r4_blocks);

/* Wait for an in-flight prefetch on qsa_idx and return pointer to the staged packed R=4
 * output buffer inside staging slot (qsa_idx & 1u), plus exact byte length & unique 8-tok
 * blocks read. Caller may consume data until next prefetch targeting the same parity slot. */
int q4_kv_streamer_await_slot(q4_kv_streamer_t *ks,
                              uint32_t qsa_idx,
                              const uint8_t **out_buf,
                              size_t *out_bytes,
                              uint32_t *out_n_r4_gathered,
                              uint32_t *out_unique_blk8_read);

/* Elastic RAM trim: waits for in-flight I/O, releases staging slot buffers & drops OS page
 * cache for backing fd via posix_fadvise(DONTNEED) in < 10 ms. Backing disk blocks stay valid
 * and re-allocate lazily on the next prefetch! Returns bytes reclaimed. */
uint64_t q4_kv_streamer_trim(q4_kv_streamer_t *ks, bool release_all_slots);

/* #1519: Zero-stall futex pre-wake of background mt_pread workers right as NPU op completes. */
void q4_kv_streamer_prewake(q4_kv_streamer_t *ks);

void q4_kv_streamer_get_stats(const q4_kv_streamer_t *ks, q4_kv_streamer_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_KV_STREAMER_H */
