/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_engram_hotpin.h - Harmony V8 0-ULP Lossless Elastic Engram & Embedding RAM Caches
 *
 * Implements the exact two-component memory-hierarchy architecture matched to
 * Qwen4-35B-A3B's verified physical tensor geometry:
 *
 *   1. `q4_ple_row_lru_t` — 64-bit `row_id`-Keyed (`[0 .. 160,003,085]`) Elastic
 *      8-Way Set-Associative Packed-Nibble Dynamic LRU for Layer-1 PLE Engram
 *      (`engram_page4k_q4.q4e2`, `10.57 GB`, `160,003,086 x 128`, 16 prime-sized
 *      bigram+trigram hash heads; plus `P4K_Q4_SYM` and `P4K_I8`):
 *        - Zero extra LRU metadata bytes: each 8-way set packs all 8 4-bit LRU
 *          rank nibbles into bits [62:59] of `tags[base + 0..7]` alongside
 *          bit 63 VALID and bits [58:0] 59-bit `row_id` (matching engram_ufs.c):
 *            * `P4K_Q4_LLOYD` / `P4K_Q4_SYM`: `74 B/slot` (`64 B` nibbles +
 *              `2 B` FP16 scale + `8 B` tag) -> `226,712` rows in `16 MiB`
 *              (8 GB phones) and `906,872` rows in `64 MiB` (16 GB phones)!
 *            * `P4K_I8`: `138 B/slot` (`128 B` int8 + `2 B` FP16 scale + `8 B` tag)
 *              -> `121,568` rows in `16 MiB` and `486,288` rows in `64 MiB`!
 *        - True O(1) 8-way lookup (zero hash chains, zero hot-path heap allocs),
 *          0-ULP non-FTZ IEEE-754 FP16->FP32 dequant, optional bilingual EN/AR/
 *          Uthmani n-gram `row_id` warm-seed loader, and elastic `shrink_to_zero()`
 *          / `regrow()` with 0 data races under 8-thread TSan.
 *
 *   2. `q4_embed_hotpin_t` — Optional `4-16 MiB` Elastic `token_id[248,320]`
 *      Direct-Mapped Hot-Pin strictly for `embed_tokens.weight` (`[248320, 2048]`
 *      BF16 `970 MiB`, `4,096 B/row`, or FP16 / 2-plane INT8 `2,048 B/row`):
 *        - Eliminates the 17th `4 KiB` O_DIRECT UFS read/token on top bilingual
 *          Arabic+Uthmani (8,829 tokens) + EN + Code tokens via `< 1 MiB`
 *          `uint32_t token_to_slot[248,320]` (`970.0 KiB`, ~1-3 ns O(1) lookup),
 *          0-ULP parity, and elastic partial/full `shrink_to_zero()` / `regrow()`.
 */
#ifndef Q4_ENGRAM_HOTPIN_H
#define Q4_ENGRAM_HOTPIN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "q4_format.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Common Constants & Return Status Codes
 * ========================================================================= */

#define Q4_HOTPIN_OK                      0
#define Q4_HOTPIN_SLOT_NONE               0xFFFFFFFFu
#define Q4_HOTPIN_DEFAULT_VOCAB           Q4_VOCAB_SIZE          /* 248,320 */
#define Q4_HOTPIN_MAX_VOCAB               1048576u               /* 1M hard safety cap */
#define Q4_HOTPIN_ROW_DIM                 Q4_ENGRAM_P4K_ROW_DIM  /* 128 */
#define Q4_HOTPIN_DEFAULT_EMBD_DIM        Q4_HIDDEN_SIZE         /* 2,048 */
#define Q4_HOTPIN_MAX_EMBD_DIM            16384u
#define Q4_HOTPIN_ARABIC_UTHMANI_COUNT    8829u                  /* Canonical Qwen4 AR+Bidi count */

#define Q4_HOTPIN_RW_SHARDS               16u                    /* Cacheline-padded rwlock shards */
#define Q4_PLE_LRU_WAYS                   8u                     /* 8-way set-associative LRU */
#define Q4_PLE_LRU_STRIPES                64u                    /* 64 cacheline-padded set stripes */
#define Q4_PLE_LRU_INIT_ORDER             0x76543210u            /* Way 0=MRU .. Way 7=LRU victim */
#define Q4_PLE_LRU_MAX_ROW_ID             ((1ULL << 59) - 1ULL)  /* 59-bit row_id tag ceiling */
#define Q4_PLE_LRU_Q4_SLOT_BYTES          74u                    /* 64 B data + 2 B f16 + 8 B tag */
#define Q4_PLE_LRU_I8_SLOT_BYTES          138u                   /* 128 B data + 2 B f16 + 8 B tag */

#define Q4_PLE_LRU_BUDGET_8GB_DEFAULT     (16ULL * 1024ULL * 1024ULL) /* 16 MiB (~226.7K Q4 rows) */
#define Q4_PLE_LRU_BUDGET_12GB_DEFAULT    (32ULL * 1024ULL * 1024ULL) /* 32 MiB (~453.4K Q4 rows) */
#define Q4_PLE_LRU_BUDGET_16GB_DEFAULT    (64ULL * 1024ULL * 1024ULL) /* 64 MiB (~906.9K Q4 rows) */

#define Q4_PLE_LRU_MIN_BUDGET_MB          0u
#define Q4_PLE_LRU_MAX_BUDGET_MB          256u
#define Q4_PLE_LRU_DEFAULT_8GB_MB         16u
#define Q4_PLE_LRU_DEFAULT_12GB_MB        64u

/* Canonical Q4WS v1 Warm-Seed Binary Format (16-byte little-endian header):
 *   [0..3]   magic         = "Q4WS" (0x53573451u LE)
 *   [4..7]   version       = 1u
 *   [8..11]  count         = number of uint32_t LE PLE row_ids immediately following header
 *   [12..15] payload_crc32 = IEEE-802.3 CRC32 over payload bytes[0 .. count*4 - 1]
 * Exact file size MUST equal 16 + count * 4 (fail-closed on truncation, trailing
 * bytes, CRC32 mismatch, count > Q4_WARMSEED_MAX_COUNT, or any OOB row_id). */
#define Q4_WARMSEED_MAGIC                 0x53573451u /* "Q4WS" LE */
#define Q4_WARMSEED_VERSION               1u
#define Q4_WARMSEED_HEADER_BYTES          16u
#define Q4_WARMSEED_MAX_COUNT             4194304u    /* 4M row_ids max (16 MiB cap) */

typedef struct q4_warmseed_v1_header {
    uint32_t magic;
    uint32_t version;
    uint32_t count;
    uint32_t payload_crc32;
} q4_warmseed_v1_header_t;

#define Q4_EMBED_HOTPIN_BUDGET_4MB        (4ULL  * 1024ULL * 1024ULL)
#define Q4_EMBED_HOTPIN_BUDGET_8MB        (8ULL  * 1024ULL * 1024ULL)
#define Q4_EMBED_HOTPIN_BUDGET_16MB       (16ULL * 1024ULL * 1024ULL)

typedef enum q4_hotpin_status {
    Q4_HOTPIN_HIT        =  1, /* Cache hit served from RAM (0-ULP exact, 0 UFS I/O) */
    Q4_HOTPIN_MISS       =  0, /* Graceful cache miss -> fall through to O_DIRECT engram_ufs */
    Q4_HOTPIN_ERR_ARG    = -1, /* Invalid argument, NULL pointer, or bounds violation */
    Q4_HOTPIN_ERR_IO     = -2, /* File open/stat/pread failure or truncated read */
    Q4_HOTPIN_ERR_FORMAT = -3, /* Invalid Q4E2/Q4RM header, CRC32, qtype, or geometry */
    Q4_HOTPIN_ERR_OOM    = -4, /* Allocation / mmap failure or insufficient budget */
    Q4_HOTPIN_ERR_STATE  = -5  /* Invalid state (e.g. regrow/fetch without backing file) */
} q4_hotpin_status_t;

/* =========================================================================
 * Shared Exact 0-ULP Primitives (Non-FTZ FP16, BF16, CRC32, Q4E2 & PLE Hash)
 * ========================================================================= */

/* Exact IEEE-754 binary16 -> binary32 (non-FTZ safe for all 65,536 encodings). */
float    q4_hotpin_f16_to_f32(uint16_t h);

/* Exact BF16 -> binary32 (`u32 = (uint32_t)b << 16`, 0-ULP for all 65,536 encodings). */
float    q4_hotpin_bf16_to_f32(uint16_t b);

/* IEEE 802.3 CRC32 matching engram_page4k_crc32 / zlib.crc32. */
uint32_t q4_hotpin_crc32(const void *data, size_t len);

/* Exact 8-way packed-nibble LRU rank helpers (nibble 0 = MRU, nibble 7 = LRU victim). */
uint32_t q4_ple_lru8_promote(uint32_t lru32, uint32_t way);
uint32_t q4_ple_lru8_victim(uint32_t lru32);

/* Strict fail-closed Q4E2 header validator. Pass file_bytes == 0 to skip file size check. */
int      q4_hotpin_validate_q4e2_header(const q4_engram_q4e2_header_t *hdr,
                                        uint64_t file_bytes);

/* Bit-exact 0-ULP Q4E2 row dequantizer for P4K_Q4_LLOYD (71), P4K_Q4_SYM (72), P4K_I8 (70). */
int      q4_hotpin_dequant_row(uint32_t qtype,
                               const uint8_t *q_row,
                               uint16_t scale_f16,
                               const float *lut16,
                               float out_f32[Q4_ENGRAM_P4K_ROW_DIM]);

/* Exact 64-bit Qwen4 Layer-1 PLE n-gram hash matching src/engram_ufs.c bit-for-bit. */
void     q4_hotpin_ple_hash(const q4_engram_q4e2_header_t *hdr,
                            int32_t t_m2,
                            int32_t t_m1,
                            int32_t t_0,
                            uint64_t out_rows[Q4_PLE_TOTAL_HEADS]);

/* Direct Q4E2 super-page reference reader for a single row_id (POSIX_FADV_DONTNEED). */
int      q4_hotpin_direct_read_q4e2_row(int fd,
                                        const q4_engram_q4e2_header_t *hdr,
                                        uint64_t row_id,
                                        bool verify_page_crc32,
                                        uint8_t *out_raw_opt,
                                        uint16_t *out_scale_f16_opt,
                                        float *out_f32_opt);

uint32_t q4_hotpin_row_bytes_for_qtype(uint32_t qtype);
uint32_t q4_hotpin_rows_per_page_for_qtype(uint32_t qtype);

/* =========================================================================
 * Component 1: `q4_ple_row_lru_t` — 64-bit `row_id`-Keyed Elastic 8-Way
 *              Packed-Nibble Dynamic LRU for Q4E2 Layer-1 PLE Engram
 * ========================================================================= */

typedef struct q4_ple_row_lru q4_ple_row_lru_t;

typedef struct q4_ple_row_lru_cfg {
    uint64_t budget_bytes;       /* RAM budget (default 16 MiB on 8 GB, 64 MiB on 16 GB; 0 = start shrunk) */
    bool     verify_page_crc32;  /* Verify trailing IEEE CRC32 on Q4E2 page reads (default true) */
    bool     use_mmap;           /* Single-VMA mmap + madvise/munmap (default true) */
} q4_ple_row_lru_cfg_t;

typedef struct q4_ple_row_lru_stats {
    uint32_t qtype;
    uint32_t row_bytes;             /* 64 (Q4) or 128 (I8) */
    uint32_t slot_bytes;            /* 74 (Q4) or 138 (I8) */
    uint32_t ways;                  /* 8 */
    uint32_t n_sets;                /* Active set count (0 when shrunk) */
    uint32_t capacity_rows;         /* n_sets * 8 (226,712 @ 16 MiB Q4; 906,872 @ 64 MiB Q4) */
    uint32_t used_rows;             /* Currently populated valid rows */
    uint64_t generation;            /* Monotonic epoch bumped on shrink/regrow */
    uint64_t budget_bytes;
    uint64_t live_total_bytes;      /* Resident VMA bytes (exact 0 B on shrink_to_zero) */
    uint64_t fp32_equiv_bytes;      /* Equivalent FP32 bytes for capacity_rows */
    uint64_t hits;
    uint64_t misses;
    uint64_t inserts;
    uint64_t evictions;
    uint64_t warm_seeded_rows;
    uint64_t ufs_fallback_reads;
    uint64_t shrink_calls;
    uint64_t regrow_calls;
    uint64_t bytes_reclaimed_total;
    uint64_t last_shrink_lock_ns;   /* Reader-visible critical-section stall (typically < 10 us) */
    uint64_t last_shrink_ns;        /* End-to-end shrink wall time incl. kernel munmap/madvise */
    uint64_t last_regrow_ns;
    bool     is_shrunk;             /* True iff n_sets == 0 && live_total_bytes == 0 */
    bool     backing_file_open;
    bool     using_mmap;
    bool     warmseed_loaded;       /* True iff a Q4WS v1 warm-seed loaded into live slab */
} q4_ple_row_lru_stats_t;

/* Scoped read-guard for synchronized O(1) 8-way tag probing & dequant without
 * per-call rwlock acquisition or LRU-nibble writes (100% TSan-safe and TOCTOU-free
 * against concurrent lookup/insert/evict/shrink/regrow via set_stripes mutexes). */
typedef struct q4_ple_row_lru_read_guard {
    const q4_ple_row_lru_t *lru;
    const uint64_t         *tags;
    const uint16_t         *scales;
    const uint8_t          *data;
    uint32_t                n_sets;
    uint32_t                row_bytes;
    uint32_t                shard_idx;
    uint64_t                generation;
    bool                    locked;
} q4_ple_row_lru_read_guard_t;

void              q4_ple_row_lru_cfg_default(q4_ple_row_lru_cfg_t *cfg);
void              q4_ple_row_lru_cfg_for_ram_tier(q4_ple_row_lru_cfg_t *cfg, uint32_t total_ram_mb);

/* Live production tier default MiB: 16 MiB on <= 8 GB, 64 MiB on >= 12 GB. */
uint32_t          q4_engram_lru_default_mb(uint32_t total_ram_mb);

/* Lock-free O(1) active check (true iff elastic slab has n_sets > 0 and is not shrinking). */
bool              q4_ple_row_lru_is_active(const q4_ple_row_lru_t *lru);

/* Compute exact single-VMA page-aligned capacity (n_sets * 8) fitting <= budget_bytes. */
uint32_t          q4_ple_row_lru_estimate_capacity(uint32_t qtype,
                                                   uint64_t budget_bytes,
                                                   uint32_t *out_n_sets,
                                                   size_t *out_total_bytes);

/* Open a Q4E2 file, validate header/CRC32, and allocate the elastic 8-way LRU slab. */
q4_ple_row_lru_t *q4_ple_row_lru_open_q4e2(const char *q4e2_path,
                                           const q4_ple_row_lru_cfg_t *cfg,
                                           int *out_err);

/* Create an in-memory 8-way LRU from a validated Q4E2 header (no backing file required). */
q4_ple_row_lru_t *q4_ple_row_lru_create_empty(const q4_engram_q4e2_header_t *hdr,
                                              const q4_ple_row_lru_cfg_t *cfg,
                                              int *out_err);

void              q4_ple_row_lru_destroy(q4_ple_row_lru_t *lru);

/* Thread-safe O(1) dynamic 8-way LRU lookup (with exact packed-nibble promote).
 * Returns Q4_HOTPIN_HIT (1), Q4_HOTPIN_MISS (0), or negative q4_hotpin_status_t. */
q4_hotpin_status_t q4_ple_row_lru_lookup_fp32(q4_ple_row_lru_t *lru,
                                              uint64_t row_id,
                                              float out_f32[Q4_ENGRAM_P4K_ROW_DIM]);

q4_hotpin_status_t q4_ple_row_lru_lookup_raw(q4_ple_row_lru_t *lru,
                                             uint64_t row_id,
                                             uint8_t *out_raw,
                                             size_t out_raw_bytes,
                                             uint16_t *out_scale_f16);

/* Thread-safe batched O(1) lookup holding ONE slab_shard rdlock for all n_rows. */
uint32_t           q4_ple_row_lru_lookup_batch_fp32(q4_ple_row_lru_t *lru,
                                                    const uint64_t *row_ids,
                                                    uint32_t n_rows,
                                                    float *out_fp32,
                                                    uint8_t *out_hit_flags);

/* Thread-safe batched O(1) raw lookup holding ONE slab_shard rdlock for all n_rows
 * (writes raw_bytes at out_raw + i * raw_stride and FP16 scale at out_scales[i]). */
uint32_t           q4_ple_row_lru_lookup_batch_raw(q4_ple_row_lru_t *lru,
                                                   const uint64_t *row_ids,
                                                   uint32_t n_rows,
                                                   uint8_t *out_raw,
                                                   uint32_t raw_stride,
                                                   uint16_t *out_scales,
                                                   uint8_t *out_hit_flags);

/* Direct Qwen4 Layer-1 16-head PLE lookup for token context (t_m2, t_m1, t_0):
 * computes exact 64-bit PLE row_ids[16], probes all 16 heads in one shard rdlock,
 * dequantizes hits 0-ULP into out_fp32_2048[h*128..], and writes 16-bit hit mask
 * into *out_hit_mask16 (unset bits fall through to O_DIRECT engram_ufs!).
 * Returns number of head hits in [0..16]. */
uint32_t           q4_ple_row_lru_lookup_token_ple_fp32(q4_ple_row_lru_t *lru,
                                                        int32_t t_m2,
                                                        int32_t t_m1,
                                                        int32_t t_0,
                                                        float out_fp32_2048[Q4_PLE_TOTAL_DIM],
                                                        uint16_t *out_hit_mask16,
                                                        uint64_t out_row_ids_opt[Q4_PLE_TOTAL_HEADS]);

/* Thread-safe O(1) insert (or MRU promote if already present; evicts LRU victim if full). */
int                q4_ple_row_lru_insert_raw(q4_ple_row_lru_t *lru,
                                             uint64_t row_id,
                                             const uint8_t *raw_row,
                                             uint16_t scale_f16);

/* Thread-safe cache-aside read against backing Q4E2 file: serves from LRU on hit,
 * or reads 4 KiB page (POSIX_FADV_DONTNEED) + inserts + dequants 0-ULP on miss. */
int                q4_ple_row_lru_lookup_or_fetch_fp32(q4_ple_row_lru_t *lru,
                                                       uint64_t row_id,
                                                       float out_f32[Q4_ENGRAM_P4K_ROW_DIM],
                                                       bool *out_was_hit);

/* Optional bilingual EN/AR/Uthmani n-gram `row_id` warm-seed loaders (ascending LBA
 * page-sorted coalesced <= 256 KiB reads with POSIX_FADV_DONTNEED; returns rows seeded
 * or negative q4_hotpin_status_t). */
int64_t            q4_ple_row_lru_warm_seed_rows(q4_ple_row_lru_t *lru,
                                                 const uint64_t *row_ids,
                                                 size_t n_rows);

int64_t            q4_ple_row_lru_warm_seed_tokens(q4_ple_row_lru_t *lru,
                                                   const int32_t *token_stream,
                                                   size_t n_tokens);

/* Canonical Q4WS v1 binary warm-seed writer & strict fail-closed loader.
 * Loader validates header magic/version, exact file length, IEEE-802.3 CRC32,
 * and EVERY row_id < n_rows_active BEFORE mutating any LRU slot. */
int                q4_warmseed_v1_write_file(const char *path,
                                             const uint32_t *row_ids,
                                             uint32_t count);

int64_t            q4_ple_row_lru_load_warmseed_file(q4_ple_row_lru_t *lru,
                                                     const char *q4ws_path);

/* Scoped read-guard (100% TSan-safe & TOCTOU-free O(1) 8-way read-only lookup). */
bool               q4_ple_row_lru_read_begin(const q4_ple_row_lru_t *lru,
                                             q4_ple_row_lru_read_guard_t *guard);
void               q4_ple_row_lru_read_end(q4_ple_row_lru_read_guard_t *guard);
q4_hotpin_status_t q4_ple_row_lru_lookup_fp32_guarded(const q4_ple_row_lru_read_guard_t *guard,
                                                      uint64_t row_id,
                                                      float out_f32[Q4_ENGRAM_P4K_ROW_DIM]);
q4_hotpin_status_t q4_ple_row_lru_probe_guarded(const q4_ple_row_lru_read_guard_t *guard,
                                                uint64_t row_id,
                                                size_t *out_slot_idx);
q4_hotpin_status_t q4_ple_row_lru_dequant_slot_guarded(const q4_ple_row_lru_read_guard_t *guard,
                                                       size_t slot_idx,
                                                       uint64_t expected_row_id,
                                                       float out_f32[Q4_ENGRAM_P4K_ROW_DIM]);

/* Elastic 8 GB shrink-to-0B & regrow (16-shard rwlock + atomic shrink gate -> 0 TSan races).
 * `shrink_to_zero(lru)` unmaps the VMA completely (`live_total_bytes == 0 B`).
 * `shrink_ex(lru, true)` drops 100% of physical RSS via single MADV_DONTNEED and parks
 * the VMA privately for instant zero-mmap regrow. */
uint64_t           q4_ple_row_lru_shrink_to_zero(q4_ple_row_lru_t *lru);
uint64_t           q4_ple_row_lru_shrink_ex(q4_ple_row_lru_t *lru, bool keep_vma_dontneed);
int                q4_ple_row_lru_regrow(q4_ple_row_lru_t *lru, uint64_t new_budget_bytes);

void               q4_ple_row_lru_get_stats(const q4_ple_row_lru_t *lru,
                                            q4_ple_row_lru_stats_t *out);
void               q4_ple_row_lru_reset_counters(q4_ple_row_lru_t *lru);

/* =========================================================================
 * Component 2: `q4_embed_hotpin_t` — Optional 4-16 MiB Elastic Direct-Mapped
 *              `token_id[248,320]` Hot-Pin strictly for `embed_tokens.weight`
 * ========================================================================= */

typedef struct q4_embed_hotpin q4_embed_hotpin_t;

typedef struct q4_hotpin_priority {
    /* Highest-priority Arabic + Uthmani / Tashkeel / Bidi token IDs (up to 8,829). */
    const uint32_t *arabic_token_ids;
    uint32_t        n_arabic_tokens;

    /* Optional FR-Spec vocabulary permutation (`new_to_old[0..frspec_perm_len-1]`). */
    const uint32_t *frspec_vocab_perm;
    uint32_t        frspec_perm_len;

    /* Optional additional frequency-ranked token IDs (e.g. EN + Code top-K). */
    const uint32_t *extra_priority_ids;
    uint32_t        n_extra_priority;

    /* Optional per-token frequency table `[vocab_size]` (descending sort for remaining slots). */
    const uint64_t *token_frequencies;
} q4_hotpin_priority_t;

typedef struct q4_embed_hotpin_cfg {
    uint32_t vocab_size;                 /* Default 248,320 */
    uint32_t embd_dim;                   /* Default 2,048 */
    uint32_t qtype;                      /* Q4_QT_BF16 (2), Q4_QT_F16 (1), or Q4_QT_Q8_0 (11)/HVX_Q8_G64 (40) int8-row */
    uint32_t row_stride;                 /* On-disk byte stride per row (0 = auto packed row_bytes) */
    uint64_t budget_bytes;               /* Default 16 MiB (typical 4-16 MiB; 0 = start shrunk) */
    bool     use_mmap;                   /* Single-VMA mmap + madvise/munmap (default true) */
    bool     retain_priority_for_regrow; /* Save compact pinned token IDs for 1-arg regrow (default false) */
} q4_embed_hotpin_cfg_t;

typedef struct q4_embed_read_guard {
    const q4_embed_hotpin_t *eh;
    const uint32_t          *token_to_slot;
    uint32_t                 vocab_size;
    uint32_t                 active_slots;
    uint32_t                 shard_idx;
    uint64_t                 generation;
    bool                     locked;
} q4_embed_read_guard_t;

typedef struct q4_embed_hotpin_stats {
    uint32_t vocab_size;
    uint32_t embd_dim;
    uint32_t qtype;
    uint32_t row_bytes;             /* 4096 (BF16/F16) or 2048 (INT8-row) for dim=2048 */
    uint32_t active_slots;          /* Currently pinned unigram tokens */
    uint32_t capacity_slots;        /* Allocated slab slot capacity */
    uint32_t arabic_pinned_count;   /* Pinned tokens from arabic_token_ids band */
    uint64_t generation;
    uint64_t budget_bytes;
    uint64_t live_lut_bytes;        /* < 1 MiB for 248,320 vocab (0 when shrunk to 0) */
    uint64_t live_slab_bytes;
    uint64_t live_total_bytes;      /* Exact 0 B on shrink_to_zero */
    uint64_t hits;
    uint64_t misses;
    uint64_t shrink_calls;
    uint64_t regrow_calls;
    uint64_t bytes_reclaimed_total;
    uint64_t last_shrink_lock_ns;
    uint64_t last_shrink_ns;
    uint64_t last_regrow_ns;
    bool     is_shrunk;
    bool     backing_file_open;
    bool     using_mmap;
} q4_embed_hotpin_stats_t;

void               q4_embed_hotpin_cfg_default(q4_embed_hotpin_cfg_t *cfg);
uint32_t           q4_embed_hotpin_row_bytes(uint32_t qtype, uint32_t embd_dim);

uint32_t           q4_embed_hotpin_estimate_capacity(uint32_t vocab_size,
                                                     uint32_t embd_dim,
                                                     uint32_t qtype,
                                                     uint64_t budget_bytes,
                                                     size_t *out_total_bytes);

/* Open raw/offset embedding table (e.g. embed_tokens.weight inside .q4rm at embd_data_off).
 * For 2-plane int8-row, pass row_scales_opt[vocab_size]; for BF16/F16 pass NULL. */
q4_embed_hotpin_t *q4_embed_hotpin_open_file(const char *path,
                                             uint64_t data_offset,
                                             const float *row_scales_opt,
                                             const q4_embed_hotpin_cfg_t *cfg,
                                             const q4_hotpin_priority_t *prio,
                                             int *out_err);

/* Open directly from a Harmony .q4rm container (validates header CRC32 and scans
 * Q4_TID_TOKEN_EMBD tensor descriptor: supports 1-plane BF16/F16 and V7 2-plane
 * INT8 Q4_QT_HVX_Q8_G64/Q4_QT_Q8_0 with FP16/BF16/FP32 scales + scale_exp_bias;
 * fails closed with Q4_HOTPIN_ERR_FORMAT on unsupported qtypes or OOB descriptors). */
q4_embed_hotpin_t *q4_embed_hotpin_open_q4rm(const char *q4rm_path,
                                             uint64_t budget_bytes,
                                             const q4_hotpin_priority_t *prio,
                                             bool retain_priority_for_regrow,
                                             int *out_err);

q4_embed_hotpin_t *q4_embed_hotpin_create_empty(const q4_embed_hotpin_cfg_t *cfg, int *out_err);

int                q4_embed_hotpin_insert_token(q4_embed_hotpin_t *eh,
                                                uint32_t token_id,
                                                const uint8_t *raw_row,
                                                float row_scale_f32,
                                                bool is_arabic_priority);

void               q4_embed_hotpin_destroy(q4_embed_hotpin_t *eh);

/* Thread-safe O(1) direct-mapped lookups (0-ULP parity, 0 heap allocs). */
q4_hotpin_status_t q4_embed_hotpin_lookup_fp32(q4_embed_hotpin_t *eh,
                                               uint32_t token_id,
                                               float *out_fp32,
                                               size_t out_floats);

q4_hotpin_status_t q4_embed_hotpin_lookup_bf16(q4_embed_hotpin_t *eh,
                                               uint32_t token_id,
                                               uint16_t *out_bf16,
                                               size_t out_elems);

q4_hotpin_status_t q4_embed_hotpin_lookup_raw(q4_embed_hotpin_t *eh,
                                              uint32_t token_id,
                                              uint8_t *out_raw,
                                              size_t out_raw_bytes,
                                              float *out_scale_opt);

uint32_t           q4_embed_hotpin_lookup_batch_fp32(q4_embed_hotpin_t *eh,
                                                     const uint32_t *token_ids,
                                                     uint32_t n_tokens,
                                                     float *out_fp32,
                                                     uint8_t *out_hit_flags);

/* Scoped read-guard (~1-2 ns inline O(1) token_to_slot[token_id] lookup). */
bool               q4_embed_hotpin_read_begin(const q4_embed_hotpin_t *eh,
                                              q4_embed_read_guard_t *guard);
void               q4_embed_hotpin_read_end(q4_embed_read_guard_t *guard);
q4_hotpin_status_t q4_embed_hotpin_lookup_fp32_guarded(const q4_embed_read_guard_t *guard,
                                                       uint32_t token_id,
                                                       float *out_fp32,
                                                       size_t out_floats);

static inline uint32_t q4_embed_hotpin_lookup_slot_fast(const q4_embed_read_guard_t *guard,
                                                        uint32_t token_id) {
    if (!guard || !guard->locked || !guard->token_to_slot || token_id >= guard->vocab_size) {
        return Q4_HOTPIN_SLOT_NONE;
    }
    uint32_t slot = guard->token_to_slot[token_id];
    return (slot < guard->active_slots) ? slot : Q4_HOTPIN_SLOT_NONE;
}

/* Elastic partial shrink (MADV_DONTNEED), full shrink-to-0B, and atomic regrow. */
uint64_t           q4_embed_hotpin_shrink(q4_embed_hotpin_t *eh, uint64_t target_budget_bytes);
uint64_t           q4_embed_hotpin_shrink_ex(q4_embed_hotpin_t *eh,
                                             uint64_t target_budget_bytes,
                                             bool keep_vma_dontneed);
uint64_t           q4_embed_hotpin_shrink_to_zero(q4_embed_hotpin_t *eh);
int                q4_embed_hotpin_regrow(q4_embed_hotpin_t *eh, uint64_t new_budget_bytes);
int                q4_embed_hotpin_regrow_ex(q4_embed_hotpin_t *eh,
                                             uint64_t new_budget_bytes,
                                             const q4_hotpin_priority_t *prio_opt);

bool               q4_embed_hotpin_contains(const q4_embed_hotpin_t *eh, uint32_t token_id);
void               q4_embed_hotpin_get_stats(const q4_embed_hotpin_t *eh,
                                             q4_embed_hotpin_stats_t *out);
void               q4_embed_hotpin_reset_counters(q4_embed_hotpin_t *eh);

/* =========================================================================
 * Component 3: Live `engram_ufs` Production Integration Bridge
 *              (Implemented in src/engram_ufs.c; supports V6/V8 Q4E2 Q4_LLOYD/
 *               Q4_SYM/I8 PLE LRU AND V7 2-plane int8row / BF16/F16 embed_tokens)
 * ========================================================================= */

struct q4_engram_ctx;

typedef struct q4_engram_lru_stats {
    uint64_t hits;                /* Live PLE LRU hits (0 UFS pread syscalls) */
    uint64_t misses;              /* Live PLE LRU misses */
    double   hit_rate;            /* hits / (hits + misses), 0.0 when 0 lookups */
    uint64_t bytes_resident;      /* Live PLE LRU resident VMA bytes (0 when disabled) */
    uint64_t warmseed_rows;       /* Rows pre-populated via Q4WS v1 warm-seed */
    bool     warmseed_loaded;     /* True iff a Q4WS v1 warm-seed is resident */
    uint32_t capacity_rows;       /* Active 8-way slot capacity (0 when disabled) */
    uint32_t used_rows;           /* Currently populated valid rows */
    uint32_t ways;                /* 8 for 8-way packed-nibble LRU (0 when disabled) */
    uint32_t qtype;               /* Backing Q4E2 qtype */
    uint64_t evictions;           /* Exact 8-way LRU evictions */
    uint64_t embd_hits;           /* Optional embed_tokens hot-pin hits */
    uint64_t embd_misses;         /* Optional embed_tokens hot-pin misses */
    uint64_t embd_bytes_resident; /* Optional embed_tokens hot-pin resident bytes */
} q4_engram_lru_stats_t;

/* Enable default elastic PLE LRU budget on `ctx` (16 MiB <= 8 GB, 64 MiB >= 12 GB). */
int                q4_engram_enable_default_lru(struct q4_engram_ctx *ctx,
                                                uint32_t total_ram_mb);

/* Fail-closed Q4WS v1 warm-seed loader into `ctx`'s live elastic PLE LRU. */
int64_t            q4_engram_load_warmseed_file(struct q4_engram_ctx *ctx,
                                                const char *q4ws_path);

/* Reclaim 100% of live PLE LRU resident bytes immediately (0 B resident). */
uint64_t           q4_engram_shrink_lru_to_zero(struct q4_engram_ctx *ctx);

/* Read clean V8 live cache statistics (`hits`, `misses`, `hit_rate`,
 * `bytes_resident`, `warmseed_loaded`, plus optional embed hot-pin counters). */
void               q4_engram_get_lru_stats(const struct q4_engram_ctx *ctx,
                                           q4_engram_lru_stats_t *out);

/* Access underlying `q4_ple_row_lru_t` handle attached to a Q4E2 `q4_engram_ctx` (or NULL). */
q4_ple_row_lru_t  *q4_engram_get_ple_lru(struct q4_engram_ctx *ctx);

/* Batched single-rdlock raw cache probe for `q4_engram_async.c` lookahead pool. */
uint32_t           q4_engram_cache_probe_batch_raw(struct q4_engram_ctx *ctx,
                                                   const uint64_t *row_ids,
                                                   uint32_t n_rows,
                                                   uint8_t *out_raw,
                                                   uint32_t raw_stride,
                                                   uint16_t *out_scales,
                                                   uint8_t *out_hit_flags);

/* Enable/disable optional elastic `q4_embed_hotpin_t` on attached `token_embd`
 * (supports BF16, F16, and V7 2-plane int8row; 0 disables cleanly). */
int                q4_engram_set_embed_hotpin_mb(struct q4_engram_ctx *ctx,
                                                 uint32_t cache_mb,
                                                 const q4_hotpin_priority_t *prio_opt);

#ifdef __cplusplus
}
#endif

#endif /* Q4_ENGRAM_HOTPIN_H */
