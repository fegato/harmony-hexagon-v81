/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_kv_snapshot.h - Crash-safe bounded LRU disk KV+GDN snapshot store (Q4KS)
 *
 * Clean-room C11 snapshot persistence for Qwen4-35B-A3B hybrid GDN + QSA states:
 *   - Bounded LRU disk budget (default <= 2.5 GiB = 2,684,354,560 bytes).
 *   - Keyed by FIPS 180-4 SHA-256 over (model_fp_sha256 || prompt_tokens[])
 *     with exact token-by-token verification on load (0 collision risk).
 *   - IEEE 802.3 CRC32 over BOTH 4 KiB header and full payload bytes.
 *   - Crash-safe atomic persistence: write .tmp -> fsync(fd) -> rename() -> fsync(dir).
 *   - Fail-closed corrupt/truncated/wrong-model file rejection (0 crashes, 0 leaks).
 *   - Supports Q4_PC_ANCHOR_PRE_THINK & Q4_PC_ANCHOR_POST_THINK multi-turn
 *     <think>-stripped prefix reuse.
 */
#ifndef Q4_KV_SNAPSHOT_H
#define Q4_KV_SNAPSHOT_H

#include "q4_runtime.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_MAGIC_KV_SNAPSHOT     0x534B3451u /* "Q4KS" LE */
#define Q4_KV_SNAPSHOT_VER       1u
#define Q4_KV_SNAPSHOT_HDR_BYTES 4096u
#define Q4_KVS_DEFAULT_MAX_BYTES (2560ULL * 1024ULL * 1024ULL) /* 2.5 GiB */

typedef struct q4_kv_snapshot_store q4_kv_snapshot_store_t;

typedef struct q4_kv_snapshot_stats {
    uint32_t entries;
    uint64_t total_disk_bytes;
    uint64_t max_disk_bytes;
    uint64_t saves;
    uint64_t lookups;
    uint64_t hits;
    uint64_t pre_think_hits;
    uint64_t evictions;
    uint64_t corrupt_rejected;
} q4_kv_snapshot_stats_t;

/* Pure IEEE 802.3 CRC32 helper (matches zlib crc32 / Q4E2 CRC32). */
uint32_t q4_kv_snapshot_crc32_update(uint32_t crc, const void *data, size_t len);
uint32_t q4_kv_snapshot_crc32(const void *data, size_t len);

/* Compute prompt+model fingerprint: SHA-256(model_fp_sha256[32] || tokens[0..n_tokens-1]). */
void q4_kv_snapshot_fingerprint(const uint8_t model_fp_sha256[32],
                                const int32_t *tokens,
                                uint32_t n_tokens,
                                uint8_t out_sha256[32]);

/* Open/scan a crash-safe bounded LRU snapshot store directory.
 * If max_disk_bytes == 0, defaults to Q4_KVS_DEFAULT_MAX_BYTES (2.5 GiB).
 * Orphan .tmp files and corrupt/truncated .q4ks files are rejected safely on scan. */
q4_kv_snapshot_store_t *q4_kv_snapshot_open(const char *dir_path,
                                            const uint8_t model_fp_sha256[32],
                                            uint64_t max_disk_bytes);

void q4_kv_snapshot_close(q4_kv_snapshot_store_t *store);

/* Atomic save (tmp -> fsync -> rename -> dir fsync) with LRU byte-cap eviction.
 * Returns 0 on success, -1 on error (never leaves partial files behind). */
int q4_kv_snapshot_save(q4_kv_snapshot_store_t *store,
                        const int32_t *tokens,
                        uint32_t n_tokens,
                        uint8_t anchor_kind,
                        const q4_prefix_state_t *state);

/* Load exact matching prefix snapshot, verifying header CRC32, model_fp, prompt SHA-256,
 * payload CRC32, and exact token-by-token equality.
 * Returns 1 on hit, 0 on miss, -1 on error/corrupt file rejected. */
int q4_kv_snapshot_load_exact(q4_kv_snapshot_store_t *store,
                              const int32_t *tokens,
                              uint32_t n_tokens,
                              q4_prefix_state_t *out_state,
                              uint8_t *out_anchor_kind);

/* Canonical alias for q4_kv_snapshot_load_exact (exact CRC32-verified restore). */
int q4_kv_snapshot_load(q4_kv_snapshot_store_t *store,
                        const int32_t *tokens,
                        uint32_t n_tokens,
                        q4_prefix_state_t *out_state,
                        uint8_t *out_anchor_kind);

/* Load longest exact matching prefix <= max_match_len (0 -> n_tokens).
 * Ideal for multi-turn <think>-stripped reuse: finds longest saved PRE_THINK /
 * POST_THINK / SYSTEM / EXACT anchor matching the incoming prompt prefix.
 * Returns 1 on hit, 0 on miss, -1 on error. */
int q4_kv_snapshot_load_best(q4_kv_snapshot_store_t *store,
                             const int32_t *tokens,
                             uint32_t n_tokens,
                             uint32_t max_match_len,
                             q4_prefix_state_t *out_state,
                             uint32_t *out_matched_len,
                             uint8_t *out_anchor_kind);

void q4_kv_snapshot_get_stats(const q4_kv_snapshot_store_t *store,
                              q4_kv_snapshot_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_KV_SNAPSHOT_H */
