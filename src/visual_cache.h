/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * visual_cache.h - Bounded Content-Hashed LRU Visual Embedding Cache (Q4V1)
 *
 * Eliminates redundant 27L ViT passes during multi-turn CUA and Cookbook Studio
 * loops by caching [n_tokens, 2048] FP32 embeddings keyed by SHA-256 + FNV-1a
 * of raw image payload bytes salted with preprocessing grid dimensions & options.
 */
#ifndef Q4_VISUAL_CACHE_H
#define Q4_VISUAL_CACHE_H

#include "vision_enc.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_VIS_CACHE_DEFAULT_ENTRIES 32u
#define Q4_VIS_CACHE_DEFAULT_BYTES   (64u * 1024u * 1024u) /* 64 MiB cap */

typedef struct q4_visual_cache_key {
    uint8_t  sha256[32];
    uint64_t fnv1a;
    uint64_t payload_bytes;
    uint32_t src_w;
    uint32_t src_h;
    uint32_t min_pixels;
    uint32_t max_pixels;
    uint32_t flags; /* bit0: override_min_pixels, bit1: merger_gelu_tanh */
} q4_visual_cache_key_t;

typedef struct q4_visual_cache_stats {
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint32_t entries;
    uint32_t max_entries;
    size_t   bytes_used;
    size_t   max_bytes;
} q4_visual_cache_stats_t;

typedef struct q4_visual_cache q4_visual_cache_t;

/* Compute collision-resistant content key over raw image payload + preprocessing grid opts. */
void q4_visual_cache_make_key(const void *payload,
                              size_t payload_len,
                              const char *q4v_path,
                              uint32_t src_w,
                              uint32_t src_h,
                              const q4_vis_encode_opts_t *opts,
                              q4_visual_cache_key_t *out_key);

/* Create/destroy/clear thread-safe bounded LRU visual embedding cache.
 * Passing 0 for max_entries or max_bytes uses Q4_VIS_CACHE_DEFAULT_*. */
q4_visual_cache_t *q4_visual_cache_create(uint32_t max_entries, size_t max_bytes);
void               q4_visual_cache_destroy(q4_visual_cache_t *c);
void               q4_visual_cache_clear(q4_visual_cache_t *c);

/* Lookup by content key. On hit, deep-copies embedding into `out_emb` (caller owns and
 * frees via q4_vis_emb_free()), promotes entry to MRU, increments hits, returns true. */
bool q4_visual_cache_get(q4_visual_cache_t *c,
                         const q4_visual_cache_key_t *key,
                         q4_vis_emb_t *out_emb);

/* Insert/update embedding under `key`, evicting LRU entries to enforce both
 * max_entries and max_bytes caps. Returns 0 on success, -1 if item > max_bytes or OOM. */
int q4_visual_cache_put(q4_visual_cache_t *c,
                        const q4_visual_cache_key_t *key,
                        const q4_vis_emb_t *emb);

void q4_visual_cache_get_stats(const q4_visual_cache_t *c, q4_visual_cache_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* Q4_VISUAL_CACHE_H */
