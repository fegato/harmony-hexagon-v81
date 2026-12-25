/* SPDX-License-Identifier: Apache-2.0 */
/*
 * q4_stridekv.c - Periodic Top-K Block Reuse & Cold KV Working-Set Cache
 *                 for Qwen4-35B-A3B 10L QSA Sparse Attention & 1M UFS Paging
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "q4_stridekv.h"
#include "q4_kv_streamer.h"
#include "q4_runtime.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#endif

#define SKV_INVALID_U16  0xFFFFu
#define SKV_EMPTY_KEY    0xFFFFFFFFu

/* =========================================================================
 * Internal Data Structures
 * ========================================================================= */

typedef struct skv_layer_snap {
    bool     initialized;
    bool     force_retrieve;
    uint8_t  force_reason;          /* q4_stridekv_reason_t */
    bool     has_qi_ref;
    uint32_t visible_0;             /* seq_len >> 2 at last retrieve */
    uint32_t last_retrieve_seq_len; /* Committed seq_len at last retrieve */
    uint32_t snap_evicted_pages;    /* ring_evicted_pages[layer] at last retrieve */
    uint32_t n_hist_blocks;         /* <= Q4_STRIDEKV_MAX_TOPK_BLOCKS */
    uint32_t hist_blocks[Q4_STRIDEKV_MAX_TOPK_BLOCKS];
    float    qi_ref[Q4_STRIDEKV_IDX_Q_FLOATS];
} skv_layer_snap_t;

typedef struct skv_req_state {
    skv_layer_snap_t committed[Q4_STRIDEKV_MAX_LAYERS];
    skv_layer_snap_t pending[Q4_STRIDEKV_MAX_LAYERS];
    bool             pending_valid[Q4_STRIDEKV_MAX_LAYERS];
    uint32_t         committed_seq_len;
} skv_req_state_t;

/* Per-layer fixed-budget planar cold R=4 KV working-set cache.
 * Uses open-addressing hash table with backward-shift deletion (0 tombstones forever!)
 * and intrusive doubly-linked LRU with sink-block protection. */
typedef struct skv_ws_layer {
    uint32_t  cap_blocks;    /* <= Q4_STRIDEKV_MAX_WS_BLKS_LAYER */
    uint32_t  ht_cap;        /* Power of two >= 2 * cap_blocks */
    uint32_t  ht_mask;
    uint32_t  count;
    uint16_t  lru_head;      /* MRU slot */
    uint16_t  lru_tail;      /* LRU eviction victim */

    uint32_t *ht_keys;       /* [ht_cap], SKV_EMPTY_KEY = empty */
    uint16_t *ht_slots;      /* [ht_cap] */
    uint32_t *slot_keys;     /* [cap_blocks], SKV_EMPTY_KEY = free */
    uint16_t *lru_prev;      /* [cap_blocks] */
    uint16_t *lru_next;      /* [cap_blocks] */
    uint8_t  *slot_pinned;   /* [cap_blocks], 1 = sink block pinned */

    /* Contiguous 4 KiB-aligned planar payload slab: [K | V | S] */
    uint8_t  *slab;
    size_t    slab_bytes;
    uint8_t  *k_base;        /* cap_blocks * 4 * k_bpt */
    uint8_t  *v_base;        /* cap_blocks * 4 * v_bpt */
    uint8_t  *s_base;        /* cap_blocks * 4 * s_bpt (NULL if s_bpt == 0) */
} skv_ws_layer_t;

struct q4_stridekv {
    q4_stridekv_config_t cfg;
    uint32_t topk_blocks;
    uint32_t dense_exact_max;
    uint32_t effective_max_token_lag;

    /* Planar KV geometry for working-set cache */
    uint32_t k_bpt;
    uint32_t v_bpt;
    uint32_t s_bpt;
    uint32_t k_blk_bytes;     /* 4 * k_bpt */
    uint32_t v_blk_bytes;     /* 4 * v_bpt */
    uint32_t s_blk_bytes;     /* 4 * s_bpt */
    uint32_t blk_disk_bytes;  /* 4 KiB-aligned disk sector bytes per R=4 block */
    uint32_t ws_cap_per_layer;

    /* Global synchronized decode clock & step transaction state */
    uint64_t global_decode_step;
    bool     step_active;
    bool     step_is_prefill;
    bool     step_is_verify;
    bool     step_is_global_reuse;
    uint32_t verify_req_id;
    uint32_t verify_pos_start;
    uint32_t verify_batch_k;

    /* Per-layer hot-ring eviction watermark (in 64-token pages) */
    uint32_t ring_evicted_pages[Q4_STRIDEKV_MAX_LAYERS];

    /* Per-request state array [cfg.max_reqs] */
    skv_req_state_t *reqs;

    /* Per-layer cold KV working-set cache [cfg.n_layers] */
    skv_ws_layer_t  *ws_layers;
    uint64_t         ws_epoch;
    uint64_t         ws_ram_bytes;

    /* Cumulative telemetry */
    q4_stridekv_stats_t stats;

    bool            mu_init;
    pthread_mutex_t mu;
};

/* =========================================================================
 * Small Pure Helpers
 * ========================================================================= */

static inline uint32_t skv_next_pow2(uint32_t v) {
    uint32_t p = 1u;
    while (p < v && p < (1u << 30u)) p <<= 1u;
    return p;
}

static inline uint32_t skv_hash_u32(uint32_t x) {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

static int skv_cmp_u32_asc(const void *pa, const void *pb) {
    uint32_t a = *(const uint32_t *)pa;
    uint32_t b = *(const uint32_t *)pb;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

static uint32_t skv_effective_lag(const q4_stridekv_config_t *cfg) {
    if (cfg->retrieve_stride <= 1u) return 0u;
    if (cfg->max_token_lag > 0u) return cfg->max_token_lag;
    uint32_t d = cfg->retrieve_stride * 2u;
    if (d < cfg->max_verify_k) d = cfg->max_verify_k;
    if (d > Q4_STRIDEKV_MAX_VERIFY_K * 2u) d = Q4_STRIDEKV_MAX_VERIFY_K * 2u;
    return d;
}

/* Compute cosine similarity of two 512-float 4-head indexer queries.
 * Returns false (fail-closed) if any element is non-finite or either norm <= 1e-8f. */
static bool skv_query_cosine_safe(const float *a, const float *b, float *out_cos) {
    if (!a || !b || !out_cos) return false;
    double dot = 0.0;
    double na  = 0.0;
    double nb  = 0.0;
    for (uint32_t i = 0u; i < Q4_STRIDEKV_IDX_Q_FLOATS; i++) {
        float fa = a[i];
        float fb = b[i];
        if (!isfinite(fa) || !isfinite(fb)) {
            *out_cos = 0.0f;
            return false;
        }
        double da = (double)fa;
        double db = (double)fb;
        dot += da * db;
        na  += da * da;
        nb  += db * db;
    }
    double denom = sqrt(na) * sqrt(nb);
    if (!isfinite(denom) || sqrt(na) <= 1e-8 || sqrt(nb) <= 1e-8 || denom <= 1e-16) {
        *out_cos = 0.0f;
        return false;
    }
    double c = dot / denom;
    if (!isfinite(c)) {
        *out_cos = 0.0f;
        return false;
    }
    if (c >  1.0) c =  1.0;
    if (c < -1.0) c = -1.0;
    *out_cos = (float)c;
    return true;
}

static size_t skv_calc_ws_slab_bytes(uint32_t cap_blocks,
                                     uint32_t k_blk, uint32_t v_blk, uint32_t s_blk,
                                     size_t *out_v_off, size_t *out_s_off) {
    const size_t align = 128u;
    size_t k_sz = (size_t)cap_blocks * (size_t)k_blk;
    size_t v_off = (k_sz + align - 1u) & ~(align - 1u);
    size_t v_sz = (size_t)cap_blocks * (size_t)v_blk;
    size_t s_off = (v_off + v_sz + align - 1u) & ~(align - 1u);
    size_t s_sz = (size_t)cap_blocks * (size_t)s_blk;
    size_t tot  = s_off + s_sz;
    const size_t palign = q4_page_align_bytes();
    tot = (tot + palign - 1u) & ~(palign - 1u);
    if (out_v_off) *out_v_off = v_off;
    if (out_s_off) *out_s_off = s_off;
    return tot;
}

/* =========================================================================
 * Per-Layer Working-Set Hash Table (Backward-Shift Delete) & LRU Helpers
 * ========================================================================= */

static void ws_lru_remove(skv_ws_layer_t *wl, uint16_t slot) {
    uint16_t prev = wl->lru_prev[slot];
    uint16_t next = wl->lru_next[slot];
    if (prev != SKV_INVALID_U16) wl->lru_next[prev] = next;
    else wl->lru_head = next;
    if (next != SKV_INVALID_U16) wl->lru_prev[next] = prev;
    else wl->lru_tail = prev;
    wl->lru_prev[slot] = SKV_INVALID_U16;
    wl->lru_next[slot] = SKV_INVALID_U16;
}

static void ws_lru_push_front(skv_ws_layer_t *wl, uint16_t slot) {
    wl->lru_prev[slot] = SKV_INVALID_U16;
    wl->lru_next[slot] = wl->lru_head;
    if (wl->lru_head != SKV_INVALID_U16) wl->lru_prev[wl->lru_head] = slot;
    else wl->lru_tail = slot;
    wl->lru_head = slot;
}

static uint16_t ws_ht_find(const skv_ws_layer_t *wl, uint32_t key) {
    if (!wl || !wl->ht_keys || wl->ht_cap == 0u || key == SKV_EMPTY_KEY) {
        return SKV_INVALID_U16;
    }
    uint32_t idx = skv_hash_u32(key) & wl->ht_mask;
    for (uint32_t step = 0u; step < wl->ht_cap; step++) {
        uint32_t k = wl->ht_keys[idx];
        if (k == key) return wl->ht_slots[idx];
        if (k == SKV_EMPTY_KEY) return SKV_INVALID_U16;
        idx = (idx + 1u) & wl->ht_mask;
    }
    return SKV_INVALID_U16;
}

static bool ws_ht_insert(skv_ws_layer_t *wl, uint32_t key, uint16_t slot) {
    if (!wl || !wl->ht_keys || wl->ht_cap == 0u || key == SKV_EMPTY_KEY) return false;
    uint32_t idx = skv_hash_u32(key) & wl->ht_mask;
    for (uint32_t step = 0u; step < wl->ht_cap; step++) {
        uint32_t k = wl->ht_keys[idx];
        if (k == SKV_EMPTY_KEY || k == key) {
            wl->ht_keys[idx]  = key;
            wl->ht_slots[idx] = slot;
            return true;
        }
        idx = (idx + 1u) & wl->ht_mask;
    }
    return false;
}

/* Linear-probing backward-shift deletion (0 tombstones forever). */
static void ws_ht_erase(skv_ws_layer_t *wl, uint32_t key) {
    if (!wl || !wl->ht_keys || wl->ht_cap == 0u || key == SKV_EMPTY_KEY) return;
    uint32_t pos = skv_hash_u32(key) & wl->ht_mask;
    bool found = false;
    for (uint32_t step = 0u; step < wl->ht_cap; step++) {
        uint32_t k = wl->ht_keys[pos];
        if (k == key) { found = true; break; }
        if (k == SKV_EMPTY_KEY) return;
        pos = (pos + 1u) & wl->ht_mask;
    }
    if (!found) return;

    uint32_t hole = pos;
    uint32_t cur  = (hole + 1u) & wl->ht_mask;
    while (wl->ht_keys[cur] != SKV_EMPTY_KEY) {
        uint32_t home = skv_hash_u32(wl->ht_keys[cur]) & wl->ht_mask;
        uint32_t dist_cur  = (cur  - home) & wl->ht_mask;
        uint32_t dist_hole = (hole - home) & wl->ht_mask;
        if (dist_hole < dist_cur) {
            wl->ht_keys[hole]  = wl->ht_keys[cur];
            wl->ht_slots[hole] = wl->ht_slots[cur];
            hole = cur;
        }
        cur = (cur + 1u) & wl->ht_mask;
    }
    wl->ht_keys[hole]  = SKV_EMPTY_KEY;
    wl->ht_slots[hole] = SKV_INVALID_U16;
}

static void ws_layer_clear_meta(skv_ws_layer_t *wl) {
    if (!wl || wl->cap_blocks == 0u) return;
    if (wl->ht_keys) {
        for (uint32_t i = 0u; i < wl->ht_cap; i++) {
            wl->ht_keys[i]  = SKV_EMPTY_KEY;
            wl->ht_slots[i] = SKV_INVALID_U16;
        }
    }
    if (wl->slot_keys) {
        for (uint32_t i = 0u; i < wl->cap_blocks; i++) {
            wl->slot_keys[i]   = SKV_EMPTY_KEY;
            wl->lru_prev[i]    = SKV_INVALID_U16;
            wl->lru_next[i]    = SKV_INVALID_U16;
            wl->slot_pinned[i] = 0u;
        }
    }
    wl->count    = 0u;
    wl->lru_head = SKV_INVALID_U16;
    wl->lru_tail = SKV_INVALID_U16;
}

static void ws_layer_free(skv_ws_layer_t *wl) {
    if (!wl) return;
    free(wl->ht_keys);
    free(wl->ht_slots);
    free(wl->slot_keys);
    free(wl->lru_prev);
    free(wl->lru_next);
    free(wl->slot_pinned);
    free(wl->slab);
    memset(wl, 0, sizeof(*wl));
    wl->lru_head = SKV_INVALID_U16;
    wl->lru_tail = SKV_INVALID_U16;
}

static int ws_layer_ensure_slab_locked(q4_stridekv_t *skv, uint32_t layer) {
    skv_ws_layer_t *wl = &skv->ws_layers[layer];
    if (wl->cap_blocks == 0u) return -1;
    if (wl->slab != NULL) return 0;

    size_t v_off = 0u, s_off = 0u;
    size_t need = skv_calc_ws_slab_bytes(wl->cap_blocks,
                                         skv->k_blk_bytes,
                                         skv->v_blk_bytes,
                                         skv->s_blk_bytes,
                                         &v_off, &s_off);
    void *p = NULL;
    if (posix_memalign(&p, q4_page_align_bytes(), need) != 0 || !p) {
        return -1;
    }
    memset(p, 0, need);
    wl->slab       = (uint8_t *)p;
    wl->slab_bytes = need;
    wl->k_base     = wl->slab;
    wl->v_base     = wl->slab + v_off;
    wl->s_base     = (skv->s_blk_bytes > 0u) ? (wl->slab + s_off) : NULL;
    skv->ws_ram_bytes += (uint64_t)need;
    return 0;
}

static void ws_layer_erase_key_locked(skv_ws_layer_t *wl, uint32_t key) {
    uint16_t slot = ws_ht_find(wl, key);
    if (slot == SKV_INVALID_U16 || slot >= wl->cap_blocks) return;
    ws_ht_erase(wl, key);
    ws_lru_remove(wl, slot);
    wl->slot_keys[slot]   = SKV_EMPTY_KEY;
    wl->slot_pinned[slot] = 0u;
    if (wl->count > 0u) wl->count--;
}

static void ws_layer_put_locked(q4_stridekv_t *skv, uint32_t layer,
                                uint32_t blk_id,
                                const uint8_t *k_src,
                                const uint8_t *v_src,
                                const uint8_t *s_src) {
    if (blk_id == SKV_EMPTY_KEY) return;
    skv_ws_layer_t *wl = &skv->ws_layers[layer];
    if (wl->cap_blocks == 0u || !wl->slab) return;

    const uint8_t is_sink = (blk_id < skv->cfg.sink_blocks) ? 1u : 0u;
    uint16_t slot = ws_ht_find(wl, blk_id);
    if (slot != SKV_INVALID_U16 && slot < wl->cap_blocks) {
        ws_lru_remove(wl, slot);
        ws_lru_push_front(wl, slot);
        wl->slot_pinned[slot] = is_sink;
    } else {
        if (wl->count < wl->cap_blocks) {
            /* Find first free slot */
            slot = SKV_INVALID_U16;
            for (uint32_t i = 0u; i < wl->cap_blocks; i++) {
                if (wl->slot_keys[i] == SKV_EMPTY_KEY) {
                    slot = (uint16_t)i;
                    break;
                }
            }
            if (slot == SKV_INVALID_U16) return;
            if (!ws_ht_insert(wl, blk_id, slot)) return;
            wl->slot_keys[slot]   = blk_id;
            wl->slot_pinned[slot] = is_sink;
            ws_lru_push_front(wl, slot);
            wl->count++;
        } else {
            /* Evict LRU unpinned victim (fall back to lru_tail if all slots pinned) */
            uint16_t vic = wl->lru_tail;
            while (vic != SKV_INVALID_U16 && wl->slot_pinned[vic]) {
                vic = wl->lru_prev[vic];
            }
            if (vic == SKV_INVALID_U16) vic = wl->lru_tail;
            if (vic == SKV_INVALID_U16 || vic >= wl->cap_blocks) return;

            uint32_t old_key = wl->slot_keys[vic];
            if (old_key != SKV_EMPTY_KEY) ws_ht_erase(wl, old_key);
            ws_lru_remove(wl, vic);
            if (!ws_ht_insert(wl, blk_id, vic)) {
                wl->slot_keys[vic]   = SKV_EMPTY_KEY;
                wl->slot_pinned[vic] = 0u;
                if (wl->count > 0u) wl->count--;
                return;
            }
            slot = vic;
            wl->slot_keys[slot]   = blk_id;
            wl->slot_pinned[slot] = is_sink;
            ws_lru_push_front(wl, slot);
        }
    }

    if (k_src && skv->k_blk_bytes > 0u) {
        memcpy(wl->k_base + (size_t)slot * skv->k_blk_bytes, k_src, skv->k_blk_bytes);
    }
    if (v_src && skv->v_blk_bytes > 0u) {
        memcpy(wl->v_base + (size_t)slot * skv->v_blk_bytes, v_src, skv->v_blk_bytes);
    }
    if (s_src && wl->s_base && skv->s_blk_bytes > 0u) {
        memcpy(wl->s_base + (size_t)slot * skv->s_blk_bytes, s_src, skv->s_blk_bytes);
    }
}

/* =========================================================================
 * Public Configuration & Validation
 * ========================================================================= */

void q4_stridekv_config_default(q4_stridekv_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->retrieve_stride            = 1u; /* Disabled by default (0 B overhead) */
    cfg->n_layers                   = Q4_STRIDEKV_QSA_LAYERS;
    cfg->max_reqs                   = 1u;
    cfg->topk_budget_tokens         = Q4_STRIDEKV_DEFAULT_BUDGET;
    cfg->ring_cap_toks              = 14336u;
    cfg->verify_runway_toks         = 64u;
    cfg->gather_cap_blocks          = 4096u;
    cfg->max_verify_k               = Q4_STRIDEKV_MAX_VERIFY_K;
    cfg->sink_blocks                = 1u;
    cfg->recent_blocks              = 4u;
    cfg->max_token_lag              = 0u; /* auto */
    cfg->drift_cos_thresh           = 0.0f;
    cfg->drift_on_spec_reject       = true;
    cfg->kv_format                  = Q4_KV_FMT_K8V4_G64;
    cfg->ws_cache_blocks_per_layer  = 0u; /* auto */
    cfg->ws_cache_max_bytes         = 0ULL;
    cfg->enable_ws_cache_at_stride1 = false;
}

void q4_stridekv_config_for_ram_tier(q4_stridekv_config_t *cfg,
                                     uint32_t total_ram_mb,
                                     uint32_t retrieve_stride) {
    if (!cfg) return;
    q4_stridekv_config_default(cfg);
    cfg->retrieve_stride = (retrieve_stride == 0u) ? 1u : retrieve_stride;
    if (total_ram_mb < 10000u) {
        /* 8 GB tier: strict 8 MiB cold-KV WS ceiling (256 R=4 blks/L K8V4 = 7.81 MiB) */
        cfg->ring_cap_toks             = 4096u;
        cfg->ws_cache_max_bytes        = 8ULL * 1024ULL * 1024ULL;
        cfg->ws_cache_blocks_per_layer = (cfg->retrieve_stride > 1u) ? 256u : 0u;
    } else if (total_ram_mb < 14500u) {
        /* 12 GB tier: 16 MiB ceiling (512 R=4 blks/L K8V4 = 15.625 MiB) */
        cfg->ring_cap_toks             = 8192u;
        cfg->ws_cache_max_bytes        = 16ULL * 1024ULL * 1024ULL;
        cfg->ws_cache_blocks_per_layer = (cfg->retrieve_stride > 1u) ? 512u : 0u;
    } else {
        /* 16 GB+ flagship tier: full 14,336 hot ring + full 512-blk/L working set */
        cfg->ring_cap_toks             = 14336u;
        cfg->ws_cache_max_bytes        = 16ULL * 1024ULL * 1024ULL;
        cfg->ws_cache_blocks_per_layer = (cfg->retrieve_stride > 1u) ? 512u : 0u;
    }
}

int q4_stridekv_validate_config(const q4_stridekv_config_t *cfg) {
    if (!cfg) return -1;
    if (cfg->retrieve_stride < 1u || cfg->retrieve_stride > Q4_STRIDEKV_MAX_STRIDE) return -1;
    if (cfg->n_layers < 1u || cfg->n_layers > Q4_STRIDEKV_MAX_LAYERS) return -1;
    if (cfg->max_reqs < 1u || cfg->max_reqs > Q4_STRIDEKV_MAX_REQS) return -1;
    if (cfg->topk_budget_tokens < 4u || cfg->topk_budget_tokens > Q4_STRIDEKV_DEFAULT_BUDGET ||
        (cfg->topk_budget_tokens & 3u) != 0u) {
        return -1;
    }
    if (cfg->max_verify_k < 1u || cfg->max_verify_k > Q4_STRIDEKV_MAX_VERIFY_K) return -1;
    if (cfg->sink_blocks > Q4_STRIDEKV_MAX_SINK_BLOCKS) return -1;
    if (cfg->recent_blocks > Q4_STRIDEKV_MAX_RECENT_BLOCKS) return -1;
    if (cfg->ws_cache_blocks_per_layer > Q4_STRIDEKV_MAX_WS_BLKS_LAYER) return -1;
    if (!isfinite(cfg->drift_cos_thresh) ||
        cfg->drift_cos_thresh < 0.0f || cfg->drift_cos_thresh > 1.0f) {
        return -1;
    }
    if (cfg->kv_format != Q4_KV_FMT_FP16 &&
        cfg->kv_format != Q4_KV_FMT_INT8_SYM &&
        cfg->kv_format != Q4_KV_FMT_BF16 &&
        cfg->kv_format != Q4_KV_FMT_K8V4_G64) {
        return -1;
    }
    if (cfg->ring_cap_toks > 0u) {
        if (cfg->ring_cap_toks < 256u || (cfg->ring_cap_toks & 63u) != 0u) return -1;
        if (cfg->verify_runway_toks >= cfg->ring_cap_toks) return -1;
        /* Pinned hot-ring capacity invariant (matching vllm#77427):
         * newly generated tokens across one stride window must never evict mid-stride. */
        if (cfg->retrieve_stride > 1u) {
            uint32_t hot_toks = cfg->ring_cap_toks - cfg->verify_runway_toks;
            uint32_t max_win  = cfg->max_verify_k * cfg->retrieve_stride;
            if (max_win > hot_toks) return -1;
        }
    }
    return 0;
}

/* =========================================================================
 * Lifecycle: Create / Destroy / Reset / Invalidate
 * ========================================================================= */

q4_stridekv_t *q4_stridekv_create(const q4_stridekv_config_t *cfg_in) {
    q4_stridekv_config_t cfg;
    if (cfg_in) cfg = *cfg_in;
    else q4_stridekv_config_default(&cfg);

    if (q4_stridekv_validate_config(&cfg) != 0) return NULL;

    q4_stridekv_t *skv = (q4_stridekv_t *)calloc(1u, sizeof(*skv));
    if (!skv) return NULL;

    skv->cfg                     = cfg;
    skv->topk_blocks             = cfg.topk_budget_tokens >> 2u;
    skv->dense_exact_max         = q4_stridekv_dense_exact_max_nkv(cfg.topk_budget_tokens);
    skv->effective_max_token_lag = skv_effective_lag(&cfg);

    uint64_t kb = 0ULL, vb = 0ULL, sb = 0ULL;
    q4_kv_format_strides(cfg.kv_format, &kb, &vb, &sb);
    skv->k_bpt          = (uint32_t)kb;
    skv->v_bpt          = (uint32_t)vb;
    skv->s_bpt          = (uint32_t)sb;
    skv->k_blk_bytes    = skv->k_bpt * Q4_STRIDEKV_BLOCK_RATIO;
    skv->v_blk_bytes    = skv->v_bpt * Q4_STRIDEKV_BLOCK_RATIO;
    skv->s_blk_bytes    = skv->s_bpt * Q4_STRIDEKV_BLOCK_RATIO;
    skv->blk_disk_bytes = q4_kv_block_disk_bytes(cfg.kv_format);

    /* Resolve working-set cache capacity (strictly 0 B when stride==1 unless explicitly opted in). */
    uint32_t ws_cap = 0u;
    if (cfg.retrieve_stride > 1u || cfg.enable_ws_cache_at_stride1) {
        ws_cap = (cfg.ws_cache_blocks_per_layer > 0u)
               ? cfg.ws_cache_blocks_per_layer
               : skv->topk_blocks;
        if (ws_cap > Q4_STRIDEKV_MAX_WS_BLKS_LAYER) ws_cap = Q4_STRIDEKV_MAX_WS_BLKS_LAYER;
        if (cfg.ws_cache_max_bytes > 0ULL) {
            uint64_t per_blk_tot = (uint64_t)(skv->k_blk_bytes + skv->v_blk_bytes + skv->s_blk_bytes);
            uint64_t per_layer_cap_b = cfg.ws_cache_max_bytes / (uint64_t)cfg.n_layers;
            uint32_t fit = (per_blk_tot > 0ULL) ? (uint32_t)(per_layer_cap_b / per_blk_tot) : 0u;
            if (fit > ws_cap) fit = ws_cap;
            /* Ensure page-aligned slab + HT/LRU metadata across all layers strictly respects ws_cache_max_bytes */
            while (fit > 0u) {
                size_t sb_one = skv_calc_ws_slab_bytes(fit, skv->k_blk_bytes,
                                                       skv->v_blk_bytes, skv->s_blk_bytes,
                                                       NULL, NULL);
                uint32_t ht_c = skv_next_pow2(fit * 2u);
                uint64_t meta_one = (uint64_t)ht_c * (sizeof(uint32_t) + sizeof(uint16_t))
                                  + (uint64_t)fit * (sizeof(uint32_t) + sizeof(uint16_t) * 2u + sizeof(uint8_t));
                if (((uint64_t)sb_one + meta_one) * (uint64_t)cfg.n_layers <= cfg.ws_cache_max_bytes) {
                    break;
                }
                fit--;
            }
            ws_cap = fit;
        }
    }
    skv->ws_cap_per_layer = ws_cap;

    skv->reqs = (skv_req_state_t *)calloc(cfg.max_reqs, sizeof(skv_req_state_t));
    if (!skv->reqs) {
        free(skv);
        return NULL;
    }

    skv->ws_layers = (skv_ws_layer_t *)calloc(cfg.n_layers, sizeof(skv_ws_layer_t));
    if (!skv->ws_layers) {
        free(skv->reqs);
        free(skv);
        return NULL;
    }

    for (uint32_t l = 0u; l < cfg.n_layers; l++) {
        skv_ws_layer_t *wl = &skv->ws_layers[l];
        wl->lru_head = SKV_INVALID_U16;
        wl->lru_tail = SKV_INVALID_U16;
        if (ws_cap > 0u) {
            wl->cap_blocks = ws_cap;
            wl->ht_cap     = skv_next_pow2(ws_cap * 2u);
            wl->ht_mask    = wl->ht_cap - 1u;
            wl->ht_keys     = (uint32_t *)malloc((size_t)wl->ht_cap * sizeof(uint32_t));
            wl->ht_slots    = (uint16_t *)malloc((size_t)wl->ht_cap * sizeof(uint16_t));
            wl->slot_keys   = (uint32_t *)malloc((size_t)ws_cap * sizeof(uint32_t));
            wl->lru_prev    = (uint16_t *)malloc((size_t)ws_cap * sizeof(uint16_t));
            wl->lru_next    = (uint16_t *)malloc((size_t)ws_cap * sizeof(uint16_t));
            wl->slot_pinned = (uint8_t  *)malloc((size_t)ws_cap * sizeof(uint8_t));
            if (!wl->ht_keys || !wl->ht_slots || !wl->slot_keys ||
                !wl->lru_prev || !wl->lru_next || !wl->slot_pinned) {
                q4_stridekv_destroy(skv);
                return NULL;
            }
            ws_layer_clear_meta(wl);
        }
    }

    skv->ws_epoch = 1ULL;
    pthread_mutex_init(&skv->mu, NULL);
    skv->mu_init = true;
    return skv;
}

void q4_stridekv_destroy(q4_stridekv_t *skv) {
    if (!skv) return;
    if (skv->ws_layers) {
        for (uint32_t l = 0u; l < skv->cfg.n_layers; l++) {
            ws_layer_free(&skv->ws_layers[l]);
        }
        free(skv->ws_layers);
    }
    free(skv->reqs);
    if (skv->mu_init) {
        pthread_mutex_destroy(&skv->mu);
    }
    free(skv);
}

void q4_stridekv_reset(q4_stridekv_t *skv) {
    if (!skv) return;
    pthread_mutex_lock(&skv->mu);
    memset(skv->reqs, 0, (size_t)skv->cfg.max_reqs * sizeof(skv_req_state_t));
    memset(skv->ring_evicted_pages, 0, sizeof(skv->ring_evicted_pages));
    skv->global_decode_step   = 0ULL;
    skv->step_active          = false;
    skv->step_is_prefill      = false;
    skv->step_is_verify       = false;
    skv->step_is_global_reuse = false;
    skv->ws_epoch++;
    for (uint32_t l = 0u; l < skv->cfg.n_layers; l++) {
        ws_layer_clear_meta(&skv->ws_layers[l]);
    }
    pthread_mutex_unlock(&skv->mu);
}

void q4_stridekv_reset_req(q4_stridekv_t *skv, uint32_t req_id) {
    if (!skv || req_id >= skv->cfg.max_reqs) return;
    pthread_mutex_lock(&skv->mu);
    memset(&skv->reqs[req_id], 0, sizeof(skv_req_state_t));
    if (skv->step_is_verify && skv->verify_req_id == req_id) {
        skv->step_is_verify = false;
        skv->step_active    = false;
    }
    pthread_mutex_unlock(&skv->mu);
}

void q4_stridekv_invalidate_from(q4_stridekv_t *skv, uint32_t req_id, uint32_t new_seq_len) {
    if (!skv || req_id >= skv->cfg.max_reqs) return;
    pthread_mutex_lock(&skv->mu);
    skv_req_state_t *rq = &skv->reqs[req_id];
    const uint32_t cut_blk = new_seq_len >> 2u;
    for (uint32_t l = 0u; l < skv->cfg.n_layers; l++) {
        skv_layer_snap_t *cs = &rq->committed[l];
        if (cs->initialized &&
            (cs->last_retrieve_seq_len > new_seq_len || cs->visible_0 > cut_blk)) {
            cs->initialized    = false;
            cs->force_retrieve = true;
            cs->force_reason   = (uint8_t)Q4_STRIDEKV_REASON_FORCE_INVALIDATED;
        }
        rq->pending_valid[l] = false;
    }
    if (rq->committed_seq_len > new_seq_len) {
        rq->committed_seq_len = new_seq_len;
    }
    /* Purge any cached cold R=4 blocks at or beyond cut_blk across all layers
     * so rewritten tokens never alias stale cached K/V bytes. */
    skv->ws_epoch++;
    for (uint32_t l = 0u; l < skv->cfg.n_layers; l++) {
        skv_ws_layer_t *wl = &skv->ws_layers[l];
        if (wl->cap_blocks == 0u || wl->count == 0u) continue;
        for (uint32_t s = 0u; s < wl->cap_blocks; s++) {
            uint32_t k = wl->slot_keys[s];
            if (k != SKV_EMPTY_KEY && k >= cut_blk) {
                ws_layer_erase_key_locked(wl, k);
            }
        }
    }
    pthread_mutex_unlock(&skv->mu);
}

/* =========================================================================
 * Decode Step Clock & Speculative Verify / Commit / Rollback
 * ========================================================================= */

int q4_stridekv_begin_decode_step(q4_stridekv_t *skv,
                                  bool is_prefill,
                                  bool *out_is_global_reuse) {
    if (!skv) return -1;
    pthread_mutex_lock(&skv->mu);
    if (skv->step_is_verify) {
        /* Defensive cleanup if caller started a normal step without committing verify */
        skv->step_is_verify = false;
    }
    skv->step_active     = true;
    skv->step_is_prefill = is_prefill;
    if (is_prefill || skv->cfg.retrieve_stride <= 1u) {
        skv->step_is_global_reuse = false;
    } else {
        skv->step_is_global_reuse =
            ((skv->global_decode_step % (uint64_t)skv->cfg.retrieve_stride) != 0ULL);
    }
    if (out_is_global_reuse) *out_is_global_reuse = skv->step_is_global_reuse;
    pthread_mutex_unlock(&skv->mu);
    return 0;
}

int q4_stridekv_end_decode_step(q4_stridekv_t *skv, uint32_t committed_tokens) {
    if (!skv) return -1;
    pthread_mutex_lock(&skv->mu);
    if (!skv->step_active || skv->step_is_verify) {
        pthread_mutex_unlock(&skv->mu);
        return -1;
    }
    if (!skv->step_is_prefill && committed_tokens > 0u) {
        skv->global_decode_step++;
    }
    skv->step_active          = false;
    skv->step_is_prefill      = false;
    skv->step_is_global_reuse = false;
    pthread_mutex_unlock(&skv->mu);
    return 0;
}

int q4_stridekv_verify_begin(q4_stridekv_t *skv,
                             uint32_t req_id,
                             uint32_t pos_start,
                             uint32_t batch_k,
                             bool *out_is_global_reuse) {
    if (!skv || req_id >= skv->cfg.max_reqs ||
        batch_k == 0u || batch_k > skv->cfg.max_verify_k) {
        return -1;
    }
    pthread_mutex_lock(&skv->mu);
    if (skv->step_is_verify) {
        pthread_mutex_unlock(&skv->mu);
        return -1;
    }
    skv_req_state_t *rq = &skv->reqs[req_id];
    for (uint32_t l = 0u; l < skv->cfg.n_layers; l++) {
        rq->pending_valid[l] = false;
    }
    skv->step_active      = true;
    skv->step_is_prefill  = false;
    skv->step_is_verify   = true;
    skv->verify_req_id    = req_id;
    skv->verify_pos_start = pos_start;
    skv->verify_batch_k   = batch_k;
    if (skv->cfg.retrieve_stride <= 1u) {
        skv->step_is_global_reuse = false;
    } else {
        skv->step_is_global_reuse =
            ((skv->global_decode_step % (uint64_t)skv->cfg.retrieve_stride) != 0ULL);
    }
    if (out_is_global_reuse) *out_is_global_reuse = skv->step_is_global_reuse;
    pthread_mutex_unlock(&skv->mu);
    return 0;
}

int q4_stridekv_verify_commit(q4_stridekv_t *skv,
                              uint32_t req_id,
                              uint32_t n_keep,
                              uint32_t total_k,
                              const uint8_t *win_path_opt) {
    (void)win_path_opt;
    if (!skv || req_id >= skv->cfg.max_reqs) return -1;
    pthread_mutex_lock(&skv->mu);
    if (!skv->step_is_verify || skv->verify_req_id != req_id) {
        pthread_mutex_unlock(&skv->mu);
        return -1;
    }
    if (n_keep > skv->verify_batch_k || (total_k > 0u && n_keep > total_k)) {
        pthread_mutex_unlock(&skv->mu);
        return -1;
    }

    skv_req_state_t *rq = &skv->reqs[req_id];
    if (n_keep == 0u) {
        /* Pure 0-byte-diff rollback: discard staged pending snapshots, keep clock unchanged! */
        for (uint32_t l = 0u; l < skv->cfg.n_layers; l++) {
            rq->pending_valid[l] = false;
        }
        skv->stats.spec_verify_rollbacks++;
    } else {
        const uint32_t new_seq_len = skv->verify_pos_start + n_keep;
        for (uint32_t l = 0u; l < skv->cfg.n_layers; l++) {
            if (rq->pending_valid[l]) {
                rq->committed[l] = rq->pending[l];
                /* Clamp snapshot seq_len to committed prefix so rejected tokens are never counted */
                if (rq->committed[l].last_retrieve_seq_len > new_seq_len) {
                    rq->committed[l].last_retrieve_seq_len = new_seq_len;
                    rq->committed[l].visible_0 = new_seq_len >> 2u;
                    while (rq->committed[l].n_hist_blocks > 0u &&
                           rq->committed[l].hist_blocks[rq->committed[l].n_hist_blocks - 1u] >=
                               rq->committed[l].visible_0) {
                        rq->committed[l].n_hist_blocks--;
                    }
                }
                rq->pending_valid[l] = false;
            }
        }
        rq->committed_seq_len = new_seq_len;
        skv->global_decode_step++;
        skv->stats.spec_verify_commits++;

        /* Speculative rejection drift guard: sudden collapse (K>=4 -> n_keep<=1) signals
         * distribution shift; force a fresh Retrieve on the next decode cycle! */
        const uint32_t eff_k = (total_k > 0u) ? total_k : skv->verify_batch_k;
        if (skv->cfg.drift_on_spec_reject && eff_k >= 4u && n_keep <= 1u) {
            for (uint32_t l = 0u; l < skv->cfg.n_layers; l++) {
                rq->committed[l].force_retrieve = true;
                rq->committed[l].force_reason   = (uint8_t)Q4_STRIDEKV_REASON_SPEC_REJECT_DRIFT;
            }
        }
    }

    skv->step_active          = false;
    skv->step_is_prefill      = false;
    skv->step_is_verify       = false;
    skv->step_is_global_reuse = false;
    pthread_mutex_unlock(&skv->mu);
    return 0;
}

/* =========================================================================
 * Per-Layer Decision, Retrieve Snapshot & Exact Reuse Materialization
 * ========================================================================= */

int q4_stridekv_decide_layer(q4_stridekv_t *skv,
                             uint32_t req_id,
                             uint32_t layer,
                             uint32_t pos_start,
                             uint32_t batch_k,
                             const float *qi_4x128_opt,
                             q4_stridekv_decision_t *out) {
    if (!skv || !out || req_id >= skv->cfg.max_reqs ||
        layer >= skv->cfg.n_layers || batch_k == 0u) {
        return -1;
    }
    if (pos_start > UINT32_MAX - batch_k) return -1;

    memset(out, 0, sizeof(*out));
    out->query_cosine = 1.0f;

    pthread_mutex_lock(&skv->mu);
    const uint32_t max_n_kv = pos_start + batch_k;
    const uint32_t n_bid    = max_n_kv >> 2u;
    const skv_req_state_t  *rq = &skv->reqs[req_id];
    const skv_layer_snap_t *cs = &rq->committed[layer];

    out->global_step          = skv->global_decode_step;
    out->n_cached_hist_blocks = cs->initialized ? cs->n_hist_blocks : 0u;
    out->token_lag = (cs->initialized && max_n_kv >= cs->last_retrieve_seq_len)
                   ? (max_n_kv - cs->last_retrieve_seq_len)
                   : 0u;

    /* 1. Lossless R=4 dense ceiling bypass (0 indexer cost, 0 UFS spill) */
    if (max_n_kv <= skv->dense_exact_max) {
        out->action = Q4_STRIDEKV_ACT_DENSE_BYPASS;
        out->reason = Q4_STRIDEKV_REASON_DENSE_WINDOW;
        skv->stats.dense_bypass_steps++;
        pthread_mutex_unlock(&skv->mu);
        return 0;
    }

    /* 2. Default retrieve_stride == 1: always retrieve */
    if (skv->cfg.retrieve_stride <= 1u) {
        out->action = Q4_STRIDEKV_ACT_RETRIEVE;
        out->reason = Q4_STRIDEKV_REASON_STRIDE_DISABLED;
        skv->stats.retrieve_steps++;
        skv->stats.indexer_blocks_scored += (uint64_t)n_bid * (uint64_t)batch_k;
        pthread_mutex_unlock(&skv->mu);
        return 0;
    }

    /* 3. Prefill always retrieves */
    if (skv->step_active && skv->step_is_prefill) {
        out->action = Q4_STRIDEKV_ACT_RETRIEVE;
        out->reason = Q4_STRIDEKV_REASON_COLD_START;
        skv->stats.retrieve_steps++;
        skv->stats.cold_start_retrieves++;
        skv->stats.indexer_blocks_scored += (uint64_t)n_bid * (uint64_t)batch_k;
        pthread_mutex_unlock(&skv->mu);
        return 0;
    }

    /* Determine global reuse phase (works both with begin_decode_step and standalone) */
    const bool is_global_reuse = skv->step_active
        ? skv->step_is_global_reuse
        : ((skv->global_decode_step % (uint64_t)skv->cfg.retrieve_stride) != 0ULL);

    /* 4. Cold-Start Snap-to-Grid: uninitialized request retrieves once then aligns */
    if (!cs->initialized) {
        out->action = Q4_STRIDEKV_ACT_RETRIEVE;
        out->reason = Q4_STRIDEKV_REASON_COLD_START;
        skv->stats.retrieve_steps++;
        skv->stats.cold_start_retrieves++;
        skv->stats.indexer_blocks_scored += (uint64_t)n_bid * (uint64_t)batch_k;
        pthread_mutex_unlock(&skv->mu);
        return 0;
    }

    /* 5. Forced invalidation (eviction, spec-reject drift, or manual invalidate) */
    if (cs->force_retrieve) {
        out->action = Q4_STRIDEKV_ACT_RETRIEVE;
        out->reason = (q4_stridekv_reason_t)cs->force_reason;
        skv->stats.retrieve_steps++;
        if (out->reason == Q4_STRIDEKV_REASON_SPEC_REJECT_DRIFT) {
            skv->stats.spec_reject_forced_retrieves++;
        }
        skv->stats.indexer_blocks_scored += (uint64_t)n_bid * (uint64_t)batch_k;
        pthread_mutex_unlock(&skv->mu);
        return 0;
    }

    /* 6. Periodic retrieve boundary (global_decode_step % retrieve_stride == 0) */
    if (!is_global_reuse) {
        out->action = Q4_STRIDEKV_ACT_RETRIEVE;
        out->reason = Q4_STRIDEKV_REASON_PERIODIC_RETRIEVE;
        skv->stats.retrieve_steps++;
        skv->stats.indexer_blocks_scored += (uint64_t)n_bid * (uint64_t)batch_k;
        pthread_mutex_unlock(&skv->mu);
        return 0;
    }

    /* 7. Speculative / rewind token-lag guard */
    if (max_n_kv < cs->last_retrieve_seq_len ||
        (max_n_kv - cs->last_retrieve_seq_len) > skv->effective_max_token_lag) {
        out->action = Q4_STRIDEKV_ACT_RETRIEVE;
        out->reason = Q4_STRIDEKV_REASON_TOKEN_LAG_CAP;
        skv->stats.retrieve_steps++;
        skv->stats.token_lag_forced_retrieves++;
        skv->stats.indexer_blocks_scored += (uint64_t)n_bid * (uint64_t)batch_k;
        pthread_mutex_unlock(&skv->mu);
        return 0;
    }

    /* 8. Hot-ring eviction guard: newly appended local blocks [visible_0 .. visible_cur]
     *    must still reside inside the pinned hot ring (>= ring_min_pos)! */
    const uint64_t ring_min_pos =
        (uint64_t)skv->ring_evicted_pages[layer] * (uint64_t)Q4_STRIDEKV_PAGE_TOKS;
    if (ring_min_pos > (uint64_t)cs->visible_0 * (uint64_t)Q4_STRIDEKV_BLOCK_RATIO) {
        out->action = Q4_STRIDEKV_ACT_RETRIEVE;
        out->reason = Q4_STRIDEKV_REASON_EVICT_INVALIDATED;
        skv->stats.retrieve_steps++;
        skv->stats.eviction_invalidations++;
        skv->stats.indexer_blocks_scored += (uint64_t)n_bid * (uint64_t)batch_k;
        pthread_mutex_unlock(&skv->mu);
        return 0;
    }

    /* 9. Optional B=1 query-cosine drift guard (fail-closed on NaN/Inf/zero-norm!) */
    if (skv->cfg.drift_cos_thresh > 0.0f) {
        if (!qi_4x128_opt || !cs->has_qi_ref) {
            out->action       = Q4_STRIDEKV_ACT_RETRIEVE;
            out->reason       = Q4_STRIDEKV_REASON_NONFINITE_QUERY;
            out->query_cosine = 0.0f;
            skv->stats.retrieve_steps++;
            skv->stats.nonfinite_query_retrieves++;
            skv->stats.indexer_blocks_scored += (uint64_t)n_bid * (uint64_t)batch_k;
            pthread_mutex_unlock(&skv->mu);
            return 0;
        }
        float cos_sim = 0.0f;
        if (!skv_query_cosine_safe(qi_4x128_opt, cs->qi_ref, &cos_sim)) {
            out->action       = Q4_STRIDEKV_ACT_RETRIEVE;
            out->reason       = Q4_STRIDEKV_REASON_NONFINITE_QUERY;
            out->query_cosine = 0.0f;
            skv->stats.retrieve_steps++;
            skv->stats.nonfinite_query_retrieves++;
            skv->stats.indexer_blocks_scored += (uint64_t)n_bid * (uint64_t)batch_k;
            pthread_mutex_unlock(&skv->mu);
            return 0;
        }
        out->query_cosine = cos_sim;
        if (cos_sim < skv->cfg.drift_cos_thresh) {
            out->action = Q4_STRIDEKV_ACT_RETRIEVE;
            out->reason = Q4_STRIDEKV_REASON_QUERY_DRIFT;
            skv->stats.retrieve_steps++;
            skv->stats.drift_forced_retrieves++;
            skv->stats.indexer_blocks_scored += (uint64_t)n_bid * (uint64_t)batch_k;
            pthread_mutex_unlock(&skv->mu);
            return 0;
        }
    }

    /* 10. All invariants satisfied -> REUSE frozen working set!
     * Note: qsa_idx_bf16_q8_worker reads each 256B BF16 indexer block ONCE across
     * all K<=8 queries in a verify batch, so indexer_bytes_saved counts 1x key scan
     * (n_bid * 256 B) while indexer_blocks_skipped counts query-block evaluations. */
    out->action = Q4_STRIDEKV_ACT_REUSE;
    out->reason = Q4_STRIDEKV_REASON_PERIODIC_REUSE;
    skv->stats.reuse_steps++;
    skv->stats.indexer_blocks_skipped += (uint64_t)n_bid * (uint64_t)batch_k;
    skv->stats.indexer_bytes_saved    += (uint64_t)n_bid * (uint64_t)Q4_STRIDEKV_IDX_BLK_BYTES;
    pthread_mutex_unlock(&skv->mu);
    return 0;
}

int q4_stridekv_record_retrieve(q4_stridekv_t *skv,
                                uint32_t req_id,
                                uint32_t layer,
                                uint32_t seq_len,
                                const uint32_t *hist_blocks,
                                uint32_t n_hist_blocks,
                                const float *qi_4x128_opt) {
    if (!skv || req_id >= skv->cfg.max_reqs || layer >= skv->cfg.n_layers) return -1;
    if (n_hist_blocks > 0u && !hist_blocks) return -1;

    uint32_t tmp_blks[Q4_STRIDEKV_MAX_TOPK_BLOCKS];
    const uint32_t visible_0 = seq_len >> 2u;
    uint32_t copy_n = 0u;
    for (uint32_t i = 0u; i < n_hist_blocks && copy_n < skv->topk_blocks; i++) {
        uint32_t b = hist_blocks[i];
        if (b < visible_0) {
            tmp_blks[copy_n++] = b;
        }
    }
    if (copy_n > 1u) {
        qsort(tmp_blks, copy_n, sizeof(uint32_t), skv_cmp_u32_asc);
    }
    uint32_t uniq_n = 0u;
    for (uint32_t i = 0u; i < copy_n; i++) {
        if (uniq_n == 0u || tmp_blks[i] != tmp_blks[uniq_n - 1u]) {
            tmp_blks[uniq_n++] = tmp_blks[i];
        }
    }

    bool qi_ok = false;
    if (qi_4x128_opt) {
        float dummy = 0.0f;
        qi_ok = skv_query_cosine_safe(qi_4x128_opt, qi_4x128_opt, &dummy);
    }

    pthread_mutex_lock(&skv->mu);
    skv_req_state_t *rq = &skv->reqs[req_id];
    const bool stage_pending = (skv->step_is_verify && skv->verify_req_id == req_id);
    skv_layer_snap_t *dst = stage_pending ? &rq->pending[layer] : &rq->committed[layer];

    dst->initialized           = true;
    dst->force_retrieve        = false;
    dst->force_reason          = (uint8_t)Q4_STRIDEKV_REASON_PERIODIC_RETRIEVE;
    dst->visible_0             = visible_0;
    dst->last_retrieve_seq_len = seq_len;
    dst->snap_evicted_pages    = skv->ring_evicted_pages[layer];
    dst->n_hist_blocks         = uniq_n;
    if (uniq_n > 0u) {
        memcpy(dst->hist_blocks, tmp_blks, (size_t)uniq_n * sizeof(uint32_t));
    }
    if (qi_ok) {
        memcpy(dst->qi_ref, qi_4x128_opt, sizeof(dst->qi_ref));
        dst->has_qi_ref = true;
    } else {
        dst->has_qi_ref = false;
    }

    if (stage_pending) {
        rq->pending_valid[layer] = true;
    } else {
        rq->committed_seq_len = seq_len;
    }
    pthread_mutex_unlock(&skv->mu);
    return 0;
}

/* Internal locked helper: 3-interval O(N) strictly-ascending deduplicated merge of
 *   [0 .. sink_end)  U  hist_blocks  U  [recent_start .. visible_cur) */
static int skv_materialize_blocks_locked(const q4_stridekv_t *skv,
                                         uint32_t req_id,
                                         uint32_t layer,
                                         uint32_t seq_len,
                                         uint32_t *out_blocks,
                                         uint32_t max_blocks,
                                         uint32_t *out_n_blocks,
                                         uint32_t *out_tail_toks) {
    const skv_layer_snap_t *cs = &skv->reqs[req_id].committed[layer];
    if (!cs->initialized) return -1;

    const uint32_t visible_cur = seq_len >> 2u;
    const uint32_t tail_toks   = seq_len & 3u;
    const uint32_t sink_end = (skv->cfg.sink_blocks < visible_cur)
                            ? skv->cfg.sink_blocks : visible_cur;
    uint32_t recent_win_start = (visible_cur > skv->cfg.recent_blocks)
                              ? (visible_cur - skv->cfg.recent_blocks) : 0u;
    uint32_t recent_start = (cs->visible_0 < recent_win_start)
                          ? cs->visible_0 : recent_win_start;
    if (recent_start > visible_cur) recent_start = visible_cur;

    uint32_t n_out = 0u;

    /* Interval 1: Pinned sink blocks [0 .. sink_end) */
    for (uint32_t b = 0u; b < sink_end; b++) {
        if (n_out >= max_blocks) return -1;
        out_blocks[n_out++] = b;
    }

    /* Interval 2: Cached historical top-K blocks in [sink_end .. min(recent_start, visible_cur)) */
    const uint32_t hist_hi = (recent_start < visible_cur) ? recent_start : visible_cur;
    for (uint32_t i = 0u; i < cs->n_hist_blocks; i++) {
        uint32_t b = cs->hist_blocks[i];
        if (b < sink_end) continue;
        if (b >= hist_hi) break;
        if (n_out >= max_blocks) return -1;
        out_blocks[n_out++] = b;
    }

    /* Interval 3: Newly sealed + recent local window [max(recent_start, sink_end) .. visible_cur) */
    const uint32_t rec_lo = (recent_start > sink_end) ? recent_start : sink_end;
    for (uint32_t b = rec_lo; b < visible_cur; b++) {
        if (n_out >= max_blocks) return -1;
        out_blocks[n_out++] = b;
    }

    *out_n_blocks = n_out;
    if (out_tail_toks) *out_tail_toks = tail_toks;
    return 0;
}

int q4_stridekv_materialize_reuse_blocks(const q4_stridekv_t *skv,
                                         uint32_t req_id,
                                         uint32_t layer,
                                         uint32_t seq_len,
                                         uint32_t *out_blocks,
                                         uint32_t max_blocks,
                                         uint32_t *out_n_blocks,
                                         uint32_t *out_tail_toks) {
    if (!skv || !out_blocks || !out_n_blocks ||
        req_id >= skv->cfg.max_reqs || layer >= skv->cfg.n_layers) {
        return -1;
    }
    q4_stridekv_t *m = (q4_stridekv_t *)skv;
    pthread_mutex_lock(&m->mu);
    int rc = skv_materialize_blocks_locked(skv, req_id, layer, seq_len,
                                           out_blocks, max_blocks,
                                           out_n_blocks, out_tail_toks);
    pthread_mutex_unlock(&m->mu);
    return rc;
}

static int skv_expand_blocks_to_cells(const uint32_t *blks, uint32_t n_blks,
                                      uint32_t visible_cur, uint32_t tail_toks,
                                      uint32_t *out_cells, uint32_t max_cells,
                                      uint32_t *out_n_cells) {
    const uint64_t need64 = (uint64_t)n_blks * 4ULL + (uint64_t)tail_toks;
    if (need64 > (uint64_t)max_cells) return -1;
    uint32_t nc = 0u;
    for (uint32_t i = 0u; i < n_blks; i++) {
        uint32_t base = blks[i] * Q4_STRIDEKV_BLOCK_RATIO;
        out_cells[nc++] = base;
        out_cells[nc++] = base + 1u;
        out_cells[nc++] = base + 2u;
        out_cells[nc++] = base + 3u;
    }
    const uint32_t tail_base = visible_cur * Q4_STRIDEKV_BLOCK_RATIO;
    for (uint32_t c = 0u; c < tail_toks; c++) {
        out_cells[nc++] = tail_base + c;
    }
    *out_n_cells = nc;
    return 0;
}

int q4_stridekv_materialize_reuse_cells(const q4_stridekv_t *skv,
                                        uint32_t req_id,
                                        uint32_t layer,
                                        uint32_t pos,
                                        uint32_t *out_cells,
                                        uint32_t max_cells,
                                        uint32_t *out_n_cells) {
    if (!skv || !out_cells || !out_n_cells || pos == UINT32_MAX ||
        req_id >= skv->cfg.max_reqs || layer >= skv->cfg.n_layers) {
        return -1;
    }
    uint32_t blks[Q4_STRIDEKV_MAX_ATTEND_BLOCKS];
    uint32_t n_blks = 0u, tail_toks = 0u;
    const uint32_t seq_len = pos + 1u;
    if (q4_stridekv_materialize_reuse_blocks(skv, req_id, layer, seq_len,
                                             blks, Q4_STRIDEKV_MAX_ATTEND_BLOCKS,
                                             &n_blks, &tail_toks) != 0) {
        return -1;
    }
    return skv_expand_blocks_to_cells(blks, n_blks, seq_len >> 2u, tail_toks,
                                      out_cells, max_cells, out_n_cells);
}

int q4_stridekv_materialize_verify_cells(const q4_stridekv_t *skv,
                                         uint32_t req_id,
                                         uint32_t layer,
                                         uint32_t pos_start,
                                         uint32_t batch_k,
                                         const uint8_t *tree_attn_mask_opt,
                                         uint32_t q_idx,
                                         uint32_t *out_cells,
                                         uint32_t max_cells,
                                         uint32_t *out_n_cells) {
    if (!skv || !out_cells || !out_n_cells ||
        req_id >= skv->cfg.max_reqs || layer >= skv->cfg.n_layers ||
        batch_k == 0u || batch_k > Q4_STRIDEKV_MAX_VERIFY_K || q_idx >= batch_k) {
        return -1;
    }
    if (pos_start > UINT32_MAX - batch_k) return -1;

    uint32_t nc = 0u;
    if (pos_start > 0u) {
        uint32_t blks[Q4_STRIDEKV_MAX_ATTEND_BLOCKS];
        uint32_t n_blks = 0u, tail_toks = 0u;
        if (q4_stridekv_materialize_reuse_blocks(skv, req_id, layer, pos_start,
                                                 blks, Q4_STRIDEKV_MAX_ATTEND_BLOCKS,
                                                 &n_blks, &tail_toks) != 0) {
            return -1;
        }
        if (skv_expand_blocks_to_cells(blks, n_blks, pos_start >> 2u, tail_toks,
                                       out_cells, max_cells, &nc) != 0) {
            return -1;
        }
    }

    /* Append exact causal or ancestor-closed Astra-Tree verify suffix [pos_start .. pos_start+q_idx] */
    if (!tree_attn_mask_opt) {
        for (uint32_t j = 0u; j <= q_idx; j++) {
            if (nc >= max_cells) return -1;
            out_cells[nc++] = pos_start + j;
        }
    } else {
        const uint8_t amask = tree_attn_mask_opt[q_idx];
        for (uint32_t j = 0u; j <= q_idx; j++) {
            if ((amask >> j) & 1u) {
                if (nc >= max_cells) return -1;
                out_cells[nc++] = pos_start + j;
            }
        }
    }

    *out_n_cells = nc;
    return 0;
}

/* =========================================================================
 * 1M UFS KV Paging Integration (Eviction Coherence + Cold Working-Set Cache)
 * ========================================================================= */

void q4_stridekv_notify_ring_evict(q4_stridekv_t *skv,
                                   uint32_t layer,
                                   uint32_t new_evicted_pages) {
    if (!skv || layer >= skv->cfg.n_layers) return;
    pthread_mutex_lock(&skv->mu);

    const uint32_t prev_pages = skv->ring_evicted_pages[layer];
    const uint64_t new_ring_min_pos =
        (uint64_t)new_evicted_pages * (uint64_t)Q4_STRIDEKV_PAGE_TOKS;

    /* Purge any stale working-set cache blocks belonging to the newly evicted page(s)
     * in O(min(span, cap_blocks)) so rewritten/wrapped pages never return stale bytes. */
    if (new_evicted_pages > 0u) {
        skv_ws_layer_t *wl = &skv->ws_layers[layer];
        if (wl->cap_blocks > 0u && wl->count > 0u) {
            const uint32_t pg_lo = (new_evicted_pages > prev_pages)
                                 ? prev_pages : (new_evicted_pages - 1u);
            const uint64_t blk_lo = (uint64_t)pg_lo * (uint64_t)Q4_STRIDEKV_BLOCKS_PER_PAGE;
            const uint64_t blk_hi =
                (uint64_t)new_evicted_pages * (uint64_t)Q4_STRIDEKV_BLOCKS_PER_PAGE;
            const uint64_t span = (blk_hi > blk_lo) ? (blk_hi - blk_lo) : 0ULL;
            if (span <= (uint64_t)wl->cap_blocks) {
                for (uint64_t b = blk_lo; b < blk_hi && b < (uint64_t)SKV_EMPTY_KEY; b++) {
                    ws_layer_erase_key_locked(wl, (uint32_t)b);
                }
            } else {
                for (uint32_t s = 0u; s < wl->cap_blocks; s++) {
                    uint32_t k = wl->slot_keys[s];
                    if (k != SKV_EMPTY_KEY && (uint64_t)k >= blk_lo && (uint64_t)k < blk_hi) {
                        ws_layer_erase_key_locked(wl, k);
                    }
                }
            }
        }
        skv->ws_epoch++;
    }

    if (new_evicted_pages > prev_pages) {
        skv->ring_evicted_pages[layer] = new_evicted_pages;
        /* Invalidate any request snapshot whose hot-ring residency is affected */
        for (uint32_t r = 0u; r < skv->cfg.max_reqs; r++) {
            skv_layer_snap_t *cs = &skv->reqs[r].committed[layer];
            if (!cs->initialized) continue;
            if (new_evicted_pages > cs->snap_evicted_pages) {
                bool must_inval =
                    (new_ring_min_pos > (uint64_t)cs->visible_0 * (uint64_t)Q4_STRIDEKV_BLOCK_RATIO);
                if (!must_inval) {
                    const uint64_t old_ring_min_blk =
                        (uint64_t)cs->snap_evicted_pages * (uint64_t)Q4_STRIDEKV_BLOCKS_PER_PAGE;
                    const uint64_t new_ring_min_blk =
                        (uint64_t)new_evicted_pages * (uint64_t)Q4_STRIDEKV_BLOCKS_PER_PAGE;
                    for (uint32_t i = 0u; i < cs->n_hist_blocks; i++) {
                        uint64_t b = (uint64_t)cs->hist_blocks[i];
                        if (b >= old_ring_min_blk && b < new_ring_min_blk) {
                            must_inval = true;
                            break;
                        }
                    }
                }
                if (must_inval) {
                    cs->force_retrieve = true;
                    cs->force_reason   = (uint8_t)Q4_STRIDEKV_REASON_EVICT_INVALIDATED;
                    skv->stats.eviction_invalidations++;
                }
            }
        }
    }

    pthread_mutex_unlock(&skv->mu);
}

int q4_stridekv_serve_cold_fetch(q4_stridekv_t *skv,
                                 struct q4_kv_cache *kv,
                                 uint32_t layer,
                                 const uint32_t *blk_ids,
                                 uint32_t n_blocks,
                                 void *out_k,
                                 void *out_v,
                                 void *out_s,
                                 uint32_t *out_hits,
                                 uint64_t *out_ufs_read_bytes) {
    if (out_hits) *out_hits = 0u;
    if (out_ufs_read_bytes) *out_ufs_read_bytes = 0ULL;
    if (!kv || !out_k || !out_v) return -1;
    if (n_blocks == 0u) return 0;
    if (!blk_ids) return -1;

    /* Fail closed on KV format mismatch between StrideKV working set and backing kv_spill. */
    q4_kv_stats_t st0;
    q4_kv_get_stats(kv, &st0);
    if (skv && st0.kv_format != skv->cfg.kv_format) return -1;

    /* Pass-through when StrideKV is NULL, out-of-layer, or WS cache is 0 B (stride=1 default). */
    if (!skv || layer >= skv->cfg.n_layers || skv->ws_cap_per_layer == 0u) {
        q4_kv_stats_t st1;
        int grc = q4_kv_gather_blocks_planar(kv, layer, blk_ids, n_blocks, out_k, out_v, out_s);
        if (grc == 0) {
            q4_kv_get_stats(kv, &st1);
            uint64_t rd = (st1.disk_read_bytes >= st0.disk_read_bytes)
                        ? (st1.disk_read_bytes - st0.disk_read_bytes) : 0ULL;
            if (out_ufs_read_bytes) *out_ufs_read_bytes = rd;
            if (skv) {
                pthread_mutex_lock(&skv->mu);
                skv->stats.ws_block_misses += n_blocks;
                skv->stats.ufs_bytes_read  += rd;
                pthread_mutex_unlock(&skv->mu);
            }
        }
        return grc;
    }

    const uint32_t kb = skv->k_blk_bytes;
    const uint32_t vb = skv->v_blk_bytes;
    const uint32_t sb = skv->s_blk_bytes;
    uint8_t *dst_k = (uint8_t *)out_k;
    uint8_t *dst_v = (uint8_t *)out_v;
    uint8_t *dst_s = (uint8_t *)out_s;
    if (sb > 0u && !dst_s) return -1;
    if ((kb > 0u && (size_t)n_blocks > SIZE_MAX / (size_t)kb) ||
        (vb > 0u && (size_t)n_blocks > SIZE_MAX / (size_t)vb) ||
        (sb > 0u && (size_t)n_blocks > SIZE_MAX / (size_t)sb)) {
        return -1;
    }

    uint32_t stack_miss_blks[256];
    uint32_t stack_miss_pos[256];
    uint32_t *miss_blks = (n_blocks <= 256u)
                        ? stack_miss_blks
                        : (uint32_t *)malloc((size_t)n_blocks * sizeof(uint32_t));
    uint32_t *miss_pos  = (n_blocks <= 256u)
                        ? stack_miss_pos
                        : (uint32_t *)malloc((size_t)n_blocks * sizeof(uint32_t));
    if (!miss_blks || !miss_pos) {
        if (miss_blks != stack_miss_blks) free(miss_blks);
        if (miss_pos  != stack_miss_pos)  free(miss_pos);
        return -1;
    }

    /* Phase 1 (locked): serve all RAM working-set cache hits and record true misses. */
    uint32_t n_hits = 0u;
    uint32_t n_miss = 0u;
    uint64_t snap_epoch = 0ULL;
    pthread_mutex_lock(&skv->mu);
    snap_epoch = skv->ws_epoch;
    skv_ws_layer_t *wl = &skv->ws_layers[layer];
    if (wl->slab != NULL && wl->count > 0u) {
        for (uint32_t i = 0u; i < n_blocks; i++) {
            uint16_t slot = ws_ht_find(wl, blk_ids[i]);
            if (slot != SKV_INVALID_U16 && slot < wl->cap_blocks) {
                memcpy(dst_k + (size_t)i * kb, wl->k_base + (size_t)slot * kb, kb);
                memcpy(dst_v + (size_t)i * vb, wl->v_base + (size_t)slot * vb, vb);
                if (sb > 0u && wl->s_base) {
                    memcpy(dst_s + (size_t)i * sb, wl->s_base + (size_t)slot * sb, sb);
                }
                ws_lru_remove(wl, slot);
                ws_lru_push_front(wl, slot);
                n_hits++;
            } else {
                miss_blks[n_miss] = blk_ids[i];
                miss_pos[n_miss]  = i;
                n_miss++;
            }
        }
    } else {
        for (uint32_t i = 0u; i < n_blocks; i++) {
            miss_blks[n_miss] = blk_ids[i];
            miss_pos[n_miss]  = i;
            n_miss++;
        }
    }
    if (n_miss == 0u) {
        skv->stats.ws_block_hits   += n_hits;
        skv->stats.ufs_bytes_saved += (uint64_t)n_hits * (uint64_t)skv->blk_disk_bytes;
        pthread_mutex_unlock(&skv->mu);
        if (out_hits) *out_hits = n_hits;
        if (miss_blks != stack_miss_blks) free(miss_blks);
        if (miss_pos  != stack_miss_pos)  free(miss_pos);
        return 0;
    }
    pthread_mutex_unlock(&skv->mu);

    /* Phase 2 (UNLOCKED): gather ONLY cache misses from UFS / kv_spill! */
    q4_kv_stats_t st1;
    q4_kv_get_stats(kv, &st0);
    int grc = 0;
    uint8_t *tmp_k = NULL, *tmp_v = NULL, *tmp_s = NULL;
    bool used_direct = (n_hits == 0u && n_miss == n_blocks);

    if (used_direct) {
        grc = q4_kv_gather_blocks_planar(kv, layer, blk_ids, n_blocks, dst_k, dst_v, dst_s);
    } else {
        tmp_k = (uint8_t *)malloc((size_t)n_miss * kb);
        tmp_v = (uint8_t *)malloc((size_t)n_miss * vb);
        tmp_s = (sb > 0u) ? (uint8_t *)malloc((size_t)n_miss * sb) : NULL;
        if (!tmp_k || !tmp_v || (sb > 0u && !tmp_s)) {
            grc = -1;
        } else {
            grc = q4_kv_gather_blocks_planar(kv, layer, miss_blks, n_miss, tmp_k, tmp_v, tmp_s);
            if (grc == 0) {
                for (uint32_t m = 0u; m < n_miss; m++) {
                    uint32_t oi = miss_pos[m];
                    memcpy(dst_k + (size_t)oi * kb, tmp_k + (size_t)m * kb, kb);
                    memcpy(dst_v + (size_t)oi * vb, tmp_v + (size_t)m * vb, vb);
                    if (sb > 0u) {
                        memcpy(dst_s + (size_t)oi * sb, tmp_s + (size_t)m * sb, sb);
                    }
                }
            }
        }
    }

    uint64_t ufs_rd = 0ULL;
    if (grc == 0) {
        q4_kv_get_stats(kv, &st1);
        ufs_rd = (st1.disk_read_bytes >= st0.disk_read_bytes)
               ? (st1.disk_read_bytes - st0.disk_read_bytes) : 0ULL;

        /* Phase 3 (locked): insert fetched misses iff no concurrent reset/trim/evict raced! */
        pthread_mutex_lock(&skv->mu);
        skv->stats.ws_block_hits   += n_hits;
        skv->stats.ws_block_misses += n_miss;
        skv->stats.ufs_bytes_read  += ufs_rd;
        skv->stats.ufs_bytes_saved += (uint64_t)n_hits * (uint64_t)skv->blk_disk_bytes;

        if (skv->ws_epoch == snap_epoch && ws_layer_ensure_slab_locked(skv, layer) == 0) {
            for (uint32_t m = 0u; m < n_miss; m++) {
                uint32_t oi = miss_pos[m];
                const uint8_t *ks = used_direct ? (dst_k + (size_t)oi * kb) : (tmp_k + (size_t)m * kb);
                const uint8_t *vs = used_direct ? (dst_v + (size_t)oi * vb) : (tmp_v + (size_t)m * vb);
                const uint8_t *ss = (sb > 0u)
                                  ? (used_direct ? (dst_s + (size_t)oi * sb) : (tmp_s + (size_t)m * sb))
                                  : NULL;
                ws_layer_put_locked(skv, layer, miss_blks[m], ks, vs, ss);
            }
        }
        pthread_mutex_unlock(&skv->mu);

        if (out_hits) *out_hits = n_hits;
        if (out_ufs_read_bytes) *out_ufs_read_bytes = ufs_rd;
    }

    free(tmp_k);
    free(tmp_v);
    free(tmp_s);
    if (miss_blks != stack_miss_blks) free(miss_blks);
    if (miss_pos  != stack_miss_pos)  free(miss_pos);
    return grc;
}

int q4_stridekv_prefetch_gdn_hint(const q4_stridekv_t *skv,
                                  struct q4_kv_streamer *ks,
                                  uint32_t req_id,
                                  uint32_t trunk_layer,
                                  uint32_t n_kv_tokens) {
    if (!skv || !ks || req_id >= skv->cfg.max_reqs) return 0;
    if (skv->cfg.retrieve_stride <= 1u) return 0;
    if (n_kv_tokens <= skv->dense_exact_max) return 0;
    if ((trunk_layer & 3u) != 0u) return 0;
    int32_t target_qsa = q4_kv_streamer_prefetch_target_for_gdn(trunk_layer);
    if (target_qsa < 0 || (uint32_t)target_qsa >= skv->cfg.n_layers) return 0;

    uint32_t blks[Q4_STRIDEKV_MAX_TOPK_BLOCKS];
    uint32_t n_blks = 0u;
    q4_stridekv_t *m = (q4_stridekv_t *)skv;
    pthread_mutex_lock(&m->mu);
    const skv_layer_snap_t *cs = &skv->reqs[req_id].committed[(uint32_t)target_qsa];
    if (cs->initialized && cs->n_hist_blocks > 0u) {
        n_blks = (cs->n_hist_blocks <= Q4_STRIDEKV_MAX_TOPK_BLOCKS)
               ? cs->n_hist_blocks : Q4_STRIDEKV_MAX_TOPK_BLOCKS;
        memcpy(blks, cs->hist_blocks, (size_t)n_blks * sizeof(uint32_t));
    }
    pthread_mutex_unlock(&m->mu);

    if (n_blks == 0u) return 0;
    return q4_kv_streamer_hint_gdn_layer(ks, trunk_layer, n_kv_tokens, blks, n_blks);
}

uint64_t q4_stridekv_elastic_trim(q4_stridekv_t *skv, bool release_buffers) {
    if (!skv) return 0ULL;
    uint64_t reclaimed = 0ULL;
    pthread_mutex_lock(&skv->mu);
    skv->ws_epoch++;
    for (uint32_t l = 0u; l < skv->cfg.n_layers; l++) {
        skv_ws_layer_t *wl = &skv->ws_layers[l];
        ws_layer_clear_meta(wl);
        if (!wl->slab || wl->slab_bytes == 0u) continue;
        if (release_buffers) {
            reclaimed += (uint64_t)wl->slab_bytes;
            if (skv->ws_ram_bytes >= (uint64_t)wl->slab_bytes) {
                skv->ws_ram_bytes -= (uint64_t)wl->slab_bytes;
            } else {
                skv->ws_ram_bytes = 0ULL;
            }
            free(wl->slab);
            wl->slab       = NULL;
            wl->slab_bytes = 0u;
            wl->k_base     = NULL;
            wl->v_base     = NULL;
            wl->s_base     = NULL;
        } else {
#if defined(MADV_DONTNEED)
            if (madvise(wl->slab, wl->slab_bytes, MADV_DONTNEED) == 0) {
                reclaimed += (uint64_t)wl->slab_bytes;
            }
#endif
        }
    }
    skv->stats.trim_calls++;
    skv->stats.trim_bytes_reclaimed += reclaimed;
    pthread_mutex_unlock(&skv->mu);
    return reclaimed;
}

void q4_stridekv_get_stats(const q4_stridekv_t *skv, q4_stridekv_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!skv) return;
    q4_stridekv_t *m = (q4_stridekv_t *)skv;
    pthread_mutex_lock(&m->mu);
    *out = skv->stats;
    out->retrieve_stride         = skv->cfg.retrieve_stride;
    out->n_layers                = skv->cfg.n_layers;
    out->max_reqs                = skv->cfg.max_reqs;
    out->ws_cap_blocks_per_layer = skv->ws_cap_per_layer;
    out->ws_ram_bytes            = skv->ws_ram_bytes;
    out->global_decode_step      = skv->global_decode_step;
    pthread_mutex_unlock(&m->mu);
}

void q4_stridekv_estimate_savings(uint32_t ctx_len,
                                  uint32_t ring_cap_toks,
                                  uint32_t kv_format,
                                  uint32_t n_qsa_layers,
                                  uint32_t budget_tokens,
                                  uint32_t retrieve_stride,
                                  q4_stridekv_roofline_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (retrieve_stride == 0u) retrieve_stride = 1u;
    if (n_qsa_layers == 0u) n_qsa_layers = Q4_STRIDEKV_QSA_LAYERS;
    if (budget_tokens == 0u) budget_tokens = Q4_STRIDEKV_DEFAULT_BUDGET;

    const uint32_t blk_disk_b = q4_kv_block_disk_bytes(kv_format);
    const uint32_t tok_b      = q4_kv_bytes_per_tok_layer(kv_format);
    const uint32_t topk_blks  = budget_tokens >> 2u;
    const uint32_t dense_max  = q4_stridekv_dense_exact_max_nkv(budget_tokens);

    out->ctx_len          = ctx_len;
    out->ring_cap_toks    = ring_cap_toks;
    out->retrieve_stride  = retrieve_stride;
    out->n_qsa_layers     = n_qsa_layers;
    out->block_disk_bytes = blk_disk_b;
    out->full_ws_ram_bytes =
        (uint64_t)n_qsa_layers * (uint64_t)topk_blks * (uint64_t)(tok_b * Q4_STRIDEKV_BLOCK_RATIO);

    if (ctx_len <= dense_max) {
        return; /* 100% lossless dense window: 0 indexer scoring, 0 cold UFS fetch */
    }

    const uint64_t total_blks = (uint64_t)(ctx_len >> 2u);
    const uint64_t base_idx =
        (uint64_t)n_qsa_layers * total_blks * (uint64_t)Q4_STRIDEKV_IDX_BLK_BYTES;
    const uint64_t stride_idx = base_idx / (uint64_t)retrieve_stride;

    double cold_frac = 0.0;
    if (ring_cap_toks > 0u && ctx_len > ring_cap_toks) {
        cold_frac = (double)(ctx_len - ring_cap_toks) / (double)ctx_len;
    }
    const double expected_cold_blks = (double)topk_blks * cold_frac;
    const uint64_t base_ufs =
        (uint64_t)llround((double)n_qsa_layers * expected_cold_blks * (double)blk_disk_b);
    const uint64_t stride_ufs = base_ufs / (uint64_t)retrieve_stride;

    out->cold_fraction              = cold_frac;
    out->baseline_idx_bytes_per_tok = base_idx;
    out->stride_idx_bytes_per_tok   = stride_idx;
    out->baseline_ufs_bytes_per_tok = base_ufs;
    out->stride_ufs_bytes_per_tok   = stride_ufs;
    if (base_idx > 0ULL) {
        out->idx_savings_pct =
            100.0 * (double)(base_idx - stride_idx) / (double)base_idx;
    }
    if (base_ufs > 0ULL) {
        out->ufs_savings_pct =
            100.0 * (double)(base_ufs - stride_ufs) / (double)base_ufs;
    }
}
