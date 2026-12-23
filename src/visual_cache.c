/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * visual_cache.c - Bounded Content-Hashed LRU Visual Embedding Cache (Q4V1)
 */
#include "visual_cache.h"
#include "q4_runtime.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct vis_cache_node {
    q4_visual_cache_key_t  key;
    q4_vis_emb_t           emb;
    size_t                 emb_bytes;
    struct vis_cache_node *prev;
    struct vis_cache_node *next;
} vis_cache_node_t;

struct q4_visual_cache {
    pthread_mutex_t   mu;
    uint32_t          max_entries;
    size_t            max_bytes;
    uint32_t          entries;
    size_t            bytes_used;
    uint64_t          hits;
    uint64_t          misses;
    uint64_t          evictions;
    vis_cache_node_t *head; /* MRU */
    vis_cache_node_t *tail; /* LRU */
};

static uint64_t fnv1a_update(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0u; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

void q4_visual_cache_make_key(const void *payload,
                              size_t payload_len,
                              const char *q4v_path,
                              uint32_t src_w,
                              uint32_t src_h,
                              const q4_vis_encode_opts_t *opts,
                              q4_visual_cache_key_t *out_key) {
    if (!out_key) return;
    memset(out_key, 0, sizeof(*out_key));

    const uint32_t min_px = opts ? opts->min_pixels : 0u;
    const uint32_t max_px = (opts && opts->max_pixels > 0u) ? opts->max_pixels : Q4_VIS_MOBILE_MAX_PIXELS;
    const uint32_t flags  = (opts && opts->override_min_pixels ? 1u : 0u) |
                            (opts && opts->merger_gelu_tanh    ? 2u : 0u);
    const char *vp        = q4v_path ? q4v_path : "";
    const size_t vp_len   = strlen(vp);

    const uint64_t plen64 = (uint64_t)payload_len;
    const uint64_t vplen64 = (uint64_t)vp_len;
    const uint32_t meta[9] = {
        src_w, src_h, min_px, max_px, flags,
        (uint32_t)(plen64 & 0xFFFFFFFFULL), (uint32_t)(plen64 >> 32),
        (uint32_t)(vplen64 & 0xFFFFFFFFULL), (uint32_t)(vplen64 >> 32)
    };
    uint8_t meta_bytes[sizeof(meta)];
    for (size_t i = 0u; i < 9u; i++) {
        const uint32_t v = meta[i];
        meta_bytes[i * 4u + 0u] = (uint8_t)(v & 0xFFu);
        meta_bytes[i * 4u + 1u] = (uint8_t)((v >> 8) & 0xFFu);
        meta_bytes[i * 4u + 2u] = (uint8_t)((v >> 16) & 0xFFu);
        meta_bytes[i * 4u + 3u] = (uint8_t)((v >> 24) & 0xFFu);
    }

    q4_sha256_ctx_t sctx;
    q4_sha256_init(&sctx);
    q4_sha256_update(&sctx, meta_bytes, sizeof(meta_bytes));
    if (vp_len > 0u) q4_sha256_update(&sctx, vp, vp_len);
    if (payload && payload_len > 0u) q4_sha256_update(&sctx, payload, payload_len);
    q4_sha256_final(&sctx, out_key->sha256);

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, meta_bytes, sizeof(meta_bytes));
    if (vp_len > 0u) h = fnv1a_update(h, vp, vp_len);
    if (payload && payload_len > 0u) h = fnv1a_update(h, payload, payload_len);

    out_key->fnv1a         = h;
    out_key->payload_bytes = plen64;
    out_key->src_w         = src_w;
    out_key->src_h         = src_h;
    out_key->min_pixels    = min_px;
    out_key->max_pixels    = max_px;
    out_key->flags         = flags;
}

static bool key_equal(const q4_visual_cache_key_t *a, const q4_visual_cache_key_t *b) {
    return a->fnv1a == b->fnv1a &&
           a->payload_bytes == b->payload_bytes &&
           a->src_w == b->src_w &&
           a->src_h == b->src_h &&
           a->min_pixels == b->min_pixels &&
           a->max_pixels == b->max_pixels &&
           a->flags == b->flags &&
           memcmp(a->sha256, b->sha256, sizeof(a->sha256)) == 0;
}

static void list_unlink(q4_visual_cache_t *c, vis_cache_node_t *n) {
    vis_cache_node_t *prev = n->prev;
    vis_cache_node_t *next = n->next;
    if (prev == n) prev = NULL;
    if (next == n) next = NULL;
    if (n == c->head || !prev) c->head = next;
    if (prev)                  prev->next = next;
    if (n == c->tail || !next) c->tail = prev;
    if (next)                  next->prev = prev;
    n->prev = NULL;
    n->next = NULL;
}

static void list_push_front(q4_visual_cache_t *c, vis_cache_node_t *n) {
    n->prev = NULL;
    n->next = c->head;
    if (c->head) c->head->prev = n;
    else         c->tail       = n;
    c->head = n;
}

static void node_free(vis_cache_node_t *n) {
    if (!n) return;
    q4_vis_emb_free(&n->emb);
    free(n);
}

static size_t emb_payload_bytes(const q4_vis_emb_t *e) {
    if (!e || !e->data || e->n_tokens == 0u || e->out_dim == 0u) return 0u;
    const size_t nt = (size_t)e->n_tokens;
    const size_t od = (size_t)e->out_dim;
    const size_t max_elems = SIZE_MAX / sizeof(float);
    if (nt > max_elems || od > max_elems / nt) return 0u;
    return nt * od * sizeof(float);
}

static int emb_clone(const q4_vis_emb_t *src, q4_vis_emb_t *dst, bool mark_cached) {
    if (!src || !dst) return -1;
    const size_t nb = emb_payload_bytes(src);
    if (nb == 0u) return -1;
    float *buf = (float *)malloc(nb);
    if (!buf) return -1;
    memcpy(buf, src->data, nb);
    *dst      = *src;
    dst->data = buf;
    if (mark_cached) {
        dst->encode_ms = 0.0;
        snprintf(dst->backend_used, sizeof(dst->backend_used), "vis-cache");
    }
    return 0;
}

q4_visual_cache_t *q4_visual_cache_create(uint32_t max_entries, size_t max_bytes) {
    q4_visual_cache_t *c = (q4_visual_cache_t *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    pthread_mutex_init(&c->mu, NULL);
    c->max_entries = (max_entries > 0u) ? max_entries : Q4_VIS_CACHE_DEFAULT_ENTRIES;
    c->max_bytes   = (max_bytes   > 0u) ? max_bytes   : Q4_VIS_CACHE_DEFAULT_BYTES;
    return c;
}

void q4_visual_cache_clear(q4_visual_cache_t *c) {
    if (!c) return;
    pthread_mutex_lock(&c->mu);
    vis_cache_node_t *cur = c->head;
    while (cur) {
        vis_cache_node_t *nxt = cur->next;
        node_free(cur);
        cur = nxt;
    }
    c->head       = NULL;
    c->tail       = NULL;
    c->entries    = 0u;
    c->bytes_used = 0u;
    pthread_mutex_unlock(&c->mu);
}

void q4_visual_cache_destroy(q4_visual_cache_t *c) {
    if (!c) return;
    q4_visual_cache_clear(c);
    pthread_mutex_destroy(&c->mu);
    free(c);
}

bool q4_visual_cache_get(q4_visual_cache_t *c,
                         const q4_visual_cache_key_t *key,
                         q4_vis_emb_t *out_emb) {
    if (!c || !key || !out_emb) return false;
    memset(out_emb, 0, sizeof(*out_emb));

    pthread_mutex_lock(&c->mu);
    for (vis_cache_node_t *n = c->head; n != NULL; n = n->next) {
        if (key_equal(&n->key, key)) {
            if (emb_clone(&n->emb, out_emb, true) != 0) {
                pthread_mutex_unlock(&c->mu);
                return false;
            }
            if (n != c->head) {
                list_unlink(c, n);
                list_push_front(c, n);
            }
            c->hits++;
            pthread_mutex_unlock(&c->mu);
            return true;
        }
    }
    c->misses++;
    pthread_mutex_unlock(&c->mu);
    return false;
}

int q4_visual_cache_put(q4_visual_cache_t *c,
                        const q4_visual_cache_key_t *key,
                        const q4_vis_emb_t *emb) {
    if (!c || !key || !emb) return -1;
    const size_t nb = emb_payload_bytes(emb);
    if (nb == 0u || nb > c->max_bytes) return -1;

    vis_cache_node_t *fresh = (vis_cache_node_t *)calloc(1, sizeof(*fresh));
    if (!fresh) return -1;
    fresh->key       = *key;
    fresh->emb_bytes = nb;
    if (emb_clone(emb, &fresh->emb, false) != 0) {
        free(fresh);
        return -1;
    }

    pthread_mutex_lock(&c->mu);
    /* Remove any pre-existing entry with the same key */
    for (vis_cache_node_t *n = c->head; n != NULL; n = n->next) {
        if (key_equal(&n->key, key)) {
            list_unlink(c, n);
            c->entries--;
            c->bytes_used -= n->emb_bytes;
            node_free(n);
            break;
        }
    }
    /* Evict LRU tail entries while exceeding entry count or byte budget */
    while (c->tail != NULL &&
           (c->entries >= c->max_entries || c->bytes_used + nb > c->max_bytes)) {
        vis_cache_node_t *vic = c->tail;
        list_unlink(c, vic);
        c->entries--;
        c->bytes_used -= vic->emb_bytes;
        c->evictions++;
        node_free(vic);
    }
    list_push_front(c, fresh);
    c->entries++;
    c->bytes_used += nb;
    pthread_mutex_unlock(&c->mu);
    return 0;
}

void q4_visual_cache_get_stats(const q4_visual_cache_t *c, q4_visual_cache_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!c) return;
    q4_visual_cache_t *mc = (q4_visual_cache_t *)c;
    pthread_mutex_lock(&mc->mu);
    out->hits        = mc->hits;
    out->misses      = mc->misses;
    out->evictions   = mc->evictions;
    out->entries     = mc->entries;
    out->max_entries = mc->max_entries;
    out->bytes_used  = mc->bytes_used;
    out->max_bytes   = mc->max_bytes;
    pthread_mutex_unlock(&mc->mu);
}
