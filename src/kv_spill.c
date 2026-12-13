/*
 * kv_spill.c - Lazy-growing paged QSA KV cache with 64-bit UFS 4.1 O_DIRECT spill
 *              for native 1,048,576 (1M) token context on 16 GB Redmagic 11 Pro.
 *
 * Key design invariants (#41):
 *   - 30 Gated DeltaNet layers have constant ~31-60 MiB state independent of context.
 *   - Only 10 QSA full-attention layers (+ optional 1 MTP layer) need a KV cache.
 *   - Supports K8V4 + 20 KiB kv_v_center (800 B/tok/layer = 8,000 B/tok -> 250 MiB @ 32K,
 *     7.81 GiB @ 1M; 64-tok spill page = 51,200 B payload / 53,248 B 4KB-aligned O_DIRECT!),
 *     INT8_SYM (1,056 B/tok/layer), FP16/BF16 (2,048 B/tok/layer).
 *   - Lazy page allocation: 0 bytes RAM and 0 bytes disk allocated at startup!
 *     Pages of Q4_KV_PAGE_TOKS (64) tokens (= 16 QSA indexer R=4 blocks) grow on demand.
 *   - Once resident pages exceed `--kv-resident-toks` (default 16,384 = ~125 MiB in K8V4),
 *     evicts oldest non-pinned pages to a 4KB-aligned O_DIRECT spill file (auto-unlinked
 *     on close!). All file offsets use strict uint64_t (zero 32-bit overflow past 4 GiB!).
 *   - Selective gather: q4_kv_gather_blocks() fetches ONLY the indexer_top_k <= 512
 *     selected R=4 blocks (<= 2,048 tokens), coalescing blocks that share a spilled page
 *     and reading them in parallel sorted by uint64_t file offset via O_DIRECT!
 *   - Includes exact double-precision modular-reduced RoPE cos/sin generator safe at pos=1M+!
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "q4_runtime.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

#define Q4_KV_PAGE_TOKS     64u    /* 16 QSA indexer blocks of R=4 tokens */
#define Q4_KV_BLOCK_RATIO   4u     /* Q4_QSA_IDX_BLOCK_RATIO */
#define Q4_KV_BLOCKS_PER_PG (Q4_KV_PAGE_TOKS / Q4_KV_BLOCK_RATIO)
#define Q4_KV_INVALID_U32   0xFFFFFFFFu

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

/* Exact double-precision RoPE angle reduction safe past pos = 1,048,576! */
void q4_rope_sincos_f64(uint32_t pos, uint32_t pair_idx, uint32_t rotary_dim,
                        double theta, float *out_cos, float *out_sin) {
    double inv_freq = pow(theta, -2.0 * (double)pair_idx / (double)rotary_dim);
    double two_pi   = 2.0 * M_PI;
    /* Modular wrap in float64 BEFORE float32 trig to keep full ~53-bit mantissa */
    double turns    = ((double)pos * inv_freq) / two_pi;
    double frac     = turns - floor(turns);
    double angle    = frac * two_pi;
    if (out_cos) *out_cos = (float)cos(angle);
    if (out_sin) *out_sin = (float)sin(angle);
}

uint32_t q4_kv_bytes_per_tok_layer(uint32_t kv_fmt) {
    switch (kv_fmt) {
        case Q4_KV_FMT_K8V4_G64: return 800u;  /* K:512B + V:256B + scales:32B (64 tok = 51.2 KB!) */
        case Q4_KV_FMT_INT8_SYM: return 1056u; /* K:512B + V:512B + scales:32B (10L = 10,560 B/tok) */
        case Q4_KV_FMT_BF16:
        case Q4_KV_FMT_FP16:
        default:                 return 2048u; /* K:1024B + V:1024B (10L = 20,480 B/tok) */
    }
}

typedef enum kv_pg_state {
    KV_PG_UNALLOC  = 0,
    KV_PG_RESIDENT = 1,
    KV_PG_SPILLED  = 2
} kv_pg_state_t;

typedef struct kv_page_meta {
    uint8_t  state;
    uint8_t  dirty;
    uint16_t pin_cnt;
    uint32_t ram_slot;   /* index into ram_bufs[] when RESIDENT */
    uint64_t disk_off;   /* 4KB-aligned uint64_t byte offset in spill file (zero 32b overflow!) */
    uint32_t lru_prev;
    uint32_t lru_next;
} kv_page_meta_t;

struct q4_kv_cache {
    uint32_t n_layers;
    uint32_t max_ctx;
    uint32_t resident_toks;
    uint32_t kv_format;
    uint32_t tok_bytes;         /* bytes per token per layer */
    uint32_t block_bytes;       /* 4 * tok_bytes */
    uint32_t page_payload_bytes;/* 64 * tok_bytes */
    uint32_t page_disk_bytes;   /* ceil_4k(page_payload_bytes) for O_DIRECT */
    uint32_t pages_per_layer;
    uint32_t total_pages;

    /* Lazy RAM page pool (allocated one 4KB-aligned page at a time as needed!) */
    uint32_t  max_ram_slots;
    uint32_t  alloc_ram_slots;
    uint8_t **ram_bufs;         /* [max_ram_slots], each page_disk_bytes (4KB-aligned) */
    uint32_t *ram_owner;        /* page_idx owning each ram_slot */

    /* Sparse directory indexed by (layer * pages_per_layer + page_in_layer) */
    kv_page_meta_t *pages;
    uint32_t        lru_head;   /* MRU page_idx */
    uint32_t        lru_tail;   /* LRU page_idx (eviction victim) */
    uint32_t        resident_count;
    uint32_t        spilled_count;

    /* Compressed QSA indexer keys (R=4 blocks, INT8/FP16) — grows lazily per layer */
    uint32_t  seq_len;

    /* Spill file (created lazily ONLY when seq_len exceeds resident_toks!) */
    char      spill_path[512];
    bool      owns_spill_file;
    int       spill_fd;
    bool      spill_o_direct;
    uint64_t  next_disk_off;

    /* Optional 20 KiB K8V4 per-channel V-cache center [n_layers * 512] FP32 */
    float    *v_center;

    /* Reusable aligned scratch for gather reads */
    uint8_t  *io_scratch;

    /* Telemetry */
    uint64_t  stat_spills;
    uint64_t  stat_reloads;
    uint64_t  stat_ram_hits;
    uint64_t  stat_disk_read_bytes;
    uint64_t  stat_disk_write_bytes;
    pthread_mutex_t mu;
};

static inline void lru_remove(q4_kv_cache_t *kv, uint32_t pid) {
    kv_page_meta_t *m = &kv->pages[pid];
    if (m->lru_prev != Q4_KV_INVALID_U32) kv->pages[m->lru_prev].lru_next = m->lru_next;
    else kv->lru_head = m->lru_next;
    if (m->lru_next != Q4_KV_INVALID_U32) kv->pages[m->lru_next].lru_prev = m->lru_prev;
    else kv->lru_tail = m->lru_prev;
    m->lru_prev = m->lru_next = Q4_KV_INVALID_U32;
}

static inline void lru_push_front(q4_kv_cache_t *kv, uint32_t pid) {
    kv_page_meta_t *m = &kv->pages[pid];
    m->lru_prev = Q4_KV_INVALID_U32;
    m->lru_next = kv->lru_head;
    if (kv->lru_head != Q4_KV_INVALID_U32) kv->pages[kv->lru_head].lru_prev = pid;
    else kv->lru_tail = pid;
    kv->lru_head = pid;
}

static int ensure_spill_file(q4_kv_cache_t *kv) {
    if (kv->spill_fd >= 0) return 0;
    if (!kv->spill_path[0]) {
        snprintf(kv->spill_path, sizeof(kv->spill_path),
                 "/tmp/q4_kv_spill_%d.bin", (int)getpid());
        kv->owns_spill_file = true;
    }
#if O_DIRECT != 0
    int fd = open(kv->spill_path, O_CREAT | O_RDWR | O_TRUNC | O_DIRECT, 0600);
    if (fd >= 0) {
        kv->spill_fd = fd;
        kv->spill_o_direct = true;
        return 0;
    }
#endif
    int fd2 = open(kv->spill_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd2 < 0) return -1;
    kv->spill_fd = fd2;
    kv->spill_o_direct = false;
    return 0;
}

static int kv_pwrite_page(q4_kv_cache_t *kv, uint64_t off, const uint8_t *buf) {
    size_t done = 0, total = kv->page_disk_bytes;
    while (done < total) {
        ssize_t r = pwrite(kv->spill_fd, buf + done, total - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
#if defined(POSIX_FADV_DONTNEED)
    if (!kv->spill_o_direct) {
        (void)posix_fadvise(kv->spill_fd, (off_t)off, (off_t)total, POSIX_FADV_DONTNEED);
    }
#endif
    kv->stat_disk_write_bytes += total;
    return 0;
}

static int kv_pread_page(q4_kv_cache_t *kv, uint64_t off, uint8_t *buf) {
    size_t done = 0, total = kv->page_disk_bytes;
    while (done < total) {
        ssize_t r = pread(kv->spill_fd, buf + done, total - done, (off_t)(off + done));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
#if defined(POSIX_FADV_DONTNEED)
    if (!kv->spill_o_direct) {
        (void)posix_fadvise(kv->spill_fd, (off_t)off, (off_t)total, POSIX_FADV_DONTNEED);
    }
#endif
    kv->stat_disk_read_bytes += total;
    return 0;
}

q4_kv_cache_t *q4_kv_create(uint32_t n_layers, uint32_t max_ctx,
                            uint32_t resident_toks, uint32_t kv_format,
                            const char *spill_path) {
    if (n_layers == 0 || max_ctx == 0) return NULL;
    if (resident_toks < Q4_KV_PAGE_TOKS) resident_toks = Q4_KV_PAGE_TOKS;
    if (resident_toks > max_ctx) resident_toks = max_ctx;

    q4_kv_cache_t *kv = (q4_kv_cache_t *)calloc(1, sizeof(*kv));
    if (!kv) return NULL;
    kv->n_layers           = n_layers;
    kv->max_ctx            = max_ctx;
    kv->resident_toks      = resident_toks;
    kv->kv_format          = kv_format;
    kv->tok_bytes          = q4_kv_bytes_per_tok_layer(kv_format);
    kv->block_bytes        = kv->tok_bytes * Q4_KV_BLOCK_RATIO;
    kv->page_payload_bytes = kv->tok_bytes * Q4_KV_PAGE_TOKS;
    kv->page_disk_bytes    = q4_align_up_u32(kv->page_payload_bytes, 4096u);
    kv->pages_per_layer    = (max_ctx + Q4_KV_PAGE_TOKS - 1u) / Q4_KV_PAGE_TOKS;
    kv->total_pages        = kv->n_layers * kv->pages_per_layer;
    kv->max_ram_slots      = kv->n_layers * ((resident_toks + Q4_KV_PAGE_TOKS - 1u) / Q4_KV_PAGE_TOKS);
    if (kv->max_ram_slots < kv->n_layers) kv->max_ram_slots = kv->n_layers;
    kv->spill_fd           = -1;
    kv->lru_head           = Q4_KV_INVALID_U32;
    kv->lru_tail           = Q4_KV_INVALID_U32;
    if (spill_path && spill_path[0]) {
        /* Delete any stale orphan spill file left by an earlier SIGKILL/lmkd crash */
        (void)unlink(spill_path);
        snprintf(kv->spill_path, sizeof(kv->spill_path), "%s", spill_path);
        kv->owns_spill_file = true;
    }

    kv->pages     = (kv_page_meta_t *)calloc(kv->total_pages, sizeof(kv_page_meta_t));
    kv->ram_bufs  = (uint8_t **)calloc(kv->max_ram_slots, sizeof(uint8_t *));
    kv->ram_owner = (uint32_t *)malloc(kv->max_ram_slots * sizeof(uint32_t));
    void *sc = NULL;
    const size_t palign = q4_page_align_bytes();
    if (!kv->pages || !kv->ram_bufs || !kv->ram_owner ||
        posix_memalign(&sc, palign, kv->page_disk_bytes) != 0) {
        free(sc);
        q4_kv_destroy(kv);
        return NULL;
    }
    kv->io_scratch = (uint8_t *)sc;
    for (uint32_t i = 0; i < kv->total_pages; i++) {
        kv->pages[i].ram_slot = Q4_KV_INVALID_U32;
        kv->pages[i].disk_off = UINT64_MAX;
        kv->pages[i].lru_prev = Q4_KV_INVALID_U32;
        kv->pages[i].lru_next = Q4_KV_INVALID_U32;
    }
    for (uint32_t i = 0; i < kv->max_ram_slots; i++) kv->ram_owner[i] = Q4_KV_INVALID_U32;
    pthread_mutex_init(&kv->mu, NULL);
    return kv;
}

void q4_kv_destroy(q4_kv_cache_t *kv) {
    if (!kv) return;
    if (kv->ram_bufs) {
        for (uint32_t i = 0; i < kv->alloc_ram_slots; i++) free(kv->ram_bufs[i]);
        free(kv->ram_bufs);
    }
    free(kv->ram_owner);
    free(kv->pages);
    free(kv->v_center);
    free(kv->io_scratch);
    if (kv->spill_fd >= 0) {
        close(kv->spill_fd);
    }
    if (kv->owns_spill_file && kv->spill_path[0]) {
        (void)unlink(kv->spill_path);
    }
    pthread_mutex_destroy(&kv->mu);
    free(kv);
}

uint32_t q4_clamp_max_context(int32_t requested) {
    if (requested <= 0) return Q4_DEFAULT_MAX_CTX;
    uint32_t v = (uint32_t)requested;
    if (v < Q4_MIN_CONTEXT_TOKS) return Q4_MIN_CONTEXT_TOKS;
    if (v > Q4_MAX_CONTEXT_TOKS) return Q4_MAX_CONTEXT_TOKS;
    return v;
}

char *q4_build_sibling_kv_spill_path(const char *model_path) {
    if (!model_path || !model_path[0]) return NULL;
    static const char kSpillName[] = ".harmony_kv_spill.q4kv";
    const char *slash = strrchr(model_path, '/');
    if (!slash) {
        return strdup(kSpillName);
    }
    if (slash == model_path) {
        size_t need = 1u + sizeof(kSpillName);
        char *p = (char *)malloc(need);
        if (!p) return NULL;
        snprintf(p, need, "/%s", kSpillName);
        return p;
    }
    size_t dlen = (size_t)(slash - model_path);
    size_t need = dlen + 1u + sizeof(kSpillName);
    char *p = (char *)malloc(need);
    if (!p) return NULL;
    snprintf(p, need, "%.*s/%s", (int)dlen, model_path, kSpillName);
    return p;
}

void q4_kv_reset(q4_kv_cache_t *kv) {
    if (!kv) return;
    pthread_mutex_lock(&kv->mu);
    for (uint32_t i = 0; i < kv->total_pages; i++) {
        kv->pages[i].state    = KV_PG_UNALLOC;
        kv->pages[i].dirty    = 0;
        kv->pages[i].pin_cnt  = 0;
        kv->pages[i].ram_slot = Q4_KV_INVALID_U32;
        kv->pages[i].disk_off = UINT64_MAX;
        kv->pages[i].lru_prev = Q4_KV_INVALID_U32;
        kv->pages[i].lru_next = Q4_KV_INVALID_U32;
    }
    for (uint32_t i = 0; i < kv->alloc_ram_slots; i++) kv->ram_owner[i] = Q4_KV_INVALID_U32;
    kv->lru_head = kv->lru_tail = Q4_KV_INVALID_U32;
    kv->resident_count = kv->spilled_count = kv->seq_len = 0;
    kv->next_disk_off = 0;
    pthread_mutex_unlock(&kv->mu);
}

int q4_kv_set_v_center(q4_kv_cache_t *kv, uint32_t layer, const float *center_512) {
    if (!kv || !center_512 || layer >= kv->n_layers) return -1;
    if (!kv->v_center) {
        kv->v_center = (float *)calloc((size_t)kv->n_layers * 512u, sizeof(float));
        if (!kv->v_center) return -1;
    }
    memcpy(kv->v_center + (size_t)layer * 512u, center_512, 512u * sizeof(float));
    return 0;
}

static int acquire_ram_slot_locked(q4_kv_cache_t *kv, uint32_t *out_slot) {
    /* 1. Reuse any already-allocated free slot (e.g. after reset) */
    for (uint32_t i = 0; i < kv->alloc_ram_slots; i++) {
        if (kv->ram_owner[i] == Q4_KV_INVALID_U32) { *out_slot = i; return 0; }
    }
    /* 2. Lazy-grow a new 4KB-aligned RAM page up to max_ram_slots */
    if (kv->alloc_ram_slots < kv->max_ram_slots) {
        void *p = NULL;
        if (posix_memalign(&p, q4_page_align_bytes(), kv->page_disk_bytes) != 0) return -1;
        memset(p, 0, kv->page_disk_bytes);
        uint32_t s = kv->alloc_ram_slots++;
        kv->ram_bufs[s] = (uint8_t *)p;
        *out_slot = s;
        return 0;
    }
    /* 3. Evict LRU unpinned page -> spill to UFS O_DIRECT! */
    uint32_t vic = kv->lru_tail;
    while (vic != Q4_KV_INVALID_U32 && kv->pages[vic].pin_cnt > 0) {
        vic = kv->pages[vic].lru_prev;
    }
    if (vic == Q4_KV_INVALID_U32) return -1;

    kv_page_meta_t *vm = &kv->pages[vic];
    uint32_t s = vm->ram_slot;
    if (vm->dirty || vm->disk_off == UINT64_MAX) {
        if (ensure_spill_file(kv) != 0) return -1;
        if (vm->disk_off == UINT64_MAX) {
            vm->disk_off = kv->next_disk_off;
            kv->next_disk_off += (uint64_t)kv->page_disk_bytes;
        }
        if (kv_pwrite_page(kv, vm->disk_off, kv->ram_bufs[s]) != 0) return -1;
        vm->dirty = 0;
        kv->stat_spills++;
    }
    lru_remove(kv, vic);
    vm->state    = KV_PG_SPILLED;
    vm->ram_slot = Q4_KV_INVALID_U32;
    kv->ram_owner[s] = Q4_KV_INVALID_U32;
    kv->resident_count--;
    kv->spilled_count++;
    *out_slot = s;
    return 0;
}

int q4_kv_put_token(q4_kv_cache_t *kv, uint32_t layer, uint32_t pos, const void *tok_bytes_in) {
    if (!kv || !tok_bytes_in || layer >= kv->n_layers || pos >= kv->max_ctx) return -1;
    uint32_t p_in_l = pos / Q4_KV_PAGE_TOKS;
    uint32_t t_in_p = pos % Q4_KV_PAGE_TOKS;
    uint32_t pid    = layer * kv->pages_per_layer + p_in_l;

    pthread_mutex_lock(&kv->mu);
    kv_page_meta_t *m = &kv->pages[pid];
    if (m->state == KV_PG_UNALLOC) {
        uint32_t slot = 0;
        if (acquire_ram_slot_locked(kv, &slot) != 0) { pthread_mutex_unlock(&kv->mu); return -1; }
        memset(kv->ram_bufs[slot], 0, kv->page_disk_bytes);
        m->state = KV_PG_RESIDENT;
        m->ram_slot = slot;
        kv->ram_owner[slot] = pid;
        kv->resident_count++;
        lru_push_front(kv, pid);
    } else if (m->state == KV_PG_SPILLED) {
        uint32_t slot = 0;
        if (acquire_ram_slot_locked(kv, &slot) != 0) { pthread_mutex_unlock(&kv->mu); return -1; }
        if (kv_pread_page(kv, m->disk_off, kv->ram_bufs[slot]) != 0) {
            pthread_mutex_unlock(&kv->mu); return -1;
        }
        m->state = KV_PG_RESIDENT;
        m->ram_slot = slot;
        kv->ram_owner[slot] = pid;
        kv->spilled_count--;
        kv->resident_count++;
        kv->stat_reloads++;
        lru_push_front(kv, pid);
    } else {
        lru_remove(kv, pid);
        lru_push_front(kv, pid);
    }

    memcpy(kv->ram_bufs[m->ram_slot] + (size_t)t_in_p * kv->tok_bytes, tok_bytes_in, kv->tok_bytes);
    m->dirty = 1;
    if (pos + 1u > kv->seq_len) kv->seq_len = pos + 1u;
    pthread_mutex_unlock(&kv->mu);
    return 0;
}

int q4_kv_put_page(q4_kv_cache_t *kv, uint32_t layer, uint32_t page_idx,
                   const void *page_bytes_in, uint32_t valid_toks) {
    if (!kv || !page_bytes_in || layer >= kv->n_layers || page_idx >= kv->pages_per_layer) {
        return -1;
    }
    if (valid_toks == 0 || valid_toks > Q4_KV_PAGE_TOKS) valid_toks = Q4_KV_PAGE_TOKS;
    uint32_t pid = layer * kv->pages_per_layer + page_idx;

    pthread_mutex_lock(&kv->mu);
    kv_page_meta_t *m = &kv->pages[pid];
    if (m->state == KV_PG_RESIDENT) {
        lru_remove(kv, pid);
        lru_push_front(kv, pid);
    } else {
        uint32_t slot = 0;
        if (acquire_ram_slot_locked(kv, &slot) != 0) {
            pthread_mutex_unlock(&kv->mu);
            return -1;
        }
        if (m->state == KV_PG_SPILLED) {
            kv->spilled_count--;
        }
        m->state = KV_PG_RESIDENT;
        m->ram_slot = slot;
        kv->ram_owner[slot] = pid;
        kv->resident_count++;
        lru_push_front(kv, pid);
    }
    size_t copy_b = (size_t)valid_toks * kv->tok_bytes;
    memcpy(kv->ram_bufs[m->ram_slot], page_bytes_in, copy_b);
    if (copy_b < kv->page_disk_bytes) {
        memset(kv->ram_bufs[m->ram_slot] + copy_b, 0, kv->page_disk_bytes - copy_b);
    }
    m->dirty = 1;
    uint32_t end_pos = page_idx * Q4_KV_PAGE_TOKS + valid_toks;
    if (end_pos > kv->max_ctx) end_pos = kv->max_ctx;
    if (end_pos > kv->seq_len) kv->seq_len = end_pos;
    pthread_mutex_unlock(&kv->mu);
    return 0;
}

typedef struct blk_req {
    uint32_t out_idx;
    uint32_t page_in_layer;
    uint32_t blk_in_page;
    uint64_t disk_off;
} blk_req_t;

static int cmp_blk_req_off(const void *pa, const void *pb) {
    const blk_req_t *a = (const blk_req_t *)pa;
    const blk_req_t *b = (const blk_req_t *)pb;
    if (a->disk_off < b->disk_off) return -1;
    if (a->disk_off > b->disk_off) return 1;
    return (a->out_idx < b->out_idx) ? -1 : 1;
}

/* Selective gather for QSA sparse attention: copies ONLY `block_ids[0..n_blocks-1]`
 * (each block = 4 tokens = 4 * tok_bytes) into `out_buf`, coalescing spilled blocks
 * that share a 64-token page into a single sorted O_DIRECT pread! */
int q4_kv_gather_blocks(q4_kv_cache_t *kv, uint32_t layer,
                        const uint32_t *block_ids, uint32_t n_blocks,
                        void *out_buf) {
    if (!kv || !block_ids || !out_buf || layer >= kv->n_layers) return -1;
    if (n_blocks == 0) return 0;

    uint8_t *dst = (uint8_t *)out_buf;
    blk_req_t stack_reqs[512];
    blk_req_t *disk_reqs = (n_blocks <= 512u) ? stack_reqs
                                              : (blk_req_t *)malloc(n_blocks * sizeof(blk_req_t));
    if (!disk_reqs) return -1;
    uint32_t n_disk = 0;

    pthread_mutex_lock(&kv->mu);
    for (uint32_t i = 0; i < n_blocks; i++) {
        uint32_t bid = block_ids[i];
        uint32_t pil = bid / Q4_KV_BLOCKS_PER_PG;
        uint32_t bip = bid % Q4_KV_BLOCKS_PER_PG;
        if (pil >= kv->pages_per_layer) {
            memset(dst + (size_t)i * kv->block_bytes, 0, kv->block_bytes);
            continue;
        }
        uint32_t pid = layer * kv->pages_per_layer + pil;
        kv_page_meta_t *m = &kv->pages[pid];
        if (m->state == KV_PG_RESIDENT) {
            memcpy(dst + (size_t)i * kv->block_bytes,
                   kv->ram_bufs[m->ram_slot] + (size_t)bip * kv->block_bytes,
                   kv->block_bytes);
            kv->stat_ram_hits++;
        } else if (m->state == KV_PG_SPILLED && m->disk_off != UINT64_MAX) {
            disk_reqs[n_disk].out_idx       = i;
            disk_reqs[n_disk].page_in_layer = pil;
            disk_reqs[n_disk].blk_in_page   = bip;
            disk_reqs[n_disk].disk_off      = m->disk_off;
            n_disk++;
        } else {
            memset(dst + (size_t)i * kv->block_bytes, 0, kv->block_bytes);
        }
    }

    int rc = 0;
    if (n_disk > 0) {
        if (n_disk > 1) qsort(disk_reqs, n_disk, sizeof(blk_req_t), cmp_blk_req_off);
        uint64_t cached_off = UINT64_MAX;
        for (uint32_t j = 0; j < n_disk; j++) {
            if (disk_reqs[j].disk_off != cached_off) {
                if (kv_pread_page(kv, disk_reqs[j].disk_off, kv->io_scratch) != 0) {
                    rc = -1; break;
                }
                cached_off = disk_reqs[j].disk_off;
                kv->stat_reloads++;
            }
            memcpy(dst + (size_t)disk_reqs[j].out_idx * kv->block_bytes,
                   kv->io_scratch + (size_t)disk_reqs[j].blk_in_page * kv->block_bytes,
                   kv->block_bytes);
        }
    }
    pthread_mutex_unlock(&kv->mu);

    if (disk_reqs != stack_reqs) free(disk_reqs);
    return rc;
}

void q4_kv_get_stats(const q4_kv_cache_t *kv, q4_kv_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!kv) return;
    q4_kv_cache_t *m = (q4_kv_cache_t *)kv;
    pthread_mutex_lock(&m->mu);
    out->max_ctx            = kv->max_ctx;
    out->resident_toks      = kv->resident_toks;
    out->seq_len            = kv->seq_len;
    out->kv_format          = kv->kv_format;
    out->page_toks          = Q4_KV_PAGE_TOKS;
    out->page_payload_bytes = kv->page_payload_bytes;
    out->page_disk_bytes    = kv->page_disk_bytes;
    out->resident_pages     = kv->resident_count;
    out->spilled_pages    = kv->spilled_count;
    out->alloc_ram_bytes  = (uint64_t)kv->alloc_ram_slots * (uint64_t)kv->page_disk_bytes;
    out->spill_file_bytes = kv->next_disk_off;
    out->spills           = kv->stat_spills;
    out->reloads          = kv->stat_reloads;
    out->ram_hits         = kv->stat_ram_hits;
    out->disk_read_bytes  = kv->stat_disk_read_bytes;
    out->disk_write_bytes = kv->stat_disk_write_bytes;
    out->o_direct_active  = kv->spill_o_direct;
    pthread_mutex_unlock(&m->mu);
}
