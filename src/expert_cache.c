/* SPDX-License-Identifier: Apache-2.0 */
/*
 * expert_cache.c - 3-Tier (DSP-VA Tier-1 + Host-RAM Tier-2 + UFS 4.1 O_DIRECT)
 *                  SLRU + frequency-aware expert cache for SM8850 Hexagon v81.
 *
 * Built directly for hw-gate #25 real-silicon findings:
 *   - SM8850 32-bit DSP VA caps simultaneous FASTRPC_MAP_FD at 3.50 GiB (7x512 MiB),
 *     while safe host rpcmem_alloc2 is 7.5-8.5 GiB (max 9.50 GiB before lmkd).
 *   - Tier 1 (pinned DSP VA, <=3.5 GiB total incl. dense): direct 75.36 GB/s uDMA!
 *   - Tier 2 (exclusive warm host RAM pool, 4.5-5.5 GiB): ~4,000-5,800 extra experts
 *     promoted via multi-threaded Oryon memcpy (~55 GB/s = ~20-40 us/exp, 8-18x
 *     faster than UFS!) with evicted Tier-1 experts demoted cleanly to Tier-2!
 *   - Tier 3 (UFS 4.1 O_DIRECT, 8 threads sorted by offset): 3,551.4 MB/s QD8
 *     (~341 us/exp), 0 Linux page-cache bloat!
 *   - Supports canonical include/q4_ipc.h shared q4_exp_cache_hdr_t + incremental
 *     256-bit host_ready_bitmap q4_miss_mailbox_t + Linux DMA_BUF_IOCTL_SYNC flush.
 *   - Supports canonical include/q4_format.h Q4PR (.q4p) 256B profile header
 *     (and legacy flat uint32_t fallback) preloading BOTH Tier-1 (hottest) AND
 *     Tier-2 (next hottest) in sorted file-offset order!
 */
#define _GNU_SOURCE
#include "q4_runtime.h"
#include "q4_moe_lookahead.h"
#include "thermal_guard.h"
#include "../dsp/q4_smmu_quarantine.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#if defined(__linux__) || defined(__ANDROID__)
#include <sys/mman.h>
#endif
#include <time.h>
#include <unistd.h>

#if defined(__linux__) && defined(__has_include)
#  if __has_include(<linux/dma-buf.h>)
#    include <linux/dma-buf.h>
#    define Q4_HAVE_DMABUF_IOCTL 1
#  endif
#endif

#ifndef O_DIRECT
#define O_DIRECT 0
#endif

#define EC_MAX_CLASSES    16u
#define EC_INVALID_SLOT   Q4_SLOT_INVALID
#define EC_INVALID_KEY    0xFFFFFFFFu
#define EC_SEG_NONE       0u
#define EC_SEG_PROB       1u   /* SLRU probationary */
#define EC_SEG_PROT       2u   /* SLRU protected */
#define EC_SEG_PINNED     3u   /* Startup profile-pinned */
#define EC_SEG_DETACHED   4u   /* P0-1: Backing DMA-BUF chunk unmapped/freed via elastic shrink */

#define EC_CHUNK_ACTIVE      0u
#define EC_CHUNK_SHRUNK      1u
#define EC_CHUNK_QUARANTINED 2u

#define EC_TASK_UFS_TO_T1  0u   /* Cold UFS O_DIRECT pread -> Tier-1 slot */
#define EC_TASK_T2_TO_T1   1u   /* Warm host RAM memcpy -> Tier-1 slot (zero UFS!) */
#define EC_TASK_UFS_TO_T2  2u   /* Startup preload / direct dma40 stage into Tier-2 slot */
#define EC_TASK_BG_FLUSH   3u   /* #850: Overlapped Pass A background DMA_BUF_IOCTL_SYNC */
#define EC_TASK_UFS_TO_STG 4u   /* #963/#965: Engine v1.3.0 D0.5 non-evicting dma40 staging pread */

/* Engine v1.3.0 (#963/#965): Lock-free atomic staging slot state machine */
#define EC_STG_FREE        0u
#define EC_STG_PENDING     1u
#define EC_STG_READING     2u
#define EC_STG_READY       3u
#define EC_STG_CANCELLED   4u
#define EC_STG_RECLAIMED   5u

typedef struct ec_d05_stg_slot {
    uint32_t         slot_id;      /* 0..Q4_D05_STAGING_SLOTS-1 */
    uint32_t         region_id;
    int32_t          dmabuf_fd;
    uint32_t         stride_bytes;
    uint8_t         *host_ptr;
    uint64_t         dsp_addr;     /* 40-bit ext40 CDSP VA */

    _Atomic uint64_t state_gen;    /* Packed ((uint64_t)gen << 32) | EC_STG_* (ABA-proof CAS!) */
    _Atomic uint8_t  expire_flag;  /* 1 => worker releases to FREE under ec->mu after pread */
    uint32_t         expert_key;   /* layer*E + eid, or EC_INVALID_KEY */
    uint32_t         layer_id;
    uint32_t         read_bytes;
    uint8_t          synced_ok;    /* 1 if dmabuf flushed or io_coh */
} ec_d05_stg_slot_t;

static inline uint64_t ec_stg_pack(uint32_t gen, uint32_t st) {
    return ((uint64_t)gen << 32) | (uint64_t)st;
}
static inline uint32_t ec_stg_state(uint64_t sg) { return (uint32_t)(sg & 0xFFFFFFFFu); }
static inline uint32_t ec_stg_gen(uint64_t sg)   { return (uint32_t)(sg >> 32); }

typedef struct ec_slot {
    uint32_t slot_id;
    uint32_t region_id;
    int32_t  dmabuf_fd;
    uint32_t chunk_offset;
    uint32_t stride_bytes;
    uint8_t *host_ptr;
    uint64_t dsp_addr;
    uint8_t  size_class;
    uint8_t  seg;
    uint8_t  prefetched;       /* 1 if loaded by speculative prefetch, cleared on first demand hit */
    uint8_t  is_staging;       /* 1 if from unpinnable Q4_RGN_TIER1_STAGING ring (#133/#134) */
    uint8_t  cold_admit;       /* 1 if admitted at tail by wide prefill (K>=32, #281) */
    uint8_t  needs_dmabuf_sync;/* #843/#850: 0=clean, 1=needs ioctl+sh_pub, 2=bg-flushed/no-ioctl awaiting sh_pub */
    uint8_t  sh_pub_queued;    /* #850: 1 if queued in pending_sh_pub[] for quiescent sh_slots/sh_lookup publish */
    uint16_t in_flight;
    uint32_t expert_key;       /* layer * experts_per_layer + expert_id */
    uint32_t freq;
    double   decay_score;      /* #281: O(1) multiplicative decayed frequency (H=8 passes) */
    uint32_t prev;
    uint32_t next;
} ec_slot_t;

typedef struct ec_t2_chunk {
    q4_rpc_chunk_desc_t desc;
    size_t              orig_size_bytes;    /* Usable T2 slot span (keep_b if d05_stg carved) */
    size_t              backing_size_bytes; /* Full underlying DMA-BUF slab size (>= orig_size_bytes) */
    uint32_t            orig_region_id;
    uint32_t            first_slot;
    uint32_t            slot_count;
    uint8_t             state;       /* EC_CHUNK_* */
    uint8_t             is_dmabuf;
    uint8_t             is_ext40;
    uint8_t             is_base;
} ec_t2_chunk_t;

typedef struct ec_t2_slot {
    uint32_t t2_id;
    uint32_t chunk_idx;        /* P0-1: Owning t2_chunks[chunk_idx] */
    uint32_t chunk_offset;     /* P0-1: Byte offset inside chunk for O(1) regrow re-binding */
    uint32_t region_id;        /* #417: owning 40-bit Q4_RGN_EXPERT_CACHE region index */
    int32_t  dmabuf_fd;        /* >=0 when backed by dma40 rpcmem_alloc2, else -1 (heap) */
    uint32_t stride_bytes;
    uint8_t *host_ptr;
    uint64_t dsp_addr;         /* 40-bit extended CDSP VA (>= 4 GiB) when dma40 active, else 0 */
    uint8_t  size_class;
    uint8_t  seg;
    uint8_t  prefetched;       /* 1 if loaded by speculative prefetch, cleared on first demand hit */
    uint8_t  cold_admit;       /* #843: 1 if staged during wide prefill (K>=32) */
    uint8_t  needs_dmabuf_sync;/* #843/#850: 0=clean, 1=needs ioctl+sh_pub, 2=bg-flushed/no-ioctl awaiting sh_pub */
    uint8_t  sh_pub_queued;    /* #850: 1 if queued in pending_sh_pub[] for quiescent sh_slots/sh_lookup publish */
    uint16_t in_flight;
    uint32_t expert_key;
    uint32_t freq;
    double   decay_score;      /* #281: O(1) multiplicative decayed frequency (H=8 passes) */
    uint32_t prev;
    uint32_t next;
} ec_t2_slot_t;

typedef struct ec_list {
    uint32_t head; /* MRU */
    uint32_t tail; /* LRU */
    uint32_t count;
} ec_list_t;

typedef struct ec_class {
    uint32_t  stride_bytes;
    uint32_t  total_slots;
    uint32_t  pinned_slots;    /* Per-class pinned count (prevents class starvation, #133!) */
    uint32_t  staging_slots;   /* Unpinnable staging slots in this class */
    uint32_t  prot_cap;
    ec_list_t free_list;
    ec_list_t prob;
    ec_list_t prot;
} ec_class_t;

typedef struct ec_mb_pending {
    uint8_t  kind;         /* EC_TASK_* */
    uint8_t  ok;
    int32_t  err_no;
    int32_t  dmabuf_fd;
    uint32_t slot_id;      /* T1 sid or T2 tid */
    uint32_t mb_entry_idx;
    uint64_t dsp_vaddr;
    uint64_t ufs_bytes;
} ec_mb_pending_t;

typedef struct ec_mb_batch {
    q4_miss_mailbox_t *mb;
    uint64_t           req_seq;
    uint64_t           start_ns;
    uint32_t           total_entries;
    uint32_t           n_io_tasks;
    uint32_t           flush_thresh;
    _Atomic bool       no_batch_flush;
    pthread_mutex_t    flush_mu;
    pthread_mutex_t    pub_mu;
    ec_mb_pending_t    pending[Q4_MAX_MISSES_PER_LAYER];
    uint32_t           pending_cnt;
    uint32_t           finished_tasks;
    _Atomic uint32_t   completed;
    _Atomic uint32_t   err_count;
    _Atomic int32_t    last_errno;
    _Atomic uint64_t   io_bytes;
    bool               done;
} ec_mb_batch_t;

typedef struct ec_deferred_slot {
    uint8_t  is_t2;
    uint32_t slot_id;
    int32_t  dmabuf_fd;
} ec_deferred_slot_t;

typedef struct ec_io_task {
    uint8_t        kind;         /* EC_TASK_* */
    uint8_t        is_prefetch;  /* 1 = speculative/Pass-A prefetch (never delays demand!) */
    uint8_t        defer_dmabuf_sync; /* #843: 1 = defer DMA_BUF_IOCTL_SYNC to pre-OP=17 batch */
    uint32_t       slot_id;      /* T1 slot (or T2 slot for UFS_TO_T2) */
    uint32_t       t2_src_id;    /* For T2_TO_T1: source T2 slot to free/release */
    uint64_t       file_offset;
    uint32_t       read_bytes;
    uint8_t       *dst_ptr;
    const uint8_t *src_ptr;      /* For T2_TO_T1 */
    int32_t        dmabuf_fd;
    uint64_t       dsp_vaddr;
    /* Optional incremental mailbox completion */
    ec_mb_batch_t *mb_batch;
    uint32_t       mb_entry_idx;
    uint32_t       stg_gen;      /* #965: ABA generation guard for EC_TASK_UFS_TO_STG */
} ec_io_task_t;

struct q4_expert_cache {
    int              fd;
    bool             o_direct;
    uint32_t         num_layers;
    uint32_t         experts_per_layer;
    uint32_t         num_experts_total;
    uint32_t         slot_stride_bytes;

    q4_expert_loc_t *locs;
    uint32_t        *key_to_t1;    /* EC_INVALID_SLOT if not in Tier-1 */
    uint32_t        *key_to_t2;    /* EC_INVALID_SLOT if not in Tier-2 */
    uint64_t        *key_freq;     /* 64-bit counts matching Q4PR */
    double          *key_freq_w;   /* #281: multiplicative decayed freq weight (H=8 passes) */
    uint8_t         *key_class;
    double           cur_freq_weight;    /* #281: multiplied by 2^(1/8) each forward pass */
    uint32_t         last_layer_id;      /* #281: wraparound trigger for new forward pass */
    bool             prefill_cold_admit; /* #281: admit unseen K>=32 prefill experts at LRU tail */

    /* Tier-1 (DSP VA zero-copy, <=3.5 GiB total) */
    uint32_t         num_classes;
    ec_class_t       t1_cls[EC_MAX_CLASSES];
    ec_slot_t       *t1_slots;
    uint32_t         t1_total;
    uint32_t         t1_used;
    uint32_t         t1_pinned;
    uint32_t         t1_staging_slots; /* unpinnable dynamic Q4_RGN_TIER1_STAGING slots */
    _Atomic uint32_t *ready_words;
    bool             owns_ready_words;

    /* Tier-2 (warm host RAM exclusive pool, unmapped from DSP 32-bit VA) */
    ec_class_t       t2_cls[EC_MAX_CLASSES];
    ec_t2_slot_t    *t2_slots;
    uint32_t         t2_total;
    uint32_t         t2_active_slots;  /* P0-1: live non-detached Tier-2 slots */
    uint32_t         t2_used;
    uint32_t         t2_pinned;        /* #417: 100%-RAM pinned 40-bit T2 dma40 slots */
    _Atomic uint32_t *t2_ready;
    /* P0-1: Chunk-paged DMA-BUF growth pool metadata + SMMU quarantine guard */
    ec_t2_chunk_t         t2_chunks[Q4_MAX_MEM_REGIONS];
    uint32_t              n_t2_chunks;
    uint32_t              t2_base_chunks;
    q4_ecache_chunk_ops_t chunk_ops;
    q4_smmu_quarantine_t  smmu_q;
    uint64_t              stat_elastic_dmabuf_bytes;
    /* Active Tier-1 & 40-bit VA Tier-2 slots pinned while DSP drains the current miss wave */
    uint32_t         t1_wave_pins[Q4_MAX_MISSES_PER_LAYER];
    uint32_t         n_t1_wave_pins;
    uint32_t         t2_dma40_pins[Q4_MAX_MISSES_PER_LAYER];
    uint32_t         n_t2_dma40_pins;

    /* Optional shared IPC slot table (Q4_RGN_EXP_SLOT_TABLE) */
    q4_exp_cache_hdr_t *sh_hdr;
    uint32_t           *sh_lookup;
    q4_exp_slot_t      *sh_slots;
    uint32_t            sh_max_slots;       /* #417: t1_total + exposed t2 dma40 slots */
    bool                all_experts_pinned; /* #417: true iff 100% num_experts_total pinned */
    _Atomic uint32_t    all_pinned_atomic;  /* EG-B4 (#1655): lock-free <2 ns D0.5 dormancy flag */
    uint64_t            sh_turn_hits_base;  /* #417: DSP chdr->total_hits snapshot at turn start */
    uint64_t            sh_turn_misses_base;

    /* Path 3 (#62/#64): in-place Oryon CPU 6T [2..7] NEON Tier-2 offload */
    q4_tier2_mode_t         t2_mode;
    uint32_t                dma40_evict_rr; /* #951: proportional T1+T2 tie-break RR on dma40 */
    bool                    dmabuf_sync;
    _Atomic bool            t2_gpu_iocoherent; /* Wave-10D (#578): skip 512 MiB kgsl DMA_BUF_IOCTL_SYNC lock */
    q4_tier2_engine_t      *t2_eng;
    q4_tier2_gpu_t         *t2_gpu;        /* #196: dynamic Adreno 840v2 OpenCL backend (trio) */
    uint32_t                gpu_share_pct; /* #196: % of eligible Tier-2 experts -> GPU (def 35) */
    const q4_expert_desc_t *expert_dir;
    uint32_t                expert_inter_dim;
    const float            *cpu_x_moe_host;
    float                  *cpu_y_out_host;
    int32_t                 io_dmabuf_fd;

    /* Worker pool (serves BOTH Tier-2 fast memcpy AND Tier-3 O_DIRECT pread)
     * #963/#965: Strict 2-lane priority queue: demand_q (queue) ALWAYS drains before prefetch_q (pf_queue)! */
    int              num_threads;
    pthread_t        threads[Q4_MAX_IO_THREADS];
    ec_io_task_t    *queue;
    size_t           q_cap, q_head, q_tail, q_count;
    ec_io_task_t    *pf_queue;
    size_t           pf_q_cap, pf_q_head, pf_q_tail, pf_q_count;
    pthread_mutex_t  q_mu;
    pthread_cond_t   q_cv;
    bool             stop;

    pthread_mutex_t  mu;
    pthread_mutex_t  done_mu;
    pthread_cond_t   done_cv;

    /* Stage-3b (#83): bounded cross-layer O_DIRECT expert prefetch (0..4, default 0) */
    uint32_t         prefetch_max;
    uint16_t         recent_exp[64][8];
    uint8_t          recent_cnt[64];
    _Atomic uint32_t prefetch_in_flight;

    /* #843/#850: Deferred batched DMA_BUF_IOCTL_SYNC & quiescent sh_slots publication */
    ec_deferred_slot_t *deferred_slots;
    uint32_t            deferred_cnt;
    uint32_t            deferred_cap;
    ec_deferred_slot_t *pending_sh_pub;
    uint32_t            pending_sh_cnt;
    uint32_t            pending_sh_cap;
    _Atomic bool        bg_flush_active;
    ec_deferred_slot_t *bg_flush_slots;
    uint32_t            bg_flush_cnt;
    uint32_t            bg_flush_cap;
    int32_t             bg_flush_fds[Q4_MAX_MEM_REGIONS];
    uint32_t            bg_flush_nfds;

    /* Telemetry */
    uint64_t stat_lookups, stat_t1_hits, stat_t2_hits, stat_misses;
    uint64_t stat_turn_lookups, stat_turn_t1_hits, stat_turn_t2_hits, stat_turn_misses;
    uint64_t stat_evictions, stat_t2_demotions, stat_prefill_cold_admits;
    uint64_t decay_counter;
    bool     elastic_shrunk;
    uint64_t stat_elastic_shrinks;
    uint64_t stat_elastic_madvise_bytes;
    _Atomic uint64_t stat_t2_copy_bytes;
    _Atomic uint64_t stat_t2_copy_ns;
    _Atomic uint64_t stat_t2_offload_experts;
    _Atomic uint64_t stat_t2_offload_bytes;
    _Atomic uint64_t stat_t2_offload_ns;
    _Atomic uint64_t stat_t2_dma40_hits;
    _Atomic uint64_t stat_dali_skips;
    _Atomic uint64_t stat_t2_gpu_fallbacks;
    _Atomic uint64_t stat_ufs_bytes;
    _Atomic uint64_t stat_ufs_read_ns;
    _Atomic uint64_t stat_miss_wait_ns;
    _Atomic uint64_t stat_turn_miss_wait_ns;
    _Atomic uint64_t stat_prefetch_issued;
    _Atomic uint64_t stat_prefetch_hits;
    _Atomic uint64_t stat_prefetch_skipped_busy;
    _Atomic uint64_t stat_dmabuf_sync_calls;
    _Atomic uint64_t stat_t2_direct_stages;
    _Atomic uint64_t stat_exact_prefetches;

    /* Engine v1.3.0 (#963/#965): Disjoint 6-slot non-evicting dma40 staging ring + D0.5 mailbox */
    ec_d05_stg_slot_t   d05_stg[Q4_D05_STAGING_SLOTS];
    uint32_t            d05_stg_count;      /* 0 when OFF (+0 B), 6 when attached */
    uint32_t            d05_stg_stride;     /* Minimum uniform staging slot capacity */
    _Atomic uint32_t    d05_active_slots;   /* <5 ns has_ahead==0 fast-path counter */
    q4_d05_mailbox_t   *d05_mb;             /* Uncached 48 KiB tail of Q4_RGN_EXP_SLOT_TABLE */
    q4_d05_predictor_t *d05_pred;           /* Host ErrorHistoryRing + K1/K4/K8 MLP */
    q4_d05_hot_gate_t   d05_hot_gate;       /* v2.0 (#1222 Anemll): hot-cache auto-disable hysteresis */
    uint64_t            d05_last_pf_seq;
    uint64_t            d05_last_actual_seq;
    uint32_t            d05_dsp_auto_skips_base;
    uint32_t            d05_dsp_short_circuits_base;
    uint32_t            d05_dsp_auto_skips;
    uint32_t            d05_dsp_short_circuits;
    _Atomic uint64_t    stat_d05_triggers;
    _Atomic uint64_t    stat_d05_short_circuits;
    _Atomic uint64_t    stat_d05_enqueued;
    _Atomic uint64_t    stat_d05_hits_ready;
    _Atomic uint64_t    stat_d05_hits_inflight;
    _Atomic uint64_t    stat_d05_reclaimed;
    _Atomic uint64_t    stat_d05_cancelled;
    _Atomic uint64_t    stat_d05_expired;
    _Atomic uint64_t    stat_d05_ring_updates;
    _Atomic uint64_t    stat_d05_o1_swaps;
    _Atomic uint64_t    stat_d05_copy_promotes;
    _Atomic uint64_t    stat_d05_seqlock_skips;

    /* Cross-layer async MoE lookahead predictor (optional, non-owning) */
    q4_moe_lookahead_t *lookahead;
};

/* ---- Generic intrusive doubly-linked list helpers ---- */
static inline void ecl_init(ec_list_t *l) {
    l->head = EC_INVALID_SLOT; l->tail = EC_INVALID_SLOT; l->count = 0;
}

#define DECL_LIST_OPS(PREFIX, STYPE) \
static inline void PREFIX##_remove(STYPE *arr, ec_list_t *l, uint32_t id) { \
    STYPE *s = &arr[id]; \
    if (s->prev != EC_INVALID_SLOT) arr[s->prev].next = s->next; else l->head = s->next; \
    if (s->next != EC_INVALID_SLOT) arr[s->next].prev = s->prev; else l->tail = s->prev; \
    s->prev = EC_INVALID_SLOT; s->next = EC_INVALID_SLOT; \
    if (l->count > 0) l->count--; \
} \
static inline void PREFIX##_push_front(STYPE *arr, ec_list_t *l, uint32_t id) { \
    STYPE *s = &arr[id]; \
    s->prev = EC_INVALID_SLOT; s->next = l->head; \
    if (l->head != EC_INVALID_SLOT) arr[l->head].prev = id; else l->tail = id; \
    l->head = id; l->count++; \
} \
static inline __attribute__((unused)) void PREFIX##_push_back(STYPE *arr, ec_list_t *l, uint32_t id) { \
    STYPE *s = &arr[id]; \
    s->next = EC_INVALID_SLOT; s->prev = l->tail; \
    if (l->tail != EC_INVALID_SLOT) arr[l->tail].next = id; else l->head = id; \
    l->tail = id; l->count++; \
} \
static inline uint32_t PREFIX##_pop_front(STYPE *arr, ec_list_t *l) { \
    if (l->head == EC_INVALID_SLOT) return EC_INVALID_SLOT; \
    uint32_t id = l->head; PREFIX##_remove(arr, l, id); return id; \
}

DECL_LIST_OPS(t1l, ec_slot_t)
DECL_LIST_OPS(t2l, ec_t2_slot_t)

static inline bool ec_need_dmabuf_sync(const q4_expert_cache_t *ec) {
    if (!ec || !ec->dmabuf_sync) return false;
    /* Wave-10D (#578): when Adreno GPU binds the 512 MiB Tier-2 slabs via
     * CL_MEM_ION_HOST_PTR_QCOM + CL_MEM_HOST_IOCOHERENT_QCOM, DMA_BUF_IOCTL_SYNC
     * acquires kgsl-3d0's dma_resv lock / active GPU fence and flushes 512 MiB
     * per miss (+12 s stall!). Under SM8850 hardware IOCOHERENT LLC, outer-shareable
     * ec_arm64_dsb_osh() suffices (live-verified bit-exact!). */
    if (atomic_load_explicit(&ec->t2_gpu_iocoherent, memory_order_acquire)) return false;
    return true;
}

static inline void dmabuf_flush_write(int32_t fd) {
#if defined(Q4_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    if (fd >= 0) {
        struct dma_buf_sync s;
        s.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE;
        (void)ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
        s.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
        (void)ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
    }
#else
    (void)fd;
#endif
}

static inline void ec_dmabuf_flush_write_counted(q4_expert_cache_t *ec, int32_t fd) {
    if (fd < 0) return;
    dmabuf_flush_write(fd);
    atomic_fetch_add_explicit(&ec->stat_dmabuf_sync_calls, 1ULL, memory_order_relaxed);
}

static void ec_flush_unique_fds(q4_expert_cache_t *ec, const int32_t *fds, uint32_t n) {
    if (!ec || !fds || n == 0u) return;
    int32_t uniq_stack[64];
    int32_t *uniq = uniq_stack;
    uint32_t cap = 64u;
    uint32_t nu = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        int32_t fd = fds[i];
        if (fd < 0) continue;
        bool dup = false;
        for (uint32_t j = 0u; j < nu; j++) {
            if (uniq[j] == fd) { dup = true; break; }
        }
        if (!dup) {
            if (nu == cap) {
                uint32_t ncap = cap * 2u;
                int32_t *nb = (uniq == uniq_stack)
                            ? (int32_t *)malloc((size_t)ncap * sizeof(int32_t))
                            : (int32_t *)realloc(uniq, (size_t)ncap * sizeof(int32_t));
                if (nb) {
                    if (uniq == uniq_stack) memcpy(nb, uniq_stack, (size_t)nu * sizeof(int32_t));
                    uniq = nb;
                    cap  = ncap;
                    uniq[nu++] = fd;
                } else {
                    ec_dmabuf_flush_write_counted(ec, fd);
                }
            } else {
                uniq[nu++] = fd;
            }
        }
    }
    for (uint32_t j = 0u; j < nu; j++) {
        ec_dmabuf_flush_write_counted(ec, uniq[j]);
    }
    if (uniq != uniq_stack) free(uniq);
}

static inline bool ec_t2_has_dsp_va_locked(const q4_expert_cache_t *ec) {
    if (!ec || !ec->t2_slots || ec->t2_total == 0u) return false;
    for (uint32_t i = 0; i < ec->t2_total; i++) {
        if (ec->t2_slots[i].dsp_addr != 0ULL) return true;
    }
    return false;
}

static inline uint32_t ec_sh_t2_slots_locked(const q4_expert_cache_t *ec) {
    if (!ec || ec->t2_mode != Q4_T2_DMA40) return 0u;
    return ec_t2_has_dsp_va_locked(ec) ? ec->t2_total : 0u;
}

static inline void ec_arm64_dsb_osh(void) {
#if defined(__aarch64__) && !defined(Q4_NO_ASM)
    __asm__ volatile("dsb osh" ::: "memory");
#endif
}

static inline void sync_shared_lookup(q4_expert_cache_t *ec, uint32_t key, uint32_t slot_val) {
    if (ec->sh_lookup && key < ec->num_experts_total) {
        __atomic_store_n(&ec->sh_lookup[key], slot_val, __ATOMIC_RELEASE);
    }
}

static inline void sync_shared_slot(q4_expert_cache_t *ec, uint32_t sid,
                                    uint32_t packed_key, uint32_t state,
                                    uint32_t byte_size, bool bump_gen) {
    if (!ec->sh_slots || sid >= ec->t1_total) return;
    q4_exp_slot_t *ds = &ec->sh_slots[sid];
    ds->packed_key = packed_key;
    ds->byte_size  = byte_size;
    ds->dsp_vaddr  = ec->t1_slots[sid].dsp_addr;
    ds->region_id  = ec->t1_slots[sid].region_id;
    if (bump_gen) ds->generation++;
    __atomic_store_n(&ds->state, state, __ATOMIC_RELEASE);
}

static inline void sync_shared_t2_slot(q4_expert_cache_t *ec, uint32_t tid,
                                       uint32_t packed_key, uint32_t state,
                                       uint32_t byte_size, bool bump_gen) {
    if (!ec->sh_slots || ec->t2_mode != Q4_T2_DMA40 || !ec->t2_slots || tid >= ec->t2_total) return;
    uint32_t sh_sid = ec->t1_total + tid;
    if (sh_sid >= ec->sh_max_slots || ec->t2_slots[tid].dsp_addr == 0ULL) return;
    q4_exp_slot_t *ds = &ec->sh_slots[sh_sid];
    ds->packed_key = packed_key;
    ds->byte_size  = byte_size;
    ds->dsp_vaddr  = ec->t2_slots[tid].dsp_addr;
    ds->region_id  = ec->t2_slots[tid].region_id;
    if (bump_gen) ds->generation++;
    __atomic_store_n(&ds->state, state, __ATOMIC_RELEASE);
}

static inline bool t1_slot_busy_dsp(const q4_expert_cache_t *ec, uint32_t sid) {
    if (ec->t1_slots[sid].in_flight > 0) return true;
    if (ec->t1_slots[sid].needs_dmabuf_sync) return true;
    if (ec->t1_slots[sid].seg == EC_SEG_PINNED) return true;
    if (ec->sh_slots && __atomic_load_n(&ec->sh_slots[sid].ref_count, __ATOMIC_ACQUIRE) > 0) {
        return true;
    }
    return false;
}

static inline bool t2_slot_busy_dsp(const q4_expert_cache_t *ec, uint32_t tid) {
    if (ec->t2_slots[tid].seg == EC_SEG_DETACHED) return true;
    if (ec->t2_slots[tid].in_flight > 0) return true;
    if (ec->t2_slots[tid].needs_dmabuf_sync) return true;
    if (ec->t2_slots[tid].seg == EC_SEG_PINNED) return true;
    if (ec->sh_slots && ec->t2_mode == Q4_T2_DMA40 &&
        ec->t1_total + tid < ec->sh_max_slots) {
        if (__atomic_load_n(&ec->sh_slots[ec->t1_total + tid].ref_count, __ATOMIC_ACQUIRE) > 0u) {
            return true;
        }
    }
    return false;
}

static bool ec_ensure_deferred_cap_locked(q4_expert_cache_t *ec, uint32_t extra) {
    if (!ec) return false;
    uint32_t need = ec->deferred_cnt + extra;
    if (ec->deferred_slots && need <= ec->deferred_cap) return true;
    uint32_t nc = ec->deferred_cap ? (ec->deferred_cap * 2u) : 1024u;
    while (nc < need) nc *= 2u;
    ec_deferred_slot_t *nb = (ec_deferred_slot_t *)realloc(
        ec->deferred_slots, (size_t)nc * sizeof(ec_deferred_slot_t));
    if (!nb) return false;
    ec->deferred_slots = nb;
    ec->deferred_cap   = nc;
    return true;
}

static void ec_queue_sh_pub_locked(q4_expert_cache_t *ec, uint8_t is_t2, uint32_t slot_id) {
    if (!ec || (!ec->sh_slots && !ec->sh_lookup)) return;
    if (is_t2) {
        if (!ec->t2_slots || slot_id >= ec->t2_total) return;
        if (ec->t2_slots[slot_id].sh_pub_queued) return;
    } else {
        if (!ec->t1_slots || slot_id >= ec->t1_total) return;
        if (ec->t1_slots[slot_id].sh_pub_queued) return;
    }
    if (!ec->pending_sh_pub || ec->pending_sh_cnt >= ec->pending_sh_cap) {
        uint32_t nc = ec->pending_sh_cap ? (ec->pending_sh_cap * 2u) : 1024u;
        ec_deferred_slot_t *nb = (ec_deferred_slot_t *)realloc(
            ec->pending_sh_pub, (size_t)nc * sizeof(ec_deferred_slot_t));
        if (!nb) return;
        ec->pending_sh_pub = nb;
        ec->pending_sh_cap = nc;
    }
    ec_deferred_slot_t *p = &ec->pending_sh_pub[ec->pending_sh_cnt++];
    p->is_t2     = is_t2;
    p->slot_id   = slot_id;
    p->dmabuf_fd = -1;
    if (is_t2) ec->t2_slots[slot_id].sh_pub_queued = 1u;
    else       ec->t1_slots[slot_id].sh_pub_queued = 1u;
}

/* #850: Publish deferred sh_slots[] + sh_lookup[] entries ONLY while DSP is 100% quiescent
 * (eliminates NG-ISA-10 / #74 rule #3 64B Hexagon L2 cacheline clobbering on slots[2k/2k+1]!).
 * Caller holds ec->mu. */
static void ec_publish_pending_sh_locked(q4_expert_cache_t *ec) {
    if (!ec || ec->pending_sh_cnt == 0u) return;
    bool touched = false;
    for (uint32_t i = 0u; i < ec->pending_sh_cnt; i++) {
        const ec_deferred_slot_t item = ec->pending_sh_pub[i];
        if (item.is_t2) {
            if (!ec->t2_slots || item.slot_id >= ec->t2_total) continue;
            ec_t2_slot_t *ts = &ec->t2_slots[item.slot_id];
            ts->sh_pub_queued = 0u;
            if (ts->expert_key != EC_INVALID_KEY &&
                ts->needs_dmabuf_sync == 0u &&
                ec->t2_ready &&
                atomic_load_explicit(&ec->t2_ready[item.slot_id], memory_order_acquire) == 1u &&
                ec->key_to_t2[ts->expert_key] == item.slot_id &&
                ec->t2_mode == Q4_T2_DMA40 && ts->dsp_addr != 0ULL &&
                ec->t1_total + item.slot_id < ec->sh_max_slots) {
                uint32_t k = ts->expert_key;
                uint16_t lid = (uint16_t)(k / ec->experts_per_layer);
                uint16_t eid = (uint16_t)(k % ec->experts_per_layer);
                uint32_t st  = (ts->seg == EC_SEG_PINNED) ? Q4_SLOT_PINNED : Q4_SLOT_READY;
                sync_shared_t2_slot(ec, item.slot_id, q4_pack_expert_key(lid, eid),
                                    st, ec->locs[k].aligned_size, true);
                ec_arm64_dsb_osh();
                if (ec->key_to_t1[k] == EC_INVALID_SLOT) {
                    sync_shared_lookup(ec, k, ec->t1_total + item.slot_id);
                }
                touched = true;
            } else if (ts->expert_key == EC_INVALID_KEY) {
                sync_shared_t2_slot(ec, item.slot_id, 0xFFFFFFFFu, Q4_SLOT_EMPTY, ts->stride_bytes, false);
                touched = true;
            }
        } else {
            if (!ec->t1_slots || item.slot_id >= ec->t1_total) continue;
            ec_slot_t *s = &ec->t1_slots[item.slot_id];
            s->sh_pub_queued = 0u;
            if (s->expert_key != EC_INVALID_KEY &&
                s->needs_dmabuf_sync == 0u &&
                ec->ready_words &&
                atomic_load_explicit(&ec->ready_words[item.slot_id], memory_order_acquire) == 1u &&
                ec->key_to_t1[s->expert_key] == item.slot_id) {
                uint32_t k = s->expert_key;
                uint16_t lid = (uint16_t)(k / ec->experts_per_layer);
                uint16_t eid = (uint16_t)(k % ec->experts_per_layer);
                uint32_t st  = (s->seg == EC_SEG_PINNED) ? Q4_SLOT_PINNED : Q4_SLOT_READY;
                sync_shared_slot(ec, item.slot_id, q4_pack_expert_key(lid, eid),
                                 st, ec->locs[k].aligned_size, true);
                ec_arm64_dsb_osh();
                sync_shared_lookup(ec, k, item.slot_id);
                touched = true;
            } else if (s->expert_key == EC_INVALID_KEY) {
                sync_shared_slot(ec, item.slot_id, 0xFFFFFFFFu, Q4_SLOT_EMPTY, s->stride_bytes, false);
                touched = true;
            }
        }
    }
    ec->pending_sh_cnt = 0u;
    if (touched) ec_arm64_dsb_osh();
}

static int open_odirect_ro(const char *path, bool *out_odirect) {
    *out_odirect = false;
#if O_DIRECT != 0
    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) {
        if (q4_odirect_verify_fd(path, fd)) {
            *out_odirect = true;
            return fd;
        }
        fprintf(stderr, "[expert_cache] WARNING: O_DIRECT %zu-byte self-test mismatch on '%s' "
                "(Android FUSE/MediaProvider hazard); falling back to buffered+DONTNEED\n",
                q4_page_align_bytes(), path);
        close(fd);
        fd = open(path, O_RDONLY);
        if (fd >= 0) {
#if defined(POSIX_FADV_RANDOM)
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
            return fd;
        }
        return -1;
    }
    if (errno == EINVAL || errno == EPERM || errno == ENOTSUP) {
        fd = open(path, O_RDONLY);
        if (fd >= 0) {
#if defined(POSIX_FADV_RANDOM)
            (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
            return fd;
        }
    }
    return -1;
#else
    return open(path, O_RDONLY);
#endif
}

static ssize_t pread_full(int fd, uint8_t *dst, size_t nbytes, uint64_t off, bool o_direct) {
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, dst + done, nbytes - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) break;
        done += (size_t)r;
    }
    if (!o_direct && done > 0) {
        (void)q4_fadvise_dontneed(fd, off, (uint64_t)done);
    }
    return (ssize_t)done;
}

/* Non-temporal streaming copy (ARM64 ldnp/stnp, avoids write-allocate RFO per #62) */
static void ec_copy_nt(uint8_t *dst, const uint8_t *src, size_t len) {
#if defined(__aarch64__) && !defined(Q4_NO_ASM)
    size_t n64 = len & ~63ull;
    const uint8_t *s = src, *send = src + n64;
    uint8_t *d = dst;
    while (s < send) {
        uint64_t r0, r1, r2, r3, r4, r5, r6, r7;
        __asm__ volatile(
            "ldnp %0, %1, [%8, #0]\n"
            "ldnp %2, %3, [%8, #16]\n"
            "ldnp %4, %5, [%8, #32]\n"
            "ldnp %6, %7, [%8, #48]\n"
            "stnp %0, %1, [%9, #0]\n"
            "stnp %2, %3, [%9, #16]\n"
            "stnp %4, %5, [%9, #32]\n"
            "stnp %6, %7, [%9, #48]\n"
            : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3),
              "=&r"(r4), "=&r"(r5), "=&r"(r6), "=&r"(r7)
            : "r"(s), "r"(d)
            : "memory"
        );
        s += 64; d += 64;
    }
    if (len > n64) memcpy(d, s, len - n64);
#else
    memcpy(dst, src, len);
#endif
}

static void dmabuf_sync_read(int fd) {
#if defined(Q4_HAVE_DMABUF_IOCTL) && defined(DMA_BUF_IOCTL_SYNC)
    if (fd < 0) return;
    struct dma_buf_sync s;
    s.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ;
    (void)ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
    s.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ;
    (void)ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
#else
    (void)fd;
#endif
}

static uint8_t *ec_ensure_bounce(uint8_t **buf, size_t *cap, size_t need_bytes) {
    size_t want = (need_bytes + 4095u) & ~4095u;
    if (want == 0) want = 4096u;
    if (*buf && *cap >= want) return *buf;
    void *nb = NULL;
    if (posix_memalign(&nb, q4_page_align_bytes(), want) != 0 || !nb) return NULL;
    free(*buf);
    *buf = (uint8_t *)nb;
    *cap = want;
    return *buf;
}

/* #843/#850: Publish a batched group of completed demand miss_mb entries after flushing
 * each unique dirty slab fd ONCE.
 * Zero-race NG-ISA-10 invariant (#850): NEVER touch sh_slots[] or sh_lookup[] while DSP
 * is executing a miss wave (avoids 64B Hexagon L2 cacheline clobber vs moe_flush_unpins!).
 * Always pass assigned_slot = Q4_SLOT_INVALID; host pins slots in t1_wave_pins/t2_dma40_pins
 * and publishes pending_sh_pub[] cleanly once DSP is quiescent! */
static void ec_publish_mb_entries(q4_expert_cache_t *ec, ec_mb_batch_t *b,
                                  const ec_mb_pending_t *items, uint32_t count) {
    if (!ec || !b || !items || count == 0u) return;
    if (ec_need_dmabuf_sync(ec)) {
        int32_t fds[Q4_MAX_MISSES_PER_LAYER];
        uint32_t nf = 0u;
        for (uint32_t i = 0u; i < count; i++) {
            if (items[i].ok && items[i].dmabuf_fd >= 0) fds[nf++] = items[i].dmabuf_fd;
        }
        if (nf > 0u) ec_flush_unique_fds(ec, fds, nf);
    }

    q4_miss_mailbox_t *mb = b->mb;
    uint64_t ready_or[Q4_MISS_BITMAP_WORDS] = { 0ULL, 0ULL, 0ULL, 0ULL };
    uint64_t sum_io_bytes = 0ULL;
    uint32_t err_add = 0u;
    int32_t  last_err = 0;

    for (uint32_t i = 0u; i < count; i++) {
        const ec_mb_pending_t *it = &items[i];
        const uint32_t ei = it->mb_entry_idx;
        if (it->kind == EC_TASK_UFS_TO_T2) {
            atomic_store_explicit(&ec->t2_ready[it->slot_id], it->ok ? 1u : 2u, memory_order_release);
        } else {
            atomic_store_explicit(&ec->ready_words[it->slot_id], it->ok ? 1u : 2u, memory_order_release);
        }
        mb->entries[ei].assigned_slot = Q4_SLOT_INVALID;
        if (it->ok) {
            mb->entries[ei].slot_dsp_vaddr = it->dsp_vaddr;
            ready_or[ei >> 6]             |= (1ULL << (ei & 63u));
            sum_io_bytes                  += it->ufs_bytes;
        } else {
            err_add++;
            last_err = it->err_no;
        }
    }

    ec_arm64_dsb_osh();
    /* Serialize final host_ack_seq + host_ready_bitmap ordering so host_ack_seq == req_seq
     * is ALWAYS committed to DDR BEFORE DSP observes the final ready bit! */
    pthread_mutex_lock(&b->pub_mu);
    if (sum_io_bytes > 0ULL) {
        atomic_fetch_add_explicit(&b->io_bytes, sum_io_bytes, memory_order_relaxed);
    }
    if (err_add > 0u) {
        atomic_fetch_add_explicit(&b->err_count, err_add, memory_order_relaxed);
        atomic_store_explicit(&b->last_errno, last_err, memory_order_relaxed);
        mb->host_last_errno = last_err;
        __atomic_fetch_add(&mb->host_err_count, err_add, __ATOMIC_RELEASE);
    }
    uint32_t done_n = atomic_fetch_add_explicit(&b->completed, count, memory_order_acq_rel) + count;
    const bool is_last = (done_n == b->total_entries);
    if (is_last) {
        mb->host_io_bytes = atomic_load_explicit(&b->io_bytes, memory_order_relaxed);
        mb->host_io_ns    = q4_now_ns() - b->start_ns;
        ec_arm64_dsb_osh();
        __atomic_store_n(&mb->host_ack_seq, b->req_seq, __ATOMIC_RELEASE);
        ec_arm64_dsb_osh();
    }
    for (uint32_t w = 0u; w < Q4_MISS_BITMAP_WORDS; w++) {
        if (ready_or[w] != 0ULL) {
            __atomic_fetch_or(&mb->host_ready_bitmap[w], ready_or[w], __ATOMIC_RELEASE);
        }
    }
    ec_arm64_dsb_osh();
    pthread_mutex_unlock(&b->pub_mu);

    if (is_last) {
        pthread_mutex_lock(&ec->done_mu);
        b->done = true;
        pthread_cond_broadcast(&ec->done_cv);
        pthread_mutex_unlock(&ec->done_mu);
    }
}

/* #1028: Drain any residual buffered batch items under b->flush_mu when switching to
 * immediate publish mid-wave (prevents stranding items in b->pending[]!). */
static void ec_drain_batch_pending(q4_expert_cache_t *ec, ec_mb_batch_t *b) {
    if (!ec || !b || b->flush_thresh <= 1u) return;
    ec_mb_pending_t local_items[Q4_MAX_MISSES_PER_LAYER];
    uint32_t n_local = 0u;
    pthread_mutex_lock(&b->flush_mu);
    if (b->pending_cnt > 0u) {
        n_local = b->pending_cnt;
        memcpy(local_items, b->pending, n_local * sizeof(ec_mb_pending_t));
        b->pending_cnt = 0u;
    }
    pthread_mutex_unlock(&b->flush_mu);
    if (n_local > 0u) {
        ec_publish_mb_entries(ec, b, local_items, n_local);
    }
}

static void *ec_io_worker(void *arg) {
    q4_expert_cache_t *ec = (q4_expert_cache_t *)arg;
    (void)q4_thread_pin_non_prime(true);
    /* Reusable per-worker 4KB-aligned heap bounce buffer (NG-ODIR-DMABUF #91):
     * Android 16 DMA-BUF system heap maps VM_PFNMAP/VM_IO -> O_DIRECT pread()
     * straight into rpcmem_alloc2 returns EFAULT (errno=14). Bounce via heap +
     * non-temporal ec_copy_nt (~0.09 ms/exp @ 13.6 GB/s 1T) preserves O_DIRECT
     * zero-page-cache guarantees; Tier-2 heap reads remain direct zero-copy! */
    uint8_t *bounce = NULL;
    size_t   bounce_cap = 0;

    for (;;) {
        ec_io_task_t task;
        pthread_mutex_lock(&ec->q_mu);
        while (ec->q_count == 0 && ec->pf_q_count == 0 && !ec->stop) {
            pthread_cond_wait(&ec->q_cv, &ec->q_mu);
        }
        if (ec->q_count == 0 && ec->pf_q_count == 0 && ec->stop) {
            pthread_mutex_unlock(&ec->q_mu);
            break;
        }
        if (ec->q_count > 0) {
            /* #963/#965: Strict 2-lane priority — demand_q ALWAYS preempts prefetch_q! */
            task = ec->queue[ec->q_head];
            ec->q_head = (ec->q_head + 1) % ec->q_cap;
            ec->q_count--;
        } else {
            task = ec->pf_queue[ec->pf_q_head];
            ec->pf_q_head = (ec->pf_q_head + 1) % ec->pf_q_cap;
            ec->pf_q_count--;
        }
        pthread_mutex_unlock(&ec->q_mu);

        bool ok = false;
        int err_no = 0;
        uint64_t ufs_bytes = 0;
        uint64_t t0 = q4_now_ns();

        if (task.kind == EC_TASK_UFS_TO_STG) {
            /* #963/#965/#1028: Single ABA-proof 64-bit CAS(pack(gen,PENDING) -> pack(gen,READING))
             * skips cancelled/reclaimed/superseded slots at 0 B UFS and prevents any gen ABA! */
            if (task.slot_id >= ec->d05_stg_count) continue;
            ec_d05_stg_slot_t *stg = &ec->d05_stg[task.slot_id];
            uint64_t expected_sg = ec_stg_pack(task.stg_gen, EC_STG_PENDING);
            uint64_t reading_sg  = ec_stg_pack(task.stg_gen, EC_STG_READING);
            if (!atomic_compare_exchange_strong_explicit(
                    &stg->state_gen, &expected_sg, reading_sg,
                    memory_order_acq_rel, memory_order_acquire)) {
                continue; /* Already CANCELLED, RECLAIMED, or newer gen -> 0 B UFS, 0 syscalls! */
            }
            /* Whole-expert O_DIRECT pread (chunk=0; NO io_uring, NO SCHED_IDLE!) */
            ssize_t r = -1;
            if (ec->o_direct && task.dmabuf_fd >= 0) {
                uint8_t *bb = ec_ensure_bounce(&bounce, &bounce_cap, task.read_bytes);
                if (bb) {
                    r = pread_full(ec->fd, bb, task.read_bytes, task.file_offset, ec->o_direct);
                    if (r == (ssize_t)task.read_bytes) {
                        ec_copy_nt(task.dst_ptr, bb, (size_t)r);
                        ec_arm64_dsb_osh();
                    }
                }
            } else {
                r = pread_full(ec->fd, task.dst_ptr, task.read_bytes, task.file_offset, ec->o_direct);
                if (r < 0 && errno == EFAULT && ec->o_direct) {
                    uint8_t *bb = ec_ensure_bounce(&bounce, &bounce_cap, task.read_bytes);
                    if (bb) {
                        r = pread_full(ec->fd, bb, task.read_bytes, task.file_offset, ec->o_direct);
                        if (r == (ssize_t)task.read_bytes) {
                            ec_copy_nt(task.dst_ptr, bb, (size_t)r);
                            ec_arm64_dsb_osh();
                        }
                    }
                }
            }
            uint64_t dt = q4_now_ns() - t0;
            atomic_fetch_add_explicit(&ec->stat_ufs_read_ns, dt, memory_order_relaxed);
            bool stg_ok = (r == (ssize_t)task.read_bytes);
            /* #1038: NEVER call 512 MiB DMA_BUF_IOCTL_SYNC inside prefetch workers!
             * Avoids wasted flushes on False Positives, eliminates double-syncs on
             * copy-promotes, removes dma_buf->lock contention against live DSP reads,
             * and promotes slots to READY ~0.5 ms earlier; dirty promoted TPs coalesce
             * into ONE deduplicated ec_flush_unique_fds() per layer wave! */
            bool stg_synced = false;
            if (stg_ok) {
                atomic_fetch_add_explicit(&ec->stat_ufs_bytes, (uint64_t)r, memory_order_relaxed);
                ec_arm64_dsb_osh();
                stg_synced = (!ec_need_dmabuf_sync(ec) || task.dmabuf_fd < 0);
            }
            /* #1028: Single-owner completion under ec->mu (~20 ns after 300 us pread):
             * 100% eliminates Dekker/ABA races between READY transition and Host FP expire/reuse! */
            pthread_mutex_lock(&ec->mu);
            if (!stg_ok || atomic_load_explicit(&stg->expire_flag, memory_order_acquire) != 0u) {
                stg->expert_key = EC_INVALID_KEY;
                stg->synced_ok  = 0u;
                atomic_store_explicit(&stg->state_gen, ec_stg_pack(task.stg_gen, EC_STG_FREE),
                                      memory_order_release);
                atomic_fetch_sub_explicit(&ec->d05_active_slots, 1u, memory_order_acq_rel);
            } else {
                stg->synced_ok = stg_synced ? 1u : 0u;
                atomic_store_explicit(&stg->state_gen, ec_stg_pack(task.stg_gen, EC_STG_READY),
                                      memory_order_release);
            }
            pthread_mutex_unlock(&ec->mu);
            pthread_mutex_lock(&ec->done_mu);
            pthread_cond_broadcast(&ec->done_cv);
            pthread_mutex_unlock(&ec->done_mu);
            continue;
        }

        if (task.kind == EC_TASK_BG_FLUSH) {
            /* #850: Background worker overlapped Pass A slab flush (0 ms main-thread stall!). */
            if (ec_need_dmabuf_sync(ec) && ec->bg_flush_nfds > 0u) {
                ec_flush_unique_fds(ec, ec->bg_flush_fds, ec->bg_flush_nfds);
                ec_arm64_dsb_osh();
            }
            pthread_mutex_lock(&ec->mu);
            for (uint32_t bi = 0u; bi < ec->bg_flush_cnt; bi++) {
                ec_deferred_slot_t ds = ec->bg_flush_slots[bi];
                if (ds.is_t2) {
                    if (ec->t2_slots && ds.slot_id < ec->t2_total) {
                        ec_t2_slot_t *ts = &ec->t2_slots[ds.slot_id];
                        if (ts->needs_dmabuf_sync == 1u) ts->needs_dmabuf_sync = 2u;
                        if (ts->in_flight > 0u) ts->in_flight--;
                    }
                } else {
                    if (ec->t1_slots && ds.slot_id < ec->t1_total) {
                        ec_slot_t *s = &ec->t1_slots[ds.slot_id];
                        if (s->needs_dmabuf_sync == 1u) s->needs_dmabuf_sync = 2u;
                        if (s->in_flight > 0u) s->in_flight--;
                    }
                }
            }
            ec->bg_flush_cnt  = 0u;
            ec->bg_flush_nfds = 0u;
            pthread_mutex_unlock(&ec->mu);

            pthread_mutex_lock(&ec->done_mu);
            atomic_store_explicit(&ec->bg_flush_active, false, memory_order_release);
            pthread_cond_broadcast(&ec->done_cv);
            pthread_mutex_unlock(&ec->done_mu);
            continue;
        }

        if (task.kind == EC_TASK_T2_TO_T1) {
            /* Warm host RAM -> Tier-1 DSP VA non-temporal streaming copy (0 UFS I/O!) */
            ec_copy_nt(task.dst_ptr, task.src_ptr, task.read_bytes);
            ec_arm64_dsb_osh();
            if (!task.mb_batch && ec_need_dmabuf_sync(ec)) {
                ec_dmabuf_flush_write_counted(ec, task.dmabuf_fd);
            }
            uint64_t dt = q4_now_ns() - t0;
            atomic_fetch_add_explicit(&ec->stat_t2_copy_bytes, task.read_bytes, memory_order_relaxed);
            atomic_fetch_add_explicit(&ec->stat_t2_copy_ns, dt, memory_order_relaxed);
            ok = true;
            /* Release temporary Tier-2 source slot back to free list (exclusive cache!) */
            if (task.t2_src_id != EC_INVALID_SLOT) {
                pthread_mutex_lock(&ec->mu);
                ec_t2_slot_t *ts = &ec->t2_slots[task.t2_src_id];
                if (ts->in_flight > 0) ts->in_flight--;
                if (ts->expert_key == EC_INVALID_KEY && ts->in_flight == 0 && ts->seg == EC_SEG_NONE) {
                    t2l_push_front(ec->t2_slots, &ec->t2_cls[ts->size_class].free_list, task.t2_src_id);
                }
                pthread_mutex_unlock(&ec->mu);
            }
        } else {
            ssize_t r = -1;
            bool used_bounce = false;
            if (ec->o_direct && task.dmabuf_fd >= 0) {
                uint8_t *bb = ec_ensure_bounce(&bounce, &bounce_cap, task.read_bytes);
                if (bb) {
                    r = pread_full(ec->fd, bb, task.read_bytes, task.file_offset, ec->o_direct);
                    if (r == (ssize_t)task.read_bytes) {
                        ec_copy_nt(task.dst_ptr, bb, (size_t)r);
                        ec_arm64_dsb_osh();
                    }
                    used_bounce = true;
                } else {
                    errno = ENOMEM;
                }
            } else {
                r = pread_full(ec->fd, task.dst_ptr, task.read_bytes, task.file_offset, ec->o_direct);
                if (r < 0 && errno == EFAULT && ec->o_direct) {
                    uint8_t *bb = ec_ensure_bounce(&bounce, &bounce_cap, task.read_bytes);
                    if (bb) {
                        r = pread_full(ec->fd, bb, task.read_bytes, task.file_offset, ec->o_direct);
                        if (r == (ssize_t)task.read_bytes) {
                            ec_copy_nt(task.dst_ptr, bb, (size_t)r);
                            ec_arm64_dsb_osh();
                        }
                        used_bounce = true;
                    }
                }
            }
            (void)used_bounce;
            uint64_t dt = q4_now_ns() - t0;
            atomic_fetch_add_explicit(&ec->stat_ufs_read_ns, dt, memory_order_relaxed);
            if (r == (ssize_t)task.read_bytes) {
                ufs_bytes = (uint64_t)r;
                atomic_fetch_add_explicit(&ec->stat_ufs_bytes, ufs_bytes, memory_order_relaxed);
                ec_arm64_dsb_osh();
                if (!task.mb_batch && !task.defer_dmabuf_sync &&
                    ec_need_dmabuf_sync(ec) && task.dmabuf_fd >= 0) {
                    ec_dmabuf_flush_write_counted(ec, task.dmabuf_fd);
                }
                ok = true;
            } else {
                err_no = (r < 0 && errno) ? errno : EIO;
            }
        }

        if (task.mb_batch) {
            ec_mb_batch_t *b = task.mb_batch;
            ec_mb_pending_t pend;
            pend.kind         = task.kind;
            pend.ok           = ok ? 1u : 0u;
            pend.err_no       = err_no;
            pend.dmabuf_fd    = task.dmabuf_fd;
            pend.slot_id      = task.slot_id;
            pend.mb_entry_idx = task.mb_entry_idx;
            pend.dsp_vaddr    = task.dsp_vaddr;
            pend.ufs_bytes    = ufs_bytes;

            ec_mb_pending_t local_items[Q4_MAX_MISSES_PER_LAYER];
            uint32_t n_local = 0u;
            if (b->flush_thresh <= 1u) {
                local_items[0] = pend;
                n_local = 1u;
            } else {
                /* #1028: ALWAYS enter b->flush_mu when b->flush_thresh > 1 so a mid-wave
                 * flip of b->no_batch_flush drains any previously buffered b->pending[] items
                 * instead of stranding them forever and deadlocking batch.done! */
                pthread_mutex_lock(&b->flush_mu);
                b->pending[b->pending_cnt++] = pend;
                b->finished_tasks++;
                const bool bypass = atomic_load_explicit(&b->no_batch_flush, memory_order_acquire);
                if (bypass || b->pending_cnt >= b->flush_thresh || b->finished_tasks >= b->n_io_tasks) {
                    n_local = b->pending_cnt;
                    memcpy(local_items, b->pending, n_local * sizeof(ec_mb_pending_t));
                    b->pending_cnt = 0u;
                }
                pthread_mutex_unlock(&b->flush_mu);
            }
            if (n_local > 0u) {
                ec_publish_mb_entries(ec, b, local_items, n_local);
            }
            continue;
        }

        if (task.kind == EC_TASK_UFS_TO_T2) {
            if (task.is_prefetch) {
                /* #850: NEVER write sh_slots[] or sh_lookup[] from background prefetch worker!
                 * Quiescent publish happens in before_pass_b / flush_deferred_syncs / drain_prefetch. */
                pthread_mutex_lock(&ec->mu);
                ec_t2_slot_t *ts = &ec->t2_slots[task.slot_id];
                if (ts->in_flight > 0) ts->in_flight--;
                if (ok) {
                    if (!task.defer_dmabuf_sync && ts->needs_dmabuf_sync == 1u) {
                        ts->needs_dmabuf_sync = 2u;
                    }
                } else if (ts->expert_key != EC_INVALID_KEY) {
                    ec->key_to_t2[ts->expert_key] = EC_INVALID_SLOT;
                    ec_class_t *tcl = &ec->t2_cls[ts->size_class];
                    if (ts->seg == EC_SEG_PROB) t2l_remove(ec->t2_slots, &tcl->prob, task.slot_id);
                    else if (ts->seg == EC_SEG_PROT) t2l_remove(ec->t2_slots, &tcl->prot, task.slot_id);
                    ts->seg = EC_SEG_NONE;
                    ts->expert_key = EC_INVALID_KEY;
                    ts->prefetched = 0;
                    ts->cold_admit = 0;
                    ts->needs_dmabuf_sync = 0;
                    if (ec->t2_used > 0) ec->t2_used--;
                    if (ts->in_flight == 0) t2l_push_back(ec->t2_slots, &tcl->free_list, task.slot_id);
                }
                pthread_mutex_unlock(&ec->mu);
            } else if (!task.defer_dmabuf_sync) {
                /* Non-deferred direct sync task: publish AFTER worker I/O+sync!
                 * (#1609: When defer_dmabuf_sync==1u, quiescent preload flushes ONCE per unique
                 * dmabuf_fd and publishes sh_slots/sh_lookup strictly AFTER the flush completes.) */
                pthread_mutex_lock(&ec->mu);
                ec_t2_slot_t *ts = &ec->t2_slots[task.slot_id];
                if (ok && ec->sh_slots && ec->t2_mode == Q4_T2_DMA40 &&
                    ec->t1_total + task.slot_id < ec->sh_max_slots &&
                    ts->expert_key != EC_INVALID_KEY && ts->dsp_addr != 0ULL) {
                    uint32_t k = ts->expert_key;
                    uint16_t lid = (uint16_t)(k / ec->experts_per_layer);
                    uint16_t eid = (uint16_t)(k % ec->experts_per_layer);
                    uint32_t st  = (ts->seg == EC_SEG_PINNED) ? Q4_SLOT_PINNED : Q4_SLOT_READY;
                    sync_shared_t2_slot(ec, task.slot_id, q4_pack_expert_key(lid, eid),
                                        st, ec->locs[k].aligned_size, true);
                    ec_arm64_dsb_osh();
                    if (ec->key_to_t1[k] == EC_INVALID_SLOT) {
                        sync_shared_lookup(ec, k, ec->t1_total + task.slot_id);
                    }
                    ec_arm64_dsb_osh();
                }
                pthread_mutex_unlock(&ec->mu);
            }
            atomic_store_explicit(&ec->t2_ready[task.slot_id], ok ? 1u : 2u, memory_order_release);
        } else {
            if (task.is_prefetch) {
                /* #850: NEVER write sh_slots[] or sh_lookup[] from background prefetch worker! */
                pthread_mutex_lock(&ec->mu);
                ec_slot_t *s = &ec->t1_slots[task.slot_id];
                if (s->in_flight > 0) s->in_flight--;
                if (ok) {
                    if (!task.defer_dmabuf_sync && s->needs_dmabuf_sync == 1u) {
                        s->needs_dmabuf_sync = 2u;
                    }
                } else if (s->expert_key != EC_INVALID_KEY) {
                    ec->key_to_t1[s->expert_key] = EC_INVALID_SLOT;
                    ec_class_t *cl = &ec->t1_cls[s->size_class];
                    if (s->seg == EC_SEG_PROB) t1l_remove(ec->t1_slots, &cl->prob, task.slot_id);
                    else if (s->seg == EC_SEG_PROT) t1l_remove(ec->t1_slots, &cl->prot, task.slot_id);
                    s->seg = EC_SEG_NONE;
                    s->expert_key = EC_INVALID_KEY;
                    s->prefetched = 0;
                    s->cold_admit = 0;
                    s->needs_dmabuf_sync = 0;
                    if (ec->t1_used > 0) ec->t1_used--;
                    if (s->in_flight == 0) t1l_push_back(ec->t1_slots, &cl->free_list, task.slot_id);
                }
                pthread_mutex_unlock(&ec->mu);
            } else if (!task.defer_dmabuf_sync) {
                /* Quiescent prepare_layer (non-deferred): publish AFTER worker I/O+sync!
                 * (#1609: When defer_dmabuf_sync==1u, preload flushes ONCE per unique dmabuf_fd
                 * and publishes sh_slots/sh_lookup strictly AFTER the flush completes.) */
                pthread_mutex_lock(&ec->mu);
                ec_slot_t *s = &ec->t1_slots[task.slot_id];
                if (ok && ec->sh_slots && task.slot_id < ec->t1_total &&
                    s->expert_key != EC_INVALID_KEY && ec->key_to_t1[s->expert_key] == task.slot_id) {
                    uint32_t k = s->expert_key;
                    uint16_t lid = (uint16_t)(k / ec->experts_per_layer);
                    uint16_t eid = (uint16_t)(k % ec->experts_per_layer);
                    uint32_t st  = (s->seg == EC_SEG_PINNED) ? Q4_SLOT_PINNED : Q4_SLOT_READY;
                    sync_shared_slot(ec, task.slot_id, q4_pack_expert_key(lid, eid),
                                     st, ec->locs[k].aligned_size, true);
                    ec_arm64_dsb_osh();
                    sync_shared_lookup(ec, k, task.slot_id);
                    ec_arm64_dsb_osh();
                } else if (!ok && ec->sh_slots && task.slot_id < ec->t1_total) {
                    sync_shared_slot(ec, task.slot_id, 0xFFFFFFFFu, Q4_SLOT_EMPTY, s->stride_bytes, false);
                    ec_arm64_dsb_osh();
                }
                pthread_mutex_unlock(&ec->mu);
            } else if (!ok && ec->sh_slots && task.slot_id < ec->t1_total) {
                pthread_mutex_lock(&ec->mu);
                ec_slot_t *s = &ec->t1_slots[task.slot_id];
                sync_shared_slot(ec, task.slot_id, 0xFFFFFFFFu, Q4_SLOT_EMPTY, s->stride_bytes, false);
                ec_arm64_dsb_osh();
                pthread_mutex_unlock(&ec->mu);
            }
            atomic_store_explicit(&ec->ready_words[task.slot_id], ok ? 1u : 2u, memory_order_release);
        }
        if (task.is_prefetch) {
            atomic_fetch_sub_explicit(&ec->prefetch_in_flight, 1u, memory_order_acq_rel);
        }

        pthread_mutex_lock(&ec->done_mu);
        pthread_cond_broadcast(&ec->done_cv);
        pthread_mutex_unlock(&ec->done_mu);
    }
    free(bounce);
    return NULL;
}

static int ec_enqueue_tasks(q4_expert_cache_t *ec, const ec_io_task_t *tasks, size_t n) {
    if (n == 0) return 0;
    pthread_mutex_lock(&ec->q_mu);
    if (ec->q_count + n > ec->q_cap) {
        size_t nc = ec->q_cap ? ec->q_cap * 2 : 256;
        while (nc < ec->q_count + n) nc *= 2;
        ec_io_task_t *nq = (ec_io_task_t *)malloc(nc * sizeof(ec_io_task_t));
        if (!nq) { pthread_mutex_unlock(&ec->q_mu); return -1; }
        if (ec->queue && ec->q_cap > 0u) {
            for (size_t i = 0; i < ec->q_count; i++) {
                nq[i] = ec->queue[(ec->q_head + i) % ec->q_cap];
            }
        } else {
            ec->q_count = 0;
        }
        free(ec->queue);
        ec->queue = nq; ec->q_cap = nc; ec->q_head = 0; ec->q_tail = ec->q_count;
    }
    for (size_t i = 0; i < n; i++) {
        ec->queue[ec->q_tail] = tasks[i];
        ec->q_tail = (ec->q_tail + 1) % ec->q_cap;
        ec->q_count++;
    }
    pthread_cond_broadcast(&ec->q_cv);
    pthread_mutex_unlock(&ec->q_mu);
    return 0;
}

static int ec_enqueue_prefetch_tasks(q4_expert_cache_t *ec, const ec_io_task_t *tasks, size_t n) {
    if (n == 0) return 0;
    pthread_mutex_lock(&ec->q_mu);
    if (ec->pf_q_count + n > ec->pf_q_cap) {
        size_t nc = ec->pf_q_cap ? ec->pf_q_cap * 2 : 64;
        while (nc < ec->pf_q_count + n) nc *= 2;
        ec_io_task_t *nq = (ec_io_task_t *)malloc(nc * sizeof(ec_io_task_t));
        if (!nq) { pthread_mutex_unlock(&ec->q_mu); return -1; }
        if (ec->pf_queue && ec->pf_q_cap > 0u) {
            for (size_t i = 0; i < ec->pf_q_count; i++) {
                nq[i] = ec->pf_queue[(ec->pf_q_head + i) % ec->pf_q_cap];
            }
        } else {
            ec->pf_q_count = 0;
        }
        free(ec->pf_queue);
        ec->pf_queue = nq; ec->pf_q_cap = nc; ec->pf_q_head = 0; ec->pf_q_tail = ec->pf_q_count;
    }
    for (size_t i = 0; i < n; i++) {
        ec->pf_queue[ec->pf_q_tail] = tasks[i];
        ec->pf_q_tail = (ec->pf_q_tail + 1) % ec->pf_q_cap;
        ec->pf_q_count++;
    }
    pthread_cond_broadcast(&ec->q_cv);
    pthread_mutex_unlock(&ec->q_mu);
    return 0;
}

static int cmp_u32_asc(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x < y) ? -1 : (x > y ? 1 : 0);
}

static int cmp_task_prio(const void *pa, const void *pb) {
    /* Priority order: (0) Tier-2 RAM memcpy, (1) demand Tier-3 UFS, (2) speculative prefetch */
    const ec_io_task_t *a = (const ec_io_task_t *)pa;
    const ec_io_task_t *b = (const ec_io_task_t *)pb;
    int pa_k = a->is_prefetch ? 2 : ((a->kind == EC_TASK_T2_TO_T1) ? 0 : 1);
    int pb_k = b->is_prefetch ? 2 : ((b->kind == EC_TASK_T2_TO_T1) ? 0 : 1);
    if (pa_k != pb_k) return pa_k - pb_k;
    return (a->file_offset < b->file_offset) ? -1 : (a->file_offset > b->file_offset ? 1 : 0);
}

q4_expert_cache_t *q4_ecache_create(const char *model_path,
                                    uint32_t num_layers,
                                    uint32_t experts_per_layer,
                                    const q4_expert_loc_t *locs,
                                    uint32_t slot_stride_bytes,
                                    const q4_rpc_chunk_desc_t *chunks,
                                    uint32_t num_chunks,
                                    int num_io_threads,
                                    _Atomic uint32_t *shared_ready_words) {
    if (!model_path || !locs || !chunks || num_chunks == 0 ||
        num_layers == 0 || experts_per_layer == 0) return NULL;
    if (num_io_threads < 1) num_io_threads = 8;
    if (num_io_threads > (int)Q4_MAX_IO_THREADS) num_io_threads = (int)Q4_MAX_IO_THREADS;

    q4_expert_cache_t *ec = (q4_expert_cache_t *)calloc(1, sizeof(*ec));
    if (!ec) return NULL;
    ec->fd = open_odirect_ro(model_path, &ec->o_direct);
    if (ec->fd < 0) { free(ec); return NULL; }

    ec->num_layers = num_layers;
    ec->experts_per_layer = experts_per_layer;
    ec->num_experts_total = num_layers * experts_per_layer;
    ec->num_threads = num_io_threads;
    ec->t2_mode            = Q4_T2_HYBRID_CPU;
    ec->dmabuf_sync        = true;
    atomic_init(&ec->t2_gpu_iocoherent, false);
    atomic_init(&ec->all_pinned_atomic, 0u);
    ec->io_dmabuf_fd       = -1;
    ec->cur_freq_weight    = 1.0;
    ec->last_layer_id      = UINT32_MAX;
    ec->prefill_cold_admit = true;
    q4_d05_hot_gate_init(&ec->d05_hot_gate);
    q4_smmu_quarantine_init(&ec->smmu_q);

    ec->locs       = (q4_expert_loc_t *)malloc(ec->num_experts_total * sizeof(q4_expert_loc_t));
    ec->key_to_t1  = (uint32_t *)malloc(ec->num_experts_total * sizeof(uint32_t));
    ec->key_to_t2  = (uint32_t *)malloc(ec->num_experts_total * sizeof(uint32_t));
    ec->key_freq   = (uint64_t *)calloc(ec->num_experts_total, sizeof(uint64_t));
    ec->key_freq_w = (double *)calloc(ec->num_experts_total, sizeof(double));
    ec->key_class  = (uint8_t *)calloc(ec->num_experts_total, sizeof(uint8_t));
    if (!ec->locs || !ec->key_to_t1 || !ec->key_to_t2 || !ec->key_freq || !ec->key_freq_w || !ec->key_class) {
        q4_ecache_destroy(ec); return NULL;
    }

    uint32_t max_sz = 4096u, min_sz = UINT32_MAX;
    for (uint32_t i = 0; i < ec->num_experts_total; i++) {
        ec->locs[i] = locs[i];
        uint32_t asz = locs[i].aligned_size ? locs[i].aligned_size : locs[i].byte_size;
        asz = q4_align_up_u32(asz ? asz : 4096u, 4096u);
        ec->locs[i].aligned_size = asz;
        if (asz > max_sz) max_sz = asz;
        if (asz < min_sz) min_sz = asz;
        ec->key_to_t1[i] = EC_INVALID_SLOT;
        ec->key_to_t2[i] = EC_INVALID_SLOT;
    }

    uint32_t class_counts[EC_MAX_CLASSES] = {0};
    if (slot_stride_bytes > 0 || min_sz == max_sz || (max_sz - min_sz) <= 32768u) {
        uint32_t st = q4_align_up_u32((slot_stride_bytes >= max_sz) ? slot_stride_bytes : max_sz, 4096u);
        ec->num_classes = 1;
        ec->t1_cls[0].stride_bytes = st;
        ec->t2_cls[0].stride_bytes = st;
        ec->slot_stride_bytes = st;
        class_counts[0] = ec->num_experts_total;
    } else {
        uint32_t *sorted = (uint32_t *)malloc(ec->num_experts_total * sizeof(uint32_t));
        uint32_t *u_sz   = (uint32_t *)malloc(ec->num_experts_total * sizeof(uint32_t));
        uint64_t *u_cnt  = (uint64_t *)malloc(ec->num_experts_total * sizeof(uint64_t));
        if (!sorted || !u_sz || !u_cnt) {
            free(sorted); free(u_sz); free(u_cnt);
            q4_ecache_destroy(ec); return NULL;
        }
        for (uint32_t i = 0; i < ec->num_experts_total; i++) sorted[i] = ec->locs[i].aligned_size;
        qsort(sorted, ec->num_experts_total, sizeof(uint32_t), cmp_u32_asc);

        /* #286: run-length encode unique 4 KiB-aligned sizes and greedily merge the adjacent
         * pair with minimum added internal-fragmentation waste down to <= EC_MAX_CLASSES (16). */
        uint32_t nu = 0u;
        for (uint32_t i = 0; i < ec->num_experts_total; i++) {
            if (nu > 0u && sorted[i] == u_sz[nu - 1u]) {
                u_cnt[nu - 1u]++;
            } else {
                u_sz[nu]  = sorted[i];
                u_cnt[nu] = 1ULL;
                nu++;
            }
        }
        free(sorted);
        while (nu > EC_MAX_CLASSES) {
            uint32_t best_j = 0u;
            uint64_t best_waste = UINT64_MAX;
            for (uint32_t j = 0u; j + 1u < nu; j++) {
                uint64_t diff = (uint64_t)(u_sz[j + 1u] - u_sz[j]);
                uint64_t w = (diff > 0ULL && u_cnt[j] > UINT64_MAX / diff)
                           ? UINT64_MAX : (u_cnt[j] * diff);
                if (w < best_waste) {
                    best_waste = w;
                    best_j = j;
                }
            }
            u_sz[best_j]   = u_sz[best_j + 1u];
            u_cnt[best_j] += u_cnt[best_j + 1u];
            if (best_j + 2u < nu) {
                memmove(&u_sz[best_j + 1u],  &u_sz[best_j + 2u],  (nu - best_j - 2u) * sizeof(uint32_t));
                memmove(&u_cnt[best_j + 1u], &u_cnt[best_j + 2u], (nu - best_j - 2u) * sizeof(uint64_t));
            }
            nu--;
        }
        uint32_t bounds[EC_MAX_CLASSES];
        uint32_t nb = nu ? nu : 1u;
        for (uint32_t c = 0; c < nb; c++) bounds[c] = u_sz[c];
        bounds[nb - 1u] = max_sz;
        free(u_sz);
        free(u_cnt);

        ec->num_classes = nb;
        ec->slot_stride_bytes = max_sz;
        for (uint32_t c = 0; c < nb; c++) {
            ec->t1_cls[c].stride_bytes = bounds[c];
            ec->t2_cls[c].stride_bytes = bounds[c];
        }
        for (uint32_t i = 0; i < ec->num_experts_total; i++) {
            uint32_t sz = ec->locs[i].aligned_size;
            uint8_t cls = (uint8_t)(nb - 1);
            for (uint32_t c = 0; c < nb; c++) {
                if (sz <= bounds[c]) { cls = (uint8_t)c; break; }
            }
            ec->key_class[i] = cls;
            class_counts[cls]++;
        }
    }

    for (uint32_t c = 0; c < ec->num_classes; c++) {
        ecl_init(&ec->t1_cls[c].free_list); ecl_init(&ec->t1_cls[c].prob); ecl_init(&ec->t1_cls[c].prot);
        ecl_init(&ec->t2_cls[c].free_list); ecl_init(&ec->t2_cls[c].prob); ecl_init(&ec->t2_cls[c].prot);
    }

    uint64_t total_chunk_bytes = 0;
    for (uint32_t ch = 0; ch < num_chunks; ch++) total_chunk_bytes += chunks[ch].size_bytes;

    uint64_t demand_bytes[EC_MAX_CLASSES] = {0}, total_demand = 0;
    for (uint32_t c = 0; c < ec->num_classes; c++) {
        demand_bytes[c] = (uint64_t)class_counts[c] * (uint64_t)ec->t1_cls[c].stride_bytes;
        total_demand += demand_bytes[c];
    }

    uint32_t rem_target[EC_MAX_CLASSES] = {0};
    if (ec->num_classes == 1) {
        for (uint32_t ch = 0; ch < num_chunks; ch++) {
            rem_target[0] += (uint32_t)(chunks[ch].size_bytes / ec->t1_cls[0].stride_bytes);
        }
    } else {
        const uint32_t min_per_cls = (ec->num_classes > 4u) ? 2u : 8u;
        for (uint32_t c = 0; c < ec->num_classes; c++) {
            double frac = total_demand ? ((double)demand_bytes[c] / (double)total_demand) : 0.0;
            uint32_t ns = (uint32_t)((frac * (double)total_chunk_bytes) / (double)ec->t1_cls[c].stride_bytes);
            if (ns < min_per_cls && class_counts[c] > 0) {
                ns = (class_counts[c] < min_per_cls) ? class_counts[c] : min_per_cls;
            }
            rem_target[c] = ns;
        }
    }

    uint32_t max_possible = 0;
    for (uint32_t ch = 0; ch < num_chunks; ch++) {
        max_possible += (uint32_t)(chunks[ch].size_bytes / ec->t1_cls[0].stride_bytes) + 1u;
    }
    ec->t1_slots = (ec_slot_t *)calloc(max_possible ? max_possible : 1u, sizeof(ec_slot_t));
    if (!ec->t1_slots) { q4_ecache_destroy(ec); return NULL; }

    uint32_t cur_slot = 0;
    uint64_t rem_chunk_bytes = total_chunk_bytes;
    for (uint32_t ch = 0; ch < num_chunks; ch++) {
        const q4_rpc_chunk_desc_t *cd = &chunks[ch];
        size_t mis = (size_t)((uintptr_t)cd->host_ptr & 4095u);
        size_t off = mis ? (4096u - mis) : 0u;
        /* #850: Proportional per-chunk striping across ALL size classes (FIFO push_back)
         * so mixed-class cold allocations pack into 1 slab at a time instead of N slabs! */
        uint32_t ch_quota[EC_MAX_CLASSES] = {0};
        double share = (rem_chunk_bytes > 0ULL)
                     ? ((double)cd->size_bytes / (double)rem_chunk_bytes) : 1.0;
        if (share > 1.0) share = 1.0;
        for (uint32_t c = 0; c < ec->num_classes; c++) {
            if (ch + 1u == num_chunks) {
                ch_quota[c] = rem_target[c];
            } else if (rem_target[c] > 0u) {
                uint32_t q = (uint32_t)ceil((double)rem_target[c] * share);
                if (q > rem_target[c]) q = rem_target[c];
                ch_quota[c] = q;
            }
        }
        bool progress = true;
        while (progress && off < cd->size_bytes) {
            progress = false;
            for (int ci = (int)ec->num_classes - 1; ci >= 0; ci--) {
                uint32_t st = ec->t1_cls[ci].stride_bytes;
                if (ch_quota[ci] > 0u && rem_target[ci] > 0u &&
                    off + st <= cd->size_bytes && cur_slot < max_possible) {
                    ec_slot_t *s = &ec->t1_slots[cur_slot];
                    s->slot_id = cur_slot; s->region_id = cd->region_id; s->dmabuf_fd = cd->dmabuf_fd;
                    s->chunk_offset = (uint32_t)off; s->stride_bytes = st;
                    s->host_ptr = cd->host_ptr + off; s->dsp_addr = cd->dsp_addr + off;
                    s->size_class = (uint8_t)ci; s->seg = EC_SEG_NONE;
                    s->expert_key = EC_INVALID_KEY; s->prev = s->next = EC_INVALID_SLOT;
                    t1l_push_back(ec->t1_slots, &ec->t1_cls[ci].free_list, cur_slot);
                    ec->t1_cls[ci].total_slots++;
                    cur_slot++; off += st; ch_quota[ci]--; rem_target[ci]--; progress = true;
                }
            }
            if (!progress) {
                for (int ci = (int)ec->num_classes - 1; ci >= 0; ci--) {
                    uint32_t st = ec->t1_cls[ci].stride_bytes;
                    if (rem_target[ci] > 0u && off + st <= cd->size_bytes && cur_slot < max_possible) {
                        ec_slot_t *s = &ec->t1_slots[cur_slot];
                        s->slot_id = cur_slot; s->region_id = cd->region_id; s->dmabuf_fd = cd->dmabuf_fd;
                        s->chunk_offset = (uint32_t)off; s->stride_bytes = st;
                        s->host_ptr = cd->host_ptr + off; s->dsp_addr = cd->dsp_addr + off;
                        s->size_class = (uint8_t)ci; s->seg = EC_SEG_NONE;
                        s->expert_key = EC_INVALID_KEY; s->prev = s->next = EC_INVALID_SLOT;
                        t1l_push_back(ec->t1_slots, &ec->t1_cls[ci].free_list, cur_slot);
                        ec->t1_cls[ci].total_slots++;
                        cur_slot++; off += st; rem_target[ci]--; progress = true;
                    }
                }
            }
            if (!progress) {
                for (int ci = (int)ec->num_classes - 1; ci >= 0; ci--) {
                    uint32_t st = ec->t1_cls[ci].stride_bytes;
                    if (off + st <= cd->size_bytes && cur_slot < max_possible) {
                        ec_slot_t *s = &ec->t1_slots[cur_slot];
                        s->slot_id = cur_slot; s->region_id = cd->region_id; s->dmabuf_fd = cd->dmabuf_fd;
                        s->chunk_offset = (uint32_t)off; s->stride_bytes = st;
                        s->host_ptr = cd->host_ptr + off; s->dsp_addr = cd->dsp_addr + off;
                        s->size_class = (uint8_t)ci; s->seg = EC_SEG_NONE;
                        s->expert_key = EC_INVALID_KEY; s->prev = s->next = EC_INVALID_SLOT;
                        t1l_push_back(ec->t1_slots, &ec->t1_cls[ci].free_list, cur_slot);
                        ec->t1_cls[ci].total_slots++;
                        cur_slot++; off += st; progress = true;
                        break;
                    }
                }
            }
        }
        rem_chunk_bytes = (rem_chunk_bytes > cd->size_bytes) ? (rem_chunk_bytes - cd->size_bytes) : 0ULL;
    }

    ec->t1_total = cur_slot;
    if (ec->t1_total == 0) { q4_ecache_destroy(ec); return NULL; }
    for (uint32_t c = 0; c < ec->num_classes; c++) {
        ec->t1_cls[c].prot_cap = (ec->t1_cls[c].total_slots * 3u) / 4u;
        if (ec->t1_cls[c].prot_cap == 0 && ec->t1_cls[c].total_slots > 1) ec->t1_cls[c].prot_cap = 1;
    }

    if (shared_ready_words) {
        ec->ready_words = shared_ready_words;
        ec->owns_ready_words = false;
    } else {
        ec->ready_words = (_Atomic uint32_t *)calloc(ec->t1_total, sizeof(_Atomic uint32_t));
        if (!ec->ready_words) { q4_ecache_destroy(ec); return NULL; }
        ec->owns_ready_words = true;
    }
    for (uint32_t i = 0; i < ec->t1_total; i++) atomic_init(&ec->ready_words[i], 0u);

    pthread_mutex_init(&ec->mu, NULL);
    pthread_mutex_init(&ec->q_mu, NULL);
    pthread_cond_init(&ec->q_cv, NULL);
    pthread_mutex_init(&ec->done_mu, NULL);
    pthread_cond_init(&ec->done_cv, NULL);

    ec->q_cap = 512;
    ec->queue = (ec_io_task_t *)malloc(ec->q_cap * sizeof(ec_io_task_t));
    ec->deferred_cap = 1024u;
    ec->deferred_slots = (ec_deferred_slot_t *)calloc(ec->deferred_cap, sizeof(ec_deferred_slot_t));
    ec->pending_sh_cap = 1024u;
    ec->pending_sh_pub = (ec_deferred_slot_t *)calloc(ec->pending_sh_cap, sizeof(ec_deferred_slot_t));
    atomic_init(&ec->bg_flush_active, false);
    if (!ec->queue || !ec->deferred_slots || !ec->pending_sh_pub) { q4_ecache_destroy(ec); return NULL; }

    for (int t = 0; t < ec->num_threads; t++) {
        if (pthread_create(&ec->threads[t], NULL, ec_io_worker, ec) != 0) {
            ec->num_threads = t; q4_ecache_destroy(ec); return NULL;
        }
    }
    return ec;
}

typedef struct ec_rank_item {
    uint32_t key;
    uint64_t freq;
    double   score;
} ec_rank_item_t;

static int cmp_ec_rank_desc(const void *pa, const void *pb) {
    const ec_rank_item_t *a = (const ec_rank_item_t *)pa;
    const ec_rank_item_t *b = (const ec_rank_item_t *)pb;
    if (a->score > b->score) return -1;
    if (a->score < b->score) return 1;
    if (a->freq > b->freq) return -1;
    if (a->freq < b->freq) return 1;
    return (a->key < b->key) ? -1 : ((a->key > b->key) ? 1 : 0);
}

/* MoE-CORE (#111/#134/#286): entropy-weighted descending expert hotness ranking. */
static ec_rank_item_t *ec_build_ranked_items(const q4_expert_cache_t *ec,
                                             const uint64_t *freqs,
                                             uint32_t n_freqs) {
    if (!ec || !freqs || n_freqs == 0u) return NULL;
    const uint32_t nl  = ec->num_layers;
    const uint32_t epl = ec->experts_per_layer;
    double *layer_w = (double *)malloc((nl ? nl : 1u) * sizeof(double));
    if (layer_w) {
        double log_e = (epl > 1u) ? log2((double)epl) : 1.0;
        for (uint32_t l = 0; l < nl; l++) {
            layer_w[l] = 1.0;
            if (nl <= 1u || epl <= 1u) continue;
            uint64_t base_k64 = (uint64_t)l * (uint64_t)epl;
            if (base_k64 >= (uint64_t)n_freqs || (uint64_t)epl > (uint64_t)n_freqs - base_k64) continue;
            uint32_t base_k = (uint32_t)base_k64;
            double lsum = 0.0;
            for (uint32_t e = 0; e < epl; e++) lsum += (double)freqs[base_k + e];
            if (lsum <= 0.0) continue;
            double h = 0.0;
            for (uint32_t e = 0; e < epl; e++) {
                double p = (double)freqs[base_k + e] / lsum;
                if (p > 0.0) h -= p * log2(p);
            }
            double hn = h / log_e;
            if (hn < 0.0) hn = 0.0;
            if (hn > 1.0) hn = 1.0;
            layer_w[l] = 1.5 - 0.5 * hn;
        }
    }
    ec_rank_item_t *items = (ec_rank_item_t *)malloc((size_t)n_freqs * sizeof(ec_rank_item_t));
    if (!items) { free(layer_w); return NULL; }
    for (uint32_t i = 0; i < n_freqs; i++) {
        uint32_t lid = epl ? (i / epl) : 0u;
        double lw = (layer_w && lid < nl) ? layer_w[lid] : 1.0;
        items[i].key   = i;
        items[i].freq  = freqs[i];
        items[i].score = (double)freqs[i] * lw;
    }
    free(layer_w);
    qsort(items, n_freqs, sizeof(ec_rank_item_t), cmp_ec_rank_desc);
    return items;
}

uint32_t q4_ecache_attach_tier2(q4_expert_cache_t *ec,
                                const q4_rpc_chunk_desc_t *t2_chunks,
                                uint32_t num_t2_chunks) {
    if (!ec || !t2_chunks || num_t2_chunks == 0 || ec->t2_slots != NULL) return 0;

    uint32_t class_counts[EC_MAX_CLASSES] = {0};
    for (uint32_t i = 0; i < ec->num_experts_total; i++) class_counts[ec->key_class[i]]++;

    uint64_t tot_b = 0, tot_d = 0;
    for (uint32_t ch = 0; ch < num_t2_chunks; ch++) tot_b += t2_chunks[ch].size_bytes;
    for (uint32_t c = 0; c < ec->num_classes; c++) {
        tot_d += (uint64_t)class_counts[c] * (uint64_t)ec->t2_cls[c].stride_bytes;
    }

    uint32_t rem[EC_MAX_CLASSES] = {0};
    uint32_t max_p = 0;
    for (uint32_t ch = 0; ch < num_t2_chunks; ch++) {
        max_p += (uint32_t)(t2_chunks[ch].size_bytes / ec->t2_cls[0].stride_bytes) + 1u;
    }
    bool has_prof = false;
    for (uint32_t i = 0; i < ec->num_experts_total; i++) {
        if (ec->key_freq[i] > 0ULL) { has_prof = true; break; }
    }
    ec_rank_item_t *ranked = (has_prof && ec->num_classes > 1u)
                           ? ec_build_ranked_items(ec, ec->key_freq, ec->num_experts_total) : NULL;
    if (ranked) {
        /* #286: size Tier-2 class slot budgets strictly from Zipf-ranked spill beyond Tier-1 */
        uint32_t t1_rem[EC_MAX_CLASSES] = {0};
        for (uint32_t c = 0; c < ec->num_classes; c++) t1_rem[c] = ec->t1_cls[c].free_list.count;
        uint64_t used_b = 0ULL;
        uint64_t min_stride = ec->t2_cls[0].stride_bytes;
        for (uint32_t i = 0; i < ec->num_experts_total; i++) {
            if (ranked[i].freq == 0ULL) break;
            uint32_t ci = ec->key_class[ranked[i].key];
            if (t1_rem[ci] > 0u) {
                t1_rem[ci]--;
            } else {
                uint64_t st = ec->t2_cls[ci].stride_bytes;
                if (used_b + st <= tot_b) {
                    rem[ci]++;
                    used_b += st;
                    if (tot_b - used_b < min_stride) break;
                }
            }
        }
        free(ranked);
        if (tot_b > used_b + min_stride) {
            uint64_t left_b = tot_b - used_b, left_d = 0ULL;
            uint32_t unplaced[EC_MAX_CLASSES] = {0};
            for (uint32_t c = 0; c < ec->num_classes; c++) {
                uint32_t cov = ec->t1_cls[c].free_list.count + rem[c];
                unplaced[c] = (class_counts[c] > cov) ? (class_counts[c] - cov) : 0u;
                left_d += (uint64_t)unplaced[c] * (uint64_t)ec->t2_cls[c].stride_bytes;
            }
            if (left_d > 0ULL) {
                for (uint32_t c = 0; c < ec->num_classes; c++) {
                    double frac = ((double)unplaced[c] * (double)ec->t2_cls[c].stride_bytes) / (double)left_d;
                    rem[c] += (uint32_t)((frac * (double)left_b) / (double)ec->t2_cls[c].stride_bytes);
                }
            }
        }
    } else {
        /* #417: If all remaining unplaced experts fit inside Tier-2 (e.g. V4_fitq_10g 100%-RAM),
         * reserve exact unplaced[c] per class first so multi-class rounding never starves any class! */
        uint32_t unplaced[EC_MAX_CLASSES] = {0};
        uint64_t unplaced_b = 0ULL;
        for (uint32_t c = 0; c < ec->num_classes; c++) {
            uint32_t t1_c = ec->t1_cls[c].free_list.count;
            unplaced[c] = (class_counts[c] > t1_c) ? (class_counts[c] - t1_c) : 0u;
            unplaced_b += (uint64_t)unplaced[c] * (uint64_t)ec->t2_cls[c].stride_bytes;
        }
        if (unplaced_b > 0ULL && unplaced_b <= tot_b) {
            for (uint32_t c = 0; c < ec->num_classes; c++) rem[c] = unplaced[c];
        } else {
            for (uint32_t c = 0; c < ec->num_classes; c++) {
                double frac = tot_d ? (((double)class_counts[c] * (double)ec->t2_cls[c].stride_bytes) / (double)tot_d) : 0.0;
                rem[c] = (uint32_t)((frac * (double)tot_b) / (double)ec->t2_cls[c].stride_bytes);
            }
        }
    }

    /* #1239: Guarantee a single-layer top size class (e.g. blk.40 MTP 256 x 1,728 KiB Q4_K)
     * holds all <= experts_per_layer experts across T1+T2 dma40 when the top-up is <= 12.5%
     * of T2 RAM (~1.3% on 16 GB SM8850), eliminating both 256-miss wave ENOSPC and UFS thrashing! */
    if (ec->num_classes > 1u) {
        bool t2_has_ext40 = false;
        for (uint32_t ch = 0; ch < num_t2_chunks; ch++) {
            if (q4_va_is_ext40(t2_chunks[ch].dsp_addr)) { t2_has_ext40 = true; break; }
        }
        const uint32_t top_ci = ec->num_classes - 1u;
        const uint32_t top_wave_floor = (class_counts[top_ci] < ec->experts_per_layer)
                                      ? class_counts[top_ci] : ec->experts_per_layer;
        const uint32_t top_have = ec->t1_cls[top_ci].total_slots + rem[top_ci];
        if (t2_has_ext40 && top_wave_floor > 0u && top_have < top_wave_floor) {
            const uint32_t shortfall = top_wave_floor - top_have;
            const uint64_t top_st    = (uint64_t)ec->t2_cls[top_ci].stride_bytes;
            const uint64_t extra_b   = (uint64_t)shortfall * top_st;
            if (extra_b > 0ULL && extra_b <= tot_b / 8ULL) {
                uint64_t lower_b = 0ULL;
                for (uint32_t c = 0; c < top_ci; c++) {
                    if (rem[c] > 1u) {
                        lower_b += (uint64_t)(rem[c] - 1u) * (uint64_t)ec->t2_cls[c].stride_bytes;
                    }
                }
                if (lower_b >= extra_b) {
                    uint64_t reclaimed_b = 0ULL;
                    for (uint32_t c = 0; c < top_ci && reclaimed_b < extra_b; c++) {
                        if (rem[c] <= 1u) continue;
                        uint64_t st = (uint64_t)ec->t2_cls[c].stride_bytes;
                        uint64_t avail_c_b = (uint64_t)(rem[c] - 1u) * st;
                        double frac_c = (double)avail_c_b / (double)lower_b;
                        uint32_t trim = (uint32_t)ceil((frac_c * (double)extra_b) / (double)st);
                        if (trim > rem[c] - 1u) trim = rem[c] - 1u;
                        rem[c] -= trim;
                        reclaimed_b += (uint64_t)trim * st;
                    }
                    for (uint32_t c = 0; c < top_ci && reclaimed_b < extra_b; c++) {
                        uint64_t st = (uint64_t)ec->t2_cls[c].stride_bytes;
                        while (rem[c] > 1u && reclaimed_b < extra_b) {
                            rem[c]--;
                            reclaimed_b += st;
                        }
                    }
                    uint32_t add_top = (uint32_t)(reclaimed_b / top_st);
                    if (add_top > shortfall) add_top = shortfall;
                    rem[top_ci] += add_top;
                }
            }
        }
    }

    ec->t2_slots = (ec_t2_slot_t *)calloc(max_p ? max_p : 1u, sizeof(ec_t2_slot_t));
    if (!ec->t2_slots) return 0;

    uint32_t cur = 0;
    uint64_t rem_t2_bytes = tot_b;
    const uint32_t rec_chunks = (num_t2_chunks <= Q4_MAX_MEM_REGIONS) ? num_t2_chunks : Q4_MAX_MEM_REGIONS;
    memset(ec->t2_chunks, 0, sizeof(ec->t2_chunks));
    for (uint32_t ch = 0; ch < num_t2_chunks; ch++) {
        const q4_rpc_chunk_desc_t *cd = &t2_chunks[ch];
        const uint32_t ch_first_slot = cur;
        size_t mis = (size_t)((uintptr_t)cd->host_ptr & 4095u);
        size_t off = mis ? (4096u - mis) : 0u;
        /* #850: Proportional per-chunk striping across ALL size classes (FIFO push_back)!
         * Every 512 MiB T2 slab gets its proportional share of ALL 16 size classes, so a
         * cold layer's ~100 mixed-class experts pack into 1 dirty slab (cutting 357 -> ~50 syncs!). */
        uint32_t ch_quota[EC_MAX_CLASSES] = {0};
        double share = (rem_t2_bytes > 0ULL)
                     ? ((double)cd->size_bytes / (double)rem_t2_bytes) : 1.0;
        if (share > 1.0) share = 1.0;
        for (uint32_t c = 0; c < ec->num_classes; c++) {
            if (ch + 1u == num_t2_chunks) {
                ch_quota[c] = rem[c];
            } else if (rem[c] > 0u) {
                uint32_t q = (uint32_t)ceil((double)rem[c] * share);
                if (q > rem[c]) q = rem[c];
                ch_quota[c] = q;
            }
        }
        bool prog = true;
        while (prog && off < cd->size_bytes) {
            prog = false;
            for (int ci = (int)ec->num_classes - 1; ci >= 0; ci--) {
                uint32_t st = ec->t2_cls[ci].stride_bytes;
                if (ch_quota[ci] > 0u && rem[ci] > 0u &&
                    off + st <= cd->size_bytes && cur < max_p) {
                    ec_t2_slot_t *s = &ec->t2_slots[cur];
                    s->t2_id = cur; s->chunk_idx = ch; s->chunk_offset = (uint32_t)off;
                    s->region_id = cd->region_id;
                    s->dmabuf_fd = cd->dmabuf_fd; s->stride_bytes = st;
                    s->host_ptr = cd->host_ptr + off;
                    s->dsp_addr = cd->dsp_addr ? (cd->dsp_addr + off) : 0ULL;
                    s->size_class = (uint8_t)ci; s->seg = EC_SEG_NONE;
                    s->expert_key = EC_INVALID_KEY; s->prev = s->next = EC_INVALID_SLOT;
                    t2l_push_back(ec->t2_slots, &ec->t2_cls[ci].free_list, cur);
                    ec->t2_cls[ci].total_slots++;
                    cur++; off += st; ch_quota[ci]--; rem[ci]--; prog = true;
                }
            }
            if (!prog) {
                for (int ci = (int)ec->num_classes - 1; ci >= 0; ci--) {
                    uint32_t st = ec->t2_cls[ci].stride_bytes;
                    if (rem[ci] > 0u && off + st <= cd->size_bytes && cur < max_p) {
                        ec_t2_slot_t *s = &ec->t2_slots[cur];
                        s->t2_id = cur; s->chunk_idx = ch; s->chunk_offset = (uint32_t)off;
                        s->region_id = cd->region_id;
                        s->dmabuf_fd = cd->dmabuf_fd; s->stride_bytes = st;
                        s->host_ptr = cd->host_ptr + off;
                        s->dsp_addr = cd->dsp_addr ? (cd->dsp_addr + off) : 0ULL;
                        s->size_class = (uint8_t)ci; s->seg = EC_SEG_NONE;
                        s->expert_key = EC_INVALID_KEY; s->prev = s->next = EC_INVALID_SLOT;
                        t2l_push_back(ec->t2_slots, &ec->t2_cls[ci].free_list, cur);
                        ec->t2_cls[ci].total_slots++;
                        cur++; off += st; rem[ci]--; prog = true;
                    }
                }
            }
            if (!prog) {
                for (int ci = (int)ec->num_classes - 1; ci >= 0; ci--) {
                    uint32_t st = ec->t2_cls[ci].stride_bytes;
                    if (off + st <= cd->size_bytes && cur < max_p) {
                        ec_t2_slot_t *s = &ec->t2_slots[cur];
                        s->t2_id = cur; s->chunk_idx = ch; s->chunk_offset = (uint32_t)off;
                        s->region_id = cd->region_id;
                        s->dmabuf_fd = cd->dmabuf_fd; s->stride_bytes = st;
                        s->host_ptr = cd->host_ptr + off;
                        s->dsp_addr = cd->dsp_addr ? (cd->dsp_addr + off) : 0ULL;
                        s->size_class = (uint8_t)ci; s->seg = EC_SEG_NONE;
                        s->expert_key = EC_INVALID_KEY; s->prev = s->next = EC_INVALID_SLOT;
                        t2l_push_back(ec->t2_slots, &ec->t2_cls[ci].free_list, cur);
                        ec->t2_cls[ci].total_slots++;
                        cur++; off += st; prog = true;
                        break;
                    }
                }
            }
        }
        if (ch < rec_chunks) {
            ec_t2_chunk_t *ck = &ec->t2_chunks[ch];
            ck->desc               = *cd;
            ck->orig_size_bytes    = cd->size_bytes;
            ck->backing_size_bytes = cd->size_bytes;
            ck->orig_region_id     = cd->region_id;
            ck->first_slot         = ch_first_slot;
            ck->slot_count         = cur - ch_first_slot;
            ck->state              = EC_CHUNK_ACTIVE;
            ck->is_dmabuf          = (cd->dmabuf_fd >= 0) ? 1u : 0u;
            ck->is_ext40           = q4_va_is_ext40(cd->dsp_addr) ? 1u : 0u;
            ck->is_base            = (ch == 0u && rec_chunks > 1u) ? 1u : 0u;
        }
        rem_t2_bytes = (rem_t2_bytes > cd->size_bytes) ? (rem_t2_bytes - cd->size_bytes) : 0ULL;
    }
    ec->t2_ready = NULL;
    if (cur > 0) {
        ec->t2_ready = (_Atomic uint32_t *)calloc(cur, sizeof(_Atomic uint32_t));
        if (!ec->t2_ready) {
            /* #122: Never leave ec->t2_total > 0 with NULL ec->t2_ready (SIGSEGV). */
            free(ec->t2_slots);
            ec->t2_slots = NULL;
            ec->t2_total = 0u;
            ec->t2_active_slots = 0u;
            ec->n_t2_chunks = 0u;
            ec->t2_base_chunks = 0u;
            for (uint32_t c = 0; c < ec->num_classes; c++) {
                ec->t2_cls[c].free_list.head = ec->t2_cls[c].free_list.tail = EC_INVALID_SLOT;
                ec->t2_cls[c].free_list.count = 0u;
                ec->t2_cls[c].prob.head = ec->t2_cls[c].prob.tail = EC_INVALID_SLOT;
                ec->t2_cls[c].prob.count = 0u;
                ec->t2_cls[c].prot.head = ec->t2_cls[c].prot.tail = EC_INVALID_SLOT;
                ec->t2_cls[c].prot.count = 0u;
                ec->t2_cls[c].total_slots = 0u;
                ec->t2_cls[c].prot_cap = 0u;
                ec->t2_cls[c].pinned_slots = 0u;
                ec->t2_cls[c].staging_slots = 0u;
            }
            return 0u;
        }
        for (uint32_t i = 0; i < cur; i++) atomic_init(&ec->t2_ready[i], 0u);
    }
    ec->t2_total        = cur;
    ec->t2_active_slots = cur;
    ec->n_t2_chunks     = rec_chunks;
    ec->t2_base_chunks  = (rec_chunks > 1u) ? 1u : 0u;
    for (uint32_t c = 0; c < ec->num_classes; c++) {
        ec->t2_cls[c].prot_cap = (ec->t2_cls[c].total_slots * 3u) / 4u;
    }
    return cur;
}

uint32_t q4_ecache_attach_staging_ring(q4_expert_cache_t *ec,
                                       const q4_rpc_chunk_desc_t *staging_chunk) {
    if (!ec || !staging_chunk || !staging_chunk->host_ptr || staging_chunk->size_bytes == 0) return 0;
    if (ec->num_classes == 0u) return 0;
    /* #122: Never advance ec->t1_total beyond a caller-owned shared_ready_words array
     * whose capacity is unknown (prevents ASan heap-buffer-overflow on ready_words[sid]). */
    if (!ec->owns_ready_words) return 0;
    /* Use largest size class stride so ANY expert (incl. blk.40 1,728 KiB Q4_K or W4) fits! */
    uint32_t top_ci = ec->num_classes - 1u;
    uint32_t st = ec->t1_cls[top_ci].stride_bytes;
    if (st == 0u) return 0;
    size_t mis = (size_t)((uintptr_t)staging_chunk->host_ptr & 4095u);
    size_t off = mis ? (4096u - mis) : 0u;
    if (off + st > staging_chunk->size_bytes) return 0;

    uint64_t add64 = (uint64_t)(staging_chunk->size_bytes - off) / (uint64_t)st;
    if (add64 == 0ULL || add64 > (uint64_t)(UINT32_MAX - ec->t1_total)) return 0;
    uint32_t add = (uint32_t)add64;

    pthread_mutex_lock(&ec->mu);
    uint32_t new_tot = ec->t1_total + add;
    ec_slot_t *ns = (ec_slot_t *)realloc(ec->t1_slots, (size_t)new_tot * sizeof(ec_slot_t));
    if (!ns) { pthread_mutex_unlock(&ec->mu); return 0; }
    ec->t1_slots = ns;

    _Atomic uint32_t *nr = (_Atomic uint32_t *)realloc((void *)ec->ready_words,
                                                       (size_t)new_tot * sizeof(_Atomic uint32_t));
    if (!nr) { pthread_mutex_unlock(&ec->mu); return 0; }
    ec->ready_words = nr;

    for (uint32_t i = 0; i < add; i++) {
        uint32_t sid = ec->t1_total + i;
        ec_slot_t *s = &ec->t1_slots[sid];
        memset(s, 0, sizeof(*s));
        s->slot_id      = sid;
        s->region_id    = staging_chunk->region_id;
        s->dmabuf_fd    = staging_chunk->dmabuf_fd;
        s->chunk_offset = (uint32_t)(off + (size_t)i * st);
        s->stride_bytes = st;
        s->host_ptr     = staging_chunk->host_ptr + s->chunk_offset;
        s->dsp_addr     = staging_chunk->dsp_addr + s->chunk_offset;
        s->size_class   = (uint8_t)top_ci;
        s->seg          = EC_SEG_NONE;
        s->is_staging   = 1u;
        s->expert_key   = EC_INVALID_KEY;
        s->prev = s->next = EC_INVALID_SLOT;
        t1l_push_back(ec->t1_slots, &ec->t1_cls[top_ci].free_list, sid);
        ec->t1_cls[top_ci].total_slots++;
        ec->t1_cls[top_ci].staging_slots++;
        if (ec->owns_ready_words) atomic_init(&ec->ready_words[sid], 0u);
    }
    ec->t1_total = new_tot;
    ec->t1_staging_slots += add;
    pthread_mutex_unlock(&ec->mu);
    return add;
}

void q4_ecache_bind_shared_table(q4_expert_cache_t *ec,
                                 q4_exp_cache_hdr_t *hdr,
                                 uint32_t *lookup_table,
                                 q4_exp_slot_t *slots) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    const uint32_t sh_t2 = ec_sh_t2_slots_locked(ec);
    const uint32_t sh_tot = ec->t1_total + sh_t2;
    ec->sh_hdr              = hdr;
    ec->sh_lookup           = lookup_table;
    ec->sh_slots            = slots;
    ec->sh_max_slots        = sh_tot;
    ec->sh_turn_hits_base   = 0ULL;
    ec->sh_turn_misses_base = 0ULL;
    if (hdr) {
        memset(hdr, 0, sizeof(*hdr));
        hdr->magic               = 0x43584534u; /* "4EXC" */
        hdr->version             = Q4_IPC_ABI_VERSION;
        hdr->max_slots           = sh_tot;
        hdr->n_pinned_slots      = ec->t1_pinned + ec->t2_pinned;
        hdr->slot_stride_bytes   = (ec->num_classes == 1) ? ec->slot_stride_bytes : 0u;
        hdr->n_layers_indexed    = ec->num_layers;
        hdr->n_experts_per_layer = ec->experts_per_layer;
        if (lookup_table && (const uint8_t *)lookup_table >= (const uint8_t *)hdr) {
            hdr->lookup_table_off = (uint64_t)((const uint8_t *)lookup_table - (const uint8_t *)hdr);
        }
        if (slots && (const uint8_t *)slots >= (const uint8_t *)hdr) {
            hdr->slots_off = (uint64_t)((const uint8_t *)slots - (const uint8_t *)hdr);
        }
    }
    if (lookup_table) {
        for (uint32_t i = 0; i < ec->num_experts_total; i++) {
            uint32_t sid = ec->key_to_t1[i];
            if (sid < ec->t1_total &&
                ec->t1_slots[sid].needs_dmabuf_sync == 0u &&
                atomic_load_explicit(&ec->ready_words[sid], memory_order_acquire) == 1u) {
                lookup_table[i] = sid;
            } else if (sh_t2 > 0u) {
                uint32_t tid = ec->key_to_t2[i];
                if (tid < sh_t2 && ec->t2_slots[tid].dsp_addr != 0ULL &&
                    ec->t2_slots[tid].needs_dmabuf_sync == 0u &&
                    atomic_load_explicit(&ec->t2_ready[tid], memory_order_acquire) == 1u) {
                    lookup_table[i] = ec->t1_total + tid;
                } else {
                    lookup_table[i] = Q4_SLOT_INVALID;
                }
            } else {
                lookup_table[i] = Q4_SLOT_INVALID;
            }
        }
    }
    uint32_t ready_pinned = 0u;
    if (slots) {
        for (uint32_t sid = 0; sid < ec->t1_total; sid++) {
            ec_slot_t *s = &ec->t1_slots[sid];
            q4_exp_slot_t *ds = &slots[sid];
            memset(ds, 0, sizeof(*ds));
            ds->dsp_vaddr  = s->dsp_addr;
            ds->region_id  = s->region_id;
            ds->byte_size  = s->stride_bytes;
            uint32_t rw = atomic_load_explicit(&ec->ready_words[sid], memory_order_acquire);
            if (s->expert_key != EC_INVALID_KEY && rw != 2u) {
                uint16_t l = (uint16_t)(s->expert_key / ec->experts_per_layer);
                uint16_t e = (uint16_t)(s->expert_key % ec->experts_per_layer);
                ds->packed_key = q4_pack_expert_key(l, e);
                if (rw == 1u) {
                    if (s->seg == EC_SEG_PINNED) { ds->state = Q4_SLOT_PINNED; ready_pinned++; }
                    else                         { ds->state = Q4_SLOT_READY; }
                } else {
                    ds->state = Q4_SLOT_LOADING;
                }
            } else {
                ds->packed_key = 0xFFFFFFFFu;
                ds->state = Q4_SLOT_EMPTY;
            }
        }
        /* #417: Expose 40-bit extended VA Tier-2 dma40 slots directly in sh_slots[t1_total..] */
        for (uint32_t tid = 0; tid < sh_t2; tid++) {
            ec_t2_slot_t *ts = &ec->t2_slots[tid];
            q4_exp_slot_t *ds = &slots[ec->t1_total + tid];
            memset(ds, 0, sizeof(*ds));
            ds->dsp_vaddr  = ts->dsp_addr;
            ds->region_id  = ts->region_id;
            ds->byte_size  = ts->stride_bytes;
            uint32_t rw = atomic_load_explicit(&ec->t2_ready[tid], memory_order_acquire);
            if (ts->expert_key != EC_INVALID_KEY && ts->dsp_addr != 0ULL && rw != 2u) {
                uint16_t l = (uint16_t)(ts->expert_key / ec->experts_per_layer);
                uint16_t e = (uint16_t)(ts->expert_key % ec->experts_per_layer);
                ds->packed_key = q4_pack_expert_key(l, e);
                if (rw == 1u) {
                    if (ts->seg == EC_SEG_PINNED) { ds->state = Q4_SLOT_PINNED; ready_pinned++; }
                    else                          { ds->state = Q4_SLOT_READY; }
                } else {
                    ds->state = Q4_SLOT_LOADING;
                }
            } else {
                ds->packed_key = 0xFFFFFFFFu;
                ds->state = Q4_SLOT_EMPTY;
            }
        }
    }
    if (hdr && slots) {
        /* #417: When 100% of num_experts_total are pinned & resident in T1+T2 dma40, set
         * n_pinned_slots = max_slots so dsp/moe_fused.c activates all_slots_pinned (0 flushes)! */
        if (ec->all_experts_pinned &&
            ready_pinned >= ec->num_experts_total &&
            sh_tot >= ec->num_experts_total) {
            hdr->n_pinned_slots = sh_tot;
        } else {
            hdr->n_pinned_slots = ready_pinned;
        }
    }
    ec_arm64_dsb_osh();
    pthread_mutex_unlock(&ec->mu);
}

void q4_ecache_set_tier2_mode(q4_expert_cache_t *ec, q4_tier2_mode_t mode) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    ec->t2_mode = mode;
    pthread_mutex_unlock(&ec->mu);
}

void q4_ecache_set_tier2_max_threads(q4_expert_cache_t *ec, uint32_t max_threads) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    q4_tier2_engine_t *t2 = ec->t2_eng;
    pthread_mutex_unlock(&ec->mu);
    if (t2) {
        q4_tier2_set_active_threads(t2, max_threads);
    }
}

void q4_ecache_set_dmabuf_sync(q4_expert_cache_t *ec, bool enable) {
    if (!ec) return;
    ec->dmabuf_sync = enable;
}

void q4_ecache_set_prefill_cold_admit(q4_expert_cache_t *ec, bool enable) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    ec->prefill_cold_admit = enable;
    pthread_mutex_unlock(&ec->mu);
}

static void ec_advance_pass_locked(q4_expert_cache_t *ec);

void q4_ecache_advance_pass(q4_expert_cache_t *ec) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    ec_advance_pass_locked(ec);
    pthread_mutex_unlock(&ec->mu);
}

double q4_ecache_get_decay_weight(const q4_expert_cache_t *ec) {
    if (!ec) return 0.0;
    q4_expert_cache_t *m = (q4_expert_cache_t *)ec;
    pthread_mutex_lock(&m->mu);
    double w = ec->cur_freq_weight;
    pthread_mutex_unlock(&m->mu);
    return w;
}

int q4_ecache_bind_offload(q4_expert_cache_t *ec,
                           const q4_expert_desc_t *expert_dir,
                           uint32_t expert_inter_dim,
                           const float *cpu_x_moe_host,
                           float *cpu_y_out_host,
                           int32_t io_dmabuf_fd) {
    if (!ec || !expert_dir || !cpu_x_moe_host || !cpu_y_out_host) return -1;
    if (expert_inter_dim == 0u) expert_inter_dim = Q4_EXPERT_INTER;
    pthread_mutex_lock(&ec->mu);
    ec->expert_dir       = expert_dir;
    ec->expert_inter_dim = expert_inter_dim;
    ec->cpu_x_moe_host   = cpu_x_moe_host;
    ec->cpu_y_out_host   = cpu_y_out_host;
    ec->io_dmabuf_fd     = io_dmabuf_fd;
    if (!ec->t2_eng) {
        ec->t2_eng = q4_tier2_create(expert_inter_dim, 6u); /* Locked #62/#64: 6T cores [2..7] */
    }
    int ok = ec->t2_eng ? 0 : -1;
    pthread_mutex_unlock(&ec->mu);
    return ok;
}

int q4_ecache_bind_gpu_offload(q4_expert_cache_t *ec,
                               const q4_rpc_chunk_desc_t *t2_chunks,
                               uint32_t num_t2_chunks,
                               uint32_t gpu_share_pct,
                               bool verbose) {
    if (!ec || !t2_chunks || num_t2_chunks == 0u) return -1;
    if (gpu_share_pct > 100u) gpu_share_pct = 100u;
    uint32_t inter = ec->expert_inter_dim ? ec->expert_inter_dim : Q4_EXPERT_INTER;
    q4_tier2_gpu_t *gpu = q4_tier2_gpu_create(inter, verbose);
    if (!gpu) {
        atomic_fetch_add_explicit(&ec->stat_t2_gpu_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }
    uint32_t bound = q4_tier2_gpu_register_chunks(gpu, t2_chunks, num_t2_chunks, verbose);
    if (bound == 0u) {
        q4_tier2_gpu_destroy(gpu);
        atomic_fetch_add_explicit(&ec->stat_t2_gpu_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }
    pthread_mutex_lock(&ec->mu);
    if (ec->t2_gpu) q4_tier2_gpu_destroy(ec->t2_gpu);
    ec->t2_gpu        = gpu;
    ec->gpu_share_pct = gpu_share_pct;
    atomic_store_explicit(&ec->t2_gpu_iocoherent, q4_tier2_gpu_is_iocoherent(gpu), memory_order_release);
    pthread_mutex_unlock(&ec->mu);
    return 0;
}

int q4_ecache_bind_prefill_gpu(q4_expert_cache_t *ec,
                               const q4_expert_desc_t *expert_dir,
                               uint32_t expert_inter_dim,
                               const float *cpu_x_moe_host,
                               float *cpu_y_out_host,
                               int32_t io_dmabuf_fd,
                               const q4_rpc_chunk_desc_t *t2_chunks,
                               uint32_t num_t2_chunks,
                               uint32_t prefill_gpu_share_pct,
                               bool verbose) {
    if (!ec || !expert_dir || !cpu_x_moe_host || !cpu_y_out_host ||
        !t2_chunks || num_t2_chunks == 0u) {
        return -1;
    }
    if (expert_inter_dim == 0u) expert_inter_dim = Q4_EXPERT_INTER;
    if (prefill_gpu_share_pct > 80u) prefill_gpu_share_pct = 80u;
    q4_tier2_gpu_t *gpu = q4_tier2_gpu_create(expert_inter_dim, verbose);
    if (!gpu) {
        atomic_fetch_add_explicit(&ec->stat_t2_gpu_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }
    uint32_t bound = q4_tier2_gpu_register_chunks(gpu, t2_chunks, num_t2_chunks, verbose);
    if (bound == 0u) {
        q4_tier2_gpu_destroy(gpu);
        atomic_fetch_add_explicit(&ec->stat_t2_gpu_fallbacks, 1ULL, memory_order_relaxed);
        return -1;
    }
    pthread_mutex_lock(&ec->mu);
    ec->expert_dir       = expert_dir;
    ec->expert_inter_dim = expert_inter_dim;
    ec->cpu_x_moe_host   = cpu_x_moe_host;
    ec->cpu_y_out_host   = cpu_y_out_host;
    ec->io_dmabuf_fd     = io_dmabuf_fd;
    if (ec->t2_gpu) q4_tier2_gpu_destroy(ec->t2_gpu);
    ec->t2_gpu           = gpu;
    ec->gpu_share_pct    = prefill_gpu_share_pct;
    atomic_store_explicit(&ec->t2_gpu_iocoherent, q4_tier2_gpu_is_iocoherent(gpu), memory_order_release);
    pthread_mutex_unlock(&ec->mu);
    return 0;
}

void q4_ecache_set_gpu_idle(q4_expert_cache_t *ec) {
    if (!ec || !ec->t2_gpu) return;
    q4_tier2_gpu_set_idle(ec->t2_gpu);
}

void q4_ecache_destroy(q4_expert_cache_t *ec) {
    if (!ec) return;
    if (ec->t2_gpu) { q4_tier2_gpu_destroy(ec->t2_gpu); ec->t2_gpu = NULL; }
    if (ec->t2_eng) { q4_tier2_destroy(ec->t2_eng); ec->t2_eng = NULL; }
    if (ec->queue) {
        pthread_mutex_lock(&ec->q_mu);
        ec->stop = true;
        pthread_cond_broadcast(&ec->q_cv);
        pthread_mutex_unlock(&ec->q_mu);
        for (int t = 0; t < ec->num_threads; t++) {
            if (ec->threads[t]) pthread_join(ec->threads[t], NULL);
        }
        pthread_mutex_destroy(&ec->mu);
        pthread_mutex_destroy(&ec->q_mu);
        pthread_cond_destroy(&ec->q_cv);
        pthread_mutex_destroy(&ec->done_mu);
        pthread_cond_destroy(&ec->done_cv);
        free(ec->queue);
        free(ec->pf_queue);
    }
    free(ec->deferred_slots);
    free(ec->pending_sh_pub);
    free(ec->bg_flush_slots);
    if (ec->owns_ready_words) free((void *)ec->ready_words);
    free((void *)ec->t2_ready);
    free(ec->t1_slots);
    free(ec->t2_slots);
    free(ec->locs);
    free(ec->key_to_t1);
    free(ec->key_to_t2);
    free(ec->key_freq);
    free(ec->key_freq_w);
    free(ec->key_class);
    if (ec->fd >= 0) close(ec->fd);
    free(ec);
}

/* #281: O(1) multiplicative decayed-frequency advance (half-life H=8 passes: 2^(1/8) per pass) */
static void ec_advance_pass_locked(q4_expert_cache_t *ec) {
    static const double k_growth_h8 = 1.09050773266525765921; /* 2^(1/8) */
    ec->cur_freq_weight *= k_growth_h8;
    if (ec->cur_freq_weight > 1e30) {
        const double inv = 1e-30;
        ec->cur_freq_weight *= inv;
        for (uint32_t i = 0; i < ec->t1_total; i++) ec->t1_slots[i].decay_score *= inv;
        for (uint32_t i = 0; i < ec->t2_total; i++) ec->t2_slots[i].decay_score *= inv;
        for (uint32_t k = 0; k < ec->num_experts_total; k++) ec->key_freq_w[k] *= inv;
    }
}

static void ec_note_layer_locked(q4_expert_cache_t *ec, uint32_t layer_id) {
    if (ec->last_layer_id != UINT32_MAX && layer_id < ec->last_layer_id) {
        ec_advance_pass_locked(ec);
    }
    ec->last_layer_id = layer_id;
}

static uint32_t pick_t2_victim(q4_expert_cache_t *ec, uint32_t req_cls) {
    if (!ec->t2_slots || ec->t2_total == 0) return EC_INVALID_SLOT;
    for (uint32_t ci = req_cls; ci < ec->num_classes; ci++) {
        ec_class_t *cl = &ec->t2_cls[ci];
        if (cl->free_list.count > 0) return t2l_pop_front(ec->t2_slots, &cl->free_list);
        uint32_t best = EC_INVALID_SLOT, best_freq = UINT32_MAX;
        double best_score = 0.0;
        int scanned = 0;
        for (uint32_t cur = cl->prob.tail; cur != EC_INVALID_SLOT && scanned < 16; cur = ec->t2_slots[cur].prev) {
            if (!t2_slot_busy_dsp(ec, cur)) {
                double sc = ec->t2_slots[cur].decay_score;
                uint32_t fr = ec->t2_slots[cur].freq;
                if (best == EC_INVALID_SLOT || sc < best_score || (sc == best_score && fr < best_freq)) {
                    best = cur; best_score = sc; best_freq = fr;
                }
                scanned++;
            }
        }
        if (best != EC_INVALID_SLOT) { t2l_remove(ec->t2_slots, &cl->prob, best); return best; }
        for (uint32_t cur = cl->prob.tail; cur != EC_INVALID_SLOT; cur = ec->t2_slots[cur].prev) {
            if (!t2_slot_busy_dsp(ec, cur)) { t2l_remove(ec->t2_slots, &cl->prob, cur); return cur; }
        }
        scanned = 0;
        for (uint32_t cur = cl->prot.tail; cur != EC_INVALID_SLOT && scanned < 16; cur = ec->t2_slots[cur].prev) {
            if (!t2_slot_busy_dsp(ec, cur)) {
                double sc = ec->t2_slots[cur].decay_score;
                uint32_t fr = ec->t2_slots[cur].freq;
                if (best == EC_INVALID_SLOT || sc < best_score || (sc == best_score && fr < best_freq)) {
                    best = cur; best_score = sc; best_freq = fr;
                }
                scanned++;
            }
        }
        if (best != EC_INVALID_SLOT) { t2l_remove(ec->t2_slots, &cl->prot, best); return best; }
        for (uint32_t cur = cl->prot.tail; cur != EC_INVALID_SLOT; cur = ec->t2_slots[cur].prev) {
            if (!t2_slot_busy_dsp(ec, cur)) { t2l_remove(ec->t2_slots, &cl->prot, cur); return cur; }
        }
    }
    return EC_INVALID_SLOT;
}

/* Demote an evicted Tier-1 expert cleanly into exclusive Tier-2 host RAM.
 * #850: When defer_sh_pub is true (inside active serve_mailbox), NEVER write sh_slots[]
 * (avoids 64B Hexagon L2 cacheline clobbering vs concurrent DSP moe_flush_unpins!);
 * sh_lookup[ev_t2_key] is cleared immediately (read-only on DSP), and tid is queued in
 * pending_sh_pub[] for quiescent publication once DSP completes the command. */
static void demote_t1_to_t2(q4_expert_cache_t *ec, const ec_slot_t *ev, bool defer_sh_pub) {
    if (!ec->t2_slots || ec->t2_total == 0) return;
    uint32_t old_key = ev->expert_key;
    if (old_key == EC_INVALID_KEY || ec->key_to_t2[old_key] != EC_INVALID_SLOT) return;
    /* #281: do not let transient prefill cold-admission slots evict warm/hot decode Tier-2 entries */
    if (ec->prefill_cold_admit && ev->cold_admit &&
        ec->t2_cls[ec->key_class[old_key]].free_list.count == 0u) return;
    /* Only demote if Tier-1 payload is actually ready (not mid-load or error) */
    if (ev->slot_id >= ec->t1_total ||
        atomic_load_explicit(&ec->ready_words[ev->slot_id], memory_order_acquire) != 1u) return;

    uint32_t sz = ec->locs[old_key].aligned_size;
    uint32_t tid = pick_t2_victim(ec, ec->key_class[old_key]);
    if (tid == EC_INVALID_SLOT) return;
    ec_t2_slot_t *ts = &ec->t2_slots[tid];
    if (ts->stride_bytes < sz) {
        t2l_push_back(ec->t2_slots, &ec->t2_cls[ts->size_class].free_list, tid);
        return;
    }
    if (ts->expert_key != EC_INVALID_KEY) {
        uint32_t ev_t2_key = ts->expert_key;
        if (ec->key_to_t1[ev_t2_key] == EC_INVALID_SLOT) {
            sync_shared_lookup(ec, ev_t2_key, Q4_SLOT_INVALID);
        }
        if (!defer_sh_pub) {
            sync_shared_t2_slot(ec, tid, 0xFFFFFFFFu, Q4_SLOT_EVICTING, ts->stride_bytes, false);
        }
        ec_arm64_dsb_osh();
        ec->key_to_t2[ev_t2_key] = EC_INVALID_SLOT;
    } else {
        ec->t2_used++;
    }
    uint16_t nl = (uint16_t)(old_key / ec->experts_per_layer);
    uint16_t ne = (uint16_t)(old_key % ec->experts_per_layer);
    uint32_t pk = q4_pack_expert_key(nl, ne);
    if (!defer_sh_pub) {
        sync_shared_t2_slot(ec, tid, pk, Q4_SLOT_LOADING, sz, true);
    }
    atomic_store_explicit(&ec->t2_ready[tid], 0u, memory_order_relaxed);
    ec_copy_nt(ts->host_ptr, ev->host_ptr, sz);
    ec_arm64_dsb_osh();
    if (ec_need_dmabuf_sync(ec) && ts->dmabuf_fd >= 0) ec_dmabuf_flush_write_counted(ec, ts->dmabuf_fd);
    ts->expert_key        = old_key;
    ts->freq              = ev->freq;
    ts->decay_score       = ev->decay_score;
    ts->prefetched        = 0;
    ts->cold_admit        = ev->cold_admit;
    ts->needs_dmabuf_sync = 0;
    ts->seg               = EC_SEG_PROB;
    atomic_store_explicit(&ec->t2_ready[tid], 1u, memory_order_release);
    t2l_push_front(ec->t2_slots, &ec->t2_cls[ts->size_class].prob, tid);
    ec->key_to_t2[old_key] = tid;
    if (defer_sh_pub) {
        ec_queue_sh_pub_locked(ec, 1u, tid);
    } else if (ec->t2_mode == Q4_T2_DMA40 && ts->dsp_addr != 0ULL && ec->t1_total + tid < ec->sh_max_slots) {
        sync_shared_t2_slot(ec, tid, pk, Q4_SLOT_READY, sz, false);
        ec_arm64_dsb_osh();
        sync_shared_lookup(ec, old_key, ec->t1_total + tid);
        ec_arm64_dsb_osh();
    }
    ec->stat_t2_demotions++;
    atomic_fetch_add_explicit(&ec->stat_t2_copy_bytes, sz, memory_order_relaxed);
}

static uint32_t pick_t1_victim_in_class(q4_expert_cache_t *ec, uint32_t ci) {
    ec_class_t *cl = &ec->t1_cls[ci];
    if (cl->free_list.count > 0) return t1l_pop_front(ec->t1_slots, &cl->free_list);

    uint32_t best = EC_INVALID_SLOT, best_freq = UINT32_MAX;
    double best_score = 0.0;
    int scanned = 0;
    for (uint32_t cur = cl->prob.tail; cur != EC_INVALID_SLOT && scanned < 16; cur = ec->t1_slots[cur].prev) {
        if (!t1_slot_busy_dsp(ec, cur) && ec->t1_slots[cur].seg == EC_SEG_PROB) {
            double sc = ec->t1_slots[cur].decay_score;
            uint32_t fr = ec->t1_slots[cur].freq;
            if (best == EC_INVALID_SLOT || sc < best_score || (sc == best_score && fr < best_freq)) {
                best = cur; best_score = sc; best_freq = fr;
            }
            scanned++;
        }
    }
    if (best != EC_INVALID_SLOT) { t1l_remove(ec->t1_slots, &cl->prob, best); return best; }

    for (uint32_t cur = cl->prob.tail; cur != EC_INVALID_SLOT; cur = ec->t1_slots[cur].prev) {
        if (!t1_slot_busy_dsp(ec, cur)) { t1l_remove(ec->t1_slots, &cl->prob, cur); return cur; }
    }

    scanned = 0;
    for (uint32_t cur = cl->prot.tail; cur != EC_INVALID_SLOT && scanned < 16; cur = ec->t1_slots[cur].prev) {
        if (!t1_slot_busy_dsp(ec, cur) && ec->t1_slots[cur].seg == EC_SEG_PROT) {
            double sc = ec->t1_slots[cur].decay_score;
            uint32_t fr = ec->t1_slots[cur].freq;
            if (best == EC_INVALID_SLOT || sc < best_score || (sc == best_score && fr < best_freq)) {
                best = cur; best_score = sc; best_freq = fr;
            }
            scanned++;
        }
    }
    if (best != EC_INVALID_SLOT) { t1l_remove(ec->t1_slots, &cl->prot, best); return best; }

    for (uint32_t cur = cl->prot.tail; cur != EC_INVALID_SLOT; cur = ec->t1_slots[cur].prev) {
        if (!t1_slot_busy_dsp(ec, cur)) { t1l_remove(ec->t1_slots, &cl->prot, cur); return cur; }
    }
    return EC_INVALID_SLOT;
}

static uint32_t alloc_t1_slot(q4_expert_cache_t *ec, uint32_t key) {
    for (uint32_t ci = ec->key_class[key]; ci < ec->num_classes; ci++) {
        uint32_t sid = pick_t1_victim_in_class(ec, ci);
        if (sid != EC_INVALID_SLOT) return sid;
    }
    return EC_INVALID_SLOT;
}

static void maybe_decay_freq(q4_expert_cache_t *ec) {
    if ((++ec->decay_counter & 0x7FFFu) == 0) {
        for (uint32_t i = 0; i < ec->t1_total; i++) ec->t1_slots[i].freq >>= 1;
        for (uint32_t i = 0; i < ec->t2_total; i++) ec->t2_slots[i].freq >>= 1;
    }
}

/* Populate a Tier-1 slot for `key` (promoting from Tier-2 if warm, else queuing UFS).
 * Caller holds ec->mu.
 * #850: NEVER publish sh_lookup[key] before pread/copy + dmabuf_flush_write completes;
 * when defer_sh_pub is true (serve_mailbox), NEVER write sh_slots[] mid-wave either! */
static int stage_into_t1_locked(q4_expert_cache_t *ec, uint32_t layer, uint16_t eid,
                                uint32_t key, ec_io_task_t *out_task, uint32_t *out_sid,
                                bool pin_in_flight, bool cold_prefill, bool defer_sh_pub) {
    (void)layer; (void)eid;
    uint32_t sid = alloc_t1_slot(ec, key);
    if (sid == EC_INVALID_SLOT) return -1;

    ec_slot_t *s = &ec->t1_slots[sid];
    if (s->expert_key != EC_INVALID_KEY) {
        uint32_t old_k = s->expert_key;
        sync_shared_lookup(ec, old_k, Q4_SLOT_INVALID);
        if (!defer_sh_pub) {
            sync_shared_slot(ec, sid, 0xFFFFFFFFu, Q4_SLOT_EVICTING, s->stride_bytes, false);
        }
        ec_arm64_dsb_osh();
        ec->key_to_t1[old_k] = EC_INVALID_SLOT;
        /* Demote old expert to Tier-2 host RAM BEFORE overwriting! */
        demote_t1_to_t2(ec, s, defer_sh_pub);
        ec->stat_evictions++;
    } else {
        ec->t1_used++;
    }

    s->expert_key        = key;
    s->in_flight         = pin_in_flight ? 1u : 0u;
    s->needs_dmabuf_sync = 0u;
    s->seg               = EC_SEG_PROB;
    if (cold_prefill && ec->key_freq_w[key] == 0.0) {
        s->freq        = 0u;
        s->decay_score = 0.0;
        s->cold_admit  = 1u;
        t1l_push_back(ec->t1_slots, &ec->t1_cls[s->size_class].prob, sid);
        ec->stat_prefill_cold_admits++;
    } else {
        s->freq        = (ec->key_freq[key] > 1) ? 2u : 1u;
        s->decay_score = ec->key_freq_w[key];
        s->cold_admit  = 0u;
        t1l_push_front(ec->t1_slots, &ec->t1_cls[s->size_class].prob, sid);
    }
    ec->key_to_t1[key] = sid;
    atomic_store_explicit(&ec->ready_words[sid], 0u, memory_order_relaxed);
    if (defer_sh_pub) {
        ec_queue_sh_pub_locked(ec, 0u, sid);
    }

    memset(out_task, 0, sizeof(*out_task));
    out_task->slot_id    = sid;
    out_task->read_bytes = ec->locs[key].aligned_size;
    out_task->dst_ptr    = s->host_ptr;
    out_task->dmabuf_fd  = s->dmabuf_fd;
    out_task->dsp_vaddr  = s->dsp_addr;
    out_task->t2_src_id  = EC_INVALID_SLOT;

    uint32_t t2id = ec->key_to_t2[key];
    if (t2id != EC_INVALID_SLOT &&
        !t2_slot_busy_dsp(ec, t2id) &&
        atomic_load_explicit(&ec->t2_ready[t2id], memory_order_acquire) == 1u) {
        /* TIER-2 HIT! Promote via fast host memcpy (0 UFS read!) */
        ec_t2_slot_t *ts = &ec->t2_slots[t2id];
        if (ts->prefetched) {
            ts->prefetched = 0;
            atomic_fetch_add_explicit(&ec->stat_prefetch_hits, 1u, memory_order_relaxed);
        }
        sync_shared_lookup(ec, key, Q4_SLOT_INVALID);
        if (defer_sh_pub) {
            ec_queue_sh_pub_locked(ec, 1u, t2id);
        } else {
            sync_shared_t2_slot(ec, t2id, 0xFFFFFFFFu, Q4_SLOT_EMPTY, ts->stride_bytes, false);
        }
        ec_arm64_dsb_osh();
        ec_class_t *tcl = &ec->t2_cls[ts->size_class];
        if (ts->seg == EC_SEG_PROB) t2l_remove(ec->t2_slots, &tcl->prob, t2id);
        else if (ts->seg == EC_SEG_PROT) t2l_remove(ec->t2_slots, &tcl->prot, t2id);
        ts->seg        = EC_SEG_NONE;
        ts->expert_key = EC_INVALID_KEY;
        ts->in_flight++;
        ec->key_to_t2[key] = EC_INVALID_SLOT;
        if (ec->t2_used > 0) ec->t2_used--;

        out_task->kind      = EC_TASK_T2_TO_T1;
        out_task->t2_src_id = t2id;
        out_task->src_ptr   = ts->host_ptr;
        ec->stat_t2_hits++;
        ec->stat_turn_t2_hits++;
    } else {
        /* TRUE TIER-3 UFS MISS */
        out_task->kind        = EC_TASK_UFS_TO_T1;
        out_task->file_offset = ec->locs[key].file_offset;
        ec->stat_misses++;
        ec->stat_turn_misses++;
    }
    *out_sid = sid;
    return 0;
}

/* #843/#850/#944: Stage a cold UFS miss DIRECTLY into a 40-bit extended VA Tier-2 dma40 slot
 * (0 Tier-1 eviction, 0 synchronous 1T demote_t1_to_t2 copy, ZERO premature sh_slots/sh_lookup
 * mutation!). When allow_evict is true (demand mailbox misses in steady-state decode/prefill),
 * evicts the coldest non-busy ext40 SLRU victim directly from T2 instead of thrashing T1+1T copy!
 * Caller holds ec->mu. Returns 0 on success, -1 if no eligible dma40 T2 slot exists. */
static int stage_into_t2_dma40_locked(q4_expert_cache_t *ec, uint32_t layer, uint16_t eid,
                                      uint32_t key, ec_io_task_t *out_task, uint32_t *out_tid,
                                      bool pin_in_flight, bool cold_prefill,
                                      bool is_prefetch, bool defer_sync, bool allow_evict) {
    (void)layer; (void)eid;
    if (ec->t2_mode != Q4_T2_DMA40 || !ec->t2_slots || ec->t2_total == 0u) return -1;
    if (ec->key_to_t2[key] != EC_INVALID_SLOT) return -1;
    const uint32_t ci = ec->key_class[key];
    const uint32_t need_sz = ec->locs[key].aligned_size;
    uint32_t tid = EC_INVALID_SLOT;
    /* 1. Prefer an unused ext40 slot on free_list */
    for (uint32_t c = ci; c < ec->num_classes; c++) {
        ec_class_t *tcl = &ec->t2_cls[c];
        if (tcl->free_list.count == 0u) continue;
        for (uint32_t cur = tcl->free_list.head; cur != EC_INVALID_SLOT; cur = ec->t2_slots[cur].next) {
            if (q4_va_is_ext40(ec->t2_slots[cur].dsp_addr) &&
                ec->t2_slots[cur].stride_bytes >= need_sz) {
                t2l_remove(ec->t2_slots, &tcl->free_list, cur);
                tid = cur;
                break;
            }
        }
        if (tid != EC_INVALID_SLOT) break;
    }
    /* 2. #944 (#939 §0): On steady-state demand misses (T1 & T2 full), evict directly from
     *    T2 SLRU (prob.tail -> prot.tail, skipping busy/pinned/in_flight/ref_count>0 slots)
     *    to eliminate synchronous 1T demote_t1_to_t2 memcpy + slab sync under ec->mu! */
    if (tid == EC_INVALID_SLOT && allow_evict) {
        for (uint32_t c = ci; c < ec->num_classes; c++) {
            ec_class_t *tcl = &ec->t2_cls[c];
            uint32_t best = EC_INVALID_SLOT, best_freq = UINT32_MAX;
            double best_score = 0.0;
            int scanned = 0;
            for (uint32_t cur = tcl->prob.tail; cur != EC_INVALID_SLOT && scanned < 16; cur = ec->t2_slots[cur].prev) {
                if (!t2_slot_busy_dsp(ec, cur) &&
                    q4_va_is_ext40(ec->t2_slots[cur].dsp_addr) &&
                    ec->t2_slots[cur].stride_bytes >= need_sz) {
                    double sc = ec->t2_slots[cur].decay_score;
                    uint32_t fr = ec->t2_slots[cur].freq;
                    if (best == EC_INVALID_SLOT || sc < best_score || (sc == best_score && fr < best_freq)) {
                        best = cur; best_score = sc; best_freq = fr;
                    }
                    scanned++;
                }
            }
            if (best != EC_INVALID_SLOT) {
                t2l_remove(ec->t2_slots, &tcl->prob, best);
                tid = best;
                break;
            }
            scanned = 0;
            for (uint32_t cur = tcl->prot.tail; cur != EC_INVALID_SLOT && scanned < 16; cur = ec->t2_slots[cur].prev) {
                if (!t2_slot_busy_dsp(ec, cur) &&
                    q4_va_is_ext40(ec->t2_slots[cur].dsp_addr) &&
                    ec->t2_slots[cur].stride_bytes >= need_sz) {
                    double sc = ec->t2_slots[cur].decay_score;
                    uint32_t fr = ec->t2_slots[cur].freq;
                    if (best == EC_INVALID_SLOT || sc < best_score || (sc == best_score && fr < best_freq)) {
                        best = cur; best_score = sc; best_freq = fr;
                    }
                    scanned++;
                }
            }
            if (best != EC_INVALID_SLOT) {
                t2l_remove(ec->t2_slots, &tcl->prot, best);
                tid = best;
                break;
            }
        }
    }
    if (tid == EC_INVALID_SLOT) return -1;

    ec_t2_slot_t *ts = &ec->t2_slots[tid];
    const bool was_free = (ts->expert_key == EC_INVALID_KEY);
    if (!was_free) {
        /* Zero-race NG-ISA-10 eviction: invalidate DSP read-only sh_lookup[ev_t2_key] immediately,
         * NEVER write sh_slots[] mid-wave (published cleanly via ec_queue_sh_pub_locked at quiescence)! */
        uint32_t ev_t2_key = ts->expert_key;
        if (ec->key_to_t1[ev_t2_key] == EC_INVALID_SLOT) {
            sync_shared_lookup(ec, ev_t2_key, Q4_SLOT_INVALID);
        }
        ec_arm64_dsb_osh();
        ec->key_to_t2[ev_t2_key] = EC_INVALID_SLOT;
        ec->stat_evictions++;
    } else {
        ec->t2_used++;
    }

    const bool need_ioctl = defer_sync && ec_need_dmabuf_sync(ec) && (ts->dmabuf_fd >= 0);
    ts->expert_key        = key;
    ts->in_flight         = pin_in_flight ? 1u : 0u;
    ts->prefetched        = is_prefetch ? 1u : 0u;
    ts->needs_dmabuf_sync = need_ioctl ? 1u : (is_prefetch ? 2u : 0u);
    ts->seg               = EC_SEG_PROB;
    if (cold_prefill && ec->key_freq_w[key] == 0.0) {
        ts->freq        = 0u;
        ts->decay_score = 0.0;
        ts->cold_admit  = 1u;
        t2l_push_back(ec->t2_slots, &ec->t2_cls[ts->size_class].prob, tid);
        if (!is_prefetch) ec->stat_prefill_cold_admits++;
    } else {
        ts->freq        = (ec->key_freq[key] > 1) ? 2u : 1u;
        ts->decay_score = ec->key_freq_w[key];
        ts->cold_admit  = 0u;
        t2l_push_front(ec->t2_slots, &ec->t2_cls[ts->size_class].prob, tid);
    }
    ec->key_to_t2[key] = tid;
    atomic_store_explicit(&ec->t2_ready[tid], 0u, memory_order_relaxed);
    if (!is_prefetch) {
        ec_queue_sh_pub_locked(ec, 1u, tid);
    }

    memset(out_task, 0, sizeof(*out_task));
    out_task->kind              = EC_TASK_UFS_TO_T2;
    out_task->is_prefetch       = is_prefetch ? 1u : 0u;
    out_task->defer_dmabuf_sync = (is_prefetch || defer_sync) ? 1u : 0u;
    out_task->slot_id           = tid;
    out_task->t2_src_id         = EC_INVALID_SLOT;
    out_task->file_offset       = ec->locs[key].file_offset;
    out_task->read_bytes        = ec->locs[key].aligned_size;
    out_task->dst_ptr           = ts->host_ptr;
    out_task->dmabuf_fd         = ts->dmabuf_fd;
    out_task->dsp_vaddr         = ts->dsp_addr;
    if (!is_prefetch) {
        ec->stat_misses++;
        ec->stat_turn_misses++;
    }
    atomic_fetch_add_explicit(&ec->stat_t2_direct_stages, 1ULL, memory_order_relaxed);
    *out_tid = tid;
    return 0;
}

/* #951: Unified T1 + T2 Zero-Demote Direct Eviction on dma40!
 * On Q4_T2_DMA40, both T1 (32-bit VA) and T2 (40-bit ext VA) are directly uDMA-readable
 * by Hexagon v81 at the same speed. When both T1 and T2 free lists are empty on steady-state
 * decode (!cold_prefill), compare SLRU coldness (seg_rank, decay_score, freq) between the
 * coldest non-busy T1 victim and coldest non-busy T2 ext40 victim and evict whichever is
 * colder IN-PLACE with ZERO demote_t1_to_t2() memcpy and ZERO mid-wave sh_slots[] writes
 * (NG-ISA-10). Exact ties break proportionally to tier capacity so neither tier freezes! */
static int stage_into_dma40_unified_locked(q4_expert_cache_t *ec, uint32_t layer, uint16_t eid,
                                           uint32_t key, ec_io_task_t *out_task,
                                           bool *out_is_t2, uint32_t *out_slot,
                                           bool pin_in_flight) {
    if (ec->t2_mode != Q4_T2_DMA40 || !ec->t2_slots || ec->t2_total == 0u) return -1;
    if (ec->key_to_t1[key] != EC_INVALID_SLOT || ec->key_to_t2[key] != EC_INVALID_SLOT) return -1;

    /* 1. Fill any unused ext40 T2 free slot first (0 eviction, 0 demotion). */
    uint32_t free_tid = EC_INVALID_SLOT;
    if (stage_into_t2_dma40_locked(ec, layer, eid, key, out_task, &free_tid,
                                   pin_in_flight, false, false, false, false) == 0) {
        *out_is_t2 = true;
        *out_slot  = free_tid;
        return 0;
    }

    const uint32_t ci      = ec->key_class[key];
    const uint32_t need_sz = ec->locs[key].aligned_size;

    /* 2. Peek coldest non-busy T1 victim (without removing yet). */
    uint32_t t1_cand = EC_INVALID_SLOT;
    uint32_t t1_rank = 2u, t1_freq = UINT32_MAX;
    double   t1_score = 0.0;
    for (uint32_t c = ci; c < ec->num_classes && t1_cand == EC_INVALID_SLOT; c++) {
        ec_class_t *cl = &ec->t1_cls[c];
        int scanned = 0;
        for (uint32_t cur = cl->prob.tail; cur != EC_INVALID_SLOT && scanned < 16; cur = ec->t1_slots[cur].prev) {
            const ec_slot_t *s = &ec->t1_slots[cur];
            if (!t1_slot_busy_dsp(ec, cur) && s->seg == EC_SEG_PROB && s->stride_bytes >= need_sz) {
                double sc = s->decay_score;
                uint32_t fr = s->freq;
                if (t1_cand == EC_INVALID_SLOT || sc < t1_score || (sc == t1_score && fr < t1_freq)) {
                    t1_cand = cur; t1_rank = 0u; t1_score = sc; t1_freq = fr;
                }
                scanned++;
            }
        }
        if (t1_cand != EC_INVALID_SLOT) break;
        for (uint32_t cur = cl->prob.tail; cur != EC_INVALID_SLOT; cur = ec->t1_slots[cur].prev) {
            const ec_slot_t *s = &ec->t1_slots[cur];
            if (!t1_slot_busy_dsp(ec, cur) && s->stride_bytes >= need_sz) {
                t1_cand = cur; t1_rank = 0u; t1_score = s->decay_score; t1_freq = s->freq;
                break;
            }
        }
        if (t1_cand != EC_INVALID_SLOT) break;
        scanned = 0;
        for (uint32_t cur = cl->prot.tail; cur != EC_INVALID_SLOT && scanned < 16; cur = ec->t1_slots[cur].prev) {
            const ec_slot_t *s = &ec->t1_slots[cur];
            if (!t1_slot_busy_dsp(ec, cur) && s->seg == EC_SEG_PROT && s->stride_bytes >= need_sz) {
                double sc = s->decay_score;
                uint32_t fr = s->freq;
                if (t1_cand == EC_INVALID_SLOT || sc < t1_score || (sc == t1_score && fr < t1_freq)) {
                    t1_cand = cur; t1_rank = 1u; t1_score = sc; t1_freq = fr;
                }
                scanned++;
            }
        }
        if (t1_cand != EC_INVALID_SLOT) break;
        for (uint32_t cur = cl->prot.tail; cur != EC_INVALID_SLOT; cur = ec->t1_slots[cur].prev) {
            const ec_slot_t *s = &ec->t1_slots[cur];
            if (!t1_slot_busy_dsp(ec, cur) && s->stride_bytes >= need_sz) {
                t1_cand = cur; t1_rank = 1u; t1_score = s->decay_score; t1_freq = s->freq;
                break;
            }
        }
    }

    /* 3. Peek coldest non-busy T2 ext40 victim (without removing yet). */
    uint32_t t2_cand = EC_INVALID_SLOT;
    uint32_t t2_rank = 2u, t2_freq = UINT32_MAX;
    double   t2_score = 0.0;
    for (uint32_t c = ci; c < ec->num_classes && t2_cand == EC_INVALID_SLOT; c++) {
        ec_class_t *tcl = &ec->t2_cls[c];
        int scanned = 0;
        for (uint32_t cur = tcl->prob.tail; cur != EC_INVALID_SLOT && scanned < 16; cur = ec->t2_slots[cur].prev) {
            const ec_t2_slot_t *ts = &ec->t2_slots[cur];
            if (!t2_slot_busy_dsp(ec, cur) && q4_va_is_ext40(ts->dsp_addr) && ts->stride_bytes >= need_sz) {
                double sc = ts->decay_score;
                uint32_t fr = ts->freq;
                if (t2_cand == EC_INVALID_SLOT || sc < t2_score || (sc == t2_score && fr < t2_freq)) {
                    t2_cand = cur; t2_rank = 0u; t2_score = sc; t2_freq = fr;
                }
                scanned++;
            }
        }
        if (t2_cand != EC_INVALID_SLOT) break;
        for (uint32_t cur = tcl->prob.tail; cur != EC_INVALID_SLOT; cur = ec->t2_slots[cur].prev) {
            const ec_t2_slot_t *ts = &ec->t2_slots[cur];
            if (!t2_slot_busy_dsp(ec, cur) && q4_va_is_ext40(ts->dsp_addr) && ts->stride_bytes >= need_sz) {
                t2_cand = cur; t2_rank = 0u; t2_score = ts->decay_score; t2_freq = ts->freq;
                break;
            }
        }
        if (t2_cand != EC_INVALID_SLOT) break;
        scanned = 0;
        for (uint32_t cur = tcl->prot.tail; cur != EC_INVALID_SLOT && scanned < 16; cur = ec->t2_slots[cur].prev) {
            const ec_t2_slot_t *ts = &ec->t2_slots[cur];
            if (!t2_slot_busy_dsp(ec, cur) && q4_va_is_ext40(ts->dsp_addr) && ts->stride_bytes >= need_sz) {
                double sc = ts->decay_score;
                uint32_t fr = ts->freq;
                if (t2_cand == EC_INVALID_SLOT || sc < t2_score || (sc == t2_score && fr < t2_freq)) {
                    t2_cand = cur; t2_rank = 1u; t2_score = sc; t2_freq = fr;
                }
                scanned++;
            }
        }
        if (t2_cand != EC_INVALID_SLOT) break;
        for (uint32_t cur = tcl->prot.tail; cur != EC_INVALID_SLOT; cur = ec->t2_slots[cur].prev) {
            const ec_t2_slot_t *ts = &ec->t2_slots[cur];
            if (!t2_slot_busy_dsp(ec, cur) && q4_va_is_ext40(ts->dsp_addr) && ts->stride_bytes >= need_sz) {
                t2_cand = cur; t2_rank = 1u; t2_score = ts->decay_score; t2_freq = ts->freq;
                break;
            }
        }
    }

    if (t1_cand == EC_INVALID_SLOT && t2_cand == EC_INVALID_SLOT) return -1;

    /* 4. Choose strictly colder victim across T1+T2; break exact ties proportionally to tier size. */
    bool choose_t1 = false;
    if (t1_cand != EC_INVALID_SLOT && t2_cand == EC_INVALID_SLOT) {
        choose_t1 = true;
    } else if (t1_cand != EC_INVALID_SLOT && t2_cand != EC_INVALID_SLOT) {
        if (t1_rank != t2_rank) {
            choose_t1 = (t1_rank < t2_rank);
        } else if (t1_score != t2_score) {
            choose_t1 = (t1_score < t2_score);
        } else if (t1_freq != t2_freq) {
            choose_t1 = (t1_freq < t2_freq);
        } else {
            const uint32_t denom = ec->t1_total + ec->t2_total;
            choose_t1 = (denom > 0u) && ((ec->dma40_evict_rr++ % denom) < ec->t1_total);
        }
    }

    if (choose_t1) {
        ec_slot_t *s = &ec->t1_slots[t1_cand];
        ec_class_t *cl = &ec->t1_cls[s->size_class];
        if (s->seg == EC_SEG_PROB)      t1l_remove(ec->t1_slots, &cl->prob, t1_cand);
        else if (s->seg == EC_SEG_PROT) t1l_remove(ec->t1_slots, &cl->prot, t1_cand);
        if (s->expert_key != EC_INVALID_KEY) {
            uint32_t old_k = s->expert_key;
            uint32_t t2_dup = ec->key_to_t2[old_k];
            if (t2_dup != EC_INVALID_SLOT &&
                ec->t2_slots[t2_dup].dsp_addr != 0ULL &&
                ec->t2_slots[t2_dup].needs_dmabuf_sync == 0u &&
                atomic_load_explicit(&ec->t2_ready[t2_dup], memory_order_acquire) == 1u &&
                ec->t1_total + t2_dup < ec->sh_max_slots) {
                sync_shared_lookup(ec, old_k, ec->t1_total + t2_dup);
            } else {
                sync_shared_lookup(ec, old_k, Q4_SLOT_INVALID);
            }
            ec_arm64_dsb_osh();
            ec->key_to_t1[old_k] = EC_INVALID_SLOT;
            /* Zero-demote dma40 eviction: drop colder T1 victim in-place (0 demote_t1_to_t2!) */
            ec->stat_evictions++;
        } else {
            ec->t1_used++;
        }
        s->expert_key        = key;
        s->in_flight         = pin_in_flight ? 1u : 0u;
        s->prefetched        = 0u;
        s->needs_dmabuf_sync = 0u;
        s->seg               = EC_SEG_PROB;
        s->freq              = (ec->key_freq[key] > 1) ? 2u : 1u;
        s->decay_score       = ec->key_freq_w[key];
        s->cold_admit        = 0u;
        t1l_push_front(ec->t1_slots, &cl->prob, t1_cand);
        ec->key_to_t1[key]   = t1_cand;
        atomic_store_explicit(&ec->ready_words[t1_cand], 0u, memory_order_relaxed);
        ec_queue_sh_pub_locked(ec, 0u, t1_cand);

        memset(out_task, 0, sizeof(*out_task));
        out_task->kind        = EC_TASK_UFS_TO_T1;
        out_task->slot_id     = t1_cand;
        out_task->t2_src_id   = EC_INVALID_SLOT;
        out_task->file_offset = ec->locs[key].file_offset;
        out_task->read_bytes  = need_sz;
        out_task->dst_ptr     = s->host_ptr;
        out_task->dmabuf_fd   = s->dmabuf_fd;
        out_task->dsp_vaddr   = s->dsp_addr;
        ec->stat_misses++;
        ec->stat_turn_misses++;
        *out_is_t2 = false;
        *out_slot  = t1_cand;
        return 0;
    }

    /* Evict colder T2 ext40 victim in-place (0 demotion, NG-ISA-10 quiescent sh_slots pub). */
    ec_t2_slot_t *ts = &ec->t2_slots[t2_cand];
    ec_class_t *tcl = &ec->t2_cls[ts->size_class];
    if (ts->seg == EC_SEG_PROB)      t2l_remove(ec->t2_slots, &tcl->prob, t2_cand);
    else if (ts->seg == EC_SEG_PROT) t2l_remove(ec->t2_slots, &tcl->prot, t2_cand);
    if (ts->expert_key != EC_INVALID_KEY) {
        uint32_t ev_t2_key = ts->expert_key;
        if (ec->key_to_t1[ev_t2_key] == EC_INVALID_SLOT) {
            sync_shared_lookup(ec, ev_t2_key, Q4_SLOT_INVALID);
        }
        ec_arm64_dsb_osh();
        ec->key_to_t2[ev_t2_key] = EC_INVALID_SLOT;
        ec->stat_evictions++;
    } else {
        ec->t2_used++;
    }
    ts->expert_key        = key;
    ts->in_flight         = pin_in_flight ? 1u : 0u;
    ts->prefetched        = 0u;
    ts->needs_dmabuf_sync = 0u;
    ts->seg               = EC_SEG_PROB;
    ts->freq              = (ec->key_freq[key] > 1) ? 2u : 1u;
    ts->decay_score       = ec->key_freq_w[key];
    ts->cold_admit        = 0u;
    t2l_push_front(ec->t2_slots, &tcl->prob, t2_cand);
    ec->key_to_t2[key]    = t2_cand;
    atomic_store_explicit(&ec->t2_ready[t2_cand], 0u, memory_order_relaxed);
    ec_queue_sh_pub_locked(ec, 1u, t2_cand);

    memset(out_task, 0, sizeof(*out_task));
    out_task->kind              = EC_TASK_UFS_TO_T2;
    out_task->is_prefetch       = 0u;
    out_task->defer_dmabuf_sync = 0u;
    out_task->slot_id           = t2_cand;
    out_task->t2_src_id         = EC_INVALID_SLOT;
    out_task->file_offset       = ec->locs[key].file_offset;
    out_task->read_bytes        = need_sz;
    out_task->dst_ptr           = ts->host_ptr;
    out_task->dmabuf_fd         = ts->dmabuf_fd;
    out_task->dsp_vaddr         = ts->dsp_addr;
    ec->stat_misses++;
    ec->stat_turn_misses++;
    atomic_fetch_add_explicit(&ec->stat_t2_direct_stages, 1ULL, memory_order_relaxed);
    *out_is_t2 = true;
    *out_slot  = t2_cand;
    return 0;
}

/* #963/#965: Promote a STG_READY D0.5 staging slot into #956 Unified T1+T2 SLRU with 0 UFS reads!
 * - When a T2 ext40 slot with stride >= d05_stg_stride is chosen: TRUE O(1) backing pointer swap
 *   (0 B copy, 0 UFS, 0 extra DMA_BUF_IOCTL_SYNC, NG-ISA-10 quiescent sh_slots[] publish!).
 * - When T1 or smaller-stride T2 is chosen: fast ec_copy_nt (0 UFS, keeps staging stride >= max t4!).
 * Caller holds ec->mu and has claimed stg[g] (state == EC_STG_CANCELLED). */
static int promote_d05_stg_locked(q4_expert_cache_t *ec, uint32_t g,
                                  uint32_t lid, uint16_t eid, uint32_t key,
                                  uint64_t *out_dsp_va, bool *out_need_sync,
                                  int32_t *out_sync_fd, bool *out_is_t2,
                                  uint32_t *out_slot) {
    *out_dsp_va    = 0ULL;
    *out_need_sync = false;
    *out_sync_fd   = -1;
    *out_is_t2     = false;
    *out_slot      = EC_INVALID_SLOT;
    if (g >= ec->d05_stg_count) return -1;
    ec_d05_stg_slot_t *stg = &ec->d05_stg[g];
    if (stg->expert_key != key) return -1;

    ec_io_task_t dummy_t;
    bool u_is_t2 = false;
    uint32_t u_slot = EC_INVALID_SLOT;
    int s_rc = -1;

    if (ec->t2_mode == Q4_T2_DMA40 && ec->t2_slots && ec->t2_total > 0u &&
        ec->t1_cls[ec->key_class[key]].free_list.count == 0u) {
        s_rc = stage_into_dma40_unified_locked(ec, lid, eid, key, &dummy_t,
                                               &u_is_t2, &u_slot, true);
    } else {
        uint32_t sid = EC_INVALID_SLOT;
        s_rc = stage_into_t1_locked(ec, lid, eid, key, &dummy_t, &sid, true, false, true);
        if (s_rc == 0) {
            u_is_t2 = false;
            u_slot  = sid;
        }
    }
    if (s_rc != 0) return -1;

    /* Undo miss counter added by staging helper: this was a 0-UFS-wait D0.5 prefetch hit! */
    if (ec->stat_misses > 0ULL) ec->stat_misses--;
    if (ec->stat_turn_misses > 0ULL) ec->stat_turn_misses--;
    atomic_fetch_add_explicit(&ec->stat_prefetch_hits, 1ULL, memory_order_relaxed);

    if (u_is_t2) {
        ec_t2_slot_t *ts = &ec->t2_slots[u_slot];
        if (q4_va_is_ext40(ts->dsp_addr) && q4_va_is_ext40(stg->dsp_addr) &&
            ts->dmabuf_fd == stg->dmabuf_fd &&
            ts->stride_bytes == stg->stride_bytes) {
            /* #965/#1038 + P0-1: TRUE O(1) BACKING POINTER SWAP within the same DMA-BUF FD
             * (prevents cross-chunk FD aliasing across independently unmapped growth chunks!). */
            uint32_t tmp_rgn = ts->region_id;
            int32_t  tmp_fd  = ts->dmabuf_fd;
            uint32_t tmp_st  = ts->stride_bytes;
            uint8_t *tmp_hp  = ts->host_ptr;
            uint64_t tmp_va  = ts->dsp_addr;

            ts->region_id    = stg->region_id;
            ts->dmabuf_fd    = stg->dmabuf_fd;
            ts->stride_bytes = stg->stride_bytes;
            ts->host_ptr     = stg->host_ptr;
            ts->dsp_addr     = stg->dsp_addr;

            stg->region_id    = tmp_rgn;
            stg->dmabuf_fd    = tmp_fd;
            stg->stride_bytes = tmp_st;
            stg->host_ptr     = tmp_hp;
            stg->dsp_addr     = tmp_va;

            if (!stg->synced_ok && ec_need_dmabuf_sync(ec) && ts->dmabuf_fd >= 0) {
                ts->needs_dmabuf_sync = 1u;
                *out_need_sync = true;
                *out_sync_fd   = ts->dmabuf_fd;
            } else {
                ts->needs_dmabuf_sync = 0u;
            }
            atomic_fetch_add_explicit(&ec->stat_d05_o1_swaps, 1ULL, memory_order_relaxed);
        } else {
            ec_copy_nt(ts->host_ptr, stg->host_ptr, stg->read_bytes);
            ec_arm64_dsb_osh();
            if (ec_need_dmabuf_sync(ec) && ts->dmabuf_fd >= 0) {
                ts->needs_dmabuf_sync = 1u;
                *out_need_sync = true;
                *out_sync_fd   = ts->dmabuf_fd;
            } else {
                ts->needs_dmabuf_sync = 0u;
            }
            atomic_fetch_add_explicit(&ec->stat_d05_copy_promotes, 1ULL, memory_order_relaxed);
        }
        atomic_store_explicit(&ec->t2_ready[u_slot], 1u, memory_order_release);
        if (ec->n_t2_dma40_pins < Q4_MAX_MISSES_PER_LAYER) {
            ec->t2_dma40_pins[ec->n_t2_dma40_pins++] = u_slot;
        } else if (ts->in_flight > 0u) {
            ts->in_flight--;
        }
        ec->stat_t2_hits++;
        ec->stat_turn_t2_hits++;
        atomic_fetch_add_explicit(&ec->stat_t2_dma40_hits, 1ULL, memory_order_relaxed);
        *out_dsp_va = ts->dsp_addr;
        *out_is_t2  = true;
        *out_slot   = u_slot;
    } else {
        ec_slot_t *s = &ec->t1_slots[u_slot];
        ec_copy_nt(s->host_ptr, stg->host_ptr, stg->read_bytes);
        ec_arm64_dsb_osh();
        if (ec_need_dmabuf_sync(ec) && s->dmabuf_fd >= 0) {
            s->needs_dmabuf_sync = 1u;
            *out_need_sync = true;
            *out_sync_fd   = s->dmabuf_fd;
        } else {
            s->needs_dmabuf_sync = 0u;
        }
        atomic_store_explicit(&ec->ready_words[u_slot], 1u, memory_order_release);
        if (ec->n_t1_wave_pins < Q4_MAX_MISSES_PER_LAYER) {
            ec->t1_wave_pins[ec->n_t1_wave_pins++] = u_slot;
        } else if (s->in_flight > 0u) {
            s->in_flight--;
        }
        ec->stat_t1_hits++;
        ec->stat_turn_t1_hits++;
        atomic_fetch_add_explicit(&ec->stat_d05_copy_promotes, 1ULL, memory_order_relaxed);
        *out_dsp_va = s->dsp_addr;
        *out_is_t2  = false;
        *out_slot   = u_slot;
    }
    return 0;
}

static void release_wave_pins_locked(q4_expert_cache_t *ec, bool dsp_quiescent) {
    for (uint32_t p = 0u; p < ec->n_t1_wave_pins; p++) {
        uint32_t sid = ec->t1_wave_pins[p];
        if (!ec->t1_slots || sid >= ec->t1_total) continue;
        ec_slot_t *s = &ec->t1_slots[sid];
        if (s->in_flight > 0u) s->in_flight--;
        if (s->in_flight == 0u && s->expert_key != EC_INVALID_KEY &&
            ec->ready_words &&
            atomic_load_explicit(&ec->ready_words[sid], memory_order_acquire) == 2u) {
            /* Reclaim failed T1 wave slot cleanly */
            if (ec->key_to_t1[s->expert_key] == sid) ec->key_to_t1[s->expert_key] = EC_INVALID_SLOT;
            ec_class_t *cl = &ec->t1_cls[s->size_class];
            if (s->seg == EC_SEG_PROB) t1l_remove(ec->t1_slots, &cl->prob, sid);
            else if (s->seg == EC_SEG_PROT) t1l_remove(ec->t1_slots, &cl->prot, sid);
            s->seg = EC_SEG_NONE;
            s->expert_key = EC_INVALID_KEY;
            s->prefetched = 0u;
            s->cold_admit = 0u;
            s->needs_dmabuf_sync = 0u;
            if (ec->t1_used > 0u) ec->t1_used--;
            t1l_push_back(ec->t1_slots, &cl->free_list, sid);
            atomic_store_explicit(&ec->ready_words[sid], 0u, memory_order_relaxed);
            ec_queue_sh_pub_locked(ec, 0u, sid);
        }
    }
    ec->n_t1_wave_pins = 0u;

    for (uint32_t p = 0u; p < ec->n_t2_dma40_pins; p++) {
        uint32_t tid = ec->t2_dma40_pins[p];
        if (!ec->t2_slots || tid >= ec->t2_total) continue;
        ec_t2_slot_t *ts = &ec->t2_slots[tid];
        if (ts->in_flight > 0u) ts->in_flight--;
        if (ts->in_flight == 0u && ts->expert_key != EC_INVALID_KEY &&
            ec->t2_ready &&
            atomic_load_explicit(&ec->t2_ready[tid], memory_order_acquire) == 2u) {
            /* Reclaim failed T2 dma40 wave slot cleanly */
            if (ec->key_to_t2[ts->expert_key] == tid) ec->key_to_t2[ts->expert_key] = EC_INVALID_SLOT;
            ec_class_t *tcl = &ec->t2_cls[ts->size_class];
            if (ts->seg == EC_SEG_PROB) t2l_remove(ec->t2_slots, &tcl->prob, tid);
            else if (ts->seg == EC_SEG_PROT) t2l_remove(ec->t2_slots, &tcl->prot, tid);
            ts->seg = EC_SEG_NONE;
            ts->expert_key = EC_INVALID_KEY;
            ts->prefetched = 0u;
            ts->cold_admit = 0u;
            ts->needs_dmabuf_sync = 0u;
            if (ec->t2_used > 0u) ec->t2_used--;
            t2l_push_back(ec->t2_slots, &tcl->free_list, tid);
            atomic_store_explicit(&ec->t2_ready[tid], 0u, memory_order_relaxed);
            ec_queue_sh_pub_locked(ec, 1u, tid);
        }
    }
    ec->n_t2_dma40_pins = 0u;

    if (dsp_quiescent) {
        ec_publish_pending_sh_locked(ec);
    }
}

void q4_ecache_release_dma40_pins(q4_expert_cache_t *ec) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    release_wave_pins_locked(ec, true);
    pthread_mutex_unlock(&ec->mu);
}

static int cmp_t2_job_eid_asc(const void *a, const void *b) {
    const q4_tier2_job_t *ja = (const q4_tier2_job_t *)a;
    const q4_tier2_job_t *jb = (const q4_tier2_job_t *)b;
    if (ja->expert_id < jb->expert_id) return -1;
    if (ja->expert_id > jb->expert_id) return  1;
    return (ja->mb_entry_idx < jb->mb_entry_idx) ? -1 : (ja->mb_entry_idx > jb->mb_entry_idx ? 1 : 0);
}

uint32_t q4_ecache_compute_flush_thresh(uint32_t n_tasks,
                                        int num_threads,
                                        bool need_sync,
                                        bool no_batch_flush) {
    if (!need_sync || no_batch_flush || n_tasks < 2u || num_threads < 2) {
        return 1u;
    }
    if (n_tasks >= 8u) {
        return (num_threads >= 8) ? 8u : (uint32_t)num_threads;
    }
    if (n_tasks >= 4u) {
        return (num_threads >= 4) ? 4u : (uint32_t)num_threads;
    }
    /* #944 (#939 §0): Decode K=1..8 micro-batches (2..3 misses) coalesce into 1 slab sync! */
    return n_tasks;
}

/* Serve canonical include/q4_ipc.h incremental miss mailbox */
int q4_ecache_serve_mailbox(q4_expert_cache_t *ec, q4_miss_mailbox_t *mb) {
    if (!ec || !mb) return -1;
    uint64_t req_seq = __atomic_load_n(&mb->dsp_req_seq, __ATOMIC_ACQUIRE);
    uint64_t ack_seq = __atomic_load_n(&mb->host_ack_seq, __ATOMIC_RELAXED);
    if (req_seq == ack_seq) return 0;

    uint32_t n = mb->n_misses;
    if (n > Q4_MAX_MISSES_PER_LAYER) n = Q4_MAX_MISSES_PER_LAYER;

    for (uint32_t w = 0; w < Q4_MISS_BITMAP_WORDS; w++) {
        __atomic_store_n(&mb->host_ready_bitmap[w], 0ULL, __ATOMIC_RELAXED);
        __atomic_store_n(&mb->host_offload_bitmap[w], 0ULL, __ATOMIC_RELAXED);
    }
    __atomic_store_n(&mb->host_err_count, 0u, __ATOMIC_RELAXED);
    mb->host_last_errno = 0;

    if (n == 0) {
        mb->host_io_bytes = 0;
        mb->host_io_ns    = 0;
        ec_arm64_dsb_osh();
        __atomic_store_n(&mb->host_ack_seq, req_seq, __ATOMIC_RELEASE);
        ec_arm64_dsb_osh();
        return 0;
    }

    ec_mb_batch_t batch;
    memset(&batch, 0, sizeof(batch));
    batch.mb            = mb;
    batch.req_seq       = req_seq;
    batch.start_ns      = q4_now_ns();
    batch.total_entries = n;
    batch.flush_thresh  = 1u;
    atomic_init(&batch.no_batch_flush, false);
    pthread_mutex_init(&batch.flush_mu, NULL);
    pthread_mutex_init(&batch.pub_mu, NULL);
    atomic_init(&batch.completed, 0u);
    atomic_init(&batch.err_count, 0u);
    atomic_init(&batch.last_errno, 0);
    atomic_init(&batch.io_bytes, 0ULL);

    ec_io_task_t tasks[Q4_MAX_MISSES_PER_LAYER];
    uint32_t n_tasks = 0;
    uint32_t total_enqueued = 0;
    uint32_t immediate_done = 0;
    uint64_t imm_ready_or[Q4_MISS_BITMAP_WORDS] = { 0ULL, 0ULL, 0ULL, 0ULL };
    typedef struct ec_strag_hit {
        uint8_t  is_t2;
        uint32_t slot_id;
        uint32_t mb_entry_idx;
        int32_t  dmabuf_fd;
        uint64_t dsp_vaddr;
    } ec_strag_hit_t;
    ec_strag_hit_t strag_hits[Q4_MAX_MISSES_PER_LAYER];
    uint32_t n_strag_hits = 0u;
    typedef struct ec_pf_wait {
        uint8_t  is_t2;
        uint32_t slot_id;
        uint32_t mb_entry_idx;
        uint32_t key;
    } ec_pf_wait_t;
    ec_pf_wait_t pf_waits[Q4_MAX_MISSES_PER_LAYER];
    uint32_t n_pf_waits = 0u;
    typedef struct ec_stg_wait {
        uint32_t stg_id;
        uint32_t stg_gen;
        uint32_t mb_entry_idx;
        uint16_t lid;
        uint16_t eid;
        uint32_t key;
    } ec_stg_wait_t;
    ec_stg_wait_t stg_waits[Q4_D05_STAGING_SLOTS];
    uint32_t n_stg_waits = 0u;
    q4_tier2_job_t off_jobs[Q4_MAX_MISSES_PER_LAYER];
    uint32_t n_off = 0;
    uint64_t off_bytes = 0;

    /* Path 3 (#62/#64), Trio (#196), & Wave-10 V5 Prefill GPU (Q4_MB_FLAG_PREFILL_GPU):
     * - Legacy HYBRID_CPU/TRIO: batch_k <= 32, req_flags bit 1 (Q4_MB_FLAG_CPU_SME).
     * - Wave-10 V5 Prefill GPU: batch_k <= Q4_MAX_BATCH_K (64), req_flags bit 1 + bit 4
     *   (Q4_MB_FLAG_PREFILL_GPU), routes 100% of peeled Tier-2 FITQ32 entries to Adreno GPU! */
    const bool allow_prefill_gpu = ((mb->req_flags & Q4_MB_FLAG_PREFILL_GPU) != 0u) &&
                                   ((mb->req_flags & Q4_MB_FLAG_CPU_SME) != 0u) &&
                                   (ec->t2_gpu != NULL) &&
                                   (ec->expert_dir != NULL) &&
                                   (ec->cpu_x_moe_host != NULL) &&
                                   (ec->cpu_y_out_host != NULL) &&
                                   (mb->batch_k >= 1u && mb->batch_k <= Q4_MAX_BATCH_K);
    if (ec->t2_gpu && mb->batch_k < 16u) {
        q4_tier2_gpu_set_idle(ec->t2_gpu);
    }
    const bool allow_offload = (!allow_prefill_gpu) &&
                               (ec->t2_mode == Q4_T2_HYBRID_CPU || ec->t2_mode == Q4_T2_TRIO) &&
                               (ec->t2_eng != NULL) &&
                               (ec->expert_dir != NULL) &&
                               (ec->cpu_x_moe_host != NULL) &&
                               (ec->cpu_y_out_host != NULL) &&
                               ((mb->req_flags & Q4_MB_FLAG_CPU_SME) != 0u) &&
                               (mb->batch_k >= 1u && mb->batch_k <= 32u);

    pthread_mutex_lock(&ec->mu);
    const bool cold_prefill = ec->prefill_cold_admit && (mb->batch_k >= 32u);
    ec_note_layer_locked(ec, mb->layer_id);
    /* DSP only advances dsp_req_seq after draining all uDMA reads of the prior wave.
     * Keep dsp_quiescent=false so sh_slots[] is NEVER mutated while DSP may run hits! */
    release_wave_pins_locked(ec, false);
    /* Record informational DSP Tier-1 hits */
    ec->stat_t1_hits      += mb->n_hits;
    ec->stat_turn_t1_hits += mb->n_hits;
    ec->stat_lookups      += mb->n_hits;
    ec->stat_turn_lookups += mb->n_hits;
    if (mb->batch_k <= Q4_D05_MAX_K) {
        (void)q4_d05_hot_gate_observe(&ec->d05_hot_gate, n);
    }

    /* #963/#965/#938 §4: <5 ns has_ahead==0 fast path!
     * When D0.5 staging has active slots, cancel/expire False Positives BEFORE matching TPs
     * (0 B UFS on PENDING->CANCELLED, 0 SLRU evictions on expired READY/READING!). */
    const bool has_d05_stg = (ec->d05_stg_count > 0u) &&
                             (atomic_load_explicit(&ec->d05_active_slots, memory_order_acquire) > 0u);
    if (has_d05_stg) {
        uint64_t mb_want_mask[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
        for (uint32_t i = 0u; i < n; i++) {
            if (mb->entries[i].layer_id == mb->layer_id && mb->entries[i].expert_id < 256u) {
                uint16_t e = mb->entries[i].expert_id;
                mb_want_mask[e >> 6] |= (1ULL << (e & 63u));
            }
        }
        for (uint32_t g = 0u; g < ec->d05_stg_count; g++) {
            ec_d05_stg_slot_t *stg = &ec->d05_stg[g];
            uint64_t sg  = atomic_load_explicit(&stg->state_gen, memory_order_acquire);
            uint32_t gen = ec_stg_gen(sg);
            uint32_t sst = ec_stg_state(sg);
            if (sst == EC_STG_FREE || stg->expert_key == EC_INVALID_KEY) continue;
            /* Preserve slots pre-issued for a future layer (> mb->layer_id) if any */
            if (stg->layer_id > mb->layer_id) continue;
            uint16_t seid = (uint16_t)(stg->expert_key % ec->experts_per_layer);
            const bool is_tp = (stg->layer_id == mb->layer_id) &&
                               (seid < 256u) &&
                               ((mb_want_mask[seid >> 6] & (1ULL << (seid & 63u))) != 0ULL);
            if (is_tp) continue;
            /* False Positive (or stale prior layer): cancel/expire with 0 SLRU pollution! */
            if (sst == EC_STG_PENDING) {
                uint64_t exp = sg;
                if (atomic_compare_exchange_strong_explicit(
                        &stg->state_gen, &exp, ec_stg_pack(gen, EC_STG_CANCELLED),
                        memory_order_acq_rel, memory_order_acquire)) {
                    stg->expert_key = EC_INVALID_KEY;
                    stg->synced_ok  = 0u;
                    atomic_store_explicit(&stg->state_gen, ec_stg_pack(gen, EC_STG_FREE), memory_order_release);
                    atomic_fetch_sub_explicit(&ec->d05_active_slots, 1u, memory_order_acq_rel);
                    atomic_fetch_add_explicit(&ec->stat_d05_cancelled, 1ULL, memory_order_relaxed);
                    continue;
                }
                /* Worker raced PENDING -> READING; cannot finish until we release ec->mu! */
                sst = ec_stg_state(exp);
            }
            if (sst == EC_STG_READY) {
                /* Worker already released ec->mu and will never touch stg again. */
                stg->expert_key = EC_INVALID_KEY;
                stg->synced_ok  = 0u;
                atomic_store_explicit(&stg->state_gen, ec_stg_pack(gen, EC_STG_FREE), memory_order_release);
                atomic_fetch_sub_explicit(&ec->d05_active_slots, 1u, memory_order_acq_rel);
                atomic_fetch_add_explicit(&ec->stat_d05_expired, 1ULL, memory_order_relaxed);
            } else if (sst == EC_STG_READING) {
                if (atomic_exchange_explicit(&stg->expire_flag, 1u, memory_order_acq_rel) == 0u) {
                    atomic_fetch_add_explicit(&ec->stat_d05_expired, 1ULL, memory_order_relaxed);
                }
            }
        }
    }

    for (uint32_t i = 0; i < n; i++) {
        uint16_t lid = mb->entries[i].layer_id;
        uint16_t eid = mb->entries[i].expert_id;
        if (lid >= ec->num_layers || eid >= ec->experts_per_layer) {
            mb->entries[i].assigned_slot = Q4_SLOT_INVALID;
            atomic_fetch_add_explicit(&batch.err_count, 1u, memory_order_relaxed);
            __atomic_fetch_add(&mb->host_err_count, 1u, __ATOMIC_RELEASE);
            immediate_done++;
            continue;
        }
        uint32_t key = (uint32_t)lid * ec->experts_per_layer + (uint32_t)eid;
        ec->key_freq[key]++;
        if (!cold_prefill) ec->key_freq_w[key] += ec->cur_freq_weight;
        ec->stat_lookups++;
        ec->stat_turn_lookups++;
        maybe_decay_freq(ec);

        /* Record recent miss expert per layer for bounded cross-layer lookahead prefetch */
        if (lid < 64u) {
            bool seen = false;
            uint8_t rc = ec->recent_cnt[lid];
            for (uint8_t ri = 0; ri < rc; ri++) {
                if (ec->recent_exp[lid][ri] == eid) { seen = true; break; }
            }
            if (!seen) {
                if (rc < 8u) {
                    ec->recent_exp[lid][rc] = eid;
                    ec->recent_cnt[lid] = (uint8_t)(rc + 1u);
                } else {
                    memmove(&ec->recent_exp[lid][0], &ec->recent_exp[lid][1], 7u * sizeof(uint16_t));
                    ec->recent_exp[lid][7] = eid;
                }
            }
        }

        /* Race-safe check: already resident in Tier-1 (incl. speculative prefetch)?
         * #950/#953: Defer in-flight st==0u T1 prefetches to pf_waits[] so we NEVER block
         * head-of-line in pthread_cond_wait before publishing ready hits & enqueueing cold misses! */
        uint32_t existing = ec->key_to_t1[key];
        if (existing != EC_INVALID_SLOT &&
            atomic_load_explicit(&ec->ready_words[existing], memory_order_acquire) == 0u) {
            ec->t1_slots[existing].in_flight++;
            ec_pf_wait_t *pw = &pf_waits[n_pf_waits++];
            pw->is_t2        = 0u;
            pw->slot_id      = existing;
            pw->mb_entry_idx = i;
            pw->key          = key;
            continue;
        }
        if (existing != EC_INVALID_SLOT &&
            atomic_load_explicit(&ec->ready_words[existing], memory_order_acquire) == 1u) {
            ec_slot_t *es = &ec->t1_slots[existing];
            if (es->prefetched) {
                es->prefetched = 0;
                atomic_fetch_add_explicit(&ec->stat_prefetch_hits, 1u, memory_order_relaxed);
            }
            if (ec->n_t1_wave_pins < Q4_MAX_MISSES_PER_LAYER) {
                es->in_flight++;
                ec->t1_wave_pins[ec->n_t1_wave_pins++] = existing;
            }
            if (!cold_prefill) {
                es->freq++;
                es->decay_score = ec->key_freq_w[key];
                es->cold_admit  = 0u;
            }
            ec->stat_t1_hits++;
            ec->stat_turn_t1_hits++;
            if (es->needs_dmabuf_sync == 1u && ec_need_dmabuf_sync(ec) && es->dmabuf_fd >= 0) {
                /* #850: Defer straggler ioctl to ONE batched flush after loop (0 sh_slots writes!) */
                ec_strag_hit_t *sh = &strag_hits[n_strag_hits++];
                sh->is_t2        = 0u;
                sh->slot_id      = existing;
                sh->mb_entry_idx = i;
                sh->dmabuf_fd    = es->dmabuf_fd;
                sh->dsp_vaddr    = es->dsp_addr;
            } else {
                if (es->needs_dmabuf_sync != 0u) {
                    es->needs_dmabuf_sync = 0u;
                    ec_queue_sh_pub_locked(ec, 0u, existing);
                }
                mb->entries[i].slot_dsp_vaddr = es->dsp_addr;
                mb->entries[i].assigned_slot  = Q4_SLOT_INVALID;
                imm_ready_or[i >> 6]         |= (1ULL << (i & 63u));
            }
            immediate_done++;
            continue;
        }

        /* Race-safe check: in-flight UFS_TO_T2 prefetch (#204 / #950 / #953).
         * On direct dma40 (!allow_prefill_gpu && !allow_offload), defer st==0u to pf_waits[]
         * so ready hits publish and cold misses enqueue immediately with 0 head-of-line stall! */
        uint32_t t2id = ec->key_to_t2[key];
        if (!allow_prefill_gpu && !allow_offload &&
            ec->t2_mode == Q4_T2_DMA40 &&
            t2id != EC_INVALID_SLOT &&
            q4_va_is_ext40(ec->t2_slots[t2id].dsp_addr) &&
            atomic_load_explicit(&ec->t2_ready[t2id], memory_order_acquire) == 0u) {
            ec->t2_slots[t2id].in_flight++;
            ec_pf_wait_t *pw = &pf_waits[n_pf_waits++];
            pw->is_t2        = 1u;
            pw->slot_id      = t2id;
            pw->mb_entry_idx = i;
            pw->key          = key;
            continue;
        }
        while (t2id != EC_INVALID_SLOT &&
               atomic_load_explicit(&ec->t2_ready[t2id], memory_order_acquire) == 0u) {
            ec->t2_slots[t2id].in_flight++;
            pthread_mutex_unlock(&ec->mu);
            pthread_mutex_lock(&ec->done_mu);
            while (atomic_load_explicit(&ec->t2_ready[t2id], memory_order_acquire) == 0u) {
                pthread_cond_wait(&ec->done_cv, &ec->done_mu);
            }
            pthread_mutex_unlock(&ec->done_mu);
            pthread_mutex_lock(&ec->mu);
            ec_t2_slot_t *wts = &ec->t2_slots[t2id];
            if (wts->in_flight > 0) wts->in_flight--;
            if (wts->in_flight == 0 && wts->seg == EC_SEG_NONE && wts->expert_key == EC_INVALID_KEY) {
                t2l_push_front(ec->t2_slots, &ec->t2_cls[wts->size_class].free_list, t2id);
            }
            t2id = ec->key_to_t2[key];
        }

        /* Wave-10 V5: Peeled Tier-2 FITQ32 prefill experts -> 100% Adreno 840 GPU (nc = 0 CPU!)
         * Checked BEFORE Q4_T2_DMA40 pass-through so peeled dma40 experts execute on GPU || NPU! */
        if (allow_prefill_gpu && t2id != EC_INVALID_SLOT &&
            atomic_load_explicit(&ec->t2_ready[t2id], memory_order_acquire) == 1u &&
            q4_tier2_gpu_supports_expert(ec->t2_gpu, &ec->expert_dir[key],
                                         ec->t2_slots[t2id].host_ptr, ec->expert_inter_dim)) {
            ec_t2_slot_t *ts = &ec->t2_slots[t2id];
            if (ts->prefetched) {
                ts->prefetched = 0;
                atomic_fetch_add_explicit(&ec->stat_prefetch_hits, 1u, memory_order_relaxed);
            }
            ts->in_flight++;
            if (!cold_prefill) {
                ts->freq++;
                ts->decay_score = ec->key_freq_w[key];
            }
            ec->stat_t2_hits++;
            ec->stat_turn_t2_hits++;

            q4_tier2_job_t *oj = &off_jobs[n_off++];
            oj->desc          = &ec->expert_dir[key];
            oj->weights_ptr   = ts->host_ptr;
            oj->mb_entry_idx  = i;
            oj->token_mask_lo = mb->entries[i].token_mask_lo;
            oj->t2_slot_id    = t2id;
            oj->expert_id     = eid;
            off_bytes        += ec->expert_dir[key].total_bytes;
            continue;
        }

        /* Stage-4 (#129/#134): 40-bit extended CDSP VA direct uDMA (desc_type=10) hit!
         * Zero T2->T1 copy, zero CPU compute, zero T1 eviction; DALI skips cold promotions. */
        if (ec->t2_mode == Q4_T2_DMA40 && t2id != EC_INVALID_SLOT &&
            atomic_load_explicit(&ec->t2_ready[t2id], memory_order_acquire) == 1u &&
            q4_va_is_ext40(ec->t2_slots[t2id].dsp_addr)) {
            ec_t2_slot_t *ts = &ec->t2_slots[t2id];
            if (ts->prefetched) {
                ts->prefetched = 0;
                atomic_fetch_add_explicit(&ec->stat_prefetch_hits, 1u, memory_order_relaxed);
            }
            if (!cold_prefill) {
                ts->freq++;
                ts->decay_score = ec->key_freq_w[key];
                ec_class_t *tcl = &ec->t2_cls[ts->size_class];
                if (ts->seg == EC_SEG_PROB) {
                    t2l_remove(ec->t2_slots, &tcl->prob, t2id);
                    ts->seg = EC_SEG_PROT;
                    t2l_push_front(ec->t2_slots, &tcl->prot, t2id);
                    while (tcl->prot.count > tcl->prot_cap && tcl->prot.tail != EC_INVALID_SLOT) {
                        uint32_t dem = tcl->prot.tail;
                        t2l_remove(ec->t2_slots, &tcl->prot, dem);
                        ec->t2_slots[dem].seg = EC_SEG_PROB;
                        t2l_push_front(ec->t2_slots, &tcl->prob, dem);
                    }
                } else if (ts->seg == EC_SEG_PROT) {
                    t2l_remove(ec->t2_slots, &tcl->prot, t2id);
                    t2l_push_front(ec->t2_slots, &tcl->prot, t2id);
                }
            }
            /* Pin until next miss wave or end of command so eviction cannot touch live uDMA */
            if (ec->n_t2_dma40_pins < Q4_MAX_MISSES_PER_LAYER) {
                ts->in_flight++;
                ec->t2_dma40_pins[ec->n_t2_dma40_pins++] = t2id;
            }
            ec->stat_t2_hits++;
            ec->stat_turn_t2_hits++;
            atomic_fetch_add_explicit(&ec->stat_t2_dma40_hits, 1u, memory_order_relaxed);
            if (ts->freq < 7u) {
                atomic_fetch_add_explicit(&ec->stat_dali_skips, 1u, memory_order_relaxed);
            }
            if (ts->needs_dmabuf_sync == 1u && ec_need_dmabuf_sync(ec) && ts->dmabuf_fd >= 0) {
                ec_strag_hit_t *sh = &strag_hits[n_strag_hits++];
                sh->is_t2        = 1u;
                sh->slot_id      = t2id;
                sh->mb_entry_idx = i;
                sh->dmabuf_fd    = ts->dmabuf_fd;
                sh->dsp_vaddr    = ts->dsp_addr;
            } else {
                if (ts->needs_dmabuf_sync != 0u) {
                    ts->needs_dmabuf_sync = 0u;
                    ec_queue_sh_pub_locked(ec, 1u, t2id);
                }
                mb->entries[i].slot_dsp_vaddr = ts->dsp_addr;
                mb->entries[i].assigned_slot  = Q4_SLOT_INVALID;
                imm_ready_or[i >> 6]         |= (1ULL << (i & 63u));
            }
            immediate_done++;
            continue;
        }

        /* Path 3 (#62/#64): WARM TIER-2 HIT -> compute IN-PLACE on Oryon 6T [2..7]
         * NEON vdotq_s32 (1x DRAM read, 0 Tier-1 eviction, 0 Tier-2->Tier-1 copy!) */
        if (allow_offload && t2id != EC_INVALID_SLOT &&
            atomic_load_explicit(&ec->t2_ready[t2id], memory_order_acquire) == 1u &&
            q4_tier2_supports_expert(&ec->expert_dir[key], ec->expert_inter_dim)) {
            ec_t2_slot_t *ts = &ec->t2_slots[t2id];
            if (ts->freq < 7u) {
                atomic_fetch_add_explicit(&ec->stat_dali_skips, 1u, memory_order_relaxed);
            }
            if (ts->prefetched) {
                ts->prefetched = 0;
                atomic_fetch_add_explicit(&ec->stat_prefetch_hits, 1u, memory_order_relaxed);
            }
            ts->in_flight++;
            if (!cold_prefill) {
                ts->freq++;
                ts->decay_score = ec->key_freq_w[key];
                ec_class_t *tcl = &ec->t2_cls[ts->size_class];
                if (ts->seg == EC_SEG_PROB) {
                    t2l_remove(ec->t2_slots, &tcl->prob, t2id);
                    ts->seg = EC_SEG_PROT;
                    t2l_push_front(ec->t2_slots, &tcl->prot, t2id);
                    while (tcl->prot.count > tcl->prot_cap && tcl->prot.tail != EC_INVALID_SLOT) {
                        uint32_t dem = tcl->prot.tail;
                        t2l_remove(ec->t2_slots, &tcl->prot, dem);
                        ec->t2_slots[dem].seg = EC_SEG_PROB;
                        t2l_push_front(ec->t2_slots, &tcl->prob, dem);
                    }
                } else if (ts->seg == EC_SEG_PROT) {
                    t2l_remove(ec->t2_slots, &tcl->prot, t2id);
                    t2l_push_front(ec->t2_slots, &tcl->prot, t2id);
                }
            }
            ec->stat_t2_hits++;
            ec->stat_turn_t2_hits++;

            q4_tier2_job_t *oj = &off_jobs[n_off++];
            oj->desc          = &ec->expert_dir[key];
            oj->weights_ptr   = ts->host_ptr;
            oj->mb_entry_idx  = i;
            oj->token_mask_lo = mb->entries[i].token_mask_lo;
            oj->t2_slot_id    = t2id;
            oj->expert_id     = eid;
            off_bytes        += ec->expert_dir[key].total_bytes;
            continue;
        }

        /* #963/#965: Check D0.5 non-evicting dma40 staging ring BEFORE issuing cold UFS read!
         * - STG_READY:   O(1) backing swap into #956 unified T1+T2 SLRU (0 UFS, 0 memcpy!)
         * - STG_READING: append to non-blocking stg_waits[] (2 ms cap, progressive stream!)
         * - STG_PENDING: CAS(PENDING -> RECLAIMED) and promote to high-priority demand_q! */
        if (has_d05_stg && !cold_prefill) {
            bool stg_handled = false;
            for (uint32_t g = 0u; g < ec->d05_stg_count; g++) {
                ec_d05_stg_slot_t *stg = &ec->d05_stg[g];
                if (stg->expert_key != key) continue;
                uint64_t sg  = atomic_load_explicit(&stg->state_gen, memory_order_acquire);
                uint32_t gen = ec_stg_gen(sg);
                uint32_t sst = ec_stg_state(sg);
                if (sst == EC_STG_PENDING) {
                    uint64_t exp = sg;
                    if (atomic_compare_exchange_strong_explicit(
                            &stg->state_gen, &exp, ec_stg_pack(gen, EC_STG_RECLAIMED),
                            memory_order_acq_rel, memory_order_acquire)) {
                        stg->expert_key = EC_INVALID_KEY;
                        stg->synced_ok  = 0u;
                        atomic_store_explicit(&stg->state_gen, ec_stg_pack(gen, EC_STG_FREE), memory_order_release);
                        atomic_fetch_sub_explicit(&ec->d05_active_slots, 1u, memory_order_acq_rel);
                        atomic_fetch_add_explicit(&ec->stat_d05_reclaimed, 1ULL, memory_order_relaxed);
                        break; /* Fall through to normal high-priority demand_q staging (0 dup UFS!) */
                    }
                    sst = ec_stg_state(exp); /* Worker raced PENDING -> READING (blocked on ec->mu) */
                }
                if (sst == EC_STG_READY) {
                    uint64_t pdva = 0ULL;
                    bool pneed_sync = false;
                    int32_t psync_fd = -1;
                    bool pis_t2 = false;
                    uint32_t pslot = EC_INVALID_SLOT;
                    int prc = promote_d05_stg_locked(ec, g, lid, eid, key,
                                                     &pdva, &pneed_sync, &psync_fd,
                                                     &pis_t2, &pslot);
                    stg->expert_key = EC_INVALID_KEY;
                    stg->synced_ok  = 0u;
                    atomic_store_explicit(&stg->state_gen, ec_stg_pack(gen, EC_STG_FREE), memory_order_release);
                    atomic_fetch_sub_explicit(&ec->d05_active_slots, 1u, memory_order_acq_rel);
                    if (prc == 0 && pdva != 0ULL) {
                        atomic_fetch_add_explicit(&ec->stat_d05_hits_ready, 1ULL, memory_order_relaxed);
                        if (pneed_sync && psync_fd >= 0 && n_strag_hits < Q4_MAX_MISSES_PER_LAYER) {
                            ec_strag_hit_t *sh = &strag_hits[n_strag_hits++];
                            sh->is_t2        = pis_t2 ? 1u : 0u;
                            sh->slot_id      = pslot;
                            sh->mb_entry_idx = i;
                            sh->dmabuf_fd    = psync_fd;
                            sh->dsp_vaddr    = pdva;
                        } else {
                            mb->entries[i].slot_dsp_vaddr = pdva;
                            mb->entries[i].assigned_slot  = Q4_SLOT_INVALID;
                            imm_ready_or[i >> 6]         |= (1ULL << (i & 63u));
                        }
                        immediate_done++;
                        stg_handled = true;
                    }
                    break;
                }
                if (sst == EC_STG_READING && n_stg_waits < Q4_D05_STAGING_SLOTS) {
                    ec_stg_wait_t *sw = &stg_waits[n_stg_waits++];
                    sw->stg_id       = g;
                    sw->stg_gen      = gen;
                    sw->mb_entry_idx = i;
                    sw->lid          = lid;
                    sw->eid          = eid;
                    sw->key          = key;
                    stg_handled      = true;
                    break;
                }
            }
            if (stg_handled) continue;
        }

        ec_io_task_t t;
        uint32_t sid = EC_INVALID_SLOT;
        /* #843/#850/#944/#951: In dma40 mode, once Tier-1 free_list is empty:
         * - On steady-state decode (!cold_prefill), run Unified T1+T2 Zero-Demote SLRU eviction
         *   so BOTH T1 and T2 participate 100% in active SLRU with demotions==0!
         * - On cold prefill sweeps (cold_prefill==true), fill free T2 slots only so #843 scan
         *   resistance stays 100% intact once T1+T2 are full. */
        const bool use_unified_dma40 = (!cold_prefill) &&
                                       (ec->t2_mode == Q4_T2_DMA40) &&
                                       (ec->t2_slots != NULL) && (ec->t2_total > 0u) &&
                                       (ec->t1_cls[ec->key_class[key]].free_list.count == 0u);
        if (use_unified_dma40) {
            bool u_is_t2 = false;
            uint32_t u_slot = EC_INVALID_SLOT;
            if (stage_into_dma40_unified_locked(ec, lid, eid, key, &t,
                                                &u_is_t2, &u_slot, true) == 0) {
                if (u_is_t2) {
                    if (ec->n_t2_dma40_pins < Q4_MAX_MISSES_PER_LAYER) {
                        ec->t2_dma40_pins[ec->n_t2_dma40_pins++] = u_slot;
                    }
                } else {
                    if (ec->n_t1_wave_pins < Q4_MAX_MISSES_PER_LAYER) {
                        ec->t1_wave_pins[ec->n_t1_wave_pins++] = u_slot;
                    }
                }
                t.mb_batch     = &batch;
                t.mb_entry_idx = i;
                tasks[n_tasks++] = t;
                continue;
            }
        } else if (ec->t2_mode == Q4_T2_DMA40 &&
                   ec->t1_cls[ec->key_class[key]].free_list.count == 0u) {
            uint32_t new_tid = EC_INVALID_SLOT;
            if (stage_into_t2_dma40_locked(ec, lid, eid, key, &t, &new_tid,
                                           true, cold_prefill, false, false, false) == 0) {
                if (ec->n_t2_dma40_pins < Q4_MAX_MISSES_PER_LAYER) {
                    ec->t2_dma40_pins[ec->n_t2_dma40_pins++] = new_tid;
                }
                t.mb_batch     = &batch;
                t.mb_entry_idx = i;
                tasks[n_tasks++] = t;
                continue;
            }
        }
        bool staged_in_t2 = false;
        uint32_t retry_tid = EC_INVALID_SLOT;
        bool need_retry_loop = false;
        if (use_unified_dma40) {
            need_retry_loop = true;
        } else if (stage_into_t1_locked(ec, lid, eid, key, &t, &sid, true, cold_prefill, true) != 0) {
            /* #1239: Preserve #843 scan resistance while T1 has evictable slots, but if 100% of
             * T1 slots in [ci..top_ci] are busy/pinned during a large cold_prefill wave (e.g.
             * blk.40 MTP_CATCHUP), spill into evictable ext40 T2 slots instead of ENOSPC! */
            if (ec->t2_mode == Q4_T2_DMA40 && ec->t2_slots && ec->t2_total > 0u &&
                stage_into_t2_dma40_locked(ec, lid, eid, key, &t, &retry_tid,
                                           true, cold_prefill, false, false, true) == 0) {
                staged_in_t2 = true;
            } else {
                need_retry_loop = true;
            }
        }
        if (need_retry_loop) {
            /* If all dynamic slots are momentarily held by DSP hits, enqueue pending tasks
             * so DSP drains & drops hit ref_counts, then retry. */
            if (n_tasks > 0) {
                atomic_store_explicit(&batch.no_batch_flush, true, memory_order_release);
                if (n_tasks > 1) qsort(tasks, n_tasks, sizeof(ec_io_task_t), cmp_task_prio);
                (void)ec_enqueue_tasks(ec, tasks, n_tasks);
                total_enqueued += n_tasks;
                n_tasks = 0;
            }
            int staged_ok = -1;
            for (int retry = 0; retry < 2000; retry++) {
                if (use_unified_dma40) {
                    bool u_is_t2 = false;
                    uint32_t u_slot = EC_INVALID_SLOT;
                    if (stage_into_dma40_unified_locked(ec, lid, eid, key, &t,
                                                        &u_is_t2, &u_slot, true) == 0) {
                        staged_in_t2 = u_is_t2;
                        if (u_is_t2) retry_tid = u_slot;
                        else         sid       = u_slot;
                        staged_ok = 0;
                        break;
                    }
                } else {
                    if (ec->t2_mode == Q4_T2_DMA40 &&
                        ec->t1_cls[ec->key_class[key]].free_list.count == 0u &&
                        stage_into_t2_dma40_locked(ec, lid, eid, key, &t, &retry_tid,
                                                   true, cold_prefill, false, false, false) == 0) {
                        staged_in_t2 = true;
                        staged_ok = 0;
                        break;
                    }
                    if (stage_into_t1_locked(ec, lid, eid, key, &t, &sid, true, cold_prefill, true) == 0) {
                        staged_ok = 0;
                        break;
                    }
                    if (ec->t2_mode == Q4_T2_DMA40 && ec->t2_slots && ec->t2_total > 0u &&
                        stage_into_t2_dma40_locked(ec, lid, eid, key, &t, &retry_tid,
                                                   true, cold_prefill, false, false, true) == 0) {
                        staged_in_t2 = true;
                        staged_ok = 0;
                        break;
                    }
                }
                pthread_mutex_unlock(&ec->mu);
                usleep(200);
                pthread_mutex_lock(&ec->mu);
            }
            if (staged_ok != 0) {
                mb->entries[i].assigned_slot = Q4_SLOT_INVALID;
                atomic_fetch_add_explicit(&batch.err_count, 1u, memory_order_relaxed);
                atomic_store_explicit(&batch.last_errno, ENOSPC, memory_order_relaxed);
                mb->host_last_errno = ENOSPC;
                ec_arm64_dsb_osh();
                __atomic_fetch_add(&mb->host_err_count, 1u, __ATOMIC_RELEASE);
                ec_arm64_dsb_osh();
                immediate_done++;
                continue;
            }
        }
        if (staged_in_t2) {
            if (ec->n_t2_dma40_pins < Q4_MAX_MISSES_PER_LAYER) {
                ec->t2_dma40_pins[ec->n_t2_dma40_pins++] = retry_tid;
            }
        } else if (ec->n_t1_wave_pins < Q4_MAX_MISSES_PER_LAYER) {
            ec->t1_wave_pins[ec->n_t1_wave_pins++] = sid;
        }
        t.mb_batch     = &batch;
        t.mb_entry_idx = i;
        tasks[n_tasks++] = t;
    }
    pthread_mutex_unlock(&ec->mu);

    /* #1038: When strag_hits need a DMA_BUF_IOCTL_SYNC flush, enqueue cold UFS demand tasks
     * FIRST (~2 us) so 8-thread UFS 4.1 DMA overlaps 100% behind the strag_hits ioctl! */
    bool tasks_enqueued_early = false;
    if (n_tasks > 0u && n_strag_hits > 0u) {
        batch.n_io_tasks   = n_tasks;
        batch.flush_thresh = q4_ecache_compute_flush_thresh(
            n_tasks, ec->num_threads, ec_need_dmabuf_sync(ec),
            atomic_load_explicit(&batch.no_batch_flush, memory_order_acquire));
        if (n_tasks > 1u) qsort(tasks, n_tasks, sizeof(ec_io_task_t), cmp_task_prio);
        (void)ec_enqueue_tasks(ec, tasks, n_tasks);
        total_enqueued += n_tasks;
        tasks_enqueued_early = true;
    }

    /* #1038: 0-wait harvest of any stg_waits[] that already flipped STG_READY so they coalesce
     * into the exact same single strag_hits ec_flush_unique_fds() & immediate_done publish! */
    if (n_stg_waits > 0u) {
        bool any_rdy = false;
        for (uint32_t p = 0u; p < n_stg_waits; p++) {
            ec_d05_stg_slot_t *stg = &ec->d05_stg[stg_waits[p].stg_id];
            uint64_t sg = atomic_load_explicit(&stg->state_gen, memory_order_acquire);
            if (ec_stg_gen(sg) == stg_waits[p].stg_gen && ec_stg_state(sg) == EC_STG_READY) {
                any_rdy = true;
                break;
            }
        }
        if (any_rdy) {
            uint32_t keep = 0u;
            pthread_mutex_lock(&ec->mu);
            for (uint32_t p = 0u; p < n_stg_waits; p++) {
                ec_stg_wait_t sw = stg_waits[p];
                ec_d05_stg_slot_t *stg = &ec->d05_stg[sw.stg_id];
                uint64_t sg = atomic_load_explicit(&stg->state_gen, memory_order_acquire);
                if (ec_stg_gen(sg) == sw.stg_gen && ec_stg_state(sg) == EC_STG_READY) {
                    uint64_t pdva = 0ULL;
                    bool pneed_sync = false;
                    int32_t psync_fd = -1;
                    bool pis_t2 = false;
                    uint32_t pslot = EC_INVALID_SLOT;
                    int prc = promote_d05_stg_locked(ec, sw.stg_id, sw.lid, sw.eid, sw.key,
                                                     &pdva, &pneed_sync, &psync_fd,
                                                     &pis_t2, &pslot);
                    stg->expert_key = EC_INVALID_KEY;
                    stg->synced_ok  = 0u;
                    atomic_store_explicit(&stg->state_gen, ec_stg_pack(sw.stg_gen, EC_STG_FREE),
                                          memory_order_release);
                    atomic_fetch_sub_explicit(&ec->d05_active_slots, 1u, memory_order_acq_rel);
                    if (prc == 0 && pdva != 0ULL) {
                        atomic_fetch_add_explicit(&ec->stat_d05_hits_inflight, 1ULL, memory_order_relaxed);
                        if (pneed_sync && psync_fd >= 0 && n_strag_hits < Q4_MAX_MISSES_PER_LAYER) {
                            ec_strag_hit_t *sh = &strag_hits[n_strag_hits++];
                            sh->is_t2        = pis_t2 ? 1u : 0u;
                            sh->slot_id      = pslot;
                            sh->mb_entry_idx = sw.mb_entry_idx;
                            sh->dmabuf_fd    = psync_fd;
                            sh->dsp_vaddr    = pdva;
                        } else {
                            mb->entries[sw.mb_entry_idx].slot_dsp_vaddr = pdva;
                            mb->entries[sw.mb_entry_idx].assigned_slot  = Q4_SLOT_INVALID;
                            imm_ready_or[sw.mb_entry_idx >> 6]         |= (1ULL << (sw.mb_entry_idx & 63u));
                        }
                        immediate_done++;
                        continue;
                    }
                }
                stg_waits[keep++] = sw;
            }
            n_stg_waits = keep;
            pthread_mutex_unlock(&ec->mu);
        }
    }

    /* #850/#1038: Flush ALL Pass A & D0.5 hits with ONE deduplicated DMA_BUF_IOCTL_SYNC call! */
    if (n_strag_hits > 0u) {
        int32_t sfds[Q4_MAX_MISSES_PER_LAYER];
        uint32_t nsf = 0u;
        for (uint32_t si = 0u; si < n_strag_hits; si++) {
            if (strag_hits[si].dmabuf_fd >= 0) sfds[nsf++] = strag_hits[si].dmabuf_fd;
        }
        if (ec_need_dmabuf_sync(ec) && nsf > 0u) {
            ec_flush_unique_fds(ec, sfds, nsf);
        }
        pthread_mutex_lock(&ec->mu);
        for (uint32_t si = 0u; si < n_strag_hits; si++) {
            const ec_strag_hit_t *sh = &strag_hits[si];
            if (sh->is_t2) {
                if (ec->t2_slots && sh->slot_id < ec->t2_total) {
                    ec->t2_slots[sh->slot_id].needs_dmabuf_sync = 0u;
                    ec_queue_sh_pub_locked(ec, 1u, sh->slot_id);
                }
            } else {
                if (ec->t1_slots && sh->slot_id < ec->t1_total) {
                    ec->t1_slots[sh->slot_id].needs_dmabuf_sync = 0u;
                    ec_queue_sh_pub_locked(ec, 0u, sh->slot_id);
                }
            }
            mb->entries[sh->mb_entry_idx].slot_dsp_vaddr = sh->dsp_vaddr;
            mb->entries[sh->mb_entry_idx].assigned_slot  = Q4_SLOT_INVALID;
            imm_ready_or[sh->mb_entry_idx >> 6]         |= (1ULL << (sh->mb_entry_idx & 63u));
        }
        pthread_mutex_unlock(&ec->mu);
    }

    /* Publish immediate hits BEFORE enqueueing UFS/offload so DSP overlaps hits || UFS!
     * When immediate_done completes the entire wave, commit host_ack_seq BEFORE ready bitmap! */
    if (immediate_done > 0u) {
        ec_arm64_dsb_osh();
        pthread_mutex_lock(&batch.pub_mu);
        uint32_t d = atomic_fetch_add_explicit(&batch.completed, immediate_done, memory_order_acq_rel) + immediate_done;
        if (d == n) {
            mb->host_io_bytes = atomic_load_explicit(&batch.io_bytes, memory_order_relaxed);
            mb->host_io_ns    = q4_now_ns() - batch.start_ns;
            ec_arm64_dsb_osh();
            __atomic_store_n(&mb->host_ack_seq, req_seq, __ATOMIC_RELEASE);
            ec_arm64_dsb_osh();
        }
        for (uint32_t w = 0u; w < Q4_MISS_BITMAP_WORDS; w++) {
            if (imm_ready_or[w] != 0ULL) {
                __atomic_fetch_or(&mb->host_ready_bitmap[w], imm_ready_or[w], __ATOMIC_RELEASE);
            }
        }
        ec_arm64_dsb_osh();
        pthread_mutex_unlock(&batch.pub_mu);
        if (d == n) {
            pthread_mutex_lock(&ec->done_mu);
            batch.done = true;
            pthread_cond_broadcast(&ec->done_cv);
            pthread_mutex_unlock(&ec->done_mu);
        }
    }

    /* Enqueue Tier-3 UFS reads FIRST so UFS 4.1 8T DMA overlaps our 6T NEON compute
     * AND overlaps Hexagon v81 uDMA on Tier-1 hits (3-way hardware concurrency!).
     * #944 (#939 §0): Lift batch_k >= 16 gate so K=1..8 decode miss batches (n_tasks >= 2)
     * ALSO coalesce DMA_BUF_IOCTL_SYNC instead of serializing per-expert on dma_buf->lock! */
    if (n_tasks > 0u && !tasks_enqueued_early) {
        batch.n_io_tasks   = n_tasks;
        batch.flush_thresh = q4_ecache_compute_flush_thresh(
            n_tasks, ec->num_threads, ec_need_dmabuf_sync(ec),
            atomic_load_explicit(&batch.no_batch_flush, memory_order_acquire));
        if (n_tasks > 1u) qsort(tasks, n_tasks, sizeof(ec_io_task_t), cmp_task_prio);
        (void)ec_enqueue_tasks(ec, tasks, n_tasks);
        total_enqueued += n_tasks;
    }

    /* Run Path-3 in-place 6T [2..7] NEON, Trio (GPU || CPU), or Wave-10 V5 Prefill GPU (100% GPU) */
    if (n_off > 0) {
        /* #1519: Pre-wake sleeping Oryon Tier-2 workers via lockless SYS_futex BEFORE
         * qsort/dmabuf_sync_read/GPU submit so workers exit kernel sleep in parallel! */
        if (!allow_prefill_gpu && ec->t2_eng) q4_tier2_prewake(ec->t2_eng);
        if (n_off > 1u) qsort(off_jobs, n_off, sizeof(q4_tier2_job_t), cmp_t2_job_eid_asc);
        /* Wave-10C (#576): Q4_RGN_IO_SCRATCH is 96 MiB; DMA_BUF_IOCTL_SYNC twice per prefill
         * layer flushes ~298 GiB (~18.86 s stall!). Under SM8850 hardware IOCOHERENT zero-copy
         * on Q4_MB_FLAG_PREFILL_GPU, CDSP flushes/invalidates its own L2 slice around req/ack
         * and CPU/GPU/CDSP share I/O-coherent LLC -> ec_arm64_dsb_osh() suffices (SIGILL-proof,
         * live-verified bit-exact!). Keep full DMA_BUF_IOCTL_SYNC on non-IOCOHERENT paths. */
        const bool need_io_dmabuf_sync = ec_need_dmabuf_sync(ec) && ec->io_dmabuf_fd >= 0;
        if (need_io_dmabuf_sync) dmabuf_sync_read(ec->io_dmabuf_fd);
        else                     ec_arm64_dsb_osh();
        /* #1609: Ensure any async_t2 deferred-sync Tier-2 slabs are flushed ONCE per unique FD
         * before non-IOCOHERENT Adreno GPU offload reads them (0 overhead on CPU-only or IOCOH). */
        if ((allow_prefill_gpu || (ec->t2_mode == Q4_T2_TRIO && ec->t2_gpu != NULL)) &&
            ec_need_dmabuf_sync(ec) && !atomic_load_explicit(&ec->t2_gpu_iocoherent, memory_order_acquire)) {
            int32_t gfds[Q4_MAX_MISSES_PER_LAYER];
            uint32_t ngf = 0u;
            pthread_mutex_lock(&ec->mu);
            for (uint32_t j = 0u; j < n_off; j++) {
                uint32_t tid = off_jobs[j].t2_slot_id;
                if (ec->t2_slots && tid < ec->t2_total &&
                    ec->t2_slots[tid].needs_dmabuf_sync == 1u && ec->t2_slots[tid].dmabuf_fd >= 0) {
                    gfds[ngf++] = ec->t2_slots[tid].dmabuf_fd;
                }
            }
            pthread_mutex_unlock(&ec->mu);
            if (ngf > 0u) {
                ec_flush_unique_fds(ec, gfds, ngf);
                pthread_mutex_lock(&ec->mu);
                for (uint32_t j = 0u; j < n_off; j++) {
                    uint32_t tid = off_jobs[j].t2_slot_id;
                    if (ec->t2_slots && tid < ec->t2_total &&
                        ec->t2_slots[tid].needs_dmabuf_sync == 1u) {
                        ec->t2_slots[tid].needs_dmabuf_sync = 2u;
                    }
                }
                pthread_mutex_unlock(&ec->mu);
            }
        }
        const float *cw = ec->cpu_x_moe_host + (size_t)mb->batch_k * Q4_HIDDEN_SIZE;
        uint64_t ot0 = q4_now_ns();
        int orc = 0;
        uint32_t cpu_done_n = n_off;
        uint64_t cpu_done_b = off_bytes;

        if (allow_prefill_gpu) {
            /* Wave-10 V5: 100% Adreno 840 GPU (nc = 0 CPU NEON GEMM!) */
            cpu_done_n = 0u;
            cpu_done_b = 0ULL;
            orc = q4_tier2_gpu_submit_async(ec->t2_gpu, ec->cpu_x_moe_host, cw,
                                            mb->batch_k, off_jobs, n_off);
            if (orc == 0) {
                memset(ec->cpu_y_out_host, 0,
                       (size_t)mb->batch_k * Q4_HIDDEN_SIZE * sizeof(float));
                orc = q4_tier2_gpu_wait_and_accum(ec->t2_gpu, ec->cpu_y_out_host, mb->batch_k);
            }
        } else if (ec->t2_mode == Q4_T2_TRIO && ec->t2_gpu != NULL) {
            uint32_t elig_idx[Q4_MAX_MISSES_PER_LAYER];
            uint32_t n_elig = 0u;
            for (uint32_t j = 0; j < n_off; j++) {
                if (q4_tier2_gpu_supports_expert(ec->t2_gpu, off_jobs[j].desc,
                                                 off_jobs[j].weights_ptr, ec->expert_inter_dim)) {
                    elig_idx[n_elig++] = j;
                }
            }
            uint32_t want_gpu = q4_tier2_gpu_pick_count(n_elig, mb->batch_k, ec->gpu_share_pct);
            if (want_gpu > 0u) {
                /* Take the highest ascending expert_ids for GPU so sum(cpu) then += sum(gpu)
                 * preserves strict canonical ascending expert_id order (rollback_exact=true!). */
                bool is_gpu[Q4_MAX_MISSES_PER_LAYER];
                memset(is_gpu, 0, n_off * sizeof(bool));
                for (uint32_t k = n_elig - want_gpu; k < n_elig; k++) is_gpu[elig_idx[k]] = true;

                q4_tier2_job_t cpu_jobs[Q4_MAX_MISSES_PER_LAYER], gpu_jobs[Q4_MAX_MISSES_PER_LAYER];
                uint32_t nc = 0u, ng = 0u;
                uint64_t gb = 0ULL;
                for (uint32_t j = 0; j < n_off; j++) {
                    if (is_gpu[j]) { gpu_jobs[ng++] = off_jobs[j]; gb += off_jobs[j].desc->total_bytes; }
                    else           { cpu_jobs[nc++] = off_jobs[j]; }
                }
                if (q4_tier2_gpu_submit_async(ec->t2_gpu, ec->cpu_x_moe_host, cw,
                                              mb->batch_k, gpu_jobs, ng) == 0) {
                    /* Overlap Oryon 6T [2..7] NEON strictly concurrently with Adreno OpenCL! */
                    if (nc > 0u) {
                        orc = q4_tier2_eval_batch(ec->t2_eng, ec->cpu_x_moe_host, cw,
                                                  mb->batch_k, cpu_jobs, nc, ec->cpu_y_out_host);
                    } else {
                        memset(ec->cpu_y_out_host, 0,
                               (size_t)mb->batch_k * Q4_HIDDEN_SIZE * sizeof(float));
                    }
                    int grc = q4_tier2_gpu_wait_and_accum(ec->t2_gpu, ec->cpu_y_out_host, mb->batch_k);
                    if (grc == 0) {
                        cpu_done_n = nc;
                        cpu_done_b = (off_bytes >= gb) ? (off_bytes - gb) : 0ULL;
                    } else {
                        /* Graceful runtime fallback: re-evaluate GPU slice on Oryon 6T CPU */
                        float *ytmp = (float *)malloc((size_t)mb->batch_k * Q4_HIDDEN_SIZE * sizeof(float));
                        if (ytmp && q4_tier2_eval_batch(ec->t2_eng, ec->cpu_x_moe_host, cw,
                                                        mb->batch_k, gpu_jobs, ng, ytmp) == 0) {
                            size_t ne = (size_t)mb->batch_k * Q4_HIDDEN_SIZE;
                            for (size_t d = 0; d < ne; d++) ec->cpu_y_out_host[d] += ytmp[d];
                        } else {
                            orc = -1;
                        }
                        free(ytmp);
                    }
                } else {
                    orc = q4_tier2_eval_batch(ec->t2_eng, ec->cpu_x_moe_host, cw,
                                              mb->batch_k, off_jobs, n_off, ec->cpu_y_out_host);
                }
            } else {
                orc = q4_tier2_eval_batch(ec->t2_eng, ec->cpu_x_moe_host, cw,
                                          mb->batch_k, off_jobs, n_off, ec->cpu_y_out_host);
            }
        } else {
            orc = q4_tier2_eval_batch(ec->t2_eng, ec->cpu_x_moe_host, cw,
                                      mb->batch_k, off_jobs, n_off, ec->cpu_y_out_host);
        }
        uint64_t odt = q4_now_ns() - ot0;
        uint64_t off_or[Q4_MISS_BITMAP_WORDS] = { 0ULL, 0ULL, 0ULL, 0ULL };
        uint64_t fb_or[Q4_MISS_BITMAP_WORDS]  = { 0ULL, 0ULL, 0ULL, 0ULL };
        uint32_t off_err_add = 0u;
        if (orc == 0) {
            if (need_io_dmabuf_sync) dmabuf_flush_write(ec->io_dmabuf_fd);
            for (uint32_t j = 0; j < n_off; j++) {
                uint32_t ei = off_jobs[j].mb_entry_idx;
                mb->entries[ei].assigned_slot = Q4_SLOT_INVALID;
                off_or[ei >> 6]              |= (1ULL << (ei & 63u));
            }
            if (cpu_done_n > 0u) {
                atomic_fetch_add_explicit(&ec->stat_t2_offload_experts, cpu_done_n, memory_order_relaxed);
                atomic_fetch_add_explicit(&ec->stat_t2_offload_bytes, cpu_done_b, memory_order_relaxed);
                atomic_fetch_add_explicit(&ec->stat_t2_offload_ns, odt, memory_order_relaxed);
            }
        } else if (allow_prefill_gpu) {
            /* Wave-10 V5 safety fallback: if GPU submit/wait failed, hand each peeled Tier-2
             * dma40 slot's existing dsp_addr back via host_ready_bitmap so DSP finishes cleanly! */
            pthread_mutex_lock(&ec->mu);
            for (uint32_t j = 0; j < n_off; j++) {
                uint32_t ei  = off_jobs[j].mb_entry_idx;
                uint32_t tid = off_jobs[j].t2_slot_id;
                if (tid < ec->t2_total && q4_va_is_ext40(ec->t2_slots[tid].dsp_addr)) {
                    mb->entries[ei].slot_dsp_vaddr = ec->t2_slots[tid].dsp_addr;
                    mb->entries[ei].assigned_slot  = Q4_SLOT_INVALID;
                    if (ec->n_t2_dma40_pins < Q4_MAX_MISSES_PER_LAYER) {
                        /* Transfer existing in_flight pin to dma40_pins (skip release below) */
                        ec->t2_dma40_pins[ec->n_t2_dma40_pins++] = tid;
                        off_jobs[j].t2_slot_id = EC_INVALID_SLOT;
                    }
                    fb_or[ei >> 6] |= (1ULL << (ei & 63u));
                } else {
                    off_err_add++;
                }
            }
            pthread_mutex_unlock(&ec->mu);
        } else {
            off_err_add = n_off;
        }
        ec_arm64_dsb_osh();
        pthread_mutex_lock(&batch.pub_mu);
        if (off_err_add > 0u) {
            atomic_fetch_add_explicit(&batch.err_count, off_err_add, memory_order_relaxed);
            __atomic_fetch_add(&mb->host_err_count, off_err_add, __ATOMIC_RELEASE);
        }
        uint32_t d = atomic_fetch_add_explicit(&batch.completed, n_off, memory_order_acq_rel) + n_off;
        if (d == n) {
            mb->host_io_bytes = atomic_load_explicit(&batch.io_bytes, memory_order_relaxed);
            mb->host_io_ns    = q4_now_ns() - batch.start_ns;
            ec_arm64_dsb_osh();
            __atomic_store_n(&mb->host_ack_seq, req_seq, __ATOMIC_RELEASE);
            ec_arm64_dsb_osh();
        }
        for (uint32_t w = 0u; w < Q4_MISS_BITMAP_WORDS; w++) {
            if (off_or[w] != 0ULL) {
                __atomic_fetch_or(&mb->host_offload_bitmap[w], off_or[w], __ATOMIC_RELEASE);
            }
            if (fb_or[w] != 0ULL) {
                __atomic_fetch_or(&mb->host_ready_bitmap[w], fb_or[w], __ATOMIC_RELEASE);
            }
        }
        ec_arm64_dsb_osh();
        pthread_mutex_unlock(&batch.pub_mu);
        if (d == n) {
            pthread_mutex_lock(&ec->done_mu);
            batch.done = true;
            pthread_cond_broadcast(&ec->done_cv);
            pthread_mutex_unlock(&ec->done_mu);
        }
    }

    if (n_off > 0) {
        pthread_mutex_lock(&ec->mu);
        for (uint32_t j = 0; j < n_off; j++) {
            uint32_t tid = off_jobs[j].t2_slot_id;
            if (tid != EC_INVALID_SLOT && tid < ec->t2_total && ec->t2_slots[tid].in_flight > 0) {
                ec->t2_slots[tid].in_flight--;
            }
        }
        pthread_mutex_unlock(&ec->mu);
    }

    /* #950/#953: Progressively drain deferred in-flight Pass-A exact_pf slots AFTER publishing
     * immediate hits & enqueueing cold UFS tasks (0 head-of-line blocking; streams each expert
     * to DSP the microsecond its own UFS pread completes!). */
    if (n_pf_waits > 0u) {
        uint8_t pf_done[Q4_MAX_MISSES_PER_LAYER];
        memset(pf_done, 0, n_pf_waits);
        uint32_t pf_rem = n_pf_waits;

        while (pf_rem > 0u) {
            uint32_t rdy_ok[Q4_MAX_MISSES_PER_LAYER];
            uint32_t rdy_err[Q4_MAX_MISSES_PER_LAYER];
            uint32_t n_ok = 0u, n_err = 0u;

            for (uint32_t p = 0u; p < n_pf_waits; p++) {
                if (pf_done[p]) continue;
                const ec_pf_wait_t *pw = &pf_waits[p];
                uint32_t st = pw->is_t2
                    ? atomic_load_explicit(&ec->t2_ready[pw->slot_id], memory_order_acquire)
                    : atomic_load_explicit(&ec->ready_words[pw->slot_id], memory_order_acquire);
                if (st == 1u) {
                    rdy_ok[n_ok++] = p;
                } else if (st != 0u) {
                    rdy_err[n_err++] = p;
                }
            }

            if (n_ok == 0u && n_err == 0u) {
                pthread_mutex_lock(&ec->done_mu);
                bool any_ready = false;
                for (uint32_t p = 0u; p < n_pf_waits; p++) {
                    if (pf_done[p]) continue;
                    const ec_pf_wait_t *pw = &pf_waits[p];
                    uint32_t st = pw->is_t2
                        ? atomic_load_explicit(&ec->t2_ready[pw->slot_id], memory_order_acquire)
                        : atomic_load_explicit(&ec->ready_words[pw->slot_id], memory_order_acquire);
                    if (st != 0u) { any_ready = true; break; }
                }
                if (!any_ready) {
                    pthread_cond_wait(&ec->done_cv, &ec->done_mu);
                }
                pthread_mutex_unlock(&ec->done_mu);
                continue;
            }

            /* Flush any dirty DMA-BUF slabs in this ready micro-batch with ONE deduplicated call. */
            if (n_ok > 0u && ec_need_dmabuf_sync(ec)) {
                int32_t pfds[Q4_MAX_MISSES_PER_LAYER];
                uint32_t npf = 0u;
                pthread_mutex_lock(&ec->mu);
                for (uint32_t k = 0u; k < n_ok; k++) {
                    const ec_pf_wait_t *pw = &pf_waits[rdy_ok[k]];
                    if (pw->is_t2) {
                        const ec_t2_slot_t *ts = &ec->t2_slots[pw->slot_id];
                        if (ts->needs_dmabuf_sync == 1u && ts->dmabuf_fd >= 0) pfds[npf++] = ts->dmabuf_fd;
                    } else {
                        const ec_slot_t *es = &ec->t1_slots[pw->slot_id];
                        if (es->needs_dmabuf_sync == 1u && es->dmabuf_fd >= 0) pfds[npf++] = es->dmabuf_fd;
                    }
                }
                pthread_mutex_unlock(&ec->mu);
                if (npf > 0u) ec_flush_unique_fds(ec, pfds, npf);
            }

            uint64_t pf_ready_or[Q4_MISS_BITMAP_WORDS] = { 0ULL, 0ULL, 0ULL, 0ULL };
            pthread_mutex_lock(&ec->mu);
            for (uint32_t k = 0u; k < n_ok; k++) {
                uint32_t p = rdy_ok[k];
                pf_done[p] = 1u;
                pf_rem--;
                const ec_pf_wait_t *pw = &pf_waits[p];
                uint64_t dva = 0ULL;
                if (pw->is_t2) {
                    ec_t2_slot_t *ts = &ec->t2_slots[pw->slot_id];
                    if (ts->prefetched) {
                        ts->prefetched = 0u;
                        atomic_fetch_add_explicit(&ec->stat_prefetch_hits, 1u, memory_order_relaxed);
                    }
                    if (!cold_prefill) {
                        ts->freq++;
                        ts->decay_score = ec->key_freq_w[pw->key];
                        ec_class_t *tcl = &ec->t2_cls[ts->size_class];
                        if (ts->seg == EC_SEG_PROB) {
                            t2l_remove(ec->t2_slots, &tcl->prob, pw->slot_id);
                            ts->seg = EC_SEG_PROT;
                            t2l_push_front(ec->t2_slots, &tcl->prot, pw->slot_id);
                            while (tcl->prot.count > tcl->prot_cap && tcl->prot.tail != EC_INVALID_SLOT) {
                                uint32_t dem = tcl->prot.tail;
                                t2l_remove(ec->t2_slots, &tcl->prot, dem);
                                ec->t2_slots[dem].seg = EC_SEG_PROB;
                                t2l_push_front(ec->t2_slots, &tcl->prob, dem);
                            }
                        } else if (ts->seg == EC_SEG_PROT) {
                            t2l_remove(ec->t2_slots, &tcl->prot, pw->slot_id);
                            t2l_push_front(ec->t2_slots, &tcl->prot, pw->slot_id);
                        }
                    }
                    if (ec->n_t2_dma40_pins < Q4_MAX_MISSES_PER_LAYER) {
                        /* Transfer our existing in_flight pin directly to wave pins (0 leak!) */
                        ec->t2_dma40_pins[ec->n_t2_dma40_pins++] = pw->slot_id;
                    } else if (ts->in_flight > 0u) {
                        ts->in_flight--;
                    }
                    if (ts->needs_dmabuf_sync != 0u) {
                        ts->needs_dmabuf_sync = 0u;
                        ec_queue_sh_pub_locked(ec, 1u, pw->slot_id);
                    }
                    ec->stat_t2_hits++;
                    ec->stat_turn_t2_hits++;
                    atomic_fetch_add_explicit(&ec->stat_t2_dma40_hits, 1u, memory_order_relaxed);
                    if (ts->freq < 7u) {
                        atomic_fetch_add_explicit(&ec->stat_dali_skips, 1u, memory_order_relaxed);
                    }
                    dva = ts->dsp_addr;
                } else {
                    ec_slot_t *es = &ec->t1_slots[pw->slot_id];
                    if (es->prefetched) {
                        es->prefetched = 0u;
                        atomic_fetch_add_explicit(&ec->stat_prefetch_hits, 1u, memory_order_relaxed);
                    }
                    if (!cold_prefill) {
                        es->freq++;
                        es->decay_score = ec->key_freq_w[pw->key];
                        es->cold_admit  = 0u;
                    }
                    if (ec->n_t1_wave_pins < Q4_MAX_MISSES_PER_LAYER) {
                        ec->t1_wave_pins[ec->n_t1_wave_pins++] = pw->slot_id;
                    } else if (es->in_flight > 0u) {
                        es->in_flight--;
                    }
                    if (es->needs_dmabuf_sync != 0u) {
                        es->needs_dmabuf_sync = 0u;
                        ec_queue_sh_pub_locked(ec, 0u, pw->slot_id);
                    }
                    ec->stat_t1_hits++;
                    ec->stat_turn_t1_hits++;
                    dva = es->dsp_addr;
                }
                mb->entries[pw->mb_entry_idx].slot_dsp_vaddr = dva;
                mb->entries[pw->mb_entry_idx].assigned_slot  = Q4_SLOT_INVALID;
                pf_ready_or[pw->mb_entry_idx >> 6]          |= (1ULL << (pw->mb_entry_idx & 63u));
            }
            for (uint32_t k = 0u; k < n_err; k++) {
                uint32_t p = rdy_err[k];
                pf_done[p] = 1u;
                pf_rem--;
                const ec_pf_wait_t *pw = &pf_waits[p];
                if (pw->is_t2) {
                    ec_t2_slot_t *wts = &ec->t2_slots[pw->slot_id];
                    if (wts->in_flight > 0u) wts->in_flight--;
                    if (wts->in_flight == 0u && wts->seg == EC_SEG_NONE && wts->expert_key == EC_INVALID_KEY) {
                        t2l_push_front(ec->t2_slots, &ec->t2_cls[wts->size_class].free_list, pw->slot_id);
                    }
                } else {
                    ec_slot_t *ws = &ec->t1_slots[pw->slot_id];
                    if (ws->in_flight > 0u) ws->in_flight--;
                    if (ws->in_flight == 0u && ws->seg == EC_SEG_NONE && ws->expert_key == EC_INVALID_KEY) {
                        t1l_push_front(ec->t1_slots, &ec->t1_cls[ws->size_class].free_list, pw->slot_id);
                    }
                }
                mb->entries[pw->mb_entry_idx].assigned_slot = Q4_SLOT_INVALID;
            }
            pthread_mutex_unlock(&ec->mu);

            const uint32_t n_batch_done = n_ok + n_err;
            if (n_batch_done > 0u) {
                ec_arm64_dsb_osh();
                pthread_mutex_lock(&batch.pub_mu);
                if (n_err > 0u) {
                    atomic_fetch_add_explicit(&batch.err_count, n_err, memory_order_relaxed);
                    atomic_store_explicit(&batch.last_errno, EIO, memory_order_relaxed);
                    mb->host_last_errno = EIO;
                    __atomic_fetch_add(&mb->host_err_count, n_err, __ATOMIC_RELEASE);
                }
                uint32_t d = atomic_fetch_add_explicit(&batch.completed, n_batch_done, memory_order_acq_rel) + n_batch_done;
                if (d == n) {
                    mb->host_io_bytes = atomic_load_explicit(&batch.io_bytes, memory_order_relaxed);
                    mb->host_io_ns    = q4_now_ns() - batch.start_ns;
                    ec_arm64_dsb_osh();
                    __atomic_store_n(&mb->host_ack_seq, req_seq, __ATOMIC_RELEASE);
                    ec_arm64_dsb_osh();
                }
                for (uint32_t w = 0u; w < Q4_MISS_BITMAP_WORDS; w++) {
                    if (pf_ready_or[w] != 0ULL) {
                        __atomic_fetch_or(&mb->host_ready_bitmap[w], pf_ready_or[w], __ATOMIC_RELEASE);
                    }
                }
                ec_arm64_dsb_osh();
                pthread_mutex_unlock(&batch.pub_mu);
                if (d == n) {
                    pthread_mutex_lock(&ec->done_mu);
                    batch.done = true;
                    pthread_cond_broadcast(&ec->done_cv);
                    pthread_mutex_unlock(&ec->done_mu);
                }
            }
        }
    }

    /* #963/#965/#1028/#1038: Progressively drain late in-flight D0.5 STG_READING true positives
     * (2 ms cap -> fallback to high-priority demand_q if worker stalls; coalesces ALL ready slots
     * in each wakeup pass into ONE deduplicated ec_flush_unique_fds() & ONE batch.pub_mu publish!). */
    if (n_stg_waits > 0u) {
        uint8_t sw_done[Q4_D05_STAGING_SLOTS];
        memset(sw_done, 0, sizeof(sw_done));
        uint32_t sw_rem = n_stg_waits;
        const uint64_t sw_deadline_ns = q4_now_ns() + 2000000ULL; /* 2 ms hard cap */

        while (sw_rem > 0u) {
            bool progressed = false;
            const bool timed_out = (q4_now_ns() >= sw_deadline_ns);

            typedef struct ec_sw_rdy {
                uint32_t mb_entry_idx;
                uint64_t pdva;
                bool     need_sync;
                int32_t  sync_fd;
                bool     is_t2;
                uint32_t slot_id;
            } ec_sw_rdy_t;
            ec_sw_rdy_t  rdy_sw[Q4_D05_STAGING_SLOTS];
            uint32_t     n_rdy_sw = 0u;
            ec_io_task_t fb_tasks[Q4_D05_STAGING_SLOTS];
            uint32_t     n_fb_tasks = 0u;
            uint32_t     fb_err_idx[Q4_D05_STAGING_SLOTS];
            uint32_t     n_fb_errs = 0u;

            uint32_t act_idx[Q4_D05_STAGING_SLOTS];
            uint32_t n_act = 0u;
            for (uint32_t p = 0u; p < n_stg_waits; p++) {
                if (sw_done[p]) continue;
                const ec_stg_wait_t *sw = &stg_waits[p];
                ec_d05_stg_slot_t *stg = &ec->d05_stg[sw->stg_id];
                uint64_t sg = atomic_load_explicit(&stg->state_gen, memory_order_acquire);
                bool gen_ok = (ec_stg_gen(sg) == sw->stg_gen);
                uint32_t sst = gen_ok ? ec_stg_state(sg) : EC_STG_FREE;
                if (gen_ok && sst == EC_STG_READING && !timed_out) continue;
                act_idx[n_act++] = p;
            }

            if (n_act > 0u) {
                pthread_mutex_lock(&ec->mu);
                for (uint32_t ai = 0u; ai < n_act; ai++) {
                    uint32_t p = act_idx[ai];
                    const ec_stg_wait_t *sw = &stg_waits[p];
                    ec_d05_stg_slot_t *stg = &ec->d05_stg[sw->stg_id];
                    uint64_t sg = atomic_load_explicit(&stg->state_gen, memory_order_acquire);
                    bool gen_ok = (ec_stg_gen(sg) == sw->stg_gen);
                    uint32_t sst = gen_ok ? ec_stg_state(sg) : EC_STG_FREE;
                    bool promoted = false;

                    if (gen_ok && sst == EC_STG_READY) {
                        uint64_t pdva = 0ULL;
                        bool pneed_sync = false;
                        int32_t psync_fd = -1;
                        bool pis_t2 = false;
                        uint32_t pslot = EC_INVALID_SLOT;
                        int prc = promote_d05_stg_locked(ec, sw->stg_id, sw->lid, sw->eid, sw->key,
                                                         &pdva, &pneed_sync, &psync_fd,
                                                         &pis_t2, &pslot);
                        stg->expert_key = EC_INVALID_KEY;
                        stg->synced_ok  = 0u;
                        atomic_store_explicit(&stg->state_gen, ec_stg_pack(sw->stg_gen, EC_STG_FREE),
                                              memory_order_release);
                        atomic_fetch_sub_explicit(&ec->d05_active_slots, 1u, memory_order_acq_rel);
                        if (prc == 0 && pdva != 0ULL) {
                            ec_sw_rdy_t *rw = &rdy_sw[n_rdy_sw++];
                            rw->mb_entry_idx = sw->mb_entry_idx;
                            rw->pdva         = pdva;
                            rw->need_sync    = pneed_sync;
                            rw->sync_fd      = psync_fd;
                            rw->is_t2        = pis_t2;
                            rw->slot_id      = pslot;
                            promoted = true;
                        }
                    } else if (gen_ok && sst == EC_STG_READING) {
                        if (atomic_exchange_explicit(&stg->expire_flag, 1u, memory_order_acq_rel) == 0u) {
                            atomic_fetch_add_explicit(&ec->stat_d05_expired, 1ULL, memory_order_relaxed);
                        }
                    }
                    if (!promoted) {
                        ec_io_task_t fb_t;
                        bool fb_ok = false;
                        bool fb_is_t2 = false;
                        uint32_t fb_slot = EC_INVALID_SLOT;
                        if (ec->t2_mode == Q4_T2_DMA40 && ec->t2_slots && ec->t2_total > 0u &&
                            ec->t1_cls[ec->key_class[sw->key]].free_list.count == 0u) {
                            if (stage_into_dma40_unified_locked(ec, sw->lid, sw->eid, sw->key, &fb_t,
                                                                &fb_is_t2, &fb_slot, true) == 0) {
                                if (fb_is_t2 && ec->n_t2_dma40_pins < Q4_MAX_MISSES_PER_LAYER) {
                                    ec->t2_dma40_pins[ec->n_t2_dma40_pins++] = fb_slot;
                                } else if (!fb_is_t2 && ec->n_t1_wave_pins < Q4_MAX_MISSES_PER_LAYER) {
                                    ec->t1_wave_pins[ec->n_t1_wave_pins++] = fb_slot;
                                }
                                fb_ok = true;
                            }
                        } else if (stage_into_t1_locked(ec, sw->lid, sw->eid, sw->key, &fb_t,
                                                        &fb_slot, true, cold_prefill, true) == 0) {
                            if (ec->n_t1_wave_pins < Q4_MAX_MISSES_PER_LAYER) {
                                ec->t1_wave_pins[ec->n_t1_wave_pins++] = fb_slot;
                            }
                            fb_ok = true;
                        } else if (ec->t2_mode == Q4_T2_DMA40 && ec->t2_slots && ec->t2_total > 0u &&
                                   stage_into_t2_dma40_locked(ec, sw->lid, sw->eid, sw->key, &fb_t,
                                                              &fb_slot, true, cold_prefill,
                                                              false, false, true) == 0) {
                            if (ec->n_t2_dma40_pins < Q4_MAX_MISSES_PER_LAYER) {
                                ec->t2_dma40_pins[ec->n_t2_dma40_pins++] = fb_slot;
                            }
                            fb_ok = true;
                        }
                        if (fb_ok) {
                            fb_t.mb_batch     = &batch;
                            fb_t.mb_entry_idx = sw->mb_entry_idx;
                            fb_tasks[n_fb_tasks++] = fb_t;
                        } else {
                            fb_err_idx[n_fb_errs++] = sw->mb_entry_idx;
                        }
                    }
                    sw_done[p] = 1u;
                    sw_rem--;
                    progressed = true;
                }
                pthread_mutex_unlock(&ec->mu);
            }

            /* 1. Flush ALL newly-ready stg_waits with ONE deduplicated DMA_BUF_IOCTL_SYNC call! */
            if (n_rdy_sw > 0u) {
                int32_t rfds[Q4_D05_STAGING_SLOTS];
                uint32_t nrf = 0u;
                for (uint32_t k = 0u; k < n_rdy_sw; k++) {
                    if (rdy_sw[k].need_sync && rdy_sw[k].sync_fd >= 0) rfds[nrf++] = rdy_sw[k].sync_fd;
                }
                if (nrf > 0u && ec_need_dmabuf_sync(ec)) {
                    ec_flush_unique_fds(ec, rfds, nrf);
                    pthread_mutex_lock(&ec->mu);
                    for (uint32_t k = 0u; k < n_rdy_sw; k++) {
                        if (!rdy_sw[k].need_sync) continue;
                        if (rdy_sw[k].is_t2 && rdy_sw[k].slot_id < ec->t2_total) {
                            ec->t2_slots[rdy_sw[k].slot_id].needs_dmabuf_sync = 0u;
                            ec_queue_sh_pub_locked(ec, 1u, rdy_sw[k].slot_id);
                        } else if (!rdy_sw[k].is_t2 && rdy_sw[k].slot_id < ec->t1_total) {
                            ec->t1_slots[rdy_sw[k].slot_id].needs_dmabuf_sync = 0u;
                            ec_queue_sh_pub_locked(ec, 0u, rdy_sw[k].slot_id);
                        }
                    }
                    pthread_mutex_unlock(&ec->mu);
                }
                uint64_t sw_or[Q4_MISS_BITMAP_WORDS] = { 0ULL, 0ULL, 0ULL, 0ULL };
                for (uint32_t k = 0u; k < n_rdy_sw; k++) {
                    uint32_t ei = rdy_sw[k].mb_entry_idx;
                    mb->entries[ei].slot_dsp_vaddr = rdy_sw[k].pdva;
                    mb->entries[ei].assigned_slot  = Q4_SLOT_INVALID;
                    sw_or[ei >> 6]                |= (1ULL << (ei & 63u));
                }
                atomic_fetch_add_explicit(&ec->stat_d05_hits_inflight, (uint64_t)n_rdy_sw, memory_order_relaxed);
                ec_arm64_dsb_osh();
                pthread_mutex_lock(&batch.pub_mu);
                uint32_t d = atomic_fetch_add_explicit(&batch.completed, n_rdy_sw, memory_order_acq_rel) + n_rdy_sw;
                if (d == n) {
                    mb->host_io_bytes = atomic_load_explicit(&batch.io_bytes, memory_order_relaxed);
                    mb->host_io_ns    = q4_now_ns() - batch.start_ns;
                    ec_arm64_dsb_osh();
                    __atomic_store_n(&mb->host_ack_seq, req_seq, __ATOMIC_RELEASE);
                    ec_arm64_dsb_osh();
                }
                for (uint32_t w = 0u; w < Q4_MISS_BITMAP_WORDS; w++) {
                    if (sw_or[w] != 0ULL) {
                        __atomic_fetch_or(&mb->host_ready_bitmap[w], sw_or[w], __ATOMIC_RELEASE);
                    }
                }
                ec_arm64_dsb_osh();
                pthread_mutex_unlock(&batch.pub_mu);
                if (d == n) {
                    pthread_mutex_lock(&ec->done_mu);
                    batch.done = true;
                    pthread_cond_broadcast(&ec->done_cv);
                    pthread_mutex_unlock(&ec->done_mu);
                }
            }

            /* 2. Enqueue any timed-out / failed-promote fallbacks (with #1028 pending drain!) */
            if (n_fb_tasks > 0u || n_fb_errs > 0u) {
                atomic_store_explicit(&batch.no_batch_flush, true, memory_order_release);
                ec_drain_batch_pending(ec, &batch);
                if (n_fb_tasks > 0u) {
                    if (ec_enqueue_tasks(ec, fb_tasks, n_fb_tasks) == 0) {
                        total_enqueued += n_fb_tasks;
                    } else {
                        for (uint32_t k = 0u; k < n_fb_tasks; k++) {
                            fb_err_idx[n_fb_errs++] = fb_tasks[k].mb_entry_idx;
                        }
                    }
                }
                if (n_fb_errs > 0u) {
                    for (uint32_t k = 0u; k < n_fb_errs; k++) {
                        mb->entries[fb_err_idx[k]].assigned_slot = Q4_SLOT_INVALID;
                    }
                    pthread_mutex_lock(&batch.pub_mu);
                    atomic_fetch_add_explicit(&batch.err_count, n_fb_errs, memory_order_relaxed);
                    atomic_store_explicit(&batch.last_errno, ENOSPC, memory_order_relaxed);
                    mb->host_last_errno = ENOSPC;
                    __atomic_fetch_add(&mb->host_err_count, n_fb_errs, __ATOMIC_RELEASE);
                    uint32_t d = atomic_fetch_add_explicit(&batch.completed, n_fb_errs, memory_order_acq_rel) + n_fb_errs;
                    if (d == n) {
                        mb->host_io_bytes = atomic_load_explicit(&batch.io_bytes, memory_order_relaxed);
                        mb->host_io_ns    = q4_now_ns() - batch.start_ns;
                        ec_arm64_dsb_osh();
                        __atomic_store_n(&mb->host_ack_seq, req_seq, __ATOMIC_RELEASE);
                        ec_arm64_dsb_osh();
                    }
                    pthread_mutex_unlock(&batch.pub_mu);
                    if (d == n) {
                        pthread_mutex_lock(&ec->done_mu);
                        batch.done = true;
                        pthread_cond_broadcast(&ec->done_cv);
                        pthread_mutex_unlock(&ec->done_mu);
                    }
                }
            }

            if (sw_rem > 0u && !progressed) {
                pthread_mutex_lock(&ec->done_mu);
                bool any_chg = false;
                for (uint32_t p = 0u; p < n_stg_waits; p++) {
                    if (sw_done[p]) continue;
                    const ec_stg_wait_t *sw = &stg_waits[p];
                    ec_d05_stg_slot_t *stg = &ec->d05_stg[sw->stg_id];
                    uint64_t sg = atomic_load_explicit(&stg->state_gen, memory_order_acquire);
                    if (ec_stg_gen(sg) != sw->stg_gen || ec_stg_state(sg) != EC_STG_READING) {
                        any_chg = true;
                        break;
                    }
                }
                if (!any_chg) {
                    struct timespec ts_abs;
                    clock_gettime(CLOCK_REALTIME, &ts_abs);
                    ts_abs.tv_nsec += 500000L; /* 0.5 ms slice up to 2 ms deadline */
                    if (ts_abs.tv_nsec >= 1000000000L) {
                        ts_abs.tv_sec += 1;
                        ts_abs.tv_nsec -= 1000000000L;
                    }
                    (void)pthread_cond_timedwait(&ec->done_cv, &ec->done_mu, &ts_abs);
                }
                pthread_mutex_unlock(&ec->done_mu);
            }
        }
    }

    if (total_enqueued > 0u) {
        pthread_mutex_lock(&ec->done_mu);
        while (!batch.done) pthread_cond_wait(&ec->done_cv, &ec->done_mu);
        pthread_mutex_unlock(&ec->done_mu);
        /* Synchronize with any peer worker finishing mutex_unlock before stack unwind. */
        pthread_mutex_lock(&batch.flush_mu);
        pthread_mutex_unlock(&batch.flush_mu);
        pthread_mutex_lock(&batch.pub_mu);
        pthread_mutex_unlock(&batch.pub_mu);
    }
    pthread_mutex_destroy(&batch.pub_mu);
    pthread_mutex_destroy(&batch.flush_mu);

    uint64_t wait_ns = q4_now_ns() - batch.start_ns;
    atomic_fetch_add_explicit(&ec->stat_miss_wait_ns, wait_ns, memory_order_relaxed);
    atomic_fetch_add_explicit(&ec->stat_turn_miss_wait_ns, wait_ns, memory_order_relaxed);

    /* Stage-3b (#83): optional bounded cross-layer O_DIRECT prefetch for layer L+1
     * (runs ONLY when --prefetch-experts > 0; default 0 = off until live ABBA!). */
    if (ec->prefetch_max > 0 && mb->layer_id + 1u < ec->num_layers) {
        uint32_t next_l = mb->layer_id + 1u;
        uint16_t hints[8];
        uint32_t nh = 0;
        if (next_l < 64u) {
            pthread_mutex_lock(&ec->mu);
            nh = ec->recent_cnt[next_l];
            if (nh > 8u) nh = 8u;
            if (nh > 0) memcpy(hints, ec->recent_exp[next_l], nh * sizeof(uint16_t));
            pthread_mutex_unlock(&ec->mu);
        }
        (void)q4_ecache_prefetch_layer(ec, next_l, nh ? hints : NULL, nh);
    }
    return (atomic_load_explicit(&batch.err_count, memory_order_relaxed) == 0u) ? 0 : -1;
}

int q4_ecache_prepare_layer(q4_expert_cache_t *ec,
                            uint32_t layer,
                            const uint16_t *expert_ids,
                            uint32_t n_unique,
                            q4_expert_dispatch_entry_t *out_entries) {
    if (!ec || !expert_ids || !out_entries || layer >= ec->num_layers) return -1;
    if (n_unique == 0) return 0;
    if (n_unique > Q4_MAX_MISSES_PER_LAYER) n_unique = Q4_MAX_MISSES_PER_LAYER;
    (void)q4_ecache_flush_deferred_syncs(ec);

    q4_expert_dispatch_entry_t hits[Q4_MAX_MISSES_PER_LAYER];
    q4_expert_dispatch_entry_t misses[Q4_MAX_MISSES_PER_LAYER];
    ec_io_task_t io_tasks[Q4_MAX_MISSES_PER_LAYER];
    uint16_t miss_eids[Q4_MAX_MISSES_PER_LAYER];
    uint32_t n_hit = 0, n_miss = 0, n_miss_ok = 0;

    pthread_mutex_lock(&ec->mu);
    release_wave_pins_locked(ec, true);
    ec_note_layer_locked(ec, layer);
    uint32_t base_key = layer * ec->experts_per_layer;

    /* Pass 1: Pin all Tier-1 hits FIRST */
    for (uint32_t i = 0; i < n_unique; i++) {
        uint16_t eid = expert_ids[i];
        if (eid >= ec->experts_per_layer) continue;
        uint32_t key = base_key + eid;
        ec->key_freq[key]++;
        ec->key_freq_w[key] += ec->cur_freq_weight;
        ec->stat_lookups++;
        ec->stat_turn_lookups++;
        maybe_decay_freq(ec);

        uint32_t sid = ec->key_to_t1[key];
        if (sid != EC_INVALID_SLOT) {
            ec_slot_t *s = &ec->t1_slots[sid];
            if (s->prefetched) {
                s->prefetched = 0;
                atomic_fetch_add_explicit(&ec->stat_prefetch_hits, 1u, memory_order_relaxed);
            }
            s->in_flight++;
            s->freq++;
            s->decay_score = ec->key_freq_w[key];
            s->cold_admit  = 0u;
            ec_class_t *cl = &ec->t1_cls[s->size_class];
            if (s->seg == EC_SEG_PROB) {
                t1l_remove(ec->t1_slots, &cl->prob, sid);
                s->seg = EC_SEG_PROT;
                t1l_push_front(ec->t1_slots, &cl->prot, sid);
                while (cl->prot.count > cl->prot_cap && cl->prot.tail != EC_INVALID_SLOT) {
                    uint32_t dem = cl->prot.tail;
                    t1l_remove(ec->t1_slots, &cl->prot, dem);
                    ec->t1_slots[dem].seg = EC_SEG_PROB;
                    t1l_push_front(ec->t1_slots, &cl->prob, dem);
                }
            } else if (s->seg == EC_SEG_PROT) {
                t1l_remove(ec->t1_slots, &cl->prot, sid);
                t1l_push_front(ec->t1_slots, &cl->prot, sid);
            }
            ec->stat_t1_hits++;
            ec->stat_turn_t1_hits++;

            q4_expert_dispatch_entry_t *e = &hits[n_hit++];
            e->expert_id = eid; e->is_hit = 1; e->slot_id = sid;
            e->region_id = s->region_id; e->chunk_offset = s->chunk_offset;
            e->host_ptr = s->host_ptr; e->dsp_addr = s->dsp_addr;
            e->ready_flag = &ec->ready_words[sid];
        } else {
            miss_eids[n_miss++] = eid;
        }
    }

    /* Pass 2: Stage Tier-2 promotions & Tier-3 UFS reads into Tier-1 */
    for (uint32_t i = 0; i < n_miss; i++) {
        uint16_t eid = miss_eids[i];
        uint32_t key = base_key + eid;
        uint32_t sid = EC_INVALID_SLOT;
        if (stage_into_t1_locked(ec, layer, eid, key, &io_tasks[n_miss_ok], &sid, true, false, false) != 0) {
            for (uint32_t h = 0; h < n_hit; h++) {
                if (ec->t1_slots[hits[h].slot_id].in_flight > 0u)
                    ec->t1_slots[hits[h].slot_id].in_flight--;
            }
            for (uint32_t m = 0; m < n_miss_ok; m++) {
                uint32_t msid = io_tasks[m].slot_id;
                if (msid < ec->t1_total) {
                    ec_slot_t *ms = &ec->t1_slots[msid];
                    if (ms->in_flight > 0u) ms->in_flight--;
                    if (ms->expert_key != EC_INVALID_KEY) {
                        if (ec->key_to_t1[ms->expert_key] == msid)
                            ec->key_to_t1[ms->expert_key] = EC_INVALID_SLOT;
                        ec_class_t *cl = &ec->t1_cls[ms->size_class];
                        if (ms->seg == EC_SEG_PROB) t1l_remove(ec->t1_slots, &cl->prob, msid);
                        else if (ms->seg == EC_SEG_PROT) t1l_remove(ec->t1_slots, &cl->prot, msid);
                        ms->seg = EC_SEG_NONE;
                        ms->expert_key = EC_INVALID_KEY;
                        ms->prefetched = 0u;
                        ms->cold_admit = 0u;
                        ms->needs_dmabuf_sync = 0u;
                        if (ec->t1_used > 0u) ec->t1_used--;
                        if (ms->in_flight == 0u) t1l_push_front(ec->t1_slots, &cl->free_list, msid);
                    }
                    atomic_store_explicit(&ec->ready_words[msid], 0u, memory_order_relaxed);
                }
                if (io_tasks[m].kind == EC_TASK_T2_TO_T1 && io_tasks[m].t2_src_id < ec->t2_total) {
                    ec_t2_slot_t *ts = &ec->t2_slots[io_tasks[m].t2_src_id];
                    if (ts->in_flight > 0u) ts->in_flight--;
                    if (ts->in_flight == 0u && ts->seg == EC_SEG_NONE) {
                        t2l_push_front(ec->t2_slots, &ec->t2_cls[ts->size_class].free_list,
                                       io_tasks[m].t2_src_id);
                    }
                }
            }
            pthread_mutex_unlock(&ec->mu);
            return -1;
        }
        ec_slot_t *s = &ec->t1_slots[sid];
        q4_expert_dispatch_entry_t *e = &misses[n_miss_ok++];
        e->expert_id = eid; e->is_hit = 0; e->slot_id = sid;
        e->region_id = s->region_id; e->chunk_offset = s->chunk_offset;
        e->host_ptr = s->host_ptr; e->dsp_addr = s->dsp_addr;
        e->ready_flag = &ec->ready_words[sid];
    }
    pthread_mutex_unlock(&ec->mu);

    if (n_miss_ok > 1) qsort(io_tasks, n_miss_ok, sizeof(ec_io_task_t), cmp_task_prio);
    if (n_miss_ok > 0 && ec_enqueue_tasks(ec, io_tasks, n_miss_ok) != 0) {
        /* #122: Roll back all staged misses & unpin hits so no slot wedges permanently! */
        pthread_mutex_lock(&ec->mu);
        for (uint32_t h = 0; h < n_hit; h++) {
            uint32_t hsid = hits[h].slot_id;
            if (hsid < ec->t1_total && ec->t1_slots[hsid].in_flight > 0u)
                ec->t1_slots[hsid].in_flight--;
        }
        for (uint32_t m = 0; m < n_miss_ok; m++) {
            uint32_t msid = io_tasks[m].slot_id;
            if (msid < ec->t1_total) {
                ec_slot_t *ms = &ec->t1_slots[msid];
                if (ms->in_flight > 0u) ms->in_flight--;
                if (ms->expert_key != EC_INVALID_KEY) {
                    if (ec->key_to_t1[ms->expert_key] == msid)
                        ec->key_to_t1[ms->expert_key] = EC_INVALID_SLOT;
                    ec_class_t *cl = &ec->t1_cls[ms->size_class];
                    if (ms->seg == EC_SEG_PROB) t1l_remove(ec->t1_slots, &cl->prob, msid);
                    else if (ms->seg == EC_SEG_PROT) t1l_remove(ec->t1_slots, &cl->prot, msid);
                    ms->seg = EC_SEG_NONE;
                    ms->expert_key = EC_INVALID_KEY;
                    ms->prefetched = 0u;
                    ms->cold_admit = 0u;
                    ms->needs_dmabuf_sync = 0u;
                    if (ec->t1_used > 0u) ec->t1_used--;
                    if (ms->in_flight == 0u) t1l_push_front(ec->t1_slots, &cl->free_list, msid);
                }
                atomic_store_explicit(&ec->ready_words[msid], 0u, memory_order_relaxed);
            }
            if (io_tasks[m].kind == EC_TASK_T2_TO_T1 && io_tasks[m].t2_src_id < ec->t2_total) {
                ec_t2_slot_t *ts = &ec->t2_slots[io_tasks[m].t2_src_id];
                if (ts->in_flight > 0u) ts->in_flight--;
                if (ts->in_flight == 0u && ts->seg == EC_SEG_NONE) {
                    t2l_push_front(ec->t2_slots, &ec->t2_cls[ts->size_class].free_list,
                                   io_tasks[m].t2_src_id);
                }
            }
        }
        pthread_mutex_unlock(&ec->mu);
        return -1;
    }

    for (uint32_t i = 0; i < n_hit; i++) out_entries[i] = hits[i];
    for (uint32_t i = 0; i < n_miss_ok; i++) out_entries[n_hit + i] = misses[i];
    return (int)n_hit;
}

int q4_ecache_wait_one(q4_expert_cache_t *ec, const q4_expert_dispatch_entry_t *entry) {
    if (!ec || !entry || !entry->ready_flag) return -1;
    uint32_t st = atomic_load_explicit(entry->ready_flag, memory_order_acquire);
    if (st == 1u) return 0;
    if (st == 2u) return -1;
    uint64_t t0 = q4_now_ns();
    pthread_mutex_lock(&ec->done_mu);
    while ((st = atomic_load_explicit(entry->ready_flag, memory_order_acquire)) == 0u) {
        pthread_cond_wait(&ec->done_cv, &ec->done_mu);
    }
    pthread_mutex_unlock(&ec->done_mu);
    uint64_t dt = q4_now_ns() - t0;
    atomic_fetch_add_explicit(&ec->stat_miss_wait_ns, dt, memory_order_relaxed);
    atomic_fetch_add_explicit(&ec->stat_turn_miss_wait_ns, dt, memory_order_relaxed);
    return (st == 1u) ? 0 : -1;
}

int q4_ecache_wait_layer(q4_expert_cache_t *ec,
                         const q4_expert_dispatch_entry_t *entries,
                         uint32_t n_unique) {
    if (!ec || !entries) return -1;
    int rc = 0;
    for (uint32_t i = 0; i < n_unique; i++) {
        if (q4_ecache_wait_one(ec, &entries[i]) != 0) rc = -1;
    }
    return rc;
}

void q4_ecache_release_layer(q4_expert_cache_t *ec,
                             const q4_expert_dispatch_entry_t *entries,
                             uint32_t n_unique) {
    if (!ec || !entries || n_unique == 0) return;
    pthread_mutex_lock(&ec->mu);
    for (uint32_t i = 0; i < n_unique; i++) {
        uint32_t sid = entries[i].slot_id;
        if (sid < ec->t1_total && ec->t1_slots[sid].in_flight > 0) {
            ec->t1_slots[sid].in_flight--;
        }
    }
    pthread_mutex_unlock(&ec->mu);
}

/* ---- Canonical Q4PR (.q4p) 256B profile save/load w/ MoE-CORE entropy weighting ---- */

static _Atomic uint64_t g_ec_profile_tmp_seq = 0ULL;

static int ec_write_all_fd(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t off = 0u;
    while (off < n) {
        ssize_t w = write(fd, p + off, n - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        off += (size_t)w;
    }
    return 0;
}

int q4_ecache_save_profile(const q4_expert_cache_t *ec, const char *path) {
    if (!ec || !path || !path[0]) return -1;
    q4_expert_cache_t *m = (q4_expert_cache_t *)ec;
    uint64_t *freqs_snap = NULL;
    if (ec->num_experts_total > 0u) {
        freqs_snap = (uint64_t *)malloc((size_t)ec->num_experts_total * sizeof(uint64_t));
        if (!freqs_snap) return -1;
    }

    q4_profile_header_t h;
    memset(&h, 0, sizeof(h));
    h.magic        = Q4_MAGIC_PROFILE;
    h.version      = Q4_FORMAT_VERSION;
    h.header_bytes = sizeof(q4_profile_header_t);
    h.n_layers     = ec->num_layers;
    h.n_experts    = ec->experts_per_layer;
    snprintf(h.description, sizeof(h.description), "q4-npu runtime expert profile");

    /* #122: Snapshot stat_lookups and key_freq under ec->mu so concurrent updates never race. */
    pthread_mutex_lock(&m->mu);
    h.total_tokens = ec->stat_lookups / (ec->num_layers ? (uint64_t)ec->num_layers * 8ULL : 1ULL);
    if (freqs_snap) {
        memcpy(freqs_snap, ec->key_freq, (size_t)ec->num_experts_total * sizeof(uint64_t));
    }
    pthread_mutex_unlock(&m->mu);

    /* #122: Write atomically via exclusive temp file + fsync + rename. */
    char tmp_path[1024];
    int fd = -1;
    for (int attempt = 0; attempt < 16; attempt++) {
        uint64_t seq = atomic_fetch_add_explicit(&g_ec_profile_tmp_seq, 1ULL, memory_order_relaxed) + 1ULL;
        int wr = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld.%llu",
                          path, (long)getpid(), (unsigned long long)seq);
        if (wr <= 0 || (size_t)wr >= sizeof(tmp_path)) {
            free(freqs_snap);
            return -1;
        }
        int oflags = O_WRONLY | O_CREAT | O_EXCL;
#ifdef O_NOFOLLOW
        oflags |= O_NOFOLLOW;
#endif
        fd = open(tmp_path, oflags, 0600);
        if (fd >= 0) break;
        if (errno != EEXIST) break;
    }
    if (fd < 0) {
        free(freqs_snap);
        return -1;
    }

    bool ok = (ec_write_all_fd(fd, &h, sizeof(h)) == 0);
    if (ok && freqs_snap) {
        ok = (ec_write_all_fd(fd, freqs_snap, (size_t)ec->num_experts_total * sizeof(uint64_t)) == 0);
    }
    free(freqs_snap);
    if (ok && fsync(fd) != 0) ok = false;
    if (close(fd) != 0) ok = false;
    if (!ok || rename(tmp_path, path) != 0) {
        (void)unlink(tmp_path);
        return -1;
    }
    return 0;
}

static void ec_rollback_prefetch_tasks(q4_expert_cache_t *ec,
                                       const ec_io_task_t *tasks,
                                       uint32_t n_tasks) {
    if (!ec || !tasks || n_tasks == 0u) return;
    pthread_mutex_lock(&ec->mu);
    for (uint32_t i = 0u; i < n_tasks; i++) {
        uint32_t sid = tasks[i].slot_id;
        uint8_t is_t2 = (tasks[i].kind == EC_TASK_UFS_TO_T2) ? 1u : 0u;
        /* Remove matching entries from deferred_slots[] */
        for (uint32_t d = 0u; d < ec->deferred_cnt; ) {
            if (ec->deferred_slots[d].is_t2 == is_t2 && ec->deferred_slots[d].slot_id == sid) {
                ec->deferred_slots[d] = ec->deferred_slots[ec->deferred_cnt - 1u];
                ec->deferred_cnt--;
            } else {
                d++;
            }
        }
        if (is_t2) {
            if (sid >= ec->t2_total) continue;
            ec_t2_slot_t *ts = &ec->t2_slots[sid];
            if (ts->in_flight > 0u) ts->in_flight--;
            if (ts->expert_key != EC_INVALID_KEY) {
                if (ec->key_to_t2[ts->expert_key] == sid) {
                    ec->key_to_t2[ts->expert_key] = EC_INVALID_SLOT;
                }
                ec_class_t *tcl = &ec->t2_cls[ts->size_class];
                if (ts->seg == EC_SEG_PROB) t2l_remove(ec->t2_slots, &tcl->prob, sid);
                else if (ts->seg == EC_SEG_PROT) t2l_remove(ec->t2_slots, &tcl->prot, sid);
                ts->seg               = EC_SEG_NONE;
                ts->expert_key        = EC_INVALID_KEY;
                ts->prefetched        = 0u;
                ts->cold_admit        = 0u;
                ts->needs_dmabuf_sync = 0u;
                if (ec->t2_used > 0u) ec->t2_used--;
                if (ts->in_flight == 0u) t2l_push_front(ec->t2_slots, &tcl->free_list, sid);
            }
            if (ec->t2_ready) atomic_store_explicit(&ec->t2_ready[sid], 0u, memory_order_relaxed);
        } else {
            if (sid >= ec->t1_total) continue;
            ec_slot_t *s = &ec->t1_slots[sid];
            if (s->in_flight > 0u) s->in_flight--;
            if (s->expert_key != EC_INVALID_KEY) {
                if (ec->key_to_t1[s->expert_key] == sid) {
                    ec->key_to_t1[s->expert_key] = EC_INVALID_SLOT;
                }
                ec_class_t *cl = &ec->t1_cls[s->size_class];
                if (s->seg == EC_SEG_PROB) t1l_remove(ec->t1_slots, &cl->prob, sid);
                else if (s->seg == EC_SEG_PROT) t1l_remove(ec->t1_slots, &cl->prot, sid);
                s->seg               = EC_SEG_NONE;
                s->expert_key        = EC_INVALID_KEY;
                s->prefetched        = 0u;
                s->cold_admit        = 0u;
                s->needs_dmabuf_sync = 0u;
                if (ec->t1_used > 0u) ec->t1_used--;
                if (s->in_flight == 0u) t1l_push_front(ec->t1_slots, &cl->free_list, sid);
            }
            atomic_store_explicit(&ec->ready_words[sid], 0u, memory_order_relaxed);
        }
    }
    pthread_mutex_unlock(&ec->mu);
}

static void ec_rollback_async_t2_tasks(q4_expert_cache_t *ec,
                                       const ec_io_task_t *t2_tasks,
                                       uint32_t n_t2) {
    if (!ec || !t2_tasks || n_t2 == 0u) return;
    pthread_mutex_lock(&ec->mu);
    for (uint32_t i = 0u; i < n_t2; i++) {
        uint32_t sid = t2_tasks[i].slot_id;
        if (sid >= ec->t2_total) continue;
        ec_t2_slot_t *ts = &ec->t2_slots[sid];
        if (ts->in_flight > 0u) ts->in_flight--;
        if (ts->expert_key != EC_INVALID_KEY) {
            if (ec->key_to_t2[ts->expert_key] == sid) {
                ec->key_to_t2[ts->expert_key] = EC_INVALID_SLOT;
            }
            ec_class_t *tcl = &ec->t2_cls[ts->size_class];
            if (ts->seg == EC_SEG_PROB) t2l_remove(ec->t2_slots, &tcl->prob, sid);
            else if (ts->seg == EC_SEG_PROT) t2l_remove(ec->t2_slots, &tcl->prot, sid);
            ts->seg               = EC_SEG_NONE;
            ts->expert_key        = EC_INVALID_KEY;
            ts->prefetched        = 0u;
            ts->needs_dmabuf_sync = 0u;
            if (ec->t2_used > 0u) ec->t2_used--;
            if (ts->in_flight == 0u) t2l_push_front(ec->t2_slots, &tcl->free_list, sid);
        }
        atomic_store_explicit(&ec->t2_ready[sid], 0u, memory_order_relaxed);
    }
    pthread_mutex_unlock(&ec->mu);
}

static void ec_rollback_sync_preload_tasks(q4_expert_cache_t *ec,
                                           const ec_io_task_t *tasks,
                                           uint32_t n_tasks) {
    if (!ec || !tasks || n_tasks == 0u) return;
    pthread_mutex_lock(&ec->mu);
    for (uint32_t i = 0u; i < n_tasks; i++) {
        uint32_t sid = tasks[i].slot_id;
        if (tasks[i].kind == EC_TASK_UFS_TO_T2) {
            if (sid >= ec->t2_total) continue;
            ec_t2_slot_t *ts = &ec->t2_slots[sid];
            if (ts->expert_key != EC_INVALID_KEY) {
                if (ec->key_to_t2[ts->expert_key] == sid) {
                    ec->key_to_t2[ts->expert_key] = EC_INVALID_SLOT;
                }
                ec_class_t *tcl = &ec->t2_cls[ts->size_class];
                if (ts->seg == EC_SEG_PROB) t2l_remove(ec->t2_slots, &tcl->prob, sid);
                else if (ts->seg == EC_SEG_PROT) t2l_remove(ec->t2_slots, &tcl->prot, sid);
                ts->seg        = EC_SEG_NONE;
                ts->expert_key = EC_INVALID_KEY;
                ts->prefetched = 0u;
                if (ec->t2_used > 0u) ec->t2_used--;
                if (ts->in_flight == 0u) t2l_push_front(ec->t2_slots, &tcl->free_list, sid);
            }
            atomic_store_explicit(&ec->t2_ready[sid], 0u, memory_order_relaxed);
        } else {
            if (sid >= ec->t1_total) continue;
            ec_slot_t *s = &ec->t1_slots[sid];
            if (s->expert_key != EC_INVALID_KEY) {
                if (ec->key_to_t1[s->expert_key] == sid) {
                    ec->key_to_t1[s->expert_key] = EC_INVALID_SLOT;
                }
                ec_class_t *cl = &ec->t1_cls[s->size_class];
                if (s->seg == EC_SEG_PINNED) {
                    if (ec->t1_pinned > 0u) ec->t1_pinned--;
                    if (cl->pinned_slots > 0u) cl->pinned_slots--;
                } else if (s->seg == EC_SEG_PROB) {
                    t1l_remove(ec->t1_slots, &cl->prob, sid);
                } else if (s->seg == EC_SEG_PROT) {
                    t1l_remove(ec->t1_slots, &cl->prot, sid);
                }
                s->seg        = EC_SEG_NONE;
                s->expert_key = EC_INVALID_KEY;
                s->prefetched = 0u;
                if (ec->t1_used > 0u) ec->t1_used--;
                if (s->in_flight == 0u) t1l_push_front(ec->t1_slots, &cl->free_list, sid);
            }
            atomic_store_explicit(&ec->ready_words[sid], 0u, memory_order_relaxed);
        }
    }
    if (ec->sh_hdr) ec->sh_hdr->n_pinned_slots = ec->t1_pinned + ec->t2_pinned;
    pthread_mutex_unlock(&ec->mu);
}

/* #1609: Coalesce DMA_BUF_IOCTL_SYNC across quiescent synchronous preload tasks (1 ioctl per
 * unique touched dmabuf_fd instead of 1 per expert -> 7,916 -> ~14 ioctls on SM8850!), then
 * publish sh_slots + sh_lookup STRICTLY AFTER flush completes & reclaim any failed slots (rw==2u). */
static void ec_preload_flush_and_publish(q4_expert_cache_t *ec,
                                         const ec_io_task_t *tasks,
                                         uint32_t n_tasks,
                                         bool is_profile_preload,
                                         uint32_t *out_ok,
                                         uint32_t *out_err) {
    uint32_t n_ok = 0u, n_err = 0u;

    /* 1. Coalesced DMA_BUF_IOCTL_SYNC outside ec->mu: ONCE per unique dmabuf_fd >= 0 */
    if (ec_need_dmabuf_sync(ec)) {
        int32_t uniq_stack[64];
        int32_t *uniq = uniq_stack;
        uint32_t cap = 64u;
        uint32_t nu = 0u;
        for (uint32_t i = 0u; i < n_tasks; i++) {
            int32_t fd = tasks[i].dmabuf_fd;
            if (fd < 0) continue;
            uint32_t sid = tasks[i].slot_id;
            uint32_t st = (tasks[i].kind == EC_TASK_UFS_TO_T2)
                        ? atomic_load_explicit(&ec->t2_ready[sid], memory_order_acquire)
                        : atomic_load_explicit(&ec->ready_words[sid], memory_order_acquire);
            if (st != 1u) continue;
            bool dup = false;
            for (uint32_t j = 0u; j < nu; j++) {
                if (uniq[j] == fd) { dup = true; break; }
            }
            if (!dup) {
                if (nu == cap) {
                    uint32_t ncap = cap * 2u;
                    int32_t *nb = (uniq == uniq_stack)
                                ? (int32_t *)malloc((size_t)ncap * sizeof(int32_t))
                                : (int32_t *)realloc(uniq, (size_t)ncap * sizeof(int32_t));
                    if (nb) {
                        if (uniq == uniq_stack) memcpy(nb, uniq_stack, (size_t)nu * sizeof(int32_t));
                        uniq = nb;
                        cap  = ncap;
                        uniq[nu++] = fd;
                    } else {
                        ec_dmabuf_flush_write_counted(ec, fd);
                    }
                } else {
                    uniq[nu++] = fd;
                }
            }
        }
        for (uint32_t j = 0u; j < nu; j++) {
            ec_dmabuf_flush_write_counted(ec, uniq[j]);
        }
        if (uniq != uniq_stack) free(uniq);
        ec_arm64_dsb_osh();
    }

    /* 2. Publish shared slot table strictly AFTER coalesced flush & reclaim failed slots (rw == 2u) */
    pthread_mutex_lock(&ec->mu);
    for (uint32_t i = 0u; i < n_tasks; i++) {
        uint32_t sid = tasks[i].slot_id;
        if (tasks[i].kind == EC_TASK_UFS_TO_T2) {
            uint32_t st = atomic_load_explicit(&ec->t2_ready[sid], memory_order_acquire);
            if (st == 1u) {
                n_ok++;
                ec_t2_slot_t *ts = &ec->t2_slots[sid];
                if (ec->sh_slots && ec->t2_mode == Q4_T2_DMA40 &&
                    ec->t1_total + sid < ec->sh_max_slots &&
                    ts->expert_key != EC_INVALID_KEY && ts->dsp_addr != 0ULL) {
                    uint32_t k   = ts->expert_key;
                    uint16_t lid = (uint16_t)(k / ec->experts_per_layer);
                    uint16_t eid = (uint16_t)(k % ec->experts_per_layer);
                    uint32_t sst = (ts->seg == EC_SEG_PINNED) ? Q4_SLOT_PINNED : Q4_SLOT_READY;
                    sync_shared_t2_slot(ec, sid, q4_pack_expert_key(lid, eid),
                                        sst, ec->locs[k].aligned_size, true);
                    ec_arm64_dsb_osh();
                    if (ec->key_to_t1[k] == EC_INVALID_SLOT) {
                        sync_shared_lookup(ec, k, ec->t1_total + sid);
                    }
                }
            } else {
                n_err++;
                ec_t2_slot_t *ts = &ec->t2_slots[sid];
                if (ts->expert_key != EC_INVALID_KEY) {
                    if (ec->key_to_t1[ts->expert_key] == EC_INVALID_SLOT) {
                        sync_shared_lookup(ec, ts->expert_key, Q4_SLOT_INVALID);
                    }
                    sync_shared_t2_slot(ec, sid, 0xFFFFFFFFu, Q4_SLOT_EMPTY, ts->stride_bytes, false);
                    ec->key_to_t2[ts->expert_key] = EC_INVALID_SLOT;
                    ec_class_t *tcl = &ec->t2_cls[ts->size_class];
                    if (ts->seg == EC_SEG_PROB) t2l_remove(ec->t2_slots, &tcl->prob, sid);
                    else if (ts->seg == EC_SEG_PROT) t2l_remove(ec->t2_slots, &tcl->prot, sid);
                    ts->seg = EC_SEG_NONE;
                    ts->expert_key = EC_INVALID_KEY;
                    ts->prefetched = 0;
                    if (ec->t2_used > 0u) ec->t2_used--;
                    if (ts->in_flight == 0u) t2l_push_front(ec->t2_slots, &tcl->free_list, sid);
                }
                atomic_store_explicit(&ec->t2_ready[sid], 0u, memory_order_relaxed);
            }
        } else {
            uint32_t st = atomic_load_explicit(&ec->ready_words[sid], memory_order_acquire);
            if (st == 1u) {
                n_ok++;
                ec_slot_t *s = &ec->t1_slots[sid];
                if (ec->sh_slots && sid < ec->t1_total &&
                    s->expert_key != EC_INVALID_KEY && ec->key_to_t1[s->expert_key] == sid) {
                    uint32_t k   = s->expert_key;
                    uint16_t lid = (uint16_t)(k / ec->experts_per_layer);
                    uint16_t eid = (uint16_t)(k % ec->experts_per_layer);
                    uint32_t sst = (s->seg == EC_SEG_PINNED) ? Q4_SLOT_PINNED : Q4_SLOT_READY;
                    sync_shared_slot(ec, sid, q4_pack_expert_key(lid, eid),
                                     sst, ec->locs[k].aligned_size, true);
                    ec_arm64_dsb_osh();
                    sync_shared_lookup(ec, k, sid);
                }
            } else {
                n_err++;
                ec_slot_t *s = &ec->t1_slots[sid];
                if (s->expert_key != EC_INVALID_KEY) {
                    sync_shared_lookup(ec, s->expert_key, Q4_SLOT_INVALID);
                    sync_shared_slot(ec, sid, 0xFFFFFFFFu, Q4_SLOT_EMPTY, s->stride_bytes, false);
                    ec->key_to_t1[s->expert_key] = EC_INVALID_SLOT;
                    ec_class_t *cl = &ec->t1_cls[s->size_class];
                    if (s->seg == EC_SEG_PINNED) {
                        if (ec->t1_pinned > 0u) ec->t1_pinned--;
                        if (cl->pinned_slots > 0u) cl->pinned_slots--;
                    } else if (s->seg == EC_SEG_PROB) {
                        t1l_remove(ec->t1_slots, &cl->prob, sid);
                    } else if (s->seg == EC_SEG_PROT) {
                        t1l_remove(ec->t1_slots, &cl->prot, sid);
                    }
                    s->seg = EC_SEG_NONE;
                    s->expert_key = EC_INVALID_KEY;
                    s->prefetched = 0;
                    if (ec->t1_used > 0u) ec->t1_used--;
                    if (s->in_flight == 0u) t1l_push_front(ec->t1_slots, &cl->free_list, sid);
                }
                atomic_store_explicit(&ec->ready_words[sid], 0u, memory_order_relaxed);
            }
        }
    }
    if (is_profile_preload && ec->sh_hdr) ec->sh_hdr->n_pinned_slots = ec->t1_pinned + ec->t2_pinned;
    ec_arm64_dsb_osh();
    pthread_mutex_unlock(&ec->mu);

    if (out_ok)  *out_ok  = n_ok;
    if (out_err) *out_err = n_err;
}

int q4_ecache_load_profile_ex(q4_expert_cache_t *ec, const char *path,
                              bool preload_now, double pin_fraction,
                              bool async_t2) {
    if (!ec || !path) return -1;
    const uint32_t n_total = ec->num_experts_total;
    if (n_total == 0u) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;

    uint64_t *freqs = (uint64_t *)calloc(n_total, sizeof(uint64_t));
    if (!freqs) { fclose(f); return -1; }

    q4_profile_header_t h;
    if (fread(&h, sizeof(h), 1, f) == 1 &&
        h.magic == Q4_MAGIC_PROFILE &&
        h.header_bytes == sizeof(q4_profile_header_t)) {
        if (h.n_layers == 0u || h.n_experts != ec->experts_per_layer) {
            free(freqs); fclose(f); return -1;
        }
        uint32_t copy_layers = (h.n_layers < ec->num_layers) ? h.n_layers : ec->num_layers;
        size_t need = (size_t)copy_layers * h.n_experts;
        if (need > n_total || fread(freqs, sizeof(uint64_t), need, f) != need) {
            free(freqs); fclose(f); return -1;
        }
    } else {
        /* Fallback: flat uint32_t[n_layers * n_experts] */
        if (fseek(f, 0, SEEK_SET) != 0) { free(freqs); fclose(f); return -1; }
        uint32_t *tmp32 = (uint32_t *)malloc((size_t)n_total * sizeof(uint32_t));
        if (!tmp32 || fread(tmp32, sizeof(uint32_t), n_total, f) != n_total) {
            free(tmp32); free(freqs); fclose(f); return -1;
        }
        for (uint32_t i = 0; i < n_total; i++) freqs[i] = tmp32[i];
        free(tmp32);
    }
    (void)q4_fadvise_dontneed(fileno(f), 0ULL, 0ULL);
    fclose(f);

    if (pin_fraction < 0.0) pin_fraction = 0.0;
    if (pin_fraction > 0.85) pin_fraction = 0.85;

    pthread_mutex_lock(&ec->mu);
    for (uint32_t i = 0; i < n_total; i++) ec->key_freq[i] = freqs[i];
    pthread_mutex_unlock(&ec->mu);
    if (!preload_now) { free(freqs); return 0; }

    ec_rank_item_t *items = ec_build_ranked_items(ec, freqs, n_total);
    free(freqs);
    if (!items) return -1;

    uint32_t pinnable_t1 = (ec->t1_total > ec->t1_staging_slots) ? (ec->t1_total - ec->t1_staging_slots) : 0u;
    uint32_t max_pin = (uint32_t)((double)pinnable_t1 * pin_fraction);
    if (ec->t1_total > 64 && max_pin > ec->t1_total - 64) max_pin = ec->t1_total - 64;

    /* Bug #1 fix (#133/#134): per-size-class Tier-1 pin cap keeping >= min(4, total_slots)
     * unpinned evictable slots in EVERY class (and >=8 when total_slots >= 16) so small
     * classes (e.g. W4_max 2144 KiB Q8_G64 down_proj, 8 slots) NEVER starve cold misses! */
    uint32_t cls_max_pin[EC_MAX_CLASSES] = {0};
    for (uint32_t c = 0; c < ec->num_classes; c++) {
        const ec_class_t *cl = &ec->t1_cls[c];
        uint32_t cpinnable = (cl->total_slots > cl->staging_slots)
                           ? (cl->total_slots - cl->staging_slots) : 0u;
        uint32_t want = (uint32_t)((double)cpinnable * pin_fraction);
        uint32_t min_res = (cl->total_slots >= 16u) ? 8u
                         : ((cl->total_slots > 4u) ? 4u : cl->total_slots);
        uint32_t cap = (cl->total_slots > min_res) ? (cl->total_slots - min_res) : 0u;
        cls_max_pin[c] = (want < cap) ? want : cap;
    }

    uint32_t total_cap = ec->t1_total + ec->t2_total;
    ec_io_task_t *tasks = total_cap ? (ec_io_task_t *)malloc(total_cap * sizeof(ec_io_task_t)) : NULL;
    ec_io_task_t *t2_async_tasks = (async_t2 && ec->t2_total > 0u)
                                 ? (ec_io_task_t *)malloc(ec->t2_total * sizeof(ec_io_task_t)) : NULL;
    if ((total_cap && !tasks) || (async_t2 && ec->t2_total > 0u && !t2_async_tasks)) {
        free(tasks);
        free(t2_async_tasks);
        free(items);
        return -1;
    }
    uint32_t n_tasks = 0u;
    uint32_t n_t2_async = 0u;

    const double top_freq = (n_total > 0u && items[0].freq > 0ULL)
                          ? (double)items[0].freq : 1.0;
    pthread_mutex_lock(&ec->mu);
    for (uint32_t i = 0; i < n_total && (n_tasks + n_t2_async) < total_cap; i++) {
        uint32_t key = items[i].key;
        if (items[i].freq == 0) break;
        if (ec->key_to_t1[key] != EC_INVALID_SLOT || ec->key_to_t2[key] != EC_INVALID_SLOT) continue;
        uint32_t ci = ec->key_class[key];
        /* #286: exact-fit T1 -> exact-fit T2 -> smallest larger class c > ci in T1 -> T2 */
        int use_tier = 0;
        uint32_t tc = ci;
        if (ec->t1_cls[ci].free_list.count > 0) {
            use_tier = 1; tc = ci;
        } else if (ec->t2_slots && ec->t2_cls[ci].free_list.count > 0) {
            use_tier = 2; tc = ci;
        } else {
            for (uint32_t c = ci + 1u; c < ec->num_classes; c++) {
                if (ec->t1_cls[c].free_list.count > 0) { use_tier = 1; tc = c; break; }
            }
            if (use_tier == 0 && ec->t2_slots) {
                for (uint32_t c = ci + 1u; c < ec->num_classes; c++) {
                    if (ec->t2_cls[c].free_list.count > 0) { use_tier = 2; tc = c; break; }
                }
            }
        }
        /* Seed normalized decay_score in (0, 0.5] so preloaded hot core outranks K>=32 cold admits (0.0) */
        double seed_score = 0.5 * ((double)items[i].freq / top_freq);
        if (ec->key_freq_w[key] < seed_score) ec->key_freq_w[key] = seed_score;

        if (use_tier == 1) {
            /* Hottest -> Tier-1 pinned DSP VA (75.4 GB/s uDMA!) */
            uint32_t sid = t1l_pop_front(ec->t1_slots, &ec->t1_cls[tc].free_list);
            ec_slot_t *s = &ec->t1_slots[sid];
            s->expert_key  = key;
            s->freq        = (items[i].freq > UINT32_MAX) ? UINT32_MAX : (uint32_t)items[i].freq;
            s->decay_score = ec->key_freq_w[key];
            s->cold_admit  = 0u;
            ec->key_to_t1[key] = sid;
            ec->t1_used++;
            bool pin = !s->is_staging &&
                       (ec->t1_pinned < max_pin) &&
                       (ec->t1_cls[tc].pinned_slots < cls_max_pin[tc]);
            if (pin) { s->seg = EC_SEG_PINNED; ec->t1_pinned++; ec->t1_cls[tc].pinned_slots++; }
            else     { s->seg = EC_SEG_PROT; t1l_push_front(ec->t1_slots, &ec->t1_cls[tc].prot, sid); }
            atomic_store_explicit(&ec->ready_words[sid], 0u, memory_order_relaxed);

            ec_io_task_t *tk = &tasks[n_tasks++];
            memset(tk, 0, sizeof(*tk));
            tk->kind              = EC_TASK_UFS_TO_T1;
            tk->defer_dmabuf_sync = 1u; /* #1609: coalesce 1 DMA_BUF_IOCTL_SYNC per unique slab FD */
            tk->slot_id           = sid;
            tk->t2_src_id         = EC_INVALID_SLOT;
            tk->file_offset       = ec->locs[key].file_offset;
            tk->read_bytes        = ec->locs[key].aligned_size;
            tk->dst_ptr           = s->host_ptr;
            tk->dmabuf_fd         = s->dmabuf_fd;
        } else if (use_tier == 2) {
            if (async_t2 && (!t2_async_tasks || !ec_ensure_deferred_cap_locked(ec, 1u))) {
                continue;
            }
            /* Next hottest -> Tier-2 warm host RAM (~55 GB/s promote or async dma40!) */
            uint32_t tid = t2l_pop_front(ec->t2_slots, &ec->t2_cls[tc].free_list);
            ec_t2_slot_t *ts = &ec->t2_slots[tid];
            ts->expert_key  = key;
            ts->freq        = (items[i].freq > UINT32_MAX) ? UINT32_MAX : (uint32_t)items[i].freq;
            ts->decay_score = ec->key_freq_w[key];
            ts->seg         = EC_SEG_PROT;
            t2l_push_front(ec->t2_slots, &ec->t2_cls[tc].prot, tid);
            ec->key_to_t2[key] = tid;
            ec->t2_used++;
            atomic_store_explicit(&ec->t2_ready[tid], 0u, memory_order_relaxed);

            if (async_t2) {
                const bool need_ioctl = ec_need_dmabuf_sync(ec) && (ts->dmabuf_fd >= 0);
                ts->in_flight         = 1u;
                ts->prefetched        = 1u;
                ts->needs_dmabuf_sync = need_ioctl ? 1u : 2u;
                ec_deferred_slot_t *df = &ec->deferred_slots[ec->deferred_cnt++];
                df->is_t2 = 1u; df->slot_id = tid; df->dmabuf_fd = ts->dmabuf_fd;

                ec_io_task_t *tk = &t2_async_tasks[n_t2_async++];
                memset(tk, 0, sizeof(*tk));
                tk->kind              = EC_TASK_UFS_TO_T2;
                tk->is_prefetch       = 1u;
                tk->defer_dmabuf_sync = 1u; /* #1609: coalesced via deferred_slots/flush_deferred_syncs/serve_mailbox */
                tk->slot_id           = tid;
                tk->t2_src_id         = EC_INVALID_SLOT;
                tk->file_offset       = ec->locs[key].file_offset;
                tk->read_bytes        = ec->locs[key].aligned_size;
                tk->dst_ptr           = ts->host_ptr;
                tk->dmabuf_fd         = ts->dmabuf_fd;
            } else {
                ec_io_task_t *tk = &tasks[n_tasks++];
                memset(tk, 0, sizeof(*tk));
                tk->kind              = EC_TASK_UFS_TO_T2;
                tk->defer_dmabuf_sync = 1u; /* #1609: coalesce 1 DMA_BUF_IOCTL_SYNC per unique slab FD */
                tk->slot_id           = tid;
                tk->t2_src_id         = EC_INVALID_SLOT;
                tk->file_offset       = ec->locs[key].file_offset;
                tk->read_bytes        = ec->locs[key].aligned_size;
                tk->dst_ptr           = ts->host_ptr;
                tk->dmabuf_fd         = ts->dmabuf_fd;
            }
        }
    }
    if (ec->sh_hdr) ec->sh_hdr->n_pinned_slots = ec->t1_pinned;
    pthread_mutex_unlock(&ec->mu);
    free(items);

    uint32_t n_ok = 0u, n_err = 0u;
    if (n_tasks > 1) qsort(tasks, n_tasks, sizeof(ec_io_task_t), cmp_task_prio);
    if (n_tasks > 0) {
        if (ec_enqueue_tasks(ec, tasks, n_tasks) != 0) {
            ec_rollback_sync_preload_tasks(ec, tasks, n_tasks);
            ec_rollback_async_t2_tasks(ec, t2_async_tasks, n_t2_async);
            free(tasks);
            free(t2_async_tasks);
            return -1;
        }
        pthread_mutex_lock(&ec->done_mu);
        for (uint32_t i = 0; i < n_tasks; i++) {
            _Atomic uint32_t *rw = (tasks[i].kind == EC_TASK_UFS_TO_T2)
                                   ? &ec->t2_ready[tasks[i].slot_id]
                                   : &ec->ready_words[tasks[i].slot_id];
            while (atomic_load_explicit(rw, memory_order_acquire) == 0u) {
                pthread_cond_wait(&ec->done_cv, &ec->done_mu);
            }
        }
        pthread_mutex_unlock(&ec->done_mu);

        /* #1609: Coalesced unique-FD flush -> publish sh_slots/sh_lookup -> reclaim failed slots */
        ec_preload_flush_and_publish(ec, tasks, n_tasks, true, &n_ok, &n_err);
        if (n_err > 0u) {
            fprintf(stderr, "[q4-npu] WARN: profile preload %u/%u failed (reclaimed failed slots)\n",
                    n_err, n_tasks);
        }
    }
    free(tasks);

    /* #1047 fast resume: enqueue warm Tier-2 preload tasks on background workers and return immediately! */
    if (n_t2_async > 0u && t2_async_tasks) {
        if (n_t2_async > 1u) qsort(t2_async_tasks, n_t2_async, sizeof(ec_io_task_t), cmp_task_prio);
        atomic_fetch_add_explicit(&ec->prefetch_in_flight, n_t2_async, memory_order_acq_rel);
        if (ec_enqueue_tasks(ec, t2_async_tasks, n_t2_async) != 0) {
            atomic_fetch_sub_explicit(&ec->prefetch_in_flight, n_t2_async, memory_order_acq_rel);
            ec_rollback_async_t2_tasks(ec, t2_async_tasks, n_t2_async);
        } else {
            atomic_fetch_add_explicit(&ec->stat_prefetch_issued, n_t2_async, memory_order_relaxed);
        }
    }
    free(t2_async_tasks);
    return (int)n_ok;
}

int q4_ecache_load_profile(q4_expert_cache_t *ec, const char *path,
                           bool preload_now, double pin_fraction) {
    return q4_ecache_load_profile_ex(ec, path, preload_now, pin_fraction, false);
}

static bool ec_can_fit_all_locked(const q4_expert_cache_t *ec) {
    if (!ec || ec->num_experts_total == 0u || ec->num_classes == 0u) return false;
    const bool use_t2_va = (ec->t2_mode == Q4_T2_DMA40) && ec_t2_has_dsp_va_locked(ec);

    uint32_t need[EC_MAX_CLASSES] = {0};
    for (uint32_t k = 0; k < ec->num_experts_total; k++) need[ec->key_class[k]]++;

    uint32_t t2_va_cls[EC_MAX_CLASSES] = {0};
    if (use_t2_va) {
        for (uint32_t tid = 0; tid < ec->t2_total; tid++) {
            if (ec->t2_slots[tid].seg != EC_SEG_DETACHED &&
                ec->t2_slots[tid].dsp_addr != 0ULL) {
                t2_va_cls[ec->t2_slots[tid].size_class]++;
            }
        }
    }

    uint64_t cum_need = 0ULL, cum_cap = 0ULL;
    for (int ci = (int)ec->num_classes - 1; ci >= 0; ci--) {
        cum_need += need[ci];
        cum_cap  += ec->t1_cls[ci].total_slots + (use_t2_va ? t2_va_cls[ci] : 0u);
        if (cum_cap < cum_need) return false;
    }
    return true;
}

bool q4_ecache_can_fit_all(const q4_expert_cache_t *ec) {
    if (!ec) return false;
    q4_expert_cache_t *m = (q4_expert_cache_t *)ec;
    pthread_mutex_lock(&m->mu);
    bool fit = ec_can_fit_all_locked(ec);
    pthread_mutex_unlock(&m->mu);
    return fit;
}

bool q4_ecache_is_all_pinned(const q4_expert_cache_t *ec) {
    if (!ec) return false;
    return atomic_load_explicit(&((q4_expert_cache_t *)ec)->all_pinned_atomic,
                                memory_order_acquire) != 0u;
}

bool q4_ecache_would_fit_all(const q4_expert_cache_t *ec,
                             const q4_rpc_chunk_desc_t *t2_chunks,
                             uint32_t n_t2_chunks) {
    if (!ec || ec->num_experts_total == 0u || ec->num_classes == 0u) return false;
    q4_expert_cache_t *m = (q4_expert_cache_t *)ec;
    pthread_mutex_lock(&m->mu);
    uint32_t need[EC_MAX_CLASSES] = {0};
    for (uint32_t k = 0u; k < ec->num_experts_total; k++) need[ec->key_class[k]]++;
    uint64_t unplaced_b = 0ULL;
    for (uint32_t c = 0u; c < ec->num_classes; c++) {
        uint32_t t1_c = ec->t1_cls[c].total_slots;
        if (need[c] > t1_c) {
            uint64_t st = ec->t2_cls[c].stride_bytes ? (uint64_t)ec->t2_cls[c].stride_bytes
                                                     : (uint64_t)ec->t1_cls[c].stride_bytes;
            unplaced_b += (uint64_t)(need[c] - t1_c) * st;
        }
    }
    pthread_mutex_unlock(&m->mu);
    if (unplaced_b == 0ULL) return true;
    if (!t2_chunks || n_t2_chunks == 0u) return false;
    uint64_t t2_va_b = 0ULL;
    for (uint32_t ch = 0u; ch < n_t2_chunks; ch++) {
        if (t2_chunks[ch].dsp_addr != 0ULL && t2_chunks[ch].size_bytes >= 4096u) {
            t2_va_b += (uint64_t)(t2_chunks[ch].size_bytes & ~((size_t)4095u));
        }
    }
    return (t2_va_b >= unplaced_b);
}

uint32_t q4_ecache_layer_wave_cap(const q4_expert_cache_t *ec, uint32_t layer_id) {
    if (!ec || ec->experts_per_layer == 0u || ec->num_classes == 0u) return 0u;
    if (layer_id >= ec->num_layers) return ec->experts_per_layer;
    q4_expert_cache_t *m = (q4_expert_cache_t *)ec;
    pthread_mutex_lock(&m->mu);
    if (ec->all_experts_pinned) {
        uint32_t epl = ec->experts_per_layer;
        pthread_mutex_unlock(&m->mu);
        return epl;
    }
    const bool use_t2_va = (ec->t2_mode == Q4_T2_DMA40) && ec->t2_slots && ec->t2_total > 0u;
    uint32_t t2_dyn[EC_MAX_CLASSES] = {0};
    if (use_t2_va) {
        for (uint32_t tid = 0u; tid < ec->t2_total; tid++) {
            const ec_t2_slot_t *ts = &ec->t2_slots[tid];
            if (ts->seg != EC_SEG_PINNED && ts->seg != EC_SEG_DETACHED &&
                q4_va_is_ext40(ts->dsp_addr) &&
                ts->size_class < ec->num_classes) {
                t2_dyn[ts->size_class]++;
            }
        }
    }
    uint32_t layer_cnt[EC_MAX_CLASSES] = {0};
    uint32_t layer_pin[EC_MAX_CLASSES] = {0};
    const uint32_t base_k = layer_id * ec->experts_per_layer;
    for (uint32_t e = 0u; e < ec->experts_per_layer; e++) {
        uint32_t k = base_k + e;
        if (k >= ec->num_experts_total) break;
        uint8_t ci = ec->key_class[k];
        if (ci >= ec->num_classes) ci = (uint8_t)(ec->num_classes - 1u);
        layer_cnt[ci]++;
        uint32_t s1 = ec->key_to_t1[k];
        if (s1 < ec->t1_total && ec->t1_slots[s1].seg == EC_SEG_PINNED) {
            layer_pin[ci]++;
            continue;
        }
        if (use_t2_va) {
            uint32_t s2 = ec->key_to_t2[k];
            if (s2 < ec->t2_total && ec->t2_slots[s2].seg == EC_SEG_PINNED &&
                q4_va_is_ext40(ec->t2_slots[s2].dsp_addr)) {
                layer_pin[ci]++;
            }
        }
    }
    uint32_t safe_cap = ec->experts_per_layer;
    uint32_t cum_dyn = 0u;
    uint32_t suf_dyn_need = 0u;
    for (int ci = (int)ec->num_classes - 1; ci >= 0; ci--) {
        uint32_t t1_d = (ec->t1_cls[ci].total_slots > ec->t1_cls[ci].pinned_slots)
                      ? (ec->t1_cls[ci].total_slots - ec->t1_cls[ci].pinned_slots) : 0u;
        cum_dyn += t1_d + t2_dyn[ci];
        uint32_t l_dyn = (layer_cnt[ci] > layer_pin[ci]) ? (layer_cnt[ci] - layer_pin[ci]) : 0u;
        suf_dyn_need += l_dyn;
        if (suf_dyn_need > 0u && cum_dyn < suf_dyn_need) {
            if (cum_dyn < safe_cap) safe_cap = cum_dyn;
        }
    }
    pthread_mutex_unlock(&m->mu);
    return safe_cap;
}

int q4_ecache_preload_all_if_fits_ex(q4_expert_cache_t *ec, bool async_t2) {
    if (!ec) return -1;
    pthread_mutex_lock(&ec->mu);
    if (!ec_can_fit_all_locked(ec)) {
        pthread_mutex_unlock(&ec->mu);
        return 0;
    }
    const bool use_t2_va = (ec->t2_mode == Q4_T2_DMA40) && ec_t2_has_dsp_va_locked(ec);

    uint32_t rem_need[EC_MAX_CLASSES] = {0};
    uint32_t to_load = 0u;
    for (uint32_t k = 0; k < ec->num_experts_total; k++) {
        if (ec->key_to_t1[k] == EC_INVALID_SLOT && ec->key_to_t2[k] == EC_INVALID_SLOT) {
            rem_need[ec->key_class[k]]++;
            to_load++;
        }
    }

    ec_io_task_t *tasks = to_load ? (ec_io_task_t *)malloc(to_load * sizeof(ec_io_task_t)) : NULL;
    ec_io_task_t *t2_async_tasks = (async_t2 && to_load > 0u && use_t2_va)
                                 ? (ec_io_task_t *)malloc(to_load * sizeof(ec_io_task_t)) : NULL;
    if ((to_load && !tasks) || (async_t2 && to_load > 0u && use_t2_va && !t2_async_tasks)) {
        free(tasks);
        free(t2_async_tasks);
        pthread_mutex_unlock(&ec->mu);
        return -1;
    }
    uint32_t n_tasks = 0u;
    uint32_t n_t2_async = 0u;

    uint32_t t2_va_free[EC_MAX_CLASSES] = {0};
    if (use_t2_va) {
        for (uint32_t c = 0u; c < ec->num_classes; c++) {
            for (uint32_t cur = ec->t2_cls[c].free_list.head; cur != EC_INVALID_SLOT;
                 cur = ec->t2_slots[cur].next) {
                if (ec->t2_slots[cur].dsp_addr != 0ULL) t2_va_free[c]++;
            }
        }
    }

    for (uint32_t key = 0; key < ec->num_experts_total; key++) {
        if (ec->key_to_t1[key] != EC_INVALID_SLOT || ec->key_to_t2[key] != EC_INVALID_SLOT) continue;
        uint32_t ci = ec->key_class[key];
        int use_tier = 0;
        uint32_t tc = ci;
        if (ec->t1_cls[ci].free_list.count > 0u) {
            use_tier = 1; tc = ci;
        } else if (use_t2_va && t2_va_free[ci] > 0u) {
            use_tier = 2; tc = ci;
        } else {
            /* Use smallest larger class c > ci with surplus free slots above rem_need[c] */
            for (uint32_t c = ci + 1u; c < ec->num_classes; c++) {
                uint32_t avail_c = ec->t1_cls[c].free_list.count +
                                   (use_t2_va ? t2_va_free[c] : 0u);
                if (avail_c > rem_need[c]) {
                    if (ec->t1_cls[c].free_list.count > 0u) { use_tier = 1; tc = c; break; }
                    if (use_t2_va && t2_va_free[c] > 0u) { use_tier = 2; tc = c; break; }
                }
            }
        }
        if (rem_need[ci] > 0u) rem_need[ci]--;
        if (use_tier == 0) continue;

        if (use_tier == 1) {
            uint32_t sid = t1l_pop_front(ec->t1_slots, &ec->t1_cls[tc].free_list);
            ec_slot_t *s = &ec->t1_slots[sid];
            s->expert_key  = key;
            s->freq        = 1u;
            s->decay_score = 0.5;
            s->cold_admit  = 0u;
            s->seg         = EC_SEG_PROT;
            t1l_push_front(ec->t1_slots, &ec->t1_cls[tc].prot, sid);
            ec->key_to_t1[key] = sid;
            ec->t1_used++;
            atomic_store_explicit(&ec->ready_words[sid], 0u, memory_order_relaxed);

            ec_io_task_t *tk = &tasks[n_tasks++];
            memset(tk, 0, sizeof(*tk));
            tk->kind              = EC_TASK_UFS_TO_T1;
            tk->defer_dmabuf_sync = 1u; /* #1609: coalesce 1 DMA_BUF_IOCTL_SYNC per unique slab FD */
            tk->slot_id           = sid;
            tk->t2_src_id         = EC_INVALID_SLOT;
            tk->file_offset       = ec->locs[key].file_offset;
            tk->read_bytes        = ec->locs[key].aligned_size;
            tk->dst_ptr           = s->host_ptr;
            tk->dmabuf_fd         = s->dmabuf_fd;
        } else {
            if (async_t2 && (!t2_async_tasks || !ec_ensure_deferred_cap_locked(ec, 1u))) {
                continue;
            }
            /* #122: Pick a T2 free slot that actually has dsp_addr != 0ULL (matching ec_can_fit_all_locked). */
            uint32_t tid = EC_INVALID_SLOT;
            for (uint32_t cur = ec->t2_cls[tc].free_list.head; cur != EC_INVALID_SLOT;
                 cur = ec->t2_slots[cur].next) {
                if (ec->t2_slots[cur].dsp_addr != 0ULL) {
                    tid = cur;
                    t2l_remove(ec->t2_slots, &ec->t2_cls[tc].free_list, cur);
                    break;
                }
            }
            if (tid == EC_INVALID_SLOT) continue;
            if (t2_va_free[tc] > 0u) t2_va_free[tc]--;
            ec_t2_slot_t *ts = &ec->t2_slots[tid];
            ts->expert_key  = key;
            ts->freq        = 1u;
            ts->decay_score = 0.5;
            ts->seg         = EC_SEG_PROT;
            t2l_push_front(ec->t2_slots, &ec->t2_cls[tc].prot, tid);
            ec->key_to_t2[key] = tid;
            ec->t2_used++;
            atomic_store_explicit(&ec->t2_ready[tid], 0u, memory_order_relaxed);

            if (async_t2) {
                const bool need_ioctl = ec_need_dmabuf_sync(ec) && (ts->dmabuf_fd >= 0);
                ts->in_flight         = 1u;
                ts->prefetched        = 1u;
                ts->needs_dmabuf_sync = need_ioctl ? 1u : 2u;
                ec_deferred_slot_t *df = &ec->deferred_slots[ec->deferred_cnt++];
                df->is_t2 = 1u; df->slot_id = tid; df->dmabuf_fd = ts->dmabuf_fd;

                ec_io_task_t *tk = &t2_async_tasks[n_t2_async++];
                memset(tk, 0, sizeof(*tk));
                tk->kind              = EC_TASK_UFS_TO_T2;
                tk->is_prefetch       = 1u;
                tk->defer_dmabuf_sync = 1u; /* #1609: coalesced via deferred_slots/flush_deferred_syncs/serve_mailbox */
                tk->slot_id           = tid;
                tk->t2_src_id         = EC_INVALID_SLOT;
                tk->file_offset       = ec->locs[key].file_offset;
                tk->read_bytes        = ec->locs[key].aligned_size;
                tk->dst_ptr           = ts->host_ptr;
                tk->dmabuf_fd         = ts->dmabuf_fd;
            } else {
                ec_io_task_t *tk = &tasks[n_tasks++];
                memset(tk, 0, sizeof(*tk));
                tk->kind              = EC_TASK_UFS_TO_T2;
                tk->defer_dmabuf_sync = 1u; /* #1609: coalesce 1 DMA_BUF_IOCTL_SYNC per unique slab FD */
                tk->slot_id           = tid;
                tk->t2_src_id         = EC_INVALID_SLOT;
                tk->file_offset       = ec->locs[key].file_offset;
                tk->read_bytes        = ec->locs[key].aligned_size;
                tk->dst_ptr           = ts->host_ptr;
                tk->dmabuf_fd         = ts->dmabuf_fd;
            }
        }
    }
    pthread_mutex_unlock(&ec->mu);

    uint32_t n_ok = 0u, n_err = 0u;
    if (n_tasks > 1u) qsort(tasks, n_tasks, sizeof(ec_io_task_t), cmp_task_prio);
    if (n_tasks > 0u) {
        if (ec_enqueue_tasks(ec, tasks, n_tasks) != 0) {
            ec_rollback_sync_preload_tasks(ec, tasks, n_tasks);
            ec_rollback_async_t2_tasks(ec, t2_async_tasks, n_t2_async);
            free(tasks);
            free(t2_async_tasks);
            return -1;
        }
        pthread_mutex_lock(&ec->done_mu);
        for (uint32_t i = 0; i < n_tasks; i++) {
            _Atomic uint32_t *rw = (tasks[i].kind == EC_TASK_UFS_TO_T2)
                                   ? &ec->t2_ready[tasks[i].slot_id]
                                   : &ec->ready_words[tasks[i].slot_id];
            while (atomic_load_explicit(rw, memory_order_acquire) == 0u) {
                pthread_cond_wait(&ec->done_cv, &ec->done_mu);
            }
        }
        pthread_mutex_unlock(&ec->done_mu);

        /* #1609: Coalesced unique-FD flush -> publish sh_slots/sh_lookup -> reclaim failed slots */
        ec_preload_flush_and_publish(ec, tasks, n_tasks, false, &n_ok, &n_err);
    }
    free(tasks);

    if (n_t2_async > 0u && t2_async_tasks) {
        if (n_t2_async > 1u) qsort(t2_async_tasks, n_t2_async, sizeof(ec_io_task_t), cmp_task_prio);
        atomic_fetch_add_explicit(&ec->prefetch_in_flight, n_t2_async, memory_order_acq_rel);
        if (ec_enqueue_tasks(ec, t2_async_tasks, n_t2_async) != 0) {
            atomic_fetch_sub_explicit(&ec->prefetch_in_flight, n_t2_async, memory_order_acq_rel);
            ec_rollback_async_t2_tasks(ec, t2_async_tasks, n_t2_async);
        } else {
            atomic_fetch_add_explicit(&ec->stat_prefetch_issued, n_t2_async, memory_order_relaxed);
        }
        free(t2_async_tasks);
        return (int)n_ok;
    }
    free(t2_async_tasks);

    /* Promote ALL 100%-resident T1+T2 dma40 slots to Q4_SLOT_PINNED (arm21a all_slots_pinned!) */
    pthread_mutex_lock(&ec->mu);
    bool all_ok = (n_err == 0u);
    for (uint32_t k = 0; k < ec->num_experts_total && all_ok; k++) {
        uint32_t s1 = ec->key_to_t1[k];
        if (s1 < ec->t1_total &&
            atomic_load_explicit(&ec->ready_words[s1], memory_order_acquire) == 1u &&
            ec->t1_slots[s1].dsp_addr != 0ULL) {
            continue;
        }
        uint32_t s2 = ec->key_to_t2[k];
        if (use_t2_va && s2 < ec->t2_total &&
            atomic_load_explicit(&ec->t2_ready[s2], memory_order_acquire) == 1u &&
            ec->t2_slots[s2].dsp_addr != 0ULL) {
            continue;
        }
        all_ok = false;
    }
    if (all_ok) {
        for (uint32_t sid = 0; sid < ec->t1_total; sid++) {
            ec_slot_t *s = &ec->t1_slots[sid];
            if (s->expert_key == EC_INVALID_KEY ||
                atomic_load_explicit(&ec->ready_words[sid], memory_order_acquire) != 1u) continue;
            if (s->seg != EC_SEG_PINNED) {
                ec_class_t *cl = &ec->t1_cls[s->size_class];
                if (s->seg == EC_SEG_PROB) t1l_remove(ec->t1_slots, &cl->prob, sid);
                else if (s->seg == EC_SEG_PROT) t1l_remove(ec->t1_slots, &cl->prot, sid);
                s->seg = EC_SEG_PINNED;
                ec->t1_pinned++;
                cl->pinned_slots++;
            }
            if (ec->sh_slots) {
                uint16_t l = (uint16_t)(s->expert_key / ec->experts_per_layer);
                uint16_t e = (uint16_t)(s->expert_key % ec->experts_per_layer);
                sync_shared_slot(ec, sid, q4_pack_expert_key(l, e),
                                 Q4_SLOT_PINNED, s->stride_bytes, false);
                sync_shared_lookup(ec, s->expert_key, sid);
            }
        }
        if (use_t2_va) {
            for (uint32_t tid = 0; tid < ec->t2_total; tid++) {
                ec_t2_slot_t *ts = &ec->t2_slots[tid];
                if (ts->expert_key == EC_INVALID_KEY || ts->dsp_addr == 0ULL ||
                    atomic_load_explicit(&ec->t2_ready[tid], memory_order_acquire) != 1u) continue;
                if (ts->seg != EC_SEG_PINNED) {
                    ec_class_t *tcl = &ec->t2_cls[ts->size_class];
                    if (ts->seg == EC_SEG_PROB) t2l_remove(ec->t2_slots, &tcl->prob, tid);
                    else if (ts->seg == EC_SEG_PROT) t2l_remove(ec->t2_slots, &tcl->prot, tid);
                    ts->seg = EC_SEG_PINNED;
                    ec->t2_pinned++;
                    tcl->pinned_slots++;
                }
                if (ec->sh_slots && ec->t1_total + tid < ec->sh_max_slots) {
                    uint16_t l = (uint16_t)(ts->expert_key / ec->experts_per_layer);
                    uint16_t e = (uint16_t)(ts->expert_key % ec->experts_per_layer);
                    sync_shared_t2_slot(ec, tid, q4_pack_expert_key(l, e),
                                        Q4_SLOT_PINNED, ts->stride_bytes, false);
                    sync_shared_lookup(ec, ts->expert_key, ec->t1_total + tid);
                }
            }
        }
        ec->all_experts_pinned = true;
        atomic_store_explicit(&ec->all_pinned_atomic, 1u, memory_order_release);
        if (ec->sh_hdr && ec->sh_max_slots >= ec->num_experts_total) {
            ec->sh_hdr->n_pinned_slots = ec->sh_max_slots;
            ec_arm64_dsb_osh();
        }
    }
    pthread_mutex_unlock(&ec->mu);
    return (n_err == 0u) ? (int)n_ok : -1;
}

int q4_ecache_preload_all_if_fits(q4_expert_cache_t *ec) {
    return q4_ecache_preload_all_if_fits_ex(ec, false);
}

void q4_ecache_get_stats(const q4_expert_cache_t *ec, q4_expert_cache_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ec) return;
    q4_expert_cache_t *m = (q4_expert_cache_t *)ec;
    pthread_mutex_lock(&m->mu);
    out->total_slots       = ec->t1_total;
    out->used_slots        = ec->t1_used;
    out->pinned_slots      = ec->t1_pinned + ec->t2_pinned;
    out->t2_total_slots    = ec->t2_active_slots;
    out->t2_used_slots     = ec->t2_used;
    out->num_layers        = ec->num_layers;
    out->experts_per_layer = ec->experts_per_layer;
    out->slot_stride_bytes = ec->slot_stride_bytes;
    out->o_direct_active   = ec->o_direct;
    uint64_t eff_t1_hits      = ec->stat_t1_hits;
    uint64_t eff_turn_t1_hits = ec->stat_turn_t1_hits;
    if (ec->sh_hdr) {
        /* #417: DSP increments sh_hdr->total_hits on EVERY layer (incl. 0-miss layers where
         * host serve_mailbox never wakes!). Fold DSP direct hits cleanly without double-counting. */
        uint64_t dsp_hits = __atomic_load_n(&ec->sh_hdr->total_hits, __ATOMIC_ACQUIRE);
        if (dsp_hits > eff_t1_hits) eff_t1_hits = dsp_hits;
        uint64_t dsp_turn_hits = (dsp_hits >= ec->sh_turn_hits_base)
                               ? (dsp_hits - ec->sh_turn_hits_base) : 0ULL;
        if (dsp_turn_hits > eff_turn_t1_hits) eff_turn_t1_hits = dsp_turn_hits;
    }
    out->t1_hits           = eff_t1_hits;
    out->t2_hits           = ec->stat_t2_hits;
    out->total_hits        = eff_t1_hits + ec->stat_t2_hits;
    out->total_misses      = ec->stat_misses;
    out->total_lookups     = out->total_hits + out->total_misses;
    if (ec->stat_lookups > out->total_lookups) out->total_lookups = ec->stat_lookups;
    out->turn_t1_hits      = eff_turn_t1_hits;
    out->turn_t2_hits      = ec->stat_turn_t2_hits;
    out->turn_hits         = eff_turn_t1_hits + ec->stat_turn_t2_hits;
    out->turn_misses       = ec->stat_turn_misses;
    out->turn_lookups      = out->turn_hits + out->turn_misses;
    if (ec->stat_turn_lookups > out->turn_lookups) out->turn_lookups = ec->stat_turn_lookups;
    out->evictions           = ec->stat_evictions;
    out->t2_demotions        = ec->stat_t2_demotions;
    out->prefill_cold_admits = ec->stat_prefill_cold_admits;
    pthread_mutex_unlock(&m->mu);

    out->t2_copy_bytes      = atomic_load_explicit(&ec->stat_t2_copy_bytes, memory_order_relaxed);
    out->t2_copy_ns         = atomic_load_explicit(&ec->stat_t2_copy_ns, memory_order_relaxed);
    out->t2_offload_experts = atomic_load_explicit(&ec->stat_t2_offload_experts, memory_order_relaxed);
    out->t2_offload_bytes   = atomic_load_explicit(&ec->stat_t2_offload_bytes, memory_order_relaxed);
    out->t2_offload_ns      = atomic_load_explicit(&ec->stat_t2_offload_ns, memory_order_relaxed);
    out->t2_dma40_hits      = atomic_load_explicit(&ec->stat_t2_dma40_hits, memory_order_relaxed);
    out->dali_skip_promotions = atomic_load_explicit(&ec->stat_dali_skips, memory_order_relaxed);
    out->t2_gpu_fallbacks   = atomic_load_explicit(&ec->stat_t2_gpu_fallbacks, memory_order_relaxed);
    if (ec->t2_gpu) {
        q4_tier2_gpu_stats_t gs;
        q4_tier2_gpu_get_stats(ec->t2_gpu, &gs);
        out->t2_gpu_calls         = gs.calls;
        out->t2_gpu_experts       = gs.experts;
        out->t2_gpu_bytes         = gs.bytes;
        out->t2_gpu_ns            = gs.time_ns;
        out->t2_gpu_prep_ns       = gs.prep_ns;
        out->t2_gpu_exec_ns       = gs.gpu_ns;
        out->t2_gpu_rb_ns         = gs.rb_ns;
        out->t2_gpu_xslots_total  = gs.xslots_total;
        out->t2_gpu_gu_tasks_total = gs.gu_tasks_total;
        out->t2_gpu_gu_t2_tasks   = gs.gu_t2_tasks;
        out->t2_gpu_fallbacks    += gs.fallbacks;
        out->t2_gpu_rec_replays   = gs.rec_replays;
        out->t2_gpu_active        = true;
        out->t2_gpu_zero_copy     = gs.zero_copy;
        out->t2_gpu_recordable_q  = gs.recordable_queues;
        out->t2_gpu_fitq_dp4a     = gs.fitq_dp4a;
        out->t2_gpu_fitq_sg       = gs.fitq_sg;
        out->t2_gpu_perf_hint     = gs.perf_hint_high;
        out->t2_gpu_prio_hint     = gs.prio_hint_high;
        snprintf(out->t2_gpu_slab_policy, sizeof(out->t2_gpu_slab_policy), "%s",
                 gs.slab_policy[0] ? gs.slab_policy : "none");
        out->t2_gpu_exp_cache_hits   = gs.exp_cache_hits;
        out->t2_gpu_exp_cache_misses = gs.exp_cache_misses;
        out->t2_gpu_prof_enabled     = gs.prof_enabled;
        out->t2_gpu_max_strip        = gs.max_strip;
        memcpy(out->t2_gpu_prof_ns, gs.prof_ns, sizeof(out->t2_gpu_prof_ns));
        out->t2_gpu_prof_submit_ns   = gs.prof_submit_ns;
        out->t2_gpu_prof_gap_ns      = gs.prof_gap_ns;
        snprintf(out->t2_gpu_backend, sizeof(out->t2_gpu_backend), "%s",
                 gs.backend_name[0] ? gs.backend_name : "opencl-3.0");
        out->t2_gpu_hpm_active       = gs.hpm_active;
        out->t2_gpu_hpm_bytes        = gs.hpm_bytes;
        out->t2_gpu_sg_rotate        = gs.sg_rotate;
    }
    if (ec->t2_eng) {
        q4_tier2_stats_t t2s;
        q4_tier2_get_stats(ec->t2_eng, &t2s);
        out->t2_fast_tile32_calls     = t2s.fast_tile32_calls;
        out->t2_fast_legacy_calls     = t2s.fast_legacy_calls;
        out->t2_scalar_fallback_calls = t2s.scalar_fallback_calls;
    }
    out->ufs_bytes_read        = atomic_load_explicit(&ec->stat_ufs_bytes, memory_order_relaxed);
    out->ufs_read_ns           = atomic_load_explicit(&ec->stat_ufs_read_ns, memory_order_relaxed);
    out->miss_wait_ns          = atomic_load_explicit(&ec->stat_miss_wait_ns, memory_order_relaxed);
    out->turn_miss_wait_ns     = atomic_load_explicit(&ec->stat_turn_miss_wait_ns, memory_order_relaxed);
    out->prefetch_issued       = atomic_load_explicit(&ec->stat_prefetch_issued, memory_order_relaxed);
    out->prefetch_hits         = atomic_load_explicit(&ec->stat_prefetch_hits, memory_order_relaxed);
    out->prefetch_skipped_busy = atomic_load_explicit(&ec->stat_prefetch_skipped_busy, memory_order_relaxed);
    out->dmabuf_sync_calls     = atomic_load_explicit(&ec->stat_dmabuf_sync_calls, memory_order_relaxed);
    out->t2_direct_stages      = atomic_load_explicit(&ec->stat_t2_direct_stages, memory_order_relaxed);
    out->exact_prefetches      = atomic_load_explicit(&ec->stat_exact_prefetches, memory_order_relaxed);
    out->hit_rate_pct      = out->total_lookups ? (100.0 * (double)out->total_hits / (double)out->total_lookups) : 0.0;
    out->t1_hit_rate_pct   = out->total_lookups ? (100.0 * (double)out->t1_hits    / (double)out->total_lookups) : 0.0;
    out->t2_hit_rate_pct   = out->total_lookups ? (100.0 * (double)out->t2_hits    / (double)out->total_lookups) : 0.0;
    out->turn_hit_rate_pct = out->turn_lookups  ? (100.0 * (double)out->turn_hits  / (double)out->turn_lookups)  : out->hit_rate_pct;
    out->avg_miss_ms       = out->total_misses  ? (((double)out->ufs_read_ns * 1e-6) / (double)out->total_misses) : 0.0;
}

void q4_ecache_reset_turn_stats(q4_expert_cache_t *ec) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    ec->stat_turn_lookups = ec->stat_turn_t1_hits = ec->stat_turn_t2_hits = ec->stat_turn_misses = 0;
    if (ec->sh_hdr) {
        ec->sh_turn_hits_base   = __atomic_load_n(&ec->sh_hdr->total_hits, __ATOMIC_ACQUIRE);
        ec->sh_turn_misses_base = __atomic_load_n(&ec->sh_hdr->total_misses, __ATOMIC_ACQUIRE);
    }
    pthread_mutex_unlock(&ec->mu);
    atomic_store_explicit(&ec->stat_turn_miss_wait_ns, 0, memory_order_relaxed);
}

uint32_t q4_ecache_total_slots(const q4_expert_cache_t *ec) {
    return ec ? ec->t1_total : 0;
}

uint32_t q4_ecache_shared_slot_count(const q4_expert_cache_t *ec) {
    if (!ec) return 0u;
    q4_expert_cache_t *m = (q4_expert_cache_t *)ec;
    pthread_mutex_lock(&m->mu);
    uint32_t n = ec->t1_total + ec_sh_t2_slots_locked(ec);
    pthread_mutex_unlock(&m->mu);
    return n;
}

void q4_ecache_set_prefetch(q4_expert_cache_t *ec, uint32_t max_per_layer) {
    if (!ec) return;
    if (max_per_layer > 8u) max_per_layer = 8u;
    pthread_mutex_lock(&ec->mu);
    ec->prefetch_max = max_per_layer;
    pthread_mutex_unlock(&ec->mu);
}

uint32_t q4_ecache_get_prefetch(const q4_expert_cache_t *ec) {
    return ec ? ec->prefetch_max : 0u;
}

uint32_t q4_ecache_prefetch_layer(q4_expert_cache_t *ec,
                                  uint32_t target_layer,
                                  const uint16_t *hint_experts,
                                  uint32_t n_hints) {
    if (!ec || target_layer >= ec->num_layers || ec->prefetch_max == 0u) return 0u;

    /* Backpressure: never let speculative prefetch queue behind active demand misses! */
    pthread_mutex_lock(&ec->q_mu);
    size_t qlen = ec->q_count;
    pthread_mutex_unlock(&ec->q_mu);
    if (qlen >= (size_t)ec->num_threads * 2u) {
        atomic_fetch_add_explicit(&ec->stat_prefetch_skipped_busy, 1u, memory_order_relaxed);
        return 0u;
    }

    uint32_t cap = ec->prefetch_max;
    if (cap > 8u) cap = 8u;
    uint16_t chosen[8];
    uint32_t n_ch = 0u;
    uint32_t base_key = target_layer * ec->experts_per_layer;

    pthread_mutex_lock(&ec->mu);
    /* 1. Caller hints first (recent-token history / MTP / DFlash2 lookahead) */
    if (hint_experts) {
        for (uint32_t i = 0; i < n_hints && n_ch < cap; i++) {
            uint16_t eid = hint_experts[i];
            if (eid >= ec->experts_per_layer) continue;
            uint32_t key = base_key + eid;
            if (ec->key_to_t1[key] != EC_INVALID_SLOT || ec->key_to_t2[key] != EC_INVALID_SLOT) continue;
            bool dup = false;
            for (uint32_t j = 0; j < n_ch; j++) if (chosen[j] == eid) { dup = true; break; }
            if (!dup) chosen[n_ch++] = eid;
        }
    }
    /* 2. Fill remaining slots with hottest cold experts by Q4PR/EMA key_freq */
    while (n_ch < cap) {
        uint64_t best_f = 0;
        uint32_t best_e = UINT32_MAX;
        for (uint32_t e = 0; e < ec->experts_per_layer; e++) {
            uint32_t key = base_key + e;
            uint64_t f = ec->key_freq[key];
            if (f <= best_f) continue;
            if (ec->key_to_t1[key] != EC_INVALID_SLOT || ec->key_to_t2[key] != EC_INVALID_SLOT) continue;
            bool dup = false;
            for (uint32_t j = 0; j < n_ch; j++) if (chosen[j] == (uint16_t)e) { dup = true; break; }
            if (!dup) { best_f = f; best_e = e; }
        }
        if (best_e == UINT32_MAX) break;
        chosen[n_ch++] = (uint16_t)best_e;
    }

    ec_io_task_t tasks[8];
    uint32_t n_tasks = 0u;
    for (uint32_t i = 0; i < n_ch; i++) {
        uint16_t eid = chosen[i];
        uint32_t key = base_key + eid;
        uint32_t ci  = ec->key_class[key];
        bool placed  = false;

        /* Prefer FREE Tier-2 host RAM slots first (zero Tier-1 eviction; feeds Path-3 6T NEON!) */
        for (uint32_t c = ci; c < ec->num_classes && !placed; c++) {
            if (ec->t2_cls[c].free_list.count > 0 && ec_ensure_deferred_cap_locked(ec, 1u)) {
                uint32_t tid = t2l_pop_front(ec->t2_slots, &ec->t2_cls[c].free_list);
                ec_t2_slot_t *ts = &ec->t2_slots[tid];
                const bool need_ioctl = ec_need_dmabuf_sync(ec) && (ts->dmabuf_fd >= 0);
                ts->expert_key        = key;
                ts->in_flight         = 1u;
                ts->prefetched        = 1u;
                ts->needs_dmabuf_sync = need_ioctl ? 1u : 2u;
                ts->freq              = (ec->key_freq[key] > 1) ? 2u : 1u;
                ts->decay_score       = ec->key_freq_w[key];
                ts->seg               = EC_SEG_PROB;
                t2l_push_front(ec->t2_slots, &ec->t2_cls[c].prob, tid);
                ec->key_to_t2[key] = tid;
                ec->t2_used++;
                atomic_store_explicit(&ec->t2_ready[tid], 0u, memory_order_relaxed);
                ec_deferred_slot_t *df = &ec->deferred_slots[ec->deferred_cnt++];
                df->is_t2 = 1u; df->slot_id = tid; df->dmabuf_fd = ts->dmabuf_fd;

                ec_io_task_t *tk = &tasks[n_tasks++];
                memset(tk, 0, sizeof(*tk));
                tk->kind              = EC_TASK_UFS_TO_T2;
                tk->is_prefetch       = 1u;
                tk->defer_dmabuf_sync = 1u;
                tk->slot_id           = tid;
                tk->t2_src_id         = EC_INVALID_SLOT;
                tk->file_offset       = ec->locs[key].file_offset;
                tk->read_bytes        = ec->locs[key].aligned_size;
                tk->dst_ptr           = ts->host_ptr;
                tk->dmabuf_fd         = ts->dmabuf_fd;
                placed = true;
            }
        }
        /* Otherwise use FREE Tier-1 staging/dynamic slots only (never evict live Tier-1 hits!) */
        for (uint32_t c = ci; c < ec->num_classes && !placed; c++) {
            if (ec->t1_cls[c].free_list.count > 0 && ec_ensure_deferred_cap_locked(ec, 1u)) {
                uint32_t sid = t1l_pop_front(ec->t1_slots, &ec->t1_cls[c].free_list);
                ec_slot_t *s = &ec->t1_slots[sid];
                const bool need_ioctl = ec_need_dmabuf_sync(ec) && (s->dmabuf_fd >= 0);
                s->expert_key        = key;
                s->in_flight         = 1u;
                s->prefetched        = 1u;
                s->needs_dmabuf_sync = need_ioctl ? 1u : 2u;
                s->freq              = (ec->key_freq[key] > 1) ? 2u : 1u;
                s->decay_score       = ec->key_freq_w[key];
                s->seg               = EC_SEG_PROB;
                t1l_push_front(ec->t1_slots, &ec->t1_cls[c].prob, sid);
                ec->key_to_t1[key] = sid;
                ec->t1_used++;
                atomic_store_explicit(&ec->ready_words[sid], 0u, memory_order_relaxed);
                ec_deferred_slot_t *df = &ec->deferred_slots[ec->deferred_cnt++];
                df->is_t2 = 0u; df->slot_id = sid; df->dmabuf_fd = s->dmabuf_fd;

                ec_io_task_t *tk = &tasks[n_tasks++];
                memset(tk, 0, sizeof(*tk));
                tk->kind              = EC_TASK_UFS_TO_T1;
                tk->is_prefetch       = 1u;
                tk->defer_dmabuf_sync = 1u;
                tk->slot_id           = sid;
                tk->t2_src_id         = EC_INVALID_SLOT;
                tk->file_offset       = ec->locs[key].file_offset;
                tk->read_bytes        = ec->locs[key].aligned_size;
                tk->dst_ptr           = s->host_ptr;
                tk->dmabuf_fd         = s->dmabuf_fd;
                tk->dsp_vaddr         = s->dsp_addr;
                placed = true;
            }
        }
        if (!placed) {
            atomic_fetch_add_explicit(&ec->stat_prefetch_skipped_busy, 1u, memory_order_relaxed);
        }
    }
    pthread_mutex_unlock(&ec->mu);

    if (n_tasks > 0) {
        if (n_tasks > 1) qsort(tasks, n_tasks, sizeof(ec_io_task_t), cmp_task_prio);
        atomic_fetch_add_explicit(&ec->prefetch_in_flight, n_tasks, memory_order_acq_rel);
        if (ec_enqueue_tasks(ec, tasks, n_tasks) != 0) {
            atomic_fetch_sub_explicit(&ec->prefetch_in_flight, n_tasks, memory_order_acq_rel);
            ec_rollback_prefetch_tasks(ec, tasks, n_tasks);
            return 0u;
        }
        atomic_fetch_add_explicit(&ec->stat_prefetch_issued, n_tasks, memory_order_relaxed);
    }
    return n_tasks;
}

static uint32_t ec_flush_deferred_syncs_impl(q4_expert_cache_t *ec, bool force_all);

void q4_ecache_drain_prefetch(q4_expert_cache_t *ec) {
    if (!ec) return;
    pthread_mutex_lock(&ec->done_mu);
    while (atomic_load_explicit(&ec->prefetch_in_flight, memory_order_acquire) > 0u ||
           atomic_load_explicit(&ec->bg_flush_active, memory_order_acquire)) {
        pthread_cond_wait(&ec->done_cv, &ec->done_mu);
    }
    pthread_mutex_unlock(&ec->done_mu);
    (void)ec_flush_deferred_syncs_impl(ec, true);
}

/* #850: Kick ONE background worker DMA_BUF_IOCTL_SYNC flush during the final 2-3 Pass A
 * sub-chunks so the 512 MiB slab flush runs 100% overlapped with NPU Pass A compute!
 * Never touches sh_slots[] or sh_lookup[] (flips needs_dmabuf_sync 1 -> 2 for instant
 * 0.0 ms quiescent publish in before_pass_b!). Returns number of slots queued for bg flush. */
uint32_t q4_ecache_kick_deferred_flush_async(q4_expert_cache_t *ec) {
    if (!ec || !ec_need_dmabuf_sync(ec)) return 0u;
    if (atomic_load_explicit(&ec->bg_flush_active, memory_order_acquire)) return 0u;

    pthread_mutex_lock(&ec->mu);
    if (atomic_load_explicit(&ec->bg_flush_active, memory_order_acquire) ||
        !ec->deferred_slots || ec->deferred_cnt == 0u) {
        pthread_mutex_unlock(&ec->mu);
        return 0u;
    }

    uint32_t n_cand = 0u;
    for (uint32_t i = 0u; i < ec->deferred_cnt; i++) {
        const ec_deferred_slot_t ds = ec->deferred_slots[i];
        if (ds.dmabuf_fd < 0) continue;
        if (ds.is_t2) {
            if (!ec->t2_slots || ds.slot_id >= ec->t2_total) continue;
            const ec_t2_slot_t *ts = &ec->t2_slots[ds.slot_id];
            if (ts->needs_dmabuf_sync == 1u && ts->expert_key != EC_INVALID_KEY &&
                atomic_load_explicit(&ec->t2_ready[ds.slot_id], memory_order_acquire) == 1u) {
                n_cand++;
            }
        } else {
            if (!ec->t1_slots || ds.slot_id >= ec->t1_total) continue;
            const ec_slot_t *s = &ec->t1_slots[ds.slot_id];
            if (s->needs_dmabuf_sync == 1u && s->expert_key != EC_INVALID_KEY &&
                atomic_load_explicit(&ec->ready_words[ds.slot_id], memory_order_acquire) == 1u) {
                n_cand++;
            }
        }
    }
    if (n_cand < 8u) {
        pthread_mutex_unlock(&ec->mu);
        return 0u;
    }
    if (!ec->bg_flush_slots || ec->bg_flush_cap < n_cand) {
        uint32_t nc = ec->bg_flush_cap ? (ec->bg_flush_cap * 2u) : 512u;
        while (nc < n_cand) nc *= 2u;
        ec_deferred_slot_t *nb = (ec_deferred_slot_t *)realloc(
            ec->bg_flush_slots, (size_t)nc * sizeof(ec_deferred_slot_t));
        if (!nb) {
            pthread_mutex_unlock(&ec->mu);
            return 0u;
        }
        ec->bg_flush_slots = nb;
        ec->bg_flush_cap   = nc;
    }

    uint32_t n_snap = 0u;
    uint32_t n_ufd  = 0u;
    for (uint32_t i = 0u; i < ec->deferred_cnt && n_snap < n_cand; i++) {
        const ec_deferred_slot_t ds = ec->deferred_slots[i];
        if (ds.dmabuf_fd < 0) continue;
        bool take = false;
        if (ds.is_t2) {
            if (ec->t2_slots && ds.slot_id < ec->t2_total) {
                ec_t2_slot_t *ts = &ec->t2_slots[ds.slot_id];
                if (ts->needs_dmabuf_sync == 1u && ts->expert_key != EC_INVALID_KEY &&
                    atomic_load_explicit(&ec->t2_ready[ds.slot_id], memory_order_acquire) == 1u) {
                    ts->in_flight++;
                    take = true;
                }
            }
        } else {
            if (ec->t1_slots && ds.slot_id < ec->t1_total) {
                ec_slot_t *s = &ec->t1_slots[ds.slot_id];
                if (s->needs_dmabuf_sync == 1u && s->expert_key != EC_INVALID_KEY &&
                    atomic_load_explicit(&ec->ready_words[ds.slot_id], memory_order_acquire) == 1u) {
                    s->in_flight++;
                    take = true;
                }
            }
        }
        if (take) {
            ec->bg_flush_slots[n_snap++] = ds;
            bool dup = false;
            for (uint32_t j = 0u; j < n_ufd; j++) {
                if (ec->bg_flush_fds[j] == ds.dmabuf_fd) { dup = true; break; }
            }
            if (!dup && n_ufd < Q4_MAX_MEM_REGIONS) {
                ec->bg_flush_fds[n_ufd++] = ds.dmabuf_fd;
            }
        }
    }
    if (n_snap == 0u || n_ufd == 0u) {
        for (uint32_t bi = 0u; bi < n_snap; bi++) {
            const ec_deferred_slot_t ds = ec->bg_flush_slots[bi];
            if (ds.is_t2 && ec->t2_slots[ds.slot_id].in_flight > 0u) ec->t2_slots[ds.slot_id].in_flight--;
            else if (!ds.is_t2 && ec->t1_slots[ds.slot_id].in_flight > 0u) ec->t1_slots[ds.slot_id].in_flight--;
        }
        pthread_mutex_unlock(&ec->mu);
        return 0u;
    }

    ec->bg_flush_cnt  = n_snap;
    ec->bg_flush_nfds = n_ufd;
    atomic_store_explicit(&ec->bg_flush_active, true, memory_order_release);
    pthread_mutex_unlock(&ec->mu);

    ec_io_task_t tk;
    memset(&tk, 0, sizeof(tk));
    tk.kind        = EC_TASK_BG_FLUSH;
    tk.is_prefetch = 1u;
    tk.t2_src_id   = EC_INVALID_SLOT;
    if (ec_enqueue_tasks(ec, &tk, 1u) != 0) {
        pthread_mutex_lock(&ec->mu);
        for (uint32_t bi = 0u; bi < ec->bg_flush_cnt; bi++) {
            const ec_deferred_slot_t ds = ec->bg_flush_slots[bi];
            if (ds.is_t2 && ec->t2_slots[ds.slot_id].in_flight > 0u) ec->t2_slots[ds.slot_id].in_flight--;
            else if (!ds.is_t2 && ec->t1_slots[ds.slot_id].in_flight > 0u) ec->t1_slots[ds.slot_id].in_flight--;
        }
        ec->bg_flush_cnt  = 0u;
        ec->bg_flush_nfds = 0u;
        pthread_mutex_unlock(&ec->mu);
        pthread_mutex_lock(&ec->done_mu);
        atomic_store_explicit(&ec->bg_flush_active, false, memory_order_release);
        pthread_cond_broadcast(&ec->done_cv);
        pthread_mutex_unlock(&ec->done_mu);
        return 0u;
    }
    return n_snap;
}

/* #843/#850: Publish all completed Pass A prefetches at DSP quiescence before OP=17!
 * 1. If a background Pass A slab flush is finishing, wait for it (avoids duplicate 512 MiB ioctl).
 * 2. Immediately publish ALL bg-flushed (needs_dmabuf_sync==2) slots into sh_slots[]+sh_lookup[]
 *    at 0.0 ms (0 ioctls!).
 * 3. When !force_all and >=8 slots are already published, do NOT block OP=17 for 1..7 late
 *    unflushed stragglers — launch OP=17 at 0.0 ms and let serve_mailbox flush them concurrently
 *    while DSP computes the ~95 HMX hits!
 * 4. Otherwise flush unique dirty fds in chunks of <=1024 (NEVER overflows or skips flush!). */
static uint32_t ec_flush_deferred_syncs_impl(q4_expert_cache_t *ec, bool force_all) {
    if (!ec) return 0u;
    if (atomic_load_explicit(&ec->bg_flush_active, memory_order_acquire)) {
        pthread_mutex_lock(&ec->done_mu);
        while (atomic_load_explicit(&ec->bg_flush_active, memory_order_acquire)) {
            pthread_cond_wait(&ec->done_cv, &ec->done_mu);
        }
        pthread_mutex_unlock(&ec->done_mu);
    }

    uint32_t total_published = 0u;
    bool more_unflushed = false;
    do {
        ec_deferred_slot_t unflushed_stack[1024];
        ec_deferred_slot_t *unflushed = unflushed_stack;
        uint32_t unflushed_cap = 1024u;
        int32_t  dirty_fds_stack[1024];
        int32_t *dirty_fds = dirty_fds_stack;
        uint32_t n_unflushed = 0u;
        uint32_t n_fds = 0u;
        uint32_t n_fast_pub = 0u;
        more_unflushed = false;

        pthread_mutex_lock(&ec->mu);
        release_wave_pins_locked(ec, true);
        if (!ec->deferred_slots || ec->deferred_cnt == 0u) {
            pthread_mutex_unlock(&ec->mu);
            break;
        }
        /* #1609: Grow past 1024 stack fast-path so async_t2 preloads (>1024 T2 slots across
         * ~9-14 DMA-BUF slabs) flush every unique dirty dmabuf_fd ONCE instead of ceil(N/1024)x! */
        if (ec->deferred_cnt > unflushed_cap) {
            ec_deferred_slot_t *hu = (ec_deferred_slot_t *)malloc(
                (size_t)ec->deferred_cnt * sizeof(ec_deferred_slot_t));
            int32_t *hf = (int32_t *)malloc((size_t)ec->deferred_cnt * sizeof(int32_t));
            if (hu && hf) {
                unflushed     = hu;
                dirty_fds     = hf;
                unflushed_cap = ec->deferred_cnt;
            } else {
                free(hu);
                free(hf);
            }
        }
        uint32_t keep = 0u;
        for (uint32_t i = 0u; i < ec->deferred_cnt; i++) {
            const ec_deferred_slot_t ds = ec->deferred_slots[i];
            if (ds.is_t2) {
                if (!ec->t2_slots || ds.slot_id >= ec->t2_total) continue;
                ec_t2_slot_t *ts = &ec->t2_slots[ds.slot_id];
                if (ts->needs_dmabuf_sync == 0u || ts->expert_key == EC_INVALID_KEY) continue;
                uint32_t st = atomic_load_explicit(&ec->t2_ready[ds.slot_id], memory_order_acquire);
                if (st == 0u) {
                    ec->deferred_slots[keep++] = ds;
                } else if (st == 1u) {
                    if (ts->needs_dmabuf_sync == 2u || !ec_need_dmabuf_sync(ec) || ds.dmabuf_fd < 0) {
                        ts->needs_dmabuf_sync = 0u;
                        ec_queue_sh_pub_locked(ec, 1u, ds.slot_id);
                        n_fast_pub++;
                    } else if (n_unflushed < unflushed_cap) {
                        ts->in_flight++;
                        unflushed[n_unflushed++] = ds;
                        dirty_fds[n_fds++] = ds.dmabuf_fd;
                    } else {
                        ec->deferred_slots[keep++] = ds;
                        more_unflushed = true;
                    }
                } else {
                    ts->needs_dmabuf_sync = 0u;
                }
            } else {
                if (!ec->t1_slots || ds.slot_id >= ec->t1_total) continue;
                ec_slot_t *s = &ec->t1_slots[ds.slot_id];
                if (s->needs_dmabuf_sync == 0u || s->expert_key == EC_INVALID_KEY) continue;
                uint32_t st = atomic_load_explicit(&ec->ready_words[ds.slot_id], memory_order_acquire);
                if (st == 0u) {
                    ec->deferred_slots[keep++] = ds;
                } else if (st == 1u) {
                    if (s->needs_dmabuf_sync == 2u || !ec_need_dmabuf_sync(ec) || ds.dmabuf_fd < 0) {
                        s->needs_dmabuf_sync = 0u;
                        ec_queue_sh_pub_locked(ec, 0u, ds.slot_id);
                        n_fast_pub++;
                    } else if (n_unflushed < unflushed_cap) {
                        s->in_flight++;
                        unflushed[n_unflushed++] = ds;
                        dirty_fds[n_fds++] = ds.dmabuf_fd;
                    } else {
                        ec->deferred_slots[keep++] = ds;
                        more_unflushed = true;
                    }
                } else {
                    s->needs_dmabuf_sync = 0u;
                }
            }
        }
        ec->deferred_cnt = keep;
        total_published += n_fast_pub;

        /* Zero-stall straggler rule: if >=8 slots already published via bg flush and only 1..7
         * late stragglers remain, hand them to OP=17 overlap instead of stalling main thread! */
        if (!force_all && total_published >= 8u && n_unflushed > 0u && n_unflushed < 8u && !more_unflushed) {
            if (ec_ensure_deferred_cap_locked(ec, n_unflushed)) {
                for (uint32_t ui = 0u; ui < n_unflushed; ui++) {
                    const ec_deferred_slot_t ds = unflushed[ui];
                    if (ds.is_t2 && ec->t2_slots[ds.slot_id].in_flight > 0u) {
                        ec->t2_slots[ds.slot_id].in_flight--;
                    } else if (!ds.is_t2 && ec->t1_slots[ds.slot_id].in_flight > 0u) {
                        ec->t1_slots[ds.slot_id].in_flight--;
                    }
                    ec->deferred_slots[ec->deferred_cnt++] = ds;
                }
                ec_publish_pending_sh_locked(ec);
                pthread_mutex_unlock(&ec->mu);
                if (unflushed != unflushed_stack) { free(unflushed); free(dirty_fds); }
                return total_published;
            }
        }

        if (n_unflushed == 0u) {
            ec_publish_pending_sh_locked(ec);
            pthread_mutex_unlock(&ec->mu);
            if (unflushed != unflushed_stack) { free(unflushed); free(dirty_fds); }
            break;
        }
        pthread_mutex_unlock(&ec->mu);

        if (ec_need_dmabuf_sync(ec) && n_fds > 0u) {
            ec_flush_unique_fds(ec, dirty_fds, n_fds);
        }

        pthread_mutex_lock(&ec->mu);
        for (uint32_t i = 0u; i < n_unflushed; i++) {
            const ec_deferred_slot_t ds = unflushed[i];
            if (ds.is_t2) {
                ec_t2_slot_t *ts = &ec->t2_slots[ds.slot_id];
                ts->needs_dmabuf_sync = 0u;
                ec_queue_sh_pub_locked(ec, 1u, ds.slot_id);
                if (ts->in_flight > 0u) ts->in_flight--;
            } else {
                ec_slot_t *s = &ec->t1_slots[ds.slot_id];
                s->needs_dmabuf_sync = 0u;
                ec_queue_sh_pub_locked(ec, 0u, ds.slot_id);
                if (s->in_flight > 0u) s->in_flight--;
            }
        }
        ec_publish_pending_sh_locked(ec);
        pthread_mutex_unlock(&ec->mu);
        if (unflushed != unflushed_stack) { free(unflushed); free(dirty_fds); }
        total_published += n_unflushed;
    } while (more_unflushed);
    return total_published;
}

uint32_t q4_ecache_flush_deferred_syncs(q4_expert_cache_t *ec) {
    return ec_flush_deferred_syncs_impl(ec, false);
}

/* Scan-resistant non-current-layer T1 cold_admit victim picker for Pass A exact prefetch
 * (0 T2 evictions, 0 synchronous demote_t1_to_t2 copies, never evicts target_layer!). */
static uint32_t pick_t1_cold_victim_other_layer_locked(q4_expert_cache_t *ec,
                                                       uint32_t req_cls,
                                                       uint32_t target_layer) {
    for (uint32_t ci = req_cls; ci < ec->num_classes; ci++) {
        ec_class_t *cl = &ec->t1_cls[ci];
        for (uint32_t cur = cl->prob.tail; cur != EC_INVALID_SLOT; cur = ec->t1_slots[cur].prev) {
            ec_slot_t *s = &ec->t1_slots[cur];
            if (t1_slot_busy_dsp(ec, cur)) continue;
            if (s->expert_key != EC_INVALID_KEY &&
                (s->expert_key / ec->experts_per_layer) == target_layer) continue;
            if (s->cold_admit == 0u && ec->t2_total > 0u) continue;
            t1l_remove(ec->t1_slots, &cl->prob, cur);
            return cur;
        }
    }
    return EC_INVALID_SLOT;
}

/* #843/#850: Wave-13B exact-oracle Pass A sub-chunk async prefetch!
 * Deduplicates router_idx_sub[0..n_ids-1] and asynchronously enqueues non-resident Layer L
 * experts via 8T O_DIRECT UFS directly into free T1 -> free T2 dma40 -> scan-resistant
 * T1 cold_admit slots. Zero premature sh_slots/sh_lookup publication: EVERY prefetched
 * slot is deferred until quiescent before_pass_b / drain_prefetch! */
uint32_t q4_ecache_prefetch_exact_async(q4_expert_cache_t *ec,
                                        uint32_t target_layer,
                                        const uint16_t *expert_ids,
                                        uint32_t n_ids) {
    if (!ec || target_layer >= ec->num_layers || !expert_ids || n_ids == 0u) return 0u;
    if (ec->all_experts_pinned) return 0u;

    uint64_t seen[4] = { 0ULL, 0ULL, 0ULL, 0ULL };
    uint16_t uniq[Q4_MAX_MISSES_PER_LAYER];
    uint32_t n_uniq = 0u;
    for (uint32_t i = 0u; i < n_ids; i++) {
        uint16_t eid = expert_ids[i];
        if (eid >= ec->experts_per_layer || eid >= Q4_MAX_MISSES_PER_LAYER) continue;
        uint64_t bit = 1ULL << (eid & 63u);
        if ((seen[eid >> 6] & bit) == 0ULL) {
            seen[eid >> 6] |= bit;
            uniq[n_uniq++] = eid;
        }
    }
    if (n_uniq == 0u) return 0u;

    ec_io_task_t tasks[Q4_MAX_MISSES_PER_LAYER];
    uint32_t n_tasks = 0u;
    const uint32_t base_key = target_layer * ec->experts_per_layer;
    const bool want_ioctl = ec_need_dmabuf_sync(ec);

    pthread_mutex_lock(&ec->mu);
    for (uint32_t i = 0u; i < n_uniq && n_tasks < Q4_MAX_MISSES_PER_LAYER; i++) {
        uint16_t eid = uniq[i];
        uint32_t key = base_key + (uint32_t)eid;
        if (ec->key_to_t1[key] != EC_INVALID_SLOT) continue;
        if (ec->key_to_t2[key] != EC_INVALID_SLOT) continue;
        if (!ec_ensure_deferred_cap_locked(ec, 1u)) break;

        const uint32_t ci = ec->key_class[key];
        bool placed = false;

        /* Priority 1: Free Tier-1 32-bit VA slot (0 eviction, 0 demote, 75.4 GB/s uDMA) */
        if (ec->t1_cls[ci].free_list.count > 0u) {
            uint32_t sid = t1l_pop_front(ec->t1_slots, &ec->t1_cls[ci].free_list);
            ec_slot_t *s = &ec->t1_slots[sid];
            const bool need_sync = want_ioctl && (s->dmabuf_fd >= 0);
            s->expert_key        = key;
            s->in_flight         = 1u;
            s->prefetched        = 1u;
            s->cold_admit        = (ec->prefill_cold_admit && ec->key_freq_w[key] == 0.0) ? 1u : 0u;
            s->needs_dmabuf_sync = need_sync ? 1u : 2u;
            s->freq              = s->cold_admit ? 0u : ((ec->key_freq[key] > 1) ? 2u : 1u);
            s->decay_score       = s->cold_admit ? 0.0 : ec->key_freq_w[key];
            s->seg               = EC_SEG_PROB;
            if (s->cold_admit) t1l_push_back(ec->t1_slots, &ec->t1_cls[ci].prob, sid);
            else               t1l_push_front(ec->t1_slots, &ec->t1_cls[ci].prob, sid);
            ec->key_to_t1[key] = sid;
            ec->t1_used++;
            atomic_store_explicit(&ec->ready_words[sid], 0u, memory_order_relaxed);
            ec_deferred_slot_t *df = &ec->deferred_slots[ec->deferred_cnt++];
            df->is_t2 = 0u; df->slot_id = sid; df->dmabuf_fd = s->dmabuf_fd;

            ec_io_task_t *tk = &tasks[n_tasks++];
            memset(tk, 0, sizeof(*tk));
            tk->kind              = EC_TASK_UFS_TO_T1;
            tk->is_prefetch       = 1u;
            tk->defer_dmabuf_sync = 1u;
            tk->slot_id           = sid;
            tk->t2_src_id         = EC_INVALID_SLOT;
            tk->file_offset       = ec->locs[key].file_offset;
            tk->read_bytes        = ec->locs[key].aligned_size;
            tk->dst_ptr           = s->host_ptr;
            tk->dmabuf_fd         = s->dmabuf_fd;
            tk->dsp_vaddr         = s->dsp_addr;
            placed = true;
        }

        /* Priority 2: Free 40-bit VA Tier-2 dma40 slot (0 T1 eviction, 0 1T demote copy!) */
        if (!placed && ec->t2_mode == Q4_T2_DMA40) {
            ec_io_task_t tk;
            uint32_t tid = EC_INVALID_SLOT;
            if (stage_into_t2_dma40_locked(ec, target_layer, eid, key, &tk, &tid,
                                           true, ec->prefill_cold_admit, true, true, false) == 0) {
                ec_deferred_slot_t *df = &ec->deferred_slots[ec->deferred_cnt++];
                df->is_t2 = 1u; df->slot_id = tid; df->dmabuf_fd = tk.dmabuf_fd;
                tasks[n_tasks++] = tk;
                placed = true;
            }
        }

        /* Priority 3: Both free lists empty (>5.8 GiB real prompt) -> scan-resistant recycle
         * of a non-current-layer T1 cold_admit slot (0 demote copies, 0 T2 evictions!). */
        if (!placed) {
            uint32_t sid = pick_t1_cold_victim_other_layer_locked(ec, ci, target_layer);
            if (sid != EC_INVALID_SLOT) {
                ec_slot_t *s = &ec->t1_slots[sid];
                if (s->expert_key != EC_INVALID_KEY) {
                    uint32_t old_k = s->expert_key;
                    sync_shared_lookup(ec, old_k, Q4_SLOT_INVALID);
                    ec_arm64_dsb_osh();
                    ec->key_to_t1[old_k] = EC_INVALID_SLOT;
                    ec->stat_evictions++;
                } else {
                    ec->t1_used++;
                }
                const bool need_sync = want_ioctl && (s->dmabuf_fd >= 0);
                s->expert_key        = key;
                s->in_flight         = 1u;
                s->prefetched        = 1u;
                s->cold_admit        = 1u;
                s->needs_dmabuf_sync = need_sync ? 1u : 2u;
                s->freq              = 0u;
                s->decay_score       = 0.0;
                s->seg               = EC_SEG_PROB;
                t1l_push_back(ec->t1_slots, &ec->t1_cls[s->size_class].prob, sid);
                ec->key_to_t1[key] = sid;
                atomic_store_explicit(&ec->ready_words[sid], 0u, memory_order_relaxed);
                ec_deferred_slot_t *df = &ec->deferred_slots[ec->deferred_cnt++];
                df->is_t2 = 0u; df->slot_id = sid; df->dmabuf_fd = s->dmabuf_fd;

                ec_io_task_t *tk = &tasks[n_tasks++];
                memset(tk, 0, sizeof(*tk));
                tk->kind              = EC_TASK_UFS_TO_T1;
                tk->is_prefetch       = 1u;
                tk->defer_dmabuf_sync = 1u;
                tk->slot_id           = sid;
                tk->t2_src_id         = EC_INVALID_SLOT;
                tk->file_offset       = ec->locs[key].file_offset;
                tk->read_bytes        = ec->locs[key].aligned_size;
                tk->dst_ptr           = s->host_ptr;
                tk->dmabuf_fd         = s->dmabuf_fd;
                tk->dsp_vaddr         = s->dsp_addr;
                placed = true;
            }
        }
        (void)placed;
    }
    pthread_mutex_unlock(&ec->mu);

    if (n_tasks > 0u) {
        if (n_tasks > 1u) qsort(tasks, n_tasks, sizeof(ec_io_task_t), cmp_task_prio);
        atomic_fetch_add_explicit(&ec->prefetch_in_flight, n_tasks, memory_order_acq_rel);
        if (ec_enqueue_tasks(ec, tasks, n_tasks) != 0) {
            atomic_fetch_sub_explicit(&ec->prefetch_in_flight, n_tasks, memory_order_acq_rel);
            ec_rollback_prefetch_tasks(ec, tasks, n_tasks);
            return 0u;
        }
        atomic_fetch_add_explicit(&ec->stat_prefetch_issued, n_tasks, memory_order_relaxed);
        atomic_fetch_add_explicit(&ec->stat_exact_prefetches, n_tasks, memory_order_relaxed);
    }
    return n_tasks;
}

double q4_ecache_zero_miss_tps(uint64_t gen_tokens, double decode_s, uint64_t miss_wait_ns) {
    if (gen_tokens == 0 || decode_s <= 0.0) return 0.0;
    double miss_s = (double)miss_wait_ns * 1e-9;
    double net_s = decode_s - miss_s;
    if (net_s < 1e-4) net_s = decode_s;
    return (double)gen_tokens / net_s;
}

uint32_t q4_ecache_query_t2_fitq_layer(q4_expert_cache_t *ec,
                                       uint32_t layer,
                                       const q4_expert_desc_t *expert_dir,
                                       uint32_t n_experts,
                                       q4_ecache_t2_gpu_info_t *out_info) {
    if (!out_info || n_experts == 0u) return 0u;
    memset(out_info, 0, (size_t)n_experts * sizeof(*out_info));
    if (!ec || layer >= ec->num_layers || ec->t2_mode != Q4_T2_DMA40 ||
        ec->t2_total == 0u || !ec->t2_slots || !ec->t2_ready ||
        !ec->key_to_t1 || !ec->key_to_t2) {
        return 0u;
    }

    const uint32_t lim = (n_experts < ec->experts_per_layer) ? n_experts : ec->experts_per_layer;
    const uint32_t base_key = layer * ec->experts_per_layer;
    uint32_t found = 0u;

    pthread_mutex_lock(&ec->mu);
    for (uint32_t e = 0u; e < lim; e++) {
        const uint32_t key = base_key + e;
        if (key >= ec->num_experts_total) break;
        if (ec->key_to_t1[key] != EC_INVALID_SLOT) continue;
        const uint32_t tid = ec->key_to_t2[key];
        if (tid == EC_INVALID_SLOT || tid >= ec->t2_total) continue;
        const ec_t2_slot_t *ts = &ec->t2_slots[tid];
        if (ts->expert_key != key || ts->in_flight != 0u ||
            ts->needs_dmabuf_sync != 0u || ts->dmabuf_fd < 0 || !ts->host_ptr) {
            continue;
        }
        if (atomic_load_explicit(&ec->t2_ready[tid], memory_order_acquire) != 1u) continue;
        if (expert_dir && expert_dir[key].layout_mode != Q4_LAYOUT_HVX_FITQ32) continue;
        out_info[e].t2_slot_id  = tid;
        out_info[e].weights_ptr = ts->host_ptr;
        out_info[e].eligible    = true;
        found++;
    }
    pthread_mutex_unlock(&ec->mu);
    return found;
}

void q4_ecache_pin_t2_slots(q4_expert_cache_t *ec, const uint32_t *t2_ids, uint32_t n_ids) {
    if (!ec || !t2_ids || n_ids == 0u || !ec->t2_slots || ec->t2_total == 0u) return;
    pthread_mutex_lock(&ec->mu);
    for (uint32_t i = 0u; i < n_ids; i++) {
        uint32_t tid = t2_ids[i];
        if (tid < ec->t2_total) {
            ec->t2_slots[tid].in_flight++;
        }
    }
    pthread_mutex_unlock(&ec->mu);
}

void q4_ecache_unpin_t2_slots(q4_expert_cache_t *ec, const uint32_t *t2_ids, uint32_t n_ids) {
    if (!ec || !t2_ids || n_ids == 0u || !ec->t2_slots || ec->t2_total == 0u) return;
    pthread_mutex_lock(&ec->mu);
    for (uint32_t i = 0u; i < n_ids; i++) {
        uint32_t tid = t2_ids[i];
        if (tid < ec->t2_total && ec->t2_slots[tid].in_flight > 0u) {
            ec->t2_slots[tid].in_flight--;
        }
    }
    pthread_mutex_unlock(&ec->mu);
}

void q4_ecache_set_gpu_iocoherent(q4_expert_cache_t *ec, bool iocoh) {
    if (!ec) return;
    atomic_store_explicit(&ec->t2_gpu_iocoherent, iocoh, memory_order_release);
}

/* ============================================================================
 * Engine v1.3.0 (#963/#965): Disjoint 6-Slot Non-Evicting dma40 Staging Ring,
 * 2-Lane Priority Queue, Lock-Free Atomic CAS & Uncached D0.5 Mailbox Poll
 * ============================================================================ */

uint32_t q4_ecache_attach_d05_staging(q4_expert_cache_t *ec,
                                      const q4_rpc_chunk_desc_t *stg_chunk) {
    if (!ec || !stg_chunk || !stg_chunk->host_ptr || stg_chunk->dsp_addr == 0ULL ||
        stg_chunk->size_bytes < 4096u) {
        return 0u;
    }
    /* Compute minimum uniform stride covering max expert size (up to Q4_D05_STAGING_MAX_STRIDE) */
    uint32_t max_exp_sz = 4096u;
    for (uint32_t k = 0u; k < ec->num_experts_total; k++) {
        if (ec->locs[k].aligned_size > max_exp_sz) {
            max_exp_sz = ec->locs[k].aligned_size;
        }
    }
    uint32_t stg_stride = (uint32_t)q4_align_up_u64(max_exp_sz, 4096u);
    if (stg_stride < ec->slot_stride_bytes && ec->num_classes == 1u && ec->slot_stride_bytes > 0u) {
        stg_stride = ec->slot_stride_bytes;
    }
    size_t mis = (size_t)((uintptr_t)stg_chunk->host_ptr & 4095u);
    size_t off = mis ? (4096u - mis) : 0u;
    if (off >= stg_chunk->size_bytes) return 0u;

    /* #1038: Build exact-class staging strides so multi-class models (e.g. V5-A t2/t3/t4)
     * achieve O(1) zero-copy backing swaps across ALL size classes (not just t4!) while
     * single-class models (V4 / unit tests) keep uniform max-stride slots! */
    uint32_t slot_strides[Q4_D05_STAGING_SLOTS];
    uint32_t want_slots = 0u;
    if (ec->num_classes > 1u) {
        uint32_t nc = (ec->num_classes <= Q4_D05_STAGING_SLOTS) ? ec->num_classes : Q4_D05_STAGING_SLOTS;
        uint32_t per_c = Q4_D05_STAGING_SLOTS / nc;
        uint32_t rem_c = Q4_D05_STAGING_SLOTS - per_c * nc;
        for (uint32_t c = 0u; c < nc; c++) {
            uint32_t cnt = per_c + ((c + 1u == nc) ? rem_c : 0u);
            uint32_t cs_b = ec->t2_cls[c].stride_bytes ? ec->t2_cls[c].stride_bytes : ec->t1_cls[c].stride_bytes;
            if (cs_b == 0u) cs_b = stg_stride;
            cs_b = (uint32_t)q4_align_up_u64(cs_b, 4096u);
            for (uint32_t j = 0u; j < cnt && want_slots < Q4_D05_STAGING_SLOTS; j++) {
                slot_strides[want_slots++] = cs_b;
            }
        }
    } else {
        for (uint32_t g = 0u; g < Q4_D05_STAGING_SLOTS; g++) {
            slot_strides[want_slots++] = stg_stride;
        }
    }

    size_t cur_off = off;
    uint32_t n_fit = 0u;
    size_t slot_offs[Q4_D05_STAGING_SLOTS];
    for (uint32_t g = 0u; g < want_slots; g++) {
        if (cur_off + slot_strides[g] > stg_chunk->size_bytes) break;
        slot_offs[n_fit]    = cur_off;
        slot_strides[n_fit] = slot_strides[g];
        cur_off += slot_strides[g];
        n_fit++;
    }
    if (n_fit == 0u) return 0u;

    pthread_mutex_lock(&ec->mu);
    ec->d05_stg_count  = n_fit;
    ec->d05_stg_stride = stg_stride;
    atomic_store_explicit(&ec->d05_active_slots, 0u, memory_order_release);
    for (uint32_t g = 0u; g < n_fit; g++) {
        ec_d05_stg_slot_t *s = &ec->d05_stg[g];
        s->slot_id      = g;
        s->region_id    = stg_chunk->region_id;
        s->dmabuf_fd    = stg_chunk->dmabuf_fd;
        s->stride_bytes = slot_strides[g];
        s->host_ptr     = stg_chunk->host_ptr + slot_offs[g];
        s->dsp_addr     = stg_chunk->dsp_addr + (uint64_t)slot_offs[g];
        s->expert_key   = EC_INVALID_KEY;
        s->layer_id     = 0u;
        s->read_bytes   = 0u;
        s->synced_ok    = 0u;
        atomic_init(&s->state_gen, ec_stg_pack(1u, EC_STG_FREE));
        atomic_init(&s->expire_flag, 0u);
    }
    /* P0-1: If D0.5 staging was tail-carved from an attached T2 DMA-BUF chunk (same fd),
     * extend that chunk's backing_size_bytes to cover the full [dsp_addr, stg_end) VA span
     * so emergency min_base_chunks==0 shrink/quarantine protects & accounts the entire slab! */
    if (stg_chunk->dmabuf_fd >= 0) {
        for (uint32_t ch = 0u; ch < ec->n_t2_chunks; ch++) {
            ec_t2_chunk_t *ck = &ec->t2_chunks[ch];
            if (ck->desc.dmabuf_fd == stg_chunk->dmabuf_fd &&
                stg_chunk->dsp_addr >= ck->desc.dsp_addr) {
                const uint64_t end_off = (stg_chunk->dsp_addr - ck->desc.dsp_addr) +
                                         (uint64_t)stg_chunk->size_bytes;
                if (end_off > (uint64_t)ck->backing_size_bytes && end_off <= (uint64_t)SIZE_MAX) {
                    ck->backing_size_bytes = (size_t)end_off;
                }
                break;
            }
        }
    }
    pthread_mutex_unlock(&ec->mu);
    return n_fit;
}

uint32_t q4_ecache_d05_staging_count(const q4_expert_cache_t *ec) {
    return ec ? ec->d05_stg_count : 0u;
}

void q4_ecache_d05_get_resident_mask(q4_expert_cache_t *ec,
                                     uint32_t layer,
                                     uint8_t out_mask256[256]) {
    if (!out_mask256) return;
    memset(out_mask256, 0, 256u);
    if (!ec || layer >= ec->num_layers) return;
    const uint32_t base = layer * ec->experts_per_layer;
    const uint32_t lim  = (ec->experts_per_layer < 256u) ? ec->experts_per_layer : 256u;
    pthread_mutex_lock(&ec->mu);
    for (uint32_t e = 0u; e < lim; e++) {
        uint32_t key = base + e;
        if (key >= ec->num_experts_total) break;
        if (ec->key_to_t1[key] != EC_INVALID_SLOT || ec->key_to_t2[key] != EC_INVALID_SLOT) {
            out_mask256[e] = 1u;
        }
    }
    pthread_mutex_unlock(&ec->mu);
}

uint32_t q4_ecache_d05_enqueue(q4_expert_cache_t *ec,
                               uint32_t target_layer,
                               const uint16_t *expert_ids,
                               uint32_t n_ids) {
    if (!ec || ec->d05_stg_count == 0u || !expert_ids || n_ids == 0u) return 0u;
    if (target_layer >= ec->num_layers || ec->all_experts_pinned) return 0u;

    ec_io_task_t tasks[Q4_D05_STAGING_SLOTS];
    uint32_t n_tasks = 0u;
    const uint32_t base = target_layer * ec->experts_per_layer;

    pthread_mutex_lock(&ec->mu);
    /* EG-B4 (#1655): Expire/cancel stale staging slots from prior layers (e.g. a 100%-hit layer
     * that never triggered miss_mb!) so staging slots never leak or bloat UFS queue depth. */
    if (atomic_load_explicit(&ec->d05_active_slots, memory_order_acquire) > 0u) {
        for (uint32_t g = 0u; g < ec->d05_stg_count; g++) {
            ec_d05_stg_slot_t *s = &ec->d05_stg[g];
            uint64_t sg  = atomic_load_explicit(&s->state_gen, memory_order_acquire);
            uint32_t gen = ec_stg_gen(sg);
            uint32_t sst = ec_stg_state(sg);
            if (sst == EC_STG_FREE || s->expert_key == EC_INVALID_KEY) continue;
            if (s->layer_id == target_layer) continue;
            if (sst == EC_STG_PENDING) {
                uint64_t exp = sg;
                if (atomic_compare_exchange_strong_explicit(
                        &s->state_gen, &exp, ec_stg_pack(gen, EC_STG_CANCELLED),
                        memory_order_acq_rel, memory_order_acquire)) {
                    s->expert_key = EC_INVALID_KEY;
                    s->synced_ok  = 0u;
                    atomic_store_explicit(&s->state_gen, ec_stg_pack(gen, EC_STG_FREE), memory_order_release);
                    atomic_fetch_sub_explicit(&ec->d05_active_slots, 1u, memory_order_acq_rel);
                    atomic_fetch_add_explicit(&ec->stat_d05_cancelled, 1ULL, memory_order_relaxed);
                    continue;
                }
                sst = ec_stg_state(exp);
            }
            if (sst == EC_STG_READY) {
                s->expert_key = EC_INVALID_KEY;
                s->synced_ok  = 0u;
                atomic_store_explicit(&s->state_gen, ec_stg_pack(gen, EC_STG_FREE), memory_order_release);
                atomic_fetch_sub_explicit(&ec->d05_active_slots, 1u, memory_order_acq_rel);
                atomic_fetch_add_explicit(&ec->stat_d05_expired, 1ULL, memory_order_relaxed);
            } else if (sst == EC_STG_READING) {
                if (atomic_exchange_explicit(&s->expire_flag, 1u, memory_order_acq_rel) == 0u) {
                    atomic_fetch_add_explicit(&ec->stat_d05_expired, 1ULL, memory_order_relaxed);
                }
            }
        }
    }
    for (uint32_t i = 0u; i < n_ids && n_tasks < ec->d05_stg_count; i++) {
        uint16_t eid = expert_ids[i];
        if (eid >= ec->experts_per_layer) continue;
        uint32_t key = base + (uint32_t)eid;
        if (key >= ec->num_experts_total) continue;
        if (ec->key_to_t1[key] != EC_INVALID_SLOT || ec->key_to_t2[key] != EC_INVALID_SLOT) {
            continue; /* Already resident in T1/T2 SLRU! */
        }
        uint32_t need_sz = ec->locs[key].aligned_size;
        if (need_sz == 0u) continue;

        /* Deduplicate against active staging slots & pick best-fit smallest FREE slot (#1038) */
        bool dup = false;
        uint32_t free_g = EC_INVALID_SLOT;
        for (uint32_t g = 0u; g < ec->d05_stg_count; g++) {
            ec_d05_stg_slot_t *s = &ec->d05_stg[g];
            uint32_t sst = ec_stg_state(atomic_load_explicit(&s->state_gen, memory_order_acquire));
            if (sst != EC_STG_FREE && s->expert_key == key) {
                dup = true;
                break;
            }
            if (sst == EC_STG_FREE && s->stride_bytes >= need_sz) {
                if (free_g == EC_INVALID_SLOT || s->stride_bytes < ec->d05_stg[free_g].stride_bytes) {
                    free_g = g;
                }
            }
        }
        if (dup || free_g == EC_INVALID_SLOT) continue;

        ec_d05_stg_slot_t *stg = &ec->d05_stg[free_g];
        uint32_t old_gen = ec_stg_gen(atomic_load_explicit(&stg->state_gen, memory_order_relaxed));
        uint32_t new_gen = (old_gen + 1u) ? (old_gen + 1u) : 1u;
        stg->expert_key = key;
        stg->layer_id   = target_layer;
        stg->read_bytes = need_sz;
        stg->synced_ok  = 0u;
        atomic_store_explicit(&stg->expire_flag, 0u, memory_order_relaxed);
        atomic_store_explicit(&stg->state_gen, ec_stg_pack(new_gen, EC_STG_PENDING), memory_order_release);
        atomic_fetch_add_explicit(&ec->d05_active_slots, 1u, memory_order_acq_rel);

        ec_io_task_t *tk = &tasks[n_tasks++];
        memset(tk, 0, sizeof(*tk));
        tk->kind        = EC_TASK_UFS_TO_STG;
        tk->is_prefetch = 1u;
        tk->slot_id     = free_g;
        tk->t2_src_id   = EC_INVALID_SLOT;
        tk->file_offset = ec->locs[key].file_offset;
        tk->read_bytes  = need_sz;
        tk->dst_ptr     = stg->host_ptr;
        tk->dmabuf_fd   = stg->dmabuf_fd;
        tk->dsp_vaddr   = stg->dsp_addr;
        tk->stg_gen     = new_gen;
    }
    pthread_mutex_unlock(&ec->mu);

    if (n_tasks > 0u) {
        if (n_tasks > 1u) qsort(tasks, n_tasks, sizeof(ec_io_task_t), cmp_task_prio);
        if (ec_enqueue_prefetch_tasks(ec, tasks, n_tasks) != 0) {
            /* Rollback slots cleanly on OOM */
            pthread_mutex_lock(&ec->mu);
            for (uint32_t i = 0u; i < n_tasks; i++) {
                ec_d05_stg_slot_t *stg = &ec->d05_stg[tasks[i].slot_id];
                uint64_t exp = ec_stg_pack(tasks[i].stg_gen, EC_STG_PENDING);
                if (atomic_compare_exchange_strong_explicit(
                        &stg->state_gen, &exp, ec_stg_pack(tasks[i].stg_gen, EC_STG_FREE),
                        memory_order_acq_rel, memory_order_acquire)) {
                    stg->expert_key = EC_INVALID_KEY;
                    stg->synced_ok  = 0u;
                    atomic_fetch_sub_explicit(&ec->d05_active_slots, 1u, memory_order_acq_rel);
                }
            }
            pthread_mutex_unlock(&ec->mu);
            return 0u;
        }
        atomic_fetch_add_explicit(&ec->stat_d05_enqueued, (uint64_t)n_tasks, memory_order_relaxed);
    }
    return n_tasks;
}

void q4_ecache_d05_cancel_all(q4_expert_cache_t *ec) {
    if (!ec || ec->d05_stg_count == 0u) return;
    if (atomic_load_explicit(&ec->d05_active_slots, memory_order_acquire) == 0u) return;
    pthread_mutex_lock(&ec->mu);
    for (uint32_t g = 0u; g < ec->d05_stg_count; g++) {
        ec_d05_stg_slot_t *stg = &ec->d05_stg[g];
        uint64_t sg  = atomic_load_explicit(&stg->state_gen, memory_order_acquire);
        uint32_t gen = ec_stg_gen(sg);
        uint32_t sst = ec_stg_state(sg);
        if (sst == EC_STG_FREE) continue;
        if (sst == EC_STG_PENDING) {
            uint64_t exp = sg;
            if (atomic_compare_exchange_strong_explicit(
                    &stg->state_gen, &exp, ec_stg_pack(gen, EC_STG_CANCELLED),
                    memory_order_acq_rel, memory_order_acquire)) {
                stg->expert_key = EC_INVALID_KEY;
                stg->synced_ok  = 0u;
                atomic_store_explicit(&stg->state_gen, ec_stg_pack(gen, EC_STG_FREE), memory_order_release);
                atomic_fetch_sub_explicit(&ec->d05_active_slots, 1u, memory_order_acq_rel);
                atomic_fetch_add_explicit(&ec->stat_d05_cancelled, 1ULL, memory_order_relaxed);
                continue;
            }
            sst = ec_stg_state(exp);
        }
        if (sst == EC_STG_READY) {
            stg->expert_key = EC_INVALID_KEY;
            stg->synced_ok  = 0u;
            atomic_store_explicit(&stg->state_gen, ec_stg_pack(gen, EC_STG_FREE), memory_order_release);
            atomic_fetch_sub_explicit(&ec->d05_active_slots, 1u, memory_order_acq_rel);
            atomic_fetch_add_explicit(&ec->stat_d05_expired, 1ULL, memory_order_relaxed);
        } else if (sst == EC_STG_READING) {
            if (atomic_exchange_explicit(&stg->expire_flag, 1u, memory_order_acq_rel) == 0u) {
                atomic_fetch_add_explicit(&ec->stat_d05_expired, 1ULL, memory_order_relaxed);
            }
        }
    }
    pthread_mutex_unlock(&ec->mu);
}

void q4_ecache_d05_get_stats(const q4_expert_cache_t *ec, q4_d05_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!ec) return;
    uint32_t dsp_as = ec->d05_dsp_auto_skips;
    uint32_t dsp_sc = ec->d05_dsp_short_circuits;
    if (ec->d05_mb) {
        dsp_as = __atomic_load_n(&ec->d05_mb->dsp_auto_skips, __ATOMIC_ACQUIRE);
        dsp_sc = __atomic_load_n(&ec->d05_mb->dsp_short_circuits, __ATOMIC_ACQUIRE);
    }
    out->triggers       = atomic_load_explicit(&ec->stat_d05_triggers, memory_order_relaxed);
    out->auto_skips     = (dsp_as >= ec->d05_dsp_auto_skips_base)
                        ? (uint64_t)(dsp_as - ec->d05_dsp_auto_skips_base) : 0ULL;
    uint64_t h_sc       = atomic_load_explicit(&ec->stat_d05_short_circuits, memory_order_relaxed);
    uint64_t d_sc       = (dsp_sc >= ec->d05_dsp_short_circuits_base)
                        ? (uint64_t)(dsp_sc - ec->d05_dsp_short_circuits_base) : 0ULL;
    out->short_circuits = (h_sc >= d_sc) ? h_sc : d_sc;
    out->enqueued       = atomic_load_explicit(&ec->stat_d05_enqueued, memory_order_relaxed);
    out->hits_ready     = atomic_load_explicit(&ec->stat_d05_hits_ready, memory_order_relaxed);
    out->hits_inflight  = atomic_load_explicit(&ec->stat_d05_hits_inflight, memory_order_relaxed);
    out->reclaimed      = atomic_load_explicit(&ec->stat_d05_reclaimed, memory_order_relaxed);
    out->cancelled      = atomic_load_explicit(&ec->stat_d05_cancelled, memory_order_relaxed);
    out->expired        = atomic_load_explicit(&ec->stat_d05_expired, memory_order_relaxed);
    out->ring_updates   = atomic_load_explicit(&ec->stat_d05_ring_updates, memory_order_relaxed);
    out->o1_swaps       = atomic_load_explicit(&ec->stat_d05_o1_swaps, memory_order_relaxed);
    out->copy_promotes  = atomic_load_explicit(&ec->stat_d05_copy_promotes, memory_order_relaxed);
    out->seqlock_skips  = atomic_load_explicit(&ec->stat_d05_seqlock_skips, memory_order_relaxed);
}

void q4_ecache_d05_reset_stats(q4_expert_cache_t *ec) {
    if (!ec) return;
    if (ec->d05_mb) {
        ec->d05_dsp_auto_skips_base     = __atomic_load_n(&ec->d05_mb->dsp_auto_skips, __ATOMIC_ACQUIRE);
        ec->d05_dsp_short_circuits_base = __atomic_load_n(&ec->d05_mb->dsp_short_circuits, __ATOMIC_ACQUIRE);
    } else {
        ec->d05_dsp_auto_skips_base     = 0u;
        ec->d05_dsp_short_circuits_base = 0u;
    }
    atomic_store_explicit(&ec->stat_d05_triggers, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ec->stat_d05_short_circuits, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ec->stat_d05_enqueued, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ec->stat_d05_hits_ready, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ec->stat_d05_hits_inflight, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ec->stat_d05_reclaimed, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ec->stat_d05_cancelled, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ec->stat_d05_expired, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ec->stat_d05_ring_updates, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ec->stat_d05_o1_swaps, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ec->stat_d05_copy_promotes, 0ULL, memory_order_relaxed);
    atomic_store_explicit(&ec->stat_d05_seqlock_skips, 0ULL, memory_order_relaxed);
    q4_d05_hot_gate_init(&ec->d05_hot_gate);
}

void q4_ecache_d05_bind_mailbox(q4_expert_cache_t *ec,
                                q4_d05_mailbox_t *d05_mb,
                                q4_d05_predictor_t *pred) {
    if (!ec) return;
    ec->d05_mb              = d05_mb;
    ec->d05_pred            = pred;
    ec->d05_last_pf_seq     = d05_mb ? __atomic_load_n(&d05_mb->pf_seq, __ATOMIC_ACQUIRE) : 0ULL;
    ec->d05_last_actual_seq = d05_mb ? __atomic_load_n(&d05_mb->actual_seq, __ATOMIC_ACQUIRE) : 0ULL;
    if (d05_mb) {
        __atomic_store_n(&d05_mb->host_ring_full_mask,
                         pred ? q4_d05_predictor_ring_full_mask(pred) : 0ULL,
                         __ATOMIC_RELEASE);
        ec_arm64_dsb_osh();
    }
    q4_ecache_d05_reset_stats(ec);
}

bool q4_ecache_d05_poll(q4_expert_cache_t *ec) {
    if (!ec || !ec->d05_mb) return false;
    /* EG-B4 (#1655): Guaranteed 100% dormancy (<2 ns, 0 uncached reads, 0 enqueues) when 100% RAM-resident! */
    if (atomic_load_explicit(&ec->all_pinned_atomic, memory_order_acquire) != 0u) return false;
    q4_d05_mailbox_t *mb = ec->d05_mb;
    bool did_work = false;

    /* 1. Check actual_seq FIRST so ErrorHistoryRing[L-1] updates before Layer L+1 predicts!
     * #1038: Skip 4 KiB uncached memcpy when no pending prediction matches actual_layer!
     * EG-B4: Zero-shot hc_ffn+router runs with ec->d05_pred == NULL (0 B ErrorHistoryRing!). */
    if (ec->d05_pred) {
        uint64_t aseq = __atomic_load_n(&mb->actual_seq, __ATOMIC_ACQUIRE);
        if (aseq != ec->d05_last_actual_seq) {
            did_work = true;
            uint32_t alay = __atomic_load_n(&mb->actual_layer, __ATOMIC_RELAXED);
            uint32_t ak   = __atomic_load_n(&mb->actual_batch_k, __ATOMIC_RELAXED);
            uint16_t act_buf[Q4_D05_MAX_K * 256u];
            bool ok_a = (alay >= 1u && alay < ec->num_layers && ak >= 1u && ak <= Q4_D05_MAX_K) &&
                        q4_d05_predictor_wants_actual(ec->d05_pred, alay);
            if (ok_a) {
                memcpy(act_buf, mb->actual_logits_f16, (size_t)ak * 256u * sizeof(uint16_t));
            }
            uint64_t aseq2 = __atomic_load_n(&mb->actual_seq, __ATOMIC_ACQUIRE);
            ec->d05_last_actual_seq = aseq2;
            __atomic_store_n(&mb->actual_ack_seq, aseq2, __ATOMIC_RELEASE);
            if (ok_a && aseq2 == aseq) {
                if (q4_d05_predictor_on_actual(ec->d05_pred, alay, ak, act_buf)) {
                    atomic_fetch_add_explicit(&ec->stat_d05_ring_updates, 1ULL, memory_order_relaxed);
                    __atomic_store_n(&mb->host_ring_full_mask,
                                     q4_d05_predictor_ring_full_mask(ec->d05_pred),
                                     __ATOMIC_RELEASE);
                    ec_arm64_dsb_osh();
                }
            } else if (ok_a && aseq2 != aseq) {
                atomic_fetch_add_explicit(&ec->stat_d05_seqlock_skips, 1ULL, memory_order_relaxed);
            }
        }
    }

    /* 2. Check pf_seq (DSP -> Host D0.5 lookahead trigger for target_layer = L+1) */
    uint64_t pseq = __atomic_load_n(&mb->pf_seq, __ATOMIC_ACQUIRE);
    if (pseq == ec->d05_last_pf_seq) return did_work;

    uint32_t tlay    = __atomic_load_n(&mb->target_layer, __ATOMIC_RELAXED);
    uint32_t bk      = __atomic_load_n(&mb->batch_k, __ATOMIC_RELAXED);
    uint32_t flags   = __atomic_load_n(&mb->flags, __ATOMIC_RELAXED);
    uint32_t nc      = __atomic_load_n(&mb->n_cands, __ATOMIC_RELAXED);
    if (nc > Q4_D05_MAX_CANDS) nc = Q4_D05_MAX_CANDS;
    q4_d05_cand_t cands[Q4_D05_MAX_CANDS];
    if (nc > 0u) memcpy(cands, mb->cands, (size_t)nc * sizeof(q4_d05_cand_t));
    ec->d05_dsp_auto_skips     = __atomic_load_n(&mb->dsp_auto_skips, __ATOMIC_RELAXED);
    ec->d05_dsp_short_circuits = __atomic_load_n(&mb->dsp_short_circuits, __ATOMIC_RELAXED);
    atomic_fetch_add_explicit(&ec->stat_d05_triggers, 1ULL, memory_order_relaxed);

    const bool hot_paused = q4_d05_hot_gate_is_paused(&ec->d05_hot_gate);

    /* EG-B4 (#1655): Zero-shot L->L+1 hc_ffn + router cold-miss direct dispatch!
     * Reads ONLY 128 B CL0 (0 36 KiB payload memcpy, 0 MLP, 0 ErrorHistoryRing RAM!),
     * filters against live T1+T2 resident mask, caps <= 4 cold misses/layer, dedups staging! */
    if ((flags & Q4_D05_FLAG_ZERO_SHOT_HC_FFN) != 0u) {
        uint64_t pseq2 = __atomic_load_n(&mb->pf_seq, __ATOMIC_ACQUIRE);
        ec->d05_last_pf_seq = pseq2;
        __atomic_store_n(&mb->pf_ack_seq, pseq2, __ATOMIC_RELEASE);
        ec_arm64_dsb_osh();
        if (pseq2 != pseq) {
            atomic_fetch_add_explicit(&ec->stat_d05_seqlock_skips, 1ULL, memory_order_relaxed);
            return true;
        }
        if (hot_paused || ((flags & Q4_D05_FLAG_SHORT_CIRCUITED) != 0u) ||
            nc == 0u || tlay < 1u || tlay >= ec->num_layers) {
            if (hot_paused) ec->d05_hot_gate.skipped_polls++;
            atomic_fetch_add_explicit(&ec->stat_d05_short_circuits, 1ULL, memory_order_relaxed);
            return true;
        }
        uint8_t res_mask[256];
        q4_ecache_d05_get_resident_mask(ec, tlay, res_mask);
        uint16_t out_eids[Q4_D05_ZEROSHOT_MAX_COLD];
        uint32_t max_out = ec->d05_stg_count;
        if (max_out > Q4_D05_ZEROSHOT_MAX_COLD) max_out = Q4_D05_ZEROSHOT_MAX_COLD;
        uint32_t n_pf = q4_d05_filter_zero_shot_hints(cands, nc, res_mask, out_eids, max_out);
        if (n_pf > 0u) {
            (void)q4_ecache_d05_enqueue(ec, tlay, out_eids, n_pf);
        } else {
            atomic_fetch_add_explicit(&ec->stat_d05_short_circuits, 1ULL, memory_order_relaxed);
        }
        return true;
    }

    if (!ec->d05_pred) {
        ec->d05_last_pf_seq = pseq;
        __atomic_store_n(&mb->pf_ack_seq, pseq, __ATOMIC_RELEASE);
        ec_arm64_dsb_osh();
        return true;
    }

    /* Legacy D0.5 MLP fast <200 ns pre-SGEMM short-circuit: 0 payload reads!
     * v2.0 (#1222 Anemll v0.1.5): Also pause D0.5 planning when hot-cache gate is active! */
    const uint64_t full_mask = q4_d05_predictor_ring_full_mask(ec->d05_pred);
    const bool fast_sc = hot_paused ||
                         ((flags & Q4_D05_FLAG_SHORT_CIRCUITED) != 0u) ||
                         (nc == 0u) ||
                         (tlay < 64u && ((full_mask >> tlay) & 1ULL) &&
                          ((float)cands[0].margin_q8_8 * (1.0f / 256.0f)) < Q4_D05_SHORT_CIRCUIT_MARGIN);
    if (fast_sc) {
        ec->d05_last_pf_seq = pseq;
        __atomic_store_n(&mb->pf_ack_seq, pseq, __ATOMIC_RELEASE);
        ec_arm64_dsb_osh();
        if (hot_paused) ec->d05_hot_gate.skipped_polls++;
        atomic_fetch_add_explicit(&ec->stat_d05_short_circuits, 1ULL, memory_order_relaxed);
        return true;
    }

    if (tlay < 1u || tlay >= ec->num_layers || bk == 0u || bk > Q4_D05_MAX_K) {
        ec->d05_last_pf_seq = pseq;
        __atomic_store_n(&mb->pf_ack_seq, pseq, __ATOMIC_RELEASE);
        ec_arm64_dsb_osh();
        return true;
    }

    uint16_t early_buf[Q4_D05_MAX_K * 256u];
    uint16_t xnorm_buf[Q4_D05_MAX_K * 2048u];
    memcpy(early_buf, mb->early_logits_f16, (size_t)bk * 256u * sizeof(uint16_t));
    memcpy(xnorm_buf, mb->x_norm_f16,       (size_t)bk * 2048u * sizeof(uint16_t));

    uint64_t pseq2 = __atomic_load_n(&mb->pf_seq, __ATOMIC_ACQUIRE);
    ec->d05_last_pf_seq = pseq2;
    __atomic_store_n(&mb->pf_ack_seq, pseq2, __ATOMIC_RELEASE);
    ec_arm64_dsb_osh();
    if (pseq2 != pseq) {
        atomic_fetch_add_explicit(&ec->stat_d05_seqlock_skips, 1ULL, memory_order_relaxed);
        return true;
    }

    uint8_t res_mask[256];
    q4_ecache_d05_get_resident_mask(ec, tlay, res_mask);
    uint16_t out_eids[Q4_D05_STAGING_SLOTS];
    bool sc = false;
    uint32_t n_pf = q4_d05_predictor_predict(
        ec->d05_pred, tlay, bk, flags, cands, nc,
        early_buf, xnorm_buf, res_mask,
        out_eids, ec->d05_stg_count, &sc);
    if (sc) {
        atomic_fetch_add_explicit(&ec->stat_d05_short_circuits, 1ULL, memory_order_relaxed);
    } else if (n_pf > 0u) {
        (void)q4_ecache_d05_enqueue(ec, tlay, out_eids, n_pf);
    }
    return true;
}

/* ============================================================================
 * P0-1: Real DMA-BUF Chunk-Paged Elastic Shrink & Regrow w/ SMMU Quarantine
 *   - Fixes the verified gap where q4_ecache_elastic_shrink() skipped all
 *     dmabuf_fd >= 0 slabs (0 B reclaimed on SM8850 v81 dma40!).
 *   - Drains prefetch/D0.5/wave-pins, detaches LIFO tail growth chunks, clears
 *     sh_lookup[]/sh_slots[] + lowers n_pinned_slots BEFORE unmap (dsb osh),
 *     then invokes caller-bound HAP_MEM_UNMAP + fastrpc_munmap + rpcmem_free
 *     strictly outside ec->mu.
 *   - On any unmap failure: quarantines (fd, dsp_va, len) in q4_smmu_quarantine_t,
 *     skips rpcmem_free (zero CDSP SMMU SSR!), and retries reclaim safely later.
 * ============================================================================ */

void q4_ecache_set_chunk_ops(q4_expert_cache_t *ec, const q4_ecache_chunk_ops_t *ops) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    if (ops) ec->chunk_ops = *ops;
    else     memset(&ec->chunk_ops, 0, sizeof(ec->chunk_ops));
    pthread_mutex_unlock(&ec->mu);
}

void q4_ecache_set_base_chunks(q4_expert_cache_t *ec, uint32_t base_chunks) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    if (base_chunks > ec->n_t2_chunks) base_chunks = ec->n_t2_chunks;
    ec->t2_base_chunks = base_chunks;
    for (uint32_t ch = 0u; ch < ec->n_t2_chunks; ch++) {
        ec->t2_chunks[ch].is_base = (ch < base_chunks) ? 1u : 0u;
    }
    pthread_mutex_unlock(&ec->mu);
}

void q4_ecache_detach_gpu(q4_expert_cache_t *ec) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    q4_tier2_gpu_t *gpu = ec->t2_gpu;
    ec->t2_gpu = NULL;
    atomic_store_explicit(&ec->t2_gpu_iocoherent, false, memory_order_release);
    pthread_mutex_unlock(&ec->mu);
    if (gpu) {
        q4_tier2_gpu_destroy(gpu);
    }
}

uint32_t q4_ecache_smmu_quarantine_count(const q4_expert_cache_t *ec) {
    if (!ec) return 0u;
    q4_expert_cache_t *m = (q4_expert_cache_t *)ec;
    pthread_mutex_lock(&m->mu);
    uint32_t cnt = m->smmu_q.active_count;
    pthread_mutex_unlock(&m->mu);
    return cnt;
}

uint32_t q4_ecache_active_t2_chunks(const q4_expert_cache_t *ec) {
    if (!ec) return 0u;
    q4_expert_cache_t *m = (q4_expert_cache_t *)ec;
    pthread_mutex_lock(&m->mu);
    uint32_t cnt = 0u;
    for (uint32_t ch = 0u; ch < m->n_t2_chunks; ch++) {
        if (m->t2_chunks[ch].state == EC_CHUNK_ACTIVE) cnt++;
    }
    pthread_mutex_unlock(&m->mu);
    return cnt;
}

void q4_ecache_set_t2_chunk_backing_size(q4_expert_cache_t *ec,
                                         uint32_t chunk_idx,
                                         size_t backing_size_bytes) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    if (chunk_idx < ec->n_t2_chunks &&
        backing_size_bytes >= ec->t2_chunks[chunk_idx].orig_size_bytes) {
        ec->t2_chunks[chunk_idx].backing_size_bytes = backing_size_bytes;
    }
    pthread_mutex_unlock(&ec->mu);
}

void q4_ecache_quarantine_t2_chunk(q4_expert_cache_t *ec,
                                   uint32_t chunk_idx,
                                   int32_t fd,
                                   uint64_t dsp_va,
                                   size_t len,
                                   int32_t unmap_rc,
                                   bool is_ext40) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    (void)q4_smmu_quarantine_add(&ec->smmu_q, fd, dsp_va, (uint64_t)len,
                                 unmap_rc ? unmap_rc : -1,
                                 is_ext40 ? 1u : 0u);
    if (chunk_idx < ec->n_t2_chunks) {
        ec_t2_chunk_t *ck = &ec->t2_chunks[chunk_idx];
        ck->state           = EC_CHUNK_QUARANTINED;
        ck->desc.host_ptr   = NULL;
        ck->desc.dsp_addr   = dsp_va;
        ck->desc.dmabuf_fd  = fd;
        ck->desc.size_bytes = len;
    }
    ec->elastic_shrunk = true;
    pthread_mutex_unlock(&ec->mu);
}

bool q4_ecache_is_elastic_shrunk(const q4_expert_cache_t *ec) {
    if (!ec) return false;
    q4_expert_cache_t *m = (q4_expert_cache_t *)ec;
    pthread_mutex_lock(&m->mu);
    bool shrunk = m->elastic_shrunk;
    pthread_mutex_unlock(&m->mu);
    return shrunk;
}

typedef struct ec_quarantine_probe_item {
    int32_t  fd;
    uint64_t dsp_va;
    uint64_t len;
    uint8_t  is_ext40;
    int      rc;
} ec_quarantine_probe_item_t;

typedef struct ec_quarantine_apply_ctx {
    const ec_quarantine_probe_item_t *items;
    uint32_t                          count;
} ec_quarantine_apply_ctx_t;

static int ec_quarantine_apply_cb(void *user, int32_t fd, uint64_t dsp_va,
                                  uint64_t len, uint8_t is_ext40) {
    const ec_quarantine_apply_ctx_t *ctx = (const ec_quarantine_apply_ctx_t *)user;
    if (!ctx || !ctx->items) return -1;
    for (uint32_t i = 0u; i < ctx->count; i++) {
        const ec_quarantine_probe_item_t *it = &ctx->items[i];
        if (it->fd == fd && it->dsp_va == dsp_va &&
            it->len == len && it->is_ext40 == is_ext40) {
            return it->rc;
        }
    }
    return -1;
}

/* Retry previously quarantined SMMU unmaps strictly OUTSIDE ec->mu (zero blocking under lock). */
static uint32_t ec_retry_smmu_quarantine(q4_expert_cache_t *ec) {
    if (!ec) return 0u;
    ec_quarantine_probe_item_t items[Q4_SMMU_QUARANTINE_CAP];
    uint32_t n_items = 0u;
    q4_ecache_chunk_ops_t ops;

    pthread_mutex_lock(&ec->mu);
    ops = ec->chunk_ops;
    if (!ops.reclaim_quarantined || ec->smmu_q.active_count == 0u) {
        pthread_mutex_unlock(&ec->mu);
        return 0u;
    }
    for (uint32_t i = 0u; i < Q4_SMMU_QUARANTINE_CAP; i++) {
        const q4_smmu_quarantine_entry_t *e = &ec->smmu_q.slots[i];
        if (!e->active) continue;
        items[n_items].fd       = e->fd;
        items[n_items].dsp_va   = e->dsp_va;
        items[n_items].len      = e->len;
        items[n_items].is_ext40 = e->is_ext40;
        items[n_items].rc       = -1;
        n_items++;
    }
    pthread_mutex_unlock(&ec->mu);

    if (n_items == 0u) return 0u;
    for (uint32_t i = 0u; i < n_items; i++) {
        items[i].rc = ops.reclaim_quarantined(ops.user, items[i].fd,
                                              items[i].dsp_va, items[i].len,
                                              items[i].is_ext40);
    }

    ec_quarantine_apply_ctx_t actx = { items, n_items };
    pthread_mutex_lock(&ec->mu);
    uint32_t recovered = q4_smmu_quarantine_try_reclaim(&ec->smmu_q,
                                                        ec_quarantine_apply_cb,
                                                        &actx);
    if (recovered > 0u) {
        for (uint32_t ch = 0u; ch < ec->n_t2_chunks; ch++) {
            ec_t2_chunk_t *ck = &ec->t2_chunks[ch];
            if (ck->state != EC_CHUNK_QUARANTINED) continue;
            const size_t full_sz = (ck->backing_size_bytes >= ck->orig_size_bytes)
                                 ? ck->backing_size_bytes : ck->orig_size_bytes;
            if (!q4_smmu_quarantine_is_fd_blocked(&ec->smmu_q, ck->desc.dmabuf_fd) &&
                !q4_smmu_quarantine_is_va_blocked(&ec->smmu_q, ck->desc.dsp_addr,
                                                  (uint64_t)full_sz)) {
                ck->state           = EC_CHUNK_SHRUNK;
                ck->desc.host_ptr   = NULL;
                ck->desc.dsp_addr   = 0ULL;
                ck->desc.dmabuf_fd  = -1;
                ck->desc.size_bytes = 0u;
            }
        }
    }
    pthread_mutex_unlock(&ec->mu);
    return recovered;
}

typedef struct ec_unmap_plan_item {
    uint32_t            chunk_idx;
    q4_rpc_chunk_desc_t desc;
    size_t              backing_size_bytes;
    bool                is_ext40;
} ec_unmap_plan_item_t;

/* Helper: advise MADV_DONTNEED on anonymous host-RAM T2 slots (dmabuf_fd < 0). Caller holds ec->mu. */
static uint64_t ec_shrink_anon_madvise_locked(q4_expert_cache_t *ec, uint32_t *io_evicted) {
    uint64_t madv_bytes = 0ULL;
    const size_t ps = q4_page_align_bytes();
    for (uint32_t i = 0u; i < ec->t2_total; i++) {
        ec_t2_slot_t *s = &ec->t2_slots[i];
        if (s->dmabuf_fd >= 0 || s->in_flight > 0u ||
            s->seg == EC_SEG_PINNED || s->seg == EC_SEG_DETACHED) continue;

        uint32_t ci = (uint32_t)s->size_class;
        if (s->expert_key != EC_INVALID_KEY && ci < ec->num_classes) {
            ec_class_t *tcl = &ec->t2_cls[ci];
            if (s->seg == EC_SEG_PROB)      t2l_remove(ec->t2_slots, &tcl->prob, i);
            else if (s->seg == EC_SEG_PROT) t2l_remove(ec->t2_slots, &tcl->prot, i);

            uint32_t key = s->expert_key;
            if (key < ec->num_experts_total && ec->key_to_t2 && ec->key_to_t2[key] == i) {
                ec->key_to_t2[key] = EC_INVALID_SLOT;
            }
            if (ec->sh_lookup && ec->sh_slots && key < ec->num_experts_total) {
                uint32_t sh_id = ec->t1_total + i;
                if (sh_id < ec->sh_max_slots && ec->sh_lookup[key] == sh_id) {
                    ec->sh_lookup[key] = Q4_SLOT_INVALID;
                    ec->sh_slots[sh_id].state = Q4_SLOT_EMPTY;
                }
            }
            s->expert_key        = EC_INVALID_KEY;
            s->seg               = EC_SEG_NONE;
            s->prefetched        = 0u;
            s->cold_admit        = 0u;
            s->needs_dmabuf_sync = 0u;
            s->sh_pub_queued     = 0u;
            s->freq              = 0u;
            s->decay_score       = 0.0;
            if (ec->t2_ready) {
                atomic_store_explicit(&ec->t2_ready[i], 0u, memory_order_release);
            }
            t2l_push_back(ec->t2_slots, &tcl->free_list, i);
            if (ec->t2_used > 0u) ec->t2_used--;
            if (io_evicted) (*io_evicted)++;
        }

        if (s->seg == EC_SEG_NONE && s->expert_key == EC_INVALID_KEY &&
            s->host_ptr != NULL && s->stride_bytes > 0u) {
#if defined(MADV_DONTNEED)
            uintptr_t lo = ((uintptr_t)s->host_ptr + (ps - 1u)) & ~(ps - 1u);
            uintptr_t hi = ((uintptr_t)(s->host_ptr + s->stride_bytes)) & ~(ps - 1u);
            if (hi > lo) {
                size_t adv = (size_t)(hi - lo);
                if (madvise((void *)lo, adv, MADV_DONTNEED) == 0) {
                    madv_bytes += (uint64_t)adv;
                }
            }
#else
            (void)ps;
#endif
        }
    }
    return madv_bytes;
}

uint64_t q4_ecache_elastic_shrink_dmabuf(q4_expert_cache_t *ec,
                                         uint64_t target_reclaim_bytes,
                                         uint32_t min_base_chunks,
                                         q4_ecache_elastic_dmabuf_result_t *out) {
    q4_ecache_elastic_dmabuf_result_t res;
    memset(&res, 0, sizeof(res));
    if (!ec) {
        if (out) *out = res;
        return 0ULL;
    }

    /* 1. Drain all background prefetch, D0.5 staging, wave pins & GPU DMA-BUF refs first! */
    q4_ecache_d05_cancel_all(ec);
    q4_ecache_drain_prefetch(ec);
    q4_ecache_release_dma40_pins(ec);
    q4_ecache_detach_gpu(ec);

    /* 2. Retry any previously quarantined SMMU unmaps safely outside ec->mu */
    res.chunks_quarantine_recovered = ec_retry_smmu_quarantine(ec);

    ec_unmap_plan_item_t plan[Q4_MAX_MEM_REGIONS];
    uint32_t n_plan = 0u;
    uint64_t planned_bytes = 0ULL;
    q4_ecache_chunk_ops_t ops;

    pthread_mutex_lock(&ec->mu);
    ops = ec->chunk_ops;
    res.chunks_total = ec->n_t2_chunks;

    /* 2b. Reclaim any anonymous host-RAM Tier-2 slots (dmabuf_fd < 0) via MADV_DONTNEED */
    if (ec->t2_slots && ec->t2_total > 0u) {
        res.madvise_bytes_reclaimed = ec_shrink_anon_madvise_locked(ec, &res.slots_evicted);
        if (res.madvise_bytes_reclaimed > 0ULL) {
            ec->stat_elastic_madvise_bytes += res.madvise_bytes_reclaimed;
            ec->elastic_shrunk = true;
        }
    }

    if (!ops.unmap_and_free_chunk || ec->n_t2_chunks == 0u || !ec->t2_slots) {
        for (uint32_t ch = 0u; ch < ec->n_t2_chunks; ch++) {
            if (ec->t2_chunks[ch].state == EC_CHUNK_ACTIVE) res.chunks_active++;
        }
        res.base_chunks_kept = (min_base_chunks <= res.chunks_active)
                             ? min_base_chunks : res.chunks_active;
        ec->elastic_shrunk = true;
        ec->stat_elastic_shrinks++;
        pthread_mutex_unlock(&ec->mu);
        if (out) *out = res;
        return res.madvise_bytes_reclaimed;
    }

    if (min_base_chunks > ec->n_t2_chunks) min_base_chunks = ec->n_t2_chunks;

    /* 3. Walk tail growth chunks in strict LIFO order [n_t2_chunks - 1 .. min_base_chunks] */
    for (uint32_t rev = ec->n_t2_chunks; rev > min_base_chunks; rev--) {
        if (target_reclaim_bytes > 0ULL && planned_bytes >= target_reclaim_bytes) break;
        const uint32_t ch = rev - 1u;
        ec_t2_chunk_t *ck = &ec->t2_chunks[ch];
        if (ck->state != EC_CHUNK_ACTIVE || !ck->is_dmabuf ||
            !ck->desc.host_ptr || ck->desc.size_bytes == 0u) {
            continue;
        }

        const uint32_t s_lo = ck->first_slot;
        const uint32_t s_hi = (s_lo + ck->slot_count <= ec->t2_total)
                            ? (s_lo + ck->slot_count) : ec->t2_total;

        /* Safety pre-check: refuse unmap if ANY slot in chunk is still in_flight or DSP-referenced */
        bool busy = false;
        for (uint32_t tid = s_lo; tid < s_hi; tid++) {
            const ec_t2_slot_t *s = &ec->t2_slots[tid];
            if (s->in_flight > 0u) { busy = true; break; }
            if (ec->sh_slots && ec->t1_total + tid < ec->sh_max_slots) {
                if (__atomic_load_n(&ec->sh_slots[ec->t1_total + tid].ref_count,
                                    __ATOMIC_ACQUIRE) > 0u) {
                    busy = true;
                    break;
                }
            }
        }
        if (busy) {
            res.chunks_skipped_busy++;
            continue;
        }

        /* Detach every slot backed by chunk ch and clear sh_lookup[] + sh_slots[] BEFORE unmap */
        const int32_t ck_fd = ck->desc.dmabuf_fd;
        for (uint32_t tid = s_lo; tid < s_hi; tid++) {
            ec_t2_slot_t *s = &ec->t2_slots[tid];
            if (s->seg == EC_SEG_DETACHED) continue;
            uint32_t ci = (uint32_t)s->size_class;
            if (ci < ec->num_classes) {
                ec_class_t *tcl = &ec->t2_cls[ci];
                if (s->seg == EC_SEG_NONE) {
                    t2l_remove(ec->t2_slots, &tcl->free_list, tid);
                } else if (s->seg == EC_SEG_PROB) {
                    t2l_remove(ec->t2_slots, &tcl->prob, tid);
                } else if (s->seg == EC_SEG_PROT) {
                    t2l_remove(ec->t2_slots, &tcl->prot, tid);
                } else if (s->seg == EC_SEG_PINNED) {
                    if (ec->t2_pinned > 0u) ec->t2_pinned--;
                    if (tcl->pinned_slots > 0u) tcl->pinned_slots--;
                }
                if (tcl->total_slots > 0u) tcl->total_slots--;
                tcl->prot_cap = (tcl->total_slots * 3u) / 4u;
            }
            if (s->expert_key != EC_INVALID_KEY) {
                uint32_t key = s->expert_key;
                if (key < ec->num_experts_total && ec->key_to_t2 && ec->key_to_t2[key] == tid) {
                    ec->key_to_t2[key] = EC_INVALID_SLOT;
                }
                if (ec->sh_lookup && key < ec->num_experts_total) {
                    uint32_t sh_id = ec->t1_total + tid;
                    if (sh_id < ec->sh_max_slots &&
                        __atomic_load_n(&ec->sh_lookup[key], __ATOMIC_ACQUIRE) == sh_id) {
                        __atomic_store_n(&ec->sh_lookup[key], Q4_SLOT_INVALID, __ATOMIC_RELEASE);
                    }
                }
                if (ec->t2_used > 0u) ec->t2_used--;
                res.slots_evicted++;
            }
            if (ec->sh_slots && ec->t1_total + tid < ec->sh_max_slots) {
                q4_exp_slot_t *ds = &ec->sh_slots[ec->t1_total + tid];
                ds->packed_key = 0xFFFFFFFFu;
                ds->dsp_vaddr  = 0ULL;
                ds->byte_size  = 0u;
                ds->generation++;
                __atomic_store_n(&ds->state, Q4_SLOT_EMPTY, __ATOMIC_RELEASE);
            }
            if (ec->t2_ready) {
                atomic_store_explicit(&ec->t2_ready[tid], 0u, memory_order_release);
            }
            s->expert_key        = EC_INVALID_KEY;
            s->seg               = EC_SEG_DETACHED;
            s->host_ptr          = NULL;
            s->dsp_addr          = 0ULL;
            s->dmabuf_fd         = -1;
            s->prefetched        = 0u;
            s->cold_admit        = 0u;
            s->needs_dmabuf_sync = 0u;
            s->sh_pub_queued     = 0u;
            s->freq              = 0u;
            s->decay_score       = 0.0;
            if (ec->t2_active_slots > 0u) ec->t2_active_slots--;
            res.slots_detached++;
        }

        /* If D0.5 staging ring shares this chunk's DMA-BUF FD, disable D0.5 staging safely */
        for (uint32_t g = 0u; g < ec->d05_stg_count; g++) {
            if (ec->d05_stg[g].dmabuf_fd == ck_fd) {
                ec->d05_stg_count = 0u;
                atomic_store_explicit(&ec->d05_active_slots, 0u, memory_order_release);
                memset(ec->d05_stg, 0, sizeof(ec->d05_stg));
                break;
            }
        }

        /* Drop all_slots_pinned fast-path AND unpin surviving T1/T2 slots to EC_SEG_PROT
         * so post-shrink demand misses for evicted experts can evict/reload cleanly via SLRU
         * (while keeping all surviving experts hot & resident in RAM with 0 data loss!). */
        if (ec->all_experts_pinned || ec->t1_pinned > 0u || ec->t2_pinned > 0u) {
            for (uint32_t sid = 0u; sid < ec->t1_total; sid++) {
                ec_slot_t *s1 = &ec->t1_slots[sid];
                if (s1->seg != EC_SEG_PINNED) continue;
                uint32_t ci1 = (uint32_t)s1->size_class;
                s1->seg = EC_SEG_PROT;
                if (ci1 < ec->num_classes) {
                    t1l_push_front(ec->t1_slots, &ec->t1_cls[ci1].prot, sid);
                    if (ec->t1_cls[ci1].pinned_slots > 0u) ec->t1_cls[ci1].pinned_slots--;
                }
                if (ec->t1_pinned > 0u) ec->t1_pinned--;
                if (ec->sh_slots && sid < ec->sh_max_slots &&
                    __atomic_load_n(&ec->sh_slots[sid].state, __ATOMIC_ACQUIRE) == Q4_SLOT_PINNED) {
                    __atomic_store_n(&ec->sh_slots[sid].state, Q4_SLOT_READY, __ATOMIC_RELEASE);
                }
            }
            for (uint32_t tid = 0u; tid < ec->t2_total; tid++) {
                ec_t2_slot_t *s2 = &ec->t2_slots[tid];
                if (s2->seg != EC_SEG_PINNED) continue;
                uint32_t ci2 = (uint32_t)s2->size_class;
                s2->seg = EC_SEG_PROT;
                if (ci2 < ec->num_classes) {
                    t2l_push_front(ec->t2_slots, &ec->t2_cls[ci2].prot, tid);
                    if (ec->t2_cls[ci2].pinned_slots > 0u) ec->t2_cls[ci2].pinned_slots--;
                }
                if (ec->t2_pinned > 0u) ec->t2_pinned--;
                if (ec->sh_slots && ec->t1_total + tid < ec->sh_max_slots &&
                    __atomic_load_n(&ec->sh_slots[ec->t1_total + tid].state, __ATOMIC_ACQUIRE) == Q4_SLOT_PINNED) {
                    __atomic_store_n(&ec->sh_slots[ec->t1_total + tid].state, Q4_SLOT_READY, __ATOMIC_RELEASE);
                }
            }
        }
        ec->all_experts_pinned = false;
        atomic_store_explicit(&ec->all_pinned_atomic, 0u, memory_order_release);
        if (ec->sh_hdr) {
            ec->sh_hdr->n_pinned_slots = ec->t1_pinned + ec->t2_pinned;
        }

        const size_t full_sz = (ck->backing_size_bytes >= ck->desc.size_bytes)
                             ? ck->backing_size_bytes : ck->desc.size_bytes;
        plan[n_plan].chunk_idx          = ch;
        plan[n_plan].desc               = ck->desc;
        plan[n_plan].desc.size_bytes    = full_sz;
        plan[n_plan].backing_size_bytes = full_sz;
        plan[n_plan].is_ext40           = (ck->is_ext40 != 0u);
        n_plan++;
        planned_bytes += (uint64_t)full_sz;

        /* Mark chunk tentatively shrunk; slots are detached and unreachable by any reader */
        ck->state           = EC_CHUNK_SHRUNK;
        ck->desc.host_ptr   = NULL;
        ck->desc.dsp_addr   = 0ULL;
        ck->desc.dmabuf_fd  = -1;
        ck->desc.size_bytes = 0u;
    }

    if (n_plan > 0u) {
        ec_arm64_dsb_osh();
    }
    pthread_mutex_unlock(&ec->mu);

    /* 4. Unmap & free planned DMA-BUF chunks strictly OUTSIDE ec->mu in LIFO order */
    for (uint32_t i = 0u; i < n_plan; i++) {
        int32_t unmap_rc = 0;
        int rc = ops.unmap_and_free_chunk(ops.user, plan[i].chunk_idx,
                                          &plan[i].desc, plan[i].is_ext40,
                                          &unmap_rc);
        if (rc == 0) {
            res.dmabuf_bytes_reclaimed += (uint64_t)plan[i].backing_size_bytes;
            res.chunks_shrunk++;
        } else {
            /* SMMU SSR guard: quarantine failed unmap & preserve full backing fd/VA record for retry */
            pthread_mutex_lock(&ec->mu);
            (void)q4_smmu_quarantine_add(&ec->smmu_q,
                                         plan[i].desc.dmabuf_fd,
                                         plan[i].desc.dsp_addr,
                                         (uint64_t)plan[i].backing_size_bytes,
                                         unmap_rc ? unmap_rc : (int32_t)rc,
                                         plan[i].is_ext40 ? 1u : 0u);
            ec_t2_chunk_t *ck = &ec->t2_chunks[plan[i].chunk_idx];
            ck->state = EC_CHUNK_QUARANTINED;
            ck->desc  = plan[i].desc;
            pthread_mutex_unlock(&ec->mu);
            res.chunks_quarantined++;
        }
    }

    pthread_mutex_lock(&ec->mu);
    for (uint32_t ch = 0u; ch < ec->n_t2_chunks; ch++) {
        if (ec->t2_chunks[ch].state == EC_CHUNK_ACTIVE) res.chunks_active++;
    }
    res.base_chunks_kept = (min_base_chunks <= res.chunks_active)
                         ? min_base_chunks : res.chunks_active;
    if (res.chunks_shrunk > 0u || res.chunks_quarantined > 0u) {
        ec->elastic_shrunk = true;
        ec->stat_elastic_dmabuf_bytes += res.dmabuf_bytes_reclaimed;
    }
    ec->stat_elastic_shrinks++;
    pthread_mutex_unlock(&ec->mu);

    if (out) *out = res;
    return res.dmabuf_bytes_reclaimed + res.madvise_bytes_reclaimed;
}

uint64_t q4_ecache_elastic_regrow_dmabuf(q4_expert_cache_t *ec,
                                         uint32_t max_chunks_to_regrow,
                                         q4_ecache_elastic_dmabuf_result_t *out) {
    q4_ecache_elastic_dmabuf_result_t res;
    memset(&res, 0, sizeof(res));
    if (!ec) {
        if (out) *out = res;
        return 0ULL;
    }

    /* 1. Retry any previously quarantined SMMU mappings first */
    res.chunks_quarantine_recovered = ec_retry_smmu_quarantine(ec);

    uint32_t cand_idx[Q4_MAX_MEM_REGIONS];
    size_t   cand_sz[Q4_MAX_MEM_REGIONS];
    uint32_t cand_rgn[Q4_MAX_MEM_REGIONS];
    bool     cand_ext40[Q4_MAX_MEM_REGIONS];
    uint32_t n_cand = 0u;
    q4_ecache_chunk_ops_t ops;

    pthread_mutex_lock(&ec->mu);
    ops = ec->chunk_ops;
    res.chunks_total = ec->n_t2_chunks;
    /* Strict SMMU safety invariant: never allocate/map fresh DMA-BUF slabs while ANY
     * prior failed-unmap chunk remains stuck in SMMU quarantine! */
    const uint32_t regrow_cap = (max_chunks_to_regrow == 0u) ? ec->n_t2_chunks : max_chunks_to_regrow;
    if (ops.alloc_and_map_chunk && ec->t2_slots && ec->smmu_q.active_count == 0u) {
        for (uint32_t ch = 0u; ch < ec->n_t2_chunks && n_cand < regrow_cap; ch++) {
            const ec_t2_chunk_t *ck = &ec->t2_chunks[ch];
            if (ck->state == EC_CHUNK_SHRUNK && ck->is_dmabuf && ck->orig_size_bytes > 0u) {
                const size_t full_sz = (ck->backing_size_bytes >= ck->orig_size_bytes)
                                     ? ck->backing_size_bytes : ck->orig_size_bytes;
                cand_idx[n_cand]   = ch;
                cand_sz[n_cand]    = full_sz;
                cand_rgn[n_cand]   = ck->orig_region_id;
                cand_ext40[n_cand] = (ck->is_ext40 != 0u);
                n_cand++;
            }
        }
    }
    pthread_mutex_unlock(&ec->mu);

    for (uint32_t i = 0u; i < n_cand; i++) {
        q4_rpc_chunk_desc_t nd;
        memset(&nd, 0, sizeof(nd));
        nd.dmabuf_fd = -1;
        int arc = ops.alloc_and_map_chunk(ops.user, cand_idx[i], cand_sz[i],
                                          cand_rgn[i], cand_ext40[i], &nd);
        if (arc != 0 || !nd.host_ptr || nd.size_bytes < cand_sz[i]) {
            /* Stop cleanly on deterministic headroom/budget refusal (never probe-to-OOM!) */
            break;
        }

        /* Defense-in-depth SMMU quarantine block check before exposing new fd/VA */
        bool blocked = false;
        pthread_mutex_lock(&ec->mu);
        if (q4_smmu_quarantine_is_fd_blocked(&ec->smmu_q, nd.dmabuf_fd) ||
            q4_smmu_quarantine_is_va_blocked(&ec->smmu_q, nd.dsp_addr, (uint64_t)nd.size_bytes)) {
            blocked = true;
        }
        pthread_mutex_unlock(&ec->mu);
        if (blocked) {
            if (ops.unmap_and_free_chunk) {
                int32_t dummy_rc = 0;
                int urc = ops.unmap_and_free_chunk(ops.user, cand_idx[i], &nd, cand_ext40[i], &dummy_rc);
                if (urc != 0) {
                    pthread_mutex_lock(&ec->mu);
                    (void)q4_smmu_quarantine_add(&ec->smmu_q, nd.dmabuf_fd, nd.dsp_addr,
                                                 (uint64_t)nd.size_bytes,
                                                 dummy_rc ? dummy_rc : (int32_t)urc,
                                                 cand_ext40[i] ? 1u : 0u);
                    ec_t2_chunk_t *qck = &ec->t2_chunks[cand_idx[i]];
                    qck->state = EC_CHUNK_QUARANTINED;
                    qck->desc  = nd;
                    pthread_mutex_unlock(&ec->mu);
                }
            }
            break;
        }

        pthread_mutex_lock(&ec->mu);
        ec_t2_chunk_t *ck = &ec->t2_chunks[cand_idx[i]];
        ck->desc  = nd;
        ck->state = EC_CHUNK_ACTIVE;

        const uint32_t s_lo = ck->first_slot;
        const uint32_t s_hi = (s_lo + ck->slot_count <= ec->t2_total)
                            ? (s_lo + ck->slot_count) : ec->t2_total;
        for (uint32_t tid = s_lo; tid < s_hi; tid++) {
            ec_t2_slot_t *s = &ec->t2_slots[tid];
            if ((size_t)s->chunk_offset + (size_t)s->stride_bytes > nd.size_bytes) continue;
            s->region_id         = nd.region_id;
            s->dmabuf_fd         = nd.dmabuf_fd;
            s->host_ptr          = nd.host_ptr + s->chunk_offset;
            s->dsp_addr          = nd.dsp_addr ? (nd.dsp_addr + (uint64_t)s->chunk_offset) : 0ULL;
            s->seg               = EC_SEG_NONE;
            s->expert_key        = EC_INVALID_KEY;
            s->in_flight         = 0u;
            s->prefetched        = 0u;
            s->cold_admit        = 0u;
            s->needs_dmabuf_sync = 0u;
            s->sh_pub_queued     = 0u;
            s->freq              = 0u;
            s->decay_score       = 0.0;
            s->prev              = EC_INVALID_SLOT;
            s->next              = EC_INVALID_SLOT;
            if (ec->t2_ready) {
                atomic_store_explicit(&ec->t2_ready[tid], 0u, memory_order_release);
            }
            uint32_t ci = (uint32_t)s->size_class;
            if (ci < ec->num_classes) {
                t2l_push_back(ec->t2_slots, &ec->t2_cls[ci].free_list, tid);
                ec->t2_cls[ci].total_slots++;
                ec->t2_cls[ci].prot_cap = (ec->t2_cls[ci].total_slots * 3u) / 4u;
            }
            if (ec->sh_slots && ec->t1_total + tid < ec->sh_max_slots) {
                q4_exp_slot_t *ds = &ec->sh_slots[ec->t1_total + tid];
                ds->packed_key = 0xFFFFFFFFu;
                ds->dsp_vaddr  = s->dsp_addr;
                ds->region_id  = s->region_id;
                ds->byte_size  = s->stride_bytes;
                ds->generation++;
                __atomic_store_n(&ds->state, Q4_SLOT_EMPTY, __ATOMIC_RELEASE);
            }
            ec->t2_active_slots++;
            res.slots_regrown++;
        }
        ec_arm64_dsb_osh();
        pthread_mutex_unlock(&ec->mu);

        res.chunks_regrown++;
        res.dmabuf_bytes_regrown += (uint64_t)nd.size_bytes;
    }

    pthread_mutex_lock(&ec->mu);
    uint32_t active = 0u;
    for (uint32_t ch = 0u; ch < ec->n_t2_chunks; ch++) {
        if (ec->t2_chunks[ch].state == EC_CHUNK_ACTIVE) active++;
    }
    res.chunks_active = active;
    if (active == ec->n_t2_chunks && ec->smmu_q.active_count == 0u) {
        ec->elastic_shrunk = false;
    }
    pthread_mutex_unlock(&ec->mu);

    if (out) *out = res;
    return res.dmabuf_bytes_regrown;
}

/* #1541 V2.2-2 + P0-1: Elastic ~10 ms Tier-2 warm shrink/reclaim:
 *   1. Anonymous host-RAM Tier-2 slots (dmabuf_fd < 0): madvise(MADV_DONTNEED)
 *   2. DMA-BUF Tier-2 growth chunks (dmabuf_fd >= 0): real chunk-paged HAP_MEM_UNMAP +
 *      fastrpc_munmap + rpcmem_free via q4_ecache_elastic_shrink_dmabuf()! */
uint64_t q4_ecache_elastic_shrink(q4_expert_cache_t *ec, uint32_t *out_slots_evicted) {
    if (out_slots_evicted) *out_slots_evicted = 0u;
    if (!ec) return 0ULL;

    pthread_mutex_lock(&ec->mu);
    const uint32_t base_keep = ec->t2_base_chunks;
    pthread_mutex_unlock(&ec->mu);

    q4_ecache_elastic_dmabuf_result_t dres;
    uint64_t total_reclaimed = q4_ecache_elastic_shrink_dmabuf(ec, 0ULL, base_keep, &dres);
    if (out_slots_evicted) *out_slots_evicted = dres.slots_evicted;
    return total_reclaimed;
}

void q4_ecache_elastic_reclaim(q4_expert_cache_t *ec) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    const bool has_regrow = (ec->chunk_ops.alloc_and_map_chunk != NULL);
    if (!has_regrow) {
        uint32_t active = 0u;
        for (uint32_t ch = 0u; ch < ec->n_t2_chunks; ch++) {
            if (ec->t2_chunks[ch].state == EC_CHUNK_ACTIVE) active++;
        }
        if (active == ec->n_t2_chunks && ec->smmu_q.active_count == 0u) {
            ec->elastic_shrunk = false;
        }
    }
    pthread_mutex_unlock(&ec->mu);
    if (has_regrow) {
        (void)q4_ecache_elastic_regrow_dmabuf(ec, 0u, NULL);
    }
}

/* ============================================================================
 * #1689 D6c (Strata v0.2.37): Prefill-Warmed Hot-LRU Seeding from Pass-B Hist
 *   - Uses prompt-observed expert routing histograms from Pass-B CSR to warm
 *     key_freq / decayed key_freq_w scores and promote resident top-M experts
 *     from probationary -> protected MRU head so Decode Step 1+ avoids cold
 *     UFS misses on partial-fit 12 GB configs (zero overhead on 100%-pinned).
 * ============================================================================ */
uint32_t q4_ecache_seed_from_pass_b_hist(q4_expert_cache_t *ec,
                                         uint32_t layer_id,
                                         const uint32_t *expert_counts,
                                         uint32_t n_experts,
                                         uint32_t top_m_promote) {
    if (!ec || !expert_counts || layer_id >= ec->num_layers) return 0u;
    if (atomic_load_explicit(&ec->all_pinned_atomic, memory_order_relaxed) != 0u) return 0u;

    uint32_t n_e = (n_experts < ec->experts_per_layer) ? n_experts : ec->experts_per_layer;
    if (n_e == 0u) return 0u;
    if (n_e > 256u) n_e = 256u;

    uint16_t order[256];
    uint32_t n_nz = 0u;
    uint32_t max_cnt = 0u;
    for (uint32_t e = 0u; e < n_e; e++) {
        if (expert_counts[e] > 0u) {
            order[n_nz++] = (uint16_t)e;
            if (expert_counts[e] > max_cnt) max_cnt = expert_counts[e];
        }
    }
    if (n_nz == 0u || max_cnt == 0u) return 0u;

    /* Deterministic insertion sort descending by (count, -eid) */
    for (uint32_t i = 1u; i < n_nz; i++) {
        uint16_t ke = order[i];
        uint32_t kc = expert_counts[ke];
        uint32_t j  = i;
        while (j > 0u) {
            uint16_t pe = order[j - 1u];
            uint32_t pc = expert_counts[pe];
            if (pc > kc || (pc == kc && pe <= ke)) break;
            order[j] = pe;
            j--;
        }
        order[j] = ke;
    }

    uint32_t prom_lim = (top_m_promote == 0u || top_m_promote > n_nz) ? n_nz : top_m_promote;
    uint32_t seeded = 0u;

    pthread_mutex_lock(&ec->mu);
    const double base_w = (ec->cur_freq_weight > 0.0) ? ec->cur_freq_weight : 1.0;
    for (uint32_t r = 0u; r < n_nz; r++) {
        const uint32_t e   = order[r];
        const uint32_t cnt = expert_counts[e];
        const uint32_t key = layer_id * ec->experts_per_layer + e;
        if (key >= ec->num_experts_total) continue;

        ec->key_freq[key] += (uint64_t)cnt;
        const double bonus = base_w * (0.5 + 0.5 * ((double)cnt / (double)max_cnt));
        if (ec->key_freq_w[key] < bonus) ec->key_freq_w[key] = bonus;

        if (r >= prom_lim) continue;

        const uint32_t sid = ec->key_to_t1 ? ec->key_to_t1[key] : EC_INVALID_SLOT;
        if (sid != EC_INVALID_SLOT && sid < ec->t1_total) {
            ec_slot_t *s = &ec->t1_slots[sid];
            if (s->in_flight == 0u && s->seg != EC_SEG_PINNED) {
                uint32_t ci = (uint32_t)s->size_class;
                if (ci < ec->num_classes) {
                    ec_class_t *cl = &ec->t1_cls[ci];
                    s->cold_admit  = 0u;
                    s->decay_score = ec->key_freq_w[key];
                    s->freq        = (ec->key_freq[key] > UINT32_MAX) ? UINT32_MAX : (uint32_t)ec->key_freq[key];
                    if (s->seg == EC_SEG_PROB) {
                        t1l_remove(ec->t1_slots, &cl->prob, sid);
                        if (cl->prot_cap > 0u && cl->prot.count >= cl->prot_cap &&
                            cl->prot.tail != EC_INVALID_SLOT) {
                            uint32_t dem = cl->prot.tail;
                            t1l_remove(ec->t1_slots, &cl->prot, dem);
                            ec->t1_slots[dem].seg = EC_SEG_PROB;
                            t1l_push_front(ec->t1_slots, &cl->prob, dem);
                        }
                        s->seg = EC_SEG_PROT;
                        t1l_push_front(ec->t1_slots, &cl->prot, sid);
                        seeded++;
                    } else if (s->seg == EC_SEG_PROT) {
                        t1l_remove(ec->t1_slots, &cl->prot, sid);
                        t1l_push_front(ec->t1_slots, &cl->prot, sid);
                        seeded++;
                    }
                }
            }
            continue;
        }

        const uint32_t tid = ec->key_to_t2 ? ec->key_to_t2[key] : EC_INVALID_SLOT;
        if (tid != EC_INVALID_SLOT && tid < ec->t2_total && ec->t2_slots) {
            ec_t2_slot_t *ts = &ec->t2_slots[tid];
            if (ts->in_flight == 0u && ts->seg != EC_SEG_PINNED) {
                uint32_t ci = (uint32_t)ts->size_class;
                if (ci < ec->num_classes) {
                    ec_class_t *tcl = &ec->t2_cls[ci];
                    ts->cold_admit  = 0u;
                    ts->decay_score = ec->key_freq_w[key];
                    ts->freq        = (ec->key_freq[key] > UINT32_MAX) ? UINT32_MAX : (uint32_t)ec->key_freq[key];
                    if (ts->seg == EC_SEG_PROB) {
                        t2l_remove(ec->t2_slots, &tcl->prob, tid);
                        if (tcl->prot_cap > 0u && tcl->prot.count >= tcl->prot_cap &&
                            tcl->prot.tail != EC_INVALID_SLOT) {
                            uint32_t dem = tcl->prot.tail;
                            t2l_remove(ec->t2_slots, &tcl->prot, dem);
                            ec->t2_slots[dem].seg = EC_SEG_PROB;
                            t2l_push_front(ec->t2_slots, &tcl->prob, dem);
                        }
                        ts->seg = EC_SEG_PROT;
                        t2l_push_front(ec->t2_slots, &tcl->prot, tid);
                        seeded++;
                    } else if (ts->seg == EC_SEG_PROT) {
                        t2l_remove(ec->t2_slots, &tcl->prot, tid);
                        t2l_push_front(ec->t2_slots, &tcl->prot, tid);
                        seeded++;
                    }
                }
            }
        }
    }
    pthread_mutex_unlock(&ec->mu);
    return seeded;
}

/* ============================================================================
 * #1693 (Strata#8399): --kv-grow Hot MoE Expert Retention Guard
 *   - Protects the top hot_zipf_reserve_frac fraction of resident Tier-2 MoE
 *     experts (ranked by protected-SLRU segment, decayed Zipf score, & hit
 *     frequency) from eviction while selectively reclaiming cold-tail T2 slots
 *     via madvise(MADV_DONTNEED) to make room for 128K-1M KV cache growth on
 *     12 GB phones without trashing hot Zipf decode hit rates!
 * ============================================================================ */
typedef struct ec_kv_guard_cand {
    uint32_t slot_id;
    uint8_t  is_prot;
    double   decay_score;
    uint64_t freq;
} ec_kv_guard_cand_t;

static int ec_kv_guard_cmp_desc(const void *pa, const void *pb) {
    const ec_kv_guard_cand_t *a = (const ec_kv_guard_cand_t *)pa;
    const ec_kv_guard_cand_t *b = (const ec_kv_guard_cand_t *)pb;
    if (a->is_prot != b->is_prot) return (a->is_prot > b->is_prot) ? -1 : 1;
    if (a->decay_score != b->decay_score) return (a->decay_score > b->decay_score) ? -1 : 1;
    if (a->freq != b->freq) return (a->freq > b->freq) ? -1 : 1;
    return (a->slot_id < b->slot_id) ? -1 : ((a->slot_id > b->slot_id) ? 1 : 0);
}

int q4_ecache_guard_kv_growth(q4_expert_cache_t *ec,
                              uint64_t kv_grow_bytes,
                              double hot_zipf_reserve_frac,
                              q4_ecache_kv_guard_result_t *out) {
    q4_ecache_kv_guard_result_t res;
    memset(&res, 0, sizeof(res));
    if (!ec) {
        if (out) *out = res;
        return -1;
    }

    double reserve = (hot_zipf_reserve_frac <= 0.0) ? 0.35 : hot_zipf_reserve_frac;
    if (reserve < 0.15) reserve = 0.15;
    if (reserve > 0.85) reserve = 0.85;

    q4_ecache_drain_prefetch(ec);
    const size_t ps = q4_page_align_bytes();

    pthread_mutex_lock(&ec->mu);
    uint32_t n_cap = ec->t2_total;
    ec_kv_guard_cand_t *cands = (n_cap > 0u)
        ? (ec_kv_guard_cand_t *)malloc((size_t)n_cap * sizeof(ec_kv_guard_cand_t))
        : NULL;
    if (n_cap > 0u && !cands) {
        pthread_mutex_unlock(&ec->mu);
        if (out) *out = res;
        return -1;
    }

    uint32_t n_res = 0u;
    for (uint32_t i = 0u; i < ec->t2_total; i++) {
        const ec_t2_slot_t *s = &ec->t2_slots[i];
        if (s->dmabuf_fd >= 0 || s->in_flight > 0u ||
            s->seg == EC_SEG_PINNED || s->seg == EC_SEG_DETACHED) continue;
        if (s->expert_key == EC_INVALID_KEY || (uint32_t)s->size_class >= ec->num_classes) continue;
        uint32_t key = s->expert_key;
        uint64_t kf  = (ec->key_freq && key < ec->num_experts_total) ? ec->key_freq[key] : (uint64_t)s->freq;
        double   kw  = (ec->key_freq_w && key < ec->num_experts_total && ec->key_freq_w[key] > s->decay_score)
                       ? ec->key_freq_w[key] : s->decay_score;
        cands[n_res].slot_id     = i;
        cands[n_res].is_prot     = (s->seg == EC_SEG_PROT) ? 1u : 0u;
        cands[n_res].decay_score = kw;
        cands[n_res].freq        = kf;
        n_res++;
    }
    res.resident_before = n_res;

    if (n_res == 0u) {
        free(cands);
        res.budget_met = (kv_grow_bytes == 0u);
        pthread_mutex_unlock(&ec->mu);
        if (out) *out = res;
        return 0;
    }

    qsort(cands, n_res, sizeof(ec_kv_guard_cand_t), ec_kv_guard_cmp_desc);

    uint32_t n_protect = (uint32_t)ceil((double)n_res * reserve);
    if (n_protect < 1u) n_protect = 1u;
    if (n_protect > n_res) n_protect = n_res;

    /* Promote/pin protected hot Zipf experts to protected MRU head so normal LRU preserves them */
    for (uint32_t k = 0u; k < n_protect; k++) {
        uint32_t sid = cands[k].slot_id;
        ec_t2_slot_t *s = &ec->t2_slots[sid];
        uint32_t ci = (uint32_t)s->size_class;
        ec_class_t *tcl = &ec->t2_cls[ci];
        if (s->seg == EC_SEG_PROB) {
            t2l_remove(ec->t2_slots, &tcl->prob, sid);
            s->seg = EC_SEG_PROT;
            t2l_push_front(ec->t2_slots, &tcl->prot, sid);
        } else if (s->seg == EC_SEG_PROT) {
            t2l_remove(ec->t2_slots, &tcl->prot, sid);
            t2l_push_front(ec->t2_slots, &tcl->prot, sid);
        }
        s->cold_admit = 0u;
        res.protected_hot_slots++;
        res.protected_bytes += (uint64_t)s->stride_bytes;
    }

    /* Evict coldest tail experts [n_res-1 .. n_protect] until kv_grow_bytes reclaimed */
    for (uint32_t rev = n_res; rev > n_protect && res.reclaimed_bytes < kv_grow_bytes; rev--) {
        uint32_t sid = cands[rev - 1u].slot_id;
        ec_t2_slot_t *s = &ec->t2_slots[sid];
        uint32_t ci = (uint32_t)s->size_class;
        ec_class_t *tcl = &ec->t2_cls[ci];

        if (s->seg == EC_SEG_PROB)      t2l_remove(ec->t2_slots, &tcl->prob, sid);
        else if (s->seg == EC_SEG_PROT) t2l_remove(ec->t2_slots, &tcl->prot, sid);

        uint32_t key = s->expert_key;
        if (key < ec->num_experts_total && ec->key_to_t2 && ec->key_to_t2[key] == sid) {
            ec->key_to_t2[key] = EC_INVALID_SLOT;
        }
        if (ec->sh_lookup && ec->sh_slots && key < ec->num_experts_total) {
            uint32_t sh_id = ec->t1_total + sid;
            if (sh_id < ec->sh_max_slots && ec->sh_lookup[key] == sh_id) {
                ec->sh_lookup[key] = Q4_SLOT_INVALID;
                ec->sh_slots[sh_id].state = Q4_SLOT_EMPTY;
            }
        }
        s->expert_key        = EC_INVALID_KEY;
        s->seg               = EC_SEG_NONE;
        s->prefetched        = 0u;
        s->cold_admit        = 0u;
        s->needs_dmabuf_sync = 0u;
        s->sh_pub_queued     = 0u;
        s->freq              = 0u;
        s->decay_score       = 0.0;
        if (ec->t2_ready) {
            atomic_store_explicit(&ec->t2_ready[sid], 0u, memory_order_release);
        }
        t2l_push_back(ec->t2_slots, &tcl->free_list, sid);
        if (ec->t2_used > 0u) ec->t2_used--;
        res.evicted_cold_slots++;

        uint64_t slot_reclaimed = 0ULL;
        if (s->host_ptr != NULL && s->stride_bytes > 0u) {
#if defined(MADV_DONTNEED)
            uintptr_t lo = ((uintptr_t)s->host_ptr + (ps - 1u)) & ~(ps - 1u);
            uintptr_t hi = ((uintptr_t)(s->host_ptr + s->stride_bytes)) & ~(ps - 1u);
            if (hi > lo) {
                size_t adv = (size_t)(hi - lo);
                if (madvise((void *)lo, adv, MADV_DONTNEED) == 0) {
                    slot_reclaimed = (uint64_t)adv;
                }
            }
#else
            (void)ps;
            slot_reclaimed = (uint64_t)s->stride_bytes;
#endif
        }
        res.reclaimed_bytes += slot_reclaimed;
    }

    ec->stat_elastic_madvise_bytes += res.reclaimed_bytes;
    res.budget_met = (res.reclaimed_bytes >= kv_grow_bytes);
    free(cands);
    pthread_mutex_unlock(&ec->mu);

    if (out) *out = res;
    return 0;
}

/* ============================================================================
 * Cross-Layer Async MoE Lookahead & Sub-Chunked Cold-Miss Bridge (MobiInfer#535/#496)
 *   - Strictly additive, zero-impact when lookahead == NULL or all_experts_pinned.
 *   - Unused speculative prefetches ONLY use dedicated staging slots (d05_stg) or
 *     FREE probationary-tail slots (prefetched=1, cold_admit=1): NEVER evicts hot
 *     Arabic/English/Code core experts in EC_SEG_PROT or EC_SEG_PINNED!
 * ============================================================================ */

void q4_ecache_bind_lookahead(struct q4_expert_cache *ec, q4_moe_lookahead_t *la) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    ec->lookahead = la;
    pthread_mutex_unlock(&ec->mu);
}

void q4_ecache_get_layer_resident_mask(struct q4_expert_cache *ec,
                                       uint32_t layer_id,
                                       uint8_t out_mask256[256]) {
    q4_ecache_d05_get_resident_mask(ec, layer_id, out_mask256);
}

int q4_ecache_get_expert_loc(const struct q4_expert_cache *ec,
                             uint32_t layer_id,
                             uint16_t expert_id,
                             q4_ml_io_desc_t *out_desc) {
    if (!ec || !out_desc || layer_id >= ec->num_layers || expert_id >= ec->experts_per_layer) {
        return -1;
    }
    const uint32_t key = layer_id * ec->experts_per_layer + (uint32_t)expert_id;
    if (key >= ec->num_experts_total || !ec->locs) return -1;
    out_desc->layer_id    = (uint16_t)layer_id;
    out_desc->expert_id   = expert_id;
    out_desc->file_offset = ec->locs[key].file_offset;
    out_desc->byte_len    = ec->locs[key].aligned_size;
    return (out_desc->byte_len > 0u) ? 0 : -1;
}

int q4_ecache_get_fd(const struct q4_expert_cache *ec, bool *out_o_direct) {
    if (!ec) {
        if (out_o_direct) *out_o_direct = false;
        return -1;
    }
    if (out_o_direct) *out_o_direct = ec->o_direct;
    return ec->fd;
}

/* Enqueue predicted uncached cold experts into FREE probationary-tail T2/T1 slots ONLY
 * (0 evictions of hot EC_SEG_PROT/EC_SEG_PINNED Arabic/Code experts!). */
static uint32_t ec_lookahead_enqueue_free_slots(q4_expert_cache_t *ec,
                                                const q4_ml_candidate_t *cands,
                                                uint32_t n_cands) {
    if (!ec || !cands || n_cands == 0u) return 0u;

    /* Backpressure: never let speculative lookahead compete with queued demand misses */
    pthread_mutex_lock(&ec->q_mu);
    const size_t demand_qlen = ec->q_count;
    pthread_mutex_unlock(&ec->q_mu);
    if (demand_qlen > 0u) {
        atomic_fetch_add_explicit(&ec->stat_prefetch_skipped_busy, 1ULL, memory_order_relaxed);
        return 0u;
    }

    ec_io_task_t tasks[Q4_ML_TOP_K * 2u];
    uint32_t n_tasks = 0u;
    const bool want_ioctl = ec_need_dmabuf_sync(ec);

    pthread_mutex_lock(&ec->mu);
    for (uint32_t i = 0u; i < n_cands && n_tasks < (Q4_ML_TOP_K * 2u); i++) {
        const uint32_t lid = (uint32_t)cands[i].layer_id;
        const uint32_t eid = (uint32_t)cands[i].expert_id;
        if (lid >= ec->num_layers || eid >= ec->experts_per_layer) continue;
        const uint32_t key = lid * ec->experts_per_layer + eid;
        if (key >= ec->num_experts_total || !ec->locs || ec->locs[key].aligned_size == 0u) continue;
        if (ec->key_to_t1[key] != EC_INVALID_SLOT || ec->key_to_t2[key] != EC_INVALID_SLOT) {
            continue;
        }
        bool in_stg = false;
        for (uint32_t g = 0u; g < ec->d05_stg_count; g++) {
            uint32_t sst = ec_stg_state(atomic_load_explicit(&ec->d05_stg[g].state_gen,
                                                             memory_order_acquire));
            if (sst != EC_STG_FREE && ec->d05_stg[g].expert_key == key) {
                in_stg = true;
                break;
            }
        }
        if (in_stg) continue;
        const uint32_t ci = ec->key_class[key];
        if (ci >= ec->num_classes) continue;
        bool placed = false;

        /* Prefer FREE T2 slots at probationary tail (cold_admit=1, prefetched=1) */
        for (uint32_t c = ci; c < ec->num_classes && !placed; c++) {
            if (ec->t2_cls[c].free_list.count > 0u && ec_ensure_deferred_cap_locked(ec, 1u)) {
                uint32_t tid = t2l_pop_front(ec->t2_slots, &ec->t2_cls[c].free_list);
                ec_t2_slot_t *ts = &ec->t2_slots[tid];
                const bool need_sync = want_ioctl && (ts->dmabuf_fd >= 0);
                ts->expert_key        = key;
                ts->in_flight         = 1u;
                ts->prefetched        = 1u;
                ts->cold_admit        = 1u;
                ts->needs_dmabuf_sync = need_sync ? 1u : 2u;
                ts->freq              = 0u;
                ts->decay_score       = 0.0;
                ts->seg               = EC_SEG_PROB;
                t2l_push_back(ec->t2_slots, &ec->t2_cls[c].prob, tid);
                ec->key_to_t2[key] = tid;
                ec->t2_used++;
                atomic_store_explicit(&ec->t2_ready[tid], 0u, memory_order_relaxed);
                ec_deferred_slot_t *df = &ec->deferred_slots[ec->deferred_cnt++];
                df->is_t2 = 1u; df->slot_id = tid; df->dmabuf_fd = ts->dmabuf_fd;

                ec_io_task_t *tk = &tasks[n_tasks++];
                memset(tk, 0, sizeof(*tk));
                tk->kind              = EC_TASK_UFS_TO_T2;
                tk->is_prefetch       = 1u;
                tk->defer_dmabuf_sync = 1u;
                tk->slot_id           = tid;
                tk->t2_src_id         = EC_INVALID_SLOT;
                tk->file_offset       = ec->locs[key].file_offset;
                tk->read_bytes        = ec->locs[key].aligned_size;
                tk->dst_ptr           = ts->host_ptr;
                tk->dmabuf_fd         = ts->dmabuf_fd;
                tk->dsp_vaddr         = ts->dsp_addr;
                placed = true;
            }
        }
        /* Fallback to FREE T1 slots at probationary tail (never evict live T1!) */
        for (uint32_t c = ci; c < ec->num_classes && !placed; c++) {
            if (ec->t1_cls[c].free_list.count > 0u && ec_ensure_deferred_cap_locked(ec, 1u)) {
                uint32_t sid = t1l_pop_front(ec->t1_slots, &ec->t1_cls[c].free_list);
                ec_slot_t *s = &ec->t1_slots[sid];
                const bool need_sync = want_ioctl && (s->dmabuf_fd >= 0);
                s->expert_key        = key;
                s->in_flight         = 1u;
                s->prefetched        = 1u;
                s->cold_admit        = 1u;
                s->needs_dmabuf_sync = need_sync ? 1u : 2u;
                s->freq              = 0u;
                s->decay_score       = 0.0;
                s->seg               = EC_SEG_PROB;
                t1l_push_back(ec->t1_slots, &ec->t1_cls[c].prob, sid);
                ec->key_to_t1[key] = sid;
                ec->t1_used++;
                atomic_store_explicit(&ec->ready_words[sid], 0u, memory_order_relaxed);
                ec_deferred_slot_t *df = &ec->deferred_slots[ec->deferred_cnt++];
                df->is_t2 = 0u; df->slot_id = sid; df->dmabuf_fd = s->dmabuf_fd;

                ec_io_task_t *tk = &tasks[n_tasks++];
                memset(tk, 0, sizeof(*tk));
                tk->kind              = EC_TASK_UFS_TO_T1;
                tk->is_prefetch       = 1u;
                tk->defer_dmabuf_sync = 1u;
                tk->slot_id           = sid;
                tk->t2_src_id         = EC_INVALID_SLOT;
                tk->file_offset       = ec->locs[key].file_offset;
                tk->read_bytes        = ec->locs[key].aligned_size;
                tk->dst_ptr           = s->host_ptr;
                tk->dmabuf_fd         = s->dmabuf_fd;
                tk->dsp_vaddr         = s->dsp_addr;
                placed = true;
            }
        }
        if (!placed) {
            atomic_fetch_add_explicit(&ec->stat_prefetch_skipped_busy, 1ULL, memory_order_relaxed);
        }
    }
    pthread_mutex_unlock(&ec->mu);

    if (n_tasks > 0u) {
        if (n_tasks > 1u) qsort(tasks, n_tasks, sizeof(ec_io_task_t), cmp_task_prio);
        atomic_fetch_add_explicit(&ec->prefetch_in_flight, n_tasks, memory_order_acq_rel);
        if (ec_enqueue_prefetch_tasks(ec, tasks, n_tasks) != 0) {
            atomic_fetch_sub_explicit(&ec->prefetch_in_flight, n_tasks, memory_order_acq_rel);
            ec_rollback_prefetch_tasks(ec, tasks, n_tasks);
            return 0u;
        }
        atomic_fetch_add_explicit(&ec->stat_prefetch_issued, (uint64_t)n_tasks, memory_order_relaxed);
    }
    return n_tasks;
}

uint32_t q4_ecache_dispatch_all_hit_lookahead(struct q4_expert_cache *ec,
                                              uint32_t cur_layer,
                                              uint32_t token_pos,
                                              const uint16_t *cur_eids,
                                              const float *cur_weights_opt,
                                              uint32_t n_cur,
                                              const float *h_l_opt,
                                              const q4_ml_router_weights_t *l1_router_opt,
                                              q4_ml_pred_result_t *out_pred) {
    if (out_pred) memset(out_pred, 0, sizeof(*out_pred));
    if (!ec || cur_layer >= ec->num_layers) return 0u;
    if (atomic_load_explicit(&ec->all_pinned_atomic, memory_order_acquire) != 0u) return 0u;

    pthread_mutex_lock(&ec->mu);
    q4_moe_lookahead_t *la = ec->lookahead;
    const uint32_t stg_cnt = ec->d05_stg_count;
    pthread_mutex_unlock(&ec->mu);
    if (!la) return 0u;

    /* 1. Feed ground-truth Layer cur_layer routing into online Markov + momentum tables */
    if (cur_eids && n_cur > 0u) {
        q4_moe_lookahead_observe_layer(la, cur_layer, token_pos, cur_eids,
                                       cur_weights_opt, n_cur, NULL);
    }
    if (cur_layer + 1u >= ec->num_layers) return 0u;

    /* 2. Snapshot live resident masks for L+1 and L+2 so only cold misses are prefetched */
    uint8_t mask_l1[256];
    uint8_t mask_l2[256];
    q4_ecache_d05_get_resident_mask(ec, cur_layer + 1u, mask_l1);
    const uint8_t *mask_l2_ptr = NULL;
    if (cur_layer + 2u < ec->num_layers) {
        q4_ecache_d05_get_resident_mask(ec, cur_layer + 2u, mask_l2);
        mask_l2_ptr = mask_l2;
    }

    q4_ml_pred_result_t pred;
    uint32_t n_tot = q4_moe_lookahead_predict(la, cur_layer, token_pos,
                                              cur_eids, cur_weights_opt, n_cur,
                                              h_l_opt, l1_router_opt,
                                              mask_l1, mask_l2_ptr, &pred);
    if (out_pred) *out_pred = pred;
    if (n_tot == 0u || pred.throttled) return 0u;

    /* 3. Prefer non-evicting dedicated staging ring (d05_stg) when attached;
     *    note q4_ecache_d05_enqueue() expires staging slots from other layers, so
     *    route L+1 to d05_stg (and L+2 to free T2/T1 slots), or route L+2 directly
     *    to d05_stg when L+1 is already 100% resident in RAM! */
    uint32_t dispatched = 0u;
    if (stg_cnt > 0u) {
        if (pred.n_l1 > 0u) {
            uint16_t eids_l1[Q4_ML_TOP_K];
            for (uint32_t i = 0u; i < pred.n_l1; i++) eids_l1[i] = pred.l1_cands[i].expert_id;
            dispatched += q4_ecache_d05_enqueue(ec, cur_layer + 1u, eids_l1, pred.n_l1);
            if (pred.n_l2 > 0u && cur_layer + 2u < ec->num_layers) {
                dispatched += ec_lookahead_enqueue_free_slots(ec, pred.l2_cands, pred.n_l2);
            }
        } else if (pred.n_l2 > 0u && cur_layer + 2u < ec->num_layers) {
            uint16_t eids_l2[Q4_ML_TOP_K];
            for (uint32_t i = 0u; i < pred.n_l2; i++) eids_l2[i] = pred.l2_cands[i].expert_id;
            dispatched += q4_ecache_d05_enqueue(ec, cur_layer + 2u, eids_l2, pred.n_l2);
        }
        return dispatched;
    }

    q4_ml_candidate_t combined[Q4_ML_TOP_K * 2u];
    uint32_t nc = 0u;
    for (uint32_t i = 0u; i < pred.n_l1 && nc < (Q4_ML_TOP_K * 2u); i++) {
        combined[nc++] = pred.l1_cands[i];
    }
    for (uint32_t i = 0u; i < pred.n_l2 && nc < (Q4_ML_TOP_K * 2u); i++) {
        combined[nc++] = pred.l2_cands[i];
    }
    return ec_lookahead_enqueue_free_slots(ec, combined, nc);
}

int q4_ecache_read_cold_misses_subchunked(struct q4_expert_cache *ec,
                                          q4_ml_streamer_t *streamer,
                                          uint32_t layer_id,
                                          const uint16_t *miss_eids,
                                          uint32_t n_misses,
                                          uint8_t *const *dst_ptrs,
                                          const bool *is_dmabuf_opt,
                                          q4_ml_wave_t *out_wave) {
    if (!ec || !streamer || !miss_eids || !dst_ptrs || !out_wave ||
        layer_id >= ec->num_layers || n_misses == 0u || n_misses > Q4_ML_MAX_WAVE_MISSES) {
        return -1;
    }
    q4_ml_miss_req_t reqs[Q4_ML_MAX_WAVE_MISSES];
    for (uint32_t i = 0u; i < n_misses; i++) {
        q4_ml_io_desc_t desc;
        if (q4_ecache_get_expert_loc(ec, layer_id, miss_eids[i], &desc) != 0 || !dst_ptrs[i]) {
            return -1;
        }
        reqs[i].layer_id    = desc.layer_id;
        reqs[i].expert_id   = desc.expert_id;
        reqs[i].byte_len    = desc.byte_len;
        reqs[i].file_offset = desc.file_offset;
        reqs[i].dst_ptr     = dst_ptrs[i];
        reqs[i].is_dmabuf   = is_dmabuf_opt ? is_dmabuf_opt[i] : false;
    }
    return q4_ml_streamer_submit_cold_wave(streamer, reqs, n_misses, out_wave);
}
