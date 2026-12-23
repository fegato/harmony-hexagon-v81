/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * agent_pool.c - Host Multi-Slot Q4State Pool & P0-Preempting Continuous Micro-Batch Scheduler
 *
 * Implements:
 *   1. Multi-slot Q4State residency pool (1..8 logical slots) with dynamic RAM-budgeted
 *      hot-slot cap (12 GB -> 2 hot slots + automatic LRU .q4pc spill/reload; 16 GB+ -> 4..8).
 *   2. <0.1 ms hot slot switch telemetry, per-slot radix/L0 prefix lineage, and grammar FSM handle.
 *   3. Instant P0 preemption (signals cooperative yield to running P1/P2, saves PREEMPTED state,
 *      serves P0 immediately, resumes P1/P2 with zero lost tokens) + starvation-free aging.
 *   4. B=1..4 continuous micro-batch planner grouping by priority & shared L0 prefix lineage.
 *   5. Per-agent and all-background instant kill switches + GET /api/v1/agents JSON serializer.
 */
#define _GNU_SOURCE
#include "agent_pool.h"

#include <ctype.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

typedef struct agent_slot {
    uint32_t              slot_id;
    bool                  in_use;
    char                  agent_id[Q4_AGENT_ID_MAX];
    _Atomic uint32_t      priority;
    q4_host_agent_state_t state;
    uint32_t              token_pos;
    uint32_t              queued_k_tokens;
    uint32_t              preempted_at_layer;
    uint32_t              pending_k_tokens;
    uint32_t              radix_node_id;
    uint32_t              age_ticks;
    uint64_t              l0_prefix_hash;
    uint64_t              state_bytes;
    uint64_t              dsp_arena_bytes;
    uint64_t              last_active_ns;
    double                last_switch_us;
    uint64_t              preempt_count;
    uint64_t              resume_count;
    uint64_t              spill_count;
    uint64_t              reload_count;

    int32_t              *tokens;
    uint32_t              n_tokens;
    uint32_t              tokens_cap;

    q4_prefix_state_t     hot_state;
    bool                  has_hot_state;
    bool                  dsp_slot_bound;
    bool                  spilled_to_pc;
    uint32_t              gdn_state_dtype;
    uint64_t              gdn_q8_saved_bytes;

    q4_grammar_fsm_t     *grammar_fsm;
    bool                  owns_grammar_fsm;

    bool                  waiting_turn;
    uint32_t              wait_age_ticks;
    uint64_t              wait_enq_seq;
    _Atomic bool          cancelled;
} agent_slot_t;

struct q4_agent_pool {
    pthread_mutex_t      mu;
    pthread_cond_t       cv;
    q4_prefix_cache_t   *spill_pc; /* non-owning pointer to engine's prefix cache */
    q4_engine_t         *dsp_eng;  /* non-owning pointer to attached DSP engine (#1452) */
    _Atomic uintptr_t    dsp_ctrl_ptr; /* lock-free cached q4_preempt_ctrl_t* */
    q4_agent_abort_cb_t  abort_cb;
    void                *abort_user;

    uint32_t             max_hot_slots;
    uint32_t             active_loaded_slot; /* slot currently mirrored in engine live state */
    uint64_t             wait_seq_gen;

    agent_slot_t         slots[Q4_AGENT_POOL_MAX_SLOTS];

    /* Atomic preemption & running-slot fast path (lock-free read in should_yield!) */
    _Atomic uint32_t     running_slot_id;
    _Atomic uint32_t     running_prio;
    _Atomic uint32_t     p0_waiters;
    _Atomic bool         p0_preempt_requested;
    _Atomic uint64_t     p0_interrupt_seq;

    /* Aggregate telemetry */
    uint64_t             total_preemptions;
    uint64_t             total_resumes;
    uint64_t             total_hot_switches;
    uint64_t             total_spills;
    uint64_t             total_reloads;
    uint64_t             total_cancels;
    uint64_t             total_microbatches;
    double               last_switch_us;
    double               max_hot_switch_us;
    /* EG-B8 (#1669): Opt-in q8_0 GDN state compaction for inactive B>=4 snapshots */
    q4_gdn_state_q8_mode_t gdn_q8_mode;
    uint64_t             total_gdn_q8_compactions;
    uint64_t             total_gdn_q8_bytes_saved;
    /* #1689 D6c (llm.asm#575): Chunked-prefill P0 decode interleaving counter */
    uint64_t             total_prefill_interleaves;
};

/* ============================================================================
 * Pure Helpers
 * ========================================================================== */

static inline q4_agent_prio_t slot_prio_load(const agent_slot_t *s) {
    return (q4_agent_prio_t)atomic_load_explicit(&s->priority, memory_order_acquire);
}

static inline void slot_prio_store(agent_slot_t *s, q4_agent_prio_t p) {
    atomic_store_explicit(&s->priority, (uint32_t)p, memory_order_release);
}

static uint64_t agent_id_fnv1a(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; p && *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static uint64_t state_total_bytes(const q4_prefix_state_t *st) {
    if (!st) return 0ULL;
    return st->kv_bytes + st->gdn_s_bytes + st->gdn_conv_bytes +
           st->ple_conv_bytes + st->aux_bytes;
}

static void slot_clear_hot_state(agent_slot_t *s) {
    if (!s) return;
    if (s->has_hot_state) {
        q4_prefix_state_free(&s->hot_state);
        s->has_hot_state = false;
    }
    s->state_bytes        = 0ULL;
    s->gdn_state_dtype    = Q4_GDN_STATE_DTYPE_FP32;
    s->gdn_q8_saved_bytes = 0ULL;
}

static void slot_sync_gdn_meta_locked(agent_slot_t *s) {
    if (!s || !s->has_hot_state) {
        if (s) {
            s->gdn_state_dtype    = Q4_GDN_STATE_DTYPE_FP32;
            s->gdn_q8_saved_bytes = 0ULL;
        }
        return;
    }
    s->gdn_state_dtype = s->hot_state.gdn_state_dtype;
    if (s->hot_state.gdn_state_dtype == Q4_GDN_STATE_DTYPE_Q8_0 &&
        s->hot_state.gdn_s_data && s->hot_state.gdn_s_bytes > 0ULL) {
        size_t n_f = 0u;
        if (q4_gdn_state_q8_0_peek_n_floats(s->hot_state.gdn_s_data,
                                            (size_t)s->hot_state.gdn_s_bytes, &n_f) == 0) {
            const uint64_t raw_b = (uint64_t)n_f * (uint64_t)sizeof(float);
            s->gdn_q8_saved_bytes = (raw_b > s->hot_state.gdn_s_bytes)
                                  ? (raw_b - s->hot_state.gdn_s_bytes) : 0ULL;
        } else {
            s->gdn_q8_saved_bytes = 0ULL;
        }
    } else {
        s->gdn_q8_saved_bytes = 0ULL;
    }
}

static uint32_t count_active_slots_locked(const q4_agent_pool_t *pool) {
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        if (pool->slots[i].in_use) n++;
    }
    return n;
}

static void compact_slot_if_eligible_locked(q4_agent_pool_t *pool, agent_slot_t *s) {
    if (!pool || !s || !s->in_use || !s->has_hot_state) return;
    if (s->hot_state.gdn_state_dtype != Q4_GDN_STATE_DTYPE_FP32 ||
        !s->hot_state.gdn_s_data || s->hot_state.gdn_s_bytes == 0ULL) {
        slot_sync_gdn_meta_locked(s);
        return;
    }
    uint64_t saved = 0ULL;
    if (q4_prefix_state_compact_gdn_q8_0(&s->hot_state, &saved) == 0 && saved > 0ULL) {
        s->state_bytes = state_total_bytes(&s->hot_state);
        s->gdn_state_dtype = s->hot_state.gdn_state_dtype;
        s->gdn_q8_saved_bytes = saved;
        pool->total_gdn_q8_compactions++;
        pool->total_gdn_q8_bytes_saved += saved;
    } else {
        slot_sync_gdn_meta_locked(s);
    }
}

static void maybe_compact_pool_locked(q4_agent_pool_t *pool) {
    if (!pool) return;
    const uint32_t active = count_active_slots_locked(pool);
    if (!q4_gdn_state_q8_should_compact(pool->gdn_q8_mode, active)) return;
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        if (pool->slots[i].in_use && pool->slots[i].has_hot_state) {
            compact_slot_if_eligible_locked(pool, &pool->slots[i]);
        }
    }
}

static void slot_clear_grammar(agent_slot_t *s) {
    if (!s) return;
    if (s->grammar_fsm && s->owns_grammar_fsm) {
        q4_grammar_fsm_destroy(s->grammar_fsm);
    }
    s->grammar_fsm      = NULL;
    s->owns_grammar_fsm = false;
}

static int slot_store_tokens(agent_slot_t *s, const int32_t *tokens, uint32_t n_tokens) {
    if (!s) return -1;
    if (!tokens || n_tokens == 0u) {
        s->n_tokens = 0u;
        return 0;
    }
    if (n_tokens > s->tokens_cap) {
        uint32_t nc = (s->tokens_cap > 0u) ? s->tokens_cap : 64u;
        while (nc < n_tokens) {
            if (nc > (UINT32_MAX / 2u)) { nc = n_tokens; break; }
            nc *= 2u;
        }
        int32_t *nb = (int32_t *)realloc(s->tokens, (size_t)nc * sizeof(int32_t));
        if (!nb) return -1;
        s->tokens     = nb;
        s->tokens_cap = nc;
    }
    memcpy(s->tokens, tokens, (size_t)n_tokens * sizeof(int32_t));
    s->n_tokens = n_tokens;
    return 0;
}

static void slot_reset_locked(agent_slot_t *s, uint32_t id) {
    slot_clear_hot_state(s);
    slot_clear_grammar(s);
    free(s->tokens);
    memset(s, 0, sizeof(*s));
    s->slot_id            = id;
    s->state              = Q4_HAGENT_IDLE;
    s->preempted_at_layer = Q4_AGENT_LAYER_NONE;
    atomic_init(&s->priority, (uint32_t)Q4_AGENT_PRIO_P2_BACKGROUND);
    atomic_init(&s->cancelled, false);
}

static void sanitize_agent_id(const char *src, char dst[Q4_AGENT_ID_MAX], uint32_t fallback_id) {
    if (!src || !src[0]) {
        snprintf(dst, Q4_AGENT_ID_MAX, "slot-%u", fallback_id);
        return;
    }
    /* Preserve valid UTF-8 (including Arabic/CJK/emoji) and spaces/punctuation while
     * stripping ASCII control characters. If truncated or empty after filtering, append
     * a collision-resistant FNV-1a hash of the raw ID so distinct inputs NEVER collide. */
    size_t j = 0u;
    bool truncated = false;
    bool stripped_any = false;
    for (size_t i = 0u; src[i] != '\0'; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c < 0x20u || c == 0x7Fu) {
            stripped_any = true;
            continue;
        }
        if (j + 1u >= Q4_AGENT_ID_MAX) {
            truncated = true;
            break;
        }
        dst[j++] = (char)c;
    }
    if (j == 0u) {
        snprintf(dst, Q4_AGENT_ID_MAX, "u-%016llx", (unsigned long long)agent_id_fnv1a(src));
        return;
    }
    dst[j] = '\0';
    if (truncated || stripped_any) {
        uint64_t h = agent_id_fnv1a(src);
        /* Leave room for "-XXXXXXXX" (9 bytes) + NUL and avoid splitting a UTF-8 codepoint */
        size_t keep = (j > (Q4_AGENT_ID_MAX - 10u)) ? (Q4_AGENT_ID_MAX - 10u) : j;
        if (keep < j) {
            while (keep > 0u && (((unsigned char)dst[keep] & 0xC0u) == 0x80u)) {
                keep--;
            }
        }
        snprintf(dst + keep, Q4_AGENT_ID_MAX - keep, "-%08x", (uint32_t)(h ^ (h >> 32)));
        return;
    }
}

uint32_t q4_agent_pool_select_hot_budget(double mem_total_mb,
                                         double mem_avail_mb,
                                         uint32_t requested_hot_slots) {
    /* 12 GB class (<14,000 MB total): cap at 2 hot slots (+ automatic .q4pc LRU spill) */
    uint32_t ceiling = 4u;
    uint32_t def_val = 4u;
    if (mem_total_mb > 0.0 && mem_total_mb < 14000.0) {
        ceiling = 2u;
        def_val = 2u;
    } else if (mem_total_mb >= 20000.0) {
        ceiling = Q4_AGENT_POOL_MAX_SLOTS; /* 8 hot slots on 24 GB+ devices */
        def_val = Q4_AGENT_POOL_MAX_SLOTS;
    } else {
        /* 16 GB class (14,000..20,000 MB, e.g. SM8850): 4 default, up to 8 when ample MemAvail */
        ceiling = (mem_avail_mb <= 0.0 || mem_avail_mb >= 3072.0) ? Q4_AGENT_POOL_MAX_SLOTS : 4u;
        def_val = (mem_avail_mb > 0.0 && mem_avail_mb < 1536.0) ? 2u : 4u;
    }

    /* Low available RAM safety brake (preserves headroom for Android OS / ZRAM) */
    if (mem_avail_mb > 0.0 && mem_avail_mb < 768.0) {
        if (ceiling > 2u) ceiling = 2u;
        if (def_val > 2u) def_val = 2u;
    }

    uint32_t out = (requested_hot_slots > 0u) ? requested_hot_slots : def_val;
    if (out > ceiling) out = ceiling;
    if (out > Q4_AGENT_POOL_MAX_SLOTS) out = Q4_AGENT_POOL_MAX_SLOTS;
    if (out < 1u) out = 1u;
    return out;
}

uint32_t q4_agent_pool_select_hot_budget_ex(double mem_total_mb,
                                            double mem_avail_mb,
                                            uint32_t requested_hot_slots,
                                            q4_gdn_state_q8_mode_t gdn_q8_mode) {
    if (gdn_q8_mode != Q4_GDN_Q8_OFF &&
        mem_total_mb > 0.0 && mem_total_mb < 14000.0 &&
        (mem_avail_mb <= 0.0 || mem_avail_mb >= 768.0)) {
        /* EG-B8 (#1669): 4 q8_0-compacted inactive slots use ~63.75 MiB (< 2 FP32 slots = 120 MiB!),
         * enabling 5-lane parallel agents (1 live FP32 on-DSP + 4 compacted hot) on 12 GB phones. */
        if (gdn_q8_mode == Q4_GDN_Q8_ON) {
            uint32_t out = (requested_hot_slots > 0u) ? requested_hot_slots : 4u;
            if (out > 4u) out = 4u;
            return out;
        }
        if (requested_hot_slots >= Q4_GDN_Q8_AUTO_MIN_SLOTS) {
            return 4u;
        }
    }
    return q4_agent_pool_select_hot_budget(mem_total_mb, mem_avail_mb, requested_hot_slots);
}

q4_agent_prio_t q4_agent_parse_prio(const char *s, q4_agent_prio_t def_val) {
    if (!s || !s[0]) return def_val;
    while (*s == ' ' || *s == '\t') s++;
    if (strncasecmp(s, "p0", 2) == 0 || strcasecmp(s, "user") == 0 ||
        strcasecmp(s, "voice") == 0 || strcasecmp(s, "high") == 0 ||
        strcmp(s, "0") == 0) {
        return Q4_AGENT_PRIO_P0_USER_VOICE;
    }
    if (strncasecmp(s, "p1", 2) == 0 || strcasecmp(s, "cua") == 0 ||
        strcasecmp(s, "interactive") == 0 || strcasecmp(s, "normal") == 0 ||
        strcmp(s, "1") == 0) {
        return Q4_AGENT_PRIO_P1_INTERACTIVE_CUA;
    }
    if (strncasecmp(s, "p2", 2) == 0 || strcasecmp(s, "bg") == 0 ||
        strcasecmp(s, "background") == 0 || strcasecmp(s, "low") == 0 ||
        strcmp(s, "2") == 0) {
        return Q4_AGENT_PRIO_P2_BACKGROUND;
    }
    return def_val;
}

const char *q4_agent_prio_name(q4_agent_prio_t p) {
    switch (p) {
        case Q4_AGENT_PRIO_P0_USER_VOICE:      return "p0";
        case Q4_AGENT_PRIO_P1_INTERACTIVE_CUA: return "p1";
        case Q4_AGENT_PRIO_P2_BACKGROUND:      return "p2";
        default:                               return "p2";
    }
}

const char *q4_agent_slot_state_name(q4_host_agent_state_t st) {
    switch (st) {
        case Q4_HAGENT_IDLE:      return "idle";
        case Q4_HAGENT_HOT:       return "hot";
        case Q4_HAGENT_RUNNING:   return "running";
        case Q4_HAGENT_PREEMPTED: return "preempted";
        case Q4_HAGENT_SPILLED:   return "spilled";
        default:                      return "idle";
    }
}

uint64_t q4_agent_hash_l0_prefix(const int32_t *tokens, uint32_t n_tokens) {
    if (!tokens || n_tokens == 0u) return 0ULL;
    const uint32_t lim = (n_tokens < 64u) ? n_tokens : 64u;
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0u; i < lim; i++) {
        uint32_t v = (uint32_t)tokens[i];
        h ^= (uint64_t)(v & 0xFFu);        h *= 1099511628211ULL;
        h ^= (uint64_t)((v >> 8) & 0xFFu); h *= 1099511628211ULL;
        h ^= (uint64_t)((v >> 16) & 0xFFu);h *= 1099511628211ULL;
        h ^= (uint64_t)((v >> 24) & 0xFFu);h *= 1099511628211ULL;
    }
    return (h == 0ULL) ? 1ULL : h;
}

/* ============================================================================
 * Internal LRU Hot-Budget Eviction & Spill Helpers (Caller holds pool->mu)
 * ========================================================================== */

static uint32_t count_hot_residents_locked(const q4_agent_pool_t *pool) {
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        if (pool->slots[i].in_use && pool->slots[i].has_hot_state) n++;
    }
    return n;
}

/* Evict one resident victim to spill_pc (.q4pc) if hot residents >= max_hot_slots.
 * Never evicts `exclude_slot_id` or a currently RUNNING slot; prefers lower priority
 * (P2 > P1 > P0), tie-breaking by oldest last_active_ns (true LRU). */
static void enforce_hot_budget_locked(q4_agent_pool_t *pool, uint32_t exclude_slot_id) {
    while (count_hot_residents_locked(pool) >= pool->max_hot_slots) {
        int victim = -1;
        for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
            const agent_slot_t *s = &pool->slots[i];
            if (!s->in_use || !s->has_hot_state || i == exclude_slot_id) continue;
            if (s->state == Q4_HAGENT_RUNNING) continue;
            if (victim < 0) {
                victim = (int)i;
            } else {
                const agent_slot_t *v = &pool->slots[victim];
                /* Evict lower priority first (larger enum value), then oldest LRU timestamp */
                const q4_agent_prio_t sp = slot_prio_load(s);
                const q4_agent_prio_t vp = slot_prio_load(v);
                if ((int)sp > (int)vp ||
                    (sp == vp && s->last_active_ns < v->last_active_ns)) {
                    victim = (int)i;
                }
            }
        }
        if (victim < 0) break;

        agent_slot_t *vs = &pool->slots[victim];
        if (pool->spill_pc && vs->tokens && vs->n_tokens > 0u) {
            /* Move-ownership spill into .q4pc (0 clone!) */
            int src = q4_prefix_cache_save_move(pool->spill_pc,
                                                vs->tokens, vs->n_tokens,
                                                Q4_PC_ANCHOR_EXACT,
                                                &vs->hot_state);
            vs->has_hot_state      = false;
            vs->state_bytes        = 0ULL;
            vs->gdn_state_dtype    = Q4_GDN_STATE_DTYPE_FP32;
            vs->gdn_q8_saved_bytes = 0ULL;
            vs->spilled_to_pc      = (src == 0);
        } else {
            slot_clear_hot_state(vs);
            vs->spilled_to_pc = false;
        }
        vs->state = Q4_HAGENT_SPILLED;
        vs->spill_count++;
        pool->total_spills++;
        if (pool->active_loaded_slot == (uint32_t)victim) {
            pool->active_loaded_slot = Q4_AGENT_SLOT_INVALID;
        }
    }
}

static void invoke_abort_cb(q4_agent_abort_cb_t cb, void *user) {
    if (cb) cb(user);
}

static inline void agent_pool_barrier(void) {
#if defined(__aarch64__)
    __asm__ __volatile__("dsb osh" ::: "memory");
#else
    atomic_thread_fence(memory_order_seq_cst);
#endif
}

static void refresh_dsp_ctrl_cache(q4_agent_pool_t *pool, q4_engine_t *eng) {
    if (!pool) return;
    q4_preempt_ctrl_t *ctrl = eng ? q4_engine_agent_preempt_ctrl(eng, NULL) : NULL;
    atomic_store_explicit(&pool->dsp_ctrl_ptr, (uintptr_t)ctrl, memory_order_release);
}

static uint32_t signal_dsp_p0_lockfree(q4_agent_pool_t *pool,
                                       uint32_t preempt_reason,
                                       uint32_t preempt_after_layer) {
    if (!pool) return 0u;
    q4_preempt_ctrl_t *ctrl =
        (q4_preempt_ctrl_t *)(uintptr_t)atomic_load_explicit(&pool->dsp_ctrl_ptr, memory_order_acquire);
    if (!ctrl) return 0u;
    __atomic_store_n(&ctrl->preempt_after_layer, preempt_after_layer, __ATOMIC_RELAXED);
    __atomic_store_n(&ctrl->preempt_reason, preempt_reason, __ATOMIC_RELAXED);
    __atomic_store_n(&ctrl->p0_req_timestamp_us, q4_now_ns() / 1000ULL, __ATOMIC_RELAXED);
    const uint32_t seq = __atomic_add_fetch(&ctrl->p0_interrupt_seq, 1u, __ATOMIC_ACQ_REL);
    agent_pool_barrier();
    return seq;
}

static void signal_dsp_cancel_mask_lockfree(q4_agent_pool_t *pool, uint32_t mask) {
    if (!pool || mask == 0u) return;
    q4_preempt_ctrl_t *ctrl =
        (q4_preempt_ctrl_t *)(uintptr_t)atomic_load_explicit(&pool->dsp_ctrl_ptr, memory_order_acquire);
    if (!ctrl) return;
    __atomic_fetch_or(&ctrl->cancel_slot_mask, mask, __ATOMIC_ACQ_REL);
    agent_pool_barrier();
}

/* ============================================================================
 * Pool Lifecycle
 * ========================================================================== */

q4_agent_pool_t *q4_agent_pool_create(uint32_t max_hot_slots, q4_prefix_cache_t *spill_pc) {
    q4_agent_pool_t *pool = (q4_agent_pool_t *)calloc(1, sizeof(*pool));
    if (!pool) return NULL;
    pthread_mutex_init(&pool->mu, NULL);
    pthread_cond_init(&pool->cv, NULL);
    pool->spill_pc = spill_pc;
    if (max_hot_slots == 0u) max_hot_slots = 4u;
    if (max_hot_slots > Q4_AGENT_POOL_MAX_SLOTS) max_hot_slots = Q4_AGENT_POOL_MAX_SLOTS;
    pool->max_hot_slots      = max_hot_slots;
    pool->active_loaded_slot = Q4_AGENT_SLOT_INVALID;
    atomic_init(&pool->running_slot_id, Q4_AGENT_SLOT_INVALID);
    atomic_init(&pool->running_prio, (uint32_t)Q4_AGENT_PRIO_P2_BACKGROUND);
    atomic_init(&pool->p0_waiters, 0u);
    atomic_init(&pool->p0_preempt_requested, false);
    atomic_init(&pool->p0_interrupt_seq, 0ULL);
    atomic_init(&pool->dsp_ctrl_ptr, (uintptr_t)0);
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        pool->slots[i].slot_id            = i;
        pool->slots[i].state              = Q4_HAGENT_IDLE;
        pool->slots[i].preempted_at_layer = Q4_AGENT_LAYER_NONE;
        atomic_init(&pool->slots[i].priority, (uint32_t)Q4_AGENT_PRIO_P2_BACKGROUND);
        atomic_init(&pool->slots[i].cancelled, false);
    }
    return pool;
}

void q4_agent_pool_destroy(q4_agent_pool_t *pool) {
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        slot_reset_locked(&pool->slots[i], i);
    }
    pthread_mutex_unlock(&pool->mu);
    pthread_cond_destroy(&pool->cv);
    pthread_mutex_destroy(&pool->mu);
    free(pool);
}

void q4_agent_pool_set_spill_cache(q4_agent_pool_t *pool, q4_prefix_cache_t *spill_pc) {
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    pool->spill_pc = spill_pc;
    pthread_mutex_unlock(&pool->mu);
}

void q4_agent_pool_set_abort_cb(q4_agent_pool_t *pool, q4_agent_abort_cb_t cb, void *user) {
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    pool->abort_cb   = cb;
    pool->abort_user = user;
    pthread_mutex_unlock(&pool->mu);
}

void q4_agent_pool_set_hot_budget(q4_agent_pool_t *pool, uint32_t max_hot_slots) {
    if (!pool) return;
    if (max_hot_slots < 1u) max_hot_slots = 1u;
    if (max_hot_slots > Q4_AGENT_POOL_MAX_SLOTS) max_hot_slots = Q4_AGENT_POOL_MAX_SLOTS;
    pthread_mutex_lock(&pool->mu);
    pool->max_hot_slots = max_hot_slots;
    if (count_hot_residents_locked(pool) > pool->max_hot_slots) {
        /* Evict down to new budget */
        uint32_t running = atomic_load_explicit(&pool->running_slot_id, memory_order_acquire);
        while (count_hot_residents_locked(pool) > pool->max_hot_slots) {
            uint32_t before = count_hot_residents_locked(pool);
            enforce_hot_budget_locked(pool, running);
            if (count_hot_residents_locked(pool) >= before) break;
        }
    }
    pthread_mutex_unlock(&pool->mu);
}

void q4_agent_pool_set_gdn_q8_mode(q4_agent_pool_t *pool, q4_gdn_state_q8_mode_t mode) {
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    pool->gdn_q8_mode = mode;
    maybe_compact_pool_locked(pool);
    pthread_mutex_unlock(&pool->mu);
}

q4_gdn_state_q8_mode_t q4_agent_pool_get_gdn_q8_mode(const q4_agent_pool_t *pool) {
    if (!pool) return Q4_GDN_Q8_AUTO;
    q4_agent_pool_t *mp = (q4_agent_pool_t *)pool;
    pthread_mutex_lock(&mp->mu);
    q4_gdn_state_q8_mode_t mode = mp->gdn_q8_mode;
    pthread_mutex_unlock(&mp->mu);
    return mode;
}

int q4_agent_pool_copy_slot_state_fp32(const q4_agent_pool_t *pool,
                                       uint32_t slot_id,
                                       q4_prefix_state_t *out_state) {
    if (!pool || !out_state || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_AGENT_ERR_INVALID;
    memset(out_state, 0, sizeof(*out_state));
    q4_agent_pool_t *mp = (q4_agent_pool_t *)pool;
    pthread_mutex_lock(&mp->mu);
    const agent_slot_t *s = &mp->slots[slot_id];
    if (!s->in_use || !s->has_hot_state) {
        pthread_mutex_unlock(&mp->mu);
        return Q4_AGENT_ERR_NOT_FOUND;
    }
    const q4_prefix_state_t *src = &s->hot_state;
    q4_prefix_state_t dst;
    memset(&dst, 0, sizeof(dst));
    dst.kv_format       = src->kv_format;
    dst.gdn_state_dtype = src->gdn_state_dtype;
    dst.seq_len         = src->seq_len;
    dst.mtp_seq_len     = src->mtp_seq_len;
    dst.df_ctx_len      = src->df_ctx_len;
    dst.df_epoch        = src->df_epoch;
    memcpy(dst.ngram_window, src->ngram_window, sizeof(dst.ngram_window));
    dst.has_rng         = src->has_rng;
    memcpy(dst.rng_state, src->rng_state, sizeof(dst.rng_state));
    dst.moe_top_k       = src->moe_top_k;
    dst.moe_k_train     = src->moe_k_train;
    dst.moe_norm_cal    = src->moe_norm_cal;
    dst.kv_bytes        = src->kv_bytes;
    dst.gdn_s_bytes     = src->gdn_s_bytes;
    dst.gdn_conv_bytes  = src->gdn_conv_bytes;
    dst.ple_conv_bytes  = src->ple_conv_bytes;
    dst.aux_bytes       = src->aux_bytes;

    bool ok = true;
    if (src->kv_bytes) {
        dst.kv_data = src->kv_data ? (uint8_t *)malloc((size_t)src->kv_bytes) : NULL;
        if (!dst.kv_data) ok = false;
        else memcpy(dst.kv_data, src->kv_data, (size_t)src->kv_bytes);
    }
    if (ok && src->gdn_s_bytes) {
        if (!src->gdn_s_data) {
            ok = false;
        } else if (src->gdn_state_dtype == Q4_GDN_STATE_DTYPE_Q8_0) {
            size_t n_f = 0u;
            if (q4_gdn_state_q8_0_peek_n_floats(src->gdn_s_data, (size_t)src->gdn_s_bytes, &n_f) != 0 ||
                n_f > SIZE_MAX / sizeof(float)) {
                ok = false;
            } else {
                const size_t fp32_b = n_f * sizeof(float);
                dst.gdn_s_data = (uint8_t *)malloc(fp32_b);
                if (!dst.gdn_s_data ||
                    q4_gdn_state_unpack_q8_0(src->gdn_s_data, (size_t)src->gdn_s_bytes,
                                             (float *)(void *)dst.gdn_s_data, n_f) != 0) {
                    ok = false;
                } else {
                    dst.gdn_s_bytes     = (uint64_t)fp32_b;
                    dst.gdn_state_dtype = Q4_GDN_STATE_DTYPE_FP32;
                }
            }
        } else {
            dst.gdn_s_data = (uint8_t *)malloc((size_t)src->gdn_s_bytes);
            if (!dst.gdn_s_data) ok = false;
            else memcpy(dst.gdn_s_data, src->gdn_s_data, (size_t)src->gdn_s_bytes);
        }
    }
    if (ok && src->gdn_conv_bytes) {
        dst.gdn_conv_data = src->gdn_conv_data ? (uint8_t *)malloc((size_t)src->gdn_conv_bytes) : NULL;
        if (!dst.gdn_conv_data) ok = false;
        else memcpy(dst.gdn_conv_data, src->gdn_conv_data, (size_t)src->gdn_conv_bytes);
    }
    if (ok && src->ple_conv_bytes) {
        dst.ple_conv_data = src->ple_conv_data ? (uint8_t *)malloc((size_t)src->ple_conv_bytes) : NULL;
        if (!dst.ple_conv_data) ok = false;
        else memcpy(dst.ple_conv_data, src->ple_conv_data, (size_t)src->ple_conv_bytes);
    }
    if (ok && src->aux_bytes) {
        dst.aux_data = src->aux_data ? (uint8_t *)malloc((size_t)src->aux_bytes) : NULL;
        if (!dst.aux_data) ok = false;
        else memcpy(dst.aux_data, src->aux_data, (size_t)src->aux_bytes);
    }
    pthread_mutex_unlock(&mp->mu);
    if (!ok) {
        q4_prefix_state_free(&dst);
        return Q4_AGENT_ERR_IO;
    }
    *out_state = dst;
    return Q4_AGENT_OK;
}

/* ============================================================================
 * Slot Management
 * ========================================================================== */

int q4_agent_pool_register_or_get(q4_agent_pool_t *pool,
                                  const char *agent_id,
                                  q4_agent_prio_t priority,
                                  uint32_t *out_slot_id) {
    if (!pool || !out_slot_id) return Q4_AGENT_ERR_INVALID;
    char norm_id[Q4_AGENT_ID_MAX];
    const bool has_name = (agent_id != NULL && agent_id[0] != '\0');
    if (has_name) {
        sanitize_agent_id(agent_id, norm_id, 0u);
    }

    pthread_mutex_lock(&pool->mu);
    const uint64_t now = q4_now_ns();

    /* 1. Reuse existing slot matching agent_id */
    if (has_name) {
        for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
            agent_slot_t *s = &pool->slots[i];
            if (s->in_use && strcmp(s->agent_id, norm_id) == 0) {
                slot_prio_store(s, priority);
                s->last_active_ns = now;
                atomic_store_explicit(&s->cancelled, false, memory_order_release);
                *out_slot_id = i;
                pthread_mutex_unlock(&pool->mu);
                return Q4_AGENT_OK;
            }
        }
    }

    /* 2. Allocate first free slot */
    int chosen = -1;
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        if (!pool->slots[i].in_use) {
            chosen = (int)i;
            break;
        }
    }

    /* 3. Pool full (8/8): recycle oldest non-running, non-waiting LRU slot */
    if (chosen < 0) {
        for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
            const agent_slot_t *s = &pool->slots[i];
            if (s->state == Q4_HAGENT_RUNNING || s->waiting_turn) continue;
            if (chosen < 0) {
                chosen = (int)i;
            } else {
                const agent_slot_t *c = &pool->slots[chosen];
                const q4_agent_prio_t sp = slot_prio_load(s);
                const q4_agent_prio_t cp = slot_prio_load(c);
                if ((int)sp > (int)cp ||
                    (sp == cp && s->last_active_ns < c->last_active_ns)) {
                    chosen = (int)i;
                }
            }
        }
    }
    if (chosen < 0) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_AGENT_ERR_FULL;
    }

    agent_slot_t *dst = &pool->slots[chosen];
    if (dst->in_use && dst->has_hot_state && pool->spill_pc && dst->tokens && dst->n_tokens > 0u) {
        (void)q4_prefix_cache_save_move(pool->spill_pc, dst->tokens, dst->n_tokens,
                                        Q4_PC_ANCHOR_EXACT, &dst->hot_state);
        dst->has_hot_state = false;
        pool->total_spills++;
    }
    slot_reset_locked(dst, (uint32_t)chosen);
    if (pool->active_loaded_slot == (uint32_t)chosen) {
        pool->active_loaded_slot = Q4_AGENT_SLOT_INVALID;
    }
    dst->in_use         = true;
    slot_prio_store(dst, priority);
    dst->state          = Q4_HAGENT_IDLE;
    dst->last_active_ns = now;
    if (has_name) {
        snprintf(dst->agent_id, sizeof(dst->agent_id), "%s", norm_id);
    } else {
        sanitize_agent_id(NULL, dst->agent_id, (uint32_t)chosen);
    }
    maybe_compact_pool_locked(pool);

    *out_slot_id = (uint32_t)chosen;
    pthread_mutex_unlock(&pool->mu);
    return Q4_AGENT_OK;
}

int q4_agent_pool_find_by_agent_id(const q4_agent_pool_t *pool,
                                   const char *agent_id,
                                   uint32_t *out_slot_id) {
    if (!pool || !agent_id || !agent_id[0] || !out_slot_id) return Q4_AGENT_ERR_INVALID;
    char norm_id[Q4_AGENT_ID_MAX];
    sanitize_agent_id(agent_id, norm_id, 0u);
    q4_agent_pool_t *mp = (q4_agent_pool_t *)pool;
    pthread_mutex_lock(&mp->mu);
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        if (mp->slots[i].in_use &&
            (strcmp(mp->slots[i].agent_id, norm_id) == 0 ||
             strcmp(mp->slots[i].agent_id, agent_id) == 0)) {
            *out_slot_id = i;
            pthread_mutex_unlock(&mp->mu);
            return Q4_AGENT_OK;
        }
    }
    pthread_mutex_unlock(&mp->mu);
    return Q4_AGENT_ERR_NOT_FOUND;
}

int q4_agent_pool_release_slot(q4_agent_pool_t *pool, uint32_t slot_id) {
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_AGENT_ERR_INVALID;
    pthread_mutex_lock(&pool->mu);
    if (pool->slots[slot_id].state == Q4_HAGENT_RUNNING || pool->slots[slot_id].waiting_turn) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_AGENT_ERR_INVALID;
    }
    slot_reset_locked(&pool->slots[slot_id], slot_id);
    if (pool->active_loaded_slot == slot_id) {
        pool->active_loaded_slot = Q4_AGENT_SLOT_INVALID;
    }
    pthread_mutex_unlock(&pool->mu);
    return Q4_AGENT_OK;
}

int q4_agent_pool_set_grammar_fsm(q4_agent_pool_t *pool,
                                  uint32_t slot_id,
                                  q4_grammar_fsm_t *fsm,
                                  bool take_ownership) {
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_AGENT_ERR_INVALID;
    pthread_mutex_lock(&pool->mu);
    agent_slot_t *s = &pool->slots[slot_id];
    if (!s->in_use) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_AGENT_ERR_NOT_FOUND;
    }
    slot_clear_grammar(s);
    s->grammar_fsm      = fsm;
    s->owns_grammar_fsm = (fsm != NULL) && take_ownership;
    pthread_mutex_unlock(&pool->mu);
    return Q4_AGENT_OK;
}

q4_grammar_fsm_t *q4_agent_pool_get_grammar_fsm(q4_agent_pool_t *pool, uint32_t slot_id) {
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return NULL;
    pthread_mutex_lock(&pool->mu);
    q4_grammar_fsm_t *fsm = pool->slots[slot_id].in_use ? pool->slots[slot_id].grammar_fsm : NULL;
    pthread_mutex_unlock(&pool->mu);
    return fsm;
}

int q4_agent_pool_set_prefix_lineage(q4_agent_pool_t *pool,
                                     uint32_t slot_id,
                                     uint64_t l0_prefix_hash,
                                     uint32_t radix_node_id,
                                     uint32_t token_pos) {
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_AGENT_ERR_INVALID;
    pthread_mutex_lock(&pool->mu);
    agent_slot_t *s = &pool->slots[slot_id];
    if (!s->in_use) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_AGENT_ERR_NOT_FOUND;
    }
    s->l0_prefix_hash = l0_prefix_hash;
    s->radix_node_id  = radix_node_id;
    s->token_pos      = token_pos;
    s->last_active_ns = q4_now_ns();
    pthread_mutex_unlock(&pool->mu);
    return Q4_AGENT_OK;
}

int q4_agent_pool_set_queued_k(q4_agent_pool_t *pool, uint32_t slot_id, uint32_t k_tokens) {
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_AGENT_ERR_INVALID;
    pthread_mutex_lock(&pool->mu);
    agent_slot_t *s = &pool->slots[slot_id];
    if (!s->in_use) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_AGENT_ERR_NOT_FOUND;
    }
    s->queued_k_tokens = k_tokens;
    if (k_tokens > 0u && s->state == Q4_HAGENT_IDLE) {
        s->state = Q4_HAGENT_HOT;
    }
    s->last_active_ns = q4_now_ns();
    pthread_mutex_unlock(&pool->mu);
    return Q4_AGENT_OK;
}

/* ============================================================================
 * Q4State Residency, LRU .q4pc Spill/Reload & <0.1 ms Hot Slot Switch
 * ========================================================================== */

static int save_slot_state_locked(q4_agent_pool_t *pool,
                                  uint32_t slot_id,
                                  const int32_t *tokens,
                                  uint32_t n_tokens,
                                  q4_prefix_state_t *move_state,
                                  q4_host_agent_state_t target_state) {
    agent_slot_t *s = &pool->slots[slot_id];
    if (!s->in_use) {
        if (move_state) q4_prefix_state_free(move_state);
        return Q4_AGENT_ERR_NOT_FOUND;
    }
    if (tokens && n_tokens > 0u) {
        if (slot_store_tokens(s, tokens, n_tokens) != 0) {
            if (move_state) q4_prefix_state_free(move_state);
            return Q4_AGENT_ERR_IO;
        }
        s->l0_prefix_hash = q4_agent_hash_l0_prefix(tokens, n_tokens);
        s->token_pos      = n_tokens;
    }
    if (move_state) {
        if (!s->has_hot_state) {
            enforce_hot_budget_locked(pool, slot_id);
        } else {
            slot_clear_hot_state(s);
        }
        s->hot_state      = *move_state;
        memset(move_state, 0, sizeof(*move_state));
        s->has_hot_state  = true;
        s->spilled_to_pc  = false;
        s->state_bytes    = state_total_bytes(&s->hot_state);
        slot_sync_gdn_meta_locked(s);
        maybe_compact_pool_locked(pool);
        if (s->hot_state.seq_len > 0u) s->token_pos = s->hot_state.seq_len;
    }
    s->state          = target_state;
    s->last_active_ns = q4_now_ns();
    return Q4_AGENT_OK;
}

int q4_agent_pool_save_slot_state(q4_agent_pool_t *pool,
                                  uint32_t slot_id,
                                  const int32_t *tokens,
                                  uint32_t n_tokens,
                                  q4_prefix_state_t *move_state) {
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) {
        if (move_state) q4_prefix_state_free(move_state);
        return Q4_AGENT_ERR_INVALID;
    }
    pthread_mutex_lock(&pool->mu);
    const q4_host_agent_state_t st =
        (pool->slots[slot_id].state == Q4_HAGENT_RUNNING)
            ? Q4_HAGENT_RUNNING
            : Q4_HAGENT_HOT;
    int rc = save_slot_state_locked(pool, slot_id, tokens, n_tokens, move_state, st);
    pthread_mutex_unlock(&pool->mu);
    return rc;
}

int q4_agent_pool_switch_to_slot(q4_agent_pool_t *pool,
                                 q4_engine_t *eng,
                                 uint32_t slot_id,
                                 double *out_switch_us) {
    if (out_switch_us) *out_switch_us = 0.0;
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_AGENT_ERR_INVALID;

    const uint64_t t0 = q4_now_ns();
    pthread_mutex_lock(&pool->mu);
    agent_slot_t *s = &pool->slots[slot_id];
    if (!s->in_use) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_AGENT_ERR_NOT_FOUND;
    }

    int rc = Q4_AGENT_OK;
    bool was_spilled = (s->state == Q4_HAGENT_SPILLED) && !s->has_hot_state;
    if (was_spilled && pool->spill_pc && s->tokens && s->n_tokens > 0u) {
        /* Reload spilled slot cleanly from .q4pc prefix cache */
        q4_prefix_state_t reloaded;
        memset(&reloaded, 0, sizeof(reloaded));
        uint32_t mlen = 0u;
        int lrc = q4_prefix_cache_load_best(pool->spill_pc, s->tokens, s->n_tokens,
                                            s->n_tokens, &reloaded, &mlen, NULL);
        if (lrc == 1 && mlen == s->n_tokens) {
            enforce_hot_budget_locked(pool, slot_id);
            s->hot_state     = reloaded;
            s->has_hot_state = true;
            s->spilled_to_pc = false;
            s->state_bytes   = state_total_bytes(&s->hot_state);
            slot_sync_gdn_meta_locked(s);
            maybe_compact_pool_locked(pool);
            s->reload_count++;
            pool->total_reloads++;
        } else {
            q4_prefix_state_free(&reloaded);
            rc = Q4_AGENT_ERR_IO;
        }
    }

    if (rc == Q4_AGENT_OK && s->has_hot_state) {
        if (eng && pool->active_loaded_slot != slot_id) {
            if (q4_engine_import_state(eng, &s->hot_state) != 0) {
                rc = Q4_AGENT_ERR_IO;
            } else if (s->tokens && s->n_tokens > 0u) {
                q4_engine_sync_live_hist(eng, s->tokens, s->n_tokens);
            }
        }
        if (rc == Q4_AGENT_OK) {
            pool->active_loaded_slot = slot_id;
            if (s->state == Q4_HAGENT_SPILLED) s->state = Q4_HAGENT_HOT;
        }
    } else if (rc == Q4_AGENT_OK) {
        pool->active_loaded_slot = slot_id;
    }

    const double sw_us = (double)(q4_now_ns() - t0) * 1e-3;
    if (rc == Q4_AGENT_OK) {
        s->last_switch_us = sw_us;
        s->last_active_ns = q4_now_ns();
        pool->last_switch_us = sw_us;
        if (!was_spilled) {
            pool->total_hot_switches++;
            if (sw_us > pool->max_hot_switch_us) pool->max_hot_switch_us = sw_us;
        }
    }
    pthread_mutex_unlock(&pool->mu);
    if (out_switch_us) *out_switch_us = sw_us;
    return rc;
}

/* ============================================================================
 * P0-Preempting Turn Scheduler & Cooperative Yield / Resume
 * ========================================================================== */

static uint32_t effective_wait_prio_locked(const agent_slot_t *s) {
    const q4_agent_prio_t pr = slot_prio_load(s);
    if (pr == Q4_AGENT_PRIO_P0_USER_VOICE) return 0u;
    uint32_t p = (uint32_t)pr;
    uint32_t boost = s->wait_age_ticks / Q4_AGENT_AGING_THRESHOLD;
    if (boost > 0u && p > 1u) {
        p = (p > boost + 1u) ? (p - boost) : 1u; /* Aging can lift P2 -> P1, never beats P0 */
    }
    return p;
}

/* True iff `slot_id` is the highest-priority eligible waiter under pool->mu */
static bool is_next_waiter_locked(const q4_agent_pool_t *pool, uint32_t slot_id) {
    const agent_slot_t *me = &pool->slots[slot_id];
    const uint32_t my_ep   = effective_wait_prio_locked(me);
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        if (i == slot_id) continue;
        const agent_slot_t *o = &pool->slots[i];
        if (!o->in_use || !o->waiting_turn) continue;
        if (atomic_load_explicit(&o->cancelled, memory_order_acquire)) continue;
        const uint32_t o_ep = effective_wait_prio_locked(o);
        if (o_ep < my_ep) return false;
        if (o_ep == my_ep) {
            if (o->wait_age_ticks > me->wait_age_ticks) return false;
            if (o->wait_age_ticks == me->wait_age_ticks && o->wait_enq_seq < me->wait_enq_seq) return false;
        }
    }
    return true;
}

int q4_agent_pool_acquire_turn(q4_agent_pool_t *pool,
                               uint32_t slot_id,
                               q4_agent_prio_t priority) {
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_AGENT_ERR_INVALID;

    pthread_mutex_lock(&pool->mu);
    agent_slot_t *s = &pool->slots[slot_id];
    if (!s->in_use) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_AGENT_ERR_NOT_FOUND;
    }
    if (atomic_load_explicit(&s->cancelled, memory_order_acquire)) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_AGENT_ERR_CANCELLED;
    }

    slot_prio_store(s, priority);
    s->waiting_turn   = true;
    s->wait_age_ticks = 0u;
    s->wait_enq_seq   = ++pool->wait_seq_gen;

    const bool is_p0 = (priority == Q4_AGENT_PRIO_P0_USER_VOICE);
    if (is_p0) {
        atomic_fetch_add_explicit(&pool->p0_waiters, 1u, memory_order_acq_rel);
        atomic_store_explicit(&pool->p0_preempt_requested, true, memory_order_release);
        atomic_fetch_add_explicit(&pool->p0_interrupt_seq, 1ULL, memory_order_acq_rel);
        /* Instantly signal cooperative yield if a lower-priority P1/P2 slot is running
         * (invoked OUTSIDE pool->mu so abort_cb never nests locks with pool->mu!). */
        uint32_t cur_run = atomic_load_explicit(&pool->running_slot_id, memory_order_acquire);
        if (cur_run < Q4_AGENT_POOL_MAX_SLOTS &&
            slot_prio_load(&pool->slots[cur_run]) != Q4_AGENT_PRIO_P0_USER_VOICE) {
            q4_agent_abort_cb_t cb = pool->abort_cb;
            void *user = pool->abort_user;
            pthread_mutex_unlock(&pool->mu);
            (void)signal_dsp_p0_lockfree(pool, Q4_PREEMPT_P0_USER_VOICE, Q4_AGENT_LAYER_NONE);
            invoke_abort_cb(cb, user);
            pthread_mutex_lock(&pool->mu);
        }
    }

    for (;;) {
        if (atomic_load_explicit(&s->cancelled, memory_order_acquire)) {
            s->waiting_turn = false;
            if (is_p0) {
                uint32_t rem = atomic_fetch_sub_explicit(&pool->p0_waiters, 1u, memory_order_acq_rel) - 1u;
                if (rem == 0u) {
                    atomic_store_explicit(&pool->p0_preempt_requested, false, memory_order_release);
                }
            }
            pthread_cond_broadcast(&pool->cv);
            pthread_mutex_unlock(&pool->mu);
            return Q4_AGENT_ERR_CANCELLED;
        }
        uint32_t cur_run = atomic_load_explicit(&pool->running_slot_id, memory_order_acquire);
        if (cur_run == Q4_AGENT_SLOT_INVALID && is_next_waiter_locked(pool, slot_id)) {
            break;
        }
        pthread_cond_wait(&pool->cv, &pool->mu);
    }

    /* Claim execution turn and age all other waiting P1/P2 slots (starvation-free!) */
    s->waiting_turn   = false;
    s->wait_age_ticks = 0u;
    if (s->state == Q4_HAGENT_PREEMPTED) {
        s->resume_count++;
        pool->total_resumes++;
    }
    s->state          = Q4_HAGENT_RUNNING;
    s->last_active_ns = q4_now_ns();
    atomic_store_explicit(&pool->running_prio, (uint32_t)priority, memory_order_release);
    atomic_store_explicit(&pool->running_slot_id, slot_id, memory_order_release);

    if (is_p0) {
        uint32_t rem = atomic_fetch_sub_explicit(&pool->p0_waiters, 1u, memory_order_acq_rel) - 1u;
        if (rem == 0u) {
            atomic_store_explicit(&pool->p0_preempt_requested, false, memory_order_release);
        }
    } else {
        for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
            if (i != slot_id && pool->slots[i].in_use && pool->slots[i].waiting_turn &&
                slot_prio_load(&pool->slots[i]) != Q4_AGENT_PRIO_P0_USER_VOICE) {
                pool->slots[i].wait_age_ticks++;
            }
        }
    }

    pthread_mutex_unlock(&pool->mu);
    return Q4_AGENT_OK;
}

bool q4_agent_pool_should_yield(const q4_agent_pool_t *pool, uint32_t slot_id) {
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return false;
    if (atomic_load_explicit(&pool->slots[slot_id].cancelled, memory_order_acquire)) {
        return true;
    }
    if (slot_prio_load(&pool->slots[slot_id]) == Q4_AGENT_PRIO_P0_USER_VOICE) {
        return false;
    }
    return atomic_load_explicit(&pool->p0_preempt_requested, memory_order_acquire);
}

bool q4_agent_pool_is_cancelled(const q4_agent_pool_t *pool, uint32_t slot_id) {
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return false;
    return atomic_load_explicit(&pool->slots[slot_id].cancelled, memory_order_acquire);
}

int q4_agent_pool_mark_preempted(q4_agent_pool_t *pool,
                                 uint32_t slot_id,
                                 const int32_t *tokens,
                                 uint32_t n_tokens,
                                 q4_prefix_state_t *move_state) {
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) {
        if (move_state) q4_prefix_state_free(move_state);
        return Q4_AGENT_ERR_INVALID;
    }
    pthread_mutex_lock(&pool->mu);
    int rc = save_slot_state_locked(pool, slot_id, tokens, n_tokens,
                                    move_state, Q4_HAGENT_PREEMPTED);
    if (rc == Q4_AGENT_OK) {
        pool->slots[slot_id].preempt_count++;
        pool->total_preemptions++;
        if (atomic_load_explicit(&pool->running_slot_id, memory_order_acquire) == slot_id) {
            atomic_store_explicit(&pool->running_slot_id, Q4_AGENT_SLOT_INVALID, memory_order_release);
        }
        pthread_cond_broadcast(&pool->cv);
    }
    pthread_mutex_unlock(&pool->mu);
    return rc;
}

int q4_agent_pool_release_turn(q4_agent_pool_t *pool,
                               uint32_t slot_id,
                               bool keep_hot_state) {
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_AGENT_ERR_INVALID;
    pthread_mutex_lock(&pool->mu);
    agent_slot_t *s = &pool->slots[slot_id];
    if (s->in_use && s->state == Q4_HAGENT_RUNNING) {
        if (keep_hot_state && s->has_hot_state) {
            s->state = Q4_HAGENT_HOT;
        } else if (!keep_hot_state) {
            slot_clear_hot_state(s);
            s->state = Q4_HAGENT_IDLE;
        } else {
            s->state = Q4_HAGENT_IDLE;
        }
        s->last_active_ns = q4_now_ns();
    }
    if (atomic_load_explicit(&pool->running_slot_id, memory_order_acquire) == slot_id) {
        atomic_store_explicit(&pool->running_slot_id, Q4_AGENT_SLOT_INVALID, memory_order_release);
    }
    pthread_cond_broadcast(&pool->cv);
    pthread_mutex_unlock(&pool->mu);
    return Q4_AGENT_OK;
}

/* #1689 D6c (llm.asm#575): Chunked-prefill P0 decode interleaving between non-final chunks.
 * Allows P1/P2 background prefills to yield cleanly at chunk boundaries whenever a P0
 * foreground voice/user decode slot is waiting or ready, guaranteeing bounded P0 ITL! */
bool q4_agent_pool_should_interleave_p0_decode(const q4_agent_pool_t *pool,
                                               uint32_t prefill_slot_id,
                                               uint32_t chunk_idx,
                                               uint32_t total_chunks) {
    if (!pool || prefill_slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return false;
    /* Only interleave strictly between non-final prefill chunks */
    if (total_chunks <= 1u || chunk_idx + 1u >= total_chunks) return false;
    if (atomic_load_explicit(&pool->slots[prefill_slot_id].cancelled, memory_order_acquire)) {
        return true;
    }
    if (slot_prio_load(&pool->slots[prefill_slot_id]) == Q4_AGENT_PRIO_P0_USER_VOICE) {
        return false;
    }
    if (atomic_load_explicit(&pool->p0_preempt_requested, memory_order_acquire) ||
        atomic_load_explicit(&pool->p0_waiters, memory_order_acquire) > 0u) {
        return true;
    }
    q4_agent_pool_t *mp = (q4_agent_pool_t *)pool;
    pthread_mutex_lock(&mp->mu);
    bool p0_ready = false;
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        if (i == prefill_slot_id) continue;
        const agent_slot_t *s = &mp->slots[i];
        if (!s->in_use) continue;
        if (slot_prio_load(s) != Q4_AGENT_PRIO_P0_USER_VOICE) continue;
        if (atomic_load_explicit(&s->cancelled, memory_order_acquire)) continue;
        if (s->waiting_turn ||
            (s->queued_k_tokens > 0u &&
             (s->state == Q4_HAGENT_HOT || s->state == Q4_HAGENT_PREEMPTED))) {
            p0_ready = true;
            break;
        }
    }
    pthread_mutex_unlock(&mp->mu);
    return p0_ready;
}

int q4_agent_pool_prefill_chunk_yield(q4_agent_pool_t *pool,
                                      uint32_t prefill_slot_id,
                                      uint32_t chunk_idx,
                                      uint32_t total_chunks,
                                      const int32_t *prefilled_tokens,
                                      uint32_t n_prefilled,
                                      q4_prefix_state_t *move_state) {
    if (!pool || prefill_slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_AGENT_ERR_INVALID;
    if (!q4_agent_pool_should_interleave_p0_decode(pool, prefill_slot_id, chunk_idx, total_chunks)) {
        return 0; /* No P0 waiter/ready slot: continue next prefill chunk without yielding */
    }
    int rc = q4_agent_pool_mark_preempted(pool, prefill_slot_id, prefilled_tokens, n_prefilled, move_state);
    if (rc != Q4_AGENT_OK) return rc;
    pthread_mutex_lock(&pool->mu);
    pool->total_prefill_interleaves++;
    pthread_mutex_unlock(&pool->mu);
    return 1; /* Yielded cleanly to let P0 decode run between prefill chunks! */
}

/* ============================================================================
 * Continuous Micro-Batch Planner (B=1..4, Priority + Shared L0 Prefix + Aging)
 * ========================================================================== */

static uint32_t slot_batch_eff_prio(const agent_slot_t *s) {
    const q4_agent_prio_t pr = slot_prio_load(s);
    if (pr == Q4_AGENT_PRIO_P0_USER_VOICE) return 0u;
    uint32_t p = (uint32_t)pr;
    uint32_t boost = s->age_ticks / Q4_AGENT_AGING_THRESHOLD;
    if (boost > 0u && p > 1u) {
        p = (p > boost + 1u) ? (p - boost) : 1u;
    }
    return p;
}

int q4_agent_pool_plan_microbatch(q4_agent_pool_t *pool,
                                  uint32_t max_b,
                                  uint32_t max_total_k,
                                  q4_agent_microbatch_t *out_batch) {
    if (!pool || !out_batch) return Q4_AGENT_ERR_INVALID;
    memset(out_batch, 0, sizeof(*out_batch));
    if (max_b == 0u || max_b > Q4_AGENT_POOL_MAX_BATCH) max_b = Q4_AGENT_POOL_MAX_BATCH;
    if (max_total_k == 0u) max_total_k = 8u;

    pthread_mutex_lock(&pool->mu);

    uint32_t cands[Q4_AGENT_POOL_MAX_SLOTS];
    uint32_t n_cands = 0u;
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        const agent_slot_t *s = &pool->slots[i];
        if (!s->in_use) continue;
        if (atomic_load_explicit(&s->cancelled, memory_order_acquire)) continue;
        if (s->queued_k_tokens == 0u) continue;
        if (s->state != Q4_HAGENT_HOT && s->state != Q4_HAGENT_PREEMPTED) continue;
        cands[n_cands++] = i;
    }
    if (n_cands == 0u) {
        pthread_mutex_unlock(&pool->mu);
        return 0;
    }

    /* 1. Pick anchor slot: strictly lowest effective prio (P0 first), then PREEMPTED, then oldest */
    uint32_t anchor_idx = 0u;
    for (uint32_t ci = 1u; ci < n_cands; ci++) {
        const agent_slot_t *a = &pool->slots[cands[anchor_idx]];
        const agent_slot_t *b = &pool->slots[cands[ci]];
        uint32_t pa = slot_batch_eff_prio(a);
        uint32_t pb = slot_batch_eff_prio(b);
        bool better = false;
        if (pb < pa) {
            better = true;
        } else if (pb == pa) {
            bool a_pre = (a->state == Q4_HAGENT_PREEMPTED);
            bool b_pre = (b->state == Q4_HAGENT_PREEMPTED);
            if (b_pre != a_pre) {
                better = b_pre;
            } else if (b->age_ticks != a->age_ticks) {
                better = (b->age_ticks > a->age_ticks);
            } else if (b->last_active_ns < a->last_active_ns) {
                better = true;
            }
        }
        if (better) anchor_idx = ci;
    }
    if (anchor_idx != 0u) {
        uint32_t tmp = cands[0];
        cands[0] = cands[anchor_idx];
        cands[anchor_idx] = tmp;
    }

    const agent_slot_t *anchor = &pool->slots[cands[0]];
    const uint64_t anchor_l0   = anchor->l0_prefix_hash;
    const bool anchor_is_p0    = (slot_prio_load(anchor) == Q4_AGENT_PRIO_P0_USER_VOICE);

    /* 2. Sort remaining candidates: P0 first, then same effective prio + matching L0 prefix hash! */
    for (uint32_t i = 1u; i < n_cands; i++) {
        uint32_t key = cands[i];
        const agent_slot_t *sk = &pool->slots[key];
        uint32_t pk = slot_batch_eff_prio(sk);
        bool lk = (anchor_l0 != 0ULL && sk->l0_prefix_hash == anchor_l0);
        uint32_t j = i;
        while (j > 1u) {
            const agent_slot_t *sp = &pool->slots[cands[j - 1u]];
            uint32_t pp = slot_batch_eff_prio(sp);
            bool lp = (anchor_l0 != 0ULL && sp->l0_prefix_hash == anchor_l0);
            bool key_before_prev = false;
            if (pk < pp) {
                key_before_prev = true;
            } else if (pk == pp) {
                if (lk && !lp) key_before_prev = true;
                else if (lk == lp && sk->last_active_ns < sp->last_active_ns) key_before_prev = true;
            }
            if (!key_before_prev) break;
            cands[j] = cands[j - 1u];
            j--;
        }
        cands[j] = key;
    }

    /* 3. Pack up to max_b slots within max_total_k (never mixing non-P0 with a P0 preemptor) */
    bool selected_mask[Q4_AGENT_POOL_MAX_SLOTS];
    memset(selected_mask, 0, sizeof(selected_mask));

    for (uint32_t ci = 0u; ci < n_cands && out_batch->batch_b < max_b; ci++) {
        const uint32_t sid = cands[ci];
        const agent_slot_t *s = &pool->slots[sid];
        const q4_agent_prio_t sp = slot_prio_load(s);
        if (anchor_is_p0 && sp != Q4_AGENT_PRIO_P0_USER_VOICE) {
            /* P0 runs exclusively ahead of lower-priority background agents */
            continue;
        }
        uint32_t sk = s->queued_k_tokens;
        if (out_batch->batch_b == 0u && sk > max_total_k) {
            sk = max_total_k;
        }
        if (out_batch->total_k_tokens + sk > max_total_k) continue;

        const uint32_t bi = out_batch->batch_b++;
        out_batch->slot_ids[bi]         = sid;
        out_batch->k_tokens[bi]         = sk;
        out_batch->prios[bi]            = sp;
        out_batch->l0_prefix_hashes[bi] = s->l0_prefix_hash;
        out_batch->total_k_tokens      += sk;
        if (sp == Q4_AGENT_PRIO_P0_USER_VOICE) out_batch->p0_present = true;
        selected_mask[sid] = true;
    }

    if (out_batch->batch_b >= 2u && anchor_l0 != 0ULL) {
        bool all_same = true;
        for (uint32_t bi = 1u; bi < out_batch->batch_b; bi++) {
            if (out_batch->l0_prefix_hashes[bi] != anchor_l0) {
                all_same = false;
                break;
            }
        }
        out_batch->shared_l0_prefix = all_same;
    }

    /* 4. Update starvation-free aging counters & LRU timestamps */
    const uint64_t plan_now = q4_now_ns();
    for (uint32_t ci = 0u; ci < n_cands; ci++) {
        agent_slot_t *s = &pool->slots[cands[ci]];
        if (selected_mask[cands[ci]]) {
            s->age_ticks      = 0u;
            s->last_active_ns = plan_now;
        } else if (slot_prio_load(s) != Q4_AGENT_PRIO_P0_USER_VOICE) {
            s->age_ticks++;
        }
    }
    if (out_batch->batch_b > 0u) {
        pool->total_microbatches++;
    }

    pthread_mutex_unlock(&pool->mu);
    return (int)out_batch->batch_b;
}

/* ============================================================================
 * #1693 (Strata#10035/#10283): Batched Multi-Slot DFlash2 draft_slots() Planner
 *   - Preserves DFlash2 speculative drafting across B >= 2 concurrent slots
 *     by computing verify_max_t = min(1 + desired_draft_n, max_batch / n_slots)
 *     and greedily assigning any leftover verify budget to highest-priority
 *     (P0-first, L0-grouped) slots while keeping total_verify_tokens <= max_batch!
 * ============================================================================ */
int q4_agent_pool_plan_draft_slots(q4_agent_pool_t *pool,
                                   uint32_t max_b,
                                   uint32_t max_batch,
                                   uint32_t desired_draft_n,
                                   bool has_dflash2,
                                   q4_agent_draft_slot_plan_t *out_plan) {
    if (!pool || !out_plan) return Q4_AGENT_ERR_INVALID;
    memset(out_plan, 0, sizeof(*out_plan));

    if (max_b == 0u || max_b > Q4_AGENT_POOL_MAX_BATCH) max_b = Q4_AGENT_POOL_MAX_BATCH;
    if (max_batch == 0u) max_batch = 8u;
    if (max_batch > 32u) max_batch = 32u;
    if (desired_draft_n > 15u) desired_draft_n = 15u;

    q4_agent_microbatch_t mb;
    int nb = q4_agent_pool_plan_microbatch(pool, max_b, max_batch, &mb);
    if (nb < 0) return nb;
    if (nb == 0 || mb.batch_b == 0u) {
        out_plan->max_batch = max_batch;
        return 0;
    }

    const uint32_t n = mb.batch_b;
    out_plan->n_slots   = n;
    out_plan->max_batch = max_batch;

    const uint32_t desired_t = (has_dflash2 && desired_draft_n > 0u) ? (1u + desired_draft_n) : 1u;
    uint32_t base_t = (max_batch >= n) ? (max_batch / n) : 1u;
    if (base_t > desired_t) base_t = desired_t;
    if (base_t < 1u) base_t = 1u;
    out_plan->verify_max_t = base_t;

    uint32_t total = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        out_plan->slot_ids[i]      = mb.slot_ids[i];
        out_plan->slot_prio[i]     = mb.prios[i];
        out_plan->slot_verify_k[i] = base_t;
        out_plan->slot_draft_k[i]  = base_t - 1u;
        total                     += base_t;
    }

    /* Distribute remaining verify budget round-robin in priority/L0 order up to desired_t */
    if (has_dflash2 && desired_t > base_t && total < max_batch) {
        uint32_t rem = max_batch - total;
        bool progressed = true;
        while (rem > 0u && progressed) {
            progressed = false;
            for (uint32_t i = 0u; i < n && rem > 0u; i++) {
                if (out_plan->slot_verify_k[i] < desired_t) {
                    out_plan->slot_verify_k[i]++;
                    out_plan->slot_draft_k[i]++;
                    total++;
                    rem--;
                    progressed = true;
                }
            }
        }
    }

    bool any_draft = false;
    for (uint32_t i = 0u; i < n; i++) {
        if (out_plan->slot_draft_k[i] > 0u) {
            any_draft = true;
            break;
        }
    }
    out_plan->total_verify_tokens = total;
    out_plan->dflash2_preserved   = any_draft;
    return (int)n;
}

/* ============================================================================
 * Instant Per-Slot & All-Background Kill Switches
 * ========================================================================== */

int q4_agent_pool_cancel(q4_agent_pool_t *pool, uint32_t slot_id) {
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_AGENT_ERR_INVALID;
    pthread_mutex_lock(&pool->mu);
    agent_slot_t *s = &pool->slots[slot_id];
    if (!s->in_use) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_AGENT_ERR_NOT_FOUND;
    }
    atomic_store_explicit(&s->cancelled, true, memory_order_release);
    s->queued_k_tokens = 0u;
    pool->total_cancels++;
    const bool need_abort =
        (atomic_load_explicit(&pool->running_slot_id, memory_order_acquire) == slot_id);
    q4_agent_abort_cb_t cb = need_abort ? pool->abort_cb : NULL;
    void *user = need_abort ? pool->abort_user : NULL;
    pthread_cond_broadcast(&pool->cv);
    pthread_mutex_unlock(&pool->mu);
    signal_dsp_cancel_mask_lockfree(pool, (1u << slot_id));
    invoke_abort_cb(cb, user);
    return Q4_AGENT_OK;
}

int q4_agent_pool_cancel_by_agent_id(q4_agent_pool_t *pool,
                                     const char *agent_id,
                                     uint32_t *out_slot_id) {
    if (!pool || !agent_id || !agent_id[0]) return Q4_AGENT_ERR_INVALID;
    char norm_id[Q4_AGENT_ID_MAX];
    sanitize_agent_id(agent_id, norm_id, 0u);
    pthread_mutex_lock(&pool->mu);
    int found = -1;
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        if (pool->slots[i].in_use &&
            (strcmp(pool->slots[i].agent_id, norm_id) == 0 ||
             strcmp(pool->slots[i].agent_id, agent_id) == 0)) {
            found = (int)i;
            break;
        }
    }
    /* Also allow numeric slot IDs ("0".."7") when no literal name matched */
    if (found < 0 && isdigit((unsigned char)agent_id[0]) && agent_id[1] == '\0') {
        uint32_t sid = (uint32_t)(agent_id[0] - '0');
        if (sid < Q4_AGENT_POOL_MAX_SLOTS && pool->slots[sid].in_use) {
            found = (int)sid;
        }
    }
    if (found < 0) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_AGENT_ERR_NOT_FOUND;
    }
    agent_slot_t *s = &pool->slots[found];
    atomic_store_explicit(&s->cancelled, true, memory_order_release);
    s->queued_k_tokens = 0u;
    pool->total_cancels++;
    const bool need_abort =
        (atomic_load_explicit(&pool->running_slot_id, memory_order_acquire) == (uint32_t)found);
    q4_agent_abort_cb_t cb = need_abort ? pool->abort_cb : NULL;
    void *user = need_abort ? pool->abort_user : NULL;
    if (out_slot_id) *out_slot_id = (uint32_t)found;
    pthread_cond_broadcast(&pool->cv);
    pthread_mutex_unlock(&pool->mu);
    signal_dsp_cancel_mask_lockfree(pool, (1u << (uint32_t)found));
    invoke_abort_cb(cb, user);
    return Q4_AGENT_OK;
}

uint32_t q4_agent_pool_cancel_all_background(q4_agent_pool_t *pool) {
    if (!pool) return 0u;
    pthread_mutex_lock(&pool->mu);
    uint32_t cnt = 0u;
    uint32_t cancel_mask = 0u;
    bool abort_running = false;
    uint32_t cur_run = atomic_load_explicit(&pool->running_slot_id, memory_order_acquire);
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        agent_slot_t *s = &pool->slots[i];
        if (!s->in_use || slot_prio_load(s) == Q4_AGENT_PRIO_P0_USER_VOICE) continue;
        if (!atomic_load_explicit(&s->cancelled, memory_order_acquire)) {
            atomic_store_explicit(&s->cancelled, true, memory_order_release);
            s->queued_k_tokens = 0u;
            pool->total_cancels++;
            cnt++;
            cancel_mask |= (1u << i);
        }
        if (cur_run == i) abort_running = true;
    }
    q4_agent_abort_cb_t cb = abort_running ? pool->abort_cb : NULL;
    void *user = abort_running ? pool->abort_user : NULL;
    pthread_cond_broadcast(&pool->cv);
    pthread_mutex_unlock(&pool->mu);
    signal_dsp_cancel_mask_lockfree(pool, cancel_mask);
    invoke_abort_cb(cb, user);
    return cnt;
}

/* ============================================================================
 * Telemetry & JSON Serializer (GET /api/v1/agents)
 * ========================================================================== */

static void fill_slot_info_locked(const agent_slot_t *s, q4_agent_slot_info_t *out) {
    memset(out, 0, sizeof(*out));
    out->slot_id         = s->slot_id;
    out->in_use          = s->in_use;
    snprintf(out->agent_id, sizeof(out->agent_id), "%s", s->agent_id);
    out->priority        = slot_prio_load(s);
    out->state           = s->state;
    out->token_pos          = s->token_pos;
    out->queued_k_tokens    = s->queued_k_tokens;
    out->preempted_at_layer = s->preempted_at_layer;
    out->pending_k_tokens   = s->pending_k_tokens;
    out->radix_node_id      = s->radix_node_id;
    out->age_ticks          = s->age_ticks + s->wait_age_ticks;
    out->l0_prefix_hash     = s->l0_prefix_hash;
    out->state_bytes        = s->state_bytes;
    out->dsp_arena_bytes    = s->dsp_arena_bytes;
    out->last_active_ns     = s->last_active_ns;
    out->last_switch_us     = s->last_switch_us;
    out->preempt_count      = s->preempt_count;
    out->resume_count       = s->resume_count;
    out->spill_count        = s->spill_count;
    out->reload_count       = s->reload_count;
    out->has_hot_state      = s->has_hot_state;
    out->dsp_slot_bound     = s->dsp_slot_bound;
    out->spilled_to_pc      = s->spilled_to_pc;
    out->has_grammar_fsm    = (s->grammar_fsm != NULL);
    out->cancelled          = atomic_load_explicit(&s->cancelled, memory_order_acquire);
    out->gdn_state_dtype    = s->gdn_state_dtype;
    out->gdn_q8_saved_bytes = s->gdn_q8_saved_bytes;
    out->gdn_state_compacted = s->has_hot_state &&
                               (s->gdn_state_dtype == Q4_GDN_STATE_DTYPE_Q8_0);
}

void q4_agent_pool_get_stats(const q4_agent_pool_t *pool, q4_agent_pool_stats_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->running_slot_id = Q4_AGENT_SLOT_INVALID;
    if (!pool) return;

    q4_agent_pool_t *mp = (q4_agent_pool_t *)pool;
    pthread_mutex_lock(&mp->mu);
    out->max_slots                = Q4_AGENT_POOL_MAX_SLOTS;
    out->max_hot_slots            = mp->max_hot_slots;
    out->running_slot_id          = atomic_load_explicit(&mp->running_slot_id, memory_order_acquire);
    out->p0_waiters               = atomic_load_explicit(&mp->p0_waiters, memory_order_acquire);
    out->p0_preempt_requested     = atomic_load_explicit(&mp->p0_preempt_requested, memory_order_acquire);
    out->p0_interrupt_seq         = atomic_load_explicit(&mp->p0_interrupt_seq, memory_order_acquire);
    out->total_preemptions        = mp->total_preemptions;
    out->total_resumes            = mp->total_resumes;
    out->total_hot_switches       = mp->total_hot_switches;
    out->total_spills             = mp->total_spills;
    out->total_reloads            = mp->total_reloads;
    out->total_cancels            = mp->total_cancels;
    out->total_microbatches       = mp->total_microbatches;
    out->last_switch_us           = mp->last_switch_us;
    out->max_hot_switch_us        = mp->max_hot_switch_us;
    out->gdn_q8_mode              = (uint32_t)mp->gdn_q8_mode;
    out->total_gdn_q8_compactions = mp->total_gdn_q8_compactions;
    out->total_gdn_q8_bytes_saved = mp->total_gdn_q8_bytes_saved;
    out->total_prefill_interleaves = mp->total_prefill_interleaves;

    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        const agent_slot_t *s = &mp->slots[i];
        if (!s->in_use) continue;
        out->active_slots++;
        if (s->has_hot_state) {
            out->hot_slots++;
            out->total_hot_bytes += s->state_bytes;
            if (s->gdn_state_dtype == Q4_GDN_STATE_DTYPE_Q8_0) {
                out->gdn_q8_compacted_slots++;
                out->gdn_q8_live_saved_bytes += s->gdn_q8_saved_bytes;
            }
        }
        if (s->state == Q4_HAGENT_PREEMPTED) out->preempted_slots++;
        if (s->state == Q4_HAGENT_SPILLED)   out->spilled_slots++;
        if (s->waiting_turn)                     out->queue_depth++;
    }
    pthread_mutex_unlock(&mp->mu);
}

int q4_agent_pool_get_slot_info(const q4_agent_pool_t *pool,
                                uint32_t slot_id,
                                q4_agent_slot_info_t *out) {
    if (!pool || !out || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_AGENT_ERR_INVALID;
    q4_agent_pool_t *mp = (q4_agent_pool_t *)pool;
    pthread_mutex_lock(&mp->mu);
    fill_slot_info_locked(&mp->slots[slot_id], out);
    pthread_mutex_unlock(&mp->mu);
    return Q4_AGENT_OK;
}

static size_t append_fmt(char *out, size_t cap, size_t pos, const char *s, bool *truncated) {
    if (!s) return pos;
    size_t n = strlen(s);
    if (pos >= cap || n >= cap - pos) {
        if (truncated) *truncated = true;
        if (cap > 0u && pos < cap) {
            size_t copy_n = (cap - 1u) - pos;
            if (copy_n > 0u) memcpy(out + pos, s, copy_n);
            out[cap - 1u] = '\0';
            return cap - 1u;
        }
        return pos;
    }
    memcpy(out + pos, s, n);
    out[pos + n] = '\0';
    return pos + n;
}

static void json_escape_id(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0u) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t j = 0u;
    for (const unsigned char *p = (const unsigned char *)src; *p && j + 1u < cap; p++) {
        unsigned char c = *p;
        if (c == '"' || c == '\\') {
            if (j + 2u >= cap) break;
            dst[j++] = '\\';
            dst[j++] = (char)c;
        } else if (c < 0x20u) {
            if (j + 6u >= cap) break;
            int w = snprintf(dst + j, cap - j, "\\u%04x", (unsigned)c);
            if (w <= 0) break;
            j += (size_t)w;
        } else {
            dst[j++] = (char)c;
        }
    }
    dst[j] = '\0';
}

int q4_agent_pool_format_json(const q4_agent_pool_t *pool, char *out, size_t cap) {
    if (!out || cap < 128u) return -1;
    out[0] = '\0';
    if (!pool) {
        int n = snprintf(out, cap, "{\"max_slots\":%u,\"max_hot_slots\":0,\"active_slots\":0,\"slots\":[]}",
                         Q4_AGENT_POOL_MAX_SLOTS);
        return (n > 0 && (size_t)n < cap) ? n : -1;
    }

    q4_agent_pool_stats_t st;
    q4_agent_slot_info_t  infos[Q4_AGENT_POOL_MAX_SLOTS];
    q4_agent_pool_get_stats(pool, &st);
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        (void)q4_agent_pool_get_slot_info(pool, i, &infos[i]);
    }

    char head[1024];
    int run_id = (st.running_slot_id == Q4_AGENT_SLOT_INVALID) ? -1 : (int)st.running_slot_id;
    int hn = snprintf(head, sizeof(head),
             "{\"max_slots\":%u,\"max_hot_slots\":%u,\"active_slots\":%u,"
             "\"hot_slots\":%u,\"preempted_slots\":%u,\"spilled_slots\":%u,"
             "\"running_slot_id\":%d,\"queue_depth\":%u,\"p0_waiters\":%u,"
             "\"p0_preempt_requested\":%s,\"p0_interrupt_seq\":%llu,"
             "\"total_hot_bytes\":%llu,\"total_preemptions\":%llu,\"total_resumes\":%llu,"
             "\"total_hot_switches\":%llu,\"total_spills\":%llu,\"total_reloads\":%llu,"
             "\"total_cancels\":%llu,\"total_microbatches\":%llu,"
             "\"last_switch_us\":%.2f,\"max_hot_switch_us\":%.2f,"
             "\"gdn_q8_mode\":\"%s\",\"gdn_q8_compacted_slots\":%u,"
             "\"gdn_q8_live_saved_bytes\":%llu,\"total_gdn_q8_compactions\":%llu,"
             "\"total_gdn_q8_bytes_saved\":%llu,\"total_prefill_interleaves\":%llu,\"slots\":[",
             st.max_slots, st.max_hot_slots, st.active_slots,
             st.hot_slots, st.preempted_slots, st.spilled_slots,
             run_id, st.queue_depth, st.p0_waiters,
             st.p0_preempt_requested ? "true" : "false",
             (unsigned long long)st.p0_interrupt_seq,
             (unsigned long long)st.total_hot_bytes,
             (unsigned long long)st.total_preemptions,
             (unsigned long long)st.total_resumes,
             (unsigned long long)st.total_hot_switches,
             (unsigned long long)st.total_spills,
             (unsigned long long)st.total_reloads,
             (unsigned long long)st.total_cancels,
             (unsigned long long)st.total_microbatches,
             st.last_switch_us, st.max_hot_switch_us,
             q4_gdn_state_q8_mode_name((q4_gdn_state_q8_mode_t)st.gdn_q8_mode),
             st.gdn_q8_compacted_slots,
             (unsigned long long)st.gdn_q8_live_saved_bytes,
             (unsigned long long)st.total_gdn_q8_compactions,
             (unsigned long long)st.total_gdn_q8_bytes_saved,
             (unsigned long long)st.total_prefill_interleaves);

    bool truncated = (hn < 0 || (size_t)hn >= sizeof(head));
    size_t pos = append_fmt(out, cap, 0u, head, &truncated);
    bool first = true;
    for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
        const q4_agent_slot_info_t *si = &infos[i];
        if (!si->in_use) continue;
        char esc_id[Q4_AGENT_ID_MAX * 2u + 8u];
        json_escape_id(si->agent_id, esc_id, sizeof(esc_id));
        char item[768];
        int in = snprintf(item, sizeof(item),
                 "%s{\"slot_id\":%u,\"agent_id\":\"%s\",\"priority\":\"%s\","
                 "\"state\":\"%s\",\"token_pos\":%u,\"queued_k\":%u,"
                 "\"radix_node_id\":%u,\"l0_prefix_hash\":\"%016llx\","
                 "\"state_bytes\":%llu,\"has_hot_state\":%s,\"spilled_to_pc\":%s,"
                 "\"gdn_state_dtype\":%u,\"gdn_q8_saved_bytes\":%llu,"
                 "\"has_grammar_fsm\":%s,\"cancelled\":%s,\"age_ticks\":%u,"
                 "\"preempt_count\":%llu,\"resume_count\":%llu,"
                 "\"spill_count\":%llu,\"reload_count\":%llu,\"last_switch_us\":%.2f}",
                 first ? "" : ",",
                 si->slot_id, esc_id,
                 q4_agent_prio_name(si->priority),
                 q4_agent_slot_state_name(si->state),
                 si->token_pos, si->queued_k_tokens,
                 si->radix_node_id, (unsigned long long)si->l0_prefix_hash,
                 (unsigned long long)si->state_bytes,
                 si->has_hot_state ? "true" : "false",
                 si->spilled_to_pc ? "true" : "false",
                 si->gdn_state_dtype,
                 (unsigned long long)si->gdn_q8_saved_bytes,
                 si->has_grammar_fsm ? "true" : "false",
                 si->cancelled ? "true" : "false",
                 si->age_ticks,
                 (unsigned long long)si->preempt_count,
                 (unsigned long long)si->resume_count,
                 (unsigned long long)si->spill_count,
                 (unsigned long long)si->reload_count,
                 si->last_switch_us);
        if (in < 0 || (size_t)in >= sizeof(item)) truncated = true;
        first = false;
        pos = append_fmt(out, cap, pos, item, &truncated);
    }
    pos = append_fmt(out, cap, pos, "]}", &truncated);
    return (!truncated && pos < cap) ? (int)pos : -1;
}

/* ============================================================================
 * Wave-4E (#1452): Live DSP op=40/41/42 Integration
 * ========================================================================== */

void q4_agent_pool_attach_dsp(q4_agent_pool_t *pool, q4_engine_t *eng) {
    if (!pool) return;
    pthread_mutex_lock(&pool->mu);
    pool->dsp_eng = eng;
    pthread_mutex_unlock(&pool->mu);
    refresh_dsp_ctrl_cache(pool, eng);
}

uint32_t q4_agent_pool_signal_dsp_p0_preempt(q4_agent_pool_t *pool,
                                             uint32_t preempt_reason,
                                             uint32_t preempt_after_layer) {
    if (!pool) return 0u;
    atomic_fetch_add_explicit(&pool->p0_interrupt_seq, 1ULL, memory_order_acq_rel);
    return signal_dsp_p0_lockfree(pool, preempt_reason, preempt_after_layer);
}

int q4_agent_pool_mark_dsp_preempted(q4_agent_pool_t *pool,
                                     uint32_t slot_id,
                                     uint32_t preempted_at_layer,
                                     uint32_t pending_k_tokens) {
    if (!pool || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_AGENT_ERR_INVALID;
    pthread_mutex_lock(&pool->mu);
    agent_slot_t *s = &pool->slots[slot_id];
    if (!s->in_use) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_AGENT_ERR_NOT_FOUND;
    }
    s->state              = Q4_HAGENT_PREEMPTED;
    s->preempted_at_layer = preempted_at_layer;
    s->pending_k_tokens   = pending_k_tokens;
    s->preempt_count++;
    s->last_active_ns     = q4_now_ns();
    pool->total_preemptions++;
    if (atomic_load_explicit(&pool->running_slot_id, memory_order_acquire) == slot_id) {
        atomic_store_explicit(&pool->running_slot_id, Q4_AGENT_SLOT_INVALID, memory_order_release);
    }
    pthread_cond_broadcast(&pool->cv);
    pthread_mutex_unlock(&pool->mu);
    return Q4_AGENT_OK;
}

static int ensure_dsp_slot_arena_for_pool(q4_agent_pool_t *pool,
                                          q4_engine_t *eng,
                                          uint32_t slot_id,
                                          uint32_t max_ctx_len,
                                          uint32_t max_k_tokens,
                                          uint32_t kv_format,
                                          uint32_t slot_flags,
                                          uint32_t prio) {
    if (!q4_engine_agent_dsp_ready(eng)) {
        uint32_t budget = 0u;
        if (pool) {
            pthread_mutex_lock(&pool->mu);
            budget = pool->max_hot_slots;
            pthread_mutex_unlock(&pool->mu);
        }
        int irc = q4_engine_agent_dsp_init(eng, budget);
        if (irc != Q4_OK) return irc;
    }
    refresh_dsp_ctrl_cache(pool, eng);

    if (q4_engine_agent_slot_arena(eng, slot_id) != NULL) {
        return Q4_OK;
    }

    int arc = q4_engine_agent_slot_alloc(eng, slot_id, max_ctx_len, max_k_tokens,
                                         kv_format, slot_flags, prio, slot_id);
    if (arc == Q4_ERR_OOM_VTCM && pool != NULL) {
        /* Hot-slot budget full (e.g. 12 GB -> 2 hot slots): evict LRU lower-priority DSP arena,
         * spilling/preserving victim KV+GDN state BEFORE freeing its DSP arena! */
        int victim = -1;
        bool victim_is_active = false;
        int32_t *victim_toks = NULL;
        uint32_t victim_n_toks = 0u;
        pthread_mutex_lock(&pool->mu);
        for (uint32_t i = 0u; i < Q4_AGENT_POOL_MAX_SLOTS; i++) {
            if (i == slot_id) continue;
            if (q4_engine_agent_slot_arena(eng, i) == NULL) continue;
            const agent_slot_t *s = &pool->slots[i];
            if (s->state == Q4_HAGENT_RUNNING) continue;
            if (victim < 0) {
                victim = (int)i;
            } else {
                const agent_slot_t *v = &pool->slots[victim];
                const q4_agent_prio_t sp = slot_prio_load(s);
                const q4_agent_prio_t vp = slot_prio_load(v);
                if ((int)sp > (int)vp ||
                    (sp == vp && s->last_active_ns < v->last_active_ns)) {
                    victim = (int)i;
                }
            }
        }
        if (victim >= 0) {
            victim_is_active = (pool->active_loaded_slot == (uint32_t)victim);
            const agent_slot_t *vs = &pool->slots[victim];
            if (victim_is_active && vs->tokens && vs->n_tokens > 0u) {
                victim_toks = (int32_t *)malloc((size_t)vs->n_tokens * sizeof(int32_t));
                if (victim_toks) {
                    memcpy(victim_toks, vs->tokens, (size_t)vs->n_tokens * sizeof(int32_t));
                    victim_n_toks = vs->n_tokens;
                }
            }
        }
        pthread_mutex_unlock(&pool->mu);

        if (victim >= 0) {
            /* If victim currently owns the live engine state, export it BEFORE freeing the DSP arena */
            q4_prefix_state_t exported;
            memset(&exported, 0, sizeof(exported));
            bool have_exported = false;
            if (victim_is_active &&
                q4_engine_export_state(eng, victim_toks, victim_n_toks, &exported) == 0) {
                have_exported = true;
            }
            free(victim_toks);
            victim_toks = NULL;

            pthread_mutex_lock(&pool->mu);
            agent_slot_t *vs = &pool->slots[victim];
            if (have_exported) {
                if (pool->spill_pc && vs->tokens && vs->n_tokens > 0u) {
                    int src = q4_prefix_cache_save_move(pool->spill_pc,
                                                        vs->tokens, vs->n_tokens,
                                                        Q4_PC_ANCHOR_EXACT,
                                                        &exported);
                    slot_clear_hot_state(vs);
                    vs->spilled_to_pc = (src == 0);
                } else {
                    /* Keep exported state in host RAM if no disk spill_pc is attached */
                    slot_clear_hot_state(vs);
                    vs->hot_state     = exported;
                    memset(&exported, 0, sizeof(exported));
                    vs->has_hot_state = true;
                    vs->state_bytes   = state_total_bytes(&vs->hot_state);
                    slot_sync_gdn_meta_locked(vs);
                    vs->spilled_to_pc = false;
                }
            } else if (vs->has_hot_state && pool->spill_pc && vs->tokens && vs->n_tokens > 0u) {
                int src = q4_prefix_cache_save_move(pool->spill_pc,
                                                    vs->tokens, vs->n_tokens,
                                                    Q4_PC_ANCHOR_EXACT,
                                                    &vs->hot_state);
                vs->has_hot_state      = false;
                vs->state_bytes        = 0ULL;
                vs->gdn_state_dtype    = Q4_GDN_STATE_DTYPE_FP32;
                vs->gdn_q8_saved_bytes = 0ULL;
                vs->spilled_to_pc      = (src == 0);
            }

            vs->dsp_slot_bound  = false;
            vs->dsp_arena_bytes = 0ULL;
            if (vs->state == Q4_HAGENT_HOT || vs->state == Q4_HAGENT_PREEMPTED) {
                vs->state = Q4_HAGENT_SPILLED;
            }
            if (pool->active_loaded_slot == (uint32_t)victim) {
                pool->active_loaded_slot = Q4_AGENT_SLOT_INVALID;
            }
            vs->spill_count++;
            pool->total_spills++;
            pthread_mutex_unlock(&pool->mu);

            q4_prefix_state_free(&exported);
            q4_engine_agent_slot_free(eng, (uint32_t)victim);
            arc = q4_engine_agent_slot_alloc(eng, slot_id, max_ctx_len, max_k_tokens,
                                             kv_format, slot_flags, prio, slot_id);
        }
    }
    return arc;
}

int q4_agent_pool_dsp_bind_slot(q4_agent_pool_t *pool,
                                q4_engine_t *eng,
                                uint32_t slot_id,
                                uint32_t max_ctx_len,
                                uint32_t max_k_tokens,
                                uint32_t kv_format,
                                uint32_t slot_flags,
                                bool bind_preempt_ctrl,
                                q4_cpl_t *out_cpl) {
    if (!pool || !eng || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_ERR_INVALID_ARG;
    const uint64_t t0 = q4_now_ns();

    pthread_mutex_lock(&pool->mu);
    agent_slot_t *s = &pool->slots[slot_id];
    if (!s->in_use) {
        pthread_mutex_unlock(&pool->mu);
        return Q4_ERR_INVALID_ARG;
    }
    const uint32_t prio = (uint32_t)slot_prio_load(s);
    pool->dsp_eng = eng;
    pthread_mutex_unlock(&pool->mu);

    int arc = ensure_dsp_slot_arena_for_pool(pool, eng, slot_id, max_ctx_len, max_k_tokens,
                                             kv_format, slot_flags, prio);
    if (arc != Q4_OK) return arc;

    uint64_t ctrl_va = 0ULL;
    if (bind_preempt_ctrl) {
        (void)q4_engine_agent_preempt_ctrl(eng, &ctrl_va);
    } else {
        ctrl_va = 0xFFFFFFFFFFFFFFFFULL;
    }
    int brc = q4_dsp_agent_slot_bind(eng, slot_id, NULL, true, ctrl_va, out_cpl);
    if (brc != Q4_OK) return brc;

    const double sw_us = (double)(q4_now_ns() - t0) * 1e-3;
    const q4_dsp_agent_slot_arena_t *ar = q4_engine_agent_slot_arena(eng, slot_id);
    q4_agent_slot_desc_t *sd = q4_engine_agent_slot_desc(eng, slot_id, NULL);

    pthread_mutex_lock(&pool->mu);
    s = &pool->slots[slot_id];
    s->dsp_slot_bound  = true;
    s->dsp_arena_bytes = ar ? (uint64_t)ar->total_bytes : 0ULL;
    if (sd) {
        s->token_pos          = sd->token_pos;
        s->preempted_at_layer = sd->preempted_at_layer;
        s->pending_k_tokens   = sd->pending_k_tokens;
    }
    s->last_switch_us = sw_us;
    s->last_active_ns = q4_now_ns();
    if (s->state == Q4_HAGENT_IDLE) s->state = Q4_HAGENT_HOT;
    pool->active_loaded_slot = slot_id;
    pool->last_switch_us     = sw_us;
    pool->total_hot_switches++;
    if (sw_us > pool->max_hot_switch_us) pool->max_hot_switch_us = sw_us;
    pthread_mutex_unlock(&pool->mu);
    return Q4_OK;
}

int q4_agent_pool_dsp_resume_slot(q4_agent_pool_t *pool,
                                  q4_engine_t *eng,
                                  uint32_t slot_id,
                                  uint32_t step_flags,
                                  uint64_t logits_out_va,
                                  uint64_t hidden_out_va,
                                  uint64_t out_tokens_va,
                                  q4_cpl_t *out_cpl) {
    if (!pool || !eng || slot_id >= Q4_AGENT_POOL_MAX_SLOTS) return Q4_ERR_INVALID_ARG;
    refresh_dsp_ctrl_cache(pool, eng);

    q4_agent_slot_desc_t *sd = q4_engine_agent_slot_desc(eng, slot_id, NULL);
    if (!sd || sd->state != Q4_AGENT_SLOT_PREEMPTED) return Q4_ERR_INVALID_ARG;

    uint32_t pending_k = sd->pending_k_tokens;
    uint32_t pos_start = sd->token_pos;
    int rc = q4_dsp_agent_resume_layer(eng, slot_id, NULL, false,
                                       pending_k, pos_start, 0u, step_flags,
                                       logits_out_va, hidden_out_va, out_tokens_va, out_cpl);

    pthread_mutex_lock(&pool->mu);
    agent_slot_t *s = &pool->slots[slot_id];
    if (s->in_use) {
        if (rc == Q4_OK) {
            s->token_pos          = sd->token_pos;
            s->preempted_at_layer = Q4_AGENT_LAYER_NONE;
            s->pending_k_tokens   = 0u;
            if (s->state == Q4_HAGENT_PREEMPTED) s->state = Q4_HAGENT_HOT;
            s->resume_count++;
            s->last_active_ns     = q4_now_ns();
            pool->total_resumes++;
        } else if (rc == Q4_AGENT_STATUS_PREEMPTED) {
            s->preempted_at_layer = sd->preempted_at_layer;
            s->pending_k_tokens   = sd->pending_k_tokens;
            s->state              = Q4_HAGENT_PREEMPTED;
            s->preempt_count++;
            pool->total_preemptions++;
        }
    }
    pthread_mutex_unlock(&pool->mu);
    return rc;
}

int q4_agent_pool_dispatch_microbatch(q4_agent_pool_t *pool,
                                      q4_engine_t *eng,
                                      const q4_agent_mb_dispatch_opts_t *opts,
                                      const q4_agent_mb_slot_io_t slot_io[Q4_AGENT_POOL_MAX_SLOTS],
                                      q4_agent_microbatch_t *out_plan,
                                      q4_cpl_t *out_cpl) {
    if (!pool || !eng || !opts || !slot_io) return Q4_ERR_INVALID_ARG;
    q4_agent_microbatch_t plan;
    memset(&plan, 0, sizeof(plan));
    int planned = q4_agent_pool_plan_microbatch(pool, opts->max_b, opts->max_total_k, &plan);
    if (out_plan) *out_plan = plan;
    if (planned <= 0) return planned;

    if (!q4_engine_agent_dsp_ready(eng)) {
        int irc = q4_engine_agent_dsp_init(eng, 0u);
        if (irc != Q4_OK) return irc;
    }
    refresh_dsp_ctrl_cache(pool, eng);

    /* Ensure every planned slot has an active DSP arena */
    for (uint32_t b = 0u; b < plan.batch_b; b++) {
        const uint32_t sid = plan.slot_ids[b];
        if (q4_engine_agent_slot_arena(eng, sid) == NULL) {
            int arc = ensure_dsp_slot_arena_for_pool(pool, eng, sid, 4096u,
                                                     (plan.k_tokens[b] < 8u) ? 8u : plan.k_tokens[b],
                                                     Q4_KV_FMT_K8V4_G64, 0u, (uint32_t)plan.prios[b]);
            if (arc != Q4_OK) return arc;
        }
    }

    uint64_t slot_tbl_va = 0ULL, ctrl_va = 0ULL;
    q4_agent_slot_desc_t *stbl = q4_engine_agent_slot_table(eng, &slot_tbl_va);
    (void)q4_engine_agent_preempt_ctrl(eng, &ctrl_va);
    if (!stbl || slot_tbl_va == 0ULL) return Q4_ERR_NOT_INIT;

    /* Clean single-slot sequential fallback when requested (e.g. force_sequential or B=1) */
    const bool use_seq = opts->force_sequential ||
                         (opts->max_b == 1u && plan.batch_b == 1u && opts->start_layer == 0u);
    if (use_seq) {
        int last_rc = Q4_OK;
        for (uint32_t b = 0u; b < plan.batch_b; b++) {
            const uint32_t sid = plan.slot_ids[b];
            const uint32_t kb  = plan.k_tokens[b];
            const q4_agent_mb_slot_io_t *io = &slot_io[sid];
            const uint64_t bind_ctrl = (opts->req_flags & Q4_MB_REQ_FLAG_ALLOW_PREEMPT)
                                     ? ctrl_va : 0xFFFFFFFFFFFFFFFFULL;
            int brc = q4_dsp_agent_slot_bind(eng, sid, NULL, true, bind_ctrl, NULL);
            if (brc != Q4_OK) return brc;
            uint32_t fflags = opts->step_flags;
            if (io->embd_in_va != 0ULL) fflags |= Q4_STEP_FLAG_HAS_EMBD_IN;
            if ((opts->req_flags & Q4_MB_REQ_FLAG_RUN_LM_HEAD) ||
                (io->entry_flags & Q4_MB_ENTRY_FLAG_EMIT_LOGITS) || io->logits_out_va != 0ULL) {
                fflags |= Q4_STEP_FLAG_COMPUTE_LOGITS;
            }
            last_rc = q4_dsp_agent_forward_bound(eng, kb, stbl[sid].token_pos, fflags,
                                                 io->token_ids_va, io->embd_in_va, io->ple_emb_va,
                                                 io->logits_out_va, opts->hidden_out_va,
                                                 io->out_tokens_va, out_cpl);
            pthread_mutex_lock(&pool->mu);
            agent_slot_t *s = &pool->slots[sid];
            if (s->in_use) {
                s->token_pos          = stbl[sid].token_pos;
                s->preempted_at_layer = stbl[sid].preempted_at_layer;
                s->pending_k_tokens   = stbl[sid].pending_k_tokens;
                if (last_rc == Q4_AGENT_STATUS_PREEMPTED) {
                    s->state = Q4_HAGENT_PREEMPTED;
                    s->preempt_count++;
                    pool->total_preemptions++;
                }
            }
            pthread_mutex_unlock(&pool->mu);
            if (last_rc != Q4_OK) return last_rc;
        }
        return Q4_OK;
    }

    /* Pack q4_microbatch_req_t and submit Q4_OP_AGENT_MICROBATCH (41) or Form-A RESUME_LAYER (42) */
    q4_microbatch_req_t mreq;
    memset(&mreq, 0, sizeof(mreq));
    mreq.magic           = Q4_AGENT_POOL_MAGIC;
    mreq.abi_version     = Q4_AGENT_POOL_ABI_VERSION;
    mreq.batch_b         = plan.batch_b;
    mreq.total_k         = plan.total_k_tokens;
    mreq.req_flags       = opts->req_flags;
    mreq.start_layer     = opts->start_layer;
    mreq.end_layer       = (opts->end_layer > 0u) ? opts->end_layer : (Q4_TRUNK_LAYERS - 1u);
    mreq.slot_table_va   = slot_tbl_va;
    mreq.preempt_ctrl_va = (opts->req_flags & Q4_MB_REQ_FLAG_ALLOW_PREEMPT) ? ctrl_va : 0ULL;
    mreq.host_submit_us  = q4_now_ns() / 1000ULL;

    bool any_resume = (opts->start_layer > 0u);
    for (uint32_t b = 0u; b < plan.batch_b; b++) {
        const uint32_t sid = plan.slot_ids[b];
        const q4_agent_mb_slot_io_t *io = &slot_io[sid];
        mreq.entries[b].slot_id       = sid;
        mreq.entries[b].k_tokens      = plan.k_tokens[b];
        mreq.entries[b].entry_flags   = io->entry_flags ? io->entry_flags : Q4_MB_ENTRY_FLAG_EMIT_LOGITS;
        mreq.entries[b].token_ids_va  = io->token_ids_va;
        mreq.entries[b].embd_in_va    = io->embd_in_va;
        mreq.entries[b].ple_emb_va    = io->ple_emb_va;
        mreq.entries[b].logits_out_va = io->logits_out_va;
        if (mreq.entries[b].entry_flags & Q4_MB_ENTRY_FLAG_RESUME_MID_LAYER) {
            any_resume = true;
        }
    }

    int rc = any_resume
           ? q4_dsp_agent_resume_layer(eng, 0u, &mreq, true, 0u, 0u, 0u, opts->step_flags,
                                       0ULL, opts->hidden_out_va, 0ULL, out_cpl)
           : q4_dsp_agent_microbatch(eng, &mreq, opts->step_flags, opts->extra_arg7,
                                     opts->hidden_out_va, out_cpl);

    /* Sync per-slot token_pos & preemption state back to host agent pool */
    pthread_mutex_lock(&pool->mu);
    for (uint32_t b = 0u; b < plan.batch_b; b++) {
        const uint32_t sid = plan.slot_ids[b];
        agent_slot_t *s = &pool->slots[sid];
        if (!s->in_use) continue;
        s->token_pos          = stbl[sid].token_pos;
        s->preempted_at_layer = stbl[sid].preempted_at_layer;
        s->pending_k_tokens   = stbl[sid].pending_k_tokens;
        s->last_active_ns     = q4_now_ns();
        if (rc == Q4_OK) {
            if (s->state == Q4_HAGENT_PREEMPTED) {
                s->state = Q4_HAGENT_HOT;
                s->resume_count++;
                pool->total_resumes++;
            }
        } else if (rc == Q4_AGENT_STATUS_PREEMPTED &&
                   stbl[sid].state == Q4_AGENT_SLOT_PREEMPTED) {
            s->state = Q4_HAGENT_PREEMPTED;
            s->preempt_count++;
            pool->total_preemptions++;
        }
    }
    pthread_mutex_unlock(&pool->mu);
    return rc;
}
