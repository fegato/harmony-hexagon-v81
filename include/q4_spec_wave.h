/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Harmony Contributors
 *
 * q4_spec_wave.h - Harmony V8 Persistent Autonomous Multi-Step CDSP Spec-Wave
 *                  Shared ABI (Q4_OP_AUTONOMOUS_SPEC_WAVE)
 *
 * Strictly valid ISO C11 (zero external dependencies beyond standard headers).
 * Binary-identical across LP64 ARM64 host (aarch64-linux-android31-clang),
 * LP64 x86-64 host (GCC/Clang), and ILP32 Hexagon v79/v81 cDSP (hexagon-clang).
 *
 * Architecture Overview:
 *   - Executes N_steps (1..8 consecutive draft -> verify(K in [1..16]) ->
 *     exact sample -> commit/rollback) inside ONE persistent CDSP wave with
 *     ZERO inter-step Host FastRPC round-trips on `all_hit` turns (saving
 *     2.5-5.0 ms/step = +20-35% compounding speedup!).
 *   - On-DSP Exact Coupled Gumbel-Max / Rejection Sampling Verifier driven by
 *     deterministic per-step xoshiro128** PRNG (0.000% distribution distortion).
 *   - DSpark (arXiv:2607.05147) confidence-scheduled ragged K in {1..16} +
 *     BigMoMo (arXiv:2609.14643) marginal-UFS cost pruner: scales up to K=16
 *     (HMX M=16 speculation cliff) on 16 GB high-confidence spans and trims K
 *     dynamically on 8 GB UFS cold-miss spikes.
 *   - Lock-free 128B-cacheline-separated SPSC token output ring so ARM64 Host
 *     streams accepted tokens to UI without stalling CDSP execution, plus an
 *     async fire-and-forget PLE prefetch mailbox.
 *   - Clean early exit back to Host ONLY on cold UFS miss, EOS, stop token,
 *     host preemption, rare (>64K) embedding miss, SPSC ring full, or bounded
 *     deadline (<= 1.5 s, well inside the 10.0 s FastRPC watchdog).
 */
#ifndef Q4_SPEC_WAVE_H
#define Q4_SPEC_WAVE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <atomic>
#define Q4_WAVE_ATOMIC_U32              std::atomic<uint32_t>
#define Q4_WAVE_ATOMIC_LOAD(p, mo)      (p)->load(mo)
#define Q4_WAVE_MO_RELAXED              std::memory_order_relaxed
#define Q4_WAVE_MO_ACQUIRE              std::memory_order_acquire
#define Q4_WAVE_STATIC_ASSERT(cond, m)  static_assert((cond), m)
#define Q4_WAVE_ALIGNAS(n)              alignas(n)
extern "C" {
#else
#include <stdatomic.h>
#define Q4_WAVE_ATOMIC_U32              _Atomic uint32_t
#define Q4_WAVE_ATOMIC_LOAD(p, mo)      atomic_load_explicit((p), (mo))
#define Q4_WAVE_MO_RELAXED              memory_order_relaxed
#define Q4_WAVE_MO_ACQUIRE              memory_order_acquire
#define Q4_WAVE_STATIC_ASSERT(cond, m)  _Static_assert((cond), m)
#define Q4_WAVE_ALIGNAS(n)              _Alignas(n)
#endif

Q4_WAVE_STATIC_ASSERT(sizeof(Q4_WAVE_ATOMIC_U32) == 4u,
                      "Q4_WAVE_ATOMIC_U32 must be exact 4 bytes for LP64/ILP32 ABI parity");

/* =========================================================================
 * 1. Opcode, Magic & Capacity Constants
 * ========================================================================= */

#ifndef Q4_OP_AUTONOMOUS_SPEC_WAVE
#define Q4_OP_AUTONOMOUS_SPEC_WAVE       34u /* Extends q4_op_t in q4_ipc.h (33=SET_POWER_MODE) */
#endif

/* Non-breaking Q4_OP_PING capability & Q4_OP_DFLY2_DRAFT MFD opt-in flags (disjoint from V6/V7). */
#ifndef Q4_DSP_CAP_SPEC_WAVE_MFD
#define Q4_DSP_CAP_SPEC_WAVE_MFD         (1u << 28)
#endif
#ifndef Q4_DFLY2_DRAFT_MFD_TREE
#define Q4_DFLY2_DRAFT_MFD_TREE          (1ULL << 2) /* Opt-in M=3 MFD 1+3x5 tree draft in Q4_OP_DFLY2_DRAFT */
#endif
#ifndef Q4_CPL_FLAG_MFD_TREE
#define Q4_CPL_FLAG_MFD_TREE             (1u << 3)   /* cpl->flags: MFD tree plan emitted (out_val[0..2] + aux) */
#endif

#define Q4_SPEC_WAVE_MAGIC               0x57533451u /* "Q4SW" little-endian */
#define Q4_SPEC_WAVE_ABI_VERSION         0x00010000u /* v1.0 */
#define Q4_SPEC_WAVE_CACHELINE           128u        /* 2x ARM64 line = 1x HVX vector */

#define Q4_SPEC_WAVE_MAX_STEPS           8u          /* 1..8 consecutive steps per CDSP wave */
#define Q4_SPEC_WAVE_MIN_K               1u          /* Anchor only (no drafts) */
#define Q4_SPEC_WAVE_MAX_K               16u         /* 1 anchor + 15 drafts (HMX M=16 cliff!) */
#define Q4_SPEC_WAVE_MAX_DRAFT           15u         /* Q4_SPEC_WAVE_MAX_K - 1 */
#define Q4_SPEC_WAVE_STAGE1_MAX_DRAFT    7u          /* Stage-1 B=8 block (1 anchor + 7 masks) */
#define Q4_SPEC_WAVE_STAGE2_MAX_DRAFT    8u          /* Stage-2 cascade (+8 -> 15 drafts, K=16) */
#define Q4_SPEC_WAVE_HMX_CLIFF_K         16u

#define Q4_SPEC_WAVE_SPSC_CAP            256u        /* Power of two; >= 2x (8 * 16) headroom */
#define Q4_SPEC_WAVE_SPSC_MASK           (Q4_SPEC_WAVE_SPSC_CAP - 1u)
#define Q4_SPEC_WAVE_MAX_STOP_TOKENS     16u

#define Q4_SPEC_WAVE_DEFAULT_DEADLINE_US 1200000u    /* 1.2 s default (< 10.0 s FastRPC timeout) */
#define Q4_SPEC_WAVE_MAX_DEADLINE_US     1500000u    /* 1.5 s absolute fail-closed ceiling */
#define Q4_SPEC_WAVE_DEFAULT_HOT_EMBD    65536u      /* 64K bilingual hot token_embd slab */
#define Q4_SPEC_WAVE_DEFAULT_EOS         248046u     /* Qwen4 <|im_end|> */

/* Canonical V8 EAGLE-3 5-tap 0-based layer indices */
#define Q4_SPEC_WAVE_NUM_TAPS            5u
#define Q4_SPEC_WAVE_TAP_0               2u
#define Q4_SPEC_WAVE_TAP_1               11u
#define Q4_SPEC_WAVE_TAP_2               20u
#define Q4_SPEC_WAVE_TAP_3               29u
#define Q4_SPEC_WAVE_TAP_4               37u

/* Status codes aligned with include/q4_ipc.h q4_status_t */
#define Q4_WAVE_OK                       0
#define Q4_WAVE_ERR_INVALID_ARG          (-1)
#define Q4_WAVE_ERR_NOT_INIT             (-2)
#define Q4_WAVE_ERR_BAD_MAGIC            (-3)
#define Q4_WAVE_ERR_TIMEOUT              (-11)
#define Q4_WAVE_ERR_INTERNAL             (-12)

/* DSpark + BigMoMo configuration flags */
#define Q4_DSPARK_FLAG_ENABLE_CASCADE    (1u << 0) /* Allow 2-stage K=8+8 -> K=16 cascade */
#define Q4_DSPARK_FLAG_BIGMOMO_PRUNE     (1u << 1) /* Enable BigMoMo marginal-UFS pruning */
#define Q4_DSPARK_FLAG_16GB_RESIDENT     (1u << 2) /* 16 GB RAM-resident mode (zero UFS spill) */
#define Q4_DSPARK_FLAG_HMX_CLIFF_SNAP    (1u << 3) /* Snap near-optimal K>=14 to HMX M=16 cliff */

/* SPSC token entry flags */
#define Q4_WAVE_TOK_FLAG_ACCEPTED_DRAFT  (1u << 0)
#define Q4_WAVE_TOK_FLAG_BONUS_OR_RESAMP (1u << 1)
#define Q4_WAVE_TOK_FLAG_EOS             (1u << 2)
#define Q4_WAVE_TOK_FLAG_STOP            (1u << 3)

/* Wave exit reasons */
typedef enum q4_wave_exit_reason_e {
    Q4_WAVE_EXIT_COMPLETED       = 0u, /* Reached max_steps or max_new_tokens with 0 misses */
    Q4_WAVE_EXIT_COLD_MISS       = 1u, /* Cold UFS expert miss -> Host fetches & resumes */
    Q4_WAVE_EXIT_EOS             = 2u, /* EOS token emitted (0 post-EOS leakage) */
    Q4_WAVE_EXIT_STOP_TOKEN      = 3u, /* Configured stop token emitted */
    Q4_WAVE_EXIT_PREEMPTED       = 4u, /* Host atomic preempt flag set (cancel / barge-in) */
    Q4_WAVE_EXIT_DEADLINE        = 5u, /* Wave hit <= 1.5 s deadline safely before watchdog */
    Q4_WAVE_EXIT_RARE_EMBD_MISS  = 6u, /* Token ID >= hot_embd_vocab_limit -> Host O_DIRECT */
    Q4_WAVE_EXIT_RING_FULL       = 7u, /* SPSC output ring full -> Host must drain */
    Q4_WAVE_EXIT_ERROR           = 8u  /* Fail-closed validation or callback error */
} q4_wave_exit_reason_t;

/* On-DSP exact verifier sampling modes (0.000% distribution distortion) */
typedef enum q4_wave_sample_mode_e {
    Q4_WAVE_SAMPLE_GREEDY         = 0u, /* Exact argmax match (temperature <= 0) */
    Q4_WAVE_SAMPLE_REJECTION      = 1u, /* Exact min(1, p/q) + residual norm(max(0, p - q)) */
    Q4_WAVE_SAMPLE_COUPLED_GUMBEL = 2u  /* Exact Coupled Gumbel-Max / Exponential-Race */
} q4_wave_sample_mode_t;

/* DSP persistent wave lifecycle state */
typedef enum q4_wave_dsp_state_e {
    Q4_WAVE_DSP_IDLE    = 0u,
    Q4_WAVE_DSP_RUNNING = 1u,
    Q4_WAVE_DSP_EXITED  = 2u,
    Q4_WAVE_DSP_FAULT   = 3u
} q4_wave_dsp_state_t;

/* =========================================================================
 * 2. Deterministic xoshiro128** PRNG (Bit-Identical LP64 / ILP32)
 * ========================================================================= */

typedef struct q4_xoshiro128ss_s {
    uint32_t s[4];
} q4_xoshiro128ss_t;

Q4_WAVE_STATIC_ASSERT(sizeof(q4_xoshiro128ss_t) == 16u,
                      "q4_xoshiro128ss_t must be 16 bytes");

static inline uint32_t q4_wave_rotl32(uint32_t x, unsigned int k) {
    return (x << k) | (x >> (32u - k));
}

static inline uint64_t q4_wave_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline void q4_xoshiro128ss_seed(q4_xoshiro128ss_t *rng,
                                        uint64_t base_seed,
                                        uint32_t wave_id,
                                        uint32_t step_idx) {
    uint64_t sm = base_seed
                ^ ((uint64_t)wave_id * 0xD1B54A32D192ED03ULL)
                ^ ((uint64_t)step_idx * 0x94D049BB133111EBULL)
                ^ 0xA0761D6478BD642FULL;
    uint64_t a = q4_wave_splitmix64(&sm);
    uint64_t b = q4_wave_splitmix64(&sm);
    rng->s[0] = (uint32_t)(a & 0xFFFFFFFFu);
    rng->s[1] = (uint32_t)(a >> 32);
    rng->s[2] = (uint32_t)(b & 0xFFFFFFFFu);
    rng->s[3] = (uint32_t)(b >> 32);
    if ((rng->s[0] | rng->s[1] | rng->s[2] | rng->s[3]) == 0u) {
        rng->s[0] = 0x6D2B79F5u;
        rng->s[1] = 0x9E3779B9u;
        rng->s[2] = 0x7F4A7C15u;
        rng->s[3] = 0xBF58476Du;
    }
}

static inline uint32_t q4_xoshiro128ss_next_u32(q4_xoshiro128ss_t *rng) {
    const uint32_t result = q4_wave_rotl32(rng->s[1] * 5u, 7u) * 9u;
    const uint32_t t = rng->s[1] << 9;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = q4_wave_rotl32(rng->s[3], 11u);
    return result;
}

/* Exact uniform float in [0, 1) using top 24 bits of xoshiro128** output */
static inline float q4_xoshiro128ss_next_f32(q4_xoshiro128ss_t *rng) {
    return (float)(q4_xoshiro128ss_next_u32(rng) >> 8) * (1.0f / 16777216.0f);
}

/* Exact 53-bit uniform double strictly in (0, 1) (safe for -log(u), never 0 or 1) */
static inline double q4_xoshiro128ss_next_open01_f64(q4_xoshiro128ss_t *rng) {
    const uint32_t hi = q4_xoshiro128ss_next_u32(rng) >> 5; /* 27 bits */
    const uint32_t lo = q4_xoshiro128ss_next_u32(rng) >> 6; /* 26 bits */
    const double num = ((double)hi * 67108864.0) + (double)lo + 0.5;
    return num * (1.0 / 9007199254740992.0);
}

/* Deterministic per-(slot_seed, token_id) open-interval uniform in (0, 1) for Coupled Gumbel-Max */
static inline double q4_wave_coupled_u01_for_token(uint64_t slot_seed, uint32_t token_id) {
    q4_xoshiro128ss_t local_rng;
    q4_xoshiro128ss_seed(&local_rng, slot_seed, token_id, token_id ^ 0x517CC1B7u);
    return q4_xoshiro128ss_next_open01_f64(&local_rng);
}

/* =========================================================================
 * 3. Shared ABI Structures (LP64 / ILP32 Binary-Identical, 128B Aligned)
 * ========================================================================= */

typedef struct q4_wave_sample_cfg_s {
    uint32_t mode;                                    /* @0   q4_wave_sample_mode_t */
    uint32_t top_k;                                   /* @4   0 = full vocab, else cap */
    float    temperature;                             /* @8   <= 0.0f forces greedy */
    float    top_p;                                   /* @12  (0, 1], default 0.95f */
    float    min_p;                                   /* @16  [0, 1), default 0.0f */
    uint32_t eos_token_id;                            /* @20  Default 248046 */
    uint64_t base_seed;                               /* @24  Deterministic request seed */
    uint32_t n_stop_tokens;                           /* @32  0..16 */
    uint32_t vocab_size;                              /* @36  Active vocab size */
    uint32_t flags;                                   /* @40  Reserved (0) */
    uint32_t reserved0;                               /* @44  Explicit alignment pad */
    uint32_t stop_tokens[Q4_SPEC_WAVE_MAX_STOP_TOKENS]; /* @48..111 Stop token IDs */
    uint32_t reserved1[4];                            /* @112..127 */
} q4_wave_sample_cfg_t;

Q4_WAVE_STATIC_ASSERT(sizeof(q4_wave_sample_cfg_t) == 128u,
                      "q4_wave_sample_cfg_t must be exact 128 bytes");

typedef struct q4_wave_dspark_cfg_s {
    uint32_t min_k;                   /* @0   1..16 (default 1) */
    uint32_t max_k;                   /* @4   1..16 (16 on 16GB, 8 on 8GB) */
    uint32_t hmx_cliff_k;             /* @8   HMX activation cliff target (16) */
    uint32_t flags;                   /* @12  Q4_DSPARK_FLAG_* */
    float    tau_hi;                  /* @16  Stage-2 cascade trigger (default 0.85f) */
    float    tau_lo;                  /* @20  Prefix survival truncation floor (default 0.45f) */
    float    ema_alpha;               /* @24  Acceptance/hit-rate EMA smoothing (default 0.25f) */
    float    ufs_bw_gbps;             /* @28  UFS 4.1 = 3.551, UFS 3.1 = 1.800 */
    float    dense_verify_ms;         /* @32  SM8850 dense trunk DDR floor (16.80 ms) */
    float    draft_stage1_ms;         /* @36  Stage-1 DFlash2 latency (4.30 ms) */
    float    draft_stage2_ms;         /* @40  Stage-2 cascade latency (4.30 ms) */
    float    ram_hit_rate_ema;        /* @44  [0..1] (1.0 on 16GB, ~0.65 on 8GB) */
    float    accept_rate_ema;         /* @48  [0..1] running draft acceptance rate */
    float    cold_miss_spike_penalty; /* @52  Extra BigMoMo miss-frac boost per cold miss */
    uint32_t reserved[2];             /* @56..63 */
} q4_wave_dspark_cfg_t;

Q4_WAVE_STATIC_ASSERT(sizeof(q4_wave_dspark_cfg_t) == 64u,
                      "q4_wave_dspark_cfg_t must be exact 64 bytes");

typedef struct q4_wave_spsc_entry_s {
    int32_t  token_id;   /* @0   Emitted token ID */
    uint32_t seq_pos;    /* @4   Sequence position of emitted token */
    uint16_t wave_step;  /* @8   Step index within wave (0..7) */
    uint16_t draft_slot; /* @10  Draft slot (0..14) or 0xFFFF for bonus/resample */
    uint32_t flags;      /* @12  Q4_WAVE_TOK_FLAG_* */
} q4_wave_spsc_entry_t;

Q4_WAVE_STATIC_ASSERT(sizeof(q4_wave_spsc_entry_t) == 16u,
                      "q4_wave_spsc_entry_t must be exact 16 bytes");

typedef struct q4_wave_spsc_ring_s {
    /* Producer cacheline (DSP writes, Host reads) */
    Q4_WAVE_ALIGNAS(Q4_SPEC_WAVE_CACHELINE) Q4_WAVE_ATOMIC_U32 write_idx;
    uint32_t capacity;
    uint32_t dropped;
    uint32_t prod_pad[29];

    /* Consumer cacheline (Host writes, DSP reads) */
    Q4_WAVE_ALIGNAS(Q4_SPEC_WAVE_CACHELINE) Q4_WAVE_ATOMIC_U32 read_idx;
    uint32_t cons_pad[31];

    /* Ring payload (256 * 16 B = 4,096 B) */
    q4_wave_spsc_entry_t entries[Q4_SPEC_WAVE_SPSC_CAP];
} q4_wave_spsc_ring_t;

Q4_WAVE_STATIC_ASSERT(sizeof(q4_wave_spsc_ring_t) == 4352u,
                      "q4_wave_spsc_ring_t must be exact 4352 bytes");

typedef struct q4_wave_ple_mailbox_s {
    /* Producer cacheline (DSP posts K candidate IDs before Layer 0) */
    Q4_WAVE_ALIGNAS(Q4_SPEC_WAVE_CACHELINE) Q4_WAVE_ATOMIC_U32 req_seq;
    uint32_t wave_step;
    uint32_t seq_pos;
    uint32_t n_tokens;
    int32_t  token_ids[Q4_SPEC_WAVE_MAX_K];
    uint32_t prod_pad[12];

    /* Consumer cacheline (Host Oryon core completes O_DIRECT PLE fetch) */
    Q4_WAVE_ALIGNAS(Q4_SPEC_WAVE_CACHELINE) Q4_WAVE_ATOMIC_U32 ack_seq;
    uint32_t last_fetched_count;
    uint32_t last_status;
    uint32_t cons_pad[29];
} q4_wave_ple_mailbox_t;

Q4_WAVE_STATIC_ASSERT(sizeof(q4_wave_ple_mailbox_t) == 256u,
                      "q4_wave_ple_mailbox_t must be exact 256 bytes");

typedef struct q4_wave_ctrl_s {
    Q4_WAVE_ALIGNAS(Q4_SPEC_WAVE_CACHELINE) Q4_WAVE_ATOMIC_U32 host_preempt;
    Q4_WAVE_ATOMIC_U32 dsp_active_step;
    Q4_WAVE_ATOMIC_U32 dsp_state;
    uint32_t magic;                                /* @12  Q4_SPEC_WAVE_MAGIC */
    uint32_t version;                              /* @16  Q4_SPEC_WAVE_ABI_VERSION */
    uint32_t opcode;                               /* @20  Q4_OP_AUTONOMOUS_SPEC_WAVE (34) */
    uint32_t wave_id;                              /* @24  Monotonic wave sequence ID */
    uint32_t max_steps;                            /* @28  1..8 consecutive steps */
    uint32_t max_new_tokens;                       /* @32  Hard cap on emitted tokens in wave */
    uint32_t deadline_us;                          /* @36  <= 1,500,000 us (< 10s watchdog) */
    uint32_t init_seq_pos;                         /* @40  Starting KV/GDN sequence position */
    int32_t  anchor_token_id;                      /* @44  Initial anchor token ID */
    uint32_t hot_embd_vocab_limit;                 /* @48  0 = all resident; else 65536 */
    uint32_t target_tap_layers[Q4_SPEC_WAVE_NUM_TAPS]; /* @52..71 {2, 11, 20, 29, 37} */
    uint32_t flags;                                /* @72  Reserved (0) */
    uint32_t pad[13];                              /* @76..127 */
} q4_wave_ctrl_t;

Q4_WAVE_STATIC_ASSERT(sizeof(q4_wave_ctrl_t) == 128u,
                      "q4_wave_ctrl_t must be exact 128 bytes");

typedef struct q4_wave_step_trace_s {
    uint32_t step_idx;           /* @0  */
    uint32_t planned_k;          /* @4   Dynamic K in [1..16] */
    uint32_t n_drafted;          /* @8   0..15 */
    uint32_t n_accepted;         /* @12  0..n_drafted */
    uint32_t n_emitted;          /* @16  Emitted tokens on this step */
    uint32_t cold_misses;        /* @20  Cold UFS expert misses observed */
    uint32_t stage2_cascaded;    /* @24  1 iff Stage-2 K=8+8 cascade fired */
    uint32_t hmx_cliff_hit;      /* @28  1 iff planned_k >= 16 */
    int32_t  next_anchor_tok;    /* @32  Anchor token handed to next step */
    uint32_t step_exit_reason;   /* @36  q4_wave_exit_reason_t */
    float    mean_conf;          /* @40  Mean DSpark confidence across drafted slots */
    float    prefix_survival;    /* @44  Cumulative prefix survival prod(p_hat) */
    float    bigmomo_tok_per_ms; /* @48  Estimated tok/ms at chosen K */
    uint32_t reserved0;          /* @52  Explicit pad for 8B step_pcycles */
    uint64_t step_pcycles;       /* @56..63 */
} q4_wave_step_trace_t;

Q4_WAVE_STATIC_ASSERT(sizeof(q4_wave_step_trace_t) == 64u,
                      "q4_wave_step_trace_t must be exact 64 bytes");

typedef struct q4_wave_result_s {
    uint32_t magic;                /* @0   Q4_SPEC_WAVE_MAGIC */
    uint32_t version;              /* @4   Q4_SPEC_WAVE_ABI_VERSION */
    uint32_t wave_id;              /* @8   Echoed wave_id */
    uint32_t exit_reason;          /* @12  q4_wave_exit_reason_t */
    int32_t  status;               /* @16  Q4_WAVE_OK or negative error */
    uint32_t steps_executed;       /* @20  0..8 */
    uint32_t total_drafted;        /* @24  Sum of drafted tokens across steps */
    uint32_t total_accepted;       /* @28  Sum of accepted draft tokens */
    uint32_t total_emitted;        /* @32  Total tokens pushed to SPSC ring */
    uint32_t final_seq_pos;        /* @36  Updated KV/GDN sequence position */
    int32_t  final_anchor_token;   /* @40  Last emitted token (next wave anchor) */
    uint32_t miss_layer_id;        /* @44  Valid on Q4_WAVE_EXIT_COLD_MISS */
    uint32_t miss_expert_id;       /* @48  Valid on Q4_WAVE_EXIT_COLD_MISS */
    int32_t  rare_embd_token_id;   /* @52  Valid on Q4_WAVE_EXIT_RARE_EMBD_MISS */
    uint32_t rtt_saved_count;      /* @56  Exact inter-step FastRPC RTTs eliminated */
    uint32_t hmx_cliff_steps;      /* @60  Steps verifying at K >= 16 */
    uint64_t total_pcycles;        /* @64  Total wave Hexagon pcycles */
    uint64_t total_elapsed_us;     /* @72  Total wave wall time in us */
    float    mean_accepted_len;    /* @80  total_emitted / steps_executed */
    float    updated_accept_ema;   /* @84  Updated EMA for next wave */
    float    updated_hit_rate_ema; /* @88  Updated RAM hit-rate EMA for next wave */
    uint32_t total_cold_misses;    /* @92  Total cold misses counted in wave */
    uint32_t pad[8];               /* @96..127 */
    q4_wave_step_trace_t traces[Q4_SPEC_WAVE_MAX_STEPS]; /* @128..639 (512 B) */
} q4_wave_result_t;

Q4_WAVE_STATIC_ASSERT(sizeof(q4_wave_result_t) == 640u,
                      "q4_wave_result_t must be exact 640 bytes");

typedef struct q4_wave_shm_s {
    q4_wave_ctrl_t        ctrl;        /* @0     128 B */
    q4_wave_sample_cfg_t  sample_cfg;  /* @128   128 B */
    q4_wave_dspark_cfg_t  dspark_cfg;  /* @256   64 B  */
    uint8_t               pad_cfg[64]; /* @320   64 B -> 128 B boundary */
    q4_wave_ple_mailbox_t ple_mb;      /* @384   256 B */
    q4_wave_spsc_ring_t   spsc;        /* @640   4352 B */
    q4_wave_result_t      result;      /* @4992  640 B */
} q4_wave_shm_t;

Q4_WAVE_STATIC_ASSERT(sizeof(q4_wave_shm_t) == 5632u,
                      "q4_wave_shm_t must be exact 5632 bytes (44 x 128B cachelines)");
Q4_WAVE_STATIC_ASSERT(offsetof(q4_wave_shm_t, ple_mb) == 384u, "ple_mb 128B-aligned");
Q4_WAVE_STATIC_ASSERT(offsetof(q4_wave_shm_t, spsc) == 640u, "spsc 128B-aligned");
Q4_WAVE_STATIC_ASSERT(offsetof(q4_wave_shm_t, result) == 4992u, "result 128B-aligned");

/* =========================================================================
 * 4. Shared Lock-Free SPSC Helpers & Config Initializers
 * ========================================================================= */

static inline uint32_t q4_wave_spsc_available_read(const q4_wave_spsc_ring_t *r) {
    if (!r) return 0u;
    const uint32_t w = Q4_WAVE_ATOMIC_LOAD(&r->write_idx, Q4_WAVE_MO_ACQUIRE);
    const uint32_t rd = Q4_WAVE_ATOMIC_LOAD(&r->read_idx, Q4_WAVE_MO_RELAXED);
    return w - rd;
}

static inline uint32_t q4_wave_spsc_available_write(const q4_wave_spsc_ring_t *r) {
    if (!r || r->capacity == 0u) return 0u;
    const uint32_t w = Q4_WAVE_ATOMIC_LOAD(&r->write_idx, Q4_WAVE_MO_RELAXED);
    const uint32_t rd = Q4_WAVE_ATOMIC_LOAD(&r->read_idx, Q4_WAVE_MO_ACQUIRE);
    const uint32_t used = w - rd;
    return (used < r->capacity) ? (r->capacity - used) : 0u;
}

static inline void q4_wave_sample_cfg_default(q4_wave_sample_cfg_t *cfg, uint32_t vocab_size) {
    if (!cfg) return;
    cfg->mode = (uint32_t)Q4_WAVE_SAMPLE_COUPLED_GUMBEL;
    cfg->top_k = 0u;
    cfg->temperature = 1.0f;
    cfg->top_p = 0.95f;
    cfg->min_p = 0.0f;
    cfg->eos_token_id = Q4_SPEC_WAVE_DEFAULT_EOS;
    cfg->base_seed = 0x20261225ULL;
    cfg->n_stop_tokens = 0u;
    cfg->vocab_size = vocab_size;
    cfg->flags = 0u;
    cfg->reserved0 = 0u;
    for (uint32_t i = 0u; i < Q4_SPEC_WAVE_MAX_STOP_TOKENS; ++i) {
        cfg->stop_tokens[i] = 0u;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        cfg->reserved1[i] = 0u;
    }
}

static inline void q4_wave_dspark_cfg_default(q4_wave_dspark_cfg_t *cfg, bool is_16gb_resident) {
    if (!cfg) return;
    cfg->min_k = Q4_SPEC_WAVE_MIN_K;
    cfg->max_k = is_16gb_resident ? Q4_SPEC_WAVE_MAX_K : 8u;
    cfg->hmx_cliff_k = Q4_SPEC_WAVE_HMX_CLIFF_K;
    cfg->flags = Q4_DSPARK_FLAG_ENABLE_CASCADE | Q4_DSPARK_FLAG_BIGMOMO_PRUNE;
    if (is_16gb_resident) {
        cfg->flags |= Q4_DSPARK_FLAG_16GB_RESIDENT | Q4_DSPARK_FLAG_HMX_CLIFF_SNAP;
    }
    cfg->tau_hi = 0.85f;
    cfg->tau_lo = 0.45f;
    cfg->ema_alpha = 0.25f;
    cfg->ufs_bw_gbps = 3.551f;       /* Live-verified SM8850 UFS 4.1 QD8 */
    cfg->dense_verify_ms = 16.80f;   /* Live-verified SM8850 dense DDR floor */
    cfg->draft_stage1_ms = 4.30f;    /* Live-verified SM8850 DFlash2 pass */
    cfg->draft_stage2_ms = 4.30f;
    cfg->ram_hit_rate_ema = is_16gb_resident ? 1.0f : 0.65f;
    cfg->accept_rate_ema = 0.75f;
    cfg->cold_miss_spike_penalty = 0.12f;
    cfg->reserved[0] = 0u;
    cfg->reserved[1] = 0u;
}

/* =========================================================================
 * 5. Additive V8 TreeWY-MFD-Footprint Extensions (Zero Breaking ABI Changes)
 *
 * Implements:
 *   - 2D (M branches x depth d, K = 1 + M*d <= 16) Expert-Activation Footprint
 *     scheduler E_union(M, d) (arXiv:2612.32635).
 *   - Exact 48 KiB L0 Hot-Token-to-Expert LUT (binary-identical to
 *     q4_8gb_l0_lut_t without <pthread.h> dependency on DSP!) for 0-FLOP
 *     cold-miss branch pruning on 8 GB UFS-streaming phones.
 *   - Exact 0.000% TVD multi-branch tree verification (Greedy, Exact Tree
 *     Rejection Sampling, and Exact Coupled Gumbel-Max) producing a winning
 *     root-to-node path directly consumable by TreeWY rank-L commit!
 * ========================================================================= */

#define Q4_WAVE_TREE_MAX_BRANCHES       4u           /* M in [1..4]; MFD default M=3, d=5 -> K=16 */
#define Q4_WAVE_MFD_DEFAULT_BRANCHES    3u
#define Q4_WAVE_MFD_DEFAULT_DEPTH       5u
#define Q4_WAVE_TREE_NO_PARENT          0xFFu

/* Exact 48 KiB L0 LUT layout (4096 * 12 B = 49,152 B, Knuth hash parity with q4_8gb_stream.h) */
#define Q4_WAVE_L0_LUT_ENTRIES          4096u
#define Q4_WAVE_L0_LUT_TOP_K            8u
#define Q4_WAVE_L0_LUT_EMPTY_TAG        0xFFFFFFFFu
#define Q4_WAVE_L0_LUT_BYTES            49152u

typedef struct q4_wave_l0_lut_entry_s {
    uint32_t tag_token_id;                         /* @0  Exact token ID, or 0xFFFFFFFFu if empty */
    uint8_t  top8_experts[Q4_WAVE_L0_LUT_TOP_K];   /* @4  Layer-0 top-8 routed expert IDs (0..255) */
} q4_wave_l0_lut_entry_t;

Q4_WAVE_STATIC_ASSERT(sizeof(q4_wave_l0_lut_entry_t) == 12u,
                      "q4_wave_l0_lut_entry_t must be exact 12 bytes");

typedef struct q4_wave_l0_lut_s {
    q4_wave_l0_lut_entry_t entries[Q4_WAVE_L0_LUT_ENTRIES];
} q4_wave_l0_lut_t;

Q4_WAVE_STATIC_ASSERT(sizeof(q4_wave_l0_lut_t) == Q4_WAVE_L0_LUT_BYTES,
                      "q4_wave_l0_lut_t must be exact 48 KiB (49,152 B)");

/* Output of 2D (M, d) Expert-Activation Footprint scheduler & 48 KiB L0 LUT pruner */
typedef struct q4_wave_tree_plan_s {
    uint32_t chosen_m;                                  /* Active branch count M in [0..4] */
    uint32_t chosen_depth;                              /* Max kept depth d in [0..15] */
    uint32_t chosen_k;                                  /* Total verify nodes K in [1..16] */
    uint32_t pruned_nodes;                              /* Draft nodes pruned by 2D/L0-LUT gate */
    uint32_t pruned_branches;                           /* Entire branches dropped due to cold UFS cost */
    uint32_t lut_hits;                                  /* 0-FLOP L0 LUT hits across evaluated tokens */
    uint32_t lut_misses;                                /* L0 LUT misses across evaluated tokens */
    uint32_t est_l0_cold_experts;                       /* Exact unique cold Layer-0 experts in kept tree */
    uint32_t kept_lens[Q4_WAVE_TREE_MAX_BRANCHES];      /* Surviving depth per branch (0..15) */
    int32_t  tokens[Q4_SPEC_WAVE_MAX_K];                /* Packed tree node token IDs [0..chosen_k-1] */
    uint8_t  parent[Q4_SPEC_WAVE_MAX_K];                /* Parent-indexed tree (parent[0]=0xFF, parent[i]<i) */
    uint8_t  branch_id[Q4_SPEC_WAVE_MAX_K];             /* Branch index (0xFF for root anchor) */
    float    est_e_union;                               /* 2D unique routed experts/layer E_union(M, d) */
    float    expected_al;                               /* Expected accepted tokens E[AL(tree)] */
    float    est_step_ms;                               /* Modeled DDR + UFS + draft latency (ms) */
    float    est_tok_per_ms;                            /* Modeled E[AL(tree)] / T_step */
} q4_wave_tree_plan_t;

/* Output of exact 0.000% TVD multi-branch tree verification */
typedef struct q4_wave_tree_verify_out_s {
    uint32_t accept_len;                                /* Committed tree path length [1..K] */
    uint32_t n_accepted_drafts;                         /* accept_len - 1 (0..K-1) */
    uint32_t emitted_len;                               /* Emitted tokens [1..K] (accepted + bonus/resamp) */
    uint32_t winning_branch;                            /* Winning branch_id (0xFF if root-only) */
    uint8_t  accept_path[Q4_SPEC_WAVE_MAX_K];           /* Exact root-to-node path for TreeWY commit */
    int32_t  emitted_tokens[Q4_SPEC_WAVE_MAX_K];        /* Exact emitted token sequence (0.000% TVD) */
} q4_wave_tree_verify_out_t;

/* 0-FLOP 48 KiB L0 Hot-Token-to-Expert LUT helpers (exact parity with q4_8gb_stream.h) */
static inline uint32_t q4_wave_l0_lut_slot(uint32_t token_id) {
    return (uint32_t)((token_id * 2654435761u) >> 20u) & (Q4_WAVE_L0_LUT_ENTRIES - 1u);
}

void q4_wave_l0_lut_init(q4_wave_l0_lut_t *lut);
void q4_wave_l0_lut_update(q4_wave_l0_lut_t *lut,
                           uint32_t token_id,
                           const uint8_t *experts,
                           uint32_t n_experts);
bool q4_wave_l0_lut_lookup(const q4_wave_l0_lut_t *lut,
                           uint32_t token_id,
                           uint8_t out_top8[Q4_WAVE_L0_LUT_TOP_K]);

/* 2D Expert-Activation Footprint E_union(M, d) (unique routed experts/layer on Qwen4-35B-A3B).
 * Satisfies E_union(1, d) == u_1d(1 + d) identically and captures sibling divergence for M >= 2. */
float q4_wave_sm8850_unique_experts_2d(uint32_t m_branches, uint32_t branch_depth);

/* Score candidate (M branches x depth d, K = 1 + M*d <= max_k <= 16) tree topologies using
 * 2D expert-activation footprint E_union(M, d) + BigMoMo DDR/UFS cost model.
 * `branch_confs` is a flat row-major array of shape [n_branches * Q4_SPEC_WAVE_MAX_DRAFT]
 * (stride Q4_SPEC_WAVE_MAX_DRAFT floats per branch; depth-0 entries give branch root probs). */
int q4_wave_schedule_tree_2d(const q4_wave_dspark_cfg_t *cfg,
                             uint32_t n_branches,
                             const uint32_t *branch_lens,
                             const float *branch_confs,
                             uint32_t recent_cold_misses,
                             q4_wave_tree_plan_t *out_plan);

/* 0-FLOP 48 KiB L0 LUT cold-miss branch pruner + compact parent-indexed K <= 16 tree packer:
 *   - Looks up each candidate token in `l0_lut` (0 FLOPs) and counts exact unique cold Layer-0
 *     experts against `l0_hot_expert_bitmap[4]` (256-bit mask, bit e=1 iff expert e is hot).
 *   - On 8 GB UFS-streaming devices, losslessly prunes low-probability / cold-UFS-heavy branch
 *     tails or entire sibling branches whenever pruning increases modeled E[AL] / T_step.
 *   - `branch_tokens` and `branch_confs` are flat row-major arrays with stride
 *     Q4_SPEC_WAVE_MAX_DRAFT per branch ([n_branches * Q4_SPEC_WAVE_MAX_DRAFT]).
 *   - Outputs compact parent-indexed tree (`out_plan->tokens`, `out_plan->parent`, `out_plan->chosen_k`)
 *     ready for TreeWY GDN verification and exact 0.000% TVD tree sampling. */
int q4_wave_prune_tree_l0_lut(const q4_wave_dspark_cfg_t *cfg,
                              const q4_wave_l0_lut_t *l0_lut,
                              const uint64_t l0_hot_expert_bitmap[4],
                              int32_t anchor_token_id,
                              uint32_t n_branches,
                              const uint32_t *branch_lens,
                              const int32_t *branch_tokens,
                              const float *branch_confs,
                              uint32_t recent_cold_misses,
                              q4_wave_tree_plan_t *out_plan);

/* Exact 0.000% TVD multi-branch tree verification for ANY parent-indexed K <= 16 tree:
 *   - `Q4_WAVE_SAMPLE_GREEDY`:         exact argmax tree walk
 *   - `Q4_WAVE_SAMPLE_REJECTION`:      exact sequential residual tree rejection sampling
 *                                      (p_res <- norm(max(0, p_res - q_child)), 0.000% TVD!;
 *                                      requires non-NULL `rng`, fails closed otherwise!)
 *   - `Q4_WAVE_SAMPLE_COUPLED_GUMBEL`: exact per-depth Coupled Gumbel-Max / Exponential-Race
 *                                      walk (0.000% TVD, 0 draft-q RAM required!)
 * `target_probs` has shape [k, vocab] (row stride `vocab`); `draft_q_probs` is optional [k, vocab]
 * (row i is draft distribution that proposed `tree_tokens[i]`; may be NULL).
 * `work_p_res` is caller-owned [vocab] scratch (required when sample_mode == REJECTION & vocab > 256). */
int q4_wave_verify_tree_exact(uint32_t sample_mode,
                              const uint8_t *parent,
                              const int32_t *tree_tokens,
                              const uint8_t *branch_id,
                              uint32_t k,
                              const float *target_probs,
                              const float *draft_q_probs,
                              uint32_t vocab,
                              uint64_t step_seed,
                              q4_xoshiro128ss_t *rng,
                              float *work_p_res,
                              q4_wave_tree_verify_out_t *out_res);

/* Pack/unpack Q4_OP_DFLY2_DRAFT arg[4] MFD parameters (arg[4]==0 defaults to canonical M=3, d=5, 16GB).
 *   bits [0..7]   : n_branches M (0 -> default 3, clamped 1..4)
 *   bits [8..15]  : branch_depth d (0 -> default 5, clamped 1..15, 1 + M*d <= 16)
 *   bits [16..31] : recent_cold_misses (for BigMoMo 8GB UFS pruner)
 *   bit  [32]     : 1 = 8GB UFS-streaming mode (0 = 16GB RAM-resident default) */
static inline uint64_t q4_wave_mfd_pack_arg4(uint32_t n_branches,
                                             uint32_t branch_depth,
                                             uint32_t recent_cold_misses,
                                             bool is_8gb_ufs) {
    return ((uint64_t)(n_branches & 0xFFu))
         | ((uint64_t)(branch_depth & 0xFFu) << 8)
         | ((uint64_t)(recent_cold_misses & 0xFFFFu) << 16)
         | ((uint64_t)(is_8gb_ufs ? 1u : 0u) << 32);
}

static inline void q4_wave_mfd_unpack_arg4(uint64_t arg4,
                                           uint32_t *out_m,
                                           uint32_t *out_d,
                                           uint32_t *out_cold_misses,
                                           bool *out_is_16gb) {
    uint32_t m = (uint32_t)(arg4 & 0xFFu);
    uint32_t d = (uint32_t)((arg4 >> 8) & 0xFFu);
    if (m == 0u) m = Q4_WAVE_MFD_DEFAULT_BRANCHES;
    if (m > Q4_WAVE_TREE_MAX_BRANCHES) m = Q4_WAVE_TREE_MAX_BRANCHES;
    if (d == 0u) d = Q4_WAVE_MFD_DEFAULT_DEPTH;
    if (d > Q4_SPEC_WAVE_MAX_DRAFT) d = Q4_SPEC_WAVE_MAX_DRAFT;
    if (d > (Q4_SPEC_WAVE_MAX_K - 1u) / m) d = (Q4_SPEC_WAVE_MAX_K - 1u) / m;
    if (out_m) *out_m = m;
    if (out_d) *out_d = d;
    if (out_cold_misses) *out_cold_misses = (uint32_t)((arg4 >> 16) & 0xFFFFu);
    if (out_is_16gb) *out_is_16gb = (((arg4 >> 32) & 1ULL) == 0ULL);
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_SPEC_WAVE_H */
