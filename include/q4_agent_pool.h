/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * q4_agent_pool.h — Parallel Multi-Agent Phase 3 Shared-Memory ABI (v1.0)
 *
 * Strictly valid ISO C11 (zero external dependencies beyond <stdint.h> and
 * <stddef.h>). Binary-identical across LP64 ARM64/x86_64 host toolchains
 * (aarch64-linux-android35-clang, host clang/gcc) and ILP32 Hexagon cDSP
 * toolchains (hexagon-clang -mv81 / -mv79 -mhvx -mhvx-length=128B -mhmx).
 *
 * Designed as an additive companion to include/q4_ipc.h and include/q4_format.h
 * (zero changes to existing v1/v2 ring or container ABI layouts):
 *   1. q4_agent_slot_desc_t  (256 B): 4-8 hot resident Q4State slots
 *      (71.55-96.86 MiB/slot in K8V4_G64 for ctx=1K..4K) enabling < 0.1 ms
 *      zero-copy pointer-swap context switching across concurrent agents.
 *   2. q4_preempt_ctrl_t     ( 64 B): Cache-line-aligned atomic control block
 *      for <= 20 ms P0 (User/Voice) layer-boundary preemption inside Qwen4.
 *   3. q4_microbatch_req_t   (256 B): Continuous micro-batch descriptor
 *      (B=1..4) sharing one Hexagon weight pass across B=2 x K=4 (K_tot=8)
 *      or B=4 x K=1 concurrent agent slots.
 *   4. q4_astra_tree_desc_t  (256 B): VTCM-resident (<= 4 MiB) Astra-Tree +
 *      1-Cut@L16/L20 speculative verification descriptor (max_nodes <= 16).
 */

#ifndef Q4_AGENT_POOL_H
#define Q4_AGENT_POOL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#define Q4_AGENT_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#define Q4_AGENT_ALIGNAS(n)               alignas(n)
#define Q4_AGENT_ALIGNOF(t)               alignof(t)
#else
#define Q4_AGENT_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#define Q4_AGENT_ALIGNAS(n)               _Alignas(n)
#define Q4_AGENT_ALIGNOF(t)               _Alignof(t)
#endif

#if defined(__GNUC__) || defined(__clang__)
#define Q4_AGENT_MAYBE_UNUSED             __attribute__((unused))
#else
#define Q4_AGENT_MAYBE_UNUSED
#endif

/* =========================================================================
 * ABI Identity, Capacities & Architecture Constants
 * ========================================================================= */

#define Q4_AGENT_POOL_MAGIC            0x50413451u /* "Q4AP" little-endian */
#define Q4_ASTRA_TREE_MAGIC            0x54534134u /* "4AST" little-endian */
#define Q4_AGENT_POOL_ABI_VERSION      0x00010000u /* v1.0 */

#define Q4_AGENT_MAX_SLOTS             8u          /* Max hot resident Q4State slots */
#define Q4_AGENT_MAX_MICROBATCH        4u          /* Max concurrent slots per micro-batch (B=1..4) */
#define Q4_AGENT_DEFAULT_BATCH_KTOT    8u          /* Target shared weight-pass budget (B=2xK=4 or B=1xK=8) */
#define Q4_AGENT_MAX_PREFILL_KTOT      128u        /* Max tokens for single-slot chunked prefill */
#define Q4_ASTRA_MAX_NODES             16u         /* Hard upper bound on Astra-Tree nodes */
#define Q4_ASTRA_MAX_VTCM_BYTES        (4u * 1024u * 1024u) /* 4 MiB hard VTCM ceiling */

#define Q4_AGENT_SLOT_NONE             0xFFFFFFFFu
#define Q4_AGENT_LAYER_NONE            0xFFFFFFFFu
#define Q4_AGENT_TRUNK_LAYERS          40u         /* Qwen4-35B-A3B: 30 GDN + 10 QSA */
#define Q4_AGENT_GDN_LAYERS            30u
#define Q4_AGENT_QSA_LAYERS            10u

/* Exact per-slot fixed recurrent/conv state byte sizes (Qwen4-35B-A3B) */
#define Q4_AGENT_GDN_S_F32_BYTES       62914560u   /* 30 * 32 * 128 * 128 * 4 B = 60.000 MiB */
#define Q4_AGENT_GDN_S_F16_BYTES       31457280u   /* 30 * 32 * 128 * 128 * 2 B = 30.000 MiB */
#define Q4_AGENT_GDN_CONV_BYTES        2949120u    /* 30 * 3 * 8192 * 4 B       =  2.8125 MiB */
#define Q4_AGENT_PLE_CONV_BYTES        294912u     /*  9 * 8192 * 4 B           =  0.28125 MiB */
#define Q4_AGENT_QSA_PEND_BYTES        20480u      /* 10 * 4 * 128 * 4 B        =  0.0195 MiB */
#define Q4_AGENT_DF2_RING_BYTES        10575936u   /* [5,2,2064,2,128]*2 + 2064*4 = 10.086 MiB */

/* Per-token KV + R=4 compressed indexer key strides across all 10 trunk QSA layers */
#define Q4_AGENT_KV_K8V4_BPT_10L       8640u       /* 10 * (800 B K8V4_G64 + 64 B FP16 k_idx) */
#define Q4_AGENT_KV_INT8_BPT_10L       11200u      /* 10 * (1056 B INT8_SYM + 64 B FP16 k_idx) */
#define Q4_AGENT_KV_FP16_BPT_10L       21120u      /* 10 * (2048 B FP16     + 64 B FP16 k_idx) */

/* Reserved Phase 3 IPC opcode block (disjoint from q4_ipc.h opcodes 0..33 & 255) */
#define Q4_OP_AGENT_SLOT_BIND          40u /* Zero-copy < 0.1 ms active slot pointer swap */
#define Q4_OP_AGENT_MICROBATCH         41u /* Execute q4_microbatch_req_t (B=1..4) */
#define Q4_OP_AGENT_RESUME_LAYER       42u /* Resume PREEMPTED slot at preempted_at_layer + 1 */
#define Q4_OP_AGENT_ASTRA_VERIFY       43u /* Execute VTCM-resident Astra-Tree + 1-Cut@L16/L20 */

/* Cooperative preemption status code (disjoint from q4_ipc.h 0..-13; matches dsp_img -14) */
#define Q4_AGENT_STATUS_PREEMPTED      (-14)

/* =========================================================================
 * Enumerations (fixed-width uint32_t wire storage in all ABI structs)
 * ========================================================================= */

typedef enum q4_agent_priority_e {
    Q4_PRIO_P0_USER_VOICE      = 0u, /* Foreground user chat / voice barge-in (<= 20 ms preempt) */
    Q4_PRIO_P1_INTERACTIVE_CUA = 1u, /* Interactive WebView CUA / active tool execution */
    Q4_PRIO_P2_BACKGROUND      = 2u  /* Background research, OCR indexing, MCP triage */
} q4_agent_priority_t;

typedef enum q4_agent_slot_state_e {
    Q4_AGENT_SLOT_EMPTY        = 0u, /* Unallocated / free slot */
    Q4_AGENT_SLOT_HOT_RESIDENT = 1u, /* RPCMEM/DMA-BUF resident, ready for < 0.1 ms swap */
    Q4_AGENT_SLOT_ACTIVE       = 2u, /* Currently executing on Hexagon cDSP */
    Q4_AGENT_SLOT_PREEMPTED    = 3u, /* Yielded at layer boundary for P0; mid-layer residual valid */
    Q4_AGENT_SLOT_SPILLED_Q4PC = 4u, /* Evicted to .q4pc / .q4state v2 on UFS; lineage retained */
    Q4_AGENT_SLOT_CANCELLED    = 5u  /* Kill-switched; draining before clean reclaim */
} q4_agent_slot_state_t;

typedef enum q4_agent_spec_mode_e {
    Q4_AGENT_SPEC_OFF          = 0u, /* Standard K=1 decode / prefill */
    Q4_AGENT_SPEC_MTP          = 1u, /* blk.40 MTP speculation */
    Q4_AGENT_SPEC_DFLASH2      = 2u, /* DFlash2 parallel block verification */
    Q4_AGENT_SPEC_AUTO         = 3u, /* Runtime adaptive spec selector */
    Q4_AGENT_SPEC_NGRAM        = 4u, /* Lossless prompt/output suffix n-gram self-spec */
    Q4_AGENT_SPEC_ASTRA_TREE   = 5u  /* VTCM-resident Astra-Tree + 1-Cut@L16/L20 */
} q4_agent_spec_mode_t;

typedef enum q4_preempt_reason_e {
    Q4_PREEMPT_NONE            = 0u,
    Q4_PREEMPT_P0_USER_VOICE   = 1u, /* Foreground P0 arrival */
    Q4_PREEMPT_CANCEL_SLOT     = 2u, /* Single-agent kill switch */
    Q4_PREEMPT_CANCEL_ALL_BG   = 3u, /* Stop-All background kill switch */
    Q4_PREEMPT_THERMAL_PAUSE   = 4u  /* Severe thermal headroom / screen-off pause */
} q4_preempt_reason_t;

/* Slot capability / layout flags (q4_agent_slot_desc_t.flags) */
#define Q4_AGENT_SLOT_FLAG_GDN_F16        (1u << 0) /* 1=FP16 GDN S (30 MiB), 0=exact FP32 (60 MiB) */
#define Q4_AGENT_SLOT_FLAG_HAS_DF2_RING   (1u << 1) /* Per-slot 10.09 MiB DFlash2 ring present */
#define Q4_AGENT_SLOT_FLAG_HAS_MTP_KV     (1u << 2) /* Per-slot MTP blk.40 KV present */
#define Q4_AGENT_SLOT_FLAG_EXT_VA40       (1u << 3) /* Slot buffers mapped in 40-bit extended DSP VA */
#define Q4_AGENT_SLOT_FLAG_PINNED_L0      (1u << 4) /* Pinned against LRU spill (e.g. P0 / sticky L0) */
#define Q4_AGENT_SLOT_FLAG_DIRTY_Q4PC     (1u << 5) /* Mutated since last .q4pc / .q4state checkpoint */

/* Micro-batch entry flags (q4_microbatch_entry_t.entry_flags) */
#define Q4_MB_ENTRY_FLAG_EMIT_LOGITS      (1u << 0) /* Run lm_head and write logits_out_va */
#define Q4_MB_ENTRY_FLAG_NON_MUTATING     (1u << 1) /* Speculative verify; commit deferred */
#define Q4_MB_ENTRY_FLAG_USE_TREE_MASK    (1u << 2) /* Apply q4_astra_tree_desc_t causal mask */
#define Q4_MB_ENTRY_FLAG_RESUME_MID_LAYER (1u << 3) /* Load residual stream from slot->r_mid_vaddr */

/* Micro-batch request flags (q4_microbatch_req_t.req_flags) */
#define Q4_MB_REQ_FLAG_ALLOW_PREEMPT      (1u << 0) /* Poll q4_preempt_ctrl_t after every layer */
#define Q4_MB_REQ_FLAG_SHARED_L0_PREFIX   (1u << 1) /* Active entries share l0_system_sha256 */
#define Q4_MB_REQ_FLAG_HAS_ASTRA_TREE     (1u << 2) /* astra_tree_va is valid for this batch */
#define Q4_MB_REQ_FLAG_RUN_LM_HEAD        (1u << 3) /* Execute lm_head for entries requesting logits */

/* Astra-Tree flags (q4_astra_tree_desc_t.flags) */
#define Q4_ASTRA_FLAG_ENABLE_EARLY_CUT    (1u << 0) /* Prune low-confidence branches at cut_layer */
#define Q4_ASTRA_FLAG_VTCM_RESIDENT       (1u << 1) /* Enforce VTCM-only scratch <= vtcm_budget_bytes */
#define Q4_ASTRA_FLAG_GREEDY_EXACT        (1u << 2) /* Lossless greedy target argmax acceptance */
#define Q4_ASTRA_FLAG_USE_DFLASH2_PRIOR   (1u << 3) /* draft_prob_f16 populated by DFlash2 selector */

/* =========================================================================
 * 1. Per-Agent Resident Q4State Slot Descriptor (256 bytes, 64B-aligned)
 *
 * Holds all 64-bit DSP virtual addresses and metadata needed to switch
 * between hot resident Q4State slots in < 0.1 ms via pointer rebinding
 * (zero tensor copies, zero weight reloads).
 * ========================================================================= */

typedef struct q4_agent_slot_desc_s {
    Q4_AGENT_ALIGNAS(64) uint32_t slot_id; /* @0  Slot index 0..(Q4_AGENT_MAX_SLOTS - 1) */
    uint32_t priority;                /* @4    q4_agent_priority_t (P0=0, P1=1, P2=2) */
    uint32_t state;                   /* @8    q4_agent_slot_state_t */
    uint32_t flags;                   /* @12   Q4_AGENT_SLOT_FLAG_* */

    uint64_t agent_id;                /* @16   Stable host / Android NOCA SQLite task ID */
    uint64_t gdn_s_vaddr;             /* @24   DSP VA: 30-layer GDN recurrent S (60 MiB FP32) */
    uint64_t qsa_kv_vaddr;            /* @32   DSP VA: 10-layer QSA INT8/K8V4 KV buffer */
    uint64_t qsa_kv_scale_vaddr;      /* @40   DSP VA: QSA KV scales + R=4 k_idx + pending */
    uint64_t conv_hist_vaddr;         /* @48   DSP VA: 30L GDN conv1d + L1 PLE conv1d */
    uint64_t df_kv_ring_vaddr;        /* @56   DSP VA: Optional per-slot DFlash2 KV ring + tags */
    uint64_t r_mid_vaddr;             /* @64   DSP VA: Mid-layer 4-stream HC residual on preempt */
    uint64_t grammar_fsm_handle;      /* @72   Opaque host q4_grammar_fsm_t* / FSM handle ID */
    uint64_t last_active_us;          /* @80   Monotonic microseconds (LRU spill & aging) */
    uint64_t slot_total_bytes;        /* @88   Total resident bytes owned by this slot */

    uint32_t gdn_s_bytes;             /* @96   Byte length of gdn_s_vaddr buffer */
    uint32_t qsa_kv_bytes;            /* @100  Byte length of qsa_kv_vaddr + scales */
    uint32_t conv_hist_bytes;         /* @104  Byte length of conv_hist_vaddr buffer */
    uint32_t kv_format;               /* @108  Q4_KV_FMT_* (3=K8V4_G64, 1=INT8_SYM, 0=FP16) */
    uint32_t max_ctx_len;             /* @112  Allocated KV token capacity (e.g. 1024..4096) */
    uint32_t token_pos;               /* @116  Current committed trunk sequence position */
    uint32_t mtp_seq_len;             /* @120  Committed MTP blk.40 sequence position */
    uint32_t df_ctx_len;              /* @124  Committed DFlash2 context length */
    uint32_t df_epoch;                /* @128  DFlash2 ring validity tag epoch */
    uint32_t preempted_at_layer;      /* @132  Last completed layer (0..39), else LAYER_NONE */
    uint32_t pending_k_tokens;        /* @136  In-flight K count paused at preemption boundary */
    uint32_t q4pc_anchor_kind;        /* @140  0=EXACT, 1=PRE_THINK, 2=SYSTEM */
    int32_t  ngram_window[3];         /* @144  Engram 3-gram window [t_{n-3}, t_{n-2}, t_{n-1}] */
    uint32_t spill_epoch;             /* @156  Monotonic counter bumped on .q4pc spill/reload */

    uint8_t  q4pc_lineage_sha256[32]; /* @160  Radix .q4pc prefix SHA-256 lineage hash */
    uint8_t  l0_system_sha256[32];    /* @192  Shared L0 system-prompt prefix SHA-256 */

    uint64_t q4pc_disk_slot_id;       /* @224  Host .q4pc/.q4state spill file correlation ID */
    uint32_t gdn_mem_region_id;       /* @232  q4_ipc_ring_t.regions[] index for GDN/conv */
    uint32_t kv_mem_region_id;        /* @236  q4_ipc_ring_t.regions[] index for QSA KV */
    uint8_t  reserved[16];            /* @240..255 Zero-padded to exact 256 bytes */
} q4_agent_slot_desc_t;

Q4_AGENT_STATIC_ASSERT(sizeof(q4_agent_slot_desc_t) == 256,
                       "q4_agent_slot_desc_t must be exactly 256 bytes");
Q4_AGENT_STATIC_ASSERT(Q4_AGENT_ALIGNOF(q4_agent_slot_desc_t) == 64,
                       "q4_agent_slot_desc_t must be 64-byte aligned");
Q4_AGENT_STATIC_ASSERT(offsetof(q4_agent_slot_desc_t, gdn_s_vaddr) == 24,
                       "q4_agent_slot_desc_t.gdn_s_vaddr offset mismatch");
Q4_AGENT_STATIC_ASSERT(offsetof(q4_agent_slot_desc_t, last_active_us) == 80,
                       "q4_agent_slot_desc_t.last_active_us offset mismatch");
Q4_AGENT_STATIC_ASSERT(offsetof(q4_agent_slot_desc_t, token_pos) == 116,
                       "q4_agent_slot_desc_t.token_pos offset mismatch");
Q4_AGENT_STATIC_ASSERT(offsetof(q4_agent_slot_desc_t, q4pc_lineage_sha256) == 160,
                       "q4_agent_slot_desc_t.q4pc_lineage_sha256 offset mismatch");

/* =========================================================================
 * 2. Cache-Line-Aligned P0 Preemption Control Block (64 bytes, 64B-aligned)
 *
 * Allocate inside an UNCACHED RPCMEM page (or maintain explicit 64B/128B
 * cacheline sync) so ARM64 host and Hexagon cDSP observe atomic acquire /
 * release transitions without FastRPC ioctl overhead. Enables <= 20 ms P0
 * layer-slice preemption of background P1/P2 Qwen4 work.
 * ========================================================================= */

typedef struct q4_preempt_ctrl_s {
    Q4_AGENT_ALIGNAS(64) uint32_t p0_interrupt_seq; /* @0 Host atomic release: bump to preempt */
    uint32_t preempt_after_layer; /* @4   Host: 0..39 explicit cut, or LAYER_NONE (ASAP) */
    uint32_t active_slot_id;      /* @8   DSP atomic release: executing slot or SLOT_NONE */
    uint32_t preempted_slot_id;   /* @12  DSP atomic release: yielded slot or SLOT_NONE */
    uint32_t preempted_at_layer;  /* @16  DSP atomic release: completed layer (0..39) */
    uint32_t yield_ack_seq;       /* @20  DSP atomic release: equals p0_interrupt_seq on yield */
    uint32_t preempt_reason;      /* @24  Host: q4_preempt_reason_t */
    uint32_t cancel_slot_mask;    /* @28  Host atomic bitmask: bit s = cancel slot s */

    uint64_t p0_req_timestamp_us; /* @32  Host monotonic us when p0_interrupt_seq bumped */
    uint64_t dsp_yield_pcycles;   /* @40  DSP pcycles from interrupt observation to ack */

    uint32_t dsp_current_layer;   /* @48  DSP live layer progress heartbeat (0..39) */
    uint32_t total_preemptions;   /* @52  Cumulative DSP-acknowledged preemptions */
    uint8_t  reserved[8];         /* @56..63 Zero-padded to exact 64 bytes */
} q4_preempt_ctrl_t;

Q4_AGENT_STATIC_ASSERT(sizeof(q4_preempt_ctrl_t) == 64,
                       "q4_preempt_ctrl_t must be exactly 64 bytes (1 ARM64 cacheline)");
Q4_AGENT_STATIC_ASSERT(Q4_AGENT_ALIGNOF(q4_preempt_ctrl_t) == 64,
                       "q4_preempt_ctrl_t must be 64-byte aligned");
Q4_AGENT_STATIC_ASSERT(offsetof(q4_preempt_ctrl_t, yield_ack_seq) == 20,
                       "q4_preempt_ctrl_t.yield_ack_seq offset mismatch");
Q4_AGENT_STATIC_ASSERT(offsetof(q4_preempt_ctrl_t, p0_req_timestamp_us) == 32,
                       "q4_preempt_ctrl_t.p0_req_timestamp_us offset mismatch");

/* =========================================================================
 * 3. Continuous Micro-Batch Request Descriptor (B=1..4, 256 bytes, 64B-aligned)
 *
 * Packs up to 4 resident agent slots into a single Hexagon weight-streaming
 * pass (e.g. B=2 x K=4 -> K_tot=8, or B=4 x K=1 -> K_tot=4) so routed MoE
 * and dense trunk weights are read once from LPDDR5X across all active lanes,
 * while GDN S, conv1d, and QSA KV remain strictly isolated per slot_id.
 * ========================================================================= */

typedef struct q4_microbatch_entry_s {
    uint32_t slot_id;             /* @0   Resident slot index 0..7 */
    uint32_t k_tokens;            /* @4   Tokens for this slot (e.g. 1..4 decode/verify) */
    uint32_t spec_mode;           /* @8   q4_agent_spec_mode_t */
    uint32_t entry_flags;         /* @12  Q4_MB_ENTRY_FLAG_* */
    uint64_t token_ids_va;        /* @16  DSP VA: uint32_t[k_tokens] input token IDs */
    uint64_t logits_out_va;       /* @24  DSP VA: output logits / top-K buffer */
    uint64_t embd_in_va;          /* @32  DSP VA: optional BF16/FP32 [k_tokens, 2048] */
    uint64_t ple_emb_va;          /* @40  DSP VA: optional Layer-1 Engram PLE [k_tokens, 2048] */
} q4_microbatch_entry_t;

Q4_AGENT_STATIC_ASSERT(sizeof(q4_microbatch_entry_t) == 48,
                       "q4_microbatch_entry_t must be exactly 48 bytes");
Q4_AGENT_STATIC_ASSERT(offsetof(q4_microbatch_entry_t, token_ids_va) == 16,
                       "q4_microbatch_entry_t.token_ids_va offset mismatch");

typedef struct q4_microbatch_req_s {
    Q4_AGENT_ALIGNAS(64) uint32_t magic; /* @0 Q4_AGENT_POOL_MAGIC ("Q4AP") */
    uint32_t abi_version;         /* @4   Q4_AGENT_POOL_ABI_VERSION */
    uint32_t batch_b;             /* @8   Active entries: 1..Q4_AGENT_MAX_MICROBATCH (4) */
    uint32_t total_k;             /* @12  Sum of entries[0..batch_b-1].k_tokens */
    uint32_t req_flags;           /* @16  Q4_MB_REQ_FLAG_* */
    uint32_t start_layer;         /* @20  First layer to execute (0 or preempted_at_layer+1) */
    uint32_t end_layer;           /* @24  Last layer inclusive (default 39) */
    uint32_t req_seq;             /* @28  Monotonic host micro-batch sequence number */

    uint64_t slot_table_va;       /* @32  DSP VA: q4_agent_slot_desc_t[Q4_AGENT_MAX_SLOTS] */
    uint64_t preempt_ctrl_va;     /* @40  DSP VA: q4_preempt_ctrl_t (uncached) */
    uint64_t astra_tree_va;       /* @48  DSP VA: optional q4_astra_tree_desc_t (0=unused) */
    uint64_t host_submit_us;      /* @56  Host monotonic submission timestamp */

    q4_microbatch_entry_t entries[Q4_AGENT_MAX_MICROBATCH]; /* @64..255 (4 * 48 B = 192 B) */
} q4_microbatch_req_t;

Q4_AGENT_STATIC_ASSERT(sizeof(q4_microbatch_req_t) == 256,
                       "q4_microbatch_req_t must be exactly 256 bytes");
Q4_AGENT_STATIC_ASSERT(Q4_AGENT_ALIGNOF(q4_microbatch_req_t) == 64,
                       "q4_microbatch_req_t must be 64-byte aligned");
Q4_AGENT_STATIC_ASSERT(offsetof(q4_microbatch_req_t, entries) == 64,
                       "q4_microbatch_req_t.entries offset mismatch");

/* =========================================================================
 * 4. VTCM-Resident Astra-Tree + 1-Cut@L16/L20 Descriptor (256 bytes, 64B-aligned)
 *
 * Encodes a speculative draft tree of up to 16 nodes verified inside <= 4 MiB
 * of Hexagon v81/v79 VTCM. Optional 1-Cut@L16/L20 early pruning drops low-
 * confidence branches mid-trunk to save layers 17..39 MoE/GDN bandwidth while
 * guaranteeing lossless full-trunk verification on every surviving branch.
 * ========================================================================= */

typedef struct q4_astra_tree_desc_s {
    Q4_AGENT_ALIGNAS(64) uint32_t magic;          /* @0   Q4_ASTRA_TREE_MAGIC ("4AST") */
    uint32_t flags;                               /* @4   Q4_ASTRA_FLAG_* */
    uint32_t slot_id;                             /* @8   Owning agent slot (0..7) */
    uint32_t n_nodes;                             /* @12  Active tree nodes (1..16) */
    uint32_t cut_layer;                           /* @16  Early-cut layer (16 or 20; 0=off) */
    uint32_t cut_max_survivors;                   /* @20  Max nodes surviving past cut_layer */
    float    cut_threshold;                       /* @24  Early-cut confidence threshold (IEEE f32) */
    uint32_t vtcm_budget_bytes;                   /* @28  Hard VTCM cap (<= Q4_ASTRA_MAX_VTCM_BYTES) */

    uint16_t parent_mask[Q4_ASTRA_MAX_NODES];     /* @32  Bit p=1 iff node p is direct parent of i */
    uint16_t attn_tree_mask[Q4_ASTRA_MAX_NODES];  /* @64  Bit j=1 iff node i attends to node j */
    uint8_t  parent_idx[Q4_ASTRA_MAX_NODES];      /* @96  Direct parent index 0..15 (0xFF=root) */
    uint8_t  node_depth[Q4_ASTRA_MAX_NODES];      /* @112 Depth 0..15 for RoPE offset base+depth */
    uint32_t node_token_ids[Q4_ASTRA_MAX_NODES];  /* @128 Drafted token IDs for nodes 0..15 */
    uint16_t draft_prob_f16[Q4_ASTRA_MAX_NODES];  /* @192 Drafter prior probability (IEEE FP16) */

    uint32_t out_survivor_mask;                   /* @224 DSP out: bitmask surviving cut_layer */
    uint32_t out_win_len;                         /* @228 DSP out: accepted chain length (1..16) */
    uint8_t  out_win_path[Q4_ASTRA_MAX_NODES];    /* @232 DSP out: winning node indices [0..win-1] */
    uint64_t out_vtcm_peak_bytes;                 /* @248 DSP out: peak VTCM bytes used (<= 4 MiB) */
} q4_astra_tree_desc_t;

Q4_AGENT_STATIC_ASSERT(sizeof(q4_astra_tree_desc_t) == 256,
                       "q4_astra_tree_desc_t must be exactly 256 bytes");
Q4_AGENT_STATIC_ASSERT(Q4_AGENT_ALIGNOF(q4_astra_tree_desc_t) == 64,
                       "q4_astra_tree_desc_t must be 64-byte aligned");
Q4_AGENT_STATIC_ASSERT(offsetof(q4_astra_tree_desc_t, parent_mask) == 32,
                       "q4_astra_tree_desc_t.parent_mask offset mismatch");
Q4_AGENT_STATIC_ASSERT(offsetof(q4_astra_tree_desc_t, attn_tree_mask) == 64,
                       "q4_astra_tree_desc_t.attn_tree_mask offset mismatch");
Q4_AGENT_STATIC_ASSERT(offsetof(q4_astra_tree_desc_t, out_vtcm_peak_bytes) == 248,
                       "q4_astra_tree_desc_t.out_vtcm_peak_bytes offset mismatch");

/* =========================================================================
 * Pure-C11 Sizing Helpers (Shared Host + DSP Single Source of Truth)
 * ========================================================================= */

static inline Q4_AGENT_MAYBE_UNUSED uint64_t
q4_agent_slot_footprint_bytes(uint32_t max_ctx_len,
                              uint32_t kv_format,
                              uint32_t slot_flags) {
    uint64_t gdn_b = (slot_flags & Q4_AGENT_SLOT_FLAG_GDN_F16)
                         ? (uint64_t)Q4_AGENT_GDN_S_F16_BYTES
                         : (uint64_t)Q4_AGENT_GDN_S_F32_BYTES;
    uint64_t fixed_b = gdn_b + (uint64_t)Q4_AGENT_GDN_CONV_BYTES +
                       (uint64_t)Q4_AGENT_PLE_CONV_BYTES +
                       (uint64_t)Q4_AGENT_QSA_PEND_BYTES;
    uint64_t kv_bpt = (uint64_t)Q4_AGENT_KV_FP16_BPT_10L;
    if (kv_format == 3u) {
        kv_bpt = (uint64_t)Q4_AGENT_KV_K8V4_BPT_10L;
    } else if (kv_format == 1u) {
        kv_bpt = (uint64_t)Q4_AGENT_KV_INT8_BPT_10L;
    }
    uint64_t total_b = fixed_b + (uint64_t)max_ctx_len * kv_bpt;
    if (slot_flags & Q4_AGENT_SLOT_FLAG_HAS_DF2_RING) {
        total_b += (uint64_t)Q4_AGENT_DF2_RING_BYTES;
    }
    if (slot_flags & Q4_AGENT_SLOT_FLAG_HAS_MTP_KV) {
        total_b += ((uint64_t)max_ctx_len * kv_bpt) / (uint64_t)Q4_AGENT_QSA_LAYERS;
    }
    return total_b;
}

static inline Q4_AGENT_MAYBE_UNUSED uint32_t
q4_agent_recommended_hot_slots(uint32_t device_ram_mb) {
    if (device_ram_mb >= 20480u) {
        return 8u; /* 24 GB flagship: full 8 hot resident slots */
    }
    if (device_ram_mb >= 14500u) {
        return 4u; /* 16 GB flagship: 4 default (up to 8 compact 1K slots) */
    }
    if (device_ram_mb >= 10500u) {
        return 2u; /* 12 GB flagship: 2 hot slots + automatic .q4pc LRU spill */
    }
    return 1u;     /* Safety fallback (< 12 GB unsupported for multi-slot) */
}

#ifdef __cplusplus
}
#endif

#endif /* Q4_AGENT_POOL_H */
