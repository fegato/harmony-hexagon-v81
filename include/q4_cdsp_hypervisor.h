/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Harmony Contributors */
/*
 * q4_cdsp_hypervisor.h — Shared Host/DSP ABI for Harmony V8 Unified Single-PD
 *                        CDSP Multi-Modality VTCM Hypervisor
 *
 * Architectural Problem Solved:
 *   Qualcomm SM8850 (Hexagon v81) exposes a single contiguous 8 MiB VTCM page
 *   (VTCM_COUNT=1; 12 MiB on v85). Running a second FastRPC UserPD (e.g.
 *   libq4_audio_skel.so alongside libq4_dsp_skel.so) deadlocks VTCM + HVX
 *   ownership. Meanwhile, calling HAP_power_set_HMX_v2(power_up=FALSE) while
 *   VTCM remains acquired permanently corrupts HMX/VTCM upon wake (Gate 3E-1
 *   cos=-nan regression).
 *
 * Clean-Slate V8 Solution:
 *   Host all CDSP compute modalities (LLM, ViT, Audio ASR, Audio TTS/Vocoder,
 *   Image DiT, OCR) inside ONE single FastRPC UserPD with:
 *     1. Deterministic atomic intra-PD VTCM modality leasing (< 0.1 ms switch)
 *     2. 4 MiB TLB-page-safe (NG-HW-4MB-PAGE) 8 MiB / 12 MiB partition validation
 *     3. Safe DCVS/CENG MIN idle power step-down with ZERO calls to
 *        HAP_power_set_HMX_v2(FALSE) or HAP_power_set_HVX(FALSE) while live
 *     4. Cooperative <= 20 ms preemption mailbox for Voice barge-in turn-taking
 *     5. Safe DDR-only dcache boundary enforcement (rejects VTCM addresses)
 *
 * Strictly portable ISO C11 (zero dynamic allocation, shared verbatim by
 * Hexagon cDSP, ARM64 Android host, and x86_64 CI/sanitizer/CBMC suites).
 */
#ifndef Q4_CDSP_HYPERVISOR_H
#define Q4_CDSP_HYPERVISOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Constants, Hardware Guardrails & Error Codes
 * ========================================================================= */

#define Q4_HYP_ABI_MAGIC                 0x50594834u /* "4HYP" */
#define Q4_HYP_ABI_VERSION               1u

/* Hexagon VTCM geometry & SM8850 4 MiB TLB-page guardrails (NG-HW-4MB-PAGE) */
#define Q4_HYP_VTCM_PINNED_BYTES         (96u * 1024u)
#define Q4_HYP_VTCM_4MB_PAGE_BYTES       (4u * 1024u * 1024u)
#define Q4_HYP_VTCM_4MB_PAGE_MASK        (Q4_HYP_VTCM_4MB_PAGE_BYTES - 1u)
#define Q4_HYP_VTCM_4MB_TAIL_GUARD       (8u * 1024u) /* 4 crotons before 4 MiB edge */
#define Q4_HYP_VTCM_MIN_BYTES            (2u * 1024u * 1024u) /* 2 MiB sim/compact tier */
#define Q4_HYP_VTCM_4MB_BYTES            (4u * 1024u * 1024u)
#define Q4_HYP_VTCM_8MB_BYTES            (8u * 1024u * 1024u)
#define Q4_HYP_VTCM_12MB_BYTES           (12u * 1024u * 1024u)

#define Q4_HYP_ALIGN_HVX                 128u
#define Q4_HYP_ALIGN_HMX_BIAS            256u
#define Q4_HYP_ALIGN_HMX_CROUTON         2048u

/* SLA & timing constants */
#define Q4_HYP_SWITCH_TARGET_US          100ULL       /* <= 0.1 ms intra-PD switch */
#define Q4_HYP_DEFAULT_PREEMPT_BUDGET_US 20000ULL     /* <= 20 ms barge-in yield */
#define Q4_HYP_DEFAULT_IDLE_TIMEOUT_MS   2000u        /* 2.0 s auto DCVS/CENG MIN */
#define Q4_HYP_MAX_IDLE_TIMEOUT_MS       3600000u     /* 1 hour upper clamp */
#define Q4_HYP_SM8850_CORE_MHZ           2112u        /* Verified SM8850 CDSP MHz */

#define Q4_HYP_MAX_VTCM_REGIONS          16u
#define Q4_HYP_REGION_FLAG_HMX           (1u << 0)    /* 2048B align + 4 MiB TLB guard */
#define Q4_HYP_REGION_FLAG_HVX           (1u << 1)    /* 128B HVX vector alignment */
#define Q4_HYP_REGION_FLAG_BIAS          (1u << 2)    /* 256B HMX bias alignment + 4 MiB guard */

/* Status / error codes */
#define Q4_HYP_OK                        0
#define Q4_HYP_ERR_ARG                  -1
#define Q4_HYP_ERR_STATE                -2
#define Q4_HYP_ERR_BUSY                 -3
#define Q4_HYP_ERR_VTCM                 -4
#define Q4_HYP_ERR_4MB_GUARD            -5
#define Q4_HYP_ERR_OVERLAP              -6
#define Q4_HYP_ERR_ALIGN                -7
#define Q4_HYP_ERR_STALE_LEASE          -8
#define Q4_HYP_ERR_TIMEOUT              -9
#define Q4_HYP_ERR_PREEMPTED            -10
#define Q4_HYP_ERR_DCACHE_VTCM          -11
#define Q4_HYP_ERR_FORBIDDEN_HMX_OFF    -12
#define Q4_HYP_ERR_OOM                  -13

/* =========================================================================
 * 2. Modality, Priority & Power Enums
 * ========================================================================= */

typedef enum q4_hyp_modality_e {
    Q4_HYP_MOD_IDLE      = 0, /* No active modality; safe for DCVS/CENG MIN idle */
    Q4_HYP_MOD_LLM       = 1, /* Qwen4-35B-A3B MoE/GDN/QSA/DFlash2 */
    Q4_HYP_MOD_VIT       = 2, /* 27L Q8_0 Vision ViT Encoder */
    Q4_HYP_MOD_AUDIO_ASR = 3, /* Cohere Transcribe 2.0 FastConformer HMX/HVX */
    Q4_HYP_MOD_AUDIO_TTS = 4, /* Audar LLM M=1 + NeuCodec 12L RoFormer HMX */
    Q4_HYP_MOD_DIT       = 5, /* Image Studio DiT (FLUX.2 / Ming) */
    Q4_HYP_MOD_OCR       = 6, /* Document / Line OCR (Waraqa / Q4VLOCR) */
    Q4_HYP_MOD_COUNT     = 7
} q4_hyp_modality_t;

typedef enum q4_hyp_priority_e {
    Q4_HYP_PRIO_IDLE       = 0,
    Q4_HYP_PRIO_BACKGROUND = 20,  /* Image DiT background generation */
    Q4_HYP_PRIO_NORMAL     = 50,  /* LLM / ViT / OCR interactive turn */
    Q4_HYP_PRIO_REALTIME   = 80,  /* Streaming TTS / NeuCodec audio playback */
    Q4_HYP_PRIO_BARGE_IN   = 100  /* Voice ASR wake / user barge-in (<= 20 ms) */
} q4_hyp_priority_t;

typedef enum q4_hyp_power_state_e {
    Q4_HYP_PWR_UNINIT   = 0,
    Q4_HYP_PWR_TURBO    = 1, /* DCVS MAX + CENG MAX + HVX ON + HMX ON/MAX */
    Q4_HYP_PWR_IDLE_MIN = 2, /* DCVS MIN + CENG MIN + HMX clock-gated (0 power-off!) */
    Q4_HYP_PWR_SHUTDOWN = 3  /* Final PD close; all votes == 0 */
} q4_hyp_power_state_t;

static inline uint8_t q4_hyp_vtcm_tier_mb(uint32_t vtcm_bytes) {
    if (vtcm_bytes >= Q4_HYP_VTCM_12MB_BYTES) return 12u;
    if (vtcm_bytes >= Q4_HYP_VTCM_8MB_BYTES)  return 8u;
    if (vtcm_bytes >= Q4_HYP_VTCM_4MB_BYTES)  return 4u;
    if (vtcm_bytes >= Q4_HYP_VTCM_MIN_BYTES)  return 2u;
    return 0u;
}

static inline const char *q4_hyp_modality_name(q4_hyp_modality_t mod) {
    switch (mod) {
        case Q4_HYP_MOD_IDLE:      return "MOD_IDLE";
        case Q4_HYP_MOD_LLM:       return "MOD_LLM";
        case Q4_HYP_MOD_VIT:       return "MOD_VIT";
        case Q4_HYP_MOD_AUDIO_ASR: return "MOD_AUDIO_ASR";
        case Q4_HYP_MOD_AUDIO_TTS: return "MOD_AUDIO_TTS";
        case Q4_HYP_MOD_DIT:       return "MOD_DIT";
        case Q4_HYP_MOD_OCR:       return "MOD_OCR";
        default:                   return "MOD_UNKNOWN";
    }
}

static inline bool q4_hyp_modality_is_valid(q4_hyp_modality_t mod) {
    return ((uint32_t)mod < (uint32_t)Q4_HYP_MOD_COUNT);
}

static inline bool q4_hyp_modality_is_compute(q4_hyp_modality_t mod) {
    return (mod > Q4_HYP_MOD_IDLE && mod < Q4_HYP_MOD_COUNT);
}

static inline q4_hyp_priority_t q4_hyp_default_priority(q4_hyp_modality_t mod) {
    switch (mod) {
        case Q4_HYP_MOD_AUDIO_ASR: return Q4_HYP_PRIO_BARGE_IN;
        case Q4_HYP_MOD_AUDIO_TTS: return Q4_HYP_PRIO_REALTIME;
        case Q4_HYP_MOD_LLM:
        case Q4_HYP_MOD_VIT:
        case Q4_HYP_MOD_OCR:       return Q4_HYP_PRIO_NORMAL;
        case Q4_HYP_MOD_DIT:       return Q4_HYP_PRIO_BACKGROUND;
        case Q4_HYP_MOD_IDLE:
        default:                   return Q4_HYP_PRIO_IDLE;
    }
}

/* =========================================================================
 * 3. VTCM Partition Descriptor & Audio HMX Overlay View
 * ========================================================================= */

typedef struct q4_hyp_vtcm_region_s {
    const char *name;
    uint32_t    offset;      /* Offset relative to vtcm_base */
    uint32_t    size;        /* Exact byte length */
    uint32_t    align;       /* Required power-of-2 alignment (128 / 256 / 2048) */
    uint32_t    flags;       /* Q4_HYP_REGION_FLAG_* */
} q4_hyp_vtcm_region_t;

typedef struct q4_hyp_vtcm_plan_s {
    q4_hyp_modality_t    modality;
    uintptr_t            vtcm_base;
    uint32_t             vtcm_total_bytes;
    uint32_t             pinned_bytes;
    uint32_t             used_bytes;
    uint32_t             region_count;
    uint8_t              tier_mb;        /* 8 or 12 (0 if invalid) */
    uint8_t              valid;          /* 1 iff passed all 4 MiB / overlap / align checks */
    uint8_t              pad[2];
    q4_hyp_vtcm_region_t regions[Q4_HYP_MAX_VTCM_REGIONS];
} q4_hyp_vtcm_plan_t;

/* Concrete 4 MiB-safe VTCM overlay pointers for Audio ASR / TTS HMX+HVX kernels */
typedef struct q4_hyp_audio_vtcm_s {
    uint8_t  *wgt_crot[2];        /* 2 x 1,024 KiB (2048B aligned, 4 MiB safe) */
    uint32_t  wgt_crot_bytes;
    uint8_t  *wgt_raw[2];         /* 2 x   768 KiB (128B aligned) */
    uint32_t  wgt_raw_bytes;
    uint32_t *bias_banks;         /*        64 KiB (256B aligned, 4 MiB safe) */
    uint32_t  bias_banks_bytes;
    uint16_t *act_u16_rm;         /*       256 KiB (128B aligned) */
    uint32_t  act_u16_rm_bytes;
    uint8_t  *act_crot[2];        /* 2 x   512 KiB (2048B aligned, 4 MiB safe) */
    uint32_t  act_crot_bytes;
    uint8_t  *out_crot[2];        /* 2 x   256 KiB (2048B aligned, 4 MiB safe) */
    uint32_t  out_crot_bytes;
    uint8_t  *attn_tile;          /*     1,024 KiB (2048B aligned, 4 MiB safe) */
    uint32_t  attn_tile_bytes;
    uint8_t  *conv_scratch;       /*       512 KiB (128B aligned) */
    uint32_t  conv_scratch_bytes;
    float    *epilogue_f32;       /*       512 KiB (128B aligned) */
    uint32_t  epilogue_f32_bytes;
    uint8_t  *worker_scratch;     /*       384 KiB (128B aligned, 8 x 48 KiB) */
    uint32_t  worker_stride;
    uint32_t  worker_scratch_bytes;
    uint8_t   valid;
    uint8_t   pad[3];
} q4_hyp_audio_vtcm_t;

/* Active modality lease token returned to caller; must be presented verbatim on release. */
typedef struct q4_hyp_lease_s {
    q4_hyp_modality_t  modality;
    uint32_t           owner_id;
    uint32_t           priority;
    uint32_t           lease_gen;
    uint64_t           acquired_us;
    uintptr_t          vtcm_base;
    uint32_t           vtcm_bytes;
    uint32_t           active;
    q4_hyp_vtcm_plan_t plan;
} q4_hyp_lease_t;

/* =========================================================================
 * 4. Cacheline-Separated Shared Host <-> DSP Control & Telemetry Block (256 B)
 * ========================================================================= */

typedef struct q4_hyp_shm_ctrl_s {
    /* CL0 (@0..63): Host -> DSP preemption & policy mailbox */
    uint32_t magic;                  /* @0   Q4_HYP_ABI_MAGIC */
    uint32_t version;                /* @4   Q4_HYP_ABI_VERSION */
    uint32_t preempt_req;            /* @8   1 = active modality must yield <= 20 ms */
    uint32_t preempt_target_mod;     /* @12  Requested modality for barge-in */
    uint32_t preempt_seq;            /* @16  Monotonic preemption sequence */
    uint32_t preempt_requester_id;   /* @20  Host requester ID */
    uint64_t preempt_deadline_us;    /* @24  Absolute monotonic deadline (now + 20000 us) */
    uint32_t idle_timeout_ms;        /* @32  Auto DCVS/CENG MIN idle timeout */
    uint32_t policy_flags;           /* @36  Reserved policy bits */
    uint8_t  pad0[24];               /* @40..63 */

    /* CL1 (@64..127): DSP -> Host live ownership & VTCM state */
    uint32_t active_mod;             /* @64  Current q4_hyp_modality_t */
    uint32_t power_state;            /* @68  Current q4_hyp_power_state_t */
    uint32_t active_owner_id;        /* @72  Current owner_id (0 if IDLE) */
    uint32_t active_ops;             /* @76  In-flight active operations on lease */
    uint32_t lease_gen;              /* @80  Monotonic lease generation */
    uint32_t preempt_ack_seq;        /* @84  Last preemption sequence acknowledged */
    uint32_t vtcm_bytes;             /* @88  Granted VTCM bytes (8 MiB / 12 MiB) */
    uint32_t vtcm_tier_mb;           /* @92  8 or 12 */
    uint8_t  pad1[32];               /* @96..127 */

    /* CL2 (@128..191): Switch, preemption & #2095 safety telemetry */
    uint32_t mod_switches;           /* @128 Total intra-PD modality transitions */
    uint32_t preempt_yields;         /* @132 Total cooperative barge-in yields */
    uint32_t idle_entries;           /* @136 Total DCVS/CENG MIN idle entries */
    uint32_t idle_wakeups;           /* @140 Total idle -> turbo wakeups */
    uint32_t hmx_power_off_calls;    /* @144 MUST ALWAYS REMAIN 0 while live (#2095!) */
    uint32_t hvx_power_off_calls;    /* @148 MUST ALWAYS REMAIN 0 while live (#2095!) */
    uint64_t last_switch_pcycles;    /* @152 Last intra-PD VTCM switch pcycles */
    uint64_t max_switch_pcycles;     /* @160 Worst-case intra-PD switch pcycles */
    uint64_t last_preempt_us;        /* @168 Last observed barge-in yield latency (us) */
    uint64_t max_preempt_us;         /* @176 Worst observed barge-in yield latency (us) */
    uint8_t  pad2[8];                /* @184..191 */

    /* CL3 (@192..255): Exact resource vote accounting & dcache audit */
    uint32_t dcvs_votes;             /* @192 0 or 1 (0 on IDLE_MIN / SHUTDOWN) */
    uint32_t ceng_votes;             /* @196 0 or 1 (0 on IDLE_MIN / SHUTDOWN) */
    uint32_t hvx_power_votes;        /* @200 1 while PD live, 0 only on SHUTDOWN */
    uint32_t hmx_power_votes;        /* @204 1 while PD live, 0 only on SHUTDOWN */
    uint32_t hmx_lock_depth;         /* @208 Active nested HMX locks (0 on switch/idle) */
    uint32_t dcache_clean_calls;     /* @212 Validated DDR clean ops */
    uint32_t dcache_inv_calls;       /* @216 Validated DDR invalidate ops */
    uint32_t dcache_rejected_vtcm;   /* @220 Blocked invalid cache ops on VTCM */
    uint8_t  pad3[32];               /* @224..255 */
} q4_hyp_shm_ctrl_t;

#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(q4_hyp_shm_ctrl_t) == 256u, "q4_hyp_shm_ctrl_t must be 256 bytes");
_Static_assert(offsetof(q4_hyp_shm_ctrl_t, active_mod) == 64u, "CL1 must start at 64");
_Static_assert(offsetof(q4_hyp_shm_ctrl_t, mod_switches) == 128u, "CL2 must start at 128");
_Static_assert(offsetof(q4_hyp_shm_ctrl_t, dcvs_votes) == 192u, "CL3 must start at 192");
#endif

#ifdef __cplusplus
}
#endif

#endif /* Q4_CDSP_HYPERVISOR_H */
